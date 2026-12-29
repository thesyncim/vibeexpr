package exprjit

import (
	"math/bits"
	"sync/atomic"

	"github.com/thesyncim/vibemem/memlife"
)

const (
	defaultLateMatSelectivity = 0.10
	defaultDenseMaxGroups     = 4096
)

// ZoneMap stores per-column min/max/null bounds for a morsel (or table-wide
// scan segment) so PartialEval can skip morsels whose predicate is provably
// FALSE or NULL on every row.
type ZoneMap struct {
	Cols []ColRange
}

// AdaptiveStats records live execution telemetry collected by an
// AdaptiveExecutor.
type AdaptiveStats struct {
	MorselsTotal       uint64
	MorselsZoneSkipped uint64
	MorselsLateMat     uint64
	MorselsDirectSIMD  uint64
	DenseSpillsToHash  uint64
	RowsScanned        uint64
	RowsMatched        uint64
}

// AdaptiveConfig configures a morsel-adaptive AdaptiveExecutor.
type AdaptiveConfig struct {
	// Cache holds compiled native kernels. When nil, an owned CodeCache is
	// created and closed on AdaptiveExecutor.Close.
	Cache *CodeCache
	// LateMatSelectivity is the filter selectivity threshold below which
	// EvalFilterAgg switches to late-materialization index gather so payload
	// columns are not decoded for filtered-out rows. Defaults to 0.10 when <= 0.
	LateMatSelectivity float64
	// DenseMaxGroups sets the direct-indexed [0, DenseMaxGroups) group-key
	// threshold for EvalGroupedMultiAgg before spilling to off-heap hash
	// aggregation. Defaults to 4096 when <= 0 (clamped to MaxGroups).
	DenseMaxGroups int
	// MorselRows sets the number of rows processed per adaptive morsel.
	// Defaults to MorselRows (16384) when <= 0.
	MorselRows int
	// ScratchPool supplies off-heap PipelineScratch slabs backed by vibemem
	// and memlife.Pool. When nil, an owned pool is created via
	// NewOffHeapMultiAggScratchPool.
	ScratchPool *OffHeapScratchPool
	// ZoneMaps supplies optional per-morsel (or single global) column bounds
	// for whole-morsel pruning via PartialEval.
	ZoneMaps []ZoneMap
}

// AdaptiveGroupResult holds the output of EvalGroupedMultiAgg in either
// zero-hash direct-indexed dense mode (IsHash == false) or open-addressed
// off-heap hash mode (IsHash == true). Call Release when done reading the
// result slices to return the backing off-heap scratch slab to its pool.
type AdaptiveGroupResult struct {
	IsHash        bool
	GroupCount    int
	DenseCounts   [MaxAggs][]uint64
	DenseVals     [MaxAggs][]int64
	HashKeys      []int64
	HashKeys2     []int64
	HashCounts    []uint64
	HashVals      [MaxAggs][]int64
	HashAggCounts [MaxAggs][]uint64
	HashOverflow  bool

	sc        *PipelineScratch
	pool      *OffHeapScratchPool
	ownedSlab bool
}

// Release returns any backing off-heap scratch slab to its pool (or closes it
// if it was grown beyond the pool's slab size) and clears slice references.
// Safe to call multiple times or on a nil receiver.
func (r *AdaptiveGroupResult) Release() {
	if r == nil {
		return
	}
	sc := r.sc
	pool := r.pool
	owned := r.ownedSlab
	*r = AdaptiveGroupResult{}
	if sc == nil {
		return
	}
	if owned {
		_ = sc.Close()
		return
	}
	if pool != nil {
		pool.Put(sc)
		return
	}
	_ = sc.Close()
}

type adaptiveGatherBuf struct {
	i64Cols   [MaxCols][]int64
	f64Cols   [MaxCols][]float64
	nulls     [MaxCols][]uint64
	shiftNull [MaxCols][]uint64
}

// AdaptiveExecutor executes columnar filter-aggregate and grouped
// multi-aggregate queries in morsels, dynamically selecting zone-map pruning,
// late-materialization index gather, direct fused SIMD, and zero-hash dense
// vs off-heap hash grouped aggregation. All pooling uses memlife.Pool and
// vibemem-backed OffHeapScratchPool (zero raw stdlib pool, zero unsafe).
type AdaptiveExecutor struct {
	cfg         AdaptiveConfig
	cache       *CodeCache
	ownsCache   bool
	scratchPool *OffHeapScratchPool
	gatherPool  memlife.Pool[adaptiveGatherBuf]
	zoneMaps    []ZoneMap

	morselsTotal       atomic.Uint64
	morselsZoneSkipped atomic.Uint64
	morselsLateMat     atomic.Uint64
	morselsDirectSIMD  atomic.Uint64
	denseSpillsToHash  atomic.Uint64
	rowsScanned        atomic.Uint64
	rowsMatched        atomic.Uint64

	closed atomic.Bool
}

// NewAdaptiveExecutor constructs an AdaptiveExecutor applying defaults for
// unset AdaptiveConfig fields.
func NewAdaptiveExecutor(cfg AdaptiveConfig) (*AdaptiveExecutor, error) {
	if cfg.LateMatSelectivity <= 0 {
		cfg.LateMatSelectivity = defaultLateMatSelectivity
	} else if cfg.LateMatSelectivity > 1 {
		cfg.LateMatSelectivity = 1
	}
	if cfg.DenseMaxGroups <= 0 {
		cfg.DenseMaxGroups = defaultDenseMaxGroups
	} else if cfg.DenseMaxGroups > MaxGroups {
		cfg.DenseMaxGroups = MaxGroups
	}
	if cfg.MorselRows <= 0 {
		cfg.MorselRows = MorselRows
	}

	cache := cfg.Cache
	ownsCache := false
	if cache == nil {
		cache = NewCodeCache(0)
		ownsCache = true
	}

	pool := cfg.ScratchPool
	if pool == nil {
		// Size off-heap hash slabs to comfortably hold DenseMaxGroups at <=50% load factor.
		slabGroups := max(nextPow2Int(cfg.DenseMaxGroups*2), 1024)
		pool = NewOffHeapMultiAggScratchPool(nil, slabGroups, MaxAggs, 0)
	}

	var zms []ZoneMap
	if len(cfg.ZoneMaps) > 0 {
		zms = make([]ZoneMap, len(cfg.ZoneMaps))
		for i, zm := range cfg.ZoneMaps {
			if len(zm.Cols) > 0 {
				cols := make([]ColRange, len(zm.Cols))
				copy(cols, zm.Cols)
				zms[i].Cols = cols
			}
		}
	}

	ae := &AdaptiveExecutor{
		cfg:         cfg,
		cache:       cache,
		ownsCache:   ownsCache,
		scratchPool: pool,
		zoneMaps:    zms,
	}
	ae.gatherPool = memlife.NewPool(
		func() *adaptiveGatherBuf { return &adaptiveGatherBuf{} },
		func(b *adaptiveGatherBuf) bool { return b != nil },
	)
	return ae, nil
}

// Close releases any CodeCache owned by ae. Idempotent and safe on a nil receiver.
func (ae *AdaptiveExecutor) Close() error {
	if ae == nil || !ae.closed.CompareAndSwap(false, true) {
		return nil
	}
	if ae.ownsCache && ae.cache != nil {
		return ae.cache.Close()
	}
	return nil
}

// Stats returns a snapshot of live morsel-adaptive execution telemetry.
func (ae *AdaptiveExecutor) Stats() AdaptiveStats {
	if ae == nil {
		return AdaptiveStats{}
	}
	return AdaptiveStats{
		MorselsTotal:       ae.morselsTotal.Load(),
		MorselsZoneSkipped: ae.morselsZoneSkipped.Load(),
		MorselsLateMat:     ae.morselsLateMat.Load(),
		MorselsDirectSIMD:  ae.morselsDirectSIMD.Load(),
		DenseSpillsToHash:  ae.denseSpillsToHash.Load(),
		RowsScanned:        ae.rowsScanned.Load(),
		RowsMatched:        ae.rowsMatched.Load(),
	}
}

func (ae *AdaptiveExecutor) zoneMapFor(morselIdx int) ([]ColRange, bool) {
	if len(ae.zoneMaps) == 0 {
		return nil, false
	}
	if len(ae.zoneMaps) == 1 {
		if len(ae.zoneMaps[0].Cols) == 0 {
			return nil, false
		}
		return ae.zoneMaps[0].Cols, true
	}
	if morselIdx < len(ae.zoneMaps) && len(ae.zoneMaps[morselIdx].Cols) > 0 {
		return ae.zoneMaps[morselIdx].Cols, true
	}
	return nil, false
}

func isAdaptiveAggSink(s SinkKind) bool {
	switch s {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount,
		SinkSumF64, SinkMinMaxSumCountF64, SinkMultiAgg:
		return true
	default:
		return false
	}
}

func deriveFilterIndexProg(src *Program) *Program {
	if src == nil || src.FilterNode < 0 {
		return nil
	}
	p := src.clone()
	p.Sink = SinkFilterIndices
	p.ValueNode = -1
	p.GroupCol = -1
	p.GroupCol2 = -1
	p.HasGroupCol2 = false
	p.MaxGroups = 0
	p.Aggs = nil
	return &p
}

func stripFilterProg(src *Program) Program {
	p := src.clone()
	p.FilterNode = -1
	return p
}

// fuseFilterIntoAgg combines filterProg's predicate DAG and aggProg's
// value/aggregate DAG into a single-pass Program when aggProg has no filter.
func fuseFilterIntoAgg(filterProg, aggProg *Program) (*Program, bool) {
	if filterProg == nil || filterProg.FilterNode < 0 || aggProg == nil || aggProg.FilterNode >= 0 {
		return nil, false
	}
	total := len(filterProg.Nodes) + len(aggProg.Nodes)
	if total > MaxOps {
		return nil, false
	}
	off := int32(len(filterProg.Nodes))
	nodes := make([]Node, 0, total)
	nodes = append(nodes, filterProg.Nodes...)
	for _, n := range aggProg.Nodes {
		if n.A >= 0 {
			n.A += off
		}
		if n.B >= 0 {
			n.B += off
		}
		if n.C >= 0 {
			n.C += off
		}
		nodes = append(nodes, n)
	}
	fused := Program{
		Nodes:      nodes,
		NumCols:    max(filterProg.NumCols, aggProg.NumCols),
		FilterNode: filterProg.FilterNode,
		ValueNode:  aggProg.ValueNode,
		GroupCol:   -1,
		GroupCol2:  -1,
		Sink:       aggProg.Sink,
		FloatMode:  aggProg.FloatMode,
	}
	if fused.ValueNode >= 0 {
		fused.ValueNode += int(off)
	}
	if len(aggProg.Aggs) > 0 {
		aggs := make([]AggSpec, len(aggProg.Aggs))
		for i, a := range aggProg.Aggs {
			if a.ValueNode >= 0 {
				a.ValueNode += off
			}
			aggs[i] = a
		}
		fused.Aggs = aggs
	}
	return &fused, true
}

func shiftNullBitmap(src []uint64, off, chunk int, dst []uint64) []uint64 {
	needWords := (chunk + 63) >> 6
	if cap(dst) < needWords {
		dst = make([]uint64, needWords)
	} else {
		dst = dst[:needWords]
	}
	wordOff := off >> 6
	bitOff := uint(off & 63)
	for w := range needWords {
		lo := src[wordOff+w] >> bitOff
		var hi uint64
		if wordOff+w+1 < len(src) {
			hi = src[wordOff+w+1] << (64 - bitOff)
		}
		dst[w] = lo | hi
	}
	return dst
}

func buildMorselInput(src *EvalInput, usedMask, f64Mask uint32, off, chunk int, shiftBuf *[MaxCols][]uint64, dst *EvalInput) {
	end := off + chunk
	*dst = EvalInput{
		RowCount:        chunk,
		RowBase:         src.RowBase + off,
		ColNoNullMask:   src.ColNoNullMask,
		ParamsI64:       src.ParamsI64,
		ParamsF64:       src.ParamsF64,
		Bitset:          src.Bitset,
		BitsetBits:      src.BitsetBits,
		Bitsets:         src.Bitsets,
		BitsetSlotsBits: src.BitsetSlotsBits,
		ProbeKeys:       src.ProbeKeys,
		ProbeVals:       src.ProbeVals,
		ProbeOccupied:   src.ProbeOccupied,
	}
	aligned := (off & 63) == 0
	wordOff := off >> 6
	nWords := (chunk + 63) >> 6
	rem := usedMask
	for rem != 0 {
		c := bits.TrailingZeros32(rem)
		bit := uint32(1) << uint(c)
		rem &^= bit
		if (f64Mask & bit) != 0 {
			dst.F64Cols[c] = src.F64Cols[c][off:end]
		} else {
			dst.Cols[c] = src.Cols[c][off:end]
		}
		if len(src.ColNulls[c]) > 0 && (src.ColNoNullMask&bit) == 0 {
			if aligned {
				dst.ColNulls[c] = src.ColNulls[c][wordOff : wordOff+nWords]
			} else {
				shiftBuf[c] = shiftNullBitmap(src.ColNulls[c], off, chunk, shiftBuf[c])
				dst.ColNulls[c] = shiftBuf[c]
			}
		}
	}
}

func gatherPayloadCols(src *EvalInput, usedMask, f64Mask uint32, baseOff int, indices []uint32, gb *adaptiveGatherBuf, dst *EvalInput) {
	n := len(indices)
	nWords := (n + 63) >> 6
	*dst = EvalInput{
		RowCount:        n,
		ColNoNullMask:   src.ColNoNullMask,
		ParamsI64:       src.ParamsI64,
		ParamsF64:       src.ParamsF64,
		Bitset:          src.Bitset,
		BitsetBits:      src.BitsetBits,
		Bitsets:         src.Bitsets,
		BitsetSlotsBits: src.BitsetSlotsBits,
		ProbeKeys:       src.ProbeKeys,
		ProbeVals:       src.ProbeVals,
		ProbeOccupied:   src.ProbeOccupied,
	}
	rem := usedMask
	for rem != 0 {
		c := bits.TrailingZeros32(rem)
		bit := uint32(1) << uint(c)
		rem &^= bit
		if (f64Mask & bit) != 0 {
			buf := gb.f64Cols[c]
			if cap(buf) < n {
				buf = make([]float64, n)
			} else {
				buf = buf[:n]
			}
			col := src.F64Cols[c]
			for j, idx := range indices {
				buf[j] = col[baseOff+int(idx)]
			}
			gb.f64Cols[c] = buf
			dst.F64Cols[c] = buf
		} else {
			buf := gb.i64Cols[c]
			if cap(buf) < n {
				buf = make([]int64, n)
			} else {
				buf = buf[:n]
			}
			col := src.Cols[c]
			for j, idx := range indices {
				buf[j] = col[baseOff+int(idx)]
			}
			gb.i64Cols[c] = buf
			dst.Cols[c] = buf
		}
		if len(src.ColNulls[c]) > 0 && (src.ColNoNullMask&bit) == 0 {
			nb := gb.nulls[c]
			if cap(nb) < nWords {
				nb = make([]uint64, nWords)
			} else {
				nb = nb[:nWords]
				clear(nb)
			}
			srcNull := src.ColNulls[c]
			for j, idx := range indices {
				row := baseOff + int(idx)
				if (srcNull[row>>6] & (uint64(1) << uint(row&63))) != 0 {
					nb[j>>6] |= uint64(1) << uint(j&63)
				}
			}
			gb.nulls[c] = nb
			dst.ColNulls[c] = nb
		}
	}
}

func mergeAggResult(dst, src *EvalResult, prog *Program) {
	switch prog.Sink {
	case SinkCount:
		dst.Count += src.Count
	case SinkSumI64:
		dst.Sum += src.Sum
		dst.Count += src.Count
	case SinkMinMaxSumCount:
		dst.Sum += src.Sum
		dst.Count += src.Count
		if src.HasMin {
			if !dst.HasMin {
				dst.Min, dst.Max, dst.HasMin = src.Min, src.Max, true
			} else {
				dst.Min = min(dst.Min, src.Min)
				dst.Max = max(dst.Max, src.Max)
			}
		}
	case SinkSumF64:
		dst.SumF64 += src.SumF64
		dst.Count += src.Count
	case SinkMinMaxSumCountF64:
		dst.SumF64 += src.SumF64
		dst.Count += src.Count
		if src.HasMin {
			if !dst.HasMin {
				dst.MinF64, dst.MaxF64, dst.HasMin = src.MinF64, src.MaxF64, true
			} else {
				if src.MinF64 < dst.MinF64 {
					dst.MinF64 = src.MinF64
				}
				if src.MaxF64 > dst.MaxF64 {
					dst.MaxF64 = src.MaxF64
				}
			}
		}
	case SinkMultiAgg:
		dst.Count += src.Count
		for ai, a := range prog.Aggs {
			d := &dst.AggResults[ai]
			s := &src.AggResults[ai]
			switch a.Op {
			case AggCount:
				d.Count += s.Count
			case AggSumI64:
				d.SumI64 += s.SumI64
				d.Count += s.Count
				d.HasVal = d.HasVal || s.HasVal
			case AggMinI64:
				if s.HasVal {
					if !d.HasVal || s.MinI64 < d.MinI64 {
						d.MinI64 = s.MinI64
					}
					d.HasVal = true
					d.Count += s.Count
				}
			case AggMaxI64:
				if s.HasVal {
					if !d.HasVal || s.MaxI64 > d.MaxI64 {
						d.MaxI64 = s.MaxI64
					}
					d.HasVal = true
					d.Count += s.Count
				}
			case AggSumF64:
				d.SumF64 += s.SumF64
				d.Count += s.Count
				d.HasVal = d.HasVal || s.HasVal
			case AggMinF64:
				if s.HasVal {
					if !d.HasVal || s.MinF64 < d.MinF64 {
						d.MinF64 = s.MinF64
					}
					d.HasVal = true
					d.Count += s.Count
				}
			case AggMaxF64:
				if s.HasVal {
					if !d.HasVal || s.MaxF64 > d.MaxF64 {
						d.MaxF64 = s.MaxF64
					}
					d.HasVal = true
					d.Count += s.Count
				}
			}
		}
	}
}

func checkInputColumns(vp *VerifiedProgram, in *EvalInput) error {
	if vp == nil || in == nil || in.RowCount < 0 {
		return ErrBounds
	}
	if in.RowCount == 0 {
		return nil
	}
	needWords := (in.RowCount + 63) >> 6
	for c := range vp.Program.NumCols {
		bit := uint32(1) << uint(c)
		if (vp.UsedCol & bit) == 0 {
			continue
		}
		if (vp.F64ColMask & bit) != 0 {
			if len(in.F64Cols[c]) < in.RowCount {
				return ErrBounds
			}
		} else if (vp.CompressedColMask & bit) != 0 {
			needBytes := (in.RowCount*int(vp.CompressedColWidth[c]) + 7) >> 3
			if len(in.CompressedCols[c]) < needBytes {
				return ErrBounds
			}
		} else if len(in.Cols[c]) < in.RowCount {
			return ErrBounds
		}
		if len(in.ColNulls[c]) > 0 && len(in.ColNulls[c]) < needWords {
			return ErrBounds
		}
	}
	if vp.UsesBitset && in.BitsetBits > uint64(len(in.Bitset))*64 {
		return ErrBounds
	}
	if vp.BitsetSlotMask != 0 {
		for s := range MaxBitsets {
			if (vp.BitsetSlotMask&(1<<uint8(s))) != 0 && in.BitsetSlotsBits[s] > uint64(len(in.Bitsets[s]))*64 {
				return ErrBounds
			}
		}
	}
	return nil
}

// EvalFilterAgg executes a filter+aggregate query in adaptive morsels:
//  1. Zone-map pruning via PartialEvalInto skips provably FALSE/NULL morsels.
//  2. An L1-resident selectivity probe evaluates the filter into off-heap
//     Indices from OffHeapScratchPool.
//  3. When selectivity < LateMatSelectivity, payload columns are gathered only
//     for matching rows (late materialization).
//  4. Otherwise, the morsel runs through the fused single-pass SIMD kernel.
func (ae *AdaptiveExecutor) EvalFilterAgg(filterProg *Program, aggProg *Program, in *EvalInput, res *EvalResult) error {
	if ae == nil || aggProg == nil || in == nil || res == nil {
		return ErrBounds
	}
	if ae.closed.Load() {
		return ErrCacheClosed
	}
	if !isAdaptiveAggSink(aggProg.Sink) {
		return ErrInvalidIR
	}

	*res = EvalResult{}

	aggVP, err := VerifyIR(aggProg)
	if err != nil {
		return err
	}
	if err := checkInputColumns(aggVP, in); err != nil {
		return err
	}

	var filterIdxProg *Program
	var filterVP *VerifiedProgram
	if filterProg != nil && filterProg.FilterNode >= 0 {
		filterIdxProg = deriveFilterIndexProg(filterProg)
	} else if aggProg.FilterNode >= 0 {
		filterIdxProg = deriveFilterIndexProg(aggProg)
	}
	if filterIdxProg != nil {
		filterVP, err = VerifyIR(filterIdxProg)
		if err != nil {
			return err
		}
		if err := checkInputColumns(filterVP, in); err != nil {
			return err
		}
	}

	if in.RowCount == 0 {
		return nil
	}

	var dceNodes [MaxOps]Node
	aggNoFilter := stripFilterProg(aggProg)
	aggNoFilter, _ = aggNoFilter.optimizeCore(nil, dceNodes[:0])
	aggNoFilterVP, err := VerifyIR(&aggNoFilter)
	if err != nil {
		aggNoFilter = stripFilterProg(aggProg)
		aggNoFilterVP, err = VerifyIR(&aggNoFilter)
		if err != nil {
			return err
		}
	}

	var fusedVP *VerifiedProgram
	if filterVP != nil {
		if aggProg.FilterNode >= 0 {
			fusedVP = aggVP
		} else if fp, ok := fuseFilterIntoAgg(filterIdxProg, aggProg); ok {
			if fvp, ferr := VerifyIR(fp); ferr == nil {
				fusedVP = fvp
			}
		}
	} else {
		fusedVP = aggNoFilterVP
	}

	sc, err := ae.scratchPool.Get()
	if err != nil {
		return err
	}
	defer ae.scratchPool.Put(sc)

	if filterVP != nil && len(sc.Indices) == 0 {
		return ErrBounds
	}

	gb := ae.gatherPool.Get()
	defer ae.gatherPool.Put(gb)

	var peNodes [MaxOps]Node
	var morselIn EvalInput
	var subIn EvalInput
	var gatherIn EvalInput
	var subRes EvalResult
	var morselRes EvalResult

	morselSize := ae.cfg.MorselRows
	hasCompressed := (aggNoFilterVP.CompressedColMask != 0) || (filterVP != nil && filterVP.CompressedColMask != 0)

	morselIdx := 0
	for off := 0; off < in.RowCount; off += morselSize {
		chunk := min(morselSize, in.RowCount-off)
		ae.morselsTotal.Add(1)

		status := BlockPartial
		if filterVP == nil {
			status = BlockAllMatch
		} else if zmCols, ok := ae.zoneMapFor(morselIdx); ok {
			_, status = PartialEvalInto(filterVP, zmCols, peNodes[:0])
		}
		morselIdx++

		if status == BlockSkip {
			ae.morselsZoneSkipped.Add(1)
			continue
		}

		// No filter (or zone map proved 100% match): run direct unfiltered agg.
		if status == BlockAllMatch {
			buildMorselInput(in, aggNoFilterVP.UsedCol, aggNoFilterVP.F64ColMask, off, chunk, &gb.shiftNull, &morselIn)
			morselRes = EvalResult{}
			if err := ae.cache.EvalVerified(aggNoFilterVP, &morselIn, &morselRes); err != nil {
				return err
			}
			mergeAggResult(res, &morselRes, aggProg)
			ae.morselsDirectSIMD.Add(1)
			ae.rowsScanned.Add(uint64(chunk))
			ae.rowsMatched.Add(uint64(chunk))
			continue
		}

		// Compressed columns bypass late-mat gather so packed decoders stay intact.
		if hasCompressed && fusedVP != nil {
			buildMorselInput(in, fusedVP.UsedCol, fusedVP.F64ColMask, off, chunk, &gb.shiftNull, &morselIn)
			morselRes = EvalResult{}
			if err := ae.cache.EvalVerified(fusedVP, &morselIn, &morselRes); err != nil {
				return err
			}
			mergeAggResult(res, &morselRes, aggProg)
			ae.morselsDirectSIMD.Add(1)
			ae.rowsScanned.Add(uint64(chunk))
			ae.rowsMatched.Add(morselRes.Count)
			continue
		}

		// Adaptive selectivity probe on the leading L1-resident sub-block.
		subCap := len(sc.Indices)
		probeRows := min(chunk, subCap)
		buildMorselInput(in, filterVP.UsedCol, filterVP.F64ColMask, off, probeRows, &gb.shiftNull, &subIn)
		subIn.RowBase = 0
		subIn.OutIndices = sc.Indices[:probeRows]
		subRes = EvalResult{}
		if err := ae.cache.EvalVerified(filterVP, &subIn, &subRes); err != nil {
			return err
		}
		probeMatched := subRes.Count
		selectivity := float64(probeMatched) / float64(probeRows)

		if selectivity < ae.cfg.LateMatSelectivity || fusedVP == nil {
			// Late materialization: only gather payload columns for passing rows.
			var morselMatched uint64 = probeMatched
			if probeMatched > 0 {
				gatherPayloadCols(in, aggNoFilterVP.UsedCol, aggNoFilterVP.F64ColMask, off, sc.Indices[:probeMatched], gb, &gatherIn)
				morselRes = EvalResult{}
				if err := ae.cache.EvalVerified(aggNoFilterVP, &gatherIn, &morselRes); err != nil {
					return err
				}
				mergeAggResult(res, &morselRes, aggProg)
			}
			for subOff := off + probeRows; subOff < off+chunk; subOff += subCap {
				sub := min(subCap, off+chunk-subOff)
				buildMorselInput(in, filterVP.UsedCol, filterVP.F64ColMask, subOff, sub, &gb.shiftNull, &subIn)
				subIn.RowBase = 0
				subIn.OutIndices = sc.Indices[:sub]
				subRes = EvalResult{}
				if err := ae.cache.EvalVerified(filterVP, &subIn, &subRes); err != nil {
					return err
				}
				matched := subRes.Count
				morselMatched += matched
				if matched > 0 {
					gatherPayloadCols(in, aggNoFilterVP.UsedCol, aggNoFilterVP.F64ColMask, subOff, sc.Indices[:matched], gb, &gatherIn)
					morselRes = EvalResult{}
					if err := ae.cache.EvalVerified(aggNoFilterVP, &gatherIn, &morselRes); err != nil {
						return err
					}
					mergeAggResult(res, &morselRes, aggProg)
				}
			}
			ae.morselsLateMat.Add(1)
			ae.rowsScanned.Add(uint64(chunk))
			ae.rowsMatched.Add(morselMatched)
			continue
		}

		// High selectivity: run direct fused SIMD over the full morsel.
		buildMorselInput(in, fusedVP.UsedCol, fusedVP.F64ColMask, off, chunk, &gb.shiftNull, &morselIn)
		morselRes = EvalResult{}
		if err := ae.cache.EvalVerified(fusedVP, &morselIn, &morselRes); err != nil {
			return err
		}
		mergeAggResult(res, &morselRes, aggProg)
		ae.morselsDirectSIMD.Add(1)
		ae.rowsScanned.Add(uint64(chunk))
		ae.rowsMatched.Add(morselRes.Count)
	}
	return nil
}

func allGroupKeysDense(keys []int64, nulls []uint64, off, chunk, denseCap int) bool {
	capU := uint64(denseCap)
	end := off + chunk
	if len(nulls) == 0 {
		for i := off; i < end; i++ {
			if uint64(keys[i]) >= capU {
				return false
			}
		}
		return true
	}
	for i := off; i < end; i++ {
		if (nulls[i>>6] & (uint64(1) << uint(i&63))) != 0 {
			continue
		}
		if uint64(keys[i]) >= capU {
			return false
		}
	}
	return true
}

func findCountStarAgg(aggs []AggSpec) int {
	for i, a := range aggs {
		if a.Op == AggCount && a.ValueNode == -1 {
			return i
		}
	}
	return -1
}

func clearMultiAggScratch(sc *PipelineScratch, aggs []AggSpec, n int, clearHashCounts bool) {
	if clearHashCounts && len(sc.HashCounts) >= n {
		clear(sc.HashCounts[:n])
	}
	for ai, a := range aggs {
		clear(sc.HashAggCounts[ai][:n])
		if a.Op == AggSumI64 && len(sc.HashAggVals[ai]) >= n {
			clear(sc.HashAggVals[ai][:n])
		}
	}
	sc.hashTouchedValid = false
	sc.hashTouchedLen = 0
}

func scratchSupportsMultiAgg(sc *PipelineScratch, nAggs int) bool {
	if sc == nil || len(sc.HashKeys) == 0 || (len(sc.HashKeys)&(len(sc.HashKeys)-1)) != 0 {
		return false
	}
	hCap := len(sc.HashKeys)
	if len(sc.HashCounts) < hCap {
		return false
	}
	for ai := range nAggs {
		if len(sc.HashAggCounts[ai]) < hCap || len(sc.HashAggVals[ai]) < hCap {
			return false
		}
	}
	return true
}

func (ae *AdaptiveExecutor) acquireMultiAggScratch(minGroups, nAggs int) (sc *PipelineScratch, owned bool, err error) {
	if minGroups <= 0 {
		sc, err = ae.scratchPool.Get()
		if err != nil {
			return nil, false, err
		}
		if scratchSupportsMultiAgg(sc, nAggs) {
			return sc, false, nil
		}
		ae.scratchPool.Put(sc)
		slabCap := max(nextPow2Int(ae.cfg.DenseMaxGroups*2), 1024)
		sc, err = NewOffHeapMultiAggPipelineScratch(ae.scratchPool.alloc, slabCap, nAggs, 0)
		return sc, true, err
	}
	sc, err = NewOffHeapMultiAggPipelineScratch(ae.scratchPool.alloc, nextPow2Int(minGroups), nAggs, 0)
	return sc, true, err
}

func (ae *AdaptiveExecutor) releaseScratch(sc *PipelineScratch, owned bool) {
	if sc == nil {
		return
	}
	if owned {
		_ = sc.Close()
		return
	}
	ae.scratchPool.Put(sc)
}

func bindHashScratch(in *EvalInput, sc *PipelineScratch, prog *Program) {
	hCap := len(sc.HashKeys)
	in.HashKeys = sc.HashKeys[:hCap]
	if prog.HasGroupCol2 {
		in.HashKeys2 = sc.HashKeys2[:hCap]
	}
	in.HashCounts = sc.HashCounts[:hCap]
	if len(sc.HashTouched) >= hCap {
		in.HashTouched = sc.HashTouched[:hCap]
	} else {
		in.HashTouched = sc.HashTouched
	}
	for ai := range prog.Aggs {
		in.HashAggVals[ai] = sc.HashAggVals[ai][:hCap]
		in.HashAggCounts[ai] = sc.HashAggCounts[ai][:hCap]
	}
}

func bindDenseScratch(in *EvalInput, sc *PipelineScratch, prog *Program, denseCap int) {
	for ai := range prog.Aggs {
		in.HashAggVals[ai] = sc.HashAggVals[ai][:denseCap]
		in.HashAggCounts[ai] = sc.HashAggCounts[ai][:denseCap]
	}
}

// spillDenseToHash migrates every populated direct-indexed dense slot in
// [0, denseCap) into an off-heap open-addressed hash table, preserving exact
// per-group counts, sums, mins, and maxes.
func spillDenseToHash(dense, hash *PipelineScratch, prog *Program, denseCap int) uint64 {
	hCap := uint64(len(hash.HashKeys))
	hMask := hCap - 1
	countStarIdx := findCountStarAgg(prog.Aggs)
	clearMultiAggScratch(hash, prog.Aggs, int(hCap), true)

	var groups uint64
	for g := range denseCap {
		var rowCnt uint64
		hasAny := false
		for ai := range prog.Aggs {
			c := dense.HashAggCounts[ai][g]
			if c > 0 {
				hasAny = true
				if c > rowCnt {
					rowCnt = c
				}
			}
		}
		if !hasAny {
			continue
		}
		if countStarIdx >= 0 {
			rowCnt = dense.HashAggCounts[countStarIdx][g]
		}
		key := int64(g)
		slot := HashMix64(uint64(key)) & hMask
		for hash.HashCounts[slot] != 0 {
			slot = (slot + 1) & hMask
		}
		hash.HashKeys[slot] = key
		hash.HashCounts[slot] = rowCnt
		for ai := range prog.Aggs {
			hash.HashAggCounts[ai][slot] = dense.HashAggCounts[ai][g]
			hash.HashAggVals[ai][slot] = dense.HashAggVals[ai][g]
		}
		if int(groups) < len(hash.HashTouched) {
			hash.HashTouched[groups] = uint32(slot)
		}
		groups++
	}
	return groups
}

// EvalGroupedMultiAgg executes a SinkGroupMultiAgg or SinkHashGroupMultiAgg
// program using off-heap scratch from ScratchPool. For single-column GROUP BY
// it starts in zero-hash direct-indexed SinkGroupMultiAgg mode and seamlessly
// spills to off-heap SinkHashGroupMultiAgg when any non-NULL group key falls
// outside [0, DenseMaxGroups) (preserving exact accumulated counts, sums, mins,
// and maxes). On hash table overflow it grows the off-heap slab and replays in
// hash mode so no group is ever lost or double-counted.
func (ae *AdaptiveExecutor) EvalGroupedMultiAgg(prog *Program, in *EvalInput, res *EvalResult, out *AdaptiveGroupResult) error {
	if ae == nil || prog == nil || in == nil || res == nil || out == nil {
		return ErrBounds
	}
	if ae.closed.Load() {
		return ErrCacheClosed
	}
	if prog.Sink != SinkGroupMultiAgg && prog.Sink != SinkHashGroupMultiAgg {
		return ErrInvalidIR
	}

	out.Release()
	*res = EvalResult{}

	origVP, err := VerifyIR(prog)
	if err != nil {
		return err
	}
	if err := checkInputColumns(origVP, in); err != nil {
		return err
	}
	if origVP.Program.HasGroupCol2 && origVP.Program.GroupCol2 >= 0 {
		if len(in.Cols[origVP.Program.GroupCol2]) < in.RowCount {
			return ErrBounds
		}
	}
	if in.RowCount == 0 {
		return nil
	}

	sc, owned, err := ae.acquireMultiAggScratch(0, len(prog.Aggs))
	if err != nil {
		return err
	}

	denseCap := min(ae.cfg.DenseMaxGroups, len(sc.HashKeys))
	if prog.Sink == SinkGroupMultiAgg && prog.MaxGroups > 0 && prog.MaxGroups < denseCap {
		denseCap = prog.MaxGroups
	}

	hashProg := prog.clone()
	hashProg.Sink = SinkHashGroupMultiAgg
	hashProg.MaxGroups = 0
	hashVP, err := VerifyIR(&hashProg)
	if err != nil {
		ae.releaseScratch(sc, owned)
		return err
	}

	var denseVP *VerifiedProgram
	if !prog.HasGroupCol2 && denseCap > 0 {
		denseProg := prog.clone()
		denseProg.Sink = SinkGroupMultiAgg
		denseProg.MaxGroups = denseCap
		denseProg.HasGroupCol2 = false
		denseProg.GroupCol2 = -1
		if dvp, derr := VerifyIR(&denseProg); derr == nil {
			denseVP = dvp
		}
	}

	gb := ae.gatherPool.Get()
	defer ae.gatherPool.Put(gb)

	var peNodes [MaxOps]Node
	var morselIn EvalInput

	isHash := denseVP == nil
	if isHash {
		clearMultiAggScratch(sc, prog.Aggs, len(sc.HashKeys), true)
	} else {
		clearMultiAggScratch(sc, prog.Aggs, denseCap, false)
	}

	morselSize := ae.cfg.MorselRows
	grpCol := prog.GroupCol
	grpNulls := in.ColNulls[grpCol]
	if (in.ColNoNullMask & (uint32(1) << uint(grpCol))) != 0 {
		grpNulls = nil
	}

	replayFromStart := func(newCap int) error {
		nsc, nOwned, aerr := ae.acquireMultiAggScratch(newCap, len(prog.Aggs))
		if aerr != nil {
			return aerr
		}
		ae.releaseScratch(sc, owned)
		sc, owned = nsc, nOwned
		isHash = true
		*res = EvalResult{}
		clearMultiAggScratch(sc, prog.Aggs, len(sc.HashKeys), true)
		return nil
	}

	for attempt := 0; ; attempt++ {
		overflow := false
		morselIdx := 0
		for off := 0; off < in.RowCount; off += morselSize {
			chunk := min(morselSize, in.RowCount-off)
			if attempt == 0 {
				ae.morselsTotal.Add(1)
			}

			if origVP.Program.FilterNode >= 0 {
				if zmCols, ok := ae.zoneMapFor(morselIdx); ok {
					if _, status := PartialEvalInto(origVP, zmCols, peNodes[:0]); status == BlockSkip {
						if attempt == 0 {
							ae.morselsZoneSkipped.Add(1)
						}
						morselIdx++
						continue
					}
				}
			}
			morselIdx++

			if !isHash && !allGroupKeysDense(in.Cols[grpCol], grpNulls, off, chunk, denseCap) {
				// Spill direct-indexed dense state into a fresh off-heap hash slab.
				minHashCap := max(nextPow2Int(denseCap*2), len(sc.HashKeys))
				hsc, hOwned, aerr := ae.acquireMultiAggScratch(0, len(prog.Aggs))
				if aerr != nil {
					ae.releaseScratch(sc, owned)
					return aerr
				}
				if len(hsc.HashKeys) < minHashCap {
					ae.releaseScratch(hsc, hOwned)
					hsc, hOwned, aerr = ae.acquireMultiAggScratch(minHashCap, len(prog.Aggs))
					if aerr != nil {
						ae.releaseScratch(sc, owned)
						return aerr
					}
				}
				migrated := spillDenseToHash(sc, hsc, prog, denseCap)
				ae.releaseScratch(sc, owned)
				sc, owned = hsc, hOwned
				isHash = true
				res.HashGroups = migrated
				res.HashTouchedLen = migrated
				ae.denseSpillsToHash.Add(1)
			}

			if isHash {
				buildMorselInput(in, hashVP.UsedCol, hashVP.F64ColMask, off, chunk, &gb.shiftNull, &morselIn)
				bindHashScratch(&morselIn, sc, &hashProg)
				if err := ae.cache.EvalVerified(hashVP, &morselIn, res); err != nil {
					ae.releaseScratch(sc, owned)
					return err
				}
				if res.HashOverflow {
					overflow = true
					break
				}
			} else {
				buildMorselInput(in, denseVP.UsedCol, denseVP.F64ColMask, off, chunk, &gb.shiftNull, &morselIn)
				bindDenseScratch(&morselIn, sc, &denseVP.Program, denseCap)
				if err := ae.cache.EvalVerified(denseVP, &morselIn, res); err != nil {
					ae.releaseScratch(sc, owned)
					return err
				}
			}
			if attempt == 0 {
				ae.morselsDirectSIMD.Add(1)
				ae.rowsScanned.Add(uint64(chunk))
			}
		}

		if !overflow {
			break
		}
		if attempt >= 8 {
			break
		}
		nextCap := max(len(sc.HashKeys)*2, nextPow2Int(in.RowCount*2))
		if nextCap <= len(sc.HashKeys) {
			nextCap = len(sc.HashKeys) * 2
		}
		if err := replayFromStart(nextCap); err != nil {
			ae.releaseScratch(sc, owned)
			return err
		}
	}

	if attemptDone := res.Count; attemptDone > 0 {
		ae.rowsMatched.Add(attemptDone)
	}

	out.sc = sc
	out.pool = ae.scratchPool
	out.ownedSlab = owned
	out.IsHash = isHash
	out.HashOverflow = res.HashOverflow

	if isHash {
		hCap := len(sc.HashKeys)
		out.GroupCount = int(res.HashGroups)
		out.HashKeys = sc.HashKeys[:hCap]
		if prog.HasGroupCol2 {
			out.HashKeys2 = sc.HashKeys2[:hCap]
		}
		out.HashCounts = sc.HashCounts[:hCap]
		for ai := range prog.Aggs {
			out.HashVals[ai] = sc.HashAggVals[ai][:hCap]
			out.HashAggCounts[ai] = sc.HashAggCounts[ai][:hCap]
		}
		if !res.HashOverflow && int(res.HashTouchedLen) <= len(sc.HashTouched) {
			sc.hashTouchedValid = true
			sc.hashTouchedLen = int(res.HashTouchedLen)
		}
	} else {
		groupCount := 0
		for g := range denseCap {
			for ai := range prog.Aggs {
				if sc.HashAggCounts[ai][g] > 0 {
					groupCount++
					break
				}
			}
		}
		out.GroupCount = groupCount
		for ai, a := range prog.Aggs {
			out.DenseCounts[ai] = sc.HashAggCounts[ai][:denseCap]
			if a.Op != AggCount {
				out.DenseVals[ai] = sc.HashAggVals[ai][:denseCap]
			}
		}
	}
	return nil
}
