package exprjit

import (
	"fmt"
	"math"
	"math/bits"
	"runtime"
)

// pipelineWireMorselRows is the default chunk size for PipelineSinkDirectPGv3.
// Kept a multiple of 64 so ColNulls bitmaps slice cleanly on uint64 word
// boundaries while holding passing indices comfortably inside L1 cache.
const pipelineWireMorselRows = 1024

// PipelineSinkKind selects the terminal operator fused into a CompiledPipeline.
type PipelineSinkKind uint8

const (
	PipelineSinkInvalid PipelineSinkKind = iota
	// PipelineSinkCount counts rows passing FilterNode.
	PipelineSinkCount
	// PipelineSinkSumI64 sums non-NULL int64 ValueNode results for passing rows.
	PipelineSinkSumI64
	// PipelineSinkHashGroupSum aggregates non-NULL int64 ValueNode sums per GroupCol key.
	PipelineSinkHashGroupSum
	// PipelineSinkTopKF64 retains the highest-scoring non-NULL, non-NaN float64 rows,
	// sorted descending by score with lowest row index winning exact ties.
	PipelineSinkTopKF64
	// PipelineSinkDirectPGv3 streams passing rows directly into caller-owned
	// PostgreSQL v3 DataRow ('D') wire bytes.
	PipelineSinkDirectPGv3
	// PipelineSinkHashGroupMinMaxSumCount aggregates MIN/MAX/SUM/COUNT per GroupCol key.
	PipelineSinkHashGroupMinMaxSumCount
	// PipelineSinkMultiAgg computes multiple fused aggregates in a single scan pass.
	PipelineSinkMultiAgg
)

// PipelineWireColKind selects the typed column source for PipelineSinkDirectPGv3.
type PipelineWireColKind uint8

const (
	WireColInvalid PipelineWireColKind = iota
	WireColInt64
	WireColFloat64
	WireColBool
	WireColBytes
)

// PipelineWireCol describes one projected column emitted into PGv3 DataRow ('D') frames.
type PipelineWireCol struct {
	ColIdx int
	Kind   PipelineWireColKind
	Binary bool // ignored for WireColBytes (emitted as raw length-prefixed bytes)
}

// PipelineSpec defines a fused whole-query execution pipeline:
// Scan -> Filter / JSONB / TIN-BM25 Bitset -> SemiJoin Bitset -> Terminal Sink.
//
// Nodes must follow the same topological SSA rules as Program (len(Nodes) >= 1).
// Pass FilterNode = -1 to accept all rows.
type PipelineSpec struct {
	NumCols      int
	Nodes        []Node
	FilterNode   int
	ValueNode    int
	GroupCol     int
	GroupCol2    int
	HasGroupCol2 bool
	MaxGroups    int // optional power-of-2 capacity hint/floor for PipelineSinkHashGroupSum
	TopK         int // required (> 0) for PipelineSinkTopKF64
	Sink         PipelineSinkKind
	Aggs         []AggSpec         // required (1..MaxAggs) for PipelineSinkMultiAgg
	WireCols     []PipelineWireCol // required (1..65535) for PipelineSinkDirectPGv3
}

// PipelineCols supplies borrowed columnar buffers for one pipeline execution.
// ColNulls uses LSB-first 64-bit word masks where bit 1 marks SQL NULL.
type PipelineCols struct {
	RowCount      int
	Cols          [MaxCols][]int64
	F64Cols       [MaxCols][]float64
	ColNulls      [MaxCols][]uint64
	ColNoNullMask uint32
	ParamsI64     [MaxParams]int64
	ParamsF64     [MaxParams]float64
	BytesCols     [MaxCols][][]byte
}

// PipelineBitsets supplies optional read-only bitmaps probed by OpBitsetLookup
// (semi-join) and OpBitsetSlot (JSONB / TIN-BM25 posting bitsets).
type PipelineBitsets struct {
	SemiJoin     []uint64
	SemiJoinBits uint64
	Slots        [MaxBitsets][]uint64
	SlotBits     [MaxBitsets]uint64
}

// PipelineScratch holds caller-owned reusable working storage across ExecInto
// calls so warm pipeline execution performs 0 heap allocations.
type PipelineScratch struct {
	Indices          []uint32
	HashKeys         []int64
	HashKeys2        []int64
	HashSums         []int64
	HashCounts       []uint64
	HashMins         []int64
	HashMaxs         []int64
	HashAggVals      [MaxAggs][]int64
	HashAggCounts    [MaxAggs][]uint64
	HashTouched      []uint32
	hashTouchedValid bool
	hashTouchedLen   int
	TopKIdx          []int32
	TopKScore        []float64
	EvalIn           EvalInput
	EvalRes          EvalResult
	leaseBox         *offHeapLeaseBox
	cleanup          runtime.Cleanup
	offHeap          bool
}

// NewPipelineScratch allocates reusable scratch buffers sized for morsel wire
// emission, hash aggregation (maxGroups rounded up to a power of 2 when > 0),
// and Top-K retention (when topK > 0).
func NewPipelineScratch(maxGroups, topK int) *PipelineScratch {
	s := &PipelineScratch{
		Indices: make([]uint32, pipelineWireMorselRows),
	}
	if maxGroups > 0 {
		capPow2 := nextPow2Int(maxGroups)
		s.HashKeys = make([]int64, capPow2)
		s.HashKeys2 = make([]int64, capPow2)
		s.HashSums = make([]int64, capPow2)
		s.HashCounts = make([]uint64, capPow2)
		s.HashMins = make([]int64, capPow2)
		s.HashMaxs = make([]int64, capPow2)
		s.HashTouched = make([]uint32, capPow2)
	}
	if topK > 0 {
		s.TopKIdx = make([]int32, topK)
		s.TopKScore = make([]float64, topK)
	}
	return s
}

func nextPow2Int(n int) int {
	if n <= 1 {
		return 1
	}
	u := uint(n - 1)
	shift := bits.Len(u)
	if shift >= bits.UintSize-1 {
		return 1 << (bits.UintSize - 2)
	}
	return 1 << shift
}

// PipelineResult reports summary outputs produced by CompiledPipeline.ExecInto.
// For PipelineSinkDirectPGv3, Wire aliases the caller's dst buffer (growing only
// if cap(dst) is insufficient).
type PipelineResult struct {
	Count        uint64
	SumI64       int64
	HashGroups   int
	AggResults   [MaxAggs]AggResult
	TopKLen      int
	Wire         []byte
	WireBytes    int
	WireRows     int
	HashOverflow bool
	UsedNative   bool
}

// CompiledPipeline is an immutable handle to a verified fused query pipeline
// backed by vibeexpr's multi-arch CodeCache (or pure-Go portable fallback
// when cache is nil or native execution is unavailable). Safe for concurrent
// ExecInto calls using separate PipelineScratch instances per goroutine.
type CompiledPipeline struct {
	vp       *VerifiedProgram
	compiled *CompiledProgram // nil when compiled with cache == nil (portable fallback)
	wireCols []PipelineWireCol
	topK     int
	minGroup int
	sink     PipelineSinkKind
	hasWire  bool
}

// CompilePipeline validates spec fail-closed, verifies the underlying SSA DAG,
// and compiles it through cache (when non-nil) into a reusable CompiledPipeline.
func CompilePipeline(cache *CodeCache, spec PipelineSpec) (*CompiledPipeline, error) {
	var irSink SinkKind
	switch spec.Sink {
	case PipelineSinkCount:
		irSink = SinkCount
	case PipelineSinkSumI64:
		irSink = SinkSumI64
	case PipelineSinkHashGroupSum:
		irSink = SinkHashGroupSum
	case PipelineSinkTopKF64:
		irSink = SinkTopKF64
	case PipelineSinkDirectPGv3:
		irSink = SinkFilterIndices
	case PipelineSinkHashGroupMinMaxSumCount:
		irSink = SinkHashGroupMinMaxSumCount
	case PipelineSinkMultiAgg:
		irSink = SinkMultiAgg
	default:
		return nil, fmt.Errorf("%w: invalid pipeline sink %d", ErrInvalidIR, spec.Sink)
	}

	if spec.MaxGroups < 0 {
		return nil, fmt.Errorf("%w: negative MaxGroups %d", ErrInvalidIR, spec.MaxGroups)
	}
	if spec.Sink == PipelineSinkTopKF64 {
		if spec.TopK <= 0 {
			return nil, fmt.Errorf("%w: PipelineSinkTopKF64 requires TopK > 0, got %d", ErrInvalidIR, spec.TopK)
		}
	} else if spec.TopK != 0 {
		return nil, fmt.Errorf("%w: TopK must be 0 for sink %d", ErrInvalidIR, spec.Sink)
	}

	var wireCols []PipelineWireCol
	if spec.Sink == PipelineSinkDirectPGv3 {
		if len(spec.WireCols) == 0 || len(spec.WireCols) > math.MaxUint16 {
			return nil, fmt.Errorf("%w: WireCols count %d out of [1,%d]", ErrInvalidIR, len(spec.WireCols), math.MaxUint16)
		}
		wireCols = make([]PipelineWireCol, len(spec.WireCols))
		for i, wc := range spec.WireCols {
			if wc.ColIdx < 0 || wc.ColIdx >= MaxCols {
				return nil, fmt.Errorf("%w: WireCols[%d].ColIdx %d out of [0,%d)", ErrInvalidIR, i, wc.ColIdx, MaxCols)
			}
			switch wc.Kind {
			case WireColInt64, WireColInt4, WireColInt2, WireColFloat64, WireColBool, WireColBytes:
			default:
				return nil, fmt.Errorf("%w: WireCols[%d] invalid kind %d", ErrInvalidIR, i, wc.Kind)
			}
			wireCols[i] = wc
		}
	} else if len(spec.WireCols) != 0 {
		return nil, fmt.Errorf("%w: WireCols must be empty for sink %d", ErrInvalidIR, spec.Sink)
	}

	prog := Program{
		Nodes:        spec.Nodes,
		NumCols:      spec.NumCols,
		FilterNode:   spec.FilterNode,
		ValueNode:    spec.ValueNode,
		GroupCol:     spec.GroupCol,
		GroupCol2:    spec.GroupCol2,
		HasGroupCol2: spec.HasGroupCol2,
		MaxGroups:    spec.MaxGroups,
		Sink:         irSink,
		Aggs:         spec.Aggs,
	}

	return cache.compilePipeline(&prog, &spec, wireCols)
}

// Single VerifyIR pass shared by pipeline metadata and CodeCache compilation.
// A nil cache selects the interpreter.
func (cache *CodeCache) compilePipeline(prog *Program, spec *PipelineSpec, wireCols []PipelineWireCol) (*CompiledPipeline, error) {
	vp, err := VerifyIR(prog)
	if err != nil {
		return nil, err
	}
	var compiled *CompiledProgram
	if cache != nil {
		compiled, err = cache.compileVerified(vp)
		if err != nil {
			return nil, err
		}
	}

	return &CompiledPipeline{
		sink:     spec.Sink,
		vp:       vp,
		compiled: compiled,
		topK:     spec.TopK,
		minGroup: spec.MaxGroups,
		wireCols: wireCols,
		hasWire:  spec.Sink == PipelineSinkDirectPGv3,
	}, nil
}

// Info returns compile-time backend selection and SIMD diagnostic metadata.
func (cp *CompiledPipeline) Info() CompileInfo {
	if cp == nil {
		return baseCompileInfo(nil)
	}
	if cp.compiled != nil {
		return cp.compiled.Info()
	}
	info := baseCompileInfo(cp.vp)
	info.SIMDRejectReason = "pipeline compiled without CodeCache (interpreted)"
	return info
}

// CompileStats returns JIT compilation timing and backend telemetry for cp.
func (cp *CompiledPipeline) CompileStats() CompileStats {
	if cp == nil || cp.compiled == nil {
		return CompileStats{Backend: "scalar"}
	}
	return cp.compiled.CompileStats()
}

// Explain returns a formatted multi-line summary of the selected pipeline plan.
func (cp *CompiledPipeline) Explain() string {
	return cp.Info().Format()
}

// IsNative reports whether cp executes verified native machine code for its
// compiled filter/aggregate/group/index stage.
func (cp *CompiledPipeline) IsNative() bool {
	return cp != nil && cp.compiled != nil && cp.compiled.IsNative()
}

// Release drops this pipeline's reference to the underlying CodeCache entry.
// Safe to call multiple times or on a nil receiver.
func (cp *CompiledPipeline) Release() {
	if cp != nil && cp.compiled != nil {
		cp.compiled.Release()
	}
}

func (cp *CompiledPipeline) evalStage(in *EvalInput, res *EvalResult) error {
	if cp.compiled != nil {
		return cp.compiled.Eval(in, res)
	}
	if err := cp.vp.CheckBounds(in); err != nil {
		return err
	}
	p := &cp.vp.Program
	if p.Sink == SinkTopKF64 {
		return p.evalTopKF64Fast(in, res)
	}
	if p.evalFallbackFastNoNull(in, res) {
		return nil
	}
	return EvalInterpreted(p, in, res)
}

func (cp *CompiledPipeline) bindBitsets(in *EvalInput, bitsets *PipelineBitsets) {
	if bitsets != nil {
		in.Bitset = bitsets.SemiJoin
		in.BitsetBits = bitsets.SemiJoinBits
		in.Bitsets = bitsets.Slots
		in.BitsetSlotsBits = bitsets.SlotBits
		return
	}
	in.Bitset = nil
	in.BitsetBits = 0
	in.Bitsets = [MaxBitsets][]uint64{}
	in.BitsetSlotsBits = [MaxBitsets]uint64{}
}

// ExecInto runs cp over cols and optional bitsets using caller-owned scratch.
// For PipelineSinkDirectPGv3, PGv3 DataRow ('D') frames are appended directly
// onto dst and returned via PipelineResult.Wire. Performs 0 B/op and 0 allocs/op
// on warm calls when scratch and dst have sufficient capacity.
func (cp *CompiledPipeline) ExecInto(scratch *PipelineScratch, cols *PipelineCols, bitsets *PipelineBitsets, dst []byte) (PipelineResult, error) {
	if cp == nil || cp.vp == nil || scratch == nil || cols == nil {
		return PipelineResult{}, ErrBounds
	}
	rowCount := cols.RowCount
	if rowCount < 0 {
		return PipelineResult{}, ErrBounds
	}

	res := PipelineResult{
		Wire:       dst,
		UsedNative: cp.IsNative(),
	}

	if cp.hasWire {
		return cp.execWireInto(scratch, cols, bitsets, dst, res)
	}

	in := &scratch.EvalIn
	*in = EvalInput{
		RowCount:      rowCount,
		Cols:          cols.Cols,
		F64Cols:       cols.F64Cols,
		ColNulls:      cols.ColNulls,
		ColNoNullMask: cols.ColNoNullMask,
		ParamsI64:     cols.ParamsI64,
		ParamsF64:     cols.ParamsF64,
	}
	cp.bindBitsets(in, bitsets)

	evRes := &scratch.EvalRes
	*evRes = EvalResult{}

	switch cp.sink {
	case PipelineSinkHashGroupSum, PipelineSinkHashGroupMinMaxSumCount:
		hc := len(scratch.HashKeys)
		if hc == 0 || (hc&(hc-1)) != 0 || len(scratch.HashSums) < hc || len(scratch.HashCounts) < hc {
			return res, ErrBounds
		}
		if cp.sink == PipelineSinkHashGroupMinMaxSumCount && (len(scratch.HashMins) < hc || len(scratch.HashMaxs) < hc) {
			return res, ErrBounds
		}
		if cp.minGroup > 0 && hc < cp.minGroup {
			return res, ErrBounds
		}
		if scratch.hashTouchedValid && scratch.hashTouchedLen <= len(scratch.HashTouched) && scratch.hashTouchedLen*2 < hc {
			for _, slot := range scratch.HashTouched[:scratch.hashTouchedLen] {
				scratch.HashCounts[slot] = 0
			}
		} else {
			clear(scratch.HashCounts[:hc])
		}
		scratch.hashTouchedValid = false
		scratch.hashTouchedLen = 0
		in.HashKeys = scratch.HashKeys[:hc]
		if cp.vp.Program.HasGroupCol2 {
			if len(scratch.HashKeys2) < hc {
				return res, ErrBounds
			}
			in.HashKeys2 = scratch.HashKeys2[:hc]
		}
		in.HashSums = scratch.HashSums[:hc]
		in.HashCounts = scratch.HashCounts[:hc]
		if cp.sink == PipelineSinkHashGroupMinMaxSumCount {
			in.HashMins = scratch.HashMins[:hc]
			in.HashMaxs = scratch.HashMaxs[:hc]
		}
		if len(scratch.HashTouched) >= hc {
			in.HashTouched = scratch.HashTouched[:hc]
		} else if len(scratch.HashTouched) > 0 {
			in.HashTouched = scratch.HashTouched
		}
	case PipelineSinkTopKF64:
		if cp.topK <= 0 || len(scratch.TopKIdx) < cp.topK || len(scratch.TopKScore) < cp.topK {
			return res, ErrBounds
		}
		in.TopK = cp.topK
		in.OutTopKIdx = scratch.TopKIdx[:cp.topK]
		in.OutTopKScore = scratch.TopKScore[:cp.topK]
	}

	if rowCount == 0 {
		return res, nil
	}
	if err := cp.evalStage(in, evRes); err != nil {
		return res, err
	}

	res.Count = evRes.Count
	res.SumI64 = evRes.Sum
	res.HashOverflow = evRes.HashOverflow

	switch cp.sink {
	case PipelineSinkHashGroupSum, PipelineSinkHashGroupMinMaxSumCount:
		res.HashGroups = int(evRes.HashGroups)
		if !evRes.HashOverflow && int(evRes.HashTouchedLen) <= len(in.HashTouched) {
			scratch.hashTouchedValid = true
			scratch.hashTouchedLen = int(evRes.HashTouchedLen)
		}
	case PipelineSinkMultiAgg:
		res.AggResults = evRes.AggResults
	case PipelineSinkTopKF64:
		n := int(evRes.Count)
		if n > cp.topK {
			n = cp.topK
		}
		SortTopKF64Desc(scratch.TopKIdx[:n], scratch.TopKScore[:n])
		res.TopKLen = n
	}
	return res, nil
}

func (cp *CompiledPipeline) execWireInto(scratch *PipelineScratch, cols *PipelineCols, bitsets *PipelineBitsets, dst []byte, res PipelineResult) (PipelineResult, error) {
	rowCount := cols.RowCount
	if rowCount == 0 {
		return res, nil
	}
	if err := cols.validateWireCols(cp.wireCols); err != nil {
		return res, err
	}
	if len(scratch.Indices) == 0 {
		return res, ErrBounds
	}

	chunkSize := len(scratch.Indices)
	if rowCount > chunkSize {
		// Keep off aligned to 64 rows so ColNulls word slicing is exact.
		chunkSize &^= 63
		if chunkSize == 0 {
			return res, ErrBounds
		}
	}

	hasAnyWireNull := false
	for _, wc := range cp.wireCols {
		if len(cols.ColNulls[wc.ColIdx]) > 0 {
			hasAnyWireNull = true
			break
		}
	}

	in := &scratch.EvalIn
	*in = EvalInput{
		ColNoNullMask: cols.ColNoNullMask,
		ParamsI64:     cols.ParamsI64,
		ParamsF64:     cols.ParamsF64,
	}
	cp.bindBitsets(in, bitsets)
	evRes := &scratch.EvalRes

	numCols := cp.vp.Program.NumCols
	f64Mask := cp.vp.F64ColMask
	startLen := len(dst)
	out := dst
	var totalRows uint64

	for off := 0; off < rowCount; off += chunkSize {
		chunk := min(chunkSize, rowCount-off)
		end := off + chunk
		wordOff := off >> 6
		nWords := (chunk + 63) >> 6

		in.RowCount = chunk
		in.RowBase = off
		in.OutIndices = scratch.Indices[:chunk]

		for c := range numCols {
			if (f64Mask & (uint32(1) << uint(c))) != 0 {
				if len(cols.F64Cols[c]) < end {
					return res, ErrBounds
				}
				in.F64Cols[c] = cols.F64Cols[c][off:end]
				in.Cols[c] = nil
			} else {
				if len(cols.Cols[c]) < end {
					return res, ErrBounds
				}
				in.Cols[c] = cols.Cols[c][off:end]
				in.F64Cols[c] = nil
			}
			if len(cols.ColNulls[c]) > 0 {
				if len(cols.ColNulls[c]) < wordOff+nWords {
					return res, ErrBounds
				}
				in.ColNulls[c] = cols.ColNulls[c][wordOff : wordOff+nWords]
			} else {
				in.ColNulls[c] = nil
			}
		}

		*evRes = EvalResult{}
		if err := cp.evalStage(in, evRes); err != nil {
			res.Wire = out
			res.WireBytes = len(out) - startLen
			res.WireRows = int(totalRows)
			res.Count = totalRows
			return res, err
		}

		matched := scratch.Indices[:evRes.Count]
		if hasAnyWireNull {
			out = cols.appendWireRowsNulls(out, cp.wireCols, matched)
		} else {
			out = cols.appendWireRowsNoNull(out, cp.wireCols, matched)
		}
		totalRows += evRes.Count
	}

	res.Count = totalRows
	res.WireRows = int(totalRows)
	res.WireBytes = len(out) - startLen
	res.Wire = out
	return res, nil
}
