package exprjit

import (
	"fmt"
	"math"

	"github.com/thesyncim/vibemem/memlife"
)

const (
	oracleFastMaxRows   = 65
	oracleFastNullWords = (oracleFastMaxRows + 63) >> 6 // 2
	oracleFastHashCap   = 128                           // power of 2 covering 65 rows with collisions
	oracleFastMaxGroups = 256
)

var (
	oracleFastCornerVals = [...]int64{
		math.MinInt64, math.MinInt64 + 1, -1, 0, 1, math.MaxInt64 - 1, math.MaxInt64,
		-100, -7, -3, -2, 2, 3, 7, 63, 64, 100,
	}
	oracleFastF64Edges = [...]float64{
		0.0, math.Copysign(0, -1), 1.0, -1.0, 2.5, -3.25,
		math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
		1e-308, -1e-308, 1e12, -1e12,
		math.Inf(1), math.Inf(-1), math.NaN(),
	}
	// Empty, single-row, odd/SIMD/tail widths {0,1,3,4,5,16}.
	oracleFastRowCounts = [...]int{0, 1, 3, 4, 5, 16}
	oracleFastEdgeBits  = [...]int{0, 1, 3, 62, 63, 64}
)

type oracleFastScratch struct {
	outIndices     [oracleFastMaxRows]uint32
	outI64         [oracleFastMaxRows]int64
	outF64         [oracleFastMaxRows]float64
	outNulls       [oracleFastNullWords]uint64
	outBitmask     [oracleFastNullWords]uint64
	groupSums      [oracleFastMaxGroups]int64
	groupCounts    [oracleFastMaxGroups]uint64
	groupMins      [oracleFastMaxGroups]int64
	groupMaxs      [oracleFastMaxGroups]int64
	hashKeys       [oracleFastHashCap]int64
	hashKeys2      [oracleFastHashCap]int64
	hashSums       [oracleFastHashCap]int64
	hashCounts     [oracleFastHashCap]uint64
	hashMins       [oracleFastHashCap]int64
	hashMaxs       [oracleFastHashCap]int64
	hashTouched    [oracleFastHashCap]uint32
	hashAggVals    [MaxAggs][oracleFastMaxGroups]int64
	hashAggCounts  [MaxAggs][oracleFastMaxGroups]uint64
	hashAggArgRows [MaxAggs][oracleFastMaxGroups]int64
}

type oracleFastArena struct {
	cols        [MaxCols][oracleFastMaxRows]int64
	f64Cols     [MaxCols][oracleFastMaxRows]float64
	nulls       [MaxCols][oracleFastNullWords]uint64
	edges       [oracleFastMaxRows]int64
	inBases     [MaxOps]int64
	got         oracleFastScratch
	want        oracleFastScratch
	inGot       EvalInput
	inWant      EvalInput
	resGot      EvalResult
	resWant     EvalResult
	lastSink    SinkKind
	lastNumCols int
	lastGrp2    bool
	initDone    bool
}

var oracleFastPool = memlife.NewPool(
	func() *oracleFastArena { return &oracleFastArena{} },
	func(a *oracleFastArena) bool { return a != nil },
)

func canUseOracleFast(vp *VerifiedProgram) bool {
	if vp.CompressedColMask != 0 || vp.ALPColMask != 0 ||
		vp.UsesProbe || vp.ProbeSlotMask != 0 || vp.BloomSlotMask != 0 ||
		vp.UsesBitset || vp.BitsetSlotMask != 0 ||
		vp.FSSTColMask != 0 || vp.JSONBColMask != 0 ||
		vp.RLEColMask != 0 || vp.ByteSliceColMask != 0 ||
		vp.UsesStrView {
		return false
	}
	p := &vp.Program
	switch p.Sink {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount,
		SinkSumF64, SinkMinMaxSumCountF64,
		SinkFilterIndices, SinkFilterBitmask,
		SinkProjectI64, SinkProjectF64,
		SinkHashGroupSum, SinkHashGroupMinMaxSumCount,
		SinkMultiAgg, SinkHashGroupMultiAgg:
		return true
	case SinkGroupCodeSum, SinkGroupCodeSumF64,
		SinkGroupMinMaxSumCount, SinkGroupMultiAgg:
		return p.MaxGroups > 0 && p.MaxGroups <= oracleFastMaxGroups
	default:
		return false
	}
}

func isDirectGroupSink(s SinkKind) bool {
	return s == SinkGroupCodeSum || s == SinkGroupCodeSumF64 ||
		s == SinkGroupMinMaxSumCount || s == SinkGroupMultiAgg
}

func (a *oracleFastArena) buildEdgePool(p *Program) int {
	// Lead with critical extremes so even n=16 covers MinInt64/MaxInt64/-1/0/1.
	n := 7
	copy(a.edges[:n], oracleFastCornerVals[:7])
	// Pack constant-adjacent values (c-1, c, c+1) right behind extremes.
	hasConsts := false
	for i := range p.Nodes {
		if p.Nodes[i].Op != OpConstI64 {
			continue
		}
		hasConsts = true
		c := p.Nodes[i].Imm
		for _, v := range [3]int64{c - 1, c, c + 1} {
			if n >= len(a.edges) {
				return n
			}
			dup := false
			for j := range n {
				if a.edges[j] == v {
					dup = true
					break
				}
			}
			if !dup {
				a.edges[n] = v
				n++
			}
		}
	}
	if !hasConsts {
		copy(a.edges[n:], oracleFastCornerVals[7:])
		return len(oracleFastCornerVals)
	}
	for _, v := range oracleFastCornerVals[7:] {
		if n >= len(a.edges) {
			break
		}
		dup := false
		for j := range n {
			if a.edges[j] == v {
				dup = true
				break
			}
		}
		if !dup {
			a.edges[n] = v
			n++
		}
	}
	return n
}

func fillCyclicI64(dst, src []int64, start int) {
	n := len(src)
	filled := copy(dst, src[start:])
	if filled < len(dst) {
		filled += copy(dst[filled:], src[:start])
	}
	for filled < len(dst) {
		filled += copy(dst[filled:], dst[:min(filled, n)])
		n = filled
	}
}

func (a *oracleFastArena) populateData(vp *VerifiedProgram) {
	p := &vp.Program
	nInBases := 0
	for i := range p.Nodes {
		if p.Nodes[i].Op == OpInBitset64 {
			a.inBases[nInBases] = p.Nodes[i].Imm
			nInBases++
		}
	}
	nEdges := a.buildEdgePool(p)
	directGrp := isDirectGroupSink(p.Sink)
	for c := range p.NumCols {
		if (vp.F64ColMask & (uint32(1) << uint(c))) != 0 {
			const nf = len(oracleFastF64Edges)
			start := (c * 3) % nf
			filled := copy(a.f64Cols[c][:], oracleFastF64Edges[start:])
			if filled < oracleFastMaxRows {
				filled += copy(a.f64Cols[c][filled:], oracleFastF64Edges[:start])
			}
			for filled < oracleFastMaxRows {
				filled += copy(a.f64Cols[c][filled:], a.f64Cols[c][:filled])
			}
			continue
		}
		if cr, hasCR := p.ColRangeAt(c); hasCR && cr.Min <= cr.Max {
			var rangedBuf [24]int64
			ranged := rangedBuf[:0]
			ranged = append(ranged, cr.Min)
			if cr.Min < cr.Max {
				ranged = append(ranged, cr.Min+1)
				if cr.Max-1 > cr.Min+1 {
					ranged = append(ranged, cr.Max-1)
				}
				ranged = append(ranged, cr.Max)
			}
			mid := cr.Min + int64(uint64(cr.Max-cr.Min)>>1)
			ranged = append(ranged, mid)
			for _, cv := range oracleFastCornerVals {
				if cv >= cr.Min && cv <= cr.Max && len(ranged) < len(rangedBuf) {
					ranged = append(ranged, cv)
				}
			}
			fillCyclicI64(a.cols[c][:], ranged, (c*5)%len(ranged))
		} else {
			fillCyclicI64(a.cols[c][:], a.edges[:nEdges], (c*5)%nEdges)
		}
		if directGrp && c == p.GroupCol {
			oob := [5]int64{-1, int64(p.MaxGroups), int64(p.MaxGroups) + 1, math.MinInt64, math.MaxInt64}
			for r := range oracleFastMaxRows {
				if r%4 == 0 {
					a.cols[c][r] = oob[(r/4)%len(oob)]
				} else {
					a.cols[c][r] = int64(r % p.MaxGroups)
				}
			}
		} else if nInBases > 0 && !directGrp {
			b := a.inBases[c%nInBases]
			probes := [7]int64{b - 1, b, b + 1, b + 31, b + 62, b + 63, b + 64}
			if cr, hasCR := p.ColRangeAt(c); hasCR && cr.Min <= cr.Max {
				for i, v := range probes {
					if v < cr.Min {
						probes[i] = cr.Min
					} else if v > cr.Max {
						probes[i] = cr.Max
					}
				}
			}
			copy(a.cols[c][:len(probes)], probes[:])
		}
	}
	// If there are more OpInBitset64 bases than columns, pack remaining base probes too.
	if nInBases > p.NumCols && p.NumCols > 0 && !directGrp {
		for k := p.NumCols; k < nInBases; k++ {
			c := k % p.NumCols
			off := (k / p.NumCols) * 7
			if off+7 > oracleFastMaxRows {
				break
			}
			b := a.inBases[k]
			probes := [7]int64{b - 1, b, b + 1, b + 31, b + 62, b + 63, b + 64}
			copy(a.cols[c][off:off+7], probes[:])
		}
	}
}

func (a *oracleFastArena) populateNulls(numCols, mode int) {
	if mode == 0 {
		return
	}
	const edgeWord0 uint64 = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 62) | (1 << 63)
	for c := range numCols {
		switch mode {
		case 1: // all null
			a.nulls[c][0] = ^uint64(0)
			a.nulls[c][1] = ^uint64(0)
		case 2: // alternating per-column phase
			if c&1 == 0 {
				a.nulls[c][0] = 0x5555_5555_5555_5555
				a.nulls[c][1] = 1
			} else {
				a.nulls[c][0] = 0xAAAA_AAAA_AAAA_AAAA
				a.nulls[c][1] = 0
			}
		case 3: // word-boundary edges {0, 1, 3, 62, 63, 64}
			a.nulls[c][0] = edgeWord0
			a.nulls[c][1] = 1
		}
	}
}

func setOracleFastParams(in *EvalInput, paramSet int) {
	for slot := range MaxParams {
		if paramSet == 0 {
			in.ParamsI64[slot] = oracleFastCornerVals[(slot*3+2)%len(oracleFastCornerVals)]
			in.ParamsF64[slot] = oracleFastF64Edges[(slot*2+2)%len(oracleFastF64Edges)]
		} else {
			in.ParamsI64[slot] = oracleFastCornerVals[(slot*5+7)%len(oracleFastCornerVals)]
			in.ParamsF64[slot] = oracleFastF64Edges[(slot*3+5)%len(oracleFastF64Edges)]
		}
	}
}

func (a *oracleFastArena) prepareInput(
	vp *VerifiedProgram,
	s *oracleFastScratch,
	mode, rowCount int,
	in *EvalInput,
) {
	p := &vp.Program
	in.RowCount = rowCount
	nw := (rowCount + 63) >> 6
	for c := range p.NumCols {
		if (vp.F64ColMask & (uint32(1) << uint(c))) != 0 {
			in.F64Cols[c] = a.f64Cols[c][:rowCount]
		} else {
			in.Cols[c] = a.cols[c][:rowCount]
		}
		if mode != 0 && nw > 0 {
			in.ColNulls[c] = a.nulls[c][:nw]
		} else {
			in.ColNulls[c] = nil
		}
	}
	switch p.Sink {
	case SinkFilterIndices:
		if rowCount > 0 {
			clear(s.outIndices[:rowCount])
			in.OutIndices = s.outIndices[:rowCount]
		} else {
			in.OutIndices = nil
		}
	case SinkFilterBitmask:
		if rowCount > 0 {
			clear(s.outBitmask[:nw])
			in.OutBitmask = s.outBitmask[:nw]
		} else {
			in.OutBitmask = nil
		}
	case SinkProjectI64:
		if rowCount > 0 {
			clear(s.outI64[:rowCount])
			clear(s.outNulls[:nw])
			in.OutI64 = s.outI64[:rowCount]
			in.OutNulls = s.outNulls[:nw]
		} else {
			in.OutI64 = nil
			in.OutNulls = nil
		}
	case SinkProjectF64:
		if rowCount > 0 {
			clear(s.outF64[:rowCount])
			clear(s.outNulls[:nw])
			in.OutF64 = s.outF64[:rowCount]
			in.OutNulls = s.outNulls[:nw]
		} else {
			in.OutF64 = nil
			in.OutNulls = nil
		}
	case SinkGroupCodeSum, SinkGroupCodeSumF64:
		clear(s.groupSums[:p.MaxGroups])
		clear(s.groupCounts[:p.MaxGroups])
		in.GroupSums = s.groupSums[:p.MaxGroups]
		in.GroupCounts = s.groupCounts[:p.MaxGroups]
	case SinkGroupMinMaxSumCount:
		clear(s.groupSums[:p.MaxGroups])
		clear(s.groupCounts[:p.MaxGroups])
		clear(s.groupMins[:p.MaxGroups])
		clear(s.groupMaxs[:p.MaxGroups])
		in.GroupSums = s.groupSums[:p.MaxGroups]
		in.GroupCounts = s.groupCounts[:p.MaxGroups]
		in.GroupMins = s.groupMins[:p.MaxGroups]
		in.GroupMaxs = s.groupMaxs[:p.MaxGroups]
	case SinkGroupMultiAgg:
		for ai, a := range p.Aggs {
			clear(s.hashAggVals[ai][:p.MaxGroups])
			clear(s.hashAggCounts[ai][:p.MaxGroups])
			in.HashAggVals[ai] = s.hashAggVals[ai][:p.MaxGroups]
			in.HashAggCounts[ai] = s.hashAggCounts[ai][:p.MaxGroups]
			if a.Op == AggArgMaxI64 || a.Op == AggArgMinI64 {
				for g := range p.MaxGroups {
					s.hashAggArgRows[ai][g] = -1
				}
				in.HashAggArgRows[ai] = s.hashAggArgRows[ai][:p.MaxGroups]
			} else {
				in.HashAggArgRows[ai] = nil
			}
		}
	case SinkHashGroupSum, SinkHashGroupMinMaxSumCount, SinkHashGroupMultiAgg:
		clear(s.hashKeys[:])
		clear(s.hashKeys2[:])
		clear(s.hashCounts[:])
		clear(s.hashTouched[:])
		in.HashKeys = s.hashKeys[:]
		if p.HasGroupCol2 {
			in.HashKeys2 = s.hashKeys2[:]
		}
		in.HashCounts = s.hashCounts[:]
		in.HashTouched = s.hashTouched[:]
		if p.Sink != SinkHashGroupMultiAgg {
			clear(s.hashSums[:])
			in.HashSums = s.hashSums[:]
		}
		if p.Sink == SinkHashGroupMinMaxSumCount {
			clear(s.hashMins[:])
			clear(s.hashMaxs[:])
			in.HashMins = s.hashMins[:]
			in.HashMaxs = s.hashMaxs[:]
		}
		if p.Sink == SinkHashGroupMultiAgg {
			for ai, a := range p.Aggs {
				clear(s.hashAggVals[ai][:oracleFastHashCap])
				clear(s.hashAggCounts[ai][:oracleFastHashCap])
				in.HashAggVals[ai] = s.hashAggVals[ai][:oracleFastHashCap]
				in.HashAggCounts[ai] = s.hashAggCounts[ai][:oracleFastHashCap]
				if a.Op == AggArgMaxI64 || a.Op == AggArgMinI64 {
					for sl := range oracleFastHashCap {
						s.hashAggArgRows[ai][sl] = -1
					}
					in.HashAggArgRows[ai] = s.hashAggArgRows[ai][:oracleFastHashCap]
				} else {
					in.HashAggArgRows[ai] = nil
				}
			}
		}
	}
}

func oracleFastF64Match(a, b float64, allowReassoc bool) bool {
	if math.IsNaN(a) && math.IsNaN(b) {
		return true
	}
	if math.Float64bits(a) == math.Float64bits(b) {
		return true
	}
	if allowReassoc && !math.IsNaN(a) && !math.IsNaN(b) && !math.IsInf(a, 0) && !math.IsInf(b, 0) {
		diff := math.Abs(a - b)
		scale := math.Max(1.0, math.Max(math.Abs(a), math.Abs(b)))
		return diff <= scale*1e-11
	}
	return false
}

func oracleFastCaseName(mode, rowCount, paramSet int) string {
	if mode == 0 {
		return fmt.Sprintf("nonull_n%d_p%d", rowCount, paramSet)
	}
	return fmt.Sprintf("nullmode%d_n%d_p%d", mode, rowCount, paramSet)
}

func compareOracleFastResults(
	p *Program,
	mode, rowCount, paramSet int,
	inGot, inWant *EvalInput,
	got, want *EvalResult,
) error {
	allowSumReassoc := p.FloatMode == FloatFast
	if got.Count != want.Count || got.Sum != want.Sum || got.Min != want.Min || got.Max != want.Max ||
		got.HasMin != want.HasMin || got.HashOverflow != want.HashOverflow ||
		!oracleFastF64Match(got.SumF64, want.SumF64, allowSumReassoc) ||
		!oracleFastF64Match(got.MinF64, want.MinF64, false) ||
		!oracleFastF64Match(got.MaxF64, want.MaxF64, false) {
		return fmt.Errorf("selfcheck %s: result mismatch got=%+v want=%+v", oracleFastCaseName(mode, rowCount, paramSet), *got, *want)
	}
	return compareOracleFastSink(p, mode, rowCount, paramSet, inGot, inWant, got, want, allowSumReassoc)
}

func compareOracleFastSink(
	p *Program,
	mode, rowCount, paramSet int,
	inGot, inWant *EvalInput,
	got, want *EvalResult,
	allowSumReassoc bool,
) error {
	switch p.Sink {
	case SinkHashGroupSum, SinkHashGroupMinMaxSumCount, SinkHashGroupMultiAgg:
		if got.HashGroups != want.HashGroups {
			return fmt.Errorf("selfcheck %s: HashGroups got=%d want=%d", oracleFastCaseName(mode, rowCount, paramSet), got.HashGroups, want.HashGroups)
		}
		for s := range oracleFastHashCap {
			if inGot.HashCounts[s] != inWant.HashCounts[s] || inGot.HashKeys[s] != inWant.HashKeys[s] ||
				(p.Sink != SinkHashGroupMultiAgg && inGot.HashSums[s] != inWant.HashSums[s]) ||
				(p.HasGroupCol2 && inGot.HashKeys2[s] != inWant.HashKeys2[s]) {
				return fmt.Errorf("selfcheck %s: hash slot %d mismatch", oracleFastCaseName(mode, rowCount, paramSet), s)
			}
			if p.Sink == SinkHashGroupMinMaxSumCount && inWant.HashCounts[s] != 0 {
				if inGot.HashMins[s] != inWant.HashMins[s] || inGot.HashMaxs[s] != inWant.HashMaxs[s] {
					return fmt.Errorf("selfcheck %s: hash slot %d minmax mismatch", oracleFastCaseName(mode, rowCount, paramSet), s)
				}
			}
		}
		if p.Sink == SinkHashGroupMultiAgg {
			return compareOracleFastGroupedAggs(p, mode, rowCount, paramSet, oracleFastHashCap, inGot, inWant, allowSumReassoc)
		}
	case SinkGroupMultiAgg:
		return compareOracleFastGroupedAggs(p, mode, rowCount, paramSet, p.MaxGroups, inGot, inWant, allowSumReassoc)
	case SinkMultiAgg:
		for ai, a := range p.Aggs {
			ga, wa := got.AggResults[ai], want.AggResults[ai]
			if ga.Count != wa.Count || ga.HasVal != wa.HasVal {
				return fmt.Errorf("selfcheck %s: agg[%d] op=%d count/hasVal mismatch", oracleFastCaseName(mode, rowCount, paramSet), ai, a.Op)
			}
			if !oracleFastAggMatch(a.Op, &ga, &wa, allowSumReassoc) {
				return fmt.Errorf("selfcheck %s: agg[%d] op=%d value mismatch", oracleFastCaseName(mode, rowCount, paramSet), ai, a.Op)
			}
		}
	case SinkProjectI64:
		for r := range rowCount {
			wn := (inWant.OutNulls[r>>6] & (uint64(1) << uint(r&63))) != 0
			gn := (inGot.OutNulls[r>>6] & (uint64(1) << uint(r&63))) != 0
			if gn != wn || (!wn && inGot.OutI64[r] != inWant.OutI64[r]) {
				return fmt.Errorf("selfcheck %s: ProjectI64[%d] mismatch", oracleFastCaseName(mode, rowCount, paramSet), r)
			}
		}
	case SinkProjectF64:
		for r := range rowCount {
			wn := (inWant.OutNulls[r>>6] & (uint64(1) << uint(r&63))) != 0
			gn := (inGot.OutNulls[r>>6] & (uint64(1) << uint(r&63))) != 0
			if gn != wn || (!wn && !oracleFastF64Match(inGot.OutF64[r], inWant.OutF64[r], false)) {
				return fmt.Errorf("selfcheck %s: ProjectF64[%d] mismatch", oracleFastCaseName(mode, rowCount, paramSet), r)
			}
		}
	case SinkFilterBitmask:
		nw := (rowCount + 63) >> 6
		for w := range nw {
			if inGot.OutBitmask[w] != inWant.OutBitmask[w] {
				return fmt.Errorf("selfcheck %s: OutBitmask[%d] mismatch", oracleFastCaseName(mode, rowCount, paramSet), w)
			}
		}
	case SinkFilterIndices:
		for i := range int(want.Count) {
			if inGot.OutIndices[i] != inWant.OutIndices[i] {
				return fmt.Errorf("selfcheck %s: OutIndices[%d] mismatch", oracleFastCaseName(mode, rowCount, paramSet), i)
			}
		}
	case SinkGroupCodeSum, SinkGroupCodeSumF64, SinkGroupMinMaxSumCount:
		for g := range p.MaxGroups {
			if inGot.GroupCounts[g] != inWant.GroupCounts[g] {
				return fmt.Errorf("selfcheck %s: group %d count mismatch", oracleFastCaseName(mode, rowCount, paramSet), g)
			}
			if p.Sink == SinkGroupCodeSumF64 {
				if !oracleFastF64Match(math.Float64frombits(uint64(inGot.GroupSums[g])), math.Float64frombits(uint64(inWant.GroupSums[g])), false) {
					return fmt.Errorf("selfcheck %s: group %d f64 sum mismatch", oracleFastCaseName(mode, rowCount, paramSet), g)
				}
			} else if inGot.GroupSums[g] != inWant.GroupSums[g] {
				return fmt.Errorf("selfcheck %s: group %d sum mismatch", oracleFastCaseName(mode, rowCount, paramSet), g)
			}
			if p.Sink == SinkGroupMinMaxSumCount && inWant.GroupCounts[g] > 0 {
				if inGot.GroupMins[g] != inWant.GroupMins[g] || inGot.GroupMaxs[g] != inWant.GroupMaxs[g] {
					return fmt.Errorf("selfcheck %s: group %d minmax mismatch", oracleFastCaseName(mode, rowCount, paramSet), g)
				}
			}
		}
	}
	return nil
}

func compareOracleFastGroupedAggs(
	p *Program,
	mode, rowCount, paramSet, slots int,
	inGot, inWant *EvalInput,
	allowSumReassoc bool,
) error {
	for ai, a := range p.Aggs {
		for s := range slots {
			if inGot.HashAggCounts[ai][s] != inWant.HashAggCounts[ai][s] {
				return fmt.Errorf("selfcheck %s: grouped agg[%d] slot %d count mismatch", oracleFastCaseName(mode, rowCount, paramSet), ai, s)
			}
			if a.Op == AggCount || inWant.HashAggCounts[ai][s] == 0 {
				continue
			}
			gv, wv := inGot.HashAggVals[ai][s], inWant.HashAggVals[ai][s]
			switch a.Op {
			case AggSumF64, AggMinF64, AggMaxF64:
				if !oracleFastF64Match(math.Float64frombits(uint64(gv)), math.Float64frombits(uint64(wv)), allowSumReassoc && a.Op == AggSumF64) {
					return fmt.Errorf("selfcheck %s: grouped agg[%d] slot %d f64 mismatch", oracleFastCaseName(mode, rowCount, paramSet), ai, s)
				}
			default:
				if gv != wv {
					return fmt.Errorf("selfcheck %s: grouped agg[%d] slot %d val mismatch", oracleFastCaseName(mode, rowCount, paramSet), ai, s)
				}
				if (a.Op == AggArgMaxI64 || a.Op == AggArgMinI64) && inGot.HashAggArgRows[ai][s] != inWant.HashAggArgRows[ai][s] {
					return fmt.Errorf("selfcheck %s: grouped agg[%d] slot %d argRow mismatch", oracleFastCaseName(mode, rowCount, paramSet), ai, s)
				}
			}
		}
	}
	return nil
}

func oracleFastAggMatch(op AggOp, ga, wa *AggResult, allowSumReassoc bool) bool {
	switch op {
	case AggSumI64:
		return ga.SumI64 == wa.SumI64
	case AggMinI64:
		return !wa.HasVal || ga.MinI64 == wa.MinI64
	case AggMaxI64:
		return !wa.HasVal || ga.MaxI64 == wa.MaxI64
	case AggSumF64:
		return oracleFastF64Match(ga.SumF64, wa.SumF64, allowSumReassoc)
	case AggMinF64:
		return !wa.HasVal || oracleFastF64Match(ga.MinF64, wa.MinF64, false)
	case AggMaxF64:
		return !wa.HasVal || oracleFastF64Match(ga.MaxF64, wa.MaxF64, false)
	default:
		return true
	}
}

func (a *oracleFastArena) resetInputs(p *Program) {
	if !a.initDone || a.lastSink != p.Sink || a.lastNumCols != p.NumCols || a.lastGrp2 != p.HasGroupCol2 {
		a.inGot = EvalInput{RowBase: 17}
		a.inWant = EvalInput{RowBase: 17}
		a.lastSink = p.Sink
		a.lastNumCols = p.NumCols
		a.lastGrp2 = p.HasGroupCol2
		a.initDone = true
	} else {
		a.inGot.RowBase = 17
		a.inWant.RowBase = 17
	}
}

func canEvalOracleFastDirect(vp *VerifiedProgram) bool {
	if vp.F64ColMask != 0 || vp.UsesF64 {
		return false
	}
	p := &vp.Program
	if len(p.Nodes) > 32 {
		return false
	}
	switch p.Sink {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount,
		SinkFilterIndices, SinkFilterBitmask, SinkProjectI64:
	default:
		return false
	}
	for i := range p.Nodes {
		switch p.Nodes[i].Op {
		case OpColRef, OpConstI64, OpParamI64,
			OpNeg, OpAbs, OpAdd, OpSub, OpMul, OpMin2, OpMax2,
			OpBitAnd, OpBitOr, OpBitXor, OpShl, OpShr,
			OpEq, OpNe, OpLt, OpLe, OpGt, OpGe,
			OpAnd, OpOr, OpNot, OpBetween,
			OpSelect, OpCoalesce, OpIsNull, OpIsNotNull,
			OpDivConst, OpModConst, OpInBitset64:
		default:
			return false
		}
	}
	return true
}

func evalOracleFastRowNoNull(
	nodes []Node, in *EvalInput, r int, vals *[32]int64,
) {
	for i := range nodes {
		n := &nodes[i]
		switch n.Op {
		case OpColRef:
			vals[i] = in.Cols[n.Col][r]
		case OpConstI64:
			vals[i] = n.Imm
		case OpParamI64:
			vals[i] = in.ParamsI64[n.Imm]
		case OpNeg:
			vals[i] = -vals[n.A]
		case OpAbs:
			v := vals[n.A]
			if v < 0 {
				v = -v
			}
			vals[i] = v
		case OpAdd:
			vals[i] = vals[n.A] + vals[n.B]
		case OpSub:
			vals[i] = vals[n.A] - vals[n.B]
		case OpMul:
			vals[i] = vals[n.A] * vals[n.B]
		case OpMin2:
			vals[i] = min(vals[n.A], vals[n.B])
		case OpMax2:
			vals[i] = max(vals[n.A], vals[n.B])
		case OpBitAnd:
			vals[i] = vals[n.A] & vals[n.B]
		case OpBitOr:
			vals[i] = vals[n.A] | vals[n.B]
		case OpBitXor:
			vals[i] = vals[n.A] ^ vals[n.B]
		case OpShl:
			vals[i] = vals[n.A] << (uint64(vals[n.B]) & 63)
		case OpShr:
			vals[i] = vals[n.A] >> (uint64(vals[n.B]) & 63)
		case OpEq:
			vals[i] = b2i64(vals[n.A] == vals[n.B])
		case OpNe:
			vals[i] = b2i64(vals[n.A] != vals[n.B])
		case OpLt:
			vals[i] = b2i64(vals[n.A] < vals[n.B])
		case OpLe:
			vals[i] = b2i64(vals[n.A] <= vals[n.B])
		case OpGt:
			vals[i] = b2i64(vals[n.A] > vals[n.B])
		case OpGe:
			vals[i] = b2i64(vals[n.A] >= vals[n.B])
		case OpAnd:
			vals[i] = vals[n.A] & vals[n.B]
		case OpOr:
			vals[i] = b2i64(vals[n.A] != 0 || vals[n.B] != 0)
		case OpNot:
			vals[i] = vals[n.A] ^ 1
		case OpBetween:
			vals[i] = b2i64(vals[n.A] >= vals[n.B] && vals[n.A] <= vals[n.C])
		case OpSelect:
			if vals[n.A] != 0 {
				vals[i] = vals[n.B]
			} else {
				vals[i] = vals[n.C]
			}
		case OpCoalesce:
			vals[i] = vals[n.A]
		case OpIsNull:
			vals[i] = 0
		case OpIsNotNull:
			vals[i] = 1
		case OpDivConst:
			if n.Imm == -1 {
				vals[i] = -vals[n.A]
			} else {
				vals[i] = vals[n.A] / n.Imm
			}
		case OpModConst:
			if n.Imm == -1 {
				vals[i] = 0
			} else {
				vals[i] = vals[n.A] % n.Imm
			}
		case OpInBitset64:
			d := uint64(vals[n.A]) - uint64(n.Imm)
			vals[i] = b2i64(d < 64 && ((n.Mask>>d)&1) != 0)
		}
	}
}

func evalOracleFastNoNull(p *Program, in *EvalInput, res *EvalResult) {
	nRows := in.RowCount
	if nRows == 0 {
		return
	}
	nodes := p.Nodes
	filterIdx := p.FilterNode
	valIdx := p.ValueNode
	sink := p.Sink
	rowBase := uint32(in.RowBase)
	var vals [32]int64
	for r := range nRows {
		evalOracleFastRowNoNull(nodes, in, r, &vals)
		if sink == SinkProjectI64 {
			in.OutI64[r] = vals[valIdx]
			res.Count++
			continue
		}
		if filterIdx >= 0 && vals[filterIdx] == 0 {
			continue
		}
		switch sink {
		case SinkCount:
			res.Count++
		case SinkSumI64:
			res.Sum += vals[valIdx]
			res.Count++
		case SinkMinMaxSumCount:
			v := vals[valIdx]
			res.Sum += v
			if !res.HasMin {
				res.Min, res.Max, res.HasMin = v, v, true
			} else {
				res.Min = min(res.Min, v)
				res.Max = max(res.Max, v)
			}
			res.Count++
		case SinkFilterIndices:
			in.OutIndices[res.Count] = rowBase + uint32(r)
			res.Count++
		case SinkFilterBitmask:
			in.OutBitmask[r>>6] |= uint64(1) << (uint(r) & 63)
			res.Count++
		}
	}
}

func evalOracleFastNull(p *Program, in *EvalInput, res *EvalResult) {
	nRows := in.RowCount
	if nRows == 0 {
		return
	}
	nodes := p.Nodes
	filterIdx := p.FilterNode
	valIdx := p.ValueNode
	sink := p.Sink
	rowBase := uint32(in.RowBase)
	var anyNull [oracleFastNullWords]uint64
	for c := range p.NumCols {
		cn := in.ColNulls[c]
		for w := range len(cn) {
			anyNull[w] |= cn[w]
		}
	}
	var vals [32]int64
	for r := range nRows {
		wIdx := r >> 6
		bMask := uint64(1) << (uint(r) & 63)
		var nMask uint32
		if (anyNull[wIdx] & bMask) == 0 {
			evalOracleFastRowNoNull(nodes, in, r, &vals)
		} else {
			nMask = evalOracleFastRowNull(nodes, in, r, wIdx, bMask, &vals)
		}
		if sink == SinkProjectI64 {
			in.OutI64[r] = vals[valIdx]
			if (nMask & (1 << uint(valIdx))) != 0 {
				in.OutNulls[wIdx] |= bMask
			} else {
				res.Count++
			}
			continue
		}
		if filterIdx >= 0 && ((nMask&(1<<uint(filterIdx))) != 0 || vals[filterIdx] == 0) {
			continue
		}
		switch sink {
		case SinkCount:
			res.Count++
		case SinkSumI64:
			if (nMask & (1 << uint(valIdx))) == 0 {
				res.Sum += vals[valIdx]
				res.Count++
			}
		case SinkMinMaxSumCount:
			if (nMask & (1 << uint(valIdx))) == 0 {
				v := vals[valIdx]
				res.Sum += v
				if !res.HasMin {
					res.Min, res.Max, res.HasMin = v, v, true
				} else {
					res.Min = min(res.Min, v)
					res.Max = max(res.Max, v)
				}
				res.Count++
			}
		case SinkFilterIndices:
			in.OutIndices[res.Count] = rowBase + uint32(r)
			res.Count++
		case SinkFilterBitmask:
			in.OutBitmask[wIdx] |= bMask
			res.Count++
		}
	}
}

func evalOracleFastRowNullSpecial(
	n *Node, i int, bit uint32, vals *[32]int64, nMask uint32,
) uint32 {
	switch n.Op {
	case OpAnd:
		aN := (nMask & (1 << uint(n.A))) != 0
		bN := (nMask & (1 << uint(n.B))) != 0
		if (!aN && vals[n.A] == 0) || (!bN && vals[n.B] == 0) {
			vals[i] = 0
		} else if aN || bN {
			vals[i] = 0
			nMask |= bit
		} else {
			vals[i] = vals[n.A] & vals[n.B]
		}
	case OpOr:
		aN := (nMask & (1 << uint(n.A))) != 0
		bN := (nMask & (1 << uint(n.B))) != 0
		if (!aN && vals[n.A] != 0) || (!bN && vals[n.B] != 0) {
			vals[i] = 1
		} else if aN || bN {
			vals[i] = 0
			nMask |= bit
		} else {
			vals[i] = 0
		}
	case OpNot:
		vals[i] = vals[n.A] ^ 1
		if (nMask & (1 << uint(n.A))) != 0 {
			nMask |= bit
		}
	case OpBetween:
		v := vals[n.A]
		gN := (nMask & ((1 << uint(n.A)) | (1 << uint(n.B)))) != 0
		lN := (nMask & ((1 << uint(n.A)) | (1 << uint(n.C)))) != 0
		if (!gN && !(v >= vals[n.B])) || (!lN && !(v <= vals[n.C])) {
			vals[i] = 0
		} else if gN || lN {
			vals[i] = 0
			nMask |= bit
		} else {
			vals[i] = 1
		}
	case OpSelect:
		if (nMask&(1<<uint(n.A))) == 0 && vals[n.A] != 0 {
			vals[i] = vals[n.B]
			if (nMask & (1 << uint(n.B))) != 0 {
				nMask |= bit
			}
		} else {
			vals[i] = vals[n.C]
			if (nMask & (1 << uint(n.C))) != 0 {
				nMask |= bit
			}
		}
	case OpCoalesce:
		if (nMask & (1 << uint(n.A))) == 0 {
			vals[i] = vals[n.A]
		} else {
			vals[i] = vals[n.B]
			if (nMask & (1 << uint(n.B))) != 0 {
				nMask |= bit
			}
		}
	case OpIsNull:
		vals[i] = b2i64((nMask & (1 << uint(n.A))) != 0)
	case OpIsNotNull:
		vals[i] = b2i64((nMask & (1 << uint(n.A))) == 0)
	case OpDivConst:
		if n.Imm == -1 {
			vals[i] = -vals[n.A]
		} else {
			vals[i] = vals[n.A] / n.Imm
		}
		if (nMask & (1 << uint(n.A))) != 0 {
			nMask |= bit
		}
	case OpModConst:
		if n.Imm == -1 {
			vals[i] = 0
		} else {
			vals[i] = vals[n.A] % n.Imm
		}
		if (nMask & (1 << uint(n.A))) != 0 {
			nMask |= bit
		}
	case OpInBitset64:
		d := uint64(vals[n.A]) - uint64(n.Imm)
		vals[i] = b2i64(d < 64 && ((n.Mask>>d)&1) != 0)
		if (nMask & (1 << uint(n.A))) != 0 {
			nMask |= bit
		}
	}
	return nMask
}

func evalOracleFastRowNull(
	nodes []Node, in *EvalInput, r, wIdx int, bMask uint64, vals *[32]int64,
) uint32 {
	var nMask uint32
	for i := range nodes {
		n := &nodes[i]
		bit := uint32(1) << uint(i)
		switch n.Op {
		case OpColRef:
			c := int(n.Col)
			vals[i] = in.Cols[c][r]
			if evalColNull(in.ColNulls[c], wIdx, bMask) {
				nMask |= bit
			}
		case OpConstI64:
			vals[i] = n.Imm
		case OpParamI64:
			vals[i] = in.ParamsI64[n.Imm]
		case OpNeg:
			vals[i] = -vals[n.A]
			if (nMask & (1 << uint(n.A))) != 0 {
				nMask |= bit
			}
		case OpAbs:
			v := vals[n.A]
			if v < 0 {
				v = -v
			}
			vals[i] = v
			if (nMask & (1 << uint(n.A))) != 0 {
				nMask |= bit
			}
		case OpAdd, OpSub, OpMul, OpMin2, OpMax2,
			OpBitAnd, OpBitOr, OpBitXor, OpShl, OpShr,
			OpEq, OpNe, OpLt, OpLe, OpGt, OpGe:
			vals[i] = evalOracleFastBinOp(n.Op, vals[n.A], vals[n.B])
			if (nMask & ((1 << uint(n.A)) | (1 << uint(n.B)))) != 0 {
				nMask |= bit
			}
		default:
			nMask = evalOracleFastRowNullSpecial(n, i, bit, vals, nMask)
		}
	}
	return nMask
}

func evalOracleFastBinOp(op Op, a, b int64) int64 {
	switch op {
	case OpAdd:
		return a + b
	case OpSub:
		return a - b
	case OpMul:
		return a * b
	case OpMin2:
		return min(a, b)
	case OpMax2:
		return max(a, b)
	case OpBitAnd:
		return a & b
	case OpBitOr:
		return a | b
	case OpBitXor:
		return a ^ b
	case OpShl:
		return a << (uint64(b) & 63)
	case OpShr:
		return a >> (uint64(b) & 63)
	case OpEq:
		return b2i64(a == b)
	case OpNe:
		return b2i64(a != b)
	case OpLt:
		return b2i64(a < b)
	case OpLe:
		return b2i64(a <= b)
	case OpGt:
		return b2i64(a > b)
	case OpGe:
		return b2i64(a >= b)
	default:
		return 0
	}
}

func (cp *CompiledProgram) runOracleFastCase(a *oracleFastArena, vp *VerifiedProgram, mode, rowCount, paramSet int, direct bool) error {
	a.prepareInput(vp, &a.got, mode, rowCount, &a.inGot)
	a.prepareInput(vp, &a.want, mode, rowCount, &a.inWant)
	a.resGot = EvalResult{}
	a.resWant = EvalResult{}
	if err := cp.Eval(&a.inGot, &a.resGot); err != nil {
		return fmt.Errorf("selfcheck %s: compiled eval failed: %w", oracleFastCaseName(mode, rowCount, paramSet), err)
	}
	if direct {
		if mode == 0 {
			evalOracleFastNoNull(&vp.Program, &a.inWant, &a.resWant)
		} else {
			evalOracleFastNull(&vp.Program, &a.inWant, &a.resWant)
		}
	} else {
		if err := EvalInterpreted(&vp.Program, &a.inWant, &a.resWant); err != nil {
			return fmt.Errorf("selfcheck %s: oracle eval failed: %w", oracleFastCaseName(mode, rowCount, paramSet), err)
		}
	}
	return compareOracleFastResults(&vp.Program, mode, rowCount, paramSet, &a.inGot, &a.inWant, &a.resGot, &a.resWant)
}

func (cp *CompiledProgram) runOracleFastNoNullBatch(a *oracleFastArena, vp *VerifiedProgram, paramSet int) error {
	p := &vp.Program
	if p.Sink != SinkCount && p.Sink != SinkSumI64 && p.Sink != SinkMinMaxSumCount {
		for _, n := range oracleFastRowCounts {
			if err := cp.runOracleFastCase(a, vp, 0, n, paramSet, true); err != nil {
				return err
			}
		}
		return nil
	}
	// Prefix-snapshot: evaluate n=16 once in the direct oracle and record exact
	// scalar results at every tail length {0, 1, 3, 4, 5, 16}.
	const maxN = 16
	a.prepareInput(vp, &a.want, 0, maxN, &a.inWant)
	var snaps [len(oracleFastRowCounts)]EvalResult
	var cur EvalResult
	nodes := p.Nodes
	filterIdx := p.FilterNode
	valIdx := p.ValueNode
	sink := p.Sink
	var vals [32]int64
	snapIdx := 1 // snaps[0] is RowCount==0 (zero EvalResult)
	for r := range maxN {
		evalOracleFastRowNoNull(nodes, &a.inWant, r, &vals)
		if filterIdx < 0 || vals[filterIdx] != 0 {
			switch sink {
			case SinkCount:
				cur.Count++
			case SinkSumI64:
				cur.Sum += vals[valIdx]
				cur.Count++
			case SinkMinMaxSumCount:
				v := vals[valIdx]
				cur.Sum += v
				if !cur.HasMin {
					cur.Min, cur.Max, cur.HasMin = v, v, true
				} else {
					cur.Min = min(cur.Min, v)
					cur.Max = max(cur.Max, v)
				}
				cur.Count++
			}
		}
		if snapIdx < len(oracleFastRowCounts) && r+1 == oracleFastRowCounts[snapIdx] {
			snaps[snapIdx] = cur
			snapIdx++
		}
	}
	for i, n := range oracleFastRowCounts {
		a.prepareInput(vp, &a.got, 0, n, &a.inGot)
		a.resGot = EvalResult{}
		if err := cp.Eval(&a.inGot, &a.resGot); err != nil {
			return fmt.Errorf("selfcheck %s: compiled eval failed: %w", oracleFastCaseName(0, n, paramSet), err)
		}
		if err := compareOracleFastResults(p, 0, n, paramSet, &a.inGot, &a.inWant, &a.resGot, &snaps[i]); err != nil {
			return err
		}
	}
	return nil
}

// VerifyAgainstOracleFast runs compact deterministic boundary vectors
// ({0, 1, 3, 4, 5, 16} rows across MinInt64/MaxInt64, constant-adjacent values,
// f64Edges, inBases, and no-null/3VL null modes including the 64-bit word
// boundary at 65 rows) using a memlife.Pool-backed zero-alloc arena and a
// straight-line direct oracle fast path for core int64/bool DAGs.
// Exotic sinks and specialized column encodings delegate cleanly to
// VerifyAgainstOracle so oracle coverage never shrinks.
func (cp *CompiledProgram) VerifyAgainstOracleFast(vp *VerifiedProgram) error {
	if cp == nil || vp == nil {
		return ErrInvalidIR
	}
	if !canUseOracleFast(vp) {
		return cp.VerifyAgainstOracle(vp)
	}
	a := oracleFastPool.Get()
	defer oracleFastPool.Put(a)

	a.resetInputs(&vp.Program)
	if vp.ParamMask != 0 {
		setOracleFastParams(&a.inGot, 0)
		setOracleFastParams(&a.inWant, 0)
	}
	a.populateData(vp)
	direct := canEvalOracleFastDirect(vp)
	if direct {
		if err := cp.runOracleFastNoNullBatch(a, vp, 0); err != nil {
			return err
		}
	} else {
		for _, n := range oracleFastRowCounts {
			if err := cp.runOracleFastCase(a, vp, 0, n, 0, false); err != nil {
				return err
			}
		}
	}
	if vp.ParamMask != 0 {
		setOracleFastParams(&a.inGot, 1)
		setOracleFastParams(&a.inWant, 1)
		if direct {
			if err := cp.runOracleFastNoNullBatch(a, vp, 1); err != nil {
				return err
			}
		} else {
			for _, n := range oracleFastRowCounts {
				if err := cp.runOracleFastCase(a, vp, 0, n, 1, false); err != nil {
					return err
				}
			}
		}
		setOracleFastParams(&a.inGot, 0)
		setOracleFastParams(&a.inWant, 0)
	}
	// Mode 1: all-null (n=4), Mode 2: alternating 3VL (n=5), Mode 3: 64-bit word boundary (n=65).
	nullLens := [3]int{4, 5, 65}
	for mode := 1; mode <= 3; mode++ {
		a.populateNulls(vp.Program.NumCols, mode)
		n := nullLens[mode-1]
		if err := cp.runOracleFastCase(a, vp, mode, n, 0, direct); err != nil {
			return err
		}
		if vp.ParamMask != 0 && mode == 3 {
			setOracleFastParams(&a.inGot, 1)
			setOracleFastParams(&a.inWant, 1)
			if err := cp.runOracleFastCase(a, vp, mode, n, 1, direct); err != nil {
				return err
			}
			setOracleFastParams(&a.inGot, 0)
			setOracleFastParams(&a.inWant, 0)
		}
	}
	return nil
}

func releaseCompiledSlice(handles []*CompiledProgram) {
	for _, h := range handles {
		if h != nil {
			h.Release()
		}
	}
}

// CompileBatchFast deduplicates structurally identical programs by
// Fingerprint + Program.Equal before invoking cache.CompileBatch once,
// coalescing all unique kernels into a single W^X executable slab and
// returning independent ref-counted handles for duplicates.
func CompileBatchFast(cache *CodeCache, progs []*Program) ([]*CompiledProgram, error) {
	if cache == nil {
		return nil, ErrInvalidIR
	}
	if len(progs) == 0 {
		return nil, nil
	}
	s := AcquireCompileScratch()
	defer ReleaseCompileScratch(s)
	s.ensureDedup(len(progs))
	heads := s.dedupHeads
	chain := s.dedupChain
	unique := s.dedupUnique
	remap := s.dedupRemap

	for i, p := range progs {
		if p == nil {
			return nil, ErrInvalidIR
		}
		fp := p.Fingerprint()
		matched := -1
		if h, ok := heads[fp]; ok {
			for idx := h; idx >= 0; idx = chain[idx].next {
				u := chain[idx].uIdx
				if unique[u].Equal(p) {
					matched = u
					break
				}
			}
		}
		if matched < 0 {
			matched = len(unique)
			unique = append(unique, p)
			next := -1
			if prev, ok := heads[fp]; ok {
				next = prev
			}
			heads[fp] = len(chain)
			chain = append(chain, oracleDedupNode{uIdx: matched, next: next})
		}
		remap[i] = matched
	}
	s.dedupChain = chain
	s.dedupUnique = unique

	uniqueCPs, err := cache.CompileBatch(unique...)
	if err != nil {
		return nil, err
	}

	out := make([]*CompiledProgram, len(progs))
	assigned := s.ensureDedupAssigned(len(unique))
	for i, uIdx := range remap {
		if !assigned[uIdx] {
			assigned[uIdx] = true
			out[i] = uniqueCPs[uIdx]
			continue
		}
		base := uniqueCPs[uIdx]
		if !NativeJITSupported() || !base.IsNative() {
			out[i] = base.cloneFallback()
			continue
		}
		dup, err := cache.Compile(progs[i])
		if err != nil {
			releaseCompiledSlice(out)
			for k, h := range uniqueCPs {
				if !assigned[k] && h != nil {
					h.Release()
				}
			}
			return nil, err
		}
		out[i] = dup
	}
	return out, nil
}
