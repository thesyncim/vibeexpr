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
		math.MinInt64, math.MinInt64 + 1, -100, -7, -3, -2, -1,
		0, 1, 2, 3, 7, 63, 64, 100, math.MaxInt64 - 1, math.MaxInt64,
	}
	oracleFastF64Edges = [...]float64{
		0.0, math.Copysign(0, -1), 1.0, -1.0, 2.5, -3.25,
		math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64,
		1e-308, -1e-308, 1e12, -1e12,
		math.Inf(1), math.Inf(-1), math.NaN(),
	}
	// Empty, single-row, AVX2/NEON vector widths, tail, and 64-bit bitmap word boundary.
	oracleFastRowCounts = [...]int{0, 1, 4, 8, 17, 65}
	oracleFastEdgeBits  = [...]int{0, 1, 3, 62, 63, 64}
)

type oracleFastScratch struct {
	outIndices    [oracleFastMaxRows]uint32
	outI64        [oracleFastMaxRows]int64
	outF64        [oracleFastMaxRows]float64
	outNulls      [oracleFastNullWords]uint64
	outBitmask    [oracleFastNullWords]uint64
	groupSums     [oracleFastMaxGroups]int64
	groupCounts   [oracleFastMaxGroups]uint64
	groupMins     [oracleFastMaxGroups]int64
	groupMaxs     [oracleFastMaxGroups]int64
	hashKeys      [oracleFastHashCap]int64
	hashKeys2     [oracleFastHashCap]int64
	hashSums      [oracleFastHashCap]int64
	hashCounts    [oracleFastHashCap]uint64
	hashMins      [oracleFastHashCap]int64
	hashMaxs      [oracleFastHashCap]int64
	hashTouched   [oracleFastHashCap]uint32
	hashAggVals   [MaxAggs][oracleFastMaxGroups]int64
	hashAggCounts [MaxAggs][oracleFastMaxGroups]uint64
}

type oracleFastArena struct {
	cols    [MaxCols][oracleFastMaxRows]int64
	f64Cols [MaxCols][oracleFastMaxRows]float64
	nulls   [MaxCols][oracleFastNullWords]uint64
	inBases [MaxOps]int64
	got     oracleFastScratch
	want    oracleFastScratch
	inGot   EvalInput
	inWant  EvalInput
	resGot  EvalResult
	resWant EvalResult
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
		vp.RLEColMask != 0 || vp.ByteSliceColMask != 0 {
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

func (a *oracleFastArena) populateData(vp *VerifiedProgram) {
	p := &vp.Program
	nInBases := 0
	for i := range p.Nodes {
		if p.Nodes[i].Op == OpInBitset64 {
			a.inBases[nInBases] = p.Nodes[i].Imm
			nInBases++
		}
	}
	directGrp := isDirectGroupSink(p.Sink)
	for c := range p.NumCols {
		if (vp.F64ColMask & (uint32(1) << uint(c))) != 0 {
			for r := range oracleFastMaxRows {
				a.f64Cols[c][r] = oracleFastF64Edges[(r+c*3)%len(oracleFastF64Edges)]
			}
			continue
		}
		for r := range oracleFastMaxRows {
			a.cols[c][r] = oracleFastCornerVals[(r+c*5)%len(oracleFastCornerVals)]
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
	for c := range numCols {
		a.nulls[c][0] = 0
		a.nulls[c][1] = 0
		switch mode {
		case 1: // all null
			a.nulls[c][0] = ^uint64(0)
			a.nulls[c][1] = ^uint64(0)
		case 2: // alternating per-column phase
			for r := range oracleFastMaxRows {
				if (r+c)%2 == 0 {
					a.nulls[c][r>>6] |= uint64(1) << uint(r&63)
				}
			}
		case 3: // word-boundary edges
			for _, r := range oracleFastEdgeBits {
				a.nulls[c][r>>6] |= uint64(1) << uint(r&63)
			}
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
		for ai := range p.Aggs {
			clear(s.hashAggVals[ai][:p.MaxGroups])
			clear(s.hashAggCounts[ai][:p.MaxGroups])
			in.HashAggVals[ai] = s.hashAggVals[ai][:p.MaxGroups]
			in.HashAggCounts[ai] = s.hashAggCounts[ai][:p.MaxGroups]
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
			for ai := range p.Aggs {
				clear(s.hashAggVals[ai][:oracleFastHashCap])
				clear(s.hashAggCounts[ai][:oracleFastHashCap])
				in.HashAggVals[ai] = s.hashAggVals[ai][:oracleFastHashCap]
				in.HashAggCounts[ai] = s.hashAggCounts[ai][:oracleFastHashCap]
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

func (cp *CompiledProgram) runOracleFastCase(a *oracleFastArena, vp *VerifiedProgram, mode, rowCount, paramSet int) error {
	a.prepareInput(vp, &a.got, mode, rowCount, &a.inGot)
	a.prepareInput(vp, &a.want, mode, rowCount, &a.inWant)
	a.resGot = EvalResult{}
	a.resWant = EvalResult{}
	if err := cp.Eval(&a.inGot, &a.resGot); err != nil {
		return fmt.Errorf("selfcheck %s: compiled eval failed: %w", oracleFastCaseName(mode, rowCount, paramSet), err)
	}
	if err := EvalInterpreted(&vp.Program, &a.inWant, &a.resWant); err != nil {
		return fmt.Errorf("selfcheck %s: oracle eval failed: %w", oracleFastCaseName(mode, rowCount, paramSet), err)
	}
	return compareOracleFastResults(&vp.Program, mode, rowCount, paramSet, &a.inGot, &a.inWant, &a.resGot, &a.resWant)
}

// VerifyAgainstOracleFast runs compact deterministic boundary vectors
// ({0, 1, 4, 8, 17, 65} rows across cornerVals, f64Edges, inBases, and
// no-null/mixed-null modes) using a memlife.Pool-backed zero-alloc arena.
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

	a.inGot = EvalInput{RowBase: 17}
	a.inWant = EvalInput{RowBase: 17}
	setOracleFastParams(&a.inGot, 0)
	setOracleFastParams(&a.inWant, 0)
	a.populateData(vp)
	for _, n := range oracleFastRowCounts {
		if err := cp.runOracleFastCase(a, vp, 0, n, 0); err != nil {
			return err
		}
	}
	if vp.ParamMask != 0 {
		setOracleFastParams(&a.inGot, 1)
		setOracleFastParams(&a.inWant, 1)
		for _, n := range oracleFastRowCounts {
			if err := cp.runOracleFastCase(a, vp, 0, n, 1); err != nil {
				return err
			}
		}
		setOracleFastParams(&a.inGot, 0)
		setOracleFastParams(&a.inWant, 0)
	}
	for mode := 1; mode <= 3; mode++ {
		a.populateNulls(vp.Program.NumCols, mode)
		if mode == 2 {
			if err := cp.runOracleFastCase(a, vp, mode, 17, 0); err != nil {
				return err
			}
		}
		if err := cp.runOracleFastCase(a, vp, mode, 65, 0); err != nil {
			return err
		}
		if vp.ParamMask != 0 && mode >= 2 {
			setOracleFastParams(&a.inGot, 1)
			setOracleFastParams(&a.inWant, 1)
			if err := cp.runOracleFastCase(a, vp, mode, 65, 1); err != nil {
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
	type dedupNode struct {
		uIdx int
		next int
	}
	heads := make(map[uint64]int, len(progs))
	chain := make([]dedupNode, 0, len(progs))
	unique := make([]*Program, 0, len(progs))
	remap := make([]int, len(progs))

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
			chain = append(chain, dedupNode{uIdx: matched, next: next})
		}
		remap[i] = matched
	}

	uniqueCPs, err := cache.CompileBatch(unique...)
	if err != nil {
		return nil, err
	}

	out := make([]*CompiledProgram, len(progs))
	assigned := make([]bool, len(unique))
	for i, uIdx := range remap {
		if !assigned[uIdx] {
			assigned[uIdx] = true
			out[i] = uniqueCPs[uIdx]
			continue
		}
		base := uniqueCPs[uIdx]
		if !NativeJITSupported() || !base.IsNative() {
			out[i] = base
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
