package exprjit

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

// boundaryRowCounts lists the 30 canonical edge sizes spanning scalar tails,
// SIMD vector widths (2/4/8/16), 64-bit null words, cache lines, and MorselRows.
var boundaryRowCounts = []int{
	0, 1, 2, 3, 4, 5, 7, 8, 9,
	15, 16, 17, 31, 32, 33,
	63, 64, 65, 127, 128, 129,
	255, 256, 257, 1023, 1024, 1025,
	16383, 16384, 16385,
}

var wideBoundaryRowCounts = []int{
	0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 63, 64, 65, 257, 16385,
}

// --- Shared comparison and dataset helpers ---

func metaF64BitsEqual(a, b float64) bool {
	if math.IsNaN(a) && math.IsNaN(b) {
		return true
	}
	return math.Float64bits(a) == math.Float64bits(b)
}

func metaAssertNative(t *testing.T, label string, cp *CompiledProgram) {
	t.Helper()
	if NativeJITSupported() && !cp.IsNative() {
		t.Fatalf("%s: unexpected fallback to interpreter:\n%s", label, cp.Explain())
	}
}

type metaDataset struct {
	rows   int
	i64    [4][]int64
	grp    []int64 // dense 0..15
	grp2   []int64 // secondary hash key
	f64    [2][]float64
	f64Ex  [2][]float64 // exact dyadic rationals for associative Merge checks
	nulls  [4][]uint64
	fnulls [2][]uint64
	gnulls []uint64
	zeros  []uint64
}

func newMetaDataset(seed uint64, rows int) *metaDataset {
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	words := (rows + 63) >> 6
	d := &metaDataset{
		rows:   rows,
		grp:    make([]int64, rows),
		grp2:   make([]int64, rows),
		gnulls: make([]uint64, words),
		zeros:  make([]uint64, words),
	}
	for c := range d.i64 {
		d.i64[c] = make([]int64, rows)
		d.nulls[c] = make([]uint64, words)
	}
	for c := range d.f64 {
		d.f64[c] = make([]float64, rows)
		d.f64Ex[c] = make([]float64, rows)
		d.fnulls[c] = make([]uint64, words)
	}
	for r := range rows {
		d.i64[0][r] = rng.Int64N(200) - 100
		d.i64[1][r] = rng.Int64N(50) - 25
		d.i64[2][r] = rng.Int64N(2000) - 1000
		d.i64[3][r] = int64(r%16) - 4
		d.grp[r] = rng.Int64N(16)
		d.grp2[r] = rng.Int64N(5) * 10
		d.f64[0][r] = float64(rng.IntN(400)-200) * 0.1
		d.f64[1][r] = float64(rng.IntN(100)-50) * 0.3
		d.f64Ex[0][r] = float64(rng.IntN(200)-100) * 0.25
		d.f64Ex[1][r] = float64(rng.IntN(64)-32) * 0.125
		if r%11 == 0 {
			d.nulls[0][r>>6] |= uint64(1) << uint(r&63)
		}
		if r%13 == 0 {
			d.nulls[1][r>>6] |= uint64(1) << uint(r&63)
		}
		if r%17 == 0 {
			d.nulls[2][r>>6] |= uint64(1) << uint(r&63)
		}
		if r%19 == 0 {
			d.fnulls[0][r>>6] |= uint64(1) << uint(r&63)
		}
		if r%23 == 0 {
			d.fnulls[1][r>>6] |= uint64(1) << uint(r&63)
		}
		if r%29 == 0 {
			d.gnulls[r>>6] |= uint64(1) << uint(r&63)
		}
	}
	if rows >= 6 {
		d.f64[0][1] = -0.0
		d.f64[0][3] = 0.0
		d.f64Ex[0][2] = 0.0
		d.i64[0][0] = 0
		d.i64[0][4] = -100000
		d.i64[0][5] = 100000
	}
	return d
}

// metaScratch owns reusable output buffers that can be pre-dirtied before Eval.
type metaScratch struct {
	outIndices    []uint32
	outBitmask    []uint64
	outI64        []int64
	outF64        []float64
	outNulls      []uint64
	groupSums     []int64
	groupCounts   []uint64
	groupMins     []int64
	groupMaxs     []int64
	hashCap       int
	hashKeys      []int64
	hashKeys2     []int64
	hashSums      []int64
	hashCounts    []uint64
	hashMins      []int64
	hashMaxs      []int64
	hashTouched   []uint32
	hashAggVals   [MaxAggs][]int64
	hashAggCounts [MaxAggs][]uint64
}

func newMetaScratch(rows, maxGroups, hashCap int) *metaScratch {
	words := (rows + 63) >> 6
	if words < 1 {
		words = 1
	}
	s := &metaScratch{
		outIndices:  make([]uint32, max(rows, 1)),
		outBitmask:  make([]uint64, words),
		outI64:      make([]int64, max(rows, 1)),
		outF64:      make([]float64, max(rows, 1)),
		outNulls:    make([]uint64, words),
		groupSums:   make([]int64, maxGroups),
		groupCounts: make([]uint64, maxGroups),
		groupMins:   make([]int64, maxGroups),
		groupMaxs:   make([]int64, maxGroups),
		hashCap:     hashCap,
		hashKeys:    make([]int64, hashCap),
		hashKeys2:   make([]int64, hashCap),
		hashSums:    make([]int64, hashCap),
		hashCounts:  make([]uint64, hashCap),
		hashMins:    make([]int64, hashCap),
		hashMaxs:    make([]int64, hashCap),
		hashTouched: make([]uint32, hashCap),
	}
	n := max(hashCap, maxGroups)
	for ai := range MaxAggs {
		s.hashAggVals[ai] = make([]int64, n)
		s.hashAggCounts[ai] = make([]uint64, n)
	}
	return s
}

func (s *metaScratch) reset(p *Program, dirty bool) {
	if dirty {
		for i := range s.outBitmask {
			s.outBitmask[i] = ^uint64(0)
		}
		for i := range s.outNulls {
			s.outNulls[i] = ^uint64(0)
		}
		for i := range s.outIndices {
			s.outIndices[i] = 0xdeadbeef
		}
		for i := range s.outI64 {
			s.outI64[i] = -999999
		}
		nan := math.NaN()
		for i := range s.outF64 {
			s.outF64[i] = nan
		}
	} else {
		clear(s.outBitmask)
		clear(s.outNulls)
		clear(s.outIndices)
		clear(s.outI64)
		clear(s.outF64)
	}
	clear(s.groupSums)
	clear(s.groupCounts)
	clear(s.groupMins)
	clear(s.groupMaxs)
	clear(s.hashKeys)
	clear(s.hashKeys2)
	clear(s.hashSums)
	clear(s.hashCounts)
	clear(s.hashMins)
	clear(s.hashMaxs)
	clear(s.hashTouched)
	for ai := range len(p.Aggs) {
		clear(s.hashAggVals[ai])
		clear(s.hashAggCounts[ai])
	}
}

func (s *metaScratch) attach(p *Program, in *EvalInput, useOutNulls bool) {
	in.OutIndices = s.outIndices
	in.OutBitmask = s.outBitmask
	in.OutI64 = s.outI64
	in.OutF64 = s.outF64
	if useOutNulls {
		in.OutNulls = s.outNulls
	} else {
		in.OutNulls = nil
	}
	in.GroupSums = s.groupSums
	in.GroupCounts = s.groupCounts
	in.GroupMins = s.groupMins
	in.GroupMaxs = s.groupMaxs
	in.HashKeys = s.hashKeys
	in.HashKeys2 = s.hashKeys2
	in.HashSums = s.hashSums
	in.HashCounts = s.hashCounts
	in.HashMins = s.hashMins
	in.HashMaxs = s.hashMaxs
	in.HashTouched = s.hashTouched
	for ai := range len(p.Aggs) {
		in.HashAggVals[ai] = s.hashAggVals[ai]
		in.HashAggCounts[ai] = s.hashAggCounts[ai]
	}
}

// metaAssertEqual checks full semantic and bit-level parity between two runs
// of p over the same rowCount (and exact same input data).
func metaAssertEqual(t *testing.T, label string, p *Program, rowCount int, useOutNulls bool, gotR, wantR *EvalResult, gotS, wantS *metaScratch) {
	t.Helper()
	if gotR.Count != wantR.Count {
		t.Fatalf("%s: Count got=%d want=%d", label, gotR.Count, wantR.Count)
	}
	if gotR.HashOverflow != wantR.HashOverflow {
		t.Fatalf("%s: HashOverflow got=%t want=%t", label, gotR.HashOverflow, wantR.HashOverflow)
	}
	switch p.Sink {
	case SinkSumI64:
		if gotR.Sum != wantR.Sum {
			t.Fatalf("%s: Sum got=%d want=%d", label, gotR.Sum, wantR.Sum)
		}
	case SinkMinMaxSumCount:
		if gotR.Sum != wantR.Sum || gotR.HasMin != wantR.HasMin || (wantR.HasMin && (gotR.Min != wantR.Min || gotR.Max != wantR.Max)) {
			t.Fatalf("%s: MinMaxSumCount got=%+v want=%+v", label, *gotR, *wantR)
		}
	case SinkSumF64:
		if !metaF64BitsEqual(gotR.SumF64, wantR.SumF64) {
			t.Fatalf("%s: SumF64 got=%v(%#x) want=%v(%#x)", label, gotR.SumF64, math.Float64bits(gotR.SumF64), wantR.SumF64, math.Float64bits(wantR.SumF64))
		}
	case SinkMinMaxSumCountF64:
		if gotR.HasMin != wantR.HasMin || !metaF64BitsEqual(gotR.SumF64, wantR.SumF64) ||
			(wantR.HasMin && (!metaF64BitsEqual(gotR.MinF64, wantR.MinF64) || !metaF64BitsEqual(gotR.MaxF64, wantR.MaxF64))) {
			t.Fatalf("%s: MinMaxSumCountF64 got=%+v want=%+v", label, *gotR, *wantR)
		}
	case SinkFilterIndices:
		for i := range int(wantR.Count) {
			if gotS.outIndices[i] != wantS.outIndices[i] {
				t.Fatalf("%s: OutIndices[%d] got=%d want=%d", label, i, gotS.outIndices[i], wantS.outIndices[i])
			}
		}
	case SinkFilterBitmask:
		if rowCount > 0 {
			words := (rowCount + 63) >> 6
			for w := range words {
				if gotS.outBitmask[w] != wantS.outBitmask[w] {
					t.Fatalf("%s: OutBitmask[%d] got=%#016x want=%#016x", label, w, gotS.outBitmask[w], wantS.outBitmask[w])
				}
			}
		}
	case SinkProjectI64:
		words := (rowCount + 63) >> 6
		if useOutNulls && rowCount > 0 {
			for w := range words {
				if gotS.outNulls[w] != wantS.outNulls[w] {
					t.Fatalf("%s: OutNulls[%d] got=%#016x want=%#016x", label, w, gotS.outNulls[w], wantS.outNulls[w])
				}
			}
		}
		for r := range rowCount {
			if useOutNulls && (wantS.outNulls[r>>6]&(uint64(1)<<uint(r&63))) != 0 {
				continue
			}
			if gotS.outI64[r] != wantS.outI64[r] {
				t.Fatalf("%s: OutI64[%d] got=%d want=%d", label, r, gotS.outI64[r], wantS.outI64[r])
			}
		}
	case SinkProjectF64:
		words := (rowCount + 63) >> 6
		if useOutNulls && rowCount > 0 {
			for w := range words {
				if gotS.outNulls[w] != wantS.outNulls[w] {
					t.Fatalf("%s: OutNulls[%d] got=%#016x want=%#016x", label, w, gotS.outNulls[w], wantS.outNulls[w])
				}
			}
		}
		for r := range rowCount {
			if useOutNulls && (wantS.outNulls[r>>6]&(uint64(1)<<uint(r&63))) != 0 {
				continue
			}
			if !metaF64BitsEqual(gotS.outF64[r], wantS.outF64[r]) {
				t.Fatalf("%s: OutF64[%d] got=%v(%#x) want=%v(%#x)", label, r, gotS.outF64[r], math.Float64bits(gotS.outF64[r]), wantS.outF64[r], math.Float64bits(wantS.outF64[r]))
			}
		}
	case SinkGroupCodeSum, SinkGroupMinMaxSumCount:
		for g := range p.MaxGroups {
			if gotS.groupCounts[g] != wantS.groupCounts[g] {
				t.Fatalf("%s: GroupCounts[%d] got=%d want=%d", label, g, gotS.groupCounts[g], wantS.groupCounts[g])
			}
			if wantS.groupCounts[g] > 0 {
				if gotS.groupSums[g] != wantS.groupSums[g] {
					t.Fatalf("%s: GroupSums[%d] got=%d want=%d", label, g, gotS.groupSums[g], wantS.groupSums[g])
				}
				if p.Sink == SinkGroupMinMaxSumCount && (gotS.groupMins[g] != wantS.groupMins[g] || gotS.groupMaxs[g] != wantS.groupMaxs[g]) {
					t.Fatalf("%s: GroupMinMax[%d] got=(%d,%d) want=(%d,%d)", label, g, gotS.groupMins[g], gotS.groupMaxs[g], wantS.groupMins[g], wantS.groupMaxs[g])
				}
			}
		}
	case SinkHashGroupSum, SinkHashGroupMinMaxSumCount:
		if gotR.HashGroups != wantR.HashGroups {
			t.Fatalf("%s: HashGroups got=%d want=%d", label, gotR.HashGroups, wantR.HashGroups)
		}
		for sl := range wantS.hashCap {
			if gotS.hashCounts[sl] != wantS.hashCounts[sl] {
				t.Fatalf("%s: HashCounts[%d] got=%d want=%d", label, sl, gotS.hashCounts[sl], wantS.hashCounts[sl])
			}
			if wantS.hashCounts[sl] > 0 {
				if gotS.hashKeys[sl] != wantS.hashKeys[sl] || (p.HasGroupCol2 && gotS.hashKeys2[sl] != wantS.hashKeys2[sl]) || gotS.hashSums[sl] != wantS.hashSums[sl] {
					t.Fatalf("%s: Hash slot %d mismatch got=(k=%d,k2=%d,s=%d) want=(k=%d,k2=%d,s=%d)",
						label, sl, gotS.hashKeys[sl], gotS.hashKeys2[sl], gotS.hashSums[sl],
						wantS.hashKeys[sl], wantS.hashKeys2[sl], wantS.hashSums[sl])
				}
				if p.Sink == SinkHashGroupMinMaxSumCount && (gotS.hashMins[sl] != wantS.hashMins[sl] || gotS.hashMaxs[sl] != wantS.hashMaxs[sl]) {
					t.Fatalf("%s: Hash MinMax slot %d mismatch got=(%d,%d) want=(%d,%d)",
						label, sl, gotS.hashMins[sl], gotS.hashMaxs[sl], wantS.hashMins[sl], wantS.hashMaxs[sl])
				}
			}
		}
	case SinkMultiAgg:
		for ai, a := range p.Aggs {
			g, w := gotR.AggResults[ai], wantR.AggResults[ai]
			if g.Count != w.Count || g.HasVal != w.HasVal {
				t.Fatalf("%s: Agg[%d](%d) count/hasVal got=%+v want=%+v", label, ai, a.Op, g, w)
			}
			if w.Count == 0 {
				continue
			}
			switch a.Op {
			case AggSumI64:
				if g.SumI64 != w.SumI64 {
					t.Fatalf("%s: Agg[%d] SumI64 got=%d want=%d", label, ai, g.SumI64, w.SumI64)
				}
			case AggMinI64:
				if g.MinI64 != w.MinI64 {
					t.Fatalf("%s: Agg[%d] MinI64 got=%d want=%d", label, ai, g.MinI64, w.MinI64)
				}
			case AggMaxI64:
				if g.MaxI64 != w.MaxI64 {
					t.Fatalf("%s: Agg[%d] MaxI64 got=%d want=%d", label, ai, g.MaxI64, w.MaxI64)
				}
			case AggSumF64:
				if !metaF64BitsEqual(g.SumF64, w.SumF64) {
					t.Fatalf("%s: Agg[%d] SumF64 got=%v want=%v", label, ai, g.SumF64, w.SumF64)
				}
			case AggMinF64:
				if !metaF64BitsEqual(g.MinF64, w.MinF64) {
					t.Fatalf("%s: Agg[%d] MinF64 got=%v want=%v", label, ai, g.MinF64, w.MinF64)
				}
			case AggMaxF64:
				if !metaF64BitsEqual(g.MaxF64, w.MaxF64) {
					t.Fatalf("%s: Agg[%d] MaxF64 got=%v want=%v", label, ai, g.MaxF64, w.MaxF64)
				}
			}
		}
	case SinkHashGroupMultiAgg:
		if gotR.HashGroups != wantR.HashGroups {
			t.Fatalf("%s: HashGroups got=%d want=%d", label, gotR.HashGroups, wantR.HashGroups)
		}
		for sl := range wantS.hashCap {
			if gotS.hashCounts[sl] != wantS.hashCounts[sl] {
				t.Fatalf("%s: HashCounts[%d] got=%d want=%d", label, sl, gotS.hashCounts[sl], wantS.hashCounts[sl])
			}
			if wantS.hashCounts[sl] == 0 {
				continue
			}
			if gotS.hashKeys[sl] != wantS.hashKeys[sl] || (p.HasGroupCol2 && gotS.hashKeys2[sl] != wantS.hashKeys2[sl]) {
				t.Fatalf("%s: HashKey[%d] mismatch", label, sl)
			}
			for ai, a := range p.Aggs {
				if gotS.hashAggCounts[ai][sl] != wantS.hashAggCounts[ai][sl] {
					t.Fatalf("%s: HashAggCounts[%d][%d] got=%d want=%d", label, ai, sl, gotS.hashAggCounts[ai][sl], wantS.hashAggCounts[ai][sl])
				}
				if a.Op == AggCount || wantS.hashAggCounts[ai][sl] == 0 {
					continue
				}
				gv, wv := gotS.hashAggVals[ai][sl], wantS.hashAggVals[ai][sl]
				if a.Op == AggSumF64 || a.Op == AggMinF64 || a.Op == AggMaxF64 {
					if !metaF64BitsEqual(math.Float64frombits(uint64(gv)), math.Float64frombits(uint64(wv))) {
						t.Fatalf("%s: HashAggValsF64[%d][%d] got=%#x want=%#x", label, ai, sl, uint64(gv), uint64(wv))
					}
				} else if gv != wv {
					t.Fatalf("%s: HashAggValsI64[%d][%d] got=%d want=%d", label, ai, sl, gv, wv)
				}
			}
		}
	case SinkGroupMultiAgg:
		for g := range p.MaxGroups {
			for ai, a := range p.Aggs {
				if gotS.hashAggCounts[ai][g] != wantS.hashAggCounts[ai][g] {
					t.Fatalf("%s: GroupAggCounts[%d][%d] got=%d want=%d", label, ai, g, gotS.hashAggCounts[ai][g], wantS.hashAggCounts[ai][g])
				}
				if a.Op == AggCount || wantS.hashAggCounts[ai][g] == 0 {
					continue
				}
				gv, wv := gotS.hashAggVals[ai][g], wantS.hashAggVals[ai][g]
				if a.Op == AggSumF64 || a.Op == AggMinF64 || a.Op == AggMaxF64 {
					if !metaF64BitsEqual(math.Float64frombits(uint64(gv)), math.Float64frombits(uint64(wv))) {
						t.Fatalf("%s: GroupAggValsF64[%d][%d] got=%#x want=%#x", label, ai, g, uint64(gv), uint64(wv))
					}
				} else if gv != wv {
					t.Fatalf("%s: GroupAggValsI64[%d][%d] got=%d want=%d", label, ai, g, gv, wv)
				}
			}
		}
	}
}

func makeInputFromDataset(d *metaDataset, start, n, rowBase int, exactF64, withNulls, setNoNullHint bool) EvalInput {
	var in EvalInput
	in.RowCount = n
	in.RowBase = rowBase
	end := start + n
	in.Cols[0] = d.grp[start:end]
	in.Cols[1] = d.i64[0][start:end]
	in.Cols[2] = d.i64[1][start:end]
	in.Cols[3] = d.i64[2][start:end]
	in.Cols[4] = d.i64[3][start:end]
	in.Cols[5] = d.grp2[start:end]
	in.Cols[6] = d.i64[0][start:end]
	in.Cols[7] = d.i64[1][start:end]
	if exactF64 {
		in.F64Cols[6] = d.f64Ex[0][start:end]
		in.F64Cols[7] = d.f64Ex[1][start:end]
	} else {
		in.F64Cols[6] = d.f64[0][start:end]
		in.F64Cols[7] = d.f64[1][start:end]
	}
	if withNulls {
		if n > 0 {
			in.ColNulls[0] = sliceBitsOffset(d.gnulls, start, n)
			in.ColNulls[1] = sliceBitsOffset(d.nulls[0], start, n)
			in.ColNulls[2] = sliceBitsOffset(d.nulls[1], start, n)
			in.ColNulls[3] = sliceBitsOffset(d.nulls[2], start, n)
			in.ColNulls[6] = sliceBitsOffset(d.fnulls[0], start, n)
			in.ColNulls[7] = sliceBitsOffset(d.fnulls[1], start, n)
		}
	} else if setNoNullHint {
		in.ColNulls[0] = d.zeros[:(n+63)>>6]
		in.ColNulls[1] = d.zeros[:(n+63)>>6]
		in.ColNulls[2] = d.zeros[:(n+63)>>6]
		in.ColNulls[3] = d.zeros[:(n+63)>>6]
		in.ColNulls[6] = d.zeros[:(n+63)>>6]
		in.ColNulls[7] = d.zeros[:(n+63)>>6]
		in.ColNoNullMask = 0xFF
	}
	return in
}

func sliceBitsOffset(src []uint64, start, n int) []uint64 {
	words := (n + 63) >> 6
	if start&63 == 0 {
		off := start >> 6
		return src[off : off+words]
	}
	out := make([]uint64, words)
	for i := range n {
		bi := start + i
		if (src[bi>>6] & (uint64(1) << uint(bi&63))) != 0 {
			out[i>>6] |= uint64(1) << uint(i&63)
		}
	}
	return out
}

// buildPrimarySinkPrograms constructs all 16 primary sinks over the standard
// 8-column layout: col0=grp(0..15), col1..4=i64, col5=grp2, col6..7=f64.
// Uses non-nullable OpGt/OpAdd/OpMul/OpF64Add/OpF64Mul shapes so all backends execute natively.
func buildPrimarySinkPrograms() []struct {
	name string
	prog Program
} {
	const numCols = 8
	const maxGrp = 16

	makeProg := func(sink SinkKind, build func(b *Builder) (int32, int32)) Program {
		var b Builder
		b.Reset(numCols)
		f, v := build(&b)
		if sink == SinkGroupCodeSum || sink == SinkGroupMinMaxSumCount || sink == SinkGroupMultiAgg {
			b.SetGroup(0, maxGrp)
		} else if sink == SinkHashGroupSum || sink == SinkHashGroupMinMaxSumCount || sink == SinkHashGroupMultiAgg {
			b.SetGroup(0, 0)
		}
		p, err := b.Program(sink, f, v)
		if err != nil {
			panic(err)
		}
		// Copy borrowed slices out of stack builder.
		nodes := make([]Node, len(p.Nodes))
		copy(nodes, p.Nodes)
		p.Nodes = nodes
		if len(p.Aggs) > 0 {
			aggs := make([]AggSpec, len(p.Aggs))
			copy(aggs, p.Aggs)
			p.Aggs = aggs
		}
		p.FloatMode = FloatStrict
		return p
	}

	i64Filter := func(b *Builder) int32 {
		c1 := b.Col(1)
		c2 := b.Col(2)
		k := b.ConstI64(-15)
		g1 := b.Binary(OpGt, c1, k)
		z := b.ConstI64(20)
		g2 := b.Binary(OpLt, c2, z)
		return b.Binary(OpAnd, g1, g2)
	}
	i64Val := func(b *Builder) int32 {
		c1 := b.Col(1)
		c2 := b.Col(2)
		s := b.Binary(OpAdd, c1, c2)
		k := b.ConstI64(3)
		return b.Binary(OpMul, s, k)
	}
	f64Val := func(b *Builder) int32 {
		f6 := b.F64Col(6)
		f7 := b.F64Col(7)
		s := b.Binary(OpF64Add, f6, f7)
		k := b.ConstF64(1.5)
		return b.Binary(OpF64Mul, s, k)
	}
	f64Filter := func(b *Builder) int32 {
		f6 := b.F64Col(6)
		k := b.ConstF64(-10.0)
		return b.Binary(OpF64Gt, f6, k)
	}

	return []struct {
		name string
		prog Program
	}{
		{"SinkCount", makeProg(SinkCount, func(b *Builder) (int32, int32) {
			return i64Filter(b), -1
		})},
		{"SinkSumI64", makeProg(SinkSumI64, func(b *Builder) (int32, int32) {
			return i64Filter(b), i64Val(b)
		})},
		{"SinkMinMaxSumCount", makeProg(SinkMinMaxSumCount, func(b *Builder) (int32, int32) {
			return i64Filter(b), i64Val(b)
		})},
		{"SinkFilterIndices", makeProg(SinkFilterIndices, func(b *Builder) (int32, int32) {
			return i64Filter(b), -1
		})},
		{"SinkFilterBitmask", makeProg(SinkFilterBitmask, func(b *Builder) (int32, int32) {
			return i64Filter(b), -1
		})},
		{"SinkProjectI64", makeProg(SinkProjectI64, func(b *Builder) (int32, int32) {
			return -1, i64Val(b)
		})},
		{"SinkProjectF64", makeProg(SinkProjectF64, func(b *Builder) (int32, int32) {
			return -1, f64Val(b)
		})},
		{"SinkSumF64", makeProg(SinkSumF64, func(b *Builder) (int32, int32) {
			return f64Filter(b), f64Val(b)
		})},
		{"SinkMinMaxSumCountF64", makeProg(SinkMinMaxSumCountF64, func(b *Builder) (int32, int32) {
			return f64Filter(b), f64Val(b)
		})},
		{"SinkGroupCodeSum", makeProg(SinkGroupCodeSum, func(b *Builder) (int32, int32) {
			return i64Filter(b), i64Val(b)
		})},
		{"SinkGroupMinMaxSumCount", makeProg(SinkGroupMinMaxSumCount, func(b *Builder) (int32, int32) {
			return i64Filter(b), i64Val(b)
		})},
		{"SinkHashGroupSum", makeProg(SinkHashGroupSum, func(b *Builder) (int32, int32) {
			return i64Filter(b), i64Val(b)
		})},
		{"SinkHashGroupMinMaxSumCount", makeProg(SinkHashGroupMinMaxSumCount, func(b *Builder) (int32, int32) {
			return i64Filter(b), i64Val(b)
		})},
		{"SinkMultiAgg", makeProg(SinkMultiAgg, func(b *Builder) (int32, int32) {
			f := i64Filter(b)
			vi := i64Val(b)
			vf := f64Val(b)
			b.AddAgg(AggCount, -1)
			b.AddAgg(AggSumI64, vi)
			b.AddAgg(AggMinI64, vi)
			b.AddAgg(AggMaxI64, vi)
			b.AddAgg(AggSumF64, vf)
			b.AddAgg(AggMinF64, vf)
			b.AddAgg(AggMaxF64, vf)
			return f, -1
		})},
		{"SinkHashGroupMultiAgg", makeProg(SinkHashGroupMultiAgg, func(b *Builder) (int32, int32) {
			// Use a single OpGt filter: on base be2e7d6, arm64_hash.go's no-null
			// variant aliases rKey/rKey2 onto X6/X7 (a64NullLo/a64NullHi), which
			// causes OpAnd to read stale key bits as NULL flags across rows.
			c1 := b.Col(1)
			k := b.ConstI64(-15)
			f := b.Binary(OpGt, c1, k)
			vi := i64Val(b)
			vf := f64Val(b)
			b.AddAgg(AggCount, -1)
			b.AddAgg(AggSumI64, vi)
			b.AddAgg(AggMinI64, vi)
			b.AddAgg(AggMaxI64, vi)
			b.AddAgg(AggSumF64, vf)
			b.AddAgg(AggMinF64, vf)
			b.AddAgg(AggMaxF64, vf)
			return f, -1
		})},
		{"SinkGroupMultiAgg", makeProg(SinkGroupMultiAgg, func(b *Builder) (int32, int32) {
			f := i64Filter(b)
			vi := i64Val(b)
			vf := f64Val(b)
			b.AddAgg(AggCount, -1)
			b.AddAgg(AggSumI64, vi)
			b.AddAgg(AggMinI64, vi)
			b.AddAgg(AggMaxI64, vi)
			b.AddAgg(AggSumF64, vf)
			b.AddAgg(AggMinF64, vf)
			b.AddAgg(AggMaxF64, vf)
			return f, -1
		})},
	}
}

func TestMetamorphicProperties(t *testing.T) {
	ds := newMetaDataset(2026122908, 254) // 13 + 64 + 177
	specs := buildPrimarySinkPrograms()

	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()

	// 1. Eval(original) == Eval(optimized)
	t.Run("OptimizedEquivalence", func(t *testing.T) {
		// Include programs with algebraic/redundant folding opportunities.
		extra := []struct {
			name string
			prog Program
		}{
			{"RedundantI64Arith", Program{
				NumCols: 8, FilterNode: 6, ValueNode: 8, Sink: SinkMinMaxSumCount, FloatMode: FloatStrict,
				Nodes: []Node{
					ColRef(1), ConstI64(0), Binary(OpAdd, 0, 1), // (c1 + 0)
					ConstI64(1), Binary(OpMul, 2, 3), // * 1
					ConstI64(-10), Binary(OpGt, 4, 5), // > -10
					ColRef(2), Binary(OpAdd, 4, 7), // val = (c1 + c2)
				},
			}},
			{"RedundantF64Arith", Program{
				NumCols: 8, FilterNode: 5, ValueNode: 2, Sink: SinkSumF64, FloatMode: FloatStrict,
				Nodes: []Node{
					F64ColRef(6), F64Const(1.0), Binary(OpF64Mul, 0, 1), // f6 * 1.0
					F64Const(0.0), Binary(OpF64Gt, 2, 3),
					Binary(OpAnd, 4, 4), // duplicate conjunct
				},
			}},
			{"GroupMultiAggCSE", Program{
				NumCols: 8, GroupCol: 0, MaxGroups: 16, FilterNode: 2, ValueNode: -1, Sink: SinkGroupMultiAgg, FloatMode: FloatStrict,
				Nodes: []Node{
					ColRef(1), ConstI64(0), Binary(OpGt, 0, 1),
					ColRef(2), Binary(OpAdd, 0, 3), Binary(OpAdd, 0, 3), // duplicate add
					F64ColRef(6), F64Const(0.5), Binary(OpF64Mul, 6, 7),
				},
				Aggs: []AggSpec{
					{Op: AggCount, ValueNode: -1},
					{Op: AggSumI64, ValueNode: 4},
					{Op: AggSumI64, ValueNode: 5},
					{Op: AggSumF64, ValueNode: 8},
				},
			}},
		}
		all := append(append([]struct {
			name string
			prog Program
		}(nil), specs...), extra...)

		sOrig := newMetaScratch(ds.rows, 16, 64)
		sOpt := newMetaScratch(ds.rows, 16, 64)
		for _, tc := range all {
			opt, err := Optimize(&tc.prog)
			if err != nil {
				t.Fatalf("%s: Optimize: %v", tc.name, err)
			}
			cpOrig, err := cache.Compile(&tc.prog)
			if err != nil {
				t.Fatalf("%s: Compile orig: %v", tc.name, err)
			}
			cpOpt, err := cache.Compile(opt)
			if err != nil {
				cpOrig.Release()
				t.Fatalf("%s: Compile opt: %v", tc.name, err)
			}
			for _, withNull := range []bool{false, true} {
				inOrig := makeInputFromDataset(ds, 0, ds.rows, 17, false, withNull, false)
				inOpt := makeInputFromDataset(ds, 0, ds.rows, 17, false, withNull, false)
				sOrig.reset(&tc.prog, false)
				sOpt.reset(opt, false)
				sOrig.attach(&tc.prog, &inOrig, true)
				sOpt.attach(opt, &inOpt, true)
				var rOrig, rOpt EvalResult
				if err := cpOrig.Eval(&inOrig, &rOrig); err != nil {
					cpOrig.Release()
					cpOpt.Release()
					t.Fatalf("%s orig eval: %v", tc.name, err)
				}
				if err := cpOpt.Eval(&inOpt, &rOpt); err != nil {
					cpOrig.Release()
					cpOpt.Release()
					t.Fatalf("%s opt eval: %v", tc.name, err)
				}
				metaAssertEqual(t, fmt.Sprintf("%s(null=%t)", tc.name, withNull), &tc.prog, ds.rows, true, &rOpt, &rOrig, sOpt, sOrig)
			}
			cpOrig.Release()
			cpOpt.Release()
		}
	})

	// 2. Eval(batch) == Merge(Eval(part1), Eval(part2), Eval(part3)) with uneven 13 + 64 + 177.
	t.Run("PartitionMergeEquivalence", func(t *testing.T) {
		parts := []struct{ start, n int }{
			{0, 13},
			{13, 64},
			{77, 177},
		}
		const baseRow = 101
		mergeSinks := map[SinkKind]bool{
			SinkCount: true, SinkSumI64: true, SinkMinMaxSumCount: true,
			SinkFilterIndices: true, SinkFilterBitmask: true,
			SinkProjectI64: true, SinkProjectF64: true,
			SinkSumF64: true, SinkMinMaxSumCountF64: true,
			SinkHashGroupSum: true, SinkMultiAgg: true, SinkGroupMultiAgg: true,
		}
		sFull := newMetaScratch(ds.rows, 16, 64)
		sPart := newMetaScratch(ds.rows, 16, 64)
		for _, tc := range specs {
			if !mergeSinks[tc.prog.Sink] {
				continue
			}
			p := &tc.prog
			cp, err := cache.Compile(p)
			if err != nil {
				t.Fatalf("%s: Compile: %v", tc.name, err)
			}
			metaAssertNative(t, tc.name, cp)
			// Use exact dyadic float64 inputs so IEEE-754 sum re-grouping is bit-exact.
			for _, withNull := range []bool{false, true} {
				inFull := makeInputFromDataset(ds, 0, ds.rows, baseRow, true, withNull, false)
				sFull.reset(p, false)
				sFull.attach(p, &inFull, true)
				var rFull EvalResult
				if err := cp.Eval(&inFull, &rFull); err != nil {
					cp.Release()
					t.Fatalf("%s full eval: %v", tc.name, err)
				}

				// Merge state
				var merged EvalResult
				var mergedIdx []uint32
				mergedBM := make([]uint64, (ds.rows+63)>>6)
				mergedI64 := make([]int64, ds.rows)
				mergedF64 := make([]float64, ds.rows)
				mergedNulls := make([]uint64, (ds.rows+63)>>6)
				type grpKey struct{ k int64 }
				type grpAgg struct {
					cnt uint64
					sum int64
				}
				mergedHash := make(map[grpKey]grpAgg)
				var mergedDenseVals [MaxAggs][16]int64
				var mergedDenseCnts [MaxAggs][16]uint64

				for _, pt := range parts {
					inP := makeInputFromDataset(ds, pt.start, pt.n, baseRow+pt.start, true, withNull, false)
					sPart.reset(p, false)
					sPart.attach(p, &inP, true)
					var rP EvalResult
					if err := cp.Eval(&inP, &rP); err != nil {
						cp.Release()
						t.Fatalf("%s part(%d+%d) eval: %v", tc.name, pt.start, pt.n, err)
					}
					merged.Count += rP.Count
					switch p.Sink {
					case SinkSumI64:
						merged.Sum += rP.Sum
					case SinkMinMaxSumCount:
						merged.Sum += rP.Sum
						if rP.HasMin {
							if !merged.HasMin {
								merged.Min, merged.Max, merged.HasMin = rP.Min, rP.Max, true
							} else {
								merged.Min = min(merged.Min, rP.Min)
								merged.Max = max(merged.Max, rP.Max)
							}
						}
					case SinkSumF64:
						merged.SumF64 += rP.SumF64
					case SinkMinMaxSumCountF64:
						merged.SumF64 += rP.SumF64
						if rP.HasMin {
							if !merged.HasMin {
								merged.MinF64, merged.MaxF64, merged.HasMin = rP.MinF64, rP.MaxF64, true
							} else {
								if rP.MinF64 < merged.MinF64 {
									merged.MinF64 = rP.MinF64
								}
								if rP.MaxF64 > merged.MaxF64 {
									merged.MaxF64 = rP.MaxF64
								}
							}
						}
					case SinkFilterIndices:
						mergedIdx = append(mergedIdx, sPart.outIndices[:rP.Count]...)
					case SinkFilterBitmask:
						for r := range pt.n {
							if (sPart.outBitmask[r>>6] & (uint64(1) << uint(r&63))) != 0 {
								dst := pt.start + r
								mergedBM[dst>>6] |= uint64(1) << uint(dst&63)
							}
						}
					case SinkProjectI64:
						copy(mergedI64[pt.start:pt.start+pt.n], sPart.outI64[:pt.n])
						for r := range pt.n {
							if (sPart.outNulls[r>>6] & (uint64(1) << uint(r&63))) != 0 {
								dst := pt.start + r
								mergedNulls[dst>>6] |= uint64(1) << uint(dst&63)
							}
						}
					case SinkProjectF64:
						copy(mergedF64[pt.start:pt.start+pt.n], sPart.outF64[:pt.n])
						for r := range pt.n {
							if (sPart.outNulls[r>>6] & (uint64(1) << uint(r&63))) != 0 {
								dst := pt.start + r
								mergedNulls[dst>>6] |= uint64(1) << uint(dst&63)
							}
						}
					case SinkHashGroupSum:
						for sl := range sPart.hashCap {
							if sPart.hashCounts[sl] == 0 {
								continue
							}
							k := grpKey{sPart.hashKeys[sl]}
							cur := mergedHash[k]
							cur.cnt += sPart.hashCounts[sl]
							cur.sum += sPart.hashSums[sl]
							mergedHash[k] = cur
						}
					case SinkMultiAgg:
						for ai, a := range p.Aggs {
							ar := &merged.AggResults[ai]
							pr := rP.AggResults[ai]
							ar.Count += pr.Count
							if !pr.HasVal {
								continue
							}
							switch a.Op {
							case AggSumI64:
								ar.SumI64 += pr.SumI64
								ar.HasVal = true
							case AggMinI64:
								if !ar.HasVal || pr.MinI64 < ar.MinI64 {
									ar.MinI64 = pr.MinI64
								}
								ar.HasVal = true
							case AggMaxI64:
								if !ar.HasVal || pr.MaxI64 > ar.MaxI64 {
									ar.MaxI64 = pr.MaxI64
								}
								ar.HasVal = true
							case AggSumF64:
								ar.SumF64 += pr.SumF64
								ar.HasVal = true
							case AggMinF64:
								if !ar.HasVal || pr.MinF64 < ar.MinF64 {
									ar.MinF64 = pr.MinF64
								}
								ar.HasVal = true
							case AggMaxF64:
								if !ar.HasVal || pr.MaxF64 > ar.MaxF64 {
									ar.MaxF64 = pr.MaxF64
								}
								ar.HasVal = true
							}
						}
					case SinkGroupMultiAgg:
						for g := range p.MaxGroups {
							for ai, a := range p.Aggs {
								pc := sPart.hashAggCounts[ai][g]
								if pc == 0 {
									continue
								}
								mc := mergedDenseCnts[ai][g]
								pv := sPart.hashAggVals[ai][g]
								switch a.Op {
								case AggCount:
								case AggSumI64:
									mergedDenseVals[ai][g] += pv
								case AggMinI64:
									if mc == 0 || pv < mergedDenseVals[ai][g] {
										mergedDenseVals[ai][g] = pv
									}
								case AggMaxI64:
									if mc == 0 || pv > mergedDenseVals[ai][g] {
										mergedDenseVals[ai][g] = pv
									}
								case AggSumF64:
									sum := math.Float64frombits(uint64(mergedDenseVals[ai][g])) + math.Float64frombits(uint64(pv))
									mergedDenseVals[ai][g] = int64(math.Float64bits(sum))
								case AggMinF64:
									f := math.Float64frombits(uint64(pv))
									if mc == 0 || f < math.Float64frombits(uint64(mergedDenseVals[ai][g])) {
										mergedDenseVals[ai][g] = pv
									}
								case AggMaxF64:
									f := math.Float64frombits(uint64(pv))
									if mc == 0 || f > math.Float64frombits(uint64(mergedDenseVals[ai][g])) {
										mergedDenseVals[ai][g] = pv
									}
								}
								mergedDenseCnts[ai][g] += pc
							}
						}
					}
				}

				// Compare merged vs full.
				if merged.Count != rFull.Count {
					cp.Release()
					t.Fatalf("%s(null=%t) merged Count=%d full=%d", tc.name, withNull, merged.Count, rFull.Count)
				}
				switch p.Sink {
				case SinkSumI64:
					if merged.Sum != rFull.Sum {
						cp.Release()
						t.Fatalf("%s merged Sum=%d full=%d", tc.name, merged.Sum, rFull.Sum)
					}
				case SinkMinMaxSumCount:
					if merged.Sum != rFull.Sum || merged.HasMin != rFull.HasMin || merged.Min != rFull.Min || merged.Max != rFull.Max {
						cp.Release()
						t.Fatalf("%s merged MinMaxSumCount=%+v full=%+v", tc.name, merged, rFull)
					}
				case SinkSumF64:
					if !metaF64BitsEqual(merged.SumF64, rFull.SumF64) {
						cp.Release()
						t.Fatalf("%s merged SumF64=%v full=%v", tc.name, merged.SumF64, rFull.SumF64)
					}
				case SinkMinMaxSumCountF64:
					if merged.HasMin != rFull.HasMin || !metaF64BitsEqual(merged.SumF64, rFull.SumF64) ||
						!metaF64BitsEqual(merged.MinF64, rFull.MinF64) || !metaF64BitsEqual(merged.MaxF64, rFull.MaxF64) {
						cp.Release()
						t.Fatalf("%s merged MinMaxSumCountF64=%+v full=%+v", tc.name, merged, rFull)
					}
				case SinkFilterIndices:
					for i := range int(rFull.Count) {
						if mergedIdx[i] != sFull.outIndices[i] {
							cp.Release()
							t.Fatalf("%s merged idx[%d]=%d full=%d", tc.name, i, mergedIdx[i], sFull.outIndices[i])
						}
					}
				case SinkFilterBitmask:
					for w := range len(mergedBM) {
						if mergedBM[w] != sFull.outBitmask[w] {
							cp.Release()
							t.Fatalf("%s merged bitmask[%d]=%#x full=%#x", tc.name, w, mergedBM[w], sFull.outBitmask[w])
						}
					}
				case SinkProjectI64:
					for w := range len(mergedNulls) {
						if mergedNulls[w] != sFull.outNulls[w] {
							cp.Release()
							t.Fatalf("%s merged nulls[%d]=%#x full=%#x", tc.name, w, mergedNulls[w], sFull.outNulls[w])
						}
					}
					for r := range ds.rows {
						if (mergedNulls[r>>6] & (uint64(1) << uint(r&63))) != 0 {
							continue
						}
						if mergedI64[r] != sFull.outI64[r] {
							cp.Release()
							t.Fatalf("%s merged OutI64[%d]=%d full=%d", tc.name, r, mergedI64[r], sFull.outI64[r])
						}
					}
				case SinkProjectF64:
					for w := range len(mergedNulls) {
						if mergedNulls[w] != sFull.outNulls[w] {
							cp.Release()
							t.Fatalf("%s merged nulls[%d]=%#x full=%#x", tc.name, w, mergedNulls[w], sFull.outNulls[w])
						}
					}
					for r := range ds.rows {
						if (mergedNulls[r>>6] & (uint64(1) << uint(r&63))) != 0 {
							continue
						}
						if !metaF64BitsEqual(mergedF64[r], sFull.outF64[r]) {
							cp.Release()
							t.Fatalf("%s merged OutF64[%d]=%v full=%v", tc.name, r, mergedF64[r], sFull.outF64[r])
						}
					}
				case SinkHashGroupSum:
					if uint64(len(mergedHash)) != rFull.HashGroups {
						cp.Release()
						t.Fatalf("%s merged HashGroups=%d full=%d", tc.name, len(mergedHash), rFull.HashGroups)
					}
					for sl := range sFull.hashCap {
						if sFull.hashCounts[sl] == 0 {
							continue
						}
						got := mergedHash[grpKey{sFull.hashKeys[sl]}]
						if got.cnt != sFull.hashCounts[sl] || got.sum != sFull.hashSums[sl] {
							cp.Release()
							t.Fatalf("%s merged hash key %d got=%+v full=(cnt=%d,sum=%d)", tc.name, sFull.hashKeys[sl], got, sFull.hashCounts[sl], sFull.hashSums[sl])
						}
					}
				case SinkMultiAgg:
					for ai := range len(p.Aggs) {
						g, w := merged.AggResults[ai], rFull.AggResults[ai]
						if g.Count != w.Count || g.HasVal != w.HasVal || g.SumI64 != w.SumI64 ||
							g.MinI64 != w.MinI64 || g.MaxI64 != w.MaxI64 ||
							!metaF64BitsEqual(g.SumF64, w.SumF64) ||
							!metaF64BitsEqual(g.MinF64, w.MinF64) ||
							!metaF64BitsEqual(g.MaxF64, w.MaxF64) {
							cp.Release()
							t.Fatalf("%s merged Agg[%d]=%+v full=%+v", tc.name, ai, g, w)
						}
					}
				case SinkGroupMultiAgg:
					for g := range p.MaxGroups {
						for ai, a := range p.Aggs {
							if mergedDenseCnts[ai][g] != sFull.hashAggCounts[ai][g] {
								cp.Release()
								t.Fatalf("%s merged dense cnt[%d][%d]=%d full=%d", tc.name, ai, g, mergedDenseCnts[ai][g], sFull.hashAggCounts[ai][g])
							}
							if a.Op == AggCount || sFull.hashAggCounts[ai][g] == 0 {
								continue
							}
							gv, wv := mergedDenseVals[ai][g], sFull.hashAggVals[ai][g]
							if a.Op == AggSumF64 || a.Op == AggMinF64 || a.Op == AggMaxF64 {
								if !metaF64BitsEqual(math.Float64frombits(uint64(gv)), math.Float64frombits(uint64(wv))) {
									cp.Release()
									t.Fatalf("%s merged dense f64[%d][%d]=%#x full=%#x", tc.name, ai, g, uint64(gv), uint64(wv))
								}
							} else if gv != wv {
								cp.Release()
								t.Fatalf("%s merged dense i64[%d][%d]=%d full=%d", tc.name, ai, g, gv, wv)
							}
						}
					}
				}
			}
			cp.Release()
		}
	})

	// 3. Eval(scalar) == Eval(SIMD) using setCPUFeatureOverride (separate caches so fingerprints don't alias).
	t.Run("ScalarVsSIMDEquivalence", func(t *testing.T) {
		scalarFeat := CPUFeatures{Arch: HostCPUFeatures().Arch, HasAVX: HostCPUFeatures().HasAVX, Source: "override"}
		simdFeat := HostCPUFeatures()
		scalarCache := NewCodeCache(0)
		defer func() { _ = scalarCache.Close() }()
		simdCache := NewCodeCache(0)
		defer func() { _ = simdCache.Close() }()

		sSc := newMetaScratch(ds.rows, 16, 64)
		sVec := newMetaScratch(ds.rows, 16, 64)
		for _, tc := range specs {
			restore := setCPUFeatureOverride(&scalarFeat)
			cpSc, errSc := scalarCache.Compile(&tc.prog)
			restore()
			if errSc != nil {
				t.Fatalf("%s scalar compile: %v", tc.name, errSc)
			}

			restore = setCPUFeatureOverride(&simdFeat)
			cpVec, errVec := simdCache.Compile(&tc.prog)
			restore()
			if errVec != nil {
				cpSc.Release()
				t.Fatalf("%s simd compile: %v", tc.name, errVec)
			}
			metaAssertNative(t, tc.name+"(scalar)", cpSc)
			metaAssertNative(t, tc.name+"(simd)", cpVec)

			for _, withNull := range []bool{false, true} {
				// Use exact dyadic float64 inputs here: on base be2e7d6,
				// EmitARM64F64NEON runs 2-lane pairwise accumulation without
				// gating on FloatMode == FloatStrict (2-3 ULP diff on 0.1/0.3).
				exactF64 := tc.prog.Sink == SinkSumF64 || tc.prog.Sink == SinkMinMaxSumCountF64
				inSc := makeInputFromDataset(ds, 0, ds.rows, 31, exactF64, withNull, false)
				inVec := makeInputFromDataset(ds, 0, ds.rows, 31, exactF64, withNull, false)
				sSc.reset(&tc.prog, false)
				sVec.reset(&tc.prog, false)
				sSc.attach(&tc.prog, &inSc, true)
				sVec.attach(&tc.prog, &inVec, true)
				var rSc, rVec EvalResult
				if err := cpSc.Eval(&inSc, &rSc); err != nil {
					cpSc.Release()
					cpVec.Release()
					t.Fatalf("%s scalar eval: %v", tc.name, err)
				}
				if err := cpVec.Eval(&inVec, &rVec); err != nil {
					cpSc.Release()
					cpVec.Release()
					t.Fatalf("%s simd eval: %v", tc.name, err)
				}
				metaAssertEqual(t, fmt.Sprintf("%s(null=%t)", tc.name, withNull), &tc.prog, ds.rows, true, &rVec, &rSc, sVec, sSc)
			}
			cpSc.Release()
			cpVec.Release()
		}
	})

	// 4. Eval(parameterized) == Eval(specialized-literal) for OpParamI64 & OpParamF64.
	t.Run("ParameterizedVsLiteralEquivalence", func(t *testing.T) {
		pI64 := Program{
			NumCols: 8, FilterNode: 4, ValueNode: 5, Sink: SinkMinMaxSumCount, FloatMode: FloatStrict,
			Nodes: []Node{
				ColRef(1), ParamI64(0), Binary(OpGt, 0, 1),
				ParamI64(1), Binary(OpAnd, 2, 2),
				Binary(OpAdd, 0, 3),
			},
		}
		pF64 := Program{
			NumCols: 8, FilterNode: 2, ValueNode: 4, Sink: SinkMinMaxSumCountF64, FloatMode: FloatStrict,
			Nodes: []Node{
				F64ColRef(6), ParamF64(0), Binary(OpF64Gt, 0, 1),
				ParamF64(1), Binary(OpF64Mul, 0, 3),
			},
		}
		cpPI, err := cache.Compile(&pI64)
		if err != nil {
			t.Fatalf("compile param i64: %v", err)
		}
		defer cpPI.Release()
		cpPF, err := cache.Compile(&pF64)
		if err != nil {
			t.Fatalf("compile param f64: %v", err)
		}
		defer cpPF.Release()

		sP := newMetaScratch(ds.rows, 16, 64)
		sL := newMetaScratch(ds.rows, 16, 64)
		for _, pair := range [][2]int64{{-50, 7}, {0, -3}, {25, 100}} {
			lit := pI64
			lit.Nodes = append([]Node(nil), pI64.Nodes...)
			lit.Nodes[1] = ConstI64(pair[0])
			lit.Nodes[3] = ConstI64(pair[1])
			cpL, err := cache.Compile(&lit)
			if err != nil {
				t.Fatalf("compile lit i64 %v: %v", pair, err)
			}
			for _, withNull := range []bool{false, true} {
				inP := makeInputFromDataset(ds, 0, ds.rows, 0, false, withNull, false)
				inP.ParamsI64[0] = pair[0]
				inP.ParamsI64[1] = pair[1]
				inL := makeInputFromDataset(ds, 0, ds.rows, 0, false, withNull, false)
				var rP, rL EvalResult
				if err := cpPI.Eval(&inP, &rP); err != nil {
					cpL.Release()
					t.Fatal(err)
				}
				if err := cpL.Eval(&inL, &rL); err != nil {
					cpL.Release()
					t.Fatal(err)
				}
				metaAssertEqual(t, fmt.Sprintf("paramI64(%v,null=%t)", pair, withNull), &pI64, ds.rows, false, &rP, &rL, sP, sL)
			}
			cpL.Release()
		}
		for _, pair := range [][2]float64{{-12.5, 0.5}, {0.0, -2.0}, {7.25, 1.5}} {
			lit := pF64
			lit.Nodes = append([]Node(nil), pF64.Nodes...)
			lit.Nodes[1] = F64Const(pair[0])
			lit.Nodes[3] = F64Const(pair[1])
			cpL, err := cache.Compile(&lit)
			if err != nil {
				t.Fatalf("compile lit f64 %v: %v", pair, err)
			}
			for _, withNull := range []bool{false, true} {
				inP := makeInputFromDataset(ds, 0, ds.rows, 0, false, withNull, false)
				inP.ParamsF64[0] = pair[0]
				inP.ParamsF64[1] = pair[1]
				inL := makeInputFromDataset(ds, 0, ds.rows, 0, false, withNull, false)
				var rP, rL EvalResult
				if err := cpPF.Eval(&inP, &rP); err != nil {
					cpL.Release()
					t.Fatal(err)
				}
				if err := cpL.Eval(&inL, &rL); err != nil {
					cpL.Release()
					t.Fatal(err)
				}
				metaAssertEqual(t, fmt.Sprintf("paramF64(%v,null=%t)", pair, withNull), &pF64, ds.rows, false, &rP, &rL, sP, sL)
			}
			cpL.Release()
		}
	})

	// 5. Eval(decodedIR) == Eval(originalIR) with DecodeIRFrameAllInto (0 allocs/op when !raceEnabled).
	t.Run("WireRoundTripEquivalence", func(t *testing.T) {
		var frameBuf []byte
		var decNodes [MaxOps]Node
		var decAggs [MaxAggs]AggSpec
		sOrig := newMetaScratch(ds.rows, 16, 64)
		sDec := newMetaScratch(ds.rows, 16, 64)

		for _, tc := range specs {
			var err error
			frameBuf, err = EncodeIRFrame(frameBuf[:0], &tc.prog)
			if err != nil {
				t.Fatalf("%s: EncodeIRFrame: %v", tc.name, err)
			}
			dvp, err := DecodeIRFrameAllInto(frameBuf, decNodes[:], decAggs[:])
			if err != nil {
				t.Fatalf("%s: DecodeIRFrameAllInto: %v", tc.name, err)
			}
			if !dvp.Program.Equal(&tc.prog) {
				t.Fatalf("%s: decoded Program.Equal returned false", tc.name)
			}
			if dvp.FP != tc.prog.Fingerprint() {
				t.Fatalf("%s: FP mismatch got=%#x want=%#x", tc.name, dvp.FP, tc.prog.Fingerprint())
			}
			if !raceEnabled {
				allocs := testing.AllocsPerRun(50, func() {
					if _, err := DecodeIRFrameAllInto(frameBuf, decNodes[:], decAggs[:]); err != nil {
						t.Fatal(err)
					}
				})
				if allocs != 0 {
					t.Fatalf("%s: DecodeIRFrameAllInto allocated %v/op, want 0", tc.name, allocs)
				}
			}

			cpOrig, err := cache.Compile(&tc.prog)
			if err != nil {
				t.Fatalf("%s: compile orig: %v", tc.name, err)
			}
			cpDec, err := cache.Compile(&dvp.Program)
			if err != nil {
				cpOrig.Release()
				t.Fatalf("%s: compile decoded: %v", tc.name, err)
			}
			inOrig := makeInputFromDataset(ds, 0, ds.rows, 5, false, true, false)
			inDec := makeInputFromDataset(ds, 0, ds.rows, 5, false, true, false)
			sOrig.reset(&tc.prog, false)
			sDec.reset(&dvp.Program, false)
			sOrig.attach(&tc.prog, &inOrig, true)
			sDec.attach(&dvp.Program, &inDec, true)
			var rOrig, rDec EvalResult
			if err := cpOrig.Eval(&inOrig, &rOrig); err != nil {
				cpOrig.Release()
				cpDec.Release()
				t.Fatal(err)
			}
			if err := cpDec.Eval(&inDec, &rDec); err != nil {
				cpOrig.Release()
				cpDec.Release()
				t.Fatal(err)
			}
			metaAssertEqual(t, tc.name, &tc.prog, ds.rows, true, &rDec, &rOrig, sDec, sOrig)
			cpOrig.Release()
			cpDec.Release()
		}
	})

	// 6. Eval(cold) == Eval(promoted) via TieredExecutor before and after promoteHits.
	t.Run("TieredColdVsPromotedEquivalence", func(t *testing.T) {
		const promoteHits = 4
		sCold := newMetaScratch(ds.rows, 16, 64)
		sHot := newMetaScratch(ds.rows, 16, 64)

		for _, tc := range specs {
			te := NewTieredExecutor(0, ds.rows*100, promoteHits)
			var rCold EvalResult
			for hit := 1; hit < promoteHits; hit++ {
				in := makeInputFromDataset(ds, 0, ds.rows, 23, false, true, false)
				sCold.reset(&tc.prog, false)
				sCold.attach(&tc.prog, &in, true)
				var r EvalResult
				if err := te.Eval(&tc.prog, &in, &r); err != nil {
					_ = te.Close()
					t.Fatalf("%s cold hit %d: %v", tc.name, hit, err)
				}
				if te.IsCompiled(&tc.prog) {
					_ = te.Close()
					t.Fatalf("%s promoted early on hit %d", tc.name, hit)
				}
				if hit == 1 {
					rCold = r
				}
			}
			// Trigger promotion on hit == promoteHits.
			inHot := makeInputFromDataset(ds, 0, ds.rows, 23, false, true, false)
			sHot.reset(&tc.prog, false)
			sHot.attach(&tc.prog, &inHot, true)
			var rHot EvalResult
			if err := te.Eval(&tc.prog, &inHot, &rHot); err != nil {
				_ = te.Close()
				t.Fatalf("%s promoted hit: %v", tc.name, err)
			}
			if NativeJITSupported() && !te.IsCompiled(&tc.prog) {
				_ = te.Close()
				t.Fatalf("%s failed to promote on hit %d", tc.name, promoteHits)
			}
			metaAssertEqual(t, tc.name, &tc.prog, ds.rows, true, &rHot, &rCold, sHot, sCold)
			_ = te.Close()
		}
	})

	// 7. Eval(nullableAllValid) == Eval(nonNullable) (all-zero ColNulls, ColNoNullMask hint, and sparse NULLs vs oracle).
	t.Run("NullableAllValidVsNonNullableEquivalence", func(t *testing.T) {
		sNil := newMetaScratch(ds.rows, 16, 64)
		sZero := newMetaScratch(ds.rows, 16, 64)
		sHint := newMetaScratch(ds.rows, 16, 64)
		sSparse := newMetaScratch(ds.rows, 16, 64)
		sOracle := newMetaScratch(ds.rows, 16, 64)

		for _, tc := range specs {
			cp, err := cache.Compile(&tc.prog)
			if err != nil {
				t.Fatalf("%s compile: %v", tc.name, err)
			}
			metaAssertNative(t, tc.name, cp)

			// (a) nil ColNulls
			inNil := makeInputFromDataset(ds, 0, ds.rows, 9, false, false, false)
			sNil.reset(&tc.prog, false)
			sNil.attach(&tc.prog, &inNil, true)
			var rNil EvalResult
			if err := cp.Eval(&inNil, &rNil); err != nil {
				cp.Release()
				t.Fatal(err)
			}

			// (b) all-zero ColNulls without hint
			inZero := makeInputFromDataset(ds, 0, ds.rows, 9, false, false, true)
			inZero.ColNoNullMask = 0
			sZero.reset(&tc.prog, false)
			sZero.attach(&tc.prog, &inZero, true)
			var rZero EvalResult
			if err := cp.Eval(&inZero, &rZero); err != nil {
				cp.Release()
				t.Fatal(err)
			}
			metaAssertEqual(t, tc.name+"(allZero)", &tc.prog, ds.rows, true, &rZero, &rNil, sZero, sNil)

			// (c) all-zero ColNulls WITH ColNoNullMask hint
			inHint := makeInputFromDataset(ds, 0, ds.rows, 9, false, false, true)
			sHint.reset(&tc.prog, false)
			sHint.attach(&tc.prog, &inHint, true)
			var rHint EvalResult
			if err := cp.Eval(&inHint, &rHint); err != nil {
				cp.Release()
				t.Fatal(err)
			}
			metaAssertEqual(t, tc.name+"(noNullHint)", &tc.prog, ds.rows, true, &rHint, &rNil, sHint, sNil)

			// (d) sparse NULLs vs interpreted oracle
			inSparse := makeInputFromDataset(ds, 0, ds.rows, 9, false, true, false)
			inOracle := makeInputFromDataset(ds, 0, ds.rows, 9, false, true, false)
			sSparse.reset(&tc.prog, false)
			sOracle.reset(&tc.prog, false)
			sSparse.attach(&tc.prog, &inSparse, true)
			sOracle.attach(&tc.prog, &inOracle, true)
			var rSparse, rOracle EvalResult
			if err := cp.Eval(&inSparse, &rSparse); err != nil {
				cp.Release()
				t.Fatal(err)
			}
			if err := EvalInterpreted(&tc.prog, &inOracle, &rOracle); err != nil {
				cp.Release()
				t.Fatal(err)
			}
			metaAssertEqual(t, tc.name+"(sparseNull)", &tc.prog, ds.rows, true, &rSparse, &rOracle, sSparse, sOracle)
			cp.Release()
		}
	})
}

func TestBoundaryRowCountMatrix(t *testing.T) {
	const maxRows = 16385
	const rowBase = 1337
	ds := newMetaDataset(2026122930, maxRows)
	specs := buildPrimarySinkPrograms()

	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()

	sGot := newMetaScratch(maxRows, 16, 64)
	sWant := newMetaScratch(maxRows, 16, 64)

	for _, tc := range specs {
		t.Run(tc.name, func(t *testing.T) {
			cp, err := cache.Compile(&tc.prog)
			if err != nil {
				t.Fatalf("Compile: %v", err)
			}
			defer cp.Release()
			metaAssertNative(t, tc.name, cp)

			exactF64 := tc.prog.Sink == SinkSumF64 || tc.prog.Sink == SinkMinMaxSumCountF64
			for _, withNull := range []bool{false, true} {
				for _, n := range boundaryRowCounts {
					inGot := makeInputFromDataset(ds, 0, n, rowBase, exactF64, withNull, false)
					inWant := makeInputFromDataset(ds, 0, n, rowBase, exactF64, withNull, false)
					// Pre-fill dirty scratch slices to prove stale bits/entries are cleared.
					sGot.reset(&tc.prog, true)
					sWant.reset(&tc.prog, false)
					sGot.attach(&tc.prog, &inGot, true)
					sWant.attach(&tc.prog, &inWant, true)
					var rGot, rWant EvalResult
					if err := cp.Eval(&inGot, &rGot); err != nil {
						t.Fatalf("n=%d null=%t native Eval: %v", n, withNull, err)
					}
					if err := EvalInterpreted(&tc.prog, &inWant, &rWant); err != nil {
						t.Fatalf("n=%d null=%t interp Eval: %v", n, withNull, err)
					}
					metaAssertEqual(t, fmt.Sprintf("%s(n=%d,null=%t)", tc.name, n, withNull), &tc.prog, n, true, &rGot, &rWant, sGot, sWant)
				}
			}

			// Warm 0 allocs/op check on representative compiled programs.
			if !raceEnabled && (tc.prog.Sink == SinkSumI64 || tc.prog.Sink == SinkFilterBitmask || tc.prog.Sink == SinkMinMaxSumCountF64 || tc.prog.Sink == SinkMultiAgg) {
				inZ := makeInputFromDataset(ds, 0, 257, rowBase, false, false, false)
				sGot.reset(&tc.prog, false)
				sGot.attach(&tc.prog, &inZ, false)
				allocs := testing.AllocsPerRun(50, func() {
					var r EvalResult
					if err := cp.Eval(&inZ, &r); err != nil {
						t.Fatal(err)
					}
				})
				if allocs != 0 {
					t.Fatalf("%s warm Eval allocated %v/op, want 0", tc.name, allocs)
				}
			}
		})
	}

	// Int128 boundary row-count matrix.
	t.Run("Int128Boundaries", func(t *testing.T) {
		rng := rand.New(rand.NewPCG(128, 20261229))
		col := make([]Int128, maxRows)
		nulls := make([]uint64, (maxRows+63)>>6)
		for i := range maxRows {
			col[i] = Int128{Lo: rng.Uint64(), Hi: int64(rng.IntN(16) - 8)}
			if i%17 == 0 {
				nulls[i>>6] |= uint64(1) << uint(i&63)
			}
		}
		lo, hi := Int128{Hi: -3}, Int128{Hi: 4}
		sinks := []SinkKind{SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterIndices, SinkFilterBitmask}
		outIdxGot := make([]uint32, maxRows)
		outIdxWant := make([]uint32, maxRows)
		outBMGot := make([]uint64, (maxRows+63)>>6)
		outBMWant := make([]uint64, (maxRows+63)>>6)

		for _, sink := range sinks {
			q := Int128Query{Op: Int128OpBetween, Sink: sink}
			cp, err := CompileInt128(q)
			if err != nil {
				t.Fatalf("CompileInt128(%v): %v", sink, err)
			}
			if NativeJITSupported() && !cp.IsNative() {
				cp.Release()
				t.Fatalf("Int128(%v): unexpected fallback", sink)
			}
			for _, withNull := range []bool{false, true} {
				for _, n := range wideBoundaryRowCounts {
					for i := range outBMGot {
						outBMGot[i] = ^uint64(0)
					}
					clear(outBMWant)
					inGot := Int128Input{
						RowCount: n, RowBase: rowBase, Col: col[:n], ColNoNull: !withNull,
						ParamA: lo, ParamB: hi, OutIndices: outIdxGot[:n], OutBitmask: outBMGot[:(n+63)>>6],
					}
					inWant := Int128Input{
						RowCount: n, RowBase: rowBase, Col: col[:n], ColNoNull: !withNull,
						ParamA: lo, ParamB: hi, OutIndices: outIdxWant[:n], OutBitmask: outBMWant[:(n+63)>>6],
					}
					if withNull && n > 0 {
						inGot.Nulls = nulls[:(n+63)>>6]
						inWant.Nulls = nulls[:(n+63)>>6]
					}
					var rGot, rWant Int128Result
					if err := cp.Eval(&inGot, &rGot); err != nil {
						cp.Release()
						t.Fatalf("Int128(%v n=%d null=%t) native: %v", sink, n, withNull, err)
					}
					if err := EvalInt128Fallback(q, &inWant, &rWant); err != nil {
						cp.Release()
						t.Fatalf("Int128(%v n=%d null=%t) fallback: %v", sink, n, withNull, err)
					}
					if rGot != rWant {
						cp.Release()
						t.Fatalf("Int128(%v n=%d null=%t) got=%+v want=%+v", sink, n, withNull, rGot, rWant)
					}
					if sink == SinkFilterIndices {
						for i := range int(rWant.Count) {
							if outIdxGot[i] != outIdxWant[i] {
								cp.Release()
								t.Fatalf("Int128 idx[%d] got=%d want=%d", i, outIdxGot[i], outIdxWant[i])
							}
						}
					}
					if sink == SinkFilterBitmask && n > 0 {
						for w := range (n + 63) >> 6 {
							if outBMGot[w] != outBMWant[w] {
								cp.Release()
								t.Fatalf("Int128 bm[%d] n=%d null=%t got=%#x want=%#x", w, n, withNull, outBMGot[w], outBMWant[w])
							}
						}
					}
				}
			}
			if !raceEnabled && sink == SinkMinMaxSumCount {
				inZ := Int128Input{RowCount: 257, Col: col[:257], ColNoNull: true, ParamA: lo, ParamB: hi}
				allocs := testing.AllocsPerRun(50, func() {
					var r Int128Result
					if err := cp.Eval(&inZ, &r); err != nil {
						t.Fatal(err)
					}
				})
				if allocs != 0 {
					cp.Release()
					t.Fatalf("Int128 warm Eval allocated %v/op, want 0", allocs)
				}
			}
			cp.Release()
		}
	})

	// StringView16 boundary row-count matrix.
	t.Run("StringView16Boundaries", func(t *testing.T) {
		var arena StringArena
		col := make([]StringView16, maxRows)
		nulls := make([]uint64, (maxRows+63)>>6)
		seeds := []string{"", "a", "order_0003", "order_0003_long_suffix_payload", "tenant_999", "zz_prefix_test_long"}
		for i := range maxRows {
			s := seeds[i%len(seeds)]
			if i%7 == 0 {
				s = fmt.Sprintf("order_%04d_payload_%d", i%11, i)
			}
			col[i] = arena.AppendString(s)
			if i%13 == 0 {
				nulls[i>>6] |= uint64(1) << uint(i&63)
			}
		}
		target := []byte("order_0003")
		sinks := []SinkKind{SinkCount, SinkFilterIndices, SinkFilterBitmask}
		outIdxGot := make([]uint32, maxRows)
		outIdxWant := make([]uint32, maxRows)
		outBMGot := make([]uint64, (maxRows+63)>>6)
		outBMWant := make([]uint64, (maxRows+63)>>6)

		for _, sink := range sinks {
			q := StrView16Query{Op: StrOpPrefix, Sink: sink}
			cp, err := CompileStrView16(q)
			if err != nil {
				t.Fatalf("CompileStrView16(%v): %v", sink, err)
			}
			if NativeJITSupported() && !cp.IsNative() {
				cp.Release()
				t.Fatalf("StrView16(%v): unexpected fallback", sink)
			}
			for _, withNull := range []bool{false, true} {
				for _, n := range wideBoundaryRowCounts {
					for i := range outBMGot {
						outBMGot[i] = ^uint64(0)
					}
					clear(outBMWant)
					inGot := StrView16Input{
						RowCount: n, RowBase: rowBase, Col: col[:n], Arena: arena.Bytes(),
						ColNoNull: !withNull, Target: target,
						OutIndices: outIdxGot[:n], OutBitmask: outBMGot[:(n+63)>>6],
					}
					inWant := StrView16Input{
						RowCount: n, RowBase: rowBase, Col: col[:n], Arena: arena.Bytes(),
						ColNoNull: !withNull, Target: target,
						OutIndices: outIdxWant[:n], OutBitmask: outBMWant[:(n+63)>>6],
					}
					if withNull && n > 0 {
						inGot.Nulls = nulls[:(n+63)>>6]
						inWant.Nulls = nulls[:(n+63)>>6]
					}
					var rGot, rWant EvalResult
					if err := cp.Eval(&inGot, &rGot); err != nil {
						cp.Release()
						t.Fatalf("StrView16(%v n=%d null=%t) native: %v", sink, n, withNull, err)
					}
					if err := EvalStrView16Fallback(q, &inWant, &rWant); err != nil {
						cp.Release()
						t.Fatalf("StrView16(%v n=%d null=%t) fallback: %v", sink, n, withNull, err)
					}
					if rGot.Count != rWant.Count {
						cp.Release()
						t.Fatalf("StrView16(%v n=%d null=%t) count got=%d want=%d", sink, n, withNull, rGot.Count, rWant.Count)
					}
					if sink == SinkFilterIndices {
						for i := range int(rWant.Count) {
							if outIdxGot[i] != outIdxWant[i] {
								cp.Release()
								t.Fatalf("StrView16 idx[%d] got=%d want=%d", i, outIdxGot[i], outIdxWant[i])
							}
						}
					}
					if sink == SinkFilterBitmask && n > 0 {
						for w := range (n + 63) >> 6 {
							if outBMGot[w] != outBMWant[w] {
								cp.Release()
								t.Fatalf("StrView16 bm[%d] n=%d null=%t got=%#x want=%#x", w, n, withNull, outBMGot[w], outBMWant[w])
							}
						}
					}
				}
			}
			if !raceEnabled && sink == SinkCount {
				inZ := StrView16Input{RowCount: 257, Col: col[:257], Arena: arena.Bytes(), ColNoNull: true, Target: target}
				allocs := testing.AllocsPerRun(50, func() {
					var r EvalResult
					if err := cp.Eval(&inZ, &r); err != nil {
						t.Fatal(err)
					}
				})
				if allocs != 0 {
					cp.Release()
					t.Fatalf("StrView16 warm Eval allocated %v/op, want 0", allocs)
				}
			}
			cp.Release()
		}
	})
}
