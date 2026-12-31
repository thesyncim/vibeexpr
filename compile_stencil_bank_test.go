package exprjit

import (
	"fmt"
	"math"
	"sync"
	"testing"
)

func makeStencilTestInput(rowCount int, withNulls bool) *EvalInput {
	words := (rowCount + 63) >> 6
	col0 := make([]int64, rowCount)
	col1 := make([]int64, rowCount)
	col2 := make([]int64, rowCount)
	col3 := make([]int64, rowCount)
	fcol0 := make([]float64, rowCount)
	fcol1 := make([]float64, rowCount)
	outIdx := make([]uint32, rowCount)
	outMask := make([]uint64, words)

	i64Edges := []int64{
		math.MinInt64, math.MinInt64 + 1, -1000, -1, 0, 1, 10, 20, 42, 100,
		math.MaxInt64 - 1, math.MaxInt64,
	}
	f64Edges := []float64{
		math.Inf(-1), -1e9, -1.5, math.Copysign(0, -1), 0.0,
		math.SmallestNonzeroFloat64, 0.5, 1.5, 42.25, 1e9, math.Inf(1), math.NaN(),
	}

	for i := range rowCount {
		col0[i] = i64Edges[i%len(i64Edges)]
		col1[i] = i64Edges[(i*5+3)%len(i64Edges)]
		col2[i] = i64Edges[(i*3+1)%len(i64Edges)]
		col3[i] = i64Edges[(i*7+5)%len(i64Edges)]
		fcol0[i] = f64Edges[i%len(f64Edges)]
		fcol1[i] = f64Edges[(i*7+2)%len(f64Edges)]
		// Keep float sums finite for bit-exact parity unless testing NaN filter rows.
		if math.IsNaN(fcol1[i]) || math.IsInf(fcol1[i], 0) {
			fcol1[i] = float64(i%13) - 6.0
		}
	}

	// Deterministic bitsets covering both in-range hits/misses and out-of-range keys.
	bitset := []uint64{0xAAAAAAAAAAAAAAAA, 0x5555555555555555}
	slot0 := []uint64{0x0F0F0F0F0F0F0F0F, 0xF0F0F0F0F0F0F0F0}

	in := &EvalInput{
		RowCount:   rowCount,
		RowBase:    11,
		OutIndices: outIdx,
		OutBitmask: outMask,
		Bitset:     bitset,
		BitsetBits: 128,
	}
	in.Bitsets[0] = slot0
	in.BitsetSlotsBits[0] = 128
	in.Cols[0] = col0
	in.Cols[1] = col1
	in.Cols[2] = col2
	in.Cols[3] = col3
	in.F64Cols[0] = fcol0
	in.F64Cols[1] = fcol1

	if withNulls && rowCount > 0 {
		null0 := make([]uint64, words)
		null1 := make([]uint64, words)
		null2 := make([]uint64, words)
		null3 := make([]uint64, words)
		for i := range rowCount {
			if i%7 == 0 {
				null0[i>>6] |= uint64(1) << uint(i&63)
			}
			if i%11 == 0 {
				null1[i>>6] |= uint64(1) << uint(i&63)
			}
			if i%5 == 0 {
				null2[i>>6] |= uint64(1) << uint(i&63)
			}
			if i%13 == 0 {
				null3[i>>6] |= uint64(1) << uint(i&63)
			}
		}
		in.ColNulls[0] = null0
		in.ColNulls[1] = null1
		in.ColNulls[2] = null2
		in.ColNulls[3] = null3
	}
	return in
}

func cloneOutputBuffers(src *EvalInput) *EvalInput {
	cp := *src
	if src.OutIndices != nil {
		cp.OutIndices = make([]uint32, len(src.OutIndices))
	}
	if src.OutBitmask != nil {
		cp.OutBitmask = make([]uint64, len(src.OutBitmask))
	}
	return &cp
}

func assertStencilEvalEqual(t *testing.T, label string, sink SinkKind, gotRes, wantRes EvalResult, gotIn, wantIn *EvalInput) {
	t.Helper()
	if gotRes.Count != wantRes.Count {
		t.Fatalf("%s: Count got %d want %d", label, gotRes.Count, wantRes.Count)
	}
	switch sink {
	case SinkSumI64:
		if gotRes.Sum != wantRes.Sum {
			t.Fatalf("%s: Sum got %d want %d", label, gotRes.Sum, wantRes.Sum)
		}
	case SinkMinMaxSumCount:
		if gotRes.Sum != wantRes.Sum || gotRes.HasMin != wantRes.HasMin {
			t.Fatalf("%s: got (sum=%d hasMin=%v) want (sum=%d hasMin=%v)",
				label, gotRes.Sum, gotRes.HasMin, wantRes.Sum, wantRes.HasMin)
		}
		if wantRes.HasMin && (gotRes.Min != wantRes.Min || gotRes.Max != wantRes.Max) {
			t.Fatalf("%s: Min/Max got (%d,%d) want (%d,%d)",
				label, gotRes.Min, gotRes.Max, wantRes.Min, wantRes.Max)
		}
	case SinkFilterIndices:
		for i := range int(wantRes.Count) {
			if gotIn.OutIndices[i] != wantIn.OutIndices[i] {
				t.Fatalf("%s: OutIndices[%d] got %d want %d", label, i, gotIn.OutIndices[i], wantIn.OutIndices[i])
			}
		}
	case SinkFilterBitmask:
		for i := range wantIn.OutBitmask {
			if gotIn.OutBitmask[i] != wantIn.OutBitmask[i] {
				t.Fatalf("%s: OutBitmask[%d] got %#x want %#x", label, i, gotIn.OutBitmask[i], wantIn.OutBitmask[i])
			}
		}
	case SinkSumF64:
		if math.IsNaN(wantRes.SumF64) {
			if !math.IsNaN(gotRes.SumF64) {
				t.Fatalf("%s: SumF64 got %v want NaN", label, gotRes.SumF64)
			}
		} else if math.Float64bits(gotRes.SumF64) != math.Float64bits(wantRes.SumF64) {
			t.Fatalf("%s: SumF64 bits got %#x (%g) want %#x (%g)",
				label, math.Float64bits(gotRes.SumF64), gotRes.SumF64,
				math.Float64bits(wantRes.SumF64), wantRes.SumF64)
		}
	}
}

func checkStencilParity(t *testing.T, bank *StencilBank, label string, p *Program, baseIn *EvalInput) {
	t.Helper()
	wantIn := cloneOutputBuffers(baseIn)
	gotIn := cloneOutputBuffers(baseIn)
	var wantRes, gotRes EvalResult

	if err := EvalInterpreted(p, wantIn, &wantRes); err != nil {
		t.Fatalf("%s: EvalInterpreted: %v", label, err)
	}
	matched, err := bank.Eval(p, gotIn, &gotRes)
	if err != nil {
		t.Fatalf("%s: bank.Eval: %v", label, err)
	}
	if !matched {
		t.Fatalf("%s: expected stencil match", label)
	}
	assertStencilEvalEqual(t, label, p.Sink, gotRes, wantRes, gotIn, wantIn)

	// Also verify Match + manual binding produces identical output.
	cp, pi, pf, ok := bank.Match(p)
	if !ok || cp == nil {
		t.Fatalf("%s: bank.Match returned ok=%v", label, ok)
	}
	manIn := cloneOutputBuffers(baseIn)
	if hasLiteralChild(p) {
		manIn.ParamsI64 = pi
		manIn.ParamsF64 = pf
	}
	var manRes EvalResult
	if err := cp.Eval(manIn, &manRes); err != nil {
		t.Fatalf("%s: Match+Eval: %v", label, err)
	}
	assertStencilEvalEqual(t, label+"/match", p.Sink, manRes, wantRes, manIn, wantIn)
}

func hasLiteralChild(p *Program) bool {
	for i := range p.Nodes {
		if p.Nodes[i].Op == OpConstI64 || p.Nodes[i].Op == OpF64Const {
			return true
		}
	}
	return false
}

func TestStencilBankSingleSlabAndClose(t *testing.T) {
	before := ExecMemoryStats()
	bank, err := NewStencilBank(nil)
	if err != nil {
		t.Fatalf("NewStencilBank: %v", err)
	}
	if got := bank.Count(); got != TotalStencilBankCount {
		t.Fatalf("Count=%d want %d", got, TotalStencilBankCount)
	}
	if NativeJITSupported() {
		if got := bank.NativeCount(); got != TotalStencilBankCount {
			t.Fatalf("NativeCount=%d want %d", got, TotalStencilBankCount)
		}
		after := ExecMemoryStats()
		deltaAllocs := after.TotalAllocs - before.TotalAllocs
		if deltaAllocs != 1 {
			t.Fatalf("expected exactly 1 coalesced W^X mmap slab, got %d allocs", deltaAllocs)
		}
		if bank.SlabBytes() <= 0 {
			t.Fatalf("expected positive SlabBytes, got %d", bank.SlabBytes())
		}
		t.Logf("StencilBank: count=%d native=%d mmapAllocs=%d slabBytes=%d",
			bank.Count(), bank.NativeCount(), deltaAllocs, bank.SlabBytes())
	} else if bank.NativeCount() != 0 {
		t.Fatalf("nojit build reported NativeCount=%d", bank.NativeCount())
	}

	if err := bank.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := bank.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	var nilBank *StencilBank
	if err := nilBank.Close(); err != nil {
		t.Fatalf("nil Close: %v", err)
	}
	if _, _, _, ok := bank.Match(makeI64CmpStencil(OpEq, SinkCount)); ok {
		t.Fatal("expected closed bank Match to return ok=false")
	}
	if NativeJITSupported() {
		released := ExecMemoryStats()
		if released.LiveBytes != before.LiveBytes {
			t.Fatalf("LiveBytes leak after Close: before=%d after=%d", before.LiveBytes, released.LiveBytes)
		}
	}
}

func TestStencilBankParityAllStencils(t *testing.T) {
	bank, err := NewStencilBank(nil)
	if err != nil {
		t.Fatalf("NewStencilBank: %v", err)
	}
	defer func() { _ = bank.Close() }()

	i64Thresholds := []int64{math.MinInt64, -1, 0, 10, math.MaxInt64}
	i64Ranges := [][2]int64{{math.MinInt64, math.MaxInt64}, {-10, 42}, {10, 10}, {42, 10}}
	f64Thresholds := []float64{math.Inf(-1), math.Copysign(0, -1), 0.0, 1.5, math.Inf(1), math.NaN()}

	sizes := []struct {
		rows  int
		nulls bool
	}{
		{0, false},
		{1, true},
		{137, false},
		{137, true},
	}

	for _, sz := range sizes {
		in := makeStencilTestInput(sz.rows, sz.nulls)
		tag := fmt.Sprintf("n=%d/null=%v", sz.rows, sz.nulls)

		// 1. 1-col int64 comparisons (6 ops x 5 sinks)
		for _, op := range stencilI64CmpOps {
			for _, sink := range stencilI64Sinks {
				checkStencilParity(t, bank, fmt.Sprintf("%s/i64cmp/%d/%d/param", tag, op, sink),
					withParamI64(makeI64CmpStencil(op, sink), in, 10, 0), in)
				for _, thr := range i64Thresholds {
					lit := makeI64CmpLiteral(op, sink, thr, false)
					checkStencilParity(t, bank, fmt.Sprintf("%s/i64cmp/%d/%d/lit=%d", tag, op, sink, thr), lit, in)
				}
				// Verify flipped operand form: literal <op> col0
				flipped := makeI64CmpLiteral(op, sink, 10, true)
				checkStencilParity(t, bank, fmt.Sprintf("%s/i64cmp/%d/%d/flipped", tag, op, sink), flipped, in)
			}
		}

		// 2. 1-col int64 BETWEEN (5 sinks)
		for _, sink := range stencilI64Sinks {
			for _, rng := range i64Ranges {
				p := makeI64BetweenStencil(sink)
				pIn := cloneOutputBuffers(in)
				pIn.ParamsI64[0] = rng[0]
				pIn.ParamsI64[1] = rng[1]
				checkStencilParity(t, bank, fmt.Sprintf("%s/between/%d/param/%d..%d", tag, sink, rng[0], rng[1]), p, pIn)
				checkStencilParity(t, bank, fmt.Sprintf("%s/between/%d/lit/%d..%d", tag, sink, rng[0], rng[1]),
					makeI64BetweenLiteral(sink, rng[0], rng[1]), in)
			}
		}

		// 3. 2-col int64 conjunctions (2 kinds x 3 sinks)
		for ki := range stencilConjKindCount {
			for _, sink := range stencilConjSinks {
				for _, pair := range i64Ranges {
					p := makeI64ConjStencil(ki, sink)
					pIn := cloneOutputBuffers(in)
					pIn.ParamsI64[0] = pair[0]
					pIn.ParamsI64[1] = pair[1]
					checkStencilParity(t, bank, fmt.Sprintf("%s/conj%d/%d/param", tag, ki, sink), p, pIn)
					checkStencilParity(t, bank, fmt.Sprintf("%s/conj%d/%d/lit", tag, ki, sink),
						makeI64ConjLiteral(ki, sink, pair[0], pair[1], false), in)
					checkStencilParity(t, bank, fmt.Sprintf("%s/conj%d/%d/swap", tag, ki, sink),
						makeI64ConjLiteral(ki, sink, pair[0], pair[1], true), in)
				}
			}
		}

		// 4. 3-way and 4-way OLTP conjunctions (4 kinds x 3 sinks)
		for ki := range stencilConjMultiCount {
			for _, sink := range stencilConjSinks {
				p := makeI64ConjMultiStencil(ki, sink)
				pIn := cloneOutputBuffers(in)
				pIn.ParamsI64[0] = 10
				pIn.ParamsI64[1] = 20
				pIn.ParamsI64[2] = -1
				pIn.ParamsI64[3] = 0
				checkStencilParity(t, bank, fmt.Sprintf("%s/conjMulti%d/%d/param", tag, ki, sink), p, pIn)
				checkStencilParity(t, bank, fmt.Sprintf("%s/conjMulti%d/%d/lit", tag, ki, sink),
					makeI64ConjMultiLiteral(ki, sink, 10, 20, -1, 0, false), in)
				checkStencilParity(t, bank, fmt.Sprintf("%s/conjMulti%d/%d/reassoc", tag, ki, sink),
					makeI64ConjMultiLiteral(ki, sink, 10, 20, -1, 0, true), in)
			}
		}

		// 5. IS NULL / IS NOT NULL single & compound (4 kinds x 3 sinks)
		for ki := range stencilNullKindCount {
			for _, sink := range stencilConjSinks {
				p := makeI64NullStencil(ki, sink)
				pIn := cloneOutputBuffers(in)
				pIn.ParamsI64[0] = 10
				checkStencilParity(t, bank, fmt.Sprintf("%s/null%d/%d/param", tag, ki, sink), p, pIn)
				if ki >= 2 {
					checkStencilParity(t, bank, fmt.Sprintf("%s/null%d/%d/lit", tag, ki, sink),
						makeI64NullConjLiteral(ki, sink, 10, false), in)
					checkStencilParity(t, bank, fmt.Sprintf("%s/null%d/%d/swap", tag, ki, sink),
						makeI64NullConjLiteral(ki, sink, 10, true), in)
				}
			}
		}

		// 6. Bitset + scalar fused predicates (2 kinds x 3 sinks)
		for ki := range stencilBitsetKindCount {
			for _, sink := range stencilConjSinks {
				p := makeI64BitsetConjStencil(ki, sink)
				pIn := cloneOutputBuffers(in)
				pIn.ParamsI64[0] = 10
				checkStencilParity(t, bank, fmt.Sprintf("%s/bitset%d/%d/param", tag, ki, sink), p, pIn)
				checkStencilParity(t, bank, fmt.Sprintf("%s/bitset%d/%d/lit", tag, ki, sink),
					makeI64BitsetConjLiteral(ki, sink, 10, false), in)
				checkStencilParity(t, bank, fmt.Sprintf("%s/bitset%d/%d/swap", tag, ki, sink),
					makeI64BitsetConjLiteral(ki, sink, 10, true), in)
			}
		}

		// 7. Arithmetic + compare (2 kinds x 3 sinks)
		for ki := range stencilArithKindCount {
			for _, sink := range stencilArithSinks {
				p := makeI64ArithCmpStencil(ki, sink)
				pIn := cloneOutputBuffers(in)
				pIn.ParamsI64[0] = 3
				pIn.ParamsI64[1] = 25
				checkStencilParity(t, bank, fmt.Sprintf("%s/arith%d/%d/param", tag, ki, sink), p, pIn)
				checkStencilParity(t, bank, fmt.Sprintf("%s/arith%d/%d/lit", tag, ki, sink),
					makeI64ArithCmpLiteral(ki, sink, 3, 25, false), in)
				checkStencilParity(t, bank, fmt.Sprintf("%s/arith%d/%d/flip", tag, ki, sink),
					makeI64ArithCmpLiteral(ki, sink, 3, 25, true), in)
			}
		}

		// 8. 1-col float64 comparisons (5 ops x 2 sinks)
		for _, op := range stencilF64CmpOps {
			for _, sink := range stencilF64Sinks {
				for _, thr := range f64Thresholds {
					p := makeF64CmpStencil(op, sink)
					pIn := cloneOutputBuffers(in)
					pIn.ParamsF64[0] = thr
					checkStencilParity(t, bank, fmt.Sprintf("%s/f64cmp/%d/%d/param/%g", tag, op, sink, thr), p, pIn)
					checkStencilParity(t, bank, fmt.Sprintf("%s/f64cmp/%d/%d/lit/%g", tag, op, sink, thr),
						makeF64CmpLiteral(op, sink, thr, false), in)
				}
			}
		}
	}
}

func withParamI64(p *Program, in *EvalInput, v0, v1 int64) *Program {
	in.ParamsI64[0] = v0
	in.ParamsI64[1] = v1
	return p
}

func makeI64CmpLiteral(op Op, sink SinkKind, thr int64, flip bool) *Program {
	var nodes []Node
	if flip {
		nodes = []Node{ConstI64(thr), ColRef(0), Binary(op, 0, 1)}
	} else {
		nodes = []Node{ColRef(0), ConstI64(thr), Binary(op, 0, 1)}
	}
	numCols := 1
	valNode := -1
	if sink == SinkSumI64 || sink == SinkMinMaxSumCount {
		nodes = append(nodes, ColRef(1))
		numCols = 2
		valNode = 3
	}
	return &Program{Nodes: nodes, NumCols: numCols, FilterNode: 2, ValueNode: valNode, GroupCol: -1, Sink: sink}
}

func makeI64BetweenLiteral(sink SinkKind, lo, hi int64) *Program {
	nodes := []Node{ColRef(0), ConstI64(lo), ConstI64(hi), Ternary(OpBetween, 0, 1, 2)}
	numCols := 1
	valNode := -1
	if sink == SinkSumI64 || sink == SinkMinMaxSumCount {
		nodes = append(nodes, ColRef(1))
		numCols = 2
		valNode = 4
	}
	return &Program{Nodes: nodes, NumCols: numCols, FilterNode: 3, ValueNode: valNode, GroupCol: -1, Sink: sink}
}

func makeI64ConjLiteral(kind int, sink SinkKind, v0, v1 int64, swap bool) *Program {
	op0, op1 := OpGt, OpLt
	if kind == 1 {
		op0, op1 = OpEq, OpGe
	}
	var nodes []Node
	if swap {
		nodes = []Node{
			ColRef(1), ConstI64(v1), Binary(op1, 0, 1),
			ConstI64(v0), ColRef(0), Binary(flipCmpOp(op0), 3, 4),
			Binary(OpAnd, 2, 5),
		}
	} else {
		nodes = []Node{
			ColRef(0), ConstI64(v0), Binary(op0, 0, 1),
			ColRef(1), ConstI64(v1), Binary(op1, 3, 4),
			Binary(OpAnd, 2, 5),
		}
	}
	return &Program{Nodes: nodes, NumCols: 2, FilterNode: 6, ValueNode: -1, GroupCol: -1, Sink: sink}
}

func makeI64ConjMultiLiteral(kind int, sink SinkKind, v0, v1, v2, v3 int64, reassoc bool) *Program {
	var nodes []Node
	numCols := 3
	switch kind {
	case 0:
		if reassoc {
			nodes = []Node{
				ColRef(2), ConstI64(v2), Binary(OpGt, 0, 1),
				ColRef(1), ConstI64(v1), Binary(OpEq, 3, 4),
				ConstI64(v0), ColRef(0), Binary(OpEq, 6, 7),
				Binary(OpAnd, 5, 2),
				Binary(OpAnd, 8, 9),
			}
		} else {
			nodes = []Node{
				ColRef(0), ConstI64(v0), Binary(OpEq, 0, 1),
				ColRef(1), ConstI64(v1), Binary(OpEq, 3, 4),
				ColRef(2), ConstI64(v2), Binary(OpGt, 6, 7),
				Binary(OpAnd, 2, 5),
				Binary(OpAnd, 9, 8),
			}
		}
	case 1:
		if reassoc {
			nodes = []Node{
				ColRef(2), Unary(OpIsNull, 0),
				ColRef(1), ConstI64(v1), Binary(OpEq, 2, 3),
				ColRef(0), ConstI64(v0), Binary(OpEq, 5, 6),
				Binary(OpAnd, 1, 4),
				Binary(OpAnd, 7, 8),
			}
		} else {
			nodes = []Node{
				ColRef(0), ConstI64(v0), Binary(OpEq, 0, 1),
				ColRef(1), ConstI64(v1), Binary(OpEq, 3, 4),
				ColRef(2), Unary(OpIsNull, 6),
				Binary(OpAnd, 2, 5),
				Binary(OpAnd, 8, 7),
			}
		}
	case 2:
		if reassoc {
			nodes = []Node{
				ColRef(1), ConstI64(v1), Binary(OpGt, 0, 1),
				ConstI64(v2), ColRef(2), Binary(OpGt, 3, 4),
				ColRef(0), ConstI64(v0), Binary(OpEq, 6, 7),
				Binary(OpAnd, 2, 5),
				Binary(OpAnd, 8, 9),
			}
		} else {
			nodes = []Node{
				ColRef(0), ConstI64(v0), Binary(OpEq, 0, 1),
				ColRef(1), ConstI64(v1), Binary(OpGt, 3, 4),
				ColRef(2), ConstI64(v2), Binary(OpLt, 6, 7),
				Binary(OpAnd, 2, 5),
				Binary(OpAnd, 9, 8),
			}
		}
	default:
		numCols = 4
		if reassoc {
			nodes = []Node{
				ColRef(3), ConstI64(v3), Binary(OpGt, 0, 1),
				ColRef(2), ConstI64(v2), Binary(OpEq, 3, 4),
				ColRef(1), ConstI64(v1), Binary(OpEq, 6, 7),
				ColRef(0), ConstI64(v0), Binary(OpEq, 9, 10),
				Binary(OpAnd, 5, 2),
				Binary(OpAnd, 11, 8),
				Binary(OpAnd, 12, 13),
			}
		} else {
			nodes = []Node{
				ColRef(0), ConstI64(v0), Binary(OpEq, 0, 1),
				ColRef(1), ConstI64(v1), Binary(OpEq, 3, 4),
				ColRef(2), ConstI64(v2), Binary(OpEq, 6, 7),
				ColRef(3), ConstI64(v3), Binary(OpGt, 9, 10),
				Binary(OpAnd, 2, 5),
				Binary(OpAnd, 12, 8),
				Binary(OpAnd, 13, 11),
			}
		}
	}
	return &Program{Nodes: nodes, NumCols: numCols, FilterNode: len(nodes) - 1, ValueNode: -1, GroupCol: -1, Sink: sink}
}

func makeI64NullConjLiteral(kind int, sink SinkKind, v0 int64, swap bool) *Program {
	op := OpIsNull
	if kind == 3 {
		op = OpIsNotNull
	}
	var nodes []Node
	if swap {
		nodes = []Node{
			ColRef(1), Unary(op, 0),
			ConstI64(v0), ColRef(0), Binary(OpEq, 2, 3),
			Binary(OpAnd, 1, 4),
		}
	} else {
		nodes = []Node{
			ColRef(0), ConstI64(v0), Binary(OpEq, 0, 1),
			ColRef(1), Unary(op, 3),
			Binary(OpAnd, 2, 4),
		}
	}
	return &Program{Nodes: nodes, NumCols: 2, FilterNode: 5, ValueNode: -1, GroupCol: -1, Sink: sink}
}

func makeI64BitsetConjLiteral(kind int, sink SinkKind, v0 int64, swap bool) *Program {
	var nodes []Node
	mkProbe := func(ref int32) Node {
		if kind == 0 {
			return BitsetLookup(ref)
		}
		return BitsetSlot(0, ref)
	}
	if swap {
		nodes = []Node{
			ColRef(1), mkProbe(0),
			ConstI64(v0), ColRef(0), Binary(OpEq, 2, 3),
			Binary(OpAnd, 1, 4),
		}
	} else {
		nodes = []Node{
			ColRef(0), ConstI64(v0), Binary(OpEq, 0, 1),
			ColRef(1), mkProbe(3),
			Binary(OpAnd, 2, 4),
		}
	}
	return &Program{Nodes: nodes, NumCols: 2, FilterNode: 5, ValueNode: -1, GroupCol: -1, Sink: sink}
}

func makeI64ArithCmpLiteral(kind int, sink SinkKind, v0, v1 int64, flip bool) *Program {
	var nodes []Node
	var fltIdx int
	if kind == 0 {
		if flip {
			nodes = []Node{
				ColRef(1), ColRef(0), Binary(OpAdd, 0, 1),
				ConstI64(v0), Binary(OpLt, 3, 2),
			}
		} else {
			nodes = []Node{
				ColRef(0), ColRef(1), Binary(OpAdd, 0, 1),
				ConstI64(v0), Binary(OpGt, 2, 3),
			}
		}
		fltIdx = 4
	} else {
		if flip {
			nodes = []Node{
				ConstI64(v0), ColRef(0), Binary(OpMul, 0, 1),
				ColRef(1), Binary(OpAdd, 3, 2),
				ConstI64(v1), Binary(OpLt, 5, 4),
			}
		} else {
			nodes = []Node{
				ColRef(0), ConstI64(v0), Binary(OpMul, 0, 1),
				ColRef(1), Binary(OpAdd, 2, 3),
				ConstI64(v1), Binary(OpGt, 4, 5),
			}
		}
		fltIdx = 6
	}
	valNode := -1
	if sink == SinkSumI64 || sink == SinkMinMaxSumCount {
		nodes = append(nodes, ColRef(1))
		valNode = len(nodes) - 1
	}
	return &Program{Nodes: nodes, NumCols: 2, FilterNode: fltIdx, ValueNode: valNode, GroupCol: -1, Sink: sink}
}

func makeF64CmpLiteral(op Op, sink SinkKind, thr float64, flip bool) *Program {
	var nodes []Node
	if flip {
		nodes = []Node{F64Const(thr), F64ColRef(0), Binary(op, 0, 1)}
	} else {
		nodes = []Node{F64ColRef(0), F64Const(thr), Binary(op, 0, 1)}
	}
	numCols := 1
	valNode := -1
	if sink == SinkSumF64 {
		nodes = append(nodes, F64ColRef(1))
		numCols = 2
		valNode = 3
	}
	return &Program{Nodes: nodes, NumCols: numCols, FilterNode: 2, ValueNode: valNode, GroupCol: -1, Sink: sink, FloatMode: FloatStrict}
}

func TestStencilBankNonMatching(t *testing.T) {
	bank, err := NewStencilBank(nil)
	if err != nil {
		t.Fatalf("NewStencilBank: %v", err)
	}
	defer func() { _ = bank.Close() }()

	in := makeStencilTestInput(16, false)
	misses := []*Program{
		nil,
		{Nodes: nil, NumCols: 1, FilterNode: 0, ValueNode: -1, Sink: SinkCount},
		{Nodes: []Node{ColRef(1), ConstI64(5), Binary(OpGt, 0, 1)}, NumCols: 2, FilterNode: 2, ValueNode: -1, Sink: SinkCount},
		{Nodes: []Node{ColRef(0), ParamI64(2), Binary(OpGt, 0, 1)}, NumCols: 1, FilterNode: 2, ValueNode: -1, Sink: SinkCount},
		{Nodes: []Node{ColRef(0), ConstI64(1), ParamI64(1), Ternary(OpBetween, 0, 1, 2)}, NumCols: 1, FilterNode: 3, ValueNode: -1, Sink: SinkCount},
		{Nodes: []Node{ColRef(0), ConstI64(1), Binary(OpGt, 0, 1), ColRef(0)}, NumCols: 2, FilterNode: 2, ValueNode: 3, Sink: SinkSumI64},
		{Nodes: []Node{ColRef(0), ConstI64(1), Binary(OpGe, 0, 1), ColRef(1), ConstI64(2), Binary(OpLt, 3, 4), Binary(OpAnd, 2, 5)}, NumCols: 2, FilterNode: 6, ValueNode: -1, Sink: SinkCount},
		{Nodes: []Node{ColRef(0), ConstI64(1), Binary(OpGt, 0, 1), ColRef(1), ConstI64(2), Binary(OpLt, 3, 4), Binary(OpAnd, 2, 5)}, NumCols: 2, FilterNode: 6, ValueNode: -1, Sink: SinkSumI64},
		{Nodes: []Node{F64ColRef(0), F64Const(1), Binary(OpF64Ne, 0, 1)}, NumCols: 1, FilterNode: 2, ValueNode: -1, Sink: SinkCount},
		{Nodes: []Node{F64ColRef(0), F64Const(1), Binary(OpF64Gt, 0, 1), F64ColRef(1)}, NumCols: 2, FilterNode: 2, ValueNode: 3, Sink: SinkSumF64, FloatMode: FloatReproducible},
		{Nodes: []Node{ColRef(0), ConstI64(1), Binary(OpGt, 0, 1)}, NumCols: 2, FilterNode: 2, ValueNode: -1, Sink: SinkCount, HasGroupCol2: true},
		{Nodes: []Node{ColRef(0), ConstI64(1), Binary(OpGt, 0, 1)}, NumCols: 1, FilterNode: 2, ValueNode: -1, Sink: SinkCount, Aggs: []AggSpec{{Op: AggCount, ValueNode: -1}}},
		{Nodes: []Node{ColRefBitPacked(0, 8), ConstI64(1), Binary(OpGt, 0, 1)}, NumCols: 1, FilterNode: 2, ValueNode: -1, Sink: SinkCount},
		{Nodes: []Node{ColRef(0), ConstI64(1), Binary(OpGt, 9, 1)}, NumCols: 1, FilterNode: 2, ValueNode: -1, Sink: SinkCount},
		// Wrong BitsetSlot index (1 instead of 0)
		{Nodes: []Node{ColRef(0), ConstI64(1), Binary(OpEq, 0, 1), ColRef(1), BitsetSlot(1, 3), Binary(OpAnd, 2, 4)}, NumCols: 2, FilterNode: 5, ValueNode: -1, Sink: SinkCount},
		// Mixed lit/param in 3-way AND
		{Nodes: []Node{ColRef(0), ConstI64(1), Binary(OpEq, 0, 1), ColRef(1), ParamI64(1), Binary(OpEq, 3, 4), ColRef(2), ConstI64(2), Binary(OpGt, 6, 7), Binary(OpAnd, 2, 5), Binary(OpAnd, 9, 8)}, NumCols: 3, FilterNode: 10, ValueNode: -1, Sink: SinkCount},
		// 5-way AND exceeds 4-leaf stencil cap
		{Nodes: []Node{ColRef(0), ConstI64(1), Binary(OpEq, 0, 1), ColRef(1), ConstI64(2), Binary(OpEq, 3, 4), ColRef(2), ConstI64(3), Binary(OpEq, 6, 7), ColRef(3), ConstI64(4), Binary(OpEq, 9, 10), ColRef(0), ConstI64(5), Binary(OpGt, 12, 13), Binary(OpAnd, 2, 5), Binary(OpAnd, 15, 8), Binary(OpAnd, 16, 11), Binary(OpAnd, 17, 14)}, NumCols: 4, FilterNode: 18, ValueNode: -1, Sink: SinkCount},
		// Wrong sink on conj3
		makeI64ConjMultiLiteral(0, SinkSumI64, 1, 2, 3, 0, false),
		// Arithmetic sub instead of add
		{Nodes: []Node{ColRef(0), ColRef(1), Binary(OpSub, 0, 1), ConstI64(5), Binary(OpGt, 2, 3)}, NumCols: 2, FilterNode: 4, ValueNode: -1, Sink: SinkCount},
		// Arithmetic with mismatched ValueNode (col0 * col1)
		{Nodes: []Node{ColRef(0), ColRef(1), Binary(OpAdd, 0, 1), ConstI64(5), Binary(OpGt, 2, 3), Binary(OpMul, 0, 1)}, NumCols: 2, FilterNode: 4, ValueNode: 5, Sink: SinkMinMaxSumCount},
		// Mixed lit/param in (col0 * $0 + col1) > $1
		{Nodes: []Node{ColRef(0), ConstI64(3), Binary(OpMul, 0, 1), ColRef(1), Binary(OpAdd, 2, 3), ParamI64(1), Binary(OpGt, 4, 5)}, NumCols: 2, FilterNode: 6, ValueNode: -1, Sink: SinkCount},
		// IS NULL on col1 (not col0)
		{Nodes: []Node{ColRef(1), Unary(OpIsNull, 0)}, NumCols: 2, FilterNode: 1, ValueNode: -1, Sink: SinkCount},
	}

	var res EvalResult
	for i, p := range misses {
		if _, _, _, ok := bank.Match(p); ok {
			t.Fatalf("case %d: expected Match=false", i)
		}
		matched, err := bank.Eval(p, in, &res)
		if matched || err != nil {
			t.Fatalf("case %d: expected matched=false err=nil, got (%v,%v)", i, matched, err)
		}
	}

	// Matched program with nil input/result returns matched=true, ErrBounds.
	lit := makeI64CmpLiteral(OpGt, SinkCount, 5, false)
	if matched, err := bank.Eval(lit, nil, &res); !matched || err != ErrBounds {
		t.Fatalf("nil input: got (%v,%v) want (true,ErrBounds)", matched, err)
	}
	if matched, err := bank.Eval(lit, in, nil); !matched || err != ErrBounds {
		t.Fatalf("nil result: got (%v,%v) want (true,ErrBounds)", matched, err)
	}
}

func TestStencilBankMatchZeroAlloc(t *testing.T) {
	if raceEnabled {
		t.Skip("alloc count check skipped under -race")
	}
	bank, err := NewStencilBank(nil)
	if err != nil {
		t.Fatalf("NewStencilBank: %v", err)
	}
	defer func() { _ = bank.Close() }()

	progs := []*Program{
		makeI64CmpLiteral(OpGt, SinkCount, 42, false),
		makeI64CmpStencil(OpEq, SinkSumI64),
		makeI64BetweenLiteral(SinkFilterBitmask, -100, 100),
		makeI64ConjLiteral(0, SinkFilterIndices, 5, 50, false),
		makeI64ConjMultiLiteral(0, SinkCount, 10, 20, -1, 0, true),
		makeI64ConjMultiLiteral(1, SinkFilterBitmask, 10, 20, 0, 0, false),
		makeI64ConjMultiLiteral(3, SinkFilterIndices, 10, 20, 1, 0, true),
		makeI64NullStencil(0, SinkCount),
		makeI64NullConjLiteral(3, SinkFilterBitmask, 10, true),
		makeI64BitsetConjLiteral(0, SinkCount, 10, true),
		makeI64BitsetConjLiteral(1, SinkFilterIndices, 10, false),
		makeI64ArithCmpLiteral(0, SinkSumI64, 10, 0, false),
		makeI64ArithCmpLiteral(1, SinkMinMaxSumCount, 3, 25, true),
		makeF64CmpLiteral(OpF64Ge, SinkSumF64, 3.14, false),
	}
	for i, p := range progs {
		allocs := testing.AllocsPerRun(1000, func() {
			cp, _, _, ok := bank.Match(p)
			if !ok || cp == nil {
				t.Fatalf("prog %d failed to match", i)
			}
		})
		if allocs != 0 {
			t.Fatalf("prog %d Match allocated %.2f allocs/run, want 0", i, allocs)
		}
	}
}

func TestStencilBankConcurrent(t *testing.T) {
	bank, err := NewStencilBank(nil)
	if err != nil {
		t.Fatalf("NewStencilBank: %v", err)
	}
	defer func() { _ = bank.Close() }()

	baseIn := makeStencilTestInput(257, true)
	progs := []*Program{
		makeI64CmpLiteral(OpGt, SinkCount, 10, false),
		makeI64BetweenLiteral(SinkSumI64, -50, 50),
		makeI64ConjLiteral(1, SinkFilterBitmask, 0, -10, false),
		makeF64CmpLiteral(OpF64Lt, SinkSumF64, 1.5, false),
	}
	wants := make([]EvalResult, len(progs))
	for i, p := range progs {
		wi := cloneOutputBuffers(baseIn)
		if err := EvalInterpreted(p, wi, &wants[i]); err != nil {
			t.Fatalf("oracle %d: %v", i, err)
		}
	}

	const workers = 8
	iters := scaleRaceIters(400)
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := range workers {
		go func(id int) {
			defer wg.Done()
			in := cloneOutputBuffers(baseIn)
			for i := range iters {
				idx := (id + i) % len(progs)
				var res EvalResult
				matched, err := bank.Eval(progs[idx], in, &res)
				if !matched || err != nil {
					t.Errorf("worker %d iter %d: matched=%v err=%v", id, i, matched, err)
					return
				}
				if res.Count != wants[idx].Count {
					t.Errorf("worker %d iter %d: count=%d want %d", id, i, res.Count, wants[idx].Count)
					return
				}
			}
		}(w)
	}
	wg.Wait()
}

func TestCompilerScratchPool(t *testing.T) {
	pool := NewCompilerScratchPool()
	s := pool.Get()
	if s == nil {
		t.Fatal("Get returned nil")
	}
	s.Nodes[0] = ColRef(3)
	s.Nodes[MaxOps-1] = ConstI64(99)
	s.Types[0] = TypeInt64
	s.Types[MaxOps-1] = TypeFloat64
	pool.Put(s)

	s2 := pool.Get()
	for i := range MaxOps {
		if s2.Nodes[i] != (Node{}) {
			t.Fatalf("Nodes[%d] not cleared after Put/Get", i)
		}
		if s2.Types[i] != TypeInvalid {
			t.Fatalf("Types[%d] not cleared after Put/Get", i)
		}
	}
	pool.Put(s2)

	var nilPool *CompilerScratchPool
	if nilPool.Get() == nil {
		t.Fatal("nil pool Get returned nil")
	}
	nilPool.Put(nil)
	pool.Put(nil)

	const workers = 4
	iters := scaleRaceIters(400)
	var wg sync.WaitGroup
	wg.Add(workers)
	for range workers {
		go func() {
			defer wg.Done()
			for i := range iters {
				sc := pool.Get()
				sc.Nodes[i%MaxOps] = ConstI64(int64(i))
				sc.Types[i%MaxOps] = TypeBool
				pool.Put(sc)
			}
		}()
	}
	wg.Wait()
}

func BenchmarkStencilBank(b *testing.B) {
	bank, err := NewStencilBank(nil)
	if err != nil {
		b.Fatalf("NewStencilBank: %v", err)
	}
	defer func() { _ = bank.Close() }()

	litProg := makeI64BetweenLiteral(SinkSumI64, -100, 100)
	paramProg := makeI64BetweenStencil(SinkSumI64)

	b.Run("Match_Literal", func(b *testing.B) {
		b.ReportAllocs()
		for range b.N {
			cp, _, _, ok := bank.Match(litProg)
			if !ok || cp == nil {
				b.Fatal("expected match")
			}
		}
	})

	b.Run("Match_Param", func(b *testing.B) {
		b.ReportAllocs()
		for range b.N {
			cp, _, _, ok := bank.Match(paramProg)
			if !ok || cp == nil {
				b.Fatal("expected match")
			}
		}
	})

	b.Run("ColdCompile_FreshCache", func(b *testing.B) {
		b.ReportAllocs()
		for range b.N {
			c := NewCodeCache(0)
			cp, err := c.Compile(litProg)
			if err != nil {
				_ = c.Close()
				b.Fatal(err)
			}
			cp.Release()
			_ = c.Close()
		}
	})
}
