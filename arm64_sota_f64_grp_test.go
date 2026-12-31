package exprjit

import (
	"encoding/binary"
	"errors"
	"math"
	"math/rand"
	"testing"
)

func wordsFromBytesLE(b []byte) []uint32 {
	out := make([]uint32, len(b)/4)
	for i := range out {
		out[i] = binary.LittleEndian.Uint32(b[i*4:])
	}
	return out
}

func cloneEvalInputS2(in *EvalInput) EvalInput {
	cp := *in
	if len(in.OutI64) > 0 {
		cp.OutI64 = make([]int64, len(in.OutI64))
		copy(cp.OutI64, in.OutI64)
	}
	if len(in.OutF64) > 0 {
		cp.OutF64 = make([]float64, len(in.OutF64))
		copy(cp.OutF64, in.OutF64)
	}
	if len(in.OutNulls) > 0 {
		cp.OutNulls = make([]uint64, len(in.OutNulls))
		copy(cp.OutNulls, in.OutNulls)
	}
	if len(in.OutIndices) > 0 {
		cp.OutIndices = make([]uint32, len(in.OutIndices))
		copy(cp.OutIndices, in.OutIndices)
	}
	if len(in.OutBitmask) > 0 {
		cp.OutBitmask = make([]uint64, len(in.OutBitmask))
		copy(cp.OutBitmask, in.OutBitmask)
	}
	if len(in.GroupSums) > 0 {
		cp.GroupSums = make([]int64, len(in.GroupSums))
		copy(cp.GroupSums, in.GroupSums)
	}
	if len(in.GroupCounts) > 0 {
		cp.GroupCounts = make([]uint64, len(in.GroupCounts))
		copy(cp.GroupCounts, in.GroupCounts)
	}
	if len(in.HashKeys) > 0 {
		cp.HashKeys = make([]int64, len(in.HashKeys))
		copy(cp.HashKeys, in.HashKeys)
	}
	if len(in.HashKeys2) > 0 {
		cp.HashKeys2 = make([]int64, len(in.HashKeys2))
		copy(cp.HashKeys2, in.HashKeys2)
	}
	if len(in.HashSums) > 0 {
		cp.HashSums = make([]int64, len(in.HashSums))
		copy(cp.HashSums, in.HashSums)
	}
	if len(in.HashCounts) > 0 {
		cp.HashCounts = make([]uint64, len(in.HashCounts))
		copy(cp.HashCounts, in.HashCounts)
	}
	if len(in.HashTouched) > 0 {
		cp.HashTouched = make([]uint32, len(in.HashTouched))
		copy(cp.HashTouched, in.HashTouched)
	}
	for ai := range MaxAggs {
		if len(in.HashAggVals[ai]) > 0 {
			cp.HashAggVals[ai] = make([]int64, len(in.HashAggVals[ai]))
			copy(cp.HashAggVals[ai], in.HashAggVals[ai])
		}
		if len(in.HashAggCounts[ai]) > 0 {
			cp.HashAggCounts[ai] = make([]uint64, len(in.HashAggCounts[ai]))
			copy(cp.HashAggCounts[ai], in.HashAggCounts[ai])
		}
	}
	return cp
}

func assertF64BitsEq(t *testing.T, label string, got, want float64) {
	t.Helper()
	if math.Float64bits(got) != math.Float64bits(want) {
		t.Fatalf("%s mismatch: got=%v (%#016x) want=%v (%#016x)",
			label, got, math.Float64bits(got), want, math.Float64bits(want))
	}
}

func assertF64NearOrBits(t *testing.T, label string, got, want float64, strictBits bool) {
	t.Helper()
	if strictBits {
		assertF64BitsEq(t, label, got, want)
		return
	}
	if math.IsNaN(want) {
		if !math.IsNaN(got) {
			t.Fatalf("%s: got=%v want=NaN", label, got)
		}
		return
	}
	if math.IsInf(want, 0) {
		if math.Float64bits(got) != math.Float64bits(want) {
			t.Fatalf("%s: got=%v want=%v", label, got, want)
		}
		return
	}
	if got == 0 && want == 0 {
		if math.Float64bits(got) != math.Float64bits(want) {
			t.Fatalf("%s zero sign mismatch: got=%#x want=%#x", label, math.Float64bits(got), math.Float64bits(want))
		}
		return
	}
	diff := math.Abs(got - want)
	scale := math.Max(1.0, math.Abs(want))
	if diff > 1e-11*scale {
		t.Fatalf("%s mismatch: got=%.17g want=%.17g diff=%.3e", label, got, want, diff)
	}
}

func f64Node(op Op, a, b, c int32) Node {
	return Node{Op: op, A: a, B: b, C: c}
}

func f64ConstNode(v float64) Node {
	return Node{Op: OpF64Const, Imm: int64(math.Float64bits(v))}
}

func assertResEq(t *testing.T, label string, got, want EvalResult, strictSumBits bool) {
	t.Helper()
	if got.Count != want.Count || got.HasMin != want.HasMin ||
		got.HashGroups != want.HashGroups || got.HashTouchedLen != want.HashTouchedLen ||
		got.HashOverflow != want.HashOverflow {
		t.Fatalf("%s meta mismatch:\n  got =%+v\n  want=%+v", label, got, want)
	}
	assertF64NearOrBits(t, label+".SumF64", got.SumF64, want.SumF64, strictSumBits)
	if want.HasMin {
		assertF64BitsEq(t, label+".MinF64", got.MinF64, want.MinF64)
		assertF64BitsEq(t, label+".MaxF64", got.MaxF64, want.MaxF64)
	}
}

func checkF64NEONBoth(t *testing.T, name string, p *Program, in *EvalInput, initRes EvalResult, strictSumBits bool) {
	t.Helper()
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatalf("%s VerifyIR: %v", name, err)
	}
	if !vp.EligibleForARM64F64NEON() {
		t.Fatalf("%s expected EligibleForARM64F64NEON() == true", name)
	}
	words, raw, err := vp.EmitARM64F64NEON()
	if err != nil {
		t.Fatalf("%s EmitARM64F64NEON: %v", name, err)
	}
	if err := VerifyARM64Code(words); err != nil {
		t.Fatalf("%s VerifyARM64Code: %v", name, err)
	}

	inRef := cloneEvalInputS2(in)
	resRef := initRes
	if err := EvalInterpreted(p, &inRef, &resRef); err != nil {
		t.Fatalf("%s EvalInterpreted: %v", name, err)
	}

	// Emulator check.
	inEmu := cloneEvalInputS2(in)
	resEmu := initRes
	if p.Sink == SinkFilterBitmask && len(inEmu.OutBitmask) > 0 && inEmu.RowCount > 0 {
		clear(inEmu.OutBitmask[:(inEmu.RowCount+63)>>6])
	}
	m := newARM64EmuMem(p, &inEmu, &resEmu)
	if err := runARM64EmuMem(words, m); err != nil {
		t.Fatalf("%s emu failed: %v", name, err)
	}
	m.syncResult(&resEmu)
	assertResEq(t, name+"[emu]", resEmu, resRef, strictSumBits)
	assertSinkOutputsEq(t, name+"[emu]", p, &inEmu, &inRef, resRef.Count)

	// Native M4 Max check.
	inHW := cloneEvalInputS2(in)
	resHW := initRes
	if err := runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
		if err := eval(&inHW, &resHW); err != nil {
			t.Fatalf("%s native eval failed: %v", name, err)
		}
		assertResEq(t, name+"[hw]", resHW, resRef, strictSumBits)
		assertSinkOutputsEq(t, name+"[hw]", p, &inHW, &inRef, resRef.Count)
	}); err != nil {
		t.Fatalf("%s runARM64NativePair: %v", name, err)
	}
}

func assertSinkOutputsEq(t *testing.T, label string, p *Program, got, want *EvalInput, count uint64) {
	t.Helper()
	switch p.Sink {
	case SinkProjectF64:
		for i := range got.RowCount {
			assertF64BitsEq(t, label+".OutF64", got.OutF64[i], want.OutF64[i])
		}
	case SinkFilterIndices:
		for i := range int(count) {
			if got.OutIndices[i] != want.OutIndices[i] {
				t.Fatalf("%s OutIndices[%d]: got=%d want=%d", label, i, got.OutIndices[i], want.OutIndices[i])
			}
		}
	case SinkFilterBitmask:
		nw := (got.RowCount + 63) >> 6
		for i := range nw {
			if got.OutBitmask[i] != want.OutBitmask[i] {
				t.Fatalf("%s OutBitmask[%d]: got=%#x want=%#x", label, i, got.OutBitmask[i], want.OutBitmask[i])
			}
		}
	}
}

func TestARM64SOTAF64GrpNewNEONOps(t *testing.T) {
	negZero := math.Copysign(0, -1)
	customNaN1 := math.Float64frombits(0x7FF8_0000_0000_1234)
	customNaN2 := math.Float64frombits(0x7FF8_0000_0000_5678)
	posInf := math.Inf(1)
	negInf := math.Inf(-1)

	a := []float64{
		1.5, 2.5, -0.0, 0.0,
		customNaN1, 3.0, customNaN2, posInf,
		negInf, 5.0, -3.25, 0.0,
		math.SmallestNonzeroFloat64, -math.SmallestNonzeroFloat64, 10.0, 10.0,
		7.0, customNaN1, -0.0,
	}
	b := []float64{
		2.5, 1.5, 0.0, negZero,
		4.0, customNaN1, customNaN1, 1.0,
		-1.0, 5.0, -4.0, -0.0,
		0.0, 0.0, 5.0, 15.0,
		customNaN2, customNaN2, 0.0,
	}
	c := []float64{
		3.0, 2.0, 1.0, 1.0,
		5.0, 5.0, 5.0, posInf,
		negInf, 10.0, -3.0, 0.0,
		1.0, 1.0, 10.0, 15.0,
		9.0, 9.0, -0.0,
	}
	n := len(a)

	tests := []struct {
		name string
		p    Program
	}{
		{
			name: "OpF64Min2_Project",
			p: Program{
				NumCols:    2,
				Nodes:      []Node{F64ColRef(0), F64ColRef(1), f64Node(OpF64Min2, 0, 1, -1)},
				FilterNode: -1, ValueNode: 2, Sink: SinkProjectF64,
			},
		},
		{
			name: "OpF64Max2_Project",
			p: Program{
				NumCols:    2,
				Nodes:      []Node{F64ColRef(0), F64ColRef(1), f64Node(OpF64Max2, 0, 1, -1)},
				FilterNode: -1, ValueNode: 2, Sink: SinkProjectF64,
			},
		},
		{
			name: "OpF64Select_Project",
			p: Program{
				NumCols: 3,
				Nodes: []Node{
					F64ColRef(0), F64ColRef(1), F64ColRef(2),
					f64Node(OpF64Lt, 0, 1, -1),
					f64Node(OpF64Select, 3, 0, 2),
				},
				FilterNode: -1, ValueNode: 4, Sink: SinkProjectF64,
			},
		},
		{
			name: "OpF64Between_FilterIndices",
			p: Program{
				NumCols: 3,
				Nodes: []Node{
					F64ColRef(0), F64ColRef(1), F64ColRef(2),
					f64Node(OpF64Between, 0, 1, 2),
				},
				FilterNode: 3, ValueNode: -1, Sink: SinkFilterIndices,
			},
		},
		{
			name: "OpF64Between_FilterBitmask",
			p: Program{
				NumCols: 3,
				Nodes: []Node{
					F64ColRef(0), F64ColRef(1), F64ColRef(2),
					f64Node(OpF64Between, 0, 1, 2),
				},
				FilterNode: 3, ValueNode: -1, Sink: SinkFilterBitmask,
			},
		},
		{
			name: "OpF64Between_Const_Count",
			p: Program{
				NumCols: 1,
				Nodes: []Node{
					F64ColRef(0), f64ConstNode(-5.0), f64ConstNode(5.0),
					f64Node(OpF64Between, 0, 1, 2),
				},
				FilterNode: 3, ValueNode: -1, Sink: SinkCount,
			},
		},
		{
			name: "Nested_Min2_Max2_Select_Between",
			p: Program{
				NumCols: 3,
				Nodes: []Node{
					F64ColRef(0), F64ColRef(1), F64ColRef(2),
					f64Node(OpF64Min2, 0, 1, -1),
					f64Node(OpF64Max2, 0, 1, -1),
					f64Node(OpF64Between, 2, 3, 4),
					f64Node(OpF64Select, 5, 3, 4),
				},
				FilterNode: -1, ValueNode: 6, Sink: SinkProjectF64,
			},
		},
	}

	for _, tc := range tests {
		for _, length := range []int{0, 1, 2, 3, 4, 5, 8, n} {
			in := EvalInput{
				RowCount:   length,
				RowBase:    100,
				F64Cols:    [MaxCols][]float64{0: a[:length], 1: b[:length], 2: c[:length]},
				OutF64:     make([]float64, length),
				OutIndices: make([]uint32, length),
				OutBitmask: make([]uint64, (length+63)>>6),
			}
			checkF64NEONBoth(t, tc.name, &tc.p, &in, EvalResult{}, true)
		}
	}
}

func TestARM64SOTAF64GrpMinMaxSumCountF64(t *testing.T) {
	negZero := math.Copysign(0, -1)
	nan1 := math.Float64frombits(0x7FF8_0000_0000_1111)
	nan2 := math.Float64frombits(0x7FF8_0000_0000_2222)
	posInf := math.Inf(1)
	negInf := math.Inf(-1)

	cases := []struct {
		name    string
		vals    []float64
		filt    []float64
		hasFilt bool
		initRes EvalResult
	}{
		{"empty", []float64{}, nil, false, EvalResult{}},
		{"clean_1", []float64{42.5}, nil, false, EvalResult{}},
		{"clean_4", []float64{3.0, 1.0, 4.0, 2.0}, nil, false, EvalResult{}},
		{"clean_19", []float64{9, -2, 5, 1, 7, -10, 3, 8, 2, 6, 4, -1, 12, 0.5, -0.5, 11, 2.5, -3.5, 15}, nil, false, EvalResult{}},
		{"nan_first", []float64{nan1, 1.0, 2.0, 3.0, 4.0, 5.0}, nil, false, EvalResult{}},
		{"nan_second_pair", []float64{1.0, 2.0, nan2, 3.0, 4.0, 5.0}, nil, false, EvalResult{}},
		{"nan_chunk_2", []float64{5.0, 2.0, 8.0, 1.0, 3.0, nan1, 9.0, -4.0, 0.5}, nil, false, EvalResult{}},
		{"nan_filtered_out", []float64{nan1, 2.0, 5.0, -1.0, nan2, 3.0, 4.0, 1.5}, []float64{0, 1, 1, 1, 0, 1, 1, 1}, true, EvalResult{}},
		{"nan_first_matching", []float64{10.0, nan1, 2.0, 3.0, 4.0, 5.0}, []float64{0, 1, 1, 1, 1, 1}, true, EvalResult{}},
		{"negzero_before_poszero", []float64{1.0, negZero, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0}, nil, false, EvalResult{}},
		{"poszero_before_negzero", []float64{1.0, 0.0, negZero, 2.0, 3.0, 4.0, 5.0, 6.0}, nil, false, EvalResult{}},
		{"negzero_filtered_out", []float64{negZero, 1.0, 0.0, 2.0, 3.0, 4.0, 5.0, 6.0}, []float64{0, 1, 1, 1, 1, 1, 1, 1}, true, EvalResult{}},
		{"infs", []float64{posInf, negInf, 1.0, 2.0, posInf, 3.0, negInf, 4.0}, nil, false, EvalResult{}},
		{"only_posinf", []float64{posInf, posInf, posInf, posInf, posInf}, nil, false, EvalResult{}},
		{"only_neginf", []float64{negInf, negInf, negInf, negInf, negInf}, nil, false, EvalResult{}},
		{"all_filtered", []float64{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0}, []float64{0, 0, 0, 0, 0, 0, 0, 0, 0}, true, EvalResult{}},
		{"preinit_hasmin_normal", []float64{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, nil, false, EvalResult{HasMin: true, MinF64: -100, MaxF64: 100, SumF64: 10, Count: 3}},
		{"preinit_hasmin_nan", []float64{1.0, 2.0, 3.0, 4.0, 5.0, 6.0}, nil, false, EvalResult{HasMin: true, MinF64: nan1, MaxF64: nan2, SumF64: 0, Count: 1}},
		{"preinit_hasmin_negzero", []float64{0.0, 2.0, 3.0, 4.0, 5.0, 6.0}, nil, false, EvalResult{HasMin: true, MinF64: negZero, MaxF64: 0.0, SumF64: 0, Count: 1}},
		{"preinit_hasmin_poszero", []float64{negZero, 0.0, 3.0, 4.0, 5.0, 6.0}, nil, false, EvalResult{HasMin: true, MinF64: 0.0, MaxF64: negZero, SumF64: 0, Count: 1}},
	}

	for _, tc := range cases {
		var p Program
		var in EvalInput
		if tc.hasFilt {
			p = Program{
				NumCols: 2,
				Nodes: []Node{
					F64ColRef(0),
					F64ColRef(1),
					f64ConstNode(0.0),
					f64Node(OpF64Gt, 1, 2, -1),
				},
				FilterNode: 3, ValueNode: 0, Sink: SinkMinMaxSumCountF64,
			}
			in = EvalInput{RowCount: len(tc.vals), F64Cols: [MaxCols][]float64{0: tc.vals, 1: tc.filt}}
		} else {
			p = Program{
				NumCols:    1,
				Nodes:      []Node{F64ColRef(0)},
				FilterNode: -1, ValueNode: 0, Sink: SinkMinMaxSumCountF64,
			}
			in = EvalInput{RowCount: len(tc.vals), F64Cols: [MaxCols][]float64{0: tc.vals}}
		}
		checkF64NEONBoth(t, "MM_"+tc.name, &p, &in, tc.initRes, true)
	}

	// Verify single-acc (15 nodes filtered) and 17+ nodes gracefully returning ErrUnsupported.
	nodes15 := []Node{F64ColRef(0), f64ConstNode(1.0)}
	for i := range 11 {
		nodes15 = append(nodes15, f64Node(OpF64Add, int32(i+1), 1, -1))
	}
	nodes15 = append(nodes15, f64ConstNode(0.0), f64Node(OpF64Gt, 0, 13, -1))
	p15 := Program{NumCols: 1, Nodes: nodes15, FilterNode: 14, ValueNode: 12, Sink: SinkMinMaxSumCountF64}
	vals := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, -1, 0, 20}
	checkF64NEONBoth(t, "MM_single_acc_15nodes", &p15, &EvalInput{RowCount: len(vals), F64Cols: [MaxCols][]float64{0: vals}}, EvalResult{}, false)

	// Keep 24 live F64 columns simultaneously to exceed the 23-register SinkMinMaxSumCountF64 pool.
	nodesOver := make([]Node, 0, 48)
	for c := range 24 {
		nodesOver = append(nodesOver, F64ColRef(uint8(c)))
	}
	var cur []int32
	for c := range 24 {
		cur = append(cur, int32(c))
	}
	for len(cur) > 1 {
		var next []int32
		for i := 0; i < len(cur); i += 2 {
			if i+1 < len(cur) {
				nodesOver = append(nodesOver, f64Node(OpF64Add, cur[i], cur[i+1], -1))
				next = append(next, int32(len(nodesOver)-1))
			} else {
				next = append(next, cur[i])
			}
		}
		cur = next
	}
	pOver := Program{NumCols: 24, Nodes: nodesOver, FilterNode: -1, ValueNode: int(cur[0]), Sink: SinkMinMaxSumCountF64}
	vpOver, err := VerifyIR(&pOver)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := vpOver.EmitARM64F64NEON(); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("expected ErrUnsupported for 24-live-col SinkMinMaxSumCountF64, got %v", err)
	}

	// Mixed OpI64ToF64 (strictSeqSum bit-exact).
	i64Vals := []int64{1, 2, 3, 1 << 53, 1, 2, 3, 4, 5}
	pMix := Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), f64Node(OpI64ToF64, 0, -1, -1)},
		FilterNode: -1, ValueNode: 1, Sink: SinkMinMaxSumCountF64,
	}
	checkF64NEONBoth(t, "MM_mixed_I64ToF64", &pMix, &EvalInput{RowCount: len(i64Vals), Cols: [MaxCols][]int64{0: i64Vals}}, EvalResult{}, true)
}

func TestARM64SOTAF64GrpFilterBitmaskAndIndices(t *testing.T) {
	rng := rand.New(rand.NewSource(20261229))
	for _, n := range []int{0, 1, 2, 3, 4, 7, 8, 63, 64, 65, 127, 128, 129, 259} {
		x := make([]float64, n)
		y := make([]float64, n)
		for i := range n {
			x[i] = float64(rng.Intn(200) - 100)
			y[i] = float64(rng.Intn(200) - 100)
			if i%37 == 0 && n > 0 {
				x[i] = math.NaN()
			}
			if i%29 == 0 && n > 0 {
				x[i] = math.Copysign(0, -1)
			}
		}
		for _, sink := range []SinkKind{SinkFilterIndices, SinkFilterBitmask} {
			for _, filtered := range []bool{false, true} {
				p := Program{
					NumCols: 2,
					Nodes: []Node{
						F64ColRef(0), F64ColRef(1),
						f64Node(OpF64Ge, 0, 1, -1),
					},
					FilterNode: -1, ValueNode: -1, Sink: sink,
				}
				if filtered {
					p.FilterNode = 2
				}
				in := EvalInput{
					RowCount:   n,
					RowBase:    17,
					F64Cols:    [MaxCols][]float64{0: x, 1: y},
					OutIndices: make([]uint32, n),
					OutBitmask: make([]uint64, (n+63)>>6),
				}
				checkF64NEONBoth(t, "Filter", &p, &in, EvalResult{}, true)
			}
		}
	}
}

func checkMultiAggBoth(t *testing.T, name string, p *Program, in *EvalInput, initRes EvalResult, strictSumBits bool) {
	t.Helper()
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatalf("%s VerifyIR: %v", name, err)
	}
	words, raw, err := vp.EmitARM64F64MultiAggNEON()
	if err != nil {
		t.Fatalf("%s EmitARM64F64MultiAggNEON: %v", name, err)
	}
	if err := VerifyARM64Code(words); err != nil {
		t.Fatalf("%s VerifyARM64Code: %v", name, err)
	}

	inRef := cloneEvalInputS2(in)
	resRef := initRes
	if err := EvalInterpreted(p, &inRef, &resRef); err != nil {
		t.Fatalf("%s EvalInterpreted: %v", name, err)
	}

	checkAggs := func(lbl string, got, want EvalResult) {
		t.Helper()
		if got.Count != want.Count {
			t.Fatalf("%s Count: got=%d want=%d", lbl, got.Count, want.Count)
		}
		for ai, agg := range p.Aggs {
			ga, wa := got.AggResults[ai], want.AggResults[ai]
			if ga.Count != wa.Count || ga.HasVal != wa.HasVal {
				t.Fatalf("%s agg[%d] meta: got=%+v want=%+v", lbl, ai, ga, wa)
			}
			switch agg.Op {
			case AggSumI64:
				if ga.SumI64 != wa.SumI64 {
					t.Fatalf("%s agg[%d] SumI64: got=%d want=%d", lbl, ai, ga.SumI64, wa.SumI64)
				}
			case AggMinI64:
				if wa.HasVal && ga.MinI64 != wa.MinI64 {
					t.Fatalf("%s agg[%d] MinI64: got=%d want=%d", lbl, ai, ga.MinI64, wa.MinI64)
				}
			case AggMaxI64:
				if wa.HasVal && ga.MaxI64 != wa.MaxI64 {
					t.Fatalf("%s agg[%d] MaxI64: got=%d want=%d", lbl, ai, ga.MaxI64, wa.MaxI64)
				}
			case AggSumF64:
				if wa.HasVal {
					assertF64NearOrBits(t, lbl+".SumF64", ga.SumF64, wa.SumF64, strictSumBits)
				}
			case AggMinF64:
				if wa.HasVal {
					assertF64BitsEq(t, lbl+".MinF64", ga.MinF64, wa.MinF64)
				}
			case AggMaxF64:
				if wa.HasVal {
					assertF64BitsEq(t, lbl+".MaxF64", ga.MaxF64, wa.MaxF64)
				}
			}
		}
	}

	inEmu := cloneEvalInputS2(in)
	resEmu := initRes
	m := newARM64EmuMem(p, &inEmu, &resEmu)
	if err := runARM64EmuMem(words, m); err != nil {
		t.Fatalf("%s emu failed: %v", name, err)
	}
	m.syncResult(&resEmu)
	checkAggs(name+"[emu]", resEmu, resRef)

	inHW := cloneEvalInputS2(in)
	resHW := initRes
	if err := runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
		if err := eval(&inHW, &resHW); err != nil {
			t.Fatalf("%s native eval failed: %v", name, err)
		}
		checkAggs(name+"[hw]", resHW, resRef)
	}); err != nil {
		t.Fatalf("%s runARM64NativePair: %v", name, err)
	}
}

func TestARM64SOTAF64GrpMultiAggNEON(t *testing.T) {
	negZero := math.Copysign(0, -1)
	nan1 := math.Float64frombits(0x7FF8_0000_0000_AAAA)
	price := []float64{10.5, 20.0, 5.25, -3.5, 100.0, 0.0, 7.75, 42.0, 1.25, 9.0, 13.5, 2.0, -8.0}
	qty := []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13}
	filt := []float64{1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1}

	p := Program{
		NumCols: 3,
		Nodes: []Node{
			F64ColRef(0),
			ColRef(1),
			F64ColRef(2),
			f64ConstNode(0.0),
			f64Node(OpF64Gt, 2, 3, -1),
		},
		FilterNode: 4, ValueNode: -1, Sink: SinkMultiAgg,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumF64, ValueNode: 0},
			{Op: AggMinF64, ValueNode: 0},
			{Op: AggMaxF64, ValueNode: 0},
			{Op: AggSumI64, ValueNode: 1},
			{Op: AggMinI64, ValueNode: 1},
			{Op: AggMaxI64, ValueNode: 1},
		},
	}
	for _, length := range []int{0, 1, 2, 3, 4, 5, 8, len(price)} {
		in := EvalInput{RowCount: length, F64Cols: [MaxCols][]float64{0: price[:length], 2: filt[:length]}, Cols: [MaxCols][]int64{1: qty[:length]}}
		checkMultiAggBoth(t, "F64MultiAgg_mixed", &p, &in, EvalResult{}, false)
	}

	// Special values: NaN first, -0.0 before +0.0, pre-initialized HasVal.
	pNoFilt := Program{
		NumCols: 1, Nodes: []Node{F64ColRef(0)}, FilterNode: -1, ValueNode: -1, Sink: SinkMultiAgg,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumF64, ValueNode: 0},
			{Op: AggMinF64, ValueNode: 0},
			{Op: AggMaxF64, ValueNode: 0},
		},
	}
	for _, tc := range []struct {
		name string
		vals []float64
		init EvalResult
	}{
		{"nan_first", []float64{nan1, 1.0, 2.0, 3.0, 4.0}, EvalResult{}},
		{"nan_mid", []float64{1.0, 2.0, 3.0, 4.0, nan1, 5.0, 6.0}, EvalResult{}},
		{"negzero", []float64{1.0, negZero, 0.0, 2.0, 3.0, 4.0}, EvalResult{}},
		{"poszero_negzero", []float64{1.0, 0.0, negZero, 2.0, 3.0, 4.0}, EvalResult{}},
		{"infs", []float64{math.Inf(1), math.Inf(-1), 0.0, 1.0, 2.0}, EvalResult{}},
		{"preinit", []float64{1.0, 2.0, 3.0, 4.0, 5.0}, EvalResult{
			Count: 2,
			AggResults: [MaxAggs]AggResult{
				0: {Count: 2},
				1: {SumF64: 100.0, Count: 2, HasVal: true},
				2: {MinF64: -50.0, Count: 2, HasVal: true},
				3: {MaxF64: 50.0, Count: 2, HasVal: true},
			},
		}},
	} {
		checkMultiAggBoth(t, "F64MultiAgg_"+tc.name, &pNoFilt, &EvalInput{RowCount: len(tc.vals), F64Cols: [MaxCols][]float64{0: tc.vals}}, tc.init, true)
	}

	// Unfiltered SumF64 + Count only (dual-acc fast path).
	pSumOnly := Program{
		NumCols: 1, Nodes: []Node{F64ColRef(0), f64ConstNode(2.0), f64Node(OpF64Mul, 0, 1, -1)},
		FilterNode: -1, ValueNode: -1, Sink: SinkMultiAgg,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumF64, ValueNode: 0},
			{Op: AggSumF64, ValueNode: 2},
		},
	}
	checkMultiAggBoth(t, "F64MultiAgg_SumOnly", &pSumOnly, &EvalInput{RowCount: len(price), F64Cols: [MaxCols][]float64{0: price}}, EvalResult{}, false)
}

func checkGroupedHashStateEq(t *testing.T, label string, p *Program, gotIn, wantIn *EvalInput, gotRes, wantRes EvalResult, strictSumBits bool) {
	t.Helper()
	if gotRes.Count != wantRes.Count || gotRes.HashGroups != wantRes.HashGroups ||
		gotRes.HashTouchedLen != wantRes.HashTouchedLen || gotRes.HashOverflow != wantRes.HashOverflow {
		t.Fatalf("%s meta mismatch:\n  got =%+v\n  want=%+v", label, gotRes, wantRes)
	}
	hCap := len(wantIn.HashKeys)
	for sl := range hCap {
		if gotIn.HashCounts[sl] != wantIn.HashCounts[sl] {
			t.Fatalf("%s HashCounts[%d]: got=%d want=%d", label, sl, gotIn.HashCounts[sl], wantIn.HashCounts[sl])
		}
		if wantIn.HashCounts[sl] == 0 {
			continue
		}
		if gotIn.HashKeys[sl] != wantIn.HashKeys[sl] {
			t.Fatalf("%s HashKeys[%d]: got=%d want=%d", label, sl, gotIn.HashKeys[sl], wantIn.HashKeys[sl])
		}
		if p.HasGroupCol2 && gotIn.HashKeys2[sl] != wantIn.HashKeys2[sl] {
			t.Fatalf("%s HashKeys2[%d]: got=%d want=%d", label, sl, gotIn.HashKeys2[sl], wantIn.HashKeys2[sl])
		}
		checkGroupedAggSlotEq(t, label, p, sl, gotIn, wantIn, strictSumBits)
	}
	nTouch := min(int(wantRes.HashTouchedLen), len(wantIn.HashTouched))
	for i := range nTouch {
		if gotIn.HashTouched[i] != wantIn.HashTouched[i] {
			t.Fatalf("%s HashTouched[%d]: got=%d want=%d", label, i, gotIn.HashTouched[i], wantIn.HashTouched[i])
		}
	}
}

func checkGroupedAggSlotEq(t *testing.T, label string, p *Program, sl int, gotIn, wantIn *EvalInput, strictSumBits bool) {
	t.Helper()
	for ai, agg := range p.Aggs {
		gc, wc := gotIn.HashAggCounts[ai][sl], wantIn.HashAggCounts[ai][sl]
		if gc != wc {
			t.Fatalf("%s slot=%d agg[%d] count: got=%d want=%d", label, sl, ai, gc, wc)
		}
		if wc == 0 || agg.Op == AggCount {
			continue
		}
		gv, wv := gotIn.HashAggVals[ai][sl], wantIn.HashAggVals[ai][sl]
		switch agg.Op {
		case AggSumI64, AggMinI64, AggMaxI64:
			if gv != wv {
				t.Fatalf("%s slot=%d agg[%d] I64 val: got=%d want=%d", label, sl, ai, gv, wv)
			}
		case AggSumF64:
			assertF64NearOrBits(t, label+".SumF64", math.Float64frombits(uint64(gv)), math.Float64frombits(uint64(wv)), strictSumBits)
		case AggMinF64, AggMaxF64:
			assertF64BitsEq(t, label+".ExtF64", math.Float64frombits(uint64(gv)), math.Float64frombits(uint64(wv)))
		}
	}
}

func makeTPCHQ1Program() Program {
	// TPC-H Q1:
	//   SELECT l_returnflag, l_linestatus,
	//          sum(l_quantity), sum(l_extendedprice),
	//          sum(l_extendedprice * (1 - l_discount)),
	//          sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)),
	//          sum(l_discount), count(*), min(l_quantity), max(l_extendedprice)
	//   WHERE l_shipdate <= param0
	//   GROUP BY l_returnflag, l_linestatus
	return Program{
		NumCols:      7,
		GroupCol:     0, // l_returnflag
		GroupCol2:    1, // l_linestatus
		HasGroupCol2: true,
		Sink:         SinkHashGroupMultiAgg,
		Nodes: []Node{
			ColRef(2),                    // 0: l_shipdate
			{Op: OpParamI64, Imm: 0},     // 1: param0 cutoff
			{Op: OpLe, A: 0, B: 1},       // 2: l_shipdate <= cutoff
			F64ColRef(3),                 // 3: l_quantity
			F64ColRef(4),                 // 4: l_extendedprice
			F64ColRef(5),                 // 5: l_discount
			F64ColRef(6),                 // 6: l_tax
			f64ConstNode(1.0),            // 7: 1.0
			f64Node(OpF64Sub, 7, 5, -1),  // 8: 1 - disc
			f64Node(OpF64Mul, 4, 8, -1),  // 9: disc_price
			f64Node(OpF64Add, 7, 6, -1),  // 10: 1 + tax
			f64Node(OpF64Mul, 9, 10, -1), // 11: charge
		},
		FilterNode: 2,
		ValueNode:  -1,
		Aggs: []AggSpec{
			{Op: AggSumF64, ValueNode: 3},  // 0: sum_qty
			{Op: AggSumF64, ValueNode: 4},  // 1: sum_base_price
			{Op: AggSumF64, ValueNode: 9},  // 2: sum_disc_price
			{Op: AggSumF64, ValueNode: 11}, // 3: sum_charge
			{Op: AggSumF64, ValueNode: 5},  // 4: sum_disc
			{Op: AggCount, ValueNode: -1},  // 5: count_order
			{Op: AggMinF64, ValueNode: 3},  // 6: min_qty
			{Op: AggMaxF64, ValueNode: 4},  // 7: max_price
		},
	}
}

func makeTPCHQ1Data(n int, withNulls bool) EvalInput {
	rng := rand.New(rand.NewSource(19980902))
	rf := make([]int64, n)
	ls := make([]int64, n)
	sd := make([]int64, n)
	qty := make([]float64, n)
	price := make([]float64, n)
	disc := make([]float64, n)
	tax := make([]float64, n)
	flags := []int64{'A', 'N', 'R'}
	statuses := []int64{'F', 'O'}
	for i := range n {
		rf[i] = flags[rng.Intn(len(flags))]
		ls[i] = statuses[rng.Intn(len(statuses))]
		sd[i] = int64(19920101 + rng.Intn(700))
		qty[i] = float64(1 + rng.Intn(50))
		price[i] = qty[i] * float64(900+rng.Intn(200))
		disc[i] = float64(rng.Intn(11)) * 0.01
		tax[i] = float64(rng.Intn(9)) * 0.01
	}
	const hCap = 64
	in := EvalInput{
		RowCount:    n,
		Cols:        [MaxCols][]int64{0: rf, 1: ls, 2: sd},
		F64Cols:     [MaxCols][]float64{3: qty, 4: price, 5: disc, 6: tax},
		ParamsI64:   [MaxParams]int64{0: 19920600},
		HashKeys:    make([]int64, hCap),
		HashKeys2:   make([]int64, hCap),
		HashCounts:  make([]uint64, hCap),
		HashTouched: make([]uint32, hCap),
	}
	if withNulls {
		nw := (n + 63) >> 6
		for _, c := range []int{0, 1, 2, 3, 4} {
			bm := make([]uint64, nw)
			for i := range n {
				if (i+c*7)%19 == 0 {
					bm[i>>6] |= 1 << (uint(i) & 63)
				}
			}
			in.ColNulls[c] = bm
		}
	}
	for ai := range 8 {
		in.HashAggVals[ai] = make([]int64, hCap)
		in.HashAggCounts[ai] = make([]uint64, hCap)
	}
	return in
}

func TestARM64SOTAF64GrpTPCHQ1HashMultiAgg(t *testing.T) {
	p := makeTPCHQ1Program()
	vp, err := VerifyIR(&p)
	if err != nil {
		t.Fatalf("VerifyIR Q1: %v", err)
	}
	words, raw, noNullRaw, err := vp.EmitARM64HashMultiAgg()
	if err != nil {
		t.Fatalf("EmitARM64HashMultiAgg Q1: %v", err)
	}
	if err := VerifyARM64HashCode(words); err != nil {
		t.Fatalf("VerifyARM64HashCode Q1 raw: %v", err)
	}
	if len(noNullRaw) == 0 {
		t.Fatal("expected non-empty noNullRaw for TPC-H Q1")
	}
	nnWords := wordsFromBytesLE(noNullRaw)
	if err := VerifyARM64HashCode(nnWords); err != nil {
		t.Fatalf("VerifyARM64HashCode Q1 noNullRaw: %v", err)
	}

	for _, tc := range []struct {
		name      string
		n         int
		withNulls bool
	}{
		{"empty", 0, false},
		{"small_1", 1, false},
		{"small_8", 8, false},
		{"medium_257_nonull", 257, false},
		{"medium_257_null", 257, true},
		{"large_2048_nonull", 2048, false},
		{"large_2048_null", 2048, true},
	} {
		in := makeTPCHQ1Data(tc.n, tc.withNulls)
		inRef := cloneEvalInputS2(&in)
		var resRef EvalResult
		if err := EvalInterpreted(&p, &inRef, &resRef); err != nil {
			t.Fatalf("Q1[%s] interp: %v", tc.name, err)
		}

		// Nullable variant (emulator + HW).
		inEmu := cloneEvalInputS2(&in)
		var resEmu EvalResult
		m := newARM64EmuMem(&p, &inEmu, &resEmu)
		if err := runARM64EmuMem(words, m); err != nil {
			t.Fatalf("Q1[%s] emu: %v", tc.name, err)
		}
		m.syncResult(&resEmu)
		checkGroupedHashStateEq(t, "Q1_"+tc.name+"[emu]", &p, &inEmu, &inRef, resEmu, resRef, true)

		inHW := cloneEvalInputS2(&in)
		var resHW EvalResult
		if err := runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			if err := eval(&inHW, &resHW); err != nil {
				t.Fatalf("Q1[%s] hw: %v", tc.name, err)
			}
			checkGroupedHashStateEq(t, "Q1_"+tc.name+"[hw]", &p, &inHW, &inRef, resHW, resRef, true)
		}); err != nil {
			t.Fatalf("Q1[%s] runARM64NativePair: %v", tc.name, err)
		}

		// No-null variant when input has no NULLs.
		if !tc.withNulls {
			inNNEmu := cloneEvalInputS2(&in)
			var resNNEmu EvalResult
			mNN := newARM64EmuMem(&p, &inNNEmu, &resNNEmu)
			if err := runARM64EmuMem(nnWords, mNN); err != nil {
				t.Fatalf("Q1[%s] nn-emu: %v", tc.name, err)
			}
			mNN.syncResult(&resNNEmu)
			checkGroupedHashStateEq(t, "Q1_"+tc.name+"[nn-emu]", &p, &inNNEmu, &inRef, resNNEmu, resRef, true)

			inNNHW := cloneEvalInputS2(&in)
			var resNNHW EvalResult
			if err := runARM64NativePair(vp, noNullRaw, nil, func(eval func(*EvalInput, *EvalResult) error) {
				if err := eval(&inNNHW, &resNNHW); err != nil {
					t.Fatalf("Q1[%s] nn-hw: %v", tc.name, err)
				}
				checkGroupedHashStateEq(t, "Q1_"+tc.name+"[nn-hw]", &p, &inNNHW, &inRef, resNNHW, resRef, true)
			}); err != nil {
				t.Fatalf("Q1[%s] nn runARM64NativePair: %v", tc.name, err)
			}
		}
	}
}

func TestARM64SOTAF64GrpHashMultiAggEdgeCases(t *testing.T) {
	negZero := math.Copysign(0, -1)
	nan1 := math.Float64frombits(0x7FF8_0000_0000_CAFE)

	// 1-col with extreme keys, overflow, touched truncation, stale HashAggVals, OpNullIf.
	keys := []int64{0, -1, math.MinInt64, math.MaxInt64, 0, -1, 42, 42, 99}
	valsI := []int64{10, -5, 100, -200, 3, 7, 1, 2, 50}
	valsF := []float64{negZero, nan1, 1.5, math.Inf(1), 0.0, 2.5, 3.0, -1.0, math.Inf(-1)}
	nullV := []uint64{0b0010_0000} // row 5 null

	p1 := Program{
		NumCols: 3, GroupCol: 0, Sink: SinkHashGroupMultiAgg,
		Nodes: []Node{ColRef(1), F64ColRef(2)}, FilterNode: -1, ValueNode: -1,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggCount, ValueNode: 0},
			{Op: AggSumI64, ValueNode: 0},
			{Op: AggMinI64, ValueNode: 0},
			{Op: AggMaxI64, ValueNode: 0},
			{Op: AggSumF64, ValueNode: 1},
			{Op: AggMinF64, ValueNode: 1},
			{Op: AggMaxF64, ValueNode: 1},
		},
	}
	vp1, err := VerifyIR(&p1)
	if err != nil {
		t.Fatal(err)
	}
	words1, raw1, _, err := vp1.EmitARM64HashMultiAgg()
	if err != nil {
		t.Fatal(err)
	}
	if err := VerifyARM64HashCode(words1); err != nil {
		t.Fatal(err)
	}

	// Test both normal (hCap=16, full HashTouched) AND overflow+truncated HashTouched (hCap=4, touchedCap=2).
	for _, tc := range []struct {
		name       string
		hCap       int
		touchedCap int
	}{
		{"normal_1col", 16, 16},
		{"overflow_and_trunc_touched", 4, 2},
	} {
		in := EvalInput{
			RowCount:    len(keys),
			Cols:        [MaxCols][]int64{0: keys, 1: valsI},
			F64Cols:     [MaxCols][]float64{2: valsF},
			ColNulls:    [MaxCols][]uint64{1: nullV},
			HashKeys:    make([]int64, tc.hCap),
			HashCounts:  make([]uint64, tc.hCap),
			HashTouched: make([]uint32, tc.touchedCap),
		}
		for ai := range p1.Aggs {
			in.HashAggVals[ai] = make([]int64, tc.hCap)
			in.HashAggCounts[ai] = make([]uint64, tc.hCap)
			// Poison HashAggVals when HashAggCounts == 0 to verify AggSumF64 treats initial acc as +0.0!
			for sl := range tc.hCap {
				in.HashAggVals[ai][sl] = int64(math.Float64bits(9999.0))
			}
		}
		inRef := cloneEvalInputS2(&in)
		var resRef EvalResult
		if err := EvalInterpreted(&p1, &inRef, &resRef); err != nil {
			t.Fatal(err)
		}
		inEmu := cloneEvalInputS2(&in)
		var resEmu EvalResult
		m := newARM64EmuMem(&p1, &inEmu, &resEmu)
		if err := runARM64EmuMem(words1, m); err != nil {
			t.Fatalf("%s emu: %v", tc.name, err)
		}
		m.syncResult(&resEmu)
		checkGroupedHashStateEq(t, tc.name+"[emu]", &p1, &inEmu, &inRef, resEmu, resRef, true)

		inHW := cloneEvalInputS2(&in)
		var resHW EvalResult
		if err := runARM64NativePair(vp1, raw1, nil, func(eval func(*EvalInput, *EvalResult) error) {
			if err := eval(&inHW, &resHW); err != nil {
				t.Fatalf("%s hw: %v", tc.name, err)
			}
			checkGroupedHashStateEq(t, tc.name+"[hw]", &p1, &inHW, &inRef, resHW, resRef, true)
		}); err != nil {
			t.Fatal(err)
		}
		if tc.name == "overflow_and_trunc_touched" && (!resRef.HashOverflow || resRef.HashTouchedLen != 4) {
			t.Fatalf("expected HashOverflow=true and HashTouchedLen=4, got %+v", resRef)
		}
	}

	// OpNullIf must suppress noNullRaw!
	pNullIf := Program{
		NumCols: 2, GroupCol: 0, Sink: SinkHashGroupMultiAgg,
		Nodes:      []Node{ColRef(1), ConstI64(10), {Op: OpNullIf, A: 0, B: 1}},
		FilterNode: -1, ValueNode: -1,
		Aggs: []AggSpec{{Op: AggSumI64, ValueNode: 2}},
	}
	vpNI, err := VerifyIR(&pNullIf)
	if err != nil {
		t.Fatal(err)
	}
	_, _, nnNI, err := vpNI.EmitARM64HashMultiAgg()
	if err != nil {
		t.Fatal(err)
	}
	if nnNI != nil {
		t.Fatal("expected noNullRaw == nil when program contains OpNullIf")
	}

	// MaxAggs (16 aggs) stress test!
	aggs16 := make([]AggSpec, MaxAggs)
	ops := []AggOp{AggCount, AggSumI64, AggMinI64, AggMaxI64, AggSumF64, AggMinF64, AggMaxF64}
	for i := range MaxAggs {
		op := ops[i%len(ops)]
		vn := int32(0)
		if op == AggCount && i%2 == 0 {
			vn = -1
		} else if op == AggSumF64 || op == AggMinF64 || op == AggMaxF64 {
			vn = 1
		}
		aggs16[i] = AggSpec{Op: op, ValueNode: vn}
	}
	p16 := Program{
		NumCols: 3, GroupCol: 0, Sink: SinkHashGroupMultiAgg,
		Nodes: []Node{ColRef(1), F64ColRef(2)}, FilterNode: -1, ValueNode: -1,
		Aggs: aggs16,
	}
	vp16, err := VerifyIR(&p16)
	if err != nil {
		t.Fatal(err)
	}
	w16, r16, _, err := vp16.EmitARM64HashMultiAgg()
	if err != nil {
		t.Fatal(err)
	}
	if err := VerifyARM64HashCode(w16); err != nil {
		t.Fatal(err)
	}
	in16 := EvalInput{
		RowCount: len(keys), Cols: [MaxCols][]int64{0: keys, 1: valsI}, F64Cols: [MaxCols][]float64{2: valsF},
		HashKeys: make([]int64, 16), HashCounts: make([]uint64, 16), HashTouched: make([]uint32, 16),
	}
	for ai := range MaxAggs {
		in16.HashAggVals[ai] = make([]int64, 16)
		in16.HashAggCounts[ai] = make([]uint64, 16)
	}
	in16Ref := cloneEvalInputS2(&in16)
	var res16Ref EvalResult
	_ = EvalInterpreted(&p16, &in16Ref, &res16Ref)
	in16HW := cloneEvalInputS2(&in16)
	var res16HW EvalResult
	if err := runARM64NativePair(vp16, r16, nil, func(eval func(*EvalInput, *EvalResult) error) {
		if err := eval(&in16HW, &res16HW); err != nil {
			t.Fatal(err)
		}
		checkGroupedHashStateEq(t, "MaxAggs16[hw]", &p16, &in16HW, &in16Ref, res16HW, res16Ref, true)
	}); err != nil {
		t.Fatal(err)
	}
}

func TestARM64SOTAF64GrpDirectGroupMultiAgg(t *testing.T) {
	negZero := math.Copysign(0, -1)
	nan1 := math.Float64frombits(0x7FF8_0000_0000_BEEF)
	const maxGrp = 8

	// Includes negative, == maxGrp, > maxGrp, NULL group key, NULL values, NaN, -0.0.
	grps := []int64{0, -1, 7, 8, 100, 3, 0, 2, 3, 7, 4, 1}
	valsI := []int64{10, 99, -5, 88, 77, 20, -3, 15, 30, 12, 0, -100}
	valsF := []float64{negZero, 1.0, nan1, 2.0, 3.0, 4.5, 0.0, math.Inf(1), math.Inf(-1), 2.5, 1.0, -7.25}
	filt := []int64{1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1}
	grpNull := []uint64{1 << 10} // row 10 group key is NULL
	valNull := []uint64{1 << 6}  // row 6 valI is NULL

	p := Program{
		NumCols: 4, GroupCol: 0, MaxGroups: maxGrp, Sink: SinkGroupMultiAgg,
		Nodes:      []Node{ColRef(1), F64ColRef(2), ColRef(3), ConstI64(0), {Op: OpNe, A: 2, B: 3}},
		FilterNode: 4, ValueNode: -1,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggCount, ValueNode: 0},
			{Op: AggSumI64, ValueNode: 0},
			{Op: AggMinI64, ValueNode: 0},
			{Op: AggMaxI64, ValueNode: 0},
			{Op: AggSumF64, ValueNode: 1},
			{Op: AggMinF64, ValueNode: 1},
			{Op: AggMaxF64, ValueNode: 1},
		},
	}
	vp, err := VerifyIR(&p)
	if err != nil {
		t.Fatal(err)
	}
	words, raw, err := vp.EmitARM64GroupMultiAgg()
	if err != nil {
		t.Fatalf("EmitARM64GroupMultiAgg: %v", err)
	}
	if err := VerifyARM64Code(words); err != nil {
		t.Fatalf("VerifyARM64Code GroupMultiAgg: %v", err)
	}

	in := EvalInput{
		RowCount: len(grps),
		Cols:     [MaxCols][]int64{0: grps, 1: valsI, 3: filt},
		F64Cols:  [MaxCols][]float64{2: valsF},
		ColNulls: [MaxCols][]uint64{0: grpNull, 1: valNull},
	}
	for ai := range p.Aggs {
		in.HashAggVals[ai] = make([]int64, maxGrp)
		in.HashAggCounts[ai] = make([]uint64, maxGrp)
		for g := range maxGrp {
			in.HashAggVals[ai][g] = int64(math.Float64bits(12345.0)) // poison stale bits
		}
	}

	inRef := cloneEvalInputS2(&in)
	var resRef EvalResult
	if err := EvalInterpreted(&p, &inRef, &resRef); err != nil {
		t.Fatal(err)
	}

	inEmu := cloneEvalInputS2(&in)
	var resEmu EvalResult
	m := newARM64EmuMem(&p, &inEmu, &resEmu)
	// Phase-0 newARM64EmuMem does not yet populate offMaxGroups for SinkGroupMultiAgg.
	binary.LittleEndian.PutUint64(m.args[offMaxGroups:], uint64(p.MaxGroups))
	if err := runARM64EmuMem(words, m); err != nil {
		t.Fatalf("GroupMultiAgg emu: %v", err)
	}
	m.syncResult(&resEmu)
	if resEmu.Count != resRef.Count {
		t.Fatalf("GroupMultiAgg[emu] count: got=%d want=%d", resEmu.Count, resRef.Count)
	}
	for g := range maxGrp {
		checkGroupedAggSlotEq(t, "GroupMultiAgg[emu]", &p, g, &inEmu, &inRef, true)
	}

	inHW := cloneEvalInputS2(&in)
	var resHW EvalResult
	if err := runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
		if err := eval(&inHW, &resHW); err != nil {
			t.Fatalf("GroupMultiAgg hw: %v", err)
		}
		if resHW.Count != resRef.Count {
			t.Fatalf("GroupMultiAgg[hw] count: got=%d want=%d", resHW.Count, resRef.Count)
		}
		for g := range maxGrp {
			checkGroupedAggSlotEq(t, "GroupMultiAgg[hw]", &p, g, &inHW, &inRef, true)
		}
	}); err != nil {
		t.Fatal(err)
	}
}

func TestARM64SOTAF64GrpFuzz(t *testing.T) {
	iters := scaleRaceIters(120)
	rng := rand.New(rand.NewSource(424242))
	for iter := range iters {
		n := rng.Intn(97)
		a := make([]float64, n)
		b := make([]float64, n)
		for i := range n {
			a[i] = math.Round((rng.Float64()*200-100)*100) / 100
			b[i] = math.Round((rng.Float64()*200-100)*100) / 100
			switch rng.Intn(40) {
			case 0:
				a[i] = math.NaN()
			case 1:
				a[i] = math.Copysign(0, -1)
			case 2:
				a[i] = math.Inf(1)
			case 3:
				a[i] = math.Inf(-1)
			}
		}
		p := Program{
			NumCols: 2,
			Nodes: []Node{
				F64ColRef(0), F64ColRef(1),
				f64Node(OpF64Min2, 0, 1, -1),
				f64Node(OpF64Max2, 0, 1, -1),
				f64Node(OpF64Lt, 0, 1, -1),
				f64Node(OpF64Select, 4, 2, 3),
			},
			FilterNode: 4, ValueNode: 5, Sink: SinkMinMaxSumCountF64,
		}
		in := EvalInput{RowCount: n, F64Cols: [MaxCols][]float64{0: a, 1: b}}
		checkF64NEONBoth(t, "fuzz_MM", &p, &in, EvalResult{}, false)
		_ = iter
	}
}

func BenchmarkARM64SOTATPC_H_Q1_HashMultiAgg(b *testing.B) {
	const n = 16384
	p := makeTPCHQ1Program()
	vp, err := VerifyIR(&p)
	if err != nil {
		b.Fatal(err)
	}
	_, raw, noNullRaw, err := vp.EmitARM64HashMultiAgg()
	if err != nil {
		b.Fatal(err)
	}
	in := makeTPCHQ1Data(n, false)

	b.Run("interp", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(n * (3*8 + 4*8)))
		for b.Loop() {
			clear(in.HashCounts)
			for ai := range 8 {
				clear(in.HashAggCounts[ai])
				clear(in.HashAggVals[ai])
			}
			var res EvalResult
			_ = EvalInterpreted(&p, &in, &res)
		}
	})
	b.Run("native_nullable", func(b *testing.B) {
		_ = runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			b.ResetTimer()
			b.ReportAllocs()
			b.SetBytes(int64(n * (3*8 + 4*8)))
			for b.Loop() {
				clear(in.HashCounts)
				for ai := range 8 {
					clear(in.HashAggCounts[ai])
					clear(in.HashAggVals[ai])
				}
				var res EvalResult
				_ = eval(&in, &res)
			}
		})
	})
	b.Run("native_nonull", func(b *testing.B) {
		_ = runARM64NativePair(vp, noNullRaw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			b.ResetTimer()
			b.ReportAllocs()
			b.SetBytes(int64(n * (3*8 + 4*8)))
			for b.Loop() {
				clear(in.HashCounts)
				for ai := range 8 {
					clear(in.HashAggCounts[ai])
					clear(in.HashAggVals[ai])
				}
				var res EvalResult
				_ = eval(&in, &res)
			}
		})
	})
}

func BenchmarkARM64SOTAF64MinMaxSumCountNEON(b *testing.B) {
	const n = 16384
	x := make([]float64, n)
	for i := range n {
		x[i] = float64((i*37)%10000) * 0.125
	}
	p := Program{NumCols: 1, Nodes: []Node{F64ColRef(0)}, FilterNode: -1, ValueNode: 0, Sink: SinkMinMaxSumCountF64}
	vp, _ := VerifyIR(&p)
	_, neonRaw, _ := vp.EmitARM64F64NEON()
	_, scalarRaw, _ := vp.EmitARM64F64()
	in := EvalInput{RowCount: n, F64Cols: [MaxCols][]float64{0: x}}

	b.Run("interp", func(b *testing.B) {
		b.SetBytes(n * 8)
		for b.Loop() {
			var res EvalResult
			_ = EvalInterpreted(&p, &in, &res)
		}
	})
	b.Run("scalar_jit", func(b *testing.B) {
		_ = runARM64NativePair(vp, scalarRaw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			b.ResetTimer()
			b.SetBytes(n * 8)
			for b.Loop() {
				var res EvalResult
				_ = eval(&in, &res)
			}
		})
	})
	b.Run("neon_4row", func(b *testing.B) {
		_ = runARM64NativePair(vp, neonRaw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			b.ResetTimer()
			b.SetBytes(n * 8)
			for b.Loop() {
				var res EvalResult
				_ = eval(&in, &res)
			}
		})
	})
}

func BenchmarkARM64SOTAF64MultiAggNEON(b *testing.B) {
	const n = 16384
	x := make([]float64, n)
	for i := range n {
		x[i] = float64((i*53)%10000) * 0.25
	}
	p := Program{
		NumCols: 1, Nodes: []Node{F64ColRef(0)}, FilterNode: -1, ValueNode: -1, Sink: SinkMultiAgg,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumF64, ValueNode: 0},
			{Op: AggMinF64, ValueNode: 0},
			{Op: AggMaxF64, ValueNode: 0},
		},
	}
	vp, _ := VerifyIR(&p)
	_, neonRaw, _ := vp.EmitARM64F64MultiAggNEON()
	_, scalarRaw, _, _ := vp.EmitARM64MultiAgg()
	in := EvalInput{RowCount: n, F64Cols: [MaxCols][]float64{0: x}}

	b.Run("interp", func(b *testing.B) {
		b.SetBytes(n * 8)
		for b.Loop() {
			var res EvalResult
			_ = EvalInterpreted(&p, &in, &res)
		}
	})
	b.Run("scalar_jit", func(b *testing.B) {
		_ = runARM64NativePair(vp, scalarRaw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			b.ResetTimer()
			b.SetBytes(n * 8)
			for b.Loop() {
				var res EvalResult
				_ = eval(&in, &res)
			}
		})
	})
	b.Run("neon_4row", func(b *testing.B) {
		_ = runARM64NativePair(vp, neonRaw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			b.ResetTimer()
			b.SetBytes(n * 8)
			for b.Loop() {
				var res EvalResult
				_ = eval(&in, &res)
			}
		})
	})
}

func BenchmarkARM64SOTAGroupMultiAgg(b *testing.B) {
	const n = 16384
	const maxGrp = 8
	grps := make([]int64, n)
	qty := make([]int64, n)
	price := make([]float64, n)
	for i := range n {
		grps[i] = int64(i & (maxGrp - 1))
		qty[i] = int64(1 + (i % 50))
		price[i] = float64(qty[i]) * 10.5
	}
	p := Program{
		NumCols: 3, GroupCol: 0, MaxGroups: maxGrp, Sink: SinkGroupMultiAgg,
		Nodes: []Node{ColRef(1), F64ColRef(2)}, FilterNode: -1, ValueNode: -1,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumI64, ValueNode: 0},
			{Op: AggSumF64, ValueNode: 1},
			{Op: AggMinF64, ValueNode: 1},
			{Op: AggMaxF64, ValueNode: 1},
		},
	}
	vp, _ := VerifyIR(&p)
	_, raw, _ := vp.EmitARM64GroupMultiAgg()
	in := EvalInput{RowCount: n, Cols: [MaxCols][]int64{0: grps, 1: qty}, F64Cols: [MaxCols][]float64{2: price}}
	for ai := range p.Aggs {
		in.HashAggVals[ai] = make([]int64, maxGrp)
		in.HashAggCounts[ai] = make([]uint64, maxGrp)
	}

	b.Run("interp", func(b *testing.B) {
		b.SetBytes(n * 24)
		for b.Loop() {
			for ai := range p.Aggs {
				clear(in.HashAggCounts[ai])
				clear(in.HashAggVals[ai])
			}
			var res EvalResult
			_ = EvalInterpreted(&p, &in, &res)
		}
	})
	b.Run("native_direct", func(b *testing.B) {
		_ = runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			b.ResetTimer()
			b.SetBytes(n * 24)
			for b.Loop() {
				for ai := range p.Aggs {
					clear(in.HashAggCounts[ai])
					clear(in.HashAggVals[ai])
				}
				var res EvalResult
				_ = eval(&in, &res)
			}
		})
	})
}
