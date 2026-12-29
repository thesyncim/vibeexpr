package exprjit

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func s4F64Eq(a, b float64, allowReassoc bool) bool {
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

func s4HashGroupsEqual(t *testing.T, label string, p *Program, inGot *EvalInput, resGot EvalResult, inWant *EvalInput, resWant EvalResult) {
	t.Helper()
	if resGot.Count != resWant.Count ||
		resGot.HashGroups != resWant.HashGroups ||
		resGot.HashOverflow != resWant.HashOverflow ||
		resGot.HashTouchedLen != resWant.HashTouchedLen ||
		resGot.Sum != 0 || resGot.Min != 0 || resGot.Max != 0 {
		t.Fatalf("%s result mismatch: got=%+v want=%+v", label, resGot, resWant)
	}
	type gKey struct {
		k1, k2 int64
	}
	collect := func(in *EvalInput, res EvalResult) map[gKey]int {
		m := make(map[gKey]int, res.HashGroups)
		for slot := range in.HashCounts {
			if in.HashCounts[slot] == 0 {
				continue
			}
			k := gKey{k1: in.HashKeys[slot]}
			if p.HasGroupCol2 {
				k.k2 = in.HashKeys2[slot]
			}
			m[k] = slot
		}
		return m
	}
	gm := collect(inGot, resGot)
	wm := collect(inWant, resWant)
	if len(gm) != len(wm) {
		t.Fatalf("%s group count mismatch: got=%d want=%d", label, len(gm), len(wm))
	}
	if len(inGot.HashTouched) > 0 {
		nGot := min(int(resGot.HashTouchedLen), len(inGot.HashTouched))
		nWant := min(int(resWant.HashTouchedLen), len(inWant.HashTouched))
		if nGot != nWant {
			t.Fatalf("%s touched len mismatch: got=%d want=%d", label, nGot, nWant)
		}
		for i := range nGot {
			if inGot.HashTouched[i] != inWant.HashTouched[i] {
				t.Fatalf("%s touched[%d] mismatch: got=%d want=%d", label, i, inGot.HashTouched[i], inWant.HashTouched[i])
			}
		}
	}
	for k, ws := range wm {
		gs, ok := gm[k]
		if !ok {
			t.Fatalf("%s missing group %+v", label, k)
		}
		if inGot.HashCounts[gs] != inWant.HashCounts[ws] {
			t.Fatalf("%s group %+v row count got=%d want=%d", label, k, inGot.HashCounts[gs], inWant.HashCounts[ws])
		}
		for ai, agg := range p.Aggs {
			gc := inGot.HashAggCounts[ai][gs]
			wc := inWant.HashAggCounts[ai][ws]
			if gc != wc {
				t.Fatalf("%s group %+v agg[%d] count got=%d want=%d", label, k, ai, gc, wc)
			}
			if agg.Op == AggCount || gc == 0 {
				continue
			}
			gv := inGot.HashAggVals[ai][gs]
			wv := inWant.HashAggVals[ai][ws]
			switch agg.Op {
			case AggSumI64, AggMinI64, AggMaxI64:
				if gv != wv {
					t.Fatalf("%s group %+v agg[%d] i64 got=%d want=%d", label, k, ai, gv, wv)
				}
			case AggSumF64, AggMinF64, AggMaxF64:
				gf := math.Float64frombits(uint64(gv))
				wf := math.Float64frombits(uint64(wv))
				if !s4F64Eq(gf, wf, false) {
					t.Fatalf("%s group %+v agg[%d] f64 got=%v(%#x) want=%v(%#x)", label, k, ai, gf, uint64(gv), wf, uint64(wv))
				}
			}
		}
	}
}

func s4CloneEvalInput(in *EvalInput, numAggs int) EvalInput {
	cp := *in
	if len(in.OutIndices) > 0 {
		cp.OutIndices = slices.Clone(in.OutIndices)
	}
	if len(in.OutBitmask) > 0 {
		cp.OutBitmask = slices.Clone(in.OutBitmask)
	}
	if len(in.OutF64) > 0 {
		cp.OutF64 = slices.Clone(in.OutF64)
	}
	if len(in.OutNulls) > 0 {
		cp.OutNulls = slices.Clone(in.OutNulls)
	}
	if len(in.HashKeys) > 0 {
		cp.HashKeys = slices.Clone(in.HashKeys)
	}
	if len(in.HashKeys2) > 0 {
		cp.HashKeys2 = slices.Clone(in.HashKeys2)
	}
	if len(in.HashCounts) > 0 {
		cp.HashCounts = slices.Clone(in.HashCounts)
	}
	if len(in.HashTouched) > 0 {
		cp.HashTouched = slices.Clone(in.HashTouched)
	}
	for ai := range numAggs {
		if len(in.HashAggVals[ai]) > 0 {
			cp.HashAggVals[ai] = slices.Clone(in.HashAggVals[ai])
		}
		if len(in.HashAggCounts[ai]) > 0 {
			cp.HashAggCounts[ai] = slices.Clone(in.HashAggCounts[ai])
		}
	}
	return cp
}

func TestAMD64SOTAF64GrpDeepDAGAndSinks(t *testing.T) {
	// 25-node F64 DAG exercising hoisted const/param, Neg, Abs, Min2, Max2,
	// Between, Select, Coalesce, Add/Sub/Mul/Div, comparisons, And/Or/Not.
	buildDeep := func(sink SinkKind) *Program {
		var b Builder
		b.Reset(4)
		c0 := b.F64Col(0)                               // 0
		neg0 := b.Unary(OpF64Neg, c0)                   // 1
		abs0 := b.Unary(OpF64Abs, neg0)                 // 2
		c1 := b.F64Col(1)                               // 3
		k1 := b.ConstF64(1.5)                           // 4
		coal := b.Binary(OpF64Coalesce, c1, k1)         // 5
		s1 := b.Binary(OpF64Add, abs0, coal)            // 6
		kHi := b.ConstF64(25.0)                         // 7
		m1 := b.Binary(OpF64Min2, s1, kHi)              // 8
		kLo := b.ConstF64(-5.0)                         // 9
		m2 := b.Binary(OpF64Max2, m1, kLo)              // 10
		c2 := b.F64Col(2)                               // 11
		p0 := b.ParamF64(0)                             // 12
		d1 := b.Binary(OpF64Sub, c2, p0)                // 13
		d2 := b.Binary(OpF64Mul, m2, d1)                // 14
		c3 := b.F64Col(3)                               // 15
		abs3 := b.Unary(OpF64Abs, c3)                   // 16
		kDen := b.ConstF64(1.5)                         // 17
		den := b.Binary(OpF64Add, abs3, kDen)           // 18
		val := b.Binary(OpF64Div, d2, den)              // 19
		kLo2 := b.ConstF64(-5.0)                        // 20
		kHi2 := b.ConstF64(25.0)                        // 21
		btw := b.Ternary(OpF64Between, val, kLo2, kHi2) // 22
		nbtw := b.Unary(OpNot, btw)                     // 23
		sel := b.Ternary(OpF64Select, nbtw, c2, val)    // 24
		valRoot := int32(-1)
		if sink == SinkSumF64 || sink == SinkMinMaxSumCountF64 || sink == SinkProjectF64 {
			valRoot = sel
		}
		filtRoot := btw
		if sink == SinkProjectF64 {
			filtRoot = -1
		}
		p, err := b.Program(sink, filtRoot, valRoot)
		if err != nil {
			t.Fatalf("Builder.Program(%d): %v", sink, err)
		}
		if len(p.Nodes) != 25 {
			t.Fatalf("expected 25 nodes, got %d", len(p.Nodes))
		}
		return &p
	}

	const maxRows = 65
	var fCols [MaxCols][]float64
	rng := rand.New(rand.NewPCG(42, 4242))
	for c := range 4 {
		fCols[c] = make([]float64, maxRows)
		for r := range maxRows {
			fCols[c][r] = rng.Float64()*40.0 - 20.0
		}
	}

	sinks := []SinkKind{
		SinkCount,
		SinkSumF64,
		SinkFilterIndices,
		SinkFilterBitmask,
		SinkProjectF64,
	}
	rowCounts := []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65}
	for _, sink := range sinks {
		p := buildDeep(sink)
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatalf("sink=%d VerifyIR: %v", sink, err)
		}
		if !vp.EligibleForAMD64F64AVX2() {
			t.Fatalf("sink=%d expected eligible for 25-node DAG, rejected: %s", sink, vp.amd64F64AVX2RejectReason())
		}
		code, err := vp.EmitAMD64F64AVX2()
		if err != nil {
			t.Fatalf("sink=%d EmitAMD64F64AVX2: %v", sink, err)
		}
		if err := VerifyAMD64Code(code); err != nil {
			t.Fatalf("sink=%d VerifyAMD64Code: %v", sink, err)
		}
		for _, rows := range rowCounts {
			inWant := EvalInput{
				RowCount:   rows,
				RowBase:    100,
				F64Cols:    fCols,
				ParamsF64:  [MaxParams]float64{0: 1.25},
				OutIndices: make([]uint32, rows),
				OutBitmask: make([]uint64, (rows+63)>>6),
				OutF64:     make([]float64, rows),
				OutNulls:   make([]uint64, (rows+63)>>6),
			}
			inGot := s4CloneEvalInput(&inWant, 0)
			var want, got EvalResult
			if err := EvalInterpreted(p, &inWant, &want); err != nil {
				t.Fatalf("sink=%d rows=%d interp: %v", sink, rows, err)
			}
			m := newEmuMem(p, &inGot, &got)
			if err := runAMD64Emu(code, m); err != nil {
				t.Fatalf("sink=%d rows=%d emu trap: %v", sink, rows, err)
			}
			m.syncResult(&got)
			if got.Count != want.Count || got.HasMin != want.HasMin ||
				!s4F64Eq(got.SumF64, want.SumF64, true) ||
				!s4F64Eq(got.MinF64, want.MinF64, false) ||
				!s4F64Eq(got.MaxF64, want.MaxF64, false) {
				t.Fatalf("sink=%d rows=%d result mismatch got=%+v want=%+v", sink, rows, got, want)
			}
			switch sink {
			case SinkFilterIndices:
				if !slices.Equal(inGot.OutIndices[:got.Count], inWant.OutIndices[:want.Count]) {
					t.Fatalf("sink=FilterIndices rows=%d mismatch got=%v want=%v", rows, inGot.OutIndices[:got.Count], inWant.OutIndices[:want.Count])
				}
			case SinkFilterBitmask:
				if !slices.Equal(inGot.OutBitmask, inWant.OutBitmask) {
					t.Fatalf("sink=FilterBitmask rows=%d mismatch got=%x want=%x", rows, inGot.OutBitmask, inWant.OutBitmask)
				}
			case SinkProjectF64:
				for r := range rows {
					if !s4F64Eq(inGot.OutF64[r], inWant.OutF64[r], false) {
						t.Fatalf("sink=ProjectF64 rows=%d r=%d got=%v want=%v", rows, r, inGot.OutF64[r], inWant.OutF64[r])
					}
				}
				if !slices.Equal(inGot.OutNulls, inWant.OutNulls) {
					t.Fatalf("sink=ProjectF64 rows=%d nulls mismatch", rows)
				}
			}
		}
	}

	// Descriptive ErrUnsupported on OpI64ToF64 / OpF64Sqrt / OpF64ToI64Trunc.
	for _, tc := range []struct {
		name string
		p    Program
	}{
		{"I64ToF64", Program{NumCols: 1, Sink: SinkSumF64, FilterNode: -1, ValueNode: 1, Nodes: []Node{ColRef(0), Unary(OpI64ToF64, 0)}}},
		{"F64Sqrt", Program{NumCols: 1, Sink: SinkSumF64, FilterNode: -1, ValueNode: 1, Nodes: []Node{F64ColRef(0), Unary(OpF64Sqrt, 0)}}},
		{"F64ToI64Trunc", Program{NumCols: 1, Sink: SinkCount, FilterNode: 3, ValueNode: -1, Nodes: []Node{F64ColRef(0), Unary(OpF64ToI64Trunc, 0), ConstI64(1), Binary(OpEq, 1, 2)}}},
	} {
		vp, err := VerifyIR(&tc.p)
		if err != nil {
			t.Fatalf("%s VerifyIR: %v", tc.name, err)
		}
		if _, err := vp.EmitAMD64F64AVX2(); !errors.Is(err, ErrUnsupported) || err.Error() == ErrUnsupported.Error() {
			t.Fatalf("%s expected descriptive ErrUnsupported, got %v", tc.name, err)
		}
	}
}

func TestAMD64SOTAF64GrpMinMaxNaNAndMultiMorsel(t *testing.T) {
	negZero := math.Copysign(0, -1)
	posInf := math.Inf(1)
	negInf := math.Inf(-1)
	nan := math.NaN()

	p := &Program{
		NumCols:    2,
		Sink:       SinkMinMaxSumCountF64,
		FilterNode: 2,
		ValueNode:  0,
		Nodes:      []Node{F64ColRef(0), F64ColRef(1), Binary(OpF64Gt, 0, 1)},
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatal(err)
	}
	code, err := vp.EmitAMD64F64AVX2()
	if err != nil {
		t.Fatal(err)
	}

	pUnfilt := &Program{
		NumCols:    1,
		Sink:       SinkMinMaxSumCountF64,
		FilterNode: -1,
		ValueNode:  0,
		Nodes:      []Node{F64ColRef(0)},
	}
	vpU, err := VerifyIR(pUnfilt)
	if err != nil {
		t.Fatal(err)
	}
	codeU, err := vpU.EmitAMD64F64AVX2()
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name    string
		vals    []float64
		preInit EvalResult
	}{
		{"first_nan_lane0", []float64{nan, 5, 2, 9, 1}, EvalResult{}},
		{"first_nan_lane2", []float64{5, 2, nan, 9, 1}, EvalResult{}},
		{"later_nan", []float64{5, 2, 9, nan, 1, nan}, EvalResult{}},
		{"all_neg_zero", []float64{negZero, negZero, negZero, negZero, negZero}, EvalResult{}},
		{"all_pos_zero", []float64{0, 0, 0, 0, 0}, EvalResult{}},
		{"pos_then_neg_zero", []float64{0, negZero, 0, negZero}, EvalResult{}},
		{"neg_then_pos_zero", []float64{negZero, 0, negZero, 0}, EvalResult{}},
		{"infs", []float64{posInf, 1, negInf, 2, posInf}, EvalResult{}},
		{"preinit_nan", []float64{1, 2, 3, 4, 5}, EvalResult{HasMin: true, MinF64: nan, MaxF64: nan, Count: 1}},
		{"preinit_finite", []float64{nan, 5, 2, 9, 100}, EvalResult{HasMin: true, MinF64: 3.0, MaxF64: 10.0, SumF64: 13.0, Count: 2}},
		{"preinit_empty_vec", []float64{1, 2}, EvalResult{HasMin: true, MinF64: -7.0, MaxF64: 7.0, SumF64: 0.0, Count: 3}},
	}
	for _, tc := range cases {
		in := EvalInput{RowCount: len(tc.vals), F64Cols: [MaxCols][]float64{0: tc.vals}}
		want, got := tc.preInit, tc.preInit
		if err := EvalInterpreted(pUnfilt, &in, &want); err != nil {
			t.Fatalf("%s interp: %v", tc.name, err)
		}
		m := newEmuMem(pUnfilt, &in, &got)
		if err := runAMD64Emu(codeU, m); err != nil {
			t.Fatalf("%s emu: %v", tc.name, err)
		}
		m.syncResult(&got)
		if got.Count != want.Count || got.HasMin != want.HasMin ||
			!s4F64Eq(got.MinF64, want.MinF64, false) ||
			!s4F64Eq(got.MaxF64, want.MaxF64, false) ||
			!s4F64Eq(got.SumF64, want.SumF64, true) {
			t.Fatalf("%s mismatch got=%+v want=%+v", tc.name, got, want)
		}
	}

	// Filtered: first match in lane 3, earlier lanes skipped.
	vals := []float64{1, 2, 3, 4, 5, 6, 7, 8}
	thresh := []float64{10, 10, 10, 3, 10, 10, 10, 10}
	inF := EvalInput{RowCount: len(vals), F64Cols: [MaxCols][]float64{0: vals, 1: thresh}}
	var wantF, gotF EvalResult
	_ = EvalInterpreted(p, &inF, &wantF)
	mF := newEmuMem(p, &inF, &gotF)
	if err := runAMD64Emu(code, mF); err != nil {
		t.Fatalf("filtered lane3 emu: %v", err)
	}
	mF.syncResult(&gotF)
	if gotF != wantF {
		t.Fatalf("filtered lane3 got=%+v want=%+v", gotF, wantF)
	}

	// Filtered: first match is NaN in lane 2 (lanes 0,1 skipped).
	valsN := []float64{1, 2, nan, 5, 6, 7, 8, 9}
	threshN := []float64{10, 10, 1, 1, 1, 1, 1, 1}
	pNe := &Program{
		NumCols:    2,
		Sink:       SinkMinMaxSumCountF64,
		FilterNode: 2,
		ValueNode:  0,
		Nodes:      []Node{F64ColRef(0), F64ColRef(1), Binary(OpF64Ne, 0, 1)},
	}
	vpNe, err := VerifyIR(pNe)
	if err != nil {
		t.Fatal(err)
	}
	codeNe, err := vpNe.EmitAMD64F64AVX2()
	if err != nil {
		t.Fatal(err)
	}
	threshNe := []float64{1, 2, 1, 1, 1, 1, 1, 1}
	inN := EvalInput{RowCount: len(valsN), F64Cols: [MaxCols][]float64{0: valsN, 1: threshNe}}
	_ = threshN
	var wantN, gotN EvalResult
	_ = EvalInterpreted(pNe, &inN, &wantN)
	mN := newEmuMem(pNe, &inN, &gotN)
	if err := runAMD64Emu(codeNe, mN); err != nil {
		t.Fatalf("filtered nan lane2 emu: %v", err)
	}
	mN.syncResult(&gotN)
	if gotN.Count != wantN.Count || !gotN.HasMin || !math.IsNaN(gotN.MinF64) || !math.IsNaN(gotN.MaxF64) || !math.IsNaN(gotN.SumF64) {
		t.Fatalf("filtered nan lane2 got=%+v want=%+v", gotN, wantN)
	}

	// All rows filtered out.
	threshAll := []float64{99, 99, 99, 99, 99, 99, 99, 99}
	inEmpty := EvalInput{RowCount: len(vals), F64Cols: [MaxCols][]float64{0: vals, 1: threshAll}}
	var wantE, gotE EvalResult
	_ = EvalInterpreted(p, &inEmpty, &wantE)
	mE := newEmuMem(p, &inEmpty, &gotE)
	if err := runAMD64Emu(code, mE); err != nil {
		t.Fatalf("empty filter emu: %v", err)
	}
	mE.syncResult(&gotE)
	if gotE != wantE {
		t.Fatalf("empty filter got=%+v want=%+v", gotE, wantE)
	}

	// Multi-morsel SinkFilterIndices (exercises safe fallback path when rCnt + 3 >= rowCount).
	pFI := &Program{
		NumCols:    2,
		Sink:       SinkFilterIndices,
		FilterNode: 2,
		ValueNode:  -1,
		Nodes:      []Node{F64ColRef(0), F64ColRef(1), Binary(OpF64Ge, 0, 1)},
	}
	vpFI, err := VerifyIR(pFI)
	if err != nil {
		t.Fatal(err)
	}
	codeFI, err := vpFI.EmitAMD64F64AVX2()
	if err != nil {
		t.Fatal(err)
	}
	outW := make([]uint32, 16)
	outG := make([]uint32, 16)
	var wantFI, gotFI EvalResult
	for _, base := range []int{0, 6} {
		vSlice := []float64{5, 1, 8, 9, 2, 7}
		tSlice := []float64{3, 3, 3, 3, 3, 3}
		inW := EvalInput{RowCount: 6, RowBase: base, F64Cols: [MaxCols][]float64{0: vSlice, 1: tSlice}, OutIndices: outW}
		inG := EvalInput{RowCount: 6, RowBase: base, F64Cols: [MaxCols][]float64{0: vSlice, 1: tSlice}, OutIndices: outG}
		_ = EvalInterpreted(pFI, &inW, &wantFI)
		m := newEmuMem(pFI, &inG, &gotFI)
		if err := runAMD64Emu(codeFI, m); err != nil {
			t.Fatalf("multi-morsel FilterIndices base=%d emu: %v", base, err)
		}
		m.syncResult(&gotFI)
	}
	if gotFI.Count != wantFI.Count || !slices.Equal(outG[:gotFI.Count], outW[:wantFI.Count]) {
		t.Fatalf("multi-morsel FilterIndices mismatch got=%v(%d) want=%v(%d)", outG[:gotFI.Count], gotFI.Count, outW[:wantFI.Count], wantFI.Count)
	}
}

func TestAMD64SOTAF64GrpMultiAggAVX2(t *testing.T) {
	p := &Program{
		NumCols:    2,
		Sink:       SinkMultiAgg,
		FilterNode: 3,
		ValueNode:  -1,
		Nodes: []Node{
			F64ColRef(0),           // 0: price
			F64ColRef(1),           // 1: disc
			F64Const(0.05),         // 2
			Binary(OpF64Ge, 1, 2),  // 3: disc >= 0.05
			F64Const(1.0),          // 4
			Binary(OpF64Sub, 4, 1), // 5: 1 - disc
			Binary(OpF64Mul, 0, 5), // 6: net price
		},
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumF64, ValueNode: 0},
			{Op: AggSumF64, ValueNode: 6},
			{Op: AggMaxF64, ValueNode: 6},
			{Op: AggCount, ValueNode: 6},
		},
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatalf("VerifyIR: %v", err)
	}
	code, err := vp.EmitAMD64F64MultiAggAVX2()
	if err != nil {
		t.Fatalf("EmitAMD64F64MultiAggAVX2: %v", err)
	}
	if err := VerifyAMD64Code(code); err != nil {
		t.Fatalf("VerifyAMD64Code: %v", err)
	}

	price := []float64{10.5, 20.0, math.NaN(), 3.5, 99.0, -4.0, math.Copysign(0, -1), 0.0, 12.25, 7.75, 50.0, 1.0, 2.0}
	disc := []float64{0.01, 0.10, 0.20, 0.05, 0.02, 0.08, 0.06, 0.07, 0.09, 0.00, 0.15, 0.12, 0.03}
	for _, rows := range []int{0, 1, 3, 4, 5, 8, 9, len(price)} {
		in := EvalInput{RowCount: rows, F64Cols: [MaxCols][]float64{0: price[:rows], 1: disc[:rows]}}
		var want, got EvalResult
		if err := EvalInterpreted(p, &in, &want); err != nil {
			t.Fatalf("rows=%d interp: %v", rows, err)
		}
		m := newEmuMem(p, &in, &got)
		if err := runAMD64Emu(code, m); err != nil {
			t.Fatalf("rows=%d emu: %v", rows, err)
		}
		m.syncResult(&got)
		if got.Count != want.Count {
			t.Fatalf("rows=%d count got=%d want=%d", rows, got.Count, want.Count)
		}
		for ai, agg := range p.Aggs {
			ga, wa := got.AggResults[ai], want.AggResults[ai]
			if ga.Count != wa.Count || ga.HasVal != wa.HasVal {
				t.Fatalf("rows=%d agg[%d] meta got=%+v want=%+v", rows, ai, ga, wa)
			}
			switch agg.Op {
			case AggSumF64:
				if !s4F64Eq(ga.SumF64, wa.SumF64, true) {
					t.Fatalf("rows=%d agg[%d] SumF64 got=%v want=%v", rows, ai, ga.SumF64, wa.SumF64)
				}
			case AggMinF64:
				if !s4F64Eq(ga.MinF64, wa.MinF64, false) {
					t.Fatalf("rows=%d agg[%d] MinF64 got=%v want=%v", rows, ai, ga.MinF64, wa.MinF64)
				}
			case AggMaxF64:
				if !s4F64Eq(ga.MaxF64, wa.MaxF64, false) {
					t.Fatalf("rows=%d agg[%d] MaxF64 got=%v want=%v", rows, ai, ga.MaxF64, wa.MaxF64)
				}
			}
		}
	}

	// Reject I64 value agg and over-budget 6-value-agg program cleanly with descriptive ErrUnsupported.
	pBad := &Program{
		NumCols:    1,
		Sink:       SinkMultiAgg,
		FilterNode: -1,
		ValueNode:  -1,
		Nodes:      []Node{ColRef(0)},
		Aggs:       []AggSpec{{Op: AggSumI64, ValueNode: 0}},
	}
	vpBad, err := VerifyIR(pBad)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := vpBad.EmitAMD64F64MultiAggAVX2(); !errors.Is(err, ErrUnsupported) || err.Error() == ErrUnsupported.Error() {
		t.Fatalf("expected descriptive ErrUnsupported for AggSumI64, got %v", err)
	}
	pOver := *p
	pOver.Aggs = []AggSpec{
		{Op: AggSumF64, ValueNode: 0},
		{Op: AggMinF64, ValueNode: 0},
		{Op: AggMaxF64, ValueNode: 0},
		{Op: AggSumF64, ValueNode: 6},
		{Op: AggMinF64, ValueNode: 6},
		{Op: AggMaxF64, ValueNode: 6},
	}
	vpOver, err := VerifyIR(&pOver)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := vpOver.EmitAMD64F64MultiAggAVX2(); !errors.Is(err, ErrUnsupported) || err.Error() == ErrUnsupported.Error() {
		t.Fatalf("expected descriptive ErrUnsupported for over-budget 6 value aggs, got %v", err)
	}
}

func TestAMD64SOTAF64GrpTPCHQ1(t *testing.T) {
	// TPC-H Q1: 2-col composite GROUP BY (l_returnflag, l_linestatus),
	// filter l_shipdate <= param0, 8 mixed I64/F64 aggregates.
	var b Builder
	b.Reset(7)
	shipdate := b.Col(2)                                // 0
	cutoff := b.ParamI64(0)                             // 1
	filt := b.Binary(OpLe, shipdate, cutoff)            // 2
	qtyI := b.Col(3)                                    // 3
	qtyF := b.Unary(OpI64ToF64, qtyI)                   // 4
	price := b.F64Col(4)                                // 5
	disc := b.F64Col(5)                                 // 6
	tax := b.F64Col(6)                                  // 7
	one := b.ConstF64(1.0)                              // 8
	oneSubDisc := b.Binary(OpF64Sub, one, disc)         // 9
	discPrice := b.Binary(OpF64Mul, price, oneSubDisc)  // 10
	onePlusTax := b.Binary(OpF64Add, one, tax)          // 11
	charge := b.Binary(OpF64Mul, discPrice, onePlusTax) // 12

	b.AddAgg(AggSumF64, qtyF)      // 0: sum_qty
	b.AddAgg(AggSumF64, price)     // 1: sum_base_price
	b.AddAgg(AggSumF64, discPrice) // 2: sum_disc_price
	b.AddAgg(AggSumF64, charge)    // 3: sum_charge
	b.AddAgg(AggMinI64, qtyI)      // 4: min_qty (I64)
	b.AddAgg(AggMaxI64, qtyI)      // 5: max_qty (I64)
	b.AddAgg(AggSumI64, qtyI)      // 6: sum_qty_i64 (I64)
	b.AddAgg(AggCount, -1)         // 7: count_order

	p, err := b.Program(SinkHashGroupMultiAgg, filt, -1)
	if err != nil {
		t.Fatalf("Builder.Program: %v", err)
	}
	p.GroupCol = 0
	p.GroupCol2 = 1
	p.HasGroupCol2 = true

	vp, err := VerifyIR(&p)
	if err != nil {
		t.Fatalf("VerifyIR TPC-H Q1: %v", err)
	}
	code, err := vp.EmitAMD64HashMultiAgg()
	if err != nil {
		t.Fatalf("EmitAMD64HashMultiAgg TPC-H Q1: %v", err)
	}
	if err := VerifyAMD64HashCode(code); err != nil {
		t.Fatalf("VerifyAMD64HashCode TPC-H Q1: %v", err)
	}

	const nRows = 128
	const hCap = 16
	rng := rand.New(rand.NewPCG(1, 9001))
	rf := make([]int64, nRows)
	ls := make([]int64, nRows)
	sd := make([]int64, nRows)
	qty := make([]int64, nRows)
	priceCol := make([]float64, nRows)
	discCol := make([]float64, nRows)
	taxCol := make([]float64, nRows)
	nullRF := make([]uint64, (nRows+63)>>6)
	nullLS := make([]uint64, (nRows+63)>>6)
	nullSD := make([]uint64, (nRows+63)>>6)
	nullQty := make([]uint64, (nRows+63)>>6)
	nullPrice := make([]uint64, (nRows+63)>>6)

	rfVals := []int64{'A', 'N', 'R'}
	lsVals := []int64{'F', 'O'}
	for r := range nRows {
		rf[r] = rfVals[rng.IntN(len(rfVals))]
		ls[r] = lsVals[rng.IntN(len(lsVals))]
		sd[r] = int64(19980800 + rng.IntN(150))
		qty[r] = int64(1 + rng.IntN(50))
		priceCol[r] = float64(100+rng.IntN(50000)) / 10.0
		discCol[r] = float64(rng.IntN(11)) / 100.0
		taxCol[r] = float64(rng.IntN(9)) / 100.0
		if r%17 == 0 {
			nullRF[r>>6] |= 1 << uint(r&63)
		}
		if r%23 == 0 {
			nullLS[r>>6] |= 1 << uint(r&63)
		}
		if r%19 == 0 {
			nullSD[r>>6] |= 1 << uint(r&63)
		}
		if r%11 == 0 {
			nullQty[r>>6] |= 1 << uint(r&63)
		}
		if r%13 == 0 {
			nullPrice[r>>6] |= 1 << uint(r&63)
		}
	}
	priceCol[3] = math.Copysign(0, -1)
	priceCol[7] = math.NaN()
	priceCol[9] = math.Inf(1)

	inWant := EvalInput{
		RowCount:    nRows,
		Cols:        [MaxCols][]int64{0: rf, 1: ls, 2: sd, 3: qty},
		F64Cols:     [MaxCols][]float64{4: priceCol, 5: discCol, 6: taxCol},
		ColNulls:    [MaxCols][]uint64{0: nullRF, 1: nullLS, 2: nullSD, 3: nullQty, 4: nullPrice},
		ParamsI64:   [MaxParams]int64{0: 19980902},
		HashKeys:    make([]int64, hCap),
		HashKeys2:   make([]int64, hCap),
		HashCounts:  make([]uint64, hCap),
		HashTouched: make([]uint32, hCap),
	}
	for ai := range p.Aggs {
		inWant.HashAggVals[ai] = make([]int64, hCap)
		inWant.HashAggCounts[ai] = make([]uint64, hCap)
	}
	inGot := s4CloneEvalInput(&inWant, len(p.Aggs))
	var want, got EvalResult
	if err := EvalInterpreted(&p, &inWant, &want); err != nil {
		t.Fatalf("interp: %v", err)
	}
	m := newEmuMem(&p, &inGot, &got)
	if err := runAMD64Emu(code, m); err != nil {
		t.Fatalf("emu: %v", err)
	}
	m.syncResult(&got)
	s4HashGroupsEqual(t, "TPC-H Q1", &p, &inGot, got, &inWant, want)

	// Overflow check: 2-slot table with >2 distinct keys must set HashOverflow = true.
	inOFWant := s4CloneEvalInput(&inWant, len(p.Aggs))
	inOFWant.HashKeys = make([]int64, 2)
	inOFWant.HashKeys2 = make([]int64, 2)
	inOFWant.HashCounts = make([]uint64, 2)
	inOFWant.HashTouched = make([]uint32, 1) // smaller than HashCap to test HashTouchedCap guard
	for ai := range p.Aggs {
		inOFWant.HashAggVals[ai] = make([]int64, 2)
		inOFWant.HashAggCounts[ai] = make([]uint64, 2)
	}
	inOFGot := s4CloneEvalInput(&inOFWant, len(p.Aggs))
	var wantOF, gotOF EvalResult
	_ = EvalInterpreted(&p, &inOFWant, &wantOF)
	mOF := newEmuMem(&p, &inOFGot, &gotOF)
	if err := runAMD64Emu(code, mOF); err != nil {
		t.Fatalf("overflow emu: %v", err)
	}
	mOF.syncResult(&gotOF)
	if !gotOF.HashOverflow || !wantOF.HashOverflow {
		t.Fatalf("expected HashOverflow=true, got=%v want=%v", gotOF.HashOverflow, wantOF.HashOverflow)
	}
	s4HashGroupsEqual(t, "TPC-H Q1 overflow", &p, &inOFGot, gotOF, &inOFWant, wantOF)
}

func TestAMD64SOTAF64GrpDenseGroupMultiAggAnd64PlusNodes(t *testing.T) {
	// 1) Dense SinkGroupMultiAgg with all 7 AggOps + OOB/negative/NULL keys + stale HashAggVals.
	p := &Program{
		NumCols:    3,
		GroupCol:   0,
		MaxGroups:  5,
		Sink:       SinkGroupMultiAgg,
		FilterNode: 3,
		ValueNode:  -1,
		Nodes:      []Node{ColRef(1), F64ColRef(2), ConstI64(0), Binary(OpGe, 0, 2)},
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
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatalf("VerifyIR dense: %v", err)
	}
	code, err := vp.EmitAMD64GroupMultiAgg()
	if err != nil {
		t.Fatalf("EmitAMD64GroupMultiAgg: %v", err)
	}
	if err := VerifyAMD64Code(code); err != nil {
		t.Fatalf("VerifyAMD64Code dense: %v", err)
	}
	if err := VerifyAMD64HashCode(code); err != nil {
		t.Fatalf("VerifyAMD64HashCode dense: %v", err)
	}

	keys := []int64{0, -1, 5, 4, 2, math.MinInt64, math.MaxInt64, 1, 2, 0, 3, 4}
	vi := []int64{math.MaxInt64, 10, 20, -5, math.MinInt64, 1, 2, 0, 7, -3, 100, 5}
	vf := []float64{math.Copysign(0, -1), 1.0, 2.0, math.NaN(), 3.5, 4.0, 5.0, math.Inf(-1), math.Inf(1), 0.0, -0.5, 2.5}
	nullG := []uint64{1 << 10}
	nullI := []uint64{1 << 9}
	nullF := []uint64{1 << 8}

	inWant := EvalInput{
		RowCount: len(keys),
		Cols:     [MaxCols][]int64{0: keys, 1: vi},
		F64Cols:  [MaxCols][]float64{2: vf},
		ColNulls: [MaxCols][]uint64{0: nullG, 1: nullI, 2: nullF},
	}
	for ai := range p.Aggs {
		inWant.HashAggVals[ai] = make([]int64, p.MaxGroups)
		inWant.HashAggCounts[ai] = make([]uint64, p.MaxGroups)
		if p.Aggs[ai].Op == AggSumF64 || p.Aggs[ai].Op == AggMinF64 || p.Aggs[ai].Op == AggMaxF64 ||
			p.Aggs[ai].Op == AggMinI64 || p.Aggs[ai].Op == AggMaxI64 {
			for g := range p.MaxGroups {
				inWant.HashAggVals[ai][g] = int64(math.Float64bits(999.5))
			}
		}
	}
	inGot := s4CloneEvalInput(&inWant, len(p.Aggs))
	var want, got EvalResult
	if err := EvalInterpreted(p, &inWant, &want); err != nil {
		t.Fatalf("dense interp: %v", err)
	}
	m := newEmuMem(p, &inGot, &got)
	if err := runAMD64Emu(code, m); err != nil {
		t.Fatalf("dense emu: %v", err)
	}
	m.syncResult(&got)
	if got.Count != want.Count {
		t.Fatalf("dense count got=%d want=%d", got.Count, want.Count)
	}
	for ai, agg := range p.Aggs {
		for g := range p.MaxGroups {
			gc, wc := inGot.HashAggCounts[ai][g], inWant.HashAggCounts[ai][g]
			if gc != wc {
				t.Fatalf("dense agg[%d] g=%d cnt got=%d want=%d", ai, g, gc, wc)
			}
			if agg.Op == AggCount || gc == 0 {
				continue
			}
			gv, wv := inGot.HashAggVals[ai][g], inWant.HashAggVals[ai][g]
			switch agg.Op {
			case AggSumI64, AggMinI64, AggMaxI64:
				if gv != wv {
					t.Fatalf("dense agg[%d] g=%d i64 got=%d want=%d", ai, g, gv, wv)
				}
			case AggSumF64, AggMinF64, AggMaxF64:
				if !s4F64Eq(math.Float64frombits(uint64(gv)), math.Float64frombits(uint64(wv)), false) {
					t.Fatalf("dense agg[%d] g=%d f64 got=%#x want=%#x", ai, g, uint64(gv), uint64(wv))
				}
			}
		}
	}

	// 2) >64-node SinkHashGroupMultiAgg (exercises R11 null mask save/restore via offOutMin).
	var b Builder
	b.Reset(2)
	cur := b.Col(1)
	one := b.ConstI64(1)
	for range 66 {
		cur = b.Binary(OpAdd, cur, one)
	}
	b.AddAgg(AggCount, cur)
	b.AddAgg(AggSumI64, cur)
	p65, err := b.Program(SinkHashGroupMultiAgg, -1, -1)
	if err != nil {
		t.Fatal(err)
	}
	p65.GroupCol = 0
	if len(p65.Nodes) <= 64 {
		t.Fatalf("expected >64 nodes, got %d", len(p65.Nodes))
	}
	vp65, err := VerifyIR(&p65)
	if err != nil {
		t.Fatal(err)
	}
	code65, err := vp65.EmitAMD64HashMultiAgg()
	if err != nil {
		t.Fatalf("EmitAMD64HashMultiAgg >64 nodes: %v", err)
	}
	if err := VerifyAMD64HashCode(code65); err != nil {
		t.Fatalf("VerifyAMD64HashCode >64 nodes: %v", err)
	}
	g65 := []int64{0, 1, 0, 2, 1, 3, 2, 0}
	v65 := []int64{10, 20, 30, 40, 50, 60, 70, 80}
	n65 := []uint64{0b0010_0100} // rows 2 and 5 NULL -> node >64 null bit must survive probe
	in65W := EvalInput{
		RowCount:    len(g65),
		Cols:        [MaxCols][]int64{0: g65, 1: v65},
		ColNulls:    [MaxCols][]uint64{1: n65},
		HashKeys:    make([]int64, 16),
		HashCounts:  make([]uint64, 16),
		HashTouched: make([]uint32, 16),
	}
	for ai := range p65.Aggs {
		in65W.HashAggVals[ai] = make([]int64, 16)
		in65W.HashAggCounts[ai] = make([]uint64, 16)
	}
	in65G := s4CloneEvalInput(&in65W, len(p65.Aggs))
	var w65, got65 EvalResult
	_ = EvalInterpreted(&p65, &in65W, &w65)
	m65 := newEmuMem(&p65, &in65G, &got65)
	if err := runAMD64Emu(code65, m65); err != nil {
		t.Fatalf("emu >64 nodes: %v", err)
	}
	m65.syncResult(&got65)
	s4HashGroupsEqual(t, ">64 nodes", &p65, &in65G, got65, &in65W, w65)
}

func TestAMD64SOTAF64GrpFuzz(t *testing.T) {
	rng := rand.New(rand.NewPCG(20261229, 4444))
	fEdges := []float64{-100.5, -1.0, math.Copysign(0, -1), 0.0, 0.5, 1.0, 2.5, 10.0, 100.5, math.Inf(-1), math.Inf(1), math.NaN()}
	iEdges := []int64{math.MinInt64, -100, -1, 0, 1, 2, 3, 4, 10, math.MaxInt64}

	iters := scaleRaceIters(800)
	for iter := range iters {
		rows := []int{0, 1, 2, 3, 4, 5, 7, 8, 13, 16, 19}[iter%11]
		var iCols [MaxCols][]int64
		var fCols [MaxCols][]float64
		var nulls [MaxCols][]uint64
		for c := range 4 {
			iCols[c] = make([]int64, rows)
			fCols[c] = make([]float64, rows)
			nulls[c] = make([]uint64, (rows+63)>>6)
			for r := range rows {
				if rng.IntN(4) == 0 {
					iCols[c][r] = iEdges[rng.IntN(len(iEdges))]
				} else {
					iCols[c][r] = int64(rng.IntN(7) - 1)
				}
				if rng.IntN(4) == 0 {
					fCols[c][r] = fEdges[rng.IntN(len(fEdges))]
				} else {
					fCols[c][r] = float64(rng.IntN(40)-20) / 4.0
				}
				if rng.IntN(7) == 0 {
					nulls[c][r>>6] |= 1 << uint(r&63)
				}
			}
		}

		// 1) Random F64 AVX2 program across all 6 sinks.
		{
			var b Builder
			b.Reset(2)
			fNodes := []int32{b.F64Col(0), b.F64Col(1), b.ConstF64(float64(rng.IntN(10) - 5))}
			bNodes := []int32{b.Binary(OpF64Gt, fNodes[0], fNodes[2])}
			extra := 2 + rng.IntN(10)
			for range extra {
				a := fNodes[rng.IntN(len(fNodes))]
				c := fNodes[rng.IntN(len(fNodes))]
				d := fNodes[rng.IntN(len(fNodes))]
				switch rng.IntN(12) {
				case 0:
					fNodes = append(fNodes, b.Binary(OpF64Add, a, c))
				case 1:
					fNodes = append(fNodes, b.Binary(OpF64Sub, a, c))
				case 2:
					fNodes = append(fNodes, b.Binary(OpF64Mul, a, c))
				case 3:
					fNodes = append(fNodes, b.Binary(OpF64Div, a, c))
				case 4:
					fNodes = append(fNodes, b.Unary(OpF64Neg, a))
				case 5:
					fNodes = append(fNodes, b.Unary(OpF64Abs, a))
				case 6:
					fNodes = append(fNodes, b.Binary(OpF64Min2, a, c))
				case 7:
					fNodes = append(fNodes, b.Binary(OpF64Max2, a, c))
				case 8:
					fNodes = append(fNodes, b.Binary(OpF64Coalesce, a, c))
				case 9:
					fNodes = append(fNodes, b.Ternary(OpF64Select, bNodes[rng.IntN(len(bNodes))], a, c))
				case 10:
					bNodes = append(bNodes, b.Ternary(OpF64Between, a, c, d))
				case 11:
					bNodes = append(bNodes, b.Binary(OpF64Lt, a, c))
				}
			}
			sink := []SinkKind{SinkCount, SinkSumF64, SinkMinMaxSumCountF64, SinkFilterIndices, SinkFilterBitmask, SinkProjectF64}[iter%6]
			valRoot := fNodes[len(fNodes)-1]
			filtRoot := int32(-1)
			if sink != SinkProjectF64 && (sink == SinkFilterIndices || sink == SinkFilterBitmask || rng.IntN(2) == 0) {
				filtRoot = bNodes[rng.IntN(len(bNodes))]
			}
			if sink == SinkCount || sink == SinkFilterIndices || sink == SinkFilterBitmask {
				valRoot = -1
			}
			p, err := b.Program(sink, filtRoot, valRoot)
			if err != nil {
				t.Fatalf("fuzz %d F64 Program: %v", iter, err)
			}
			vp, err := VerifyIR(&p)
			if err != nil {
				t.Fatalf("fuzz %d F64 VerifyIR: %v", iter, err)
			}
			if vp.EligibleForAMD64F64AVX2() {
				code, err := vp.EmitAMD64F64AVX2()
				if err != nil {
					t.Fatalf("fuzz %d EmitAMD64F64AVX2: %v", iter, err)
				}
				inW := EvalInput{
					RowCount:   rows,
					F64Cols:    fCols,
					OutIndices: make([]uint32, rows),
					OutBitmask: make([]uint64, (rows+63)>>6),
					OutF64:     make([]float64, rows),
					OutNulls:   make([]uint64, (rows+63)>>6),
				}
				inG := s4CloneEvalInput(&inW, 0)
				var want, got EvalResult
				if err := EvalInterpreted(&p, &inW, &want); err != nil {
					t.Fatalf("fuzz %d F64 AVX2 interp: %v", iter, err)
				}
				m := newEmuMem(&p, &inG, &got)
				if err := runAMD64Emu(code, m); err != nil {
					t.Fatalf("fuzz %d F64 AVX2 emu: %v", iter, err)
				}
				m.syncResult(&got)
				if got.Count != want.Count || got.HasMin != want.HasMin ||
					!s4F64Eq(got.SumF64, want.SumF64, true) ||
					!s4F64Eq(got.MinF64, want.MinF64, false) ||
					!s4F64Eq(got.MaxF64, want.MaxF64, false) {
					t.Fatalf("fuzz %d sink=%d F64 AVX2 mismatch got=%+v want=%+v", iter, sink, got, want)
				}
				if sink == SinkFilterIndices && !slices.Equal(inG.OutIndices[:got.Count], inW.OutIndices[:want.Count]) {
					t.Fatalf("fuzz %d FilterIndices mismatch", iter)
				}
				if sink == SinkFilterBitmask && !slices.Equal(inG.OutBitmask, inW.OutBitmask) {
					t.Fatalf("fuzz %d FilterBitmask mismatch", iter)
				}
				if sink == SinkProjectF64 {
					for r := range rows {
						if !s4F64Eq(inG.OutF64[r], inW.OutF64[r], false) {
							t.Fatalf("fuzz %d ProjectF64 r=%d got=%v want=%v", iter, r, inG.OutF64[r], inW.OutF64[r])
						}
					}
				}
			}
		}

		// 2) Random HashGroupMultiAgg (1-col or 2-col) with mixed I64/F64 aggs and NULLs.
		{
			twoCol := rng.IntN(2) == 0
			p := &Program{
				NumCols:      4,
				GroupCol:     0,
				GroupCol2:    1,
				HasGroupCol2: twoCol,
				Sink:         SinkHashGroupMultiAgg,
				FilterNode:   -1,
				ValueNode:    -1,
				Nodes:        []Node{ColRef(2), F64ColRef(3), ConstI64(0), Binary(OpGe, 0, 2)},
			}
			if rng.IntN(2) == 0 {
				p.FilterNode = 3
			}
			nAgg := 1 + rng.IntN(8)
			p.Aggs = make([]AggSpec, nAgg)
			for ai := range nAgg {
				switch rng.IntN(7) {
				case 0:
					vn := int32(-1)
					if rng.IntN(2) == 0 {
						vn = int32(rng.IntN(2))
					}
					p.Aggs[ai] = AggSpec{Op: AggCount, ValueNode: vn}
				case 1:
					p.Aggs[ai] = AggSpec{Op: AggSumI64, ValueNode: 0}
				case 2:
					p.Aggs[ai] = AggSpec{Op: AggMinI64, ValueNode: 0}
				case 3:
					p.Aggs[ai] = AggSpec{Op: AggMaxI64, ValueNode: 0}
				case 4:
					p.Aggs[ai] = AggSpec{Op: AggSumF64, ValueNode: 1}
				case 5:
					p.Aggs[ai] = AggSpec{Op: AggMinF64, ValueNode: 1}
				case 6:
					p.Aggs[ai] = AggSpec{Op: AggMaxF64, ValueNode: 1}
				}
			}
			vp, err := VerifyIR(p)
			if err != nil {
				t.Fatalf("fuzz %d HashMultiAgg VerifyIR: %v", iter, err)
			}
			code, err := vp.EmitAMD64HashMultiAgg()
			if err != nil {
				t.Fatalf("fuzz %d EmitAMD64HashMultiAgg: %v", iter, err)
			}
			hCap := 64
			if rng.IntN(6) == 0 {
				hCap = 4 // force collisions/overflow
			}
			inW := EvalInput{
				RowCount:    rows,
				Cols:        iCols,
				F64Cols:     fCols,
				ColNulls:    nulls,
				HashKeys:    make([]int64, hCap),
				HashKeys2:   make([]int64, hCap),
				HashCounts:  make([]uint64, hCap),
				HashTouched: make([]uint32, hCap),
			}
			for ai := range p.Aggs {
				inW.HashAggVals[ai] = make([]int64, hCap)
				inW.HashAggCounts[ai] = make([]uint64, hCap)
			}
			inG := s4CloneEvalInput(&inW, len(p.Aggs))
			var want, got EvalResult
			if err := EvalInterpreted(p, &inW, &want); err != nil {
				t.Fatalf("fuzz %d HashMultiAgg interp: %v", iter, err)
			}
			m := newEmuMem(p, &inG, &got)
			if err := runAMD64Emu(code, m); err != nil {
				t.Fatalf("fuzz %d HashMultiAgg emu: %v", iter, err)
			}
			m.syncResult(&got)
			s4HashGroupsEqual(t, "fuzz-hash", p, &inG, got, &inW, want)
		}
	}
}
