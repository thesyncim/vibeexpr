package exprjit

import (
	"errors"
	"math"
	"reflect"
	"testing"
)

func setNullBit(bits []uint64, row int) {
	bits[row>>6] |= uint64(1) << (uint(row) & 63)
}

func makeTestNulls(n int, seed uint64, pct float64) []uint64 {
	if n == 0 || pct <= 0 {
		return nil
	}
	words := make([]uint64, (n+63)>>6)
	if pct >= 100 {
		for r := range n {
			setNullBit(words, r)
		}
		return words
	}
	x := seed | 1
	thresh := uint64(pct / 100.0 * float64(^uint64(0)))
	for r := range n {
		x ^= x << 13
		x ^= x >> 7
		x ^= x << 17
		if x < thresh {
			setNullBit(words, r)
		}
	}
	return words
}

func assertEvalEqual(t *testing.T, label string, p *Program, in *EvalInput, got, want *EvalResult) {
	t.Helper()
	if got.Count != want.Count || got.Sum != want.Sum ||
		got.HasMin != want.HasMin || got.Min != want.Min || got.Max != want.Max ||
		got.HashGroups != want.HashGroups || got.HashTouchedLen != want.HashTouchedLen ||
		got.HashOverflow != want.HashOverflow {
		t.Fatalf("%s mismatch:\n  got:  %+v\n  want: %+v", label, *got, *want)
	}
	if p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64 {
		if math.Float64bits(got.SumF64) != math.Float64bits(want.SumF64) {
			t.Fatalf("%s SumF64 mismatch: got %g (%#x) want %g (%#x)", label,
				got.SumF64, math.Float64bits(got.SumF64), want.SumF64, math.Float64bits(want.SumF64))
		}
	}
	if p.Sink == SinkMultiAgg {
		for ai := range p.Aggs {
			if got.AggResults[ai] != want.AggResults[ai] {
				t.Fatalf("%s agg[%d] mismatch:\n  got:  %+v\n  want: %+v", label, ai, got.AggResults[ai], want.AggResults[ai])
			}
		}
	}
}

func TestARM64Wide32ColsNEON(t *testing.T) {
	const nRows = 131
	var cols [MaxCols][]int64
	var fcols [MaxCols][]float64
	for c := range MaxCols {
		cols[c] = make([]int64, nRows)
		fcols[c] = make([]float64, nRows)
		for r := range nRows {
			cols[c][r] = int64((r*7+c*13)%97) - 40
			fcols[c][r] = float64(cols[c][r]) * 0.5
		}
	}
	in := EvalInput{RowCount: nRows, Cols: cols, F64Cols: fcols}
	cache := NewCodeCache(0)
	defer cache.Close()

	// 1. NEON touching cols 0, 7, 8, 15, 23, 31 (6 active cols) + 10 active cols (>8 GPR hoisting).
	t.Run("IntNEON_Cols_0_7_8_15_23_31", func(t *testing.T) {
		p := &Program{
			NumCols: 32,
			Nodes: []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 7},
				{Op: OpColRef, Col: 8},
				{Op: OpColRef, Col: 15},
				{Op: OpColRef, Col: 23},
				{Op: OpColRef, Col: 31},
				{Op: OpAdd, A: 0, B: 1},
				{Op: OpAdd, A: 2, B: 3},
				{Op: OpAdd, A: 4, B: 5},
				{Op: OpAdd, A: 6, B: 7},
				{Op: OpAdd, A: 9, B: 8},
				{Op: OpConstI64, Imm: 0},
				{Op: OpGt, A: 10, B: 11},
			},
			FilterNode: 12,
			ValueNode:  10,
			Sink:       SinkMinMaxSumCount,
		}
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatal(err)
		}
		w, _, err := vp.EmitARM64NEON()
		if err != nil {
			t.Fatalf("EmitARM64NEON 32-col: %v", err)
		}
		var want, gotEmu, gotNat EvalResult
		if err := EvalInterpreted(p, &in, &want); err != nil {
			t.Fatal(err)
		}
		mem := newARM64EmuMem(p, &in, &gotEmu)
		if err := runARM64EmuMem(w, mem); err != nil {
			t.Fatalf("emu: %v", err)
		}
		mem.syncResult(&gotEmu)
		assertEvalEqual(t, "neon-32col-emu", p, &in, &gotEmu, &want)

		cp, err := cache.Compile(p)
		if err != nil {
			t.Fatal(err)
		}
		defer cp.Release()
		if err := cp.Eval(&in, &gotNat); err != nil {
			t.Fatal(err)
		}
		assertEvalEqual(t, "neon-32col-native", p, &in, &gotNat, &want)
	})

	t.Run("IntNEON_10ActiveCols_Reload", func(t *testing.T) {
		active := []int{0, 2, 5, 7, 8, 12, 15, 19, 23, 31}
		nodes := make([]Node, 0, 24)
		for _, c := range active {
			nodes = append(nodes, Node{Op: OpColRef, Col: uint8(c)})
		}
		acc := int32(0)
		for i := 1; i < len(active); i++ {
			nodes = append(nodes, Node{Op: OpAdd, A: acc, B: int32(i)})
			acc = int32(len(nodes) - 1)
		}
		zero := int32(len(nodes))
		nodes = append(nodes, Node{Op: OpConstI64, Imm: -10})
		filt := int32(len(nodes))
		nodes = append(nodes, Node{Op: OpGt, A: acc, B: zero})
		p := &Program{NumCols: 32, Nodes: nodes, FilterNode: int(filt), ValueNode: int(acc), Sink: SinkSumI64}
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatal(err)
		}
		w, _, err := vp.EmitARM64NEON()
		if err != nil {
			t.Fatalf("EmitARM64NEON 10-active-cols: %v", err)
		}
		var want, gotEmu EvalResult
		if err := EvalInterpreted(p, &in, &want); err != nil {
			t.Fatal(err)
		}
		mem := newARM64EmuMem(p, &in, &gotEmu)
		if err := runARM64EmuMem(w, mem); err != nil {
			t.Fatalf("emu: %v", err)
		}
		mem.syncResult(&gotEmu)
		assertEvalEqual(t, "neon-10active-emu", p, &in, &gotEmu, &want)

		cp, err := cache.Compile(p)
		if err != nil {
			t.Fatal(err)
		}
		defer cp.Release()
		var gotNat EvalResult
		if err := cp.Eval(&in, &gotNat); err != nil {
			t.Fatal(err)
		}
		assertEvalEqual(t, "neon-10active-native", p, &in, &gotNat, &want)
	})

	t.Run("F64NEON_10ActiveCols_Reload", func(t *testing.T) {
		active := []int{0, 3, 7, 8, 11, 15, 18, 23, 27, 31}
		nodes := make([]Node, 0, 22)
		for _, c := range active {
			nodes = append(nodes, Node{Op: OpF64ColRef, Col: uint8(c)})
		}
		acc := int32(0)
		for i := 1; i < len(active); i++ {
			nodes = append(nodes, Node{Op: OpF64Add, A: acc, B: int32(i)})
			acc = int32(len(nodes) - 1)
		}
		zero := int32(len(nodes))
		nodes = append(nodes, Node{Op: OpF64Const, Imm: int64(math.Float64bits(0.0))})
		filt := int32(len(nodes))
		nodes = append(nodes, Node{Op: OpF64Gt, A: acc, B: zero})
		p := &Program{NumCols: 32, Nodes: nodes, FilterNode: int(filt), ValueNode: int(acc), Sink: SinkSumF64}
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatal(err)
		}
		w, _, err := vp.EmitARM64F64NEON()
		if err != nil {
			t.Fatalf("EmitARM64F64NEON 10-active-cols: %v", err)
		}
		var want, gotEmu, gotNat EvalResult
		if err := EvalInterpreted(p, &in, &want); err != nil {
			t.Fatal(err)
		}
		mem := newARM64EmuMem(p, &in, &gotEmu)
		if err := runARM64EmuMem(w, mem); err != nil {
			t.Fatalf("emu: %v", err)
		}
		mem.syncResult(&gotEmu)
		assertEvalEqual(t, "f64neon-10active-emu", p, &in, &gotEmu, &want)

		cp, err := cache.Compile(p)
		if err != nil {
			t.Fatal(err)
		}
		defer cp.Release()
		if err := cp.Eval(&in, &gotNat); err != nil {
			t.Fatal(err)
		}
		assertEvalEqual(t, "f64neon-10active-native", p, &in, &gotNat, &want)
	})

	t.Run("MultiAggNEON_10ActiveCols_Reload", func(t *testing.T) {
		active := []int{0, 1, 7, 8, 15, 20, 23, 25, 28, 31}
		nodes := make([]Node, 0, 12)
		for _, c := range active {
			nodes = append(nodes, Node{Op: OpColRef, Col: uint8(c)})
		}
		nodes = append(nodes, Node{Op: OpConstI64, Imm: 0})
		nodes = append(nodes, Node{Op: OpGt, A: 0, B: 10})
		p := &Program{
			NumCols:    32,
			Nodes:      nodes,
			FilterNode: 11,
			ValueNode:  -1,
			Sink:       SinkMultiAgg,
			Aggs: []AggSpec{
				{Op: AggCount, ValueNode: -1},
				{Op: AggSumI64, ValueNode: 3},
				{Op: AggSumI64, ValueNode: 9},
				{Op: AggMinI64, ValueNode: 4},
				{Op: AggMaxI64, ValueNode: 9},
			},
		}
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatal(err)
		}
		w, _, err := vp.emitARM64MultiAggNEON()
		if err != nil {
			t.Fatalf("emitARM64MultiAggNEON 10-active-cols: %v", err)
		}
		var want, gotEmu EvalResult
		if err := EvalInterpreted(p, &in, &want); err != nil {
			t.Fatal(err)
		}
		mem := newARM64EmuMem(p, &in, &gotEmu)
		if err := runARM64EmuMem(w, mem); err != nil {
			t.Fatalf("emu: %v", err)
		}
		mem.syncResult(&gotEmu)
		assertEvalEqual(t, "multiagg-10active-emu", p, &in, &gotEmu, &want)

		cp, err := cache.Compile(p)
		if err != nil {
			t.Fatal(err)
		}
		defer cp.Release()
		var gotNat EvalResult
		if err := cp.Eval(&in, &gotNat); err != nil {
			t.Fatal(err)
		}
		assertEvalEqual(t, "multiagg-10active-native", p, &in, &gotNat, &want)
	})
}

func TestARM64NEONConstShiftsAndMulFold(t *testing.T) {
	col0 := []int64{math.MinInt64, -1000, -17, -3, -1, 0, 1, 3, 17, 100, 1000, 1 << 40, math.MaxInt64, -77, 55}
	var cols [MaxCols][]int64
	cols[0] = col0
	in := EvalInput{RowCount: len(col0), Cols: cols}

	hasOpcode := func(words []uint32, mask, want uint32) bool {
		for _, w := range words {
			if (w & mask) == want {
				return true
			}
		}
		return false
	}

	// Direct SHL / SSHR shifts including 0, 1, 7, 31, 63, 64, 65.
	for _, sh := range []int64{0, 1, 7, 31, 63, 64, 65} {
		for _, op := range []Op{OpShl, OpShr} {
			p := &Program{
				NumCols: 1,
				Nodes: []Node{
					{Op: OpColRef, Col: 0},
					{Op: OpConstI64, Imm: sh},
					{Op: op, A: 0, B: 1},
				},
				FilterNode: -1,
				ValueNode:  2,
				Sink:       SinkSumI64,
			}
			vp, err := VerifyIR(p)
			if err != nil {
				t.Fatal(err)
			}
			w, _, err := vp.EmitARM64NEON()
			if err != nil {
				t.Fatalf("op=%v sh=%d EmitARM64NEON: %v", op, sh, err)
			}
			if (sh & 63) != 0 {
				if op == OpShl && !hasOpcode(w, 0xFFC0FC00, 0x4F405400) {
					t.Fatalf("expected SHL.2D opcode for sh=%d", sh)
				}
				if op == OpShr && !hasOpcode(w, 0xFFC0FC00, 0x4F400400) {
					t.Fatalf("expected SSHR.2D opcode for sh=%d", sh)
				}
			}
			var want, got EvalResult
			if err := EvalInterpreted(p, &in, &want); err != nil {
				t.Fatal(err)
			}
			mem := newARM64EmuMem(p, &in, &got)
			if err := runARM64EmuMem(w, mem); err != nil {
				t.Fatalf("op=%v sh=%d emu: %v", op, sh, err)
			}
			mem.syncResult(&got)
			assertEvalEqual(t, "neon-shift", p, &in, &got, &want)

			// Also test MultiAgg NEON shift support.
			pm := &Program{
				NumCols:    1,
				Nodes:      p.Nodes,
				FilterNode: -1,
				ValueNode:  -1,
				Sink:       SinkMultiAgg,
				Aggs: []AggSpec{
					{Op: AggSumI64, ValueNode: 2},
					{Op: AggMinI64, ValueNode: 2},
					{Op: AggMaxI64, ValueNode: 2},
				},
			}
			vpm, err := VerifyIR(pm)
			if err != nil {
				t.Fatal(err)
			}
			wm, _, err := vpm.emitARM64MultiAggNEON()
			if err != nil {
				t.Fatalf("multiagg op=%v sh=%d: %v", op, sh, err)
			}
			var wantM, gotM EvalResult
			if err := EvalInterpreted(pm, &in, &wantM); err != nil {
				t.Fatal(err)
			}
			mm := newARM64EmuMem(pm, &in, &gotM)
			if err := runARM64EmuMem(wm, mm); err != nil {
				t.Fatalf("multiagg emu: %v", err)
			}
			mm.syncResult(&gotM)
			assertEvalEqual(t, "multiagg-shift", pm, &in, &gotM, &wantM)
		}
	}

	// Folded multiply constants (*3, *5, *10, *100, *1000, *-3) run 100% in NEON!
	cache := NewCodeCache(0)
	defer cache.Close()
	for _, k := range []int64{3, 5, 10, 100, 1000, -3} {
		p := &Program{
			NumCols: 1,
			Nodes: []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpConstI64, Imm: k},
				{Op: OpMul, A: 0, B: 1},
			},
			FilterNode: -1,
			ValueNode:  2,
			Sink:       SinkSumI64,
		}
		opt, err := Optimize(p)
		if err != nil {
			t.Fatalf("k=%d Optimize: %v", k, err)
		}
		vp, err := VerifyIR(opt)
		if err != nil {
			t.Fatalf("k=%d VerifyIR: %v", k, err)
		}
		w, _, err := vp.EmitARM64NEON()
		if err != nil {
			t.Fatalf("k=%d folded mul failed NEON: %v", k, err)
		}
		var want, gotEmu, gotNat EvalResult
		if err := EvalInterpreted(p, &in, &want); err != nil {
			t.Fatal(err)
		}
		mem := newARM64EmuMem(opt, &in, &gotEmu)
		if err := runARM64EmuMem(w, mem); err != nil {
			t.Fatalf("k=%d emu: %v", k, err)
		}
		mem.syncResult(&gotEmu)
		assertEvalEqual(t, "mul-fold-emu", opt, &in, &gotEmu, &want)

		cp, err := cache.Compile(opt)
		if err != nil {
			t.Fatal(err)
		}
		if err := cp.Eval(&in, &gotNat); err != nil {
			cp.Release()
			t.Fatal(err)
		}
		cp.Release()
		assertEvalEqual(t, "mul-fold-native", opt, &in, &gotNat, &want)
	}
}

func TestARM64NEONNullableAllSinksAnd3VL(t *testing.T) {
	lengths := []int{0, 1, 2, 3, 4, 5, 63, 64, 65, 127, 128, 129, 257}
	densities := []float64{0, 0.1, 10, 50, 100}

	buildInput := func(n int, pct float64, seed uint64) EvalInput {
		var in EvalInput
		in.RowCount = n
		in.RowBase = 17
		in.ParamsI64[0] = 5
		for c := range 4 {
			col := make([]int64, n)
			for r := range n {
				switch (r*11 + c*19) % 13 {
				case 0:
					col[r] = math.MinInt64
				case 1:
					col[r] = math.MaxInt64
				case 2:
					col[r] = 0
				case 3:
					col[r] = -1
				default:
					col[r] = int64((r*29+c*31)%41) - 20
				}
			}
			in.Cols[c] = col
			in.ColNulls[c] = makeTestNulls(n, seed+uint64(c)*977, pct)
		}
		words := (n + 63) >> 6
		if words == 0 {
			words = 1
		}
		in.OutBitmask = make([]uint64, words)
		in.OutIndices = make([]uint32, n)
		return in
	}

	// Comprehensive 3VL DAGs covering every required op.
	type nullCase struct {
		name string
		p    *Program
	}
	cases := []nullCase{
		{
			name: "Count_And_Or_Not_IsNull_IsNotNull",
			p: &Program{
				NumCols: 3,
				Nodes: []Node{
					{Op: OpColRef, Col: 0},
					{Op: OpColRef, Col: 1},
					{Op: OpColRef, Col: 2},
					{Op: OpConstI64, Imm: 0},
					{Op: OpGt, A: 0, B: 3},
					{Op: OpLt, A: 1, B: 3},
					{Op: OpAnd, A: 4, B: 5},
					{Op: OpIsNull, A: 2},
					{Op: OpOr, A: 6, B: 7},
					{Op: OpIsNotNull, A: 0},
					{Op: OpNot, A: 8},
					{Op: OpOr, A: 8, B: 9},
				},
				FilterNode: 11,
				ValueNode:  -1,
				Sink:       SinkCount,
			},
		},
		{
			name: "Sum_Coalesce_Select_NullIf_Shl",
			p: &Program{
				NumCols: 3,
				Nodes: []Node{
					{Op: OpColRef, Col: 0},
					{Op: OpColRef, Col: 1},
					{Op: OpColRef, Col: 2},
					{Op: OpConstI64, Imm: 1},
					{Op: OpCoalesce, A: 0, B: 1},
					{Op: OpNullIf, A: 1, B: 2},
					{Op: OpConstI64, Imm: 0},
					{Op: OpGt, A: 4, B: 6},
					{Op: OpSelect, A: 7, B: 4, C: 5},
					{Op: OpShl, A: 8, B: 3},
					{Op: OpIsDistinctFrom, A: 0, B: 2},
				},
				FilterNode: 10,
				ValueNode:  9,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "MinMaxSumCount_Between_Neg_Abs_Shr",
			p: &Program{
				NumCols: 3,
				Nodes: []Node{
					{Op: OpColRef, Col: 0},
					{Op: OpColRef, Col: 1},
					{Op: OpConstI64, Imm: -10},
					{Op: OpConstI64, Imm: 10},
					{Op: OpBetween, A: 0, B: 2, C: 3},
					{Op: OpAbs, A: 1},
					{Op: OpNeg, A: 5},
					{Op: OpConstI64, Imm: 2},
					{Op: OpShr, A: 6, B: 7},
				},
				FilterNode: 4,
				ValueNode:  8,
				Sink:       SinkMinMaxSumCount,
			},
		},
		{
			name: "FilterBitmask_IsDistinctFrom_BitOps",
			p: &Program{
				NumCols: 2,
				Nodes: []Node{
					{Op: OpColRef, Col: 0},
					{Op: OpColRef, Col: 1},
					{Op: OpBitAnd, A: 0, B: 1},
					{Op: OpBitOr, A: 0, B: 1},
					{Op: OpBitXor, A: 2, B: 3},
					{Op: OpIsDistinctFrom, A: 4, B: 1},
				},
				FilterNode: 5,
				ValueNode:  -1,
				Sink:       SinkFilterBitmask,
			},
		},
		{
			name: "FilterIndices_And_3VL_BoolOps",
			p: &Program{
				NumCols: 3,
				Nodes: []Node{
					{Op: OpColRef, Col: 0},
					{Op: OpColRef, Col: 1},
					{Op: OpColRef, Col: 2},
					{Op: OpConstI64, Imm: 0},
					{Op: OpGt, A: 0, B: 3},
					{Op: OpEq, A: 1, B: 3},
					{Op: OpAnd, A: 4, B: 5},
					{Op: OpLt, A: 2, B: 3},
					{Op: OpOr, A: 6, B: 7},
				},
				FilterNode: 8,
				ValueNode:  -1,
				Sink:       SinkFilterIndices,
			},
		},
		{
			name: "MultiAgg_Nullable_CountCol_Sum_Min_Max",
			p: &Program{
				NumCols: 3,
				Nodes: []Node{
					{Op: OpColRef, Col: 0},
					{Op: OpColRef, Col: 1},
					{Op: OpColRef, Col: 2},
					{Op: OpConstI64, Imm: 0},
					{Op: OpGe, A: 0, B: 3},
					{Op: OpAdd, A: 1, B: 2},
				},
				FilterNode: 4,
				ValueNode:  -1,
				Sink:       SinkMultiAgg,
				Aggs: []AggSpec{
					{Op: AggCount, ValueNode: -1},
					{Op: AggCount, ValueNode: 1},
					{Op: AggSumI64, ValueNode: 5},
					{Op: AggMinI64, ValueNode: 1},
					{Op: AggMaxI64, ValueNode: 2},
				},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(tc.p)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			w, raw, err := vp.EmitARM64NEONNullable()
			if err != nil {
				t.Fatalf("EmitARM64NEONNullable: %v", err)
			}
			var evalNative func(*EvalInput, *EvalResult) error
			err = runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
				evalNative = eval
				for _, n := range lengths {
					for _, pct := range densities {
						inWant := buildInput(n, pct, uint64(n*31+int(pct*10)+1))
						inGot := buildInput(n, pct, uint64(n*31+int(pct*10)+1))
						var want, got EvalResult
						if err := EvalInterpreted(tc.p, &inWant, &want); err != nil {
							t.Fatal(err)
						}
						mem := newARM64EmuMem(tc.p, &inGot, &got)
						if err := runARM64EmuMem(w, mem); err != nil {
							t.Fatalf("n=%d pct=%.1f emu: %v", n, pct, err)
						}
						mem.syncResult(&got)
						assertEvalEqual(t, tc.name, tc.p, &inGot, &got, &want)
						if tc.p.Sink == SinkFilterBitmask && n > 0 {
							nw := (n + 63) >> 6
							if !reflect.DeepEqual(inGot.OutBitmask[:nw], inWant.OutBitmask[:nw]) {
								t.Fatalf("n=%d pct=%.1f bitmask mismatch", n, pct)
							}
						}
						if tc.p.Sink == SinkFilterIndices && want.Count > 0 {
							if !reflect.DeepEqual(inGot.OutIndices[:want.Count], inWant.OutIndices[:want.Count]) {
								t.Fatalf("n=%d pct=%.1f indices mismatch", n, pct)
							}
						}
						if evalNative != nil && (n == 1 || n == 4 || n == 65 || n == 129 || n == 257) {
							inNat := buildInput(n, pct, uint64(n*31+int(pct*10)+1))
							var gotNat EvalResult
							if err := evalNative(&inNat, &gotNat); err != nil {
								t.Fatalf("n=%d pct=%.1f native: %v", n, pct, err)
							}
							assertEvalEqual(t, tc.name+"-native", tc.p, &inNat, &gotNat, &want)
							if tc.p.Sink == SinkFilterBitmask && n > 0 {
								nw := (n + 63) >> 6
								if !reflect.DeepEqual(inNat.OutBitmask[:nw], inWant.OutBitmask[:nw]) {
									t.Fatalf("n=%d pct=%.1f native bitmask mismatch", n, pct)
								}
							}
							if tc.p.Sink == SinkFilterIndices && want.Count > 0 {
								if !reflect.DeepEqual(inNat.OutIndices[:want.Count], inWant.OutIndices[:want.Count]) {
									t.Fatalf("n=%d pct=%.1f native indices mismatch", n, pct)
								}
							}
						}
					}
				}
			})
			if err != nil {
				t.Fatalf("mapCode neon-null: %v", err)
			}
			// Also run emulator checks on non-native builds (!arm64 or -tags nojit).
			if evalNative == nil {
				for _, n := range lengths {
					for _, pct := range densities {
						inWant := buildInput(n, pct, uint64(n*31+int(pct*10)+1))
						inGot := buildInput(n, pct, uint64(n*31+int(pct*10)+1))
						var want, got EvalResult
						if err := EvalInterpreted(tc.p, &inWant, &want); err != nil {
							t.Fatal(err)
						}
						mem := newARM64EmuMem(tc.p, &inGot, &got)
						if err := runARM64EmuMem(w, mem); err != nil {
							t.Fatalf("n=%d pct=%.1f emu: %v", n, pct, err)
						}
						mem.syncResult(&got)
						assertEvalEqual(t, tc.name, tc.p, &inGot, &got, &want)
						if tc.p.Sink == SinkFilterBitmask && n > 0 {
							nw := (n + 63) >> 6
							if !reflect.DeepEqual(inGot.OutBitmask[:nw], inWant.OutBitmask[:nw]) {
								t.Fatalf("n=%d pct=%.1f bitmask mismatch", n, pct)
							}
						}
						if tc.p.Sink == SinkFilterIndices && want.Count > 0 {
							if !reflect.DeepEqual(inGot.OutIndices[:want.Count], inWant.OutIndices[:want.Count]) {
								t.Fatalf("n=%d pct=%.1f indices mismatch", n, pct)
							}
						}
					}
				}
			}
		})
	}

	// Negative / ErrUnsupported checks.
	t.Run("ErrUnsupported", func(t *testing.T) {
		pMul := &Program{
			NumCols:   2,
			Nodes:     []Node{{Op: OpColRef, Col: 0}, {Op: OpColRef, Col: 1}, {Op: OpMul, A: 0, B: 1}},
			ValueNode: 2,
			Sink:      SinkSumI64,
		}
		vp, _ := VerifyIR(pMul)
		if _, _, err := vp.EmitARM64NEONNullable(); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("expected ErrUnsupported for OpMul, got %v", err)
		}

		pF64 := &Program{
			NumCols:   1,
			Nodes:     []Node{{Op: OpF64ColRef, Col: 0}},
			ValueNode: 0,
			Sink:      SinkSumF64,
		}
		vpF, _ := VerifyIR(pF64)
		if _, _, err := vpF.EmitARM64NEONNullable(); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("expected ErrUnsupported for SinkSumF64, got %v", err)
		}

		// Exceed 24-reg vector budget with many simultaneously live nullable columns.
		nodes := make([]Node, 0, 26)
		for range 12 {
			nodes = append(nodes, Node{Op: OpColRef, Col: 0})
		}
		acc := int32(0)
		for i := 1; i < 12; i++ {
			nodes = append(nodes, Node{Op: OpAdd, A: acc, B: int32(i)})
			acc = int32(len(nodes) - 1)
		}
		pBig := &Program{NumCols: 1, Nodes: nodes, ValueNode: int(acc), Sink: SinkMinMaxSumCount}
		vpB, _ := VerifyIR(pBig)
		if _, _, err := vpB.EmitARM64NEONNullable(); !errors.Is(err, ErrUnsupported) {
			t.Fatalf("expected ErrUnsupported for register pressure, got %v", err)
		}
	})
}

func TestARM64MultiAggDynamicPackingAndUnroll(t *testing.T) {
	const nRows = 133
	var cols [MaxCols][]int64
	for c := range 4 {
		cols[c] = make([]int64, nRows)
		for r := range nRows {
			cols[c][r] = int64((r*17+c*23)%211) - 100
		}
	}
	in := EvalInput{RowCount: nRows, Cols: cols}

	hasUnroll4 := func(words []uint32) bool {
		for _, w := range words {
			if w == 0x91001021 { // ADD X1, X1, #4
				return true
			}
		}
		return false
	}

	// 1. 9..16 aggs with small DAG run in NEON!
	for nAggs := 9; nAggs <= 16; nAggs++ {
		aggs := make([]AggSpec, nAggs)
		for i := range nAggs {
			switch i % 3 {
			case 0:
				aggs[i] = AggSpec{Op: AggSumI64, ValueNode: int32(i % 4)}
			case 1:
				aggs[i] = AggSpec{Op: AggMinI64, ValueNode: int32(i % 4)}
			case 2:
				aggs[i] = AggSpec{Op: AggMaxI64, ValueNode: int32(i % 4)}
			}
		}
		p := &Program{
			NumCols: 4,
			Nodes: []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpColRef, Col: 1},
				{Op: OpColRef, Col: 2},
				{Op: OpColRef, Col: 3},
				{Op: OpConstI64, Imm: -20},
				{Op: OpGt, A: 0, B: 4},
			},
			FilterNode: 5,
			ValueNode:  -1,
			Sink:       SinkMultiAgg,
			Aggs:       aggs,
		}
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatalf("nAggs=%d VerifyIR: %v", nAggs, err)
		}
		w, _, err := vp.emitARM64MultiAggNEON()
		if err != nil {
			t.Fatalf("nAggs=%d emitARM64MultiAggNEON failed: %v", nAggs, err)
		}
		var want, got EvalResult
		if err := EvalInterpreted(p, &in, &want); err != nil {
			t.Fatal(err)
		}
		mem := newARM64EmuMem(p, &in, &got)
		if err := runARM64EmuMem(w, mem); err != nil {
			t.Fatalf("nAggs=%d emu: %v", nAggs, err)
		}
		mem.syncResult(&got)
		assertEvalEqual(t, "multiagg-dyn", p, &in, &got, &want)
	}

	// 2. Small agg count with dual accumulator budget MUST emit 4-row unrolled loop.
	pUnroll := &Program{
		NumCols: 2,
		Nodes: []Node{
			{Op: OpColRef, Col: 0},
			{Op: OpColRef, Col: 1},
			{Op: OpConstI64, Imm: 0},
			{Op: OpGt, A: 0, B: 2},
		},
		FilterNode: 3,
		ValueNode:  -1,
		Sink:       SinkMultiAgg,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumI64, ValueNode: 1},
			{Op: AggMinI64, ValueNode: 1},
			{Op: AggMaxI64, ValueNode: 1},
		},
	}
	vpU, err := VerifyIR(pUnroll)
	if err != nil {
		t.Fatal(err)
	}
	wU, _, err := vpU.emitARM64MultiAggNEON()
	if err != nil {
		t.Fatalf("unroll emit: %v", err)
	}
	if !hasUnroll4(wU) {
		t.Fatalf("expected 4-row unrolled dual-accumulator loop (ADD X1, X1, #4)")
	}
	var wantU, gotU EvalResult
	if err := EvalInterpreted(pUnroll, &in, &wantU); err != nil {
		t.Fatal(err)
	}
	memU := newARM64EmuMem(pUnroll, &in, &gotU)
	if err := runARM64EmuMem(wU, memU); err != nil {
		t.Fatal(err)
	}
	memU.syncResult(&gotU)
	assertEvalEqual(t, "multiagg-unroll4", pUnroll, &in, &gotU, &wantU)

	// 3. SinkMinMaxSumCount dual vMin2/vMax2 across odd/even/edge cases.
	for _, n := range []int{0, 1, 3, 4, 5, 7, 64, 67} {
		pMM := &Program{
			NumCols: 1,
			Nodes: []Node{
				{Op: OpColRef, Col: 0},
				{Op: OpConstI64, Imm: -50},
				{Op: OpGt, A: 0, B: 1},
			},
			FilterNode: 2,
			ValueNode:  0,
			Sink:       SinkMinMaxSumCount,
		}
		vpMM, _ := VerifyIR(pMM)
		wMM, _, err := vpMM.EmitARM64NEON()
		if err != nil {
			t.Fatal(err)
		}
		inMM := EvalInput{RowCount: n}
		inMM.Cols[0] = cols[0][:n]
		var wantMM, gotMM EvalResult
		if err := EvalInterpreted(pMM, &inMM, &wantMM); err != nil {
			t.Fatal(err)
		}
		memMM := newARM64EmuMem(pMM, &inMM, &gotMM)
		if err := runARM64EmuMem(wMM, memMM); err != nil {
			t.Fatalf("n=%d emu: %v", n, err)
		}
		memMM.syncResult(&gotMM)
		assertEvalEqual(t, "minmax-dual", pMM, &inMM, &gotMM, &wantMM)
	}
}

func TestARM64HashGroupCol2AndPRFM(t *testing.T) {
	const nRows = 128
	const hCap = 64
	k1 := make([]int64, nRows)
	k2 := make([]int64, nRows)
	val := make([]int64, nRows)
	for r := range nRows {
		switch r % 16 {
		case 0:
			k1[r], k2[r] = math.MinInt64, math.MaxInt64
		case 1:
			k1[r], k2[r] = 0, 0
		case 2:
			k1[r], k2[r] = 0, -1
		case 3:
			k1[r], k2[r] = -1, 0
		case 4:
			k1[r], k2[r] = 7, 10
		case 5:
			k1[r], k2[r] = 7, 20 // same k1, distinct k2!
		default:
			k1[r] = int64(r % 5)
			k2[r] = int64(r % 3)
		}
		val[r] = int64(r*3 - 100)
	}

	makeHashInput := func(withNulls bool, touchCap int) EvalInput {
		var in EvalInput
		in.RowCount = nRows
		in.Cols[0] = k1
		in.Cols[1] = k2
		in.Cols[2] = val
		if withNulls {
			in.ColNulls[0] = makeTestNulls(nRows, 101, 15)
			in.ColNulls[1] = makeTestNulls(nRows, 202, 15)
			in.ColNulls[2] = makeTestNulls(nRows, 303, 15)
		}
		in.HashKeys = make([]int64, hCap)
		in.HashKeys2 = make([]int64, hCap)
		in.HashSums = make([]int64, hCap)
		in.HashCounts = make([]uint64, hCap)
		in.HashMins = make([]int64, hCap)
		in.HashMaxs = make([]int64, hCap)
		if touchCap > 0 {
			in.HashTouched = make([]uint32, touchCap)
		}
		return in
	}

	hasPRFM := func(words []uint32) bool {
		for _, w := range words {
			if (w & 0xFFE0FC00) == 0xF8A07800 {
				return true
			}
		}
		return false
	}

	cache := NewCodeCache(0)
	defer cache.Close()

	for _, sink := range []SinkKind{SinkHashGroupSum, SinkHashGroupMinMaxSumCount} {
		for _, withNulls := range []bool{false, true} {
			for _, touchCap := range []int{hCap, 4} {
				p := &Program{
					NumCols:      3,
					GroupCol:     0,
					GroupCol2:    1,
					HasGroupCol2: true,
					Nodes:        []Node{{Op: OpColRef, Col: 2}},
					FilterNode:   -1,
					ValueNode:    0,
					Sink:         sink,
				}
				vp, err := VerifyIR(p)
				if err != nil {
					t.Fatal(err)
				}
				wGen, rawGen, nnRaw, err := vp.EmitARM64Hash()
				if err != nil {
					t.Fatalf("EmitARM64Hash(col2): %v", err)
				}
				wFast, rawFast, err := vp.emitARM64HashFast()
				if err != nil {
					t.Fatalf("emitARM64HashFast(col2): %v", err)
				}
				if !hasPRFM(wFast) {
					t.Fatalf("expected PRFM PLDL1KEEP in emitARM64HashFast")
				}
				_ = rawFast

				inW := makeHashInput(withNulls, touchCap)
				inG := makeHashInput(withNulls, touchCap)
				inN := makeHashInput(withNulls, touchCap)
				var want, gotEmu, gotNat EvalResult
				if err := EvalInterpreted(p, &inW, &want); err != nil {
					t.Fatal(err)
				}
				mem := newARM64EmuMem(p, &inG, &gotEmu)
				if err := runARM64EmuMem(wGen, mem); err != nil {
					t.Fatalf("emu gen: %v", err)
				}
				mem.syncResult(&gotEmu)
				assertEvalEqual(t, "hash2-gen", p, &inG, &gotEmu, &want)
				if !reflect.DeepEqual(inG.HashKeys, inW.HashKeys) ||
					!reflect.DeepEqual(inG.HashKeys2, inW.HashKeys2) ||
					!reflect.DeepEqual(inG.HashSums, inW.HashSums) ||
					!reflect.DeepEqual(inG.HashCounts, inW.HashCounts) ||
					!reflect.DeepEqual(inG.HashTouched, inW.HashTouched) {
					t.Fatalf("hash2-gen table mismatch (sink=%v nulls=%v touchCap=%d)", sink, withNulls, touchCap)
				}
				if sink == SinkHashGroupMinMaxSumCount {
					if !reflect.DeepEqual(inG.HashMins, inW.HashMins) || !reflect.DeepEqual(inG.HashMaxs, inW.HashMaxs) {
						t.Fatalf("hash2-gen min/max mismatch")
					}
				}

				if !withNulls {
					inF := makeHashInput(false, touchCap)
					var gotFast EvalResult
					memF := newARM64EmuMem(p, &inF, &gotFast)
					if err := runARM64EmuMem(wFast, memF); err != nil {
						t.Fatalf("emu fast: %v", err)
					}
					memF.syncResult(&gotFast)
					assertEvalEqual(t, "hash2-fast", p, &inF, &gotFast, &want)
					if !reflect.DeepEqual(inF.HashKeys, inW.HashKeys) ||
						!reflect.DeepEqual(inF.HashKeys2, inW.HashKeys2) ||
						!reflect.DeepEqual(inF.HashSums, inW.HashSums) ||
						!reflect.DeepEqual(inF.HashCounts, inW.HashCounts) {
						t.Fatalf("hash2-fast table mismatch")
					}
				}

				// Execute natively on Apple Silicon when native JIT is enabled.
				if err := runARM64NativePair(vp, rawGen, nnRaw, func(eval func(*EvalInput, *EvalResult) error) {
					if err := eval(&inN, &gotNat); err != nil {
						t.Fatal(err)
					}
					assertEvalEqual(t, "hash2-native", p, &inN, &gotNat, &want)
					if !reflect.DeepEqual(inN.HashKeys, inW.HashKeys) ||
						!reflect.DeepEqual(inN.HashKeys2, inW.HashKeys2) ||
						!reflect.DeepEqual(inN.HashSums, inW.HashSums) ||
						!reflect.DeepEqual(inN.HashCounts, inW.HashCounts) {
						t.Fatalf("hash2-native table mismatch")
					}
				}); err != nil {
					t.Fatalf("mapCode hash2: %v", err)
				}
			}
		}
	}
}

func TestARM64VerifyNegativeNewOpcodes(t *testing.T) {
	badCode := []struct {
		name  string
		words []uint32
	}{
		// SHL.2D touching callee-saved V8..V15
		{"SHL_V8_dst", []uint32{0x4F415400 | (0 << 5) | 8, a64RET}},
		{"SHL_V15_src", []uint32{0x4F415400 | (15 << 5) | 0, a64RET}},
		// SSHR.2D touching callee-saved V8..V15
		{"SSHR_V9_dst", []uint32{0x4F7F0400 | (0 << 5) | 9, a64RET}},
		{"SSHR_V12_src", []uint32{0x4F7F0400 | (12 << 5) | 0, a64RET}},
		// shift == 0 / invalid immh
		{"SHL_shift0", []uint32{0x4F405400, a64RET}},
		{"SSHR_shift0_immb0", []uint32{0x4F400400, a64RET}},
		// CMTST.2D / BIC.16B touching V8..V15
		{"CMTST_V8", []uint32{0x4EE08C00 | (0 << 16) | (0 << 5) | 8, a64RET}},
		{"BIC_V10", []uint32{0x4E601C00 | (10 << 16) | (0 << 5) | 0, a64RET}},
	}
	for _, tc := range badCode {
		if err := VerifyARM64Code(tc.words); err == nil {
			t.Fatalf("%s: expected VerifyARM64Code to reject %#v", tc.name, tc.words)
		}
	}

	// PRFM negative tests on VerifyARM64HashCode.
	badHash := []struct {
		name  string
		words []uint32
	}{
		// Untrusted base X3 (initialized with MOVZ X3, #0, not loaded from batchArgs pointer field).
		{"PRFM_untrusted_rn", []uint32{0xD2800003, 0xF8A07800 | (4 << 16) | (3 << 5), a64RET}},
		// Non-zero prfop (rd == 1).
		{"PRFM_bad_prfop", []uint32{0xF9400000 | ((offHashCountsPtr >> 3) << 10) | (a64Args << 5) | 13, 0xF8A07800 | (14 << 16) | (13 << 5) | 1, a64RET}},
		// Forbidden rn >= 16.
		{"PRFM_rn_16", []uint32{0xF8A07800 | (14 << 16) | (16 << 5), a64RET}},
		// Forbidden rm >= 16.
		{"PRFM_rm_17", []uint32{0xF9400000 | ((offHashCountsPtr >> 3) << 10) | (a64Args << 5) | 13, 0xF8A07800 | (17 << 16) | (13 << 5), a64RET}},
	}
	for _, tc := range badHash {
		if err := VerifyARM64HashCode(tc.words); err == nil {
			t.Fatalf("%s: expected VerifyARM64HashCode to reject %#v", tc.name, tc.words)
		}
	}
}
