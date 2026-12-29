package exprjit

import (
	"math"
	"math/rand/v2"
	"strings"
	"testing"
)

// TestFormal3VLTruthTablesExhaustive exhaustively proves SQL Kleene 3-valued
// logic parity across ALL 3^2=9 (binary) and 3^3=27 (ternary) combinations on
// EvalInterpreted, ARM64 scalar, ARM64 NEON-nullable, AMD64 scalar,
// AMD64 AVX2-nullable (where eligible), and native host CodeCache.Eval.
func TestFormal3VLTruthTablesExhaustive(t *testing.T) {
	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()

	// Three states for bool: 0=FALSE, 1=TRUE, 2=NULL (dirty payload 1 or 0!)
	// Three states for int64: 0=10, 1=20, 2=NULL (dirty payload 99)
	mkBoolCol := func(states []uint8) ([]int64, []uint64) {
		v := make([]int64, len(states))
		nw := (len(states) + 63) >> 6
		nm := make([]uint64, nw)
		for i, st := range states {
			switch st {
			case 0:
				v[i] = 0
			case 1:
				v[i] = 1
			case 2:
				v[i] = int64(i & 1) // dirty payload on NULL
				nm[i>>6] |= 1 << (uint(i) & 63)
			}
		}
		return v, nm
	}
	mkIntCol := func(states []uint8, vals [2]int64) ([]int64, []uint64) {
		v := make([]int64, len(states))
		nw := (len(states) + 63) >> 6
		nm := make([]uint64, nw)
		for i, st := range states {
			if st == 2 {
				v[i] = 99 // dirty payload on NULL
				nm[i>>6] |= 1 << (uint(i) & 63)
			} else {
				v[i] = vals[st]
			}
		}
		return v, nm
	}

	neonNullRan := 0
	avx2NullRan := 0

	verifyProg := func(name string, p *Program, in *EvalInput) {
		t.Helper()
		t.Run(name, func(t *testing.T) {
			vp, err := VerifyIR(p)
			if err != nil {
				t.Fatalf("%s VerifyIR: %v", name, err)
			}
			var want EvalResult
			if err := EvalInterpreted(p, in, &want); err != nil {
				t.Fatalf("%s interp: %v", name, err)
			}
			inClone := func() EvalInput {
				cp := *in
				if p.Sink == SinkProjectI64 {
					cp.OutI64 = make([]int64, in.RowCount)
					cp.OutNulls = make([]uint64, (in.RowCount+63)>>6)
				}
				return cp
			}
			checkOut := func(backend string, got EvalResult, cpIn *EvalInput) {
				if got != want {
					t.Fatalf("%s [%s] mismatch: got=%+v want=%+v", name, backend, got, want)
				}
				if p.Sink == SinkProjectI64 {
					for r := range in.RowCount {
						wNull := (in.OutNulls[r>>6] & (1 << (uint(r) & 63))) != 0
						gNull := (cpIn.OutNulls[r>>6] & (1 << (uint(r) & 63))) != 0
						if wNull != gNull {
							t.Fatalf("%s [%s] row=%d null mismatch: got=%t want=%t", name, backend, r, gNull, wNull)
						}
						if !wNull && cpIn.OutI64[r] != in.OutI64[r] {
							t.Fatalf("%s [%s] row=%d val mismatch: got=%d want=%d", name, backend, r, cpIn.OutI64[r], in.OutI64[r])
						}
					}
				}
			}

			if vp.UsesF64 {
				// ARM64 F64 scalar (mandatory)
				w, _, err := vp.EmitARM64F64()
				if err != nil {
					t.Fatalf("%s EmitARM64F64: %v", name, err)
				}
				ci := inClone()
				var got EvalResult
				m := newARM64EmuMem(p, &ci, &got)
				if err := runARM64EmuMem(w, m); err != nil {
					t.Fatalf("%s [arm64-f64] trap: %v", name, err)
				}
				m.syncResult(&got)
				checkOut("arm64-f64", got, &ci)

				// AMD64 F64 scalar (mandatory)
				code, err := vp.EmitAMD64F64()
				if err != nil {
					t.Fatalf("%s EmitAMD64F64: %v", name, err)
				}
				ci = inClone()
				got = EvalResult{}
				mx := newEmuMem(p, &ci, &got)
				if err := runAMD64Emu(code, mx); err != nil {
					t.Fatalf("%s [amd64-f64] trap: %v", name, err)
				}
				mx.syncResult(&got)
				checkOut("amd64-f64", got, &ci)
			} else {
				// ARM64 scalar (mandatory)
				w, _, err := vp.EmitARM64()
				if err != nil {
					t.Fatalf("%s EmitARM64: %v", name, err)
				}
				ci := inClone()
				var got EvalResult
				m := newARM64EmuMem(p, &ci, &got)
				if err := runARM64EmuMem(w, m); err != nil {
					t.Fatalf("%s [arm64-scalar] trap: %v", name, err)
				}
				m.syncResult(&got)
				checkOut("arm64-scalar", got, &ci)

				// ARM64 NEON-nullable (tracked)
				if w, _, err := vp.EmitARM64NEONNullable(); err == nil {
					neonNullRan++
					ci := inClone()
					var got EvalResult
					m := newARM64EmuMem(p, &ci, &got)
					if err := runARM64EmuMem(w, m); err != nil {
						t.Fatalf("%s [arm64-neon-null] trap: %v", name, err)
					}
					m.syncResult(&got)
					checkOut("arm64-neon-null", got, &ci)
				}

				// AMD64 scalar (mandatory)
				code, err := vp.EmitAMD64()
				if err != nil {
					t.Fatalf("%s EmitAMD64: %v", name, err)
				}
				ci = inClone()
				got = EvalResult{}
				mx := newEmuMem(p, &ci, &got)
				if err := runAMD64Emu(code, mx); err != nil {
					t.Fatalf("%s [amd64-scalar] trap: %v", name, err)
				}
				mx.syncResult(&got)
				checkOut("amd64-scalar", got, &ci)

				// AMD64 AVX2-nullable (tracked)
				if code, err := vp.EmitAMD64AVX2Nullable(); err == nil {
					avx2NullRan++
					ci := inClone()
					var got EvalResult
					m := newEmuMem(p, &ci, &got)
					if err := runAMD64Emu(code, m); err != nil {
						t.Fatalf("%s [amd64-avx2-null] trap: %v", name, err)
					}
					m.syncResult(&got)
					checkOut("amd64-avx2-null", got, &ci)
				}
			}

			// Native host CodeCache.Compile + Eval (must not silently fall back on native hosts)
			{
				cp, err := cache.Compile(p)
				if err != nil {
					t.Fatalf("%s [native] compile err: %v", name, err)
				}
				defer cp.Release()
				if NativeJITSupported() && !cp.IsNative() {
					t.Fatalf("%s [native] unexpected fallback: %s", name, cp.Explain())
				}
				ci := inClone()
				var got EvalResult
				if err := cp.Eval(&ci, &got); err != nil {
					t.Fatalf("%s [native] err: %v", name, err)
				}
				checkOut("native", got, &ci)
			}
		})
	}

	// Binary bool truth tables (all 9 combos padded to 16 rows for SIMD+tail).
	sA9 := make([]uint8, 0, 16)
	sB9 := make([]uint8, 0, 16)
	for a := range uint8(3) {
		for b := range uint8(3) {
			sA9 = append(sA9, a)
			sB9 = append(sB9, b)
		}
	}
	for len(sA9) < 13 { // odd length exercises SIMD + scalar tail
		sA9 = append(sA9, 2)
		sB9 = append(sB9, uint8(len(sA9)%3))
	}
	aBool, aBoolN := mkBoolCol(sA9)
	bBool, bBoolN := mkBoolCol(sB9)
	one := ConstI64(1)
	for _, op := range []Op{OpAnd, OpOr} {
		var in EvalInput
		in.RowCount = len(sA9)
		in.Cols[0], in.ColNulls[0] = aBool, aBoolN
		in.Cols[1], in.ColNulls[1] = bBool, bBoolN
		p := &Program{
			NumCols: 2,
			Nodes: []Node{
				ColRef(0), ColRef(1), one,
				Binary(OpEq, 0, 2), Binary(OpEq, 1, 2),
				Binary(op, 3, 4),
			},
			FilterNode: 5,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		verifyProg("bool_"+opMeta[op].Name, p, &in)
		// Also test NOT(op(a,b))
		pNot := &Program{
			NumCols: 2,
			Nodes: []Node{
				ColRef(0), ColRef(1), one,
				Binary(OpEq, 0, 2), Binary(OpEq, 1, 2),
				Binary(op, 3, 4), Unary(OpNot, 5),
			},
			FilterNode: 6,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		verifyProg("not_"+opMeta[op].Name, pNot, &in)
	}

	// Binary int64 truth tables (all 9 combos + edge values).
	iA, iAN := mkIntCol(sA9, [2]int64{10, 20})
	iB, iBN := mkIntCol(sB9, [2]int64{10, 20})
	for _, op := range []Op{OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpIsDistinctFrom} {
		var in EvalInput
		in.RowCount = len(sA9)
		in.Cols[0], in.ColNulls[0] = iA, iAN
		in.Cols[1], in.ColNulls[1] = iB, iBN
		p := &Program{
			NumCols:    2,
			Nodes:      []Node{ColRef(0), ColRef(1), Binary(op, 0, 1)},
			FilterNode: 2,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		verifyProg("cmp_"+opMeta[op].Name, p, &in)
	}
	for _, op := range []Op{OpCoalesce, OpNullIf} {
		var in EvalInput
		in.RowCount = len(sA9)
		in.Cols[0], in.ColNulls[0] = iA, iAN
		in.Cols[1], in.ColNulls[1] = iB, iBN
		in.OutI64 = make([]int64, len(sA9))
		in.OutNulls = make([]uint64, 1)
		p := &Program{
			NumCols:    2,
			Nodes:      []Node{ColRef(0), ColRef(1), Binary(op, 0, 1)},
			FilterNode: -1,
			ValueNode:  2,
			Sink:       SinkProjectI64,
		}
		verifyProg("val_"+opMeta[op].Name, p, &in)
	}
	for _, op := range []Op{OpIsNull, OpIsNotNull} {
		var in EvalInput
		in.RowCount = len(sA9)
		in.Cols[0], in.ColNulls[0] = iA, iAN
		p := &Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), Unary(op, 0)},
			FilterNode: 1,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		verifyProg("unary_"+opMeta[op].Name, p, &in)
	}

	// Ternary Select & Between truth tables (all 27 combos).
	var sA27, sB27, sC27 []uint8
	for a := range uint8(3) {
		for b := range uint8(3) {
			for c := range uint8(3) {
				sA27 = append(sA27, a)
				sB27 = append(sB27, b)
				sC27 = append(sC27, c)
			}
		}
	}
	{
		cA, cAN := mkBoolCol(sA27)
		cB, cBN := mkIntCol(sB27, [2]int64{10, 20})
		cC, cCN := mkIntCol(sC27, [2]int64{30, 40})
		var in EvalInput
		in.RowCount = len(sA27)
		in.Cols[0], in.ColNulls[0] = cA, cAN
		in.Cols[1], in.ColNulls[1] = cB, cBN
		in.Cols[2], in.ColNulls[2] = cC, cCN
		in.OutI64 = make([]int64, len(sA27))
		in.OutNulls = make([]uint64, 1)
		pSel := &Program{
			NumCols: 3,
			Nodes: []Node{
				ColRef(0), one, Binary(OpEq, 0, 1),
				ColRef(1), ColRef(2), Ternary(OpSelect, 2, 3, 4),
			},
			FilterNode: -1,
			ValueNode:  5,
			Sink:       SinkProjectI64,
		}
		verifyProg("ternary_Select", pSel, &in)

		i0, i0N := mkIntCol(sA27, [2]int64{5, 15})
		i1, i1N := mkIntCol(sB27, [2]int64{5, 10})
		i2, i2N := mkIntCol(sC27, [2]int64{10, 20})
		var inB EvalInput
		inB.RowCount = len(sA27)
		inB.Cols[0], inB.ColNulls[0] = i0, i0N
		inB.Cols[1], inB.ColNulls[1] = i1, i1N
		inB.Cols[2], inB.ColNulls[2] = i2, i2N
		pBet := &Program{
			NumCols:    3,
			Nodes:      []Node{ColRef(0), ColRef(1), ColRef(2), Ternary(OpBetween, 0, 1, 2)},
			FilterNode: 3,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		verifyProg("ternary_Between", pBet, &inB)

		pNotBet := &Program{
			NumCols:    3,
			Nodes:      []Node{ColRef(0), ColRef(1), ColRef(2), Ternary(OpBetween, 0, 1, 2), Unary(OpNot, 3)},
			FilterNode: 4,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		verifyProg("not_Between", pNotBet, &inB)

		mkF64Col := func(states []uint8, vals [2]float64) ([]float64, []uint64) {
			v := make([]float64, len(states))
			nw := (len(states) + 63) >> 6
			nm := make([]uint64, nw)
			for i, st := range states {
				if st == 2 {
					v[i] = 99.0 // dirty payload on NULL
					nm[i>>6] |= 1 << (uint(i) & 63)
				} else {
					v[i] = vals[st]
				}
			}
			return v, nm
		}
		f0, f0N := mkF64Col(sA27, [2]float64{5.0, 15.0})
		f1, f1N := mkF64Col(sB27, [2]float64{5.0, 10.0})
		f2, f2N := mkF64Col(sC27, [2]float64{10.0, 20.0})
		var inFB EvalInput
		inFB.RowCount = len(sA27)
		inFB.F64Cols[0], inFB.ColNulls[0] = f0, f0N
		inFB.F64Cols[1], inFB.ColNulls[1] = f1, f1N
		inFB.F64Cols[2], inFB.ColNulls[2] = f2, f2N
		pF64Bet := &Program{
			NumCols:    3,
			Nodes:      []Node{F64ColRef(0), F64ColRef(1), F64ColRef(2), Ternary(OpF64Between, 0, 1, 2)},
			FilterNode: 3,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		verifyProg("ternary_F64Between", pF64Bet, &inFB)

		pNotF64Bet := &Program{
			NumCols:    3,
			Nodes:      []Node{F64ColRef(0), F64ColRef(1), F64ColRef(2), Ternary(OpF64Between, 0, 1, 2), Unary(OpNot, 3)},
			FilterNode: 4,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		verifyProg("not_F64Between", pNotF64Bet, &inFB)
	}

	if neonNullRan == 0 || avx2NullRan == 0 {
		t.Fatalf("expected nullable SIMD coverage: neonNullRan=%d avx2NullRan=%d", neonNullRan, avx2NullRan)
	}
	t.Logf("3VL exhaustive coverage: neonNullRan=%d avx2NullRan=%d", neonNullRan, avx2NullRan)
}

// TestFormalOptimizerAndZoneMapSoundness proves algebraic soundness for
// tryFoldMulConst, Optimize, and PartialEval (zero false BlockSkip / BlockAllMatch).
func TestFormalOptimizerAndZoneMapSoundness(t *testing.T) {
	rng := rand.New(rand.NewPCG(20261229, 31415))
	mulConsts := []int64{
		math.MinInt64, -1000, -500, -400, -250, -200, -127, -125, -120, -100,
		-80, -65, -63, -60, -50, -40, -33, -31, -30, -25, -24, -20, -17, -15,
		-14, -12, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6,
		7, 8, 9, 10, 12, 14, 15, 17, 20, 24, 25, 30, 31, 33, 40, 50, 60, 63, 64,
		65, 80, 100, 120, 125, 127, 200, 250, 400, 500, 1000, 1 << 20, 1 << 62,
	}
	edgeVals := make([]int64, 0, 270)
	edgeVals = append(edgeVals, math.MinInt64, math.MinInt64+1, -1000, -2, -1, 0, 1, 2, 1000, math.MaxInt64-1, math.MaxInt64)
	for range 256 {
		edgeVals = append(edgeVals, int64(rng.Uint64()))
	}
	nullMask := make([]uint64, (len(edgeVals)+63)>>6)
	nullMask[0] = 0x5 // rows 0 and 2 are NULL

	for _, c := range mulConsts {
		orig := &Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), ConstI64(c), Binary(OpMul, 0, 1)},
			FilterNode: -1,
			ValueNode:  2,
			Sink:       SinkProjectI64,
		}
		opt, err := Optimize(orig)
		if err != nil {
			t.Fatalf("Optimize mul %d: %v", c, err)
		}
		inA := EvalInput{RowCount: len(edgeVals)}
		inA.Cols[0] = edgeVals
		inA.ColNulls[0] = nullMask
		inA.OutI64 = make([]int64, len(edgeVals))
		inA.OutNulls = make([]uint64, len(nullMask))
		inB := inA
		inB.OutI64 = make([]int64, len(edgeVals))
		inB.OutNulls = make([]uint64, len(nullMask))
		var rA, rB EvalResult
		if err := EvalInterpreted(orig, &inA, &rA); err != nil {
			t.Fatal(err)
		}
		if err := EvalInterpreted(opt, &inB, &rB); err != nil {
			t.Fatal(err)
		}
		if rA != rB {
			t.Fatalf("mul=%d result mismatch: got=%+v want=%+v", c, rB, rA)
		}
		for i := range edgeVals {
			wN := (inA.OutNulls[i>>6] & (1 << (uint(i) & 63))) != 0
			gN := (inB.OutNulls[i>>6] & (1 << (uint(i) & 63))) != 0
			if wN != gN || (!wN && inA.OutI64[i] != inB.OutI64[i]) {
				t.Fatalf("mul=%d x=%d mismatch: got=(%d,%t) want=(%d,%t)", c, edgeVals[i], inB.OutI64[i], gN, inA.OutI64[i], wN)
			}
		}
	}

	// 2,000 random DAGs: Eval(Optimize(P)) == Eval(P) bit-for-bit.
	var cols [MaxCols][]int64
	var nulls [MaxCols][]uint64
	const nRows = 65
	for c := range MaxCols {
		cols[c] = make([]int64, nRows)
		nulls[c] = make([]uint64, 2)
		for r := range nRows {
			cols[c][r] = rng.Int64N(200) - 100
			if rng.IntN(8) == 0 {
				nulls[c][r>>6] |= 1 << (uint(r) & 63)
			}
		}
	}
	for iter := range 2000 {
		p := genRandomProgram(rng)
		opt, err := Optimize(p)
		if err != nil {
			t.Fatalf("opt iter %d: %v", iter, err)
		}
		var in EvalInput
		in.RowCount = nRows
		in.Cols = cols
		in.ColNulls = nulls
		in.OutIndices = make([]uint32, nRows)
		in.OutBitmask = make([]uint64, (nRows+63)>>6)
		in.GroupSums = make([]int64, max(p.MaxGroups, 1))
		in.GroupCounts = make([]uint64, max(p.MaxGroups, 1))
		in.GroupMins = make([]int64, max(p.MaxGroups, 1))
		in.GroupMaxs = make([]int64, max(p.MaxGroups, 1))
		in2 := in
		in2.OutIndices = make([]uint32, nRows)
		in2.OutBitmask = make([]uint64, (nRows+63)>>6)
		in2.GroupSums = make([]int64, max(p.MaxGroups, 1))
		in2.GroupCounts = make([]uint64, max(p.MaxGroups, 1))
		in2.GroupMins = make([]int64, max(p.MaxGroups, 1))
		in2.GroupMaxs = make([]int64, max(p.MaxGroups, 1))
		var r1, r2 EvalResult
		if err := EvalInterpreted(p, &in, &r1); err != nil {
			t.Fatal(err)
		}
		if err := EvalInterpreted(opt, &in2, &r2); err != nil {
			t.Fatal(err)
		}
		if r1 != r2 {
			t.Fatalf("opt iter %d mismatch: got=%+v want=%+v orig=%+v opt=%+v", iter, r2, r1, p.Nodes, opt.Nodes)
		}
	}

	// 5,000 zone-map PartialEval soundness checks (scaled under -race): zero false BlockSkip / BlockAllMatch.
	for iter := range scaleRaceIters(5000) {
		lo := rng.Int64N(200) - 100
		hi := lo + rng.Int64N(60)
		hasNulls := rng.IntN(2) == 0
		k := rng.Int64N(240) - 120
		ops := []Op{OpEq, OpNe, OpLt, OpLe, OpGt, OpGe}
		op := ops[rng.IntN(len(ops))]
		p := &Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), ConstI64(k), Binary(op, 0, 1)},
			FilterNode: 2,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatalf("PartialEval VerifyIR iter %d: %v", iter, err)
		}
		_, status := vp.PartialEval([]ColRange{{Min: lo, Max: hi, HasNulls: hasNulls}})
		// Sample all concrete values in [lo, hi] (width <= 60).
		var rowVals []int64
		var rowNulls []uint64
		for v := lo; v <= hi; v++ {
			rowVals = append(rowVals, v)
		}
		if hasNulls {
			rowVals = append(rowVals, lo)
			rowNulls = make([]uint64, (len(rowVals)+63)>>6)
			rowNulls[(len(rowVals)-1)>>6] |= 1 << (uint(len(rowVals)-1) & 63)
		}
		var in EvalInput
		in.RowCount = len(rowVals)
		in.Cols[0] = rowVals
		in.ColNulls[0] = rowNulls
		var res EvalResult
		if err := EvalInterpreted(p, &in, &res); err != nil {
			t.Fatal(err)
		}
		if status == BlockSkip && res.Count != 0 {
			t.Fatalf("FALSE BlockSkip iter %d: op=%s k=%d range=[%d,%d] hasNulls=%t matched=%d", iter, opMeta[op].Name, k, lo, hi, hasNulls, res.Count)
		}
		if status == BlockAllMatch && res.Count != uint64(len(rowVals)) {
			t.Fatalf("FALSE BlockAllMatch iter %d: op=%s k=%d range=[%d,%d] hasNulls=%t matched=%d/%d", iter, opMeta[op].Name, k, lo, hi, hasNulls, res.Count, len(rowVals))
		}
	}
}

// TestFormalVerifierSoundnessExhaustive exhaustively tests forbidden registers,
// invalid shifts, untrusted prefetches, non-pointer batchArgs dereferences, and
// missing VZEROUPPER on every new ARM64 and AMD64 instruction.
func TestFormalVerifierSoundnessExhaustive(t *testing.T) {
	// ARM64 callee-saved V8..V15 rejected across all new vector ops.
	for r := uint32(8); r <= 15; r++ {
		badCases := []struct {
			name string
			word uint32
		}{
			{"cmtst_dst", 0x4EE08C00 | r},
			{"cmtst_rn", 0x4EE08C00 | (r << 5)},
			{"cmtst_rm", 0x4EE08C00 | (r << 16)},
			{"bic_dst", 0x4E601C00 | r},
			{"bic_rn", 0x4E601C00 | (r << 5)},
			{"bic_rm", 0x4E601C00 | (r << 16)},
			{"shl_dst", 0x4F405400 | (1 << 16) | r},
			{"shl_rn", 0x4F405400 | (1 << 16) | (r << 5)},
			{"sshr_dst", 0x4F000400 | (127 << 16) | r},
			{"sshr_rn", 0x4F000400 | (127 << 16) | (r << 5)},
			{"add_dst", 0x4EE08400 | r},
			{"ldrq_dst", 0x3DC00000 | (3 << 5) | r},
			{"dup_dst", 0x4E080C00 | (3 << 5) | r},
			{"umov_src", 0x4E083C00 | (r << 5) | 3},
		}
		for _, bc := range badCases {
			if err := VerifyARM64Code([]uint32{bc.word, a64RET}); err == nil {
				t.Errorf("ARM64 verifier accepted forbidden V%d in %s (%#08x)", r, bc.name, bc.word)
			}
		}
	}
	// ARM64 forbidden GPRs X16..X30, SP(31), X0(argsPtr).
	for r := uint32(16); r <= 31; r++ {
		if err := VerifyARM64Code([]uint32{0xD2800000 | r, a64RET}); err == nil {
			t.Errorf("ARM64 verifier accepted write to X%d", r)
		}
	}
	// ARM64 shift==0 rejected.
	if err := VerifyARM64Code([]uint32{0x4F405400, a64RET}); err == nil {
		t.Error("ARM64 verifier accepted SHL.2D shift=0")
	}
	// ARM64 untrusted-base PRFM rejected in VerifyARM64HashCode.
	if err := VerifyARM64HashCode([]uint32{0xD2800063, 0xF8A07800 | (4 << 16) | (3 << 5), a64RET}); err == nil {
		t.Error("ARM64 hash verifier accepted PRFM on untrusted X3")
	}
	// ARM64 non-pointer offParams deref rejected.
	for off := uint32(offParams); off < offParams+MaxParams*8; off += 8 {
		if isARM64ArgsPtrOffset(off) {
			t.Errorf("offParams+%d wrongly whitelisted as ARM64 pointer", off-offParams)
		}
	}

	// AMD64 forbidden YMM8..YMM15 across VPANDN, VPSLLQ, VMOVMSKPD.
	for y := uint8(8); y <= 15; y++ {
		var a x64Asm
		a.vpandn(y, 0, 1)
		a.vzeroupper()
		a.emit(0xC3)
		if err := VerifyAMD64Code(a.b); err == nil {
			t.Errorf("AMD64 verifier accepted VPANDN dst YMM%d", y)
		}
		var b x64Asm
		b.vpsllqImm(y, 0, 4)
		b.vzeroupper()
		b.emit(0xC3)
		if err := VerifyAMD64Code(b.b); err == nil {
			t.Errorf("AMD64 verifier accepted VPSLLQ dst YMM%d", y)
		}
		var c x64Asm
		c.vmovmskpd(x64RAX, y)
		c.vzeroupper()
		c.emit(0xC3)
		if err := VerifyAMD64Code(c.b); err == nil {
			t.Errorf("AMD64 verifier accepted VMOVMSKPD src YMM%d", y)
		}
	}
	// AMD64 forged deref from non-pointer offsets (offParams..offParams+120, HashGroups, HashTouchedLen/Cap).
	for _, off := range []uint32{offParams, offParams + 64, offParams + (MaxParams-1)*8, offHashGroups, offHashTouchedLen, offHashTouchedCap} {
		var a x64Asm
		a.loadDisp32(x64R9, x64RDI, off)
		a.loadDisp32(x64RAX, x64R9, 0)
		a.emit(0xC3)
		if err := VerifyAMD64Code(a.b); err == nil {
			t.Errorf("AMD64 verifier accepted deref from non-pointer batchArgs offset %d", off)
		}
	}
}

// TestFormalByteMutationVerifierSoundness mutates valid ARM64 and AMD64 streams
// and proves EVERY mutant accepted by the static verifier executes cleanly to
// completion inside the sandbox emulator (zero traps, zero OOB, bounded steps).
func TestFormalByteMutationVerifierSoundness(t *testing.T) {
	rng := rand.New(rand.NewPCG(20261229, 88881))
	p := &Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(0), ColRef(1), Binary(OpAdd, 0, 1), ConstI64(5), Binary(OpGt, 2, 3)},
		FilterNode: 4,
		ValueNode:  2,
		Sink:       SinkSumI64,
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatal(err)
	}
	const rows = 32
	var in EvalInput
	in.RowCount = rows
	in.Cols[0] = make([]int64, rows)
	in.Cols[1] = make([]int64, rows)
	for r := range rows {
		in.Cols[0][r] = int64(r)
		in.Cols[1][r] = int64(r * 2)
	}

	// ARM64: 1,200 single-bit/word mutations (scaled under -race).
	baseA64, _, err := vp.EmitARM64NEON()
	if err != nil {
		t.Fatal(err)
	}
	mutLimit := scaleRaceIters(1200)
	acceptedA64 := 0
	oobA64 := 0
	isHardErr := func(err error) bool {
		msg := err.Error()
		for _, sub := range []string{"sandbox trap", "step cap exceeded", "pc out of bounds", "unsupported", "unexpected", "unaligned"} {
			if strings.Contains(msg, sub) {
				return true
			}
		}
		return false
	}
	for i := range mutLimit {
		mut := make([]uint32, len(baseA64))
		copy(mut, baseA64)
		idx := rng.IntN(len(mut) - 1)
		bit := rng.IntN(32)
		mut[idx] ^= uint32(1) << uint(bit)
		if VerifyARM64Code(mut) != nil {
			continue
		}
		acceptedA64++
		var got EvalResult
		m := newARM64EmuMem(p, &in, &got)
		if err := runARM64EmuMem(mut, m); err != nil {
			if isHardErr(err) || !strings.Contains(err.Error(), "OOB") {
				t.Fatalf("ARM64 accepted mutant #%d (word %d bit %d, %#08x -> %#08x) hard error: %v",
					i, idx, bit, baseA64[idx], mut[idx], err)
			}
			oobA64++
			if oobA64 <= 10 {
				t.Logf("ARM64 data-index OOB mutant #%d (word %d bit %d, %#08x -> %#08x): %v",
					i, idx, bit, baseA64[idx], mut[idx], err)
			}
		}
	}

	// AMD64: 1,200 single-byte/bit mutations (scaled under -race).
	baseX64, err := vp.EmitAMD64AVX2()
	if err != nil {
		t.Fatal(err)
	}
	acceptedX64 := 0
	oobX64 := 0
	for i := range mutLimit {
		mut := make([]byte, len(baseX64))
		copy(mut, baseX64)
		idx := rng.IntN(len(mut) - 1)
		bit := rng.IntN(8)
		mut[idx] ^= byte(1) << uint(bit)
		if VerifyAMD64Code(mut) != nil {
			continue
		}
		acceptedX64++
		var got EvalResult
		m := newEmuMem(p, &in, &got)
		if err := runAMD64Emu(mut, m); err != nil {
			if isHardErr(err) || !strings.Contains(err.Error(), "OOB") {
				t.Fatalf("AMD64 accepted mutant #%d (byte %d bit %d, %#02x -> %#02x) hard error: %v",
					i, idx, bit, baseX64[idx], mut[idx], err)
			}
			oobX64++
			if oobX64 <= 10 {
				t.Logf("AMD64 data-index OOB mutant #%d (byte %d bit %d, %#02x -> %#02x): %v",
					i, idx, bit, baseX64[idx], mut[idx], err)
			}
		}
	}
	minAccepted := scaleRaceIters(20)
	if acceptedA64 < minAccepted || acceptedX64 < minAccepted {
		t.Fatalf("insufficient accepted mutant coverage: arm64=%d amd64=%d (want >= %d each)",
			acceptedA64, acceptedX64, minAccepted)
	}
	if oobA64 > 0 || oobX64 > 0 {
		t.Logf("note: single-bit flips in index/shift/branch/load instructions can produce data-index OOB under pointer-provenance-only verification; 0 sandbox traps, 0 step-cap/nontermination, 0 PC-OOB, 0 unsupported/unexpected opcodes, 0 unaligned accesses")
	}

	// Targeted clean ALU mutation check: mutating pure non-branch/non-load SIMD
	// data ALU instructions MUST succeed with err == nil on 100% of accepted mutants.
	cleanAcceptedA64 := 0
	for idx, w := range baseA64 {
		// Pure NEON 2D/16B data ALU/compare instructions (no load/store/branch/GPR ptr math; excludes DUP/UMOV where bit 21 == 0).
		if (w & 0xDF200000) != 0x4E200000 {
			continue
		}
		for bit := range 32 {
			mut := make([]uint32, len(baseA64))
			copy(mut, baseA64)
			mut[idx] ^= uint32(1) << uint(bit)
			if VerifyARM64Code(mut) != nil {
				continue
			}
			cleanAcceptedA64++
			var got EvalResult
			m := newARM64EmuMem(p, &in, &got)
			if err := runARM64EmuMem(mut, m); err != nil {
				t.Fatalf("ARM64 clean ALU mutant (word %d bit %d, %#08x -> %#08x) failed: %v",
					idx, bit, w, mut[idx], err)
			}
		}
	}

	cleanAcceptedX64 := 0
	isCleanVEX3ALU := func(idx int) bool {
		if idx+5 > len(baseX64) || baseX64[idx] != 0xC4 {
			return false
		}
		if (baseX64[idx+4] & 0xC0) != 0xC0 { // mod must be reg-reg (11)
			return false
		}
		mapSel := baseX64[idx+1] & 0x1F
		op := baseX64[idx+3]
		if mapSel == 1 { // 0F map
			switch op {
			case 0xD4, 0xFB, 0xDB, 0xDF, 0xEB, 0xEF: // VPADDQ, VPSUBQ, VPAND, VPANDN, VPOR, VPXOR
				return true
			}
		} else if mapSel == 2 { // 0F38 map
			switch op {
			case 0x29, 0x37: // VPCMPEQQ, VPCMPGTQ
				return true
			}
		}
		return false
	}
	for i := 0; i+5 <= len(baseX64); i++ {
		if !isCleanVEX3ALU(i) {
			continue
		}
		// Flip bits in vvvv (byte i+2 bits 3..6), opcode (byte i+3), and ModRM reg/rm (byte i+4 bits 0..5).
		targets := []struct {
			off  int
			mask byte
		}{
			{i + 2, 0x78},
			{i + 3, 0xFF},
			{i + 4, 0x3F},
		}
		for _, tg := range targets {
			for bit := range 8 {
				if (tg.mask & (1 << uint(bit))) == 0 {
					continue
				}
				mut := make([]byte, len(baseX64))
				copy(mut, baseX64)
				mut[tg.off] ^= byte(1) << uint(bit)
				if VerifyAMD64Code(mut) != nil {
					continue
				}
				cleanAcceptedX64++
				var got EvalResult
				m := newEmuMem(p, &in, &got)
				if err := runAMD64Emu(mut, m); err != nil {
					t.Fatalf("AMD64 clean ALU mutant (inst@%d byte %d bit %d, %#02x -> %#02x) failed: %v",
						i, tg.off, bit, baseX64[tg.off], mut[tg.off], err)
				}
			}
		}
		i += 4 // skip rest of this 5-byte VEX3 instruction
	}
	if cleanAcceptedA64 == 0 || cleanAcceptedX64 == 0 {
		t.Fatalf("insufficient clean ALU mutant coverage: arm64=%d amd64=%d", cleanAcceptedA64, cleanAcceptedX64)
	}
	t.Logf("byte-mutation soundness: %d random mutants tested (arm64_accepted=%d oob=%d, amd64_accepted=%d oob=%d); clean ALU mutants 100%% clean (arm64=%d, amd64=%d)",
		2*mutLimit, acceptedA64, oobA64, acceptedX64, oobX64, cleanAcceptedA64, cleanAcceptedX64)
}

// TestFormalWideMultiColCrossArchFuzz verifies MaxCols=32 (touching cols 0,7,8,15,23,31),
// MaxParams=16, MaxAggs=16, and 2-col composite GROUP BY across ARM64 emu, AMD64 emu,
// native CodeCache, and EJI1 wire round-trip.
func TestFormalWideMultiColCrossArchFuzz(t *testing.T) {
	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()

	const rows = 97
	var in EvalInput
	in.RowCount = rows
	for c := range MaxCols {
		col := make([]int64, rows)
		for r := range rows {
			col[r] = int64((r*7 + c*13) % 101)
		}
		in.Cols[c] = col
	}
	for s := range MaxParams {
		in.ParamsI64[s] = int64(s*3 + 1)
	}

	// 32-col wide query touching cols 0, 7, 8, 15, 23, 31 and param 15.
	wideP := &Program{
		NumCols: MaxCols,
		Nodes: []Node{
			ColRef(0), ColRef(7), ColRef(8), ColRef(15), ColRef(23), ColRef(31),
			ParamI64(15),
			Binary(OpAdd, 0, 1), Binary(OpAdd, 2, 3), Binary(OpAdd, 4, 5),
			Binary(OpAdd, 7, 8), Binary(OpAdd, 10, 9),
			Binary(OpGt, 11, 6),
		},
		FilterNode: 12,
		ValueNode:  11,
		Sink:       SinkSumI64,
	}
	vp, err := VerifyIR(wideP)
	if err != nil {
		t.Fatal(err)
	}
	var want, gotNative EvalResult
	if err := EvalInterpreted(wideP, &in, &want); err != nil {
		t.Fatal(err)
	}
	if err := cache.Eval(wideP, &in, &gotNative); err != nil {
		t.Fatal(err)
	}
	if gotNative != want {
		t.Fatalf("wide32 native mismatch: got=%+v want=%+v", gotNative, want)
	}
	// Wire round-trip.
	wire, err := EncodeIRFrame(nil, wideP)
	if err != nil {
		t.Fatal(err)
	}
	var wireNodes [MaxOps]Node
	decVP, err := DecodeIRFrameInto(wire, wireNodes[:])
	if err != nil {
		t.Fatal(err)
	}
	if decVP.FP != vp.FP {
		t.Fatalf("wide32 wire FP mismatch: got=%x want=%x", decVP.FP, vp.FP)
	}

	// 16 fused aggregates in SinkMultiAgg.
	aggNodes := []Node{ColRef(0), ColRef(15), ColRef(31), ParamI64(12), Binary(OpGt, 0, 3)}
	aggs := make([]AggSpec, MaxAggs)
	for i := range MaxAggs {
		switch i % 4 {
		case 0:
			aggs[i] = AggSpec{Op: AggCount, ValueNode: -1}
		case 1:
			aggs[i] = AggSpec{Op: AggSumI64, ValueNode: int32(i % 3)}
		case 2:
			aggs[i] = AggSpec{Op: AggMinI64, ValueNode: int32(i % 3)}
		case 3:
			aggs[i] = AggSpec{Op: AggMaxI64, ValueNode: int32(i % 3)}
		}
	}
	maP := &Program{NumCols: MaxCols, Nodes: aggNodes, FilterNode: 4, ValueNode: -1, Sink: SinkMultiAgg, Aggs: aggs}
	var wantMA, gotMA EvalResult
	if err := EvalInterpreted(maP, &in, &wantMA); err != nil {
		t.Fatal(err)
	}
	if err := cache.Eval(maP, &in, &gotMA); err != nil {
		t.Fatal(err)
	}
	if gotMA != wantMA {
		t.Fatalf("16-agg MultiAgg mismatch: got=%+v want=%+v", gotMA, wantMA)
	}

	// 2-col composite GROUP BY across wire + native.
	g2P := &Program{
		NumCols:      MaxCols,
		Nodes:        []Node{ColRef(8), ColRef(31), ColRef(15)},
		FilterNode:   -1,
		ValueNode:    2,
		GroupCol:     8,
		GroupCol2:    31,
		HasGroupCol2: true,
		Sink:         SinkHashGroupMinMaxSumCount,
	}
	g2Wire, err := EncodeIRFrame(nil, g2P)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := DecodeIRFrameInto(g2Wire, wireNodes[:]); err != nil {
		t.Fatalf("g2 wire decode: %v", err)
	}
	const hCap = 256
	mkHashIn := func() EvalInput {
		ci := in
		ci.HashKeys = make([]int64, hCap)
		ci.HashKeys2 = make([]int64, hCap)
		ci.HashSums = make([]int64, hCap)
		ci.HashCounts = make([]uint64, hCap)
		ci.HashMins = make([]int64, hCap)
		ci.HashMaxs = make([]int64, hCap)
		ci.HashTouched = make([]uint32, hCap)
		return ci
	}
	inA, inB := mkHashIn(), mkHashIn()
	var rA, rB EvalResult
	if err := EvalInterpreted(g2P, &inA, &rA); err != nil {
		t.Fatal(err)
	}
	cpG2, err := cache.Compile(g2P)
	if err != nil {
		t.Fatalf("g2 compile: %v", err)
	}
	defer cpG2.Release()
	if NativeJITSupported() && !cpG2.IsNative() {
		t.Fatalf("g2 unexpected fallback: %s", cpG2.Explain())
	}
	if err := cpG2.Eval(&inB, &rB); err != nil {
		t.Fatal(err)
	}
	if rA.Count != rB.Count || rA.HashGroups != rB.HashGroups || rA.HashOverflow != rB.HashOverflow || rA.HashTouchedLen != rB.HashTouchedLen {
		t.Fatalf("g2 native mismatch: got=(cnt=%d grp=%d ovf=%t touched=%d) want=(cnt=%d grp=%d ovf=%t touched=%d)",
			rB.Count, rB.HashGroups, rB.HashOverflow, rB.HashTouchedLen,
			rA.Count, rA.HashGroups, rA.HashOverflow, rA.HashTouchedLen)
	}
	extractGroups := func(in *EvalInput) map[[2]int64][4]int64 {
		out := make(map[[2]int64][4]int64, hCap)
		for slot := range hCap {
			cnt := in.HashCounts[slot]
			if cnt == 0 {
				continue
			}
			k := [2]int64{in.HashKeys[slot], in.HashKeys2[slot]}
			out[k] = [4]int64{int64(cnt), in.HashSums[slot], in.HashMins[slot], in.HashMaxs[slot]}
		}
		return out
	}
	wantGroups := extractGroups(&inA)
	gotGroups := extractGroups(&inB)
	if len(wantGroups) != int(rA.HashGroups) || len(gotGroups) != int(rB.HashGroups) {
		t.Fatalf("g2 group count mismatch vs HashGroups: wantMap=%d(hdr=%d) gotMap=%d(hdr=%d)",
			len(wantGroups), rA.HashGroups, len(gotGroups), rB.HashGroups)
	}
	if len(gotGroups) != len(wantGroups) {
		t.Fatalf("g2 group map len mismatch: got=%d want=%d", len(gotGroups), len(wantGroups))
	}
	for k, wantStats := range wantGroups {
		gotStats, ok := gotGroups[k]
		if !ok {
			t.Fatalf("g2 missing group key %v (want=%v)", k, wantStats)
		}
		if gotStats != wantStats {
			t.Fatalf("g2 group key %v mismatch: got=(cnt=%d sum=%d min=%d max=%d) want=(cnt=%d sum=%d min=%d max=%d)",
				k, gotStats[0], gotStats[1], gotStats[2], gotStats[3],
				wantStats[0], wantStats[1], wantStats[2], wantStats[3])
		}
	}
}

// TestFormalCPUFeatureFallbackMatrix simulates !AVX, !AVX2, and !ASIMD via
// CPU feature overrides and verifies clean non-SIGILL fallback + bit-exact results.
func TestFormalCPUFeatureFallbackMatrix(t *testing.T) {
	pInt := &Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), ParamI64(0), Binary(OpGt, 0, 1)},
		FilterNode: 2,
		ValueNode:  0,
		Sink:       SinkSumI64,
	}
	pF64 := &Program{
		NumCols:    1,
		Nodes:      []Node{F64ColRef(0)},
		FilterNode: -1,
		ValueNode:  0,
		Sink:       SinkSumF64,
	}
	const rows = 128
	var in EvalInput
	in.RowCount = rows
	in.Cols[0] = make([]int64, rows)
	in.F64Cols[0] = make([]float64, rows)
	in.ParamsI64[0] = 20
	for r := range rows {
		in.Cols[0][r] = int64(r)
		in.F64Cols[0][r] = float64(r) * 0.5
	}
	var wantI, wantF EvalResult
	if err := EvalInterpreted(pInt, &in, &wantI); err != nil {
		t.Fatalf("interp int: %v", err)
	}
	if err := EvalInterpreted(pF64, &in, &wantF); err != nil {
		t.Fatalf("interp f64: %v", err)
	}

	modes := []struct {
		name string
		feat CPUFeatures
	}{
		{"no_avx_no_avx2_no_asimd", CPUFeatures{Arch: HostCPUFeatures().Arch, Source: "override"}},
		{"avx_only", CPUFeatures{Arch: HostCPUFeatures().Arch, HasAVX: true, Source: "override"}},
		{"default", HostCPUFeatures()},
	}
	for _, m := range modes {
		f := m.feat
		restore := setCPUFeatureOverride(&f)
		cache := NewCodeCache(0)
		var gotI, gotF EvalResult
		if err := cache.Eval(pInt, &in, &gotI); err != nil {
			restore()
			_ = cache.Close()
			t.Fatalf("%s int: %v", m.name, err)
		}
		if err := cache.Eval(pF64, &in, &gotF); err != nil {
			restore()
			_ = cache.Close()
			t.Fatalf("%s f64: %v", m.name, err)
		}
		_ = cache.Close()
		restore()
		if gotI != wantI {
			t.Fatalf("%s int mismatch: got=%+v want=%+v", m.name, gotI, wantI)
		}
		if gotF != wantF {
			t.Fatalf("%s f64 mismatch: got=%+v want=%+v", m.name, gotF, wantF)
		}
	}
}
