package exprjit

import (
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func runAVX2EmuCheck(t *testing.T, label string, code []byte, p *Program, in *EvalInput, initRes EvalResult) (EvalResult, *EvalInput) {
	t.Helper()
	if err := VerifyAMD64Code(code); err != nil {
		t.Fatalf("%s: VerifyAMD64Code failed: %v", label, err)
	}
	inA := *in
	inB := *in
	if in.OutBitmask != nil {
		inA.OutBitmask = make([]uint64, len(in.OutBitmask))
		inB.OutBitmask = make([]uint64, len(in.OutBitmask))
	}
	if in.OutIndices != nil {
		inA.OutIndices = make([]uint32, len(in.OutIndices))
		inB.OutIndices = make([]uint32, len(in.OutIndices))
	}
	want := initRes
	if err := EvalInterpreted(p, &inA, &want); err != nil {
		t.Fatalf("%s: EvalInterpreted failed: %v", label, err)
	}
	got := initRes
	m := newEmuMem(p, &inB, &got)
	if err := runAMD64Emu(code, m); err != nil {
		t.Fatalf("%s: runAMD64Emu failed: %v", label, err)
	}
	m.syncResult(&got)

	if got.Count != want.Count {
		t.Fatalf("%s: Count got=%d want=%d", label, got.Count, want.Count)
	}
	switch p.Sink {
	case SinkSumI64:
		if got.Sum != want.Sum {
			t.Fatalf("%s: Sum got=%d want=%d", label, got.Sum, want.Sum)
		}
	case SinkMinMaxSumCount:
		if got.Sum != want.Sum || got.HasMin != want.HasMin {
			t.Fatalf("%s: MinMax got=%+v want=%+v", label, got, want)
		}
		if want.HasMin && (got.Min != want.Min || got.Max != want.Max) {
			t.Fatalf("%s: Min/Max got=(%d,%d) want=(%d,%d)", label, got.Min, got.Max, want.Min, want.Max)
		}
	case SinkFilterBitmask:
		words := (in.RowCount + 63) >> 6
		if !slices.Equal(inB.OutBitmask[:words], inA.OutBitmask[:words]) {
			t.Fatalf("%s: Bitmask got=%x want=%x", label, inB.OutBitmask[:words], inA.OutBitmask[:words])
		}
	case SinkFilterIndices:
		start := int(initRes.Count)
		end := int(want.Count)
		if !slices.Equal(inB.OutIndices[start:end], inA.OutIndices[start:end]) {
			t.Fatalf("%s: OutIndices[%d:%d] got=%v want=%v", label, start, end, inB.OutIndices[start:end], inA.OutIndices[start:end])
		}
	case SinkMultiAgg:
		for ai, a := range p.Aggs {
			ga, wa := got.AggResults[ai], want.AggResults[ai]
			if ga.Count != wa.Count {
				t.Fatalf("%s: agg[%d] op=%d Count got=%d want=%d", label, ai, a.Op, ga.Count, wa.Count)
			}
			switch a.Op {
			case AggSumI64:
				if ga.SumI64 != wa.SumI64 {
					t.Fatalf("%s: agg[%d] SumI64 got=%d want=%d", label, ai, ga.SumI64, wa.SumI64)
				}
			case AggMinI64:
				if ga.HasVal != wa.HasVal || (wa.HasVal && ga.MinI64 != wa.MinI64) {
					t.Fatalf("%s: agg[%d] MinI64 got=%+v want=%+v", label, ai, ga, wa)
				}
			case AggMaxI64:
				if ga.HasVal != wa.HasVal || (wa.HasVal && ga.MaxI64 != wa.MaxI64) {
					t.Fatalf("%s: agg[%d] MaxI64 got=%+v want=%+v", label, ai, ga, wa)
				}
			}
		}
	}
	return got, &inB
}

func makeSparseNulls(rng *rand.Rand, n, pct int) []uint64 {
	if pct <= 0 {
		return nil
	}
	w := make([]uint64, (n+63)>>6)
	for r := range n {
		if rng.IntN(100) < pct {
			w[r>>6] |= 1 << (uint(r) & 63)
		}
	}
	return w
}

func TestAMD64SOTAIntBranchlessFilterIndices(t *testing.T) {
	vp := mustBuildVP(t, 1, func(b *Builder) (SinkKind, int32, int32) {
		return SinkFilterIndices, b.Binary(OpLt, b.Col(0), b.ParamI64(0)), -1
	})
	codeFast, err := vp.EmitAMD64AVX2()
	if err != nil {
		t.Fatalf("EmitAMD64AVX2: %v", err)
	}
	codeNull, err := vp.EmitAMD64AVX2Nullable()
	if err != nil {
		t.Fatalf("EmitAMD64AVX2Nullable: %v", err)
	}

	// Count Jcc instructions in the fast path vector body: there should be no
	// 4x per-lane skip Jccs (only earlyRet, skipVec, skipEmit, backVec, skipTail, skipTailFI, backTail).
	jccCount := 0
	for i := 0; i+1 < len(codeFast); i++ {
		if codeFast[i] == 0x0F && codeFast[i+1] >= 0x80 && codeFast[i+1] <= 0x8F {
			jccCount++
			i += 5
		}
	}
	if jccCount > 7 {
		t.Fatalf("EmitAMD64AVX2 SinkFilterIndices has %d Jcc instructions (expected <= 7 with branchless 4-lane store)", jccCount)
	}

	rng := rand.New(rand.NewPCG(0x5301, 0x1001))
	selectivities := []int{0, 1, 10, 50, 90, 100}
	lengths := []int{0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 64, 65, 128, 257}

	for _, sel := range selectivities {
		for _, nRows := range lengths {
			c0 := make([]int64, nRows)
			for r := range nRows {
				c0[r] = int64(rng.IntN(100))
			}
			in := EvalInput{
				RowCount:   nRows,
				RowBase:    100 + nRows,
				Cols:       [MaxCols][]int64{0: c0},
				ParamsI64:  [MaxParams]int64{0: int64(sel)},
				OutIndices: make([]uint32, max(nRows, 1)),
			}
			runAVX2EmuCheck(t, "fast-fi", codeFast, &vp.Program, &in, EvalResult{})
			runAVX2EmuCheck(t, "null-fi-nonull", codeNull, &vp.Program, &in, EvalResult{})

			// Test with sparse NULLs on nullable path.
			inN := in
			inN.ColNulls[0] = makeSparseNulls(rng, nRows, 25)
			runAVX2EmuCheck(t, "null-fi-sparse", codeNull, &vp.Program, &inN, EvalResult{})

			// Test non-zero initial OutCount:
			// - fast path with OutCount + RowCount <= len(OutIndices) (exec_unix.go guard)
			if nRows > 0 {
				const initCnt = 3
				inOff := in
				inOff.OutIndices = make([]uint32, initCnt+nRows)
				for k := range initCnt {
					inOff.OutIndices[k] = uint32(9000 + k)
				}
				runAVX2EmuCheck(t, "fast-fi-initcnt", codeFast, &vp.Program, &inOff, EvalResult{Count: initCnt})
			}

			// - nullable path guarded fallback when OutCount > 0 and len(OutIndices) == RowCount
			//   (only when total matches fit inside len(OutIndices)).
			if nRows >= 4 && sel <= 50 {
				matches := 0
				for _, v := range c0 {
					if v < int64(sel) {
						matches++
					}
				}
				if matches+3 <= nRows {
					initCnt := uint64(nRows - matches)
					inG := in
					inG.OutIndices = make([]uint32, nRows)
					runAVX2EmuCheck(t, "null-fi-guard", codeNull, &vp.Program, &inG, EvalResult{Count: initCnt})
				}
			}
		}
	}
}

func TestAMD64SOTAIntMulExactMod64(t *testing.T) {
	edges := []int64{
		0, 1, -1, 2, -2, 3, -3, 7, -7, 42, -99,
		math.MinInt64, math.MaxInt64, math.MinInt64 + 1, math.MaxInt64 - 1,
		1 << 31, -(1 << 31), (1 << 31) - 1,
		1 << 32, -(1 << 32), (1 << 32) - 1,
		0x12345678_9ABCDEF0, -0x0FEDCBA9_87654321,
		1 << 62, -(1 << 62),
	}
	rng := rand.New(rand.NewPCG(0x5302, 0x2002))

	// price * qty - discount across all sinks.
	sinks := []SinkKind{SinkSumI64, SinkMinMaxSumCount, SinkCount, SinkFilterBitmask, SinkFilterIndices}
	for _, sk := range sinks {
		vp := mustBuildVP(t, 3, func(b *Builder) (SinkKind, int32, int32) {
			prod := b.Binary(OpMul, b.Col(0), b.Col(1))
			net := b.Binary(OpSub, prod, b.Col(2))
			if sk == SinkCount || sk == SinkFilterBitmask || sk == SinkFilterIndices {
				return sk, b.Binary(OpGt, net, b.ConstI64(0)), -1
			}
			return sk, -1, net
		})
		codeFast, err := vp.EmitAMD64AVX2()
		if err != nil {
			t.Fatalf("mul sink=%v EmitAMD64AVX2: %v", sk, err)
		}
		codeNull, err := vp.EmitAMD64AVX2Nullable()
		if err != nil {
			t.Fatalf("mul sink=%v EmitAMD64AVX2Nullable: %v", sk, err)
		}

		for _, nRows := range []int{0, 1, 2, 3, 4, 5, 7, 13, 64, 67} {
			c0 := make([]int64, nRows)
			c1 := make([]int64, nRows)
			c2 := make([]int64, nRows)
			for r := range nRows {
				if r < len(edges) {
					c0[r] = edges[r]
					c1[r] = edges[(r*7+3)%len(edges)]
					c2[r] = edges[(r*5+1)%len(edges)]
				} else {
					c0[r] = int64(rng.Uint64())
					c1[r] = int64(rng.Uint64())
					c2[r] = int64(rng.Uint64())
				}
			}
			in := EvalInput{
				RowCount: nRows,
				RowBase:  33,
				Cols:     [MaxCols][]int64{0: c0, 1: c1, 2: c2},
			}
			if sk == SinkFilterBitmask {
				in.OutBitmask = make([]uint64, max((nRows+63)>>6, 1))
			}
			if sk == SinkFilterIndices {
				in.OutIndices = make([]uint32, max(nRows, 1))
			}
			runAVX2EmuCheck(t, "mul-fast", codeFast, &vp.Program, &in, EvalResult{})
			runAVX2EmuCheck(t, "mul-null-clean", codeNull, &vp.Program, &in, EvalResult{})

			in.ColNulls[0] = makeSparseNulls(rng, nRows, 20)
			in.ColNulls[1] = makeSparseNulls(rng, nRows, 15)
			in.ColNulls[2] = makeSparseNulls(rng, nRows, 10)
			runAVX2EmuCheck(t, "mul-null-sparse", codeNull, &vp.Program, &in, EvalResult{})
		}
	}

	// Aliasing test: x * x with SinkSumI64.
	vpSq := mustBuildVP(t, 1, func(b *Builder) (SinkKind, int32, int32) {
		c0 := b.Col(0)
		return SinkSumI64, -1, b.Binary(OpMul, c0, c0)
	})
	codeSq, err := vpSq.EmitAMD64AVX2()
	if err != nil {
		t.Fatalf("sq EmitAMD64AVX2: %v", err)
	}
	codeSqN, err := vpSq.EmitAMD64AVX2Nullable()
	if err != nil {
		t.Fatalf("sq EmitAMD64AVX2Nullable: %v", err)
	}
	inSq := EvalInput{RowCount: len(edges), Cols: [MaxCols][]int64{0: edges}}
	runAVX2EmuCheck(t, "mul-sq-fast", codeSq, &vpSq.Program, &inSq, EvalResult{})
	inSq.ColNulls[0] = makeSparseNulls(rng, len(edges), 30)
	runAVX2EmuCheck(t, "mul-sq-null", codeSqN, &vpSq.Program, &inSq, EvalResult{})

	// MultiAgg AVX2: price * qty - discount with [COUNT, SUM, MIN, MAX].
	vpMA := mustBuildVP(t, 3, func(b *Builder) (SinkKind, int32, int32) {
		net := b.Binary(OpSub, b.Binary(OpMul, b.Col(0), b.Col(1)), b.Col(2))
		b.AddAgg(AggCount, -1)
		b.AddAgg(AggSumI64, net)
		b.AddAgg(AggMinI64, net)
		b.AddAgg(AggMaxI64, net)
		return SinkMultiAgg, -1, -1
	})
	codeMA, err := vpMA.EmitAMD64MultiAggAVX2()
	if err != nil {
		t.Fatalf("mul EmitAMD64MultiAggAVX2: %v", err)
	}
	for _, nRows := range []int{0, 1, 3, 4, 5, 11, 25} {
		c0 := make([]int64, nRows)
		c1 := make([]int64, nRows)
		c2 := make([]int64, nRows)
		for r := range nRows {
			c0[r] = edges[r%len(edges)]
			c1[r] = edges[(r*3+1)%len(edges)]
			c2[r] = edges[(r*5+2)%len(edges)]
		}
		inMA := EvalInput{RowCount: nRows, Cols: [MaxCols][]int64{0: c0, 1: c1, 2: c2}}
		runAVX2EmuCheck(t, "mul-multiagg", codeMA, &vpMA.Program, &inMA, EvalResult{})
	}
}

func TestAMD64SOTAIntInBitset64(t *testing.T) {
	cases := []struct {
		name string
		base int64
		mask uint64
	}{
		{"status_small", 0, (1 << 1) | (1 << 3) | (1 << 5) | (1 << 63)},
		{"neg_base", -100, (1 << 0) | (1 << 10) | (1 << 63)},
		{"all_ones", 10, ^uint64(0)},
		{"empty_mask", 0, 0},
		{"bit0_only", 42, 1},
		{"bit63_only", -63, 1 << 63},
		{"wrap_max", math.MaxInt64 - 10, (1 << 0) | (1 << 10) | (1 << 11) | (1 << 20)},
		{"wrap_min", math.MinInt64, (1 << 0) | (1 << 1) | (1 << 63)},
	}
	vals := []int64{
		math.MinInt64, math.MinInt64 + 1, math.MinInt64 + 63, math.MinInt64 + 64,
		-101, -100, -90, -64, -63, -37, -1, 0, 1, 2, 3, 4, 5, 9, 10, 42, 43, 62, 63, 64, 65, 73, 74,
		math.MaxInt64 - 11, math.MaxInt64 - 10, math.MaxInt64 - 1, math.MaxInt64,
	}
	rng := rand.New(rand.NewPCG(0x5303, 0x3003))

	for _, tc := range cases {
		for _, sk := range []SinkKind{SinkCount, SinkSumI64, SinkFilterBitmask, SinkFilterIndices} {
			vp := mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
				filt := b.InBitset64(b.Col(0), tc.base, tc.mask)
				if sk == SinkSumI64 {
					return sk, filt, b.Col(1)
				}
				return sk, filt, -1
			})
			codeFast, err := vp.EmitAMD64AVX2()
			if err != nil {
				t.Fatalf("%s sink=%v EmitAMD64AVX2: %v", tc.name, sk, err)
			}
			codeNull, err := vp.EmitAMD64AVX2Nullable()
			if err != nil {
				t.Fatalf("%s sink=%v EmitAMD64AVX2Nullable: %v", tc.name, sk, err)
			}
			for _, nRows := range []int{0, 1, 2, 3, 4, 5, 7, 16, len(vals)} {
				c1 := make([]int64, nRows)
				for r := range nRows {
					c1[r] = int64(r*13 - 50)
				}
				in := EvalInput{
					RowCount: nRows,
					RowBase:  7,
					Cols:     [MaxCols][]int64{0: vals[:nRows], 1: c1},
				}
				if sk == SinkFilterBitmask {
					in.OutBitmask = make([]uint64, max((nRows+63)>>6, 1))
				}
				if sk == SinkFilterIndices {
					in.OutIndices = make([]uint32, max(nRows, 1))
				}
				runAVX2EmuCheck(t, tc.name+"-fast", codeFast, &vp.Program, &in, EvalResult{})
				runAVX2EmuCheck(t, tc.name+"-null-clean", codeNull, &vp.Program, &in, EvalResult{})

				in.ColNulls[0] = makeSparseNulls(rng, nRows, 30)
				in.ColNulls[1] = makeSparseNulls(rng, nRows, 20)
				runAVX2EmuCheck(t, tc.name+"-null-sparse", codeNull, &vp.Program, &in, EvalResult{})
			}
		}
	}

	// Verify OpInBitset64 combined with OpNot and OpAnd works properly with -1/0 mask convention.
	vpComb := mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
		inA := b.InBitset64(b.Col(0), 0, 0b10101010)
		inB := b.Unary(OpNot, b.InBitset64(b.Col(1), -5, 0b00010011))
		return SinkFilterIndices, b.Binary(OpAnd, inA, inB), -1
	})
	codeComb, err := vpComb.EmitAMD64AVX2()
	if err != nil {
		t.Fatalf("comb EmitAMD64AVX2: %v", err)
	}
	codeCombN, err := vpComb.EmitAMD64AVX2Nullable()
	if err != nil {
		t.Fatalf("comb EmitAMD64AVX2Nullable: %v", err)
	}
	c0 := make([]int64, 65)
	c1 := make([]int64, 65)
	for r := range 65 {
		c0[r] = int64(r%12 - 2)
		c1[r] = int64(r%10 - 6)
	}
	inC := EvalInput{RowCount: 65, Cols: [MaxCols][]int64{0: c0, 1: c1}, OutIndices: make([]uint32, 65)}
	runAVX2EmuCheck(t, "bitset-comb-fast", codeComb, &vpComb.Program, &inC, EvalResult{})
	inC.ColNulls[0] = makeSparseNulls(rng, 65, 25)
	inC.ColNulls[1] = makeSparseNulls(rng, 65, 25)
	runAVX2EmuCheck(t, "bitset-comb-null", codeCombN, &vpComb.Program, &inC, EvalResult{})
}

func TestAMD64SOTAIntDivModConstExact(t *testing.T) {
	divisors := []int64{
		1, -1, 2, -2, 3, -3, 5, -5, 7, -7, 8, -8, 10, -10, 13, -13,
		64, -64, 100, -100, 86400, -86400,
		1_000_000_007, -1_000_000_007,
		(1 << 31) - 1, -((1 << 31) - 1),
		1 << 40, -(1 << 40),
		math.MaxInt64, math.MinInt64 + 1, math.MinInt64,
	}
	baseVals := []int64{
		math.MinInt64, math.MinInt64 + 1, math.MinInt64 + 2,
		math.MaxInt64, math.MaxInt64 - 1, math.MaxInt64 - 2,
		-1, 0, 1, 2, -2, 7, -7, 86400, -86400, 86399, -86399, 86401, -86401,
		1 << 31, -(1 << 31), 1 << 32, -(1 << 32), 1 << 50, -(1 << 50), 1 << 62, -(1 << 62),
	}
	rng := rand.New(rand.NewPCG(0x5304, 0x4004))

	for _, d := range divisors {
		md := ComputeMagicDiv64(d)
		vals := make([]int64, 0, len(baseVals)+16)
		vals = append(vals, baseVals...)
		for _, v := range []int64{d, -d, d - 1, d + 1, -d - 1, -d + 1} {
			vals = append(vals, v)
		}
		for range 10 {
			vals = append(vals, int64(rng.Uint64()))
		}
		// Spot-check magicdiv.go matches Go division for all test values (except MinInt64/-1 wrap).
		for _, x := range vals {
			wantQ := -x
			if d != -1 {
				wantQ = x / d
			}
			if gotQ := md.Eval(x); gotQ != wantQ {
				t.Fatalf("magicdiv mismatch x=%d d=%d got=%d want=%d", x, d, gotQ, wantQ)
			}
		}

		for _, op := range []Op{OpDivConst, OpModConst} {
			// Value sink (SinkSumI64)
			vpSum := mustBuildVP(t, 1, func(b *Builder) (SinkKind, int32, int32) {
				res := b.Emit(Node{Op: op, A: b.Col(0), B: -1, Imm: d})
				return SinkSumI64, -1, res
			})
			codeSumF, err := vpSum.EmitAMD64AVX2()
			if err != nil {
				t.Fatalf("op=%v d=%d sum EmitAMD64AVX2: %v", op, d, err)
			}
			codeSumN, err := vpSum.EmitAMD64AVX2Nullable()
			if err != nil {
				t.Fatalf("op=%v d=%d sum EmitAMD64AVX2Nullable: %v", op, d, err)
			}
			for _, nRows := range []int{0, 1, 2, 3, 4, 5, 7, len(vals)} {
				in := EvalInput{RowCount: nRows, Cols: [MaxCols][]int64{0: vals[:nRows]}}
				runAVX2EmuCheck(t, "divmod-sum-fast", codeSumF, &vpSum.Program, &in, EvalResult{})
				runAVX2EmuCheck(t, "divmod-sum-null-clean", codeSumN, &vpSum.Program, &in, EvalResult{})
				in.ColNulls[0] = makeSparseNulls(rng, nRows, 25)
				runAVX2EmuCheck(t, "divmod-sum-null-sparse", codeSumN, &vpSum.Program, &in, EvalResult{})
			}

			// Filter sink (SinkFilterIndices) — exercises tail rCnt spill/reload too!
			vpFilt := mustBuildVP(t, 1, func(b *Builder) (SinkKind, int32, int32) {
				res := b.Emit(Node{Op: op, A: b.Col(0), B: -1, Imm: d})
				return SinkFilterIndices, b.Binary(OpGe, res, b.ConstI64(0)), -1
			})
			codeFiltF, err := vpFilt.EmitAMD64AVX2()
			if err != nil {
				t.Fatalf("op=%v d=%d filt EmitAMD64AVX2: %v", op, d, err)
			}
			codeFiltN, err := vpFilt.EmitAMD64AVX2Nullable()
			if err != nil {
				t.Fatalf("op=%v d=%d filt EmitAMD64AVX2Nullable: %v", op, d, err)
			}
			inF := EvalInput{
				RowCount:   len(vals),
				RowBase:    55,
				Cols:       [MaxCols][]int64{0: vals},
				OutIndices: make([]uint32, len(vals)),
			}
			runAVX2EmuCheck(t, "divmod-filt-fast", codeFiltF, &vpFilt.Program, &inF, EvalResult{})
			inF.ColNulls[0] = makeSparseNulls(rng, len(vals), 20)
			runAVX2EmuCheck(t, "divmod-filt-null", codeFiltN, &vpFilt.Program, &inF, EvalResult{})
		}
	}

	// Verify defensive rejection on d == 0.
	raw := VerifiedProgram{
		Program: Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), {Op: OpDivConst, A: 0, B: -1, Imm: 0}},
			FilterNode: -1,
			ValueNode:  1,
			Sink:       SinkSumI64,
		},
	}
	if _, err := raw.EmitAMD64AVX2(); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("expected ErrUnsupported for d==0 in EmitAMD64AVX2, got %v", err)
	}
	if _, err := raw.EmitAMD64AVX2Nullable(); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("expected ErrUnsupported for d==0 in EmitAMD64AVX2Nullable, got %v", err)
	}
}

func TestAMD64SOTAIntRealQueriesAndFuzz(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x5305, 0x5005))

	// Query 1: SUM(price * qty - discount) WHERE status IN (1,3,5,7,9) AND (ts % 7) == 0
	// Note: tests all 4 deliverables together in one pipeline!
	const n = 129
	price := make([]int64, n)
	qty := make([]int64, n)
	discount := make([]int64, n)
	status := make([]int64, n)
	ts := make([]int64, n)
	for r := range n {
		price[r] = int64(rng.IntN(100000) - 50000)
		qty[r] = int64(rng.IntN(200) - 100)
		discount[r] = int64(rng.IntN(5000))
		status[r] = int64(rng.IntN(12) - 1)
		ts[r] = int64(rng.Int64N(1_000_000_000)) - 500_000_000
	}
	vpQ := mustBuildVP(t, 5, func(b *Builder) (SinkKind, int32, int32) {
		net := b.Binary(OpSub, b.Binary(OpMul, b.Col(0), b.Col(1)), b.Col(2))
		st := b.InBitset64(b.Col(3), 0, (1<<1)|(1<<3)|(1<<5)|(1<<7)|(1<<9))
		wk := b.Binary(OpEq, b.Emit(Node{Op: OpModConst, A: b.Col(4), B: -1, Imm: 7}), b.ConstI64(0))
		return SinkSumI64, b.Binary(OpAnd, st, wk), net
	})
	inQ := EvalInput{
		RowCount: n,
		Cols:     [MaxCols][]int64{0: price, 1: qty, 2: discount, 3: status, 4: ts},
	}
	if code, err := vpQ.EmitAMD64AVX2(); err == nil {
		runAVX2EmuCheck(t, "real-query-fast", code, &vpQ.Program, &inQ, EvalResult{})
	} else if !errors.Is(err, ErrUnsupported) {
		t.Fatalf("real-query EmitAMD64AVX2 unexpected error: %v", err)
	}
	if codeN, err := vpQ.EmitAMD64AVX2Nullable(); err == nil {
		inQN := inQ
		inQN.ColNulls[0] = makeSparseNulls(rng, n, 10)
		inQN.ColNulls[3] = makeSparseNulls(rng, n, 20)
		inQN.ColNulls[4] = makeSparseNulls(rng, n, 15)
		runAVX2EmuCheck(t, "real-query-null", codeN, &vpQ.Program, &inQN, EvalResult{})
	} else if !errors.Is(err, ErrUnsupported) {
		t.Fatalf("real-query EmitAMD64AVX2Nullable unexpected error: %v", err)
	}

	// Query 2: COUNT(*) WHERE (ts / 86400) > 100 AND status IN (...)
	vpDay := mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
		day := b.Binary(OpGt, b.Emit(Node{Op: OpDivConst, A: b.Col(0), B: -1, Imm: 86400}), b.ConstI64(100))
		st := b.InBitset64(b.Col(1), 0, (1<<1)|(1<<3)|(1<<5)|(1<<7)|(1<<9))
		return SinkCount, b.Binary(OpAnd, day, st), -1
	})
	inD := EvalInput{RowCount: n, Cols: [MaxCols][]int64{0: ts, 1: status}}
	codeDayF, err := vpDay.EmitAMD64AVX2()
	if err != nil {
		t.Fatalf("day query EmitAMD64AVX2: %v", err)
	}
	runAVX2EmuCheck(t, "day-query-fast", codeDayF, &vpDay.Program, &inD, EvalResult{})
	if codeDayN, err := vpDay.EmitAMD64AVX2Nullable(); err == nil {
		inD.ColNulls[0] = makeSparseNulls(rng, n, 20)
		inD.ColNulls[1] = makeSparseNulls(rng, n, 20)
		runAVX2EmuCheck(t, "day-query-null", codeDayN, &vpDay.Program, &inD, EvalResult{})
	} else if !errors.Is(err, ErrUnsupported) {
		t.Fatalf("day query EmitAMD64AVX2Nullable unexpected error: %v", err)
	}

	// Standalone nullable (ts / 86400) > 100 must fit comfortably in YMM0..YMM7.
	vpDayOnly := mustBuildVP(t, 1, func(b *Builder) (SinkKind, int32, int32) {
		return SinkCount, b.Binary(OpGt, b.Emit(Node{Op: OpDivConst, A: b.Col(0), B: -1, Imm: 86400}), b.ConstI64(100)), -1
	})
	codeDayOnlyN, err := vpDayOnly.EmitAMD64AVX2Nullable()
	if err != nil {
		t.Fatalf("day-only EmitAMD64AVX2Nullable: %v", err)
	}
	inDO := EvalInput{RowCount: n, Cols: [MaxCols][]int64{0: ts}, ColNulls: [MaxCols][]uint64{0: makeSparseNulls(rng, n, 20)}}
	runAVX2EmuCheck(t, "day-only-null", codeDayOnlyN, &vpDayOnly.Program, &inDO, EvalResult{})

	// MultiAgg AVX2 with OpInBitset64 filter and OpModConst value.
	vpMAB := mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
		st := b.InBitset64(b.Col(0), 0, (1<<1)|(1<<3)|(1<<5)|(1<<7)|(1<<9))
		rem := b.Emit(Node{Op: OpModConst, A: b.Col(1), B: -1, Imm: 7})
		b.AddAgg(AggCount, -1)
		b.AddAgg(AggSumI64, rem)
		return SinkMultiAgg, st, -1
	})
	codeMAB, err := vpMAB.EmitAMD64MultiAggAVX2()
	if err != nil {
		t.Fatalf("multiagg mod+bitset EmitAMD64MultiAggAVX2: %v", err)
	}
	inMAB := EvalInput{RowCount: n, Cols: [MaxCols][]int64{0: status, 1: ts}}
	runAVX2EmuCheck(t, "multiagg-mod-bitset", codeMAB, &vpMAB.Program, &inMAB, EvalResult{})

	// Differential fuzz loop scaled under -race.
	iters := scaleRaceIters(1000)
	fuzzDivs := []int64{-86400, -100, -7, -3, -2, -1, 1, 2, 3, 7, 10, 100, 86400, math.MaxInt64, math.MinInt64}
	sinks := []SinkKind{SinkCount, SinkSumI64, SinkFilterBitmask, SinkFilterIndices, SinkMinMaxSumCount}

	for iter := range iters {
		var b Builder
		b.Reset(3)
		c0 := b.Col(0)
		c1 := b.Col(1)

		var val int32
		switch rng.IntN(4) {
		case 0:
			val = b.Binary(OpMul, c0, c1)
		case 1:
			d := fuzzDivs[rng.IntN(len(fuzzDivs))]
			val = b.Emit(Node{Op: OpDivConst, A: c0, B: -1, Imm: d})
		case 2:
			d := fuzzDivs[rng.IntN(len(fuzzDivs))]
			val = b.Emit(Node{Op: OpModConst, A: c0, B: -1, Imm: d})
		case 3:
			val = b.Binary(OpSub, b.Binary(OpMul, c0, c1), b.Col(2))
		}

		var filt int32 = -1
		switch rng.IntN(4) {
		case 0:
			filt = -1
		case 1:
			base := int64(rng.IntN(20) - 10)
			filt = b.InBitset64(c0, base, rng.Uint64())
		case 2:
			d := fuzzDivs[rng.IntN(len(fuzzDivs))]
			filt = b.Binary(OpEq, b.Emit(Node{Op: OpModConst, A: c1, B: -1, Imm: d}), b.ConstI64(0))
		case 3:
			filt = b.Binary(OpGt, val, b.ConstI64(int64(rng.IntN(100)-50)))
		}

		sk := sinks[rng.IntN(len(sinks))]
		if sk == SinkCount || sk == SinkFilterBitmask || sk == SinkFilterIndices {
			val = -1
		} else if val < 0 {
			val = c0
		}
		p, err := b.Program(sk, filt, val)
		if err != nil {
			t.Fatalf("fuzz iter=%d Program: %v", iter, err)
		}
		vp, err := VerifyIR(&p)
		if err != nil {
			t.Fatalf("fuzz iter=%d VerifyIR: %v", iter, err)
		}

		nRows := rng.IntN(33)
		cols := [MaxCols][]int64{
			0: make([]int64, nRows),
			1: make([]int64, nRows),
			2: make([]int64, nRows),
		}
		for r := range nRows {
			switch rng.IntN(10) {
			case 0:
				cols[0][r] = math.MinInt64
			case 1:
				cols[0][r] = math.MaxInt64
			case 2:
				cols[0][r] = -1
			default:
				cols[0][r] = int64(rng.Uint64())
			}
			cols[1][r] = int64(rng.Uint64())
			cols[2][r] = int64(rng.Uint64())
		}
		in := EvalInput{RowCount: nRows, RowBase: rng.IntN(1000), Cols: cols}
		if sk == SinkFilterBitmask {
			in.OutBitmask = make([]uint64, max((nRows+63)>>6, 1))
		}
		if sk == SinkFilterIndices {
			in.OutIndices = make([]uint32, max(nRows, 1))
		}

		if code, err := vp.EmitAMD64AVX2(); err == nil {
			runAVX2EmuCheck(t, "fuzz-fast", code, &vp.Program, &in, EvalResult{})
		} else if !errors.Is(err, ErrUnsupported) {
			t.Fatalf("fuzz iter=%d EmitAMD64AVX2: %v", iter, err)
		}

		if codeN, err := vp.EmitAMD64AVX2Nullable(); err == nil {
			inN := in
			inN.ColNulls[0] = makeSparseNulls(rng, nRows, rng.IntN(40))
			inN.ColNulls[1] = makeSparseNulls(rng, nRows, rng.IntN(40))
			inN.ColNulls[2] = makeSparseNulls(rng, nRows, rng.IntN(40))
			runAVX2EmuCheck(t, "fuzz-null", codeN, &vp.Program, &inN, EvalResult{})
		} else if !errors.Is(err, ErrUnsupported) {
			t.Fatalf("fuzz iter=%d EmitAMD64AVX2Nullable: %v", iter, err)
		}
	}
}
