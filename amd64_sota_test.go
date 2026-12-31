package exprjit

import (
	"bytes"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func mustBuildVP(t *testing.T, numCols int, build func(*Builder) (SinkKind, int32, int32)) *VerifiedProgram {
	t.Helper()
	var b Builder
	b.Reset(numCols)
	sink, filt, val := build(&b)
	p, err := b.Program(sink, filt, val)
	if err != nil {
		t.Fatalf("Builder.Program: %v", err)
	}
	vp, err := VerifyIR(&p)
	if err != nil {
		t.Fatalf("VerifyIR: %v", err)
	}
	return vp
}

func TestAMD64SOTAVerifierNegative(t *testing.T) {
	wrapAVX := func(body ...byte) []byte {
		out := append([]byte{}, body...)
		return append(out, x64VZeroUpperB0, x64VZeroUpperB1, x64VZeroUpperB2, 0xC3)
	}
	mustReject := func(name string, verify func([]byte) error, code []byte) {
		t.Helper()
		err := verify(code)
		if !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("%s: expected ErrVerifyRejected, got %v (bytes=%x)", name, err, code)
		}
	}

	// Valid VPANDN ymm1, ymm2, ymm3
	{
		var a x64Asm
		a.vpandn(1, 2, 3)
		a.vzeroupper()
		a.emit(0xC3)
		if err := VerifyAMD64Code(a.b); err != nil {
			t.Fatalf("valid VPANDN rejected: %v", err)
		}
	}
	// VPANDN with YMM8..YMM15 is now permitted (callee-saved regs preserved by callJITCode).
	for _, tc := range []struct {
		name      string
		d, vn, rm uint8
	}{
		{"vpandn_dst_ymm8", 8, 1, 2},
		{"vpandn_vvvv_ymm8", 1, 8, 2},
		{"vpandn_rm_ymm8", 1, 2, 8},
		{"vpandn_all_ymm15", 15, 14, 13},
	} {
		var a x64Asm
		a.vex3(vexMap0F, 0, tc.vn, 1, vexPP66, tc.d, 0, tc.rm)
		a.emit(0xDF, modrm(3, tc.d, tc.rm))
		a.vzeroupper()
		a.emit(0xC3)
		if err := VerifyAMD64Code(a.b); err != nil {
			t.Fatalf("%s unexpectedly rejected: %v", tc.name, err)
		}
	}

	// Valid VPSLLQ ymm2, ymm3, 17
	{
		var a x64Asm
		a.vpsllqImm(2, 3, 17)
		a.vzeroupper()
		a.emit(0xC3)
		if err := VerifyAMD64Code(a.b); err != nil {
			t.Fatalf("valid VPSLLQ rejected: %v", err)
		}
	}
	// VPSLLQ invalid encodings (YMM8..15 are now allowed)
	for _, tc := range []struct {
		name         string
		dst, rm, ext uint8
		imm          uint8
	}{
		{"vpsllq_ext_0", 1, 2, 0, 3},
		{"vpsllq_ext_3", 1, 2, 3, 3},
		{"vpsllq_ext_7", 1, 2, 7, 3},
		{"vpsllq_ext_14", 1, 2, 14, 3},
		{"vpsllq_imm_64", 1, 2, 6, 64},
		{"vpsllq_imm_255", 1, 2, 6, 255},
	} {
		var a x64Asm
		a.vex3(vexMap0F, 0, tc.dst, 1, vexPP66, tc.ext, 0, tc.rm)
		a.emit(0x73, modrm(3, tc.ext, tc.rm), tc.imm)
		a.vzeroupper()
		a.emit(0xC3)
		mustReject(tc.name, VerifyAMD64Code, a.b)
	}

	// Missing VZEROUPPER after VPANDN / VPSLLQ
	{
		var a x64Asm
		a.vpandn(0, 1, 2)
		a.emit(0xC3)
		mustReject("vpandn_missing_vzeroupper", VerifyAMD64Code, a.b)
	}
	{
		var a x64Asm
		a.vpsllqImm(0, 1, 2)
		a.emit(0xC3)
		mustReject("vpsllq_missing_vzeroupper", VerifyAMD64Code, a.b)
	}
	// Truncated VPSLLQ
	mustReject("vpsllq_truncated", VerifyAMD64Code, wrapAVX(0xC4, 0xE1, 0x6D, 0x73, 0xF1))

	// PREFETCHT0 valid & negative tests in VerifyAMD64HashCode
	{
		var a x64Asm
		a.loadDisp32(x64R9, x64RDI, offHashKeysPtr)
		a.xorRR(x64R11, x64R11)
		a.prefetcht0SIB(x64R9, x64R11)
		a.emit(0xC3)
		if err := VerifyAMD64HashCode(a.b); err != nil {
			t.Fatalf("valid PREFETCHT0 rejected: %v", err)
		}
	}
	{
		var a x64Asm
		a.loadDisp32(x64R9, x64RDI, offRowCount)
		a.xorRR(x64R11, x64R11)
		a.prefetcht0SIB(x64R9, x64R11)
		a.emit(0xC3)
		mustReject("prefetcht0_untrusted_r9", VerifyAMD64HashCode, a.b)
	}
	{
		var a x64Asm
		a.loadDisp32(x64R10, x64RDI, offHashKeysPtr)
		a.xorRR(x64R11, x64R11)
		a.prefetcht0SIB(x64R10, x64R11)
		a.emit(0xC3)
		mustReject("prefetcht0_wrong_base", VerifyAMD64HashCode, a.b)
	}
	{
		var a x64Asm
		a.loadDisp32(x64R9, x64RDI, offHashKeysPtr)
		a.xorRR(x64R11, x64R11)
		a.emit(rex(0, 0, x64R11, x64R9), 0x0F, 0x18, modrm(0, 1, 4), (2<<6)|((x64R11&7)<<3)|(x64R9&7))
		a.emit(0xC3)
		mustReject("prefetcht0_wrong_scale", VerifyAMD64HashCode, a.b)
	}
	{
		var a x64Asm
		a.loadDisp32(x64R9, x64RDI, offHashKeysPtr)
		a.xorRR(x64R11, x64R11)
		a.emit(rex(0, 0, x64R11, x64R9), 0x0F, 0x18, modrm(0, 0, 4), (3<<6)|((x64R11&7)<<3)|(x64R9&7))
		a.emit(0xC3)
		mustReject("prefetcht0_wrong_ext", VerifyAMD64HashCode, a.b)
	}
	{
		var a x64Asm
		a.loadDisp32(x64R9, x64RDI, offHashKeysPtr)
		a.emit(rex(0, 0, 14, x64R9), 0x0F, 0x18, modrm(0, 1, 4), (3<<6)|((14&7)<<3)|(x64R9&7))
		a.emit(0xC3)
		mustReject("prefetcht0_forbidden_idx", VerifyAMD64HashCode, a.b)
	}
	{
		var a x64Asm
		a.movImm64(x64R9, 0x1000)
		a.xorRR(x64R11, x64R11)
		a.prefetcht0SIB(x64R9, x64R11)
		a.emit(0xC3)
		mustReject("prefetcht0_untrusted_base_in_nonhash_verifier", VerifyAMD64Code, a.b)
	}
}

func TestAMD64AVX2FoldMulConstAndShl(t *testing.T) {
	multipliers := []int64{3, 5, 10, 100, 1000, -10, 7, 15, 32}
	col := []int64{0, 1, -1, 2, -3, 42, -99, 123456, math.MinInt64, math.MaxInt64, 1 << 40, -(1 << 40), 7}
	lengths := []int{0, 1, 2, 3, 4, 5, 7, 12, len(col)}

	for _, mul := range multipliers {
		rawVP := mustBuildVP(t, 1, func(b *Builder) (SinkKind, int32, int32) {
			c0 := b.Col(0)
			k := b.ConstI64(mul)
			return SinkSumI64, -1, b.Binary(OpMul, c0, k)
		})
		optP, err := Optimize(&rawVP.Program)
		if err != nil {
			t.Fatalf("mul=%d Optimize: %v", mul, err)
		}
		optVP, err := VerifyIR(optP)
		if err != nil {
			t.Fatalf("mul=%d VerifyIR(opt): %v", mul, err)
		}
		if !optVP.EligibleForAMD64AVX2() {
			t.Fatalf("mul=%d expected EligibleForAMD64AVX2 after fold (reason=%s, nodes=%d)", mul, optVP.amd64AVX2RejectReason(), len(optVP.Program.Nodes))
		}
		code, err := optVP.EmitAMD64AVX2()
		if err != nil {
			t.Fatalf("mul=%d EmitAMD64AVX2: %v", mul, err)
		}
		for _, nRows := range lengths {
			in := EvalInput{RowCount: nRows}
			in.Cols[0] = col[:nRows]
			var got, want EvalResult
			if err := EvalInterpreted(&rawVP.Program, &in, &want); err != nil {
				t.Fatalf("mul=%d n=%d interp: %v", mul, nRows, err)
			}
			m := newEmuMem(&optVP.Program, &in, &got)
			if err := runAMD64Emu(code, m); err != nil {
				t.Fatalf("mul=%d n=%d emu: %v", mul, nRows, err)
			}
			m.syncResult(&got)
			if got.Count != want.Count || got.Sum != want.Sum {
				t.Fatalf("mul=%d n=%d mismatch: got (cnt=%d sum=%d) want (cnt=%d sum=%d)", mul, nRows, got.Count, got.Sum, want.Count, want.Sum)
			}
		}
	}

	// Direct OpShl by constant shift >= 64 (must mask & 63) on both AVX2 and AVX2Nullable.
	for _, sh := range []int64{0, 1, 7, 31, 63, 64, 65, 127, -1} {
		vp := mustBuildVP(t, 1, func(b *Builder) (SinkKind, int32, int32) {
			c0 := b.Col(0)
			s := b.ConstI64(sh)
			return SinkSumI64, -1, b.Binary(OpShl, c0, s)
		})
		code, err := vp.EmitAMD64AVX2()
		if err != nil {
			t.Fatalf("sh=%d EmitAMD64AVX2: %v", sh, err)
		}
		codeNull, err := vp.EmitAMD64AVX2Nullable()
		if err != nil {
			t.Fatalf("sh=%d EmitAMD64AVX2Nullable: %v", sh, err)
		}
		in := EvalInput{RowCount: len(col)}
		in.Cols[0] = col
		in.ColNulls[0] = []uint64{0b0000_0000_1001_0010}
		assertEmuParity(t, "shl_null", vp, codeNull, in, EvalResult{})

		inNN := EvalInput{RowCount: len(col)}
		inNN.Cols[0] = col
		assertEmuParity(t, "shl_avx2", vp, code, inNN, EvalResult{})
	}
}

func assertEmuParity(t *testing.T, label string, vp *VerifiedProgram, code []byte, in EvalInput, initRes EvalResult) {
	t.Helper()
	wantIn := cloneEvalInput(in)
	gotIn := cloneEvalInput(in)
	want := initRes
	got := initRes
	if err := EvalInterpreted(&vp.Program, &wantIn, &want); err != nil {
		t.Fatalf("%s EvalInterpreted: %v", label, err)
	}
	m := newEmuMem(&vp.Program, &gotIn, &got)
	if err := runAMD64Emu(code, m); err != nil {
		t.Fatalf("%s emu trap: %v", label, err)
	}
	m.syncResult(&got)

	if got.Count != want.Count || got.Sum != want.Sum ||
		got.HasMin != want.HasMin || (want.HasMin && (got.Min != want.Min || got.Max != want.Max)) ||
		got.HashOverflow != want.HashOverflow || got.HashGroups != want.HashGroups ||
		got.HashTouchedLen != want.HashTouchedLen {
		t.Fatalf("%s result mismatch (nRows=%d prog=%+v):\n  got:  %+v\n  want: %+v", label, in.RowCount, vp.Program, got, want)
	}
	switch vp.Program.Sink {
	case SinkFilterBitmask:
		words := (in.RowCount + 63) >> 6
		if !slices.Equal(gotIn.OutBitmask[:words], wantIn.OutBitmask[:words]) {
			t.Fatalf("%s bitmask mismatch:\n  got:  %x\n  want: %x", label, gotIn.OutBitmask[:words], wantIn.OutBitmask[:words])
		}
	case SinkFilterIndices:
		if !slices.Equal(gotIn.OutIndices[:got.Count], wantIn.OutIndices[:want.Count]) {
			t.Fatalf("%s indices mismatch:\n  got:  %v\n  want: %v", label, gotIn.OutIndices[:got.Count], wantIn.OutIndices[:want.Count])
		}
	case SinkMultiAgg:
		for ai := range vp.Program.Aggs {
			g, w := got.AggResults[ai], want.AggResults[ai]
			if g.Count != w.Count || g.HasVal != w.HasVal ||
				g.SumI64 != w.SumI64 || (w.HasVal && (g.MinI64 != w.MinI64 || g.MaxI64 != w.MaxI64)) {
				t.Fatalf("%s agg[%d] mismatch: got %+v want %+v", label, ai, g, w)
			}
		}
	case SinkHashGroupSum, SinkHashGroupMinMaxSumCount:
		if !slices.Equal(gotIn.HashCounts, wantIn.HashCounts) ||
			!slices.Equal(gotIn.HashKeys, wantIn.HashKeys) ||
			!slices.Equal(gotIn.HashSums, wantIn.HashSums) {
			t.Fatalf("%s hash table mismatch", label)
		}
		if vp.Program.HasGroupCol2 && !slices.Equal(gotIn.HashKeys2, wantIn.HashKeys2) {
			t.Fatalf("%s HashKeys2 mismatch:\n  got:  %v\n  want: %v", label, gotIn.HashKeys2, wantIn.HashKeys2)
		}
		if vp.Program.Sink == SinkHashGroupMinMaxSumCount {
			if !slices.Equal(gotIn.HashMins, wantIn.HashMins) || !slices.Equal(gotIn.HashMaxs, wantIn.HashMaxs) {
				t.Fatalf("%s HashMins/Maxs mismatch", label)
			}
		}
		nTouch := min(int(want.HashTouchedLen), len(wantIn.HashTouched))
		if !slices.Equal(gotIn.HashTouched[:nTouch], wantIn.HashTouched[:nTouch]) {
			t.Fatalf("%s HashTouched mismatch: got %v want %v", label, gotIn.HashTouched[:nTouch], wantIn.HashTouched[:nTouch])
		}
	}
}

func cloneEvalInput(in EvalInput) EvalInput {
	out := in
	for c := range MaxCols {
		if in.Cols[c] != nil {
			out.Cols[c] = slices.Clone(in.Cols[c])
		}
		if in.ColNulls[c] != nil {
			out.ColNulls[c] = slices.Clone(in.ColNulls[c])
		}
	}
	out.OutIndices = slices.Clone(in.OutIndices)
	out.OutBitmask = slices.Clone(in.OutBitmask)
	out.HashKeys = slices.Clone(in.HashKeys)
	out.HashKeys2 = slices.Clone(in.HashKeys2)
	out.HashSums = slices.Clone(in.HashSums)
	out.HashCounts = slices.Clone(in.HashCounts)
	out.HashMins = slices.Clone(in.HashMins)
	out.HashMaxs = slices.Clone(in.HashMaxs)
	out.HashTouched = slices.Clone(in.HashTouched)
	return out
}

func TestAMD64AVX2NullableParityAnd3VL(t *testing.T) {
	// Exhaustive 3x3 Kleene truth table (with dirty NULL payloads) across vector lanes + scalar tail.
	states := []struct {
		v    int64
		null bool
	}{
		{0, false}, // F
		{1, false}, // T
		{0, true},  // N (payload 0)
		{1, true},  // N (payload 1)
	}
	const totalRows = 16*2 + 3 // 35 rows: 8 vector iters + 3 tail rows
	words := (totalRows + 63) >> 6
	aCol := make([]int64, totalRows)
	bCol := make([]int64, totalRows)
	aNull := make([]uint64, words)
	bNull := make([]uint64, words)
	for r := range totalRows {
		sa := states[(r/4)%len(states)]
		sb := states[r%len(states)]
		aCol[r] = sa.v
		bCol[r] = sb.v
		if sa.null {
			aNull[r>>6] |= 1 << (uint(r) & 63)
		}
		if sb.null {
			bNull[r>>6] |= 1 << (uint(r) & 63)
		}
	}

	threeVLCases := []struct {
		name string
		vp   *VerifiedProgram
	}{
		{"and_3vl", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			z := b.ConstI64(0)
			pA := b.Binary(OpGt, b.Col(0), z)
			pB := b.Binary(OpGt, b.Col(1), z)
			return SinkCount, b.Binary(OpAnd, pA, pB), -1
		})},
		{"or_3vl", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			z := b.ConstI64(0)
			pA := b.Binary(OpGt, b.Col(0), z)
			pB := b.Binary(OpGt, b.Col(1), z)
			return SinkCount, b.Binary(OpOr, pA, pB), -1
		})},
		{"not_and_3vl", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			z := b.ConstI64(0)
			pA := b.Binary(OpGt, b.Col(0), z)
			pB := b.Binary(OpGt, b.Col(1), z)
			return SinkCount, b.Unary(OpNot, b.Binary(OpAnd, pA, pB)), -1
		})},
		{"not_or_3vl", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			z := b.ConstI64(0)
			pA := b.Binary(OpGt, b.Col(0), z)
			pB := b.Binary(OpGt, b.Col(1), z)
			return SinkCount, b.Unary(OpNot, b.Binary(OpOr, pA, pB)), -1
		})},
		{"is_null", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			return SinkCount, b.Unary(OpIsNull, b.Col(0)), -1
		})},
		{"is_not_null", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			return SinkCount, b.Unary(OpIsNotNull, b.Col(0)), -1
		})},
		{"is_null_or", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			z := b.ConstI64(0)
			pA := b.Binary(OpGt, b.Col(0), z)
			pB := b.Binary(OpGt, b.Col(1), z)
			return SinkCount, b.Unary(OpIsNull, b.Binary(OpOr, pA, pB)), -1
		})},
		{"is_distinct_from", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			return SinkCount, b.Binary(OpIsDistinctFrom, b.Col(0), b.Col(1)), -1
		})},
		{"is_distinct_from_const", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			return SinkCount, b.Binary(OpIsDistinctFrom, b.Col(0), b.ConstI64(0)), -1
		})},
		{"coalesce_sum", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			return SinkSumI64, -1, b.Binary(OpCoalesce, b.Col(0), b.Col(1))
		})},
		{"coalesce_const_sum", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			return SinkSumI64, -1, b.Binary(OpCoalesce, b.Col(0), b.ConstI64(99))
		})},
		{"select_sum", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			c0 := b.Col(0)
			c1 := b.Col(1)
			cond := b.Binary(OpGt, c0, b.ConstI64(0))
			return SinkSumI64, -1, b.Ternary(OpSelect, cond, c0, c1)
		})},
		{"select_const_sum", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			c0 := b.Col(0)
			cond := b.Binary(OpEq, c0, b.ConstI64(1))
			return SinkSumI64, -1, b.Ternary(OpSelect, cond, b.ConstI64(10), b.ConstI64(-5))
		})},
	}

	for _, tc := range threeVLCases {
		code, err := tc.vp.EmitAMD64AVX2Nullable()
		if err != nil {
			t.Fatalf("%s EmitAMD64AVX2Nullable: %v", tc.name, err)
		}
		for _, nullMode := range []string{"both", "a_only", "b_only", "none"} {
			in := EvalInput{RowCount: totalRows}
			in.Cols[0] = aCol
			in.Cols[1] = bCol
			if nullMode == "both" || nullMode == "a_only" {
				in.ColNulls[0] = aNull
			}
			if nullMode == "both" || nullMode == "b_only" {
				in.ColNulls[1] = bNull
			}
			assertEmuParity(t, tc.name+"_"+nullMode, tc.vp, code, in, EvalResult{})
		}
	}

	// All 5 sinks across 0%, 10%, 50%, 100% NULL rates and odd/even lengths.
	rng := rand.New(rand.NewPCG(4242, 9999))
	const maxRows = 257
	c0 := make([]int64, maxRows)
	c1 := make([]int64, maxRows)
	for r := range maxRows {
		c0[r] = rng.Int64N(200) - 100
		c1[r] = rng.Int64N(200) - 100
	}
	nullRates := []int{0, 10, 50, 100}
	lengths := []int{0, 1, 2, 3, 4, 5, 7, 8, 63, 64, 65, 127, 128, 129, 257}

	sinks := []SinkKind{SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterBitmask, SinkFilterIndices}
	for _, sk := range sinks {
		for _, filtered := range []bool{false, true} {
			vp := mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
				v0 := b.Col(0)
				filt := int32(-1)
				if filtered {
					filt = b.Binary(OpGt, b.Col(1), b.ParamI64(0))
				}
				if sk == SinkCount || sk == SinkFilterBitmask || sk == SinkFilterIndices {
					return sk, filt, -1
				}
				return sk, filt, v0
			})
			code, err := vp.EmitAMD64AVX2Nullable()
			if err != nil {
				t.Fatalf("sink=%v filtered=%v EmitAMD64AVX2Nullable: %v", sk, filtered, err)
			}
			for _, rate := range nullRates {
				n0 := make([]uint64, (maxRows+63)>>6)
				n1 := make([]uint64, (maxRows+63)>>6)
				for r := range maxRows {
					if rng.IntN(100) < rate {
						n0[r>>6] |= 1 << (uint(r) & 63)
					}
					if rng.IntN(100) < rate {
						n1[r>>6] |= 1 << (uint(r) & 63)
					}
				}
				for _, nRows := range lengths {
					in := EvalInput{RowCount: nRows, RowBase: 17}
					in.Cols[0] = c0[:nRows]
					in.Cols[1] = c1[:nRows]
					in.ParamsI64[0] = -10
					if rate > 0 {
						in.ColNulls[0] = n0
						in.ColNulls[1] = n1
					}
					if sk == SinkFilterBitmask {
						in.OutBitmask = make([]uint64, max((nRows+63)>>6, 1))
					}
					if sk == SinkFilterIndices {
						in.OutIndices = make([]uint32, max(nRows, 1))
					}
					initRes := EvalResult{}
					if sk == SinkSumI64 || sk == SinkMinMaxSumCount {
						initRes.Count = 2
						initRes.Sum = 100
						if sk == SinkMinMaxSumCount && nRows%2 == 1 {
							initRes.HasMin = true
							initRes.Min = -5
							initRes.Max = 5
						}
					}
					assertEmuParity(t, "null_sink", vp, code, in, initRes)
				}
			}
		}
	}

	// Rejection tests: unsupported op (OpHashMix64), unsupported sink (SinkHashGroupSum), register exhaustion.
	{
		vp := mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			return SinkSumI64, -1, b.Unary(OpHashMix64, b.Col(0))
		})
		if _, err := vp.EmitAMD64AVX2Nullable(); !errors.Is(err, ErrUnsupported) || err.Error() == ErrUnsupported.Error() {
			t.Fatalf("expected descriptive ErrUnsupported for OpHashMix64, got %v", err)
		}
	}
	// OpMul is now natively supported in EmitAMD64AVX2Nullable.
	{
		vp := mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			return SinkSumI64, -1, b.Binary(OpMul, b.Col(0), b.Col(1))
		})
		if _, err := vp.EmitAMD64AVX2Nullable(); err != nil {
			t.Fatalf("expected OpMul to succeed in EmitAMD64AVX2Nullable, got %v", err)
		}
	}
	{
		vp := mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			b.SetGroup(1, 0)
			return SinkHashGroupSum, -1, b.Col(0)
		})
		if _, err := vp.EmitAMD64AVX2Nullable(); !errors.Is(err, ErrUnsupported) || err.Error() == ErrUnsupported.Error() {
			t.Fatalf("expected descriptive ErrUnsupported for SinkHashGroupSum, got %v", err)
		}
	}
	{
		vp := mustBuildVP(t, 12, func(b *Builder) (SinkKind, int32, int32) {
			var cols [12]int32
			for i := range cols {
				cols[i] = b.Col(uint8(i))
			}
			// Keep all 12 nullable columns (24 live value+null YMMs) simultaneously live before combining.
			var p [6]int32
			for i := range 6 {
				p[i] = b.Binary(OpAdd, cols[2*i], cols[2*i+1])
			}
			s0 := b.Binary(OpAdd, p[0], p[1])
			s1 := b.Binary(OpAdd, p[2], p[3])
			s2 := b.Binary(OpAdd, p[4], p[5])
			return SinkSumI64, -1, b.Binary(OpAdd, b.Binary(OpAdd, s0, s1), s2)
		})
		if _, err := vp.EmitAMD64AVX2Nullable(); !errors.Is(err, ErrUnsupported) || err.Error() == ErrUnsupported.Error() {
			t.Fatalf("expected descriptive ErrUnsupported for register exhaustion, got %v", err)
		}
	}
}

func TestAMD64MultiAggAVX2Parity(t *testing.T) {
	rng := rand.New(rand.NewPCG(9001, 1234))
	const maxRows = 135
	c0 := make([]int64, maxRows)
	c1 := make([]int64, maxRows)
	for r := range maxRows {
		if r%19 == 0 {
			c0[r] = math.MinInt64 / 1024
		} else if r%23 == 0 {
			c0[r] = math.MaxInt64 / 1024
		} else {
			c0[r] = rng.Int64N(1000) - 500
		}
		c1[r] = rng.Int64N(100) - 50
	}
	lengths := []int{0, 1, 2, 3, 4, 5, 7, 63, 64, 65, 130, maxRows}

	cases := []struct {
		name string
		vp   *VerifiedProgram
	}{
		{"count_sum_min_max_unfiltered", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			v := b.Col(0)
			b.AddAgg(AggCount, -1)
			b.AddAgg(AggSumI64, v)
			b.AddAgg(AggMinI64, v)
			b.AddAgg(AggMaxI64, v)
			return SinkMultiAgg, -1, -1
		})},
		{"count_sum_min_max_filtered", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			v := b.Col(0)
			f := b.Binary(OpGt, b.Col(1), b.ParamI64(0))
			b.AddAgg(AggCount, -1)
			b.AddAgg(AggSumI64, v)
			b.AddAgg(AggMinI64, v)
			b.AddAgg(AggMaxI64, v)
			return SinkMultiAgg, f, -1
		})},
		{"sum_two_exprs_shl_filtered", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			v := b.Col(0)
			s := b.Binary(OpShl, v, b.ConstI64(2))
			f := b.Binary(OpGe, b.Col(1), b.ConstI64(0))
			b.AddAgg(AggSumI64, v)
			b.AddAgg(AggSumI64, s)
			b.AddAgg(AggCount, v)
			return SinkMultiAgg, f, -1
		})},
		{"min_max_none_match", mustBuildVP(t, 2, func(b *Builder) (SinkKind, int32, int32) {
			v := b.Col(0)
			f := b.Binary(OpGt, b.Col(1), b.ConstI64(99999))
			b.AddAgg(AggMinI64, v)
			b.AddAgg(AggMaxI64, v)
			b.AddAgg(AggSumI64, v)
			b.AddAgg(AggCount, -1)
			return SinkMultiAgg, f, -1
		})},
	}
	for _, tc := range cases {
		code, err := tc.vp.EmitAMD64MultiAggAVX2()
		if err != nil {
			t.Fatalf("%s EmitAMD64MultiAggAVX2: %v", tc.name, err)
		}
		for _, nRows := range lengths {
			in := EvalInput{RowCount: nRows}
			in.Cols[0] = c0[:nRows]
			in.Cols[1] = c1[:nRows]
			in.ParamsI64[0] = -15
			initRes := EvalResult{}
			if nRows == 65 {
				initRes.Count = 3
				for ai, agg := range tc.vp.Program.Aggs {
					switch agg.Op {
					case AggCount:
						initRes.AggResults[ai] = AggResult{Count: 3}
					case AggSumI64:
						initRes.AggResults[ai] = AggResult{Count: 3, SumI64: 77, HasVal: true}
					case AggMinI64:
						initRes.AggResults[ai] = AggResult{Count: 3, MinI64: -9999999999, HasVal: true}
					case AggMaxI64:
						initRes.AggResults[ai] = AggResult{Count: 3, MaxI64: 9999999999, HasVal: true}
					}
				}
			}
			assertEmuParity(t, tc.name, tc.vp, code, in, initRes)
		}
	}

	// Reject > 4 aggs and FP multi-agg with descriptive ErrUnsupported.
	{
		vp := mustBuildVP(t, 1, func(b *Builder) (SinkKind, int32, int32) {
			v := b.Col(0)
			b.AddAgg(AggCount, -1)
			b.AddAgg(AggSumI64, v)
			b.AddAgg(AggMinI64, v)
			b.AddAgg(AggMaxI64, v)
			b.AddAgg(AggCount, v)
			return SinkMultiAgg, -1, -1
		})
		if _, err := vp.EmitAMD64MultiAggAVX2(); !errors.Is(err, ErrUnsupported) || err.Error() == ErrUnsupported.Error() {
			t.Fatalf("expected descriptive ErrUnsupported for 5 aggs, got %v", err)
		}
	}
	{
		vp := mustBuildVP(t, 1, func(b *Builder) (SinkKind, int32, int32) {
			v := b.F64Col(0)
			b.AddAgg(AggSumF64, v)
			return SinkMultiAgg, -1, -1
		})
		if _, err := vp.EmitAMD64MultiAggAVX2(); !errors.Is(err, ErrUnsupported) || err.Error() == ErrUnsupported.Error() {
			t.Fatalf("expected descriptive ErrUnsupported for FP multi-agg, got %v", err)
		}
	}
}

func TestAMD64HashGroupCol2AndPrefetch(t *testing.T) {
	// PREFETCHT0 [R9 + R11*8] = 43 0F 18 0C D9
	prefetchSeq := []byte{0x43, 0x0F, 0x18, 0x0C, 0xD9}

	k1 := []int64{1, 1, 1, 2, 2, math.MinInt64, math.MaxInt64, 0, -1, 1, 1, 2, math.MinInt64, 0, 99, 100, 101, 102}
	k2 := []int64{10, 20, 10, 10, 20, math.MaxInt64, math.MinInt64, 0, -1, 20, 30, 10, math.MaxInt64, 1, 5, 5, 5, 5}
	vals := []int64{10, 20, 30, -5, 15, 7, -8, 100, 200, 25, 35, 45, 3, -9, 1, 2, 3, 4}
	filt := []int64{1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}
	nRows := len(k1)
	nWords := (nRows + 63) >> 6

	nullK1 := make([]uint64, nWords)
	nullK2 := make([]uint64, nWords)
	nullVal := make([]uint64, nWords)
	nullK1[0] = 1 << 2
	nullK2[0] = 1 << 3
	nullVal[0] = 1 << 5

	for _, isMM := range []bool{false, true} {
		for _, filtered := range []bool{false, true} {
			var b Builder
			b.Reset(4)
			b.SetGroup(0, 0)
			v := b.Col(2)
			f := int32(-1)
			if filtered {
				f = b.Binary(OpGt, b.Col(3), b.ConstI64(0))
			}
			sk := SinkHashGroupSum
			if isMM {
				sk = SinkHashGroupMinMaxSumCount
			}
			p, err := b.Program(sk, f, v)
			if err != nil {
				t.Fatal(err)
			}
			p.HasGroupCol2 = true
			p.GroupCol2 = 1
			vp, err := VerifyIR(&p)
			if err != nil {
				t.Fatalf("isMM=%v filtered=%v VerifyIR: %v", isMM, filtered, err)
			}
			code, err := vp.EmitAMD64Hash()
			if err != nil {
				t.Fatalf("isMM=%v filtered=%v EmitAMD64Hash: %v", isMM, filtered, err)
			}
			if !bytes.Contains(code, prefetchSeq) {
				t.Fatalf("isMM=%v filtered=%v expected PREFETCHT0 %x in emitted hash kernel", isMM, filtered, prefetchSeq)
			}

			for _, cfg := range []struct {
				name       string
				hashCap    int
				touchedCap int
				withNulls  bool
			}{
				{"ample_nonull", 64, 64, false},
				{"ample_nulls", 64, 64, true},
				{"collision_cap16_nulls", 16, 16, true},
				{"overflow_cap8", 8, 8, false},
				{"truncated_touched", 64, 3, true},
			} {
				in := EvalInput{
					RowCount:    nRows,
					HashKeys:    make([]int64, cfg.hashCap),
					HashKeys2:   make([]int64, cfg.hashCap),
					HashSums:    make([]int64, cfg.hashCap),
					HashCounts:  make([]uint64, cfg.hashCap),
					HashTouched: make([]uint32, cfg.touchedCap),
				}
				if isMM {
					in.HashMins = make([]int64, cfg.hashCap)
					in.HashMaxs = make([]int64, cfg.hashCap)
				}
				in.Cols[0], in.Cols[1], in.Cols[2], in.Cols[3] = k1, k2, vals, filt
				if cfg.withNulls {
					in.ColNulls[0], in.ColNulls[1], in.ColNulls[2] = nullK1, nullK2, nullVal
				}
				assertEmuParity(t, cfg.name, vp, code, in, EvalResult{})
			}
		}
	}
}

func TestAMD64WideCols32AndParams16(t *testing.T) {
	const nRows = 19
	wideCols := []uint8{0, 7, 8, 15, 23, 31}
	var baseIn EvalInput
	baseIn.RowCount = nRows
	for c := range MaxCols {
		col := make([]int64, nRows)
		for r := range nRows {
			col[r] = int64(c*100 + r*3 - 20)
		}
		baseIn.Cols[c] = col
	}
	for p := range MaxParams {
		baseIn.ParamsI64[p] = int64(p*7 - 11)
	}
	nullWord := []uint64{(1 << 1) | (1 << 5) | (1 << 17)}

	// Scalar EmitAMD64 touching cols 0,7,8,15,23,31 and params 0,7,15.
	{
		vp := mustBuildVP(t, MaxCols, func(b *Builder) (SinkKind, int32, int32) {
			acc := b.Col(wideCols[0])
			for _, c := range wideCols[1:] {
				acc = b.Binary(OpAdd, acc, b.Col(c))
			}
			acc = b.Binary(OpAdd, acc, b.ParamI64(0))
			acc = b.Binary(OpAdd, acc, b.ParamI64(7))
			acc = b.Binary(OpAdd, acc, b.ParamI64(15))
			return SinkSumI64, -1, acc
		})
		code, err := vp.EmitAMD64()
		if err != nil {
			t.Fatal(err)
		}
		in := cloneEvalInput(baseIn)
		in.ColNulls[31] = nullWord
		in.ColNulls[15] = nullWord
		assertEmuParity(t, "wide32_scalar", vp, code, in, EvalResult{})
	}

	// AVX2 + AVX2Nullable touching col 31, col 23, param 15, param 7.
	{
		vp := mustBuildVP(t, MaxCols, func(b *Builder) (SinkKind, int32, int32) {
			v := b.Binary(OpAdd, b.Col(31), b.ParamI64(15))
			f := b.Binary(OpGt, b.Col(23), b.ParamI64(7))
			return SinkSumI64, f, v
		})
		avxCode, err := vp.EmitAMD64AVX2()
		if err != nil {
			t.Fatalf("EmitAMD64AVX2 wide32: %v", err)
		}
		assertEmuParity(t, "wide32_avx2", vp, avxCode, cloneEvalInput(baseIn), EvalResult{})

		nullCode, err := vp.EmitAMD64AVX2Nullable()
		if err != nil {
			t.Fatalf("EmitAMD64AVX2Nullable wide32: %v", err)
		}
		inN := cloneEvalInput(baseIn)
		inN.ColNulls[31] = nullWord
		inN.ColNulls[23] = nullWord
		assertEmuParity(t, "wide32_avx2_null", vp, nullCode, inN, EvalResult{})
	}

	// MultiAggAVX2 touching cols 31 and 23, param 15.
	{
		vp := mustBuildVP(t, MaxCols, func(b *Builder) (SinkKind, int32, int32) {
			v := b.Col(31)
			f := b.Binary(OpGt, b.Col(23), b.ParamI64(15))
			b.AddAgg(AggCount, -1)
			b.AddAgg(AggSumI64, v)
			b.AddAgg(AggMinI64, v)
			b.AddAgg(AggMaxI64, v)
			return SinkMultiAgg, f, -1
		})
		code, err := vp.EmitAMD64MultiAggAVX2()
		if err != nil {
			t.Fatalf("EmitAMD64MultiAggAVX2 wide32: %v", err)
		}
		assertEmuParity(t, "wide32_multiagg_avx2", vp, code, cloneEvalInput(baseIn), EvalResult{})
	}

	// HashGroupCol2 with cols 23 & 31 as composite keys and col 15 as value.
	{
		var b Builder
		b.Reset(MaxCols)
		b.SetGroup(23, 0)
		v := b.Col(15)
		p, err := b.Program(SinkHashGroupSum, -1, v)
		if err != nil {
			t.Fatal(err)
		}
		p.HasGroupCol2 = true
		p.GroupCol2 = 31
		vp, err := VerifyIR(&p)
		if err != nil {
			t.Fatal(err)
		}
		code, err := vp.EmitAMD64Hash()
		if err != nil {
			t.Fatalf("EmitAMD64Hash wide32: %v", err)
		}
		in := cloneEvalInput(baseIn)
		in.HashKeys = make([]int64, 64)
		in.HashKeys2 = make([]int64, 64)
		in.HashSums = make([]int64, 64)
		in.HashCounts = make([]uint64, 64)
		in.HashTouched = make([]uint32, 64)
		in.ColNulls[31] = nullWord
		assertEmuParity(t, "wide32_hash2", vp, code, in, EvalResult{})
	}
}

func TestAMD64SOTADifferentialFuzz12000(t *testing.T) {
	rng := rand.New(rand.NewPCG(20261229, 314159))
	const maxRows = 70
	edgeVals := []int64{0, 1, -1, 2, -2, 7, 63, -64, 100, -100, math.MinInt64, math.MaxInt64}
	var cols [2][]int64
	var nulls [4][2][]uint64 // [rateIdx][col]
	rates := []int{0, 10, 50, 100}
	for c := range 2 {
		cols[c] = make([]int64, maxRows)
		for r := range maxRows {
			if rng.IntN(4) == 0 {
				cols[c][r] = edgeVals[rng.IntN(len(edgeVals))]
			} else {
				cols[c][r] = rng.Int64N(200) - 100
			}
		}
		for ri, rate := range rates {
			w := make([]uint64, (maxRows+63)>>6)
			for r := range maxRows {
				if rng.IntN(100) < rate {
					w[r>>6] |= 1 << (uint(r) & 63)
				}
			}
			nulls[ri][c] = w
		}
	}
	rowLens := []int{0, 1, 2, 3, 4, 5, 7, 8, 15, 63, 64, 65, 70}
	sinks := []SinkKind{SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterBitmask, SinkFilterIndices}
	intOps := []Op{OpAdd, OpSub, OpBitAnd, OpBitOr, OpBitXor}
	cmpOps := []Op{OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpIsDistinctFrom}

	randIntExpr := func(b *Builder, maxDepth int, withNullOps bool) int32 {
		n := b.Col(uint8(rng.IntN(2)))
		for range rng.IntN(maxDepth + 1) {
			switch rng.IntN(5) {
			case 0:
				op := intOps[rng.IntN(len(intOps))]
				var rhs int32
				if rng.IntN(3) == 0 {
					rhs = b.ConstI64(rng.Int64N(17) - 8)
				} else if rng.IntN(3) == 0 {
					rhs = b.ParamI64(rng.IntN(MaxParams))
				} else {
					rhs = b.Col(uint8(rng.IntN(2)))
				}
				n = b.Binary(op, n, rhs)
			case 1:
				n = b.Unary(OpNeg, n)
			case 2:
				n = b.Binary(OpShl, n, b.ConstI64(rng.Int64N(66)))
			case 3:
				if withNullOps {
					n = b.Binary(OpCoalesce, n, b.ConstI64(rng.Int64N(20)-10))
				}
			case 4:
				if withNullOps {
					cond := b.Binary(cmpOps[rng.IntN(len(cmpOps))], n, b.ConstI64(rng.Int64N(10)-5))
					n = b.Ternary(OpSelect, cond, n, b.Col(uint8(rng.IntN(2))))
				}
			}
		}
		return n
	}
	randBoolExpr := func(b *Builder, withNullOps bool) int32 {
		makeAtom := func() int32 {
			if withNullOps && rng.IntN(4) == 0 {
				if rng.IntN(2) == 0 {
					return b.Unary(OpIsNull, b.Col(uint8(rng.IntN(2))))
				}
				return b.Unary(OpIsNotNull, b.Col(uint8(rng.IntN(2))))
			}
			lhs := b.Col(uint8(rng.IntN(2)))
			var rhs int32
			switch rng.IntN(3) {
			case 0:
				rhs = b.ConstI64(rng.Int64N(40) - 20)
			case 1:
				rhs = b.ParamI64(rng.IntN(MaxParams))
			default:
				rhs = b.Col(uint8(rng.IntN(2)))
			}
			return b.Binary(cmpOps[rng.IntN(len(cmpOps))], lhs, rhs)
		}
		e := makeAtom()
		if rng.IntN(2) == 0 {
			e2 := makeAtom()
			if rng.IntN(2) == 0 {
				e = b.Binary(OpAnd, e, e2)
			} else {
				e = b.Binary(OpOr, e, e2)
			}
		}
		if rng.IntN(3) == 0 {
			e = b.Unary(OpNot, e)
		}
		return e
	}

	var countAVX2, countNull, countMA int
	limit := scaleRaceIters(4000)
	// 1) 4,000+ cases for EmitAMD64AVX2 (scaled under -race)
	for countAVX2 < limit {
		var b Builder
		b.Reset(2)
		sk := sinks[rng.IntN(len(sinks))]
		filt := int32(-1)
		if sk == SinkFilterBitmask || sk == SinkFilterIndices || rng.IntN(2) == 0 {
			filt = randBoolExpr(&b, false)
		}
		val := int32(-1)
		if sk == SinkSumI64 {
			val = randIntExpr(&b, 2, false)
		} else if sk == SinkMinMaxSumCount {
			val = randIntExpr(&b, 1, false)
		}
		p, err := b.Program(sk, filt, val)
		if err != nil {
			continue
		}
		vp, err := VerifyIR(&p)
		if err != nil {
			continue
		}
		code, err := vp.EmitAMD64AVX2()
		if err != nil {
			continue
		}
		for range 4 {
			nRows := rowLens[rng.IntN(len(rowLens))]
			in := EvalInput{RowCount: nRows, RowBase: rng.IntN(100)}
			in.Cols[0], in.Cols[1] = cols[0][:nRows], cols[1][:nRows]
			for pi := range MaxParams {
				in.ParamsI64[pi] = rng.Int64N(40) - 20
			}
			if sk == SinkFilterBitmask {
				in.OutBitmask = make([]uint64, max((nRows+63)>>6, 1))
			}
			if sk == SinkFilterIndices {
				in.OutIndices = make([]uint32, max(nRows, 1))
			}
			assertEmuParity(t, "fuzz_avx2", vp, code, in, EvalResult{})
			countAVX2++
		}
	}

	// 2) 4,000+ cases for EmitAMD64AVX2Nullable (scaled under -race)
	for countNull < limit {
		var b Builder
		b.Reset(2)
		sk := sinks[rng.IntN(len(sinks))]
		filt := int32(-1)
		if sk == SinkFilterBitmask || sk == SinkFilterIndices || rng.IntN(2) == 0 {
			filt = randBoolExpr(&b, true)
		}
		val := int32(-1)
		if sk == SinkSumI64 {
			val = randIntExpr(&b, 2, true)
		} else if sk == SinkMinMaxSumCount {
			val = randIntExpr(&b, 1, true)
		}
		p, err := b.Program(sk, filt, val)
		if err != nil {
			continue
		}
		vp, err := VerifyIR(&p)
		if err != nil {
			continue
		}
		code, err := vp.EmitAMD64AVX2Nullable()
		if err != nil {
			continue
		}
		for range 4 {
			nRows := rowLens[rng.IntN(len(rowLens))]
			ri := rng.IntN(len(rates))
			in := EvalInput{RowCount: nRows, RowBase: rng.IntN(100)}
			in.Cols[0], in.Cols[1] = cols[0][:nRows], cols[1][:nRows]
			if ri > 0 {
				in.ColNulls[0], in.ColNulls[1] = nulls[ri][0], nulls[ri][1]
			}
			for pi := range MaxParams {
				in.ParamsI64[pi] = rng.Int64N(40) - 20
			}
			if sk == SinkFilterBitmask {
				in.OutBitmask = make([]uint64, max((nRows+63)>>6, 1))
			}
			if sk == SinkFilterIndices {
				in.OutIndices = make([]uint32, max(nRows, 1))
			}
			assertEmuParity(t, "fuzz_avx2_null", vp, code, in, EvalResult{})
			countNull++
		}
	}

	// 3) 4,000+ cases for EmitAMD64MultiAggAVX2 (scaled under -race)
	aggOps := []AggOp{AggCount, AggSumI64, AggMinI64, AggMaxI64}
	for countMA < limit {
		var b Builder
		b.Reset(2)
		v0 := randIntExpr(&b, 1, false)
		filt := int32(-1)
		if rng.IntN(2) == 0 {
			filt = randBoolExpr(&b, false)
		}
		nAgg := 1 + rng.IntN(4)
		for range nAgg {
			op := aggOps[rng.IntN(len(aggOps))]
			vn := v0
			if op == AggCount && rng.IntN(2) == 0 {
				vn = -1
			}
			b.AddAgg(op, vn)
		}
		p, err := b.Program(SinkMultiAgg, filt, -1)
		if err != nil {
			continue
		}
		vp, err := VerifyIR(&p)
		if err != nil {
			continue
		}
		code, err := vp.EmitAMD64MultiAggAVX2()
		if err != nil {
			continue
		}
		for range 4 {
			nRows := rowLens[rng.IntN(len(rowLens))]
			in := EvalInput{RowCount: nRows}
			in.Cols[0], in.Cols[1] = cols[0][:nRows], cols[1][:nRows]
			for pi := range MaxParams {
				in.ParamsI64[pi] = rng.Int64N(40) - 20
			}
			assertEmuParity(t, "fuzz_multiagg_avx2", vp, code, in, EvalResult{})
			countMA++
		}
	}
	t.Logf("fuzz cases passed: avx2=%d avx2_null=%d multiagg_avx2=%d (total=%d)", countAVX2, countNull, countMA, countAVX2+countNull+countMA)
}
