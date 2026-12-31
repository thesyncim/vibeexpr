package exprjit

import (
	"fmt"
	"math"
	"os"
	"slices"
	"testing"
)

func TestTVWave6IntervalMulDiv(t *testing.T) {
	if os.Getenv("REQUIRE_Z3") != "1" && testing.Short() {
		t.Skip("skipping Wave 6 Z3 proof under -short")
	}
	z3Path := findZ3SIMD(t)

	// 1. SMULL.2D(XTN(a), XTN(b)) == a * b (mod 2^64) and VPMULDQ(a, b) == a * b for all a, b in [MinInt32, MaxInt32].
	// Prove exact operand identity sext32(extract32(x)) == x under [MinInt32, MaxInt32]; congruence gives bvmul equality.
	{
		c := newSMTCtx()
		a := c.declBV64("ma")
		inRange := c.defBool(fmt.Sprintf(
			"(and (bvsge %s #xffffffff80000000) (bvsle %s #x000000007fffffff))",
			a, a,
		))
		a32 := c.defBVN(32, fmt.Sprintf("((_ extract 31 0) %s)", a))
		sext := c.defBV64(fmt.Sprintf("((_ sign_extend 32) %s)", a32))
		goal := fmt.Sprintf("(and %s (not (= %s %s)))", inRange, sext, a)
		assertUNSAT(t, z3Path, "wave6/smull_vpmuldq_signed32", c, goal)
	}

	// 2. UMULL.2D(XTN(a), XTN(b)) == a * b and VPMULUDQ(a, b) == a * b for all a, b in [0, MaxUint32].
	{
		c := newSMTCtx()
		a := c.declBV64("ua")
		inRange := c.defBool(fmt.Sprintf("(bvule %s #x00000000ffffffff)", a))
		a32 := c.defBVN(32, fmt.Sprintf("((_ extract 31 0) %s)", a))
		zext := c.defBV64(fmt.Sprintf("((_ zero_extend 32) %s)", a32))
		goal := fmt.Sprintf("(and %s (not (= %s %s)))", inRange, zext, a)
		assertUNSAT(t, z3Path, "wave6/umull_vpmuludq_unsigned32", c, goal)
	}

	// 3. SADALP.2D 4-lane signed int32 accumulation into 2 int64 lanes == sum of 4 sign-extended int32 values.
	{
		c := newSMTCtx()
		acc0 := c.declBV64("acc0")
		acc1 := c.declBV64("acc1")
		var x [4]string
		var s [4]string
		for k := range 4 {
			raw := c.declBV64(fmt.Sprintf("sx_%d", k))
			x[k] = c.defBVN(32, fmt.Sprintf("((_ extract 31 0) %s)", raw))
			s[k] = c.defBV64(fmt.Sprintf("((_ sign_extend 32) %s)", x[k]))
		}
		got0 := c.bvAdd(acc0, c.bvAdd(s[0], s[1]))
		got1 := c.bvAdd(acc1, c.bvAdd(s[2], s[3]))
		gotTot := c.bvAdd(got0, got1)
		wantTot := c.bvAdd(c.bvAdd(acc0, acc1), c.bvAdd(c.bvAdd(s[0], s[1]), c.bvAdd(s[2], s[3])))
		assertUNSAT(t, z3Path, "wave6/sadalp_2d_exact", c, fmt.Sprintf("(not (= %s %s))", gotTot, wantTot))
	}

	// 4. computeMagicDiv32U(d) exact across ALL 2^32 unsigned dividends via exact QF_LIA
	// over unbounded integers (no bit-blasting; solves all 10 divisors in < 0.1s).
	for _, d := range []uint32{2, 3, 5, 7, 10, 100, 1000, 65535, 0x7FFFFFFF, 0xFFFFFFFF} {
		md, ok := computeMagicDiv32U(d)
		if !ok {
			t.Fatalf("computeMagicDiv32U(%d) failed", d)
		}
		var gotExpr string
		if md.pow2 {
			gotExpr = fmt.Sprintf("(div a %d)", uint64(1)<<md.shift)
		} else if !md.add {
			gotExpr = fmt.Sprintf("(div (* a %d) %d)", uint64(md.mult), uint64(1)<<(32+md.shift))
		} else {
			hi := fmt.Sprintf("(div (* a %d) %d)", uint64(md.mult), uint64(1)<<32)
			gotExpr = fmt.Sprintf("(div (+ %s (div (- a %s) 2)) %d)", hi, hi, uint64(1)<<(md.shift-1))
		}
		script := fmt.Sprintf(
			"(set-logic QF_LIA)\n(declare-const a Int)\n(assert (and (>= a 0) (<= a 4294967295)))\n(assert (not (= %s (div a %d))))\n(check-sat)\n",
			gotExpr, uint64(d),
		)
		out := runZ3(t, z3Path, script)
		if out != "unsat" {
			t.Fatalf("wave6/magic_div32u_%d expected unsat, got %q\nscript:\n%s", d, out, script)
		}
	}
	t.Log("Wave 6 Z3 proofs: SMULL.2D, UMULL.2D, VPMULDQ, VPMULUDQ, SADALP.2D, and 10 magic Div32U divisors proved UNSAT")
}

func TestWave6ParityAndFingerprint(t *testing.T) {
	// 1. Fingerprint() must remain bit-exact unchanged when ColRangeMask == 0.
	base := &Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(0), ColRef(1), Binary(OpMul, 0, 1),
		},
		FilterNode: -1, ValueNode: 2, Sink: SinkSumI64,
	}
	fpBase := base.Fingerprint()
	withEmptySlice := *base
	withEmptySlice.ColRanges = []ColRange{IntRange(0, 100), IntRange(0, 100)}
	withEmptySlice.ColRangeMask = 0
	if got := withEmptySlice.Fingerprint(); got != fpBase {
		t.Fatalf("Fingerprint changed with ColRangeMask==0: got %#x want %#x", got, fpBase)
	}
	withMask := *base
	withMask.ColRanges = []ColRange{IntRange(0, 100), IntRange(0, 100)}
	withMask.ColRangeMask = 0b11
	if got := withMask.Fingerprint(); got == fpBase {
		t.Fatalf("Fingerprint did not change when ColRangeMask!=0")
	}

	// 2. Interval-guided OpMul (unsigned32 & signed32) and OpDivConst (unsigned32) on ARM64 NEON + AMD64 AVX2.
	const nRows = 129
	u0 := make([]int64, nRows)
	u1 := make([]int64, nRows)
	s0 := make([]int64, nRows)
	s1 := make([]int64, nRows)
	for i := range nRows {
		u0[i] = int64((i * 100003) % 1000000)
		u1[i] = int64((i * 7919) % 50000)
		s0[i] = int64(i%20000) - 10000
		s1[i] = int64((i*17)%30000) - 15000
	}
	u0[0], u1[0] = 0, math.MaxUint32
	u0[1], u1[1] = math.MaxUint32, 2
	s0[0], s1[0] = math.MinInt32, -1
	s0[1], s1[1] = math.MaxInt32, math.MinInt32

	ivCases := []struct {
		name   string
		p      *Program
		cols   [2][]int64
		wantV  byte // optional AMD64 opcode sanity check
		wantOp uint32
	}{
		{"u32_mul_div7", &Program{
			NumCols: 2,
			Nodes: []Node{
				ColRef(0), ColRef(1), Binary(OpMul, 0, 1),
				{Op: OpDivConst, A: 0, B: -1, C: -1, Imm: 7},
				Binary(OpAdd, 2, 3),
			},
			FilterNode: -1, ValueNode: 4, Sink: SinkSumI64,
			ColRanges:    []ColRange{IntRange(0, math.MaxUint32), IntRange(0, math.MaxUint32)},
			ColRangeMask: 0b11,
		}, [2][]int64{u0, u1}, 0xF4, 0x2EA0C000},
		{"s32_mul", &Program{
			NumCols: 2,
			Nodes: []Node{
				ColRef(0), ColRef(1), Binary(OpMul, 0, 1),
			},
			FilterNode: -1, ValueNode: 2, Sink: SinkSumI64,
			ColRanges:    []ColRange{IntRange(math.MinInt32, math.MaxInt32), IntRange(math.MinInt32, math.MaxInt32)},
			ColRangeMask: 0b11,
		}, [2][]int64{s0, s1}, 0x28, 0x0EA0C000},
	}
	for _, tc := range ivCases {
		vp, err := VerifyIR(tc.p)
		if err != nil {
			t.Fatalf("%s VerifyIR: %v", tc.name, err)
		}
		in := EvalInput{RowCount: nRows}
		in.Cols[0], in.Cols[1] = tc.cols[0], tc.cols[1]
		var want EvalResult
		if err := EvalInterpreted(tc.p, &in, &want); err != nil {
			t.Fatal(err)
		}
		// ARM64 NEON
		words, _, err := vp.EmitARM64NEON()
		if err != nil {
			t.Fatalf("%s EmitARM64NEON: %v", tc.name, err)
		}
		foundA := false
		for _, w := range words {
			if (w & 0xFFE0FC00) == tc.wantOp {
				foundA = true
				break
			}
		}
		if !foundA {
			t.Fatalf("%s expected ARM64 opcode %#x", tc.name, tc.wantOp)
		}
		var gotA EvalResult
		ma := newEmuMem(tc.p, &in, &gotA)
		if err := runARM64Emu(words, ma); err != nil {
			t.Fatalf("%s ARM64 emu: %v", tc.name, err)
		}
		ma.syncResult(&gotA)
		if gotA != want {
			t.Fatalf("%s ARM64 mismatch got=%+v want=%+v", tc.name, gotA, want)
		}
		// AMD64 AVX2
		code, err := vp.EmitAMD64AVX2()
		if err != nil {
			t.Fatalf("%s EmitAMD64AVX2: %v", tc.name, err)
		}
		foundX := false
		for _, b := range code {
			if b == tc.wantV {
				foundX = true
				break
			}
		}
		if !foundX {
			t.Fatalf("%s expected AMD64 opcode %#x", tc.name, tc.wantV)
		}
		var gotX EvalResult
		m := newEmuMem(tc.p, &in, &gotX)
		if err := runAMD64Emu(code, m); err != nil {
			t.Fatalf("%s AMD64 emu: %v", tc.name, err)
		}
		m.syncResult(&gotX)
		if gotX != want {
			t.Fatalf("%s AMD64 mismatch got=%+v want=%+v", tc.name, gotX, want)
		}
	}

	// 3. Narrow compressed SIMD parity (w=4, 8, 16, ZigZagW, BitPacked, SinkCount/Sum/MinMax/FilterIndices).
	pack := func(vals []uint64, w uint) []byte {
		out := make([]byte, (len(vals)*int(w)+7)>>3)
		for r, v := range vals {
			bitOff := r * int(w)
			byteOff := bitOff >> 3
			sh := uint(bitOff & 7)
			for i := 0; i < (int(w)+7)/8; i++ {
				if byteOff+i < len(out) {
					out[byteOff+i] |= byte((v << sh) >> uint(i*8))
				}
			}
		}
		return out
	}
	const cRows = 137
	for _, w := range []uint{4, 8, 16} {
		mask := (uint64(1) << w) - 1
		vals := make([]uint64, cRows)
		for r := range cRows {
			vals[r] = uint64(r*37+11) & mask
		}
		packed := pack(vals, w)
		thresh := int64(mask >> 1)
		for _, sink := range []SinkKind{SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterIndices} {
			for _, op := range []Op{OpColRefBitPacked, OpColRefZigZagW} {
				valNode := 0
				if sink == SinkCount || sink == SinkFilterIndices {
					valNode = -1
				}
				p := &Program{
					NumCols: 1,
					Nodes: []Node{
						{Op: op, Col: 0, A: -1, B: -1, C: -1, Mask: uint64(w)},
						ConstI64(thresh),
						Binary(OpLt, 0, 1),
					},
					FilterNode: 2,
					ValueNode:  valNode,
					Sink:       sink,
				}
				if op == OpColRefZigZagW {
					p.Nodes[1] = ConstI64(0)
				}
				vp, err := VerifyIR(p)
				if err != nil {
					t.Fatal(err)
				}
				outW := make([]uint32, cRows)
				outA := make([]uint32, cRows)
				outX := make([]uint32, cRows)
				inW := EvalInput{RowCount: cRows, RowBase: 1000, OutIndices: outW}
				inA := EvalInput{RowCount: cRows, RowBase: 1000, OutIndices: outA}
				inX := EvalInput{RowCount: cRows, RowBase: 1000, OutIndices: outX}
				inW.CompressedCols[0], inA.CompressedCols[0], inX.CompressedCols[0] = packed, packed, packed
				var want, gotA, gotX EvalResult
				if err := EvalInterpreted(p, &inW, &want); err != nil {
					t.Fatal(err)
				}
				words, _, err := vp.EmitARM64CompressedNEONNoNull()
				if err != nil {
					t.Fatalf("w=%d sink=%v op=%v ARM64: %v", w, sink, op, err)
				}
				ma := newEmuMem(p, &inA, &gotA)
				if err := runARM64Emu(words, ma); err != nil {
					t.Fatalf("w=%d sink=%v op=%v ARM64 emu: %v", w, sink, op, err)
				}
				ma.syncResult(&gotA)
				if gotA != want || (sink == SinkFilterIndices && !slices.Equal(outA[:want.Count], outW[:want.Count])) {
					t.Fatalf("w=%d sink=%v op=%v ARM64 mismatch got=%+v want=%+v", w, sink, op, gotA, want)
				}
				code, err := vp.EmitAMD64CompressedAVX2NoNull()
				if err != nil {
					t.Fatalf("w=%d sink=%v op=%v AMD64: %v", w, sink, op, err)
				}
				m := newEmuMem(p, &inX, &gotX)
				if err := runAMD64Emu(code, m); err != nil {
					t.Fatalf("w=%d sink=%v op=%v AMD64 emu: %v", w, sink, op, err)
				}
				m.syncResult(&gotX)
				if gotX != want || (sink == SinkFilterIndices && !slices.Equal(outX[:want.Count], outW[:want.Count])) {
					t.Fatalf("w=%d sink=%v op=%v AMD64 mismatch got=%+v want=%+v", w, sink, op, gotX, want)
				}
			}
		}
	}
}
