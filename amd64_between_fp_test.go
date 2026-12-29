package exprjit

import (
	"math"
	"testing"
)

func setBit(bm []uint64, i int) {
	bm[i>>6] |= uint64(1) << uint(i&63)
}

func runAMD64VerifyAndEmu(t *testing.T, label string, p *Program, code []byte, in *EvalInput, initRes EvalResult) EvalResult {
	t.Helper()
	if err := VerifyAMD64Code(code); err != nil {
		t.Fatalf("%s VerifyAMD64Code: %v", label, err)
	}
	res := initRes
	m := newEmuMem(p, in, &res)
	if err := runAMD64Emu(code, m); err != nil {
		t.Fatalf("%s runAMD64Emu: %v", label, err)
	}
	m.syncResult(&res)
	return res
}

func assertBitmaskAndCountEqual(t *testing.T, label string, gotRes, wantRes EvalResult, gotBM, wantBM []uint64) {
	t.Helper()
	if gotRes.Count != wantRes.Count {
		t.Fatalf("%s count mismatch: got=%d want=%d", label, gotRes.Count, wantRes.Count)
	}
	if len(gotBM) != len(wantBM) {
		t.Fatalf("%s bitmask len mismatch: got=%d want=%d", label, len(gotBM), len(wantBM))
	}
	for i := range wantBM {
		if gotBM[i] != wantBM[i] {
			t.Fatalf("%s bitmask word %d mismatch: got=%#016x want=%#016x (xor=%#016x)",
				label, i, gotBM[i], wantBM[i], gotBM[i]^wantBM[i])
		}
	}
}

func makeBetween512Int64Input(t *testing.T) (*EvalInput, int) {
	t.Helper()
	vals := [4]int64{5, 10, 15, 20}
	const n = 8 * 4 * 4 * 4 // 512 exact combinations
	words := (n + 63) / 64
	in := &EvalInput{
		RowCount: n,
	}
	for c := range 3 {
		in.Cols[c] = make([]int64, n)
		in.ColNulls[c] = make([]uint64, words)
	}
	row := 0
	for nMask := range 8 {
		nA := (nMask & 1) != 0
		nB := (nMask & 2) != 0
		nC := (nMask & 4) != 0
		for _, a := range vals {
			for _, b := range vals {
				for _, c := range vals {
					in.Cols[0][row] = a
					in.Cols[1][row] = b
					in.Cols[2][row] = c
					if nA {
						setBit(in.ColNulls[0], row)
					}
					if nB {
						setBit(in.ColNulls[1], row)
					}
					if nC {
						setBit(in.ColNulls[2], row)
					}
					row++
				}
			}
		}
	}
	if row != n {
		t.Fatalf("expected 512 rows, got %d", row)
	}
	return in, words
}

func makeBetween512F64Input(t *testing.T) (*EvalInput, int) {
	t.Helper()
	vals := [4]float64{5, 10, 15, 20}
	const n = 8 * 4 * 4 * 4 // 512 exact combinations
	words := (n + 63) / 64
	in := &EvalInput{
		RowCount: n,
	}
	for c := range 3 {
		in.F64Cols[c] = make([]float64, n)
		in.ColNulls[c] = make([]uint64, words)
	}
	row := 0
	for nMask := range 8 {
		nA := (nMask & 1) != 0
		nB := (nMask & 2) != 0
		nC := (nMask & 4) != 0
		for _, a := range vals {
			for _, b := range vals {
				for _, c := range vals {
					in.F64Cols[0][row] = a
					in.F64Cols[1][row] = b
					in.F64Cols[2][row] = c
					if nA {
						setBit(in.ColNulls[0], row)
					}
					if nB {
						setBit(in.ColNulls[1], row)
					}
					if nC {
						setBit(in.ColNulls[2], row)
					}
					row++
				}
			}
		}
	}
	return in, words
}

func TestAMD64Between3VLAll512(t *testing.T) {
	t.Run("Int64_All512", func(t *testing.T) {
		inBase, words := makeBetween512Int64Input(t)

		type caseSpec struct {
			name  string
			build func(sink SinkKind) *Program
			useBM bool
		}
		specs := []caseSpec{
			{
				name:  "Between",
				useBM: true,
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    3,
						Nodes:      []Node{ColRef(0), ColRef(1), ColRef(2), Ternary(OpBetween, 0, 1, 2)},
						FilterNode: 3, ValueNode: -1,
						Sink: sink,
					}
				},
			},
			{
				name:  "NotBetween",
				useBM: true,
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    3,
						Nodes:      []Node{ColRef(0), ColRef(1), ColRef(2), Ternary(OpBetween, 0, 1, 2), Unary(OpNot, 3)},
						FilterNode: 4, ValueNode: -1,
						Sink: sink,
					}
				},
			},
			{
				name:  "IsNull_Between",
				useBM: true,
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    3,
						Nodes:      []Node{ColRef(0), ColRef(1), ColRef(2), Ternary(OpBetween, 0, 1, 2), Unary(OpIsNull, 3)},
						FilterNode: 4, ValueNode: -1,
						Sink: sink,
					}
				},
			},
			{
				name:  "IsNotNull_Between",
				useBM: true,
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    3,
						Nodes:      []Node{ColRef(0), ColRef(1), ColRef(2), Ternary(OpBetween, 0, 1, 2), Unary(OpIsNotNull, 3)},
						FilterNode: 4, ValueNode: -1,
						Sink: sink,
					}
				},
			},
			// Non-null bounds (exercises nullRoot aliasing path in EmitAMD64AVX2Nullable)
			{
				name:  "Between_ConstBounds",
				useBM: true,
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    1,
						Nodes:      []Node{ColRef(0), ConstI64(10), ConstI64(15), Ternary(OpBetween, 0, 1, 2)},
						FilterNode: 3, ValueNode: -1,
						Sink: sink,
					}
				},
			},
			// Half-nullable bounds (exercises mB && !mC and !mB && mC paths in EmitAMD64AVX2Nullable)
			{
				name:  "IsNull_Between_NullBOnly",
				useBM: true,
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    2,
						Nodes:      []Node{ColRef(0), ColRef(1), ConstI64(10), Ternary(OpBetween, 0, 1, 2), Unary(OpIsNull, 3)},
						FilterNode: 4, ValueNode: -1,
						Sink: sink,
					}
				},
			},
			{
				name:  "IsNull_Between_NullCOnly",
				useBM: true,
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    2,
						Nodes:      []Node{ColRef(0), ConstI64(10), ColRef(1), Ternary(OpBetween, 0, 1, 2), Unary(OpIsNull, 3)},
						FilterNode: 4, ValueNode: -1,
						Sink: sink,
					}
				},
			},
			{
				name:  "IsNull_Between_ConstA_NullB",
				useBM: true,
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    2,
						Nodes:      []Node{ConstI64(15), ColRef(1), ConstI64(10), Ternary(OpBetween, 0, 1, 2), Unary(OpIsNull, 3)},
						FilterNode: 4, ValueNode: -1,
						Sink: sink,
					}
				},
			},
			{
				name:  "IsNull_Between_ConstA_NullC",
				useBM: true,
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    2,
						Nodes:      []Node{ConstI64(5), ConstI64(10), ColRef(1), Ternary(OpBetween, 0, 1, 2), Unary(OpIsNull, 3)},
						FilterNode: 4, ValueNode: -1,
						Sink: sink,
					}
				},
			},
			{
				name:  "IsNull_Between_ConstA_NullBC",
				useBM: true,
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    3,
						Nodes:      []Node{ConstI64(15), ColRef(1), ColRef(2), Ternary(OpBetween, 0, 1, 2), Unary(OpIsNull, 3)},
						FilterNode: 4, ValueNode: -1,
						Sink: sink,
					}
				},
			},
			{
				name:  "Between_ConstA_NullBC",
				useBM: true,
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    3,
						Nodes:      []Node{ConstI64(15), ColRef(1), ColRef(2), Ternary(OpBetween, 0, 1, 2)},
						FilterNode: 3, ValueNode: -1,
						Sink: sink,
					}
				},
			},
		}

		for _, sp := range specs {
			for _, sink := range []SinkKind{SinkFilterBitmask, SinkCount} {
				p := sp.build(sink)
				vp, err := VerifyIR(p)
				if err != nil {
					t.Fatalf("%s sink=%d Verify: %v", sp.name, sink, err)
				}

				for _, rowCount := range []int{512, 7} {
					inWant := *inBase
					inWant.RowCount = rowCount
					if sink == SinkFilterBitmask {
						inWant.OutBitmask = make([]uint64, words)
					}
					var resWant EvalResult
					if err := EvalInterpreted(p, &inWant, &resWant); err != nil {
						t.Fatalf("%s EvalInterpreted: %v", sp.name, err)
					}

					// Scalar EmitAMD64
					codeScalar, err := vp.EmitAMD64()
					if err != nil {
						t.Fatalf("%s sink=%d EmitAMD64: %v", sp.name, sink, err)
					}
					inScalar := *inBase
					inScalar.RowCount = rowCount
					if sink == SinkFilterBitmask {
						inScalar.OutBitmask = make([]uint64, words)
					}
					resScalar := runAMD64VerifyAndEmu(t, sp.name+"/scalar", p, codeScalar, &inScalar, EvalResult{})
					assertBitmaskAndCountEqual(t, sp.name+"/scalar", resScalar, resWant, inScalar.OutBitmask, inWant.OutBitmask)

					// AVX2 Nullable EmitAMD64AVX2Nullable (must emit, zero skips!)
					codeAVX, err := vp.EmitAMD64AVX2Nullable()
					if err != nil {
						t.Fatalf("%s sink=%d EmitAMD64AVX2Nullable: %v", sp.name, sink, err)
					}
					inAVX := *inBase
					inAVX.RowCount = rowCount
					if sink == SinkFilterBitmask {
						inAVX.OutBitmask = make([]uint64, words)
					}
					resAVX := runAMD64VerifyAndEmu(t, sp.name+"/avx2null", p, codeAVX, &inAVX, EvalResult{})
					assertBitmaskAndCountEqual(t, sp.name+"/avx2null", resAVX, resWant, inAVX.OutBitmask, inWant.OutBitmask)
				}
			}
		}

		// Canonical SQL 3VL spot checks on int64.
		canon := &EvalInput{
			RowCount: 5,
			Cols: [MaxCols][]int64{
				{5, 15, 15, 5, 12},
				{10, 0, 10, 0, 10},
				{0, 10, 0, 10, 15},
			},
			ColNulls: [MaxCols][]uint64{
				{0},
				{0b01010}, // rows 1, 3 have NULL B
				{0b00101}, // rows 0, 2 have NULL C
			},
			OutBitmask: make([]uint64, 1),
		}
		// row 0: 5 BETWEEN 10 AND NULL -> FALSE; NOT -> TRUE
		// row 1: 15 BETWEEN NULL AND 10 -> FALSE; NOT -> TRUE
		// row 2: 15 BETWEEN 10 AND NULL -> NULL; NOT -> NULL
		// row 3: 5 BETWEEN NULL AND 10 -> NULL; NOT -> NULL
		// row 4: 12 BETWEEN 10 AND 15 -> TRUE; NOT -> FALSE
		pBetween := &Program{
			NumCols:    3,
			Nodes:      []Node{ColRef(0), ColRef(1), ColRef(2), Ternary(OpBetween, 0, 1, 2)},
			FilterNode: 3, ValueNode: -1, Sink: SinkFilterBitmask,
		}
		vpB, err := VerifyIR(pBetween)
		if err != nil {
			t.Fatal(err)
		}
		for name, fn := range map[string]func() ([]byte, error){
			"scalar":   vpB.EmitAMD64,
			"avx2null": vpB.EmitAMD64AVX2Nullable,
		} {
			code, err := fn()
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			in := *canon
			in.OutBitmask = make([]uint64, 1)
			res := runAMD64VerifyAndEmu(t, "canon/between/"+name, pBetween, code, &in, EvalResult{})
			if res.Count != 1 || in.OutBitmask[0] != 0b10000 {
				t.Fatalf("canon/between/%s: got count=%d bm=%#b want count=1 bm=0b10000", name, res.Count, in.OutBitmask[0])
			}
		}

		pNotBetween := &Program{
			NumCols:    3,
			Nodes:      []Node{ColRef(0), ColRef(1), ColRef(2), Ternary(OpBetween, 0, 1, 2), Unary(OpNot, 3)},
			FilterNode: 4, ValueNode: -1, Sink: SinkFilterBitmask,
		}
		vpNB, err := VerifyIR(pNotBetween)
		if err != nil {
			t.Fatal(err)
		}
		for name, fn := range map[string]func() ([]byte, error){
			"scalar":   vpNB.EmitAMD64,
			"avx2null": vpNB.EmitAMD64AVX2Nullable,
		} {
			code, err := fn()
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			in := *canon
			in.OutBitmask = make([]uint64, 1)
			res := runAMD64VerifyAndEmu(t, "canon/notbetween/"+name, pNotBetween, code, &in, EvalResult{})
			if res.Count != 2 || in.OutBitmask[0] != 0b00011 {
				t.Fatalf("canon/notbetween/%s: got count=%d bm=%#b want count=2 bm=0b00011", name, res.Count, in.OutBitmask[0])
			}
		}

		pIsNull := &Program{
			NumCols:    3,
			Nodes:      []Node{ColRef(0), ColRef(1), ColRef(2), Ternary(OpBetween, 0, 1, 2), Unary(OpIsNull, 3)},
			FilterNode: 4, ValueNode: -1, Sink: SinkFilterBitmask,
		}
		vpIN, err := VerifyIR(pIsNull)
		if err != nil {
			t.Fatal(err)
		}
		for name, fn := range map[string]func() ([]byte, error){
			"scalar":   vpIN.EmitAMD64,
			"avx2null": vpIN.EmitAMD64AVX2Nullable,
		} {
			code, err := fn()
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			in := *canon
			in.OutBitmask = make([]uint64, 1)
			res := runAMD64VerifyAndEmu(t, "canon/isnull/"+name, pIsNull, code, &in, EvalResult{})
			if res.Count != 2 || in.OutBitmask[0] != 0b01100 {
				t.Fatalf("canon/isnull/%s: got count=%d bm=%#b want count=2 bm=0b01100", name, res.Count, in.OutBitmask[0])
			}
		}
	})

	t.Run("Float64_All512_NaN_NegZero", func(t *testing.T) {
		inBase, words := makeBetween512F64Input(t)
		for _, tc := range []struct {
			name  string
			build func(sink SinkKind) *Program
		}{
			{
				name: "F64Between",
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    3,
						Nodes:      []Node{F64ColRef(0), F64ColRef(1), F64ColRef(2), Ternary(OpF64Between, 0, 1, 2)},
						FilterNode: 3, ValueNode: -1, Sink: sink,
					}
				},
			},
			{
				name: "NotF64Between",
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    3,
						Nodes:      []Node{F64ColRef(0), F64ColRef(1), F64ColRef(2), Ternary(OpF64Between, 0, 1, 2), Unary(OpNot, 3)},
						FilterNode: 4, ValueNode: -1, Sink: sink,
					}
				},
			},
			{
				name: "IsNull_F64Between",
				build: func(sink SinkKind) *Program {
					return &Program{
						NumCols:    3,
						Nodes:      []Node{F64ColRef(0), F64ColRef(1), F64ColRef(2), Ternary(OpF64Between, 0, 1, 2), Unary(OpIsNull, 3)},
						FilterNode: 4, ValueNode: -1, Sink: sink,
					}
				},
			},
		} {
			for _, sink := range []SinkKind{SinkFilterBitmask, SinkCount} {
				p := tc.build(sink)
				vp, err := VerifyIR(p)
				if err != nil {
					t.Fatalf("%s sink=%d Verify: %v", tc.name, sink, err)
				}
				inWant := *inBase
				if sink == SinkFilterBitmask {
					inWant.OutBitmask = make([]uint64, words)
				}
				var resWant EvalResult
				if err := EvalInterpreted(p, &inWant, &resWant); err != nil {
					t.Fatalf("%s EvalInterpreted: %v", tc.name, err)
				}
				code, err := vp.EmitAMD64F64()
				if err != nil {
					t.Fatalf("%s sink=%d EmitAMD64F64: %v", tc.name, sink, err)
				}
				inGot := *inBase
				if sink == SinkFilterBitmask {
					inGot.OutBitmask = make([]uint64, words)
				}
				resGot := runAMD64VerifyAndEmu(t, tc.name, p, code, &inGot, EvalResult{})
				assertBitmaskAndCountEqual(t, tc.name, resGot, resWant, inGot.OutBitmask, inWant.OutBitmask)
			}
		}

		// Canonical NaN, -0.0, +0.0, and NULL cases for OpF64Between / NOT OpF64Between / IS NULL.
		nan := math.NaN()
		negZ := math.Copysign(0, -1)
		edge := &EvalInput{
			RowCount: 9,
			F64Cols: [MaxCols][]float64{
				{5, 15, 15, nan, 5, 5, negZ, negZ, 12},
				{10, 0, 10, 10, nan, 0, 0.0, 1.0, 10},
				{0, 10, 0, 0, 0, nan, 0.0, 2.0, 15},
			},
			ColNulls: [MaxCols][]uint64{
				{0},
				{0b000100010}, // rows 1, 5 have NULL B
				{0b000011101}, // rows 0, 2, 3, 4 have NULL C
			},
		}
		// row 0: 5 BETWEEN 10 AND NULL -> FALSE
		// row 1: 15 BETWEEN NULL AND 10 -> FALSE
		// row 2: 15 BETWEEN 10 AND NULL -> NULL
		// row 3: NaN BETWEEN 10 AND NULL -> FALSE (ge is false, not null)
		// row 4: 5 BETWEEN NaN AND NULL -> FALSE (ge is false, not null)
		// row 5: 5 BETWEEN NULL AND NaN -> FALSE (le is false, not null)
		// row 6: -0.0 BETWEEN +0.0 AND +0.0 -> TRUE
		// row 7: -0.0 BETWEEN 1.0 AND 2.0 -> FALSE
		// row 8: 12 BETWEEN 10 AND 15 -> TRUE
		for _, tc := range []struct {
			name   string
			nodes  []Node
			filt   int
			wantBM uint64
			wantC  uint64
		}{
			{
				name:   "edge/F64Between",
				nodes:  []Node{F64ColRef(0), F64ColRef(1), F64ColRef(2), Ternary(OpF64Between, 0, 1, 2)},
				filt:   3,
				wantBM: 0b101000000,
				wantC:  2,
			},
			{
				name:   "edge/NotF64Between",
				nodes:  []Node{F64ColRef(0), F64ColRef(1), F64ColRef(2), Ternary(OpF64Between, 0, 1, 2), Unary(OpNot, 3)},
				filt:   4,
				wantBM: 0b010111011,
				wantC:  6,
			},
			{
				name:   "edge/IsNull_F64Between",
				nodes:  []Node{F64ColRef(0), F64ColRef(1), F64ColRef(2), Ternary(OpF64Between, 0, 1, 2), Unary(OpIsNull, 3)},
				filt:   4,
				wantBM: 0b000000100,
				wantC:  1,
			},
		} {
			p := &Program{
				NumCols: 3,
				Nodes:   tc.nodes, FilterNode: tc.filt, ValueNode: -1, Sink: SinkFilterBitmask,
			}
			vp, err := VerifyIR(p)
			if err != nil {
				t.Fatalf("%s Verify: %v", tc.name, err)
			}
			inWant := *edge
			inWant.OutBitmask = make([]uint64, 1)
			var resWant EvalResult
			if err := EvalInterpreted(p, &inWant, &resWant); err != nil {
				t.Fatalf("%s EvalInterpreted: %v", tc.name, err)
			}
			if resWant.Count != tc.wantC || inWant.OutBitmask[0] != tc.wantBM {
				t.Fatalf("%s interp mismatch: got count=%d bm=%#b want count=%d bm=%#b",
					tc.name, resWant.Count, inWant.OutBitmask[0], tc.wantC, tc.wantBM)
			}
			code, err := vp.EmitAMD64F64()
			if err != nil {
				t.Fatalf("%s EmitAMD64F64: %v", tc.name, err)
			}
			inGot := *edge
			inGot.OutBitmask = make([]uint64, 1)
			resGot := runAMD64VerifyAndEmu(t, tc.name, p, code, &inGot, EvalResult{})
			assertBitmaskAndCountEqual(t, tc.name, resGot, resWant, inGot.OutBitmask, inWant.OutBitmask)
		}
	})
}

// codeHasVEXOp reports whether code contains a 3-byte VEX instruction matching
// the given (mmmmm, w, l, pp, opcode) tuple.
func codeHasVEXOp(code []byte, mmmmm, w, l, pp, opcode uint8) bool {
	for i := 0; i+5 < len(code); i++ {
		if code[i] != 0xC4 {
			continue
		}
		b1, b2, op := code[i+1], code[i+2], code[i+3]
		if (b1&0x1F) == mmmmm && ((b2>>7)&1) == w && ((b2>>2)&1) == l && (b2&3) == pp && op == opcode {
			return true
		}
	}
	return false
}

func TestAMD64F64FloatModeSeqSum(t *testing.T) {
	vals := []float64{1e16, 1, -1e16, 1}
	negZ := math.Copysign(0, -1)

	for _, sink := range []SinkKind{SinkSumF64, SinkMinMaxSumCountF64} {
		for _, fm := range []FloatMode{FloatStrict, FloatReproducible, FloatFast} {
			p := &Program{
				NumCols:   1,
				Nodes:     []Node{F64ColRef(0)},
				ValueNode: 0, FilterNode: -1,
				Sink:      sink,
				FloatMode: fm,
			}
			vp, err := VerifyIR(p)
			if err != nil {
				t.Fatalf("sink=%d fm=%s Verify: %v", sink, fm, err)
			}
			in := &EvalInput{
				RowCount: len(vals),
				F64Cols:  [MaxCols][]float64{vals},
			}
			var resWant EvalResult
			if err := EvalInterpreted(p, in, &resWant); err != nil {
				t.Fatalf("sink=%d fm=%s EvalInterpreted: %v", sink, fm, err)
			}
			if math.Float64bits(resWant.SumF64) != math.Float64bits(1.0) {
				t.Fatalf("unexpected interpreter sum: %v", resWant.SumF64)
			}

			code, err := vp.EmitAMD64F64AVX2()
			if err != nil {
				t.Fatalf("sink=%d fm=%s EmitAMD64F64AVX2: %v", sink, fm, err)
			}
			hasVADDPD := codeHasVEXOp(code, vexMap0F, 0, 1, vexPP66, 0x58)
			hasVADDSD := codeHasVEXOp(code, vexMap0F, 0, 0, vexPPF2, 0x58)
			if fm == FloatFast {
				if !hasVADDPD {
					t.Fatalf("sink=%d FloatFast expected VADDPD vector reduction", sink)
				}
			} else {
				if hasVADDPD {
					t.Fatalf("sink=%d %s must NOT emit VADDPD vector sum", sink, fm)
				}
				if !hasVADDSD {
					t.Fatalf("sink=%d %s expected sequential VADDSD", sink, fm)
				}
			}

			resGot := runAMD64VerifyAndEmu(t, fm.String(), p, code, in, EvalResult{})
			if resGot.Count != resWant.Count {
				t.Fatalf("sink=%d fm=%s count mismatch: got=%d want=%d", sink, fm, resGot.Count, resWant.Count)
			}
			if fm != FloatFast {
				if math.Float64bits(resGot.SumF64) != math.Float64bits(1.0) {
					t.Fatalf("sink=%d fm=%s sum mismatch: got=%v (%#016x) want=1.0 (%#016x)",
						sink, fm, resGot.SumF64, math.Float64bits(resGot.SumF64), math.Float64bits(1.0))
				}
			} else {
				// 4-lane parallel VADDPD: lane0=1e16, lane1=1, lane2=-1e16, lane3=1 -> (1e16 + -1e16) + (1 + 1) = 2.0
				if math.Float64bits(resGot.SumF64) != math.Float64bits(2.0) {
					t.Fatalf("sink=%d FloatFast sum mismatch: got=%v want=2.0", sink, resGot.SumF64)
				}
			}
			if sink == SinkMinMaxSumCountF64 {
				if !resGot.HasMin || math.Float64bits(resGot.MinF64) != math.Float64bits(resWant.MinF64) ||
					math.Float64bits(resGot.MaxF64) != math.Float64bits(resWant.MaxF64) {
					t.Fatalf("sink=%d fm=%s minmax mismatch: got=(%v,%v,%v) want=(%v,%v,%v)",
						sink, fm, resGot.HasMin, resGot.MinF64, resGot.MaxF64,
						resWant.HasMin, resWant.MinF64, resWant.MaxF64)
				}
			}
		}
	}

	// SinkMultiAgg with multiple AggSumF64, AggMinF64, AggMaxF64, AggCount.
	for _, fm := range []FloatMode{FloatStrict, FloatReproducible, FloatFast} {
		p := &Program{
			NumCols:    1,
			Nodes:      []Node{F64ColRef(0)},
			FilterNode: -1,
			ValueNode:  -1,
			Sink:       SinkMultiAgg,
			FloatMode:  fm,
			Aggs: []AggSpec{
				{Op: AggCount, ValueNode: -1},
				{Op: AggSumF64, ValueNode: 0},
				{Op: AggMinF64, ValueNode: 0},
				{Op: AggMaxF64, ValueNode: 0},
				{Op: AggSumF64, ValueNode: 0},
			},
		}
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatalf("multiagg fm=%s Verify: %v", fm, err)
		}
		in := &EvalInput{
			RowCount: len(vals),
			F64Cols:  [MaxCols][]float64{vals},
		}
		var resWant EvalResult
		if err := EvalInterpreted(p, in, &resWant); err != nil {
			t.Fatalf("multiagg fm=%s EvalInterpreted: %v", fm, err)
		}
		code, err := vp.EmitAMD64F64MultiAggAVX2()
		if err != nil {
			t.Fatalf("multiagg fm=%s EmitAMD64F64MultiAggAVX2: %v", fm, err)
		}
		hasVADDPD := codeHasVEXOp(code, vexMap0F, 0, 1, vexPP66, 0x58)
		if fm == FloatFast && !hasVADDPD {
			t.Fatalf("multiagg FloatFast expected VADDPD")
		}
		if fm != FloatFast && hasVADDPD {
			t.Fatalf("multiagg %s must NOT emit VADDPD", fm)
		}
		resGot := runAMD64VerifyAndEmu(t, "multiagg/"+fm.String(), p, code, in, EvalResult{})
		if resGot.Count != resWant.Count {
			t.Fatalf("multiagg fm=%s count mismatch: got=%d want=%d", fm, resGot.Count, resWant.Count)
		}
		for _, ai := range []int{1, 4} {
			got := resGot.AggResults[ai].SumF64
			if fm != FloatFast {
				if math.Float64bits(got) != math.Float64bits(1.0) {
					t.Fatalf("multiagg fm=%s agg[%d] sum mismatch: got=%v want=1.0", fm, ai, got)
				}
			} else if math.Float64bits(got) != math.Float64bits(2.0) {
				t.Fatalf("multiagg FloatFast agg[%d] sum mismatch: got=%v want=2.0", ai, got)
			}
		}
		if math.Float64bits(resGot.AggResults[2].MinF64) != math.Float64bits(resWant.AggResults[2].MinF64) ||
			math.Float64bits(resGot.AggResults[3].MaxF64) != math.Float64bits(resWant.AggResults[3].MaxF64) {
			t.Fatalf("multiagg fm=%s min/max mismatch", fm)
		}
	}

	// -0.0, NaN, and ±Inf preservation with filtered-out lanes in FloatStrict / FloatReproducible.
	t.Run("NegZero_NaN_Inf_Filtered", func(t *testing.T) {
		cases := []struct {
			name    string
			col0    []float64
			filt    []float64
			initSum float64
		}{
			{
				name:    "AllNegZero_InitNegZero_PartialFilter",
				col0:    []float64{negZ, negZ, negZ, negZ, negZ},
				filt:    []float64{1, 0, 1, 0, 1},
				initSum: negZ,
			},
			{
				name:    "AllFilteredOut_InitNegZero",
				col0:    []float64{1.0, math.NaN(), math.Inf(1), math.Inf(-1)},
				filt:    []float64{0, 0, 0, 0},
				initSum: negZ,
			},
			{
				name:    "SkipNaNAndInf",
				col0:    []float64{math.NaN(), 1e16, 1, -1e16, 1, math.Inf(1), math.Inf(-1)},
				filt:    []float64{0, 1, 1, 1, 1, 0, 0},
				initSum: 0,
			},
			{
				name:    "KeepNaN",
				col0:    []float64{1, math.NaN(), 2, 3, 4},
				filt:    []float64{1, 1, 1, 1, 1},
				initSum: 0,
			},
			{
				name:    "KeepPosZeroWithInitNegZero",
				col0:    []float64{0.0, negZ, 0.0, negZ},
				filt:    []float64{1, 1, 0, 1},
				initSum: negZ,
			},
		}
		for _, tc := range cases {
			for _, fm := range []FloatMode{FloatStrict, FloatReproducible} {
				for _, sink := range []SinkKind{SinkSumF64, SinkMinMaxSumCountF64} {
					p := &Program{
						NumCols: 2,
						Nodes: []Node{
							F64ColRef(0),
							F64ColRef(1),
							F64Const(0),
							Binary(OpF64Gt, 1, 2),
						},
						ValueNode:  0,
						FilterNode: 3,
						Sink:       sink,
						FloatMode:  fm,
					}
					vp, err := VerifyIR(p)
					if err != nil {
						t.Fatalf("%s Verify: %v", tc.name, err)
					}
					in := &EvalInput{
						RowCount: len(tc.col0),
						F64Cols:  [MaxCols][]float64{tc.col0, tc.filt},
					}
					want := EvalResult{SumF64: tc.initSum}
					if err := EvalInterpreted(p, in, &want); err != nil {
						t.Fatalf("%s EvalInterpreted: %v", tc.name, err)
					}
					code, err := vp.EmitAMD64F64AVX2()
					if err != nil {
						t.Fatalf("%s EmitAMD64F64AVX2: %v", tc.name, err)
					}
					got := runAMD64VerifyAndEmu(t, tc.name+"/"+fm.String(), p, code, in, EvalResult{SumF64: tc.initSum})
					if got.Count != want.Count {
						t.Fatalf("%s/%s sink=%d count mismatch: got=%d want=%d", tc.name, fm, sink, got.Count, want.Count)
					}
					if math.IsNaN(want.SumF64) {
						if !math.IsNaN(got.SumF64) {
							t.Fatalf("%s/%s sink=%d expected NaN got=%v", tc.name, fm, sink, got.SumF64)
						}
					} else if math.Float64bits(got.SumF64) != math.Float64bits(want.SumF64) {
						t.Fatalf("%s/%s sink=%d sum bit mismatch: got=%#016x (%v) want=%#016x (%v)",
							tc.name, fm, sink, math.Float64bits(got.SumF64), got.SumF64, math.Float64bits(want.SumF64), want.SumF64)
					}
				}

				// Same case on SinkMultiAgg with AggSumF64
				pMA := &Program{
					NumCols: 2,
					Nodes: []Node{
						F64ColRef(0),
						F64ColRef(1),
						F64Const(0),
						Binary(OpF64Gt, 1, 2),
					},
					FilterNode: 3, ValueNode: -1,
					Sink:      SinkMultiAgg,
					FloatMode: fm,
					Aggs: []AggSpec{
						{Op: AggSumF64, ValueNode: 0},
						{Op: AggCount, ValueNode: -1},
					},
				}
				vpMA, err := VerifyIR(pMA)
				if err != nil {
					t.Fatalf("%s multiagg Verify: %v", tc.name, err)
				}
				in := &EvalInput{
					RowCount: len(tc.col0),
					F64Cols:  [MaxCols][]float64{tc.col0, tc.filt},
				}
				initWant := EvalResult{}
				initWant.AggResults[0].SumF64 = tc.initSum
				want := initWant
				if err := EvalInterpreted(pMA, in, &want); err != nil {
					t.Fatalf("%s multiagg EvalInterpreted: %v", tc.name, err)
				}
				codeMA, err := vpMA.EmitAMD64F64MultiAggAVX2()
				if err != nil {
					t.Fatalf("%s multiagg EmitAMD64F64MultiAggAVX2: %v", tc.name, err)
				}
				got := runAMD64VerifyAndEmu(t, tc.name+"/multiagg/"+fm.String(), pMA, codeMA, in, initWant)
				if got.Count != want.Count || got.AggResults[1].Count != want.AggResults[1].Count {
					t.Fatalf("%s/%s multiagg count mismatch", tc.name, fm)
				}
				if math.IsNaN(want.AggResults[0].SumF64) {
					if !math.IsNaN(got.AggResults[0].SumF64) {
						t.Fatalf("%s/%s multiagg expected NaN got=%v", tc.name, fm, got.AggResults[0].SumF64)
					}
				} else if math.Float64bits(got.AggResults[0].SumF64) != math.Float64bits(want.AggResults[0].SumF64) {
					t.Fatalf("%s/%s multiagg sum bit mismatch: got=%#016x want=%#016x",
						tc.name, fm, math.Float64bits(got.AggResults[0].SumF64), math.Float64bits(want.AggResults[0].SumF64))
				}
			}
		}
	})

}
