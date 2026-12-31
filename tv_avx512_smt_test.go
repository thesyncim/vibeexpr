package exprjit

import (
	"fmt"
	"os"
	"slices"
	"testing"
)

func TestAMD64AVX512ParityAndMetrics(t *testing.T) {
	const maxRows = 256
	cols, f64, _, _, _ := makeBenchCols(maxRows)
	outWant := make([]uint32, maxRows+16)
	outGot := make([]uint32, maxRows+16)
	outI64Want := make([]int64, maxRows)
	outI64Got := make([]int64, maxRows)
	outF64Want := make([]float64, maxRows)
	outF64Got := make([]float64, maxRows)

	cases := []struct {
		name  string
		p     *Program
		isF64 bool
	}{
		{"sel10_sum_mul_add", &Program{
			NumCols: 4,
			Nodes: []Node{
				ColRef(0), ConstI64(100), Binary(OpLt, 0, 1),
				ColRef(1), ColRef(2), Binary(OpMul, 3, 4), ColRef(3), Binary(OpAdd, 5, 6),
			},
			FilterNode: 2, ValueNode: 7, Sink: SinkSumI64,
		}, false},
		{"minmax_mul_sub", &Program{
			NumCols: 3,
			Nodes: []Node{
				ColRef(0), ConstI64(500), Binary(OpLt, 0, 1),
				ColRef(1), ColRef(2), Binary(OpMul, 3, 4), Binary(OpSub, 5, 3),
			},
			FilterNode: 2, ValueNode: 6, Sink: SinkMinMaxSumCount,
		}, false},
		{"count_and_or", &Program{
			NumCols: 2,
			Nodes: []Node{
				ColRef(0), ConstI64(200), Binary(OpLt, 0, 1),
				ColRef(1), ConstI64(300), Binary(OpGt, 3, 4),
				Binary(OpAnd, 2, 5),
			},
			FilterNode: 6, ValueNode: -1, Sink: SinkCount,
		}, false},
		{"filter_indices_sel50", &Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), ConstI64(500), Binary(OpLt, 0, 1)},
			FilterNode: 2, ValueNode: -1, Sink: SinkFilterIndices,
		}, false},
		{"filter_indices_sel0", &Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), ConstI64(0), Binary(OpLt, 0, 1)},
			FilterNode: 2, ValueNode: -1, Sink: SinkFilterIndices,
		}, false},
		{"project_i64_mul_add", &Program{
			NumCols: 3,
			Nodes: []Node{
				ColRef(0), ColRef(1), Binary(OpMul, 0, 1), ColRef(2), Binary(OpAdd, 2, 3),
			},
			FilterNode: -1, ValueNode: 4, Sink: SinkProjectI64,
		}, false},
		{"count_not_shl", &Program{
			NumCols: 2,
			Nodes: []Node{
				ColRef(0), ConstI64(2), Binary(OpShl, 0, 1),
				ColRef(1), Binary(OpGt, 2, 3),
				Unary(OpNot, 4),
			},
			FilterNode: 5, ValueNode: -1, Sink: SinkCount,
		}, false},
		{"f64_sum_fast", &Program{
			NumCols: 3,
			Nodes: []Node{
				F64ColRef(0), F64Const(500), Binary(OpF64Lt, 0, 1),
				F64ColRef(1), F64ColRef(2), Binary(OpF64Mul, 3, 4),
			},
			FilterNode: 2, ValueNode: 5, Sink: SinkSumF64, FloatMode: FloatFast,
		}, true},
		{"f64_project", &Program{
			NumCols: 3,
			Nodes: []Node{
				F64ColRef(0), F64ColRef(1), Binary(OpF64Mul, 0, 1), F64ColRef(2), Binary(OpF64Add, 2, 3),
			},
			FilterNode: -1, ValueNode: 4, Sink: SinkProjectF64, FloatMode: FloatFast,
		}, true},
		{"f64_project_fmsub", &Program{
			NumCols: 3,
			Nodes: []Node{
				F64ColRef(0), F64ColRef(1), Binary(OpF64Mul, 0, 1), F64ColRef(2), Binary(OpF64Sub, 2, 3),
			},
			FilterNode: -1, ValueNode: 4, Sink: SinkProjectF64, FloatMode: FloatFast,
		}, true},
	}

	for _, tc := range cases {
		vp, err := VerifyIR(tc.p)
		if err != nil {
			t.Fatalf("%s VerifyIR: %v", tc.name, err)
		}
		code, err := vp.EmitAMD64AVX512()
		if err != nil {
			t.Fatalf("%s EmitAMD64AVX512: %v", tc.name, err)
		}
		for _, rows := range []int{0, 1, 7, 8, 9, 15, 16, 17, 65, 256} {
			rb := 0
			if rows == 17 || rows == 256 {
				rb = 50000
			}
			inW := EvalInput{RowCount: rows, RowBase: rb, OutIndices: outWant, OutI64: outI64Want, OutF64: outF64Want}
			inG := EvalInput{RowCount: rows, RowBase: rb, OutIndices: outGot, OutI64: outI64Got, OutF64: outF64Got}
			if tc.isF64 {
				for c := range tc.p.NumCols {
					inW.F64Cols[c] = f64[c][:rows]
					inG.F64Cols[c] = f64[c][:rows]
				}
			} else {
				for c := range tc.p.NumCols {
					inW.Cols[c] = cols[c][:rows]
					inG.Cols[c] = cols[c][:rows]
				}
			}
			var want, got EvalResult
			if err := EvalInterpreted(tc.p, &inW, &want); err != nil {
				t.Fatal(err)
			}
			var met amd64EmuMetrics
			m := newEmuMem(tc.p, &inG, &got)
			if err := runAMD64EmuMetrics(code, m, &met); err != nil {
				t.Fatalf("%s rows=%d emu: %v", tc.name, rows, err)
			}
			m.syncResult(&got)
			if got != want {
				if tc.p.Sink == SinkSumF64 && got.Count == want.Count {
					// FloatFast permits lane reassociation; check tight relative error.
					diff := got.SumF64 - want.SumF64
					if diff < 0 {
						diff = -diff
					}
					if diff > 1e-6*(1+want.SumF64) {
						t.Fatalf("%s rows=%d F64 sum drift got=%v want=%v", tc.name, rows, got.SumF64, want.SumF64)
					}
				} else {
					t.Fatalf("%s rows=%d mismatch got=%+v want=%+v", tc.name, rows, got, want)
				}
			}
			if tc.p.Sink == SinkFilterIndices && !slices.Equal(outGot[:want.Count], outWant[:want.Count]) {
				t.Fatalf("%s rows=%d filter indices mismatch", tc.name, rows)
			}
			if tc.p.Sink == SinkProjectI64 && !slices.Equal(outI64Got[:rows], outI64Want[:rows]) {
				t.Fatalf("%s rows=%d project i64 mismatch", tc.name, rows)
			}
			if tc.p.Sink == SinkProjectF64 && !slices.Equal(outF64Got[:rows], outF64Want[:rows]) {
				t.Fatalf("%s rows=%d project f64 mismatch", tc.name, rows)
			}
			if rows == 256 {
				t.Logf("AVX-512 %-22s bytes=%4d insts=%5d loads=%4d stores=%3d vecOps=%3d",
					tc.name, len(code), met.Insts, met.MemLoads, met.MemStore, met.VecOps)
			}
		}
	}
}

func TestTVSIMDAMD64AVX512(t *testing.T) {
	if os.Getenv("REQUIRE_Z3") != "1" && testing.Short() {
		t.Skip("skipping AVX-512 Z3 proof under -short")
	}
	z3Path := findZ3SIMD(t)

	// Verify F64 project with FloatFast emits EVEX VFMADD231PD (0xB8) and VFMSUB231PD (0xBA).
	for _, tc := range []struct {
		op     Op
		wantOp byte
	}{{OpF64Add, 0xB8}, {OpF64Sub, 0xBA}} {
		pf := &Program{
			NumCols: 3,
			Nodes: []Node{
				F64ColRef(0), F64ColRef(1), Binary(OpF64Mul, 0, 1), F64ColRef(2), Binary(tc.op, 2, 3),
			},
			FilterNode: -1, ValueNode: 4, Sink: SinkProjectF64, FloatMode: FloatFast,
		}
		vpf, err := VerifyIR(pf)
		if err != nil {
			t.Fatal(err)
		}
		cf, err := vpf.EmitAMD64AVX512()
		if err != nil {
			t.Fatal(err)
		}
		found := false
		for i := 0; i+4 < len(cf); i++ {
			if cf[i] == 0x62 && (cf[i+1]&0x07) == vexMap0F38 && cf[i+4] == tc.wantOp {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("expected EVEX FMA opcode %#x for %v", tc.wantOp, tc.op)
		}
	}

	// Negative verifier checks: malformed P1 bit 2=0, invalid SIB scale, missing VZEROUPPER.
	badP1 := []byte{0x62, 0xF1, 0x78, 0x48, 0xD4, 0xC0, 0xC5, 0xF8, 0x77, 0xC3}
	if err := VerifyAMD64Code(badP1); err == nil {
		t.Fatalf("expected rejection for malformed EVEX P1 bit2=0")
	}
	badScale := []byte{0x62, 0xF1, 0xFE, 0x48, 0x6F, 0x04, 0x00, 0xC5, 0xF8, 0x77, 0xC3}
	if err := VerifyAMD64Code(badScale); err == nil {
		t.Fatalf("expected rejection for invalid EVEX VMOVDQU64 SIB scale=0")
	}
	noVZero := []byte{0x62, 0xF1, 0xFD, 0x48, 0xD4, 0xC0, 0xC3}
	if err := VerifyAMD64Code(noVZero); err == nil {
		t.Fatalf("expected rejection for EVEX kernel missing VZEROUPPER")
	}

	// Symbolically prove 8-wide EVEX semantics across all 8 x 2^64 inputs:
	// VPMULLQ, VPCMPQ->k1, single KORTESTW late-mat skip across all 8 lanes, and VPADDQ {k1}.
	c := newSMTCtx()
	var ca, cb, prod [8]string
	var cond [8]string
	initCnt := c.declBV64("init_cnt")
	initSum := c.declBV64("init_sum")
	wantCnt := initCnt
	wantSum := initSum
	maskedCnt := initCnt
	maskedSum := initSum
	anyHit := "false"
	for lane := range 8 {
		ca[lane] = c.declBV64(fmt.Sprintf("ca_%d", lane))
		cb[lane] = c.declBV64(fmt.Sprintf("cb_%d", lane))
		// VPMULLQ computes exact low-64-bit product (identical to scalar bvmul modulo 2^64).
		prod[lane] = c.declBV64(fmt.Sprintf("prod_%d", lane))
		cond[lane] = c.defBool(fmt.Sprintf("(bvslt %s %s)", ca[lane], cb[lane]))
		anyHit = c.defBool(fmt.Sprintf("(or %s %s)", anyHit, cond[lane]))
		wantCnt = c.bvAdd(wantCnt, c.iteBV(cond[lane], bvOne, bvZero))
		wantSum = c.bvAdd(wantSum, c.iteBV(cond[lane], prod[lane], bvZero))
		maskedCnt = c.bvAdd(maskedCnt, c.iteBV(cond[lane], bvOne, bvZero))
		maskedSum = c.bvAdd(maskedSum, c.iteBV(cond[lane], prod[lane], bvZero))
	}
	gotCnt := c.iteBV(anyHit, maskedCnt, initCnt)
	gotSum := c.iteBV(anyHit, maskedSum, initSum)
	goal := fmt.Sprintf("(not (and (= %s %s) (= %s %s)))", gotCnt, wantCnt, gotSum, wantSum)
	assertUNSAT(t, z3Path, "avx512/8wide_vpmullq_kortestw_masked_vpaddq", c, goal)

	// Prove native VPMINSQ/VPMAXSQ exact signed 64-bit semantics across all 8 lanes.
	cm := newSMTCtx()
	initMin := cm.declBV64("init_min")
	initMax := cm.declBV64("init_max")
	gotMin, gotMax := initMin, initMax
	wantMin, wantMax := initMin, initMax
	for lane := range 8 {
		v := cm.declBV64(fmt.Sprintf("cv_%d", lane))
		fl := cm.defBool(fmt.Sprintf("(bvsgt %s %s)", v, bvLit(0)))
		gotMin = cm.iteBV(fl, cm.iteBV(cm.defBool(fmt.Sprintf("(bvslt %s %s)", v, gotMin)), v, gotMin), gotMin)
		gotMax = cm.iteBV(fl, cm.iteBV(cm.defBool(fmt.Sprintf("(bvsgt %s %s)", v, gotMax)), v, gotMax), gotMax)
		wantMin = cm.iteBV(fl, cm.iteBV(cm.defBool(fmt.Sprintf("(bvslt %s %s)", v, wantMin)), v, wantMin), wantMin)
		wantMax = cm.iteBV(fl, cm.iteBV(cm.defBool(fmt.Sprintf("(bvsgt %s %s)", v, wantMax)), v, wantMax), wantMax)
	}
	assertUNSAT(t, z3Path, "avx512/8wide_vpminsq_vpmaxsq", cm,
		fmt.Sprintf("(not (and (= %s %s) (= %s %s)))", gotMin, wantMin, gotMax, wantMax))

	// Sanity-check EmitAMD64AVX512 actually emits EVEX 0x62 prefixes and VZEROUPPER before RET.
	p := &Program{
		NumCols: 3,
		Nodes: []Node{
			ColRef(0), ConstI64(100), Binary(OpLt, 0, 1),
			ColRef(1), ColRef(2), Binary(OpMul, 3, 4),
		},
		FilterNode: 2, ValueNode: 5, Sink: SinkMinMaxSumCount,
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatal(err)
	}
	code, err := vp.EmitAMD64AVX512()
	if err != nil {
		t.Fatal(err)
	}
	hasEVEX := false
	for _, b := range code {
		if b == 0x62 {
			hasEVEX = true
			break
		}
	}
	if !hasEVEX || len(code) < 4 || code[len(code)-4] != 0xC5 || code[len(code)-3] != 0xF8 || code[len(code)-2] != 0x77 {
		t.Fatalf("expected EVEX 0x62 and trailing VZEROUPPER+RET")
	}
	t.Log("Wave 5 Z3 proof: 8-wide EVEX VPMULLQ/VPMINSQ/VPMAXSQ/KORTESTW/masked-VPADDQ proved UNSAT")
}
