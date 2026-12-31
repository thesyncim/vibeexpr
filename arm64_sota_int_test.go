package exprjit

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

func sotaCheckProgram(t *testing.T, label string, p *Program, in *EvalInput, checkEmu, checkNullNEON, checkNoNullNEON bool) {
	t.Helper()
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatalf("%s VerifyIR: %v", label, err)
	}
	cloneIn := func(src *EvalInput) EvalInput {
		dst := *src
		if len(src.OutI64) > 0 {
			dst.OutI64 = make([]int64, len(src.OutI64))
		}
		if len(src.OutIndices) > 0 {
			dst.OutIndices = make([]uint32, len(src.OutIndices))
		}
		if len(src.OutBitmask) > 0 {
			dst.OutBitmask = make([]uint64, len(src.OutBitmask))
		}
		if len(src.OutNulls) > 0 {
			dst.OutNulls = make([]uint64, len(src.OutNulls))
		}
		return dst
	}
	assertOutputs := func(kind string, gotIn, wantIn *EvalInput, got, want *EvalResult) {
		t.Helper()
		assertEvalEqual(t, label+"-"+kind, p, wantIn, got, want)
		if p.Sink == SinkProjectI64 {
			for r := range wantIn.RowCount {
				if gotIn.OutI64[r] != wantIn.OutI64[r] {
					t.Fatalf("%s-%s OutI64[%d]: got %d (%#x) want %d (%#x)", label, kind, r, gotIn.OutI64[r], uint64(gotIn.OutI64[r]), wantIn.OutI64[r], uint64(wantIn.OutI64[r]))
				}
			}
		}
		if p.Sink == SinkFilterIndices {
			for r := range int(want.Count) {
				if gotIn.OutIndices[r] != wantIn.OutIndices[r] {
					t.Fatalf("%s-%s OutIndices[%d]: got %d want %d", label, kind, r, gotIn.OutIndices[r], wantIn.OutIndices[r])
				}
			}
		}
		if p.Sink == SinkFilterBitmask {
			nWords := (wantIn.RowCount + 63) >> 6
			for w := range nWords {
				if gotIn.OutBitmask[w] != wantIn.OutBitmask[w] {
					t.Fatalf("%s-%s OutBitmask[%d]: got %#x want %#x", label, kind, w, gotIn.OutBitmask[w], wantIn.OutBitmask[w])
				}
			}
		}
	}

	wantIn := cloneIn(in)
	var want EvalResult
	if err := EvalInterpreted(p, &wantIn, &want); err != nil {
		t.Fatalf("%s interp: %v", label, err)
	}

	runVariant := func(kind string, words []uint32, raw []byte) {
		t.Helper()
		if checkEmu {
			eIn := cloneIn(in)
			var eRes EvalResult
			mem := newARM64EmuMem(p, &eIn, &eRes)
			if err := runARM64EmuMem(words, mem); err != nil {
				t.Fatalf("%s-%s emu: %v", label, kind, err)
			}
			mem.syncResult(&eRes)
			assertOutputs(kind+"-emu", &eIn, &wantIn, &eRes, &want)
		}
		nIn := cloneIn(in)
		var nRes EvalResult
		ranNative := false
		if err := runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			ranNative = true
			if err := eval(&nIn, &nRes); err != nil {
				t.Fatalf("%s-%s native: %v", label, kind, err)
			}
		}); err != nil {
			t.Fatalf("%s-%s runARM64NativePair: %v", label, kind, err)
		}
		if ranNative {
			assertOutputs(kind+"-native", &nIn, &wantIn, &nRes, &want)
		}
	}

	if checkNoNullNEON {
		w, raw, err := vp.EmitARM64NEON()
		if err != nil {
			t.Fatalf("%s EmitARM64NEON: %v", label, err)
		}
		runVariant("neon", w, raw)
	}
	if checkNullNEON {
		w, raw, err := vp.EmitARM64NEONNullable()
		if err != nil {
			t.Fatalf("%s EmitARM64NEONNullable: %v", label, err)
		}
		runVariant("neon-null", w, raw)
	}
}

func TestARM64SOTAIntMul(t *testing.T) {
	edges := []int64{
		math.MinInt64, math.MinInt64 + 1, math.MaxInt64, math.MaxInt64 - 1,
		-1, 0, 1, 2, -2, 7, -7, 100, -100,
		0xFFFFFFFF, 0x100000000, 0x100000001, -0x100000001,
		0x123456789ABCDEF, -0x123456789ABCDEF,
	}
	rng := rand.New(rand.NewPCG(42, 1001))
	nRows := 131
	price := make([]int64, nRows)
	qty := make([]int64, nRows)
	disc := make([]int64, nRows)
	for i := range nRows {
		if i < len(edges) {
			price[i] = edges[i]
			qty[i] = edges[(i*5+3)%len(edges)]
			disc[i] = edges[(i*7+1)%len(edges)]
		} else {
			price[i] = int64(rng.Uint64())
			qty[i] = int64(rng.Uint64())
			disc[i] = int64(rng.Uint64())
		}
	}

	cases := []struct {
		name  string
		p     *Program
		multi bool
	}{
		{
			name: "ColMulCol_Project",
			p: &Program{
				NumCols:    2,
				Nodes:      []Node{ColRef(0), ColRef(1), Binary(OpMul, 0, 1)},
				FilterNode: -1,
				ValueNode:  2,
				Sink:       SinkProjectI64,
			},
		},
		{
			name: "Square_Project",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), Binary(OpMul, 0, 0)},
				FilterNode: -1,
				ValueNode:  1,
				Sink:       SinkProjectI64,
			},
		},
		{
			name: "PriceQtyMinusDiscount_Sum",
			p: &Program{
				NumCols: 3,
				Nodes: []Node{
					ColRef(0), ColRef(1), ColRef(2),
					Binary(OpMul, 0, 1),
					Binary(OpSub, 3, 2),
					ConstI64(0),
					Binary(OpGt, 4, 5),
				},
				FilterNode: 6,
				ValueNode:  4,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "PriceQtyMinusDiscount_MinMax",
			p: &Program{
				NumCols: 3,
				Nodes: []Node{
					ColRef(0), ColRef(1), ColRef(2),
					Binary(OpMul, 0, 1),
					Binary(OpSub, 3, 2),
				},
				FilterNode: -1,
				ValueNode:  4,
				Sink:       SinkMinMaxSumCount,
			},
		},
		{
			name: "MulConstSmall_Right",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), ConstI64(0x12345679), Binary(OpMul, 0, 1)},
				FilterNode: -1,
				ValueNode:  2,
				Sink:       SinkProjectI64,
			},
		},
		{
			name: "MulConstLarge_Left",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ConstI64(-0x123456789ABCDEF), ColRef(0), Binary(OpMul, 0, 1)},
				FilterNode: -1,
				ValueNode:  2,
				Sink:       SinkProjectI64,
			},
		},
		{
			name: "MulConstZero",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), ConstI64(0), Binary(OpMul, 0, 1)},
				FilterNode: -1,
				ValueNode:  2,
				Sink:       SinkProjectI64,
			},
		},
		{
			name: "MulParam",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), ParamI64(0), Binary(OpMul, 0, 1)},
				FilterNode: -1,
				ValueNode:  2,
				Sink:       SinkProjectI64,
			},
		},
		{
			name: "MulParamByParam",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), ParamI64(0), ParamI64(1), Binary(OpMul, 1, 2), Binary(OpAdd, 0, 3)},
				FilterNode: -1,
				ValueNode:  4,
				Sink:       SinkProjectI64,
			},
		},
		{
			name: "MultiAgg_PriceQtyDiscount",
			p: &Program{
				NumCols: 3,
				Nodes: []Node{
					ColRef(0), ColRef(1), ColRef(2),
					Binary(OpMul, 0, 1),
					Binary(OpSub, 3, 2),
					ConstI64(0),
					Binary(OpGt, 4, 5),
				},
				FilterNode: 6,
				ValueNode:  -1,
				Sink:       SinkMultiAgg,
				Aggs: []AggSpec{
					{Op: AggCount, ValueNode: -1},
					{Op: AggSumI64, ValueNode: 4},
					{Op: AggMinI64, ValueNode: 4},
					{Op: AggMaxI64, ValueNode: 4},
				},
			},
			multi: true,
		},
		{
			name: "MultiAgg_MulConst",
			p: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(0), ConstI64(1000003), Binary(OpMul, 0, 1),
					ColRef(1), ConstI64(-0x1E3779B97F4A7C15), Binary(OpMul, 3, 4),
				},
				FilterNode: -1,
				ValueNode:  -1,
				Sink:       SinkMultiAgg,
				Aggs: []AggSpec{
					{Op: AggSumI64, ValueNode: 2},
					{Op: AggSumI64, ValueNode: 5},
				},
			},
			multi: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for _, rows := range []int{0, 1, 2, 3, 4, 5, 19, 64, 131} {
				in := EvalInput{
					RowCount: rows,
					Cols:     [MaxCols][]int64{0: price[:rows], 1: qty[:rows], 2: disc[:rows]},
				}
				in.ParamsI64[0] = -0x0123456789ABCDEF
				in.ParamsI64[1] = 0x7FFFFFFFFFFFFFF1
				if tc.p.Sink == SinkProjectI64 {
					in.OutI64 = make([]int64, rows)
				}
				if tc.multi {
					vp, err := VerifyIR(tc.p)
					if err != nil {
						t.Fatal(err)
					}
					if !vp.isNEONMultiAggEligible() {
						t.Fatalf("expected isNEONMultiAggEligible=true for %s", tc.name)
					}
					w, raw, err := vp.EmitARM64MultiAggNEONForTest()
					if err != nil {
						t.Fatalf("emitARM64MultiAggNEON: %v", err)
					}
					var want, gotEmu, gotNat EvalResult
					if err := EvalInterpreted(tc.p, &in, &want); err != nil {
						t.Fatal(err)
					}
					mem := newARM64EmuMem(tc.p, &in, &gotEmu)
					if err := runARM64EmuMem(w, mem); err != nil {
						t.Fatalf("emu rows=%d: %v", rows, err)
					}
					mem.syncResult(&gotEmu)
					assertEvalEqual(t, fmt.Sprintf("%s-multi-emu-%d", tc.name, rows), tc.p, &in, &gotEmu, &want)

					ranNative := false
					if err := runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
						ranNative = true
						if err := eval(&in, &gotNat); err != nil {
							t.Fatalf("native rows=%d: %v", rows, err)
						}
					}); err != nil {
						t.Fatal(err)
					}
					if ranNative {
						assertEvalEqual(t, fmt.Sprintf("%s-multi-nat-%d", tc.name, rows), tc.p, &in, &gotNat, &want)
					}
					// Also verify EmitARM64NEONNullable for SinkMultiAgg when not filtered-only edge.
					sotaCheckProgram(t, fmt.Sprintf("%s-null-%d", tc.name, rows), tc.p, &in, true, true, false)
					continue
				}
				// No-null path: both EmitARM64NEON and EmitARM64NEONNullable.
				checkNull := tc.p.Sink != SinkProjectI64
				sotaCheckProgram(t, fmt.Sprintf("%s-nn-%d", tc.name, rows), tc.p, &in, true, checkNull, true)
				// Sparse NULL path on EmitARM64NEONNullable.
				if checkNull && rows > 0 {
					nIn := in
					nIn.ColNulls[0] = makeTestNulls(rows, 11+uint64(rows), 25)
					nIn.ColNulls[1] = makeTestNulls(rows, 29+uint64(rows), 25)
					nIn.ColNulls[2] = makeTestNulls(rows, 47+uint64(rows), 15)
					sotaCheckProgram(t, fmt.Sprintf("%s-spnull-%d", tc.name, rows), tc.p, &nIn, true, true, false)
				}
			}
		})
	}
}

func (vp *VerifiedProgram) EmitARM64MultiAggNEONForTest() ([]uint32, []byte, error) {
	return vp.emitARM64MultiAggNEON()
}

func TestARM64SOTAIntInBitset64(t *testing.T) {
	vals := []int64{
		math.MinInt64, math.MinInt64 + 1, math.MinInt64 + 63, math.MinInt64 + 64,
		-129, -128, -65, -64, -63, -32, -2, -1,
		0, 1, 2, 3, 7, 15, 31, 32, 62, 63, 64, 65, 99, 100, 127, 128, 163, 164, 255, 256, 257,
		1000, math.MaxInt64 - 64, math.MaxInt64 - 63, math.MaxInt64 - 1, math.MaxInt64,
	}
	for len(vals) < 131 {
		vals = append(vals, int64(len(vals)-20))
	}

	specs := []struct {
		name string
		imm  int64
		mask uint64
	}{
		{"StatusZeroBase", 0, (1 << 1) | (1 << 3) | (1 << 7) | (1 << 15) | (1 << 31) | (1 << 63)},
		{"NonZeroBase100", 100, 0x80000000_00000001 | (1 << 27) | (1 << 28)},
		{"NegativeBase", -64, 0xAAAAAAAAAAAAAAAA},
		{"MinInt64Base", math.MinInt64, 0x80000000_00000003},
		{"MaxInt64Window", math.MaxInt64 - 63, 0x80000000_00000001},
		{"EmptyMask", 5, 0},
		{"AllOnesMask", 0, ^uint64(0)},
	}
	for _, sp := range specs {
		t.Run(sp.name, func(t *testing.T) {
			for _, sink := range []SinkKind{SinkCount, SinkSumI64, SinkFilterBitmask, SinkFilterIndices} {
				for _, rows := range []int{0, 1, 2, 3, 4, 5, 37, 64, 131} {
					p := &Program{
						NumCols:    1,
						Nodes:      []Node{ColRef(0), {Op: OpInBitset64, A: 0, B: -1, C: -1, Imm: sp.imm, Mask: sp.mask}},
						FilterNode: 1,
						ValueNode:  0,
						Sink:       sink,
					}
					if sink == SinkCount || sink == SinkFilterBitmask || sink == SinkFilterIndices {
						p.ValueNode = -1
					}
					in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: vals[:rows]}}
					switch sink {
					case SinkFilterIndices:
						in.OutIndices = make([]uint32, rows)
					case SinkFilterBitmask:
						in.OutBitmask = make([]uint64, (rows+63)>>6)
					}
					sotaCheckProgram(t, fmt.Sprintf("%s-%d-nn-%d", sp.name, sink, rows), p, &in, true, true, true)
					if rows > 0 {
						nIn := in
						nIn.ColNulls[0] = makeTestNulls(rows, 99+uint64(rows), 30)
						sotaCheckProgram(t, fmt.Sprintf("%s-%d-null-%d", sp.name, sink, rows), p, &nIn, true, true, false)
					}
				}
			}
		})
	}
}

func TestARM64SOTAIntDivModConst(t *testing.T) {
	dividends := []int64{
		math.MinInt64, math.MinInt64 + 1, math.MinInt64 + 2,
		-1000000007, -86401, -86400, -86399, -100, -65, -64, -63, -8, -7, -6, -3, -2, -1,
		0, 1, 2, 3, 6, 7, 8, 63, 64, 65, 100, 86399, 86400, 86401, 1000000007,
		math.MaxInt64 - 2, math.MaxInt64 - 1, math.MaxInt64,
	}
	rng := rand.New(rand.NewPCG(777, 888))
	for len(dividends) < 133 {
		dividends = append(dividends, int64(rng.Uint64()))
	}

	divisors := []int64{
		1, -1, 2, -2, 3, -3, 7, -7, 8, -8, 10, -10, 64, -64, 100, -100,
		86400, -86400, 1 << 31, 1 << 32, 1 << 62, -(1 << 62),
		math.MaxInt64, -math.MaxInt64, math.MinInt64, math.MinInt64 + 1,
	}

	for _, d := range divisors {
		for _, op := range []Op{OpDivConst, OpModConst} {
			opName := "div"
			if op == OpModConst {
				opName = "mod"
			}
			t.Run(fmt.Sprintf("%s_%d", opName, d), func(t *testing.T) {
				p := &Program{
					NumCols:    1,
					Nodes:      []Node{ColRef(0), {Op: op, A: 0, B: -1, C: -1, Imm: d}},
					FilterNode: -1,
					ValueNode:  1,
					Sink:       SinkProjectI64,
				}
				pSum := &Program{
					NumCols:    1,
					Nodes:      []Node{ColRef(0), {Op: op, A: 0, B: -1, C: -1, Imm: d}},
					FilterNode: -1,
					ValueNode:  1,
					Sink:       SinkSumI64,
				}
				for _, rows := range []int{0, 1, 2, 3, 4, 5, 133} {
					in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: dividends[:rows]}, OutI64: make([]int64, rows)}
					sotaCheckProgram(t, fmt.Sprintf("%s_%d_proj_%d", opName, d, rows), p, &in, true, false, true)
					inSum := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: dividends[:rows]}}
					sotaCheckProgram(t, fmt.Sprintf("%s_%d_sum_%d", opName, d, rows), pSum, &inSum, true, true, true)
					if rows > 0 {
						inNull := inSum
						inNull.ColNulls[0] = makeTestNulls(rows, uint64(d)^uint64(rows), 35)
						sotaCheckProgram(t, fmt.Sprintf("%s_%d_null_%d", opName, d, rows), pSum, &inNull, true, true, false)
					}
				}
			})
		}
	}

	// Shared divSlot: ts / 86400 and ts % 86400 in the same program + ts % 7 filter.
	t.Run("SharedDivSlot_DayAndRemainder", func(t *testing.T) {
		p := &Program{
			NumCols: 1,
			Nodes: []Node{
				ColRef(0),
				{Op: OpDivConst, A: 0, B: -1, C: -1, Imm: 86400},
				{Op: OpModConst, A: 0, B: -1, C: -1, Imm: 86400},
				{Op: OpModConst, A: 0, B: -1, C: -1, Imm: 7},
				ConstI64(0),
				Binary(OpEq, 3, 4),
				Binary(OpAdd, 1, 2),
			},
			FilterNode: 5,
			ValueNode:  6,
			Sink:       SinkMinMaxSumCount,
		}
		in := EvalInput{RowCount: len(dividends), Cols: [MaxCols][]int64{0: dividends}}
		sotaCheckProgram(t, "shared-nn", p, &in, true, true, true)
		in.ColNulls[0] = makeTestNulls(len(dividends), 12345, 20)
		sotaCheckProgram(t, "shared-null", p, &in, true, true, false)
	})

	// Randomized fuzz loop (race-scaled).
	iters := scaleRaceIters(64)
	for iter := range iters {
		d := int64(rng.Uint64())
		if d == 0 {
			d = 1
		}
		op := OpDivConst
		if iter&1 != 0 {
			op = OpModConst
		}
		rows := 1 + rng.IntN(64)
		col := make([]int64, rows)
		col[0] = math.MinInt64
		if rows > 1 {
			col[1] = math.MaxInt64
		}
		for r := 2; r < rows; r++ {
			col[r] = int64(rng.Uint64())
		}
		p := &Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), {Op: op, A: 0, B: -1, C: -1, Imm: d}},
			FilterNode: -1,
			ValueNode:  1,
			Sink:       SinkSumI64,
		}
		in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: col}}
		if iter&2 != 0 {
			in.ColNulls[0] = makeTestNulls(rows, uint64(iter+1), 25)
			sotaCheckProgram(t, fmt.Sprintf("fuzz-%d", iter), p, &in, false, true, false)
		} else {
			sotaCheckProgram(t, fmt.Sprintf("fuzz-%d", iter), p, &in, false, true, true)
		}
	}
}

func TestARM64SOTAIntPrefetchAndBranchlessFilterIndices(t *testing.T) {
	hasPRFM := func(words []uint32) bool {
		for _, w := range words {
			if (w & 0xFFE0FC00) == 0xF8A07800 {
				return true
			}
		}
		return false
	}

	// 1. PRFM emitted & emulator bounds-checked across edge row counts around neonPrefetchRows=32.
	pNEON := &Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(0), ColRef(1), Binary(OpMul, 0, 1)},
		FilterNode: -1,
		ValueNode:  2,
		Sink:       SinkSumI64,
	}
	vpN, err := VerifyIR(pNEON)
	if err != nil {
		t.Fatal(err)
	}
	wN, _, err := vpN.EmitARM64NEON()
	if err != nil {
		t.Fatal(err)
	}
	if hasPRFM(wN) {
		t.Fatalf("expected Wave 3 EmitARM64NEON to drop redundant per-4-row PRFM guard")
	}

	pMA := &Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(0), ColRef(1), Binary(OpAdd, 0, 1)},
		FilterNode: -1,
		ValueNode:  -1,
		Sink:       SinkMultiAgg,
		Aggs:       []AggSpec{{Op: AggSumI64, ValueNode: 2}},
	}
	vpMA, err := VerifyIR(pMA)
	if err != nil {
		t.Fatal(err)
	}
	wMA, _, err := vpMA.EmitARM64MultiAggNEONForTest()
	if err != nil {
		t.Fatal(err)
	}
	if !hasPRFM(wMA) {
		t.Fatalf("expected PRFM PLDL1KEEP in 4-row unrolled emitARM64MultiAggNEON")
	}

	for _, rows := range []int{0, 1, 2, 3, 4, 5, 31, 32, 33, 34, 35, 36, 63, 64, 65, 131} {
		c0 := make([]int64, rows)
		c1 := make([]int64, rows)
		for r := range rows {
			c0[r] = int64(r + 1)
			c1[r] = int64(r*3 - 10)
		}
		in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: c0, 1: c1}}
		sotaCheckProgram(t, fmt.Sprintf("pf-neon-%d", rows), pNEON, &in, true, false, true)
		var want, got EvalResult
		if err := EvalInterpreted(pMA, &in, &want); err != nil {
			t.Fatal(err)
		}
		mem := newARM64EmuMem(pMA, &in, &got)
		if err := runARM64EmuMem(wMA, mem); err != nil {
			t.Fatalf("pf-ma-%d emu: %v", rows, err)
		}
		mem.syncResult(&got)
		assertEvalEqual(t, fmt.Sprintf("pf-ma-%d", rows), pMA, &in, &got, &want)
	}

	// 2. Branchless SinkFilterIndices in EmitARM64NEONNullable across selectivities.
	pIdx := &Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), ConstI64(50), Binary(OpLt, 0, 1)},
		FilterNode: 2,
		ValueNode:  -1,
		Sink:       SinkFilterIndices,
	}
	for _, tc := range []struct {
		name string
		gen  func(r int) int64
		pct  float64
	}{
		{"0pct", func(int) int64 { return 100 }, 0},
		{"1pct", func(r int) int64 {
			if r%100 == 0 {
				return 1
			}
			return 100
		}, 10},
		{"50pct", func(r int) int64 { return int64((r * 37) % 100) }, 15},
		{"99pct", func(r int) int64 {
			if r%100 == 0 {
				return 100
			}
			return 1
		}, 5},
		{"100pct", func(int) int64 { return 1 }, 0},
	} {
		t.Run("FilterIndices_"+tc.name, func(t *testing.T) {
			for _, rows := range []int{0, 1, 2, 3, 4, 17, 131} {
				c0 := make([]int64, rows)
				for r := range rows {
					c0[r] = tc.gen(r)
				}
				in := EvalInput{
					RowCount:   rows,
					RowBase:    1000,
					Cols:       [MaxCols][]int64{0: c0},
					OutIndices: make([]uint32, rows),
				}
				if tc.pct > 0 && rows > 0 {
					in.ColNulls[0] = makeTestNulls(rows, 555+uint64(rows), tc.pct)
				}
				sotaCheckProgram(t, fmt.Sprintf("idx-%s-%d", tc.name, rows), pIdx, &in, true, true, false)
			}
		})
	}
}

func benchARM64SOTAInt(b *testing.B, p *Program, in *EvalInput, useNullNEON, useMultiAgg bool) {
	b.Helper()
	vp, err := VerifyIR(p)
	if err != nil {
		b.Fatal(err)
	}
	var raw []byte
	switch {
	case useMultiAgg:
		_, raw, err = vp.EmitARM64MultiAggNEONForTest()
	case useNullNEON:
		_, raw, err = vp.EmitARM64NEONNullable()
	default:
		_, raw, err = vp.EmitARM64NEON()
	}
	if err != nil {
		b.Fatal(err)
	}
	b.Run("interp", func(b *testing.B) {
		var res EvalResult
		b.SetBytes(int64(in.RowCount * 8))
		b.ResetTimer()
		for range b.N {
			res = EvalResult{}
			_ = EvalInterpreted(p, in, &res)
		}
	})
	b.Run("neon", func(b *testing.B) {
		var res EvalResult
		err := runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			b.SetBytes(int64(in.RowCount * 8))
			b.ResetTimer()
			for range b.N {
				res = EvalResult{}
				_ = eval(in, &res)
			}
		})
		if err != nil {
			b.Fatal(err)
		}
	})
}

func BenchmarkARM64SOTAInt(b *testing.B) {
	const n = 16384
	rng := rand.New(rand.NewPCG(1, 2))
	price := make([]int64, n)
	qty := make([]int64, n)
	disc := make([]int64, n)
	ts := make([]int64, n)
	status := make([]int64, n)
	for i := range n {
		price[i] = int64(rng.IntN(100000)) + 1
		qty[i] = int64(rng.IntN(50)) + 1
		disc[i] = int64(rng.IntN(500))
		ts[i] = int64(rng.IntN(2_000_000_000))
		status[i] = int64(rng.IntN(64))
	}

	b.Run("PriceQtyDiscount_Sum", func(b *testing.B) {
		p := &Program{
			NumCols:    3,
			Nodes:      []Node{ColRef(0), ColRef(1), ColRef(2), Binary(OpMul, 0, 1), Binary(OpSub, 3, 2)},
			FilterNode: -1,
			ValueNode:  4,
			Sink:       SinkSumI64,
		}
		in := EvalInput{RowCount: n, Cols: [MaxCols][]int64{0: price, 1: qty, 2: disc}}
		benchARM64SOTAInt(b, p, &in, false, false)
	})
	b.Run("TsDiv86400_Sum", func(b *testing.B) {
		p := &Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), {Op: OpDivConst, A: 0, B: -1, C: -1, Imm: 86400}},
			FilterNode: -1,
			ValueNode:  1,
			Sink:       SinkSumI64,
		}
		in := EvalInput{RowCount: n, Cols: [MaxCols][]int64{0: ts}}
		benchARM64SOTAInt(b, p, &in, false, false)
	})
	b.Run("TsMod7_Count", func(b *testing.B) {
		p := &Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), {Op: OpModConst, A: 0, B: -1, C: -1, Imm: 7}, ConstI64(0), Binary(OpEq, 1, 2)},
			FilterNode: 3,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		in := EvalInput{RowCount: n, Cols: [MaxCols][]int64{0: ts}}
		benchARM64SOTAInt(b, p, &in, false, false)
	})
	b.Run("StatusInBitset64_Count", func(b *testing.B) {
		p := &Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), {Op: OpInBitset64, A: 0, B: -1, C: -1, Imm: 0, Mask: (1 << 1) | (1 << 3) | (1 << 7) | (1 << 15) | (1 << 31) | (1 << 63)}},
			FilterNode: 1,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		in := EvalInput{RowCount: n, Cols: [MaxCols][]int64{0: status}}
		benchARM64SOTAInt(b, p, &in, false, false)
	})
	b.Run("NullableFilterIndices_50pct", func(b *testing.B) {
		p := &Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), ConstI64(32), Binary(OpLt, 0, 1)},
			FilterNode: 2,
			ValueNode:  -1,
			Sink:       SinkFilterIndices,
		}
		in := EvalInput{
			RowCount:   n,
			Cols:       [MaxCols][]int64{0: status},
			ColNulls:   [MaxCols][]uint64{0: makeTestNulls(n, 999, 10)},
			OutIndices: make([]uint32, n),
		}
		benchARM64SOTAInt(b, p, &in, true, false)
	})
	b.Run("MultiAgg_PriceQty", func(b *testing.B) {
		p := &Program{
			NumCols:    3,
			Nodes:      []Node{ColRef(0), ColRef(1), ColRef(2), Binary(OpMul, 0, 1), Binary(OpSub, 3, 2)},
			FilterNode: -1,
			ValueNode:  -1,
			Sink:       SinkMultiAgg,
			Aggs: []AggSpec{
				{Op: AggCount, ValueNode: -1},
				{Op: AggSumI64, ValueNode: 4},
				{Op: AggMinI64, ValueNode: 4},
				{Op: AggMaxI64, ValueNode: 4},
			},
		}
		in := EvalInput{RowCount: n, Cols: [MaxCols][]int64{0: price, 1: qty, 2: disc}}
		benchARM64SOTAInt(b, p, &in, false, true)
	})
}
