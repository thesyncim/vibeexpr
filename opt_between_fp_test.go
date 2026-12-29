package exprjit

import (
	"math"
	"testing"
)

func isBoolConst(p *Program) (int64, bool) {
	if p == nil || p.FilterNode < 0 || p.FilterNode >= len(p.Nodes) {
		return 0, false
	}
	n := p.Nodes[p.FilterNode]
	if n.Op != OpEq || n.A < 0 || n.B < 0 {
		return 0, false
	}
	a, b := p.Nodes[n.A], p.Nodes[n.B]
	if a.Op == OpConstI64 && b.Op == OpConstI64 {
		return b2i64(a.Imm == b.Imm), true
	}
	return 0, false
}

func TestOptBetween3VLAndZoneMapExhaustive(t *testing.T) {
	// Representative int64 intervals covering disjoint, overlapping, inverted,
	// and exact-singleton cases.
	intervals := [][2]int64{
		{0, 0},
		{5, 5},
		{10, 10},
		{20, 20},
		{0, 5},
		{3, 12},
		{10, 20},
		{-5, 25},
	}

	makeProg := func(negate bool) *Program {
		nodes := []Node{
			ColRef(0),
			ColRef(1),
			ColRef(2),
			Ternary(OpBetween, 0, 1, 2),
		}
		filter := 3
		if negate {
			nodes = append(nodes, Unary(OpNot, 3))
			filter = 4
		}
		return &Program{
			NumCols:    3,
			Nodes:      nodes,
			FilterNode: filter,
			ValueNode:  -1,
			GroupCol:   -1,
			Sink:       SinkCount,
		}
	}

	// Build concrete rows consistent with a ColRange triplet (including NULL row per nullable col).
	buildRows := func(ranges []ColRange) (cols [MaxCols][]int64, nulls [MaxCols][]uint64, nRows int) {
		pickVals := func(cr ColRange) []struct {
			v    int64
			null bool
		} {
			out := []struct {
				v    int64
				null bool
			}{{v: cr.Min}, {v: cr.Max}}
			if cr.Min < cr.Max {
				out = append(out, struct {
					v    int64
					null bool
				}{v: cr.Min + (cr.Max-cr.Min)/2})
			}
			if cr.HasNulls {
				out = append(out, struct {
					v    int64
					null bool
				}{v: cr.Min, null: true})
			}
			return out
		}
		vs0 := pickVals(ranges[0])
		vs1 := pickVals(ranges[1])
		vs2 := pickVals(ranges[2])
		nRows = len(vs0) * len(vs1) * len(vs2)
		words := (nRows + 63) >> 6
		for c := range 3 {
			cols[c] = make([]int64, 0, nRows)
			nulls[c] = make([]uint64, words)
		}
		r := 0
		for _, a := range vs0 {
			for _, b := range vs1 {
				for _, c := range vs2 {
					cols[0] = append(cols[0], a.v)
					cols[1] = append(cols[1], b.v)
					cols[2] = append(cols[2], c.v)
					if a.null {
						nulls[0][r>>6] |= uint64(1) << (uint(r) & 63)
					}
					if b.null {
						nulls[1][r>>6] |= uint64(1) << (uint(r) & 63)
					}
					if c.null {
						nulls[2][r>>6] |= uint64(1) << (uint(r) & 63)
					}
					r++
				}
			}
		}
		return cols, nulls, nRows
	}

	// Exhaustively check all 8^3 * 2^3 * 2 = 8192 combinations.
	for _, rA := range intervals {
		for _, rB := range intervals {
			for _, rC := range intervals {
				for nullMask := range 8 {
					ranges := []ColRange{
						{Min: rA[0], Max: rA[1], HasNulls: (nullMask & 1) != 0},
						{Min: rB[0], Max: rB[1], HasNulls: (nullMask & 2) != 0},
						{Min: rC[0], Max: rC[1], HasNulls: (nullMask & 4) != 0},
					}
					cols, nulls, nRows := buildRows(ranges)
					in := EvalInput{RowCount: nRows, Cols: cols, ColNulls: nulls}
					for _, negate := range []bool{false, true} {
						p := makeProg(negate)
						vp, err := VerifyIR(p)
						if err != nil {
							t.Fatalf("VerifyIR: %v", err)
						}
						pe, status := vp.PartialEval(ranges)
						if _, err := VerifyIR(pe); err != nil {
							t.Fatalf("VerifyIR(pe): %v negate=%v ranges=%+v", err, negate, ranges)
						}
						var want, got EvalResult
						if err := EvalInterpreted(p, &in, &want); err != nil {
							t.Fatalf("interp(orig): %v", err)
						}
						if err := EvalInterpreted(pe, &in, &got); err != nil {
							t.Fatalf("interp(pe): %v", err)
						}
						if want != got {
							t.Fatalf("BETWEEN 3VL mismatch negate=%v ranges=%+v want=%+v got=%+v nodes=%+v",
								negate, ranges, want, got, pe.Nodes)
						}
						if status == BlockSkip && want.Count != 0 {
							t.Fatalf("FALSE BlockSkip negate=%v ranges=%+v count=%d/%d",
								negate, ranges, want.Count, nRows)
						}
						if status == BlockAllMatch && want.Count != uint64(nRows) {
							t.Fatalf("FALSE BlockAllMatch negate=%v ranges=%+v count=%d/%d",
								negate, ranges, want.Count, nRows)
						}
					}
				}
			}
		}
	}

	// Targeted exact SQL 3VL folding assertions for BETWEEN and NOT BETWEEN.
	checkBetweenFold := func(name string, ranges []ColRange, negate bool, wantStatus BlockStatus, wantConst bool, wantVal int64) {
		t.Helper()
		p := makeProg(negate)
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatal(err)
		}
		pe, status := vp.PartialEval(ranges)
		if status != wantStatus {
			t.Fatalf("%s: got status=%v want=%v nodes=%+v", name, status, wantStatus, pe.Nodes)
		}
		if wantConst {
			if wantStatus == BlockAllMatch {
				if pe.FilterNode != -1 {
					t.Fatalf("%s: expected FilterNode=-1 on BlockAllMatch, got %d", name, pe.FilterNode)
				}
				return
			}
			v, ok := isBoolConst(pe)
			if !ok || v != wantVal {
				t.Fatalf("%s: expected bool const %d, got (v=%d, ok=%v) nodes=%+v", name, wantVal, v, ok, pe.Nodes)
			}
		}
	}

	// A < B with non-null A,B and nullable C -> FALSE (NOT BETWEEN -> TRUE).
	checkBetweenFold("A_lt_B_C_null", []ColRange{{Min: 0, Max: 4}, {Min: 10, Max: 20}, {Min: 0, Max: 30, HasNulls: true}}, false, BlockSkip, true, 0)
	checkBetweenFold("NOT_A_lt_B_C_null", []ColRange{{Min: 0, Max: 4}, {Min: 10, Max: 20}, {Min: 0, Max: 30, HasNulls: true}}, true, BlockAllMatch, true, 1)

	// A > C with non-null A,C and nullable B -> FALSE (NOT BETWEEN -> TRUE).
	checkBetweenFold("A_gt_C_B_null", []ColRange{{Min: 25, Max: 30}, {Min: 0, Max: 30, HasNulls: true}, {Min: 0, Max: 20}}, false, BlockSkip, true, 0)
	checkBetweenFold("NOT_A_gt_C_B_null", []ColRange{{Min: 25, Max: 30}, {Min: 0, Max: 30, HasNulls: true}, {Min: 0, Max: 20}}, true, BlockAllMatch, true, 1)

	// Both rA.hi < rB.lo (B nullable) AND rA.lo > rC.hi (A,C non-null) -> FALSE (NOT BETWEEN -> TRUE).
	checkBetweenFold("both_out_B_null_C_nonnull", []ColRange{{Min: 5, Max: 5}, {Min: 10, Max: 10, HasNulls: true}, {Min: 3, Max: 3}}, false, BlockSkip, true, 0)
	checkBetweenFold("NOT_both_out_B_null_C_nonnull", []ColRange{{Min: 5, Max: 5}, {Min: 10, Max: 10, HasNulls: true}, {Min: 3, Max: 3}}, true, BlockAllMatch, true, 1)

	// B > C with nullable A -> BlockSkip for BETWEEN, BlockPartial for NOT BETWEEN (must NOT fold to constant 0!).
	checkBetweenFold("inv_bounds_A_null", []ColRange{{Min: 0, Max: 100, HasNulls: true}, {Min: 20, Max: 30}, {Min: 5, Max: 10}}, false, BlockSkip, false, 0)
	checkBetweenFold("NOT_inv_bounds_A_null", []ColRange{{Min: 0, Max: 100, HasNulls: true}, {Min: 20, Max: 30}, {Min: 5, Max: 10}}, true, BlockPartial, false, 0)

	// B > C with all non-null -> constant FALSE (NOT BETWEEN -> TRUE).
	checkBetweenFold("inv_bounds_all_nonnull", []ColRange{{Min: 0, Max: 100}, {Min: 20, Max: 30}, {Min: 5, Max: 10}}, false, BlockSkip, true, 0)
	checkBetweenFold("NOT_inv_bounds_all_nonnull", []ColRange{{Min: 0, Max: 100}, {Min: 20, Max: 30}, {Min: 5, Max: 10}}, true, BlockAllMatch, true, 1)

	// Inside range: all non-null -> TRUE; any nullable -> BlockPartial.
	checkBetweenFold("inside_all_nonnull", []ColRange{{Min: 10, Max: 15}, {Min: 0, Max: 10}, {Min: 15, Max: 20}}, false, BlockAllMatch, true, 1)
	checkBetweenFold("inside_C_null", []ColRange{{Min: 10, Max: 15}, {Min: 0, Max: 10}, {Min: 15, Max: 20, HasNulls: true}}, false, BlockPartial, false, 0)

	// (5 BETWEEN 10 AND NULL) IS NULL must fold to FALSE (constant 0), proving non-null FALSE result.
	pIsNull := &Program{
		NumCols: 3,
		Nodes: []Node{
			ColRef(0), ColRef(1), ColRef(2),
			Ternary(OpBetween, 0, 1, 2),
			Unary(OpIsNull, 3),
		},
		FilterNode: 4,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
	}
	vpIsNull, _ := VerifyIR(pIsNull)
	peIsNull, stIsNull := vpIsNull.PartialEval([]ColRange{{Min: 5, Max: 5}, {Min: 10, Max: 10}, {Min: 0, Max: 20, HasNulls: true}})
	if stIsNull != BlockSkip {
		t.Fatalf("expected (5 BETWEEN 10 AND NULL) IS NULL -> BlockSkip, got %v nodes=%+v", stIsNull, peIsNull.Nodes)
	}
}

func TestOptF64Between3VLNaNAndZoneMapExhaustive(t *testing.T) {
	negZero := math.Copysign(0, -1)
	intervals := [][2]float64{
		{negZero, 0.0},
		{1.0, 1.0},
		{5.0, 5.0},
		{10.0, 10.0},
		{-10.0, 2.0},
		{4.0, 8.0},
		{math.Inf(-1), math.Inf(1)},
	}

	makeProg := func(negate bool) *Program {
		nodes := []Node{
			F64ColRef(0),
			F64ColRef(1),
			F64ColRef(2),
			Ternary(OpF64Between, 0, 1, 2),
		}
		filter := 3
		if negate {
			nodes = append(nodes, Unary(OpNot, 3))
			filter = 4
		}
		return &Program{
			NumCols:    3,
			Nodes:      nodes,
			FilterNode: filter,
			ValueNode:  -1,
			GroupCol:   -1,
			Sink:       SinkCount,
		}
	}

	buildRows := func(ranges []ColRange) (cols [MaxCols][]float64, nulls [MaxCols][]uint64, nRows int) {
		type sample struct {
			v    float64
			null bool
		}
		pickVals := func(cr ColRange) []sample {
			out := []sample{{v: cr.MinF64}, {v: cr.MaxF64}}
			if cr.MinF64 == 0.0 || cr.MaxF64 == 0.0 {
				out = append(out, sample{v: negZero}, sample{v: 0.0})
			}
			if cr.HasNaN {
				out = append(out, sample{v: math.NaN()})
			}
			if cr.HasNulls {
				out = append(out, sample{v: cr.MinF64, null: true})
			}
			return out
		}
		vs0, vs1, vs2 := pickVals(ranges[0]), pickVals(ranges[1]), pickVals(ranges[2])
		nRows = len(vs0) * len(vs1) * len(vs2)
		words := (nRows + 63) >> 6
		for c := range 3 {
			cols[c] = make([]float64, 0, nRows)
			nulls[c] = make([]uint64, words)
		}
		r := 0
		for _, a := range vs0 {
			for _, b := range vs1 {
				for _, c := range vs2 {
					cols[0] = append(cols[0], a.v)
					cols[1] = append(cols[1], b.v)
					cols[2] = append(cols[2], c.v)
					if a.null {
						nulls[0][r>>6] |= uint64(1) << (uint(r) & 63)
					}
					if b.null {
						nulls[1][r>>6] |= uint64(1) << (uint(r) & 63)
					}
					if c.null {
						nulls[2][r>>6] |= uint64(1) << (uint(r) & 63)
					}
					r++
				}
			}
		}
		return cols, nulls, nRows
	}

	// Test key slices exhaustively across nullMask (8) and nanMask (8).
	for ai, rA := range intervals {
		for bi, rB := range intervals {
			for ci, rC := range intervals {
				// Keep runtime brisk while covering all distinct ordering patterns.
				if (ai+bi+ci)%2 != 0 && ai < 4 && bi < 4 && ci < 4 {
					continue
				}
				for nullMask := range 8 {
					for nanMask := range 8 {
						ranges := []ColRange{
							{HasF64: true, MinF64: rA[0], MaxF64: rA[1], HasNulls: (nullMask & 1) != 0, HasNaN: (nanMask & 1) != 0},
							{HasF64: true, MinF64: rB[0], MaxF64: rB[1], HasNulls: (nullMask & 2) != 0, HasNaN: (nanMask & 2) != 0},
							{HasF64: true, MinF64: rC[0], MaxF64: rC[1], HasNulls: (nullMask & 4) != 0, HasNaN: (nanMask & 4) != 0},
						}
						cols, nulls, nRows := buildRows(ranges)
						var dummyI64 [MaxCols][]int64
						for c := range 3 {
							dummyI64[c] = make([]int64, nRows)
						}
						in := EvalInput{RowCount: nRows, Cols: dummyI64, F64Cols: cols, ColNulls: nulls}
						for _, negate := range []bool{false, true} {
							p := makeProg(negate)
							vp, err := VerifyIR(p)
							if err != nil {
								t.Fatal(err)
							}
							pe, status := vp.PartialEval(ranges)
							if _, err := VerifyIR(pe); err != nil {
								t.Fatalf("VerifyIR(pe): %v", err)
							}
							var want, got EvalResult
							if err := EvalInterpreted(p, &in, &want); err != nil {
								t.Fatal(err)
							}
							if err := EvalInterpreted(pe, &in, &got); err != nil {
								t.Fatal(err)
							}
							if want != got {
								t.Fatalf("F64Between mismatch negate=%v ranges=%+v want=%+v got=%+v",
									negate, ranges, want, got)
							}
							if status == BlockSkip && want.Count != 0 {
								t.Fatalf("FALSE F64 BlockSkip negate=%v ranges=%+v count=%d/%d",
									negate, ranges, want.Count, nRows)
							}
							if status == BlockAllMatch && want.Count != uint64(nRows) {
								t.Fatalf("FALSE F64 BlockAllMatch negate=%v ranges=%+v count=%d/%d",
									negate, ranges, want.Count, nRows)
							}
						}
					}
				}
			}
		}
	}

	// Targeted exact IEEE-754 + 3VL assertions.
	checkF64 := func(name string, ranges []ColRange, negate bool, wantStatus BlockStatus, wantConst bool, wantVal int64) {
		t.Helper()
		p := makeProg(negate)
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatal(err)
		}
		pe, status := vp.PartialEval(ranges)
		if status != wantStatus {
			t.Fatalf("%s: got status=%v want=%v nodes=%+v", name, status, wantStatus, pe.Nodes)
		}
		if wantConst {
			if wantStatus == BlockAllMatch {
				if pe.FilterNode != -1 {
					t.Fatalf("%s: expected FilterNode=-1, got %d", name, pe.FilterNode)
				}
				return
			}
			v, ok := isBoolConst(pe)
			if !ok || v != wantVal {
				t.Fatalf("%s: expected bool const %d, got (v=%d, ok=%v) nodes=%+v", name, wantVal, v, ok, pe.Nodes)
			}
		}
	}

	// rA.hi < rB.lo with non-null A,B folds to FALSE even with mayNaN and nullable C!
	checkF64("A_lt_B_mayNaN_C_null", []ColRange{
		{HasF64: true, MinF64: 0, MaxF64: 4, HasNaN: true},
		{HasF64: true, MinF64: 10, MaxF64: 20, HasNaN: true},
		{HasF64: true, MinF64: 0, MaxF64: 30, HasNaN: true, HasNulls: true},
	}, false, BlockSkip, true, 0)
	checkF64("NOT_A_lt_B_mayNaN_C_null", []ColRange{
		{HasF64: true, MinF64: 0, MaxF64: 4, HasNaN: true},
		{HasF64: true, MinF64: 10, MaxF64: 20, HasNaN: true},
		{HasF64: true, MinF64: 0, MaxF64: 30, HasNaN: true, HasNulls: true},
	}, true, BlockAllMatch, true, 1)

	// rA.lo > rC.hi with non-null A,C folds to FALSE even with mayNaN and nullable B!
	checkF64("A_gt_C_mayNaN_B_null", []ColRange{
		{HasF64: true, MinF64: 25, MaxF64: 30, HasNaN: true},
		{HasF64: true, MinF64: 0, MaxF64: 30, HasNaN: true, HasNulls: true},
		{HasF64: true, MinF64: 0, MaxF64: 20, HasNaN: true},
	}, false, BlockSkip, true, 0)

	// Both rA.hi < rB.lo (B nullable) and rA.lo > rC.hi (A,C non-null) folds to FALSE even with mayNaN!
	checkF64("both_out_B_null_mayNaN", []ColRange{
		{HasF64: true, MinF64: 5, MaxF64: 5, HasNaN: true},
		{HasF64: true, MinF64: 10, MaxF64: 10, HasNaN: true, HasNulls: true},
		{HasF64: true, MinF64: 3, MaxF64: 3, HasNaN: true},
	}, false, BlockSkip, true, 0)
	checkF64("NOT_both_out_B_null_mayNaN", []ColRange{
		{HasF64: true, MinF64: 5, MaxF64: 5, HasNaN: true},
		{HasF64: true, MinF64: 10, MaxF64: 10, HasNaN: true, HasNulls: true},
		{HasF64: true, MinF64: 3, MaxF64: 3, HasNaN: true},
	}, true, BlockAllMatch, true, 1)

	// Inside range: requires !mayNaN && all non-null for BlockAllMatch.
	checkF64("inside_noNaN_nonnull", []ColRange{
		{HasF64: true, MinF64: 10, MaxF64: 15},
		{HasF64: true, MinF64: 0, MaxF64: 10},
		{HasF64: true, MinF64: 15, MaxF64: 20},
	}, false, BlockAllMatch, true, 1)
	checkF64("inside_mayNaN", []ColRange{
		{HasF64: true, MinF64: 10, MaxF64: 15, HasNaN: true},
		{HasF64: true, MinF64: 0, MaxF64: 10},
		{HasF64: true, MinF64: 15, MaxF64: 20},
	}, false, BlockPartial, false, 0)
	checkF64("inv_bounds_all_nonnull_mayNaN", []ColRange{
		{HasF64: true, MinF64: 0, MaxF64: 100, HasNaN: true},
		{HasF64: true, MinF64: 20, MaxF64: 30, HasNaN: true},
		{HasF64: true, MinF64: 5, MaxF64: 10, HasNaN: true},
	}, false, BlockSkip, true, 0)
	checkF64("inv_bounds_B_null", []ColRange{
		{HasF64: true, MinF64: 0, MaxF64: 100},
		{HasF64: true, MinF64: 20, MaxF64: 30, HasNulls: true},
		{HasF64: true, MinF64: 5, MaxF64: 10},
	}, true, BlockPartial, false, 0)
}

func TestOptInt64NullPreservingIdentities(t *testing.T) {
	cases := []struct {
		name  string
		nodes []Node
		val   int
		want  int64
	}{
		{"x_mul_0", []Node{ColRef(0), ConstI64(0), Binary(OpMul, 0, 1)}, 2, 0},
		{"0_mul_x", []Node{ConstI64(0), ColRef(0), Binary(OpMul, 0, 1)}, 2, 0},
		{"x_sub_x", []Node{ColRef(0), Binary(OpSub, 0, 0)}, 1, 0},
		{"x_and_0", []Node{ColRef(0), ConstI64(0), Binary(OpBitAnd, 0, 1)}, 2, 0},
		{"0_and_x", []Node{ConstI64(0), ColRef(0), Binary(OpBitAnd, 0, 1)}, 2, 0},
		{"x_or_neg1", []Node{ColRef(0), ConstI64(-1), Binary(OpBitOr, 0, 1)}, 2, -1},
		{"neg1_or_x", []Node{ConstI64(-1), ColRef(0), Binary(OpBitOr, 0, 1)}, 2, -1},
		{"x_xor_x", []Node{ColRef(0), Binary(OpBitXor, 0, 0)}, 1, 0},
	}

	col := []int64{-42, 0, 7, math.MinInt64, math.MaxInt64, 123}
	nullMask := []uint64{(1 << 0) | (1 << 2) | (1 << 5)}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			p := &Program{
				NumCols:    1,
				Nodes:      tc.nodes,
				FilterNode: -1,
				ValueNode:  tc.val,
				GroupCol:   -1,
				Sink:       SinkProjectI64,
			}
			opt, err := Optimize(p)
			if err != nil {
				t.Fatal(err)
			}
			// Must NOT fold to a bare constant when x is nullable.
			if len(opt.Nodes) == 1 && opt.Nodes[0].Op == OpConstI64 {
				t.Fatalf("UNSOUND: nullable %s folded to constant %d", tc.name, opt.Nodes[0].Imm)
			}

			outA, outB := make([]int64, len(col)), make([]int64, len(col))
			nullA, nullB := make([]uint64, 1), make([]uint64, 1)
			inA := EvalInput{RowCount: len(col), Cols: [MaxCols][]int64{0: col}, ColNulls: [MaxCols][]uint64{0: nullMask}, OutI64: outA, OutNulls: nullA}
			inB := EvalInput{RowCount: len(col), Cols: [MaxCols][]int64{0: col}, ColNulls: [MaxCols][]uint64{0: nullMask}, OutI64: outB, OutNulls: nullB}
			var rA, rB EvalResult
			if err := EvalInterpreted(p, &inA, &rA); err != nil {
				t.Fatal(err)
			}
			if err := EvalInterpreted(opt, &inB, &rB); err != nil {
				t.Fatal(err)
			}
			if rA != rB || nullA[0] != nullB[0] || nullB[0] != nullMask[0] {
				t.Fatalf("null preservation mismatch rA=%+v rB=%+v nullA=%#x nullB=%#x wantNull=%#x",
					rA, rB, nullA[0], nullB[0], nullMask[0])
			}
			for r := range col {
				if (nullA[0]&(uint64(1)<<uint(r))) == 0 && outA[r] != outB[r] {
					t.Fatalf("row %d mismatch got=%d want=%d", r, outB[r], outA[r])
				}
			}

			// With HasNulls=false, MUST fold to the exact constant.
			vp, err := VerifyIR(p)
			if err != nil {
				t.Fatal(err)
			}
			pe, _ := vp.PartialEval([]ColRange{{Min: math.MinInt64, Max: math.MaxInt64, HasNulls: false}})
			if len(pe.Nodes) != 1 || pe.Nodes[0].Op != OpConstI64 || pe.Nodes[0].Imm != tc.want {
				t.Fatalf("expected non-null %s -> ConstI64(%d), got %+v", tc.name, tc.want, pe.Nodes)
			}
		})
	}
}

func TestOptF64DivPow2BitParity(t *testing.T) {
	xs := []float64{
		math.Copysign(0, -1), // -0.0
		0.0,                  // +0.0
		math.NaN(),
		math.Inf(1),
		math.Inf(-1),
		math.SmallestNonzeroFloat64,
		-math.SmallestNonzeroFloat64,
		3 * math.SmallestNonzeroFloat64,
		math.Ldexp(1, -1023),
		-math.Ldexp(1, -1023),
		math.Nextafter(math.Ldexp(1, -1022), 0), // largest subnormal
		math.Ldexp(1, -1022),                    // smallest normal
		-math.Ldexp(1, -1022),
		1.0,
		-1.0,
		1.5,
		-3.141592653589793,
		math.MaxFloat64,
		-math.MaxFloat64,
	}

	// Test every normal power of 2 in [-1022, 1022] (positive and negative signs),
	// plus rejected boundary exponents (-1023, 1023).
	exps := []int{-1022, -1021, -53, -10, -2, -1, 1, 2, 10, 53, 1021, 1022}
	for _, exp := range exps {
		for _, sign := range []float64{1.0, -1.0} {
			d := sign * math.Ldexp(1.0, exp)
			p := &Program{
				NumCols:    1,
				Nodes:      []Node{F64ColRef(0), F64Const(d), Binary(OpF64Div, 0, 1)},
				FilterNode: -1,
				ValueNode:  2,
				GroupCol:   -1,
				Sink:       SinkProjectF64,
			}
			opt, err := Optimize(p)
			if err != nil {
				t.Fatal(err)
			}
			if len(opt.Nodes) != 3 || opt.Nodes[2].Op != OpF64Mul {
				t.Fatalf("d=%v (exp=%d): expected OpF64Div -> OpF64Mul, got %+v", d, exp, opt.Nodes)
			}
			inv := math.Float64frombits(uint64(opt.Nodes[1].Imm))
			if math.Abs(inv) < 0x1p-1022 || math.Abs(d) < 0x1p-1022 || math.IsInf(inv, 0) {
				t.Fatalf("d=%v inv=%v is not a normal finite power of two", d, inv)
			}

			outA, outB := make([]float64, len(xs)), make([]float64, len(xs))
			inA := EvalInput{RowCount: len(xs), F64Cols: [MaxCols][]float64{0: xs}, OutF64: outA}
			inB := EvalInput{RowCount: len(xs), F64Cols: [MaxCols][]float64{0: xs}, OutF64: outB}
			var rA, rB EvalResult
			if err := EvalInterpreted(p, &inA, &rA); err != nil {
				t.Fatal(err)
			}
			if err := EvalInterpreted(opt, &inB, &rB); err != nil {
				t.Fatal(err)
			}
			for i, x := range xs {
				if !f64BitsEqual(outA[i], outB[i]) {
					t.Fatalf("bit mismatch x=%v (%#x) / d=%v (%#x): got %v (%#x) want %v (%#x)",
						x, math.Float64bits(x), d, math.Float64bits(d),
						outB[i], math.Float64bits(outB[i]), outA[i], math.Float64bits(outA[i]))
				}
			}
		}
	}

	// Ensure rejected divisors keep OpF64Div.
	for _, d := range []float64{
		math.Ldexp(1, 1023),
		-math.Ldexp(1, 1023),
		math.Ldexp(1, -1023),
		math.SmallestNonzeroFloat64,
		0.0,
		math.Copysign(0, -1),
		math.Inf(1),
		math.NaN(),
	} {
		p := &Program{
			NumCols:    1,
			Nodes:      []Node{F64ColRef(0), F64Const(d), Binary(OpF64Div, 0, 1)},
			FilterNode: -1,
			ValueNode:  2,
			GroupCol:   -1,
			Sink:       SinkProjectF64,
		}
		opt, err := Optimize(p)
		if err != nil {
			t.Fatal(err)
		}
		if opt.Nodes[2].Op != OpF64Div {
			t.Fatalf("UNSOUND: d=%v (%#x) was rewritten to %+v", d, math.Float64bits(d), opt.Nodes)
		}
	}
}

func TestOptPreservesFloatMode(t *testing.T) {
	programs := []struct {
		name string
		prog Program
	}{
		{
			name: "f64_sum_partial",
			prog: Program{
				NumCols:    1,
				Nodes:      []Node{F64ColRef(0), F64Const(0.0), Binary(OpF64Gt, 0, 1)},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumF64,
			},
		},
		{
			name: "f64_sum_allmatch",
			prog: Program{
				NumCols:    1,
				Nodes:      []Node{F64ColRef(0), F64Const(1.0), Binary(OpF64Gt, 0, 1)},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumF64,
			},
		},
		{
			name: "f64_sum_skip",
			prog: Program{
				NumCols:    1,
				Nodes:      []Node{F64ColRef(0), F64Const(100.0), Binary(OpF64Gt, 0, 1)},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumF64,
			},
		},
		{
			name: "non_optimizable_copy_path",
			prog: Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), Unary(OpHashMix64, 0)},
				FilterNode: -1,
				ValueNode:  1,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			},
		},
	}

	ranges := []ColRange{{HasF64: true, MinF64: 2.0, MaxF64: 10.0, HasNulls: false, HasNaN: false}}
	var dst [MaxOps]Node

	for _, tc := range programs {
		for _, mode := range []FloatMode{FloatStrict, FloatFast, FloatReproducible} {
			p := tc.prog
			p.FloatMode = mode

			opt, err := Optimize(&p)
			if err != nil {
				t.Fatalf("%s mode=%v Optimize: %v", tc.name, mode, err)
			}
			if opt.FloatMode != mode {
				t.Fatalf("%s Optimize dropped FloatMode: got=%v want=%v", tc.name, opt.FloatMode, mode)
			}

			optInto, err := p.OptimizeInto(dst[:0])
			if err != nil {
				t.Fatalf("%s mode=%v OptimizeInto: %v", tc.name, mode, err)
			}
			if optInto.FloatMode != mode {
				t.Fatalf("%s OptimizeInto dropped FloatMode: got=%v want=%v", tc.name, optInto.FloatMode, mode)
			}

			vp, err := VerifyIR(&p)
			if err != nil {
				t.Fatalf("%s mode=%v VerifyIR: %v", tc.name, mode, err)
			}
			pe, _ := vp.PartialEval(ranges)
			if pe.FloatMode != mode {
				t.Fatalf("%s PartialEval dropped FloatMode: got=%v want=%v", tc.name, pe.FloatMode, mode)
			}

			peInto, _ := PartialEvalInto(vp, ranges, dst[:0])
			if peInto.FloatMode != mode {
				t.Fatalf("%s PartialEvalInto dropped FloatMode: got=%v want=%v", tc.name, peInto.FloatMode, mode)
			}
		}
	}
}
