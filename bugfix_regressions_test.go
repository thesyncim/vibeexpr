package exprjit

import (
	"fmt"
	"math"
	"runtime"
	"testing"
)

func TestARM64NullIfZeroAndNullParity(t *testing.T) {
	col0 := []int64{0, 0, 5, 5, -3, 0, 7, 0}
	col1 := []int64{0, 0, 5, 7, -3, 1, 7, 0}
	null0 := []uint64{(1 << 5) | (1 << 7)}            // rows 5, 7 NULL
	null1 := []uint64{(1 << 1) | (1 << 4) | (1 << 7)} // rows 1, 4, 7 NULL (row 1 is NULLIF(0, NULL)!)

	// Force spilling in EmitARM64 (a64Scalar) by keeping >8 column loads live across OpNullIf.
	buildSpilledAgg := func(sink SinkKind) *Program {
		var nodes []Node
		for c := range 10 {
			nodes = append(nodes, ColRef(uint8(c)))
		}
		nullIfIdx := int32(len(nodes))
		nodes = append(nodes, Binary(OpNullIf, 0, 1))
		acc := nullIfIdx
		for c := int32(2); c < 10; c++ {
			nodes = append(nodes, Binary(OpAdd, acc, c))
			acc = int32(len(nodes) - 1)
		}
		return &Program{
			NumCols:    10,
			FilterNode: -1,
			ValueNode:  int(acc),
			Sink:       sink,
			GroupCol:   2,
			MaxGroups:  16,
			Nodes:      nodes,
		}
	}

	makeInput := func() EvalInput {
		var in EvalInput
		in.RowCount = len(col0)
		in.Cols[0] = col0
		in.Cols[1] = col1
		in.ColNulls[0] = null0
		in.ColNulls[1] = null1
		for c := 2; c < 10; c++ {
			buf := make([]int64, len(col0))
			for r := range buf {
				buf[r] = int64(c*10 + r)
			}
			in.Cols[c] = buf
		}
		in.OutI64 = make([]int64, len(col0))
		in.OutNulls = make([]uint64, 1)
		in.HashKeys = make([]int64, 32)
		in.HashSums = make([]int64, 32)
		in.HashCounts = make([]uint64, 32)
		in.HashTouched = make([]uint32, 32)
		return in
	}

	// Specifically check OpNullIf(0, NULL) evaluates to non-NULL 0 in every sink & emitter path.
	directProj := &Program{
		NumCols:    2,
		FilterNode: -1,
		ValueNode:  2,
		Sink:       SinkProjectI64,
		Nodes: []Node{
			ColRef(0),
			ColRef(1),
			Binary(OpNullIf, 0, 1),
		},
	}

	// Also build a spilled SinkProjectI64 where OpNullIf is forced to spill via >8 live values:
	// val = Select(IsNotNull(sumOfLiveCols), OpNullIf(c0, c1), 999)
	spilledProjNodes := make([]Node, 0, 24)
	for c := range 10 {
		spilledProjNodes = append(spilledProjNodes, ColRef(uint8(c)))
	}
	spilledNullIf := int32(len(spilledProjNodes))
	spilledProjNodes = append(spilledProjNodes, Binary(OpNullIf, 0, 1))
	liveAcc := int32(2)
	for c := int32(3); c < 10; c++ {
		spilledProjNodes = append(spilledProjNodes, Binary(OpAdd, liveAcc, c))
		liveAcc = int32(len(spilledProjNodes) - 1)
	}
	condIdx := int32(len(spilledProjNodes))
	spilledProjNodes = append(spilledProjNodes, Unary(OpIsNotNull, liveAcc))
	fallbackIdx := int32(len(spilledProjNodes))
	spilledProjNodes = append(spilledProjNodes, ConstI64(999))
	selIdx := len(spilledProjNodes)
	spilledProjNodes = append(spilledProjNodes, Ternary(OpSelect, condIdx, spilledNullIf, fallbackIdx))
	spilledProj := &Program{
		NumCols:    10,
		FilterNode: -1,
		ValueNode:  selIdx,
		Sink:       SinkProjectI64,
		Nodes:      spilledProjNodes,
	}

	// Spilled SinkMinMaxSumCount & SinkHashGroupSum (exercise spillEmitIntNodeOpt)
	cases := []struct {
		name string
		p    *Program
	}{
		{"direct-project", directProj},
		{"spilled-project", spilledProj},
		{"spilled-minmaxsumcount", buildSpilledAgg(SinkMinMaxSumCount)},
		{"spilled-hashgroupsum", buildSpilledAgg(SinkHashGroupSum)},
		{"simple-hashgroupsum", &Program{
			NumCols:    3,
			FilterNode: -1,
			ValueNode:  2,
			GroupCol:   2,
			Sink:       SinkHashGroupSum,
			Nodes: []Node{
				ColRef(0),
				ColRef(1),
				Binary(OpNullIf, 0, 1),
			},
		}},
		{"simple-minmaxsumcount", &Program{
			NumCols:    2,
			FilterNode: -1,
			ValueNode:  2,
			Sink:       SinkMinMaxSumCount,
			Nodes: []Node{
				ColRef(0),
				ColRef(1),
				Binary(OpNullIf, 0, 1),
			},
		}},
	}

	cache := NewCodeCache(0)
	defer cache.Close()

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cp, err := cache.Compile(tc.p)
			if err != nil {
				t.Fatalf("Compile: %v", err)
			}
			inGot, inWant := makeInput(), makeInput()
			var got, want EvalResult
			if err := cp.Eval(&inGot, &got); err != nil {
				t.Fatalf("compiled Eval: %v", err)
			}
			if err := EvalInterpreted(tc.p, &inWant, &want); err != nil {
				t.Fatalf("EvalInterpreted: %v", err)
			}
			if got.Count != want.Count || got.Sum != want.Sum || got.Min != want.Min || got.Max != want.Max || got.HasMin != want.HasMin {
				t.Fatalf("result mismatch got=%+v want=%+v", got, want)
			}
			if tc.p.Sink == SinkProjectI64 {
				// Row 1 is NULLIF(0, NULL) -> MUST be non-NULL 0.
				if (inWant.OutNulls[0]&(1<<1)) != 0 || inWant.OutI64[1] != 0 {
					t.Fatalf("unexpected oracle row 1: null=%v val=%d", (inWant.OutNulls[0]&(1<<1)) != 0, inWant.OutI64[1])
				}
				for r := range col0 {
					gn := (inGot.OutNulls[0] & (1 << uint(r))) != 0
					wn := (inWant.OutNulls[0] & (1 << uint(r))) != 0
					if gn != wn || (!wn && inGot.OutI64[r] != inWant.OutI64[r]) {
						t.Fatalf("row %d mismatch: got=(null=%v val=%d) want=(null=%v val=%d)", r, gn, inGot.OutI64[r], wn, inWant.OutI64[r])
					}
				}
			}
			if tc.p.Sink == SinkHashGroupSum {
				for s := range 32 {
					if inGot.HashCounts[s] != inWant.HashCounts[s] || inGot.HashKeys[s] != inWant.HashKeys[s] || inGot.HashSums[s] != inWant.HashSums[s] {
						t.Fatalf("hash slot %d mismatch got=(k=%d s=%d c=%d) want=(k=%d s=%d c=%d)",
							s, inGot.HashKeys[s], inGot.HashSums[s], inGot.HashCounts[s],
							inWant.HashKeys[s], inWant.HashSums[s], inWant.HashCounts[s])
					}
				}
			}
		})
	}
}

func TestARM64SpilledStrView16CmpAndHashProbe(t *testing.T) {
	rows := []string{
		"alpha",
		"beta_long_string_value_01",
		"gamma_match_inside_arena_string",
		"delta",
		"ALPHA",
		"abcdefghijkl",
		"abcdefghijklm",
		"",
		"needle_exact",
	}
	var arena StringArena
	svCol := make([]StringView16, len(rows))
	for i, s := range rows {
		svCol[i] = arena.AppendString(s)
	}
	svNulls := []uint64{1 << 3} // row 3 is NULL
	tbl := BuildStrProbeTable([][]byte{
		[]byte("alpha"),
		[]byte("beta_long_string_value_01"),
		[]byte("abcdefghijklm"),
		[]byte(""),
	})

	// Keep 10 int64 columns live simultaneously across OpStrView16Cmp & OpStrViewHashProbe
	// so ARM64 a64Scalar assigns spill slots to both the live columns and the strview nodes.
	nodes := make([]Node, 0, 32)
	for c := range 10 {
		nodes = append(nodes, ColRef(uint8(c)))
	}
	cmpEq := int32(len(nodes))
	nodes = append(nodes, StrView16Cmp(0, StrOpEq, 0))
	cmpContains := int32(len(nodes))
	nodes = append(nodes, StrView16Cmp(0, StrOpContains, 1))
	cmpIContains := int32(len(nodes))
	nodes = append(nodes, StrView16Cmp(0, StrOpIContains, 2))
	probe := int32(len(nodes))
	nodes = append(nodes, StrViewHashProbe(0, 0))

	// Combine all 10 live columns so they MUST stay live across all strview nodes.
	sum := int32(0)
	for c := int32(1); c < 10; c++ {
		nodes = append(nodes, Binary(OpAdd, sum, c))
		sum = int32(len(nodes) - 1)
	}
	// Convert bool strview results (0 on false/NULL, 1 on true) into int64 via Select.
	zero := int32(len(nodes))
	nodes = append(nodes, ConstI64(0))
	one := int32(len(nodes))
	nodes = append(nodes, ConstI64(1))
	addBool := func(base, b int32) int32 {
		nodes = append(nodes, Ternary(OpSelect, b, one, zero))
		iv := int32(len(nodes) - 1)
		nodes = append(nodes, Binary(OpAdd, base, iv))
		return int32(len(nodes) - 1)
	}
	acc := sum
	acc = addBool(acc, cmpEq)
	acc = addBool(acc, cmpContains)
	acc = addBool(acc, cmpIContains)
	acc = addBool(acc, probe)

	p := &Program{
		NumCols:    10,
		FilterNode: -1,
		ValueNode:  int(acc),
		Sink:       SinkProjectI64,
		Nodes:      nodes,
	}

	makeInput := func() EvalInput {
		var in EvalInput
		in.RowCount = len(rows)
		for c := range 10 {
			buf := make([]int64, len(rows))
			for r := range buf {
				buf[r] = int64((c+1)*1000 + r*7)
			}
			in.Cols[c] = buf
		}
		in.StrViewCols[0] = svCol
		in.StrViewArenas[0] = arena.Bytes()
		in.StrViewNulls[0] = svNulls
		in.StrViewTargets[0] = []byte("alpha")
		in.StrViewTargets[1] = []byte("inside_arena")
		in.StrViewTargets[2] = []byte("ALPHA")
		in.StrProbeTables[0] = tbl
		in.OutI64 = make([]int64, len(rows))
		in.OutNulls = make([]uint64, 1)
		return in
	}

	cache := NewCodeCache(0)
	defer cache.Close()
	cp, err := cache.Compile(p)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	inGot, inWant := makeInput(), makeInput()
	var got, want EvalResult
	if err := cp.Eval(&inGot, &got); err != nil {
		t.Fatalf("compiled Eval: %v", err)
	}
	if err := EvalInterpreted(p, &inWant, &want); err != nil {
		t.Fatalf("EvalInterpreted: %v", err)
	}
	for r := range rows {
		gn := (inGot.OutNulls[0] & (1 << uint(r))) != 0
		wn := (inWant.OutNulls[0] & (1 << uint(r))) != 0
		if gn != wn || (!wn && inGot.OutI64[r] != inWant.OutI64[r]) {
			t.Fatalf("row %d mismatch: got=(null=%v val=%d) want=(null=%v val=%d)", r, gn, inGot.OutI64[r], wn, inWant.OutI64[r])
		}
	}
}

func TestMaxOpsStrViewNoScratchAliasing(t *testing.T) {
	rows := []string{
		"short_hit",
		"short_miss",
		"very_long_arena_string_containing_target_marker_xyz",
		"very_long_arena_string_without_any_match_at_all_123",
		"abcdefghijkl",
		"abcdefghijklm",
	}
	var arena StringArena
	svCol := make([]StringView16, len(rows))
	for i, s := range rows {
		svCol[i] = arena.AppendString(s)
	}
	svNulls := []uint64{1 << 1} // row 1 NULL
	tbl := BuildStrProbeTable([][]byte{
		[]byte("short_hit"),
		[]byte("very_long_arena_string_containing_target_marker_xyz"),
		[]byte("abcdefghijklm"),
	})

	// Build a valid 128-node program where nodes 118..127 hold live values
	// and null bits across StrOpContains (inline & arena) and OpStrViewHashProbe.
	// Nodes 0..1: col0, col1 (with col1 having NULL on row 4 so NullLo/NullHi bits >=64 are tested).
	// Nodes 2..117: chain of deterministic additions producing distinct non-zero values.
	// Nodes 118..122: live values with known values (including a nullable one so NullHi bit >= 64 is set!).
	// Node 123: StrView16Cmp(StrOpContains)
	// Node 124: StrViewHashProbe
	// Nodes 125..127: fold nodes 118..122 + 123 + 124 into final ValueNode.
	var nodes []Node
	nodes = append(nodes, ColRef(0)) // 0
	nodes = append(nodes, ColRef(1)) // 1
	prev := int32(0)
	for k := 2; k <= 114; k++ {
		if k%2 == 0 {
			nodes = append(nodes, ConstI64(int64(k*3+1)))
		} else {
			nodes = append(nodes, Binary(OpAdd, prev, int32(k-1)))
			prev = int32(k)
		}
	}
	nodes = append(nodes, StrView16Cmp(0, StrOpContains, 0)) // 115
	nodes = append(nodes, StrViewHashProbe(0, 0))            // 116
	nodes = append(nodes, ConstI64(117_000_0001))            // 117
	nodes = append(nodes, ConstI64(118_000_0002))            // 118
	nodes = append(nodes, ConstI64(119_000_0003))            // 119
	nodes = append(nodes, Binary(OpAdd, 1, 117))             // 120 (nullable -> NullHi!)
	nodes = append(nodes, StrView16Cmp(0, StrOpContains, 0)) // 121 (after 118..120!)
	nodes = append(nodes, StrViewHashProbe(0, 0))            // 122 (after 118..121!)
	nodes = append(nodes, Binary(OpAdd, 118, 119))           // 123
	nodes = append(nodes, Ternary(OpSelect, 121, 118, 123))  // 124
	nodes = append(nodes, Ternary(OpSelect, 122, 119, 124))  // 125
	nodes = append(nodes, Binary(OpCoalesce, 120, 125))      // 126 (NullHi bit 120 preserved!)
	nodes = append(nodes, Binary(OpAdd, 126, 123))           // 127
	if len(nodes) != MaxOps {
		t.Fatalf("expected %d nodes, got %d", MaxOps, len(nodes))
	}

	// Verify both 125-node and 128-node variants across SinkProjectI64 and SinkSumI64.
	for _, nLen := range []int{125, 128} {
		var progNodes []Node
		var valNode int
		if nLen == 128 {
			progNodes = nodes
			valNode = 127
		} else {
			progNodes = make([]Node, 125)
			copy(progNodes, nodes[:125])
			valNode = 124
		}
		for _, sink := range []SinkKind{SinkProjectI64, SinkSumI64} {
			p := &Program{
				NumCols:    2,
				FilterNode: -1,
				ValueNode:  valNode,
				Sink:       sink,
				Nodes:      progNodes,
			}
			t.Run(fmt.Sprintf("nodes=%d/sink=%d", nLen, sink), func(t *testing.T) {
				cache := NewCodeCache(0)
				defer cache.Close()
				cp, err := cache.Compile(p)
				if err != nil {
					t.Fatalf("Compile: %v", err)
				}
				makeIn := func() EvalInput {
					var in EvalInput
					in.RowCount = len(rows)
					in.Cols[0] = []int64{1, 2, 3, 4, 5, 6}
					in.Cols[1] = []int64{10, 20, 30, 40, 50, 60}
					in.ColNulls[1] = []uint64{1 << 4} // row 4 NULL in node 120 (NullHi!)
					in.StrViewCols[0] = svCol
					in.StrViewArenas[0] = arena.Bytes()
					in.StrViewNulls[0] = svNulls
					in.StrViewTargets[0] = []byte("hit")
					in.StrProbeTables[0] = tbl
					in.OutI64 = make([]int64, len(rows))
					in.OutNulls = make([]uint64, 1)
					return in
				}
				inGot, inWant := makeIn(), makeIn()
				var got, want EvalResult
				if err := cp.Eval(&inGot, &got); err != nil {
					t.Fatalf("compiled Eval: %v", err)
				}
				if err := EvalInterpreted(p, &inWant, &want); err != nil {
					t.Fatalf("EvalInterpreted: %v", err)
				}
				if got.Count != want.Count || got.Sum != want.Sum {
					t.Fatalf("mismatch got=%+v want=%+v", got, want)
				}
				if sink == SinkProjectI64 {
					for r := range rows {
						gn := (inGot.OutNulls[0] & (1 << uint(r))) != 0
						wn := (inWant.OutNulls[0] & (1 << uint(r))) != 0
						if gn != wn || (!wn && inGot.OutI64[r] != inWant.OutI64[r]) {
							t.Fatalf("row %d mismatch: got=(null=%v val=%d) want=(null=%v val=%d)", r, gn, inGot.OutI64[r], wn, inWant.OutI64[r])
						}
					}
				}
			})
		}
	}
}

func TestCompressedFORBaseOptFoldAndFastCompiler(t *testing.T) {
	// Verify compressedColRange returns fullRange() for OpColRefFOR regardless of Imm.
	forNode := ColRefFOR(0, 8, 100)
	if r := compressedColRange(forNode); r.lo != math.MinInt64 || r.hi != math.MaxInt64 {
		t.Fatalf("compressedColRange(OpColRefFOR) = %+v, want fullRange", r)
	}

	// Verify caller-provided ranges still tighten OpColRefFOR.
	progWithAbs := &Program{
		NumCols:    1,
		FilterNode: -1,
		ValueNode:  1,
		Sink:       SinkSumI64,
		Nodes: []Node{
			ColRefFOR(0, 8, 10),
			Unary(OpAbs, 0),
		},
	}
	vp, err := VerifyIR(progWithAbs)
	if err != nil {
		t.Fatalf("VerifyIR: %v", err)
	}
	optTight, _ := vp.PartialEval([]ColRange{{Min: 5, Max: 20, HasNulls: false}})
	if optTight.Nodes[optTight.ValueNode].Op != OpColRefFOR {
		t.Fatalf("expected caller range [5,20] to eliminate OpAbs, got %v", optTight.Nodes[optTight.ValueNode].Op)
	}
	optOpen, err := Optimize(progWithAbs)
	if err != nil {
		t.Fatalf("Optimize: %v", err)
	}
	if optOpen.Nodes[optOpen.ValueNode].Op != OpAbs {
		t.Fatalf("expected OpAbs retained without caller range on OpColRefFOR, got %v", optOpen.Nodes[optOpen.ValueNode].Op)
	}

	// Pack 8-bit raw values [0, 1, 5, 16, 63, 64, 127, 255].
	raw := []byte{0, 1, 5, 16, 63, 64, 127, 255}
	ops := []struct {
		name  string
		build func() *Program
	}{
		{"OpAbs", func() *Program {
			return &Program{NumCols: 1, FilterNode: -1, ValueNode: 1, Sink: SinkProjectI64,
				Nodes: []Node{ColRefFOR(0, 8, 100), Unary(OpAbs, 0)}}
		}},
		{"OpDivConst", func() *Program {
			return &Program{NumCols: 1, FilterNode: -1, ValueNode: 1, Sink: SinkProjectI64,
				Nodes: []Node{ColRefFOR(0, 8, 100), {Op: OpDivConst, A: 0, Imm: 8}}}
		}},
		{"OpModConst", func() *Program {
			return &Program{NumCols: 1, FilterNode: -1, ValueNode: 1, Sink: SinkProjectI64,
				Nodes: []Node{ColRefFOR(0, 8, 100), {Op: OpModConst, A: 0, Imm: 8}}}
		}},
		{"OpBetween", func() *Program {
			return &Program{NumCols: 1, FilterNode: 3, ValueNode: -1, Sink: SinkCount,
				Nodes: []Node{ColRefFOR(0, 8, 100), ConstI64(50), ConstI64(150), Ternary(OpBetween, 0, 1, 2)}}
		}},
		{"OpInBitset64", func() *Program {
			return &Program{NumCols: 1, FilterNode: 1, ValueNode: -1, Sink: SinkCount,
				Nodes: []Node{ColRefFOR(0, 8, 100), {Op: OpInBitset64, A: 0, Imm: 90, Mask: 0x0001_0001_0001_0001}}}
		}},
	}

	cache := NewCodeCache(0)
	defer cache.Close()
	fc := NewFastCompiler(cache)
	defer fc.Close()

	// Test both positive and negative CompressedBase (and LiftLiteralsToParams + CodeCache).
	bases := []int64{0, 100, -100, -250, 50000, -50000}
	for _, tc := range ops {
		t.Run(tc.name, func(t *testing.T) {
			p := tc.build()
			var tmplBuf [MaxOps]Node
			tmpl, bound, lifted := LiftLiteralsToParams(p, tmplBuf[:0])
			if !lifted {
				t.Fatalf("expected OpColRefFOR base immediate to be lifted")
			}
			// Compile via FastCompiler & directly via CodeCache.
			plan, err := fc.Compile(p)
			if err != nil {
				t.Fatalf("FastCompiler.Compile: %v", err)
			}
			cp, err := cache.Compile(&tmpl)
			if err != nil {
				t.Fatalf("CodeCache.Compile(tmpl): %v", err)
			}
			for _, extraBase := range bases {
				var inPlan, inTmpl, inWant EvalInput
				inPlan.RowCount = len(raw)
				inPlan.CompressedCols[0] = raw
				inPlan.OutI64 = make([]int64, len(raw))
				inPlan.OutNulls = make([]uint64, 1)
				inPlan.CompressedBase[0] = extraBase

				inTmpl = inPlan
				inTmpl.OutI64 = make([]int64, len(raw))
				inTmpl.OutNulls = make([]uint64, 1)
				inTmpl.ParamsI64 = bound.I64
				inTmpl.CompressedBase[0] = bound.CompressedBase[0] + extraBase

				inWant = inPlan
				inWant.OutI64 = make([]int64, len(raw))
				inWant.OutNulls = make([]uint64, 1)

				var resPlan, resTmpl, resWant EvalResult
				if err := plan.Eval(&inPlan, &resPlan); err != nil {
					t.Fatalf("base=%d plan.Eval: %v", extraBase, err)
				}
				if err := cp.Eval(&inTmpl, &resTmpl); err != nil {
					t.Fatalf("base=%d cp.Eval: %v", extraBase, err)
				}
				if err := EvalInterpreted(p, &inWant, &resWant); err != nil {
					t.Fatalf("base=%d EvalInterpreted: %v", extraBase, err)
				}
				if resPlan.Count != resWant.Count || resTmpl.Count != resWant.Count {
					t.Fatalf("base=%d count mismatch plan=%d tmpl=%d want=%d", extraBase, resPlan.Count, resTmpl.Count, resWant.Count)
				}
				if p.Sink == SinkProjectI64 {
					for r := range raw {
						if inPlan.OutI64[r] != inWant.OutI64[r] || inTmpl.OutI64[r] != inWant.OutI64[r] {
							t.Fatalf("base=%d row %d mismatch plan=%d tmpl=%d want=%d", extraBase, r, inPlan.OutI64[r], inTmpl.OutI64[r], inWant.OutI64[r])
						}
					}
				}
			}
		})
	}
}

func TestHashGroupSumWithStrViewHashProbe(t *testing.T) {
	rows := []string{
		"paid",
		"pending",
		"eu_extended_region_value",
		"missing_long_value_12345",
		"paid",
		"abcdefghijklm",
	}
	var arena StringArena
	svCol := make([]StringView16, len(rows))
	for i, s := range rows {
		svCol[i] = arena.AppendString(s)
	}
	svNulls := []uint64{1 << 4} // row 4 NULL
	tbl := BuildStrProbeTable([][]byte{
		[]byte("paid"),
		[]byte("eu_extended_region_value"),
		[]byte("abcdefghijklm"),
	})

	p := &Program{
		NumCols:    2,
		FilterNode: 0,
		ValueNode:  1,
		GroupCol:   1,
		Sink:       SinkHashGroupSum,
		Nodes: []Node{
			StrViewHashProbe(0, 0),
			ColRef(0),
		},
	}

	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatalf("VerifyIR: %v", err)
	}
	if runtime.GOARCH == "arm64" {
		if _, _, _, err := vp.EmitARM64Hash(); err != nil {
			t.Fatalf("EmitARM64Hash failed verifier: %v", err)
		}
	}

	cache := NewCodeCache(0)
	defer cache.Close()
	cp, err := cache.Compile(p)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}

	makeIn := func() EvalInput {
		var in EvalInput
		in.RowCount = len(rows)
		in.Cols[0] = []int64{10, 20, 30, 40, 50, 60}
		in.Cols[1] = []int64{1, 1, 2, 2, 1, 2}
		in.StrViewCols[0] = svCol
		in.StrViewArenas[0] = arena.Bytes()
		in.StrViewNulls[0] = svNulls
		in.StrProbeTables[0] = tbl
		in.HashKeys = make([]int64, 32)
		in.HashSums = make([]int64, 32)
		in.HashCounts = make([]uint64, 32)
		in.HashTouched = make([]uint32, 32)
		return in
	}

	inGot, inWant := makeIn(), makeIn()
	var got, want EvalResult
	if err := cp.Eval(&inGot, &got); err != nil {
		t.Fatalf("compiled Eval: %v", err)
	}
	if err := EvalInterpreted(p, &inWant, &want); err != nil {
		t.Fatalf("EvalInterpreted: %v", err)
	}
	if got.Count != want.Count || got.HashGroups != want.HashGroups {
		t.Fatalf("result mismatch got=%+v want=%+v", got, want)
	}
	for s := range 32 {
		if inGot.HashCounts[s] != inWant.HashCounts[s] || inGot.HashKeys[s] != inWant.HashKeys[s] || inGot.HashSums[s] != inWant.HashSums[s] {
			t.Fatalf("slot %d mismatch got=(k=%d s=%d c=%d) want=(k=%d s=%d c=%d)",
				s, inGot.HashKeys[s], inGot.HashSums[s], inGot.HashCounts[s],
				inWant.HashKeys[s], inWant.HashSums[s], inWant.HashCounts[s])
		}
	}
}
