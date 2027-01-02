package exprjit

import (
	"math"
	"sync"
	"testing"
)

func makeAutoParamCountProg(cmp Op, lit int64) Program {
	return Program{
		NumCols: 1,
		Nodes: []Node{
			ColRef(0),
			ConstI64(lit),
			Binary(cmp, 0, 1),
		},
		FilterNode: 2,
		ValueNode:  -1,
		Sink:       SinkCount,
	}
}

func makeAutoParamSumProg(cmp Op, lit int64) Program {
	return Program{
		NumCols: 1,
		Nodes: []Node{
			ColRef(0),
			ConstI64(lit),
			Binary(cmp, 0, 1),
		},
		FilterNode: 2,
		ValueNode:  0,
		Sink:       SinkSumI64,
	}
}

func TestLiftLiteralsToParams(t *testing.T) {
	t.Run("NilAndEmpty", func(t *testing.T) {
		var buf [MaxOps]Node
		if _, _, lifted := LiftLiteralsToParams(nil, buf[:0]); lifted {
			t.Fatal("expected nil program not lifted")
		}
		if _, _, lifted := LiftLiteralsToParams(&Program{}, buf[:0]); lifted {
			t.Fatal("expected empty program not lifted")
		}
	})

	t.Run("BasicAndBufferReuse", func(t *testing.T) {
		p := makeAutoParamCountProg(OpGt, 42)
		var buf [MaxOps]Node
		tmpl, bound, lifted := LiftLiteralsToParams(&p, buf[:0])
		if !lifted {
			t.Fatal("expected program to be lifted")
		}
		if &tmpl.Nodes[0] != &buf[0] {
			t.Fatal("expected dstNodes backing array to be reused")
		}
		if tmpl.Nodes[1].Op != OpParamI64 || tmpl.Nodes[1].Imm != 0 {
			t.Fatalf("expected OpParamI64(0), got %+v", tmpl.Nodes[1])
		}
		if bound.I64Mask != 1 || bound.F64Mask != 0 || bound.I64[0] != 42 {
			t.Fatalf("unexpected bound params: %+v", bound)
		}
		if p.Nodes[1].Op != OpConstI64 || p.Nodes[1].Imm != 42 {
			t.Fatal("LiftLiteralsToParams mutated source program")
		}
		if _, err := VerifyIR(&tmpl); err != nil {
			t.Fatalf("lifted template failed VerifyIR: %v", err)
		}
	})

	t.Run("PreservesExplicitParamSlots", func(t *testing.T) {
		p := Program{
			NumCols: 2,
			Nodes: []Node{
				ColRef(0),
				ParamI64(0),
				Binary(OpGt, 0, 1),
				F64ColRef(1),
				ParamF64(2),
				Binary(OpF64Lt, 3, 4),
				ConstI64(100),
				Binary(OpLt, 0, 6),
				F64Const(3.5),
				Binary(OpF64Gt, 3, 8),
				Binary(OpAnd, 2, 5),
				Binary(OpAnd, 10, 7),
				Binary(OpAnd, 11, 9),
			},
			FilterNode: 12,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		var buf [MaxOps]Node
		tmpl, bound, lifted := LiftLiteralsToParams(&p, buf[:0])
		if !lifted {
			t.Fatal("expected lifted=true")
		}
		if tmpl.Nodes[1].Op != OpParamI64 || tmpl.Nodes[1].Imm != 0 {
			t.Fatalf("explicit param 0 changed: %+v", tmpl.Nodes[1])
		}
		if tmpl.Nodes[4].Op != OpParamF64 || tmpl.Nodes[4].Imm != 2 {
			t.Fatalf("explicit param 2 changed: %+v", tmpl.Nodes[4])
		}
		if tmpl.Nodes[6].Op != OpParamI64 || tmpl.Nodes[6].Imm != 1 {
			t.Fatalf("expected lifted i64 in free slot 1, got %+v", tmpl.Nodes[6])
		}
		if tmpl.Nodes[8].Op != OpParamF64 || tmpl.Nodes[8].Imm != 3 {
			t.Fatalf("expected lifted f64 in free slot 3, got %+v", tmpl.Nodes[8])
		}
		if bound.I64Mask != (1<<1) || bound.I64[1] != 100 {
			t.Fatalf("unexpected i64 bound: mask=%x val=%d", bound.I64Mask, bound.I64[1])
		}
		if bound.F64Mask != (1<<3) || bound.F64[3] != 3.5 {
			t.Fatalf("unexpected f64 bound: mask=%x val=%v", bound.F64Mask, bound.F64[3])
		}
		if _, err := VerifyIR(&tmpl); err != nil {
			t.Fatalf("VerifyIR failed: %v", err)
		}
	})
}

func TestLiftLiteralsToParamsSpecialAndLimits(t *testing.T) {
	t.Run("SpecialFloatAndIntBits", func(t *testing.T) {
		negZero := math.Copysign(0, -1)
		customNaN := math.Float64frombits(0x7ff8000000001234)
		posInf := math.Inf(1)
		negInf := math.Inf(-1)

		p := Program{
			NumCols: 0,
			Nodes: []Node{
				F64Const(negZero),
				F64Const(customNaN),
				F64Const(posInf),
				F64Const(negInf),
				ConstI64(math.MinInt64),
				ConstI64(math.MaxInt64),
			},
			FilterNode: -1,
			ValueNode:  0,
			Sink:       SinkSumF64,
		}
		var buf [MaxOps]Node
		tmpl, bound, lifted := LiftLiteralsToParams(&p, buf[:0])
		if !lifted {
			t.Fatal("expected lifted=true")
		}
		if _, err := VerifyIR(&tmpl); err != nil {
			t.Fatalf("VerifyIR failed: %v", err)
		}
		wantF64 := []uint64{
			math.Float64bits(negZero),
			math.Float64bits(customNaN),
			math.Float64bits(posInf),
			math.Float64bits(negInf),
		}
		for i, want := range wantF64 {
			if got := math.Float64bits(bound.F64[i]); got != want {
				t.Fatalf("slot %d bits = 0x%x, want 0x%x", i, got, want)
			}
		}
		if bound.I64[4] != math.MinInt64 || bound.I64[5] != math.MaxInt64 {
			t.Fatalf("unexpected int64 bounds: %d, %d", bound.I64[4], bound.I64[5])
		}
	})

	t.Run("MoreThanMaxParams", func(t *testing.T) {
		const total = MaxParams + 4
		nodes := make([]Node, 0, total*2)
		nodes = append(nodes, ConstI64(1))
		for i := 1; i < total; i++ {
			nodes = append(nodes, ConstI64(int64(i+1)))
			nodes = append(nodes, Binary(OpAdd, int32(len(nodes)-2), int32(len(nodes)-1)))
		}
		p := Program{
			NumCols:    0,
			Nodes:      nodes,
			FilterNode: -1,
			ValueNode:  len(nodes) - 1,
			Sink:       SinkSumI64,
		}
		var buf [MaxOps]Node
		tmpl, bound, lifted := LiftLiteralsToParams(&p, buf[:0])
		if !lifted {
			t.Fatal("expected lifted=true")
		}
		if bound.I64Mask != 0xffff {
			t.Fatalf("expected all 16 slots used, got 0x%x", bound.I64Mask)
		}
		paramCount, constCount := 0, 0
		for i := range tmpl.Nodes {
			switch tmpl.Nodes[i].Op {
			case OpParamI64:
				paramCount++
			case OpConstI64:
				constCount++
			}
		}
		if paramCount != MaxParams || constCount != 4 {
			t.Fatalf("got %d params and %d consts, want %d and 4", paramCount, constCount, MaxParams)
		}
		if _, err := VerifyIR(&tmpl); err != nil {
			t.Fatalf("VerifyIR failed: %v", err)
		}
	})

	t.Run("NeverLiftsEmbeddedImmediates", func(t *testing.T) {
		p := Program{
			NumCols: 4,
			Nodes: []Node{
				ColRef(0),
				{Op: OpDivConst, A: 0, B: -1, C: -1, Imm: 7},
				{Op: OpModConst, A: 1, B: -1, C: -1, Imm: 5},
				InBitset64(2, 10, 0b10101),
				ColRefFOR(1, 8, 100),
				ColRefALP(2, 8, 50),
				BitsetSlot(2, 0),
				HashProbeSlotExists(1, 0),
				HashProbeSlotI64(1, 0),
				BloomProbe(3, 0),
				{Op: OpColRefFSSTEq, Col: 0, Imm: 1, A: -1, B: -1, C: -1},
				{Op: OpJSONBGetI64, Col: 0, Imm: 2, A: -1, B: -1, C: -1},
				{Op: OpParamI64, Imm: 99, A: -1, B: -1, C: -1}, // invalid slot must not panic
			},
			FilterNode: -1,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		var buf [MaxOps]Node
		tmpl, bound, lifted := LiftLiteralsToParams(&p, buf[:0])
		if !lifted || bound.I64Mask != 0 || bound.F64Mask != 0 {
			t.Fatalf("expected only FOR/ALP bases lifted, got lifted=%v bound=%+v", lifted, bound)
		}
		if bound.CompressedBaseMask != (1<<1)|(1<<2) || bound.CompressedBase[1] != 100 || bound.CompressedBase[2] != 50 {
			t.Fatalf("unexpected CompressedBase lift: mask=%#x bases=%v", bound.CompressedBaseMask, bound.CompressedBase[:4])
		}
		for i := range p.Nodes {
			want := p.Nodes[i]
			if i == 4 || i == 5 {
				want.Imm = 0
			}
			if tmpl.Nodes[i] != want {
				t.Fatalf("node %d changed: %+v != %+v", i, tmpl.Nodes[i], want)
			}
		}
	})
}

func TestFastCompilerParity(t *testing.T) {
	col0 := []int64{
		math.MinInt64, -100, -1, 0, 1, 5, 10, 15, 20, 42, 100, 1000, math.MaxInt64,
		3, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, -50, -10, 0, 8, 16, 64, 128, 255,
	}
	negZero := math.Copysign(0, -1)
	col1 := make([]float64, len(col0))
	for i := range col1 {
		col1[i] = float64(i - 10)
	}
	col1[0] = negZero
	col1[1] = 0.0
	col1[2] = math.NaN()
	col1[3] = math.Inf(-1)
	col1[4] = math.Inf(1)

	baseIn := EvalInput{
		RowCount: len(col0),
	}
	baseIn.Cols[0] = col0
	baseIn.F64Cols[1] = col1
	baseIn.ParamsI64[0] = 10
	baseIn.ParamsF64[1] = 5.0
	origParamsI64 := baseIn.ParamsI64
	origParamsF64 := baseIn.ParamsF64

	cache := NewCodeCache(0)
	defer cache.Close()
	fc := NewFastCompiler(cache)
	defer fc.Close()

	check := func(name string, p Program) {
		t.Helper()
		var wantInterp, wantJIT, got EvalResult
		if err := EvalInterpreted(&p, &baseIn, &wantInterp); err != nil {
			t.Fatalf("%s: EvalInterpreted failed: %v", name, err)
		}
		cp, err := cache.Compile(&p)
		if err != nil {
			t.Fatalf("%s: CodeCache.Compile failed: %v", name, err)
		}
		defer cp.Release()
		if err := cp.Eval(&baseIn, &wantJIT); err != nil {
			t.Fatalf("%s: cp.Eval failed: %v", name, err)
		}

		plan, err := fc.Compile(&p)
		if err != nil {
			t.Fatalf("%s: FastCompiler.Compile failed: %v", name, err)
		}
		if err := plan.Eval(&baseIn, &got); err != nil {
			t.Fatalf("%s: plan.Eval failed: %v", name, err)
		}
		if baseIn.ParamsI64 != origParamsI64 || baseIn.ParamsF64 != origParamsF64 {
			t.Fatalf("%s: Eval mutated caller EvalInput params", name)
		}
		if got.Count != wantInterp.Count || got.Sum != wantInterp.Sum {
			t.Fatalf("%s: mismatch vs interp: got=%+v want=%+v", name, got, wantInterp)
		}
		if got.Count != wantJIT.Count || got.Sum != wantJIT.Sum {
			t.Fatalf("%s: mismatch vs CodeCache: got=%+v want=%+v", name, got, wantJIT)
		}
		if math.Float64bits(got.SumF64) != math.Float64bits(wantInterp.SumF64) {
			t.Fatalf("%s: SumF64 mismatch vs interp: got=%v want=%v", name, got.SumF64, wantInterp.SumF64)
		}
	}

	// Comparison operators with multiple distinct literals reusing templates.
	for _, op := range []Op{OpGt, OpGe, OpLt, OpLe, OpEq, OpNe} {
		for _, lit := range []int64{math.MinInt64, -10, 0, 10, 42, math.MaxInt64} {
			check(opMeta[op].Name, makeAutoParamCountProg(op, lit))
		}
	}

	// BETWEEN
	check("Between", Program{
		NumCols: 1,
		Nodes: []Node{
			ColRef(0),
			ConstI64(5),
			ConstI64(42),
			Ternary(OpBetween, 0, 1, 2),
		},
		FilterNode: 3,
		ValueNode:  0,
		Sink:       SinkSumI64,
	})

	// Compound AND / OR
	check("CompoundAndOr", Program{
		NumCols: 1,
		Nodes: []Node{
			ColRef(0),
			ConstI64(0),
			ConstI64(25),
			ConstI64(100),
			Binary(OpGt, 0, 1),
			Binary(OpLt, 0, 2),
			Binary(OpAnd, 4, 5),
			Binary(OpGe, 0, 3),
			Binary(OpOr, 6, 7),
		},
		FilterNode: 8,
		ValueNode:  -1,
		Sink:       SinkCount,
	})

	// Mixed explicit + lifted params (int64 + float64)
	check("MixedExplicitAndLifted", Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(0),
			ParamI64(0),
			Binary(OpGt, 0, 1),
			ConstI64(100),
			Binary(OpLt, 0, 3),
			Binary(OpAnd, 2, 4),
			F64ColRef(1),
			ParamF64(1),
			Binary(OpF64Ge, 6, 7),
			F64Const(20.0),
			Binary(OpF64Le, 6, 9),
			Binary(OpAnd, 8, 10),
			Binary(OpAnd, 5, 11),
		},
		FilterNode: 12,
		ValueNode:  -1,
		Sink:       SinkCount,
	})
}

func TestFastCompilerParityEdgeCases(t *testing.T) {
	col0 := []int64{
		math.MinInt64, -100, -1, 0, 1, 5, 10, 15, 20, 42, 100, 1000, math.MaxInt64,
		3, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, -50, -10, 0, 8, 16, 64, 128, 255,
	}
	negZero := math.Copysign(0, -1)
	col1 := make([]float64, len(col0))
	for i := range col1 {
		col1[i] = float64(i - 10)
	}
	col1[0] = negZero
	col1[1] = 0.0
	col1[2] = math.NaN()
	col1[3] = math.Inf(-1)
	col1[4] = math.Inf(1)
	baseIn := EvalInput{RowCount: len(col0)}
	baseIn.Cols[0] = col0
	baseIn.F64Cols[1] = col1
	baseIn.ParamsI64[0] = 10
	baseIn.ParamsF64[1] = 5.0
	cache := NewCodeCache(0)
	defer cache.Close()
	fc := NewFastCompiler(cache)
	defer fc.Close()
	check := func(name string, p Program) {
		t.Helper()
		var wantInterp, wantJIT, got EvalResult
		if err := EvalInterpreted(&p, &baseIn, &wantInterp); err != nil {
			t.Fatalf("%s: EvalInterpreted failed: %v", name, err)
		}
		cp, err := cache.Compile(&p)
		if err != nil {
			t.Fatalf("%s: CodeCache.Compile failed: %v", name, err)
		}
		defer cp.Release()
		if err := cp.Eval(&baseIn, &wantJIT); err != nil {
			t.Fatalf("%s: cp.Eval failed: %v", name, err)
		}
		plan, err := fc.Compile(&p)
		if err != nil {
			t.Fatalf("%s: FastCompiler.Compile failed: %v", name, err)
		}
		if err := plan.Eval(&baseIn, &got); err != nil {
			t.Fatalf("%s: plan.Eval failed: %v", name, err)
		}
		if got.Count != wantInterp.Count || got.Sum != wantInterp.Sum ||
			got.Count != wantJIT.Count || got.Sum != wantJIT.Sum ||
			math.Float64bits(got.SumF64) != math.Float64bits(wantInterp.SumF64) {
			t.Fatalf("%s: parity mismatch: got=%+v interp=%+v jit=%+v", name, got, wantInterp, wantJIT)
		}
	}

	// Special float64 literals (-0.0, NaN, +Inf, -Inf)
	for _, f := range []float64{negZero, 0.0, math.NaN(), math.Inf(-1), math.Inf(1)} {
		for _, op := range []Op{OpF64Eq, OpF64Ne, OpF64Lt, OpF64Le, OpF64Gt, OpF64Ge} {
			check("F64_"+opMeta[op].Name, Program{
				NumCols: 2,
				Nodes: []Node{
					F64ColRef(1),
					F64Const(f),
					Binary(op, 0, 1),
				},
				FilterNode: 2,
				ValueNode:  -1,
				Sink:       SinkCount,
			})
		}
	}

	// Embedded immediates (DivConst, ModConst, InBitset64) alongside liftable literal.
	check("EmbeddedImmediates", Program{
		NumCols: 1,
		Nodes: []Node{
			ColRef(0),
			{Op: OpDivConst, A: 0, B: -1, C: -1, Imm: 3},
			{Op: OpModConst, A: 0, B: -1, C: -1, Imm: 5},
			ConstI64(2),
			Binary(OpGe, 1, 3),
			InBitset64(2, 0, 0b0101),
			Binary(OpAnd, 4, 5),
		},
		FilterNode: 6,
		ValueNode:  -1,
		Sink:       SinkCount,
	})

	// > MaxParams constants
	{
		const total = MaxParams + 4
		nodes := make([]Node, 0, total*2)
		nodes = append(nodes, ConstI64(1))
		for i := 1; i < total; i++ {
			nodes = append(nodes, ConstI64(int64(i+1)))
			nodes = append(nodes, Binary(OpAdd, int32(len(nodes)-2), int32(len(nodes)-1)))
		}
		check("MoreThanMaxParams", Program{
			NumCols:    0,
			Nodes:      nodes,
			FilterNode: -1,
			ValueNode:  len(nodes) - 1,
			Sink:       SinkSumI64,
		})
	}

	// Non-lifted program (no constants)
	check("NoConstants", Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0)},
		FilterNode: -1,
		ValueNode:  0,
		Sink:       SinkSumI64,
	})

	st := fc.Stats()
	if st.L1Hits == 0 || st.L1Misses == 0 || st.LiftedCount == 0 {
		t.Fatalf("unexpected stats: %+v", st)
	}

	// Verify invalid IR returns an error.
	if _, err := fc.Compile(&Program{}); err == nil {
		t.Fatal("expected error for empty invalid IR")
	}
	if _, err := fc.Compile(nil); err == nil {
		t.Fatal("expected error for nil program")
	}
	// Verify Close rejects subsequent compiles.
	if err := fc.Close(); err != nil {
		t.Fatalf("Close failed: %v", err)
	}
	if _, err := fc.Compile(&Program{NumCols: 1, Nodes: []Node{ColRef(0)}, FilterNode: -1, ValueNode: 0, Sink: SinkSumI64}); err != ErrCacheClosed {
		t.Fatalf("expected ErrCacheClosed after Close, got %v", err)
	}
}

func TestFastCompilerCollisionSafety(t *testing.T) {
	col := []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	in := EvalInput{RowCount: len(col)}
	in.Cols[0] = col

	fc := NewFastCompiler(nil)
	defer fc.Close()

	pGt := makeAutoParamCountProg(OpGt, 5)
	pLt := makeAutoParamCountProg(OpLt, 5)

	planGt, err := fc.Compile(&pGt)
	if err != nil {
		t.Fatalf("Compile pGt failed: %v", err)
	}
	fpLt, _, _, _ := fastTemplateHash(&pLt, nil)
	setLt := fpLt & (fastCacheSets - 1)

	// Poison L1 way 0 with matching fingerprint but WRONG template (pGt).
	fc.sets[setLt][0].Store(&fastCacheSlot{
		fp:   fpLt,
		tmpl: pGt.clone(),
		cp:   planGt.cp,
	})

	planLt, err := fc.Compile(&pLt)
	if err != nil {
		t.Fatalf("Compile pLt failed: %v", err)
	}
	var res EvalResult
	if err := planLt.Eval(&in, &res); err != nil {
		t.Fatalf("Eval pLt failed: %v", err)
	}
	if res.Count != 4 { // 1,2,3,4 < 5
		t.Fatalf("Program.Equal failed to catch fp collision: got count=%d, want 4", res.Count)
	}

	// Eviction / overwrite across > fastCacheSets*fastCacheWays distinct structural templates.
	for i := range fastCacheSets + 32 {
		nodes := []Node{ColRef(0)}
		prev := int32(0)
		// Vary DAG shape using harmless zero-add chains so templates are distinct.
		for k := 0; k < (i%16)+1; k++ {
			nodes = append(nodes, ParamI64(0))
			nodes = append(nodes, Binary(OpAdd, prev, int32(len(nodes)-1)))
			prev = int32(len(nodes) - 1)
		}
		if i/16 > 0 {
			nodes = append(nodes, ConstI64(int64(i/16)))
			nodes = append(nodes, Binary(OpSub, prev, int32(len(nodes)-1)))
			prev = int32(len(nodes) - 1)
		}
		litIdx := int32(len(nodes))
		p := Program{
			NumCols: 1,
			Nodes: append(nodes,
				ConstI64(int64((i%5)+1)),
				Binary(OpGt, prev, litIdx),
			),
			FilterNode: int(litIdx) + 1,
			ValueNode:  -1,
			Sink:       SinkCount,
		}
		plan, err := fc.Compile(&p)
		if err != nil {
			t.Fatalf("template %d Compile failed: %v", i, err)
		}
		var got, want EvalResult
		if err := plan.Eval(&in, &got); err != nil {
			t.Fatalf("template %d plan.Eval failed: %v", i, err)
		}
		if err := EvalInterpreted(&p, &in, &want); err != nil {
			t.Fatalf("template %d interp failed: %v", i, err)
		}
		if got.Count != want.Count {
			t.Fatalf("template %d mismatch: got=%d want=%d", i, got.Count, want.Count)
		}
	}
}

func makeDistinctTemplate(id int) Program {
	nodes := []Node{ColRef(0)}
	prev := int32(0)
	// Encode id bits into distinct Add/Sub DAG shapes using ParamI64(0) == 0.
	for k := range 14 {
		nodes = append(nodes, ParamI64(0))
		op := OpAdd
		if (id>>uint(k))&1 != 0 {
			op = OpSub
		}
		nodes = append(nodes, Binary(op, prev, int32(len(nodes)-1)))
		prev = int32(len(nodes) - 1)
	}
	litIdx := int32(len(nodes))
	return Program{
		NumCols: 1,
		Nodes: append(nodes,
			ConstI64(5),
			Binary(OpGt, prev, litIdx),
		),
		FilterNode: int(litIdx) + 1,
		ValueNode:  -1,
		Sink:       SinkCount,
	}
}

func TestFastCompilerSetAssociativeNoThrash(t *testing.T) {
	// Find 2 distinct templates hashing to the exact same 512-way set.
	seen := make(map[uint64]Program, fastCacheSets)
	var pA, pB Program
	var targetSet uint64
	found := false
	for id := range 1 << 14 {
		p := makeDistinctTemplate(id)
		fp, _, _, _ := fastTemplateHash(&p, nil)
		setIdx := fp & (fastCacheSets - 1)
		if prev, ok := seen[setIdx]; ok {
			pA, pB = prev, p
			targetSet = setIdx
			found = true
			break
		}
		seen[setIdx] = p
	}
	if !found {
		t.Fatal("failed to find two templates colliding in the same set")
	}

	col := []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	in := EvalInput{RowCount: len(col)}
	in.Cols[0] = col

	fc := NewFastCompiler(nil)
	defer fc.Close()

	// Warm both colliding templates into the same set (way 0 and way 1).
	if _, err := fc.Compile(&pA); err != nil {
		t.Fatalf("warm pA: %v", err)
	}
	if _, err := fc.Compile(&pB); err != nil {
		t.Fatalf("warm pB: %v", err)
	}
	if fc.sets[targetSet][0].Load() == nil || fc.sets[targetSet][1].Load() == nil {
		t.Fatalf("expected both ways of set %d occupied", targetSet)
	}

	before := fc.Stats()
	const pairs = 100
	var res EvalResult
	for range pairs {
		for _, p := range []*Program{&pA, &pB} {
			pl, err := fc.Compile(p)
			if err != nil {
				t.Fatalf("Compile: %v", err)
			}
			res = EvalResult{}
			if err := pl.Eval(&in, &res); err != nil {
				t.Fatalf("Eval: %v", err)
			}
			if res.Count != 5 { // 6,7,8,9,10 > 5
				t.Fatalf("Count=%d want 5", res.Count)
			}
		}
	}
	after := fc.Stats()
	if after.L1Misses != before.L1Misses {
		t.Fatalf("expected 0 thrashing misses on 2 colliding templates, got %d", after.L1Misses-before.L1Misses)
	}
	if got := after.L1Hits - before.L1Hits; got != pairs*2 {
		t.Fatalf("expected %d L1 hits, got %d", pairs*2, got)
	}

	if !raceEnabled {
		allocs := testing.AllocsPerRun(100, func() {
			plA, err := fc.Compile(&pA)
			if err != nil {
				t.Fatal(err)
			}
			res = EvalResult{}
			if err := plA.Eval(&in, &res); err != nil {
				t.Fatal(err)
			}
			plB, err := fc.Compile(&pB)
			if err != nil {
				t.Fatal(err)
			}
			res = EvalResult{}
			if err := plB.Eval(&in, &res); err != nil {
				t.Fatal(err)
			}
		})
		if allocs != 0 {
			t.Fatalf("expected 0 allocs/op on alternating colliding templates, got %.2f", allocs)
		}
	}
}

func TestFastCompilerConcurrency(t *testing.T) {
	col := make([]int64, 128)
	for i := range col {
		col[i] = int64(i)
	}
	in := EvalInput{RowCount: len(col)}
	in.Cols[0] = col

	fc := NewFastCompiler(nil)
	defer fc.Close()

	const workers = 8
	queries := scaleRaceIters(1000)

	var wg sync.WaitGroup
	errCh := make(chan error, workers)
	for w := range workers {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range queries {
				lit := int64((id*131 + i) % 128)
				var p Program
				if (i & 1) == 0 {
					p = makeAutoParamCountProg(OpGt, lit)
				} else {
					p = makeAutoParamSumProg(OpLe, lit)
				}
				plan, err := fc.Compile(&p)
				if err != nil {
					errCh <- err
					return
				}
				var got EvalResult
				if err := plan.Eval(&in, &got); err != nil {
					errCh <- err
					return
				}
				var wantCount uint64
				if (i & 1) == 0 {
					wantCount = uint64(127 - lit)
				} else {
					wantCount = uint64(lit + 1)
				}
				if got.Count != wantCount {
					errCh <- ErrVerifyRejected
					return
				}
			}
		}(w)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent worker failed: %v", err)
	}
	st := fc.Stats()
	if st.L1Misses == 0 || st.L1Hits == 0 {
		t.Fatalf("expected both hits and misses, got %+v", st)
	}
}

func TestFastCompilerZeroAllocs(t *testing.T) {
	if raceEnabled {
		t.Skip("alloc assertions require -race=false")
	}
	col := make([]int64, 64)
	for i := range col {
		col[i] = int64(i)
	}
	in := EvalInput{RowCount: len(col)}
	in.Cols[0] = col

	fc := NewFastCompiler(nil)
	defer fc.Close()

	// Warm the template.
	warm := makeAutoParamCountProg(OpGt, 10)
	plan, err := fc.Compile(&warm)
	if err != nil {
		t.Fatalf("warm Compile failed: %v", err)
	}
	var res EvalResult
	if err := plan.Eval(&in, &res); err != nil {
		t.Fatalf("warm Eval failed: %v", err)
	}

	var i int64
	allocs := testing.AllocsPerRun(100, func() {
		i++
		p := makeAutoParamCountProg(OpGt, i%64)
		pl, err := fc.Compile(&p)
		if err != nil {
			t.Fatal(err)
		}
		res = EvalResult{}
		if err := pl.Eval(&in, &res); err != nil {
			t.Fatal(err)
		}
	})
	if allocs != 0 {
		t.Fatalf("expected 0 allocs/op on warm FastCompiler.Compile+Eval, got %.2f", allocs)
	}
}

func BenchmarkFastCompilerColdCodeCache(b *testing.B) {
	const batch = 1000
	progs := make([]Program, batch)
	for i := range batch {
		progs[i] = makeAutoParamCountProg(OpGt, int64(i))
	}
	b.ReportAllocs()
	b.ResetTimer()
	i := 0
	for i < b.N {
		cache := NewCodeCache(0)
		for j := 0; j < batch && i < b.N; j, i = j+1, i+1 {
			cp, err := cache.Compile(&progs[j])
			if err != nil {
				cache.Close()
				b.Fatal(err)
			}
			cp.Release()
		}
		_ = cache.Close()
	}
}

func BenchmarkFastCompilerLifted(b *testing.B) {
	const batch = 1000
	progs := make([]Program, batch)
	for i := range batch {
		progs[i] = makeAutoParamCountProg(OpGt, int64(i))
	}
	fc := NewFastCompiler(nil)
	defer fc.Close()

	// Warm the single template once (steady-state distinct-literal workload).
	if _, err := fc.Compile(&progs[0]); err != nil {
		b.Fatal(err)
	}

	b.ReportAllocs()
	b.ResetTimer()
	for i := range b.N {
		plan, err := fc.Compile(&progs[i%batch])
		if err != nil {
			b.Fatal(err)
		}
		_ = plan
	}
}

func BenchmarkFastCompilerLiftedAndEval(b *testing.B) {
	const batch = 1000
	progs := make([]Program, batch)
	for i := range batch {
		progs[i] = makeAutoParamCountProg(OpGt, int64(i))
	}
	col := make([]int64, 1024)
	for i := range col {
		col[i] = int64(i)
	}
	in := EvalInput{RowCount: len(col)}
	in.Cols[0] = col

	fc := NewFastCompiler(nil)
	defer fc.Close()
	if _, err := fc.Compile(&progs[0]); err != nil {
		b.Fatal(err)
	}

	var res EvalResult
	b.ReportAllocs()
	b.ResetTimer()
	for i := range b.N {
		plan, err := fc.Compile(&progs[i%batch])
		if err != nil {
			b.Fatal(err)
		}
		res = EvalResult{}
		if err := plan.Eval(&in, &res); err != nil {
			b.Fatal(err)
		}
	}
}
