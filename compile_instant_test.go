package exprjit

import (
	"sync"
	"testing"
)

func TestInstantJITExecutorAllTiersAndZeroAllocs(t *testing.T) {
	ex, err := NewInstantJITExecutor(nil)
	if err != nil {
		t.Fatalf("NewInstantJITExecutor: %v", err)
	}
	defer ex.Close()

	const n = 512
	col0 := make([]int64, n)
	col1 := make([]int64, n)
	for i := range n {
		col0[i] = int64(i * 3)
		col1[i] = int64(i + 1)
	}
	in := EvalInput{RowCount: n}
	in.Cols[0] = col0
	in.Cols[1] = col1

	// Tier 0: matches pre-verified stencil (col0 > 100, SUM(col1)).
	t0Prog := &Program{
		Nodes:      []Node{ColRef(0), ConstI64(100), Binary(OpGt, 0, 1), ColRef(1)},
		NumCols:    2,
		FilterNode: 2,
		ValueNode:  3,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	var want0, got0 EvalResult
	if err := EvalInterpreted(t0Prog, &in, &want0); err != nil {
		t.Fatalf("EvalInterpreted t0: %v", err)
	}
	tier, err := ex.EvalWithTier(t0Prog, &in, &got0)
	if err != nil {
		t.Fatalf("EvalWithTier t0: %v", err)
	}
	if tier != InstantTierStencil {
		t.Fatalf("expected Tier 0, got %d", tier)
	}
	if got0.Count != want0.Count || got0.Sum != want0.Sum {
		t.Fatalf("t0 mismatch: got (%d,%d) want (%d,%d)", got0.Count, got0.Sum, want0.Count, want0.Sum)
	}
	allocs0 := testing.AllocsPerRun(100, func() {
		var r EvalResult
		if err := ex.Eval(t0Prog, &in, &r); err != nil {
			t.Fatalf("t0 warm eval: %v", err)
		}
	})
	if allocs0 != 0 {
		t.Fatalf("Tier 0 warm Eval allocs = %.2f, want 0", allocs0)
	}

	// Tier 1 / Tier 2: custom compound expression not in StencilBank.
	makeCompound := func(k int64) *Program {
		return &Program{
			Nodes: []Node{
				ColRef(0),
				ColRef(1),
				Binary(OpAdd, 0, 1),
				ConstI64(k),
				Binary(OpGt, 2, 3),
				Binary(OpMul, 0, 1),
			},
			NumCols:    2,
			FilterNode: 4,
			ValueNode:  5,
			GroupCol:   -1,
			Sink:       SinkMinMaxSumCount,
		}
	}
	c1 := makeCompound(300)
	c2 := makeCompound(750) // Same lifted template -> must hit Tier 1!

	var want1, got1, want2, got2 EvalResult
	if err := EvalInterpreted(c1, &in, &want1); err != nil {
		t.Fatalf("EvalInterpreted c1: %v", err)
	}
	if err := EvalInterpreted(c2, &in, &want2); err != nil {
		t.Fatalf("EvalInterpreted c2: %v", err)
	}

	tier, err = ex.EvalWithTier(c1, &in, &got1)
	if err != nil {
		t.Fatalf("EvalWithTier c1: %v", err)
	}
	if tier != InstantTierCompile {
		t.Fatalf("expected Tier 2 on first unseen compound prog, got %d", tier)
	}
	if got1.Count != want1.Count || got1.Sum != want1.Sum || got1.Min != want1.Min || got1.Max != want1.Max {
		t.Fatalf("c1 mismatch: got %+v want %+v", got1, want1)
	}

	tier, err = ex.EvalWithTier(c2, &in, &got2)
	if err != nil {
		t.Fatalf("EvalWithTier c2: %v", err)
	}
	if tier != InstantTierL1 {
		t.Fatalf("expected Tier 1 on lifted literal match, got %d", tier)
	}
	if got2.Count != want2.Count || got2.Sum != want2.Sum || got2.Min != want2.Min || got2.Max != want2.Max {
		t.Fatalf("c2 mismatch: got %+v want %+v", got2, want2)
	}

	allocs1 := testing.AllocsPerRun(100, func() {
		var r EvalResult
		if err := ex.Eval(c2, &in, &r); err != nil {
			t.Fatalf("t1 warm eval: %v", err)
		}
	})
	if allocs1 != 0 {
		t.Fatalf("Tier 1 warm Eval allocs = %.2f, want 0", allocs1)
	}

	stats := ex.Stats()
	if stats.Tier0Hits == 0 || stats.Tier1Hits == 0 || stats.Tier2Compiles != 1 {
		t.Fatalf("unexpected stats: %+v", stats)
	}

	// Concurrent stress across Tier 0 and Tier 1 with distinct lifted literals.
	var wg sync.WaitGroup
	for g := range 8 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range 50 {
				var r EvalResult
				if err := ex.Eval(t0Prog, &in, &r); err != nil {
					t.Errorf("concurrent t0: %v", err)
				}
				if r.Count != want0.Count || r.Sum != want0.Sum {
					t.Errorf("concurrent t0 mismatch: %+v", r)
				}
				p := makeCompound(int64(200 + id*10 + i))
				var r2 EvalResult
				if err := ex.Eval(p, &in, &r2); err != nil {
					t.Errorf("concurrent t1: %v", err)
				}
			}
		}(g)
	}
	wg.Wait()
	if ex.Stats().Tier2Compiles != 1 {
		t.Fatalf("expected exactly 1 Tier-2 compile after concurrent literal variations, got %d", ex.Stats().Tier2Compiles)
	}
}

func TestCodeCacheEvalZeroAllocs(t *testing.T) {
	cc := NewCodeCache(0)
	defer cc.Close()

	const n = 256
	col0 := make([]int64, n)
	col1 := make([]int64, n)
	for i := range n {
		col0[i] = int64(i)
		col1[i] = int64(i * 2)
	}
	in := EvalInput{RowCount: n}
	in.Cols[0] = col0
	in.Cols[1] = col1

	p := &Program{
		Nodes:      []Node{ColRef(0), ConstI64(50), Binary(OpGt, 0, 1), ColRef(1)},
		NumCols:    2,
		FilterNode: 2,
		ValueNode:  3,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	var want, got EvalResult
	if err := EvalInterpreted(p, &in, &want); err != nil {
		t.Fatalf("EvalInterpreted: %v", err)
	}
	if err := cc.Eval(p, &in, &got); err != nil {
		t.Fatalf("cold cc.Eval: %v", err)
	}
	if got.Count != want.Count || got.Sum != want.Sum {
		t.Fatalf("mismatch: got (%d,%d) want (%d,%d)", got.Count, got.Sum, want.Count, want.Sum)
	}
	allocs := testing.AllocsPerRun(200, func() {
		var r EvalResult
		if err := cc.Eval(p, &in, &r); err != nil {
			t.Fatalf("warm cc.Eval: %v", err)
		}
	})
	if allocs != 0 {
		t.Fatalf("warm CodeCache.Eval allocs = %.2f, want 0", allocs)
	}
}

func BenchmarkInstantJIT_Tier0(b *testing.B) {
	ex, err := NewInstantJITExecutor(nil)
	if err != nil {
		b.Fatal(err)
	}
	defer ex.Close()
	const n = 1024
	col0 := make([]int64, n)
	col1 := make([]int64, n)
	for i := range n {
		col0[i] = int64(i)
		col1[i] = int64(i)
	}
	in := EvalInput{RowCount: n}
	in.Cols[0] = col0
	in.Cols[1] = col1
	p := &Program{
		Nodes:      []Node{ColRef(0), ConstI64(100), Binary(OpGt, 0, 1), ColRef(1)},
		NumCols:    2,
		FilterNode: 2,
		ValueNode:  3,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	var res EvalResult
	_ = ex.Eval(p, &in, &res)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		res = EvalResult{}
		if err := ex.Eval(p, &in, &res); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkInstantJIT_Tier1(b *testing.B) {
	ex, err := NewInstantJITExecutor(nil)
	if err != nil {
		b.Fatal(err)
	}
	defer ex.Close()
	const n = 1024
	col0 := make([]int64, n)
	col1 := make([]int64, n)
	for i := range n {
		col0[i] = int64(i)
		col1[i] = int64(i)
	}
	in := EvalInput{RowCount: n}
	in.Cols[0] = col0
	in.Cols[1] = col1
	p := &Program{
		Nodes: []Node{
			ColRef(0), ColRef(1), Binary(OpAdd, 0, 1),
			ConstI64(300), Binary(OpGt, 2, 3), Binary(OpMul, 0, 1),
		},
		NumCols:    2,
		FilterNode: 4,
		ValueNode:  5,
		GroupCol:   -1,
		Sink:       SinkMinMaxSumCount,
	}
	var res EvalResult
	_ = ex.Eval(p, &in, &res)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		res = EvalResult{}
		if err := ex.Eval(p, &in, &res); err != nil {
			b.Fatal(err)
		}
	}
}
