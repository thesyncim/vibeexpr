package exprjit

import (
	"bytes"
	"errors"
	"testing"
)

func TestEngineFacadeAndBuilder(t *testing.T) {
	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	defer func() {
		if err := eng.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
	}()

	var b Builder
	b.Reset(2)
	b.SetColRange(0, IntRange(0, 1000)).SetColRange(1, IntRange(0, 1000)).SetFloatMode(FloatStrict)
	c0 := b.Col(0)
	c1 := b.Col(1)
	k500 := b.ConstI64(500)
	flt := b.Binary(OpLt, c0, k500)
	val := b.Binary(OpMul, c0, c1)
	prog, err := b.Program(SinkSumI64, flt, val)
	if err != nil {
		t.Fatalf("Builder.Program: %v", err)
	}

	const rows = 256
	cols, f64, _, _, _ := makeBenchCols(rows)
	in := EvalInput{RowCount: rows}
	in.Cols[0], in.Cols[1] = cols[0][:rows], cols[1][:rows]

	var want, got EvalResult
	if err := EvalInterpreted(&prog, &in, &want); err != nil {
		t.Fatal(err)
	}
	if err := eng.Eval(&prog, &in, &got); err != nil {
		t.Fatalf("Engine.Eval: %v", err)
	}
	if got != want {
		t.Fatalf("Engine.Eval mismatch got=%+v want=%+v", got, want)
	}

	// Warm Engine.Eval must allocate 0 B/op.
	if allocs := testing.AllocsPerRun(50, func() {
		got = EvalResult{}
		if err := eng.Eval(&prog, &in, &got); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("warm Engine.Eval allocated %v allocs/op, want 0", allocs)
	}

	// CompileWire caches identical schema.
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColFloat64, ColIdx: 1},
	}
	w1, err := eng.CompileWire(specs)
	if err != nil {
		t.Fatal(err)
	}
	w2, err := eng.CompileWire(specs)
	if err != nil {
		t.Fatal(err)
	}
	if w1 != w2 {
		t.Fatalf("expected CompileWire to return cached encoder instance")
	}
	if allocs := testing.AllocsPerRun(50, func() {
		enc, err := eng.CompileWire(specs)
		if err != nil || enc != w1 {
			t.Fatalf("warm CompileWire: enc=%v err=%v", enc, err)
		}
	}); allocs != 0 {
		t.Fatalf("warm Engine.CompileWire allocated %v allocs/op, want 0", allocs)
	}
	if eng.Cache() == nil {
		t.Fatal("expected non-nil Engine.Cache()")
	}
	var tierRes EvalResult
	if _, err := eng.EvalWithTier(&prog, &in, &tierRes); err != nil || tierRes != want {
		t.Fatalf("Engine.EvalWithTier mismatch: %+v err=%v", tierRes, err)
	}
	_ = eng.MatchesStencil(&prog)
	wi := WireBinaryInput{RowCount: rows, Out: make([]byte, rows*64)}
	wi.Cols[0], wi.F64Cols[1] = cols[0][:rows], f64[1][:rows]
	wiWant := wi
	wiWant.Out = make([]byte, rows*64)
	nWant, err := EvalWireBinaryFallback(specs, &wiWant)
	if err != nil {
		t.Fatal(err)
	}
	nGot, err := w1.Emit(&wi)
	if err != nil || nGot != nWant || !bytes.Equal(wi.Out[:nGot], wiWant.Out[:nWant]) {
		t.Fatalf("CompileWire parity mismatch nGot=%d nWant=%d err=%v", nGot, nWant, err)
	}

	st := eng.Stats()
	if st.WireCached != 1 || st.WireMisses != 1 || st.WireHits < 50 || st.Expr.TotalEvals == 0 {
		t.Fatalf("unexpected EngineStats: %+v", st)
	}

	// Closing Engine is idempotent and fails subsequent calls cleanly.
	if err := eng.Close(); err != nil {
		t.Fatal(err)
	}
	if err := eng.Close(); err != nil {
		t.Fatal(err)
	}
	if err := eng.Eval(&prog, &in, &got); !errors.Is(err, ErrCacheClosed) {
		t.Fatalf("expected ErrCacheClosed after Close, got %v", err)
	}
	if _, err := eng.CompileWire(specs); !errors.Is(err, ErrCacheClosed) {
		t.Fatalf("expected ErrCacheClosed from CompileWire after Close, got %v", err)
	}
}
