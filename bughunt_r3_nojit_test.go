//go:build nojit

package exprjit

import (
	"errors"
	"testing"
)

func TestBugHuntR3NoJITLifecycleGuards(t *testing.T) {
	p := &Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), ConstI64(0), Binary(OpGt, 0, 1)},
		FilterNode: 2,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatalf("VerifyIR: %v", err)
	}
	cc := NewCodeCache(0)
	cp, err := cc.Compile(p)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	if err := cc.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	var in EvalInput
	in.RowCount = 1
	in.Cols[0] = []int64{1}
	var res EvalResult

	if _, err := cc.Compile(p); !errors.Is(err, ErrCacheClosed) {
		t.Fatalf("post-Close Compile: got %v, want ErrCacheClosed", err)
	}
	if _, err := cc.CompileBatch(p); !errors.Is(err, ErrCacheClosed) {
		t.Fatalf("post-Close CompileBatch: got %v, want ErrCacheClosed", err)
	}
	if err := cc.Eval(p, &in, &res); !errors.Is(err, ErrCacheClosed) {
		t.Fatalf("post-Close Eval: got %v, want ErrCacheClosed", err)
	}
	if err := cc.EvalVerified(vp, &in, &res); !errors.Is(err, ErrCacheClosed) {
		t.Fatalf("post-Close EvalVerified: got %v, want ErrCacheClosed", err)
	}
	if _, err := cc.compileVerified(vp); !errors.Is(err, ErrCacheClosed) {
		t.Fatalf("post-Close compileVerified: got %v, want ErrCacheClosed", err)
	}

	cp.Release()
	if err := cp.Eval(&in, &res); !errors.Is(err, ErrCacheClosed) {
		t.Fatalf("post-Release CompiledProgram.Eval: got %v, want ErrCacheClosed", err)
	}

	pk, err := CompilePacked(PackedQuery{Width: 8, Op: OpGt, Sink: SinkCount, C0: 0})
	if err != nil {
		t.Fatalf("CompilePacked: %v", err)
	}
	pk.Release()
	if err := pk.Eval(PackedCol{Width: 8, Data: []byte{1}}, 1, 0, nil, &res); !errors.Is(err, ErrCacheClosed) {
		t.Fatalf("post-Release CompiledPacked.Eval: got %v, want ErrCacheClosed", err)
	}

	c128, err := CompileInt128(Int128Query{Op: Int128OpEq, Sink: SinkCount})
	if err != nil {
		t.Fatalf("CompileInt128: %v", err)
	}
	c128.Release()
	var res128 Int128Result
	if err := c128.Eval(&Int128Input{RowCount: 1, Col: make([]Int128, 1)}, &res128); !errors.Is(err, ErrCacheClosed) {
		t.Fatalf("post-Release CompiledInt128.Eval: got %v, want ErrCacheClosed", err)
	}

	csv, err := CompileStrView16(StrView16Query{Op: StrOpEq, Sink: SinkCount})
	if err != nil {
		t.Fatalf("CompileStrView16: %v", err)
	}
	csv.Release()
	if err := csv.Eval(&StrView16Input{RowCount: 1, Col: make([]StringView16, 1)}, &res); !errors.Is(err, ErrCacheClosed) {
		t.Fatalf("post-Release CompiledStrView16.Eval: got %v, want ErrCacheClosed", err)
	}
}
