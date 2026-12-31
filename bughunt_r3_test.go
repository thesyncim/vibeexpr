package exprjit

import (
	"errors"
	"math"
	"sync"
	"testing"
)

func TestBugHuntR3WireBinaryCloseAndZeroRowParity(t *testing.T) {
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColBool, ColIdx: 1},
	}

	// Zero-row parity: empty SelIndices -> (0, nil); non-empty SelIndices -> (0, ErrBounds).
	enc, err := CompileWireBinary(specs)
	if err != nil {
		t.Fatalf("CompileWireBinary: %v", err)
	}
	var wi WireBinaryInput
	wi.RowCount = 0
	if n, err := enc.Emit(&wi); err != nil || n != 0 {
		t.Fatalf("zero-row empty sel: got (%d, %v), want (0, nil)", n, err)
	}
	wi.SelIndices = []uint32{0}
	if n, err := enc.Emit(&wi); !errors.Is(err, ErrBounds) || n != 0 {
		t.Fatalf("zero-row non-empty sel: got (%d, %v), want (0, ErrBounds)", n, err)
	}
	if n, err := EvalWireBinaryFallback(specs, &wi); !errors.Is(err, ErrBounds) || n != 0 {
		t.Fatalf("fallback zero-row non-empty sel: got (%d, %v), want (0, ErrBounds)", n, err)
	}

	// Post-Close contract: Emit must return (0, ErrCacheClosed) instead of falling back.
	if err := enc.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if n, err := enc.Emit(&WireBinaryInput{RowCount: 0}); !errors.Is(err, ErrCacheClosed) || n != 0 {
		t.Fatalf("post-Close Emit: got (%d, %v), want (0, ErrCacheClosed)", n, err)
	}
	if enc.IsNative() {
		t.Fatalf("post-Close IsNative must be false")
	}

	// Concurrent Emit + Close under -race (no UAF, no data race, no silent fallback).
	for range 16 {
		c, err := CompileWireBinary(specs)
		if err != nil {
			t.Fatalf("CompileWireBinary: %v", err)
		}
		var wg sync.WaitGroup
		const workers = 4
		wg.Add(workers + 1)
		for range workers {
			go func() {
				defer wg.Done()
				in := WireBinaryInput{
					RowCount: 4,
					Out:      make([]byte, 4*24),
				}
				in.Cols[0] = []int64{1, 2, 3, 4}
				in.Cols[1] = []int64{1, 0, 1, 0}
				for range 64 {
					n, err := c.Emit(&in)
					if err != nil {
						if !errors.Is(err, ErrCacheClosed) {
							t.Errorf("unexpected Emit err: %v", err)
						}
						return
					}
					if n != 4*24 {
						t.Errorf("unexpected Emit len: got %d want %d", n, 4*24)
						return
					}
				}
			}()
		}
		go func() {
			defer wg.Done()
			_ = c.Close()
		}()
		wg.Wait()
	}

	// Concurrent Engine.Close with cached wire encoder Emit under -race.
	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	eEnc, err := eng.CompileWire(specs)
	if err != nil {
		t.Fatalf("eng.CompileWire: %v", err)
	}
	var wg sync.WaitGroup
	wg.Add(3)
	for range 2 {
		go func() {
			defer wg.Done()
			in := WireBinaryInput{
				RowCount: 4,
				Out:      make([]byte, 4*24),
			}
			in.Cols[0] = []int64{10, 20, 30, 40}
			in.Cols[1] = []int64{0, 1, 0, 1}
			for range 64 {
				if _, err := eEnc.Emit(&in); err != nil {
					if !errors.Is(err, ErrCacheClosed) {
						t.Errorf("unexpected Engine wire Emit err: %v", err)
					}
					return
				}
			}
		}()
	}
	go func() {
		defer wg.Done()
		_ = eng.Close()
	}()
	wg.Wait()
}

func TestBugHuntR3CompressedNarrowZigZagAndBitPackedSameCol(t *testing.T) {
	// Node 0 decodes col 0 as ZigZag; node 1 reads the SAME col 0 as raw BitPacked.
	// colLoV[0] must not be aliased to vNode[0] or half-0 gets corrupted.
	p := &Program{
		NumCols: 1,
		Nodes: []Node{
			ColRefZigZagW(0, 8),   // 0: zigzag(col0)
			ColRefBitPacked(0, 8), // 1: raw(col0)
			ConstI64(5),           // 2: 5
			Binary(OpGt, 1, 2),    // 3: raw(col0) > 5
			Binary(OpAdd, 0, 1),   // 4: zigzag(col0) + raw(col0)
		},
		FilterNode: 3,
		ValueNode:  4,
		GroupCol:   -1,
		Sink:       SinkMinMaxSumCount,
	}

	cc := NewCodeCache(0)
	defer cc.Close()
	cp, err := cc.Compile(p)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	defer cp.Release()

	for _, n := range []int{0, 1, 7, 8, 9, 15, 16, 17, 63, 64, 65} {
		raw := make([]byte, max(n, 1))
		for i := range n {
			// Mix odd and even bytes so ZigZag decode differs from raw value.
			raw[i] = byte((i*13 + 3) % 251)
		}
		var in EvalInput
		in.RowCount = n
		in.CompressedCols[0] = raw[:n]
		in.ColNoNullMask = 1

		var want, got EvalResult
		if err := EvalInterpreted(p, &in, &want); err != nil {
			t.Fatalf("n=%d EvalInterpreted: %v", n, err)
		}
		if err := cp.Eval(&in, &got); err != nil {
			t.Fatalf("n=%d cp.Eval: %v", n, err)
		}
		if got.Count != want.Count || got.Sum != want.Sum || got.Min != want.Min || got.Max != want.Max || got.HasMin != want.HasMin {
			t.Fatalf("n=%d mismatch: got=%+v want=%+v", n, got, want)
		}
	}
}

func TestBugHuntR3FilterIndicesMaxUint64Overflow(t *testing.T) {
	// Program whose predicate is false for all rows so fallback won't write OutIndices[MaxUint64].
	p := &Program{
		NumCols: 1,
		Nodes: []Node{
			ColRef(0),
			ConstI64(999),
			Binary(OpGt, 0, 1),
		},
		FilterNode: 2,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkFilterIndices,
	}
	cc := NewCodeCache(0)
	defer cc.Close()
	cp, err := cc.Compile(p)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	defer cp.Release()

	in := EvalInput{
		RowCount:   4,
		OutIndices: make([]uint32, 4),
	}
	in.Cols[0] = []int64{1, 2, 3, 4}
	res := EvalResult{Count: math.MaxUint64}
	if err := cp.Eval(&in, &res); err != nil {
		t.Fatalf("CompiledProgram.Eval with res.Count=MaxUint64 (no matches): %v", err)
	}
	if res.Count != math.MaxUint64 {
		t.Fatalf("expected res.Count unchanged, got %d", res.Count)
	}

	// Int128: overflow-free check must return ErrBounds instead of wrapping and panicking.
	c128, err := CompileInt128(Int128Query{Op: Int128OpEq, Sink: SinkFilterIndices})
	if err != nil {
		t.Fatalf("CompileInt128: %v", err)
	}
	defer c128.Release()
	in128 := Int128Input{
		RowCount:   4,
		Col:        make([]Int128, 4),
		OutIndices: make([]uint32, 4),
	}
	res128 := Int128Result{Count: math.MaxUint64}
	if err := c128.Eval(&in128, &res128); !errors.Is(err, ErrBounds) {
		t.Fatalf("CompiledInt128.Eval MaxUint64: got %v, want ErrBounds", err)
	}

	// StrView16: overflow-free check must return ErrBounds instead of panicking.
	csv, err := CompileStrView16(StrView16Query{Op: StrOpEq, Sink: SinkFilterIndices})
	if err != nil {
		t.Fatalf("CompileStrView16: %v", err)
	}
	defer csv.Release()
	inSV := StrView16Input{
		RowCount:   4,
		Col:        make([]StringView16, 4),
		Target:     []byte("a"),
		OutIndices: make([]uint32, 4),
	}
	resSV := EvalResult{Count: math.MaxUint64}
	if err := csv.Eval(&inSV, &resSV); !errors.Is(err, ErrBounds) {
		t.Fatalf("CompiledStrView16.Eval MaxUint64: got %v, want ErrBounds", err)
	}
}
