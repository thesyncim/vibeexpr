package exprjit

import (
	"errors"
	"math"
	"sync"
	"testing"
)

func oracleDirectEdgePrograms() []struct {
	name string
	prog *Program
} {
	return []struct {
		name string
		prog *Program
	}{
		{
			name: "Overflow_MinMax_DivModNeg1",
			prog: &Program{
				NumCols: 1,
				Nodes: []Node{
					ColRef(0),
					Unary(OpNeg, 0),
					Unary(OpAbs, 0),
					{Op: OpDivConst, A: 0, B: -1, C: -1, Imm: -1},
					{Op: OpModConst, A: 0, B: -1, C: -1, Imm: -1},
					Binary(OpAdd, 1, 2),
					Binary(OpAdd, 5, 3),
					Binary(OpAdd, 6, 4),
				},
				FilterNode: -1,
				ValueNode:  7,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "3VL_And_Or_Not_Between_Select_Coalesce_IsNull",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(0),                                // 0
					ColRef(1),                                // 1
					ConstI64(-10),                            // 2
					ConstI64(10),                             // 3
					Ternary(OpBetween, 0, 2, 3),              // 4
					Unary(OpIsNull, 0),                       // 5
					Unary(OpIsNotNull, 1),                    // 6
					Binary(OpAnd, 4, 6),                      // 7
					Binary(OpOr, 7, 5),                       // 8
					Unary(OpNot, 5),                          // 9
					Binary(OpAnd, 8, 9),                      // 10
					Binary(OpCoalesce, 0, 1),                 // 11
					Ternary(OpSelect, 4, 11, 2),              // 12
					InBitset64(0, -1, 0x0000_0000_0000_000D), // 13
					Binary(OpOr, 10, 13),                     // 14
				},
				FilterNode: 14,
				ValueNode:  12,
				Sink:       SinkMinMaxSumCount,
			},
		},
		{
			name: "ConstAdjacent_Count",
			prog: &Program{
				NumCols: 1,
				Nodes: []Node{
					ColRef(0),
					ConstI64(42),
					Binary(OpEq, 0, 1),
				},
				FilterNode: 2,
				ValueNode:  -1,
				Sink:       SinkCount,
			},
		},
		{
			name: "Bitwise_Shifts_MinMax2",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(0),
					ColRef(1),
					ConstI64(3),
					Binary(OpShl, 0, 2),
					Binary(OpShr, 1, 2),
					Binary(OpBitXor, 3, 4),
					Binary(OpBitAnd, 5, 0),
					Binary(OpBitOr, 6, 1),
					Binary(OpMin2, 7, 0),
					Binary(OpMax2, 8, 1),
				},
				FilterNode: -1,
				ValueNode:  9,
				Sink:       SinkProjectI64,
			},
		},
	}
}

func TestCompilePoolVerifyAndOptimizeParity(t *testing.T) {
	cases := oracleDirectEdgePrograms()
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			wantVP, err := VerifyIR(tc.prog)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			gotVP, err := VerifyIRPooled(tc.prog)
			if err != nil {
				t.Fatalf("VerifyIRPooled: %v", err)
			}
			if gotVP.FP != wantVP.FP || gotVP.UsedCol != wantVP.UsedCol ||
				gotVP.ParamMask != wantVP.ParamMask || gotVP.UsesF64 != wantVP.UsesF64 ||
				!gotVP.Program.Equal(&wantVP.Program) {
				t.Fatalf("VerifyIRPooled metadata mismatch: got=%+v want=%+v", gotVP, wantVP)
			}
			coldVP, err := verifyCold(tc.prog)
			if err != nil {
				t.Fatalf("verifyCold: %v", err)
			}
			if coldVP.Types != nil {
				t.Fatalf("verifyCold unexpectedly allocated Types")
			}
			if coldVP.FP != wantVP.FP || !coldVP.Program.Equal(&wantVP.Program) {
				t.Fatalf("verifyCold mismatch")
			}

			wantOpt, err := Optimize(tc.prog)
			if err != nil {
				t.Fatalf("Optimize: %v", err)
			}
			s := AcquireCompileScratch()
			gotOpt, err := s.OptimizePooled(tc.prog)
			if err != nil {
				ReleaseCompileScratch(s)
				t.Fatalf("OptimizePooled: %v", err)
			}
			if !gotOpt.Equal(wantOpt) {
				ReleaseCompileScratch(s)
				t.Fatalf("OptimizePooled mismatch: got=%+v want=%+v", gotOpt, *wantOpt)
			}
			ReleaseCompileScratch(s)
		})
	}

	// Invalid program must fail closed identically.
	bad := &Program{NumCols: 1, Nodes: []Node{ColRef(99)}, FilterNode: -1, ValueNode: 0, Sink: SinkSumI64}
	if _, err := VerifyIRPooled(bad); !errors.Is(err, ErrInvalidIR) {
		t.Fatalf("VerifyIRPooled invalid err = %v, want ErrInvalidIR", err)
	}
	if _, err := verifyCold(bad); !errors.Is(err, ErrInvalidIR) {
		t.Fatalf("verifyCold invalid err = %v, want ErrInvalidIR", err)
	}
	s := AcquireCompileScratch()
	if _, err := s.OptimizePooled(bad); !errors.Is(err, ErrInvalidIR) {
		ReleaseCompileScratch(s)
		t.Fatalf("OptimizePooled invalid err = %v, want ErrInvalidIR", err)
	}
	ReleaseCompileScratch(s)
}

func TestCompilePoolScratchLifecycleAndOversizedDrop(t *testing.T) {
	ReleaseCompileScratch(nil) // must not panic
	s := AcquireCompileScratch()
	s.Words = make([]uint32, compileScratchMaxWords+1)
	s.Raw = make([]byte, compileScratchMaxRaw+1)
	s.ensureDedup(compileScratchMaxDedup + 1)
	s.dedupUnique = make([]*Program, compileScratchMaxDedup+1)
	s.Reset()
	ReleaseCompileScratch(s)

	s2 := AcquireCompileScratch()
	defer ReleaseCompileScratch(s2)
	if cap(s2.Words) > compileScratchMaxWords || cap(s2.Raw) > compileScratchMaxRaw {
		t.Fatalf("oversized scratch buffers were retained: wordsCap=%d rawCap=%d", cap(s2.Words), cap(s2.Raw))
	}
}

func TestCompilePoolConcurrentRace(t *testing.T) {
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	// Build 16 distinct programs to exercise both inline inflight list and map overflow.
	progs := make([]*Program, 16)
	for i := range progs {
		progs[i] = &Program{
			NumCols: 2,
			Nodes: []Node{
				ColRef(0),
				ColRef(1),
				ConstI64(int64(i + 1)),
				Binary(OpGt, 0, 2),
				Binary(OpAdd, 0, 1),
			},
			FilterNode: 3,
			ValueNode:  4,
			Sink:       SinkSumI64,
		}
	}

	const workers = 16
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	for g := range workers {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range 20 {
				p := progs[(id+i)%len(progs)]
				if id%2 == 0 {
					// Contend on index 0 to exercise singleflight waiters.
					p = progs[0]
				}
				vp, err := VerifyIRPooled(p)
				if err != nil {
					errs <- err
					return
				}
				s := AcquireCompileScratch()
				if _, err := s.OptimizePooled(p); err != nil {
					ReleaseCompileScratch(s)
					errs <- err
					return
				}
				ReleaseCompileScratch(s)
				cp, err := cache.Compile(p)
				if err != nil {
					errs <- err
					return
				}
				if err := cp.VerifyAgainstOracleFast(vp); err != nil {
					cp.Release()
					errs <- err
					return
				}
				cp.Release()
			}
		}(g)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent compile pool error: %v", err)
	}
}

func TestOracleFastDirectEdgeParityAndZeroAllocs(t *testing.T) {
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	// Verify constant-adjacent values land inside the first 16 edge slots.
	var a oracleFastArena
	adjProg := &Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), ConstI64(42), Binary(OpEq, 0, 1)},
		FilterNode: 2, ValueNode: -1, Sink: SinkCount,
	}
	nEdges := a.buildEdgePool(adjProg)
	if nEdges < 10 {
		t.Fatalf("expected >= 10 edges, got %d", nEdges)
	}
	for _, want := range []int64{math.MinInt64, math.MinInt64 + 1, math.MaxInt64 - 1, math.MaxInt64, 41, 42, 43} {
		found := false
		for i := range min(16, nEdges) {
			if a.edges[i] == want {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("edge %d missing from first 16 slots: %v", want, a.edges[:min(16, nEdges)])
		}
	}

	// Verify direct fast oracle agrees bit-for-bit with EvalInterpreted on all edge programs.
	for _, tc := range oracleDirectEdgePrograms() {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(tc.prog)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			if !canEvalOracleFastDirect(vp) {
				t.Fatalf("expected %s to use direct fast oracle", tc.name)
			}
			cp, err := cache.Compile(tc.prog)
			if err != nil {
				t.Fatalf("Compile: %v", err)
			}
			defer cp.Release()

			if err := cp.VerifyAgainstOracle(vp); err != nil {
				t.Fatalf("VerifyAgainstOracle: %v", err)
			}
			if err := cp.VerifyAgainstOracleFast(vp); err != nil {
				t.Fatalf("VerifyAgainstOracleFast: %v", err)
			}

			// Cross-check direct fast oracle output against EvalInterpreted on both no-null and null modes.
			arena := oracleFastPool.Get()
			defer oracleFastPool.Put(arena)
			arena.resetInputs(&vp.Program)
			arena.populateData(vp)
			for mode := 0; mode <= 3; mode++ {
				if mode > 0 {
					arena.populateNulls(vp.Program.NumCols, mode)
				}
				for _, n := range []int{0, 1, 3, 4, 5, 16, 65} {
					arena.prepareInput(vp, &arena.got, mode, n, &arena.inGot)
					arena.prepareInput(vp, &arena.want, mode, n, &arena.inWant)
					arena.resGot = EvalResult{}
					arena.resWant = EvalResult{}
					if mode == 0 {
						evalOracleFastNoNull(&vp.Program, &arena.inGot, &arena.resGot)
					} else {
						evalOracleFastNull(&vp.Program, &arena.inGot, &arena.resGot)
					}
					if err := EvalInterpreted(&vp.Program, &arena.inWant, &arena.resWant); err != nil {
						t.Fatalf("mode=%d n=%d EvalInterpreted: %v", mode, n, err)
					}
					if err := compareOracleFastResults(&vp.Program, mode, n, 0, &arena.inGot, &arena.inWant, &arena.resGot, &arena.resWant); err != nil {
						t.Fatalf("direct oracle vs EvalInterpreted mismatch: %v", err)
					}
				}
			}

			if !raceEnabled {
				allocs := testing.AllocsPerRun(50, func() {
					if err := cp.VerifyAgainstOracleFast(vp); err != nil {
						t.Fatalf("VerifyAgainstOracleFast: %v", err)
					}
				})
				if allocs != 0 {
					t.Fatalf("VerifyAgainstOracleFast allocated %.2f allocs/run, want 0", allocs)
				}
			}
		})
	}
}

func BenchmarkCompilePool(b *testing.B) {
	prog := &Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(0), ColRef(1), ConstI64(10), Binary(OpGt, 0, 2), Binary(OpAdd, 0, 1),
		},
		FilterNode: 3, ValueNode: 4, Sink: SinkSumI64,
	}
	vp, err := VerifyIR(prog)
	if err != nil {
		b.Fatal(err)
	}
	b.Run("VerifyIR", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := VerifyIR(prog); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("VerifyIRPooled", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := VerifyIRPooled(prog); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Optimize", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if _, err := Optimize(prog); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("OptimizePooled", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			s := AcquireCompileScratch()
			if _, err := s.OptimizePooled(prog); err != nil {
				ReleaseCompileScratch(s)
				b.Fatal(err)
			}
			ReleaseCompileScratch(s)
		}
	})
	b.Run("OracleFast", func(b *testing.B) {
		c := NewCodeCache(DefaultCodeCacheBytes)
		defer func() { _ = c.Close() }()
		cp, err := c.Compile(prog)
		if err != nil {
			b.Fatal(err)
		}
		defer cp.Release()
		if err := cp.VerifyAgainstOracleFast(vp); err != nil {
			b.Fatal(err)
		}
		b.ReportAllocs()
		b.ResetTimer()
		for b.Loop() {
			if err := cp.VerifyAgainstOracleFast(vp); err != nil {
				b.Fatal(err)
			}
		}
	})
}
