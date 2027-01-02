package exprjit

import (
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
)

func TestCompileStatsBackendLabels(t *testing.T) {
	cases := []struct {
		name string
		info CompileInfo
		want string
	}{
		{"interpreted", CompileInfo{Native: false, PrimaryKernel: KernelInterpreted}, "scalar"},
		{"arm64-neon-primary", CompileInfo{Native: true, PrimaryKernel: KernelARM64NEONNullable, CodeBytes: 120}, "arm64-neon"},
		{"arm64-neon-fast", CompileInfo{Native: true, PrimaryKernel: KernelARM64Scalar, FastKernel: KernelARM64NEON, HasFastKernel: true, CodeBytes: 100, NoNullCodeBytes: 200}, "arm64-neon"},
		{"arm64-f64-neon", CompileInfo{Native: true, PrimaryKernel: KernelARM64F64Scalar, FastKernel: KernelARM64F64NEON, HasFastKernel: true, CodeBytes: 100, NoNullCodeBytes: 180}, "arm64-neon"},
		{"amd64-avx2", CompileInfo{Native: true, PrimaryKernel: KernelAMD64Scalar, FastKernel: KernelAMD64AVX2, HasFastKernel: true, CodeBytes: 100, NoNullCodeBytes: 220}, "amd64-avx2"},
		{"amd64-avx512", CompileInfo{Native: true, PrimaryKernel: KernelAMD64AVX2Nullable, FastKernel: KernelAMD64AVX512, HasFastKernel: true, CodeBytes: 100, NoNullCodeBytes: 256}, "amd64-avx512"},
		{"arm64-scalar", CompileInfo{Native: true, PrimaryKernel: KernelARM64Scalar, CodeBytes: 96}, "scalar"},
		{"amd64-scalar", CompileInfo{Native: true, PrimaryKernel: KernelAMD64Scalar, CodeBytes: 96}, "scalar"},
		{"arm64-hash", CompileInfo{Native: true, PrimaryKernel: KernelARM64Hash, CodeBytes: 300}, "arm64-hash"},
		{"amd64-multi-agg", CompileInfo{Native: true, PrimaryKernel: KernelAMD64MultiAgg, CodeBytes: 320}, "amd64-multi-agg"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			st := compileStatsFromInfo(tc.info, 1234, 5678, false)
			if st.Backend != tc.want {
				t.Fatalf("Backend = %q, want %q", st.Backend, tc.want)
			}
			if st.CacheHit {
				t.Fatal("expected CacheHit=false")
			}
			if st.GenNS != 1234 || st.EmitNS != 5678 {
				t.Fatalf("timing = (%d, %d), want (1234, 5678)", st.GenNS, st.EmitNS)
			}
			hit := compileStatsFromInfo(tc.info, 1234, 5678, true)
			if !hit.CacheHit || hit.GenNS != 0 || hit.EmitNS != 0 {
				t.Fatalf("hit stats = %+v, want CacheHit=true GenNS=0 EmitNS=0", hit)
			}
			if hit.Backend != tc.want || hit.Funcs != st.Funcs || hit.CodeBytes != st.CodeBytes {
				t.Fatalf("hit metadata mismatch: hit=%+v cold=%+v", hit, st)
			}
		})
	}
}

func TestCompileStatsColdVsWarmHit(t *testing.T) {
	p := Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(0),
			ParamI64(0),
			Binary(OpGt, 0, 1),
			ColRef(1),
		},
		FilterNode: 2,
		ValueNode:  3,
		Sink:       SinkSumI64,
	}

	// Nil receiver safety.
	var nilCP *CompiledProgram
	if st := nilCP.CompileStats(); st.Backend != "scalar" || st.CacheHit || st.Funcs != 0 {
		t.Fatalf("nil CompiledProgram.CompileStats = %+v", st)
	}
	var nilPipe *CompiledPipeline
	if st := nilPipe.CompileStats(); st.Backend != "scalar" || st.CacheHit || st.Funcs != 0 {
		t.Fatalf("nil CompiledPipeline.CompileStats = %+v", st)
	}

	// CodeCache cold miss vs warm hit.
	cache := NewCodeCache(0)
	defer cache.Close()

	cp1, st1, err := cache.CompileWithStats(&p)
	if err != nil {
		t.Fatalf("cold CompileWithStats failed: %v", err)
	}
	defer cp1.Release()

	if st1.CacheHit {
		t.Fatalf("cold compile reported CacheHit=true: %+v", st1)
	}
	if st1.GenNS <= 0 {
		t.Fatalf("expected GenNS > 0 on cold compile, got %+v", st1)
	}
	if cp1.CompileStats() != st1 {
		t.Fatalf("cp1.CompileStats() = %+v, want %+v", cp1.CompileStats(), st1)
	}
	if cp1.IsNative() {
		if st1.EmitNS <= 0 || st1.Funcs < 1 || st1.CodeBytes <= 0 {
			t.Fatalf("native cold compile missing stats: %+v", st1)
		}
		if runtime.GOARCH == "arm64" && st1.Backend != "arm64-neon" && st1.Backend != "scalar" {
			t.Fatalf("unexpected arm64 backend %q", st1.Backend)
		}
		if runtime.GOARCH == "amd64" && st1.Backend != "amd64-avx2" && st1.Backend != "amd64-avx512" && st1.Backend != "scalar" {
			t.Fatalf("unexpected amd64 backend %q", st1.Backend)
		}

		cp2, st2, err := cache.CompileWithStats(&p)
		if err != nil {
			t.Fatalf("warm CompileWithStats failed: %v", err)
		}
		defer cp2.Release()
		if !st2.CacheHit || st2.GenNS != 0 || st2.EmitNS != 0 {
			t.Fatalf("warm hit stats = %+v, want CacheHit=true GenNS=0 EmitNS=0", st2)
		}
		if st2.Backend != st1.Backend || st2.Funcs != st1.Funcs || st2.CodeBytes != st1.CodeBytes {
			t.Fatalf("warm hit metadata mismatch: warm=%+v cold=%+v", st2, st1)
		}
	} else {
		if st1.Backend != "scalar" || st1.Funcs != 0 || st1.CodeBytes != 0 {
			t.Fatalf("fallback cold compile stats = %+v", st1)
		}
	}

	// Engine facade cold miss vs warm hit.
	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		t.Fatalf("NewEngine failed: %v", err)
	}
	defer eng.Close()
	ep1, est1, err := eng.CompileWithStats(&p)
	if err != nil {
		t.Fatalf("Engine cold CompileWithStats failed: %v", err)
	}
	defer ep1.Release()
	if est1.CacheHit || est1.GenNS <= 0 {
		t.Fatalf("Engine cold stats = %+v", est1)
	}
	if ep1.IsNative() {
		ep2, est2, err := eng.CompileWithStats(&p)
		if err != nil {
			t.Fatalf("Engine warm CompileWithStats failed: %v", err)
		}
		defer ep2.Release()
		if !est2.CacheHit || est2.GenNS != 0 || est2.EmitNS != 0 {
			t.Fatalf("Engine warm hit stats = %+v", est2)
		}
	}

	// FastCompiler cold miss vs warm hit (with literal lifting).
	fc := NewFastCompiler(nil)
	defer fc.Close()
	litA := makeAutoParamCountProg(OpGt, 10)
	litB := makeAutoParamCountProg(OpGt, 99)
	_, fst1, err := fc.CompileWithStats(&litA)
	if err != nil {
		t.Fatalf("FastCompiler cold CompileWithStats failed: %v", err)
	}
	if fst1.CacheHit || fst1.GenNS <= 0 {
		t.Fatalf("FastCompiler cold stats = %+v", fst1)
	}
	if NativeJITSupported() {
		_, fst2, err := fc.CompileWithStats(&litB)
		if err != nil {
			t.Fatalf("FastCompiler warm CompileWithStats failed: %v", err)
		}
		if !fst2.CacheHit || fst2.GenNS != 0 || fst2.EmitNS != 0 {
			t.Fatalf("FastCompiler warm hit stats = %+v", fst2)
		}
		if fst2.Backend != fst1.Backend || fst2.Funcs != fst1.Funcs || fst2.CodeBytes != fst1.CodeBytes {
			t.Fatalf("FastCompiler warm metadata mismatch: warm=%+v cold=%+v", fst2, fst1)
		}
	}

	// Closed guards.
	_ = cache.Close()
	if _, _, err := cache.CompileWithStats(&p); err != ErrCacheClosed {
		t.Fatalf("expected ErrCacheClosed on closed cache, got %v", err)
	}
	_ = eng.Close()
	if _, _, err := eng.CompileWithStats(&p); err != ErrCacheClosed {
		t.Fatalf("expected ErrCacheClosed on closed engine, got %v", err)
	}
	_ = fc.Close()
	if _, _, err := fc.CompileWithStats(&litA); err != ErrCacheClosed {
		t.Fatalf("expected ErrCacheClosed on closed FastCompiler, got %v", err)
	}
}

func TestCompileStatsSingleflightRace(t *testing.T) {
	p := Program{
		NumCols: 1,
		Nodes: []Node{
			ColRef(0),
			ConstI64(7),
			Binary(OpGe, 0, 1),
		},
		FilterNode: 2,
		ValueNode:  -1,
		Sink:       SinkCount,
	}

	cache := NewCodeCache(0)
	defer cache.Close()

	const workers = 16
	start := make(chan struct{})
	var coldCount atomic.Int64
	var hitCount atomic.Int64
	var wg sync.WaitGroup
	errCh := make(chan error, workers)

	for range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			cp, st, err := cache.CompileWithStats(&p)
			if err != nil {
				errCh <- err
				return
			}
			defer cp.Release()
			if st.CacheHit {
				if st.GenNS != 0 || st.EmitNS != 0 {
					errCh <- ErrVerifyRejected
					return
				}
				hitCount.Add(1)
			} else {
				coldCount.Add(1)
			}
		}()
	}
	close(start)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent CompileWithStats failed: %v", err)
	}
	if coldCount.Load()+hitCount.Load() != workers {
		t.Fatalf("cold=%d hit=%d total!=%d", coldCount.Load(), hitCount.Load(), workers)
	}
	if NativeJITSupported() && coldCount.Load() != 1 {
		t.Fatalf("expected exactly 1 cold compile under singleflight, got %d (hits=%d)", coldCount.Load(), hitCount.Load())
	}
}

func TestCompileStatsZeroAllocsWarmExec(t *testing.T) {
	if raceEnabled {
		t.Skip("alloc assertions require -race=false")
	}
	col := make([]int64, 128)
	for i := range col {
		col[i] = int64(i)
	}
	in := EvalInput{RowCount: len(col)}
	in.Cols[0] = col
	in.ParamsI64[0] = 32

	p := Program{
		NumCols: 1,
		Nodes: []Node{
			ColRef(0),
			ParamI64(0),
			Binary(OpGt, 0, 1),
		},
		FilterNode: 2,
		ValueNode:  -1,
		Sink:       SinkCount,
	}

	cache := NewCodeCache(0)
	defer cache.Close()
	fc := NewFastCompiler(cache)
	defer fc.Close()

	var res EvalResult
	if err := cache.Eval(&p, &in, &res); err != nil {
		t.Fatalf("warm cache.Eval: %v", err)
	}
	if allocs := testing.AllocsPerRun(100, func() {
		res = EvalResult{}
		if err := cache.Eval(&p, &in, &res); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("CodeCache.Eval warm allocs = %.2f, want 0", allocs)
	}

	if err := fc.Eval(&p, &in, &res); err != nil {
		t.Fatalf("warm fc.Eval: %v", err)
	}
	if allocs := testing.AllocsPerRun(100, func() {
		res = EvalResult{}
		if err := fc.Eval(&p, &in, &res); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("FastCompiler.Eval warm allocs = %.2f, want 0", allocs)
	}
}

func TestFastCompilerALPAndFORMultiStripeNoRecompile(t *testing.T) {
	const rows = 64
	const stripes = 50

	rawPacked := make([]byte, rows)
	for i := range rows {
		rawPacked[i] = byte((i * 7) & 0xFF)
	}
	excBitmap := []uint64{1 << 3} // row 3 is an exception
	excVals := make([]float64, rows)
	excVals[3] = 999.25

	cache := NewCodeCache(0)
	defer cache.Close()
	fc := NewFastCompiler(cache)
	defer fc.Close()

	// 1. OpColRefALP across 50 distinct stripe bases (including 0 and negative).
	var alpProg Program
	for s := range stripes {
		base := int64(s*100 - 1000)
		if s == 0 {
			base = 0
		}
		alpProg = Program{
			NumCols:    1,
			Nodes:      []Node{ColRefALP(0, 8, base)},
			FilterNode: -1,
			ValueNode:  0,
			Sink:       SinkSumF64,
			FloatMode:  FloatStrict,
		}
		in := EvalInput{RowCount: rows}
		in.CompressedCols[0] = rawPacked
		in.ALPScale[0] = 0.01
		if s%5 == 0 {
			in.ALPExcBitmap[0] = excBitmap
			in.ALPExcVals[0] = excVals
		}
		if s%3 == 0 {
			in.CompressedBase[0] = 17 // verify caller base stacks with lifted Imm
		}

		var want, got EvalResult
		if err := EvalInterpreted(&alpProg, &in, &want); err != nil {
			t.Fatalf("ALP stripe %d interp: %v", s, err)
		}
		if err := fc.Eval(&alpProg, &in, &got); err != nil {
			t.Fatalf("ALP stripe %d fc.Eval: %v", s, err)
		}
		if math.Float64bits(got.SumF64) != math.Float64bits(want.SumF64) || got.Count != want.Count {
			t.Fatalf("ALP stripe %d mismatch: got=(%v,%d) want=(%v,%d)", s, got.SumF64, got.Count, want.SumF64, want.Count)
		}
	}
	alpStats := fc.Stats()
	if alpStats.L1Misses != 1 || alpStats.L1Hits != stripes-1 {
		t.Fatalf("ALP per-stripe recompile detected: stats=%+v", alpStats)
	}
	if NativeJITSupported() && cache.EntryCount() != 1 {
		t.Fatalf("ALP cache EntryCount=%d, want 1", cache.EntryCount())
	}

	// 2. OpColRefFOR across 50 distinct stripe bases (including 0 and negative).
	for s := range stripes {
		base := int64(s*500 - 2500)
		if s == 0 {
			base = 0
		}
		forProg := Program{
			NumCols:    1,
			Nodes:      []Node{ColRefFOR(0, 8, base)},
			FilterNode: -1,
			ValueNode:  0,
			Sink:       SinkSumI64,
		}
		in := EvalInput{RowCount: rows}
		in.CompressedCols[0] = rawPacked
		if s%4 == 0 {
			in.CompressedBase[0] = -13
		}
		var want, got EvalResult
		if err := EvalInterpreted(&forProg, &in, &want); err != nil {
			t.Fatalf("FOR stripe %d interp: %v", s, err)
		}
		if err := fc.Eval(&forProg, &in, &got); err != nil {
			t.Fatalf("FOR stripe %d fc.Eval: %v", s, err)
		}
		if got.Sum != want.Sum || got.Count != want.Count {
			t.Fatalf("FOR stripe %d mismatch: got=(%d,%d) want=(%d,%d)", s, got.Sum, got.Count, want.Sum, want.Count)
		}
	}
	forStats := fc.Stats()
	if forStats.L1Misses != 2 || forStats.L1Hits != 2*(stripes-1) {
		t.Fatalf("FOR per-stripe recompile detected: stats=%+v", forStats)
	}
	if NativeJITSupported() && cache.EntryCount() != 2 {
		t.Fatalf("FOR cache EntryCount=%d, want 2", cache.EntryCount())
	}
}
