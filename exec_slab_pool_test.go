//go:build (arm64 || amd64) && unix && !nojit

package exprjit

import (
	"go/ast"
	"go/parser"
	"go/token"
	"sync"
	"testing"

	"golang.org/x/sys/unix"
)

func TestWXSlabBucketClassification(t *testing.T) {
	cases := []struct {
		size int
		want int
	}{
		{0, -1},
		{2048, -1},
		{4095, -1},
		{4096, 0},
		{8192, 1},
		{16384, 2},
		{24576, -1},
		{32768, 3},
		{49152, -1},
		{65536, 4},
		{131072, -1},
	}
	for _, tc := range cases {
		if got := wxSlabBucket(tc.size); got != tc.want {
			t.Errorf("wxSlabBucket(%d) = %d, want %d", tc.size, got, tc.want)
		}
	}
}

func TestWXSlabPoolReuseAndZeroMmap(t *testing.T) {
	drainExecSlabPool()
	defer drainExecSlabPool()

	beforeMem := ExecMemoryStats()
	beforePool := execSlabPoolStats()

	const rows = 128
	c0 := make([]int64, rows)
	for i := range rows {
		c0[i] = int64(i)
	}
	in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: c0}}

	const iters = 32
	for i := range iters {
		cache := NewCodeCache(DefaultCodeCacheBytes)
		p := makeFilterSumProg(int64(i + 1))
		var want EvalResult
		if err := EvalInterpreted(p, &in, &want); err != nil {
			_ = cache.Close()
			t.Fatalf("iter=%d EvalInterpreted: %v", i, err)
		}
		cp, err := cache.Compile(p)
		if err != nil {
			_ = cache.Close()
			t.Fatalf("iter=%d Compile: %v", i, err)
		}
		var got EvalResult
		if err := cp.Eval(&in, &got); err != nil {
			cp.Release()
			_ = cache.Close()
			t.Fatalf("iter=%d Eval: %v", i, err)
		}
		if got.Sum != want.Sum || got.Count != want.Count {
			cp.Release()
			_ = cache.Close()
			t.Fatalf("iter=%d mismatch: got=%+v want=%+v", i, got, want)
		}
		cp.Release()
		if err := cache.Close(); err != nil {
			t.Fatalf("iter=%d Close: %v", i, err)
		}
	}

	afterMem := ExecMemoryStats()
	if afterMem.LiveBytes != beforeMem.LiveBytes || afterMem.LiveAllocs != beforeMem.LiveAllocs {
		t.Fatalf("live exec leak: before=%+v after=%+v", beforeMem, afterMem)
	}

	midPool := execSlabPoolStats()
	deltaMmaps := midPool.Mmaps - beforePool.Mmaps
	deltaHits := midPool.Hits - beforePool.Hits
	deltaMunmaps := midPool.Munmaps - beforePool.Munmaps
	if deltaMmaps != 1 {
		t.Fatalf("expected 1 mmap across %d cold compiles, got %d (pool=%+v)", iters, deltaMmaps, midPool)
	}
	if deltaHits != iters-1 {
		t.Fatalf("expected %d pool hits, got %d (pool=%+v)", iters-1, deltaHits, midPool)
	}
	if deltaMunmaps != 0 {
		t.Fatalf("expected 0 munmaps while within pool cap, got %d", deltaMunmaps)
	}
	if midPool.RetainedBytes > wxSlabPoolMaxBytes {
		t.Fatalf("retained bytes %d exceeds cap %d", midPool.RetainedBytes, wxSlabPoolMaxBytes)
	}

	unmapped := drainExecSlabPool()
	afterPool := execSlabPoolStats()
	if unmapped != 1 || afterPool.RetainedBytes != 0 || afterPool.RetainedSlabs != 0 {
		t.Fatalf("expected clean drain of 1 slab, unmapped=%d stats=%+v", unmapped, afterPool)
	}
	if afterPool.Munmaps-beforePool.Munmaps != deltaMmaps {
		t.Fatalf("mmap/munmap imbalance: mmaps=%d munmaps=%d", deltaMmaps, afterPool.Munmaps-beforePool.Munmaps)
	}
}

func TestWXSlabPoolBoundedCapAndEviction(t *testing.T) {
	drainExecSlabPool()
	defer drainExecSlabPool()

	beforeMem := ExecMemoryStats()
	beforePool := execSlabPoolStats()

	// Use 64 KiB slabs (exact bucket, valid multiple of both 4 KiB and 16 KiB pages).
	const slabSize = 64 << 10
	const totalSlabs = (wxSlabPoolMaxBytes / slabSize) + 6

	slabs := make([]*execSlab, totalSlabs)
	for i := range totalSlabs {
		mem, err := acquireWritableWXSlab(slabSize)
		if err != nil {
			t.Fatalf("acquire[%d]: %v", i, err)
		}
		if err := sealWXSlab(mem, 64); err != nil {
			t.Fatalf("seal[%d]: %v", i, err)
		}
		s := &execSlab{mem: mem, used: 64}
		s.refs.Store(1)
		slabs[i] = s
	}

	for _, s := range slabs {
		s.dropRef()
	}

	midPool := execSlabPoolStats()
	if midPool.RetainedBytes != wxSlabPoolMaxBytes {
		t.Fatalf("RetainedBytes=%d want exact cap %d", midPool.RetainedBytes, wxSlabPoolMaxBytes)
	}
	if midPool.Evicts-beforePool.Evicts != 6 {
		t.Fatalf("Evicts delta=%d want 6", midPool.Evicts-beforePool.Evicts)
	}
	if midPool.Munmaps-beforePool.Munmaps != 6 {
		t.Fatalf("Munmaps delta=%d want 6", midPool.Munmaps-beforePool.Munmaps)
	}

	afterMem := ExecMemoryStats()
	if afterMem.LiveBytes != beforeMem.LiveBytes || afterMem.LiveAllocs != beforeMem.LiveAllocs {
		t.Fatalf("live exec leak: before=%+v after=%+v", beforeMem, afterMem)
	}

	drainExecSlabPool()
	afterPool := execSlabPoolStats()
	if afterPool.RetainedBytes != 0 || afterPool.RetainedSlabs != 0 {
		t.Fatalf("pool not empty after drain: %+v", afterPool)
	}
	if afterPool.Munmaps-beforePool.Munmaps != totalSlabs {
		t.Fatalf("expected %d munmaps after drain, got %d", totalSlabs, afterPool.Munmaps-beforePool.Munmaps)
	}
}

func TestWXSlabPoolOversizedAndNonPow2Bypass(t *testing.T) {
	drainExecSlabPool()
	defer drainExecSlabPool()

	pg := nativePageSize()
	sizes := []int{3 * pg, 128 << 10}
	for _, sz := range sizes {
		beforePool := execSlabPoolStats()
		beforeMem := ExecMemoryStats()
		mem, err := acquireWritableWXSlab(sz)
		if err != nil {
			t.Fatalf("acquire(%d): %v", sz, err)
		}
		if err := sealWXSlab(mem, 16); err != nil {
			t.Fatalf("seal(%d): %v", sz, err)
		}
		s := &execSlab{mem: mem, used: 16}
		s.refs.Store(1)
		s.dropRef()

		afterPool := execSlabPoolStats()
		afterMem := ExecMemoryStats()
		if afterPool.RetainedSlabs != beforePool.RetainedSlabs {
			t.Fatalf("size %d should bypass pool, retained=%d->%d", sz, beforePool.RetainedSlabs, afterPool.RetainedSlabs)
		}
		if afterPool.Evicts-beforePool.Evicts != 1 || afterPool.Munmaps-beforePool.Munmaps != 1 {
			t.Fatalf("size %d expected 1 evict & 1 munmap, got evicts=%d munmaps=%d",
				sz, afterPool.Evicts-beforePool.Evicts, afterPool.Munmaps-beforePool.Munmaps)
		}
		if afterMem.LiveBytes != beforeMem.LiveBytes || afterMem.LiveAllocs != beforeMem.LiveAllocs {
			t.Fatalf("size %d live leak: before=%+v after=%+v", sz, beforeMem, afterMem)
		}
	}
}

func TestWXSlabPoolClearsStaleBytesOnReuse(t *testing.T) {
	drainExecSlabPool()
	defer drainExecSlabPool()

	sz := nativePageSize()
	mem, err := acquireWritableWXSlab(sz)
	if err != nil {
		t.Fatalf("first acquire: %v", err)
	}
	const sentinelLen = 512
	for i := range sentinelLen {
		mem[i] = 0xAB
	}
	if err := sealWXSlab(mem, sentinelLen); err != nil {
		t.Fatalf("first seal: %v", err)
	}
	s := &execSlab{mem: mem, used: sentinelLen}
	s.refs.Store(1)
	s.dropRef()

	mem2, err := acquireWritableWXSlab(sz)
	if err != nil {
		t.Fatalf("second acquire: %v", err)
	}
	for i := range sentinelLen {
		if mem2[i] != 0 {
			_ = sealWXSlab(mem2, sentinelLen)
			s2 := &execSlab{mem: mem2, used: sentinelLen}
			s2.refs.Store(1)
			s2.dropRef()
			t.Fatalf("stale byte at offset %d: got 0x%02x want 0x00", i, mem2[i])
		}
	}
	if err := sealWXSlab(mem2, 16); err != nil {
		t.Fatalf("second seal: %v", err)
	}
	s2 := &execSlab{mem: mem2, used: 16}
	s2.refs.Store(1)
	s2.dropRef()
}

func TestWXSlabPoolConcurrentStress(t *testing.T) {
	drainExecSlabPool()
	defer drainExecSlabPool()

	beforeMem := ExecMemoryStats()
	const rows = 128
	c0 := make([]int64, rows)
	for i := range rows {
		c0[i] = int64(i*2 - 40)
	}
	in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: c0}}

	workers := 12
	iters := scaleRaceIters(32)
	done := make(chan struct{})
	var drainWG sync.WaitGroup
	drainWG.Add(1)
	go func() {
		defer drainWG.Done()
		for {
			select {
			case <-done:
				return
			default:
				drainExecSlabPool()
			}
		}
	}()

	var wg sync.WaitGroup
	errs := make(chan error, workers)
	wg.Add(workers)
	for w := range workers {
		go func(id int) {
			defer wg.Done()
			for i := range iters {
				cache := NewCodeCache(DefaultCodeCacheBytes)
				p := makeFilterSumProg(int64(id*100 + i - 20))
				var want EvalResult
				if err := EvalInterpreted(p, &in, &want); err != nil {
					_ = cache.Close()
					errs <- err
					return
				}
				cp, err := cache.Compile(p)
				if err != nil {
					_ = cache.Close()
					errs <- err
					return
				}
				var got EvalResult
				if err := cp.Eval(&in, &got); err != nil {
					cp.Release()
					_ = cache.Close()
					errs <- err
					return
				}
				if got.Sum != want.Sum || got.Count != want.Count {
					cp.Release()
					_ = cache.Close()
					errs <- ErrVerifyRejected
					return
				}
				cp.Release()
				if err := cache.Close(); err != nil {
					errs <- err
					return
				}
			}
		}(w)
	}
	wg.Wait()
	close(done)
	drainWG.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent worker error: %v", err)
	}

	// Concurrent shared-slab dropRef stress via CompileBatch.
	batchCache := NewCodeCache(DefaultCodeCacheBytes)
	progs := make([]*Program, 8)
	wants := make([]EvalResult, 8)
	for i := range progs {
		progs[i] = makeFilterSumProg(int64(i * 15))
		if err := EvalInterpreted(progs[i], &in, &wants[i]); err != nil {
			_ = batchCache.Close()
			t.Fatal(err)
		}
	}
	cps, err := batchCache.CompileBatch(progs...)
	if err != nil {
		_ = batchCache.Close()
		t.Fatal(err)
	}
	if err := batchCache.Close(); err != nil {
		t.Fatal(err)
	}
	var bwg sync.WaitGroup
	berrs := make(chan error, len(cps))
	bwg.Add(len(cps))
	for i, cp := range cps {
		go func(idx int, h *CompiledProgram) {
			defer bwg.Done()
			var got EvalResult
			if err := h.Eval(&in, &got); err != nil {
				h.Release()
				berrs <- err
				return
			}
			if got.Sum != wants[idx].Sum || got.Count != wants[idx].Count {
				h.Release()
				berrs <- ErrVerifyRejected
				return
			}
			h.Release()
		}(i, cp)
	}
	bwg.Wait()
	close(berrs)
	for err := range berrs {
		t.Fatalf("concurrent batch release error: %v", err)
	}

	if st := execSlabPoolStats(); st.RetainedBytes > wxSlabPoolMaxBytes {
		t.Fatalf("retained bytes %d exceeded cap %d", st.RetainedBytes, wxSlabPoolMaxBytes)
	}
	drainExecSlabPool()
	afterPool := execSlabPoolStats()
	if afterPool.RetainedBytes != 0 || afterPool.RetainedSlabs != 0 {
		t.Fatalf("pool leak after drain: %+v", afterPool)
	}
	afterMem := ExecMemoryStats()
	if afterMem.LiveBytes != beforeMem.LiveBytes || afterMem.LiveAllocs != beforeMem.LiveAllocs {
		t.Fatalf("live exec leak: before=%+v after=%+v", beforeMem, afterMem)
	}
}

func TestWXSlabPoolStrictNoRWXAST(t *testing.T) {
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "exec_unix.go", nil, 0)
	if err != nil {
		t.Fatalf("parse exec_unix.go: %v", err)
	}
	collectIdents := func(expr ast.Expr) map[string]bool {
		out := make(map[string]bool)
		ast.Inspect(expr, func(n ast.Node) bool {
			if sel, ok := n.(*ast.SelectorExpr); ok {
				out[sel.Sel.Name] = true
			}
			if id, ok := n.(*ast.Ident); ok {
				out[id.Name] = true
			}
			return true
		})
		return out
	}
	mmapCalls := 0
	mprotectCalls := 0
	ast.Inspect(f, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		sel, ok := call.Fun.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		pkg, ok := sel.X.(*ast.Ident)
		if !ok || pkg.Name != "unix" {
			return true
		}
		switch sel.Sel.Name {
		case "Mmap":
			mmapCalls++
			if len(call.Args) >= 5 {
				prot := collectIdents(call.Args[3])
				flags := collectIdents(call.Args[4])
				if prot["PROT_WRITE"] && prot["PROT_EXEC"] {
					t.Errorf("strict W^X violation at %v: unix.Mmap combines PROT_WRITE and PROT_EXEC", fset.Position(call.Pos()))
				}
				if flags["MAP_JIT"] {
					t.Errorf("forbidden MAP_JIT flag at %v", fset.Position(call.Pos()))
				}
			}
		case "Mprotect":
			mprotectCalls++
			if len(call.Args) >= 2 {
				prot := collectIdents(call.Args[1])
				if prot["PROT_WRITE"] && prot["PROT_EXEC"] {
					t.Errorf("strict W^X violation at %v: unix.Mprotect combines PROT_WRITE and PROT_EXEC", fset.Position(call.Pos()))
				}
			}
		}
		return true
	})
	if mmapCalls == 0 || mprotectCalls < 2 {
		t.Fatalf("unexpected syscall call counts in exec_unix.go: mmap=%d mprotect=%d", mmapCalls, mprotectCalls)
	}
	_ = unix.PROT_READ // keep unix import check meaningful for package compilation
}

func BenchmarkWXSlabPoolAcquireSealRelease(b *testing.B) {
	drainExecSlabPool()
	defer drainExecSlabPool()
	sz := nativePageSize()
	payload := make([]byte, 256)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		mem, err := acquireWritableWXSlab(sz)
		if err != nil {
			b.Fatal(err)
		}
		copy(mem, payload)
		if err := sealWXSlab(mem, len(payload)); err != nil {
			b.Fatal(err)
		}
		s := &execSlab{mem: mem, used: len(payload)}
		s.refs.Store(1)
		s.dropRef()
	}
}
