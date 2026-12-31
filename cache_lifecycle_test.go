//go:build !nojit && (arm64 || amd64) && (unix || windows)

package exprjit

import (
	"errors"
	"runtime"
	"sync"
	"testing"
)

func makeFilterSumProg(threshold int64) *Program {
	return &Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), ConstI64(threshold), Binary(OpGt, 0, 1)},
		FilterNode: 2,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
}

func makeFilterSumProgFloatMode(fm FloatMode) *Program {
	return &Program{
		NumCols:    1,
		Nodes:      []Node{F64ColRef(0)},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkSumF64,
		FloatMode:  fm,
	}
}

func TestCacheHashCollisionCodeCacheShard(t *testing.T) {
	const forcedKey uint64 = 0xdeadbeef_cafebabe

	pA := makeFilterSumProg(10)
	pB := makeFilterSumProg(20)
	pC := makeFilterSumProg(30)
	pA2 := makeFilterSumProg(10)

	vpA, err := VerifyIR(pA)
	if err != nil {
		t.Fatalf("VerifyIR(pA): %v", err)
	}
	vpB, err := VerifyIR(pB)
	if err != nil {
		t.Fatalf("VerifyIR(pB): %v", err)
	}
	vpA2, err := VerifyIR(pA2)
	if err != nil {
		t.Fatalf("VerifyIR(pA2): %v", err)
	}

	eA := &execEntry{origVP: vpA, vp: vpA}
	eB := &execEntry{origVP: vpB, vp: vpB}
	eA2 := &execEntry{origVP: vpA2, vp: vpA2}

	var sh codeCacheShard
	sh.insertLocked(forcedKey, eA)
	sh.insertLocked(forcedKey, eB)
	if sh.count != 2 {
		t.Fatalf("expected 2 coexisting colliding entries, got count=%d", sh.count)
	}

	// Each distinct program must resolve strictly to its own entry.
	if got := sh.lookupLocked(forcedKey, pA); got != eA {
		t.Fatalf("lookupLocked(pA) got %p want %p", got, eA)
	}
	if got := sh.lookupLocked(forcedKey, pB); got != eB {
		t.Fatalf("lookupLocked(pB) got %p want %p", got, eB)
	}
	if got := sh.lookupLocked(forcedKey, pC); got != nil {
		t.Fatalf("lookupLocked(pC) expected nil for non-matching colliding key, got %p", got)
	}

	// Replacing an equal program updates in place without touching the colliding neighbor.
	sh.insertLocked(forcedKey, eA2)
	if sh.count != 2 {
		t.Fatalf("in-place replace changed count to %d, want 2", sh.count)
	}
	if got := sh.lookupLocked(forcedKey, pA); got != eA2 {
		t.Fatalf("lookupLocked(pA) after replace got %p want %p", got, eA2)
	}
	if got := sh.lookupLocked(forcedKey, pB); got != eB {
		t.Fatalf("lookupLocked(pB) after replace got %p want %p", got, eB)
	}

	// Table growth must preserve both colliding entries cleanly.
	sh.growLocked(64)
	if got := sh.lookupLocked(forcedKey, pA); got != eA2 {
		t.Fatalf("lookupLocked(pA) after grow got %p want %p", got, eA2)
	}
	if got := sh.lookupLocked(forcedKey, pB); got != eB {
		t.Fatalf("lookupLocked(pB) after grow got %p want %p", got, eB)
	}

	// Deleting eA2 via deleteSlotLocked must keep eB reachable.
	mask := uint64(len(sh.entries) - 1)
	home := mixExecFP(forcedKey) & mask
	holeA := uint64(0)
	foundA := false
	for step := range uint64(len(sh.entries)) {
		idx := (home + step) & mask
		if sh.entries[idx].entry == eA2 {
			holeA = idx
			foundA = true
			break
		}
	}
	if !foundA {
		t.Fatal("failed to locate eA2 slot before delete")
	}
	sh.deleteSlotLocked(holeA)
	if sh.count != 1 {
		t.Fatalf("expected count=1 after deleting eA2, got %d", sh.count)
	}
	if got := sh.lookupLocked(forcedKey, pA); got != nil {
		t.Fatalf("lookupLocked(pA) after delete expected nil, got %p", got)
	}
	if got := sh.lookupLocked(forcedKey, pB); got != eB {
		t.Fatalf("lookupLocked(pB) after deleting eA2 got %p want %p", got, eB)
	}

	// Delete remaining eB via evictForLocked (byteSize=1 forces eviction when maxByte=0).
	eB.byteSize = 1
	eB.refs.Store(1)
	sh.used = 1
	sh.evictForLocked(1, 1)
	if sh.count != 0 || sh.used != 0 {
		t.Fatalf("expected empty shard after eviction, got count=%d used=%d", sh.count, sh.used)
	}
	if got := sh.lookupLocked(forcedKey, pB); got != nil {
		t.Fatalf("lookupLocked(pB) after eviction expected nil, got %p", got)
	}

	// Verify FloatMode difference under identical forced key also stays isolated.
	pStrict := makeFilterSumProgFloatMode(FloatStrict)
	pFast := makeFilterSumProgFloatMode(FloatFast)
	vpStrict, err := VerifyIR(pStrict)
	if err != nil {
		t.Fatalf("VerifyIR(pStrict): %v", err)
	}
	vpFast, err := VerifyIR(pFast)
	if err != nil {
		t.Fatalf("VerifyIR(pFast): %v", err)
	}
	eStrict := &execEntry{origVP: vpStrict, vp: vpStrict}
	eFast := &execEntry{origVP: vpFast, vp: vpFast}
	sh.insertLocked(forcedKey, eStrict)
	sh.insertLocked(forcedKey, eFast)
	if got := sh.lookupLocked(forcedKey, pStrict); got != eStrict {
		t.Fatalf("FloatStrict mismatch: got %p want %p", got, eStrict)
	}
	if got := sh.lookupLocked(forcedKey, pFast); got != eFast {
		t.Fatalf("FloatFast mismatch: got %p want %p", got, eFast)
	}
}

func TestCacheHashCollisionInflightSingleflight(t *testing.T) {
	const forcedFP uint64 = 0x12345678_9abcdef0
	pA := makeFilterSumProg(1)
	pB := makeFilterSumProg(2)
	pC := makeFilterSumProg(3)
	pD := makeFilterSumProg(4)

	wA := &compileWait{prog: pA.clone(), done: make(chan struct{})}
	wB := &compileWait{prog: pB.clone(), next: wA, done: make(chan struct{})}
	wC := &compileWait{prog: pC.clone(), next: wB, done: make(chan struct{})}

	sh := codeCacheShard{
		inflight: map[uint64]*compileWait{forcedFP: wC},
	}

	if got := sh.findInflightLocked(forcedFP, pA); got != wA {
		t.Fatalf("findInflightLocked(pA) got %p want %p", got, wA)
	}
	if got := sh.findInflightLocked(forcedFP, pB); got != wB {
		t.Fatalf("findInflightLocked(pB) got %p want %p", got, wB)
	}
	if got := sh.findInflightLocked(forcedFP, pC); got != wC {
		t.Fatalf("findInflightLocked(pC) got %p want %p", got, wC)
	}
	if got := sh.findInflightLocked(forcedFP, pD); got != nil {
		t.Fatalf("findInflightLocked(pD) expected nil, got %p", got)
	}

	// Remove middle (wB).
	sh.removeInflightLocked(forcedFP, wB)
	if sh.findInflightLocked(forcedFP, pB) != nil {
		t.Fatal("wB still found after remove")
	}
	if sh.findInflightLocked(forcedFP, pA) != wA || sh.findInflightLocked(forcedFP, pC) != wC {
		t.Fatal("removing middle waiter broke remaining chain")
	}

	// Remove head (wC).
	sh.removeInflightLocked(forcedFP, wC)
	if sh.findInflightLocked(forcedFP, pC) != nil || sh.findInflightLocked(forcedFP, pA) != wA {
		t.Fatal("removing head waiter broke remaining chain")
	}

	// Remove last (wA) must delete the map bucket.
	sh.removeInflightLocked(forcedFP, wA)
	if len(sh.inflight) != 0 {
		t.Fatalf("expected empty inflight map, got %d buckets", len(sh.inflight))
	}
}

func TestTieredHashCollisionShard(t *testing.T) {
	const forcedKey uint64 = 0xfeedface_11223344

	pA := makeFilterSumProg(5)
	pB := makeFilterSumProg(15)
	pC := makeFilterSumProg(25)

	entA := &tieredEntry{fp: forcedKey, origProg: pA.clone()}
	entB := &tieredEntry{fp: forcedKey, origProg: pB.clone()}
	entA2 := &tieredEntry{fp: forcedKey, origProg: pA.clone()}

	var sh tieredShard
	sh.insertTableLocked(forcedKey, entA)
	sh.insertTableLocked(forcedKey, entB)
	if sh.count != 2 {
		t.Fatalf("tieredShard count got %d want 2", sh.count)
	}
	if got := sh.lookupTableLocked(forcedKey, pA); got != entA {
		t.Fatalf("lookupTableLocked(pA) got %p want %p", got, entA)
	}
	if got := sh.lookupTableLocked(forcedKey, pB); got != entB {
		t.Fatalf("lookupTableLocked(pB) got %p want %p", got, entB)
	}
	if got := sh.lookupTableLocked(forcedKey, pC); got != nil {
		t.Fatalf("lookupTableLocked(pC) expected nil, got %p", got)
	}

	// In-place replace of equal program must keep colliding neighbor.
	sh.insertTableLocked(forcedKey, entA2)
	if sh.count != 2 {
		t.Fatalf("tieredShard count after replace got %d want 2", sh.count)
	}
	if got := sh.lookupTableLocked(forcedKey, pA); got != entA2 {
		t.Fatalf("lookupTableLocked(pA) after replace got %p want %p", got, entA2)
	}
	if got := sh.lookupTableLocked(forcedKey, pB); got != entB {
		t.Fatalf("lookupTableLocked(pB) after replace got %p want %p", got, entB)
	}

	// Fast-slot atomic lookup must also distinguish colliding programs.
	sh.insertFast(entA2)
	sh.insertFast(entB)
	if got := sh.lookupFast(forcedKey, pA); got != entA2 {
		t.Fatalf("lookupFast(pA) got %p want %p", got, entA2)
	}
	if got := sh.lookupFast(forcedKey, pB); got != entB {
		t.Fatalf("lookupFast(pB) got %p want %p", got, entB)
	}
	if got := sh.lookupFast(forcedKey, pC); got != nil {
		t.Fatalf("lookupFast(pC) expected nil, got %p", got)
	}
}

func TestCacheEvictionAndCloseKeepLiveHandlesValid(t *testing.T) {
	before := ExecMemoryStats()
	pg := nativePageSize()
	cache := NewCodeCache(pg)

	const rows = 256
	c0 := make([]int64, rows)
	for i := range rows {
		c0[i] = int64(i)
	}
	in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: c0}}

	// Compile enough programs to force eviction on the shard holding them.
	const nProgs = 12
	progs := make([]*Program, nProgs)
	handles := make([]*CompiledProgram, nProgs)
	wants := make([]EvalResult, nProgs)
	for i := range nProgs {
		progs[i] = makeFilterSumProg(int64(i * 10))
		if err := EvalInterpreted(progs[i], &in, &wants[i]); err != nil {
			t.Fatalf("EvalInterpreted[%d]: %v", i, err)
		}
		cp, err := cache.Compile(progs[i])
		if err != nil {
			t.Fatalf("Compile[%d]: %v", i, err)
		}
		handles[i] = cp
	}

	// After eviction, earlier handles must still execute accurately.
	for i, cp := range handles {
		var got EvalResult
		if err := cp.Eval(&in, &got); err != nil {
			t.Fatalf("post-eviction Eval[%d]: %v", i, err)
		}
		if got.Sum != wants[i].Sum || got.Count != wants[i].Count {
			t.Fatalf("post-eviction mismatch[%d]: got=%+v want=%+v", i, got, wants[i])
		}
	}

	// Close the cache; live handles MUST stay executable until Release.
	if err := cache.Close(); err != nil {
		t.Fatalf("cache.Close: %v", err)
	}
	for i, cp := range handles {
		var got EvalResult
		if err := cp.Eval(&in, &got); err != nil {
			t.Fatalf("post-close Eval[%d]: %v", i, err)
		}
		if got.Sum != wants[i].Sum || got.Count != wants[i].Count {
			t.Fatalf("post-close mismatch[%d]: got=%+v want=%+v", i, got, wants[i])
		}
	}

	// Release all handles and verify zero leaked W^X bytes.
	for _, cp := range handles {
		cp.Release()
	}
	after := ExecMemoryStats()
	if after.LiveBytes > before.LiveBytes {
		t.Fatalf("LiveBytes leak after eviction+close+release: before=%d after=%d", before.LiveBytes, after.LiveBytes)
	}
}

func TestCompileBatchSlabLifetimeAndNoLeak(t *testing.T) {
	// Drain queued runtime.AddCleanup hooks from prior tests before snapshotting
	// the process-global executable memory counter.
	runtime.GC()
	runtime.GC()
	before := ExecMemoryStats()
	cache := NewCodeCache(DefaultCodeCacheBytes)

	const nProgs = 8
	const rows = 128
	c0 := make([]int64, rows)
	for i := range rows {
		c0[i] = int64(i * 3)
	}
	in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: c0}}

	progs := make([]*Program, nProgs)
	wants := make([]EvalResult, nProgs)
	for i := range nProgs {
		progs[i] = makeFilterSumProg(int64(i * 25))
		if err := EvalInterpreted(progs[i], &in, &wants[i]); err != nil {
			t.Fatalf("EvalInterpreted[%d]: %v", i, err)
		}
	}

	cps, err := cache.CompileBatch(progs...)
	if err != nil {
		t.Fatalf("CompileBatch: %v", err)
	}
	if len(cps) != nProgs {
		t.Fatalf("CompileBatch len=%d want %d", len(cps), nProgs)
	}
	slab := cps[0].entry.slab
	if slab == nil {
		t.Fatalf("expected non-nil shared slab for CompileBatch")
	}
	for i := 1; i < nProgs; i++ {
		if cps[i].entry.slab != slab {
			t.Fatalf("expected handle %d to share slab with handle 0", i)
		}
	}

	// Close the cache; the shared slab must stay mapped while handles live.
	if err := cache.Close(); err != nil {
		t.Fatalf("cache.Close: %v", err)
	}
	// Assert directly on the shared slab's refcount so asynchronous cleanup of
	// unrelated prior tests cannot cause a false failure against global LiveBytes.
	if refs := slab.refs.Load(); refs != int64(nProgs) {
		t.Fatalf("expected shared slab refs=%d after cache.Close with live handles, got %d", nProgs, refs)
	}

	// Release handles one by one; every remaining handle must stay valid.
	for i := range nProgs {
		for j := i; j < nProgs; j++ {
			var got EvalResult
			if err := cps[j].Eval(&in, &got); err != nil {
				t.Fatalf("Eval handle %d after releasing 0..%d: %v", j, i-1, err)
			}
			if got.Sum != wants[j].Sum || got.Count != wants[j].Count {
				t.Fatalf("mismatch handle %d: got=%+v want=%+v", j, got, wants[j])
			}
		}
		cps[i].Release()
		wantRefs := int64(nProgs - 1 - i)
		if refs := slab.refs.Load(); refs != wantRefs {
			t.Fatalf("unexpected shared slab refs at release %d: got %d want %d", i, refs, wantRefs)
		}
	}

	after := ExecMemoryStats()
	if after.LiveBytes > before.LiveBytes {
		t.Fatalf("LiveBytes leak after last CompileBatch handle release: before=%d after=%d", before.LiveBytes, after.LiveBytes)
	}
}

func TestCacheConcurrentSingleflight16(t *testing.T) {
	before := ExecMemoryStats()
	cache := NewCodeCache(DefaultCodeCacheBytes)

	const goroutines = 16
	const rows = 256
	c0 := make([]int64, rows)
	for i := range rows {
		c0[i] = int64(i) - 50
	}
	p := makeFilterSumProg(10)
	in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: c0}}
	var want EvalResult
	if err := EvalInterpreted(p, &in, &want); err != nil {
		t.Fatalf("EvalInterpreted: %v", err)
	}

	iters := scaleRaceIters(16)
	for iter := range iters {
		// Distinct threshold per iteration guarantees a genuine cold miss each wave.
		waveProg := makeFilterSumProg(int64(iter - 20))
		var waveWant EvalResult
		if err := EvalInterpreted(waveProg, &in, &waveWant); err != nil {
			t.Fatalf("iter=%d EvalInterpreted: %v", iter, err)
		}

		start := make(chan struct{})
		errs := make(chan error, goroutines)
		handles := make([]*CompiledProgram, goroutines)
		var wg sync.WaitGroup
		wg.Add(goroutines)
		for g := range goroutines {
			go func(id int) {
				defer wg.Done()
				<-start
				cp, err := cache.Compile(waveProg)
				if err != nil {
					errs <- err
					return
				}
				var got EvalResult
				if err := cp.Eval(&in, &got); err != nil {
					cp.Release()
					errs <- err
					return
				}
				if got.Sum != waveWant.Sum || got.Count != waveWant.Count {
					cp.Release()
					errs <- ErrVerifyRejected
					return
				}
				handles[id] = cp
			}(g)
		}
		close(start)
		wg.Wait()
		close(errs)
		for err := range errs {
			t.Fatalf("iter=%d singleflight worker error: %v", iter, err)
		}
		for _, cp := range handles {
			cp.Release()
		}
	}

	if err := cache.Close(); err != nil {
		t.Fatalf("cache.Close: %v", err)
	}
	after := ExecMemoryStats()
	if after.LiveBytes > before.LiveBytes {
		t.Fatalf("LiveBytes leak after concurrent singleflight: before=%d after=%d", before.LiveBytes, after.LiveBytes)
	}
}

func TestTieredPromotionParityAndConcurrentClose(t *testing.T) {
	before := ExecMemoryStats()
	const rows = 128
	c0 := make([]int64, rows)
	for i := range rows {
		c0[i] = int64(i)
	}
	in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: c0}}
	p := makeFilterSumProg(40)
	var want EvalResult
	if err := EvalInterpreted(p, &in, &want); err != nil {
		t.Fatalf("EvalInterpreted: %v", err)
	}

	// Verify cold -> promoted transition and result parity.
	te := NewTieredExecutor(DefaultCodeCacheBytes, 4096, 3)
	if te.IsCompiled(p) {
		t.Fatal("program must not start compiled")
	}
	for hit := range 2 {
		var got EvalResult
		if err := te.Eval(p, &in, &got); err != nil {
			t.Fatalf("cold Eval hit=%d: %v", hit, err)
		}
		if got.Sum != want.Sum || got.Count != want.Count {
			t.Fatalf("cold mismatch hit=%d: got=%+v want=%+v", hit, got, want)
		}
	}
	if te.IsCompiled(p) {
		t.Fatal("program promoted before reaching promoteHits")
	}
	var promotedGot EvalResult
	if err := te.Eval(p, &in, &promotedGot); err != nil {
		t.Fatalf("promoting Eval: %v", err)
	}
	if promotedGot.Sum != want.Sum || promotedGot.Count != want.Count {
		t.Fatalf("promoted mismatch: got=%+v want=%+v", promotedGot, want)
	}
	if !te.IsCompiled(p) {
		t.Fatal("program should be promoted after reaching promoteHits")
	}
	if err := te.Close(); err != nil {
		t.Fatalf("te.Close: %v", err)
	}
	if te.IsCompiled(p) {
		t.Fatal("IsCompiled must report false after Close")
	}

	// Concurrent Eval + Close stress (scaled for -race).
	rounds := scaleRaceIters(16)
	for round := range rounds {
		exec := NewTieredExecutor(DefaultCodeCacheBytes, 64, 2)
		start := make(chan struct{})
		errs := make(chan error, 12)
		var wg sync.WaitGroup
		const workers = 8
		wg.Add(workers + 1)
		for w := range workers {
			go func(id int) {
				defer wg.Done()
				<-start
				wp := makeFilterSumProg(int64((id%3)*10 + round))
				var wpWant EvalResult
				if err := EvalInterpreted(wp, &in, &wpWant); err != nil {
					errs <- err
					return
				}
				for range scaleRaceIters(40) {
					var got EvalResult
					err := exec.Eval(wp, &in, &got)
					if errors.Is(err, ErrCacheClosed) {
						return
					}
					if err != nil {
						errs <- err
						return
					}
					if got.Sum != wpWant.Sum || got.Count != wpWant.Count {
						errs <- ErrVerifyRejected
						return
					}
				}
			}(w)
		}
		go func() {
			defer wg.Done()
			<-start
			_ = exec.Close()
		}()
		close(start)
		wg.Wait()
		close(errs)
		for err := range errs {
			t.Fatalf("round=%d concurrent TieredExecutor error: %v", round, err)
		}
	}

	after := ExecMemoryStats()
	if after.LiveBytes > before.LiveBytes {
		t.Fatalf("LiveBytes leak after TieredExecutor concurrent Close: before=%d after=%d", before.LiveBytes, after.LiveBytes)
	}
}

func TestCacheAndTieredWarmZeroAllocs(t *testing.T) {
	if raceEnabled {
		t.Skip("allocs assertions run without -race")
	}
	const rows = 256
	c0 := make([]int64, rows)
	for i := range rows {
		c0[i] = int64(i)
	}
	in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: c0}}
	p := makeFilterSumProg(16)
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatalf("VerifyIR: %v", err)
	}

	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()
	var res EvalResult
	if err := cache.Eval(p, &in, &res); err != nil {
		t.Fatalf("warm CodeCache.Eval: %v", err)
	}
	if allocs := testing.AllocsPerRun(100, func() {
		res = EvalResult{}
		if err := cache.Eval(p, &in, &res); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("warm CodeCache.Eval allocs/op = %v, want 0", allocs)
	}
	if allocs := testing.AllocsPerRun(100, func() {
		res = EvalResult{}
		if err := cache.EvalVerified(vp, &in, &res); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("warm CodeCache.EvalVerified allocs/op = %v, want 0", allocs)
	}

	te := NewTieredExecutor(DefaultCodeCacheBytes, 16, 1)
	defer func() { _ = te.Close() }()
	if err := te.Eval(p, &in, &res); err != nil {
		t.Fatalf("promote TieredExecutor.Eval: %v", err)
	}
	if !te.IsCompiled(p) {
		t.Fatal("expected TieredExecutor entry to be promoted")
	}
	if allocs := testing.AllocsPerRun(100, func() {
		res = EvalResult{}
		if err := te.Eval(p, &in, &res); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("warm TieredExecutor.Eval allocs/op = %v, want 0", allocs)
	}
}
