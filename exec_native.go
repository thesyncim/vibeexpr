//go:build !nojit && (arm64 || amd64) && (unix || windows)

package exprjit

import (
	"math"
	"math/bits"
	"runtime"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"github.com/thesyncim/vibemem/memlife"
)

// NativeJITSupported reports whether native W^X execution is compiled in.
func NativeJITSupported() bool { return true }

const codeCacheShards = 16
const maxInlineInflight = 8

var compileWaitPool = memlife.NewPool(
	func() *compileWait { return &compileWait{} },
	func(w *compileWait) bool {
		if w == nil {
			return false
		}
		*w = compileWait{}
		return true
	},
)

type execEntry struct {
	vp     *VerifiedProgram
	origVP *VerifiedProgram
	execMapping
	codePtr       uintptr
	codeNoNullPtr uintptr
	info          CompileInfo
	stats         CompileStats
	refs          atomic.Int64
	accessed      atomic.Uint32 // CLOCK second-chance bit (0/1)
}

func (e *execEntry) dropRef() {
	if e != nil && e.refs.Add(-1) == 0 {
		e.release()
	}
}

// CompiledProgram is an immutable handle to a verified native (or fallback
// interpreted) expression program. Safe for concurrent Eval across goroutines.
type CompiledProgram struct {
	entry    *execEntry
	vp       *VerifiedProgram
	info     CompileInfo
	stats    CompileStats
	cleanup  runtime.Cleanup
	released atomic.Bool
}

func (cp *CompiledProgram) cloneFallback() *CompiledProgram {
	return &CompiledProgram{vp: cp.vp, info: cp.info, stats: cp.stats}
}

func (cp *CompiledProgram) cloneFallbackHit() *CompiledProgram {
	return &CompiledProgram{vp: cp.vp, info: cp.info, stats: cp.stats.asHit()}
}

// Release drops this handle's reference to the backing executable mapping.
// Safe to call multiple times; a runtime.AddCleanup hook also guards against omitted calls.
func (cp *CompiledProgram) Release() {
	if cp != nil && cp.released.CompareAndSwap(false, true) {
		cp.cleanup.Stop()
		cp.entry.dropRef()
	}
}

func (e *execEntry) newHandleOwned(stats CompileStats) *CompiledProgram {
	cp := &CompiledProgram{entry: e, vp: e.vp, info: e.info, stats: stats}
	cp.cleanup = runtime.AddCleanup(cp, (*execEntry).dropRef, e)
	return cp
}

func (e *execEntry) newHandle() *CompiledProgram {
	e.refs.Add(1)
	return e.newHandleOwned(e.stats)
}

func (e *execEntry) newHandleHit() *CompiledProgram {
	e.refs.Add(1)
	return e.newHandleOwned(e.stats.asHit())
}

// CompileStats returns JIT compilation timing and backend telemetry for cp.
// On warm cache hits, GenNS and EmitNS are 0 and CacheHit is true.
func (cp *CompiledProgram) CompileStats() CompileStats {
	if cp == nil {
		return CompileStats{Backend: "scalar"}
	}
	return cp.stats
}

// IsNative reports whether cp executes verified native machine code.
func (cp *CompiledProgram) IsNative() bool {
	return cp != nil && cp.entry != nil
}

// Info returns compile-time backend selection and SIMD diagnostic metadata.
func (cp *CompiledProgram) Info() CompileInfo {
	if cp == nil {
		return baseCompileInfo(nil)
	}
	return cp.info
}

// Explain returns a formatted multi-line summary of the selected execution plan.
func (cp *CompiledProgram) Explain() string {
	return cp.Info().Format()
}

type execCacheSlot struct {
	key   uint64
	entry *execEntry
}

type compileWait struct {
	fp      uint64
	prog    Program
	next    *compileWait
	done    chan struct{}
	waiters int64
	inMap   bool
	entry   *execEntry
	cp      *CompiledProgram // non-nil only on non-cached fallback/error-free return
	err     error
}

type codeCacheShard struct {
	mu           sync.RWMutex
	entries      []execCacheSlot
	count        int
	used         int
	hand         int // CLOCK eviction hand
	closed       bool
	inflightHead *compileWait
	inflightLen  int
	inflight     map[uint64]*compileWait
}

// CodeCache manages bounded W^X executable mappings for verified expression DAGs.
// Sharded across 16 open-addressed tables with CLOCK eviction and per-fingerprint
// singleflight compilation. Safe for concurrent Compile, lookup, eviction, and Close.
type CodeCache struct {
	shards       [codeCacheShards]codeCacheShard
	maxBytes     int
	shardMaxByte int
	pageSize     int
}

// NewCodeCache creates a bounded W^X code cache (<= 0 selects DefaultCodeCacheBytes = 4 MiB).
func NewCodeCache(maxBytes int) *CodeCache {
	if maxBytes <= 0 {
		maxBytes = DefaultCodeCacheBytes
	}
	pg := nativePageSize()
	perShard := (maxBytes + codeCacheShards - 1) / codeCacheShards
	if perShard < pg {
		perShard = pg
	}
	return &CodeCache{
		maxBytes:     maxBytes,
		shardMaxByte: perShard,
		pageSize:     pg,
	}
}

func (c *CodeCache) shardFor(fp uint64) *codeCacheShard {
	return &c.shards[mixExecFP(fp)&(codeCacheShards-1)]
}

func (s *codeCacheShard) lookupLocked(key uint64, p *Program) *execEntry {
	if s.count == 0 || p == nil {
		return nil
	}
	mask := uint64(len(s.entries) - 1)
	i := mixExecFP(key) & mask
	for {
		sl := s.entries[i]
		if sl.entry == nil {
			return nil
		}
		if sl.key == key && sl.entry.origVP != nil && sl.entry.origVP.Program.Equal(p) {
			return sl.entry
		}
		i = (i + 1) & mask
	}
}

func (s *codeCacheShard) growLocked(newCap int) {
	if newCap < 16 {
		newCap = 16
	}
	old := s.entries
	s.entries = make([]execCacheSlot, newCap)
	mask := uint64(newCap - 1)
	for _, sl := range old {
		if sl.entry == nil {
			continue
		}
		i := mixExecFP(sl.key) & mask
		for s.entries[i].entry != nil {
			i = (i + 1) & mask
		}
		s.entries[i] = sl
	}
	s.hand = 0
}

func (s *codeCacheShard) insertLocked(key uint64, e *execEntry) {
	if len(s.entries) == 0 {
		s.growLocked(16)
	} else if (s.count+1)*5 > len(s.entries)*4 {
		s.growLocked(len(s.entries) << 1)
	}
	mask := uint64(len(s.entries) - 1)
	i := mixExecFP(key) & mask
	for {
		sl := s.entries[i]
		if sl.entry == nil {
			s.entries[i] = execCacheSlot{key: key, entry: e}
			s.count++
			return
		}
		if sl.key == key && sl.entry.origVP != nil && e != nil && e.origVP != nil && sl.entry.origVP.Program.Equal(&e.origVP.Program) {
			if sl.entry != e {
				sl.entry.dropRef()
			}
			s.entries[i].entry = e
			return
		}
		i = (i + 1) & mask
	}
}

func (s *codeCacheShard) deleteSlotLocked(hole uint64) {
	mask := uint64(len(s.entries) - 1)
	s.count--
	i := hole
	for {
		i = (i + 1) & mask
		sl := s.entries[i]
		if sl.entry == nil {
			s.entries[hole] = execCacheSlot{}
			return
		}
		home := mixExecFP(sl.key) & mask
		if (i-home)&mask >= (i-hole)&mask {
			s.entries[hole] = sl
			hole = i
		}
	}
}

func (s *codeCacheShard) findInflightLocked(fp uint64, p *Program) *compileWait {
	for w := s.inflightHead; w != nil; w = w.next {
		if w.fp == fp && w.prog.Equal(p) {
			return w
		}
	}
	if s.inflight != nil {
		for w := s.inflight[fp]; w != nil; w = w.next {
			if w.prog.Equal(p) {
				return w
			}
		}
	}
	return nil
}

func (s *codeCacheShard) addInflightLocked(fp uint64, w *compileWait) {
	w.fp = fp
	if s.inflightLen < maxInlineInflight {
		w.inMap = false
		w.next = s.inflightHead
		s.inflightHead = w
		s.inflightLen++
		return
	}
	w.inMap = true
	if s.inflight == nil {
		s.inflight = make(map[uint64]*compileWait)
	}
	w.next = s.inflight[fp]
	s.inflight[fp] = w
}

func (s *codeCacheShard) removeInflightLocked(fp uint64, target *compileWait) {
	if !target.inMap {
		var prev *compileWait
		for w := s.inflightHead; w != nil; prev, w = w, w.next {
			if w == target {
				if prev == nil {
					s.inflightHead = w.next
				} else {
					prev.next = w.next
				}
				w.next = nil
				s.inflightLen--
				return
			}
		}
		if s.inflight == nil {
			return
		}
	}
	var prev *compileWait
	for w := s.inflight[fp]; w != nil; prev, w = w, w.next {
		if w == target {
			if prev == nil {
				if w.next == nil {
					delete(s.inflight, fp)
				} else {
					s.inflight[fp] = w.next
				}
			} else {
				prev.next = w.next
			}
			w.next = nil
			return
		}
	}
}

// EntryCount returns the number of cached programs across all shards.
func (c *CodeCache) EntryCount() int {
	total := 0
	for i := range c.shards {
		s := &c.shards[i]
		s.mu.RLock()
		total += s.count
		s.mu.RUnlock()
	}
	return total
}

// UsedBytes returns total executable mapping bytes currently retained across all shards.
func (c *CodeCache) UsedBytes() int {
	total := 0
	for i := range c.shards {
		s := &c.shards[i]
		s.mu.RLock()
		total += s.used
		s.mu.RUnlock()
	}
	return total
}

// Close unmaps all retained executable pages and marks the cache closed.
func (c *CodeCache) Close() error {
	for i := range c.shards {
		s := &c.shards[i]
		s.mu.Lock()
		if !s.closed {
			s.closed = true
			for j := range s.entries {
				if e := s.entries[j].entry; e != nil {
					s.entries[j] = execCacheSlot{}
					e.dropRef()
				}
			}
			s.count = 0
			s.used = 0
		}
		s.mu.Unlock()
	}
	return nil
}

// Eval executes p using a cached verified native entry directly without
// allocating a CompiledProgram handle or registering a finalizer.
// Performs 0 B/op and 0 allocs/op on warm cache hits.
func (c *CodeCache) Eval(p *Program, in *EvalInput, res *EvalResult) error {
	if p == nil || res == nil || len(p.Nodes) == 0 {
		return ErrBounds
	}
	fp := p.Fingerprint()
	sh := c.shardFor(fp)
	sh.mu.RLock()
	if sh.closed {
		sh.mu.RUnlock()
		return ErrCacheClosed
	}
	if e := sh.lookupLocked(fp, p); e != nil {
		e.refs.Add(1)
		e.accessed.Store(1)
		sh.mu.RUnlock()
		err := evalExecEntry(e, in, res)
		e.dropRef()
		return err
	}
	sh.mu.RUnlock()

	if err := p.verify(nil, false); err != nil {
		_, derr := VerifyIR(p)
		if derr != nil {
			return derr
		}
		return err
	}
	cp, err := c.Compile(p)
	if err != nil {
		return err
	}
	err = cp.Eval(in, res)
	cp.Release()
	return err
}

// EvalVerified executes a pre-verified program using the cached native entry
// directly with 0 B/op and 0 allocs/op on warm cache hits.
func (c *CodeCache) EvalVerified(vp *VerifiedProgram, in *EvalInput, res *EvalResult) error {
	if vp == nil || res == nil {
		return ErrBounds
	}
	sh := c.shardFor(vp.FP)
	sh.mu.RLock()
	if sh.closed {
		sh.mu.RUnlock()
		return ErrCacheClosed
	}
	if e := sh.lookupLocked(vp.FP, &vp.Program); e != nil {
		e.refs.Add(1)
		e.accessed.Store(1)
		sh.mu.RUnlock()
		err := evalExecEntry(e, in, res)
		e.dropRef()
		return err
	}
	sh.mu.RUnlock()

	cp, err := c.compileVerified(vp)
	if err != nil {
		return err
	}
	err = cp.Eval(in, res)
	cp.Release()
	return err
}

// Compile verifies p, emits native machine code, verifies the machine code
// statically, maps it W^X (RW -> RX), and caches it by Fingerprint().
// Fast path checks the shard cache under RLock before calling VerifyIR.
// Concurrent cold misses for the same fingerprint coalesce via singleflight.
func (c *CodeCache) Compile(p *Program) (*CompiledProgram, error) {
	if p != nil && len(p.Nodes) > 0 {
		fp := p.Fingerprint()
		sh := c.shardFor(fp)
		sh.mu.RLock()
		if sh.closed {
			sh.mu.RUnlock()
			return nil, ErrCacheClosed
		}
		if e := sh.lookupLocked(fp, p); e != nil {
			e.accessed.Store(1)
			cp := e.newHandleHit()
			sh.mu.RUnlock()
			return cp, nil
		}
		sh.mu.RUnlock()
	}

	t0 := time.Now()
	vp, err := verifyCold(p)
	verifyNS := time.Since(t0).Nanoseconds()
	if err != nil {
		return nil, err
	}
	return c.compileVerifiedTimed(vp, verifyNS)
}

// CompileWithStats compiles p and returns PostgreSQL-style JIT timing and
// backend telemetry alongside the handle. On warm cache hits, GenNS and
// EmitNS are 0, CacheHit is true, and no clock syscall is performed.
func (c *CodeCache) CompileWithStats(p *Program) (*CompiledProgram, CompileStats, error) {
	cp, err := c.Compile(p)
	if err != nil {
		return nil, CompileStats{}, err
	}
	return cp, cp.CompileStats(), nil
}

func (s *codeCacheShard) evictForLocked(needed, maxByte int) {
	for s.used+needed > maxByte && s.count > 0 && len(s.entries) > 0 {
		victimIdx := -1
		n := len(s.entries)
		for steps := 0; steps < n*2; steps++ {
			idx := s.hand % n
			s.hand = (idx + 1) % n
			e := s.entries[idx].entry
			if e == nil {
				continue
			}
			if e.accessed.CompareAndSwap(1, 0) {
				continue
			}
			victimIdx = idx
			break
		}
		if victimIdx < 0 {
			break
		}
		v := s.entries[victimIdx].entry
		s.used -= v.size()
		s.deleteSlotLocked(uint64(victimIdx))
		v.dropRef()
	}
}

func (c *CodeCache) compileVerified(vp *VerifiedProgram) (*CompiledProgram, error) {
	return c.compileVerifiedTimed(vp, 0)
}

func (c *CodeCache) compileVerifiedTimed(vp *VerifiedProgram, verifyNS int64) (*CompiledProgram, error) {
	if vp == nil {
		return nil, ErrInvalidIR
	}
	fp := vp.FP
	sh := c.shardFor(fp)

	sh.mu.Lock()
	if sh.closed {
		sh.mu.Unlock()
		return nil, ErrCacheClosed
	}
	if e := sh.lookupLocked(fp, &vp.Program); e != nil {
		e.accessed.Store(1)
		cp := e.newHandleHit()
		sh.mu.Unlock()
		return cp, nil
	}
	if w := sh.findInflightLocked(fp, &vp.Program); w != nil {
		if w.done == nil {
			w.done = make(chan struct{})
		}
		done := w.done
		w.waiters++
		sh.mu.Unlock()
		<-done
		if w.err != nil {
			return nil, w.err
		}
		if w.entry != nil {
			w.entry.accessed.Store(1)
			return w.entry.newHandleOwned(w.entry.stats.asHit()), nil
		}
		return w.cp.cloneFallbackHit(), nil
	}
	w := compileWaitPool.Get()
	w.prog = vp.Program
	sh.addInflightLocked(fp, w)
	sh.mu.Unlock()

	entry, fallbackCP, err := c.buildEntry(vp, verifyNS)

	finishWait := func() {
		if w.waiters == 0 {
			compileWaitPool.Put(w)
		} else {
			close(w.done)
		}
	}

	sh.mu.Lock()
	sh.removeInflightLocked(fp, w)
	if err != nil {
		w.err = err
		finishWait()
		sh.mu.Unlock()
		return nil, err
	}
	if entry == nil {
		w.cp = fallbackCP
		finishWait()
		sh.mu.Unlock()
		return fallbackCP, nil
	}
	if sh.closed {
		entry.dropRef()
		w.err = ErrCacheClosed
		finishWait()
		sh.mu.Unlock()
		return nil, ErrCacheClosed
	}
	if existing := sh.lookupLocked(fp, &vp.Program); existing != nil {
		entry.dropRef()
		existing.accessed.Store(1)
		cp := existing.newHandleHit()
		if w.waiters > 0 {
			existing.refs.Add(w.waiters)
		}
		w.entry = existing
		finishWait()
		sh.mu.Unlock()
		return cp, nil
	}

	// Approximate CLOCK eviction bounded by shardMaxByte.
	needed := entry.size()
	sh.evictForLocked(needed, c.shardMaxByte)

	entry.accessed.Store(1)
	sh.insertLocked(fp, entry)
	sh.used += needed
	cp := entry.newHandle()
	if w.waiters > 0 {
		entry.refs.Add(w.waiters)
	}
	w.entry = entry
	finishWait()
	sh.mu.Unlock()
	return cp, nil
}

func isSpecializedFallback(vp *VerifiedProgram) bool {
	return vp.Program.Sink == SinkTopKF64 || vp.Program.Sink == SinkTopKI64 || vp.Program.Sink == SinkRadixPartition ||
		vp.FSSTColMask != 0 || vp.JSONBColMask != 0 || vp.RLEColMask != 0 || vp.ByteSliceColMask != 0
}

func (c *CodeCache) buildEntry(vp *VerifiedProgram, verifyNS int64) (*execEntry, *CompiledProgram, error) {
	if isSpecializedFallback(vp) {
		info := baseCompileInfo(vp)
		info.SIMDRejectReason = "specialized Wave C / TopK kernel (use dedicated native executor or interpreter)"
		return nil, &CompiledProgram{vp: vp, info: info, stats: compileStatsFromInfo(info, verifyNS, 0, false)}, nil
	}

	// The input is already verified. Only re-verify when the optimizer actually
	// transforms the program, retaining the original for the oracle and cache key.
	tOpt := time.Now()
	s := AcquireCompileScratch()
	optP, _ := vp.Program.optimizeCore(nil, s.OptNodes[:0])
	optVP := vp
	if !optP.Equal(&vp.Program) {
		var err error
		optVP, err = verifyCold(&optP)
		if err != nil {
			optVP = vp
		}
	}
	ReleaseCompileScratch(s)
	genNS := verifyNS + time.Since(tOpt).Nanoseconds()

	tEmit := time.Now()
	raw, noNullRaw, info, err := optVP.emitAndVerifyHost()
	if err != nil {
		emitNS := time.Since(tEmit).Nanoseconds()
		if err == ErrUnsupported {
			// Unsupported ISA / CPU feature / backend path: fail safe to verified interpreter.
			info.Native = false
			info.PrimaryKernel = KernelInterpreted
			info.ParamCount = vp.ParamCount
			return nil, &CompiledProgram{vp: vp, info: info, stats: compileStatsFromInfo(info, genNS, emitNS, false)}, nil
		}
		// Verifier failures are hard security errors, never silently ignored.
		return nil, nil, err
	}
	info.ParamCount = vp.ParamCount

	probeEntry := &execEntry{vp: optVP, origVP: vp, info: info}
	if err := probeEntry.mapCode(raw, noNullRaw, c.pageSize); err != nil {
		emitNS := time.Since(tEmit).Nanoseconds()
		// The OS denied an executable mapping. Keep the verified interpreter.
		fb := baseCompileInfo(vp)
		fb.SIMDRejectReason = "executable mmap denied; using interpreter"
		return nil, &CompiledProgram{vp: vp, info: fb, stats: compileStatsFromInfo(fb, genNS, emitNS, false)}, nil
	}
	probeEntry.refs.Store(1)
	probe := &CompiledProgram{entry: probeEntry, vp: optVP, info: info}
	// Self-check optimized native machine code directly against the UNOPTIMIZED oracle vp.
	if err := probe.VerifyAgainstOracleFast(vp); err != nil {
		emitNS := time.Since(tEmit).Nanoseconds()
		// Fail closed to pure-Go interpreter if oracle self-check detects any mismatch.
		probeEntry.dropRef()
		fb := baseCompileInfo(vp)
		fb.SIMDRejectReason = "oracle self-check mismatch; failed closed to interpreter"
		return nil, &CompiledProgram{vp: vp, info: fb, stats: compileStatsFromInfo(fb, genNS, emitNS, false)}, nil
	}
	emitNS := time.Since(tEmit).Nanoseconds()
	probeEntry.stats = compileStatsFromInfo(info, genNS, emitNS, false)
	return probeEntry, nil, nil
}

// Each emitter checks eligibility and verifies its own instruction stream.
// Only optional no-null variants can fall back to the verified scalar stream.
func (vp *VerifiedProgram) emitAndVerifyHost() ([]byte, []byte, CompileInfo, error) {
	info := baseCompileInfo(vp)
	switch runtime.GOARCH {
	// Route OpStrView16Cmp queries to scalar/multiagg/hash emitters (bypassing pure-numeric SIMD).
	case "arm64":
		if vp.Program.Sink == SinkHashGroupMultiAgg {
			_, raw, noNullRaw, err := vp.EmitARM64HashMultiAgg()
			info.Native = err == nil
			info.PrimaryKernel = KernelARM64Hash
			info.CodeBytes = len(raw)
			if len(noNullRaw) > 0 {
				info.FastKernel = KernelARM64Hash
				info.HasFastKernel = true
				info.NoNullCodeBytes = len(noNullRaw)
			}
			info.SIMDRejectReason = "grouped hash multi-agg uses dedicated scalar probe loop with PRFM lookahead"
			return raw, noNullRaw, info, err
		}
		if vp.Program.Sink == SinkGroupMultiAgg {
			_, raw, err := vp.EmitARM64GroupMultiAgg()
			info.Native = err == nil
			info.PrimaryKernel = KernelARM64MultiAgg
			info.CodeBytes = len(raw)
			info.SIMDRejectReason = "direct-indexed grouped multi-agg uses dedicated zero-hash loop"
			return raw, nil, info, err
		}
		if vp.Program.Sink == SinkHashGroupSum || vp.Program.Sink == SinkHashGroupMinMaxSumCount {
			_, raw, noNullRaw, err := vp.EmitARM64Hash()
			info.Native = err == nil
			info.PrimaryKernel = KernelARM64Hash
			info.CodeBytes = len(raw)
			if !vp.UsesStrView && vp.CompressedColMask == 0 && hostHasASIMD() && vp.UsesF64 {
				if _, f64NeonRaw, nerr := vp.EmitARM64F64MultiAggNEON(); nerr == nil {
					noNullRaw = f64NeonRaw
					info.HasFastKernel = true
					info.NoNullCodeBytes = len(f64NeonRaw)
					info.FastKernel = KernelARM64F64NEON
					info.VectorWidth = 2
					info.Unroll = 2
					return raw, noNullRaw, info, err
				}
			}
			if len(noNullRaw) > 0 {
				info.FastKernel = KernelARM64Hash
				info.HasFastKernel = true
				info.NoNullCodeBytes = len(noNullRaw)
			}
			info.SIMDRejectReason = "hash-group sink uses dedicated scalar probe loop"
			return raw, noNullRaw, info, err
		}
		if vp.Program.Sink == SinkMultiAgg {
			_, raw, noNullRaw, err := vp.EmitARM64MultiAgg()
			info.Native = err == nil
			info.PrimaryKernel = KernelARM64MultiAgg
			info.CodeBytes = len(raw)
			if !vp.UsesStrView && vp.CompressedColMask == 0 && hostHasASIMD() {
				if _, nullNeonRaw, nerr := vp.EmitARM64NEONNullable(); nerr == nil {
					raw = nullNeonRaw
					info.PrimaryKernel = KernelARM64NEONNullable
					info.CodeBytes = len(raw)
					info.VectorWidth = 2
					info.Unroll = 1
				}
			}
			if !vp.UsesStrView && vp.CompressedColMask == 0 && hostHasASIMD() && vp.UsesF64 {
				if _, f64NeonRaw, nerr := vp.EmitARM64F64MultiAggNEON(); nerr == nil {
					noNullRaw = f64NeonRaw
					info.HasFastKernel = true
					info.NoNullCodeBytes = len(f64NeonRaw)
					info.FastKernel = KernelARM64F64NEON
					info.VectorWidth = 2
					info.Unroll = 2
					return raw, noNullRaw, info, err
				}
			}
			if len(noNullRaw) > 0 {
				info.HasFastKernel = true
				info.NoNullCodeBytes = len(noNullRaw)
				if !vp.UsesStrView && hostHasASIMD() && vp.isNEONMultiAggEligible() {
					info.FastKernel = KernelARM64NEON
					info.VectorWidth = 2
					info.Unroll = 1
				} else {
					info.FastKernel = KernelARM64MultiAgg
					if !hostHasASIMD() {
						info.SIMDRejectReason = "CPU lacks ASIMD"
					} else {
						info.SIMDRejectReason = "multi-aggregate fusion uses scalar non-null loop (f64 or non-NEON op)"
					}
				}
			} else {
				info.SIMDRejectReason = "multi-aggregate fusion uses single-pass scalar loop"
			}
			return raw, noNullRaw, info, err
		}
		if vp.UsesF64 {
			if vp.ALPColMask != 0 {
				_, raw, err := vp.EmitARM64StarJoin()
				if err != nil {
					return nil, nil, info, err
				}
				info.Native = true
				info.PrimaryKernel = KernelARM64F64Scalar
				info.CodeBytes = len(raw)
				if !vp.UsesStrView && hostHasASIMD() {
					if _, neonRaw, nerr := vp.EmitARM64ALPNEON(); nerr == nil {
						info.FastKernel = KernelARM64F64NEON
						info.HasFastKernel = true
						info.NoNullCodeBytes = len(neonRaw)
						info.VectorWidth = 2
						info.Unroll = 1
						return raw, neonRaw, info, nil
					}
				}
				return raw, nil, info, nil
			}
			_, raw, err := vp.EmitARM64F64()
			if err != nil {
				return nil, nil, info, err
			}
			info.Native = true
			info.PrimaryKernel = KernelARM64F64Scalar
			info.CodeBytes = len(raw)
			if !vp.UsesStrView && vp.CompressedColMask == 0 && hostHasASIMD() {
				if _, neonRaw, nerr := vp.EmitARM64F64NEON(); nerr == nil {
					info.FastKernel = KernelARM64F64NEON
					info.HasFastKernel = true
					info.NoNullCodeBytes = len(neonRaw)
					info.VectorWidth = 2
					info.Unroll = 2
					return raw, neonRaw, info, nil
				} else {
					info.SIMDRejectReason = nerr.Error()
				}
			} else if vp.UsesStrView {
				info.SIMDRejectReason = "OpStrView16Cmp uses scalar German-string compare loop"
			} else {
				info.SIMDRejectReason = "CPU lacks ASIMD"
			}
			return raw, nil, info, nil
		}
		var raw []byte
		var err error
		if !vp.UsesStrView && vp.CompressedColMask != 0 && hostHasASIMD() {
			_, compRaw, cerr := vp.EmitARM64CompressedNEON()
			_, fastRaw, ferr := vp.EmitARM64CompressedNEONNoNull()
			if cerr == nil {
				raw = compRaw
				info.Native = true
				info.PrimaryKernel = KernelARM64NEONNullable
				info.FastKernel = KernelARM64NEON
				info.HasFastKernel = true
				info.CodeBytes = len(compRaw)
				info.VectorWidth = 2
				info.Unroll = 2
				if ferr == nil {
					info.NoNullCodeBytes = len(fastRaw)
					return raw, fastRaw, info, nil
				}
				info.NoNullCodeBytes = len(compRaw)
				return raw, compRaw, info, nil
			}
			if ferr == nil {
				// Nullable compressed NEON spilled, but no-null compressed NEON fits.
				_, raw, err = vp.EmitARM64()
				if err != nil {
					return nil, nil, info, err
				}
				info.Native = true
				info.PrimaryKernel = KernelARM64Scalar
				info.FastKernel = KernelARM64NEON
				info.HasFastKernel = true
				info.CodeBytes = len(raw)
				info.NoNullCodeBytes = len(fastRaw)
				info.VectorWidth = 2
				info.Unroll = 2
				return raw, fastRaw, info, nil
			}
		}
		if !vp.UsesStrView && vp.CompressedColMask == 0 && hostHasASIMD() {
			if _, nullNeonRaw, nerr := vp.EmitARM64NEONNullable(); nerr == nil {
				raw = nullNeonRaw
				info.Native = true
				info.PrimaryKernel = KernelARM64NEONNullable
				info.CodeBytes = len(raw)
				info.VectorWidth = 2
				info.Unroll = 1
			}
		}
		if raw == nil {
			_, raw, err = vp.EmitARM64()
			if err != nil {
				return nil, nil, info, err
			}
			info.Native = true
			info.PrimaryKernel = KernelARM64Scalar
			info.CodeBytes = len(raw)
		}
		if !vp.UsesStrView && vp.CompressedColMask == 0 && hostHasASIMD() {
			if _, neonRaw, nerr := vp.EmitARM64NEON(); nerr == nil {
				info.FastKernel = KernelARM64NEON
				info.HasFastKernel = true
				info.NoNullCodeBytes = len(neonRaw)
				info.VectorWidth = 2
				info.Unroll = 2
				return raw, neonRaw, info, nil
			} else {
				info.SIMDRejectReason = nerr.Error()
			}
		} else if vp.UsesStrView {
			info.SIMDRejectReason = "OpStrView16Cmp uses scalar German-string compare loop"
		} else {
			info.SIMDRejectReason = "CPU lacks ASIMD"
		}
		if !vp.UsesStrView {
			if _, noNullRaw, nerr := vp.EmitARM64NoNull(); nerr == nil {
				info.FastKernel = KernelARM64NoNull
				info.HasFastKernel = true
				info.NoNullCodeBytes = len(noNullRaw)
				return raw, noNullRaw, info, nil
			}
		}
		return raw, nil, info, nil
	case "amd64":
		if vp.Program.Sink == SinkHashGroupMultiAgg {
			if vp.UsesF64 && !hostHasAVX() {
				info.SIMDRejectReason = "CPU lacks AVX for VEX scalar float64"
				return nil, nil, info, ErrUnsupported
			}
			raw, err := vp.EmitAMD64HashMultiAgg()
			info.Native = err == nil
			info.PrimaryKernel = KernelAMD64Hash
			info.CodeBytes = len(raw)
			info.SIMDRejectReason = "grouped hash multi-agg uses dedicated scalar probe loop with PREFETCHT0"
			return raw, nil, info, err
		}
		if vp.Program.Sink == SinkGroupMultiAgg {
			if vp.UsesF64 && !hostHasAVX() {
				info.SIMDRejectReason = "CPU lacks AVX for VEX scalar float64"
				return nil, nil, info, ErrUnsupported
			}
			raw, err := vp.EmitAMD64GroupMultiAgg()
			info.Native = err == nil
			info.PrimaryKernel = KernelAMD64MultiAgg
			info.CodeBytes = len(raw)
			info.SIMDRejectReason = "direct-indexed grouped multi-agg uses dedicated zero-hash loop"
			return raw, nil, info, err
		}
		if vp.Program.Sink == SinkHashGroupSum || vp.Program.Sink == SinkHashGroupMinMaxSumCount {
			if vp.UsesF64 && !hostHasAVX() {
				info.SIMDRejectReason = "CPU lacks AVX for VEX scalar float64"
				return nil, nil, info, ErrUnsupported
			}
			raw, err := vp.EmitAMD64Hash()
			info.Native = err == nil
			info.PrimaryKernel = KernelAMD64Hash
			info.CodeBytes = len(raw)
			info.SIMDRejectReason = "hash-group sink uses dedicated scalar probe loop"
			return raw, nil, info, err
		}
		if vp.Program.Sink == SinkMultiAgg {
			if vp.UsesF64 && !hostHasAVX() {
				info.SIMDRejectReason = "CPU lacks AVX for VEX scalar float64"
				return nil, nil, info, ErrUnsupported
			}
			raw, err := vp.EmitAMD64MultiAgg()
			info.Native = err == nil
			info.PrimaryKernel = KernelAMD64MultiAgg
			info.CodeBytes = len(raw)
			if !vp.UsesStrView && hostHasAVX2() {
				if vp.UsesF64 {
					if avxRaw, aerr := vp.EmitAMD64F64MultiAggAVX2(); aerr == nil {
						info.FastKernel = KernelAMD64F64AVX2
						info.HasFastKernel = true
						info.NoNullCodeBytes = len(avxRaw)
						info.VectorWidth = 4
						info.Unroll = 1
						return raw, avxRaw, info, err
					} else {
						info.SIMDRejectReason = aerr.Error()
					}
				} else if avxRaw, aerr := vp.EmitAMD64MultiAggAVX2(); aerr == nil {
					info.FastKernel = KernelAMD64AVX2
					info.HasFastKernel = true
					info.NoNullCodeBytes = len(avxRaw)
					info.VectorWidth = 4
					info.Unroll = 1
					return raw, avxRaw, info, err
				} else {
					info.SIMDRejectReason = aerr.Error()
				}
			} else if vp.UsesStrView {
				info.SIMDRejectReason = "OpStrView16Cmp uses scalar German-string compare loop"
			} else {
				info.SIMDRejectReason = "CPU lacks AVX2"
			}
			return raw, nil, info, err
		}
		if vp.UsesF64 {
			if !hostHasAVX() {
				info.SIMDRejectReason = "CPU lacks AVX for VEX scalar float64"
				return nil, nil, info, ErrUnsupported
			}
			if vp.ALPColMask != 0 {
				raw, err := vp.EmitAMD64StarJoin()
				if err != nil {
					return nil, nil, info, err
				}
				info.Native = true
				info.PrimaryKernel = KernelAMD64F64Scalar
				info.CodeBytes = len(raw)
				if !vp.UsesStrView && hostHasAVX2() {
					if avxRaw, aerr := vp.EmitAMD64ALPAVX2(); aerr == nil {
						info.FastKernel = KernelAMD64F64AVX2
						info.HasFastKernel = true
						info.NoNullCodeBytes = len(avxRaw)
						info.VectorWidth = 4
						info.Unroll = 1
						return raw, avxRaw, info, nil
					}
				}
				return raw, nil, info, nil
			}
			raw, err := vp.EmitAMD64F64()
			if err != nil {
				return nil, nil, info, err
			}
			info.Native = true
			info.PrimaryKernel = KernelAMD64F64Scalar
			info.CodeBytes = len(raw)
			if !vp.UsesStrView && hostHasAVX512() {
				if avx512Raw, aerr := vp.EmitAMD64AVX512(); aerr == nil {
					info.FastKernel = KernelAMD64AVX512
					info.HasFastKernel = true
					info.NoNullCodeBytes = len(avx512Raw)
					info.VectorWidth = 8
					info.Unroll = 1
					return raw, avx512Raw, info, nil
				}
			}
			if !vp.UsesStrView && hostHasAVX2() {
				if avxRaw, aerr := vp.EmitAMD64F64AVX2(); aerr == nil {
					info.FastKernel = KernelAMD64F64AVX2
					info.HasFastKernel = true
					info.NoNullCodeBytes = len(avxRaw)
					info.VectorWidth = 4
					info.Unroll = 1
					return raw, avxRaw, info, nil
				} else {
					info.SIMDRejectReason = aerr.Error()
				}
			} else if vp.UsesStrView {
				info.SIMDRejectReason = "OpStrView16Cmp uses scalar German-string compare loop"
			} else {
				info.SIMDRejectReason = "CPU lacks AVX2"
			}
			return raw, nil, info, nil
		}
		var raw []byte
		var err error
		if !vp.UsesStrView && vp.CompressedColMask != 0 && hostHasAVX2() {
			compRaw, cerr := vp.EmitAMD64CompressedAVX2()
			fastRaw, ferr := vp.EmitAMD64CompressedAVX2NoNull()
			if cerr == nil {
				raw = compRaw
				info.Native = true
				info.PrimaryKernel = KernelAMD64AVX2Nullable
				info.FastKernel = KernelAMD64AVX2
				info.HasFastKernel = true
				info.CodeBytes = len(compRaw)
				if ferr == nil {
					info.NoNullCodeBytes = len(fastRaw)
					info.VectorWidth = 8
					info.Unroll = 1
					return raw, fastRaw, info, nil
				}
				info.NoNullCodeBytes = len(compRaw)
				info.VectorWidth = 4
				info.Unroll = 1
				return raw, compRaw, info, nil
			}
		}
		if !vp.UsesStrView && hostHasAVX2() {
			if avxNullRaw, aerr := vp.EmitAMD64AVX2Nullable(); aerr == nil {
				raw = avxNullRaw
				info.Native = true
				info.PrimaryKernel = KernelAMD64AVX2Nullable
				info.CodeBytes = len(raw)
				info.VectorWidth = 4
				info.Unroll = 1
			}
		}
		if raw == nil {
			raw, err = vp.EmitAMD64()
			if err != nil {
				return nil, nil, info, err
			}
			info.Native = true
			info.PrimaryKernel = KernelAMD64Scalar
			info.CodeBytes = len(raw)
		}
		if !vp.UsesStrView && hostHasAVX512() {
			if avx512Raw, aerr := vp.EmitAMD64AVX512(); aerr == nil {
				info.FastKernel = KernelAMD64AVX512
				info.HasFastKernel = true
				info.NoNullCodeBytes = len(avx512Raw)
				info.VectorWidth = 8
				info.Unroll = 1
				return raw, avx512Raw, info, nil
			}
		}
		if !vp.UsesStrView && hostHasAVX2() {
			if avxRaw, aerr := vp.EmitAMD64AVX2(); aerr == nil {
				info.FastKernel = KernelAMD64AVX2
				info.HasFastKernel = true
				info.NoNullCodeBytes = len(avxRaw)
				info.VectorWidth = 4
				info.Unroll = 1
				return raw, avxRaw, info, nil
			} else {
				info.SIMDRejectReason = aerr.Error()
			}
		} else if vp.UsesStrView {
			info.SIMDRejectReason = "OpStrView16Cmp uses scalar German-string compare loop"
		} else {
			info.SIMDRejectReason = "CPU lacks AVX2"
		}
		if !vp.UsesStrView {
			if noNullRaw, nerr := vp.EmitAMD64NoNull(); nerr == nil {
				info.FastKernel = KernelAMD64NoNull
				info.HasFastKernel = true
				info.NoNullCodeBytes = len(noNullRaw)
				return raw, noNullRaw, info, nil
			}
		}
		return raw, nil, info, nil
	default:
		return nil, nil, info, ErrUnsupported
	}
}

// CompilePacked builds, statically verifies, maps W^X, and oracle-self-checks
// a zero-decompression uint8/uint16 FOR/dictionary SIMD kernel.
func CompilePacked(q PackedQuery) (*CompiledPacked, error) {
	pl, err := buildPackedPlan(q)
	if err != nil {
		return nil, err
	}
	if pl.kind == packedAlwaysFalse {
		return &CompiledPacked{q: q, pl: pl}, nil
	}
	var raw []byte
	switch runtime.GOARCH {
	case "arm64":
		if !hostHasASIMD() {
			return &CompiledPacked{q: q, pl: pl}, nil
		}
		_, raw, err = EmitARM64Packed(pl)
	case "amd64":
		if hostHasAVX2() {
			raw, err = EmitAMD64Packed(pl)
		} else {
			return &CompiledPacked{q: q, pl: pl}, nil
		}
	default:
		return &CompiledPacked{q: q, pl: pl}, nil
	}
	if err != nil {
		return nil, err
	}
	cp := &CompiledPacked{q: q, pl: pl}
	if err := cp.mapCode(raw); err != nil {
		return cp, nil
	}
	cp.native = true
	if err := verifyPackedSelfCheck(q, cp.Eval); err != nil {
		cp.Release()
		return &CompiledPacked{q: q, pl: pl}, nil
	}
	cp.cleanup = runtime.AddCleanup(cp, (*execSlab).dropRef, cp.slab)
	return cp, nil
}

// CompileInt128 validates, emits, statically verifies, maps W^X, and oracle-
// self-checks a native 128-bit integer (DECIMAL(38,s) / UUID) kernel.
func CompileInt128(q Int128Query) (*CompiledInt128, error) {
	if err := ValidateInt128Query(q); err != nil {
		return nil, err
	}
	var raw []byte
	var err error
	switch runtime.GOARCH {
	case "arm64":
		_, raw, err = EmitARM64Int128(q)
	case "amd64":
		raw, err = EmitAMD64Int128(q)
	default:
		return &CompiledInt128{q: q}, nil
	}
	if err != nil {
		return nil, err
	}
	cp := &CompiledInt128{q: q}
	if err := cp.mapCode(raw); err != nil {
		return cp, nil
	}
	cp.native = true
	if err := verifyInt128SelfCheck(q, cp.Eval); err != nil {
		cp.Release()
		return &CompiledInt128{q: q}, nil
	}
	cp.cleanup = runtime.AddCleanup(cp, (*execSlab).dropRef, cp.slab)
	return cp, nil
}

// CompileStrView16 validates, emits, statically verifies, maps W^X, and oracle-
// self-checks a native 16-byte German-style string kernel.
func CompileStrView16(q StrView16Query) (*CompiledStrView16, error) {
	if err := ValidateStrView16Query(q); err != nil {
		return nil, err
	}
	var raw []byte
	var err error
	switch runtime.GOARCH {
	case "arm64":
		_, raw, err = EmitARM64StrView16(q)
	case "amd64":
		raw, err = EmitAMD64StrView16(q)
	default:
		return &CompiledStrView16{q: q}, nil
	}
	if err != nil {
		return nil, err
	}
	cp := &CompiledStrView16{q: q}
	if err := cp.mapCode(raw); err != nil {
		return cp, nil
	}
	cp.native = true
	if err := verifyStrView16SelfCheck(q, func(in *StrView16Input) (EvalResult, error) {
		var r EvalResult
		err := cp.Eval(in, &r)
		return r, err
	}); err != nil {
		cp.Release()
		return &CompiledStrView16{q: q}, nil
	}
	cp.cleanup = runtime.AddCleanup(cp, (*execSlab).dropRef, cp.slab)
	return cp, nil
}

// CompileBatch verifies and emits all cold programs in progs, packing their
// verified machine-code pairs (16-byte aligned) into a single shared W^X slab
// (RW -> RX flipped once on seal). Dramatically reduces executable page waste
// (15x-40x on 16 KiB Apple Silicon pages) and iTLB pressure for multi-query sets.
func (c *CodeCache) CompileBatch(progs ...*Program) ([]*CompiledProgram, error) {
	if len(progs) == 0 {
		return nil, nil
	}
	out := make([]*CompiledProgram, len(progs))
	type pendingItem struct {
		idx    int
		fp     uint64
		vp     *VerifiedProgram
		optVP  *VerifiedProgram
		info   CompileInfo
		genNS  int64
		emitNS int64
	}
	var pending []pendingItem
	var codeItems []batchCodeItem

	for i, p := range progs {
		if err := p.verify(nil, false); err != nil {
			if _, derr := VerifyIR(p); derr != nil {
				return nil, derr
			}
			return nil, err
		}
		fp := p.Fingerprint()
		sh := c.shardFor(fp)
		sh.mu.RLock()
		if sh.closed {
			sh.mu.RUnlock()
			for _, h := range out {
				if h != nil {
					h.Release()
				}
			}
			return nil, ErrCacheClosed
		}
		if e := sh.lookupLocked(fp, p); e != nil {
			e.accessed.Store(1)
			out[i] = e.newHandleHit()
			sh.mu.RUnlock()
			continue
		}
		sh.mu.RUnlock()

		tGen := time.Now()
		vp, err := verifyCold(p)
		if err != nil {
			for _, h := range out {
				if h != nil {
					h.Release()
				}
			}
			return nil, err
		}
		if isSpecializedFallback(vp) {
			genNS := time.Since(tGen).Nanoseconds()
			info := baseCompileInfo(vp)
			info.SIMDRejectReason = "specialized Wave C / TopK kernel (use dedicated native executor or interpreter)"
			out[i] = &CompiledProgram{vp: vp, info: info, stats: compileStatsFromInfo(info, genNS, 0, false)}
			continue
		}
		s := AcquireCompileScratch()
		optP, _ := vp.Program.optimizeCore(nil, s.OptNodes[:0])
		optVP := vp
		if !optP.Equal(&vp.Program) {
			if ovp, oerr := verifyCold(&optP); oerr == nil {
				optVP = ovp
			}
		}
		ReleaseCompileScratch(s)
		genNS := time.Since(tGen).Nanoseconds()

		tEmit := time.Now()
		raw, noNullRaw, info, err := optVP.emitAndVerifyHost()
		emitNS := time.Since(tEmit).Nanoseconds()
		if err != nil {
			if err == ErrUnsupported {
				info.Native = false
				info.PrimaryKernel = KernelInterpreted
				info.ParamCount = vp.ParamCount
				out[i] = &CompiledProgram{vp: vp, info: info, stats: compileStatsFromInfo(info, genNS, emitNS, false)}
				continue
			}
			for _, h := range out {
				if h != nil {
					h.Release()
				}
			}
			return nil, err
		}
		info.ParamCount = vp.ParamCount
		pending = append(pending, pendingItem{idx: i, fp: fp, vp: vp, optVP: optVP, info: info, genNS: genNS, emitNS: emitNS})
		codeItems = append(codeItems, batchCodeItem{code: raw, noNullCode: noNullRaw})
	}

	if len(pending) == 0 {
		return out, nil
	}
	mapped, err := mapWXBatch(codeItems, c.pageSize)
	if err != nil {
		// Fall back cleanly to individual Compile calls (or interpreter on mmap denial).
		for _, pi := range pending {
			cp, cerr := c.compileVerified(pi.vp)
			if cerr != nil {
				for _, h := range out {
					if h != nil {
						h.Release()
					}
				}
				return nil, cerr
			}
			out[pi.idx] = cp
		}
		return out, nil
	}

	for j, pi := range pending {
		mi := mapped[j]
		tChk := time.Now()
		entry := &execEntry{
			vp:            pi.optVP,
			origVP:        pi.vp,
			execMapping:   execMapping{slab: mi.slab, byteSize: mi.byteSize},
			codePtr:       mi.codePtr,
			codeNoNullPtr: mi.codeNoNullPtr,
			info:          pi.info,
		}
		entry.refs.Store(1)
		probe := &CompiledProgram{entry: entry, vp: pi.optVP, info: pi.info}
		if err := probe.VerifyAgainstOracleFast(pi.vp); err != nil {
			emitNS := pi.emitNS + time.Since(tChk).Nanoseconds()
			entry.dropRef()
			fb := baseCompileInfo(pi.vp)
			fb.SIMDRejectReason = "oracle self-check mismatch; failed closed to interpreter"
			out[pi.idx] = &CompiledProgram{vp: pi.vp, info: fb, stats: compileStatsFromInfo(fb, pi.genNS, emitNS, false)}
			continue
		}
		entry.stats = compileStatsFromInfo(pi.info, pi.genNS, pi.emitNS+time.Since(tChk).Nanoseconds(), false)

		sh := c.shardFor(pi.fp)
		sh.mu.Lock()
		if sh.closed {
			entry.dropRef()
			for k := j + 1; k < len(mapped); k++ {
				mapped[k].slab.dropRef()
			}
			sh.mu.Unlock()
			for _, h := range out {
				if h != nil {
					h.Release()
				}
			}
			return nil, ErrCacheClosed
		}
		if existing := sh.lookupLocked(pi.fp, &pi.vp.Program); existing != nil {
			entry.dropRef()
			existing.accessed.Store(1)
			out[pi.idx] = existing.newHandleHit()
			sh.mu.Unlock()
			continue
		}
		sh.evictForLocked(entry.size(), c.shardMaxByte)
		entry.accessed.Store(1)
		sh.insertLocked(pi.fp, entry)
		sh.used += entry.size()
		out[pi.idx] = entry.newHandle()
		sh.mu.Unlock()
	}
	return out, nil
}

// Place the optional second kernel on a 16-byte boundary and round the
// mapping up to a whole number of pages on both native platforms.
func codeLayout(code, noNullCode []byte, pageSize int) (noNullOff, total, allocLen int) {
	if pageSize <= 0 {
		pageSize = 4096
	}
	noNullOff = (len(code) + 15) &^ 15
	total = len(code)
	if len(noNullCode) > 0 {
		total = noNullOff + len(noNullCode)
	}
	allocLen = (total + pageSize - 1) &^ (pageSize - 1)
	return
}

// init verifies all shared native ABI struct offsets once across Unix and Windows.
func init() {
	var a batchArgs
	if unsafe.Offsetof(a.RowCount) != offRowCount ||
		unsafe.Offsetof(a.RowBase) != offRowBase ||
		unsafe.Offsetof(a.Cols) != offCols ||
		unsafe.Offsetof(a.ColNulls) != offColNulls ||
		unsafe.Offsetof(a.OutCount) != offOutCount ||
		unsafe.Offsetof(a.OutSum) != offOutSum ||
		unsafe.Offsetof(a.OutMin) != offOutMin ||
		unsafe.Offsetof(a.OutMax) != offOutMax ||
		unsafe.Offsetof(a.OutIndices) != offOutIndices ||
		unsafe.Offsetof(a.GroupSums) != offGroupSums ||
		unsafe.Offsetof(a.GroupCounts) != offGroupCounts ||
		unsafe.Offsetof(a.MaxGroups) != offMaxGroups ||
		unsafe.Offsetof(a.Spill) != offSpill ||
		unsafe.Offsetof(a.ColHasNull) != offColHasNull ||
		unsafe.Offsetof(a.HasMin) != offHasMin ||
		unsafe.Offsetof(a.GroupMins) != offGroupMins ||
		unsafe.Offsetof(a.GroupMaxs) != offGroupMaxs ||
		unsafe.Offsetof(a.BitsetPtr) != offBitsetPtr ||
		unsafe.Offsetof(a.BitsetBits) != offBitsetBits ||
		unsafe.Offsetof(a.F64Cols) != offF64Cols ||
		unsafe.Offsetof(a.HashKeysPtr) != offHashKeysPtr ||
		unsafe.Offsetof(a.HashSumsPtr) != offHashSumsPtr ||
		unsafe.Offsetof(a.HashCountsPtr) != offHashCountsPtr ||
		unsafe.Offsetof(a.HashCap) != offHashCap ||
		unsafe.Offsetof(a.HashOverflow) != offHashOverflow ||
		unsafe.Offsetof(a.OutI64Ptr) != offOutI64Ptr ||
		unsafe.Offsetof(a.OutF64Ptr) != offOutF64Ptr ||
		unsafe.Offsetof(a.OutNullsPtr) != offOutNullsPtr ||
		unsafe.Offsetof(a.OutBitmaskPtr) != offOutBitmaskPtr ||
		unsafe.Offsetof(a.BitsetSlotsPtr) != offBitsetSlotsPtr ||
		unsafe.Offsetof(a.BitsetSlotsBits) != offBitsetSlotsBits ||
		unsafe.Offsetof(a.Params) != offParams ||
		unsafe.Offsetof(a.HashGroups) != offHashGroups ||
		unsafe.Offsetof(a.HashTouchedPtr) != offHashTouchedPtr ||
		unsafe.Offsetof(a.HashTouchedLen) != offHashTouchedLen ||
		unsafe.Offsetof(a.HashTouchedCap) != offHashTouchedCap ||
		unsafe.Offsetof(a.HashMinsPtr) != offHashMinsPtr ||
		unsafe.Offsetof(a.HashMaxsPtr) != offHashMaxsPtr ||
		unsafe.Offsetof(a.MultiAggOutPtr) != offMultiAggOutPtr ||
		unsafe.Offsetof(a.HashKeys2Ptr) != offHashKeys2Ptr ||
		unsafe.Offsetof(a.HashAggValsPtr) != offHashAggValsPtr ||
		unsafe.Offsetof(a.HashAggCountsPtr) != offHashAggCountsPtr ||
		unsafe.Offsetof(a.CompressedCols) != offCompressedCols ||
		unsafe.Offsetof(a.ProbeKeysPtr) != offProbeKeysPtr ||
		unsafe.Offsetof(a.ProbeValsPtr) != offProbeValsPtr ||
		unsafe.Offsetof(a.ProbeOccupiedPtr) != offProbeOccupiedPtr ||
		unsafe.Offsetof(a.ProbeCap) != offProbeCap ||
		unsafe.Offsetof(a.ProbeSlotKeysPtr) != offProbeSlotKeysPtr ||
		unsafe.Offsetof(a.ProbeSlotValsPtr) != offProbeSlotValsPtr ||
		unsafe.Offsetof(a.ProbeSlotOccPtr) != offProbeSlotOccPtr ||
		unsafe.Offsetof(a.ProbeSlotCap) != offProbeSlotCap ||
		unsafe.Offsetof(a.BloomBlocksPtr) != offBloomBlocksPtr ||
		unsafe.Offsetof(a.BloomBlockMask) != offBloomBlockMask ||
		unsafe.Offsetof(a.ALPScale) != offALPScale ||
		unsafe.Offsetof(a.ALPExcBitmapPtr) != offALPExcBitmapPtr ||
		unsafe.Offsetof(a.ALPExcValsPtr) != offALPExcValsPtr ||
		unsafe.Offsetof(a.CompressedBase) != offCompressedBase ||
		unsafe.Offsetof(a.StrViewColsPtr) != offStrViewColsPtr ||
		unsafe.Offsetof(a.StrViewArenaPtr) != offStrViewArenaPtr ||
		unsafe.Offsetof(a.StrViewNullsPtr) != offStrViewNullsPtr ||
		unsafe.Offsetof(a.StrViewTargetPtr) != offStrViewTargetPtr ||
		unsafe.Offsetof(a.StrViewArenaLen) != offStrViewArenaLen ||
		unsafe.Offsetof(a.StrViewTargetLen) != offStrViewTargetLen ||
		unsafe.Offsetof(a.StrViewTargetPrefix) != offStrViewTargetPrefix ||
		unsafe.Offsetof(a.StrViewTargetTail) != offStrViewTargetTail ||
		unsafe.Offsetof(a.StrProbeKeysPtr) != offStrProbeKeysPtr ||
		unsafe.Offsetof(a.StrProbeArenaPtr) != offStrProbeArenaPtr ||
		unsafe.Offsetof(a.StrProbeOccPtr) != offStrProbeOccPtr ||
		unsafe.Offsetof(a.StrProbeCap) != offStrProbeCap ||
		unsafe.Offsetof(a.StrProbeArenaLen) != offStrProbeArenaLen ||
		unsafe.Offsetof(a.HashAggArgRowsPtr) != offHashAggArgRowsPtr ||
		unsafe.Offsetof(a.CompressLUTPtr) != offCompressLUTPtr ||
		unsafe.Sizeof(a) != batchArgsSize {
		panic("exprjit: batchArgs ABI offset mismatch")
	}
	var i128 int128Args
	if uint32(unsafe.Offsetof(i128.RowCount)) != offI128RowCount ||
		uint32(unsafe.Offsetof(i128.RowBase)) != offI128RowBase ||
		uint32(unsafe.Offsetof(i128.ColPtr)) != offI128ColPtr ||
		uint32(unsafe.Offsetof(i128.NullsPtr)) != offI128NullsPtr ||
		uint32(unsafe.Offsetof(i128.HasNull)) != offI128HasNull ||
		uint32(unsafe.Offsetof(i128.ParamALo)) != offI128ParamALo ||
		uint32(unsafe.Offsetof(i128.ParamAHi)) != offI128ParamAHi ||
		uint32(unsafe.Offsetof(i128.ParamBLo)) != offI128ParamBLo ||
		uint32(unsafe.Offsetof(i128.ParamBHi)) != offI128ParamBHi ||
		uint32(unsafe.Offsetof(i128.OutCount)) != offI128OutCount ||
		uint32(unsafe.Offsetof(i128.OutSumLo)) != offI128OutSumLo ||
		uint32(unsafe.Offsetof(i128.OutSumHi)) != offI128OutSumHi ||
		uint32(unsafe.Offsetof(i128.OutMinLo)) != offI128OutMinLo ||
		uint32(unsafe.Offsetof(i128.OutMinHi)) != offI128OutMinHi ||
		uint32(unsafe.Offsetof(i128.OutMaxLo)) != offI128OutMaxLo ||
		uint32(unsafe.Offsetof(i128.OutMaxHi)) != offI128OutMaxHi ||
		uint32(unsafe.Offsetof(i128.HasMin)) != offI128HasMin ||
		uint32(unsafe.Offsetof(i128.OutIndicesPtr)) != offI128OutIndicesPtr ||
		uint32(unsafe.Offsetof(i128.OutBitmaskPtr)) != offI128OutBitmaskPtr ||
		uint32(unsafe.Offsetof(i128.HashKeysPtr)) != offI128HashKeysPtr ||
		uint32(unsafe.Offsetof(i128.HashSumsPtr)) != offI128HashSumsPtr ||
		uint32(unsafe.Offsetof(i128.HashCountsPtr)) != offI128HashCountsPtr ||
		uint32(unsafe.Offsetof(i128.HashCap)) != offI128HashCap ||
		uint32(unsafe.Offsetof(i128.HashGroups)) != offI128HashGroups ||
		uint32(unsafe.Offsetof(i128.HashTouchedPtr)) != offI128HashTouchedPtr ||
		uint32(unsafe.Offsetof(i128.HashTouchedLen)) != offI128HashTouchedLen ||
		uint32(unsafe.Offsetof(i128.HashTouchedCap)) != offI128HashTouchedCap ||
		uint32(unsafe.Offsetof(i128.HashOverflow)) != offI128HashOverflow ||
		uint32(unsafe.Sizeof(i128)) != int128ArgsSize {
		panic("exprjit: int128Args ABI offset mismatch")
	}
	var s16 strView16Args
	if unsafe.Offsetof(s16.RowCount) != offStr16RowCount ||
		unsafe.Offsetof(s16.RowBase) != offStr16RowBase ||
		unsafe.Offsetof(s16.ColPtr) != offStr16ColPtr ||
		unsafe.Offsetof(s16.ArenaPtr) != offStr16ArenaPtr ||
		unsafe.Offsetof(s16.ArenaLen) != offStr16ArenaLen ||
		unsafe.Offsetof(s16.NullsPtr) != offStr16NullsPtr ||
		unsafe.Offsetof(s16.HasNull) != offStr16HasNull ||
		unsafe.Offsetof(s16.TargetPtr) != offStr16TargetPtr ||
		unsafe.Offsetof(s16.TargetLen) != offStr16TargetLen ||
		unsafe.Offsetof(s16.TargetPrefix) != offStr16TargetPrefix ||
		unsafe.Offsetof(s16.TargetTail) != offStr16TargetTail ||
		unsafe.Offsetof(s16.OutCount) != offStr16OutCount ||
		unsafe.Offsetof(s16.OutIndicesPtr) != offStr16OutIndicesPtr ||
		unsafe.Offsetof(s16.OutBitmaskPtr) != offStr16OutBitmaskPtr ||
		unsafe.Offsetof(s16.OOBFlag) != offStr16OOBFlag ||
		unsafe.Sizeof(s16) != strView16ArgsSize {
		panic("exprjit: strView16Args ABI offset mismatch")
	}
	var sv StringView16
	if unsafe.Sizeof(sv) != 16 || unsafe.Offsetof(sv.Len) != 0 || unsafe.Offsetof(sv.Prefix) != 4 || unsafe.Offsetof(sv.Tail) != 8 {
		panic("exprjit: StringView16 layout mismatch")
	}
	var iv Int128
	if unsafe.Sizeof(iv) != 16 || unsafe.Offsetof(iv.Lo) != 0 || unsafe.Offsetof(iv.Hi) != 8 {
		panic("exprjit: Int128 layout mismatch")
	}
	var wa wireArgs
	if unsafe.Offsetof(wa.RowCount) != offWireRowCount ||
		unsafe.Offsetof(wa.OutPtr) != offWireOutPtr ||
		unsafe.Offsetof(wa.OutCap) != offWireOutCap ||
		unsafe.Offsetof(wa.OutPos) != offWireOutPos ||
		unsafe.Offsetof(wa.ColCount) != offWireColCount ||
		unsafe.Offsetof(wa.SelIndicesPtr) != offWireSelIndicesPtr ||
		unsafe.Offsetof(wa.SelCount) != offWireSelCount ||
		unsafe.Offsetof(wa.OOBFlag) != offWireOOBFlag ||
		unsafe.Offsetof(wa.ColKinds) != offWireColKinds ||
		unsafe.Offsetof(wa.ColPtrs) != offWireColPtrs ||
		unsafe.Offsetof(wa.ColNullsPtrs) != offWireColNullsPtrs ||
		unsafe.Offsetof(wa.ColAuxPtrs) != offWireColAuxPtrs ||
		unsafe.Offsetof(wa.ColAuxLens) != offWireColAuxLens ||
		unsafe.Sizeof(wa) != wireArgsSize {
		panic("exprjit: wireArgs ABI offset mismatch")
	}
	compileWireBinaryHook = compileWireBinaryNative
}

func byteRangesOverlap(aPtr, aLen, bPtr, bLen uintptr) bool {
	if aLen == 0 || bLen == 0 {
		return false
	}
	if aPtr < bPtr {
		return bPtr-aPtr < aLen
	}
	return aPtr-bPtr < bLen
}

func wireArgsStrArenaOverlapsOut(specCopy []WireColSpec, wa *wireArgs) bool {
	if wa.OutCap == 0 {
		return false
	}
	for i := range specCopy {
		if specCopy[i].Kind == WireColStrView16 && wa.ColAuxLens[i] > 0 {
			if byteRangesOverlap(wa.OutPtr, uintptr(wa.OutCap), wa.ColAuxPtrs[i], uintptr(wa.ColAuxLens[i])) {
				return true
			}
		}
	}
	return false
}

func prepareWireBinaryArgs(specCopy []WireColSpec, in *WireBinaryInput, wa *wireArgs) error {
	needWords := (in.RowCount + 63) >> 6
	wa.RowCount = uint64(in.RowCount)
	wa.ColCount = uint64(len(specCopy))
	if len(in.Out) > 0 {
		wa.OutPtr = uintptr(unsafe.Pointer(&in.Out[0]))
		wa.OutCap = uint64(len(in.Out))
	}
	if len(in.SelIndices) > 0 {
		wa.SelIndicesPtr = uintptr(unsafe.Pointer(&in.SelIndices[0]))
		wa.SelCount = uint64(len(in.SelIndices))
	}
	for i, sp := range specCopy {
		c := sp.ColIdx
		wa.ColKinds[i] = uint64(sp.Kind)
		switch sp.Kind {
		case WireColInt64, WireColInt4, WireColInt2, WireColBool,
			WireColInt64Text, WireColBoolText, WireColTimestamp64:
			if len(in.Cols[c]) < in.RowCount {
				return ErrBounds
			}
			wa.ColPtrs[i] = uintptr(unsafe.Pointer(&in.Cols[c][0]))
		case WireColUUID16, WireColUUID16Biased:
			if len(in.Cols[c]) < in.RowCount || len(in.UUIDLoCols[c]) < in.RowCount {
				return ErrBounds
			}
			wa.ColPtrs[i] = uintptr(unsafe.Pointer(&in.Cols[c][0]))
			wa.ColAuxPtrs[i] = uintptr(unsafe.Pointer(&in.UUIDLoCols[c][0]))
		case WireColFloat64:
			if len(in.F64Cols[c]) < in.RowCount {
				return ErrBounds
			}
			wa.ColPtrs[i] = uintptr(unsafe.Pointer(&in.F64Cols[c][0]))
		case WireColStrView16:
			if len(in.StrCols[c]) < in.RowCount {
				return ErrBounds
			}
			wa.ColPtrs[i] = uintptr(unsafe.Pointer(&in.StrCols[c][0]))
			colArena := in.StrArenas[c]
			if len(colArena) == 0 {
				colArena = in.Arena
			}
			if len(colArena) > 0 {
				wa.ColAuxPtrs[i] = uintptr(unsafe.Pointer(&colArena[0]))
				wa.ColAuxLens[i] = uint64(len(colArena))
			}
		default:
			return ErrUnsupported
		}
		if len(in.ColNulls[c]) > 0 {
			if len(in.ColNulls[c]) < needWords {
				return ErrBounds
			}
			wa.ColNullsPtrs[i] = uintptr(unsafe.Pointer(&in.ColNulls[c][0]))
		}
	}
	return nil
}

func prepareStrView16Args(q StrView16Query, in *StrView16Input, res *EvalResult, args *strView16Args) {
	if q.Sink == SinkFilterBitmask {
		clear(in.OutBitmask[:(in.RowCount+63)>>6])
	}
	args.RowCount = uint64(in.RowCount)
	args.RowBase = uint64(in.RowBase)
	args.ColPtr = uintptr(unsafe.Pointer(&in.Col[0]))
	if len(in.Arena) > 0 {
		args.ArenaPtr = uintptr(unsafe.Pointer(&in.Arena[0]))
		args.ArenaLen = uint64(len(in.Arena))
	}
	if !in.ColNoNull && len(in.Nulls) > 0 && chunkHasAnyNull(in.Nulls, 0, in.RowCount) {
		args.NullsPtr = uintptr(unsafe.Pointer(&in.Nulls[0]))
		args.HasNull = 1
	}
	if len(in.Target) > 0 {
		args.TargetPtr = uintptr(unsafe.Pointer(&in.Target[0]))
		args.TargetLen = uint64(len(in.Target))
		pfx, tail := encodeStringView16PrefixTail(in.Target)
		args.TargetPrefix = uint64(pfx)
		args.TargetTail = tail
	}
	args.OutCount = res.Count
	if q.Sink == SinkFilterIndices && len(in.OutIndices) > 0 {
		args.OutIndicesPtr = uintptr(unsafe.Pointer(&in.OutIndices[0]))
	}
	if q.Sink == SinkFilterBitmask && len(in.OutBitmask) > 0 {
		args.OutBitmaskPtr = uintptr(unsafe.Pointer(&in.OutBitmask[0]))
	}
}

func evalExecEntry(entry *execEntry, in *EvalInput, res *EvalResult) error {
	if entry == nil || entry.vp == nil || res == nil {
		return ErrBounds
	}
	return evalNativeCore(entry, entry.vp, in, res)
}

// Eval executes cp in MorselRows chunks with adaptive per-sub-block NULL
// dispatch so Go safepoints and async preemption remain responsive.
// Performs 0 B/op and 0 allocs/op warm.
func (cp *CompiledProgram) Eval(in *EvalInput, res *EvalResult) error {
	if cp == nil || cp.vp == nil || res == nil {
		return ErrBounds
	}
	if cp.released.Load() {
		recordExecUseAfterClose()
		return ErrCacheClosed
	}
	if !cp.IsNative() {
		if err := cp.vp.CheckBounds(in); err != nil {
			return err
		}
		if cp.vp.Program.Sink == SinkTopKF64 {
			return cp.vp.Program.evalTopKF64Fast(in, res)
		}
		return EvalInterpreted(&cp.vp.Program, in, res)
	}
	err := evalNativeCore(cp.entry, cp.vp, in, res)
	runtime.KeepAlive(cp)
	return err
}

func evalNativeCore(entry *execEntry, vp *VerifiedProgram, in *EvalInput, res *EvalResult) error {
	if err := vp.CheckBounds(in); err != nil {
		return err
	}
	if in.RowCount == 0 {
		return nil
	}
	p := &vp.Program

	var args batchArgs
	var spill [MaxOps + spillScratchSlots]int64
	var aggSlots [MaxAggs]multiAggSlot
	args.OutCount = res.Count
	if p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64 {
		args.OutSum = int64(math.Float64bits(res.SumF64))
		args.OutMin = int64(math.Float64bits(res.MinF64))
		args.OutMax = int64(math.Float64bits(res.MaxF64))
	} else {
		args.OutSum = res.Sum
		args.OutMin = res.Min
		args.OutMax = res.Max
	}
	if res.HasMin {
		args.HasMin = 1
	}
	args.MaxGroups = uint64(p.MaxGroups)

	if vp.ParamMask != 0 {
		pm := vp.ParamMask
		for pm != 0 {
			s := bits.TrailingZeros16(pm)
			bit := uint16(1) << uint(s)
			pm &^= bit
			if (vp.F64ParamMask & bit) != 0 {
				args.Params[s] = math.Float64bits(in.ParamsF64[s])
			} else {
				args.Params[s] = uint64(in.ParamsI64[s])
			}
		}
	}

	if vp.UsesBitset && len(in.Bitset) > 0 {
		args.BitsetPtr = uintptr(unsafe.Pointer(&in.Bitset[0]))
		if in.BitsetBits > 0 {
			args.BitsetBits = in.BitsetBits
		} else {
			args.BitsetBits = uint64(len(in.Bitset)) * 64
		}
	}
	if vp.UsesProbe && len(in.ProbeKeys) > 0 {
		args.ProbeKeysPtr = uintptr(unsafe.Pointer(&in.ProbeKeys[0]))
		args.ProbeOccupiedPtr = uintptr(unsafe.Pointer(&in.ProbeOccupied[0]))
		if vp.UsesProbeVals && len(in.ProbeVals) > 0 {
			args.ProbeValsPtr = uintptr(unsafe.Pointer(&in.ProbeVals[0]))
		}
		args.ProbeCap = uint64(len(in.ProbeKeys))
	}
	if vp.ProbeSlotMask != 0 {
		for s := range MaxProbeTables {
			bit := uint8(1) << uint8(s)
			if (vp.ProbeSlotMask&bit) != 0 && len(in.ProbeSlotKeys[s]) > 0 {
				args.ProbeSlotKeysPtr[s] = uintptr(unsafe.Pointer(&in.ProbeSlotKeys[s][0]))
				args.ProbeSlotOccPtr[s] = uintptr(unsafe.Pointer(&in.ProbeSlotOccupied[s][0]))
				args.ProbeSlotCap[s] = uint64(len(in.ProbeSlotKeys[s]))
				if (vp.ProbeSlotValMask&bit) != 0 && len(in.ProbeSlotVals[s]) > 0 {
					args.ProbeSlotValsPtr[s] = uintptr(unsafe.Pointer(&in.ProbeSlotVals[s][0]))
				}
			}
		}
	}
	if vp.BloomSlotMask != 0 {
		for s := range MaxBlooms {
			if (vp.BloomSlotMask&(1<<uint8(s))) != 0 && len(in.BloomBlocks[s]) > 0 {
				args.BloomBlocksPtr[s] = uintptr(unsafe.Pointer(&in.BloomBlocks[s][0]))
				args.BloomBlockMask[s] = uint64(in.BloomBlockMask[s])
			}
		}
	}
	if vp.CompressedColMask != 0 {
		rem := vp.CompressedColMask
		for rem != 0 {
			c := bits.TrailingZeros32(rem)
			rem &^= uint32(1) << uint(c)
			args.CompressedBase[c] = in.CompressedBase[c]
		}
	}
	if vp.ALPColMask != 0 {
		rem := vp.ALPColMask
		for rem != 0 {
			c := bits.TrailingZeros32(rem)
			rem &^= uint32(1) << uint(c)
			args.ALPScale[c] = math.Float64bits(in.ALPScale[c])
		}
	}
	if vp.UsesStrView {
		if m := vp.StrViewColMask; m != 0 {
			for s := range MaxStrViewCols {
				if (m & (1 << uint8(s))) == 0 {
					continue
				}
				if len(in.StrViewArenas[s]) > 0 {
					args.StrViewArenaPtr[s] = uintptr(unsafe.Pointer(&in.StrViewArenas[s][0]))
					args.StrViewArenaLen[s] = uint64(len(in.StrViewArenas[s]))
				}
			}
		}
		if m := vp.StrViewTargetMask; m != 0 {
			for t := range MaxStrViewCols {
				if (m & (1 << uint8(t))) == 0 {
					continue
				}
				tgt := in.StrViewTargets[t]
				if len(tgt) > 0 {
					args.StrViewTargetPtr[t] = uintptr(unsafe.Pointer(&tgt[0]))
					args.StrViewTargetLen[t] = uint64(len(tgt))
					pfx, tail := encodeStringView16PrefixTail(tgt)
					args.StrViewTargetPrefix[t] = uint64(pfx)
					args.StrViewTargetTail[t] = tail
				}
			}
		}
	}
	if vp.StrProbeSlotMask != 0 {
		for s := range MaxStrProbeTables {
			if (vp.StrProbeSlotMask & (1 << uint8(s))) == 0 {
				continue
			}
			tbl := &in.StrProbeTables[s]
			if len(tbl.Keys) > 0 {
				args.StrProbeKeysPtr[s] = uintptr(unsafe.Pointer(&tbl.Keys[0]))
				args.StrProbeOccPtr[s] = uintptr(unsafe.Pointer(&tbl.Occupied[0]))
				args.StrProbeCap[s] = uint64(len(tbl.Keys))
			}
			if len(tbl.Arena) > 0 {
				args.StrProbeArenaPtr[s] = uintptr(unsafe.Pointer(&tbl.Arena[0]))
				args.StrProbeArenaLen[s] = uint64(len(tbl.Arena))
			}
		}
	}
	if vp.BitsetSlotMask != 0 {
		for s := range MaxBitsets {
			if (vp.BitsetSlotMask&(1<<uint8(s))) != 0 && len(in.Bitsets[s]) > 0 {
				args.BitsetSlotsPtr[s] = uintptr(unsafe.Pointer(&in.Bitsets[s][0]))
				if in.BitsetSlotsBits[s] > 0 {
					args.BitsetSlotsBits[s] = in.BitsetSlotsBits[s]
				} else {
					args.BitsetSlotsBits[s] = uint64(len(in.Bitsets[s])) * 64
				}
			}
		}
	}

	if p.Sink == SinkFilterIndices && len(in.OutIndices) > 0 {
		args.OutIndices = uintptr(unsafe.Pointer(&in.OutIndices[0]))
		args.CompressLUTPtr = uintptr(unsafe.Pointer(&compressLUT16[0][0]))
	}
	if (p.Sink == SinkGroupCodeSum || p.Sink == SinkGroupMinMaxSumCount || p.Sink == SinkGroupCodeSumF64) && len(in.GroupSums) > 0 {
		args.GroupSums = uintptr(unsafe.Pointer(&in.GroupSums[0]))
		args.GroupCounts = uintptr(unsafe.Pointer(&in.GroupCounts[0]))
	}
	if p.Sink == SinkGroupMinMaxSumCount && len(in.GroupMins) > 0 {
		args.GroupMins = uintptr(unsafe.Pointer(&in.GroupMins[0]))
		args.GroupMaxs = uintptr(unsafe.Pointer(&in.GroupMaxs[0]))
	}
	if (p.Sink == SinkHashGroupSum || p.Sink == SinkHashGroupMinMaxSumCount || p.Sink == SinkHashGroupMultiAgg) && len(in.HashKeys) > 0 {
		args.HashKeysPtr = uintptr(unsafe.Pointer(&in.HashKeys[0]))
		if p.HasGroupCol2 && len(in.HashKeys2) > 0 {
			args.HashKeys2Ptr = uintptr(unsafe.Pointer(&in.HashKeys2[0]))
		}
		if len(in.HashSums) > 0 {
			args.HashSumsPtr = uintptr(unsafe.Pointer(&in.HashSums[0]))
		}
		args.HashCountsPtr = uintptr(unsafe.Pointer(&in.HashCounts[0]))
		args.HashCap = uint64(len(in.HashKeys))
		args.HashGroups = res.HashGroups
		args.HashTouchedLen = res.HashTouchedLen
		if len(in.HashTouched) > 0 {
			args.HashTouchedPtr = uintptr(unsafe.Pointer(&in.HashTouched[0]))
			args.HashTouchedCap = uint64(len(in.HashTouched))
		}
		if p.Sink == SinkHashGroupMinMaxSumCount {
			args.HashMinsPtr = uintptr(unsafe.Pointer(&in.HashMins[0]))
			args.HashMaxsPtr = uintptr(unsafe.Pointer(&in.HashMaxs[0]))
		}
	}
	if p.Sink == SinkHashGroupMultiAgg || p.Sink == SinkGroupMultiAgg {
		for ai := range p.Aggs {
			if len(in.HashAggVals[ai]) > 0 {
				args.HashAggValsPtr[ai] = uintptr(unsafe.Pointer(&in.HashAggVals[ai][0]))
			}
			if len(in.HashAggCounts[ai]) > 0 {
				args.HashAggCountsPtr[ai] = uintptr(unsafe.Pointer(&in.HashAggCounts[ai][0]))
			}
			if len(in.HashAggArgRows[ai]) > 0 {
				args.HashAggArgRowsPtr[ai] = uintptr(unsafe.Pointer(&in.HashAggArgRows[ai][0]))
			}
		}
	}
	if res.HashOverflow {
		args.HashOverflow = 1
	}
	if p.Sink == SinkMultiAgg {
		for ai, a := range p.Aggs {
			ar := &res.AggResults[ai]
			aggSlots[ai].Count = ar.Count
			switch a.Op {
			case AggSumI64:
				aggSlots[ai].Val = uint64(ar.SumI64)
			case AggMinI64:
				aggSlots[ai].Val = uint64(ar.MinI64)
				if !ar.HasVal {
					aggSlots[ai].Count = 0
				}
			case AggMaxI64:
				aggSlots[ai].Val = uint64(ar.MaxI64)
				if !ar.HasVal {
					aggSlots[ai].Count = 0
				}
			case AggSumF64:
				aggSlots[ai].Val = math.Float64bits(ar.SumF64)
			case AggMinF64:
				aggSlots[ai].Val = math.Float64bits(ar.MinF64)
				if !ar.HasVal {
					aggSlots[ai].Count = 0
				}
			case AggMaxF64:
				aggSlots[ai].Val = math.Float64bits(ar.MaxF64)
				if !ar.HasVal {
					aggSlots[ai].Count = 0
				}
			}
		}
		args.MultiAggOutPtr = uintptr(unsafe.Pointer(&aggSlots[0]))
	}

	codePtr := entry.codePtr
	noNullPtr := entry.codeNoNullPtr
	// Branchless SinkFilterIndices writes outIndices[outCount] before incrementing;
	// fail safe to interpreter when res.Count + RowCount exceeds len(OutIndices).
	if p.Sink == SinkFilterIndices && (uint64(in.RowCount) > uint64(len(in.OutIndices)) || res.Count > uint64(len(in.OutIndices))-uint64(in.RowCount)) {
		return EvalInterpreted(p, in, res)
	}
	allowNoNull := noNullPtr != 0
	usedCol := vp.UsedCol
	f64Col := vp.F64ColMask
	compCol := vp.CompressedColMask
	alpCol := vp.ALPColMask
	compWidth := vp.CompressedColWidth
	noNullMask := in.ColNoNullMask
	total := in.RowCount

	runSpan := func(off, span int, colHasNull uint64, useNoNull bool) {
		args.RowCount = uint64(span)
		args.RowBase = uint64(in.RowBase + off)
		wordOff := off >> 6
		nWords := (span + 63) >> 6

		if p.Sink == SinkProjectI64 {
			args.OutI64Ptr = uintptr(unsafe.Pointer(&in.OutI64[off]))
		}
		if p.Sink == SinkProjectF64 {
			args.OutF64Ptr = uintptr(unsafe.Pointer(&in.OutF64[off]))
		}
		if (p.Sink == SinkProjectI64 || p.Sink == SinkProjectF64) && len(in.OutNulls) > 0 {
			clear(in.OutNulls[wordOff : wordOff+nWords])
			args.OutNullsPtr = uintptr(unsafe.Pointer(&in.OutNulls[wordOff]))
		} else {
			args.OutNullsPtr = 0
		}
		if p.Sink == SinkFilterBitmask {
			clear(in.OutBitmask[wordOff : wordOff+nWords])
			args.OutBitmaskPtr = uintptr(unsafe.Pointer(&in.OutBitmask[wordOff]))
		}

		rem := usedCol
		for rem != 0 {
			c := bits.TrailingZeros32(rem)
			bit := uint32(1) << uint(c)
			rem &^= bit
			if (f64Col & bit) != 0 {
				args.F64Cols[c] = uintptr(unsafe.Pointer(&in.F64Cols[c][off]))
			} else if (compCol & bit) != 0 {
				byteOff := (off * int(compWidth[c])) >> 3
				args.CompressedCols[c] = uintptr(unsafe.Pointer(&in.CompressedCols[c][byteOff]))
				if (alpCol & bit) != 0 {
					if len(in.ALPExcBitmap[c]) > 0 {
						args.ALPExcBitmapPtr[c] = uintptr(unsafe.Pointer(&in.ALPExcBitmap[c][wordOff]))
						args.ALPExcValsPtr[c] = uintptr(unsafe.Pointer(&in.ALPExcVals[c][off]))
					} else {
						args.ALPExcBitmapPtr[c] = 0
						args.ALPExcValsPtr[c] = 0
					}
				}
			} else {
				args.Cols[c] = uintptr(unsafe.Pointer(&in.Cols[c][off]))
			}
			if (colHasNull&uint64(bit)) != 0 && len(in.ColNulls[c]) > 0 {
				args.ColNulls[c] = uintptr(unsafe.Pointer(&in.ColNulls[c][wordOff]))
			} else {
				args.ColNulls[c] = 0
			}
		}
		if vp.UsesStrView {
			if m := vp.StrViewColMask; m != 0 {
				for s := range MaxStrViewCols {
					if (m & (1 << uint8(s))) == 0 {
						continue
					}
					args.StrViewColsPtr[s] = uintptr(unsafe.Pointer(&in.StrViewCols[s][off]))
					if len(in.StrViewNulls[s]) > 0 {
						args.StrViewNullsPtr[s] = uintptr(unsafe.Pointer(&in.StrViewNulls[s][wordOff]))
					} else {
						args.StrViewNullsPtr[s] = 0
					}
				}
			}
		}
		args.ColHasNull = colHasNull
		// Recompute stack-derived pointers immediately before entering NOSPLIT
		// callJITCode so a stack copy/shrink between morsels can never leave
		// stale uintptr values in args.
		args.Spill = uintptr(unsafe.Pointer(&spill[0]))
		if p.Sink == SinkMultiAgg {
			args.MultiAggOutPtr = uintptr(unsafe.Pointer(&aggSlots[0]))
		}
		if useNoNull && colHasNull == 0 {
			callJITCode(noNullPtr, unsafe.Pointer(&args))
		} else {
			callJITCode(codePtr, unsafe.Pointer(&args))
		}
	}

	// Execute in MorselRows (16,384) chunks so GC safepoints never stall.
	for off := 0; off < total; off += MorselRows {
		chunk := min(MorselRows, total-off)
		if !allowNoNull {
			var staticNull uint64
			rem := usedCol
			for rem != 0 {
				c := bits.TrailingZeros32(rem)
				bit := uint32(1) << uint(c)
				rem &^= bit
				if len(in.ColNulls[c]) > 0 && (noNullMask&bit) == 0 {
					staticNull |= uint64(bit)
				}
			}
			runSpan(off, chunk, staticNull, false)
			continue
		}

		morselNull := anyColHasNull(usedCol, noNullMask, &in.ColNulls, off, chunk)
		if morselNull == 0 {
			runSpan(off, chunk, 0, true)
			continue
		}
		if chunk < nullAdaptiveMinRow {
			runSpan(off, chunk, morselNull, false)
			continue
		}

		// Adaptive sub-block coalescing: consecutive clean 1024-row blocks run
		// together on NEON/AVX2; consecutive dirty blocks coalesce into one call.
		spanStart := off
		spanNull := anyColHasNull(usedCol, noNullMask, &in.ColNulls, off, min(nullSubBlockRows, chunk))
		for sub := off + nullSubBlockRows; sub < off+chunk; sub += nullSubBlockRows {
			subLen := min(nullSubBlockRows, off+chunk-sub)
			subNull := anyColHasNull(usedCol, noNullMask, &in.ColNulls, sub, subLen)
			if (spanNull == 0) == (subNull == 0) {
				spanNull |= subNull
				continue
			}
			runSpan(spanStart, sub-spanStart, spanNull, spanNull == 0)
			spanStart = sub
			spanNull = subNull
		}
		runSpan(spanStart, off+chunk-spanStart, spanNull, spanNull == 0)
	}

	res.Count = args.OutCount
	if p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64 {
		res.SumF64 = math.Float64frombits(uint64(args.OutSum))
		res.MinF64 = math.Float64frombits(uint64(args.OutMin))
		res.MaxF64 = math.Float64frombits(uint64(args.OutMax))
	} else {
		res.Sum = args.OutSum
		res.Min = args.OutMin
		res.Max = args.OutMax
	}
	res.HasMin = args.HasMin != 0
	res.HashOverflow = args.HashOverflow != 0
	res.HashGroups = args.HashGroups
	res.HashTouchedLen = args.HashTouchedLen
	if p.Sink == SinkMultiAgg {
		for ai, a := range p.Aggs {
			ar := &res.AggResults[ai]
			sl := aggSlots[ai]
			ar.Count = sl.Count
			switch a.Op {
			case AggSumI64:
				ar.SumI64 = int64(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggMinI64:
				ar.MinI64 = int64(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggMaxI64:
				ar.MaxI64 = int64(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggSumF64:
				ar.SumF64 = math.Float64frombits(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggMinF64:
				ar.MinF64 = math.Float64frombits(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggMaxF64:
				ar.MaxF64 = math.Float64frombits(sl.Val)
				ar.HasVal = sl.Count > 0
			}
		}
	}

	// Keep entry and all borrowed Go slices alive until after the final native call returns.
	runtime.KeepAlive(entry)
	runtime.KeepAlive(in)
	runtime.KeepAlive(&spill)
	runtime.KeepAlive(&aggSlots)
	runtime.KeepAlive(&args)
	return nil
}
