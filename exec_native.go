//go:build !nojit && (arm64 || amd64) && (unix || windows)

package exprjit

import (
	"runtime"
	"sync"
	"sync/atomic"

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
	cleanup  runtime.Cleanup
	released atomic.Bool
}

// Release drops this handle's reference to the backing executable mapping.
// Safe to call multiple times; a runtime.AddCleanup hook also guards against omitted calls.
func (cp *CompiledProgram) Release() {
	if cp != nil && cp.released.CompareAndSwap(false, true) {
		cp.cleanup.Stop()
		cp.entry.dropRef()
	}
}

func (e *execEntry) newHandleOwned() *CompiledProgram {
	cp := &CompiledProgram{entry: e, vp: e.vp, info: e.info}
	cp.cleanup = runtime.AddCleanup(cp, (*execEntry).dropRef, e)
	return cp
}

func (e *execEntry) newHandle() *CompiledProgram {
	e.refs.Add(1)
	return e.newHandleOwned()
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
			cp := e.newHandle()
			sh.mu.RUnlock()
			return cp, nil
		}
		sh.mu.RUnlock()
	}

	vp, err := verifyCold(p)
	if err != nil {
		return nil, err
	}
	return c.compileVerified(vp)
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
		cp := e.newHandle()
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
			return w.entry.newHandleOwned(), nil
		}
		return w.cp, nil
	}
	w := compileWaitPool.Get()
	w.prog = vp.Program
	sh.addInflightLocked(fp, w)
	sh.mu.Unlock()

	entry, fallbackCP, err := c.buildEntry(vp)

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
		cp := existing.newHandle()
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

func (c *CodeCache) buildEntry(vp *VerifiedProgram) (*execEntry, *CompiledProgram, error) {
	if vp.Program.Sink == SinkTopKF64 || vp.Program.Sink == SinkTopKI64 || vp.Program.Sink == SinkRadixPartition ||
		vp.FSSTColMask != 0 || vp.JSONBColMask != 0 || vp.RLEColMask != 0 || vp.ByteSliceColMask != 0 {
		info := baseCompileInfo(vp)
		info.SIMDRejectReason = "specialized Wave C / TopK kernel (use dedicated native executor or interpreter)"
		return nil, &CompiledProgram{vp: vp, info: info}, nil
	}

	// The input is already verified. Only re-verify when the optimizer actually
	// transforms the program, retaining the original for the oracle and cache key.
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

	raw, noNullRaw, info, err := optVP.emitAndVerifyHost()
	if err != nil {
		if err == ErrUnsupported {
			// Unsupported ISA / CPU feature / backend path: fail safe to verified interpreter.
			info.Native = false
			info.PrimaryKernel = KernelInterpreted
			info.ParamCount = vp.ParamCount
			return nil, &CompiledProgram{vp: vp, info: info}, nil
		}
		// Verifier failures are hard security errors, never silently ignored.
		return nil, nil, err
	}
	info.ParamCount = vp.ParamCount

	probeEntry := &execEntry{vp: optVP, origVP: vp, info: info}
	if err := probeEntry.mapCode(raw, noNullRaw, c.pageSize); err != nil {
		// The OS denied an executable mapping. Keep the verified interpreter.
		fb := baseCompileInfo(vp)
		fb.SIMDRejectReason = "executable mmap denied; using interpreter"
		return nil, &CompiledProgram{vp: vp, info: fb}, nil
	}
	probeEntry.refs.Store(1)
	probe := &CompiledProgram{entry: probeEntry, vp: optVP, info: info}
	// Self-check optimized native machine code directly against the UNOPTIMIZED oracle vp.
	if err := probe.VerifyAgainstOracleFast(vp); err != nil {
		// Fail closed to pure-Go interpreter if oracle self-check detects any mismatch.
		probeEntry.dropRef()
		fb := baseCompileInfo(vp)
		fb.SIMDRejectReason = "oracle self-check mismatch; failed closed to interpreter"
		return nil, &CompiledProgram{vp: vp, info: fb}, nil
	}
	return probeEntry, nil, nil
}

// Each emitter checks eligibility and verifies its own instruction stream.
// Only optional no-null variants can fall back to the verified scalar stream.
func (vp *VerifiedProgram) emitAndVerifyHost() ([]byte, []byte, CompileInfo, error) {
	info := baseCompileInfo(vp)
	switch runtime.GOARCH {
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
			if hostHasASIMD() && vp.UsesF64 {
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
			if hostHasASIMD() {
				if _, nullNeonRaw, nerr := vp.EmitARM64NEONNullable(); nerr == nil {
					raw = nullNeonRaw
					info.PrimaryKernel = KernelARM64NEONNullable
					info.CodeBytes = len(raw)
					info.VectorWidth = 2
					info.Unroll = 1
				}
			}
			if hostHasASIMD() && vp.UsesF64 {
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
				if hostHasASIMD() && vp.isNEONMultiAggEligible() {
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
				if hostHasASIMD() {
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
			if hostHasASIMD() {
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
			} else {
				info.SIMDRejectReason = "CPU lacks ASIMD"
			}
			return raw, nil, info, nil
		}
		var raw []byte
		var err error
		if vp.CompressedColMask != 0 && hostHasASIMD() {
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
		if hostHasASIMD() {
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
		if hostHasASIMD() {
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
		} else {
			info.SIMDRejectReason = "CPU lacks ASIMD"
		}
		if _, noNullRaw, nerr := vp.EmitARM64NoNull(); nerr == nil {
			info.FastKernel = KernelARM64NoNull
			info.HasFastKernel = true
			info.NoNullCodeBytes = len(noNullRaw)
			return raw, noNullRaw, info, nil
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
			if hostHasAVX2() {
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
				if hostHasAVX2() {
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
			if hostHasAVX2() {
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
			} else {
				info.SIMDRejectReason = "CPU lacks AVX2"
			}
			return raw, nil, info, nil
		}
		var raw []byte
		var err error
		if vp.CompressedColMask != 0 && hostHasAVX2() {
			if compRaw, cerr := vp.EmitAMD64CompressedAVX2(); cerr == nil {
				raw = compRaw
				info.Native = true
				info.PrimaryKernel = KernelAMD64AVX2Nullable
				info.FastKernel = KernelAMD64AVX2
				info.HasFastKernel = true
				info.CodeBytes = len(compRaw)
				info.NoNullCodeBytes = len(compRaw)
				info.VectorWidth = 4
				info.Unroll = 1
				return raw, compRaw, info, nil
			}
		}
		if hostHasAVX2() {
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
		if hostHasAVX2() {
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
		} else {
			info.SIMDRejectReason = "CPU lacks AVX2"
		}
		if noNullRaw, nerr := vp.EmitAMD64NoNull(); nerr == nil {
			info.FastKernel = KernelAMD64NoNull
			info.HasFastKernel = true
			info.NoNullCodeBytes = len(noNullRaw)
			return raw, noNullRaw, info, nil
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
		idx   int
		fp    uint64
		vp    *VerifiedProgram
		optVP *VerifiedProgram
		info  CompileInfo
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
			out[i] = e.newHandle()
			sh.mu.RUnlock()
			continue
		}
		sh.mu.RUnlock()

		vp, err := verifyCold(p)
		if err != nil {
			for _, h := range out {
				if h != nil {
					h.Release()
				}
			}
			return nil, err
		}
		if vp.Program.Sink == SinkTopKF64 {
			info := baseCompileInfo(vp)
			info.SIMDRejectReason = "TopKF64 uses specialized pure-Go heap kernel"
			out[i] = &CompiledProgram{vp: vp, info: info}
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
		raw, noNullRaw, info, err := optVP.emitAndVerifyHost()
		if err != nil {
			if err == ErrUnsupported {
				out[i] = &CompiledProgram{vp: vp, info: info}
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
		pending = append(pending, pendingItem{idx: i, fp: fp, vp: vp, optVP: optVP, info: info})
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
			entry.dropRef()
			fb := baseCompileInfo(pi.vp)
			fb.SIMDRejectReason = "oracle self-check mismatch; failed closed to interpreter"
			out[pi.idx] = &CompiledProgram{vp: pi.vp, info: fb}
			continue
		}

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
			out[pi.idx] = existing.newHandle()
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
