//go:build !nojit && (arm64 || amd64) && (unix || windows)

package exprjit

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// NativeJITSupported reports whether native W^X execution is compiled in.
func NativeJITSupported() bool { return true }

const codeCacheShards = 16

type execEntry struct {
	vp *VerifiedProgram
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
	released atomic.Bool
}

// Release drops this handle's reference to the backing executable mapping.
// Safe to call multiple times; a finalizer also guards against omitted calls.
func (cp *CompiledProgram) Release() {
	if cp != nil && cp.released.CompareAndSwap(false, true) {
		runtime.SetFinalizer(cp, nil)
		cp.entry.dropRef()
	}
}

func (e *execEntry) newHandleOwned() *CompiledProgram {
	cp := &CompiledProgram{entry: e, vp: e.vp, info: e.info}
	runtime.SetFinalizer(cp, (*CompiledProgram).Release)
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
	done    chan struct{}
	waiters int64
	entry   *execEntry
	cp      *CompiledProgram // non-nil only on non-cached fallback/error-free return
	err     error
}

type codeCacheShard struct {
	mu       sync.RWMutex
	entries  []execCacheSlot
	count    int
	used     int
	hand     int // CLOCK eviction hand
	closed   bool
	inflight map[uint64]*compileWait
}

func mixExecFP(k uint64) uint64 {
	k ^= k >> 33
	k *= 0xff51afd7ed558ccd
	k ^= k >> 33
	k *= 0xc4ceb9fe1a85ec53
	return k ^ (k >> 33)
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

func (s *codeCacheShard) lookupLocked(key uint64) *execEntry {
	if s.count == 0 {
		return nil
	}
	mask := uint64(len(s.entries) - 1)
	i := mixExecFP(key) & mask
	for {
		sl := s.entries[i]
		if sl.entry == nil {
			return nil
		}
		if sl.key == key {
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
		if sl.key == key {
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
	if p == nil || res == nil {
		return ErrBounds
	}
	if err := p.verify(nil, false); err != nil {
		_, derr := VerifyIR(p)
		if derr != nil {
			return derr
		}
		return err
	}
	fp := p.Fingerprint()
	sh := c.shardFor(fp)
	sh.mu.RLock()
	if sh.closed {
		sh.mu.RUnlock()
		return ErrCacheClosed
	}
	if e := sh.lookupLocked(fp); e != nil {
		e.refs.Add(1)
		e.accessed.Store(1)
		sh.mu.RUnlock()
		err := evalExecEntry(e, in, res)
		e.dropRef()
		return err
	}
	sh.mu.RUnlock()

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
	if e := sh.lookupLocked(vp.FP); e != nil {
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
	if err := p.verify(nil, false); err != nil {
		// Re-run detailed verification to return the exact diagnostic error.
		_, derr := VerifyIR(p)
		if derr != nil {
			return nil, derr
		}
		return nil, err
	}
	fp := p.Fingerprint()
	sh := c.shardFor(fp)
	sh.mu.RLock()
	if sh.closed {
		sh.mu.RUnlock()
		return nil, ErrCacheClosed
	}
	if e := sh.lookupLocked(fp); e != nil {
		e.accessed.Store(1)
		cp := e.newHandle()
		sh.mu.RUnlock()
		return cp, nil
	}
	sh.mu.RUnlock()

	vp, err := VerifyIR(p)
	if err != nil {
		return nil, err
	}
	return c.compileVerified(vp)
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
	if e := sh.lookupLocked(fp); e != nil {
		e.accessed.Store(1)
		cp := e.newHandle()
		sh.mu.Unlock()
		return cp, nil
	}
	if w := sh.inflight[fp]; w != nil {
		w.waiters++
		sh.mu.Unlock()
		<-w.done
		if w.err != nil {
			return nil, w.err
		}
		if w.entry != nil {
			w.entry.accessed.Store(1)
			return w.entry.newHandleOwned(), nil
		}
		return w.cp, nil
	}
	w := &compileWait{done: make(chan struct{})}
	if sh.inflight == nil {
		sh.inflight = make(map[uint64]*compileWait)
	}
	sh.inflight[fp] = w
	sh.mu.Unlock()

	entry, fallbackCP, err := c.buildEntry(vp)

	sh.mu.Lock()
	delete(sh.inflight, fp)
	if err != nil {
		w.err = err
		close(w.done)
		sh.mu.Unlock()
		return nil, err
	}
	if entry == nil {
		w.cp = fallbackCP
		close(w.done)
		sh.mu.Unlock()
		return fallbackCP, nil
	}
	if sh.closed {
		entry.dropRef()
		w.err = ErrCacheClosed
		close(w.done)
		sh.mu.Unlock()
		return nil, ErrCacheClosed
	}
	if existing := sh.lookupLocked(fp); existing != nil {
		entry.dropRef()
		existing.accessed.Store(1)
		cp := existing.newHandle()
		if w.waiters > 0 {
			existing.refs.Add(w.waiters)
		}
		w.entry = existing
		close(w.done)
		sh.mu.Unlock()
		return cp, nil
	}

	// Approximate CLOCK eviction bounded by shardMaxByte.
	needed := entry.size()
	for sh.used+needed > c.shardMaxByte && sh.count > 0 && len(sh.entries) > 0 {
		victimIdx := -1
		n := len(sh.entries)
		for steps := 0; steps < n*2; steps++ {
			idx := sh.hand % n
			sh.hand = (idx + 1) % n
			e := sh.entries[idx].entry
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
		v := sh.entries[victimIdx].entry
		sh.used -= v.size()
		sh.deleteSlotLocked(uint64(victimIdx))
		v.dropRef()
	}

	entry.accessed.Store(1)
	sh.insertLocked(fp, entry)
	sh.used += needed
	cp := entry.newHandle()
	if w.waiters > 0 {
		entry.refs.Add(w.waiters)
	}
	w.entry = entry
	close(w.done)
	sh.mu.Unlock()
	return cp, nil
}

func (c *CodeCache) buildEntry(vp *VerifiedProgram) (*execEntry, *CompiledProgram, error) {
	if vp.Program.Sink == SinkTopKF64 {
		info := baseCompileInfo(vp)
		info.SIMDRejectReason = "TopKF64 uses specialized pure-Go heap kernel"
		return nil, &CompiledProgram{vp: vp, info: info}, nil
	}

	// The input is already verified. Verify the optimized copy independently
	// before emitting code, retaining the original for the oracle and cache key.
	var nodes [MaxOps]Node
	optP, _ := vp.Program.optimizeCore(nil, nodes[:0])
	optVP, err := VerifyIR(&optP)
	if err != nil {
		optVP = vp
	}

	raw, noNullRaw, info, err := optVP.emitAndVerifyHost()
	if err != nil {
		// Verifier failures are hard security errors, never silently ignored.
		return nil, nil, err
	}
	info.ParamCount = vp.ParamCount

	probeEntry := &execEntry{vp: optVP, info: info}
	if err := probeEntry.mapCode(raw, noNullRaw, c.pageSize); err != nil {
		// The OS denied an executable mapping. Keep the verified interpreter.
		fb := baseCompileInfo(vp)
		fb.SIMDRejectReason = "executable mmap denied; using interpreter"
		return nil, &CompiledProgram{vp: vp, info: fb}, nil
	}
	probeEntry.refs.Store(1)
	probe := &CompiledProgram{entry: probeEntry, vp: optVP, info: info}
	// Self-check optimized native machine code directly against the UNOPTIMIZED oracle vp.
	if err := probe.VerifyAgainstOracle(vp); err != nil {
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
		if vp.Program.Sink == SinkHashGroupSum || vp.Program.Sink == SinkHashGroupMinMaxSumCount {
			if vp.Program.HasGroupCol2 {
				info.SIMDRejectReason = "composite 2-column hash group uses interpreter until Phase 2 backends land"
				return nil, nil, info, ErrUnsupported
			}
			_, raw, noNullRaw, err := vp.EmitARM64Hash()
			info.Native = err == nil
			info.PrimaryKernel = KernelARM64Hash
			info.CodeBytes = len(raw)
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
			if len(noNullRaw) > 0 {
				info.HasFastKernel = true
				info.NoNullCodeBytes = len(noNullRaw)
				if vp.isNEONMultiAggEligible() {
					info.FastKernel = KernelARM64NEON
					info.VectorWidth = 2
					info.Unroll = 1
				} else {
					info.FastKernel = KernelARM64MultiAgg
					info.SIMDRejectReason = "multi-aggregate fusion uses scalar non-null loop (f64 or non-NEON op)"
				}
			} else {
				info.SIMDRejectReason = "multi-aggregate fusion uses single-pass scalar loop"
			}
			return raw, noNullRaw, info, err
		}
		if vp.UsesF64 {
			_, raw, err := vp.EmitARM64F64()
			if err != nil {
				return nil, nil, info, err
			}
			info.Native = true
			info.PrimaryKernel = KernelARM64F64Scalar
			info.CodeBytes = len(raw)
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
			return raw, nil, info, nil
		}
		_, raw, err := vp.EmitARM64()
		if err != nil {
			return nil, nil, info, err
		}
		info.Native = true
		info.PrimaryKernel = KernelARM64Scalar
		info.CodeBytes = len(raw)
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
		if _, noNullRaw, nerr := vp.EmitARM64NoNull(); nerr == nil {
			info.FastKernel = KernelARM64NoNull
			info.HasFastKernel = true
			info.NoNullCodeBytes = len(noNullRaw)
			return raw, noNullRaw, info, nil
		}
		return raw, nil, info, nil
	case "amd64":
		if vp.Program.Sink == SinkHashGroupSum || vp.Program.Sink == SinkHashGroupMinMaxSumCount {
			raw, err := vp.EmitAMD64Hash()
			info.Native = err == nil
			info.PrimaryKernel = KernelAMD64Hash
			info.CodeBytes = len(raw)
			info.SIMDRejectReason = "hash-group sink uses dedicated scalar probe loop"
			return raw, nil, info, err
		}
		if vp.Program.Sink == SinkMultiAgg {
			raw, err := vp.EmitAMD64MultiAgg()
			info.Native = err == nil
			info.PrimaryKernel = KernelAMD64MultiAgg
			info.CodeBytes = len(raw)
			info.SIMDRejectReason = "multi-aggregate fusion uses single-pass scalar loop"
			return raw, nil, info, err
		}
		if vp.UsesF64 {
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
		raw, err := vp.EmitAMD64()
		if err != nil {
			return nil, nil, info, err
		}
		info.Native = true
		info.PrimaryKernel = KernelAMD64Scalar
		info.CodeBytes = len(raw)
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
	runtime.SetFinalizer(cp, (*CompiledPacked).Release)
	return cp, nil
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
