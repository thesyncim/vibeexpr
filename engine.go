package exprjit

import (
	"encoding/binary"
	"math"
	"sync"
	"sync/atomic"

	"github.com/cespare/xxhash/v2"
)

// EngineOptions configures a unified Engine instance.
type EngineOptions struct {
	// MaxCodeBytes bounds total executable W^X bytes retained by the engine's
	// CodeCache. Values <= 0 select DefaultCodeCacheBytes (4 MiB).
	MaxCodeBytes int
}

// EngineStats captures lock-free snapshot telemetry across expression and wire execution.
type EngineStats struct {
	Expr       InstantJITStats
	WireCached int
	WireHits   uint64
	WireMisses uint64
}

// Engine is the single, unified, concurrent-safe facade for verified native JIT
// expression evaluation, compilation, and PGv3 binary wire encoding.
//
// Owns one shared W^X CodeCache, one 3-tier InstantJITExecutor (StencilBank ->
// FastCompiler L1 -> CodeCache), and a fingerprint-cached map of compiled wire
// encoders so repeated schemas incur zero compilation or mmap syscalls.
type Engine struct {
	cache  *CodeCache
	exec   *InstantJITExecutor
	closed atomic.Bool

	wireMu     sync.RWMutex
	wireCache  map[uint64]*wireCacheEntry
	wireHits   atomic.Uint64
	wireMisses atomic.Uint64
}

type wireCacheEntry struct {
	specs []WireColSpec
	enc   *CompiledWireBinary
	next  *wireCacheEntry
}

// NewEngine constructs a ready-to-use verified JIT Engine.
func NewEngine(opts EngineOptions) (*Engine, error) {
	cache := NewCodeCache(opts.MaxCodeBytes)
	exec, err := NewInstantJITExecutor(cache)
	if err != nil {
		_ = cache.Close()
		return nil, err
	}
	return &Engine{
		cache:     cache,
		exec:      exec,
		wireCache: make(map[uint64]*wireCacheEntry),
	}, nil
}

// Eval evaluates p over in into res using the fastest verified W^X tier.
// Warm Tier-0/Tier-1 evaluations allocate 0 B/op.
func (e *Engine) Eval(p *Program, in *EvalInput, res *EvalResult) error {
	if e == nil || e.closed.Load() {
		return ErrCacheClosed
	}
	return e.exec.Eval(p, in, res)
}

// EvalWithTier executes p and returns the tier that served the evaluation:
// InstantTierStencil (0), InstantTierL1 (1), or InstantTierCompile (2).
func (e *Engine) EvalWithTier(p *Program, in *EvalInput, res *EvalResult) (uint8, error) {
	if e == nil || e.closed.Load() {
		return InstantTierCompile, ErrCacheClosed
	}
	return e.exec.EvalWithTier(p, in, res)
}

// MatchesStencil reports whether p matches a pre-verified Tier-0 stencil
// without compiling or mutating cache state.
func (e *Engine) MatchesStencil(p *Program) bool {
	if e == nil || p == nil || e.exec == nil || e.closed.Load() {
		return false
	}
	_, _, _, ok := e.exec.StencilBank().Match(p)
	return ok
}

// Cache returns the Engine's shared W^X CodeCache, or nil.
func (e *Engine) Cache() *CodeCache {
	if e == nil {
		return nil
	}
	return e.cache
}

// Compile verifies, optimizes, compiles, and caches p, returning a ref-counted
// CompiledProgram handle. Callers must call cp.Release() when finished.
func (e *Engine) Compile(p *Program) (*CompiledProgram, error) {
	if e == nil || e.closed.Load() {
		return nil, ErrCacheClosed
	}
	return e.cache.Compile(p)
}

// CompileWithStats compiles p through the Engine's shared CodeCache and returns
// PostgreSQL-style JIT timing and backend telemetry. On warm cache hits, GenNS
// and EmitNS are 0, CacheHit is true, and no clock syscall is performed.
func (e *Engine) CompileWithStats(p *Program) (*CompiledProgram, CompileStats, error) {
	if e == nil || e.closed.Load() {
		return nil, CompileStats{}, ErrCacheClosed
	}
	return e.cache.CompileWithStats(p)
}

func wireSpecsFingerprint(specs []WireColSpec) uint64 {
	var d xxhash.Digest
	d.Reset()
	var buf [8]byte
	binary.LittleEndian.PutUint32(buf[0:4], uint32(len(specs)))
	_, _ = d.Write(buf[:4])
	for _, s := range specs {
		buf[0] = byte(s.Kind)
		binary.LittleEndian.PutUint32(buf[4:8], uint32(s.ColIdx))
		_, _ = d.Write(buf[:8])
	}
	return d.Sum64()
}

func wireSpecsEqual(a, b []WireColSpec) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// CompileWire returns a cached, verified PGv3 binary DataRow encoder for specs.
// Repeated calls with identical schemas reuse the sealed native encoder with
// zero syscalls and 0 allocs/op. Returned encoders are owned by Engine and
// closed by Engine.Close.
func (e *Engine) CompileWire(specs []WireColSpec) (*CompiledWireBinary, error) {
	if e == nil || e.closed.Load() {
		return nil, ErrCacheClosed
	}
	if len(specs) == 0 || len(specs) > math.MaxUint16 {
		return nil, ErrInvalidIR
	}
	fp := wireSpecsFingerprint(specs)

	e.wireMu.RLock()
	for cur := e.wireCache[fp]; cur != nil; cur = cur.next {
		if wireSpecsEqual(cur.specs, specs) {
			enc := cur.enc
			e.wireMu.RUnlock()
			e.wireHits.Add(1)
			return enc, nil
		}
	}
	e.wireMu.RUnlock()

	if _, err := validateWireBinarySpecs(specs); err != nil {
		return nil, err
	}

	e.wireMu.Lock()
	defer e.wireMu.Unlock()
	if e.closed.Load() {
		return nil, ErrCacheClosed
	}
	for cur := e.wireCache[fp]; cur != nil; cur = cur.next {
		if wireSpecsEqual(cur.specs, specs) {
			e.wireHits.Add(1)
			return cur.enc, nil
		}
	}
	enc, err := CompileWireBinary(specs)
	if err != nil {
		return nil, err
	}
	cp := append([]WireColSpec(nil), specs...)
	e.wireCache[fp] = &wireCacheEntry{
		specs: cp,
		enc:   enc,
		next:  e.wireCache[fp],
	}
	e.wireMisses.Add(1)
	return enc, nil
}

// Stats returns a snapshot of expression and wire-encoder telemetry.
func (e *Engine) Stats() EngineStats {
	if e == nil {
		return EngineStats{}
	}
	e.wireMu.RLock()
	cached := 0
	for _, head := range e.wireCache {
		for cur := head; cur != nil; cur = cur.next {
			cached++
		}
	}
	e.wireMu.RUnlock()
	return EngineStats{
		Expr:       e.exec.Stats(),
		WireCached: cached,
		WireHits:   e.wireHits.Load(),
		WireMisses: e.wireMisses.Load(),
	}
}

// Close releases all cached wire encoders, Tier-0/Tier-1 executors, and W^X slabs.
// Safe to call on nil or multiple times.
func (e *Engine) Close() error {
	if e == nil || !e.closed.CompareAndSwap(false, true) {
		return nil
	}
	var firstErr error
	e.wireMu.Lock()
	for fp, head := range e.wireCache {
		for cur := head; cur != nil; cur = cur.next {
			if err := cur.enc.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
		delete(e.wireCache, fp)
	}
	e.wireMu.Unlock()
	if e.exec != nil {
		if err := e.exec.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if e.cache != nil {
		if err := e.cache.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}
