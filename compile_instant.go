package exprjit

import "sync/atomic"

// Execution tiers reported by InstantJITExecutor.EvalWithTier.
const (
	InstantTierStencil uint8 = 0 // Pre-verified single-slab StencilBank (~19 ns, 0 allocs)
	InstantTierL1      uint8 = 1 // Lock-free literal-lifted L1 FastCompiler (~66 ns, 0 allocs)
	InstantTierCompile uint8 = 2 // Singleflight W^X CodeCache compile + VerifyAgainstOracleFast (~58 us)
)

// InstantJITStats captures lock-free tier counters for an InstantJITExecutor.
type InstantJITStats struct {
	Tier0Hits     uint64
	Tier1Hits     uint64
	Tier2Compiles uint64
	TotalEvals    uint64
}

// InstantJITExecutor unifies all three fast compilation tiers behind one
// always-on W^X JIT entry point:
//   - Tier 0: StencilBank (pre-verified native stencils in one sealed RX slab)
//   - Tier 1: FastCompiler (structural literal lifting + lock-free 128-slot L1 cache)
//   - Tier 2: CodeCache (singleflight W^X compilation + VerifyAgainstOracleFast)
//
// Warm evaluations across all tiers perform 0 B/op and 0 allocs/op.
// Call Close only after all concurrent Eval calls have returned.
type InstantJITExecutor struct {
	cache     *CodeCache
	ownsCache bool
	stencils  *StencilBank
	fast      *FastCompiler
	closed    atomic.Bool

	tier0Hits     atomic.Uint64
	tier1Hits     atomic.Uint64
	tier2Compiles atomic.Uint64
	totalEvals    atomic.Uint64
}

// NewInstantJITExecutor constructs a 3-tier InstantJITExecutor sharing cache.
// When cache is nil, an owned default CodeCache is created and closed by Close.
func NewInstantJITExecutor(cache *CodeCache) (*InstantJITExecutor, error) {
	owns := false
	if cache == nil {
		cache = NewCodeCache(0)
		owns = true
	}
	stencils, err := NewStencilBank(cache)
	if err != nil {
		if owns {
			_ = cache.Close()
		}
		return nil, err
	}
	return &InstantJITExecutor{
		cache:     cache,
		ownsCache: owns,
		stencils:  stencils,
		fast:      NewFastCompiler(cache),
	}, nil
}

// Eval executes p using the fastest matching verified W^X JIT tier.
// Always performs 0 B/op and 0 allocs/op on warm Tier 0 and Tier 1 calls.
func (ex *InstantJITExecutor) Eval(p *Program, in *EvalInput, res *EvalResult) error {
	_, err := ex.EvalWithTier(p, in, res)
	return err
}

// EvalWithTier executes p and returns the tier that served the evaluation:
// InstantTierStencil (0), InstantTierL1 (1), or InstantTierCompile (2).
func (ex *InstantJITExecutor) EvalWithTier(p *Program, in *EvalInput, res *EvalResult) (uint8, error) {
	if ex == nil || ex.closed.Load() {
		return InstantTierCompile, ErrCacheClosed
	}
	if p == nil || in == nil || res == nil {
		return InstantTierCompile, ErrBounds
	}

	// Tier 0: pre-verified universal stencils (zero syscalls, 0 B/op, 0 allocs/op).
	if matched, err := ex.stencils.Eval(p, in, res); matched {
		ex.tier0Hits.Add(1)
		ex.totalEvals.Add(1)
		return InstantTierStencil, err
	}

	// Tier 1 (hit) / Tier 2 (cold compile + oracle self-check + publish to L1).
	hit, err := ex.fast.evalTracked(p, in, res)
	if hit {
		ex.tier1Hits.Add(1)
		ex.totalEvals.Add(1)
		return InstantTierL1, err
	}
	ex.tier2Compiles.Add(1)
	ex.totalEvals.Add(1)
	return InstantTierCompile, err
}

// Stats returns a snapshot of tier hit/compile counters.
func (ex *InstantJITExecutor) Stats() InstantJITStats {
	if ex == nil {
		return InstantJITStats{}
	}
	return InstantJITStats{
		Tier0Hits:     ex.tier0Hits.Load(),
		Tier1Hits:     ex.tier1Hits.Load(),
		Tier2Compiles: ex.tier2Compiles.Load(),
		TotalEvals:    ex.totalEvals.Load(),
	}
}

// StencilBank returns the underlying Tier-0 stencil bank.
func (ex *InstantJITExecutor) StencilBank() *StencilBank {
	if ex == nil {
		return nil
	}
	return ex.stencils
}

// FastCompiler returns the underlying Tier-1 literal-lifting L1 compiler.
func (ex *InstantJITExecutor) FastCompiler() *FastCompiler {
	if ex == nil {
		return nil
	}
	return ex.fast
}

// CodeCache returns the underlying Tier-2 CodeCache.
func (ex *InstantJITExecutor) CodeCache() *CodeCache {
	if ex == nil {
		return nil
	}
	return ex.cache
}

// Close releases Tier-0 stencils, Tier-1 cached handles, and (if owned) the
// backing CodeCache. Safe to call on nil or multiple times.
func (ex *InstantJITExecutor) Close() error {
	if ex == nil || !ex.closed.CompareAndSwap(false, true) {
		return nil
	}
	var firstErr error
	if ex.fast != nil {
		if err := ex.fast.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if ex.stencils != nil {
		if err := ex.stencils.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	if ex.ownsCache && ex.cache != nil {
		if err := ex.cache.Close(); err != nil && firstErr == nil {
			firstErr = err
		}
	}
	return firstErr
}
