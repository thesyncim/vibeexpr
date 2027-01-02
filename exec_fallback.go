//go:build !((arm64 || amd64) && (unix || windows)) || nojit

package exprjit

import (
	"sync/atomic"
	"time"
)

// NativeJITSupported reports whether native execution is compiled in on this platform.
func NativeJITSupported() bool { return false }

// CompiledProgram is an executable handle (runs 4x-unrolled pure-Go fallback or EvalInterpreted).
type CompiledProgram struct {
	vp       *VerifiedProgram
	stats    CompileStats
	released atomic.Bool
}

// CodeCache retains compiled expression programs (no executable pages here).
type CodeCache struct {
	closed atomic.Bool
}

// NewCodeCache creates a fallback code cache that runs pure-Go evaluation.
func NewCodeCache(_ int) *CodeCache { return &CodeCache{} }

// Close marks the cache closed so subsequent compile/eval calls return ErrCacheClosed.
func (c *CodeCache) Close() error {
	if c != nil {
		c.closed.Store(true)
	}
	return nil
}

// EntryCount returns the number of cached native entries (0 on fallback builds).
func (c *CodeCache) EntryCount() int { return 0 }

// UsedBytes returns the executable bytes retained (0 on fallback builds).
func (c *CodeCache) UsedBytes() int { return 0 }

// CompileBatch verifies each program and returns pure-Go fallback handles.
func (c *CodeCache) CompileBatch(progs ...*Program) ([]*CompiledProgram, error) {
	if c == nil || c.closed.Load() {
		return nil, ErrCacheClosed
	}
	out := make([]*CompiledProgram, len(progs))
	for i, p := range progs {
		cp, err := c.Compile(p)
		if err != nil {
			return nil, err
		}
		out[i] = cp
	}
	return out, nil
}

func carveOffHeapScratch(_ []byte, _ *PipelineScratch, _, _ int) bool            { return false }
func carveOffHeapMultiAggScratch(_ []byte, _ *PipelineScratch, _, _, _ int) bool { return false }
func carveOffHeapInt128Hash(_ []byte, _ int) ([]Int128, []Int128, []uint64, bool) {
	return nil, nil, nil, false
}
func carveOffHeapStrView16Hash(_ []byte, _ int) ([]StringView16, []int64, []uint64, bool) {
	return nil, nil, nil, false
}
func carveOffHeapInt64(_ []byte, _ int) ([]int64, bool)            { return nil, false }
func carveOffHeapFloat64(_ []byte, _ int) ([]float64, bool)        { return nil, false }
func carveOffHeapUint64(_ []byte, _ int) ([]uint64, bool)          { return nil, false }
func carveOffHeapInt128(_ []byte, _ int) ([]Int128, bool)          { return nil, false }
func carveOffHeapStrView16(_ []byte, _ int) ([]StringView16, bool) { return nil, false }
func carveOffHeapHashTable(_ []byte, _, _ int) (
	[]int64, []int64, []int64, []uint64, []int64, []int64, []uint32,
	[MaxAggs][]int64, [MaxAggs][]uint64, bool,
) {
	return nil, nil, nil, nil, nil, nil, nil, [MaxAggs][]int64{}, [MaxAggs][]uint64{}, false
}

// Compile verifies p and returns a pure-Go fallback handle.
func (c *CodeCache) Compile(p *Program) (*CompiledProgram, error) {
	if c == nil || c.closed.Load() {
		return nil, ErrCacheClosed
	}
	t0 := time.Now()
	vp, err := VerifyIR(p)
	genNS := time.Since(t0).Nanoseconds()
	if err != nil {
		return nil, err
	}
	return &CompiledProgram{vp: vp, stats: compileStatsFromInfo(baseCompileInfo(vp), genNS, 0, false)}, nil
}

// CompileWithStats verifies p and returns a pure-Go fallback handle with
// CompileStats telemetry (Backend="scalar", Funcs=0, CodeBytes=0).
func (c *CodeCache) CompileWithStats(p *Program) (*CompiledProgram, CompileStats, error) {
	cp, err := c.Compile(p)
	if err != nil {
		return nil, CompileStats{}, err
	}
	return cp, cp.CompileStats(), nil
}

func (c *CodeCache) compileVerified(vp *VerifiedProgram) (*CompiledProgram, error) {
	if c == nil || c.closed.Load() {
		return nil, ErrCacheClosed
	}
	if vp == nil {
		return nil, ErrInvalidIR
	}
	return &CompiledProgram{vp: vp, stats: compileStatsFromInfo(baseCompileInfo(vp), 0, 0, false)}, nil
}

// CompileStats returns JIT compilation timing and backend telemetry for cp.
func (cp *CompiledProgram) CompileStats() CompileStats {
	if cp == nil {
		return CompileStats{Backend: "scalar"}
	}
	return cp.stats
}

// Eval executes p using the fast pure-Go fallback path with 0 B/op warm.
func (c *CodeCache) Eval(p *Program, in *EvalInput, res *EvalResult) error {
	if c == nil || c.closed.Load() {
		return ErrCacheClosed
	}
	if p == nil || res == nil {
		return ErrBounds
	}
	if err := p.CheckBounds(in); err != nil {
		return err
	}
	if p.Sink == SinkTopKF64 {
		return p.evalTopKF64Fast(in, res)
	}
	if p.evalFallbackFastNoNull(in, res) {
		return nil
	}
	if in.RowCount == 0 {
		return nil
	}
	return p.evalRows(in, res)
}

// EvalVerified executes vp using the fast pure-Go fallback path with 0 B/op warm.
func (c *CodeCache) EvalVerified(vp *VerifiedProgram, in *EvalInput, res *EvalResult) error {
	if c == nil || c.closed.Load() {
		return ErrCacheClosed
	}
	if vp == nil || res == nil {
		return ErrBounds
	}
	if err := vp.CheckBounds(in); err != nil {
		return err
	}
	p := &vp.Program
	if p.Sink == SinkTopKF64 {
		return p.evalTopKF64Fast(in, res)
	}
	if p.evalFallbackFastNoNull(in, res) {
		return nil
	}
	if in.RowCount == 0 {
		return nil
	}
	return p.evalRows(in, res)
}

// Info returns diagnostic metadata describing the selected fallback kernel.
func (cp *CompiledProgram) Info() CompileInfo {
	if cp == nil {
		return baseCompileInfo(nil)
	}
	info := baseCompileInfo(cp.vp)
	info.SIMDRejectReason = "native JIT disabled or unsupported target"
	if cp.vp != nil && (cp.vp.Program.Sink == SinkCount || cp.vp.Program.Sink == SinkSumI64 || cp.vp.Program.Sink == SinkFilterBitmask) {
		info.FastKernel = KernelFallbackFast
		info.HasFastKernel = true
	}
	return info
}

// Explain returns a human-readable summary of kernel selection and diagnostics.
func (cp *CompiledProgram) Explain() string { return cp.Info().Format() }

// Eval runs the verified program through the 4x-unrolled NOT-NULL fast path
// when eligible, falling back seamlessly to the full 3VL interpreter.
func (cp *CompiledProgram) Eval(in *EvalInput, res *EvalResult) error {
	if cp == nil || cp.vp == nil || res == nil {
		return ErrBounds
	}
	if cp.released.Load() {
		recordExecUseAfterClose()
		return ErrCacheClosed
	}
	if err := cp.vp.CheckBounds(in); err != nil {
		return err
	}
	p := &cp.vp.Program
	if p.Sink == SinkTopKF64 {
		return p.evalTopKF64Fast(in, res)
	}
	if p.evalFallbackFastNoNull(in, res) {
		return nil
	}
	if in.RowCount == 0 {
		return nil
	}
	return p.evalRows(in, res)
}

// IsNative reports whether cp executes verified native machine code.
func (cp *CompiledProgram) IsNative() bool { return false }

func (cp *CompiledProgram) cloneFallback() *CompiledProgram {
	return &CompiledProgram{vp: cp.vp, stats: cp.stats}
}

// Release marks cp released so subsequent Eval calls return ErrCacheClosed.
func (cp *CompiledProgram) Release() {
	if cp != nil {
		cp.released.Store(true)
	}
}

// CompiledPacked wraps EvalPackedFallback on non-JIT targets.
type CompiledPacked struct {
	q        PackedQuery
	released atomic.Bool
}

// CompilePacked validates q and returns a zero-alloc pure-Go packed handle.
func CompilePacked(q PackedQuery) (*CompiledPacked, error) {
	if _, err := buildPackedPlan(q); err != nil {
		return nil, err
	}
	return &CompiledPacked{q: q}, nil
}

// IsNative reports false on fallback builds.
func (cp *CompiledPacked) IsNative() bool { return false }

// Release marks cp released so subsequent Eval calls return ErrCacheClosed.
func (cp *CompiledPacked) Release() {
	if cp != nil {
		cp.released.Store(true)
	}
}

// Eval evaluates q directly over compressed uint8/uint16 bytes.
func (cp *CompiledPacked) Eval(col PackedCol, rowCount, rowBase int, outIndices []uint32, res *EvalResult) error {
	if cp == nil {
		return ErrBounds
	}
	if cp.released.Load() {
		recordExecUseAfterClose()
		return ErrCacheClosed
	}
	return EvalPackedFallback(cp.q, col, rowCount, rowBase, outIndices, res)
}

// CompiledInt128 wraps EvalInt128Fallback on non-JIT targets.
type CompiledInt128 struct {
	q        Int128Query
	released atomic.Bool
}

// CompileInt128 validates q and returns a zero-alloc pure-Go 128-bit handle.
func CompileInt128(q Int128Query) (*CompiledInt128, error) {
	if err := ValidateInt128Query(q); err != nil {
		return nil, err
	}
	return &CompiledInt128{q: q}, nil
}

// IsNative reports false on fallback builds.
func (cp *CompiledInt128) IsNative() bool { return false }

// Release marks cp released so subsequent Eval calls return ErrCacheClosed.
func (cp *CompiledInt128) Release() {
	if cp != nil {
		cp.released.Store(true)
	}
}

// Eval evaluates q over 128-bit values.
func (cp *CompiledInt128) Eval(in *Int128Input, res *Int128Result) error {
	if cp == nil {
		return ErrBounds
	}
	if cp.released.Load() {
		recordExecUseAfterClose()
		return ErrCacheClosed
	}
	return EvalInt128Fallback(cp.q, in, res)
}

// CompiledStrView16 wraps EvalStrView16Fallback on non-JIT targets.
type CompiledStrView16 struct {
	q        StrView16Query
	released atomic.Bool
}

// CompileStrView16 validates q and returns a zero-alloc pure-Go German-string handle.
func CompileStrView16(q StrView16Query) (*CompiledStrView16, error) {
	if err := ValidateStrView16Query(q); err != nil {
		return nil, err
	}
	return &CompiledStrView16{q: q}, nil
}

// IsNative reports false on fallback builds.
func (cp *CompiledStrView16) IsNative() bool { return false }

// Release marks cp released so subsequent Eval calls return ErrCacheClosed.
func (cp *CompiledStrView16) Release() {
	if cp != nil {
		cp.released.Store(true)
	}
}

// Eval evaluates q over 16-byte German-style string views.
func (cp *CompiledStrView16) Eval(in *StrView16Input, res *EvalResult) error {
	if cp == nil {
		return ErrBounds
	}
	if cp.released.Load() {
		recordExecUseAfterClose()
		return ErrCacheClosed
	}
	return EvalStrView16Fallback(cp.q, in, res)
}
