package exprjit

import (
	"math"
	"math/bits"
	"sync"
	"sync/atomic"
)

const (
	fastCacheSets = 512
	fastCacheWays = 2
)

// BoundParams holds literal values lifted into runtime parameter slots and
// per-column FOR/ALP base offsets lifted into EvalInput.CompressedBase.
type BoundParams struct {
	I64                [MaxParams]int64
	F64                [MaxParams]float64
	I64Mask            uint16
	F64Mask            uint16
	CompressedBase     [MaxCols]int64
	CompressedBaseMask uint32
}

// FastCompilerStats reports lock-free L1 cache and literal-lifting counters.
type FastCompilerStats struct {
	L1Hits      uint64
	L1Misses    uint64
	LiftedCount uint64
}

type fastCacheSlot struct {
	fp   uint64
	tmpl Program
	cp   *CompiledProgram
}

// FastCompiler wraps a CodeCache with automatic structural literal lifting and
// a lock-free 512-set x 2-way (1,024-slot) set-associative L1 hit cache
// verified by exact structural template equality (Program.Equal semantics).
type FastCompiler struct {
	cache       *CodeCache
	ownsCache   bool
	sets        [fastCacheSets][fastCacheWays]atomic.Pointer[fastCacheSlot]
	replaceWay  [fastCacheSets]uint8 // guarded by missMu; alternating victim way
	hits        atomic.Uint64
	misses      atomic.Uint64
	liftedCount atomic.Uint64
	missMu      sync.Mutex
	closed      atomic.Bool
}

// FastCompiledPlan binds a cached CompiledProgram with lifted literal parameters.
type FastCompiledPlan struct {
	cp     *CompiledProgram
	bound  BoundParams
	lifted bool
}

// NewFastCompiler creates a FastCompiler backed by cache.
// If cache is nil, a default CodeCache is allocated and owned by the compiler.
func NewFastCompiler(cache *CodeCache) *FastCompiler {
	owns := false
	if cache == nil {
		cache = NewCodeCache(0)
		owns = true
	}
	return &FastCompiler{
		cache:     cache,
		ownsCache: owns,
	}
}

// LiftLiteralsToParams rewrites standalone OpConstI64 and OpF64Const nodes
// into OpParamI64 and OpParamF64 nodes occupying free parameter slots < MaxParams,
// and lifts non-zero OpColRefFOR / OpColRefALP base immediates into
// BoundParams.CompressedBase[col] when all references to col agree on the same base.
// Caller-declared parameter slots are never overwritten, and int64/float64 params
// never share a slot number. Immediates embedded inside other opcodes (such as
// OpDivConst, OpModConst, OpInBitset64, OpBitsetSlot, OpHashProbeSlot*,
// OpBloomProbe, OpColRefFSST*, and OpJSONBGet*) are left intact.
//
// If cap(dstNodes) >= len(p.Nodes), dstNodes is reused to avoid allocation.
func LiftLiteralsToParams(p *Program, dstNodes []Node) (tmpl Program, bound BoundParams, lifted bool) {
	if p == nil || len(p.Nodes) == 0 {
		return tmpl, bound, false
	}

	usedMask, baseMask, bases := collectAutoParamMasks(p.Nodes)
	if baseMask != 0 {
		bound.CompressedBaseMask = baseMask
		bound.CompressedBase = bases
		lifted = true
	}
	var dst []Node
	if cap(dstNodes) >= len(p.Nodes) {
		dst = dstNodes[:len(p.Nodes)]
	} else {
		dst = make([]Node, len(p.Nodes))
	}

	freeMask := ^usedMask
	for i := range p.Nodes {
		n := p.Nodes[i]
		switch n.Op {
		case OpConstI64:
			if freeMask != 0 {
				slot := bits.TrailingZeros16(freeMask)
				bit := uint16(1) << uint(slot)
				freeMask &^= bit
				bound.I64[slot] = n.Imm
				bound.I64Mask |= bit
				dst[i] = Node{Op: OpParamI64, Imm: int64(slot), A: -1, B: -1, C: -1}
				lifted = true
				continue
			}
		case OpF64Const:
			if freeMask != 0 {
				slot := bits.TrailingZeros16(freeMask)
				bit := uint16(1) << uint(slot)
				freeMask &^= bit
				bound.F64[slot] = math.Float64frombits(uint64(n.Imm))
				bound.F64Mask |= bit
				dst[i] = Node{Op: OpParamF64, Imm: int64(slot), A: -1, B: -1, C: -1}
				lifted = true
				continue
			}
		case OpColRefFOR, OpColRefALP:
			if n.Col < MaxCols && (baseMask&(uint32(1)<<uint(n.Col))) != 0 {
				n.Imm = 0
				dst[i] = n
				continue
			}
		}
		dst[i] = n
	}

	tmpl = Program{
		Nodes:        dst,
		NumCols:      p.NumCols,
		FilterNode:   p.FilterNode,
		ValueNode:    p.ValueNode,
		GroupCol:     p.GroupCol,
		GroupCol2:    p.GroupCol2,
		HasGroupCol2: p.HasGroupCol2,
		MaxGroups:    p.MaxGroups,
		Sink:         p.Sink,
		FloatMode:    p.FloatMode,
		Aggs:         p.Aggs,
	}
	return tmpl, bound, lifted
}

func collectAutoParamMasks(nodes []Node) (usedMask uint16, baseMask uint32, bases [MaxCols]int64) {
	var seen uint32
	var conflict uint32
	for i := range nodes {
		n := &nodes[i]
		switch n.Op {
		case OpParamI64, OpParamF64:
			if slot := n.Imm; slot >= 0 && slot < MaxParams {
				usedMask |= uint16(1) << uint(slot)
			}
		case OpColRefFOR, OpColRefALP:
			c := n.Col
			if c >= MaxCols {
				continue
			}
			bit := uint32(1) << uint(c)
			if (seen & bit) == 0 {
				seen |= bit
				bases[c] = n.Imm
			} else if bases[c] != n.Imm {
				conflict |= bit
			}
		}
	}
	baseMask = seen &^ conflict
	rem := baseMask
	for rem != 0 {
		c := bits.TrailingZeros32(rem)
		bit := uint32(1) << uint(c)
		rem &^= bit
		if bases[c] == 0 {
			baseMask &^= bit
		}
	}
	return usedMask, baseMask, bases
}

// fastTemplateHash computes the structural hash of p after literal lifting,
// returns the caller-declared parameter mask and liftable compressed-base mask,
// and populates bound without materializing a temporary Node slice.
func fastTemplateHash(p *Program, bound *BoundParams) (fp uint64, usedMask uint16, baseMask uint32, lifted bool) {
	if p == nil || len(p.Nodes) == 0 {
		return 0, 0, 0, false
	}
	var bases [MaxCols]int64
	usedMask, baseMask, bases = collectAutoParamMasks(p.Nodes)
	freeMask := ^usedMask

	const prime = 0x9e3779b97f4a7c15
	h := uint64(p.NumCols)
	h = h*prime ^ uint64(uint32(p.FilterNode))
	h = h*prime ^ uint64(uint32(p.ValueNode))
	h = h*prime ^ uint64(uint32(p.GroupCol))
	h = h*prime ^ uint64(uint32(p.MaxGroups))
	h = h*prime ^ (uint64(p.Sink) | uint64(p.FloatMode)<<8 | uint64(len(p.Aggs))<<16 | uint64(len(p.Nodes))<<32)
	if p.HasGroupCol2 {
		h = h*prime ^ (1 | uint64(p.GroupCol2)<<8)
	}

	if bound != nil {
		bound.I64Mask = 0
		bound.F64Mask = 0
		bound.CompressedBaseMask = baseMask
		if baseMask != 0 {
			bound.CompressedBase = bases
		}
	}
	if baseMask != 0 {
		lifted = true
	}

	for i := range p.Nodes {
		n := &p.Nodes[i]
		op := n.Op
		col := n.Col
		a, b, c := n.A, n.B, n.C
		imm := n.Imm
		mask := n.Mask

		if (op == OpConstI64 || op == OpF64Const) && freeMask != 0 {
			slot := bits.TrailingZeros16(freeMask)
			bit := uint16(1) << uint(slot)
			freeMask &^= bit
			if op == OpConstI64 {
				if bound != nil {
					bound.I64[slot] = imm
					bound.I64Mask |= bit
				}
				op = OpParamI64
			} else {
				if bound != nil {
					bound.F64[slot] = math.Float64frombits(uint64(imm))
					bound.F64Mask |= bit
				}
				op = OpParamF64
			}
			col = 0
			a, b, c = -1, -1, -1
			imm = int64(slot)
			mask = 0
			lifted = true
		} else if (op == OpColRefFOR || op == OpColRefALP) && col < MaxCols && (baseMask&(uint32(1)<<uint(col))) != 0 {
			imm = 0
		}

		h = h*prime ^ (uint64(op) | uint64(col)<<8 | uint64(uint32(a))<<16 | uint64(uint32(b))<<32)
		h = h*prime ^ (uint64(uint32(c)) | uint64(imm)<<17 ^ mask)
	}

	for i := range p.Aggs {
		h = h*prime ^ (uint64(p.Aggs[i].Op) | uint64(uint32(p.Aggs[i].ValueNode))<<8)
	}
	return mixExecFP(h), usedMask, baseMask, lifted
}

// templateEqual reports whether lifting p produces a Program structurally
// identical to tmpl (matching Program.Equal with zero allocations).
func templateEqual(p, tmpl *Program, usedMask uint16, baseMask uint32) bool {
	if p == nil || tmpl == nil {
		return false
	}
	if p.NumCols != tmpl.NumCols ||
		p.FilterNode != tmpl.FilterNode ||
		p.ValueNode != tmpl.ValueNode ||
		p.GroupCol != tmpl.GroupCol ||
		p.GroupCol2 != tmpl.GroupCol2 ||
		p.HasGroupCol2 != tmpl.HasGroupCol2 ||
		p.MaxGroups != tmpl.MaxGroups ||
		p.Sink != tmpl.Sink ||
		p.FloatMode != tmpl.FloatMode ||
		len(p.Nodes) != len(tmpl.Nodes) ||
		len(p.Aggs) != len(tmpl.Aggs) {
		return false
	}
	freeMask := ^usedMask
	for i := range p.Nodes {
		want := p.Nodes[i]
		if (want.Op == OpConstI64 || want.Op == OpF64Const) && freeMask != 0 {
			slot := bits.TrailingZeros16(freeMask)
			freeMask &^= uint16(1) << uint(slot)
			op := OpParamI64
			if want.Op == OpF64Const {
				op = OpParamF64
			}
			want = Node{Op: op, Imm: int64(slot), A: -1, B: -1, C: -1}
		} else if (want.Op == OpColRefFOR || want.Op == OpColRefALP) && want.Col < MaxCols && (baseMask&(uint32(1)<<uint(want.Col))) != 0 {
			want.Imm = 0
		}
		if want != tmpl.Nodes[i] {
			return false
		}
	}
	for i := range p.Aggs {
		if p.Aggs[i] != tmpl.Aggs[i] {
			return false
		}
	}
	return true
}

// Eval executes p using a stack-local FastCompiledPlan so warm Tier-1 hits
// perform 0 B/op and 0 allocs/op.
func (fc *FastCompiler) Eval(p *Program, in *EvalInput, res *EvalResult) error {
	_, err := fc.evalTracked(p, in, res)
	return err
}

func (fc *FastCompiler) lookupL1(setIdx, fp uint64, p *Program, usedMask uint16, baseMask uint32) *fastCacheSlot {
	set := &fc.sets[setIdx]
	if sl := set[0].Load(); sl != nil && sl.fp == fp && templateEqual(p, &sl.tmpl, usedMask, baseMask) {
		return sl
	}
	if sl := set[1].Load(); sl != nil && sl.fp == fp && templateEqual(p, &sl.tmpl, usedMask, baseMask) {
		return sl
	}
	return nil
}

func (fc *FastCompiler) evalTracked(p *Program, in *EvalInput, res *EvalResult) (hit bool, err error) {
	if fc == nil || fc.closed.Load() {
		return false, ErrCacheClosed
	}
	if p == nil || in == nil || res == nil {
		return false, ErrBounds
	}
	var plan FastCompiledPlan
	fp, usedMask, baseMask, lifted := fastTemplateHash(p, &plan.bound)
	setIdx := fp & (fastCacheSets - 1)
	if sl := fc.lookupL1(setIdx, fp, p, usedMask, baseMask); sl != nil {
		fc.hits.Add(1)
		if lifted {
			fc.liftedCount.Add(1)
		}
		plan.cp = sl.cp
		plan.lifted = lifted
		return true, plan.Eval(in, res)
	}
	if _, err = fc.compileMissInto(p, fp, setIdx, &plan); err != nil {
		return false, err
	}
	return false, plan.Eval(in, res)
}

// Compile lifts standalone literals in p into runtime parameters and probes the
// lock-free 512-set x 2-way L1 cache. On a cache hit, no mutex, mmap, mprotect,
// or oracle self-check executes. On a miss, the template is compiled through
// the underlying CodeCache (preserving VerifyIR, static verification, W^X, and
// oracle self-check) and published atomically.
func (fc *FastCompiler) Compile(p *Program) (res *FastCompiledPlan, err error) {
	var plan FastCompiledPlan
	if _, err = fc.compileInto(p, &plan); err == nil {
		res = &plan
	}
	return
}

// CompileWithStats compiles p through the literal-lifting L1 cache and returns
// PostgreSQL-style JIT timing and backend telemetry. On warm L1 hits, GenNS and
// EmitNS are 0, CacheHit is true, and no clock syscall or mutex executes.
func (fc *FastCompiler) CompileWithStats(p *Program) (res *FastCompiledPlan, stats CompileStats, err error) {
	var plan FastCompiledPlan
	if stats, err = fc.compileInto(p, &plan); err == nil {
		res = &plan
	}
	return
}

func (fc *FastCompiler) compileInto(p *Program, dst *FastCompiledPlan) (CompileStats, error) {
	if fc == nil || fc.closed.Load() {
		return CompileStats{}, ErrCacheClosed
	}
	if p == nil {
		return CompileStats{}, ErrInvalidIR
	}
	fp, usedMask, baseMask, lifted := fastTemplateHash(p, &dst.bound)
	setIdx := fp & (fastCacheSets - 1)
	if sl := fc.lookupL1(setIdx, fp, p, usedMask, baseMask); sl != nil {
		fc.hits.Add(1)
		if lifted {
			fc.liftedCount.Add(1)
		}
		dst.cp = sl.cp
		dst.lifted = lifted
		return sl.cp.CompileStats().asHit(), nil
	}
	return fc.compileMissInto(p, fp, setIdx, dst)
}

func (fc *FastCompiler) compileMissInto(p *Program, fp, setIdx uint64, dst *FastCompiledPlan) (CompileStats, error) {
	var nodes [MaxOps]Node
	tmpl, bound, lifted := LiftLiteralsToParams(p, nodes[:0])

	fc.missMu.Lock()
	defer fc.missMu.Unlock()
	if fc.closed.Load() {
		return CompileStats{}, ErrCacheClosed
	}
	set := &fc.sets[setIdx]
	for w := range fastCacheWays {
		if sl := set[w].Load(); sl != nil && sl.fp == fp && sl.tmpl.Equal(&tmpl) {
			fc.hits.Add(1)
			if lifted {
				fc.liftedCount.Add(1)
			}
			dst.cp = sl.cp
			dst.bound = bound
			dst.lifted = lifted
			return sl.cp.CompileStats().asHit(), nil
		}
	}
	fc.misses.Add(1)
	cp, err := fc.cache.Compile(&tmpl)
	if err != nil {
		return CompileStats{}, err
	}
	sl := &fastCacheSlot{
		fp:   fp,
		tmpl: tmpl.clone(),
		cp:   cp,
	}
	// Fill an empty way first; when full, replace the alternating victim way.
	// Any evicted CompiledProgram handle is reclaimed safely by its
	// runtime.AddCleanup hook once all lock-free readers and returned
	// FastCompiledPlan handles release their references to it.
	victim := -1
	for w := range fastCacheWays {
		if set[w].Load() == nil {
			victim = w
			break
		}
	}
	if victim < 0 {
		victim = int(fc.replaceWay[setIdx] & 1)
		fc.replaceWay[setIdx] ^= 1
	}
	set[victim].Store(sl)
	if lifted {
		fc.liftedCount.Add(1)
	}
	dst.cp = cp
	dst.bound = bound
	dst.lifted = lifted
	return cp.CompileStats(), nil
}

// Stats returns a snapshot of L1 hit/miss and literal-lifting counters.
func (fc *FastCompiler) Stats() FastCompilerStats {
	if fc == nil {
		return FastCompilerStats{}
	}
	return FastCompilerStats{
		L1Hits:      fc.hits.Load(),
		L1Misses:    fc.misses.Load(),
		LiftedCount: fc.liftedCount.Load(),
	}
}

// Close releases all CompiledProgram handles currently retained in the L1 cache
// and marks the FastCompiler closed. If NewFastCompiler created the backing
// CodeCache, it is closed as well.
func (fc *FastCompiler) Close() error {
	if fc == nil {
		return nil
	}
	fc.missMu.Lock()
	defer fc.missMu.Unlock()
	if fc.closed.Swap(true) {
		return nil
	}
	for si := range fc.sets {
		for w := range fastCacheWays {
			if sl := fc.sets[si][w].Swap(nil); sl != nil && sl.cp != nil {
				sl.cp.Release()
			}
		}
	}
	if fc.ownsCache && fc.cache != nil {
		return fc.cache.Close()
	}
	return nil
}

// Eval injects any lifted literal parameters into a stack-local copy of in
// (never mutating caller-owned memory) and executes the cached CompiledProgram.
func (p *FastCompiledPlan) Eval(in *EvalInput, res *EvalResult) error {
	if p == nil || p.cp == nil || in == nil || res == nil {
		return ErrBounds
	}
	if !p.lifted {
		return p.cp.Eval(in, res)
	}
	localIn := *in
	if m := p.bound.I64Mask; m != 0 {
		for m != 0 {
			s := bits.TrailingZeros16(m)
			localIn.ParamsI64[s] = p.bound.I64[s]
			m &^= uint16(1) << uint(s)
		}
	}
	if m := p.bound.F64Mask; m != 0 {
		for m != 0 {
			s := bits.TrailingZeros16(m)
			localIn.ParamsF64[s] = p.bound.F64[s]
			m &^= uint16(1) << uint(s)
		}
	}
	if m := p.bound.CompressedBaseMask; m != 0 {
		for m != 0 {
			c := bits.TrailingZeros32(m)
			localIn.CompressedBase[c] += p.bound.CompressedBase[c]
			m &^= uint32(1) << uint(c)
		}
	}
	return p.cp.Eval(&localIn, res)
}

// IsNative reports whether the underlying compiled plan executes native code.
func (p *FastCompiledPlan) IsNative() bool {
	return p != nil && p.cp != nil && p.cp.IsNative()
}

// Info returns compile-time backend diagnostics for the underlying program.
func (p *FastCompiledPlan) Info() CompileInfo {
	if p == nil || p.cp == nil {
		return baseCompileInfo(nil)
	}
	return p.cp.Info()
}
