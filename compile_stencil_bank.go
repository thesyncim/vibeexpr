package exprjit

import (
	"math"
	"sync/atomic"

	"github.com/thesyncim/vibemem/memlife"
)

const (
	stencilI64CmpOpCount   = 6 // Eq, Ne, Lt, Le, Gt, Ge
	stencilI64SinkCount    = 5 // Count, SumI64, MinMaxSumCount, FilterIndices, FilterBitmask
	stencilConjKindCount   = 2 // (col0 > $0 AND col1 < $1), (col0 == $0 AND col1 >= $1)
	stencilConjMultiCount  = 4 // 3-way and 4-way OLTP conjunctions
	stencilNullKindCount   = 4 // IS NULL / IS NOT NULL single & compound with col0 == $0
	stencilBitsetKindCount = 2 // col0 == $0 AND BitsetLookup(col1), col0 == $0 AND BitsetSlot(0, col1)
	stencilArithKindCount  = 2 // (col0 + col1) > $0, (col0 * $0 + col1) > $1
	stencilConjSinkCount   = 3 // Count, FilterIndices, FilterBitmask
	stencilArithSinkCount  = 3 // Count, SumI64, MinMaxSumCount
	stencilF64CmpOpCount   = 5 // F64Gt, F64Ge, F64Lt, F64Le, F64Eq
	stencilF64SinkCount    = 2 // Count, SumF64

	// TotalStencilBankCount is the exact number of pre-verified stencils in StencilBank.
	TotalStencilBankCount = stencilI64CmpOpCount*stencilI64SinkCount +
		stencilI64SinkCount +
		stencilConjKindCount*stencilConjSinkCount +
		stencilConjMultiCount*stencilConjSinkCount +
		stencilNullKindCount*stencilConjSinkCount +
		stencilBitsetKindCount*stencilConjSinkCount +
		stencilArithKindCount*stencilArithSinkCount +
		stencilF64CmpOpCount*stencilF64SinkCount +
		stencilF64CmpOpCount // FloatFast F64Cmp + SumF64
)

var (
	stencilI64CmpOps = [stencilI64CmpOpCount]Op{OpEq, OpNe, OpLt, OpLe, OpGt, OpGe}
	stencilI64Sinks  = [stencilI64SinkCount]SinkKind{
		SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterIndices, SinkFilterBitmask,
	}
	stencilConjSinks = [stencilConjSinkCount]SinkKind{
		SinkCount, SinkFilterIndices, SinkFilterBitmask,
	}
	stencilArithSinks = [stencilArithSinkCount]SinkKind{
		SinkCount, SinkSumI64, SinkMinMaxSumCount,
	}
	stencilF64CmpOps = [stencilF64CmpOpCount]Op{OpF64Gt, OpF64Ge, OpF64Lt, OpF64Le, OpF64Eq}
	stencilF64Sinks  = [stencilF64SinkCount]SinkKind{SinkCount, SinkSumF64}
)

// CompilerScratch holds reusable fixed-size SSA buffers for cold compilation misses.
type CompilerScratch struct {
	Nodes [MaxOps]Node
	Types [MaxOps]ValueType
}

// Reset clears both scratch buffers so the next borrower starts from zero state.
func (s *CompilerScratch) Reset() {
	if s == nil {
		return
	}
	clear(s.Nodes[:])
	clear(s.Types[:])
}

// CompilerScratchPool pools CompilerScratch buffers via vibemem/memlife.Pool
// (zero raw sync.Pool) for cold IR verification and optimization passes.
type CompilerScratchPool struct {
	pool memlife.Pool[CompilerScratch]
}

// NewCompilerScratchPool returns a concurrent pool of reusable CompilerScratch buffers.
func NewCompilerScratchPool() *CompilerScratchPool {
	p := &CompilerScratchPool{}
	p.pool = memlife.NewPool(
		func() *CompilerScratch { return &CompilerScratch{} },
		func(s *CompilerScratch) bool {
			if s == nil {
				return false
			}
			s.Reset()
			return true
		},
	)
	return p
}

// Get acquires a clean CompilerScratch buffer from the pool.
func (p *CompilerScratchPool) Get() *CompilerScratch {
	if p == nil {
		return &CompilerScratch{}
	}
	return p.pool.Get()
}

// Put resets and returns s to the pool. Safe on nil receiver or nil s.
func (p *CompilerScratchPool) Put(s *CompilerScratch) {
	if p == nil || s == nil {
		return
	}
	p.pool.Put(s)
}

// StencilBank holds pre-verified, oracle-checked parameterized SQL stencils
// packed into a single sealed W^X RX slab via CodeCache.CompileBatch.
//
// Safe for concurrent lock-free Match and Eval calls with zero syscalls and
// zero heap allocations. Call Close only after all in-flight Eval calls and
// handles returned by Match are no longer in use.
type StencilBank struct {
	cache     *CodeCache
	ownsCache bool
	closed    atomic.Bool

	i64Cmp        [stencilI64CmpOpCount][stencilI64SinkCount]*CompiledProgram
	i64Between    [stencilI64SinkCount]*CompiledProgram
	i64Conj       [stencilConjKindCount][stencilConjSinkCount]*CompiledProgram
	i64ConjMulti  [stencilConjMultiCount][stencilConjSinkCount]*CompiledProgram
	i64Null       [stencilNullKindCount][stencilConjSinkCount]*CompiledProgram
	i64BitsetConj [stencilBitsetKindCount][stencilConjSinkCount]*CompiledProgram
	i64ArithCmp   [stencilArithKindCount][stencilArithSinkCount]*CompiledProgram
	f64Cmp        [stencilF64CmpOpCount][stencilF64SinkCount]*CompiledProgram
	f64CmpFast    [stencilF64CmpOpCount]*CompiledProgram

	all         [TotalStencilBankCount]*CompiledProgram
	count       int
	nativeCount int
}

// NewStencilBank builds all universal parameterized SQL stencils and seals them
// into a single W^X executable slab via cache.CompileBatch. When cache is nil,
// an owned CodeCache is created and closed by StencilBank.Close.
func NewStencilBank(cache *CodeCache) (*StencilBank, error) {
	ownsCache := false
	if cache == nil {
		cache = NewCodeCache(0)
		ownsCache = true
	}

	progs := buildStencilPrograms()
	handles, err := cache.CompileBatch(progs...)
	if err != nil {
		if ownsCache {
			_ = cache.Close()
		}
		return nil, err
	}
	if len(handles) != TotalStencilBankCount {
		for _, h := range handles {
			if h != nil {
				h.Release()
			}
		}
		if ownsCache {
			_ = cache.Close()
		}
		return nil, ErrInvalidIR
	}

	b := &StencilBank{
		cache:     cache,
		ownsCache: ownsCache,
		count:     len(handles),
	}
	copy(b.all[:], handles)

	idx := 0
	for oi := range stencilI64CmpOpCount {
		for si := range stencilI64SinkCount {
			b.i64Cmp[oi][si] = handles[idx]
			idx++
		}
	}
	for si := range stencilI64SinkCount {
		b.i64Between[si] = handles[idx]
		idx++
	}
	for ki := range stencilConjKindCount {
		for si := range stencilConjSinkCount {
			b.i64Conj[ki][si] = handles[idx]
			idx++
		}
	}
	for ki := range stencilConjMultiCount {
		for si := range stencilConjSinkCount {
			b.i64ConjMulti[ki][si] = handles[idx]
			idx++
		}
	}
	for ki := range stencilNullKindCount {
		for si := range stencilConjSinkCount {
			b.i64Null[ki][si] = handles[idx]
			idx++
		}
	}
	for ki := range stencilBitsetKindCount {
		for si := range stencilConjSinkCount {
			b.i64BitsetConj[ki][si] = handles[idx]
			idx++
		}
	}
	for ki := range stencilArithKindCount {
		for si := range stencilArithSinkCount {
			b.i64ArithCmp[ki][si] = handles[idx]
			idx++
		}
	}
	for oi := range stencilF64CmpOpCount {
		for si := range stencilF64SinkCount {
			b.f64Cmp[oi][si] = handles[idx]
			idx++
		}
	}
	for oi := range stencilF64CmpOpCount {
		b.f64CmpFast[oi] = handles[idx]
		idx++
	}
	for _, h := range handles {
		if h != nil && h.IsNative() {
			b.nativeCount++
		}
	}
	return b, nil
}

func buildStencilPrograms() []*Program {
	progs := make([]*Program, 0, TotalStencilBankCount)

	for _, op := range stencilI64CmpOps {
		for _, sink := range stencilI64Sinks {
			progs = append(progs, makeI64CmpStencil(op, sink))
		}
	}
	for _, sink := range stencilI64Sinks {
		progs = append(progs, makeI64BetweenStencil(sink))
	}
	for ki := range stencilConjKindCount {
		for _, sink := range stencilConjSinks {
			progs = append(progs, makeI64ConjStencil(ki, sink))
		}
	}
	for ki := range stencilConjMultiCount {
		for _, sink := range stencilConjSinks {
			progs = append(progs, makeI64ConjMultiStencil(ki, sink))
		}
	}
	for ki := range stencilNullKindCount {
		for _, sink := range stencilConjSinks {
			progs = append(progs, makeI64NullStencil(ki, sink))
		}
	}
	for ki := range stencilBitsetKindCount {
		for _, sink := range stencilConjSinks {
			progs = append(progs, makeI64BitsetConjStencil(ki, sink))
		}
	}
	for ki := range stencilArithKindCount {
		for _, sink := range stencilArithSinks {
			progs = append(progs, makeI64ArithCmpStencil(ki, sink))
		}
	}
	for _, op := range stencilF64CmpOps {
		for _, sink := range stencilF64Sinks {
			progs = append(progs, makeF64CmpStencil(op, sink))
		}
	}
	for _, op := range stencilF64CmpOps {
		pf := makeF64CmpStencil(op, SinkSumF64)
		pf.FloatMode = FloatFast
		progs = append(progs, pf)
	}
	return progs
}

func makeI64CmpStencil(op Op, sink SinkKind) *Program {
	nodes := []Node{ColRef(0), ParamI64(0), Binary(op, 0, 1)}
	numCols := 1
	valNode := -1
	if sink == SinkSumI64 || sink == SinkMinMaxSumCount {
		nodes = append(nodes, ColRef(1))
		numCols = 2
		valNode = 3
	}
	return &Program{
		Nodes:      nodes,
		NumCols:    numCols,
		FilterNode: 2,
		ValueNode:  valNode,
		GroupCol:   -1,
		Sink:       sink,
	}
}

func makeI64BetweenStencil(sink SinkKind) *Program {
	nodes := []Node{ColRef(0), ParamI64(0), ParamI64(1), Ternary(OpBetween, 0, 1, 2)}
	numCols := 1
	valNode := -1
	if sink == SinkSumI64 || sink == SinkMinMaxSumCount {
		nodes = append(nodes, ColRef(1))
		numCols = 2
		valNode = 4
	}
	return &Program{
		Nodes:      nodes,
		NumCols:    numCols,
		FilterNode: 3,
		ValueNode:  valNode,
		GroupCol:   -1,
		Sink:       sink,
	}
}

func makeI64ConjStencil(kind int, sink SinkKind) *Program {
	op0, op1 := OpGt, OpLt
	if kind == 1 {
		op0, op1 = OpEq, OpGe
	}
	nodes := []Node{
		ColRef(0),
		ParamI64(0),
		Binary(op0, 0, 1),
		ColRef(1),
		ParamI64(1),
		Binary(op1, 3, 4),
		Binary(OpAnd, 2, 5),
	}
	return &Program{
		Nodes:      nodes,
		NumCols:    2,
		FilterNode: 6,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       sink,
	}
}

func makeI64ConjMultiStencil(kind int, sink SinkKind) *Program {
	var nodes []Node
	numCols := 3
	switch kind {
	case 0: // col0 == $0 AND col1 == $1 AND col2 > $2
		nodes = []Node{
			ColRef(0), ParamI64(0), Binary(OpEq, 0, 1),
			ColRef(1), ParamI64(1), Binary(OpEq, 3, 4),
			ColRef(2), ParamI64(2), Binary(OpGt, 6, 7),
			Binary(OpAnd, 2, 5),
			Binary(OpAnd, 9, 8),
		}
	case 1: // col0 == $0 AND col1 == $1 AND col2 IS NULL
		nodes = []Node{
			ColRef(0), ParamI64(0), Binary(OpEq, 0, 1),
			ColRef(1), ParamI64(1), Binary(OpEq, 3, 4),
			ColRef(2), Unary(OpIsNull, 6),
			Binary(OpAnd, 2, 5),
			Binary(OpAnd, 8, 7),
		}
	case 2: // col0 == $0 AND col1 > $1 AND col2 < $2
		nodes = []Node{
			ColRef(0), ParamI64(0), Binary(OpEq, 0, 1),
			ColRef(1), ParamI64(1), Binary(OpGt, 3, 4),
			ColRef(2), ParamI64(2), Binary(OpLt, 6, 7),
			Binary(OpAnd, 2, 5),
			Binary(OpAnd, 9, 8),
		}
	default: // col0 == $0 AND col1 == $1 AND col2 == $2 AND col3 > $3
		numCols = 4
		nodes = []Node{
			ColRef(0), ParamI64(0), Binary(OpEq, 0, 1),
			ColRef(1), ParamI64(1), Binary(OpEq, 3, 4),
			ColRef(2), ParamI64(2), Binary(OpEq, 6, 7),
			ColRef(3), ParamI64(3), Binary(OpGt, 9, 10),
			Binary(OpAnd, 2, 5),
			Binary(OpAnd, 12, 8),
			Binary(OpAnd, 13, 11),
		}
	}
	return &Program{
		Nodes:      nodes,
		NumCols:    numCols,
		FilterNode: len(nodes) - 1,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       sink,
	}
}

func makeI64NullStencil(kind int, sink SinkKind) *Program {
	var nodes []Node
	numCols := 1
	switch kind {
	case 0: // col0 IS NULL
		nodes = []Node{ColRef(0), Unary(OpIsNull, 0)}
	case 1: // col0 IS NOT NULL
		nodes = []Node{ColRef(0), Unary(OpIsNotNull, 0)}
	case 2: // col0 == $0 AND col1 IS NULL
		numCols = 2
		nodes = []Node{
			ColRef(0), ParamI64(0), Binary(OpEq, 0, 1),
			ColRef(1), Unary(OpIsNull, 3),
			Binary(OpAnd, 2, 4),
		}
	default: // col0 == $0 AND col1 IS NOT NULL
		numCols = 2
		nodes = []Node{
			ColRef(0), ParamI64(0), Binary(OpEq, 0, 1),
			ColRef(1), Unary(OpIsNotNull, 3),
			Binary(OpAnd, 2, 4),
		}
	}
	return &Program{
		Nodes:      nodes,
		NumCols:    numCols,
		FilterNode: len(nodes) - 1,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       sink,
	}
}

func makeI64BitsetConjStencil(kind int, sink SinkKind) *Program {
	var probe Node
	if kind == 0 {
		probe = BitsetLookup(3)
	} else {
		probe = BitsetSlot(0, 3)
	}
	nodes := []Node{
		ColRef(0), ParamI64(0), Binary(OpEq, 0, 1),
		ColRef(1), probe,
		Binary(OpAnd, 2, 4),
	}
	return &Program{
		Nodes:      nodes,
		NumCols:    2,
		FilterNode: 5,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       sink,
	}
}

func makeI64ArithCmpStencil(kind int, sink SinkKind) *Program {
	var nodes []Node
	var fltIdx int
	if kind == 0 { // (col0 + col1) > $0
		nodes = []Node{
			ColRef(0), ColRef(1), Binary(OpAdd, 0, 1),
			ParamI64(0), Binary(OpGt, 2, 3),
		}
		fltIdx = 4
	} else { // (col0 * $0 + col1) > $1
		nodes = []Node{
			ColRef(0), ParamI64(0), Binary(OpMul, 0, 1),
			ColRef(1), Binary(OpAdd, 2, 3),
			ParamI64(1), Binary(OpGt, 4, 5),
		}
		fltIdx = 6
	}
	valNode := -1
	if sink == SinkSumI64 || sink == SinkMinMaxSumCount {
		nodes = append(nodes, ColRef(1))
		valNode = len(nodes) - 1
	}
	return &Program{
		Nodes:      nodes,
		NumCols:    2,
		FilterNode: fltIdx,
		ValueNode:  valNode,
		GroupCol:   -1,
		Sink:       sink,
	}
}

func makeF64CmpStencil(op Op, sink SinkKind) *Program {
	nodes := []Node{F64ColRef(0), ParamF64(0), Binary(op, 0, 1)}
	numCols := 1
	valNode := -1
	if sink == SinkSumF64 {
		nodes = append(nodes, F64ColRef(1))
		numCols = 2
		valNode = 3
	}
	return &Program{
		Nodes:      nodes,
		NumCols:    numCols,
		FilterNode: 2,
		ValueNode:  valNode,
		GroupCol:   -1,
		Sink:       sink,
		FloatMode:  FloatStrict,
	}
}

// Count returns the total number of stencils registered in b.
func (b *StencilBank) Count() int {
	if b == nil {
		return 0
	}
	return b.count
}

// NativeCount returns how many stencils execute verified native W^X machine code.
func (b *StencilBank) NativeCount() int {
	if b == nil {
		return 0
	}
	return b.nativeCount
}

// SlabBytes returns the retained executable mapping bytes in b's backing CodeCache.
func (b *StencilBank) SlabBytes() int {
	if b == nil || b.cache == nil {
		return 0
	}
	return b.cache.UsedBytes()
}

// Close releases all stencil handles and closes b's owned CodeCache (if any).
// Idempotent and safe on a nil receiver.
func (b *StencilBank) Close() error {
	if b == nil || !b.closed.CompareAndSwap(false, true) {
		return nil
	}
	for i := range b.all {
		if h := b.all[i]; h != nil {
			h.Release()
		}
	}
	if b.ownsCache && b.cache != nil {
		return b.cache.Close()
	}
	return nil
}

// Match performs a lock-free, zero-allocation O(1) structural match of p
// against the pre-verified stencil bank.
//
// Both literal forms (OpConstI64/OpF64Const) and canonical parameterized forms
// (OpParamI64/OpParamF64 with slots 0 and 1) are matched. For literal matches,
// the extracted values are returned in paramsI64/paramsF64 so callers bind them
// onto EvalInput before calling cp.Eval. For parameterized matches, callers pass
// their existing EvalInput.ParamsI64/ParamsF64 unchanged.
func (b *StencilBank) Match(p *Program) (cp *CompiledProgram, paramsI64 [MaxParams]int64, paramsF64 [MaxParams]float64, ok bool) {
	cp, paramsI64, paramsF64, _, ok = b.matchInternal(p)
	return cp, paramsI64, paramsF64, ok
}

// Eval evaluates p directly through a pre-verified stencil when p matches.
// Returns matched=false, err=nil on a miss so callers can fall through to cold
// compilation. When p uses literals, a stack copy of in carries the bound
// parameters so caller memory is never mutated.
func (b *StencilBank) Eval(p *Program, in *EvalInput, res *EvalResult) (matched bool, err error) {
	cp, pi, pf, isLit, ok := b.matchInternal(p)
	if !ok {
		return false, nil
	}
	if in == nil || res == nil {
		return true, ErrBounds
	}
	if isLit {
		inCopy := *in
		inCopy.ParamsI64 = pi
		inCopy.ParamsF64 = pf
		return true, cp.Eval(&inCopy, res)
	}
	return true, cp.Eval(in, res)
}

func (b *StencilBank) matchInternal(p *Program) (cp *CompiledProgram, paramsI64 [MaxParams]int64, paramsF64 [MaxParams]float64, isLit, ok bool) {
	if b == nil || p == nil || b.closed.Load() {
		return nil, paramsI64, paramsF64, false, false
	}
	if p.HasGroupCol2 || len(p.Aggs) != 0 || p.NumCols < 1 || p.NumCols > MaxCols {
		return nil, paramsI64, paramsF64, false, false
	}
	nodes := p.Nodes
	nLen := len(nodes)
	if nLen == 0 || nLen > MaxOps || p.FilterNode < 0 || p.FilterNode >= nLen {
		return nil, paramsI64, paramsF64, false, false
	}
	if p.FloatMode > FloatReproducible {
		return nil, paramsI64, paramsF64, false, false
	}

	flt := &nodes[p.FilterNode]
	switch flt.Op {
	case OpEq, OpNe, OpLt, OpLe, OpGt, OpGe:
		si, needVal := matchI64Sink(p.Sink)
		if si >= 0 && matchValueNode(p, needVal, OpColRef, 1) && (!needVal || p.NumCols >= 2) {
			if oi, val, lit, matched := matchI64CmpCol0(nodes, p.FilterNode, flt); matched {
				if lit {
					paramsI64[0] = val
				}
				return b.i64Cmp[oi][si], paramsI64, paramsF64, lit, true
			}
		}
		asi, aNeedVal := matchArithSink(p.Sink)
		if asi >= 0 && p.NumCols >= 2 && matchValueNode(p, aNeedVal, OpColRef, 1) {
			if kind, v0, v1, lit, matched := matchI64ArithCmp(nodes, p.FilterNode, flt); matched {
				if lit {
					paramsI64[0] = v0
					paramsI64[1] = v1
				}
				return b.i64ArithCmp[kind][asi], paramsI64, paramsF64, lit, true
			}
		}
		return nil, paramsI64, paramsF64, false, false

	case OpIsNull, OpIsNotNull:
		si := matchConjSink(p.Sink)
		if si < 0 || p.ValueNode != -1 || !isColRef(nodes, int(flt.A), p.FilterNode, OpColRef, 0) {
			return nil, paramsI64, paramsF64, false, false
		}
		kind := 0
		if flt.Op == OpIsNotNull {
			kind = 1
		}
		return b.i64Null[kind][si], paramsI64, paramsF64, false, true

	case OpBetween:
		si, needVal := matchI64Sink(p.Sink)
		if si < 0 || !matchValueNode(p, needVal, OpColRef, 1) {
			return nil, paramsI64, paramsF64, false, false
		}
		if needVal && p.NumCols < 2 {
			return nil, paramsI64, paramsF64, false, false
		}
		lo, hi, lit, matched := matchI64BetweenCol0(nodes, p.FilterNode, flt)
		if !matched {
			return nil, paramsI64, paramsF64, false, false
		}
		if lit {
			paramsI64[0] = lo
			paramsI64[1] = hi
		}
		return b.i64Between[si], paramsI64, paramsF64, lit, true

	case OpAnd:
		return b.matchAndFilter(p, nodes, siOrNeg(p), paramsI64, paramsF64)

	case OpF64Gt, OpF64Ge, OpF64Lt, OpF64Le, OpF64Eq:
		si, needVal := matchF64Sink(p.Sink)
		if si < 0 || !matchValueNode(p, needVal, OpF64ColRef, 1) {
			return nil, paramsI64, paramsF64, false, false
		}
		if needVal && p.NumCols < 2 {
			return nil, paramsI64, paramsF64, false, false
		}
		oi, val, lit, matched := matchF64CmpCol0(nodes, p.FilterNode, flt)
		if !matched {
			return nil, paramsI64, paramsF64, false, false
		}
		if lit {
			paramsF64[0] = val
		}
		if needVal && p.FloatMode == FloatFast {
			return b.f64CmpFast[oi], paramsI64, paramsF64, lit, true
		}
		if needVal && p.FloatMode != FloatStrict {
			return nil, paramsI64, paramsF64, false, false
		}
		return b.f64Cmp[oi][si], paramsI64, paramsF64, lit, true

	default:
		return nil, paramsI64, paramsF64, false, false
	}
}

func matchI64Sink(sink SinkKind) (idx int, needVal bool) {
	switch sink {
	case SinkCount:
		return 0, false
	case SinkSumI64:
		return 1, true
	case SinkMinMaxSumCount:
		return 2, true
	case SinkFilterIndices:
		return 3, false
	case SinkFilterBitmask:
		return 4, false
	default:
		return -1, false
	}
}

func matchConjSink(sink SinkKind) int {
	switch sink {
	case SinkCount:
		return 0
	case SinkFilterIndices:
		return 1
	case SinkFilterBitmask:
		return 2
	default:
		return -1
	}
}

func matchArithSink(sink SinkKind) (idx int, needVal bool) {
	switch sink {
	case SinkCount:
		return 0, false
	case SinkSumI64:
		return 1, true
	case SinkMinMaxSumCount:
		return 2, true
	default:
		return -1, false
	}
}

func siOrNeg(p *Program) int {
	if p.ValueNode != -1 || p.NumCols < 2 {
		return -1
	}
	return matchConjSink(p.Sink)
}

func (b *StencilBank) matchAndFilter(p *Program, nodes []Node, si int, paramsI64 [MaxParams]int64, paramsF64 [MaxParams]float64) (cp *CompiledProgram, outI64 [MaxParams]int64, outF64 [MaxParams]float64, isLit, ok bool) {
	if si < 0 {
		return nil, outI64, outF64, false, false
	}
	var leaves [4]int
	nLeaves := flattenAndLeaves(nodes, p.FilterNode, &leaves)
	switch nLeaves {
	case 2:
		l0, l1 := leaves[0], leaves[1]
		if kind, v0, v1, lit, matched := matchI64ConjPair(nodes, l0, l1); matched {
			if lit {
				paramsI64[0] = v0
				paramsI64[1] = v1
			}
			return b.i64Conj[kind][si], paramsI64, paramsF64, lit, true
		}
		if kind, v0, v1, lit, matched := matchI64ConjPair(nodes, l1, l0); matched {
			if lit {
				paramsI64[0] = v0
				paramsI64[1] = v1
			}
			return b.i64Conj[kind][si], paramsI64, paramsF64, lit, true
		}
		if kind, v0, lit, matched := matchI64NullConj(nodes, l0, l1); matched {
			if lit {
				paramsI64[0] = v0
			}
			return b.i64Null[2+kind][si], paramsI64, paramsF64, lit, true
		}
		if kind, v0, lit, matched := matchI64BitsetConj(nodes, l0, l1); matched {
			if lit {
				paramsI64[0] = v0
			}
			return b.i64BitsetConj[kind][si], paramsI64, paramsF64, lit, true
		}
	case 3:
		if p.NumCols < 3 {
			return nil, outI64, outF64, false, false
		}
		if kind, vals, lit, matched := matchI64Conj3(nodes, leaves[:3]); matched {
			if lit {
				paramsI64[0] = vals[0]
				paramsI64[1] = vals[1]
				paramsI64[2] = vals[2]
			}
			return b.i64ConjMulti[kind][si], paramsI64, paramsF64, lit, true
		}
	case 4:
		if p.NumCols < 4 {
			return nil, outI64, outF64, false, false
		}
		if vals, lit, matched := matchI64Conj4(nodes, leaves[:4]); matched {
			if lit {
				paramsI64[0] = vals[0]
				paramsI64[1] = vals[1]
				paramsI64[2] = vals[2]
				paramsI64[3] = vals[3]
			}
			return b.i64ConjMulti[3][si], paramsI64, paramsF64, lit, true
		}
	}
	return nil, outI64, outF64, false, false
}

// flattenAndLeaves iteratively flattens an OpAnd tree of at most 4 leaves
// without recursion or heap allocation. Returns 0 if malformed or > 4 leaves.
func flattenAndLeaves(nodes []Node, root int, out *[4]int) int {
	type frame struct{ idx, limit int }
	var stack [4]frame
	sp := 1
	stack[0] = frame{idx: root, limit: len(nodes)}
	count := 0
	for sp > 0 {
		sp--
		f := stack[sp]
		if f.idx < 0 || f.idx >= f.limit {
			return 0
		}
		n := &nodes[f.idx]
		if n.Op == OpAnd {
			if count+sp+2 > 4 {
				return 0
			}
			stack[sp] = frame{idx: int(n.B), limit: f.idx}
			stack[sp+1] = frame{idx: int(n.A), limit: f.idx}
			sp += 2
			continue
		}
		if count >= 4 {
			return 0
		}
		out[count] = f.idx
		count++
	}
	return count
}

func matchF64Sink(sink SinkKind) (idx int, needVal bool) {
	switch sink {
	case SinkCount:
		return 0, false
	case SinkSumF64:
		return 1, true
	default:
		return -1, false
	}
}

func matchValueNode(p *Program, needVal bool, colOp Op, col uint8) bool {
	if !needVal {
		return p.ValueNode == -1
	}
	if p.ValueNode < 0 || p.ValueNode >= len(p.Nodes) {
		return false
	}
	vn := &p.Nodes[p.ValueNode]
	return vn.Op == colOp && vn.Col == col
}

func i64CmpOpIndex(op Op) int {
	switch op {
	case OpEq:
		return 0
	case OpNe:
		return 1
	case OpLt:
		return 2
	case OpLe:
		return 3
	case OpGt:
		return 4
	case OpGe:
		return 5
	default:
		return -1
	}
}

func flipCmpOp(op Op) Op {
	switch op {
	case OpEq:
		return OpEq
	case OpNe:
		return OpNe
	case OpLt:
		return OpGt
	case OpLe:
		return OpGe
	case OpGt:
		return OpLt
	case OpGe:
		return OpLe
	case OpF64Eq:
		return OpF64Eq
	case OpF64Lt:
		return OpF64Gt
	case OpF64Le:
		return OpF64Ge
	case OpF64Gt:
		return OpF64Lt
	case OpF64Ge:
		return OpF64Le
	default:
		return OpInvalid
	}
}

func f64CmpOpIndex(op Op) int {
	switch op {
	case OpF64Gt:
		return 0
	case OpF64Ge:
		return 1
	case OpF64Lt:
		return 2
	case OpF64Le:
		return 3
	case OpF64Eq:
		return 4
	default:
		return -1
	}
}

func matchI64Atom(nodes []Node, idx, limit int, wantParamSlot int64) (val int64, isLit, ok bool) {
	if idx < 0 || idx >= limit {
		return 0, false, false
	}
	n := &nodes[idx]
	switch n.Op {
	case OpConstI64:
		return n.Imm, true, true
	case OpParamI64:
		if n.Imm == wantParamSlot {
			return 0, false, true
		}
	}
	return 0, false, false
}

func matchF64Atom(nodes []Node, idx, limit int, wantParamSlot int64) (val float64, isLit, ok bool) {
	if idx < 0 || idx >= limit {
		return 0, false, false
	}
	n := &nodes[idx]
	switch n.Op {
	case OpF64Const:
		return math.Float64frombits(uint64(n.Imm)), true, true
	case OpParamF64:
		if n.Imm == wantParamSlot {
			return 0, false, true
		}
	}
	return 0, false, false
}

func isColRef(nodes []Node, idx, limit int, op Op, col uint8) bool {
	if idx < 0 || idx >= limit {
		return false
	}
	n := &nodes[idx]
	return n.Op == op && n.Col == col
}

func matchI64CmpCol(nodes []Node, cmpIdx int, cmp *Node, col uint8, paramSlot int64) (op Op, val int64, isLit, ok bool) {
	a, b := int(cmp.A), int(cmp.B)
	if isColRef(nodes, a, cmpIdx, OpColRef, col) {
		val, isLit, ok = matchI64Atom(nodes, b, cmpIdx, paramSlot)
		return cmp.Op, val, isLit, ok
	}
	if isColRef(nodes, b, cmpIdx, OpColRef, col) {
		flipped := flipCmpOp(cmp.Op)
		if flipped == OpInvalid {
			return OpInvalid, 0, false, false
		}
		val, isLit, ok = matchI64Atom(nodes, a, cmpIdx, paramSlot)
		return flipped, val, isLit, ok
	}
	return OpInvalid, 0, false, false
}

func matchI64CmpCol0(nodes []Node, cmpIdx int, cmp *Node) (opIdx int, val int64, isLit, ok bool) {
	op, val, isLit, ok := matchI64CmpCol(nodes, cmpIdx, cmp, 0, 0)
	if !ok {
		return -1, 0, false, false
	}
	oi := i64CmpOpIndex(op)
	if oi < 0 {
		return -1, 0, false, false
	}
	return oi, val, isLit, true
}

func matchI64BetweenCol0(nodes []Node, idx int, btw *Node) (lo, hi int64, isLit, ok bool) {
	if !isColRef(nodes, int(btw.A), idx, OpColRef, 0) {
		return 0, 0, false, false
	}
	loVal, loLit, okLo := matchI64Atom(nodes, int(btw.B), idx, 0)
	if !okLo {
		return 0, 0, false, false
	}
	hiVal, hiLit, okHi := matchI64Atom(nodes, int(btw.C), idx, 1)
	if !okHi || loLit != hiLit {
		return 0, 0, false, false
	}
	return loVal, hiVal, loLit, true
}

func matchI64Conj(nodes []Node, andIdx int, andNode *Node) (kind int, v0, v1 int64, isLit, ok bool) {
	a, b := int(andNode.A), int(andNode.B)
	if a < 0 || a >= andIdx || b < 0 || b >= andIdx {
		return -1, 0, 0, false, false
	}
	if kind, v0, v1, isLit, ok = matchI64ConjPair(nodes, a, b); ok {
		return kind, v0, v1, isLit, true
	}
	return matchI64ConjPair(nodes, b, a)
}

func matchI64ConjPair(nodes []Node, leftIdx, rightIdx int) (kind int, v0, v1 int64, isLit, ok bool) {
	op0, val0, lit0, ok0 := matchI64CmpCol(nodes, leftIdx, &nodes[leftIdx], 0, 0)
	if !ok0 {
		return -1, 0, 0, false, false
	}
	op1, val1, lit1, ok1 := matchI64CmpCol(nodes, rightIdx, &nodes[rightIdx], 1, 1)
	if !ok1 || lit0 != lit1 {
		return -1, 0, 0, false, false
	}
	switch {
	case op0 == OpGt && op1 == OpLt:
		return 0, val0, val1, lit0, true
	case op0 == OpEq && op1 == OpGe:
		return 1, val0, val1, lit0, true
	default:
		return -1, 0, 0, false, false
	}
}

func matchI64NullConj(nodes []Node, l0, l1 int) (kind int, v0 int64, isLit, ok bool) {
	if kind, v0, isLit, ok = matchI64NullConjPair(nodes, l0, l1); ok {
		return kind, v0, isLit, true
	}
	return matchI64NullConjPair(nodes, l1, l0)
}

func matchI64NullConjPair(nodes []Node, cmpIdx, nullIdx int) (kind int, v0 int64, isLit, ok bool) {
	op0, val0, lit0, ok0 := matchI64CmpCol(nodes, cmpIdx, &nodes[cmpIdx], 0, 0)
	if !ok0 || op0 != OpEq {
		return -1, 0, false, false
	}
	nn := &nodes[nullIdx]
	switch nn.Op {
	case OpIsNull:
		if isColRef(nodes, int(nn.A), nullIdx, OpColRef, 1) {
			return 0, val0, lit0, true
		}
	case OpIsNotNull:
		if isColRef(nodes, int(nn.A), nullIdx, OpColRef, 1) {
			return 1, val0, lit0, true
		}
	}
	return -1, 0, false, false
}

func matchI64BitsetConj(nodes []Node, l0, l1 int) (kind int, v0 int64, isLit, ok bool) {
	if kind, v0, isLit, ok = matchI64BitsetConjPair(nodes, l0, l1); ok {
		return kind, v0, isLit, true
	}
	return matchI64BitsetConjPair(nodes, l1, l0)
}

func matchI64BitsetConjPair(nodes []Node, cmpIdx, bsIdx int) (kind int, v0 int64, isLit, ok bool) {
	op0, val0, lit0, ok0 := matchI64CmpCol(nodes, cmpIdx, &nodes[cmpIdx], 0, 0)
	if !ok0 || op0 != OpEq {
		return -1, 0, false, false
	}
	bs := &nodes[bsIdx]
	switch bs.Op {
	case OpBitsetLookup:
		if isColRef(nodes, int(bs.A), bsIdx, OpColRef, 1) {
			return 0, val0, lit0, true
		}
	case OpBitsetSlot:
		if bs.Imm == 0 && isColRef(nodes, int(bs.A), bsIdx, OpColRef, 1) {
			return 1, val0, lit0, true
		}
	}
	return -1, 0, false, false
}

func matchI64Conj3(nodes []Node, leaves []int) (kind int, vals [3]int64, isLit, ok bool) {
	// Kind 0: col0 == $0 AND col1 == $1 AND col2 > $2
	// Kind 1: col0 == $0 AND col1 == $1 AND col2 IS NULL
	// Kind 2: col0 == $0 AND col1 > $1 AND col2 < $2
	var seen uint8
	var ops [3]Op
	var lits [3]bool
	var isNull2 bool
	for _, li := range leaves {
		n := &nodes[li]
		if n.Op == OpIsNull {
			if seen&4 != 0 || !isColRef(nodes, int(n.A), li, OpColRef, 2) {
				return -1, vals, false, false
			}
			seen |= 4
			isNull2 = true
			continue
		}
		matched := false
		for col := range 3 {
			bit := uint8(1) << uint(col)
			if seen&bit != 0 {
				continue
			}
			op, v, lit, okC := matchI64CmpCol(nodes, li, n, uint8(col), int64(col))
			if okC {
				seen |= bit
				ops[col] = op
				vals[col] = v
				lits[col] = lit
				matched = true
				break
			}
		}
		if !matched {
			return -1, vals, false, false
		}
	}
	if seen != 0b111 || ops[0] != OpEq {
		return -1, vals, false, false
	}
	if isNull2 {
		if ops[1] == OpEq && lits[0] == lits[1] {
			return 1, vals, lits[0], true
		}
		return -1, vals, false, false
	}
	if lits[0] != lits[1] || lits[1] != lits[2] {
		return -1, vals, false, false
	}
	switch {
	case ops[1] == OpEq && ops[2] == OpGt:
		return 0, vals, lits[0], true
	case ops[1] == OpGt && ops[2] == OpLt:
		return 2, vals, lits[0], true
	default:
		return -1, vals, false, false
	}
}

func matchI64Conj4(nodes []Node, leaves []int) (vals [4]int64, isLit, ok bool) {
	// col0 == $0 AND col1 == $1 AND col2 == $2 AND col3 > $3
	var seen uint8
	var ops [4]Op
	var lits [4]bool
	for _, li := range leaves {
		n := &nodes[li]
		matched := false
		for col := range 4 {
			bit := uint8(1) << uint(col)
			if seen&bit != 0 {
				continue
			}
			op, v, lit, okC := matchI64CmpCol(nodes, li, n, uint8(col), int64(col))
			if okC {
				seen |= bit
				ops[col] = op
				vals[col] = v
				lits[col] = lit
				matched = true
				break
			}
		}
		if !matched {
			return vals, false, false
		}
	}
	if seen != 0b1111 || ops[0] != OpEq || ops[1] != OpEq || ops[2] != OpEq || ops[3] != OpGt {
		return vals, false, false
	}
	if lits[0] != lits[1] || lits[1] != lits[2] || lits[2] != lits[3] {
		return vals, false, false
	}
	return vals, lits[0], true
}

func matchI64ArithCmp(nodes []Node, cmpIdx int, cmp *Node) (kind int, v0, v1 int64, isLit, ok bool) {
	a, b := int(cmp.A), int(cmp.B)
	if kind, v0, v1, isLit, ok = matchI64ArithCmpDir(nodes, cmpIdx, cmp.Op, a, b); ok {
		return kind, v0, v1, isLit, true
	}
	return matchI64ArithCmpDir(nodes, cmpIdx, flipCmpOp(cmp.Op), b, a)
}

func matchI64ArithCmpDir(nodes []Node, cmpIdx int, op Op, exprIdx, rhsIdx int) (kind int, v0, v1 int64, isLit, ok bool) {
	if op != OpGt || exprIdx < 0 || exprIdx >= cmpIdx {
		return -1, 0, 0, false, false
	}
	expr := &nodes[exprIdx]
	if expr.Op != OpAdd {
		return -1, 0, 0, false, false
	}
	ea, eb := int(expr.A), int(expr.B)
	// Kind 0: (col0 + col1) > $0
	if (isColRef(nodes, ea, exprIdx, OpColRef, 0) && isColRef(nodes, eb, exprIdx, OpColRef, 1)) ||
		(isColRef(nodes, eb, exprIdx, OpColRef, 0) && isColRef(nodes, ea, exprIdx, OpColRef, 1)) {
		rhsVal, rhsLit, okR := matchI64Atom(nodes, rhsIdx, cmpIdx, 0)
		if !okR {
			return -1, 0, 0, false, false
		}
		return 0, rhsVal, 0, rhsLit, true
	}
	// Kind 1: (col0 * $0 + col1) > $1
	var mulIdx int
	if isColRef(nodes, eb, exprIdx, OpColRef, 1) && ea >= 0 && ea < exprIdx {
		mulIdx = ea
	} else if isColRef(nodes, ea, exprIdx, OpColRef, 1) && eb >= 0 && eb < exprIdx {
		mulIdx = eb
	} else {
		return -1, 0, 0, false, false
	}
	mul := &nodes[mulIdx]
	if mul.Op != OpMul {
		return -1, 0, 0, false, false
	}
	var mulVal int64
	var mulLit, okM bool
	if isColRef(nodes, int(mul.A), mulIdx, OpColRef, 0) {
		mulVal, mulLit, okM = matchI64Atom(nodes, int(mul.B), mulIdx, 0)
	} else if isColRef(nodes, int(mul.B), mulIdx, OpColRef, 0) {
		mulVal, mulLit, okM = matchI64Atom(nodes, int(mul.A), mulIdx, 0)
	}
	if !okM {
		return -1, 0, 0, false, false
	}
	rhsVal, rhsLit, okR := matchI64Atom(nodes, rhsIdx, cmpIdx, 1)
	if !okR || mulLit != rhsLit {
		return -1, 0, 0, false, false
	}
	return 1, mulVal, rhsVal, rhsLit, true
}

func matchF64CmpCol0(nodes []Node, cmpIdx int, cmp *Node) (opIdx int, val float64, isLit, ok bool) {
	a, b := int(cmp.A), int(cmp.B)
	var op Op
	var lit bool
	var okAtom bool
	if isColRef(nodes, a, cmpIdx, OpF64ColRef, 0) {
		op = cmp.Op
		val, lit, okAtom = matchF64Atom(nodes, b, cmpIdx, 0)
	} else if isColRef(nodes, b, cmpIdx, OpF64ColRef, 0) {
		op = flipCmpOp(cmp.Op)
		if op == OpInvalid {
			return -1, 0, false, false
		}
		val, lit, okAtom = matchF64Atom(nodes, a, cmpIdx, 0)
	} else {
		return -1, 0, false, false
	}
	if !okAtom {
		return -1, 0, false, false
	}
	oi := f64CmpOpIndex(op)
	if oi < 0 {
		return -1, 0, false, false
	}
	return oi, val, lit, true
}
