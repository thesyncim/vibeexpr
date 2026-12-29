package exprjit

import (
	"math"
	"sync/atomic"

	"github.com/thesyncim/vibemem/memlife"
)

const (
	stencilI64CmpOpCount = 6 // Eq, Ne, Lt, Le, Gt, Ge
	stencilI64SinkCount  = 5 // Count, SumI64, MinMaxSumCount, FilterIndices, FilterBitmask
	stencilConjKindCount = 2 // (col0 > $0 AND col1 < $1), (col0 == $0 AND col1 >= $1)
	stencilConjSinkCount = 3 // Count, FilterIndices, FilterBitmask
	stencilF64CmpOpCount = 5 // F64Gt, F64Ge, F64Lt, F64Le, F64Eq
	stencilF64SinkCount  = 2 // Count, SumF64

	// TotalStencilBankCount is the exact number of pre-verified stencils in StencilBank.
	TotalStencilBankCount = stencilI64CmpOpCount*stencilI64SinkCount +
		stencilI64SinkCount +
		stencilConjKindCount*stencilConjSinkCount +
		stencilF64CmpOpCount*stencilF64SinkCount
)

var (
	stencilI64CmpOps = [stencilI64CmpOpCount]Op{OpEq, OpNe, OpLt, OpLe, OpGt, OpGe}
	stencilI64Sinks  = [stencilI64SinkCount]SinkKind{
		SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterIndices, SinkFilterBitmask,
	}
	stencilConjSinks = [stencilConjSinkCount]SinkKind{
		SinkCount, SinkFilterIndices, SinkFilterBitmask,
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

	i64Cmp     [stencilI64CmpOpCount][stencilI64SinkCount]*CompiledProgram
	i64Between [stencilI64SinkCount]*CompiledProgram
	i64Conj    [stencilConjKindCount][stencilConjSinkCount]*CompiledProgram
	f64Cmp     [stencilF64CmpOpCount][stencilF64SinkCount]*CompiledProgram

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
	for oi := range stencilF64CmpOpCount {
		for si := range stencilF64SinkCount {
			b.f64Cmp[oi][si] = handles[idx]
			idx++
		}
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
	for _, op := range stencilF64CmpOps {
		for _, sink := range stencilF64Sinks {
			progs = append(progs, makeF64CmpStencil(op, sink))
		}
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
		if si < 0 || !matchValueNode(p, needVal, OpColRef, 1) {
			return nil, paramsI64, paramsF64, false, false
		}
		if needVal && p.NumCols < 2 {
			return nil, paramsI64, paramsF64, false, false
		}
		oi, val, lit, matched := matchI64CmpCol0(nodes, p.FilterNode, flt)
		if !matched {
			return nil, paramsI64, paramsF64, false, false
		}
		if lit {
			paramsI64[0] = val
		}
		return b.i64Cmp[oi][si], paramsI64, paramsF64, lit, true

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
		si := matchConjSink(p.Sink)
		if si < 0 || p.ValueNode != -1 || p.NumCols < 2 {
			return nil, paramsI64, paramsF64, false, false
		}
		kind, v0, v1, lit, matched := matchI64Conj(nodes, p.FilterNode, flt)
		if !matched {
			return nil, paramsI64, paramsF64, false, false
		}
		if lit {
			paramsI64[0] = v0
			paramsI64[1] = v1
		}
		return b.i64Conj[kind][si], paramsI64, paramsF64, lit, true

	case OpF64Gt, OpF64Ge, OpF64Lt, OpF64Le, OpF64Eq:
		si, needVal := matchF64Sink(p.Sink)
		if si < 0 || !matchValueNode(p, needVal, OpF64ColRef, 1) {
			return nil, paramsI64, paramsF64, false, false
		}
		if needVal && (p.NumCols < 2 || p.FloatMode != FloatStrict) {
			return nil, paramsI64, paramsF64, false, false
		}
		oi, val, lit, matched := matchF64CmpCol0(nodes, p.FilterNode, flt)
		if !matched {
			return nil, paramsI64, paramsF64, false, false
		}
		if lit {
			paramsF64[0] = val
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
