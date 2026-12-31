package exprjit

import (
	"math"
	"math/bits"
)

// ColRange supplies per-column min/max zone-map bounds and nullability metadata
// for sound abstract-interpretation partial evaluation.
// For float64 columns, MinF64/MaxF64/HasNaN are consulted only when HasF64 is true;
// when HasF64 is false, float64 columns conservatively assume [-Inf, +Inf] with possible NaN.
type ColRange struct {
	Min      int64
	Max      int64
	HasNulls bool
	HasF64   bool
	MinF64   float64
	MaxF64   float64
	HasNaN   bool
}

// BlockStatus classifies the static outcome of evaluating a program's filter
// predicate against a block's zone-map ranges.
type BlockStatus uint8

const (
	// BlockPartial means some rows may match and some may be filtered out.
	BlockPartial BlockStatus = iota
	// BlockSkip proves zero rows can pass the filter (0 ns whole-block skip).
	BlockSkip
	// BlockAllMatch proves every row passes the filter (filter node removed).
	BlockAllMatch
)

type nullState uint8

const (
	nsMaybe nullState = iota
	nsNever
)

type ivRange struct {
	lo, hi int64
}

func fullRange() ivRange { return ivRange{lo: math.MinInt64, hi: math.MaxInt64} }

func addRange(a, b ivRange) ivRange {
	if (b.lo > 0 && a.lo > math.MaxInt64-b.lo) || (b.lo < 0 && a.lo < math.MinInt64-b.lo) {
		return fullRange()
	}
	if (b.hi > 0 && a.hi > math.MaxInt64-b.hi) || (b.hi < 0 && a.hi < math.MinInt64-b.hi) {
		return fullRange()
	}
	lo := a.lo + b.lo
	hi := a.hi + b.hi
	if lo > hi {
		return fullRange()
	}
	return ivRange{lo: lo, hi: hi}
}

func subRange(a, b ivRange) ivRange {
	if (b.hi < 0 && a.lo > math.MaxInt64+b.hi) || (b.hi > 0 && a.lo < math.MinInt64+b.hi) {
		return fullRange()
	}
	if (b.lo < 0 && a.hi > math.MaxInt64+b.lo) || (b.lo > 0 && a.hi < math.MinInt64+b.lo) {
		return fullRange()
	}
	lo := a.lo - b.hi
	hi := a.hi - b.lo
	if lo > hi {
		return fullRange()
	}
	return ivRange{lo: lo, hi: hi}
}

func negRange(a ivRange) ivRange {
	if a.lo == math.MinInt64 {
		return fullRange()
	}
	return ivRange{lo: -a.hi, hi: -a.lo}
}

func mulCheckedI64(a, b int64) (int64, bool) {
	if a == 0 || b == 0 {
		return 0, true
	}
	if a == -1 && b == math.MinInt64 || b == -1 && a == math.MinInt64 {
		return 0, false
	}
	p := a * b
	if p/a != b {
		return 0, false
	}
	return p, true
}

func mulRange(a, b ivRange) ivRange {
	p1, ok1 := mulCheckedI64(a.lo, b.lo)
	p2, ok2 := mulCheckedI64(a.lo, b.hi)
	p3, ok3 := mulCheckedI64(a.hi, b.lo)
	p4, ok4 := mulCheckedI64(a.hi, b.hi)
	if !ok1 || !ok2 || !ok3 || !ok4 {
		return fullRange()
	}
	return ivRange{lo: min(p1, p2, p3, p4), hi: max(p1, p2, p3, p4)}
}

func inSetRange(r ivRange, base int64, mask uint64) (alwaysTrue, alwaysFalse bool) {
	if mask == 0 {
		return false, true
	}
	// Reject modular wraparound across MaxInt64 -> MinInt64 conservatively.
	if base > math.MaxInt64-63 {
		return false, false
	}
	tz := int64(bits.TrailingZeros64(mask))
	lz := int64(bits.LeadingZeros64(mask))
	minHit := base + tz
	maxHit := base + (63 - lz)
	if r.hi < minHit || r.lo > maxHit {
		return false, true
	}
	if r.lo >= base && r.hi <= base+63 {
		width := uint(r.hi - r.lo + 1)
		var sub uint64
		if width == 64 {
			sub = ^uint64(0)
		} else {
			sub = ((uint64(1) << width) - 1) << uint(r.lo-base)
		}
		if (mask & sub) == 0 {
			return false, true
		}
		if (mask & sub) == sub {
			return true, false
		}
	}
	return false, false
}

func isCommutativeOp(op Op) bool {
	if op <= OpInvalid || op >= opMax {
		return false
	}
	return opMeta[op].Commutative
}

// swapCmpOp reverses the operands of an integer comparison. Equality and
// inequality are symmetric.
func swapCmpOp(op Op) Op {
	switch op {
	case OpLt:
		return OpGt
	case OpLe:
		return OpGe
	case OpGt:
		return OpLt
	case OpGe:
		return OpLe
	default:
		return op
	}
}

func invertCmpOp(op Op) (Op, bool) {
	switch op {
	case OpEq:
		return OpNe, true
	case OpNe:
		return OpEq, true
	case OpLt:
		return OpGe, true
	case OpLe:
		return OpGt, true
	case OpGt:
		return OpLe, true
	case OpGe:
		return OpLt, true
	}
	return OpInvalid, false
}

func isPow2I64(v int64) (int64, bool) {
	if v > 1 && (v&(v-1)) == 0 {
		return int64(bits.TrailingZeros64(uint64(v))), true
	}
	return 0, false
}

func foldBinaryConst(op Op, a, b int64) (int64, bool) {
	switch op {
	case OpAdd:
		return a + b, true
	case OpSub:
		return a - b, true
	case OpMul:
		return a * b, true
	case OpBitAnd:
		return a & b, true
	case OpBitOr:
		return a | b, true
	case OpBitXor:
		return a ^ b, true
	case OpShl:
		return a << (uint64(b) & 63), true
	case OpShr:
		return a >> (uint64(b) & 63), true
	case OpEq:
		if a == b {
			return 1, true
		}
		return 0, true
	case OpNe:
		if a != b {
			return 1, true
		}
		return 0, true
	case OpLt:
		if a < b {
			return 1, true
		}
		return 0, true
	case OpLe:
		if a <= b {
			return 1, true
		}
		return 0, true
	case OpGt:
		if a > b {
			return 1, true
		}
		return 0, true
	case OpGe:
		if a >= b {
			return 1, true
		}
		return 0, true
	case OpAnd:
		return a & b, true
	case OpOr:
		if a != 0 || b != 0 {
			return 1, true
		}
		return 0, true
	case OpMin2:
		if a <= b {
			return a, true
		}
		return b, true
	case OpMax2:
		if a >= b {
			return a, true
		}
		return b, true
	}
	return 0, false
}

type f64Range struct {
	lo, hi float64
	mayNaN bool
}

func f64FullRange() f64Range {
	return f64Range{lo: math.Inf(-1), hi: math.Inf(1), mayNaN: true}
}

func f64AddRange(a, b f64Range) f64Range {
	if math.IsNaN(a.lo) || math.IsNaN(a.hi) || math.IsNaN(b.lo) || math.IsNaN(b.hi) ||
		math.IsInf(a.lo, 0) || math.IsInf(a.hi, 0) || math.IsInf(b.lo, 0) || math.IsInf(b.hi, 0) {
		return f64FullRange()
	}
	lo := a.lo + b.lo
	hi := a.hi + b.hi
	if math.IsNaN(lo) || math.IsNaN(hi) || lo > hi {
		return f64FullRange()
	}
	return f64Range{lo: lo, hi: hi, mayNaN: a.mayNaN || b.mayNaN}
}

func f64SubRange(a, b f64Range) f64Range {
	if math.IsNaN(a.lo) || math.IsNaN(a.hi) || math.IsNaN(b.lo) || math.IsNaN(b.hi) ||
		math.IsInf(a.lo, 0) || math.IsInf(a.hi, 0) || math.IsInf(b.lo, 0) || math.IsInf(b.hi, 0) {
		return f64FullRange()
	}
	lo := a.lo - b.hi
	hi := a.hi - b.lo
	if math.IsNaN(lo) || math.IsNaN(hi) || lo > hi {
		return f64FullRange()
	}
	return f64Range{lo: lo, hi: hi, mayNaN: a.mayNaN || b.mayNaN}
}

func f64MulRange(a, b f64Range) f64Range {
	if math.IsNaN(a.lo) || math.IsNaN(a.hi) || math.IsNaN(b.lo) || math.IsNaN(b.hi) ||
		math.IsInf(a.lo, 0) || math.IsInf(a.hi, 0) || math.IsInf(b.lo, 0) || math.IsInf(b.hi, 0) {
		return f64FullRange()
	}
	p1 := a.lo * b.lo
	p2 := a.lo * b.hi
	p3 := a.hi * b.lo
	p4 := a.hi * b.hi
	if math.IsNaN(p1) || math.IsNaN(p2) || math.IsNaN(p3) || math.IsNaN(p4) {
		return f64FullRange()
	}
	return f64Range{lo: min(p1, p2, p3, p4), hi: max(p1, p2, p3, p4), mayNaN: a.mayNaN || b.mayNaN}
}

func f64NegRange(a f64Range) f64Range {
	if math.IsNaN(a.lo) || math.IsNaN(a.hi) {
		return f64FullRange()
	}
	return f64Range{lo: -a.hi, hi: -a.lo, mayNaN: a.mayNaN}
}

func f64AbsRange(a f64Range) f64Range {
	if math.IsNaN(a.lo) || math.IsNaN(a.hi) {
		return f64FullRange()
	}
	if a.lo >= 0 {
		return a
	}
	if a.hi <= 0 {
		return f64Range{lo: -a.hi, hi: -a.lo, mayNaN: a.mayNaN}
	}
	return f64Range{lo: 0, hi: max(-a.lo, a.hi), mayNaN: a.mayNaN}
}

func f64SqrtRange(a f64Range) f64Range {
	if math.IsNaN(a.lo) || math.IsNaN(a.hi) || a.hi < 0 {
		return f64FullRange()
	}
	if a.lo < 0 {
		return f64Range{lo: 0, hi: math.Sqrt(a.hi), mayNaN: true}
	}
	return f64Range{lo: math.Sqrt(a.lo), hi: math.Sqrt(a.hi), mayNaN: a.mayNaN}
}

func f64DivRange(a, b f64Range) f64Range {
	if math.IsNaN(a.lo) || math.IsNaN(a.hi) || math.IsNaN(b.lo) || math.IsNaN(b.hi) ||
		math.IsInf(a.lo, 0) || math.IsInf(a.hi, 0) || math.IsInf(b.lo, 0) || math.IsInf(b.hi, 0) {
		return f64FullRange()
	}
	if b.lo <= 0 && b.hi >= 0 {
		return f64FullRange()
	}
	q1 := a.lo / b.lo
	q2 := a.lo / b.hi
	q3 := a.hi / b.lo
	q4 := a.hi / b.hi
	if math.IsNaN(q1) || math.IsNaN(q2) || math.IsNaN(q3) || math.IsNaN(q4) {
		return f64FullRange()
	}
	return f64Range{lo: min(q1, q2, q3, q4), hi: max(q1, q2, q3, q4), mayNaN: a.mayNaN || b.mayNaN}
}

func f64UnionRange(a, b f64Range) f64Range {
	if math.IsNaN(a.lo) || math.IsNaN(a.hi) || math.IsNaN(b.lo) || math.IsNaN(b.hi) {
		return f64FullRange()
	}
	return f64Range{lo: min(a.lo, b.lo), hi: max(a.hi, b.hi), mayNaN: a.mayNaN || b.mayNaN}
}

// exactPow2ReciprocalF64 returns the exact normal finite IEEE-754 reciprocal of
// d = ±2^exp (exp != 0) when both d and 1/d are normal finite powers of two.
// Rejects 0, ±1, subnormals, ±Inf, NaN, and 2^1023 (whose reciprocal is subnormal).
func exactPow2ReciprocalF64(d float64) (float64, bool) {
	b := math.Float64bits(d)
	frac := b & ((uint64(1) << 52) - 1)
	rawExp := int((b >> 52) & 0x7FF)
	if frac != 0 || rawExp == 0 || rawExp == 0x7FF {
		return 0, false
	}
	exp := rawExp - 1023
	if exp == 0 || -exp < -1022 || -exp > 1022 {
		return 0, false
	}
	inv := math.Copysign(math.Ldexp(1.0, -exp), d)
	invBits := math.Float64bits(inv)
	invExp := int((invBits >> 52) & 0x7FF)
	if invExp == 0 || invExp == 0x7FF || (invBits&((uint64(1)<<52)-1)) != 0 {
		return 0, false
	}
	return inv, true
}

func foldF64BinaryConst(op Op, a, b float64) (uint64, bool) {
	switch op {
	case OpF64Add:
		return math.Float64bits(a + b), true
	case OpF64Sub:
		return math.Float64bits(a - b), true
	case OpF64Mul:
		return math.Float64bits(a * b), true
	case OpF64Div:
		return math.Float64bits(a / b), true
	case OpF64Min2:
		if a <= b {
			return math.Float64bits(a), true
		}
		return math.Float64bits(b), true
	case OpF64Max2:
		if a >= b {
			return math.Float64bits(a), true
		}
		return math.Float64bits(b), true
	}
	return 0, false
}

func foldF64CmpConst(op Op, a, b float64) (int64, bool) {
	switch op {
	case OpF64Eq:
		return b2i64(a == b), true
	case OpF64Ne:
		return b2i64(a != b), true
	case OpF64Lt:
		return b2i64(a < b), true
	case OpF64Le:
		return b2i64(a <= b), true
	case OpF64Gt:
		return b2i64(a > b), true
	case OpF64Ge:
		return b2i64(a >= b), true
	}
	return 0, false
}

func isMultiAggSink(s SinkKind) bool {
	return s == SinkMultiAgg || s == SinkHashGroupMultiAgg || s == SinkGroupMultiAgg
}

// Optimize performs 3VL-exact constant folding, bit-exact IEEE-754 float64
// simplification, algebraic simplification, strength reduction, OpEq OR-chain
// -> OpInBitset64 collapsing, hash-consed CSE, and dead-code elimination
// without losing any SQL NULL semantics.
// Returns a newly allocated optimized copy of p.
func Optimize(p *Program) (*Program, error) {
	if err := p.verify(nil, true); err != nil {
		return nil, err
	}
	out, _ := p.optimizedCopy(nil)
	return out, nil
}

func (p *Program) optimizedCopy(ranges []ColRange) (*Program, BlockStatus) {
	var buf [MaxOps]Node
	out, status := p.optimizeCore(ranges, buf[:0])
	owned := out.clone()
	return &owned, status
}

// OptimizeInto runs Optimize into caller-provided node storage with 0 allocs warm.
func (p *Program) OptimizeInto(dstNodes []Node) (Program, error) {
	if p == nil || len(p.Nodes) == 0 || len(p.Nodes) > MaxOps {
		return Program{}, ErrInvalidIR
	}
	if cap(dstNodes) < MaxOps {
		dstNodes = make([]Node, 0, MaxOps)
	}
	out, _ := p.optimizeCore(nil, dstNodes[:0])
	return out, nil
}

// PartialEval performs sound zone-map interval and nullability propagation
// over vp. Returns BlockSkip when the filter is provably false-or-null for
// every row, BlockAllMatch when the filter is provably true for every row
// (and removes the filter node), or BlockPartial with a simplified program.
func (vp *VerifiedProgram) PartialEval(ranges []ColRange) (*Program, BlockStatus) {
	if vp == nil {
		return nil, BlockPartial
	}
	return vp.Program.optimizedCopy(ranges)
}

// PartialEvalInto executes PartialEval using caller-owned node storage with 0 allocs warm.
func PartialEvalInto(vp *VerifiedProgram, ranges []ColRange, dstNodes []Node) (Program, BlockStatus) {
	if vp == nil {
		return Program{}, BlockPartial
	}
	if cap(dstNodes) < MaxOps {
		dstNodes = make([]Node, 0, MaxOps)
	}
	return vp.Program.optimizeCore(ranges, dstNodes[:0])
}

func hashNodeKey(n Node) uint32 {
	h := uint64(n.Op)*0x9e3779b97f4a7c15 ^
		uint64(n.Col)*0x517cc1b727220a95 ^
		uint64(uint32(n.A))*0xbf58476d1ce4e5b9 ^
		uint64(uint32(n.B))*0x94d049bb133111eb ^
		uint64(uint32(n.C))*0xd6e8feb86659fd93 ^
		uint64(n.Imm)*0xa0761d6478bd642f ^
		n.Mask*0xe7037ed1a0b428db
	h ^= h >> 33
	return uint32(h)
}

const cseSize = 2 * MaxOps // power of two, at most half full

// The optimizer holds one canonical DAG and its inferred int64/float64 facts.
// Source and destination may share storage, so only compact writes to dst.
type optimizer struct {
	work      [MaxOps]Node
	workTypes [MaxOps]ValueType
	remap     [MaxOps]int32
	isConst   [MaxOps]bool
	constVal  [MaxOps]int64
	nState    [MaxOps]nullState
	ivs       [MaxOps]ivRange
	f64s      [MaxOps]f64Range
	alwaysFN  [MaxOps]bool // provably false or NULL on every row (sound for FilterNode -> BlockSkip)
	cseSlots  [cseSize]int32
	workLen   int
	live      [MaxOps]bool
}

func (p *Program) optimizeCore(ranges []ColRange, dstNodes []Node) (Program, BlockStatus) {
	if !p.canOptimize() {
		if p.canCSEOnly() {
			return p.cseOnlyCore(dstNodes), BlockPartial
		}
		return p.copyInto(dstNodes), BlockPartial
	}
	var o optimizer
	for i := range o.cseSlots {
		o.cseSlots[i] = -1
	}
	for i, n := range p.Nodes {
		idx := o.fold(n.remapped(&o.remap), ranges)
		if idx < 0 { // Synthetic nodes would exceed the verifier's limit.
			return p.copyInto(dstNodes), BlockPartial
		}
		o.remap[i] = idx
	}
	out, status := o.roots(*p)
	return o.compact(out, dstNodes), status
}

func (p *Program) canCSEOnly() bool {
	if len(p.Nodes) == 0 || len(p.Nodes) > MaxOps {
		return false
	}
	for i := range p.Nodes {
		op := p.Nodes[i].Op
		if op <= OpInvalid || op >= opMax {
			return false
		}
	}
	return true
}

// cseOnlyCore runs exact hash-consed CSE + dead-code elimination without algebraic
// folding so special-semantics ops (bitset/prefix/hash/NullIf/IsDistinctFrom)
// remain strictly untouched while duplicate pure DAG nodes are still coalesced.
func (p *Program) cseOnlyCore(dstNodes []Node) Program {
	var o optimizer
	for i := range o.cseSlots {
		o.cseSlots[i] = -1
	}
	for i, n := range p.Nodes {
		rn := n.remapped(&o.remap)
		idx := o.insertWork(rn, opMeta[rn.Op].RetType, nsMaybe, fullRange(), false, 0, false)
		if idx < 0 {
			return p.copyInto(dstNodes)
		}
		o.remap[i] = idx
	}
	out := *p
	if out.FilterNode >= 0 {
		out.FilterNode = int(o.remap[out.FilterNode])
	}
	if out.ValueNode >= 0 {
		out.ValueNode = int(o.remap[out.ValueNode])
	}
	return o.compact(out, dstNodes)
}

func (p *Program) copyInto(dst []Node) Program {
	out := *p
	out.Nodes = append(dst[:0], p.Nodes...)
	return out
}

func (p *Program) canOptimize() bool {
	// Semi-join bitmap probe, prefix, hash, and special NULL-semantics ops
	// bypass algebraic rewrites cleanly.
	for i := range p.Nodes {
		op := p.Nodes[i].Op
		if op <= OpInvalid || op >= opMax {
			return false
		}
		switch op {
		case OpBitsetLookup, OpBitsetSlot, OpPrefixEq, OpPrefixLt, OpHashMix64, OpNullIf, OpIsDistinctFrom:
			return false
		}
	}
	return true
}

func (n Node) remapped(indices *[MaxOps]int32) Node {
	if n.A >= 0 {
		n.A = indices[n.A]
	}
	if n.B >= 0 {
		n.B = indices[n.B]
	}
	if n.C >= 0 {
		n.C = indices[n.C]
	}
	return n
}

func (o *optimizer) insertWork(n Node, tp ValueType, ns nullState, iv ivRange, hasC bool, cVal int64, afn bool) int32 {
	if isCommutativeOp(n.Op) && n.B < n.A {
		n.A, n.B = n.B, n.A
	}
	// Hash-consed CSE lookup (exact node equality).
	h := hashNodeKey(n) & (cseSize - 1)
	for {
		slot := o.cseSlots[h]
		if slot < 0 {
			break
		}
		if o.work[slot] == n && o.workTypes[slot] == tp {
			return slot
		}
		h = (h + 1) & (cseSize - 1)
	}
	if o.workLen >= MaxOps {
		return -1
	}
	idx := int32(o.workLen)
	o.work[o.workLen] = n
	o.workTypes[o.workLen] = tp
	o.nState[o.workLen] = ns
	o.ivs[o.workLen] = iv
	o.isConst[o.workLen] = hasC
	o.constVal[o.workLen] = cVal
	o.alwaysFN[o.workLen] = afn
	o.workLen++
	o.cseSlots[h] = idx
	return idx
}

func (o *optimizer) emitConst(v int64) int32 {
	return o.insertWork(ConstI64(v), TypeInt64, nsNever, ivRange{lo: v, hi: v}, true, v, v == 0)
}

func (o *optimizer) emitF64Const(rawBits uint64) int32 {
	v := math.Float64frombits(rawBits)
	idx := o.insertWork(Node{Op: OpF64Const, Imm: int64(rawBits), A: -1, B: -1, C: -1}, TypeFloat64, nsNever, fullRange(), true, int64(rawBits), false)
	if idx >= 0 {
		o.f64s[idx] = f64Range{lo: v, hi: v, mayNaN: math.IsNaN(v)}
	}
	return idx
}

func (o *optimizer) keepF64(n Node, ns nullState, r f64Range) int32 {
	if o.workLen+4 >= MaxOps {
		return -1
	}
	idx := o.insertWork(n, TypeFloat64, ns, fullRange(), false, 0, false)
	if idx >= 0 {
		o.f64s[idx] = r
	}
	return idx
}

func (o *optimizer) emitBoolConst(v int64) int32 {
	// Keep a strict TypeBool node for FilterNode / boolean contexts.
	if v != 0 {
		c0 := o.emitConst(0)
		return o.insertWork(Binary(OpEq, c0, c0), TypeBool, nsNever, ivRange{lo: 1, hi: 1}, true, 1, false)
	}
	c0 := o.emitConst(0)
	c1 := o.emitConst(1)
	return o.insertWork(Binary(OpEq, c0, c1), TypeBool, nsNever, ivRange{lo: 0, hi: 0}, true, 0, true)
}

func (o *optimizer) keep(n Node, tp ValueType, ns nullState, iv ivRange, afn bool) int32 {
	// Reserve space for subsequent constant and range rewrites.
	if o.workLen+4 >= MaxOps {
		return -1
	}
	return o.insertWork(n, tp, ns, iv, false, 0, afn)
}

func (o *optimizer) roots(out Program) (Program, BlockStatus) {
	status := BlockPartial
	if out.FilterNode >= 0 {
		rf := o.remap[out.FilterNode]
		out.FilterNode = int(rf)
		if o.isConst[rf] && o.nState[rf] == nsNever {
			if o.constVal[rf] != 0 {
				out.FilterNode = -1
				status = BlockAllMatch
			} else {
				status = BlockSkip
			}
		} else if o.alwaysFN[rf] {
			status = BlockSkip
		}
	} else {
		status = BlockAllMatch
	}
	if out.ValueNode >= 0 {
		out.ValueNode = int(o.remap[out.ValueNode])
	}
	return out, status
}

func (o *optimizer) mark(idx int32) {
	if idx < 0 || o.live[idx] {
		return
	}
	o.live[idx] = true
	wn := o.work[idx]
	o.mark(wn.A)
	o.mark(wn.B)
	o.mark(wn.C)
}

func (o *optimizer) compact(out Program, dstNodes []Node) Program {
	// Dead-code elimination (DCE): keep only nodes reachable from live roots.
	if out.FilterNode >= 0 {
		o.mark(int32(out.FilterNode))
	}
	if out.ValueNode >= 0 && sinkMeta[out.Sink].NeedsValue {
		o.mark(int32(out.ValueNode))
	}
	if isMultiAggSink(out.Sink) {
		for _, a := range out.Aggs {
			if a.ValueNode >= 0 {
				o.mark(o.remap[a.ValueNode])
			}
		}
	}

	var indices [MaxOps]int32
	dst := dstNodes[:0]
	for i := range o.workLen {
		if o.live[i] {
			indices[i] = int32(len(dst))
			dst = append(dst, o.work[i].remapped(&indices))
		}
	}
	if len(dst) == 0 {
		dst = append(dst, ConstI64(0))
	}
	if out.FilterNode >= 0 {
		out.FilterNode = int(indices[out.FilterNode])
	}
	if out.ValueNode >= 0 {
		out.ValueNode = int(indices[out.ValueNode])
	}
	if isMultiAggSink(out.Sink) && len(out.Aggs) > 0 {
		aggs := make([]AggSpec, len(out.Aggs))
		for i, a := range out.Aggs {
			if a.ValueNode >= 0 {
				a.ValueNode = indices[o.remap[a.ValueNode]]
			}
			aggs[i] = a
		}
		out.Aggs = aggs
	}
	out.Nodes = dst
	return out
}
