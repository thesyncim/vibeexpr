package exprjit

// Builder is a zero-allocation stack-backed SSA DAG builder for database
// planners and low-level integrations. It eliminates manual node-index bookkeeping
// while writing directly into a fixed [MaxOps]Node array.
type Builder struct {
	nodes    [MaxOps]Node
	len      int
	numCols  int
	groupCol int
	maxGrp   int
	aggs     [MaxAggs]AggSpec
	aggLen   int
	err      error
}

// Reset clears the builder for reuse with zero heap allocations.
func (b *Builder) Reset(numCols int) {
	b.len = 0
	b.numCols = numCols
	b.groupCol = -1
	b.maxGrp = 0
	b.aggLen = 0
	b.err = nil
}

// Err returns the first error encountered while appending nodes or aggregates.
func (b *Builder) Err() error { return b.err }

// Len returns the number of SSA nodes emitted so far.
func (b *Builder) Len() int { return b.len }

// Emit appends n and returns its SSA node index.
func (b *Builder) Emit(n Node) int32 {
	if b.err != nil {
		return -1
	}
	if b.len >= MaxOps {
		b.err = ErrInvalidIR
		return -1
	}
	idx := int32(b.len)
	b.nodes[b.len] = n
	b.len++
	return idx
}

func (b *Builder) Col(col uint8) int32      { return b.Emit(ColRef(col)) }
func (b *Builder) F64Col(col uint8) int32   { return b.Emit(F64ColRef(col)) }
func (b *Builder) ConstI64(v int64) int32   { return b.Emit(ConstI64(v)) }
func (b *Builder) ConstF64(v float64) int32 { return b.Emit(F64Const(v)) }
func (b *Builder) ParamI64(slot int) int32  { return b.Emit(ParamI64(slot)) }
func (b *Builder) ParamF64(slot int) int32  { return b.Emit(ParamF64(slot)) }

func (b *Builder) Unary(op Op, a int32) int32           { return b.Emit(Unary(op, a)) }
func (b *Builder) Binary(op Op, a, c int32) int32       { return b.Emit(Binary(op, a, c)) }
func (b *Builder) Ternary(op Op, a, c, d int32) int32   { return b.Emit(Ternary(op, a, c, d)) }
func (b *Builder) BitsetLookup(a int32) int32           { return b.Emit(BitsetLookup(a)) }
func (b *Builder) BitsetSlot(slot uint8, a int32) int32 { return b.Emit(BitsetSlot(slot, a)) }
func (b *Builder) InBitset64(a int32, base int64, mask uint64) int32 {
	return b.Emit(InBitset64(a, base, mask))
}

// AddAgg appends an aggregate specification for SinkMultiAgg.
func (b *Builder) AddAgg(op AggOp, valNode int32) {
	if b.err != nil {
		return
	}
	if b.aggLen >= MaxAggs {
		b.err = ErrInvalidIR
		return
	}
	b.aggs[b.aggLen] = AggSpec{Op: op, ValueNode: valNode}
	b.aggLen++
}

// SetGroup configures the grouping column and optional bounded MaxGroups.
func (b *Builder) SetGroup(col, maxGroups int) {
	b.groupCol = col
	b.maxGrp = maxGroups
}

// Program returns a Program borrowing b's internal node and aggregate slices.
// Valid until the next Reset/Emit/AddAgg call (0 heap allocations).
func (b *Builder) Program(sink SinkKind, filterNode, valueNode int32) (Program, error) {
	if b.err != nil {
		return Program{}, b.err
	}
	p := Program{
		Nodes:      b.nodes[:b.len],
		NumCols:    b.numCols,
		FilterNode: int(filterNode),
		ValueNode:  int(valueNode),
		GroupCol:   b.groupCol,
		MaxGroups:  b.maxGrp,
		Sink:       sink,
	}
	if b.aggLen > 0 {
		p.Aggs = b.aggs[:b.aggLen]
	}
	return p, nil
}
