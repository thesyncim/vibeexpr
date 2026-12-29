package dsl

import (
	"fmt"
	"math"
	"strings"

	exprjit "github.com/thesyncim/vibeexpr"
)

// AggKind selects an aggregation function.
type AggKind uint8

const (
	aggNone AggKind = iota
	aggCount
	aggCountOf
	aggSum
	aggMin
	aggMax
	aggAvg
)

// Agg specifies one aggregate inside Query.Aggregate.
type Agg struct {
	kind AggKind
	raw  any
}

// Count specifies COUNT(*).
func Count() Agg { return Agg{kind: aggCount} }

// CountOf specifies COUNT(expr), counting non-NULL rows for expr.
func CountOf(expr any) Agg { return Agg{kind: aggCountOf, raw: expr} }

// Sum specifies SUM(expr).
func Sum(expr any) Agg { return Agg{kind: aggSum, raw: expr} }

// Min specifies MIN(expr).
func Min(expr any) Agg { return Agg{kind: aggMin, raw: expr} }

// Max specifies MAX(expr).
func Max(expr any) Agg { return Agg{kind: aggMax, raw: expr} }

// Avg specifies AVG(expr).
// On scalar queries Avg lowers to SinkMinMaxSumCount / SinkMinMaxSumCountF64.
// Inside MultiAgg Avg lowers to AggSumI64 / AggSumF64 (which tracks both Sum and Count).
func Avg(expr any) Agg { return Agg{kind: aggAvg, raw: expr} }

type queryKind uint8

const (
	qkDefaultFilter queryKind = iota // SinkFilterIndices when no terminal op specified
	qkFilter
	qkFilterBitmask
	qkSingleAgg
	qkMultiAgg
	qkProjectI64
	qkProjectF64
)

// Query is an immutable declarative query specification compiled to an exprjit.Program.
type Query struct {
	filter       *exprNode
	kind         queryKind
	singleAgg    Agg
	aggs         []Agg
	hasGroup     bool
	groupCol     string
	hasGroupCol2 bool
	groupCol2    string
	projExpr     any
	floatMode    exprjit.FloatMode
}

// NewQuery returns an empty Query accepting all rows.
func NewQuery() *Query { return &Query{} }

// Where begins a Query filtered by pred.
func Where(pred Expr[bool]) *Query {
	return &Query{filter: pred.root()}
}

// GroupBy begins a grouped Query keyed by an int64 column.
func GroupBy(col Column[int64]) *Query {
	return &Query{hasGroup: true, groupCol: col.name}
}

// GroupBy2 begins a composite 2-column grouped Query keyed by two int64 columns.
func GroupBy2(c1, c2 Column[int64]) *Query {
	return &Query{hasGroup: true, groupCol: c1.name, hasGroupCol2: true, groupCol2: c2.name}
}

// ProjectI64 begins a Query projecting an int64 expression.
func ProjectI64(expr any) *Query {
	return &Query{kind: qkProjectI64, projExpr: expr}
}

// ProjectF64 begins a Query projecting a float64 expression.
func ProjectF64(expr any) *Query {
	return &Query{kind: qkProjectF64, projExpr: expr}
}

func (q *Query) clone() *Query {
	if q == nil {
		return &Query{}
	}
	c := *q
	if len(q.aggs) > 0 {
		c.aggs = make([]Agg, len(q.aggs))
		copy(c.aggs, q.aggs)
	}
	return &c
}

// WithFloatMode selects floating-point reduction semantics for the query.
func (q *Query) WithFloatMode(mode exprjit.FloatMode) *Query {
	c := q.clone()
	c.floatMode = mode
	return c
}

// Where adds a filter predicate. Calling Where multiple times combines
// predicates with logical AND.
func (q *Query) Where(pred Expr[bool]) *Query {
	c := q.clone()
	p := pred.root()
	if c.filter == nil {
		c.filter = p
	} else {
		c.filter = &exprNode{kind: nodeBinary, op: eopAnd, typ: exprjit.TypeBool, a: c.filter, b: p}
	}
	return c
}

// GroupBy groups rows by an int64 column.
func (q *Query) GroupBy(col Column[int64]) *Query {
	c := q.clone()
	c.hasGroup = true
	c.groupCol = col.name
	c.hasGroupCol2 = false
	c.groupCol2 = ""
	return c
}

// GroupBy2 groups rows by two composite int64 columns.
func (q *Query) GroupBy2(c1, c2 Column[int64]) *Query {
	c := q.clone()
	c.hasGroup = true
	c.groupCol = c1.name
	c.hasGroupCol2 = true
	c.groupCol2 = c2.name
	return c
}

// Count selects COUNT(*) as the query terminal operator.
func (q *Query) Count() *Query {
	c := q.clone()
	c.kind = qkSingleAgg
	c.singleAgg = Count()
	c.aggs = nil
	return c
}

// CountOf selects COUNT(expr) as the query terminal operator.
func (q *Query) CountOf(expr any) *Query {
	c := q.clone()
	c.kind = qkSingleAgg
	c.singleAgg = CountOf(expr)
	c.aggs = nil
	return c
}

// Sum selects SUM(expr) as the query terminal operator.
func (q *Query) Sum(expr any) *Query {
	c := q.clone()
	c.kind = qkSingleAgg
	c.singleAgg = Sum(expr)
	c.aggs = nil
	return c
}

// Min selects MIN(expr) as the query terminal operator.
func (q *Query) Min(expr any) *Query {
	c := q.clone()
	c.kind = qkSingleAgg
	c.singleAgg = Min(expr)
	c.aggs = nil
	return c
}

// Max selects MAX(expr) as the query terminal operator.
func (q *Query) Max(expr any) *Query {
	c := q.clone()
	c.kind = qkSingleAgg
	c.singleAgg = Max(expr)
	c.aggs = nil
	return c
}

// Avg selects AVG(expr) as the query terminal operator.
func (q *Query) Avg(expr any) *Query {
	c := q.clone()
	c.kind = qkSingleAgg
	c.singleAgg = Avg(expr)
	c.aggs = nil
	return c
}

// Aggregate selects one or more fused aggregates (SinkMultiAgg for ungrouped
// queries, or SinkHashGroupSum / SinkHashGroupMinMaxSumCount when grouped).
func (q *Query) Aggregate(aggs ...Agg) *Query {
	c := q.clone()
	c.kind = qkMultiAgg
	c.aggs = make([]Agg, len(aggs))
	copy(c.aggs, aggs)
	return c
}

// Filter explicitly selects SinkFilterIndices.
func (q *Query) Filter() *Query {
	c := q.clone()
	c.kind = qkFilter
	return c
}

// FilterBitmask selects SinkFilterBitmask.
func (q *Query) FilterBitmask() *Query {
	c := q.clone()
	c.kind = qkFilterBitmask
	return c
}

// ProjectI64 selects SinkProjectI64 for an int64 expression.
func (q *Query) ProjectI64(expr any) *Query {
	c := q.clone()
	c.kind = qkProjectI64
	c.projExpr = expr
	return c
}

// ProjectF64 selects SinkProjectF64 for a float64 expression.
func (q *Query) ProjectF64(expr any) *Query {
	c := q.clone()
	c.kind = qkProjectF64
	c.projExpr = expr
	return c
}

// Compile compiles q using the shared default Engine.
func (q *Query) Compile() (*Plan, error) {
	return getDefaultEngine().Compile(q)
}

// CompileWith compiles q using the provided Engine.
func (q *Query) CompileWith(e *Engine) (*Plan, error) {
	if e == nil {
		return nil, fmt.Errorf("dsl: nil engine")
	}
	return e.Compile(q)
}

// compiler is ephemeral compile-time state used solely inside Compile.
// Zero maps or AST nodes escape into the returned Plan.
type compiler struct {
	nodes     []exprjit.Node
	nodeTypes []exprjit.ValueType

	colSlots  map[string]int
	colTypes  [exprjit.MaxCols]exprjit.ValueType
	colNames  [exprjit.MaxCols]string
	numCols   int
	colNodes  [exprjit.MaxCols]int32
	hasColRef [exprjit.MaxCols]bool

	paramSlots  map[string]int
	paramTypes  [exprjit.MaxParams]exprjit.ValueType
	paramNames  [exprjit.MaxParams]string
	numParams   int
	paramNodes  [exprjit.MaxParams]int32
	hasParamRef [exprjit.MaxParams]bool

	exprMemo map[*exprNode]int32
	i64Memo  map[int64]int32
	f64Memo  map[uint64]int32
	zeroNode int32
	hasZero  bool
	oneNode  int32
	hasOne   bool
}

func newCompiler() *compiler {
	return &compiler{
		colSlots:   make(map[string]int),
		paramSlots: make(map[string]int),
		exprMemo:   make(map[*exprNode]int32),
		i64Memo:    make(map[int64]int32),
		f64Memo:    make(map[uint64]int32),
		zeroNode:   -1,
		oneNode:    -1,
	}
}

func (c *compiler) emit(n exprjit.Node, typ exprjit.ValueType) (int32, error) {
	if len(c.nodes) >= exprjit.MaxOps {
		return -1, fmt.Errorf("%w: expression exceeds MaxOps (%d)", exprjit.ErrInvalidIR, exprjit.MaxOps)
	}
	idx := int32(len(c.nodes))
	c.nodes = append(c.nodes, n)
	c.nodeTypes = append(c.nodeTypes, typ)
	return idx, nil
}

func (c *compiler) emitConstI64(v int64) (int32, error) {
	if idx, ok := c.i64Memo[v]; ok {
		return idx, nil
	}
	idx, err := c.emit(exprjit.ConstI64(v), exprjit.TypeInt64)
	if err != nil {
		return -1, err
	}
	c.i64Memo[v] = idx
	if v == 0 {
		c.zeroNode, c.hasZero = idx, true
	} else if v == 1 {
		c.oneNode, c.hasOne = idx, true
	}
	return idx, nil
}

func (c *compiler) emitConstF64Bits(bits uint64) (int32, error) {
	if idx, ok := c.f64Memo[bits]; ok {
		return idx, nil
	}
	idx, err := c.emit(exprjit.F64Const(math.Float64frombits(bits)), exprjit.TypeFloat64)
	if err != nil {
		return -1, err
	}
	c.f64Memo[bits] = idx
	return idx, nil
}

func (c *compiler) resolveColSlot(name string, typ exprjit.ValueType) (int, error) {
	if name == "" {
		return -1, fmt.Errorf("dsl: column name cannot be empty")
	}
	if slot, ok := c.colSlots[name]; ok {
		if c.colTypes[slot] != typ {
			return -1, fmt.Errorf("dsl: column %q referenced as both %s and %s", name, typeName(c.colTypes[slot]), typeName(typ))
		}
		return slot, nil
	}
	if c.numCols >= exprjit.MaxCols {
		return -1, fmt.Errorf("dsl: too many columns (max %d)", exprjit.MaxCols)
	}
	slot := c.numCols
	c.numCols++
	c.colSlots[name] = slot
	c.colNames[slot] = name
	c.colTypes[slot] = typ
	return slot, nil
}

func (c *compiler) resolveParamSlot(name string, typ exprjit.ValueType) (int, error) {
	if name == "" {
		return -1, fmt.Errorf("dsl: parameter name cannot be empty")
	}
	if slot, ok := c.paramSlots[name]; ok {
		if c.paramTypes[slot] != typ {
			return -1, fmt.Errorf("dsl: param %q referenced as both %s and %s", name, typeName(c.paramTypes[slot]), typeName(typ))
		}
		return slot, nil
	}
	if c.numParams >= exprjit.MaxParams {
		return -1, fmt.Errorf("dsl: too many parameters (max %d)", exprjit.MaxParams)
	}
	slot := c.numParams
	c.numParams++
	c.paramSlots[name] = slot
	c.paramNames[slot] = name
	c.paramTypes[slot] = typ
	return slot, nil
}

func (c *compiler) compileNode(n *exprNode) (int32, exprjit.ValueType, error) {
	if n == nil {
		return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: nil expression node")
	}
	if n.kind == nodeErr {
		return -1, exprjit.TypeInvalid, n.err
	}
	if idx, ok := c.exprMemo[n]; ok {
		return idx, c.nodeTypes[idx], nil
	}

	var idx int32
	var typ exprjit.ValueType
	var err error

	switch n.kind {
	case nodeCol:
		slot, serr := c.resolveColSlot(n.name, n.typ)
		if serr != nil {
			return -1, exprjit.TypeInvalid, serr
		}
		if c.hasColRef[slot] {
			idx = c.colNodes[slot]
			typ = c.nodeTypes[idx]
		} else {
			switch n.typ {
			case exprjit.TypeInt64:
				idx, err = c.emit(exprjit.ColRef(uint8(slot)), exprjit.TypeInt64)
				typ = exprjit.TypeInt64
			case exprjit.TypeFloat64:
				idx, err = c.emit(exprjit.F64ColRef(uint8(slot)), exprjit.TypeFloat64)
				typ = exprjit.TypeFloat64
			case exprjit.TypeBool:
				// Bool columns are stored as int64 0/1; convert with != 0 to preserve NULL.
				raw, rerr := c.emit(exprjit.ColRef(uint8(slot)), exprjit.TypeInt64)
				if rerr != nil {
					return -1, exprjit.TypeInvalid, rerr
				}
				zero, zerr := c.emitConstI64(0)
				if zerr != nil {
					return -1, exprjit.TypeInvalid, zerr
				}
				idx, err = c.emit(exprjit.Binary(exprjit.OpNe, raw, zero), exprjit.TypeBool)
				typ = exprjit.TypeBool
			default:
				return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: unsupported column type %s", typeName(n.typ))
			}
			if err != nil {
				return -1, exprjit.TypeInvalid, err
			}
			c.colNodes[slot] = idx
			c.hasColRef[slot] = true
		}

	case nodeParam:
		slot, serr := c.resolveParamSlot(n.name, n.typ)
		if serr != nil {
			return -1, exprjit.TypeInvalid, serr
		}
		if c.hasParamRef[slot] {
			idx = c.paramNodes[slot]
			typ = c.nodeTypes[idx]
		} else {
			switch n.typ {
			case exprjit.TypeInt64:
				idx, err = c.emit(exprjit.ParamI64(slot), exprjit.TypeInt64)
				typ = exprjit.TypeInt64
			case exprjit.TypeFloat64:
				idx, err = c.emit(exprjit.ParamF64(slot), exprjit.TypeFloat64)
				typ = exprjit.TypeFloat64
			default:
				return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: unsupported param type %s", typeName(n.typ))
			}
			if err != nil {
				return -1, exprjit.TypeInvalid, err
			}
			c.paramNodes[slot] = idx
			c.hasParamRef[slot] = true
		}

	case nodeConstI64:
		idx, err = c.emitConstI64(n.imm)
		typ = exprjit.TypeInt64

	case nodeConstF64:
		idx, err = c.emitConstF64Bits(uint64(n.imm))
		typ = exprjit.TypeFloat64

	case nodeConstBool:
		zero, zerr := c.emitConstI64(0)
		if zerr != nil {
			return -1, exprjit.TypeInvalid, zerr
		}
		if n.imm != 0 {
			idx, err = c.emit(exprjit.Binary(exprjit.OpEq, zero, zero), exprjit.TypeBool)
		} else {
			idx, err = c.emit(exprjit.Binary(exprjit.OpNe, zero, zero), exprjit.TypeBool)
		}
		typ = exprjit.TypeBool

	case nodeInBitset64:
		aIdx, aTyp, aerr := c.compileNode(n.a)
		if aerr != nil {
			return -1, exprjit.TypeInvalid, aerr
		}
		if aTyp != exprjit.TypeInt64 {
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: InBitset64 requires int64 operand, got %s", typeName(aTyp))
		}
		idx, err = c.emit(exprjit.InBitset64(aIdx, n.imm, n.mask), exprjit.TypeBool)
		typ = exprjit.TypeBool

	case nodeUnary:
		idx, typ, err = c.compileUnary(n)

	case nodeBinary:
		idx, typ, err = c.compileBinary(n)

	case nodeTernary:
		idx, typ, err = c.compileTernary(n)

	default:
		return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: invalid expression node kind %d", n.kind)
	}

	if err != nil {
		return -1, exprjit.TypeInvalid, err
	}
	c.exprMemo[n] = idx
	return idx, typ, nil
}

func (c *compiler) compileUnary(n *exprNode) (int32, exprjit.ValueType, error) {
	aIdx, aTyp, err := c.compileNode(n.a)
	if err != nil {
		return -1, exprjit.TypeInvalid, err
	}
	switch n.op {
	case eopNeg:
		switch aTyp {
		case exprjit.TypeInt64:
			idx, e := c.emit(exprjit.Unary(exprjit.OpNeg, aIdx), exprjit.TypeInt64)
			return idx, exprjit.TypeInt64, e
		case exprjit.TypeFloat64:
			idx, e := c.emit(exprjit.Unary(exprjit.OpF64Neg, aIdx), exprjit.TypeFloat64)
			return idx, exprjit.TypeFloat64, e
		default:
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: Neg requires int64 or float64, got %s", typeName(aTyp))
		}
	case eopAbs:
		switch aTyp {
		case exprjit.TypeInt64:
			idx, e := c.emit(exprjit.Unary(exprjit.OpAbs, aIdx), exprjit.TypeInt64)
			return idx, exprjit.TypeInt64, e
		case exprjit.TypeFloat64:
			idx, e := c.emit(exprjit.Unary(exprjit.OpF64Abs, aIdx), exprjit.TypeFloat64)
			return idx, exprjit.TypeFloat64, e
		default:
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: Abs requires int64 or float64, got %s", typeName(aTyp))
		}
	case eopSqrt:
		if aTyp != exprjit.TypeFloat64 {
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: Sqrt requires float64, got %s", typeName(aTyp))
		}
		idx, e := c.emit(exprjit.Unary(exprjit.OpF64Sqrt, aIdx), exprjit.TypeFloat64)
		return idx, exprjit.TypeFloat64, e
	case eopDivConst:
		if aTyp != exprjit.TypeInt64 {
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: DivConst requires int64, got %s", typeName(aTyp))
		}
		if n.imm == 0 {
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: DivConst divisor cannot be zero")
		}
		idx, e := c.emit(exprjit.Node{Op: exprjit.OpDivConst, A: aIdx, B: -1, C: -1, Imm: n.imm}, exprjit.TypeInt64)
		return idx, exprjit.TypeInt64, e
	case eopModConst:
		if aTyp != exprjit.TypeInt64 {
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: ModConst requires int64, got %s", typeName(aTyp))
		}
		if n.imm == 0 {
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: ModConst divisor cannot be zero")
		}
		idx, e := c.emit(exprjit.Node{Op: exprjit.OpModConst, A: aIdx, B: -1, C: -1, Imm: n.imm}, exprjit.TypeInt64)
		return idx, exprjit.TypeInt64, e
	case eopNot:
		if aTyp != exprjit.TypeBool {
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: Not requires bool, got %s", typeName(aTyp))
		}
		idx, e := c.emit(exprjit.Unary(exprjit.OpNot, aIdx), exprjit.TypeBool)
		return idx, exprjit.TypeBool, e
	case eopIsNull:
		switch aTyp {
		case exprjit.TypeFloat64:
			idx, e := c.emit(exprjit.Unary(exprjit.OpF64IsNull, aIdx), exprjit.TypeBool)
			return idx, exprjit.TypeBool, e
		case exprjit.TypeInt64, exprjit.TypeBool:
			idx, e := c.emit(exprjit.Unary(exprjit.OpIsNull, aIdx), exprjit.TypeBool)
			return idx, exprjit.TypeBool, e
		default:
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: IsNull unsupported type %s", typeName(aTyp))
		}
	case eopIsNotNull:
		switch aTyp {
		case exprjit.TypeFloat64:
			idx, e := c.emit(exprjit.Unary(exprjit.OpF64IsNotNull, aIdx), exprjit.TypeBool)
			return idx, exprjit.TypeBool, e
		case exprjit.TypeInt64, exprjit.TypeBool:
			idx, e := c.emit(exprjit.Unary(exprjit.OpIsNotNull, aIdx), exprjit.TypeBool)
			return idx, exprjit.TypeBool, e
		default:
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: IsNotNull unsupported type %s", typeName(aTyp))
		}
	case eopI64ToF64:
		if aTyp != exprjit.TypeInt64 {
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: ToFloat64 requires int64, got %s", typeName(aTyp))
		}
		idx, e := c.emit(exprjit.Unary(exprjit.OpI64ToF64, aIdx), exprjit.TypeFloat64)
		return idx, exprjit.TypeFloat64, e
	case eopF64ToI64Trunc:
		if aTyp != exprjit.TypeFloat64 {
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: ToInt64Trunc requires float64, got %s", typeName(aTyp))
		}
		idx, e := c.emit(exprjit.Unary(exprjit.OpF64ToI64Trunc, aIdx), exprjit.TypeInt64)
		return idx, exprjit.TypeInt64, e
	default:
		return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: unsupported unary op %d", n.op)
	}
}

func (c *compiler) compileBinary(n *exprNode) (int32, exprjit.ValueType, error) {
	aIdx, aTyp, err := c.compileNode(n.a)
	if err != nil {
		return -1, exprjit.TypeInvalid, err
	}
	bNode := n.b
	if bNode == nil {
		var serr error
		bNode, serr = resolveTypedOperand(n.rawB, aTyp)
		if serr != nil {
			return -1, exprjit.TypeInvalid, serr
		}
	}
	bIdx, bTyp, err := c.compileNode(bNode)
	if err != nil {
		return -1, exprjit.TypeInvalid, err
	}
	if aTyp != bTyp {
		return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: binary operand type mismatch: %s vs %s", typeName(aTyp), typeName(bTyp))
	}

	var op exprjit.Op
	var ret exprjit.ValueType

	switch n.op {
	case eopAdd:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpAdd, exprjit.TypeInt64
		} else if aTyp == exprjit.TypeFloat64 {
			op, ret = exprjit.OpF64Add, exprjit.TypeFloat64
		}
	case eopSub:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpSub, exprjit.TypeInt64
		} else if aTyp == exprjit.TypeFloat64 {
			op, ret = exprjit.OpF64Sub, exprjit.TypeFloat64
		}
	case eopMul:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpMul, exprjit.TypeInt64
		} else if aTyp == exprjit.TypeFloat64 {
			op, ret = exprjit.OpF64Mul, exprjit.TypeFloat64
		}
	case eopDiv:
		if aTyp == exprjit.TypeFloat64 {
			op, ret = exprjit.OpF64Div, exprjit.TypeFloat64
		} else if aTyp == exprjit.TypeInt64 {
			if bNode.kind == nodeConstI64 {
				if bNode.imm == 0 {
					return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: division by zero")
				}
				idx, e := c.emit(exprjit.Node{Op: exprjit.OpDivConst, A: aIdx, B: -1, C: -1, Imm: bNode.imm}, exprjit.TypeInt64)
				return idx, exprjit.TypeInt64, e
			}
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: int64 Div requires a constant divisor (use DivConst)")
		}
	case eopBitAnd:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpBitAnd, exprjit.TypeInt64
		}
	case eopBitOr:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpBitOr, exprjit.TypeInt64
		}
	case eopBitXor:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpBitXor, exprjit.TypeInt64
		}
	case eopMin:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpMin2, exprjit.TypeInt64
		} else if aTyp == exprjit.TypeFloat64 {
			op, ret = exprjit.OpF64Min2, exprjit.TypeFloat64
		}
	case eopMax:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpMax2, exprjit.TypeInt64
		} else if aTyp == exprjit.TypeFloat64 {
			op, ret = exprjit.OpF64Max2, exprjit.TypeFloat64
		}
	case eopNullIf:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpNullIf, exprjit.TypeInt64
		}
	case eopIsDistinctFrom:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpIsDistinctFrom, exprjit.TypeBool
		}
	case eopEq:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpEq, exprjit.TypeBool
		} else if aTyp == exprjit.TypeFloat64 {
			op, ret = exprjit.OpF64Eq, exprjit.TypeBool
		}
	case eopNe:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpNe, exprjit.TypeBool
		} else if aTyp == exprjit.TypeFloat64 {
			op, ret = exprjit.OpF64Ne, exprjit.TypeBool
		}
	case eopLt:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpLt, exprjit.TypeBool
		} else if aTyp == exprjit.TypeFloat64 {
			op, ret = exprjit.OpF64Lt, exprjit.TypeBool
		}
	case eopLe:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpLe, exprjit.TypeBool
		} else if aTyp == exprjit.TypeFloat64 {
			op, ret = exprjit.OpF64Le, exprjit.TypeBool
		}
	case eopGt:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpGt, exprjit.TypeBool
		} else if aTyp == exprjit.TypeFloat64 {
			op, ret = exprjit.OpF64Gt, exprjit.TypeBool
		}
	case eopGe:
		if aTyp == exprjit.TypeInt64 {
			op, ret = exprjit.OpGe, exprjit.TypeBool
		} else if aTyp == exprjit.TypeFloat64 {
			op, ret = exprjit.OpF64Ge, exprjit.TypeBool
		}
	case eopAnd:
		if aTyp == exprjit.TypeBool {
			op, ret = exprjit.OpAnd, exprjit.TypeBool
		}
	case eopOr:
		if aTyp == exprjit.TypeBool {
			op, ret = exprjit.OpOr, exprjit.TypeBool
		}
	}

	if op == exprjit.OpInvalid {
		return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: operator %d unsupported for type %s", n.op, typeName(aTyp))
	}
	idx, e := c.emit(exprjit.Binary(op, aIdx, bIdx), ret)
	return idx, ret, e
}

func (c *compiler) compileTernary(n *exprNode) (int32, exprjit.ValueType, error) {
	aIdx, aTyp, err := c.compileNode(n.a)
	if err != nil {
		return -1, exprjit.TypeInvalid, err
	}
	switch n.op {
	case eopBetween:
		if aTyp != exprjit.TypeInt64 && aTyp != exprjit.TypeFloat64 {
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: Between requires int64 or float64, got %s", typeName(aTyp))
		}
		loNode, lerr := resolveTypedOperand(n.rawB, aTyp)
		if lerr != nil {
			return -1, exprjit.TypeInvalid, lerr
		}
		hiNode, herr := resolveTypedOperand(n.rawC, aTyp)
		if herr != nil {
			return -1, exprjit.TypeInvalid, herr
		}
		loIdx, _, err := c.compileNode(loNode)
		if err != nil {
			return -1, exprjit.TypeInvalid, err
		}
		hiIdx, _, err := c.compileNode(hiNode)
		if err != nil {
			return -1, exprjit.TypeInvalid, err
		}
		op := exprjit.OpBetween
		if aTyp == exprjit.TypeFloat64 {
			op = exprjit.OpF64Between
		}
		idx, e := c.emit(exprjit.Ternary(op, aIdx, loIdx, hiIdx), exprjit.TypeBool)
		return idx, exprjit.TypeBool, e

	case eopSelectI64:
		if aTyp != exprjit.TypeBool {
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: SelectI64 condition must be bool, got %s", typeName(aTyp))
		}
		tNode, terr := resolveTypedOperand(n.rawB, exprjit.TypeInt64)
		if terr != nil {
			return -1, exprjit.TypeInvalid, terr
		}
		fNode, ferr := resolveTypedOperand(n.rawC, exprjit.TypeInt64)
		if ferr != nil {
			return -1, exprjit.TypeInvalid, ferr
		}
		tIdx, _, err := c.compileNode(tNode)
		if err != nil {
			return -1, exprjit.TypeInvalid, err
		}
		fIdx, _, err := c.compileNode(fNode)
		if err != nil {
			return -1, exprjit.TypeInvalid, err
		}
		idx, e := c.emit(exprjit.Ternary(exprjit.OpSelect, aIdx, tIdx, fIdx), exprjit.TypeInt64)
		return idx, exprjit.TypeInt64, e

	case eopSelectF64:
		if aTyp != exprjit.TypeBool {
			return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: SelectF64 condition must be bool, got %s", typeName(aTyp))
		}
		tNode, terr := resolveTypedOperand(n.rawB, exprjit.TypeFloat64)
		if terr != nil {
			return -1, exprjit.TypeInvalid, terr
		}
		fNode, ferr := resolveTypedOperand(n.rawC, exprjit.TypeFloat64)
		if ferr != nil {
			return -1, exprjit.TypeInvalid, ferr
		}
		tIdx, _, err := c.compileNode(tNode)
		if err != nil {
			return -1, exprjit.TypeInvalid, err
		}
		fIdx, _, err := c.compileNode(fNode)
		if err != nil {
			return -1, exprjit.TypeInvalid, err
		}
		idx, e := c.emit(exprjit.Ternary(exprjit.OpF64Select, aIdx, tIdx, fIdx), exprjit.TypeFloat64)
		return idx, exprjit.TypeFloat64, e

	default:
		return -1, exprjit.TypeInvalid, fmt.Errorf("dsl: unsupported ternary op %d", n.op)
	}
}

func (c *compiler) compileRawExpr(raw any, want exprjit.ValueType) (int32, exprjit.ValueType, error) {
	n, err := resolveTypedOperand(raw, want)
	if err != nil {
		return -1, exprjit.TypeInvalid, err
	}
	return c.compileNode(n)
}

type compiledQuery struct {
	prog        exprjit.Program
	colNames    [exprjit.MaxCols]string
	colTypes    [exprjit.MaxCols]exprjit.ValueType
	numCols     int
	paramNames  [exprjit.MaxParams]string
	paramTypes  [exprjit.MaxParams]exprjit.ValueType
	numParams   int
	aggCount    int
	valueIsF64  bool
	summary     string
	groupIsHash bool
}

func compileQuery(q *Query) (compiledQuery, error) {
	if q == nil {
		return compiledQuery{}, fmt.Errorf("dsl: nil query")
	}
	c := newCompiler()
	var out compiledQuery

	filterIdx := -1
	if q.filter != nil {
		if q.kind == qkProjectI64 || q.kind == qkProjectF64 {
			return compiledQuery{}, fmt.Errorf("dsl: Where cannot be combined with ProjectI64/ProjectF64")
		}
		idx, typ, err := c.compileNode(q.filter)
		if err != nil {
			return compiledQuery{}, err
		}
		if typ != exprjit.TypeBool {
			return compiledQuery{}, fmt.Errorf("dsl: Where predicate must be bool, got %s", typeName(typ))
		}
		filterIdx = int(idx)
	}

	groupSlot := -1
	groupSlot2 := 0
	if q.hasGroup {
		if q.kind == qkProjectI64 || q.kind == qkProjectF64 {
			return compiledQuery{}, fmt.Errorf("dsl: GroupBy cannot be combined with ProjectI64/ProjectF64")
		}
		if q.kind == qkFilter || q.kind == qkFilterBitmask || q.kind == qkDefaultFilter {
			return compiledQuery{}, fmt.Errorf("dsl: GroupBy requires an aggregate (Count/Sum/Min/Max/Avg/Aggregate)")
		}
		slot, err := c.resolveColSlot(q.groupCol, exprjit.TypeInt64)
		if err != nil {
			return compiledQuery{}, err
		}
		groupSlot = slot
		if q.hasGroupCol2 {
			slot2, err := c.resolveColSlot(q.groupCol2, exprjit.TypeInt64)
			if err != nil {
				return compiledQuery{}, err
			}
			groupSlot2 = slot2
		}
		out.groupIsHash = true
	}

	var sink exprjit.SinkKind
	valueIdx := -1
	var aggSpecs []exprjit.AggSpec

	switch q.kind {
	case qkDefaultFilter, qkFilter:
		sink = exprjit.SinkFilterIndices
		out.summary = "FilterIndices"

	case qkFilterBitmask:
		sink = exprjit.SinkFilterBitmask
		out.summary = "FilterBitmask"

	case qkProjectI64:
		vIdx, _, err := c.compileRawExpr(q.projExpr, exprjit.TypeInt64)
		if err != nil {
			return compiledQuery{}, err
		}
		sink = exprjit.SinkProjectI64
		valueIdx = int(vIdx)
		out.summary = "ProjectI64"

	case qkProjectF64:
		vIdx, _, err := c.compileRawExpr(q.projExpr, exprjit.TypeFloat64)
		if err != nil {
			return compiledQuery{}, err
		}
		sink = exprjit.SinkProjectF64
		valueIdx = int(vIdx)
		out.valueIsF64 = true
		out.summary = "ProjectF64"

	case qkSingleAgg:
		if q.hasGroup {
			switch q.singleAgg.kind {
			case aggCount:
				one, err := c.emitConstI64(1)
				if err != nil {
					return compiledQuery{}, err
				}
				sink = exprjit.SinkHashGroupSum
				valueIdx = int(one)
				out.summary = fmt.Sprintf("GroupBy(%s) Count()", q.groupCol)
			case aggCountOf:
				// GroupBy CountOf: use SELECT(IS NOT NULL(expr), 1, 0) summed per group?
				// Wait: SinkHashGroupSum skips rows where ValueNode is NULL, so emit NULL when expr is NULL.
				// Actually SELECT(IS NULL(expr), NULL, 1) isn't a direct op without a nullable col;
				// emit NullIf? Better: for int64 expr, require matching type and use expr directly for Sum/Min/Max/Avg.
				vIdx, _, err := c.compileRawExpr(q.singleAgg.raw, exprjit.TypeInt64)
				if err != nil {
					return compiledQuery{}, err
				}
				sink = exprjit.SinkHashGroupSum
				valueIdx = int(vIdx)
				out.summary = fmt.Sprintf("GroupBy(%s) CountOf", q.groupCol)
			case aggSum:
				vIdx, _, err := c.compileRawExpr(q.singleAgg.raw, exprjit.TypeInt64)
				if err != nil {
					return compiledQuery{}, err
				}
				sink = exprjit.SinkHashGroupSum
				valueIdx = int(vIdx)
				out.summary = fmt.Sprintf("GroupBy(%s) Sum", q.groupCol)
			case aggMin, aggMax, aggAvg:
				vIdx, _, err := c.compileRawExpr(q.singleAgg.raw, exprjit.TypeInt64)
				if err != nil {
					return compiledQuery{}, err
				}
				sink = exprjit.SinkHashGroupMinMaxSumCount
				valueIdx = int(vIdx)
				out.summary = fmt.Sprintf("GroupBy(%s) MinMaxSumCount", q.groupCol)
			default:
				return compiledQuery{}, fmt.Errorf("dsl: invalid aggregate")
			}
		} else {
			switch q.singleAgg.kind {
			case aggCount:
				sink = exprjit.SinkCount
				out.summary = "Count()"
			case aggCountOf:
				vIdx, _, err := c.compileRawExpr(q.singleAgg.raw, exprjit.TypeInvalid)
				if err != nil {
					return compiledQuery{}, err
				}
				sink = exprjit.SinkMultiAgg
				aggSpecs = []exprjit.AggSpec{{Op: exprjit.AggCount, ValueNode: vIdx}}
				out.aggCount = 1
				out.summary = "CountOf"
			case aggSum:
				vIdx, typ, err := c.compileRawExpr(q.singleAgg.raw, exprjit.TypeInvalid)
				if err != nil {
					return compiledQuery{}, err
				}
				switch typ {
				case exprjit.TypeInt64:
					sink = exprjit.SinkSumI64
					valueIdx = int(vIdx)
					out.summary = "Sum(int64)"
				case exprjit.TypeFloat64:
					sink = exprjit.SinkSumF64
					valueIdx = int(vIdx)
					out.valueIsF64 = true
					out.summary = "Sum(float64)"
				default:
					return compiledQuery{}, fmt.Errorf("dsl: Sum requires int64 or float64, got %s", typeName(typ))
				}
			case aggMin, aggMax, aggAvg:
				vIdx, typ, err := c.compileRawExpr(q.singleAgg.raw, exprjit.TypeInvalid)
				if err != nil {
					return compiledQuery{}, err
				}
				switch typ {
				case exprjit.TypeInt64:
					sink = exprjit.SinkMinMaxSumCount
					valueIdx = int(vIdx)
					out.summary = "MinMaxSumCount(int64)"
				case exprjit.TypeFloat64:
					sink = exprjit.SinkMinMaxSumCountF64
					valueIdx = int(vIdx)
					out.valueIsF64 = true
					out.summary = "MinMaxSumCount(float64)"
				default:
					return compiledQuery{}, fmt.Errorf("dsl: aggregate requires int64 or float64, got %s", typeName(typ))
				}
			default:
				return compiledQuery{}, fmt.Errorf("dsl: invalid aggregate")
			}
		}

	case qkMultiAgg:
		if len(q.aggs) == 0 {
			return compiledQuery{}, fmt.Errorf("dsl: Aggregate requires at least one aggregate")
		}
		if len(q.aggs) > exprjit.MaxAggs {
			return compiledQuery{}, fmt.Errorf("dsl: Aggregate supports at most %d aggregates, got %d", exprjit.MaxAggs, len(q.aggs))
		}
		if q.hasGroup {
			// Grouped queries lower to SinkHashGroupSum or SinkHashGroupMinMaxSumCount
			// over a single shared int64 value expression.
			sharedVal := int32(-1)
			needsMinMax := false
			hasOnlyCountStar := true
			var parts []string
			for _, a := range q.aggs {
				switch a.kind {
				case aggCount:
					parts = append(parts, "Count")
				case aggCountOf:
					hasOnlyCountStar = false
					vIdx, _, err := c.compileRawExpr(a.raw, exprjit.TypeInt64)
					if err != nil {
						return compiledQuery{}, err
					}
					if sharedVal != -1 && sharedVal != vIdx {
						return compiledQuery{}, fmt.Errorf("dsl: GroupBy supports a single shared int64 value expression across aggregates")
					}
					sharedVal = vIdx
					parts = append(parts, "CountOf")
				case aggSum:
					hasOnlyCountStar = false
					vIdx, _, err := c.compileRawExpr(a.raw, exprjit.TypeInt64)
					if err != nil {
						return compiledQuery{}, err
					}
					if sharedVal != -1 && sharedVal != vIdx {
						return compiledQuery{}, fmt.Errorf("dsl: GroupBy supports a single shared int64 value expression across aggregates")
					}
					sharedVal = vIdx
					parts = append(parts, "Sum")
				case aggMin, aggMax, aggAvg:
					hasOnlyCountStar = false
					needsMinMax = true
					vIdx, _, err := c.compileRawExpr(a.raw, exprjit.TypeInt64)
					if err != nil {
						return compiledQuery{}, err
					}
					if sharedVal != -1 && sharedVal != vIdx {
						return compiledQuery{}, fmt.Errorf("dsl: GroupBy supports a single shared int64 value expression across aggregates")
					}
					sharedVal = vIdx
					parts = append(parts, aggKindName(a.kind))
				default:
					return compiledQuery{}, fmt.Errorf("dsl: invalid aggregate in GroupBy")
				}
			}
			if hasOnlyCountStar {
				one, err := c.emitConstI64(1)
				if err != nil {
					return compiledQuery{}, err
				}
				sharedVal = one
			}
			valueIdx = int(sharedVal)
			if needsMinMax {
				sink = exprjit.SinkHashGroupMinMaxSumCount
			} else {
				sink = exprjit.SinkHashGroupSum
			}
			out.summary = fmt.Sprintf("GroupBy(%s) Aggregate(%s)", q.groupCol, strings.Join(parts, ", "))
		} else {
			aggSpecs = make([]exprjit.AggSpec, len(q.aggs))
			var parts []string
			for i, a := range q.aggs {
				switch a.kind {
				case aggCount:
					aggSpecs[i] = exprjit.AggSpec{Op: exprjit.AggCount, ValueNode: -1}
					parts = append(parts, "Count")
				case aggCountOf:
					vIdx, _, err := c.compileRawExpr(a.raw, exprjit.TypeInvalid)
					if err != nil {
						return compiledQuery{}, err
					}
					aggSpecs[i] = exprjit.AggSpec{Op: exprjit.AggCount, ValueNode: vIdx}
					parts = append(parts, "CountOf")
				case aggSum, aggAvg:
					vIdx, typ, err := c.compileRawExpr(a.raw, exprjit.TypeInvalid)
					if err != nil {
						return compiledQuery{}, err
					}
					switch typ {
					case exprjit.TypeInt64:
						aggSpecs[i] = exprjit.AggSpec{Op: exprjit.AggSumI64, ValueNode: vIdx}
					case exprjit.TypeFloat64:
						aggSpecs[i] = exprjit.AggSpec{Op: exprjit.AggSumF64, ValueNode: vIdx}
					default:
						return compiledQuery{}, fmt.Errorf("dsl: %s requires int64 or float64, got %s", aggKindName(a.kind), typeName(typ))
					}
					parts = append(parts, aggKindName(a.kind))
				case aggMin:
					vIdx, typ, err := c.compileRawExpr(a.raw, exprjit.TypeInvalid)
					if err != nil {
						return compiledQuery{}, err
					}
					switch typ {
					case exprjit.TypeInt64:
						aggSpecs[i] = exprjit.AggSpec{Op: exprjit.AggMinI64, ValueNode: vIdx}
					case exprjit.TypeFloat64:
						aggSpecs[i] = exprjit.AggSpec{Op: exprjit.AggMinF64, ValueNode: vIdx}
					default:
						return compiledQuery{}, fmt.Errorf("dsl: Min requires int64 or float64, got %s", typeName(typ))
					}
					parts = append(parts, "Min")
				case aggMax:
					vIdx, typ, err := c.compileRawExpr(a.raw, exprjit.TypeInvalid)
					if err != nil {
						return compiledQuery{}, err
					}
					switch typ {
					case exprjit.TypeInt64:
						aggSpecs[i] = exprjit.AggSpec{Op: exprjit.AggMaxI64, ValueNode: vIdx}
					case exprjit.TypeFloat64:
						aggSpecs[i] = exprjit.AggSpec{Op: exprjit.AggMaxF64, ValueNode: vIdx}
					default:
						return compiledQuery{}, fmt.Errorf("dsl: Max requires int64 or float64, got %s", typeName(typ))
					}
					parts = append(parts, "Max")
				default:
					return compiledQuery{}, fmt.Errorf("dsl: invalid aggregate at index %d", i)
				}
			}
			sink = exprjit.SinkMultiAgg
			out.aggCount = len(aggSpecs)
			out.summary = fmt.Sprintf("Aggregate(%s)", strings.Join(parts, ", "))
		}
	}

	// VerifyIR requires at least one node in Program.Nodes (e.g., unfiltered COUNT(*)).
	if len(c.nodes) == 0 {
		if _, err := c.emitConstI64(0); err != nil {
			return compiledQuery{}, err
		}
	}

	out.prog = exprjit.Program{
		Nodes:        c.nodes,
		NumCols:      c.numCols,
		FilterNode:   filterIdx,
		ValueNode:    valueIdx,
		GroupCol:     groupSlot,
		GroupCol2:    groupSlot2,
		HasGroupCol2: q.hasGroupCol2,
		Sink:         sink,
		FloatMode:    q.floatMode,
		Aggs:         aggSpecs,
	}
	out.colNames = c.colNames
	out.colTypes = c.colTypes
	out.numCols = c.numCols
	out.paramNames = c.paramNames
	out.paramTypes = c.paramTypes
	out.numParams = c.numParams
	return out, nil
}

func aggKindName(k AggKind) string {
	switch k {
	case aggCount:
		return "Count"
	case aggCountOf:
		return "CountOf"
	case aggSum:
		return "Sum"
	case aggMin:
		return "Min"
	case aggMax:
		return "Max"
	case aggAvg:
		return "Avg"
	default:
		return "Agg"
	}
}
