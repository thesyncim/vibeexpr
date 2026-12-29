package dsl

import (
	"fmt"
	"math"

	exprjit "github.com/thesyncim/vibeexpr"
)

// Scalar constrains typed DSL columns and expressions.
type Scalar interface {
	int64 | float64 | bool
}

// ParamScalar constrains typed runtime query parameters.
type ParamScalar interface {
	int64 | float64
}

type nodeKind uint8

const (
	nodeCol nodeKind = iota + 1
	nodeParam
	nodeConstI64
	nodeConstF64
	nodeConstBool
	nodeUnary
	nodeBinary
	nodeTernary
	nodeInBitset64
	nodeErr
)

type exprOp uint8

const (
	eopNone exprOp = iota
	eopAdd
	eopSub
	eopMul
	eopDiv
	eopDivConst
	eopModConst
	eopBitAnd
	eopBitOr
	eopBitXor
	eopNeg
	eopAbs
	eopSqrt
	eopEq
	eopNe
	eopLt
	eopLe
	eopGt
	eopGe
	eopBetween
	eopAnd
	eopOr
	eopNot
	eopSelectI64
	eopSelectF64
	eopIsNull
	eopIsNotNull
	eopIsDistinctFrom
	eopNullIf
	eopMin
	eopMax
	eopI64ToF64
	eopF64ToI64Trunc
	eopInBitset64
)

// exprNode is an immutable compile-time AST node. It never survives Compile.
type exprNode struct {
	kind nodeKind
	typ  exprjit.ValueType
	op   exprOp
	name string // column or parameter name for nodeCol/nodeParam
	imm  int64  // int64 const, float64 bits, DivConst/ModConst divisor, InBitset64 base, bool (0/1)
	mask uint64 // InBitset64 mask
	a    *exprNode
	b    *exprNode
	c    *exprNode
	err  error
	rawB any // deferred operand resolved against expected type during Compile
	rawC any
}

// Column identifies a typed columnar input by name.
type Column[T Scalar] struct {
	name string
}

// Int64 declares an int64 column.
func Int64(name string) Column[int64] { return Column[int64]{name: name} }

// Float64 declares a float64 column.
func Float64(name string) Column[float64] { return Column[float64]{name: name} }

// Bool declares a bool column (stored as int64 0/1 in Batch for zero-copy execution,
// or bound directly as []bool through the convenience Plan.Eval API).
func Bool(name string) Column[bool] { return Column[bool]{name: name} }

// Name returns the column name.
func (c Column[T]) Name() string { return c.name }

// Expr returns an expression referencing this column.
func (c Column[T]) Expr() Expr[T] {
	var zero T
	return Expr[T]{node: &exprNode{
		kind: nodeCol,
		typ:  scalarType(zero),
		name: c.name,
	}}
}

// Bind binds a non-nullable slice to this column for Plan.Eval.
func (c Column[T]) Bind(vals []T) Binding {
	return bindCol(c.name, vals, nil)
}

// BindNullable binds a slice and LSB-first null bitmap (bit 1 = NULL) for Plan.Eval.
func (c Column[T]) BindNullable(vals []T, nulls []uint64) Binding {
	return bindCol(c.name, vals, nulls)
}

// Param identifies a typed runtime scalar parameter by name.
// Parameters are lowered to OpParamI64 / OpParamF64 so a single compiled Plan
// can be reused across arbitrary parameter values with no recompilation.
type Param[T ParamScalar] struct {
	name string
}

// ParamInt64 declares a runtime int64 scalar parameter.
func ParamInt64(name string) Param[int64] { return Param[int64]{name: name} }

// ParamFloat64 declares a runtime float64 scalar parameter.
func ParamFloat64(name string) Param[float64] { return Param[float64]{name: name} }

// Name returns the parameter name.
func (p Param[T]) Name() string { return p.name }

// Expr returns an expression referencing this runtime parameter.
func (p Param[T]) Expr() Expr[T] {
	var zero T
	return Expr[T]{node: &exprNode{
		kind: nodeParam,
		typ:  scalarType(zero),
		name: p.name,
	}}
}

// Bind binds a runtime scalar value to this parameter for Plan.Eval.
func (p Param[T]) Bind(val T) Binding {
	switch v := any(val).(type) {
	case int64:
		return Binding{name: p.name, isParam: true, typ: exprjit.TypeInt64, pI64: v}
	case float64:
		return Binding{name: p.name, isParam: true, typ: exprjit.TypeFloat64, pF64: v}
	default:
		return Binding{name: p.name, isParam: true}
	}
}

// Expr is a typed, immutable compile-time expression tree.
type Expr[T Scalar] struct {
	node *exprNode
}

// LitI64 returns an int64 literal expression.
func LitI64(v int64) Expr[int64] {
	return Expr[int64]{node: &exprNode{kind: nodeConstI64, typ: exprjit.TypeInt64, imm: v}}
}

// LitF64 returns a float64 literal expression.
func LitF64(v float64) Expr[float64] {
	return Expr[float64]{node: &exprNode{kind: nodeConstF64, typ: exprjit.TypeFloat64, imm: int64(math.Float64bits(v))}}
}

// LitBool returns a bool literal expression.
func LitBool(v bool) Expr[bool] {
	var imm int64
	if v {
		imm = 1
	}
	return Expr[bool]{node: &exprNode{kind: nodeConstBool, typ: exprjit.TypeBool, imm: imm}}
}

func scalarType[T Scalar](v T) exprjit.ValueType {
	switch any(v).(type) {
	case int64:
		return exprjit.TypeInt64
	case float64:
		return exprjit.TypeFloat64
	case bool:
		return exprjit.TypeBool
	default:
		return exprjit.TypeInvalid
	}
}

func errNode(msg string) *exprNode {
	return &exprNode{kind: nodeErr, err: fmt.Errorf("dsl: %s", msg)}
}

func (e Expr[T]) root() *exprNode {
	if e.node == nil {
		return errNode("nil expression")
	}
	return e.node
}

func (e Expr[T]) unary(op exprOp, ret exprjit.ValueType) *exprNode {
	return &exprNode{kind: nodeUnary, op: op, typ: ret, a: e.root()}
}

func (e Expr[T]) binary(op exprOp, ret exprjit.ValueType, other any) *exprNode {
	return &exprNode{kind: nodeBinary, op: op, typ: ret, a: e.root(), rawB: other}
}

func (e Expr[T]) ternary(op exprOp, ret exprjit.ValueType, b, c any) *exprNode {
	return &exprNode{kind: nodeTernary, op: op, typ: ret, a: e.root(), rawB: b, rawC: c}
}

// Arithmetic and bitwise methods on Expr[T].

func (e Expr[T]) Add(v any) Expr[T] {
	var zero T
	return Expr[T]{node: e.binary(eopAdd, scalarType(zero), v)}
}

func (e Expr[T]) Sub(v any) Expr[T] {
	var zero T
	return Expr[T]{node: e.binary(eopSub, scalarType(zero), v)}
}

func (e Expr[T]) Mul(v any) Expr[T] {
	var zero T
	return Expr[T]{node: e.binary(eopMul, scalarType(zero), v)}
}

func (e Expr[T]) Div(v any) Expr[T] {
	var zero T
	return Expr[T]{node: e.binary(eopDiv, scalarType(zero), v)}
}

func (e Expr[T]) DivConst(divisor int64) Expr[int64] {
	if divisor == 0 {
		return Expr[int64]{node: errNode("DivConst divisor cannot be zero")}
	}
	return Expr[int64]{node: &exprNode{kind: nodeUnary, op: eopDivConst, typ: exprjit.TypeInt64, a: e.root(), imm: divisor}}
}

func (e Expr[T]) ModConst(divisor int64) Expr[int64] {
	if divisor == 0 {
		return Expr[int64]{node: errNode("ModConst divisor cannot be zero")}
	}
	return Expr[int64]{node: &exprNode{kind: nodeUnary, op: eopModConst, typ: exprjit.TypeInt64, a: e.root(), imm: divisor}}
}

func (e Expr[T]) BitAnd(v any) Expr[int64] {
	return Expr[int64]{node: e.binary(eopBitAnd, exprjit.TypeInt64, v)}
}

func (e Expr[T]) BitOr(v any) Expr[int64] {
	return Expr[int64]{node: e.binary(eopBitOr, exprjit.TypeInt64, v)}
}

func (e Expr[T]) BitXor(v any) Expr[int64] {
	return Expr[int64]{node: e.binary(eopBitXor, exprjit.TypeInt64, v)}
}

func (e Expr[T]) Neg() Expr[T] {
	var zero T
	return Expr[T]{node: e.unary(eopNeg, scalarType(zero))}
}

func (e Expr[T]) Abs() Expr[T] {
	var zero T
	return Expr[T]{node: e.unary(eopAbs, scalarType(zero))}
}

func (e Expr[T]) Sqrt() Expr[float64] {
	return Expr[float64]{node: e.unary(eopSqrt, exprjit.TypeFloat64)}
}

func (e Expr[T]) Min(v any) Expr[T] {
	var zero T
	return Expr[T]{node: e.binary(eopMin, scalarType(zero), v)}
}

func (e Expr[T]) Max(v any) Expr[T] {
	var zero T
	return Expr[T]{node: e.binary(eopMax, scalarType(zero), v)}
}

func (e Expr[T]) NullIf(v any) Expr[int64] {
	return Expr[int64]{node: e.binary(eopNullIf, exprjit.TypeInt64, v)}
}

func (e Expr[T]) ToFloat64() Expr[float64] {
	return Expr[float64]{node: e.unary(eopI64ToF64, exprjit.TypeFloat64)}
}

func (e Expr[T]) ToInt64Trunc() Expr[int64] {
	return Expr[int64]{node: e.unary(eopF64ToI64Trunc, exprjit.TypeInt64)}
}

// Comparison and NULL predicate methods on Expr[T].

func (e Expr[T]) Eq(v any) Expr[bool]  { return Expr[bool]{node: e.binary(eopEq, exprjit.TypeBool, v)} }
func (e Expr[T]) Ne(v any) Expr[bool]  { return Expr[bool]{node: e.binary(eopNe, exprjit.TypeBool, v)} }
func (e Expr[T]) Lt(v any) Expr[bool]  { return Expr[bool]{node: e.binary(eopLt, exprjit.TypeBool, v)} }
func (e Expr[T]) Le(v any) Expr[bool]  { return Expr[bool]{node: e.binary(eopLe, exprjit.TypeBool, v)} }
func (e Expr[T]) Lte(v any) Expr[bool] { return e.Le(v) }
func (e Expr[T]) Gt(v any) Expr[bool]  { return Expr[bool]{node: e.binary(eopGt, exprjit.TypeBool, v)} }
func (e Expr[T]) Ge(v any) Expr[bool]  { return Expr[bool]{node: e.binary(eopGe, exprjit.TypeBool, v)} }
func (e Expr[T]) Gte(v any) Expr[bool] { return e.Ge(v) }

func (e Expr[T]) Between(lo, hi any) Expr[bool] {
	return Expr[bool]{node: e.ternary(eopBetween, exprjit.TypeBool, lo, hi)}
}

func (e Expr[T]) IsNull() Expr[bool] { return Expr[bool]{node: e.unary(eopIsNull, exprjit.TypeBool)} }
func (e Expr[T]) IsNotNull() Expr[bool] {
	return Expr[bool]{node: e.unary(eopIsNotNull, exprjit.TypeBool)}
}

func (e Expr[T]) IsDistinctFrom(v any) Expr[bool] {
	return Expr[bool]{node: e.binary(eopIsDistinctFrom, exprjit.TypeBool, v)}
}

func (e Expr[T]) InBitset64(base int64, mask uint64) Expr[bool] {
	return Expr[bool]{node: &exprNode{
		kind: nodeInBitset64,
		op:   eopInBitset64,
		typ:  exprjit.TypeBool,
		a:    e.root(),
		imm:  base,
		mask: mask,
	}}
}

// Boolean logic and conditional selection methods on Expr[T].

func (e Expr[T]) And(v any) Expr[bool] {
	return Expr[bool]{node: e.binary(eopAnd, exprjit.TypeBool, v)}
}
func (e Expr[T]) Or(v any) Expr[bool] { return Expr[bool]{node: e.binary(eopOr, exprjit.TypeBool, v)} }
func (e Expr[T]) Not() Expr[bool]     { return Expr[bool]{node: e.unary(eopNot, exprjit.TypeBool)} }

func (e Expr[T]) SelectI64(whenTrue, whenFalse any) Expr[int64] {
	return Expr[int64]{node: e.ternary(eopSelectI64, exprjit.TypeInt64, whenTrue, whenFalse)}
}

func (e Expr[T]) SelectF64(whenTrue, whenFalse any) Expr[float64] {
	return Expr[float64]{node: e.ternary(eopSelectF64, exprjit.TypeFloat64, whenTrue, whenFalse)}
}

// Convenience forwarding methods on Column[T] so expressions like
// age.Gt(20), age.Gte(18), price.Mul(quantity).Sub(discount), and
// price.Between(10, 500).And(quantity.Gt(0)) read cleanly without .Expr().

func (c Column[T]) Add(v any) Expr[T]                  { return c.Expr().Add(v) }
func (c Column[T]) Sub(v any) Expr[T]                  { return c.Expr().Sub(v) }
func (c Column[T]) Mul(v any) Expr[T]                  { return c.Expr().Mul(v) }
func (c Column[T]) Div(v any) Expr[T]                  { return c.Expr().Div(v) }
func (c Column[T]) DivConst(divisor int64) Expr[int64] { return c.Expr().DivConst(divisor) }
func (c Column[T]) ModConst(divisor int64) Expr[int64] { return c.Expr().ModConst(divisor) }
func (c Column[T]) BitAnd(v any) Expr[int64]           { return c.Expr().BitAnd(v) }
func (c Column[T]) BitOr(v any) Expr[int64]            { return c.Expr().BitOr(v) }
func (c Column[T]) BitXor(v any) Expr[int64]           { return c.Expr().BitXor(v) }
func (c Column[T]) Neg() Expr[T]                       { return c.Expr().Neg() }
func (c Column[T]) Abs() Expr[T]                       { return c.Expr().Abs() }
func (c Column[T]) Sqrt() Expr[float64]                { return c.Expr().Sqrt() }
func (c Column[T]) Min(v any) Expr[T]                  { return c.Expr().Min(v) }
func (c Column[T]) Max(v any) Expr[T]                  { return c.Expr().Max(v) }
func (c Column[T]) NullIf(v any) Expr[int64]           { return c.Expr().NullIf(v) }
func (c Column[T]) ToFloat64() Expr[float64]           { return c.Expr().ToFloat64() }
func (c Column[T]) ToInt64Trunc() Expr[int64]          { return c.Expr().ToInt64Trunc() }
func (c Column[T]) Eq(v any) Expr[bool]                { return c.Expr().Eq(v) }
func (c Column[T]) Ne(v any) Expr[bool]                { return c.Expr().Ne(v) }
func (c Column[T]) Lt(v any) Expr[bool]                { return c.Expr().Lt(v) }
func (c Column[T]) Le(v any) Expr[bool]                { return c.Expr().Le(v) }
func (c Column[T]) Lte(v any) Expr[bool]               { return c.Expr().Lte(v) }
func (c Column[T]) Gt(v any) Expr[bool]                { return c.Expr().Gt(v) }
func (c Column[T]) Ge(v any) Expr[bool]                { return c.Expr().Ge(v) }
func (c Column[T]) Gte(v any) Expr[bool]               { return c.Expr().Gte(v) }
func (c Column[T]) Between(lo, hi any) Expr[bool]      { return c.Expr().Between(lo, hi) }
func (c Column[T]) IsNull() Expr[bool]                 { return c.Expr().IsNull() }
func (c Column[T]) IsNotNull() Expr[bool]              { return c.Expr().IsNotNull() }
func (c Column[T]) IsDistinctFrom(v any) Expr[bool]    { return c.Expr().IsDistinctFrom(v) }
func (c Column[T]) InBitset64(base int64, mask uint64) Expr[bool] {
	return c.Expr().InBitset64(base, mask)
}
func (c Column[T]) And(v any) Expr[bool] { return c.Expr().And(v) }
func (c Column[T]) Or(v any) Expr[bool]  { return c.Expr().Or(v) }
func (c Column[T]) Not() Expr[bool]      { return c.Expr().Not() }
func (c Column[T]) SelectI64(whenTrue, whenFalse any) Expr[int64] {
	return c.Expr().SelectI64(whenTrue, whenFalse)
}
func (c Column[T]) SelectF64(whenTrue, whenFalse any) Expr[float64] {
	return c.Expr().SelectF64(whenTrue, whenFalse)
}

// Binding supplies a named column slice or parameter value to the convenience
// Plan.Eval API. Warm execution paths use Batch and ParamBinding with integer
// slots instead.
type Binding struct {
	name    string
	isParam bool
	typ     exprjit.ValueType
	i64     []int64
	f64     []float64
	bools   []bool
	nulls   []uint64
	pI64    int64
	pF64    float64
}

func bindCol[T Scalar](name string, vals []T, nulls []uint64) Binding {
	b := Binding{name: name, nulls: nulls}
	switch v := any(vals).(type) {
	case []int64:
		b.typ = exprjit.TypeInt64
		b.i64 = v
	case []float64:
		b.typ = exprjit.TypeFloat64
		b.f64 = v
	case []bool:
		b.typ = exprjit.TypeBool
		b.bools = v
	}
	return b
}

// ParamBinding overrides one runtime parameter slot on EvalInto / FilterInto /
// FilterBitmaskInto / ProjectInt64Into / ProjectFloat64Into with zero strings,
// maps, or allocations.
type ParamBinding struct {
	slot  int
	i64   int64
	f64   float64
	isF64 bool
}

// BindParamI64 creates a slot-indexed int64 parameter override.
func BindParamI64(slot int, val int64) ParamBinding {
	return ParamBinding{slot: slot, i64: val}
}

// BindParamF64 creates a slot-indexed float64 parameter override.
func BindParamF64(slot int, val float64) ParamBinding {
	return ParamBinding{slot: slot, f64: val, isF64: true}
}

func toExprNode(v any) (*exprNode, error) {
	switch x := v.(type) {
	case nil:
		return nil, fmt.Errorf("dsl: nil operand")
	case Expr[int64]:
		if x.node == nil {
			return nil, fmt.Errorf("dsl: nil int64 expression")
		}
		return x.node, nil
	case Expr[float64]:
		if x.node == nil {
			return nil, fmt.Errorf("dsl: nil float64 expression")
		}
		return x.node, nil
	case Expr[bool]:
		if x.node == nil {
			return nil, fmt.Errorf("dsl: nil bool expression")
		}
		return x.node, nil
	case Column[int64]:
		return x.Expr().node, nil
	case Column[float64]:
		return x.Expr().node, nil
	case Column[bool]:
		return x.Expr().node, nil
	case Param[int64]:
		return x.Expr().node, nil
	case Param[float64]:
		return x.Expr().node, nil
	case int:
		return &exprNode{kind: nodeConstI64, typ: exprjit.TypeInt64, imm: int64(x)}, nil
	case int32:
		return &exprNode{kind: nodeConstI64, typ: exprjit.TypeInt64, imm: int64(x)}, nil
	case int64:
		return &exprNode{kind: nodeConstI64, typ: exprjit.TypeInt64, imm: x}, nil
	case float64:
		return &exprNode{kind: nodeConstF64, typ: exprjit.TypeFloat64, imm: int64(math.Float64bits(x))}, nil
	case bool:
		var imm int64
		if x {
			imm = 1
		}
		return &exprNode{kind: nodeConstBool, typ: exprjit.TypeBool, imm: imm}, nil
	default:
		return nil, fmt.Errorf("dsl: unsupported operand type %T", v)
	}
}

func resolveTypedOperand(v any, want exprjit.ValueType) (*exprNode, error) {
	if want == exprjit.TypeFloat64 {
		switch x := v.(type) {
		case int:
			return &exprNode{kind: nodeConstF64, typ: exprjit.TypeFloat64, imm: int64(math.Float64bits(float64(x)))}, nil
		case int32:
			return &exprNode{kind: nodeConstF64, typ: exprjit.TypeFloat64, imm: int64(math.Float64bits(float64(x)))}, nil
		case int64:
			return &exprNode{kind: nodeConstF64, typ: exprjit.TypeFloat64, imm: int64(math.Float64bits(float64(x)))}, nil
		}
	}
	n, err := toExprNode(v)
	if err != nil {
		return nil, err
	}
	if n.kind == nodeErr {
		return nil, n.err
	}
	if want != exprjit.TypeInvalid && n.typ != want {
		return nil, fmt.Errorf("dsl: type mismatch: got %s, want %s", typeName(n.typ), typeName(want))
	}
	return n, nil
}

func typeName(t exprjit.ValueType) string {
	switch t {
	case exprjit.TypeInt64:
		return "int64"
	case exprjit.TypeFloat64:
		return "float64"
	case exprjit.TypeBool:
		return "bool"
	default:
		return "invalid"
	}
}
