package sqlval

import (
	"fmt"
	"math"
)

// ArithOp identifies a binary scalar arithmetic operator.
type ArithOp uint8

const (
	OpAdd ArithOp = iota
	OpSub
	OpMul
	OpDiv
	OpMod
)

// EvalArith evaluates a binary arithmetic operator on lhs and rhs with SQL
// NULL propagation and division-by-zero checks at 0 allocs/op.
func EvalArith(op ArithOp, lhs, rhs Value) (Value, error) {
	if lhs.Kind == KindNull || rhs.Kind == KindNull {
		return Null(), nil
	}
	if lhs.Kind == KindInt64 && rhs.Kind == KindInt64 {
		a, b := lhs.Int64, rhs.Int64
		switch op {
		case OpAdd:
			return Int64(a + b), nil
		case OpSub:
			return Int64(a - b), nil
		case OpMul:
			return Int64(a * b), nil
		case OpDiv:
			if b == 0 {
				return Null(), ErrDivisionByZero
			}
			if a == math.MinInt64 && b == -1 {
				return Null(), fmt.Errorf("%w: int64 division overflow", ErrRuntime)
			}
			return Int64(a / b), nil
		case OpMod:
			if b == 0 {
				return Null(), ErrDivisionByZero
			}
			if a == math.MinInt64 && b == -1 {
				return Int64(0), nil
			}
			return Int64(a % b), nil
		}
	}
	if (lhs.Kind == KindInt64 || lhs.Kind == KindFloat64) && (rhs.Kind == KindInt64 || rhs.Kind == KindFloat64) {
		a := lhs.Float
		if lhs.Kind == KindInt64 {
			a = float64(lhs.Int64)
		}
		b := rhs.Float
		if rhs.Kind == KindInt64 {
			b = float64(rhs.Int64)
		}
		switch op {
		case OpAdd:
			return Float64(a + b), nil
		case OpSub:
			return Float64(a - b), nil
		case OpMul:
			return Float64(a * b), nil
		case OpDiv:
			if b == 0 {
				return Null(), ErrDivisionByZero
			}
			return Float64(a / b), nil
		case OpMod:
			if b == 0 {
				return Null(), ErrDivisionByZero
			}
			return Float64(math.Mod(a, b)), nil
		}
	}
	return Null(), fmt.Errorf("%w: arithmetic operator requires numeric operands, got %s and %s", ErrTypeMismatch, lhs.Kind, rhs.Kind)
}

// EvalLogic3VL evaluates exact SQL three-valued AND (shortCircuit=false) or
// OR (shortCircuit=true) at 0 allocs/op.
func EvalLogic3VL(lhs, rhs Value, shortCircuit bool) (Value, error) {
	if lhs.Kind != KindNull {
		lb, err := AsBool(lhs)
		if err != nil {
			return Null(), err
		}
		if lb == shortCircuit {
			return Bool(shortCircuit), nil
		}
		if rhs.Kind == KindNull {
			return Null(), nil
		}
		rb, err := AsBool(rhs)
		if err != nil {
			return Null(), err
		}
		return Bool(rb), nil
	}
	if rhs.Kind == KindNull {
		return Null(), nil
	}
	rb, err := AsBool(rhs)
	if err != nil {
		return Null(), err
	}
	if rb == shortCircuit {
		return Bool(shortCircuit), nil
	}
	return Null(), nil
}
