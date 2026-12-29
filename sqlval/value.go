// Package sqlval provides flat, zero-allocation SQL scalar value types,
// type casts, PostgreSQL-compatible comparisons, arithmetic operators, and
// exact SQL three-valued logic (3VL) primitives.
package sqlval

import (
	"bytes"
	"errors"
)

// MaxOutputBytes caps the size of a single scalar text conversion.
const MaxOutputBytes = 4 << 20

// Sentinel errors returned by sqlval conversions, casts, and operators.
var (
	ErrCompile        = errors.New("sqlval: compile error")
	ErrRuntime        = errors.New("sqlval: runtime error")
	ErrTypeMismatch   = errors.New("sqlval: type mismatch")
	ErrDivisionByZero = errors.New("sqlval: division by zero")
	ErrNumericRange   = errors.New("sqlval: integer out of range")
	ErrOutputLimit    = errors.New("sqlval: scalar output size limit exceeded")
)

// Kind identifies the runtime domain of a flat scalar Value.
type Kind uint8

const (
	KindNull Kind = iota
	KindBool
	KindInt64
	KindFloat64
	KindText
	KindBytes
	KindArray
)

// String returns the canonical name of k.
func (k Kind) String() string {
	switch k {
	case KindNull:
		return "null"
	case KindBool:
		return "bool"
	case KindInt64:
		return "int64"
	case KindFloat64:
		return "float64"
	case KindText:
		return "text"
	case KindBytes:
		return "bytes"
	case KindArray:
		return "array"
	default:
		return "unknown"
	}
}

// Value is a flat, allocation-free tagged SQL scalar value.
type Value struct {
	Kind  Kind
	Bool  bool
	Int64 int64
	Float float64
	Bytes []byte
}

// Null returns a SQL NULL Value.
func Null() Value { return Value{Kind: KindNull} }

// Bool returns a boolean Value.
func Bool(v bool) Value { return Value{Kind: KindBool, Bool: v} }

// Int64 returns an int64 Value.
func Int64(v int64) Value { return Value{Kind: KindInt64, Int64: v} }

// Float64 returns a float64 Value.
func Float64(v float64) Value { return Value{Kind: KindFloat64, Float: v} }

// Text returns a UTF-8 text Value referencing b without copying.
func Text(b []byte) Value { return Value{Kind: KindText, Bytes: b} }

// Bytes returns a binary bytea Value referencing b without copying.
func Bytes(b []byte) Value { return Value{Kind: KindBytes, Bytes: b} }

// Array returns an array Value referencing b without copying.
func Array(b []byte) Value { return Value{Kind: KindArray, Bytes: b} }

// IsNull reports whether v is SQL NULL.
func (v Value) IsNull() bool { return v.Kind == KindNull }

// EqualValue compares two Values for Go-level equality.
func (v Value) EqualValue(other Value) bool {
	if v.Kind != other.Kind {
		return false
	}
	switch v.Kind {
	case KindNull:
		return true
	case KindBool:
		return v.Bool == other.Bool
	case KindInt64:
		return v.Int64 == other.Int64
	case KindFloat64:
		return v.Float == other.Float
	case KindText, KindBytes, KindArray:
		return bytes.Equal(v.Bytes, other.Bytes)
	default:
		return false
	}
}
