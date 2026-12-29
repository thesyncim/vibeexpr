package sqlval

import (
	"bytes"
	"fmt"
	"math"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/thesyncim/vibekit/textscan"
)

// CastTarget identifies a normalized SQL cast target type.
type CastTarget uint8

const (
	CastText CastTarget = iota
	CastInt
	CastBigInt
	CastFloat8
	CastBool
	CastBytes
	CastArray
)

// ParseCastTarget parses a SQL type spelling (stripping modifiers such as
// VARCHAR(255) or NUMERIC(10,2)) into a CastTarget without allocating on the
// common path.
func ParseCastTarget(typeName string) (CastTarget, error) {
	t := strings.TrimSpace(typeName)
	if idx := strings.IndexByte(t, '('); idx >= 0 {
		suffix := ""
		if end := strings.LastIndexByte(t, ')'); end > idx {
			suffix = strings.TrimSpace(t[end+1:])
		}
		t = strings.TrimSpace(t[:idx]) + suffix
	}
	if strings.HasSuffix(t, "[]") {
		return CastArray, nil
	}
	var buf [32]byte
	key := buf[:0]
	for word := range strings.FieldsSeq(t) {
		if len(key) > 0 {
			key = append(key, ' ')
		}
		if len(word) > len(buf)-len(key) {
			return CastText, fmt.Errorf("%w: unsupported cast target type %q", ErrCompile, typeName)
		}
		for i := 0; i < len(word); {
			b := word[i]
			if b < utf8.RuneSelf {
				key = append(key, textscan.Lower(b))
				i++
				continue
			}
			r, w := utf8.DecodeRuneInString(word[i:])
			key = utf8.AppendRune(key, unicode.ToLower(r))
			i += w
		}
	}
	switch string(key) {
	case "text", "varchar", "character varying", "char", "character", "bpchar", "name", "citext", "regdictionary", "json", "jsonb":
		return CastText, nil
	case "int", "int4", "integer", "int2", "smallint":
		return CastInt, nil
	case "bigint", "int8":
		return CastBigInt, nil
	case "float8", "double precision", "float", "float4", "real", "numeric", "decimal":
		return CastFloat8, nil
	case "boolean", "bool":
		return CastBool, nil
	case "bytea":
		return CastBytes, nil
	default:
		return CastText, fmt.Errorf("%w: unsupported cast target type %q", ErrCompile, typeName)
	}
}

// AppendValueAsTextBounded formats v as text into dst bounded by MaxOutputBytes
// relative to startLen.
func AppendValueAsTextBounded(dst []byte, v Value, startLen int) ([]byte, error) {
	switch v.Kind {
	case KindText, KindBytes, KindArray:
		if len(dst)-startLen+len(v.Bytes) > MaxOutputBytes {
			return dst, ErrOutputLimit
		}
		return append(dst, v.Bytes...), nil
	case KindInt64:
		dst = strconv.AppendInt(dst, v.Int64, 10)
		if len(dst)-startLen > MaxOutputBytes {
			return dst, ErrOutputLimit
		}
		return dst, nil
	case KindFloat64:
		dst = strconv.AppendFloat(dst, v.Float, 'g', -1, 64)
		if len(dst)-startLen > MaxOutputBytes {
			return dst, ErrOutputLimit
		}
		return dst, nil
	case KindBool:
		if v.Bool {
			dst = append(dst, "true"...)
		} else {
			dst = append(dst, "false"...)
		}
		if len(dst)-startLen > MaxOutputBytes {
			return dst, ErrOutputLimit
		}
		return dst, nil
	default:
		return dst, fmt.Errorf("%w: cannot convert %s to text", ErrTypeMismatch, v.Kind)
	}
}

// EvalCast converts v to target, appending any formatted output bytes into
// arena and returning the updated arena slice.
func EvalCast(v Value, target CastTarget, arena []byte) (Value, []byte, error) {
	if v.Kind == KindNull {
		return Null(), arena, nil
	}
	switch target {
	case CastText:
		switch v.Kind {
		case KindText:
			return v, arena, nil
		case KindBytes, KindArray:
			return Text(v.Bytes), arena, nil
		default:
			start := len(arena)
			var err error
			arena, err = AppendValueAsTextBounded(arena, v, start)
			if err != nil {
				return Null(), arena, err
			}
			return Text(arena[start:]), arena, nil
		}
	case CastInt:
		n, err := AsInt64(v)
		if err != nil {
			return Null(), arena, err
		}
		if n < math.MinInt32 || n > math.MaxInt32 {
			return Null(), arena, fmt.Errorf("%w: integer out of range: %d", ErrNumericRange, n)
		}
		return Int64(n), arena, nil
	case CastBigInt:
		n, err := AsInt64(v)
		if err != nil {
			return Null(), arena, err
		}
		return Int64(n), arena, nil
	case CastFloat8:
		f, err := AsFloat64(v)
		if err != nil {
			return Null(), arena, err
		}
		return Float64(f), arena, nil
	case CastBool:
		b, err := AsBool(v)
		if err != nil {
			return Null(), arena, err
		}
		return Bool(b), arena, nil
	case CastBytes:
		switch v.Kind {
		case KindBytes, KindText, KindArray:
			return Bytes(v.Bytes), arena, nil
		default:
			start := len(arena)
			var err error
			arena, err = AppendValueAsTextBounded(arena, v, start)
			if err != nil {
				return Null(), arena, err
			}
			return Bytes(arena[start:]), arena, nil
		}
	case CastArray:
		switch v.Kind {
		case KindArray, KindText, KindBytes:
			return Array(v.Bytes), arena, nil
		default:
			return Null(), arena, fmt.Errorf("%w: cannot cast %s to array", ErrTypeMismatch, v.Kind)
		}
	default:
		return Null(), arena, fmt.Errorf("%w: unknown cast target", ErrRuntime)
	}
}

// AsInt64 converts v to int64 using PostgreSQL scalar cast rules.
func AsInt64(v Value) (int64, error) {
	switch v.Kind {
	case KindInt64:
		return v.Int64, nil
	case KindFloat64:
		if math.IsNaN(v.Float) || math.IsInf(v.Float, 0) {
			return 0, fmt.Errorf("%w: cannot convert %v to int64", ErrTypeMismatch, v.Float)
		}
		r := math.Round(v.Float)
		if r < float64(math.MinInt64) || r >= float64(math.MaxInt64) {
			return 0, fmt.Errorf("%w: float out of int64 range", ErrNumericRange)
		}
		return int64(r), nil
	case KindBool:
		if v.Bool {
			return 1, nil
		}
		return 0, nil
	case KindText, KindBytes:
		return ParseInt64Bytes(v.Bytes)
	default:
		return 0, fmt.Errorf("%w: cannot convert %s to int64", ErrTypeMismatch, v.Kind)
	}
}

// AsFloat64 converts v to float64 using PostgreSQL scalar cast rules.
func AsFloat64(v Value) (float64, error) {
	switch v.Kind {
	case KindFloat64:
		return v.Float, nil
	case KindInt64:
		return float64(v.Int64), nil
	case KindText, KindBytes:
		return ParseFloat64Bytes(v.Bytes)
	default:
		return 0, fmt.Errorf("%w: cannot convert %s to float64", ErrTypeMismatch, v.Kind)
	}
}

// AsBool converts v to bool using PostgreSQL boolean literal rules.
func AsBool(v Value) (bool, error) {
	switch v.Kind {
	case KindBool:
		return v.Bool, nil
	case KindInt64:
		return v.Int64 != 0, nil
	case KindText, KindBytes:
		s := trimASCIISpace(v.Bytes)
		switch {
		case textscan.EqualFoldUpper(s, "TRUE"), textscan.EqualFoldUpper(s, "T"),
			textscan.EqualFoldUpper(s, "YES"), textscan.EqualFoldUpper(s, "Y"),
			textscan.EqualFoldUpper(s, "ON"), textscan.EqualFoldUpper(s, "1"):
			return true, nil
		case textscan.EqualFoldUpper(s, "FALSE"), textscan.EqualFoldUpper(s, "F"),
			textscan.EqualFoldUpper(s, "NO"), textscan.EqualFoldUpper(s, "N"),
			textscan.EqualFoldUpper(s, "OFF"), textscan.EqualFoldUpper(s, "0"):
			return false, nil
		default:
			return false, fmt.Errorf("%w: invalid boolean literal %q", ErrTypeMismatch, string(v.Bytes))
		}
	default:
		return false, fmt.Errorf("%w: cannot convert %s to bool", ErrTypeMismatch, v.Kind)
	}
}

// ParseInt64Bytes parses a signed base-10 integer with optional ASCII spaces.
func ParseInt64Bytes(raw []byte) (int64, error) {
	s := trimASCIISpace(raw)
	if len(s) == 0 {
		return 0, fmt.Errorf("%w: invalid integer syntax %q", ErrTypeMismatch, string(raw))
	}
	neg := false
	i := 0
	if s[0] == '-' {
		neg = true
		i = 1
	} else if s[0] == '+' {
		i = 1
	}
	if i >= len(s) {
		return 0, fmt.Errorf("%w: invalid integer syntax %q", ErrTypeMismatch, string(raw))
	}
	var limit uint64 = math.MaxInt64
	if neg {
		limit = math.MaxInt64 + 1
	}
	var acc uint64
	for ; i < len(s); i++ {
		c := s[i]
		if !textscan.IsDigit(c) {
			return 0, fmt.Errorf("%w: invalid integer syntax %q", ErrTypeMismatch, string(raw))
		}
		d := uint64(c - '0')
		if acc > (limit-d)/10 {
			return 0, fmt.Errorf("%w: integer out of range %q", ErrNumericRange, string(raw))
		}
		acc = acc*10 + d
	}
	if neg {
		if acc == math.MaxInt64+1 {
			return math.MinInt64, nil
		}
		return -int64(acc), nil
	}
	return int64(acc), nil
}

// ParseFloat64Bytes parses a float64 with a zero-allocation decimal fast path.
func ParseFloat64Bytes(raw []byte) (float64, error) {
	s := trimASCIISpace(raw)
	if len(s) == 0 {
		return 0, fmt.Errorf("%w: invalid float syntax %q", ErrTypeMismatch, string(raw))
	}
	if f, ok := ParseSimpleDecimalFloat(s); ok {
		return f, nil
	}
	f, err := strconv.ParseFloat(string(s), 64)
	if err != nil {
		return 0, fmt.Errorf("%w: invalid float syntax %q", ErrTypeMismatch, string(raw))
	}
	return f, nil
}

// ParseSimpleDecimalFloat parses plain decimal floats (<= 15 significant
// digits, <= 15 fractional digits, no exponent) at 0 allocs/op.
func ParseSimpleDecimalFloat(s []byte) (float64, bool) {
	if len(s) == 0 {
		return 0, false
	}
	i := 0
	neg := false
	if s[0] == '-' {
		neg = true
		i = 1
	} else if s[0] == '+' {
		i = 1
	}
	if i >= len(s) {
		return 0, false
	}
	var mant uint64
	sigDigits := 0
	seenDot := false
	seenDigit := false
	fracDigits := 0
	for ; i < len(s); i++ {
		c := s[i]
		if c == '.' {
			if seenDot {
				return 0, false
			}
			seenDot = true
			continue
		}
		if !textscan.IsDigit(c) {
			return 0, false
		}
		seenDigit = true
		if mant != 0 || c != '0' {
			sigDigits++
			if sigDigits > 15 {
				return 0, false
			}
		}
		mant = mant*10 + uint64(c-'0')
		if seenDot {
			fracDigits++
			if fracDigits > 15 {
				return 0, false
			}
		}
	}
	if !seenDigit {
		return 0, false
	}
	f := float64(mant)
	if fracDigits > 0 {
		f /= pow10Table[fracDigits]
	}
	if neg {
		f = -f
	}
	return f, true
}

var pow10Table = [16]float64{
	1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7,
	1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
}

// CompareValues compares two non-NULL Values using PostgreSQL total ordering
// (NaN == NaN and NaN > all finite/infinite values).
func CompareValues(a, b Value) (int, error) {
	if a.Kind == b.Kind {
		switch a.Kind {
		case KindInt64:
			if a.Int64 < b.Int64 {
				return -1, nil
			}
			if a.Int64 > b.Int64 {
				return 1, nil
			}
			return 0, nil
		case KindFloat64:
			return CompareFloat64(a.Float, b.Float), nil
		case KindBool:
			if a.Bool == b.Bool {
				return 0, nil
			}
			if !a.Bool {
				return -1, nil
			}
			return 1, nil
		case KindText, KindBytes, KindArray:
			return bytes.Compare(a.Bytes, b.Bytes), nil
		}
	}
	if (a.Kind == KindInt64 || a.Kind == KindFloat64) && (b.Kind == KindInt64 || b.Kind == KindFloat64) {
		af := a.Float
		if a.Kind == KindInt64 {
			af = float64(a.Int64)
		}
		bf := b.Float
		if b.Kind == KindInt64 {
			bf = float64(b.Int64)
		}
		return CompareFloat64(af, bf), nil
	}
	if (a.Kind == KindText || a.Kind == KindArray || a.Kind == KindBytes) &&
		(b.Kind == KindText || b.Kind == KindArray || b.Kind == KindBytes) {
		return bytes.Compare(a.Bytes, b.Bytes), nil
	}
	return 0, fmt.Errorf("%w: cannot compare %s and %s", ErrTypeMismatch, a.Kind, b.Kind)
}

// CompareFloat64 compares two float64 values using PostgreSQL ordering:
// NaN == NaN and NaN > +Inf > finite > -Inf.
func CompareFloat64(a, b float64) int {
	aNaN := math.IsNaN(a)
	bNaN := math.IsNaN(b)
	if aNaN && bNaN {
		return 0
	}
	if aNaN {
		return 1
	}
	if bNaN {
		return -1
	}
	if a < b {
		return -1
	}
	if a > b {
		return 1
	}
	return 0
}

func trimASCIISpace(b []byte) []byte {
	start := 0
	for start < len(b) && textscan.IsSpace(b[start]) {
		start++
	}
	end := len(b)
	for end > start && textscan.IsSpace(b[end-1]) {
		end--
	}
	return b[start:end]
}
