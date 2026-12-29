// Package sqljson provides pure, stdlib-only JSON scalar escaping, quoting,
// array-building, and object-building helpers with zero-allocation warm paths
// over caller-owned byte buffers.
package sqljson

import "strconv"

// AppendEscapedByte appends c escaped for inclusion inside a JSON string
// literal (matching RFC 8259 control-character escaping).
func AppendEscapedByte(dst []byte, c byte) []byte {
	switch c {
	case '"':
		return append(dst, '\\', '"')
	case '\\':
		return append(dst, '\\', '\\')
	case '\b':
		return append(dst, '\\', 'b')
	case '\f':
		return append(dst, '\\', 'f')
	case '\n':
		return append(dst, '\\', 'n')
	case '\r':
		return append(dst, '\\', 'r')
	case '\t':
		return append(dst, '\\', 't')
	default:
		if c < 0x20 {
			const hex = "0123456789abcdef"
			return append(dst, '\\', 'u', '0', '0', hex[c>>4], hex[c&0x0f])
		}
		return append(dst, c)
	}
}

func needsJSONEscape(c byte) bool {
	return c == '"' || c == '\\' || c < 0x20
}

// AppendEscapedBytes appends the JSON-escaped contents of src (without outer quotes).
func AppendEscapedBytes(dst, src []byte) []byte {
	segStart := 0
	for i := 0; i < len(src); i++ {
		if needsJSONEscape(src[i]) {
			dst = append(dst, src[segStart:i]...)
			dst = AppendEscapedByte(dst, src[i])
			segStart = i + 1
		}
	}
	return append(dst, src[segStart:]...)
}

// AppendEscapedString appends the JSON-escaped contents of s (without outer quotes).
func AppendEscapedString(dst []byte, s string) []byte {
	segStart := 0
	for i := 0; i < len(s); i++ {
		if needsJSONEscape(s[i]) {
			dst = append(dst, s[segStart:i]...)
			dst = AppendEscapedByte(dst, s[i])
			segStart = i + 1
		}
	}
	return append(dst, s[segStart:]...)
}

// AppendQuotedBytes appends src wrapped in double quotes with JSON escaping.
func AppendQuotedBytes(dst, src []byte) []byte {
	dst = append(dst, '"')
	dst = AppendEscapedBytes(dst, src)
	return append(dst, '"')
}

// AppendQuotedString appends s wrapped in double quotes with JSON escaping.
func AppendQuotedString(dst []byte, s string) []byte {
	dst = append(dst, '"')
	dst = AppendEscapedString(dst, s)
	return append(dst, '"')
}

// EscapedStringLen returns the exact byte length AppendEscapedString appends.
func EscapedStringLen(s string) int {
	n := len(s)
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch c {
		case '"', '\\', '\b', '\f', '\n', '\r', '\t':
			n++
		default:
			if c < 0x20 {
				n += 5
			}
		}
	}
	return n
}

// ScalarKind identifies a JSON scalar value kind for AppendBuildArray and
// AppendBuildObject.
type ScalarKind uint8

const (
	KindNull ScalarKind = iota
	KindBool
	KindInt64
	KindFloat64
	KindString
	KindRawJSON
)

// Scalar is a flat, allocation-free value passed to AppendBuildArray and
// AppendBuildObject.
type Scalar struct {
	Kind  ScalarKind
	Bool  bool
	Int64 int64
	Float float64
	Str   string
	Raw   []byte
}

// AppendScalar appends the JSON encoding of v into dst.
func AppendScalar(dst []byte, v Scalar) []byte {
	switch v.Kind {
	case KindNull:
		return append(dst, "null"...)
	case KindBool:
		if v.Bool {
			return append(dst, "true"...)
		}
		return append(dst, "false"...)
	case KindInt64:
		return strconv.AppendInt(dst, v.Int64, 10)
	case KindFloat64:
		return strconv.AppendFloat(dst, v.Float, 'g', -1, 64)
	case KindString:
		return AppendQuotedString(dst, v.Str)
	case KindRawJSON:
		if len(v.Raw) == 0 {
			return append(dst, "null"...)
		}
		return append(dst, v.Raw...)
	default:
		return append(dst, "null"...)
	}
}

// AppendBuildArray encodes elems as a JSON array into dst (PostgreSQL
// json_build_array / jsonb_build_array).
func AppendBuildArray(dst []byte, elems []Scalar) []byte {
	dst = append(dst, '[')
	for i, e := range elems {
		if i > 0 {
			dst = append(dst, ',')
		}
		dst = AppendScalar(dst, e)
	}
	return append(dst, ']')
}

// AppendBuildObject encodes key-value pairs as a JSON object into dst.
// When dedup is true (PostgreSQL jsonb_build_object semantics), duplicate keys
// retain only their last occurrence.
func AppendBuildObject(dst []byte, keys []string, vals []Scalar, dedup bool) []byte {
	n := len(keys)
	if len(vals) < n {
		n = len(vals)
	}
	dst = append(dst, '{')
	wrote := false
	for i := range n {
		if dedup && n > 1 {
			dup := false
			for j := i + 1; j < n; j++ {
				if keys[j] == keys[i] {
					dup = true
					break
				}
			}
			if dup {
				continue
			}
		}
		if wrote {
			dst = append(dst, ',')
		}
		dst = AppendQuotedString(dst, keys[i])
		dst = append(dst, ':')
		dst = AppendScalar(dst, vals[i])
		wrote = true
	}
	return append(dst, '}')
}
