package sqltext

import (
	"encoding/binary"
	"math"
	"strings"
	"unicode"
	"unicode/utf8"
)

// IsASCIIString reports whether s contains only 7-bit ASCII bytes using a
// 64-bit SWAR scan.
func IsASCIIString(s string) bool {
	i := 0
	for ; i+8 <= len(s); i += 8 {
		w := uint64(s[i]) | uint64(s[i+1])<<8 | uint64(s[i+2])<<16 | uint64(s[i+3])<<24 |
			uint64(s[i+4])<<32 | uint64(s[i+5])<<40 | uint64(s[i+6])<<48 | uint64(s[i+7])<<56
		if w&swarHighBits != 0 {
			return false
		}
	}
	for ; i < len(s); i++ {
		if s[i] >= utf8.RuneSelf {
			return false
		}
	}
	return true
}

// RuneCountString returns the UTF-8 rune count of s using a 64-bit SWAR ASCII
// fast path.
func RuneCountString(s string) int {
	i := 0
	for ; i+8 <= len(s); i += 8 {
		w := uint64(s[i]) | uint64(s[i+1])<<8 | uint64(s[i+2])<<16 | uint64(s[i+3])<<24 |
			uint64(s[i+4])<<32 | uint64(s[i+5])<<40 | uint64(s[i+6])<<48 | uint64(s[i+7])<<56
		if w&swarHighBits != 0 {
			break
		}
	}
	for ; i < len(s); i++ {
		if s[i] >= utf8.RuneSelf {
			return i + utf8.RuneCountInString(s[i:])
		}
	}
	return len(s)
}

func isASCIISpace(c byte) bool {
	return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'
}

// TrimLeftSpace trims leading Unicode whitespace from s with an ASCII SWAR
// fast path for space runs.
func TrimLeftSpace(s string) string {
	i := 0
	if len(s) >= 8 && s[0] == ' ' {
		for i+8 <= len(s) && s[i:i+8] == "        " {
			i += 8
		}
	}
	for i < len(s) {
		c := s[i]
		if c >= utf8.RuneSelf {
			return strings.TrimLeftFunc(s[i:], unicode.IsSpace)
		}
		if !isASCIISpace(c) {
			return s[i:]
		}
		i++
	}
	return ""
}

// TrimRightSpace trims trailing Unicode whitespace from s with an ASCII SWAR
// fast path for space runs.
func TrimRightSpace(s string) string {
	i := len(s)
	if i >= 8 && s[i-1] == ' ' {
		for i >= 8 && s[i-8:i] == "        " {
			i -= 8
		}
	}
	for i > 0 {
		c := s[i-1]
		if c >= utf8.RuneSelf {
			return strings.TrimRightFunc(s[:i], unicode.IsSpace)
		}
		if !isASCIISpace(c) {
			return s[:i]
		}
		i--
	}
	return ""
}

// AppendCaseBytes appends the lower- (lower=true) or upper-cased bytes of s
// into dst using a 16-byte-unrolled carry-free SWAR ASCII fast path. It
// returns changed=false without writing to dst when s is already in the target
// case.
func AppendCaseBytes(dst []byte, s []byte, lower bool) ([]byte, bool) {
	addHi, addLo := uint64(0x1f1f1f1f1f1f1f1f), uint64(0x0505050505050505)
	loCh, hiCh := byte('a'), byte('z')
	if lower {
		addHi, addLo = 0x3f3f3f3f3f3f3f3f, 0x2525252525252525
		loCh, hiCh = 'A', 'Z'
	}
	var orAll, caseMask uint64
	i := 0
	for ; i+16 <= len(s); i += 16 {
		w0 := binary.LittleEndian.Uint64(s[i:])
		w1 := binary.LittleEndian.Uint64(s[i+8:])
		orAll |= w0 | w1
		caseMask |= ((w0 + addHi) ^ (w0 + addLo)) | ((w1 + addHi) ^ (w1 + addLo))
	}
	for ; i+8 <= len(s); i += 8 {
		w := binary.LittleEndian.Uint64(s[i:])
		orAll |= w
		caseMask |= (w + addHi) ^ (w + addLo)
	}
	if orAll&swarHighBits == 0 {
		needsChange := caseMask&swarHighBits != 0
		nonASCIIIdx := -1
		for ; i < len(s); i++ {
			c := s[i]
			if c >= utf8.RuneSelf {
				nonASCIIIdx = i
				break
			}
			if c >= loCh && c <= hiCh {
				needsChange = true
			}
		}
		if nonASCIIIdx < 0 {
			if !needsChange {
				return dst, false
			}
			start := len(dst)
			if cap(dst)-start < len(s) {
				grown := make([]byte, start+len(s))
				copy(grown, dst)
				dst = grown
			} else {
				dst = dst[:start+len(s)]
			}
			out := dst[start:]
			j := 0
			for ; j+16 <= len(s); j += 16 {
				w0 := binary.LittleEndian.Uint64(s[j:])
				w1 := binary.LittleEndian.Uint64(s[j+8:])
				m0 := ((w0 + addHi) ^ (w0 + addLo)) & swarHighBits
				m1 := ((w1 + addHi) ^ (w1 + addLo)) & swarHighBits
				if lower {
					binary.LittleEndian.PutUint64(out[j:], w0|(m0>>2))
					binary.LittleEndian.PutUint64(out[j+8:], w1|(m1>>2))
				} else {
					binary.LittleEndian.PutUint64(out[j:], w0&^(m0>>2))
					binary.LittleEndian.PutUint64(out[j+8:], w1&^(m1>>2))
				}
			}
			for ; j+8 <= len(s); j += 8 {
				w := binary.LittleEndian.Uint64(s[j:])
				mask := ((w + addHi) ^ (w + addLo)) & swarHighBits
				if lower {
					binary.LittleEndian.PutUint64(out[j:], w|(mask>>2))
				} else {
					binary.LittleEndian.PutUint64(out[j:], w&^(mask>>2))
				}
			}
			for ; j < len(s); j++ {
				c := s[j]
				if c >= loCh && c <= hiCh {
					if lower {
						c += 'a' - 'A'
					} else {
						c -= 'a' - 'A'
					}
				}
				out[j] = c
			}
			return dst, true
		}
	}
	return appendFoldUTF8(dst, s, !lower), true
}

// ClampFloatToInt clamps f into [math.MinInt32, math.MaxInt32] and converts to int.
func ClampFloatToInt(f float64) int {
	if f >= float64(math.MaxInt32) {
		return math.MaxInt32
	}
	if f <= float64(math.MinInt32) {
		return math.MinInt32
	}
	return int(f)
}

// SubstrSlice implements PostgreSQL 1-based substr(s, startF [, nF]) over Go
// strings returning a zero-alloc substring slice.
func SubstrSlice(s string, startF float64, hasLen bool, nF float64) string {
	if s == "" {
		return ""
	}
	start := 0
	if startF > 1 {
		if startF > float64(len(s))+1 {
			return ""
		}
		start = int(startF) - 1
	}
	maxLen := len(s)
	limit := maxLen
	if hasLen {
		if nF <= 0 {
			return ""
		}
		if nF < float64(maxLen) {
			limit = int(nF)
		}
		if start < len(s) {
			end := len(s)
			if start+limit < end {
				end = start + limit
			}
			if IsASCIIString(s[:end]) {
				return s[start:end]
			}
		}
	} else if IsASCIIString(s) {
		if start >= len(s) {
			return ""
		}
		return s[start:]
	}
	runeIdx := 0
	byteStart := -1
	byteEnd := len(s)
	targetEnd := -1
	if hasLen {
		targetEnd = start + limit
	}
	for i := 0; i < len(s); {
		if runeIdx == start {
			byteStart = i
		}
		if targetEnd >= 0 && runeIdx == targetEnd {
			byteEnd = i
			break
		}
		_, size := utf8.DecodeRuneInString(s[i:])
		i += size
		runeIdx++
	}
	if byteStart < 0 {
		return ""
	}
	return s[byteStart:byteEnd]
}

// LeftSlice implements PostgreSQL left(s, nF) returning a substring slice.
func LeftSlice(s string, nF float64) string { return edgeSlice(s, nF, false) }

// RightSlice implements PostgreSQL right(s, nF) returning a substring slice.
func RightSlice(s string, nF float64) string { return edgeSlice(s, nF, true) }

func edgeSlice(s string, nF float64, fromRight bool) string {
	if s == "" {
		return ""
	}
	ascii := IsASCIIString(s)
	n := ClampFloatToInt(nF)
	if n < 0 {
		if ascii {
			n += len(s)
		} else {
			n += utf8.RuneCountInString(s)
		}
	}
	if n <= 0 {
		return ""
	}
	if ascii {
		if n >= len(s) {
			return s
		}
		if fromRight {
			return s[len(s)-n:]
		}
		return s[:n]
	}
	count := 0
	if fromRight {
		for i := len(s); i > 0; {
			if count == n {
				return s[i:]
			}
			_, size := utf8.DecodeLastRuneInString(s[:i])
			i -= size
			count++
		}
		return s
	}
	for i := 0; i < len(s); {
		if count == n {
			return s[:i]
		}
		_, size := utf8.DecodeRuneInString(s[i:])
		i += size
		count++
	}
	return s
}

// SplitPartSlice implements PostgreSQL split_part(s, delim, field) returning a
// zero-alloc substring slice (including negative field indices).
func SplitPartSlice(s, delim string, field int) string {
	if delim == "" {
		total := RuneCountString(s)
		if field < 0 {
			field = total + field + 1
		}
		if field < 1 || field > total {
			return ""
		}
		if IsASCIIString(s) {
			return s[field-1 : field]
		}
		idx := 1
		for i := 0; i < len(s); {
			_, size := utf8.DecodeRuneInString(s[i:])
			if idx == field {
				return s[i : i+size]
			}
			i += size
			idx++
		}
		return ""
	}
	if field < 0 {
		total := strings.Count(s, delim) + 1
		field = total + field + 1
		if field < 1 || field > total {
			return ""
		}
	}
	part := 1
	rem := s
	for {
		idx := strings.Index(rem, delim)
		if idx < 0 {
			if part == field {
				return rem
			}
			return ""
		}
		if part == field {
			return rem[:idx]
		}
		rem = rem[idx+len(delim):]
		part++
	}
}

// AppendReverseBytes appends the rune-wise reversal of s into dst at 0 allocs/op.
func AppendReverseBytes(dst, s []byte) []byte {
	if len(s) <= 1 {
		return append(dst, s...)
	}
	if IsASCII(s) {
		start := len(dst)
		dst = append(dst, s...)
		out := dst[start:]
		for i, j := 0, len(out)-1; i < j; i, j = i+1, j-1 {
			out[i], out[j] = out[j], out[i]
		}
		return dst
	}
	for i := len(s); i > 0; {
		_, size := utf8.DecodeLastRune(s[:i])
		dst = append(dst, s[i-size:i]...)
		i -= size
	}
	return dst
}

// AppendInitcapBytes implements PostgreSQL initcap(s) directly into dst at
// 0 allocs/op.
func AppendInitcapBytes(dst, s []byte) []byte {
	if len(s) == 0 {
		return dst
	}
	newWord := true
	if IsASCII(s) {
		start := len(dst)
		dst = append(dst, s...)
		out := dst[start:]
		for i, c := range out {
			if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') {
				if newWord {
					if c >= 'a' && c <= 'z' {
						out[i] = c - ('a' - 'A')
					}
					newWord = false
				} else if c >= 'A' && c <= 'Z' {
					out[i] = c + ('a' - 'A')
				}
			} else {
				newWord = true
			}
		}
		return dst
	}
	for i := 0; i < len(s); {
		ch, size := utf8.DecodeRune(s[i:])
		if unicode.IsLetter(ch) || unicode.IsDigit(ch) {
			if newWord {
				dst = utf8.AppendRune(dst, unicode.ToUpper(ch))
				newWord = false
			} else {
				dst = utf8.AppendRune(dst, unicode.ToLower(ch))
			}
		} else {
			dst = utf8.AppendRune(dst, ch)
			newWord = true
		}
		i += size
	}
	return dst
}

// TranslateRune maps ch according to PostgreSQL translate(s, from, to) rules.
// Returns keep=false when ch appears in from at an index beyond len(to).
func TranslateRune(ch rune, from, to string) (rune, bool) {
	fi := 0
	for _, fc := range from {
		if fc == ch {
			ti := 0
			for _, tc := range to {
				if ti == fi {
					return tc, true
				}
				ti++
			}
			return 0, false
		}
		fi++
	}
	return ch, true
}

// AppendTranslateBytes implements PostgreSQL translate(s, from, to) directly
// into dst with a 128-entry ASCII lookup table fast path at 0 allocs/op.
func AppendTranslateBytes(dst, s, from, to []byte) []byte {
	if len(s) == 0 || len(from) == 0 {
		return append(dst, s...)
	}
	if IsASCII(s) && IsASCII(from) && IsASCII(to) {
		var tbl [128]int16
		for i := range tbl {
			tbl[i] = -1
		}
		for i := range len(from) {
			ch := from[i]
			if tbl[ch] != -1 {
				continue
			}
			if i < len(to) {
				tbl[ch] = int16(to[i])
			} else {
				tbl[ch] = -2
			}
		}
		for i := range len(s) {
			if mapped := tbl[s[i]]; mapped >= 0 {
				dst = append(dst, byte(mapped))
			} else if mapped == -1 {
				dst = append(dst, s[i])
			}
		}
		return dst
	}
	fromStr, toStr := string(from), string(to)
	for i := 0; i < len(s); {
		ch, size := utf8.DecodeRune(s[i:])
		if out, keep := TranslateRune(ch, fromStr, toStr); keep {
			dst = utf8.AppendRune(dst, out)
		}
		i += size
	}
	return dst
}
