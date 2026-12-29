// Package sqltext provides pure, zero-allocation SQL text evaluation kernels
// including SWAR ASCII/UTF-8 classification and case-folding, trimming,
// substring/left/right/split_part slicing, padding, replace, initcap,
// translate, reverse, LIKE/ILIKE matching, and identifier normalization buffers.
package sqltext

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/thesyncim/vibekit/textscan"
)

// MaxOutputBytes caps the size of a single scalar string output produced by
// bounded byte-slice helpers.
const MaxOutputBytes = 4 << 20

// Sentinel errors returned by bounded sqltext helpers.
var (
	ErrRuntime     = errors.New("sqltext: runtime error")
	ErrOutputLimit = errors.New("sqltext: scalar output size limit exceeded")
)

const (
	swarHighBits uint64 = 0x8080808080808080
	swarSpaces   uint64 = 0x2020202020202020
)

// IsASCII reports whether src contains only 7-bit ASCII bytes.
func IsASCII(src []byte) bool {
	return textscan.FindNonASCII(src) < 0
}

// RuneCount returns the UTF-8 rune count of src using a fast ASCII scan.
func RuneCount(src []byte) int {
	pos := textscan.FindNonASCII(src)
	if pos < 0 {
		return len(src)
	}
	return pos + utf8.RuneCount(src[pos:])
}

// AppendLowerUTF8 appends UTF-8 lowercase of src into dst at 0 allocs/op.
func AppendLowerUTF8(dst, src []byte) []byte { return appendFoldUTF8(dst, src, false) }

// AppendUpperUTF8 appends UTF-8 uppercase of src into dst at 0 allocs/op.
func AppendUpperUTF8(dst, src []byte) []byte { return appendFoldUTF8(dst, src, true) }

func appendFoldUTF8(dst, src []byte, upper bool) []byte {
	for i := 0; i < len(src); {
		b := src[i]
		if b < utf8.RuneSelf {
			if upper {
				dst = append(dst, textscan.Upper(b))
			} else {
				dst = append(dst, textscan.Lower(b))
			}
			i++
			continue
		}
		r, w := utf8.DecodeRune(src[i:])
		if upper {
			r = unicode.ToUpper(r)
		} else {
			r = unicode.ToLower(r)
		}
		dst = utf8.AppendRune(dst, r)
		i += w
	}
	return dst
}

// TrimSpaceBytes trims leading and/or trailing Unicode whitespace from src
// without allocating.
func TrimSpaceBytes(src []byte, left, right bool) []byte {
	start := 0
	end := len(src)
	if left {
		for start < end {
			if src[start] < utf8.RuneSelf {
				if textscan.IsSpace(src[start]) {
					start++
					continue
				}
				break
			}
			r, w := utf8.DecodeRune(src[start:end])
			if unicode.IsSpace(r) {
				start += w
				continue
			}
			break
		}
	}
	if right {
		for end > start {
			if src[end-1] < utf8.RuneSelf {
				if textscan.IsSpace(src[end-1]) {
					end--
					continue
				}
				break
			}
			r, w := utf8.DecodeLastRune(src[start:end])
			if unicode.IsSpace(r) {
				end -= w
				continue
			}
			break
		}
	}
	return src[start:end]
}

// TrimCutsetBytes trims leading and/or trailing runes present in cutset from src
// using a 128-bit ASCII bitmask fast path with 0 allocs/op.
func TrimCutsetBytes(src, cutset []byte, left, right bool) []byte {
	if len(src) == 0 || len(cutset) == 0 {
		return src
	}
	var asciiMask [2]uint64
	hasNonASCII := false
	for i := 0; i < len(cutset); i++ {
		b := cutset[i]
		if b < utf8.RuneSelf {
			asciiMask[b>>6] |= 1 << (b & 63)
		} else {
			hasNonASCII = true
		}
	}

	start := 0
	end := len(src)
	if left {
		for start < end {
			b := src[start]
			if b < utf8.RuneSelf {
				if asciiMask[b>>6]&(1<<(b&63)) != 0 {
					start++
					continue
				}
				break
			}
			if !hasNonASCII {
				break
			}
			r, w := utf8.DecodeRune(src[start:end])
			if bytesContainsRune(cutset, r) {
				start += w
				continue
			}
			break
		}
	}
	if right {
		for end > start {
			b := src[end-1]
			if b < utf8.RuneSelf {
				if asciiMask[b>>6]&(1<<(b&63)) != 0 {
					end--
					continue
				}
				break
			}
			if !hasNonASCII {
				break
			}
			r, w := utf8.DecodeLastRune(src[start:end])
			if bytesContainsRune(cutset, r) {
				end -= w
				continue
			}
			break
		}
	}
	return src[start:end]
}

func bytesContainsRune(b []byte, target rune) bool {
	for i := 0; i < len(b); {
		r, w := utf8.DecodeRune(b[i:])
		if r == target {
			return true
		}
		i += w
	}
	return false
}

// AppendReplaceBytes appends src with every occurrence of oldB replaced by newB
// (starting from first match index idx >= 0) directly into dst, bounded by
// MaxOutputBytes.
func AppendReplaceBytes(dst, src, oldB, newB []byte, idx int) ([]byte, error) {
	startLen := len(dst)
	rest := src
	for idx >= 0 {
		if len(dst)-startLen+idx+len(newB) > MaxOutputBytes {
			return dst, ErrOutputLimit
		}
		dst = append(dst, rest[:idx]...)
		dst = append(dst, newB...)
		rest = rest[idx+len(oldB):]
		idx = bytes.Index(rest, oldB)
	}
	if len(dst)-startLen+len(rest) > MaxOutputBytes {
		return dst, ErrOutputLimit
	}
	return append(dst, rest...), nil
}

// SplitPartBytes implements PostgreSQL split_part(src, delim, field) including
// negative field indices (PostgreSQL 14+ semantics) with 0 allocs/op.
func SplitPartBytes(src, delim []byte, field int64) ([]byte, error) {
	if field == 0 {
		return nil, fmt.Errorf("%w: split_part field position must not be zero", ErrRuntime)
	}
	if len(delim) == 0 {
		if field == 1 || field == -1 {
			return src, nil
		}
		return nil, nil
	}
	if field > 0 {
		rest := src
		var cur int64 = 1
		for {
			idx := bytes.Index(rest, delim)
			if idx < 0 {
				if cur == field {
					return rest, nil
				}
				return nil, nil
			}
			if cur == field {
				return rest[:idx], nil
			}
			rest = rest[idx+len(delim):]
			cur++
		}
	}
	target := -field
	rest := src
	var cur int64 = 1
	for {
		idx := bytes.LastIndex(rest, delim)
		if idx < 0 {
			if cur == target {
				return rest, nil
			}
			return nil, nil
		}
		if cur == target {
			return rest[idx+len(delim):], nil
		}
		rest = rest[:idx]
		cur++
	}
}

// SubstringBytes implements PostgreSQL 1-based substring(src, start [, count])
// returning a subslice of src with 0 allocs/op.
func SubstringBytes(src []byte, start int64, hasLen bool, count int64) ([]byte, error) {
	if hasLen && count < 0 {
		return nil, fmt.Errorf("%w: negative substring length not allowed", ErrRuntime)
	}
	if hasLen && count == 0 {
		return nil, nil
	}
	var end int64
	if hasLen {
		if start > 0 && count > math.MaxInt64-start {
			end = math.MaxInt64
		} else {
			end = start + count
		}
		if end <= 1 {
			return nil, nil
		}
	}
	if start < 1 {
		start = 1
	}

	if IsASCII(src) {
		n := int64(len(src))
		if start > n {
			return nil, nil
		}
		sIdx := int(start - 1)
		if !hasLen || end > n+1 {
			return src[sIdx:], nil
		}
		eIdx := int(end - 1)
		if eIdx <= sIdx {
			return nil, nil
		}
		return src[sIdx:eIdx], nil
	}

	var runeIdx int64 = 1
	byteStart := -1
	byteEnd := len(src)
	for i := 0; i < len(src); {
		if runeIdx == start {
			byteStart = i
			if !hasLen {
				return src[byteStart:], nil
			}
		}
		if hasLen && runeIdx == end {
			byteEnd = i
			break
		}
		_, w := utf8.DecodeRune(src[i:])
		i += w
		runeIdx++
	}
	if byteStart < 0 || byteEnd <= byteStart {
		return nil, nil
	}
	return src[byteStart:byteEnd], nil
}

// LeftBytes implements PostgreSQL left(src, n) returning a subslice of src.
func LeftBytes(src []byte, n int64) []byte { return edgeBytes(src, n, false) }

// RightBytes implements PostgreSQL right(src, n) returning a subslice of src.
func RightBytes(src []byte, n int64) []byte { return edgeBytes(src, n, true) }

func edgeBytes(src []byte, n int64, fromRight bool) []byte {
	if n == 0 || len(src) == 0 {
		return nil
	}
	ascii := IsASCII(src)
	total := int64(len(src))
	if !ascii {
		total = int64(RuneCount(src))
	}
	if !fromRight {
		keep := n
		if n < 0 {
			keep = total + n
		}
		if keep <= 0 {
			return nil
		}
		if keep >= total {
			return src
		}
		if ascii {
			return src[:int(keep)]
		}
		end := 0
		for c := int64(0); c < keep && end < len(src); c++ {
			_, w := utf8.DecodeRune(src[end:])
			end += w
		}
		return src[:end]
	}
	skip := total - n
	if n < 0 {
		skip = -n
	}
	if skip <= 0 {
		return src
	}
	if skip >= total {
		return nil
	}
	if ascii {
		return src[int(skip):]
	}
	start := 0
	for c := int64(0); c < skip && start < len(src); c++ {
		_, w := utf8.DecodeRune(src[start:])
		start += w
	}
	return src[start:]
}

// StrposBytes implements PostgreSQL strpos(src, sub) returning a 1-based rune
// index or 0 if sub is not found.
func StrposBytes(src, sub []byte) int64 {
	if len(sub) == 0 {
		return 1
	}
	idx := bytes.Index(src, sub)
	if idx < 0 {
		return 0
	}
	return int64(RuneCount(src[:idx])) + 1
}

// AppendPadBytes implements PostgreSQL lpad (padLeft=true) and rpad
// (padLeft=false) directly into dst, bounded by MaxOutputBytes.
func AppendPadBytes(dst, src []byte, targetLen int64, fill []byte, padLeft bool) ([]byte, error) {
	if targetLen <= 0 {
		return dst, nil
	}
	if targetLen > MaxOutputBytes {
		return dst, ErrOutputLimit
	}
	srcRunes := int64(RuneCount(src))
	if srcRunes >= targetLen {
		trunc := LeftBytes(src, targetLen)
		if len(trunc) > MaxOutputBytes {
			return dst, ErrOutputLimit
		}
		return append(dst, trunc...), nil
	}
	if len(fill) == 0 {
		if len(src) > MaxOutputBytes {
			return dst, ErrOutputLimit
		}
		return append(dst, src...), nil
	}

	need := targetLen - srcRunes
	startLen := len(dst)
	if !padLeft {
		if len(src) > MaxOutputBytes {
			return dst, ErrOutputLimit
		}
		dst = append(dst, src...)
	}

	fillPos := 0
	for added := int64(0); added < need; added++ {
		if fillPos >= len(fill) {
			fillPos = 0
		}
		var w int
		if fill[fillPos] < utf8.RuneSelf {
			w = 1
		} else {
			_, w = utf8.DecodeRune(fill[fillPos:])
		}
		if len(dst)-startLen+w > MaxOutputBytes {
			return dst, ErrOutputLimit
		}
		dst = append(dst, fill[fillPos:fillPos+w]...)
		fillPos += w
	}

	if padLeft {
		if len(dst)-startLen+len(src) > MaxOutputBytes {
			return dst, ErrOutputLimit
		}
		dst = append(dst, src...)
	}
	return dst, nil
}

// MatchLike matches text against a PostgreSQL LIKE (foldCase=false) or ILIKE
// (foldCase=true) pattern using iterative two-pointer backtracking at
// 0 B/op and 0 allocs/op. Pass escape=0 to disable escaping.
func MatchLike(text, pattern []byte, escape byte, foldCase bool) bool {
	ti, pi := 0, 0
	starPI := -1
	starTI := 0

	for ti < len(text) {
		if pi < len(pattern) {
			pc := pattern[pi]
			if pc == '%' {
				for pi < len(pattern) && pattern[pi] == '%' {
					pi++
				}
				starPI = pi
				starTI = ti
				continue
			}
			if pc == '_' {
				_, tw := decodeRuneFast(text[ti:])
				ti += tw
				pi++
				continue
			}
			if escape != 0 && pc == escape && pi+1 < len(pattern) {
				pi++
			}
			pr, pw := decodeRuneFast(pattern[pi:])
			tr, tw := decodeRuneFast(text[ti:])
			if runesEqual(tr, pr, foldCase) {
				ti += tw
				pi += pw
				continue
			}
		}
		if starPI >= 0 {
			_, tw := decodeRuneFast(text[starTI:])
			starTI += tw
			ti = starTI
			pi = starPI
			continue
		}
		return false
	}

	for pi < len(pattern) && pattern[pi] == '%' {
		pi++
	}
	return pi == len(pattern)
}

func decodeRuneFast(b []byte) (rune, int) {
	if b[0] < utf8.RuneSelf {
		return rune(b[0]), 1
	}
	return utf8.DecodeRune(b)
}

func runesEqual(a, b rune, foldCase bool) bool {
	if a == b {
		return true
	}
	if !foldCase {
		return false
	}
	if a < utf8.RuneSelf && b < utf8.RuneSelf {
		if a >= 'A' && a <= 'Z' {
			a += 'a' - 'A'
		}
		if b >= 'A' && b <= 'Z' {
			b += 'a' - 'A'
		}
		return a == b
	}
	return unicode.ToLower(a) == unicode.ToLower(b)
}

// IdentifierBuffer owns lower-cased SQL identifier spellings for one parse or
// normalization pass. Already lowercase ASCII names return unchanged without
// appending to the buffer.
type IdentifierBuffer []byte

// Lower appends the lower-cased form of s only if s contains uppercase ASCII
// or non-ASCII bytes.
func (b *IdentifierBuffer) Lower(s string) string {
	for i := 0; i < len(s); i++ {
		if c := s[i]; (c >= 'A' && c <= 'Z') || c >= utf8.RuneSelf {
			start := len(*b)
			*b = append(*b, s[:i]...)
			*b = AppendLowerUTF8(*b, []byte(s[i:]))
			return string((*b)[start:])
		}
	}
	return s
}

// Qualified appends lower(schema) + "." + lower(name) into b.
func (b *IdentifierBuffer) Qualified(schema, name string) string {
	start := len(*b)
	*b = AppendLowerUTF8(*b, []byte(schema))
	*b = append(*b, '.')
	*b = AppendLowerUTF8(*b, []byte(name))
	return string((*b)[start:])
}

// MatchWord returns the canonical literal from words that matches s
// case-insensitively, or "" if none match.
func MatchWord(s string, words ...string) string {
	for _, word := range words {
		if strings.EqualFold(s, word) {
			return word
		}
	}
	return ""
}
