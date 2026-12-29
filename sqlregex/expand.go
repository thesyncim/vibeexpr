package sqlregex

import (
	"math"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

// ExtractExpandName extracts a Go regexp.Expand placeholder name (with or
// without braces) from the beginning of str.
func ExtractExpandName(str string) (name string, num int, rest string, ok bool) {
	if str == "" {
		return "", 0, "", false
	}
	brace := false
	if str[0] == '{' {
		brace = true
		str = str[1:]
	}
	i := 0
	for i < len(str) {
		r, size := utf8.DecodeRuneInString(str[i:])
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_' {
			break
		}
		i += size
	}
	if i == 0 {
		return "", 0, "", false
	}
	name = str[:i]
	if brace {
		if i >= len(str) || str[i] != '}' {
			return "", 0, "", false
		}
		i++
	}
	num = 0
	for j := 0; j < len(name); j++ {
		if name[j] < '0' || name[j] > '9' || num >= 1e8 {
			num = -1
			break
		}
		num = num*10 + int(name[j]) - '0'
	}
	if name[0] == '0' && len(name) > 1 {
		num = -1
	}
	return name, num, str[i:], true
}

// ExpandLen computes the saturated expanded byte length of template for a
// single regexp submatch index slice without allocating.
func ExpandLen(re *regexp.Regexp, template string, match []int) int64 {
	var total int64
	for len(template) > 0 {
		before, after, ok := strings.Cut(template, "$")
		if !ok {
			total = saturatedAdd(total, int64(len(template)))
			break
		}
		total = saturatedAdd(total, int64(len(before)))
		template = after
		if template != "" && template[0] == '$' {
			total = saturatedAdd(total, 1)
			template = template[1:]
			continue
		}
		name, num, rest, ok := ExtractExpandName(template)
		if !ok {
			total = saturatedAdd(total, 1)
			continue
		}
		template = rest
		if num >= 0 {
			if 2*num+1 < len(match) && match[2*num] >= 0 {
				total = saturatedAdd(total, int64(match[2*num+1]-match[2*num]))
			}
		} else if idx := re.SubexpIndex(name); idx >= 0 && 2*idx+1 < len(match) && match[2*idx] >= 0 {
			total = saturatedAdd(total, int64(match[2*idx+1]-match[2*idx]))
		}
	}
	return total
}

// CountMatches counts non-overlapping matches of re in src matching PostgreSQL
// regexp_count semantics (including empty matches and left-context anchors).
// If checkCancel is non-nil, it is invoked on each match iteration.
func CountMatches(
	re *regexp.Regexp,
	hasLeftAnchor bool,
	beginTextOnly bool,
	src string,
	checkCancel func(iter int) error,
) (int64, error) {
	if !hasLeftAnchor {
		if prefix, complete := re.LiteralPrefix(); complete {
			if prefix == "" {
				return int64(utf8.RuneCountInString(src) + 1), nil
			}
			return int64(strings.Count(src, prefix)), nil
		}
		var count int64
		pos := 0
		prevMatchEnd := -1
		iter := 0
		for pos <= len(src) {
			if checkCancel != nil {
				if err := checkCancel(iter); err != nil {
					return 0, err
				}
			}
			iter++
			loc := re.FindStringIndex(src[pos:])
			if loc == nil {
				break
			}
			m0 := pos + loc[0]
			m1 := pos + loc[1]
			accept := true
			if m1 == pos {
				if m0 == prevMatchEnd {
					accept = false
				}
				if pos < len(src) {
					_, width := utf8.DecodeRuneInString(src[pos:])
					pos += width
				} else {
					pos = len(src) + 1
				}
			} else {
				pos = m1
			}
			prevMatchEnd = m1
			if accept {
				count++
			}
		}
		return count, nil
	}
	if beginTextOnly {
		if re.MatchString(src) {
			return 1, nil
		}
		return 0, nil
	}
	return int64(len(re.FindAllStringIndex(src, -1))), nil
}

func saturatedAdd(a, b int64) int64 {
	if b > 0 && a > math.MaxInt64-b {
		return math.MaxInt64
	}
	return a + b
}
