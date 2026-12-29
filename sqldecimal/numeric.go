package sqldecimal

import (
	"math"
	"strconv"
)

// CheckedAddInt64 returns a + b and false on signed 64-bit overflow.
func CheckedAddInt64(a, b int64) (int64, bool) {
	if b > 0 && a > math.MaxInt64-b {
		return 0, false
	}
	if b < 0 && a < math.MinInt64-b {
		return 0, false
	}
	return a + b, true
}

// CheckedSubInt64 returns a - b and false on signed 64-bit overflow.
func CheckedSubInt64(a, b int64) (int64, bool) {
	diff := a - b
	if (a^b) < 0 && (a^diff) < 0 {
		return 0, false
	}
	return diff, true
}

// CheckedMulInt64 returns a * b and false on signed 64-bit overflow.
func CheckedMulInt64(a, b int64) (int64, bool) {
	if a == 0 || b == 0 {
		return 0, true
	}
	if a == -1 && b == math.MinInt64 || b == -1 && a == math.MinInt64 {
		return 0, false
	}
	product := a * b
	return product, product/b == a
}

// AbsInt64 returns |v| as uint64 without overflowing on math.MinInt64.
func AbsInt64(v int64) uint64 {
	if v < 0 {
		return uint64(-(v + 1)) + 1
	}
	return uint64(v)
}

// MultiplyPow10Int64 returns v * 10^scale and false on signed 64-bit overflow.
func MultiplyPow10Int64(v, scale int64) (int64, bool) {
	if scale < 0 {
		return 0, false
	}
	if scale > 18 {
		return 0, v == 0
	}
	for range scale {
		next, ok := CheckedMulInt64(v, 10)
		if !ok {
			return 0, false
		}
		v = next
	}
	return v, true
}

var pow10Exact = [23]float64{
	1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9,
	1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19,
	1e20, 1e21, 1e22,
}

// RoundOrTruncScale rounds (doRound=true) or truncates n to scale decimal
// places (negative scale rounds left of the decimal point).
func RoundOrTruncScale(n, scale float64, doRound bool) (float64, error) {
	roundOp := math.Trunc
	if doRound {
		roundOp = math.Round
	}
	sc := math.Trunc(scale)
	if sc == 0 {
		return roundOp(n), nil
	}
	absSc := math.Abs(sc)
	pow := math.Pow(10, absSc)
	if absSc < float64(len(pow10Exact)) {
		pow = pow10Exact[int(absSc)]
	}
	if math.IsInf(pow, 0) {
		if sc < 0 {
			return 0, nil
		}
		return n, nil
	}
	var res float64
	if sc < 0 {
		res = roundOp(n/pow) * pow
	} else {
		scaled := n * pow
		if math.IsInf(scaled, 0) {
			return n, nil
		}
		res = roundOp(scaled) / pow
	}
	if math.IsNaN(res) || math.IsInf(res, 0) {
		return 0, ErrNumericRange
	}
	return res, nil
}

// ParseLeadingSign inspects an optional '+' or '-' prefix of raw.
func ParseLeadingSign(raw []byte) (idx int, neg bool, ok bool) {
	if len(raw) == 0 {
		return 0, false, false
	}
	i := 0
	switch raw[0] {
	case '-':
		neg, i = true, 1
	case '+':
		i = 1
	}
	return i, neg, i < len(raw)
}

// ParseASCIIInt64 parses a strict ASCII signed base-10 integer with no spaces.
func ParseASCIIInt64(raw []byte) (int64, bool) {
	i, neg, ok := ParseLeadingSign(raw)
	if !ok {
		return 0, false
	}
	const maxPos = uint64(math.MaxInt64)
	limit := maxPos
	if neg {
		limit = maxPos + 1
	}
	var acc uint64
	for ; i < len(raw); i++ {
		d := raw[i] - '0'
		if d > 9 || acc > (limit-uint64(d))/10 {
			return 0, false
		}
		acc = acc*10 + uint64(d)
	}
	if neg {
		return int64(-acc), true
	}
	return int64(acc), true
}

// ParseASCIIInt parses a strict ASCII signed base-10 int with no spaces.
func ParseASCIIInt(s string) (int, bool) {
	i, neg, ok := parseLeadingSignString(s)
	if !ok {
		return 0, false
	}
	limit := uint64(math.MaxInt64)
	if neg {
		limit = uint64(math.MaxInt64) + 1
	}
	var acc uint64
	for ; i < len(s); i++ {
		d := s[i] - '0'
		if d > 9 || acc > (limit-uint64(d))/10 {
			return 0, false
		}
		acc = acc*10 + uint64(d)
	}
	var n int64
	if neg {
		n = int64(-acc)
	} else {
		n = int64(acc)
	}
	if n < math.MinInt || n > math.MaxInt {
		return 0, false
	}
	return int(n), true
}

func parseLeadingSignString(s string) (int, bool, bool) {
	if len(s) == 0 {
		return 0, false, false
	}
	i, neg := 0, false
	switch s[0] {
	case '-':
		neg, i = true, 1
	case '+':
		i = 1
	}
	return i, neg, i < len(s)
}

// ParseScalarFloat64 parses a finite float64 from raw with an exact
// zero-allocation fast path for mantissas <= 2^53 and <= 22 fractional digits.
func ParseScalarFloat64(raw []byte) (float64, bool) {
	i, neg, ok := ParseLeadingSign(raw)
	if !ok {
		return 0, false
	}
	const maxExactMant = uint64(1) << 53
	var mant uint64
	fracDigits := 0
	seenDot := false
	digits := 0
	fast := true
	for ; i < len(raw); i++ {
		c := raw[i]
		d := c - '0'
		if d <= 9 {
			digits++
			if seenDot {
				fracDigits++
			}
			if mant > (maxExactMant-uint64(d))/10 {
				fast = false
				break
			}
			mant = mant*10 + uint64(d)
			continue
		}
		if c == '.' && !seenDot {
			seenDot = true
			continue
		}
		fast = false
		break
	}
	if fast && digits > 0 && fracDigits < len(pow10Exact) {
		f := float64(mant)
		if fracDigits != 0 {
			f /= pow10Exact[fracDigits]
		}
		if neg {
			f = -f
		}
		return f, true
	}
	f, err := strconv.ParseFloat(string(raw), 64)
	if err != nil || math.IsNaN(f) || math.IsInf(f, 0) {
		return 0, false
	}
	return f, true
}

func isASCIISpace(c byte) bool {
	return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'
}

// TrimSQLSpace trims leading and trailing ASCII SQL whitespace characters.
func TrimSQLSpace(text string) string {
	start, end := 0, len(text)
	for start < end && isASCIISpace(text[start]) {
		start++
	}
	for end > start && isASCIISpace(text[end-1]) {
		end--
	}
	return text[start:end]
}

// AppendSQLNumeric accepts the exact decimal grammar SQL text casts allow
// (optional sign, either side of '.', optional exponent) and appends a
// canonical JSON-number spelling into dst without passing through float64.
func AppendSQLNumeric(dst []byte, text string) ([]byte, []byte, bool) {
	text = TrimSQLSpace(text)
	if len(text) == 0 {
		return dst, nil, false
	}
	i, negative := 0, false
	if text[i] == '+' || text[i] == '-' {
		negative = text[i] == '-'
		i++
	}
	intStart := i
	for i < len(text) && text[i] >= '0' && text[i] <= '9' {
		i++
	}
	intEnd := i
	fracStart, fracEnd := i, i
	if i < len(text) && text[i] == '.' {
		i++
		fracStart = i
		for i < len(text) && text[i] >= '0' && text[i] <= '9' {
			i++
		}
		fracEnd = i
	}
	if intStart == intEnd && fracStart == fracEnd {
		return dst, nil, false
	}
	expStart, expEnd := i, i
	if i < len(text) && (text[i] == 'e' || text[i] == 'E') {
		expStart = i
		i++
		if i < len(text) && (text[i] == '+' || text[i] == '-') {
			i++
		}
		digits := i
		for i < len(text) && text[i] >= '0' && text[i] <= '9' {
			i++
		}
		if i == digits {
			return dst, nil, false
		}
		expEnd = i
	}
	if i != len(text) {
		return dst, nil, false
	}

	start := len(dst)
	if negative {
		dst = append(dst, '-')
	}
	for intEnd-intStart > 1 && text[intStart] == '0' {
		intStart++
	}
	if intStart == intEnd {
		dst = append(dst, '0')
	} else {
		dst = append(dst, text[intStart:intEnd]...)
	}
	if fracStart != fracEnd {
		dst = append(dst, '.')
		dst = append(dst, text[fracStart:fracEnd]...)
	}
	if expEnd != expStart {
		dst = append(dst, text[expStart:expEnd]...)
	}
	return dst, dst[start:len(dst):len(dst)], true
}

// decimalSummary is a zero-allocation decomposition of a JSON number spelling
// sufficient for IsWholeNumber and ParseExactInt64JSON.
type decimalSummary struct {
	neg           bool
	zero          bool
	intDigits     []byte
	fracDigits    []byte
	weightCompact int64
	weightWide    bool
	weightNeg     bool
}

func parseDecimalSummary(src []byte) decimalSummary {
	var d decimalSummary
	i := 0
	if i < len(src) && src[i] == '-' {
		d.neg = true
		i++
	}
	intStart := i
	for i < len(src) && src[i] >= '0' && src[i] <= '9' {
		i++
	}
	intEnd := i
	fracStart, fracEnd := 0, 0
	if i < len(src) && src[i] == '.' {
		i++
		fracStart = i
		for i < len(src) && src[i] >= '0' && src[i] <= '9' {
			i++
		}
		fracEnd = i
	}
	var (
		exp     int64
		expNeg  bool
		expFits = true
	)
	if i < len(src) {
		i++
		if i < len(src) && src[i] == '+' {
			i++
		} else if i < len(src) && src[i] == '-' {
			expNeg = true
			i++
		}
		for i < len(src) && src[i] == '0' {
			i++
		}
		expDigits := src[i:]
		if len(expDigits) <= 18 {
			for _, c := range expDigits {
				exp = exp*10 + int64(c-'0')
			}
			if expNeg {
				exp = -exp
			}
		} else {
			expFits = false
		}
	}
	var adj int64
	intSignificant := intEnd > intStart && src[intStart] != '0'
	if intSignificant {
		adj = int64(intEnd-intStart) - 1
	} else {
		lead := -1
		for j := fracStart; j < fracEnd; j++ {
			if src[j] != '0' {
				lead = j
				break
			}
		}
		if lead < 0 {
			d.zero = true
			return d
		}
		adj = -int64(lead-fracStart) - 1
		fracStart = lead
	}
	if expFits {
		if weight, ok := CheckedAddInt64(exp, adj); ok {
			d.weightCompact = weight
		} else {
			d.weightWide = true
			d.weightNeg = expNeg
		}
	} else {
		d.weightWide = true
		d.weightNeg = expNeg
	}
	fracLast := fracEnd
	for fracLast > fracStart && src[fracLast-1] == '0' {
		fracLast--
	}
	if fracLast > fracStart {
		if intSignificant {
			d.intDigits = src[intStart:intEnd]
		}
		d.fracDigits = src[fracStart:fracLast]
	} else {
		intLast := intEnd
		for intLast > intStart && src[intLast-1] == '0' {
			intLast--
		}
		d.intDigits = src[intStart:intLast]
	}
	return d
}

// IsWholeNumber reports whether a validated JSON number spelling has no
// nonzero fractional part.
func IsWholeNumber(raw []byte) bool {
	d := parseDecimalSummary(raw)
	if d.zero {
		return true
	}
	if d.weightWide {
		return !d.weightNeg
	}
	return d.weightCompact >= int64(len(d.intDigits)+len(d.fracDigits)-1)
}

// ParseExactInt64JSON parses a validated JSON number spelling into int64 if
// and only if its exact mathematical value is an integer within [MinInt64, MaxInt64].
func ParseExactInt64JSON(raw []byte) (int64, bool) {
	d := parseDecimalSummary(raw)
	if d.zero {
		return 0, true
	}
	if d.weightWide {
		return 0, false
	}
	digits := len(d.intDigits) + len(d.fracDigits)
	if d.weightCompact < int64(digits-1) || d.weightCompact > 18 {
		return 0, false
	}
	var v uint64
	for _, c := range d.intDigits {
		v = v*10 + uint64(c-'0')
	}
	for _, c := range d.fracDigits {
		v = v*10 + uint64(c-'0')
	}
	for i := int64(digits - 1); i < d.weightCompact; i++ {
		if v > math.MaxUint64/10 {
			return 0, false
		}
		v *= 10
	}
	if d.neg {
		if v > 1<<63 {
			return 0, false
		}
		return int64(-v), true
	}
	if v > math.MaxInt64 {
		return 0, false
	}
	return int64(v), true
}
