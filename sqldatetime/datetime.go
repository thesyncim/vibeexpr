// Package sqldatetime provides pure, zero-allocation SQL timestamp parsing,
// canonical UTC microsecond formatting, PostgreSQL time-of-day and ISO date
// formatting, epoch conversion, and interval-arithmetic kernels.
package sqldatetime

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"time"
)

// ErrNumericRange is returned when an epoch timestamp falls outside the
// representable SQL range [0001-01-01, 10000-01-01) UTC.
var ErrNumericRange = errors.New("sqldatetime: timestamp out of range")

// CanonicalTimestamptzLayout is the fixed-width UTC microsecond layout where
// bytewise string ordering agrees with chronological ordering.
const CanonicalTimestamptzLayout = "2006-01-02T15:04:05.000000Z"

const (
	// PostgresEpochUnixSeconds is 2000-01-01 00:00:00 UTC.
	PostgresEpochUnixSeconds = 946684800
	// MinTimestampUnixMicros is 0001-01-01 00:00:00 UTC in unix microseconds.
	MinTimestampUnixMicros = -62135596800 * 1_000_000
	// EndTimestampUnixMicros is 10000-01-01 00:00:00 UTC (exclusive).
	EndTimestampUnixMicros = 253402300800 * 1_000_000
)

var unifiedTimestampLayouts = [...]string{
	time.RFC3339Nano,
	time.RFC3339,
	"2006-01-02T15:04:05.999999999-0700",
	"2006-01-02T15:04:05-0700",
	"2006-01-02T15:04:05.999999999-07",
	"2006-01-02T15:04:05-07",
	"2006-01-02T15:04:05.999999999",
	"2006-01-02T15:04:05",
	"2006-01-02 15:04:05.999999999Z07:00",
	"2006-01-02 15:04:05Z07:00",
	"2006-01-02 15:04:05.999999999-0700",
	"2006-01-02 15:04:05-0700",
	"2006-01-02 15:04:05.999999999-07",
	"2006-01-02 15:04:05-07",
	"2006-01-02 15:04:05.999999999",
	"2006-01-02 15:04:05",
	"2006-01-02",
}

// TimestampTypeKind classifies a SQL column or cast type as non-timestamp,
// TIMESTAMP WITHOUT TIME ZONE, or TIMESTAMPTZ (TIMESTAMP WITH TIME ZONE).
type TimestampTypeKind uint8

const (
	TimestampTypeNone TimestampTypeKind = iota
	TimestampTypeNoTZ
	TimestampTypeWithTZ
)

// EqualFoldASCII reports whether a equals already-lowercase ASCII string lower,
// folding only ASCII A-Z.
func EqualFoldASCII(a, lower string) bool {
	if len(a) != len(lower) {
		return false
	}
	for i := 0; i < len(a); i++ {
		c := a[i]
		if c >= 'A' && c <= 'Z' {
			c += 'a' - 'A'
		}
		if c != lower[i] {
			return false
		}
	}
	return true
}

// ClassifyTimestampSQLType classifies sqlType into TimestampTypeNone,
// TimestampTypeNoTZ, or TimestampTypeWithTZ while ignoring optional precision
// modifiers.
func ClassifyTimestampSQLType(sqlType string) TimestampTypeKind {
	s := strings.TrimSpace(sqlType)
	if len(s) < len("TIMESTAMP") || !EqualFoldASCII(s[:len("TIMESTAMP")], "timestamp") {
		return TimestampTypeNone
	}
	rest := s[len("TIMESTAMP"):]
	hasTZ := false
	if len(rest) >= 2 && EqualFoldASCII(rest[:2], "tz") {
		hasTZ = true
		rest = rest[2:]
	}
	rest = strings.TrimSpace(rest)
	if len(rest) > 0 && rest[0] == '(' {
		closeIdx := strings.IndexByte(rest, ')')
		if closeIdx < 0 {
			return TimestampTypeNone
		}
		inner := strings.TrimSpace(rest[1:closeIdx])
		if inner == "" {
			return TimestampTypeNone
		}
		for i := 0; i < len(inner); i++ {
			if inner[i] < '0' || inner[i] > '9' {
				return TimestampTypeNone
			}
		}
		rest = strings.TrimSpace(rest[closeIdx+1:])
	}
	if rest == "" {
		if hasTZ {
			return TimestampTypeWithTZ
		}
		return TimestampTypeNoTZ
	}
	if hasTZ {
		return TimestampTypeNone
	}
	fields := strings.Fields(rest)
	if len(fields) == 3 && EqualFoldASCII(fields[1], "time") && EqualFoldASCII(fields[2], "zone") {
		if EqualFoldASCII(fields[0], "with") {
			return TimestampTypeWithTZ
		}
		if EqualFoldASCII(fields[0], "without") {
			return TimestampTypeNoTZ
		}
	}
	return TimestampTypeNone
}

func daysInGregorianMonth(year, month int) int {
	switch month {
	case 1, 3, 5, 7, 8, 10, 12:
		return 31
	case 4, 6, 9, 11:
		return 30
	case 2:
		if (year%4 == 0 && year%100 != 0) || year%400 == 0 {
			return 29
		}
		return 28
	default:
		return 0
	}
}

func isValidCivilDateTime(year, month, day, hour, minute, second int) bool {
	if year < 1 || year > 9999 || month < 1 || month > 12 || day < 1 || day > daysInGregorianMonth(year, month) {
		return false
	}
	return hour >= 0 && hour <= 23 && minute >= 0 && minute <= 59 && second >= 0 && second <= 59
}

func parseDigits2(s string, i int) (int, bool) {
	c0, c1 := s[i]-'0', s[i+1]-'0'
	if c0 > 9 || c1 > 9 {
		return 0, false
	}
	return int(c0)*10 + int(c1), true
}

func parseDigits4(s string, i int) (int, bool) {
	c0, c1, c2, c3 := s[i]-'0', s[i+1]-'0', s[i+2]-'0', s[i+3]-'0'
	if c0 > 9 || c1 > 9 || c2 > 9 || c3 > 9 {
		return 0, false
	}
	return int(c0)*1000 + int(c1)*100 + int(c2)*10 + int(c3), true
}

func parseTimestampFast(s string, allowDateOnly bool) (time.Time, bool) {
	n := len(s)
	if n < 10 || s[4] != '-' || s[7] != '-' {
		return time.Time{}, false
	}
	year, ok := parseDigits4(s, 0)
	if !ok {
		return time.Time{}, false
	}
	month, ok := parseDigits2(s, 5)
	if !ok {
		return time.Time{}, false
	}
	day, ok := parseDigits2(s, 8)
	if !ok {
		return time.Time{}, false
	}
	if n == 10 {
		if !allowDateOnly || !isValidCivilDateTime(year, month, day, 0, 0, 0) {
			return time.Time{}, false
		}
		return time.Date(year, time.Month(month), day, 0, 0, 0, 0, time.UTC), true
	}
	if n < 19 || (s[10] != 'T' && s[10] != ' ') || s[13] != ':' || s[16] != ':' {
		return time.Time{}, false
	}
	hour, ok := parseDigits2(s, 11)
	if !ok {
		return time.Time{}, false
	}
	minute, ok := parseDigits2(s, 14)
	if !ok {
		return time.Time{}, false
	}
	second, ok := parseDigits2(s, 17)
	if !ok {
		return time.Time{}, false
	}
	isEndOfDay := false
	if hour == 24 && minute == 0 && second == 0 {
		if !isValidCivilDateTime(year, month, day, 0, 0, 0) {
			return time.Time{}, false
		}
		isEndOfDay = true
	} else if !isValidCivilDateTime(year, month, day, hour, minute, second) {
		return time.Time{}, false
	}
	pos := 19
	nsec := 0
	roundUp := false
	if pos < n && s[pos] == '.' {
		pos++
		fracStart := pos
		mult := 100_000_000
		for pos < n {
			d := s[pos] - '0'
			if d > 9 {
				break
			}
			idx := pos - fracStart
			if isEndOfDay && d != 0 {
				return time.Time{}, false
			}
			if idx < 6 {
				nsec += int(d) * mult
				mult /= 10
			} else if idx == 6 && d >= 5 {
				roundUp = true
			}
			pos++
		}
		if pos == fracStart {
			return time.Time{}, false
		}
	}
	loc := time.UTC
	if pos != n {
		switch s[pos] {
		case 'Z', 'z':
			if pos+1 != n {
				return time.Time{}, false
			}
		case '+', '-':
			sign := 1
			if s[pos] == '-' {
				sign = -1
			}
			pos++
			rem := n - pos
			if rem != 2 && rem != 4 && rem != 5 {
				return time.Time{}, false
			}
			offH, ok := parseDigits2(s, pos)
			if !ok || offH > 23 {
				return time.Time{}, false
			}
			offM := 0
			if rem == 4 {
				offM, ok = parseDigits2(s, pos+2)
				if !ok || offM > 59 {
					return time.Time{}, false
				}
			} else if rem == 5 {
				if s[pos+2] != ':' {
					return time.Time{}, false
				}
				offM, ok = parseDigits2(s, pos+3)
				if !ok || offM > 59 {
					return time.Time{}, false
				}
			}
			offSec := sign * (offH*3600 + offM*60)
			if offSec != 0 {
				loc = time.FixedZone("", offSec)
			}
		default:
			return time.Time{}, false
		}
	}
	var t time.Time
	if isEndOfDay {
		t = time.Date(year, time.Month(month), day, 0, 0, 0, 0, loc).AddDate(0, 0, 1)
	} else {
		t = time.Date(year, time.Month(month), day, hour, minute, second, nsec, loc)
		if roundUp {
			t = t.Add(time.Microsecond)
		}
	}
	if t.Year() < 1 || t.Year() > 9999 {
		return time.Time{}, false
	}
	return t, true
}

func finalizeParsedTimestamp(t time.Time) (time.Time, bool) {
	if rem := t.Nanosecond() % 1000; rem >= 500 {
		t = t.Add(time.Duration(1000 - rem))
	} else if rem > 0 {
		t = t.Add(-time.Duration(rem))
	}
	if t.Year() < 1 || t.Year() > 9999 {
		return time.Time{}, false
	}
	return t, true
}

// ParseTimestamp parses s using unified SQL timestamp layouts (RFC3339,
// ISO-8601, PostgreSQL space-separated timestamps, and ISO dates) with a
// zero-allocation fast path.
func ParseTimestamp(s string) (time.Time, bool) {
	trimmed := strings.TrimSpace(s)
	if len(trimmed) < 10 {
		return time.Time{}, false
	}
	if t, ok := parseTimestampFast(trimmed, true); ok {
		return t, true
	}
	for i := range unifiedTimestampLayouts {
		if t, err := time.Parse(unifiedTimestampLayouts[i], trimmed); err == nil {
			return finalizeParsedTimestamp(t)
		}
	}
	return time.Time{}, false
}

// ParseTimestampNoTZ parses s using PostgreSQL TIMESTAMP WITHOUT TIME ZONE
// semantics, discarding any timezone offset suffix.
func ParseTimestampNoTZ(s string) (time.Time, bool) {
	t, ok := ParseTimestamp(s)
	if !ok {
		return time.Time{}, false
	}
	y, mo, d := t.Date()
	h, mi, se := t.Clock()
	return time.Date(y, mo, d, h, mi, se, t.Nanosecond(), time.UTC), true
}

// ParseTimestampWithTime parses s excluding date-only strings.
func ParseTimestampWithTime(s string) (time.Time, bool) {
	trimmed := strings.TrimSpace(s)
	if len(trimmed) < 19 {
		return time.Time{}, false
	}
	if t, ok := parseTimestampFast(trimmed, false); ok {
		return t, true
	}
	for i := 0; i < len(unifiedTimestampLayouts)-1; i++ {
		if t, err := time.Parse(unifiedTimestampLayouts[i], trimmed); err == nil {
			return finalizeParsedTimestamp(t)
		}
	}
	return time.Time{}, false
}

// ParseFlexibleTimestamp parses s with ParseTimestamp and returns a descriptive
// error on failure.
func ParseFlexibleTimestamp(s string) (time.Time, error) {
	if t, ok := ParseTimestamp(s); ok {
		return t, nil
	}
	return time.Time{}, fmt.Errorf("sqldatetime: cannot parse timestamp %q", s)
}

// IsCanonicalTimestamptzString reports whether s matches
// CanonicalTimestamptzLayout with a valid civil date and wall-clock time.
func IsCanonicalTimestamptzString(s string) bool {
	if len(s) != len(CanonicalTimestamptzLayout) {
		return false
	}
	if s[4] != '-' || s[7] != '-' || s[10] != 'T' || s[13] != ':' || s[16] != ':' || s[19] != '.' || s[26] != 'Z' {
		return false
	}
	for i := 0; i < len(s); i++ {
		switch i {
		case 4, 7, 10, 13, 16, 19, 26:
			continue
		default:
			if s[i] < '0' || s[i] > '9' {
				return false
			}
		}
	}
	year := int(s[0]-'0')*1000 + int(s[1]-'0')*100 + int(s[2]-'0')*10 + int(s[3]-'0')
	month := int(s[5]-'0')*10 + int(s[6]-'0')
	day := int(s[8]-'0')*10 + int(s[9]-'0')
	hour := int(s[11]-'0')*10 + int(s[12]-'0')
	minute := int(s[14]-'0')*10 + int(s[15]-'0')
	second := int(s[17]-'0')*10 + int(s[18]-'0')
	return isValidCivilDateTime(year, month, day, hour, minute, second)
}

// IsCanonicalTimestamptzASCII reports whether raw matches
// CanonicalTimestamptzLayout with a valid civil date and wall-clock time.
func IsCanonicalTimestamptzASCII(raw []byte) bool {
	if len(raw) != len(CanonicalTimestamptzLayout) {
		return false
	}
	if raw[4] != '-' || raw[7] != '-' || raw[10] != 'T' || raw[13] != ':' || raw[16] != ':' || raw[19] != '.' || raw[26] != 'Z' {
		return false
	}
	for i, b := range raw {
		switch i {
		case 4, 7, 10, 13, 16, 19, 26:
			continue
		default:
			if b < '0' || b > '9' {
				return false
			}
		}
	}
	year := int(raw[0]-'0')*1000 + int(raw[1]-'0')*100 + int(raw[2]-'0')*10 + int(raw[3]-'0')
	month := int(raw[5]-'0')*10 + int(raw[6]-'0')
	day := int(raw[8]-'0')*10 + int(raw[9]-'0')
	hour := int(raw[11]-'0')*10 + int(raw[12]-'0')
	minute := int(raw[14]-'0')*10 + int(raw[15]-'0')
	second := int(raw[17]-'0')*10 + int(raw[18]-'0')
	return isValidCivilDateTime(year, month, day, hour, minute, second)
}

// FormatCanonicalTimestamptzUTC formats t in fixed-width UTC microseconds.
func FormatCanonicalTimestamptzUTC(t time.Time) string {
	var buf [len(CanonicalTimestamptzLayout)]byte
	return string(AppendCanonicalTimestamptzUTC(buf[:0], t))
}

// AppendCanonicalTimestamptzUTC appends t formatted in fixed-width UTC
// microseconds ("YYYY-MM-DDTHH:MM:SS.uuuuuuZ") to dst at 0 allocs/op.
func AppendCanonicalTimestamptzUTC(dst []byte, t time.Time) []byte {
	utc := t.UTC()
	y, mo, d := utc.Date()
	if y < 0 || y > 9999 {
		return utc.Truncate(time.Microsecond).AppendFormat(dst, CanonicalTimestamptzLayout)
	}
	h, mi, se := utc.Clock()
	usec := utc.Nanosecond() / 1000
	var b [len(CanonicalTimestamptzLayout)]byte
	b[0] = byte('0' + y/1000)
	b[1] = byte('0' + (y/100)%10)
	b[2] = byte('0' + (y/10)%10)
	b[3] = byte('0' + y%10)
	b[4] = '-'
	b[5] = byte('0' + int(mo)/10)
	b[6] = byte('0' + int(mo)%10)
	b[7] = '-'
	b[8] = byte('0' + d/10)
	b[9] = byte('0' + d%10)
	b[10] = 'T'
	b[11] = byte('0' + h/10)
	b[12] = byte('0' + h%10)
	b[13] = ':'
	b[14] = byte('0' + mi/10)
	b[15] = byte('0' + mi%10)
	b[16] = ':'
	b[17] = byte('0' + se/10)
	b[18] = byte('0' + se%10)
	b[19] = '.'
	b[20] = byte('0' + usec/100000)
	b[21] = byte('0' + (usec/10000)%10)
	b[22] = byte('0' + (usec/1000)%10)
	b[23] = byte('0' + (usec/100)%10)
	b[24] = byte('0' + (usec/10)%10)
	b[25] = byte('0' + usec%10)
	b[26] = 'Z'
	return append(dst, b[:]...)
}

// AppendISODate appends YYYY-MM-DD to dst at 0 allocs/op.
func AppendISODate(dst []byte, t time.Time) []byte {
	y, m, d := t.Date()
	if y >= 0 && y <= 9999 {
		return append(dst,
			byte('0'+y/1000), byte('0'+(y/100)%10), byte('0'+(y/10)%10), byte('0'+y%10),
			'-',
			byte('0'+int(m)/10), byte('0'+int(m)%10),
			'-',
			byte('0'+d/10), byte('0'+d%10),
		)
	}
	return t.AppendFormat(dst, "2006-01-02")
}

// AppendPGTimeOfDay appends t's UTC time of day in PostgreSQL TIME format:
// HH:MM:SS, optional fractional microseconds with trailing zeros stripped, and
// optional "+00" suffix when withTZ is true.
func AppendPGTimeOfDay(dst []byte, t time.Time, withTZ bool) []byte {
	t = t.UTC()
	dst = appendTwoDigits(dst, t.Hour())
	dst = append(dst, ':')
	dst = appendTwoDigits(dst, t.Minute())
	dst = append(dst, ':')
	dst = appendTwoDigits(dst, t.Second())
	if us := t.Nanosecond() / 1000; us != 0 {
		var frac [6]byte
		for i := 5; i >= 0; i-- {
			frac[i] = byte('0' + us%10)
			us /= 10
		}
		n := 6
		for n > 0 && frac[n-1] == '0' {
			n--
		}
		dst = append(dst, '.')
		dst = append(dst, frac[:n]...)
	}
	if withTZ {
		dst = append(dst, "+00"...)
	}
	return dst
}

func appendTwoDigits(dst []byte, v int) []byte {
	return append(dst, byte('0'+v/10), byte('0'+v%10))
}

// InfiniteTimestamp returns the canonical spelling of PostgreSQL's infinite
// timestamp literals ("infinity" or "-infinity").
func InfiniteTimestamp(s string) (string, bool) {
	s = strings.TrimSpace(s)
	switch {
	case EqualFoldASCII(s, "infinity"), EqualFoldASCII(s, "+infinity"):
		return "infinity", true
	case EqualFoldASCII(s, "-infinity"):
		return "-infinity", true
	}
	return "", false
}

// AddPGInterval adds years, months, days, and sub-day duration to ts using
// PostgreSQL's month-end clamping semantics (Jan 31 + 1 month = Feb 28).
func AddPGInterval(ts time.Time, years, months, days int, dur time.Duration) time.Time {
	if years != 0 || months != 0 {
		y := ts.Year() + years
		m := int(ts.Month()) - 1 + months
		q := m / 12
		r := m % 12
		if r < 0 {
			r += 12
			q--
		}
		y += q
		targetMonth := time.Month(r + 1)
		lastDay := time.Date(y, targetMonth+1, 0, 0, 0, 0, 0, time.UTC).Day()
		d := ts.Day()
		if d > lastDay {
			d = lastDay
		}
		ts = time.Date(y, targetMonth, d, ts.Hour(), ts.Minute(), ts.Second(), ts.Nanosecond(), ts.Location())
	}
	if days != 0 {
		ts = ts.AddDate(0, 0, days)
	}
	if dur != 0 {
		ts = ts.Add(dur)
	}
	return ts
}

// TimestampFromEpochSeconds converts seconds since 1970-01-01 00:00:00 UTC to
// a UTC timestamp matching PostgreSQL's to_timestamp(double precision): shift
// to the 2000-01-01 epoch first, then round to nearest microsecond ties-to-even.
func TimestampFromEpochSeconds(secs float64) (time.Time, error) {
	if !(secs >= -62135596801 && secs <= 253402300801) {
		return time.Time{}, ErrNumericRange
	}
	micros := int64(math.RoundToEven((secs-PostgresEpochUnixSeconds)*1e6)) + PostgresEpochUnixSeconds*1_000_000
	if micros < MinTimestampUnixMicros || micros >= EndTimestampUnixMicros {
		return time.Time{}, ErrNumericRange
	}
	return time.UnixMicro(micros).UTC(), nil
}

// RoundTimestampToPrecision truncates/rounds t to PostgreSQL fractional-second
// precision p (0..6; values >= 6 truncate to microseconds).
func RoundTimestampToPrecision(t time.Time, precision int) (time.Time, error) {
	if precision < 0 {
		return time.Time{}, fmt.Errorf("sqldatetime: precision %d must be non-negative", precision)
	}
	if precision >= 6 {
		return t.Truncate(time.Microsecond), nil
	}
	unit := time.Second
	for i := 0; i < precision; i++ {
		unit /= 10
	}
	return t.Truncate(time.Microsecond).Round(unit), nil
}

// ParseTimestampForArith parses a timestamp with time or an ISO date-only
// string for timestamp ± interval arithmetic.
func ParseTimestampForArith(s string) (t time.Time, hasTime bool, ok bool) {
	s = strings.TrimSpace(s)
	if t, ok := ParseTimestampWithTime(s); ok {
		return t, true, true
	}
	if t, err := time.Parse("2006-01-02", s); err == nil {
		if t.Year() < 1 || t.Year() > 9999 {
			return time.Time{}, false, false
		}
		return t, false, true
	}
	return time.Time{}, false, false
}

// AppendTimestampIntervalArith applies a pre-parsed interval delta to a
// timestamp string (handling ±infinity and preserving date-only format when
// !hasTime && dur == 0), appending the result into dst at 0 allocs/op.
func AppendTimestampIntervalArith(
	dst []byte,
	tsStr string,
	years, months, days int,
	dur time.Duration,
	subtract bool,
) ([]byte, bool) {
	ts, hasTime, ok := ParseTimestampForArith(tsStr)
	if !ok {
		if infinite, iok := InfiniteTimestamp(tsStr); iok {
			return append(dst, infinite...), true
		}
		return dst, false
	}
	if subtract {
		years, months, days, dur = -years, -months, -days, -dur
	}
	res := AddPGInterval(ts, years, months, days, dur)
	if !hasTime && dur == 0 {
		if res.Year() < 1 || res.Year() > 9999 {
			return dst, false
		}
		return AppendISODate(dst, res), true
	}
	if utc := res.UTC(); utc.Year() < 1 || utc.Year() > 9999 {
		return dst, false
	}
	return AppendCanonicalTimestamptzUTC(dst, res), true
}
