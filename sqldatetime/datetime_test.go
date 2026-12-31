package sqldatetime

import (
	"math"
	"testing"
	"time"
)

func TestDateTimeParsingFormattingAndArith(t *testing.T) {
	if got := ClassifyTimestampSQLType("timestamp(3) with time zone"); got != TimestampTypeWithTZ {
		t.Fatalf("ClassifyTimestampSQLType = %v, want WithTZ", got)
	}
	if got := ClassifyTimestampSQLType("TIMESTAMPTZ(6)"); got != TimestampTypeWithTZ {
		t.Fatalf("ClassifyTimestampSQLType = %v, want WithTZ", got)
	}
	if got := ClassifyTimestampSQLType("timestamp(0) without time zone"); got != TimestampTypeNoTZ {
		t.Fatalf("ClassifyTimestampSQLType = %v, want NoTZ", got)
	}

	ts, ok := ParseTimestamp("2026-12-29T13:15:30.123456+02:00")
	if !ok {
		t.Fatal("ParseTimestamp failed")
	}
	canon := FormatCanonicalTimestamptzUTC(ts)
	if canon != "2026-12-29T11:15:30.123456Z" {
		t.Fatalf("FormatCanonicalTimestamptzUTC = %q", canon)
	}
	if !IsCanonicalTimestamptzString(canon) || !IsCanonicalTimestamptzASCII([]byte(canon)) {
		t.Fatal("expected canonical timestamp")
	}
	if IsCanonicalTimestamptzString("2026-02-30T00:00:00.000000Z") {
		t.Fatal("expected invalid date rejected")
	}

	noTZ, ok := ParseTimestampNoTZ("2026-12-29T13:15:30+05:00")
	if !ok || FormatCanonicalTimestamptzUTC(noTZ) != "2026-12-29T13:15:30.000000Z" {
		t.Fatalf("ParseTimestampNoTZ = %v (%v)", noTZ, ok)
	}

	// Month-end clamping: Jan 31 + 1 month = Feb 28 (non-leap) or Feb 29 (leap).
	jan31 := time.Date(2025, 1, 31, 10, 0, 0, 0, time.UTC)
	if got := string(AppendISODate(nil, AddPGInterval(jan31, 0, 1, 0, 0))); got != "2025-02-28" {
		t.Fatalf("Jan 31 2025 + 1 month = %q, want 2025-02-28", got)
	}
	jan31Leap := time.Date(2024, 1, 31, 10, 0, 0, 0, time.UTC)
	if got := string(AppendISODate(nil, AddPGInterval(jan31Leap, 0, 1, 0, 0))); got != "2024-02-29" {
		t.Fatalf("Jan 31 2024 + 1 month = %q, want 2024-02-29", got)
	}

	if got, ok := AppendTimestampIntervalArith(nil, "2025-01-31", 0, 1, 0, 0, false); !ok || string(got) != "2025-02-28" {
		t.Fatalf("AppendTimestampIntervalArith = (%q, %v)", got, ok)
	}
	if got, ok := AppendTimestampIntervalArith(nil, "infinity", 0, 1, 0, 0, false); !ok || string(got) != "infinity" {
		t.Fatalf("AppendTimestampIntervalArith(infinity) = (%q, %v)", got, ok)
	}

	if got := string(AppendPGTimeOfDay(nil, time.Date(2026, 1, 1, 9, 5, 3, 120_000_000, time.UTC), true)); got != "09:05:03.12+00" {
		t.Fatalf("AppendPGTimeOfDay = %q", got)
	}

	epoch, err := TimestampFromEpochSeconds(0)
	if err != nil || FormatCanonicalTimestamptzUTC(epoch) != "1970-01-01T00:00:00.000000Z" {
		t.Fatalf("TimestampFromEpochSeconds(0) = (%v, %v)", epoch, err)
	}
	if _, err := TimestampFromEpochSeconds(math.NaN()); err == nil {
		t.Fatal("expected NaN rejected")
	}

	rounded, err := RoundTimestampToPrecision(time.Date(2026, 1, 1, 0, 0, 0, 500_000_000, time.UTC), 0)
	if err != nil || rounded.Second() != 1 {
		t.Fatalf("RoundTimestampToPrecision = (%v, %v)", rounded, err)
	}
}

func TestDateTimeZeroAlloc(t *testing.T) {
	if raceEnabled {
		t.Skip("AllocsPerRun skipped under -race")
	}
	tm := time.Date(2026, 12, 29, 13, 15, 30, 123_456_000, time.UTC)
	buf := make([]byte, 0, 64)
	if allocs := testing.AllocsPerRun(100, func() {
		buf = AppendCanonicalTimestamptzUTC(buf[:0], tm)
		buf = AppendISODate(buf[:0], tm)
		buf = AppendPGTimeOfDay(buf[:0], tm, true)
		if !IsCanonicalTimestamptzString("2026-12-29T13:15:30.123456Z") {
			t.Fatal("expected canonical")
		}
		if _, ok := ParseTimestamp("2026-12-29T13:15:30.123456Z"); !ok {
			t.Fatal("expected parsed")
		}
	}); allocs != 0 {
		t.Fatalf("sqldatetime hot paths allocated %.2f/run", allocs)
	}
}

func TestDateTimeParsingEdgeCases(t *testing.T) {
	validCases := []struct {
		in   string
		want string
	}{
		// Lowercase 'z'
		{"2026-05-10T12:34:56z", "2026-05-10T12:34:56.000000Z"},
		{"2026-05-10 12:34:56.123456z", "2026-05-10T12:34:56.123456Z"},
		// Compact 4-digit TZ offsets (±HHMM)
		{"2026-05-10T12:30:00+0530", "2026-05-10T07:00:00.000000Z"},
		{"2026-05-10T12:30:00-0800", "2026-05-10T20:30:00.000000Z"},
		{"2026-05-10 12:30:00.25+0000", "2026-05-10T12:30:00.250000Z"},
		// 24:00:00 end-of-day
		{"2026-05-10T24:00:00Z", "2026-05-11T00:00:00.000000Z"},
		{"2026-05-10 24:00:00.000000Z", "2026-05-11T00:00:00.000000Z"},
		{"2026-05-10T24:00:00.000000000000z", "2026-05-11T00:00:00.000000Z"},
		{"2024-02-28T24:00:00Z", "2024-02-29T00:00:00.000000Z"},
		{"2025-02-28T24:00:00Z", "2025-03-01T00:00:00.000000Z"},
		{"2026-12-31T24:00:00Z", "2027-01-01T00:00:00.000000Z"},
		// Sub-microsecond half-up rounding & >9 fractional digits
		{"2026-05-10T12:00:00.1234564Z", "2026-05-10T12:00:00.123456Z"},
		{"2026-05-10T12:00:00.1234565Z", "2026-05-10T12:00:00.123457Z"},
		{"2026-05-10T12:00:00.1234564999999Z", "2026-05-10T12:00:00.123456Z"},
		{"2026-05-10T12:00:00.1234565000001Z", "2026-05-10T12:00:00.123457Z"},
		{"2026-05-10T12:00:00.9999995Z", "2026-05-10T12:00:01.000000Z"},
		{"2026-05-10T23:59:59.9999999Z", "2026-05-11T00:00:00.000000Z"},
		{"2026-12-31T23:59:59.999999999999Z", "2027-01-01T00:00:00.000000Z"},
	}
	for _, tc := range validCases {
		ts, ok := ParseTimestamp(tc.in)
		if !ok {
			t.Fatalf("ParseTimestamp(%q) failed, want %s", tc.in, tc.want)
		}
		if got := FormatCanonicalTimestamptzUTC(ts); got != tc.want {
			t.Fatalf("ParseTimestamp(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	invalidCases := []string{
		"0000-01-01",
		"0000-01-01T00:00:00Z",
		"0000-12-31 23:59:59+00:00",
		"2026-05-10T24:00:01Z",
		"2026-05-10T24:01:00Z",
		"2026-05-10T24:00:00.1Z",
		"2026-05-10T24:00:00.0000000001Z",
		"9999-12-31T24:00:00Z",
		"9999-12-31T23:59:59.9999999Z",
	}
	for _, s := range invalidCases {
		if ts, ok := ParseTimestamp(s); ok {
			t.Fatalf("ParseTimestamp(%q) succeeded with %v, want rejection", s, ts)
		}
		if len(s) >= 19 {
			if ts, ok := ParseTimestampWithTime(s); ok {
				t.Fatalf("ParseTimestampWithTime(%q) succeeded with %v, want rejection", s, ts)
			}
		}
		if _, _, ok := ParseTimestampForArith(s); ok {
			t.Fatalf("ParseTimestampForArith(%q) succeeded, want rejection", s)
		}
	}
	if IsCanonicalTimestamptzString("0000-01-01T00:00:00.000000Z") {
		t.Fatal("expected year 0000 canonical string rejected")
	}
	if IsCanonicalTimestamptzASCII([]byte("0000-01-01T00:00:00.000000Z")) {
		t.Fatal("expected year 0000 canonical ASCII rejected")
	}

	// AppendTimestampIntervalArith year overflow/underflow bounds [0001..9999].
	arithOutOfRange := []struct {
		ts       string
		years    int
		days     int
		dur      time.Duration
		subtract bool
	}{
		{"9999-12-31", 0, 1, 0, false},
		{"9999-12-31", 1, 0, 0, false},
		{"9999-12-31T23:59:59Z", 0, 0, time.Second, false},
		{"9999-12-31T20:00:00-05:00", 0, 0, 0, false},
		{"0001-01-01", 0, 1, 0, true},
		{"0001-01-01", 2, 0, 0, true},
		{"0001-01-01T00:00:00Z", 0, 0, time.Second, true},
		{"0001-01-01T00:00:00+05:00", 0, 0, 0, false},
	}
	for _, tc := range arithOutOfRange {
		if out, ok := AppendTimestampIntervalArith(nil, tc.ts, tc.years, 0, tc.days, tc.dur, tc.subtract); ok {
			t.Fatalf("AppendTimestampIntervalArith(%q, y=%d, d=%d, dur=%v, sub=%v) = %q, want ok=false",
				tc.ts, tc.years, tc.days, tc.dur, tc.subtract, out)
		}
	}
}
