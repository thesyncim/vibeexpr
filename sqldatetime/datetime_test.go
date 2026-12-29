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
