package pginput

import (
	"errors"
	"testing"
	"time"
)

// Expectations were taken from PostgreSQL 18 with DateStyle ISO, MDY.
func TestParseDateMatchesPostgreSQL(t *testing.T) {
	now := time.Date(2024, 3, 10, 12, 0, 0, 0, time.UTC)
	cases := []struct {
		in, want string
		err      *Error
	}{
		{"2024-01-05", "2024-01-05", nil},
		{"2024-1-5", "2024-01-05", nil},
		{"January 5, 2024", "2024-01-05", nil},
		{"Jan 5 2024", "2024-01-05", nil},
		{"5 Jan 2024", "2024-01-05", nil},
		{"2024 Jan 5", "2024-01-05", nil},
		{"Sept 5, 2024", "2024-09-05", nil},
		{"05-Jan-2024", "2024-01-05", nil},
		{"2024-Jan-05", "2024-01-05", nil},
		{"20240105", "2024-01-05", nil},
		{"240105", "2024-01-05", nil},
		{"1/5/2024", "2024-01-05", nil},
		{"1/5/24", "2024-01-05", nil},
		{"01-05-2024", "2024-01-05", nil},
		{"2024.01.05", "2024-01-05", nil},
		{"2024/01/05", "2024-01-05", nil},
		{" 2024-01-05 ", "2024-01-05", nil},
		{"2024-01-05 10:11", "2024-01-05", nil},
		{"2024-01-05T10:11:12Z", "2024-01-05", nil},
		{"2024-02-29", "2024-02-29", nil},
		{"epoch", "1970-01-01", nil},
		{"infinity", "infinity", nil},
		{"-infinity", "-infinity", nil},
		{"today", "2024-03-10", nil},
		{"tomorrow", "2024-03-11", nil},
		{"yesterday", "2024-03-09", nil},
		{"garbage", "", ErrDateTimeSyntax},
		{"", "", ErrDateTimeSyntax},
		{"Jan 5", "", ErrDateTimeSyntax},
		{"2024-01-05 garbage", "", ErrDateTimeSyntax},
		{"2024-13-01", "", ErrDateTimeField},
		{"2024-02-30", "", ErrDateTimeField},
		{"2023-02-29", "", ErrDateTimeField},
		{"0000-01-01", "", ErrDateTimeField},
		{"24-01-05", "", ErrDateTimeField},
		{"January 32 2024", "", ErrDateTimeField},
		{"2024-01-05 25:00", "", ErrDateTimeField},
		{"10000-01-01", "", ErrDateRange},
		{"2024-01-05 BC", "", ErrDateRange},
	}
	for _, tc := range cases {
		d, err := ParseDate(tc.in, now)
		if tc.err != nil {
			if !errors.Is(err, tc.err) {
				t.Errorf("ParseDate(%q) = %v, %v; want %s", tc.in, d, err, tc.err.SQLState())
			}
			continue
		}
		if err != nil {
			t.Errorf("ParseDate(%q): %v", tc.in, err)
			continue
		}
		if got := string(AppendDate(nil, d)); got != tc.want {
			t.Errorf("ParseDate(%q) = %s, want %s", tc.in, got, tc.want)
		}
	}
}

func TestParseTimeMatchesPostgreSQL(t *testing.T) {
	cases := []struct {
		in       string
		withZone bool
		want     string
		err      *Error
	}{
		{"10:11:12", false, "10:11:12", nil},
		{"24:00", false, "24:00:00", nil},
		{"24:00:00", false, "24:00:00", nil},
		{"23:59:60", false, "24:00:00", nil},
		{"23:59:59.999999", false, "23:59:59.999999", nil},
		{"23:59:59.9999999", false, "24:00:00", nil},
		{"24:00:00 PDT", true, "24:00:00-07", nil},
		{"23:59:60 PDT", true, "24:00:00-07", nil},
		{"23:59:59.999999 PDT", true, "23:59:59.999999-07", nil},
		{"23:59:59.9999999 PDT", true, "24:00:00-07", nil},
		{"2003-03-07 15:36:39 America/New_York", false, "15:36:39", nil},
		{"2003-07-07 15:36:39 America/New_York", false, "15:36:39", nil},
		{"2003-03-07 15:36:39 America/New_York", true, "15:36:39-05", nil},
		{"2003-07-07 15:36:39 America/New_York", true, "15:36:39-04", nil},
		{"15:36:39 America/New_York", false, "", ErrDateTimeSyntax},
		{"15:36:39 America/New_York", true, "", ErrDateTimeSyntax},
		{"15:36:39 m2", true, "", ErrDateTimeSyntax},
		{"15:36:39 MSK m2", true, "", ErrDateTimeSyntax},
		{"2003-03-07 15:36:39 America/Does_Not_Exist", true, "", ErrDateTimeSyntax},
		{"24:00:00.01", false, "", ErrDateTimeField},
		{"23:59:60.01", false, "", ErrDateTimeField},
		{"24:01:00", false, "", ErrDateTimeField},
		{"25:00:00", false, "", ErrDateTimeField},
		{"24:00:00.01 PDT", true, "", ErrDateTimeField},
		{"23:59:60.01 PDT", true, "", ErrDateTimeField},
		{"24:01:00 PDT", true, "", ErrDateTimeField},
		{"25:00:00 PDT", true, "", ErrDateTimeField},
		{"1:2:3", false, "01:02:03", nil},
		{"1:2", false, "01:02:00", nil},
		{"10:11:12.1234567", false, "10:11:12.123457", nil},
		{"1:02 pm", false, "13:02:00", nil},
		{"12:00 am", false, "00:00:00", nil},
		{"12:30 pm", false, "12:30:00", nil},
		{"allballs", false, "00:00:00", nil},
		{"101112", false, "10:11:12", nil},
		{"1011", false, "10:11:00", nil},
		{"04:05:06.789-8", false, "04:05:06.789", nil},
		{"10:11:12 +02:30", false, "10:11:12", nil},
		{"2024-01-05 10:11:12", false, "10:11:12", nil},
		{"10:11+02", true, "10:11:00+02", nil},
		{"10:11:12.5 -08:30", true, "10:11:12.5-08:30", nil},
		{"10:11:12+15:59", true, "10:11:12+15:59", nil},
		{"10:11:12 Z", true, "10:11:12+00", nil},
		{"10:11 UTC", true, "10:11:00+00", nil},
		{"10:11 GMT", true, "10:11:00+00", nil},
		{"10:11 UT", true, "10:11:00+00", nil},
		{"10:11 UCT", true, "10:11:00+00", nil},
		{"04:05:06 PST", true, "04:05:06-08", nil},
		{"04:05:06 PDT", true, "04:05:06-07", nil},
		{"04:05:06 pst", true, "04:05:06-08", nil},
		{"04:05:06 PST", false, "04:05:06", nil},
		{"00:01 PDT", true, "00:01:00-07", nil},
		{"08:08 EDT", true, "08:08:00-04", nil},
		{"08:08 EST", true, "08:08:00-05", nil},
		{"08:08 CDT", true, "08:08:00-05", nil},
		{"08:08 CST", true, "08:08:00-06", nil},
		{"08:08 MDT", true, "08:08:00-06", nil},
		{"08:08 MST", true, "08:08:00-07", nil},
		{"08:08 AKST", true, "08:08:00-09", nil},
		{"08:08 AKDT", true, "08:08:00-08", nil},
		{"08:08 HST", true, "08:08:00-10", nil},
		{"08:08 AST", true, "08:08:00-04", nil},
		{"08:08 ADT", true, "08:08:00-03", nil},
		{"08:08 NST", true, "08:08:00-03:30", nil},
		{"08:08 NDT", true, "08:08:00-02:30", nil},
		{"08:08 CET", true, "08:08:00+01", nil},
		{"08:08 CEST", true, "08:08:00+02", nil},
		{"08:08 EET", true, "08:08:00+02", nil},
		{"08:08 EEST", true, "08:08:00+03", nil},
		{"08:08 WET", true, "08:08:00+00", nil},
		{"08:08 BST", true, "08:08:00+01", nil},
		{"08:08 IST", true, "08:08:00+02", nil},
		{"08:08 JST", true, "08:08:00+09", nil},
		{"08:08 KST", true, "08:08:00+09", nil},
		{"08:08 AEST", true, "08:08:00+10", nil},
		{"08:08 AEDT", true, "08:08:00+11", nil},
		{"08:08 ACST", true, "08:08:00+09:30", nil},
		{"08:08 ACDT", true, "08:08:00+10:30", nil},
		{"08:08 AWST", true, "08:08:00+08", nil},
		{"08:08 NZST", true, "08:08:00+12", nil},
		{"08:08 NZDT", true, "08:08:00+13", nil},
		{"08:08 MET", true, "08:08:00+01", nil},
		{"08:08 MEST", true, "08:08:00+02", nil},
		{"11:59:59.99 PM PDT", true, "23:59:59.99-07", nil},
		{"04:05:06 PST UTC", true, "", ErrDateTimeSyntax},
		{"15:36:39 MSK", true, "", ErrDateTimeSyntax},
		{"15:36:39 WEST", true, "", ErrDateTimeSyntax},
		{"10:11:12+0530", true, "10:11:12+05:30", nil},
		{"10:11:12-08:30:15", true, "10:11:12-08:30:15", nil},
		{"10:11:12.5", true, "10:11:12.5+00", nil},
		{"garbage", false, "", ErrDateTimeSyntax},
		{"10", false, "", ErrDateTimeSyntax},
		{"25:00", false, "", ErrDateTimeField},
		{"24:00:00.1", false, "", ErrDateTimeField},
		{"13:00 pm", false, "", ErrDateTimeField},
		{"10:11:12+16", true, "", ErrTimeZoneRange},
	}
	for _, tc := range cases {
		us, zone, err := ParseTime(tc.in, tc.withZone, time.Time{})
		if tc.err != nil {
			if !errors.Is(err, tc.err) {
				t.Errorf("ParseTime(%q) = %d, %v; want %s", tc.in, us, err, tc.err.SQLState())
			}
			continue
		}
		if err != nil {
			t.Errorf("ParseTime(%q): %v", tc.in, err)
			continue
		}
		if got := string(AppendTime(nil, us, zone, tc.withZone)); got != tc.want {
			t.Errorf("ParseTime(%q) = %s, want %s", tc.in, got, tc.want)
		}
	}
	if got := testing.AllocsPerRun(100, func() {
		if _, _, err := ParseTime("04:05:06 PST", true, time.Time{}); err != nil {
			t.Fatal(err)
		}
	}); got != 0 {
		t.Errorf("ParseTime(tz abbrev) allocs = %v, want 0", got)
	}
	if got := testing.AllocsPerRun(100, func() {
		if _, _, err := ParseTime("10:11:12.123456", false, time.Time{}); err != nil {
			t.Fatal(err)
		}
	}); got != 0 {
		t.Errorf("ParseTime(iso fast) allocs = %v, want 0", got)
	}
}

func TestRoundTimeMicros(t *testing.T) {
	cases := []struct {
		micros int64
		prec   int
		want   int64
	}{
		{86_399_990_000, 2, 86_399_990_000},
		{86_399_995_000, 2, MaxTimeMicros},
		{86_399_994_999, 2, 86_399_990_000},
		{86_399_500_000, 0, MaxTimeMicros},
		{86_399_499_999, 0, 86_399_000_000},
		{12_345_678, 3, 12_346_000},
		{12_345_678, 6, 12_345_678},
		{12_345_678, -1, 12_345_678},
		{MaxTimeMicros, 2, MaxTimeMicros},
		{MaxTimeMicros + 5, 6, MaxTimeMicros},
		{-10, 2, 0},
	}
	for _, tc := range cases {
		if got := RoundTimeMicros(tc.micros, tc.prec); got != tc.want {
			t.Errorf("RoundTimeMicros(%d, %d) = %d, want %d", tc.micros, tc.prec, got, tc.want)
		}
	}
}

func TestAppendByteaHexMatchesPostgreSQL(t *testing.T) {
	ok := map[string]string{
		`\x0A0b`:  `\x0a0b`,
		`\x0a 0b`: `\x0a0b`,
		`\x`:      `\x`,
		`abc`:     `\x616263`,
		`a\\b`:    `\x615c62`,
		`a\001b`:  `\x610162`,
		``:        `\x`,
	}
	for in, want := range ok {
		got, err := AppendByteaHex(nil, in)
		if err != nil || string(got) != want {
			t.Errorf("AppendByteaHex(%q) = %q, %v; want %q", in, got, err, want)
		}
	}
	bad := map[string]*Error{`\xzz`: ErrByteaHexDigit, `\x0`: ErrByteaHexOdd, `a\q`: ErrByteaSyntax, `a\4`: ErrByteaSyntax, `\0`: ErrByteaSyntax}
	for in, want := range bad {
		if _, err := AppendByteaHex(nil, in); !errors.Is(err, want) {
			t.Errorf("AppendByteaHex(%q) err = %v, want %s", in, err, want.SQLState())
		}
	}
	var u [16]byte
	if !UUID("{A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11}", &u) || string(AppendUUID(nil, &u)) != "a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11" {
		t.Errorf("AppendUUID = %s", AppendUUID(nil, &u))
	}
}
