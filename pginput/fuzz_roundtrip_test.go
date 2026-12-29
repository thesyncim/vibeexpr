package pginput

import (
	"testing"
	"time"
)

func TestRoundTripDate(t *testing.T) {
	now := time.Date(2026, 12, 29, 12, 0, 0, 0, time.UTC)
	cases := []string{
		"1970-01-01",
		"2000-02-29",
		"2026-12-29",
		"9999-12-31",
		"0001-01-01",
		"infinity",
		"-infinity",
	}
	var buf [64]byte
	for _, in := range cases {
		d, err := ParseDate(in, now)
		if err != nil {
			t.Fatalf("ParseDate(%q): %v", in, err)
		}
		got := string(AppendDate(buf[:0], d))
		d2, err := ParseDate(got, now)
		if err != nil {
			t.Fatalf("re-ParseDate(%q from %q): %v", got, in, err)
		}
		if d != d2 {
			t.Fatalf("Date round-trip mismatch for %q -> %q: %+v vs %+v", in, got, d, d2)
		}
	}
	if allocs := testing.AllocsPerRun(100, func() {
		d, err := ParseDate("2026-12-29", now)
		if err != nil {
			t.Fatal(err)
		}
		_ = AppendDate(buf[:0], d)
	}); allocs != 0 {
		t.Fatalf("Date round-trip allocs = %v, want 0", allocs)
	}
}

func TestRoundTripTime(t *testing.T) {
	now := time.Date(2026, 12, 29, 12, 0, 0, 0, time.UTC)
	cases := []struct {
		in       string
		withZone bool
	}{
		{"00:00:00", false},
		{"12:34:56.789012", false},
		{"23:59:59.999999", false},
		{"09:15:30+02:00", true},
		{"18:45:00.123-05:30", true},
		{"04:05:06Z", true},
	}
	var buf [64]byte
	for _, tc := range cases {
		us, zone, err := ParseTime(tc.in, tc.withZone, now)
		if err != nil {
			t.Fatalf("ParseTime(%q, %v): %v", tc.in, tc.withZone, err)
		}
		got := string(AppendTime(buf[:0], us, zone, tc.withZone))
		us2, zone2, err := ParseTime(got, tc.withZone, now)
		if err != nil {
			t.Fatalf("re-ParseTime(%q from %q): %v", got, tc.in, err)
		}
		if us != us2 || zone != zone2 {
			t.Fatalf("Time round-trip mismatch for %q -> %q: (%d,%d) vs (%d,%d)", tc.in, got, us, zone, us2, zone2)
		}
	}
	if allocs := testing.AllocsPerRun(100, func() {
		us, zone, err := ParseTime("18:45:00.123-05:30", true, now)
		if err != nil {
			t.Fatal(err)
		}
		_ = AppendTime(buf[:0], us, zone, true)
	}); allocs != 0 {
		t.Fatalf("Time round-trip allocs = %v, want 0", allocs)
	}
}

func TestRoundTripInterval(t *testing.T) {
	cases := []string{
		"00:00:00",
		"1 year 2 mons 3 days 04:05:06.789012",
		"-2 years -3 mons -4 days -05:06:07",
		"P1Y2M3DT4H5M6S",
		"45 days",
		"01:02:03.5",
	}
	var buf [128]byte
	for _, in := range cases {
		iv, err := ParseInterval(in)
		if err != nil {
			t.Fatalf("ParseInterval(%q): %v", in, err)
		}
		got := string(AppendInterval(buf[:0], iv))
		iv2, err := ParseInterval(got)
		if err != nil {
			t.Fatalf("re-ParseInterval(%q from %q): %v", got, in, err)
		}
		if iv != iv2 {
			t.Fatalf("Interval round-trip mismatch for %q -> %q: %+v vs %+v", in, got, iv, iv2)
		}
	}
	if allocs := testing.AllocsPerRun(100, func() {
		iv, err := ParseInterval("1 year 2 mons 3 days 04:05:06.789012")
		if err != nil {
			t.Fatal(err)
		}
		_ = AppendInterval(buf[:0], iv)
	}); allocs != 0 {
		t.Fatalf("Interval round-trip allocs = %v, want 0", allocs)
	}
}

func TestRoundTripUUID(t *testing.T) {
	cases := []string{
		"00000000-0000-0000-0000-000000000000",
		"550e8400-e29b-41d4-a716-446655440000",
		"FFFFFFFF-FFFF-FFFF-FFFF-FFFFFFFFFFFF",
		"{a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11}",
		"a0eebc999c0b4ef8bb6d6bb9bd380a11",
	}
	var u, u2 [16]byte
	var buf [40]byte
	for _, in := range cases {
		if !UUID(in, &u) {
			t.Fatalf("UUID(%q) failed", in)
		}
		got := string(AppendUUID(buf[:0], &u))
		if !UUID(got, &u2) || u != u2 {
			t.Fatalf("UUID round-trip mismatch for %q -> %q", in, got)
		}
	}
	if allocs := testing.AllocsPerRun(100, func() {
		if !UUID("550e8400-e29b-41d4-a716-446655440000", &u) {
			t.Fatal("UUID failed")
		}
		_ = AppendUUID(buf[:0], &u)
	}); allocs != 0 {
		t.Fatalf("UUID round-trip allocs = %v, want 0", allocs)
	}
}

func FuzzParseInterval(f *testing.F) {
	for _, s := range []string{
		"0",
		"1 day",
		"1 year 2 mons 3 days 04:05:06.789012",
		"-2 years 03:04:05",
		"P1Y2M3DT4H5M6.5S",
		"invalid",
		"",
		"999999999999999 years",
	} {
		f.Add(s)
	}
	var buf [128]byte
	f.Fuzz(func(t *testing.T, s string) {
		iv, err := ParseInterval(s)
		if err != nil {
			return
		}
		// parseIntervalTime currently caps the hours field at 9 digits; keep
		// exact vibedb parity while fuzzing round-trips within that bound.
		const maxRoundTripMicros = 999_999_999 * usPerHour
		if iv.Micros > maxRoundTripMicros || iv.Micros < -maxRoundTripMicros {
			_ = AppendInterval(buf[:0], iv)
			return
		}
		out := AppendInterval(buf[:0], iv)
		iv2, err := ParseInterval(string(out))
		if err != nil {
			t.Fatalf("re-parse %q (from %q): %v", out, s, err)
		}
		if iv != iv2 {
			t.Fatalf("round-trip %q -> %q: %+v != %+v", s, out, iv, iv2)
		}
	})
}

func FuzzParseDate(f *testing.F) {
	for _, s := range []string{
		"2026-12-29",
		"2000-02-29",
		"1970-01-01",
		"infinity",
		"-infinity",
		"now",
		"2026-13-01",
		"",
	} {
		f.Add(s)
	}
	now := time.Date(2026, 12, 29, 12, 0, 0, 0, time.UTC)
	var buf [64]byte
	f.Fuzz(func(t *testing.T, s string) {
		d, err := ParseDate(s, now)
		if err != nil {
			return
		}
		if d.Special != DateFinite {
			return
		}
		out := AppendDate(buf[:0], d)
		if d2, err := ParseDate(string(out), now); err != nil || d != d2 {
			t.Fatalf("Date round-trip %q -> %q: %+v vs %+v (err=%v)", s, out, d, d2, err)
		}
	})
}

func FuzzParseTime(f *testing.F) {
	for _, s := range []string{
		"00:00:00",
		"12:34:56.789012",
		"23:59:59+02:00",
		"04:05:06Z",
		"24:00:00",
		"bad",
		"",
	} {
		f.Add(s, false)
		f.Add(s, true)
	}
	now := time.Date(2026, 12, 29, 12, 0, 0, 0, time.UTC)
	var buf [64]byte
	f.Fuzz(func(t *testing.T, s string, withZone bool) {
		us, zone, err := ParseTime(s, withZone, now)
		if err != nil {
			return
		}
		out := AppendTime(buf[:0], us, zone, withZone)
		us2, zone2, err := ParseTime(string(out), withZone, now)
		if err != nil || us != us2 || zone != zone2 {
			t.Fatalf("Time round-trip %q (tz=%v) -> %q: (%d,%d) vs (%d,%d) err=%v",
				s, withZone, out, us, zone, us2, zone2, err)
		}
	})
}

func FuzzAppendByteaHex(f *testing.F) {
	for _, s := range []string{
		"",
		`\x`,
		`\x00ff`,
		`\xDEADBEEF`,
		`\x123`,
		`\xzz`,
		`abc`,
	} {
		f.Add(s)
	}
	var buf [256]byte
	f.Fuzz(func(t *testing.T, s string) {
		_, _ = AppendByteaHex(buf[:0], s)
	})
}
