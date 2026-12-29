package sqlfunc

import "testing"

func TestUnaccentExtendedAndEdgeCases(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"", ""},
		{"plain ASCII 0123456789", "plain ASCII 0123456789"},
		{"ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏ", "AAAAAAAECEEEEIIII"},
		{"ÐÑÒÓÔÕÖ×ØÙÚÛÜÝÞß", "DNOOOOO×OUUUUYTHss"},
		{"àáâãäåæçèéêëìíîï", "aaaaaaaeceeeeiiii"},
		{"ðñòóôõö÷øùúûüýþÿ", "dnooooo÷ouuuuythy"},
		{"ȘșȚțǍǎǏǐǑǒǓǔẞ", "SsTtAaIiOoUuSS"},
		{"ﬀﬁﬂﬃﬄ", "fffiflffiffl"},
		{"cafe\u0301 ac\u0327a\u0303o", "cafe acao"},
		{"日本語 🚀", "日本語 🚀"},
		{"\xff\xfe", "\xff\xfe"},
	}
	var buf [128]byte
	for _, tc := range cases {
		got := string(appendUnaccent(buf[:0], []byte(tc.in)))
		if got != tc.want {
			t.Fatalf("appendUnaccent(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	if !raceDetectorEnabled {
		src := []byte("Acórdão n.º 42/2024 — Contratação Pública ﬀﬁﬂ ȘșȚț")
		allocs := testing.AllocsPerRun(200, func() {
			buf = [128]byte{}
			_ = appendUnaccent(buf[:0], src)
		})
		if allocs != 0 {
			t.Fatalf("appendUnaccent allocs = %v, want 0", allocs)
		}
	}
}

func FuzzParseCreateFunction(f *testing.F) {
	for _, ddl := range []string{
		"",
		ddlImmutableUnaccent,
		`CREATE FUNCTION f(x INT) RETURNS INT LANGUAGE SQL IMMUTABLE AS $$ SELECT x + 1 $$`,
		`CREATE OR REPLACE FUNCTION p(a TEXT, b INT DEFAULT 0) RETURNS TEXT LANGUAGE plpgsql AS $b$ BEGIN RETURN a; END; $b$`,
		`CREATE FUNCTION bad(`,
		`NOT A FUNCTION`,
	} {
		f.Add(ddl)
	}
	f.Fuzz(func(t *testing.T, ddl string) {
		_, _ = ParseCreateFunction(ddl)
	})
}

func FuzzCompileTrigger(f *testing.F) {
	for _, body := range []string{
		"",
		`BEGIN RETURN NEW; END;`,
		`BEGIN IF NEW.x > 0 THEN RETURN NEW; END IF; RETURN OLD; END;`,
		`BEGIN RAISE EXCEPTION 'nope'; END;`,
		`INVALID`,
	} {
		f.Add(body)
	}
	f.Fuzz(func(t *testing.T, body string) {
		_, _ = CompileTrigger(body)
	})
}
