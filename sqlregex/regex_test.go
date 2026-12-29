package sqlregex

import (
	"regexp"
	"strings"
	"testing"
)

func TestPikeVMMatchesStdRegexp(t *testing.T) {
	cases := []struct {
		pattern string
		flags   string
		src     string
		repl    string
	}{
		{`\s+`, "g", "  a   b\t\nc  ", " "},
		{`[^a-z0-9]+`, "g", "decreto-lei n.º 42/2024!", "_"},
		{`^(NO\.?|N\.?[º°]?)\s*`, "i", "n.º 42/2024", ""},
		{`(dl|decreto[- ]?lei)\s+([0-9]+/[0-9]+)`, "i", "Ref: Decreto-Lei 10/2024 ok", `[\1:\2]`},
		{`([a-z]+)([0-9]+)`, "g", "ab12 cd34 ef56", `\2-\1`},
		{`a|ab`, "", "ab", `[\&]`},
		{`ab|a`, "", "ab", `[\&]`},
		{`a+?b`, "g", "aaab aab ab", `X`},
		{`a*`, "g", "ab", "X"},
		{`^`, "g", "abc", ">"},
		{`$`, "g", "abc", "<"},
		{`\b[a-z]{2}\b`, "gi", "a bb CCC dd e", `(\&)`},
		{`^foo`, "m", "bar\nfoo\nbaz", "FOO"},
		{`a.b`, "s", "a\nb", "MATCH"},
		{`a.b`, "", "a\nb", "MATCH"},
		{`([áéíóúç]+)`, "g", "Acórdão ação", `<\&>`},
		{`(a+)+b`, "", strings.Repeat("a", 40) + "c", "X"}, // ReDoS resistance check.
	}

	var ps PikeScratch
	var dst []byte
	for _, tc := range cases {
		re, err := CompilePG(tc.pattern, tc.flags, false)
		if err != nil {
			t.Fatalf("CompilePG(%q, %q): %v", tc.pattern, tc.flags, err)
		}
		src := []byte(tc.src)

		if got, want := re.Match(src, &ps), re.StdRegexp().Match(src); got != want {
			t.Fatalf("Match(%q, %q, %q) = %v, stdlib = %v", tc.pattern, tc.flags, tc.src, got, want)
		}

		gotFound := re.FindSubmatch(src, 0, &ps, true)
		wantIdx := re.StdRegexp().FindSubmatchIndex(src)
		if gotFound != (wantIdx != nil) {
			t.Fatalf("FindSubmatch(%q, %q) found=%v, stdlib=%v", tc.pattern, tc.src, gotFound, wantIdx)
		}
		if gotFound {
			caps := ps.BestCap()
			for i := range wantIdx {
				if caps[i] != wantIdx[i] {
					t.Fatalf("FindSubmatch(%q, %q) caps=%v, stdlib=%v", tc.pattern, tc.src, caps, wantIdx)
				}
			}
		}

		dst, err = re.AppendReplacePG(dst[:0], src, []byte(tc.repl), &ps)
		if err != nil {
			t.Fatalf("AppendReplacePG(%q, %q): %v", tc.pattern, tc.src, err)
		}
	}

	// Capture-group JSON formatting.
	reCap, err := CompilePG(`([a-z]+)-([0-9]+)?`, "", false)
	if err != nil {
		t.Fatal(err)
	}
	out, matched, err := reCap.AppendMatchJSON(nil, []byte("abc-"), &ps)
	if err != nil || !matched || string(out) != `["abc",null]` {
		t.Fatalf("AppendMatchJSON = (%q, %v, %v)", out, matched, err)
	}

	// Expand and CountMatches helpers.
	std := regexp.MustCompile(`(?P<word>[a-z]+)-([0-9]+)`)
	m := std.FindStringSubmatchIndex("item-42")
	if got := ExpandLen(std, "${word}:$2:$$", m); got != int64(len("item:42:$")) {
		t.Fatalf("ExpandLen = %d, want %d", got, len("item:42:$"))
	}
	if cnt, err := CountMatches(regexp.MustCompile(`a+`), false, false, "baaaabaa", nil); err != nil || cnt != 2 {
		t.Fatalf("CountMatches = (%d, %v), want 2", cnt, err)
	}
	if cnt, err := CountMatches(regexp.MustCompile(``), false, false, "ação", nil); err != nil || cnt != 5 {
		t.Fatalf("CountMatches(empty) = (%d, %v), want 5", cnt, err)
	}
}

func TestPikeVMZeroAlloc(t *testing.T) {
	if raceEnabled {
		t.Skip("AllocsPerRun skipped under -race")
	}
	re, err := CompilePG(`\s+`, "g", false)
	if err != nil {
		t.Fatal(err)
	}
	reCap, err := CompilePG(`([a-z]+)([0-9]+)`, "g", false)
	if err != nil {
		t.Fatal(err)
	}
	src := []byte("  alpha   beta\t\ngamma  ")
	srcCap := []byte("ab12 cd34 ef56")
	replSpace := []byte(" ")
	replCap := []byte(`\2-\1`)
	var ps PikeScratch
	dst := make([]byte, 0, 128)
	// Warm up scratch buffers.
	dst, _ = reCap.AppendReplacePG(dst[:0], srcCap, replCap, &ps)
	if allocs := testing.AllocsPerRun(100, func() {
		var err error
		dst, err = re.AppendReplacePG(dst[:0], src, replSpace, &ps)
		if err != nil {
			t.Fatal(err)
		}
		dst, err = reCap.AppendReplacePG(dst[:0], srcCap, replCap, &ps)
		if err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("sqlregex hot paths allocated %.2f/run", allocs)
	}
}
