package sqltext

import (
	"bytes"
	"testing"
)

func TestTextAndStringKernels(t *testing.T) {
	if !IsASCII([]byte("hello world 1234567890")) || IsASCII([]byte("olá")) {
		t.Fatal("IsASCII mismatch")
	}
	if !IsASCIIString("hello world 1234567890") || IsASCIIString("olá") {
		t.Fatal("IsASCIIString mismatch")
	}
	if got := RuneCount([]byte("ação")); got != 4 {
		t.Fatalf("RuneCount = %d, want 4", got)
	}
	if got := RuneCountString("ação"); got != 4 {
		t.Fatalf("RuneCountString = %d, want 4", got)
	}

	if got, ch := AppendCaseBytes(nil, []byte("HELLO WORLD 0123456789!"), true); !ch || string(got) != "hello world 0123456789!" {
		t.Fatalf("AppendCaseBytes(lower) = (%q, %v)", got, ch)
	}
	if _, ch := AppendCaseBytes(nil, []byte("already lower 123456789"), true); ch {
		t.Fatal("expected changed=false")
	}
	if got, ch := AppendCaseBytes(nil, []byte("hello world 0123456789!"), false); !ch || string(got) != "HELLO WORLD 0123456789!" {
		t.Fatalf("AppendCaseBytes(upper) = (%q, %v)", got, ch)
	}
	if got, ch := AppendCaseBytes(nil, []byte("ação"), false); !ch || string(got) != "AÇÃO" {
		t.Fatalf("AppendCaseBytes UTF-8 = (%q, %v)", got, ch)
	}

	if got := TrimLeftSpace("          hello  "); got != "hello  " {
		t.Fatalf("TrimLeftSpace = %q", got)
	}
	if got := TrimRightSpace("  hello          "); got != "  hello" {
		t.Fatalf("TrimRightSpace = %q", got)
	}
	if got := string(TrimCutsetBytes([]byte("xxhelloyy"), []byte("xy"), true, true)); got != "hello" {
		t.Fatalf("TrimCutsetBytes = %q", got)
	}

	if got, err := SplitPartBytes([]byte("a,b,c"), []byte(","), -1); err != nil || string(got) != "c" {
		t.Fatalf("SplitPartBytes(-1) = (%q, %v)", got, err)
	}
	if got := SplitPartSlice("a,b,c", ",", 2); got != "b" {
		t.Fatalf("SplitPartSlice = %q", got)
	}
	if got, err := SubstringBytes([]byte("ação123"), 2, true, 3); err != nil || string(got) != "ção" {
		t.Fatalf("SubstringBytes = (%q, %v)", got, err)
	}
	if got := SubstrSlice("ação123", 2, true, 3); got != "ção" {
		t.Fatalf("SubstrSlice = %q", got)
	}
	if got := string(LeftBytes([]byte("ação"), 2)); got != "aç" {
		t.Fatalf("LeftBytes = %q", got)
	}
	if got := string(RightBytes([]byte("ação"), 2)); got != "ão" {
		t.Fatalf("RightBytes = %q", got)
	}
	if got := StrposBytes([]byte("ação"), []byte("ão")); got != 3 {
		t.Fatalf("StrposBytes = %d, want 3", got)
	}
	if got := string(AppendReverseBytes(nil, []byte("ação"))); got != "oãça" {
		t.Fatalf("AppendReverseBytes = %q", got)
	}
	if got := string(AppendInitcapBytes(nil, []byte("hi THOMAS-o'neill"))); got != "Hi Thomas-O'Neill" {
		t.Fatalf("AppendInitcapBytes = %q", got)
	}
	if got := string(AppendTranslateBytes(nil, []byte("12345"), []byte("143"), []byte("ax"))); got != "a2x5" {
		t.Fatalf("AppendTranslateBytes = %q", got)
	}

	pad, err := AppendPadBytes(nil, []byte("hi"), 5, []byte("xy"), true)
	if err != nil || string(pad) != "xyxhi" {
		t.Fatalf("AppendPadBytes = (%q, %v)", pad, err)
	}
	rep, err := AppendReplaceBytes(nil, []byte("a-b-c"), []byte("-"), []byte("++"), 1)
	if err != nil || string(rep) != "a++b++c" {
		t.Fatalf("AppendReplaceBytes = (%q, %v)", rep, err)
	}

	likeCases := []struct {
		text, pat string
		esc       byte
		fold      bool
		want      bool
	}{
		{"hello world", "h%d", 0, false, true},
		{"Hello World", "h%WORLD", 0, true, true},
		{"100% pure", `100\% pure`, '\\', false, true},
		{"ação", "A_ÃO", 0, true, true},
		{"abcdef", "a%c%z", 0, false, false},
	}
	for _, tc := range likeCases {
		if got := MatchLike([]byte(tc.text), []byte(tc.pat), tc.esc, tc.fold); got != tc.want {
			t.Fatalf("MatchLike(%q, %q, fold=%v) = %v, want %v", tc.text, tc.pat, tc.fold, got, tc.want)
		}
	}

	var idBuf IdentifierBuffer
	if got := idBuf.Lower("already_lower"); got != "already_lower" {
		t.Fatalf("IdentifierBuffer.Lower = %q", got)
	}
	if got := idBuf.Qualified("Public", "Users"); got != "public.users" {
		t.Fatalf("IdentifierBuffer.Qualified = %q", got)
	}
	if got := MatchWord("SeLeCt", "insert", "select"); got != "select" {
		t.Fatalf("MatchWord = %q", got)
	}
}

func TestTextHotPathsZeroAlloc(t *testing.T) {
	if raceEnabled {
		t.Skip("AllocsPerRun skipped under -race")
	}
	ascii := bytes.Repeat([]byte("AbCdEfGh"), 32)
	pat := []byte("%EfG%Gh")
	dst := make([]byte, 0, 512)
	if allocs := testing.AllocsPerRun(100, func() {
		if !IsASCII(ascii) {
			t.Fatal("expected ASCII")
		}
		if RuneCount(ascii) != len(ascii) {
			t.Fatal("RuneCount mismatch")
		}
		dst, _ = AppendCaseBytes(dst[:0], ascii, true)
		dst = AppendReverseBytes(dst[:0], ascii)
		dst = AppendInitcapBytes(dst[:0], ascii)
		dst = AppendTranslateBytes(dst[:0], ascii, []byte("Ab"), []byte("Xy"))
		if !MatchLike(ascii, pat, 0, false) {
			t.Fatal("MatchLike mismatch")
		}
	}); allocs != 0 {
		t.Fatalf("sqltext hot paths allocated %.2f/run", allocs)
	}
}
