package sqljson

import "testing"

func TestSQLJSONHelpers(t *testing.T) {
	if got := string(AppendQuotedString(nil, "a\"b\\c\n\x01")); got != `"a\"b\\c\n\u0001"` {
		t.Fatalf("AppendQuotedString = %q", got)
	}
	if n := EscapedStringLen("a\"b\\c\n\x01"); n != len(`a\"b\\c\n\u0001`) {
		t.Fatalf("EscapedStringLen = %d", n)
	}
	arr := AppendBuildArray(nil, []Scalar{
		{Kind: KindInt64, Int64: 1},
		{Kind: KindNull},
		{Kind: KindBool, Bool: true},
		{Kind: KindString, Str: "hi"},
		{Kind: KindRawJSON, Raw: []byte(`{"k":2}`)},
	})
	if string(arr) != `[1,null,true,"hi",{"k":2}]` {
		t.Fatalf("AppendBuildArray = %q", arr)
	}

	keys := []string{"a", "b", "a"}
	vals := []Scalar{
		{Kind: KindInt64, Int64: 1},
		{Kind: KindString, Str: "x"},
		{Kind: KindInt64, Int64: 2},
	}
	if got := string(AppendBuildObject(nil, keys, vals, false)); got != `{"a":1,"b":"x","a":2}` {
		t.Fatalf("AppendBuildObject(dedup=false) = %q", got)
	}
	if got := string(AppendBuildObject(nil, keys, vals, true)); got != `{"b":"x","a":2}` {
		t.Fatalf("AppendBuildObject(dedup=true) = %q", got)
	}
}

func TestSQLJSONZeroAlloc(t *testing.T) {
	if raceEnabled {
		t.Skip("AllocsPerRun skipped under -race")
	}
	keys := []string{"a", "b", "a"}
	vals := []Scalar{
		{Kind: KindInt64, Int64: 1},
		{Kind: KindString, Str: "hello"},
		{Kind: KindInt64, Int64: 2},
	}
	dst := make([]byte, 0, 128)
	if allocs := testing.AllocsPerRun(100, func() {
		dst = AppendBuildArray(dst[:0], vals)
		dst = AppendBuildObject(dst[:0], keys, vals, true)
	}); allocs != 0 {
		t.Fatalf("sqljson hot paths allocated %.2f/run", allocs)
	}
}
