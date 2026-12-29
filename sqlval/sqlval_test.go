package sqlval

import (
	"errors"
	"math"
	"testing"
)

func TestSQLValCastCompareAnd3VL(t *testing.T) {
	arena := make([]byte, 0, 64)
	cases := []struct {
		spec string
		want CastTarget
	}{
		{"text", CastText},
		{"VARCHAR(255)", CastText},
		{"INT4", CastInt},
		{"bigint", CastBigInt},
		{"NUMERIC(10,2)", CastFloat8},
		{"boolean", CastBool},
		{"bytea", CastBytes},
		{"text[]", CastArray},
		{"varchar(10)[]", CastArray},
	}
	for _, tc := range cases {
		got, err := ParseCastTarget(tc.spec)
		if err != nil || got != tc.want {
			t.Fatalf("ParseCastTarget(%q) = (%v, %v), want %v", tc.spec, got, err, tc.want)
		}
	}

	v, arena, err := EvalCast(Text([]byte("  -42 ")), CastInt, arena[:0])
	if err != nil || v.Kind != KindInt64 || v.Int64 != -42 {
		t.Fatalf("EvalCast(int) = (%v, %v)", v, err)
	}
	v, arena, err = EvalCast(Text([]byte("yes")), CastBool, arena[:0])
	if err != nil || v.Kind != KindBool || !v.Bool {
		t.Fatalf("EvalCast(bool) = (%v, %v)", v, err)
	}
	v, arena, err = EvalCast(Int64(123), CastText, arena[:0])
	if err != nil || v.Kind != KindText || string(v.Bytes) != "123" {
		t.Fatalf("EvalCast(text) = (%v, %v)", v, err)
	}

	// PostgreSQL float ordering: NaN == NaN and NaN > +Inf > 1 > -Inf.
	if CompareFloat64(math.NaN(), math.NaN()) != 0 {
		t.Fatal("expected NaN == NaN")
	}
	if CompareFloat64(math.NaN(), math.Inf(1)) != 1 {
		t.Fatal("expected NaN > +Inf")
	}
	if c, err := CompareValues(Int64(10), Float64(10.0)); err != nil || c != 0 {
		t.Fatalf("CompareValues(10, 10.0) = (%d, %v)", c, err)
	}

	// Exact 3VL truth table spot checks.
	if r, err := EvalLogic3VL(Bool(false), Null(), false); err != nil || !r.EqualValue(Bool(false)) {
		t.Fatalf("FALSE AND NULL = (%v, %v), want FALSE", r, err)
	}
	if r, err := EvalLogic3VL(Bool(true), Null(), false); err != nil || !r.IsNull() {
		t.Fatalf("TRUE AND NULL = (%v, %v), want NULL", r, err)
	}
	if r, err := EvalLogic3VL(Bool(true), Null(), true); err != nil || !r.EqualValue(Bool(true)) {
		t.Fatalf("TRUE OR NULL = (%v, %v), want TRUE", r, err)
	}
	if r, err := EvalLogic3VL(Bool(false), Null(), true); err != nil || !r.IsNull() {
		t.Fatalf("FALSE OR NULL = (%v, %v), want NULL", r, err)
	}

	// Arithmetic + div by zero.
	if r, err := EvalArith(OpDiv, Int64(7), Int64(2)); err != nil || !r.EqualValue(Int64(3)) {
		t.Fatalf("7 / 2 = (%v, %v), want 3", r, err)
	}
	if _, err := EvalArith(OpDiv, Int64(1), Int64(0)); !errors.Is(err, ErrDivisionByZero) {
		t.Fatalf("1 / 0 err = %v, want ErrDivisionByZero", err)
	}
	if r, err := EvalArith(OpAdd, Int64(1), Null()); err != nil || !r.IsNull() {
		t.Fatalf("1 + NULL = (%v, %v), want NULL", r, err)
	}
}

func TestSQLValZeroAlloc(t *testing.T) {
	if raceEnabled {
		t.Skip("AllocsPerRun skipped under -race")
	}
	types := []string{"text", "INT4", "bigint", "float8", "boolean", "varchar"}
	arena := make([]byte, 0, 64)
	rawNum := []byte("-123.456")
	if allocs := testing.AllocsPerRun(100, func() {
		for _, tc := range types {
			if _, err := ParseCastTarget(tc); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := ParseFloat64Bytes(rawNum); err != nil {
			t.Fatal(err)
		}
		if _, _, err := EvalCast(Int64(42), CastText, arena[:0]); err != nil {
			t.Fatal(err)
		}
		if _, err := EvalArith(OpAdd, Int64(1), Int64(2)); err != nil {
			t.Fatal(err)
		}
		if _, err := EvalLogic3VL(Bool(false), Null(), false); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("sqlval hot paths allocated %.2f/run", allocs)
	}
}
