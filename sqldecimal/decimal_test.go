package sqldecimal

import (
	"errors"
	"math"
	"testing"
)

func TestDecimalArithmeticExact(t *testing.T) {
	tests := []struct {
		name        string
		op          Op
		left, right string
		want        string
	}{
		{"add beyond float mantissa", OpAdd, "9007199254740993", "1", "9007199254740994"},
		{"add scales", OpAdd, "0.00000000000000000001", "2.5", "2.50000000000000000001"},
		{"add zero keeps scale", OpSubtract, "1.50", "1.50", "0.00"},
		{"subtract", OpSubtract, "1e40", "1", "9999999999999999999999999999999999999999"},
		{"multiply", OpMultiply, "123456789.123456789", "0.000000001", "0.123456789123456789"},
		{"finite divide", OpDivide, "1", "8", "0.12500000000000000000"},
		{"zero divide", OpDivide, "0e999", "7", "0.00000000000000000000"},
		{"rounded divide", OpDivide, "1", "3", "0.33333333333333333333"},
		{"half away from zero", OpDivide, "2", "3", "0.66666666666666666667"},
		{"base-10000 weight", OpDivide, "10", "4", "2.5000000000000000"},
		{"select_div_scale divide", OpDivide, "5", "2", "2.5000000000000000"},
		{"select_div_scale 5/6", OpDivide, "5", "6", "0.83333333333333333333"},
		{"negative divide", OpDivide, "-10", "4", "-2.5000000000000000"},
		{"integer divide", OpIntegerDivide, "-10", "3", "-3"},
		{"decimal modulo", OpModulo, "5.75", "0.5", "0.25"},
		{"negative modulo", OpModulo, "-5.75", "0.5", "-0.25"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var d Decimal
			var budget Budget
			budget.Begin(1 << 20)
			out, start, err := d.Binary(tc.op, []byte(tc.left), []byte(tc.right), 17, nil, &budget)
			if err != nil {
				t.Fatal(err)
			}
			got := AppendPositionalNumber(nil, out[start:])
			if string(got) != tc.want {
				t.Fatalf("%s %s %s = %s, want %s", tc.left, tc.op, tc.right, got, tc.want)
			}
			if n := PositionalNumberLen(out[start:]); n != len(got) {
				t.Fatalf("PositionalNumberLen(%q) = %d, want %d", out[start:], n, len(got))
			}
		})
	}
}

func TestDecimalDivisionByZeroBudgetAndOverflow(t *testing.T) {
	var d Decimal
	var budget Budget
	budget.Begin(1 << 20)

	_, _, err := d.Binary(OpDivide, []byte("1"), []byte("0.0"), 9, nil, &budget)
	var zero *DivisionByZeroError
	if !errors.As(err, &zero) || zero.Position() != 9 || !errors.Is(err, ErrDivisionByZero) {
		t.Fatalf("division error = %T %v", err, err)
	}

	budget.Begin(512)
	_, _, err = d.Binary(OpMultiply, []byte("123456789012345678901234567890"), []byte("123456789012345678901234567890"), 13, nil, &budget)
	var be *BudgetError
	var ble *BudgetLimitError
	if !errors.As(err, &be) || be.Position() != 13 || !errors.As(err, &ble) || !errors.Is(err, ErrBudgetExceeded) || errors.Is(err, ErrNumericRange) {
		t.Fatalf("budget error = %T %v", err, err)
	}

	budget.Begin(math.MaxInt64)
	err = d.Reserve(-1, 21, "multiplication", &budget)
	var re *NumericRangeError
	if !errors.As(err, &re) || re.Position() != 21 || !errors.Is(err, ErrNumericRange) || errors.Is(err, ErrBudgetExceeded) {
		t.Fatalf("size overflow error = %T %v", err, err)
	}
}

func TestDecimalRoundAndNumericHelpers(t *testing.T) {
	roundCases := []struct {
		raw      string
		halfEven bool
		want     int64
		ok       bool
	}{
		{"42", false, 42, true},
		{"-9223372036854775808", false, math.MinInt64, true},
		{"9223372036854775807", false, math.MaxInt64, true},
		{"9223372036854775808", false, 0, false},
		{"2.5", false, 3, true},
		{"2.5", true, 2, true},
		{"3.5", true, 4, true},
		{"-2.5", false, -3, true},
		{"-2.5", true, -2, true},
		{"0.0001", false, 0, true},
		{"0", false, 0, true},
		{"1e19", false, 0, false},
	}
	var d Decimal
	for _, tc := range roundCases {
		got, ok := d.RoundToInt64([]byte(tc.raw), tc.halfEven)
		if got != tc.want || ok != tc.ok {
			t.Fatalf("RoundToInt64(%q, %v) = (%d, %v), want (%d, %v)", tc.raw, tc.halfEven, got, ok, tc.want, tc.ok)
		}
	}

	if v, ok := RoundNumberToInt64([]byte("12.5")); !ok || v != 13 {
		t.Fatalf("RoundNumberToInt64(12.5) = (%d, %v)", v, ok)
	}
	if !IsWholeNumber([]byte("10.00")) || IsWholeNumber([]byte("10.01")) || !IsWholeNumber([]byte("1e100")) || IsWholeNumber([]byte("1e-100")) {
		t.Fatal("IsWholeNumber mismatch")
	}

	dst, norm, ok := AppendSQLNumeric(nil, "  +00123.4500e-2 \t")
	if !ok || string(norm) != "123.4500e-2" || string(dst) != "123.4500e-2" {
		t.Fatalf("AppendSQLNumeric = (%q, %v)", norm, ok)
	}
	if _, _, ok := AppendSQLNumeric(nil, "12e"); ok {
		t.Fatal("expected invalid exponent rejected")
	}
	if _, _, ok := AppendSQLNumeric(nil, ".5"); !ok {
		t.Fatal("expected .5 accepted")
	}
	if _, _, ok := AppendSQLNumeric(nil, "1."); !ok {
		t.Fatal("expected 1. accepted")
	}

	if r, err := RoundOrTruncScale(123.456, 2, true); err != nil || r != 123.46 {
		t.Fatalf("RoundOrTruncScale = (%v, %v)", r, err)
	}
	if r, err := RoundOrTruncScale(123.456, -1, false); err != nil || r != 120 {
		t.Fatalf("RoundOrTruncScale trunc = (%v, %v)", r, err)
	}
	if n, ok := ParseASCIIInt64([]byte("-42")); !ok || n != -42 {
		t.Fatalf("ParseASCIIInt64 = (%d, %v)", n, ok)
	}
	if f, ok := ParseScalarFloat64([]byte("3.14159")); !ok || f != 3.14159 {
		t.Fatalf("ParseScalarFloat64 = (%v, %v)", f, ok)
	}
	if _, ok := CheckedAddInt64(math.MaxInt64, 1); ok {
		t.Fatal("expected CheckedAddInt64 overflow")
	}
	if _, ok := CheckedSubInt64(math.MinInt64, 1); ok {
		t.Fatal("expected CheckedSubInt64 overflow")
	}
	if _, ok := CheckedMulInt64(math.MinInt64, -1); ok {
		t.Fatal("expected CheckedMulInt64 overflow")
	}
	if AbsInt64(math.MinInt64) != 1<<63 {
		t.Fatal("AbsInt64(MinInt64) mismatch")
	}
}

func TestDecimalWarmZeroAlloc(t *testing.T) {
	if raceEnabled {
		t.Skip("AllocsPerRun skipped under -race")
	}
	var d Decimal
	var budget Budget
	arena := make([]byte, 0, 128)
	left := []byte("123456789.123456789")
	right := []byte("7")
	run := func() {
		budget.Begin(1 << 20)
		var err error
		arena, _, err = d.Binary(OpDivide, left, right, 4, arena[:0], &budget)
		if err != nil {
			t.Fatal(err)
		}
	}
	run()
	if allocs := testing.AllocsPerRun(100, run); allocs != 0 {
		t.Fatalf("warmed exact arithmetic allocated %.2f/run", allocs)
	}
	if allocs := testing.AllocsPerRun(100, func() {
		arena = AppendPositionalNumber(arena[:0], []byte("1.25e-3"))
	}); allocs != 0 {
		t.Fatalf("AppendPositionalNumber allocated %.2f/run", allocs)
	}
}
