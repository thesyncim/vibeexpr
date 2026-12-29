package exprjit

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"testing"
)

// tv_wave_c_smt_test.go cross-checks Wave C concrete Go helpers (HashMix64,
// SinkRadixPartition, EvalByteSliceRange, EvalRLEAgg) against Z3 SMT-LIB 2.6
// (QF_BV) models. Skips gracefully when z3 is absent unless REQUIRE_Z3=1.

func TestTVWaveCHashMix64AndRadixPartition(t *testing.T) {
	z3 := findZ3(t)

	inputs := []uint64{
		0,
		1,
		2,
		math.MaxUint64,
		uint64(1) << 63,
		(uint64(1) << 63) - 1,
		0x0123456789abcdef,
		0xdeadbeefcafebabe,
		0xbf58476d1ce4e5b9,
		0x94d049bb133111eb,
	}

	var b strings.Builder
	b.WriteString("(set-logic QF_BV)\n")
	b.WriteString("(define-fun sm_c1 () (_ BitVec 64) #xbf58476d1ce4e5b9)\n")
	b.WriteString("(define-fun sm_c2 () (_ BitVec 64) #x94d049bb133111eb)\n")
	b.WriteString("(define-fun sm_inv1 () (_ BitVec 64) #x96de1b173f119089)\n")
	b.WriteString("(define-fun sm_inv2 () (_ BitVec 64) #x319642b2d24d8ec3)\n")
	b.WriteString("(define-fun mix64 ((x (_ BitVec 64))) (_ BitVec 64)\n")
	b.WriteString("  (let ((x1 (bvxor x (bvlshr x #x000000000000001e))))\n")
	b.WriteString("  (let ((x2 (bvmul x1 sm_c1)))\n")
	b.WriteString("  (let ((x3 (bvxor x2 (bvlshr x2 #x000000000000001b))))\n")
	b.WriteString("  (let ((x4 (bvmul x3 sm_c2)))\n")
	b.WriteString("    (bvxor x4 (bvlshr x4 #x000000000000001f)))))))\n")
	b.WriteString("(define-fun rpart ((h (_ BitVec 64)) (sh (_ BitVec 64)) (bits (_ BitVec 64))) (_ BitVec 64)\n")
	b.WriteString("  (bvand (bvlshr h sh) (bvsub (bvshl #x0000000000000001 bits) #x0000000000000001)))\n")

	for _, x := range inputs {
		got := HashMix64(x)
		fmt.Fprintf(&b, "(push)\n(assert (not (= (mix64 #x%016x) #x%016x)))\n(check-sat)\n(pop)\n", x, got)
	}

	// Verify exact partition indices produced by SinkRadixPartition formula match Z3.
	for _, bits := range []uint8{1, 2, 4, 8} {
		parts := uint64(1) << bits
		mask := parts - 1
		for _, shift := range []uint8{0, 7, 32, 56} {
			for _, x := range inputs[:4] {
				h := HashMix64(x)
				gotPart := (h >> shift) & mask
				if gotPart >= parts {
					t.Fatalf("partition out of range: bits=%d shift=%d x=%#x got=%d parts=%d", bits, shift, x, gotPart, parts)
				}
				fmt.Fprintf(&b, "(push)\n(assert (not (= (rpart (mix64 #x%016x) #x%016x #x%016x) #x%016x)))\n(check-sat)\n(pop)\n",
					x, uint64(shift), uint64(bits), gotPart)
			}
		}
	}

	// Conservation sanity check via interpreter SinkRadixPartition.
	keys := []int64{math.MinInt64, -101, -1, 0, 1, 42, 999, math.MaxInt64}
	vals := []int64{10, -3, 7, 0, 5, 11, -2, 13}
	var wantSum int64
	for _, v := range vals {
		wantSum += v
	}
	prog := Program{
		NumCols:    2,
		Nodes:      []Node{{Op: OpColRef, Col: 1, A: -1, B: -1, C: -1}},
		FilterNode: -1,
		Sink:       SinkRadixPartition,
		ValueNode:  0,
		GroupCol:   0,
	}
	for _, bits := range []uint8{1, 2, 3, 4} {
		parts := 1 << bits
		outKeys := make([][]int64, parts)
		outVals := make([][]int64, parts)
		for p := range parts {
			outKeys[p] = make([]int64, len(keys))
			outVals[p] = make([]int64, len(keys))
		}
		var in EvalInput
		in.RowCount = len(keys)
		in.Cols[0] = keys
		in.Cols[1] = vals
		in.RadixBits = bits
		in.RadixShift = uint8(bits * 3)
		in.RadixOutKeys = outKeys
		in.RadixOutVals = outVals
		in.RadixOutCounts = make([]int, parts)
		var res EvalResult
		if err := EvalInterpreted(&prog, &in, &res); err != nil {
			t.Fatalf("EvalInterpreted SinkRadixPartition bits=%d: %v", bits, err)
		}
		if res.HashOverflow {
			t.Fatalf("unexpected HashOverflow bits=%d", bits)
		}
		var gotCount int
		var gotSum int64
		for p := range parts {
			gotCount += in.RadixOutCounts[p]
			for i := range in.RadixOutCounts[p] {
				gotSum += in.RadixOutVals[p][i]
			}
		}
		if gotCount != len(keys) || gotSum != wantSum {
			t.Fatalf("conservation failed bits=%d: count=%d want=%d sum=%d want=%d", bits, gotCount, len(keys), gotSum, wantSum)
		}
	}

	// Verify all Z3 assertions return unsat.
	out := runZ3(t, z3, b.String())
	lines := strings.Fields(out)
	wantLines := len(inputs) + 4*4*4
	if len(lines) != wantLines {
		t.Fatalf("unexpected Z3 output count: got %d want %d\n%s", len(lines), wantLines, out)
	}
	for i, line := range lines {
		if line != "unsat" {
			t.Fatalf("Z3 check %d returned %q, want unsat", i, line)
		}
	}
}

func TestTVWaveCByteSliceMSB(t *testing.T) {
	z3 := findZ3(t)

	src := []int64{
		math.MinInt64,
		math.MinInt64 + 1,
		-1_000_000_000_000,
		-1,
		0,
		1,
		42,
		1_000_000_000_000,
		math.MaxInt64 - 1,
		math.MaxInt64,
	}
	col := EncodeByteSliceInt64(src)
	const signBit = uint64(1) << 63

	// Round-trip check against EncodeByteSliceInt64 / DecodeRow.
	for r, v := range src {
		if got := int64(col.DecodeRow(r)); got != v {
			t.Fatalf("DecodeRow(%d) = %d, want %d", r, got, v)
		}
	}

	var b strings.Builder
	b.WriteString("(set-logic QF_BV)\n")
	b.WriteString("(define-fun flip ((x (_ BitVec 64))) (_ BitVec 64) (bvxor x #x8000000000000000))\n")
	b.WriteString("(declare-const a (_ BitVec 64))\n")
	b.WriteString("(declare-const b (_ BitVec 64))\n")
	b.WriteString("(push)\n(assert (not (= (bvslt a b) (bvult (flip a) (flip b)))))\n(check-sat)\n(pop)\n")
	checks := 1

	ranges := [][2]int64{
		{math.MinInt64, math.MaxInt64},
		{math.MinInt64, -1},
		{0, math.MaxInt64},
		{-1, 1},
		{42, 42},
		{10, -10},
		{math.MaxInt64, math.MaxInt64},
		{math.MinInt64, math.MinInt64},
	}
	outMask := make([]uint64, (len(src)+63)>>6)
	for _, rg := range ranges {
		for _, loIncl := range []bool{false, true} {
			for _, hiIncl := range []bool{false, true} {
				loS, hiS := rg[0], rg[1]
				gotCount, err := EvalByteSliceRange(col, uint64(loS)^signBit, uint64(hiS)^signBit, loIncl, hiIncl, outMask)
				if err != nil {
					t.Fatalf("EvalByteSliceRange(%d,%d,%v,%v): %v", loS, hiS, loIncl, hiIncl, err)
				}
				var wantCount uint64
				var wantMask uint64
				for r, v := range src {
					loOK := v > loS || (loIncl && v == loS)
					hiOK := v < hiS || (hiIncl && v == hiS)
					if loOK && hiOK {
						wantCount++
						wantMask |= uint64(1) << uint(r)
					}
					// Cross-check signed range membership against flipped unsigned check in Z3.
					fmt.Fprintf(&b, "(push)\n(assert (not (= (and %s %s) (and %s %s))))\n(check-sat)\n(pop)\n",
						smtSignedCmp(v, loS, loIncl, true),
						smtSignedCmp(v, hiS, hiIncl, false),
						smtFlippedCmp(uint64(v)^signBit, uint64(loS)^signBit, loIncl, true),
						smtFlippedCmp(uint64(v)^signBit, uint64(hiS)^signBit, hiIncl, false))
					checks++
				}
				if gotCount != wantCount || outMask[0] != wantMask {
					t.Fatalf("range [%d,%d] incl=(%v,%v): got count=%d mask=%#x want count=%d mask=%#x",
						loS, hiS, loIncl, hiIncl, gotCount, outMask[0], wantCount, wantMask)
				}
			}
		}
	}

	out := runZ3(t, z3, b.String())
	lines := strings.Fields(out)
	if len(lines) != checks {
		t.Fatalf("unexpected Z3 output count: got %d want %d", len(lines), checks)
	}
	for i, line := range lines {
		if line != "unsat" {
			t.Fatalf("Z3 check %d returned %q, want unsat", i, line)
		}
	}
}

func smtSignedCmp(v, bound int64, incl, isLo bool) string {
	op := "bvsgt"
	if isLo && incl {
		op = "bvsge"
	} else if !isLo && incl {
		op = "bvsle"
	} else if !isLo && !incl {
		op = "bvslt"
	}
	return fmt.Sprintf("(%s #x%016x #x%016x)", op, uint64(v), uint64(bound))
}

func smtFlippedCmp(vu, bu uint64, incl, isLo bool) string {
	op := "bvugt"
	if isLo && incl {
		op = "bvuge"
	} else if !isLo && incl {
		op = "bvule"
	} else if !isLo && !incl {
		op = "bvult"
	}
	return fmt.Sprintf("(%s #x%016x #x%016x)", op, vu, bu)
}

func TestTVWaveCRLEAggOverflow(t *testing.T) {
	z3 := findZ3(t)

	type rleCase struct {
		name   string
		values []int64
		runs   []uint32
		nulls  []uint64
	}
	cases := []rleCase{
		{name: "min_x1", values: []int64{math.MinInt64}, runs: []uint32{1}},
		{name: "min_x2_ovf", values: []int64{math.MinInt64}, runs: []uint32{2}},
		{name: "max_x1", values: []int64{math.MaxInt64}, runs: []uint32{1}},
		{name: "max_x2_ovf", values: []int64{math.MaxInt64}, runs: []uint32{2}},
		{name: "neg1_maxu32", values: []int64{-1}, runs: []uint32{math.MaxUint32}},
		{name: "sum_pos_ovf", values: []int64{math.MaxInt64, 1}, runs: []uint32{1, 1}},
		{name: "sum_neg_ovf", values: []int64{math.MinInt64, -1}, runs: []uint32{1, 1}},
		{name: "cancel_no_ovf", values: []int64{math.MaxInt64, math.MinInt64}, runs: []uint32{1, 1}},
		{name: "all_null_run", values: []int64{math.MaxInt64, 7}, runs: []uint32{2, 3}, nulls: []uint64{0b00011}},
		{name: "partial_nulls", values: []int64{-10, 20, -3}, runs: []uint32{3, 2, 4}, nulls: []uint64{0b010101001}},
	}

	var b strings.Builder
	b.WriteString("(set-logic QF_BV)\n")
	b.WriteString("(define-fun i128_min () (_ BitVec 128) #xffffffffffffffff8000000000000000)\n")
	b.WriteString("(define-fun i128_max () (_ BitVec 128) #x00000000000000007fffffffffffffff)\n")
	b.WriteString("(define-fun i65_min () (_ BitVec 65) ((_ sign_extend 1) #x8000000000000000))\n")
	b.WriteString("(define-fun i65_max () (_ BitVec 65) ((_ sign_extend 1) #x7fffffffffffffff))\n")

	checks := 0
	for _, tc := range cases {
		var totalRows int
		for _, rl := range tc.runs {
			totalRows += int(rl)
		}
		col := RLECol{Values: tc.values, RunLens: tc.runs, TotalRows: totalRows}
		res, ovf, err := EvalRLEAgg(col, tc.nulls)
		if err != nil {
			t.Fatalf("%s: EvalRLEAgg error: %v", tc.name, err)
		}

		// Compute Z3 oracle expectation via exact signed 128-bit product and 65-bit sum.
		var rowBase int
		var accSum int64
		var accCount uint64
		var hasMin bool
		var mn, mx int64
		var z3Exprs []string
		for i, val := range tc.values {
			rl := int(tc.runs[i])
			valid := uint64(rl)
			if len(tc.nulls) > 0 {
				valid = countValidBits(tc.nulls, rowBase, rl)
			}
			rowBase += rl
			if valid == 0 {
				continue
			}
			accCount += valid
			if !hasMin {
				mn, mx, hasMin = val, val, true
			} else {
				mn = min(mn, val)
				mx = max(mx, val)
			}
			prod := val * int64(valid)
			z3Exprs = append(z3Exprs,
				fmt.Sprintf("(let ((ex (bvmul ((_ sign_extend 64) #x%016x) ((_ zero_extend 64) #x%016x)))) (or (bvslt ex i128_min) (bvsgt ex i128_max)))", uint64(val), valid),
				fmt.Sprintf("(let ((es (bvadd ((_ sign_extend 1) #x%016x) ((_ sign_extend 1) #x%016x)))) (or (bvslt es i65_min) (bvsgt es i65_max)))", uint64(accSum), uint64(prod)),
			)
			accSum += prod
		}
		if res.Count != accCount || res.Sum != accSum || res.HasMin != hasMin || (hasMin && (res.Min != mn || res.Max != mx)) {
			t.Fatalf("%s: agg mismatch got=%+v want count=%d sum=%d min=%d max=%d", tc.name, res, accCount, accSum, mn, mx)
		}
		ovfExpr := "false"
		if len(z3Exprs) > 0 {
			ovfExpr = "(or " + strings.Join(z3Exprs, " ") + ")"
		}
		fmt.Fprintf(&b, "(push)\n(assert (not (= %s %s)))\n(check-sat)\n(pop)\n", strconv.FormatBool(ovf), ovfExpr)
		checks++
	}

	out := runZ3(t, z3, b.String())
	lines := strings.Fields(out)
	if len(lines) != checks {
		t.Fatalf("unexpected Z3 output count: got %d want %d", len(lines), checks)
	}
	for i, line := range lines {
		if line != "unsat" {
			t.Fatalf("Z3 check %d (%s) returned %q, want unsat", i, cases[i].name, line)
		}
	}
}
