package exprjit

import (
	"math"
	"slices"
	"testing"
)

func TestAVX512SimdFastAllSinksAndPreds(t *testing.T) {
	lengths := []int{1, 7, 8, 9, 15, 63, 64, 65, 130}
	maxN := lengths[len(lengths)-1]

	c0 := make([]int64, maxN)
	c1 := make([]int64, maxN)
	f0 := make([]float64, maxN)
	f1 := make([]float64, maxN)
	for i := range maxN {
		c0[i] = int64(i%37) - 12
		c1[i] = int64((i*7)%19) - 5
		f0[i] = float64(i%29) - 10.5
		f1[i] = float64((i*3)%13)*0.25 + 0.5
	}
	// Inject NaN and -0.0 to exercise IEEE-754 ordering parity.
	f0[0] = math.Copysign(0, -1)
	f0[1] = math.NaN()
	f0[9] = -42.5

	type tc struct {
		name string
		prog *Program
	}
	cases := []tc{
		{
			name: "sum_i64_unfiltered",
			prog: &Program{NumCols: 1, Nodes: []Node{ColRef(0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumI64},
		},
		{
			name: "sum_i64_mul_cols",
			prog: &Program{NumCols: 2, Nodes: []Node{ColRef(0), ColRef(1), Binary(OpMul, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkSumI64},
		},
		{
			name: "minmax_i64_compound_range_params",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(0), ParamI64(0), Binary(OpGt, 0, 1),
					ParamI64(1), Binary(OpLt, 0, 3),
					Binary(OpAnd, 2, 4),
					ColRef(1), Binary(OpMul, 0, 6),
				},
				FilterNode: 5, ValueNode: 7, GroupCol: -1, Sink: SinkMinMaxSumCount,
			},
		},
		{
			name: "sum_f64_mul_cols",
			prog: &Program{NumCols: 2, Nodes: []Node{F64ColRef(0), F64ColRef(1), Binary(OpF64Mul, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkSumF64},
		},
		{
			name: "minmax_f64_unfiltered_nan",
			prog: &Program{NumCols: 1, Nodes: []Node{F64ColRef(0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkMinMaxSumCountF64},
		},
		{
			name: "minmax_f64_filtered_compound",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					F64ColRef(0), ParamF64(0), Binary(OpF64Gt, 0, 1),
					F64ColRef(1), F64Const(2.0), Binary(OpF64Le, 3, 4),
					Binary(OpAnd, 2, 5),
				},
				FilterNode: 6, ValueNode: 0, GroupCol: -1, Sink: SinkMinMaxSumCountF64,
			},
		},
		{
			name: "filter_bitmask_between",
			prog: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), ParamI64(0), ParamI64(1), Ternary(OpBetween, 0, 1, 2)},
				FilterNode: 3, ValueNode: -1, GroupCol: -1, Sink: SinkFilterBitmask,
			},
		},
		{
			name: "filter_bitmask_unfiltered",
			prog: &Program{NumCols: 1, Nodes: []Node{ColRef(0)}, FilterNode: -1, ValueNode: -1, GroupCol: -1, Sink: SinkFilterBitmask},
		},
		{
			name: "filter_indices_or",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(0), ConstI64(15), Binary(OpGt, 0, 1),
					ColRef(1), ConstI64(-3), Binary(OpLt, 3, 4),
					Binary(OpOr, 2, 5),
				},
				FilterNode: 6, ValueNode: -1, GroupCol: -1, Sink: SinkFilterIndices,
			},
		},
		{
			name: "filter_indices_unfiltered",
			prog: &Program{NumCols: 1, Nodes: []Node{ColRef(0)}, FilterNode: -1, ValueNode: -1, GroupCol: -1, Sink: SinkFilterIndices},
		},
	}

	for _, sc := range cases {
		t.Run(sc.name, func(t *testing.T) {
			if _, err := VerifyIR(sc.prog); err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			for _, n := range lengths {
				needWords := (n + 63) >> 6
				makeIn := func() EvalInput {
					return EvalInput{
						RowCount:   n,
						RowBase:    100,
						Cols:       [MaxCols][]int64{0: c0[:n], 1: c1[:n]},
						F64Cols:    [MaxCols][]float64{0: f0[:n], 1: f1[:n]},
						ParamsI64:  [MaxParams]int64{0: -4, 1: 12},
						ParamsF64:  [MaxParams]float64{0: -5.0},
						OutIndices: make([]uint32, n),
						OutBitmask: make([]uint64, needWords),
					}
				}
				inWant := makeIn()
				var want EvalResult
				if err := EvalInterpreted(sc.prog, &inWant, &want); err != nil {
					t.Fatalf("n=%d EvalInterpreted: %v", n, err)
				}
				inGot := makeIn()
				var got EvalResult
				ran := evalAVX512SimdFast(sc.prog, &inGot, &got)
				if !avx512SimdBuildEnabled || !hostHasAVX512() {
					if ran {
						t.Fatalf("evalAVX512SimdFast unexpectedly ran without AVX-512 / GOEXPERIMENT=simd")
					}
					if got != (EvalResult{}) {
						t.Fatalf("evalAVX512SimdFast mutated res when returning false: %+v", got)
					}
					continue
				}
				if !ran {
					t.Fatalf("n=%d expected evalAVX512SimdFast to handle %s on AVX-512 host", n, sc.name)
				}
				if got.Count != want.Count || got.HasMin != want.HasMin || got.Sum != want.Sum || got.Min != want.Min || got.Max != want.Max {
					t.Fatalf("n=%d scalar mismatch got=%+v want=%+v", n, got, want)
				}
				if sc.prog.Sink == SinkSumF64 || sc.prog.Sink == SinkMinMaxSumCountF64 {
					if math.IsNaN(want.SumF64) != math.IsNaN(got.SumF64) ||
						(!math.IsNaN(want.SumF64) && math.Abs(got.SumF64-want.SumF64) > 1e-9) {
						t.Fatalf("n=%d SumF64 mismatch got=%v want=%v", n, got.SumF64, want.SumF64)
					}
					if sc.prog.Sink == SinkMinMaxSumCountF64 {
						if !f64BitsEqual(got.MinF64, want.MinF64) || !f64BitsEqual(got.MaxF64, want.MaxF64) {
							t.Fatalf("n=%d Min/Max F64 mismatch got=(%v,%v) want=(%v,%v)",
								n, got.MinF64, got.MaxF64, want.MinF64, want.MaxF64)
						}
					}
				}
				if sc.prog.Sink == SinkFilterBitmask && !slices.Equal(inGot.OutBitmask, inWant.OutBitmask) {
					t.Fatalf("n=%d OutBitmask mismatch got=%x want=%x", n, inGot.OutBitmask, inWant.OutBitmask)
				}
				if sc.prog.Sink == SinkFilterIndices && !slices.Equal(inGot.OutIndices[:got.Count], inWant.OutIndices[:want.Count]) {
					t.Fatalf("n=%d OutIndices mismatch got=%v want=%v", n, inGot.OutIndices[:got.Count], inWant.OutIndices[:want.Count])
				}
			}
		})
	}
}

func TestAVX512SimdFastRejectsNullsAndUnsupported(t *testing.T) {
	p := &Program{NumCols: 1, Nodes: []Node{ColRef(0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumI64}
	in := EvalInput{
		RowCount: 16,
		Cols:     [MaxCols][]int64{0: make([]int64, 16)},
		ColNulls: [MaxCols][]uint64{0: {1}},
	}
	var res EvalResult
	if evalAVX512SimdFast(p, &in, &res) {
		t.Fatal("evalAVX512SimdFast must reject chunks containing NULL bits")
	}
	pMulti := &Program{
		NumCols: 1, Nodes: []Node{ColRef(0)}, FilterNode: -1, ValueNode: -1, GroupCol: -1, Sink: SinkMultiAgg,
		Aggs: []AggSpec{{Op: AggCount, ValueNode: -1}},
	}
	inNoNull := EvalInput{RowCount: 16, Cols: [MaxCols][]int64{0: make([]int64, 16)}}
	if evalAVX512SimdFast(pMulti, &inNoNull, &res) {
		t.Fatal("evalAVX512SimdFast must reject unsupported SinkMultiAgg")
	}
}
