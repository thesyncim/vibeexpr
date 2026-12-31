package exprjit

import (
	"testing"
)

// TestAMD64CodegenMetrics logs dynamic instruction counts, memory loads, and
// memory stores executed by the pure-Go AMD64 emulator across representative
// workloads so Wave 2/4/5/6 AMD64 optimizations are tracked quantitatively.
func TestAMD64CodegenMetrics(t *testing.T) {
	const rows = 256
	cols, f64, outIdx, _, outF64 := makeBenchCols(rows)

	cases := []struct {
		name  string
		prog  *Program
		emit  func(*VerifiedProgram) ([]byte, error)
		setup func(*EvalInput)
	}{
		{
			name: "nonull_scalar_sel10",
			prog: &Program{
				NumCols: 4,
				Nodes: []Node{
					ColRef(0), ConstI64(100), Binary(OpLt, 0, 1),
					ColRef(1), ColRef(2), Binary(OpMul, 3, 4),
					ColRef(3), Binary(OpAdd, 5, 6),
				},
				FilterNode: 2, ValueNode: 7, Sink: SinkSumI64,
			},
			emit: (*VerifiedProgram).EmitAMD64NoNull,
			setup: func(in *EvalInput) {
				for c := range 4 {
					in.Cols[c] = cols[c]
				}
			},
		},
		{
			name: "avx2_sel10_sum_mul_add",
			prog: &Program{
				NumCols: 4,
				Nodes: []Node{
					ColRef(0), ConstI64(100), Binary(OpLt, 0, 1),
					ColRef(1), ColRef(2), Binary(OpMul, 3, 4),
					ColRef(3), Binary(OpAdd, 5, 6),
				},
				FilterNode: 2, ValueNode: 7, Sink: SinkSumI64,
			},
			emit: (*VerifiedProgram).EmitAMD64AVX2,
			setup: func(in *EvalInput) {
				for c := range 4 {
					in.Cols[c] = cols[c]
				}
			},
		},
		{
			name: "avx2_filter_indices_sel50",
			prog: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), ConstI64(500), Binary(OpLt, 0, 1)},
				FilterNode: 2, ValueNode: -1, Sink: SinkFilterIndices,
			},
			emit: (*VerifiedProgram).EmitAMD64AVX2,
			setup: func(in *EvalInput) {
				in.Cols[0] = cols[0]
				in.OutIndices = outIdx
			},
		},
		{
			name: "avx2_minmax_mul_div_bitset",
			prog: &Program{
				NumCols: 3,
				Nodes: []Node{
					ColRef(0),
					{Op: OpInBitset64, A: 0, B: -1, C: -1, Imm: 0, Mask: (1 << 1) | (1 << 5) | (1 << 17) | (1 << 42)},
					ColRef(1), ColRef(2), Binary(OpMul, 2, 3),
					{Op: OpDivConst, A: 4, B: -1, C: -1, Imm: 7},
				},
				FilterNode: 1, ValueNode: 5, Sink: SinkMinMaxSumCount,
			},
			emit: (*VerifiedProgram).EmitAMD64AVX2,
			setup: func(in *EvalInput) {
				for c := range 3 {
					in.Cols[c] = cols[c]
				}
			},
		},
		{
			name: "avx2_f64_sum_strict",
			prog: &Program{
				NumCols: 3,
				Nodes: []Node{
					F64ColRef(0), F64ColRef(1), Binary(OpF64Mul, 0, 1),
					F64ColRef(2), Binary(OpF64Add, 2, 3),
				},
				FilterNode: -1, ValueNode: 4, Sink: SinkSumF64, FloatMode: FloatStrict,
			},
			emit: (*VerifiedProgram).EmitAMD64F64AVX2,
			setup: func(in *EvalInput) {
				for c := range 3 {
					in.F64Cols[c] = f64[c]
				}
			},
		},
		{
			name: "avx2_f64_project_fma",
			prog: &Program{
				NumCols: 3,
				Nodes: []Node{
					F64ColRef(0), F64ColRef(1), Binary(OpF64Mul, 0, 1),
					F64ColRef(2), Binary(OpF64Add, 2, 3),
				},
				FilterNode: -1, ValueNode: 4, Sink: SinkProjectF64, FloatMode: FloatFast,
			},
			emit: (*VerifiedProgram).EmitAMD64F64AVX2,
			setup: func(in *EvalInput) {
				for c := range 3 {
					in.F64Cols[c] = f64[c]
				}
				in.OutF64 = outF64
			},
		},
	}

	for _, tc := range cases {
		vp, err := VerifyIR(tc.prog)
		if err != nil {
			t.Fatalf("%s VerifyIR: %v", tc.name, err)
		}
		code, err := tc.emit(vp)
		if err != nil {
			t.Logf("%-30s SKIPPED (%v)", tc.name, err)
			continue
		}
		in := EvalInput{RowCount: rows}
		tc.setup(&in)
		var res EvalResult
		m := newEmuMem(tc.prog, &in, &res)
		var met amd64EmuMetrics
		if err := runAMD64EmuMetrics(code, m, &met); err != nil {
			t.Fatalf("%s emu: %v", tc.name, err)
		}
		m.syncResult(&res)
		var want EvalResult
		if err := EvalInterpreted(tc.prog, &in, &want); err != nil {
			t.Fatalf("%s interp: %v", tc.name, err)
		}
		if res.Count != want.Count {
			t.Fatalf("%s count mismatch: got %d want %d", tc.name, res.Count, want.Count)
		}
		t.Logf("%-30s bytes=%4d insts=%5d loads=%4d stores=%4d", tc.name, len(code), met.Insts, met.MemLoads, met.MemStore)
	}
}
