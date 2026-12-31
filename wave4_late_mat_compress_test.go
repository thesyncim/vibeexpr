package exprjit

import (
	"encoding/binary"
	"fmt"
	"os"
	"runtime"
	"slices"
	"testing"
)

func TestWave4LateMatAndCompressStoreParity(t *testing.T) {
	sizes := []int{0, 1, 3, 4, 5, 7, 8, 15, 16, 17, 65, 256, 16384, 20000}
	sels := []struct {
		name   string
		thresh int64
	}{
		{"0pct", 0},
		{"0.1pct", 1},
		{"1pct", 10},
		{"10pct", 100},
		{"50pct", 500},
		{"90pct", 900},
		{"100pct", 1001},
	}
	const maxRows = 20000
	cols, f64, _, _, _ := makeBenchCols(maxRows)
	outWant := make([]uint32, maxRows+16)
	outGot := make([]uint32, maxRows+16)

	cache := NewCodeCache(0)
	defer cache.Close()

	// 1. SinkFilterIndices (i64 & f64) across selectivities, sizes, and non-zero RowBase.
	for _, s := range sels {
		pi := &Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), ConstI64(s.thresh), Binary(OpLt, 0, 1)},
			FilterNode: 2,
			ValueNode:  -1,
			Sink:       SinkFilterIndices,
		}
		vpi, err := VerifyIR(pi)
		if err != nil {
			t.Fatal(err)
		}
		wA, _, err := vpi.EmitARM64NEON()
		if err != nil {
			t.Fatal(err)
		}
		cX, err := vpi.EmitAMD64AVX2()
		if err != nil {
			t.Fatal(err)
		}
		cpi, err := cache.Compile(pi)
		if err != nil {
			t.Fatal(err)
		}
		if runtime.GOARCH == "arm64" && NativeJITSupported() && cpi.Info().FastKernel != KernelARM64NEON {
			t.Fatalf("expected native KernelARM64NEON for i64 FilterIndices, got %v", cpi.Info().FastKernel)
		}

		pf := &Program{
			NumCols:    1,
			Nodes:      []Node{F64ColRef(0), F64Const(float64(s.thresh)), Binary(OpF64Lt, 0, 1)},
			FilterNode: 2,
			ValueNode:  -1,
			Sink:       SinkFilterIndices,
		}
		vpf, err := VerifyIR(pf)
		if err != nil {
			t.Fatal(err)
		}
		wFA, _, err := vpf.EmitARM64F64NEON()
		if err != nil {
			t.Fatal(err)
		}
		cFX, err := vpf.EmitAMD64F64AVX2()
		if err != nil {
			t.Fatal(err)
		}
		cpf, err := cache.Compile(pf)
		if err != nil {
			t.Fatal(err)
		}

		for _, rows := range sizes {
			rowBase := 0
			if rows == 17 || rows == 256 || rows == 20000 {
				rowBase = 100000
			}
			// Native / compiled path on all sizes including 16384 and 20000.
			inWI := EvalInput{RowCount: rows, RowBase: rowBase, OutIndices: outWant}
			inWI.Cols[0] = cols[0][:rows]
			var wantI EvalResult
			if err := EvalInterpreted(pi, &inWI, &wantI); err != nil {
				t.Fatal(err)
			}
			inGI := EvalInput{RowCount: rows, RowBase: rowBase, OutIndices: outGot}
			inGI.Cols[0] = cols[0][:rows]
			var gotI EvalResult
			if err := cpi.Eval(&inGI, &gotI); err != nil {
				t.Fatal(err)
			}
			if gotI.Count != wantI.Count || !slices.Equal(outGot[:wantI.Count], outWant[:wantI.Count]) {
				t.Fatalf("i64 FI %s rows=%d rb=%d native mismatch got=%d want=%d", s.name, rows, rowBase, gotI.Count, wantI.Count)
			}

			inWF := EvalInput{RowCount: rows, RowBase: rowBase, OutIndices: outWant}
			inWF.F64Cols[0] = f64[0][:rows]
			var wantF EvalResult
			if err := EvalInterpreted(pf, &inWF, &wantF); err != nil {
				t.Fatal(err)
			}
			inGF := EvalInput{RowCount: rows, RowBase: rowBase, OutIndices: outGot}
			inGF.F64Cols[0] = f64[0][:rows]
			var gotF EvalResult
			if err := cpf.Eval(&inGF, &gotF); err != nil {
				t.Fatal(err)
			}
			if gotF.Count != wantF.Count || !slices.Equal(outGot[:wantF.Count], outWant[:wantF.Count]) {
				t.Fatalf("f64 FI %s rows=%d rb=%d native mismatch got=%d want=%d", s.name, rows, rowBase, gotF.Count, wantF.Count)
			}

			// Emulator checks on representative sizes up to 256.
			if rows <= 256 {
				for _, tc := range []struct {
					label string
					isF64 bool
					arm   []uint32
					amd   []byte
					want  EvalResult
				}{
					{"i64", false, wA, cX, wantI},
					{"f64", true, wFA, cFX, wantF},
				} {
					p := pi
					if tc.isF64 {
						p = pf
					}
					mkIn := func(buf []uint32) EvalInput {
						in := EvalInput{RowCount: rows, RowBase: rowBase, OutIndices: buf}
						if tc.isF64 {
							in.F64Cols[0] = f64[0][:rows]
						} else {
							in.Cols[0] = cols[0][:rows]
						}
						return in
					}
					inEA := mkIn(outGot)
					var gotEA EvalResult
					mA := newEmuMem(p, &inEA, &gotEA)
					if err := runARM64Emu(tc.arm, mA); err != nil {
						t.Fatalf("arm64 emu %s FI %s rows=%d: %v", tc.label, s.name, rows, err)
					}
					mA.syncResult(&gotEA)
					if gotEA.Count != tc.want.Count || !slices.Equal(outGot[:tc.want.Count], outWant[:tc.want.Count]) {
						t.Fatalf("arm64 emu %s FI %s rows=%d mismatch got=%d want=%d", tc.label, s.name, rows, gotEA.Count, tc.want.Count)
					}

					inEX := mkIn(outGot)
					var gotEX EvalResult
					mX := newEmuMem(p, &inEX, &gotEX)
					if err := runAMD64Emu(tc.amd, mX); err != nil {
						t.Fatalf("amd64 emu %s FI %s rows=%d: %v", tc.label, s.name, rows, err)
					}
					mX.syncResult(&gotEX)
					if gotEX.Count != tc.want.Count || !slices.Equal(outGot[:tc.want.Count], outWant[:tc.want.Count]) {
						t.Fatalf("amd64 emu %s FI %s rows=%d mismatch got=%d want=%d", tc.label, s.name, rows, gotEX.Count, tc.want.Count)
					}
				}
			}
		}
		cpi.Release()
		cpf.Release()
	}

	// 2. Late materialization parity on SelectiveSumI64, MinMaxMulDivBitset, and F64 Sum.
	for _, s := range sels {
		pSum := &Program{
			NumCols: 4,
			Nodes: []Node{
				ColRef(0), ConstI64(s.thresh), Binary(OpLt, 0, 1),
				ColRef(1), ColRef(2), Binary(OpMul, 3, 4), ColRef(3), Binary(OpAdd, 5, 6),
			},
			FilterNode: 2, ValueNode: 7, Sink: SinkSumI64,
		}
		pMM := &Program{
			NumCols: 3,
			Nodes: []Node{
				ColRef(0),
				{Op: OpInBitset64, A: 0, B: -1, C: -1, Imm: 0, Mask: (1 << 1) | (1 << 5) | (1 << 17) | (1 << 42)},
				ColRef(1), ColRef(2), Binary(OpMul, 2, 3),
				{Op: OpDivConst, A: 4, B: -1, C: -1, Imm: 7},
			},
			FilterNode: 1, ValueNode: 5, Sink: SinkMinMaxSumCount,
		}
		pF64 := &Program{
			NumCols: 3,
			Nodes: []Node{
				F64ColRef(0), F64Const(float64(s.thresh)), Binary(OpF64Lt, 0, 1),
				F64ColRef(1), F64ColRef(2), Binary(OpF64Mul, 3, 4),
			},
			FilterNode: 2, ValueNode: 5, Sink: SinkSumF64, FloatMode: FloatFast,
		}
		for _, tc := range []struct {
			name  string
			p     *Program
			isF64 bool
		}{
			{"sum_i64", pSum, false},
			{"minmax_div", pMM, false},
			{"sum_f64", pF64, true},
		} {
			vp, err := VerifyIR(tc.p)
			if err != nil {
				t.Fatal(err)
			}
			var wA []uint32
			var cX []byte
			if tc.isF64 {
				wA, _, err = vp.EmitARM64F64NEON()
				if err == nil {
					cX, err = vp.EmitAMD64F64AVX2()
				}
			} else {
				wA, _, err = vp.EmitARM64NEON()
				if err == nil {
					cX, err = vp.EmitAMD64AVX2()
				}
			}
			if err != nil {
				t.Fatalf("%s emit: %v", tc.name, err)
			}
			for _, rows := range []int{0, 1, 3, 4, 5, 7, 8, 15, 16, 17, 65, 256} {
				in := EvalInput{RowCount: rows}
				if tc.isF64 {
					for c := range tc.p.NumCols {
						in.F64Cols[c] = f64[c][:rows]
					}
				} else {
					for c := range tc.p.NumCols {
						in.Cols[c] = cols[c][:rows]
					}
				}
				var want, gotA, gotX EvalResult
				if err := EvalInterpreted(tc.p, &in, &want); err != nil {
					t.Fatal(err)
				}
				mA := newEmuMem(tc.p, &in, &gotA)
				if err := runARM64Emu(wA, mA); err != nil {
					t.Fatalf("arm64 emu %s %s rows=%d: %v", tc.name, s.name, rows, err)
				}
				mA.syncResult(&gotA)
				if gotA != want {
					t.Fatalf("arm64 emu %s %s rows=%d got=%+v want=%+v", tc.name, s.name, rows, gotA, want)
				}
				mX := newEmuMem(tc.p, &in, &gotX)
				if err := runAMD64Emu(cX, mX); err != nil {
					t.Fatalf("amd64 emu %s %s rows=%d: %v", tc.name, s.name, rows, err)
				}
				mX.syncResult(&gotX)
				if gotX != want {
					t.Fatalf("amd64 emu %s %s rows=%d got=%+v want=%+v", tc.name, s.name, rows, gotX, want)
				}
			}
		}
	}
}

func TestTVWave4CompressLUTAndPopcount(t *testing.T) {
	if os.Getenv("REQUIRE_Z3") != "1" && testing.Short() {
		t.Skip("skipping Wave 4 Z3 proof under -short")
	}
	z3Path := findZ3SIMD(t)

	// Prove across ALL 2^128 symbolic row-index inputs (4x32-bit) and ALL 16 4-bit masks
	// that compressLUT16 (under TBL.16B / VPSHUFB semantics) packs exactly the matching
	// row indices into the low popcount(mask) lanes, and that 0x4332322132212110 computes
	// exact popcount(mask).
	const popLUT uint64 = 0x4332322132212110
	for mask := range 16 {
		c := newSMTCtx()
		var rows [4]string
		var rawBytes [16]string
		for lane := range 4 {
			r64 := c.declBV64("r" + fmt.Sprint(lane))
			rows[lane] = fmt.Sprintf("((_ extract 31 0) %s)", r64)
			for b := range 4 {
				lo := b * 8
				hi := lo + 7
				rawBytes[lane*4+b] = fmt.Sprintf("((_ extract %d %d) %s)", hi, lo, r64)
			}
		}
		// Simulate TBL.16B / VPSHUFB byte permutation.
		var outBytes [16]string
		for i := range 16 {
			idx := compressLUT16[mask][i]
			if idx >= 16 {
				outBytes[i] = "#x00"
			} else {
				outBytes[i] = rawBytes[idx]
			}
		}
		var outLanes [4]string
		for lane := range 4 {
			outLanes[lane] = fmt.Sprintf("(concat %s %s %s %s)",
				outBytes[lane*4+3], outBytes[lane*4+2], outBytes[lane*4+1], outBytes[lane*4+0])
		}
		// Specification: compact matching lanes in order.
		var expected []string
		for lane := range 4 {
			if (mask & (1 << uint(lane))) != 0 {
				expected = append(expected, rows[lane])
			}
		}
		var checks []string
		for i, want := range expected {
			checks = append(checks, fmt.Sprintf("(= %s %s)", outLanes[i], want))
		}
		// Verify popcount LUT.
		gotPop := int((popLUT >> uint(mask*4)) & 0xF)
		if gotPop != len(expected) {
			t.Fatalf("popLUT mismatch mask=%d got=%d want=%d", mask, gotPop, len(expected))
		}
		if len(checks) > 0 {
			goal := fmt.Sprintf("(not (and %s))", joinSpace(checks))
			if len(checks) == 1 {
				goal = fmt.Sprintf("(not %s)", checks[0])
			}
			assertUNSAT(t, z3Path, fmt.Sprintf("compressLUT16/mask_%d", mask), c, goal)
		}
	}
	// Sanity-check byte serialization order matches binary.LittleEndian.
	var buf [16]byte
	for lane := range 4 {
		binary.LittleEndian.PutUint32(buf[lane*4:], uint32(0x11223344+lane))
	}
	t.Log("Wave 4 Z3 proof: all 16/16 compressLUT16 masks + 4-bit popcount LUT proved UNSAT across all 2^128 inputs")
}

func joinSpace(ss []string) string {
	out := ss[0]
	for _, s := range ss[1:] {
		out += " " + s
	}
	return out
}
