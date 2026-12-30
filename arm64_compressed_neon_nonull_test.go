//go:build arm64 && unix && !nojit

package exprjit

import (
	"encoding/binary"
	"testing"
)

func packTestFOR(vals []int64, bw int) []byte {
	n := len(vals)
	out := make([]byte, (n*bw+7)/8+8)
	bit := 0
	for _, v := range vals {
		u := uint64(v) & ((uint64(1) << bw) - 1)
		byteIdx := bit >> 3
		shift := uint(bit & 7)
		cur := binary.LittleEndian.Uint64(out[byteIdx : byteIdx+8])
		cur |= u << shift
		binary.LittleEndian.PutUint64(out[byteIdx:byteIdx+8], cur)
		bit += bw
	}
	return out[:(n*bw+7)/8]
}

func TestARM64CompressedNEONNoNullParityAndPinWidths(t *testing.T) {
	if !hostHasASIMD() {
		t.Skip("ASIMD unavailable")
	}
	const rows = 1027
	k2 := make([]int64, rows)
	k8 := make([]int64, rows)
	v16 := make([]int64, rows)
	c4 := make([]int64, rows)
	for i := range rows {
		h := uint64(i)*6364136223846793005 + 1442695040888963407
		k2[i] = int64((h >> 60) & 3)
		k8[i] = int64((h >> 52) & 0xFF)
		v16[i] = int64((h >> 40) & 0xFFFF)
		c4[i] = int64((h >> 32) & 0xF)
	}
	pk2 := packTestFOR(k2, 2)
	pk8 := packTestFOR(k8, 8)
	pv16 := packTestFOR(v16, 16)
	pc4 := packTestFOR(c4, 4)

	// Confirm 3-col FOR query keeps pinned width constants under no-null planner.
	threeCol := &Program{
		NumCols:    3,
		FilterNode: 7,
		ValueNode:  2,
		Sink:       SinkMinMaxSumCount,
		Nodes: []Node{
			ColRefFOR(0, 2, 0),
			ColRefFOR(1, 8, 0),
			ColRefFOR(2, 16, 0),
			ConstI64(2),
			Binary(OpEq, 0, 3),
			ConstI64(100),
			Binary(OpGe, 1, 5),
			Binary(OpAnd, 4, 6),
		},
	}
	pl, err := tryPlanARM64CompressedNEON(threeCol, true, true)
	if err != nil {
		t.Fatalf("expected 3-col no-null compressed NEON to keep pinWidths=true, got: %v", err)
	}
	if !pl.pinWidths || pl.vLaneMask >= 0 {
		t.Fatalf("unexpected plan: pinWidths=%v vLaneMask=%d", pl.pinWidths, pl.vLaneMask)
	}

	cc := NewCodeCache(0)
	defer cc.Close()

	makeBaseInput := func() *EvalInput {
		in := &EvalInput{
			RowCount:   rows,
			OutIndices: make([]uint32, rows),
			OutBitmask: make([]uint64, (rows+63)>>6),
		}
		in.CompressedCols[0] = pk2
		in.CompressedCols[1] = pk8
		in.CompressedCols[2] = pv16
		in.CompressedCols[3] = pc4
		return in
	}

	cases := []struct {
		name string
		prog *Program
	}{
		{"ThreeCol_Count", &Program{NumCols: 3, FilterNode: 7, ValueNode: -1, Sink: SinkCount, Nodes: threeCol.Nodes}},
		{"ThreeCol_SumI64", &Program{NumCols: 3, FilterNode: 7, ValueNode: 2, Sink: SinkSumI64, Nodes: threeCol.Nodes}},
		{"ThreeCol_MinMaxSumCount", threeCol},
		{"ThreeCol_FilterBitmask", &Program{NumCols: 3, FilterNode: 7, ValueNode: -1, Sink: SinkFilterBitmask, Nodes: threeCol.Nodes}},
		{"ThreeCol_FilterIndices", &Program{NumCols: 3, FilterNode: 7, ValueNode: -1, Sink: SinkFilterIndices, Nodes: threeCol.Nodes}},
		{"FourCol_Or_Between", &Program{
			NumCols: 4, FilterNode: 8, ValueNode: 2, Sink: SinkMinMaxSumCount,
			Nodes: []Node{
				ColRefFOR(0, 2, 0),
				ColRefFOR(1, 8, 0),
				ColRefFOR(2, 16, 0),
				ColRefFOR(3, 4, 0),
				ConstI64(50),
				ConstI64(180),
				Ternary(OpBetween, 1, 4, 5),
				Binary(OpEq, 0, 3),
				Binary(OpOr, 6, 7),
			},
		}},
		{"Select_Coalesce_Distinct_NullIf", &Program{
			NumCols: 3, FilterNode: 8, ValueNode: 5, Sink: SinkMinMaxSumCount,
			Nodes: []Node{
				ColRefFOR(0, 2, 0),
				ColRefFOR(1, 8, 0),
				ColRefFOR(2, 16, 0),
				ConstI64(1),
				Binary(OpEq, 0, 3),
				Ternary(OpSelect, 4, 2, 1),
				Binary(OpCoalesce, 5, 2),
				Binary(OpNullIf, 0, 3),
				Binary(OpIsDistinctFrom, 7, 3),
			},
		}},
		{"IsNull_IsNotNull", &Program{
			NumCols: 2, FilterNode: 4, ValueNode: 1, Sink: SinkSumI64,
			Nodes: []Node{
				ColRefFOR(0, 2, 0),
				ColRefFOR(1, 8, 0),
				Unary(OpIsNull, 0),
				Unary(OpIsNotNull, 1),
				Binary(OpOr, 2, 3),
			},
		}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(tc.prog)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			if _, _, err := vp.EmitARM64CompressedNEONNoNull(); err != nil {
				t.Fatalf("EmitARM64CompressedNEONNoNull: %v", err)
			}
			cp, err := cc.Compile(tc.prog)
			if err != nil {
				t.Fatalf("Compile: %v", err)
			}
			inGot := makeBaseInput()
			inWant := makeBaseInput()
			var got, want EvalResult
			if err := cp.Eval(inGot, &got); err != nil {
				t.Fatalf("cp.Eval (no-null): %v", err)
			}
			if err := EvalInterpreted(tc.prog, inWant, &want); err != nil {
				t.Fatalf("EvalInterpreted (no-null): %v", err)
			}
			if got != want {
				t.Fatalf("no-null mismatch: got=%+v want=%+v", got, want)
			}
			// Now test with sparse NULLs to verify nullable dispatch remains exact.
			nw := make([]uint64, (rows+63)>>6)
			for i := 0; i < rows; i += 17 {
				nw[i>>6] |= 1 << uint(i&63)
			}
			inNullGot := makeBaseInput()
			inNullWant := makeBaseInput()
			inNullGot.ColNulls[0] = nw
			inNullWant.ColNulls[0] = nw
			var nGot, nWant EvalResult
			if err := cp.Eval(inNullGot, &nGot); err != nil {
				t.Fatalf("cp.Eval (nullable): %v", err)
			}
			if err := EvalInterpreted(tc.prog, inNullWant, &nWant); err != nil {
				t.Fatalf("EvalInterpreted (nullable): %v", err)
			}
			if nGot != nWant {
				t.Fatalf("nullable mismatch: got=%+v want=%+v", nGot, nWant)
			}
		})
	}
}

func BenchmarkARM64CompressedNEON3ColFOR65k(b *testing.B) {
	if !hostHasASIMD() {
		b.Skip("ASIMD unavailable")
	}
	const rows = 65_536
	k2 := make([]int64, rows)
	k8 := make([]int64, rows)
	v16 := make([]int64, rows)
	for i := range rows {
		h := uint64(i)*6364136223846793005 + 1442695040888963407
		k2[i] = int64((h >> 60) & 3)
		k8[i] = int64((h >> 52) & 0xFF)
		v16[i] = int64((h >> 40) & 0xFFFF)
	}
	prog := &Program{
		NumCols:    3,
		FilterNode: 7,
		ValueNode:  2,
		Sink:       SinkMinMaxSumCount,
		Nodes: []Node{
			ColRefFOR(0, 2, 0),
			ColRefFOR(1, 8, 0),
			ColRefFOR(2, 16, 0),
			ConstI64(2),
			Binary(OpEq, 0, 3),
			ConstI64(100),
			Binary(OpGe, 1, 5),
			Binary(OpAnd, 4, 6),
		},
	}
	cc := NewCodeCache(0)
	defer cc.Close()
	cp, err := cc.Compile(prog)
	if err != nil {
		b.Fatal(err)
	}
	inNoNull := &EvalInput{RowCount: rows}
	inNoNull.CompressedCols[0] = packTestFOR(k2, 2)
	inNoNull.CompressedCols[1] = packTestFOR(k8, 8)
	inNoNull.CompressedCols[2] = packTestFOR(v16, 16)
	b.Run("NoNull", func(b *testing.B) {
		b.ReportAllocs()
		var res EvalResult
		for range b.N {
			res = EvalResult{}
			if err := cp.Eval(inNoNull, &res); err != nil {
				b.Fatal(err)
			}
		}
	})
	nw := make([]uint64, (rows+63)>>6)
	nw[0] = 1
	inNull := *inNoNull
	inNull.ColNulls[0] = nw
	b.Run("Nullable", func(b *testing.B) {
		b.ReportAllocs()
		var res EvalResult
		for range b.N {
			res = EvalResult{}
			if err := cp.Eval(&inNull, &res); err != nil {
				b.Fatal(err)
			}
		}
	})
}
