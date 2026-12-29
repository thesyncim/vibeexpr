package exprjit

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func packUintTestSlice(vals []uint64, width uint) []byte {
	n := len(vals)
	out := make([]byte, (n*int(width)+7)>>3)
	for r, v := range vals {
		switch width {
		case 2:
			out[r>>2] |= byte((v & 0x3) << (uint(r&3) * 2))
		case 4:
			out[r>>1] |= byte((v & 0xF) << (uint(r&1) * 4))
		case 8:
			out[r] = byte(v)
		case 16:
			off := r << 1
			out[off] = byte(v)
			out[off+1] = byte(v >> 8)
		case 32:
			off := r << 2
			out[off] = byte(v)
			out[off+1] = byte(v >> 8)
			out[off+2] = byte(v >> 16)
			out[off+3] = byte(v >> 24)
		}
	}
	return out
}

func zigzagEncodeTest(v int64) uint64 {
	return uint64((v << 1) ^ (v >> 63))
}

func widthEdgeValues(width uint) []uint64 {
	maxU := (uint64(1) << width) - 1
	vals := []uint64{0, 1, 2, 3, maxU, maxU - 1, maxU >> 1, (maxU >> 1) + 1}
	for i := range vals {
		vals[i] &= maxU
	}
	return vals
}

func makePackedColData(rng *rand.Rand, rows int, width uint, kind Op, forBase int64) []byte {
	raw := make([]uint64, rows)
	edges := widthEdgeValues(width)
	maxU := (uint64(1) << width) - 1
	for r := range rows {
		var u uint64
		if r < len(edges) {
			u = edges[r]
		} else {
			u = rng.Uint64() & maxU
		}
		if kind == OpColRefZigZagW && width == 32 && r == len(edges) {
			// Exercise exact int32 min/max zigzag encodings.
			u = zigzagEncodeTest(math.MinInt32) & maxU
		} else if kind == OpColRefZigZagW && width == 32 && r == len(edges)+1 {
			u = zigzagEncodeTest(math.MaxInt32) & maxU
		}
		raw[r] = u
	}
	_ = forBase
	return packUintTestSlice(raw, width)
}

func makeCompressedNullBitmap(rng *rand.Rand, rows int, density int) []uint64 {
	if rows == 0 {
		return nil
	}
	words := make([]uint64, (rows+63)>>6)
	for r := range rows {
		if rng.IntN(100) < density {
			words[r>>6] |= uint64(1) << (uint(r) & 63)
		}
	}
	return words
}

func cloneCompressedEvalInput(in *EvalInput, sink SinkKind) EvalInput {
	cp := *in
	if sink == SinkFilterIndices && len(in.OutIndices) > 0 {
		cp.OutIndices = make([]uint32, len(in.OutIndices))
	}
	if sink == SinkFilterBitmask && len(in.OutBitmask) > 0 {
		cp.OutBitmask = make([]uint64, len(in.OutBitmask))
	}
	return cp
}

func assertParityAMD64(t *testing.T, label string, vp *VerifiedProgram, code []byte, in *EvalInput) {
	t.Helper()
	if err := VerifyAMD64Code(code); err != nil {
		t.Fatalf("%s: VerifyAMD64Code failed: %v", label, err)
	}
	inRef := cloneCompressedEvalInput(in, vp.Program.Sink)
	inEmu := cloneCompressedEvalInput(in, vp.Program.Sink)
	var resRef, resEmu EvalResult
	if err := EvalInterpreted(&vp.Program, &inRef, &resRef); err != nil {
		t.Fatalf("%s: EvalInterpreted failed: %v", label, err)
	}
	if inEmu.RowCount > 0 {
		m := newEmuMem(&vp.Program, &inEmu, &resEmu)
		if err := runAMD64Emu(code, m); err != nil {
			t.Fatalf("%s: runAMD64Emu failed: %v", label, err)
		}
		m.syncResult(&resEmu)
	}
	if resEmu.Count != resRef.Count {
		t.Fatalf("%s: Count mismatch got=%d want=%d", label, resEmu.Count, resRef.Count)
	}
	if vp.Program.Sink == SinkSumI64 || vp.Program.Sink == SinkMinMaxSumCount {
		if resEmu.Sum != resRef.Sum {
			t.Fatalf("%s: Sum mismatch got=%d want=%d", label, resEmu.Sum, resRef.Sum)
		}
	}
	if vp.Program.Sink == SinkMinMaxSumCount {
		if resEmu.HasMin != resRef.HasMin || resEmu.Min != resRef.Min || resEmu.Max != resRef.Max {
			t.Fatalf("%s: MinMax mismatch got=(has=%v,min=%d,max=%d) want=(has=%v,min=%d,max=%d)",
				label, resEmu.HasMin, resEmu.Min, resEmu.Max, resRef.HasMin, resRef.Min, resRef.Max)
		}
	}
	if vp.Program.Sink == SinkFilterIndices {
		n := int(resRef.Count)
		if !slices.Equal(inEmu.OutIndices[:n], inRef.OutIndices[:n]) {
			t.Fatalf("%s: OutIndices mismatch got=%v want=%v", label, inEmu.OutIndices[:n], inRef.OutIndices[:n])
		}
	}
	if vp.Program.Sink == SinkFilterBitmask {
		nw := (in.RowCount + 63) >> 6
		if !slices.Equal(inEmu.OutBitmask[:nw], inRef.OutBitmask[:nw]) {
			t.Fatalf("%s: OutBitmask mismatch got=%#x want=%#x", label, inEmu.OutBitmask[:nw], inRef.OutBitmask[:nw])
		}
	}
}

func TestAMD64CompressedAllOpcodesAndWidths(t *testing.T) {
	rng := rand.New(rand.NewPCG(0xC0FFEE42, 0x12345678))
	widths := []uint{2, 4, 8, 16, 32}
	rowCounts := []int{0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 63, 64, 65, 127, 128, 129, 1024, 1037}
	kinds := []Op{OpColRefBitPacked, OpColRefZigZagW, OpColRefFOR}

	for _, kind := range kinds {
		for _, w := range widths {
			var node Node
			var forBase int64
			switch kind {
			case OpColRefBitPacked:
				node = ColRefBitPacked(0, uint64(w))
			case OpColRefZigZagW:
				node = ColRefZigZagW(0, uint64(w))
			case OpColRefFOR:
				forBase = -1000
				if w == 2 {
					forBase = 1_000_000_000
				} else if w == 32 {
					forBase = -(1 << 31)
				}
				node = ColRefFOR(0, uint64(w), forBase)
			}

			for _, sink := range []SinkKind{SinkMinMaxSumCount, SinkSumI64, SinkCount} {
				valNode := 0
				if sink == SinkCount {
					valNode = -1
				}
				p := &Program{
					NumCols:    1,
					Nodes:      []Node{node},
					FilterNode: -1,
					ValueNode:  valNode,
					Sink:       sink,
				}
				vp, err := VerifyIR(p)
				if err != nil {
					t.Fatalf("VerifyIR failed kind=%d w=%d sink=%d: %v", kind, w, sink, err)
				}
				scalarCode, err := vp.EmitAMD64()
				if err != nil {
					t.Fatalf("EmitAMD64 failed kind=%d w=%d sink=%d: %v", kind, w, sink, err)
				}
				avx2Code, err := vp.EmitAMD64CompressedAVX2()
				if err != nil {
					t.Fatalf("EmitAMD64CompressedAVX2 failed kind=%d w=%d sink=%d: %v", kind, w, sink, err)
				}
				for _, rows := range rowCounts {
					data := makePackedColData(rng, rows, w, kind, forBase)
					for _, nullDensity := range []int{0, 25, 100} {
						var nulls []uint64
						if nullDensity > 0 && rows > 0 {
							nulls = makeCompressedNullBitmap(rng, rows, nullDensity)
							if rows > 64 {
								// Explicitly straddle the 64-bit word boundary.
								nulls[0] |= 1 << 63
								nulls[1] |= 1
							}
						}
						in := &EvalInput{
							RowCount:       rows,
							CompressedCols: [MaxCols][]byte{0: data},
							ColNulls:       [MaxCols][]uint64{0: nulls},
						}
						assertParityAMD64(t, "scalar", vp, scalarCode, in)
						assertParityAMD64(t, "avx2", vp, avx2Code, in)
					}
				}
			}
		}
	}
}

func TestAMD64CompressedAllSinksAndExpressions(t *testing.T) {
	rng := rand.New(rand.NewPCG(0xBEEFCAFE, 0x99887766))
	const rows = 137

	col0 := makePackedColData(rng, rows, 4, OpColRefBitPacked, 0)
	col1 := makePackedColData(rng, rows, 16, OpColRefZigZagW, 0)
	col2 := makePackedColData(rng, rows, 32, OpColRefFOR, 100)
	col3 := makePackedColData(rng, rows, 8, OpColRefBitPacked, 0)
	col4 := makePackedColData(rng, rows, 2, OpColRefFOR, -2)

	null0 := makeCompressedNullBitmap(rng, rows, 15)
	null1 := makeCompressedNullBitmap(rng, rows, 20)
	null2 := makeCompressedNullBitmap(rng, rows, 10)
	null0[0] |= 1 << 63
	null1[1] |= 1

	baseInput := func(sink SinkKind) *EvalInput {
		// Provide dummy []int64 backing for unused columns because EvalInterpreted
		// calls Program.CheckBounds across 0..NumCols-1.
		dummy := make([]int64, rows)
		in := &EvalInput{
			RowCount:       rows,
			RowBase:        500,
			Cols:           [MaxCols][]int64{0: dummy, 1: dummy, 2: dummy, 3: dummy, 4: dummy},
			CompressedCols: [MaxCols][]byte{0: col0, 1: col1, 2: col2, 3: col3, 4: col4},
			ColNulls:       [MaxCols][]uint64{0: null0, 1: null1, 2: null2},
			ParamsI64:      [MaxParams]int64{0: 7, 1: -13},
			Bitset:         []uint64{0x55AA55AA55AA55AA, 0x0F0F0F0F0F0F0F0F},
			BitsetBits:     128,
		}
		if sink == SinkFilterIndices {
			in.OutIndices = make([]uint32, rows)
		}
		if sink == SinkFilterBitmask {
			in.OutBitmask = make([]uint64, (rows+63)>>6)
		}
		return in
	}

	cases := []struct {
		name string
		p    *Program
	}{
		{
			name: "filter_indices_3vl_between_and_or",
			p: &Program{
				NumCols: 5,
				Nodes: []Node{
					ColRefBitPacked(0, 4),             // 0
					ColRefZigZagW(1, 16),              // 1
					ColRefFOR(2, 32, 100),             // 2
					ConstI64(3),                       // 3
					ConstI64(12),                      // 4
					{Op: OpBetween, A: 0, B: 3, C: 4}, // 5
					ConstI64(0),                       // 6
					{Op: OpGt, A: 1, B: 6},            // 7
					{Op: OpIsNull, A: 2},              // 8
					{Op: OpOr, A: 7, B: 8},            // 9
					{Op: OpAnd, A: 5, B: 9},           // 10
				},
				FilterNode: 10,
				ValueNode:  -1,
				Sink:       SinkFilterIndices,
			},
		},
		{
			name: "filter_bitmask_arithmetic_cmp_inbitset",
			p: &Program{
				NumCols: 5,
				Nodes: []Node{
					ColRefBitPacked(0, 4),                              // 0
					ColRefBitPacked(3, 8),                              // 1
					ColRefFOR(4, 2, -2),                                // 2
					ParamI64(0),                                        // 3 = 7
					{Op: OpAdd, A: 0, B: 3},                            // 4
					{Op: OpMul, A: 4, B: 2},                            // 5
					{Op: OpAbs, A: 5},                                  // 6
					{Op: OpNeg, A: 2},                                  // 7
					{Op: OpSub, A: 6, B: 7},                            // 8
					{Op: OpDivConst, A: 8, Imm: 3},                     // 9
					{Op: OpModConst, A: 1, Imm: 7},                     // 10
					{Op: OpInBitset64, A: 10, Imm: 0, Mask: 0b0101011}, // 11
					{Op: OpLt, A: 9, B: 1},                             // 12
					{Op: OpNot, A: 12},                                 // 13
					{Op: OpAnd, A: 11, B: 13},                          // 14
				},
				FilterNode: 14,
				ValueNode:  -1,
				Sink:       SinkFilterBitmask,
			},
		},
		{
			name: "minmaxsumcount_select_coalesce_minmax_shifts_bitwise",
			p: &Program{
				NumCols: 5,
				Nodes: []Node{
					ColRefBitPacked(0, 4),              // 0
					ColRefZigZagW(1, 16),               // 1
					ColRefFOR(2, 32, 100),              // 2
					ConstI64(2),                        // 3
					{Op: OpShl, A: 0, B: 3},            // 4
					{Op: OpShr, A: 1, B: 3},            // 5
					{Op: OpBitAnd, A: 4, B: 5},         // 6
					{Op: OpBitOr, A: 6, B: 0},          // 7
					{Op: OpBitXor, A: 7, B: 2},         // 8
					{Op: OpMin2, A: 8, B: 1},           // 9
					{Op: OpMax2, A: 9, B: 4},           // 10
					{Op: OpIsNotNull, A: 0},            // 11
					{Op: OpSelect, A: 11, B: 10, C: 2}, // 12
					{Op: OpCoalesce, A: 12, B: 3},      // 13
					ConstI64(10),                       // 14
					{Op: OpLe, A: 0, B: 14},            // 15
				},
				FilterNode: 15,
				ValueNode:  13,
				Sink:       SinkMinMaxSumCount,
			},
		},
		{
			name: "sum_i64_all_comp_ops_eq_ne_ge",
			p: &Program{
				NumCols: 5,
				Nodes: []Node{
					ColRefBitPacked(3, 8),   // 0
					ColRefFOR(4, 2, -2),     // 1
					ParamI64(1),             // 2 = -13
					{Op: OpEq, A: 1, B: 1},  // 3
					{Op: OpNe, A: 0, B: 2},  // 4
					{Op: OpGe, A: 0, B: 1},  // 5
					{Op: OpAnd, A: 3, B: 4}, // 6
					{Op: OpAnd, A: 6, B: 5}, // 7
					{Op: OpAdd, A: 0, B: 1}, // 8
				},
				FilterNode: 7,
				ValueNode:  8,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "scalar_prefetch_fallback_bitset_distinct_nullif_varshift",
			p: &Program{
				NumCols: 5,
				Nodes: []Node{
					ColRefBitPacked(3, 8),              // 0
					ColRefBitPacked(0, 4),              // 1
					{Op: OpBitsetLookup, A: 0},         // 2
					{Op: OpNullIf, A: 0, B: 1},         // 3
					{Op: OpIsDistinctFrom, A: 0, B: 1}, // 4
					{Op: OpShl, A: 0, B: 1},            // 5 (variable shift)
					{Op: OpHashMix64, A: 5},            // 6
					{Op: OpAnd, A: 2, B: 4},            // 7
					{Op: OpCoalesce, A: 3, B: 6},       // 8
				},
				FilterNode: 7,
				ValueNode:  8,
				Sink:       SinkSumI64,
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(tc.p)
			if err != nil {
				t.Fatalf("VerifyIR failed: %v", err)
			}
			scalarCode, err := vp.EmitAMD64()
			if err != nil {
				t.Fatalf("EmitAMD64 failed: %v", err)
			}
			avx2Code, err := vp.EmitAMD64CompressedAVX2()
			if err != nil {
				t.Fatalf("EmitAMD64CompressedAVX2 failed: %v", err)
			}
			in := baseInput(tc.p.Sink)
			assertParityAMD64(t, tc.name+"/scalar", vp, scalarCode, in)
			assertParityAMD64(t, tc.name+"/avx2", vp, avx2Code, in)

			// Also verify with all NULL bitmaps cleared (dense non-null path).
			inNoNull := baseInput(tc.p.Sink)
			inNoNull.ColNulls = [MaxCols][]uint64{}
			assertParityAMD64(t, tc.name+"/scalar_nonull", vp, scalarCode, inNoNull)
			assertParityAMD64(t, tc.name+"/avx2_nonull", vp, avx2Code, inNoNull)
		})
	}
}

func TestAMD64CompressedAVX2Rejections(t *testing.T) {
	// Uncompressed column only -> ErrUnsupported.
	vpUncomp, err := VerifyIR(&Program{
		NumCols: 1, Nodes: []Node{ColRef(0)}, FilterNode: -1, ValueNode: 0, Sink: SinkSumI64,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := vpUncomp.EmitAMD64CompressedAVX2(); err == nil {
		t.Fatalf("expected ErrUnsupported for uncompressed program")
	}

	// Mixed compressed + uncompressed -> ErrUnsupported.
	vpMixed, err := VerifyIR(&Program{
		NumCols:    2,
		Nodes:      []Node{ColRefBitPacked(0, 8), ColRef(1), {Op: OpAdd, A: 0, B: 1}},
		FilterNode: -1,
		ValueNode:  2,
		Sink:       SinkSumI64,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := vpMixed.EmitAMD64CompressedAVX2(); err == nil {
		t.Fatalf("expected ErrUnsupported for mixed compressed/uncompressed program")
	}

	// Unsupported sink (SinkProjectI64) -> ErrUnsupported.
	vpProj, err := VerifyIR(&Program{
		NumCols: 1, Nodes: []Node{ColRefBitPacked(0, 8)}, FilterNode: -1, ValueNode: 0, Sink: SinkProjectI64,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := vpProj.EmitAMD64CompressedAVX2(); err == nil {
		t.Fatalf("expected ErrUnsupported for SinkProjectI64")
	}
}

func TestAMD64CompressedOver32NodesFallback(t *testing.T) {
	rng := rand.New(rand.NewPCG(0x1337, 0x7331))
	nodes := make([]Node, 0, 36)
	nodes = append(nodes, ColRefBitPacked(0, 8))
	for i := range 34 {
		nodes = append(nodes, Node{Op: OpAdd, A: int32(i), B: 0})
	}
	p := &Program{
		NumCols:    1,
		Nodes:      nodes,
		FilterNode: -1,
		ValueNode:  int(len(nodes) - 1),
		Sink:       SinkSumI64,
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatal(err)
	}
	code, err := vp.EmitAMD64CompressedAVX2()
	if err != nil {
		t.Fatalf("EmitAMD64CompressedAVX2(>32 nodes) failed: %v", err)
	}
	in := &EvalInput{
		RowCount:       67,
		CompressedCols: [MaxCols][]byte{0: makePackedColData(rng, 67, 8, OpColRefBitPacked, 0)},
		ColNulls:       [MaxCols][]uint64{0: makeCompressedNullBitmap(rng, 67, 10)},
	}
	assertParityAMD64(t, "over32", vp, code, in)
}

func TestAMD64CompressedRandomizedFuzz(t *testing.T) {
	rng := rand.New(rand.NewPCG(0xA11CE, 0xB0B5))
	widths := []uint{2, 4, 8, 16, 32}
	kinds := []Op{OpColRefBitPacked, OpColRefZigZagW, OpColRefFOR}
	sinks := []SinkKind{SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterBitmask, SinkFilterIndices}

	for iter := range 30 {
		w0 := widths[rng.IntN(len(widths))]
		w1 := widths[rng.IntN(len(widths))]
		k0 := kinds[rng.IntN(len(kinds))]
		k1 := kinds[rng.IntN(len(kinds))]
		sink := sinks[rng.IntN(len(sinks))]
		rows := rng.IntN(140)
		base0 := int64(rng.IntN(200) - 100)
		base1 := int64(rng.IntN(200) - 100)

		n0 := Node{Op: k0, Col: 0, Mask: uint64(w0), Imm: base0, A: -1, B: -1, C: -1}
		n1 := Node{Op: k1, Col: 1, Mask: uint64(w1), Imm: base1, A: -1, B: -1, C: -1}
		p := &Program{
			NumCols: 2,
			Nodes: []Node{
				n0,
				n1,
				{Op: OpAdd, A: 0, B: 1},
				{Op: OpGt, A: 0, B: 1},
				{Op: OpMin2, A: 0, B: 1},
				{Op: OpMax2, A: 0, B: 1},
				{Op: OpSub, A: 5, B: 4},
			},
			FilterNode: 3,
			ValueNode:  6,
			Sink:       sink,
		}
		if sink == SinkCount || sink == SinkFilterBitmask || sink == SinkFilterIndices {
			p.ValueNode = -1
		}
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatalf("iter %d VerifyIR failed: %v", iter, err)
		}
		scalarCode, err := vp.EmitAMD64()
		if err != nil {
			t.Fatalf("iter %d EmitAMD64 failed: %v", iter, err)
		}
		avx2Code, err := vp.EmitAMD64CompressedAVX2()
		if err != nil {
			t.Fatalf("iter %d EmitAMD64CompressedAVX2 failed: %v", iter, err)
		}
		in := &EvalInput{
			RowCount: rows,
			RowBase:  iter * 100,
			CompressedCols: [MaxCols][]byte{
				0: makePackedColData(rng, rows, w0, k0, base0),
				1: makePackedColData(rng, rows, w1, k1, base1),
			},
			ColNulls: [MaxCols][]uint64{
				0: makeCompressedNullBitmap(rng, rows, 20),
				1: makeCompressedNullBitmap(rng, rows, 20),
			},
		}
		if sink == SinkFilterIndices && rows > 0 {
			in.OutIndices = make([]uint32, rows)
		}
		if sink == SinkFilterBitmask && rows > 0 {
			in.OutBitmask = make([]uint64, (rows+63)>>6)
		}
		assertParityAMD64(t, "fuzz-scalar", vp, scalarCode, in)
		assertParityAMD64(t, "fuzz-avx2", vp, avx2Code, in)
	}
}

func TestAMD64ProbeScalarParity(t *testing.T) {
	dimKeys := []int64{-100, -1, 0, 1, 7, 42, 99999}
	dimVals := []int64{10, 20, 30, 40, 50, 60, 70}
	pk, pv, occ := BuildHashProbeTable(dimKeys, dimVals)
	probeCol := []int64{-100, 2, -1, 0, 7, 8, 42, 99999, 1, -50, 0, 42}
	nulls := []uint64{1<<2 | 1<<10}

	for _, tc := range []struct {
		name string
		p    *Program
	}{
		{
			name: "hash_probe_exists",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), HashProbeExists(0)},
				FilterNode: 1,
				ValueNode:  -1,
				Sink:       SinkCount,
			},
		},
		{
			name: "hash_probe_i64",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), HashProbeI64(0)},
				FilterNode: -1,
				ValueNode:  1,
				Sink:       SinkSumI64,
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(tc.p)
			if err != nil {
				t.Fatalf("VerifyIR failed: %v", err)
			}
			code, err := vp.EmitAMD64()
			if err != nil {
				t.Fatalf("EmitAMD64 failed: %v", err)
			}
			if _, err := vp.EmitAMD64CompressedAVX2(); err != ErrUnsupported {
				t.Fatalf("EmitAMD64CompressedAVX2 got err=%v, want ErrUnsupported", err)
			}
			for _, withNull := range []bool{false, true} {
				for _, withEmpty := range []bool{false, true} {
					inGot := EvalInput{RowCount: len(probeCol)}
					inGot.Cols[0] = probeCol
					if withNull {
						inGot.ColNulls[0] = nulls
					}
					if !withEmpty {
						inGot.ProbeKeys = pk
						inGot.ProbeVals = pv
						inGot.ProbeOccupied = occ
					}
					inWant := inGot
					var got, want EvalResult
					m := newEmuMem(tc.p, &inGot, &got)
					if err := runAMD64Emu(code, m); err != nil {
						t.Fatalf("null=%v empty=%v runAMD64Emu failed: %v", withNull, withEmpty, err)
					}
					m.syncResult(&got)
					if err := EvalInterpreted(tc.p, &inWant, &want); err != nil {
						t.Fatalf("EvalInterpreted failed: %v", err)
					}
					if got != want {
						t.Fatalf("null=%v empty=%v mismatch got=%+v want=%+v", withNull, withEmpty, got, want)
					}
				}
			}
		})
	}
}

func TestAMD64ProbeLoopHelperParity(t *testing.T) {
	// Smoke-test emitAMD64HashProbeLoop by wrapping it in a minimal kernel and
	// verifying exact lookup parity against EvalInterpreted via runAMD64Emu.
	p := &Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), HashProbeI64(0)},
		FilterNode: -1,
		ValueNode:  1,
		Sink:       SinkSumI64,
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatal(err)
	}
	var a x64Asm
	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI)
	loopHead := len(a.b)

	a.loadDisp32(x64R9, x64RDI, offCols)
	a.loadIdx8(x64RCX, x64R9, x64RSI)
	emptyJmp, matchJmp, fullPos := vp.emitAMD64HashProbeLoop(&a, true)

	// Hit: sum += ProbeVals[slot]; count++
	a.patchRel32(matchJmp, len(a.b))
	a.loadDisp32(x64R9, x64RDI, offProbeValsPtr)
	a.loadIdx8(x64RAX, x64R9, x64R11)
	a.loadDisp32(x64RDX, x64RDI, offOutSum)
	a.addRR(x64RDX, x64RAX)
	a.storeDisp32(x64RDI, x64RDX, offOutSum)
	a.emitIncOutCount()

	// Miss / exhausted
	missPos := len(a.b)
	a.patchRel32(emptyJmp, missPos)
	_ = fullPos

	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)
	a.patchRel32(earlyRet, len(a.b))
	a.vzeroupper()
	a.emit(0xC3)

	// Build probe table with duplicate keys (first wins) and collisions.
	buildKeys := []int64{10, 20, 30, 40, 20, -5, 0, 999999}
	buildVals := []int64{100, 200, 300, 400, 999, -50, 7, 1234}
	pk, pv, occ := BuildHashProbeTable(buildKeys, buildVals)
	probeCols := []int64{10, 11, 20, 30, 999, -5, 0, 999999, 40, -100, 20, 10}
	in := &EvalInput{
		RowCount:      len(probeCols),
		Cols:          [MaxCols][]int64{0: probeCols},
		ProbeKeys:     pk,
		ProbeVals:     pv,
		ProbeOccupied: occ,
	}
	inRef := cloneCompressedEvalInput(in, p.Sink)
	inEmu := cloneCompressedEvalInput(in, p.Sink)
	var resRef, resEmu EvalResult
	if err := EvalInterpreted(p, &inRef, &resRef); err != nil {
		t.Fatal(err)
	}
	m := newEmuMem(p, &inEmu, &resEmu)
	if err := runAMD64Emu(a.b, m); err != nil {
		t.Fatalf("runAMD64Emu(probe helper) failed: %v", err)
	}
	m.syncResult(&resEmu)
	if resEmu.Count != resRef.Count || resEmu.Sum != resRef.Sum {
		t.Fatalf("probe helper mismatch: got=(count=%d,sum=%d) want=(count=%d,sum=%d)",
			resEmu.Count, resEmu.Sum, resRef.Count, resRef.Sum)
	}
}

func TestAMD64VerifierNewOffsetsCompressedAndProbe(t *testing.T) {
	// All CompressedCols pointers and Probe* pointers MUST be whitelisted.
	for c := range MaxCols {
		off := uint32(offCompressedCols + c*8)
		if !isArgsPtrOffset(off) {
			t.Errorf("offCompressedCols[%d] (%d) should be whitelisted as pointer", c, off)
		}
	}
	for _, off := range []uint32{offProbeKeysPtr, offProbeValsPtr, offProbeOccupiedPtr} {
		if !isArgsPtrOffset(off) {
			t.Errorf("probe ptr offset %d should be whitelisted as pointer", off)
		}
	}
	if isArgsPtrOffset(offProbeCap) {
		t.Errorf("offProbeCap (%d) must NOT be whitelisted as pointer", offProbeCap)
	}

	// Untrusted R9 dereference via MOVZX byte/word or loadDWordIdx MUST be rejected.
	var badByte x64Asm
	badByte.movImm64(x64R9, 0x1000)
	badByte.loadZXByteIdx(x64RAX, x64R9, x64RSI)
	badByte.emit(0xC3)
	if err := VerifyAMD64Code(badByte.b); err == nil {
		t.Errorf("VerifyAMD64Code accepted untrusted MOVZX byte deref")
	}

	var badWord x64Asm
	badWord.movImm64(x64R9, 0x1000)
	badWord.loadZXWordIdx(x64RAX, x64R9, x64RSI)
	badWord.emit(0xC3)
	if err := VerifyAMD64Code(badWord.b); err == nil {
		t.Errorf("VerifyAMD64Code accepted untrusted MOVZX word deref")
	}

	var badDWord x64Asm
	badDWord.movImm64(x64R9, 0x1000)
	badDWord.loadDWordIdx(x64RAX, x64R9, x64RSI)
	badDWord.emit(0xC3)
	if err := VerifyAMD64Code(badDWord.b); err == nil {
		t.Errorf("VerifyAMD64Code accepted untrusted MOV dword deref")
	}

	var badPF x64Asm
	badPF.movImm64(x64R9, 0x1000)
	badPF.prefetchT0(x64R9, x64RSI)
	badPF.emit(0xC3)
	if err := VerifyAMD64Code(badPF.b); err == nil {
		t.Errorf("VerifyAMD64Code accepted untrusted PREFETCHT0")
	}

	// Valid MOVZX / loadDWordIdx / PREFETCHT0 on trusted offCompressedCols MUST pass.
	var good x64Asm
	good.loadDisp32(x64R9, x64RDI, offCompressedCols)
	good.xorRR(x64RSI, x64RSI)
	good.prefetchT0(x64R9, x64RSI)
	good.loadZXByteIdx(x64RAX, x64R9, x64RSI)
	good.loadZXWordIdx(x64RAX, x64R9, x64RSI)
	good.loadDWordIdx(x64RAX, x64R9, x64RSI)
	good.emit(0xC3)
	if err := VerifyAMD64Code(good.b); err != nil {
		t.Errorf("VerifyAMD64Code rejected valid compressed loads + prefetch: %v", err)
	}

	// Invalid MOVZX scale (e.g. byte with scale=1) MUST be rejected.
	var badScale x64Asm
	badScale.loadDisp32(x64R9, x64RDI, offCompressedCols)
	badScale.emit(rex(0, x64RAX, x64RSI, x64R9), 0x0F, 0xB6, modrm(0, x64RAX, 4), (1<<6)|((x64RSI&7)<<3)|(x64R9&7))
	badScale.emit(0xC3)
	if err := VerifyAMD64Code(badScale.b); err == nil {
		t.Errorf("VerifyAMD64Code accepted MOVZX byte with scale=1")
	}

	// Invalid PREFETCHT0 ext (/2 instead of /1) MUST be rejected.
	var badPFExt x64Asm
	badPFExt.loadDisp32(x64R9, x64RDI, offCompressedCols)
	badPFExt.emit(rex(0, 0, x64RSI, x64R9), 0x0F, 0x18, modrm(0, 2, 4), (3<<6)|((x64RSI&7)<<3)|(x64R9&7))
	badPFExt.emit(0xC3)
	if err := VerifyAMD64Code(badPFExt.b); err == nil {
		t.Errorf("VerifyAMD64Code accepted PREFETCHT0 with invalid ext=2")
	}

	// Compressed AVX2 stream must include VZEROUPPER before RET.
	vp, err := VerifyIR(&Program{
		NumCols: 1, Nodes: []Node{ColRefZigZagW(0, 8)}, FilterNode: -1, ValueNode: 0, Sink: SinkSumI64,
	})
	if err != nil {
		t.Fatal(err)
	}
	code, err := vp.EmitAMD64CompressedAVX2()
	if err != nil {
		t.Fatal(err)
	}
	if len(code) < 4 || code[len(code)-4] != x64VZeroUpperB0 || code[len(code)-3] != x64VZeroUpperB1 || code[len(code)-2] != x64VZeroUpperB2 {
		t.Errorf("EmitAMD64CompressedAVX2 missing VZEROUPPER before RET")
	}
}
