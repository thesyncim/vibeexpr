package exprjit

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"testing"
)

func packUintRows(vals []uint64, width uint) []byte {
	n := len(vals)
	byteLen := (n*int(width) + 7) >> 3
	out := make([]byte, byteLen)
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

func cpMakeNullBitmap(n int, rng *rand.Rand, density float64) []uint64 {
	bm := make([]uint64, (n+63)>>6)
	for r := range n {
		if rng.Float64() < density {
			bm[r>>6] |= uint64(1) << (uint(r) & 63)
		}
	}
	return bm
}

func makeBoundaryNullBitmap(n int) []uint64 {
	bm := make([]uint64, (n+63)>>6)
	for _, r := range []int{0, 1, 2, 3, 4, 5, 6, 7, 60, 61, 62, 63, 64, 65, 66, 67, 126, 127, 128, 129, n - 1} {
		if r >= 0 && r < n {
			bm[r>>6] |= uint64(1) << (uint(r) & 63)
		}
	}
	return bm
}

func cpCloneEvalInput(in *EvalInput, nRows int) EvalInput {
	cp := *in
	cp.RowCount = nRows
	words := (nRows + 63) >> 6
	if len(in.OutI64) > 0 {
		cp.OutI64 = make([]int64, len(in.OutI64))
	}
	if len(in.OutNulls) > 0 {
		cp.OutNulls = make([]uint64, max(words, len(in.OutNulls)))
	}
	if len(in.OutBitmask) > 0 {
		cp.OutBitmask = make([]uint64, max(words, len(in.OutBitmask)))
	}
	if len(in.OutIndices) > 0 {
		cp.OutIndices = make([]uint32, len(in.OutIndices))
	}
	return cp
}

func cpAssertEvalEqual(t *testing.T, label string, p *Program, gotIn, wantIn *EvalInput, got, want *EvalResult) {
	t.Helper()
	if got.Count != want.Count {
		t.Fatalf("%s: Count got=%d want=%d", label, got.Count, want.Count)
	}
	switch p.Sink {
	case SinkSumI64:
		if got.Sum != want.Sum {
			t.Fatalf("%s: Sum got=%d want=%d", label, got.Sum, want.Sum)
		}
	case SinkMinMaxSumCount:
		if got.Sum != want.Sum || got.HasMin != want.HasMin {
			t.Fatalf("%s: Sum/HasMin got=(%d,%v) want=(%d,%v)", label, got.Sum, got.HasMin, want.Sum, want.HasMin)
		}
		if want.HasMin && (got.Min != want.Min || got.Max != want.Max) {
			t.Fatalf("%s: Min/Max got=(%d,%d) want=(%d,%d)", label, got.Min, got.Max, want.Min, want.Max)
		}
	case SinkFilterIndices:
		n := int(want.Count)
		for i := range n {
			if gotIn.OutIndices[i] != wantIn.OutIndices[i] {
				t.Fatalf("%s: OutIndices[%d] got=%d want=%d", label, i, gotIn.OutIndices[i], wantIn.OutIndices[i])
			}
		}
	case SinkFilterBitmask:
		words := (wantIn.RowCount + 63) >> 6
		for w := range words {
			if gotIn.OutBitmask[w] != wantIn.OutBitmask[w] {
				t.Fatalf("%s: OutBitmask[%d] got=%#x want=%#x", label, w, gotIn.OutBitmask[w], wantIn.OutBitmask[w])
			}
		}
	case SinkProjectI64:
		words := (wantIn.RowCount + 63) >> 6
		for w := range words {
			var gN, wN uint64
			if len(gotIn.OutNulls) > w {
				gN = gotIn.OutNulls[w]
			}
			if len(wantIn.OutNulls) > w {
				wN = wantIn.OutNulls[w]
			}
			if gN != wN {
				t.Fatalf("%s: OutNulls[%d] got=%#x want=%#x", label, w, gN, wN)
			}
		}
		for r := range wantIn.RowCount {
			isNull := len(wantIn.OutNulls) > 0 && ((wantIn.OutNulls[r>>6]>>(uint(r)&63))&1) != 0
			if !isNull && gotIn.OutI64[r] != wantIn.OutI64[r] {
				t.Fatalf("%s: OutI64[%d] got=%d want=%d", label, r, gotIn.OutI64[r], wantIn.OutI64[r])
			}
		}
	}
}

func verifyAndRunARM64Both(t *testing.T, label string, vp *VerifiedProgram, words []uint32, raw []byte, baseIn *EvalInput, nRows int, runNative bool) {
	t.Helper()
	if err := VerifyARM64Code(words); err != nil {
		t.Fatalf("%s VerifyARM64Code failed: %v", label, err)
	}
	p := &vp.Program

	wantIn := cpCloneEvalInput(baseIn, nRows)
	var wantRes EvalResult
	if err := EvalInterpreted(p, &wantIn, &wantRes); err != nil {
		t.Fatalf("%s EvalInterpreted: %v", label, err)
	}

	gotIn := cpCloneEvalInput(baseIn, nRows)
	var gotRes EvalResult
	mem := newARM64EmuMem(p, &gotIn, &gotRes)
	if err := runARM64EmuMem(words, mem); err != nil {
		t.Fatalf("%s emu failed: %v", label, err)
	}
	mem.syncResult(&gotRes)
	cpAssertEvalEqual(t, label+"[emu]", p, &gotIn, &wantIn, &gotRes, &wantRes)

	if runNative && NativeJITSupported() && runtime.GOARCH == "arm64" {
		err := runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			natIn := cpCloneEvalInput(baseIn, nRows)
			var natRes EvalResult
			if err := eval(&natIn, &natRes); err != nil {
				t.Fatalf("%s native eval: %v", label, err)
			}
			cpAssertEvalEqual(t, label+"[native]", p, &natIn, &wantIn, &natRes, &wantRes)
		})
		if err != nil {
			t.Fatalf("%s native map: %v", label, err)
		}
	}
}

func TestARM64CompressedAllOpcodesAndWidths(t *testing.T) {
	widths := []uint64{2, 4, 8, 16, 32}
	rowCounts := []int{0, 1, 2, 3, 4, 5, 7, 8, 63, 64, 65, 127, 128, 1024, 1027}
	rng := rand.New(rand.NewSource(42))

	makeRaw := func(n int, w uint64) []uint64 {
		vals := make([]uint64, n)
		maxV := uint64(1)<<w - 1
		for r := range n {
			switch r {
			case 0:
				vals[r] = 0
			case 1:
				vals[r] = 1
			case 2:
				vals[r] = maxV
			case 3:
				vals[r] = maxV >> 1
			default:
				if w == 32 {
					vals[r] = uint64(rng.Uint32())
				} else {
					vals[r] = uint64(rng.Int63n(int64(maxV + 1)))
				}
			}
		}
		return vals
	}

	type opSpec struct {
		name string
		node func(w uint64) Node
	}
	ops := []opSpec{
		{"BitPacked", func(w uint64) Node { return ColRefBitPacked(0, w) }},
		{"ZigZagW", func(w uint64) Node { return ColRefZigZagW(0, w) }},
		{"FOR_Pos", func(w uint64) Node { return ColRefFOR(0, w, 1000) }},
		{"FOR_Neg", func(w uint64) Node { return ColRefFOR(0, w, -500000) }},
	}

	for _, ospec := range ops {
		for _, w := range widths {
			maxN := 1027
			raw := makeRaw(maxN, w)
			packed := packUintRows(raw, uint(w))
			nullRand := cpMakeNullBitmap(maxN, rng, 0.30)
			nullBound := makeBoundaryNullBitmap(maxN)
			nullAll := make([]uint64, (maxN+63)>>6)
			for i := range nullAll {
				nullAll[i] = ^uint64(0)
			}

			// Project all decoded values via scalar EmitARM64.
			projP := &Program{
				NumCols:    1,
				Nodes:      []Node{ospec.node(w)},
				FilterNode: -1,
				ValueNode:  0,
				Sink:       SinkProjectI64,
			}
			projVP, err := VerifyIR(projP)
			if err != nil {
				t.Fatalf("VerifyIR project %s w=%d: %v", ospec.name, w, err)
			}
			projWords, projRaw, err := projVP.EmitARM64()
			if err != nil {
				t.Fatalf("EmitARM64 project %s w=%d: %v", ospec.name, w, err)
			}

			// Scan/filter/agg programs tested on BOTH EmitARM64 and EmitARM64CompressedNEON.
			var thresh int64
			switch ospec.name {
			case "BitPacked":
				thresh = int64((uint64(1)<<w - 1) / 2)
			case "ZigZagW":
				thresh = 0
			case "FOR_Pos":
				thresh = 1000 + int64((uint64(1)<<w-1)/2)
			case "FOR_Neg":
				thresh = -500000 + int64((uint64(1)<<w-1)/2)
			}

			sinks := []struct {
				name string
				p    *Program
			}{
				{"Count", &Program{
					NumCols:    1,
					Nodes:      []Node{ospec.node(w), ConstI64(thresh), Binary(OpGe, 0, 1)},
					FilterNode: 2,
					ValueNode:  -1,
					Sink:       SinkCount,
				}},
				{"SumI64", &Program{
					NumCols:    1,
					Nodes:      []Node{ospec.node(w), ConstI64(thresh), Binary(OpGt, 0, 1)},
					FilterNode: 2,
					ValueNode:  0,
					Sink:       SinkSumI64,
				}},
				{"MinMaxSumCount", &Program{
					NumCols:    1,
					Nodes:      []Node{ospec.node(w), ConstI64(thresh), Binary(OpLe, 0, 1)},
					FilterNode: 2,
					ValueNode:  0,
					Sink:       SinkMinMaxSumCount,
				}},
				{"FilterBitmask", &Program{
					NumCols:    1,
					Nodes:      []Node{ospec.node(w), ConstI64(thresh), Binary(OpNe, 0, 1)},
					FilterNode: 2,
					ValueNode:  -1,
					Sink:       SinkFilterBitmask,
				}},
				{"FilterIndices", &Program{
					NumCols:    1,
					Nodes:      []Node{ospec.node(w), ConstI64(thresh), Binary(OpLt, 0, 1)},
					FilterNode: 2,
					ValueNode:  -1,
					Sink:       SinkFilterIndices,
				}},
			}

			for _, nullCase := range []struct {
				name string
				bm   []uint64
			}{
				{"noNull", nil},
				{"randNull", nullRand},
				{"boundaryNull", nullBound},
				{"allNull", nullAll},
			} {
				for _, n := range rowCounts {
					byteLen := (n*int(w) + 7) >> 3
					var subBM []uint64
					if nullCase.bm != nil {
						subBM = nullCase.bm[:(n+63)>>6]
					}
					baseIn := &EvalInput{
						RowCount:   n,
						RowBase:    17,
						OutI64:     make([]int64, max(n, 1)),
						OutNulls:   make([]uint64, max((n+63)>>6, 1)),
						OutBitmask: make([]uint64, max((n+63)>>6, 1)),
						OutIndices: make([]uint32, max(n, 1)),
					}
					baseIn.CompressedCols[0] = packed[:byteLen]
					baseIn.ColNulls[0] = subBM

					label := fmt.Sprintf("%s/w=%d/%s/n=%d", ospec.name, w, nullCase.name, n)
					verifyAndRunARM64Both(t, label+"/proj", projVP, projWords, projRaw, baseIn, n, true)

					if nullCase.name == "allNull" && n != 0 && n != 5 && n != 128 {
						continue
					}
					for _, sk := range sinks {
						vp, err := VerifyIR(sk.p)
						if err != nil {
							t.Fatalf("VerifyIR %s/%s: %v", label, sk.name, err)
						}
						scWords, scRaw, err := vp.EmitARM64()
						if err != nil {
							t.Fatalf("EmitARM64 %s/%s: %v", label, sk.name, err)
						}
						verifyAndRunARM64Both(t, label+"/"+sk.name+"/scalar", vp, scWords, scRaw, baseIn, n, true)

						neWords, neRaw, err := vp.EmitARM64CompressedNEON()
						if err != nil {
							t.Fatalf("EmitARM64CompressedNEON %s/%s: %v", label, sk.name, err)
						}
						verifyAndRunARM64Both(t, label+"/"+sk.name+"/neon", vp, neWords, neRaw, baseIn, n, true)
					}
				}
			}
		}
	}
}

func TestARM64CompressedNEONComplexExpressions(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	n := 1029 // 4-row main loop + scalar tail (1 row)
	c0 := make([]uint64, n)
	c1 := make([]uint64, n)
	c2 := make([]uint64, n)
	for r := range n {
		c0[r] = uint64(rng.Intn(16))      // 4-bit
		c1[r] = uint64(rng.Intn(256))     // 8-bit zigzag
		c2[r] = uint64(rng.Uint32() % 50) // 32-bit FOR
	}
	in := &EvalInput{
		RowCount:   n,
		RowBase:    100,
		OutBitmask: make([]uint64, (n+63)>>6),
		OutIndices: make([]uint32, n),
	}
	in.CompressedCols[0] = packUintRows(c0, 4)
	in.CompressedCols[1] = packUintRows(c1, 8)
	in.CompressedCols[2] = packUintRows(c2, 32)
	in.ColNulls[0] = cpMakeNullBitmap(n, rng, 0.25)
	in.ColNulls[1] = cpMakeNullBitmap(n, rng, 0.25)
	in.ColNulls[2] = cpMakeNullBitmap(n, rng, 0.15)
	in.ParamsI64[0] = 5

	programs := []struct {
		name string
		p    *Program
	}{
		{"MultiCol_Mul_Between_And_Or_MinMax", &Program{
			NumCols: 3,
			Nodes: []Node{
				ColRefBitPacked(0, 4),       // 0
				ColRefZigZagW(1, 8),         // 1
				ColRefFOR(2, 32, -20),       // 2
				ParamI64(0),                 // 3 (=5)
				ConstI64(12),                // 4
				Binary(OpAdd, 0, 2),         // 5
				Binary(OpMul, 5, 3),         // 6
				Ternary(OpBetween, 0, 3, 4), // 7
				Binary(OpGt, 1, 2),          // 8
				Binary(OpOr, 7, 8),          // 9
				Unary(OpIsNotNull, 1),       // 10
				Binary(OpAnd, 9, 10),        // 11
				Binary(OpMin2, 6, 1),        // 12
			},
			FilterNode: 11,
			ValueNode:  12,
			Sink:       SinkMinMaxSumCount,
		}},
		{"Coalesce_Select_NullIf_IsDistinctFrom", &Program{
			NumCols: 3,
			Nodes: []Node{
				ColRefBitPacked(0, 4),          // 0
				ColRefFOR(2, 32, 0),            // 1
				ConstI64(7),                    // 2
				Binary(OpNullIf, 0, 2),         // 3
				Binary(OpCoalesce, 3, 1),       // 4
				Binary(OpIsDistinctFrom, 3, 1), // 5
				ConstI64(10),                   // 6
				ConstI64(-10),                  // 7
				Ternary(OpSelect, 5, 6, 7),     // 8
				Binary(OpAdd, 4, 8),            // 9
				Unary(OpAbs, 9),                // 10
				Unary(OpNeg, 10),               // 11
				ColRefZigZagW(1, 8),            // 12 (reference col 1 so CheckBounds uses CompressedCols[1])
				Binary(OpAdd, 11, 12),          // 13
			},
			FilterNode: 5,
			ValueNode:  13,
			Sink:       SinkSumI64,
		}},
		{"InBitset64_FilterBitmask", &Program{
			NumCols: 1,
			Nodes: []Node{
				ColRefBitPacked(0, 4),              // 0
				InBitset64(0, 2, 0b1010_0101_1101), // 1
				Unary(OpNot, 1),                    // 2
			},
			FilterNode: 2,
			ValueNode:  -1,
			Sink:       SinkFilterBitmask,
		}},
		{"Unfiltered_MinMax_MinInt64_MaxInt64", &Program{
			NumCols: 3,
			Nodes: []Node{
				ColRefFOR(2, 32, math.MinInt64+100), // 0
				ColRefBitPacked(0, 4),               // 1
				ColRefZigZagW(1, 8),                 // 2
				Binary(OpAdd, 0, 1),                 // 3
				Binary(OpAdd, 3, 2),                 // 4
			},
			FilterNode: -1,
			ValueNode:  4,
			Sink:       SinkMinMaxSumCount,
		}},
		{"FilterIndices_32Bit_Tail", &Program{
			NumCols: 3,
			Nodes: []Node{
				ColRefFOR(2, 32, -25), // 0
				ConstI64(0),           // 1
				Binary(OpGe, 0, 1),    // 2
				ColRefBitPacked(0, 4), // 3
				ColRefZigZagW(1, 8),   // 4
				Binary(OpEq, 3, 4),    // 5
				Binary(OpOr, 2, 5),    // 6
			},
			FilterNode: 6,
			ValueNode:  -1,
			Sink:       SinkFilterIndices,
		}},
	}

	for _, tc := range programs {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(tc.p)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			words, raw, err := vp.EmitARM64CompressedNEON()
			if err != nil {
				t.Fatalf("EmitARM64CompressedNEON: %v", err)
			}
			verifyAndRunARM64Both(t, tc.name, vp, words, raw, in, n, true)

			// Also verify scalar EmitARM64 matches.
			sWords, sRaw, err := vp.EmitARM64()
			if err != nil {
				t.Fatalf("EmitARM64: %v", err)
			}
			verifyAndRunARM64Both(t, tc.name+"/scalar", vp, sWords, sRaw, in, n, true)
		})
	}
}

func TestARM64CompressedNEONUnsupported(t *testing.T) {
	cases := []struct {
		name string
		p    *Program
	}{
		{"NoCompressedCol", &Program{
			NumCols: 1, Nodes: []Node{ColRef(0)}, ValueNode: 0, FilterNode: -1, Sink: SinkSumI64,
		}},
		{"UnsupportedSink_ProjectI64", &Program{
			NumCols: 1, Nodes: []Node{ColRefBitPacked(0, 8)}, ValueNode: 0, FilterNode: -1, Sink: SinkProjectI64,
		}},
		{"UnsupportedOpcode_HashProbe", &Program{
			NumCols: 1, Nodes: []Node{ColRefBitPacked(0, 8), HashProbeExists(0)}, ValueNode: -1, FilterNode: 1, Sink: SinkCount,
		}},
		{"UnsupportedOpcode_DivConst", &Program{
			NumCols:    1,
			Nodes:      []Node{ColRefBitPacked(0, 8), {Op: OpDivConst, A: 0, B: -1, C: -1, Imm: 3}},
			ValueNode:  1,
			FilterNode: -1,
			Sink:       SinkSumI64,
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(tc.p)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			if _, _, err := vp.EmitARM64CompressedNEON(); !errors.Is(err, ErrUnsupported) {
				t.Fatalf("expected ErrUnsupported, got %v", err)
			}
		})
	}
}

func TestARM64ProbeExistsAndI64(t *testing.T) {
	rowCounts := []int{0, 1, 2, 3, 4, 63, 64, 65, 1025}
	rng := rand.New(rand.NewSource(7))

	// Construct collision-heavy keys that map to the same slot mod 16 (and wrap around).
	const capPow2 = 16
	const mask = capPow2 - 1
	var collideKeys, collideVals []int64
	for k := int64(1); len(collideKeys) < 6; k++ {
		if (HashMix64(uint64(k)) & mask) == capPow2-1 {
			collideKeys = append(collideKeys, k)
			collideVals = append(collideVals, k*1000-77)
		}
	}
	pKeysCollide, pValsCollide, pOccCollide := BuildHashProbeTable(collideKeys, collideVals)

	// Normal table with 64 entries (cap 128).
	normKeys := make([]int64, 64)
	normVals := make([]int64, 64)
	for i := range normKeys {
		normKeys[i] = int64(i*7 - 100)
		normVals[i] = int64(i*i - 500)
	}
	pKeysNorm, pValsNorm, pOccNorm := BuildHashProbeTable(normKeys, normVals)

	// Fully occupied table (all slots occupied) to verify bounded exhaustion on miss.
	fullKeys := make([]int64, 8)
	fullVals := make([]int64, 8)
	fullOcc := []uint64{0xFF}
	for i := range fullKeys {
		fullKeys[i] = int64(5000 + i)
		fullVals[i] = int64(-1000 - i)
	}

	// Build probe column data mixing hits, misses, collisions, and edge values.
	maxN := 1025
	probeCol := make([]int64, maxN)
	for r := range maxN {
		switch r % 5 {
		case 0:
			probeCol[r] = collideKeys[r%len(collideKeys)]
		case 1:
			probeCol[r] = normKeys[r%len(normKeys)]
		case 2:
			probeCol[r] = fullKeys[r%len(fullKeys)]
		case 3:
			probeCol[r] = int64(999999 + r) // guaranteed miss
		default:
			probeCol[r] = rng.Int63n(200) - 100
		}
	}
	nullRand := cpMakeNullBitmap(maxN, rng, 0.25)
	nullBound := makeBoundaryNullBitmap(maxN)

	// Programs: Exists (as FilterBitmask + projected via Select), I64, and spilled-pressure combined Exists+I64.
	pExists := &Program{
		NumCols: 1,
		Nodes: []Node{
			ColRef(0),
			HashProbeExists(0),
			ConstI64(1),
			ConstI64(0),
			Ternary(OpSelect, 1, 2, 3),
		},
		FilterNode: -1,
		ValueNode:  4,
		Sink:       SinkProjectI64,
	}
	pExistsFilter := &Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), HashProbeExists(0)},
		FilterNode: 1,
		ValueNode:  -1,
		Sink:       SinkFilterBitmask,
	}
	pI64 := &Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), HashProbeI64(0)},
		FilterNode: -1,
		ValueNode:  1,
		Sink:       SinkProjectI64,
	}
	// Force register spilling so both probe key and probe result live in spill slots.
	pSpilled := &Program{
		NumCols: 1,
		Nodes: []Node{
			ColRef(0),                     // 0
			ConstI64(1),                   // 1
			Binary(OpAdd, 0, 1),           // 2
			Binary(OpAdd, 0, 2),           // 3
			Binary(OpAdd, 0, 3),           // 4
			Binary(OpAdd, 0, 4),           // 5
			Binary(OpAdd, 0, 5),           // 6
			Binary(OpAdd, 0, 6),           // 7
			Binary(OpAdd, 0, 7),           // 8
			Binary(OpAdd, 0, 8),           // 9 -> spills!
			HashProbeExists(0),            // 10
			HashProbeI64(0),               // 11
			ConstI64(42),                  // 12
			Binary(OpCoalesce, 11, 12),    // 13
			Binary(OpAdd, 13, 9),          // 14
			Ternary(OpSelect, 10, 14, 12), // 15
		},
		FilterNode: -1,
		ValueNode:  15,
		Sink:       SinkProjectI64,
	}

	tables := []struct {
		name string
		keys []int64
		vals []int64
		occ  []uint64
	}{
		{"empty", nil, nil, nil},
		{"collision", pKeysCollide, pValsCollide, pOccCollide},
		{"normal", pKeysNorm, pValsNorm, pOccNorm},
		{"full", fullKeys, fullVals, fullOcc},
	}

	progs := []struct {
		name string
		p    *Program
	}{
		{"Exists", pExists},
		{"ExistsFilter", pExistsFilter},
		{"I64", pI64},
		{"Spilled", pSpilled},
	}

	for _, pr := range progs {
		vp, err := VerifyIR(pr.p)
		if err != nil {
			t.Fatalf("VerifyIR %s: %v", pr.name, err)
		}
		words, raw, err := vp.EmitARM64()
		if err != nil {
			t.Fatalf("EmitARM64 %s: %v", pr.name, err)
		}
		for _, tab := range tables {
			for _, nullCase := range []struct {
				name string
				bm   []uint64
			}{
				{"noNull", nil},
				{"randNull", nullRand},
				{"boundaryNull", nullBound},
			} {
				for _, n := range rowCounts {
					var subBM []uint64
					if nullCase.bm != nil {
						subBM = nullCase.bm[:(n+63)>>6]
					}
					in := &EvalInput{
						RowCount:      n,
						ProbeKeys:     tab.keys,
						ProbeVals:     tab.vals,
						ProbeOccupied: tab.occ,
						OutI64:        make([]int64, max(n, 1)),
						OutNulls:      make([]uint64, max((n+63)>>6, 1)),
						OutBitmask:    make([]uint64, max((n+63)>>6, 1)),
					}
					in.Cols[0] = probeCol[:n]
					in.ColNulls[0] = subBM
					label := fmt.Sprintf("probe/%s/%s/%s/n=%d", pr.name, tab.name, nullCase.name, n)
					verifyAndRunARM64Both(t, label, vp, words, raw, in, n, true)
				}
			}
		}
	}
}

func TestARM64ProbeEmptyTableSemantics(t *testing.T) {
	// Explicit check: empty probe table -> Exists returns non-null 0, I64 returns NULL.
	n := 8
	keys := []int64{0, 1, 2, 3, 4, 5, 6, 7}
	nulls := []uint64{0b1000_0001} // rows 0 and 7 are NULL

	pEx := &Program{
		NumCols: 1,
		Nodes: []Node{
			ColRef(0),
			HashProbeExists(0),
			ConstI64(1),
			ConstI64(0),
			Ternary(OpSelect, 1, 2, 3),
		},
		FilterNode: -1,
		ValueNode:  4,
		Sink:       SinkProjectI64,
	}
	vpEx, err := VerifyIR(pEx)
	if err != nil {
		t.Fatal(err)
	}
	wEx, _, err := vpEx.EmitARM64()
	if err != nil {
		t.Fatal(err)
	}
	inEx := &EvalInput{RowCount: n, OutI64: make([]int64, n), OutNulls: make([]uint64, 1)}
	inEx.Cols[0] = keys
	inEx.ColNulls[0] = nulls
	var rEx EvalResult
	memEx := newARM64EmuMem(pEx, inEx, &rEx)
	if err := runARM64EmuMem(wEx, memEx); err != nil {
		t.Fatal(err)
	}
	memEx.syncResult(&rEx)
	// Select returns non-null ELSE branch (0) when condition is NULL or false.
	if inEx.OutNulls[0] != 0 {
		t.Fatalf("Exists+Select empty table nulls got=%#b want=0", inEx.OutNulls[0])
	}
	for r := range n {
		if inEx.OutI64[r] != 0 {
			t.Fatalf("Exists+Select empty table row %d got=%d want=0", r, inEx.OutI64[r])
		}
	}
	// Verify NULL key propagates NULL for HashProbeExists using IsNull(HashProbeExists(col)).
	pExNull := &Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), HashProbeExists(0), Unary(OpIsNull, 1)},
		FilterNode: 2,
		ValueNode:  -1,
		Sink:       SinkFilterBitmask,
	}
	vpExNull, err := VerifyIR(pExNull)
	if err != nil {
		t.Fatal(err)
	}
	wExNull, _, err := vpExNull.EmitARM64()
	if err != nil {
		t.Fatal(err)
	}
	inExNull := &EvalInput{RowCount: n, OutBitmask: make([]uint64, 1)}
	inExNull.Cols[0] = keys
	inExNull.ColNulls[0] = nulls
	var rExNull EvalResult
	memExNull := newARM64EmuMem(pExNull, inExNull, &rExNull)
	if err := runARM64EmuMem(wExNull, memExNull); err != nil {
		t.Fatal(err)
	}
	memExNull.syncResult(&rExNull)
	if inExNull.OutBitmask[0] != 0b1000_0001 {
		t.Fatalf("Exists empty table IsNull bitmask got=%#b want=%#b", inExNull.OutBitmask[0], 0b1000_0001)
	}

	pI := &Program{NumCols: 1, Nodes: []Node{ColRef(0), HashProbeI64(0)}, FilterNode: -1, ValueNode: 1, Sink: SinkProjectI64}
	vpI, err := VerifyIR(pI)
	if err != nil {
		t.Fatal(err)
	}
	wI, _, err := vpI.EmitARM64()
	if err != nil {
		t.Fatal(err)
	}
	inI := &EvalInput{RowCount: n, OutI64: make([]int64, n), OutNulls: make([]uint64, 1)}
	inI.Cols[0] = keys
	inI.ColNulls[0] = nulls
	var rI EvalResult
	memI := newARM64EmuMem(pI, inI, &rI)
	if err := runARM64EmuMem(wI, memI); err != nil {
		t.Fatal(err)
	}
	memI.syncResult(&rI)
	if inI.OutNulls[0] != 0xFF {
		t.Fatalf("I64 empty table nulls got=%#x want=0xff", inI.OutNulls[0])
	}
}
