package exprjit

import (
	"errors"
	"math"
	"math/rand"
	"sort"
	"testing"
)

// packBitsLSB packs unsigned integers into an LSB-first byte slice of width bits (2,4,8,16,32).
func packBitsLSB(vals []uint64, width int) []byte {
	nBytes := (len(vals)*width + 7) >> 3
	out := make([]byte, nBytes)
	switch width {
	case 2:
		for i, v := range vals {
			out[i>>2] |= byte((v & 3) << uint((i&3)*2))
		}
	case 4:
		for i, v := range vals {
			out[i>>1] |= byte((v & 0xF) << uint((i&1)*4))
		}
	case 8:
		for i, v := range vals {
			out[i] = byte(v)
		}
	case 16:
		for i, v := range vals {
			out[i*2] = byte(v)
			out[i*2+1] = byte(v >> 8)
		}
	case 32:
		for i, v := range vals {
			out[i*4] = byte(v)
			out[i*4+1] = byte(v >> 8)
			out[i*4+2] = byte(v >> 16)
			out[i*4+3] = byte(v >> 24)
		}
	}
	return out
}

func makeV061NullBitmap(rows int, pred func(r int) bool) []uint64 {
	bm := make([]uint64, (rows+63)>>6)
	for r := range rows {
		if pred(r) {
			bm[r>>6] |= uint64(1) << uint(r&63)
		}
	}
	return bm
}

func TestV061CheckBoundsUsedColsOnly(t *testing.T) {
	const rows = 128
	col0 := make([]int64, rows)
	for i := range rows {
		col0[i] = int64(i * 3)
	}
	var arena StringArena
	svCol := make([]StringView16, rows)
	for i := range rows {
		if i%2 == 0 {
			svCol[i] = arena.AppendString("eu-west-1")
		} else {
			svCol[i] = arena.AppendString("us-east-1-long-region")
		}
	}

	// NumCols = 4 where slots 1, 2, 3 are unused/TypeBytes slots (nil in EvalInput.Cols).
	p := &Program{
		NumCols: 4,
		Nodes: []Node{
			ColRef(0),                       // 0
			StrView16Cmp(0, StrOpPrefix, 0), // 1
			ConstI64(10),                    // 2
			Binary(OpGt, 0, 2),              // 3
			Binary(OpAnd, 1, 3),             // 4
		},
		FilterNode: 4,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	in := &EvalInput{
		RowCount:       rows,
		Cols:           [MaxCols][]int64{0: col0}, // cols 1, 2, 3 intentionally nil
		StrViewCols:    [MaxStrViewCols][]StringView16{0: svCol},
		StrViewArenas:  [MaxStrViewCols][]byte{0: arena.Bytes()},
		StrViewTargets: [MaxStrViewCols][]byte{0: []byte("eu")},
	}
	if err := p.CheckBounds(in); err != nil {
		t.Fatalf("CheckBounds failed on unused slots: %v", err)
	}

	// Missing actually-referenced col 0 must still fail with ErrBounds.
	badIn := *in
	badIn.Cols[0] = nil
	if err := p.CheckBounds(&badIn); !errors.Is(err, ErrBounds) {
		t.Fatalf("CheckBounds expected ErrBounds for missing Col 0, got %v", err)
	}

	// GroupCol must be checked even when no OpColRef targets it.
	pGrp := &Program{
		NumCols: 4,
		Nodes: []Node{
			ColRef(0), // 0
		},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   2,
		MaxGroups:  8,
		Sink:       SinkGroupCodeSum,
	}
	grpIn := &EvalInput{
		RowCount:    rows,
		Cols:        [MaxCols][]int64{0: col0}, // GroupCol 2 missing!
		GroupSums:   make([]int64, 8),
		GroupCounts: make([]uint64, 8),
	}
	if err := pGrp.CheckBounds(grpIn); !errors.Is(err, ErrBounds) {
		t.Fatalf("CheckBounds expected ErrBounds for missing GroupCol 2, got %v", err)
	}
	grpIn.Cols[2] = make([]int64, rows) // cols 1 and 3 still nil
	if err := pGrp.CheckBounds(grpIn); err != nil {
		t.Fatalf("CheckBounds failed with GroupCol 2 populated and cols 1,3 nil: %v", err)
	}

	// HasGroupCol2 must be checked even when no OpColRef targets it.
	pGrp2 := &Program{
		NumCols: 5,
		Nodes: []Node{
			ColRef(0), // 0
		},
		FilterNode:   -1,
		ValueNode:    0,
		GroupCol:     2,
		GroupCol2:    4,
		HasGroupCol2: true,
		Sink:         SinkHashGroupSum,
	}
	hIn := &EvalInput{
		RowCount:   rows,
		Cols:       [MaxCols][]int64{0: col0, 2: make([]int64, rows)}, // GroupCol2=4 missing
		HashKeys:   make([]int64, 16),
		HashKeys2:  make([]int64, 16),
		HashSums:   make([]int64, 16),
		HashCounts: make([]uint64, 16),
	}
	if err := pGrp2.CheckBounds(hIn); !errors.Is(err, ErrBounds) {
		t.Fatalf("CheckBounds expected ErrBounds for missing GroupCol2=4, got %v", err)
	}
	hIn.Cols[4] = make([]int64, rows) // cols 1 and 3 still nil
	if err := pGrp2.CheckBounds(hIn); err != nil {
		t.Fatalf("CheckBounds failed with GroupCol2 populated and cols 1,3 nil: %v", err)
	}
}

func sortTopKPairsI64(idxs []int32, scores []int64, minMode bool) {
	order := make([]int, len(idxs))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		a, b := order[i], order[j]
		if scores[a] != scores[b] {
			if minMode {
				return scores[a] < scores[b]
			}
			return scores[a] > scores[b]
		}
		return idxs[a] < idxs[b]
	})
	oi := make([]int32, len(idxs))
	os := make([]int64, len(scores))
	for i, k := range order {
		oi[i] = idxs[k]
		os[i] = scores[k]
	}
	copy(idxs, oi)
	copy(scores, os)
}

func sortTopKPairsF64(idxs []int32, scores []float64, minMode bool) {
	order := make([]int, len(idxs))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		a, b := order[i], order[j]
		if scores[a] != scores[b] {
			if minMode {
				return scores[a] < scores[b]
			}
			return scores[a] > scores[b]
		}
		return idxs[a] < idxs[b]
	})
	oi := make([]int32, len(idxs))
	os := make([]float64, len(scores))
	for i, k := range order {
		oi[i] = idxs[k]
		os[i] = scores[k]
	}
	copy(idxs, oi)
	copy(scores, os)
}

func buildV061TopKData(rows int) (col0, col1 []int64, f64Col []float64, col0Nulls []uint64, svCol []StringView16, svArena []byte, svNulls []uint64) {
	rng := rand.New(rand.NewSource(61))
	col0 = make([]int64, rows)
	col1 = make([]int64, rows)
	f64Col = make([]float64, rows)
	svCol = make([]StringView16, rows)
	var arena StringArena
	tags := []string{"eu-west", "eu-central-very-long", "us-east", "ap-south-123456"}
	for r := range rows {
		col0[r] = rng.Int63n(100000) - 20000
		col1[r] = rng.Int63n(20) + 1
		f64Col[r] = float64(rng.Int63n(50000)-10000) * 0.25
		svCol[r] = arena.AppendString(tags[rng.Intn(len(tags))])
	}
	col0Nulls = makeV061NullBitmap(rows, func(r int) bool { return r%17 == 0 })
	svNulls = makeV061NullBitmap(rows, func(r int) bool { return r%13 == 0 })
	return col0, col1, f64Col, col0Nulls, svCol, arena.Bytes(), svNulls
}

func TestV061DynamicTopKStrViewMultiMorsel(t *testing.T) {
	const rows = 40000
	const k = 16
	col0, col1, f64Col, col0Nulls, svCol, svArena, svNulls := buildV061TopKData(rows)

	// Unused TypeBytes column slots in NumCols=5 (slots 1 and 4 are nil).
	progI64 := &Program{
		NumCols: 5,
		Nodes: []Node{
			ColRef(0),                       // 0
			ColRef(2),                       // 1
			Binary(OpMul, 0, 1),             // 2: score = col0 * col2
			StrView16Cmp(0, StrOpPrefix, 0), // 3: region LIKE 'eu%'
			StrView16Cmp(0, StrOpIsNull, 0), // 4: region IS NULL
			Binary(OpOr, 3, 4),              // 5: region LIKE 'eu%' OR region IS NULL
		},
		FilterNode: 5,
		ValueNode:  2,
		GroupCol:   -1,
		Sink:       SinkTopKI64,
	}
	progF64 := &Program{
		NumCols: 5,
		Nodes: []Node{
			F64ColRef(3),                       // 0
			F64Const(1.5),                      // 1
			Binary(OpF64Mul, 0, 1),             // 2: score = f64 * 1.5
			StrView16Cmp(0, StrOpPrefix, 0),    // 3
			StrView16Cmp(0, StrOpIsNotNull, 0), // 4
			Binary(OpAnd, 3, 4),                // 5
		},
		FilterNode: 5,
		ValueNode:  2,
		GroupCol:   -1,
		Sink:       SinkTopKF64,
	}

	baseIn := func() EvalInput {
		return EvalInput{
			RowCount:       rows,
			RowBase:        7,
			Cols:           [MaxCols][]int64{0: col0, 2: col1},
			F64Cols:        [MaxCols][]float64{3: f64Col},
			ColNulls:       [MaxCols][]uint64{0: col0Nulls, 3: col0Nulls},
			StrViewCols:    [MaxStrViewCols][]StringView16{0: svCol},
			StrViewArenas:  [MaxStrViewCols][]byte{0: svArena},
			StrViewNulls:   [MaxStrViewCols][]uint64{0: svNulls},
			StrViewTargets: [MaxStrViewCols][]byte{0: []byte("eu")},
		}
	}

	for _, morselRows := range []int{1003, 16384, 16385} {
		for _, minMode := range []bool{false, true} {
			// I64 Top-K
			exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{
				K:          k,
				MinMode:    minMode,
				MorselRows: morselRows,
			})
			if err != nil {
				t.Fatalf("NewDynamicTopKExecutor i64: %v", err)
			}
			inGot := baseIn()
			gotIdx := make([]int32, k)
			gotScore := make([]int64, k)
			nGot, _, err := exec.EvalTopKI64(progI64, &inGot, gotIdx, gotScore)
			if err != nil {
				t.Fatalf("EvalTopKI64 morsel=%d min=%v: %v", morselRows, minMode, err)
			}
			inWant := baseIn()
			inWant.TopK = k
			inWant.TopKMinMode = minMode
			inWant.OutTopKIdx = make([]int32, k)
			inWant.OutTopKI64Score = make([]int64, k)
			var wantRes EvalResult
			if err := EvalInterpreted(progI64, &inWant, &wantRes); err != nil {
				t.Fatalf("EvalInterpreted i64: %v", err)
			}
			if nGot != int(wantRes.Count) {
				t.Fatalf("TopKI64 count mismatch morsel=%d min=%v: got %d want %d", morselRows, minMode, nGot, wantRes.Count)
			}
			sortTopKPairsI64(gotIdx[:nGot], gotScore[:nGot], minMode)
			sortTopKPairsI64(inWant.OutTopKIdx[:nGot], inWant.OutTopKI64Score[:nGot], minMode)
			for i := range nGot {
				if gotIdx[i] != inWant.OutTopKIdx[i] || gotScore[i] != inWant.OutTopKI64Score[i] {
					t.Fatalf("TopKI64[%d] mismatch morsel=%d min=%v: got (%d,%d) want (%d,%d)",
						i, morselRows, minMode, gotIdx[i], gotScore[i], inWant.OutTopKIdx[i], inWant.OutTopKI64Score[i])
				}
			}

			// Zero-alloc check on warm TopKI64 (skip under -race where sync.Pool drops entries).
			if !raceEnabled {
				allocs := testing.AllocsPerRun(5, func() {
					_, _, _ = exec.EvalTopKI64(progI64, &inGot, gotIdx, gotScore)
				})
				if allocs != 0 {
					t.Fatalf("EvalTopKI64 warm allocs = %v, want 0 (morsel=%d min=%v)", allocs, morselRows, minMode)
				}
			}
			_ = exec.Close()

			// F64 Top-K
			execF, err := NewDynamicTopKExecutor(DynamicTopKConfig{
				K:          k,
				MinMode:    minMode,
				MorselRows: morselRows,
			})
			if err != nil {
				t.Fatalf("NewDynamicTopKExecutor f64: %v", err)
			}
			inGotF := baseIn()
			gotIdxF := make([]int32, k)
			gotScoreF := make([]float64, k)
			nGotF, _, err := execF.EvalTopKF64(progF64, &inGotF, gotIdxF, gotScoreF)
			if err != nil {
				t.Fatalf("EvalTopKF64 morsel=%d min=%v: %v", morselRows, minMode, err)
			}
			inWantF := baseIn()
			inWantF.TopK = k
			inWantF.TopKMinMode = minMode
			inWantF.OutTopKIdx = make([]int32, k)
			inWantF.OutTopKScore = make([]float64, k)
			var wantResF EvalResult
			if err := EvalInterpreted(progF64, &inWantF, &wantResF); err != nil {
				t.Fatalf("EvalInterpreted f64: %v", err)
			}
			if nGotF != int(wantResF.Count) {
				t.Fatalf("TopKF64 count mismatch morsel=%d min=%v: got %d want %d", morselRows, minMode, nGotF, wantResF.Count)
			}
			sortTopKPairsF64(gotIdxF[:nGotF], gotScoreF[:nGotF], minMode)
			sortTopKPairsF64(inWantF.OutTopKIdx[:nGotF], inWantF.OutTopKScore[:nGotF], minMode)
			for i := range nGotF {
				if gotIdxF[i] != inWantF.OutTopKIdx[i] || math.Float64bits(gotScoreF[i]) != math.Float64bits(inWantF.OutTopKScore[i]) {
					t.Fatalf("TopKF64[%d] mismatch morsel=%d min=%v: got (%d,%g) want (%d,%g)",
						i, morselRows, minMode, gotIdxF[i], gotScoreF[i], inWantF.OutTopKIdx[i], inWantF.OutTopKScore[i])
				}
			}

			if !raceEnabled {
				allocsF := testing.AllocsPerRun(5, func() {
					_, _, _ = execF.EvalTopKF64(progF64, &inGotF, gotIdxF, gotScoreF)
				})
				if allocsF != 0 {
					t.Fatalf("EvalTopKF64 warm allocs = %v, want 0 (morsel=%d min=%v)", allocsF, morselRows, minMode)
				}
			}
			_ = execF.Close()
		}
	}

	// Verify scratch close releases off-heap slices cleanly and is idempotent.
	var sc topKScratch
	nb, err := NewOffHeapUint64Slice(nil, 64)
	if err != nil {
		t.Fatalf("NewOffHeapUint64Slice: %v", err)
	}
	sc.strNullBuf[0] = nb
	sc.shiftStrNull[0] = nb.Data()
	sc.close()
	sc.close()
	if sc.strNullBuf[0] != nil || sc.shiftStrNull[0] != nil {
		t.Fatalf("topKScratch.close did not clear strNullBuf/shiftStrNull")
	}
}

func TestV061ARM64HashVerifierNarrowLoads(t *testing.T) {
	// Trusted load from offCompressedCols followed by LDRH/LDR W must PASS.
	loadComp := uint32(0xF9400000 | ((offCompressedCols >> 3) << 10) | (a64Args << 5) | 4) // LDR X4, [X0, #offCompressedCols]
	ldrhOK := uint32(0x78607800 | (1 << 16) | (4 << 5) | 3)                                // LDRH W3, [X4, X1, LSL #1]
	ldrwOK := uint32(0xB8607800 | (1 << 16) | (4 << 5) | 3)                                // LDR W3, [X4, X1, LSL #2]
	if err := VerifyARM64HashCode([]uint32{loadComp, ldrhOK, ldrwOK, a64RET}); err != nil {
		t.Fatalf("expected valid LDRH/LDR W to pass VerifyARM64HashCode: %v", err)
	}

	// Negative tests: untainted base, forbidden dst >= 16, forbidden base >= 16.
	bad := []struct {
		name  string
		words []uint32
	}{
		{"LDRH_untainted_base", []uint32{0xD2800004, ldrhOK, a64RET}},
		{"LDRW_untainted_base", []uint32{0xD2800004, ldrwOK, a64RET}},
		{"LDRH_forbidden_rd", []uint32{loadComp, 0x78607800 | (1 << 16) | (4 << 5) | 16, a64RET}},
		{"LDRW_forbidden_rd", []uint32{loadComp, 0xB8607800 | (1 << 16) | (4 << 5) | 17, a64RET}},
		{"LDRH_forbidden_rn", []uint32{0x78607800 | (1 << 16) | (16 << 5) | 3, a64RET}},
		{"LDRW_forbidden_rn", []uint32{0xB8607800 | (1 << 16) | (16 << 5) | 3, a64RET}},
	}
	for _, tc := range bad {
		if err := VerifyARM64HashCode(tc.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("%s: expected ErrVerifyRejected, got %v", tc.name, err)
		}
	}
}

func TestV061AMD64HashVerifierWordLoad(t *testing.T) {
	// Trusted load of offCompressedCols into R9 followed by MOVZX RAX, word [R9 + RSI*2].
	var ok x64Asm
	ok.loadDisp32(x64R9, x64RDI, uint32(offCompressedCols))
	ok.loadZXWordIdx(x64RAX, x64R9, x64RSI)
	ok.emit(0xC3)
	if err := VerifyAMD64HashCode(ok.b); err != nil {
		t.Fatalf("expected valid 0F B7 MOVZX word [R9+RSI*2] to pass VerifyAMD64HashCode: %v", err)
	}

	// Untainted R9 base must be rejected.
	var untainted x64Asm
	untainted.movImm64(x64R9, 0x1000)
	untainted.loadZXWordIdx(x64RAX, x64R9, x64RSI)
	untainted.emit(0xC3)
	if err := VerifyAMD64HashCode(untainted.b); !errors.Is(err, ErrVerifyRejected) {
		t.Fatalf("expected ErrVerifyRejected for untainted R9, got %v", err)
	}

	// Wrong scale (scale=0 instead of 1) for 0F B7 must be rejected.
	var wrongScale x64Asm
	wrongScale.loadDisp32(x64R9, x64RDI, uint32(offCompressedCols))
	// 49 0F B7 04 71 = MOVZX RAX, word [R9 + RSI*1] (scale=0)
	wrongScale.emit(rex(1, x64RAX, x64RSI, x64R9), 0x0F, 0xB7, modrm(0, x64RAX, 4), (0<<6)|((x64RSI&7)<<3)|(x64R9&7))
	wrongScale.emit(0xC3)
	if err := VerifyAMD64HashCode(wrongScale.b); !errors.Is(err, ErrVerifyRejected) {
		t.Fatalf("expected ErrVerifyRejected for 0F B7 wrong scale, got %v", err)
	}
}

func buildV061CompressedDataset(rows int, width int) EvalInput {
	rng := rand.New(rand.NewSource(int64(1000 + width)))
	maxVal := uint64(1)<<uint(width) - 1
	if width == 32 {
		maxVal = 1_000_000
	}
	raw0 := make([]uint64, rows)
	raw1 := make([]uint64, rows)
	raw2 := make([]uint64, rows)
	raw3 := make([]uint64, rows)
	grp1 := make([]int64, rows)
	grp2 := make([]int64, rows)
	alpExcVals := make([]float64, rows)
	alpExcBM := make([]uint64, (rows+63)>>6)
	for r := range rows {
		raw0[r] = uint64(rng.Int63n(int64(maxVal) + 1))
		raw1[r] = uint64(rng.Int63n(int64(maxVal) + 1))
		raw2[r] = uint64(rng.Int63n(int64(maxVal) + 1))
		raw3[r] = uint64(rng.Int63n(int64(maxVal) + 1))
		grp1[r] = int64(r % 8)
		grp2[r] = int64((r / 3) % 4)
		if r%29 == 0 {
			alpExcBM[r>>6] |= uint64(1) << uint(r&63)
			alpExcVals[r] = float64(r)*1.337 - 42.5
		}
	}
	null0 := makeV061NullBitmap(rows, func(r int) bool { return r%19 == 0 })
	null3 := makeV061NullBitmap(rows, func(r int) bool { return r%23 == 0 })
	var in EvalInput
	in.RowCount = rows
	in.Cols[4] = grp1
	in.Cols[5] = grp2
	in.CompressedCols[0] = packBitsLSB(raw0, width)
	in.CompressedCols[1] = packBitsLSB(raw1, width)
	in.CompressedCols[2] = packBitsLSB(raw2, width)
	in.CompressedCols[3] = packBitsLSB(raw3, width)
	in.CompressedBase[0] = 100
	in.CompressedBase[3] = -500
	in.ALPScale[3] = 0.01
	in.ALPExcBitmap[3] = alpExcBM
	in.ALPExcVals[3] = alpExcVals
	in.ColNulls[0] = null0
	in.ColNulls[3] = null3
	return in
}

func makeV061MultiAgg8FORProg(width uint64, sink SinkKind, groupCol int, maxGroups int) *Program {
	return &Program{
		NumCols: 6,
		Nodes: []Node{
			ColRefFOR(0, width, 10),   // 0: FOR (+10 + runtime base[0])
			ColRefBitPacked(1, width), // 1: unsigned packed
			ColRefZigZagW(2, width),   // 2: zigzag signed
			Binary(OpAdd, 0, 2),       // 3
			ColRefFOR(0, width, 10),   // 4: same col
			ConstI64(100),             // 5
			Binary(OpGt, 4, 5),        // 6: filter
			Binary(OpSub, 0, 1),       // 7
		},
		FilterNode: 6,
		ValueNode:  -1,
		GroupCol:   groupCol,
		MaxGroups:  maxGroups,
		Sink:       sink,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumI64, ValueNode: 0},
			{Op: AggMinI64, ValueNode: 0},
			{Op: AggMaxI64, ValueNode: 0},
			{Op: AggSumI64, ValueNode: 1},
			{Op: AggMaxI64, ValueNode: 1},
			{Op: AggSumI64, ValueNode: 2},
			{Op: AggSumI64, ValueNode: 3},
		},
	}
}

func makeV061MultiAgg8ALPProg(width uint64, sink SinkKind, groupCol int, maxGroups int) *Program {
	return &Program{
		NumCols: 6,
		Nodes: []Node{
			ColRefFOR(0, width, 5),  // 0: FOR i64
			ColRefALP(3, width, 20), // 1: ALP f64 (with exc bitmap + base + scale)
			F64Const(-10.0),         // 2
			Binary(OpF64Gt, 1, 2),   // 3: filter ALP > -10.0
			Unary(OpI64ToF64, 0),    // 4
			Binary(OpF64Add, 1, 4),  // 5: ALP + float64(FOR)
			ColRefZigZagW(2, width), // 6
		},
		FilterNode: 3,
		ValueNode:  -1,
		GroupCol:   groupCol,
		MaxGroups:  maxGroups,
		Sink:       sink,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumI64, ValueNode: 0},
			{Op: AggMinI64, ValueNode: 0},
			{Op: AggMaxI64, ValueNode: 0},
			{Op: AggSumF64, ValueNode: 1},
			{Op: AggMinF64, ValueNode: 1},
			{Op: AggMaxF64, ValueNode: 1},
			{Op: AggSumF64, ValueNode: 5},
		},
	}
}

func TestV061CompressedMultiAggParity(t *testing.T) {
	const rows = 513
	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()

	// Verify widths {2, 4, 8, 16, 32} for FOR/BitPacked/ZigZagW and {8, 16, 32} for ALP.
	for _, width := range []int{2, 4, 8, 16, 32} {
		base := buildV061CompressedDataset(rows, width)
		for _, sink := range []SinkKind{SinkMultiAgg, SinkGroupMultiAgg, SinkHashGroupMultiAgg} {
			gc, mg := -1, 0
			if sink == SinkGroupMultiAgg {
				gc, mg = 4, 8
			} else if sink == SinkHashGroupMultiAgg {
				gc = 4
			}
			progs := []struct {
				name string
				p    *Program
			}{}
			pf := makeV061MultiAgg8FORProg(uint64(width), sink, gc, mg)
			progs = append(progs, struct {
				name string
				p    *Program
			}{"FOR", pf})
			if width >= 8 {
				pa := makeV061MultiAgg8ALPProg(uint64(width), sink, gc, mg)
				progs = append(progs, struct {
					name string
					p    *Program
				}{"ALP", pa})
			}

			for _, item := range progs {
				p := item.p
				vp, err := VerifyIR(p)
				if err != nil {
					t.Fatalf("w=%d sink=%d %s VerifyIR: %v", width, sink, item.name, err)
				}
				// Cross-verify both ARM64 and AMD64 emitted machine code streams.
				switch sink {
				case SinkMultiAgg:
					if _, _, _, err := vp.EmitARM64MultiAgg(); err != nil {
						t.Fatalf("w=%d %s EmitARM64MultiAgg: %v", width, item.name, err)
					}
					if _, err := vp.EmitAMD64MultiAgg(); err != nil {
						t.Fatalf("w=%d %s EmitAMD64MultiAgg: %v", width, item.name, err)
					}
				case SinkGroupMultiAgg:
					if _, _, err := vp.EmitARM64GroupMultiAgg(); err != nil {
						t.Fatalf("w=%d %s EmitARM64GroupMultiAgg: %v", width, item.name, err)
					}
					if _, err := vp.EmitAMD64GroupMultiAgg(); err != nil {
						t.Fatalf("w=%d %s EmitAMD64GroupMultiAgg: %v", width, item.name, err)
					}
				case SinkHashGroupMultiAgg:
					if _, _, _, err := vp.EmitARM64HashMultiAgg(); err != nil {
						t.Fatalf("w=%d %s EmitARM64HashMultiAgg: %v", width, item.name, err)
					}
					if _, err := vp.EmitAMD64HashMultiAgg(); err != nil {
						t.Fatalf("w=%d %s EmitAMD64HashMultiAgg: %v", width, item.name, err)
					}
				}

				cp, err := cache.Compile(p)
				if err != nil {
					t.Fatalf("w=%d sink=%d %s Compile: %v", width, sink, item.name, err)
				}
				if NativeJITSupported() && !cp.IsNative() {
					cp.Release()
					t.Fatalf("w=%d sink=%d %s expected native, got %s", width, sink, item.name, cp.Explain())
				}

				inGot, inWant := base, base
				if sink == SinkGroupMultiAgg {
					for ai := range p.Aggs {
						inGot.HashAggVals[ai] = make([]int64, mg)
						inGot.HashAggCounts[ai] = make([]uint64, mg)
						inWant.HashAggVals[ai] = make([]int64, mg)
						inWant.HashAggCounts[ai] = make([]uint64, mg)
					}
				} else if sink == SinkHashGroupMultiAgg {
					const hCap = 64
					inGot.HashKeys = make([]int64, hCap)
					inGot.HashCounts = make([]uint64, hCap)
					inWant.HashKeys = make([]int64, hCap)
					inWant.HashCounts = make([]uint64, hCap)
					for ai := range p.Aggs {
						inGot.HashAggVals[ai] = make([]int64, hCap)
						inGot.HashAggCounts[ai] = make([]uint64, hCap)
						inWant.HashAggVals[ai] = make([]int64, hCap)
						inWant.HashAggCounts[ai] = make([]uint64, hCap)
					}
				}

				var got, want EvalResult
				if err := cp.Eval(&inGot, &got); err != nil {
					cp.Release()
					t.Fatalf("w=%d sink=%d %s Eval: %v", width, sink, item.name, err)
				}
				if err := EvalInterpreted(p, &inWant, &want); err != nil {
					cp.Release()
					t.Fatalf("w=%d sink=%d %s EvalInterpreted: %v", width, sink, item.name, err)
				}
				cp.Release()

				if got.Count != want.Count {
					t.Fatalf("w=%d sink=%d %s Count mismatch: got %d want %d", width, sink, item.name, got.Count, want.Count)
				}
				if sink == SinkMultiAgg {
					for ai := range p.Aggs {
						if got.AggResults[ai] != want.AggResults[ai] {
							t.Fatalf("w=%d %s Agg[%d] mismatch: got %+v want %+v", width, item.name, ai, got.AggResults[ai], want.AggResults[ai])
						}
					}
				} else if sink == SinkGroupMultiAgg {
					for ai := range p.Aggs {
						for g := range mg {
							if inGot.HashAggCounts[ai][g] != inWant.HashAggCounts[ai][g] || inGot.HashAggVals[ai][g] != inWant.HashAggVals[ai][g] {
								t.Fatalf("w=%d %s GroupMultiAgg agg=%d g=%d mismatch: got (%d,%d) want (%d,%d)",
									width, item.name, ai, g, inGot.HashAggCounts[ai][g], inGot.HashAggVals[ai][g], inWant.HashAggCounts[ai][g], inWant.HashAggVals[ai][g])
							}
						}
					}
				} else {
					if got.HashGroups != want.HashGroups {
						t.Fatalf("w=%d %s HashGroups mismatch: got %d want %d", width, item.name, got.HashGroups, want.HashGroups)
					}
					for slot := range inGot.HashKeys {
						if inGot.HashCounts[slot] != inWant.HashCounts[slot] || (inGot.HashCounts[slot] > 0 && inGot.HashKeys[slot] != inWant.HashKeys[slot]) {
							t.Fatalf("w=%d %s Hash slot %d mismatch", width, item.name, slot)
						}
						if inGot.HashCounts[slot] == 0 {
							continue
						}
						for ai := range p.Aggs {
							if inGot.HashAggCounts[ai][slot] != inWant.HashAggCounts[ai][slot] || inGot.HashAggVals[ai][slot] != inWant.HashAggVals[ai][slot] {
								t.Fatalf("w=%d %s HashMultiAgg agg=%d slot=%d mismatch: got (%d,%d) want (%d,%d)",
									width, item.name, ai, slot, inGot.HashAggCounts[ai][slot], inGot.HashAggVals[ai][slot], inWant.HashAggCounts[ai][slot], inWant.HashAggVals[ai][slot])
							}
						}
					}
				}
			}
		}
	}

	// Combined: OpColRefFOR + OpStrView16Cmp + OpHashProbeSlotI64
	const probeRows = 257
	rawK := make([]uint64, probeRows)
	for r := range probeRows {
		rawK[r] = uint64(r % 17)
	}
	var pKeys, pVals []int64
	for k := int64(1); k < 15; k++ {
		pKeys = append(pKeys, k)
		pVals = append(pVals, k*100+7)
	}
	pk, pv, po := BuildHashProbeTable(pKeys, pVals)
	var svArena StringArena
	svCol := make([]StringView16, probeRows)
	for r := range probeRows {
		if r%3 == 0 {
			svCol[r] = svArena.AppendString("active")
		} else {
			svCol[r] = svArena.AppendString("archived-long-status")
		}
	}
	svNulls := makeV061NullBitmap(probeRows, func(r int) bool { return r%11 == 0 })

	pCombo := &Program{
		NumCols: 1,
		Nodes: []Node{
			ColRefFOR(0, 8, 0),              // 0: key
			HashProbeSlotI64(0, 0),          // 1: dim payload
			StrView16Cmp(0, StrOpEq, 0),     // 2: status = 'active'
			StrView16Cmp(0, StrOpIsNull, 0), // 3: status IS NULL
			Binary(OpOr, 2, 3),              // 4
		},
		FilterNode: 4,
		ValueNode:  1,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	vpCombo, err := VerifyIR(pCombo)
	if err != nil {
		t.Fatalf("combo VerifyIR: %v", err)
	}
	if _, _, err := vpCombo.EmitARM64(); err != nil {
		t.Fatalf("combo EmitARM64: %v", err)
	}
	if _, err := vpCombo.EmitAMD64(); err != nil {
		t.Fatalf("combo EmitAMD64: %v", err)
	}
	cpCombo, err := cache.Compile(pCombo)
	if err != nil {
		t.Fatalf("combo Compile: %v", err)
	}
	defer cpCombo.Release()
	if NativeJITSupported() && !cpCombo.IsNative() {
		t.Fatalf("combo expected native, got %s", cpCombo.Explain())
	}
	inCombo := EvalInput{
		RowCount:          probeRows,
		CompressedCols:    [MaxCols][]byte{0: packBitsLSB(rawK, 8)},
		ProbeSlotKeys:     [MaxProbeTables][]int64{0: pk},
		ProbeSlotVals:     [MaxProbeTables][]int64{0: pv},
		ProbeSlotOccupied: [MaxProbeTables][]uint64{0: po},
		StrViewCols:       [MaxStrViewCols][]StringView16{0: svCol},
		StrViewArenas:     [MaxStrViewCols][]byte{0: svArena.Bytes()},
		StrViewNulls:      [MaxStrViewCols][]uint64{0: svNulls},
		StrViewTargets:    [MaxStrViewCols][]byte{0: []byte("active")},
	}
	var gotCombo, wantCombo EvalResult
	if err := cpCombo.Eval(&inCombo, &gotCombo); err != nil {
		t.Fatalf("combo Eval: %v", err)
	}
	if err := EvalInterpreted(pCombo, &inCombo, &wantCombo); err != nil {
		t.Fatalf("combo EvalInterpreted: %v", err)
	}
	if gotCombo.Count != wantCombo.Count || gotCombo.Sum != wantCombo.Sum {
		t.Fatalf("combo mismatch: got (%d,%d) want (%d,%d)", gotCombo.Count, gotCombo.Sum, wantCombo.Count, wantCombo.Sum)
	}
}

func TestV061StrView16IsNullIsNotNull(t *testing.T) {
	if StrOpIsNull.String() != "IsNull" || StrOpIsNotNull.String() != "IsNotNull" {
		t.Fatalf("unexpected String(): %q, %q", StrOpIsNull.String(), StrOpIsNotNull.String())
	}

	const rows = 200
	var arena StringArena
	svCol := make([]StringView16, rows)
	vals := make([]int64, rows)
	grp := make([]int64, rows)
	for r := range rows {
		svCol[r] = arena.AppendString("payload")
		vals[r] = int64(r + 1)
		grp[r] = int64(r % 4)
	}
	svNulls := makeV061NullBitmap(rows, func(r int) bool { return r%5 == 0 })

	// 1. Standalone CompileStrView16 + EvalStrView16Fallback across sinks and nil/non-nil nulls.
	for _, op := range []StrView16Op{StrOpIsNull, StrOpIsNotNull} {
		for _, sink := range []SinkKind{SinkCount, SinkFilterIndices, SinkFilterBitmask} {
			q := StrView16Query{Op: op, Sink: sink}
			cp, err := CompileStrView16(q)
			if err != nil {
				t.Fatalf("CompileStrView16(%s,%d): %v", op, sink, err)
			}
			for _, withNull := range []bool{false, true} {
				inRun := StrView16Input{RowCount: rows, RowBase: 3, Col: svCol, Arena: arena.Bytes(), ColNoNull: !withNull}
				inRef := inRun
				if withNull {
					inRun.Nulls = svNulls
					inRef.Nulls = svNulls
				}
				if sink == SinkFilterIndices {
					inRun.OutIndices = make([]uint32, rows)
					inRef.OutIndices = make([]uint32, rows)
				} else if sink == SinkFilterBitmask {
					nw := (rows + 63) >> 6
					inRun.OutBitmask = make([]uint64, nw)
					inRef.OutBitmask = make([]uint64, nw)
				}
				var got, want EvalResult
				if err := cp.Eval(&inRun, &got); err != nil {
					cp.Release()
					t.Fatalf("cp.Eval(%s,%d,null=%v): %v", op, sink, withNull, err)
				}
				if err := EvalStrView16Fallback(q, &inRef, &want); err != nil {
					cp.Release()
					t.Fatalf("Fallback(%s,%d,null=%v): %v", op, sink, withNull, err)
				}
				if got.Count != want.Count {
					cp.Release()
					t.Fatalf("standalone (%s,%d,null=%v) count: got %d want %d", op, sink, withNull, got.Count, want.Count)
				}
				if sink == SinkFilterIndices {
					for i := range int(want.Count) {
						if inRun.OutIndices[i] != inRef.OutIndices[i] {
							cp.Release()
							t.Fatalf("idx[%d] mismatch: got %d want %d", i, inRun.OutIndices[i], inRef.OutIndices[i])
						}
					}
				} else if sink == SinkFilterBitmask {
					for i := range inRef.OutBitmask {
						if inRun.OutBitmask[i] != inRef.OutBitmask[i] {
							cp.Release()
							t.Fatalf("mask[%d] mismatch: got %#x want %#x", i, inRun.OutBitmask[i], inRef.OutBitmask[i])
						}
					}
				}
			}
			cp.Release()
		}
	}

	// 2. Composable OpStrView16Cmp: VerifyProgram must NOT set StrViewTargetMask bit for IsNull/IsNotNull.
	pMeta := &Program{
		NumCols: 0,
		Nodes: []Node{
			StrView16Cmp(0, StrOpIsNull, 0),    // 0
			StrView16Cmp(0, StrOpIsNotNull, 0), // 1
		},
		FilterNode: 0,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
	}
	vpMeta, err := VerifyIR(pMeta)
	if err != nil {
		t.Fatalf("VerifyIR meta: %v", err)
	}
	if vpMeta.StrViewTargetMask != 0 {
		t.Fatalf("StrViewTargetMask = %#x, want 0 for IsNull/IsNotNull", vpMeta.StrViewTargetMask)
	}
	if vpMeta.StrViewColMask != 1 || !vpMeta.UsesStrView {
		t.Fatalf("expected UsesStrView=true StrViewColMask=1, got %v %#x", vpMeta.UsesStrView, vpMeta.StrViewColMask)
	}

	// 3. Always non-NULL check: OpIsNull(StrOpIsNull(col)) must match 0 rows even with NULLs.
	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()
	pNonNull := &Program{
		NumCols: 0,
		Nodes: []Node{
			StrView16Cmp(0, StrOpIsNull, 0), // 0
			Unary(OpIsNull, 0),              // 1 -> always 0
		},
		FilterNode: 1,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
	}
	cpNN, err := cache.Compile(pNonNull)
	if err != nil {
		t.Fatalf("Compile non-null: %v", err)
	}
	defer cpNN.Release()
	var resNN EvalResult
	inNN := EvalInput{RowCount: rows, StrViewCols: [MaxStrViewCols][]StringView16{0: svCol}, StrViewNulls: [MaxStrViewCols][]uint64{0: svNulls}}
	if err := cpNN.Eval(&inNN, &resNN); err != nil {
		t.Fatalf("Eval non-null: %v", err)
	}
	if resNN.Count != 0 {
		t.Fatalf("expected StrOpIsNull to be never NULL (count=0), got %d", resNN.Count)
	}

	// 4. Composable with OpAnd / OpOr / OpNot across SinkFilterIndices, SinkMultiAgg, SinkHashGroupMultiAgg, and nil vs non-nil nulls.
	for _, withNull := range []bool{false, true} {
		nulls := svNulls
		if !withNull {
			nulls = nil
		}
		baseIn := func() EvalInput {
			return EvalInput{
				RowCount:       rows,
				RowBase:        13,
				Cols:           [MaxCols][]int64{0: vals, 1: grp},
				StrViewCols:    [MaxStrViewCols][]StringView16{0: svCol},
				StrViewArenas:  [MaxStrViewCols][]byte{0: arena.Bytes()},
				StrViewNulls:   [MaxStrViewCols][]uint64{0: nulls},
				StrViewTargets: [MaxStrViewCols][]byte{0: []byte("pay")},
			}
		}

		// FilterIndices: (IS NULL OR (IS NOT NULL AND NOT(prefix 'pay')))
		pFilt := &Program{
			NumCols: 2,
			Nodes: []Node{
				StrView16Cmp(0, StrOpIsNull, 0),    // 0
				StrView16Cmp(0, StrOpIsNotNull, 0), // 1
				StrView16Cmp(0, StrOpPrefix, 0),    // 2
				Unary(OpNot, 2),                    // 3
				Binary(OpAnd, 1, 3),                // 4
				Binary(OpOr, 0, 4),                 // 5
			},
			FilterNode: 5,
			ValueNode:  -1,
			GroupCol:   -1,
			Sink:       SinkFilterIndices,
		}
		vpFilt, _ := VerifyIR(pFilt)
		if _, _, err := vpFilt.EmitARM64(); err != nil {
			t.Fatalf("pFilt EmitARM64: %v", err)
		}
		if _, err := vpFilt.EmitAMD64(); err != nil {
			t.Fatalf("pFilt EmitAMD64: %v", err)
		}
		cpFilt, err := cache.Compile(pFilt)
		if err != nil {
			t.Fatalf("pFilt Compile: %v", err)
		}
		inGF, inWF := baseIn(), baseIn()
		inGF.OutIndices = make([]uint32, rows)
		inWF.OutIndices = make([]uint32, rows)
		var gF, wF EvalResult
		_ = cpFilt.Eval(&inGF, &gF)
		_ = EvalInterpreted(pFilt, &inWF, &wF)
		cpFilt.Release()
		if gF.Count != wF.Count {
			t.Fatalf("pFilt null=%v count mismatch: got %d want %d", withNull, gF.Count, wF.Count)
		}
		for i := range int(wF.Count) {
			if inGF.OutIndices[i] != inWF.OutIndices[i] {
				t.Fatalf("pFilt null=%v idx[%d] mismatch: got %d want %d", withNull, i, inGF.OutIndices[i], inWF.OutIndices[i])
			}
		}

		// SinkMultiAgg + SinkHashGroupMultiAgg
		for _, sink := range []SinkKind{SinkMultiAgg, SinkHashGroupMultiAgg} {
			gc := -1
			if sink == SinkHashGroupMultiAgg {
				gc = 1
			}
			pAgg := &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(0),                          // 0
					StrView16Cmp(0, StrOpIsNotNull, 0), // 1
					StrView16Cmp(0, StrOpIsNull, 0),    // 2
					Unary(OpNot, 2),                    // 3
					Binary(OpAnd, 1, 3),                // 4
				},
				FilterNode: 4,
				ValueNode:  -1,
				GroupCol:   gc,
				Sink:       sink,
				Aggs: []AggSpec{
					{Op: AggCount, ValueNode: -1},
					{Op: AggSumI64, ValueNode: 0},
				},
			}
			cpAgg, err := cache.Compile(pAgg)
			if err != nil {
				t.Fatalf("pAgg sink=%d Compile: %v", sink, err)
			}
			inGA, inWA := baseIn(), baseIn()
			if sink == SinkHashGroupMultiAgg {
				const hCap = 16
				inGA.HashKeys = make([]int64, hCap)
				inGA.HashCounts = make([]uint64, hCap)
				inWA.HashKeys = make([]int64, hCap)
				inWA.HashCounts = make([]uint64, hCap)
				for ai := range pAgg.Aggs {
					inGA.HashAggVals[ai] = make([]int64, hCap)
					inGA.HashAggCounts[ai] = make([]uint64, hCap)
					inWA.HashAggVals[ai] = make([]int64, hCap)
					inWA.HashAggCounts[ai] = make([]uint64, hCap)
				}
			}
			var gA, wA EvalResult
			if err := cpAgg.Eval(&inGA, &gA); err != nil {
				cpAgg.Release()
				t.Fatalf("pAgg Eval: %v", err)
			}
			if err := EvalInterpreted(pAgg, &inWA, &wA); err != nil {
				cpAgg.Release()
				t.Fatalf("pAgg EvalInterpreted: %v", err)
			}
			cpAgg.Release()
			if gA.Count != wA.Count {
				t.Fatalf("pAgg sink=%d null=%v count: got %d want %d", sink, withNull, gA.Count, wA.Count)
			}
			if sink == SinkMultiAgg {
				if gA.AggResults[0] != wA.AggResults[0] || gA.AggResults[1] != wA.AggResults[1] {
					t.Fatalf("pAgg MultiAgg null=%v mismatch: got %+v want %+v", withNull, gA.AggResults[:2], wA.AggResults[:2])
				}
			} else {
				for slot := range inGA.HashKeys {
					if inGA.HashCounts[slot] != inWA.HashCounts[slot] {
						t.Fatalf("pAgg Hash slot %d count mismatch", slot)
					}
					if inGA.HashCounts[slot] > 0 && (inGA.HashAggVals[1][slot] != inWA.HashAggVals[1][slot]) {
						t.Fatalf("pAgg Hash slot %d sum mismatch: got %d want %d", slot, inGA.HashAggVals[1][slot], inWA.HashAggVals[1][slot])
					}
				}
			}
		}
	}
}

func BenchmarkV061DynamicTopKI64StrView(b *testing.B) {
	const rows = 40000
	const k = 16
	col0, col1, _, col0Nulls, svCol, svArena, svNulls := buildV061TopKData(rows)
	prog := &Program{
		NumCols: 4,
		Nodes: []Node{
			ColRef(0),
			ColRef(2),
			Binary(OpMul, 0, 1),
			StrView16Cmp(0, StrOpPrefix, 0),
		},
		FilterNode: 3,
		ValueNode:  2,
		GroupCol:   -1,
		Sink:       SinkTopKI64,
	}
	in := EvalInput{
		RowCount:       rows,
		Cols:           [MaxCols][]int64{0: col0, 2: col1},
		ColNulls:       [MaxCols][]uint64{0: col0Nulls},
		StrViewCols:    [MaxStrViewCols][]StringView16{0: svCol},
		StrViewArenas:  [MaxStrViewCols][]byte{0: svArena},
		StrViewNulls:   [MaxStrViewCols][]uint64{0: svNulls},
		StrViewTargets: [MaxStrViewCols][]byte{0: []byte("eu")},
	}
	exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{K: k, MorselRows: 16384})
	if err != nil {
		b.Fatal(err)
	}
	defer func() { _ = exec.Close() }()
	outIdx := make([]int32, k)
	outScore := make([]int64, k)
	if _, _, err := exec.EvalTopKI64(prog, &in, outIdx, outScore); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if _, _, err := exec.EvalTopKI64(prog, &in, outIdx, outScore); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkV061DynamicTopKF64StrView(b *testing.B) {
	const rows = 40000
	const k = 16
	_, _, f64Col, col0Nulls, svCol, svArena, svNulls := buildV061TopKData(rows)
	prog := &Program{
		NumCols: 4,
		Nodes: []Node{
			F64ColRef(3),
			F64Const(1.5),
			Binary(OpF64Mul, 0, 1),
			StrView16Cmp(0, StrOpIsNotNull, 0),
		},
		FilterNode: 3,
		ValueNode:  2,
		GroupCol:   -1,
		Sink:       SinkTopKF64,
	}
	in := EvalInput{
		RowCount:       rows,
		F64Cols:        [MaxCols][]float64{3: f64Col},
		ColNulls:       [MaxCols][]uint64{3: col0Nulls},
		StrViewCols:    [MaxStrViewCols][]StringView16{0: svCol},
		StrViewArenas:  [MaxStrViewCols][]byte{0: svArena},
		StrViewNulls:   [MaxStrViewCols][]uint64{0: svNulls},
		StrViewTargets: [MaxStrViewCols][]byte{0: []byte("eu")},
	}
	exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{K: k, MorselRows: 16384})
	if err != nil {
		b.Fatal(err)
	}
	defer func() { _ = exec.Close() }()
	outIdx := make([]int32, k)
	outScore := make([]float64, k)
	if _, _, err := exec.EvalTopKF64(prog, &in, outIdx, outScore); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if _, _, err := exec.EvalTopKF64(prog, &in, outIdx, outScore); err != nil {
			b.Fatal(err)
		}
	}
}

func benchV061Compressed(b *testing.B, p *Program, sink SinkKind, maxGroups int) {
	const rows = 16384
	in := buildV061CompressedDataset(rows, 16)
	if sink == SinkGroupMultiAgg {
		for ai := range p.Aggs {
			in.HashAggVals[ai] = make([]int64, maxGroups)
			in.HashAggCounts[ai] = make([]uint64, maxGroups)
		}
	} else if sink == SinkHashGroupMultiAgg {
		const hCap = 64
		in.HashKeys = make([]int64, hCap)
		in.HashCounts = make([]uint64, hCap)
		for ai := range p.Aggs {
			in.HashAggVals[ai] = make([]int64, hCap)
			in.HashAggCounts[ai] = make([]uint64, hCap)
		}
	}
	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()
	cp, err := cache.Compile(p)
	if err != nil {
		b.Fatal(err)
	}
	defer cp.Release()
	var res EvalResult
	if err := cp.Eval(&in, &res); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if err := cp.Eval(&in, &res); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkV061MultiAgg8CompressedFOR(b *testing.B) {
	p := makeV061MultiAgg8FORProg(16, SinkMultiAgg, -1, 0)
	benchV061Compressed(b, p, SinkMultiAgg, 0)
}

func BenchmarkV061MultiAgg8CompressedALP(b *testing.B) {
	p := makeV061MultiAgg8ALPProg(16, SinkMultiAgg, -1, 0)
	benchV061Compressed(b, p, SinkMultiAgg, 0)
}

func BenchmarkV061GroupMultiAgg8CompressedFOR(b *testing.B) {
	p := makeV061MultiAgg8FORProg(16, SinkGroupMultiAgg, 4, 8)
	benchV061Compressed(b, p, SinkGroupMultiAgg, 8)
}

func BenchmarkV061HashGroupMultiAgg8CompressedFOR(b *testing.B) {
	p := makeV061MultiAgg8FORProg(16, SinkHashGroupMultiAgg, 4, 0)
	benchV061Compressed(b, p, SinkHashGroupMultiAgg, 0)
}

func BenchmarkV061HashGroupMultiAgg8CompressedALP(b *testing.B) {
	p := makeV061MultiAgg8ALPProg(16, SinkHashGroupMultiAgg, 4, 0)
	benchV061Compressed(b, p, SinkHashGroupMultiAgg, 0)
}

func BenchmarkV061FORStrViewHashProbe(b *testing.B) {
	const rows = 16384
	rawK := make([]uint64, rows)
	for r := range rows {
		rawK[r] = uint64(r % 17)
	}
	var pKeys, pVals []int64
	for k := int64(1); k < 15; k++ {
		pKeys = append(pKeys, k)
		pVals = append(pVals, k*100+7)
	}
	pk, pv, po := BuildHashProbeTable(pKeys, pVals)
	var svArena StringArena
	svCol := make([]StringView16, rows)
	for r := range rows {
		if r%3 == 0 {
			svCol[r] = svArena.AppendString("active")
		} else {
			svCol[r] = svArena.AppendString("archived-long-status")
		}
	}
	svNulls := makeV061NullBitmap(rows, func(r int) bool { return r%11 == 0 })
	p := &Program{
		NumCols: 1,
		Nodes: []Node{
			ColRefFOR(0, 8, 0),
			HashProbeSlotI64(0, 0),
			StrView16Cmp(0, StrOpEq, 0),
		},
		FilterNode: 2,
		ValueNode:  1,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	in := EvalInput{
		RowCount:          rows,
		CompressedCols:    [MaxCols][]byte{0: packBitsLSB(rawK, 8)},
		ProbeSlotKeys:     [MaxProbeTables][]int64{0: pk},
		ProbeSlotVals:     [MaxProbeTables][]int64{0: pv},
		ProbeSlotOccupied: [MaxProbeTables][]uint64{0: po},
		StrViewCols:       [MaxStrViewCols][]StringView16{0: svCol},
		StrViewArenas:     [MaxStrViewCols][]byte{0: svArena.Bytes()},
		StrViewNulls:      [MaxStrViewCols][]uint64{0: svNulls},
		StrViewTargets:    [MaxStrViewCols][]byte{0: []byte("active")},
	}
	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()
	cp, err := cache.Compile(p)
	if err != nil {
		b.Fatal(err)
	}
	defer cp.Release()
	var res EvalResult
	if err := cp.Eval(&in, &res); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if err := cp.Eval(&in, &res); err != nil {
			b.Fatal(err)
		}
	}
}
