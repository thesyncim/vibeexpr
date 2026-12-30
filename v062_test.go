package exprjit

import (
	"encoding/binary"
	"errors"
	"math"
	"testing"
)

func buildV062TopKFilteredData(rows int) (col0, col2 []int64, f64Col []float64, col0Nulls, f64Nulls []uint64, svCol []StringView16, svArena []byte, svNulls []uint64) {
	col0 = make([]int64, rows)
	col2 = make([]int64, rows)
	f64Col = make([]float64, rows)
	col0Nulls = make([]uint64, (rows+63)>>6)
	f64Nulls = make([]uint64, (rows+63)>>6)
	svNulls = make([]uint64, (rows+63)>>6)
	var arena StringArena
	svCol = make([]StringView16, rows)
	for r := range rows {
		v := int64((r*2654435761)%9973) - 4000
		col0[r] = v
		col2[r] = int64((r*37)%19) - 9
		switch {
		case r%47 == 0:
			f64Col[r] = math.NaN()
		case r%53 == 0:
			f64Col[r] = 0.0
		default:
			f64Col[r] = float64(v)*0.25 + float64(r%13)*0.1
		}
		if r%29 == 0 {
			col0Nulls[r>>6] |= 1 << (uint(r) & 63)
		}
		if r%31 == 0 {
			f64Nulls[r>>6] |= 1 << (uint(r) & 63)
		}
		if r%11 == 0 {
			svNulls[r>>6] |= 1 << (uint(r) & 63)
			continue
		}
		switch r % 5 {
		case 0:
			svCol[r] = arena.AppendString("eu-west-primary")
		case 1:
			svCol[r] = arena.AppendString("eu-central")
		case 2:
			svCol[r] = arena.AppendString("us-east-1")
		case 3:
			svCol[r] = arena.AppendString("ap-south-longer-region")
		default:
			svCol[r] = arena.AppendString("eu")
		}
	}
	return col0, col2, f64Col, col0Nulls, f64Nulls, svCol, arena.Bytes(), svNulls
}

func cloneV062EvalInput(src *EvalInput) EvalInput {
	dst := *src
	if len(src.HashKeys) > 0 {
		dst.HashKeys = append([]int64(nil), src.HashKeys...)
	}
	if len(src.HashKeys2) > 0 {
		dst.HashKeys2 = append([]int64(nil), src.HashKeys2...)
	}
	if len(src.HashCounts) > 0 {
		dst.HashCounts = append([]uint64(nil), src.HashCounts...)
	}
	if len(src.HashTouched) > 0 {
		dst.HashTouched = append([]uint32(nil), src.HashTouched...)
	}
	for ai := range MaxAggs {
		if len(src.HashAggVals[ai]) > 0 {
			dst.HashAggVals[ai] = append([]int64(nil), src.HashAggVals[ai]...)
		}
		if len(src.HashAggCounts[ai]) > 0 {
			dst.HashAggCounts[ai] = append([]uint64(nil), src.HashAggCounts[ai]...)
		}
	}
	return dst
}

func buildV062StarJoinDataset(rows, numGroups int) (EvalInput, []int64, []float64) {
	rawKey := make([]uint64, rows)
	rawGroup := make([]uint64, rows)
	rawALP := make([]uint64, rows)
	excBM := make([]uint64, (rows+63)>>6)
	excVals := make([]float64, rows)
	keyNulls := make([]uint64, (rows+63)>>6)

	for r := range rows {
		rawKey[r] = uint64(r % 23)
		rawGroup[r] = uint64((r * 7) % numGroups)
		rawALP[r] = uint64((r*13)%97 + 10)
		if r%19 == 0 {
			excBM[r>>6] |= 1 << (uint(r) & 63)
			excVals[r] = float64(r)*0.33 - 12.5
		}
		if r%29 == 0 {
			keyNulls[r>>6] |= 1 << (uint(r) & 63)
		}
	}

	var pKeys, pVals []int64
	for k := int64(2); k < 20; k++ {
		if k == 7 || k == 13 {
			continue // leave deliberate misses to exercise NULL synthesis
		}
		pKeys = append(pKeys, k)
		pVals = append(pVals, k*100+17)
	}
	pk, pv, po := BuildHashProbeTable(pKeys, pVals)
	bloomBlocks, bloomMask := BuildBlockedBloom(pKeys)

	compKey := make([]byte, rows*2)
	compGroup := make([]byte, rows)
	compALP := make([]byte, rows*2)
	for r := range rows {
		binary.LittleEndian.PutUint16(compKey[r*2:], uint16(rawKey[r]))
		compGroup[r] = byte(rawGroup[r])
		binary.LittleEndian.PutUint16(compALP[r*2:], uint16(rawALP[r]))
	}

	in := EvalInput{
		RowCount:          rows,
		CompressedCols:    [MaxCols][]byte{0: compKey, 1: compGroup, 2: compALP},
		CompressedBase:    [MaxCols]int64{0: 0, 1: 0, 2: 5},
		ALPScale:          [MaxCols]float64{2: 0.25},
		ALPExcBitmap:      [MaxCols][]uint64{2: excBM},
		ALPExcVals:        [MaxCols][]float64{2: excVals},
		ColNulls:          [MaxCols][]uint64{0: keyNulls},
		ProbeSlotKeys:     [MaxProbeTables][]int64{0: pk},
		ProbeSlotVals:     [MaxProbeTables][]int64{0: pv},
		ProbeSlotOccupied: [MaxProbeTables][]uint64{0: po},
		BloomBlocks:       [MaxBlooms][]uint32{0: bloomBlocks},
		BloomBlockMask:    [MaxBlooms]uint32{0: bloomMask},
	}
	return in, pKeys, excVals
}

func TestV062DynamicTopKFilteredWarmupAndScoring(t *testing.T) {
	const rows = 50000
	const k = 16
	col0, col2, f64Col, col0Nulls, f64Nulls, svCol, svArena, svNulls := buildV062TopKFilteredData(rows)

	baseIn := EvalInput{
		RowCount:       rows,
		Cols:           [MaxCols][]int64{0: col0, 2: col2},
		F64Cols:        [MaxCols][]float64{3: f64Col},
		ColNulls:       [MaxCols][]uint64{0: col0Nulls, 3: f64Nulls},
		StrViewCols:    [MaxStrViewCols][]StringView16{0: svCol},
		StrViewArenas:  [MaxStrViewCols][]byte{0: svArena},
		StrViewNulls:   [MaxStrViewCols][]uint64{0: svNulls},
		StrViewTargets: [MaxStrViewCols][]byte{0: []byte("eu")},
	}

	i64Cases := []struct {
		name string
		prog *Program
	}{
		{
			name: "i64_bare_col_strview_prefix_or_isnull",
			prog: &Program{
				NumCols: 4,
				Nodes: []Node{
					ColRef(0),
					StrView16Cmp(0, StrOpPrefix, 0),
					StrView16Cmp(0, StrOpIsNull, 0),
					Binary(OpOr, 1, 2),
				},
				FilterNode: 3,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkTopKI64,
			},
		},
		{
			name: "i64_expr_strview_prefix_or_isnull",
			prog: &Program{
				NumCols: 4,
				Nodes: []Node{
					ColRef(0),
					ColRef(2),
					Binary(OpMul, 0, 1),
					ConstI64(17),
					Binary(OpAdd, 2, 3),
					StrView16Cmp(0, StrOpPrefix, 0),
					StrView16Cmp(0, StrOpIsNull, 0),
					Binary(OpOr, 5, 6),
				},
				FilterNode: 7,
				ValueNode:  4,
				GroupCol:   -1,
				Sink:       SinkTopKI64,
			},
		},
	}

	for _, tc := range i64Cases {
		for _, minMode := range []bool{false, true} {
			exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{K: k, MinMode: minMode, MorselRows: 16384})
			if err != nil {
				t.Fatalf("%s min=%v NewDynamicTopKExecutor: %v", tc.name, minMode, err)
			}
			// Cold run compiles warmupFiltProg and filtProg.
			gotIdx := make([]int32, k)
			gotScore := make([]int64, k)
			gotN, gotCutoff, err := exec.EvalTopKI64(tc.prog, &baseIn, gotIdx, gotScore)
			if err != nil {
				_ = exec.Close()
				t.Fatalf("%s min=%v EvalTopKI64: %v", tc.name, minMode, err)
			}
			// Verify zero allocations on warm call (only when running native without race overhead).
			if allocs := testing.AllocsPerRun(5, func() {
				_, _, e := exec.EvalTopKI64(tc.prog, &baseIn, gotIdx, gotScore)
				if e != nil {
					t.Fatal(e)
				}
			}); allocs != 0 && !raceEnabled {
				_ = exec.Close()
				t.Fatalf("%s min=%v expected 0 allocs/op warm, got %v", tc.name, minMode, allocs)
			}

			// Reference via EvalInterpreted.
			wantIdx := make([]int32, k)
			wantScore := make([]int64, k)
			refIn := baseIn
			refIn.TopK = k
			refIn.TopKMinMode = minMode
			refIn.OutTopKIdx = wantIdx
			refIn.OutTopKI64Score = wantScore
			var wantRes EvalResult
			if err := EvalInterpreted(tc.prog, &refIn, &wantRes); err != nil {
				_ = exec.Close()
				t.Fatalf("%s min=%v EvalInterpreted: %v", tc.name, minMode, err)
			}
			if uint64(gotN) != wantRes.Count {
				_ = exec.Close()
				t.Fatalf("%s min=%v count mismatch: got %d want %d", tc.name, minMode, gotN, wantRes.Count)
			}
			if gotN == k && gotCutoff != gotScore[0] {
				_ = exec.Close()
				t.Fatalf("%s min=%v cutoff mismatch: got %d heap[0]=%d", tc.name, minMode, gotCutoff, gotScore[0])
			}
			for i := range gotN {
				if gotIdx[i] != wantIdx[i] || gotScore[i] != wantScore[i] {
					_ = exec.Close()
					t.Fatalf("%s min=%v slot %d mismatch: got (%d,%d) want (%d,%d)",
						tc.name, minMode, i, gotIdx[i], gotScore[i], wantIdx[i], wantScore[i])
				}
			}
			_ = exec.Close()
		}
	}

	f64Cases := []struct {
		name string
		prog *Program
	}{
		{
			name: "f64_bare_col_strview_prefix_or_isnull",
			prog: &Program{
				NumCols: 4,
				Nodes: []Node{
					F64ColRef(3),
					StrView16Cmp(0, StrOpPrefix, 0),
					StrView16Cmp(0, StrOpIsNull, 0),
					Binary(OpOr, 1, 2),
				},
				FilterNode: 3,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkTopKF64,
			},
		},
		{
			name: "f64_expr_strview_prefix_or_isnull",
			prog: &Program{
				NumCols: 4,
				Nodes: []Node{
					F64ColRef(3),
					F64Const(1.5),
					Binary(OpF64Mul, 0, 1),
					F64Const(3.25),
					Binary(OpF64Add, 2, 3),
					StrView16Cmp(0, StrOpPrefix, 0),
					StrView16Cmp(0, StrOpIsNull, 0),
					Binary(OpOr, 5, 6),
				},
				FilterNode: 7,
				ValueNode:  4,
				GroupCol:   -1,
				Sink:       SinkTopKF64,
			},
		},
	}

	for _, tc := range f64Cases {
		for _, minMode := range []bool{false, true} {
			exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{K: k, MinMode: minMode, MorselRows: 16384})
			if err != nil {
				t.Fatalf("%s min=%v NewDynamicTopKExecutor: %v", tc.name, minMode, err)
			}
			gotIdx := make([]int32, k)
			gotScore := make([]float64, k)
			gotN, gotCutoff, err := exec.EvalTopKF64(tc.prog, &baseIn, gotIdx, gotScore)
			if err != nil {
				_ = exec.Close()
				t.Fatalf("%s min=%v EvalTopKF64: %v", tc.name, minMode, err)
			}
			if allocs := testing.AllocsPerRun(5, func() {
				_, _, e := exec.EvalTopKF64(tc.prog, &baseIn, gotIdx, gotScore)
				if e != nil {
					t.Fatal(e)
				}
			}); allocs != 0 && !raceEnabled {
				_ = exec.Close()
				t.Fatalf("%s min=%v expected 0 allocs/op warm, got %v", tc.name, minMode, allocs)
			}

			wantIdx := make([]int32, k)
			wantScore := make([]float64, k)
			refIn := baseIn
			refIn.TopK = k
			refIn.TopKMinMode = minMode
			refIn.OutTopKIdx = wantIdx
			refIn.OutTopKScore = wantScore
			var wantRes EvalResult
			if err := EvalInterpreted(tc.prog, &refIn, &wantRes); err != nil {
				_ = exec.Close()
				t.Fatalf("%s min=%v EvalInterpreted: %v", tc.name, minMode, err)
			}
			if uint64(gotN) != wantRes.Count {
				_ = exec.Close()
				t.Fatalf("%s min=%v count mismatch: got %d want %d", tc.name, minMode, gotN, wantRes.Count)
			}
			if gotN == k && math.Float64bits(gotCutoff) != math.Float64bits(gotScore[0]) {
				_ = exec.Close()
				t.Fatalf("%s min=%v cutoff mismatch: got %v heap[0]=%v", tc.name, minMode, gotCutoff, gotScore[0])
			}
			for i := range gotN {
				if gotIdx[i] != wantIdx[i] || math.Float64bits(gotScore[i]) != math.Float64bits(wantScore[i]) {
					_ = exec.Close()
					t.Fatalf("%s min=%v slot %d mismatch: got (%d,%v) want (%d,%v)",
						tc.name, minMode, i, gotIdx[i], gotScore[i], wantIdx[i], wantScore[i])
				}
			}
			_ = exec.Close()
		}
	}
}

func TestV062ProbeSlotAndBloomInMultiAggGroupHash(t *testing.T) {
	const rows = 512
	const numGroups = 16
	const hCap = 64

	baseIn, _, _ := buildV062StarJoinDataset(rows, numGroups)
	grpCol := make([]int64, rows)
	for r := range rows {
		grpCol[r] = int64((r * 7) % numGroups)
	}
	baseIn.Cols[1] = grpCol

	// 1. SinkMultiAgg with OpColRefFOR + OpBloomProbe + OpHashProbeSlotI64 + OpColRefALP
	pMulti := &Program{
		NumCols: 3,
		Nodes: []Node{
			ColRefFOR(0, 16, 0),    // 0: dim key (nullable)
			BloomProbe(0, 0),       // 1: bloom check
			HashProbeSlotI64(0, 0), // 2: dim payload (NULL on miss!)
			ColRefALP(2, 16, 0),    // 3: ALP metric
			Binary(OpF64Mul, 3, 3), // 4: ALP squared
			Unary(OpI64ToF64, 2),   // 5: payload as f64
			Binary(OpF64Add, 4, 5), // 6: combined f64
		},
		FilterNode: 1,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkMultiAgg,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumI64, ValueNode: 2},
			{Op: AggMinI64, ValueNode: 2},
			{Op: AggMaxI64, ValueNode: 2},
			{Op: AggSumF64, ValueNode: 6},
		},
	}
	vpMulti, err := VerifyIR(pMulti)
	if err != nil {
		t.Fatalf("pMulti VerifyIR: %v", err)
	}
	a64Words, _, nnRaw, err := vpMulti.EmitARM64MultiAgg()
	if err != nil {
		t.Fatalf("EmitARM64MultiAgg: %v", err)
	}
	if len(nnRaw) != 0 {
		t.Fatalf("EmitARM64MultiAgg unexpectedly emitted noNullRaw for OpHashProbeSlotI64")
	}
	var wantMulti EvalResult
	inWantMulti := cloneV062EvalInput(&baseIn)
	if err := EvalInterpreted(pMulti, &inWantMulti, &wantMulti); err != nil {
		t.Fatalf("pMulti EvalInterpreted: %v", err)
	}
	var gotMultiEmu EvalResult
	inGotMulti := cloneV062EvalInput(&baseIn)
	mMulti := newARM64EmuMem(pMulti, &inGotMulti, &gotMultiEmu)
	if err := runARM64EmuMem(a64Words, mMulti); err != nil {
		t.Fatalf("pMulti ARM64 emu: %v", err)
	}
	mMulti.syncResult(&gotMultiEmu)
	assertV062AggResultsEqual(t, "ARM64MultiAgg-emu", pMulti.Aggs, &gotMultiEmu, &wantMulti)

	// 2. SinkGroupMultiAgg with OpColRefFOR + OpBloomProbe + OpHashProbeSlotI64 + OpColRefALP
	pGrp := &Program{
		NumCols: 3,
		Nodes: []Node{
			ColRefFOR(0, 16, 0),    // 0: dim key
			BloomProbe(0, 0),       // 1: bloom check
			HashProbeSlotI64(0, 0), // 2: dim payload
			ColRefALP(2, 16, 0),    // 3: ALP metric
		},
		FilterNode: 1,
		ValueNode:  -1,
		GroupCol:   1,
		MaxGroups:  numGroups,
		Sink:       SinkGroupMultiAgg,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumI64, ValueNode: 2},
			{Op: AggSumF64, ValueNode: 3},
		},
	}
	vpGrp, err := VerifyIR(pGrp)
	if err != nil {
		t.Fatalf("pGrp VerifyIR: %v", err)
	}
	grpWords, _, err := vpGrp.EmitARM64GroupMultiAgg()
	if err != nil {
		t.Fatalf("EmitARM64GroupMultiAgg: %v", err)
	}
	inWantGrp := cloneV062EvalInput(&baseIn)
	inGotGrp := cloneV062EvalInput(&baseIn)
	for ai := range pGrp.Aggs {
		inWantGrp.HashAggVals[ai] = make([]int64, numGroups)
		inWantGrp.HashAggCounts[ai] = make([]uint64, numGroups)
		inGotGrp.HashAggVals[ai] = make([]int64, numGroups)
		inGotGrp.HashAggCounts[ai] = make([]uint64, numGroups)
	}
	var wantGrp, gotGrpEmu EvalResult
	if err := EvalInterpreted(pGrp, &inWantGrp, &wantGrp); err != nil {
		t.Fatalf("pGrp EvalInterpreted: %v", err)
	}
	mGrp := newARM64EmuMem(pGrp, &inGotGrp, &gotGrpEmu)
	if err := runARM64EmuMem(grpWords, mGrp); err != nil {
		t.Fatalf("pGrp ARM64 emu: %v", err)
	}
	mGrp.syncResult(&gotGrpEmu)
	assertV062GroupedEqual(t, "ARM64GroupMultiAgg-emu", pGrp.Aggs, numGroups, &inGotGrp, &inWantGrp)

	// 3. SinkHashGroupMultiAgg with OpColRefFOR + OpBloomProbe + OpHashProbeSlotI64 + OpColRefALP
	pHash := &Program{
		NumCols: 3,
		Nodes: []Node{
			ColRefFOR(0, 16, 0),    // 0: dim key
			BloomProbe(0, 0),       // 1: bloom check
			HashProbeSlotI64(0, 0), // 2: dim payload
			ColRefALP(2, 16, 0),    // 3: ALP metric
		},
		FilterNode: 1,
		ValueNode:  -1,
		GroupCol:   1,
		Sink:       SinkHashGroupMultiAgg,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumI64, ValueNode: 2},
			{Op: AggSumF64, ValueNode: 3},
		},
	}
	vpHash, err := VerifyIR(pHash)
	if err != nil {
		t.Fatalf("pHash VerifyIR: %v", err)
	}
	hashA64Words, _, hashNNRaw, err := vpHash.EmitARM64HashMultiAgg()
	if err != nil {
		t.Fatalf("EmitARM64HashMultiAgg: %v", err)
	}
	if len(hashNNRaw) != 0 {
		t.Fatalf("EmitARM64HashMultiAgg unexpectedly emitted noNullRaw for OpHashProbeSlotI64")
	}
	hashAMD64Code, err := vpHash.EmitAMD64HashMultiAgg()
	if err != nil {
		t.Fatalf("EmitAMD64HashMultiAgg: %v", err)
	}

	makeHashIn := func() EvalInput {
		in := cloneV062EvalInput(&baseIn)
		in.HashKeys = make([]int64, hCap)
		in.HashCounts = make([]uint64, hCap)
		in.HashTouched = make([]uint32, hCap)
		for ai := range pHash.Aggs {
			in.HashAggVals[ai] = make([]int64, hCap)
			in.HashAggCounts[ai] = make([]uint64, hCap)
		}
		return in
	}
	inWantHash := makeHashIn()
	inGotHashA64 := makeHashIn()
	inGotHashX64 := makeHashIn()
	var wantHash, gotHashA64, gotHashX64 EvalResult
	if err := EvalInterpreted(pHash, &inWantHash, &wantHash); err != nil {
		t.Fatalf("pHash EvalInterpreted: %v", err)
	}
	mHashA64 := newARM64EmuMem(pHash, &inGotHashA64, &gotHashA64)
	if err := runARM64EmuMem(hashA64Words, mHashA64); err != nil {
		t.Fatalf("pHash ARM64 emu: %v", err)
	}
	mHashA64.syncResult(&gotHashA64)
	if gotHashA64.HashGroups != wantHash.HashGroups {
		t.Fatalf("ARM64HashMultiAgg HashGroups mismatch: got %d want %d", gotHashA64.HashGroups, wantHash.HashGroups)
	}
	assertV062HashEqual(t, "ARM64HashMultiAgg-emu", pHash.Aggs, &inGotHashA64, &inWantHash)

	mHashX64 := newEmuMem(pHash, &inGotHashX64, &gotHashX64)
	if err := runAMD64Emu(hashAMD64Code, mHashX64); err != nil {
		t.Fatalf("pHash AMD64 emu: %v", err)
	}
	mHashX64.syncResult(&gotHashX64)
	if gotHashX64.HashGroups != wantHash.HashGroups {
		t.Fatalf("AMD64HashMultiAgg HashGroups mismatch: got %d want %d", gotHashX64.HashGroups, wantHash.HashGroups)
	}
	assertV062HashEqual(t, "AMD64HashMultiAgg-emu", pHash.Aggs, &inGotHashX64, &inWantHash)

	// 4. Native CodeCache execution (including ColNoNullMask all-ones) with 0 allocs/op.
	if NativeJITSupported() {
		cache := NewCodeCache(0)
		defer func() { _ = cache.Close() }()
		for _, tc := range []struct {
			name string
			prog *Program
		}{
			{"MultiAgg", pMulti},
			{"GroupMultiAgg", pGrp},
			{"HashMultiAgg", pHash},
		} {
			cp, err := cache.Compile(tc.prog)
			if err != nil {
				t.Fatalf("%s Compile: %v", tc.name, err)
			}
			if !cp.IsNative() {
				cp.Release()
				t.Fatalf("%s expected native JIT, got %s", tc.name, cp.Explain())
			}
			var in EvalInput
			switch tc.prog.Sink {
			case SinkMultiAgg:
				in = cloneV062EvalInput(&baseIn)
			case SinkGroupMultiAgg:
				in = cloneV062EvalInput(&baseIn)
				for ai := range tc.prog.Aggs {
					in.HashAggVals[ai] = make([]int64, numGroups)
					in.HashAggCounts[ai] = make([]uint64, numGroups)
				}
			case SinkHashGroupMultiAgg:
				in = makeHashIn()
			}
			var gotRes EvalResult
			if err := cp.Eval(&in, &gotRes); err != nil {
				cp.Release()
				t.Fatalf("%s native Eval: %v", tc.name, err)
			}
			switch tc.prog.Sink {
			case SinkMultiAgg:
				assertV062AggResultsEqual(t, tc.name+"-native", tc.prog.Aggs, &gotRes, &wantMulti)
			case SinkGroupMultiAgg:
				assertV062GroupedEqual(t, tc.name+"-native", tc.prog.Aggs, numGroups, &in, &inWantGrp)
			case SinkHashGroupMultiAgg:
				assertV062HashEqual(t, tc.name+"-native", tc.prog.Aggs, &in, &inWantHash)
			}
			// Verify ColNoNullMask all-ones still yields exact NULL-skip semantics for OpHashProbeSlotI64 misses!
			var noNullIn EvalInput
			switch tc.prog.Sink {
			case SinkMultiAgg:
				noNullIn = cloneV062EvalInput(&baseIn)
			case SinkGroupMultiAgg:
				noNullIn = cloneV062EvalInput(&baseIn)
				for ai := range tc.prog.Aggs {
					noNullIn.HashAggVals[ai] = make([]int64, numGroups)
					noNullIn.HashAggCounts[ai] = make([]uint64, numGroups)
				}
			case SinkHashGroupMultiAgg:
				noNullIn = makeHashIn()
			}
			noNullIn.ColNulls = [MaxCols][]uint64{}
			noNullIn.ColNoNullMask = ^uint32(0)
			var gotNN, wantNN EvalResult
			wantNNIn := cloneV062EvalInput(&noNullIn)
			if err := EvalInterpreted(tc.prog, &wantNNIn, &wantNN); err != nil {
				cp.Release()
				t.Fatalf("%s noNull EvalInterpreted: %v", tc.name, err)
			}
			if err := cp.Eval(&noNullIn, &gotNN); err != nil {
				cp.Release()
				t.Fatalf("%s noNull native Eval: %v", tc.name, err)
			}
			switch tc.prog.Sink {
			case SinkMultiAgg:
				assertV062AggResultsEqual(t, tc.name+"-native-nonull", tc.prog.Aggs, &gotNN, &wantNN)
			case SinkGroupMultiAgg:
				assertV062GroupedEqual(t, tc.name+"-native-nonull", tc.prog.Aggs, numGroups, &noNullIn, &wantNNIn)
			case SinkHashGroupMultiAgg:
				assertV062HashEqual(t, tc.name+"-native-nonull", tc.prog.Aggs, &noNullIn, &wantNNIn)
			}
			if allocs := testing.AllocsPerRun(10, func() {
				var r EvalResult
				if err := cp.Eval(&in, &r); err != nil {
					t.Fatal(err)
				}
			}); allocs != 0 && !raceEnabled {
				cp.Release()
				t.Fatalf("%s native expected 0 allocs/op, got %v", tc.name, allocs)
			}
			cp.Release()
		}
	}
}

func assertV062AggResultsEqual(t *testing.T, label string, aggs []AggSpec, got, want *EvalResult) {
	t.Helper()
	if got.Count != want.Count {
		t.Fatalf("%s count mismatch: got %d want %d", label, got.Count, want.Count)
	}
	for ai, a := range aggs {
		gr, wr := got.AggResults[ai], want.AggResults[ai]
		if gr.Count != wr.Count {
			t.Fatalf("%s agg=%d count mismatch: got %d want %d", label, ai, gr.Count, wr.Count)
		}
		switch a.Op {
		case AggSumI64:
			if gr.SumI64 != wr.SumI64 {
				t.Fatalf("%s agg=%d sumI64 mismatch: got %d want %d", label, ai, gr.SumI64, wr.SumI64)
			}
		case AggMinI64:
			if gr.MinI64 != wr.MinI64 {
				t.Fatalf("%s agg=%d minI64 mismatch: got %d want %d", label, ai, gr.MinI64, wr.MinI64)
			}
		case AggMaxI64:
			if gr.MaxI64 != wr.MaxI64 {
				t.Fatalf("%s agg=%d maxI64 mismatch: got %d want %d", label, ai, gr.MaxI64, wr.MaxI64)
			}
		case AggSumF64:
			if math.Abs(gr.SumF64-wr.SumF64) > 1e-9 && math.Float64bits(gr.SumF64) != math.Float64bits(wr.SumF64) {
				t.Fatalf("%s agg=%d sumF64 mismatch: got %v want %v", label, ai, gr.SumF64, wr.SumF64)
			}
		}
	}
}

func assertV062GroupedEqual(t *testing.T, label string, aggs []AggSpec, numGroups int, gotIn, wantIn *EvalInput) {
	t.Helper()
	for g := range numGroups {
		for ai, a := range aggs {
			gc, wc := gotIn.HashAggCounts[ai][g], wantIn.HashAggCounts[ai][g]
			gv, wv := gotIn.HashAggVals[ai][g], wantIn.HashAggVals[ai][g]
			if gc != wc {
				t.Fatalf("%s g=%d agg=%d count mismatch: got %d want %d", label, g, ai, gc, wc)
			}
			if a.Op == AggSumF64 {
				gf, wf := math.Float64frombits(uint64(gv)), math.Float64frombits(uint64(wv))
				if math.Abs(gf-wf) > 1e-9 && uint64(gv) != uint64(wv) {
					t.Fatalf("%s g=%d agg=%d sumF64 mismatch: got %v want %v", label, g, ai, gf, wf)
				}
			} else if gv != wv {
				t.Fatalf("%s g=%d agg=%d val mismatch: got %d want %d", label, g, ai, gv, wv)
			}
		}
	}
}

func assertV062HashEqual(t *testing.T, label string, aggs []AggSpec, gotIn, wantIn *EvalInput) {
	t.Helper()
	for slot := range wantIn.HashKeys {
		if gotIn.HashCounts[slot] != wantIn.HashCounts[slot] || (wantIn.HashCounts[slot] > 0 && gotIn.HashKeys[slot] != wantIn.HashKeys[slot]) {
			t.Fatalf("%s slot=%d key/cnt mismatch: got (%d,%d) want (%d,%d)",
				label, slot, gotIn.HashKeys[slot], gotIn.HashCounts[slot], wantIn.HashKeys[slot], wantIn.HashCounts[slot])
		}
		if wantIn.HashCounts[slot] == 0 {
			continue
		}
		for ai, a := range aggs {
			gc, wc := gotIn.HashAggCounts[ai][slot], wantIn.HashAggCounts[ai][slot]
			gv, wv := gotIn.HashAggVals[ai][slot], wantIn.HashAggVals[ai][slot]
			if gc != wc {
				t.Fatalf("%s slot=%d agg=%d count mismatch: got %d want %d", label, slot, ai, gc, wc)
			}
			if a.Op == AggSumF64 {
				gf, wf := math.Float64frombits(uint64(gv)), math.Float64frombits(uint64(wv))
				if math.Abs(gf-wf) > 1e-9 && uint64(gv) != uint64(wv) {
					t.Fatalf("%s slot=%d agg=%d sumF64 mismatch: got %v want %v", label, slot, ai, gf, wf)
				}
			} else if gv != wv {
				t.Fatalf("%s slot=%d agg=%d val mismatch: got %d want %d", label, slot, ai, gv, wv)
			}
		}
	}
}

func TestV062HashVerifierRejectsInvalidProbeSlotPatterns(t *testing.T) {
	// --- AMD64 negative tests ---
	t.Run("AMD64_untrusted_rdx_backward_branch", func(t *testing.T) {
		var a x64Asm
		a.loadDisp32(x64RDX, x64RDI, offBloomBlockMask) // NOT offProbeSlotCap!
		loop := len(a.b)
		a.addImm1(x64R10)
		a.cmpRR(x64R10, x64RDX)
		j := a.jccRel32(x64CondB)
		a.patchRel32(j, loop)
		a.emit(0xC3)
		if err := VerifyAMD64HashCode(a.b); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("expected ErrVerifyRejected for non-ProbeSlotCap RDX, got %v", err)
		}
	})

	t.Run("AMD64_clobbered_rdx_backward_branch", func(t *testing.T) {
		var a x64Asm
		a.loadDisp32(x64RDX, x64RDI, offProbeSlotCap)
		a.movImm64(x64RDX, 999) // clobbers RDX!
		loop := len(a.b)
		a.addImm1(x64R10)
		a.cmpRR(x64R10, x64RDX)
		j := a.jccRel32(x64CondB)
		a.patchRel32(j, loop)
		a.emit(0xC3)
		if err := VerifyAMD64HashCode(a.b); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("expected ErrVerifyRejected for clobbered RDX, got %v", err)
		}
	})

	t.Run("AMD64_too_many_probe_slot_loops", func(t *testing.T) {
		var a x64Asm
		for range 17 {
			a.loadDisp32(x64RDX, x64RDI, offProbeSlotCap)
			loop := len(a.b)
			a.addImm1(x64R10)
			a.cmpRR(x64R10, x64RDX)
			j := a.jccRel32(x64CondB)
			a.patchRel32(j, loop)
		}
		a.emit(0xC3)
		if err := VerifyAMD64HashCode(a.b); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("expected ErrVerifyRejected for 17 probeSlotBacks, got %v", err)
		}
	})

	t.Run("AMD64_untainted_deref_in_probe_slot_loop", func(t *testing.T) {
		var a x64Asm
		a.loadDisp32(x64RDX, x64RDI, offProbeSlotCap)
		a.movImm64(x64R9, 0xdeadbeef) // untainted pointer!
		loop := len(a.b)
		a.loadIdx8(x64RAX, x64R9, x64R11)
		a.addImm1(x64R10)
		a.cmpRR(x64R10, x64RDX)
		j := a.jccRel32(x64CondB)
		a.patchRel32(j, loop)
		a.emit(0xC3)
		if err := VerifyAMD64HashCode(a.b); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("expected ErrVerifyRejected for untainted R9 deref, got %v", err)
		}
	})

	// --- ARM64 negative tests ---
	t.Run("ARM64_untrusted_x4_backward_branch", func(t *testing.T) {
		var a a64Asm
		a.ldrOff(a64TmpB, a64Args, offBloomBlockMask) // NOT offProbeSlotCap!
		loop := a.pos()
		a.addImm(a64TmpC, a64TmpC, 1)
		a.cmp(a64TmpC, a64TmpB)
		a.bCond(a64CondLT, loop-a.pos())
		a.emit(a64RET)
		if err := VerifyARM64HashCode(a.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("expected ErrVerifyRejected for non-ProbeSlotCap X4, got %v", err)
		}
	})

	t.Run("ARM64_clobbered_x4_backward_branch", func(t *testing.T) {
		var a a64Asm
		a.ldrOff(a64TmpB, a64Args, offProbeSlotCap)
		a.movZ(a64TmpB, 999, 0) // clobbers X4!
		loop := a.pos()
		a.addImm(a64TmpC, a64TmpC, 1)
		a.cmp(a64TmpC, a64TmpB)
		a.bCond(a64CondLT, loop-a.pos())
		a.emit(a64RET)
		if err := VerifyARM64HashCode(a.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("expected ErrVerifyRejected for clobbered X4, got %v", err)
		}
	})

	t.Run("ARM64_too_many_probe_slot_loops", func(t *testing.T) {
		var a a64Asm
		for range 17 {
			a.ldrOff(a64TmpB, a64Args, offProbeSlotCap)
			loop := a.pos()
			a.addImm(a64TmpC, a64TmpC, 1)
			a.cmp(a64TmpC, a64TmpB)
			a.bCond(a64CondLT, loop-a.pos())
		}
		a.emit(a64RET)
		if err := VerifyARM64HashCode(a.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("expected ErrVerifyRejected for 17 probeSlotBacks, got %v", err)
		}
	})

	t.Run("ARM64_untainted_deref_in_probe_slot_loop", func(t *testing.T) {
		var a a64Asm
		a.ldrOff(a64TmpB, a64Args, offProbeSlotCap)
		a.movZ(a64TmpA, 0x1234, 0) // untainted pointer!
		loop := a.pos()
		a.ldrIdx8(a64TmpA, a64TmpA, a64Row)
		a.addImm(a64TmpC, a64TmpC, 1)
		a.cmp(a64TmpC, a64TmpB)
		a.bCond(a64CondLT, loop-a.pos())
		a.emit(a64RET)
		if err := VerifyARM64HashCode(a.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("expected ErrVerifyRejected for untainted X3 deref, got %v", err)
		}
	})
}

func BenchmarkV062DynamicTopKI64Filtered50K(b *testing.B) {
	const rows = 50000
	const k = 16
	col0, col2, _, col0Nulls, _, svCol, svArena, svNulls := buildV062TopKFilteredData(rows)
	in := EvalInput{
		RowCount:       rows,
		Cols:           [MaxCols][]int64{0: col0, 2: col2},
		ColNulls:       [MaxCols][]uint64{0: col0Nulls},
		StrViewCols:    [MaxStrViewCols][]StringView16{0: svCol},
		StrViewArenas:  [MaxStrViewCols][]byte{0: svArena},
		StrViewNulls:   [MaxStrViewCols][]uint64{0: svNulls},
		StrViewTargets: [MaxStrViewCols][]byte{0: []byte("eu")},
	}
	b.Run("BareCol", func(b *testing.B) {
		prog := &Program{
			NumCols: 4,
			Nodes: []Node{
				ColRef(0),
				StrView16Cmp(0, StrOpPrefix, 0),
				StrView16Cmp(0, StrOpIsNull, 0),
				Binary(OpOr, 1, 2),
			},
			FilterNode: 3,
			ValueNode:  0,
			GroupCol:   -1,
			Sink:       SinkTopKI64,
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
	})
	b.Run("Arithmetic", func(b *testing.B) {
		prog := &Program{
			NumCols: 4,
			Nodes: []Node{
				ColRef(0),
				ColRef(2),
				Binary(OpMul, 0, 1),
				StrView16Cmp(0, StrOpPrefix, 0),
				StrView16Cmp(0, StrOpIsNull, 0),
				Binary(OpOr, 3, 4),
			},
			FilterNode: 5,
			ValueNode:  2,
			GroupCol:   -1,
			Sink:       SinkTopKI64,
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
	})
}

func BenchmarkV062DynamicTopKF64Filtered50K(b *testing.B) {
	const rows = 50000
	const k = 16
	_, _, f64Col, _, f64Nulls, svCol, svArena, svNulls := buildV062TopKFilteredData(rows)
	in := EvalInput{
		RowCount:       rows,
		F64Cols:        [MaxCols][]float64{3: f64Col},
		ColNulls:       [MaxCols][]uint64{3: f64Nulls},
		StrViewCols:    [MaxStrViewCols][]StringView16{0: svCol},
		StrViewArenas:  [MaxStrViewCols][]byte{0: svArena},
		StrViewNulls:   [MaxStrViewCols][]uint64{0: svNulls},
		StrViewTargets: [MaxStrViewCols][]byte{0: []byte("eu")},
	}
	b.Run("BareCol", func(b *testing.B) {
		prog := &Program{
			NumCols: 4,
			Nodes: []Node{
				F64ColRef(3),
				StrView16Cmp(0, StrOpPrefix, 0),
				StrView16Cmp(0, StrOpIsNull, 0),
				Binary(OpOr, 1, 2),
			},
			FilterNode: 3,
			ValueNode:  0,
			GroupCol:   -1,
			Sink:       SinkTopKF64,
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
	})
	b.Run("Arithmetic", func(b *testing.B) {
		prog := &Program{
			NumCols: 4,
			Nodes: []Node{
				F64ColRef(3),
				F64Const(1.5),
				Binary(OpF64Mul, 0, 1),
				StrView16Cmp(0, StrOpPrefix, 0),
				StrView16Cmp(0, StrOpIsNull, 0),
				Binary(OpOr, 3, 4),
			},
			FilterNode: 5,
			ValueNode:  2,
			GroupCol:   -1,
			Sink:       SinkTopKF64,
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
	})
}
