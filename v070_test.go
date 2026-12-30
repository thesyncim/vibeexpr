package exprjit

import (
	"errors"
	"math"
	"reflect"
	"sort"
	"testing"
)

func TestV070MaxStrViewCols8AndLayout(t *testing.T) {
	if MaxStrViewCols != 8 {
		t.Fatalf("MaxStrViewCols = %d, want 8", MaxStrViewCols)
	}
	rt := reflect.TypeOf(batchArgs{})
	if rt.Size() != batchArgsSize {
		t.Fatalf("batchArgs size %d != batchArgsSize %d", rt.Size(), batchArgsSize)
	}
	for s := uint32(0); s < MaxStrViewCols; s++ {
		if !isBatchArgsPointerOffset(offStrViewColsPtr + s*8) {
			t.Fatalf("StrViewColsPtr[%d] must be pointer", s)
		}
		if !isBatchArgsPointerOffset(offStrViewArenaPtr + s*8) {
			t.Fatalf("StrViewArenaPtr[%d] must be pointer", s)
		}
		if !isBatchArgsPointerOffset(offStrViewNullsPtr + s*8) {
			t.Fatalf("StrViewNullsPtr[%d] must be pointer", s)
		}
		if !isBatchArgsPointerOffset(offStrViewTargetPtr + s*8) {
			t.Fatalf("StrViewTargetPtr[%d] must be pointer", s)
		}
		if isBatchArgsPointerOffset(offStrViewArenaLen + s*8) {
			t.Fatalf("StrViewArenaLen[%d] must be scalar", s)
		}
		if isBatchArgsPointerOffset(offStrViewTargetLen + s*8) {
			t.Fatalf("StrViewTargetLen[%d] must be scalar", s)
		}
		if !isStrViewTargetLenOffset(offStrViewTargetLen + s*8) {
			t.Fatalf("isStrViewTargetLenOffset(%d) = false", offStrViewTargetLen+s*8)
		}
	}

	const rows = 513
	vals := make([]int64, rows)
	fvals := make([]float64, rows)
	grp := make([]int64, rows)
	var svCols [MaxStrViewCols][]StringView16
	var svArenas [MaxStrViewCols][]byte
	var svNulls [MaxStrViewCols][]uint64
	var svTargets [MaxStrViewCols][]byte

	tokens := []string{
		"alpha",
		"BETA_LONG_SEGMENT_VALUE",
		"gamma_01",
		"Delta-Extended-Record-Payload",
		"eps",
		"ZETA_MIXED_CASE_STR",
		"eta_val_12345",
		"theta_final_long_entry_0123456789",
	}
	for s := range MaxStrViewCols {
		var arena StringArena
		col := make([]StringView16, rows)
		nb := make([]uint64, (rows+63)>>6)
		for r := range rows {
			if (r+s)%17 == 0 {
				nb[r>>6] |= 1 << (uint(r) & 63)
				continue
			}
			if (r+s)%3 == 0 {
				col[r] = arena.AppendString(tokens[s])
			} else {
				col[r] = arena.AppendString("other_value_row")
			}
		}
		svCols[s] = col
		svArenas[s] = arena.Bytes()
		svNulls[s] = nb
		svTargets[s] = []byte(tokens[s])
	}
	for r := range rows {
		vals[r] = int64((r*37)%1000) - 200
		fvals[r] = float64(vals[r]) * 0.5
		grp[r] = int64(r % 11)
	}

	// Build Filter combining ALL 8 StrView16 slots (0..7) with OR/AND.
	makeEightColFilter := func(valNode Node, sink SinkKind, gc int, aggs []AggSpec) *Program {
		nodes := []Node{
			valNode,                            // 0
			StrView16Cmp(0, StrOpEq, 0),        // 1
			StrView16Cmp(1, StrOpIEq, 1),       // 2
			StrView16Cmp(2, StrOpPrefix, 2),    // 3
			StrView16Cmp(3, StrOpIPrefix, 3),   // 4
			StrView16Cmp(4, StrOpContains, 4),  // 5
			StrView16Cmp(5, StrOpIContains, 5), // 6
			StrView16Cmp(6, StrOpEq, 6),        // 7
			StrView16Cmp(7, StrOpIContains, 7), // 8
			Binary(OpOr, 1, 2),                 // 9
			Binary(OpOr, 3, 4),                 // 10
			Binary(OpOr, 5, 6),                 // 11
			Binary(OpOr, 7, 8),                 // 12
			Binary(OpOr, 9, 10),                // 13
			Binary(OpOr, 11, 12),               // 14
			Binary(OpOr, 13, 14),               // 15
		}
		valIdx := 0
		if sink == SinkFilterIndices || sink == SinkMultiAgg || sink == SinkHashGroupMultiAgg {
			valIdx = -1
		}
		return &Program{
			NumCols:    3,
			Nodes:      nodes,
			FilterNode: 15,
			ValueNode:  valIdx,
			GroupCol:   gc,
			Sink:       sink,
			Aggs:       aggs,
		}
	}

	baseIn := func() EvalInput {
		return EvalInput{
			RowCount:       rows,
			RowBase:        7,
			Cols:           [MaxCols][]int64{0: vals, 1: grp},
			F64Cols:        [MaxCols][]float64{2: fvals},
			StrViewCols:    svCols,
			StrViewArenas:  svArenas,
			StrViewNulls:   svNulls,
			StrViewTargets: svTargets,
		}
	}

	cache := NewCodeCache(0)
	defer cache.Close()

	// 1. SinkFilterIndices
	pFilt := makeEightColFilter(ColRef(0), SinkFilterIndices, -1, nil)
	vpFilt, err := VerifyIR(pFilt)
	if err != nil {
		t.Fatalf("VerifyIR pFilt: %v", err)
	}
	if vpFilt.StrViewColMask != 0xFF || vpFilt.StrViewTargetMask != 0xFF {
		t.Fatalf("expected masks 0xFF/0xFF, got %#x/%#x", vpFilt.StrViewColMask, vpFilt.StrViewTargetMask)
	}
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
	defer cpFilt.Release()
	inG, inW := baseIn(), baseIn()
	inG.OutIndices = make([]uint32, rows)
	inW.OutIndices = make([]uint32, rows)
	var rG, rW EvalResult
	if err := cpFilt.Eval(&inG, &rG); err != nil {
		t.Fatalf("pFilt Eval: %v", err)
	}
	if err := EvalInterpreted(pFilt, &inW, &rW); err != nil {
		t.Fatalf("pFilt EvalInterpreted: %v", err)
	}
	if rG.Count != rW.Count {
		t.Fatalf("8-col FilterIndices count got %d want %d", rG.Count, rW.Count)
	}
	for i := range int(rW.Count) {
		if inG.OutIndices[i] != inW.OutIndices[i] {
			t.Fatalf("8-col FilterIndices[%d] got %d want %d", i, inG.OutIndices[i], inW.OutIndices[i])
		}
	}

	// 2. SinkMultiAgg & SinkHashGroupMultiAgg
	for _, tc := range []struct {
		name string
		sink SinkKind
		gc   int
	}{
		{"MultiAgg", SinkMultiAgg, -1},
		{"HashGroupMultiAgg", SinkHashGroupMultiAgg, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			aggs := []AggSpec{
				{Op: AggCount, ValueNode: -1},
				{Op: AggSumI64, ValueNode: 0},
			}
			p := makeEightColFilter(ColRef(0), tc.sink, tc.gc, aggs)
			vp, err := VerifyIR(p)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			if tc.sink == SinkMultiAgg {
				if _, _, _, err := vp.EmitARM64MultiAgg(); err != nil {
					t.Fatalf("EmitARM64MultiAgg: %v", err)
				}
				if _, err := vp.EmitAMD64MultiAgg(); err != nil {
					t.Fatalf("EmitAMD64MultiAgg: %v", err)
				}
			} else {
				if _, _, _, err := vp.EmitARM64HashMultiAgg(); err != nil {
					t.Fatalf("EmitARM64HashMultiAgg: %v", err)
				}
				if _, err := vp.EmitAMD64HashMultiAgg(); err != nil {
					t.Fatalf("EmitAMD64HashMultiAgg: %v", err)
				}
			}
			cp, err := cache.Compile(p)
			if err != nil {
				t.Fatalf("Compile: %v", err)
			}
			defer cp.Release()
			gIn, wIn := baseIn(), baseIn()
			if tc.sink == SinkHashGroupMultiAgg {
				const hCap = 64
				gIn.HashKeys = make([]int64, hCap)
				gIn.HashCounts = make([]uint64, hCap)
				wIn.HashKeys = make([]int64, hCap)
				wIn.HashCounts = make([]uint64, hCap)
				for ai := range aggs {
					gIn.HashAggVals[ai] = make([]int64, hCap)
					gIn.HashAggCounts[ai] = make([]uint64, hCap)
					wIn.HashAggVals[ai] = make([]int64, hCap)
					wIn.HashAggCounts[ai] = make([]uint64, hCap)
				}
			}
			var gRes, wRes EvalResult
			if err := cp.Eval(&gIn, &gRes); err != nil {
				t.Fatalf("Eval: %v", err)
			}
			if err := EvalInterpreted(p, &wIn, &wRes); err != nil {
				t.Fatalf("EvalInterpreted: %v", err)
			}
			if gRes.Count != wRes.Count {
				t.Fatalf("count got %d want %d", gRes.Count, wRes.Count)
			}
			if tc.sink == SinkMultiAgg {
				for ai := range aggs {
					if gRes.AggResults[ai].Count != wRes.AggResults[ai].Count || gRes.AggResults[ai].SumI64 != wRes.AggResults[ai].SumI64 {
						t.Fatalf("agg[%d] got %+v want %+v", ai, gRes.AggResults[ai], wRes.AggResults[ai])
					}
				}
			} else {
				if gRes.HashGroups != wRes.HashGroups {
					t.Fatalf("HashGroups got %d want %d", gRes.HashGroups, wRes.HashGroups)
				}
				gMap := map[int64][2]int64{}
				wMap := map[int64][2]int64{}
				for slot := range gIn.HashCounts {
					if gIn.HashCounts[slot] > 0 {
						gMap[gIn.HashKeys[slot]] = [2]int64{int64(gIn.HashAggCounts[0][slot]), gIn.HashAggVals[1][slot]}
					}
					if wIn.HashCounts[slot] > 0 {
						wMap[wIn.HashKeys[slot]] = [2]int64{int64(wIn.HashAggCounts[0][slot]), wIn.HashAggVals[1][slot]}
					}
				}
				if !reflect.DeepEqual(gMap, wMap) {
					t.Fatalf("group agg mismatch: got %v want %v", gMap, wMap)
				}
			}
		})
	}

	// 3. DynamicTopKExecutor I64 + F64 with all 8 StrView16 slots.
	const k = 10
	exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{K: k, MorselRows: 128, Cache: cache})
	if err != nil {
		t.Fatalf("NewDynamicTopKExecutor: %v", err)
	}
	pTopI64 := makeEightColFilter(ColRef(0), SinkTopKI64, -1, nil)
	inTI := baseIn()
	gIdx, gSc := make([]int32, k), make([]int64, k)
	gotN, _, err := exec.EvalTopKI64(pTopI64, &inTI, gIdx, gSc)
	if err != nil {
		t.Fatalf("EvalTopKI64: %v", err)
	}
	wInTI := baseIn()
	wInTI.TopK = k
	wInTI.OutTopKIdx = make([]int32, k)
	wInTI.OutTopKI64Score = make([]int64, k)
	var wResTI EvalResult
	if err := EvalInterpreted(pTopI64, &wInTI, &wResTI); err != nil {
		t.Fatalf("EvalInterpreted TopKI64: %v", err)
	}
	if gotN != int(wResTI.Count) {
		t.Fatalf("TopKI64 count got %d want %d", gotN, wResTI.Count)
	}
	for i := range gotN {
		if gIdx[i] != wInTI.OutTopKIdx[i] || gSc[i] != wInTI.OutTopKI64Score[i] {
			t.Fatalf("TopKI64[%d] got (%d,%d) want (%d,%d)", i, gIdx[i], gSc[i], wInTI.OutTopKIdx[i], wInTI.OutTopKI64Score[i])
		}
	}

	pTopF64 := makeEightColFilter(F64ColRef(2), SinkTopKF64, -1, nil)
	inTF := baseIn()
	gIdxF, gScF := make([]int32, k), make([]float64, k)
	gotNF, _, err := exec.EvalTopKF64(pTopF64, &inTF, gIdxF, gScF)
	if err != nil {
		t.Fatalf("EvalTopKF64: %v", err)
	}
	wInTF := baseIn()
	wInTF.TopK = k
	wInTF.OutTopKIdx = make([]int32, k)
	wInTF.OutTopKScore = make([]float64, k)
	var wResTF EvalResult
	if err := EvalInterpreted(pTopF64, &wInTF, &wResTF); err != nil {
		t.Fatalf("EvalInterpreted TopKF64: %v", err)
	}
	if gotNF != int(wResTF.Count) {
		t.Fatalf("TopKF64 count got %d want %d", gotNF, wResTF.Count)
	}
	for i := range gotNF {
		if gIdxF[i] != wInTF.OutTopKIdx[i] || math.Float64bits(gScF[i]) != math.Float64bits(wInTF.OutTopKScore[i]) {
			t.Fatalf("TopKF64[%d] got (%d,%v) want (%d,%v)", i, gIdxF[i], gScF[i], wInTF.OutTopKIdx[i], wInTF.OutTopKScore[i])
		}
	}
}

func TestV070StrView16StandaloneOpsParity(t *testing.T) {
	if StrOpIEq.String() != "IEq" || StrOpIPrefix.String() != "IPrefix" ||
		StrOpContains.String() != "Contains" || StrOpIContains.String() != "IContains" {
		t.Fatalf("unexpected String() names")
	}

	var arena StringArena
	samples := []string{
		"",
		"a",
		"A",
		"@",
		"[",
		"`",
		"{",
		"\xc1", // 0x80 | 'A' — MUST NOT fold to 0xE1!
		"\xe1",
		"\xda", // 0x80 | 'Z' — MUST NOT fold to 0xFA!
		"\xfa",
		"AbCd",
		"aBcDe",
		"abCdeFgH",
		"AbCdEfGhI",
		"aBcDeFgHiJk",
		"AbCdEfGhIjKl",     // 12 (max inline)
		"aBcDeFgHiJkLm",    // 13 (min arena)
		"0123456789ABCDEF", // 16
		"0123456789abcdefX",
		"prefix_MID_needle_End_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123", // 64
		"prefix_mid_needle_end_0123456789_abcdefghijklmnopqrstuvwxyz_0123",
		"xxAbCdEfGhIjKlMnOpxx",
		"xxxxxxxxxAbCd",
		"zzzzzzzzzzAb",
		"zzzzzzzzzzzA",
		"00000000\xc1\xda\xff",
		"00000000\xe1\xfa\xff",
		"aaaab",
		"aaabaaaab",
		"aaaaaab",
	}
	col := make([]StringView16, len(samples))
	for i, s := range samples {
		col[i] = arena.AppendString(s)
	}
	nulls := []uint64{0b0000_0001_0000_0100_0000_0010}
	targets := [][]byte{
		[]byte(""),
		[]byte("a"),
		[]byte("A"),
		[]byte("@"),
		[]byte("["),
		[]byte("\xc1"),
		[]byte("\xe1"),
		[]byte("abcd"),
		[]byte("cDeF"), // crosses byte 4 (Prefix/Tail boundary)
		[]byte("abcdefgh"),
		[]byte("AbCdEfGhI"), // 9 bytes (> 8)
		[]byte("abcdefghijkl"),
		[]byte("AbCdEfGhIjKlM"), // crosses byte 12 (inline/arena boundary)
		[]byte("jklmnop"),
		[]byte("mid_NEEDLE_end"),
		[]byte("0123456789_abcdef"),
		[]byte("aaab"),
		[]byte("this_needle_is_definitely_longer_than_almost_every_sample_string_in_the_slice"),
	}

	ops := []StrView16Op{StrOpIEq, StrOpIPrefix, StrOpContains, StrOpIContains}
	sinks := []SinkKind{SinkCount, SinkFilterIndices, SinkFilterBitmask}

	for _, op := range ops {
		for _, sink := range sinks {
			q := StrView16Query{Op: op, Sink: sink}
			if err := ValidateStrView16Query(q); err != nil {
				t.Fatalf("ValidateStrView16Query(%s, %d): %v", op, sink, err)
			}
			a64Words, _, err := EmitARM64StrView16(q)
			if err != nil {
				t.Fatalf("EmitARM64StrView16(%s, %d): %v", op, sink, err)
			}
			x64Code, err := EmitAMD64StrView16(q)
			if err != nil {
				t.Fatalf("EmitAMD64StrView16(%s, %d): %v", op, sink, err)
			}
			cp, err := CompileStrView16(q)
			if err != nil {
				t.Fatalf("CompileStrView16(%s, %d): %v", op, sink, err)
			}
			defer cp.Release()

			for _, tgt := range targets {
				for _, withNull := range []bool{false, true} {
					makeIn := func() *StrView16Input {
						in := &StrView16Input{
							RowCount:  len(col),
							RowBase:   19,
							Col:       col,
							Arena:     arena.Bytes(),
							ColNoNull: !withNull,
							Target:    tgt,
						}
						if withNull {
							in.Nulls = nulls
						}
						if sink == SinkFilterIndices {
							in.OutIndices = make([]uint32, len(col))
						} else if sink == SinkFilterBitmask {
							in.OutBitmask = make([]uint64, (len(col)+63)>>6)
						}
						return in
					}
					refIn := makeIn()
					var refRes EvalResult
					if err := EvalStrView16Fallback(q, refIn, &refRes); err != nil {
						t.Fatalf("fallback %s/%d tgt=%q: %v", op, sink, tgt, err)
					}

					// Native compiled kernel
					natIn := makeIn()
					var natRes EvalResult
					if err := cp.Eval(natIn, &natRes); err != nil {
						t.Fatalf("native %s/%d tgt=%q: %v", op, sink, tgt, err)
					}
					checkEqual := func(label string, gotIn *StrView16Input, gotRes EvalResult) {
						if gotRes.Count != refRes.Count {
							t.Fatalf("%s %s/%d null=%v tgt=%q: count got=%d want=%d",
								label, op, sink, withNull, tgt, gotRes.Count, refRes.Count)
						}
						if sink == SinkFilterIndices {
							for i := range int(refRes.Count) {
								if gotIn.OutIndices[i] != refIn.OutIndices[i] {
									t.Fatalf("%s %s/%d null=%v tgt=%q: idx[%d] got=%d want=%d",
										label, op, sink, withNull, tgt, i, gotIn.OutIndices[i], refIn.OutIndices[i])
								}
							}
						} else if sink == SinkFilterBitmask {
							for i := range refIn.OutBitmask {
								if gotIn.OutBitmask[i] != refIn.OutBitmask[i] {
									t.Fatalf("%s %s/%d null=%v tgt=%q: mask[%d] got=%#x want=%#x",
										label, op, sink, withNull, tgt, i, gotIn.OutBitmask[i], refIn.OutBitmask[i])
								}
							}
						}
					}
					checkEqual("native", natIn, natRes)

					// ARM64 emulator
					a64In := makeIn()
					a64Mem := newS16EmuMem(t, a64In)
					emuARM64StrView16(t, a64Words, a64Mem)
					checkEqual("arm64emu", a64In, a64Mem.syncOut(a64In))

					// AMD64 emulator
					x64In := makeIn()
					x64Mem := newS16EmuMem(t, x64In)
					emuAMD64StrView16(t, x64Code, x64Mem)
					checkEqual("amd64emu", x64In, x64Mem.syncOut(x64In))
				}
			}

			// Corrupt OOB arena descriptor must fail closed in fallback + both emulators.
			corrupt := []StringView16{{Len: 20, Prefix: 0x61626364, Tail: 9999}}
			oobTgt := []byte("abcdefghijklmnopqrst")
			oobIn := &StrView16Input{RowCount: 1, Col: corrupt, Arena: []byte("short"), ColNoNull: true, Target: oobTgt}
			var oobRes EvalResult
			if err := EvalStrView16Fallback(q, oobIn, &oobRes); !errors.Is(err, ErrBounds) {
				t.Fatalf("fallback %s/%d expected ErrBounds on corrupt OOB descriptor, got %v", op, sink, err)
			}
			a64OOB := newS16EmuMem(t, oobIn)
			emuARM64StrView16(t, a64Words, a64OOB)
			_ = a64OOB.syncOut(oobIn)
			if a64OOB.oobFlag != 1 {
				t.Fatalf("arm64emu %s/%d expected OOBFlag=1, got %d", op, sink, a64OOB.oobFlag)
			}
			x64OOB := newS16EmuMem(t, oobIn)
			emuAMD64StrView16(t, x64Code, x64OOB)
			_ = x64OOB.syncOut(oobIn)
			if x64OOB.oobFlag != 1 {
				t.Fatalf("amd64emu %s/%d expected OOBFlag=1, got %d", op, sink, x64OOB.oobFlag)
			}
		}
	}
}

func TestV070StrView16ComposableNodeParity(t *testing.T) {
	var arena StringArena
	samples := []string{
		"",
		"a",
		"AbCd",
		"aBcDeFgHiJkL",
		"AbCdEfGhIjKlMnOpQr",
		"prefix_MID_needle_End_0123456789",
		"\xc1bcd",
		"\xe1bcd",
		"zzzzzzzzzzzzz",
	}
	const rows = 257
	col := make([]StringView16, rows)
	nulls := make([]uint64, (rows+63)>>6)
	vals := make([]int64, rows)
	grp := make([]int64, rows)
	for r := range rows {
		vals[r] = int64(r*13 - 500)
		grp[r] = int64(r % 7)
		if r%13 == 0 {
			nulls[r>>6] |= 1 << (uint(r) & 63)
			continue
		}
		if r == rows-1 {
			// Inject corrupt OOB descriptor to verify fail-closed NULL parity.
			col[r] = StringView16{Len: 20, Prefix: 0x41424344, Tail: 1 << 40}
			continue
		}
		col[r] = arena.AppendString(samples[r%len(samples)])
	}

	targets := [][]byte{
		[]byte(""),
		[]byte("abcd"),
		[]byte("cDeF"),
		[]byte("abcdefghijklm"),
		[]byte("mid_needle"),
		[]byte("\xc1bcd"),
	}
	ops := []StrView16Op{StrOpIEq, StrOpIPrefix, StrOpContains, StrOpIContains}

	cache := NewCodeCache(0)
	defer cache.Close()

	for _, op := range ops {
		for _, tgt := range targets {
			for _, sink := range []SinkKind{SinkFilterIndices, SinkMultiAgg, SinkHashGroupMultiAgg} {
				gc := -1
				var aggs []AggSpec
				nodes := []Node{
					StrView16Cmp(0, op, 0),
				}
				filtNode := 0
				if sink != SinkFilterIndices {
					nodes = []Node{
						ColRef(0),
						StrView16Cmp(0, op, 0),
						Unary(OpNot, 1),
						Binary(OpOr, 1, 2), // NULL stays NULL under 3VL!
					}
					filtNode = 1
					aggs = []AggSpec{
						{Op: AggCount, ValueNode: -1},
						{Op: AggSumI64, ValueNode: 0},
					}
					if sink == SinkHashGroupMultiAgg {
						gc = 1
					}
				}
				p := &Program{
					NumCols:    2,
					Nodes:      nodes,
					FilterNode: filtNode,
					ValueNode:  -1,
					GroupCol:   gc,
					Sink:       sink,
					Aggs:       aggs,
				}
				vp, err := VerifyIR(p)
				if err != nil {
					t.Fatalf("VerifyIR op=%s sink=%d: %v", op, sink, err)
				}
				var x64Code []byte
				switch sink {
				case SinkFilterIndices:
					if _, _, err := vp.EmitARM64(); err != nil {
						t.Fatalf("EmitARM64 op=%s sink=%d tgt=%q: %v", op, sink, tgt, err)
					}
					var err error
					if x64Code, err = vp.EmitAMD64(); err != nil {
						t.Fatalf("EmitAMD64 op=%s sink=%d tgt=%q: %v", op, sink, tgt, err)
					}
				case SinkMultiAgg:
					if _, _, _, err := vp.EmitARM64MultiAgg(); err != nil {
						t.Fatalf("EmitARM64MultiAgg op=%s sink=%d tgt=%q: %v", op, sink, tgt, err)
					}
					var err error
					if x64Code, err = vp.EmitAMD64MultiAgg(); err != nil {
						t.Fatalf("EmitAMD64MultiAgg op=%s sink=%d tgt=%q: %v", op, sink, tgt, err)
					}
				case SinkHashGroupMultiAgg:
					if _, _, _, err := vp.EmitARM64HashMultiAgg(); err != nil {
						t.Fatalf("EmitARM64HashMultiAgg op=%s sink=%d tgt=%q: %v", op, sink, tgt, err)
					}
					var err error
					if x64Code, err = vp.EmitAMD64HashMultiAgg(); err != nil {
						t.Fatalf("EmitAMD64HashMultiAgg op=%s sink=%d tgt=%q: %v", op, sink, tgt, err)
					}
				}
				cp, err := cache.Compile(p)
				if err != nil {
					t.Fatalf("Compile op=%s sink=%d: %v", op, sink, err)
				}
				makeIn := func() EvalInput {
					in := EvalInput{
						RowCount:       rows,
						RowBase:        5,
						Cols:           [MaxCols][]int64{0: vals, 1: grp},
						StrViewCols:    [MaxStrViewCols][]StringView16{0: col},
						StrViewArenas:  [MaxStrViewCols][]byte{0: arena.Bytes()},
						StrViewNulls:   [MaxStrViewCols][]uint64{0: nulls},
						StrViewTargets: [MaxStrViewCols][]byte{0: tgt},
					}
					if sink == SinkFilterIndices {
						in.OutIndices = make([]uint32, rows)
					} else if sink == SinkHashGroupMultiAgg {
						const hCap = 32
						in.HashKeys = make([]int64, hCap)
						in.HashCounts = make([]uint64, hCap)
						for ai := range aggs {
							in.HashAggVals[ai] = make([]int64, hCap)
							in.HashAggCounts[ai] = make([]uint64, hCap)
						}
					}
					return in
				}
				gIn, wIn := makeIn(), makeIn()
				var gRes, wRes EvalResult
				if err := cp.Eval(&gIn, &gRes); err != nil {
					cp.Release()
					t.Fatalf("Eval op=%s sink=%d tgt=%q: %v", op, sink, tgt, err)
				}
				if err := EvalInterpreted(p, &wIn, &wRes); err != nil {
					cp.Release()
					t.Fatalf("EvalInterpreted op=%s sink=%d tgt=%q: %v", op, sink, tgt, err)
				}
				cp.Release()

				if gRes.Count != wRes.Count {
					t.Fatalf("op=%s sink=%d tgt=%q count got %d want %d", op, sink, tgt, gRes.Count, wRes.Count)
				}
				if sink == SinkFilterIndices {
					for i := range int(wRes.Count) {
						if gIn.OutIndices[i] != wIn.OutIndices[i] {
							t.Fatalf("op=%s tgt=%q idx[%d] got %d want %d", op, tgt, i, gIn.OutIndices[i], wIn.OutIndices[i])
						}
					}
				} else if sink == SinkMultiAgg {
					for ai := range aggs {
						if gRes.AggResults[ai].Count != wRes.AggResults[ai].Count || gRes.AggResults[ai].SumI64 != wRes.AggResults[ai].SumI64 {
							t.Fatalf("op=%s tgt=%q agg[%d] got %+v want %+v", op, tgt, ai, gRes.AggResults[ai], wRes.AggResults[ai])
						}
					}
				} else {
					if gRes.HashGroups != wRes.HashGroups {
						t.Fatalf("op=%s tgt=%q HashGroups got %d want %d", op, tgt, gRes.HashGroups, wRes.HashGroups)
					}
				}

				// Cross-arch AMD64 emulator parity for composable OpStrView16Cmp.
				xIn := makeIn()
				var xRes EvalResult
				xMem := newEmuMem(p, &xIn, &xRes)
				if err := runAMD64Emu(x64Code, xMem); err != nil {
					t.Fatalf("runAMD64Emu op=%s sink=%d tgt=%q: %v", op, sink, tgt, err)
				}
				xMem.syncResult(&xRes)
				if xRes.Count != wRes.Count {
					t.Fatalf("amd64emu op=%s sink=%d tgt=%q count got %d want %d", op, sink, tgt, xRes.Count, wRes.Count)
				}
				if sink == SinkFilterIndices {
					for i := range int(wRes.Count) {
						if xIn.OutIndices[i] != wIn.OutIndices[i] {
							t.Fatalf("amd64emu op=%s tgt=%q idx[%d] got %d want %d", op, tgt, i, xIn.OutIndices[i], wIn.OutIndices[i])
						}
					}
				} else if sink == SinkMultiAgg {
					for ai := range aggs {
						if xRes.AggResults[ai].Count != wRes.AggResults[ai].Count || xRes.AggResults[ai].SumI64 != wRes.AggResults[ai].SumI64 {
							t.Fatalf("amd64emu op=%s tgt=%q agg[%d] got %+v want %+v", op, tgt, ai, xRes.AggResults[ai], wRes.AggResults[ai])
						}
					}
				} else {
					if xRes.HashGroups != wRes.HashGroups {
						t.Fatalf("amd64emu op=%s tgt=%q HashGroups got %d want %d", op, tgt, xRes.HashGroups, wRes.HashGroups)
					}
				}
			}
		}
	}
}

func TestV070DynamicTopKNullableAndTieBreak(t *testing.T) {
	type rowItem struct {
		rowID  int32
		scoreI int64
		scoreF float64
		isNull bool
	}

	checkI64Case := func(t *testing.T, name string, k int, minMode, nullsFirst, useTB, withFilter bool, vals, sec []int64, nulls []uint64, zms []ZoneMap) {
		t.Helper()
		t.Run(name, func(t *testing.T) {
			var tb func(a, b int32) int
			if useTB {
				tb = func(a, b int32) int {
					if sec[a] < sec[b] {
						return -1
					}
					if sec[a] > sec[b] {
						return 1
					}
					return 0
				}
			}
			prog := &Program{
				NumCols:    2,
				Nodes:      []Node{ColRef(0)},
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkTopKI64,
			}
			if withFilter {
				prog = &Program{
					NumCols:    2,
					Nodes:      []Node{ColRef(0), ColRef(1), ConstI64(0), Binary(OpGe, 1, 2)},
					FilterNode: 3,
					ValueNode:  0,
					GroupCol:   -1,
					Sink:       SinkTopKI64,
				}
			}
			in := EvalInput{
				RowCount: len(vals),
				Cols:     [MaxCols][]int64{0: vals, 1: sec},
				ColNulls: [MaxCols][]uint64{0: nulls},
			}
			exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{
				K:          k,
				MinMode:    minMode,
				NullsFirst: nullsFirst,
				TieBreak:   tb,
				MorselRows: 64,
				ZoneMaps:   zms,
			})
			if err != nil {
				t.Fatalf("NewDynamicTopKExecutor: %v", err)
			}
			defer exec.Close()

			outIdx := make([]int32, k)
			outScore := make([]int64, k)
			gotN, _, err := exec.EvalTopKI64(prog, &in, outIdx, outScore)
			if err != nil {
				t.Fatalf("EvalTopKI64: %v", err)
			}

			// Reference sort.
			var items []rowItem
			for r := range len(vals) {
				if withFilter && sec[r] < 0 {
					continue
				}
				isNull := len(nulls) > 0 && (nulls[r>>6]&(1<<(uint(r)&63))) != 0
				items = append(items, rowItem{rowID: int32(r), scoreI: vals[r], isNull: isNull})
			}
			sort.Slice(items, func(i, j int) bool {
				return rankBetterI64(items[i].rowID, items[i].scoreI, items[i].isNull,
					items[j].rowID, items[j].scoreI, items[j].isNull, minMode, nullsFirst, tb)
			})
			if len(items) > k {
				items = items[:k]
			}
			if gotN != len(items) {
				t.Fatalf("count got %d want %d", gotN, len(items))
			}

			gotItems := make([]rowItem, gotN)
			for i := range gotN {
				rid := outIdx[i]
				isNull := len(nulls) > 0 && (nulls[rid>>6]&(1<<(uint(rid)&63))) != 0
				gotItems[i] = rowItem{rowID: rid, scoreI: outScore[i], isNull: isNull}
			}
			sort.Slice(gotItems, func(i, j int) bool {
				return rankBetterI64(gotItems[i].rowID, gotItems[i].scoreI, gotItems[i].isNull,
					gotItems[j].rowID, gotItems[j].scoreI, gotItems[j].isNull, minMode, nullsFirst, tb)
			})
			for i := range gotN {
				if gotItems[i].rowID != items[i].rowID || gotItems[i].isNull != items[i].isNull {
					t.Fatalf("rank[%d] got=%+v want=%+v", i, gotItems[i], items[i])
				}
				if !items[i].isNull && gotItems[i].scoreI != items[i].scoreI {
					t.Fatalf("rank[%d] score got=%d want=%d", i, gotItems[i].scoreI, items[i].scoreI)
				}
			}

			// Verify 0 B/op, 0 allocs/op on warm runs (skip under -race).
			if !raceEnabled {
				allocs := testing.AllocsPerRun(5, func() {
					_, _, _ = exec.EvalTopKI64(prog, &in, outIdx, outScore)
				})
				if allocs != 0 {
					t.Fatalf("warm allocs = %v, want 0", allocs)
				}
			}
		})
	}

	const n = 300
	vals := make([]int64, n)
	sec := make([]int64, n)
	fvals := make([]float64, n)
	partialNulls := make([]uint64, (n+63)>>6)
	fewNonNulls := make([]uint64, (n+63)>>6)
	allNulls := make([]uint64, (n+63)>>6)
	for r := range n {
		vals[r] = int64((r % 3) * 100) // heavy ties
		sec[r] = int64((r * 17 % 50) - 10)
		fvals[r] = float64(vals[r]) * 0.5
		if r%5 == 0 {
			partialNulls[r>>6] |= 1 << (uint(r) & 63)
		}
		allNulls[r>>6] |= 1 << (uint(r) & 63)
		if r != 10 && r != 150 && r != 250 {
			fewNonNulls[r>>6] |= 1 << (uint(r) & 63)
		}
	}

	// Per-morsel ZoneMaps where morsel 4 has Max == 200 (exact tie with cutoff!) and
	// contains a winning TieBreak row!
	tieVals := make([]int64, 320)
	tieSec := make([]int64, 320)
	for r := range 320 {
		tieVals[r] = 200
		tieSec[r] = int64(1000 - r) // later morsels have BETTER secondary key!
	}
	zms := make([]ZoneMap, 5)
	for m := range 5 {
		zms[m] = ZoneMap{Cols: []ColRange{{Min: 200, Max: 200}}}
	}

	for _, minMode := range []bool{false, true} {
		for _, nullsFirst := range []bool{false, true} {
			for _, useTB := range []bool{false, true} {
				for _, withFilter := range []bool{false, true} {
					tag := "DESC"
					if minMode {
						tag = "ASC"
					}
					if nullsFirst {
						tag += "_NF"
					} else {
						tag += "_NL"
					}
					if useTB {
						tag += "_TB"
					}
					if withFilter {
						tag += "_Filt"
					}
					checkI64Case(t, "I64_partial_"+tag, 12, minMode, nullsFirst, useTB, withFilter, vals, sec, partialNulls, nil)
					checkI64Case(t, "I64_fewNN_"+tag, 12, minMode, nullsFirst, useTB, withFilter, vals, sec, fewNonNulls, nil)
					checkI64Case(t, "I64_allNull_"+tag, 12, minMode, nullsFirst, useTB, withFilter, vals, sec, allNulls, nil)
				}
			}
		}
	}

	// ZoneMap tie-block must NOT be skipped when TieBreak != nil.
	checkI64Case(t, "I64_zonemap_tie_DESC", 8, false, false, true, false, tieVals, tieSec, nil, zms)
	checkI64Case(t, "I64_zonemap_tie_ASC", 8, true, false, true, false, tieVals, tieSec, nil, zms)
	// ZoneMap must be disabled when NullsFirst == true (later morsel has NULL row!).
	nfVals := make([]int64, 320)
	nfSec := make([]int64, 320)
	nfNulls := make([]uint64, (320+63)>>6)
	for r := range 320 {
		nfVals[r] = 500
		nfSec[r] = int64(r)
	}
	nfNulls[250>>6] |= 1 << (uint(250) & 63)
	nfZMs := make([]ZoneMap, 5)
	for m := range 5 {
		nfZMs[m] = ZoneMap{Cols: []ColRange{{Min: 1, Max: 10}}} // would skip if NullsFirst didn't disable ZoneMap!
	}
	checkI64Case(t, "I64_zonemap_disabled_NF", 4, false, true, false, false, nfVals, nfSec, nfNulls, nfZMs)

	// F64 parity across DESC/ASC, NullsFirst/Last, TieBreak, Filter, partial/few/all NULL.
	for _, minMode := range []bool{false, true} {
		for _, nullsFirst := range []bool{false, true} {
			for _, useTB := range []bool{false, true} {
				for _, tc := range []struct {
					name  string
					nulls []uint64
				}{
					{"partial", partialNulls},
					{"fewNN", fewNonNulls},
					{"allNull", allNulls},
				} {
					t.Run("F64_"+tc.name, func(t *testing.T) {
						var tb func(a, b int32) int
						if useTB {
							tb = func(a, b int32) int {
								if sec[a] < sec[b] {
									return -1
								}
								if sec[a] > sec[b] {
									return 1
								}
								return 0
							}
						}
						prog := &Program{
							NumCols:    2,
							Nodes:      []Node{F64ColRef(0), ColRef(1), ConstI64(0), Binary(OpGe, 1, 2)},
							FilterNode: 3,
							ValueNode:  0,
							GroupCol:   -1,
							Sink:       SinkTopKF64,
						}
						const k = 12
						in := EvalInput{
							RowCount: n,
							F64Cols:  [MaxCols][]float64{0: fvals},
							Cols:     [MaxCols][]int64{1: sec},
							ColNulls: [MaxCols][]uint64{0: tc.nulls},
						}
						exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{
							K:          k,
							MinMode:    minMode,
							NullsFirst: nullsFirst,
							TieBreak:   tb,
							MorselRows: 64,
						})
						if err != nil {
							t.Fatalf("NewDynamicTopKExecutor: %v", err)
						}
						defer exec.Close()
						outIdx := make([]int32, k)
						outScore := make([]float64, k)
						gotN, _, err := exec.EvalTopKF64(prog, &in, outIdx, outScore)
						if err != nil {
							t.Fatalf("EvalTopKF64: %v", err)
						}
						var want []rowItem
						for r := range n {
							if sec[r] < 0 {
								continue
							}
							isNull := (tc.nulls[r>>6] & (1 << (uint(r) & 63))) != 0
							want = append(want, rowItem{rowID: int32(r), scoreF: fvals[r], isNull: isNull})
						}
						sort.Slice(want, func(i, j int) bool {
							return rankBetterF64(want[i].rowID, want[i].scoreF, want[i].isNull,
								want[j].rowID, want[j].scoreF, want[j].isNull, minMode, nullsFirst, tb)
						})
						if len(want) > k {
							want = want[:k]
						}
						if gotN != len(want) {
							t.Fatalf("count got %d want %d", gotN, len(want))
						}
						got := make([]rowItem, gotN)
						for i := range gotN {
							rid := outIdx[i]
							isNull := (tc.nulls[rid>>6] & (1 << (uint(rid) & 63))) != 0
							got[i] = rowItem{rowID: rid, scoreF: outScore[i], isNull: isNull}
						}
						sort.Slice(got, func(i, j int) bool {
							return rankBetterF64(got[i].rowID, got[i].scoreF, got[i].isNull,
								got[j].rowID, got[j].scoreF, got[j].isNull, minMode, nullsFirst, tb)
						})
						for i := range gotN {
							if got[i].rowID != want[i].rowID || got[i].isNull != want[i].isNull {
								t.Fatalf("rank[%d] got=%+v want=%+v", i, got[i], want[i])
							}
						}
					})
				}
			}
		}
	}
}

func TestV070VerifierRejectsForgedContainsBounds(t *testing.T) {
	t.Run("ARM64_untrusted_mul_bound", func(t *testing.T) {
		var a a64Asm
		a.ldrOff(a64TmpB, a64Args, offBloomBlockMask)
		a.mul(a64TmpB, a64TmpA, a64TmpB) // NOT from offStrViewTargetLen!
		loop := a.pos()
		a.movZ(a64TmpA, 0, 0)
		a.addImm(a64TmpC, a64TmpC, 1)
		a.cmp(a64TmpC, a64TmpB)
		a.bCond(a64CondLT, loop-a.pos())
		a.emit(a64RET)
		if err := VerifyARM64Code(a.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyARM64Code expected reject, got %v", err)
		}
		if err := VerifyARM64HashCode(a.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyARM64HashCode expected reject, got %v", err)
		}
	})

	t.Run("ARM64_clobbered_x4_in_bound_loop", func(t *testing.T) {
		var a a64Asm
		a.ldrOff(a64TmpB, a64Args, offStrViewTargetLen)
		a.mul(a64TmpB, a64TmpA, a64TmpB)
		loop := a.pos()
		a.movZ(a64TmpB, 99, 0) // clobbers X4 inside loop!
		a.addImm(a64TmpC, a64TmpC, 1)
		a.cmp(a64TmpC, a64TmpB)
		a.bCond(a64CondLT, loop-a.pos())
		a.emit(a64RET)
		if err := VerifyARM64Code(a.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyARM64Code expected reject, got %v", err)
		}
		if err := VerifyARM64HashCode(a.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyARM64HashCode expected reject, got %v", err)
		}
	})

	t.Run("AMD64_untrusted_imul_bound", func(t *testing.T) {
		var a x64Asm
		a.loadDisp32(x64RDX, x64RDI, offBloomBlockMask)
		a.imulRR(x64RDX, x64RAX) // NOT from offStrViewTargetLen!
		loop := len(a.b)
		a.addImm1(x64R10)
		a.cmpRR(x64R10, x64RDX)
		j := a.jccRel32(x64CondB)
		a.patchRel32(j, loop)
		a.emit(0xC3)
		if err := VerifyAMD64Code(a.b); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyAMD64Code expected reject, got %v", err)
		}
		if err := VerifyAMD64HashCode(a.b); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyAMD64HashCode expected reject, got %v", err)
		}
	})

	t.Run("AMD64_clobbered_rdx_in_bound_loop", func(t *testing.T) {
		var a x64Asm
		a.loadDisp32(x64RDX, x64RDI, offStrViewTargetLen)
		a.imulRR(x64RDX, x64RAX)
		loop := len(a.b)
		a.movImm64(x64RDX, 99) // clobbers RDX inside loop!
		a.addImm1(x64R10)
		a.cmpRR(x64R10, x64RDX)
		j := a.jccRel32(x64CondB)
		a.patchRel32(j, loop)
		a.emit(0xC3)
		if err := VerifyAMD64Code(a.b); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyAMD64Code expected reject, got %v", err)
		}
		if err := VerifyAMD64HashCode(a.b); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyAMD64HashCode expected reject, got %v", err)
		}
	})

	t.Run("StrView16_mul_ptr_leak_rejected", func(t *testing.T) {
		var a64 a64Asm
		a64.ldrOff(3, a64Args, offStr16ColPtr)
		a64.mul(3, 3, 4)
		a64.strOff(3, a64Args, offStr16OutCount)
		a64.emit(a64RET)
		if err := VerifyARM64StrView16Code(a64.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyARM64StrView16Code expected reject on ptr MUL leak, got %v", err)
		}

		var x64 x64Asm
		x64.loadDisp32(x64RAX, x64RDI, offStr16ColPtr)
		x64.imulRR(x64RAX, x64RCX)
		x64.storeDisp32(x64RDI, x64RAX, offStr16OutCount)
		x64.emit(0xC3)
		if err := VerifyAMD64StrView16Code(x64.b); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyAMD64StrView16Code expected reject on ptr IMUL leak, got %v", err)
		}
	})
}

func BenchmarkV070StrView16Ops(b *testing.B) {
	const rows = 16384
	var arena StringArena
	col := make([]StringView16, rows)
	samples := []string{
		"Alpha_Value",
		"alpha_value",
		"PRE_mid_needle_post_12345",
		"pre_MID_NEEDLE_POST_12345",
		"non_matching_entry_payload",
	}
	for r := range rows {
		col[r] = arena.AppendString(samples[r%len(samples)])
	}
	for _, tc := range []struct {
		name string
		op   StrView16Op
		tgt  []byte
	}{
		{"IEq_inline", StrOpIEq, []byte("ALPHA_VALUE")},
		{"IPrefix_arena", StrOpIPrefix, []byte("pre_mid_needle")},
		{"Contains_arena", StrOpContains, []byte("mid_needle")},
		{"IContains_arena", StrOpIContains, []byte("MID_NEEDLE")},
	} {
		b.Run(tc.name, func(b *testing.B) {
			cp, err := CompileStrView16(StrView16Query{Op: tc.op, Sink: SinkCount})
			if err != nil {
				b.Fatalf("CompileStrView16: %v", err)
			}
			defer cp.Release()
			in := &StrView16Input{RowCount: rows, Col: col, Arena: arena.Bytes(), ColNoNull: true, Target: tc.tgt}
			var res EvalResult
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				if err := cp.Eval(in, &res); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkV070StrView16EightCols(b *testing.B) {
	const rows = 16384
	var svCols [MaxStrViewCols][]StringView16
	var svArenas [MaxStrViewCols][]byte
	var svTargets [MaxStrViewCols][]byte
	tokens := []string{"tok0", "tok1_long_segment", "tok2", "tok3_long_segment", "tok4", "tok5_long_segment", "tok6", "tok7_long_segment"}
	for s := range MaxStrViewCols {
		var arena StringArena
		col := make([]StringView16, rows)
		for r := range rows {
			if r%32 == s {
				col[r] = arena.AppendString(tokens[s])
			} else {
				col[r] = arena.AppendString("other_entry")
			}
		}
		svCols[s] = col
		svArenas[s] = arena.Bytes()
		svTargets[s] = []byte(tokens[s])
	}
	prog := &Program{
		NumCols: 0,
		Nodes: []Node{
			StrView16Cmp(0, StrOpEq, 0),
			StrView16Cmp(1, StrOpIEq, 1),
			StrView16Cmp(2, StrOpPrefix, 2),
			StrView16Cmp(3, StrOpIPrefix, 3),
			StrView16Cmp(4, StrOpContains, 4),
			StrView16Cmp(5, StrOpIContains, 5),
			StrView16Cmp(6, StrOpEq, 6),
			StrView16Cmp(7, StrOpIContains, 7),
			Binary(OpOr, 0, 1),
			Binary(OpOr, 2, 3),
			Binary(OpOr, 4, 5),
			Binary(OpOr, 6, 7),
			Binary(OpOr, 8, 9),
			Binary(OpOr, 10, 11),
			Binary(OpOr, 12, 13),
		},
		FilterNode: 14,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
	}
	cache := NewCodeCache(0)
	defer cache.Close()
	cp, err := cache.Compile(prog)
	if err != nil {
		b.Fatalf("Compile: %v", err)
	}
	defer cp.Release()
	in := &EvalInput{
		RowCount:       rows,
		StrViewCols:    svCols,
		StrViewArenas:  svArenas,
		StrViewTargets: svTargets,
	}
	var res EvalResult
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if err := cp.Eval(in, &res); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkV070DynamicTopK(b *testing.B) {
	const rows = 50000
	const k = 16
	col := make([]int64, rows)
	sec := make([]int64, rows)
	nulls := make([]uint64, (rows+63)>>6)
	for r := range rows {
		col[r] = int64((r * 2654435761) % 5000)
		sec[r] = int64(r % 997)
		if r%25 == 0 {
			nulls[r>>6] |= 1 << (uint(r) & 63)
		}
	}
	prog := &Program{NumCols: 2, Nodes: []Node{ColRef(0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkTopKI64}
	tb := func(a, b int32) int {
		if sec[a] < sec[b] {
			return -1
		}
		if sec[a] > sec[b] {
			return 1
		}
		return 0
	}
	for _, tc := range []struct {
		name  string
		cfg   DynamicTopKConfig
		nulls []uint64
	}{
		{"I64_1key_nonull", DynamicTopKConfig{K: k, MorselRows: 16384}, nil},
		{"I64_tiebreak", DynamicTopKConfig{K: k, MorselRows: 16384, TieBreak: tb}, nil},
		{"I64_nullable_NullsLast", DynamicTopKConfig{K: k, MorselRows: 16384, NullsFirst: false}, nulls},
		{"I64_nullable_NullsFirst", DynamicTopKConfig{K: k, MorselRows: 16384, NullsFirst: true}, nulls},
	} {
		b.Run(tc.name, func(b *testing.B) {
			exec, err := NewDynamicTopKExecutor(tc.cfg)
			if err != nil {
				b.Fatalf("NewDynamicTopKExecutor: %v", err)
			}
			defer exec.Close()
			in := &EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: col, 1: sec}, ColNulls: [MaxCols][]uint64{0: tc.nulls}}
			outIdx := make([]int32, k)
			outScore := make([]int64, k)
			// Warm up cache.
			if _, _, err := exec.EvalTopKI64(prog, in, outIdx, outScore); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			b.ResetTimer()
			for range b.N {
				if _, _, err := exec.EvalTopKI64(prog, in, outIdx, outScore); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
