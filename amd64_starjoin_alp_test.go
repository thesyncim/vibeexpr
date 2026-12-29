package exprjit

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

var starJoinRowCounts = []int{0, 1, 2, 3, 7, 64, 65, 1025}

func assertStarJoinParityAMD64(t *testing.T, label string, vp *VerifiedProgram, code []byte, in *EvalInput, fastSum bool) {
	t.Helper()
	if err := VerifyAMD64Code(code); err != nil {
		t.Fatalf("%s: VerifyAMD64Code failed: %v", label, err)
	}

	p := &vp.Program
	inGo := cloneStarJoinInput(in, p)
	var resGo EvalResult
	if err := EvalInterpreted(p, &inGo, &resGo); err != nil {
		t.Fatalf("%s: EvalInterpreted failed: %v", label, err)
	}

	inEmu := cloneStarJoinInput(in, p)
	var resEmu EvalResult
	m := newEmuMem(p, &inEmu, &resEmu)
	if err := runAMD64Emu(code, m); err != nil {
		t.Fatalf("%s: runAMD64Emu failed: %v", label, err)
	}
	m.syncResult(&resEmu)

	if resEmu.Count != resGo.Count {
		t.Fatalf("%s: Count mismatch: emu=%d interp=%d", label, resEmu.Count, resGo.Count)
	}
	switch p.Sink {
	case SinkSumI64:
		if resEmu.Sum != resGo.Sum {
			t.Fatalf("%s: Sum mismatch: emu=%d interp=%d", label, resEmu.Sum, resGo.Sum)
		}
	case SinkMinMaxSumCount:
		if resEmu.Sum != resGo.Sum || resEmu.HasMin != resGo.HasMin || resEmu.Min != resGo.Min || resEmu.Max != resGo.Max {
			t.Fatalf("%s: MinMaxSumCount mismatch: emu={sum:%d min:%d max:%d has:%v} interp={sum:%d min:%d max:%d has:%v}",
				label, resEmu.Sum, resEmu.Min, resEmu.Max, resEmu.HasMin,
				resGo.Sum, resGo.Min, resGo.Max, resGo.HasMin)
		}
	case SinkFilterIndices:
		if !slices.Equal(inEmu.OutIndices[:resEmu.Count], inGo.OutIndices[:resGo.Count]) {
			t.Fatalf("%s: OutIndices mismatch: emu=%v interp=%v", label, inEmu.OutIndices[:resEmu.Count], inGo.OutIndices[:resGo.Count])
		}
	case SinkFilterBitmask:
		words := (in.RowCount + 63) >> 6
		if !slices.Equal(inEmu.OutBitmask[:words], inGo.OutBitmask[:words]) {
			t.Fatalf("%s: OutBitmask mismatch", label)
		}
	case SinkSumF64:
		if fastSum && !math.IsNaN(resGo.SumF64) && !math.IsInf(resGo.SumF64, 0) {
			diff := math.Abs(resEmu.SumF64 - resGo.SumF64)
			tol := math.Max(1e-12, math.Abs(resGo.SumF64)*1e-12)
			if diff > tol {
				t.Fatalf("%s: SumF64 (fast) mismatch: emu=%g interp=%g diff=%g tol=%g",
					label, resEmu.SumF64, resGo.SumF64, diff, tol)
			}
		} else if !f64BitsEqual(resEmu.SumF64, resGo.SumF64) {
			t.Fatalf("%s: SumF64 bits mismatch: emu=%x(%g) interp=%x(%g)",
				label, math.Float64bits(resEmu.SumF64), resEmu.SumF64,
				math.Float64bits(resGo.SumF64), resGo.SumF64)
		}
	case SinkMinMaxSumCountF64:
		if resEmu.HasMin != resGo.HasMin {
			t.Fatalf("%s: HasMin mismatch: emu=%v interp=%v", label, resEmu.HasMin, resGo.HasMin)
		}
		if fastSum && !math.IsNaN(resGo.SumF64) && !math.IsInf(resGo.SumF64, 0) {
			diff := math.Abs(resEmu.SumF64 - resGo.SumF64)
			tol := math.Max(1e-12, math.Abs(resGo.SumF64)*1e-12)
			if diff > tol {
				t.Fatalf("%s: SumF64 (fast) mismatch: emu=%g interp=%g diff=%g tol=%g",
					label, resEmu.SumF64, resGo.SumF64, diff, tol)
			}
		} else if !f64BitsEqual(resEmu.SumF64, resGo.SumF64) {
			t.Fatalf("%s: SumF64 bits mismatch: emu=%x(%g) interp=%x(%g)",
				label, math.Float64bits(resEmu.SumF64), resEmu.SumF64,
				math.Float64bits(resGo.SumF64), resGo.SumF64)
		}
		if !f64BitsEqual(resEmu.MinF64, resGo.MinF64) || !f64BitsEqual(resEmu.MaxF64, resGo.MaxF64) {
			t.Fatalf("%s: Min/Max F64 bits mismatch: emu=(%x,%x) interp=(%x,%x)",
				label, math.Float64bits(resEmu.MinF64), math.Float64bits(resEmu.MaxF64),
				math.Float64bits(resGo.MinF64), math.Float64bits(resGo.MaxF64))
		}
	case SinkGroupCodeSum:
		if !slices.Equal(inEmu.GroupSums[:p.MaxGroups], inGo.GroupSums[:p.MaxGroups]) ||
			!slices.Equal(inEmu.GroupCounts[:p.MaxGroups], inGo.GroupCounts[:p.MaxGroups]) {
			t.Fatalf("%s: GroupCodeSum mismatch", label)
		}
	case SinkGroupMinMaxSumCount:
		if !slices.Equal(inEmu.GroupSums[:p.MaxGroups], inGo.GroupSums[:p.MaxGroups]) ||
			!slices.Equal(inEmu.GroupCounts[:p.MaxGroups], inGo.GroupCounts[:p.MaxGroups]) ||
			!slices.Equal(inEmu.GroupMins[:p.MaxGroups], inGo.GroupMins[:p.MaxGroups]) ||
			!slices.Equal(inEmu.GroupMaxs[:p.MaxGroups], inGo.GroupMaxs[:p.MaxGroups]) {
			t.Fatalf("%s: GroupMinMaxSumCount mismatch", label)
		}
	}
}

func cloneStarJoinInput(in *EvalInput, p *Program) EvalInput {
	cp := *in
	if p.Sink == SinkFilterIndices && len(in.OutIndices) > 0 {
		cp.OutIndices = make([]uint32, len(in.OutIndices))
	}
	if p.Sink == SinkFilterBitmask && len(in.OutBitmask) > 0 {
		cp.OutBitmask = make([]uint64, len(in.OutBitmask))
	}
	if p.Sink == SinkGroupCodeSum || p.Sink == SinkGroupMinMaxSumCount {
		if len(in.GroupSums) > 0 {
			cp.GroupSums = slices.Clone(in.GroupSums)
		}
		if len(in.GroupCounts) > 0 {
			cp.GroupCounts = slices.Clone(in.GroupCounts)
		}
		if len(in.GroupMins) > 0 {
			cp.GroupMins = slices.Clone(in.GroupMins)
		}
		if len(in.GroupMaxs) > 0 {
			cp.GroupMaxs = slices.Clone(in.GroupMaxs)
		}
	}
	return cp
}

func makeStarJoinInput(rng *rand.Rand, rows int, sink SinkKind, maxGroups int, withNulls bool) EvalInput {
	var in EvalInput
	in.RowCount = rows
	// Columns 0..3: foreign keys into dim tables 0..3.
	// Column 4: fact payload (int64).
	// Column 5: group code in [0, maxGroups+1] (to test OOB group drop).
	for c := range 4 {
		col := make([]int64, rows)
		for r := range rows {
			// Mix hits, misses, and negative keys.
			switch rng.IntN(4) {
			case 0:
				col[r] = int64(r%17) + int64(c*100)
			case 1:
				col[r] = int64(rng.IntN(40)) + int64(c*100)
			case 2:
				col[r] = -int64(rng.IntN(25)) - 1
			default:
				col[r] = int64(10000 + rng.IntN(100))
			}
		}
		in.Cols[c] = col
		if withNulls && rows > 0 {
			in.ColNulls[c] = makeCompressedNullBitmap(rng, rows, 20)
		}
	}
	payload := make([]int64, rows)
	grp := make([]int64, rows)
	for r := range rows {
		payload[r] = int64(rng.IntN(1000) - 500)
		grp[r] = int64(rng.IntN(maxGroups + 1))
	}
	in.Cols[4] = payload
	in.Cols[5] = grp
	if withNulls && rows > 0 {
		in.ColNulls[4] = makeCompressedNullBitmap(rng, rows, 15)
		in.ColNulls[5] = makeCompressedNullBitmap(rng, rows, 10)
	}

	// Build 4 distinct dimension tables & 4 blocked Bloom filters.
	for s := range MaxProbeTables {
		nKeys := 16 + s*7
		keys := make([]int64, nKeys)
		vals := make([]int64, nKeys)
		for k := range nKeys {
			if k%5 == 0 {
				keys[k] = -int64(k + 1)
			} else {
				keys[k] = int64(k*2) + int64(s*100)
			}
			vals[k] = int64((k + 1) * (s + 3) * 10)
			if k%3 == 0 {
				vals[k] = -vals[k]
			}
		}
		pk, pv, occ := BuildHashProbeTable(keys, vals)
		in.ProbeSlotKeys[s] = pk
		in.ProbeSlotVals[s] = pv
		in.ProbeSlotOccupied[s] = occ
		bb, bm := BuildBlockedBloom(keys)
		in.BloomBlocks[s] = bb
		in.BloomBlockMask[s] = bm
	}

	switch sink {
	case SinkFilterIndices:
		in.OutIndices = make([]uint32, max(rows, 1))
	case SinkFilterBitmask:
		in.OutBitmask = make([]uint64, max((rows+63)>>6, 1))
	case SinkGroupCodeSum, SinkGroupMinMaxSumCount:
		in.GroupSums = make([]int64, maxGroups)
		in.GroupCounts = make([]uint64, maxGroups)
		if sink == SinkGroupMinMaxSumCount {
			in.GroupMins = make([]int64, maxGroups)
			in.GroupMaxs = make([]int64, maxGroups)
		}
	}
	return in
}

func makeALPInput(rng *rand.Rand, rows int, width uint, forBase int64, scale float64, withNulls, withExc bool) EvalInput {
	var in EvalInput
	in.RowCount = rows
	in.CompressedCols[0] = makePackedColData(rng, rows, width, OpColRefFOR, forBase)
	in.ALPScale[0] = scale
	if withNulls && rows > 0 {
		in.ColNulls[0] = makeCompressedNullBitmap(rng, rows, 20)
	}
	if withExc && rows > 0 {
		bm := make([]uint64, (rows+63)>>6)
		vals := make([]float64, rows)
		specials := []float64{
			math.NaN(),
			math.Inf(1),
			math.Inf(-1),
			math.Copysign(0, -1),
			0.0,
			math.SmallestNonzeroFloat64,
			-123456.7890123,
			987654.3210987,
		}
		for r := range rows {
			if r%9 == 0 || r == rows-1 {
				bm[r>>6] |= uint64(1) << (uint(r) & 63)
				vals[r] = specials[r%len(specials)]
			}
		}
		in.ALPExcBitmap[0] = bm
		in.ALPExcVals[0] = vals
	}
	return in
}

func TestAMD64StarJoinMultiSlotProbesAndBlooms(t *testing.T) {
	// 5-table star-join: fact table filtered by 4 simultaneous Bloom slots (0..3)
	// AND 4 simultaneous Hash-Probe slots (0..3): slots 0,2 via Exists, slots 1,3 via I64 payload.
	const maxGroups = 8
	sinks := []SinkKind{
		SinkCount,
		SinkSumI64,
		SinkMinMaxSumCount,
		SinkFilterBitmask,
		SinkFilterIndices,
		SinkGroupCodeSum,
		SinkGroupMinMaxSumCount,
	}

	buildProg := func(sink SinkKind) *Program {
		// Nodes:
		// 0..3: ColRef(0..3) (FKs)
		// 4:    ColRef(4) (fact payload)
		// 5..8: BloomProbe(0..3, key=0..3)
		// 9:    HashProbeSlotExists(0, 0)
		// 10:   HashProbeSlotI64(1, 1)
		// 11:   HashProbeSlotExists(2, 2)
		// 12:   HashProbeSlotI64(3, 3)
		// 13:   And(5, 6)
		// 14:   And(7, 8)
		// 15:   And(13, 14)   // all 4 blooms pass
		// 16:   And(9, 11)    // exists slots 0 & 2
		// 17:   And(15, 16)   // combined filter
		// 18:   ConstI64(0)
		// 19:   Coalesce(10, 18)
		// 20:   Coalesce(12, 18)
		// 21:   Add(19, 20)
		// 22:   Add(4, 21)    // value = fact + coalesce(p1,0) + coalesce(p3,0)
		nodes := []Node{
			ColRef(0), ColRef(1), ColRef(2), ColRef(3), ColRef(4),
			BloomProbe(0, 0), BloomProbe(1, 1), BloomProbe(2, 2), BloomProbe(3, 3),
			HashProbeSlotExists(0, 0),
			HashProbeSlotI64(1, 1),
			HashProbeSlotExists(2, 2),
			HashProbeSlotI64(3, 3),
			{Op: OpAnd, A: 5, B: 6, C: -1},
			{Op: OpAnd, A: 7, B: 8, C: -1},
			{Op: OpAnd, A: 13, B: 14, C: -1},
			{Op: OpAnd, A: 9, B: 11, C: -1},
			{Op: OpAnd, A: 15, B: 16, C: -1},
			ConstI64(0),
			{Op: OpCoalesce, A: 10, B: 18, C: -1},
			{Op: OpCoalesce, A: 12, B: 18, C: -1},
			{Op: OpAdd, A: 19, B: 20, C: -1},
			{Op: OpAdd, A: 4, B: 21, C: -1},
		}
		p := &Program{
			NumCols:    6,
			Nodes:      nodes,
			FilterNode: 17,
			ValueNode:  22,
			Sink:       sink,
		}
		if sink == SinkCount || sink == SinkFilterBitmask || sink == SinkFilterIndices {
			p.ValueNode = -1
		}
		if sink == SinkGroupCodeSum || sink == SinkGroupMinMaxSumCount {
			p.GroupCol = 5
			p.MaxGroups = maxGroups
		}
		return p
	}

	rng := rand.New(rand.NewPCG(0x57A12, 0xB100D))
	for _, sink := range sinks {
		p := buildProg(sink)
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatalf("VerifyIR sink=%v failed: %v", sink, err)
		}
		code, err := vp.EmitAMD64StarJoin()
		if err != nil {
			t.Fatalf("EmitAMD64StarJoin sink=%v failed: %v", sink, err)
		}
		// Pure integer star-join must NOT emit VZEROUPPER (baseline x86-64 only).
		if len(code) >= 4 && code[len(code)-4] == x64VZeroUpperB0 && code[len(code)-3] == x64VZeroUpperB1 && code[len(code)-2] == x64VZeroUpperB2 {
			t.Fatalf("sink=%v: unexpected VZEROUPPER on pure-GPR star-join kernel", sink)
		}
		for _, withNulls := range []bool{false, true} {
			for _, rows := range starJoinRowCounts {
				in := makeStarJoinInput(rng, rows, sink, maxGroups, withNulls)
				assertStarJoinParityAMD64(t, "starjoin", vp, code, &in, false)
			}
		}
	}
}

func TestAMD64StarJoinEmptyBloomsAndTables(t *testing.T) {
	// Empty Bloom filters (ptr == 0) must return true (1, non-null).
	// Empty ProbeSlot tables (cap == 0) must return false (0, non-null) for Exists and NULL for I64.
	nodes := []Node{
		ColRef(0),
		BloomProbe(0, 0),
		HashProbeSlotExists(1, 0),
		HashProbeSlotI64(2, 0),
		{Op: OpIsNull, A: 3, B: -1, C: -1},
		{Op: OpAnd, A: 1, B: 4, C: -1},  // true && isnull(emptyI64) == true
		{Op: OpNot, A: 2, B: -1, C: -1}, // !false == true
		{Op: OpAnd, A: 5, B: 6, C: -1},  // all pass when non-null key
		ConstI64(1),
		{Op: OpCoalesce, A: 3, B: 8, C: -1},
	}
	p := &Program{
		NumCols:    1,
		Nodes:      nodes,
		FilterNode: 7,
		ValueNode:  9,
		Sink:       SinkSumI64,
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatalf("VerifyIR failed: %v", err)
	}
	code, err := vp.EmitAMD64StarJoin()
	if err != nil {
		t.Fatalf("EmitAMD64StarJoin failed: %v", err)
	}
	rng := rand.New(rand.NewPCG(42, 99))
	for _, withNulls := range []bool{false, true} {
		for _, rows := range starJoinRowCounts {
			var in EvalInput
			in.RowCount = rows
			col := make([]int64, rows)
			for r := range rows {
				col[r] = int64(r*13 - 50)
			}
			in.Cols[0] = col
			if withNulls && rows > 0 {
				in.ColNulls[0] = makeCompressedNullBitmap(rng, rows, 30)
			}
			// Intentionally leave BloomBlocks[0], ProbeSlotKeys[1], ProbeSlotKeys[2] empty!
			assertStarJoinParityAMD64(t, "empty-slots", vp, code, &in, false)
		}
	}
}

func TestAMD64ALPScalarAllWidthsAndExceptions(t *testing.T) {
	widths := []uint64{2, 4, 8, 16, 32}
	bases := []int64{0, -50, 100000}
	scales := []float64{0.01, -3.5, 0.25}
	sinks := []SinkKind{SinkCount, SinkSumF64, SinkMinMaxSumCountF64}

	rng := rand.New(rand.NewPCG(0xA1F64, 0xE7C))
	for wi, w := range widths {
		base := bases[wi%len(bases)]
		scale := scales[wi%len(scales)]
		for _, sink := range sinks {
			p := &Program{
				NumCols:    1,
				Nodes:      []Node{ColRefALP(0, w, base)},
				FilterNode: -1,
				ValueNode:  0,
				Sink:       sink,
			}
			if sink == SinkCount {
				p.ValueNode = -1
			}
			vp, err := VerifyIR(p)
			if err != nil {
				t.Fatalf("VerifyIR w=%d sink=%v: %v", w, sink, err)
			}
			code, err := vp.EmitAMD64StarJoin()
			if err != nil {
				t.Fatalf("EmitAMD64StarJoin w=%d sink=%v: %v", w, sink, err)
			}
			// Mandatory VZEROUPPER immediately before RET whenever OpColRefALP is present.
			if len(code) < 4 || code[len(code)-4] != x64VZeroUpperB0 || code[len(code)-3] != x64VZeroUpperB1 || code[len(code)-2] != x64VZeroUpperB2 || code[len(code)-1] != 0xC3 {
				t.Fatalf("w=%d sink=%v: missing VZEROUPPER before RET", w, sink)
			}
			// Tampering VZEROUPPER must be rejected by VerifyAMD64Code.
			bad := slices.Clone(code)
			bad[len(bad)-4] = 0x90
			if err := VerifyAMD64Code(bad); err == nil {
				t.Fatalf("w=%d sink=%v: expected VerifyAMD64Code to reject missing VZEROUPPER", w, sink)
			}

			for _, withNulls := range []bool{false, true} {
				for _, withExc := range []bool{false, true} {
					for _, rows := range starJoinRowCounts {
						in := makeALPInput(rng, rows, uint(w), base, scale, withNulls, withExc)
						assertStarJoinParityAMD64(t, "alp-scalar", vp, code, &in, false)
					}
				}
			}
		}
	}
}

func TestAMD64ALPWithStarJoinFilter(t *testing.T) {
	// Combined ALP float64 + BloomProbe + HashProbeSlotExists + OpF64Gt filter.
	p := &Program{
		NumCols: 2,
		Nodes: []Node{
			ColRefALP(0, 16, -200),           // 0: ALP float64
			ColRef(1),                        // 1: dim key
			BloomProbe(2, 1),                 // 2: Bloom slot 2
			HashProbeSlotExists(3, 1),        // 3: Hash probe slot 3
			{Op: OpAnd, A: 2, B: 3, C: -1},   // 4
			F64Const(0.0),                    // 5
			{Op: OpF64Gt, A: 0, B: 5, C: -1}, // 6
			{Op: OpAnd, A: 4, B: 6, C: -1},   // 7: filter
		},
		FilterNode: 7,
		ValueNode:  0,
		Sink:       SinkMinMaxSumCountF64,
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatalf("VerifyIR failed: %v", err)
	}
	code, err := vp.EmitAMD64StarJoin()
	if err != nil {
		t.Fatalf("EmitAMD64StarJoin failed: %v", err)
	}
	rng := rand.New(rand.NewPCG(777, 888))
	keys := []int64{1, 3, 5, 7, 11, 13, 17, 19, -5, -10}
	pk, _, occ := BuildHashProbeTable(keys, nil)
	bb, bm := BuildBlockedBloom(keys)
	for _, rows := range starJoinRowCounts {
		in := makeALPInput(rng, rows, 16, -200, 0.5, true, true)
		col1 := make([]int64, rows)
		for r := range rows {
			if r%2 == 0 {
				col1[r] = keys[r%len(keys)]
			} else {
				col1[r] = int64(r*100 + 2)
			}
		}
		in.Cols[1] = col1
		in.ColNulls[1] = makeCompressedNullBitmap(rng, rows, 15)
		in.ProbeSlotKeys[3] = pk
		in.ProbeSlotOccupied[3] = occ
		in.BloomBlocks[2] = bb
		in.BloomBlockMask[2] = bm
		assertStarJoinParityAMD64(t, "alp-starjoin-filter", vp, code, &in, false)
	}
}

func TestAMD64ALPAVX2AllWidthsAndFallbacks(t *testing.T) {
	widths := []uint64{2, 4, 8, 16, 32}
	bases := []int64{0, -10, 4096}
	scales := []float64{0.25, -0.5, 0.125}
	sinks := []SinkKind{SinkCount, SinkSumF64, SinkMinMaxSumCountF64}
	modes := []FloatMode{FloatStrict, FloatFast}

	rng := rand.New(rand.NewPCG(0xA7C2, 0xF00D))
	for wi, w := range widths {
		base := bases[wi%len(bases)]
		scale := scales[wi%len(scales)]
		for _, sink := range sinks {
			for _, mode := range modes {
				if sink == SinkCount && mode == FloatFast {
					continue
				}
				p := &Program{
					NumCols:    1,
					Nodes:      []Node{ColRefALP(0, w, base)},
					FilterNode: -1,
					ValueNode:  0,
					Sink:       sink,
					FloatMode:  mode,
				}
				if sink == SinkCount {
					p.ValueNode = -1
				}
				vp, err := VerifyIR(p)
				if err != nil {
					t.Fatalf("VerifyIR w=%d sink=%v mode=%v: %v", w, sink, mode, err)
				}
				code, err := vp.EmitAMD64ALPAVX2()
				if err != nil {
					t.Fatalf("EmitAMD64ALPAVX2 w=%d sink=%v mode=%v: %v", w, sink, mode, err)
				}
				if len(code) < 4 || code[len(code)-4] != x64VZeroUpperB0 || code[len(code)-3] != x64VZeroUpperB1 || code[len(code)-2] != x64VZeroUpperB2 || code[len(code)-1] != 0xC3 {
					t.Fatalf("w=%d sink=%v: missing VZEROUPPER before RET", w, sink)
				}
				fastSum := mode == FloatFast && (sink == SinkSumF64 || sink == SinkMinMaxSumCountF64)
				for _, withNulls := range []bool{false, true} {
					for _, withExc := range []bool{false, true} {
						for _, rows := range starJoinRowCounts {
							in := makeALPInput(rng, rows, uint(w), base, scale, withNulls, withExc)
							assertStarJoinParityAMD64(t, "alp-avx2", vp, code, &in, fastSum)
						}
					}
				}
			}
		}
	}
}

func TestAMD64ALPAVX2UnsupportedShapes(t *testing.T) {
	cases := []struct {
		name string
		p    *Program
	}{
		{
			name: "non-alp column",
			p:    &Program{NumCols: 1, Nodes: []Node{F64ColRef(0)}, FilterNode: -1, ValueNode: 0, Sink: SinkSumF64},
		},
		{
			name: "with filter",
			p: &Program{
				NumCols: 1,
				Nodes: []Node{
					ColRefALP(0, 8, 0),
					F64Const(1.0),
					{Op: OpF64Gt, A: 0, B: 1, C: -1},
				},
				FilterNode: 2,
				ValueNode:  0,
				Sink:       SinkSumF64,
			},
		},
		{
			name: "with arithmetic node",
			p: &Program{
				NumCols: 1,
				Nodes: []Node{
					ColRefALP(0, 8, 0),
					F64Const(2.0),
					{Op: OpF64Mul, A: 0, B: 1, C: -1},
				},
				FilterNode: -1,
				ValueNode:  2,
				Sink:       SinkSumF64,
			},
		},
		{
			name: "unsupported sink",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRefALP(0, 8, 0)},
				FilterNode: -1,
				ValueNode:  0,
				Sink:       SinkProjectF64,
			},
		},
		{
			name: "two alp columns",
			p: &Program{
				NumCols:    2,
				Nodes:      []Node{ColRefALP(0, 8, 0), ColRefALP(1, 8, 0)},
				FilterNode: -1,
				ValueNode:  0,
				Sink:       SinkSumF64,
			},
		},
	}
	for _, tc := range cases {
		vp, err := VerifyIR(tc.p)
		if err != nil {
			t.Fatalf("%s: VerifyIR failed: %v", tc.name, err)
		}
		if _, err := vp.EmitAMD64ALPAVX2(); err != ErrUnsupported {
			t.Fatalf("%s: expected ErrUnsupported, got %v", tc.name, err)
		}
	}
}
