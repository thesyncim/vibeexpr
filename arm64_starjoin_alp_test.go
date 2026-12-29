package exprjit

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"testing"
)

func sjAssertEvalEqual(t *testing.T, label string, p *Program, gotIn, wantIn *EvalInput, got, want *EvalResult) {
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
	case SinkSumF64:
		if math.Float64bits(got.SumF64) != math.Float64bits(want.SumF64) {
			if !(math.IsNaN(got.SumF64) && math.IsNaN(want.SumF64)) {
				t.Fatalf("%s: SumF64 got=%g (%#x) want=%g (%#x)", label, got.SumF64, math.Float64bits(got.SumF64), want.SumF64, math.Float64bits(want.SumF64))
			}
		}
	case SinkMinMaxSumCountF64:
		if got.HasMin != want.HasMin {
			t.Fatalf("%s: HasMin got=%v want=%v", label, got.HasMin, want.HasMin)
		}
		if math.Float64bits(got.SumF64) != math.Float64bits(want.SumF64) {
			if !(math.IsNaN(got.SumF64) && math.IsNaN(want.SumF64)) {
				t.Fatalf("%s: SumF64 got=%g (%#x) want=%g (%#x)", label, got.SumF64, math.Float64bits(got.SumF64), want.SumF64, math.Float64bits(want.SumF64))
			}
		}
		if want.HasMin {
			if math.Float64bits(got.MinF64) != math.Float64bits(want.MinF64) {
				t.Fatalf("%s: MinF64 got=%g (%#x) want=%g (%#x)", label, got.MinF64, math.Float64bits(got.MinF64), want.MinF64, math.Float64bits(want.MinF64))
			}
			if math.Float64bits(got.MaxF64) != math.Float64bits(want.MaxF64) {
				t.Fatalf("%s: MaxF64 got=%g (%#x) want=%g (%#x)", label, got.MaxF64, math.Float64bits(got.MaxF64), want.MaxF64, math.Float64bits(want.MaxF64))
			}
		}
	case SinkFilterBitmask:
		words := (wantIn.RowCount + 63) >> 6
		for w := range words {
			if gotIn.OutBitmask[w] != wantIn.OutBitmask[w] {
				t.Fatalf("%s: OutBitmask[%d] got=%#x want=%#x", label, w, gotIn.OutBitmask[w], wantIn.OutBitmask[w])
			}
		}
	case SinkFilterIndices:
		for i := range int(want.Count) {
			if gotIn.OutIndices[i] != wantIn.OutIndices[i] {
				t.Fatalf("%s: OutIndices[%d] got=%d want=%d", label, i, gotIn.OutIndices[i], wantIn.OutIndices[i])
			}
		}
	case SinkGroupCodeSum, SinkGroupMinMaxSumCount:
		for g := range p.MaxGroups {
			if gotIn.GroupCounts[g] != wantIn.GroupCounts[g] || gotIn.GroupSums[g] != wantIn.GroupSums[g] {
				t.Fatalf("%s: group %d count/sum got=(%d,%d) want=(%d,%d)", label, g, gotIn.GroupCounts[g], gotIn.GroupSums[g], wantIn.GroupCounts[g], wantIn.GroupSums[g])
			}
			if p.Sink == SinkGroupMinMaxSumCount && wantIn.GroupCounts[g] > 0 {
				if gotIn.GroupMins[g] != wantIn.GroupMins[g] || gotIn.GroupMaxs[g] != wantIn.GroupMaxs[g] {
					t.Fatalf("%s: group %d min/max got=(%d,%d) want=(%d,%d)", label, g, gotIn.GroupMins[g], gotIn.GroupMaxs[g], wantIn.GroupMins[g], wantIn.GroupMaxs[g])
				}
			}
		}
	}
}

func sjCloneInput(p *Program, in *EvalInput, nRows int) EvalInput {
	cp := *in
	cp.RowCount = nRows
	words := (nRows + 63) >> 6
	if len(in.OutBitmask) > 0 {
		cp.OutBitmask = make([]uint64, max(words, len(in.OutBitmask)))
	}
	if len(in.OutIndices) > 0 {
		cp.OutIndices = make([]uint32, max(nRows, len(in.OutIndices)))
	}
	if p.Sink == SinkGroupCodeSum || p.Sink == SinkGroupMinMaxSumCount {
		cp.GroupSums = make([]int64, p.MaxGroups)
		cp.GroupCounts = make([]uint64, p.MaxGroups)
		if p.Sink == SinkGroupMinMaxSumCount {
			cp.GroupMins = make([]int64, p.MaxGroups)
			cp.GroupMaxs = make([]int64, p.MaxGroups)
		}
	}
	return cp
}

func sjVerifyAndRun(t *testing.T, label string, vp *VerifiedProgram, words []uint32, raw []byte, baseIn *EvalInput, nRows int, runNative bool) {
	t.Helper()
	if err := VerifyARM64Code(words); err != nil {
		t.Fatalf("%s VerifyARM64Code: %v", label, err)
	}
	p := &vp.Program

	wantIn := sjCloneInput(p, baseIn, nRows)
	var wantRes EvalResult
	if err := EvalInterpreted(p, &wantIn, &wantRes); err != nil {
		t.Fatalf("%s EvalInterpreted: %v", label, err)
	}

	gotIn := sjCloneInput(p, baseIn, nRows)
	var gotRes EvalResult
	mem := newARM64EmuMem(p, &gotIn, &gotRes)
	if err := runARM64EmuMem(words, mem); err != nil {
		t.Fatalf("%s runARM64EmuMem: %v", label, err)
	}
	mem.syncResult(&gotRes)
	sjAssertEvalEqual(t, label+"[emu]", p, &gotIn, &wantIn, &gotRes, &wantRes)

	if runNative && NativeJITSupported() && runtime.GOARCH == "arm64" {
		err := runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			natIn := sjCloneInput(p, baseIn, nRows)
			var natRes EvalResult
			if err := eval(&natIn, &natRes); err != nil {
				t.Fatalf("%s native eval: %v", label, err)
			}
			sjAssertEvalEqual(t, label+"[native]", p, &natIn, &wantIn, &natRes, &wantRes)
		})
		if err != nil {
			t.Fatalf("%s runARM64NativePair: %v", label, err)
		}
	}
}

func sjMakeNullBitmap(n int, rng *rand.Rand, density float64) []uint64 {
	if n == 0 {
		return nil
	}
	bm := make([]uint64, (n+63)>>6)
	for r := range n {
		if rng.Float64() < density {
			bm[r>>6] |= uint64(1) << (uint(r) & 63)
		}
	}
	return bm
}

func TestARM64StarJoinAllSlotsAndSinks(t *testing.T) {
	rng := rand.New(rand.NewSource(20261229))
	rowCounts := []int{0, 1, 2, 3, 7, 64, 65, 1025}
	maxN := 1025

	// Build 4 distinct dimension tables + 4 distinct blocked Bloom filters.
	var slotKeys [MaxProbeTables][]int64
	var slotVals [MaxProbeTables][]int64
	var slotOcc [MaxProbeTables][]uint64
	var bloomBlocks [MaxBlooms][]uint32
	var bloomMasks [MaxBlooms]uint32
	for s := range MaxProbeTables {
		nDim := 17 + s*13
		keys := make([]int64, nDim)
		vals := make([]int64, nDim)
		for i := range nDim {
			keys[i] = int64(s*10000 + i*3 + 1)
			vals[i] = int64((s+1)*100 + i*7 - 50)
		}
		if s == 2 {
			// Include negative and extreme keys.
			keys[0] = -1
			keys[1] = math.MinInt64
			keys[2] = math.MaxInt64
			keys[3] = 0
		}
		slotKeys[s], slotVals[s], slotOcc[s] = BuildHashProbeTable(keys, vals)
		bloomBlocks[s], bloomMasks[s] = BuildBlockedBloom(keys)
	}

	// Build fact columns (4 join key cols + 1 group col).
	var cols [MaxCols][]int64
	for c := range 4 {
		cols[c] = make([]int64, maxN)
		for r := range maxN {
			switch {
			case r%5 == 0:
				cols[c][r] = int64(c*10000 + (r%17)*3 + 1) // likely hit
			case c == 2 && r == 1:
				cols[c][r] = math.MinInt64
			case c == 2 && r == 2:
				cols[c][r] = math.MaxInt64
			case c == 2 && r == 3:
				cols[c][r] = -1
			case c == 2 && r == 4:
				cols[c][r] = 0
			default:
				cols[c][r] = int64(c*10000 + rng.Intn(80))
			}
		}
	}
	cols[4] = make([]int64, maxN)
	for r := range maxN {
		cols[4][r] = int64(r % 8)
	}
	nullCol0 := sjMakeNullBitmap(maxN, rng, 0.2)
	nullCol2 := sjMakeNullBitmap(maxN, rng, 0.15)
	nullGrp := sjMakeNullBitmap(maxN, rng, 0.1)

	// 5-table star-join query: 4 simultaneous Bloom probes + 4 simultaneous Hash-Probe slots!
	buildStarJoin := func(sink SinkKind) *Program {
		var b Builder
		b.Reset(5)
		k0 := b.Col(0)
		k1 := b.Col(1)
		k2 := b.Col(2)
		k3 := b.Col(3)
		bl0 := b.Emit(BloomProbe(0, k0))
		bl1 := b.Emit(BloomProbe(1, k1))
		bl2 := b.Emit(BloomProbe(2, k2))
		bl3 := b.Emit(BloomProbe(3, k3))
		hp0 := b.Emit(HashProbeSlotExists(0, k0))
		hp1 := b.Emit(HashProbeSlotExists(1, k1))
		hp2 := b.Emit(HashProbeSlotI64(2, k2))
		hp3 := b.Emit(HashProbeSlotI64(3, k3))
		ex01 := b.Binary(OpAnd, hp0, hp1)
		bl01 := b.Binary(OpAnd, bl0, bl1)
		bl23 := b.Binary(OpAnd, bl2, bl3)
		blAll := b.Binary(OpAnd, bl01, bl23)
		f0 := b.Binary(OpAnd, blAll, ex01)
		p2nn := b.Unary(OpIsNotNull, hp2)
		p3nn := b.Unary(OpIsNotNull, hp3)
		pAll := b.Binary(OpAnd, p2nn, p3nn)
		filt := b.Binary(OpAnd, f0, pAll)
		val := b.Binary(OpAdd, hp2, hp3)

		var p Program
		var err error
		switch sink {
		case SinkCount, SinkFilterBitmask, SinkFilterIndices:
			p, err = b.Program(sink, filt, -1)
		case SinkSumI64, SinkMinMaxSumCount:
			p, err = b.Program(sink, filt, val)
		case SinkGroupCodeSum, SinkGroupMinMaxSumCount:
			b.SetGroup(4, 8)
			p, err = b.Program(sink, filt, val)
		}
		if err != nil {
			t.Fatalf("builder error: %v", err)
		}
		return &p
	}

	sinks := []SinkKind{
		SinkCount,
		SinkSumI64,
		SinkMinMaxSumCount,
		SinkFilterBitmask,
		SinkFilterIndices,
		SinkGroupCodeSum,
		SinkGroupMinMaxSumCount,
	}

	for _, sink := range sinks {
		p := buildStarJoin(sink)
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatalf("VerifyIR sink=%d: %v", sink, err)
		}
		words, raw, err := vp.EmitARM64StarJoin()
		if err != nil {
			t.Fatalf("EmitARM64StarJoin sink=%d: %v", sink, err)
		}
		for _, mode := range []string{"populated", "empty", "withNulls"} {
			for _, n := range rowCounts {
				var in EvalInput
				in.RowCount = n
				in.RowBase = 11
				for c := range 5 {
					in.Cols[c] = cols[c][:n]
				}
				if mode != "empty" {
					in.ProbeSlotKeys = slotKeys
					in.ProbeSlotVals = slotVals
					in.ProbeSlotOccupied = slotOcc
					in.BloomBlocks = bloomBlocks
					in.BloomBlockMask = bloomMasks
				}
				if mode == "withNulls" && n > 0 {
					in.ColNulls[0] = nullCol0[:(n+63)>>6]
					in.ColNulls[2] = nullCol2[:(n+63)>>6]
					in.ColNulls[4] = nullGrp[:(n+63)>>6]
				}
				if sink == SinkFilterBitmask {
					in.OutBitmask = make([]uint64, max((n+63)>>6, 1))
				}
				if sink == SinkFilterIndices {
					in.OutIndices = make([]uint32, max(n, 1))
				}
				label := fmt.Sprintf("starjoin/sink=%d/%s/n=%d", sink, mode, n)
				sjVerifyAndRun(t, label, vp, words, raw, &in, n, true)
			}
		}
	}
}

func TestARM64StarJoinHashProbeNullAndEmptySemantics(t *testing.T) {
	// Verify exact SQL 3VL semantics for OpHashProbeSlotExists, OpHashProbeSlotI64,
	// and OpBloomProbe with empty tables/blooms and NULL keys.
	var b Builder
	b.Reset(1)
	k := b.Col(0)
	exists := b.Emit(HashProbeSlotExists(1, k))
	payload := b.Emit(HashProbeSlotI64(1, k))
	bloom := b.Emit(BloomProbe(3, k))
	existsNull := b.Unary(OpIsNull, exists)
	payloadNull := b.Unary(OpIsNull, payload)
	bloomNull := b.Unary(OpIsNull, bloom)

	// Count rows where empty bloom returned TRUE, empty exists returned FALSE, empty payload returned NULL.
	for _, tc := range []struct {
		name string
		p    func() Program
	}{
		{"bloom_is_null", func() Program {
			p, _ := b.Program(SinkCount, bloomNull, -1)
			return p
		}},
		{"bloom_true", func() Program {
			p, _ := b.Program(SinkCount, bloom, -1)
			return p
		}},
		{"exists_is_null", func() Program {
			p, _ := b.Program(SinkCount, existsNull, -1)
			return p
		}},
		{"exists_true", func() Program {
			p, _ := b.Program(SinkCount, exists, -1)
			return p
		}},
		{"payload_is_null", func() Program {
			p, _ := b.Program(SinkCount, payloadNull, -1)
			return p
		}},
		{"payload_sum", func() Program {
			p, _ := b.Program(SinkSumI64, -1, payload)
			return p
		}},
	} {
		p := tc.p()
		vp, err := VerifyIR(&p)
		if err != nil {
			t.Fatalf("%s VerifyIR: %v", tc.name, err)
		}
		words, raw, err := vp.EmitARM64StarJoin()
		if err != nil {
			t.Fatalf("%s EmitARM64StarJoin: %v", tc.name, err)
		}
		keys := []int64{10, 20, 30, 40, 50, 60, 70}
		nulls := []uint64{0b0101010} // rows 1, 3, 5 are NULL
		pk, pv, po := BuildHashProbeTable([]int64{10, 50}, []int64{111, -222})
		bb, bm := BuildBlockedBloom([]int64{10, 30, 50})
		for _, empty := range []bool{false, true} {
			var in EvalInput
			in.RowCount = len(keys)
			in.Cols[0] = keys
			in.ColNulls[0] = nulls
			if !empty {
				in.ProbeSlotKeys[1] = pk
				in.ProbeSlotVals[1] = pv
				in.ProbeSlotOccupied[1] = po
				in.BloomBlocks[3] = bb
				in.BloomBlockMask[3] = bm
			}
			sjVerifyAndRun(t, fmt.Sprintf("%s/empty=%v", tc.name, empty), vp, words, raw, &in, len(keys), true)
		}
	}
}

func TestARM64ALPAllWidthsAndExceptions(t *testing.T) {
	rng := rand.New(rand.NewSource(777))
	widths := []uint64{2, 4, 8, 16, 32}
	rowCounts := []int{0, 1, 2, 3, 7, 64, 65, 1025}
	maxN := 1025
	bases := []int64{0, -100, 10000}
	scales := []float64{0.01, 1.5, -0.25}

	for wi, w := range widths {
		maxV := uint64(1)<<w - 1
		raw := make([]uint64, maxN)
		for r := range maxN {
			switch r {
			case 0:
				raw[r] = 0
			case 1:
				raw[r] = 1
			case 2:
				raw[r] = maxV
			default:
				if w == 32 {
					raw[r] = uint64(rng.Uint32() & 0x000FFFFF)
				} else {
					raw[r] = uint64(rng.Int63n(int64(maxV + 1)))
				}
			}
		}
		packed := packUintRows(raw, uint(w))
		excBM := make([]uint64, (maxN+63)>>6)
		excVals := make([]float64, maxN)
		specials := []float64{
			math.NaN(),
			math.Inf(1),
			math.Inf(-1),
			math.Copysign(0, -1), // -0.0
			123456.789,
			-98765.4321,
		}
		for i, sp := range specials {
			r := (i*17 + 1) % maxN
			excBM[r>>6] |= uint64(1) << (uint(r) & 63)
			excVals[r] = sp
		}
		// Also test exception right at boundary rows 0, 63, 64, 1024.
		for _, r := range []int{0, 63, 64, 1024} {
			excBM[r>>6] |= uint64(1) << (uint(r) & 63)
			excVals[r] = float64(r)*0.5 - 3.25
		}
		nullBM := sjMakeNullBitmap(maxN, rng, 0.15)
		base := bases[wi%len(bases)]
		scale := scales[wi%len(scales)]

		var b Builder
		b.Reset(1)
		alp := b.Emit(ColRefALP(0, w, base))
		thr := b.ConstF64(float64(base+int64(maxV/4)) * scale)
		filt := b.Binary(OpF64Ge, alp, thr)

		programs := []struct {
			name   string
			p      Program
			doNeon bool
		}{
			{"Count_All", mustBuild(t, func() (Program, error) { return b.Program(SinkCount, -1, -1) }), true},
			{"Count_Filt", mustBuild(t, func() (Program, error) { return b.Program(SinkCount, filt, -1) }), true},
			{"SumF64_All", mustBuild(t, func() (Program, error) { return b.Program(SinkSumF64, -1, alp) }), true},
			{"SumF64_Filt", mustBuild(t, func() (Program, error) { return b.Program(SinkSumF64, filt, alp) }), true},
			{"MinMaxSumCountF64_All", mustBuild(t, func() (Program, error) { return b.Program(SinkMinMaxSumCountF64, -1, alp) }), true},
			{"MinMaxSumCountF64_Filt", mustBuild(t, func() (Program, error) { return b.Program(SinkMinMaxSumCountF64, filt, alp) }), true},
		}

		for _, pc := range programs {
			vp, err := VerifyIR(&pc.p)
			if err != nil {
				t.Fatalf("VerifyIR w=%d %s: %v", w, pc.name, err)
			}
			scWords, scRaw, err := vp.EmitARM64StarJoin()
			if err != nil {
				t.Fatalf("EmitARM64StarJoin w=%d %s: %v", w, pc.name, err)
			}
			neWords, neRaw, err := vp.EmitARM64ALPNEON()
			if err != nil {
				t.Fatalf("EmitARM64ALPNEON w=%d %s: %v", w, pc.name, err)
			}
			for _, cfg := range []struct {
				name string
				exc  bool
				null bool
			}{
				{"clean", false, false},
				{"exc", true, false},
				{"null", false, true},
				{"exc_null", true, true},
			} {
				for _, n := range rowCounts {
					byteLen := (n*int(w) + 7) >> 3
					var in EvalInput
					in.RowCount = n
					in.CompressedCols[0] = packed[:byteLen]
					in.ALPScale[0] = scale
					if cfg.exc && n > 0 {
						in.ALPExcBitmap[0] = excBM[:(n+63)>>6]
						in.ALPExcVals[0] = excVals[:n]
					}
					if cfg.null && n > 0 {
						in.ColNulls[0] = nullBM[:(n+63)>>6]
					}
					label := fmt.Sprintf("alp/w=%d/%s/%s/n=%d", w, pc.name, cfg.name, n)
					sjVerifyAndRun(t, label+"/scalar", vp, scWords, scRaw, &in, n, true)
					sjVerifyAndRun(t, label+"/neon", vp, neWords, neRaw, &in, n, true)
				}
			}
		}
	}
}

func TestARM64ALPNEONSpecialValuesAndUnsupported(t *testing.T) {
	// Test -0.0 and NaN produced by ALP (scale = -0.0, negative zero exception, etc.)
	// and verify EmitARM64ALPNEON handles FloatFast, FloatStrict, and ErrUnsupported.
	raw := []uint64{0, 1, 2, 3, 4, 5, 6}
	packed := packUintRows(raw, 8)

	var b Builder
	b.Reset(1)
	alp := b.Emit(ColRefALP(0, 8, -3)) // yields -3,-2,-1,0,1,2,3
	neg0P, err := b.Program(SinkMinMaxSumCountF64, -1, alp)
	if err != nil {
		t.Fatal(err)
	}
	vp, err := VerifyIR(&neg0P)
	if err != nil {
		t.Fatal(err)
	}
	neWords, neRaw, err := vp.EmitARM64ALPNEON()
	if err != nil {
		t.Fatal(err)
	}
	var in EvalInput
	in.RowCount = len(raw)
	in.CompressedCols[0] = packed
	in.ALPScale[0] = -1.0 // yields 3,2,1,-0.0,-1,-2,-3 (exercises -0.0 bailout!)
	sjVerifyAndRun(t, "alp-neon-negzero-bail", vp, neWords, neRaw, &in, len(raw), true)

	// Test FloatFast mode on ALP NEON.
	fastP := neg0P
	fastP.Sink = SinkSumF64
	fastP.FloatMode = FloatFast
	fastVP, err := VerifyIR(&fastP)
	if err != nil {
		t.Fatal(err)
	}
	fastWords, fastRaw, err := fastVP.EmitARM64ALPNEON()
	if err != nil {
		t.Fatal(err)
	}
	sjVerifyAndRun(t, "alp-neon-fast", fastVP, fastWords, fastRaw, &in, len(raw), true)

	// Unsupported shape: no ALP node.
	var b2 Builder
	b2.Reset(1)
	c := b2.F64Col(0)
	noALP, err := b2.Program(SinkSumF64, -1, c)
	if err != nil {
		t.Fatal(err)
	}
	noALPVP, err := VerifyIR(&noALP)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := noALPVP.EmitARM64ALPNEON(); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("expected ErrUnsupported for non-ALP program, got %v", err)
	}

	// Unsupported sink for ALP NEON.
	projP, err := b.Program(SinkProjectF64, -1, alp)
	if err != nil {
		t.Fatal(err)
	}
	projVP, err := VerifyIR(&projP)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := projVP.EmitARM64ALPNEON(); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("expected ErrUnsupported for SinkProjectF64, got %v", err)
	}

	// Unsupported shape: ALP with hash probe.
	var b3 Builder
	b3.Reset(2)
	k := b3.Col(0)
	hp := b3.Emit(BloomProbe(0, k))
	a := b3.Emit(ColRefALP(1, 8, 0))
	mixP, err := b3.Program(SinkSumF64, hp, a)
	if err != nil {
		t.Fatal(err)
	}
	mixVP, err := VerifyIR(&mixP)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := mixVP.EmitARM64ALPNEON(); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("expected ErrUnsupported for ALP+Bloom, got %v", err)
	}
}

func TestARM64StarJoinALPWithF64Predicates(t *testing.T) {
	// Combine OpBloomProbe, OpHashProbeSlotI64, OpColRefALP, OpF64Mul, OpF64Between,
	// OpF64Min2, OpF64Max2, OpF64Select, OpF64Coalesce, OpF64IsNull, OpF64IsNotNull.
	n := 65
	keys := make([]int64, n)
	rawALP := make([]uint64, n)
	for r := range n {
		keys[r] = int64(r)
		rawALP[r] = uint64(r)
	}
	pk, pv, po := BuildHashProbeTable([]int64{0, 1, 2, 3, 10, 20, 30, 63, 64}, []int64{2, 4, 6, 8, 10, 12, 14, 16, 18})
	bb, bm := BuildBlockedBloom([]int64{0, 1, 2, 3, 10, 20, 30, 63, 64})
	packed := packUintRows(rawALP, 8)
	excBM := make([]uint64, (n+63)>>6)
	excVals := make([]float64, n)
	excBM[0] |= 1 << 2
	excVals[2] = math.NaN()
	excBM[1] |= 1 // row 64
	excVals[64] = 999.5

	var b Builder
	b.Reset(2)
	k := b.Col(0)
	bl := b.Emit(BloomProbe(0, k))
	pay := b.Emit(HashProbeSlotI64(0, k))
	payF := b.Unary(OpI64ToF64, pay)
	alp := b.Emit(ColRefALP(1, 8, 1))
	prod := b.Binary(OpF64Mul, alp, payF)
	lo := b.ConstF64(0.0)
	hi := b.ConstF64(1000.0)
	btw := b.Ternary(OpF64Between, prod, lo, hi)
	filt := b.Binary(OpAnd, bl, btw)
	fallback := b.ConstF64(-1.0)
	coal := b.Binary(OpF64Coalesce, prod, fallback)
	isNN := b.Unary(OpF64IsNotNull, prod)
	sel := b.Ternary(OpF64Select, isNN, coal, fallback)
	val := b.Binary(OpF64Min2, sel, b.ConstF64(500.0))
	val = b.Binary(OpF64Max2, val, b.ConstF64(-5.0))

	p, err := b.Program(SinkMinMaxSumCountF64, filt, val)
	if err != nil {
		t.Fatal(err)
	}
	vp, err := VerifyIR(&p)
	if err != nil {
		t.Fatal(err)
	}
	words, raw, err := vp.EmitARM64StarJoin()
	if err != nil {
		t.Fatal(err)
	}
	var in EvalInput
	in.RowCount = n
	in.Cols[0] = keys
	in.CompressedCols[1] = packed
	in.ALPScale[1] = 0.5
	in.ALPExcBitmap[1] = excBM
	in.ALPExcVals[1] = excVals
	in.ProbeSlotKeys[0] = pk
	in.ProbeSlotVals[0] = pv
	in.ProbeSlotOccupied[0] = po
	in.BloomBlocks[0] = bb
	in.BloomBlockMask[0] = bm
	in.ColNulls[0] = []uint64{1 << 10, 0} // row 10 key is NULL

	sjVerifyAndRun(t, "starjoin-alp-f64-combined", vp, words, raw, &in, n, true)
}

func mustBuild(t *testing.T, fn func() (Program, error)) Program {
	t.Helper()
	p, err := fn()
	if err != nil {
		t.Fatal(err)
	}
	return p
}
