package exprjit

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/thesyncim/vibeexpr/jsonb"
)

var waveCRowCounts = []int{0, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257}

func makePrefixFreeFSSTTable() *FSSTTable {
	// Prefix-free symbols so greedy encoding has no cross-symbol boundary ambiguity.
	syms := []string{"ALPHA", "BETA_", "GAMMA", "DELTA", "ab", "cd", "ef", "00", "11"}
	var t FSSTTable
	for i, s := range syms {
		var buf [8]byte
		copy(buf[:], s)
		t.Syms[i] = binary.LittleEndian.Uint64(buf[:])
		t.Lens[i] = uint8(len(s))
	}
	t.NumSyms = len(syms)
	return &t
}

func makeAmbiguousFSSTTable() *FSSTTable {
	syms := []string{"a", "ab", "abc", "bc"}
	var t FSSTTable
	for i, s := range syms {
		var buf [8]byte
		copy(buf[:], s)
		t.Syms[i] = binary.LittleEndian.Uint64(buf[:])
		t.Lens[i] = uint8(len(s))
	}
	t.NumSyms = len(syms)
	return &t
}

func runFSSTKernel(t *testing.T, code []byte, col FSSTCol, starts, ends []int64, nulls, outMask []uint64, withMask bool) (uint64, []uint64) {
	t.Helper()
	rows := len(starts)
	p := &Program{NumCols: 2, FilterNode: -1, Sink: SinkFilterBitmask}
	in := EvalInput{RowCount: rows}
	in.Cols[0] = starts
	in.Cols[1] = ends
	in.CompressedCols[0] = col.Data
	in.ColNulls[0] = nulls
	in.ParamsI64[0] = int64(len(col.Data))
	if withMask {
		in.OutBitmask = outMask
	}
	var res EvalResult
	mem := newEmuMem(p, &in, &res)
	if err := runAMD64Emu(code, mem); err != nil {
		t.Fatalf("runAMD64Emu fsst rows=%d: %v", rows, err)
	}
	mem.syncResult(&res)
	return res.Count, in.OutBitmask
}

func TestAMD64WaveCFSSTMatch(t *testing.T) {
	table := makePrefixFreeFSSTTable()
	raw := []string{
		"",
		"ALPHA",
		"ALPHA!",
		"ALPHA_BETA_xyz",
		"BETA_",
		"BETA_!@#",
		"GAMMA",
		"abcd",
		"abcdef",
		"ab!z",
		"0011",
		"zzz",
		"ALPHA00",
	}

	// Build 257 rows covering empty, exact, prefix, and escaped suffixes.
	rows257 := make([][]byte, 257)
	nulls257 := make([]uint64, (257+63)>>6)
	for r := range 257 {
		rows257[r] = []byte(raw[r%len(raw)])
		if r%11 == 0 {
			nulls257[r>>6] |= uint64(1) << uint(r&63)
		}
	}
	colFull := EncodeFSST(table, rows257)

	patterns := []string{"", "ALPHA", "BETA_", "abcd", "ab", "0011", "GAMMA"}
	for _, lit := range patterns {
		pat := CompileFSSTPattern(table, []byte(lit))
		if len(lit) > 0 && !pat.Direct {
			t.Fatalf("expected Direct=true for %q", lit)
		}
		for _, prefix := range []bool{false, true} {
			code, err := EmitAMD64FSSTMatch(pat, prefix)
			if err != nil {
				t.Fatalf("EmitAMD64FSSTMatch(%q, prefix=%v): %v", lit, prefix, err)
			}
			if err := VerifyAMD64Code(code); err != nil {
				t.Fatalf("VerifyAMD64Code(%q, prefix=%v): %v", lit, prefix, err)
			}
			for _, n := range waveCRowCounts {
				sub := FSSTCol{Table: table, Data: colFull.Data, Offsets: colFull.Offsets[:n+1]}
				starts := make([]int64, n)
				ends := make([]int64, n)
				for r := range n {
					starts[r] = int64(sub.Offsets[r])
					ends[r] = int64(sub.Offsets[r+1])
				}
				for _, useNulls := range []bool{false, true} {
					var nl []uint64
					if useNulls {
						nl = nulls257
					}
					nWords := (n + 63) >> 6
					wantMask := make([]uint64, nWords)
					wantCnt, err := EvalFSSTMatchBatch(sub, pat, prefix, nl, wantMask)
					if err != nil {
						t.Fatal(err)
					}

					gotMask := make([]uint64, nWords)
					gotCnt, gotMask := runFSSTKernel(t, code, sub, starts, ends, nl, gotMask, true)
					if gotCnt != wantCnt || !slices.Equal(gotMask, wantMask) {
						t.Fatalf("fsst lit=%q prefix=%v n=%d nulls=%v: got=(%d,%#x) want=(%d,%#x)",
							lit, prefix, n, useNulls, gotCnt, gotMask, wantCnt, wantMask)
					}
					gotCntNoMask, _ := runFSSTKernel(t, code, sub, starts, ends, nl, nil, false)
					if gotCntNoMask != wantCnt {
						t.Fatalf("fsst no-mask lit=%q prefix=%v n=%d: got=%d want=%d", lit, prefix, n, gotCntNoMask, wantCnt)
					}
				}
			}
		}
	}

	// Verify malformed offsets (start < 0, end < start, end > dataLen) are rejected cleanly.
	pat := CompileFSSTPattern(table, []byte("ALPHA"))
	code, err := EmitAMD64FSSTMatch(pat, false)
	if err != nil {
		t.Fatalf("EmitAMD64FSSTMatch: %v", err)
	}
	smallCol := EncodeFSST(table, [][]byte{[]byte("ALPHA"), []byte("BETA_")})
	starts := []int64{-1, 1, 0, 0}
	ends := []int64{1, 0, int64(len(smallCol.Data) + 5), int64(smallCol.Offsets[1])}
	gotCnt, gotMask := runFSSTKernel(t, code, smallCol, starts, ends, nil, make([]uint64, 1), true)
	if gotCnt != 1 || gotMask[0] != (1<<3) {
		t.Fatalf("fsst bounds guard: got=(%d,%#x) want=(1,0x8)", gotCnt, gotMask[0])
	}

	// Non-direct pattern (escape required) and oversized pattern must return ErrUnsupported.
	nonDirect := CompileFSSTPattern(table, []byte("ALPHA!"))
	if nonDirect.Direct {
		t.Fatal("expected Direct=false for escaped pattern")
	}
	if _, err := EmitAMD64FSSTMatch(nonDirect, false); err != ErrUnsupported {
		t.Fatalf("expected ErrUnsupported for non-direct pattern, got %v", err)
	}
	longPat := FSSTPattern{Literal: make([]byte, MaxFSSTDirectLen+1), Compressed: make([]byte, MaxFSSTDirectLen+1), Direct: true}
	if _, err := EmitAMD64FSSTMatch(longPat, true); err != ErrUnsupported {
		t.Fatalf("expected ErrUnsupported for oversized pattern, got %v", err)
	}

	// Verify EvalFSSTMatchFast matches evalFSSTMatch bit-for-bit on ambiguous symbols & manual escapes.
	amb := makeAmbiguousFSSTTable()
	manualData := []byte{
		0,                                        // "a"
		1,                                        // "ab"
		FSSTEscapeCode, 'a', FSSTEscapeCode, 'b', // manual escaped "ab"
		FSSTEscapeCode,         // truncated escape
		0, FSSTEscapeCode, 'b', // "a" + escaped 'b'
	}
	manualOffsets := []uint32{0, 1, 2, 6, 7, 10}
	manualCol := FSSTCol{Table: amb, Data: manualData, Offsets: manualOffsets}
	for _, lit := range []string{"", "a", "ab", "abc", "b"} {
		p := CompileFSSTPattern(amb, []byte(lit))
		for _, prefix := range []bool{false, true} {
			for r := -1; r <= len(manualOffsets); r++ {
				got := EvalFSSTMatchFast(manualCol, p, r, prefix)
				want := evalFSSTMatch(manualCol, p, r, prefix)
				if got != want {
					t.Fatalf("EvalFSSTMatchFast lit=%q prefix=%v r=%d: got=%v want=%v", lit, prefix, r, got, want)
				}
			}
		}
	}

	// Verify zero heap allocations on fast wrappers.
	if allocs := testing.AllocsPerRun(100, func() {
		_ = EvalFSSTMatchFast(colFull, pat, 1, true)
	}); allocs != 0 {
		t.Fatalf("EvalFSSTMatchFast allocated %.1f times", allocs)
	}
}

func TestAMD64WaveCJSONBFast(t *testing.T) {
	docs := []string{
		fmt.Sprintf(`{"i":0,"f":0.0}`),
		fmt.Sprintf(`{"i":%d,"f":-0.0}`, math.MinInt64),
		fmt.Sprintf(`{"i":%d,"f":123.456}`, math.MaxInt64),
		`{"i":-42,"f":-3.25}`,
		`{"i":"not_int","f":"not_float"}`,
		`{}`,
		`[1,2,3]`,
		`{"other":99}`,
	}
	var data []byte
	offsets := make([]uint32, len(docs)+1)
	for i, s := range docs {
		offsets[i] = uint32(len(data))
		enc, err := jsonb.Encode(nil, []byte(s))
		if err != nil {
			t.Fatalf("jsonb.Encode(%s): %v", s, err)
		}
		data = append(data, enc...)
	}
	offsets[len(docs)] = uint32(len(data))
	col := JSONBCol{Data: data, Offsets: offsets}
	keys := [][]byte{[]byte("i"), []byte("f"), []byte("missing"), []byte("other")}

	for _, key := range keys {
		for r := -1; r <= len(docs); r++ {
			gi, gok := EvalJSONBGetI64Fast(col, r, key)
			wi, wok := evalJSONBGetI64(col, r, key)
			if gi != wi || gok != wok {
				t.Fatalf("JSONBGetI64 key=%q r=%d: got=(%d,%v) want=(%d,%v)", key, r, gi, gok, wi, wok)
			}
			gf, gfok := EvalJSONBGetF64Fast(col, r, key)
			wf, wfok := evalJSONBGetF64(col, r, key)
			if math.Float64bits(gf) != math.Float64bits(wf) || gfok != wfok {
				t.Fatalf("JSONBGetF64 key=%q r=%d: got=(%g,%v) want=(%g,%v)", key, r, gf, gfok, wf, wfok)
			}
		}
	}

	keyI := []byte("i")
	keyF := []byte("f")
	if allocs := testing.AllocsPerRun(100, func() {
		_, _ = EvalJSONBGetI64Fast(col, 2, keyI)
		_, _ = EvalJSONBGetF64Fast(col, 3, keyF)
	}); allocs != 0 {
		t.Fatalf("JSONB fast wrappers allocated %.1f times", allocs)
	}
}

func runByteSliceKernel(t *testing.T, code []byte, col ByteSliceCol, rows int) (uint64, []uint64) {
	t.Helper()
	nWords := (rows + 63) >> 6
	p := &Program{NumCols: ByteSlicePlanes, FilterNode: -1, Sink: SinkFilterBitmask}
	in := EvalInput{RowCount: rows, OutBitmask: make([]uint64, nWords)}
	for pl := range ByteSlicePlanes {
		in.CompressedCols[pl] = col.Planes[pl][:rows]
	}
	var res EvalResult
	mem := newEmuMem(p, &in, &res)
	if err := runAMD64Emu(code, mem); err != nil {
		t.Fatalf("runAMD64Emu byteslice rows=%d: %v", rows, err)
	}
	mem.syncResult(&res)
	return res.Count, in.OutBitmask
}

func TestAMD64WaveCByteSliceRange(t *testing.T) {
	rng := rand.New(rand.NewPCG(42, 99))
	const maxRows = 257
	vals := make([]uint64, maxRows)
	edges := []uint64{
		0, 1, 2, 0xFF, 0x100, 0xFFFF,
		0x0000_0000_FFFF_FFFF,
		0x0102_0304_0506_0708,
		0x0102_0304_0506_0709,
		0x0102_0304_05FF_FFFF,
		0x0102_0304_FF00_0000,
		0x7FFF_FFFF_FFFF_FFFF,
		0x8000_0000_0000_0000,
		0x8000_0000_0000_0001,
		0xFFFF_FFFF_FFFF_FFFE,
		math.MaxUint64,
	}
	for r := range maxRows {
		if r < len(edges) {
			vals[r] = edges[r]
		} else if r%3 == 0 {
			// Share upper bytes to stress eqLo/eqHi chains down to plane 0.
			vals[r] = 0x0102_0304_0000_0000 | uint64(rng.Uint32())
		} else {
			vals[r] = rng.Uint64()
		}
	}
	colU := EncodeByteSliceUint64(vals)

	type boundCase struct {
		name           string
		lo, hi         uint64
		loIncl, hiIncl bool
	}
	cases := []boundCase{
		{"full", 0, math.MaxUint64, true, true},
		{"empty_inv", 10, 5, true, true},
		{"empty_lo_max", math.MaxUint64, math.MaxUint64, false, true},
		{"empty_hi_zero", 0, 0, true, false},
		{"empty_excl_pt", 42, 42, false, false},
		{"point_zero", 0, 0, true, true},
		{"point_max", math.MaxUint64, math.MaxUint64, true, true},
		{"point_mid", 0x0102_0304_0506_0708, 0x0102_0304_0506_0708, true, true},
		{"shared_msb_p0", 0x0102_0304_0506_0708, 0x0102_0304_0506_070A, true, true},
		{"eqlo_zero_eqhi_ff", 0x0102_0000_0000_0000, 0x0102_FFFF_FFFF_FFFF, true, true},
		{"eqlo_excl_ff", 0x0102_0304_05FF_FFFF, 0x0102_0304_FF00_0000, false, false},
		{"cross_sign_bit", 0x7FFF_FFFF_FFFF_FFFE, 0x8000_0000_0000_0001, true, true},
		{"half_open_lo", 0x0102_0304_0000_0000, 0x0102_0304_FFFF_FFFF, false, true},
		{"half_open_hi", 0x0102_0304_0000_0000, 0x0102_0304_FFFF_FFFF, true, false},
	}

	for _, tc := range cases {
		code, err := EmitAMD64ByteSliceRange(tc.lo, tc.hi, tc.loIncl, tc.hiIncl)
		if err != nil {
			t.Fatalf("%s emit: %v", tc.name, err)
		}
		if err := VerifyAMD64Code(code); err != nil {
			t.Fatalf("%s verify: %v", tc.name, err)
		}
		for _, n := range waveCRowCounts {
			sub := ByteSliceCol{NumRows: n}
			for pl := range ByteSlicePlanes {
				sub.Planes[pl] = colU.Planes[pl][:n]
			}
			wantMask := make([]uint64, (n+63)>>6)
			wantCnt, err := EvalByteSliceRange(sub, tc.lo, tc.hi, tc.loIncl, tc.hiIncl, wantMask)
			if err != nil {
				t.Fatalf("%s eval n=%d: %v", tc.name, n, err)
			}
			gotCnt, gotMask := runByteSliceKernel(t, code, sub, n)
			if gotCnt != wantCnt || !slices.Equal(gotMask, wantMask) {
				t.Fatalf("%s n=%d: got=(%d,%#x) want=(%d,%#x)", tc.name, n, gotCnt, gotMask, wantCnt, wantMask)
			}
		}
	}

	// Signed int64 round-trip via ByteSliceRangeBoundsI64.
	signedVals := make([]int64, 65)
	sEdges := []int64{math.MinInt64, math.MinInt64 + 1, -100, -1, 0, 1, 100, math.MaxInt64 - 1, math.MaxInt64}
	for r := range signedVals {
		signedVals[r] = sEdges[r%len(sEdges)]
	}
	colS := EncodeByteSliceInt64(signedVals)
	for _, pair := range [][2]int64{{math.MinInt64, -1}, {-1, 1}, {0, math.MaxInt64}, {math.MinInt64, math.MaxInt64}} {
		lo, hi := ByteSliceRangeBoundsI64(pair[0], pair[1])
		code, err := EmitAMD64ByteSliceRange(lo, hi, true, true)
		if err != nil {
			t.Fatalf("signed emit %v: %v", pair, err)
		}
		wantMask := make([]uint64, (len(signedVals)+63)>>6)
		wantCnt, err := EvalByteSliceRange(colS, lo, hi, true, true, wantMask)
		if err != nil {
			t.Fatalf("signed eval %v: %v", pair, err)
		}
		gotCnt, gotMask := runByteSliceKernel(t, code, colS, len(signedVals))
		if gotCnt != wantCnt || !slices.Equal(gotMask, wantMask) {
			t.Fatalf("signed %v: got=(%d,%#x) want=(%d,%#x)", pair, gotCnt, gotMask, wantCnt, wantMask)
		}
	}

	// Randomized differential check (200 random ranges).
	for iter := range 200 {
		lo, hi := rng.Uint64(), rng.Uint64()
		if rng.IntN(3) == 0 && lo > hi {
			lo, hi = hi, lo
		}
		loIncl, hiIncl := rng.IntN(2) == 0, rng.IntN(2) == 0
		code, err := EmitAMD64ByteSliceRange(lo, hi, loIncl, hiIncl)
		if err != nil {
			t.Fatalf("fuzz %d emit: %v", iter, err)
		}
		wantMask := make([]uint64, (maxRows+63)>>6)
		wantCnt, err := EvalByteSliceRange(colU, lo, hi, loIncl, hiIncl, wantMask)
		if err != nil {
			t.Fatalf("fuzz %d eval: %v", iter, err)
		}
		gotCnt, gotMask := runByteSliceKernel(t, code, colU, maxRows)
		if gotCnt != wantCnt || !slices.Equal(gotMask, wantMask) {
			t.Fatalf("fuzz %d [%#x,%#x] (%v,%v): got=(%d,%#x) want=(%d,%#x)",
				iter, lo, hi, loIncl, hiIncl, gotCnt, gotMask, wantCnt, wantMask)
		}
	}
}

func runRLEAggKernel(t *testing.T, code []byte, vals, validLens []int64) (EvalResult, bool) {
	t.Helper()
	p := &Program{NumCols: 2, FilterNode: -1, Sink: SinkMinMaxSumCount}
	in := EvalInput{RowCount: len(vals)}
	in.Cols[0] = vals
	in.Cols[1] = validLens
	var res EvalResult
	mem := newEmuMem(p, &in, &res)
	if err := runAMD64Emu(code, mem); err != nil {
		t.Fatalf("runAMD64Emu rle runs=%d: %v", len(vals), err)
	}
	mem.syncResult(&res)
	return res, res.HashOverflow
}

func TestAMD64WaveCRLEAgg(t *testing.T) {
	code, err := EmitAMD64RLEAgg()
	if err != nil {
		t.Fatalf("EmitAMD64RLEAgg: %v", err)
	}
	if err := VerifyAMD64Code(code); err != nil {
		t.Fatalf("VerifyAMD64Code rle: %v", err)
	}

	edgeCases := []struct {
		name  string
		vals  []int64
		lens  []uint32
		nulls []uint64
	}{
		{"empty", nil, nil, nil},
		{"single_min", []int64{math.MinInt64}, []uint32{1}, nil},
		{"single_max", []int64{math.MaxInt64}, []uint32{1}, nil},
		{"mul_ovf_min2", []int64{math.MinInt64}, []uint32{2}, nil},
		{"mul_ovf_min3", []int64{math.MinInt64}, []uint32{3}, nil},
		{"mul_ovf_max2", []int64{math.MaxInt64}, []uint32{2}, nil},
		{"add_ovf_pos", []int64{math.MaxInt64, 1}, []uint32{1, 1}, nil},
		{"add_ovf_neg", []int64{math.MinInt64, -1}, []uint32{1, 1}, nil},
		{"cancel_no_ovf", []int64{math.MinInt64, math.MaxInt64, 1}, []uint32{1, 1, 1}, nil},
		{"zero_valid_no_ovf", []int64{math.MinInt64, 42}, []uint32{2, 3}, []uint64{0b11}},
		{"all_null", []int64{math.MinInt64, math.MaxInt64}, []uint32{3, 4}, []uint64{0b111_1111}},
		{"partial_nulls", []int64{-10, 0, 15, -3}, []uint32{5, 10, 7, 3}, []uint64{0b10101_00011_11100_10010}},
	}

	for _, tc := range edgeCases {
		total := 0
		for _, rl := range tc.lens {
			total += int(rl)
		}
		col := RLECol{Values: tc.vals, RunLens: tc.lens, TotalRows: total}
		wantRes, wantOvf, err := EvalRLEAgg(col, tc.nulls)
		if err != nil {
			t.Fatalf("%s EvalRLEAgg: %v", tc.name, err)
		}
		validLens, err := PackRLEValidLens(col, tc.nulls, nil)
		if err != nil {
			t.Fatalf("%s PackRLEValidLens: %v", tc.name, err)
		}
		gotRes, gotOvf := runRLEAggKernel(t, code, col.Values, validLens)
		gotRes.HashOverflow = false
		if gotRes != wantRes || gotOvf != wantOvf {
			t.Fatalf("%s: got=(%+v, ovf=%v) want=(%+v, ovf=%v)", tc.name, gotRes, gotOvf, wantRes, wantOvf)
		}
	}

	// Verify all required run counts including non-power-of-two boundaries.
	rng := rand.New(rand.NewPCG(77, 88))
	for _, nRuns := range waveCRowCounts {
		vals := make([]int64, nRuns)
		lens := make([]uint32, nRuns)
		total := 0
		for i := range nRuns {
			vals[i] = int64(rng.IntN(201) - 100)
			rl := uint32(1 + rng.IntN(17))
			lens[i] = rl
			total += int(rl)
		}
		nulls := make([]uint64, (total+63)>>6)
		for r := range total {
			if rng.IntN(5) == 0 {
				nulls[r>>6] |= uint64(1) << uint(r&63)
			}
		}
		col := RLECol{Values: vals, RunLens: lens, TotalRows: total}
		wantRes, wantOvf, err := EvalRLEAgg(col, nulls)
		if err != nil {
			t.Fatalf("runs=%d EvalRLEAgg: %v", nRuns, err)
		}
		validLens, err := PackRLEValidLens(col, nulls, make([]int64, nRuns))
		if err != nil {
			t.Fatalf("runs=%d PackRLEValidLens: %v", nRuns, err)
		}
		gotRes, gotOvf := runRLEAggKernel(t, code, vals, validLens)
		gotRes.HashOverflow = false
		if gotRes != wantRes || gotOvf != wantOvf {
			t.Fatalf("runs=%d: got=(%+v, ovf=%v) want=(%+v, ovf=%v)", nRuns, gotRes, gotOvf, wantRes, wantOvf)
		}
	}

	// PackRLEValidLens must allocate zero bytes when dst is pre-sized.
	col := RLECol{Values: []int64{1, 2, 3, 4}, RunLens: []uint32{5, 6, 7, 8}, TotalRows: 26}
	dst := make([]int64, 4)
	if allocs := testing.AllocsPerRun(100, func() {
		_, _ = PackRLEValidLens(col, nil, dst)
	}); allocs != 0 {
		t.Fatalf("PackRLEValidLens allocated %.1f times", allocs)
	}
}

func TestAMD64WaveCRadixHash(t *testing.T) {
	edges := []int64{0, 1, -1, 42, -42, 0x123456789ABCDEF, math.MinInt64, math.MaxInt64}
	rng := rand.New(rand.NewPCG(123, 456))
	keys257 := make([]int64, 257)
	for i := range keys257 {
		if i < len(edges) {
			keys257[i] = edges[i]
		} else {
			keys257[i] = int64(rng.Uint64())
		}
	}

	shifts := []uint8{0, 1, 7, 16, 32, 56, 63, 64, 65}
	masks := []uint64{0, 1, 0xF, 0xFF, 0xFFFF, math.MaxUint64}

	for _, shift := range shifts {
		for _, mask := range masks {
			code, err := EmitAMD64RadixHash(shift, mask)
			if err != nil {
				t.Fatalf("EmitAMD64RadixHash(shift=%d, mask=%#x): %v", shift, mask, err)
			}
			if err := VerifyAMD64Code(code); err != nil {
				t.Fatalf("VerifyAMD64Code(shift=%d, mask=%#x): %v", shift, mask, err)
			}
			for _, n := range waveCRowCounts {
				p := &Program{NumCols: 1, FilterNode: -1, Sink: SinkProjectI64}
				out := make([]int64, n)
				in := EvalInput{RowCount: n, OutI64: out}
				in.Cols[0] = keys257[:n]
				var res EvalResult
				mem := newEmuMem(p, &in, &res)
				if err := runAMD64Emu(code, mem); err != nil {
					t.Fatalf("runAMD64Emu radix shift=%d mask=%#x n=%d: %v", shift, mask, n, err)
				}
				mem.syncResult(&res)
				if int(res.Count) != n {
					t.Fatalf("radix count got=%d want=%d", res.Count, n)
				}
				for i, k := range keys257[:n] {
					want := int64((HashMix64(uint64(k)) >> shift) & mask)
					if out[i] != want {
						t.Fatalf("radix shift=%d mask=%#x n=%d i=%d k=%d: got=%#x want=%#x",
							shift, mask, n, i, k, uint64(out[i]), uint64(want))
					}
				}
			}
		}
	}
}
