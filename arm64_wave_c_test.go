package exprjit

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/thesyncim/vibeexpr/jsonb"
)

var waveCBoundaryRows = []int{0, 1, 7, 15, 16, 17, 63, 64, 65, 257}

func uint32sToLEBytes(src []uint32) []byte {
	out := make([]byte, len(src)*4)
	for i, v := range src {
		binary.LittleEndian.PutUint32(out[i*4:], v)
	}
	return out
}

func setEmuColHasNull(m *a64EmuMem, in *EvalInput) {
	var mask uint64
	for c := range MaxCols {
		if len(in.ColNulls[c]) > 0 {
			mask |= uint64(1) << uint(c)
		}
	}
	binary.LittleEndian.PutUint64(m.args[offColHasNull:], mask)
}

func makeWaveCNulls(n int, seed uint64, pct int) []uint64 {
	if n == 0 {
		return nil
	}
	rng := rand.New(rand.NewPCG(seed, seed^0x9e3779b97f4a7c15))
	bm := make([]uint64, (n+63)>>6)
	for r := range n {
		if rng.IntN(100) < pct {
			bm[r>>6] |= uint64(1) << uint(r&63)
		}
	}
	return bm
}

func makeWaveCFSSTTable() *FSSTTable {
	t := &FSSTTable{}
	syms := []string{"http", "://", "www.", "example", ".com", "/api", "/v1", "ok", "err", "a", "b", "c", "123", "xyz"}
	for i, s := range syms {
		var buf [8]byte
		copy(buf[:], s)
		t.Syms[i] = binary.LittleEndian.Uint64(buf[:])
		t.Lens[i] = uint8(len(s))
	}
	t.NumSyms = len(syms)
	return t
}

func makeWaveCJSONBCol(docs [][]byte) JSONBCol {
	offsets := make([]uint32, len(docs)+1)
	var data []byte
	for i, d := range docs {
		offsets[i] = uint32(len(data))
		data = append(data, d...)
	}
	offsets[len(docs)] = uint32(len(data))
	return JSONBCol{Data: data, Offsets: offsets}
}

func TestARM64WaveCVerifyAllEmitters(t *testing.T) {
	// FSST direct patterns of varying lengths.
	for _, n := range []int{1, 2, 4, 8, 15, 32} {
		comp := make([]byte, n)
		for i := range comp {
			comp[i] = byte(i)
		}
		pat := FSSTPattern{Literal: comp, Compressed: comp, Direct: true}
		for _, prefix := range []bool{false, true} {
			words, raw, err := EmitARM64FSSTMatch(pat, prefix)
			if err != nil {
				t.Fatalf("EmitARM64FSSTMatch(len=%d, prefix=%v): %v", n, prefix, err)
			}
			if len(raw) != len(words)*4 {
				t.Fatalf("unexpected raw length: %d vs %d", len(raw), len(words)*4)
			}
			if err := VerifyARM64Code(words); err != nil {
				t.Fatalf("VerifyARM64Code FSST(len=%d, prefix=%v): %v", n, prefix, err)
			}
		}
	}
	// Non-direct, empty, and oversized FSST patterns must reject cleanly.
	if _, _, err := EmitARM64FSSTMatch(FSSTPattern{Direct: false, Compressed: []byte{1}}, false); err != ErrUnsupported {
		t.Fatalf("expected ErrUnsupported for non-direct FSST, got %v", err)
	}
	if _, _, err := EmitARM64FSSTMatch(FSSTPattern{Direct: true}, false); err != ErrUnsupported {
		t.Fatalf("expected ErrUnsupported for empty FSST, got %v", err)
	}
	if _, _, err := EmitARM64FSSTMatch(FSSTPattern{Direct: true, Compressed: make([]byte, maxARM64FSSTPatternBytes+1)}, false); err != ErrUnsupported {
		t.Fatalf("expected ErrUnsupported for oversized FSST, got %v", err)
	}

	// ByteSlice 16-wide NEON kernel.
	if words, raw, err := EmitARM64ByteSliceRange16(); err != nil {
		t.Fatalf("EmitARM64ByteSliceRange16: %v", err)
	} else if len(raw) != len(words)*4 {
		t.Fatalf("unexpected byteslice raw length: %d vs %d", len(raw), len(words)*4)
	} else if err := VerifyARM64Code(words); err != nil {
		t.Fatalf("VerifyARM64Code ByteSlice: %v", err)
	}

	// RLE run-multiplicity aggregation kernel.
	if words, raw, err := EmitARM64RLEAgg(); err != nil {
		t.Fatalf("EmitARM64RLEAgg: %v", err)
	} else if len(raw) != len(words)*4 {
		t.Fatalf("unexpected rle raw length: %d vs %d", len(raw), len(words)*4)
	} else if err := VerifyARM64Code(words); err != nil {
		t.Fatalf("VerifyARM64Code RLE: %v", err)
	}

	// Radix scatter helper.
	for _, shift := range []uint8{0, 1, 8, 32, 63} {
		for _, rbits := range []uint8{1, 4, 8} {
			words, raw, err := EmitARM64RadixScatter(shift, rbits)
			if err != nil {
				t.Fatalf("EmitARM64RadixScatter(shift=%d, bits=%d): %v", shift, rbits, err)
			}
			if len(raw) != len(words)*4 {
				t.Fatalf("unexpected radix raw length: %d vs %d", len(raw), len(words)*4)
			}
			if err := VerifyARM64Code(words); err != nil {
				t.Fatalf("VerifyARM64Code Radix(shift=%d, bits=%d): %v", shift, rbits, err)
			}
		}
	}
	if _, _, err := EmitARM64RadixScatter(0, 0); err != ErrBounds {
		t.Fatalf("expected ErrBounds for radixBits=0, got %v", err)
	}
	if _, _, err := EmitARM64RadixScatter(0, 9); err != ErrBounds {
		t.Fatalf("expected ErrBounds for radixBits=9, got %v", err)
	}
	if _, _, err := EmitARM64RadixScatter(64, 4); err != ErrBounds {
		t.Fatalf("expected ErrBounds for shift=64, got %v", err)
	}
}

func TestARM64WaveCFSSTParity(t *testing.T) {
	table := makeWaveCFSSTTable()
	corpus := [][]byte{
		[]byte("https://www.example.com/api/v1"),
		[]byte("http://www.example.com/api/v1"),
		[]byte("http://www.example.com/api"),
		[]byte("http://www.example.com/err"),
		[]byte("http://www.example.com/ok"),
		[]byte("http://other.com/api"),
		[]byte("a"),
		[]byte(""),
		[]byte("zz_escape_http://www.example.com"),
		[]byte("http://www.example.com/api_z"),
	}
	literals := [][]byte{
		[]byte("http://www.example.com/api"),
		[]byte("http://"),
		[]byte("a"),
		[]byte("zz"), // non-direct (contains escaped bytes)
		[]byte(""),   // empty pattern
	}

	wrapperProg := &Program{
		NumCols: 2,
		Nodes: []Node{
			{Op: OpColRefBitPacked, Col: 0, Mask: 8, A: -1, B: -1, C: -1},
			{Op: OpColRefBitPacked, Col: 1, Mask: 8, A: -1, B: -1, C: -1},
		},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkProjectI64,
	}
	vpWrap, err := VerifyIR(wrapperProg)
	if err != nil {
		t.Fatalf("VerifyIR wrapper: %v", err)
	}

	for _, n := range waveCBoundaryRows {
		rows := make([][]byte, n)
		for r := range n {
			rows[r] = corpus[r%len(corpus)]
		}
		col := EncodeFSST(table, rows)
		// Inject a non-canonical all-escaped encoding of literal[0] to stress escape boundaries.
		if n > 3 {
			escaped := make([][]byte, n)
			copy(escaped, rows)
			col = EncodeFSST(table, escaped)
			lit0 := literals[0]
			escRow := make([]byte, 0, len(lit0)*2)
			for _, b := range lit0 {
				escRow = append(escRow, FSSTEscapeCode, b)
			}
			// Append escRow at row 2.
			var newData []byte
			newOffs := make([]uint32, n+1)
			for r := range n {
				newOffs[r] = uint32(len(newData))
				if r == 2 {
					newData = append(newData, escRow...)
				} else {
					newData = append(newData, col.Data[col.Offsets[r]:col.Offsets[r+1]]...)
				}
			}
			newOffs[n] = uint32(len(newData))
			col = FSSTCol{Table: table, Data: newData, Offsets: newOffs}
		}

		offsBytes := uint32sToLEBytes(col.Offsets)
		for _, withNull := range []bool{false, true} {
			var nulls []uint64
			if withNull {
				nulls = makeWaveCNulls(n, uint64(n*31+7), 20)
			}
			for _, lit := range literals {
				pat := CompileFSSTPattern(table, lit)
				for _, prefix := range []bool{false, true} {
					// 1) Pure-Go batch wrapper vs EvalInterpreted.
					op := OpColRefFSSTEq
					if prefix {
						op = OpColRefFSSTPrefix
					}
					irProg := &Program{
						NumCols:    1,
						Nodes:      []Node{{Op: op, Col: 0, Imm: 0, A: -1, B: -1, C: -1}},
						FilterNode: 0,
						ValueNode:  -1,
						GroupCol:   -1,
						Sink:       SinkFilterBitmask,
					}
					nWords := (n + 63) >> 6
					wantMask := make([]uint64, nWords)
					inInterp := EvalInput{
						RowCount:     n,
						Cols:         [MaxCols][]int64{0: make([]int64, n)},
						FSSTCols:     [MaxFSSTCols]FSSTCol{0: col},
						FSSTPatterns: [MaxFSSTCols]FSSTPattern{0: pat},
						OutBitmask:   wantMask,
					}
					if withNull {
						inInterp.ColNulls[0] = nulls
					}
					var resInterp EvalResult
					if err := EvalInterpreted(irProg, &inInterp, &resInterp); err != nil {
						t.Fatalf("EvalInterpreted FSST n=%d prefix=%v: %v", n, prefix, err)
					}
					gotMask := make([]uint64, nWords)
					gotCnt, err := EvalFSSTMatchBatch(col, pat, prefix, nulls, gotMask)
					if err != nil {
						t.Fatalf("EvalFSSTMatchBatch n=%d prefix=%v: %v", n, prefix, err)
					}
					if gotCnt != resInterp.Count {
						t.Fatalf("FSST batch count mismatch n=%d lit=%q prefix=%v null=%v: got=%d want=%d", n, lit, prefix, withNull, gotCnt, resInterp.Count)
					}
					for w := range nWords {
						if gotMask[w] != wantMask[w] {
							t.Fatalf("FSST batch mask[%d] mismatch n=%d lit=%q prefix=%v: got=%#x want=%#x", w, n, lit, prefix, gotMask[w], wantMask[w])
						}
					}

					// 2) Direct ARM64 kernel (emu + native M4 Max when on arm64).
					if !pat.Direct || len(pat.Compressed) == 0 || len(pat.Compressed) > maxARM64FSSTPatternBytes {
						continue
					}
					verifyFSSTARM64Case(t, wrapperProg, vpWrap, col, offsBytes, pat, lit, prefix, nulls, withNull, n)
				}
			}
		}
	}
}

func verifyFSSTARM64Case(
	t *testing.T,
	wrapperProg *Program,
	vpWrap *VerifiedProgram,
	col FSSTCol,
	offsBytes []byte,
	pat FSSTPattern,
	lit []byte,
	prefix bool,
	nulls []uint64,
	withNull bool,
	n int,
) {
	t.Helper()
	words, raw, err := EmitARM64FSSTMatch(pat, prefix)
	if err != nil {
		t.Fatalf("EmitARM64FSSTMatch: %v", err)
	}
	checkOut := func(mode string, out []int64, directCnt uint64) {
		t.Helper()
		var directSeen uint64
		for r := range n {
			isNull := withNull && len(nulls) > 0 && (nulls[r>>6]&(uint64(1)<<uint(r&63))) != 0
			wantHit := !isNull && evalFSSTMatch(col, pat, r, prefix)
			switch out[r] {
			case fsstARM64MatchFalse:
				if !isNull {
					t.Fatalf("%s FSST n=%d r=%d lit=%q prefix=%v: got 0 (NULL) for non-null row", mode, n, r, lit, prefix)
				}
			case fsstARM64MatchTrue:
				directSeen++
				if !wantHit {
					t.Fatalf("%s FSST n=%d r=%d lit=%q prefix=%v: false positive direct match", mode, n, r, lit, prefix)
				}
			case fsstARM64MatchFallback:
				if isNull {
					t.Fatalf("%s FSST n=%d r=%d lit=%q prefix=%v: got fallback for NULL row", mode, n, r, lit, prefix)
				}
			default:
				t.Fatalf("%s FSST unexpected status %d at r=%d", mode, out[r], r)
			}
		}
		if directCnt != directSeen {
			t.Fatalf("%s FSST direct count mismatch: got=%d want=%d", mode, directCnt, directSeen)
		}
	}

	outEmu := make([]int64, n)
	inEmu := EvalInput{RowCount: n, CompressedCols: [MaxCols][]byte{0: col.Data, 1: offsBytes}, OutI64: outEmu}
	if withNull {
		inEmu.ColNulls[0] = nulls
	}
	var resEmu EvalResult
	m := newARM64EmuMem(wrapperProg, &inEmu, &resEmu)
	setEmuColHasNull(m, &inEmu)
	if err := runARM64EmuMem(words, m); err != nil {
		t.Fatalf("runARM64EmuMem FSST: %v", err)
	}
	m.syncResult(&resEmu)
	checkOut("emu", outEmu, resEmu.Count)

	if runtime.GOARCH == "arm64" && n > 0 {
		outHW := make([]int64, n)
		inHW := EvalInput{RowCount: n, CompressedCols: [MaxCols][]byte{0: col.Data, 1: offsBytes}, OutI64: outHW}
		if withNull {
			inHW.ColNulls[0] = nulls
		}
		var resHW EvalResult
		var ranHW bool
		if err := runARM64NativePair(vpWrap, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			ranHW = true
			if err := eval(&inHW, &resHW); err != nil {
				t.Fatalf("native FSST eval: %v", err)
			}
		}); err != nil {
			t.Fatalf("runARM64NativePair FSST: %v", err)
		}
		if ranHW {
			checkOut("native", outHW, resHW.Count)
		}
	}
}

func TestARM64WaveCJSONBParityAndZeroAlloc(t *testing.T) {
	encDoc := func(s string) []byte {
		b, err := jsonb.Encode(nil, []byte(s))
		if err != nil {
			t.Fatalf("jsonb.Encode(%s): %v", s, err)
		}
		return b
	}
	// Construct a wide object forcing 2-byte offsets (>255 bytes).
	wide := `{"a":1,"long_key_target":42,"dec_val":123.456,"pad":"`
	for range 300 {
		wide += "x"
	}
	wide += `"}`

	rawDocs := [][]byte{
		encDoc(`{"i":0,"f":0.0}`),
		encDoc(`{"i":7,"f":7.5}`),
		encDoc(`{"i":15,"f":-12.25}`),
		encDoc(`{"i":-1,"f":1e20}`),
		encDoc(fmt.Sprintf(`{"i":%d,"f":3.141592653589793}`, int64(math.MinInt64))),
		encDoc(fmt.Sprintf(`{"i":%d,"f":12345678901234567890.25}`, int64(math.MaxInt64))),
		encDoc(`{"i":"str","f":true}`),
		encDoc(`{"i":null,"f":[]}`),
		encDoc(`{"other":99}`),
		encDoc(`{}`),
		encDoc(`[1,2,3]`),
		encDoc(`42`),
		encDoc(wide),
		{0x70, 0x05}, // corrupt truncated object
		{},           // empty bytes
	}
	keys := [][]byte{
		[]byte("i"),
		[]byte("f"),
		[]byte("long_key_target"),
		[]byte("dec_val"),
		[]byte("missing"),
		[]byte(""),
	}

	for _, n := range waveCBoundaryRows {
		docs := make([][]byte, n)
		for r := range n {
			docs[r] = rawDocs[r%len(rawDocs)]
		}
		col := makeWaveCJSONBCol(docs)
		nWords := (n + 63) >> 6
		for _, withNull := range []bool{false, true} {
			var nulls []uint64
			if withNull {
				nulls = makeWaveCNulls(n, uint64(n*13+5), 15)
			}
			for _, key := range keys {
				// I64 parity.
				outI := make([]int64, n)
				outNI := make([]uint64, nWords)
				gotCntI, err := EvalJSONBGetI64Batch(col, key, nulls, outI, outNI)
				if err != nil {
					t.Fatalf("EvalJSONBGetI64Batch: %v", err)
				}
				var wantCntI uint64
				for r := range n {
					isNull := withNull && len(nulls) > 0 && (nulls[r>>6]&(uint64(1)<<uint(r&63))) != 0
					var wantV int64
					var wantOK bool
					if !isNull {
						wantV, wantOK = evalJSONBGetI64(col, r, key)
					}
					gotNull := nWords > 0 && (outNI[r>>6]&(uint64(1)<<uint(r&63))) != 0
					if gotNull == wantOK {
						t.Fatalf("JSONB I64 null mismatch n=%d r=%d key=%q: gotNull=%v wantOK=%v", n, r, key, gotNull, wantOK)
					}
					if wantOK {
						wantCntI++
						if outI[r] != wantV {
							t.Fatalf("JSONB I64 val mismatch n=%d r=%d key=%q: got=%d want=%d", n, r, key, outI[r], wantV)
						}
					}
				}
				if gotCntI != wantCntI {
					t.Fatalf("JSONB I64 count mismatch: got=%d want=%d", gotCntI, wantCntI)
				}

				// F64 parity (exact IEEE-754 bits).
				outF := make([]float64, n)
				outNF := make([]uint64, nWords)
				gotCntF, err := EvalJSONBGetF64Batch(col, key, nulls, outF, outNF)
				if err != nil {
					t.Fatalf("EvalJSONBGetF64Batch: %v", err)
				}
				var wantCntF uint64
				for r := range n {
					isNull := withNull && len(nulls) > 0 && (nulls[r>>6]&(uint64(1)<<uint(r&63))) != 0
					var wantV float64
					var wantOK bool
					if !isNull {
						wantV, wantOK = evalJSONBGetF64(col, r, key)
					}
					gotNull := nWords > 0 && (outNF[r>>6]&(uint64(1)<<uint(r&63))) != 0
					if gotNull == wantOK {
						t.Fatalf("JSONB F64 null mismatch n=%d r=%d key=%q: gotNull=%v wantOK=%v", n, r, key, gotNull, wantOK)
					}
					if wantOK {
						wantCntF++
						if math.Float64bits(outF[r]) != math.Float64bits(wantV) {
							t.Fatalf("JSONB F64 bits mismatch n=%d r=%d key=%q: got=%x want=%x", n, r, key, math.Float64bits(outF[r]), math.Float64bits(wantV))
						}
					}
				}
				if gotCntF != wantCntF {
					t.Fatalf("JSONB F64 count mismatch: got=%d want=%d", gotCntF, wantCntF)
				}
			}
		}
	}

	// Zero-alloc verification on hot inline JSONB lookups.
	docs := make([][]byte, 256)
	for r := range docs {
		docs[r] = rawDocs[r%6] // smallint, int64, scaled float
	}
	col := makeWaveCJSONBCol(docs)
	outI := make([]int64, 256)
	outF := make([]float64, 256)
	outN := make([]uint64, 4)
	kI := []byte("i")
	kF := []byte("f")
	allocsI := testing.AllocsPerRun(50, func() {
		_, _ = EvalJSONBGetI64Batch(col, kI, nil, outI, outN)
	})
	allocsF := testing.AllocsPerRun(50, func() {
		_, _ = EvalJSONBGetF64Batch(col, kF, nil, outF, outN)
	})
	if allocsI != 0 {
		t.Fatalf("EvalJSONBGetI64Batch allocated %.1f allocs/run", allocsI)
	}
	if allocsF != 0 {
		t.Fatalf("EvalJSONBGetF64Batch allocated %.1f allocs/run", allocsF)
	}
}

func TestARM64WaveCByteSliceRangeParity(t *testing.T) {
	words, raw, err := EmitARM64ByteSliceRange16()
	if err != nil {
		t.Fatalf("EmitARM64ByteSliceRange16: %v", err)
	}
	if err := VerifyARM64Code(words); err != nil {
		t.Fatalf("VerifyARM64Code: %v", err)
	}

	var nodes []Node
	for p := range ByteSlicePlanes {
		nodes = append(nodes, Node{Op: OpColRefBitPacked, Col: uint8(p), Mask: 8, A: -1, B: -1, C: -1})
	}
	nodes = append(nodes,
		Node{Op: OpParamI64, Imm: 0, A: -1, B: -1, C: -1},
		Node{Op: OpParamI64, Imm: 1, A: -1, B: -1, C: -1},
		Binary(OpEq, 0, ByteSlicePlanes),
	)
	wrapperProg := &Program{
		NumCols:    ByteSlicePlanes,
		Nodes:      nodes,
		FilterNode: ByteSlicePlanes + 2,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkFilterBitmask,
	}
	vpWrap, err := VerifyIR(wrapperProg)
	if err != nil {
		t.Fatalf("VerifyIR wrapper: %v", err)
	}

	const signBit = uint64(1) << 63
	type rangeCase struct {
		lo, hi         uint64
		loIncl, hiIncl bool
	}
	cases := []rangeCase{
		{0, math.MaxUint64, true, true},
		{0, 0, true, true},
		{0, 0, true, false},
		{math.MaxUint64, math.MaxUint64, true, true},
		{math.MaxUint64, math.MaxUint64, false, true},
		{100, 50, true, true}, // empty
		{signBit - 5, signBit + 5, true, true},
		{signBit - 1, signBit, true, true}, // signed -1..0
		{0x0102030405060708, 0x01020304050607FF, true, true},
		{0x0102030405060708, 0x01020304050607FF, false, false},
		{0xF000000000000000, 0xFF00000000000000, true, true},
		{0x0000000000000000, 0x00FFFFFFFFFFFFFF, true, true},
	}

	rng := rand.New(rand.NewPCG(20261229, 0xBEEF))
	for _, n := range waveCBoundaryRows {
		signedVals := make([]int64, n)
		for r := range n {
			switch r % 16 {
			case 0:
				signedVals[r] = math.MinInt64
			case 1:
				signedVals[r] = -1
			case 2:
				signedVals[r] = 0
			case 3:
				signedVals[r] = 1
			case 4:
				signedVals[r] = math.MaxInt64
			case 5:
				u := uint64(0x0102030405060708) ^ signBit
				signedVals[r] = int64(u)
			case 6:
				u := uint64(0x01020304050607AA) ^ signBit
				signedVals[r] = int64(u)
			case 7:
				u := uint64(0x01020304050607FF) ^ signBit
				signedVals[r] = int64(u)
			case 8:
				u := uint64(0xF500000000000000) ^ signBit
				signedVals[r] = int64(u)
			default:
				signedVals[r] = int64(rng.Uint64())
			}
		}
		col := EncodeByteSliceInt64(signedVals)
		nWords := (n + 63) >> 6
		fullBlocks := n >> 4

		for _, tc := range cases {
			wantMask := make([]uint64, nWords)
			wantCnt, err := EvalByteSliceRange(col, tc.lo, tc.hi, tc.loIncl, tc.hiIncl, wantMask)
			if err != nil {
				t.Fatalf("EvalByteSliceRange: %v", err)
			}
			gotMask := make([]uint64, nWords)
			gotCnt, _, err := EvalByteSliceRangeWithStats(col, tc.lo, tc.hi, tc.loIncl, tc.hiIncl, gotMask)
			if err != nil {
				t.Fatalf("EvalByteSliceRangeWithStats: %v", err)
			}
			if gotCnt != wantCnt {
				t.Fatalf("ByteSlice stats count mismatch n=%d tc=%+v: got=%d want=%d", n, tc, gotCnt, wantCnt)
			}
			for w := range nWords {
				if gotMask[w] != wantMask[w] {
					t.Fatalf("ByteSlice stats mask[%d] mismatch n=%d tc=%+v: got=%#x want=%#x", w, n, tc, gotMask[w], wantMask[w])
				}
			}

			// Effective inclusive bounds for direct ARM64 NEON kernel.
			effLo, effHi := tc.lo, tc.hi
			if !tc.loIncl {
				if effLo == math.MaxUint64 {
					continue
				}
				effLo++
			}
			if !tc.hiIncl {
				if effHi == 0 {
					continue
				}
				effHi--
			}
			if fullBlocks == 0 {
				continue
			}

			verifyByteSliceARM64Case(t, wrapperProg, vpWrap, words, raw, col, effLo, effHi, n, fullBlocks, nWords, signBit)
		}
	}

	// Verify MSB-only early exit: all rows strictly separated at plane 7 read exactly 1 plane/block!
	vals := make([]uint64, 64)
	for i := range vals {
		if i%2 == 0 {
			vals[i] = 0x1000000000000000
		} else {
			vals[i] = 0xF000000000000000
		}
	}
	colEE := EncodeByteSliceUint64(vals)
	bmEE := make([]uint64, 1)
	cntEE, statsEE, err := EvalByteSliceRangeWithStats(colEE, 0x0500000000000000, 0x2000000000000000, true, true, bmEE)
	if err != nil {
		t.Fatalf("early exit test: %v", err)
	}
	if cntEE != 32 || statsEE.Blocks != 4 || statsEE.PlanesRead != 4 || statsEE.EarlyExitBytes != 4*7*16 {
		t.Fatalf("unexpected early exit stats: cnt=%d stats=%+v", cntEE, statsEE)
	}
}

func verifyByteSliceARM64Case(
	t *testing.T,
	wrapperProg *Program,
	vpWrap *VerifiedProgram,
	words []uint32,
	raw []byte,
	col ByteSliceCol,
	effLo, effHi uint64,
	n, fullBlocks, nWords int,
	signBit uint64,
) {
	t.Helper()
	var subCol ByteSliceCol
	subCol.NumRows = fullBlocks * 16
	subCol.Signed = col.Signed
	var compCols [MaxCols][]byte
	for p := range ByteSlicePlanes {
		subCol.Planes[p] = col.Planes[p][:fullBlocks*16]
		compCols[p] = subCol.Planes[p]
	}
	subWant := make([]uint64, nWords)
	_, subStats, err := EvalByteSliceRangeWithStats(subCol, effLo, effHi, true, true, subWant)
	if err != nil {
		t.Fatalf("EvalByteSliceRangeWithStats sub: %v", err)
	}

	check := func(mode string, bm []uint64, blocks, planes uint64) {
		t.Helper()
		if effLo <= effHi {
			if blocks != uint64(fullBlocks) {
				t.Fatalf("%s ByteSlice blocks mismatch n=%d lo=%#x hi=%#x: got=%d want=%d", mode, n, effLo, effHi, blocks, fullBlocks)
			}
			if planes != subStats.PlanesRead {
				t.Fatalf("%s ByteSlice planesRead mismatch n=%d lo=%#x hi=%#x: got=%d want=%d", mode, n, effLo, effHi, planes, subStats.PlanesRead)
			}
		}
		for r := range fullBlocks * 16 {
			g := (bm[r>>6] >> uint(r&63)) & 1
			w := (subWant[r>>6] >> uint(r&63)) & 1
			if g != w {
				t.Fatalf("%s ByteSlice bit mismatch n=%d r=%d val=%#x lo=%#x hi=%#x: got=%d want=%d", mode, n, r, col.DecodeRow(r)^signBit, effLo, effHi, g, w)
			}
		}
	}

	bmEmu := make([]uint64, nWords)
	inEmu := EvalInput{RowCount: fullBlocks, CompressedCols: compCols, ParamsI64: [MaxParams]int64{0: int64(effLo), 1: int64(effHi)}, OutBitmask: bmEmu}
	var resEmu EvalResult
	m := newARM64EmuMem(wrapperProg, &inEmu, &resEmu)
	if err := runARM64EmuMem(words, m); err != nil {
		t.Fatalf("runARM64EmuMem ByteSlice: %v", err)
	}
	m.syncResult(&resEmu)
	check("emu", bmEmu, resEmu.Count, uint64(resEmu.Sum))

	if runtime.GOARCH == "arm64" {
		bmHW := make([]uint64, nWords)
		inHW := EvalInput{RowCount: fullBlocks, CompressedCols: compCols, ParamsI64: [MaxParams]int64{0: int64(effLo), 1: int64(effHi)}, OutBitmask: bmHW}
		var resHW EvalResult
		var ranHW bool
		if err := runARM64NativePair(vpWrap, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
			ranHW = true
			if err := eval(&inHW, &resHW); err != nil {
				t.Fatalf("native ByteSlice eval: %v", err)
			}
		}); err != nil {
			t.Fatalf("runARM64NativePair ByteSlice: %v", err)
		}
		if ranHW {
			check("native", bmHW, resHW.Count, uint64(resHW.Sum))
		}
	}
}

func TestARM64WaveCRLEAggParity(t *testing.T) {
	words, raw, err := EmitARM64RLEAgg()
	if err != nil {
		t.Fatalf("EmitARM64RLEAgg: %v", err)
	}
	if err := VerifyARM64Code(words); err != nil {
		t.Fatalf("VerifyARM64Code: %v", err)
	}

	wrapperProg := &Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(0),
			{Op: OpColRefBitPacked, Col: 1, Mask: 8, A: -1, B: -1, C: -1},
		},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkMinMaxSumCount,
	}
	vpWrap, err := VerifyIR(wrapperProg)
	if err != nil {
		t.Fatalf("VerifyIR wrapper: %v", err)
	}

	// Explicit overflow & boundary test cases.
	edgeCols := []RLECol{
		{Values: []int64{math.MinInt64}, RunLens: []uint32{1}, TotalRows: 1},
		{Values: []int64{math.MinInt64}, RunLens: []uint32{2}, TotalRows: 2},
		{Values: []int64{math.MaxInt64}, RunLens: []uint32{2}, TotalRows: 2},
		{Values: []int64{math.MaxInt64, 1}, RunLens: []uint32{1, 1}, TotalRows: 2},
		{Values: []int64{math.MinInt64, -1}, RunLens: []uint32{1, 1}, TotalRows: 2},
		{Values: []int64{-1}, RunLens: []uint32{math.MaxUint32}, TotalRows: math.MaxUint32},
		{Values: []int64{0, -5, 10}, RunLens: []uint32{100, 3, 7}, TotalRows: 110},
	}

	// Append boundary run-count cases.
	for _, nr := range waveCBoundaryRows {
		vals := make([]int64, nr)
		lens := make([]uint32, nr)
		total := 0
		for i := range nr {
			vals[i] = int64((i%19)-9) * 100
			rl := uint32((i % 13) + 1)
			lens[i] = rl
			total += int(rl)
		}
		edgeCols = append(edgeCols, RLECol{Values: vals, RunLens: lens, TotalRows: total})
	}

	for ci, col := range edgeCols {
		wantRes, wantOvf, err := EvalRLEAgg(col, nil)
		if err != nil {
			t.Fatalf("EvalRLEAgg case %d: %v", ci, err)
		}
		gotGoRes, gotGoOvf, err := EvalRLEAggARM64(col, nil)
		if err != nil || gotGoRes != wantRes || gotGoOvf != wantOvf {
			t.Fatalf("EvalRLEAggARM64 case %d mismatch: got=(%+v,%v,%v) want=(%+v,%v)", ci, gotGoRes, gotGoOvf, err, wantRes, wantOvf)
		}

		lensBytes := uint32sToLEBytes(col.RunLens)
		inEmu := EvalInput{
			RowCount:       len(col.Values),
			Cols:           [MaxCols][]int64{0: col.Values},
			CompressedCols: [MaxCols][]byte{1: lensBytes},
		}
		var resEmu EvalResult
		m := newARM64EmuMem(wrapperProg, &inEmu, &resEmu)
		if err := runARM64EmuMem(words, m); err != nil {
			t.Fatalf("runARM64EmuMem RLE case %d: %v", ci, err)
		}
		m.syncResult(&resEmu)
		if resEmu.Count != wantRes.Count || resEmu.Sum != wantRes.Sum || resEmu.Min != wantRes.Min ||
			resEmu.Max != wantRes.Max || resEmu.HasMin != wantRes.HasMin || resEmu.HashOverflow != wantOvf {
			t.Fatalf("emu RLE case %d mismatch: got=%+v want=(%+v, ovf=%v)", ci, resEmu, wantRes, wantOvf)
		}

		if runtime.GOARCH == "arm64" && len(col.Values) > 0 {
			inHW := EvalInput{
				RowCount:       len(col.Values),
				Cols:           [MaxCols][]int64{0: col.Values},
				CompressedCols: [MaxCols][]byte{1: lensBytes},
			}
			var resHW EvalResult
			var ranHW bool
			if err := runARM64NativePair(vpWrap, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
				ranHW = true
				if err := eval(&inHW, &resHW); err != nil {
					t.Fatalf("native RLE eval case %d: %v", ci, err)
				}
			}); err != nil {
				t.Fatalf("runARM64NativePair RLE case %d: %v", ci, err)
			}
			if ranHW && (resHW.Count != wantRes.Count || resHW.Sum != wantRes.Sum || resHW.Min != wantRes.Min ||
				resHW.Max != wantRes.Max || resHW.HasMin != wantRes.HasMin || resHW.HashOverflow != wantOvf) {
				t.Fatalf("native RLE case %d mismatch: got=%+v want=(%+v, ovf=%v)", ci, resHW, wantRes, wantOvf)
			}
		}
	}

	// Null-bitmap path + invalid RLE validation.
	colN := RLECol{Values: []int64{10, -20, 30}, RunLens: []uint32{5, 8, 4}, TotalRows: 17}
	nulls := makeWaveCNulls(17, 77, 40)
	wantN, wantNOvf, err := EvalRLEAgg(colN, nulls)
	if err != nil {
		t.Fatalf("EvalRLEAgg nulls: %v", err)
	}
	gotN, gotNOvf, err := EvalRLEAggARM64(colN, nulls)
	if err != nil || gotN != wantN || gotNOvf != wantNOvf {
		t.Fatalf("EvalRLEAggARM64 nulls mismatch: got=(%+v,%v,%v) want=(%+v,%v)", gotN, gotNOvf, err, wantN, wantNOvf)
	}
	if _, _, err := EvalRLEAggARM64(RLECol{Values: []int64{1}, RunLens: []uint32{0}}, nil); err != ErrRLEInvalid {
		t.Fatalf("expected ErrRLEInvalid, got %v", err)
	}
}

func TestARM64WaveCRadixScatterParity(t *testing.T) {
	wrapperProg := &Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0)},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkProjectI64,
	}
	vpWrap, err := VerifyIR(wrapperProg)
	if err != nil {
		t.Fatalf("VerifyIR wrapper: %v", err)
	}

	radixIR := &Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(1)},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   0,
		Sink:       SinkRadixPartition,
	}

	configs := []struct {
		shift, bits uint8
	}{
		{0, 1},
		{7, 2},
		{32, 4},
		{56, 8},
	}

	for _, cfg := range configs {
		words, raw, err := EmitARM64RadixScatter(cfg.shift, cfg.bits)
		if err != nil {
			t.Fatalf("EmitARM64RadixScatter(%+v): %v", cfg, err)
		}
		if err := VerifyARM64Code(words); err != nil {
			t.Fatalf("VerifyARM64Code Radix(%+v): %v", cfg, err)
		}
		parts := 1 << cfg.bits
		mask := uint64(parts - 1)

		for _, n := range waveCBoundaryRows {
			keys := make([]int64, n)
			vals := make([]int64, n)
			for r := range n {
				switch r % 7 {
				case 0:
					keys[r] = math.MinInt64
				case 1:
					keys[r] = math.MaxInt64
				case 2:
					keys[r] = -1
				case 3:
					keys[r] = 0
				default:
					keys[r] = int64(r*2654435761 - 123456)
				}
				vals[r] = int64(r * 3)
			}
			for _, withNull := range []bool{false, true} {
				var nulls []uint64
				if withNull {
					nulls = makeWaveCNulls(n, uint64(n*19+int(cfg.shift)), 20)
				}
				// 1) ARM64 EmitARM64RadixScatter parity (emu + native).
				checkParts := func(mode string, out []int64, cnt uint64) {
					t.Helper()
					var wantCnt uint64
					for r := range n {
						isNull := withNull && len(nulls) > 0 && (nulls[r>>6]&(uint64(1)<<uint(r&63))) != 0
						if isNull {
							if out[r] != -1 {
								t.Fatalf("%s radix NULL mismatch n=%d r=%d: got=%d want=-1", mode, n, r, out[r])
							}
							continue
						}
						wantCnt++
						wantP := int64((HashMix64(uint64(keys[r])) >> cfg.shift) & mask)
						if out[r] != wantP {
							t.Fatalf("%s radix part mismatch n=%d r=%d key=%d: got=%d want=%d", mode, n, r, keys[r], out[r], wantP)
						}
					}
					if cnt != wantCnt {
						t.Fatalf("%s radix count mismatch n=%d: got=%d want=%d", mode, n, cnt, wantCnt)
					}
				}

				outEmu := make([]int64, n)
				inEmu := EvalInput{RowCount: n, Cols: [MaxCols][]int64{0: keys}, OutI64: outEmu}
				if withNull {
					inEmu.ColNulls[0] = nulls
				}
				var resEmu EvalResult
				m := newARM64EmuMem(wrapperProg, &inEmu, &resEmu)
				setEmuColHasNull(m, &inEmu)
				if err := runARM64EmuMem(words, m); err != nil {
					t.Fatalf("runARM64EmuMem Radix: %v", err)
				}
				m.syncResult(&resEmu)
				checkParts("emu", outEmu, resEmu.Count)

				if runtime.GOARCH == "arm64" && n > 0 {
					outHW := make([]int64, n)
					inHW := EvalInput{RowCount: n, Cols: [MaxCols][]int64{0: keys}, OutI64: outHW}
					if withNull {
						inHW.ColNulls[0] = nulls
					}
					var resHW EvalResult
					var ranHW bool
					if err := runARM64NativePair(vpWrap, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
						ranHW = true
						if err := eval(&inHW, &resHW); err != nil {
							t.Fatalf("native Radix eval: %v", err)
						}
					}); err != nil {
						t.Fatalf("runARM64NativePair Radix: %v", err)
					}
					if ranHW {
						checkParts("native", outHW, resHW.Count)
					}
				}

				// 2) EvalRadixPartitionBatch vs EvalInterpreted SinkRadixPartition (including overflow check).
				verifyRadixBatchParity(t, radixIR, keys, vals, nulls, withNull, cfg.shift, cfg.bits, n, parts)
			}
		}
	}
}

func verifyRadixBatchParity(
	t *testing.T,
	radixIR *Program,
	keys, vals []int64,
	nulls []uint64,
	withNull bool,
	shift, bits uint8,
	n, parts int,
) {
	t.Helper()
	capPerPart := max(1, n/parts+1)
	if n == 65 {
		capPerPart = 1 // force HashOverflow deterministically
	}
	allocBuckets := func() ([][]int64, [][]int64, []int) {
		ok := make([][]int64, parts)
		ov := make([][]int64, parts)
		oc := make([]int, parts)
		for p := range parts {
			ok[p] = make([]int64, capPerPart)
			ov[p] = make([]int64, capPerPart)
		}
		return ok, ov, oc
	}
	wk, wv, wc := allocBuckets()
	inInterp := EvalInput{
		RowCount:       n,
		Cols:           [MaxCols][]int64{0: keys, 1: vals},
		RadixBits:      bits,
		RadixShift:     shift,
		RadixOutKeys:   wk,
		RadixOutVals:   wv,
		RadixOutCounts: wc,
	}
	if withNull {
		inInterp.ColNulls[0] = nulls
	}
	var resInterp EvalResult
	if err := EvalInterpreted(radixIR, &inInterp, &resInterp); err != nil {
		t.Fatalf("EvalInterpreted SinkRadixPartition: %v", err)
	}
	gk, gv, gc := allocBuckets()
	gotCnt, gotOvf, err := EvalRadixPartitionBatch(keys, vals, nulls, nil, shift, bits, gk, gv, gc)
	if err != nil {
		t.Fatalf("EvalRadixPartitionBatch: %v", err)
	}
	if gotCnt != resInterp.Count || gotOvf != resInterp.HashOverflow {
		t.Fatalf("radix batch mismatch shift=%d bits=%d n=%d: got=(%d,%v) want=(%d,%v)", shift, bits, n, gotCnt, gotOvf, resInterp.Count, resInterp.HashOverflow)
	}
	for p := range parts {
		if gc[p] != wc[p] {
			t.Fatalf("radix bucket %d len mismatch: got=%d want=%d", p, gc[p], wc[p])
		}
		for i := range wc[p] {
			if gk[p][i] != wk[p][i] || gv[p][i] != wv[p][i] {
				t.Fatalf("radix bucket %d[%d] mismatch", p, i)
			}
		}
	}
}

func BenchmarkARM64WaveCByteSliceRange16(b *testing.B) {
	const n = 16384
	vals := make([]uint64, n)
	for i := range vals {
		vals[i] = uint64(i) << 50
	}
	col := EncodeByteSliceUint64(vals)
	mask := make([]uint64, n>>6)
	lo, hi := uint64(1000)<<50, uint64(2000)<<50

	b.Run("GoEarlyExit", func(b *testing.B) {
		b.SetBytes(int64(n * 8))
		for range b.N {
			_, _, err := EvalByteSliceRangeWithStats(col, lo, hi, true, true, mask)
			if err != nil {
				b.Fatal(err)
			}
		}
	})
	if runtime.GOARCH == "arm64" {
		_, raw, err := EmitARM64ByteSliceRange16()
		if err != nil {
			b.Fatal(err)
		}
		var nodes []Node
		for p := range ByteSlicePlanes {
			nodes = append(nodes, Node{Op: OpColRefBitPacked, Col: uint8(p), Mask: 8, A: -1, B: -1, C: -1})
		}
		nodes = append(nodes,
			Node{Op: OpParamI64, Imm: 0, A: -1, B: -1, C: -1},
			Node{Op: OpParamI64, Imm: 1, A: -1, B: -1, C: -1},
			Binary(OpEq, 0, ByteSlicePlanes),
		)
		vp, err := VerifyIR(&Program{NumCols: ByteSlicePlanes, Nodes: nodes, FilterNode: ByteSlicePlanes + 2, ValueNode: -1, GroupCol: -1, Sink: SinkFilterBitmask})
		if err != nil {
			b.Fatal(err)
		}
		var compCols [MaxCols][]byte
		for p := range ByteSlicePlanes {
			compCols[p] = col.Planes[p]
		}
		in := EvalInput{
			RowCount:       n >> 4,
			CompressedCols: compCols,
			ParamsI64:      [MaxParams]int64{0: int64(lo), 1: int64(hi)},
			OutBitmask:     mask,
		}
		var res EvalResult
		b.Run("ARM64NEON", func(b *testing.B) {
			if err := runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
				b.SetBytes(int64(n * 8))
				b.ResetTimer()
				for range b.N {
					res = EvalResult{}
					if err := eval(&in, &res); err != nil {
						b.Fatal(err)
					}
				}
			}); err != nil {
				b.Fatal(err)
			}
		})
	}
}

func BenchmarkARM64WaveCJSONBGetI64(b *testing.B) {
	const n = 4096
	doc, err := jsonb.Encode(nil, []byte(`{"user_id":123456,"score":99,"tag":"active"}`))
	if err != nil {
		b.Fatal(err)
	}
	docs := make([][]byte, n)
	for i := range docs {
		docs[i] = doc
	}
	col := makeWaveCJSONBCol(docs)
	key := []byte("user_id")
	out := make([]int64, n)
	outN := make([]uint64, n>>6)
	b.SetBytes(int64(len(col.Data)))
	b.ResetTimer()
	for range b.N {
		if _, err := EvalJSONBGetI64Batch(col, key, nil, out, outN); err != nil {
			b.Fatal(err)
		}
	}
}
