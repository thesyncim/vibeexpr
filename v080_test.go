package exprjit

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"testing"

	"github.com/thesyncim/vibeexpr/jsonb"
)

func TestV080BatchArgsLayout(t *testing.T) {
	if MaxStrProbeTables != 4 {
		t.Fatalf("MaxStrProbeTables = %d, want 4", MaxStrProbeTables)
	}
	rt := reflect.TypeOf(batchArgs{})
	if rt.Size() != batchArgsSize {
		t.Fatalf("batchArgs size %d != batchArgsSize %d", rt.Size(), batchArgsSize)
	}
	for s := uint32(0); s < MaxStrProbeTables; s++ {
		if !isBatchArgsPointerOffset(offStrProbeKeysPtr + s*8) {
			t.Fatalf("StrProbeKeysPtr[%d] must be pointer", s)
		}
		if !isBatchArgsPointerOffset(offStrProbeArenaPtr + s*8) {
			t.Fatalf("StrProbeArenaPtr[%d] must be pointer", s)
		}
		if !isBatchArgsPointerOffset(offStrProbeOccPtr + s*8) {
			t.Fatalf("StrProbeOccPtr[%d] must be pointer", s)
		}
		if isBatchArgsPointerOffset(offStrProbeCap + s*8) {
			t.Fatalf("StrProbeCap[%d] must be scalar", s)
		}
		if isBatchArgsPointerOffset(offStrProbeArenaLen + s*8) {
			t.Fatalf("StrProbeArenaLen[%d] must be scalar", s)
		}
		if !isProbeSlotCapOffset(offStrProbeCap + s*8) {
			t.Fatalf("isProbeSlotCapOffset(StrProbeCap[%d]) = false", s)
		}
		if isProbeSlotCapOffset(offStrProbeArenaLen + s*8) {
			t.Fatalf("isProbeSlotCapOffset(StrProbeArenaLen[%d]) = true", s)
		}
	}
	for ai := uint32(0); ai < MaxAggs; ai++ {
		if !isBatchArgsPointerOffset(offHashAggArgRowsPtr + ai*8) {
			t.Fatalf("HashAggArgRowsPtr[%d] must be pointer", ai)
		}
	}
	for s := uint32(0); s < MaxStrViewCols; s++ {
		if isBatchArgsPointerOffset(offStrViewArenaLen + s*8) {
			t.Fatalf("StrViewArenaLen[%d] must be scalar", s)
		}
		if !isStrViewArenaLenOffset(offStrViewArenaLen + s*8) {
			t.Fatalf("isStrViewArenaLenOffset(%d) = false", offStrViewArenaLen+s*8)
		}
	}
}

func encodeJSONBDocs(t testing.TB, docs []string) (JSONBCol, []uint64) {
	t.Helper()
	var data []byte
	offsets := make([]uint32, len(docs)+1)
	nulls := make([]uint64, (len(docs)+63)>>6)
	for i, s := range docs {
		offsets[i] = uint32(len(data))
		if s == "SQL_NULL" {
			nulls[i>>6] |= uint64(1) << uint(i&63)
			continue
		}
		enc, err := jsonb.Encode(nil, []byte(s))
		if err != nil {
			t.Fatalf("jsonb.Encode(%q): %v", s, err)
		}
		data = append(data, enc...)
	}
	offsets[len(docs)] = uint32(len(data))
	return JSONBCol{Data: data, Offsets: offsets}, nulls
}

func TestV080JSONBOpsParityAndEdgeCases(t *testing.T) {
	docs := []string{
		`{"key":"active","flag":true,"meta":{"n":1}}`,
		`{"key":"","flag":false}`,
		`{"key":"active_extended_value_0123456789","flag":true}`,
		`{"key":null,"flag":null}`,
		`{"key":123,"flag":"true"}`,
		`{"key":12.5,"flag":[1,2]}`,
		`{"key":[1,2,3],"other":"x"}`,
		`{"key":{"nested":true}}`,
		`{"other":42}`,
		`null`,
		`[1,2,3]`,
		`"scalar_str"`,
		`SQL_NULL`,
	}
	col, nulls := encodeJSONBDocs(t, docs)
	key := []byte("key")
	flag := []byte("flag")
	tgtEq := []byte("active")
	tgtEmpty := []byte("")
	tgtPfx := []byte("active")
	tgtLong := []byte("active_extended_value_0123456789")

	n := len(docs)
	nWords := (n + 63) >> 6

	// VerifyIR negative tests
	badProgs := []Program{
		{Nodes: []Node{JSONBHasKey(MaxJSONBCols, 0)}, FilterNode: 0, ValueNode: -1, Sink: SinkCount},
		{Nodes: []Node{JSONBTypeOf(0, MaxJSONBCols)}, ValueNode: 0, FilterNode: -1, Sink: SinkSumI64},
		{Nodes: []Node{JSONBGetBool(0, -1)}, ValueNode: 0, FilterNode: -1, Sink: SinkSumI64},
		{Nodes: []Node{JSONBStrEq(0, 0, MaxJSONBCols)}, FilterNode: 0, ValueNode: -1, Sink: SinkCount},
		{Nodes: []Node{JSONBStrPrefix(0, 0, MaxJSONBCols)}, FilterNode: 0, ValueNode: -1, Sink: SinkCount},
	}
	for i := range badProgs {
		if _, err := VerifyIR(&badProgs[i]); !errors.Is(err, ErrInvalidIR) {
			t.Fatalf("badProgs[%d] expected ErrInvalidIR, got %v", i, err)
		}
	}

	// 1. HasKey
	outMask := make([]uint64, nWords)
	outNulls := make([]uint64, nWords)
	hits, err := EvalJSONBHasKeyBatch(col, key, nulls, outMask, outNulls)
	if err != nil {
		t.Fatalf("EvalJSONBHasKeyBatch: %v", err)
	}
	wantHits := uint64(8) // rows 0..7 have "key" (including JSON null at row 3)
	if hits != wantHits {
		t.Fatalf("HasKey hits=%d want=%d", hits, wantHits)
	}
	in := EvalInput{RowCount: n}
	in.JSONBCols[0] = col
	in.ColNulls[0] = nulls
	in.JSONBKeys[0] = key
	in.JSONBKeys[1] = flag
	in.JSONBTargets[0] = tgtEq
	in.JSONBTargets[1] = tgtEmpty
	in.JSONBTargets[2] = tgtPfx
	in.JSONBTargets[3] = tgtLong

	pHas := &Program{Nodes: []Node{JSONBHasKey(0, 0)}, FilterNode: 0, ValueNode: -1, Sink: SinkCount}
	var res EvalResult
	if err := EvalInterpreted(pHas, &in, &res); err != nil {
		t.Fatalf("EvalInterpreted HasKey: %v", err)
	}
	if res.Count != wantHits {
		t.Fatalf("Interp HasKey=%d want=%d", res.Count, wantHits)
	}
	for r := range n {
		isSQLNull := (nulls[r>>6] & (uint64(1) << uint(r&63))) != 0
		gotNull := (outNulls[r>>6] & (uint64(1) << uint(r&63))) != 0
		if gotNull != isSQLNull {
			t.Fatalf("HasKey row %d null=%v want=%v", r, gotNull, isSQLNull)
		}
		if !isSQLNull {
			gotBit := (outMask[r>>6] & (uint64(1) << uint(r&63))) != 0
			wantBit := EvalJSONBHasKeyFast(col, r, key)
			if gotBit != wantBit {
				t.Fatalf("HasKey row %d batch=%v fast=%v", r, gotBit, wantBit)
			}
		}
	}

	// 2. TypeOf
	wantTypes := []int64{
		JSONBTypeString,  // 0: "active"
		JSONBTypeString,  // 1: ""
		JSONBTypeString,  // 2: long string
		JSONBTypeNull,    // 3: null
		JSONBTypeNumber,  // 4: 123
		JSONBTypeNumber,  // 5: 12.5
		JSONBTypeArray,   // 6: [1,2,3]
		JSONBTypeObject,  // 7: {"nested":true}
		JSONBTypeMissing, // 8: missing
		JSONBTypeMissing, // 9: doc=null
		JSONBTypeMissing, // 10: doc=array
		JSONBTypeMissing, // 11: doc=string
		0,                // 12: SQL NULL
	}
	outI64 := make([]int64, n)
	nonNull, err := EvalJSONBTypeOfBatch(col, key, nulls, outI64, outNulls)
	if err != nil {
		t.Fatalf("EvalJSONBTypeOfBatch: %v", err)
	}
	if nonNull != uint64(n-1) {
		t.Fatalf("TypeOf nonNull=%d want=%d", nonNull, n-1)
	}
	pType := &Program{Nodes: []Node{JSONBTypeOf(0, 0)}, ValueNode: 0, FilterNode: -1, Sink: SinkProjectI64}
	proj := make([]int64, n)
	projNull := make([]uint64, nWords)
	inProj := in
	inProj.OutI64 = proj
	inProj.OutNulls = projNull
	var resType EvalResult
	if err := EvalInterpreted(pType, &inProj, &resType); err != nil {
		t.Fatalf("EvalInterpreted TypeOf: %v", err)
	}
	for r := range n {
		gotNull := (projNull[r>>6] & (uint64(1) << uint(r&63))) != 0
		bNull := (outNulls[r>>6] & (uint64(1) << uint(r&63))) != 0
		wantNull := r == n-1
		if gotNull != wantNull || bNull != wantNull {
			t.Fatalf("TypeOf row %d null interp=%v batch=%v want=%v", r, gotNull, bNull, wantNull)
		}
		if !wantNull {
			if outI64[r] != wantTypes[r] || proj[r] != wantTypes[r] || EvalJSONBTypeOfFast(col, r, key) != wantTypes[r] {
				t.Fatalf("TypeOf row %d got batch=%d interp=%d fast=%d want=%d", r, outI64[r], proj[r], EvalJSONBTypeOfFast(col, r, key), wantTypes[r])
			}
		}
	}

	// 3. GetBool
	nonNull, err = EvalJSONBGetBoolBatch(col, flag, nulls, outI64, outNulls)
	if err != nil {
		t.Fatalf("EvalJSONBGetBoolBatch: %v", err)
	}
	if nonNull != 3 {
		t.Fatalf("GetBool nonNull=%d want=3", nonNull)
	}
	pBool := &Program{Nodes: []Node{JSONBGetBool(0, 1)}, ValueNode: 0, FilterNode: -1, Sink: SinkProjectI64}
	var resBool EvalResult
	if err := EvalInterpreted(pBool, &inProj, &resBool); err != nil {
		t.Fatalf("EvalInterpreted GetBool: %v", err)
	}
	for r := range n {
		bVal, bOK := EvalJSONBGetBoolFast(col, r, flag)
		isSQLNull := (nulls[r>>6] & (uint64(1) << uint(r&63))) != 0
		gotNull := (outNulls[r>>6] & (uint64(1) << uint(r&63))) != 0
		interpNull := (projNull[r>>6] & (uint64(1) << uint(r&63))) != 0
		wantNull := isSQLNull || !bOK
		if gotNull != wantNull || interpNull != wantNull {
			t.Fatalf("GetBool row %d null batch=%v interp=%v want=%v", r, gotNull, interpNull, wantNull)
		}
		if !wantNull && (outI64[r] != bVal || proj[r] != bVal) {
			t.Fatalf("GetBool row %d got batch=%d interp=%d want=%d", r, outI64[r], proj[r], bVal)
		}
	}

	// 4. StrEq & StrPrefix (short, empty, >15-byte long string, non-string -> NULL)
	cases := []struct {
		name      string
		prefix    bool
		targetIdx uint64
		target    []byte
		wantHits  uint64
	}{
		{"eq_short", false, 0, tgtEq, 1},
		{"eq_empty", false, 1, tgtEmpty, 1},
		{"eq_long", false, 3, tgtLong, 1},
		{"pfx_active", true, 2, tgtPfx, 2},
		{"pfx_empty", true, 1, tgtEmpty, 3},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var h uint64
			var err error
			var node Node
			if tc.prefix {
				h, err = EvalJSONBStrPrefixBatch(col, key, tc.target, nulls, outMask, outNulls)
				node = JSONBStrPrefix(0, 0, int(tc.targetIdx))
			} else {
				h, err = EvalJSONBStrEqBatch(col, key, tc.target, nulls, outMask, outNulls)
				node = JSONBStrEq(0, 0, int(tc.targetIdx))
			}
			if err != nil {
				t.Fatalf("batch err: %v", err)
			}
			if h != tc.wantHits {
				t.Fatalf("hits=%d want=%d", h, tc.wantHits)
			}
			prog := &Program{Nodes: []Node{node}, FilterNode: 0, ValueNode: -1, Sink: SinkCount}
			var rEval EvalResult
			if err := EvalInterpreted(prog, &in, &rEval); err != nil {
				t.Fatalf("EvalInterpreted: %v", err)
			}
			if rEval.Count != tc.wantHits {
				t.Fatalf("interp count=%d want=%d", rEval.Count, tc.wantHits)
			}
			for r := range n {
				isSQLNull := (nulls[r>>6] & (uint64(1) << uint(r&63))) != 0
				var fMatch, fOK bool
				if tc.prefix {
					fMatch, fOK = EvalJSONBStrPrefixFast(col, r, key, tc.target)
				} else {
					fMatch, fOK = EvalJSONBStrEqFast(col, r, key, tc.target)
				}
				wantNull := isSQLNull || !fOK
				gotNull := (outNulls[r>>6] & (uint64(1) << uint(r&63))) != 0
				if gotNull != wantNull {
					t.Fatalf("row %d null=%v want=%v", r, gotNull, wantNull)
				}
				if !wantNull {
					gotBit := (outMask[r>>6] & (uint64(1) << uint(r&63))) != 0
					if gotBit != fMatch {
						t.Fatalf("row %d batch=%v fast=%v", r, gotBit, fMatch)
					}
				}
			}
		})
	}
}

func buildSVColumn(strs []string, nullRows map[int]bool) ([]StringView16, []byte, []uint64) {
	col := make([]StringView16, len(strs))
	var arena []byte
	nulls := make([]uint64, (len(strs)+63)>>6)
	for i, s := range strs {
		if nullRows[i] {
			nulls[i>>6] |= uint64(1) << uint(i&63)
			continue
		}
		b := []byte(s)
		pfx, tail := encodeStringView16PrefixTail(b)
		if len(b) <= StringView16MaxInline {
			col[i] = StringView16{Len: uint32(len(b)), Prefix: pfx, Tail: tail}
		} else {
			col[i] = StringView16{Len: uint32(len(b)), Prefix: pfx, Tail: uint64(len(arena))}
			arena = append(arena, b...)
		}
	}
	return col, arena, nulls
}

func TestV080StrViewHashProbeParity(t *testing.T) {
	setStrs := [][]byte{
		[]byte(""),
		[]byte("a"),
		[]byte("ok"),
		[]byte("status_12345"), // exactly 12 bytes (inline max)
		[]byte("status_123456"),
		[]byte("550e8400-e29b-41d4-a716-446655440000"), // 36-byte UUID
		[]byte("550e8400-e29b-41d4-a716-446655440001"), // shared prefix UUID
		[]byte("prefix_shared_xxxxxxxxxxxxxxxxxxxx_suffix_A"),
		[]byte("prefix_shared_xxxxxxxxxxxxxxxxxxxx_suffix_B"),
		[]byte("duplicate_key_value_exceeding_16_bytes"),
		[]byte("duplicate_key_value_exceeding_16_bytes"),
	}
	tbl := BuildStrProbeTable(setStrs)
	emptyTbl := BuildStrProbeTable(nil)

	// Also build a forced-collision probe table where every key hashes to slot 0?
	// No, keys must be placed where strViewHash64 locates them, so force linear-probe
	// wraps by creating a dense table of load factor 0.875 (14 items in 16 slots).
	var denseStrs [][]byte
	for i := range 14 {
		denseStrs = append(denseStrs, []byte(fmt.Sprintf("item_collision_%02d_long_val", i)))
	}
	denseTbl := StrProbeTable{
		Keys:     make([]StringView16, 16),
		Occupied: make([]uint64, 1),
	}
	for _, s := range denseStrs {
		sv := StringView16{Len: uint32(len(s))}
		sv.Prefix, _ = encodeStringView16PrefixTail(s)
		sv.Tail = uint64(len(denseTbl.Arena))
		denseTbl.Arena = append(denseTbl.Arena, s...)
		h, _ := strViewHash64(sv, denseTbl.Arena)
		slot := h & 15
		for (denseTbl.Occupied[0] & (uint64(1) << slot)) != 0 {
			slot = (slot + 1) & 15
		}
		denseTbl.Occupied[0] |= uint64(1) << slot
		denseTbl.Keys[slot] = sv
	}

	var rows []string
	nullMap := map[int]bool{}
	candidates := []string{
		"", "a", "b", "ok", "no", "status_12345", "status_12346", "status_123456", "status_123457",
		"550e8400-e29b-41d4-a716-446655440000", "550e8400-e29b-41d4-a716-446655440001", "550e8400-e29b-41d4-a716-446655440099",
		"prefix_shared_xxxxxxxxxxxxxxxxxxxx_suffix_A",
		"prefix_shared_xxxxxxxxxxxxxxxxxxxx_suffix_B",
		"prefix_shared_xxxxxxxxxxxxxxxxxxxx_suffix_C",
		"item_collision_00_long_val",
		"item_collision_07_long_val",
		"item_collision_13_long_val",
		"item_collision_99_long_val",
	}
	for i := range 257 {
		if i%17 == 0 {
			nullMap[i] = true
			rows = append(rows, "")
		} else {
			rows = append(rows, candidates[i%len(candidates)])
		}
	}
	svCol, svArena, svNulls := buildSVColumn(rows, nullMap)
	scores := make([]int64, len(rows))
	grp := make([]int64, len(rows))
	for i := range rows {
		scores[i] = int64((i * 13) % 97)
		grp[i] = int64(i % 8)
	}

	makeInput := func() EvalInput {
		var in EvalInput
		in.RowCount = len(rows)
		in.Cols[0] = scores
		in.Cols[1] = grp
		in.StrViewCols[0] = svCol
		in.StrViewArenas[0] = svArena
		in.StrViewNulls[0] = svNulls
		in.StrProbeTables[0] = tbl
		in.StrProbeTables[1] = denseTbl
		in.StrProbeTables[2] = emptyTbl
		in.OutIndices = make([]uint32, len(rows))
		in.OutBitmask = make([]uint64, (len(rows)+63)>>6)
		in.HashKeys = make([]int64, 32)
		in.HashCounts = make([]uint64, 32)
		in.HashTouched = make([]uint32, 32)
		for ai := range 4 {
			in.HashAggVals[ai] = make([]int64, 32)
			in.HashAggCounts[ai] = make([]uint64, 32)
		}
		return in
	}

	progs := []struct {
		name string
		prog Program
	}{
		{
			name: "Count_slot0",
			prog: Program{
				NumCols: 1, FilterNode: 0, ValueNode: -1, Sink: SinkCount,
				Nodes: []Node{StrViewHashProbe(0, 0)},
			},
		},
		{
			name: "FilterIndices_OR_dense_empty",
			prog: Program{
				NumCols: 1, FilterNode: 4, ValueNode: -1, Sink: SinkFilterIndices,
				Nodes: []Node{
					StrViewHashProbe(0, 0),
					StrViewHashProbe(0, 1),
					Binary(OpOr, 0, 1),
					StrViewHashProbe(0, 2),
					Binary(OpOr, 2, 3),
				},
			},
		},
		{
			name: "NOT_IN_3VL_nulls",
			prog: Program{
				NumCols: 1, FilterNode: 1, ValueNode: -1, Sink: SinkFilterBitmask,
				Nodes: []Node{
					StrViewHashProbe(0, 0),
					Unary(OpNot, 0),
				},
			},
		},
		{
			name: "MultiAgg_filtered",
			prog: Program{
				NumCols: 1, FilterNode: 0, ValueNode: -1, Sink: SinkMultiAgg,
				Nodes: []Node{StrViewHashProbe(0, 0), ColRef(0)},
				Aggs:  []AggSpec{{Op: AggCount, ValueNode: -1}, {Op: AggSumI64, ValueNode: 1}},
			},
		},
		{
			name: "HashGroupMultiAgg_filtered",
			prog: Program{
				NumCols: 2, FilterNode: 0, ValueNode: -1, GroupCol: 1, Sink: SinkHashGroupMultiAgg,
				Nodes: []Node{StrViewHashProbe(0, 0), ColRef(0)},
				Aggs:  []AggSpec{{Op: AggCount, ValueNode: -1}, {Op: AggSumI64, ValueNode: 1}},
			},
		},
		{
			name: "GroupMultiAgg_filtered",
			prog: Program{
				NumCols: 2, FilterNode: 0, ValueNode: -1, GroupCol: 1, MaxGroups: 8, Sink: SinkGroupMultiAgg,
				Nodes: []Node{StrViewHashProbe(0, 1), ColRef(0)},
				Aggs:  []AggSpec{{Op: AggCount, ValueNode: -1}, {Op: AggSumI64, ValueNode: 1}},
			},
		},
	}

	cache := NewCodeCache(0)
	defer cache.Close()

	for _, tc := range progs {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(&tc.prog)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			wIn := makeInput()
			var want EvalResult
			if err := EvalInterpreted(&tc.prog, &wIn, &want); err != nil {
				t.Fatalf("EvalInterpreted: %v", err)
			}

			// Native host backend
			cp, err := cache.Compile(&tc.prog)
			if err != nil {
				t.Fatalf("Compile: %v", err)
			}
			defer cp.Release()
			gIn := makeInput()
			var got EvalResult
			if err := cp.Eval(&gIn, &got); err != nil {
				t.Fatalf("cp.Eval: %v", err)
			}
			if got.Count != want.Count || got.AggResults != want.AggResults {
				t.Fatalf("host mismatch got=%+v want=%+v", got, want)
			}
			if tc.prog.Sink == SinkFilterIndices {
				for i := range int(want.Count) {
					if gIn.OutIndices[i] != wIn.OutIndices[i] {
						t.Fatalf("OutIndices[%d] got=%d want=%d", i, gIn.OutIndices[i], wIn.OutIndices[i])
					}
				}
			}
			if tc.prog.Sink == SinkFilterBitmask {
				for i := range want.Count {
					_ = i
				}
				for i := range gIn.OutBitmask {
					if gIn.OutBitmask[i] != wIn.OutBitmask[i] {
						t.Fatalf("OutBitmask[%d] got=%x want=%x", i, gIn.OutBitmask[i], wIn.OutBitmask[i])
					}
				}
			}
			if tc.prog.Sink == SinkHashGroupMultiAgg || tc.prog.Sink == SinkGroupMultiAgg {
				for ai := range tc.prog.Aggs {
					for s := range gIn.HashAggCounts[ai] {
						if gIn.HashAggCounts[ai][s] != wIn.HashAggCounts[ai][s] || gIn.HashAggVals[ai][s] != wIn.HashAggVals[ai][s] {
							t.Fatalf("agg[%d] slot %d got=(%d,%d) want=(%d,%d)", ai, s, gIn.HashAggCounts[ai][s], gIn.HashAggVals[ai][s], wIn.HashAggCounts[ai][s], wIn.HashAggVals[ai][s])
						}
					}
				}
			}

			// AMD64 emitter + emulator verification
			var amdCode []byte
			switch tc.prog.Sink {
			case SinkMultiAgg:
				amdCode, err = vp.EmitAMD64MultiAgg()
			case SinkHashGroupMultiAgg:
				amdCode, err = vp.EmitAMD64HashMultiAgg()
			case SinkGroupMultiAgg:
				amdCode, err = vp.EmitAMD64GroupMultiAgg()
			default:
				amdCode, err = vp.EmitAMD64()
			}
			if err != nil {
				t.Fatalf("EmitAMD64: %v", err)
			}
			eIn := makeInput()
			var eGot EvalResult
			eMem := newEmuMem(&tc.prog, &eIn, &eGot)
			if err := runAMD64Emu(amdCode, eMem); err != nil {
				t.Fatalf("runAMD64Emu: %v", err)
			}
			eMem.syncResult(&eGot)
			if eGot.Count != want.Count || eGot.AggResults != want.AggResults {
				t.Fatalf("amd64 emu mismatch got=%+v want=%+v", eGot, want)
			}
			if tc.prog.Sink == SinkHashGroupMultiAgg || tc.prog.Sink == SinkGroupMultiAgg {
				for ai := range tc.prog.Aggs {
					for s := range eIn.HashAggCounts[ai] {
						if eIn.HashAggCounts[ai][s] != wIn.HashAggCounts[ai][s] || eIn.HashAggVals[ai][s] != wIn.HashAggVals[ai][s] {
							t.Fatalf("amd64 agg[%d] slot %d got=(%d,%d) want=(%d,%d)", ai, s, eIn.HashAggCounts[ai][s], eIn.HashAggVals[ai][s], wIn.HashAggCounts[ai][s], wIn.HashAggVals[ai][s])
						}
					}
				}
			}
		})
	}
}

func TestV080GroupedArgMaxArgMinParity(t *testing.T) {
	// Reject ArgMax/ArgMin on SinkMultiAgg.
	bad := Program{
		NumCols: 1, FilterNode: -1, ValueNode: -1, Sink: SinkMultiAgg,
		Nodes: []Node{ColRef(0)},
		Aggs:  []AggSpec{{Op: AggArgMaxI64, ValueNode: 0}},
	}
	if _, err := VerifyIR(&bad); !errors.Is(err, ErrInvalidIR) {
		t.Fatalf("expected ErrInvalidIR for ArgMax on SinkMultiAgg, got %v", err)
	}

	const rows = 200
	grp := make([]int64, rows)
	grp2 := make([]int64, rows)
	score := make([]int64, rows)
	scoreNulls := make([]uint64, (rows+63)>>6)
	for i := range rows {
		grp[i] = int64(i % 7)
		grp2[i] = int64((i / 7) % 3)
		switch {
		case i%11 == 0:
			scoreNulls[i>>6] |= uint64(1) << uint(i&63)
		case grp[i] == 5:
			// All-NULL group 5
			scoreNulls[i>>6] |= uint64(1) << uint(i&63)
		case i%5 == 0:
			score[i] = 100 // heavy ties
		case i%13 == 0:
			score[i] = math.MinInt64
		case i%17 == 0:
			score[i] = math.MaxInt64
		default:
			score[i] = int64((i * 37) % 101)
		}
	}

	makeIn := func(base, hCap int) EvalInput {
		var in EvalInput
		in.RowCount = rows
		in.RowBase = base
		in.Cols[0] = score
		in.Cols[1] = grp
		in.Cols[2] = grp2
		in.ColNulls[0] = scoreNulls
		in.HashKeys = make([]int64, hCap)
		in.HashKeys2 = make([]int64, hCap)
		in.HashCounts = make([]uint64, hCap)
		in.HashTouched = make([]uint32, hCap)
		for ai := range 4 {
			in.HashAggVals[ai] = make([]int64, hCap)
			in.HashAggCounts[ai] = make([]uint64, hCap)
			in.HashAggArgRows[ai] = make([]int64, hCap)
		}
		return in
	}

	cases := []struct {
		name string
		prog Program
		hCap int
		base int
	}{
		{
			name: "HashGroup_1col_RowBase1000",
			hCap: 32,
			base: 1000,
			prog: Program{
				NumCols: 3, FilterNode: -1, ValueNode: -1, GroupCol: 1, Sink: SinkHashGroupMultiAgg,
				Nodes: []Node{ColRef(0)},
				Aggs: []AggSpec{
					{Op: AggCount, ValueNode: -1},
					{Op: AggArgMaxI64, ValueNode: 0},
					{Op: AggArgMinI64, ValueNode: 0},
					{Op: AggSumI64, ValueNode: 0},
				},
			},
		},
		{
			name: "HashGroup_2col",
			hCap: 64,
			base: 0,
			prog: Program{
				NumCols: 3, FilterNode: -1, ValueNode: -1, GroupCol: 1, GroupCol2: 2, HasGroupCol2: true, Sink: SinkHashGroupMultiAgg,
				Nodes: []Node{ColRef(0)},
				Aggs: []AggSpec{
					{Op: AggArgMaxI64, ValueNode: 0},
					{Op: AggArgMinI64, ValueNode: 0},
				},
			},
		},
		{
			name: "DenseGroup_RowBase500",
			hCap: 8,
			base: 500,
			prog: Program{
				NumCols: 3, FilterNode: -1, ValueNode: -1, GroupCol: 1, MaxGroups: 8, Sink: SinkGroupMultiAgg,
				Nodes: []Node{ColRef(0)},
				Aggs: []AggSpec{
					{Op: AggCount, ValueNode: -1},
					{Op: AggArgMaxI64, ValueNode: 0},
					{Op: AggArgMinI64, ValueNode: 0},
				},
			},
		},
	}

	cache := NewCodeCache(0)
	defer cache.Close()

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(&tc.prog)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			// CheckBounds rejects missing HashAggArgRows
			badIn := makeIn(tc.base, tc.hCap)
			for ai, a := range tc.prog.Aggs {
				if a.Op == AggArgMaxI64 || a.Op == AggArgMinI64 {
					badIn.HashAggArgRows[ai] = nil
					break
				}
			}
			if err := vp.CheckBounds(&badIn); !errors.Is(err, ErrBounds) {
				t.Fatalf("expected ErrBounds for missing HashAggArgRows, got %v", err)
			}

			wIn := makeIn(tc.base, tc.hCap)
			var want EvalResult
			if err := EvalInterpreted(&tc.prog, &wIn, &want); err != nil {
				t.Fatalf("EvalInterpreted: %v", err)
			}

			// Native host backend
			cp, err := cache.Compile(&tc.prog)
			if err != nil {
				t.Fatalf("Compile: %v", err)
			}
			defer cp.Release()
			info := cp.Info()
			if NativeJITSupported() {
				if !info.Native {
					t.Fatalf("expected native compilation, got info=%+v", info)
				}
			}
			if err := cp.VerifyAgainstOracle(vp); err != nil {
				t.Fatalf("VerifyAgainstOracle: %v", err)
			}
			if err := cp.VerifyAgainstOracleFast(vp); err != nil {
				t.Fatalf("VerifyAgainstOracleFast: %v", err)
			}
			t.Logf("info: native=%v primary=%s fast=%s hasFast=%v reject=%q", info.Native, info.PrimaryKernel, info.FastKernel, info.HasFastKernel, info.SIMDRejectReason)
			gIn := makeIn(tc.base, tc.hCap)
			var got EvalResult
			if err := cp.Eval(&gIn, &got); err != nil {
				t.Fatalf("cp.Eval: %v", err)
			}
			if got.Count != want.Count {
				t.Fatalf("host count got=%d want=%d", got.Count, want.Count)
			}
			for ai, a := range tc.prog.Aggs {
				for s := range tc.hCap {
					if gIn.HashAggCounts[ai][s] != wIn.HashAggCounts[ai][s] || gIn.HashAggVals[ai][s] != wIn.HashAggVals[ai][s] {
						t.Fatalf("host agg[%d] slot %d got=(%d,%d) want=(%d,%d)", ai, s, gIn.HashAggCounts[ai][s], gIn.HashAggVals[ai][s], wIn.HashAggCounts[ai][s], wIn.HashAggVals[ai][s])
					}
					if (a.Op == AggArgMaxI64 || a.Op == AggArgMinI64) && gIn.HashAggCounts[ai][s] > 0 {
						if gIn.HashAggArgRows[ai][s] != wIn.HashAggArgRows[ai][s] {
							t.Fatalf("host agg[%d] slot %d argRow got=%d want=%d", ai, s, gIn.HashAggArgRows[ai][s], wIn.HashAggArgRows[ai][s])
						}
					}
				}
			}

			// AMD64 emitter + emulator verification
			var amdCode []byte
			if tc.prog.Sink == SinkHashGroupMultiAgg {
				amdCode, err = vp.EmitAMD64HashMultiAgg()
			} else {
				amdCode, err = vp.EmitAMD64GroupMultiAgg()
			}
			if err != nil {
				t.Fatalf("EmitAMD64: %v", err)
			}
			eIn := makeIn(tc.base, tc.hCap)
			var eGot EvalResult
			eMem := newEmuMem(&tc.prog, &eIn, &eGot)
			if err := runAMD64Emu(amdCode, eMem); err != nil {
				t.Fatalf("runAMD64Emu: %v", err)
			}
			eMem.syncResult(&eGot)
			if eGot.Count != want.Count {
				t.Fatalf("amd64 count got=%d want=%d", eGot.Count, want.Count)
			}
			for ai, a := range tc.prog.Aggs {
				for s := range tc.hCap {
					if eIn.HashAggCounts[ai][s] != wIn.HashAggCounts[ai][s] || eIn.HashAggVals[ai][s] != wIn.HashAggVals[ai][s] {
						t.Fatalf("amd64 agg[%d] slot %d got=(%d,%d) want=(%d,%d)", ai, s, eIn.HashAggCounts[ai][s], eIn.HashAggVals[ai][s], wIn.HashAggCounts[ai][s], wIn.HashAggVals[ai][s])
					}
					if (a.Op == AggArgMaxI64 || a.Op == AggArgMinI64) && eIn.HashAggCounts[ai][s] > 0 {
						if eIn.HashAggArgRows[ai][s] != wIn.HashAggArgRows[ai][s] {
							t.Fatalf("amd64 agg[%d] slot %d argRow got=%d want=%d", ai, s, eIn.HashAggArgRows[ai][s], wIn.HashAggArgRows[ai][s])
						}
					}
				}
			}
		})
	}
}

func TestV080ARM64MultiAggFilterShortCircuit(t *testing.T) {
	const rows = 513
	keys := make([]int64, rows)
	grp := make([]int64, rows)
	filt := make([]int64, rows)
	filtNulls := make([]uint64, (rows+63)>>6)
	svStrs := make([]string, rows)
	for i := range rows {
		keys[i] = int64(i % 50)
		grp[i] = int64(i % 8)
		filt[i] = int64(i % 100)
		if i%29 == 0 {
			filtNulls[i>>6] |= uint64(1) << uint(i&63)
		}
		if i%3 == 0 {
			svStrs[i] = "status_active_long_payload"
		} else {
			svStrs[i] = "status_closed_long_payload"
		}
	}
	svCol, svArena, svNulls := buildSVColumn(svStrs, nil)
	pKeys, pVals, pOcc := BuildHashProbeTable([]int64{0, 2, 4, 6, 8, 10}, []int64{10, 20, 30, 40, 50, 60})

	makeIn := func() EvalInput {
		var in EvalInput
		in.RowCount = rows
		in.Cols[0] = filt
		in.Cols[1] = keys
		in.Cols[2] = grp
		in.ColNulls[0] = filtNulls
		in.ProbeSlotKeys[0] = pKeys
		in.ProbeSlotVals[0] = pVals
		in.ProbeSlotOccupied[0] = pOcc
		in.StrViewCols[0] = svCol
		in.StrViewArenas[0] = svArena
		in.StrViewNulls[0] = svNulls
		in.StrViewTargets[0] = []byte("status_active_long_payload")
		in.HashKeys = make([]int64, 32)
		in.HashCounts = make([]uint64, 32)
		in.HashTouched = make([]uint32, 32)
		for ai := range 4 {
			in.HashAggVals[ai] = make([]int64, 32)
			in.HashAggCounts[ai] = make([]uint64, 32)
		}
		return in
	}

	sinks := []SinkKind{SinkMultiAgg, SinkHashGroupMultiAgg, SinkGroupMultiAgg}
	for _, sink := range sinks {
		prog := Program{
			NumCols: 3, FilterNode: 2, ValueNode: -1, GroupCol: 2, MaxGroups: 8, Sink: sink,
			Nodes: []Node{
				ColRef(0),
				ConstI64(5),
				Binary(OpLt, 0, 1), // 5% selectivity filter
				ColRef(1),
				HashProbeSlotI64(0, 3), // payload-only expensive probe
				StrView16Cmp(0, StrOpEq, 0),
			},
			Aggs: []AggSpec{
				{Op: AggCount, ValueNode: -1},
				{Op: AggSumI64, ValueNode: 4},
			},
		}
		if sink == SinkMultiAgg {
			prog.GroupCol = -1
		}
		vp, err := VerifyIR(&prog)
		if err != nil {
			t.Fatalf("VerifyIR sink=%d: %v", sink, err)
		}
		// Verify ARM64 emitter compiles cleanly under static verifier.
		switch sink {
		case SinkMultiAgg:
			if _, _, _, err := vp.EmitARM64MultiAgg(); err != nil {
				t.Fatalf("EmitARM64MultiAgg: %v", err)
			}
		case SinkHashGroupMultiAgg:
			if _, _, _, err := vp.EmitARM64HashMultiAgg(); err != nil {
				t.Fatalf("EmitARM64HashMultiAgg: %v", err)
			}
		case SinkGroupMultiAgg:
			if _, _, err := vp.EmitARM64GroupMultiAgg(); err != nil {
				t.Fatalf("EmitARM64GroupMultiAgg: %v", err)
			}
		}
		// Also execute on host cache vs interpreter.
		cache := NewCodeCache(0)
		cp, err := cache.Compile(&prog)
		if err != nil {
			cache.Close()
			t.Fatalf("Compile sink=%d: %v", sink, err)
		}
		wIn, gIn := makeIn(), makeIn()
		var want, got EvalResult
		if err := EvalInterpreted(&prog, &wIn, &want); err != nil {
			cp.Release()
			cache.Close()
			t.Fatalf("EvalInterpreted sink=%d: %v", sink, err)
		}
		if err := cp.Eval(&gIn, &got); err != nil {
			cp.Release()
			cache.Close()
			t.Fatalf("cp.Eval sink=%d: %v", sink, err)
		}
		cp.Release()
		cache.Close()
		if got.Count != want.Count || got.AggResults != want.AggResults {
			t.Fatalf("sink=%d mismatch got=%+v want=%+v", sink, got, want)
		}
		if sink != SinkMultiAgg {
			for ai := range prog.Aggs {
				for s := range 32 {
					if gIn.HashAggCounts[ai][s] != wIn.HashAggCounts[ai][s] || gIn.HashAggVals[ai][s] != wIn.HashAggVals[ai][s] {
						t.Fatalf("sink=%d agg[%d] slot %d got=(%d,%d) want=(%d,%d)", sink, ai, s, gIn.HashAggCounts[ai][s], gIn.HashAggVals[ai][s], wIn.HashAggCounts[ai][s], wIn.HashAggVals[ai][s])
					}
				}
			}
		}
	}
}

func TestV080DynamicTopKCutoffFirstOrdering(t *testing.T) {
	for _, isF64 := range []bool{false, true} {
		for _, minMode := range []bool{false, true} {
			scoreProg := Program{
				NumCols: 1, FilterNode: 1, ValueNode: 0, GroupCol: -1, Sink: SinkTopKI64,
				Nodes: []Node{
					ColRef(0),
					StrView16Cmp(0, StrOpEq, 0),
				},
			}
			if isF64 {
				scoreProg.Nodes[0] = F64ColRef(0)
				scoreProg.Sink = SinkTopKF64
			}
			filtProg, pruneProg, _, ok := buildTopKSubProgs(&scoreProg, isF64, minMode, false, 0)
			if !ok {
				t.Fatalf("buildTopKSubProgs failed for isF64=%v minMode=%v", isF64, minMode)
			}
			fRoot := filtProg.Nodes[filtProg.FilterNode]
			if fRoot.Op != OpAnd {
				t.Fatalf("expected OpAnd root in filtProg, got %v", fRoot.Op)
			}
			// Cheap numeric cutoff comparison MUST be LEFT (A) conjunct!
			leftOp := filtProg.Nodes[fRoot.A].Op
			if leftOp == OpStrView16Cmp || leftOp == OpStrViewHashProbe {
				t.Fatalf("filtProg left conjunct must be cutoff comparison, got %v", leftOp)
			}
			pRoot := pruneProg.Nodes[pruneProg.FilterNode]
			if pRoot.Op != OpAnd {
				t.Fatalf("expected OpAnd root in pruneProg, got %v", pRoot.Op)
			}
			pLeftOp := pruneProg.Nodes[pRoot.A].Op
			if pLeftOp == OpStrView16Cmp || pLeftOp == OpStrViewHashProbe {
				t.Fatalf("pruneProg left conjunct must be cutoff comparison, got %v", pLeftOp)
			}
		}
	}

	// End-to-end parity with DynamicTopKExecutor + StrView16Cmp filter.
	const rows = 4096
	scores := make([]int64, rows)
	strs := make([]string, rows)
	for i := range rows {
		scores[i] = int64((i * 7919) % 100000)
		if i%4 == 0 {
			strs[i] = "status_enabled_extended"
		} else {
			strs[i] = "status_disabled_extended"
		}
	}
	svCol, svArena, svNulls := buildSVColumn(strs, nil)
	prog := Program{
		NumCols: 1, FilterNode: 1, ValueNode: 0, GroupCol: -1, Sink: SinkTopKI64,
		Nodes: []Node{ColRef(0), StrView16Cmp(0, StrOpEq, 0)},
	}
	in := EvalInput{
		RowCount:        rows,
		TopK:            16,
		OutTopKIdx:      make([]int32, 16),
		OutTopKI64Score: make([]int64, 16),
	}
	in.Cols[0] = scores
	in.StrViewCols[0] = svCol
	in.StrViewArenas[0] = svArena
	in.StrViewNulls[0] = svNulls
	in.StrViewTargets[0] = []byte("status_enabled_extended")

	var want EvalResult
	if err := EvalInterpreted(&prog, &in, &want); err != nil {
		t.Fatalf("EvalInterpreted TopK: %v", err)
	}
	exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{K: 16, MorselRows: 512})
	if err != nil {
		t.Fatalf("NewDynamicTopKExecutor: %v", err)
	}
	defer exec.Close()
	gotIdx := make([]int32, 16)
	gotScore := make([]int64, 16)
	n, _, err := exec.EvalTopKI64(&prog, &in, gotIdx, gotScore)
	if err != nil {
		t.Fatalf("EvalTopKI64: %v", err)
	}
	if uint64(n) != want.Count {
		t.Fatalf("TopK count got=%d want=%d", n, want.Count)
	}
	if gotScore[0] != want.TopKCutoffI64 {
		t.Fatalf("TopK cutoff got=%d want=%d", gotScore[0], want.TopKCutoffI64)
	}
}

func TestV080VerifierNegativeStrProbeAndArgRows(t *testing.T) {
	t.Run("ARM64_forged_strprobe_cap", func(t *testing.T) {
		var a a64Asm
		a.ldrOff(a64TmpB, a64Args, offStrProbeArenaLen) // NOT StrProbeCap!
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

	t.Run("ARM64_deref_strprobe_cap_as_ptr", func(t *testing.T) {
		var a a64Asm
		a.ldrOff(a64TmpA, a64Args, offStrProbeCap)
		a.ldrIdx8(a64TmpB, a64TmpA, a64Row)
		a.emit(a64RET)
		if err := VerifyARM64Code(a.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyARM64Code expected reject, got %v", err)
		}
		if err := VerifyARM64HashCode(a.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyARM64HashCode expected reject, got %v", err)
		}
	})

	t.Run("AMD64_forged_strprobe_cap", func(t *testing.T) {
		var a x64Asm
		a.loadDisp32(x64RDX, x64RDI, offStrProbeArenaLen) // NOT StrProbeCap!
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

	t.Run("AMD64_deref_strprobe_cap_as_ptr", func(t *testing.T) {
		var a x64Asm
		a.loadDisp32(x64R9, x64RDI, offStrProbeCap)
		a.loadIdx8(x64RAX, x64R9, x64RSI)
		a.emit(0xC3)
		if err := VerifyAMD64Code(a.b); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyAMD64Code expected reject, got %v", err)
		}
		if err := VerifyAMD64HashCode(a.b); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyAMD64HashCode expected reject, got %v", err)
		}
	})

	t.Run("ARM64_clobbered_x4_strview_arenalen_loop", func(t *testing.T) {
		var a a64Asm
		loop := a.pos()
		a.movZ(a64TmpB, 1, 0)
		a.ldrOff(a64TmpB, a64Args, offStrViewArenaLen)
		a.mul(a64TmpB, a64TmpA, a64TmpB) // NOT from targetLen or direct arenaLen load!
		a.addImm(a64TmpC, a64TmpC, 1)
		a.cmp(a64TmpC, a64TmpB)
		a.bCond(a64CondLT, loop-a.pos())
		a.emit(a64RET)
		// Note: arenaLen*X3 is allowed ONLY if bound is NOT clobbered; check clobber variant:
		var b a64Asm
		b.ldrOff(a64TmpB, a64Args, offStrViewArenaLen)
		bloop := b.pos()
		b.movZ(a64TmpB, 7, 0)
		b.addImm(a64TmpC, a64TmpC, 1)
		b.cmp(a64TmpC, a64TmpB)
		b.bCond(a64CondLT, bloop-b.pos())
		b.emit(a64RET)
		if err := VerifyARM64Code(b.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyARM64Code expected reject, got %v", err)
		}
		if err := VerifyARM64HashCode(b.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("VerifyARM64HashCode expected reject, got %v", err)
		}
	})
}

func BenchmarkV080JSONBBatch(b *testing.B) {
	const rows = 4096
	docs := make([]string, rows)
	for i := range rows {
		docs[i] = fmt.Sprintf(`{"id":%d,"key":"item_%04d_payload","active":%t,"score":12.5}`, i, i%100, i%2 == 0)
	}
	col, nulls := encodeJSONBDocs(b, docs)
	key := []byte("key")
	active := []byte("active")
	target := []byte("item_0042_payload")
	pfx := []byte("item_004")
	outMask := make([]uint64, (rows+63)>>6)
	outNulls := make([]uint64, (rows+63)>>6)
	outI64 := make([]int64, rows)

	b.Run("HasKey", func(b *testing.B) {
		b.ReportAllocs()
		for range b.N {
			_, _ = EvalJSONBHasKeyBatch(col, key, nulls, outMask, outNulls)
		}
	})
	b.Run("TypeOf", func(b *testing.B) {
		b.ReportAllocs()
		for range b.N {
			_, _ = EvalJSONBTypeOfBatch(col, key, nulls, outI64, outNulls)
		}
	})
	b.Run("GetBool", func(b *testing.B) {
		b.ReportAllocs()
		for range b.N {
			_, _ = EvalJSONBGetBoolBatch(col, active, nulls, outI64, outNulls)
		}
	})
	b.Run("StrEq", func(b *testing.B) {
		b.ReportAllocs()
		for range b.N {
			_, _ = EvalJSONBStrEqBatch(col, key, target, nulls, outMask, outNulls)
		}
	})
	b.Run("StrPrefix", func(b *testing.B) {
		b.ReportAllocs()
		for range b.N {
			_, _ = EvalJSONBStrPrefixBatch(col, key, pfx, nulls, outMask, outNulls)
		}
	})
}

func BenchmarkV080StrViewHashProbe(b *testing.B) {
	const rows = 16384
	set := make([][]byte, 64)
	for i := range set {
		set[i] = []byte(fmt.Sprintf("550e8400-e29b-41d4-a716-44665544%04d", i))
	}
	tbl := BuildStrProbeTable(set)
	strs := make([]string, rows)
	for i := range rows {
		strs[i] = fmt.Sprintf("550e8400-e29b-41d4-a716-44665544%04d", i%512)
	}
	svCol, svArena, svNulls := buildSVColumn(strs, nil)
	prog := Program{
		NumCols: 1, FilterNode: 0, ValueNode: -1, Sink: SinkCount,
		Nodes: []Node{StrViewHashProbe(0, 0)},
	}
	cache := NewCodeCache(0)
	defer cache.Close()
	cp, err := cache.Compile(&prog)
	if err != nil {
		b.Fatalf("Compile: %v", err)
	}
	defer cp.Release()
	var in EvalInput
	in.RowCount = rows
	in.StrViewCols[0] = svCol
	in.StrViewArenas[0] = svArena
	in.StrViewNulls[0] = svNulls
	in.StrProbeTables[0] = tbl

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		var res EvalResult
		if err := cp.Eval(&in, &res); err != nil {
			b.Fatalf("Eval: %v", err)
		}
	}
}

func BenchmarkV080HashGroupArgMaxI64(b *testing.B) {
	const rows = 16384
	grp := make([]int64, rows)
	score := make([]int64, rows)
	for i := range rows {
		grp[i] = int64(i % 256)
		score[i] = int64((i * 2654435761) & 0xFFFFF)
	}
	prog := Program{
		NumCols: 2, FilterNode: -1, ValueNode: -1, GroupCol: 1, Sink: SinkHashGroupMultiAgg,
		Nodes: []Node{ColRef(0)},
		Aggs:  []AggSpec{{Op: AggArgMaxI64, ValueNode: 0}, {Op: AggCount, ValueNode: -1}},
	}
	cache := NewCodeCache(0)
	defer cache.Close()
	cp, err := cache.Compile(&prog)
	if err != nil {
		b.Fatalf("Compile: %v", err)
	}
	defer cp.Release()
	var in EvalInput
	in.RowCount = rows
	in.Cols[0] = score
	in.Cols[1] = grp
	in.HashKeys = make([]int64, 512)
	in.HashCounts = make([]uint64, 512)
	in.HashTouched = make([]uint32, 512)
	for ai := range 2 {
		in.HashAggVals[ai] = make([]int64, 512)
		in.HashAggCounts[ai] = make([]uint64, 512)
		in.HashAggArgRows[ai] = make([]int64, 512)
	}

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		clear(in.HashCounts)
		clear(in.HashAggCounts[0])
		clear(in.HashAggCounts[1])
		var res EvalResult
		if err := cp.Eval(&in, &res); err != nil {
			b.Fatalf("Eval: %v", err)
		}
	}
}

func BenchmarkV080MultiAggFilterShortCircuit(b *testing.B) {
	const rows = 16384
	filt := make([]int64, rows)
	keys := make([]int64, rows)
	for i := range rows {
		filt[i] = int64(i % 100)
		keys[i] = int64(i % 64)
	}
	pKeys, pVals, pOcc := BuildHashProbeTable([]int64{1, 2, 3, 4, 5, 6, 7, 8}, []int64{10, 20, 30, 40, 50, 60, 70, 80})
	prog := Program{
		NumCols: 2, FilterNode: 2, ValueNode: -1, Sink: SinkMultiAgg,
		Nodes: []Node{
			ColRef(0),
			ConstI64(1), // 1% selectivity
			Binary(OpLt, 0, 1),
			ColRef(1),
			HashProbeSlotI64(0, 3), // expensive payload skipped on 99% of rows
		},
		Aggs: []AggSpec{{Op: AggCount, ValueNode: -1}, {Op: AggSumI64, ValueNode: 4}},
	}
	cache := NewCodeCache(0)
	defer cache.Close()
	cp, err := cache.Compile(&prog)
	if err != nil {
		b.Fatalf("Compile: %v", err)
	}
	defer cp.Release()
	var in EvalInput
	in.RowCount = rows
	in.Cols[0] = filt
	in.Cols[1] = keys
	in.ProbeSlotKeys[0] = pKeys
	in.ProbeSlotVals[0] = pVals
	in.ProbeSlotOccupied[0] = pOcc

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		var res EvalResult
		if err := cp.Eval(&in, &res); err != nil {
			b.Fatalf("Eval: %v", err)
		}
	}
}

func BenchmarkV080DynamicTopKWithStrViewFilter(b *testing.B) {
	const rows = 65536
	scores := make([]int64, rows)
	strs := make([]string, rows)
	for i := range rows {
		scores[i] = int64((i * 2654435761) & 0xFFFFFF)
		if i%8 == 0 {
			strs[i] = "status_active_extended_value"
		} else {
			strs[i] = "status_archived_extended_value"
		}
	}
	svCol, svArena, svNulls := buildSVColumn(strs, nil)
	prog := Program{
		NumCols: 1, FilterNode: 1, ValueNode: 0, GroupCol: -1, Sink: SinkTopKI64,
		Nodes: []Node{ColRef(0), StrView16Cmp(0, StrOpEq, 0)},
	}
	exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{K: 32, MorselRows: 16384})
	if err != nil {
		b.Fatalf("NewDynamicTopKExecutor: %v", err)
	}
	defer exec.Close()
	var in EvalInput
	in.RowCount = rows
	in.Cols[0] = scores
	in.StrViewCols[0] = svCol
	in.StrViewArenas[0] = svArena
	in.StrViewNulls[0] = svNulls
	in.StrViewTargets[0] = []byte("status_active_extended_value")
	outIdx := make([]int32, 32)
	outScore := make([]int64, 32)

	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, _, err := exec.EvalTopKI64(&prog, &in, outIdx, outScore); err != nil {
			b.Fatalf("EvalTopKI64: %v", err)
		}
	}
}

func TestV080StrViewHashProbeBoundaryTail8Collisions(t *testing.T) {
	// Test boundary lengths L = 12, 13, 14, 15, 16, 36 including pairs that share
	// BOTH the 4-byte prefix and 8-byte suffix, differing only at middle byte 4 or L-9.
	makeStr := func(L int, mid byte, idx int) []byte {
		b := make([]byte, L)
		copy(b, "PREF")
		for i := 4; i < L; i++ {
			b[i] = 'm'
		}
		if L > 8 {
			copy(b[L-8:], "SUFF1234")
		}
		if L > 12 {
			b[idx] = mid
		}
		return b
	}
	hits := [][]byte{
		makeStr(12, 'A', 4),
		makeStr(13, 'A', 4),
		makeStr(14, 'A', 4),
		makeStr(15, 'A', 4),
		makeStr(16, 'A', 4),
		makeStr(36, 'A', 4),
		makeStr(36, 'A', 27), // L-9 = 27
	}
	tbl := BuildStrProbeTable(hits)

	rows := []string{
		// Exact hits
		string(makeStr(12, 'A', 4)),
		string(makeStr(13, 'A', 4)),
		string(makeStr(14, 'A', 4)),
		string(makeStr(15, 'A', 4)),
		string(makeStr(16, 'A', 4)),
		string(makeStr(36, 'A', 4)),
		string(makeStr(36, 'A', 27)),
		// Same prefix[0..3] AND same suffix[L-8..L-1], different middle byte (hash collision!)
		string(makeStr(13, 'B', 4)),
		string(makeStr(14, 'B', 4)),
		string(makeStr(14, 'B', 5)),
		string(makeStr(15, 'B', 6)),
		string(makeStr(16, 'B', 7)),
		string(makeStr(36, 'B', 4)),
		string(makeStr(36, 'B', 27)),
		// Different suffix byte (caught by tail8 fast-reject!)
		"PREF_middle_body_00000000000SUFF1235",
		// Empty string & NULL row
		"",
		string(makeStr(36, 'A', 4)),
	}
	nulls := map[int]bool{16: true}
	svCol, svArena, svNulls := buildSVColumn(rows, nulls)

	prog := Program{
		NumCols: 0, FilterNode: 0, ValueNode: -1, Sink: SinkFilterIndices,
		Nodes: []Node{StrViewHashProbe(0, 0)},
	}
	vp, err := VerifyIR(&prog)
	if err != nil {
		t.Fatalf("VerifyIR: %v", err)
	}
	a64, _, err := vp.EmitARM64()
	if err != nil {
		t.Fatalf("EmitARM64: %v", err)
	}
	if err := VerifyARM64Code(a64); err != nil {
		t.Fatalf("VerifyARM64Code: %v", err)
	}
	x64, err := vp.EmitAMD64()
	if err != nil {
		t.Fatalf("EmitAMD64: %v", err)
	}
	if err := VerifyAMD64Code(x64); err != nil {
		t.Fatalf("VerifyAMD64Code: %v", err)
	}

	cache := NewCodeCache(0)
	defer cache.Close()
	cp, err := cache.Compile(&prog)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	defer cp.Release()

	gotIdx := make([]uint32, len(rows))
	wantIdx := make([]uint32, len(rows))
	var inGot, inWant EvalInput
	inGot.RowCount, inWant.RowCount = len(rows), len(rows)
	inGot.StrViewCols[0], inWant.StrViewCols[0] = svCol, svCol
	inGot.StrViewArenas[0], inWant.StrViewArenas[0] = svArena, svArena
	inGot.StrViewNulls[0], inWant.StrViewNulls[0] = svNulls, svNulls
	inGot.StrProbeTables[0], inWant.StrProbeTables[0] = tbl, tbl
	inGot.OutIndices, inWant.OutIndices = gotIdx, wantIdx

	var rGot, rWant EvalResult
	if err := cp.Eval(&inGot, &rGot); err != nil {
		t.Fatalf("cp.Eval: %v", err)
	}
	if err := EvalInterpreted(&prog, &inWant, &rWant); err != nil {
		t.Fatalf("EvalInterpreted: %v", err)
	}
	if rGot.Count != rWant.Count || rGot.Count != uint64(len(hits)) {
		t.Fatalf("count mismatch: got=%d want=%d expected=%d", rGot.Count, rWant.Count, len(hits))
	}
	for i := range int(rGot.Count) {
		if gotIdx[i] != wantIdx[i] {
			t.Fatalf("idx[%d]: got=%d want=%d", i, gotIdx[i], wantIdx[i])
		}
	}
}
