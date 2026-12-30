package exprjit

import (
	"encoding/binary"
	"math"
	"reflect"
	"testing"
)

func packUintWidth(vals []uint64, width uint64) []byte {
	n := len(vals)
	out := make([]byte, (n*int(width)+7)>>3)
	for i, v := range vals {
		mask := (uint64(1) << width) - 1
		v &= mask
		switch width {
		case 2:
			out[i>>2] |= byte(v << (uint(i&3) * 2))
		case 4:
			out[i>>1] |= byte(v << (uint(i&1) * 4))
		case 8:
			out[i] = byte(v)
		case 16:
			binary.LittleEndian.PutUint16(out[i<<1:], uint16(v))
		case 32:
			binary.LittleEndian.PutUint32(out[i<<2:], uint32(v))
		}
	}
	return out
}

func TestBatchArgsPointerOffsetsExact(t *testing.T) {
	rt := reflect.TypeOf(batchArgs{})
	if rt.Size() != batchArgsSize {
		t.Fatalf("batchArgs size %d != batchArgsSize %d", rt.Size(), batchArgsSize)
	}
	checked := make(map[uint32]bool)
	for i := range rt.NumField() {
		f := rt.Field(i)
		ft := f.Type
		if ft.Kind() == reflect.Array {
			elem := ft.Elem()
			isPtr := elem.Kind() == reflect.Uintptr
			elemSz := uint32(elem.Size())
			for j := range ft.Len() {
				off := uint32(f.Offset) + uint32(j)*elemSz
				got := isBatchArgsPointerOffset(off)
				if got != isPtr {
					t.Errorf("field %s[%d] (type %s) at off=%d: isBatchArgsPointerOffset=%v, want %v",
						f.Name, j, elem, off, got, isPtr)
				}
				checked[off] = true
			}
			continue
		}
		isPtr := ft.Kind() == reflect.Uintptr
		off := uint32(f.Offset)
		got := isBatchArgsPointerOffset(off)
		if got != isPtr {
			t.Errorf("field %s (type %s) at off=%d: isBatchArgsPointerOffset=%v, want %v",
				f.Name, ft, off, got, isPtr)
		}
		checked[off] = true
	}
	for off := uint32(0); off < batchArgsSize; off += 8 {
		if !checked[off] && isBatchArgsPointerOffset(off) {
			t.Errorf("unmapped offset %d marked as pointer", off)
		}
	}
	if isBatchArgsPointerOffset(offCompressedBase) {
		t.Fatalf("offCompressedBase (%d) must be scalar, not pointer", offCompressedBase)
	}
	if isBatchArgsPointerOffset(offStrViewArenaLen) || isBatchArgsPointerOffset(offStrViewTargetLen) {
		t.Fatalf("StrView length fields must be scalar, not pointers")
	}
	if isBatchArgsPointerOffset(batchArgsSize) {
		t.Fatalf("batchArgsSize must not be marked as pointer")
	}
	// Spot-check exact ABI offset from struct layout.
	if f, ok := rt.FieldByName("CompressedBase"); !ok || f.Offset != offCompressedBase {
		t.Fatalf("CompressedBase offset %v (ok=%v) != %d", f.Offset, ok, offCompressedBase)
	}
}

func TestFORCompressedBaseCacheHitZeroAlloc(t *testing.T) {
	const rows = 517 // odd tail exercising both 4-row NEON/AVX2 and scalar tail
	rawVals := make([]uint64, rows)
	for i := range rows {
		rawVals[i] = uint64((i * 13) & 0xFFFF)
	}
	packed := packUintWidth(rawVals, 16)

	for _, mode := range []string{"explicit", "autolift"} {
		t.Run(mode, func(t *testing.T) {
			ex, err := NewInstantJITExecutor(nil)
			if err != nil {
				t.Fatalf("NewInstantJITExecutor: %v", err)
			}
			defer ex.Close()

			const stripes = 100
			for s := range stripes {
				base := int64(1_000_000 + s*777)
				nodeImm := base
				var inBase [MaxCols]int64
				if mode == "explicit" {
					nodeImm = 0
					inBase[0] = base
				}
				p := &Program{
					NumCols: 1,
					Nodes: []Node{
						ColRefFOR(0, 16, nodeImm),
						ConstI64(base + 100),
						Binary(OpGt, 0, 1),
					},
					FilterNode: 2,
					ValueNode:  0,
					Sink:       SinkSumI64,
				}
				in := EvalInput{
					RowCount:       rows,
					CompressedCols: [MaxCols][]byte{0: packed},
					CompressedBase: inBase,
				}
				var got, want EvalResult
				if err := ex.Eval(p, &in, &got); err != nil {
					t.Fatalf("stripe %d Eval: %v", s, err)
				}
				if err := EvalInterpreted(p, &in, &want); err != nil {
					t.Fatalf("stripe %d EvalInterpreted: %v", s, err)
				}
				if got.Count != want.Count || got.Sum != want.Sum {
					t.Fatalf("stripe %d mismatch: got (cnt=%d sum=%d) want (cnt=%d sum=%d)",
						s, got.Count, got.Sum, want.Count, want.Sum)
				}
				if mode == "autolift" && in.CompressedBase[0] != 0 {
					t.Fatalf("caller EvalInput.CompressedBase mutated to %d", in.CompressedBase[0])
				}
			}

			st := ex.Stats()
			if st.Tier2Compiles != 1 {
				t.Fatalf("expected 1 single compile for %d stripes, got Tier2Compiles=%d (Tier1Hits=%d)",
					stripes, st.Tier2Compiles, st.Tier1Hits)
			}
			if st.Tier1Hits != stripes-1 {
				t.Fatalf("expected %d Tier1Hits, got %d", stripes-1, st.Tier1Hits)
			}

			// Verify static ARM64 & AMD64 codegen verifiers pass on both scalar and NEON/AVX2.
			tmplP := &Program{
				NumCols: 1,
				Nodes: []Node{
					ColRefFOR(0, 16, 0),
					ParamI64(0),
					Binary(OpGt, 0, 1),
				},
				FilterNode: 2,
				ValueNode:  0,
				Sink:       SinkSumI64,
			}
			vp, err := VerifyIR(tmplP)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			if _, _, err := vp.EmitARM64(); err != nil {
				t.Fatalf("EmitARM64 verify: %v", err)
			}
			if _, _, err := vp.EmitARM64CompressedNEON(); err != nil {
				t.Fatalf("EmitARM64CompressedNEON verify: %v", err)
			}
			if _, err := vp.EmitAMD64(); err != nil {
				t.Fatalf("EmitAMD64 verify: %v", err)
			}
			if _, err := vp.EmitAMD64CompressedAVX2(); err != nil {
				t.Fatalf("EmitAMD64CompressedAVX2 verify: %v", err)
			}

			// Verify 0 allocs/op on warm stripes.
			warmP := &Program{
				NumCols: 1,
				Nodes: []Node{
					ColRefFOR(0, 16, 2_345_678),
					ConstI64(2_345_778),
					Binary(OpGt, 0, 1),
				},
				FilterNode: 2,
				ValueNode:  0,
				Sink:       SinkSumI64,
			}
			if mode == "explicit" {
				warmP.Nodes[0].Imm = 0
			}
			warmIn := EvalInput{
				RowCount:       rows,
				CompressedCols: [MaxCols][]byte{0: packed},
			}
			if mode == "explicit" {
				warmIn.CompressedBase[0] = 2_345_678
			}
			var res EvalResult
			allocs := testing.AllocsPerRun(50, func() {
				res = EvalResult{}
				if err := ex.Eval(warmP, &warmIn, &res); err != nil {
					t.Fatal(err)
				}
			})
			if allocs != 0 {
				t.Fatalf("expected 0 allocs/op on warm FOR stripe, got %v", allocs)
			}
		})
	}

	// Conflicting FOR bases on the same column MUST NOT be lifted.
	t.Run("conflict_not_lifted", func(t *testing.T) {
		p := &Program{
			NumCols: 1,
			Nodes: []Node{
				ColRefFOR(0, 16, 100),
				ColRefFOR(0, 16, 500),
				Binary(OpAdd, 0, 1),
			},
			FilterNode: -1,
			ValueNode:  2,
			Sink:       SinkSumI64,
		}
		tmpl, bound, _ := LiftLiteralsToParams(p, nil)
		if bound.CompressedBaseMask != 0 {
			t.Fatalf("conflicting bases should not be lifted, got mask %#x", bound.CompressedBaseMask)
		}
		if tmpl.Nodes[0].Imm != 100 || tmpl.Nodes[1].Imm != 500 {
			t.Fatalf("expected original Imms preserved, got %d and %d", tmpl.Nodes[0].Imm, tmpl.Nodes[1].Imm)
		}
		ex, err := NewInstantJITExecutor(nil)
		if err != nil {
			t.Fatal(err)
		}
		defer ex.Close()
		in := EvalInput{RowCount: rows, CompressedCols: [MaxCols][]byte{0: packed}}
		var got, want EvalResult
		if err := ex.Eval(p, &in, &got); err != nil {
			t.Fatal(err)
		}
		if err := EvalInterpreted(p, &in, &want); err != nil {
			t.Fatal(err)
		}
		if got.Sum != want.Sum || got.Count != want.Count {
			t.Fatalf("conflict mismatch: got (%d,%d) want (%d,%d)", got.Count, got.Sum, want.Count, want.Sum)
		}
	})
}

func TestALPCompressedBaseCacheHitZeroAlloc(t *testing.T) {
	const rows = 517
	rawVals := make([]uint64, rows)
	for i := range rows {
		rawVals[i] = uint64((i * 19) & 0xFFFF)
	}
	packed := packUintWidth(rawVals, 16)
	scale := 0.01

	for _, mode := range []string{"explicit", "autolift"} {
		t.Run(mode, func(t *testing.T) {
			ex, err := NewInstantJITExecutor(nil)
			if err != nil {
				t.Fatalf("NewInstantJITExecutor: %v", err)
			}
			defer ex.Close()

			const stripes = 100
			for s := range stripes {
				base := int64(50_000 + s*333)
				nodeImm := base
				var inBase [MaxCols]int64
				if mode == "explicit" {
					nodeImm = 0
					inBase[0] = base
				}
				p := &Program{
					NumCols:    1,
					Nodes:      []Node{ColRefALP(0, 16, nodeImm)},
					FilterNode: -1,
					ValueNode:  0,
					Sink:       SinkSumF64,
					FloatMode:  FloatStrict,
				}
				in := EvalInput{
					RowCount:       rows,
					CompressedCols: [MaxCols][]byte{0: packed},
					CompressedBase: inBase,
					ALPScale:       [MaxCols]float64{0: scale},
				}
				var got, want EvalResult
				if err := ex.Eval(p, &in, &got); err != nil {
					t.Fatalf("stripe %d Eval: %v", s, err)
				}
				if err := EvalInterpreted(p, &in, &want); err != nil {
					t.Fatalf("stripe %d EvalInterpreted: %v", s, err)
				}
				if got.Count != want.Count || math.Float64bits(got.SumF64) != math.Float64bits(want.SumF64) {
					t.Fatalf("stripe %d mismatch: got (cnt=%d sum=%.10f) want (cnt=%d sum=%.10f)",
						s, got.Count, got.SumF64, want.Count, want.SumF64)
				}
				if mode == "autolift" && in.CompressedBase[0] != 0 {
					t.Fatalf("caller EvalInput.CompressedBase mutated to %d", in.CompressedBase[0])
				}
			}

			st := ex.Stats()
			if st.Tier2Compiles != 1 {
				t.Fatalf("expected 1 single compile for %d stripes, got Tier2Compiles=%d (Tier1Hits=%d)",
					stripes, st.Tier2Compiles, st.Tier1Hits)
			}
			if st.Tier1Hits != stripes-1 {
				t.Fatalf("expected %d Tier1Hits, got %d", stripes-1, st.Tier1Hits)
			}

			// Verify static ARM64 & AMD64 codegen verifiers pass on scalar + NEON/AVX2.
			tmplP := &Program{
				NumCols:    1,
				Nodes:      []Node{ColRefALP(0, 16, 0)},
				FilterNode: -1,
				ValueNode:  0,
				Sink:       SinkSumF64,
			}
			vp, err := VerifyIR(tmplP)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			if _, _, err := vp.EmitARM64StarJoin(); err != nil {
				t.Fatalf("EmitARM64StarJoin verify: %v", err)
			}
			if _, _, err := vp.EmitARM64ALPNEON(); err != nil {
				t.Fatalf("EmitARM64ALPNEON verify: %v", err)
			}
			if _, err := vp.EmitAMD64StarJoin(); err != nil {
				t.Fatalf("EmitAMD64StarJoin verify: %v", err)
			}
			if _, err := vp.EmitAMD64ALPAVX2(); err != nil {
				t.Fatalf("EmitAMD64ALPAVX2 verify: %v", err)
			}

			// Verify 0 allocs/op on warm stripes.
			warmP := &Program{
				NumCols:    1,
				Nodes:      []Node{ColRefALP(0, 16, 99_999)},
				FilterNode: -1,
				ValueNode:  0,
				Sink:       SinkSumF64,
				FloatMode:  FloatStrict,
			}
			if mode == "explicit" {
				warmP.Nodes[0].Imm = 0
			}
			warmIn := EvalInput{
				RowCount:       rows,
				CompressedCols: [MaxCols][]byte{0: packed},
				ALPScale:       [MaxCols]float64{0: scale},
			}
			if mode == "explicit" {
				warmIn.CompressedBase[0] = 99_999
			}
			var res EvalResult
			allocs := testing.AllocsPerRun(50, func() {
				res = EvalResult{}
				if err := ex.Eval(warmP, &warmIn, &res); err != nil {
					t.Fatal(err)
				}
			})
			if allocs != 0 {
				t.Fatalf("expected 0 allocs/op on warm ALP stripe, got %v", allocs)
			}
		})
	}
}

func TestStrView16ComposableParity(t *testing.T) {
	statusSamples := []string{
		"",
		"a",
		"paid",
		"paid\x00",
		"pending",
		"cancelled",
		"paid_extended_status_value",
		"paid_extended_status_valux",
		"refunded_long_status_label_1234",
		"eu-west-1-aa",
		"eu-west-1-ab",
		"abcdefghijkl",
		"abcdefghijklm",
	}
	regionSamples := []string{
		"",
		"e",
		"eu",
		"eu-west",
		"eu-central-1",
		"eu-north-1-extended-region",
		"us-east-1",
		"ap-southeast-1-long-name",
		"eu-west-1-aa",
		"eu\x00west",
	}

	const rows = MorselRows + 73 // crosses morsel boundary!
	var statusArena, regionArena StringArena
	statusCol := make([]StringView16, rows)
	regionCol := make([]StringView16, rows)
	statusNulls := make([]uint64, (rows+63)>>6)
	regionNulls := make([]uint64, (rows+63)>>6)
	amount := make([]int64, rows)
	qty := make([]int64, rows)
	price := make([]float64, rows)
	grp := make([]int64, rows)

	for r := range rows {
		statusCol[r] = statusArena.AppendString(statusSamples[r%len(statusSamples)])
		regionCol[r] = regionArena.AppendString(regionSamples[(r*3)%len(regionSamples)])
		if r%17 == 0 {
			statusNulls[r>>6] |= uint64(1) << (uint(r) & 63)
		}
		if r%23 == 0 {
			regionNulls[r>>6] |= uint64(1) << (uint(r) & 63)
		}
		amount[r] = int64((r*37)%1200 + 100)
		qty[r] = int64((r % 7) + 1)
		price[r] = float64(amount[r]*qty[r]) * 0.25
		grp[r] = int64(r % 16)
	}
	// Inject one corrupt OOB arena descriptor to prove fail-closed (0, NULL).
	statusCol[5] = StringView16{Len: 32, Prefix: binary.BigEndian.Uint32([]byte("paid")), Tail: uint64(len(statusArena.Bytes())) + 999}

	cache := NewCodeCache(0)
	defer cache.Close()

	// Part A: All 7 StrView16Op ops across inline, OOL, empty, boundary targets.
	targets := [][]byte{
		[]byte(""),
		[]byte("e"),
		[]byte("paid"),
		[]byte("eu"),
		[]byte("abcdefghijkl"),
		[]byte("paid_extended_status_value"),
		[]byte("eu-central-1"),
	}
	ops := []StrView16Op{StrOpEq, StrOpNe, StrOpLt, StrOpLe, StrOpGt, StrOpGe, StrOpPrefix}
	for _, op := range ops {
		for _, tgt := range targets {
			p := &Program{
				NumCols:    0,
				Nodes:      []Node{StrView16Cmp(0, op, 0)},
				FilterNode: 0,
				ValueNode:  -1,
				Sink:       SinkCount,
			}
			vp, err := VerifyIR(p)
			if err != nil {
				t.Fatalf("VerifyIR op=%s tgt=%q: %v", op, tgt, err)
			}
			if _, _, err := vp.EmitARM64(); err != nil {
				t.Fatalf("EmitARM64 op=%s tgt=%q: %v", op, tgt, err)
			}
			if _, err := vp.EmitAMD64(); err != nil {
				t.Fatalf("EmitAMD64 op=%s tgt=%q: %v", op, tgt, err)
			}

			in := EvalInput{
				RowCount:       rows,
				StrViewCols:    [MaxStrViewCols][]StringView16{0: statusCol},
				StrViewArenas:  [MaxStrViewCols][]byte{0: statusArena.Bytes()},
				StrViewNulls:   [MaxStrViewCols][]uint64{0: statusNulls},
				StrViewTargets: [MaxStrViewCols][]byte{0: tgt},
			}
			cp, err := cache.Compile(p)
			if err != nil {
				t.Fatalf("Compile op=%s tgt=%q: %v", op, tgt, err)
			}
			if NativeJITSupported() && !cp.IsNative() {
				cp.Release()
				t.Fatalf("expected native code for op=%s tgt=%q", op, tgt)
			}
			var got, want EvalResult
			if err := cp.Eval(&in, &got); err != nil {
				cp.Release()
				t.Fatalf("Eval op=%s tgt=%q: %v", op, tgt, err)
			}
			cp.Release()
			if err := EvalInterpreted(p, &in, &want); err != nil {
				t.Fatalf("EvalInterpreted op=%s tgt=%q: %v", op, tgt, err)
			}
			if got.Count != want.Count {
				t.Fatalf("op=%s tgt=%q count mismatch: got %d want %d", op, tgt, got.Count, want.Count)
			}
		}
	}

	// Part B: Combined query: status = 'paid' AND region LIKE 'eu%' AND amount * qty > 1000
	buildFilterNodes := func() []Node {
		return []Node{
			StrView16Cmp(0, StrOpEq, 0),     // 0: status = 'paid'
			StrView16Cmp(1, StrOpPrefix, 1), // 1: region LIKE 'eu%'
			Binary(OpAnd, 0, 1),             // 2
			ColRef(0),                       // 3: amount
			ColRef(1),                       // 4: qty
			Binary(OpMul, 3, 4),             // 5: amount * qty
			ConstI64(1000),                  // 6
			Binary(OpGt, 5, 6),              // 7: amount * qty > 1000
			Binary(OpAnd, 2, 7),             // 8: filter root
		}
	}
	baseIn := func() EvalInput {
		return EvalInput{
			RowCount:       rows,
			RowBase:        11,
			Cols:           [MaxCols][]int64{0: amount, 1: qty, 3: grp},
			F64Cols:        [MaxCols][]float64{2: price},
			StrViewCols:    [MaxStrViewCols][]StringView16{0: statusCol, 1: regionCol},
			StrViewArenas:  [MaxStrViewCols][]byte{0: statusArena.Bytes(), 1: regionArena.Bytes()},
			StrViewNulls:   [MaxStrViewCols][]uint64{0: statusNulls, 1: regionNulls},
			StrViewTargets: [MaxStrViewCols][]byte{0: []byte("paid"), 1: []byte("eu")},
		}
	}

	checkProgram := func(name string, p *Program, verifyHash bool, check func(t *testing.T, inGot, inWant *EvalInput, got, want EvalResult)) {
		t.Run(name, func(t *testing.T) {
			vp, err := VerifyIR(p)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			// Always verify both ARM64 and AMD64 streams!
			switch p.Sink {
			case SinkHashGroupMultiAgg:
				if _, _, _, err := vp.EmitARM64HashMultiAgg(); err != nil {
					t.Fatalf("EmitARM64HashMultiAgg: %v", err)
				}
				if _, err := vp.EmitAMD64HashMultiAgg(); err != nil {
					t.Fatalf("EmitAMD64HashMultiAgg: %v", err)
				}
			case SinkMultiAgg:
				if _, _, _, err := vp.EmitARM64MultiAgg(); err != nil {
					t.Fatalf("EmitARM64MultiAgg: %v", err)
				}
				if _, err := vp.EmitAMD64MultiAgg(); err != nil {
					t.Fatalf("EmitAMD64MultiAgg: %v", err)
				}
			default:
				if vp.UsesF64 {
					if _, _, err := vp.EmitARM64F64(); err != nil {
						t.Fatalf("EmitARM64F64: %v", err)
					}
					if _, err := vp.EmitAMD64F64(); err != nil {
						t.Fatalf("EmitAMD64F64: %v", err)
					}
				} else {
					if _, _, err := vp.EmitARM64(); err != nil {
						t.Fatalf("EmitARM64: %v", err)
					}
					if _, err := vp.EmitAMD64(); err != nil {
						t.Fatalf("EmitAMD64: %v", err)
					}
				}
			}
			_ = verifyHash

			cp, err := cache.Compile(p)
			if err != nil {
				t.Fatalf("Compile: %v", err)
			}
			defer cp.Release()
			if NativeJITSupported() && !cp.IsNative() {
				t.Fatalf("expected native execution, got %s", cp.Explain())
			}

			inGot := baseIn()
			inWant := baseIn()
			switch p.Sink {
			case SinkFilterIndices:
				inGot.OutIndices = make([]uint32, rows)
				inWant.OutIndices = make([]uint32, rows)
			case SinkHashGroupMultiAgg:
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
				t.Fatalf("Eval: %v", err)
			}
			if err := EvalInterpreted(p, &inWant, &want); err != nil {
				t.Fatalf("EvalInterpreted: %v", err)
			}
			if got.Count != want.Count {
				t.Fatalf("count mismatch: got %d want %d", got.Count, want.Count)
			}
			if check != nil {
				check(t, &inGot, &inWant, got, want)
			}
		})
	}

	checkProgram("SinkCount", &Program{
		NumCols: 2, Nodes: buildFilterNodes(), FilterNode: 8, ValueNode: -1, Sink: SinkCount,
	}, false, nil)

	checkProgram("SinkSumI64", &Program{
		NumCols: 2, Nodes: buildFilterNodes(), FilterNode: 8, ValueNode: 5, Sink: SinkSumI64,
	}, false, func(t *testing.T, _, _ *EvalInput, got, want EvalResult) {
		if got.Sum != want.Sum {
			t.Fatalf("sum mismatch: got %d want %d", got.Sum, want.Sum)
		}
	})

	f64Nodes := append(buildFilterNodes(), F64ColRef(2))
	checkProgram("SinkSumF64", &Program{
		NumCols: 3, Nodes: f64Nodes, FilterNode: 8, ValueNode: 9, Sink: SinkSumF64, FloatMode: FloatStrict,
	}, false, func(t *testing.T, _, _ *EvalInput, got, want EvalResult) {
		if math.Float64bits(got.SumF64) != math.Float64bits(want.SumF64) {
			t.Fatalf("sumF64 mismatch: got %.10f want %.10f", got.SumF64, want.SumF64)
		}
	})

	checkProgram("SinkFilterIndices", &Program{
		NumCols: 2, Nodes: buildFilterNodes(), FilterNode: 8, ValueNode: -1, Sink: SinkFilterIndices,
	}, false, func(t *testing.T, inGot, inWant *EvalInput, got, want EvalResult) {
		for idx := uint64(0); idx < want.Count; idx++ {
			if inGot.OutIndices[idx] != inWant.OutIndices[idx] {
				t.Fatalf("idx[%d] mismatch: got %d want %d", idx, inGot.OutIndices[idx], inWant.OutIndices[idx])
			}
		}
	})

	checkProgram("SinkMultiAgg", &Program{
		NumCols:    3,
		Nodes:      f64Nodes,
		FilterNode: 8,
		ValueNode:  -1,
		Sink:       SinkMultiAgg,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumI64, ValueNode: 5},
			{Op: AggSumF64, ValueNode: 9},
		},
	}, false, func(t *testing.T, _, _ *EvalInput, got, want EvalResult) {
		if got.AggResults[0].Count != want.AggResults[0].Count ||
			got.AggResults[1].SumI64 != want.AggResults[1].SumI64 ||
			math.Float64bits(got.AggResults[2].SumF64) != math.Float64bits(want.AggResults[2].SumF64) {
			t.Fatalf("multiagg mismatch:\ngot  %+v\nwant %+v", got.AggResults[:3], want.AggResults[:3])
		}
	})

	checkProgram("SinkHashGroupMultiAgg", &Program{
		NumCols:    4,
		Nodes:      f64Nodes,
		FilterNode: 8,
		ValueNode:  -1,
		GroupCol:   3,
		Sink:       SinkHashGroupMultiAgg,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumI64, ValueNode: 5},
			{Op: AggSumF64, ValueNode: 9},
		},
	}, true, func(t *testing.T, inGot, inWant *EvalInput, got, want EvalResult) {
		if got.HashGroups != want.HashGroups {
			t.Fatalf("hashGroups mismatch: got %d want %d", got.HashGroups, want.HashGroups)
		}
		for s := range inWant.HashKeys {
			if inGot.HashCounts[s] != inWant.HashCounts[s] {
				t.Fatalf("slot %d count mismatch: got %d want %d", s, inGot.HashCounts[s], inWant.HashCounts[s])
			}
			if inWant.HashCounts[s] == 0 {
				continue
			}
			if inGot.HashKeys[s] != inWant.HashKeys[s] {
				t.Fatalf("slot %d key mismatch: got %d want %d", s, inGot.HashKeys[s], inWant.HashKeys[s])
			}
			for ai := range 3 {
				if inGot.HashAggCounts[ai][s] != inWant.HashAggCounts[ai][s] ||
					inGot.HashAggVals[ai][s] != inWant.HashAggVals[ai][s] {
					t.Fatalf("slot %d agg %d mismatch: got (%d,%d) want (%d,%d)",
						s, ai, inGot.HashAggCounts[ai][s], inGot.HashAggVals[ai][s],
						inWant.HashAggCounts[ai][s], inWant.HashAggVals[ai][s])
				}
			}
		}
	})
}

func BenchmarkALPCompressedBase(b *testing.B) {
	const rows = 16384
	rawVals := make([]uint64, rows)
	for i := range rows {
		rawVals[i] = uint64((i * 19) & 0xFFFF)
	}
	packed := packUintWidth(rawVals, 16)
	scale := 0.01

	b.Run("autolift_100stripes", func(b *testing.B) {
		ex, err := NewInstantJITExecutor(nil)
		if err != nil {
			b.Fatal(err)
		}
		defer ex.Close()
		var progs [100]Program
		for s := range 100 {
			progs[s] = Program{
				NumCols:    1,
				Nodes:      []Node{ColRefALP(0, 16, int64(50_000+s*333))},
				FilterNode: -1,
				ValueNode:  0,
				Sink:       SinkSumF64,
				FloatMode:  FloatFast,
			}
		}
		in := EvalInput{
			RowCount:       rows,
			CompressedCols: [MaxCols][]byte{0: packed},
			ALPScale:       [MaxCols]float64{0: scale},
		}
		var res EvalResult
		// Warm up single template.
		if err := ex.Eval(&progs[0], &in, &res); err != nil {
			b.Fatal(err)
		}
		b.ResetTimer()
		b.ReportAllocs()
		for i := range b.N {
			res = EvalResult{}
			if err := ex.Eval(&progs[i%100], &in, &res); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("explicit_base_100stripes", func(b *testing.B) {
		ex, err := NewInstantJITExecutor(nil)
		if err != nil {
			b.Fatal(err)
		}
		defer ex.Close()
		p := Program{
			NumCols:    1,
			Nodes:      []Node{ColRefALP(0, 16, 0)},
			FilterNode: -1,
			ValueNode:  0,
			Sink:       SinkSumF64,
			FloatMode:  FloatFast,
		}
		in := EvalInput{
			RowCount:       rows,
			CompressedCols: [MaxCols][]byte{0: packed},
			ALPScale:       [MaxCols]float64{0: scale},
		}
		var res EvalResult
		if err := ex.Eval(&p, &in, &res); err != nil {
			b.Fatal(err)
		}
		b.ResetTimer()
		b.ReportAllocs()
		for i := range b.N {
			in.CompressedBase[0] = int64(50_000 + (i%100)*333)
			res = EvalResult{}
			if err := ex.Eval(&p, &in, &res); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkStrView16Composable(b *testing.B) {
	const rows = 16384
	statuses := []string{"paid", "pending", "cancelled", "paid", "refunded", "paid_vip_member"}
	regions := []string{"eu-west-1", "us-east-1", "eu-central-1", "ap-south-1", "eu-north-1-extended"}
	var statusArena, regionArena StringArena
	statusCol := make([]StringView16, rows)
	regionCol := make([]StringView16, rows)
	amount := make([]int64, rows)
	qty := make([]int64, rows)
	for r := range rows {
		statusCol[r] = statusArena.AppendString(statuses[r%len(statuses)])
		regionCol[r] = regionArena.AppendString(regions[(r*3)%len(regions)])
		amount[r] = int64((r*37)%1200 + 100)
		qty[r] = int64((r % 7) + 1)
	}

	b.Run("fused_single_pass", func(b *testing.B) {
		p := &Program{
			NumCols: 2,
			Nodes: []Node{
				StrView16Cmp(0, StrOpEq, 0),
				StrView16Cmp(1, StrOpPrefix, 1),
				Binary(OpAnd, 0, 1),
				ColRef(0),
				ColRef(1),
				Binary(OpMul, 3, 4),
				ConstI64(1000),
				Binary(OpGt, 5, 6),
				Binary(OpAnd, 2, 7),
			},
			FilterNode: 8,
			ValueNode:  5,
			Sink:       SinkSumI64,
		}
		cache := NewCodeCache(0)
		defer cache.Close()
		cp, err := cache.Compile(p)
		if err != nil {
			b.Fatal(err)
		}
		defer cp.Release()
		in := EvalInput{
			RowCount:       rows,
			Cols:           [MaxCols][]int64{0: amount, 1: qty},
			StrViewCols:    [MaxStrViewCols][]StringView16{0: statusCol, 1: regionCol},
			StrViewArenas:  [MaxStrViewCols][]byte{0: statusArena.Bytes(), 1: regionArena.Bytes()},
			StrViewTargets: [MaxStrViewCols][]byte{0: []byte("paid"), 1: []byte("eu")},
		}
		var res EvalResult
		b.ResetTimer()
		b.ReportAllocs()
		for range b.N {
			res = EvalResult{}
			if err := cp.Eval(&in, &res); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("two_pass_bitmask", func(b *testing.B) {
		s1, err := CompileStrView16(StrView16Query{Op: StrOpEq, Sink: SinkFilterBitmask})
		if err != nil {
			b.Fatal(err)
		}
		defer s1.Release()
		s2, err := CompileStrView16(StrView16Query{Op: StrOpPrefix, Sink: SinkFilterBitmask})
		if err != nil {
			b.Fatal(err)
		}
		defer s2.Release()
		nWords := (rows + 63) >> 6
		bm1 := make([]uint64, nWords)
		bm2 := make([]uint64, nWords)
		in1 := StrView16Input{RowCount: rows, Col: statusCol, Arena: statusArena.Bytes(), ColNoNull: true, Target: []byte("paid"), OutBitmask: bm1}
		in2 := StrView16Input{RowCount: rows, Col: regionCol, Arena: regionArena.Bytes(), ColNoNull: true, Target: []byte("eu"), OutBitmask: bm2}
		b.ResetTimer()
		b.ReportAllocs()
		for range b.N {
			var r1, r2 EvalResult
			if err := s1.Eval(&in1, &r1); err != nil {
				b.Fatal(err)
			}
			if err := s2.Eval(&in2, &r2); err != nil {
				b.Fatal(err)
			}
			var sum int64
			for w := range nWords {
				m := bm1[w] & bm2[w]
				base := w << 6
				for m != 0 {
					tz := m & -m
					bit := 0
					for x := tz >> 1; x != 0; x >>= 1 {
						bit++
					}
					idx := base + bit
					prod := amount[idx] * qty[idx]
					if prod > 1000 {
						sum += prod
					}
					m &^= tz
				}
			}
			_ = sum
		}
	})
}
