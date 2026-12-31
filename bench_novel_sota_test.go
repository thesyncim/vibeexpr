package exprjit

import (
	"fmt"
	"math"
	"testing"
)

func benchPackUintRows(vals []uint64, width uint) []byte {
	n := len(vals)
	out := make([]byte, (n*int(width)+7)>>3)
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

func unbenchPackUintRowsInto(dst []int64, data []byte, rows int, width uint) {
	for r := range rows {
		dst[r] = int64(readPackedUint(data, r, width))
	}
}

func unpackZigZagRowsInto(dst []int64, data []byte, rows int, width uint) {
	for r := range rows {
		u := readPackedUint(data, r, width)
		dst[r] = int64((u >> 1) ^ -(u & 1))
	}
}

func unpackFORRowsInto(dst []int64, data []byte, rows int, width uint, base int64) {
	for r := range rows {
		dst[r] = int64(readPackedUint(data, r, width)) + base
	}
}

func encodeZigZagW(v int64, width uint) uint64 {
	mask := (uint64(1) << width) - 1
	return ((uint64(v) << 1) ^ uint64(v>>63)) & mask
}

func TestOptNovelCompressedBounds(t *testing.T) {
	widths := []uint64{2, 4, 8, 16, 32}

	for _, w := range widths {
		maxU := (uint64(1) << uint(w)) - 1
		half := int64(1) << uint(w-1)
		forBase := int64(10_000)

		cases := []struct {
			name   string
			col    Node
			lo, hi int64
			isFOR  bool
		}{
			{name: fmt.Sprintf("BitPacked/w=%d", w), col: ColRefBitPacked(0, w), lo: 0, hi: int64(maxU)},
			{name: fmt.Sprintf("ZigZagW/w=%d", w), col: ColRefZigZagW(0, w), lo: -half, hi: half - 1},
			{name: fmt.Sprintf("FOR/w=%d", w), col: ColRefFOR(0, w, forBase), lo: forBase, hi: forBase + int64(maxU), isFOR: true},
			{name: fmt.Sprintf("FOR_MinInt64/w=%d", w), col: ColRefFOR(0, w, math.MinInt64), lo: math.MinInt64, hi: math.MinInt64 + int64(maxU), isFOR: true},
			{name: fmt.Sprintf("FOR_NearMaxInt64/w=%d", w), col: ColRefFOR(0, w, math.MaxInt64-int64(maxU)), lo: math.MaxInt64 - int64(maxU), hi: math.MaxInt64, isFOR: true},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				nonNull := []ColRange{{Min: math.MinInt64, Max: math.MaxInt64, HasNulls: false}}
				nullable := []ColRange{{Min: math.MinInt64, Max: math.MaxInt64, HasNulls: true}}
				if tc.isFOR {
					// Without caller-provided bounds, OpColRefFOR must stay conservative
					// because runtime CompressedBase is not known at compile time.
					probeC := tc.lo
					if probeC == math.MinInt64 {
						probeC = tc.hi
					}
					p := Program{
						NumCols:    1,
						Nodes:      []Node{tc.col, ConstI64(probeC), Binary(OpGe, 0, 1)},
						FilterNode: 2,
						ValueNode:  -1,
						GroupCol:   -1,
						Sink:       SinkCount,
					}
					vp, err := VerifyIR(&p)
					if err != nil {
						t.Fatalf("VerifyIR: %v", err)
					}
					if _, st := vp.PartialEval(nonNull); st != BlockPartial {
						t.Fatalf("unbounded FOR non-null status: got %v want BlockPartial", st)
					}
					if _, st := vp.PartialEval(nullable); st != BlockPartial {
						t.Fatalf("unbounded FOR nullable status: got %v want BlockPartial", st)
					}
					nonNull = []ColRange{{Min: tc.lo, Max: tc.hi, HasNulls: false}}
					nullable = []ColRange{{Min: tc.lo, Max: tc.hi, HasNulls: true}}
				}

				check := func(op Op, c int64, wantNonNull, wantNullable BlockStatus) {
					p := Program{
						NumCols:    1,
						Nodes:      []Node{tc.col, ConstI64(c), Binary(op, 0, 1)},
						FilterNode: 2,
						ValueNode:  -1,
						GroupCol:   -1,
						Sink:       SinkCount,
					}
					vp, err := VerifyIR(&p)
					if err != nil {
						t.Fatalf("VerifyIR: %v", err)
					}
					_, stNN := vp.PartialEval(nonNull)
					if stNN != wantNonNull {
						t.Fatalf("op=%v c=%d non-null status: got %v want %v", op, c, stNN, wantNonNull)
					}
					_, stNull := vp.PartialEval(nullable)
					if stNull != wantNullable {
						t.Fatalf("op=%v c=%d nullable status: got %v want %v", op, c, stNull, wantNullable)
					}
				}

				check(OpGe, tc.lo, BlockAllMatch, BlockPartial)
				check(OpLe, tc.hi, BlockAllMatch, BlockPartial)
				if tc.lo > math.MinInt64 {
					check(OpLt, tc.lo, BlockSkip, BlockSkip)
					check(OpGt, tc.lo-1, BlockAllMatch, BlockPartial)
				}
				if tc.hi < math.MaxInt64 {
					check(OpGt, tc.hi, BlockSkip, BlockSkip)
					check(OpLt, tc.hi+1, BlockAllMatch, BlockPartial)
				}
				// Tight endpoints must remain partial.
				check(OpGe, tc.hi, BlockPartial, BlockPartial)
				check(OpLe, tc.lo, BlockPartial, BlockPartial)
			})
		}

		// Overflow safety: base = MaxInt64 - maxU + 1 wraps past MaxInt64 and must stay conservative.
		ovfBase := math.MaxInt64 - int64(maxU) + 1
		ovfProg := Program{
			NumCols:    1,
			Nodes:      []Node{ColRefFOR(0, w, ovfBase), ConstI64(ovfBase), Binary(OpGe, 0, 1)},
			FilterNode: 2,
			ValueNode:  -1,
			GroupCol:   -1,
			Sink:       SinkCount,
		}
		vp, err := VerifyIR(&ovfProg)
		if err != nil {
			t.Fatalf("VerifyIR overflow FOR w=%d: %v", w, err)
		}
		if _, st := vp.PartialEval([]ColRange{{Min: math.MinInt64, Max: math.MaxInt64, HasNulls: false}}); st != BlockPartial {
			t.Fatalf("overflow FOR w=%d base=%d must stay BlockPartial, got %v", w, ovfBase, st)
		}
	}
}

func TestOptNovelPredicate3VL(t *testing.T) {
	// Include every representable value of 2-bit unsigned [0..3] plus a NULL row.
	packed := benchPackUintRows([]uint64{0, 1, 2, 3, 2, 0}, 2)
	nulls := []uint64{1 << 4} // row 4 is NULL
	inNull := EvalInput{RowCount: 6}
	inNull.CompressedCols[0] = packed
	inNull.ColNulls[0] = nulls
	inNonNull := EvalInput{RowCount: 6}
	inNonNull.CompressedCols[0] = packed

	checkParity := func(name string, p Program, ranges []ColRange, in *EvalInput) *Program {
		t.Helper()
		vp, err := VerifyIR(&p)
		if err != nil {
			t.Fatalf("%s VerifyIR: %v", name, err)
		}
		optP, _ := vp.PartialEval(ranges)
		if _, err := VerifyIR(optP); err != nil {
			t.Fatalf("%s opt VerifyIR: %v", name, err)
		}
		var want, got EvalResult
		if err := EvalInterpreted(&p, in, &want); err != nil {
			t.Fatalf("%s EvalInterpreted(orig): %v", name, err)
		}
		if err := EvalInterpreted(optP, in, &got); err != nil {
			t.Fatalf("%s EvalInterpreted(opt): %v", name, err)
		}
		if want != got {
			t.Fatalf("%s mismatch: got %+v want %+v", name, got, want)
		}
		return optP
	}

	// Single-sided BETWEEN simplification preserving SQL 3VL on NULL rows.
	betweenLo := Program{
		NumCols:    1,
		Nodes:      []Node{ColRefBitPacked(0, 2), ConstI64(-5), ConstI64(1), Ternary(OpBetween, 0, 1, 2)},
		FilterNode: 3,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	optLo := checkParity("between_lo_nullable", betweenLo, nil, &inNull)
	if optLo.Nodes[optLo.FilterNode].Op != OpLe {
		t.Fatalf("expected OpBetween with always-true lower bound to simplify to OpLe, got %+v", optLo.Nodes)
	}
	// Check expression-level 3VL with NOT wrapper: NOT(NULL BETWEEN -5 AND 3) is NULL (must NOT drop row 4 as TRUE).
	notBetween := Program{
		NumCols:    1,
		Nodes:      []Node{ColRefBitPacked(0, 2), ConstI64(-5), ConstI64(3), Ternary(OpBetween, 0, 1, 2), Unary(OpNot, 3)},
		FilterNode: 4,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
	}
	checkParity("not_between_full_nullable", notBetween, nil, &inNull)
	var nbRes EvalResult
	if err := EvalInterpreted(&notBetween, &inNull, &nbRes); err != nil || nbRes.Count != 0 {
		t.Fatalf("expected NOT(BETWEEN -5..3) count=0 (NULL dropped), got count=%d err=%v", nbRes.Count, err)
	}

	// Single-sided intersect simplification: (x >= 0) AND (x <= 1) -> x <= 1.
	andPred := Program{
		NumCols: 1,
		Nodes: []Node{
			ColRefBitPacked(0, 2),
			ConstI64(0),
			Binary(OpGe, 0, 1),
			ConstI64(1),
			Binary(OpLe, 0, 3),
			Binary(OpAnd, 2, 4),
		},
		FilterNode: 5,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	optAnd := checkParity("intersect_nullable", andPred, nil, &inNull)
	if optAnd.Nodes[optAnd.FilterNode].Op != OpLe {
		t.Fatalf("expected redundant lower bound in AND to simplify to OpLe, got %+v", optAnd.Nodes)
	}
	checkParity("intersect_nonnull", andPred, []ColRange{{Min: 0, Max: 3, HasNulls: false}}, &inNonNull)

	// NOT(x <= 3) skips both nullable (alwaysFN) and non-NULL (const false).
	notLe := Program{
		NumCols:    1,
		Nodes:      []Node{ColRefBitPacked(0, 2), ConstI64(3), Binary(OpLe, 0, 1), Unary(OpNot, 2)},
		FilterNode: 3,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
	}
	vpNotLe, err := VerifyIR(&notLe)
	if err != nil {
		t.Fatal(err)
	}
	if _, st := vpNotLe.PartialEval(nil); st != BlockSkip {
		t.Fatalf("expected NOT(bitpacked(w=2) <= 3) nullable BlockSkip, got %v", st)
	}
	if _, st := vpNotLe.PartialEval([]ColRange{{Min: 0, Max: 3, HasNulls: false}}); st != BlockSkip {
		t.Fatalf("expected NOT(bitpacked(w=2) <= 3) non-null BlockSkip, got %v", st)
	}
	checkParity("not_le_nullable", notLe, nil, &inNull)

	// Out-of-range and full-cover OpInBitset64.
	inOut := Program{
		NumCols:    1,
		Nodes:      []Node{ColRefBitPacked(0, 2), InBitset64(0, 4, 0xF)},
		FilterNode: 1,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
	}
	vpInOut, _ := VerifyIR(&inOut)
	if _, st := vpInOut.PartialEval(nil); st != BlockSkip {
		t.Fatalf("expected out-of-range OpInBitset64 BlockSkip, got %v", st)
	}
	checkParity("in_out_nullable", inOut, nil, &inNull)

	inAll := Program{
		NumCols:    1,
		Nodes:      []Node{ColRefBitPacked(0, 2), InBitset64(0, 0, 0xF)},
		FilterNode: 1,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
	}
	vpInAll, _ := VerifyIR(&inAll)
	if _, st := vpInAll.PartialEval(nil); st != BlockPartial {
		t.Fatalf("expected nullable full-cover OpInBitset64 to stay BlockPartial, got %v", st)
	}
	if _, st := vpInAll.PartialEval([]ColRange{{Min: 0, Max: 3, HasNulls: false}}); st != BlockAllMatch {
		t.Fatalf("expected non-null full-cover OpInBitset64 BlockAllMatch, got %v", st)
	}
	checkParity("in_all_nullable", inAll, nil, &inNull)
}

func TestOptNovelHashProbe3VLAndCSE(t *testing.T) {
	nonNullKey := []ColRange{{Min: 0, Max: 100, HasNulls: false}}

	// OpHashProbeI64 can return NULL even when key is non-NULL:
	// IS NULL, IS NOT NULL, and COALESCE MUST NOT be eliminated!
	pProbeNull := Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), HashProbeI64(0), Unary(OpIsNotNull, 1)},
		FilterNode: 2,
		ValueNode:  1,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	vpProbeNull, err := VerifyIR(&pProbeNull)
	if err != nil {
		t.Fatal(err)
	}
	optProbeNull, st := vpProbeNull.PartialEval(nonNullKey)
	if st != BlockPartial {
		t.Fatalf("OpHashProbeI64 IS NOT NULL must stay BlockPartial even for non-NULL key, got %v", st)
	}
	if optProbeNull.FilterNode < 0 || optProbeNull.Nodes[optProbeNull.FilterNode].Op != OpIsNotNull {
		t.Fatalf("OpHashProbeI64 IS NOT NULL was wrongly eliminated: %+v", optProbeNull.Nodes)
	}

	pCoalesce := Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), HashProbeI64(0), ConstI64(99), Binary(OpCoalesce, 1, 2)},
		FilterNode: -1,
		ValueNode:  3,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	vpCoal, _ := VerifyIR(&pCoalesce)
	optCoal, _ := vpCoal.PartialEval(nonNullKey)
	if optCoal.Nodes[optCoal.ValueNode].Op != OpCoalesce {
		t.Fatalf("COALESCE(OpHashProbeI64, 99) was wrongly eliminated: %+v", optCoal.Nodes)
	}

	// OpHashProbeExists propagates NULL strictly from key, has [0,1] range, never constant-folds.
	pExistsNull := Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), HashProbeExists(0), Unary(OpIsNotNull, 1)},
		FilterNode: 2,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
	}
	vpExNull, _ := VerifyIR(&pExistsNull)
	if _, st := vpExNull.PartialEval(nil); st != BlockPartial {
		t.Fatalf("nullable key OpHashProbeExists IS NOT NULL must stay BlockPartial, got %v", st)
	}
	if _, st := vpExNull.PartialEval(nonNullKey); st != BlockAllMatch {
		t.Fatalf("non-NULL key OpHashProbeExists IS NOT NULL must be BlockAllMatch, got %v", st)
	}

	// Constant key must NOT constant-fold OpHashProbeExists or OpHashProbeI64.
	pConstKey := Program{
		NumCols:    0,
		Nodes:      []Node{ConstI64(42), HashProbeExists(0), HashProbeI64(0)},
		FilterNode: 1,
		ValueNode:  2,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	optConstKey, err := Optimize(&pConstKey)
	if err != nil {
		t.Fatal(err)
	}
	if optConstKey.Nodes[optConstKey.FilterNode].Op != OpHashProbeExists ||
		optConstKey.Nodes[optConstKey.ValueNode].Op != OpHashProbeI64 {
		t.Fatalf("hash probe with const key was wrongly constant-folded: %+v", optConstKey.Nodes)
	}

	// Exact CSE for identical compressed column and hash-probe nodes.
	pCSE := Program{
		NumCols: 2,
		Nodes: []Node{
			ColRefBitPacked(0, 4),
			ColRefBitPacked(0, 4), // duplicate -> CSE
			ColRefFOR(1, 8, 100),
			ColRefFOR(1, 8, 100), // duplicate -> CSE
			ColRefFOR(1, 8, 200), // distinct Imm -> NOT CSE
			Binary(OpAdd, 0, 1),
			Binary(OpAdd, 2, 3),
			Binary(OpAdd, 6, 4),
			Binary(OpAdd, 5, 7),
			HashProbeI64(0),
			HashProbeI64(0), // duplicate -> CSE
			HashProbeI64(2), // distinct A -> NOT CSE
			Binary(OpAdd, 9, 10),
			Binary(OpAdd, 12, 11),
			Binary(OpAdd, 8, 13),
		},
		FilterNode: -1,
		ValueNode:  14,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	optCSE, err := Optimize(&pCSE)
	if err != nil {
		t.Fatal(err)
	}
	var cntBP, cntFOR, cntProbe int
	for _, n := range optCSE.Nodes {
		switch n.Op {
		case OpColRefBitPacked:
			cntBP++
		case OpColRefFOR:
			cntFOR++
		case OpHashProbeI64:
			cntProbe++
		}
	}
	if cntBP != 1 || cntFOR != 2 || cntProbe != 2 {
		t.Fatalf("unexpected CSE counts: bitpacked=%d (want 1) for=%d (want 2) probe=%d (want 2) nodes=%+v",
			cntBP, cntFOR, cntProbe, optCSE.Nodes)
	}
}

func BenchmarkNovelCompressedCols(b *testing.B) {
	const rows = 65536
	widths := []uint64{2, 4, 8, 16, 32}

	for _, w := range widths {
		maxU := (uint64(1) << uint(w)) - 1
		rawU := make([]uint64, rows)
		rawZZ := make([]uint64, rows)
		forBase := int64(1_000_000)
		rawFOR := make([]uint64, rows)

		x := uint64(0x123456789abcdef0) ^ w
		half := int64(1) << uint(w-1)
		for r := range rows {
			x = HashMix64(x + 1)
			u := x & maxU
			rawU[r] = u
			zzVal := int64(u) - half
			rawZZ[r] = encodeZigZagW(zzVal, uint(w))
			rawFOR[r] = u
		}

		packedBP := benchPackUintRows(rawU, uint(w))
		packedZZ := benchPackUintRows(rawZZ, uint(w))
		packedFOR := benchPackUintRows(rawFOR, uint(w))
		unpacked := make([]int64, rows)

		// Threshold selects ~50% of rows for each encoding.
		bpThresh := int64(maxU >> 1)
		zzThresh := int64(0)
		forThresh := forBase + int64(maxU>>1)

		kinds := []struct {
			name   string
			colOp  Node
			packed []byte
			thresh int64
			unpack func(dst []int64, src []byte)
		}{
			{
				name:   "BitPacked",
				colOp:  ColRefBitPacked(0, w),
				packed: packedBP,
				thresh: bpThresh,
				unpack: func(dst []int64, src []byte) { unbenchPackUintRowsInto(dst, src, rows, uint(w)) },
			},
			{
				name:   "ZigZagW",
				colOp:  ColRefZigZagW(0, w),
				packed: packedZZ,
				thresh: zzThresh,
				unpack: func(dst []int64, src []byte) { unpackZigZagRowsInto(dst, src, rows, uint(w)) },
			},
			{
				name:   "FOR",
				colOp:  ColRefFOR(0, w, forBase),
				packed: packedFOR,
				thresh: forThresh,
				unpack: func(dst []int64, src []byte) { unpackFORRowsInto(dst, src, rows, uint(w), forBase) },
			},
		}

		for _, k := range kinds {
			compProg := Program{
				NumCols:    1,
				Nodes:      []Node{k.colOp, ConstI64(k.thresh), Binary(OpGe, 0, 1)},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			}
			flatProg := Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), ConstI64(k.thresh), Binary(OpGe, 0, 1)},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			}
			inComp := EvalInput{RowCount: rows}
			inComp.CompressedCols[0] = k.packed
			inFlat := EvalInput{RowCount: rows}
			inFlat.Cols[0] = unpacked

			// Verify parity before timing.
			k.unpack(unpacked, k.packed)
			var resComp, resFlat EvalResult
			if err := EvalInterpreted(&compProg, &inComp, &resComp); err != nil {
				b.Fatal(err)
			}
			if err := EvalInterpreted(&flatProg, &inFlat, &resFlat); err != nil {
				b.Fatal(err)
			}
			if resComp != resFlat {
				b.Fatalf("%s w=%d parity mismatch: comp=%+v flat=%+v", k.name, w, resComp, resFlat)
			}

			b.Run(fmt.Sprintf("%s/w=%d/Unpack+Interp", k.name, w), func(b *testing.B) {
				b.ReportAllocs()
				b.SetBytes(int64(len(k.packed)))
				for b.Loop() {
					k.unpack(unpacked, k.packed)
					var res EvalResult
					if err := EvalInterpreted(&flatProg, &inFlat, &res); err != nil {
						b.Fatal(err)
					}
					benchSinkI64 = res.Sum
					benchSinkU64 = res.Count
				}
			})
			b.Run(fmt.Sprintf("%s/w=%d/ZeroDecomp", k.name, w), func(b *testing.B) {
				b.ReportAllocs()
				b.SetBytes(int64(len(k.packed)))
				for b.Loop() {
					var res EvalResult
					if err := EvalInterpreted(&compProg, &inComp, &res); err != nil {
						b.Fatal(err)
					}
					benchSinkI64 = res.Sum
					benchSinkU64 = res.Count
				}
			})
		}
	}
}

func BenchmarkNovelHashProbe(b *testing.B) {
	const (
		probeRows = 65536
		dimKeys   = 4096
	)

	keysDim := make([]int64, dimKeys)
	valsDim := make([]int64, dimKeys)
	goSet := make(map[int64]struct{}, dimKeys)
	goMap := make(map[int64]int64, dimKeys)
	for i := range dimKeys {
		k := int64(HashMix64(uint64(i + 1000)))
		v := int64(i*17 + 3)
		keysDim[i] = k
		valsDim[i] = v
		goSet[k] = struct{}{}
		goMap[k] = v
	}

	probeCol := make([]int64, probeRows)
	payCol := make([]int64, probeRows)
	x := uint64(0xdeadbeefcafebabe)
	for r := range probeRows {
		x = HashMix64(x + 1)
		if (x & 1) == 0 {
			probeCol[r] = keysDim[int(x>>1)%dimKeys]
		} else {
			probeCol[r] = int64(x) | 1 // likely miss
		}
		payCol[r] = int64((x >> 16) & 0xFFFF)
	}

	pKeysExists, _, pOccExists := BuildHashProbeTable(keysDim, nil)
	pKeysI64, pValsI64, pOccI64 := BuildHashProbeTable(keysDim, valsDim)

	inExists := EvalInput{
		RowCount:      probeRows,
		ProbeKeys:     pKeysExists,
		ProbeOccupied: pOccExists,
	}
	inExists.Cols[0] = probeCol
	inExists.Cols[1] = payCol

	progExists := Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(0), HashProbeExists(0), ColRef(1)},
		FilterNode: 1,
		ValueNode:  2,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}

	inI64 := EvalInput{
		RowCount:      probeRows,
		ProbeKeys:     pKeysI64,
		ProbeVals:     pValsI64,
		ProbeOccupied: pOccI64,
	}
	inI64.Cols[0] = probeCol

	progI64 := Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), HashProbeI64(0), Unary(OpIsNotNull, 1)},
		FilterNode: 2,
		ValueNode:  1,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}

	// Verify parity for both probe modes before timing.
	var wantExSum, wantI64Sum int64
	var wantExCnt, wantI64Cnt uint64
	for r := range probeRows {
		if _, ok := goSet[probeCol[r]]; ok {
			wantExSum += payCol[r]
			wantExCnt++
		}
		if v, ok := goMap[probeCol[r]]; ok {
			wantI64Sum += v
			wantI64Cnt++
		}
	}
	var gotEx, gotI64 EvalResult
	if err := EvalInterpreted(&progExists, &inExists, &gotEx); err != nil {
		b.Fatal(err)
	}
	if gotEx.Sum != wantExSum || gotEx.Count != wantExCnt {
		b.Fatalf("HashProbeExists parity mismatch: got (%d,%d) want (%d,%d)", gotEx.Sum, gotEx.Count, wantExSum, wantExCnt)
	}
	if err := EvalInterpreted(&progI64, &inI64, &gotI64); err != nil {
		b.Fatal(err)
	}
	if gotI64.Sum != wantI64Sum || gotI64.Count != wantI64Cnt {
		b.Fatalf("HashProbeI64 parity mismatch: got (%d,%d) want (%d,%d)", gotI64.Sum, gotI64.Count, wantI64Sum, wantI64Cnt)
	}

	b.Run("Exists/FusedProbe", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(probeRows * 8)
		for b.Loop() {
			var res EvalResult
			if err := EvalInterpreted(&progExists, &inExists, &res); err != nil {
				b.Fatal(err)
			}
			benchSinkI64 = res.Sum
			benchSinkU64 = res.Count
		}
	})
	b.Run("Exists/GoMap", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(probeRows * 8)
		for b.Loop() {
			var sum int64
			var cnt uint64
			for r := range probeRows {
				if _, ok := goSet[probeCol[r]]; ok {
					sum += payCol[r]
					cnt++
				}
			}
			benchSinkI64 = sum
			benchSinkU64 = cnt
		}
	})
	b.Run("LookupI64/FusedProbe", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(probeRows * 8)
		for b.Loop() {
			var res EvalResult
			if err := EvalInterpreted(&progI64, &inI64, &res); err != nil {
				b.Fatal(err)
			}
			benchSinkI64 = res.Sum
			benchSinkU64 = res.Count
		}
	})
	b.Run("LookupI64/GoMap", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(probeRows * 8)
		for b.Loop() {
			var sum int64
			var cnt uint64
			for r := range probeRows {
				if v, ok := goMap[probeCol[r]]; ok {
					sum += v
					cnt++
				}
			}
			benchSinkI64 = sum
			benchSinkU64 = cnt
		}
	})
	b.Run("BuildHashProbeTable", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			pk, pv, occ := BuildHashProbeTable(keysDim, valsDim)
			benchSinkI64 = pk[0] ^ pv[0]
			benchSinkU64 = occ[0]
		}
	})
}
