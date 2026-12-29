package exprjit

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"testing"
)

func packALPTestRows(vals []uint64, width uint) []byte {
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

func TestStarJoinALPVerifyAndEqual(t *testing.T) {
	// Verify all 4 probe/bloom slots for OpHashProbeSlotExists, OpHashProbeSlotI64, OpBloomProbe.
	for slot := range uint8(MaxProbeTables) {
		t.Run(fmt.Sprintf("SlotOps/s=%d", slot), func(t *testing.T) {
			p := Program{
				NumCols: 1,
				Nodes: []Node{
					ColRef(0),
					HashProbeSlotExists(slot, 0),
					BloomProbe(slot, 0),
					Binary(OpAnd, 1, 2),
					HashProbeSlotI64(slot, 0),
				},
				FilterNode: 3,
				ValueNode:  4,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			}
			vp, err := VerifyIR(&p)
			if err != nil {
				t.Fatalf("VerifyIR slot %d: %v", slot, err)
			}
			wantBit := uint8(1) << slot
			if vp.ProbeSlotMask != wantBit || vp.ProbeSlotValMask != wantBit || vp.BloomSlotMask != wantBit {
				t.Fatalf("slot %d masks mismatch: probe=%#x val=%#x bloom=%#x want=%#x",
					slot, vp.ProbeSlotMask, vp.ProbeSlotValMask, vp.BloomSlotMask, wantBit)
			}
			if !p.Equal(&vp.Program) {
				t.Fatal("Program.Equal returned false for verified clone")
			}
			// Mutate slot and confirm Equal detects it.
			pDiff := p.clone()
			pDiff.Nodes[1].Imm = int64((slot + 1) % MaxProbeTables)
			if p.Equal(&pDiff) {
				t.Fatal("Program.Equal failed to detect probe slot change")
			}
			pDiffBloom := p.clone()
			pDiffBloom.Nodes[2].Imm = int64((slot + 1) % MaxBlooms)
			if p.Equal(&pDiffBloom) {
				t.Fatal("Program.Equal failed to detect bloom slot change")
			}
			pDiffVal := p.clone()
			pDiffVal.Nodes[4].Imm = int64((slot + 1) % MaxProbeTables)
			if p.Equal(&pDiffVal) {
				t.Fatal("Program.Equal failed to detect probe payload slot change")
			}
		})
	}

	// Verify all valid widths for OpColRefALP.
	for _, w := range []uint64{2, 4, 8, 16, 32} {
		t.Run(fmt.Sprintf("ColRefALP/w=%d", w), func(t *testing.T) {
			p := Program{
				NumCols:    1,
				Nodes:      []Node{ColRefALP(0, w, -10)},
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumF64,
			}
			vp, err := VerifyIR(&p)
			if err != nil {
				t.Fatalf("VerifyIR ALP w=%d: %v", w, err)
			}
			if vp.ALPColMask != 1 || vp.CompressedColMask != 1 || vp.CompressedColWidth[0] != uint8(w) || !vp.UsesF64 {
				t.Fatalf("ALP metadata mismatch: alp=%#x comp=%#x width=%d usesF64=%v",
					vp.ALPColMask, vp.CompressedColMask, vp.CompressedColWidth[0], vp.UsesF64)
			}
			pDiff := p.clone()
			pDiff.Nodes[0].Imm = -11
			if p.Equal(&pDiff) {
				t.Fatal("Program.Equal failed to detect ALP base change")
			}
		})
	}

	// Verify SinkTopKI64.
	topKP := Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(0),
			ConstI64(0),
			Binary(OpGt, 0, 1),
			ColRef(1),
		},
		FilterNode: 2,
		ValueNode:  3,
		GroupCol:   -1,
		Sink:       SinkTopKI64,
	}
	vpTopK, err := VerifyIR(&topKP)
	if err != nil {
		t.Fatalf("VerifyIR SinkTopKI64: %v", err)
	}
	if !topKP.Equal(&vpTopK.Program) {
		t.Fatal("SinkTopKI64 Equal failed on clone")
	}
	topKDiff := topKP.clone()
	topKDiff.Sink = SinkSumI64
	if topKP.Equal(&topKDiff) {
		t.Fatal("Program.Equal failed to detect sink change")
	}
	if topKP.Equal(nil) || (*Program)(nil).Equal(&topKP) {
		t.Fatal("Program.Equal should return false when only one side is nil")
	}
	if !(*Program)(nil).Equal(nil) {
		t.Fatal("Program.Equal(nil, nil) should be true")
	}

	// CheckBounds fail-closed checks on EvalInput buffers.
	fullP := Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(0),
			HashProbeSlotExists(0, 0),
			HashProbeSlotI64(1, 0),
			BloomProbe(2, 0),
			ColRefALP(1, 8, 0),
			Binary(OpAnd, 1, 3),
		},
		FilterNode: 5,
		ValueNode:  2,
		GroupCol:   -1,
		Sink:       SinkTopKI64,
	}
	vpFull, err := VerifyIR(&fullP)
	if err != nil {
		t.Fatalf("VerifyIR fullP: %v", err)
	}
	makeValidIn := func() EvalInput {
		var in EvalInput
		in.RowCount = 4
		in.Cols[0] = make([]int64, 4)
		in.CompressedCols[1] = make([]byte, 4)
		in.ALPScale[1] = 0.01
		in.ProbeSlotKeys[0] = make([]int64, 4)
		in.ProbeSlotOccupied[0] = make([]uint64, 1)
		in.ProbeSlotKeys[1] = make([]int64, 4)
		in.ProbeSlotVals[1] = make([]int64, 4)
		in.ProbeSlotOccupied[1] = make([]uint64, 1)
		in.BloomBlocks[2] = make([]uint32, 16) // 2 blocks (pow2)
		in.BloomBlockMask[2] = 1
		in.TopK = 2
		in.OutTopKIdx = make([]int32, 2)
		in.OutTopKI64Score = make([]int64, 2)
		return in
	}
	goodIn := makeValidIn()
	if err := vpFull.CheckBounds(&goodIn); err != nil {
		t.Fatalf("CheckBounds goodIn: %v", err)
	}
	if err := fullP.CheckBounds(&goodIn); err != nil {
		t.Fatalf("Program.CheckBounds goodIn: %v", err)
	}

	badInCases := []struct {
		name   string
		mutate func(*EvalInput)
	}{
		{"probe_slot_non_pow2", func(in *EvalInput) { in.ProbeSlotKeys[0] = make([]int64, 3) }},
		{"probe_slot_short_occ", func(in *EvalInput) { in.ProbeSlotOccupied[0] = nil }},
		{"probe_slot_short_vals", func(in *EvalInput) { in.ProbeSlotVals[1] = make([]int64, 2) }},
		{"bloom_not_mult8", func(in *EvalInput) { in.BloomBlocks[2] = make([]uint32, 10) }},
		{"bloom_non_pow2_blocks", func(in *EvalInput) { in.BloomBlocks[2] = make([]uint32, 24) }},
		{"bloom_mask_oob", func(in *EvalInput) { in.BloomBlockMask[2] = 2 }},
		{"alp_short_exc_bitmap", func(in *EvalInput) { in.ALPExcBitmap[1] = make([]uint64, 1); in.ALPExcVals[1] = nil }},
		{"alp_short_exc_vals", func(in *EvalInput) { in.ALPExcBitmap[1] = make([]uint64, 1); in.ALPExcVals[1] = make([]float64, 2) }},
		{"topk_short_score", func(in *EvalInput) { in.OutTopKI64Score = make([]int64, 1) }},
		{"topk_short_idx", func(in *EvalInput) { in.OutTopKIdx = make([]int32, 1) }},
		{"topk_negative", func(in *EvalInput) { in.TopK = -1 }},
	}
	for _, tc := range badInCases {
		in := makeValidIn()
		tc.mutate(&in)
		if !errors.Is(vpFull.CheckBounds(&in), ErrBounds) {
			t.Fatalf("%s: VerifiedProgram.CheckBounds expected ErrBounds", tc.name)
		}
		if !errors.Is(fullP.CheckBounds(&in), ErrBounds) {
			t.Fatalf("%s: Program.CheckBounds expected ErrBounds", tc.name)
		}
	}
}

func TestStarJoinALPFailClosed(t *testing.T) {
	badCases := []struct {
		name string
		prog Program
	}{
		// Invalid probe slots (<0 or >=4).
		{"ProbeExists_slot_neg1", Program{NumCols: 1, Nodes: []Node{ColRef(0), {Op: OpHashProbeSlotExists, Imm: -1, A: 0, B: -1, C: -1}}, FilterNode: 1, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},
		{"ProbeExists_slot_4", Program{NumCols: 1, Nodes: []Node{ColRef(0), HashProbeSlotExists(4, 0)}, FilterNode: 1, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},
		{"ProbeI64_slot_neg1", Program{NumCols: 1, Nodes: []Node{ColRef(0), {Op: OpHashProbeSlotI64, Imm: -1, A: 0, B: -1, C: -1}}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkSumI64}},
		{"ProbeI64_slot_4", Program{NumCols: 1, Nodes: []Node{ColRef(0), HashProbeSlotI64(4, 0)}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkSumI64}},
		{"ProbeI64_slot_max", Program{NumCols: 1, Nodes: []Node{ColRef(0), {Op: OpHashProbeSlotI64, Imm: math.MaxInt64, A: 0, B: -1, C: -1}}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkSumI64}},
		{"Bloom_slot_neg1", Program{NumCols: 1, Nodes: []Node{ColRef(0), {Op: OpBloomProbe, Imm: -1, A: 0, B: -1, C: -1}}, FilterNode: 1, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},
		{"Bloom_slot_4", Program{NumCols: 1, Nodes: []Node{ColRef(0), BloomProbe(4, 0)}, FilterNode: 1, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},
		{"Bloom_slot_min", Program{NumCols: 1, Nodes: []Node{ColRef(0), {Op: OpBloomProbe, Imm: math.MinInt64, A: 0, B: -1, C: -1}}, FilterNode: 1, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},

		// Operand type errors.
		{"ProbeExists_f64_arg", Program{NumCols: 1, Nodes: []Node{F64ColRef(0), HashProbeSlotExists(0, 0)}, FilterNode: 1, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},
		{"ProbeI64_bool_arg", Program{NumCols: 1, Nodes: []Node{ColRef(0), ConstI64(1), Binary(OpEq, 0, 1), HashProbeSlotI64(0, 2)}, FilterNode: -1, ValueNode: 3, GroupCol: -1, Sink: SinkSumI64}},
		{"Bloom_f64_arg", Program{NumCols: 1, Nodes: []Node{F64ColRef(0), BloomProbe(0, 0)}, FilterNode: 1, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},

		// Invalid ALP widths and col index.
		{"ALP_width_0", Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 0, 0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},
		{"ALP_width_1", Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 1, 0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},
		{"ALP_width_3", Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 3, 0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},
		{"ALP_width_7", Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 7, 0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},
		{"ALP_width_12", Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 12, 0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},
		{"ALP_width_64", Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 64, 0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},
		{"ALP_col_oob", Program{NumCols: 1, Nodes: []Node{ColRefALP(1, 8, 0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},

		// Conflicting storage kinds.
		{"ALP_vs_ColRef", Program{NumCols: 1, Nodes: []Node{ColRef(0), ColRefALP(0, 8, 0)}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkSumF64}},
		{"ColRef_vs_ALP", Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 8, 0), ColRef(0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},
		{"ALP_vs_F64ColRef", Program{NumCols: 1, Nodes: []Node{F64ColRef(0), ColRefALP(0, 8, 0)}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkSumF64}},
		{"F64ColRef_vs_ALP", Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 8, 0), F64ColRef(0)}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkSumF64}},
		{"ALP_vs_FOR", Program{NumCols: 1, Nodes: []Node{ColRefFOR(0, 8, 0), ColRefALP(0, 8, 0)}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkSumF64}},
		{"FOR_vs_ALP", Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 8, 0), ColRefFOR(0, 8, 0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},
		{"ALP_vs_BitPacked", Program{NumCols: 1, Nodes: []Node{ColRefBitPacked(0, 8), ColRefALP(0, 8, 0)}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkSumF64}},
		{"ALP_vs_ZigZagW", Program{NumCols: 1, Nodes: []Node{ColRefZigZagW(0, 8), ColRefALP(0, 8, 0)}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkSumF64}},
		{"ALP_width_conflict", Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 8, 0), ColRefALP(0, 16, 0)}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkSumF64}},

		// SinkTopKI64 invalid roots.
		{"TopKI64_no_value", Program{NumCols: 1, Nodes: []Node{ColRef(0)}, FilterNode: -1, ValueNode: -1, GroupCol: -1, Sink: SinkTopKI64}},
		{"TopKI64_f64_value", Program{NumCols: 1, Nodes: []Node{F64ColRef(0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkTopKI64}},
		{"TopKI64_bool_value", Program{NumCols: 1, Nodes: []Node{ColRef(0), ConstI64(1), Binary(OpEq, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkTopKI64}},
		{"TopKI64_oob_value", Program{NumCols: 1, Nodes: []Node{ColRef(0)}, FilterNode: -1, ValueNode: 5, GroupCol: -1, Sink: SinkTopKI64}},
	}

	var nodes [MaxOps]Node
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := VerifyIR(&tc.prog); !errors.Is(err, ErrInvalidIR) {
				t.Fatalf("VerifyIR accepted invalid program: err=%v", err)
			}
			if _, err := EncodeIRFrame(nil, &tc.prog); !errors.Is(err, ErrInvalidIR) {
				t.Fatalf("EncodeIRFrame accepted invalid program: err=%v", err)
			}
		})
	}

	// Crafted valid-CRC EJI1 frames must fail closed on DecodeIRFrameAllInto.
	craftFrame := func(numCols int, sink SinkKind, filter, val, group int, body []byte) []byte {
		var f []byte
		f = append(f, 'E', 'J', 'I', '1', IRWireVersion, 0, byte(numCols), byte(sink), 0, byte(int8(filter)), byte(int8(val)), byte(int8(group)))
		f = binary.LittleEndian.AppendUint32(f, 0)
		f = binary.LittleEndian.AppendUint32(f, uint32(len(body)))
		f = append(f, body...)
		f = append(f, 0, 0, 0, 0)
		return f
	}
	// Count nodes in body by explicit parameter.
	forged := []struct {
		name      string
		nodeCount byte
		frame     []byte
	}{
		{
			name:      "wire_bloom_slot_4",
			nodeCount: 2,
			frame: craftFrame(1, SinkCount, 1, -1, -1, []byte{
				byte(OpColRef), 0,
				byte(OpBloomProbe), irPresA | irPresImm, 0, 8, // zigzag(4) = 8
			}),
		},
		{
			name:      "wire_probe_i64_slot_neg1",
			nodeCount: 2,
			frame: craftFrame(1, SinkSumI64, -1, 1, -1, []byte{
				byte(OpColRef), 0,
				byte(OpHashProbeSlotI64), irPresA | irPresImm, 0, 1, // zigzag(-1) = 1
			}),
		},
		{
			name:      "wire_alp_width_7",
			nodeCount: 1,
			frame: craftFrame(1, SinkSumF64, -1, 0, -1, []byte{
				byte(OpColRefALP), irPresMask, 7,
			}),
		},
		{
			name:      "wire_alp_col_conflict",
			nodeCount: 2,
			frame: craftFrame(1, SinkSumF64, -1, 1, -1, []byte{
				byte(OpColRef), 0,
				byte(OpColRefALP), irPresMask, 8,
			}),
		},
		{
			name:      "wire_topk_i64_missing_val",
			nodeCount: 1,
			frame: craftFrame(1, SinkTopKI64, -1, -1, -1, []byte{
				byte(OpColRef), 0,
			}),
		},
	}
	for _, tc := range forged {
		t.Run(tc.name, func(t *testing.T) {
			tc.frame[8] = tc.nodeCount
			signed := resignIRWire(tc.frame)
			if _, err := DecodeIRFrameAllInto(signed, nodes[:], nil); err == nil {
				t.Fatalf("DecodeIRFrameAllInto accepted forged frame %s", tc.name)
			}
		})
	}
}

func TestStarJoinALPWireRoundTripAndZeroAlloc(t *testing.T) {
	programs := []struct {
		name string
		prog Program
	}{
		{
			name: "starjoin_4bloom_4probe",
			prog: Program{
				NumCols: 4,
				Nodes: []Node{
					ColRef(0),
					ColRef(1),
					ColRef(2),
					ColRef(3),
					BloomProbe(0, 0),
					BloomProbe(1, 1),
					BloomProbe(2, 2),
					BloomProbe(3, 3),
					Binary(OpAnd, 4, 5),
					Binary(OpAnd, 6, 7),
					Binary(OpAnd, 8, 9),
					HashProbeSlotExists(0, 0),
					HashProbeSlotI64(1, 1),
					HashProbeSlotI64(2, 2),
					HashProbeSlotExists(3, 3),
					Binary(OpAnd, 10, 11),
					Binary(OpAnd, 15, 14),
					Binary(OpAdd, 12, 13),
				},
				FilterNode: 16,
				ValueNode:  17,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "alp_f64_negative_base",
			prog: Program{
				NumCols: 1,
				Nodes: []Node{
					ColRefALP(0, 16, -500),
					F64Const(0.0),
					Binary(OpF64Ge, 0, 1),
				},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumF64,
			},
		},
		{
			name: "topk_i64_with_probe_and_bloom",
			prog: Program{
				NumCols: 3,
				Nodes: []Node{
					ColRef(0),
					ColRef(1),
					ColRef(2),
					BloomProbe(0, 0),
					HashProbeSlotI64(1, 1),
					Unary(OpIsNotNull, 4),
					Binary(OpAnd, 3, 5),
					Binary(OpSub, 2, 4),
				},
				FilterNode: 6,
				ValueNode:  7,
				GroupCol:   -1,
				Sink:       SinkTopKI64,
			},
		},
	}

	buf := make([]byte, 0, 256)
	var nodes [MaxOps]Node
	for _, tc := range programs {
		t.Run(tc.name, func(t *testing.T) {
			wantVP, err := VerifyIR(&tc.prog)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			buf, err = EncodeIRFrame(buf[:0], &tc.prog)
			if err != nil {
				t.Fatalf("EncodeIRFrame: %v", err)
			}
			gotVP, err := DecodeIRFrameAllInto(buf, nodes[:], nil)
			if err != nil {
				t.Fatalf("DecodeIRFrameAllInto: %v", err)
			}
			if !wantVP.Program.Equal(&gotVP.Program) {
				t.Fatalf("Program mismatch after wire round-trip:\ngot =%+v\nwant=%+v", gotVP.Program, wantVP.Program)
			}
			if gotVP.FP != wantVP.FP ||
				gotVP.UsedCol != wantVP.UsedCol ||
				gotVP.F64ColMask != wantVP.F64ColMask ||
				gotVP.CompressedColMask != wantVP.CompressedColMask ||
				gotVP.CompressedColWidth != wantVP.CompressedColWidth ||
				gotVP.ALPColMask != wantVP.ALPColMask ||
				gotVP.UsesF64 != wantVP.UsesF64 ||
				gotVP.ProbeSlotMask != wantVP.ProbeSlotMask ||
				gotVP.ProbeSlotValMask != wantVP.ProbeSlotValMask ||
				gotVP.BloomSlotMask != wantVP.BloomSlotMask {
				t.Fatalf("metadata mismatch:\ngot =%+v\nwant=%+v", gotVP, wantVP)
			}

			// Warm 0 allocs/op proof for both Encode and Decode.
			if a := testing.AllocsPerRun(100, func() {
				var e error
				buf, e = EncodeIRFrame(buf[:0], &tc.prog)
				if e != nil {
					panic(e)
				}
			}); a != 0 {
				t.Fatalf("EncodeIRFrame warm allocs = %.2f, want 0", a)
			}
			if a := testing.AllocsPerRun(100, func() {
				if _, e := DecodeIRFrameAllInto(buf, nodes[:], nil); e != nil {
					panic(e)
				}
			}); a != 0 {
				t.Fatalf("DecodeIRFrameAllInto warm allocs = %.2f, want 0", a)
			}

			// Spot-check fail-closed on truncation and bit-flip.
			if _, err := DecodeIRFrameAllInto(buf[:len(buf)-1], nodes[:], nil); err == nil {
				t.Fatal("truncated frame accepted")
			}
			flipped := bytes.Clone(buf)
			flipped[irWireHeaderLen] ^= 0x04
			if _, err := DecodeIRFrameAllInto(flipped, nodes[:], nil); err == nil {
				t.Fatal("bit-flipped frame accepted")
			}
		})
	}
}

func TestStarJoinALPOptimizeAndPartialEvalSafety(t *testing.T) {
	// 1. OpHashProbeSlotI64 is never assumed non-NULL (even when key col has HasNulls: false).
	t.Run("HashProbeSlotI64_never_assumed_nonnull", func(t *testing.T) {
		dimKeys := []int64{10, 20, 30}
		dimVals := []int64{100, 200, 300}
		pk, pv, occ := BuildHashProbeTable(dimKeys, dimVals)
		var in EvalInput
		in.RowCount = 5
		in.Cols[0] = []int64{10, 99, 20, 77, 30}
		in.ProbeSlotKeys[0] = pk
		in.ProbeSlotVals[0] = pv
		in.ProbeSlotOccupied[0] = occ

		pIsNotNull := Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), HashProbeSlotI64(0, 0), Unary(OpIsNotNull, 1)},
			FilterNode: 2,
			ValueNode:  1,
			GroupCol:   -1,
			Sink:       SinkSumI64,
		}
		vp, err := VerifyIR(&pIsNotNull)
		if err != nil {
			t.Fatal(err)
		}
		nonNull := []ColRange{{Min: 10, Max: 99, HasNulls: false}}
		pe, st := vp.PartialEval(nonNull)
		if st != BlockPartial {
			t.Fatalf("HashProbeSlotI64 IsNotNull must stay BlockPartial, got %v", st)
		}
		var want, got EvalResult
		if err := EvalInterpreted(&pIsNotNull, &in, &want); err != nil {
			t.Fatal(err)
		}
		if err := EvalInterpreted(pe, &in, &got); err != nil {
			t.Fatal(err)
		}
		if want != got || want.Count != 3 || want.Sum != 600 {
			t.Fatalf("IsNotNull parity mismatch: got=%+v want=%+v (expect count=3, sum=600)", got, want)
		}

		// Coalesce must preserve fallback on missing key.
		pCoalesce := Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), HashProbeSlotI64(0, 0), ConstI64(-999), Binary(OpCoalesce, 1, 2)},
			FilterNode: -1,
			ValueNode:  3,
			GroupCol:   -1,
			Sink:       SinkSumI64,
		}
		optC, err := Optimize(&pCoalesce)
		if err != nil {
			t.Fatal(err)
		}
		var wantC, gotC EvalResult
		if err := EvalInterpreted(&pCoalesce, &in, &wantC); err != nil {
			t.Fatal(err)
		}
		if err := EvalInterpreted(optC, &in, &gotC); err != nil {
			t.Fatal(err)
		}
		if wantC != gotC || wantC.Sum != 600-1998 {
			t.Fatalf("Coalesce parity mismatch: got=%+v want=%+v", gotC, wantC)
		}
	})

	// 2. OpBloomProbe is never falsely dropped.
	t.Run("BloomProbe_never_dropped", func(t *testing.T) {
		dimKeys := []int64{10, 20, 30, 40}
		blocks, mask := BuildBlockedBloom(dimKeys)
		var in EvalInput
		in.RowCount = 6
		in.Cols[0] = []int64{10, 999, 20, 888, 30, 777}
		in.Cols[1] = []int64{1, 1, 1, 1, 1, 1}
		in.BloomBlocks[0] = blocks
		in.BloomBlockMask[0] = mask

		p := Program{
			NumCols: 2,
			Nodes: []Node{
				ColRef(0),
				BloomProbe(0, 0),
				ColRef(1),
				ConstI64(1),
				Binary(OpEq, 2, 3),
				Binary(OpAnd, 1, 4),
			},
			FilterNode: 5,
			ValueNode:  -1,
			GroupCol:   -1,
			Sink:       SinkCount,
		}
		vp, err := VerifyIR(&p)
		if err != nil {
			t.Fatal(err)
		}
		pe, st := vp.PartialEval([]ColRange{
			{Min: 10, Max: 999, HasNulls: false},
			{Min: 1, Max: 1, HasNulls: false},
		})
		if st != BlockPartial {
			t.Fatalf("OpBloomProbe AND true must stay BlockPartial, got %v", st)
		}
		hasBloom := false
		for _, n := range pe.Nodes {
			if n.Op == OpBloomProbe {
				hasBloom = true
				break
			}
		}
		if !hasBloom {
			t.Fatal("OpBloomProbe was falsely dropped by PartialEval")
		}
		var want, got EvalResult
		if err := EvalInterpreted(&p, &in, &want); err != nil {
			t.Fatal(err)
		}
		if err := EvalInterpreted(pe, &in, &got); err != nil {
			t.Fatal(err)
		}
		if want != got || want.Count < 3 || want.Count >= 6 {
			t.Fatalf("BloomProbe parity/filter mismatch: got=%+v want=%+v", got, want)
		}
	})

	// 3. OpColRefALP preserves NaN and exception safety even under tight ColRange.
	t.Run("ColRefALP_preserves_NaN_and_exceptions", func(t *testing.T) {
		raw := []uint64{10, 20, 30, 40, 50, 60}
		packed := packALPTestRows(raw, 8)
		excVals := []float64{0, math.NaN(), math.Inf(1), math.Copysign(0, -1), 9999.5, math.Inf(-1)}
		excMask := uint64((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5))

		var in EvalInput
		in.RowCount = len(raw)
		in.CompressedCols[0] = packed
		in.ALPScale[0] = 0.1
		in.ALPExcBitmap[0] = []uint64{excMask}
		in.ALPExcVals[0] = excVals
		in.OutF64 = make([]float64, len(raw))
		in.OutNulls = make([]uint64, 1)

		tightRange := []ColRange{{HasF64: true, MinF64: 1.0, MaxF64: 6.0, HasNaN: false, HasNulls: false}}

		checks := []struct {
			name string
			prog Program
			want uint64
		}{
			{
				name: "gt_100_catches_exceptions",
				prog: Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 8, 0), F64Const(100.0), Binary(OpF64Gt, 0, 1)}, FilterNode: 2, ValueNode: -1, GroupCol: -1, Sink: SinkCount},
				want: 2, // +Inf and 9999.5
			},
			{
				name: "lt_100_excludes_NaN_and_high_exc",
				prog: Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 8, 0), F64Const(100.0), Binary(OpF64Lt, 0, 1)}, FilterNode: 2, ValueNode: -1, GroupCol: -1, Sink: SinkCount},
				want: 3, // 1.0, -0.0, -Inf (NaN, +Inf, 9999.5 excluded)
			},
			{
				name: "self_eq_excludes_NaN",
				prog: Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 8, 0), Binary(OpF64Eq, 0, 0)}, FilterNode: 1, ValueNode: -1, GroupCol: -1, Sink: SinkCount},
				want: 5, // NaN != NaN
			},
		}
		for _, tc := range checks {
			vp, err := VerifyIR(&tc.prog)
			if err != nil {
				t.Fatalf("%s VerifyIR: %v", tc.name, err)
			}
			pe, st := vp.PartialEval(tightRange)
			if st != BlockPartial {
				t.Fatalf("%s PartialEval must stay BlockPartial (ALP exceptions/NaN), got %v", tc.name, st)
			}
			var want, got EvalResult
			if err := EvalInterpreted(&tc.prog, &in, &want); err != nil {
				t.Fatalf("%s orig: %v", tc.name, err)
			}
			if err := EvalInterpreted(pe, &in, &got); err != nil {
				t.Fatalf("%s opt: %v", tc.name, err)
			}
			if want != got || want.Count != tc.want {
				t.Fatalf("%s mismatch: got=%+v want=%+v (expect count=%d)", tc.name, got, want, tc.want)
			}
		}

		// Bit-exact projection parity including NaN and -0.0.
		projP := Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 8, 0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkProjectF64}
		optProj, err := Optimize(&projP)
		if err != nil {
			t.Fatal(err)
		}
		outA, outB := make([]float64, len(raw)), make([]float64, len(raw))
		in.OutF64 = outA
		var rA, rB EvalResult
		if err := EvalInterpreted(&projP, &in, &rA); err != nil {
			t.Fatal(err)
		}
		in.OutF64 = outB
		if err := EvalInterpreted(optProj, &in, &rB); err != nil {
			t.Fatal(err)
		}
		for i := range len(raw) {
			if math.IsNaN(outA[i]) != math.IsNaN(outB[i]) {
				t.Fatalf("row %d NaN mismatch: got=%v want=%v", i, outB[i], outA[i])
			}
			if !math.IsNaN(outA[i]) && math.Float64bits(outA[i]) != math.Float64bits(outB[i]) {
				t.Fatalf("row %d bit mismatch: got=%#x want=%#x", i, math.Float64bits(outB[i]), math.Float64bits(outA[i]))
			}
		}
		if math.Float64bits(outB[3]) != math.Float64bits(math.Copysign(0, -1)) {
			t.Fatalf("row 3 lost -0.0 sign bit: got=%#x", math.Float64bits(outB[3]))
		}
	})

	// 4. Pure-node CSE sanity: existing pure ops deduplicate cleanly; new ops safely bail out (note logged).
	t.Run("PureNode_CSE", func(t *testing.T) {
		// Existing pure probe/compressed opcodes DO CSE cleanly.
		existingDup := Program{
			NumCols: 1,
			Nodes: []Node{
				ColRef(0),
				HashProbeI64(0),
				HashProbeI64(0),
				Binary(OpAdd, 1, 2),
			},
			FilterNode: -1,
			ValueNode:  3,
			GroupCol:   -1,
			Sink:       SinkSumI64,
		}
		optExisting, err := Optimize(&existingDup)
		if err != nil {
			t.Fatal(err)
		}
		if len(optExisting.Nodes) >= len(existingDup.Nodes) {
			t.Fatalf("expected CSE on duplicate OpHashProbeI64: got %d nodes, orig %d", len(optExisting.Nodes), len(existingDup.Nodes))
		}

		// New opcodes currently hit conservative bail-out in opt_fold.go (no unsound rewrite).
		newDupCases := []struct {
			name string
			prog Program
		}{
			{"HashProbeSlotExists", Program{NumCols: 1, Nodes: []Node{ColRef(0), HashProbeSlotExists(0, 0), HashProbeSlotExists(0, 0), Binary(OpAnd, 1, 2)}, FilterNode: 3, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},
			{"HashProbeSlotI64", Program{NumCols: 1, Nodes: []Node{ColRef(0), HashProbeSlotI64(0, 0), HashProbeSlotI64(0, 0), Binary(OpAdd, 1, 2)}, FilterNode: -1, ValueNode: 3, GroupCol: -1, Sink: SinkSumI64}},
			{"BloomProbe", Program{NumCols: 1, Nodes: []Node{ColRef(0), BloomProbe(0, 0), BloomProbe(0, 0), Binary(OpAnd, 1, 2)}, FilterNode: 3, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},
			{"ColRefALP", Program{NumCols: 1, Nodes: []Node{ColRefALP(0, 8, 0), ColRefALP(0, 8, 0), Binary(OpF64Add, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkSumF64}},
		}
		for _, tc := range newDupCases {
			opt, err := Optimize(&tc.prog)
			if err != nil {
				t.Fatalf("%s Optimize: %v", tc.name, err)
			}
			if _, err := VerifyIR(opt); err != nil {
				t.Fatalf("%s VerifyIR(opt): %v", tc.name, err)
			}
			if len(opt.Nodes) > len(tc.prog.Nodes) {
				t.Fatalf("%s Optimize expanded node count: got %d orig %d", tc.name, len(opt.Nodes), len(tc.prog.Nodes))
			}
			if len(opt.Nodes) == len(tc.prog.Nodes) {
				t.Logf("%s: Optimize conservatively preserved %d nodes (opt_fold.go bail-out; CSE not yet wired for this opcode)", tc.name, len(opt.Nodes))
			}
		}
	})

	// 5. SinkTopKI64 round-trips cleanly through Optimize, PartialEval, wire, and EvalInterpreted (DESC & ASC).
	t.Run("SinkTopKI64_roundtrip", func(t *testing.T) {
		p := Program{
			NumCols: 2,
			Nodes: []Node{
				ColRef(0),
				ConstI64(0),
				Binary(OpGe, 0, 1),
				ColRef(1),
				ConstI64(1),
				Binary(OpMul, 3, 4), // simplifies to ColRef(1)
			},
			FilterNode: 2,
			ValueNode:  5,
			GroupCol:   -1,
			Sink:       SinkTopKI64,
		}
		vp, err := VerifyIR(&p)
		if err != nil {
			t.Fatal(err)
		}
		optP, err := Optimize(&p)
		if err != nil {
			t.Fatal(err)
		}
		peAll, stAll := vp.PartialEval([]ColRange{{Min: 0, Max: 100, HasNulls: false}, {Min: -50, Max: 50, HasNulls: false}})
		if stAll != BlockAllMatch || peAll.Sink != SinkTopKI64 {
			t.Fatalf("expected BlockAllMatch with SinkTopKI64, got status=%v sink=%v", stAll, peAll.Sink)
		}
		_, stSkip := vp.PartialEval([]ColRange{{Min: -10, Max: -1, HasNulls: false}, {Min: 0, Max: 10, HasNulls: false}})
		if stSkip != BlockSkip {
			t.Fatalf("expected BlockSkip, got %v", stSkip)
		}

		var nodes [MaxOps]Node
		raw, err := EncodeIRFrame(nil, optP)
		if err != nil {
			t.Fatal(err)
		}
		decVP, err := DecodeIRFrameAllInto(raw, nodes[:], nil)
		if err != nil {
			t.Fatal(err)
		}
		if !optP.Equal(&decVP.Program) {
			t.Fatal("SinkTopKI64 wire round-trip mismatch")
		}

		col0 := []int64{1, -1, 2, 3, 4, 5, 6}
		col1 := []int64{50, 999, 10, 50, -5, 100, 100} // ties on 50 (rows 0,3) and 100 (rows 5,6)
		for _, asc := range []bool{false, true} {
			makeIn := func() EvalInput {
				var in EvalInput
				in.RowCount = len(col0)
				in.Cols[0] = col0
				in.Cols[1] = col1
				in.TopK = 3
				in.TopKMinMode = asc
				in.OutTopKIdx = make([]int32, 3)
				in.OutTopKI64Score = make([]int64, 3)
				return in
			}
			inA, inB := makeIn(), makeIn()
			var rA, rB EvalResult
			if err := EvalInterpreted(&p, &inA, &rA); err != nil {
				t.Fatal(err)
			}
			if err := EvalInterpreted(&decVP.Program, &inB, &rB); err != nil {
				t.Fatal(err)
			}
			if rA != rB || rA.Count != 3 || !rA.HasTopKCutoff {
				t.Fatalf("asc=%v TopK result mismatch: got=%+v want=%+v", asc, rB, rA)
			}
			// Root must equal cutoff.
			if inB.OutTopKI64Score[0] != rB.TopKCutoffI64 {
				t.Fatalf("asc=%v cutoff mismatch: root=%d cutoff=%d", asc, inB.OutTopKI64Score[0], rB.TopKCutoffI64)
			}
		}
	})
}

func TestBlockedBloomZeroFNAndFPR(t *testing.T) {
	const (
		nInsert = 10_000
		nProbe  = 100_000
	)
	keys := make([]int64, nInsert)
	member := make(map[int64]struct{}, nInsert)
	for i := range nInsert {
		k := int64(HashMix64(uint64(i + 1)))
		keys[i] = k
		member[k] = struct{}{}
	}
	blocks, mask := BuildBlockedBloom(keys)
	if len(blocks) == 0 || len(blocks)%8 != 0 {
		t.Fatalf("invalid bloom block slice length %d", len(blocks))
	}

	// Verify 0 false negatives via both direct helper and EvalInterpreted(OpBloomProbe).
	var in EvalInput
	in.RowCount = nInsert
	in.Cols[0] = keys
	in.BloomBlocks[0] = blocks
	in.BloomBlockMask[0] = mask
	p := Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0), BloomProbe(0, 0)},
		FilterNode: 1,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkCount,
	}
	var res EvalResult
	if err := EvalInterpreted(&p, &in, &res); err != nil {
		t.Fatalf("EvalInterpreted: %v", err)
	}
	if res.Count != nInsert {
		t.Fatalf("false negatives detected via OpBloomProbe: got %d/%d", res.Count, nInsert)
	}
	for i, k := range keys {
		if !evalBloomProbe(blocks, mask, k) {
			t.Fatalf("false negative at index %d key %d", i, k)
		}
	}

	// Measure false-positive rate on 100,000 non-member keys.
	fp := 0
	tested := 0
	for i := range nProbe {
		k := int64(HashMix64(uint64(i + 10_000_000)))
		if _, exists := member[k]; exists {
			continue
		}
		tested++
		if evalBloomProbe(blocks, mask, k) {
			fp++
		}
	}
	fpr := float64(fp) / float64(tested)
	t.Logf("BlockedBloom: keys=%d blocks=%d (%.1f bits/key) non-members=%d fp=%d FPR=%.4f%%",
		nInsert, len(blocks)>>3, float64(len(blocks)*32)/float64(nInsert), tested, fp, fpr*100)
	if fpr > 0.025 {
		t.Fatalf("false-positive rate too high: %.4f%% (want <= 2.5%%)", fpr*100)
	}

	// Empty filter must never return false negatives.
	eb, em := BuildBlockedBloom(nil)
	if eb != nil || em != 0 || !evalBloomProbe(eb, em, 42) {
		t.Fatal("empty blocked Bloom contract violated")
	}

	// NULL key must evaluate to NULL (excluded by filter).
	inNull := EvalInput{RowCount: 2}
	inNull.Cols[0] = []int64{keys[0], keys[1]}
	inNull.ColNulls[0] = []uint64{1 << 1} // row 1 is NULL
	inNull.BloomBlocks[0] = blocks
	inNull.BloomBlockMask[0] = mask
	var resNull EvalResult
	if err := EvalInterpreted(&p, &inNull, &resNull); err != nil {
		t.Fatal(err)
	}
	if resNull.Count != 1 {
		t.Fatalf("expected NULL key excluded from BloomProbe filter, got count=%d", resNull.Count)
	}
}
