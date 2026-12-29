package exprjit

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"strconv"
	"testing"

	"github.com/thesyncim/vibekit/crc32c"
)

func buildIRWireFrameForTest(t *testing.T, p *Program) []byte {
	t.Helper()
	raw, err := EncodeIRFrame(nil, p)
	if err != nil {
		t.Fatalf("EncodeIRFrame: %v", err)
	}
	return raw
}

func resignIRWire(frame []byte) []byte {
	out := bytes.Clone(frame)
	crcOff := len(out) - irWireCRCLen
	binary.LittleEndian.PutUint32(out[crcOff:], crc32c.Checksum(out[:crcOff]))
	return out
}

func TestIRWireRoundTripAndParity(t *testing.T) {
	programs := []struct {
		name string
		prog Program
	}{
		{
			name: "between_minmaxsumcount",
			prog: Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(0),
					ConstI64(100),
					ConstI64(5000),
					Ternary(OpBetween, 0, 1, 2),
					ColRef(1),
				},
				FilterNode: 3,
				ValueNode:  4,
				GroupCol:   -1,
				Sink:       SinkMinMaxSumCount,
			},
		},
		{
			name: "hash_group_sum_bitset",
			prog: Program{
				NumCols: 3,
				Nodes: []Node{
					ColRef(1),
					InBitset64(0, 10, 0xA55A),
					ColRef(2),
				},
				FilterNode: 1,
				ValueNode:  2,
				GroupCol:   0,
				Sink:       SinkHashGroupSum,
			},
		},
		{
			name: "f64_expr_negative_const",
			prog: Program{
				NumCols: 2,
				Nodes: []Node{
					F64ColRef(0),
					F64Const(-3.25),
					Binary(OpF64Mul, 0, 1),
					F64Const(100.0),
					Binary(OpF64Gt, 2, 3),
				},
				FilterNode: 4,
				ValueNode:  2,
				GroupCol:   -1,
				Sink:       SinkSumF64,
			},
		},
		{
			name: "filter_bitmask",
			prog: Program{
				NumCols: 1,
				Nodes: []Node{
					ColRef(0),
					ConstI64(-42),
					Binary(OpGe, 0, 1),
				},
				FilterNode: 2,
				ValueNode:  -1,
				GroupCol:   -1,
				Sink:       SinkFilterBitmask,
			},
		},
	}

	var nodes [MaxOps]Node
	for _, tc := range programs {
		t.Run(tc.name, func(t *testing.T) {
			wantVP, err := VerifyIR(&tc.prog)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			frame := buildIRWireFrameForTest(t, &tc.prog)
			t.Logf("%s: %d bytes", tc.name, len(frame))
			if len(frame) > 128 {
				t.Fatalf("expected compact frame <= 128B, got %dB", len(frame))
			}

			gotVP, err := DecodeIRFrameInto(frame, nodes[:])
			if err != nil {
				t.Fatalf("DecodeIRFrameInto: %v", err)
			}
			if len(wantVP.Types) != len(tc.prog.Nodes) || &wantVP.Program.Nodes[0] == &tc.prog.Nodes[0] {
				t.Fatal("VerifyIR must retain types and own a copy of the nodes")
			}
			if gotVP.Types != nil || &gotVP.Program.Nodes[0] != &nodes[0] {
				t.Fatal("wire verification must borrow the supplied nodes and discard temporary types")
			}
			if gotVP.FP != wantVP.FP ||
				gotVP.UsedCol != wantVP.UsedCol ||
				gotVP.F64ColMask != wantVP.F64ColMask ||
				gotVP.UsesF64 != wantVP.UsesF64 ||
				gotVP.UsesBitset != wantVP.UsesBitset ||
				gotVP.BitsetSlotMask != wantVP.BitsetSlotMask {
				t.Fatalf("metadata mismatch: got %+v want %+v", gotVP, wantVP)
			}
		})
	}
}

func TestIRWireFailClosedRejection(t *testing.T) {
	prog := Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(0),
			ConstI64(10),
			Binary(OpGt, 0, 1),
			ColRef(1),
		},
		FilterNode: 2,
		ValueNode:  3,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	good := buildIRWireFrameForTest(t, &prog)
	var nodes [MaxOps]Node

	// Truncation at every prefix length.
	for cut := range len(good) {
		if _, err := DecodeIRFrameInto(good[:cut], nodes[:]); err == nil {
			t.Fatalf("truncation at %d/%d accepted", cut, len(good))
		}
	}
	// Trailing byte appended.
	if _, err := DecodeIRFrameInto(append(bytes.Clone(good), 0), nodes[:]); err == nil {
		t.Fatal("trailing junk accepted")
	}
	// Single-bit flip at every byte offset.
	for pos := range len(good) {
		bad := bytes.Clone(good)
		bad[pos] ^= 0x01
		if _, err := DecodeIRFrameInto(bad, nodes[:]); err == nil {
			t.Fatalf("bit flip at byte %d/%d accepted", pos, len(good))
		}
	}
	// Crafted forged opcode with valid CRC32C must fail closed.
	forgedOp := bytes.Clone(good)
	forgedOp[irWireHeaderLen] = 0xFE
	if _, err := DecodeIRFrameInto(resignIRWire(forgedOp), nodes[:]); err == nil {
		t.Fatal("forged opcode accepted")
	}
	// Crafted reserved header flag with valid CRC32C.
	badFlag := bytes.Clone(good)
	badFlag[5] = 0x01
	if _, err := DecodeIRFrameInto(resignIRWire(badFlag), nodes[:]); err == nil {
		t.Fatal("reserved flag accepted")
	}
	// Crafted bad sink with valid CRC32C.
	badSink := bytes.Clone(good)
	badSink[7] = byte(sinkMax)
	if _, err := DecodeIRFrameInto(resignIRWire(badSink), nodes[:]); err == nil {
		t.Fatal("invalid sink accepted")
	}
	// Crafted forward DAG edge (node 0 referencing node 1) with valid CRC32C.
	var badDAG []byte
	badDAG = append(badDAG, good[:irWireHeaderLen]...)
	badDAG = append(badDAG, byte(OpNeg), irPresA, 1) // node 0 refs node 1 (cycle/forward!)
	badDAG = append(badDAG, byte(OpConstI64), 0)
	badDAG = append(badDAG, byte(OpGt), irPresA|irPresB, 0, 1)
	badDAG = append(badDAG, byte(OpColRef), irPresCol, 1)
	binary.LittleEndian.PutUint32(badDAG[16:20], uint32(len(badDAG)-irWireHeaderLen))
	badDAG = append(badDAG, 0, 0, 0, 0)
	if _, err := DecodeIRFrameInto(resignIRWire(badDAG), nodes[:]); err == nil {
		t.Fatal("DAG cycle/forward edge accepted")
	}
	// Crafted division-by-zero OpDivConst with valid CRC32C.
	divZero := []byte{
		'E', 'J', 'I', '1', 1, 0, 1, byte(SinkSumI64), 2, 0xFF, 1, 0xFF,
		0, 0, 0, 0, 5, 0, 0, 0,
		byte(OpColRef), 0,
		byte(OpDivConst), irPresA, 0, // Imm omitted => 0!
		0, 0, 0, 0,
	}
	if _, err := DecodeIRFrameInto(resignIRWire(divZero), nodes[:]); err == nil {
		t.Fatal("OpDivConst by zero accepted")
	}
	// Caller buffer too small fails closed.
	var tiny [2]Node
	if _, err := DecodeIRFrameInto(good, tiny[:]); err == nil {
		t.Fatal("undersized node buffer accepted")
	}
}

func TestIRRootBoundsZeroAlloc(t *testing.T) {
	if strconv.IntSize < 64 {
		t.Skip("roots fit in int32")
	}
	// The low 32 bits refer to valid nodes. Check the full index before
	// narrowing to the wire representation or indexing during optimization.
	shift := int64(1) << 32
	for _, roots := range [][2]int{{int(shift) + 2, 0}, {2, int(shift)}} {
		p := Program{
			Nodes:   []Node{ColRef(0), ConstI64(0), Binary(OpGt, 0, 1)},
			NumCols: 1, GroupCol: -1, Sink: SinkSumI64,
			FilterNode: roots[0], ValueNode: roots[1],
		}
		if _, err := VerifyIR(&p); !errors.Is(err, ErrInvalidIR) {
			t.Fatalf("VerifyIR accepted roots %v with error %v", roots, err)
		}
		if _, err := Optimize(&p); !errors.Is(err, ErrInvalidIR) {
			t.Fatalf("Optimize accepted roots %v with error %v", roots, err)
		}
		if a := testing.AllocsPerRun(100, func() {
			if _, err := EncodeIRFrame(nil, &p); err != ErrInvalidIR {
				t.Fatalf("EncodeIRFrame returned %v for roots %v", err, roots)
			}
		}); a != 0 {
			t.Fatalf("invalid root allocated %.2f times", a)
		}
	}
}

func TestIRWireZeroAllocsWarm(t *testing.T) {
	prog := Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(0),
			ConstI64(100),
			ConstI64(5000),
			Ternary(OpBetween, 0, 1, 2),
			ColRef(1),
		},
		FilterNode: 3,
		ValueNode:  4,
		GroupCol:   -1,
		Sink:       SinkMinMaxSumCount,
	}
	buf := make([]byte, 0, 128)
	var nodes [MaxOps]Node
	var err error
	buf, err = EncodeIRFrame(buf[:0], &prog)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := DecodeIRFrameInto(buf, nodes[:]); err != nil {
		t.Fatal(err)
	}

	if a := testing.AllocsPerRun(100, func() {
		buf, err = EncodeIRFrame(buf[:0], &prog)
		if err != nil {
			panic(err)
		}
	}); a != 0 {
		t.Fatalf("EncodeIRFrame warm allocs: got %.2f, want 0", a)
	}
	if a := testing.AllocsPerRun(100, func() {
		if _, e := DecodeIRFrameInto(buf, nodes[:]); e != nil {
			panic(e)
		}
	}); a != 0 {
		t.Fatalf("DecodeIRFrameInto warm allocs: got %.2f, want 0", a)
	}
}

func BenchmarkIRWireEncodeDecode(b *testing.B) {
	prog := Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(0),
			ConstI64(100),
			ConstI64(5000),
			Ternary(OpBetween, 0, 1, 2),
			ColRef(1),
		},
		FilterNode: 3,
		ValueNode:  4,
		GroupCol:   -1,
		Sink:       SinkMinMaxSumCount,
	}
	buf := make([]byte, 0, 128)
	var nodes [MaxOps]Node
	buf, _ = EncodeIRFrame(buf[:0], &prog)

	b.Run("Encode", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(buf)))
		for range b.N {
			buf, _ = EncodeIRFrame(buf[:0], &prog)
		}
	})
	b.Run("DecodeVerify", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(buf)))
		for range b.N {
			_, _ = DecodeIRFrameInto(buf, nodes[:])
		}
	})
}

func TestIRWireFloatModeAndZeroAllocMultiAgg(t *testing.T) {
	var nodes [MaxOps]Node
	var aggs [MaxAggs]AggSpec

	base := Program{
		NumCols:    2,
		Nodes:      []Node{F64ColRef(0), F64ColRef(1), Binary(OpF64Add, 0, 1)},
		FilterNode: -1,
		ValueNode:  2,
		GroupCol:   -1,
		Sink:       SinkSumF64,
	}
	var strictFrame []byte
	for _, fm := range []FloatMode{FloatStrict, FloatFast, FloatReproducible} {
		p := base
		p.FloatMode = fm
		frame, err := EncodeIRFrame(nil, &p)
		if err != nil {
			t.Fatalf("EncodeIRFrame(%s): %v", fm, err)
		}
		if fm == FloatStrict {
			strictFrame = frame
			if frame[5]&(irFlagFloatFast|irFlagFloatReproducible) != 0 {
				t.Fatalf("FloatStrict must keep float mode flag bits zero, got flags=%#x", frame[5])
			}
		}
		vp, err := DecodeIRFrameAllInto(frame, nodes[:], aggs[:])
		if err != nil {
			t.Fatalf("DecodeIRFrameAllInto(%s): %v", fm, err)
		}
		if vp.Program.FloatMode != fm {
			t.Fatalf("FloatMode mismatch: got=%v want=%v", vp.Program.FloatMode, fm)
		}
		if !vp.Program.Equal(&p) {
			t.Fatalf("Program.Equal returned false for round-tripped %s program", fm)
		}
	}
	// Reject invalid both-bits FloatMode combination even with valid CRC32C.
	badFM := bytes.Clone(strictFrame)
	badFM[5] |= irFlagFloatFast | irFlagFloatReproducible
	if _, err := DecodeIRFrameAllInto(resignIRWire(badFM), nodes[:], aggs[:]); !errors.Is(err, ErrIRWireCorrupt) {
		t.Fatalf("expected ErrIRWireCorrupt for both float mode flags set, got %v", err)
	}
	// Program.Fingerprint and Program.Equal distinguish FloatMode.
	pFast := base
	pFast.FloatMode = FloatFast
	if base.Equal(&pFast) {
		t.Fatal("Program.Equal ignored FloatMode")
	}
	if base.Fingerprint() == pFast.Fingerprint() {
		t.Fatal("Program.Fingerprint ignored FloatMode")
	}

	// Multi-aggregate zero-alloc wire decode using caller-owned agg buffer.
	maProg := Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(0), ColRef(1), ConstI64(0), Binary(OpGt, 0, 2)},
		FilterNode: 3,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkMultiAgg,
		FloatMode:  FloatReproducible,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumI64, ValueNode: 1},
			{Op: AggMinI64, ValueNode: 1},
			{Op: AggMaxI64, ValueNode: 1},
		},
	}
	maFrame, err := EncodeIRFrame(nil, &maProg)
	if err != nil {
		t.Fatalf("EncodeIRFrame(MultiAgg): %v", err)
	}
	vp, err := DecodeIRFrameAllInto(maFrame, nodes[:], aggs[:])
	if err != nil {
		t.Fatalf("DecodeIRFrameAllInto(MultiAgg): %v", err)
	}
	if !vp.Program.Equal(&maProg) {
		t.Fatalf("MultiAgg round-trip Program.Equal failed")
	}
	var tinyAggs [2]AggSpec
	if _, err := DecodeIRFrameAllInto(maFrame, nodes[:], tinyAggs[:]); !errors.Is(err, ErrIRWireAggBufferTooSmall) {
		t.Fatalf("expected ErrIRWireAggBufferTooSmall, got %v", err)
	}
	if a := testing.AllocsPerRun(100, func() {
		if _, e := DecodeIRFrameAllInto(maFrame, nodes[:], aggs[:]); e != nil {
			panic(e)
		}
	}); a != 0 {
		t.Fatalf("DecodeIRFrameAllInto(MultiAgg) warm allocs: got %.2f, want 0", a)
	}
}

func TestIRWireNovelOpcodesRoundTrip(t *testing.T) {
	programs := []struct {
		name string
		prog Program
	}{
		{
			name: "bitpacked_w2",
			prog: Program{
				NumCols:    1,
				Nodes:      []Node{ColRefBitPacked(0, 2), ConstI64(2), Binary(OpGe, 0, 1)},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "bitpacked_w32",
			prog: Program{
				NumCols:    1,
				Nodes:      []Node{ColRefBitPacked(0, 32), ConstI64(1000), Binary(OpLt, 0, 1)},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "zigzag_w4",
			prog: Program{
				NumCols:    1,
				Nodes:      []Node{ColRefZigZagW(0, 4), ConstI64(-3), Binary(OpGt, 0, 1)},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkMinMaxSumCount,
			},
		},
		{
			name: "zigzag_w16",
			prog: Program{
				NumCols:    1,
				Nodes:      []Node{ColRefZigZagW(0, 16), ConstI64(0), Binary(OpGe, 0, 1)},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "for_w8_pos_base",
			prog: Program{
				NumCols:    1,
				Nodes:      []Node{ColRefFOR(0, 8, 1_000_000), ConstI64(1_000_050), Binary(OpLe, 0, 1)},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "for_w32_neg_base",
			prog: Program{
				NumCols:    1,
				Nodes:      []Node{ColRefFOR(0, 32, math.MinInt64), ConstI64(math.MinInt64 + 100), Binary(OpGt, 0, 1)},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "for_w8_overflow_base",
			prog: Program{
				NumCols:    1,
				Nodes:      []Node{ColRefFOR(0, 8, math.MaxInt64-10)},
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "hash_probe_exists",
			prog: Program{
				NumCols:    2,
				Nodes:      []Node{ColRef(0), HashProbeExists(0), ColRef(1)},
				FilterNode: 1,
				ValueNode:  2,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "hash_probe_i64",
			prog: Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), HashProbeI64(0), Unary(OpIsNotNull, 1)},
				FilterNode: 2,
				ValueNode:  1,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "combined_compressed_probe_multiagg",
			prog: Program{
				NumCols: 3,
				Nodes: []Node{
					ColRefBitPacked(0, 4),
					ColRefZigZagW(1, 8),
					ColRefFOR(2, 16, -500),
					HashProbeExists(0),
					HashProbeI64(2),
					Binary(OpAdd, 1, 4),
				},
				FilterNode: 3,
				ValueNode:  -1,
				GroupCol:   -1,
				Sink:       SinkMultiAgg,
				Aggs: []AggSpec{
					{Op: AggCount, ValueNode: -1},
					{Op: AggSumI64, ValueNode: 5},
					{Op: AggMinI64, ValueNode: 4},
					{Op: AggMaxI64, ValueNode: 2},
				},
			},
		},
	}

	var nodes [MaxOps]Node
	var aggs [MaxAggs]AggSpec
	encBuf := make([]byte, 0, 256)

	for _, tc := range programs {
		t.Run(tc.name, func(t *testing.T) {
			wantVP, err := VerifyIR(&tc.prog)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			encBuf, err = EncodeIRFrame(encBuf[:0], &tc.prog)
			if err != nil {
				t.Fatalf("EncodeIRFrame: %v", err)
			}
			gotVP, err := DecodeIRFrameAllInto(encBuf, nodes[:], aggs[:])
			if err != nil {
				t.Fatalf("DecodeIRFrameAllInto: %v", err)
			}
			if !gotVP.Program.Equal(&tc.prog) {
				t.Fatalf("Program.Equal mismatch:\n got: %+v\nwant: %+v", gotVP.Program, tc.prog)
			}
			if gotVP.FP != wantVP.FP ||
				gotVP.UsedCol != wantVP.UsedCol ||
				gotVP.CompressedColMask != wantVP.CompressedColMask ||
				gotVP.CompressedColWidth != wantVP.CompressedColWidth ||
				gotVP.UsesProbe != wantVP.UsesProbe ||
				gotVP.UsesProbeVals != wantVP.UsesProbeVals {
				t.Fatalf("metadata mismatch: got %+v want %+v", gotVP, wantVP)
			}
			if a := testing.AllocsPerRun(100, func() {
				var e error
				encBuf, e = EncodeIRFrame(encBuf[:0], &tc.prog)
				if e != nil {
					panic(e)
				}
			}); a != 0 {
				t.Fatalf("EncodeIRFrame warm allocs: got %.2f, want 0", a)
			}
			if a := testing.AllocsPerRun(100, func() {
				if _, e := DecodeIRFrameAllInto(encBuf, nodes[:], aggs[:]); e != nil {
					panic(e)
				}
			}); a != 0 {
				t.Fatalf("DecodeIRFrameAllInto warm allocs: got %.2f, want 0", a)
			}
		})
	}

	// Reject invalid widths and columns fail-closed (both EncodeIRFrame and crafted wire frames).
	for _, op := range []Op{OpColRefBitPacked, OpColRefZigZagW, OpColRefFOR} {
		for _, badW := range []uint64{0, 1, 3, 5, 6, 7, 12, 64} {
			p := Program{
				NumCols:    1,
				Nodes:      []Node{{Op: op, Col: 0, Mask: badW, A: -1, B: -1, C: -1}},
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			}
			if _, err := EncodeIRFrame(encBuf[:0], &p); !errors.Is(err, ErrInvalidIR) {
				t.Fatalf("EncodeIRFrame accepted invalid op=%v width=%d: err=%v", op, badW, err)
			}
			// Crafted wire frame with valid CRC32C must also be rejected.
			body := []byte{byte(op)}
			if badW != 0 {
				body = append(body, irPresMask)
				var tmp [binary.MaxVarintLen64]byte
				body = append(body, tmp[:binary.PutUvarint(tmp[:], badW)]...)
			} else {
				body = append(body, 0)
			}
			frame := []byte{'E', 'J', 'I', '1', 1, 0, 1, byte(SinkSumI64), 1, 0xFF, 0, 0xFF, 0, 0, 0, 0}
			frame = binary.LittleEndian.AppendUint32(frame, uint32(len(body)))
			frame = append(frame, body...)
			frame = append(frame, 0, 0, 0, 0)
			if _, err := DecodeIRFrameAllInto(resignIRWire(frame), nodes[:], aggs[:]); !errors.Is(err, ErrInvalidIR) {
				t.Fatalf("DecodeIRFrameAllInto accepted forged op=%v width=%d: err=%v", op, badW, err)
			}
		}
		// Invalid column index (Col == NumCols).
		badCol := Program{
			NumCols:    1,
			Nodes:      []Node{{Op: op, Col: 1, Mask: 8, A: -1, B: -1, C: -1}},
			FilterNode: -1,
			ValueNode:  0,
			GroupCol:   -1,
			Sink:       SinkSumI64,
		}
		if _, err := EncodeIRFrame(encBuf[:0], &badCol); !errors.Is(err, ErrInvalidIR) {
			t.Fatalf("EncodeIRFrame accepted out-of-range col for op=%v: err=%v", op, err)
		}
		frame := []byte{
			'E', 'J', 'I', '1', 1, 0, 1, byte(SinkSumI64), 1, 0xFF, 0, 0xFF,
			0, 0, 0, 0, 4, 0, 0, 0,
			byte(op), irPresCol | irPresMask, 1, 8,
			0, 0, 0, 0,
		}
		if _, err := DecodeIRFrameAllInto(resignIRWire(frame), nodes[:], aggs[:]); !errors.Is(err, ErrInvalidIR) {
			t.Fatalf("DecodeIRFrameAllInto accepted forged out-of-range col for op=%v: err=%v", op, err)
		}
	}

	// Conflicting storage width on same column must be rejected.
	conflictW := Program{
		NumCols:    1,
		Nodes:      []Node{ColRefBitPacked(0, 4), ColRefBitPacked(0, 8), Binary(OpAdd, 0, 1)},
		FilterNode: -1,
		ValueNode:  2,
		GroupCol:   -1,
		Sink:       SinkSumI64,
	}
	if _, err := EncodeIRFrame(encBuf[:0], &conflictW); !errors.Is(err, ErrInvalidIR) {
		t.Fatalf("EncodeIRFrame accepted conflicting packed width: err=%v", err)
	}
}
