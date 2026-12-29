package exprjit

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"math/rand"
	"testing"

	"github.com/thesyncim/vibeexpr/jsonb"
)

func waveCNullBitmap(n int, set func(int) bool) []uint64 {
	bm := make([]uint64, (n+63)>>6)
	for r := range n {
		if set(r) {
			bm[r>>6] |= uint64(1) << (uint(r) & 63)
		}
	}
	return bm
}

func makeTestFSSTTable() *FSSTTable {
	syms := []string{
		"https://",
		"http://",
		"api.",
		"example",
		".com/",
		"v1/",
		"users/",
		"orders/",
		"status",
		"error",
		"ok",
		"id=",
		"a",
		"b",
		"c",
		"0",
		"1",
		"2",
	}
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

func TestWaveCVerifyIRAcceptAll(t *testing.T) {
	cases := []struct {
		name      string
		prog      Program
		wantFSST  uint8
		wantJSONB uint8
		wantRLE   uint8
		wantBS    uint8
		wantF64   bool
	}{
		{
			name: "fsst_eq",
			prog: Program{
				Nodes: []Node{
					{Op: OpColRefFSSTEq, Col: 0, A: -1, B: -1, C: -1, Imm: 0},
				},
				FilterNode: 0,
				ValueNode:  -1,
				GroupCol:   -1,
				Sink:       SinkFilterBitmask,
			},
			wantFSST: 1 << 0,
		},
		{
			name: "fsst_prefix_slot3",
			prog: Program{
				Nodes: []Node{
					{Op: OpColRefFSSTPrefix, Col: 3, A: -1, B: -1, C: -1, Imm: 3},
				},
				FilterNode: 0,
				ValueNode:  -1,
				GroupCol:   -1,
				Sink:       SinkCount,
			},
			wantFSST: 1 << 3,
		},
		{
			name: "jsonb_get_i64",
			prog: Program{
				Nodes: []Node{
					{Op: OpJSONBGetI64, Col: 1, A: -1, B: -1, C: -1, Imm: 2},
				},
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkProjectI64,
			},
			wantJSONB: 1 << 1,
		},
		{
			name: "jsonb_get_f64",
			prog: Program{
				Nodes: []Node{
					{Op: OpJSONBGetF64, Col: 3, A: -1, B: -1, C: -1, Imm: 0},
				},
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkProjectF64,
			},
			wantJSONB: 1 << 3,
			wantF64:   true,
		},
		{
			name: "col_ref_rle",
			prog: Program{
				Nodes: []Node{
					{Op: OpColRefRLE, Col: 2, A: -1, B: -1, C: -1},
				},
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkMinMaxSumCount,
			},
			wantRLE: 1 << 2,
		},
		{
			name: "col_ref_byteslice",
			prog: Program{
				Nodes: []Node{
					{Op: OpColRefByteSlice, Col: 1, A: -1, B: -1, C: -1},
				},
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkSumI64,
			},
			wantBS: 1 << 1,
		},
		{
			name: "sink_radix_partition",
			prog: Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(1),
				},
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   0,
				Sink:       SinkRadixPartition,
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(&tc.prog)
			if err != nil {
				t.Fatalf("VerifyIR failed: %v", err)
			}
			if vp.FSSTColMask != tc.wantFSST {
				t.Fatalf("FSSTColMask=%b want %b", vp.FSSTColMask, tc.wantFSST)
			}
			if vp.JSONBColMask != tc.wantJSONB {
				t.Fatalf("JSONBColMask=%b want %b", vp.JSONBColMask, tc.wantJSONB)
			}
			if vp.RLEColMask != tc.wantRLE {
				t.Fatalf("RLEColMask=%b want %b", vp.RLEColMask, tc.wantRLE)
			}
			if vp.ByteSliceColMask != tc.wantBS {
				t.Fatalf("ByteSliceColMask=%b want %b", vp.ByteSliceColMask, tc.wantBS)
			}
			if vp.UsesF64 != tc.wantF64 {
				t.Fatalf("UsesF64=%v want %v", vp.UsesF64, tc.wantF64)
			}
		})
	}
}

func TestWaveCVerifyIRReject(t *testing.T) {
	cases := []struct {
		name string
		prog Program
	}{
		{"fsst_eq_col_oob", Program{Nodes: []Node{{Op: OpColRefFSSTEq, Col: MaxFSSTCols, A: -1, B: -1, C: -1}}, FilterNode: 0, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},
		{"fsst_eq_pat_neg", Program{Nodes: []Node{{Op: OpColRefFSSTEq, Col: 0, A: -1, B: -1, C: -1, Imm: -1}}, FilterNode: 0, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},
		{"fsst_eq_pat_oob", Program{Nodes: []Node{{Op: OpColRefFSSTEq, Col: 0, A: -1, B: -1, C: -1, Imm: MaxFSSTCols}}, FilterNode: 0, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},
		{"fsst_prefix_col_oob", Program{Nodes: []Node{{Op: OpColRefFSSTPrefix, Col: MaxFSSTCols, A: -1, B: -1, C: -1}}, FilterNode: 0, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},
		{"fsst_prefix_pat_oob", Program{Nodes: []Node{{Op: OpColRefFSSTPrefix, Col: 0, A: -1, B: -1, C: -1, Imm: MaxFSSTCols}}, FilterNode: 0, ValueNode: -1, GroupCol: -1, Sink: SinkCount}},
		{"fsst_wrong_value_type", Program{Nodes: []Node{{Op: OpColRefFSSTEq, Col: 0, A: -1, B: -1, C: -1}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumI64}},
		{"jsonb_i64_col_oob", Program{Nodes: []Node{{Op: OpJSONBGetI64, Col: MaxJSONBCols, A: -1, B: -1, C: -1}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumI64}},
		{"jsonb_i64_key_neg", Program{Nodes: []Node{{Op: OpJSONBGetI64, Col: 0, A: -1, B: -1, C: -1, Imm: -1}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumI64}},
		{"jsonb_i64_key_oob", Program{Nodes: []Node{{Op: OpJSONBGetI64, Col: 0, A: -1, B: -1, C: -1, Imm: MaxJSONBCols}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumI64}},
		{"jsonb_f64_col_oob", Program{Nodes: []Node{{Op: OpJSONBGetF64, Col: MaxJSONBCols, A: -1, B: -1, C: -1}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},
		{"jsonb_f64_key_oob", Program{Nodes: []Node{{Op: OpJSONBGetF64, Col: 0, A: -1, B: -1, C: -1, Imm: MaxJSONBCols}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},
		{"jsonb_i64_in_f64_sink", Program{Nodes: []Node{{Op: OpJSONBGetI64, Col: 0, A: -1, B: -1, C: -1}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},
		{"jsonb_f64_in_i64_sink", Program{Nodes: []Node{{Op: OpJSONBGetF64, Col: 0, A: -1, B: -1, C: -1}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumI64}},
		{"rle_col_oob", Program{Nodes: []Node{{Op: OpColRefRLE, Col: MaxRLECols, A: -1, B: -1, C: -1}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumI64}},
		{"rle_wrong_sink_type", Program{Nodes: []Node{{Op: OpColRefRLE, Col: 0, A: -1, B: -1, C: -1}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},
		{"bs_col_oob", Program{Nodes: []Node{{Op: OpColRefByteSlice, Col: MaxByteSliceCols, A: -1, B: -1, C: -1}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumI64}},
		{"bs_wrong_sink_type", Program{Nodes: []Node{{Op: OpColRefByteSlice, Col: 0, A: -1, B: -1, C: -1}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumF64}},
		{"radix_bad_group_col_neg", Program{NumCols: 2, Nodes: []Node{ColRef(1)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkRadixPartition}},
		{"radix_bad_group_col_oob", Program{NumCols: 2, Nodes: []Node{ColRef(1)}, FilterNode: -1, ValueNode: 0, GroupCol: 2, Sink: SinkRadixPartition}},
		{"radix_missing_value", Program{NumCols: 2, Nodes: []Node{ColRef(1)}, FilterNode: -1, ValueNode: -1, GroupCol: 0, Sink: SinkRadixPartition}},
		{"radix_f64_value", Program{NumCols: 2, Nodes: []Node{F64ColRef(1)}, FilterNode: -1, ValueNode: 0, GroupCol: 0, Sink: SinkRadixPartition}},
		{"radix_f64_group_col", Program{NumCols: 2, Nodes: []Node{F64ColRef(0), ColRef(1)}, FilterNode: -1, ValueNode: 1, GroupCol: 0, Sink: SinkRadixPartition}},
		{"radix_comp_group_col", Program{NumCols: 2, Nodes: []Node{ColRefBitPacked(0, 8), ColRef(1)}, FilterNode: -1, ValueNode: 1, GroupCol: 0, Sink: SinkRadixPartition}},
		{"radix_has_group_col2", Program{NumCols: 3, Nodes: []Node{ColRef(2)}, FilterNode: -1, ValueNode: 0, GroupCol: 0, GroupCol2: 1, HasGroupCol2: true, Sink: SinkRadixPartition}},
		{"conflicting_col_types", Program{NumCols: 1, Nodes: []Node{ColRef(0), F64ColRef(0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumI64}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := VerifyIR(&tc.prog); !errors.Is(err, ErrInvalidIR) {
				t.Fatalf("expected ErrInvalidIR, got %v", err)
			}
		})
	}
}

func TestWaveCCheckBoundsRadixAndWire(t *testing.T) {
	prog := Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(1),
		},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   0,
		Sink:       SinkRadixPartition,
	}
	vp, err := VerifyIR(&prog)
	if err != nil {
		t.Fatalf("VerifyIR: %v", err)
	}

	makeRadixIn := func(bits uint8, nParts, nRows int) EvalInput {
		in := EvalInput{
			RowCount:       nRows,
			RadixBits:      bits,
			RadixOutKeys:   make([][]int64, nParts),
			RadixOutVals:   make([][]int64, nParts),
			RadixOutCounts: make([]int, nParts),
		}
		in.Cols[0] = make([]int64, nRows)
		in.Cols[1] = make([]int64, nRows)
		return in
	}

	// RowCount == 0 succeeds even with empty buffers.
	zeroIn := EvalInput{RowCount: 0}
	if err := vp.CheckBounds(&zeroIn); err != nil {
		t.Fatalf("RowCount=0 CheckBounds: %v", err)
	}

	badInputs := []struct {
		name string
		in   EvalInput
	}{
		{"radix_bits_0", makeRadixIn(0, 4, 8)},
		{"radix_bits_9", makeRadixIn(9, 512, 8)},
		{"short_out_keys", func() EvalInput { in := makeRadixIn(2, 4, 8); in.RadixOutKeys = in.RadixOutKeys[:3]; return in }()},
		{"short_out_vals", func() EvalInput { in := makeRadixIn(2, 4, 8); in.RadixOutVals = in.RadixOutVals[:3]; return in }()},
		{"short_out_counts", func() EvalInput { in := makeRadixIn(2, 4, 8); in.RadixOutCounts = in.RadixOutCounts[:3]; return in }()},
		{"short_group_col", func() EvalInput { in := makeRadixIn(2, 4, 8); in.Cols[0] = in.Cols[0][:7]; return in }()},
		{"short_val_col", func() EvalInput { in := makeRadixIn(2, 4, 8); in.Cols[1] = in.Cols[1][:7]; return in }()},
	}
	for _, tc := range badInputs {
		t.Run(tc.name, func(t *testing.T) {
			if err := prog.CheckBounds(&tc.in); !errors.Is(err, ErrBounds) {
				t.Fatalf("Program.CheckBounds got %v, want ErrBounds", err)
			}
			if err := vp.CheckBounds(&tc.in); !errors.Is(err, ErrBounds) {
				t.Fatalf("VerifiedProgram.CheckBounds got %v, want ErrBounds", err)
			}
		})
	}

	goodIn := makeRadixIn(2, 4, 8)
	if err := vp.CheckBounds(&goodIn); err != nil {
		t.Fatalf("valid RadixPartition CheckBounds failed: %v", err)
	}

	// Wire round-trip, Equal, and Fingerprint stability across all Wave C ops/sink.
	wireProgs := []Program{
		{Nodes: []Node{{Op: OpColRefFSSTEq, Col: 1, A: -1, B: -1, C: -1, Imm: 2}}, FilterNode: 0, ValueNode: -1, GroupCol: -1, Sink: SinkFilterBitmask},
		{Nodes: []Node{{Op: OpColRefFSSTPrefix, Col: 2, A: -1, B: -1, C: -1, Imm: 1}}, FilterNode: 0, ValueNode: -1, GroupCol: -1, Sink: SinkCount},
		{Nodes: []Node{{Op: OpJSONBGetI64, Col: 0, A: -1, B: -1, C: -1, Imm: 3}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkProjectI64},
		{Nodes: []Node{{Op: OpJSONBGetF64, Col: 3, A: -1, B: -1, C: -1, Imm: 0}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkProjectF64},
		{Nodes: []Node{{Op: OpColRefRLE, Col: 1, A: -1, B: -1, C: -1}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkMinMaxSumCount},
		{Nodes: []Node{{Op: OpColRefByteSlice, Col: 0, A: -1, B: -1, C: -1}}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkSumI64},
		prog,
	}
	seenFP := make(map[uint64]int, len(wireProgs))
	var rawBuf []byte
	var nodeBuf [MaxOps]Node
	for i := range wireProgs {
		p := &wireProgs[i]
		fp1 := p.Fingerprint()
		fp2 := p.Fingerprint()
		if fp1 != fp2 || fp1 == 0 {
			t.Fatalf("prog %d unstable/zero fingerprint: %x vs %x", i, fp1, fp2)
		}
		if prev, dup := seenFP[fp1]; dup {
			t.Fatalf("fingerprint collision between prog %d and %d: %x", prev, i, fp1)
		}
		seenFP[fp1] = i

		var err error
		rawBuf, err = EncodeIRFrame(rawBuf[:0], p)
		if err != nil {
			t.Fatalf("prog %d EncodeIRFrame: %v", i, err)
		}
		dec, err := DecodeIRFrameInto(rawBuf, nodeBuf[:])
		if err != nil {
			t.Fatalf("prog %d DecodeIRFrameInto: %v", i, err)
		}
		if !p.Equal(&dec.Program) {
			t.Fatalf("prog %d round-trip !Equal: got %+v want %+v", i, dec.Program, *p)
		}
		if dec.FP != fp1 {
			t.Fatalf("prog %d round-trip FP mismatch: got %x want %x", i, dec.FP, fp1)
		}
	}
}

func TestWaveCMetamorphicRLE(t *testing.T) {
	// Validate error cases.
	badCols := []RLECol{
		{Values: []int64{1}, RunLens: []uint32{}, TotalRows: 1},
		{Values: []int64{1}, RunLens: []uint32{0}, TotalRows: 0},
		{Values: []int64{1}, RunLens: []uint32{5}, TotalRows: 4},
		{Values: []int64{}, RunLens: []uint32{}, TotalRows: -1},
	}
	for i, bc := range badCols {
		if _, _, err := EvalRLEAgg(bc, nil); !errors.Is(err, ErrRLEInvalid) {
			t.Fatalf("badCols[%d] got %v, want ErrRLEInvalid", i, err)
		}
	}

	denseProg := Program{
		NumCols:    1,
		Nodes:      []Node{ColRef(0)},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkMinMaxSumCount,
	}
	rleProg := Program{
		Nodes:      []Node{{Op: OpColRefRLE, Col: 0, A: -1, B: -1, C: -1}},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkMinMaxSumCount,
	}

	cases := []struct {
		name  string
		vals  []int64
		lens  []uint32
		nulls func(int) bool
	}{
		{"empty", nil, nil, nil},
		{"single_row_runs", []int64{-10, 0, 10, -5, 42}, []uint32{1, 1, 1, 1, 1}, nil},
		{"single_row_runs_with_nulls", []int64{-10, 0, 10, -5, 42}, []uint32{1, 1, 1, 1, 1}, func(r int) bool { return r%2 == 0 }},
		{"huge_runs", []int64{7, -3, 19}, []uint32{65537, 100000, 32768}, nil},
		{"huge_runs_cross_word_nulls", []int64{11, -13, 29, 0}, []uint32{63, 64, 65, 130}, func(r int) bool { return r == 0 || r == 62 || r == 63 || r == 64 || r%17 == 0 }},
		{"entire_run_nulled", []int64{100, -500, 200}, []uint32{10, 70, 5}, func(r int) bool { return r >= 10 && r < 80 }},
		{"all_null", []int64{1, 2, 3}, []uint32{5, 65, 3}, func(int) bool { return true }},
		{"max_int64_exact", []int64{math.MaxInt64}, []uint32{1}, nil},
		{"min_int64_exact", []int64{math.MinInt64}, []uint32{1}, nil},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var dense []int64
			for i, v := range tc.vals {
				for range tc.lens[i] {
					dense = append(dense, v)
				}
			}
			col := RLECol{Values: tc.vals, RunLens: tc.lens, TotalRows: len(dense)}
			var nulls []uint64
			if tc.nulls != nil && len(dense) > 0 {
				nulls = waveCNullBitmap(len(dense), tc.nulls)
			}

			got, overflow, err := EvalRLEAgg(col, nulls)
			if err != nil {
				t.Fatalf("EvalRLEAgg: %v", err)
			}
			if overflow {
				t.Fatalf("unexpected overflow")
			}

			var inDense EvalInput
			inDense.RowCount = len(dense)
			inDense.Cols[0] = dense
			inDense.ColNulls[0] = nulls
			var want EvalResult
			if err := EvalInterpreted(&denseProg, &inDense, &want); err != nil {
				t.Fatalf("EvalInterpreted dense: %v", err)
			}
			if got != want {
				t.Fatalf("EvalRLEAgg=%+v want dense=%+v", got, want)
			}

			// Verify OpColRefRLE via EvalInterpreted too.
			var inRLE EvalInput
			inRLE.RowCount = len(dense)
			inRLE.RLECols[0] = col
			inRLE.ColNulls[0] = nulls
			var gotOp EvalResult
			if err := EvalInterpreted(&rleProg, &inRLE, &gotOp); err != nil {
				t.Fatalf("EvalInterpreted OpColRefRLE: %v", err)
			}
			if gotOp != want {
				t.Fatalf("OpColRefRLE=%+v want dense=%+v", gotOp, want)
			}
		})
	}

	// Exact overflow detection cases.
	overflowCases := []struct {
		name string
		vals []int64
		lens []uint32
		want bool
	}{
		{"mul_pos_overflow", []int64{math.MaxInt64}, []uint32{2}, true},
		{"mul_neg_overflow", []int64{math.MinInt64}, []uint32{2}, true},
		{"mul_neg_one_min_safe", []int64{math.MinInt64}, []uint32{1}, false},
		{"sum_pos_overflow", []int64{math.MaxInt64, 1}, []uint32{1, 1}, true},
		{"sum_neg_overflow", []int64{math.MinInt64, -1}, []uint32{1, 1}, true},
		{"sum_cancel_safe", []int64{math.MaxInt64, math.MinInt64}, []uint32{1, 1}, false},
	}
	for _, tc := range overflowCases {
		t.Run(tc.name, func(t *testing.T) {
			total := 0
			for _, rl := range tc.lens {
				total += int(rl)
			}
			_, ov, err := EvalRLEAgg(RLECol{Values: tc.vals, RunLens: tc.lens, TotalRows: total}, nil)
			if err != nil {
				t.Fatalf("EvalRLEAgg: %v", err)
			}
			if ov != tc.want {
				t.Fatalf("overflow=%v want %v", ov, tc.want)
			}
		})
	}
}

func TestWaveCMetamorphicByteSlice(t *testing.T) {
	lengths := []int{0, 1, 63, 64, 65, 257}
	const signBit = uint64(1) << 63

	rng := rand.New(rand.NewSource(42))
	for _, n := range lengths {
		srcI64 := make([]int64, n)
		srcU64 := make([]uint64, n)
		for i := range n {
			switch i % 7 {
			case 0:
				srcI64[i] = math.MinInt64
				srcU64[i] = 0
			case 1:
				srcI64[i] = math.MaxInt64
				srcU64[i] = math.MaxUint64
			case 2:
				srcI64[i] = -1
				srcU64[i] = 1
			case 3:
				srcI64[i] = 0
				srcU64[i] = signBit
			default:
				v := rng.Uint64()
				srcI64[i] = int64(v)
				srcU64[i] = v
			}
		}

		colI := EncodeByteSliceInt64(srcI64)
		colU := EncodeByteSliceUint64(srcU64)

		// Verify OpColRefByteSlice decode parity through EvalInterpreted.
		if n > 0 {
			bsProg := Program{
				Nodes:      []Node{{Op: OpColRefByteSlice, Col: 0, A: -1, B: -1, C: -1}},
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkProjectI64,
			}
			var in EvalInput
			in.RowCount = n
			in.ByteSliceCols[0] = colI
			in.OutI64 = make([]int64, n)
			var res EvalResult
			if err := EvalInterpreted(&bsProg, &in, &res); err != nil {
				t.Fatalf("n=%d EvalInterpreted OpColRefByteSlice: %v", n, err)
			}
			for i := range n {
				if in.OutI64[i] != srcI64[i] {
					t.Fatalf("n=%d row %d: got %d want %d", n, i, in.OutI64[i], srcI64[i])
				}
			}
		}

		i64Ranges := [][2]int64{
			{math.MinInt64, math.MaxInt64},
			{math.MinInt64, -1},
			{-1, 0},
			{0, math.MaxInt64},
			{100, -100}, // lo > hi
			{math.MaxInt64, math.MaxInt64},
			{math.MinInt64, math.MinInt64},
		}
		nWords := (n + 63) >> 6
		out := make([]uint64, nWords)
		for _, rg := range i64Ranges {
			for _, loIncl := range []bool{false, true} {
				for _, hiIncl := range []bool{false, true} {
					// Pre-fill out with 1s to verify empty/early-return clears outMask.
					for w := range out {
						out[w] = math.MaxUint64
					}
					gotCount, err := EvalByteSliceRange(colI, uint64(rg[0])^signBit, uint64(rg[1])^signBit, loIncl, hiIncl, out)
					if err != nil {
						t.Fatalf("n=%d EvalByteSliceRange int64: %v", n, err)
					}
					wantMask := make([]uint64, nWords)
					var wantCount uint64
					for r, v := range srcI64 {
						okLo := v > rg[0] || (loIncl && v == rg[0])
						okHi := v < rg[1] || (hiIncl && v == rg[1])
						if okLo && okHi {
							wantMask[r>>6] |= uint64(1) << (uint(r) & 63)
							wantCount++
						}
					}
					if gotCount != wantCount {
						t.Fatalf("n=%d i64 [%d,%d] incl=(%v,%v): count=%d want %d", n, rg[0], rg[1], loIncl, hiIncl, gotCount, wantCount)
					}
					for w := range nWords {
						if out[w] != wantMask[w] {
							t.Fatalf("n=%d i64 [%d,%d] incl=(%v,%v) word %d: got %x want %x", n, rg[0], rg[1], loIncl, hiIncl, w, out[w], wantMask[w])
						}
					}
				}
			}
		}

		checkByteSliceU64Ranges(t, colU, srcU64, out)
	}

	// Short outMask and invalid planes fail closed.
	col := EncodeByteSliceInt64(make([]int64, 65))
	if _, err := EvalByteSliceRange(col, 0, 10, true, true, make([]uint64, 1)); !errors.Is(err, ErrBounds) {
		t.Fatalf("short outMask got %v, want ErrBounds", err)
	}
	bad := col
	bad.Planes[3] = bad.Planes[3][:64]
	if _, err := EvalByteSliceRange(bad, 0, 10, true, true, make([]uint64, 2)); !errors.Is(err, ErrByteSliceInvalid) {
		t.Fatalf("short plane got %v, want ErrByteSliceInvalid", err)
	}
}

func checkByteSliceU64Ranges(t *testing.T, colU ByteSliceCol, srcU64, out []uint64) {
	t.Helper()
	const signBit = uint64(1) << 63
	n := len(srcU64)
	nWords := (n + 63) >> 6
	u64Ranges := []struct {
		lo, hi         uint64
		loIncl, hiIncl bool
	}{
		{0, math.MaxUint64, true, true},
		{math.MaxUint64, math.MaxUint64, false, true},
		{0, 0, true, false},
		{10, 5, true, true},
		{signBit - 1, signBit + 1, false, false},
	}
	for _, rg := range u64Ranges {
		for w := range out {
			out[w] = math.MaxUint64
		}
		gotCount, err := EvalByteSliceRange(colU, rg.lo, rg.hi, rg.loIncl, rg.hiIncl, out)
		if err != nil {
			t.Fatalf("n=%d EvalByteSliceRange uint64: %v", n, err)
		}
		wantMask := make([]uint64, nWords)
		var wantCount uint64
		for r, v := range srcU64 {
			okLo := v > rg.lo || (rg.loIncl && v == rg.lo)
			okHi := v < rg.hi || (rg.hiIncl && v == rg.hi)
			if okLo && okHi {
				wantMask[r>>6] |= uint64(1) << (uint(r) & 63)
				wantCount++
			}
		}
		if gotCount != wantCount {
			t.Fatalf("n=%d u64 [%x,%x] incl=(%v,%v): count=%d want %d", n, rg.lo, rg.hi, rg.loIncl, rg.hiIncl, gotCount, wantCount)
		}
		for w := range nWords {
			if out[w] != wantMask[w] {
				t.Fatalf("n=%d u64 word %d: got %x want %x", n, w, out[w], wantMask[w])
			}
		}
	}
}

func TestWaveCMetamorphicFSST(t *testing.T) {
	tbl := makeTestFSSTTable()
	rows := [][]byte{
		[]byte(""),
		[]byte("https://api.example.com/v1/users/1"),
		[]byte("https://api.example.com/v1/users/2"),
		[]byte("https://api.example.com/v1/orders/1"),
		[]byte("http://example.com/status"),
		[]byte("xyz_escaped_bytes_999"),
		[]byte("https://api.example.com/v1/users/xyz"),
		[]byte("error: status 500!"),
		[]byte("ok"),
		[]byte("api.example.com/"),
	}
	col := EncodeFSST(tbl, rows)
	nulls := waveCNullBitmap(len(rows), func(r int) bool { return r == 2 })

	patterns := []struct {
		name string
		lit  string
		tbl  *FSSTTable
	}{
		{"empty", "", tbl},
		{"direct_exact", "https://api.example.com/v1/users/1", tbl},
		{"direct_prefix", "https://api.example.com/v1/users/", tbl},
		{"direct_short", "ok", tbl},
		{"escaped_exact", "xyz_escaped_bytes_999", tbl},
		{"escaped_prefix", "xyz_esc", tbl},
		{"mixed_boundary", "https://api.example.com/v1/users/x", tbl},
		{"missing_table_pat", "ok", nil},
		{"no_match", "zzz_absent", tbl},
	}

	for _, prefix := range []bool{false, true} {
		op := OpColRefFSSTEq
		if prefix {
			op = OpColRefFSSTPrefix
		}
		prog := Program{
			Nodes:      []Node{{Op: op, Col: 0, A: -1, B: -1, C: -1, Imm: 0}},
			FilterNode: 0,
			ValueNode:  -1,
			GroupCol:   -1,
			Sink:       SinkFilterBitmask,
		}
		nWords := (len(rows) + 63) >> 6
		for _, pt := range patterns {
			t.Run(pt.name, func(t *testing.T) {
				var in EvalInput
				in.RowCount = len(rows)
				in.FSSTCols[0] = col
				in.FSSTPatterns[0] = CompileFSSTPattern(pt.tbl, []byte(pt.lit))
				in.ColNulls[0] = nulls
				in.OutBitmask = make([]uint64, nWords)
				var res EvalResult
				if err := EvalInterpreted(&prog, &in, &res); err != nil {
					t.Fatalf("EvalInterpreted: %v", err)
				}
				var wantCount uint64
				for r, raw := range rows {
					isNull := (nulls[r>>6] & (uint64(1) << (uint(r) & 63))) != 0
					var want bool
					if !isNull {
						if prefix {
							want = bytes.HasPrefix(raw, []byte(pt.lit))
						} else {
							want = bytes.Equal(raw, []byte(pt.lit))
						}
					}
					got := (in.OutBitmask[r>>6] & (uint64(1) << (uint(r) & 63))) != 0
					if got != want {
						t.Fatalf("prefix=%v lit=%q row=%d (%q): got %v want %v", prefix, pt.lit, r, raw, got, want)
					}
					if want {
						wantCount++
					}
				}
				if res.Count != wantCount {
					t.Fatalf("prefix=%v lit=%q count=%d want %d", prefix, pt.lit, res.Count, wantCount)
				}
			})
		}
	}

	// Missing table on column fails safe (returns false for non-empty literal
	// when pat.Direct is false, e.g. escaped or nil-table pattern).
	// Note: when pat.Direct is true, evalFSSTMatch compares raw compressed
	// bytes before checking col.Table == nil (reported as a safety note).
	nilTblCol := col
	nilTblCol.Table = nil
	escPat := CompileFSSTPattern(tbl, []byte("xyz_escaped_bytes_999"))
	if escPat.Direct {
		t.Fatal("expected escaped pattern to have Direct=false")
	}
	if evalFSSTMatch(nilTblCol, escPat, 5, false) {
		t.Fatal("expected false for nil FSSTTable with non-direct pattern")
	}
	if evalFSSTMatch(nilTblCol, escPat, 5, true) {
		t.Fatal("expected false prefix for nil FSSTTable with non-direct pattern")
	}
	if evalFSSTMatch(nilTblCol, CompileFSSTPattern(nil, []byte("ok")), 8, false) {
		t.Fatal("expected false for nil FSSTTable with nil-table pattern")
	}
	if evalFSSTMatch(nilTblCol, CompileFSSTPattern(nil, []byte("ok")), 8, true) {
		t.Fatal("expected false prefix for nil FSSTTable with nil-table pattern")
	}
}

func TestWaveCMetamorphicJSONB(t *testing.T) {
	rawDocs := []string{
		`{"a": 42, "f": 3.5, "n": {"a": 999}}`,
		`{"a": -17, "f": -0.25}`,
		`{"a": 0, "f": 0.0}`,
		`{"a": "not_a_number", "f": true}`,
		`{"a": null, "f": null}`,
		`{"a": 1.5, "f": 1.5}`,
		`{"other": 123}`,
		`{"nested": {"a": 7, "f": 2.25}}`,
		`[1, 2, 3]`,
		`{"a": -9223372036854775808, "f": 123456.789}`,
		`{"a": 9223372036854775807, "f": -1e-5}`,
		`{"a": 100, "f": 200}`, // NULL row via ColNulls
	}

	offsets := make([]uint32, len(rawDocs)+1)
	var data []byte
	for i, s := range rawDocs {
		offsets[i] = uint32(len(data))
		var err error
		data, err = jsonb.Encode(data, []byte(s))
		if err != nil {
			t.Fatalf("jsonb.Encode(%s): %v", s, err)
		}
	}
	offsets[len(rawDocs)] = uint32(len(data))
	col := JSONBCol{Data: data, Offsets: offsets}
	nulls := waveCNullBitmap(len(rawDocs), func(r int) bool { return r == len(rawDocs)-1 })
	keys := [][]byte{[]byte("a"), []byte("f"), []byte("missing")}

	progI := Program{
		Nodes:      []Node{{Op: OpJSONBGetI64, Col: 0, A: -1, B: -1, C: -1, Imm: 0}},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkProjectI64,
	}
	progF := Program{
		Nodes:      []Node{{Op: OpJSONBGetF64, Col: 0, A: -1, B: -1, C: -1, Imm: 0}},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		Sink:       SinkProjectF64,
	}
	nWords := (len(rawDocs) + 63) >> 6

	for ki, key := range keys {
		progI.Nodes[0].Imm = int64(ki)
		progF.Nodes[0].Imm = int64(ki)

		var inI EvalInput
		inI.RowCount = len(rawDocs)
		inI.JSONBCols[0] = col
		inI.JSONBKeys[ki] = key
		inI.ColNulls[0] = nulls
		inI.OutI64 = make([]int64, len(rawDocs))
		inI.OutNulls = make([]uint64, nWords)
		var resI EvalResult
		if err := EvalInterpreted(&progI, &inI, &resI); err != nil {
			t.Fatalf("key=%s EvalInterpreted I64: %v", key, err)
		}

		var inF EvalInput
		inF.RowCount = len(rawDocs)
		inF.JSONBCols[0] = col
		inF.JSONBKeys[ki] = key
		inF.ColNulls[0] = nulls
		inF.OutF64 = make([]float64, len(rawDocs))
		inF.OutNulls = make([]uint64, nWords)
		var resF EvalResult
		if err := EvalInterpreted(&progF, &inF, &resF); err != nil {
			t.Fatalf("key=%s EvalInterpreted F64: %v", key, err)
		}

		for r := range rawDocs {
			rowNull := (nulls[r>>6] & (uint64(1) << (uint(r) & 63))) != 0
			doc := jsonb.Value(col.Data[col.Offsets[r]:col.Offsets[r+1]])
			val, found := doc.Get(key)

			var wantI int64
			var wantIOK bool
			if !rowNull && found {
				wantI, wantIOK = val.Int64()
			}
			gotINull := (inI.OutNulls[r>>6] & (uint64(1) << (uint(r) & 63))) != 0
			if gotINull != !wantIOK || (wantIOK && inI.OutI64[r] != wantI) {
				t.Fatalf("I64 key=%s row=%d: got (val=%d null=%v) want (val=%d ok=%v)", key, r, inI.OutI64[r], gotINull, wantI, wantIOK)
			}

			var wantF float64
			var wantFOK bool
			if !rowNull && found {
				wantF, wantFOK = val.Float64()
			}
			gotFNull := (inF.OutNulls[r>>6] & (uint64(1) << (uint(r) & 63))) != 0
			if gotFNull != !wantFOK || (wantFOK && math.Float64bits(inF.OutF64[r]) != math.Float64bits(wantF)) {
				t.Fatalf("F64 key=%s row=%d: got (val=%g null=%v) want (val=%g ok=%v)", key, r, inF.OutF64[r], gotFNull, wantF, wantFOK)
			}
		}
	}
}

func TestWaveCMetamorphicRadixPartition(t *testing.T) {
	const nRows = 4096
	rng := rand.New(rand.NewSource(99))
	keys := make([]int64, nRows)
	vals := make([]int64, nRows)
	for i := range nRows {
		keys[i] = int64(rng.Intn(512)) - 256
		vals[i] = int64(rng.Intn(1000)) - 500
	}
	keyNulls := waveCNullBitmap(nRows, func(r int) bool { return r%29 == 0 })
	valNulls := waveCNullBitmap(nRows, func(r int) bool { return r%37 == 0 })

	prog := Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(1)},
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   0,
		Sink:       SinkRadixPartition,
	}

	var wantRows uint64
	var wantSum int64
	for r := range nRows {
		kn := (keyNulls[r>>6] & (uint64(1) << (uint(r) & 63))) != 0
		vn := (valNulls[r>>6] & (uint64(1) << (uint(r) & 63))) != 0
		if !kn && !vn {
			wantRows++
			wantSum += vals[r]
		}
	}

	for _, tc := range []struct {
		bits  uint8
		shift uint8
	}{
		{1, 0},
		{4, 3},
		{8, 11},
	} {
		parts := 1 << tc.bits
		outKeys := make([][]int64, parts)
		outVals := make([][]int64, parts)
		for p := range parts {
			outKeys[p] = make([]int64, nRows)
			outVals[p] = make([]int64, nRows)
		}
		in := EvalInput{
			RowCount:       nRows,
			RadixBits:      tc.bits,
			RadixShift:     tc.shift,
			RadixOutKeys:   outKeys,
			RadixOutVals:   outVals,
			RadixOutCounts: make([]int, parts),
		}
		in.Cols[0] = keys
		in.Cols[1] = vals
		in.ColNulls[0] = keyNulls
		in.ColNulls[1] = valNulls

		var res EvalResult
		if err := EvalInterpreted(&prog, &in, &res); err != nil {
			t.Fatalf("bits=%d shift=%d EvalInterpreted: %v", tc.bits, tc.shift, err)
		}
		if res.HashOverflow {
			t.Fatalf("bits=%d shift=%d unexpected overflow", tc.bits, tc.shift)
		}

		var gotRows uint64
		var gotSum int64
		keyHome := make(map[int64]int, 512)
		for p := range parts {
			cnt := in.RadixOutCounts[p]
			gotRows += uint64(cnt)
			for j := range cnt {
				k := outKeys[p][j]
				v := outVals[p][j]
				gotSum += v
				wantPart := int((HashMix64(uint64(k)) >> tc.shift) & uint64(parts-1))
				if p != wantPart {
					t.Fatalf("key %d in part %d, want %d", k, p, wantPart)
				}
				if prev, ok := keyHome[k]; ok && prev != p {
					t.Fatalf("key %d collided across partitions %d and %d", k, prev, p)
				}
				keyHome[k] = p
			}
		}
		if gotRows != wantRows || res.Count != wantRows {
			t.Fatalf("bits=%d row conservation failed: got=%d res=%d want=%d", tc.bits, gotRows, res.Count, wantRows)
		}
		if gotSum != wantSum {
			t.Fatalf("bits=%d sum conservation failed: got=%d want=%d", tc.bits, gotSum, wantSum)
		}
	}

	// Overflow flag is raised when a partition buffer is full.
	outKeys := [][]int64{make([]int64, 1), make([]int64, 1)}
	outVals := [][]int64{make([]int64, 1), make([]int64, 1)}
	in := EvalInput{
		RowCount:       nRows,
		RadixBits:      1,
		RadixOutKeys:   outKeys,
		RadixOutVals:   outVals,
		RadixOutCounts: make([]int, 2),
	}
	in.Cols[0] = keys
	in.Cols[1] = vals
	var res EvalResult
	if err := EvalInterpreted(&prog, &in, &res); err != nil {
		t.Fatalf("overflow test EvalInterpreted: %v", err)
	}
	if !res.HashOverflow {
		t.Fatal("expected HashOverflow when partition buffer is too small")
	}
}
