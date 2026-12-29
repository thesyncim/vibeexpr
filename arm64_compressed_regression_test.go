package exprjit

import (
	"errors"
	"testing"
)

func TestARM64CompressedNEONStrengthReducedRegression(t *testing.T) {
	// Exact multi-width D4 shape: Optimize strength-reduces val*3 -> val+(val<<1).
	p := &Program{
		NumCols: 2,
		Nodes: []Node{
			ColRefZigZagW(0, 16),        // 0: val
			ColRefZigZagW(1, 8),         // 1: grp
			ConstI64(100),               // 2: 100
			Binary(OpGt, 0, 2),          // 3: val > 100
			ConstI64(10),                // 4: 10
			ConstI64(50),                // 5: 50
			Ternary(OpBetween, 1, 4, 5), // 6: grp BETWEEN 10 AND 50
			Binary(OpAnd, 3, 6),         // 7: filter
			ConstI64(3),                 // 8: 3
			Binary(OpMul, 0, 8),         // 9: val * 3
			Binary(OpAdd, 9, 1),         // 10: val * 3 + grp
		},
		FilterNode: 7,
		ValueNode:  10,
		GroupCol:   -1,
		Sink:       SinkMinMaxSumCount,
	}

	cc := NewCodeCache(0)
	defer cc.Close()

	cp, err := cc.Compile(p)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	defer cp.Release()
	if info := cp.Info(); !info.Native && info.SIMDRejectReason != "native JIT disabled or unsupported target" {
		t.Fatalf("expected native kernel, got %+v", info)
	}

	sizes := []int{0, 1, 2, 3, 4, 5, 7, 15, 63, 64, 65, 904, 4096}
	for _, n := range sizes {
		c0 := make([]byte, max(n*2, 2))
		c1 := make([]byte, max(n, 1))
		n0 := make([]uint64, max((n+63)>>6, 1))
		n1 := make([]uint64, max((n+63)>>6, 1))
		for i := range n {
			v0 := int64((i*17)%1500) - 50
			zz0 := uint64((v0 << 1) ^ (v0 >> 63))
			c0[i*2] = byte(zz0)
			c0[i*2+1] = byte(zz0 >> 8)
			v1 := int64((i % 80) - 10)
			zz1 := uint64((v1 << 1) ^ (v1 >> 63))
			c1[i] = byte(zz1)
			if i%7 == 0 {
				n0[i>>6] |= 1 << (i & 63)
			}
			if i%11 == 0 {
				n1[i>>6] |= 1 << (i & 63)
			}
		}
		for _, withNull := range []bool{false, true} {
			in := EvalInput{RowCount: n}
			in.CompressedCols[0] = c0[:n*2]
			in.CompressedCols[1] = c1[:n]
			if withNull && n > 0 {
				nw := (n + 63) >> 6
				in.ColNulls[0] = n0[:nw]
				in.ColNulls[1] = n1[:nw]
			}
			var want, got EvalResult
			if err := EvalInterpreted(p, &in, &want); err != nil {
				t.Fatalf("n=%d null=%v EvalInterpreted: %v", n, withNull, err)
			}
			if err := cc.Eval(p, &in, &got); err != nil {
				t.Fatalf("n=%d null=%v cc.Eval: %v", n, withNull, err)
			}
			if want.Count != got.Count || want.Sum != got.Sum || want.Min != got.Min || want.Max != got.Max || want.HasMin != got.HasMin {
				t.Fatalf("n=%d null=%v MISMATCH: want=(cnt=%d sum=%d min=%d max=%d has=%v) got=(cnt=%d sum=%d min=%d max=%d has=%v)",
					n, withNull, want.Count, want.Sum, want.Min, want.Max, want.HasMin,
					got.Count, got.Sum, got.Min, got.Max, got.HasMin)
			}
		}
	}
}

func TestNoNullEmittersRejectUnsupportedOps(t *testing.T) {
	cases := []struct {
		name string
		p    *Program
	}{
		{
			name: "compressed_bitpacked",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRefBitPacked(0, 8), ConstI64(5), Binary(OpGt, 0, 1)},
				FilterNode: 2, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
			},
		},
		{
			name: "compressed_zigzagw",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRefZigZagW(0, 16), ConstI64(5), Binary(OpGt, 0, 1)},
				FilterNode: 2, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
			},
		},
		{
			name: "compressed_for",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRefFOR(0, 8, 100), ConstI64(105), Binary(OpGt, 0, 1)},
				FilterNode: 2, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
			},
		},
		{
			name: "alp_col",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{{Op: OpColRefALP, Col: 0, A: -1, B: -1, C: -1, Mask: 8}, F64Const(1.5), Binary(OpF64Gt, 0, 1)},
				FilterNode: 2, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
			},
		},
		{
			name: "hash_probe",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), {Op: OpHashProbeExists, A: 0, B: -1, C: -1}},
				FilterNode: 1, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
			},
		},
		{
			name: "bloom_probe",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), {Op: OpBloomProbe, A: 0, B: -1, C: -1, Imm: 0}},
				FilterNode: 1, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
			},
		},
		{
			name: "fsst_eq",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{{Op: OpColRefFSSTEq, Col: 0, A: -1, B: -1, C: -1, Imm: 0}},
				FilterNode: 0, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
			},
		},
		{
			name: "jsonb_get_i64",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{{Op: OpJSONBGetI64, Col: 0, A: -1, B: -1, C: -1, Imm: 0}, ConstI64(1), Binary(OpEq, 0, 1)},
				FilterNode: 2, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
			},
		},
		{
			name: "rle_col",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{{Op: OpColRefRLE, Col: 0, A: -1, B: -1, C: -1}, ConstI64(1), Binary(OpEq, 0, 1)},
				FilterNode: 2, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
			},
		},
		{
			name: "byteslice_col",
			p: &Program{
				NumCols:    1,
				Nodes:      []Node{{Op: OpColRefByteSlice, Col: 0, A: -1, B: -1, C: -1}, ConstI64(1), Binary(OpEq, 0, 1)},
				FilterNode: 2, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(tc.p)
			if err != nil {
				t.Fatalf("VerifyIR(%s): %v", tc.name, err)
			}
			if _, _, err := vp.EmitARM64NoNull(); !errors.Is(err, ErrUnsupported) {
				t.Fatalf("EmitARM64NoNull(%s) = %v, want ErrUnsupported", tc.name, err)
			}
			if _, err := vp.EmitAMD64NoNull(); !errors.Is(err, ErrUnsupported) {
				t.Fatalf("EmitAMD64NoNull(%s) = %v, want ErrUnsupported", tc.name, err)
			}
		})
	}
}
