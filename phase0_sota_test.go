package exprjit

import (
	"encoding/binary"
	"math"
	"testing"
)

func TestPhase0NewAMD64EncodingsEmu(t *testing.T) {
	// Helper to append VEX3 instruction: C4 [~R~X~B mmmmm] [W ~vvvv L pp] op modrm [imm]
	vex3 := func(b *[]byte, mmmmm, w, vvvv, l, pp, op, reg, rm uint8, imm ...uint8) {
		rx := uint8(0xE0) | (mmmmm & 0x1F)
		wl := ((w & 1) << 7) | (((^vvvv) & 0xF) << 3) | ((l & 1) << 2) | (pp & 3)
		*b = append(*b, 0xC4, rx, wl, op, 0xC0|((reg&7)<<3)|(rm&7))
		*b = append(*b, imm...)
	}
	var code []byte
	// Load Cols[0] base -> RAX, Cols[1] base -> RCX, OutI64 -> RDX
	// Actually simpler: load scalar args via MOVQ disp32:
	// Cols[0] at offCols (16), OutI64 at offOutI64Ptr (952).
	var a x64Asm
	a.loadDisp32(x64R9, x64RDI, offCols)
	a.loadDisp32(x64RCX, x64R9, 0)
	a.vmovqFromGPR(0, x64RCX)
	a.vbroadcastsd(0, 0)
	a.loadDisp32(x64RCX, x64R9, 8)
	a.vmovqFromGPR(1, x64RCX)
	a.vbroadcastsd(1, 1)
	code = append(code, a.b...)
	// VPMULUDQ ymm2, ymm0, ymm1
	vex3(&code, vexMap0F, 0, 0, 1, vexPP66, 0xF4, 2, 1)
	// VPSRLQ ymm3, ymm0, 32 (reg=2)
	vex3(&code, vexMap0F, 0, 3, 1, vexPP66, 0x73, 2, 0, 32)
	// VPSRLVQ ymm4, ymm0, ymm1
	vex3(&code, vexMap0F38, 1, 0, 1, vexPP66, 0x45, 4, 1)
	// VBLENDVPD ymm5, ymm0, ymm1, ymm4 (mask in imm8[7:4])
	vex3(&code, vexMap0F3A, 0, 0, 1, vexPP66, 0x4B, 5, 1, 4<<4)
	// Store low qword of ymm2..ymm5 to OutI64[0..3] (R9 is a whitelisted disp32 base).
	var tail x64Asm
	tail.loadDisp32(x64R9, x64RDI, offOutI64Ptr)
	for idx, yr := range []uint8{2, 3, 4, 5} {
		tail.vmovqToGPR(x64RCX, yr)
		tail.storeDisp32(x64R9, x64RCX, uint32(idx*8))
	}
	tail.vzeroupper()
	tail.emit(0xC3)
	code = append(code, tail.b...)

	if err := VerifyAMD64Code(code); err != nil {
		t.Fatalf("VerifyAMD64Code rejected valid new AVX2 encodings: %v", err)
	}
	c0 := []int64{int64(uint64(0x12345678_00000007)), 2, 0, 0}
	out := make([]int64, 4)
	p := &Program{NumCols: 1, Nodes: []Node{ColRef(0)}, FilterNode: -1, ValueNode: 0, Sink: SinkProjectI64}
	in := EvalInput{RowCount: 4, Cols: [MaxCols][]int64{0: c0}, OutI64: out}
	var res EvalResult
	m := newEmuMem(p, &in, &res)
	if err := runAMD64Emu(code, m); err != nil {
		t.Fatalf("runAMD64Emu failed: %v", err)
	}
	if uint64(out[0]) != uint64(uint32(c0[0]))*uint64(uint32(c0[1])) {
		t.Fatalf("VPMULUDQ got %#x want %#x", uint64(out[0]), uint64(uint32(c0[0]))*uint64(uint32(c0[1])))
	}
	if uint64(out[1]) != uint64(c0[0])>>32 {
		t.Fatalf("VPSRLQ got %#x want %#x", uint64(out[1]), uint64(c0[0])>>32)
	}
	if uint64(out[2]) != uint64(c0[0])>>uint64(c0[1]) {
		t.Fatalf("VPSRLVQ got %#x want %#x", uint64(out[2]), uint64(c0[0])>>uint64(c0[1]))
	}
	if out[3] != c0[0] {
		t.Fatalf("VBLENDVPD got %#x want %#x", out[3], c0[0])
	}
}

func TestHashGroupMultiAggAndGroupMultiAggInterpAndWire(t *testing.T) {
	keys := []int64{0, 1, 2, 1, 0, 2, 3, 1}
	keys2 := []int64{10, 20, 10, 20, 10, 10, 30, 20}
	qty := []int64{5, -2, 7, 10, 3, 4, 1, 8}
	price := []float64{1.5, 2.0, 3.5, 4.0, 2.5, 1.0, math.NaN(), 5.0}
	qtyNull := []uint64{0b0001_0000} // row 4 qty is NULL

	// 1) SinkHashGroupMultiAgg (2-col composite key, mixed I64 + F64 aggs)
	p := Program{
		NumCols:      4,
		GroupCol:     0,
		GroupCol2:    1,
		HasGroupCol2: true,
		Sink:         SinkHashGroupMultiAgg,
		Nodes:        []Node{ColRef(2), F64ColRef(3)},
		FilterNode:   -1,
		ValueNode:    -1,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumI64, ValueNode: 0},
			{Op: AggMinI64, ValueNode: 0},
			{Op: AggMaxI64, ValueNode: 0},
			{Op: AggSumF64, ValueNode: 1},
			{Op: AggMinF64, ValueNode: 1},
			{Op: AggMaxF64, ValueNode: 1},
		},
	}
	vp, err := VerifyIR(&p)
	if err != nil {
		t.Fatalf("VerifyIR SinkHashGroupMultiAgg: %v", err)
	}
	// Wire round-trip check
	buf := make([]byte, 0, 512)
	enc, err := EncodeIRFrame(buf, &p)
	if err != nil {
		t.Fatalf("EncodeIRFrame: %v", err)
	}
	var decNodes [MaxOps]Node
	dvp, err := DecodeIRFrameInto(enc, decNodes[:])
	if err != nil {
		t.Fatalf("DecodeIRFrameInto: %v", err)
	}
	if dvp.FP != vp.FP {
		t.Fatalf("wire FP mismatch: got %#x want %#x", dvp.FP, vp.FP)
	}

	const hCap = 16
	in := EvalInput{
		RowCount:    len(keys),
		Cols:        [MaxCols][]int64{0: keys, 1: keys2, 2: qty},
		F64Cols:     [MaxCols][]float64{3: price},
		ColNulls:    [MaxCols][]uint64{2: qtyNull},
		HashKeys:    make([]int64, hCap),
		HashKeys2:   make([]int64, hCap),
		HashCounts:  make([]uint64, hCap),
		HashTouched: make([]uint32, hCap),
	}
	for ai := range p.Aggs {
		in.HashAggVals[ai] = make([]int64, hCap)
		in.HashAggCounts[ai] = make([]uint64, hCap)
	}
	var res EvalResult
	if err := EvalInterpreted(&p, &in, &res); err != nil {
		t.Fatalf("EvalInterpreted hash multiagg: %v", err)
	}
	if res.HashGroups != 4 || res.Count != 8 || res.HashTouchedLen != 4 {
		t.Fatalf("unexpected groups/count/touched: %+v", res)
	}
	// Verify group (0,10): rows 0 (qty=5,p=1.5) and 4 (qty=NULL,p=2.5)
	found0 := false
	for _, sl := range in.HashTouched[:res.HashTouchedLen] {
		if in.HashKeys[sl] == 0 && in.HashKeys2[sl] == 10 {
			found0 = true
			if in.HashAggCounts[0][sl] != 2 || in.HashAggVals[1][sl] != 5 || in.HashAggCounts[1][sl] != 1 {
				t.Fatalf("group (0,10) wrong I64 aggs: cnt=%d sum=%d sumCnt=%d", in.HashAggCounts[0][sl], in.HashAggVals[1][sl], in.HashAggCounts[1][sl])
			}
			if math.Float64frombits(uint64(in.HashAggVals[4][sl])) != 4.0 {
				t.Fatalf("group (0,10) wrong SumF64: %v", math.Float64frombits(uint64(in.HashAggVals[4][sl])))
			}
		}
	}
	if !found0 {
		t.Fatal("missing group (0,10)")
	}

	// 2) SinkGroupMultiAgg (dense 0..3, zero hashing)
	pDense := Program{
		NumCols:    4,
		GroupCol:   0,
		MaxGroups:  4,
		Sink:       SinkGroupMultiAgg,
		Nodes:      []Node{ColRef(2), F64ColRef(3)},
		FilterNode: -1,
		ValueNode:  -1,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumI64, ValueNode: 0},
			{Op: AggMinI64, ValueNode: 0},
			{Op: AggMaxI64, ValueNode: 0},
		},
	}
	if _, err := VerifyIR(&pDense); err != nil {
		t.Fatalf("VerifyIR SinkGroupMultiAgg: %v", err)
	}
	inD := EvalInput{
		RowCount: len(keys),
		Cols:     [MaxCols][]int64{0: keys, 1: keys2, 2: qty},
		F64Cols:  [MaxCols][]float64{3: price},
		ColNulls: [MaxCols][]uint64{2: qtyNull},
	}
	for ai := range pDense.Aggs {
		inD.HashAggVals[ai] = make([]int64, 4)
		inD.HashAggCounts[ai] = make([]uint64, 4)
	}
	var resD EvalResult
	if err := EvalInterpreted(&pDense, &inD, &resD); err != nil {
		t.Fatalf("EvalInterpreted dense multiagg: %v", err)
	}
	// Group 1: rows 1(-2), 3(10), 7(8) => count=3, sum=16, min=-2, max=10
	if inD.HashAggCounts[0][1] != 3 || inD.HashAggVals[1][1] != 16 || inD.HashAggVals[2][1] != -2 || inD.HashAggVals[3][1] != 10 {
		t.Fatalf("dense group 1 mismatch: cnt=%d sum=%d min=%d max=%d",
			inD.HashAggCounts[0][1], inD.HashAggVals[1][1], inD.HashAggVals[2][1], inD.HashAggVals[3][1])
	}
	// Ensure CodeCache.Compile handles both cleanly via interpreter fallback in Phase 0
	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()
	cp, err := cache.Compile(&p)
	if err != nil {
		t.Fatalf("CodeCache.Compile SinkHashGroupMultiAgg: %v", err)
	}
	defer cp.Release()
	var buf8 [8]byte
	binary.LittleEndian.PutUint64(buf8[:], uint64(vp.FP))
}
