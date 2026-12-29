//go:build arm64 && !nojit && (unix || windows)

package exprjit

import "testing"

func TestPhase0NewARM64EncodingsHardwareParity(t *testing.T) {
	// Test UZP1.4S, UZP2.4S, UMULL.2D, UMLAL.2D, USHL.2D, USHR.2D, CMHI.2D, PRFM PLDL1KEEP
	// on BOTH real ARM64 silicon (via runARM64NativePair) AND arm64_emu_test.go!
	var a a64Asm
	a.ldrOff(a64TmpA, a64Args, offCols)                   // X13 = &Cols[0][0]
	a.ldrOff(a64TmpC, a64Args, offOutI64Ptr)              // X15 = &OutI64[0]
	a.movZ(a64TmpB, 0, 0)                                 // X14 = 0
	a.emit(0xF8A07800 | (a64TmpB << 16) | (a64TmpA << 5)) // PRFM PLDL1KEEP, [X13, X14, LSL #3]
	a.emit(0x3DC00000 | (a64TmpA << 5) | 0)               // LDR Q0, [X13, #0]  (a = [c0, c1])
	a.emit(0x3DC00400 | (a64TmpA << 5) | 1)               // LDR Q1, [X13, #16] (b = [c2, c3])

	// Exact 2-wide mod-2^64 multiply: V0 * V1 -> V6
	a.emit(0x4E801800 | (0 << 16) | (0 << 5) | 2)  // UZP1.4S V2, V0, V0 (lo a)
	a.emit(0x4E805800 | (0 << 16) | (0 << 5) | 3)  // UZP2.4S V3, V0, V0 (hi a)
	a.emit(0x4E801800 | (1 << 16) | (1 << 5) | 4)  // UZP1.4S V4, V1, V1 (lo b)
	a.emit(0x4E805800 | (1 << 16) | (1 << 5) | 5)  // UZP2.4S V5, V1, V1 (hi b)
	a.emit(0x2EA0C000 | (4 << 16) | (2 << 5) | 6)  // UMULL.2D V6, V2, V4 (lo*lo)
	a.emit(0x2EA0C000 | (5 << 16) | (2 << 5) | 7)  // UMULL.2D V7, V2, V5 (lo_a*hi_b)
	a.emit(0x2EA08000 | (4 << 16) | (3 << 5) | 7)  // UMLAL.2D V7, V3, V4 (+hi_a*lo_b)
	a.emit(0x4F405400 | (32 << 16) | (7 << 5) | 7) // SHL.2D V7, V7, #32
	a.emit(0x4EE08400 | (7 << 16) | (6 << 5) | 6)  // ADD.2D V6, V6, V7

	// USHR.2D V16, V0, #13 (immh:immb = 128-13 = 115)
	a.emit(0x6F400400 | ((128 - 13) << 16) | (0 << 5) | 16)
	// USHL.2D V17, V0, V1 (signed shift by low byte of each lane)
	a.emit(0x6EE04400 | (1 << 16) | (0 << 5) | 17)
	// CMHI.2D V18, V0, V1
	a.emit(0x6EE03400 | (1 << 16) | (0 << 5) | 18)

	// Store V6 -> [X15+0], V16 -> [X15+16], V17 -> [X15+32], V18 -> [X15+48]
	a.emit(0x3D800000 | (0 << 10) | (a64TmpC << 5) | 6)
	a.emit(0x3D800000 | (1 << 10) | (a64TmpC << 5) | 16)
	a.emit(0x3D800000 | (2 << 10) | (a64TmpC << 5) | 17)
	a.emit(0x3D800000 | (3 << 10) | (a64TmpC << 5) | 18)
	a.emit(a64RET)

	if err := VerifyARM64Code(a.words); err != nil {
		t.Fatalf("VerifyARM64Code rejected new ARM64 encodings: %v", err)
	}

	raw := make([]byte, len(a.words)*4)
	for i, w := range a.words {
		raw[i*4] = byte(w)
		raw[i*4+1] = byte(w >> 8)
		raw[i*4+2] = byte(w >> 16)
		raw[i*4+3] = byte(w >> 24)
	}
	c0 := []int64{
		int64(0x12345678_9ABCDEF1),
		-98765432101234567,
		int64(0x00000002_00000005), // lane 0 shift=+5
		-7,                         // lane 1 shift=-7 (unsigned right shift!)
		0, 0, 0, 0,
	}
	outHW := make([]int64, 8)
	outEmu := make([]int64, 8)

	p := &Program{NumCols: 1, Nodes: []Node{ColRef(0)}, FilterNode: -1, ValueNode: 0, Sink: SinkProjectI64}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatal(err)
	}
	inEmu := EvalInput{RowCount: 8, Cols: [MaxCols][]int64{0: c0}, OutI64: outEmu}
	var resEmu EvalResult
	m := newARM64EmuMem(p, &inEmu, &resEmu)
	if err := runARM64EmuMem(a.words, m); err != nil {
		t.Fatalf("runARM64EmuMem failed: %v", err)
	}

	inHW := EvalInput{RowCount: 8, Cols: [MaxCols][]int64{0: c0}, OutI64: outHW}
	var resHW EvalResult
	if err := runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
		if err := eval(&inHW, &resHW); err != nil {
			t.Fatalf("native eval failed: %v", err)
		}
	}); err != nil {
		t.Fatalf("runARM64NativePair failed: %v", err)
	}

	for i := range 8 {
		if outHW[i] != outEmu[i] {
			t.Fatalf("lane/op %d HW vs Emu mismatch: HW=%#x Emu=%#x", i, uint64(outHW[i]), uint64(outEmu[i]))
		}
	}
	wantMul0 := int64(uint64(c0[0]) * uint64(c0[2]))
	wantMul1 := int64(uint64(c0[1]) * uint64(c0[3]))
	if outHW[0] != wantMul0 || outHW[1] != wantMul1 {
		t.Fatalf("UMULL/UMLAL 64-bit mul mismatch: got=(%#x,%#x) want=(%#x,%#x)", uint64(outHW[0]), uint64(outHW[1]), uint64(wantMul0), uint64(wantMul1))
	}
	if uint64(outHW[2]) != uint64(c0[0])>>13 || uint64(outHW[3]) != uint64(c0[1])>>13 {
		t.Fatalf("USHR.2D mismatch: got=(%#x,%#x)", uint64(outHW[2]), uint64(outHW[3]))
	}
	if uint64(outHW[4]) != uint64(c0[0])<<5 || uint64(outHW[5]) != uint64(c0[1])>>7 {
		t.Fatalf("USHL.2D mismatch: got=(%#x,%#x)", uint64(outHW[4]), uint64(outHW[5]))
	}
	if uint64(outHW[6]) != ^uint64(0) || uint64(outHW[7]) != 0 {
		t.Fatalf("CMHI.2D mismatch: got=(%#x,%#x)", uint64(outHW[6]), uint64(outHW[7]))
	}
}
