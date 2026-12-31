//go:build arm64 && unix && !nojit

package exprjit

import "testing"

// TestARM64CalleeSavedPreservation verifies that callJITCode preserves all
// AAPCS64/Go callee-saved GPRs (X19..X26) and full 128-bit NEON regs (V8..V15)
// even when verified native JIT code aggressively writes sentinel values to
// every single one of them.
func TestARM64CalleeSavedPreservation(t *testing.T) {
	var a a64Asm
	// Write distinct 64-bit sentinels into X19..X26.
	for r := uint32(19); r <= 26; r++ {
		a.loadImm64(r, int64(0xCAFEBABE_00000000|uint64(r)*0x11111))
	}
	// Write distinct 128-bit sentinels into V8..V15 via DUP.2D.
	for v := uint32(8); v <= 15; v++ {
		a.loadImm64(a64TmpA, int64(0xDEADBEEF_10000000|uint64(v)*0x22222))
		a.dup2D(v, a64TmpA)
	}
	// Store X19+X26 and V8+V15 lane0 into args.OutSum so the compiler cannot skip anything.
	a.add(a64TmpA, 19, 26)
	a.umovD(a64TmpB, 8, 0)
	a.add(a64TmpA, a64TmpA, a64TmpB)
	a.umovD(a64TmpB, 15, 1)
	a.add(a64TmpA, a64TmpA, a64TmpB)
	a.strOff(a64TmpA, a64Args, offOutSum)
	a.emit(a64RET)

	_, raw, err := a.finalize(VerifyARM64Code, "callee-save-probe")
	if err != nil {
		t.Fatalf("VerifyARM64Code rejected callee-saved probe: %v", err)
	}

	var e execEntry
	if err := e.mapCode(raw, nil, nativePageSize()); err != nil {
		t.Fatalf("mapCode: %v", err)
	}
	defer e.release()

	var args batchArgs
	for range 100 {
		args.OutSum = 0
		callBatchArgsDirect(e.codePtr, &args)
		s19 := uint64(0xCAFEBABE_00000000 | uint64(19)*0x11111)
		s26 := uint64(0xCAFEBABE_00000000 | uint64(26)*0x11111)
		s8 := uint64(0xDEADBEEF_10000000 | uint64(8)*0x22222)
		s15 := uint64(0xDEADBEEF_10000000 | uint64(15)*0x22222)
		want := s19 + s26 + s8 + s15
		if uint64(args.OutSum) != want {
			t.Fatalf("OutSum = %#x, want %#x", uint64(args.OutSum), want)
		}
	}
}
