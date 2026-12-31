//go:build amd64 && unix && !nojit

#include "funcdata.h"
#include "textflag.h"

// func callJITCode(codePtr uintptr, args unsafe.Pointer)
// Preserves System V / Go callee-saved GPRs BX, R12, R13, R15 and restores
// Go ABIInternal zero register X15 == 0 on return.
// Forbidden in JIT code: RSP(4), RBP(5), R14(g).
TEXT ·callJITCode(SB), NOSPLIT, $32-16
	NO_LOCAL_POINTERS
	MOVQ	BX, 0(SP)
	MOVQ	R12, 8(SP)
	MOVQ	R13, 16(SP)
	MOVQ	R15, 24(SP)
	MOVQ	codePtr+0(FP), R11
	MOVQ	args+8(FP), DI
	CALL	R11
	MOVQ	0(SP), BX
	MOVQ	8(SP), R12
	MOVQ	16(SP), R13
	MOVQ	24(SP), R15
	XORPS	X15, X15
	RET
