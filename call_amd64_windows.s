//go:build amd64 && windows && !nojit

#include "funcdata.h"
#include "textflag.h"

// func callJITCode(codePtr uintptr, args unsafe.Pointer)
// Preserves Windows x64 callee-saved GPRs (DI, SI, BX, R12, R13, R15) and
// XMM6..XMM15, and restores Go ABIInternal zero register X15 == 0 on return.
TEXT ·callJITCode(SB), NOSPLIT, $208-16
	NO_LOCAL_POINTERS
	MOVQ	DI, 0(SP)
	MOVQ	SI, 8(SP)
	MOVQ	BX, 16(SP)
	MOVQ	R12, 24(SP)
	MOVQ	R13, 32(SP)
	MOVQ	R15, 40(SP)
	MOVOU	X6, 48(SP)
	MOVOU	X7, 64(SP)
	MOVOU	X8, 80(SP)
	MOVOU	X9, 96(SP)
	MOVOU	X10, 112(SP)
	MOVOU	X11, 128(SP)
	MOVOU	X12, 144(SP)
	MOVOU	X13, 160(SP)
	MOVOU	X14, 176(SP)
	MOVOU	X15, 192(SP)
	MOVQ	codePtr+0(FP), R11
	MOVQ	args+8(FP), DI
	CALL	R11
	MOVOU	48(SP), X6
	MOVOU	64(SP), X7
	MOVOU	80(SP), X8
	MOVOU	96(SP), X9
	MOVOU	112(SP), X10
	MOVOU	128(SP), X11
	MOVOU	144(SP), X12
	MOVOU	160(SP), X13
	MOVOU	176(SP), X14
	MOVOU	192(SP), X15
	MOVQ	0(SP), DI
	MOVQ	8(SP), SI
	MOVQ	16(SP), BX
	MOVQ	24(SP), R12
	MOVQ	32(SP), R13
	MOVQ	40(SP), R15
	XORPS	X15, X15
	RET
