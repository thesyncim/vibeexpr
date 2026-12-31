//go:build arm64 && windows && !nojit

#include "funcdata.h"
#include "textflag.h"

// func callJITCode(codePtr uintptr, args unsafe.Pointer)
// Preserves AAPCS64/Go callee-saved GPRs R19..R26 and full 128-bit V8..V15
// so verified JIT kernels may use 18 GPRs and all 32 NEON registers.
TEXT ·callJITCode(SB), NOSPLIT, $224-16
	NO_LOCAL_POINTERS
	STP	(R19, R20), 8(RSP)
	STP	(R21, R22), 24(RSP)
	STP	(R23, R24), 40(RSP)
	STP	(R25, R26), 56(RSP)
	ADD	$80, RSP, R16
	VST1.P	[V8.B16, V9.B16, V10.B16, V11.B16], 64(R16)
	VST1	[V12.B16, V13.B16, V14.B16, V15.B16], (R16)
	MOVD	codePtr+0(FP), R16
	MOVD	args+8(FP), R0
	BL	(R16)
	ADD	$80, RSP, R16
	VLD1.P	64(R16), [V8.B16, V9.B16, V10.B16, V11.B16]
	VLD1	(R16), [V12.B16, V13.B16, V14.B16, V15.B16]
	LDP	8(RSP), (R19, R20)
	LDP	24(RSP), (R21, R22)
	LDP	40(RSP), (R23, R24)
	LDP	56(RSP), (R25, R26)
	RET
