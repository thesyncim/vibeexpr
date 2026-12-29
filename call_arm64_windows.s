//go:build arm64 && windows && !nojit

#include "textflag.h"

// func callJITCode(codePtr uintptr, args unsafe.Pointer)
TEXT ·callJITCode(SB), NOSPLIT|NOFRAME, $0-16
	MOVD codePtr+0(FP), R16
	MOVD args+8(FP), R0
	JMP (R16)
