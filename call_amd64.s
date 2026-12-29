//go:build amd64 && unix && !nojit

#include "textflag.h"

// func callJITCode(codePtr uintptr, args unsafe.Pointer)
TEXT ·callJITCode(SB), NOSPLIT|NOFRAME, $0-16
	MOVQ codePtr+0(FP), R11
	MOVQ args+8(FP), DI
	JMP R11
