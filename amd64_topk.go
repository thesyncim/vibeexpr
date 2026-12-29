package exprjit

// EmitAMD64TopKCutoffFilterI64 emits a statically verified AMD64 AVX2 kernel
// that scans Cols[0] (int64) against the live cutoff in Params[0] and appends
// matching global row indices (RowBase + rowIdx) into OutIndices starting at
// OutCount.
//
// When minMode is false (DESC), rows with Cols[0][r] >= Params[0] pass.
// When minMode is true (ASC), rows with Cols[0][r] <= Params[0] pass.
// Equality is retained so downstream inline heap insertion breaks exact ties
// deterministically by lowest row index.
//
// The 4-wide AVX2 main loop executes VMOVDQU + VPCMPGTQ + VMOVMSKPD and skips
// store/null-check work whenever all 4 lanes fail the live cutoff.
// Nullability of Cols[0] is respected when ColHasNull bit 0 is set.
func EmitAMD64TopKCutoffFilterI64(minMode bool) ([]byte, error) {
	var a x64Asm

	// Register discipline (strictly caller-saved, RDI immutable):
	//   RDI = argsPtr (*batchArgs)
	//   RSI = rowIdx
	//   R8  = rowCount
	//   R9  = trusted pointer base (Cols[0] / ColNulls[0] / OutIndices)
	//   R10 = outCount
	//   R11 = 0xF mask in vector fast path; scratch in slow/tail paths
	//   RAX, RCX, RDX = scratch
	//   YMM0 = loaded values, YMM1 = broadcast cutoff, YMM2 = fail mask

	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)

	a.xorRR(x64RSI, x64RSI)
	a.loadDisp32(x64R10, x64RDI, offOutCount)
	a.loadDisp32(x64RAX, x64RDI, offParams)
	a.vmovqFromGPR(1, x64RAX)
	a.vpbroadcastq(1, 1)

	a.movImm64(x64R11, 4)
	a.cmpRR(x64R8, x64R11)
	skipVec := a.jccRel32(x64CondL)
	a.movImm64(x64R11, 0xF)

	loop4Head := len(a.b)
	// Reload Cols[0] pointer into R9 at loop head so pointer provenance holds
	// across the verified 4x step sequence (which uses R9 as scratch).
	a.loadDisp32(x64R9, x64RDI, offCols)
	a.vmovdquLoadSIB(0, x64R9, x64RSI)
	if minMode {
		// ASC fail condition: val > cutoff
		a.vpcmpgtq(2, 0, 1)
	} else {
		// DESC fail condition: cutoff > val
		a.vpcmpgtq(2, 1, 0)
	}
	a.vmovmskpd(x64RAX, 2)
	a.xorRR(x64RAX, x64R11) // invert 4-bit fail mask -> pass mask
	a.testRR(x64RAX, x64RAX)
	skipSlow := a.jccRel32(x64CondE)

	// Slow path: reached only when at least one of the 4 lanes passed the cutoff.
	for lane := range uint8(4) {
		a.movRR(x64RCX, x64RAX)
		if lane > 0 {
			a.shrImm(x64RCX, lane)
		}
		a.movImm64(x64RDX, 1)
		a.andRR(x64RCX, x64RDX)
		a.testRR(x64RCX, x64RCX)
		skipLane := a.jccRel32(x64CondE)

		a.movRR(x64RCX, x64RSI)
		if lane > 0 {
			a.addImm8(x64RCX, lane)
		}
		// Null check on Cols[0] if ColHasNull bit 0 is set.
		a.loadDisp32(x64RDX, x64RDI, offColHasNull)
		a.movImm64(x64R11, 1)
		a.andRR(x64RDX, x64R11)
		a.testRR(x64RDX, x64RDX)
		noNull := a.jccRel32(x64CondE)

		a.movRR(x64RDX, x64RCX)
		a.shrImm(x64RDX, 6)
		a.loadDisp32(x64R9, x64RDI, offColNulls)
		a.loadIdx8(x64RDX, x64R9, x64RDX)
		a.movRR(x64R11, x64RCX)
		a.shrCL(x64RDX)
		a.movRR(x64RCX, x64R11)
		a.movImm64(x64R11, 1)
		a.andRR(x64RDX, x64R11)
		a.testRR(x64RDX, x64RDX)
		skipNull := a.jccRel32(x64CondNE)

		a.patchRel32(noNull, len(a.b))
		a.loadDisp32(x64RDX, x64RDI, offRowBase)
		a.addRR(x64RDX, x64RCX)
		a.loadDisp32(x64R9, x64RDI, offOutIndices)
		a.storeWIdx4(x64R9, x64R10, x64RDX)
		a.addImm1(x64R10)

		nextLane := len(a.b)
		a.patchRel32(skipLane, nextLane)
		a.patchRel32(skipNull, nextLane)
	}
	a.movImm64(x64R11, 0xF)

	loop4Step := len(a.b)
	a.patchRel32(skipSlow, loop4Step)
	// Exact 4x loop guard recognized by VerifyAMD64Code:
	//   ADD RSI, 4; MOV R9, RSI; ADD R9, 3; CMP R9, R8; JL loop4Head
	a.addImm8(x64RSI, 4)
	a.movRR(x64R9, x64RSI)
	a.addImm8(x64R9, 3)
	a.cmpRR(x64R9, x64R8)
	back4 := a.jccRel32(x64CondL)
	a.patchRel32(back4, loop4Head)

	tailCheck := len(a.b)
	a.patchRel32(skipVec, tailCheck)
	a.cmpRR(x64RSI, x64R8)
	skipTail := a.jccRel32(x64CondGE)

	tailHead := len(a.b)
	a.loadDisp32(x64R9, x64RDI, offCols)
	a.loadIdx8(x64RAX, x64R9, x64RSI)
	a.loadDisp32(x64RCX, x64RDI, offParams)
	a.cmpRR(x64RAX, x64RCX)
	var skipT int
	if minMode {
		skipT = a.jccRel32(x64CondG)
	} else {
		skipT = a.jccRel32(x64CondL)
	}
	a.loadDisp32(x64RDX, x64RDI, offColHasNull)
	a.movImm64(x64R11, 1)
	a.andRR(x64RDX, x64R11)
	a.testRR(x64RDX, x64RDX)
	noNullT := a.jccRel32(x64CondE)

	a.movRR(x64RDX, x64RSI)
	a.shrImm(x64RDX, 6)
	a.loadDisp32(x64R9, x64RDI, offColNulls)
	a.loadIdx8(x64RDX, x64R9, x64RDX)
	a.movRR(x64RCX, x64RSI)
	a.shrCL(x64RDX)
	a.andRR(x64RDX, x64R11)
	a.testRR(x64RDX, x64RDX)
	skipNullT := a.jccRel32(x64CondNE)

	a.patchRel32(noNullT, len(a.b))
	a.loadDisp32(x64RDX, x64RDI, offRowBase)
	a.addRR(x64RDX, x64RSI)
	a.loadDisp32(x64R9, x64RDI, offOutIndices)
	a.storeWIdx4(x64R9, x64R10, x64RDX)
	a.addImm1(x64R10)

	tailStep := len(a.b)
	a.patchRel32(skipT, tailStep)
	a.patchRel32(skipNullT, tailStep)
	// Exact 1x loop guard recognized by VerifyAMD64Code:
	//   ADD RSI, 1; CMP RSI, R8; JL tailHead
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	backT := a.jccRel32(x64CondL)
	a.patchRel32(backT, tailHead)

	done := len(a.b)
	a.patchRel32(skipTail, done)
	a.storeDisp32(x64RDI, x64R10, offOutCount)

	retPC := len(a.b)
	a.patchRel32(earlyRet, retPC)
	a.vzeroupper()
	a.emit(0xC3)

	return a.finalize(VerifyAMD64Code, "amd64_topk_cutoff_i64")
}
