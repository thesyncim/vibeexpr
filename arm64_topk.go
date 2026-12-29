package exprjit

// EmitARM64TopKCutoffFilterI64 emits a statically verified ARM64 NEON kernel
// that scans Cols[0] (int64) against the live cutoff in Params[0] and appends
// matching global row indices (RowBase + rowIdx) into OutIndices starting at
// OutCount.
//
// When minMode is false (DESC), rows with Cols[0][r] >= Params[0] pass.
// When minMode is true (ASC), rows with Cols[0][r] <= Params[0] pass.
// Equality is retained so downstream inline heap insertion breaks exact ties
// deterministically by lowest row index.
//
// The 4-row unrolled NEON main loop executes 2x LDR Q + 2x CMGE.2D + ORR.16B
// and skips store/null-check work whenever all 4 lanes fail the live cutoff.
// Nullability of Cols[0] is respected when ColHasNull bit 0 is set.
func EmitARM64TopKCutoffFilterI64(minMode bool) ([]uint32, []byte, error) {
	var a a64Asm

	const (
		rRowBase   uint32 = 9
		rColPtr    uint32 = 10
		rOutIdxPtr uint32 = 11
		rOutCount  uint32 = 12
		rCutoff    uint32 = 13
		rHasNull   uint32 = 14
		rNullPtr   uint32 = 15

		vVals0  uint32 = 0
		vVals1  uint32 = 1
		vMask0  uint32 = 2
		vMask1  uint32 = 3
		vCutoff uint32 = 4
		vAny    uint32 = 5
	)

	// Prologue (pc=2 sets X1=0, satisfying VerifyARM64Code's pc<=4 rule).
	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.movZ(a64Row, 0, 0)

	a.ldrOff(rRowBase, a64Args, offRowBase)
	a.ldrOff(rColPtr, a64Args, offCols)
	a.ldrOff(rOutIdxPtr, a64Args, offOutIndices)
	a.ldrOff(rOutCount, a64Args, offOutCount)
	a.ldrOff(rCutoff, a64Args, offParams)
	a.ldrOff(rHasNull, a64Args, offColHasNull)
	a.ubfx1(rHasNull, rHasNull, 0)
	// Load ColNulls[0] unconditionally so abstract pointer-provenance holds on all paths.
	a.ldrOff(rNullPtr, a64Args, offColNulls)

	a.dup2D(vCutoff, rCutoff)

	// Skip the 4-row NEON loop when RowCount < 4.
	a.cmpImm(a64Count, 4)
	skipVec := a.pos()
	a.bCond(a64CondLT, 0)

	loop4Head := a.pos()
	a.addLSL(a64TmpA, rColPtr, a64Row, 3)
	a.ldrQOff(vVals0, a64TmpA, 0)
	a.ldrQOff(vVals1, a64TmpA, 16)
	if minMode {
		// ASC: val <= cutoff  <=>  cutoff >= val
		a.neonCmge2D(vMask0, vCutoff, vVals0)
		a.neonCmge2D(vMask1, vCutoff, vVals1)
	} else {
		// DESC: val >= cutoff
		a.neonCmge2D(vMask0, vVals0, vCutoff)
		a.neonCmge2D(vMask1, vVals1, vCutoff)
	}
	a.neonOrr16B(vAny, vMask0, vMask1)
	a.umovD(a64TmpA, vAny, 0)
	a.umovD(a64TmpB, vAny, 1)
	a.orr(a64TmpA, a64TmpA, a64TmpB)
	skipSlow := a.pos()
	a.cbz(a64TmpA, 0)

	// Slow path: reached only when at least one of the 4 lanes passed the cutoff.
	for lane := range uint32(4) {
		vMask := vMask0
		if lane >= 2 {
			vMask = vMask1
		}
		a.umovD(a64TmpA, vMask, lane&1)
		skipLane := a.pos()
		a.cbz(a64TmpA, 0)

		if lane == 0 {
			a.orr(a64TmpB, a64XZR, a64Row)
		} else {
			a.addImm(a64TmpB, a64Row, lane)
		}
		noNull := a.pos()
		a.cbz(rHasNull, 0)
		a.lsrImm(a64TmpC, a64TmpB, 6)
		a.ldrIdx8(a64TmpC, rNullPtr, a64TmpC)
		a.lsrv(a64TmpC, a64TmpC, a64TmpB)
		a.ubfx1(a64TmpC, a64TmpC, 0)
		skipNull := a.pos()
		a.cbnz(a64TmpC, 0)

		emitLane := a.pos()
		a.patchCBZ(noNull, rHasNull, emitLane)
		a.add(a64TmpA, rRowBase, a64TmpB)
		a.strWIdx4(a64TmpA, rOutIdxPtr, rOutCount)
		a.addImm(rOutCount, rOutCount, 1)

		nextLane := a.pos()
		a.patchCBZ(skipLane, a64TmpA, nextLane)
		a.patchCBNZ(skipNull, a64TmpC, nextLane)
	}

	loop4Step := a.pos()
	a.patchCBZ(skipSlow, a64TmpA, loop4Step)
	// Exact unrolled loop guard recognized by VerifyARM64Code:
	//   ADD X1, X1, #4; ADD X3, X1, #3; CMP X3, X2; B.LT loop4Head
	a.addImm(a64Row, a64Row, 4)
	a.addImm(a64TmpA, a64Row, 3)
	a.cmp(a64TmpA, a64Count)
	a.bCond(a64CondLT, loop4Head-a.pos())

	tailCheck := a.pos()
	a.patchBCond(skipVec, a64CondLT, tailCheck)
	a.cmp(a64Row, a64Count)
	skipTail := a.pos()
	a.bCond(a64CondGE, 0)

	tailHead := a.pos()
	a.ldrIdx8(a64TmpA, rColPtr, a64Row)
	a.cmp(a64TmpA, rCutoff)
	skipT := a.pos()
	if minMode {
		a.bCond(a64CondGT, 0)
	} else {
		a.bCond(a64CondLT, 0)
	}
	noNullT := a.pos()
	a.cbz(rHasNull, 0)
	a.lsrImm(a64TmpC, a64Row, 6)
	a.ldrIdx8(a64TmpC, rNullPtr, a64TmpC)
	a.lsrv(a64TmpC, a64TmpC, a64Row)
	a.ubfx1(a64TmpC, a64TmpC, 0)
	skipNullT := a.pos()
	a.cbnz(a64TmpC, 0)

	tailEmit := a.pos()
	a.patchCBZ(noNullT, rHasNull, tailEmit)
	a.add(a64TmpA, rRowBase, a64Row)
	a.strWIdx4(a64TmpA, rOutIdxPtr, rOutCount)
	a.addImm(rOutCount, rOutCount, 1)

	tailStep := a.pos()
	if minMode {
		a.patchBCond(skipT, a64CondGT, tailStep)
	} else {
		a.patchBCond(skipT, a64CondLT, tailStep)
	}
	a.patchCBNZ(skipNullT, a64TmpC, tailStep)
	// Exact scalar loop guard recognized by VerifyARM64Code:
	//   ADD X1, X1, #1; CMP X1, X2; B.LT tailHead
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, tailHead-a.pos())

	done := a.pos()
	a.patchBCond(skipTail, a64CondGE, done)
	a.strOff(rOutCount, a64Args, offOutCount)

	retPC := a.pos()
	a.patchCBZ(earlyRet, a64Count, retPC)
	a.emit(a64RET)

	return a.finalize(VerifyARM64Code, "arm64_topk_cutoff_i64")
}
