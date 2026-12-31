package exprjit

// emitStrView16Cmp emits a composable OpStrView16Cmp node using ONLY caller-saved
// scratch registers X3..X5 (temporarily saving/restoring null words X6..X7 in
// reserved tail spill slots MaxOps-2 and MaxOps-1, and saving rowTail in MaxOps-3).
// Leaves X0 (argsPtr), X1 (rowIdx), X2 (rowCount), and X8..X15 untouched.
//
// Semantics match evalStrView16Node bit-for-bit:
//   - NULL row -> (0, NULL)
//   - Corrupt OOB arena descriptor -> fail-closed (0, NULL)
//   - Inline strings (Len <= 12) never touch the arena pointer.
//   - Inner arena byte-compare loop ends with the exact 4-instruction pattern
//     verified by both VerifyARM64Code and VerifyARM64HashCode:
//     LDR X4, [X0, #offStrViewTargetLen + t*8]
//     ADD X5, X5, #1
//     CMP X5, X4
//     B.LT innerHead
func (a *a64Asm) emitStrView16Cmp(i int, n Node) error {
	c := uint32(n.Col)
	t := uint32(n.Imm)
	op := StrView16Op(n.Mask)
	if int(c) >= MaxStrViewCols || int(t) >= MaxStrViewCols || op < StrOpEq || op > StrOpIContains {
		return ErrInvalidIR
	}

	colPtrOff := offStrViewColsPtr + c*8
	arenaPtrOff := offStrViewArenaPtr + c*8
	arenaLenOff := offStrViewArenaLen + c*8
	nullsPtrOff := offStrViewNullsPtr + c*8
	tgtPtrOff := offStrViewTargetPtr + t*8
	tgtLenOff := offStrViewTargetLen + t*8
	tgtPfxOff := offStrViewTargetPrefix + t*8
	tgtTailOff := offStrViewTargetTail + t*8

	// SQL 3VL: IS NULL / IS NOT NULL always yield non-NULL 0/1 and never read
	// descriptor, arena, or target (nor touch X6/X7).
	if op == StrOpIsNull || op == StrOpIsNotNull {
		a.ldrOff(a64TmpA, a64Args, nullsPtrOff)
		noNullPtr := a.pos()
		a.cbz(a64TmpA, 0)
		a.lsrImm(a64TmpB, a64Row, 6)
		a.ldrIdx8(a64TmpA, a64TmpA, a64TmpB)
		a.lsrv(a64TmpA, a64TmpA, a64Row)
		a.movZ(a64TmpB, 1, 0)
		a.and(a64TmpA, a64TmpA, a64TmpB)
		if op == StrOpIsNotNull {
			a.eor(a64TmpA, a64TmpA, a64TmpB)
		}
		doneNullCheck := a.pos()
		a.b(0)
		a.patchCBZ(noNullPtr, a64TmpA, a.pos())
		if op == StrOpIsNull {
			a.movZ(a64TmpA, 0, 0)
		} else {
			a.movZ(a64TmpA, 1, 0)
		}
		a.patchB(doneNullCheck, a.pos())
		a.spillStoreNode(i, a64TmpA)
		a.movZ(a64TmpA, 0, 0)
		a.setNull(i, a64TmpA)
		return nil
	}

	const (
		saveNullLoOff = uint32((MaxOps - 2) * 8)
		saveNullHiOff = uint32((MaxOps - 1) * 8)
		saveTailOff   = uint32((MaxOps - 3) * 8)
	)

	// Optional NULL bitmap check before touching X6/X7.
	a.ldrOff(a64TmpA, a64Args, nullsPtrOff)
	noNullPtr := a.pos()
	a.cbz(a64TmpA, 0)
	a.lsrImm(a64TmpB, a64Row, 6)
	a.ldrIdx8(a64TmpA, a64TmpA, a64TmpB)
	a.lsrv(a64TmpA, a64TmpA, a64Row)
	a.movZ(a64TmpB, 1, 0)
	a.and(a64TmpA, a64TmpA, a64TmpB)
	rowIsNull := a.pos()
	a.cbnz(a64TmpA, 0)
	a.patchCBZ(noNullPtr, a64TmpA, a.pos())

	// Save scalar null words X6/X7.
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.strOff(a64NullLo, a64TmpC, saveNullLoOff)
	a.strOff(a64NullHi, a64TmpC, saveNullHiOff)

	// Helper: load row descriptor (X3 = rowLen, X4 = rowPrefix, X5 = rowTail)
	// via 2x 64-bit indexed loads: col[row*2] = (prefix<<32)|len, col[row*2+1] = tail.
	loadDesc := func() {
		a.ldrOff(a64TmpA, a64Args, colPtrOff)
		a.lslImm(a64TmpB, a64Row, 1)
		a.ldrIdx8(a64TmpC, a64TmpA, a64TmpB) // packed (prefix<<32)|len
		a.addImm(a64TmpB, a64TmpB, 1)
		a.ldrIdx8(a64TmpB, a64TmpA, a64TmpB) // tail
		a.orr(a64NullHi, a64XZR, a64TmpB)    // save tail in X7
		a.loadImm64(a64TmpA, 0xFFFFFFFF)
		a.and(a64TmpA, a64TmpC, a64TmpA)  // X3 = rowLen
		a.lsrImm(a64TmpB, a64TmpC, 32)    // X4 = rowPrefix
		a.orr(a64TmpC, a64XZR, a64NullHi) // X5 = rowTail
	}
	loadRowLenInto := func(rd uint32) {
		a.ldrOff(a64TmpC, a64Args, colPtrOff)
		a.lslImm(a64TmpA, a64Row, 1)
		a.ldrIdx8(rd, a64TmpC, a64TmpA)
		a.loadImm64(a64TmpC, 0xFFFFFFFF)
		a.and(rd, rd, a64TmpC)
	}
	// Reload X3=rowLen, X4=rowPrefix, X5=rowTail using only X3..X5 (X6/X7 preserved as arena/tgt ptrs).
	// Stash rowTail in spill[MaxOps-3] before arena loop.
	checkArenaOOB := func(oobJumps *[]int) {
		// Precondition: X3=rowLen, X5=rowTail.
		a.ldrOff(a64TmpB, a64Args, arenaLenOff)
		a.cmp(a64TmpC, a64TmpB)
		*oobJumps = append(*oobJumps, a.pos())
		a.bCond(a64CondHI, 0)
		a.sub(a64TmpB, a64TmpB, a64TmpC)
		a.cmp(a64TmpA, a64TmpB)
		*oobJumps = append(*oobJumps, a.pos())
		a.bCond(a64CondHI, 0)
	}
	setupArenaLoop := func() {
		// Precondition: X5 = rowTail (already bounds-checked).
		// Sets X6 = arenaPtr + rowTail, X7 = targetPtr, X5 = 4 (byteIdx).
		a.ldrOff(a64NullLo, a64Args, arenaPtrOff)
		a.add(a64NullLo, a64NullLo, a64TmpC)
		a.ldrOff(a64NullHi, a64Args, tgtPtrOff)
		a.movZ(a64TmpC, 4, 0)
	}

	var oobJumps []int
	var doneNonNull []int

	emitStoreResultAndDone := func() {
		// Precondition: X3 = match (0 or 1).
		a.ldrOff(a64TmpC, a64Args, offSpill)
		a.strOff(a64TmpA, a64TmpC, uint32(i*8))
		a.ldrOff(a64NullLo, a64TmpC, saveNullLoOff)
		a.ldrOff(a64NullHi, a64TmpC, saveNullHiOff)
		a.movZ(a64TmpA, 0, 0)
		a.setNull(i, a64TmpA)
	}

	loadDesc()
	// Save rowLen in X6 (nullLo), rowPrefix in X4 (tmpB), and rowTail in spill[MaxOps-3] via X5 (tmpC).
	a.orr(a64NullLo, a64XZR, a64TmpA) // X6 = rowLen
	a.orr(a64NullHi, a64XZR, a64TmpC) // X7 = rowTail (temp)
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.strOff(a64NullHi, a64TmpC, saveTailOff)
	a.orr(a64NullHi, a64XZR, a64TmpC) // X7 = spill base

	switch op {
	case StrOpEq, StrOpNe:
		// Check rowLen == targetLen
		a.ldrOff(a64TmpB, a64Args, tgtLenOff)
		a.cmp(a64NullLo, a64TmpB)
		neLen := a.pos()
		a.bCond(a64CondNE, 0)

		// Check rowPrefix == targetPrefix (recomputed from packed word cleanly).
		a.ldrOff(a64TmpA, a64Args, colPtrOff)
		a.lslImm(a64TmpC, a64Row, 1)
		a.ldrIdx8(a64TmpA, a64TmpA, a64TmpC)
		a.lsrImm(a64TmpA, a64TmpA, 32)
		a.ldrOff(a64TmpB, a64Args, tgtPfxOff)
		a.cmp(a64TmpA, a64TmpB)
		nePfx := a.pos()
		a.bCond(a64CondNE, 0)

		// If targetLen <= 4 -> equal.
		a.ldrOff(a64TmpB, a64Args, tgtLenOff)
		a.cmpImm(a64TmpB, 4)
		eqShort := a.pos()
		a.bCond(a64CondLS, 0)

		// If targetLen > 12 -> arena compare.
		a.cmpImm(a64TmpB, StringView16MaxInline)
		goArena := a.pos()
		a.bCond(a64CondHI, 0)

		// Inline tail compare (5 <= targetLen == rowLen <= 12).
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		a.ldrOff(a64TmpB, a64Args, tgtTailOff)
		a.cmp(a64TmpC, a64TmpB)
		if op == StrOpEq {
			a.cset(a64TmpA, a64CondEQ)
		} else {
			a.cset(a64TmpA, a64CondNE)
		}
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		// Arena compare (rowLen == targetLen > 12).
		a.patchBCond(goArena, a64CondHI, a.pos())
		a.orr(a64TmpA, a64XZR, a64NullLo) // X3 = rowLen
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		checkArenaOOB(&oobJumps)
		setupArenaLoop()
		innerHead := a.pos()
		a.ldrbIdx(a64TmpA, a64NullLo, a64TmpC)
		a.ldrbIdx(a64TmpB, a64NullHi, a64TmpC)
		a.cmp(a64TmpA, a64TmpB)
		neByte := a.pos()
		a.bCond(a64CondNE, 0)
		a.ldrOff(a64TmpB, a64Args, tgtLenOff)
		a.addImm(a64TmpC, a64TmpC, 1)
		a.cmp(a64TmpC, a64TmpB)
		a.bCond(a64CondLT, innerHead-a.pos())

		// Equal path.
		a.patchBCond(eqShort, a64CondLS, a.pos())
		if op == StrOpEq {
			a.movZ(a64TmpA, 1, 0)
		} else {
			a.movZ(a64TmpA, 0, 0)
		}
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		// Not-equal path.
		nePos := a.pos()
		a.patchBCond(neLen, a64CondNE, nePos)
		a.patchBCond(nePfx, a64CondNE, nePos)
		a.patchBCond(neByte, a64CondNE, nePos)
		if op == StrOpEq {
			a.movZ(a64TmpA, 0, 0)
		} else {
			a.movZ(a64TmpA, 1, 0)
		}

	case StrOpLt, StrOpLe, StrOpGt, StrOpGe:
		var cond uint32
		switch op {
		case StrOpLt:
			cond = a64CondCC
		case StrOpLe:
			cond = a64CondLS
		case StrOpGt:
			cond = a64CondHI
		case StrOpGe:
			cond = a64CondHS
		}

		// Compare rowPrefix (X4) vs targetPrefix.
		a.ldrOff(a64TmpA, a64Args, tgtPfxOff)
		a.cmp(a64TmpB, a64TmpA)
		pfxEq := a.pos()
		a.bCond(a64CondEQ, 0)
		a.cset(a64TmpA, cond)
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		// Prefix equal.
		a.patchBCond(pfxEq, a64CondEQ, a.pos())
		a.cmpImm(a64NullLo, StringView16MaxInline)
		rowGt12 := a.pos()
		a.bCond(a64CondHI, 0)

		// Row Len <= 12: compare inline Tail against TargetTail (bytes 4..11 BE).
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		a.ldrOff(a64TmpB, a64Args, tgtTailOff)
		a.cmp(a64TmpC, a64TmpB)
		inlineLenTie := a.pos()
		a.bCond(a64CondEQ, 0)
		a.cset(a64TmpA, cond)
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		a.patchBCond(inlineLenTie, a64CondEQ, a.pos())
		a.ldrOff(a64TmpB, a64Args, tgtLenOff)
		a.cmp(a64NullLo, a64TmpB)
		a.cset(a64TmpA, cond)
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		// Row Len > 12 and Prefix == TargetPrefix.
		a.patchBCond(rowGt12, a64CondHI, a.pos())
		a.ldrOff(a64TmpB, a64Args, tgtLenOff)
		a.cmpImm(a64TmpB, 4)
		lenTieNoLoad := a.pos()
		a.bCond(a64CondLS, 0)

		// Overflow-safe arena bounds check.
		a.orr(a64TmpA, a64XZR, a64NullLo)
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		checkArenaOOB(&oobJumps)
		setupArenaLoop()

		innerHead := a.pos()
		// Stop if byteIdx (X5) >= rowLen.
		a.ldrOff(a64TmpA, a64Args, colPtrOff)
		a.lslImm(a64TmpB, a64Row, 1)
		a.ldrIdx8(a64TmpA, a64TmpA, a64TmpB)
		a.loadImm64(a64TmpB, 0xFFFFFFFF)
		a.and(a64TmpA, a64TmpA, a64TmpB) // X3 = rowLen
		a.cmp(a64TmpC, a64TmpA)
		rowEnded := a.pos()
		a.bCond(a64CondHS, 0)

		a.ldrbIdx(a64TmpA, a64NullLo, a64TmpC)
		a.ldrbIdx(a64TmpB, a64NullHi, a64TmpC)
		a.cmp(a64TmpA, a64TmpB)
		byteDiff := a.pos()
		a.bCond(a64CondNE, 0)

		a.ldrOff(a64TmpB, a64Args, tgtLenOff)
		a.addImm(a64TmpC, a64TmpC, 1)
		a.cmp(a64TmpC, a64TmpB)
		a.bCond(a64CondLT, innerHead-a.pos())

		// All compared bytes matched: reload rowLen for length tie-break.
		a.patchBCond(rowEnded, a64CondHS, a.pos())
		loadRowLenInto(a64NullLo)
		a.patchBCond(lenTieNoLoad, a64CondLS, a.pos())
		a.ldrOff(a64TmpB, a64Args, tgtLenOff)
		a.cmp(a64NullLo, a64TmpB)
		a.cset(a64TmpA, cond)
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		a.patchBCond(byteDiff, a64CondNE, a.pos())
		a.cset(a64TmpA, cond)

	case StrOpPrefix:
		a.ldrOff(a64TmpA, a64Args, tgtLenOff)
		a.cmp(a64NullLo, a64TmpA)
		tooShort := a.pos()
		a.bCond(a64CondCC, 0)

		emptyPat := a.pos()
		a.cbz(a64TmpA, 0)

		// Branchless 32-bit BE prefix mask for min(targetLen, 4) bytes.
		a.movZ(a64TmpC, 4, 0)
		a.cmp(a64TmpA, a64TmpC)
		a.csel(a64TmpA, a64TmpA, a64TmpC, a64CondCC)
		a.lslImm(a64TmpA, a64TmpA, 3)
		a.movZ(a64TmpC, 32, 0)
		a.sub(a64TmpA, a64TmpC, a64TmpA) // shift = 32 - min4*8
		a.movZ(a64TmpC, 0xFFFF, 0)
		a.movK(a64TmpC, 0xFFFF, 1)
		a.lslv(a64TmpA, a64TmpC, a64TmpA)
		a.and(a64TmpA, a64TmpA, a64TmpC) // prefixMask
		a.and(a64TmpB, a64TmpB, a64TmpA) // rowPrefix & prefixMask
		a.ldrOff(a64TmpA, a64Args, tgtPfxOff)
		a.cmp(a64TmpB, a64TmpA)
		nePfx := a.pos()
		a.bCond(a64CondNE, 0)

		// Pattern length <= 4: match with zero tail / arena access.
		a.ldrOff(a64TmpA, a64Args, tgtLenOff)
		a.cmpImm(a64TmpA, 4)
		shortPat := a.pos()
		a.bCond(a64CondLS, 0)

		// Inline row (rowLen <= 12).
		a.cmpImm(a64NullLo, StringView16MaxInline)
		goArena := a.pos()
		a.bCond(a64CondHI, 0)

		a.subImm(a64TmpA, a64TmpA, 4)
		a.lslImm(a64TmpA, a64TmpA, 3)
		a.movZ(a64TmpB, 64, 0)
		a.sub(a64TmpA, a64TmpB, a64TmpA)
		a.movN(a64TmpB, 0, 0)
		a.lslv(a64TmpA, a64TmpB, a64TmpA) // tailMask
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		a.and(a64TmpA, a64TmpC, a64TmpA)
		a.ldrOff(a64TmpB, a64Args, tgtTailOff)
		a.cmp(a64TmpA, a64TmpB)
		a.cset(a64TmpA, a64CondEQ)
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		// Arena prefix compare (rowLen > 12, targetLen > 4, rowLen >= targetLen).
		a.patchBCond(goArena, a64CondHI, a.pos())
		a.orr(a64TmpA, a64XZR, a64NullLo)
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		checkArenaOOB(&oobJumps)
		setupArenaLoop()
		innerHead := a.pos()
		a.ldrbIdx(a64TmpA, a64NullLo, a64TmpC)
		a.ldrbIdx(a64TmpB, a64NullHi, a64TmpC)
		a.cmp(a64TmpA, a64TmpB)
		neByte := a.pos()
		a.bCond(a64CondNE, 0)
		a.ldrOff(a64TmpB, a64Args, tgtLenOff)
		a.addImm(a64TmpC, a64TmpC, 1)
		a.cmp(a64TmpC, a64TmpB)
		a.bCond(a64CondLT, innerHead-a.pos())

		a.patchCBZ(emptyPat, a64TmpA, a.pos())
		a.patchBCond(shortPat, a64CondLS, a.pos())
		a.movZ(a64TmpA, 1, 0)
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		missPos := a.pos()
		a.patchBCond(tooShort, a64CondCC, missPos)
		a.patchBCond(nePfx, a64CondNE, missPos)
		a.patchBCond(neByte, a64CondNE, missPos)
		a.movZ(a64TmpA, 0, 0)

	case StrOpIEq:
		a.ldrOff(a64TmpA, a64Args, tgtLenOff)
		a.cmp(a64NullLo, a64TmpA)
		neLen := a.pos()
		a.bCond(a64CondNE, 0)

		emptyEq := a.pos()
		a.cbz(a64TmpA, 0)

		a.cmpImm(a64NullLo, StringView16MaxInline)
		goArena := a.pos()
		a.bCond(a64CondHI, 0)

		// Inline ASCII case-insensitive equality (1 <= rowLen == tgtLen <= 12).
		// X4 = rowPrefix, X6 = rowLen, X7 = spill base.
		a.swarLower64(a64NullLo, a64TmpB, a64TmpA, a64TmpC)
		a.ldrOff(a64TmpA, a64Args, tgtPfxOff)
		a.swarLower64(a64TmpB, a64TmpA, a64NullHi, a64TmpC)
		a.cmp(a64NullLo, a64TmpB)
		nePfx := a.pos()
		a.bCond(a64CondNE, 0)

		a.ldrOff(a64TmpA, a64Args, tgtLenOff)
		a.cmpImm(a64TmpA, 4)
		eqShort := a.pos()
		a.bCond(a64CondLS, 0)

		a.ldrOff(a64NullHi, a64Args, offSpill)
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		a.swarLower64(a64NullLo, a64TmpC, a64TmpA, a64TmpB)
		a.ldrOff(a64TmpA, a64Args, tgtTailOff)
		a.swarLower64(a64TmpC, a64TmpA, a64NullHi, a64TmpB)
		a.cmp(a64NullLo, a64TmpC)
		a.cset(a64TmpA, a64CondEQ)
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		// Arena ASCII case-insensitive equality (rowLen == tgtLen > 12).
		a.patchBCond(goArena, a64CondHI, a.pos())
		a.orr(a64TmpA, a64XZR, a64NullLo)
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		checkArenaOOB(&oobJumps)
		const saveX9Off = uint32((MaxOps - 4) * 8)
		a.ldrOff(a64TmpC, a64Args, offSpill)
		a.strOff(9, a64TmpC, saveX9Off)
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		setupArenaLoop()
		a.movZ(a64TmpC, 0, 0)
		innerHead := a.pos()
		a.ldrbIdx(a64TmpA, a64NullLo, a64TmpC)
		a.ldrbIdx(a64TmpB, a64NullHi, a64TmpC)
		a.asciiLowerByte(a64TmpA, 9)
		a.asciiLowerByte(a64TmpB, 9)
		a.cmp(a64TmpA, a64TmpB)
		neByte := a.pos()
		a.bCond(a64CondNE, 0)
		a.ldrOff(a64TmpB, a64Args, tgtLenOff)
		a.addImm(a64TmpC, a64TmpC, 1)
		a.cmp(a64TmpC, a64TmpB)
		a.bCond(a64CondLT, innerHead-a.pos())

		a.ldrOff(a64TmpC, a64Args, offSpill)
		a.ldrOff(9, a64TmpC, saveX9Off)
		a.patchCBZ(emptyEq, a64TmpA, a.pos())
		a.patchBCond(eqShort, a64CondLS, a.pos())
		a.movZ(a64TmpA, 1, 0)
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		// Byte mismatch inside arena loop needs X9 restored.
		a.patchBCond(neByte, a64CondNE, a.pos())
		a.ldrOff(a64TmpC, a64Args, offSpill)
		a.ldrOff(9, a64TmpC, saveX9Off)
		missPos := a.pos()
		a.patchBCond(neLen, a64CondNE, missPos)
		a.patchBCond(nePfx, a64CondNE, missPos)
		a.movZ(a64TmpA, 0, 0)

	case StrOpIPrefix:
		a.ldrOff(a64TmpA, a64Args, tgtLenOff)
		a.cmp(a64NullLo, a64TmpA)
		tooShort := a.pos()
		a.bCond(a64CondCC, 0)

		emptyPat := a.pos()
		a.cbz(a64TmpA, 0)

		a.cmpImm(a64NullLo, StringView16MaxInline)
		goArena := a.pos()
		a.bCond(a64CondHI, 0)

		// Inline ASCII case-insensitive prefix (rowLen <= 12, 1 <= tgtLen <= rowLen).
		a.swarLower64(a64NullLo, a64TmpB, a64TmpA, a64TmpC)
		a.ldrOff(a64TmpA, a64Args, tgtLenOff)
		a.movZ(a64TmpC, 4, 0)
		a.cmp(a64TmpA, a64TmpC)
		a.csel(a64TmpA, a64TmpA, a64TmpC, a64CondCC)
		a.lslImm(a64TmpA, a64TmpA, 3)
		a.movZ(a64TmpC, 32, 0)
		a.sub(a64TmpA, a64TmpC, a64TmpA)
		a.movZ(a64TmpC, 0xFFFF, 0)
		a.movK(a64TmpC, 0xFFFF, 1)
		a.lslv(a64TmpA, a64TmpC, a64TmpA)
		a.and(a64TmpA, a64TmpA, a64TmpC)
		a.and(a64NullLo, a64NullLo, a64TmpA)
		a.ldrOff(a64TmpA, a64Args, tgtPfxOff)
		a.swarLower64(a64TmpB, a64TmpA, a64NullHi, a64TmpC)
		a.cmp(a64NullLo, a64TmpB)
		nePfx := a.pos()
		a.bCond(a64CondNE, 0)

		a.ldrOff(a64TmpA, a64Args, tgtLenOff)
		a.cmpImm(a64TmpA, 4)
		shortPat := a.pos()
		a.bCond(a64CondLS, 0)

		a.ldrOff(a64NullHi, a64Args, offSpill)
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		a.swarLower64(a64NullLo, a64TmpC, a64TmpA, a64TmpB)
		a.ldrOff(a64TmpA, a64Args, tgtLenOff)
		a.subImm(a64TmpA, a64TmpA, 4)
		a.lslImm(a64TmpA, a64TmpA, 3)
		a.movZ(a64TmpB, 64, 0)
		a.sub(a64TmpA, a64TmpB, a64TmpA)
		a.movN(a64TmpB, 0, 0)
		a.lslv(a64TmpA, a64TmpB, a64TmpA)
		a.and(a64NullLo, a64NullLo, a64TmpA)
		a.ldrOff(a64TmpA, a64Args, tgtTailOff)
		a.swarLower64(a64TmpC, a64TmpA, a64NullHi, a64TmpB)
		a.cmp(a64NullLo, a64TmpC)
		a.cset(a64TmpA, a64CondEQ)
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		// Arena ASCII case-insensitive prefix (rowLen > 12, 1 <= tgtLen <= rowLen).
		a.patchBCond(goArena, a64CondHI, a.pos())
		a.orr(a64TmpA, a64XZR, a64NullLo)
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		checkArenaOOB(&oobJumps)
		const saveX9IPfxOff = uint32((MaxOps - 4) * 8)
		a.ldrOff(a64TmpC, a64Args, offSpill)
		a.strOff(9, a64TmpC, saveX9IPfxOff)
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		setupArenaLoop()
		a.movZ(a64TmpC, 0, 0)
		innerHead := a.pos()
		a.ldrbIdx(a64TmpA, a64NullLo, a64TmpC)
		a.ldrbIdx(a64TmpB, a64NullHi, a64TmpC)
		a.asciiLowerByte(a64TmpA, 9)
		a.asciiLowerByte(a64TmpB, 9)
		a.cmp(a64TmpA, a64TmpB)
		neByte := a.pos()
		a.bCond(a64CondNE, 0)
		a.ldrOff(a64TmpB, a64Args, tgtLenOff)
		a.addImm(a64TmpC, a64TmpC, 1)
		a.cmp(a64TmpC, a64TmpB)
		a.bCond(a64CondLT, innerHead-a.pos())

		a.ldrOff(a64TmpC, a64Args, offSpill)
		a.ldrOff(9, a64TmpC, saveX9IPfxOff)
		a.patchCBZ(emptyPat, a64TmpA, a.pos())
		a.patchBCond(shortPat, a64CondLS, a.pos())
		a.movZ(a64TmpA, 1, 0)
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		a.patchBCond(neByte, a64CondNE, a.pos())
		a.ldrOff(a64TmpC, a64Args, offSpill)
		a.ldrOff(9, a64TmpC, saveX9IPfxOff)
		missPos := a.pos()
		a.patchBCond(tooShort, a64CondCC, missPos)
		a.patchBCond(nePfx, a64CondNE, missPos)
		a.movZ(a64TmpA, 0, 0)

	case StrOpContains, StrOpIContains:
		ci := op == StrOpIContains
		a.ldrOff(a64TmpA, a64Args, tgtLenOff)
		a.cmp(a64NullLo, a64TmpA)
		tooShort := a.pos()
		a.bCond(a64CondCC, 0)

		emptyPat := a.pos()
		a.cbz(a64TmpA, 0)

		a.cmpImm(a64NullLo, StringView16MaxInline)
		goArena := a.pos()
		a.bCond(a64CondHI, 0)

		// Inline zero-loop contains check (rowLen <= 12). Save X9..X15 in spill tail via X5
		// (preserving X8 which may hold MultiAggOutPtr).
		a.ldrOff(a64TmpC, a64Args, offSpill)
		for r := uint32(0); r < 7; r++ {
			a.strOff(9+r, a64TmpC, uint32((MaxOps-4-int(r))*8))
		}
		a.orr(a64TmpA, a64XZR, a64NullLo)         // X3 = rowLen
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff) // X5 = rowTail
		a.ldrOff(9, a64Args, tgtLenOff)
		a.ldrOff(10, a64Args, tgtPfxOff)
		a.ldrOff(11, a64Args, tgtTailOff)
		// rLen=X3, rPrefix=X4, rTail=X5, rTgtLen=X9, rTgtPfx=X10, rTgtTil=X11,
		// rMatch=X6, rTmp=X7, t1=X12, t2=X13, t3=X14, t4=X15.
		a.emitInlineContainsARM64(a64TmpA, a64TmpB, a64TmpC, 9, 10, 11, a64NullLo, a64NullHi, 12, 13, 14, 15, ci)
		a.orr(a64TmpA, a64XZR, a64NullLo)
		a.ldrOff(a64TmpC, a64Args, offSpill)
		for r := uint32(0); r < 7; r++ {
			a.ldrOff(9+r, a64TmpC, uint32((MaxOps-4-int(r))*8))
		}
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		// Arena single flattened loop (rowLen > 12, 1 <= tgtLen <= rowLen).
		a.patchBCond(goArena, a64CondHI, a.pos())
		a.orr(a64TmpA, a64XZR, a64NullLo)
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		checkArenaOOB(&oobJumps)
		// Save X9..X14 in spill tail via X5 BEFORE entering arena loop (X8 preserved).
		a.ldrOff(a64TmpC, a64Args, offSpill)
		for r := uint32(0); r < 6; r++ {
			a.strOff(9+r, a64TmpC, uint32((MaxOps-4-int(r))*8))
		}
		a.ldrOff(a64TmpC, a64NullHi, saveTailOff)
		// Compute maxStart (X11), tgtLen (X12), bound (X4 = (maxStart+1)*tgtLen),
		// step (X5 = 0), pos (X9 = 0), j (X10 = 0), arenaElem (X6), tgtPtr (X7).
		a.ldrOff(12, a64Args, tgtLenOff)
		a.sub(11, a64TmpA, 12) // maxStart = rowLen - tgtLen
		a.addImm(a64TmpA, 11, 1)
		a.ldrOff(a64TmpB, a64Args, tgtLenOff)
		a.mul(a64TmpB, a64TmpA, a64TmpB) // X4 = bound (sets strViewBoundX4Valid!)
		setupArenaLoop()
		a.movZ(a64TmpC, 0, 0) // X5 = step = 0
		a.movZ(9, 0, 0)       // X9 = pos = 0
		a.movZ(10, 0, 0)      // X10 = j = 0

		innerHead := a.pos()
		a.add(a64TmpA, 9, 10)
		a.ldrbIdx(a64TmpA, a64NullLo, a64TmpA) // hb
		a.ldrbIdx(13, a64NullHi, 10)           // nb
		if ci {
			a.asciiLowerByte(a64TmpA, 14)
			a.asciiLowerByte(13, 14)
		}
		a.cmp(a64TmpA, 13)
		byteNe := a.pos()
		a.bCond(a64CondNE, 0)
		a.addImm(10, 10, 1)
		a.cmp(10, 12)
		foundHit := a.pos()
		a.bCond(a64CondEQ, 0)
		toTail := a.pos()
		a.b(0)
		a.patchBCond(byteNe, a64CondNE, a.pos())
		a.movZ(10, 0, 0)
		a.addImm(9, 9, 1)
		a.cmp(9, 11)
		exhausted := a.pos()
		a.bCond(a64CondHI, 0)

		a.patchB(toTail, a.pos())
		a.addImm(a64TmpC, a64TmpC, 1)
		a.cmp(a64TmpC, a64TmpB)
		a.bCond(a64CondLT, innerHead-a.pos())

		a.patchBCond(exhausted, a64CondHI, a.pos())
		a.movZ(a64TmpA, 0, 0)
		afterArena := a.pos()
		a.b(0)

		a.patchBCond(foundHit, a64CondEQ, a.pos())
		a.movZ(a64TmpA, 1, 0)
		a.patchB(afterArena, a.pos())

		a.ldrOff(a64TmpC, a64Args, offSpill)
		for r := uint32(0); r < 6; r++ {
			a.ldrOff(9+r, a64TmpC, uint32((MaxOps-4-int(r))*8))
		}
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		a.patchCBZ(emptyPat, a64TmpA, a.pos())
		a.movZ(a64TmpA, 1, 0)
		doneNonNull = append(doneNonNull, a.pos())
		a.b(0)

		a.patchBCond(tooShort, a64CondCC, a.pos())
		a.movZ(a64TmpA, 0, 0)
	}

	donePos := a.pos()
	for _, bIdx := range doneNonNull {
		a.patchB(bIdx, donePos)
	}
	emitStoreResultAndDone()
	endFromOK := a.pos()
	a.b(0)

	// Fail-closed OOB path: restore X6/X7, store (0, NULL).
	oobPos := a.pos()
	for _, bIdx := range oobJumps {
		a.patchBCond(bIdx, a64CondHI, oobPos)
	}
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.ldrOff(a64NullLo, a64TmpC, saveNullLoOff)
	a.ldrOff(a64NullHi, a64TmpC, saveNullHiOff)
	a.strOff(a64XZR, a64TmpC, uint32(i*8))
	a.movZ(a64TmpA, 1, 0)
	a.setNull(i, a64TmpA)
	endFromOOB := a.pos()
	a.b(0)

	// NULL row path (X6/X7 untouched).
	a.patchCBNZ(rowIsNull, a64TmpA, a.pos())
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.strOff(a64XZR, a64TmpC, uint32(i*8))
	a.movZ(a64TmpA, 1, 0)
	a.setNull(i, a64TmpA)

	finalPos := a.pos()
	a.patchB(endFromOK, finalPos)
	a.patchB(endFromOOB, finalPos)
	return nil
}

// emitStrViewHashProbe emits a composable OpStrViewHashProbe node on ARM64
// using caller-saved scratch X3..X5 and temporarily saving/restoring X6, X7,
// and X9..X13 in tail spill slots (MaxOps-8..MaxOps-1). Leaves X0, X1, X2, X8,
// and X14..X15 untouched.
func (a *a64Asm) emitStrViewHashProbe(i int, n Node) error {
	c := uint32(n.Col)
	t := uint32(n.Imm)
	if i >= MaxOps-9 || int(c) >= MaxStrViewCols || int(t) >= MaxStrProbeTables {
		return ErrInvalidIR
	}

	colPtrOff := offStrViewColsPtr + c*8
	arenaPtrOff := offStrViewArenaPtr + c*8
	arenaLenOff := offStrViewArenaLen + c*8
	nullsPtrOff := offStrViewNullsPtr + c*8

	tblKeysOff := offStrProbeKeysPtr + t*8
	tblArenaOff := offStrProbeArenaPtr + t*8
	tblOccOff := offStrProbeOccPtr + t*8
	tblCapOff := offStrProbeCap + t*8
	tblArenaLenOff := offStrProbeArenaLen + t*8

	const (
		saveNullHiOff = uint32((MaxOps - 1) * 8)
		saveNullLoOff = uint32((MaxOps - 2) * 8)
		saveTailOff   = uint32((MaxOps - 3) * 8)
		saveX9Off     = uint32((MaxOps - 4) * 8)
		saveX10Off    = uint32((MaxOps - 5) * 8)
		saveX11Off    = uint32((MaxOps - 6) * 8)
		saveX12Off    = uint32((MaxOps - 7) * 8)
		saveX13Off    = uint32((MaxOps - 8) * 8)
		saveTail8Off  = uint32((MaxOps - 9) * 8)

		rRowLen  uint32 = 9
		rSlot    uint32 = 10
		rStep    uint32 = 11
		rTblTail uint32 = 12
		rPacked  uint32 = 13
	)

	// Optional NULL bitmap check before saving registers.
	a.ldrOff(a64TmpA, a64Args, nullsPtrOff)
	noNullPtr := a.pos()
	a.cbz(a64TmpA, 0)
	a.lsrImm(a64TmpB, a64Row, 6)
	a.ldrIdx8(a64TmpA, a64TmpA, a64TmpB)
	a.lsrv(a64TmpA, a64TmpA, a64Row)
	a.movZ(a64TmpB, 1, 0)
	a.and(a64TmpA, a64TmpA, a64TmpB)
	rowIsNull := a.pos()
	a.cbnz(a64TmpA, 0)
	a.patchCBZ(noNullPtr, a64TmpA, a.pos())

	// Empty probe table -> non-null false (0) without saving registers.
	a.ldrOff(a64TmpB, a64Args, tblCapOff)
	emptyTab := a.pos()
	a.cbz(a64TmpB, 0)

	// Save X6, X7, X9..X13 in reserved tail spill slots.
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.strOff(a64NullLo, a64TmpC, saveNullLoOff)
	a.strOff(a64NullHi, a64TmpC, saveNullHiOff)
	a.strOff(9, a64TmpC, saveX9Off)
	a.strOff(10, a64TmpC, saveX10Off)
	a.strOff(11, a64TmpC, saveX11Off)
	a.strOff(12, a64TmpC, saveX12Off)
	a.strOff(13, a64TmpC, saveX13Off)

	restoreRegs := func() {
		a.ldrOff(a64TmpC, a64Args, offSpill)
		a.ldrOff(a64NullLo, a64TmpC, saveNullLoOff)
		a.ldrOff(a64NullHi, a64TmpC, saveNullHiOff)
		a.ldrOff(9, a64TmpC, saveX9Off)
		a.ldrOff(10, a64TmpC, saveX10Off)
		a.ldrOff(11, a64TmpC, saveX11Off)
		a.ldrOff(12, a64TmpC, saveX12Off)
		a.ldrOff(13, a64TmpC, saveX13Off)
	}

	// Load row descriptor: rPacked = col[row*2], spill[saveTailOff] = col[row*2+1].
	a.ldrOff(a64TmpA, a64Args, colPtrOff)
	a.lslImm(a64TmpB, a64Row, 1)
	a.ldrIdx8(rPacked, a64TmpA, a64TmpB)
	a.addImm(a64TmpB, a64TmpB, 1)
	a.ldrIdx8(a64TmpA, a64TmpA, a64TmpB)
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.strOff(a64TmpA, a64TmpC, saveTailOff)
	a.loadImm64(a64TmpB, 0xFFFFFFFF)
	a.and(rRowLen, rPacked, a64TmpB)

	// Hash computation matching strViewHash64 bit-for-bit -> X3.
	var oobJumps []int
	a.cmpImm(rRowLen, StringView16MaxInline)
	hashLong := a.pos()
	a.bCond(a64CondHI, 0)

	// Short/inline hash: HashMix64(rPacked ^ HashMix64(rowTail)).
	a.emitSplitMix64Regs(a64TmpA, a64TmpA, a64TmpB, a64TmpC, -1, -1)
	a.eor(a64TmpA, rPacked, a64TmpA)
	a.emitSplitMix64Regs(a64TmpA, a64TmpA, a64TmpB, a64TmpC, -1, -1)
	hashDoneShort := a.pos()
	a.b(0)

	// Long hash (rowLen > 12): check rowArena bounds, load BE64(arena[rowTail+rowLen-8 : rowTail+rowLen]).
	a.patchBCond(hashLong, a64CondHI, a.pos())
	a.ldrOff(a64TmpB, a64Args, arenaLenOff)
	a.cmp(a64TmpA, a64TmpB)
	oobJumps = append(oobJumps, a.pos())
	a.bCond(a64CondHI, 0)
	a.sub(a64TmpB, a64TmpB, a64TmpA)
	a.cmp(rRowLen, a64TmpB)
	oobJumps = append(oobJumps, a.pos())
	a.bCond(a64CondHI, 0)

	// Integer offset = rowTail + rowLen - 8, then PTR = arenaPtr + offset.
	a.add(a64TmpA, a64TmpA, rRowLen)
	a.subImm(a64TmpA, a64TmpA, 8)
	a.ldrOff(a64NullLo, a64Args, arenaPtrOff)
	a.add(a64NullLo, a64NullLo, a64TmpA)
	// Load last 8 bytes in little-endian (1 LDR), save for O(1) collision
	// fast-reject, then REV64 to big-endian for canonical strViewHash64.
	a.ldrOff(a64NullHi, a64NullLo, 0)
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.strOff(a64NullHi, a64TmpC, saveTail8Off)
	a.rev64(a64NullHi, a64NullHi)
	a.emitSplitMix64Regs(a64TmpA, a64NullHi, a64TmpB, a64TmpC, -1, -1)
	a.eor(a64TmpA, rPacked, a64TmpA)
	a.emitSplitMix64Regs(a64TmpA, a64TmpA, a64TmpB, a64TmpC, -1, -1)

	a.patchB(hashDoneShort, a.pos())
	// Initial slot = hash & (cap - 1), step = 0.
	a.ldrOff(a64TmpB, a64Args, tblCapOff)
	a.subImm(a64TmpB, a64TmpB, 1)
	a.and(rSlot, a64TmpA, a64TmpB)
	a.movZ(a64TmpC, 0, 0)

	// Linear probe loop: X5 holds step on entry/back-edge, saved into rStep at probeHead.
	probeHead := a.pos()
	a.orr(rStep, a64XZR, a64TmpC)

	// Check Occupied bit for rSlot.
	a.ldrOff(a64TmpA, a64Args, tblOccOff)
	a.lsrImm(a64TmpB, rSlot, 6)
	a.ldrIdx8(a64TmpA, a64TmpA, a64TmpB)
	a.lsrv(a64TmpA, a64TmpA, rSlot)
	a.movZ(a64TmpB, 1, 0)
	a.and(a64TmpA, a64TmpA, a64TmpB)
	occEmpty := a.pos()
	a.cbz(a64TmpA, 0)

	// Load table key at rSlot*2: X3 = packedLenPfx, rTblTail = tail.
	a.ldrOff(a64TmpA, a64Args, tblKeysOff)
	a.lslImm(a64TmpB, rSlot, 1)
	a.ldrIdx8(a64TmpC, a64TmpA, a64TmpB) // tblPacked
	a.addImm(a64TmpB, a64TmpB, 1)
	a.ldrIdx8(rTblTail, a64TmpA, a64TmpB) // tblTail
	a.cmp(a64TmpC, rPacked)
	var missSlot []int
	missSlot = append(missSlot, a.pos())
	a.bCond(a64CondNE, 0)

	// Inline vs arena key comparison.
	a.cmpImm(rRowLen, StringView16MaxInline)
	cmpLong := a.pos()
	a.bCond(a64CondHI, 0)

	// Inline: tblTail == rowTail.
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.ldrOff(a64TmpA, a64TmpC, saveTailOff)
	a.cmp(rTblTail, a64TmpA)
	var hitJumps []int
	hitJumps = append(hitJumps, a.pos())
	a.bCond(a64CondEQ, 0)
	inlineMiss := a.pos()
	a.b(0)

	// Arena compare (rowLen > 12, rowArena already bounds-checked).
	a.patchBCond(cmpLong, a64CondHI, a.pos())
	a.ldrOff(a64TmpB, a64Args, tblArenaLenOff)
	a.cmp(rTblTail, a64TmpB)
	missSlot = append(missSlot, a.pos())
	a.bCond(a64CondHI, 0)
	a.sub(a64TmpB, a64TmpB, rTblTail)
	a.cmp(rRowLen, a64TmpB)
	missSlot = append(missSlot, a.pos())
	a.bCond(a64CondHI, 0)

	// Fast-reject collisions on last 8 bytes (e.g. UUIDs, URLs, prefixed keys)
	// before scanning the common prefix body.
	a.add(a64TmpA, rTblTail, rRowLen)
	a.subImm(a64TmpA, a64TmpA, 8)
	a.ldrOff(a64NullHi, a64Args, tblArenaOff)
	a.add(a64NullHi, a64NullHi, a64TmpA)
	a.ldrOff(a64TmpA, a64NullHi, 0)
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.ldrOff(a64TmpB, a64TmpC, saveTail8Off)
	a.cmp(a64TmpA, a64TmpB)
	missSlot = append(missSlot, a.pos())
	a.bCond(a64CondNE, 0)

	// Middle-byte compare over [4 .. rRowLen - 9] (prefix [0..3] and tail [L-8..L-1]
	// already verified equal).
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.ldrOff(a64TmpA, a64TmpC, saveTailOff)
	a.ldrOff(a64NullLo, a64Args, arenaPtrOff)
	a.add(a64NullLo, a64NullLo, a64TmpA)
	a.ldrOff(a64NullHi, a64Args, tblArenaOff)
	a.add(a64NullHi, a64NullHi, rTblTail)
	a.movZ(a64TmpC, 4, 0)

	innerHead := a.pos()
	a.subImm(a64TmpA, rRowLen, 8)
	a.cmp(a64TmpC, a64TmpA)
	hitJumps = append(hitJumps, a.pos())
	a.bCond(a64CondHS, 0)
	a.ldrbIdx(a64TmpA, a64NullLo, a64TmpC)
	a.ldrbIdx(a64TmpB, a64NullHi, a64TmpC)
	a.cmp(a64TmpA, a64TmpB)
	missSlot = append(missSlot, a.pos())
	a.bCond(a64CondNE, 0)
	a.ldrOff(a64TmpB, a64Args, arenaLenOff)
	a.addImm(a64TmpC, a64TmpC, 1)
	a.cmp(a64TmpC, a64TmpB)
	a.bCond(a64CondLT, innerHead-a.pos())

	// Exhausted inner loop up to arenaLen (>= rowLen) -> match.
	innerHit := a.pos()
	a.b(0)

	// Next probe slot (exact verifier-recognized bounded probe loop tail).
	probeNextPos := a.pos()
	a.patchB(inlineMiss, probeNextPos)
	for _, br := range missSlot {
		a.patchBCond(br, a.words[br]&15, probeNextPos)
	}
	a.ldrOff(a64TmpB, a64Args, tblCapOff)
	a.subImm(a64TmpA, a64TmpB, 1)
	a.addImm(rSlot, rSlot, 1)
	a.and(rSlot, rSlot, a64TmpA)
	a.orr(a64TmpC, a64XZR, rStep)
	a.addImm(a64TmpC, a64TmpC, 1)
	a.cmp(a64TmpC, a64TmpB)
	a.bCond(a64CondLT, probeHead-a.pos())

	// Miss path (empty slot or full-table exhaustion).
	missPos := a.pos()
	a.patchCBZ(occEmpty, a64TmpA, missPos)
	restoreRegs()
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.strOff(a64XZR, a64TmpC, uint32(i*8))
	a.movZ(a64TmpA, 0, 0)
	a.setNull(i, a64TmpA)
	endMiss := a.pos()
	a.b(0)

	// Hit path.
	hitPos := a.pos()
	a.patchB(innerHit, hitPos)
	for _, br := range hitJumps {
		a.patchBCond(br, a.words[br]&15, hitPos)
	}
	restoreRegs()
	a.movZ(a64TmpA, 1, 0)
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.strOff(a64TmpA, a64TmpC, uint32(i*8))
	a.movZ(a64TmpA, 0, 0)
	a.setNull(i, a64TmpA)
	endHit := a.pos()
	a.b(0)

	// OOB row arena path (fail-closed NULL).
	oobPos := a.pos()
	for _, br := range oobJumps {
		a.patchBCond(br, a64CondHI, oobPos)
	}
	restoreRegs()
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.strOff(a64XZR, a64TmpC, uint32(i*8))
	a.movZ(a64TmpA, 1, 0)
	a.setNull(i, a64TmpA)
	endOOB := a.pos()
	a.b(0)

	// Empty table path (non-null false, registers untouched).
	a.patchCBZ(emptyTab, a64TmpB, a.pos())
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.strOff(a64XZR, a64TmpC, uint32(i*8))
	a.movZ(a64TmpA, 0, 0)
	a.setNull(i, a64TmpA)
	endEmpty := a.pos()
	a.b(0)

	// NULL row path (registers untouched).
	a.patchCBNZ(rowIsNull, a64TmpA, a.pos())
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.strOff(a64XZR, a64TmpC, uint32(i*8))
	a.movZ(a64TmpA, 1, 0)
	a.setNull(i, a64TmpA)

	finalPos := a.pos()
	a.patchB(endMiss, finalPos)
	a.patchB(endHit, finalPos)
	a.patchB(endOOB, finalPos)
	a.patchB(endEmpty, finalPos)
	return nil
}
