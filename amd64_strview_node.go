package exprjit

// emitStrView16Cmp emits a composable OpStrView16Cmp node on AMD64 using only
// caller-saved GPRs {RAX, RCX, RDX, R9, R10, R11}, temporarily saving/restoring
// scalar null words R10/R11 in args.Spill[MaxOps-2..MaxOps-1].
// Leaves RDI (argsPtr), RSI (rowIdx), and R8 (rowCount) untouched.
//
// Semantics match evalStrView16Node bit-for-bit:
//   - NULL row -> (0, NULL)
//   - Corrupt OOB arena descriptor -> fail-closed (0, NULL)
//   - Inline strings (Len <= 12) never touch the arena pointer.
//   - Inner arena byte-compare loop ends with the exact verifier-recognized pattern:
//     MOV RDX, [RDI + offStrViewTargetLen + t*8]
//     ADD R10, 1
//     CMP R10, RDX
//     JB innerHead
func (a *x64Asm) emitStrView16Cmp(i int, n Node) error {
	c := uint32(n.Col)
	t := uint32(n.Imm)
	op := StrView16Op(n.Mask)
	if int(c) >= MaxStrViewCols || int(t) >= MaxStrViewCols || op < StrOpEq || op > StrOpIContains {
		return ErrInvalidIR
	}

	colPtrOff := uint32(offStrViewColsPtr) + c*8
	arenaPtrOff := uint32(offStrViewArenaPtr) + c*8
	arenaLenOff := uint32(offStrViewArenaLen) + c*8
	nullsPtrOff := uint32(offStrViewNullsPtr) + c*8
	tgtPtrOff := uint32(offStrViewTargetPtr) + t*8
	tgtLenOff := uint32(offStrViewTargetLen) + t*8
	tgtPfxOff := uint32(offStrViewTargetPrefix) + t*8
	tgtTailOff := uint32(offStrViewTargetTail) + t*8

	// SQL 3VL: IS NULL / IS NOT NULL always yield non-NULL 0/1 and never read
	// descriptor, arena, or target (nor touch R10/R11).
	if op == StrOpIsNull || op == StrOpIsNotNull {
		a.loadDisp32(x64R9, x64RDI, nullsPtrOff)
		a.testRR(x64R9, x64R9)
		noNullPtr := a.jccRel32(x64CondE)
		a.movRR(x64RCX, x64RSI)
		a.shrImm(x64RCX, 6)
		a.loadIdx8(x64RAX, x64R9, x64RCX)
		a.movRR(x64RCX, x64RSI)
		a.shrCL(x64RAX)
		a.movImm64(x64RDX, 1)
		a.andRR(x64RAX, x64RDX)
		if op == StrOpIsNotNull {
			a.xorRR(x64RAX, x64RDX)
		}
		doneNullCheck := a.jmpRel32()
		a.patchRel32(noNullPtr, len(a.b))
		if op == StrOpIsNull {
			a.xorRR(x64RAX, x64RAX)
		} else {
			a.movImm64(x64RAX, 1)
		}
		a.patchRel32(doneNullCheck, len(a.b))
		a.storeNode(i, x64RAX)
		return nil
	}

	const (
		saveNullLoOff = uint32((MaxOps - 2) * 8)
		saveNullHiOff = uint32((MaxOps - 1) * 8)
		saveTailOff   = uint32((MaxOps - 3) * 8)
	)

	// Optional NULL bitmap check before touching R10/R11.
	a.loadDisp32(x64R9, x64RDI, nullsPtrOff)
	a.testRR(x64R9, x64R9)
	noNullPtr := a.jccRel32(x64CondE)
	a.movRR(x64RCX, x64RSI)
	a.shrImm(x64RCX, 6)
	a.loadIdx8(x64RAX, x64R9, x64RCX)
	a.movRR(x64RCX, x64RSI)
	a.shrCL(x64RAX)
	a.movImm64(x64RDX, 1)
	a.andRR(x64RAX, x64RDX)
	a.testRR(x64RAX, x64RAX)
	rowIsNull := a.jccRel32(x64CondNE)
	a.patchRel32(noNullPtr, len(a.b))

	// Save scalar null words R10/R11.
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.storeDisp32(x64R9, x64R10, saveNullLoOff)
	a.storeDisp32(x64R9, x64R11, saveNullHiOff)

	// Load row descriptor using 2x 64-bit indexed loads:
	//   packed = col[row*2]   -> R10 = rowLen, R11 = rowPrefix
	//   tail   = col[row*2+1] -> Spill[MaxOps-3]
	a.loadDisp32(x64R9, x64RDI, colPtrOff)
	a.movRR(x64RCX, x64RSI)
	a.shlImm(x64RCX, 1)
	a.loadIdx8(x64RAX, x64R9, x64RCX)
	a.addImm1(x64RCX)
	a.loadIdx8(x64RDX, x64R9, x64RCX)
	a.movImm64(x64R10, 0xFFFFFFFF)
	a.andRR(x64R10, x64RAX) // R10 = rowLen
	a.movRR(x64R11, x64RAX)
	a.shrImm(x64R11, 32) // R11 = rowPrefix
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.storeDisp32(x64R9, x64RDX, saveTailOff)

	var oobJumps []int
	var doneNonNull []int

	// Check arena bounds for (rowTail in Spill[MaxOps-3], rowLen in R10).
	// Wait: after this check, R10 is repurposed as byteIdx=4 for the arena loop!
	checkArenaOOB := func() {
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64RCX, x64R9, saveTailOff) // RCX = rowTail
		a.loadDisp32(x64RAX, x64RDI, arenaLenOff)
		a.cmpRR(x64RCX, x64RAX)
		oobJumps = append(oobJumps, a.jccRel32(x64CondA))
		a.subRR(x64RAX, x64RCX) // arenaLen - rowTail
		a.cmpRR(x64R10, x64RAX)
		oobJumps = append(oobJumps, a.jccRel32(x64CondA))
	}

	// Emit one byte comparison inside inner loop at byteIdx = R10.
	// Reloads R9 freshly from args before each dereference so pointer provenance is trivial.
	emitArenaByteCmp := func() {
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64RCX, x64R9, saveTailOff)
		a.loadDisp32(x64R9, x64RDI, arenaPtrOff)
		a.addRR(x64R9, x64RCX)
		a.loadZXByteSIB(x64RAX, x64R9, x64R10)
		a.loadDisp32(x64R9, x64RDI, tgtPtrOff)
		a.loadZXByteSIB(x64RCX, x64R9, x64R10)
		a.cmpRR(x64RAX, x64RCX)
	}

	emitReloadRowLen := func(dst uint8) {
		a.loadDisp32(x64R9, x64RDI, colPtrOff)
		a.movRR(x64RCX, x64RSI)
		a.shlImm(x64RCX, 1)
		a.loadIdx8(dst, x64R9, x64RCX)
		a.movImm64(x64RCX, 0xFFFFFFFF)
		a.andRR(dst, x64RCX)
	}

	// Notice: no CMP imm8 or SUB imm8 so both VerifyAMD64Code and VerifyAMD64HashCode accept it.
	switch op {
	case StrOpEq, StrOpNe:
		a.loadDisp32(x64RAX, x64RDI, tgtLenOff)
		a.cmpRR(x64R10, x64RAX)
		neLen := a.jccRel32(x64CondNE)

		a.loadDisp32(x64RCX, x64RDI, tgtPfxOff)
		a.cmpRR(x64R11, x64RCX)
		nePfx := a.jccRel32(x64CondNE)

		a.movImm64(x64RCX, 4)
		a.cmpRR(x64RAX, x64RCX)
		eqShort := a.jccRel32(x64CondBE)

		a.movImm64(x64RCX, StringView16MaxInline)
		a.cmpRR(x64RAX, x64RCX)
		goArena := a.jccRel32(x64CondA)

		// Inline tail compare (5 <= targetLen == rowLen <= 12).
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64RAX, x64R9, saveTailOff)
		a.loadDisp32(x64RCX, x64RDI, tgtTailOff)
		a.cmpRR(x64RAX, x64RCX)
		if op == StrOpEq {
			a.setCC(x64CondE, x64RAX)
		} else {
			a.setCC(x64CondNE, x64RAX)
		}
		doneNonNull = append(doneNonNull, a.jmpRel32())

		// Arena compare (rowLen == targetLen > 12).
		a.patchRel32(goArena, len(a.b))
		checkArenaOOB()
		a.movImm64(x64R10, 4)
		innerHead := len(a.b)
		emitArenaByteCmp()
		neByte := a.jccRel32(x64CondNE)
		a.loadDisp32(x64RDX, x64RDI, tgtLenOff)
		a.addImm1(x64R10)
		a.cmpRR(x64R10, x64RDX)
		backInner := a.jccRel32(x64CondB)
		a.patchRel32(backInner, innerHead)

		a.patchRel32(eqShort, len(a.b))
		if op == StrOpEq {
			a.movImm64(x64RAX, 1)
		} else {
			a.xorRR(x64RAX, x64RAX)
		}
		doneNonNull = append(doneNonNull, a.jmpRel32())

		missPos := len(a.b)
		a.patchRel32(neLen, missPos)
		a.patchRel32(nePfx, missPos)
		a.patchRel32(neByte, missPos)
		if op == StrOpEq {
			a.xorRR(x64RAX, x64RAX)
		} else {
			a.movImm64(x64RAX, 1)
		}

	case StrOpLt, StrOpLe, StrOpGt, StrOpGe:
		var cond uint8
		switch op {
		case StrOpLt:
			cond = x64CondB
		case StrOpLe:
			cond = x64CondBE
		case StrOpGt:
			cond = x64CondA
		case StrOpGe:
			cond = x64CondAE
		}

		// Prefix mismatch resolves immediately.
		a.loadDisp32(x64RAX, x64RDI, tgtPfxOff)
		a.cmpRR(x64R11, x64RAX)
		pfxEq := a.jccRel32(x64CondE)
		a.setCC(cond, x64RAX)
		doneNonNull = append(doneNonNull, a.jmpRel32())

		a.patchRel32(pfxEq, len(a.b))
		a.movImm64(x64RCX, StringView16MaxInline)
		a.cmpRR(x64R10, x64RCX)
		rowGt12 := a.jccRel32(x64CondA)

		// Inline row (rowLen <= 12).
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64RAX, x64R9, saveTailOff)
		a.loadDisp32(x64RCX, x64RDI, tgtTailOff)
		a.cmpRR(x64RAX, x64RCX)
		inlineLenTie := a.jccRel32(x64CondE)
		a.setCC(cond, x64RAX)
		doneNonNull = append(doneNonNull, a.jmpRel32())

		a.patchRel32(inlineLenTie, len(a.b))
		a.loadDisp32(x64RCX, x64RDI, tgtLenOff)
		a.cmpRR(x64R10, x64RCX)
		a.setCC(cond, x64RAX)
		doneNonNull = append(doneNonNull, a.jmpRel32())

		// Arena row (rowLen > 12, prefix equal).
		a.patchRel32(rowGt12, len(a.b))
		a.loadDisp32(x64RCX, x64RDI, tgtLenOff)
		a.movImm64(x64RAX, 4)
		a.cmpRR(x64RCX, x64RAX)
		lenTieNoLoad := a.jccRel32(x64CondBE)

		checkArenaOOB()
		a.movImm64(x64R10, 4)
		innerHead := len(a.b)
		emitReloadRowLen(x64RAX)
		a.cmpRR(x64R10, x64RAX)
		rowEnded := a.jccRel32(x64CondAE)
		emitArenaByteCmp()
		byteDiff := a.jccRel32(x64CondNE)
		a.loadDisp32(x64RDX, x64RDI, tgtLenOff)
		a.addImm1(x64R10)
		a.cmpRR(x64R10, x64RDX)
		backInner := a.jccRel32(x64CondB)
		a.patchRel32(backInner, innerHead)

		a.patchRel32(rowEnded, len(a.b))
		emitReloadRowLen(x64R10)
		a.patchRel32(lenTieNoLoad, len(a.b))
		a.loadDisp32(x64RCX, x64RDI, tgtLenOff)
		a.cmpRR(x64R10, x64RCX)
		a.setCC(cond, x64RAX)
		doneNonNull = append(doneNonNull, a.jmpRel32())

		a.patchRel32(byteDiff, len(a.b))
		a.setCC(cond, x64RAX)

	case StrOpPrefix:
		a.loadDisp32(x64RAX, x64RDI, tgtLenOff)
		a.cmpRR(x64R10, x64RAX)
		tooShort := a.jccRel32(x64CondB)

		a.testRR(x64RAX, x64RAX)
		emptyPat := a.jccRel32(x64CondE)

		// Branchless 32-bit BE prefix mask for min(targetLen, 4) bytes.
		a.movImm64(x64RDX, 4)
		a.cmpRR(x64RAX, x64RDX)
		a.cmovCC(x64CondB, x64RDX, x64RAX)
		a.shlImm(x64RDX, 3)
		a.movImm64(x64RCX, 32)
		a.subRR(x64RCX, x64RDX)
		a.movImm64(x64RDX, 0xFFFFFFFF)
		a.shlCL(x64RDX)
		a.movImm64(x64RCX, 0xFFFFFFFF)
		a.andRR(x64RDX, x64RCX)
		a.andRR(x64RDX, x64R11)
		a.loadDisp32(x64RCX, x64RDI, tgtPfxOff)
		a.cmpRR(x64RDX, x64RCX)
		nePfx := a.jccRel32(x64CondNE)

		// Pattern length <= 4: match with zero tail / arena access.
		a.movImm64(x64RCX, 4)
		a.cmpRR(x64RAX, x64RCX)
		shortPat := a.jccRel32(x64CondBE)

		// Inline row (rowLen <= 12).
		a.movImm64(x64RCX, StringView16MaxInline)
		a.cmpRR(x64R10, x64RCX)
		goArena := a.jccRel32(x64CondA)

		a.movImm64(x64RCX, 4)
		a.subRR(x64RAX, x64RCX)
		a.shlImm(x64RAX, 3)
		a.movImm64(x64RCX, 64)
		a.subRR(x64RCX, x64RAX)
		a.movImm64(x64RDX, -1)
		a.shlCL(x64RDX)
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64RAX, x64R9, saveTailOff)
		a.andRR(x64RDX, x64RAX)
		a.loadDisp32(x64RCX, x64RDI, tgtTailOff)
		a.cmpRR(x64RDX, x64RCX)
		a.setCC(x64CondE, x64RAX)
		doneNonNull = append(doneNonNull, a.jmpRel32())

		// Arena prefix compare (rowLen > 12, targetLen > 4, rowLen >= targetLen).
		a.patchRel32(goArena, len(a.b))
		checkArenaOOB()
		a.movImm64(x64R10, 4)
		innerHead := len(a.b)
		emitArenaByteCmp()
		neByte := a.jccRel32(x64CondNE)
		a.loadDisp32(x64RDX, x64RDI, tgtLenOff)
		a.addImm1(x64R10)
		a.cmpRR(x64R10, x64RDX)
		backInner := a.jccRel32(x64CondB)
		a.patchRel32(backInner, innerHead)

		a.patchRel32(emptyPat, len(a.b))
		a.patchRel32(shortPat, len(a.b))
		a.movImm64(x64RAX, 1)
		doneNonNull = append(doneNonNull, a.jmpRel32())

		missPos := len(a.b)
		a.patchRel32(tooShort, missPos)
		a.patchRel32(nePfx, missPos)
		a.patchRel32(neByte, missPos)
		a.xorRR(x64RAX, x64RAX)

	case StrOpIEq:
		a.loadDisp32(x64RAX, x64RDI, tgtLenOff)
		a.cmpRR(x64R10, x64RAX)
		neLen := a.jccRel32(x64CondNE)

		a.testRR(x64RAX, x64RAX)
		emptyEq := a.jccRel32(x64CondE)

		a.movImm64(x64RCX, StringView16MaxInline)
		a.cmpRR(x64R10, x64RCX)
		goArena := a.jccRel32(x64CondA)

		// Inline ASCII case-insensitive equality (1 <= rowLen == targetLen <= 12).
		a.swarLower64(x64R11, x64R11, x64RAX, x64RCX, x64RDX)
		a.loadDisp32(x64RAX, x64RDI, tgtPfxOff)
		a.swarLower64(x64RAX, x64RAX, x64RCX, x64RDX, x64R9)
		a.cmpRR(x64R11, x64RAX)
		nePfx := a.jccRel32(x64CondNE)

		a.loadDisp32(x64RAX, x64RDI, tgtLenOff)
		a.movImm64(x64RCX, 4)
		a.cmpRR(x64RAX, x64RCX)
		eqShort := a.jccRel32(x64CondBE)

		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64R11, x64R9, saveTailOff)
		a.swarLower64(x64R11, x64R11, x64RAX, x64RCX, x64RDX)
		a.loadDisp32(x64RAX, x64RDI, tgtTailOff)
		a.swarLower64(x64RAX, x64RAX, x64RCX, x64RDX, x64R9)
		a.cmpRR(x64R11, x64RAX)
		a.setCC(x64CondE, x64RAX)
		doneNonNull = append(doneNonNull, a.jmpRel32())

		// Arena ASCII case-insensitive equality (rowLen == targetLen > 12).
		a.patchRel32(goArena, len(a.b))
		checkArenaOOB()
		a.xorRR(x64R10, x64R10)
		innerHead := len(a.b)
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64RCX, x64R9, saveTailOff)
		a.loadDisp32(x64R9, x64RDI, arenaPtrOff)
		a.addRR(x64R9, x64RCX)
		a.loadZXByteSIB(x64RAX, x64R9, x64R10)
		a.asciiLowerByteNode(x64RAX, x64RCX, x64RDX)
		a.loadDisp32(x64R9, x64RDI, tgtPtrOff)
		a.loadZXByteSIB(x64R11, x64R9, x64R10)
		a.asciiLowerByteNode(x64R11, x64RCX, x64RDX)
		a.cmpRR(x64RAX, x64R11)
		neByte := a.jccRel32(x64CondNE)
		a.loadDisp32(x64RDX, x64RDI, tgtLenOff)
		a.addImm1(x64R10)
		a.cmpRR(x64R10, x64RDX)
		backInner := a.jccRel32(x64CondB)
		a.patchRel32(backInner, innerHead)

		a.patchRel32(emptyEq, len(a.b))
		a.patchRel32(eqShort, len(a.b))
		a.movImm64(x64RAX, 1)
		doneNonNull = append(doneNonNull, a.jmpRel32())

		missPos := len(a.b)
		a.patchRel32(neLen, missPos)
		a.patchRel32(nePfx, missPos)
		a.patchRel32(neByte, missPos)
		a.xorRR(x64RAX, x64RAX)

	case StrOpIPrefix:
		a.loadDisp32(x64RAX, x64RDI, tgtLenOff)
		a.cmpRR(x64R10, x64RAX)
		tooShort := a.jccRel32(x64CondB)

		a.testRR(x64RAX, x64RAX)
		emptyPat := a.jccRel32(x64CondE)

		a.movImm64(x64RCX, StringView16MaxInline)
		a.cmpRR(x64R10, x64RCX)
		goArena := a.jccRel32(x64CondA)

		// Inline ASCII case-insensitive prefix (rowLen <= 12, 1 <= targetLen <= rowLen).
		a.swarLower64(x64R11, x64R11, x64RAX, x64RCX, x64RDX)
		a.loadDisp32(x64RAX, x64RDI, tgtLenOff)
		a.movImm64(x64RDX, 4)
		a.cmpRR(x64RAX, x64RDX)
		a.cmovCC(x64CondB, x64RDX, x64RAX)
		a.shlImm(x64RDX, 3)
		a.movImm64(x64RCX, 32)
		a.subRR(x64RCX, x64RDX)
		a.movImm64(x64RDX, 0xFFFFFFFF)
		a.shlCL(x64RDX)
		a.movImm64(x64RCX, 0xFFFFFFFF)
		a.andRR(x64RDX, x64RCX)
		a.andRR(x64R11, x64RDX)
		a.loadDisp32(x64RAX, x64RDI, tgtPfxOff)
		a.swarLower64(x64RAX, x64RAX, x64RCX, x64RDX, x64R9)
		a.cmpRR(x64R11, x64RAX)
		nePfx := a.jccRel32(x64CondNE)

		a.loadDisp32(x64RAX, x64RDI, tgtLenOff)
		a.movImm64(x64RCX, 4)
		a.cmpRR(x64RAX, x64RCX)
		shortPat := a.jccRel32(x64CondBE)

		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64R11, x64R9, saveTailOff)
		a.swarLower64(x64R11, x64R11, x64RAX, x64RCX, x64RDX)
		a.loadDisp32(x64RAX, x64RDI, tgtLenOff)
		a.movImm64(x64RCX, 4)
		a.subRR(x64RAX, x64RCX)
		a.shlImm(x64RAX, 3)
		a.movImm64(x64RCX, 64)
		a.subRR(x64RCX, x64RAX)
		a.movImm64(x64RDX, -1)
		a.shlCL(x64RDX)
		a.andRR(x64R11, x64RDX)
		a.loadDisp32(x64RAX, x64RDI, tgtTailOff)
		a.swarLower64(x64RAX, x64RAX, x64RCX, x64RDX, x64R9)
		a.cmpRR(x64R11, x64RAX)
		a.setCC(x64CondE, x64RAX)
		doneNonNull = append(doneNonNull, a.jmpRel32())

		// Arena ASCII case-insensitive prefix (rowLen > 12, 1 <= targetLen <= rowLen).
		a.patchRel32(goArena, len(a.b))
		checkArenaOOB()
		a.xorRR(x64R10, x64R10)
		innerHead := len(a.b)
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64RCX, x64R9, saveTailOff)
		a.loadDisp32(x64R9, x64RDI, arenaPtrOff)
		a.addRR(x64R9, x64RCX)
		a.loadZXByteSIB(x64RAX, x64R9, x64R10)
		a.asciiLowerByteNode(x64RAX, x64RCX, x64RDX)
		a.loadDisp32(x64R9, x64RDI, tgtPtrOff)
		a.loadZXByteSIB(x64R11, x64R9, x64R10)
		a.asciiLowerByteNode(x64R11, x64RCX, x64RDX)
		a.cmpRR(x64RAX, x64R11)
		neByte := a.jccRel32(x64CondNE)
		a.loadDisp32(x64RDX, x64RDI, tgtLenOff)
		a.addImm1(x64R10)
		a.cmpRR(x64R10, x64RDX)
		backInner := a.jccRel32(x64CondB)
		a.patchRel32(backInner, innerHead)

		a.patchRel32(emptyPat, len(a.b))
		a.patchRel32(shortPat, len(a.b))
		a.movImm64(x64RAX, 1)
		doneNonNull = append(doneNonNull, a.jmpRel32())

		missPos := len(a.b)
		a.patchRel32(tooShort, missPos)
		a.patchRel32(nePfx, missPos)
		a.patchRel32(neByte, missPos)
		a.xorRR(x64RAX, x64RAX)

	case StrOpContains, StrOpIContains:
		ci := op == StrOpIContains
		a.loadDisp32(x64RAX, x64RDI, tgtLenOff)
		a.cmpRR(x64R10, x64RAX)
		tooShort := a.jccRel32(x64CondB)

		a.testRR(x64RAX, x64RAX)
		emptyPat := a.jccRel32(x64CondE)

		a.movImm64(x64RCX, StringView16MaxInline)
		a.cmpRR(x64R10, x64RCX)
		goArena := a.jccRel32(x64CondA)

		// Inline zero-loop contains check (rowLen <= 12).
		// Preserve R9 (hayLo) across loadIdx8 (which requires base=R9) via RDX.
		emitReloadRowLenInline := func(dst uint8) {
			a.movRR(x64RDX, x64R9)
			a.loadDisp32(x64R9, x64RDI, colPtrOff)
			a.movRR(x64RCX, x64RSI)
			a.shlImm(x64RCX, 1)
			a.loadIdx8(dst, x64R9, x64RCX)
			a.movImm64(x64RCX, 0xFFFFFFFF)
			a.andRR(dst, x64RCX)
			a.movRR(x64R9, x64RDX)
		}
		a.movRR(x64RCX, x64R10)
		a.movRR(x64R10, x64R11)
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64R11, x64R9, saveTailOff)
		a.movRR(x64R9, x64RCX)
		a.emitInlineContainsAMD64Off(ci, tgtLenOff, tgtPfxOff, tgtTailOff, emitReloadRowLenInline, false)
		doneNonNull = append(doneNonNull, a.jmpRel32())

		// Arena single flattened loop (rowLen > 12, 1 <= targetLen <= rowLen).
		// R10 = step (immutable in body), RDX = bound (immutable in body,
		// loaded from tgtLenOff then IMUL with maxStart+1).
		// Packed (j << 32) | pos lives in Spill[MaxOps-4].
		const saveStateOff = uint32((MaxOps - 4) * 8)
		a.patchRel32(goArena, len(a.b))
		checkArenaOOB()
		a.loadDisp32(x64RDX, x64RDI, tgtLenOff)
		a.movRR(x64RAX, x64R10)
		a.subRR(x64RAX, x64RDX)
		a.addImm1(x64RAX)
		a.imulRR(x64RDX, x64RAX) // RDX = bound (sets rdxIsStrViewBound!)
		a.xorRR(x64R10, x64R10)  // R10 = step = 0
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.storeDisp32(x64R9, x64R10, saveStateOff) // pos = 0, j = 0

		innerHead := len(a.b)
		// Load hb = arena[rowTail + pos + j] into RAX (preserving RDX, R10).
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64R11, x64R9, saveStateOff) // (j<<32)|pos
		a.loadDisp32(x64RCX, x64R9, saveTailOff)  // rowTail
		a.loadDisp32(x64R9, x64RDI, arenaPtrOff)
		a.addRR(x64R9, x64RCX) // R9 = arenaPtr + rowTail
		a.movImm64(x64RCX, 0xFFFFFFFF)
		a.andRR(x64RCX, x64R11) // pos
		a.shrImm(x64R11, 32)    // j
		a.addRR(x64RCX, x64R11) // pos + j
		a.loadZXByteSIB(x64RAX, x64R9, x64RCX)
		// Load nb = target[j] into RCX.
		a.loadDisp32(x64R9, x64RDI, tgtPtrOff)
		a.loadZXByteSIB(x64RCX, x64R9, x64R11)
		if ci {
			a.asciiLowerByteNode(x64RAX, x64R9, x64R11)
			a.asciiLowerByteNode(x64RCX, x64R9, x64R11)
		}
		a.cmpRR(x64RAX, x64RCX)
		byteNe := a.jccRel32(x64CondNE)

		// Byte matched: j++; if j == tgtLen -> HIT.
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64R11, x64R9, saveStateOff)
		a.movImm64(x64RAX, 1<<32)
		a.addRR(x64R11, x64RAX)
		a.storeDisp32(x64R9, x64R11, saveStateOff)
		a.shrImm(x64R11, 32)
		a.loadDisp32(x64RCX, x64RDI, tgtLenOff)
		a.cmpRR(x64R11, x64RCX)
		foundHit := a.jccRel32(x64CondE)
		toTail := a.jmpRel32()

		// Byte mismatched: j = 0; pos++; if pos > maxStart -> MISS.
		a.patchRel32(byteNe, len(a.b))
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64R11, x64R9, saveStateOff)
		a.movImm64(x64RAX, 0xFFFFFFFF)
		a.andRR(x64R11, x64RAX)
		a.addImm1(x64R11)
		a.storeDisp32(x64R9, x64R11, saveStateOff)
		emitReloadRowLen(x64RAX)
		a.loadDisp32(x64RCX, x64RDI, tgtLenOff)
		a.subRR(x64RAX, x64RCX)
		a.cmpRR(x64R11, x64RAX)
		exhausted := a.jccRel32(x64CondA)

		a.patchRel32(toTail, len(a.b))
		a.addImm1(x64R10)
		a.cmpRR(x64R10, x64RDX)
		backInner := a.jccRel32(x64CondB)
		a.patchRel32(backInner, innerHead)

		a.patchRel32(exhausted, len(a.b))
		a.xorRR(x64RAX, x64RAX)
		doneNonNull = append(doneNonNull, a.jmpRel32())

		a.patchRel32(foundHit, len(a.b))
		a.patchRel32(emptyPat, len(a.b))
		a.movImm64(x64RAX, 1)
		doneNonNull = append(doneNonNull, a.jmpRel32())

		a.patchRel32(tooShort, len(a.b))
		a.xorRR(x64RAX, x64RAX)
	}

	donePos := len(a.b)
	for _, j := range doneNonNull {
		a.patchRel32(j, donePos)
	}
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.storeDisp32(x64R9, x64RAX, uint32(i*8))
	a.loadDisp32(x64R10, x64R9, saveNullLoOff)
	a.loadDisp32(x64R11, x64R9, saveNullHiOff)
	endFromOK := a.jmpRel32()

	// Fail-closed OOB path: restore R10/R11, store (0, NULL).
	oobPos := len(a.b)
	for _, j := range oobJumps {
		a.patchRel32(j, oobPos)
	}
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.loadDisp32(x64R10, x64R9, saveNullLoOff)
	a.loadDisp32(x64R11, x64R9, saveNullHiOff)
	a.xorRR(x64RAX, x64RAX)
	a.storeDisp32(x64R9, x64RAX, uint32(i*8))
	a.movImm64(x64RAX, 1)
	a.setNullBit(i, x64RAX)
	endFromOOB := a.jmpRel32()

	// NULL row path (R10/R11 untouched).
	a.patchRel32(rowIsNull, len(a.b))
	a.xorRR(x64RAX, x64RAX)
	a.storeNode(i, x64RAX)
	a.movImm64(x64RAX, 1)
	a.setNullBit(i, x64RAX)

	finalPos := len(a.b)
	a.patchRel32(endFromOK, finalPos)
	a.patchRel32(endFromOOB, finalPos)
	return nil
}

// emitStrViewHashProbe emits a composable OpStrViewHashProbe node on AMD64
// using only caller-saved GPRs {RAX, RCX, RDX, R9, R10, R11}, temporarily
// saving/restoring scalar null words R10/R11 and scratch state in
// args.Spill[MaxOps-8..MaxOps-1]. Leaves RDI, RSI, and R8 untouched.
func (a *x64Asm) emitStrViewHashProbe(i int, n Node) error {
	c := uint32(n.Col)
	t := uint32(n.Imm)
	if i >= MaxOps-9 || int(c) >= MaxStrViewCols || int(t) >= MaxStrProbeTables {
		return ErrInvalidIR
	}

	colPtrOff := uint32(offStrViewColsPtr) + c*8
	arenaPtrOff := uint32(offStrViewArenaPtr) + c*8
	arenaLenOff := uint32(offStrViewArenaLen) + c*8
	nullsPtrOff := uint32(offStrViewNullsPtr) + c*8

	tblKeysOff := uint32(offStrProbeKeysPtr) + t*8
	tblArenaOff := uint32(offStrProbeArenaPtr) + t*8
	tblOccOff := uint32(offStrProbeOccPtr) + t*8
	tblCapOff := uint32(offStrProbeCap) + t*8
	tblArenaLenOff := uint32(offStrProbeArenaLen) + t*8

	const (
		saveNullHiOff = uint32((MaxOps - 1) * 8)
		saveNullLoOff = uint32((MaxOps - 2) * 8)
		saveTailOff   = uint32((MaxOps - 3) * 8)
		saveRowLenOff = uint32((MaxOps - 4) * 8)
		savePackedOff = uint32((MaxOps - 5) * 8)
		saveSlotOff   = uint32((MaxOps - 6) * 8)
		saveStepOff   = uint32((MaxOps - 7) * 8)
		saveTblTOff   = uint32((MaxOps - 8) * 8)
		saveTail8Off  = uint32((MaxOps - 9) * 8)
	)

	// Optional NULL bitmap check before saving R10/R11.
	a.loadDisp32(x64R9, x64RDI, nullsPtrOff)
	a.testRR(x64R9, x64R9)
	noNullPtr := a.jccRel32(x64CondE)
	a.movRR(x64RCX, x64RSI)
	a.shrImm(x64RCX, 6)
	a.loadIdx8(x64RAX, x64R9, x64RCX)
	a.movRR(x64RCX, x64RSI)
	a.shrCL(x64RAX)
	a.movImm64(x64RDX, 1)
	a.andRR(x64RAX, x64RDX)
	a.testRR(x64RAX, x64RAX)
	rowIsNull := a.jccRel32(x64CondNE)
	a.patchRel32(noNullPtr, len(a.b))

	// Empty probe table -> non-null false (0) without saving R10/R11.
	a.loadDisp32(x64RDX, x64RDI, tblCapOff)
	a.testRR(x64RDX, x64RDX)
	emptyTab := a.jccRel32(x64CondE)

	// Save R10/R11.
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.storeDisp32(x64R9, x64R10, saveNullLoOff)
	a.storeDisp32(x64R9, x64R11, saveNullHiOff)

	restoreR10R11 := func() {
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64R10, x64R9, saveNullLoOff)
		a.loadDisp32(x64R11, x64R9, saveNullHiOff)
	}

	// Load row descriptor: RAX = packedLenPfx, RDX = rowTail.
	a.loadDisp32(x64R9, x64RDI, colPtrOff)
	a.movRR(x64RCX, x64RSI)
	a.shlImm(x64RCX, 1)
	a.loadIdx8(x64RAX, x64R9, x64RCX)
	a.addImm1(x64RCX)
	a.loadIdx8(x64RDX, x64R9, x64RCX)
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.storeDisp32(x64R9, x64RAX, savePackedOff)
	a.storeDisp32(x64R9, x64RDX, saveTailOff)
	a.movImm64(x64RCX, 0xFFFFFFFF)
	a.andRR(x64RCX, x64RAX)
	a.storeDisp32(x64R9, x64RCX, saveRowLenOff)

	var oobJumps []int
	a.movImm64(x64RAX, StringView16MaxInline)
	a.cmpRR(x64RCX, x64RAX)
	hashLong := a.jccRel32(x64CondA)

	// Inline hash: HashMix64(packed ^ HashMix64(rowTail)).
	a.movRR(x64RAX, x64RDX)
	a.emitSplitMix64(x64RAX, x64RCX)
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.loadDisp32(x64RCX, x64R9, savePackedOff)
	a.xorRR(x64RAX, x64RCX)
	a.emitSplitMix64(x64RAX, x64RCX)
	hashDoneShort := a.jmpRel32()

	// Long hash (rowLen > 12): check rowArena bounds, load BE64(arena[rowTail+rowLen-8 : rowTail+rowLen]).
	a.patchRel32(hashLong, len(a.b))
	a.loadDisp32(x64RAX, x64RDI, arenaLenOff)
	a.cmpRR(x64RDX, x64RAX)
	oobJumps = append(oobJumps, a.jccRel32(x64CondA))
	a.subRR(x64RAX, x64RDX)
	a.cmpRR(x64RCX, x64RAX)
	oobJumps = append(oobJumps, a.jccRel32(x64CondA))

	// Integer offset = rowTail + rowLen - 8 -> RDX, then R9 = arenaPtr + offset.
	a.addRR(x64RDX, x64RCX)
	a.movImm64(x64RAX, 8)
	a.subRR(x64RDX, x64RAX)
	a.loadDisp32(x64R9, x64RDI, arenaPtrOff)
	a.addRR(x64R9, x64RDX)
	// Load last 8 bytes in little-endian (1 MOV), save for O(1) collision
	// fast-reject, then BSWAP64 to big-endian for canonical strViewHash64.
	a.loadDisp32(x64R11, x64R9, 0)
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.storeDisp32(x64R9, x64R11, saveTail8Off)
	a.bswap64(x64R11)
	a.movRR(x64RAX, x64R11)
	a.emitSplitMix64(x64RAX, x64RCX)
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.loadDisp32(x64RCX, x64R9, savePackedOff)
	a.xorRR(x64RAX, x64RCX)
	a.emitSplitMix64(x64RAX, x64RCX)

	a.patchRel32(hashDoneShort, len(a.b))
	// slot = hash & (cap - 1), step = 0.
	a.loadDisp32(x64RDX, x64RDI, tblCapOff)
	a.movImm64(x64RCX, -1)
	a.addRR(x64RDX, x64RCX)
	a.andRR(x64RAX, x64RDX)
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.storeDisp32(x64R9, x64RAX, saveSlotOff)
	a.xorRR(x64R10, x64R10)

	// Linear probe loop: R10 holds step on entry/back-edge, saved into saveStepOff.
	probeHead := len(a.b)
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.storeDisp32(x64R9, x64R10, saveStepOff)
	a.loadDisp32(x64R11, x64R9, saveSlotOff)

	// Check Occupied bit for slot (R11).
	a.loadDisp32(x64R9, x64RDI, tblOccOff)
	a.movRR(x64RCX, x64R11)
	a.shrImm(x64RCX, 6)
	a.loadIdx8(x64RAX, x64R9, x64RCX)
	a.movRR(x64RCX, x64R11)
	a.shrCL(x64RAX)
	a.movImm64(x64RDX, 1)
	a.andRR(x64RAX, x64RDX)
	a.testRR(x64RAX, x64RAX)
	occEmpty := a.jccRel32(x64CondE)

	// Load table key at slot*2: RAX = tblPacked, RDX = tblTail.
	a.loadDisp32(x64R9, x64RDI, tblKeysOff)
	a.movRR(x64RCX, x64R11)
	a.shlImm(x64RCX, 1)
	a.loadIdx8(x64RAX, x64R9, x64RCX)
	a.addImm1(x64RCX)
	a.loadIdx8(x64RDX, x64R9, x64RCX)
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.storeDisp32(x64R9, x64RDX, saveTblTOff)
	a.loadDisp32(x64RCX, x64R9, savePackedOff)
	a.cmpRR(x64RAX, x64RCX)
	var missSlot []int
	missSlot = append(missSlot, a.jccRel32(x64CondNE))

	// Inline vs arena key compare.
	a.loadDisp32(x64RCX, x64R9, saveRowLenOff)
	a.movImm64(x64RAX, StringView16MaxInline)
	a.cmpRR(x64RCX, x64RAX)
	cmpLong := a.jccRel32(x64CondA)

	// Inline: tblTail == rowTail.
	a.loadDisp32(x64RAX, x64R9, saveTailOff)
	a.cmpRR(x64RDX, x64RAX)
	var hitJumps []int
	hitJumps = append(hitJumps, a.jccRel32(x64CondE))
	inlineMiss := a.jmpRel32()

	// Arena compare (rowLen > 12, rowArena already bounds-checked).
	a.patchRel32(cmpLong, len(a.b))
	a.loadDisp32(x64RAX, x64RDI, tblArenaLenOff)
	a.cmpRR(x64RDX, x64RAX)
	missSlot = append(missSlot, a.jccRel32(x64CondA))
	a.subRR(x64RAX, x64RDX)
	a.cmpRR(x64RCX, x64RAX)
	missSlot = append(missSlot, a.jccRel32(x64CondA))

	// Fast-reject collisions on last 8 bytes (e.g. UUIDs, URLs, prefixed keys)
	// before scanning the common prefix body.
	a.addRR(x64RDX, x64RCX)
	a.movImm64(x64RAX, 8)
	a.subRR(x64RDX, x64RAX)
	a.loadDisp32(x64R9, x64RDI, tblArenaOff)
	a.addRR(x64R9, x64RDX)
	a.loadDisp32(x64RAX, x64R9, 0)
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.loadDisp32(x64RCX, x64R9, saveTail8Off)
	a.cmpRR(x64RAX, x64RCX)
	missSlot = append(missSlot, a.jccRel32(x64CondNE))

	// Middle-byte compare over [4 .. rowLen - 9] (prefix [0..3] and tail [L-8..L-1]
	// already verified equal).
	a.movImm64(x64R10, 4)
	innerHead := len(a.b)
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.loadDisp32(x64RAX, x64R9, saveRowLenOff)
	a.movImm64(x64RCX, 8)
	a.subRR(x64RAX, x64RCX)
	a.cmpRR(x64R10, x64RAX)
	hitJumps = append(hitJumps, a.jccRel32(x64CondAE))

	a.loadDisp32(x64RCX, x64R9, saveTailOff)
	a.loadDisp32(x64R9, x64RDI, arenaPtrOff)
	a.addRR(x64R9, x64RCX)
	a.loadZXByteSIB(x64RAX, x64R9, x64R10)

	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.loadDisp32(x64RCX, x64R9, saveTblTOff)
	a.loadDisp32(x64R9, x64RDI, tblArenaOff)
	a.addRR(x64R9, x64RCX)
	a.loadZXByteSIB(x64RCX, x64R9, x64R10)
	a.cmpRR(x64RAX, x64RCX)
	missSlot = append(missSlot, a.jccRel32(x64CondNE))

	a.loadDisp32(x64RDX, x64RDI, arenaLenOff)
	a.addImm1(x64R10)
	a.cmpRR(x64R10, x64RDX)
	backInner := a.jccRel32(x64CondB)
	a.patchRel32(backInner, innerHead)
	innerHit := a.jmpRel32()

	// Next probe slot (exact verifier-recognized bounded probe loop tail).
	probeNextPos := len(a.b)
	a.patchRel32(inlineMiss, probeNextPos)
	for _, j := range missSlot {
		a.patchRel32(j, probeNextPos)
	}
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.loadDisp32(x64RCX, x64R9, saveSlotOff)
	a.addImm1(x64RCX)
	a.loadDisp32(x64RDX, x64RDI, tblCapOff)
	a.movImm64(x64RAX, -1)
	a.addRR(x64RAX, x64RDX)
	a.andRR(x64RCX, x64RAX)
	a.storeDisp32(x64R9, x64RCX, saveSlotOff)
	a.loadDisp32(x64R10, x64R9, saveStepOff)
	a.addImm1(x64R10)
	a.cmpRR(x64R10, x64RDX)
	backProbe := a.jccRel32(x64CondB)
	a.patchRel32(backProbe, probeHead)

	// Miss path (empty slot or full table exhaustion).
	a.patchRel32(occEmpty, len(a.b))
	restoreR10R11()
	a.xorRR(x64RAX, x64RAX)
	a.storeNode(i, x64RAX)
	endMiss := a.jmpRel32()

	// Hit path.
	hitPos := len(a.b)
	a.patchRel32(innerHit, hitPos)
	for _, j := range hitJumps {
		a.patchRel32(j, hitPos)
	}
	restoreR10R11()
	a.movImm64(x64RAX, 1)
	a.storeNode(i, x64RAX)
	endHit := a.jmpRel32()

	// OOB row arena path (fail-closed NULL).
	oobPos := len(a.b)
	for _, j := range oobJumps {
		a.patchRel32(j, oobPos)
	}
	restoreR10R11()
	a.xorRR(x64RAX, x64RAX)
	a.storeNode(i, x64RAX)
	a.movImm64(x64RAX, 1)
	a.setNullBit(i, x64RAX)
	endOOB := a.jmpRel32()

	// Empty table path (non-null false, R10/R11 untouched).
	a.patchRel32(emptyTab, len(a.b))
	a.xorRR(x64RAX, x64RAX)
	a.storeNode(i, x64RAX)
	endEmpty := a.jmpRel32()

	// NULL row path (R10/R11 untouched).
	a.patchRel32(rowIsNull, len(a.b))
	a.xorRR(x64RAX, x64RAX)
	a.storeNode(i, x64RAX)
	a.movImm64(x64RAX, 1)
	a.setNullBit(i, x64RAX)

	finalPos := len(a.b)
	a.patchRel32(endMiss, finalPos)
	a.patchRel32(endHit, finalPos)
	a.patchRel32(endOOB, finalPos)
	a.patchRel32(endEmpty, finalPos)
	return nil
}
