package exprjit

import (
	"encoding/binary"
	"fmt"
)

// AMD64 wire register discipline (caller-saved RAX, RCX, RDX, RSI, RDI, R8..R11
// plus callee-saved RBX, R12, R13, R15 preserved by the callJITCode trampoline):
//
//	RDI = argsPtr (*wireArgs, immutable)
//	RSI = loopIdx (0..loopCount-1, strictly incremented by 1)
//	R8  = loopCount (SelCount if SelCount > 0, else RowCount)
//	R9  = memory base pointer (OutElem / ColPtr / NullPtr / SelPtr)
//	R10 = outPos (Pass 1 & bounds check) / outCursor (Pass 2)
//	R11 = rowIdx (SelIndices[RSI] if SelCount > 0, else RSI)
//	RAX, RCX, RDX = scratch (RDX holds rowBytes across Pass 1 -> bounds check)
//	RBX = cached per-column null mask (Pass 1 -> Pass 2)
//	R12, R13, R15 = scratch for variable-width columns (Int64Text / StrView16)
//
// Forbidden: RSP(4), RBP(5), R14(g).

// emitAMD64CountDigitsU64 sets rLen = decimal digit count (1..19) of unsigned
// magnitude rVal (assumed <= 2^63 < 10^19) using a balanced binary tree (at
// most 5 comparisons, zero loops, preserves rVal).
func emitAMD64CountDigitsU64(a *x64Asm, rVal, rLen, rTmp uint8) {
	var emitRange func(lo, hi int)
	emitRange = func(lo, hi int) {
		if lo == hi {
			a.movImm64(rLen, int64(lo))
			return
		}
		mid := (lo + hi + 1) / 2
		a.movImm64(rTmp, int64(pow10U64Table[mid-1]))
		a.cmpRR(rVal, rTmp)
		geBr := a.jccRel32(x64CondAE)
		emitRange(lo, mid-1)
		doneBr := a.jmpRel32()
		a.patchRel32(geBr, len(a.b))
		emitRange(mid, hi)
		a.patchRel32(doneBr, len(a.b))
	}
	emitRange(1, 19)
}

// EmitAMD64WireBinary compiles PGv3 binary DataRow ('D') framing
// (WireColInt64, WireColInt4, WireColInt2, WireColFloat64, WireColBool,
// WireColUUID16, WireColUUID16Biased, WireColStrView16) into verified AMD64
// machine code matching the exact wireArgs ABI and overflow-safe bounds checks
// of EmitARM64WireBinary.
func EmitAMD64WireBinary(specs []WireColSpec) ([]byte, error) {
	if err := validateNativeWireSpecs(specs); err != nil {
		return nil, err
	}

	var a x64Asm
	var oobJumps []int

	// Prologue: select loopCount = SelCount > 0 ? SelCount : RowCount.
	a.loadDisp32(x64R8, x64RDI, offWireSelCount)
	a.testRR(x64R8, x64R8)
	hasSelCount := a.jccRel32(x64CondNE)
	a.loadDisp32(x64R8, x64RDI, offWireRowCount)
	a.patchRel32(hasSelCount, len(a.b))

	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)

	// Load OutPos into R10.
	a.loadDisp32(x64R10, x64RDI, offWireOutPos)

	// Defensive non-nil checks for OutPtr, every projected ColPtr, and UUID-lo aux ptrs.
	a.loadDisp32(x64R9, x64RDI, offWireOutPtr)
	a.testRR(x64R9, x64R9)
	oobJumps = append(oobJumps, a.jccRel32(x64CondE))
	for i, s := range specs {
		a.loadDisp32(x64R9, x64RDI, offWireColPtrs+uint32(i)*8)
		a.testRR(x64R9, x64R9)
		oobJumps = append(oobJumps, a.jccRel32(x64CondE))
		if s.Kind == WireColUUID16 || s.Kind == WireColUUID16Biased {
			a.loadDisp32(x64R9, x64RDI, offWireColAuxPtrs+uint32(i)*8)
			a.testRR(x64R9, x64R9)
			oobJumps = append(oobJumps, a.jccRel32(x64CondE))
		}
	}

	// Loop init: RSI = 0.
	a.xorRR(x64RSI, x64RSI)
	loopHead := len(a.b)

	// Resolve effective row index in R11: SelIndices[RSI] (< RowCount) or RSI.
	a.loadDisp32(x64RAX, x64RDI, offWireSelCount)
	a.testRR(x64RAX, x64RAX)
	noSel := a.jccRel32(x64CondE)
	a.loadDisp32(x64R9, x64RDI, offWireSelIndicesPtr)
	a.testRR(x64R9, x64R9)
	oobJumps = append(oobJumps, a.jccRel32(x64CondE))
	a.loadDWordIdx(x64R11, x64R9, x64RSI)
	a.loadDisp32(x64RAX, x64RDI, offWireRowCount)
	a.cmpRR(x64R11, x64RAX)
	oobJumps = append(oobJumps, a.jccRel32(x64CondAE))
	haveRow := a.jmpRel32()
	a.patchRel32(noSel, len(a.b))
	a.movRR(x64R11, x64RSI)
	a.patchRel32(haveRow, len(a.b))

	// Pass 1: compute exact rowBytes in RDX (7 + sum(4 if NULL else fixedWidth))
	// and cache per-column null bits in callee-saved RBX so Pass 2 never reloads ColNulls.
	a.xorRR(x64RBX, x64RBX)
	a.movImm64(x64RDX, 7)
	emitAddRowBytesGuarded := func(need uint8) {
		a.movImm64(x64RCX, int64(need))
		a.movImm64(x64R9, 0xFFFFFFFF)
		a.subRR(x64R9, x64RDX)
		a.cmpRR(x64RCX, x64R9)
		oobJumps = append(oobJumps, a.jccRel32(x64CondA))
		a.addImm8(x64RDX, need)
	}
	for i, s := range specs {
		colBytes := uint8(12)
		switch s.Kind {
		case WireColInt4:
			colBytes = 8
		case WireColInt2:
			colBytes = 6
		case WireColBool, WireColBoolText:
			colBytes = 5
		}
		a.loadDisp32(x64R9, x64RDI, offWireColNullsPtrs+uint32(i)*8)
		a.testRR(x64R9, x64R9)
		notNullA := a.jccRel32(x64CondE)
		a.movRR(x64RAX, x64R11)
		a.shrImm(x64RAX, 3)
		a.loadZXByteIdx(x64RAX, x64R9, x64RAX)
		a.movRR(x64RCX, x64R11)
		a.movImm64(x64R9, 7)
		a.andRR(x64RCX, x64R9)
		a.shrCL(x64RAX)
		a.movImm64(x64R9, 1)
		a.andRR(x64RAX, x64R9)
		a.testRR(x64RAX, x64RAX)
		notNullB := a.jccRel32(x64CondE)
		a.movImm64(x64RCX, int64(uint64(1)<<uint(i)))
		a.orRR(x64RBX, x64RCX)
		emitAddRowBytesGuarded(4)
		doneSz := a.jmpRel32()
		notNullPos := len(a.b)
		a.patchRel32(notNullA, notNullPos)
		a.patchRel32(notNullB, notNullPos)
		switch s.Kind {
		case WireColUUID16, WireColUUID16Biased:
			emitAddRowBytesGuarded(20)
		case WireColInt64Text:
			a.loadDisp32(x64R9, x64RDI, offWireColPtrs+uint32(i)*8)
			a.loadIdx8(x64R12, x64R9, x64R11)
			a.xorRR(x64R13, x64R13)
			a.testRR(x64R12, x64R12)
			nonNegSz := a.jccRel32(x64CondGE)
			a.xorRR(x64RAX, x64RAX)
			a.subRR(x64RAX, x64R12)
			a.movRR(x64R12, x64RAX)
			a.movImm64(x64R13, 1)
			a.patchRel32(nonNegSz, len(a.b))
			emitAMD64CountDigitsU64(&a, x64R12, x64RCX, x64RAX)
			a.addRR(x64RCX, x64R13)
			a.addImm8(x64RCX, 4)
			a.movImm64(x64R9, 0xFFFFFFFF)
			a.subRR(x64R9, x64RDX)
			a.cmpRR(x64RCX, x64R9)
			oobJumps = append(oobJumps, a.jccRel32(x64CondA))
			a.addRR(x64RDX, x64RCX)
		case WireColStrView16:
			a.loadDisp32(x64R9, x64RDI, offWireColPtrs+uint32(i)*8)
			a.movRR(x64RCX, x64R11)
			a.addRR(x64RCX, x64R11)
			a.loadIdx8(x64RAX, x64R9, x64RCX) // word0 = (Prefix<<32)|Len
			a.movImm64(x64RCX, 0xFFFFFFFF)
			a.andRR(x64RAX, x64RCX) // sLen (uint32)
			// Guard sLen <= 0xFFFFFFFB so need = sLen + 4 fits uint32.
			a.movImm64(x64RCX, 0xFFFFFFFB)
			a.cmpRR(x64RAX, x64RCX)
			oobJumps = append(oobJumps, a.jccRel32(x64CondA))
			a.movRR(x64RCX, x64RAX)
			a.addImm8(x64RCX, 4) // need = sLen + 4
			a.movImm64(x64R9, 0xFFFFFFFF)
			a.subRR(x64R9, x64RDX)
			a.cmpRR(x64RCX, x64R9)
			oobJumps = append(oobJumps, a.jccRel32(x64CondA))
			a.addRR(x64RDX, x64RCX)
			// Out-of-line arena bounds check when sLen > StringView16MaxInline (12).
			a.movImm64(x64RCX, StringView16MaxInline)
			a.cmpRR(x64RAX, x64RCX)
			inlineSz := a.jccRel32(x64CondBE)
			a.loadDisp32(x64R9, x64RDI, offWireColPtrs+uint32(i)*8)
			a.movRR(x64RCX, x64R11)
			a.addRR(x64RCX, x64R11)
			a.addImm1(x64RCX)
			a.loadIdx8(x64RCX, x64R9, x64RCX) // tail
			a.loadDisp32(x64R9, x64RDI, offWireColAuxPtrs+uint32(i)*8)
			a.testRR(x64R9, x64R9)
			oobJumps = append(oobJumps, a.jccRel32(x64CondE))
			a.loadDisp32(x64R9, x64RDI, offWireColAuxLens+uint32(i)*8) // arenaLen
			a.cmpRR(x64RCX, x64R9)
			oobJumps = append(oobJumps, a.jccRel32(x64CondA))
			a.subRR(x64R9, x64RCX) // arenaLen - tail
			a.cmpRR(x64RAX, x64R9)
			oobJumps = append(oobJumps, a.jccRel32(x64CondA))
			a.patchRel32(inlineSz, len(a.b))
		default:
			emitAddRowBytesGuarded(colBytes)
		}
		a.patchRel32(doneSz, len(a.b))
	}

	// Overflow-safe bounds check: OutPos <= OutCap && rowBytes <= OutCap - OutPos.
	a.loadDisp32(x64RAX, x64RDI, offWireOutCap)
	a.cmpRR(x64R10, x64RAX)
	oobJumps = append(oobJumps, a.jccRel32(x64CondA))
	a.subRR(x64RAX, x64R10)
	a.cmpRR(x64RDX, x64RAX)
	oobJumps = append(oobJumps, a.jccRel32(x64CondA))

	// Save newOutPos = rowBytes + oldOutPos in args.OutPos, then turn R10 into cursor = OutPtr + oldOutPos.
	a.movRR(x64RCX, x64RDX)
	a.addRR(x64RCX, x64R10)
	a.storeDisp32(x64RDI, x64RCX, offWireOutPos)
	a.loadDisp32(x64RCX, x64RDI, offWireOutPtr)
	a.addRR(x64R10, x64RCX)

	// Pass 2: emit PGv3 DataRow ('D') header.
	a.movRR(x64R9, x64R10)
	a.xorRR(x64RCX, x64RCX)
	a.movImm64(x64RAX, 'D')
	a.storeBIdx(x64R9, x64RCX, x64RAX)
	a.addImm8(x64R10, 1)

	// int32BE(rowBytes - 1).
	a.movImm64(x64RCX, 1)
	a.subRR(x64RDX, x64RCX)
	a.bswap32(x64RDX)
	a.movRR(x64R9, x64R10)
	a.xorRR(x64RCX, x64RCX)
	a.storeWIdx4(x64R9, x64RCX, x64RDX)
	a.addImm8(x64R10, 4)

	// int16BE(numCols) via two byte stores.
	numCols := uint16(len(specs))
	a.movRR(x64R9, x64R10)
	a.xorRR(x64RCX, x64RCX)
	a.movImm64(x64RAX, int64(numCols>>8))
	a.storeBIdx(x64R9, x64RCX, x64RAX)
	a.addImm1(x64RCX)
	a.movImm64(x64RAX, int64(numCols&0xFF))
	a.storeBIdx(x64R9, x64RCX, x64RAX)
	a.addImm8(x64R10, 2)

	for i, s := range specs {
		a.movRR(x64RAX, x64RBX)
		if i > 0 {
			a.shrImm(x64RAX, uint8(i))
		}
		a.movImm64(x64R9, 1)
		a.andRR(x64RAX, x64R9)
		a.testRR(x64RAX, x64RAX)
		emitValB := a.jccRel32(x64CondE)

		// SQL NULL: int32BE(-1) = 0xFFFFFFFF.
		a.movRR(x64R9, x64R10)
		a.xorRR(x64RCX, x64RCX)
		a.movImm64(x64RAX, -1)
		a.storeWIdx4(x64R9, x64RCX, x64RAX)
		a.addImm8(x64R10, 4)
		nextCol := a.jmpRel32()

		emitValPos := len(a.b)
		a.patchRel32(emitValB, emitValPos)

		a.loadDisp32(x64R9, x64RDI, offWireColPtrs+uint32(i)*8)
		if s.Kind == WireColStrView16 {
			a.movRR(x64RCX, x64R11)
			a.addRR(x64RCX, x64R11)
			a.loadIdx8(x64RAX, x64R9, x64RCX) // word0 = (Prefix<<32)|Len
			a.movImm64(x64RDX, 0xFFFFFFFF)
			a.andRR(x64RDX, x64RAX) // RDX = sLen (uint32)
			a.movRR(x64R15, x64RDX) // save sLen in R15
			a.bswap32(x64RDX)
			a.movRR(x64R9, x64R10)
			a.xorRR(x64RCX, x64RCX)
			a.storeWIdx4(x64R9, x64RCX, x64RDX)
			a.addImm8(x64R10, 4)

			a.testRR(x64R15, x64R15)
			isEmpty := a.jccRel32(x64CondE)

			a.movImm64(x64RCX, StringView16MaxInline)
			a.cmpRR(x64R15, x64RCX)
			isOOL := a.jccRel32(x64CondA)

			// Inline StringView16 (1..12 bytes): exact stores, zero over-stores.
			a.shrImm(x64RAX, 32) // pfx
			a.bswap32(x64RAX)
			a.loadDisp32(x64R9, x64RDI, offWireColPtrs+uint32(i)*8)
			a.movRR(x64RCX, x64R11)
			a.addRR(x64RCX, x64R11)
			a.addImm1(x64RCX)
			a.loadIdx8(x64RDX, x64R9, x64RCX) // tail
			a.bswap64(x64RDX)

			a.movImm64(x64RCX, 4)
			a.cmpRR(x64R15, x64RCX)
			shortInline := a.jccRel32(x64CondB)
			// sLen >= 4: emit 4-byte prefix.
			a.movRR(x64R9, x64R10)
			a.xorRR(x64RCX, x64RCX)
			a.storeWIdx4(x64R9, x64RCX, x64RAX)
			a.addImm8(x64R10, 4)
			a.movImm64(x64RCX, 4)
			a.subRR(x64R15, x64RCX) // rem = sLen - 4 (0..8)

			a.movImm64(x64RCX, 8)
			a.cmpRR(x64R15, x64RCX)
			notEight := a.jccRel32(x64CondNE)
			a.storeOutQDisp(x64R10, x64RDX, 0)
			a.addImm8(x64R10, 8)
			doneInline8 := a.jmpRel32()

			a.patchRel32(notEight, len(a.b))
			a.movImm64(x64RCX, 4)
			a.andRR(x64RCX, x64R15)
			skipT4 := a.jccRel32(x64CondE)
			a.movRR(x64R9, x64R10)
			a.xorRR(x64RCX, x64RCX)
			a.storeWIdx4(x64R9, x64RCX, x64RDX)
			a.shrImm(x64RDX, 32)
			a.addImm8(x64R10, 4)
			a.patchRel32(skipT4, len(a.b))

			a.movImm64(x64RCX, 2)
			a.andRR(x64RCX, x64R15)
			skipT2 := a.jccRel32(x64CondE)
			a.movRR(x64R9, x64R10)
			a.xorRR(x64RCX, x64RCX)
			a.storeBIdx(x64R9, x64RCX, x64RDX)
			a.shrImm(x64RDX, 8)
			a.addImm1(x64RCX)
			a.storeBIdx(x64R9, x64RCX, x64RDX)
			a.shrImm(x64RDX, 8)
			a.addImm8(x64R10, 2)
			a.patchRel32(skipT2, len(a.b))

			a.movImm64(x64RCX, 1)
			a.andRR(x64RCX, x64R15)
			skipT1 := a.jccRel32(x64CondE)
			a.movRR(x64R9, x64R10)
			a.xorRR(x64RCX, x64RCX)
			a.storeBIdx(x64R9, x64RCX, x64RDX)
			a.addImm8(x64R10, 1)
			a.patchRel32(skipT1, len(a.b))
			doneInlineGe4 := a.jmpRel32()

			// sLen in 1..3.
			a.patchRel32(shortInline, len(a.b))
			a.movImm64(x64RCX, 2)
			a.andRR(x64RCX, x64R15)
			skipP2 := a.jccRel32(x64CondE)
			a.movRR(x64R9, x64R10)
			a.xorRR(x64RCX, x64RCX)
			a.storeBIdx(x64R9, x64RCX, x64RAX)
			a.shrImm(x64RAX, 8)
			a.addImm1(x64RCX)
			a.storeBIdx(x64R9, x64RCX, x64RAX)
			a.shrImm(x64RAX, 8)
			a.addImm8(x64R10, 2)
			a.patchRel32(skipP2, len(a.b))

			a.movImm64(x64RCX, 1)
			a.andRR(x64RCX, x64R15)
			skipP1 := a.jccRel32(x64CondE)
			a.movRR(x64R9, x64R10)
			a.xorRR(x64RCX, x64RCX)
			a.storeBIdx(x64R9, x64RCX, x64RAX)
			a.addImm8(x64R10, 1)
			a.patchRel32(skipP1, len(a.b))
			doneInlineLt4 := a.jmpRel32()

			// Out-of-line arena copy (sLen > 12): 8-byte word loop + 4/2/1 tail.
			a.patchRel32(isOOL, len(a.b))
			a.loadDisp32(x64R9, x64RDI, offWireColPtrs+uint32(i)*8)
			a.movRR(x64RCX, x64R11)
			a.addRR(x64RCX, x64R11)
			a.addImm1(x64RCX)
			a.loadIdx8(x64RDX, x64R9, x64RCX) // tail offset
			a.loadDisp32(x64R12, x64RDI, offWireColAuxPtrs+uint32(i)*8)
			a.addRR(x64R12, x64RDX) // R12 = src
			a.movRR(x64RDX, x64R15) // RDX = sLen (preserve)
			a.shrImm(x64R15, 3)     // R15 = qCount (sLen >> 3)
			a.xorRR(x64R13, x64R13) // R13 = k
			copyHead := len(a.b)
			a.loadIdx8(x64RAX, x64R12, x64R13)
			a.storeIdx8(x64R10, x64R13, x64RAX)
			a.addImm1(x64R13)
			a.cmpRR(x64R13, x64R15)
			copyBack := a.jccRel32(x64CondL)
			a.patchRel32(copyBack, copyHead)

			a.shlImm(x64R15, 3)
			a.addRR(x64R12, x64R15)
			a.addRR(x64R10, x64R15)

			a.movImm64(x64RCX, 4)
			a.andRR(x64RCX, x64RDX)
			skipOOL4 := a.jccRel32(x64CondE)
			a.xorRR(x64RCX, x64RCX)
			a.loadDWordIdx(x64RAX, x64R12, x64RCX)
			a.storeWIdx4(x64R10, x64RCX, x64RAX)
			a.addImm8(x64R12, 4)
			a.addImm8(x64R10, 4)
			a.patchRel32(skipOOL4, len(a.b))

			a.movImm64(x64RCX, 2)
			a.andRR(x64RCX, x64RDX)
			skipOOL2 := a.jccRel32(x64CondE)
			a.xorRR(x64RCX, x64RCX)
			a.loadZXByteIdx(x64RAX, x64R12, x64RCX)
			a.storeBIdx(x64R10, x64RCX, x64RAX)
			a.addImm1(x64RCX)
			a.loadZXByteIdx(x64RAX, x64R12, x64RCX)
			a.storeBIdx(x64R10, x64RCX, x64RAX)
			a.addImm8(x64R12, 2)
			a.addImm8(x64R10, 2)
			a.patchRel32(skipOOL2, len(a.b))

			a.movImm64(x64RCX, 1)
			a.andRR(x64RCX, x64RDX)
			skipOOL1 := a.jccRel32(x64CondE)
			a.xorRR(x64RCX, x64RCX)
			a.loadZXByteIdx(x64RAX, x64R12, x64RCX)
			a.storeBIdx(x64R10, x64RCX, x64RAX)
			a.addImm8(x64R10, 1)
			a.patchRel32(skipOOL1, len(a.b))

			endStr := len(a.b)
			a.patchRel32(isEmpty, endStr)
			a.patchRel32(doneInline8, endStr)
			a.patchRel32(doneInlineGe4, endStr)
			a.patchRel32(doneInlineLt4, endStr)
			a.patchRel32(nextCol, endStr)
			continue
		}
		a.loadIdx8(x64RAX, x64R9, x64R11)
		a.movRR(x64R9, x64R10)
		a.xorRR(x64RCX, x64RCX)
		switch s.Kind {
		case WireColUUID16, WireColUUID16Biased:
			a.movImm64(x64RDX, 16)
			a.bswap32(x64RDX)
			a.storeWIdx4(x64R9, x64RCX, x64RDX)
			a.addImm8(x64R10, 4)
			a.bswap64(x64RAX)
			if s.Kind == WireColUUID16Biased {
				a.movImm64(x64RDX, 0x80)
				a.xorRR(x64RAX, x64RDX)
			}
			a.storeOutQDisp(x64R10, x64RAX, 0)
			a.loadDisp32(x64R9, x64RDI, offWireColAuxPtrs+uint32(i)*8)
			a.loadIdx8(x64RAX, x64R9, x64R11)
			a.bswap64(x64RAX)
			if s.Kind == WireColUUID16Biased {
				a.movImm64(x64RDX, 0x80)
				a.xorRR(x64RAX, x64RDX)
			}
			a.storeOutQDisp(x64R10, x64RAX, 8)
			a.addImm8(x64R10, 16)
		case WireColInt64, WireColFloat64:
			a.movImm64(x64RDX, 8)
			a.bswap32(x64RDX)
			a.storeWIdx4(x64R9, x64RCX, x64RDX)
			a.addImm8(x64R10, 4)
			a.movRR(x64R9, x64R10)
			a.bswap64(x64RAX)
			a.storeWIdx4(x64R9, x64RCX, x64RAX)
			a.shrImm(x64RAX, 32)
			a.addImm1(x64RCX)
			a.storeWIdx4(x64R9, x64RCX, x64RAX)
			a.addImm8(x64R10, 8)
		case WireColTimestamp64:
			a.movImm64(x64RDX, 8)
			a.bswap32(x64RDX)
			a.storeWIdx4(x64R9, x64RCX, x64RDX)
			a.addImm8(x64R10, 4)
			a.movRR(x64R9, x64R10)
			a.movImm64(x64RDX, PGEpochUnixMicros)
			a.subRR(x64RAX, x64RDX)
			a.bswap64(x64RAX)
			a.storeWIdx4(x64R9, x64RCX, x64RAX)
			a.shrImm(x64RAX, 32)
			a.addImm1(x64RCX)
			a.storeWIdx4(x64R9, x64RCX, x64RAX)
			a.addImm8(x64R10, 8)
		case WireColInt64Text:
			a.movRR(x64R12, x64RAX)
			a.xorRR(x64RCX, x64RCX)
			a.testRR(x64R12, x64R12)
			nonNeg := a.jccRel32(x64CondGE)
			a.xorRR(x64RAX, x64RAX)
			a.subRR(x64RAX, x64R12)
			a.movRR(x64R12, x64RAX)
			a.movImm64(x64RCX, 1)
			a.patchRel32(nonNeg, len(a.b))
			emitAMD64CountDigitsU64(&a, x64R12, x64R15, x64RAX)
			a.movRR(x64RDX, x64R15)
			a.addRR(x64RDX, x64RCX)
			a.bswap32(x64RDX)
			a.xorRR(x64RAX, x64RAX)
			a.storeWIdx4(x64R10, x64RAX, x64RDX)
			a.addImm8(x64R10, 4)
			a.testRR(x64RCX, x64RCX)
			skipSign := a.jccRel32(x64CondE)
			a.movImm64(x64RDX, '-')
			a.xorRR(x64RAX, x64RAX)
			a.storeBIdx(x64R10, x64RAX, x64RDX)
			a.addImm8(x64R10, 1)
			a.patchRel32(skipSign, len(a.b))
			magic := wireMagicDiv10
			a.movImm64(x64R9, int64(magic))
			a.xorRR(x64R13, x64R13)
			digitHead := len(a.b)
			a.movRR(x64RAX, x64R12)
			a.emit(rex(1, 0, 0, x64R9), 0xF7, modrm(3, 4, x64R9)) // MUL R9 -> RDX = mulhi
			a.shrImm(x64RDX, 3)
			a.movRR(x64RAX, x64RDX)
			a.shlImm(x64RAX, 2)
			a.addRR(x64RAX, x64RDX)
			a.shlImm(x64RAX, 1)
			a.movRR(x64RCX, x64R12)
			a.subRR(x64RCX, x64RAX)
			a.addImm8(x64RCX, '0')
			a.movRR(x64R12, x64RDX)
			a.movRR(x64RAX, x64R15)
			a.subRR(x64RAX, x64R13)
			a.movImm64(x64RDX, 1)
			a.subRR(x64RAX, x64RDX)
			a.storeBIdx(x64R10, x64RAX, x64RCX)
			a.addImm1(x64R13)
			a.cmpRR(x64R13, x64R15)
			digitBack := a.jccRel32(x64CondL)
			a.patchRel32(digitBack, digitHead)
			a.addRR(x64R10, x64R15)
		case WireColInt4:
			a.movImm64(x64RDX, 4)
			a.bswap32(x64RDX)
			a.storeWIdx4(x64R9, x64RCX, x64RDX)
			a.addImm8(x64R10, 4)
			a.movRR(x64R9, x64R10)
			a.bswap32(x64RAX)
			a.storeWIdx4(x64R9, x64RCX, x64RAX)
			a.addImm8(x64R10, 4)
		case WireColInt2:
			a.movImm64(x64RDX, 2)
			a.bswap32(x64RDX)
			a.storeWIdx4(x64R9, x64RCX, x64RDX)
			a.addImm8(x64R10, 4)
			a.movRR(x64R9, x64R10)
			a.movRR(x64RDX, x64RAX)
			a.shrImm(x64RDX, 8)
			a.storeBIdx(x64R9, x64RCX, x64RDX)
			a.addImm1(x64RCX)
			a.storeBIdx(x64R9, x64RCX, x64RAX)
			a.addImm8(x64R10, 2)
		case WireColBool:
			a.movImm64(x64RDX, 1)
			a.bswap32(x64RDX)
			a.storeWIdx4(x64R9, x64RCX, x64RDX)
			a.addImm8(x64R10, 4)
			a.movRR(x64R9, x64R10)
			a.testRR(x64RAX, x64RAX)
			a.setCC(x64CondNE, x64RAX)
			a.storeBIdx(x64R9, x64RCX, x64RAX)
			a.addImm8(x64R10, 1)
		case WireColBoolText:
			a.movImm64(x64RDX, 1)
			a.bswap32(x64RDX)
			a.storeWIdx4(x64R9, x64RCX, x64RDX)
			a.addImm8(x64R10, 4)
			a.xorRR(x64RDX, x64RDX)
			a.testRR(x64RAX, x64RAX)
			a.setCC(x64CondNE, x64RDX)
			a.xorRR(x64RAX, x64RAX)
			a.subRR(x64RAX, x64RDX)
			a.movImm64(x64RDX, 't'-'f')
			a.andRR(x64RAX, x64RDX)
			a.addImm8(x64RAX, 'f')
			a.xorRR(x64RCX, x64RCX)
			a.storeBIdx(x64R10, x64RCX, x64RAX)
			a.addImm8(x64R10, 1)
		}
		a.patchRel32(nextCol, len(a.b))
	}

	// Reload updated OutPos into R10 for next iteration.
	a.loadDisp32(x64R10, x64RDI, offWireOutPos)

	// Strict monotone loop tail: ADD RSI, 1; CMP RSI, R8; JL loopHead.
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)

	doneExit := a.jmpRel32()

	// OOB / bounds exit: set OOBFlag = 1.
	oobExit := len(a.b)
	a.movImm64(x64RAX, 1)
	a.storeDisp32(x64RDI, x64RAX, offWireOOBFlag)

	retPos := len(a.b)
	a.patchRel32(earlyRet, retPos)
	a.patchRel32(doneExit, retPos)
	for _, j := range oobJumps {
		a.patchRel32(j, oobExit)
	}
	a.emit(0xC3) // RET

	return a.finalize(VerifyAMD64WireCode, "amd64_wire")
}

// VerifyAMD64WireCode statically decodes and validates an AMD64 PGv3 binary
// DataRow encoder stream before mapping executable pages.
//
// Enforces:
//   - Permitted GPR allowlist via callee-save-preserving trampoline (no RSP, RBP, R14/g).
//   - Immutable argsPtr (RDI).
//   - Exact instruction-boundary CFG target validation for every branch.
//   - At most one backward branch, strictly guarded by ADD RSI, 1; CMP RSI, R8; JL.
//   - Sound pointer-provenance fixpoint across all reachable paths ensuring
//     every load/store uses an authorized base and never leaks pointers.
//   - Mandatory overflow-safe bounds-check dominance (OutPos <= OutCap and
//     rowBytes <= OutCap - OutPos) before any output store to OutElem.
func VerifyAMD64WireCode(code []byte) error {
	if len(code) == 0 {
		return fmt.Errorf("%w: empty AMD64 wire stream", ErrVerifyRejected)
	}
	if code[len(code)-1] != 0xC3 {
		return fmt.Errorf("%w: AMD64 wire stream must end with RET", ErrVerifyRejected)
	}

	type xwKind uint8
	const (
		xwOther xwKind = iota
		xwMovImm
		xwMovRR
		xwAddImm
		xwAddRR
		xwSubRR
		xwMulRDX
		xwTestRDX
		xwALU
		xwCmpRR
		xwLoadArgs
		xwStoreArgs
		xwStoreOutBDisp
		xwStoreOutWDisp
		xwLoadZXByteSIB
		xwLoadDWordSIB
		xwLoadIdx8SIB
		xwStoreBSIB
		xwStoreWSIB
		xwStoreQSIB
		xwJMP
		xwJcc
	)
	type xwInst struct {
		pc     int
		next   int
		target int
		kind   xwKind
		dst    uint8
		src    uint8
		idx    uint8
		disp   uint32
		cond   uint8
		isJL   bool
		isBack bool
	}

	validTarget := make([]bool, len(code))
	offsetToIdx := make([]int, len(code))
	for i := range offsetToIdx {
		offsetToIdx[i] = -1
	}

	var insts []xwInst
	prevLoopInc1 := -1
	prevLoopInc2 := -1
	prevLoopCopyR9 := -1
	prevLoopAdd1R9 := -1
	prevCopyIncR13 := -1
	var validLoopCmps []int
	var validCopyCmps []int

	pos := 0
	for pos < len(code)-1 {
		start := pos
		validTarget[start] = true
		offsetToIdx[start] = len(insts)
		b0 := code[pos]

		// Unconditional rel32 JMP (E9)
		if b0 == 0xE9 {
			if pos+5 > len(code)-1 {
				return fmt.Errorf("%w: pc=%d truncated JMP", ErrVerifyRejected, start)
			}
			rel := int32(binary.LittleEndian.Uint32(code[pos+1 : pos+5]))
			t := pos + 5 + int(rel)
			if t <= start || t >= len(code) {
				return fmt.Errorf("%w: pc=%d invalid JMP target %d", ErrVerifyRejected, start, t)
			}
			insts = append(insts, xwInst{pc: start, next: pos + 5, target: t, kind: xwJMP})
			pos += 5
			continue
		}

		// Conditional rel32 Jcc (0F 80..8F)
		if b0 == 0x0F && pos+6 <= len(code)-1 && code[pos+1] >= 0x80 && code[pos+1] <= 0x8F {
			rel := int32(binary.LittleEndian.Uint32(code[pos+2 : pos+6]))
			t := pos + 6 + int(rel)
			if t < 0 || t >= len(code) {
				return fmt.Errorf("%w: pc=%d out-of-bounds Jcc target %d", ErrVerifyRejected, start, t)
			}
			cond := code[pos+1] & 0x0F
			if !x64AllowedCond(cond) {
				return fmt.Errorf("%w: pc=%d forbidden wire Jcc cond %#x", ErrVerifyRejected, start, cond)
			}
			insts = append(insts, xwInst{
				pc:     start,
				next:   pos + 6,
				target: t,
				kind:   xwJcc,
				cond:   cond,
				isJL:   cond == x64CondL,
				isBack: t <= start,
			})
			pos += 6
			continue
		}

		// Require explicit REX prefix (0x40..0x4F) and reject embedded RET / other opcodes.
		if b0 < 0x40 || b0 > 0x4F {
			return fmt.Errorf("%w: pc=%d forbidden/unexpected AMD64 wire byte %#02x", ErrVerifyRejected, start, b0)
		}
		rexR := (b0 >> 2) & 1
		rexX := (b0 >> 1) & 1
		rexB := b0 & 1
		pos++
		if pos >= len(code)-1 {
			return fmt.Errorf("%w: pc=%d truncated REX instruction", ErrVerifyRejected, start)
		}
		op := code[pos]
		pos++

		// mov rd, imm64 (REX.W + B8..BF + imm64)
		if op >= 0xB8 && op <= 0xBF {
			rd := (rexB << 3) | (op - 0xB8)
			if !x64AllowedReg(rd) || rd == x64RDI {
				return fmt.Errorf("%w: pc=%d forbidden mov imm64 dst R%d", ErrVerifyRejected, start, rd)
			}
			if pos+8 > len(code)-1 {
				return fmt.Errorf("%w: pc=%d truncated mov imm64", ErrVerifyRejected, start)
			}
			pos += 8
			insts = append(insts, xwInst{pc: start, next: pos, kind: xwMovImm, dst: rd})
			continue
		}

		// Two-byte opcode (0F xx)
		if op == 0x0F {
			if pos >= len(code)-1 {
				return fmt.Errorf("%w: pc=%d truncated 0F opcode", ErrVerifyRejected, start)
			}
			op2 := code[pos]
			// BSWAP rd (0F C8..CF)
			if op2 >= 0xC8 && op2 <= 0xCF {
				rd := (rexB << 3) | (op2 - 0xC8)
				if !x64AllowedReg(rd) || rd == x64RDI {
					return fmt.Errorf("%w: pc=%d forbidden BSWAP R%d", ErrVerifyRejected, start, rd)
				}
				pos++
				insts = append(insts, xwInst{pc: start, next: pos, kind: xwALU, dst: rd})
				continue
			}
			if pos+2 > len(code)-1 {
				return fmt.Errorf("%w: pc=%d truncated 0F opcode", ErrVerifyRejected, start)
			}
			mod := code[pos+1] >> 6
			reg := (rexR << 3) | ((code[pos+1] >> 3) & 7)
			rm := (rexB << 3) | (code[pos+1] & 7)
			pos += 2
			// MOVZX r64, byte ptr [R9 + idx*1] (0F B6 SIB)
			if op2 == 0xB6 && mod == 0 && (rm&7) == 4 {
				if pos >= len(code)-1 {
					return fmt.Errorf("%w: pc=%d truncated MOVZX SIB", ErrVerifyRejected, start)
				}
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				scale := sib >> 6
				if !x64AllowedReg(reg) || reg == x64RDI || !x64AllowedReg(base) || !x64AllowedReg(idx) || scale != 0 {
					return fmt.Errorf("%w: pc=%d invalid MOVZX byte SIB reg=R%d base=R%d idx=R%d scale=%d", ErrVerifyRejected, start, reg, base, idx, scale)
				}
				insts = append(insts, xwInst{pc: start, next: pos, kind: xwLoadZXByteSIB, dst: reg, src: base, idx: idx})
				continue
			}
			if mod != 3 || !x64AllowedReg(reg) || !x64AllowedReg(rm) {
				return fmt.Errorf("%w: pc=%d invalid 0F modrm", ErrVerifyRejected, start)
			}
			switch {
			case op2 >= 0x90 && op2 <= 0x9F:
				if !x64AllowedCond(op2 & 0x0F) {
					return fmt.Errorf("%w: pc=%d forbidden wire SETcc cond %#x", ErrVerifyRejected, start, op2&0x0F)
				}
				if rm == x64RDI {
					return fmt.Errorf("%w: pc=%d SETcc writes RDI", ErrVerifyRejected, start)
				}
				insts = append(insts, xwInst{pc: start, next: pos, kind: xwALU, dst: rm})
			case op2 == 0xB6:
				if reg == x64RDI {
					return fmt.Errorf("%w: pc=%d MOVZX writes RDI", ErrVerifyRejected, start)
				}
				insts = append(insts, xwInst{pc: start, next: pos, kind: xwALU, dst: reg})
			default:
				return fmt.Errorf("%w: pc=%d forbidden 0F opcode %#02x", ErrVerifyRejected, start, op2)
			}
			continue
		}

		if pos >= len(code)-1 {
			return fmt.Errorf("%w: pc=%d missing ModRM", ErrVerifyRejected, start)
		}
		m := code[pos]
		pos++
		mod := m >> 6
		reg := (rexR << 3) | ((m >> 3) & 7)
		rm := (rexB << 3) | (m & 7)

		inst := xwInst{pc: start, kind: xwOther}
		switch op {
		case 0x01: // ADD rm, reg
			if mod != 3 || !x64AllowedReg(reg) || !x64AllowedReg(rm) || rm == x64RDI {
				return fmt.Errorf("%w: pc=%d invalid ADD", ErrVerifyRejected, start)
			}
			inst.kind = xwAddRR
			inst.dst, inst.src = rm, reg
		case 0x29: // SUB rm, reg
			if mod != 3 || !x64AllowedReg(reg) || !x64AllowedReg(rm) || rm == x64RDI {
				return fmt.Errorf("%w: pc=%d invalid SUB", ErrVerifyRejected, start)
			}
			inst.kind = xwSubRR
			inst.dst, inst.src = rm, reg
		case 0x09, 0x21, 0x31: // OR / AND / XOR rm, reg
			if mod != 3 || !x64AllowedReg(reg) || !x64AllowedReg(rm) || rm == x64RDI {
				return fmt.Errorf("%w: pc=%d invalid ALU op %#02x", ErrVerifyRejected, start, op)
			}
			inst.kind = xwALU
			inst.dst = rm
		case 0x39: // CMP rm, reg
			if mod != 3 || !x64AllowedReg(reg) || !x64AllowedReg(rm) {
				return fmt.Errorf("%w: pc=%d invalid CMP", ErrVerifyRejected, start)
			}
			inst.kind = xwCmpRR
			inst.dst, inst.src = rm, reg
			if rm == x64RSI && reg == x64R8 && prevLoopInc1 == start-4 {
				validLoopCmps = append(validLoopCmps, start)
			}
			if rm == x64R9 && reg == x64R8 && prevLoopAdd1R9 == start-4 && prevLoopCopyR9 == start-7 && prevLoopInc2 == start-11 {
				validLoopCmps = append(validLoopCmps, start)
			}
			if rm == x64R13 && reg == x64R15 && prevCopyIncR13 == start-4 {
				validCopyCmps = append(validCopyCmps, start)
			}
		case 0x85: // TEST rm, reg
			if mod != 3 || !x64AllowedReg(reg) || !x64AllowedReg(rm) {
				return fmt.Errorf("%w: pc=%d invalid TEST", ErrVerifyRejected, start)
			}
			if rm == x64RDX && reg == x64RDX {
				inst.kind = xwTestRDX
			} else {
				inst.kind = xwOther
			}
		case 0xF7: // MUL r64 (REX.W F7 /4)
			if mod != 3 || ((m>>3)&7) != 4 || !x64AllowedReg(rm) {
				return fmt.Errorf("%w: pc=%d invalid 0xF7 op", ErrVerifyRejected, start)
			}
			inst.kind = xwMulRDX
			inst.src = rm
		case 0x83: // ADD rm, imm8
			if mod != 3 || ((m>>3)&7) != 0 || !x64AllowedReg(rm) || rm == x64RDI || pos >= len(code)-1 {
				return fmt.Errorf("%w: pc=%d invalid 0x83 op", ErrVerifyRejected, start)
			}
			imm := code[pos]
			pos++
			if rm == x64RSI && imm == 1 {
				prevLoopInc1 = start
			}
			if rm == x64RSI && imm == 2 {
				prevLoopInc2 = start
			}
			if rm == x64R9 && imm == 1 {
				prevLoopAdd1R9 = start
			}
			if rm == x64R13 && imm == 1 {
				prevCopyIncR13 = start
			}
			inst.kind = xwAddImm
			inst.dst = rm
		case 0xC1, 0xD3: // SHL/SHR/SAR imm8 / CL
			sub := (m >> 3) & 7
			if mod != 3 || (sub != 4 && sub != 5 && sub != 7) || !x64AllowedReg(rm) || rm == x64RDI {
				return fmt.Errorf("%w: pc=%d invalid shift op", ErrVerifyRejected, start)
			}
			if op == 0xC1 {
				if pos >= len(code)-1 {
					return fmt.Errorf("%w: pc=%d truncated shift imm", ErrVerifyRejected, start)
				}
				pos++
			}
			inst.kind = xwALU
			inst.dst = rm
		case 0x88: // MOV byte ptr [base + idx*1], rs8 or [base + disp32], rs8
			if mod == 2 {
				if !x64AllowedReg(reg) || !x64AllowedReg(rm) || pos+4 > len(code)-1 {
					return fmt.Errorf("%w: pc=%d invalid MOV byte disp32", ErrVerifyRejected, start)
				}
				disp := binary.LittleEndian.Uint32(code[pos : pos+4])
				pos += 4
				inst.kind = xwStoreOutBDisp
				inst.dst, inst.src, inst.disp = rm, reg, disp
				break
			}
			if mod != 0 || (m&7) != 4 || pos >= len(code)-1 {
				return fmt.Errorf("%w: pc=%d invalid MOV byte", ErrVerifyRejected, start)
			}
			sib := code[pos]
			pos++
			base := (rexB << 3) | (sib & 7)
			idx := (rexX << 3) | ((sib >> 3) & 7)
			scale := sib >> 6
			if !x64AllowedReg(reg) || !x64AllowedReg(base) || !x64AllowedReg(idx) || scale != 0 {
				return fmt.Errorf("%w: pc=%d forbidden MOV byte SIB", ErrVerifyRejected, start)
			}
			inst.kind = xwStoreBSIB
			inst.dst, inst.src, inst.idx = base, reg, idx
		case 0x8B, 0x89: // MOV load / store
			if !x64AllowedReg(reg) {
				return fmt.Errorf("%w: pc=%d forbidden MOV reg R%d", ErrVerifyRejected, start, reg)
			}
			if mod == 3 {
				if !x64AllowedReg(rm) {
					return fmt.Errorf("%w: pc=%d forbidden MOV rm R%d", ErrVerifyRejected, start, rm)
				}
				if op == 0x8B {
					if reg == x64RDI {
						return fmt.Errorf("%w: pc=%d MOV writes immutable RDI", ErrVerifyRejected, start)
					}
					inst.kind = xwMovRR
					inst.dst, inst.src = reg, rm
				} else {
					if rm == x64RDI {
						return fmt.Errorf("%w: pc=%d MOV writes immutable RDI", ErrVerifyRejected, start)
					}
					if rm == x64R9 && reg == x64RSI {
						prevLoopCopyR9 = start
					}
					inst.kind = xwMovRR
					inst.dst, inst.src = rm, reg
				}
			} else if mod == 2 {
				if !x64AllowedReg(rm) || pos+4 > len(code)-1 {
					return fmt.Errorf("%w: pc=%d invalid MOV disp32", ErrVerifyRejected, start)
				}
				disp := binary.LittleEndian.Uint32(code[pos : pos+4])
				pos += 4
				if op == 0x8B {
					if reg == x64RDI {
						return fmt.Errorf("%w: pc=%d load into immutable RDI", ErrVerifyRejected, start)
					}
					inst.kind = xwLoadArgs
					inst.dst, inst.src, inst.disp = reg, rm, disp
				} else {
					if (b0 & 0x08) == 0 {
						inst.kind = xwStoreOutWDisp
					} else {
						inst.kind = xwStoreArgs
					}
					inst.dst, inst.src, inst.disp = rm, reg, disp
				}
			} else if mod == 0 && (m&7) == 4 {
				if pos >= len(code)-1 {
					return fmt.Errorf("%w: pc=%d missing SIB byte", ErrVerifyRejected, start)
				}
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				scale := sib >> 6
				if !x64AllowedReg(base) || !x64AllowedReg(idx) || (scale != 2 && scale != 3) {
					return fmt.Errorf("%w: pc=%d forbidden SIB base=R%d idx=R%d scale=%d", ErrVerifyRejected, start, base, idx, scale)
				}
				if op == 0x8B {
					if reg == x64RDI {
						return fmt.Errorf("%w: pc=%d SIB load into RDI", ErrVerifyRejected, start)
					}
					if scale == 2 {
						inst.kind = xwLoadDWordSIB
					} else {
						inst.kind = xwLoadIdx8SIB
					}
					inst.dst, inst.src, inst.idx = reg, base, idx
				} else {
					if scale != 2 && scale != 3 {
						return fmt.Errorf("%w: pc=%d forbidden SIB store scale=%d", ErrVerifyRejected, start, scale)
					}
					if scale == 3 {
						inst.kind = xwStoreQSIB
					} else {
						inst.kind = xwStoreWSIB
					}
					inst.dst, inst.src, inst.idx = base, reg, idx
				}
			} else {
				return fmt.Errorf("%w: pc=%d unsupported MOV mod=%d", ErrVerifyRejected, start, mod)
			}
		default:
			return fmt.Errorf("%w: pc=%d forbidden AMD64 wire opcode %#02x", ErrVerifyRejected, start, op)
		}
		inst.next = pos
		insts = append(insts, inst)
	}

	// Verify exact CFG targets and bounded guarded backward branches.
	retPC := len(code) - 1
	backCount := 0
	copyBackCount := 0
	for _, ins := range insts {
		if ins.kind != xwJMP && ins.kind != xwJcc {
			continue
		}
		if ins.target != retPC && (ins.target < 0 || ins.target >= len(validTarget) || !validTarget[ins.target]) {
			return fmt.Errorf("%w: pc=%d branch target %d not on instruction boundary", ErrVerifyRejected, ins.pc, ins.target)
		}
		if ins.isBack {
			isValidCmp := false
			for _, cpc := range validLoopCmps {
				if cpc == ins.pc-3 {
					isValidCmp = true
					break
				}
			}
			isValidCopyCmp := false
			for _, cpc := range validCopyCmps {
				if cpc == ins.pc-3 && ins.target < ins.pc-7 {
					isValidCopyCmp = true
					ti := offsetToIdx[ins.target]
					ci := offsetToIdx[ins.pc-7]
					for k := ti; k < ci; k++ {
						ki := insts[k]
						if ki.kind != xwCmpRR && ki.kind != xwTestRDX && ki.kind != xwJMP && ki.kind != xwJcc &&
							ki.kind != xwStoreArgs && ki.kind != xwStoreOutBDisp && ki.kind != xwStoreOutWDisp &&
							ki.kind != xwStoreBSIB && ki.kind != xwStoreWSIB && ki.kind != xwStoreQSIB &&
							(ki.dst == x64R13 || ki.dst == x64R15) {
							isValidCopyCmp = false
							break
						}
					}
					break
				}
			}
			if isValidCopyCmp && ins.isJL {
				copyBackCount++
				if copyBackCount > MaxCols {
					return fmt.Errorf("%w: pc=%d too many copy backward branches", ErrVerifyRejected, ins.pc)
				}
			} else {
				backCount++
				if backCount > 2 || !ins.isJL || !isValidCmp {
					return fmt.Errorf("%w: pc=%d unguarded or excessive backward branch", ErrVerifyRejected, ins.pc)
				}
			}
		}
	}

	// Sound forward abstract provenance + bounds-check dominance fixpoint.
	type xwState struct {
		regs          [16]wireProv
		lastCmp       uint8 // 0=none, 1=posLeCap, 2=rowLeRem
		lastTestRDX   bool
		mulHiZero     bool
		posLeCap      bool
		boundsChecked bool
	}
	joinState := func(dst *xwState, src xwState) bool {
		changed := false
		for i := range dst.regs {
			m := wireProvMeet(dst.regs[i], src.regs[i])
			if m != dst.regs[i] {
				dst.regs[i] = m
				changed = true
			}
		}
		if dst.lastCmp != src.lastCmp {
			dst.lastCmp = 0
			changed = true
		}
		if dst.lastTestRDX && !src.lastTestRDX {
			dst.lastTestRDX = false
			changed = true
		}
		if dst.mulHiZero && !src.mulHiZero {
			dst.mulHiZero = false
			changed = true
		}
		if dst.posLeCap && !src.posLeCap {
			dst.posLeCap = false
			changed = true
		}
		if dst.boundsChecked && !src.boundsChecked {
			dst.boundsChecked = false
			changed = true
		}
		return changed
	}

	n := len(insts)
	states := make([]xwState, n)
	visited := make([]bool, n)
	if n > 0 {
		visited[0] = true
		states[0].regs[x64RDI] = wProvArgs
	}
	propagateOff := func(off int, st xwState) bool {
		if off == retPC || off < 0 || off >= len(offsetToIdx) {
			return false
		}
		ti := offsetToIdx[off]
		if ti < 0 || ti >= n {
			return false
		}
		if !visited[ti] {
			visited[ti] = true
			states[ti] = st
			return true
		}
		return joinState(&states[ti], st)
	}

	changed := true
	converged := false
	for iter := 0; iter < 64; iter++ {
		if !changed {
			converged = true
			break
		}
		changed = false
		for i := 0; i < n; i++ {
			if !visited[i] {
				continue
			}
			ins := insts[i]
			st := states[i]
			prevCmp := st.lastCmp
			prevTestRDX := st.lastTestRDX
			st.lastCmp = 0
			st.lastTestRDX = false

			switch ins.kind {
			case xwJMP:
				if propagateOff(ins.target, st) {
					changed = true
				}
			case xwTestRDX:
				st.lastTestRDX = true
				if propagateOff(ins.next, st) {
					changed = true
				}
			case xwMulRDX:
				if st.regs[x64RAX] == wProvOutPos || st.regs[x64RDX] == wProvOutPos {
					st.posLeCap = false
					st.boundsChecked = false
				}
				st.regs[x64RDX] = wProvNone
				if !isWirePtrProv(st.regs[x64RAX]) && st.regs[x64RAX] != wProvConflict &&
					!isWirePtrProv(st.regs[ins.src]) && st.regs[ins.src] != wProvConflict {
					st.regs[x64RAX] = wProvOutTotal
				} else {
					st.regs[x64RAX] = wProvNone
				}
				st.mulHiZero = false
				if propagateOff(ins.next, st) {
					changed = true
				}
			case xwJcc:
				fallSt := st
				if ins.cond == x64CondNE && prevTestRDX {
					fallSt.mulHiZero = true
				}
				if ins.cond == 0x7 { // JA (unsigned >)
					if prevCmp == 1 {
						fallSt.posLeCap = true
					} else if prevCmp == 2 {
						fallSt.boundsChecked = true
					}
				}
				if propagateOff(ins.next, fallSt) {
					changed = true
				}
				if propagateOff(ins.target, st) {
					changed = true
				}
			case xwMovImm, xwALU, xwLoadZXByteSIB, xwLoadDWordSIB, xwLoadIdx8SIB:
				if st.regs[ins.dst] == wProvOutPos {
					st.posLeCap = false
					st.boundsChecked = false
				}
				st.regs[ins.dst] = wProvNone
				if propagateOff(ins.next, st) {
					changed = true
				}
			case xwMovRR:
				if st.regs[ins.dst] == wProvOutPos && st.regs[ins.src] != wProvOutElem {
					st.posLeCap = false
					st.boundsChecked = false
				}
				st.regs[ins.dst] = st.regs[ins.src]
				if propagateOff(ins.next, st) {
					changed = true
				}
			case xwAddImm:
				p := st.regs[ins.dst]
				switch p {
				case wProvOutPtr, wProvOutElem:
					st.regs[ins.dst] = wProvOutElem
				case wProvAuxPtr, wProvAuxElem:
					st.regs[ins.dst] = wProvAuxElem
				case wProvOutPos:
					st.regs[ins.dst] = wProvNone
					st.posLeCap = false
					st.boundsChecked = false
				case wProvNone, wProvOutCap, wProvOutRem, wProvOutTotal:
					st.regs[ins.dst] = wProvNone
				default:
					st.regs[ins.dst] = wProvConflict
				}
				if propagateOff(ins.next, st) {
					changed = true
				}
			case xwAddRR:
				pd, ps := st.regs[ins.dst], st.regs[ins.src]
				isValD := !isWirePtrProv(pd) && pd != wProvConflict
				isValS := !isWirePtrProv(ps) && ps != wProvConflict
				if pd == wProvOutPos && ps != wProvOutPtr && ps != wProvOutElem {
					st.posLeCap = false
					st.boundsChecked = false
				}
				switch {
				case (pd == wProvOutPtr || pd == wProvOutElem) && isValS:
					st.regs[ins.dst] = wProvOutElem
				case isValD && (ps == wProvOutPtr || ps == wProvOutElem):
					st.regs[ins.dst] = wProvOutElem
				case (pd == wProvAuxPtr || pd == wProvAuxElem) && isValS:
					st.regs[ins.dst] = wProvAuxElem
				case isValD && (ps == wProvAuxPtr || ps == wProvAuxElem):
					st.regs[ins.dst] = wProvAuxElem
				case isValD && isValS:
					st.regs[ins.dst] = wProvNone
				default:
					st.regs[ins.dst] = wProvConflict
				}
				if propagateOff(ins.next, st) {
					changed = true
				}
			case xwSubRR:
				pd, ps := st.regs[ins.dst], st.regs[ins.src]
				if pd == wProvOutPos {
					st.posLeCap = false
					st.boundsChecked = false
				}
				if pd == wProvOutCap && ps == wProvOutPos && st.posLeCap {
					st.regs[ins.dst] = wProvOutRem
				} else if !isWirePtrProv(pd) && pd != wProvConflict && !isWirePtrProv(ps) && ps != wProvConflict {
					st.regs[ins.dst] = wProvNone
				} else {
					st.regs[ins.dst] = wProvConflict
				}
				if propagateOff(ins.next, st) {
					changed = true
				}
			case xwCmpRR:
				pd, ps := st.regs[ins.dst], st.regs[ins.src]
				if pd == wProvOutPos && ps == wProvOutCap {
					st.lastCmp = 1
				} else if !isWirePtrProv(pd) && pd != wProvConflict && ps == wProvOutRem {
					st.lastCmp = 2
				}
				if propagateOff(ins.next, st) {
					changed = true
				}
			case xwLoadArgs:
				if st.regs[ins.dst] == wProvOutPos {
					st.posLeCap = false
					st.boundsChecked = false
				}
				if st.regs[ins.src] == wProvArgs {
					if pt, ok := wireArgsPtrProv(ins.disp); ok {
						st.regs[ins.dst] = pt
						if pt == wProvOutPos {
							st.posLeCap = false
							st.boundsChecked = false
						}
					} else {
						st.regs[ins.dst] = wProvNone
					}
				} else {
					st.regs[ins.dst] = wProvNone
				}
				if propagateOff(ins.next, st) {
					changed = true
				}
			case xwOther, xwStoreArgs, xwStoreOutBDisp, xwStoreOutWDisp, xwStoreBSIB, xwStoreWSIB, xwStoreQSIB:
				if propagateOff(ins.next, st) {
					changed = true
				}
			}
		}
	}
	if !converged {
		return fmt.Errorf("%w: AMD64 wire provenance fixpoint did not converge", ErrVerifyRejected)
	}

	// Verify every memory access and bounds-check dominance.
	for i := 0; i < n; i++ {
		ins := insts[i]
		isMem := ins.kind == xwLoadArgs || ins.kind == xwStoreArgs || ins.kind == xwStoreOutBDisp || ins.kind == xwStoreOutWDisp ||
			ins.kind == xwLoadZXByteSIB || ins.kind == xwLoadDWordSIB || ins.kind == xwLoadIdx8SIB ||
			ins.kind == xwStoreBSIB || ins.kind == xwStoreWSIB || ins.kind == xwStoreQSIB
		if !isMem {
			continue
		}
		if !visited[i] {
			return fmt.Errorf("%w: pc=%d unreachable memory instruction forbidden", ErrVerifyRejected, ins.pc)
		}
		st := states[i]
		switch ins.kind {
		case xwLoadArgs:
			if st.regs[ins.src] != wProvArgs || !isWireArgsReadOff(ins.disp) {
				return fmt.Errorf("%w: pc=%d forbidden load [R%d+%d] (prov=%d)", ErrVerifyRejected, ins.pc, ins.src, ins.disp, st.regs[ins.src])
			}
		case xwStoreArgs:
			if st.regs[ins.dst] == wProvOutElem {
				if isWirePtrProv(st.regs[ins.src]) || st.regs[ins.src] == wProvConflict {
					return fmt.Errorf("%w: pc=%d output store disp leaks pointer R%d", ErrVerifyRejected, ins.pc, ins.src)
				}
				if !st.boundsChecked {
					return fmt.Errorf("%w: pc=%d output store disp missing dominating bounds check", ErrVerifyRejected, ins.pc)
				}
				break
			}
			if st.regs[ins.dst] != wProvArgs || !isWireArgsWriteOff(ins.disp) {
				return fmt.Errorf("%w: pc=%d forbidden store [R%d+%d] (prov=%d)", ErrVerifyRejected, ins.pc, ins.dst, ins.disp, st.regs[ins.dst])
			}
			if isWirePtrProv(st.regs[ins.src]) || st.regs[ins.src] == wProvConflict {
				return fmt.Errorf("%w: pc=%d store leaks pointer R%d", ErrVerifyRejected, ins.pc, ins.src)
			}
		case xwStoreOutBDisp, xwStoreOutWDisp:
			if st.regs[ins.dst] != wProvOutElem {
				return fmt.Errorf("%w: pc=%d output disp store forbidden base R%d (prov=%d)", ErrVerifyRejected, ins.pc, ins.dst, st.regs[ins.dst])
			}
			if isWirePtrProv(st.regs[ins.src]) || st.regs[ins.src] == wProvConflict {
				return fmt.Errorf("%w: pc=%d output disp store leaks pointer R%d", ErrVerifyRejected, ins.pc, ins.src)
			}
			if !st.boundsChecked {
				return fmt.Errorf("%w: pc=%d output disp store missing dominating bounds check", ErrVerifyRejected, ins.pc)
			}
		case xwLoadZXByteSIB:
			if (st.regs[ins.src] != wProvNullPtr && st.regs[ins.src] != wProvAuxElem) || isWirePtrProv(st.regs[ins.idx]) || st.regs[ins.idx] == wProvConflict {
				return fmt.Errorf("%w: pc=%d forbidden MOVZX byte [R%d+R%d] (prov=%d)", ErrVerifyRejected, ins.pc, ins.src, ins.idx, st.regs[ins.src])
			}
		case xwLoadDWordSIB:
			if (st.regs[ins.src] != wProvSelPtr && st.regs[ins.src] != wProvAuxElem) || isWirePtrProv(st.regs[ins.idx]) || st.regs[ins.idx] == wProvConflict {
				return fmt.Errorf("%w: pc=%d forbidden dword load [R%d+R%d*4] (prov=%d)", ErrVerifyRejected, ins.pc, ins.src, ins.idx, st.regs[ins.src])
			}
		case xwLoadIdx8SIB:
			if (st.regs[ins.src] != wProvColPtr && st.regs[ins.src] != wProvAuxPtr && st.regs[ins.src] != wProvAuxElem) || isWirePtrProv(st.regs[ins.idx]) || st.regs[ins.idx] == wProvConflict {
				return fmt.Errorf("%w: pc=%d forbidden qword load [R%d+R%d*8] (prov=%d)", ErrVerifyRejected, ins.pc, ins.src, ins.idx, st.regs[ins.src])
			}
		case xwStoreBSIB, xwStoreWSIB, xwStoreQSIB:
			if st.regs[ins.dst] != wProvOutElem || isWirePtrProv(st.regs[ins.idx]) || st.regs[ins.idx] == wProvConflict {
				return fmt.Errorf("%w: pc=%d output store forbidden base R%d (prov=%d)", ErrVerifyRejected, ins.pc, ins.dst, st.regs[ins.dst])
			}
			if isWirePtrProv(st.regs[ins.src]) || st.regs[ins.src] == wProvConflict {
				return fmt.Errorf("%w: pc=%d output store leaks pointer R%d", ErrVerifyRejected, ins.pc, ins.src)
			}
			if !st.boundsChecked {
				return fmt.Errorf("%w: pc=%d output store missing dominating OutPos+rowBytes<=OutCap bounds check", ErrVerifyRejected, ins.pc)
			}
		}
	}
	return nil
}
