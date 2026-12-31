package exprjit

import "fmt"

func (a *a64Asm) umulh(rd, rn, rm uint32) {
	a.emit(0x9BC07C00 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31))
}
func (a *a64Asm) strXIdx(rt, rn, rm uint32) {
	a.emit(0xF8206800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31))
}
func (a *a64Asm) sturB(rt, rn, off uint32) {
	a.emit(0x38000000 | ((off & 0x1FF) << 12) | ((rn & 31) << 5) | (rt & 31))
}
func (a *a64Asm) sturH(rt, rn, off uint32) {
	a.emit(0x78000000 | ((off & 0x1FF) << 12) | ((rn & 31) << 5) | (rt & 31))
}
func (a *a64Asm) sturW(rt, rn, off uint32) {
	a.emit(0xB8000000 | ((off & 0x1FF) << 12) | ((rn & 31) << 5) | (rt & 31))
}
func (a *a64Asm) sturX(rt, rn, off uint32) {
	a.emit(0xF8000000 | ((off & 0x1FF) << 12) | ((rn & 31) << 5) | (rt & 31))
}

func fixedWireRowBytes(specs []WireColSpec) uint64 {
	total := uint64(7)
	for _, s := range specs {
		switch s.Kind {
		case WireColInt4:
			total += 8
		case WireColInt2:
			total += 6
		case WireColBool, WireColBoolText:
			total += 5
		case WireColUUID16, WireColUUID16Biased:
			total += 20
		default:
			total += 12
		}
	}
	return total
}

func prebakeWireHeader64(rowBytes uint64, numCols uint16) uint64 {
	rb := uint32(rowBytes - 1)
	be32RowLen := ((rb & 0xFF) << 24) | ((rb & 0xFF00) << 8) | ((rb & 0xFF0000) >> 8) | (rb >> 24)
	be16Cols := ((uint32(numCols) & 0xFF) << 8) | ((uint32(numCols) >> 8) & 0xFF)
	return uint64('D') | (uint64(be32RowLen) << 8) | (uint64(be16Cols) << 40)
}

// EmitARM64WireBinaryNoNull compiles fixed-width non-NULL PGv3 binary DataRow ('D')
// framing into verified ARM64 machine code with:
//   - Single upfront overflow-safe bounds check (UMULH + MUL <= OutCap - OutPos)
//   - Updated OutPos stored once at loop exit (never mutated inside the loop)
//   - Hoisted column base pointers in callee-saved X19..X26
//   - Pre-baked 64-bit PGv3 header ('D' + be32(rowBytes-1) + be16(numCols)) and BE32 lengths
//   - Constant-offset STUR stores relative to cursor (zero serial ADD chain per field!)
//   - Separate SelCount == 0 (2x unrolled sequential + odd tail) vs SelCount > 0 loops
//   - Single 64-bit REV64 + STURX per int64/float64 column payload.
func EmitARM64WireBinaryNoNull(specs []WireColSpec) ([]uint32, []byte, error) {
	if err := validateNativeWireNoNullSpecs(specs); err != nil {
		return nil, nil, err
	}
	rowBytes := fixedWireRowBytes(specs)
	if rowBytes > 0xFFFF {
		return nil, nil, fmt.Errorf("%w: fixed wire rowBytes %d exceeds imm16", ErrUnsupported, rowBytes)
	}

	var a a64Asm
	var oobBranches []int

	// Register plan (X0 immutable; X19..X26 saved/restored by callJITCode):
	//   X0  = argsPtr
	//   X1  = loopIdx
	//   X2  = loopCount (SelCount > 0 ? SelCount : RowCount)
	//   X3  = outPtr / hoisted be32(8) after cursor init
	//   X4  = outCap / hoisted be32(1) after bounds check
	//   X5  = outPos (saved, updated with totalBytes once after loop)
	//   X6  = rowIdx
	//   X7  = cursor (outPtr + outPos)
	//   X8  = rowCount (for SelIndices[X1] < RowCount)
	//   X9  = selPtr (in selected mode) / scratch
	//   X10..X12 = scratch
	//   X13 = pre-baked hdr64, X14 = 1, X15 = totalBytes (across loop -> single OutPos write)
	//   X19..X26 = hoisted column base pointers (first 8 columns)
	const (
		rOutPtr uint32 = 3
		rOutCap uint32 = 4
		rOutPos uint32 = 5
		rRow    uint32 = 6
		rCur    uint32 = 7
		rRowCnt uint32 = 8
		rSelPtr uint32 = 9
		rTmpA   uint32 = 10
		rTmpB   uint32 = 11
		rTmpC   uint32 = 12
		rHdr64  uint32 = 13
		rOne    uint32 = 14
		rTotal  uint32 = 15
		rBE8    uint32 = 3
		rBE1    uint32 = 4
	)
	colPtrPool := [8]uint32{19, 20, 21, 22, 23, 24, 25, 26}
	var colBase [MaxCols]int8
	for i := range colBase {
		colBase[i] = -1
	}
	for i := range specs {
		if i < len(colPtrPool) {
			colBase[i] = int8(colPtrPool[i])
		}
	}

	a.movZ(rOne, 1, 0)
	a.ldrOff(rRowCnt, w64Args, offWireRowCount)
	a.ldrOff(w64LoopCnt, w64Args, offWireSelCount)
	hasSel := a.pos()
	a.cbnz(w64LoopCnt, 0)
	a.orr(w64LoopCnt, a64XZR, rRowCnt)
	a.patchCBNZ(hasSel, w64LoopCnt, a.pos())

	earlyRet := a.pos()
	a.cbz(w64LoopCnt, 0)

	// Load and check output buffer pointer & every column pointer.
	a.ldrOff(rOutPtr, w64Args, offWireOutPtr)
	a.ldrOff(rOutCap, w64Args, offWireOutCap)
	a.ldrOff(rOutPos, w64Args, offWireOutPos)
	oobBranches = append(oobBranches, a.pos())
	a.cbz(rOutPtr, 0)
	for i, s := range specs {
		dst := rTmpA
		if colBase[i] >= 0 {
			dst = uint32(colBase[i])
		}
		a.ldrOff(dst, w64Args, offWireColPtrs+uint32(i)*8)
		oobBranches = append(oobBranches, a.pos())
		a.cbz(dst, 0)
		if s.Kind == WireColUUID16 || s.Kind == WireColUUID16Biased {
			a.ldrOff(rTmpA, w64Args, offWireColAuxPtrs+uint32(i)*8)
			oobBranches = append(oobBranches, a.pos())
			a.cbz(rTmpA, 0)
		}
	}

	// Single upfront overflow-safe bounds check.
	a.cmp(rOutPos, rOutCap)
	oobBranches = append(oobBranches, a.pos())
	a.bCond(a64CondHI, 0)
	a.sub(rTmpA, rOutCap, rOutPos)
	a.movZ(rTmpB, uint32(rowBytes), 0)
	a.umulh(rTmpC, w64LoopCnt, rTmpB)
	oobBranches = append(oobBranches, a.pos())
	a.cbnz(rTmpC, 0)
	a.mul(rTotal, w64LoopCnt, rTmpB)
	a.cmp(rTotal, rTmpA)
	oobBranches = append(oobBranches, a.pos())
	a.bCond(a64CondHI, 0)

	// Compute cursor = OutPtr + OutPos once.
	a.add(rCur, rOutPtr, rOutPos)

	// Pre-bake BE32 length words (8 and 1) and full 7-byte header in rHdr64.
	a.movZ(rBE8, 8, 0)
	a.rev32(rBE8, rBE8)
	a.movZ(rBE1, 1, 0)
	a.rev32(rBE1, rBE1)
	a.loadImm64(rHdr64, int64(prebakeWireHeader64(rowBytes, uint16(len(specs)))))

	// emitRowAt emits one PGv3 DataRow starting at rCur + baseOff using STUR constant offsets.
	// Returns the final baseOff after the row (advances rCur only if a field would exceed imm9=255).
	emitRowAt := func(rowReg uint32, baseOff uint32) uint32 {
		off := baseOff
		if off+8 > 255 {
			a.addImm(rCur, rCur, off)
			off = 0
		}
		// Write 7-byte header ('D' + be32(rowBytes-1) + be16(numCols)) in one STURX;
		// column 0's BE32 length immediately overwrites byte 7 (rowBytes >= 12 > 8).
		a.sturX(rHdr64, rCur, off)
		off += 7

		for i, s := range specs {
			need := uint32(12)
			switch s.Kind {
			case WireColInt4:
				need = 8
			case WireColInt2:
				need = 6
			case WireColBool, WireColBoolText:
				need = 5
			case WireColUUID16, WireColUUID16Biased:
				need = 20
			}
			if off+need > 255 {
				a.addImm(rCur, rCur, off)
				off = 0
			}
			base := rTmpC
			if colBase[i] >= 0 {
				base = uint32(colBase[i])
			} else {
				a.ldrOff(rTmpC, w64Args, offWireColPtrs+uint32(i)*8)
			}
			a.ldrIdx8(rTmpA, base, rowReg)
			switch s.Kind {
			case WireColUUID16, WireColUUID16Biased:
				a.movZ(rTmpB, 16, 0)
				a.rev32(rTmpB, rTmpB)
				a.sturW(rTmpB, rCur, off)
				a.rev64(rTmpA, rTmpA)
				if s.Kind == WireColUUID16Biased {
					a.movZ(rTmpB, 0x80, 0)
					a.eor(rTmpA, rTmpA, rTmpB)
				}
				a.sturX(rTmpA, rCur, off+4)
				a.ldrOff(rTmpC, w64Args, offWireColAuxPtrs+uint32(i)*8)
				a.ldrIdx8(rTmpA, rTmpC, rowReg)
				a.rev64(rTmpA, rTmpA)
				if s.Kind == WireColUUID16Biased {
					a.movZ(rTmpB, 0x80, 0)
					a.eor(rTmpA, rTmpA, rTmpB)
				}
				a.sturX(rTmpA, rCur, off+12)
				off += 20
			case WireColInt64, WireColFloat64:
				a.sturW(rBE8, rCur, off)
				a.rev64(rTmpA, rTmpA)
				a.sturX(rTmpA, rCur, off+4)
				off += 12
			case WireColTimestamp64:
				a.sturW(rBE8, rCur, off)
				a.loadImm64(rTmpB, PGEpochUnixMicros)
				a.sub(rTmpA, rTmpA, rTmpB)
				a.rev64(rTmpA, rTmpA)
				a.sturX(rTmpA, rCur, off+4)
				off += 12
			case WireColInt4:
				a.movZ(rTmpB, 4, 0)
				a.rev32(rTmpB, rTmpB)
				a.sturW(rTmpB, rCur, off)
				a.rev32(rTmpA, rTmpA)
				a.sturW(rTmpA, rCur, off+4)
				off += 8
			case WireColInt2:
				a.movZ(rTmpB, 2, 0)
				a.rev32(rTmpB, rTmpB)
				a.sturW(rTmpB, rCur, off)
				a.rev32(rTmpA, rTmpA)
				a.lsrImm(rTmpA, rTmpA, 16)
				a.sturH(rTmpA, rCur, off+4)
				off += 6
			case WireColBool:
				a.sturW(rBE1, rCur, off)
				a.cmp(rTmpA, a64XZR)
				a.cset(rTmpB, a64CondNE)
				a.sturB(rTmpB, rCur, off+4)
				off += 5
			case WireColBoolText:
				a.sturW(rBE1, rCur, off)
				a.cmp(rTmpA, a64XZR)
				a.cset(rTmpB, a64CondNE)
				a.movZ(rTmpA, 't'-'f', 0)
				a.mul(rTmpB, rTmpB, rTmpA)
				a.addImm(rTmpB, rTmpB, 'f')
				a.sturB(rTmpB, rCur, off+4)
				off += 5
			}
		}
		return off
	}

	// Split SelCount == 0 (sequential 2x unrolled) vs SelCount > 0 (indexed) ONCE.
	a.movZ(w64Idx, 0, 0)
	a.ldrOff(rTmpA, w64Args, offWireSelCount)
	goSel := a.pos()
	a.cbnz(rTmpA, 0)

	// --- Sequential path (SelCount == 0) ---
	a.cmpImm(w64LoopCnt, 2)
	skipSeq2 := a.pos()
	a.bCond(a64CondLT, 0)

	seq2Head := a.pos()
	endOff := emitRowAt(w64Idx, 0)
	a.addImm(rRow, w64Idx, 1)
	endOff = emitRowAt(rRow, endOff)
	a.addImm(rCur, rCur, endOff)
	// Verified 2x loop advance: ADD X1, X1, #2; ADD X10, X1, #1; CMP X10, X2; B.LT seq2Head.
	a.addImm(w64Idx, w64Idx, 2)
	a.addImm(rTmpA, w64Idx, 1)
	a.cmp(rTmpA, w64LoopCnt)
	a.bCond(a64CondLT, seq2Head-a.pos())

	a.patchBCond(skipSeq2, a64CondLT, a.pos())
	// Optional 1-row odd tail.
	a.cmp(w64Idx, w64LoopCnt)
	skipSeqTail := a.pos()
	a.bCond(a64CondHS, 0)
	emitRowAt(w64Idx, 0)
	a.patchBCond(skipSeqTail, a64CondHS, a.pos())

	doneSeq := a.pos()
	a.b(0)

	// --- Selected path (SelCount > 0) ---
	a.patchCBNZ(goSel, rTmpA, a.pos())
	a.ldrOff(rSelPtr, w64Args, offWireSelIndicesPtr)
	oobBranches = append(oobBranches, a.pos())
	a.cbz(rSelPtr, 0)

	selHead := a.pos()
	a.ldrwIdx(rRow, rSelPtr, w64Idx)
	a.cmp(rRow, rRowCnt)
	oobBranches = append(oobBranches, a.pos())
	a.bCond(a64CondHS, 0)
	selEnd := emitRowAt(rRow, 0)
	a.addImm(rCur, rCur, selEnd)
	a.addImm(w64Idx, w64Idx, 1)
	a.cmp(w64Idx, w64LoopCnt)
	a.bCond(a64CondLT, selHead-a.pos())

	// Normal exit: update OutPos ONCE.
	a.patchB(doneSeq, a.pos())
	a.add(rOutPos, rOutPos, rTotal)
	a.strOff(rOutPos, w64Args, offWireOutPos)
	doneExit := a.pos()
	a.b(0)

	// OOB exit: preserve OutPos, set OOBFlag = 1.
	oobExit := a.pos()
	a.strOff(rOutPos, w64Args, offWireOutPos)
	a.strOff(rOne, w64Args, offWireOOBFlag)

	retPos := a.pos()
	a.patchCBZ(earlyRet, w64LoopCnt, retPos)
	a.patchB(doneExit, retPos)
	for _, bIdx := range oobBranches {
		w := a.words[bIdx]
		switch {
		case (w & 0xFF000000) == 0xB4000000:
			a.patchCBZ(bIdx, w&31, oobExit)
		case (w & 0xFF000000) == 0xB5000000:
			a.patchCBNZ(bIdx, w&31, oobExit)
		case (w & 0xFF000010) == 0x54000000:
			a.patchBCond(bIdx, w&15, oobExit)
		default:
			return nil, nil, fmt.Errorf("%w: unexpected OOB branch opcode %#08x", ErrVerifyRejected, w)
		}
	}
	a.emit(a64RET)

	return a.finalize(VerifyARM64WireCode, "arm64_wire_nonull")
}
