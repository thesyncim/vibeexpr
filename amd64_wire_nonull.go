package exprjit

func (a *x64Asm) storeOutBDisp(base, src uint8, disp uint32) {
	a.emit(rex(0, src, 0, base), 0x88, modrm(2, src, base))
	a.emitU32(disp)
}
func (a *x64Asm) storeOutWDisp(base, src uint8, disp uint32) {
	a.emit(rex(0, src, 0, base), 0x89, modrm(2, src, base))
	a.emitU32(disp)
}
func (a *x64Asm) storeOutQDisp(base, src uint8, disp uint32) {
	a.emit(rex(1, src, 0, base), 0x89, modrm(2, src, base))
	a.emitU32(disp)
}

// EmitAMD64WireBinaryNoNull compiles fixed-width non-NULL PGv3 binary DataRow ('D')
// framing into verified AMD64 machine code with:
//   - Single upfront overflow-safe bounds check (MUL + check RDX == 0 + <= OutCap - OutPos)
//   - Updated OutPos stored once at loop exit (never mutated inside the loop)
//   - Hoisted column base pointers in callee-saved RBX, R12, R15
//   - Pre-baked 64-bit PGv3 header and BE32 length words (8 / 1)
//   - Constant-displacement [R10 + disp32] stores (zero serial cursor ADD chain per field!)
//   - Separate SelCount == 0 (2x unrolled sequential + odd tail) vs SelCount > 0 loops
//   - Single 64-bit BSWAP64 + MOV qword per int64/float64 column payload.
func EmitAMD64WireBinaryNoNull(specs []WireColSpec) ([]byte, error) {
	if err := validateNativeWireNoNullSpecs(specs); err != nil {
		return nil, err
	}
	rowBytes := fixedWireRowBytes(specs)

	var a x64Asm
	var oobJumps []int

	basePool := [3]uint8{x64RBX, x64R12, x64R15}
	var colBase [MaxCols]int8
	for i := range colBase {
		colBase[i] = -1
	}
	for i := range specs {
		if i < len(basePool) {
			colBase[i] = int8(basePool[i])
		}
	}

	a.loadDisp32(x64R8, x64RDI, offWireSelCount)
	a.testRR(x64R8, x64R8)
	hasSel := a.jccRel32(x64CondNE)
	a.loadDisp32(x64R8, x64RDI, offWireRowCount)
	a.patchRel32(hasSel, len(a.b))

	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)

	a.loadDisp32(x64R10, x64RDI, offWireOutPos)

	// Defensive non-nil checks on OutPtr and every ColPtr (hoisting first 3 into RBX/R12/R15).
	a.loadDisp32(x64R9, x64RDI, offWireOutPtr)
	a.testRR(x64R9, x64R9)
	oobJumps = append(oobJumps, a.jccRel32(x64CondE))
	for i, s := range specs {
		dst := uint8(x64R9)
		if colBase[i] >= 0 {
			dst = uint8(colBase[i])
		}
		a.loadDisp32(dst, x64RDI, offWireColPtrs+uint32(i)*8)
		a.testRR(dst, dst)
		oobJumps = append(oobJumps, a.jccRel32(x64CondE))
		if s.Kind == WireColUUID16 || s.Kind == WireColUUID16Biased {
			a.loadDisp32(x64R9, x64RDI, offWireColAuxPtrs+uint32(i)*8)
			a.testRR(x64R9, x64R9)
			oobJumps = append(oobJumps, a.jccRel32(x64CondE))
		}
	}

	// Single upfront overflow-safe bounds check.
	a.loadDisp32(x64RAX, x64RDI, offWireOutCap)
	a.cmpRR(x64R10, x64RAX)
	oobJumps = append(oobJumps, a.jccRel32(x64CondA))
	a.subRR(x64RAX, x64R10)
	a.movRR(x64RCX, x64RAX)
	a.movRR(x64RAX, x64R8)
	a.movImm64(x64RDX, int64(rowBytes))
	a.emit(rex(1, 0, 0, 0), 0xF7, modrm(3, 4, x64RDX)) // MUL RDX
	a.testRR(x64RDX, x64RDX)
	oobJumps = append(oobJumps, a.jccRel32(x64CondNE))
	a.cmpRR(x64RAX, x64RCX)
	oobJumps = append(oobJumps, a.jccRel32(x64CondA))
	a.movRR(x64R13, x64RAX)

	// Turn R10 into cursor = OutPtr + OutPos once.
	a.loadDisp32(x64RCX, x64RDI, offWireOutPtr)
	a.addRR(x64R10, x64RCX)

	hdr64 := prebakeWireHeader64(rowBytes, uint16(len(specs)))
	be32Sixteen := uint32(0x10000000)
	be32Eight := uint32(0x08000000)
	be32Four := uint32(0x04000000)
	be32Two := uint32(0x02000000)
	be32One := uint32(0x01000000)

	emitRowAt := func(rowReg uint8, baseOff uint32) uint32 {
		off := baseOff
		a.movImm64(x64RAX, int64(hdr64))
		a.storeOutQDisp(x64R10, x64RAX, off)
		off += 7

		for i, s := range specs {
			base := uint8(x64R9)
			if colBase[i] >= 0 {
				base = uint8(colBase[i])
			} else {
				a.loadDisp32(x64R9, x64RDI, offWireColPtrs+uint32(i)*8)
			}
			a.loadIdx8(x64RAX, base, rowReg)
			switch s.Kind {
			case WireColUUID16, WireColUUID16Biased:
				a.movImm64(x64RDX, int64(be32Sixteen))
				a.storeOutWDisp(x64R10, x64RDX, off)
				a.bswap64(x64RAX)
				if s.Kind == WireColUUID16Biased {
					a.movImm64(x64RDX, 0x80)
					a.xorRR(x64RAX, x64RDX)
				}
				a.storeOutQDisp(x64R10, x64RAX, off+4)
				a.loadDisp32(x64R9, x64RDI, offWireColAuxPtrs+uint32(i)*8)
				a.loadIdx8(x64RAX, x64R9, rowReg)
				a.bswap64(x64RAX)
				if s.Kind == WireColUUID16Biased {
					a.movImm64(x64RDX, 0x80)
					a.xorRR(x64RAX, x64RDX)
				}
				a.storeOutQDisp(x64R10, x64RAX, off+12)
				off += 20
			case WireColInt64, WireColFloat64:
				a.movImm64(x64RDX, int64(be32Eight))
				a.storeOutWDisp(x64R10, x64RDX, off)
				a.bswap64(x64RAX)
				a.storeOutQDisp(x64R10, x64RAX, off+4)
				off += 12
			case WireColTimestamp64:
				a.movImm64(x64RDX, int64(be32Eight))
				a.storeOutWDisp(x64R10, x64RDX, off)
				a.movImm64(x64RDX, PGEpochUnixMicros)
				a.subRR(x64RAX, x64RDX)
				a.bswap64(x64RAX)
				a.storeOutQDisp(x64R10, x64RAX, off+4)
				off += 12
			case WireColInt4:
				a.movImm64(x64RDX, int64(be32Four))
				a.storeOutWDisp(x64R10, x64RDX, off)
				a.bswap32(x64RAX)
				a.storeOutWDisp(x64R10, x64RAX, off+4)
				off += 8
			case WireColInt2:
				a.movImm64(x64RDX, int64(be32Two))
				a.storeOutWDisp(x64R10, x64RDX, off)
				a.movRR(x64RDX, x64RAX)
				a.shrImm(x64RDX, 8)
				a.storeOutBDisp(x64R10, x64RDX, off+4)
				a.storeOutBDisp(x64R10, x64RAX, off+5)
				off += 6
			case WireColBool:
				a.movImm64(x64RDX, int64(be32One))
				a.storeOutWDisp(x64R10, x64RDX, off)
				a.testRR(x64RAX, x64RAX)
				a.setCC(x64CondNE, x64RAX)
				a.storeOutBDisp(x64R10, x64RAX, off+4)
				off += 5
			case WireColBoolText:
				a.movImm64(x64RDX, int64(be32One))
				a.storeOutWDisp(x64R10, x64RDX, off)
				a.xorRR(x64RDX, x64RDX)
				a.testRR(x64RAX, x64RAX)
				a.setCC(x64CondNE, x64RDX)
				a.xorRR(x64RAX, x64RAX)
				a.subRR(x64RAX, x64RDX)
				a.movImm64(x64RDX, 't'-'f')
				a.andRR(x64RAX, x64RDX)
				a.addImm8(x64RAX, 'f')
				a.storeOutBDisp(x64R10, x64RAX, off+4)
				off += 5
			}
		}
		return off
	}

	// Split SelCount == 0 (sequential 2x unrolled) vs SelCount > 0 (indexed) ONCE.
	a.xorRR(x64RSI, x64RSI)
	a.loadDisp32(x64RAX, x64RDI, offWireSelCount)
	a.testRR(x64RAX, x64RAX)
	goSel := a.jccRel32(x64CondNE)

	// --- Sequential path ---
	a.movImm64(x64R9, 2)
	a.cmpRR(x64R8, x64R9)
	skipSeq2 := a.jccRel32(x64CondL)

	seq2Head := len(a.b)
	endOff := emitRowAt(x64RSI, 0)
	a.movRR(x64R11, x64RSI)
	a.addImm1(x64R11)
	endOff = emitRowAt(x64R11, endOff)
	a.movImm64(x64RCX, int64(endOff))
	a.addRR(x64R10, x64RCX)
	// Verified 2x loop advance: ADD RSI, 2; MOV R9, RSI; ADD R9, 1; CMP R9, R8; JL seq2Head.
	a.addImm8(x64RSI, 2)
	a.movRR(x64R9, x64RSI)
	a.addImm1(x64R9)
	a.cmpRR(x64R9, x64R8)
	backSeq2 := a.jccRel32(x64CondL)
	a.patchRel32(backSeq2, seq2Head)

	a.patchRel32(skipSeq2, len(a.b))
	a.cmpRR(x64RSI, x64R8)
	skipSeqTail := a.jccRel32(x64CondGE)
	emitRowAt(x64RSI, 0)
	a.patchRel32(skipSeqTail, len(a.b))

	doneSeq := a.jmpRel32()

	// --- Selected path ---
	a.patchRel32(goSel, len(a.b))
	selHead := len(a.b)
	a.loadDisp32(x64R9, x64RDI, offWireSelIndicesPtr)
	a.testRR(x64R9, x64R9)
	oobJumps = append(oobJumps, a.jccRel32(x64CondE))
	a.loadDWordIdx(x64R11, x64R9, x64RSI)
	a.loadDisp32(x64RAX, x64RDI, offWireRowCount)
	a.cmpRR(x64R11, x64RAX)
	oobJumps = append(oobJumps, a.jccRel32(x64CondAE))
	selEnd := emitRowAt(x64R11, 0)
	a.movImm64(x64RCX, int64(selEnd))
	a.addRR(x64R10, x64RCX)
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	backSel := a.jccRel32(x64CondL)
	a.patchRel32(backSel, selHead)

	// Normal exit: update OutPos ONCE.
	a.patchRel32(doneSeq, len(a.b))
	a.loadDisp32(x64RAX, x64RDI, offWireOutPos)
	a.addRR(x64RAX, x64R13)
	a.storeDisp32(x64RDI, x64RAX, offWireOutPos)
	doneExit := a.jmpRel32()

	// OOB exit: preserve OutPos, set OOBFlag = 1.
	oobExit := len(a.b)
	a.movImm64(x64RAX, 1)
	a.storeDisp32(x64RDI, x64RAX, offWireOOBFlag)

	retPos := len(a.b)
	a.patchRel32(earlyRet, retPos)
	a.patchRel32(doneExit, retPos)
	for _, j := range oobJumps {
		a.patchRel32(j, oobExit)
	}
	a.emit(0xC3)

	return a.finalize(VerifyAMD64WireCode, "amd64_wire_nonull")
}
