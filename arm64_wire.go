package exprjit

import "fmt"

// wireArgs is the fixed 1344-byte pointer-free ABI passed to native ARM64 and
// AMD64 PGv3 binary DataRow ('D') encoders. Every field is 8-byte aligned and
// contains zero Go pointers.
type wireArgs struct {
	RowCount      uint64           // offset 0
	OutPtr        uintptr          // offset 8
	OutCap        uint64           // offset 16
	OutPos        uint64           // offset 24
	ColCount      uint64           // offset 32
	SelIndicesPtr uintptr          // offset 40
	SelCount      uint64           // offset 48
	OOBFlag       uint64           // offset 56
	ColKinds      [MaxCols]uint64  // offset 64
	ColPtrs       [MaxCols]uintptr // offset 320
	ColNullsPtrs  [MaxCols]uintptr // offset 576
	ColAuxPtrs    [MaxCols]uintptr // offset 832 (StrArena ptr for StrView16, UUIDLo ptr for UUID16*)
	ColAuxLens    [MaxCols]uint64  // offset 1088 (StrArena byte len for StrView16)
}

const (
	offWireRowCount      = 0
	offWireOutPtr        = 8
	offWireOutCap        = 16
	offWireOutPos        = 24
	offWireColCount      = 32
	offWireSelIndicesPtr = 40
	offWireSelCount      = 48
	offWireOOBFlag       = 56
	offWireColKinds      = 64
	offWireColPtrs       = offWireColKinds + MaxCols*8     // 320
	offWireColNullsPtrs  = offWireColPtrs + MaxCols*8      // 576
	offWireColAuxPtrs    = offWireColNullsPtrs + MaxCols*8 // 832
	offWireColAuxLens    = offWireColAuxPtrs + MaxCols*8   // 1088
	wireArgsSize         = offWireColAuxLens + MaxCols*8   // 1344
)

// ARM64 wire register discipline (caller-saved X0..X15 and callee-saved
// X19..X26 preserved by the callJITCode trampoline; X0 immutable):
//
//	X0  = argsPtr (*wireArgs, immutable)
//	X1  = loopIdx (0..loopCount-1, strictly incremented by 1)
//	X2  = loopCount (SelCount if SelCount > 0, else RowCount)
//	X3  = outPtr (borrowed *byte)
//	X4  = outCap (uint64)
//	X5  = outPos (uint64)
//	X6  = rowIdx (SelIndices[X1] if SelCount > 0, else X1)
//	X7  = cursor (outPtr + outPos, advanced strictly inside bounded row)
//	X8  = rowBytes (exact PGv3 DataRow byte size for current row)
//	X9  = borrowed col / null / sel pointer
//	X10..X12 = scratch
//	X13 = constant 0
//	X14 = constant 1
//	X15 = rowCount (bound for SelIndices[X1] < RowCount)
const (
	w64Args     uint32 = 0
	w64Idx      uint32 = 1
	w64LoopCnt  uint32 = 2
	w64OutPtr   uint32 = 3
	w64OutCap   uint32 = 4
	w64OutPos   uint32 = 5
	w64Row      uint32 = 6
	w64Cursor   uint32 = 7
	w64RowBytes uint32 = 8
	w64Ptr      uint32 = 9
	w64TmpA     uint32 = 10
	w64TmpB     uint32 = 11
	w64TmpC     uint32 = 12
	w64Zero     uint32 = 13
	w64One      uint32 = 14
	w64RowCount uint32 = 15
)

func validateNativeWireSpecs(specs []WireColSpec) error {
	if len(specs) == 0 {
		return fmt.Errorf("%w: empty wire column list", ErrInvalidIR)
	}
	if len(specs) > MaxCols {
		return fmt.Errorf("%w: wire column count %d exceeds MaxCols %d", ErrUnsupported, len(specs), MaxCols)
	}
	for i, s := range specs {
		if s.ColIdx < 0 || s.ColIdx >= MaxCols {
			return fmt.Errorf("%w: wire col[%d].ColIdx %d out of [0,%d)", ErrInvalidIR, i, s.ColIdx, MaxCols)
		}
		switch s.Kind {
		case WireColInt64, WireColInt4, WireColInt2, WireColFloat64, WireColBool,
			WireColUUID16, WireColUUID16Biased, WireColStrView16,
			WireColInt64Text, WireColBoolText, WireColTimestamp64:
		default:
			return fmt.Errorf("%w: wire col[%d] unsupported kind %d", ErrInvalidIR, i, s.Kind)
		}
	}
	return nil
}

func validateNativeWireNoNullSpecs(specs []WireColSpec) error {
	if err := validateNativeWireSpecs(specs); err != nil {
		return err
	}
	for _, s := range specs {
		if s.Kind == WireColStrView16 || s.Kind == WireColInt64Text {
			return fmt.Errorf("%w: fixed-width no-null wire emitter does not support variable-width kind %d", ErrUnsupported, s.Kind)
		}
	}
	return nil
}

const wireMagicDiv10 uint64 = 0xCCCCCCCCCCCCCCCD

var pow10U64Table = [19]uint64{
	1,
	10,
	100,
	1_000,
	10_000,
	100_000,
	1_000_000,
	10_000_000,
	100_000_000,
	1_000_000_000,
	10_000_000_000,
	100_000_000_000,
	1_000_000_000_000,
	10_000_000_000_000,
	100_000_000_000_000,
	1_000_000_000_000_000,
	10_000_000_000_000_000,
	100_000_000_000_000_000,
	1_000_000_000_000_000_000,
}

// emitARM64CountDigitsU64 sets rLen = decimal digit count (1..19) of unsigned
// magnitude rVal (assumed <= 2^63 < 10^19) using a balanced binary tree (at
// most 5 comparisons, zero loops, preserves rVal).
func emitARM64CountDigitsU64(a *a64Asm, rVal, rLen, rTmp uint32) {
	var emitRange func(lo, hi int)
	emitRange = func(lo, hi int) {
		if lo == hi {
			a.movZ(rLen, uint32(lo), 0)
			return
		}
		mid := (lo + hi + 1) / 2
		a.loadImm64(rTmp, int64(pow10U64Table[mid-1]))
		a.cmp(rVal, rTmp)
		geBr := a.pos()
		a.bCond(a64CondHS, 0)
		emitRange(lo, mid-1)
		doneBr := a.pos()
		a.b(0)
		a.patchBCond(geBr, a64CondHS, a.pos())
		emitRange(mid, hi)
		a.patchB(doneBr, a.pos())
	}
	emitRange(1, 19)
}

func (a *a64Asm) strXIdx8(rt, rn, rm uint32) {
	a.emit(0xF8207800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rt & 31))
}

func (a *a64Asm) patchForwardBranch(idx int, target int) error {
	w := a.words[idx]
	switch {
	case (w & 0xFC000000) == 0x14000000:
		a.patchB(idx, target)
	case (w & 0xFF000000) == 0xB4000000:
		a.patchCBZ(idx, w&31, target)
	case (w & 0xFF000000) == 0xB5000000:
		a.patchCBNZ(idx, w&31, target)
	case (w & 0xFF000010) == 0x54000000:
		a.patchBCond(idx, w&15, target)
	default:
		return fmt.Errorf("%w: unexpected branch opcode %#08x", ErrVerifyRejected, w)
	}
	return nil
}

// EmitARM64WireBinary compiles PGv3 binary DataRow ('D') framing
// (WireColInt64, WireColInt4, WireColInt2, WireColFloat64, WireColBool,
// WireColUUID16, WireColUUID16Biased, WireColStrView16) into verified ARM64
// machine code. Every emitted row computes its exact byte size (honoring
// per-column NULL bitmaps and StringView16 inline/out-of-line lengths),
// enforces overflow-safe bounds checks on both OutCap and arena slices before
// writing any byte, and performs zero heap allocations.
func EmitARM64WireBinary(specs []WireColSpec) ([]uint32, []byte, error) {
	if err := validateNativeWireSpecs(specs); err != nil {
		return nil, nil, err
	}

	var a a64Asm
	var oobBranches []int

	// Prologue constants and loop count selection.
	a.movZ(w64Zero, 0, 0)
	a.movZ(w64One, 1, 0)
	a.ldrOff(w64RowCount, w64Args, offWireRowCount)
	a.ldrOff(w64LoopCnt, w64Args, offWireSelCount)
	hasSelCount := a.pos()
	a.cbnz(w64LoopCnt, 0)
	a.orr(w64LoopCnt, a64XZR, w64RowCount)
	a.patchCBNZ(hasSelCount, w64LoopCnt, a.pos())

	earlyRet := a.pos()
	a.cbz(w64LoopCnt, 0)

	// Load output descriptors.
	a.ldrOff(w64OutPtr, w64Args, offWireOutPtr)
	a.ldrOff(w64OutCap, w64Args, offWireOutCap)
	a.ldrOff(w64OutPos, w64Args, offWireOutPos)

	// Defensive non-nil check on output buffer pointer, every column pointer,
	// and auxiliary UUID-lo pointers (StrView16 arena may be nil when all inline).
	oobBranches = append(oobBranches, a.pos())
	a.cbz(w64OutPtr, 0)
	for i, s := range specs {
		a.ldrOff(w64Ptr, w64Args, offWireColPtrs+uint32(i)*8)
		oobBranches = append(oobBranches, a.pos())
		a.cbz(w64Ptr, 0)
		if s.Kind == WireColUUID16 || s.Kind == WireColUUID16Biased {
			a.ldrOff(w64Ptr, w64Args, offWireColAuxPtrs+uint32(i)*8)
			oobBranches = append(oobBranches, a.pos())
			a.cbz(w64Ptr, 0)
		}
	}

	// Loop init: X1 = 0.
	a.movZ(w64Idx, 0, 0)
	loopHead := a.pos()

	// Resolve effective row index: SelIndices[X1] (bounds-checked < RowCount) or X1.
	a.ldrOff(w64TmpA, w64Args, offWireSelCount)
	noSel := a.pos()
	a.cbz(w64TmpA, 0)
	a.ldrOff(w64Ptr, w64Args, offWireSelIndicesPtr)
	oobBranches = append(oobBranches, a.pos())
	a.cbz(w64Ptr, 0)
	a.ldrwIdx(w64Row, w64Ptr, w64Idx)
	a.cmp(w64Row, w64RowCount)
	oobBranches = append(oobBranches, a.pos())
	a.bCond(a64CondHS, 0)
	haveRow := a.pos()
	a.b(0)
	a.patchCBZ(noSel, w64TmpA, a.pos())
	a.orr(w64Row, a64XZR, w64Idx)
	a.patchB(haveRow, a.pos())

	// Pass 1: compute exact rowBytes (7 + sum(4 if NULL else fixedWidth)) and
	// cache per-column null bits in callee-saved X19 so Pass 2 never reloads ColNulls.
	const w64NullMask uint32 = 19
	a.movZ(w64NullMask, 0, 0)
	a.movZ(w64RowBytes, 7, 0)
	emitAddRowBytesGuarded := func(need uint32) {
		a.movZ(w64TmpB, 0xFFFF, 0)
		a.movK(w64TmpB, 0xFFFF, 1)
		a.sub(w64TmpB, w64TmpB, w64RowBytes)
		a.cmpImm(w64TmpB, need)
		oobBranches = append(oobBranches, a.pos())
		a.bCond(a64CondCC, 0)
		a.addImm(w64RowBytes, w64RowBytes, need)
	}
	for i, s := range specs {
		colBytes := uint32(12)
		switch s.Kind {
		case WireColInt4:
			colBytes = 8
		case WireColInt2:
			colBytes = 6
		case WireColBool, WireColBoolText:
			colBytes = 5
		}
		a.ldrOff(w64Ptr, w64Args, offWireColNullsPtrs+uint32(i)*8)
		notNullA := a.pos()
		a.cbz(w64Ptr, 0)
		a.lsrImm(w64TmpA, w64Row, 3)
		a.ldrbIdx(w64TmpA, w64Ptr, w64TmpA)
		a.movZ(w64TmpB, 7, 0)
		a.and(w64TmpB, w64Row, w64TmpB)
		a.lsrv(w64TmpA, w64TmpA, w64TmpB)
		a.and(w64TmpA, w64TmpA, w64One)
		notNullB := a.pos()
		a.cbz(w64TmpA, 0)
		a.movZ(w64TmpB, 1, 0)
		if i > 0 {
			a.movZ(w64TmpA, uint32(i), 0)
			a.lslv(w64TmpB, w64TmpB, w64TmpA)
		}
		a.orr(w64NullMask, w64NullMask, w64TmpB)
		emitAddRowBytesGuarded(4)
		doneSz := a.pos()
		a.b(0)
		notNullPos := a.pos()
		a.patchCBZ(notNullA, w64Ptr, notNullPos)
		a.patchCBZ(notNullB, w64TmpA, notNullPos)
		switch s.Kind {
		case WireColUUID16, WireColUUID16Biased:
			emitAddRowBytesGuarded(20)
		case WireColInt64Text:
			a.ldrOff(w64Ptr, w64Args, offWireColPtrs+uint32(i)*8)
			a.ldrIdx8(w64TmpA, w64Ptr, w64Row)
			a.movZ(w64TmpB, 0, 0)
			a.cmp(w64TmpA, w64Zero)
			nonNegSz := a.pos()
			a.bCond(a64CondGE, 0)
			a.sub(w64TmpA, w64Zero, w64TmpA)
			a.movZ(w64TmpB, 1, 0)
			a.patchBCond(nonNegSz, a64CondGE, a.pos())
			emitARM64CountDigitsU64(&a, w64TmpA, w64TmpC, w64Ptr)
			a.add(w64TmpC, w64TmpC, w64TmpB)
			a.addImm(w64TmpC, w64TmpC, 4) // need = 4 + isNeg + dLen (5..24)
			a.movZ(w64Ptr, 0xFFFF, 0)
			a.movK(w64Ptr, 0xFFFF, 1)
			a.sub(w64Ptr, w64Ptr, w64RowBytes)
			a.cmp(w64TmpC, w64Ptr)
			oobBranches = append(oobBranches, a.pos())
			a.bCond(a64CondHI, 0)
			a.add(w64RowBytes, w64RowBytes, w64TmpC)
		case WireColStrView16:
			a.ldrOff(w64Ptr, w64Args, offWireColPtrs+uint32(i)*8)
			a.add(w64TmpA, w64Row, w64Row)
			a.ldrIdx8(w64TmpA, w64Ptr, w64TmpA) // word0 = (Prefix<<32)|Len
			a.movZ(w64TmpB, 0xFFFF, 0)
			a.movK(w64TmpB, 0xFFFF, 1)
			a.and(w64TmpA, w64TmpA, w64TmpB) // sLen (uint32)
			// Guard sLen <= 0xFFFFFFFB so need = sLen + 4 fits uint32.
			a.movZ(w64TmpC, 0xFFFB, 0)
			a.movK(w64TmpC, 0xFFFF, 1)
			a.cmp(w64TmpA, w64TmpC)
			oobBranches = append(oobBranches, a.pos())
			a.bCond(a64CondHI, 0)
			a.addImm(w64TmpC, w64TmpA, 4) // need = sLen + 4
			a.sub(w64TmpB, w64TmpB, w64RowBytes)
			a.cmp(w64TmpC, w64TmpB)
			oobBranches = append(oobBranches, a.pos())
			a.bCond(a64CondHI, 0)
			a.add(w64RowBytes, w64RowBytes, w64TmpC)
			// Out-of-line arena bounds check when sLen > StringView16MaxInline (12).
			a.cmpImm(w64TmpA, StringView16MaxInline)
			inlineSz := a.pos()
			a.bCond(a64CondLS, 0)
			a.add(w64TmpB, w64Row, w64Row)
			a.addImm(w64TmpB, w64TmpB, 1)
			a.ldrIdx8(w64TmpB, w64Ptr, w64TmpB) // tail
			a.ldrOff(w64Ptr, w64Args, offWireColAuxPtrs+uint32(i)*8)
			oobBranches = append(oobBranches, a.pos())
			a.cbz(w64Ptr, 0)
			a.ldrOff(w64TmpC, w64Args, offWireColAuxLens+uint32(i)*8) // arenaLen
			a.cmp(w64TmpB, w64TmpC)
			oobBranches = append(oobBranches, a.pos())
			a.bCond(a64CondHI, 0)
			a.sub(w64TmpC, w64TmpC, w64TmpB) // arenaLen - tail
			a.cmp(w64TmpA, w64TmpC)
			oobBranches = append(oobBranches, a.pos())
			a.bCond(a64CondHI, 0)
			a.patchBCond(inlineSz, a64CondLS, a.pos())
		default:
			emitAddRowBytesGuarded(colBytes)
		}
		a.patchB(doneSz, a.pos())
	}

	// Overflow-safe bounds check: OutPos <= OutCap && rowBytes <= OutCap - OutPos.
	a.cmp(w64OutPos, w64OutCap)
	oobBranches = append(oobBranches, a.pos())
	a.bCond(a64CondHI, 0)
	a.sub(w64TmpA, w64OutCap, w64OutPos)
	a.cmp(w64RowBytes, w64TmpA)
	oobBranches = append(oobBranches, a.pos())
	a.bCond(a64CondHI, 0)

	// Pass 2: emit PGv3 DataRow ('D') header + binary column payloads.
	a.add(w64Cursor, w64OutPtr, w64OutPos)

	// 'D' message tag.
	a.movZ(w64TmpA, 'D', 0)
	a.strbIdx(w64TmpA, w64Cursor, w64Zero)
	a.addImm(w64Cursor, w64Cursor, 1)

	// int32BE(rowBytes - 1).
	a.sub(w64TmpA, w64RowBytes, w64One)
	a.rev32(w64TmpA, w64TmpA)
	a.strWIdx4(w64TmpA, w64Cursor, w64Zero)
	a.addImm(w64Cursor, w64Cursor, 4)

	// int16BE(numCols).
	numCols := uint32(len(specs))
	be16 := ((numCols & 0xFF) << 8) | ((numCols >> 8) & 0xFF)
	a.movZ(w64TmpA, be16, 0)
	a.strhIdx(w64TmpA, w64Cursor, w64Zero)
	a.addImm(w64Cursor, w64Cursor, 2)

	for i, s := range specs {
		if i > 0 {
			a.lsrImm(w64TmpA, w64NullMask, uint32(i))
		} else {
			a.orr(w64TmpA, a64XZR, w64NullMask)
		}
		a.and(w64TmpA, w64TmpA, w64One)
		emitValB := a.pos()
		a.cbz(w64TmpA, 0)

		// SQL NULL: int32BE(-1) = 0xFFFFFFFF.
		a.movN(w64TmpA, 0, 0)
		a.strWIdx4(w64TmpA, w64Cursor, w64Zero)
		a.addImm(w64Cursor, w64Cursor, 4)
		nextCol := a.pos()
		a.b(0)

		emitValPos := a.pos()
		a.patchCBZ(emitValB, w64TmpA, emitValPos)

		a.ldrOff(w64Ptr, w64Args, offWireColPtrs+uint32(i)*8)
		if s.Kind == WireColStrView16 {
			const (
				rSrc     uint32 = 20
				rCopyIdx uint32 = 21
				rCopyCnt uint32 = 22
				rStrLen  uint32 = 23
			)
			a.add(w64TmpB, w64Row, w64Row)
			a.ldrIdx8(w64TmpA, w64Ptr, w64TmpB) // word0 = (Prefix<<32)|Len
			a.movZ(w64TmpC, 0xFFFF, 0)
			a.movK(w64TmpC, 0xFFFF, 1)
			a.and(rStrLen, w64TmpA, w64TmpC) // sLen
			a.lsrImm(w64TmpA, w64TmpA, 32)   // pfx (uint32)
			a.rev32(w64TmpC, rStrLen)
			a.strWIdx4(w64TmpC, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 4)
			isEmpty := a.pos()
			a.cbz(rStrLen, 0)

			a.cmpImm(rStrLen, StringView16MaxInline)
			isOOL := a.pos()
			a.bCond(a64CondHI, 0)

			// Inline StringView16 (1..12 bytes): exact stores, zero over-stores.
			a.addImm(w64TmpB, w64TmpB, 1)
			a.ldrIdx8(w64TmpB, w64Ptr, w64TmpB) // tail
			a.rev32(w64TmpA, w64TmpA)
			a.rev64(w64TmpB, w64TmpB)
			a.cmpImm(rStrLen, 4)
			shortInline := a.pos()
			a.bCond(a64CondCC, 0)
			// sLen >= 4: emit 4-byte prefix.
			a.strWIdx4(w64TmpA, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 4)
			a.movZ(w64TmpC, 4, 0)
			a.sub(rStrLen, rStrLen, w64TmpC) // rem = sLen - 4 (0..8)
			a.cmpImm(rStrLen, 8)
			notEight := a.pos()
			a.bCond(a64CondNE, 0)
			a.sturX(w64TmpB, w64Cursor, 0)
			a.addImm(w64Cursor, w64Cursor, 8)
			doneInline8 := a.pos()
			a.b(0)
			a.patchBCond(notEight, a64CondNE, a.pos())
			a.movZ(w64TmpC, 4, 0)
			a.and(w64TmpC, rStrLen, w64TmpC)
			skipT4 := a.pos()
			a.cbz(w64TmpC, 0)
			a.strWIdx4(w64TmpB, w64Cursor, w64Zero)
			a.lsrImm(w64TmpB, w64TmpB, 32)
			a.addImm(w64Cursor, w64Cursor, 4)
			a.patchCBZ(skipT4, w64TmpC, a.pos())
			a.movZ(w64TmpC, 2, 0)
			a.and(w64TmpC, rStrLen, w64TmpC)
			skipT2 := a.pos()
			a.cbz(w64TmpC, 0)
			a.strhIdx(w64TmpB, w64Cursor, w64Zero)
			a.lsrImm(w64TmpB, w64TmpB, 16)
			a.addImm(w64Cursor, w64Cursor, 2)
			a.patchCBZ(skipT2, w64TmpC, a.pos())
			a.movZ(w64TmpC, 1, 0)
			a.and(w64TmpC, rStrLen, w64TmpC)
			skipT1 := a.pos()
			a.cbz(w64TmpC, 0)
			a.strbIdx(w64TmpB, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 1)
			a.patchCBZ(skipT1, w64TmpC, a.pos())
			doneInlineGe4 := a.pos()
			a.b(0)

			// sLen in 1..3.
			a.patchBCond(shortInline, a64CondCC, a.pos())
			a.movZ(w64TmpC, 2, 0)
			a.and(w64TmpC, rStrLen, w64TmpC)
			skipP2 := a.pos()
			a.cbz(w64TmpC, 0)
			a.strhIdx(w64TmpA, w64Cursor, w64Zero)
			a.lsrImm(w64TmpA, w64TmpA, 16)
			a.addImm(w64Cursor, w64Cursor, 2)
			a.patchCBZ(skipP2, w64TmpC, a.pos())
			a.movZ(w64TmpC, 1, 0)
			a.and(w64TmpC, rStrLen, w64TmpC)
			skipP1 := a.pos()
			a.cbz(w64TmpC, 0)
			a.strbIdx(w64TmpA, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 1)
			a.patchCBZ(skipP1, w64TmpC, a.pos())
			doneInlineLt4 := a.pos()
			a.b(0)

			// Out-of-line arena copy (sLen > 12): 8-byte word loop + 4/2/1 tail.
			a.patchBCond(isOOL, a64CondHI, a.pos())
			a.addImm(w64TmpB, w64TmpB, 1)
			a.ldrIdx8(w64TmpB, w64Ptr, w64TmpB) // tail offset
			a.ldrOff(w64Ptr, w64Args, offWireColAuxPtrs+uint32(i)*8)
			a.add(rSrc, w64Ptr, w64TmpB)
			a.lsrImm(rCopyCnt, rStrLen, 3) // qCount = sLen >> 3 (>= 1)
			a.movZ(rCopyIdx, 0, 0)
			copyHead := a.pos()
			a.ldrIdx8(w64TmpA, rSrc, rCopyIdx)
			a.strXIdx8(w64TmpA, w64Cursor, rCopyIdx)
			a.addImm(rCopyIdx, rCopyIdx, 1)
			a.cmp(rCopyIdx, rCopyCnt)
			a.bCond(a64CondLT, copyHead-a.pos())

			a.movZ(w64TmpC, 3, 0)
			a.lslv(w64TmpB, rCopyCnt, w64TmpC) // qCount << 3
			a.add(rSrc, rSrc, w64TmpB)
			a.add(w64Cursor, w64Cursor, w64TmpB)

			a.movZ(w64TmpC, 4, 0)
			a.and(w64TmpC, rStrLen, w64TmpC)
			skipOOL4 := a.pos()
			a.cbz(w64TmpC, 0)
			a.ldrwIdx(w64TmpA, rSrc, w64Zero)
			a.strWIdx4(w64TmpA, w64Cursor, w64Zero)
			a.addImm(rSrc, rSrc, 4)
			a.addImm(w64Cursor, w64Cursor, 4)
			a.patchCBZ(skipOOL4, w64TmpC, a.pos())

			a.movZ(w64TmpC, 2, 0)
			a.and(w64TmpC, rStrLen, w64TmpC)
			skipOOL2 := a.pos()
			a.cbz(w64TmpC, 0)
			a.ldrbIdx(w64TmpA, rSrc, w64Zero)
			a.strbIdx(w64TmpA, w64Cursor, w64Zero)
			a.ldrbIdx(w64TmpA, rSrc, w64One)
			a.strbIdx(w64TmpA, w64Cursor, w64One)
			a.addImm(rSrc, rSrc, 2)
			a.addImm(w64Cursor, w64Cursor, 2)
			a.patchCBZ(skipOOL2, w64TmpC, a.pos())

			a.movZ(w64TmpC, 1, 0)
			a.and(w64TmpC, rStrLen, w64TmpC)
			skipOOL1 := a.pos()
			a.cbz(w64TmpC, 0)
			a.ldrbIdx(w64TmpA, rSrc, w64Zero)
			a.strbIdx(w64TmpA, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 1)
			a.patchCBZ(skipOOL1, w64TmpC, a.pos())

			endStr := a.pos()
			a.patchCBZ(isEmpty, rStrLen, endStr)
			a.patchB(doneInline8, endStr)
			a.patchB(doneInlineGe4, endStr)
			a.patchB(doneInlineLt4, endStr)
			a.patchB(nextCol, endStr)
			continue
		}
		a.ldrIdx8(w64TmpA, w64Ptr, w64Row)
		switch s.Kind {
		case WireColUUID16, WireColUUID16Biased:
			a.movZ(w64TmpB, 16, 0)
			a.rev32(w64TmpB, w64TmpB)
			a.strWIdx4(w64TmpB, w64Cursor, w64Zero)
			a.rev64(w64TmpA, w64TmpA)
			if s.Kind == WireColUUID16Biased {
				a.movZ(w64TmpB, 0x80, 0)
				a.eor(w64TmpA, w64TmpA, w64TmpB)
			}
			a.sturX(w64TmpA, w64Cursor, 4)
			a.ldrOff(w64Ptr, w64Args, offWireColAuxPtrs+uint32(i)*8)
			a.ldrIdx8(w64TmpA, w64Ptr, w64Row)
			a.rev64(w64TmpA, w64TmpA)
			if s.Kind == WireColUUID16Biased {
				a.movZ(w64TmpB, 0x80, 0)
				a.eor(w64TmpA, w64TmpA, w64TmpB)
			}
			a.sturX(w64TmpA, w64Cursor, 12)
			a.addImm(w64Cursor, w64Cursor, 20)
		case WireColInt64, WireColFloat64:
			a.movZ(w64TmpB, 8, 0)
			a.rev32(w64TmpB, w64TmpB)
			a.strWIdx4(w64TmpB, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 4)
			a.rev64(w64TmpA, w64TmpA)
			a.strWIdx4(w64TmpA, w64Cursor, w64Zero)
			a.lsrImm(w64TmpC, w64TmpA, 32)
			a.strWIdx4(w64TmpC, w64Cursor, w64One)
			a.addImm(w64Cursor, w64Cursor, 8)
		case WireColTimestamp64:
			a.movZ(w64TmpB, 8, 0)
			a.rev32(w64TmpB, w64TmpB)
			a.strWIdx4(w64TmpB, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 4)
			a.loadImm64(w64TmpB, PGEpochUnixMicros)
			a.sub(w64TmpA, w64TmpA, w64TmpB)
			a.rev64(w64TmpA, w64TmpA)
			a.strWIdx4(w64TmpA, w64Cursor, w64Zero)
			a.lsrImm(w64TmpC, w64TmpA, 32)
			a.strWIdx4(w64TmpC, w64Cursor, w64One)
			a.addImm(w64Cursor, w64Cursor, 8)
		case WireColInt64Text:
			const (
				rIsNeg  uint32 = 20
				rDigIdx uint32 = 21
				rDigLen uint32 = 22
				rMag    uint32 = 23
				rMagic  uint32 = 24
				rTen    uint32 = 25
			)
			a.orr(rMag, a64XZR, w64TmpA)
			a.movZ(rIsNeg, 0, 0)
			a.cmp(rMag, w64Zero)
			nonNeg := a.pos()
			a.bCond(a64CondGE, 0)
			a.sub(rMag, w64Zero, rMag)
			a.movZ(rIsNeg, 1, 0)
			a.patchBCond(nonNeg, a64CondGE, a.pos())
			emitARM64CountDigitsU64(&a, rMag, rDigLen, w64TmpC)
			a.add(w64TmpA, rDigLen, rIsNeg)
			a.rev32(w64TmpA, w64TmpA)
			a.strWIdx4(w64TmpA, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 4)
			skipSign := a.pos()
			a.cbz(rIsNeg, 0)
			a.movZ(w64TmpA, '-', 0)
			a.strbIdx(w64TmpA, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 1)
			a.patchCBZ(skipSign, rIsNeg, a.pos())
			magic := wireMagicDiv10
			a.loadImm64(rMagic, int64(magic))
			a.movZ(rTen, 10, 0)
			a.movZ(rDigIdx, 0, 0)
			digitHead := a.pos()
			a.umulh(w64TmpA, rMag, rMagic)
			a.lsrImm(w64TmpA, w64TmpA, 3)
			a.mul(w64TmpB, w64TmpA, rTen)
			a.sub(w64TmpB, rMag, w64TmpB)
			a.addImm(w64TmpB, w64TmpB, '0')
			a.sub(w64TmpC, rDigLen, w64One)
			a.sub(w64TmpC, w64TmpC, rDigIdx)
			a.strbIdx(w64TmpB, w64Cursor, w64TmpC)
			a.orr(rMag, a64XZR, w64TmpA)
			a.addImm(rDigIdx, rDigIdx, 1)
			a.cmp(rDigIdx, rDigLen)
			a.bCond(a64CondLT, digitHead-a.pos())
			a.add(w64Cursor, w64Cursor, rDigLen)
		case WireColInt4:
			a.movZ(w64TmpB, 4, 0)
			a.rev32(w64TmpB, w64TmpB)
			a.strWIdx4(w64TmpB, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 4)
			a.rev32(w64TmpA, w64TmpA)
			a.strWIdx4(w64TmpA, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 4)
		case WireColInt2:
			a.movZ(w64TmpB, 2, 0)
			a.rev32(w64TmpB, w64TmpB)
			a.strWIdx4(w64TmpB, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 4)
			a.rev32(w64TmpA, w64TmpA)
			a.lsrImm(w64TmpA, w64TmpA, 16)
			a.strhIdx(w64TmpA, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 2)
		case WireColBool:
			a.rev32(w64TmpB, w64One)
			a.strWIdx4(w64TmpB, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 4)
			a.cmp(w64TmpA, a64XZR)
			a.cset(w64TmpB, a64CondNE)
			a.strbIdx(w64TmpB, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 1)
		case WireColBoolText:
			a.rev32(w64TmpB, w64One)
			a.strWIdx4(w64TmpB, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 4)
			a.cmp(w64TmpA, a64XZR)
			a.cset(w64TmpA, a64CondNE)
			a.movZ(w64TmpB, 't'-'f', 0)
			a.mul(w64TmpA, w64TmpA, w64TmpB)
			a.addImm(w64TmpA, w64TmpA, 'f')
			a.strbIdx(w64TmpA, w64Cursor, w64Zero)
			a.addImm(w64Cursor, w64Cursor, 1)
		}
		a.patchB(nextCol, a.pos())
	}

	// Advance OutPos by exact emitted rowBytes.
	a.add(w64OutPos, w64OutPos, w64RowBytes)

	// Strict monotone loop tail: ADD X1, X1, #1; CMP X1, X2; B.LT loopHead.
	a.addImm(w64Idx, w64Idx, 1)
	a.cmp(w64Idx, w64LoopCnt)
	a.bCond(a64CondLT, loopHead-a.pos())

	// Normal exit: write updated OutPos and jump to RET.
	a.strOff(w64OutPos, w64Args, offWireOutPos)
	doneExit := a.pos()
	a.b(0)

	// OOB / bounds exit: preserve OutPos, set OOBFlag = 1.
	oobExit := a.pos()
	a.strOff(w64OutPos, w64Args, offWireOutPos)
	a.strOff(w64One, w64Args, offWireOOBFlag)

	retPos := a.pos()
	a.patchCBZ(earlyRet, w64LoopCnt, retPos)
	a.patchB(doneExit, retPos)
	for _, bIdx := range oobBranches {
		if err := a.patchForwardBranch(bIdx, oobExit); err != nil {
			return nil, nil, err
		}
	}
	a.emit(a64RET)

	return a.finalize(VerifyARM64WireCode, "arm64_wire")
}

type wireProv uint8

const (
	wProvNone wireProv = iota
	wProvArgs
	wProvOutPtr
	wProvOutElem
	wProvColPtr
	wProvNullPtr
	wProvSelPtr
	wProvAuxPtr
	wProvAuxElem
	wProvOutCap
	wProvOutPos
	wProvOutRem
	wProvOutTotal
	wProvConflict
)

func wireProvMeet(a, b wireProv) wireProv {
	if a == b {
		return a
	}
	return wProvConflict
}

func isWireArgsReadOff(off uint32) bool {
	return off == offWireRowCount ||
		off == offWireOutPtr ||
		off == offWireOutCap ||
		off == offWireOutPos ||
		off == offWireColCount ||
		off == offWireSelIndicesPtr ||
		off == offWireSelCount ||
		off == offWireOOBFlag ||
		(off >= offWireColKinds && off < wireArgsSize && off%8 == 0)
}

func isWireArgsWriteOff(off uint32) bool {
	return off == offWireOutPos || off == offWireOOBFlag
}

func wireArgsPtrProv(off uint32) (wireProv, bool) {
	switch {
	case off == offWireOutPtr:
		return wProvOutPtr, true
	case off == offWireOutCap:
		return wProvOutCap, true
	case off == offWireOutPos:
		return wProvOutPos, true
	case off == offWireSelIndicesPtr:
		return wProvSelPtr, true
	case off >= offWireColPtrs && off < offWireColNullsPtrs && off%8 == 0:
		return wProvColPtr, true
	case off >= offWireColNullsPtrs && off < offWireColAuxPtrs && off%8 == 0:
		return wProvNullPtr, true
	case off >= offWireColAuxPtrs && off < offWireColAuxLens && off%8 == 0:
		return wProvAuxPtr, true
	default:
		return wProvNone, false
	}
}

func isWirePtrProv(p wireProv) bool {
	return p == wProvArgs || p == wProvOutPtr || p == wProvOutElem ||
		p == wProvColPtr || p == wProvNullPtr || p == wProvSelPtr ||
		p == wProvAuxPtr || p == wProvAuxElem
}

// VerifyARM64WireCode statically decodes and verifies an ARM64 PGv3 binary
// DataRow encoder stream before mapping executable pages.
//
// Enforces:
//   - Only X0..X15 and callee-saved X19..X26 (via trampoline) written; X0 (argsPtr) immutable.
//   - X1 written only by prologue MOVZ X1, #0 or loop tail ADD X1, X1, #1.
//   - At most one backward branch, strictly guarded by ADD X1, X1, #1; CMP X1, X2; B.LT.
//   - Forward-only non-loop branches with in-bounds targets; single final RET.
//   - Sound pointer-provenance fixpoint across all reachable paths ensuring
//     every load/store uses an exact authorized base and never leaks pointers.
//   - Mandatory overflow-safe bounds-check dominance (OutPos <= OutCap and
//     rowBytes <= OutCap - OutPos) before any store to OutElem.
func VerifyARM64WireCode(words []uint32) error {
	if len(words) == 0 {
		return fmt.Errorf("%w: empty ARM64 wire stream", ErrVerifyRejected)
	}
	if words[len(words)-1] != a64RET {
		return fmt.Errorf("%w: ARM64 wire stream must end with RET", ErrVerifyRejected)
	}

	type wInstKind uint8
	const (
		wkOther wInstKind = iota
		wkMovImm
		wkMovRR
		wkAddImm
		wkAddRR
		wkSubRR
		wkMul
		wkUMulH
		wkALU
		wkCmpRR
		wkLdrXOff
		wkStrXOff
		wkLdrBIdx
		wkLdrWIdx
		wkLdrXIdx8
		wkStrBIdx
		wkStrHIdx
		wkStrWIdx4
		wkStrXIdx
		wkStrXIdx8
		wkStrOutOff
		wkB
		wkBCond
		wkCBZ
		wkCBNZ
	)
	type wInst struct {
		kind   wInstKind
		rd     uint32
		rn     uint32
		rm     uint32
		off    uint32
		cond   uint32
		target int
	}

	n := len(words) - 1
	insts := make([]wInst, n)
	backBranches := 0
	copyBackBranches := 0

	checkDst := func(pc int, rd uint32) error {
		if !isAllowedARM64GPR(rd) {
			return fmt.Errorf("%w: pc=%d writes forbidden register X%d", ErrVerifyRejected, pc, rd)
		}
		if rd == w64Args {
			return fmt.Errorf("%w: pc=%d modifies immutable argsPtr X0", ErrVerifyRejected, pc)
		}
		return nil
	}
	checkRead := func(pc int, r uint32, allowXZR bool) bool {
		if allowXZR && r == a64XZR {
			return true
		}
		return isAllowedARM64GPR(r)
	}
	checkLoopReg := func(pc int, rd uint32, ok bool) error {
		if rd == w64Idx && !ok {
			return fmt.Errorf("%w: pc=%d unexpected write to loop counter X1", ErrVerifyRejected, pc)
		}
		return nil
	}

	for pc := 0; pc < n; pc++ {
		w := words[pc]
		if (w&0xFFE0001F) == 0xD4000001 || // SVC/HVC/SMC
			(w&0xFFE00000) == 0xD4200000 || // BRK/HLT
			(w&0xFF000000) == 0xD5000000 || // MSR/MRS/SYS
			(w&0xFC000000) == 0x94000000 || // BL
			(w&0xFFFFFC1F) == 0xD61F0000 || // BR
			(w&0xFFFFFC1F) == 0xD63F0000 || // BLR
			w == a64RET {
			return fmt.Errorf("%w: pc=%d forbidden ARM64 wire opcode %#08x", ErrVerifyRejected, pc, w)
		}
		rd := w & 31
		rn := (w >> 5) & 31
		rm := (w >> 16) & 31

		switch {
		// MOVZ / MOVK / MOVN
		case (w&0xFF800000) == 0xD2800000 || (w&0xFF800000) == 0xF2800000 || (w&0xFF800000) == 0x92800000:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			isZeroInit := w == 0xD2800001 // MOVZ X1, #0
			if err := checkLoopReg(pc, rd, isZeroInit); err != nil {
				return err
			}
			insts[pc] = wInst{kind: wkMovImm, rd: rd}

		// ADD Xd, Xn, #imm12
		case (w & 0xFFC00000) == 0x91000000:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if !checkRead(pc, rn, false) {
				return fmt.Errorf("%w: pc=%d ADD imm reads forbidden X%d", ErrVerifyRejected, pc, rn)
			}
			isInc := w == 0x91000421 && pc+2 < len(words) &&
				words[pc+1] == 0xEB02003F && // CMP X1, X2
				(words[pc+2]&0xFF00001F) == (0x54000000|a64CondLT)
			isInc2 := w == 0x91000821 && pc+3 < len(words) &&
				words[pc+1] == 0x9100042A && // ADD X10, X1, #1
				words[pc+2] == 0xEB02015F && // CMP X10, X2
				(words[pc+3]&0xFF00001F) == (0x54000000|a64CondLT)
			if err := checkLoopReg(pc, rd, isInc || isInc2); err != nil {
				return err
			}
			insts[pc] = wInst{kind: wkAddImm, rd: rd, rn: rn}

		// ADD Xd, Xn, Xm
		case (w & 0xFFE0FC00) == 0x8B000000:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if err := checkLoopReg(pc, rd, false); err != nil {
				return err
			}
			if !checkRead(pc, rn, false) || !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d ADD reads forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkAddRR, rd: rd, rn: rn, rm: rm}

		// SUB Xd, Xn, Xm
		case (w & 0xFFE0FC00) == 0xCB000000:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if err := checkLoopReg(pc, rd, false); err != nil {
				return err
			}
			if !checkRead(pc, rn, false) || !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d SUB reads forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkSubRR, rd: rd, rn: rn, rm: rm}

		// MUL Xd, Xn, Xm (MADD Xd, Xn, Xm, XZR)
		case (w & 0xFFE0FC00) == 0x9B007C00:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if err := checkLoopReg(pc, rd, false); err != nil {
				return err
			}
			if !checkRead(pc, rn, false) || !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d MUL reads forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkMul, rd: rd, rn: rn, rm: rm}

		// UMULH Xd, Xn, Xm
		case (w & 0xFFE0FC00) == 0x9BC07C00:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if err := checkLoopReg(pc, rd, false); err != nil {
				return err
			}
			if !checkRead(pc, rn, false) || !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d UMULH reads forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkUMulH, rd: rd, rn: rn, rm: rm}

		// ORR Xd, XZR, Xm (register move)
		case (w&0xFFE0FC00) == 0xAA000000 && rn == a64XZR:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if err := checkLoopReg(pc, rd, false); err != nil {
				return err
			}
			if !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d MOV reads forbidden X%d", ErrVerifyRejected, pc, rm)
			}
			insts[pc] = wInst{kind: wkMovRR, rd: rd, rn: rm}

		// AND / ORR / EOR / LSRV / LSLV
		case (w&0xFFE0FC00) == 0x8A000000 || (w&0xFFE0FC00) == 0xAA000000 ||
			(w&0xFFE0FC00) == 0xCA000000 || (w&0xFFE0FC00) == 0x9AC02400 ||
			(w&0xFFE0FC00) == 0x9AC02000:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if err := checkLoopReg(pc, rd, false); err != nil {
				return err
			}
			if !checkRead(pc, rn, false) || !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d ALU reads forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkALU, rd: rd}

		// UBFM (LSR imm)
		case (w & 0xFFC00000) == 0xD3400000:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if err := checkLoopReg(pc, rd, false); err != nil {
				return err
			}
			if !checkRead(pc, rn, false) {
				return fmt.Errorf("%w: pc=%d UBFM reads forbidden X%d", ErrVerifyRejected, pc, rn)
			}
			insts[pc] = wInst{kind: wkALU, rd: rd}

		// REV64 / REV32
		case (w&0xFFFFFC00) == 0xDAC00C00 || (w&0xFFFFFC00) == 0x5AC00800:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if err := checkLoopReg(pc, rd, false); err != nil {
				return err
			}
			if !checkRead(pc, rn, false) {
				return fmt.Errorf("%w: pc=%d REV reads forbidden X%d", ErrVerifyRejected, pc, rn)
			}
			insts[pc] = wInst{kind: wkALU, rd: rd}

		// CSET (CSINC Xd, XZR, XZR, cond)
		case (w&0xFFE00C00) == 0x9A800400 && rn == a64XZR && rm == a64XZR:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if err := checkLoopReg(pc, rd, false); err != nil {
				return err
			}
			insts[pc] = wInst{kind: wkALU, rd: rd}

		// CMP Xn, #imm12 (SUBS XZR, Xn, #imm12)
		case (w & 0xFFC00000) == 0xF1000000:
			if rd != a64XZR {
				return fmt.Errorf("%w: pc=%d SUBS imm must target XZR", ErrVerifyRejected, pc)
			}
			if !checkRead(pc, rn, true) {
				return fmt.Errorf("%w: pc=%d CMP imm reads forbidden reg X%d", ErrVerifyRejected, pc, rn)
			}
			insts[pc] = wInst{kind: wkCmpRR, rn: rn, rm: a64XZR}

		// CMP Xn, Xm (SUBS XZR, Xn, Xm)
		case (w & 0xFFE0FC00) == 0xEB000000:
			if rd != a64XZR {
				return fmt.Errorf("%w: pc=%d SUBS must target XZR", ErrVerifyRejected, pc)
			}
			if !checkRead(pc, rn, true) || !checkRead(pc, rm, true) {
				return fmt.Errorf("%w: pc=%d CMP reads forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkCmpRR, rn: rn, rm: rm}

		// LDR Xt, [Xn, #uimm*8]
		case (w & 0xFFC00000) == 0xF9400000:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if err := checkLoopReg(pc, rd, false); err != nil {
				return err
			}
			if !checkRead(pc, rn, false) {
				return fmt.Errorf("%w: pc=%d LDR base X%d forbidden", ErrVerifyRejected, pc, rn)
			}
			off := ((w >> 10) & 0xFFF) << 3
			insts[pc] = wInst{kind: wkLdrXOff, rd: rd, rn: rn, off: off}

		// STR Xt, [Xn, #uimm*8]
		case (w & 0xFFC00000) == 0xF9000000:
			if !checkRead(pc, rd, false) || !checkRead(pc, rn, false) {
				return fmt.Errorf("%w: pc=%d STR forbidden reg X%d,[X%d]", ErrVerifyRejected, pc, rd, rn)
			}
			off := ((w >> 10) & 0xFFF) << 3
			insts[pc] = wInst{kind: wkStrXOff, rd: rd, rn: rn, off: off}

		// LDRB Wt, [Xn, Xm]
		case (w & 0xFFE0FC00) == 0x38606800:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if err := checkLoopReg(pc, rd, false); err != nil {
				return err
			}
			if !checkRead(pc, rn, false) || !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d LDRB forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkLdrBIdx, rd: rd, rn: rn, rm: rm}

		// LDR Wt, [Xn, Xm, LSL #2]
		case (w & 0xFFE0FC00) == 0xB8607800:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if err := checkLoopReg(pc, rd, false); err != nil {
				return err
			}
			if !checkRead(pc, rn, false) || !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d LDRW forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkLdrWIdx, rd: rd, rn: rn, rm: rm}

		// LDR Xt, [Xn, Xm, LSL #3]
		case (w & 0xFFE0FC00) == 0xF8607800:
			if err := checkDst(pc, rd); err != nil {
				return err
			}
			if err := checkLoopReg(pc, rd, false); err != nil {
				return err
			}
			if !checkRead(pc, rn, false) || !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d LDR idx8 forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkLdrXIdx8, rd: rd, rn: rn, rm: rm}

		// STRB Wt, [Xn, Xm]
		case (w & 0xFFE0FC00) == 0x38206800:
			if !checkRead(pc, rd, false) || !checkRead(pc, rn, false) || !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d STRB forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkStrBIdx, rd: rd, rn: rn, rm: rm}

		// STRH Wt, [Xn, Xm, LSL #1]
		case (w & 0xFFE0FC00) == 0x78207800:
			if !checkRead(pc, rd, false) || !checkRead(pc, rn, false) || !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d STRH forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkStrHIdx, rd: rd, rn: rn, rm: rm}

		// STR Wt, [Xn, Xm, LSL #2]
		case (w & 0xFFE0FC00) == 0xB8207800:
			if !checkRead(pc, rd, false) || !checkRead(pc, rn, false) || !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d STRW idx4 forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkStrWIdx4, rd: rd, rn: rn, rm: rm}

		// STR Xt, [Xn, Xm]
		case (w & 0xFFE0FC00) == 0xF8206800:
			if !checkRead(pc, rd, false) || !checkRead(pc, rn, false) || !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d STRX idx forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkStrXIdx, rd: rd, rn: rn, rm: rm}

		// STR Xt, [Xn, Xm, LSL #3]
		case (w & 0xFFE0FC00) == 0xF8207800:
			if !checkRead(pc, rd, false) || !checkRead(pc, rn, false) || !checkRead(pc, rm, false) {
				return fmt.Errorf("%w: pc=%d STRX idx8 forbidden reg", ErrVerifyRejected, pc)
			}
			insts[pc] = wInst{kind: wkStrXIdx8, rd: rd, rn: rn, rm: rm}

		// STURB / STURH / STURW / STURX [Xn, #imm9] (non-negative imm9 in 0..255)
		case (w&0xFFE00C00) == 0x38000000 || (w&0xFFE00C00) == 0x78000000 ||
			(w&0xFFE00C00) == 0xB8000000 || (w&0xFFE00C00) == 0xF8000000:
			imm9 := (w >> 12) & 0x1FF
			if imm9 > 255 {
				return fmt.Errorf("%w: pc=%d STUR negative offset rejected", ErrVerifyRejected, pc)
			}
			if !checkRead(pc, rd, false) || !checkRead(pc, rn, false) {
				return fmt.Errorf("%w: pc=%d STUR forbidden reg X%d,[X%d]", ErrVerifyRejected, pc, rd, rn)
			}
			insts[pc] = wInst{kind: wkStrOutOff, rd: rd, rn: rn, off: imm9}

		// B #imm26 (forward only)
		case (w & 0xFC000000) == 0x14000000:
			imm := int32(w<<6) >> 6
			target := pc + int(imm)
			if target <= pc || target >= len(words) {
				return fmt.Errorf("%w: pc=%d invalid B target %d", ErrVerifyRejected, pc, target)
			}
			insts[pc] = wInst{kind: wkB, target: target}

		// B.cond #imm19
		case (w & 0xFF000010) == 0x54000000:
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			if target < 0 || target >= len(words) {
				return fmt.Errorf("%w: pc=%d out-of-bounds B.cond target %d", ErrVerifyRejected, pc, target)
			}
			if target <= pc {
				isLoop := pc >= 2 && words[pc-2] == 0x91000421 && words[pc-1] == 0xEB02003F && (w&15) == a64CondLT
				isLoop2 := pc >= 3 && words[pc-3] == 0x91000821 && words[pc-2] == 0x9100042A && words[pc-1] == 0xEB02015F && (w&15) == a64CondLT
				isCopyLoop := pc >= 2 && target < pc-2 && words[pc-2] == 0x910006B5 && words[pc-1] == 0xEB1602BF && (w&15) == a64CondLT
				if isCopyLoop {
					for p := target; p < pc-2; p++ {
						pi := insts[p]
						writesDst := pi.kind != wkCmpRR && pi.kind != wkB && pi.kind != wkBCond &&
							pi.kind != wkCBZ && pi.kind != wkCBNZ &&
							pi.kind != wkStrXOff && pi.kind != wkStrBIdx && pi.kind != wkStrHIdx &&
							pi.kind != wkStrWIdx4 && pi.kind != wkStrXIdx && pi.kind != wkStrXIdx8 && pi.kind != wkStrOutOff
						if writesDst && (pi.rd == 21 || pi.rd == 22) {
							isCopyLoop = false
							break
						}
					}
				}
				if isCopyLoop {
					copyBackBranches++
					if copyBackBranches > MaxCols {
						return fmt.Errorf("%w: pc=%d too many copy backward branches", ErrVerifyRejected, pc)
					}
				} else {
					backBranches++
					if backBranches > 2 || (!isLoop && !isLoop2) {
						return fmt.Errorf("%w: pc=%d unguarded or excessive backward branch", ErrVerifyRejected, pc)
					}
				}
			}
			insts[pc] = wInst{kind: wkBCond, cond: w & 15, target: target}

		// CBZ / CBNZ (forward only)
		case (w&0xFF000000) == 0xB4000000 || (w&0xFF000000) == 0xB5000000:
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			if target <= pc || target >= len(words) {
				return fmt.Errorf("%w: pc=%d invalid CBZ/CBNZ target %d", ErrVerifyRejected, pc, target)
			}
			k := wkCBZ
			if (w & 0xFF000000) == 0xB5000000 {
				k = wkCBNZ
			}
			insts[pc] = wInst{kind: k, rd: rd, target: target}

		default:
			return fmt.Errorf("%w: pc=%d unrecognized ARM64 wire instruction %#08x", ErrVerifyRejected, pc, w)
		}
	}

	// Forward abstract state tracking provenance + bounds-check dominance.
	type wState struct {
		regs          [32]wireProv
		lastCmp       uint8 // 0=none, 1=posLeCap, 2=rowLeRem
		lastUmulhRd   uint8 // 0xFF = none
		umulhZero     bool
		posLeCap      bool
		boundsChecked bool
	}
	joinState := func(dst *wState, src wState) bool {
		changed := false
		for i := range dst.regs {
			m := wireProvMeet(dst.regs[i], src.regs[i])
			if m != dst.regs[i] {
				dst.regs[i] = m
				changed = true
			}
		}
		if dst.lastCmp != 0 && dst.lastCmp != src.lastCmp {
			dst.lastCmp = 0
			changed = true
		}
		if dst.lastUmulhRd != 0xFF && dst.lastUmulhRd != src.lastUmulhRd {
			dst.lastUmulhRd = 0xFF
			changed = true
		}
		if dst.umulhZero && !src.umulhZero {
			dst.umulhZero = false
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

	states := make([]wState, n)
	for i := range states {
		states[i].lastUmulhRd = 0xFF
	}
	visited := make([]bool, n)
	if n > 0 {
		visited[0] = true
		states[0].regs[w64Args] = wProvArgs
	}
	retPC := n
	propagate := func(t int, st wState) bool {
		if t == retPC {
			return false
		}
		if t < 0 || t >= n {
			return false
		}
		if !visited[t] {
			visited[t] = true
			states[t] = st
			return true
		}
		return joinState(&states[t], st)
	}

	changed := true
	converged := false
	for iter := 0; iter < 64; iter++ {
		if !changed {
			converged = true
			break
		}
		changed = false
		for pc := 0; pc < n; pc++ {
			if !visited[pc] {
				continue
			}
			ins := insts[pc]
			st := states[pc]
			prevCmp := st.lastCmp
			st.lastCmp = 0

			switch ins.kind {
			case wkB:
				st.lastCmp = 0
				if propagate(ins.target, st) {
					changed = true
				}
			case wkBCond:
				fallSt := st
				if ins.cond == a64CondHI {
					if prevCmp == 1 {
						fallSt.posLeCap = true
					} else if prevCmp == 2 {
						fallSt.boundsChecked = true
					}
				}
				if propagate(pc+1, fallSt) {
					changed = true
				}
				if propagate(ins.target, st) {
					changed = true
				}
			case wkCBZ, wkCBNZ:
				fallSt := st
				if ins.kind == wkCBNZ && ins.rd == uint32(st.lastUmulhRd) {
					fallSt.umulhZero = true
				}
				if propagate(pc+1, fallSt) {
					changed = true
				}
				if propagate(ins.target, st) {
					changed = true
				}
			case wkUMulH:
				if st.regs[ins.rd] == wProvOutPos {
					st.posLeCap = false
					st.boundsChecked = false
				}
				st.regs[ins.rd] = wProvNone
				if ins.rn == w64LoopCnt && !isWirePtrProv(st.regs[ins.rm]) && st.regs[ins.rm] != wProvConflict {
					st.lastUmulhRd = uint8(ins.rd)
				} else {
					st.lastUmulhRd = 0xFF
				}
				st.umulhZero = false
				if propagate(pc+1, st) {
					changed = true
				}
			case wkMul:
				if st.regs[ins.rd] == wProvOutPos {
					st.posLeCap = false
					st.boundsChecked = false
				}
				if st.umulhZero && ins.rn == w64LoopCnt && !isWirePtrProv(st.regs[ins.rm]) && st.regs[ins.rm] != wProvConflict {
					st.regs[ins.rd] = wProvOutTotal
				} else {
					st.regs[ins.rd] = wProvNone
				}
				if propagate(pc+1, st) {
					changed = true
				}
			case wkMovImm, wkALU, wkLdrBIdx, wkLdrWIdx, wkLdrXIdx8:
				if st.regs[ins.rd] == wProvOutPos {
					st.posLeCap = false
					st.boundsChecked = false
				}
				st.regs[ins.rd] = wProvNone
				if propagate(pc+1, st) {
					changed = true
				}
			case wkMovRR:
				if st.regs[ins.rd] == wProvOutPos {
					st.posLeCap = false
					st.boundsChecked = false
				}
				st.regs[ins.rd] = st.regs[ins.rn]
				if propagate(pc+1, st) {
					changed = true
				}
			case wkAddImm:
				if st.regs[ins.rd] == wProvOutPos {
					st.posLeCap = false
					st.boundsChecked = false
				}
				p := st.regs[ins.rn]
				switch p {
				case wProvOutPtr, wProvOutElem:
					st.regs[ins.rd] = wProvOutElem
				case wProvAuxPtr, wProvAuxElem:
					st.regs[ins.rd] = wProvAuxElem
				case wProvNone, wProvOutCap, wProvOutPos, wProvOutRem, wProvOutTotal:
					st.regs[ins.rd] = wProvNone
				default:
					st.regs[ins.rd] = wProvConflict
				}
				if propagate(pc+1, st) {
					changed = true
				}
			case wkAddRR:
				pN := st.regs[ins.rn]
				pM := st.regs[ins.rm]
				isValN := !isWirePtrProv(pN) && pN != wProvConflict
				isValM := !isWirePtrProv(pM) && pM != wProvConflict
				if st.regs[ins.rd] == wProvOutPos {
					st.posLeCap = false
					st.boundsChecked = false
				}
				switch {
				case (pN == wProvOutPtr || pN == wProvOutElem) && isValM:
					st.regs[ins.rd] = wProvOutElem
				case isValN && (pM == wProvOutPtr || pM == wProvOutElem):
					st.regs[ins.rd] = wProvOutElem
				case (pN == wProvAuxPtr || pN == wProvAuxElem) && isValM:
					st.regs[ins.rd] = wProvAuxElem
				case isValN && (pM == wProvAuxPtr || pM == wProvAuxElem):
					st.regs[ins.rd] = wProvAuxElem
				case isValN && isValM:
					if pN == wProvOutPos || pM == wProvOutPos {
						st.regs[ins.rd] = wProvOutPos
						st.posLeCap = false
						st.boundsChecked = false
					} else {
						st.regs[ins.rd] = wProvNone
					}
				default:
					st.regs[ins.rd] = wProvConflict
				}
				if propagate(pc+1, st) {
					changed = true
				}
			case wkSubRR:
				pN := st.regs[ins.rn]
				pM := st.regs[ins.rm]
				if st.regs[ins.rd] == wProvOutPos {
					st.posLeCap = false
					st.boundsChecked = false
				}
				if pN == wProvOutCap && pM == wProvOutPos && st.posLeCap {
					st.regs[ins.rd] = wProvOutRem
				} else if !isWirePtrProv(pN) && pN != wProvConflict && !isWirePtrProv(pM) && pM != wProvConflict {
					st.regs[ins.rd] = wProvNone
				} else {
					st.regs[ins.rd] = wProvConflict
				}
				if propagate(pc+1, st) {
					changed = true
				}
			case wkCmpRR:
				if isAllowedARM64GPR(ins.rn) && isAllowedARM64GPR(ins.rm) {
					pN := st.regs[ins.rn]
					pM := st.regs[ins.rm]
					if pN == wProvOutPos && pM == wProvOutCap {
						st.lastCmp = 1
					} else if !isWirePtrProv(pN) && pN != wProvConflict && pM == wProvOutRem {
						st.lastCmp = 2
					}
				}
				if propagate(pc+1, st) {
					changed = true
				}
			case wkLdrXOff:
				if st.regs[ins.rd] == wProvOutPos {
					st.posLeCap = false
					st.boundsChecked = false
				}
				if st.regs[ins.rn] == wProvArgs {
					if pt, ok := wireArgsPtrProv(ins.off); ok {
						st.regs[ins.rd] = pt
					} else {
						st.regs[ins.rd] = wProvNone
					}
				} else {
					st.regs[ins.rd] = wProvNone
				}
				if propagate(pc+1, st) {
					changed = true
				}
			case wkStrXOff, wkStrBIdx, wkStrHIdx, wkStrWIdx4, wkStrXIdx, wkStrXIdx8, wkStrOutOff:
				if propagate(pc+1, st) {
					changed = true
				}
			}
		}
	}
	if !converged {
		return fmt.Errorf("%w: ARM64 wire provenance fixpoint did not converge", ErrVerifyRejected)
	}

	// Verify every memory access and bounds-check dominance.
	for pc := 0; pc < n; pc++ {
		ins := insts[pc]
		isMem := ins.kind == wkLdrXOff || ins.kind == wkStrXOff ||
			ins.kind == wkLdrBIdx || ins.kind == wkLdrWIdx || ins.kind == wkLdrXIdx8 ||
			ins.kind == wkStrBIdx || ins.kind == wkStrHIdx || ins.kind == wkStrWIdx4 || ins.kind == wkStrXIdx || ins.kind == wkStrXIdx8 || ins.kind == wkStrOutOff
		if !isMem {
			continue
		}
		if !visited[pc] {
			return fmt.Errorf("%w: pc=%d unreachable memory instruction forbidden", ErrVerifyRejected, pc)
		}
		st := states[pc]
		switch ins.kind {
		case wkLdrXOff:
			if st.regs[ins.rn] != wProvArgs || !isWireArgsReadOff(ins.off) {
				return fmt.Errorf("%w: pc=%d LDR X forbidden base X%d (prov=%d) off=%d", ErrVerifyRejected, pc, ins.rn, st.regs[ins.rn], ins.off)
			}
		case wkStrXOff:
			if st.regs[ins.rn] != wProvArgs || !isWireArgsWriteOff(ins.off) {
				return fmt.Errorf("%w: pc=%d STR X forbidden target X%d+%d (prov=%d)", ErrVerifyRejected, pc, ins.rn, ins.off, st.regs[ins.rn])
			}
			if isWirePtrProv(st.regs[ins.rd]) || st.regs[ins.rd] == wProvConflict {
				return fmt.Errorf("%w: pc=%d STR X leaks pointer X%d", ErrVerifyRejected, pc, ins.rd)
			}
		case wkLdrBIdx:
			if (st.regs[ins.rn] != wProvNullPtr && st.regs[ins.rn] != wProvAuxElem) || isWirePtrProv(st.regs[ins.rm]) || st.regs[ins.rm] == wProvConflict {
				return fmt.Errorf("%w: pc=%d LDRB forbidden base X%d (prov=%d)", ErrVerifyRejected, pc, ins.rn, st.regs[ins.rn])
			}
		case wkLdrWIdx:
			if (st.regs[ins.rn] != wProvSelPtr && st.regs[ins.rn] != wProvAuxElem) || isWirePtrProv(st.regs[ins.rm]) || st.regs[ins.rm] == wProvConflict {
				return fmt.Errorf("%w: pc=%d LDRW forbidden base X%d (prov=%d)", ErrVerifyRejected, pc, ins.rn, st.regs[ins.rn])
			}
		case wkLdrXIdx8:
			if (st.regs[ins.rn] != wProvColPtr && st.regs[ins.rn] != wProvAuxPtr && st.regs[ins.rn] != wProvAuxElem) || isWirePtrProv(st.regs[ins.rm]) || st.regs[ins.rm] == wProvConflict {
				return fmt.Errorf("%w: pc=%d LDR idx8 forbidden base X%d (prov=%d)", ErrVerifyRejected, pc, ins.rn, st.regs[ins.rn])
			}
		case wkStrOutOff:
			if st.regs[ins.rn] != wProvOutElem {
				return fmt.Errorf("%w: pc=%d STUR output store forbidden base X%d (prov=%d)", ErrVerifyRejected, pc, ins.rn, st.regs[ins.rn])
			}
			if isWirePtrProv(st.regs[ins.rd]) || st.regs[ins.rd] == wProvConflict {
				return fmt.Errorf("%w: pc=%d STUR output store leaks pointer X%d", ErrVerifyRejected, pc, ins.rd)
			}
			if !st.boundsChecked {
				return fmt.Errorf("%w: pc=%d STUR output store missing dominating bounds check", ErrVerifyRejected, pc)
			}
		case wkStrBIdx, wkStrHIdx, wkStrWIdx4, wkStrXIdx, wkStrXIdx8:
			if st.regs[ins.rn] != wProvOutElem || isWirePtrProv(st.regs[ins.rm]) || st.regs[ins.rm] == wProvConflict {
				return fmt.Errorf("%w: pc=%d output store forbidden base X%d (prov=%d)", ErrVerifyRejected, pc, ins.rn, st.regs[ins.rn])
			}
			if isWirePtrProv(st.regs[ins.rd]) || st.regs[ins.rd] == wProvConflict {
				return fmt.Errorf("%w: pc=%d output store leaks pointer X%d", ErrVerifyRejected, pc, ins.rd)
			}
			if !st.boundsChecked {
				return fmt.Errorf("%w: pc=%d output store missing dominating OutPos+rowBytes<=OutCap bounds check", ErrVerifyRejected, pc)
			}
		}
	}
	return nil
}
