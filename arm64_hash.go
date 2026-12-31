package exprjit

import "fmt"

const (
	splitMix64C1 int64 = -4658895280553007687 // 0xbf58476d1ce4e5b9
	splitMix64C2 int64 = -7723592293110705685 // 0x94d049bb133111eb
)

// EmitARM64Hash compiles a verified SinkHashGroupSum or
// SinkHashGroupMinMaxSumCount program into ARM64 machine code with a dedicated
// bounded linear-probing loop (step < hashCap), verified by
// VerifyARM64HashCode. Returns (words, bytes, fastNoNullBytes, err).
// Uses HashCounts[slot] == 0 as the empty sentinel so every int64 key (including
// 0, -1, MinInt64, MaxInt64) is supported with zero reserved key values.
func (vp *VerifiedProgram) EmitARM64Hash() ([]uint32, []byte, []byte, error) {
	if vp == nil || (vp.Program.Sink != SinkHashGroupSum && vp.Program.Sink != SinkHashGroupMinMaxSumCount) {
		return nil, nil, nil, ErrInvalidIR
	}
	words, raw, err := vp.emitARM64HashGeneral()
	if err != nil {
		return nil, nil, nil, err
	}
	var noNullRaw []byte
	if vp.eligibleARM64HashFast() {
		if _, fastRaw, ferr := vp.emitARM64HashFast(); ferr == nil {
			noNullRaw = fastRaw
		}
	}
	return words, raw, noNullRaw, nil
}

// eligibleARM64HashFast reports whether vp is a direct un-filtered
// SinkHashGroupSum / SinkHashGroupMinMaxSumCount over a single value column
// (no nulls fast path).
func (vp *VerifiedProgram) eligibleARM64HashFast() bool {
	p := &vp.Program
	return p.FilterNode < 0 && p.ValueNode >= 0 && p.Nodes[p.ValueNode].Op == OpColRef && !vp.UsesBitset && vp.BitsetSlotMask == 0 && !vp.UsesF64
}

func (a *a64Asm) emitSplitMix64(dst, src, tmpA, tmpB uint32) {
	a.emitSplitMix64Regs(dst, src, tmpA, tmpB, -1, -1)
}

func (a *a64Asm) prfmIdx8(rn, rm uint32) {
	a.emit(0xF8A07800 | ((rm & 31) << 16) | ((rn & 31) << 5))
}

func (a *a64Asm) emitHashProbeBody(rKey, rVal, rCap, rMask, rKeys, rSums, rCnts, rSlot, rStep, rOutCnt uint32, isMinMax, hasCol2 bool, gc2 uint32) int {
	probeHead := a.pos()
	a.ldrIdx8(a64TmpA, rCnts, rSlot)
	emptyBranch := a.pos()
	a.cbz(a64TmpA, 0)
	a.ldrIdx8(a64TmpB, rKeys, rSlot)
	a.cmp(a64TmpB, rKey)
	var matchBranch, missKey1 int
	if hasCol2 {
		missKey1 = a.pos()
		a.bCond(a64CondNE, 0)
		// Preserve a64TmpA (HashCounts[slot]) while checking HashKeys2[slot] == k2.
		a.ldrOff(a64TmpB, a64Args, offHashKeys2Ptr)
		a.ldrIdx8(a64TmpB, a64TmpB, rSlot)
		a.ldrOff(a64TmpC, a64Args, offCols+gc2*8)
		a.ldrIdx8(a64TmpC, a64TmpC, a64Row)
		a.cmp(a64TmpB, a64TmpC)
		matchBranch = a.pos()
		a.bCond(a64CondEQ, 0)
		a.patchBCond(missKey1, a64CondNE, a.pos())
		if rMask == a64TmpC {
			a.subImm(a64TmpC, rCap, 1)
		}
	} else {
		matchBranch = a.pos()
		a.bCond(a64CondEQ, 0)
	}
	a.addImm(rSlot, rSlot, 1)
	a.and(rSlot, rSlot, rMask)
	a.addImm(rStep, rStep, 1)
	a.cmp(rStep, rCap)
	a.bCond(a64CondCC, probeHead-a.pos())

	// Overflow: table is completely full.
	a.movZ(a64TmpA, 1, 0)
	a.strOff(a64TmpA, a64Args, offHashOverflow)
	jmpDone1 := a.pos()
	a.b(0)

	// Empty slot: insert (key[, key2], val, count=1[, min=val, max=val]), bump HashGroups
	// and record touched slot index when HashTouchedPtr != 0 && HashTouchedLen < HashTouchedCap.
	a.patchCBZ(emptyBranch, a64TmpA, a.pos())
	a.strIdx8(rKey, rKeys, rSlot)
	if hasCol2 {
		a.ldrOff(a64TmpB, a64Args, offHashKeys2Ptr)
		a.ldrOff(a64TmpC, a64Args, offCols+gc2*8)
		a.ldrIdx8(a64TmpC, a64TmpC, a64Row)
		a.strIdx8(a64TmpC, a64TmpB, rSlot)
	}
	a.strIdx8(rVal, rSums, rSlot)
	a.movZ(a64TmpA, 1, 0)
	a.strIdx8(a64TmpA, rCnts, rSlot)
	if isMinMax {
		a.ldrOff(a64TmpB, a64Args, offHashMinsPtr)
		a.strIdx8(rVal, a64TmpB, rSlot)
		a.ldrOff(a64TmpB, a64Args, offHashMaxsPtr)
		a.strIdx8(rVal, a64TmpB, rSlot)
	}
	a.ldrOff(a64TmpA, a64Args, offHashGroups)
	a.addImm(a64TmpA, a64TmpA, 1)
	a.strOff(a64TmpA, a64Args, offHashGroups)
	a.ldrOff(a64TmpA, a64Args, offHashTouchedLen)
	a.ldrOff(a64TmpB, a64Args, offHashTouchedPtr)
	skipTouchPtr := a.pos()
	a.cbz(a64TmpB, 0)
	a.ldrOff(a64TmpC, a64Args, offHashTouchedCap)
	a.cmp(a64TmpA, a64TmpC)
	skipTouchCap := a.pos()
	a.bCond(a64CondHS, 0)
	a.strWIdx4(rSlot, a64TmpB, a64TmpA)
	skipTouchWrite := a.pos()
	a.patchCBZ(skipTouchPtr, a64TmpB, skipTouchWrite)
	a.patchBCond(skipTouchCap, a64CondHS, skipTouchWrite)
	a.addImm(a64TmpA, a64TmpA, 1)
	a.strOff(a64TmpA, a64Args, offHashTouchedLen)
	a.addImm(rOutCnt, rOutCnt, 1)
	jmpDone2 := a.pos()
	a.b(0)

	// Matching key: accumulate sum, count[, min, max].
	a.patchBCond(matchBranch, a64CondEQ, a.pos())
	a.ldrIdx8(a64TmpB, rSums, rSlot)
	a.add(a64TmpB, a64TmpB, rVal)
	a.strIdx8(a64TmpB, rSums, rSlot)
	a.addImm(a64TmpA, a64TmpA, 1)
	a.strIdx8(a64TmpA, rCnts, rSlot)
	if isMinMax {
		a.ldrOff(a64TmpB, a64Args, offHashMinsPtr)
		a.ldrIdx8(a64TmpA, a64TmpB, rSlot)
		a.cmp(rVal, a64TmpA)
		a.csel(a64TmpA, rVal, a64TmpA, a64CondLT)
		a.strIdx8(a64TmpA, a64TmpB, rSlot)
		a.ldrOff(a64TmpB, a64Args, offHashMaxsPtr)
		a.ldrIdx8(a64TmpA, a64TmpB, rSlot)
		a.cmp(rVal, a64TmpA)
		a.csel(a64TmpA, rVal, a64TmpA, a64CondGT)
		a.strIdx8(a64TmpA, a64TmpB, rSlot)
	}
	a.addImm(rOutCnt, rOutCnt, 1)

	done := a.pos()
	a.patchB(jmpDone1, done)
	a.patchB(jmpDone2, done)
	return done
}

func (a *a64Asm) emitHashProbe(rKey, rVal, rCap, rMask, rKeys, rSums, rCnts, rSlot, rStep, rOutCnt uint32, isMinMax, hasCol2 bool, gc2 uint32) int {
	if hasCol2 {
		a.ldrOff(a64TmpB, a64Args, offCols+gc2*8)
		a.ldrIdx8(rSlot, a64TmpB, a64Row)
		a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
		a.eor(rSlot, rKey, rSlot)
		a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
	} else {
		a.emitSplitMix64(rSlot, rKey, a64TmpA, a64TmpB)
	}
	a.and(rSlot, rSlot, rMask)
	a.movZ(rStep, 0, 0)
	return a.emitHashProbeBody(rKey, rVal, rCap, rMask, rKeys, rSums, rCnts, rSlot, rStep, rOutCnt, isMinMax, hasCol2, gc2)
}

// emitARM64HashFast hoists all column and hash-table pointers into X8..X13 for
// zero-null unfiltered GROUP BY key[, key2] SUM(val) with PRFM lookahead, zero
// spills, and zero args reloads on the 1-col hot path.
func (vp *VerifiedProgram) emitARM64HashFast() ([]uint32, []byte, error) {
	p := &vp.Program
	gc := uint32(p.GroupCol)
	hasCol2 := p.HasGroupCol2
	gc2 := uint32(p.GroupCol2)
	vc := uint32(p.Nodes[p.ValueNode].Col)

	const (
		rKey    uint32 = 6
		rVal    uint32 = 7
		rGrpCol uint32 = 8
		rCap    uint32 = 9
		rOutCnt uint32 = 10
		rKeys   uint32 = 11
		rSums   uint32 = 12
		rCnts   uint32 = 13
		rSlot   uint32 = 14
		rStep   uint32 = 15
	)

	var a a64Asm
	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.ldrOff(rCap, a64Args, offHashCap)
	a.ldrOff(rOutCnt, a64Args, offOutCount)
	a.ldrOff(rKeys, a64Args, offHashKeysPtr)
	a.ldrOff(rSums, a64Args, offHashSumsPtr)
	a.ldrOff(rCnts, a64Args, offHashCountsPtr)
	a.ldrOff(rGrpCol, a64Args, offCols+gc*8)
	a.movZ(a64Row, 0, 0)

	loopHead := a.pos()
	// PRFM PLDL1KEEP lookahead for row+8 hash bucket when row+8 < count.
	a.addImm(a64TmpA, a64Row, 8)
	a.cmp(a64TmpA, a64Count)
	skipPref := a.pos()
	a.bCond(a64CondHS, 0)
	if hasCol2 {
		a.ldrOff(a64TmpC, a64Args, offCols+gc2*8)
		a.ldrIdx8(rSlot, a64TmpC, a64TmpA)
		a.ldrIdx8(rVal, rGrpCol, a64TmpA)
		a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
		a.eor(rSlot, rVal, rSlot)
		a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
	} else {
		a.ldrIdx8(rStep, rGrpCol, a64TmpA)
		a.emitSplitMix64(rSlot, rStep, a64TmpA, a64TmpB)
	}
	a.subImm(a64TmpC, rCap, 1)
	a.and(rSlot, rSlot, a64TmpC)
	a.prfmIdx8(rCnts, rSlot)
	a.patchBCond(skipPref, a64CondHS, a.pos())

	a.ldrIdx8(rKey, rGrpCol, a64Row)
	if hasCol2 {
		a.ldrOff(a64TmpC, a64Args, offCols+gc2*8)
		a.ldrIdx8(rSlot, a64TmpC, a64Row)
		a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
		a.eor(rSlot, rKey, rSlot)
		a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
	} else {
		a.emitSplitMix64(rSlot, rKey, a64TmpA, a64TmpB)
	}
	if vc == gc {
		a.orr(rVal, a64XZR, rKey)
	} else {
		a.ldrOff(a64TmpC, a64Args, offCols+vc*8)
		a.ldrIdx8(rVal, a64TmpC, a64Row)
	}
	a.subImm(a64TmpC, rCap, 1) // rMask = rCap - 1 in parallel; frees X10 for rOutCnt!
	a.and(rSlot, rSlot, a64TmpC)
	a.movZ(rStep, 0, 0)

	a.emitHashProbeBody(rKey, rVal, rCap, a64TmpC, rKeys, rSums, rCnts, rSlot, rStep, rOutCnt, p.Sink == SinkHashGroupMinMaxSumCount, hasCol2, gc2)

	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, loopHead-a.pos())

	a.strOff(rOutCnt, a64Args, offOutCount)
	a.patchCBZ(earlyRet, a64Count, a.pos())
	a.emit(a64RET)
	return a.finalize(VerifyARM64HashCode, "hash-fast")
}

func (vp *VerifiedProgram) emitARM64HashGeneral() ([]uint32, []byte, error) {
	p := &vp.Program
	var a a64Asm

	const (
		rOutCnt uint32 = 8
		rCap    uint32 = 9
		rMask   uint32 = 10
		rKeys   uint32 = 11
		rSums   uint32 = 12
		rCnts   uint32 = 13
		rSlot   uint32 = 14
		rStep   uint32 = 15
	)

	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.ldrOff(rCap, a64Args, offHashCap)
	a.movZ(a64TmpA, 1, 0)
	a.sub(rMask, rCap, a64TmpA)
	a.ldrOff(rKeys, a64Args, offHashKeysPtr)
	a.ldrOff(rSums, a64Args, offHashSumsPtr)
	a.ldrOff(rCnts, a64Args, offHashCountsPtr)
	a.ldrOff(rOutCnt, a64Args, offOutCount)
	a.movZ(a64Row, 0, 0)

	loopHead := a.pos()
	a.movZ(a64NullLo, 0, 0)
	a.movZ(a64NullHi, 0, 0)

	for i, n := range p.Nodes {
		if err := a.spillEmitNode(i, n, true); err != nil {
			return nil, nil, err
		}
	}
	if vp.UsesStrView {
		a.ldrOff(rCap, a64Args, offHashCap)
		a.subImm(rMask, rCap, 1)
		a.ldrOff(rKeys, a64Args, offHashKeysPtr)
		a.ldrOff(rSums, a64Args, offHashSumsPtr)
		a.ldrOff(rCnts, a64Args, offHashCountsPtr)
	}

	skipFiltNull, skipFiltFalse, skipValNull, skipGrpNull, skipGrpNull2 := -1, -1, -1, -1, -1
	if p.FilterNode >= 0 {
		a.getNull(a64TmpA, p.FilterNode)
		skipFiltNull = a.pos()
		a.cbnz(a64TmpA, 0)
		a.spillLoadNode(a64TmpA, p.FilterNode)
		skipFiltFalse = a.pos()
		a.cbz(a64TmpA, 0)
	}
	a.getNull(a64TmpA, p.ValueNode)
	skipValNull = a.pos()
	a.cbnz(a64TmpA, 0)

	gc := uint32(p.GroupCol)
	hasCol2 := p.HasGroupCol2
	gc2 := uint32(p.GroupCol2)
	skipGrpNull = a.spillEmitGroupNullCheck(gc)
	if hasCol2 {
		skipGrpNull2 = a.spillEmitGroupNullCheck(gc2)
	}

	// Both null checks passed: X6 (rKey) and X7 (rVal) are free.
	a.ldrOff(a64TmpB, a64Args, offCols+gc*8)
	a.ldrIdx8(a64NullLo, a64TmpB, a64Row)
	if hasCol2 {
		a.ldrOff(a64TmpB, a64Args, offCols+gc2*8)
		a.ldrIdx8(rSlot, a64TmpB, a64Row)
		a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
		a.eor(rSlot, a64NullLo, rSlot)
		a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
		a.and(rSlot, rSlot, rMask)
		a.spillLoadNode(a64NullHi, p.ValueNode)
		a.movZ(rStep, 0, 0)
		a.emitHashProbeBody(a64NullLo, a64NullHi, rCap, rMask, rKeys, rSums, rCnts, rSlot, rStep, rOutCnt, p.Sink == SinkHashGroupMinMaxSumCount, true, gc2)
	} else {
		a.spillLoadNode(a64NullHi, p.ValueNode)
		a.emitHashProbe(a64NullLo, a64NullHi, rCap, rMask, rKeys, rSums, rCnts, rSlot, rStep, rOutCnt, p.Sink == SinkHashGroupMinMaxSumCount, false, 0)
	}

	nextRow := a.pos()
	if skipFiltNull >= 0 {
		a.patchCBNZ(skipFiltNull, a64TmpA, nextRow)
	}
	if skipFiltFalse >= 0 {
		a.patchCBZ(skipFiltFalse, a64TmpA, nextRow)
	}
	if skipValNull >= 0 {
		a.patchCBNZ(skipValNull, a64TmpA, nextRow)
	}
	if skipGrpNull >= 0 {
		a.patchCBNZ(skipGrpNull, a64TmpA, nextRow)
	}
	if skipGrpNull2 >= 0 {
		a.patchCBNZ(skipGrpNull2, a64TmpA, nextRow)
	}

	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, loopHead-a.pos())

	a.strOff(rOutCnt, a64Args, offOutCount)
	a.patchCBZ(earlyRet, a64Count, a.pos())
	a.emit(a64RET)

	return a.finalize(VerifyARM64HashCode, "hash")
}

// VerifyARM64HashCode validates an emitted ARM64 SinkHashGroupSum stream.
// Enforces strict caller-saved X0..X15 writes, immutable X0 (argsPtr),
// in-bounds instruction targets, sound pointer-provenance taint proof, and
// strictly bounded outer row loop (ADD X1,#1; CMP X1,X2; B.LT) plus inner
// linear-probe loop (ADD X15,#1; CMP X15,X9; B.CC) where X9 derives from
// offHashCap.
func VerifyARM64HashCode(words []uint32) error {
	if len(words) == 0 {
		return fmt.Errorf("%w: empty ARM64 hash stream", ErrVerifyRejected)
	}
	if words[len(words)-1] != a64RET {
		return fmt.Errorf("%w: ARM64 hash stream must end with RET", ErrVerifyRejected)
	}

	type ef struct {
		dst            uint32
		isPtrLoad      bool
		isAddPtr       bool
		isMovPtr       bool
		rn, rm         uint32
		derefBase      uint32
		hasDeref       bool
		isUncond       bool
		isCond         bool
		target         int
		clobMask       uint16
		isCapLoad      bool
		isProbeCapLoad bool
	}
	effects := make([]ef, len(words)-1)

	wantOuterInc := uint32(0x91000421) // ADD X1, X1, #1
	wantOuterCmp := uint32(0xEB02003F) // CMP X1, X2
	wantProbeInc := uint32(0x910005EF) // ADD X15, X15, #1
	wantProbeCmp := uint32(0xEB0901FF) // CMP X15, X9
	wantCapLoad := uint32(0xF9400000 | ((offHashCap >> 3) << 10) | (a64Args << 5) | 9)

	outerBacks, probeBacks, probeSlotBacks, strViewBacks := 0, 0, 0, 0
	seenCapLoad := false
	probeCapX4Valid := false
	strViewLenMask := uint16(0)
	strViewBoundX4Valid := false
	checkDst := func(pc int, rd uint32, allowXZR bool) error {
		if allowXZR && rd == 31 {
			return nil
		}
		if rd >= 16 {
			return fmt.Errorf("%w: pc=%d writes forbidden register X%d", ErrVerifyRejected, pc, rd)
		}
		if rd == a64Args {
			return fmt.Errorf("%w: pc=%d modifies immutable argsPtr X0", ErrVerifyRejected, pc)
		}
		return nil
	}

	for pc := range len(words) - 1 {
		w := words[pc]
		if (w&0xFFE0001F) == 0xD4000001 || (w&0xFFE00000) == 0xD4200000 ||
			(w&0xFF000000) == 0xD5000000 || (w&0xFC000000) == 0x94000000 ||
			(w&0xFFFFFC1F) == 0xD61F0000 || (w&0xFFFFFC1F) == 0xD63F0000 || w == a64RET {
			return fmt.Errorf("%w: pc=%d forbidden ARM64 hash opcode %#08x", ErrVerifyRejected, pc, w)
		}
		rd, rn, rm := w&31, (w>>5)&31, (w>>16)&31
		var e ef
		switch {
		case (w&0xFF800000) == 0xD2800000 || (w&0xFF800000) == 0xF2800000 || (w&0xFF800000) == 0x92800000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			e.clobMask = 1 << rd
		case (w & 0xFFC00000) == 0x91000000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if rn < 16 {
				e.isMovPtr = true
				e.dst, e.rn = rd, rn
			} else {
				e.clobMask = 1 << rd
			}
		case (w & 0xFFC00000) == 0xD1000000: // SUB Xd, Xn, #imm12
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			e.clobMask = 1 << rd
		case (w & 0xFFE0FC00) == 0x8B000000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			e.isAddPtr, e.dst, e.rn, e.rm = true, rd, rn, rm
		case (w&0xFFE0FC00) == 0xCB000000 || (w&0xFFE0FC00) == 0xEB000000 ||
			(w&0xFFE0FC00) == 0x9B007C00 || (w&0xFFE0FC00) == 0x9B407C00 ||
			(w&0xFFE0FC00) == 0x8A000000 || (w&0xFFE0FC00) == 0xAA000000 ||
			(w&0xFFE0FC00) == 0xCA000000 || (w&0xFFE0FC00) == 0x8A200000 ||
			(w&0xFFE0FC00) == 0x9AC02000 || (w&0xFFE0FC00) == 0x9AC02400 ||
			(w&0xFFE0FC00) == 0x9AC02800:
			if err := checkDst(pc, rd, (w&0xFFE0FC00) == 0xEB000000); err != nil {
				return err
			}
			if (w&0xFFE0FC00) == 0xAA000000 && rn == a64XZR && rm < 16 {
				e.isMovPtr = true
				e.dst, e.rn = rd, rm
			} else if rd < 16 {
				if (w&0xFFE0FC00) == 0x9B007C00 && rd == a64TmpB &&
					(((strViewLenMask & (1 << rn)) != 0) || ((strViewLenMask & (1 << rm)) != 0)) {
					strViewBoundX4Valid = true
				}
				e.clobMask = 1 << rd
			}
		case (w & 0xFFC00000) == 0xF1000000: // CMP imm12
			if rd != a64XZR {
				return fmt.Errorf("%w: pc=%d non-XZR SUBS", ErrVerifyRejected, pc)
			}
		case (w&0xFFC00000) == 0xD3400000 || (w&0xFFC00000) == 0xB3400000 || (w&0xFFC00000) == 0x93400000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			e.clobMask = 1 << rd
		case (w&0xFFE00C00) == 0x9A800000 || (w&0xFFE00C00) == 0x9A800400 ||
			(w&0xFFE00C00) == 0xDA800000 || (w&0xFFE00C00) == 0xDA800400:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			e.clobMask = 1 << rd
		case (w&0xFFC00000) == 0xF9400000 || (w&0xFFC00000) == 0xF9000000:
			isLoad := (w & 0xFFC00000) == 0xF9400000
			byteOff := ((w >> 10) & 0xFFF) * 8
			if isLoad {
				if err := checkDst(pc, rd, false); err != nil {
					return err
				}
				e.clobMask = 1 << rd
			}
			if rn == a64Args {
				if byteOff >= batchArgsSize || (!isLoad && byteOff < offOutCount) {
					return fmt.Errorf("%w: pc=%d bad args offset %d", ErrVerifyRejected, pc, byteOff)
				}
				if isLoad && isARM64ArgsPtrOffset(byteOff) {
					e.isPtrLoad = true
					e.dst = rd
				}
				if isLoad && w == wantCapLoad {
					e.isCapLoad = true
					seenCapLoad = true
				}
				if isLoad && rd == a64TmpB && isProbeSlotCapOffset(byteOff) {
					e.isProbeCapLoad = true
				}
				if isLoad && (isStrViewTargetLenOffset(byteOff) || isStrViewArenaLenOffset(byteOff)) {
					strViewLenMask |= 1 << rd
				} else if isLoad {
					strViewLenMask &^= 1 << rd
				}
				if isLoad && rd == a64TmpB {
					strViewBoundX4Valid = false
				}
			} else {
				e.hasDeref = true
				e.derefBase = rn
			}
		case (w&0xFFE0FC00) == 0xF8607800 || (w&0xFFE0FC00) == 0xF8207800 || (w&0xFFE0FC00) == 0xB8207800 ||
			(w&0xFFE0FC00) == 0x38606800 || (w&0xFFE0FC00) == 0x78607800 || (w&0xFFE0FC00) == 0xB8607800:
			isLoad := (w&0xFFE0FC00) == 0xF8607800 || (w&0xFFE0FC00) == 0x38606800 || (w&0xFFE0FC00) == 0x78607800 || (w&0xFFE0FC00) == 0xB8607800
			if isLoad {
				if err := checkDst(pc, rd, false); err != nil {
					return err
				}
				e.clobMask = 1 << rd
			}
			e.hasDeref = true
			e.derefBase = rn
		case (w & 0xFFE0FC00) == 0xF8A07800: // PRFM PLDL1KEEP, [Xn, Xm, LSL #3]
			if rd != 0 {
				return fmt.Errorf("%w: pc=%d PRFM invalid prfop %d (only PLDL1KEEP=0 allowed)", ErrVerifyRejected, pc, rd)
			}
			if rn >= 16 || rm >= 16 {
				return fmt.Errorf("%w: pc=%d PRFM invalid regs X%d, X%d", ErrVerifyRejected, pc, rn, rm)
			}
			e.hasDeref = true
			e.derefBase = rn
		// Scalar FP (strictly D0..D7, D16..D31): FMOV Xd,Dn / FMOV Dd,Xn / SCVTF Dd,Xn / FCVTZS Xd,Dn
		case (w&0xFFFFFC00) == 0x9E660000 || (w&0xFFFFFC00) == 0x9E670000 || (w&0xFFFFFC00) == 0x9E620000 || (w&0xFFFFFC00) == 0x9E780000:
			if (w&0xFFFFFC00) == 0x9E660000 || (w&0xFFFFFC00) == 0x9E780000 {
				if err := checkDst(pc, rd, false); err != nil {
					return err
				}
				if !isAllowedARM64VReg(rn) {
					return fmt.Errorf("%w: pc=%d hash FMOV/FCVTZS reads forbidden D%d", ErrVerifyRejected, pc, rn)
				}
				e.clobMask = 1 << rd
			} else {
				if !isAllowedARM64VReg(rd) || rn >= 16 {
					return fmt.Errorf("%w: pc=%d hash FP convert invalid D%d, X%d", ErrVerifyRejected, pc, rd, rn)
				}
			}
		// Scalar FP ALU & FCMP (strictly D0..D7, D16..D31)
		case (w&0xFFE0FC00) == 0x1E602800 ||
			(w&0xFFE0FC00) == 0x1E603800 ||
			(w&0xFFE0FC00) == 0x1E600800 ||
			(w&0xFFE0FC00) == 0x1E601800 ||
			(w&0xFFFFFC00) == 0x1E614000 ||
			(w&0xFFFFFC00) == 0x1E60C000 ||
			(w&0xFFFFFC00) == 0x1E61C000 ||
			(w&0xFFE0FC1F) == 0x1E602000:
			if !isAllowedARM64VReg(rd) && (w&0xFFE0FC1F) != 0x1E602000 {
				return fmt.Errorf("%w: pc=%d hash scalar FP writes forbidden D%d", ErrVerifyRejected, pc, rd)
			}
			if !isAllowedARM64VReg(rn) {
				return fmt.Errorf("%w: pc=%d hash scalar FP reads forbidden D%d", ErrVerifyRejected, pc, rn)
			}
			if (w&0xFFFFFC00) != 0x1E614000 && (w&0xFFFFFC00) != 0x1E60C000 && (w&0xFFFFFC00) != 0x1E61C000 && !isAllowedARM64VReg(rm) {
				return fmt.Errorf("%w: pc=%d hash scalar FP reads forbidden D%d", ErrVerifyRejected, pc, rm)
			}
		case (w & 0xFC000000) == 0x14000000:
			off := int(int32(w<<6) >> 6)
			target := pc + off
			if off <= 0 || target >= len(words) {
				return fmt.Errorf("%w: pc=%d invalid unconditional B target=%d", ErrVerifyRejected, pc, target)
			}
			e.isUncond, e.target = true, target
		case (w & 0xFF000010) == 0x54000000:
			off := int(int32(w<<8) >> 13)
			target := pc + off
			if target < 0 || target >= len(words) {
				return fmt.Errorf("%w: pc=%d B.cond out of bounds %d", ErrVerifyRejected, pc, target)
			}
			cond := w & 15
			if off <= 0 {
				if cond == a64CondLT && pc >= 2 && words[pc-2] == wantOuterInc && words[pc-1] == wantOuterCmp {
					outerBacks++
				} else if cond == a64CondCC && seenCapLoad && pc >= 2 && words[pc-2] == wantProbeInc && words[pc-1] == wantProbeCmp {
					probeBacks++
				} else if cond == a64CondLT && probeCapX4Valid && pc >= 2 && words[pc-2] == 0x910004A5 && words[pc-1] == 0xEB0400BF {
					probeSlotBacks++
				} else if cond == a64CondLT && pc >= 3 && isARM64StrViewLenLoad(words[pc-3]) && words[pc-2] == 0x910004A5 && words[pc-1] == 0xEB0400BF {
					strViewBacks++
				} else if cond == a64CondLT && strViewBoundX4Valid && pc >= 2 && target < pc-2 && words[pc-2] == 0x910004A5 && words[pc-1] == 0xEB0400BF {
					okBody := true
					for p := target; p < pc-2; p++ {
						pe := effects[p]
						wm := pe.clobMask
						if pe.isPtrLoad || pe.isMovPtr || pe.isAddPtr {
							wm |= 1 << pe.dst
						}
						if (wm & ((1 << a64TmpB) | (1 << a64TmpC))) != 0 {
							okBody = false
							break
						}
					}
					if !okBody {
						return fmt.Errorf("%w: pc=%d unguarded backward branch", ErrVerifyRejected, pc)
					}
					strViewBacks++
				} else {
					return fmt.Errorf("%w: pc=%d unguarded backward branch", ErrVerifyRejected, pc)
				}
				if outerBacks > 1 || probeBacks > 1 || probeSlotBacks > 16 || strViewBacks > 32 {
					return fmt.Errorf("%w: pc=%d excessive backward branches", ErrVerifyRejected, pc)
				}
			}
			e.isCond, e.target = true, target
		case (w&0xFF000000) == 0xB4000000 || (w&0xFF000000) == 0xB5000000:
			off := int(int32(w<<8) >> 13)
			target := pc + off
			if off <= 0 || target >= len(words) {
				return fmt.Errorf("%w: pc=%d invalid CBZ/CBNZ target=%d", ErrVerifyRejected, pc, target)
			}
			e.isCond, e.target = true, target
		// REV Xd, Xn (0xDAC00C00) / REV Wd, Wn (0x5AC00800)
		case (w&0xFFFFFC00) == 0xDAC00C00 || (w&0xFFFFFC00) == 0x5AC00800:
			if !isAllowedARM64GPR(rd) || rd == a64Args || rd == a64Row || (!isAllowedARM64GPR(rn) && rn != a64XZR) {
				return fmt.Errorf("%w: pc=%d forbidden REV regs X%d, X%d", ErrVerifyRejected, pc, rd, rn)
			}
			e.clobMask = 1 << rd
		default:
			return fmt.Errorf("%w: pc=%d unknown ARM64 hash word %#08x", ErrVerifyRejected, pc, w)
		}
		if rd == 9 && !e.isCapLoad && (e.isMovPtr || e.isAddPtr || e.isPtrLoad || (e.clobMask&(1<<9)) != 0) && !e.hasDeref && (w&0xFFC00000) != 0xF9000000 {
			seenCapLoad = false
		}
		if e.isPtrLoad || e.isMovPtr || e.isAddPtr {
			strViewLenMask &^= 1 << e.dst
			if e.dst == a64TmpB {
				strViewBoundX4Valid = false
			}
		} else if e.clobMask != 0 {
			isStrViewLenLoadInst := (w&0xFFC00000) == 0xF9400000 && rn == a64Args && (isStrViewTargetLenOffset(((w>>10)&0xFFF)<<3) || isStrViewArenaLenOffset(((w>>10)&0xFFF)<<3))
			isStrViewMulBound := (w&0xFFE0FC00) == 0x9B007C00 && rd == a64TmpB
			if !isStrViewLenLoadInst {
				strViewLenMask &^= e.clobMask
			}
			if (e.clobMask&(1<<a64TmpB)) != 0 && !isStrViewMulBound {
				strViewBoundX4Valid = false
			}
		}
		if e.hasDeref && ((w&0xFFE0FC00) == 0xF8607800 || (w&0xFFE0FC00) == 0x38606800 || (w&0xFFE0FC00) == 0x78607800 || (w&0xFFE0FC00) == 0xB8607800) && rd == 9 {
			seenCapLoad = false
		}
		if e.isProbeCapLoad {
			probeCapX4Valid = true
		} else if (e.clobMask&(1<<a64TmpB)) != 0 || ((e.isMovPtr || e.isAddPtr || e.isPtrLoad) && e.dst == a64TmpB) {
			probeCapX4Valid = false
		}
		effects[pc] = e
	}

	// Sound forward abstract pointer-provenance taint proof.
	n := len(effects)
	if n > 0 {
		var inMaskBuf [256]uint16
		var visitedBuf [256]bool
		var inMask []uint16
		var visited []bool
		if n <= len(inMaskBuf) {
			inMask = inMaskBuf[:n]
			visited = visitedBuf[:n]
		} else {
			inMask = make([]uint16, n)
			visited = make([]bool, n)
		}
		visited[0] = true
		changed := true
		for iter := 0; changed && iter < 64; iter++ {
			changed = false
			for pc, e := range effects {
				if !visited[pc] {
					continue
				}
				m := inMask[pc]
				if e.isPtrLoad {
					m |= 1 << e.dst
				} else if e.isMovPtr {
					if e.rn < 16 && (m&(1<<e.rn)) != 0 {
						m |= 1 << e.dst
					} else {
						m &^= 1 << e.dst
					}
				} else if e.isAddPtr {
					p1 := e.rn < 16 && (m&(1<<e.rn)) != 0
					p2 := e.rm < 16 && (m&(1<<e.rm)) != 0
					if p1 != p2 {
						m |= 1 << e.dst
					} else {
						m &^= 1 << e.dst
					}
				} else {
					m &^= e.clobMask
				}
				prop := func(t int) {
					if t >= n {
						return
					}
					if !visited[t] {
						visited[t] = true
						inMask[t] = m
						changed = true
					} else if nm := inMask[t] & m; nm != inMask[t] {
						inMask[t] = nm
						changed = true
					}
				}
				if e.isUncond {
					prop(e.target)
				} else if e.isCond {
					prop(pc + 1)
					prop(e.target)
				} else {
					prop(pc + 1)
				}
			}
		}
		for pc, e := range effects {
			if visited[pc] && e.hasDeref && (e.derefBase >= 16 || (inMask[pc]&(1<<e.derefBase)) == 0) {
				return fmt.Errorf("%w: pc=%d dereferences untrusted base X%d", ErrVerifyRejected, pc, e.derefBase)
			}
		}
	}
	return nil
}

// emitGroupedAggSlot emits one aggregate update at slot index rGrp (X8..X15)
// into HashAggVals[ai][rGrp] / HashAggCounts[ai][rGrp]. Preserves a64NullLo,
// a64NullHi, and all registers X8..X15.
func (a *a64Asm) emitGroupedAggSlot(ai int, agg AggSpec, rGrp uint32, checkNulls bool) error {
	valOff := uint32(offHashAggValsPtr + ai*8)
	cntOff := uint32(offHashAggCountsPtr + ai*8)
	skipValNull := -1
	if checkNulls && agg.ValueNode >= 0 {
		a.getNull(a64TmpA, int(agg.ValueNode))
		skipValNull = a.pos()
		a.cbnz(a64TmpA, 0)
	}
	switch agg.Op {
	case AggCount:
		a.ldrOff(a64TmpB, a64Args, cntOff)
		a.ldrIdx8(a64TmpA, a64TmpB, rGrp)
		a.addImm(a64TmpA, a64TmpA, 1)
		a.strIdx8(a64TmpA, a64TmpB, rGrp)
	case AggSumI64:
		a.spillLoadNode(a64TmpA, int(agg.ValueNode))
		a.ldrOff(a64TmpB, a64Args, valOff)
		a.ldrIdx8(a64TmpC, a64TmpB, rGrp)
		a.add(a64TmpC, a64TmpC, a64TmpA)
		a.strIdx8(a64TmpC, a64TmpB, rGrp)
		a.ldrOff(a64TmpB, a64Args, cntOff)
		a.ldrIdx8(a64TmpC, a64TmpB, rGrp)
		a.addImm(a64TmpC, a64TmpC, 1)
		a.strIdx8(a64TmpC, a64TmpB, rGrp)
	case AggMinI64, AggMaxI64:
		a.spillLoadNode(a64TmpA, int(agg.ValueNode))
		a.ldrOff(a64TmpB, a64Args, cntOff)
		a.ldrIdx8(a64TmpC, a64TmpB, rGrp)
		hasInit := a.pos()
		a.cbnz(a64TmpC, 0)
		a.movZ(a64TmpC, 1, 0)
		a.strIdx8(a64TmpC, a64TmpB, rGrp)
		a.ldrOff(a64TmpB, a64Args, valOff)
		a.strIdx8(a64TmpA, a64TmpB, rGrp)
		doneMM := a.pos()
		a.b(0)
		a.patchCBNZ(hasInit, a64TmpC, a.pos())
		a.addImm(a64TmpC, a64TmpC, 1)
		a.strIdx8(a64TmpC, a64TmpB, rGrp)
		a.ldrOff(a64TmpB, a64Args, valOff)
		a.ldrIdx8(a64TmpC, a64TmpB, rGrp)
		a.cmp(a64TmpA, a64TmpC)
		cond := a64CondLT
		if agg.Op == AggMaxI64 {
			cond = a64CondGT
		}
		a.csel(a64TmpC, a64TmpA, a64TmpC, cond)
		a.strIdx8(a64TmpC, a64TmpB, rGrp)
		a.patchB(doneMM, a.pos())
	case AggSumF64:
		a.spillLoadNode(a64TmpA, int(agg.ValueNode))
		a.fmovXtoD(1, a64TmpA)
		a.ldrOff(a64TmpB, a64Args, cntOff)
		a.ldrIdx8(a64TmpC, a64TmpB, rGrp)
		hasInit := a.pos()
		a.cbnz(a64TmpC, 0)
		// Match EvalInterpreted: treat initial accumulator as +0.0 when count == 0.
		a.movZ(a64TmpC, 0, 0)
		a.fmovXtoD(0, a64TmpC)
		a.faddD(0, 0, 1)
		a.fmovDtoX(a64TmpA, 0)
		a.movZ(a64TmpC, 1, 0)
		a.strIdx8(a64TmpC, a64TmpB, rGrp)
		a.ldrOff(a64TmpB, a64Args, valOff)
		a.strIdx8(a64TmpA, a64TmpB, rGrp)
		doneSum := a.pos()
		a.b(0)
		a.patchCBNZ(hasInit, a64TmpC, a.pos())
		a.addImm(a64TmpC, a64TmpC, 1)
		a.strIdx8(a64TmpC, a64TmpB, rGrp)
		a.ldrOff(a64TmpB, a64Args, valOff)
		a.ldrIdx8(a64TmpC, a64TmpB, rGrp)
		a.fmovXtoD(0, a64TmpC)
		a.faddD(0, 0, 1)
		a.fmovDtoX(a64TmpA, 0)
		a.strIdx8(a64TmpA, a64TmpB, rGrp)
		a.patchB(doneSum, a.pos())
	case AggMinF64, AggMaxF64:
		a.spillLoadNode(a64TmpA, int(agg.ValueNode))
		a.ldrOff(a64TmpB, a64Args, cntOff)
		a.ldrIdx8(a64TmpC, a64TmpB, rGrp)
		hasInit := a.pos()
		a.cbnz(a64TmpC, 0)
		a.movZ(a64TmpC, 1, 0)
		a.strIdx8(a64TmpC, a64TmpB, rGrp)
		a.ldrOff(a64TmpB, a64Args, valOff)
		a.strIdx8(a64TmpA, a64TmpB, rGrp)
		doneMM := a.pos()
		a.b(0)
		a.patchCBNZ(hasInit, a64TmpC, a.pos())
		a.addImm(a64TmpC, a64TmpC, 1)
		a.strIdx8(a64TmpC, a64TmpB, rGrp)
		a.ldrOff(a64TmpB, a64Args, valOff)
		a.ldrIdx8(a64TmpC, a64TmpB, rGrp)
		a.fmovXtoD(0, a64TmpC)
		a.fmovXtoD(1, a64TmpA)
		a.fcmpD(1, 0)
		// MI is strictly < (FALSE on NaN); GT is strictly > (FALSE on NaN).
		cond := a64CondMI
		if agg.Op == AggMaxF64 {
			cond = a64CondGT
		}
		a.csel(a64TmpC, a64TmpA, a64TmpC, cond)
		a.strIdx8(a64TmpC, a64TmpB, rGrp)
		a.patchB(doneMM, a.pos())
	case AggArgMaxI64, AggArgMinI64:
		argRowsOff := uint32(offHashAggArgRowsPtr + ai*8)
		a.spillLoadNode(a64TmpA, int(agg.ValueNode))
		a.ldrOff(a64TmpB, a64Args, cntOff)
		a.ldrIdx8(a64TmpC, a64TmpB, rGrp)
		hasInit := a.pos()
		a.cbnz(a64TmpC, 0)
		// First non-null score for this group: count=1, val=score, argRow=RowBase+row.
		a.movZ(a64TmpC, 1, 0)
		a.strIdx8(a64TmpC, a64TmpB, rGrp)
		a.ldrOff(a64TmpB, a64Args, valOff)
		a.strIdx8(a64TmpA, a64TmpB, rGrp)
		a.ldrOff(a64TmpA, a64Args, offRowBase)
		a.add(a64TmpA, a64TmpA, a64Row)
		a.ldrOff(a64TmpB, a64Args, argRowsOff)
		a.strIdx8(a64TmpA, a64TmpB, rGrp)
		doneFirst := a.pos()
		a.b(0)
		// Existing group: count++, compare score vs bestScore; tie-break by lowest rowID.
		a.patchCBNZ(hasInit, a64TmpC, a.pos())
		a.addImm(a64TmpC, a64TmpC, 1)
		a.strIdx8(a64TmpC, a64TmpB, rGrp)
		a.ldrOff(a64TmpB, a64Args, valOff)
		a.ldrIdx8(a64TmpC, a64TmpB, rGrp)
		a.cmp(a64TmpA, a64TmpC)
		tieBranch := a.pos()
		a.bCond(a64CondEQ, 0)
		worseCond := a64CondLE
		if agg.Op == AggArgMinI64 {
			worseCond = a64CondGE
		}
		skipUpdate := a.pos()
		a.bCond(worseCond, 0)
		// Strictly better score: update both val and argRow.
		a.strIdx8(a64TmpA, a64TmpB, rGrp)
		a.ldrOff(a64TmpA, a64Args, offRowBase)
		a.add(a64TmpA, a64TmpA, a64Row)
		a.ldrOff(a64TmpB, a64Args, argRowsOff)
		a.strIdx8(a64TmpA, a64TmpB, rGrp)
		doneBetter := a.pos()
		a.b(0)
		// Tied score: update argRow iff rowID < bestRow.
		a.patchBCond(tieBranch, a64CondEQ, a.pos())
		a.ldrOff(a64TmpA, a64Args, offRowBase)
		a.add(a64TmpA, a64TmpA, a64Row)
		a.ldrOff(a64TmpB, a64Args, argRowsOff)
		a.ldrIdx8(a64TmpC, a64TmpB, rGrp)
		a.cmp(a64TmpA, a64TmpC)
		skipTie := a.pos()
		a.bCond(a64CondGE, 0)
		a.strIdx8(a64TmpA, a64TmpB, rGrp)
		endPos := a.pos()
		a.patchB(doneFirst, endPos)
		a.patchBCond(skipUpdate, worseCond, endPos)
		a.patchB(doneBetter, endPos)
		a.patchBCond(skipTie, a64CondGE, endPos)
	default:
		return ErrInvalidIR
	}
	if skipValNull >= 0 {
		a.patchCBNZ(skipValNull, a64TmpA, a.pos())
	}
	return nil
}

// EmitARM64HashMultiAgg compiles a verified SinkHashGroupMultiAgg program
// (1-col or 2-col composite GROUP BY, 1..MaxAggs mixed I64/F64 aggs, optional
// FilterNode, PRFM PLDL1KEEP lookahead, HashTouched/HashGroups/HashOverflow)
// into ARM64 machine code verified by VerifyARM64HashCode.
// Returns (words, raw, noNullRaw, err).
func (vp *VerifiedProgram) EmitARM64HashMultiAgg() ([]uint32, []byte, []byte, error) {
	if vp == nil || vp.Program.Sink != SinkHashGroupMultiAgg || len(vp.Program.Aggs) == 0 || len(vp.Program.Aggs) > MaxAggs {
		return nil, nil, nil, ErrInvalidIR
	}
	words, raw, err := vp.emitARM64HashMultiAggVariant(true)
	if err != nil {
		return nil, nil, nil, err
	}
	var noNullRaw []byte
	if !vp.hasNullSynthesizingOp() {
		if _, nnRaw, nerr := vp.emitARM64HashMultiAggVariant(false); nerr == nil {
			noNullRaw = nnRaw
		}
	}
	return words, raw, noNullRaw, nil
}

func (vp *VerifiedProgram) emitARM64HashMultiAggVariant(checkNulls bool) ([]uint32, []byte, error) {
	p := &vp.Program
	gc := uint32(p.GroupCol)
	hasCol2 := p.HasGroupCol2
	gc2 := uint32(p.GroupCol2)

	const (
		rKey    uint32 = 6 // only used when !checkNulls (a64NullLo dead)
		rKey2   uint32 = 7 // only used when !checkNulls (a64NullHi dead)
		rOutCnt uint32 = 8
		rCap    uint32 = 9 // MUST hold offHashCap for VerifyARM64HashCode
		rMask   uint32 = 10
		rKeys   uint32 = 11
		rKeys2  uint32 = 12 // HashKeys2Ptr when hasCol2; Cols[gc] when !hasCol2
		rCnts   uint32 = 13
		rSlot   uint32 = 14
		rStep   uint32 = 15 // MUST be probe step counter for VerifyARM64HashCode
	)

	var a a64Asm
	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.ldrOff(rCap, a64Args, offHashCap)
	a.subImm(rMask, rCap, 1)
	a.ldrOff(rKeys, a64Args, offHashKeysPtr)
	if hasCol2 {
		a.ldrOff(rKeys2, a64Args, offHashKeys2Ptr)
	} else {
		a.ldrOff(rKeys2, a64Args, offCols+gc*8)
	}
	a.ldrOff(rCnts, a64Args, offHashCountsPtr)
	a.ldrOff(rOutCnt, a64Args, offOutCount)
	a.movZ(a64Row, 0, 0)

	loopHead := a.pos()
	// PRFM PLDL1KEEP lookahead for row+8 hash bucket when row+8 < count.
	a.addImm(a64TmpA, a64Row, 8)
	a.cmp(a64TmpA, a64Count)
	skipPref := a.pos()
	a.bCond(a64CondHS, 0)
	if hasCol2 {
		a.ldrOff(a64TmpC, a64Args, offCols+gc2*8)
		a.ldrIdx8(rSlot, a64TmpC, a64TmpA)
		a.ldrOff(a64TmpC, a64Args, offCols+gc*8)
		a.ldrIdx8(rStep, a64TmpC, a64TmpA)
		a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
		a.eor(rSlot, rStep, rSlot)
		a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
	} else {
		a.ldrIdx8(rStep, rKeys2, a64TmpA)
		a.emitSplitMix64(rSlot, rStep, a64TmpA, a64TmpB)
	}
	a.and(rSlot, rSlot, rMask)
	a.prfmIdx8(rCnts, rSlot)
	a.patchBCond(skipPref, a64CondHS, a.pos())

	a.movZ(a64NullLo, 0, 0)
	a.movZ(a64NullHi, 0, 0)
	restoreHashRegs := func() {
		a.ldrOff(rCap, a64Args, offHashCap)
		a.subImm(rMask, rCap, 1)
		a.ldrOff(rKeys, a64Args, offHashKeysPtr)
		if hasCol2 {
			a.ldrOff(rKeys2, a64Args, offHashKeys2Ptr)
		} else {
			a.ldrOff(rKeys2, a64Args, offCols+gc*8)
		}
		a.ldrOff(rCnts, a64Args, offHashCountsPtr)
	}
	inFilt, hasFilt := filterReachableMask(p)
	phase1StrView, phase2StrView := false, false
	for i, n := range p.Nodes {
		if n.Op == OpStrView16Cmp || n.Op == OpStrViewHashProbe {
			if hasFilt && inFilt[i] {
				phase1StrView = true
			} else {
				phase2StrView = true
			}
		}
	}

	skipFiltNull, skipFiltFalse, skipGrpNull, skipGrpNull2 := -1, -1, -1, -1
	if hasFilt {
		for i, n := range p.Nodes {
			if !inFilt[i] {
				continue
			}
			if err := a.spillEmitNode(i, n, checkNulls); err != nil {
				return nil, nil, err
			}
		}
		if phase1StrView {
			restoreHashRegs()
		}
		if checkNulls {
			a.getNull(a64TmpA, p.FilterNode)
			skipFiltNull = a.pos()
			a.cbnz(a64TmpA, 0)
		}
		a.spillLoadNode(a64TmpA, p.FilterNode)
		skipFiltFalse = a.pos()
		a.cbz(a64TmpA, 0)
		if checkNulls {
			skipGrpNull = a.spillEmitGroupNullCheck(gc)
			if hasCol2 {
				skipGrpNull2 = a.spillEmitGroupNullCheck(gc2)
			}
		}
		for i, n := range p.Nodes {
			if inFilt[i] {
				continue
			}
			if err := a.spillEmitNode(i, n, checkNulls); err != nil {
				return nil, nil, err
			}
		}
		if phase2StrView {
			restoreHashRegs()
		}
	} else {
		if checkNulls {
			skipGrpNull = a.spillEmitGroupNullCheck(gc)
			if hasCol2 {
				skipGrpNull2 = a.spillEmitGroupNullCheck(gc2)
			}
		}
		for i, n := range p.Nodes {
			if err := a.spillEmitNode(i, n, checkNulls); err != nil {
				return nil, nil, err
			}
		}
		if vp.UsesStrView {
			restoreHashRegs()
		}
	}

	// Compute hash slot (preserve X6/X7 when checkNulls is true for per-agg getNull).
	if checkNulls {
		if hasCol2 {
			a.ldrOff(a64TmpB, a64Args, offCols+gc2*8)
			a.ldrIdx8(rSlot, a64TmpB, a64Row)
			a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
			a.ldrOff(a64TmpB, a64Args, offCols+gc*8)
			a.ldrIdx8(rStep, a64TmpB, a64Row)
			a.eor(rSlot, rStep, rSlot)
			a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
		} else {
			a.ldrIdx8(rSlot, rKeys2, a64Row)
			a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
		}
	} else {
		if hasCol2 {
			a.ldrOff(a64TmpB, a64Args, offCols+gc*8)
			a.ldrIdx8(rKey, a64TmpB, a64Row)
			a.ldrOff(a64TmpB, a64Args, offCols+gc2*8)
			a.ldrIdx8(rKey2, a64TmpB, a64Row)
			a.emitSplitMix64(rSlot, rKey2, a64TmpA, a64TmpB)
			a.eor(rSlot, rKey, rSlot)
			a.emitSplitMix64(rSlot, rSlot, a64TmpA, a64TmpB)
		} else {
			a.ldrIdx8(rKey, rKeys2, a64Row)
			a.emitSplitMix64(rSlot, rKey, a64TmpA, a64TmpB)
		}
	}
	a.and(rSlot, rSlot, rMask)
	a.movZ(rStep, 0, 0)

	// Bounded linear-probe loop (step < rCap).
	probeHead := a.pos()
	a.ldrIdx8(a64TmpA, rCnts, rSlot)
	emptyBranch := a.pos()
	a.cbz(a64TmpA, 0)
	a.ldrIdx8(a64TmpB, rKeys, rSlot)
	if checkNulls {
		if hasCol2 {
			a.ldrOff(a64TmpC, a64Args, offCols+gc*8)
			a.ldrIdx8(a64TmpC, a64TmpC, a64Row)
		} else {
			a.ldrIdx8(a64TmpC, rKeys2, a64Row)
		}
		a.cmp(a64TmpB, a64TmpC)
	} else {
		a.cmp(a64TmpB, rKey)
	}
	var matchBranch int
	if hasCol2 {
		missKey1 := a.pos()
		a.bCond(a64CondNE, 0)
		a.ldrIdx8(a64TmpB, rKeys2, rSlot)
		if checkNulls {
			a.ldrOff(a64TmpC, a64Args, offCols+gc2*8)
			a.ldrIdx8(a64TmpC, a64TmpC, a64Row)
			a.cmp(a64TmpB, a64TmpC)
		} else {
			a.cmp(a64TmpB, rKey2)
		}
		matchBranch = a.pos()
		a.bCond(a64CondEQ, 0)
		a.patchBCond(missKey1, a64CondNE, a.pos())
	} else {
		matchBranch = a.pos()
		a.bCond(a64CondEQ, 0)
	}
	a.addImm(rSlot, rSlot, 1)
	a.and(rSlot, rSlot, rMask)
	a.addImm(rStep, rStep, 1)
	a.cmp(rStep, rCap)
	a.bCond(a64CondCC, probeHead-a.pos())

	// Overflow: table is completely full.
	a.movZ(a64TmpA, 1, 0)
	a.strOff(a64TmpA, a64Args, offHashOverflow)
	jmpOverflow := a.pos()
	a.b(0)

	// Empty slot: insert key[, key2], count=1, bump HashGroups, record HashTouched.
	a.patchCBZ(emptyBranch, a64TmpA, a.pos())
	if checkNulls {
		if hasCol2 {
			a.ldrOff(a64TmpB, a64Args, offCols+gc*8)
			a.ldrIdx8(a64TmpB, a64TmpB, a64Row)
		} else {
			a.ldrIdx8(a64TmpB, rKeys2, a64Row)
		}
		a.strIdx8(a64TmpB, rKeys, rSlot)
		if hasCol2 {
			a.ldrOff(a64TmpB, a64Args, offCols+gc2*8)
			a.ldrIdx8(a64TmpB, a64TmpB, a64Row)
			a.strIdx8(a64TmpB, rKeys2, rSlot)
		}
	} else {
		a.strIdx8(rKey, rKeys, rSlot)
		if hasCol2 {
			a.strIdx8(rKey2, rKeys2, rSlot)
		}
	}
	a.movZ(a64TmpA, 1, 0)
	a.strIdx8(a64TmpA, rCnts, rSlot)
	a.ldrOff(a64TmpA, a64Args, offHashGroups)
	a.addImm(a64TmpA, a64TmpA, 1)
	a.strOff(a64TmpA, a64Args, offHashGroups)
	a.ldrOff(a64TmpA, a64Args, offHashTouchedLen)
	a.ldrOff(a64TmpB, a64Args, offHashTouchedPtr)
	skipTouchPtr := a.pos()
	a.cbz(a64TmpB, 0)
	a.ldrOff(a64TmpC, a64Args, offHashTouchedCap)
	a.cmp(a64TmpA, a64TmpC)
	skipTouchCap := a.pos()
	a.bCond(a64CondHS, 0)
	a.strWIdx4(rSlot, a64TmpB, a64TmpA)
	skipTouchWrite := a.pos()
	a.patchCBZ(skipTouchPtr, a64TmpB, skipTouchWrite)
	a.patchBCond(skipTouchCap, a64CondHS, skipTouchWrite)
	a.addImm(a64TmpA, a64TmpA, 1)
	a.strOff(a64TmpA, a64Args, offHashTouchedLen)
	jmpApplyEmpty := a.pos()
	a.b(0)

	// Matching key: increment HashCounts[slot].
	a.patchBCond(matchBranch, a64CondEQ, a.pos())
	a.addImm(a64TmpA, a64TmpA, 1)
	a.strIdx8(a64TmpA, rCnts, rSlot)

	// Shared aggregate update for both newly inserted and matched groups.
	a.patchB(jmpApplyEmpty, a.pos())
	for ai, agg := range p.Aggs {
		if err := a.emitGroupedAggSlot(ai, agg, rSlot, checkNulls); err != nil {
			return nil, nil, err
		}
	}
	a.addImm(rOutCnt, rOutCnt, 1)

	nextRow := a.pos()
	a.patchB(jmpOverflow, nextRow)
	if skipFiltNull >= 0 {
		a.patchCBNZ(skipFiltNull, a64TmpA, nextRow)
	}
	if skipFiltFalse >= 0 {
		a.patchCBZ(skipFiltFalse, a64TmpA, nextRow)
	}
	if skipGrpNull >= 0 {
		a.patchCBNZ(skipGrpNull, a64TmpA, nextRow)
	}
	if skipGrpNull2 >= 0 {
		a.patchCBNZ(skipGrpNull2, a64TmpA, nextRow)
	}

	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, loopHead-a.pos())

	a.strOff(rOutCnt, a64Args, offOutCount)
	a.patchCBZ(earlyRet, a64Count, a.pos())
	a.emit(a64RET)

	label := "hash-multiagg"
	if !checkNulls {
		label = "hash-multiagg-nonull"
	}
	return a.finalize(VerifyARM64HashCode, label)
}

// EmitARM64GroupMultiAgg compiles a verified direct-indexed SinkGroupMultiAgg
// program (dense 0..MaxGroups-1, zero hashing, single unsigned bounds check,
// optional FilterNode, 1..MaxAggs mixed I64/F64 aggs) into ARM64 machine code
// verified by VerifyARM64Code.
func (vp *VerifiedProgram) EmitARM64GroupMultiAgg() ([]uint32, []byte, error) {
	if vp == nil || vp.Program.Sink != SinkGroupMultiAgg || len(vp.Program.Aggs) == 0 || len(vp.Program.Aggs) > MaxAggs {
		return nil, nil, ErrInvalidIR
	}
	p := &vp.Program
	gc := uint32(p.GroupCol)

	const (
		rGrp    uint32 = 8
		rOutCnt uint32 = 9
		rGrpCol uint32 = 10
		rMaxGrp uint32 = 11
	)

	var a a64Asm
	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.movZ(a64Row, 0, 0)
	a.ldrOff(rOutCnt, a64Args, offOutCount)
	a.ldrOff(rGrpCol, a64Args, offCols+gc*8)
	a.ldrOff(rMaxGrp, a64Args, offMaxGroups)

	loopHead := a.pos()
	a.movZ(a64NullLo, 0, 0)
	a.movZ(a64NullHi, 0, 0)

	inFilt, hasFilt := filterReachableMask(p)
	phase1StrView, phase2StrView := false, false
	for i, n := range p.Nodes {
		if n.Op == OpStrView16Cmp || n.Op == OpStrViewHashProbe {
			if hasFilt && inFilt[i] {
				phase1StrView = true
			} else {
				phase2StrView = true
			}
		}
	}

	skipFiltNull, skipFiltFalse, skipGrpNull := -1, -1, -1
	if hasFilt {
		for i, n := range p.Nodes {
			if !inFilt[i] {
				continue
			}
			if err := a.spillEmitNode(i, n, true); err != nil {
				return nil, nil, err
			}
		}
		if phase1StrView {
			a.ldrOff(rGrpCol, a64Args, offCols+gc*8)
			a.ldrOff(rMaxGrp, a64Args, offMaxGroups)
		}
		a.getNull(a64TmpA, p.FilterNode)
		skipFiltNull = a.pos()
		a.cbnz(a64TmpA, 0)
		a.spillLoadNode(a64TmpA, p.FilterNode)
		skipFiltFalse = a.pos()
		a.cbz(a64TmpA, 0)
		skipGrpNull = a.spillEmitGroupNullCheck(gc)
		for i, n := range p.Nodes {
			if inFilt[i] {
				continue
			}
			if err := a.spillEmitNode(i, n, true); err != nil {
				return nil, nil, err
			}
		}
		if phase2StrView {
			a.ldrOff(rGrpCol, a64Args, offCols+gc*8)
			a.ldrOff(rMaxGrp, a64Args, offMaxGroups)
		}
	} else {
		skipGrpNull = a.spillEmitGroupNullCheck(gc)
		for i, n := range p.Nodes {
			if err := a.spillEmitNode(i, n, true); err != nil {
				return nil, nil, err
			}
		}
		if vp.UsesStrView {
			a.ldrOff(rGrpCol, a64Args, offCols+gc*8)
			a.ldrOff(rMaxGrp, a64Args, offMaxGroups)
		}
	}

	// Direct-indexed group lookup with single unsigned bounds check (0 <= g < MaxGroups).
	a.ldrIdx8(rGrp, rGrpCol, a64Row)
	a.cmp(rGrp, rMaxGrp)
	skipGrpRange := a.pos()
	a.bCond(a64CondHS, 0)

	for ai, agg := range p.Aggs {
		if err := a.emitGroupedAggSlot(ai, agg, rGrp, true); err != nil {
			return nil, nil, err
		}
	}
	a.addImm(rOutCnt, rOutCnt, 1)

	nextRow := a.pos()
	if skipFiltNull >= 0 {
		a.patchCBNZ(skipFiltNull, a64TmpA, nextRow)
	}
	if skipFiltFalse >= 0 {
		a.patchCBZ(skipFiltFalse, a64TmpA, nextRow)
	}
	a.patchCBNZ(skipGrpNull, a64TmpA, nextRow)
	a.patchBCond(skipGrpRange, a64CondHS, nextRow)

	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, loopHead-a.pos())

	a.strOff(rOutCnt, a64Args, offOutCount)
	a.patchCBZ(earlyRet, a64Count, a.pos())
	a.emit(a64RET)

	return a.finalize(VerifyARM64Code, "group-multiagg")
}
