package exprjit

import "fmt"

// ARM64 Int128 register discipline (caller-saved X0..X15 only):
//
//	X0  = argsPtr (*int128Args, immutable)
//	X1  = rowIdx (loop counter, strictly incremented by 1)
//	X2  = rowCount (loop bound)
//	X3..X5 = scratch / pointer temps
//	X6, X7 = xLo, xHi (current row Int128 value)
//	X8, X9 = paramALo, paramAHi (hoisted)
//	X10, X11 = paramBLo, paramBHi (hoisted)
//	X12 = probe step counter (SinkHashGroupSum, strictly incremented by 1)
//	X13 = probe slot index (SinkHashGroupSum)
//	X14 = predicate pass flag (0 or 1)
//	X15 = colPtr (hoisted)
const (
	a64I128XLo     uint32 = 6
	a64I128XHi     uint32 = 7
	a64I128ParamAL uint32 = 8
	a64I128ParamAH uint32 = 9
	a64I128ParamBL uint32 = 10
	a64I128ParamBH uint32 = 11
	a64I128Step    uint32 = 12
	a64I128Slot    uint32 = 13
	a64I128Pass    uint32 = 14
	a64I128ColPtr  uint32 = 15
)

func (a *a64Asm) adds(rd, rn, rm uint32) {
	a.emit(0xAB000000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31))
}
func (a *a64Asm) adcs(rd, rn, rm uint32) {
	a.emit(0xBA000000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31))
}
func (a *a64Asm) subs(rd, rn, rm uint32) {
	a.emit(0xEB000000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31))
}
func (a *a64Asm) sbcs(rd, rn, rm uint32) {
	a.emit(0xFA000000 | ((rm & 31) << 16) | ((rn & 31) << 5) | (rd & 31))
}
func (a *a64Asm) lslImm4(rd, rn uint32) {
	// UBFM Xd, Xn, #60, #59  => LSL Xd, Xn, #4
	a.emit(0xD3400000 | (60 << 16) | (59 << 10) | ((rn & 31) << 5) | (rd & 31))
}
func (a *a64Asm) subImmI128(rd, rn, imm12 uint32) {
	imm := a.checkImm12("subImm", imm12)
	a.emit(0xD1000000 | (imm << 10) | ((rn & 31) << 5) | (rd & 31))
}

func (a *a64Asm) emitI128Cmp(dst, aLo, aHi, bLo, bHi, cond uint32) {
	a.subs(a64TmpA, aLo, bLo)
	a.sbcs(a64TmpB, aHi, bHi)
	a.cset(dst, cond)
}

func (a *a64Asm) emitI128Pred(q Int128Query) {
	ltCond := a64CondLT
	geCond := a64CondGE
	if q.Unsigned {
		ltCond = a64CondCC
		geCond = a64CondHS
	}
	switch q.Op {
	case Int128OpNone:
		a.movZ(a64I128Pass, 1, 0)
	case Int128OpEq:
		a.eor(a64TmpA, a64I128XLo, a64I128ParamAL)
		a.eor(a64TmpB, a64I128XHi, a64I128ParamAH)
		a.orr(a64TmpA, a64TmpA, a64TmpB)
		a.cmpImm(a64TmpA, 0)
		a.cset(a64I128Pass, a64CondEQ)
	case Int128OpNe:
		a.eor(a64TmpA, a64I128XLo, a64I128ParamAL)
		a.eor(a64TmpB, a64I128XHi, a64I128ParamAH)
		a.orr(a64TmpA, a64TmpA, a64TmpB)
		a.cmpImm(a64TmpA, 0)
		a.cset(a64I128Pass, a64CondNE)
	case Int128OpLt:
		a.emitI128Cmp(a64I128Pass, a64I128XLo, a64I128XHi, a64I128ParamAL, a64I128ParamAH, ltCond)
	case Int128OpGe:
		a.emitI128Cmp(a64I128Pass, a64I128XLo, a64I128XHi, a64I128ParamAL, a64I128ParamAH, geCond)
	case Int128OpGt:
		// x > a  <==>  a < x
		a.emitI128Cmp(a64I128Pass, a64I128ParamAL, a64I128ParamAH, a64I128XLo, a64I128XHi, ltCond)
	case Int128OpLe:
		// x <= a  <==>  a >= x
		a.emitI128Cmp(a64I128Pass, a64I128ParamAL, a64I128ParamAH, a64I128XLo, a64I128XHi, geCond)
	case Int128OpBetween:
		// x >= a && b >= x
		a.emitI128Cmp(a64I128Pass, a64I128XLo, a64I128XHi, a64I128ParamAL, a64I128ParamAH, geCond)
		a.emitI128Cmp(a64TmpC, a64I128ParamBL, a64I128ParamBH, a64I128XLo, a64I128XHi, geCond)
		a.and(a64I128Pass, a64I128Pass, a64TmpC)
	}
}

// EmitARM64Int128 compiles q into verified ARM64 machine code operating on *int128Args in X0.
func EmitARM64Int128(q Int128Query) ([]uint32, []byte, error) {
	if err := ValidateInt128Query(q); err != nil {
		return nil, nil, err
	}

	var a a64Asm
	a.ldrOff(a64Count, a64Args, offI128RowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)

	a.ldrOff(a64I128ColPtr, a64Args, offI128ColPtr)
	a.ldrOff(a64I128ParamAL, a64Args, offI128ParamALo)
	a.ldrOff(a64I128ParamAH, a64Args, offI128ParamAHi)
	a.ldrOff(a64I128ParamBL, a64Args, offI128ParamBLo)
	a.ldrOff(a64I128ParamBH, a64Args, offI128ParamBHi)
	a.movZ(a64Row, 0, 0)

	loopHead := a.pos()

	// Load Col[rowIdx] into (X6=Lo, X7=Hi).
	a.lslImm4(a64TmpA, a64Row)
	a.add(a64TmpA, a64I128ColPtr, a64TmpA)
	a.ldrOff(a64I128XLo, a64TmpA, 0)
	a.ldrOff(a64I128XHi, a64TmpA, 8)

	// Evaluate predicate -> X14 (0 or 1).
	a.emitI128Pred(q)

	// Apply optional null bitmap: pass &= (nullBit ^ 1).
	a.ldrOff(a64TmpA, a64Args, offI128HasNull)
	skipNull := a.pos()
	a.cbz(a64TmpA, 0)
	a.ldrOff(a64TmpA, a64Args, offI128NullsPtr)
	a.lsrImm(a64TmpB, a64Row, 6)
	a.ldrIdx8(a64TmpA, a64TmpA, a64TmpB)
	a.lsrv(a64TmpA, a64TmpA, a64Row)
	a.movZ(a64TmpB, 1, 0)
	a.and(a64TmpA, a64TmpA, a64TmpB)
	a.eor(a64TmpA, a64TmpA, a64TmpB)
	a.and(a64I128Pass, a64I128Pass, a64TmpA)
	a.patchCBZ(skipNull, a64TmpA, a.pos())

	switch q.Sink {
	case SinkCount:
		a.ldrOff(a64TmpA, a64Args, offI128OutCount)
		a.add(a64TmpA, a64TmpA, a64I128Pass)
		a.strOff(a64TmpA, a64Args, offI128OutCount)

	case SinkSumI64:
		// Branchless 128-bit sum: mask = -pass; sum += (x & mask); count += pass.
		a.sub(a64TmpC, a64XZR, a64I128Pass)
		a.and(a64I128XLo, a64I128XLo, a64TmpC)
		a.and(a64I128XHi, a64I128XHi, a64TmpC)
		a.ldrOff(a64TmpA, a64Args, offI128OutSumLo)
		a.ldrOff(a64TmpB, a64Args, offI128OutSumHi)
		a.adds(a64TmpA, a64TmpA, a64I128XLo)
		a.adcs(a64TmpB, a64TmpB, a64I128XHi)
		a.strOff(a64TmpA, a64Args, offI128OutSumLo)
		a.strOff(a64TmpB, a64Args, offI128OutSumHi)
		a.ldrOff(a64TmpA, a64Args, offI128OutCount)
		a.add(a64TmpA, a64TmpA, a64I128Pass)
		a.strOff(a64TmpA, a64Args, offI128OutCount)

	case SinkMinMaxSumCount:
		skipMM := a.pos()
		a.cbz(a64I128Pass, 0)
		// Exact 128-bit Sum.
		a.ldrOff(a64TmpA, a64Args, offI128OutSumLo)
		a.ldrOff(a64TmpB, a64Args, offI128OutSumHi)
		a.adds(a64TmpA, a64TmpA, a64I128XLo)
		a.adcs(a64TmpB, a64TmpB, a64I128XHi)
		a.strOff(a64TmpA, a64Args, offI128OutSumLo)
		a.strOff(a64TmpB, a64Args, offI128OutSumHi)
		// Min / Max init or branchless CSEL update.
		a.ldrOff(a64TmpA, a64Args, offI128HasMin)
		hasInit := a.pos()
		a.cbnz(a64TmpA, 0)
		a.strOff(a64I128XLo, a64Args, offI128OutMinLo)
		a.strOff(a64I128XHi, a64Args, offI128OutMinHi)
		a.strOff(a64I128XLo, a64Args, offI128OutMaxLo)
		a.strOff(a64I128XHi, a64Args, offI128OutMaxHi)
		a.movZ(a64TmpA, 1, 0)
		a.strOff(a64TmpA, a64Args, offI128HasMin)
		doneMM := a.pos()
		a.b(0)

		a.patchCBNZ(hasInit, a64TmpA, a.pos())
		ltCond := a64CondLT
		geCond := a64CondGE
		if q.Unsigned {
			ltCond = a64CondCC
			geCond = a64CondHS
		}
		// Update Min: if x < curMin, pick x.
		a.ldrOff(a64TmpA, a64Args, offI128OutMinLo)
		a.ldrOff(a64TmpB, a64Args, offI128OutMinHi)
		a.subs(a64TmpC, a64I128XLo, a64TmpA)
		a.sbcs(a64TmpC, a64I128XHi, a64TmpB)
		a.csel(a64TmpA, a64I128XLo, a64TmpA, ltCond)
		a.csel(a64TmpB, a64I128XHi, a64TmpB, ltCond)
		a.strOff(a64TmpA, a64Args, offI128OutMinLo)
		a.strOff(a64TmpB, a64Args, offI128OutMinHi)
		// Update Max: if x >= curMax, pick x.
		a.ldrOff(a64TmpA, a64Args, offI128OutMaxLo)
		a.ldrOff(a64TmpB, a64Args, offI128OutMaxHi)
		a.subs(a64TmpC, a64I128XLo, a64TmpA)
		a.sbcs(a64TmpC, a64I128XHi, a64TmpB)
		a.csel(a64TmpA, a64I128XLo, a64TmpA, geCond)
		a.csel(a64TmpB, a64I128XHi, a64TmpB, geCond)
		a.strOff(a64TmpA, a64Args, offI128OutMaxLo)
		a.strOff(a64TmpB, a64Args, offI128OutMaxHi)

		a.patchB(doneMM, a.pos())
		a.ldrOff(a64TmpA, a64Args, offI128OutCount)
		a.addImm(a64TmpA, a64TmpA, 1)
		a.strOff(a64TmpA, a64Args, offI128OutCount)
		a.patchCBZ(skipMM, a64I128Pass, a.pos())

	case SinkFilterIndices:
		// Branchless write to OutIndices[OutCount]; advance OutCount by pass.
		a.ldrOff(a64TmpA, a64Args, offI128OutCount)
		a.ldrOff(a64TmpB, a64Args, offI128RowBase)
		a.add(a64TmpB, a64TmpB, a64Row)
		a.ldrOff(a64TmpC, a64Args, offI128OutIndicesPtr)
		a.strWIdx4(a64TmpB, a64TmpC, a64TmpA)
		a.add(a64TmpA, a64TmpA, a64I128Pass)
		a.strOff(a64TmpA, a64Args, offI128OutCount)

	case SinkFilterBitmask:
		// Branchless OutBitmask[row>>6] |= pass << (row & 63); OutCount += pass.
		a.ldrOff(a64TmpA, a64Args, offI128OutBitmaskPtr)
		a.lsrImm(a64TmpB, a64Row, 6)
		a.ldrIdx8(a64TmpC, a64TmpA, a64TmpB)
		a.lslv(a64I128Pass, a64I128Pass, a64Row)
		a.orr(a64TmpC, a64TmpC, a64I128Pass)
		a.strIdx8(a64TmpC, a64TmpA, a64TmpB)
		// Recover 0/1 pass bit for count.
		a.lsrv(a64I128Pass, a64I128Pass, a64Row)
		a.ldrOff(a64TmpA, a64Args, offI128OutCount)
		a.add(a64TmpA, a64TmpA, a64I128Pass)
		a.strOff(a64TmpA, a64Args, offI128OutCount)

	case SinkHashGroupSum:
		skipRow := a.pos()
		a.cbz(a64I128Pass, 0)

		// Compute slot = SplitMix64(xLo ^ SplitMix64(xHi)) & (hashCap - 1).
		a.emitSplitMix64(a64I128Slot, a64I128XHi, a64TmpA, a64TmpB)
		a.eor(a64I128Slot, a64I128XLo, a64I128Slot)
		a.emitSplitMix64(a64I128Slot, a64I128Slot, a64TmpA, a64TmpB)
		a.ldrOff(a64TmpA, a64Args, offI128HashCap)
		a.subImmI128(a64TmpA, a64TmpA, 1)
		a.and(a64I128Slot, a64I128Slot, a64TmpA)
		a.movZ(a64I128Step, 0, 0)

		probeHead := a.pos()
		// Empty sentinel: HashCounts[slot] == 0.
		a.ldrOff(a64TmpC, a64Args, offI128HashCountsPtr)
		a.ldrIdx8(a64TmpA, a64TmpC, a64I128Slot)
		emptyBr := a.pos()
		a.cbz(a64TmpA, 0)

		// Compare HashKeys[slot] == (xLo, xHi).
		a.ldrOff(a64TmpC, a64Args, offI128HashKeysPtr)
		a.lslImm4(a64TmpB, a64I128Slot)
		a.add(a64TmpC, a64TmpC, a64TmpB)
		a.ldrOff(a64TmpA, a64TmpC, 0)
		a.ldrOff(a64TmpB, a64TmpC, 8)
		a.eor(a64TmpA, a64TmpA, a64I128XLo)
		a.eor(a64TmpB, a64TmpB, a64I128XHi)
		a.orr(a64TmpA, a64TmpA, a64TmpB)
		matchBr := a.pos()
		a.cbz(a64TmpA, 0)

		// Advance probe slot and strictly increment step counter.
		a.ldrOff(a64TmpA, a64Args, offI128HashCap)
		a.subImmI128(a64TmpA, a64TmpA, 1)
		a.addImm(a64I128Slot, a64I128Slot, 1)
		a.and(a64I128Slot, a64I128Slot, a64TmpA)
		a.addImm(a64I128Step, a64I128Step, 1)
		a.ldrOff(a64TmpA, a64Args, offI128HashCap)
		a.cmp(a64I128Step, a64TmpA)
		a.bCond(a64CondCC, probeHead-a.pos())

		// Overflow: table is full.
		a.movZ(a64TmpA, 1, 0)
		a.strOff(a64TmpA, a64Args, offI128HashOverflow)
		jmpOverflowDone := a.pos()
		a.b(0)

		// Empty slot: insert key, sum=key, count=1, groups++, optional touched log, outCount++.
		a.patchCBZ(emptyBr, a64TmpA, a.pos())
		a.ldrOff(a64TmpC, a64Args, offI128HashKeysPtr)
		a.lslImm4(a64TmpB, a64I128Slot)
		a.add(a64TmpC, a64TmpC, a64TmpB)
		a.strOff(a64I128XLo, a64TmpC, 0)
		a.strOff(a64I128XHi, a64TmpC, 8)
		a.ldrOff(a64TmpC, a64Args, offI128HashSumsPtr)
		a.lslImm4(a64TmpB, a64I128Slot)
		a.add(a64TmpC, a64TmpC, a64TmpB)
		a.strOff(a64I128XLo, a64TmpC, 0)
		a.strOff(a64I128XHi, a64TmpC, 8)
		a.ldrOff(a64TmpC, a64Args, offI128HashCountsPtr)
		a.movZ(a64TmpA, 1, 0)
		a.strIdx8(a64TmpA, a64TmpC, a64I128Slot)
		a.ldrOff(a64TmpA, a64Args, offI128HashGroups)
		a.addImm(a64TmpA, a64TmpA, 1)
		a.strOff(a64TmpA, a64Args, offI128HashGroups)
		// Touched slot log: only when ptr != 0 && len < cap.
		a.ldrOff(a64TmpC, a64Args, offI128HashTouchedPtr)
		skipTouchPtr := a.pos()
		a.cbz(a64TmpC, 0)
		a.ldrOff(a64TmpA, a64Args, offI128HashTouchedLen)
		a.ldrOff(a64TmpB, a64Args, offI128HashTouchedCap)
		a.cmp(a64TmpA, a64TmpB)
		skipTouchCap := a.pos()
		a.bCond(a64CondHS, 0)
		a.strWIdx4(a64I128Slot, a64TmpC, a64TmpA)
		a.addImm(a64TmpA, a64TmpA, 1)
		a.strOff(a64TmpA, a64Args, offI128HashTouchedLen)
		skipTouchEnd := a.pos()
		a.patchCBZ(skipTouchPtr, a64TmpC, skipTouchEnd)
		a.patchBCond(skipTouchCap, a64CondHS, skipTouchEnd)
		a.ldrOff(a64TmpA, a64Args, offI128OutCount)
		a.addImm(a64TmpA, a64TmpA, 1)
		a.strOff(a64TmpA, a64Args, offI128OutCount)
		jmpInsertDone := a.pos()
		a.b(0)

		// Matching slot: exact 128-bit sum += x, count++, outCount++.
		a.patchCBZ(matchBr, a64TmpA, a.pos())
		a.ldrOff(a64TmpC, a64Args, offI128HashSumsPtr)
		a.lslImm4(a64TmpB, a64I128Slot)
		a.add(a64TmpC, a64TmpC, a64TmpB)
		a.ldrOff(a64TmpA, a64TmpC, 0)
		a.ldrOff(a64TmpB, a64TmpC, 8)
		a.adds(a64TmpA, a64TmpA, a64I128XLo)
		a.adcs(a64TmpB, a64TmpB, a64I128XHi)
		a.strOff(a64TmpA, a64TmpC, 0)
		a.strOff(a64TmpB, a64TmpC, 8)
		a.ldrOff(a64TmpC, a64Args, offI128HashCountsPtr)
		a.ldrIdx8(a64TmpA, a64TmpC, a64I128Slot)
		a.addImm(a64TmpA, a64TmpA, 1)
		a.strIdx8(a64TmpA, a64TmpC, a64I128Slot)
		a.ldrOff(a64TmpA, a64Args, offI128OutCount)
		a.addImm(a64TmpA, a64TmpA, 1)
		a.strOff(a64TmpA, a64Args, offI128OutCount)

		doneHash := a.pos()
		a.patchB(jmpOverflowDone, doneHash)
		a.patchB(jmpInsertDone, doneHash)
		a.patchCBZ(skipRow, a64I128Pass, doneHash)
	}

	// Outer loop strict advance: ADD X1, X1, #1; CMP X1, X2; B.LT loopHead.
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, loopHead-a.pos())

	retPos := a.pos()
	a.patchCBZ(earlyRet, a64Count, retPos)
	a.emit(a64RET)

	return a.finalize(VerifyARM64Int128Code, "arm64-int128")
}

// VerifyARM64Int128Code statically validates an emitted ARM64 Int128 stream:
//   - Strict caller-saved X1..X15 allowlist (never writes X0, never touches X16..X31).
//   - Zero syscalls/traps/indirect branches/calls/system instructions/unknown opcodes.
//   - Single final RET (no early RET).
//   - At most 2 strictly guarded backward conditional branches (outer row loop +
//     bounded linear-probe loop).
//   - Sound pointer-provenance taint proof against int128Args pointer fields
//     (separating read-only and writable pointers).
func VerifyARM64Int128Code(words []uint32) error {
	if len(words) == 0 {
		return fmt.Errorf("%w: empty ARM64 int128 stream", ErrVerifyRejected)
	}
	if words[len(words)-1] != a64RET {
		return fmt.Errorf("%w: ARM64 int128 stream must end with RET", ErrVerifyRejected)
	}

	type effect struct {
		target        int
		dst, rn, rm   uint32
		derefBase     uint32
		clobMask      uint16
		isPtrLoad     bool
		isWritePtrLd  bool
		isAddPtr      bool
		isMovPtr      bool
		hasLoadDeref  bool
		hasStoreDeref bool
		isUncond      bool
		isCond        bool
	}
	effects := make([]effect, len(words)-1)

	checkDst := func(pc int, rd uint32, allowXZR bool) error {
		if allowXZR && rd == a64XZR {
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
	checkSrc := func(pc int, r uint32, allowXZR bool) error {
		if allowXZR && r == a64XZR {
			return nil
		}
		if r >= 16 {
			return fmt.Errorf("%w: pc=%d reads forbidden register X%d", ErrVerifyRejected, pc, r)
		}
		return nil
	}

	// Track exact outer-loop and probe-loop counter invariants.
	rowInitSeen := false
	stepWrites := 0
	backBranches := 0
	hasOuterBack := false
	hasProbeBack := false
	ldrHashCapA := uint32(0xF9400000 | ((offI128HashCap >> 3) << 10) | (a64Args << 5) | a64TmpA)
	addStep1 := uint32(0x91000400 | (a64I128Step << 5) | a64I128Step)
	cmpStepCap := uint32(0xEB000000 | (a64TmpA << 16) | (a64I128Step << 5) | a64XZR)
	movzStep0 := uint32(0xD2800000 | a64I128Step)

	for pc := range len(words) - 1 {
		w := words[pc]
		if (w&0xFFE0001F) == 0xD4000001 || // SVC/HVC/SMC
			(w&0xFFE00000) == 0xD4200000 || // BRK/HLT
			(w&0xFF000000) == 0xD5000000 || // MSR/MRS/SYS
			(w&0xFC000000) == 0x94000000 || // BL
			(w&0xFFFFFC1F) == 0xD61F0000 || // BR
			(w&0xFFFFFC1F) == 0xD63F0000 || // BLR
			w == a64RET {
			return fmt.Errorf("%w: pc=%d forbidden ARM64 opcode %#08x", ErrVerifyRejected, pc, w)
		}

		rd := w & 31
		rn := (w >> 5) & 31
		rm := (w >> 16) & 31
		var ef effect

		switch {
		// MOVZ / MOVK / MOVN (64-bit)
		case (w&0xFF800000) == 0xD2800000 || (w&0xFF800000) == 0xF2800000 || (w&0xFF800000) == 0x92800000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if rd == a64Row {
				if w != 0xD2800001 || rowInitSeen {
					return fmt.Errorf("%w: pc=%d unexpected write to X1", ErrVerifyRejected, pc)
				}
				rowInitSeen = true
			}
			if rd == a64I128Step && w != movzStep0 {
				return fmt.Errorf("%w: pc=%d unexpected write to step register X12", ErrVerifyRejected, pc)
			}
			ef.clobMask = 1 << rd

		// ADD Xd, Xn, #imm12
		case (w & 0xFFC00000) == 0x91000000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkSrc(pc, rn, false); err != nil {
				return err
			}
			if rd == a64Row && w != 0x91000421 {
				return fmt.Errorf("%w: pc=%d unexpected ADD to loop counter X1", ErrVerifyRejected, pc)
			}
			if rd == a64I128Step {
				if w != addStep1 {
					return fmt.Errorf("%w: pc=%d unexpected ADD to step counter X12", ErrVerifyRejected, pc)
				}
				stepWrites++
			}
			ef.isMovPtr = true
			ef.dst, ef.rn = rd, rn

		// SUB Xd, Xn, #imm12
		case (w & 0xFFC00000) == 0xD1000000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkSrc(pc, rn, false); err != nil {
				return err
			}
			if rd == a64Row || rd == a64I128Step {
				return fmt.Errorf("%w: pc=%d unexpected SUB to loop counter X%d", ErrVerifyRejected, pc, rd)
			}
			ef.clobMask = 1 << rd

		// SUBS XZR, Xn, #imm12
		case (w & 0xFFC00000) == 0xF1000000:
			if rd != a64XZR {
				return fmt.Errorf("%w: pc=%d SUBS imm must target XZR", ErrVerifyRejected, pc)
			}
			if err := checkSrc(pc, rn, false); err != nil {
				return err
			}

		// ADD Xd, Xn, Xm
		case (w & 0xFFE0FC00) == 0x8B000000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkSrc(pc, rn, false); err != nil {
				return err
			}
			if err := checkSrc(pc, rm, false); err != nil {
				return err
			}
			if rd == a64Row || rd == a64I128Step {
				return fmt.Errorf("%w: pc=%d unexpected write to loop counter X%d", ErrVerifyRejected, pc, rd)
			}
			ef.isAddPtr = true
			ef.dst, ef.rn, ef.rm = rd, rn, rm

		// ADDS / ADCS / SUBS / SBCS (64-bit)
		case (w&0xFFE0FC00) == 0xAB000000 ||
			(w&0xFFE0FC00) == 0xBA000000 ||
			(w&0xFFE0FC00) == 0xEB000000 ||
			(w&0xFFE0FC00) == 0xFA000000:
			allowXZR := (w & 0xFFE0FC00) == 0xEB000000
			if err := checkDst(pc, rd, allowXZR); err != nil {
				return err
			}
			if err := checkSrc(pc, rn, true); err != nil {
				return err
			}
			if err := checkSrc(pc, rm, true); err != nil {
				return err
			}
			if rd != a64XZR {
				if rd == a64Row || rd == a64I128Step {
					return fmt.Errorf("%w: pc=%d unexpected ALU write to loop counter X%d", ErrVerifyRejected, pc, rd)
				}
				ef.clobMask = 1 << rd
			}

		// SUB, AND, ORR, EOR, MUL
		case (w&0xFFE0FC00) == 0xCB000000 ||
			(w&0xFFE0FC00) == 0x8A000000 ||
			(w&0xFFE0FC00) == 0xAA000000 ||
			(w&0xFFE0FC00) == 0xCA000000 ||
			(w&0xFFE0FC00) == 0x9B007C00:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkSrc(pc, rn, true); err != nil {
				return err
			}
			if err := checkSrc(pc, rm, true); err != nil {
				return err
			}
			if rd == a64Row || rd == a64I128Step {
				return fmt.Errorf("%w: pc=%d unexpected ALU write to loop counter X%d", ErrVerifyRejected, pc, rd)
			}
			ef.clobMask = 1 << rd

		// Variable shifts: LSLV, LSRV
		case (w&0xFFE0FC00) == 0x9AC02000 || (w&0xFFE0FC00) == 0x9AC02400:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkSrc(pc, rn, false); err != nil {
				return err
			}
			if err := checkSrc(pc, rm, false); err != nil {
				return err
			}
			if rd == a64Row || rd == a64I128Step {
				return fmt.Errorf("%w: pc=%d unexpected shift write to loop counter X%d", ErrVerifyRejected, pc, rd)
			}
			ef.clobMask = 1 << rd

		// UBFM (LSR #imm, LSL #4)
		case (w & 0xFFC00000) == 0xD3400000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkSrc(pc, rn, false); err != nil {
				return err
			}
			if rd == a64Row || rd == a64I128Step {
				return fmt.Errorf("%w: pc=%d unexpected UBFM write to loop counter X%d", ErrVerifyRejected, pc, rd)
			}
			ef.clobMask = 1 << rd

		// CSEL, CSINC (CSET)
		case (w&0xFFE00C00) == 0x9A800000 || (w&0xFFE00C00) == 0x9A800400:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkSrc(pc, rn, true); err != nil {
				return err
			}
			if err := checkSrc(pc, rm, true); err != nil {
				return err
			}
			if rd == a64Row || rd == a64I128Step {
				return fmt.Errorf("%w: pc=%d unexpected CSEL write to loop counter X%d", ErrVerifyRejected, pc, rd)
			}
			ef.clobMask = 1 << rd

		// LDR Xt, [Xn, #uimm*8]
		case (w & 0xFFC00000) == 0xF9400000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if rd == a64Row || rd == a64I128Step {
				return fmt.Errorf("%w: pc=%d unexpected LDR into loop counter X%d", ErrVerifyRejected, pc, rd)
			}
			off := ((w >> 10) & 0xFFF) << 3
			if rn == a64Args {
				if off >= int128ArgsSize {
					return fmt.Errorf("%w: pc=%d LDR int128Args offset %d out of bounds", ErrVerifyRejected, pc, off)
				}
				if isInt128ArgsPtrOffset(off) {
					ef.isPtrLoad = true
					ef.isWritePtrLd = isInt128ArgsWritePtrOffset(off)
					ef.dst = rd
				} else {
					ef.clobMask = 1 << rd
				}
			} else {
				if rn < a64TmpA || rn >= 16 {
					return fmt.Errorf("%w: pc=%d LDR base X%d forbidden", ErrVerifyRejected, pc, rn)
				}
				ef.hasLoadDeref = true
				ef.derefBase = rn
				ef.clobMask = 1 << rd
			}

		// STR Xt, [Xn, #uimm*8]
		case (w & 0xFFC00000) == 0xF9000000:
			if err := checkSrc(pc, rd, true); err != nil {
				return err
			}
			off := ((w >> 10) & 0xFFF) << 3
			if rn == a64Args {
				if !isInt128ArgsWritableScalarOffset(off) {
					return fmt.Errorf("%w: pc=%d STR int128Args offset %d forbidden", ErrVerifyRejected, pc, off)
				}
			} else {
				if rn < a64TmpA || rn >= 16 {
					return fmt.Errorf("%w: pc=%d STR base X%d forbidden", ErrVerifyRejected, pc, rn)
				}
				ef.hasStoreDeref = true
				ef.derefBase = rn
			}

		// LDR Xt, [Xn, Xm, LSL #3]
		case (w & 0xFFE0FC00) == 0xF8607800:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if rd == a64Row || rd == a64I128Step {
				return fmt.Errorf("%w: pc=%d unexpected indexed LDR into loop counter X%d", ErrVerifyRejected, pc, rd)
			}
			if rn < a64TmpA || rn >= 16 || rm >= 16 {
				return fmt.Errorf("%w: pc=%d indexed LDR regs X%d, X%d forbidden", ErrVerifyRejected, pc, rn, rm)
			}
			ef.hasLoadDeref = true
			ef.derefBase = rn
			ef.clobMask = 1 << rd

		// STR Xt, [Xn, Xm, LSL #3] or STR Wt, [Xn, Xm, LSL #2]
		case (w&0xFFE0FC00) == 0xF8207800 || (w&0xFFE0FC00) == 0xB8207800:
			if err := checkSrc(pc, rd, true); err != nil {
				return err
			}
			if rn < a64TmpA || rn >= 16 || rm >= 16 {
				return fmt.Errorf("%w: pc=%d indexed STR regs X%d, X%d forbidden", ErrVerifyRejected, pc, rn, rm)
			}
			ef.hasStoreDeref = true
			ef.derefBase = rn

		// B #imm26 (forward only)
		case (w & 0xFC000000) == 0x14000000:
			imm := int32(w<<6) >> 6
			target := pc + int(imm)
			if target <= pc || target >= len(words) {
				return fmt.Errorf("%w: pc=%d invalid B target %d", ErrVerifyRejected, pc, target)
			}
			ef.isUncond = true
			ef.target = target

		// B.cond #imm19
		case (w & 0xFF000010) == 0x54000000:
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			if target < 0 || target >= len(words) {
				return fmt.Errorf("%w: pc=%d out-of-bounds B.cond target %d", ErrVerifyRejected, pc, target)
			}
			if target <= pc {
				backBranches++
				isOuter := pc >= 2 && words[pc-2] == 0x91000421 && words[pc-1] == 0xEB02003F && (w&15) == a64CondLT
				isProbe := pc >= 3 && words[pc-3] == addStep1 && words[pc-2] == ldrHashCapA && words[pc-1] == cmpStepCap && (w&15) == a64CondCC
				if isOuter && !hasOuterBack {
					hasOuterBack = true
				} else if isProbe && !hasProbeBack && stepWrites == 1 {
					hasProbeBack = true
				} else {
					return fmt.Errorf("%w: pc=%d unguarded or excessive backward branch", ErrVerifyRejected, pc)
				}
				if backBranches > 2 {
					return fmt.Errorf("%w: pc=%d too many backward branches", ErrVerifyRejected, pc)
				}
			}
			ef.isCond = true
			ef.target = target

		// CBZ / CBNZ (forward only)
		case (w&0xFF000000) == 0xB4000000 || (w&0xFF000000) == 0xB5000000:
			if err := checkSrc(pc, rd, false); err != nil {
				return err
			}
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			if target <= pc || target >= len(words) {
				return fmt.Errorf("%w: pc=%d invalid CBZ/CBNZ target %d", ErrVerifyRejected, pc, target)
			}
			ef.isCond = true
			ef.target = target

		default:
			return fmt.Errorf("%w: pc=%d unrecognized ARM64 int128 instruction %#08x", ErrVerifyRejected, pc, w)
		}
		effects[pc] = ef
	}

	// Sound forward abstract pointer-provenance fixpoint (all-ptr + writable-ptr).
	if len(effects) > 0 {
		retPC := len(words) - 1
		inPtr := make([]uint16, len(effects))
		inWPtr := make([]uint16, len(effects))
		visited := make([]bool, len(effects))
		visited[0] = true
		changed := true
		for iter := 0; changed && iter < 64; iter++ {
			changed = false
			for pc, ef := range effects {
				if !visited[pc] {
					continue
				}
				pm := inPtr[pc]
				wm := inWPtr[pc]
				switch {
				case ef.isPtrLoad:
					pm |= 1 << ef.dst
					if ef.isWritePtrLd {
						wm |= 1 << ef.dst
					} else {
						wm &^= 1 << ef.dst
					}
				case ef.isMovPtr:
					if (pm & (1 << ef.rn)) != 0 {
						pm |= 1 << ef.dst
					} else {
						pm &^= 1 << ef.dst
					}
					if (wm & (1 << ef.rn)) != 0 {
						wm |= 1 << ef.dst
					} else {
						wm &^= 1 << ef.dst
					}
				case ef.isAddPtr:
					pN := (pm & (1 << ef.rn)) != 0
					pM := (pm & (1 << ef.rm)) != 0
					if pN != pM {
						pm |= 1 << ef.dst
					} else {
						pm &^= 1 << ef.dst
					}
					wN := (wm & (1 << ef.rn)) != 0
					wM := (wm & (1 << ef.rm)) != 0
					if (wN && !pM) || (wM && !pN) {
						wm |= 1 << ef.dst
					} else {
						wm &^= 1 << ef.dst
					}
				case ef.clobMask != 0:
					pm &^= ef.clobMask
					wm &^= ef.clobMask
				}
				prop := func(t int) {
					if t == retPC || t >= len(effects) {
						return
					}
					if !visited[t] {
						visited[t] = true
						inPtr[t] = pm
						inWPtr[t] = wm
						changed = true
					} else {
						npm := inPtr[t] & pm
						nwm := inWPtr[t] & wm
						if npm != inPtr[t] || nwm != inWPtr[t] {
							inPtr[t] = npm
							inWPtr[t] = nwm
							changed = true
						}
					}
				}
				if ef.isUncond {
					prop(ef.target)
				} else if ef.isCond {
					prop(pc + 1)
					prop(ef.target)
				} else {
					prop(pc + 1)
				}
			}
		}
		for pc, ef := range effects {
			if !visited[pc] {
				continue
			}
			if ef.hasLoadDeref && (inPtr[pc]&(1<<ef.derefBase)) == 0 {
				return fmt.Errorf("%w: pc=%d load dereferences untrusted base X%d", ErrVerifyRejected, pc, ef.derefBase)
			}
			if ef.hasStoreDeref && (inWPtr[pc]&(1<<ef.derefBase)) == 0 {
				return fmt.Errorf("%w: pc=%d store dereferences non-writable/untrusted base X%d", ErrVerifyRejected, pc, ef.derefBase)
			}
		}
	}
	return nil
}
