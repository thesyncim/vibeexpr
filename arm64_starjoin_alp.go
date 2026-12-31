package exprjit

import (
	"math"
)

// emitStarJoinOrALPNode emits ARM64 scalar code for the Phase 0-B star-join
// and ALP opcodes: OpHashProbeSlotExists, OpHashProbeSlotI64, OpBloomProbe,
// and OpColRefALP. Returns (false, nil) for any other opcode.
func (a *a64Scalar) emitStarJoinOrALPNode(i int, n Node, earlyExit *[]int) (bool, error) {
	dst := a64TmpA
	if a.loc[i] >= 0 {
		dst = a64ValBase + uint32(a.loc[i])
	}
	switch n.Op {
	case OpHashProbeSlotExists, OpHashProbeSlotI64:
		return true, a.emitHashProbeSlot(i, n, dst, earlyExit)
	case OpBloomProbe:
		return true, a.emitBloomProbe(i, n, dst, earlyExit)
	case OpColRefALP:
		return true, a.emitALPColumn(i, n, dst)
	default:
		return false, nil
	}
}

func (a *a64Scalar) emitHashProbeSlot(i int, n Node, dst uint32, earlyExit *[]int) error {
	return a.emitHashProbeSlotWith(
		i, n, dst, earlyExit,
		func() uint32 { return a.loadVal(int(n.A), a64TmpA) },
		func(r uint32) { a.spill(a.loc[i], r) },
	)
}

func (a *a64Asm) emitHashProbeSlotWith(i int, n Node, dst uint32, earlyExit *[]int, loadKey func() uint32, storeDst func(uint32)) error {
	slot := int(n.Imm)
	if slot < 0 || slot >= MaxProbeTables {
		return ErrInvalidIR
	}
	keysOff := uint32(offProbeSlotKeysPtr + slot*8)
	valsOff := uint32(offProbeSlotValsPtr + slot*8)
	occOff := uint32(offProbeSlotOccPtr + slot*8)
	capOff := uint32(offProbeSlotCap + slot*8)

	// Key NULL -> result is (0, NULL) for both Exists and I64.
	a.getNull(a64TmpA, int(n.A))
	isKeyNull := a.pos()
	a.cbnz(a64TmpA, 0)

	// Load ProbeSlotCap[slot] into X4 (a64TmpB); required by VerifyARM64Code/VerifyARM64HashCode.
	a.ldrOff(a64TmpB, a64Args, capOff)
	emptyTab := a.pos()
	a.cbz(a64TmpB, 0)

	// Load probe key into a64TmpA (preserves X4 = ProbeSlotCap[slot]).
	ra := loadKey()

	// Save X6 (nullLo) and X7 (nullHi) in dedicated scratch spill slots.
	const (
		saveNullLoOff = uint32((MaxOps + 0) * 8)
		saveNullHiOff = uint32((MaxOps + 1) * 8)
	)
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.strOff(a64NullLo, a64TmpC, saveNullLoOff)
	a.strOff(a64NullHi, a64TmpC, saveNullHiOff)

	// Stash key in X7 (a64NullHi) and compute slot = HashMix64(key) & (cap - 1) in X6.
	a.orr(a64NullHi, a64XZR, ra)
	a.emitSplitMix64Regs(a64NullLo, a64NullHi, a64TmpA, a64TmpC, -1, -1)
	a.movZ(a64TmpA, 1, 0)
	a.sub(a64TmpA, a64TmpB, a64TmpA)
	a.and(a64NullLo, a64NullLo, a64TmpA)

	// Prefetch initial probe slot from ProbeSlotKeys[slot].
	a.ldrOff(a64TmpA, a64Args, keysOff)
	a.prfmIdx(a64TmpA, a64NullLo)

	// Linear-probing loop: X5 = iter (0..cap-1), X6 = slot, X7 = key.
	a.movZ(a64TmpC, 0, 0)
	probeHead := a.pos()
	a.ldrOff(a64TmpA, a64Args, occOff)
	a.lsrImm(a64TmpB, a64NullLo, 6)
	a.ldrIdx8(a64TmpA, a64TmpA, a64TmpB)
	a.lsrv(a64TmpA, a64TmpA, a64NullLo)
	a.movZ(a64TmpB, 1, 0)
	a.and(a64TmpA, a64TmpA, a64TmpB)
	missOccupied := a.pos()
	a.cbz(a64TmpA, 0)

	a.ldrOff(a64TmpA, a64Args, keysOff)
	a.ldrIdx8(a64TmpA, a64TmpA, a64NullLo)
	a.cmp(a64TmpA, a64NullHi)
	hitBranch := a.pos()
	a.bCond(a64CondEQ, 0)

	a.ldrOff(a64TmpB, a64Args, capOff)
	a.movZ(a64TmpA, 1, 0)
	a.sub(a64TmpA, a64TmpB, a64TmpA)
	a.addImm(a64NullLo, a64NullLo, 1)
	a.and(a64NullLo, a64NullLo, a64TmpA)
	// Exact bounded probe loop tail required by VerifyARM64Code/VerifyARM64HashCode:
	// ADD X5, X5, #1; CMP X5, X4; B.LT probeHead
	a.addImm(a64TmpC, a64TmpC, 1)
	a.cmp(a64TmpC, a64TmpB)
	a.bCond(a64CondLT, probeHead-a.pos())

	// Probe miss (empty occupancy slot or full-table exhaustion).
	probeMiss := a.pos()
	doneFromMiss := -1
	if earlyExit != nil && n.Op == OpHashProbeSlotExists {
		// Short-circuit: NULL/empty/miss/exhausted jump straight to nextRow (loopHead clears X6/X7).
		*earlyExit = append(*earlyExit, isKeyNull, emptyTab, missOccupied, probeMiss)
		a.b(0)
	} else {
		a.patchCBZ(missOccupied, a64TmpA, probeMiss)
		a.ldrOff(a64TmpC, a64Args, offSpill)
		a.ldrOff(a64NullLo, a64TmpC, saveNullLoOff)
		a.ldrOff(a64NullHi, a64TmpC, saveNullHiOff)
		a.movZ(dst, 0, 0)
		storeDst(dst)
		if n.Op == OpHashProbeSlotI64 {
			a.movZ(a64TmpA, 1, 0)
		} else {
			a.movZ(a64TmpA, 0, 0)
		}
		a.setNull(i, a64TmpA)
		doneFromMiss = a.pos()
		a.b(0)
	}

	// Probe hit.
	probeHit := a.pos()
	a.patchBCond(hitBranch, a64CondEQ, probeHit)
	if n.Op == OpHashProbeSlotI64 {
		a.ldrOff(a64TmpA, a64Args, valsOff)
		a.ldrIdx8(dst, a64TmpA, a64NullLo)
	} else {
		a.movZ(dst, 1, 0)
	}
	storeDst(dst)
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.ldrOff(a64NullLo, a64TmpC, saveNullLoOff)
	a.ldrOff(a64NullHi, a64TmpC, saveNullHiOff)
	a.movZ(a64TmpA, 0, 0)
	a.setNull(i, a64TmpA)
	if earlyExit != nil && n.Op == OpHashProbeSlotExists {
		return nil
	}
	doneFromHit := a.pos()
	a.b(0)

	// Early empty-table return (X6/X7 untouched).
	emptyPos := a.pos()
	a.patchCBZ(emptyTab, a64TmpB, emptyPos)
	a.movZ(dst, 0, 0)
	storeDst(dst)
	if n.Op == OpHashProbeSlotI64 {
		a.movZ(a64TmpA, 1, 0)
	} else {
		a.movZ(a64TmpA, 0, 0)
	}
	a.setNull(i, a64TmpA)
	doneFromEmpty := a.pos()
	a.b(0)

	// Early NULL-key return (X6/X7 untouched).
	keyNullPos := a.pos()
	a.patchCBNZ(isKeyNull, a64TmpA, keyNullPos)
	a.movZ(dst, 0, 0)
	storeDst(dst)
	a.movZ(a64TmpA, 1, 0)
	a.setNull(i, a64TmpA)

	probeDone := a.pos()
	if doneFromMiss >= 0 {
		a.patchB(doneFromMiss, probeDone)
	}
	a.patchB(doneFromHit, probeDone)
	a.patchB(doneFromEmpty, probeDone)
	return nil
}

func (a *a64Scalar) emitBloomProbe(i int, n Node, dst uint32, earlyExit *[]int) error {
	return a.emitBloomProbeWith(
		i, n, dst, earlyExit,
		func() uint32 { return a.loadVal(int(n.A), a64TmpA) },
		func(r uint32) { a.spill(a.loc[i], r) },
	)
}

func (a *a64Asm) emitBloomProbeWith(i int, n Node, dst uint32, earlyExit *[]int, loadKey func() uint32, storeDst func(uint32)) error {
	slot := int(n.Imm)
	if slot < 0 || slot >= MaxBlooms {
		return ErrInvalidIR
	}
	blocksOff := uint32(offBloomBlocksPtr + slot*8)
	maskOff := uint32(offBloomBlockMask + slot*8)

	// Key NULL -> result is (0, NULL).
	a.getNull(a64TmpA, int(n.A))
	isKeyNull := a.pos()
	a.cbnz(a64TmpA, 0)

	// Empty bloom (ptr == 0) -> admit all (1, non-null true).
	a.ldrOff(a64TmpB, a64Args, blocksOff)
	emptyBloom := a.pos()
	a.cbz(a64TmpB, 0)

	// Load probe key into a64TmpA (preserves X4, X6, X7).
	ra := loadKey()

	// Save X6 (nullLo) and X7 (nullHi) in dedicated scratch spill slots.
	const (
		saveNullLoOff = uint32((MaxOps + 0) * 8)
		saveNullHiOff = uint32((MaxOps + 1) * 8)
	)
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.strOff(a64NullLo, a64TmpC, saveNullLoOff)
	a.strOff(a64NullHi, a64TmpC, saveNullHiOff)

	// h = HashMix64(uint64(key)) in X6.
	a.orr(a64NullHi, a64XZR, ra)
	a.emitSplitMix64Regs(a64NullLo, a64NullHi, a64TmpA, a64TmpC, -1, -1)

	// base = uint64(uint32(h) & blockMask) << 3 in X6; h2 = uint32(h >> 32) in X7.
	a.ldrOff(a64TmpB, a64Args, maskOff)
	a.and(a64NullHi, a64NullLo, a64TmpB)
	a.lslImm(a64TmpA, a64NullHi, 3)
	a.lsrImm(a64NullHi, a64NullLo, 32)
	a.orr(a64NullLo, a64XZR, a64TmpA)

	// 4 probes matching evalBloomProbe bit-for-bit:
	//   w = (h2 >> (p*3)) & 7
	//   b = (h2 >> (12 + p*5)) & 31
	//   if (blocks[base+w] & (1 << b)) == 0 -> false
	var missBranches [4]int
	for p := range uint32(4) {
		if p == 0 {
			a.orr(a64TmpA, a64XZR, a64NullHi)
		} else {
			a.lsrImm(a64TmpA, a64NullHi, p*3)
		}
		a.movZ(a64TmpC, 7, 0)
		a.and(a64TmpA, a64TmpA, a64TmpC)
		a.add(a64TmpA, a64NullLo, a64TmpA) // base + w
		a.ldrOff(a64TmpB, a64Args, blocksOff)
		a.ldrwIdx(a64TmpA, a64TmpB, a64TmpA)
		a.lsrImm(a64TmpB, a64NullHi, 12+p*5)
		a.movZ(a64TmpC, 31, 0)
		a.and(a64TmpB, a64TmpB, a64TmpC)
		a.lsrv(a64TmpA, a64TmpA, a64TmpB)
		a.movZ(a64TmpC, 1, 0)
		a.and(a64TmpA, a64TmpA, a64TmpC)
		missBranches[p] = a.pos()
		a.cbz(a64TmpA, 0)
	}

	// Hit (all 4 probes passed).
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.ldrOff(a64NullLo, a64TmpC, saveNullLoOff)
	a.ldrOff(a64NullHi, a64TmpC, saveNullHiOff)
	a.movZ(dst, 1, 0)
	storeDst(dst)
	a.movZ(a64TmpA, 0, 0)
	a.setNull(i, a64TmpA)
	doneFromHit := a.pos()
	a.b(0)

	if earlyExit != nil {
		// Short-circuit: NULL key or any Bloom miss jumps directly to nextRow.
		*earlyExit = append(*earlyExit, isKeyNull, missBranches[0], missBranches[1], missBranches[2], missBranches[3])
		emptyPos := a.pos()
		a.patchCBZ(emptyBloom, a64TmpB, emptyPos)
		a.movZ(dst, 1, 0)
		storeDst(dst)
		a.movZ(a64TmpA, 0, 0)
		a.setNull(i, a64TmpA)
		a.patchB(doneFromHit, a.pos())
		return nil
	}

	// Miss.
	missPos := a.pos()
	for _, br := range missBranches {
		a.patchCBZ(br, a64TmpA, missPos)
	}
	a.ldrOff(a64TmpC, a64Args, offSpill)
	a.ldrOff(a64NullLo, a64TmpC, saveNullLoOff)
	a.ldrOff(a64NullHi, a64TmpC, saveNullHiOff)
	a.movZ(dst, 0, 0)
	storeDst(dst)
	a.movZ(a64TmpA, 0, 0)
	a.setNull(i, a64TmpA)
	doneFromMiss := a.pos()
	a.b(0)

	// Empty bloom (X6/X7 untouched) -> admit all.
	emptyPos := a.pos()
	a.patchCBZ(emptyBloom, a64TmpB, emptyPos)
	a.movZ(dst, 1, 0)
	storeDst(dst)
	a.movZ(a64TmpA, 0, 0)
	a.setNull(i, a64TmpA)
	doneFromEmpty := a.pos()
	a.b(0)

	// NULL key (X6/X7 untouched).
	keyNullPos := a.pos()
	a.patchCBNZ(isKeyNull, a64TmpA, keyNullPos)
	a.movZ(dst, 0, 0)
	storeDst(dst)
	a.movZ(a64TmpA, 1, 0)
	a.setNull(i, a64TmpA)

	bloomDone := a.pos()
	a.patchB(doneFromHit, bloomDone)
	a.patchB(doneFromMiss, bloomDone)
	a.patchB(doneFromEmpty, bloomDone)
	return nil
}

func (a *a64Scalar) emitALPColumn(i int, n Node, dst uint32) error {
	if !isValidPackedWidth(n.Mask) {
		return ErrInvalidIR
	}
	c := uint32(n.Col)
	a.emitColNullCheck(i, c)
	a.getNull(a64TmpA, i)
	isNull := a.pos()
	a.cbnz(a64TmpA, 0)

	// Check optional sparse exception bitmap.
	a.ldrOff(a64TmpA, a64Args, offALPExcBitmapPtr+c*8)
	noExc := a.pos()
	a.cbz(a64TmpA, 0)
	a.lsrImm(a64TmpB, a64Row, 6)
	a.ldrIdx8(a64TmpA, a64TmpA, a64TmpB)
	a.lsrv(a64TmpA, a64TmpA, a64Row)
	a.movZ(a64TmpB, 1, 0)
	a.and(a64TmpA, a64TmpA, a64TmpB)
	notExc := a.pos()
	a.cbz(a64TmpA, 0)

	// Exception row: load raw IEEE-754 float64 bits directly from ALPExcVals[c][r].
	a.ldrOff(a64TmpA, a64Args, offALPExcValsPtr+c*8)
	a.ldrIdx8(dst, a64TmpA, a64Row)
	doneFromExc := a.pos()
	a.b(0)

	// Normal ALP packed row: decode unsigned integer u, s = int64(u) + Imm,
	// float64(s) * ALPScale[c].
	normalPos := a.pos()
	a.patchCBZ(noExc, a64TmpA, normalPos)
	a.patchCBZ(notExc, a64TmpA, normalPos)
	if err := a.emitLoadPackedUint(dst, c, n.Mask); err != nil {
		return err
	}
	if n.Imm != 0 {
		a.loadImm64(a64TmpB, n.Imm)
		a.add(dst, dst, a64TmpB)
	}
	a.ldrOff(a64TmpB, a64Args, offCompressedBase+c*8)
	a.add(dst, dst, a64TmpB)
	a.scvtfD(0, dst)
	a.ldrOff(a64TmpB, a64Args, offALPScale+c*8)
	a.fmovXtoD(1, a64TmpB)
	a.fmulD(0, 0, 1)
	a.fmovDtoX(dst, 0)
	doneFromNorm := a.pos()
	a.b(0)

	// NULL row -> value 0, null bit already set.
	nullPos := a.pos()
	a.patchCBNZ(isNull, a64TmpA, nullPos)
	a.movZ(dst, 0, 0)

	donePos := a.pos()
	a.patchB(doneFromExc, donePos)
	a.patchB(doneFromNorm, donePos)
	a.spill(a.loc[i], dst)
	return nil
}

// emitStarJoinNode emits one SSA node for EmitARM64StarJoin (handling the 4
// Phase 0-B opcodes, float64 scalar ops, and delegating all int64/probe ops
// to a64Scalar.emitNode).
func (a *a64Scalar) emitStarJoinNode(i int, n Node, earlyExit *[]int) error {
	if handled, err := a.emitStarJoinOrALPNode(i, n, earlyExit); handled || err != nil {
		return err
	}
	dst := a64TmpA
	if a.loc[i] >= 0 {
		dst = a64ValBase + uint32(a.loc[i])
	}
	switch n.Op {
	case OpF64ColRef:
		c := uint32(n.Col)
		a.ldrOff(a64TmpB, a64Args, offF64Cols+c*8)
		a.ldrIdx8(dst, a64TmpB, a64Row)
		a.spill(a.loc[i], dst)
		a.emitColNullCheck(i, c)
		return nil
	case OpF64Const:
		a.loadImm64(dst, n.Imm)
		a.spill(a.loc[i], dst)
		return nil
	case OpParamF64:
		a.ldrOff(dst, a64Args, uint32(offParams+n.Imm*8))
		a.spill(a.loc[i], dst)
		return nil
	case OpF64Neg:
		ra := a.loadVal(int(n.A), a64TmpA)
		a.loadImm64(a64TmpB, -1<<63)
		a.eor(dst, ra, a64TmpB)
		a.spill(a.loc[i], dst)
		a.getNull(a64TmpA, int(n.A))
		a.setNull(i, a64TmpA)
		return nil
	case OpF64Abs:
		ra := a.loadVal(int(n.A), a64TmpA)
		a.loadImm64(a64TmpB, 0x7FFFFFFFFFFFFFFF)
		a.and(dst, ra, a64TmpB)
		a.spill(a.loc[i], dst)
		a.getNull(a64TmpA, int(n.A))
		a.setNull(i, a64TmpA)
		return nil
	case OpF64Add, OpF64Sub, OpF64Mul, OpF64Div:
		ra := a.loadVal(int(n.A), a64TmpA)
		rb := a.loadVal(int(n.B), a64TmpB)
		a.fmovXtoD(0, ra)
		a.fmovXtoD(1, rb)
		switch n.Op {
		case OpF64Add:
			a.faddD(0, 0, 1)
		case OpF64Sub:
			a.fsubD(0, 0, 1)
		case OpF64Mul:
			a.fmulD(0, 0, 1)
		case OpF64Div:
			a.fdivD(0, 0, 1)
		}
		a.fmovDtoX(dst, 0)
		a.spill(a.loc[i], dst)
		a.getNull(a64TmpA, int(n.A))
		a.getNull(a64TmpB, int(n.B))
		a.orr(a64TmpA, a64TmpA, a64TmpB)
		a.setNull(i, a64TmpA)
		return nil
	case OpF64Eq, OpF64Ne, OpF64Lt, OpF64Le, OpF64Gt, OpF64Ge:
		ra := a.loadVal(int(n.A), a64TmpA)
		rb := a.loadVal(int(n.B), a64TmpB)
		a.fmovXtoD(0, ra)
		a.fmovXtoD(1, rb)
		a.fcmpD(0, 1)
		cond := a64CondEQ
		switch n.Op {
		case OpF64Ne:
			cond = a64CondNE
		case OpF64Lt:
			cond = a64CondMI
		case OpF64Le:
			cond = a64CondLS
		case OpF64Gt:
			cond = a64CondGT
		case OpF64Ge:
			cond = a64CondGE
		}
		a.cset(dst, cond)
		a.spill(a.loc[i], dst)
		a.getNull(a64TmpA, int(n.A))
		a.getNull(a64TmpB, int(n.B))
		a.orr(a64TmpA, a64TmpA, a64TmpB)
		a.setNull(i, a64TmpA)
		return nil
	case OpI64ToF64:
		ra := a.loadVal(int(n.A), a64TmpA)
		a.scvtfD(0, ra)
		a.fmovDtoX(dst, 0)
		a.spill(a.loc[i], dst)
		a.getNull(a64TmpA, int(n.A))
		a.setNull(i, a64TmpA)
		return nil
	case OpF64ToI64Trunc:
		ra := a.loadVal(int(n.A), a64TmpA)
		a.fmovXtoD(0, ra)
		a.fcvtzsXD(dst, 0)
		a.spill(a.loc[i], dst)
		a.getNull(a64TmpA, int(n.A))
		a.setNull(i, a64TmpA)
		return nil
	case OpF64Sqrt:
		ra := a.loadVal(int(n.A), a64TmpA)
		a.fmovXtoD(0, ra)
		a.fsqrtD(0, 0)
		a.fmovDtoX(dst, 0)
		a.spill(a.loc[i], dst)
		a.getNull(a64TmpA, int(n.A))
		a.setNull(i, a64TmpA)
		return nil
	case OpF64Min2, OpF64Max2:
		ra := a.loadVal(int(n.A), a64TmpA)
		rb := a.loadVal(int(n.B), a64TmpB)
		a.fmovXtoD(0, ra)
		a.fmovXtoD(1, rb)
		a.fcmpD(0, 1)
		cond := a64CondLS
		if n.Op == OpF64Max2 {
			cond = a64CondGE
		}
		a.csel(dst, ra, rb, cond)
		a.spill(a.loc[i], dst)
		a.getNull(a64TmpA, int(n.A))
		a.getNull(a64TmpB, int(n.B))
		a.orr(a64TmpA, a64TmpA, a64TmpB)
		a.setNull(i, a64TmpA)
		return nil
	case OpF64Between:
		// Exact 3VL float64 (A >= B) AND (A <= C), ordered IEEE-754 (false on NaN).
		ra := a.loadVal(int(n.A), a64TmpA)
		rb := a.loadVal(int(n.B), a64TmpB)
		a.fmovXtoD(0, ra)
		a.fmovXtoD(1, rb)
		a.fcmpD(0, 1)
		a.cset(dst, a64CondGE)
		a.spill(a.loc[i], dst)
		a.getNull(a64TmpB, int(n.A))
		a.getNull(a64TmpC, int(n.B))
		a.orr(a64TmpB, a64TmpB, a64TmpC)
		a.orr(a64TmpB, dst, a64TmpB)
		a.cmpImm(a64TmpB, 0)
		a.cset(a64TmpB, a64CondEQ)
		a.setNull(i, a64TmpB)

		ra2 := a.loadVal(int(n.A), a64TmpA)
		rc := a.loadVal(int(n.C), a64TmpB)
		a.fmovXtoD(0, ra2)
		a.fmovXtoD(1, rc)
		a.fcmpD(0, 1)
		a.cset(a64TmpA, a64CondLS)
		a.getNull(a64TmpB, int(n.A))
		a.getNull(a64TmpC, int(n.C))
		a.orr(a64TmpB, a64TmpB, a64TmpC)
		a.orr(a64TmpB, a64TmpA, a64TmpB)
		a.cmpImm(a64TmpB, 0)
		a.cset(a64TmpB, a64CondEQ)
		a.getNull(a64TmpC, i)
		a.orr(a64TmpB, a64TmpB, a64TmpC)
		a.setNull(i, a64TmpB)

		a.getNull(a64TmpB, int(n.A))
		a.getNull(a64TmpC, int(n.B))
		a.orr(a64TmpB, a64TmpB, a64TmpC)
		a.getNull(a64TmpC, int(n.C))
		a.orr(a64TmpB, a64TmpB, a64TmpC)
		a.getNull(a64TmpC, i)
		a.bic(a64TmpB, a64TmpB, a64TmpC)
		a.setNull(i, a64TmpB)

		prevGE := dst
		if a.loc[i] < 0 {
			prevGE = a.loadVal(i, a64TmpB)
		}
		a.and(dst, prevGE, a64TmpA)
		a.getNull(a64TmpB, int(n.A))
		a.getNull(a64TmpC, int(n.B))
		a.orr(a64TmpB, a64TmpB, a64TmpC)
		a.getNull(a64TmpC, int(n.C))
		a.orr(a64TmpB, a64TmpB, a64TmpC)
		a.bic(dst, dst, a64TmpB)
		a.spill(a.loc[i], dst)
		return nil
	case OpF64Select:
		n2 := n
		n2.Op = OpSelect
		a.emitNullOp(i, n2, dst)
		return nil
	case OpF64Coalesce:
		n2 := n
		n2.Op = OpCoalesce
		a.emitNullOp(i, n2, dst)
		return nil
	case OpF64IsNull:
		n2 := n
		n2.Op = OpIsNull
		a.emitNullOp(i, n2, dst)
		return nil
	case OpF64IsNotNull:
		n2 := n
		n2.Op = OpIsNotNull
		a.emitNullOp(i, n2, dst)
		return nil
	default:
		return a.emitNode(i, n)
	}
}

func (a *a64Scalar) emitStarJoinSink(p *Program) error {
	switch p.Sink {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount,
		SinkFilterBitmask, SinkFilterIndices,
		SinkGroupCodeSum, SinkGroupMinMaxSumCount:
		a.emitSink(p)
		return nil
	case SinkSumF64, SinkMinMaxSumCountF64:
		skipA, skipB := -1, -1
		rf := a64TmpA
		if p.FilterNode >= 0 {
			a.getNull(a64TmpA, p.FilterNode)
			skipA = a.pos()
			a.cbnz(a64TmpA, 0)
			rf = a.loadVal(p.FilterNode, a64TmpA)
			skipB = a.pos()
			a.cbz(rf, 0)
		}
		a.getNull(a64TmpA, p.ValueNode)
		skipVal := a.pos()
		a.cbnz(a64TmpA, 0)
		rv := a.loadVal(p.ValueNode, a64TmpA)
		a.ldrOff(a64TmpB, a64Args, offOutSum)
		a.fmovXtoD(0, a64TmpB)
		a.fmovXtoD(1, rv)
		a.faddD(0, 0, 1)
		a.fmovDtoX(a64TmpB, 0)
		a.strOff(a64TmpB, a64Args, offOutSum)
		if p.Sink == SinkMinMaxSumCountF64 {
			a.ldrOff(a64TmpB, a64Args, offHasMin)
			hasM := a.pos()
			a.cbnz(a64TmpB, 0)
			a.strOff(rv, a64Args, offOutMin)
			a.strOff(rv, a64Args, offOutMax)
			a.movZ(a64TmpB, 1, 0)
			a.strOff(a64TmpB, a64Args, offHasMin)
			doneM := a.pos()
			a.b(0)
			a.patchCBNZ(hasM, a64TmpB, a.pos())
			a.ldrOff(a64TmpB, a64Args, offOutMin)
			a.fmovXtoD(0, a64TmpB)
			a.fcmpD(1, 0)
			a.csel(a64TmpB, rv, a64TmpB, a64CondMI)
			a.strOff(a64TmpB, a64Args, offOutMin)
			a.ldrOff(a64TmpB, a64Args, offOutMax)
			a.fmovXtoD(0, a64TmpB)
			a.fcmpD(1, 0)
			a.csel(a64TmpB, rv, a64TmpB, a64CondGT)
			a.strOff(a64TmpB, a64Args, offOutMax)
			a.patchB(doneM, a.pos())
		}
		a.incrementCount()
		next := a.pos()
		a.patchCBNZ(skipVal, a64TmpA, next)
		if skipA >= 0 {
			a.patchCBNZ(skipA, a64TmpA, next)
			a.patchCBZ(skipB, rf, next)
		}
		return nil
	default:
		return ErrUnsupported
	}
}

// EmitARM64StarJoin compiles a verified Program supporting all Phase 0-B
// star-join and ALP opcodes (OpHashProbeSlotExists, OpHashProbeSlotI64,
// OpBloomProbe, OpColRefALP) plus all standard scalar int64/float64 ops and
// reduction/filter sinks into W^X-verified ARM64 machine code.
func (vp *VerifiedProgram) EmitARM64StarJoin() ([]uint32, []byte, error) {
	if vp == nil || len(vp.Program.Nodes) > MaxOps {
		return nil, nil, ErrInvalidIR
	}
	p := &vp.Program
	switch p.Sink {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount,
		SinkSumF64, SinkMinMaxSumCountF64,
		SinkFilterBitmask, SinkFilterIndices,
		SinkGroupCodeSum, SinkGroupMinMaxSumCount:
	default:
		return nil, nil, ErrUnsupported
	}
	var a a64Scalar
	a.allocate(p)

	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.movZ(a64Row, 0, 0)

	early := filterAndProbeEarlyExit(p)
	var earlyExitJumps []int
	loopHead := a.pos()
	a.movZ(a64NullLo, 0, 0)
	a.movZ(a64NullHi, 0, 0)

	for i, n := range p.Nodes {
		var ee *[]int
		if early[i] {
			ee = &earlyExitJumps
		}
		if err := a.emitStarJoinNode(i, n, ee); err != nil {
			return nil, nil, err
		}
	}
	if err := a.emitStarJoinSink(p); err != nil {
		return nil, nil, err
	}

	nextRow := a.pos()
	for _, pc := range earlyExitJumps {
		w := a.words[pc]
		off := int32(nextRow - pc)
		switch {
		case w>>26 == 0b000101:
			a.words[pc] = (w & 0xFC000000) | (uint32(off) & 0x03FFFFFF)
		case (w>>24)&0x7F == 0b0110100 || (w>>24)&0x7F == 0b0110101:
			a.words[pc] = (w & 0xFF00001F) | ((uint32(off) & 0x7FFFF) << 5)
		default:
			return nil, nil, ErrInvalidIR
		}
	}
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, loopHead-a.pos())

	a.patchCBZ(earlyRet, a64Count, a.pos())
	a.emit(a64RET)
	return a.finalize(VerifyARM64Code, "starjoin-alp")
}

func isARM64ALPNEONOp(op Op) bool {
	switch op {
	case OpColRefALP, OpF64Const, OpParamF64,
		OpF64Add, OpF64Sub, OpF64Mul, OpF64Div,
		OpF64Neg, OpF64Abs, OpF64Sqrt,
		OpF64Eq, OpF64Ne, OpF64Lt, OpF64Le, OpF64Gt, OpF64Ge,
		OpF64Min2, OpF64Max2, OpF64Between, OpF64Select,
		OpAnd, OpOr, OpNot:
		return true
	default:
		return false
	}
}

// EmitARM64ALPNEON compiles a zero-exception ALP float64 scan/filter/aggregate
// program to a 2-wide ARM64 NEON loop (SCVTF.2D * FMUL.2D with hoisted scale
// and FOR base, zero []float64 materialization) for SinkCount, SinkSumF64, and
// SinkMinMaxSumCountF64.
//
// At runtime, any column with a non-empty ALPExcBitmapPtr or ColNulls bitmap,
// trailing odd rows, or NaN/-0.0 values in SinkMinMaxSumCountF64 fall back
// cleanly to the scalar loop. Unsupported program shapes return ErrUnsupported.
func (vp *VerifiedProgram) EmitARM64ALPNEON() ([]uint32, []byte, error) {
	if vp == nil || len(vp.Program.Nodes) > MaxOps {
		return nil, nil, ErrInvalidIR
	}
	p := &vp.Program
	isMM := p.Sink == SinkMinMaxSumCountF64
	isSum := p.Sink == SinkSumF64 || isMM
	if p.Sink != SinkCount && !isSum {
		return nil, nil, ErrUnsupported
	}

	var alpCols [MaxCols]bool
	alpNodeCount := 0
	for _, n := range p.Nodes {
		if !isARM64ALPNEONOp(n.Op) {
			return nil, nil, ErrUnsupported
		}
		if n.Op == OpColRefALP {
			if !isValidPackedWidth(n.Mask) || int(n.Col) >= p.NumCols {
				return nil, nil, ErrInvalidIR
			}
			alpCols[n.Col] = true
			alpNodeCount++
		}
	}
	if alpNodeCount == 0 {
		return nil, nil, ErrUnsupported
	}

	// Reserve caller-saved V registers from the top of a64VecPool.
	// V31=vCnt, V30=vSum, V29=vMin, V28=vMax, V27=vNegZ, V26=vBad, V25=vScr.
	const (
		regCnt     uint32 = 6
		regSum     uint32 = 7
		alpPackGPR uint32 = 8
		vCnt       uint32 = 31
		vSum       uint32 = 30
		vMin       uint32 = 29
		vMax       uint32 = 28
		vNegZ      uint32 = 27
		vBad       uint32 = 26
		vScr       uint32 = 25
	)
	poolLimit := 17 // V0..V7, V16..V24
	if !isSum {
		poolLimit = 22 // V0..V7, V16..V29 (only vCnt=31, vScr=30 reserved)
	}
	curPool := len(p.Nodes)
	var scaleVReg [MaxCols]int8
	for c := range scaleVReg {
		scaleVReg[c] = -1
	}
	for c := range p.NumCols {
		if !alpCols[c] {
			continue
		}
		if curPool >= poolLimit {
			return nil, nil, ErrUnsupported
		}
		scaleVReg[c] = int8(curPool)
		curPool++
	}
	var baseVReg [MaxOps]int8
	for i := range p.Nodes {
		baseVReg[i] = -1
		if p.Nodes[i].Op == OpColRefALP {
			if curPool >= poolLimit {
				return nil, nil, ErrUnsupported
			}
			baseVReg[i] = int8(curPool)
			curPool++
		}
	}

	vScrReg := vScr
	if !isSum {
		vScrReg = 30
	}
	vreg := func(idx int) uint32 { return a64VecPool[idx] }
	strictSeqSum := isSum && p.FloatMode != FloatFast

	var a a64Scalar
	a.allocate(p)

	// Prologue (MOVZ X1, #0 must appear at pc <= 4 for VerifyARM64Code).
	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.movZ(a64Row, 0, 0)

	// Any ALP column with exceptions or NULL bitmap falls back cleanly to scalar.
	var fallbackJumps []int
	for c := range p.NumCols {
		if !alpCols[c] {
			continue
		}
		a.ldrOff(a64TmpA, a64Args, offALPExcBitmapPtr+uint32(c)*8)
		fallbackJumps = append(fallbackJumps, a.pos())
		a.cbnz(a64TmpA, 0)
		a.ldrOff(a64TmpA, a64Args, offColNulls+uint32(c)*8)
		fallbackJumps = append(fallbackJumps, a.pos())
		a.cbnz(a64TmpA, 0)
	}

	// Fewer than 2 rows -> scalar tail.
	a.cmpImm(a64Count, 2)
	lt2Jump := a.pos()
	a.bCond(a64CondLT, 0)

	// Initialize NEON accumulators and hoist scales, FOR bases, and constants.
	a.ldrOff(regCnt, a64Args, offOutCount)
	if isSum {
		a.ldrOff(regSum, a64Args, offOutSum)
	}
	a.neonEor16B(vCnt, vCnt, vCnt)
	if isSum {
		a.neonEor16B(vSum, vSum, vSum)
	}
	if isMM {
		a.loadImm64(a64TmpA, int64(math.Float64bits(math.Inf(1))))
		a.dup2D(vMin, a64TmpA)
		a.loadImm64(a64TmpA, int64(math.Float64bits(math.Inf(-1))))
		a.dup2D(vMax, a64TmpA)
		a.loadImm64(a64TmpA, -1<<63)
		a.dup2D(vNegZ, a64TmpA)
	}
	for c := range p.NumCols {
		if scaleVReg[c] >= 0 {
			a.ldrOff(a64TmpA, a64Args, offALPScale+uint32(c)*8)
			a.dup2D(a64VecPool[scaleVReg[c]], a64TmpA)
		}
	}
	for i, n := range p.Nodes {
		switch n.Op {
		case OpColRefALP:
			if baseVReg[i] >= 0 {
				a.ldrOff(a64TmpA, a64Args, offCompressedBase+uint32(n.Col)*8)
				if n.Imm != 0 {
					a.loadImm64(a64TmpB, n.Imm)
					a.add(a64TmpA, a64TmpA, a64TmpB)
				}
				a.dup2D(a64VecPool[baseVReg[i]], a64TmpA)
			}
		case OpF64Const:
			a.loadImm64(a64TmpA, n.Imm)
			a.dup2D(vreg(i), a64TmpA)
		case OpParamF64:
			a.ldrOff(a64TmpA, a64Args, uint32(offParams+n.Imm*8))
			a.dup2D(vreg(i), a64TmpA)
		}
	}

	// 2-wide NEON main loop (strictly verified increment by 2).
	neonHead := a.pos()
	for i, n := range p.Nodes {
		vd := vreg(i)
		if n.Op == OpColRefALP {
			c := uint32(n.Col)
			a.ldrOff(a64TmpA, a64Args, offCompressedCols+c*8)
			switch n.Mask {
			case 2:
				a.lsrImm(a64TmpB, a64Row, 2)
				a.ldrbIdx(alpPackGPR, a64TmpA, a64TmpB)
				a.movZ(a64TmpB, 2, 0)
				a.and(a64TmpB, a64Row, a64TmpB)
				a.lslImm(a64TmpB, a64TmpB, 1)
				a.lsrv(alpPackGPR, alpPackGPR, a64TmpB)
				a.movZ(a64TmpC, 3, 0)
				a.and(a64TmpA, alpPackGPR, a64TmpC)
				a.lsrImm(a64TmpB, alpPackGPR, 2)
				a.and(a64TmpB, a64TmpB, a64TmpC)
			case 4:
				a.lsrImm(a64TmpB, a64Row, 1)
				a.ldrbIdx(alpPackGPR, a64TmpA, a64TmpB)
				a.movZ(a64TmpC, 0xF, 0)
				a.and(a64TmpA, alpPackGPR, a64TmpC)
				a.lsrImm(a64TmpB, alpPackGPR, 4)
			case 8:
				a.lsrImm(a64TmpB, a64Row, 1)
				a.ldrhIdx(alpPackGPR, a64TmpA, a64TmpB)
				a.movZ(a64TmpC, 0xFF, 0)
				a.and(a64TmpA, alpPackGPR, a64TmpC)
				a.lsrImm(a64TmpB, alpPackGPR, 8)
			case 16:
				a.lsrImm(a64TmpB, a64Row, 1)
				a.ldrwIdx(alpPackGPR, a64TmpA, a64TmpB)
				a.movZ(a64TmpC, 0xFFFF, 0)
				a.and(a64TmpA, alpPackGPR, a64TmpC)
				a.lsrImm(a64TmpB, alpPackGPR, 16)
			case 32:
				a.lsrImm(a64TmpB, a64Row, 1)
				a.ldrIdx8(alpPackGPR, a64TmpA, a64TmpB)
				a.loadImm64(a64TmpC, 0xFFFFFFFF)
				a.and(a64TmpA, alpPackGPR, a64TmpC)
				a.lsrImm(a64TmpB, alpPackGPR, 32)
			}
			a.ldrOff(a64TmpC, a64Args, offSpill)
			a.strOff(a64TmpA, a64TmpC, 0)
			a.strOff(a64TmpB, a64TmpC, 8)
			a.ldrQOff(vd, a64TmpC, 0)
			if baseVReg[i] >= 0 {
				a.neonAdd2D(vd, vd, a64VecPool[baseVReg[i]])
			}
			a.neonScvtf2D(vd, vd)
			a.neonFmul2D(vd, vd, a64VecPool[scaleVReg[c]])
			continue
		}
		a.emitF64NEONNode(i, n, p.Nodes, nil, vreg, vScrReg)
	}

	bailMM := -1
	filtered := p.FilterNode >= 0
	var vf uint32
	if filtered {
		vf = vreg(p.FilterNode)
	}
	if isMM {
		vv := vreg(p.ValueNode)
		a.emitF64NEONCheckSpecial(vBad, vv, vf, vNegZ, vScrReg, filtered)
		a.umovD(a64TmpA, vBad, 0)
		a.umovD(a64TmpB, vBad, 1)
		a.orr(a64TmpA, a64TmpA, a64TmpB)
		bailMM = a.pos()
		a.cbnz(a64TmpA, 0)
	}

	if filtered {
		a.neonSub2D(vCnt, vCnt, vf)
	} else {
		a.addImm(regCnt, regCnt, 2)
	}
	if isSum {
		vv := vreg(p.ValueNode)
		if strictSeqSum {
			a.fmovXtoD(vSum, regSum)
			for lane := range uint32(2) {
				skipL := -1
				if filtered {
					a.umovD(a64TmpA, vf, lane)
					skipL = a.pos()
					a.cbz(a64TmpA, 0)
				}
				a.umovD(a64TmpB, vv, lane)
				a.fmovXtoD(vScrReg, a64TmpB)
				a.faddD(vSum, vSum, vScrReg)
				if skipL >= 0 {
					a.patchCBZ(skipL, a64TmpA, a.pos())
				}
			}
			a.fmovDtoX(regSum, vSum)
		} else if filtered {
			a.neonAnd16B(vScrReg, vf, vv)
			a.neonFadd2D(vSum, vSum, vScrReg)
		} else {
			a.neonFadd2D(vSum, vSum, vv)
		}
	}
	if isMM {
		a.emitF64NEONUpdateMinMax(vMin, vMax, vreg(p.ValueNode), vf, vScrReg, filtered)
	}

	// Exact 2-wide NEON loop tail required by VerifyARM64Code:
	// ADD X1, X1, #2; ADD X3, X1, #1; CMP X3, X2; B.LT neonHead
	a.addImm(a64Row, a64Row, 2)
	a.addImm(a64TmpA, a64Row, 1)
	a.cmp(a64TmpA, a64Count)
	a.bCond(a64CondLT, neonHead-a.pos())

	// Flush NEON accumulators back to batchArgs before optional scalar fallback/tail.
	flushPos := a.pos()
	if bailMM >= 0 {
		a.patchCBNZ(bailMM, a64TmpA, flushPos)
	}
	a.umovD(a64TmpA, vCnt, 0)
	a.umovD(a64TmpB, vCnt, 1)
	a.add(a64TmpA, a64TmpA, a64TmpB)
	a.add(regCnt, regCnt, a64TmpA)
	a.strOff(regCnt, a64Args, offOutCount)
	if isSum {
		if !strictSeqSum {
			a.fmovXtoD(vScrReg, regSum)
			a.umovD(a64TmpB, vSum, 0)
			a.fmovXtoD(vCnt, a64TmpB)
			a.faddD(vScrReg, vScrReg, vCnt)
			a.umovD(a64TmpB, vSum, 1)
			a.fmovXtoD(vCnt, a64TmpB)
			a.faddD(vScrReg, vScrReg, vCnt)
			a.fmovDtoX(regSum, vScrReg)
		}
		a.strOff(regSum, a64Args, offOutSum)
	}
	if isMM {
		matchedReg := a64TmpA
		if !filtered {
			matchedReg = a64Row
		}
		skipMerge := a.pos()
		a.cbz(matchedReg, 0)
		// Horizontal min: vMin[0], vMin[1] -> a64TmpA
		a.umovD(a64TmpA, vMin, 0)
		a.umovD(a64TmpB, vMin, 1)
		a.fmovXtoD(vScrReg, a64TmpA)
		a.fmovXtoD(vCnt, a64TmpB)
		a.fcmpD(vCnt, vScrReg)
		a.csel(a64TmpA, a64TmpB, a64TmpA, a64CondMI)
		// Horizontal max: vMax[0], vMax[1] -> a64TmpC
		a.umovD(a64TmpB, vMax, 0)
		a.fmovXtoD(vScrReg, a64TmpB)
		a.umovD(a64TmpC, vMax, 1)
		a.fmovXtoD(vCnt, a64TmpC)
		a.fcmpD(vCnt, vScrReg)
		a.csel(a64TmpC, a64TmpC, a64TmpB, a64CondGT)

		a.ldrOff(a64TmpB, a64Args, offHasMin)
		hasInit := a.pos()
		a.cbnz(a64TmpB, 0)
		a.strOff(a64TmpA, a64Args, offOutMin)
		a.strOff(a64TmpC, a64Args, offOutMax)
		a.movZ(a64TmpB, 1, 0)
		a.strOff(a64TmpB, a64Args, offHasMin)
		doneMerge := a.pos()
		a.b(0)
		a.patchCBNZ(hasInit, a64TmpB, a.pos())
		a.ldrOff(a64TmpB, a64Args, offOutMin)
		a.fmovXtoD(vScrReg, a64TmpB)
		a.fmovXtoD(vCnt, a64TmpA)
		a.fcmpD(vCnt, vScrReg)
		a.csel(a64TmpB, a64TmpA, a64TmpB, a64CondMI)
		a.strOff(a64TmpB, a64Args, offOutMin)
		a.ldrOff(a64TmpB, a64Args, offOutMax)
		a.fmovXtoD(vScrReg, a64TmpB)
		a.fmovXtoD(vCnt, a64TmpC)
		a.fcmpD(vCnt, vScrReg)
		a.csel(a64TmpB, a64TmpC, a64TmpB, a64CondGT)
		a.strOff(a64TmpB, a64Args, offOutMax)
		a.patchB(doneMerge, a.pos())
		a.patchCBZ(skipMerge, matchedReg, a.pos())
	}

	// Skip scalar tail if all rows were processed by the NEON loop.
	a.cmp(a64Row, a64Count)
	doneFromNEON := a.pos()
	a.bCond(a64CondGE, 0)

	// Scalar fallback / odd-row tail loop (handles exceptions, NULLs, NaN/-0.0).
	scalarHead := a.pos()
	for _, j := range fallbackJumps {
		a.patchCBNZ(j, a64TmpA, scalarHead)
	}
	a.patchBCond(lt2Jump, a64CondLT, scalarHead)
	a.movZ(a64NullLo, 0, 0)
	a.movZ(a64NullHi, 0, 0)
	for i, n := range p.Nodes {
		if err := a.emitStarJoinNode(i, n, nil); err != nil {
			return nil, nil, err
		}
	}
	if err := a.emitStarJoinSink(p); err != nil {
		return nil, nil, err
	}
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, scalarHead-a.pos())

	retPos := a.pos()
	a.patchCBZ(earlyRet, a64Count, retPos)
	a.patchBCond(doneFromNEON, a64CondGE, retPos)
	a.emit(a64RET)
	return a.finalize(VerifyARM64Code, "alp-neon")
}
