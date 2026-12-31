package exprjit

import "math/bits"

// emitAMD64HashProbeSlotLoop emits a bounded open-addressed linear-probe lookup
// loop for multi-table probe slot (0..MaxProbeTables-1) matching VerifyAMD64Code's
// probe-loop rule:
//
//	RDX = ProbeSlotCap[slot] (kept intact so rdxIsCap remains true across the loop)
//	R10 = step counter (0 .. ProbeSlotCap[slot]-1)
//	R11 = slot index = HashMix64(key) & (ProbeSlotCap[slot] - 1)
//	RCX = search key (stashed in args.Spill[MaxOps+2], pure baseline x86-64)
//
// Returns patch positions (emptyJmp, matchJmp, fullPos) for miss/hit/exhausted.
// When cap == 0, jumps directly to fullPos without touching KeysPtr or OccPtr.
func (a *x64Asm) emitAMD64HashProbeSlotLoop(slot int) (emptyJmp, matchJmp, fullPos int) {
	keysOff := uint32(offProbeSlotKeysPtr + slot*8)
	occOff := uint32(offProbeSlotOccPtr + slot*8)
	capOff := uint32(offProbeSlotCap + slot*8)

	// Precondition: RCX holds non-NULL search key.
	a.movRR(x64RAX, x64RCX)
	a.emitSplitMix64(x64RAX, x64RDX)
	a.loadDisp32(x64RDX, x64RDI, capOff)
	a.testRR(x64RDX, x64RDX)
	emptyCap := a.jccRel32(x64CondE)

	a.movImm64(x64R10, -1)
	a.addRR(x64R10, x64RDX)
	a.andRR(x64RAX, x64R10)
	a.movRR(x64R11, x64RAX) // initial slot index
	a.xorRR(x64R10, x64R10) // step counter = 0

	// Prefetch initial ProbeSlotKeys[slot][idx] cache line.
	a.loadDisp32(x64R9, x64RDI, keysOff)
	a.prefetchT0(x64R9, x64R11)

	probeHead := len(a.b)
	// Stash key in dedicated scratch spill slot MaxOps+2 (no AVX/XMM required) so RDX keeps cap.
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.storeDisp32(x64R9, x64RCX, uint32((MaxOps+2)*8))

	// Test occupancy bit: (ProbeSlotOccupied[slot][idx>>6] >> (idx & 63)) & 1.
	a.loadDisp32(x64R9, x64RDI, occOff)
	a.movRR(x64RAX, x64R11)
	a.shrImm(x64RAX, 6)
	a.loadIdx8(x64RAX, x64R9, x64RAX)
	a.movRR(x64RCX, x64R11)
	a.shrCL(x64RAX)
	a.movImm64(x64RCX, 1)
	a.andRR(x64RAX, x64RCX)
	a.testRR(x64RAX, x64RAX)
	emptyJmp = a.jccRel32(x64CondE)

	// Compare key against ProbeSlotKeys[slot][idx].
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.loadDisp32(x64RCX, x64R9, uint32((MaxOps+2)*8))
	a.loadDisp32(x64R9, x64RDI, keysOff)
	a.loadIdx8(x64RAX, x64R9, x64R11)
	a.cmpRR(x64RAX, x64RCX)
	matchJmp = a.jccRel32(x64CondE)

	// idx = (idx + 1) & (cap - 1)
	a.addImm1(x64R11)
	a.movImm64(x64RAX, -1)
	a.addRR(x64RAX, x64RDX)
	a.andRR(x64R11, x64RAX)

	// Exact verifier-recognized probe-loop bound check:
	// ADD R10, 1; CMP R10, RDX; JB probeHead
	a.addImm1(x64R10)
	a.cmpRR(x64R10, x64RDX)
	back := a.jccRel32(x64CondB)
	a.patchRel32(back, probeHead)

	fullPos = len(a.b)
	a.patchRel32(emptyCap, fullPos)
	return emptyJmp, matchJmp, fullPos
}

func (a *x64Asm) emitSaveR10R11() {
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.storeDisp32(x64R9, x64R10, uint32((MaxOps+0)*8))
	a.storeDisp32(x64R9, x64R11, uint32((MaxOps+1)*8))
}

func (a *x64Asm) emitRestoreR10R11() {
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.loadDisp32(x64R10, x64R9, uint32((MaxOps+0)*8))
	a.loadDisp32(x64R11, x64R9, uint32((MaxOps+1)*8))
}

// emitStarJoinOrALPNode emits AMD64 code for the Phase 0-B opcodes:
// OpHashProbeSlotExists, OpHashProbeSlotI64, OpBloomProbe, and OpColRefALP,
// matching interp.go bit-for-bit. Returns (false, nil) for all other opcodes.
func (a *x64Asm) emitStarJoinOrALPNode(i int, n Node, earlyExit *[]int) (bool, error) {
	switch n.Op {
	case OpHashProbeSlotExists, OpHashProbeSlotI64:
		slot := int(n.Imm)
		if slot < 0 || slot >= MaxProbeTables {
			return false, ErrInvalidIR
		}
		withPayload := n.Op == OpHashProbeSlotI64
		a.emitSaveR10R11()

		// NULL key propagates NULL immediately.
		a.getNull(x64RAX, int(n.A))
		a.testRR(x64RAX, x64RAX)
		keyNullJmp := a.jccRel32(x64CondNE)

		a.loadNode(x64RCX, int(n.A))
		emptyJmp, matchJmp, fullPos := a.emitAMD64HashProbeSlotLoop(slot)

		if earlyExit != nil && !withPayload {
			// Short-circuit: NULL/empty/exhausted skip straight to nextRow (loopHead clears R10/R11).
			*earlyExit = append(*earlyExit, keyNullJmp, emptyJmp, a.jmpRel32())
			a.patchRel32(matchJmp, len(a.b))
			a.emitRestoreR10R11()
			a.movImm64(x64RAX, 1)
			a.storeNode(i, x64RAX)
			return true, nil
		}

		// Miss / cap == 0 / table exhausted: 0 (non-null for Exists, NULL for I64).
		a.patchRel32(emptyJmp, fullPos)
		a.emitRestoreR10R11()
		a.xorRR(x64RAX, x64RAX)
		a.storeNode(i, x64RAX)
		if withPayload {
			a.movImm64(x64RAX, 1)
			a.setNullBit(i, x64RAX)
		}
		doneMiss := a.jmpRel32()

		// NULL key path: 0 + NULL bit.
		a.patchRel32(keyNullJmp, len(a.b))
		a.emitRestoreR10R11()
		a.xorRR(x64RAX, x64RAX)
		a.storeNode(i, x64RAX)
		a.movImm64(x64RAX, 1)
		a.setNullBit(i, x64RAX)
		doneNull := a.jmpRel32()

		// Hit path: payload or 1, non-null.
		a.patchRel32(matchJmp, len(a.b))
		if withPayload {
			a.loadDisp32(x64R9, x64RDI, uint32(offProbeSlotValsPtr+slot*8))
			a.loadIdx8(x64RAX, x64R9, x64R11)
		} else {
			a.movImm64(x64RAX, 1)
		}
		a.emitRestoreR10R11()
		a.storeNode(i, x64RAX)

		done := len(a.b)
		a.patchRel32(doneMiss, done)
		a.patchRel32(doneNull, done)
		return true, nil

	case OpBloomProbe:
		slot := int(n.Imm)
		if slot < 0 || slot >= MaxBlooms {
			return false, ErrInvalidIR
		}
		a.emitSaveR10R11()

		// NULL key propagates NULL.
		a.getNull(x64RAX, int(n.A))
		a.testRR(x64RAX, x64RAX)
		keyNullJmp := a.jccRel32(x64CondNE)

		// Empty Bloom filter (ptr == 0) returns non-null true (1).
		a.loadDisp32(x64R9, x64RDI, uint32(offBloomBlocksPtr+slot*8))
		a.testRR(x64R9, x64R9)
		emptyTrueJmp := a.jccRel32(x64CondE)

		// h := HashMix64(uint64(key)); base := uint64(uint32(h) & blockMask) << 3; h2 := uint32(h >> 32)
		// Load node key before setting R9 = BloomBlocksPtr[slot], because loadNode clobbers R9.
		a.loadNode(x64RAX, int(n.A))
		a.loadDisp32(x64R9, x64RDI, uint32(offBloomBlocksPtr+slot*8))
		a.emitSplitMix64(x64RAX, x64RCX)
		a.movRR(x64R11, x64RAX)
		a.shrImm(x64R11, 32) // R11 = h2
		a.loadDisp32(x64RDX, x64RDI, uint32(offBloomBlockMask+slot*8))
		a.movImm64(x64RCX, 0xFFFFFFFF)
		a.andRR(x64RDX, x64RCX)
		a.andRR(x64RAX, x64RDX)
		a.shlImm(x64RAX, 3)
		a.movRR(x64R10, x64RAX) // R10 = base

		// Check all 4 blocked probes inside the single 8-word cache line.
		var missJmps [4]int
		for p := range 4 {
			a.movRR(x64RCX, x64R11)
			if p > 0 {
				a.shrImm(x64RCX, uint8(p*3))
			}
			a.movImm64(x64RDX, 7)
			a.andRR(x64RCX, x64RDX)
			a.addRR(x64RCX, x64R10)               // idx = base + w
			a.loadDWordIdx(x64RAX, x64R9, x64RCX) // zero-extended uint32 word
			a.movRR(x64RCX, x64R11)
			a.shrImm(x64RCX, uint8(12+p*5))
			a.movImm64(x64RDX, 31)
			a.andRR(x64RCX, x64RDX) // CL = bit in 0..31
			a.shrCL(x64RAX)
			a.movImm64(x64RDX, 1)
			a.andRR(x64RAX, x64RDX)
			a.testRR(x64RAX, x64RAX)
			missJmps[p] = a.jccRel32(x64CondE)
		}

		// Hit / empty Bloom: return 1 (non-null).
		a.patchRel32(emptyTrueJmp, len(a.b))
		a.emitRestoreR10R11()
		a.movImm64(x64RAX, 1)
		a.storeNode(i, x64RAX)
		if earlyExit != nil {
			*earlyExit = append(*earlyExit, keyNullJmp, missJmps[0], missJmps[1], missJmps[2], missJmps[3])
			return true, nil
		}
		doneHit := a.jmpRel32()

		// Miss: return 0 (non-null).
		missPos := len(a.b)
		for _, j := range missJmps {
			a.patchRel32(j, missPos)
		}
		a.emitRestoreR10R11()
		a.xorRR(x64RAX, x64RAX)
		a.storeNode(i, x64RAX)
		doneMiss := a.jmpRel32()

		// NULL key: return 0 + NULL bit.
		a.patchRel32(keyNullJmp, len(a.b))
		a.emitRestoreR10R11()
		a.xorRR(x64RAX, x64RAX)
		a.storeNode(i, x64RAX)
		a.movImm64(x64RAX, 1)
		a.setNullBit(i, x64RAX)

		done := len(a.b)
		a.patchRel32(doneHit, done)
		a.patchRel32(doneMiss, done)
		return true, nil

	case OpColRefALP:
		c := uint32(n.Col)
		if !isValidPackedWidth(n.Mask) {
			return false, ErrInvalidIR
		}
		// Check column NULL bitmap first.
		a.loadDisp32(x64R9, x64RDI, offColNulls+c*8)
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
		isNotNull := a.jccRel32(x64CondE)

		// NULL row path.
		a.xorRR(x64RAX, x64RAX)
		a.storeNode(i, x64RAX)
		a.movImm64(x64RAX, 1)
		a.setNullBit(i, x64RAX)
		doneNull := a.jmpRel32()

		notNullPos := len(a.b)
		a.patchRel32(noNullPtr, notNullPos)
		a.patchRel32(isNotNull, notNullPos)

		// Check sparse exception bitmap override.
		a.loadDisp32(x64R9, x64RDI, uint32(offALPExcBitmapPtr)+c*8)
		a.testRR(x64R9, x64R9)
		noExcPtr := a.jccRel32(x64CondE)
		a.movRR(x64RCX, x64RSI)
		a.shrImm(x64RCX, 6)
		a.loadIdx8(x64RAX, x64R9, x64RCX)
		a.movRR(x64RCX, x64RSI)
		a.shrCL(x64RAX)
		a.movImm64(x64RDX, 1)
		a.andRR(x64RAX, x64RDX)
		a.testRR(x64RAX, x64RAX)
		noExcBit := a.jccRel32(x64CondE)

		// Exception row path: load raw float64 bits from ALPExcVals[c][row].
		a.loadDisp32(x64R9, x64RDI, uint32(offALPExcValsPtr)+c*8)
		a.loadIdx8(x64RAX, x64R9, x64RSI)
		doneExc := a.jmpRel32()

		// Normal compressed row path: float64(int64(u) + Imm) * ALPScale[c].
		normalPos := len(a.b)
		a.patchRel32(noExcPtr, normalPos)
		a.patchRel32(noExcBit, normalPos)
		if err := a.emitLoadCompressedU64(c, n.Mask, x64RSI); err != nil {
			return false, err
		}
		if n.Imm != 0 {
			a.movImm64(x64RCX, n.Imm)
			a.addRR(x64RAX, x64RCX)
		}
		a.loadDisp32(x64RCX, x64RDI, uint32(offCompressedBase)+c*8)
		a.addRR(x64RAX, x64RCX)
		a.vpxor(0, 0, 0)
		a.vcvtsi2sd(0, 0, x64RAX)
		a.loadDisp32(x64RCX, x64RDI, uint32(offALPScale)+c*8)
		a.vmovqFromGPR(1, x64RCX)
		a.vmulsd(0, 0, 1)
		a.vmovqToGPR(x64RAX, 0)

		a.patchRel32(doneExc, len(a.b))
		a.storeNode(i, x64RAX)
		a.patchRel32(doneNull, len(a.b))
		return true, nil

	default:
		return false, nil
	}
}

func opEmitsVEX(op Op) bool {
	switch op {
	case OpColRefALP,
		OpF64Add, OpF64Sub, OpF64Mul, OpF64Div, OpF64Sqrt,
		OpF64Eq, OpF64Ne, OpF64Lt, OpF64Le, OpF64Gt, OpF64Ge,
		OpF64Between, OpF64Min2, OpF64Max2,
		OpI64ToF64, OpF64ToI64Trunc:
		return true
	}
	return false
}

// EmitAMD64StarJoin compiles a verified star-join / Bloom / ALP / scalar
// program into W^X-verified AMD64 machine code across SinkCount, SinkSumI64,
// SinkMinMaxSumCount, SinkFilterBitmask, SinkFilterIndices, SinkSumF64,
// SinkMinMaxSumCountF64, SinkGroupCodeSum, and SinkGroupMinMaxSumCount.
// Emits mandatory VZEROUPPER before RET whenever any VEX3 op (including
// OpColRefALP) or float64 sink is present.
func (vp *VerifiedProgram) EmitAMD64StarJoin() ([]byte, error) {
	if vp == nil {
		return nil, ErrInvalidIR
	}
	p := &vp.Program
	switch p.Sink {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount,
		SinkFilterBitmask, SinkFilterIndices,
		SinkSumF64, SinkMinMaxSumCountF64,
		SinkGroupCodeSum, SinkGroupMinMaxSumCount:
	default:
		return nil, ErrUnsupported
	}

	usesVEX := vp.ALPColMask != 0 || p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64
	for _, n := range p.Nodes {
		if opEmitsVEX(n.Op) {
			usesVEX = true
			break
		}
	}

	var a x64Asm

	// Prologue: load rowCount into R8; exit immediately if 0.
	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI)

	early := filterAndProbeEarlyExit(p)
	var earlyExitJumps []int
	loopHead := len(a.b)
	a.xorRR(x64R10, x64R10)
	a.xorRR(x64R11, x64R11)

	for i, n := range p.Nodes {
		var ee *[]int
		if early[i] {
			ee = &earlyExitJumps
		}
		ok, err := a.emitStarJoinOrALPNode(i, n, ee)
		if err != nil {
			return nil, err
		}
		if ok {
			continue
		}
		if err := a.emitF64Node(i, n); err != nil {
			return nil, err
		}
	}

	skipA, skipB, skipVal, skipGrpN, skipGrpR := -1, -1, -1, -1, -1
	if p.FilterNode >= 0 {
		a.getNull(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipA = a.jccRel32(x64CondNE)
		a.loadNode(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipB = a.jccRel32(x64CondE)
	}

	switch p.Sink {
	case SinkCount:
		a.emitIncOutCount()
	case SinkSumI64, SinkMinMaxSumCount:
		a.getNull(x64RAX, p.ValueNode)
		a.testRR(x64RAX, x64RAX)
		skipVal = a.jccRel32(x64CondNE)
		a.loadNode(x64RAX, p.ValueNode)
		a.loadDisp32(x64RCX, x64RDI, offOutSum)
		a.addRR(x64RCX, x64RAX)
		a.storeDisp32(x64RDI, x64RCX, offOutSum)
		if p.Sink == SinkMinMaxSumCount {
			a.emitUpdateMinMaxFromRAX()
		}
		a.emitIncOutCount()
	case SinkFilterIndices:
		a.emitFilterIndicesSink()
	case SinkFilterBitmask:
		a.emitFilterBitmaskSink()
	case SinkSumF64, SinkMinMaxSumCountF64:
		a.getNull(x64RAX, p.ValueNode)
		a.testRR(x64RAX, x64RAX)
		skipVal = a.jccRel32(x64CondNE)
		a.loadNode(x64RAX, p.ValueNode)
		a.loadDisp32(x64RCX, x64RDI, offOutSum)
		a.vmovqFromGPR(0, x64RCX)
		a.vmovqFromGPR(1, x64RAX)
		a.vaddsd(0, 0, 1)
		a.vmovqToGPR(x64RCX, 0)
		a.storeDisp32(x64RDI, x64RCX, offOutSum)
		if p.Sink == SinkMinMaxSumCountF64 {
			a.emitF64Extremes()
		}
		a.emitIncOutCount()
	case SinkGroupCodeSum, SinkGroupMinMaxSumCount:
		a.getNull(x64RAX, p.ValueNode)
		a.testRR(x64RAX, x64RAX)
		skipVal = a.jccRel32(x64CondNE)
		gc := uint32(p.GroupCol)
		skipGrpN = a.emitGroupNullCheck(gc)
		a.loadDisp32(x64R9, x64RDI, offCols+gc*8)
		a.loadIdx8(x64RCX, x64R9, x64RSI)
		a.loadDisp32(x64RDX, x64RDI, offMaxGroups)
		a.cmpRR(x64RCX, x64RDX)
		skipGrpR = a.jccRel32(x64CondAE)
		a.loadNode(x64RAX, p.ValueNode)
		a.loadDisp32(x64R9, x64RDI, offGroupSums)
		a.loadIdx8(x64RDX, x64R9, x64RCX)
		a.addRR(x64RDX, x64RAX)
		a.storeIdx8(x64R9, x64RCX, x64RDX)
		if p.Sink == SinkGroupMinMaxSumCount {
			a.loadDisp32(x64R9, x64RDI, offGroupCounts)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.testRR(x64RDX, x64RDX)
			hasGI := a.jccRel32(x64CondNE)
			a.loadDisp32(x64R9, x64RDI, offGroupMins)
			a.storeIdx8(x64R9, x64RCX, x64RAX)
			a.loadDisp32(x64R9, x64RDI, offGroupMaxs)
			a.storeIdx8(x64R9, x64RCX, x64RAX)
			doneGM := a.jmpRel32()
			a.patchRel32(hasGI, len(a.b))
			a.loadDisp32(x64R9, x64RDI, offGroupMins)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.cmpRR(x64RAX, x64RDX)
			a.cmovCC(x64CondL, x64RDX, x64RAX)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.loadDisp32(x64R9, x64RDI, offGroupMaxs)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.cmpRR(x64RAX, x64RDX)
			a.cmovCC(x64CondG, x64RDX, x64RAX)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.patchRel32(doneGM, len(a.b))
		}
		a.loadDisp32(x64R9, x64RDI, offGroupCounts)
		a.loadIdx8(x64RDX, x64R9, x64RCX)
		a.addImm1(x64RDX)
		a.storeIdx8(x64R9, x64RCX, x64RDX)
		a.emitIncOutCount()
	}

	nextRow := len(a.b)
	for _, j := range earlyExitJumps {
		a.patchRel32(j, nextRow)
	}
	for _, j := range []int{skipA, skipB, skipVal, skipGrpN, skipGrpR} {
		if j >= 0 {
			a.patchRel32(j, nextRow)
		}
	}

	// Exact verifier-recognized 1x loop advance.
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)

	a.patchRel32(earlyRet, len(a.b))
	if usesVEX {
		a.vzeroupper()
	}
	a.emit(0xC3)

	return a.finalize(VerifyAMD64Code, "amd64-starjoin")
}

// EmitAMD64ALPAVX2 compiles a single-column zero-exception ALP float64 scan
// into a W^X-verified 4-wide AVX2 kernel (with runtime scalar fallback for NULL
// bitmaps, sparse exception bitmaps, and the 0..3-row tail, and mandatory
// VZEROUPPER before RET) for SinkSumF64, SinkMinMaxSumCountF64, and SinkCount.
// Returns ErrUnsupported on unsupported program shapes.
func (vp *VerifiedProgram) EmitAMD64ALPAVX2() ([]byte, error) {
	if vp == nil {
		return nil, ErrInvalidIR
	}
	p := &vp.Program
	if vp.ALPColMask == 0 || vp.UsedCol != vp.ALPColMask || bits.OnesCount32(vp.ALPColMask) != 1 {
		return nil, ErrUnsupported
	}
	if vp.UsesProbe || vp.ProbeSlotMask != 0 || vp.BloomSlotMask != 0 || vp.UsesBitset || vp.BitsetSlotMask != 0 {
		return nil, ErrUnsupported
	}
	if p.FilterNode >= 0 {
		return nil, ErrUnsupported
	}
	switch p.Sink {
	case SinkSumF64, SinkMinMaxSumCountF64, SinkCount:
	default:
		return nil, ErrUnsupported
	}
	if len(p.Nodes) == 0 {
		return nil, ErrUnsupported
	}
	for _, n := range p.Nodes {
		if n.Op != OpColRefALP {
			return nil, ErrUnsupported
		}
		if !isValidPackedWidth(n.Mask) {
			return nil, ErrInvalidIR
		}
	}
	targetIdx := 0
	if p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64 {
		if p.ValueNode < 0 || p.ValueNode >= len(p.Nodes) || p.Nodes[p.ValueNode].Op != OpColRefALP {
			return nil, ErrUnsupported
		}
		targetIdx = p.ValueNode
	}
	alpNode := p.Nodes[targetIdx]
	col := uint32(alpNode.Col)
	strictSeqSum := (p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64) && p.FloatMode != FloatFast
	useVecSum := (p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64) && !strictSeqSum

	var a x64Asm

	// Prologue: exit immediately when rowCount == 0.
	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI)

	// Runtime guards for 4-wide zero-exception, non-NULL AVX2 fast path.
	a.loadDisp32(x64R9, x64RDI, offColNulls+col*8)
	a.testRR(x64R9, x64R9)
	skipNull := a.jccRel32(x64CondNE)
	a.loadDisp32(x64R9, x64RDI, uint32(offALPExcBitmapPtr)+col*8)
	a.testRR(x64R9, x64R9)
	skipExc := a.jccRel32(x64CondNE)
	a.movImm64(x64R9, 3)
	a.cmpRR(x64R9, x64R8)
	skipSmall := a.jccRel32(x64CondGE)

	if useVecSum {
		a.vpxor(4, 4, 4) // YMM4 = 4-lane vector sum accumulator
	}

	// Hoist effective FOR base (CompressedBase[col] + Imm) once before main loop into YMM3.
	a.loadDisp32(x64RCX, x64RDI, uint32(offCompressedBase)+col*8)
	if alpNode.Imm != 0 {
		a.movImm64(x64RAX, alpNode.Imm)
		a.addRR(x64RCX, x64RAX)
	}
	a.vmovqFromGPR(3, x64RCX)
	a.vpbroadcastq(3, 3)

	mainHead := len(a.b)
	// Unpack 4 consecutive width-bit unsigned integers [RSI, RSI+3] into Spill[0..3].
	a.emitCompressedLoad4ToSpill(0, Node{
		Op:   OpColRefBitPacked,
		Col:  alpNode.Col,
		Mask: alpNode.Mask,
	})
	a.loadSpill4(0, 0)
	a.vpaddq(0, 0, 3)
	a.storeSpill4(0, 0, 1)

	// Convert 4 int64 lanes in Spill[0..3] to float64 bits in Spill[0..3].
	a.loadDisp32(x64R9, x64RDI, offSpill)
	for k := range 4 {
		off := uint32(k * 8)
		a.loadDisp32(x64RAX, x64R9, off)
		a.vpxor(0, 0, 0)
		a.vcvtsi2sd(0, 0, x64RAX)
		a.vmovqToGPR(x64RAX, 0)
		a.storeDisp32(x64R9, x64RAX, off)
	}

	// 4-wide AVX2 multiply by broadcast ALPScale[col].
	a.loadSpill4(0, 0)
	a.loadDisp32(x64RCX, x64RDI, uint32(offALPScale)+col*8)
	a.vmovqFromGPR(1, x64RCX)
	a.vbroadcastsd(1, 1)
	a.vmulpd(0, 0, 1)

	switch p.Sink {
	case SinkCount:
		a.loadDisp32(x64RAX, x64RDI, offOutCount)
		a.addImm8(x64RAX, 4)
		a.storeDisp32(x64RDI, x64RAX, offOutCount)
	case SinkSumF64:
		if strictSeqSum {
			a.storeSpill4(0, 0, 1)
			a.loadDisp32(x64RCX, x64RDI, offOutSum)
			a.vmovqFromGPR(0, x64RCX)
			a.loadDisp32(x64R9, x64RDI, offSpill)
			for k := range 4 {
				a.loadDisp32(x64RAX, x64R9, uint32(k*8))
				a.vmovqFromGPR(1, x64RAX)
				a.vaddsd(0, 0, 1)
			}
			a.vmovqToGPR(x64RCX, 0)
			a.storeDisp32(x64RDI, x64RCX, offOutSum)
		} else {
			a.vaddpd(4, 4, 0)
		}
		a.loadDisp32(x64RAX, x64RDI, offOutCount)
		a.addImm8(x64RAX, 4)
		a.storeDisp32(x64RDI, x64RAX, offOutCount)
	case SinkMinMaxSumCountF64:
		a.storeSpill4(0, 0, 1)
		if useVecSum {
			a.vaddpd(4, 4, 0)
		} else {
			a.loadDisp32(x64RCX, x64RDI, offOutSum)
			a.vmovqFromGPR(0, x64RCX)
			a.loadDisp32(x64R9, x64RDI, offSpill)
			for k := range 4 {
				a.loadDisp32(x64RAX, x64R9, uint32(k*8))
				a.vmovqFromGPR(1, x64RAX)
				a.vaddsd(0, 0, 1)
			}
			a.vmovqToGPR(x64RCX, 0)
			a.storeDisp32(x64RDI, x64RCX, offOutSum)
		}
		for k := range 4 {
			a.loadDisp32(x64R9, x64RDI, offSpill)
			a.loadDisp32(x64RAX, x64R9, uint32(k*8))
			a.vmovqFromGPR(1, x64RAX)
			a.emitF64Extremes()
		}
		a.loadDisp32(x64RAX, x64RDI, offOutCount)
		a.addImm8(x64RAX, 4)
		a.storeDisp32(x64RDI, x64RAX, offOutCount)
	}

	// Exact verifier-recognized 4x loop advance:
	// ADD RSI, 4; MOV R9, RSI; ADD R9, 3; CMP R9, R8; JL mainHead
	a.addImm8(x64RSI, 4)
	a.movRR(x64R9, x64RSI)
	a.addImm8(x64R9, 3)
	a.cmpRR(x64R9, x64R8)
	backMain := a.jccRel32(x64CondL)
	a.patchRel32(backMain, mainHead)

	if useVecSum {
		// Horizontal reduction of YMM4 into args.OutSum.
		a.vextractf128(1, 4, 1)
		a.vaddpd(4, 4, 1)
		a.vpunpckhqdq128(1, 4, 4)
		a.vaddsd(4, 4, 1)
		a.loadDisp32(x64RCX, x64RDI, offOutSum)
		a.vmovqFromGPR(1, x64RCX)
		a.vaddsd(1, 1, 4)
		a.vmovqToGPR(x64RCX, 1)
		a.storeDisp32(x64RDI, x64RCX, offOutSum)
	}

	tailCheck := len(a.b)
	a.patchRel32(skipNull, tailCheck)
	a.patchRel32(skipExc, tailCheck)
	a.patchRel32(skipSmall, tailCheck)

	// 1x scalar tail loop handles NULLs, sparse exceptions, and remaining 0..3 rows.
	a.cmpRR(x64RSI, x64R8)
	skipTail := a.jccRel32(x64CondGE)

	tailHead := len(a.b)
	a.xorRR(x64R10, x64R10)
	a.xorRR(x64R11, x64R11)
	if _, err := a.emitStarJoinOrALPNode(targetIdx, alpNode, nil); err != nil {
		return nil, err
	}
	skipVal := -1
	switch p.Sink {
	case SinkCount:
		a.emitIncOutCount()
	case SinkSumF64, SinkMinMaxSumCountF64:
		a.getNull(x64RAX, targetIdx)
		a.testRR(x64RAX, x64RAX)
		skipVal = a.jccRel32(x64CondNE)
		a.loadNode(x64RAX, targetIdx)
		a.loadDisp32(x64RCX, x64RDI, offOutSum)
		a.vmovqFromGPR(0, x64RCX)
		a.vmovqFromGPR(1, x64RAX)
		a.vaddsd(0, 0, 1)
		a.vmovqToGPR(x64RCX, 0)
		a.storeDisp32(x64RDI, x64RCX, offOutSum)
		if p.Sink == SinkMinMaxSumCountF64 {
			a.emitF64Extremes()
		}
		a.emitIncOutCount()
	}
	if skipVal >= 0 {
		a.patchRel32(skipVal, len(a.b))
	}
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	backTail := a.jccRel32(x64CondL)
	a.patchRel32(backTail, tailHead)

	a.patchRel32(skipTail, len(a.b))
	a.patchRel32(earlyRet, len(a.b))
	a.vzeroupper()
	a.emit(0xC3)

	return a.finalize(VerifyAMD64Code, "amd64-alp-avx2")
}
