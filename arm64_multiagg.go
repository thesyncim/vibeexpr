package exprjit

func (vp *VerifiedProgram) hasNullSynthesizingOp() bool {
	for i := range vp.Program.Nodes {
		switch vp.Program.Nodes[i].Op {
		case OpNullIf, OpHashProbeI64, OpHashProbeSlotI64:
			return true
		}
	}
	return false
}

// EmitARM64MultiAgg emits a verified fused single-pass SinkMultiAgg ARM64
// kernel supporting all AggOps (AggCount, AggSumI64, AggMinI64, AggMaxI64,
// AggSumF64, AggMinF64, AggMaxF64) across nullable and non-null paths.
// Returns (words, raw, noNullRaw, err).
func (vp *VerifiedProgram) EmitARM64MultiAgg() ([]uint32, []byte, []byte, error) {
	if vp == nil || vp.Program.Sink != SinkMultiAgg || len(vp.Program.Aggs) == 0 || len(vp.Program.Aggs) > MaxAggs {
		return nil, nil, nil, ErrInvalidIR
	}
	words, raw, err := vp.emitARM64MultiAggVariant(true)
	if err != nil {
		return nil, nil, nil, err
	}
	var noNullRaw []byte
	if hostHasASIMD() {
		if _, neonRaw, nerr := vp.emitARM64MultiAggNEON(); nerr == nil {
			noNullRaw = neonRaw
		}
	}
	if noNullRaw == nil && !vp.hasNullSynthesizingOp() {
		if _, nnRaw, nerr := vp.emitARM64MultiAggVariant(false); nerr == nil {
			noNullRaw = nnRaw
		}
	}
	return words, raw, noNullRaw, nil
}

// isNEONMultiAggEligible reports whether vp can run on the 24-reg ARM64 NEON
// fused single-pass multi-aggregate kernel with dynamic agg-register packing
// (len(nodes) + activeAggRegs <= 22, reserving vScr and vCnt).
func (vp *VerifiedProgram) isNEONMultiAggEligible() bool {
	if vp == nil || vp.Program.Sink != SinkMultiAgg || vp.UsesF64 || vp.CompressedColMask != 0 {
		return false
	}
	p := &vp.Program
	if len(p.Aggs) == 0 || len(p.Aggs) > MaxAggs {
		return false
	}
	activeAggs := 0
	for _, agg := range p.Aggs {
		switch agg.Op {
		case AggCount:
			if agg.ValueNode != -1 && int(agg.ValueNode) >= len(p.Nodes) {
				return false
			}
		case AggSumI64, AggMinI64, AggMaxI64:
			activeAggs++
		default:
			return false
		}
	}
	if len(p.Nodes)+activeAggs > 22 {
		return false
	}
	for _, n := range p.Nodes {
		switch n.Op {
		case OpColRef, OpConstI64, OpParamI64,
			OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor,
			OpNeg, OpAbs, OpEq, OpNe, OpLt, OpLe, OpGt, OpGe,
			OpAnd, OpOr, OpNot, OpSelect, OpBetween:
		case OpShl, OpShr:
			if n.B < 0 || int(n.B) >= len(p.Nodes) || p.Nodes[n.B].Op != OpConstI64 {
				return false
			}
		default:
			return false
		}
	}
	extraRegs := vp.multiAggNEONExtraRegs()
	return len(p.Nodes)+activeAggs+extraRegs <= 30
}

// multiAggNEONExtraRegs counts extra vector registers (beyond node regs, agg
// accumulators, vScr, and vCnt) needed for OpMul scratch and hoisted UZP parts.
func (vp *VerifiedProgram) multiAggNEONExtraRegs() int {
	nodes := vp.Program.Nodes
	needScr := 0
	var seen [MaxOps]bool
	extra := 0
	for _, n := range nodes {
		if n.Op != OpMul {
			continue
		}
		aB := nodes[n.A].Op == OpConstI64 || nodes[n.A].Op == OpParamI64
		bB := nodes[n.B].Op == OpConstI64 || nodes[n.B].Op == OpParamI64
		if aB != bB {
			cIdx := n.B
			if aB {
				cIdx = n.A
			}
			if !seen[cIdx] {
				seen[cIdx] = true
				extra++
				hiZero := nodes[cIdx].Op == OpConstI64 && uint64(nodes[cIdx].Imm) <= 0xFFFFFFFF
				if !hiZero {
					extra++
				}
			}
			if needScr < 1 {
				needScr = 1 // vScr is t0; need 1 more (t1)
			}
		} else {
			if needScr < 2 {
				needScr = 2 // vScr is t0; need 2 more (t1, t2)
			}
		}
	}
	return extra + needScr
}

func (vp *VerifiedProgram) emitARM64MultiAggNEON() ([]uint32, []byte, error) {
	if !vp.isNEONMultiAggEligible() {
		return nil, nil, ErrUnsupported
	}
	p := &vp.Program
	nodes := p.Nodes
	var a a64Asm

	// Dynamic register layout within a64VecPool[0..23]:
	//   [0 .. len(nodes)-1] = DAG value registers (one per node)
	//   [len(nodes) ..]     = primary per-agg accumulators, plus optional dual accumulators
	//                         when len(nodes) + 2*activeAggs <= 22 (4-row unrolled loop),
	//                         plus optional vCnt2 if room remains.
	//   [22] = V30 (vScr: masked add / min / max scratch)
	//   [23] = V31 (vCnt: shared matched-row vector count, negated lanes)
	nodeVReg := func(idx int) uint32 {
		return a64VecPool[idx]
	}
	const (
		vScr    uint32 = 30
		vCnt    uint32 = 31
		rAggPtr uint32 = 8
		rOutCnt uint32 = 9
	)
	activeAggs := 0
	for _, agg := range p.Aggs {
		if agg.Op != AggCount {
			activeAggs++
		}
	}
	extraRegs := vp.multiAggNEONExtraRegs()
	dual := len(nodes)+2*activeAggs+extraRegs <= 30
	var vAgg1 [MaxAggs]uint32
	var vAgg2 [MaxAggs]uint32
	nextPool := len(nodes)
	for ai, agg := range p.Aggs {
		if agg.Op == AggCount {
			continue
		}
		vAgg1[ai] = a64VecPool[nextPool]
		nextPool++
	}
	if dual {
		for ai, agg := range p.Aggs {
			if agg.Op == AggCount {
				continue
			}
			vAgg2[ai] = a64VecPool[nextPool]
			nextPool++
		}
	}
	// Allocate OpMul scratch (t1, optional t2; vScr serves as t0) and hoisted UZP1/UZP2 parts.
	var mulScr1, mulScr2 uint32
	var mulConstLo [MaxOps]int8
	var mulConstHi [MaxOps]int8
	var mulConstHiZero [MaxOps]bool
	for i := range mulConstLo {
		mulConstLo[i] = -1
		mulConstHi[i] = -1
	}
	needMulScr := 0
	for _, n := range nodes {
		if n.Op != OpMul {
			continue
		}
		aB := nodes[n.A].Op == OpConstI64 || nodes[n.A].Op == OpParamI64
		bB := nodes[n.B].Op == OpConstI64 || nodes[n.B].Op == OpParamI64
		if aB != bB {
			cIdx := n.B
			if aB {
				cIdx = n.A
			}
			if mulConstLo[cIdx] < 0 {
				mulConstLo[cIdx] = int8(a64VecPool[nextPool])
				nextPool++
				hiZero := nodes[cIdx].Op == OpConstI64 && uint64(nodes[cIdx].Imm) <= 0xFFFFFFFF
				mulConstHiZero[cIdx] = hiZero
				if !hiZero {
					mulConstHi[cIdx] = int8(a64VecPool[nextPool])
					nextPool++
				}
			}
			if needMulScr < 1 {
				needMulScr = 1
			}
		} else {
			if needMulScr < 2 {
				needMulScr = 2
			}
		}
	}
	if needMulScr >= 1 {
		mulScr1 = a64VecPool[nextPool]
		nextPool++
	}
	if needMulScr >= 2 {
		mulScr2 = a64VecPool[nextPool]
		nextPool++
	}
	vCnt2 := int8(-1)
	if dual && p.FilterNode >= 0 && nextPool < 30 {
		vCnt2 = int8(a64VecPool[nextPool])
		nextPool++
	}

	// Dynamic GPR hoisting: hoist up to 8 active columns into X8..X15.
	var usedCols [MaxCols]bool
	for _, n := range nodes {
		if n.Op == OpColRef {
			usedCols[n.Col] = true
		}
	}
	var colReg [MaxCols]int8
	for c := range colReg {
		colReg[c] = -1
	}
	nextColGPR := 0
	for c := range p.NumCols {
		if usedCols[c] && nextColGPR < len(a64ColGPRPool) {
			colReg[c] = int8(a64ColGPRPool[nextColGPR])
			nextColGPR++
		}
	}

	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.movZ(a64Row, 0, 0)

	// Skip vector loop if fewer than minVecRows (4 for dual-acc unroll, 2 otherwise).
	minVecRows := uint32(2)
	if dual {
		minVecRows = 4
	}
	a.cmpImm(a64Count, minVecRows)
	skipVec := a.pos()
	a.bCond(a64CondLT, 0)

	// Load hoisted column base pointers into X8..X15.
	for c := range p.NumCols {
		if colReg[c] >= 0 {
			a.ldrOff(uint32(colReg[c]), a64Args, offCols+uint32(c)*8)
		}
	}
	// Hoist constant & runtime parameter broadcasts outside loop.
	for i, n := range nodes {
		vd := nodeVReg(i)
		switch n.Op {
		case OpConstI64:
			a.loadImm64(a64TmpA, n.Imm)
			a.dup2D(vd, a64TmpA)
		case OpParamI64:
			a.ldrOff(a64TmpA, a64Args, offParams+uint32(n.Imm)*8)
			a.dup2D(vd, a64TmpA)
		}
		if mulConstLo[i] >= 0 {
			a.neonUzp14S(uint32(mulConstLo[i]), vd, vd)
		}
		if mulConstHi[i] >= 0 {
			a.neonUzp24S(uint32(mulConstHi[i]), vd, vd)
		}
	}

	// Initialize shared count and per-agg accumulators.
	a.neonEor16B(vCnt, vCnt, vCnt)
	if vCnt2 >= 0 {
		a.neonEor16B(uint32(vCnt2), uint32(vCnt2), uint32(vCnt2))
	}
	initAgg := func(va uint32, op AggOp) {
		switch op {
		case AggSumI64:
			a.neonEor16B(va, va, va)
		case AggMinI64:
			a.loadImm64(a64TmpA, int64(0x7FFFFFFFFFFFFFFF))
			a.dup2D(va, a64TmpA)
		case AggMaxI64:
			a.loadImm64(a64TmpA, -1<<63)
			a.dup2D(va, a64TmpA)
		}
	}
	for ai, agg := range p.Aggs {
		if agg.Op == AggCount {
			continue
		}
		initAgg(vAgg1[ai], agg.Op)
		if dual {
			initAgg(vAgg2[ai], agg.Op)
		}
	}

	emitPair := func(rowOff uint32, useSecond bool) {
		for i, n := range nodes {
			vd := nodeVReg(i)
			switch n.Op {
			case OpConstI64, OpParamI64:
				// Already hoisted outside loop.
			case OpColRef:
				if r := colReg[n.Col]; r >= 0 {
					a.addLSL(a64TmpA, uint32(r), a64Row, 3)
				} else {
					a.ldrOff(a64TmpA, a64Args, offCols+uint32(n.Col)*8)
					a.addLSL(a64TmpA, a64TmpA, a64Row, 3)
				}
				a.ldrQOff(vd, a64TmpA, rowOff*8)
			case OpAdd:
				a.neonAdd2D(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
			case OpSub:
				a.neonSub2D(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
			case OpMul:
				aB := nodes[n.A].Op == OpConstI64 || nodes[n.A].Op == OpParamI64
				bB := nodes[n.B].Op == OpConstI64 || nodes[n.B].Op == OpParamI64
				if aB != bB {
					cIdx, vIdx := n.B, n.A
					if aB {
						cIdx, vIdx = n.A, n.B
					}
					var bHi uint32
					if mulConstHi[cIdx] >= 0 {
						bHi = uint32(mulConstHi[cIdx])
					}
					a.emitNEONMulByParts2D(vd, nodeVReg(int(vIdx)), uint32(mulConstLo[cIdx]), bHi, mulConstHiZero[cIdx], vScr, mulScr1)
				} else {
					a.emitNEONMul2D(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)), vScr, mulScr1, mulScr2)
				}
			case OpBitAnd, OpAnd:
				a.neonAnd16B(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
			case OpBitOr, OpOr:
				a.neonOrr16B(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
			case OpBitXor:
				a.neonEor16B(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
			case OpShl, OpShr:
				va := nodeVReg(int(n.A))
				sh := uint32(uint64(nodes[n.B].Imm) & 63)
				if sh == 0 {
					if vd != va {
						a.neonOrr16B(vd, va, va)
					}
				} else if n.Op == OpShl {
					a.neonShl2DImm(vd, va, sh)
				} else {
					a.neonSshr2DImm(vd, va, sh)
				}
			case OpNeg:
				a.neonNeg2D(vd, nodeVReg(int(n.A)))
			case OpAbs:
				a.neonAbs2D(vd, nodeVReg(int(n.A)))
			case OpNot:
				a.neonNot16B(vd, nodeVReg(int(n.A)))
			case OpEq:
				a.neonCmeq2D(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
			case OpNe:
				a.neonCmeq2D(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
				a.neonNot16B(vd, vd)
			case OpGt:
				a.neonCmgt2D(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
			case OpLt:
				a.neonCmgt2D(vd, nodeVReg(int(n.B)), nodeVReg(int(n.A)))
			case OpGe:
				a.neonCmge2D(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
			case OpLe:
				a.neonCmge2D(vd, nodeVReg(int(n.B)), nodeVReg(int(n.A)))
			case OpSelect:
				a.neonOrr16B(vd, nodeVReg(int(n.A)), nodeVReg(int(n.A)))
				a.neonBsl16B(vd, nodeVReg(int(n.B)), nodeVReg(int(n.C)))
			case OpBetween:
				va := nodeVReg(int(n.A))
				vb := nodeVReg(int(n.B))
				vc := nodeVReg(int(n.C))
				a.neonCmge2D(vScr, vc, va)
				a.neonCmge2D(vd, va, vb)
				a.neonAnd16B(vd, vd, vScr)
			}
		}

		curCnt := vCnt
		if useSecond && vCnt2 >= 0 {
			curCnt = uint32(vCnt2)
		}
		if p.FilterNode >= 0 {
			vf := nodeVReg(p.FilterNode)
			a.neonSub2D(curCnt, curCnt, vf)
			for ai, agg := range p.Aggs {
				if agg.Op == AggCount {
					continue
				}
				va := vAgg1[ai]
				if useSecond {
					va = vAgg2[ai]
				}
				vv := nodeVReg(int(agg.ValueNode))
				switch agg.Op {
				case AggSumI64:
					a.neonAnd16B(vScr, vf, vv)
					a.neonAdd2D(va, va, vScr)
				case AggMinI64:
					a.neonCmgt2D(vScr, va, vv)
					a.neonAnd16B(vScr, vScr, vf)
					a.neonBsl16B(vScr, vv, va)
					a.neonOrr16B(va, vScr, vScr)
				case AggMaxI64:
					a.neonCmgt2D(vScr, vv, va)
					a.neonAnd16B(vScr, vScr, vf)
					a.neonBsl16B(vScr, vv, va)
					a.neonOrr16B(va, vScr, vScr)
				}
			}
		} else {
			for ai, agg := range p.Aggs {
				if agg.Op == AggCount {
					continue
				}
				va := vAgg1[ai]
				if useSecond {
					va = vAgg2[ai]
				}
				vv := nodeVReg(int(agg.ValueNode))
				switch agg.Op {
				case AggSumI64:
					a.neonAdd2D(va, va, vv)
				case AggMinI64:
					a.neonCmgt2D(vScr, va, vv)
					a.neonBsl16B(vScr, vv, va)
					a.neonOrr16B(va, vScr, vScr)
				case AggMaxI64:
					a.neonCmgt2D(vScr, vv, va)
					a.neonBsl16B(vScr, vv, va)
					a.neonOrr16B(va, vScr, vScr)
				}
			}
		}
	}

	// Main vector loop: 4-row unrolled dual-acc when register budget permits, else 2-row.
	vecHead := a.pos()
	if dual {
		hasHoistedCol := false
		for c := range p.NumCols {
			if colReg[c] >= 0 {
				hasHoistedCol = true
				break
			}
		}
		if hasHoistedCol {
			a.addImm(a64TmpA, a64Row, neonPrefetchRows)
			a.cmp(a64TmpA, a64Count)
			skipPF := a.pos()
			a.bCond(a64CondGE, 0)
			for c := range p.NumCols {
				if colReg[c] >= 0 {
					a.prfmL1KeepIdx(uint32(colReg[c]), a64TmpA)
				}
			}
			a.patchBCond(skipPF, a64CondGE, a.pos())
		}
	}
	emitPair(0, false)
	if dual {
		emitPair(2, true)
		a.addImm(a64Row, a64Row, 4)
		a.addImm(a64TmpA, a64Row, 3)
	} else {
		a.addImm(a64Row, a64Row, 2)
		a.addImm(a64TmpA, a64Row, 1)
	}
	a.cmp(a64TmpA, a64Count)
	a.bCond(a64CondLT, vecHead-a.pos())

	// Merge dual accumulators before horizontal flush.
	if dual {
		if vCnt2 >= 0 {
			a.neonAdd2D(vCnt, vCnt, uint32(vCnt2))
		}
		for ai, agg := range p.Aggs {
			if agg.Op == AggCount {
				continue
			}
			va1, va2 := vAgg1[ai], vAgg2[ai]
			switch agg.Op {
			case AggSumI64:
				a.neonAdd2D(va1, va1, va2)
			case AggMinI64:
				a.neonCmgt2D(vScr, va1, va2)
				a.neonBsl16B(vScr, va2, va1)
				a.neonOrr16B(va1, vScr, vScr)
			case AggMaxI64:
				a.neonCmgt2D(vScr, va2, va1)
				a.neonBsl16B(vScr, va2, va1)
				a.neonOrr16B(va1, vScr, vScr)
			}
		}
	}

	// Horizontal flush into args.MultiAggOutPtr and args.OutCount.
	if p.FilterNode >= 0 {
		a.umovD(a64TmpA, vCnt, 0)
		a.umovD(a64TmpB, vCnt, 1)
		a.add(a64TmpA, a64TmpA, a64TmpB) // matched rows in vec loop
	} else {
		a.orr(a64TmpA, a64XZR, a64Row)
	}
	noVecMatch := a.pos()
	a.cbz(a64TmpA, 0)

	// Load args.MultiAggOutPtr (X8) and update OutCount (X9).
	a.ldrOff(rAggPtr, a64Args, offMultiAggOutPtr)
	a.ldrOff(rOutCnt, a64Args, offOutCount)
	a.add(rOutCnt, rOutCnt, a64TmpA)
	a.strOff(rOutCnt, a64Args, offOutCount)

	// Keep matched rows in X10 (safe: we are past the vector loop).
	const rMatched uint32 = 10
	a.orr(rMatched, a64XZR, a64TmpA)
	for ai, agg := range p.Aggs {
		valOff := uint32(ai * 16)
		cntOff := valOff + 8
		va := vAgg1[ai]
		switch agg.Op {
		case AggCount:
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			a.add(a64TmpB, a64TmpB, rMatched)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpB, a64TmpC, cntOff)
		case AggSumI64:
			a.umovD(a64TmpA, va, 0)
			a.umovD(a64TmpB, va, 1)
			a.add(a64TmpA, a64TmpA, a64TmpB)
			a.ldrOff(a64TmpB, rAggPtr, valOff)
			a.add(a64TmpB, a64TmpB, a64TmpA)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpB, a64TmpC, valOff)
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			a.add(a64TmpB, a64TmpB, rMatched)
			a.strOff(a64TmpB, a64TmpC, cntOff)
		case AggMinI64, AggMaxI64:
			cond := a64CondLT
			if agg.Op == AggMaxI64 {
				cond = a64CondGT
			}
			a.umovD(a64TmpA, va, 0)
			a.umovD(a64TmpB, va, 1)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, cond) // vector lane min/max in X3
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			isInit := a.pos()
			a.cbnz(a64TmpB, 0)
			// First non-empty batch initializes Val and sets Count = matched.
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpA, a64TmpC, valOff)
			a.strOff(rMatched, a64TmpC, cntOff)
			doneMM := a.pos()
			a.b(0)
			a.patchCBNZ(isInit, a64TmpB, a.pos())
			a.add(a64TmpB, a64TmpB, rMatched)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpB, a64TmpC, cntOff)
			a.ldrOff(a64TmpB, rAggPtr, valOff)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpB, a64TmpA, a64TmpB, cond)
			a.strOff(a64TmpB, a64TmpC, valOff)
			a.patchB(doneMM, a.pos())
		}
	}

	tailCheck := a.pos()
	a.patchCBZ(noVecMatch, a64TmpA, tailCheck)
	a.patchBCond(skipVec, a64CondLT, tailCheck)

	a.cmp(a64Row, a64Count)
	skipTail := a.pos()
	a.bCond(a64CondGE, 0)

	// Scalar tail (0..3 trailing rows for dual-acc, 0..1 otherwise).
	a.ldrOff(rAggPtr, a64Args, offMultiAggOutPtr)
	a.ldrOff(rOutCnt, a64Args, offOutCount)
	a.movZ(a64NullLo, 0, 0)
	a.movZ(a64NullHi, 0, 0)
	tailHead := a.pos()
	for i, n := range p.Nodes {
		if err := a.spillEmitNode(i, n, false); err != nil {
			return nil, nil, err
		}
	}
	skipFilt := -1
	if p.FilterNode >= 0 {
		a.spillLoadNode(a64TmpA, p.FilterNode)
		skipFilt = a.pos()
		a.cbz(a64TmpA, 0)
	}
	for ai, agg := range p.Aggs {
		valOff := uint32(ai * 16)
		cntOff := valOff + 8
		switch agg.Op {
		case AggCount:
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			a.addImm(a64TmpB, a64TmpB, 1)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpB, a64TmpC, cntOff)
		case AggSumI64:
			a.spillLoadNode(a64TmpA, int(agg.ValueNode))
			a.ldrOff(a64TmpB, rAggPtr, valOff)
			a.add(a64TmpB, a64TmpB, a64TmpA)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpB, a64TmpC, valOff)
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			a.addImm(a64TmpB, a64TmpB, 1)
			a.strOff(a64TmpB, a64TmpC, cntOff)
		case AggMinI64, AggMaxI64:
			a.spillLoadNode(a64TmpA, int(agg.ValueNode))
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			hasInit := a.pos()
			a.cbnz(a64TmpB, 0)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpA, a64TmpC, valOff)
			a.movZ(a64TmpB, 1, 0)
			a.strOff(a64TmpB, a64TmpC, cntOff)
			doneMM := a.pos()
			a.b(0)
			a.patchCBNZ(hasInit, a64TmpB, a.pos())
			a.addImm(a64TmpB, a64TmpB, 1)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpB, a64TmpC, cntOff)
			a.ldrOff(a64TmpB, rAggPtr, valOff)
			a.cmp(a64TmpA, a64TmpB)
			cond := a64CondLT
			if agg.Op == AggMaxI64 {
				cond = a64CondGT
			}
			a.csel(a64TmpB, a64TmpA, a64TmpB, cond)
			a.strOff(a64TmpB, a64TmpC, valOff)
			a.patchB(doneMM, a.pos())
		}
	}
	a.addImm(rOutCnt, rOutCnt, 1)
	if skipFilt >= 0 {
		a.patchCBZ(skipFilt, a64TmpA, a.pos())
	}
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, tailHead-a.pos())
	a.strOff(rOutCnt, a64Args, offOutCount)

	endPos := a.pos()
	a.patchBCond(skipTail, a64CondGE, endPos)
	a.patchCBZ(earlyRet, a64Count, endPos)
	a.emit(a64RET)
	return a.finalize(VerifyARM64Code, "multiagg-neon")
}

// filterReachableMask returns a bit-array marking all DAG nodes reachable from
// p.FilterNode (including p.FilterNode itself).
func filterReachableMask(p *Program) ([MaxOps]bool, bool) {
	var inFilt [MaxOps]bool
	if p == nil || p.FilterNode < 0 || p.FilterNode >= len(p.Nodes) {
		return inFilt, false
	}
	var stack [MaxOps]int
	sp := 0
	stack[sp] = p.FilterNode
	sp++
	inFilt[p.FilterNode] = true
	for sp > 0 {
		sp--
		idx := stack[sp]
		n := &p.Nodes[idx]
		arity := opMeta[n.Op].Arity
		if arity >= 1 && n.A >= 0 && int(n.A) < len(p.Nodes) && !inFilt[n.A] {
			inFilt[n.A] = true
			stack[sp] = int(n.A)
			sp++
		}
		if arity >= 2 && n.B >= 0 && int(n.B) < len(p.Nodes) && !inFilt[n.B] {
			inFilt[n.B] = true
			stack[sp] = int(n.B)
			sp++
		}
		if arity >= 3 && n.C >= 0 && int(n.C) < len(p.Nodes) && !inFilt[n.C] {
			inFilt[n.C] = true
			stack[sp] = int(n.C)
			sp++
		}
	}
	return inFilt, true
}

func (vp *VerifiedProgram) emitARM64MultiAggVariant(checkNulls bool) ([]uint32, []byte, error) {
	p := &vp.Program
	var a a64Asm

	const (
		rAggPtr uint32 = 8 // hoisted args.MultiAggOutPtr (never clobbered by spillEmitNode)
		rOutCnt uint32 = 9 // hoisted args.OutCount (flushed once in epilogue)
	)

	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.ldrOff(rAggPtr, a64Args, offMultiAggOutPtr)
	a.ldrOff(rOutCnt, a64Args, offOutCount)
	a.movZ(a64Row, 0, 0)
	if !checkNulls {
		a.movZ(a64NullLo, 0, 0)
		a.movZ(a64NullHi, 0, 0)
	}

	inFilt, hasFilt := filterReachableMask(p)

	loopHead := a.pos()
	if checkNulls {
		a.movZ(a64NullLo, 0, 0)
		a.movZ(a64NullHi, 0, 0)
	}

	skipFiltNull, skipFiltFalse := -1, -1
	if hasFilt {
		for i, n := range p.Nodes {
			if !inFilt[i] {
				continue
			}
			if err := a.spillEmitNode(i, n, checkNulls); err != nil {
				return nil, nil, err
			}
		}
		if checkNulls {
			a.getNull(a64TmpA, p.FilterNode)
			skipFiltNull = a.pos()
			a.cbnz(a64TmpA, 0)
		}
		a.spillLoadNode(a64TmpA, p.FilterNode)
		skipFiltFalse = a.pos()
		a.cbz(a64TmpA, 0)
		for i, n := range p.Nodes {
			if inFilt[i] {
				continue
			}
			if err := a.spillEmitNode(i, n, checkNulls); err != nil {
				return nil, nil, err
			}
		}
	} else {
		for i, n := range p.Nodes {
			if err := a.spillEmitNode(i, n, checkNulls); err != nil {
				return nil, nil, err
			}
		}
	}

	for ai, agg := range p.Aggs {
		valOff := uint32(ai * 16)
		cntOff := valOff + 8
		skipValNull := -1
		if checkNulls && agg.ValueNode >= 0 {
			a.getNull(a64TmpA, int(agg.ValueNode))
			skipValNull = a.pos()
			a.cbnz(a64TmpA, 0)
		}
		switch agg.Op {
		case AggCount:
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			a.addImm(a64TmpB, a64TmpB, 1)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpB, a64TmpC, cntOff)
		case AggSumI64:
			a.spillLoadNode(a64TmpA, int(agg.ValueNode))
			a.ldrOff(a64TmpB, rAggPtr, valOff)
			a.add(a64TmpB, a64TmpB, a64TmpA)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpB, a64TmpC, valOff)
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			a.addImm(a64TmpB, a64TmpB, 1)
			a.strOff(a64TmpB, a64TmpC, cntOff)
		case AggMinI64, AggMaxI64:
			a.spillLoadNode(a64TmpA, int(agg.ValueNode))
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			hasInit := a.pos()
			a.cbnz(a64TmpB, 0)
			// First non-null value initializes slot.Val and sets slot.Count = 1.
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpA, a64TmpC, valOff)
			a.movZ(a64TmpB, 1, 0)
			a.strOff(a64TmpB, a64TmpC, cntOff)
			doneMM := a.pos()
			a.b(0)
			a.patchCBNZ(hasInit, a64TmpB, a.pos())
			a.addImm(a64TmpB, a64TmpB, 1)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpB, a64TmpC, cntOff)
			a.ldrOff(a64TmpB, rAggPtr, valOff)
			a.cmp(a64TmpA, a64TmpB)
			cond := a64CondLT
			if agg.Op == AggMaxI64 {
				cond = a64CondGT
			}
			a.csel(a64TmpB, a64TmpA, a64TmpB, cond)
			a.strOff(a64TmpB, a64TmpC, valOff)
			a.patchB(doneMM, a.pos())
		case AggSumF64:
			a.spillLoadNode(a64TmpA, int(agg.ValueNode))
			a.ldrOff(a64TmpB, rAggPtr, valOff)
			a.fmovXtoD(0, a64TmpB)
			a.fmovXtoD(1, a64TmpA)
			a.faddD(0, 0, 1)
			a.fmovDtoX(a64TmpB, 0)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpB, a64TmpC, valOff)
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			a.addImm(a64TmpB, a64TmpB, 1)
			a.strOff(a64TmpB, a64TmpC, cntOff)
		case AggMinF64, AggMaxF64:
			a.spillLoadNode(a64TmpA, int(agg.ValueNode))
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			hasInit := a.pos()
			a.cbnz(a64TmpB, 0)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpA, a64TmpC, valOff)
			a.movZ(a64TmpB, 1, 0)
			a.strOff(a64TmpB, a64TmpC, cntOff)
			doneMM := a.pos()
			a.b(0)
			a.patchCBNZ(hasInit, a64TmpB, a.pos())
			a.addImm(a64TmpB, a64TmpB, 1)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpB, a64TmpC, cntOff)
			a.ldrOff(a64TmpB, rAggPtr, valOff)
			a.fmovXtoD(0, a64TmpB)
			a.fmovXtoD(1, a64TmpA)
			a.fcmpD(1, 0)
			// MI is strictly < (FALSE on NaN); GT is strictly > (FALSE on NaN).
			cond := a64CondMI
			if agg.Op == AggMaxF64 {
				cond = a64CondGT
			}
			a.csel(a64TmpB, a64TmpA, a64TmpB, cond)
			a.strOff(a64TmpB, a64TmpC, valOff)
			a.patchB(doneMM, a.pos())
		default:
			return nil, nil, ErrInvalidIR
		}
		if skipValNull >= 0 {
			a.patchCBNZ(skipValNull, a64TmpA, a.pos())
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

	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, loopHead-a.pos())

	a.strOff(rOutCnt, a64Args, offOutCount)
	a.patchCBZ(earlyRet, a64Count, a.pos())
	a.emit(a64RET)

	label := "multiagg"
	if !checkNulls {
		label = "multiagg-nonull"
	}
	return a.finalize(VerifyARM64Code, label)
}
