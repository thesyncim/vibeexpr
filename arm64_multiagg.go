package exprjit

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
	hasNullIf := false
	for i := range vp.Program.Nodes {
		if vp.Program.Nodes[i].Op == OpNullIf {
			hasNullIf = true
			break
		}
	}
	var noNullRaw []byte
	if _, neonRaw, nerr := vp.emitARM64MultiAggNEON(); nerr == nil {
		noNullRaw = neonRaw
	} else if !hasNullIf {
		if _, nnRaw, nerr := vp.emitARM64MultiAggVariant(false); nerr == nil {
			noNullRaw = nnRaw
		}
	}
	return words, raw, noNullRaw, nil
}

// isNEONMultiAggEligible reports whether vp can run on the 24-reg ARM64 NEON
// fused single-pass multi-aggregate kernel (14 DAG regs + vScr + vCnt + 8 agg accumulators).
func (vp *VerifiedProgram) isNEONMultiAggEligible() bool {
	if vp == nil || vp.Program.Sink != SinkMultiAgg || vp.UsesF64 {
		return false
	}
	p := &vp.Program
	if len(p.Aggs) == 0 || len(p.Aggs) > 8 || len(p.Nodes) > 14 || p.NumCols > 8 {
		return false
	}
	for _, agg := range p.Aggs {
		switch agg.Op {
		case AggCount:
			if agg.ValueNode != -1 && int(agg.ValueNode) >= len(p.Nodes) {
				return false
			}
		case AggSumI64, AggMinI64, AggMaxI64:
		default:
			return false
		}
	}
	for _, n := range p.Nodes {
		switch n.Op {
		case OpColRef, OpConstI64, OpParamI64,
			OpAdd, OpSub, OpBitAnd, OpBitOr, OpBitXor,
			OpNeg, OpAbs, OpEq, OpNe, OpLt, OpLe, OpGt, OpGe,
			OpAnd, OpOr, OpNot, OpSelect, OpBetween:
		default:
			return false
		}
	}
	return true
}

func (vp *VerifiedProgram) emitARM64MultiAggNEON() ([]uint32, []byte, error) {
	if !vp.isNEONMultiAggEligible() {
		return nil, nil, ErrUnsupported
	}
	p := &vp.Program
	nodes := p.Nodes
	var a a64Asm

	// Register layout:
	//   V0..V7, V16..V21 = 14 DAG value registers (one per node)
	//   V22 = vScr (masked add / min / max scratch)
	//   V23 = vCnt (shared matched-row vector count, negated lanes)
	//   V24..V31 = per-aggregate vector accumulators (up to MaxAggs=8)
	//   X8..X15 = column base pointers for cols 0..NumCols-1
	nodeVReg := func(idx int) uint32 {
		if idx < 8 {
			return uint32(idx)
		}
		return uint32(16 + (idx - 8))
	}
	const (
		vScr    uint32 = 22
		vCnt    uint32 = 23
		vAgg0   uint32 = 24
		vTmpB   uint32 = 21 // only used after DAG loop if len(nodes) <= 13; otherwise scalar spill handles constants
		rAggPtr uint32 = 8
		rOutCnt uint32 = 9
	)

	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.movZ(a64Row, 0, 0)

	// Skip vector loop if fewer than 2 rows.
	a.cmpImm(a64Count, 2)
	skipVec := a.pos()
	a.bCond(a64CondLT, 0)

	// Load column base pointers into X8..X(8+NumCols-1).
	for c := range p.NumCols {
		a.ldrOff(uint32(8+c), a64Args, offCols+uint32(c)*8)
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
	}

	// Initialize shared count and per-agg accumulators.
	a.neonEor16B(vCnt, vCnt, vCnt)
	for ai, agg := range p.Aggs {
		va := vAgg0 + uint32(ai)
		switch agg.Op {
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

	// Main 2-wide NEON loop.
	vecHead := a.pos()
	for i, n := range nodes {
		vd := nodeVReg(i)
		switch n.Op {
		case OpConstI64, OpParamI64:
			// Already hoisted outside loop.
		case OpColRef:
			a.addLSL(a64TmpA, uint32(8+int(n.Col)), a64Row, 3)
			a.ldrQOff(vd, a64TmpA, 0)
		case OpAdd:
			a.neonAdd2D(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
		case OpSub:
			a.neonSub2D(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
		case OpBitAnd, OpAnd:
			a.neonAnd16B(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
		case OpBitOr, OpOr:
			a.neonOrr16B(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
		case OpBitXor:
			a.neonEor16B(vd, nodeVReg(int(n.A)), nodeVReg(int(n.B)))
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

	if p.FilterNode >= 0 {
		vf := nodeVReg(p.FilterNode)
		a.neonSub2D(vCnt, vCnt, vf)
		for ai, agg := range p.Aggs {
			if agg.Op == AggCount {
				continue
			}
			va := vAgg0 + uint32(ai)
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
		// Unfiltered: add 2 per iteration to vCnt[0] lazily via X5? Simpler: neonSub2D using all-ones? No, just track count = a64Row after loop!
		for ai, agg := range p.Aggs {
			if agg.Op == AggCount {
				continue
			}
			va := vAgg0 + uint32(ai)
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

	a.addImm(a64Row, a64Row, 2)
	a.addImm(a64TmpA, a64Row, 1)
	a.cmp(a64TmpA, a64Count)
	a.bCond(a64CondLT, vecHead-a.pos())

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
		va := vAgg0 + uint32(ai)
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

	_ = vTmpB
	tailCheck := a.pos()
	a.patchCBZ(noVecMatch, a64TmpA, tailCheck)
	a.patchBCond(skipVec, a64CondLT, tailCheck)

	a.cmp(a64Row, a64Count)
	skipTail := a.pos()
	a.bCond(a64CondGE, 0)

	// Scalar tail (at most 1 trailing row).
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

	loopHead := a.pos()
	if checkNulls {
		a.movZ(a64NullLo, 0, 0)
		a.movZ(a64NullHi, 0, 0)
	}

	for i, n := range p.Nodes {
		if err := a.spillEmitNode(i, n, checkNulls); err != nil {
			return nil, nil, err
		}
	}

	skipFiltNull, skipFiltFalse := -1, -1
	if p.FilterNode >= 0 {
		if checkNulls {
			a.getNull(a64TmpA, p.FilterNode)
			skipFiltNull = a.pos()
			a.cbnz(a64TmpA, 0)
		}
		a.spillLoadNode(a64TmpA, p.FilterNode)
		skipFiltFalse = a.pos()
		a.cbz(a64TmpA, 0)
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
