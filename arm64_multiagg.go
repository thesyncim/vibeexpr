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
	if !hasNullIf {
		if _, nnRaw, nerr := vp.emitARM64MultiAggVariant(false); nerr == nil {
			noNullRaw = nnRaw
		}
	}
	return words, raw, noNullRaw, nil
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
