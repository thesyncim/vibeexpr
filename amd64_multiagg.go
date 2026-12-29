package exprjit

import (
	"fmt"
	"math"
)

// EmitAMD64MultiAgg emits a verified fused single-pass SinkMultiAgg AMD64 kernel.
// Updates [MaxAggs]multiAggSlot at args.MultiAggOutPtr (Val at +0, Count at +8)
// and args.OutCount using caller-saved registers {RAX, RCX, RDX, RSI, RDI, R8..R11}
// (plus scalar XMM0..XMM1 with mandatory VZEROUPPER before RET when UsesF64 is true).
func (vp *VerifiedProgram) EmitAMD64MultiAgg() ([]byte, error) {
	if vp == nil || vp.Program.Sink != SinkMultiAgg {
		return nil, ErrInvalidIR
	}
	p := &vp.Program
	if len(p.Aggs) == 0 || len(p.Aggs) > MaxAggs {
		return nil, ErrInvalidIR
	}
	var a x64Asm

	// Prologue: load rowCount into R8; exit if 0.
	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI)

	loopHead := len(a.b)
	a.xorRR(x64R10, x64R10)
	a.xorRR(x64R11, x64R11)

	for i, n := range p.Nodes {
		if vp.UsesF64 {
			if err := a.emitF64Node(i, n); err != nil {
				return nil, err
			}
		} else {
			ok, err := a.emitIntScalarNode(i, n)
			if err != nil {
				return nil, err
			}
			if !ok {
				return nil, ErrUnsupported
			}
		}
	}

	skipFiltN, skipFiltF := -1, -1
	if p.FilterNode >= 0 {
		a.getNull(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipFiltN = a.jccRel32(x64CondNE)
		a.loadNode(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipFiltF = a.jccRel32(x64CondE)
	}

	for ai, agg := range p.Aggs {
		valOff := uint32(ai * 16)
		cntOff := uint32(ai*16 + 8)
		skipAgg := -1

		switch agg.Op {
		case AggCount:
			if agg.ValueNode >= 0 {
				a.getNull(x64RAX, int(agg.ValueNode))
				a.testRR(x64RAX, x64RAX)
				skipAgg = a.jccRel32(x64CondNE)
			}
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.loadDisp32(x64RAX, x64R9, cntOff)
			a.addImm1(x64RAX)
			a.storeDisp32(x64R9, x64RAX, cntOff)

		case AggSumI64:
			a.getNull(x64RAX, int(agg.ValueNode))
			a.testRR(x64RAX, x64RAX)
			skipAgg = a.jccRel32(x64CondNE)
			a.loadNode(x64RAX, int(agg.ValueNode))
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.loadDisp32(x64RCX, x64R9, valOff)
			a.addRR(x64RCX, x64RAX)
			a.storeDisp32(x64R9, x64RCX, valOff)
			a.loadDisp32(x64RCX, x64R9, cntOff)
			a.addImm1(x64RCX)
			a.storeDisp32(x64R9, x64RCX, cntOff)

		case AggMinI64, AggMaxI64:
			a.getNull(x64RAX, int(agg.ValueNode))
			a.testRR(x64RAX, x64RAX)
			skipAgg = a.jccRel32(x64CondNE)
			a.loadNode(x64RAX, int(agg.ValueNode))
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.loadDisp32(x64RCX, x64R9, cntOff)
			a.testRR(x64RCX, x64RCX)
			hasVal := a.jccRel32(x64CondNE)
			a.storeDisp32(x64R9, x64RAX, valOff)
			doneFirst := a.jmpRel32()
			a.patchRel32(hasVal, len(a.b))
			a.loadDisp32(x64RDX, x64R9, valOff)
			a.cmpRR(x64RAX, x64RDX)
			cond := x64CondL
			if agg.Op == AggMaxI64 {
				cond = x64CondG
			}
			a.cmovCC(cond, x64RDX, x64RAX)
			a.storeDisp32(x64R9, x64RDX, valOff)
			a.patchRel32(doneFirst, len(a.b))
			a.addImm1(x64RCX)
			a.storeDisp32(x64R9, x64RCX, cntOff)

		case AggSumF64:
			a.getNull(x64RAX, int(agg.ValueNode))
			a.testRR(x64RAX, x64RAX)
			skipAgg = a.jccRel32(x64CondNE)
			a.loadNode(x64RAX, int(agg.ValueNode))
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.loadDisp32(x64RCX, x64R9, valOff)
			a.vmovqFromGPR(0, x64RCX)
			a.vmovqFromGPR(1, x64RAX)
			a.vaddsd(0, 0, 1)
			a.vmovqToGPR(x64RCX, 0)
			a.storeDisp32(x64R9, x64RCX, valOff)
			a.loadDisp32(x64RCX, x64R9, cntOff)
			a.addImm1(x64RCX)
			a.storeDisp32(x64R9, x64RCX, cntOff)

		case AggMinF64, AggMaxF64:
			a.getNull(x64RAX, int(agg.ValueNode))
			a.testRR(x64RAX, x64RAX)
			skipAgg = a.jccRel32(x64CondNE)
			a.loadNode(x64RAX, int(agg.ValueNode))
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.loadDisp32(x64RCX, x64R9, cntOff)
			a.testRR(x64RCX, x64RCX)
			hasVal := a.jccRel32(x64CondNE)
			a.storeDisp32(x64R9, x64RAX, valOff)
			doneFirst := a.jmpRel32()
			a.patchRel32(hasVal, len(a.b))
			a.loadDisp32(x64RDX, x64R9, valOff)
			a.vmovqFromGPR(0, x64RDX)
			a.vmovqFromGPR(1, x64RAX)
			pred := uint8(1) // new < cur
			if agg.Op == AggMaxF64 {
				pred = 14 // new > cur
			}
			a.vcmpsd(0, 1, 0, pred)
			a.vmovqToGPR(x64RCX, 0)
			a.testRR(x64RCX, x64RCX)
			a.cmovCC(x64CondNE, x64RDX, x64RAX)
			a.storeDisp32(x64R9, x64RDX, valOff)
			a.loadDisp32(x64RCX, x64R9, cntOff)
			a.patchRel32(doneFirst, len(a.b))
			a.addImm1(x64RCX)
			a.storeDisp32(x64R9, x64RCX, cntOff)

		default:
			return nil, ErrInvalidIR
		}

		if skipAgg >= 0 {
			a.patchRel32(skipAgg, len(a.b))
		}
	}

	a.emitIncOutCount()

	nextRow := len(a.b)
	for _, j := range []int{skipFiltN, skipFiltF} {
		if j >= 0 {
			a.patchRel32(j, nextRow)
		}
	}

	// Loop tail: strict advance ADD RSI, 1; CMP RSI, R8; JL loopHead.
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)

	a.patchRel32(earlyRet, len(a.b))
	if vp.UsesF64 {
		a.vzeroupper()
	}
	a.emit(0xC3)

	return a.finalize(VerifyAMD64Code, "amd64-multiagg")
}

// EmitAMD64MultiAggAVX2 emits a verified 4-wide AVX2 NOT-NULL SinkMultiAgg
// kernel strictly using YMM0..YMM7 with a 1-row scalar tail and mandatory
// VZEROUPPER before RET. Returns descriptive ErrUnsupported when the program
// contains FP ops, unsupported agg ops, or exceeds the YMM0..YMM7 budget.
func (vp *VerifiedProgram) EmitAMD64MultiAggAVX2() ([]byte, error) {
	if vp == nil || vp.Program.Sink != SinkMultiAgg {
		return nil, fmt.Errorf("%w: AMD64 AVX2 multiagg: expected SinkMultiAgg", ErrUnsupported)
	}
	p := &vp.Program
	if vp.UsesF64 {
		return nil, fmt.Errorf("%w: AMD64 AVX2 multiagg: floating-point programs unsupported", ErrUnsupported)
	}
	if len(p.Aggs) == 0 || len(p.Aggs) > 4 {
		return nil, fmt.Errorf("%w: AMD64 AVX2 multiagg: %d aggs outside 1..4 AVX2 limit", ErrUnsupported, len(p.Aggs))
	}
	for _, n := range p.Nodes {
		if r := avx2IntOpRejectReason(p.Nodes, n); r != "" {
			return nil, fmt.Errorf("%w: AMD64 AVX2 multiagg: %s", ErrUnsupported, r)
		}
	}
	// Reserve YMM7 as scratch. Allocate dedicated YMM accumulators for value aggs
	// from YMM6 downward; any remaining YMMs [0..nodePool-1] hold DAG values.
	aggYMM := make([]int, len(p.Aggs))
	nextAcc := 6
	for ai, agg := range p.Aggs {
		switch agg.Op {
		case AggCount:
			aggYMM[ai] = -1
		case AggSumI64, AggMinI64, AggMaxI64:
			if nextAcc < 1 {
				return nil, fmt.Errorf("%w: AMD64 AVX2 multiagg: insufficient YMM accumulators", ErrUnsupported)
			}
			aggYMM[ai] = nextAcc
			nextAcc--
		default:
			return nil, fmt.Errorf("%w: AMD64 AVX2 multiagg: unsupported agg op %d", ErrUnsupported, agg.Op)
		}
	}
	extra := avx2NeedsExtraScratch(p.Nodes)
	nodePool := nextAcc + 1 - extra
	if nodePool < 1 {
		return nil, fmt.Errorf("%w: AMD64 AVX2 multiagg: insufficient YMM registers for %d agg accumulators and %d scratch", ErrUnsupported, 6-nextAcc, extra)
	}
	yTmp1 := uint8(nodePool)
	yTmp2 := uint8(nodePool + 1)
	var sinkRefs []int
	if p.FilterNode >= 0 {
		sinkRefs = append(sinkRefs, p.FilterNode)
	}
	for _, agg := range p.Aggs {
		if agg.ValueNode >= 0 {
			sinkRefs = append(sinkRefs, int(agg.ValueNode))
		}
	}
	nodeReg, pinned, lastUse, ok := allocAVX2ValRegs(p, nodePool, sinkRefs, true)
	if !ok {
		nodeReg, pinned, lastUse, ok = allocAVX2ValRegs(p, nodePool, sinkRefs, false)
	}
	if !ok {
		return nil, fmt.Errorf("%w: AMD64 AVX2 multiagg: live DAG values exceed %d-YMM budget with %d agg accumulators", ErrUnsupported, nodePool, 6-nextAcc)
	}

	const (
		yScr uint8 = 7
		rCnt uint8 = x64RAX
	)
	nodes := p.Nodes
	var a x64Asm

	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)

	a.xorRR(x64RSI, x64RSI) // rowIdx = 0
	a.xorRR(rCnt, rCnt)     // vecMatchCount = 0

	// Skip 4-wide vector loop when RowCount < 4.
	a.movImm64(x64R9, 4)
	a.cmpRR(x64R8, x64R9)
	skipVec := a.jccRel32(x64CondL)

	// Initialize vector agg accumulators.
	for ai, agg := range p.Aggs {
		if aggYMM[ai] < 0 {
			continue
		}
		ya := uint8(aggYMM[ai])
		switch agg.Op {
		case AggSumI64:
			a.vpxor(ya, ya, ya)
		case AggMinI64:
			a.movImm64(x64RCX, math.MaxInt64)
			a.vmovqFromGPR(ya, x64RCX)
			a.vpbroadcastq(ya, ya)
		case AggMaxI64:
			a.movImm64(x64RCX, math.MinInt64)
			a.vmovqFromGPR(ya, x64RCX)
			a.vpbroadcastq(ya, ya)
		}
	}

	// Pre-broadcast pinned constants/params.
	for i, n := range nodes {
		if !pinned[i] {
			continue
		}
		yd := uint8(nodeReg[i])
		if n.Op == OpConstI64 {
			a.movImm64(x64RCX, n.Imm)
			a.vmovqFromGPR(yd, x64RCX)
			a.vpbroadcastq(yd, yd)
		} else if n.Op == OpParamI64 {
			a.loadDisp32(x64RCX, x64RDI, uint32(offParams+int(n.Imm)*8))
			a.vmovqFromGPR(yd, x64RCX)
			a.vpbroadcastq(yd, yd)
		}
	}

	vecHead := len(a.b)
	for i, n := range nodes {
		if lastUse[i] < 0 {
			continue
		}
		yd := uint8(nodeReg[i])
		switch n.Op {
		case OpColRef:
			a.loadDisp32(x64R9, x64RDI, offCols+uint32(n.Col)*8)
			a.vmovdquLoadSIB(yd, x64R9, x64RSI)
		case OpConstI64:
			if !pinned[i] {
				a.movImm64(x64RCX, n.Imm)
				a.vmovqFromGPR(yd, x64RCX)
				a.vpbroadcastq(yd, yd)
			}
		case OpParamI64:
			if !pinned[i] {
				a.loadDisp32(x64RCX, x64RDI, uint32(offParams+int(n.Imm)*8))
				a.vmovqFromGPR(yd, x64RCX)
				a.vpbroadcastq(yd, yd)
			}
		case OpNeg:
			a.vpxor(yScr, yScr, yScr)
			a.vpsubq(yd, yScr, uint8(nodeReg[n.A]))
		case OpCoalesce:
			ya := uint8(nodeReg[n.A])
			if yd != ya {
				a.vpor(yd, ya, ya)
			}
		case OpAdd:
			a.vpaddq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpSub:
			a.vpsubq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpMul:
			a.emitAVX2Mul(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]), yScr, yTmp1)
		case OpInBitset64:
			a.emitAVX2InBitset64(yd, uint8(nodeReg[n.A]), yScr, yTmp1, n.Imm, n.Mask)
		case OpDivConst, OpModConst:
			a.emitAVX2DivModConst(yd, uint8(nodeReg[n.A]), yScr, yTmp1, yTmp2, n.Imm, n.Op == OpModConst)
		case OpBitAnd, OpAnd:
			a.vpand(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpBitOr, OpOr:
			a.vpor(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpBitXor:
			a.vpxor(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpShl:
			a.vpsllqImm(yd, uint8(nodeReg[n.A]), uint8(nodes[n.B].Imm)&63)
		case OpNot:
			a.vpcmpeqq(yScr, yScr, yScr)
			a.vpxor(yd, uint8(nodeReg[n.A]), yScr)
		case OpEq:
			a.vpcmpeqq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpNe, OpIsDistinctFrom:
			a.vpcmpeqq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
			a.vpcmpeqq(yScr, yScr, yScr)
			a.vpxor(yd, yd, yScr)
		case OpGt:
			a.vpcmpgtq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpLt:
			a.vpcmpgtq(yd, uint8(nodeReg[n.B]), uint8(nodeReg[n.A]))
		case OpLe:
			a.vpcmpgtq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
			a.vpcmpeqq(yScr, yScr, yScr)
			a.vpxor(yd, yd, yScr)
		case OpGe:
			a.vpcmpgtq(yd, uint8(nodeReg[n.B]), uint8(nodeReg[n.A]))
			a.vpcmpeqq(yScr, yScr, yScr)
			a.vpxor(yd, yd, yScr)
		case OpSelect:
			a.vpblendvb(yd, uint8(nodeReg[n.C]), uint8(nodeReg[n.B]), uint8(nodeReg[n.A]))
		}
	}

	if p.FilterNode >= 0 {
		yf := uint8(nodeReg[p.FilterNode])
		a.vmovmskpd(x64RDX, yf)
		a.emitAVX2Popcount4Add(rCnt, x64RDX)
		for ai, agg := range p.Aggs {
			if aggYMM[ai] < 0 {
				continue
			}
			ya := uint8(aggYMM[ai])
			yv := uint8(nodeReg[agg.ValueNode])
			switch agg.Op {
			case AggSumI64:
				a.vpand(yScr, yf, yv)
				a.vpaddq(ya, ya, yScr)
			case AggMinI64:
				a.vpcmpgtq(yScr, ya, yv)
				a.vpand(yScr, yScr, yf)
				a.vpblendvb(ya, ya, yv, yScr)
			case AggMaxI64:
				a.vpcmpgtq(yScr, yv, ya)
				a.vpand(yScr, yScr, yf)
				a.vpblendvb(ya, ya, yv, yScr)
			}
		}
	} else {
		a.addImm8(rCnt, 4)
		for ai, agg := range p.Aggs {
			if aggYMM[ai] < 0 {
				continue
			}
			ya := uint8(aggYMM[ai])
			yv := uint8(nodeReg[agg.ValueNode])
			switch agg.Op {
			case AggSumI64:
				a.vpaddq(ya, ya, yv)
			case AggMinI64:
				a.vpcmpgtq(yScr, ya, yv)
				a.vpblendvb(ya, ya, yv, yScr)
			case AggMaxI64:
				a.vpcmpgtq(yScr, yv, ya)
				a.vpblendvb(ya, ya, yv, yScr)
			}
		}
	}

	// Verified 4-row loop advance: ADD RSI, 4; MOV R9, RSI; ADD R9, 3; CMP R9, R8; JL vecHead
	a.addImm8(x64RSI, 4)
	a.movRR(x64R9, x64RSI)
	a.addImm8(x64R9, 3)
	a.cmpRR(x64R9, x64R8)
	backVec := a.jccRel32(x64CondL)
	a.patchRel32(backVec, vecHead)

	// Merge vector accumulators if any row matched in the vector loop.
	a.testRR(rCnt, rCnt)
	noVecMatch := a.jccRel32(x64CondE)

	a.loadDisp32(x64RCX, x64RDI, offOutCount)
	a.addRR(x64RCX, rCnt)
	a.storeDisp32(x64RDI, x64RCX, offOutCount)

	for ai, agg := range p.Aggs {
		valOff := uint32(ai * 16)
		cntOff := uint32(ai*16 + 8)
		switch agg.Op {
		case AggCount:
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.loadDisp32(x64RCX, x64R9, cntOff)
			a.addRR(x64RCX, rCnt)
			a.storeDisp32(x64R9, x64RCX, cntOff)

		case AggSumI64:
			ya := uint8(aggYMM[ai])
			a.vextracti128(yScr, ya, 1)
			a.vpaddq(ya, ya, yScr)
			a.vpunpckhqdq128(yScr, ya, ya)
			a.vpaddq(ya, ya, yScr)
			a.vmovqToGPR(x64RDX, ya)
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.loadDisp32(x64RCX, x64R9, valOff)
			a.addRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, valOff)
			a.loadDisp32(x64RCX, x64R9, cntOff)
			a.addRR(x64RCX, rCnt)
			a.storeDisp32(x64R9, x64RCX, cntOff)

		case AggMinI64, AggMaxI64:
			ya := uint8(aggYMM[ai])
			cond := x64CondL
			if agg.Op == AggMaxI64 {
				cond = x64CondG
			}
			a.vmovqToGPR(x64R11, ya)
			a.vpunpckhqdq128(yScr, ya, ya)
			a.vmovqToGPR(x64RCX, yScr)
			a.cmpRR(x64RCX, x64R11)
			a.cmovCC(cond, x64R11, x64RCX)
			a.vextracti128(yScr, ya, 1)
			a.vmovqToGPR(x64RCX, yScr)
			a.cmpRR(x64RCX, x64R11)
			a.cmovCC(cond, x64R11, x64RCX)
			a.vpunpckhqdq128(yScr, yScr, yScr)
			a.vmovqToGPR(x64RCX, yScr)
			a.cmpRR(x64RCX, x64R11)
			a.cmovCC(cond, x64R11, x64RCX)

			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.loadDisp32(x64RCX, x64R9, cntOff)
			a.testRR(x64RCX, x64RCX)
			hasInit := a.jccRel32(x64CondNE)
			a.storeDisp32(x64R9, x64R11, valOff)
			doneMM := a.jmpRel32()
			a.patchRel32(hasInit, len(a.b))
			a.loadDisp32(x64RDX, x64R9, valOff)
			a.cmpRR(x64R11, x64RDX)
			a.cmovCC(cond, x64RDX, x64R11)
			a.storeDisp32(x64R9, x64RDX, valOff)
			a.patchRel32(doneMM, len(a.b))
			a.addRR(x64RCX, rCnt)
			a.storeDisp32(x64R9, x64RCX, cntOff)
		}
	}
	a.patchRel32(noVecMatch, len(a.b))
	a.patchRel32(skipVec, len(a.b))

	// 1-row scalar tail loop for RowCount % 4 != 0.
	a.cmpRR(x64RSI, x64R8)
	skipTail := a.jccRel32(x64CondGE)
	tailHead := len(a.b)
	a.xorRR(x64R10, x64R10)
	a.xorRR(x64R11, x64R11)
	for i, n := range nodes {
		ok, err := a.emitIntScalarNode(i, n)
		if err != nil {
			return nil, err
		}
		if !ok {
			return nil, ErrUnsupported
		}
	}
	skipFiltN, skipFiltF := -1, -1
	if p.FilterNode >= 0 {
		a.getNull(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipFiltN = a.jccRel32(x64CondNE)
		a.loadNode(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipFiltF = a.jccRel32(x64CondE)
	}
	for ai, agg := range p.Aggs {
		valOff := uint32(ai * 16)
		cntOff := uint32(ai*16 + 8)
		switch agg.Op {
		case AggCount:
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.loadDisp32(x64RAX, x64R9, cntOff)
			a.addImm1(x64RAX)
			a.storeDisp32(x64R9, x64RAX, cntOff)
		case AggSumI64:
			a.loadNode(x64RAX, int(agg.ValueNode))
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.loadDisp32(x64RCX, x64R9, valOff)
			a.addRR(x64RCX, x64RAX)
			a.storeDisp32(x64R9, x64RCX, valOff)
			a.loadDisp32(x64RCX, x64R9, cntOff)
			a.addImm1(x64RCX)
			a.storeDisp32(x64R9, x64RCX, cntOff)
		case AggMinI64, AggMaxI64:
			a.loadNode(x64RAX, int(agg.ValueNode))
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.loadDisp32(x64RCX, x64R9, cntOff)
			a.testRR(x64RCX, x64RCX)
			hasVal := a.jccRel32(x64CondNE)
			a.storeDisp32(x64R9, x64RAX, valOff)
			doneFirst := a.jmpRel32()
			a.patchRel32(hasVal, len(a.b))
			a.loadDisp32(x64RDX, x64R9, valOff)
			a.cmpRR(x64RAX, x64RDX)
			cond := x64CondL
			if agg.Op == AggMaxI64 {
				cond = x64CondG
			}
			a.cmovCC(cond, x64RDX, x64RAX)
			a.storeDisp32(x64R9, x64RDX, valOff)
			a.patchRel32(doneFirst, len(a.b))
			a.addImm1(x64RCX)
			a.storeDisp32(x64R9, x64RCX, cntOff)
		}
	}
	a.emitIncOutCount()
	nextTailRow := len(a.b)
	for _, j := range []int{skipFiltN, skipFiltF} {
		if j >= 0 {
			a.patchRel32(j, nextTailRow)
		}
	}
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	backTail := a.jccRel32(x64CondL)
	a.patchRel32(backTail, tailHead)
	a.patchRel32(skipTail, len(a.b))

	a.patchRel32(earlyRet, len(a.b))
	a.vzeroupper()
	a.emit(0xC3)

	return a.finalize(VerifyAMD64Code, "avx2-multiagg")
}
