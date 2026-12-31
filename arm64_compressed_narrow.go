package exprjit

import (
	"fmt"
	"math"
)

// canUseNarrow32Compressed reports whether a NOT-NULL compressed-column program
// is statically proved safe (zero signed 32-bit overflow across every intermediate
// value) for the 8-row/iter narrow 4S ARM64 NEON / 8x32 AVX2 fast path.
func canUseNarrow32Compressed(p *Program) bool {
	if p == nil || len(p.Nodes) == 0 || len(p.Nodes) > 24 {
		return false
	}
	switch p.Sink {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterIndices:
	default:
		return false
	}
	var colWidth [MaxCols]uint64
	hasComp := false
	for _, n := range p.Nodes {
		switch n.Op {
		case OpColRefBitPacked, OpColRefZigZagW:
			if n.Mask != 4 && n.Mask != 8 && n.Mask != 16 {
				return false
			}
			// w=4 unpacks even/odd rows into separate halves (order-preserving only for commutative sinks).
			if n.Mask == 4 && p.Sink == SinkFilterIndices {
				return false
			}
			c := int(n.Col)
			if colWidth[c] != 0 && colWidth[c] != n.Mask {
				return false
			}
			colWidth[c] = n.Mask
			hasComp = true
		case OpConstI64:
			if n.Imm < math.MinInt32 || n.Imm > math.MaxInt32 {
				return false
			}
		case OpAdd, OpSub, OpMul, OpNeg, OpBitAnd, OpBitOr, OpBitXor,
			OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpAnd, OpOr, OpNot:
		default:
			return false
		}
	}
	if !hasComp {
		return false
	}
	ivs, hasIv := computeNodeIntervals(p)
	for i, n := range p.Nodes {
		switch n.Op {
		case OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpAnd, OpOr, OpNot:
			continue
		default:
			if !hasIv[i] || !fitsSigned32(ivs[i]) {
				return false
			}
		}
	}
	return true
}

func (a *a64Asm) neonUshr4SImm(vd, vn, shift uint32) {
	if shift == 0 || shift > 31 {
		a.setErr(fmt.Errorf("%w: neonUshr4SImm shift %d out of range [1..31]", ErrVerifyRejected, shift))
		return
	}
	a.emit(0x6F200400 | ((32 - shift) << 16) | ((vn & 31) << 5) | (vd & 31))
}

// emitARM64CompressedNEONNarrow32 compiles a statically overflow-safe NOT-NULL
// compressed-column program into an 8-row/iter 4S ARM64 NEON loop using hoisted
// callee-saved column pointers (X19..X26), single 8-row loads (LDR Q/D/W),
// USHLL/USHLL2 widening, 4S ALU/compares, and direct 64-bit SADALP.2D summation.
func (vp *VerifiedProgram) emitARM64CompressedNEONNarrow32() ([]uint32, []byte, error) {
	p := &vp.Program
	nodes := p.Nodes
	var colWidth [MaxCols]uint64
	var colPtrGPR [MaxCols]int8
	for c := range colPtrGPR {
		colPtrGPR[c] = -1
	}
	ptrPool := [8]uint32{19, 20, 21, 22, 23, 24, 25, 26}
	nextPtr := 0
	for _, n := range nodes {
		if n.Op == OpColRefBitPacked || n.Op == OpColRefZigZagW {
			c := int(n.Col)
			colWidth[c] = n.Mask
			if colPtrGPR[c] < 0 {
				if nextPtr >= len(ptrPool) {
					return nil, nil, fmt.Errorf("%w: narrow compressed NEON exceeds 8 column ptrs", ErrUnsupported)
				}
				colPtrGPR[c] = int8(ptrPool[nextPtr])
				nextPtr++
			}
		}
	}

	// Register budget: V0..V31.
	// Reserve top regs: vSum(31), vCnt(30), vMin(29), vMax(28), vScr0(27), vScr1(26), vOne(25), vZero(24).
	// For SinkFilterIndices: vFIRowIdx(23), vFIFour(22), vFIBitMask(21), vFIM4(20).
	// Remaining pool: V0..V19 (20 regs) for constants & halves (need 2 regs per non-const node, or 1 reg when evaluated half-by-half!).
	// Evaluate half 0 (rows r..r+3) then half 1 (rows r+4..r+7) so each node needs only 1 V reg,
	// while each column load uses 2 regs (vColLo[c], vColHi[c]) or reloads from cached raw Q/D!
	const (
		vSum  uint32 = 31
		vCnt  uint32 = 30
		vMin  uint32 = 29
		vMax  uint32 = 28
		vScr0 uint32 = 27
		vScr1 uint32 = 26
		vOne  uint32 = 25
		vZero uint32 = 24
	)
	nextV := uint32(0)
	var vNode [MaxOps]uint32
	for i := range nodes {
		if nextV >= 20 {
			return nil, nil, fmt.Errorf("%w: narrow compressed NEON exceeds 20 node V regs", ErrUnsupported)
		}
		vNode[i] = nextV
		nextV++
	}
	var vColHi [MaxCols]uint32
	for c := range p.NumCols {
		if colWidth[c] == 0 {
			continue
		}
		if nextV >= 20 {
			return nil, nil, fmt.Errorf("%w: narrow compressed NEON exceeds 20 V regs for col hi half", ErrUnsupported)
		}
		vColHi[c] = nextV
		nextV++
	}
	// Remember first node index for each column (holds lo half).
	var colLoV [MaxCols]uint32
	var colHasLo [MaxCols]bool
	for i, n := range nodes {
		if (n.Op == OpColRefBitPacked || n.Op == OpColRefZigZagW) && !colHasLo[n.Col] {
			colLoV[n.Col] = vNode[i]
			colHasLo[n.Col] = true
		}
	}

	var a a64Scalar
	a.allocate(p)

	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.movZ(a64Row, 0, 0)

	// Hoist column pointers into X19..X26.
	for c := range p.NumCols {
		if colPtrGPR[c] >= 0 {
			a.ldrOff(uint32(colPtrGPR[c]), a64Args, offCompressedCols+uint32(c)*8)
		}
	}

	// Skip 8-row loop if RowCount < 8.
	a.cmpImm(a64Count, 8)
	skipMain := a.pos()
	a.bCond(a64CondLT, 0)

	// Init vector constants & accumulators.
	a.neonEor16B(vZero, vZero, vZero)
	a.movZ(a64TmpA, 1, 0)
	a.neonDup4SW(vOne, a64TmpA)
	a.neonEor16B(vCnt, vCnt, vCnt)
	a.neonEor16B(vSum, vSum, vSum)
	if p.Sink == SinkMinMaxSumCount {
		a.loadImm64(a64TmpA, math.MaxInt32)
		a.neonDup4SW(vMin, a64TmpA)
		a.loadImm64(a64TmpA, math.MinInt32)
		a.neonDup4SW(vMax, a64TmpA)
	}
	for i, n := range nodes {
		if n.Op == OpConstI64 {
			a.loadImm64(a64TmpA, int64(uint32(int32(n.Imm))))
			a.neonDup4SW(vNode[i], a64TmpA)
		}
	}

	var (
		fiOutIdxGPR uint32 = 8
		fiLutPtrGPR uint32 = 9
		fiPopLUTGPR uint32 = 10
		fiMaskFGPR  uint32 = 11
		vFIM4       uint32 = 20
		vFIBitMask  uint32 = 21
		vFIRowIdx   uint32 = 23
		vFIFour     uint32 = 22
	)
	if p.Sink == SinkFilterIndices {
		a.ldrOff(fiOutIdxGPR, a64Args, offOutIndices)
		a.ldrOff(fiLutPtrGPR, a64Args, offCompressLUTPtr)
		a.loadImm64(fiPopLUTGPR, 0x4332322132212110)
		a.movZ(fiMaskFGPR, 0xF, 0)
		a.ldrOff(a64TmpC, a64Args, offSpill)
		a.loadImm64(a64TmpA, int64((uint64(2)<<32)|1))
		a.strOff(a64TmpA, a64TmpC, 0)
		a.loadImm64(a64TmpA, int64((uint64(8)<<32)|4))
		a.strOff(a64TmpA, a64TmpC, 8)
		a.ldrQOff(vFIBitMask, a64TmpC, 0)
		a.loadImm64(a64TmpA, int64((uint64(4)<<32)|4))
		a.strOff(a64TmpA, a64TmpC, 0)
		a.strOff(a64TmpA, a64TmpC, 8)
		a.ldrQOff(vFIFour, a64TmpC, 0)
		a.ldrOff(a64TmpA, a64Args, offRowBase)
		a.lslImm(a64TmpB, a64TmpA, 32)
		a.lsrImm(a64TmpB, a64TmpB, 32)
		a.addImm(a64TmpA, a64TmpA, 1)
		a.lslImm(a64TmpA, a64TmpA, 32)
		a.orr(a64TmpB, a64TmpB, a64TmpA)
		a.strOff(a64TmpB, a64TmpC, 0)
		a.ldrOff(a64TmpA, a64Args, offRowBase)
		a.addImm(a64TmpA, a64TmpA, 2)
		a.lslImm(a64TmpB, a64TmpA, 32)
		a.lsrImm(a64TmpB, a64TmpB, 32)
		a.addImm(a64TmpA, a64TmpA, 1)
		a.lslImm(a64TmpA, a64TmpA, 32)
		a.orr(a64TmpB, a64TmpB, a64TmpA)
		a.strOff(a64TmpB, a64TmpC, 8)
		a.ldrQOff(vFIRowIdx, a64TmpC, 0)
	}

	// Reserve GPR X12 for running output count on SinkFilterIndices.
	const fiCntGPR uint32 = 12
	if p.Sink == SinkFilterIndices {
		a.ldrOff(fiCntGPR, a64Args, offOutCount)
	}

	emitCompressHalf := func(vf uint32) {
		a.neonAnd16B(vScr0, vf, vFIBitMask)
		a.neonAddv4S(vScr0, vScr0)
		a.umovW(a64TmpA, vScr0, 0)
		a.and(a64TmpA, a64TmpA, fiMaskFGPR)
		skip := a.pos()
		a.cbz(a64TmpA, 0)
		a.lslImm(a64TmpB, a64TmpA, 4)
		a.ldrQIdx(vScr0, fiLutPtrGPR, a64TmpB)
		a.neonTbl16B(vScr1, vFIRowIdx, vScr0)
		a.lslImm(a64TmpB, fiCntGPR, 2)
		a.strQIdx(vScr1, fiOutIdxGPR, a64TmpB)
		a.lslImm(a64TmpA, a64TmpA, 2)
		a.lsrv(a64TmpB, fiPopLUTGPR, a64TmpA)
		a.and(a64TmpB, a64TmpB, fiMaskFGPR)
		a.add(fiCntGPR, fiCntGPR, a64TmpB)
		a.patchCBZ(skip, a64TmpA, a.pos())
		a.neonAdd4S(vFIRowIdx, vFIRowIdx, vFIFour)
	}

	emitHalf := func(half int) {
		for i, n := range nodes {
			vd := vNode[i]
			switch n.Op {
			case OpConstI64:
				continue
			case OpColRefBitPacked, OpColRefZigZagW:
				src := colLoV[n.Col]
				if half == 1 {
					src = vColHi[n.Col]
				}
				if vd != src {
					a.neonOrr16B(vd, src, src)
				}
				if n.Op == OpColRefZigZagW {
					a.neonAnd16B(vScr0, vd, vOne)
					a.neonSub4S(vScr0, vZero, vScr0)
					a.neonUshr4SImm(vd, vd, 1)
					a.neonEor16B(vd, vd, vScr0)
				}
			case OpNeg:
				a.neonSub4S(vd, vZero, vNode[n.A])
			case OpAdd:
				a.neonAdd4S(vd, vNode[n.A], vNode[n.B])
			case OpSub:
				a.neonSub4S(vd, vNode[n.A], vNode[n.B])
			case OpMul:
				a.neonMul4S(vd, vNode[n.A], vNode[n.B])
			case OpBitAnd, OpAnd:
				a.neonAnd16B(vd, vNode[n.A], vNode[n.B])
			case OpBitOr, OpOr:
				a.neonOrr16B(vd, vNode[n.A], vNode[n.B])
			case OpBitXor:
				a.neonEor16B(vd, vNode[n.A], vNode[n.B])
			case OpNot:
				a.neonNot16B(vd, vNode[n.A])
			case OpEq:
				a.neonCmeq4S(vd, vNode[n.A], vNode[n.B])
			case OpNe:
				a.neonCmeq4S(vd, vNode[n.A], vNode[n.B])
				a.neonNot16B(vd, vd)
			case OpGt:
				a.neonCmgt4S(vd, vNode[n.A], vNode[n.B])
			case OpLt:
				a.neonCmgt4S(vd, vNode[n.B], vNode[n.A])
			case OpGe:
				a.neonCmge4S(vd, vNode[n.A], vNode[n.B])
			case OpLe:
				a.neonCmge4S(vd, vNode[n.B], vNode[n.A])
			}
		}

		switch p.Sink {
		case SinkCount:
			if p.FilterNode >= 0 {
				a.neonSub4S(vCnt, vCnt, vNode[p.FilterNode])
			} else {
				a.neonAdd4S(vCnt, vCnt, vOne)
			}
		case SinkSumI64:
			vv := vNode[p.ValueNode]
			if p.FilterNode >= 0 {
				vf := vNode[p.FilterNode]
				a.neonSub4S(vCnt, vCnt, vf)
				a.neonAnd16B(vScr0, vv, vf)
				a.neonSadalp2D(vSum, vScr0)
			} else {
				a.neonAdd4S(vCnt, vCnt, vOne)
				a.neonSadalp2D(vSum, vv)
			}
		case SinkMinMaxSumCount:
			vv := vNode[p.ValueNode]
			if p.FilterNode >= 0 {
				vf := vNode[p.FilterNode]
				a.neonSub4S(vCnt, vCnt, vf)
				a.neonAnd16B(vScr0, vv, vf)
				a.neonSadalp2D(vSum, vScr0)
				// vScr0 = vf ? vv : vMin ; vMin = min(vMin, vScr0)
				a.neonOrr16B(vScr0, vf, vf)
				a.neonBsl16B(vScr0, vv, vMin)
				a.neonSmin4S(vMin, vMin, vScr0)
				a.neonOrr16B(vScr0, vf, vf)
				a.neonBsl16B(vScr0, vv, vMax)
				a.neonSmax4S(vMax, vMax, vScr0)
			} else {
				a.neonAdd4S(vCnt, vCnt, vOne)
				a.neonSadalp2D(vSum, vv)
				a.neonSmin4S(vMin, vMin, vv)
				a.neonSmax4S(vMax, vMax, vv)
			}
		case SinkFilterIndices:
			if p.FilterNode >= 0 {
				emitCompressHalf(vNode[p.FilterNode])
			} else {
				a.neonNot16B(vFIM4, vZero)
				emitCompressHalf(vFIM4)
			}
		}
	}

	// Main 8-row/iter loop.
	mainLoop := a.pos()
	for c := range p.NumCols {
		w := colWidth[c]
		if w == 0 {
			continue
		}
		pReg := uint32(colPtrGPR[c])
		loV := colLoV[c]
		hiV := vColHi[c]
		switch w {
		case 16:
			a.lslImm(a64TmpC, a64Row, 1) // row * 2 bytes
			a.ldrQIdx(vScr0, pReg, a64TmpC)
			a.neonUshll4S(loV, vScr0)
			a.neonUshll24S(hiV, vScr0)
		case 8:
			a.ldrDIdx(vScr0, pReg, a64Row)
			a.neonUshll8H(vScr0, vScr0)
			a.neonUshll4S(loV, vScr0)
			a.neonUshll24S(hiV, vScr0)
		case 4:
			a.lsrImm(a64TmpC, a64Row, 3) // (row / 8) * 4 = row / 2 bytes (4 bytes = 8 nibbles)
			a.ldrwIdx(a64TmpA, pReg, a64TmpC)
			a.loadImm64(a64TmpC, 0x0F0F0F0F)
			a.and(a64TmpB, a64TmpA, a64TmpC) // rows 0,2,4,6
			a.lsrImm(a64TmpA, a64TmpA, 4)
			a.and(a64TmpA, a64TmpA, a64TmpC) // rows 1,3,5,7
			a.lslImm(a64TmpA, a64TmpA, 32)
			a.orr(a64TmpB, a64TmpB, a64TmpA)
			a.fmovXtoD(vScr0, a64TmpB)
			a.neonUshll8H(vScr0, vScr0)
			a.neonUshll4S(loV, vScr0)
			a.neonUshll24S(hiV, vScr0)
		}
	}
	emitHalf(0)
	emitHalf(1)

	// Verified 8-row loop advance: ADD X1, X1, #8; ADD X3, X1, #7; CMP X3, X2; B.LT mainLoop.
	a.addImm(a64Row, a64Row, 8)
	a.addImm(a64TmpA, a64Row, 7)
	a.cmp(a64TmpA, a64Count)
	a.bCond(a64CondLT, mainLoop-a.pos())

	// Flush vector accumulators before scalar tail.
	switch p.Sink {
	case SinkCount:
		a.neonAddv4S(vCnt, vCnt)
		a.umovW(a64TmpA, vCnt, 0)
		a.ldrOff(a64TmpB, a64Args, offOutCount)
		a.add(a64TmpB, a64TmpB, a64TmpA)
		a.strOff(a64TmpB, a64Args, offOutCount)
	case SinkSumI64, SinkMinMaxSumCount:
		a.neonAddv4S(vCnt, vCnt)
		a.umovW(a64TmpA, vCnt, 0)
		if p.Sink == SinkMinMaxSumCount {
			noHit := a.pos()
			a.cbz(a64TmpA, 0)
			// Reduce 4 signed int32 lanes of vMin/vMax.
			for lane := range uint32(4) {
				a.umovW(a64NullLo, vMin, lane)
				a.lslImm(a64NullLo, a64NullLo, 32)
				a.asrImm(a64NullLo, a64NullLo, 32)
				a.umovW(a64NullHi, vMax, lane)
				a.lslImm(a64NullHi, a64NullHi, 32)
				a.asrImm(a64NullHi, a64NullHi, 32)
				if lane == 0 {
					a.ldrOff(a64TmpB, a64Args, offHasMin)
					hasInit := a.pos()
					a.cbnz(a64TmpB, 0)
					a.strOff(a64NullLo, a64Args, offOutMin)
					a.strOff(a64NullHi, a64Args, offOutMax)
					a.movZ(a64TmpB, 1, 0)
					a.strOff(a64TmpB, a64Args, offHasMin)
					doneL := a.pos()
					a.b(0)
					a.patchCBNZ(hasInit, a64TmpB, a.pos())
					a.ldrOff(a64TmpB, a64Args, offOutMin)
					a.cmp(a64NullLo, a64TmpB)
					a.csel(a64TmpB, a64NullLo, a64TmpB, a64CondLT)
					a.strOff(a64TmpB, a64Args, offOutMin)
					a.ldrOff(a64TmpB, a64Args, offOutMax)
					a.cmp(a64NullHi, a64TmpB)
					a.csel(a64TmpB, a64NullHi, a64TmpB, a64CondGT)
					a.strOff(a64TmpB, a64Args, offOutMax)
					a.patchB(doneL, a.pos())
				} else {
					a.ldrOff(a64TmpB, a64Args, offOutMin)
					a.cmp(a64NullLo, a64TmpB)
					a.csel(a64TmpB, a64NullLo, a64TmpB, a64CondLT)
					a.strOff(a64TmpB, a64Args, offOutMin)
					a.ldrOff(a64TmpB, a64Args, offOutMax)
					a.cmp(a64NullHi, a64TmpB)
					a.csel(a64TmpB, a64NullHi, a64TmpB, a64CondGT)
					a.strOff(a64TmpB, a64Args, offOutMax)
				}
			}
			a.patchCBZ(noHit, a64TmpA, a.pos())
		}
		a.ldrOff(a64TmpB, a64Args, offOutCount)
		a.add(a64TmpB, a64TmpB, a64TmpA)
		a.strOff(a64TmpB, a64Args, offOutCount)
		a.umovD(a64TmpA, vSum, 0)
		a.umovD(a64TmpB, vSum, 1)
		a.add(a64TmpA, a64TmpA, a64TmpB)
		a.ldrOff(a64TmpB, a64Args, offOutSum)
		a.add(a64TmpB, a64TmpB, a64TmpA)
		a.strOff(a64TmpB, a64Args, offOutSum)
	case SinkFilterIndices:
		a.strOff(fiCntGPR, a64Args, offOutCount)
	}

	// Scalar tail for remaining 0..7 rows.
	tailGuard := a.pos()
	a.patchBCond(skipMain, a64CondLT, tailGuard)
	a.cmp(a64Row, a64Count)
	skipTail := a.pos()
	a.bCond(a64CondHS, 0)

	tailHead := a.pos()
	a.movZ(a64NullLo, 0, 0)
	a.movZ(a64NullHi, 0, 0)
	for i, n := range nodes {
		if err := a.emitNode(i, n); err != nil {
			return nil, nil, err
		}
	}
	a.emitSink(p)
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, tailHead-a.pos())

	retPos := a.pos()
	a.patchCBZ(earlyRet, a64Count, retPos)
	a.patchBCond(skipTail, a64CondHS, retPos)
	a.emit(a64RET)

	return a.finalize(VerifyARM64Code, "compressed-neon-narrow32")
}
