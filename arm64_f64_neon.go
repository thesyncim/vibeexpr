package exprjit

import "fmt"

func (vp *VerifiedProgram) checkARM64F64NEON() string {
	if vp == nil {
		return "nil program"
	}
	p := &vp.Program
	switch p.Sink {
	case SinkSumF64, SinkCount:
		if len(p.Nodes) > 21 {
			return fmt.Sprintf("node count %d exceeds 21 float64 NEON registers", len(p.Nodes))
		}
	case SinkProjectF64:
		if p.FilterNode >= 0 {
			return "ProjectF64 with FilterNode is not SIMD-eligible"
		}
		if len(p.Nodes) > 24 {
			return fmt.Sprintf("node count %d exceeds 24 float64 NEON registers", len(p.Nodes))
		}
	default:
		if sm, ok := LookupSinkMeta(p.Sink); ok {
			return fmt.Sprintf("unsupported float64 SIMD sink %s", sm.Name)
		}
		return fmt.Sprintf("unsupported float64 SIMD sink %d", p.Sink)
	}
	for _, n := range p.Nodes {
		switch n.Op {
		case OpF64ColRef, OpColRef, OpF64Const, OpParamF64, OpParamI64, OpI64ToF64,
			OpF64Add, OpF64Sub, OpF64Mul, OpF64Div,
			OpF64Neg, OpF64Abs, OpF64Sqrt, OpF64Eq, OpF64Ne, OpF64Lt, OpF64Le, OpF64Gt, OpF64Ge,
			OpAnd, OpOr, OpNot:
		default:
			if om, ok := LookupOpMeta(n.Op); ok {
				return fmt.Sprintf("unsupported float64 SIMD op %s", om.Name)
			}
			return fmt.Sprintf("unsupported float64 SIMD op %d", n.Op)
		}
	}
	return ""
}

// EligibleForARM64F64NEON reports whether vp can execute on the 2-wide float64
// NEON fast path (caller-saved V0..V7, V16..V31; zero spills).
func (vp *VerifiedProgram) EligibleForARM64F64NEON() bool {
	return vp.checkARM64F64NEON() == ""
}

// EmitARM64F64NEON compiles an eligible NOT-NULL float64 program to a 4-row
// unrolled (2 x 2-wide) ARM64 NEON loop (V0..V7, V16..V31; zero spills) with
// a scalar tail for trailing 0..3 rows.
func (vp *VerifiedProgram) EmitARM64F64NEON() ([]uint32, []byte, error) {
	if reason := vp.checkARM64F64NEON(); reason != "" {
		return nil, nil, fmt.Errorf("%w: %s", ErrUnsupported, reason)
	}
	p := &vp.Program
	nodes := p.Nodes
	var a a64Asm

	const (
		regCnt    uint32 = 6
		regSum    uint32 = 7
		regOutPtr uint32 = 7
		vScr      uint32 = 29
		vSum      uint32 = 30
		vCnt      uint32 = 31
	)
	vreg := func(idx int) uint32 {
		return a64VecPool[idx]
	}
	// Preserve strict left-to-right IEEE-754 summation order when OpI64ToF64
	// is present so mixed int64/float64 programs match scalar EvalInterpreted bit-for-bit.
	strictSeqSum := false
	if p.Sink == SinkSumF64 {
		for _, n := range nodes {
			if n.Op == OpI64ToF64 {
				strictSeqSum = true
				break
			}
		}
	}

	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.ldrOff(regCnt, a64Args, offOutCount)
	if p.Sink == SinkSumF64 {
		a.ldrOff(regSum, a64Args, offOutSum)
	} else if p.Sink == SinkProjectF64 {
		a.ldrOff(regOutPtr, a64Args, offOutF64Ptr)
	}
	a.movZ(a64Row, 0, 0)

	if p.Sink != SinkProjectF64 {
		a.neonEor16B(vCnt, vCnt, vCnt)
		a.neonEor16B(vSum, vSum, vSum) // +0.0, +0.0
	}

	a.cmpImm(a64Count, 4)
	skipVec4 := a.pos()
	a.bCond(a64CondLT, 0)

	var colReg [MaxCols]int8
	for c := range colReg {
		colReg[c] = -1
	}
	nextColGPR := uint32(8)
	for c := range p.NumCols {
		bit := uint32(1) << uint(c)
		if (vp.F64ColMask & bit) != 0 {
			if nextColGPR < 16 {
				colReg[c] = int8(nextColGPR)
				a.ldrOff(nextColGPR, a64Args, offF64Cols+uint32(c)*8)
				nextColGPR++
			}
		} else if (vp.UsedCol & bit) != 0 {
			if nextColGPR < 16 {
				colReg[c] = int8(nextColGPR)
				a.ldrOff(nextColGPR, a64Args, offCols+uint32(c)*8)
				nextColGPR++
			}
		}
	}
	for i, n := range nodes {
		switch n.Op {
		case OpF64Const:
			a.loadImm64(a64TmpA, n.Imm)
			a.dup2D(vreg(i), a64TmpA)
		case OpParamF64, OpParamI64:
			a.ldrOff(a64TmpA, a64Args, uint32(offParams+n.Imm*8))
			a.dup2D(vreg(i), a64TmpA)
		}
	}

	emitF64Pair := func(rowOff uint32) {
		for i, n := range nodes {
			vd := vreg(i)
			switch n.Op {
			case OpF64ColRef, OpColRef:
				if r := colReg[n.Col]; r >= 0 {
					a.addLSL(a64TmpA, uint32(r), a64Row, 3)
				} else {
					off := uint32(offCols)
					if n.Op == OpF64ColRef {
						off = uint32(offF64Cols)
					}
					a.ldrOff(a64TmpA, a64Args, off+uint32(n.Col)*8)
					a.addLSL(a64TmpA, a64TmpA, a64Row, 3)
				}
				a.ldrQOff(vd, a64TmpA, rowOff*8)
			case OpF64Const, OpParamF64, OpParamI64:
			case OpI64ToF64:
				a.neonScvtf2D(vd, vreg(int(n.A)))
			case OpF64Add:
				a.neonFadd2D(vd, vreg(int(n.A)), vreg(int(n.B)))
			case OpF64Sub:
				a.neonFsub2D(vd, vreg(int(n.A)), vreg(int(n.B)))
			case OpF64Mul:
				a.neonFmul2D(vd, vreg(int(n.A)), vreg(int(n.B)))
			case OpF64Div:
				a.neonFdiv2D(vd, vreg(int(n.A)), vreg(int(n.B)))
			case OpF64Neg:
				a.neonFneg2D(vd, vreg(int(n.A)))
			case OpF64Abs:
				a.neonFabs2D(vd, vreg(int(n.A)))
			case OpF64Sqrt:
				a.neonFsqrt2D(vd, vreg(int(n.A)))
			case OpF64Eq:
				a.neonFcmeq2D(vd, vreg(int(n.A)), vreg(int(n.B)))
			case OpF64Ne:
				a.neonFcmeq2D(vd, vreg(int(n.A)), vreg(int(n.B)))
				a.neonNot16B(vd, vd)
			case OpF64Gt:
				a.neonFcmgt2D(vd, vreg(int(n.A)), vreg(int(n.B)))
			case OpF64Lt:
				a.neonFcmgt2D(vd, vreg(int(n.B)), vreg(int(n.A)))
			case OpF64Ge:
				a.neonFcmge2D(vd, vreg(int(n.A)), vreg(int(n.B)))
			case OpF64Le:
				a.neonFcmge2D(vd, vreg(int(n.B)), vreg(int(n.A)))
			case OpAnd:
				a.neonAnd16B(vd, vreg(int(n.A)), vreg(int(n.B)))
			case OpOr:
				a.neonOrr16B(vd, vreg(int(n.A)), vreg(int(n.B)))
			case OpNot:
				a.neonNot16B(vd, vreg(int(n.A)))
			}
		}

		if p.Sink == SinkProjectF64 {
			a.addLSL(a64TmpA, regOutPtr, a64Row, 3)
			a.strQOff(vreg(p.ValueNode), a64TmpA, rowOff*8)
			return
		}
		if p.FilterNode >= 0 {
			vf := vreg(p.FilterNode)
			a.neonSub2D(vCnt, vCnt, vf)
			if p.Sink == SinkSumF64 {
				if strictSeqSum {
					a.fmovXtoD(vSum, regSum)
					for lane := range uint32(2) {
						a.umovD(a64TmpA, vf, lane)
						skipL := a.pos()
						a.cbz(a64TmpA, 0)
						a.umovD(a64TmpB, vreg(p.ValueNode), lane)
						a.fmovXtoD(vScr, a64TmpB)
						a.faddD(vSum, vSum, vScr)
						a.patchCBZ(skipL, a64TmpA, a.pos())
					}
					a.fmovDtoX(regSum, vSum)
				} else {
					// Masked accumulate: only add lanes passing filter (avoids Inf/NaN from filtered-out rows).
					a.neonAnd16B(vScr, vf, vreg(p.ValueNode))
					a.neonFadd2D(vSum, vSum, vScr)
				}
			}
		} else {
			a.addImm(regCnt, regCnt, 2)
			if p.Sink == SinkSumF64 {
				if strictSeqSum {
					a.fmovXtoD(vSum, regSum)
					for lane := range uint32(2) {
						a.umovD(a64TmpB, vreg(p.ValueNode), lane)
						a.fmovXtoD(vScr, a64TmpB)
						a.faddD(vSum, vSum, vScr)
					}
					a.fmovDtoX(regSum, vSum)
				} else {
					a.neonFadd2D(vSum, vSum, vreg(p.ValueNode))
				}
			}
		}
	}

	// 4-row unrolled NEON loop preserves exact lane-0 / lane-1 IEEE-754 summation order.
	vec4Head := a.pos()
	emitF64Pair(0)
	emitF64Pair(2)
	a.addImm(a64Row, a64Row, 4)
	a.addImm(a64TmpA, a64Row, 3)
	a.cmp(a64TmpA, a64Count)
	a.bCond(a64CondLT, vec4Head-a.pos())

	if p.Sink != SinkProjectF64 {
		a.umovD(a64TmpA, vCnt, 0)
		a.add(regCnt, regCnt, a64TmpA)
		a.umovD(a64TmpA, vCnt, 1)
		a.add(regCnt, regCnt, a64TmpA)
		if p.Sink == SinkSumF64 && !strictSeqSum {
			a.fmovXtoD(vScr, regSum)
			a.umovD(a64TmpA, vSum, 0)
			a.fmovXtoD(vCnt, a64TmpA)
			a.faddD(vScr, vScr, vCnt)
			a.umovD(a64TmpA, vSum, 1)
			a.fmovXtoD(vCnt, a64TmpA)
			a.faddD(vScr, vScr, vCnt)
			a.fmovDtoX(regSum, vScr)
		}
	}
	a.patchBCond(skipVec4, a64CondLT, a.pos())

	// Flush vector results to args before scalar tail (tail updates args directly).
	if p.Sink == SinkProjectF64 {
		a.add(regCnt, regCnt, a64Row)
	}
	a.strOff(regCnt, a64Args, offOutCount)
	if p.Sink == SinkSumF64 {
		a.strOff(regSum, a64Args, offOutSum)
	}

	// Scalar tail loop for remaining 0..3 rows (uses spill slots so up to 24 nodes work cleanly).
	a.cmp(a64Row, a64Count)
	skipTail := a.pos()
	a.bCond(a64CondGE, 0)
	a.movZ(a64NullLo, 0, 0)
	a.movZ(a64NullHi, 0, 0)
	tailHead := a.pos()
	for i, n := range nodes {
		if err := a.spillEmitNode(i, n, false); err != nil {
			return nil, nil, err
		}
	}
	if p.Sink == SinkProjectF64 {
		a.spillLoadNode(a64TmpA, p.ValueNode)
		a.ldrOff(a64TmpB, a64Args, offOutF64Ptr)
		a.strIdx8(a64TmpA, a64TmpB, a64Row)
		a.spillEmitIncOutCount()
	} else {
		skipF := -1
		if p.FilterNode >= 0 {
			a.spillLoadNode(a64TmpA, p.FilterNode)
			skipF = a.pos()
			a.cbz(a64TmpA, 0)
		}
		if p.Sink == SinkSumF64 {
			a.spillLoadNode(a64TmpA, p.ValueNode)
			a.ldrOff(a64TmpB, a64Args, offOutSum)
			a.fmovXtoD(0, a64TmpB)
			a.fmovXtoD(1, a64TmpA)
			a.faddD(0, 0, 1)
			a.fmovDtoX(a64TmpB, 0)
			a.strOff(a64TmpB, a64Args, offOutSum)
		}
		a.spillEmitIncOutCount()
		if skipF >= 0 {
			a.patchCBZ(skipF, a64TmpA, a.pos())
		}
	}
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, tailHead-a.pos())
	a.patchBCond(skipTail, a64CondGE, a.pos())

	a.patchCBZ(earlyRet, a64Count, a.pos())
	a.emit(a64RET)

	return a.finalize(VerifyARM64Code, "arm64-f64-neon")
}
