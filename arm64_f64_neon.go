package exprjit

import (
	"fmt"
	"math"
)

func isARM64F64NEONOp(op Op) bool {
	switch op {
	case OpF64ColRef, OpColRef, OpF64Const, OpParamF64, OpParamI64, OpI64ToF64,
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

func isARM64F64MultiAggNEONOp(op Op) bool {
	if isARM64F64NEONOp(op) {
		return true
	}
	switch op {
	case OpConstI64, OpAdd, OpSub, OpNeg, OpAbs,
		OpBitAnd, OpBitOr, OpBitXor,
		OpEq, OpNe, OpLt, OpLe, OpGt, OpGe,
		OpBetween, OpSelect:
		return true
	default:
		return false
	}
}

func (vp *VerifiedProgram) checkARM64F64NEON() string {
	if vp == nil {
		return "nil program"
	}
	p := &vp.Program
	needsScr := false
	for _, n := range p.Nodes {
		if !isARM64F64NEONOp(n.Op) {
			if om, ok := LookupOpMeta(n.Op); ok {
				return fmt.Sprintf("unsupported float64 SIMD op %s", om.Name)
			}
			return fmt.Sprintf("unsupported float64 SIMD op %d", n.Op)
		}
		switch n.Op {
		case OpF64Min2, OpF64Max2, OpF64Between:
			needsScr = true
		}
	}
	switch p.Sink {
	case SinkSumF64, SinkCount:
		if len(p.Nodes) > 21 {
			return fmt.Sprintf("node count %d exceeds 21 float64 NEON registers", len(p.Nodes))
		}
	case SinkProjectF64:
		if p.FilterNode >= 0 {
			return "ProjectF64 with FilterNode is not SIMD-eligible"
		}
		limit := 24
		if needsScr {
			limit = 23
		}
		if len(p.Nodes) > limit {
			return fmt.Sprintf("node count %d exceeds %d float64 NEON registers", len(p.Nodes), limit)
		}
	case SinkFilterIndices:
		limit := 24
		if needsScr {
			limit = 23
		}
		if len(p.Nodes) > limit {
			return fmt.Sprintf("node count %d exceeds %d float64 NEON registers", len(p.Nodes), limit)
		}
	case SinkFilterBitmask:
		if len(p.Nodes) > 22 {
			return fmt.Sprintf("node count %d exceeds 22 float64 NEON registers", len(p.Nodes))
		}
	case SinkMinMaxSumCountF64:
		limit := 16
		if p.FilterNode >= 0 {
			limit = 15
		}
		if len(p.Nodes) > limit {
			return fmt.Sprintf("node count %d exceeds %d float64 NEON MinMaxSumCount registers", len(p.Nodes), limit)
		}
	default:
		if sm, ok := LookupSinkMeta(p.Sink); ok {
			return fmt.Sprintf("unsupported float64 SIMD sink %s", sm.Name)
		}
		return fmt.Sprintf("unsupported float64 SIMD sink %d", p.Sink)
	}
	return ""
}

// EligibleForARM64F64NEON reports whether vp can execute on the 2-wide float64
// NEON fast path (caller-saved V0..V7, V16..V31; zero spills).
func (vp *VerifiedProgram) EligibleForARM64F64NEON() bool {
	return vp.checkARM64F64NEON() == ""
}

func (a *a64Asm) emitF64NEONNode(i int, n Node, nodes []Node, colReg *[MaxCols]int8, vreg func(int) uint32, vScr uint32) {
	vd := vreg(i)
	switch n.Op {
	case OpF64ColRef, OpColRef:
		// Handled by caller with rowOff.
	case OpF64Const, OpConstI64, OpParamF64, OpParamI64:
		// Hoisted outside loop.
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
	case OpF64Min2:
		// Matches EvalInterpreted: if A <= B { A } else { B } (NaN -> B, -0.0/+0.0 -> A).
		va, vb := vreg(int(n.A)), vreg(int(n.B))
		a.neonFcmge2D(vScr, vb, va)
		a.neonBsl16B(vScr, va, vb)
		a.neonOrr16B(vd, vScr, vScr)
	case OpF64Max2:
		// Matches EvalInterpreted: if A >= B { A } else { B } (NaN -> B, -0.0/+0.0 -> A).
		va, vb := vreg(int(n.A)), vreg(int(n.B))
		a.neonFcmge2D(vScr, va, vb)
		a.neonBsl16B(vScr, va, vb)
		a.neonOrr16B(vd, vScr, vScr)
	case OpF64Between:
		// Matches EvalInterpreted: A >= B && A <= C (IEEE-754 ordered, FALSE on NaN).
		va, vb, vc := vreg(int(n.A)), vreg(int(n.B)), vreg(int(n.C))
		a.neonFcmge2D(vScr, vc, va)
		a.neonFcmge2D(vd, va, vb)
		a.neonAnd16B(vd, vd, vScr)
	case OpF64Select, OpSelect:
		a.neonOrr16B(vd, vreg(int(n.A)), vreg(int(n.A)))
		a.neonBsl16B(vd, vreg(int(n.B)), vreg(int(n.C)))
	case OpAdd:
		a.neonAdd2D(vd, vreg(int(n.A)), vreg(int(n.B)))
	case OpSub:
		a.neonSub2D(vd, vreg(int(n.A)), vreg(int(n.B)))
	case OpNeg:
		a.neonNeg2D(vd, vreg(int(n.A)))
	case OpAbs:
		a.neonAbs2D(vd, vreg(int(n.A)))
	case OpBitAnd, OpAnd:
		a.neonAnd16B(vd, vreg(int(n.A)), vreg(int(n.B)))
	case OpBitOr, OpOr:
		a.neonOrr16B(vd, vreg(int(n.A)), vreg(int(n.B)))
	case OpBitXor:
		a.neonEor16B(vd, vreg(int(n.A)), vreg(int(n.B)))
	case OpNot:
		a.neonNot16B(vd, vreg(int(n.A)))
	case OpEq:
		a.neonCmeq2D(vd, vreg(int(n.A)), vreg(int(n.B)))
	case OpNe:
		a.neonCmeq2D(vd, vreg(int(n.A)), vreg(int(n.B)))
		a.neonNot16B(vd, vd)
	case OpGt:
		a.neonCmgt2D(vd, vreg(int(n.A)), vreg(int(n.B)))
	case OpLt:
		a.neonCmgt2D(vd, vreg(int(n.B)), vreg(int(n.A)))
	case OpGe:
		a.neonCmge2D(vd, vreg(int(n.A)), vreg(int(n.B)))
	case OpLe:
		a.neonCmge2D(vd, vreg(int(n.B)), vreg(int(n.A)))
	case OpBetween:
		va, vb, vc := vreg(int(n.A)), vreg(int(n.B)), vreg(int(n.C))
		a.neonCmge2D(vScr, vc, va)
		a.neonCmge2D(vd, va, vb)
		a.neonAnd16B(vd, vd, vScr)
	}
	_ = nodes
	_ = colReg
}

func (a *a64Asm) emitF64NEONColHoist(vp *VerifiedProgram) [MaxCols]int8 {
	p := &vp.Program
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
	return colReg
}

func (a *a64Asm) emitF64NEONConstHoist(nodes []Node, vreg func(int) uint32) {
	for i, n := range nodes {
		switch n.Op {
		case OpF64Const, OpConstI64:
			a.loadImm64(a64TmpA, n.Imm)
			a.dup2D(vreg(i), a64TmpA)
		case OpParamF64, OpParamI64:
			a.ldrOff(a64TmpA, a64Args, uint32(offParams+n.Imm*8))
			a.dup2D(vreg(i), a64TmpA)
		}
	}
}

func (a *a64Asm) emitF64NEONCheckSpecial(vBad, vVal, vMask, vNegZ, vScr uint32, filtered bool) {
	// Sets lanes of vBad to all-1s if passing lane is NaN or -0.0.
	a.neonFcmeq2D(vBad, vVal, vVal) // all-1s if not NaN
	a.neonNot16B(vBad, vBad)        // all-1s if NaN
	a.neonCmeq2D(vScr, vVal, vNegZ) // all-1s if -0.0
	a.neonOrr16B(vBad, vBad, vScr)
	if filtered {
		a.neonAnd16B(vBad, vBad, vMask)
	}
}

func (a *a64Asm) emitF64NEONUpdateMinMax(vMin, vMax, vVal, vMask, vScr uint32, filtered bool) {
	// vMin = (mask & (vMin > val)) ? val : vMin
	a.neonFcmgt2D(vScr, vMin, vVal)
	if filtered {
		a.neonAnd16B(vScr, vScr, vMask)
	}
	a.neonBsl16B(vScr, vVal, vMin)
	a.neonOrr16B(vMin, vScr, vScr)
	// vMax = (mask & (val > vMax)) ? val : vMax
	a.neonFcmgt2D(vScr, vVal, vMax)
	if filtered {
		a.neonAnd16B(vScr, vScr, vMask)
	}
	a.neonBsl16B(vScr, vVal, vMax)
	a.neonOrr16B(vMax, vScr, vScr)
}

// EmitARM64F64NEON compiles an eligible NOT-NULL float64 program to a 4-row
// unrolled (2 x 2-wide) ARM64 NEON loop (V0..V7, V16..V31; zero spills) with
// a scalar tail for trailing 0..3 rows (and exact IEEE-754 NaN / -0.0 handling).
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
		regNibble uint32 = 7
		vCnt      uint32 = 31
		vSum      uint32 = 30
		vMin      uint32 = 29
		vMax      uint32 = 28
		vNegZ     uint32 = 26
		vBad      uint32 = 25
		vPrevV    uint32 = 24
		vPrevF    uint32 = 23
	)
	isMM := p.Sink == SinkMinMaxSumCountF64
	isSum := p.Sink == SinkSumF64 || isMM
	isFilterBitmask := p.Sink == SinkFilterBitmask
	isFilterIdx := p.Sink == SinkFilterIndices
	isProj := p.Sink == SinkProjectF64

	vScr := uint32(29)
	if isMM {
		vScr = 27
	} else if isProj || isFilterIdx {
		vScr = 31
	} else if isFilterBitmask {
		vScr = 30
	}

	dualMM := false
	var vMin2, vMax2 uint32
	if isMM {
		maxNodes := 16
		if p.FilterNode >= 0 {
			maxNodes = 15
		}
		if len(nodes)+2 <= maxNodes {
			dualMM = true
			vMin2 = a64VecPool[maxNodes-2]
			vMax2 = a64VecPool[maxNodes-1]
		}
	}

	vreg := func(idx int) uint32 {
		return a64VecPool[idx]
	}

	// Preserve strict left-to-right IEEE-754 summation order when OpI64ToF64
	// is present so mixed int64/float64 programs match scalar EvalInterpreted bit-for-bit.
	strictSeqSum := false
	if isSum {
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
	if isSum {
		a.ldrOff(regSum, a64Args, offOutSum)
	} else if isProj {
		a.ldrOff(regOutPtr, a64Args, offOutF64Ptr)
	}
	a.movZ(a64Row, 0, 0)

	usesVecCnt := p.Sink == SinkCount || isSum || isFilterBitmask
	if usesVecCnt {
		a.neonEor16B(vCnt, vCnt, vCnt)
	}
	if isSum {
		a.neonEor16B(vSum, vSum, vSum) // +0.0, +0.0
	}
	if isMM {
		a.loadImm64(a64TmpA, int64(math.Float64bits(math.Inf(1))))
		a.dup2D(vMin, a64TmpA)
		if dualMM {
			a.dup2D(vMin2, a64TmpA)
		}
		a.loadImm64(a64TmpA, int64(math.Float64bits(math.Inf(-1))))
		a.dup2D(vMax, a64TmpA)
		if dualMM {
			a.dup2D(vMax2, a64TmpA)
		}
		a.loadImm64(a64TmpA, -1<<63)
		a.dup2D(vNegZ, a64TmpA)
	}

	a.cmpImm(a64Count, 4)
	skipVec4 := a.pos()
	a.bCond(a64CondLT, 0)

	colReg := a.emitF64NEONColHoist(vp)
	a.emitF64NEONConstHoist(nodes, vreg)

	emitF64PairEval := func(rowOff uint32) {
		for i, n := range nodes {
			vd := vreg(i)
			if n.Op == OpF64ColRef || n.Op == OpColRef {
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
				continue
			}
			a.emitF64NEONNode(i, n, nodes, &colReg, vreg, vScr)
		}
	}

	emitSeqSumPair := func(vv, vf uint32, filtered bool) {
		a.fmovXtoD(vSum, regSum)
		for lane := range uint32(2) {
			skipL := -1
			if filtered {
				a.umovD(a64TmpA, vf, lane)
				skipL = a.pos()
				a.cbz(a64TmpA, 0)
			}
			a.umovD(a64TmpB, vv, lane)
			a.fmovXtoD(vScr, a64TmpB)
			a.faddD(vSum, vSum, vScr)
			if skipL >= 0 {
				a.patchCBZ(skipL, a64TmpA, a.pos())
			}
		}
		a.fmovDtoX(regSum, vSum)
	}

	vec4Head := a.pos()
	bail1, bail2 := -1, -1
	if isMM {
		filtered := p.FilterNode >= 0
		emitF64PairEval(0)
		vv0 := vreg(p.ValueNode)
		a.neonOrr16B(vPrevV, vv0, vv0)
		if filtered {
			vf0 := vreg(p.FilterNode)
			a.neonOrr16B(vPrevF, vf0, vf0)
		}
		// Check pair 0 for NaN or -0.0 before committing any state.
		a.emitF64NEONCheckSpecial(vBad, vPrevV, vPrevF, vNegZ, vScr, filtered)
		a.umovD(a64TmpA, vBad, 0)
		a.umovD(a64TmpB, vBad, 1)
		a.orr(a64TmpA, a64TmpA, a64TmpB)
		bail1 = a.pos()
		a.cbnz(a64TmpA, 0)

		emitF64PairEval(2)
		vv1 := vreg(p.ValueNode)
		vf1 := uint32(0)
		if filtered {
			vf1 = vreg(p.FilterNode)
		}
		// Check pair 1 for NaN or -0.0 before committing either pair.
		a.emitF64NEONCheckSpecial(vBad, vv1, vf1, vNegZ, vScr, filtered)
		a.umovD(a64TmpA, vBad, 0)
		a.umovD(a64TmpB, vBad, 1)
		a.orr(a64TmpA, a64TmpA, a64TmpB)
		bail2 = a.pos()
		a.cbnz(a64TmpA, 0)

		// Both pairs are strictly ordered and free of NaN and -0.0.
		if filtered {
			a.neonSub2D(vCnt, vCnt, vPrevF)
			a.neonSub2D(vCnt, vCnt, vf1)
			if strictSeqSum {
				emitSeqSumPair(vPrevV, vPrevF, true)
				emitSeqSumPair(vv1, vf1, true)
			} else {
				a.neonAnd16B(vScr, vPrevF, vPrevV)
				a.neonFadd2D(vSum, vSum, vScr)
				a.neonAnd16B(vScr, vf1, vv1)
				a.neonFadd2D(vSum, vSum, vScr)
			}
		} else {
			a.addImm(regCnt, regCnt, 4)
			if strictSeqSum {
				emitSeqSumPair(vPrevV, 0, false)
				emitSeqSumPair(vv1, 0, false)
			} else {
				a.neonFadd2D(vSum, vSum, vPrevV)
				a.neonFadd2D(vSum, vSum, vv1)
			}
		}
		a.emitF64NEONUpdateMinMax(vMin, vMax, vPrevV, vPrevF, vScr, filtered)
		curMin, curMax := vMin, vMax
		if dualMM {
			curMin, curMax = vMin2, vMax2
		}
		a.emitF64NEONUpdateMinMax(curMin, curMax, vv1, vf1, vScr, filtered)
	} else {
		emitPair := func(rowOff uint32) {
			emitF64PairEval(rowOff)
			switch p.Sink {
			case SinkProjectF64:
				a.addLSL(a64TmpA, regOutPtr, a64Row, 3)
				a.strQOff(vreg(p.ValueNode), a64TmpA, rowOff*8)
			case SinkFilterBitmask, SinkFilterIndices:
				if p.FilterNode >= 0 {
					vf := vreg(p.FilterNode)
					if isFilterBitmask {
						a.neonSub2D(vCnt, vCnt, vf)
					}
					if rowOff == 0 {
						a.umovD(a64TmpA, vf, 0)
						a.ubfx1(regNibble, a64TmpA, 0)
						a.umovD(a64TmpA, vf, 1)
						a.bfi1(regNibble, a64TmpA, 1)
					} else {
						a.umovD(a64TmpA, vf, 0)
						a.bfi1(regNibble, a64TmpA, 2)
						a.umovD(a64TmpA, vf, 1)
						a.bfi1(regNibble, a64TmpA, 3)
					}
				} else if rowOff == 0 {
					a.movZ(regNibble, 0xF, 0)
					if isFilterBitmask {
						a.addImm(regCnt, regCnt, 4)
					}
				}
			default: // SinkCount, SinkSumF64
				if p.FilterNode >= 0 {
					vf := vreg(p.FilterNode)
					a.neonSub2D(vCnt, vCnt, vf)
					if p.Sink == SinkSumF64 {
						if strictSeqSum {
							emitSeqSumPair(vreg(p.ValueNode), vf, true)
						} else {
							a.neonAnd16B(vScr, vf, vreg(p.ValueNode))
							a.neonFadd2D(vSum, vSum, vScr)
						}
					}
				} else {
					a.addImm(regCnt, regCnt, 2)
					if p.Sink == SinkSumF64 {
						if strictSeqSum {
							emitSeqSumPair(vreg(p.ValueNode), 0, false)
						} else {
							a.neonFadd2D(vSum, vSum, vreg(p.ValueNode))
						}
					}
				}
			}
		}
		emitPair(0)
		emitPair(2)

		if isFilterBitmask {
			skipZero := -1
			if p.FilterNode >= 0 {
				skipZero = a.pos()
				a.cbz(regNibble, 0)
			}
			a.ldrOff(a64TmpC, a64Args, offOutBitmaskPtr)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.ldrIdx8(a64TmpA, a64TmpC, a64TmpB)
			a.lslv(a64TmpB, regNibble, a64Row)
			a.orr(a64TmpA, a64TmpA, a64TmpB)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.strIdx8(a64TmpA, a64TmpC, a64TmpB)
			if skipZero >= 0 {
				a.patchCBZ(skipZero, regNibble, a.pos())
			}
		} else if isFilterIdx {
			skipEmit := -1
			if p.FilterNode >= 0 {
				skipEmit = a.pos()
				a.cbz(regNibble, 0)
			}
			a.ldrOff(a64TmpC, a64Args, offOutIndices)
			a.ldrOff(a64TmpA, a64Args, offRowBase)
			a.add(a64TmpA, a64TmpA, a64Row)
			for k := range uint32(4) {
				a.strWIdx4(a64TmpA, a64TmpC, regCnt)
				if p.FilterNode >= 0 {
					a.ubfx1(a64TmpB, regNibble, k)
					a.add(regCnt, regCnt, a64TmpB)
				} else {
					a.addImm(regCnt, regCnt, 1)
				}
				if k < 3 {
					a.addImm(a64TmpA, a64TmpA, 1)
				}
			}
			if skipEmit >= 0 {
				a.patchCBZ(skipEmit, regNibble, a.pos())
			}
		}
	}

	// 4-row unrolled NEON loop tail (strictly verified pattern).
	a.addImm(a64Row, a64Row, 4)
	a.addImm(a64TmpA, a64Row, 3)
	a.cmp(a64TmpA, a64Count)
	a.bCond(a64CondLT, vec4Head-a.pos())

	flushVec := a.pos()
	if bail1 >= 0 {
		a.patchCBNZ(bail1, a64TmpA, flushVec)
	}
	if bail2 >= 0 {
		a.patchCBNZ(bail2, a64TmpA, flushVec)
	}

	if usesVecCnt {
		a.umovD(a64TmpA, vCnt, 0)
		a.umovD(a64TmpB, vCnt, 1)
		a.add(a64TmpA, a64TmpA, a64TmpB)
		a.add(regCnt, regCnt, a64TmpA)
		if isSum && !strictSeqSum {
			a.fmovXtoD(vScr, regSum)
			a.umovD(a64TmpB, vSum, 0)
			a.fmovXtoD(vCnt, a64TmpB)
			a.faddD(vScr, vScr, vCnt)
			a.umovD(a64TmpB, vSum, 1)
			a.fmovXtoD(vCnt, a64TmpB)
			a.faddD(vScr, vScr, vCnt)
			a.fmovDtoX(regSum, vScr)
		}
		if isMM {
			matchedReg := a64TmpA
			if p.FilterNode < 0 {
				matchedReg = a64Row
			}
			skipMerge := a.pos()
			a.cbz(matchedReg, 0)
			if dualMM {
				a.neonFcmgt2D(vScr, vMin, vMin2)
				a.neonBsl16B(vScr, vMin2, vMin)
				a.neonOrr16B(vMin, vScr, vScr)
				a.neonFcmgt2D(vScr, vMax2, vMax)
				a.neonBsl16B(vScr, vMax2, vMax)
				a.neonOrr16B(vMax, vScr, vScr)
			}
			// Horizontal min: vMin[0], vMin[1] -> a64TmpA
			a.umovD(a64TmpA, vMin, 0)
			a.umovD(a64TmpB, vMin, 1)
			a.fmovXtoD(vScr, a64TmpA)
			a.fmovXtoD(vCnt, a64TmpB)
			a.fcmpD(vCnt, vScr)
			a.csel(a64TmpA, a64TmpB, a64TmpA, a64CondMI)
			// Horizontal max: vMax[0], vMax[1] -> a64TmpC
			a.umovD(a64TmpB, vMax, 0)
			a.fmovXtoD(vScr, a64TmpB)
			a.umovD(a64TmpC, vMax, 1)
			a.fmovXtoD(vCnt, a64TmpC)
			a.fcmpD(vCnt, vScr)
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
			// Merge clean vecMin into existing args.OutMin (preserves existing NaN or -0.0).
			a.ldrOff(a64TmpB, a64Args, offOutMin)
			a.fmovXtoD(vScr, a64TmpB)
			a.fmovXtoD(vCnt, a64TmpA)
			a.fcmpD(vCnt, vScr)
			a.csel(a64TmpB, a64TmpA, a64TmpB, a64CondMI)
			a.strOff(a64TmpB, a64Args, offOutMin)
			// Merge clean vecMax into existing args.OutMax (preserves existing NaN or -0.0).
			a.ldrOff(a64TmpB, a64Args, offOutMax)
			a.fmovXtoD(vScr, a64TmpB)
			a.fmovXtoD(vCnt, a64TmpC)
			a.fcmpD(vCnt, vScr)
			a.csel(a64TmpB, a64TmpC, a64TmpB, a64CondGT)
			a.strOff(a64TmpB, a64Args, offOutMax)
			a.patchB(doneMerge, a.pos())
			a.patchCBZ(skipMerge, matchedReg, a.pos())
		}
	}
	a.patchBCond(skipVec4, a64CondLT, a.pos())

	// Flush vector results to args before scalar tail (tail updates args directly).
	if isProj {
		a.add(regCnt, regCnt, a64Row)
	}
	a.strOff(regCnt, a64Args, offOutCount)
	if isSum {
		a.strOff(regSum, a64Args, offOutSum)
	}

	// Scalar tail loop for remaining rows (and any rows from NaN/-0.0 bailout).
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
	if isProj {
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
		switch p.Sink {
		case SinkCount:
			a.spillEmitIncOutCount()
		case SinkSumF64, SinkMinMaxSumCountF64:
			a.spillLoadNode(a64TmpA, p.ValueNode)
			a.ldrOff(a64TmpB, a64Args, offOutSum)
			a.fmovXtoD(0, a64TmpB)
			a.fmovXtoD(1, a64TmpA)
			a.faddD(0, 0, 1)
			a.fmovDtoX(a64TmpB, 0)
			a.strOff(a64TmpB, a64Args, offOutSum)
			if isMM {
				a.ldrOff(a64TmpB, a64Args, offHasMin)
				hasM := a.pos()
				a.cbnz(a64TmpB, 0)
				a.strOff(a64TmpA, a64Args, offOutMin)
				a.strOff(a64TmpA, a64Args, offOutMax)
				a.movZ(a64TmpB, 1, 0)
				a.strOff(a64TmpB, a64Args, offHasMin)
				doneM := a.pos()
				a.b(0)
				a.patchCBNZ(hasM, a64TmpB, a.pos())
				a.ldrOff(a64TmpB, a64Args, offOutMin)
				a.fmovXtoD(0, a64TmpB)
				a.fcmpD(1, 0)
				a.csel(a64TmpB, a64TmpA, a64TmpB, a64CondMI)
				a.strOff(a64TmpB, a64Args, offOutMin)
				a.ldrOff(a64TmpB, a64Args, offOutMax)
				a.fmovXtoD(0, a64TmpB)
				a.fcmpD(1, 0)
				a.csel(a64TmpB, a64TmpA, a64TmpB, a64CondGT)
				a.strOff(a64TmpB, a64Args, offOutMax)
				a.patchB(doneM, a.pos())
			}
			a.spillEmitIncOutCount()
		case SinkFilterIndices:
			a.ldrOff(a64TmpA, a64Args, offOutCount)
			a.ldrOff(a64TmpB, a64Args, offRowBase)
			a.add(a64TmpB, a64TmpB, a64Row)
			a.ldrOff(a64TmpC, a64Args, offOutIndices)
			a.strWIdx4(a64TmpB, a64TmpC, a64TmpA)
			a.addImm(a64TmpA, a64TmpA, 1)
			a.strOff(a64TmpA, a64Args, offOutCount)
		case SinkFilterBitmask:
			a.ldrOff(a64TmpC, a64Args, offOutBitmaskPtr)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.ldrIdx8(a64TmpA, a64TmpC, a64TmpB)
			a.movZ(a64TmpB, 1, 0)
			a.lslv(a64TmpB, a64TmpB, a64Row)
			a.orr(a64TmpA, a64TmpA, a64TmpB)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.strIdx8(a64TmpA, a64TmpC, a64TmpB)
			a.spillEmitIncOutCount()
		}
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

// EmitARM64F64MultiAggNEON compiles a NOT-NULL float64 or mixed int64/float64
// SinkMultiAgg program into a single-pass NEON kernel (4-row unrolled whenever
// register budget permits, with exact IEEE-754 NaN / -0.0 handling) verified by
// VerifyARM64Code.
func (vp *VerifiedProgram) EmitARM64F64MultiAggNEON() ([]uint32, []byte, error) {
	if vp == nil || vp.Program.Sink != SinkMultiAgg || len(vp.Program.Aggs) == 0 || len(vp.Program.Aggs) > MaxAggs {
		return nil, nil, fmt.Errorf("%w: invalid SinkMultiAgg program", ErrUnsupported)
	}
	p := &vp.Program
	nodes := p.Nodes
	for _, n := range nodes {
		if !isARM64F64MultiAggNEONOp(n.Op) {
			if om, ok := LookupOpMeta(n.Op); ok {
				return nil, nil, fmt.Errorf("%w: unsupported float64 multi-agg SIMD op %s", ErrUnsupported, om.Name)
			}
			return nil, nil, fmt.Errorf("%w: unsupported float64 multi-agg SIMD op %d", ErrUnsupported, n.Op)
		}
	}
	strictSeqSum := false
	for _, n := range nodes {
		if n.Op == OpI64ToF64 {
			strictSeqSum = true
			break
		}
	}
	hasF64MinMax := false
	activeAggs := 0
	for _, agg := range p.Aggs {
		switch agg.Op {
		case AggCount:
			if agg.ValueNode != -1 && int(agg.ValueNode) >= len(nodes) {
				return nil, nil, fmt.Errorf("%w: AggCount ValueNode out of bounds", ErrInvalidIR)
			}
		case AggSumF64:
			if !strictSeqSum {
				activeAggs++
			}
		case AggMinF64, AggMaxF64:
			hasF64MinMax = true
			activeAggs++
		case AggSumI64, AggMinI64, AggMaxI64:
			activeAggs++
		default:
			return nil, nil, fmt.Errorf("%w: unsupported AggOp %d", ErrUnsupported, agg.Op)
		}
	}

	// Collect unique value nodes that must be saved across pair-0/pair-1 NaN/-0.0 check.
	var saveNodeIdx [MaxAggs]int
	var nodeSaveSlot [MaxOps]int8
	for i := range nodeSaveSlot {
		nodeSaveSlot[i] = -1
	}
	numSaveVal := 0
	if hasF64MinMax {
		for _, agg := range p.Aggs {
			if agg.Op == AggCount {
				continue
			}
			vn := int(agg.ValueNode)
			if nodeSaveSlot[vn] < 0 {
				nodeSaveSlot[vn] = int8(numSaveVal)
				saveNodeIdx[numSaveVal] = vn
				numSaveVal++
			}
		}
	}
	saveFilter := hasF64MinMax && p.FilterNode >= 0
	numSave := numSaveVal
	if saveFilter {
		numSave++
	}

	// Register budget within a64VecPool[0..23] (V0..V7, V16..V31).
	const (
		vCnt  uint32 = 31 // [23]
		vScr  uint32 = 30 // [22]
		vNegZ uint32 = 29 // [21] (only if hasF64MinMax)
		vBad  uint32 = 28 // [20] (only if hasF64MinMax)
	)
	baseAvail := 22
	if hasF64MinMax {
		baseAvail = 20
	} else if strictSeqSum {
		baseAvail = 21
	}
	unroll4 := true
	dual := false
	if hasF64MinMax {
		if len(nodes)+activeAggs+numSave <= baseAvail {
			unroll4 = true
			dual = len(nodes)+2*activeAggs+numSave <= baseAvail
		} else if len(nodes)+activeAggs <= baseAvail {
			unroll4 = false
			dual = false
		} else {
			return nil, nil, fmt.Errorf("%w: float64 multi-agg exceeds 24 NEON registers", ErrUnsupported)
		}
	} else {
		if len(nodes)+activeAggs > baseAvail {
			return nil, nil, fmt.Errorf("%w: float64 multi-agg exceeds 24 NEON registers", ErrUnsupported)
		}
		unroll4 = true
		dual = len(nodes)+2*activeAggs <= baseAvail
	}

	vreg := func(idx int) uint32 {
		return a64VecPool[idx]
	}
	usesVecAgg := func(ai int) bool {
		op := p.Aggs[ai].Op
		return op != AggCount && !(strictSeqSum && op == AggSumF64)
	}

	var vAgg1 [MaxAggs]uint32
	var vAgg2 [MaxAggs]uint32
	nextPool := len(nodes)
	for ai := range p.Aggs {
		if !usesVecAgg(ai) {
			continue
		}
		vAgg1[ai] = a64VecPool[nextPool]
		nextPool++
	}
	if dual {
		for ai := range p.Aggs {
			if !usesVecAgg(ai) {
				continue
			}
			vAgg2[ai] = a64VecPool[nextPool]
			nextPool++
		}
	}
	var vSaveVal [MaxAggs]uint32
	var vSaveF uint32
	if hasF64MinMax && unroll4 {
		for k := range numSaveVal {
			vSaveVal[k] = a64VecPool[nextPool]
			nextPool++
		}
		if saveFilter {
			vSaveF = a64VecPool[nextPool]
			nextPool++
		}
	}

	var a a64Asm
	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.movZ(a64Row, 0, 0)

	minVecRows := uint32(4)
	if !unroll4 {
		minVecRows = 2
	}
	a.cmpImm(a64Count, minVecRows)
	skipVec := a.pos()
	a.bCond(a64CondLT, 0)

	colReg := a.emitF64NEONColHoist(vp)
	a.emitF64NEONConstHoist(nodes, vreg)

	// Initialize shared count and per-agg accumulators.
	a.neonEor16B(vCnt, vCnt, vCnt)
	if hasF64MinMax {
		a.loadImm64(a64TmpA, -1<<63)
		a.dup2D(vNegZ, a64TmpA)
	}
	initAgg := func(va uint32, op AggOp) {
		switch op {
		case AggSumI64, AggSumF64:
			a.neonEor16B(va, va, va)
		case AggMinI64:
			a.loadImm64(a64TmpA, int64(0x7FFFFFFFFFFFFFFF))
			a.dup2D(va, a64TmpA)
		case AggMaxI64:
			a.loadImm64(a64TmpA, -1<<63)
			a.dup2D(va, a64TmpA)
		case AggMinF64:
			a.loadImm64(a64TmpA, int64(math.Float64bits(math.Inf(1))))
			a.dup2D(va, a64TmpA)
		case AggMaxF64:
			a.loadImm64(a64TmpA, int64(math.Float64bits(math.Inf(-1))))
			a.dup2D(va, a64TmpA)
		}
	}
	for ai, agg := range p.Aggs {
		if !usesVecAgg(ai) {
			continue
		}
		initAgg(vAgg1[ai], agg.Op)
		if dual {
			initAgg(vAgg2[ai], agg.Op)
		}
	}

	emitPairEval := func(rowOff uint32) {
		for i, n := range nodes {
			vd := vreg(i)
			if n.Op == OpF64ColRef || n.Op == OpColRef {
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
				continue
			}
			a.emitF64NEONNode(i, n, nodes, &colReg, vreg, vScr)
		}
	}

	vSeqTmp := vBad // V28 when hasF64MinMax; V29 when !hasF64MinMax (reserved via baseAvail=21)
	if !hasF64MinMax {
		vSeqTmp = 29
	}

	// Main vector loop.
	vecHead := a.pos()
	var emitCommit func(useSecond, useSaved bool)
	emitCommit = func(useSecond, useSaved bool) {
		filtered := p.FilterNode >= 0
		vf := uint32(0)
		if filtered {
			if useSaved {
				vf = vSaveF
			} else {
				vf = vreg(p.FilterNode)
			}
			a.neonSub2D(vCnt, vCnt, vf)
		}
		for ai, agg := range p.Aggs {
			if agg.Op == AggCount {
				continue
			}
			vv := vreg(int(agg.ValueNode))
			if useSaved {
				vv = vSaveVal[nodeSaveSlot[agg.ValueNode]]
			}
			if strictSeqSum && agg.Op == AggSumF64 {
				valOff := uint32(ai * 16)
				a.ldrOff(a64TmpC, a64Args, offMultiAggOutPtr)
				a.ldrOff(a64TmpA, a64TmpC, valOff)
				a.fmovXtoD(vScr, a64TmpA)
				for lane := range uint32(2) {
					skipL := -1
					if filtered {
						a.umovD(a64TmpA, vf, lane)
						skipL = a.pos()
						a.cbz(a64TmpA, 0)
					}
					a.umovD(a64TmpB, vv, lane)
					a.fmovXtoD(vSeqTmp, a64TmpB)
					a.faddD(vScr, vScr, vSeqTmp)
					if skipL >= 0 {
						a.patchCBZ(skipL, a64TmpA, a.pos())
					}
				}
				a.fmovDtoX(a64TmpA, vScr)
				a.ldrOff(a64TmpC, a64Args, offMultiAggOutPtr)
				a.strOff(a64TmpA, a64TmpC, valOff)
				continue
			}
			va := vAgg1[ai]
			if useSecond {
				va = vAgg2[ai]
			}
			switch agg.Op {
			case AggSumI64:
				if filtered {
					a.neonAnd16B(vScr, vf, vv)
					a.neonAdd2D(va, va, vScr)
				} else {
					a.neonAdd2D(va, va, vv)
				}
			case AggMinI64:
				a.neonCmgt2D(vScr, va, vv)
				if filtered {
					a.neonAnd16B(vScr, vScr, vf)
				}
				a.neonBsl16B(vScr, vv, va)
				a.neonOrr16B(va, vScr, vScr)
			case AggMaxI64:
				a.neonCmgt2D(vScr, vv, va)
				if filtered {
					a.neonAnd16B(vScr, vScr, vf)
				}
				a.neonBsl16B(vScr, vv, va)
				a.neonOrr16B(va, vScr, vScr)
			case AggSumF64:
				if filtered {
					a.neonAnd16B(vScr, vf, vv)
					a.neonFadd2D(va, va, vScr)
				} else {
					a.neonFadd2D(va, va, vv)
				}
			case AggMinF64:
				a.neonFcmgt2D(vScr, va, vv)
				if filtered {
					a.neonAnd16B(vScr, vScr, vf)
				}
				a.neonBsl16B(vScr, vv, va)
				a.neonOrr16B(va, vScr, vScr)
			case AggMaxF64:
				a.neonFcmgt2D(vScr, vv, va)
				if filtered {
					a.neonAnd16B(vScr, vScr, vf)
				}
				a.neonBsl16B(vScr, vv, va)
				a.neonOrr16B(va, vScr, vScr)
			}
		}
	}

	var bails []int
	emitCheckAll := func(useSaved bool) {
		filtered := p.FilterNode >= 0
		vf := uint32(0)
		if filtered {
			if useSaved {
				vf = vSaveF
			} else {
				vf = vreg(p.FilterNode)
			}
		}
		var checkedNodes [MaxAggs]int
		nChecked := 0
		for _, agg := range p.Aggs {
			if agg.Op != AggMinF64 && agg.Op != AggMaxF64 {
				continue
			}
			vn := int(agg.ValueNode)
			dup := false
			for j := range nChecked {
				if checkedNodes[j] == vn {
					dup = true
					break
				}
			}
			if dup {
				continue
			}
			checkedNodes[nChecked] = vn
			nChecked++
			vv := vreg(vn)
			if useSaved {
				vv = vSaveVal[nodeSaveSlot[vn]]
			}
			a.emitF64NEONCheckSpecial(vBad, vv, vf, vNegZ, vScr, filtered)
			a.umovD(a64TmpA, vBad, 0)
			a.umovD(a64TmpB, vBad, 1)
			a.orr(a64TmpA, a64TmpA, a64TmpB)
			bails = append(bails, a.pos())
			a.cbnz(a64TmpA, 0)
		}
	}

	if hasF64MinMax && unroll4 {
		emitPairEval(0)
		for k := range numSaveVal {
			a.neonOrr16B(vSaveVal[k], vreg(saveNodeIdx[k]), vreg(saveNodeIdx[k]))
		}
		if saveFilter {
			vf0 := vreg(p.FilterNode)
			a.neonOrr16B(vSaveF, vf0, vf0)
		}
		emitCheckAll(true)
		emitPairEval(2)
		emitCheckAll(false)
		emitCommit(false, true)
		emitCommit(dual, false)
	} else if hasF64MinMax && !unroll4 {
		emitPairEval(0)
		emitCheckAll(false)
		emitCommit(false, false)
	} else {
		emitPairEval(0)
		emitCommit(false, false)
		emitPairEval(2)
		emitCommit(dual, false)
	}

	if unroll4 {
		a.addImm(a64Row, a64Row, 4)
		a.addImm(a64TmpA, a64Row, 3)
	} else {
		a.addImm(a64Row, a64Row, 2)
		a.addImm(a64TmpA, a64Row, 1)
	}
	a.cmp(a64TmpA, a64Count)
	a.bCond(a64CondLT, vecHead-a.pos())

	flushPos := a.pos()
	for _, bIdx := range bails {
		a.patchCBNZ(bIdx, a64TmpA, flushPos)
	}

	// Merge dual accumulators before horizontal flush.
	if dual {
		for ai, agg := range p.Aggs {
			if !usesVecAgg(ai) {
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
			case AggSumF64:
				a.neonFadd2D(va1, va1, va2)
			case AggMinF64:
				a.neonFcmgt2D(vScr, va1, va2)
				a.neonBsl16B(vScr, va2, va1)
				a.neonOrr16B(va1, vScr, vScr)
			case AggMaxF64:
				a.neonFcmgt2D(vScr, va2, va1)
				a.neonBsl16B(vScr, va2, va1)
				a.neonOrr16B(va1, vScr, vScr)
			}
		}
	}

	// Horizontal flush into args.MultiAggOutPtr and args.OutCount.
	const (
		rAggPtr  uint32 = 8
		rOutCnt  uint32 = 9
		rMatched uint32 = 10
	)
	if p.FilterNode >= 0 {
		a.umovD(a64TmpA, vCnt, 0)
		a.umovD(a64TmpB, vCnt, 1)
		a.add(a64TmpA, a64TmpA, a64TmpB)
	} else {
		a.orr(a64TmpA, a64XZR, a64Row)
	}
	noVecMatch := a.pos()
	a.cbz(a64TmpA, 0)

	a.orr(rMatched, a64XZR, a64TmpA)
	a.ldrOff(rAggPtr, a64Args, offMultiAggOutPtr)
	a.ldrOff(rOutCnt, a64Args, offOutCount)
	a.add(rOutCnt, rOutCnt, rMatched)
	a.strOff(rOutCnt, a64Args, offOutCount)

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
			a.csel(a64TmpA, a64TmpA, a64TmpB, cond)
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			isInit := a.pos()
			a.cbnz(a64TmpB, 0)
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
		case AggSumF64:
			if !strictSeqSum {
				a.ldrOff(a64TmpB, rAggPtr, valOff)
				a.fmovXtoD(vScr, a64TmpB)
				a.umovD(a64TmpA, va, 0)
				a.fmovXtoD(vCnt, a64TmpA)
				a.faddD(vScr, vScr, vCnt)
				a.umovD(a64TmpA, va, 1)
				a.fmovXtoD(vCnt, a64TmpA)
				a.faddD(vScr, vScr, vCnt)
				a.fmovDtoX(a64TmpB, vScr)
				a.orr(a64TmpC, a64XZR, rAggPtr)
				a.strOff(a64TmpB, a64TmpC, valOff)
			}
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			a.add(a64TmpB, a64TmpB, rMatched)
			a.orr(a64TmpC, a64XZR, rAggPtr)
			a.strOff(a64TmpB, a64TmpC, cntOff)
		case AggMinF64, AggMaxF64:
			cond := a64CondMI
			if agg.Op == AggMaxF64 {
				cond = a64CondGT
			}
			a.umovD(a64TmpA, va, 0)
			a.umovD(a64TmpB, va, 1)
			a.fmovXtoD(vScr, a64TmpA)
			a.fmovXtoD(vCnt, a64TmpB)
			a.fcmpD(vCnt, vScr)
			a.csel(a64TmpA, a64TmpB, a64TmpA, cond)
			a.ldrOff(a64TmpB, rAggPtr, cntOff)
			isInit := a.pos()
			a.cbnz(a64TmpB, 0)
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
			a.fmovXtoD(vScr, a64TmpB)
			a.fmovXtoD(vCnt, a64TmpA)
			a.fcmpD(vCnt, vScr)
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

	// Scalar tail (0..3 trailing rows, or any remaining rows after NaN/-0.0 bailout).
	a.ldrOff(rAggPtr, a64Args, offMultiAggOutPtr)
	a.ldrOff(rOutCnt, a64Args, offOutCount)
	a.movZ(a64NullLo, 0, 0)
	a.movZ(a64NullHi, 0, 0)
	tailHead := a.pos()
	for i, n := range nodes {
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
			cond := a64CondMI
			if agg.Op == AggMaxF64 {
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
	return a.finalize(VerifyARM64Code, "arm64-f64-multiagg-neon")
}
