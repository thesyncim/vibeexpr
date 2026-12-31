package exprjit

import "fmt"

func avx2NullOpRejectReason(nodes []Node, n Node) string {
	switch n.Op {
	case OpColRef, OpConstI64, OpNeg, OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor,
		OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpBetween, OpAnd, OpOr, OpNot, OpSelect,
		OpIsNull, OpIsNotNull, OpIsDistinctFrom, OpCoalesce, OpInBitset64:
		return ""
	case OpDivConst, OpModConst:
		if n.Imm == 0 {
			return "division by zero"
		}
		return ""
	case OpParamI64:
		if n.Imm < 0 || n.Imm >= MaxParams {
			return fmt.Sprintf("param slot %d out of range", n.Imm)
		}
		return ""
	case OpShl:
		if n.B < 0 || int(n.B) >= len(nodes) || nodes[n.B].Op != OpConstI64 {
			return "OpShl requires constant shift count"
		}
		return ""
	default:
		m, _ := LookupOpMeta(n.Op)
		return fmt.Sprintf("unsupported op %s", m.Name)
	}
}

func computeMayNull(nodes []Node) []bool {
	mayNull := make([]bool, len(nodes))
	for i, n := range nodes {
		switch n.Op {
		case OpConstI64, OpParamI64, OpIsNull, OpIsNotNull, OpIsDistinctFrom:
			mayNull[i] = false
		case OpColRef:
			mayNull[i] = true
		case OpNeg, OpNot, OpInBitset64, OpDivConst, OpModConst:
			mayNull[i] = mayNull[n.A]
		case OpShl:
			mayNull[i] = mayNull[n.A] || mayNull[n.B]
		case OpCoalesce:
			mayNull[i] = mayNull[n.A] && mayNull[n.B]
		case OpSelect:
			mayNull[i] = mayNull[n.B] || mayNull[n.C]
		case OpBetween:
			mayNull[i] = mayNull[n.A] || mayNull[n.B] || mayNull[n.C]
		default:
			mayNull[i] = mayNull[n.A] || mayNull[n.B]
		}
	}
	return mayNull
}

type avx2NullPlan struct {
	mayNull    []bool
	nullRoot   []int
	valReg     []int
	nullReg    []int
	betweenTmp []int
	valLive    []bool
	nullLive   []bool
	lastVal    []int
	lastNull   []int
	pinnedVal  []bool
	poolSize   int
	yScr       uint8
	yTmp1      uint8
	yTmp2      uint8
	ySum       uint8
	hasYSum    bool
}

func countFreeBits(m uint16) int {
	c := 0
	for m != 0 {
		m &= m - 1
		c++
	}
	return c
}

func avx2NullCanReuseDead(op Op) bool {
	switch op {
	case OpNeg, OpNot, OpShl, OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor,
		OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpSelect, OpInBitset64, OpDivConst, OpModConst:
		return true
	}
	return false
}

func allocAVX2NullRegs(p *Program, poolSize int, mayNull []bool, pinConsts bool) (plan avx2NullPlan, ok bool) {
	nodes := p.Nodes
	n := len(nodes)
	nullRoot := make([]int, n)
	for i, nd := range nodes {
		nullRoot[i] = i
		switch nd.Op {
		case OpNeg, OpNot, OpShl, OpInBitset64, OpDivConst, OpModConst:
			if mayNull[nd.A] {
				nullRoot[i] = nullRoot[nd.A]
			}
		case OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor, OpEq, OpNe, OpLt, OpLe, OpGt, OpGe:
			if mayNull[nd.A] && !mayNull[nd.B] {
				nullRoot[i] = nullRoot[nd.A]
			} else if !mayNull[nd.A] && mayNull[nd.B] {
				nullRoot[i] = nullRoot[nd.B]
			}
		case OpBetween:
			if mayNull[nd.A] && !mayNull[nd.B] && !mayNull[nd.C] {
				nullRoot[i] = nullRoot[nd.A]
			}
		}
	}

	valReg := make([]int, n)
	nullReg := make([]int, n)
	betweenTmp := make([]int, n)
	valLive := make([]bool, n)
	nullLive := make([]bool, n)
	lastVal := make([]int, n)
	lastNull := make([]int, n)
	pinnedVal := make([]bool, n)
	for i := range n {
		valReg[i], nullReg[i], betweenTmp[i] = -1, -1, -1
		lastVal[i], lastNull[i] = -1, -1
	}

	sinkUse := n
	if p.FilterNode >= 0 {
		valLive[p.FilterNode] = true
		lastVal[p.FilterNode] = sinkUse
		if mayNull[p.FilterNode] {
			nr := nullRoot[p.FilterNode]
			nullLive[nr] = true
			if lastNull[nr] < sinkUse {
				lastNull[nr] = sinkUse
			}
		}
	}
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		valLive[p.ValueNode] = true
		lastVal[p.ValueNode] = sinkUse
		if mayNull[p.ValueNode] {
			nr := nullRoot[p.ValueNode]
			nullLive[nr] = true
			if lastNull[nr] < sinkUse {
				lastNull[nr] = sinkUse
			}
		}
	}

	markVal := func(u int32, useAt int) {
		if u >= 0 && int(u) < useAt {
			valLive[u] = true
			if lastVal[u] < useAt {
				lastVal[u] = useAt
			}
		}
	}
	markNull := func(u int32, useAt int) {
		if u >= 0 && int(u) < useAt && mayNull[u] {
			nr := nullRoot[u]
			nullLive[nr] = true
			if lastNull[nr] < useAt {
				lastNull[nr] = useAt
			}
		}
	}

	for i := n - 1; i >= 0; i-- {
		ownNullLive := mayNull[i] && nullRoot[i] == i && nullLive[i]
		if !valLive[i] && !ownNullLive {
			continue
		}
		nd := nodes[i]
		switch nd.Op {
		case OpColRef, OpConstI64, OpParamI64:
		case OpIsNull, OpIsNotNull:
			markNull(nd.A, i)
		case OpNeg, OpNot, OpShl, OpInBitset64, OpDivConst, OpModConst:
			if valLive[i] {
				markVal(nd.A, i)
			}
			if ownNullLive {
				markNull(nd.A, i)
			}
		case OpCoalesce:
			markVal(nd.A, i)
			if mayNull[nd.A] {
				markVal(nd.B, i)
				markNull(nd.A, i)
				if ownNullLive {
					markNull(nd.B, i)
				}
			}
		case OpSelect:
			markVal(nd.A, i)
			markNull(nd.A, i)
			if valLive[i] {
				markVal(nd.B, i)
				markVal(nd.C, i)
			}
			if ownNullLive {
				markNull(nd.B, i)
				markNull(nd.C, i)
			}
		case OpOr:
			if ownNullLive && mayNull[nd.A] && mayNull[nd.B] {
				valLive[i] = true
			}
			markVal(nd.A, i)
			markVal(nd.B, i)
			markNull(nd.A, i)
			markNull(nd.B, i)
		case OpAnd, OpIsDistinctFrom:
			markVal(nd.A, i)
			markVal(nd.B, i)
			markNull(nd.A, i)
			markNull(nd.B, i)
		case OpBetween:
			if ownNullLive && (mayNull[nd.B] || mayNull[nd.C]) {
				valLive[i] = true
			}
			markVal(nd.A, i)
			markVal(nd.B, i)
			markVal(nd.C, i)
			markNull(nd.A, i)
			markNull(nd.B, i)
			markNull(nd.C, i)
		default:
			if valLive[i] {
				markVal(nd.A, i)
				markVal(nd.B, i)
			}
			if ownNullLive {
				markNull(nd.A, i)
				markNull(nd.B, i)
			}
		}
	}

	freeMask := uint16((1 << uint(poolSize)) - 1)
	allocReg := func() int {
		for r := range poolSize {
			if (freeMask & (1 << uint(r))) != 0 {
				freeMask &^= 1 << uint(r)
				return r
			}
		}
		return -1
	}
	if pinConsts {
		for i, nd := range nodes {
			if valLive[i] && (nd.Op == OpConstI64 || nd.Op == OpParamI64) {
				r := allocReg()
				if r < 0 {
					return avx2NullPlan{}, false
				}
				valReg[i] = r
				pinnedVal[i] = true
				lastVal[i] = sinkUse + 1
			}
		}
	}
	freeAt := func(i int) {
		for u := range i {
			if !pinnedVal[u] && valReg[u] >= 0 && lastVal[u] == i &&
				valReg[u] != valReg[i] && valReg[u] != nullReg[i] {
				freeMask |= 1 << uint(valReg[u])
			}
			if nullRoot[u] == u && nullReg[u] >= 0 && lastNull[u] == i &&
				nullReg[u] != valReg[i] && nullReg[u] != nullReg[i] {
				freeMask |= 1 << uint(nullReg[u])
			}
		}
	}

	for i := range n {
		ownNullLive := mayNull[i] && nullRoot[i] == i && nullLive[i]
		if !valLive[i] && !ownNullLive {
			continue
		}
		nd := nodes[i]
		if avx2NullCanReuseDead(nd.Op) {
			ops := [3]int32{nd.A, nd.B, nd.C}
			nOps := 2
			switch nd.Op {
			case OpNeg, OpNot, OpShl, OpInBitset64, OpDivConst, OpModConst:
				nOps = 1
			case OpSelect:
				nOps = 3
			}
			if valLive[i] && !pinnedVal[i] {
				for _, u := range ops[:nOps] {
					if u >= 0 && int(u) < i && !pinnedVal[u] && valReg[u] >= 0 && lastVal[u] == i {
						freeMask |= 1 << uint(valReg[u])
					}
				}
				r := allocReg()
				if r < 0 {
					return avx2NullPlan{}, false
				}
				valReg[i] = r
			}
			if ownNullLive {
				for _, u := range ops[:nOps] {
					if u >= 0 && int(u) < i && mayNull[u] {
						nr := nullRoot[u]
						if nullReg[nr] >= 0 && lastNull[nr] == i {
							freeMask |= 1 << uint(nullReg[nr])
						}
					}
				}
				r := allocReg()
				if r < 0 {
					return avx2NullPlan{}, false
				}
				nullReg[i] = r
			}
			freeAt(i)
			continue
		}
		// Multi-instruction Kleene 3VL ops allocate outputs strictly before freeing dead inputs.
		if nd.Op == OpBetween && ownNullLive && mayNull[nd.B] && mayNull[nd.C] && countFreeBits(freeMask) == 1 {
			// When all 3 nullable inputs occupy 6 of 7 pool YMMs, keep the 1 free reg as yt = gtBA
			// (yScr = gtAC) and alias yV/yN onto two dead distinct value regs after the two compares.
			var deadVals [3]int
			nDead := 0
			for _, u := range [3]int32{nd.A, nd.B, nd.C} {
				if u >= 0 && int(u) < i && !pinnedVal[u] && valReg[u] >= 0 && lastVal[u] == i {
					r := valReg[u]
					dup := false
					for _, d := range deadVals[:nDead] {
						if d == r {
							dup = true
							break
						}
					}
					if !dup {
						deadVals[nDead] = r
						nDead++
					}
				}
			}
			if nDead >= 2 {
				yT := allocReg()
				if yT < 0 {
					return avx2NullPlan{}, false
				}
				betweenTmp[i] = yT
				valReg[i] = deadVals[0]
				nullReg[i] = deadVals[1]
				freeAt(i)
				freeMask |= 1 << uint(yT)
				continue
			}
		}
		if valLive[i] && !pinnedVal[i] {
			r := allocReg()
			if r < 0 {
				return avx2NullPlan{}, false
			}
			valReg[i] = r
		}
		if ownNullLive {
			r := allocReg()
			if r < 0 {
				return avx2NullPlan{}, false
			}
			nullReg[i] = r
		}
		freeAt(i)
	}

	return avx2NullPlan{
		mayNull:    mayNull,
		nullRoot:   nullRoot,
		valReg:     valReg,
		nullReg:    nullReg,
		betweenTmp: betweenTmp,
		valLive:    valLive,
		nullLive:   nullLive,
		lastVal:    lastVal,
		lastNull:   lastNull,
		pinnedVal:  pinnedVal,
		poolSize:   poolSize,
	}, true
}

func (vp *VerifiedProgram) amd64AVX2NullablePlan() (avx2NullPlan, string) {
	if vp == nil {
		return avx2NullPlan{}, "AMD64 AVX2 nullable: nil program"
	}
	p := &vp.Program
	hasYSum := false
	poolSize := 15 // YMM0..YMM14 allocatable, YMM15 = scratch
	switch p.Sink {
	case SinkCount, SinkFilterBitmask, SinkFilterIndices:
	case SinkSumI64, SinkMinMaxSumCount:
		hasYSum = true
		poolSize = 14 // YMM0..YMM13 allocatable, YMM14 = vSum, YMM15 = scratch
	default:
		sm, _ := LookupSinkMeta(p.Sink)
		return avx2NullPlan{}, fmt.Sprintf("AMD64 AVX2 nullable: unsupported sink %s", sm.Name)
	}
	for _, n := range p.Nodes {
		if r := avx2NullOpRejectReason(p.Nodes, n); r != "" {
			return avx2NullPlan{}, "AMD64 AVX2 nullable: " + r
		}
	}
	extra := avx2NeedsExtraScratch(p.Nodes)
	poolSize -= extra
	if poolSize < 1 {
		return avx2NullPlan{}, "AMD64 AVX2 nullable: insufficient YMM registers for op scratch"
	}
	yTmp1 := uint8(poolSize)
	yTmp2 := uint8(poolSize + 1)
	mayNull := computeMayNull(p.Nodes)
	if plan, ok := allocAVX2NullRegs(p, poolSize, mayNull, true); ok {
		plan.yScr = 15
		plan.yTmp1 = yTmp1
		plan.yTmp2 = yTmp2
		plan.ySum = 14
		plan.hasYSum = hasYSum
		return plan, ""
	}
	if plan, ok := allocAVX2NullRegs(p, poolSize, mayNull, false); ok {
		plan.yScr = 15
		plan.yTmp1 = yTmp1
		plan.yTmp2 = yTmp2
		plan.ySum = 14
		plan.hasYSum = hasYSum
		return plan, ""
	}
	return avx2NullPlan{}, fmt.Sprintf("AMD64 AVX2 nullable: live value+null vectors exceed %d-YMM register budget", poolSize)
}

func (a *x64Asm) emitAVX2Popcount4Add(rCnt, rMask4 uint8) {
	a.popcnt(x64R11, rMask4)
	a.addRR(rCnt, x64R11)
}

// EmitAMD64AVX2Nullable compiles a verified nullable int64/3VL program into a
// 4-wide AVX2 validity-mask loop using strictly YMM0..YMM7, exact Kleene 3VL
// truth tables matching EvalInterpreted bit-for-bit, a 1-row scalar tail via
// emitIntScalarNode, and mandatory VZEROUPPER before RET.
func (vp *VerifiedProgram) EmitAMD64AVX2Nullable() ([]byte, error) {
	plan, reason := vp.amd64AVX2NullablePlan()
	if reason != "" {
		return nil, fmt.Errorf("%w: %s", ErrUnsupported, reason)
	}
	p := &vp.Program
	nodes := p.Nodes
	ivs, hasIv := computeNodeIntervals(p)
	mayNull := plan.mayNull
	yScr := plan.yScr
	ySum := plan.ySum
	var a x64Asm

	const (
		rCnt uint8 = x64RAX
		rSum uint8 = x64R10
	)

	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)

	a.loadDisp32(rCnt, x64RDI, offOutCount)
	if plan.hasYSum {
		a.loadDisp32(rSum, x64RDI, offOutSum)
	}
	a.xorRR(x64RSI, x64RSI) // rowIdx = 0
	if plan.hasYSum {
		a.vpxor(ySum, ySum, ySum)
	}

	// Skip 4-wide vector loop when RowCount < 4.
	a.movImm64(x64R9, 4)
	a.cmpRR(x64R8, x64R9)
	skipVec := a.jccRel32(x64CondL)

	// Stage {1, 2, 4, 8} bit-extraction mask into stack-local args.Spill[0..3]
	// before entering the vector loop (reclaimed later by the scalar tail).
	a.loadDisp32(x64R9, x64RDI, offSpill)
	for k := range 4 {
		a.movImm64(x64RCX, int64(1)<<uint(k))
		a.storeDisp32(x64R9, x64RCX, uint32(k*8))
	}

	// Pre-broadcast pinned OpConstI64 and OpParamI64 nodes.
	for i, n := range nodes {
		if !plan.pinnedVal[i] {
			continue
		}
		yd := uint8(plan.valReg[i])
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

	nullOf := func(idx int) uint8 {
		return uint8(plan.nullReg[plan.nullRoot[idx]])
	}
	vecHead := len(a.b)
	for i, n := range nodes {
		ownNullLive := mayNull[i] && plan.nullRoot[i] == i && plan.nullLive[i]
		if !plan.valLive[i] && !ownNullLive {
			continue
		}
		yV := uint8(0)
		if plan.valReg[i] >= 0 {
			yV = uint8(plan.valReg[i])
		}
		yN := uint8(0)
		if ownNullLive && plan.nullReg[i] >= 0 {
			yN = uint8(plan.nullReg[i])
		}

		emitStrictNull := func() {
			if !ownNullLive {
				return
			}
			// Only reached when both inputs may be null (single-nullable strict ops alias via nullRoot).
			a.vpor(yN, nullOf(int(n.A)), nullOf(int(n.B)))
		}

		switch n.Op {
		case OpColRef:
			if plan.valLive[i] {
				a.loadDisp32(x64R9, x64RDI, offCols+uint32(n.Col)*8)
				a.vmovdquLoadSIB(yV, x64R9, x64RSI)
			}
			if ownNullLive {
				a.loadDisp32(x64R9, x64RDI, offColNulls+uint32(n.Col)*8)
				a.testRR(x64R9, x64R9)
				noNulls := a.jccRel32(x64CondE)
				a.movRR(x64RCX, x64RSI)
				a.shrImm(x64RCX, 6)
				a.loadIdx8(x64RDX, x64R9, x64RCX)
				a.movRR(x64RCX, x64RSI)
				a.shrCL(x64RDX)
				a.vmovqFromGPR(yN, x64RDX)
				a.vpbroadcastq(yN, yN)
				a.loadDisp32(x64R9, x64RDI, offSpill)
				a.xorRR(x64R11, x64R11)
				a.vmovdquLoadSIB(yScr, x64R9, x64R11)
				a.vpand(yN, yN, yScr)
				a.vpcmpeqq(yN, yN, yScr)
				doneNull := a.jmpRel32()
				a.patchRel32(noNulls, len(a.b))
				a.vpxor(yN, yN, yN)
				a.patchRel32(doneNull, len(a.b))
			}

		case OpConstI64:
			if plan.valLive[i] && !plan.pinnedVal[i] {
				a.movImm64(x64RCX, n.Imm)
				a.vmovqFromGPR(yV, x64RCX)
				a.vpbroadcastq(yV, yV)
			}

		case OpParamI64:
			if plan.valLive[i] && !plan.pinnedVal[i] {
				a.loadDisp32(x64RCX, x64RDI, uint32(offParams+int(n.Imm)*8))
				a.vmovqFromGPR(yV, x64RCX)
				a.vpbroadcastq(yV, yV)
			}

		case OpNeg:
			if plan.valLive[i] {
				a.vpxor(yScr, yScr, yScr)
				a.vpsubq(yV, yScr, uint8(plan.valReg[n.A]))
			}

		case OpNot:
			if plan.valLive[i] {
				a.vpcmpeqq(yScr, yScr, yScr)
				a.vpxor(yV, uint8(plan.valReg[n.A]), yScr)
			}

		case OpShl:
			if plan.valLive[i] {
				a.vpsllqImm(yV, uint8(plan.valReg[n.A]), uint8(nodes[n.B].Imm)&63)
			}

		case OpAdd:
			if plan.valLive[i] {
				a.vpaddq(yV, uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]))
			}
			emitStrictNull()

		case OpSub:
			if plan.valLive[i] {
				a.vpsubq(yV, uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]))
			}
			emitStrictNull()

		case OpMul:
			if plan.valLive[i] {
				switch classifyMulInterval(&ivs, &hasIv, n.A, n.B) {
				case mulUnsigned32:
					a.vpmuludq(yV, uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]))
				case mulSigned32:
					a.vpmuldq(yV, uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]))
				default:
					a.emitAVX2Mul(yV, uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]), yScr, plan.yTmp1)
				}
			}
			emitStrictNull()

		case OpInBitset64:
			if plan.valLive[i] {
				a.emitAVX2InBitset64(yV, uint8(plan.valReg[n.A]), yScr, plan.yTmp1, n.Imm, n.Mask)
			}

		case OpDivConst, OpModConst:
			if plan.valLive[i] {
				a.emitAVX2DivModConst(yV, uint8(plan.valReg[n.A]), yScr, plan.yTmp1, plan.yTmp2, n.Imm, n.Op == OpModConst)
			}

		case OpBitAnd:
			if plan.valLive[i] {
				a.vpand(yV, uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]))
			}
			emitStrictNull()

		case OpBitOr:
			if plan.valLive[i] {
				a.vpor(yV, uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]))
			}
			emitStrictNull()

		case OpBitXor:
			if plan.valLive[i] {
				a.vpxor(yV, uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]))
			}
			emitStrictNull()

		case OpEq:
			if plan.valLive[i] {
				a.vpcmpeqq(yV, uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]))
			}
			emitStrictNull()

		case OpNe:
			if plan.valLive[i] {
				a.vpcmpeqq(yV, uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]))
				a.vpcmpeqq(yScr, yScr, yScr)
				a.vpxor(yV, yV, yScr)
			}
			emitStrictNull()

		case OpGt:
			if plan.valLive[i] {
				a.vpcmpgtq(yV, uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]))
			}
			emitStrictNull()

		case OpLt:
			if plan.valLive[i] {
				a.vpcmpgtq(yV, uint8(plan.valReg[n.B]), uint8(plan.valReg[n.A]))
			}
			emitStrictNull()

		case OpLe:
			if plan.valLive[i] {
				a.vpcmpgtq(yV, uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]))
				a.vpcmpeqq(yScr, yScr, yScr)
				a.vpxor(yV, yV, yScr)
			}
			emitStrictNull()

		case OpGe:
			if plan.valLive[i] {
				a.vpcmpgtq(yV, uint8(plan.valReg[n.B]), uint8(plan.valReg[n.A]))
				a.vpcmpeqq(yScr, yScr, yScr)
				a.vpxor(yV, yV, yScr)
			}
			emitStrictNull()

		case OpBetween:
			// Exact branchless SQL 3VL: (A >= B) AND (A <= C).
			// gtBA = B > A (~ge), gtAC = A > C (~le).
			// gFalse = ~gNull & gtBA, lFalse = ~lNull & gtAC.
			// outNull = (gNull | lNull) & ~(gFalse | lFalse).
			// outVal  = ~(outNull | gtBA | gtAC) == ge & le & ~nA & ~nB & ~nC.
			vA, vB, vC := uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]), uint8(plan.valReg[n.C])
			mA, mB, mC := mayNull[n.A], mayNull[n.B], mayNull[n.C]
			if yT := plan.betweenTmp[i]; yT >= 0 {
				yt := uint8(yT)
				a.vpcmpgtq(yt, vB, vA)   // yt = gtBA
				a.vpcmpgtq(yScr, vA, vC) // yScr = gtAC
				// vA, vB, vC are dead after the two compares; yV and yN may safely alias them.
				a.vpor(yV, yt, yScr) // yV = gtBA | gtAC
				a.vpor(yN, nullOf(int(n.B)), nullOf(int(n.C)))
				if mA {
					a.vpor(yN, yN, nullOf(int(n.A)))
					a.vpandn(yt, nullOf(int(n.A)), yt)
				}
				a.vpandn(yt, nullOf(int(n.B)), yt) // yt = gFalse
				if mA {
					a.vpandn(yScr, nullOf(int(n.A)), yScr)
				}
				a.vpandn(yScr, nullOf(int(n.C)), yScr) // yScr = lFalse
				a.vpor(yt, yt, yScr)                   // yt = gFalse | lFalse
				a.vpandn(yN, yt, yN)                   // yN = outNull
				a.vpor(yV, yV, yN)                     // yV = gtBA | gtAC | outNull
				a.vpcmpeqq(yScr, yScr, yScr)
				a.vpxor(yV, yV, yScr) // yV = outVal
			} else if ownNullLive {
				// mB || mC is guaranteed here (otherwise nullRoot aliases n.A); valLive[i] is also forced true.
				switch {
				case mB && !mC:
					if mA {
						a.vpor(yN, nullOf(int(n.A)), nullOf(int(n.B)))
					} else {
						a.vpor(yN, nullOf(int(n.B)), nullOf(int(n.B)))
					}
					a.vpcmpgtq(yScr, vA, vC) // gtAC
					if mA {
						a.vpandn(yScr, nullOf(int(n.A)), yScr) // lFalse
					}
					a.vpcmpgtq(yV, vB, vA) // gtBA
					a.vpandn(yV, yN, yV)   // gFalse
					a.vpor(yScr, yScr, yV) // gFalse | lFalse
					a.vpandn(yN, yScr, yN) // outNull
				case !mB && mC:
					if mA {
						a.vpor(yN, nullOf(int(n.A)), nullOf(int(n.C)))
					} else {
						a.vpor(yN, nullOf(int(n.C)), nullOf(int(n.C)))
					}
					a.vpcmpgtq(yScr, vB, vA) // gtBA
					if mA {
						a.vpandn(yScr, nullOf(int(n.A)), yScr) // gFalse
					}
					a.vpcmpgtq(yV, vA, vC) // gtAC
					a.vpandn(yV, yN, yV)   // lFalse
					a.vpor(yScr, yScr, yV) // gFalse | lFalse
					a.vpandn(yN, yScr, yN) // outNull
				default: // mB && mC
					a.vpcmpgtq(yV, vB, vA) // gtBA
					if mA {
						a.vpandn(yV, nullOf(int(n.A)), yV)
					}
					a.vpandn(yV, nullOf(int(n.B)), yV) // gFalse
					a.vpcmpgtq(yScr, vA, vC)           // gtAC
					if mA {
						a.vpandn(yScr, nullOf(int(n.A)), yScr)
					}
					a.vpandn(yScr, nullOf(int(n.C)), yScr) // lFalse
					a.vpor(yV, yV, yScr)                   // gFalse | lFalse
					a.vpor(yN, nullOf(int(n.B)), nullOf(int(n.C)))
					if mA {
						a.vpor(yN, yN, nullOf(int(n.A)))
					}
					a.vpandn(yN, yV, yN) // outNull
				}
				if plan.valLive[i] {
					a.vpcmpgtq(yScr, vB, vA)
					a.vpcmpgtq(yV, vA, vC)
					a.vpor(yV, yV, yScr)
					a.vpor(yV, yV, yN)
					a.vpcmpeqq(yScr, yScr, yScr)
					a.vpxor(yV, yV, yScr)
				}
			} else if plan.valLive[i] {
				a.vpcmpgtq(yScr, vB, vA)
				a.vpcmpgtq(yV, vA, vC)
				a.vpor(yV, yV, yScr)
				if mA {
					a.vpor(yV, yV, nullOf(int(n.A)))
				}
				if mB {
					a.vpor(yV, yV, nullOf(int(n.B)))
				}
				if mC {
					a.vpor(yV, yV, nullOf(int(n.C)))
				}
				a.vpcmpeqq(yScr, yScr, yScr)
				a.vpxor(yV, yV, yScr)
			}

		case OpIsNull:
			if mayNull[n.A] {
				nA := nullOf(int(n.A))
				if yV != nA {
					a.vpor(yV, nA, nA)
				}
			} else {
				a.vpxor(yV, yV, yV)
			}

		case OpIsNotNull:
			if mayNull[n.A] {
				a.vpcmpeqq(yScr, yScr, yScr)
				a.vpxor(yV, nullOf(int(n.A)), yScr)
			} else {
				a.vpcmpeqq(yV, yV, yV)
			}

		case OpAnd:
			// Exact Kleene 3VL AND:
			//   tA = ~nA & vA, tB = ~nB & vB, vOut = tA & tB
			//   fA = ~(vA | nA), fB = ~(vB | nB)
			//   nOut = (nA | nB) & ~(fA | fB) == (nA | nB) & (vA | nA) & (vB | nB)
			vA, vB := uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B])
			mA, mB := mayNull[n.A], mayNull[n.B]
			switch {
			case mA && mB:
				nA, nB := nullOf(int(n.A)), nullOf(int(n.B))
				if ownNullLive {
					a.vpor(yScr, vA, nA)
					a.vpor(yN, vB, nB)
					a.vpand(yN, yN, yScr)
					a.vpor(yScr, nA, nB)
					a.vpand(yN, yN, yScr)
				}
				if plan.valLive[i] {
					a.vpandn(yScr, nA, vA)
					a.vpandn(yV, nB, vB)
					a.vpand(yV, yV, yScr)
				}
			case mA:
				nA := nullOf(int(n.A))
				if ownNullLive {
					a.vpand(yN, nA, vB)
				}
				if plan.valLive[i] {
					a.vpandn(yScr, nA, vA)
					a.vpand(yV, yScr, vB)
				}
			case mB:
				nB := nullOf(int(n.B))
				if ownNullLive {
					a.vpand(yN, nB, vA)
				}
				if plan.valLive[i] {
					a.vpandn(yScr, nB, vB)
					a.vpand(yV, yScr, vA)
				}
			default:
				if plan.valLive[i] {
					a.vpand(yV, vA, vB)
				}
			}

		case OpOr:
			// Exact Kleene 3VL OR:
			//   tA = ~nA & vA, tB = ~nB & vB, vOut = tA | tB
			//   nOut = (nA | nB) & ~vOut
			vA, vB := uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B])
			mA, mB := mayNull[n.A], mayNull[n.B]
			switch {
			case mA && mB:
				nA, nB := nullOf(int(n.A)), nullOf(int(n.B))
				a.vpandn(yScr, nA, vA)
				a.vpandn(yV, nB, vB)
				a.vpor(yV, yV, yScr)
				if ownNullLive {
					a.vpor(yScr, nA, nB)
					a.vpandn(yN, yV, yScr)
				}
			case mA:
				nA := nullOf(int(n.A))
				if plan.valLive[i] {
					a.vpandn(yScr, nA, vA)
					a.vpor(yV, yScr, vB)
				}
				if ownNullLive {
					a.vpandn(yN, vB, nA)
				}
			case mB:
				nB := nullOf(int(n.B))
				if plan.valLive[i] {
					a.vpandn(yScr, nB, vB)
					a.vpor(yV, yScr, vA)
				}
				if ownNullLive {
					a.vpandn(yN, vA, nB)
				}
			default:
				if plan.valLive[i] {
					a.vpor(yV, vA, vB)
				}
			}

		case OpSelect:
			vA, vB, vC := uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B]), uint8(plan.valReg[n.C])
			if mayNull[n.A] {
				a.vpandn(yScr, nullOf(int(n.A)), vA)
			} else {
				a.vpor(yScr, vA, vA)
			}
			if plan.valLive[i] {
				a.vpblendvb(yV, vC, vB, yScr)
			}
			if ownNullLive {
				mB, mC := mayNull[n.B], mayNull[n.C]
				switch {
				case mB && mC:
					a.vpblendvb(yN, nullOf(int(n.C)), nullOf(int(n.B)), yScr)
				case mB:
					a.vpand(yN, nullOf(int(n.B)), yScr)
				case mC:
					a.vpandn(yN, yScr, nullOf(int(n.C)))
				}
			}

		case OpCoalesce:
			vA := uint8(plan.valReg[n.A])
			if !mayNull[n.A] {
				if plan.valLive[i] && yV != vA {
					a.vpor(yV, vA, vA)
				}
			} else {
				nA := nullOf(int(n.A))
				if plan.valLive[i] {
					a.vpblendvb(yV, vA, uint8(plan.valReg[n.B]), nA)
				}
				if ownNullLive && mayNull[n.B] {
					a.vpand(yN, nA, nullOf(int(n.B)))
				}
			}

		case OpIsDistinctFrom:
			// vOut = (nA ^ nB) | (~(nA | nB) & ~(vA == vB)), mayNull = false
			vA, vB := uint8(plan.valReg[n.A]), uint8(plan.valReg[n.B])
			mA, mB := mayNull[n.A], mayNull[n.B]
			switch {
			case mA && mB:
				nA, nB := nullOf(int(n.A)), nullOf(int(n.B))
				a.vpcmpeqq(yScr, vA, vB)
				a.vpor(yV, nA, nB)
				a.vpor(yScr, yScr, yV)
				a.vpcmpeqq(yV, yV, yV)
				a.vpxor(yScr, yScr, yV)
				a.vpxor(yV, nA, nB)
				a.vpor(yV, yV, yScr)
			case mA:
				a.vpcmpeqq(yScr, vA, vB)
				a.vpcmpeqq(yV, yV, yV)
				a.vpxor(yV, yScr, yV)
				a.vpor(yV, yV, nullOf(int(n.A)))
			case mB:
				a.vpcmpeqq(yScr, vA, vB)
				a.vpcmpeqq(yV, yV, yV)
				a.vpxor(yV, yScr, yV)
				a.vpor(yV, yV, nullOf(int(n.B)))
			default:
				a.vpcmpeqq(yScr, vA, vB)
				a.vpcmpeqq(yV, yV, yV)
				a.vpxor(yV, yScr, yV)
			}
		}
	}

	// Build effective 4-lane match mask in yScr (returns false if all 4 lanes always match).
	emitEffMatch := func(includeValNull bool) bool {
		hasFilter := p.FilterNode >= 0
		needValNull := includeValNull && mayNull[p.ValueNode]
		if !hasFilter && !needValNull {
			return false
		}
		if hasFilter {
			vf := uint8(plan.valReg[p.FilterNode])
			if mayNull[p.FilterNode] {
				a.vpandn(yScr, nullOf(p.FilterNode), vf)
			} else {
				a.vpor(yScr, vf, vf)
			}
			if needValNull {
				a.vpandn(yScr, nullOf(p.ValueNode), yScr)
			}
			return true
		}
		// !hasFilter && needValNull
		a.vpcmpeqq(yScr, yScr, yScr)
		a.vpxor(yScr, nullOf(p.ValueNode), yScr)
		return true
	}

	switch p.Sink {
	case SinkCount:
		if emitEffMatch(false) {
			a.vmovmskpd(x64RDX, yScr)
			a.emitAVX2Popcount4Add(rCnt, x64RDX)
		} else {
			a.addImm8(rCnt, 4)
		}

	case SinkSumI64:
		yv := uint8(plan.valReg[p.ValueNode])
		if emitEffMatch(true) {
			a.vmovmskpd(x64RDX, yScr)
			a.emitAVX2Popcount4Add(rCnt, x64RDX)
			a.vpand(yScr, yScr, yv)
			a.vpaddq(ySum, ySum, yScr)
		} else {
			a.addImm8(rCnt, 4)
			a.vpaddq(ySum, ySum, yv)
		}

	case SinkMinMaxSumCount:
		yv := uint8(plan.valReg[p.ValueNode])
		filtered := emitEffMatch(true)
		if filtered {
			a.vmovmskpd(x64RDX, yScr)
			a.emitAVX2Popcount4Add(rCnt, x64RDX)
			a.vpand(yScr, yScr, yv)
			a.vpaddq(ySum, ySum, yScr)
			a.testRR(x64RDX, x64RDX)
		} else {
			a.addImm8(rCnt, 4)
			a.vpaddq(ySum, ySum, yv)
		}
		skipMM := -1
		if filtered {
			skipMM = a.jccRel32(x64CondE)
		}
		for lane := range 4 {
			skipLane := -1
			if filtered {
				a.movImm64(x64R11, 1)
				a.andRR(x64R11, x64RDX)
				skipLane = a.jccRel32(x64CondE)
			}
			switch lane {
			case 0:
				a.vmovqToGPR(x64RCX, yv)
			case 1:
				a.vpunpckhqdq128(yScr, yv, yv)
				a.vmovqToGPR(x64RCX, yScr)
			case 2:
				a.vextracti128(yScr, yv, 1)
				a.vmovqToGPR(x64RCX, yScr)
			case 3:
				a.vextracti128(yScr, yv, 1)
				a.vpunpckhqdq128(yScr, yScr, yScr)
				a.vmovqToGPR(x64RCX, yScr)
			}
			a.loadDisp32(x64R9, x64RDI, offHasMin)
			a.testRR(x64R9, x64R9)
			hasInit := a.jccRel32(x64CondNE)
			a.storeDisp32(x64RDI, x64RCX, offOutMin)
			a.storeDisp32(x64RDI, x64RCX, offOutMax)
			a.movImm64(x64R9, 1)
			a.storeDisp32(x64RDI, x64R9, offHasMin)
			doneMM := a.jmpRel32()
			a.patchRel32(hasInit, len(a.b))
			a.loadDisp32(x64R9, x64RDI, offOutMin)
			a.cmpRR(x64RCX, x64R9)
			a.cmovCC(x64CondL, x64R9, x64RCX)
			a.storeDisp32(x64RDI, x64R9, offOutMin)
			a.loadDisp32(x64R9, x64RDI, offOutMax)
			a.cmpRR(x64RCX, x64R9)
			a.cmovCC(x64CondG, x64R9, x64RCX)
			a.storeDisp32(x64RDI, x64R9, offOutMax)
			a.patchRel32(doneMM, len(a.b))
			if skipLane >= 0 {
				a.patchRel32(skipLane, len(a.b))
			}
			if filtered && lane < 3 {
				a.shrImm(x64RDX, 1)
			}
		}
		if skipMM >= 0 {
			a.patchRel32(skipMM, len(a.b))
		}

	case SinkFilterBitmask:
		if emitEffMatch(false) {
			a.vmovmskpd(x64RDX, yScr)
			a.testRR(x64RDX, x64RDX)
			skipBM := a.jccRel32(x64CondE)
			a.emitAVX2Popcount4Add(rCnt, x64RDX)
			a.movRR(x64RCX, x64RSI)
			a.shlCL(x64RDX)
			a.movRR(x64RCX, x64RSI)
			a.shrImm(x64RCX, 6)
			a.loadDisp32(x64R9, x64RDI, offOutBitmaskPtr)
			a.loadIdx8(x64R11, x64R9, x64RCX)
			a.orRR(x64R11, x64RDX)
			a.storeIdx8(x64R9, x64RCX, x64R11)
			a.patchRel32(skipBM, len(a.b))
		} else {
			a.addImm8(rCnt, 4)
			a.movImm64(x64RDX, 0xF)
			a.movRR(x64RCX, x64RSI)
			a.shlCL(x64RDX)
			a.movRR(x64RCX, x64RSI)
			a.shrImm(x64RCX, 6)
			a.loadDisp32(x64R9, x64RDI, offOutBitmaskPtr)
			a.loadIdx8(x64R11, x64R9, x64RCX)
			a.orRR(x64R11, x64RDX)
			a.storeIdx8(x64R9, x64RCX, x64R11)
		}

	case SinkFilterIndices:
		if emitEffMatch(false) {
			a.vmovmskpd(x64RDX, yScr)
			a.testRR(x64RDX, x64RDX)
			skipEmit := a.jccRel32(x64CondE)
			a.loadDisp32(x64R9, x64RDI, offOutIndices)
			a.loadDisp32(x64RCX, x64RDI, offRowBase)
			a.addRR(x64RCX, x64RSI)
			// Branchless speculative store when rCnt + 3 < RowCount (always true when
			// OutCount == 0 and len(OutIndices) >= RowCount); guarded fallback otherwise.
			a.movRR(x64R11, rCnt)
			a.addImm8(x64R11, 3)
			a.cmpRR(x64R11, x64R8)
			needGuard := a.jccRel32(x64CondGE)
			for lane := range 4 {
				a.storeWIdx4(x64R9, rCnt, x64RCX)
				a.movImm64(x64R11, 1)
				a.andRR(x64R11, x64RDX)
				a.addRR(rCnt, x64R11)
				if lane < 3 {
					a.shrImm(x64RDX, 1)
					a.addImm1(x64RCX)
				}
			}
			doneEmit := a.jmpRel32()
			a.patchRel32(needGuard, len(a.b))
			for lane := range 4 {
				a.movImm64(x64R11, 1)
				a.andRR(x64R11, x64RDX)
				skipLane := a.jccRel32(x64CondE)
				a.storeWIdx4(x64R9, rCnt, x64RCX)
				a.addImm1(rCnt)
				a.patchRel32(skipLane, len(a.b))
				if lane < 3 {
					a.shrImm(x64RDX, 1)
					a.addImm1(x64RCX)
				}
			}
			a.patchRel32(doneEmit, len(a.b))
			a.patchRel32(skipEmit, len(a.b))
		} else {
			a.loadDisp32(x64R9, x64RDI, offOutIndices)
			a.loadDisp32(x64RCX, x64RDI, offRowBase)
			a.addRR(x64RCX, x64RSI)
			for lane := range 4 {
				a.storeWIdx4(x64R9, rCnt, x64RCX)
				a.addImm1(rCnt)
				if lane < 3 {
					a.addImm1(x64RCX)
				}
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

	// Reduce ySum into rSum before storing accumulators ahead of scalar tail.
	if plan.hasYSum {
		a.vextracti128(yScr, ySum, 1)
		a.vpaddq(ySum, ySum, yScr)
		a.vpunpckhqdq128(yScr, ySum, ySum)
		a.vpaddq(ySum, ySum, yScr)
		a.vmovqToGPR(x64RCX, ySum)
		a.addRR(rSum, x64RCX)
	}
	a.patchRel32(skipVec, len(a.b))

	// Flush vector accumulators so scalar tail can reuse emitIntScalarNode directly.
	a.storeDisp32(x64RDI, rCnt, offOutCount)
	if plan.hasYSum {
		a.storeDisp32(x64RDI, rSum, offOutSum)
	}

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

	skipFiltN, skipFiltF, skipVal := -1, -1, -1
	if p.FilterNode >= 0 {
		a.getNull(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipFiltN = a.jccRel32(x64CondNE)
		a.loadNode(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipFiltF = a.jccRel32(x64CondE)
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
			a.loadDisp32(x64RCX, x64RDI, offHasMin)
			a.testRR(x64RCX, x64RCX)
			hasInit := a.jccRel32(x64CondNE)
			a.storeDisp32(x64RDI, x64RAX, offOutMin)
			a.storeDisp32(x64RDI, x64RAX, offOutMax)
			a.movImm64(x64RCX, 1)
			a.storeDisp32(x64RDI, x64RCX, offHasMin)
			doneMM := a.jmpRel32()
			a.patchRel32(hasInit, len(a.b))
			a.loadDisp32(x64RCX, x64RDI, offOutMin)
			a.cmpRR(x64RAX, x64RCX)
			a.cmovCC(x64CondL, x64RCX, x64RAX)
			a.storeDisp32(x64RDI, x64RCX, offOutMin)
			a.loadDisp32(x64RCX, x64RDI, offOutMax)
			a.cmpRR(x64RAX, x64RCX)
			a.cmovCC(x64CondG, x64RCX, x64RAX)
			a.storeDisp32(x64RDI, x64RCX, offOutMax)
			a.patchRel32(doneMM, len(a.b))
		}
		a.emitIncOutCount()
	case SinkFilterBitmask:
		a.emitFilterBitmaskSink()
	case SinkFilterIndices:
		a.emitFilterIndicesSink()
	}

	nextTailRow := len(a.b)
	for _, j := range []int{skipFiltN, skipFiltF, skipVal} {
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

	return a.finalize(VerifyAMD64Code, "avx2-null")
}
