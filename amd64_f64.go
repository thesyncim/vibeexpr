package exprjit

import "fmt"

const vexPPF2 uint8 = 3

// VEX3 FP helpers (strictly XMM0..XMM7 / YMM0..YMM7).
func (a *x64Asm) vaddsd(xd, xn, xm uint8) {
	a.vex3(vexMap0F, 0, xn, 0, vexPPF2, xd, 0, xm)
	a.emit(0x58, modrm(3, xd, xm))
}
func (a *x64Asm) vsubsd(xd, xn, xm uint8) {
	a.vex3(vexMap0F, 0, xn, 0, vexPPF2, xd, 0, xm)
	a.emit(0x5C, modrm(3, xd, xm))
}
func (a *x64Asm) vmulsd(xd, xn, xm uint8) {
	a.vex3(vexMap0F, 0, xn, 0, vexPPF2, xd, 0, xm)
	a.emit(0x59, modrm(3, xd, xm))
}
func (a *x64Asm) vdivsd(xd, xn, xm uint8) {
	a.vex3(vexMap0F, 0, xn, 0, vexPPF2, xd, 0, xm)
	a.emit(0x5E, modrm(3, xd, xm))
}
func (a *x64Asm) vsqrtsd(xd, xn, xm uint8) {
	a.vex3(vexMap0F, 0, xn, 0, vexPPF2, xd, 0, xm)
	a.emit(0x51, modrm(3, xd, xm))
}
func (a *x64Asm) vcvttsd2si(rd, xm uint8) {
	a.vex3(vexMap0F, 1, 0, 0, vexPPF2, rd, 0, xm)
	a.emit(0x2C, modrm(3, rd, xm))
}
func (a *x64Asm) vcmpsd(xd, xn, xm, pred uint8) {
	a.vex3(vexMap0F, 0, xn, 0, vexPPF2, xd, 0, xm)
	a.emit(0xC2, modrm(3, xd, xm), pred)
}
func (a *x64Asm) vcvtsi2sd(xd, xn, rm uint8) {
	a.vex3(vexMap0F, 1, xn, 0, vexPPF2, xd, 0, rm)
	a.emit(0x2A, modrm(3, xd, rm))
}
func (a *x64Asm) vmovupdLoadSIB(yd, rBase, rIdx uint8) {
	a.vex3(vexMap0F, 0, 0, 1, vexPP66, yd, rIdx, rBase)
	a.emit(0x10, modrm(0, yd, 4), (3<<6)|((rIdx&7)<<3)|(rBase&7))
}
func (a *x64Asm) vbroadcastsd(yd, xm uint8) {
	a.vex3(vexMap0F38, 0, 0, 1, vexPP66, yd, 0, xm)
	a.emit(0x19, modrm(3, yd, xm))
}
func (a *x64Asm) vaddpd(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x58, modrm(3, yd, ym))
}
func (a *x64Asm) vsubpd(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x5C, modrm(3, yd, ym))
}
func (a *x64Asm) vmulpd(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x59, modrm(3, yd, ym))
}
func (a *x64Asm) vdivpd(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x5E, modrm(3, yd, ym))
}
func (a *x64Asm) vcmppd(yd, yn, ym, pred uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xC2, modrm(3, yd, ym), pred)
}
func (a *x64Asm) vxorpd(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x57, modrm(3, yd, ym))
}
func (a *x64Asm) vandpd(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x54, modrm(3, yd, ym))
}
func (a *x64Asm) vextractf128(xd, ys, imm uint8) {
	a.vex3(vexMap0F3A, 0, 0, 1, vexPP66, ys, 0, xd)
	a.emit(0x19, modrm(3, ys, xd), imm&1)
}

func x64F64CmpPred(op Op) uint8 {
	switch op {
	case OpF64Eq:
		return 0 // _CMP_EQ_OQ
	case OpF64Lt:
		return 1 // _CMP_LT_OQ
	case OpF64Le:
		return 2 // _CMP_LE_OQ
	case OpF64Ne:
		return 4 // _CMP_NEQ_UQ (true on NaN)
	case OpF64Ge:
		return 13 // _CMP_GE_OQ
	case OpF64Gt:
		return 14 // _CMP_GT_OQ
	}
	return 0
}

// EmitAMD64F64 compiles any verified int64 + float64 + OpBitsetLookup program
// using scalar VEX3 FP (XMM0..XMM1) and mandatory VZEROUPPER before RET.
func (vp *VerifiedProgram) EmitAMD64F64() ([]byte, error) {
	if vp == nil {
		return nil, ErrInvalidIR
	}
	if vp.Program.Sink == SinkTopKF64 || vp.Program.Sink == SinkTopKI64 {
		return nil, ErrUnsupported
	}
	if vp.ALPColMask != 0 || vp.ProbeSlotMask != 0 || vp.BloomSlotMask != 0 {
		return vp.EmitAMD64StarJoin()
	}
	p := &vp.Program
	nodes := p.Nodes
	var a x64Asm

	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI)

	loopHead := len(a.b)
	a.xorRR(x64R10, x64R10)
	a.xorRR(x64R11, x64R11)

	for i, n := range nodes {
		if err := a.emitF64Node(i, n); err != nil {
			return nil, err
		}
	}
	if err := a.emitF64Sink(p); err != nil {
		return nil, err
	}

	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)

	a.patchRel32(earlyRet, len(a.b))
	a.vzeroupper()
	a.emit(0xC3)

	return a.finalize(VerifyAMD64Code, "amd64-f64")
}

func (a *x64Asm) emitF64Sink(p *Program) error {
	if p.Sink == SinkProjectI64 || p.Sink == SinkProjectF64 {
		a.emitProjectionSink(p)
		return nil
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
	case SinkSumI64:
		a.getNull(x64RAX, p.ValueNode)
		a.testRR(x64RAX, x64RAX)
		skipVal = a.jccRel32(x64CondNE)
		a.loadNode(x64RAX, p.ValueNode)
		a.loadDisp32(x64RCX, x64RDI, offOutSum)
		a.addRR(x64RCX, x64RAX)
		a.storeDisp32(x64RDI, x64RCX, offOutSum)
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
	case SinkGroupCodeSumF64:
		skipVal, skipGrpN, skipGrpR = a.emitF64Group(p)
	default:
		return ErrUnsupported
	}
	next := len(a.b)
	for _, j := range []int{skipA, skipB, skipVal, skipGrpN, skipGrpR} {
		if j >= 0 {
			a.patchRel32(j, next)
		}
	}
	return nil
}

func (a *x64Asm) emitF64Extremes() {
	a.loadDisp32(x64RCX, x64RDI, offHasMin)
	a.testRR(x64RCX, x64RCX)
	hasM := a.jccRel32(x64CondNE)
	a.storeDisp32(x64RDI, x64RAX, offOutMin)
	a.storeDisp32(x64RDI, x64RAX, offOutMax)
	a.movImm64(x64RCX, 1)
	a.storeDisp32(x64RDI, x64RCX, offHasMin)
	doneM := a.jmpRel32()
	a.patchRel32(hasM, len(a.b))
	a.loadDisp32(x64RCX, x64RDI, offOutMin)
	a.vmovqFromGPR(0, x64RCX)
	a.vcmpsd(0, 1, 0, 1) // 1 < min
	a.vmovqToGPR(x64RDX, 0)
	a.testRR(x64RDX, x64RDX)
	a.cmovCC(x64CondNE, x64RCX, x64RAX)
	a.storeDisp32(x64RDI, x64RCX, offOutMin)
	a.loadDisp32(x64RCX, x64RDI, offOutMax)
	a.vmovqFromGPR(0, x64RCX)
	a.vcmpsd(0, 1, 0, 14) // 1 > max
	a.vmovqToGPR(x64RDX, 0)
	a.testRR(x64RDX, x64RDX)
	a.cmovCC(x64CondNE, x64RCX, x64RAX)
	a.storeDisp32(x64RDI, x64RCX, offOutMax)
	a.patchRel32(doneM, len(a.b))
}

func (a *x64Asm) emitF64Group(p *Program) (skipVal, skipGrpN, skipGrpR int) {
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
	a.vmovqFromGPR(0, x64RDX)
	a.vmovqFromGPR(1, x64RAX)
	a.vaddsd(0, 0, 1)
	a.vmovqToGPR(x64RDX, 0)
	a.storeIdx8(x64R9, x64RCX, x64RDX)
	a.loadDisp32(x64R9, x64RDI, offGroupCounts)
	a.loadIdx8(x64RDX, x64R9, x64RCX)
	a.addImm1(x64RDX)
	a.storeIdx8(x64R9, x64RCX, x64RDX)
	a.emitIncOutCount()
	return skipVal, skipGrpN, skipGrpR
}

func avx2F64OpRejectReason(n Node) string {
	switch n.Op {
	case OpF64ColRef, OpF64Const, OpF64Add, OpF64Sub, OpF64Mul, OpF64Div,
		OpF64Neg, OpF64Abs, OpF64Min2, OpF64Max2, OpF64Between, OpF64Select, OpF64Coalesce,
		OpF64Eq, OpF64Ne, OpF64Lt, OpF64Le, OpF64Gt, OpF64Ge, OpAnd, OpOr, OpNot:
		return ""
	case OpParamF64:
		if n.Imm < 0 || n.Imm >= MaxParams {
			return fmt.Sprintf("param slot %d out of range", n.Imm)
		}
		return ""
	default:
		m, _ := LookupOpMeta(n.Op)
		return fmt.Sprintf("unsupported op %s", m.Name)
	}
}

// computeAVX2F64Liveness computes exact backward last-use indices for nodes
// reachable from sinkRefs.
func computeAVX2F64Liveness(p *Program, sinkRefs []int) []int {
	nodes := p.Nodes
	n := len(nodes)
	lastUse := make([]int, n)
	for i := range n {
		lastUse[i] = -1
	}
	sinkUse := n
	for _, r := range sinkRefs {
		if r >= 0 && r < n {
			lastUse[r] = sinkUse
		}
	}
	for i := n - 1; i >= 0; i-- {
		if lastUse[i] < 0 {
			continue
		}
		nd := nodes[i]
		mark := func(u int32) {
			if u >= 0 && int(u) < i && lastUse[u] < i {
				lastUse[u] = i
			}
		}
		switch nd.Op {
		case OpF64ColRef, OpF64Const, OpParamF64:
		case OpF64Neg, OpF64Abs, OpNot, OpF64Coalesce:
			mark(nd.A)
		case OpF64Between, OpF64Select:
			mark(nd.A)
			mark(nd.B)
			mark(nd.C)
		default:
			mark(nd.A)
			mark(nd.B)
		}
	}
	return lastUse
}

// detectAVX2F64FMA finds single-use OpF64Mul nodes feeding OpF64Add or
// OpF64Sub (mul as lhs, matching VFMSUB231PD: a*b - c) when FloatFast is set.
func detectAVX2F64FMA(p *Program, sinkRefs []int) (fmaSkip []bool, fmaMulOf []int) {
	if p.FloatMode != FloatFast {
		return nil, nil
	}
	nodes := p.Nodes
	n := len(nodes)
	lastUse := computeAVX2F64Liveness(p, sinkRefs)
	uses := make([]int, n)
	for i, nd := range nodes {
		if lastUse[i] < 0 {
			continue
		}
		switch nd.Op {
		case OpF64ColRef, OpF64Const, OpParamF64:
		case OpF64Neg, OpF64Abs, OpNot, OpF64Coalesce:
			if nd.A >= 0 {
				uses[nd.A]++
			}
		case OpF64Between, OpF64Select:
			for _, u := range [3]int32{nd.A, nd.B, nd.C} {
				if u >= 0 {
					uses[u]++
				}
			}
		default:
			if nd.A >= 0 {
				uses[nd.A]++
			}
			if nd.B >= 0 {
				uses[nd.B]++
			}
		}
	}
	for _, r := range sinkRefs {
		if r >= 0 && r < n {
			uses[r]++
		}
	}
	fmaSkip = make([]bool, n)
	fmaMulOf = make([]int, n)
	for i := range n {
		fmaMulOf[i] = -1
	}
	for i, nd := range nodes {
		if lastUse[i] < 0 || (nd.Op != OpF64Add && nd.Op != OpF64Sub) {
			continue
		}
		if nd.A >= 0 && nodes[nd.A].Op == OpF64Mul && uses[nd.A] == 1 && !fmaSkip[nd.A] {
			fmaSkip[nd.A] = true
			fmaMulOf[i] = int(nd.A)
		} else if nd.Op == OpF64Add && nd.B >= 0 && nodes[nd.B].Op == OpF64Mul && uses[nd.B] == 1 && !fmaSkip[nd.B] {
			fmaSkip[nd.B] = true
			fmaMulOf[i] = int(nd.B)
		}
	}
	return fmaSkip, fmaMulOf
}

// allocAVX2F64Regs allocates YMM registers from [0..poolSize-1] for NOT-NULL
// 4-wide float64 AVX2 evaluation using exact backward liveness.
// When fmaSkip/fmaMulOf are supplied, skipped OpF64Mul nodes consume 0 YMMs and
// their operands remain live until the fused OpF64Add/OpF64Sub node.
// For OpF64Between, n.B may be freed before allocating dst, while n.A and n.C
// remain protected until dst is chosen so the two comparisons never clobber them.
func allocAVX2F64Regs(p *Program, poolSize int, sinkRefs []int, pinConsts bool, fmaSkip []bool, fmaMulOf []int) (nodeReg []int, pinned []bool, lastUse []int, ok bool) {
	nodes := p.Nodes
	n := len(nodes)
	nodeReg = make([]int, n)
	pinned = make([]bool, n)
	lastUse = make([]int, n)
	for i := range n {
		nodeReg[i] = -1
		lastUse[i] = -1
	}
	sinkUse := n
	for _, r := range sinkRefs {
		if r >= 0 && r < n {
			lastUse[r] = sinkUse
		}
	}
	for i := n - 1; i >= 0; i-- {
		if lastUse[i] < 0 {
			continue
		}
		if fmaSkip != nil && fmaSkip[i] {
			continue
		}
		nd := nodes[i]
		mark := func(u int32) {
			if u >= 0 && int(u) < i && lastUse[u] < i {
				lastUse[u] = i
			}
		}
		if fmaMulOf != nil && fmaMulOf[i] >= 0 {
			mi := fmaMulOf[i]
			mn := nodes[mi]
			mark(mn.A)
			mark(mn.B)
			if int(nd.B) == mi {
				mark(nd.A)
			} else {
				mark(nd.B)
			}
			continue
		}
		switch nd.Op {
		case OpF64ColRef, OpF64Const, OpParamF64:
		case OpF64Neg, OpF64Abs, OpNot, OpF64Coalesce:
			mark(nd.A)
		case OpF64Between, OpF64Select:
			mark(nd.A)
			mark(nd.B)
			mark(nd.C)
		default:
			mark(nd.A)
			mark(nd.B)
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
			if lastUse[i] >= 0 && (nd.Op == OpF64Const || nd.Op == OpParamF64) {
				r := allocReg()
				if r < 0 {
					return nil, nil, nil, false
				}
				nodeReg[i] = r
				pinned[i] = true
				lastUse[i] = sinkUse + 1
			}
		}
	}
	tryFree := func(i int, u int32) {
		if u >= 0 && int(u) < i && !pinned[u] && lastUse[u] == i && nodeReg[u] >= 0 {
			freeMask |= 1 << uint(nodeReg[u])
		}
	}
	for i := range n {
		if lastUse[i] < 0 || pinned[i] || (fmaSkip != nil && fmaSkip[i]) {
			continue
		}
		nd := nodes[i]
		if fmaMulOf != nil && fmaMulOf[i] >= 0 {
			mi := fmaMulOf[i]
			mn := nodes[mi]
			tryFree(i, mn.A)
			tryFree(i, mn.B)
			if int(nd.B) == mi {
				tryFree(i, nd.A)
			} else {
				tryFree(i, nd.B)
			}
		} else {
			switch nd.Op {
			case OpF64ColRef, OpF64Const, OpParamF64:
			case OpF64Neg, OpF64Abs, OpNot, OpF64Coalesce:
				tryFree(i, nd.A)
			case OpF64Between:
				// n.B is consumed by the first VCMPPD; keep n.A and n.C live until dst is chosen.
				tryFree(i, nd.B)
			case OpF64Select:
				tryFree(i, nd.A)
				tryFree(i, nd.B)
				tryFree(i, nd.C)
			default:
				tryFree(i, nd.A)
				tryFree(i, nd.B)
			}
		}
		r := allocReg()
		if r < 0 {
			return nil, nil, nil, false
		}
		nodeReg[i] = r
		if nd.Op == OpF64Between && (fmaMulOf == nil || fmaMulOf[i] < 0) {
			tryFree(i, nd.A)
			tryFree(i, nd.C)
		}
	}
	return nodeReg, pinned, lastUse, true
}

func (a *x64Asm) emitAVX2F64HoistConsts(nodes []Node, nodeReg []int, pinned []bool) {
	for i, n := range nodes {
		if !pinned[i] {
			continue
		}
		yd := uint8(nodeReg[i])
		if n.Op == OpF64Const {
			a.movImm64(x64RCX, n.Imm)
			a.vmovqFromGPR(yd, x64RCX)
			a.vbroadcastsd(yd, yd)
		} else if n.Op == OpParamF64 {
			a.loadDisp32(x64RCX, x64RDI, uint32(offParams+int(n.Imm)*8))
			a.vmovqFromGPR(yd, x64RCX)
			a.vbroadcastsd(yd, yd)
		}
	}
}

func (a *x64Asm) emitAVX2F64Node(i int, n Node, nodeReg []int, pinned []bool, colReg *[MaxCols]int8, yScr uint8) {
	yd := uint8(nodeReg[i])
	switch n.Op {
	case OpF64ColRef:
		if colReg != nil && colReg[n.Col] >= 0 {
			a.vmovupdLoadSIB(yd, uint8(colReg[n.Col]), x64RSI)
		} else {
			a.loadDisp32(x64R9, x64RDI, offF64Cols+uint32(n.Col)*8)
			a.vmovupdLoadSIB(yd, x64R9, x64RSI)
		}
	case OpF64Const:
		if !pinned[i] {
			a.movImm64(x64RCX, n.Imm)
			a.vmovqFromGPR(yd, x64RCX)
			a.vbroadcastsd(yd, yd)
		}
	case OpParamF64:
		if !pinned[i] {
			a.loadDisp32(x64RCX, x64RDI, uint32(offParams+int(n.Imm)*8))
			a.vmovqFromGPR(yd, x64RCX)
			a.vbroadcastsd(yd, yd)
		}
	case OpF64Neg:
		a.movImm64(x64RCX, -1<<63)
		a.vmovqFromGPR(yScr, x64RCX)
		a.vpbroadcastq(yScr, yScr)
		a.vxorpd(yd, uint8(nodeReg[n.A]), yScr)
	case OpF64Abs:
		a.movImm64(x64RCX, 0x7FFFFFFFFFFFFFFF)
		a.vmovqFromGPR(yScr, x64RCX)
		a.vpbroadcastq(yScr, yScr)
		a.vandpd(yd, uint8(nodeReg[n.A]), yScr)
	case OpF64Coalesce:
		ya := uint8(nodeReg[n.A])
		if yd != ya {
			a.vpor(yd, ya, ya)
		}
	case OpF64Add:
		a.vaddpd(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
	case OpF64Sub:
		a.vsubpd(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
	case OpF64Mul:
		a.vmulpd(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
	case OpF64Div:
		a.vdivpd(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
	case OpF64Eq, OpF64Ne, OpF64Lt, OpF64Le, OpF64Gt, OpF64Ge:
		a.vcmppd(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]), x64F64CmpPred(n.Op))
	case OpF64Min2:
		ya, yb := uint8(nodeReg[n.A]), uint8(nodeReg[n.B])
		a.vcmppd(yScr, ya, yb, 2) // a <= b (false on NaN -> picks b)
		a.vblendvpd(yd, yb, ya, yScr)
	case OpF64Max2:
		ya, yb := uint8(nodeReg[n.A]), uint8(nodeReg[n.B])
		a.vcmppd(yScr, ya, yb, 13) // a >= b (false on NaN -> picks b)
		a.vblendvpd(yd, yb, ya, yScr)
	case OpF64Between:
		ya, yb, yc := uint8(nodeReg[n.A]), uint8(nodeReg[n.B]), uint8(nodeReg[n.C])
		a.vcmppd(yScr, ya, yb, 13) // a >= b
		a.vcmppd(yd, ya, yc, 2)    // a <= c
		a.vpand(yd, yd, yScr)
	case OpF64Select:
		// VBLENDVPD yd, yn(C=false), ym(B=true), mask(A)
		a.vblendvpd(yd, uint8(nodeReg[n.C]), uint8(nodeReg[n.B]), uint8(nodeReg[n.A]))
	case OpAnd:
		a.vpand(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
	case OpOr:
		a.vpor(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
	case OpNot:
		a.vpcmpeqq(yScr, yScr, yScr)
		a.vpxor(yd, uint8(nodeReg[n.A]), yScr)
	}
}

func (a *x64Asm) emitAVX2F64LoopBody(nodes []Node, nodeReg []int, pinned []bool, lastUse []int, yScr uint8) {
	for i, n := range nodes {
		if lastUse[i] < 0 {
			continue
		}
		a.emitAVX2F64Node(i, n, nodeReg, pinned, nil, yScr)
	}
}

// emitExtractFirstLane extracts the float64 bits of the lowest set lane in RDX
// (bits 0..3, assumed non-zero) from yv into RCX. Preserves RDX, R10, yv; clobbers RCX, R11, yScr.
func (a *x64Asm) emitExtractFirstLane(yv, yScr uint8) {
	a.movImm64(x64R11, 1)
	a.andRR(x64R11, x64RDX)
	notL0 := a.jccRel32(x64CondE)
	a.vmovqToGPR(x64RCX, yv)
	done0 := a.jmpRel32()

	a.patchRel32(notL0, len(a.b))
	a.movImm64(x64R11, 2)
	a.andRR(x64R11, x64RDX)
	notL1 := a.jccRel32(x64CondE)
	a.vpunpckhqdq128(yScr, yv, yv)
	a.vmovqToGPR(x64RCX, yScr)
	done1 := a.jmpRel32()

	a.patchRel32(notL1, len(a.b))
	a.movImm64(x64R11, 4)
	a.andRR(x64R11, x64RDX)
	notL2 := a.jccRel32(x64CondE)
	a.vextractf128(yScr, yv, 1)
	a.vmovqToGPR(x64RCX, yScr)
	done2 := a.jmpRel32()

	a.patchRel32(notL2, len(a.b))
	a.vextractf128(yScr, yv, 1)
	a.vpunpckhqdq128(yScr, yScr, yScr)
	a.vmovqToGPR(x64RCX, yScr)

	a.patchRel32(done0, len(a.b))
	a.patchRel32(done1, len(a.b))
	a.patchRel32(done2, len(a.b))
}

func (vp *VerifiedProgram) amd64F64AVX2Plan() (nodeReg []int, pinned []bool, lastUse []int, fmaSkip []bool, fmaMulOf []int, poolSize int, reason string) {
	if vp == nil {
		return nil, nil, nil, nil, nil, 0, "AMD64 F64 AVX2: nil program"
	}
	p := &vp.Program
	switch p.Sink {
	case SinkCount, SinkFilterBitmask, SinkFilterIndices, SinkProjectF64:
		poolSize = 15 // YMM0..YMM14, YMM15 = scratch
	case SinkSumF64:
		poolSize = 14 // YMM0..YMM13, YMM14 = vSum, YMM15 = scratch
	case SinkMinMaxSumCountF64:
		poolSize = 12 // YMM0..YMM11, YMM12 = vMin, YMM13 = vMax, YMM14 = vSum, YMM15 = scratch
	default:
		sm, _ := LookupSinkMeta(p.Sink)
		return nil, nil, nil, nil, nil, 0, fmt.Sprintf("AMD64 F64 AVX2: unsupported sink %s", sm.Name)
	}
	for _, n := range p.Nodes {
		if r := avx2F64OpRejectReason(n); r != "" {
			return nil, nil, nil, nil, nil, 0, "AMD64 F64 AVX2: " + r
		}
	}
	var sinkRefs []int
	if p.FilterNode >= 0 {
		sinkRefs = append(sinkRefs, p.FilterNode)
	}
	if p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64 || p.Sink == SinkProjectF64 {
		sinkRefs = append(sinkRefs, p.ValueNode)
	}
	fmaSkip, fmaMulOf = detectAVX2F64FMA(p, sinkRefs)
	if nodeReg, pinned, lastUse, ok := allocAVX2F64Regs(p, poolSize, sinkRefs, true, fmaSkip, fmaMulOf); ok {
		return nodeReg, pinned, lastUse, fmaSkip, fmaMulOf, poolSize, ""
	}
	if nodeReg, pinned, lastUse, ok := allocAVX2F64Regs(p, poolSize, sinkRefs, false, fmaSkip, fmaMulOf); ok {
		return nodeReg, pinned, lastUse, fmaSkip, fmaMulOf, poolSize, ""
	}
	return nil, nil, nil, nil, nil, 0, fmt.Sprintf("AMD64 F64 AVX2: live values exceed %d-YMM register budget", poolSize)
}

func (vp *VerifiedProgram) amd64F64AVX2RejectReason() string {
	_, _, _, _, _, _, reason := vp.amd64F64AVX2Plan()
	return reason
}

// EligibleForAMD64F64AVX2 reports whether vp can execute on the 4-wide float64
// AVX2 fast path (YMM0..YMM15, zero spills).
func (vp *VerifiedProgram) EligibleForAMD64F64AVX2() bool {
	return vp.amd64F64AVX2RejectReason() == ""
}

// EmitAMD64F64AVX2 compiles an eligible NOT-NULL float64 program to 4-wide
// AVX2 using a liveness-based YMM0..YMM15 register allocator, hoisted constants
// and params, optional VFMADD231PD/VFMSUB231PD under FloatFast, a 1-row scalar
// tail reusing emitF64Node, and mandatory VZEROUPPER before RET.
//
// Supported sinks: SinkCount, SinkSumF64, SinkMinMaxSumCountF64,
// SinkFilterIndices, SinkFilterBitmask, SinkProjectF64.
func (vp *VerifiedProgram) EmitAMD64F64AVX2() ([]byte, error) {
	nodeReg, pinned, lastUse, fmaSkip, fmaMulOf, poolSize, reason := vp.amd64F64AVX2Plan()
	if reason != "" {
		return nil, fmt.Errorf("%w: %s", ErrUnsupported, reason)
	}
	p := &vp.Program
	nodes := p.Nodes
	var a x64Asm

	const (
		rCnt   uint8 = x64RAX
		rHasMM uint8 = x64R10
		yMin   uint8 = 12
		yMax   uint8 = 13
		ySum   uint8 = 14
		yScr   uint8 = 15
	)
	isSum := p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64
	isMinMax := p.Sink == SinkMinMaxSumCountF64
	strictSeqSum := isSum && p.FloatMode != FloatFast

	// Hoist up to 3 active F64 column pointers into callee-saved RBX, R12, R15.
	var colReg [MaxCols]int8
	for c := range colReg {
		colReg[c] = -1
	}
	basePool := [...]uint8{x64RBX, x64R12, x64R15}
	baseUsed := 0
	for i, n := range nodes {
		if lastUse[i] >= 0 && n.Op == OpF64ColRef && colReg[n.Col] < 0 && baseUsed < len(basePool) {
			colReg[n.Col] = int8(basePool[baseUsed])
			baseUsed++
		}
	}
	hoistOutF64 := p.Sink == SinkProjectF64 && baseUsed < len(basePool)
	outF64Reg := uint8(x64R9)
	if hoistOutF64 {
		outF64Reg = basePool[baseUsed]
		baseUsed++
	}
	hoistOutFI := p.Sink == SinkFilterIndices && baseUsed < len(basePool)
	outFIReg := uint8(x64R9)
	if hoistOutFI {
		outFIReg = basePool[baseUsed]
		baseUsed++
	}

	var usedYMM uint16
	for i, r := range nodeReg {
		if lastUse[i] >= 0 && r >= 0 {
			usedYMM |= 1 << uint(r)
		}
	}
	takeSpareYMM := func() (uint8, bool) {
		for r := poolSize - 1; r >= 0; r-- {
			if (usedYMM & (1 << uint(r))) == 0 {
				usedYMM |= 1 << uint(r)
				return uint8(r), true
			}
		}
		return 0, false
	}
	useCompressFI := false
	var yRowIdx, yFour uint8
	hoistLUTPtr := false
	lutPtrReg := uint8(x64R9)
	if p.Sink == SinkFilterIndices && p.FilterNode >= 0 {
		var r0, r1 uint8
		var ok0, ok1 bool
		r0, ok0 = takeSpareYMM()
		if ok0 {
			r1, ok1 = takeSpareYMM()
		}
		if ok0 && ok1 {
			yRowIdx, yFour = r0, r1
			useCompressFI = true
			if baseUsed < len(basePool) {
				lutPtrReg = basePool[baseUsed]
				baseUsed++
				hoistLUTPtr = true
			}
		}
	}
	predNodes, payloadNodes, _, useLateMat := splitSIMDPredicatePhases(p)
	if useLateMat {
		var predLiveMask uint16
		predSet := make(map[int]bool, len(predNodes))
		for _, pi := range predNodes {
			predSet[pi] = true
		}
		if p.FilterNode >= 0 && nodeReg[p.FilterNode] >= 0 {
			predLiveMask |= 1 << uint(nodeReg[p.FilterNode])
		}
		for _, qi := range payloadNodes {
			nd := nodes[qi]
			for _, u := range [3]int32{nd.A, nd.B, nd.C} {
				if u >= 0 && predSet[int(u)] && nodeReg[u] >= 0 {
					predLiveMask |= 1 << uint(nodeReg[u])
				}
			}
		}
		for _, qi := range payloadNodes {
			if lastUse[qi] >= 0 && !(fmaSkip != nil && fmaSkip[qi]) && nodeReg[qi] >= 0 && (predLiveMask&(1<<uint(nodeReg[qi]))) != 0 {
				useLateMat = false
				break
			}
		}
		for _, qi := range payloadNodes {
			nd := nodes[qi]
			for _, u := range [3]int32{nd.A, nd.B, nd.C} {
				if u >= 0 && predSet[int(u)] && nodeReg[u] >= 0 {
					for _, pi := range predNodes {
						if pi > int(u) && lastUse[pi] >= 0 && !(fmaSkip != nil && fmaSkip[pi]) && nodeReg[pi] == nodeReg[u] {
							useLateMat = false
							break
						}
					}
				}
			}
		}
	}

	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)

	a.xorRR(x64RSI, x64RSI)
	if p.Sink == SinkFilterIndices {
		a.loadDisp32(rCnt, x64RDI, offOutCount)
	} else {
		a.xorRR(rCnt, rCnt)
	}

	a.movImm64(x64R9, 4)
	a.cmpRR(x64R8, x64R9)
	skipVec := a.jccRel32(x64CondL)

	for c := range p.NumCols {
		if colReg[c] >= 0 {
			a.loadDisp32(uint8(colReg[c]), x64RDI, offF64Cols+uint32(c)*8)
		}
	}
	if hoistOutF64 {
		a.loadDisp32(outF64Reg, x64RDI, offOutF64Ptr)
	}
	if hoistOutFI {
		a.loadDisp32(outFIReg, x64RDI, offOutIndices)
	}
	if hoistLUTPtr {
		a.loadDisp32(lutPtrReg, x64RDI, offCompressLUTPtr)
	}
	if useCompressFI {
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64RCX, x64RDI, offRowBase)
		a.movRR(x64RDX, x64RCX)
		a.addImm8(x64RDX, 1)
		a.shlImm(x64RDX, 32)
		a.shlImm(x64RCX, 32)
		a.shrImm(x64RCX, 32)
		a.orRR(x64RCX, x64RDX)
		a.storeDisp32(x64R9, x64RCX, 0)
		a.loadDisp32(x64RCX, x64RDI, offRowBase)
		a.addImm8(x64RCX, 2)
		a.movRR(x64RDX, x64RCX)
		a.addImm8(x64RDX, 1)
		a.shlImm(x64RDX, 32)
		a.shlImm(x64RCX, 32)
		a.shrImm(x64RCX, 32)
		a.orRR(x64RCX, x64RDX)
		a.storeDisp32(x64R9, x64RCX, 8)
		a.xorRR(x64RDX, x64RDX)
		a.vmovdquLoad128SIB1(yRowIdx, x64R9, x64RDX)
		a.movImm64(x64RCX, int64((uint64(4)<<32)|4))
		a.storeDisp32(x64R9, x64RCX, 0)
		a.storeDisp32(x64R9, x64RCX, 8)
		a.vmovdquLoad128SIB1(yFour, x64R9, x64RDX)
	}
	if isSum {
		if strictSeqSum {
			// Keep running scalar strict SUM accumulator in XMM ySum across the entire loop!
			a.loadDisp32(x64RCX, x64RDI, offOutSum)
			a.vmovqFromGPR(ySum, x64RCX)
		} else {
			a.vxorpd(ySum, ySum, ySum)
		}
	}
	if isMinMax {
		a.loadDisp32(rHasMM, x64RDI, offHasMin)
		a.testRR(rHasMM, rHasMM)
		skipPreMM := a.jccRel32(x64CondE)
		a.loadDisp32(x64RCX, x64RDI, offOutMin)
		a.vmovqFromGPR(yMin, x64RCX)
		a.vbroadcastsd(yMin, yMin)
		a.loadDisp32(x64RCX, x64RDI, offOutMax)
		a.vmovqFromGPR(yMax, x64RCX)
		a.vbroadcastsd(yMax, yMax)
		a.patchRel32(skipPreMM, len(a.b))
	}

	a.emitAVX2F64HoistConsts(nodes, nodeReg, pinned)

	emitF64DAGNode := func(i int) {
		if lastUse[i] < 0 || (fmaSkip != nil && fmaSkip[i]) {
			return
		}
		n := nodes[i]
		yd := uint8(nodeReg[i])
		if fmaMulOf != nil && fmaMulOf[i] >= 0 {
			mn := nodes[fmaMulOf[i]]
			ya, yb := uint8(nodeReg[mn.A]), uint8(nodeReg[mn.B])
			addIdx := int(n.B)
			if int(n.B) == fmaMulOf[i] {
				addIdx = int(n.A)
			}
			yc := uint8(nodeReg[addIdx])
			dst := yd
			if yd != yc && (yd == ya || yd == yb) {
				dst = yScr
			}
			if dst != yc {
				a.vpor(dst, yc, yc)
			}
			if n.Op == OpF64Sub {
				a.vfmsub231pd(dst, ya, yb)
			} else {
				a.vfmadd231pd(dst, ya, yb)
			}
			if dst != yd {
				a.vpor(yd, dst, dst)
			}
			return
		}
		a.emitAVX2F64Node(i, n, nodeReg, pinned, &colReg, yScr)
	}

	vecHead := len(a.b)
	skipLateF64 := -1
	if useLateMat {
		for _, i := range predNodes {
			emitF64DAGNode(i)
		}
		yf := uint8(nodeReg[p.FilterNode])
		a.vptest(yf, yf)
		skipLateF64 = a.jccRel32(x64CondE)
		for _, i := range payloadNodes {
			emitF64DAGNode(i)
		}
	} else {
		for i := range nodes {
			emitF64DAGNode(i)
		}
	}

	switch p.Sink {
	case SinkCount:
		if p.FilterNode >= 0 {
			a.vmovmskpd(x64RDX, uint8(nodeReg[p.FilterNode]))
			a.emitAVX2Popcount4Add(rCnt, x64RDX)
		} else {
			a.addImm8(rCnt, 4)
		}

	case SinkSumF64:
		yv := uint8(nodeReg[p.ValueNode])
		if p.FilterNode >= 0 {
			yf := uint8(nodeReg[p.FilterNode])
			a.vmovmskpd(x64RDX, yf)
			a.emitAVX2Popcount4Add(rCnt, x64RDX)
			if strictSeqSum {
				a.emitSeqSumF64Reg(yv, ySum, yScr, true)
			} else {
				a.vandpd(yScr, yf, yv)
				a.vaddpd(ySum, ySum, yScr)
			}
		} else {
			a.addImm8(rCnt, 4)
			if strictSeqSum {
				a.emitSeqSumF64Reg(yv, ySum, yScr, false)
			} else {
				a.vaddpd(ySum, ySum, yv)
			}
		}

	case SinkMinMaxSumCountF64:
		yv := uint8(nodeReg[p.ValueNode])
		skipMM := -1
		if p.FilterNode >= 0 {
			yf := uint8(nodeReg[p.FilterNode])
			a.vmovmskpd(x64RDX, yf)
			a.emitAVX2Popcount4Add(rCnt, x64RDX)
			a.testRR(x64RDX, x64RDX)
			skipMM = a.jccRel32(x64CondE)
			if strictSeqSum {
				a.emitSeqSumF64Reg(yv, ySum, yScr, true)
			} else {
				a.vandpd(yScr, yf, yv)
				a.vaddpd(ySum, ySum, yScr)
			}
		} else {
			a.movImm64(x64RDX, 0xF)
			a.addImm8(rCnt, 4)
			if strictSeqSum {
				a.emitSeqSumF64Reg(yv, ySum, yScr, false)
			} else {
				a.vaddpd(ySum, ySum, yv)
			}
		}
		a.testRR(rHasMM, rHasMM)
		alreadyInit := a.jccRel32(x64CondNE)
		a.emitExtractFirstLane(yv, yScr)
		a.vmovqFromGPR(yMin, x64RCX)
		a.vbroadcastsd(yMin, yMin)
		a.vmovqFromGPR(yMax, x64RCX)
		a.vbroadcastsd(yMax, yMax)
		a.storeDisp32(x64RDI, x64RCX, offOutMin)
		a.storeDisp32(x64RDI, x64RCX, offOutMax)
		a.movImm64(rHasMM, 1)
		a.storeDisp32(x64RDI, rHasMM, offHasMin)
		a.patchRel32(alreadyInit, len(a.b))
		if p.FilterNode >= 0 {
			yf := uint8(nodeReg[p.FilterNode])
			a.vcmppd(yScr, yv, yMin, 1) // yv < yMin (false on NaN)
			a.vpand(yScr, yScr, yf)
			a.vblendvpd(yMin, yMin, yv, yScr)
			a.vcmppd(yScr, yv, yMax, 14) // yv > yMax (false on NaN)
			a.vpand(yScr, yScr, yf)
			a.vblendvpd(yMax, yMax, yv, yScr)
		} else {
			a.vcmppd(yScr, yv, yMin, 1)
			a.vblendvpd(yMin, yMin, yv, yScr)
			a.vcmppd(yScr, yv, yMax, 14)
			a.vblendvpd(yMax, yMax, yv, yScr)
		}
		if skipMM >= 0 {
			a.patchRel32(skipMM, len(a.b))
		}

	case SinkFilterBitmask:
		if p.FilterNode >= 0 {
			a.vmovmskpd(x64RDX, uint8(nodeReg[p.FilterNode]))
			a.emitAVX2Popcount4Add(rCnt, x64RDX)
		} else {
			a.addImm8(rCnt, 4)
			a.movImm64(x64RDX, 0xF)
		}
		a.movRR(x64RCX, x64RSI)
		a.shlCL(x64RDX)
		a.movRR(x64RCX, x64RSI)
		a.shrImm(x64RCX, 6)
		a.loadDisp32(x64R9, x64RDI, offOutBitmaskPtr)
		a.loadIdx8(x64R11, x64R9, x64RCX)
		a.orRR(x64R11, x64RDX)
		a.storeIdx8(x64R9, x64RCX, x64R11)

	case SinkFilterIndices:
		if p.FilterNode >= 0 && useCompressFI {
			yf := uint8(nodeReg[p.FilterNode])
			a.vmovmskpd(x64RDX, yf)
			a.testRR(x64RDX, x64RDX)
			skipEmit := a.jccRel32(x64CondE)
			a.popcnt(x64R11, x64RDX)
			a.shlImm(x64RDX, 4)
			lReg := lutPtrReg
			if !hoistLUTPtr {
				a.loadDisp32(x64R9, x64RDI, offCompressLUTPtr)
				lReg = x64R9
			}
			a.vmovdquLoad128SIB1(yScr, lReg, x64RDX)
			a.vpshufb128(yScr, yRowIdx, yScr)
			oReg := outFIReg
			if !hoistOutFI {
				a.loadDisp32(x64R9, x64RDI, offOutIndices)
				oReg = x64R9
			}
			a.vmovdquStore128SIB4(oReg, rCnt, yScr)
			a.addRR(rCnt, x64R11)
			a.patchRel32(skipEmit, len(a.b))
			a.vpaddd128(yRowIdx, yRowIdx, yFour)
		} else {
			a.loadDisp32(x64R9, x64RDI, offOutIndices)
			a.loadDisp32(x64RCX, x64RDI, offRowBase)
			a.addRR(x64RCX, x64RSI)
			if p.FilterNode >= 0 {
				a.vmovmskpd(x64RDX, uint8(nodeReg[p.FilterNode]))
				// Branchless fast path when rCnt + 3 < rowCount (all 4 writes stay inside len(OutIndices) >= rowCount).
				a.movRR(x64R11, rCnt)
				a.addImm8(x64R11, 3)
				a.cmpRR(x64R11, x64R8)
				safePath := a.jccRel32(x64CondGE)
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
				doneFI := a.jmpRel32()
				a.patchRel32(safePath, len(a.b))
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
				a.patchRel32(doneFI, len(a.b))
			} else {
				for lane := range 4 {
					a.storeWIdx4(x64R9, rCnt, x64RCX)
					a.addImm1(rCnt)
					if lane < 3 {
						a.addImm1(x64RCX)
					}
				}
			}
		}

	case SinkProjectF64:
		yv := uint8(nodeReg[p.ValueNode])
		if hoistOutF64 {
			a.vmovupdStoreSIB(outF64Reg, x64RSI, yv)
		} else {
			a.loadDisp32(x64R9, x64RDI, offOutF64Ptr)
			a.vmovupdStoreSIB(x64R9, x64RSI, yv)
		}
		a.addImm8(rCnt, 4)
	}
	if skipLateF64 >= 0 {
		a.patchRel32(skipLateF64, len(a.b))
	}

	// Verified 4-row loop advance: ADD RSI, 4; MOV R9, RSI; ADD R9, 3; CMP R9, R8; JL vecHead
	a.addImm8(x64RSI, 4)
	a.movRR(x64R9, x64RSI)
	a.addImm8(x64R9, 3)
	a.cmpRR(x64R9, x64R8)
	backVec := a.jccRel32(x64CondL)
	a.patchRel32(backVec, vecHead)

	// Commit vector accumulators into args before the scalar tail.
	if p.Sink == SinkFilterIndices {
		a.storeDisp32(x64RDI, rCnt, offOutCount)
	} else {
		a.testRR(rCnt, rCnt)
		noVecMatch := a.jccRel32(x64CondE)
		a.loadDisp32(x64RCX, x64RDI, offOutCount)
		a.addRR(x64RCX, rCnt)
		a.storeDisp32(x64RDI, x64RCX, offOutCount)
		if isSum {
			if strictSeqSum {
				a.vmovqToGPR(x64RCX, ySum)
				a.storeDisp32(x64RDI, x64RCX, offOutSum)
			} else {
				a.vextractf128(yScr, ySum, 1)
				a.vaddpd(ySum, ySum, yScr)
				a.vpunpckhqdq128(yScr, ySum, ySum)
				a.vaddsd(ySum, ySum, yScr)
				a.loadDisp32(x64RCX, x64RDI, offOutSum)
				a.vmovqFromGPR(yScr, x64RCX)
				a.vaddsd(yScr, yScr, ySum)
				a.vmovqToGPR(x64RCX, yScr)
				a.storeDisp32(x64RDI, x64RCX, offOutSum)
			}
		}
		if isMinMax {
			a.emitReduceF64Extremes(yMin, yScr, x64RDI, offOutMin, 1)
			a.emitReduceF64Extremes(yMax, yScr, x64RDI, offOutMax, 14)
		}
		a.patchRel32(noVecMatch, len(a.b))
	}
	a.patchRel32(skipVec, len(a.b))

	// 1-row scalar tail reusing emitF64Node + emitF64Sink for exact parity.
	a.cmpRR(x64RSI, x64R8)
	skipTail := a.jccRel32(x64CondGE)
	tailHead := len(a.b)
	a.xorRR(x64R10, x64R10)
	a.xorRR(x64R11, x64R11)
	for i, n := range nodes {
		if err := a.emitF64Node(i, n); err != nil {
			return nil, err
		}
	}
	if err := a.emitF64Sink(p); err != nil {
		return nil, err
	}
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	backTail := a.jccRel32(x64CondL)
	a.patchRel32(backTail, tailHead)
	a.patchRel32(skipTail, len(a.b))

	a.patchRel32(earlyRet, len(a.b))
	a.vzeroupper()
	a.emit(0xC3)

	return a.finalize(VerifyAMD64Code, "amd64-f64-avx2")
}

// emitSeqSumF64Reg sequentially adds passing lanes 0..3 from yv directly into
// the register-resident XMM accumulator yAcc, avoiding per-4-row memory reload/store.
func (a *x64Asm) emitSeqSumF64Reg(yv, yAcc, yScr uint8, hasFilter bool) {
	skipAll := -1
	if hasFilter {
		a.testRR(x64RDX, x64RDX)
		skipAll = a.jccRel32(x64CondE)
	}
	for lane := range 4 {
		skipLane := -1
		if hasFilter {
			a.testImm32(x64RDX, 1<<uint(lane))
			skipLane = a.jccRel32(x64CondE)
		}
		switch lane {
		case 0:
			a.vaddsd(yAcc, yAcc, yv)
		case 1:
			a.vpunpckhqdq128(yScr, yv, yv)
			a.vaddsd(yAcc, yAcc, yScr)
		case 2:
			a.vextractf128(yScr, yv, 1)
			a.vaddsd(yAcc, yAcc, yScr)
		case 3:
			a.vextractf128(yScr, yv, 1)
			a.vpunpckhqdq128(yScr, yScr, yScr)
			a.vaddsd(yAcc, yAcc, yScr)
		}
		if skipLane >= 0 {
			a.patchRel32(skipLane, len(a.b))
		}
	}
	if skipAll >= 0 {
		a.patchRel32(skipAll, len(a.b))
	}
}

// emitSeqSumF64 sequentially extracts lanes 0..3 from yv and adds each passing
// lane into [rBase + valOff] using scalar VADDSD, preserving exact IEEE-754
// evaluation order (-0.0, NaN, Inf, non-associativity).
// Preserves RDI, RSI, R8, R9, R10, RAX, RDX, and yv; clobbers RCX, R11, yAcc, yScr.
func (a *x64Asm) emitSeqSumF64(yv, yAcc, yScr, rBase uint8, valOff uint32, hasFilter bool) {
	skipAll := -1
	if hasFilter {
		a.testRR(x64RDX, x64RDX)
		skipAll = a.jccRel32(x64CondE)
	}
	a.loadDisp32(x64RCX, rBase, valOff)
	a.vmovqFromGPR(yAcc, x64RCX)
	for lane := range 4 {
		skipLane := -1
		if hasFilter {
			a.movImm64(x64R11, int64(1)<<uint(lane))
			a.andRR(x64R11, x64RDX)
			skipLane = a.jccRel32(x64CondE)
		}
		switch lane {
		case 0:
			a.vaddsd(yAcc, yAcc, yv)
		case 1:
			a.vpunpckhqdq128(yScr, yv, yv)
			a.vaddsd(yAcc, yAcc, yScr)
		case 2:
			a.vextractf128(yScr, yv, 1)
			a.vaddsd(yAcc, yAcc, yScr)
		case 3:
			a.vextractf128(yScr, yv, 1)
			a.vpunpckhqdq128(yScr, yScr, yScr)
			a.vaddsd(yAcc, yAcc, yScr)
		}
		if skipLane >= 0 {
			a.patchRel32(skipLane, len(a.b))
		}
	}
	a.vmovqToGPR(x64RCX, yAcc)
	a.storeDisp32(rBase, x64RCX, valOff)
	if skipAll >= 0 {
		a.patchRel32(skipAll, len(a.b))
	}
}

// emitReduceF64Extremes folds all 4 lanes of srcY (must be in YMM1..YMM6) into
// [rBase + outOff] using scalar VCMPSD pred (1 for min: lane < cur, 14 for max: lane > cur).
// Preserves srcY and rBase; clobbers RCX, RDX, R11, XMM0, yScr.
func (a *x64Asm) emitReduceF64Extremes(srcY, yScr, rBase uint8, outOff uint32, pred uint8) {
	a.loadDisp32(x64RCX, rBase, outOff)
	a.vmovqToGPR(x64R11, srcY)
	a.emitScalarFoldF64(x64RCX, x64R11, yScr, pred)
	a.vpunpckhqdq128(yScr, srcY, srcY)
	a.vmovqToGPR(x64R11, yScr)
	a.emitScalarFoldF64(x64RCX, x64R11, yScr, pred)
	a.vextractf128(yScr, srcY, 1)
	a.vmovqToGPR(x64R11, yScr)
	a.emitScalarFoldF64(x64RCX, x64R11, yScr, pred)
	a.vextractf128(yScr, srcY, 1)
	a.vpunpckhqdq128(yScr, yScr, yScr)
	a.vmovqToGPR(x64R11, yScr)
	a.emitScalarFoldF64(x64RCX, x64R11, yScr, pred)
	a.storeDisp32(rBase, x64RCX, outOff)
}

func (a *x64Asm) emitScalarFoldF64(rCur, rVal, yScr, pred uint8) {
	a.vmovqFromGPR(0, rCur)
	a.vmovqFromGPR(yScr, rVal)
	a.vcmpsd(0, yScr, 0, pred)
	a.vmovqToGPR(x64RDX, 0)
	a.testRR(x64RDX, x64RDX)
	a.cmovCC(x64CondNE, rCur, rVal)
}

// EmitAMD64F64MultiAggAVX2 emits a verified 4-wide AVX2 NOT-NULL float64
// SinkMultiAgg kernel strictly using YMM0..YMM7 with a 1-row scalar tail and
// mandatory VZEROUPPER before RET. Supports AggCount, AggSumF64, AggMinF64,
// and AggMaxF64.
func (vp *VerifiedProgram) EmitAMD64F64MultiAggAVX2() ([]byte, error) {
	if vp == nil || vp.Program.Sink != SinkMultiAgg {
		return nil, fmt.Errorf("%w: AMD64 F64 AVX2 multiagg: expected SinkMultiAgg", ErrUnsupported)
	}
	p := &vp.Program
	if len(p.Aggs) == 0 || len(p.Aggs) > MaxAggs {
		return nil, fmt.Errorf("%w: AMD64 F64 AVX2 multiagg: %d aggs outside 1..%d limit", ErrUnsupported, len(p.Aggs), MaxAggs)
	}
	for _, n := range p.Nodes {
		if r := avx2F64OpRejectReason(n); r != "" {
			return nil, fmt.Errorf("%w: AMD64 F64 AVX2 multiagg: %s", ErrUnsupported, r)
		}
	}
	strictSeqSum := p.FloatMode != FloatFast
	hasSum := false
	for _, agg := range p.Aggs {
		if agg.Op == AggSumF64 {
			hasSum = true
			break
		}
	}
	aggYMM := make([]int, len(p.Aggs))
	nextAcc := 14 // YMM15 = scratch
	if strictSeqSum && hasSum {
		// Reserve YMM14 as shared scalar accumulator scratch for sequential VADDSD.
		nextAcc = 13
	}
	for ai, agg := range p.Aggs {
		switch agg.Op {
		case AggCount:
			aggYMM[ai] = -1
		case AggSumF64:
			if strictSeqSum {
				aggYMM[ai] = -1
				continue
			}
			if nextAcc < 1 {
				return nil, fmt.Errorf("%w: AMD64 F64 AVX2 multiagg: insufficient YMM accumulators", ErrUnsupported)
			}
			aggYMM[ai] = nextAcc
			nextAcc--
		case AggMinF64, AggMaxF64:
			if nextAcc < 1 {
				return nil, fmt.Errorf("%w: AMD64 F64 AVX2 multiagg: insufficient YMM accumulators", ErrUnsupported)
			}
			aggYMM[ai] = nextAcc
			nextAcc--
		default:
			return nil, fmt.Errorf("%w: AMD64 F64 AVX2 multiagg: unsupported agg op %d", ErrUnsupported, agg.Op)
		}
	}
	nodePool := nextAcc + 1
	var sinkRefs []int
	if p.FilterNode >= 0 {
		sinkRefs = append(sinkRefs, p.FilterNode)
	}
	for _, agg := range p.Aggs {
		if agg.ValueNode >= 0 {
			sinkRefs = append(sinkRefs, int(agg.ValueNode))
		}
	}
	nodeReg, pinned, lastUse, ok := allocAVX2F64Regs(p, nodePool, sinkRefs, true, nil, nil)
	if !ok {
		nodeReg, pinned, lastUse, ok = allocAVX2F64Regs(p, nodePool, sinkRefs, false, nil, nil)
	}
	if !ok {
		return nil, fmt.Errorf("%w: AMD64 F64 AVX2 multiagg: live DAG values exceed %d-YMM budget with %d agg accumulators", ErrUnsupported, nodePool, 14-nextAcc)
	}

	const (
		rCnt    uint8 = x64RAX
		rHasMM  uint8 = x64R10
		ySeqAcc uint8 = 14
		yScr    uint8 = 15
	)
	nodes := p.Nodes
	var a x64Asm

	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)

	a.xorRR(x64RSI, x64RSI)
	a.xorRR(rCnt, rCnt)

	a.movImm64(x64R9, 4)
	a.cmpRR(x64R8, x64R9)
	skipVec := a.jccRel32(x64CondL)

	a.xorRR(rHasMM, rHasMM)
	for ai, agg := range p.Aggs {
		if aggYMM[ai] < 0 {
			continue
		}
		ya := uint8(aggYMM[ai])
		switch agg.Op {
		case AggSumF64:
			a.vxorpd(ya, ya, ya)
		case AggMinF64, AggMaxF64:
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.loadDisp32(x64RCX, x64R9, uint32(ai*16+8))
			a.testRR(x64RCX, x64RCX)
			notInit := a.jccRel32(x64CondE)
			a.loadDisp32(x64RCX, x64R9, uint32(ai*16))
			a.vmovqFromGPR(ya, x64RCX)
			a.vbroadcastsd(ya, ya)
			a.movImm64(x64RCX, int64(1)<<uint(ai))
			a.orRR(rHasMM, x64RCX)
			a.patchRel32(notInit, len(a.b))
		}
	}

	a.emitAVX2F64HoistConsts(nodes, nodeReg, pinned)

	vecHead := len(a.b)
	a.emitAVX2F64LoopBody(nodes, nodeReg, pinned, lastUse, yScr)

	if p.FilterNode >= 0 {
		a.vmovmskpd(x64RDX, uint8(nodeReg[p.FilterNode]))
		a.emitAVX2Popcount4Add(rCnt, x64RDX)
	} else {
		a.movImm64(x64RDX, 0xF)
		a.addImm8(rCnt, 4)
	}

	skipAllMM := -1
	hasAnyMM := false
	for _, agg := range p.Aggs {
		if agg.Op == AggMinF64 || agg.Op == AggMaxF64 {
			hasAnyMM = true
			break
		}
	}
	if p.FilterNode >= 0 && hasAnyMM {
		a.testRR(x64RDX, x64RDX)
		skipAllMM = a.jccRel32(x64CondE)
	}

	for ai, agg := range p.Aggs {
		if agg.Op == AggCount {
			continue
		}
		yv := uint8(nodeReg[agg.ValueNode])
		switch agg.Op {
		case AggSumF64:
			if strictSeqSum {
				a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
				a.emitSeqSumF64(yv, ySeqAcc, yScr, x64R9, uint32(ai*16), p.FilterNode >= 0)
			} else if p.FilterNode >= 0 {
				ya := uint8(aggYMM[ai])
				yf := uint8(nodeReg[p.FilterNode])
				a.vandpd(yScr, yf, yv)
				a.vaddpd(ya, ya, yScr)
			} else {
				ya := uint8(aggYMM[ai])
				a.vaddpd(ya, ya, yv)
			}
		case AggMinF64, AggMaxF64:
			ya := uint8(aggYMM[ai])
			a.movImm64(x64RCX, int64(1)<<uint(ai))
			a.testRR(rHasMM, x64RCX)
			alreadyInit := a.jccRel32(x64CondNE)
			a.emitExtractFirstLane(yv, yScr)
			a.vmovqFromGPR(ya, x64RCX)
			a.vbroadcastsd(ya, ya)
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.storeDisp32(x64R9, x64RCX, uint32(ai*16))
			a.movImm64(x64RCX, int64(1)<<uint(ai))
			a.orRR(rHasMM, x64RCX)
			a.patchRel32(alreadyInit, len(a.b))
			pred := uint8(1)
			if agg.Op == AggMaxF64 {
				pred = 14
			}
			a.vcmppd(yScr, yv, ya, pred)
			if p.FilterNode >= 0 {
				a.vpand(yScr, yScr, uint8(nodeReg[p.FilterNode]))
			}
			a.vblendvpd(ya, ya, yv, yScr)
		}
	}
	if skipAllMM >= 0 {
		// Still need to ensure filtered AggSumF64 runs? Mask is 0 so adding 0.0 is a no-op!
		a.patchRel32(skipAllMM, len(a.b))
	}

	// Verified 4-row loop advance: ADD RSI, 4; MOV R9, RSI; ADD R9, 3; CMP R9, R8; JL vecHead
	a.addImm8(x64RSI, 4)
	a.movRR(x64R9, x64RSI)
	a.addImm8(x64R9, 3)
	a.cmpRR(x64R9, x64R8)
	backVec := a.jccRel32(x64CondL)
	a.patchRel32(backVec, vecHead)

	// Merge vector accumulators if any row matched.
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
		case AggSumF64:
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			if !strictSeqSum {
				ya := uint8(aggYMM[ai])
				a.vextractf128(yScr, ya, 1)
				a.vaddpd(ya, ya, yScr)
				a.vpunpckhqdq128(yScr, ya, ya)
				a.vaddsd(ya, ya, yScr)
				a.loadDisp32(x64RCX, x64R9, valOff)
				a.vmovqFromGPR(yScr, x64RCX)
				a.vaddsd(yScr, yScr, ya)
				a.vmovqToGPR(x64RCX, yScr)
				a.storeDisp32(x64R9, x64RCX, valOff)
			}
			a.loadDisp32(x64RCX, x64R9, cntOff)
			a.addRR(x64RCX, rCnt)
			a.storeDisp32(x64R9, x64RCX, cntOff)
		case AggMinF64, AggMaxF64:
			ya := uint8(aggYMM[ai])
			pred := uint8(1)
			if agg.Op == AggMaxF64 {
				pred = 14
			}
			a.loadDisp32(x64R9, x64RDI, offMultiAggOutPtr)
			a.emitReduceF64Extremes(ya, yScr, x64R9, valOff, pred)
			a.loadDisp32(x64RCX, x64R9, cntOff)
			a.addRR(x64RCX, rCnt)
			a.storeDisp32(x64R9, x64RCX, cntOff)
		}
	}
	a.patchRel32(noVecMatch, len(a.b))
	a.patchRel32(skipVec, len(a.b))

	// 1-row scalar tail loop reusing emitF64Node.
	a.cmpRR(x64RSI, x64R8)
	skipTail := a.jccRel32(x64CondGE)
	tailHead := len(a.b)
	a.xorRR(x64R10, x64R10)
	a.xorRR(x64R11, x64R11)
	for i, n := range nodes {
		if err := a.emitF64Node(i, n); err != nil {
			return nil, err
		}
	}
	skipFilt := -1
	if p.FilterNode >= 0 {
		a.loadNode(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipFilt = a.jccRel32(x64CondE)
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
		case AggSumF64:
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
			pred := uint8(1)
			if agg.Op == AggMaxF64 {
				pred = 14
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
		}
	}
	a.emitIncOutCount()
	if skipFilt >= 0 {
		a.patchRel32(skipFilt, len(a.b))
	}
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	backTail := a.jccRel32(x64CondL)
	a.patchRel32(backTail, tailHead)
	a.patchRel32(skipTail, len(a.b))

	a.patchRel32(earlyRet, len(a.b))
	a.vzeroupper()
	a.emit(0xC3)

	return a.finalize(VerifyAMD64Code, "amd64-f64-multiagg-avx2")
}
