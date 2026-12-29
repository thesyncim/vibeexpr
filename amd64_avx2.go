package exprjit

import (
	"fmt"
	"math"

	"golang.org/x/sys/cpu"
)

// hostHasAVX2 reports runtime AVX2 availability on amd64 (always false elsewhere).
func hostHasAVX2() bool { return cpu.X86.HasAVX2 }

func (a *x64Asm) addImm8(rd, imm uint8) {
	a.emit(rex(1, 0, 0, rd), 0x83, modrm(3, 0, rd), imm)
}

// Statically verified 4-wide 64-bit AVX2 fast-path emitter for amd64.
// Strictly uses caller-saved vector registers YMM0..YMM7 (never YMM8..YMM15)
// and emits VZEROUPPER (0xC5 0xF8 0x77) before every RET to prevent AVX-SSE
// transition penalties inside the Go runtime.
const (
	x64VZeroUpperB0 byte = 0xC5
	x64VZeroUpperB1 byte = 0xF8
	x64VZeroUpperB2 byte = 0x77

	vexMap0F   uint8 = 1
	vexMap0F38 uint8 = 2
	vexMap0F3A uint8 = 3

	vexPPNone uint8 = 0
	vexPP66   uint8 = 1
	vexPPF3   uint8 = 2
)

// vex3 emits a 3-byte VEX prefix (0xC4) for YMM0..YMM7 and GPRs R0..R15.
func (a *x64Asm) vex3(mmmmm, w, vvvv, l, pp, reg, idx, rm uint8) {
	b1 := (((^(reg >> 3)) & 1) << 7) | (((^(idx >> 3)) & 1) << 6) | (((^(rm >> 3)) & 1) << 5) | (mmmmm & 0x1F)
	b2 := ((w & 1) << 7) | (((^vvvv) & 0x0F) << 3) | ((l & 1) << 2) | (pp & 3)
	a.emit(0xC4, b1, b2)
}

func (a *x64Asm) vzeroupper() {
	a.emit(x64VZeroUpperB0, x64VZeroUpperB1, x64VZeroUpperB2)
}

// vmovdquLoadSIB emits VMOVDQU ymm, [rBase + rIdx*8].
func (a *x64Asm) vmovdquLoadSIB(yd, rBase, rIdx uint8) {
	a.vex3(vexMap0F, 0, 0, 1, vexPPF3, yd, rIdx, rBase)
	a.emit(0x6F, modrm(0, yd, 4), (3<<6)|((rIdx&7)<<3)|(rBase&7))
}

// vmovqFromGPR emits VMOVQ xmm, r64.
func (a *x64Asm) vmovqFromGPR(xd, rs uint8) {
	a.vex3(vexMap0F, 1, 0, 0, vexPP66, xd, 0, rs)
	a.emit(0x6E, modrm(3, xd, rs))
}

// vmovqToGPR emits VMOVQ r64, xmm (note: xmm in modrm.reg, gpr in modrm.rm).
func (a *x64Asm) vmovqToGPR(rd, xs uint8) {
	a.vex3(vexMap0F, 1, 0, 0, vexPP66, xs, 0, rd)
	a.emit(0x7E, modrm(3, xs, rd))
}

// vmovmskpd emits VMOVMSKPD r32/r64, ymm (extracts sign bit of each 64-bit lane into bits 0..3).
func (a *x64Asm) vmovmskpd(rd, ym uint8) {
	a.vex3(vexMap0F, 0, 0, 1, vexPP66, rd, 0, ym)
	a.emit(0x50, modrm(3, rd, ym))
}

// vpbroadcastq emits VPBROADCASTQ ymm, xmm.
func (a *x64Asm) vpbroadcastq(yd, xm uint8) {
	a.vex3(vexMap0F38, 0, 0, 1, vexPP66, yd, 0, xm)
	a.emit(0x59, modrm(3, yd, xm))
}

func (a *x64Asm) vpaddq(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xD4, modrm(3, yd, ym))
}
func (a *x64Asm) vpsubq(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xFB, modrm(3, yd, ym))
}
func (a *x64Asm) vpand(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xDB, modrm(3, yd, ym))
}

// vpandn emits VPANDN yd, yn, ym (computes (~yn) & ym).
func (a *x64Asm) vpandn(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xDF, modrm(3, yd, ym))
}

// vpsllqImm emits VPSLLQ yd, ym, imm8 (NOTE: dst in VEX.vvvv, src in ModRM.rm, ModRM.reg=6).
func (a *x64Asm) vpsllqImm(yd, ym, imm uint8) {
	a.vex3(vexMap0F, 0, yd, 1, vexPP66, 0, 0, ym)
	a.emit(0x73, modrm(3, 6, ym), imm&63)
}
func (a *x64Asm) vpor(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xEB, modrm(3, yd, ym))
}
func (a *x64Asm) vpxor(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xEF, modrm(3, yd, ym))
}
func (a *x64Asm) vpcmpeqq(yd, yn, ym uint8) {
	a.vex3(vexMap0F38, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x29, modrm(3, yd, ym))
}
func (a *x64Asm) vpcmpgtq(yd, yn, ym uint8) {
	a.vex3(vexMap0F38, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x37, modrm(3, yd, ym))
}

// vpblendvb emits VPBLENDVB yd, yn(false), ym(true), mask.
func (a *x64Asm) vpblendvb(yd, yn, ym, mask uint8) {
	a.vex3(vexMap0F3A, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x4C, modrm(3, yd, ym), (mask&0xF)<<4)
}

// vextracti128 emits VEXTRACTI128 xd, ys, imm8 (note: ys in modrm.reg, xd in modrm.rm).
func (a *x64Asm) vextracti128(xd, ys, imm uint8) {
	a.vex3(vexMap0F3A, 0, 0, 1, vexPP66, ys, 0, xd)
	a.emit(0x39, modrm(3, ys, xd), imm&1)
}

// vpunpckhqdq128 emits VPUNPCKHQDQ xd, xn, xm (128-bit lane copy when xn == xm).
func (a *x64Asm) vpunpckhqdq128(xd, xn, xm uint8) {
	a.vex3(vexMap0F, 0, xn, 0, vexPP66, xd, 0, xm)
	a.emit(0x6D, modrm(3, xd, xm))
}

func avx2IntOpRejectReason(nodes []Node, n Node) string {
	switch n.Op {
	case OpColRef, OpConstI64, OpNeg, OpAdd, OpSub, OpBitAnd, OpBitOr, OpBitXor,
		OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpAnd, OpOr, OpNot, OpSelect,
		OpIsDistinctFrom, OpCoalesce:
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

// allocAVX2ValRegs allocates YMM registers from [0..poolSize-1] for NOT-NULL
// 4-wide AVX2 evaluation using exact liveness. OpConstI64 nodes used solely as
// OpShl.B shift counts receive nodeReg == -1 (zero YMM registers consumed).
// When pinConsts is true, loop-invariant OpConstI64/OpParamI64 nodes remain
// live across the whole loop for pre-broadcasting.
func allocAVX2ValRegs(p *Program, poolSize int, sinkRefs []int, pinConsts bool) (nodeReg []int, pinned []bool, lastUse []int, ok bool) {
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
	// Walk backward so dead nodes are never marked live.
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
		case OpColRef, OpConstI64, OpParamI64:
		case OpNeg, OpNot, OpIsNull, OpIsNotNull:
			mark(nd.A)
		case OpShl:
			mark(nd.A)
		case OpSelect:
			mark(nd.A)
			mark(nd.B)
			mark(nd.C)
		default:
			mark(nd.A)
			mark(nd.B)
		}
	}
	freeMask := uint8((1 << uint(poolSize)) - 1)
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
			if lastUse[i] >= 0 && (nd.Op == OpConstI64 || nd.Op == OpParamI64) {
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
	freeDead := func(i int) {
		nd := nodes[i]
		tryFree := func(u int32) {
			if u >= 0 && int(u) < i && !pinned[u] && lastUse[u] == i && nodeReg[u] >= 0 {
				freeMask |= 1 << uint(nodeReg[u])
			}
		}
		switch nd.Op {
		case OpColRef, OpConstI64, OpParamI64:
		case OpNeg, OpNot, OpIsNull, OpIsNotNull:
			tryFree(nd.A)
		case OpShl:
			tryFree(nd.A)
		case OpSelect:
			tryFree(nd.A)
			tryFree(nd.B)
			tryFree(nd.C)
		default:
			tryFree(nd.A)
			tryFree(nd.B)
		}
	}
	for i := range n {
		if lastUse[i] < 0 || pinned[i] {
			continue
		}
		// All NOT-NULL AVX2 node ops read sources before writing dst, so dead inputs may be reused.
		freeDead(i)
		r := allocReg()
		if r < 0 {
			return nil, nil, nil, false
		}
		nodeReg[i] = r
	}
	return nodeReg, pinned, lastUse, true
}

func (vp *VerifiedProgram) avx2SinkRefs() []int {
	p := &vp.Program
	var refs []int
	if p.FilterNode >= 0 {
		refs = append(refs, p.FilterNode)
	}
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		refs = append(refs, p.ValueNode)
	}
	return refs
}

func (vp *VerifiedProgram) amd64AVX2Plan() (nodeReg []int, pinned []bool, lastUse []int, reason string) {
	if vp == nil {
		return nil, nil, nil, "AMD64 AVX2: nil program"
	}
	p := &vp.Program
	poolSize := 5
	switch p.Sink {
	case SinkCount, SinkSumI64, SinkFilterBitmask, SinkFilterIndices:
	case SinkMinMaxSumCount:
		poolSize = 4 // reserves YMM4=vMin and YMM5=vMax
	default:
		sm, _ := LookupSinkMeta(p.Sink)
		return nil, nil, nil, fmt.Sprintf("AMD64 AVX2: unsupported sink %s", sm.Name)
	}
	for _, n := range p.Nodes {
		if r := avx2IntOpRejectReason(p.Nodes, n); r != "" {
			return nil, nil, nil, "AMD64 AVX2: " + r
		}
	}
	refs := vp.avx2SinkRefs()
	if nodeReg, pinned, lastUse, ok := allocAVX2ValRegs(p, poolSize, refs, true); ok {
		return nodeReg, pinned, lastUse, ""
	}
	if nodeReg, pinned, lastUse, ok := allocAVX2ValRegs(p, poolSize, refs, false); ok {
		return nodeReg, pinned, lastUse, ""
	}
	return nil, nil, nil, fmt.Sprintf("AMD64 AVX2: live values exceed %d-YMM register budget for sink", poolSize)
}

func (vp *VerifiedProgram) amd64AVX2RejectReason() string {
	_, _, _, reason := vp.amd64AVX2Plan()
	return reason
}

// EligibleForAMD64AVX2 reports whether vp can execute on the 4-wide AVX2
// YMM0..YMM7 zero-spill fast path.
func (vp *VerifiedProgram) EligibleForAMD64AVX2() bool {
	return vp.amd64AVX2RejectReason() == ""
}

// EmitAMD64AVX2 compiles an eligible NOT-NULL VerifiedProgram into a verified
// 4-wide 64-bit AVX2 loop using strictly YMM0..YMM7 with a 1-row scalar tail
// and mandatory VZEROUPPER before RET.
//
// Register map:
//   - SinkCount / SinkSumI64 / SinkFilterBitmask / SinkFilterIndices:
//     YMM0..YMM4 = nodes, YMM5 = scratch, YMM6 = vSum, YMM7 = vCnt
//   - SinkMinMaxSumCount:
//     YMM0..YMM3 = nodes, YMM4 = vMin, YMM5 = vMax, YMM6 = vSum, YMM7 = scratch
//     (count uses VMOVMSKPD + 4-bit popcount lookup in GPR).
func (vp *VerifiedProgram) EmitAMD64AVX2() ([]byte, error) {
	nodeReg, pinned, lastUse, reason := vp.amd64AVX2Plan()
	if reason != "" {
		return nil, fmt.Errorf("%w: %s", ErrUnsupported, reason)
	}
	p := &vp.Program
	nodes := p.Nodes
	var a x64Asm

	const (
		rCnt uint8 = x64RAX
		rSum uint8 = x64R10
		yMin uint8 = 4
		yMax uint8 = 5
		ySum uint8 = 6
	)
	isMinMax := p.Sink == SinkMinMaxSumCount
	yScr := uint8(5)
	yCnt := uint8(7)
	if isMinMax {
		yScr = 7
	}

	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)

	a.loadDisp32(rCnt, x64RDI, offOutCount)
	if p.Sink == SinkSumI64 || isMinMax {
		a.loadDisp32(rSum, x64RDI, offOutSum)
	}
	a.xorRR(x64RSI, x64RSI) // rowIdx = 0
	if !isMinMax {
		a.vpxor(yCnt, yCnt, yCnt)
	}
	if p.Sink == SinkSumI64 || isMinMax {
		a.vpxor(ySum, ySum, ySum)
	}

	// Skip 4-wide vector loop when RowCount < 4.
	a.movImm64(x64R9, 4)
	a.cmpRR(x64R8, x64R9)
	skipVec := a.jccRel32(x64CondL)

	if isMinMax {
		a.movImm64(x64RCX, math.MaxInt64)
		a.vmovqFromGPR(yMin, x64RCX)
		a.vpbroadcastq(yMin, yMin)
		a.movImm64(x64RCX, math.MinInt64)
		a.vmovqFromGPR(yMax, x64RCX)
		a.vpbroadcastq(yMax, yMax)
	}

	// Pre-broadcast pinned OpConstI64 and OpParamI64 nodes into their permanent YMM slots.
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
			// VPBLENDVB yd, yn(C=false), ym(B=true), mask(A)
			a.vpblendvb(yd, uint8(nodeReg[n.C]), uint8(nodeReg[n.B]), uint8(nodeReg[n.A]))
		}
	}

	switch p.Sink {
	case SinkCount, SinkSumI64:
		if p.FilterNode >= 0 {
			yf := uint8(nodeReg[p.FilterNode])
			// True lanes hold -1, so subtracting adds +1 per matching row.
			a.vpsubq(yCnt, yCnt, yf)
			if p.Sink == SinkSumI64 {
				a.vpand(yScr, yf, uint8(nodeReg[p.ValueNode]))
				a.vpaddq(ySum, ySum, yScr)
			}
		} else {
			a.addImm8(rCnt, 4)
			if p.Sink == SinkSumI64 {
				a.vpaddq(ySum, ySum, uint8(nodeReg[p.ValueNode]))
			}
		}

	case SinkMinMaxSumCount:
		yv := uint8(nodeReg[p.ValueNode])
		if p.FilterNode >= 0 {
			yf := uint8(nodeReg[p.FilterNode])
			// Signed min: if (match && val < vMin) vMin = val
			a.vpcmpgtq(yScr, yMin, yv)
			a.vpand(yScr, yScr, yf)
			a.vpblendvb(yMin, yMin, yv, yScr)
			// Signed max: if (match && val > vMax) vMax = val
			a.vpcmpgtq(yScr, yv, yMax)
			a.vpand(yScr, yScr, yf)
			a.vpblendvb(yMax, yMax, yv, yScr)
			// Masked sum
			a.vpand(yScr, yf, yv)
			a.vpaddq(ySum, ySum, yScr)
			// Count via VMOVMSKPD + 4-bit popcount table (0x4332322132212110)
			a.vmovmskpd(x64RDX, yf)
			a.movRR(x64RCX, x64RDX)
			a.shlImm(x64RCX, 2)
			a.movImm64(x64R11, 0x4332322132212110)
			a.shrCL(x64R11)
			a.movImm64(x64RCX, 0xF)
			a.andRR(x64R11, x64RCX)
			a.addRR(rCnt, x64R11)
		} else {
			a.vpcmpgtq(yScr, yMin, yv)
			a.vpblendvb(yMin, yMin, yv, yScr)
			a.vpcmpgtq(yScr, yv, yMax)
			a.vpblendvb(yMax, yMax, yv, yScr)
			a.vpaddq(ySum, ySum, yv)
			a.addImm8(rCnt, 4)
		}

	case SinkFilterBitmask:
		if p.FilterNode >= 0 {
			yf := uint8(nodeReg[p.FilterNode])
			a.vpsubq(yCnt, yCnt, yf)
			a.vmovmskpd(x64RDX, yf)
			a.testRR(x64RDX, x64RDX)
			skipBM := a.jccRel32(x64CondE)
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
		if p.FilterNode >= 0 {
			yf := uint8(nodeReg[p.FilterNode])
			a.vmovmskpd(x64RDX, yf)
			a.testRR(x64RDX, x64RDX)
			skipEmit := a.jccRel32(x64CondE)
			a.loadDisp32(x64R9, x64RDI, offOutIndices)
			a.loadDisp32(x64RCX, x64RDI, offRowBase)
			a.addRR(x64RCX, x64RSI)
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

	// Horizontal reduce 4x64-bit lanes of yCnt / ySum using yScr.
	reduceYMM := func(srcY, dstGPR uint8) {
		a.vextracti128(yScr, srcY, 1)
		a.vpaddq(srcY, srcY, yScr)
		a.vpunpckhqdq128(yScr, srcY, srcY)
		a.vpaddq(srcY, srcY, yScr)
		a.vmovqToGPR(x64RCX, srcY)
		a.addRR(dstGPR, x64RCX)
	}
	if !isMinMax && (p.Sink == SinkCount || p.Sink == SinkSumI64 || p.Sink == SinkFilterBitmask) {
		reduceYMM(yCnt, rCnt)
	}
	if p.Sink == SinkSumI64 || isMinMax {
		reduceYMM(ySum, rSum)
	}
	if isMinMax {
		// Merge vector min/max only if at least one row matched in the vector loop.
		a.loadDisp32(x64RCX, x64RDI, offOutCount)
		a.cmpRR(rCnt, x64RCX)
		noVecMatch := a.jccRel32(x64CondE)

		reduceMinMax4 := func(srcY, dst, tmp uint8, isMax bool) {
			cond := x64CondL
			if isMax {
				cond = x64CondG
			}
			a.vmovqToGPR(dst, srcY)
			a.vpunpckhqdq128(yScr, srcY, srcY)
			a.vmovqToGPR(tmp, yScr)
			a.cmpRR(tmp, dst)
			a.cmovCC(cond, dst, tmp)
			a.vextracti128(yScr, srcY, 1)
			a.vmovqToGPR(tmp, yScr)
			a.cmpRR(tmp, dst)
			a.cmovCC(cond, dst, tmp)
			a.vpunpckhqdq128(yScr, yScr, yScr)
			a.vmovqToGPR(tmp, yScr)
			a.cmpRR(tmp, dst)
			a.cmovCC(cond, dst, tmp)
		}
		reduceMinMax4(yMin, x64R11, x64RCX, false)
		reduceMinMax4(yMax, x64RDX, x64RCX, true)

		a.loadDisp32(x64RCX, x64RDI, offHasMin)
		a.testRR(x64RCX, x64RCX)
		hasInit := a.jccRel32(x64CondNE)
		a.storeDisp32(x64RDI, x64R11, offOutMin)
		a.storeDisp32(x64RDI, x64RDX, offOutMax)
		a.movImm64(x64RCX, 1)
		a.storeDisp32(x64RDI, x64RCX, offHasMin)
		doneMM := a.jmpRel32()
		a.patchRel32(hasInit, len(a.b))
		a.loadDisp32(x64RCX, x64RDI, offOutMin)
		a.cmpRR(x64R11, x64RCX)
		a.cmovCC(x64CondL, x64RCX, x64R11)
		a.storeDisp32(x64RDI, x64RCX, offOutMin)
		a.loadDisp32(x64RCX, x64RDI, offOutMax)
		a.cmpRR(x64RDX, x64RCX)
		a.cmovCC(x64CondG, x64RCX, x64RDX)
		a.storeDisp32(x64RDI, x64RCX, offOutMax)
		a.patchRel32(doneMM, len(a.b))
		a.patchRel32(noVecMatch, len(a.b))
	}
	a.patchRel32(skipVec, len(a.b))

	// 1-row scalar tail loop for RowCount % 4 != 0.
	a.cmpRR(x64RSI, x64R8)
	skipTail := a.jccRel32(x64CondGE)
	// Hoist spill base into R9 for node temps (<= 5 nodes -> 40 bytes).
	a.loadDisp32(x64R9, x64RDI, offSpill)
	tailHead := len(a.b)
	for i, n := range nodes {
		off := uint32(i) * 8
		switch n.Op {
		case OpColRef:
			a.loadDisp32(x64RDX, x64RDI, offCols+uint32(n.Col)*8)
			a.movRR(x64R11, x64R9)
			a.movRR(x64R9, x64RDX)
			a.loadIdx8(x64RCX, x64R9, x64RSI)
			a.movRR(x64R9, x64R11)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpConstI64:
			a.movImm64(x64RCX, n.Imm)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpParamI64:
			a.loadDisp32(x64RCX, x64RDI, uint32(offParams+int(n.Imm)*8))
			a.storeDisp32(x64R9, x64RCX, off)
		case OpNeg:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.negR(x64RCX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpCoalesce:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpAdd:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.addRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpSub:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.subRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpBitAnd, OpAnd:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.andRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpBitOr, OpOr:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.orRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpBitXor:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.xorRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpShl:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.shlImm(x64RCX, uint8(nodes[n.B].Imm)&63)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpNot:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.movImm64(x64RDX, -1)
			a.xorRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpIsDistinctFrom:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.cmpRR(x64RCX, x64RDX)
			cond := x64CondE
			switch n.Op {
			case OpNe, OpIsDistinctFrom:
				cond = x64CondNE
			case OpLt:
				cond = x64CondL
			case OpLe:
				cond = x64CondLE
			case OpGt:
				cond = x64CondG
			case OpGe:
				cond = x64CondGE
			}
			a.setCC(cond, x64RCX)
			a.negR(x64RCX) // -1 / 0 mask convention
			a.storeDisp32(x64R9, x64RCX, off)
		case OpSelect:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.loadDisp32(x64R11, x64R9, uint32(n.C)*8)
			a.testRR(x64RCX, x64RCX)
			a.cmovCC(x64CondNE, x64R11, x64RDX)
			a.storeDisp32(x64R9, x64R11, off)
		}
	}

	switch p.Sink {
	case SinkCount, SinkSumI64:
		if p.FilterNode >= 0 {
			a.loadDisp32(x64RCX, x64R9, uint32(p.FilterNode)*8)
			a.subRR(rCnt, x64RCX)
			if p.Sink == SinkSumI64 {
				a.loadDisp32(x64RDX, x64R9, uint32(p.ValueNode)*8)
				a.andRR(x64RDX, x64RCX)
				a.addRR(rSum, x64RDX)
			}
		} else {
			a.addImm8(rCnt, 1)
			if p.Sink == SinkSumI64 {
				a.loadDisp32(x64RDX, x64R9, uint32(p.ValueNode)*8)
				a.addRR(rSum, x64RDX)
			}
		}

	case SinkMinMaxSumCount:
		skipTailMM := -1
		if p.FilterNode >= 0 {
			a.loadDisp32(x64RCX, x64R9, uint32(p.FilterNode)*8)
			a.testRR(x64RCX, x64RCX)
			skipTailMM = a.jccRel32(x64CondE)
		}
		a.loadDisp32(x64RDX, x64R9, uint32(p.ValueNode)*8)
		a.addRR(rSum, x64RDX)
		a.loadDisp32(x64RCX, x64RDI, offHasMin)
		a.testRR(x64RCX, x64RCX)
		hasInit := a.jccRel32(x64CondNE)
		a.storeDisp32(x64RDI, x64RDX, offOutMin)
		a.storeDisp32(x64RDI, x64RDX, offOutMax)
		a.movImm64(x64RCX, 1)
		a.storeDisp32(x64RDI, x64RCX, offHasMin)
		doneMM := a.jmpRel32()
		a.patchRel32(hasInit, len(a.b))
		a.loadDisp32(x64RCX, x64RDI, offOutMin)
		a.cmpRR(x64RDX, x64RCX)
		a.cmovCC(x64CondL, x64RCX, x64RDX)
		a.storeDisp32(x64RDI, x64RCX, offOutMin)
		a.loadDisp32(x64RCX, x64RDI, offOutMax)
		a.cmpRR(x64RDX, x64RCX)
		a.cmovCC(x64CondG, x64RCX, x64RDX)
		a.storeDisp32(x64RDI, x64RCX, offOutMax)
		a.patchRel32(doneMM, len(a.b))
		a.addImm8(rCnt, 1)
		if skipTailMM >= 0 {
			a.patchRel32(skipTailMM, len(a.b))
		}

	case SinkFilterBitmask:
		skipTailBM := -1
		if p.FilterNode >= 0 {
			a.loadDisp32(x64RCX, x64R9, uint32(p.FilterNode)*8)
			a.testRR(x64RCX, x64RCX)
			skipTailBM = a.jccRel32(x64CondE)
		}
		a.movRR(x64R11, x64R9)
		a.loadDisp32(x64R9, x64RDI, offOutBitmaskPtr)
		a.movRR(x64RCX, x64RSI)
		a.shrImm(x64RCX, 6)
		a.loadIdx8(x64RDX, x64R9, x64RCX)
		a.movImm64(x64R10, 1)
		a.movRR(x64RCX, x64RSI)
		a.shlCL(x64R10)
		a.orRR(x64RDX, x64R10)
		a.movRR(x64RCX, x64RSI)
		a.shrImm(x64RCX, 6)
		a.storeIdx8(x64R9, x64RCX, x64RDX)
		a.movRR(x64R9, x64R11)
		a.addImm8(rCnt, 1)
		if skipTailBM >= 0 {
			a.patchRel32(skipTailBM, len(a.b))
		}

	case SinkFilterIndices:
		skipTailFI := -1
		if p.FilterNode >= 0 {
			a.loadDisp32(x64RCX, x64R9, uint32(p.FilterNode)*8)
			a.testRR(x64RCX, x64RCX)
			skipTailFI = a.jccRel32(x64CondE)
		}
		a.movRR(x64R11, x64R9)
		a.loadDisp32(x64R9, x64RDI, offOutIndices)
		a.loadDisp32(x64RCX, x64RDI, offRowBase)
		a.addRR(x64RCX, x64RSI)
		a.storeWIdx4(x64R9, rCnt, x64RCX)
		a.movRR(x64R9, x64R11)
		a.addImm8(rCnt, 1)
		if skipTailFI >= 0 {
			a.patchRel32(skipTailFI, len(a.b))
		}
	}

	a.addImm8(x64RSI, 1)
	a.cmpRR(x64RSI, x64R8)
	backTail := a.jccRel32(x64CondL)
	a.patchRel32(backTail, tailHead)
	a.patchRel32(skipTail, len(a.b))

	// Epilogue: store accumulators, mandatory VZEROUPPER, RET.
	a.storeDisp32(x64RDI, rCnt, offOutCount)
	if p.Sink == SinkSumI64 || isMinMax {
		a.storeDisp32(x64RDI, rSum, offOutSum)
	}
	a.patchRel32(earlyRet, len(a.b))
	a.vzeroupper()
	a.emit(0xC3)

	return a.finalize(VerifyAMD64Code, "avx2")
}
