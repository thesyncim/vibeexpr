package exprjit

import (
	"fmt"
	"math"
)

// Statically verified 8-wide 512-bit EVEX AVX-512 emitter for amd64.
// Uses ZMM0..ZMM31 (ZMM0..ZMM11 and ZMM16..ZMM29 for DAG nodes/constants,
// ZMM12=zMin, ZMM13=zMax, ZMM14=zSum, ZMM15=zScr so VEX3 horizontal reductions
// can address them, ZMM30=yRowIdx, ZMM31=yEight) and opmasks k1..k7 (k0 = unmasked).
// Emits mandatory VZEROUPPER before RET.

const (
	evexLL128 uint8 = 0
	evexLL256 uint8 = 1
	evexLL512 uint8 = 2
)

// evex emits a 4-byte EVEX prefix: 0x62 P0 P1 P2 (for memory/SIB forms).
func (a *x64Asm) evex(mmm, w, vvvv, ll, pp, reg, idx, rm, z, aaa uint8) {
	r := (^reg >> 3) & 1
	rP := (^reg >> 4) & 1
	x := (^idx >> 3) & 1
	b := (^rm >> 3) & 1
	vP := (^vvvv >> 4) & 1
	p0 := (r << 7) | (x << 6) | (b << 5) | (rP << 4) | (mmm & 0x07)
	p1 := ((w & 1) << 7) | (((^vvvv) & 0x0F) << 3) | (1 << 2) | (pp & 3)
	p2 := ((z & 1) << 7) | ((ll & 3) << 5) | (vP << 3) | (aaa & 7)
	a.emit(0x62, p0, p1, p2)
}

// evexRR emits a 4-byte EVEX prefix for reg-reg (mod=3) forms where EVEX.X encodes rm[4].
func (a *x64Asm) evexRR(mmm, w, vvvv, ll, pp, reg, rm, z, aaa uint8) {
	r := (^reg >> 3) & 1
	rP := (^reg >> 4) & 1
	x := (^rm >> 4) & 1
	b := (^rm >> 3) & 1
	vP := (^vvvv >> 4) & 1
	p0 := (r << 7) | (x << 6) | (b << 5) | (rP << 4) | (mmm & 0x07)
	p1 := ((w & 1) << 7) | (((^vvvv) & 0x0F) << 3) | (1 << 2) | (pp & 3)
	p2 := ((z & 1) << 7) | ((ll & 3) << 5) | (vP << 3) | (aaa & 7)
	a.emit(0x62, p0, p1, p2)
}

func (a *x64Asm) evexVmovdqu64LoadSIB(zd, rBase, rIdx uint8) {
	a.evex(vexMap0F, 1, 0, evexLL512, vexPPF3, zd, rIdx, rBase, 0, 0)
	a.emit(0x6F, modrm(0, zd, 4), (3<<6)|((rIdx&7)<<3)|(rBase&7))
}
func (a *x64Asm) evexVmovdqu64StoreSIB(rBase, rIdx, zs uint8) {
	a.evex(vexMap0F, 1, 0, evexLL512, vexPPF3, zs, rIdx, rBase, 0, 0)
	a.emit(0x7F, modrm(0, zs, 4), (3<<6)|((rIdx&7)<<3)|(rBase&7))
}
func (a *x64Asm) evexVmovupdLoadSIB(zd, rBase, rIdx uint8) {
	a.evex(vexMap0F, 1, 0, evexLL512, vexPP66, zd, rIdx, rBase, 0, 0)
	a.emit(0x10, modrm(0, zd, 4), (3<<6)|((rIdx&7)<<3)|(rBase&7))
}
func (a *x64Asm) evexVmovupdStoreSIB(rBase, rIdx, zs uint8) {
	a.evex(vexMap0F, 1, 0, evexLL512, vexPP66, zs, rIdx, rBase, 0, 0)
	a.emit(0x11, modrm(0, zs, 4), (3<<6)|((rIdx&7)<<3)|(rBase&7))
}
func (a *x64Asm) evexVpbroadcastqGPR(zd, rs uint8) {
	a.evexRR(vexMap0F38, 1, 0, evexLL512, vexPP66, zd, rs, 0, 0)
	a.emit(0x7C, modrm(3, zd, rs))
}
func (a *x64Asm) evexVpaddq(zd, zn, zm, k uint8) {
	a.evexRR(vexMap0F, 1, zn, evexLL512, vexPP66, zd, zm, 0, k)
	a.emit(0xD4, modrm(3, zd, zm))
}
func (a *x64Asm) evexVpsubq(zd, zn, zm uint8) {
	a.evexRR(vexMap0F, 1, zn, evexLL512, vexPP66, zd, zm, 0, 0)
	a.emit(0xFB, modrm(3, zd, zm))
}
func (a *x64Asm) evexVpmullq(zd, zn, zm uint8) {
	a.evexRR(vexMap0F38, 1, zn, evexLL512, vexPP66, zd, zm, 0, 0)
	a.emit(0x40, modrm(3, zd, zm))
}
func (a *x64Asm) evexVpminsq(zd, zn, zm, k uint8) {
	a.evexRR(vexMap0F38, 1, zn, evexLL512, vexPP66, zd, zm, 0, k)
	a.emit(0x39, modrm(3, zd, zm))
}
func (a *x64Asm) evexVpmaxsq(zd, zn, zm, k uint8) {
	a.evexRR(vexMap0F38, 1, zn, evexLL512, vexPP66, zd, zm, 0, k)
	a.emit(0x3D, modrm(3, zd, zm))
}
func (a *x64Asm) evexVpandq(zd, zn, zm uint8) {
	a.evexRR(vexMap0F, 1, zn, evexLL512, vexPP66, zd, zm, 0, 0)
	a.emit(0xDB, modrm(3, zd, zm))
}
func (a *x64Asm) evexVporq(zd, zn, zm uint8) {
	a.evexRR(vexMap0F, 1, zn, evexLL512, vexPP66, zd, zm, 0, 0)
	a.emit(0xEB, modrm(3, zd, zm))
}
func (a *x64Asm) evexVpxorq(zd, zn, zm uint8) {
	a.evexRR(vexMap0F, 1, zn, evexLL512, vexPP66, zd, zm, 0, 0)
	a.emit(0xEF, modrm(3, zd, zm))
}
func (a *x64Asm) evexVpsllqImm(zd, zm, imm uint8) {
	a.evexRR(vexMap0F, 1, zd, evexLL512, vexPP66, 0, zm, 0, 0)
	a.emit(0x73, modrm(3, 6, zm), imm&63)
}
func (a *x64Asm) evexVpsrlqImm(zd, zm, imm uint8) {
	a.evexRR(vexMap0F, 1, zd, evexLL512, vexPP66, 0, zm, 0, 0)
	a.emit(0x73, modrm(3, 2, zm), imm&63)
}
func (a *x64Asm) evexVpcmpq(kd, zn, zm, imm uint8) {
	a.evexRR(vexMap0F3A, 1, zn, evexLL512, vexPP66, kd, zm, 0, 0)
	a.emit(0x1F, modrm(3, kd, zm), imm&7)
}
func (a *x64Asm) evexVpblendmq(zd, zn, zm, k uint8) {
	a.evexRR(vexMap0F38, 1, zn, evexLL512, vexPP66, zd, zm, 0, k)
	a.emit(0x66, modrm(3, zd, zm))
}
func (a *x64Asm) evexVaddpd(zd, zn, zm, k uint8) {
	a.evexRR(vexMap0F, 1, zn, evexLL512, vexPP66, zd, zm, 0, k)
	a.emit(0x58, modrm(3, zd, zm))
}
func (a *x64Asm) evexVsubpd(zd, zn, zm uint8) {
	a.evexRR(vexMap0F, 1, zn, evexLL512, vexPP66, zd, zm, 0, 0)
	a.emit(0x5C, modrm(3, zd, zm))
}
func (a *x64Asm) evexVmulpd(zd, zn, zm uint8) {
	a.evexRR(vexMap0F, 1, zn, evexLL512, vexPP66, zd, zm, 0, 0)
	a.emit(0x59, modrm(3, zd, zm))
}
func (a *x64Asm) evexVdivpd(zd, zn, zm uint8) {
	a.evexRR(vexMap0F, 1, zn, evexLL512, vexPP66, zd, zm, 0, 0)
	a.emit(0x5E, modrm(3, zd, zm))
}
func (a *x64Asm) evexVfmadd231pd(zd, zn, zm uint8) {
	a.evexRR(vexMap0F38, 1, zn, evexLL512, vexPP66, zd, zm, 0, 0)
	a.emit(0xB8, modrm(3, zd, zm))
}
func (a *x64Asm) evexVfmsub231pd(zd, zn, zm uint8) {
	a.evexRR(vexMap0F38, 1, zn, evexLL512, vexPP66, zd, zm, 0, 0)
	a.emit(0xBA, modrm(3, zd, zm))
}
func (a *x64Asm) evexVcmppd(kd, zn, zm, pred uint8) {
	a.evexRR(vexMap0F, 1, zn, evexLL512, vexPP66, kd, zm, 0, 0)
	a.emit(0xC2, modrm(3, kd, zm), pred)
}
func (a *x64Asm) evexVpcompressdStoreSIB4(rBase, rIdx, ys, k uint8) {
	a.evex(vexMap0F38, 0, 0, evexLL256, vexPP66, ys, rIdx, rBase, 0, k)
	a.emit(0x8B, modrm(0, ys, 4), (2<<6)|((rIdx&7)<<3)|(rBase&7))
}
func (a *x64Asm) evexVextracti64x4(yd, zs, imm uint8) {
	a.evexRR(vexMap0F3A, 1, 0, evexLL512, vexPP66, zs, yd, 0, 0)
	a.emit(0x3B, modrm(3, zs, yd), imm&1)
}
func (a *x64Asm) evexVextractf64x4(yd, zs, imm uint8) {
	a.evexRR(vexMap0F3A, 1, 0, evexLL512, vexPP66, zs, yd, 0, 0)
	a.emit(0x1B, modrm(3, zs, yd), imm&1)
}
func (a *x64Asm) evexVpaddd256(yd, yn, ym uint8) {
	a.evexRR(vexMap0F, 0, yn, evexLL256, vexPP66, yd, ym, 0, 0)
	a.emit(0xFE, modrm(3, yd, ym))
}
func (a *x64Asm) evexVmovdqu32Load256Disp(yd, rBase uint8) {
	a.evex(vexMap0F, 0, 0, evexLL256, vexPPF3, yd, 0, rBase, 0, 0)
	a.emit(0x6F, modrm(2, yd, rBase))
	a.emitU32(0)
}

// VEX3 opmask helpers (k0..k7).
func (a *x64Asm) kandw(kd, kn, km uint8) {
	a.vex3(vexMap0F, 0, kn, 1, vexPPNone, kd, 0, km)
	a.emit(0x41, modrm(3, kd, km))
}
func (a *x64Asm) korw(kd, kn, km uint8) {
	a.vex3(vexMap0F, 0, kn, 1, vexPPNone, kd, 0, km)
	a.emit(0x45, modrm(3, kd, km))
}
func (a *x64Asm) knotw(kd, km uint8) {
	a.vex3(vexMap0F, 0, 0, 0, vexPPNone, kd, 0, km)
	a.emit(0x44, modrm(3, kd, km))
}
func (a *x64Asm) kortestw(kn, km uint8) {
	a.vex3(vexMap0F, 0, 0, 0, vexPPNone, kn, 0, km)
	a.emit(0x98, modrm(3, kn, km))
}
func (a *x64Asm) kmovwToGPR(rd, km uint8) {
	a.vex3(vexMap0F, 0, 0, 0, vexPPNone, rd, 0, km)
	a.emit(0x93, modrm(3, rd, km))
}
func (a *x64Asm) kmovwFromGPR(kd, rs uint8) {
	a.vex3(vexMap0F, 0, 0, 0, vexPPNone, kd, 0, rs)
	a.emit(0x92, modrm(3, kd, rs))
}

func avx512CmpImm(op Op) uint8 {
	switch op {
	case OpEq:
		return 0
	case OpLt:
		return 1
	case OpLe:
		return 2
	case OpNe:
		return 4
	case OpGe:
		return 5
	case OpGt:
		return 6
	}
	return 0
}

func isAVX512BoolOp(op Op) bool {
	switch op {
	case OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpF64Eq, OpF64Ne, OpF64Lt, OpF64Le, OpF64Gt, OpF64Ge, OpAnd, OpOr, OpNot:
		return true
	}
	return false
}

func isAVX512IntOp(nodes []Node, n Node) bool {
	switch n.Op {
	case OpColRef, OpConstI64, OpParamI64, OpNeg, OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor,
		OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpAnd, OpOr, OpNot:
		return true
	case OpShl:
		return n.B >= 0 && int(n.B) < len(nodes) && nodes[n.B].Op == OpConstI64
	}
	return false
}

func isAVX512F64Op(n Node) bool {
	switch n.Op {
	case OpF64ColRef, OpF64Const, OpParamF64, OpF64Add, OpF64Sub, OpF64Mul, OpF64Div,
		OpF64Eq, OpF64Ne, OpF64Lt, OpF64Le, OpF64Gt, OpF64Ge, OpAnd, OpOr, OpNot:
		return true
	}
	return false
}

// EligibleForAMD64AVX512 reports whether vp can execute on the 8-wide 512-bit
// EVEX AVX-512 fast path (ZMM0..ZMM31, k1..k7).
func (vp *VerifiedProgram) EligibleForAMD64AVX512() bool {
	if vp == nil {
		return false
	}
	p := &vp.Program
	switch p.Sink {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterIndices, SinkProjectI64, SinkSumF64, SinkProjectF64:
	default:
		return false
	}
	if len(p.Nodes) > 24 {
		return false
	}
	kUsed := 0
	for _, n := range p.Nodes {
		if vp.UsesF64 {
			if !isAVX512F64Op(n) {
				return false
			}
			if p.Sink == SinkSumF64 && p.FloatMode != FloatFast {
				return false // strict sequential F64 sum uses scalar/AVX2 path
			}
		} else {
			if !isAVX512IntOp(p.Nodes, n) {
				return false
			}
		}
		if isAVX512BoolOp(n.Op) {
			kUsed++
			if kUsed > 6 {
				return false
			}
		}
	}
	if p.Sink == SinkProjectI64 || p.Sink == SinkProjectF64 {
		if p.FilterNode >= 0 {
			return false
		}
	}
	return true
}

// EmitAMD64AVX512 compiles an eligible NOT-NULL VerifiedProgram into a verified
// 8-wide 512-bit EVEX AVX-512 loop (ZMM0..ZMM31, k1..k7, native VPMULLQ,
// VPMINSQ/VPMAXSQ, VPCOMPRESSD, KORTESTW late materialization) with a 1-row
// scalar tail and mandatory VZEROUPPER before RET.
func (vp *VerifiedProgram) EmitAMD64AVX512() ([]byte, error) {
	if !vp.EligibleForAMD64AVX512() {
		return nil, fmt.Errorf("%w: program not eligible for EVEX AVX-512", ErrUnsupported)
	}
	p := &vp.Program
	nodes := p.Nodes
	var a x64Asm

	const (
		rCnt uint8 = x64RAX
		rSum uint8 = x64R10
		// Keep accumulators and scratch in ZMM12..ZMM15 so VEX3 horizontal reductions can address them.
		zMin uint8 = 12
		zMax uint8 = 13
		zSum uint8 = 14
		zScr uint8 = 15
		kTmp uint8 = 7
	)
	isF64 := vp.UsesF64
	isMM := p.Sink == SinkMinMaxSumCount
	isSum := p.Sink == SinkSumI64 || isMM || p.Sink == SinkSumF64
	isFI := p.Sink == SinkFilterIndices
	isProj := p.Sink == SinkProjectI64 || p.Sink == SinkProjectF64

	// Assign each non-bool node to ZMM0..ZMM11, ZMM16..ZMM29 (26 regs) and each bool node to k1..k6.
	zNodePool := [26]uint8{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
		16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
	}
	zSlot := make([]int, len(nodes))
	kSlot := make([]int, len(nodes))
	for i := range nodes {
		zSlot[i] = -1
		kSlot[i] = -1
	}
	nextZ := 0
	nextK := uint8(1)
	for i, n := range nodes {
		if isAVX512BoolOp(n.Op) {
			kSlot[i] = int(nextK)
			nextK++
		} else {
			zSlot[i] = int(zNodePool[nextZ])
			nextZ++
		}
	}
	yRowIdx := uint8(30)
	yEight := uint8(31)

	// Hoist up to 3 active column base pointers into callee-saved RBX, R12, R15.
	var colReg [MaxCols]int8
	for c := range colReg {
		colReg[c] = -1
	}
	basePool := [...]uint8{x64RBX, x64R12, x64R15}
	baseUsed := 0
	for _, n := range nodes {
		if (n.Op == OpColRef || n.Op == OpF64ColRef) && colReg[n.Col] < 0 && baseUsed < len(basePool) {
			colReg[n.Col] = int8(basePool[baseUsed])
			baseUsed++
		}
	}
	hoistOut := (isFI || isProj) && baseUsed < len(basePool)
	outReg := uint8(x64R9)
	if hoistOut {
		outReg = basePool[baseUsed]
		baseUsed++
	}

	predNodes, payloadNodes, _, useLateMat := splitSIMDPredicatePhases(p)

	var fmaSkip []bool
	var fmaMulOf []int
	if isF64 && p.FloatMode == FloatFast {
		sinkRefs := []int{p.FilterNode, p.ValueNode}
		fmaSkip, fmaMulOf = detectAVX2F64FMA(p, sinkRefs)
	}

	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)

	a.loadDisp32(rCnt, x64RDI, offOutCount)
	if p.Sink == SinkSumI64 || isMM {
		a.loadDisp32(rSum, x64RDI, offOutSum)
	}
	a.xorRR(x64RSI, x64RSI)

	// Skip 8-wide loop when RowCount < 8.
	a.movImm64(x64R9, 8)
	a.cmpRR(x64R8, x64R9)
	skipVec := a.jccRel32(x64CondL)

	// Hoist column pointers & outputs.
	for c := range p.NumCols {
		if colReg[c] >= 0 {
			off := uint32(offCols)
			if isF64 {
				off = offF64Cols
			}
			a.loadDisp32(uint8(colReg[c]), x64RDI, off+uint32(c)*8)
		}
	}
	if hoistOut {
		switch p.Sink {
		case SinkFilterIndices:
			a.loadDisp32(outReg, x64RDI, offOutIndices)
		case SinkProjectI64:
			a.loadDisp32(outReg, x64RDI, offOutI64Ptr)
		case SinkProjectF64:
			a.loadDisp32(outReg, x64RDI, offOutF64Ptr)
		}
	}

	// Pre-broadcast constants and params directly from GPR into ZMM.
	for i, n := range nodes {
		if zSlot[i] < 0 {
			continue
		}
		zd := uint8(zSlot[i])
		switch n.Op {
		case OpConstI64, OpF64Const:
			a.movImm64(x64RCX, n.Imm)
			a.evexVpbroadcastqGPR(zd, x64RCX)
		case OpParamI64, OpParamF64:
			a.loadDisp32(x64RCX, x64RDI, uint32(offParams+int(n.Imm)*8))
			a.evexVpbroadcastqGPR(zd, x64RCX)
		}
	}
	if isSum {
		if isF64 {
			a.evexVpxorq(zSum, zSum, zSum)
		} else {
			a.evexVpxorq(zSum, zSum, zSum)
		}
	}
	if isMM {
		a.movImm64(x64RCX, math.MaxInt64)
		a.evexVpbroadcastqGPR(zMin, x64RCX)
		a.movImm64(x64RCX, math.MinInt64)
		a.evexVpbroadcastqGPR(zMax, x64RCX)
	}
	if isFI {
		a.loadDisp32(x64R9, x64RDI, offSpill)
		for lane := range 4 {
			a.loadDisp32(x64RCX, x64RDI, offRowBase)
			a.addImm8(x64RCX, uint8(lane*2))
			a.movRR(x64RDX, x64RCX)
			a.addImm8(x64RDX, 1)
			a.shlImm(x64RDX, 32)
			a.shlImm(x64RCX, 32)
			a.shrImm(x64RCX, 32)
			a.orRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, uint32(lane*8))
		}
		a.evexVmovdqu32Load256Disp(yRowIdx, x64R9)
		a.movImm64(x64RCX, int64((uint64(8)<<32)|8))
		for lane := range 4 {
			a.storeDisp32(x64R9, x64RCX, uint32(lane*8))
		}
		a.evexVmovdqu32Load256Disp(yEight, x64R9)
	}

	emitNode := func(i int) {
		if fmaSkip != nil && fmaSkip[i] {
			return
		}
		n := nodes[i]
		switch n.Op {
		case OpConstI64, OpParamI64, OpF64Const, OpParamF64:
			return
		case OpColRef:
			zd := uint8(zSlot[i])
			if colReg[n.Col] >= 0 {
				a.evexVmovdqu64LoadSIB(zd, uint8(colReg[n.Col]), x64RSI)
			} else {
				a.loadDisp32(x64R9, x64RDI, offCols+uint32(n.Col)*8)
				a.evexVmovdqu64LoadSIB(zd, x64R9, x64RSI)
			}
		case OpF64ColRef:
			zd := uint8(zSlot[i])
			if colReg[n.Col] >= 0 {
				a.evexVmovupdLoadSIB(zd, uint8(colReg[n.Col]), x64RSI)
			} else {
				a.loadDisp32(x64R9, x64RDI, offF64Cols+uint32(n.Col)*8)
				a.evexVmovupdLoadSIB(zd, x64R9, x64RSI)
			}
		case OpNeg:
			zd := uint8(zSlot[i])
			a.evexVpxorq(zScr, zScr, zScr)
			a.evexVpsubq(zd, zScr, uint8(zSlot[n.A]))
		case OpAdd:
			a.evexVpaddq(uint8(zSlot[i]), uint8(zSlot[n.A]), uint8(zSlot[n.B]), 0)
		case OpSub:
			a.evexVpsubq(uint8(zSlot[i]), uint8(zSlot[n.A]), uint8(zSlot[n.B]))
		case OpMul:
			a.evexVpmullq(uint8(zSlot[i]), uint8(zSlot[n.A]), uint8(zSlot[n.B]))
		case OpBitAnd:
			a.evexVpandq(uint8(zSlot[i]), uint8(zSlot[n.A]), uint8(zSlot[n.B]))
		case OpBitOr:
			a.evexVporq(uint8(zSlot[i]), uint8(zSlot[n.A]), uint8(zSlot[n.B]))
		case OpBitXor:
			a.evexVpxorq(uint8(zSlot[i]), uint8(zSlot[n.A]), uint8(zSlot[n.B]))
		case OpShl:
			a.evexVpsllqImm(uint8(zSlot[i]), uint8(zSlot[n.A]), uint8(nodes[n.B].Imm)&63)
		case OpEq, OpNe, OpLt, OpLe, OpGt, OpGe:
			a.evexVpcmpq(uint8(kSlot[i]), uint8(zSlot[n.A]), uint8(zSlot[n.B]), avx512CmpImm(n.Op))
		case OpAnd:
			a.kandw(uint8(kSlot[i]), uint8(kSlot[n.A]), uint8(kSlot[n.B]))
		case OpOr:
			a.korw(uint8(kSlot[i]), uint8(kSlot[n.A]), uint8(kSlot[n.B]))
		case OpNot:
			// Mask inverted 16-bit opmask to low 8 lanes so POPCNT/KORTESTW never see upper bits 8..15.
			a.kmovwToGPR(x64RCX, uint8(kSlot[n.A]))
			a.movImm64(x64RDX, 0xFF)
			a.xorRR(x64RCX, x64RDX)
			a.kmovwFromGPR(uint8(kSlot[i]), x64RCX)
		case OpF64Add:
			if fmaMulOf != nil && fmaMulOf[i] >= 0 {
				mulIdx := fmaMulOf[i]
				mulN := nodes[mulIdx]
				cIdx := int(n.B)
				if int(n.B) == mulIdx {
					cIdx = int(n.A)
				}
				zd, zc := uint8(zSlot[i]), uint8(zSlot[cIdx])
				a.evexVporq(zd, zc, zc)
				a.evexVfmadd231pd(zd, uint8(zSlot[mulN.A]), uint8(zSlot[mulN.B]))
			} else {
				a.evexVaddpd(uint8(zSlot[i]), uint8(zSlot[n.A]), uint8(zSlot[n.B]), 0)
			}
		case OpF64Sub:
			if fmaMulOf != nil && fmaMulOf[i] >= 0 {
				mulIdx := fmaMulOf[i]
				mulN := nodes[mulIdx]
				zd, zc := uint8(zSlot[i]), uint8(zSlot[n.B])
				a.evexVporq(zd, zc, zc)
				a.evexVfmsub231pd(zd, uint8(zSlot[mulN.A]), uint8(zSlot[mulN.B]))
			} else {
				a.evexVsubpd(uint8(zSlot[i]), uint8(zSlot[n.A]), uint8(zSlot[n.B]))
			}
		case OpF64Mul:
			a.evexVmulpd(uint8(zSlot[i]), uint8(zSlot[n.A]), uint8(zSlot[n.B]))
		case OpF64Div:
			a.evexVdivpd(uint8(zSlot[i]), uint8(zSlot[n.A]), uint8(zSlot[n.B]))
		case OpF64Eq, OpF64Ne, OpF64Lt, OpF64Le, OpF64Gt, OpF64Ge:
			a.evexVcmppd(uint8(kSlot[i]), uint8(zSlot[n.A]), uint8(zSlot[n.B]), x64F64CmpPred(n.Op))
		}
	}

	vec8Head := len(a.b)
	skipLate := -1
	if useLateMat {
		for _, i := range predNodes {
			emitNode(i)
		}
		kf := uint8(kSlot[p.FilterNode])
		a.kortestw(kf, kf)
		skipLate = a.jccRel32(x64CondE)
		for _, i := range payloadNodes {
			emitNode(i)
		}
	} else {
		for i := range nodes {
			emitNode(i)
		}
	}

	switch p.Sink {
	case SinkCount:
		if p.FilterNode >= 0 {
			kf := uint8(kSlot[p.FilterNode])
			a.kmovwToGPR(x64RDX, kf)
			a.popcnt(x64R11, x64RDX)
			a.addRR(rCnt, x64R11)
		} else {
			a.addImm8(rCnt, 8)
		}
	case SinkSumI64:
		zv := uint8(zSlot[p.ValueNode])
		if p.FilterNode >= 0 {
			kf := uint8(kSlot[p.FilterNode])
			a.kmovwToGPR(x64RDX, kf)
			a.popcnt(x64R11, x64RDX)
			a.addRR(rCnt, x64R11)
			a.evexVpaddq(zSum, zSum, zv, kf)
		} else {
			a.addImm8(rCnt, 8)
			a.evexVpaddq(zSum, zSum, zv, 0)
		}
	case SinkMinMaxSumCount:
		zv := uint8(zSlot[p.ValueNode])
		if p.FilterNode >= 0 {
			kf := uint8(kSlot[p.FilterNode])
			a.kmovwToGPR(x64RDX, kf)
			a.popcnt(x64R11, x64RDX)
			a.addRR(rCnt, x64R11)
			a.evexVpaddq(zSum, zSum, zv, kf)
			a.evexVpminsq(zMin, zMin, zv, kf)
			a.evexVpmaxsq(zMax, zMax, zv, kf)
		} else {
			a.addImm8(rCnt, 8)
			a.evexVpaddq(zSum, zSum, zv, 0)
			a.evexVpminsq(zMin, zMin, zv, 0)
			a.evexVpmaxsq(zMax, zMax, zv, 0)
		}
	case SinkSumF64:
		zv := uint8(zSlot[p.ValueNode])
		if p.FilterNode >= 0 {
			kf := uint8(kSlot[p.FilterNode])
			a.kmovwToGPR(x64RDX, kf)
			a.popcnt(x64R11, x64RDX)
			a.addRR(rCnt, x64R11)
			a.evexVaddpd(zSum, zSum, zv, kf)
		} else {
			a.addImm8(rCnt, 8)
			a.evexVaddpd(zSum, zSum, zv, 0)
		}
	case SinkProjectI64:
		zv := uint8(zSlot[p.ValueNode])
		oReg := outReg
		if !hoistOut {
			a.loadDisp32(x64R9, x64RDI, offOutI64Ptr)
			oReg = x64R9
		}
		a.evexVmovdqu64StoreSIB(oReg, x64RSI, zv)
		a.addImm8(rCnt, 8)
	case SinkProjectF64:
		zv := uint8(zSlot[p.ValueNode])
		oReg := outReg
		if !hoistOut {
			a.loadDisp32(x64R9, x64RDI, offOutF64Ptr)
			oReg = x64R9
		}
		a.evexVmovupdStoreSIB(oReg, x64RSI, zv)
		a.addImm8(rCnt, 8)
	case SinkFilterIndices:
		oReg := outReg
		if !hoistOut {
			a.loadDisp32(x64R9, x64RDI, offOutIndices)
			oReg = x64R9
		}
		if p.FilterNode >= 0 {
			kf := uint8(kSlot[p.FilterNode])
			a.kortestw(kf, kf)
			skipFI := a.jccRel32(x64CondE)
			a.evexVpcompressdStoreSIB4(oReg, rCnt, yRowIdx, kf)
			a.kmovwToGPR(x64RDX, kf)
			a.popcnt(x64R11, x64RDX)
			a.addRR(rCnt, x64R11)
			a.patchRel32(skipFI, len(a.b))
		} else {
			a.movImm64(x64RCX, 0xFF)
			a.kmovwFromGPR(kTmp, x64RCX)
			a.evexVpcompressdStoreSIB4(oReg, rCnt, yRowIdx, kTmp)
			a.addImm8(rCnt, 8)
		}
		a.evexVpaddd256(yRowIdx, yRowIdx, yEight)
	}
	if skipLate >= 0 {
		a.patchRel32(skipLate, len(a.b))
	}

	// Verified 8-row loop advance: ADD RSI, 8; MOV R9, RSI; ADD R9, 7; CMP R9, R8; JL vec8Head
	a.addImm8(x64RSI, 8)
	a.movRR(x64R9, x64RSI)
	a.addImm8(x64R9, 7)
	a.cmpRR(x64R9, x64R8)
	backVec := a.jccRel32(x64CondL)
	a.patchRel32(backVec, vec8Head)

	// Horizontal reduce 8x64-bit lanes of zSum (ZMM -> YMM -> XMM -> GPR).
	if p.Sink == SinkSumI64 || isMM {
		a.evexVextracti64x4(zScr, zSum, 1)
		a.vpaddq(zSum, zSum, zScr)
		a.vextracti128(zScr, zSum, 1)
		a.vpaddq(zSum, zSum, zScr)
		a.vpunpckhqdq128(zScr, zSum, zSum)
		a.vpaddq(zSum, zSum, zScr)
		a.vmovqToGPR(x64RCX, zSum)
		a.addRR(rSum, x64RCX)
	}
	if p.Sink == SinkSumF64 {
		a.evexVextractf64x4(zScr, zSum, 1)
		a.vaddpd(zSum, zSum, zScr)
		a.vextractf128(zScr, zSum, 1)
		a.vaddpd(zSum, zSum, zScr)
		a.vpunpckhqdq128(zScr, zSum, zSum)
		a.vaddsd(zSum, zSum, zScr)
		a.loadDisp32(x64RCX, x64RDI, offOutSum)
		a.vmovqFromGPR(zScr, x64RCX)
		a.vaddsd(zScr, zScr, zSum)
		a.vmovqToGPR(x64RCX, zScr)
		a.storeDisp32(x64RDI, x64RCX, offOutSum)
	}
	if isMM {
		a.loadDisp32(x64RCX, x64RDI, offOutCount)
		a.cmpRR(rCnt, x64RCX)
		noVecMatch := a.jccRel32(x64CondE)

		reduceMM8 := func(srcZ, dst, tmp uint8, isMax bool) {
			cond := x64CondL
			if isMax {
				cond = x64CondG
			}
			// Fold high 4 lanes into low 4 lanes via VPMINSQ/VPMAXSQ.
			a.evexVextracti64x4(zScr, srcZ, 1)
			if isMax {
				a.evexVpmaxsq(srcZ, srcZ, zScr, 0)
			} else {
				a.evexVpminsq(srcZ, srcZ, zScr, 0)
			}
			a.vmovqToGPR(dst, srcZ)
			a.vpunpckhqdq128(zScr, srcZ, srcZ)
			a.vmovqToGPR(tmp, zScr)
			a.cmpRR(tmp, dst)
			a.cmovCC(cond, dst, tmp)
			a.vextracti128(zScr, srcZ, 1)
			a.vmovqToGPR(tmp, zScr)
			a.cmpRR(tmp, dst)
			a.cmovCC(cond, dst, tmp)
			a.vpunpckhqdq128(zScr, zScr, zScr)
			a.vmovqToGPR(tmp, zScr)
			a.cmpRR(tmp, dst)
			a.cmovCC(cond, dst, tmp)
		}
		reduceMM8(zMin, x64R11, x64RCX, false)
		reduceMM8(zMax, x64RDX, x64RCX, true)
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

	// Commit vector accumulators before 1-row scalar tail.
	a.storeDisp32(x64RDI, rCnt, offOutCount)
	if p.Sink == SinkSumI64 || isMM {
		a.storeDisp32(x64RDI, rSum, offOutSum)
	}

	// 1-row scalar tail loop for RowCount % 8 != 0.
	a.cmpRR(x64RSI, x64R8)
	skipTail := a.jccRel32(x64CondGE)
	tailHead := len(a.b)
	if isF64 {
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
	} else {
		a.loadDisp32(x64R9, x64RDI, offSpill)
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
			case OpMul:
				a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
				a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
				a.imulRR(x64RCX, x64RDX)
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
				a.movImm64(x64RDX, 1)
				a.xorRR(x64RCX, x64RDX)
				a.storeDisp32(x64R9, x64RCX, off)
			case OpEq, OpNe, OpLt, OpLe, OpGt, OpGe:
				a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
				a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
				a.cmpRR(x64RCX, x64RDX)
				a.setCC(x64CondForCmp(n.Op), x64RCX)
				a.storeDisp32(x64R9, x64RCX, off)
			}
		}
		skipT := -1
		if p.FilterNode >= 0 {
			a.loadDisp32(x64RCX, x64R9, uint32(p.FilterNode)*8)
			a.testRR(x64RCX, x64RCX)
			skipT = a.jccRel32(x64CondE)
		}
		switch p.Sink {
		case SinkCount:
			a.emitIncOutCount()
		case SinkSumI64:
			a.loadDisp32(x64RDX, x64R9, uint32(p.ValueNode)*8)
			a.loadDisp32(x64RCX, x64RDI, offOutSum)
			a.addRR(x64RCX, x64RDX)
			a.storeDisp32(x64RDI, x64RCX, offOutSum)
			a.emitIncOutCount()
		case SinkMinMaxSumCount:
			a.loadDisp32(x64RDX, x64R9, uint32(p.ValueNode)*8)
			a.loadDisp32(x64RCX, x64RDI, offOutSum)
			a.addRR(x64RCX, x64RDX)
			a.storeDisp32(x64RDI, x64RCX, offOutSum)
			a.loadDisp32(x64RCX, x64RDI, offHasMin)
			a.testRR(x64RCX, x64RCX)
			hasI := a.jccRel32(x64CondNE)
			a.storeDisp32(x64RDI, x64RDX, offOutMin)
			a.storeDisp32(x64RDI, x64RDX, offOutMax)
			a.movImm64(x64RCX, 1)
			a.storeDisp32(x64RDI, x64RCX, offHasMin)
			doneT := a.jmpRel32()
			a.patchRel32(hasI, len(a.b))
			a.loadDisp32(x64RCX, x64RDI, offOutMin)
			a.cmpRR(x64RDX, x64RCX)
			a.cmovCC(x64CondL, x64RCX, x64RDX)
			a.storeDisp32(x64RDI, x64RCX, offOutMin)
			a.loadDisp32(x64RCX, x64RDI, offOutMax)
			a.cmpRR(x64RDX, x64RCX)
			a.cmovCC(x64CondG, x64RCX, x64RDX)
			a.storeDisp32(x64RDI, x64RCX, offOutMax)
			a.patchRel32(doneT, len(a.b))
			a.emitIncOutCount()
		case SinkProjectI64:
			a.loadDisp32(x64RDX, x64R9, uint32(p.ValueNode)*8)
			a.movRR(x64R11, x64R9)
			a.loadDisp32(x64R9, x64RDI, offOutI64Ptr)
			a.storeIdx8(x64R9, x64RSI, x64RDX)
			a.movRR(x64R9, x64R11)
			a.emitIncOutCount()
		case SinkFilterIndices:
			a.loadDisp32(rCnt, x64RDI, offOutCount)
			a.movRR(x64R11, x64R9)
			a.loadDisp32(x64R9, x64RDI, offOutIndices)
			a.loadDisp32(x64RCX, x64RDI, offRowBase)
			a.addRR(x64RCX, x64RSI)
			a.storeWIdx4(x64R9, rCnt, x64RCX)
			a.movRR(x64R9, x64R11)
			a.addImm1(rCnt)
			a.storeDisp32(x64RDI, rCnt, offOutCount)
		}
		if skipT >= 0 {
			a.patchRel32(skipT, len(a.b))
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

	return a.finalize(VerifyAMD64Code, "amd64-avx512")
}
