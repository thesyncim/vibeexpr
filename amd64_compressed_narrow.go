package exprjit

import (
	"fmt"
	"math"
)

// VEX3 narrow 32-bit AVX2 helpers for zero-spill 8-row/iter compressed scans.
func (a *x64Asm) vpmovzxwd(yd, xm uint8) {
	a.vex3(vexMap0F38, 0, 0, 1, vexPP66, yd, 0, xm)
	a.emit(0x33, modrm(3, yd, xm))
}
func (a *x64Asm) vpmovzxbd(yd, xm uint8) {
	a.vex3(vexMap0F38, 0, 0, 1, vexPP66, yd, 0, xm)
	a.emit(0x31, modrm(3, yd, xm))
}
func (a *x64Asm) vpmovzxwdLoadSIB2(yd, rBase, rIdx uint8) {
	// VPMOVZXWD ymm, [rBase + rIdx*2] (loads 8x uint16 = 16 bytes, zero-extends to 8x uint32)
	a.vex3(vexMap0F38, 0, 0, 1, vexPP66, yd, rIdx, rBase)
	a.emit(0x33, modrm(0, yd, 4), (1<<6)|((rIdx&7)<<3)|(rBase&7))
}
func (a *x64Asm) vpmovzxbdLoadSIB1(yd, rBase, rIdx uint8) {
	// VPMOVZXBD ymm, [rBase + rIdx*1] (loads 8x uint8 = 8 bytes, zero-extends to 8x uint32)
	a.vex3(vexMap0F38, 0, 0, 1, vexPP66, yd, rIdx, rBase)
	a.emit(0x31, modrm(0, yd, 4), (0<<6)|((rIdx&7)<<3)|(rBase&7))
}
func (a *x64Asm) vpminsd(yd, yn, ym uint8) {
	a.vex3(vexMap0F38, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x39, modrm(3, yd, ym))
}
func (a *x64Asm) vpmaxsd(yd, yn, ym uint8) {
	a.vex3(vexMap0F38, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x3D, modrm(3, yd, ym))
}

// EmitAMD64CompressedAVX2NoNull compiles a NOT-NULL compressed-column program
// into an 8-row/iter narrow 32-bit AVX2 loop (YMM0..YMM15, zero spills, hoisted
// RBX/R12/R15 column pointers, VPMOVZXWD/VPMOVZXBD, VPMOVSXDQ+VPADDQ) when
// interval analysis proves zero signed 32-bit overflow. Falls back cleanly to
// EmitAMD64CompressedAVX2 otherwise.
func (vp *VerifiedProgram) EmitAMD64CompressedAVX2NoNull() ([]byte, error) {
	if vp == nil {
		return nil, ErrInvalidIR
	}
	p := &vp.Program
	if !canUseNarrow32Compressed(p) || p.Sink == SinkFilterIndices {
		return vp.EmitAMD64CompressedAVX2()
	}
	nodes := p.Nodes
	if len(nodes) > 10 {
		return vp.EmitAMD64CompressedAVX2()
	}
	// Reserve YMM10=yOne, YMM11=yZero, YMM12=yMin, YMM13=yMax, YMM14=ySum, YMM15=yScr, YMM9=yCnt, YMM8=yTmp.
	const (
		yTmp  uint8 = 8
		yCnt  uint8 = 9
		yOne  uint8 = 10
		yZero uint8 = 11
		yMin  uint8 = 12
		yMax  uint8 = 13
		ySum  uint8 = 14
		yScr  uint8 = 15
	)
	if len(nodes) > 8 {
		return vp.EmitAMD64CompressedAVX2()
	}
	var colWidth [MaxCols]uint64
	var colReg [MaxCols]int8
	for c := range colReg {
		colReg[c] = -1
	}
	basePool := [3]uint8{x64RBX, x64R12, x64R15}
	baseUsed := 0
	for _, n := range nodes {
		if n.Op == OpColRefBitPacked || n.Op == OpColRefZigZagW {
			c := int(n.Col)
			colWidth[c] = n.Mask
			if colReg[c] < 0 && baseUsed < len(basePool) {
				colReg[c] = int8(basePool[baseUsed])
				baseUsed++
			}
		}
	}

	var a x64Asm
	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI)

	// Hoist up to 3 column pointers into callee-saved RBX, R12, R15.
	for c := range p.NumCols {
		if colReg[c] >= 0 {
			a.loadDisp32(uint8(colReg[c]), x64RDI, uint32(offCompressedCols)+uint32(c)*8)
		}
	}

	// Skip 8-row loop if RowCount < 8.
	a.movImm64(x64R9, 8)
	a.cmpRR(x64R8, x64R9)
	skipMain := a.jccRel32(x64CondL)

	// Init vector constants & accumulators.
	a.vpxor(yZero, yZero, yZero)
	a.movImm64(x64RCX, 1)
	a.vmovqFromGPR(yOne, x64RCX)
	a.vpbroadcastd(yOne, yOne, 1)
	a.vpxor(yCnt, yCnt, yCnt)
	a.vpxor(ySum, ySum, ySum)
	if p.Sink == SinkMinMaxSumCount {
		a.movImm64(x64RCX, math.MaxInt32)
		a.vmovqFromGPR(yMin, x64RCX)
		a.vpbroadcastd(yMin, yMin, 1)
		a.movImm64(x64RCX, math.MinInt32)
		a.vmovqFromGPR(yMax, x64RCX)
		a.vpbroadcastd(yMax, yMax, 1)
	}
	for i, n := range nodes {
		if n.Op == OpConstI64 {
			a.movImm64(x64RCX, int64(uint32(int32(n.Imm))))
			a.vmovqFromGPR(uint8(i), x64RCX)
			a.vpbroadcastd(uint8(i), uint8(i), 1)
		}
	}

	// Main 8-row/iter narrow 32-bit AVX2 loop (zero spills).
	mainHead := len(a.b)
	for i, n := range nodes {
		yd := uint8(i)
		switch n.Op {
		case OpConstI64:
			continue
		case OpColRefBitPacked, OpColRefZigZagW:
			base := uint8(x64R9)
			if colReg[n.Col] >= 0 {
				base = uint8(colReg[n.Col])
			} else {
				a.loadDisp32(x64R9, x64RDI, uint32(offCompressedCols)+uint32(n.Col)*8)
			}
			switch n.Mask {
			case 16:
				a.vpmovzxwdLoadSIB2(yd, base, x64RSI)
			case 8:
				a.vpmovzxbdLoadSIB1(yd, base, x64RSI)
			case 4:
				a.movRR(x64RCX, x64RSI)
				a.shrImm(x64RCX, 3) // (row / 8) * 4 = row / 2 bytes
				a.loadDWordIdx(x64RAX, base, x64RCX)
				a.movImm64(x64RCX, 0x0F0F0F0F)
				a.movRR(x64RDX, x64RAX)
				a.andRR(x64RDX, x64RCX)
				a.shrImm(x64RAX, 4)
				a.andRR(x64RAX, x64RCX)
				a.shlImm(x64RAX, 32)
				a.orRR(x64RDX, x64RAX)
				a.vmovqFromGPR(yd, x64RDX)
				a.vpmovzxbd(yd, yd)
			}
			if n.Op == OpColRefZigZagW {
				a.vpand(yScr, yd, yOne)
				a.vpsubd(yScr, yZero, yScr)
				a.vpsrldImm(yd, yd, 1)
				a.vpxor(yd, yd, yScr)
			}
		case OpNeg:
			a.vpsubd(yd, yZero, uint8(n.A))
		case OpAdd:
			a.vpaddd(yd, uint8(n.A), uint8(n.B))
		case OpSub:
			a.vpsubd(yd, uint8(n.A), uint8(n.B))
		case OpMul:
			a.vpmulld(yd, uint8(n.A), uint8(n.B))
		case OpBitAnd, OpAnd:
			a.vpand(yd, uint8(n.A), uint8(n.B))
		case OpBitOr, OpOr:
			a.vpor(yd, uint8(n.A), uint8(n.B))
		case OpBitXor:
			a.vpxor(yd, uint8(n.A), uint8(n.B))
		case OpNot:
			a.vpcmpeqd(yScr, yScr, yScr)
			a.vpxor(yd, uint8(n.A), yScr)
		case OpEq:
			a.vpcmpeqd(yd, uint8(n.A), uint8(n.B))
		case OpNe:
			a.vpcmpeqd(yd, uint8(n.A), uint8(n.B))
			a.vpcmpeqd(yScr, yScr, yScr)
			a.vpxor(yd, yd, yScr)
		case OpGt:
			a.vpcmpgtd(yd, uint8(n.A), uint8(n.B))
		case OpLt:
			a.vpcmpgtd(yd, uint8(n.B), uint8(n.A))
		case OpGe:
			a.vpcmpgtd(yd, uint8(n.B), uint8(n.A))
			a.vpcmpeqd(yScr, yScr, yScr)
			a.vpxor(yd, yd, yScr)
		case OpLe:
			a.vpcmpgtd(yd, uint8(n.A), uint8(n.B))
			a.vpcmpeqd(yScr, yScr, yScr)
			a.vpxor(yd, yd, yScr)
		}
	}

	switch p.Sink {
	case SinkCount:
		if p.FilterNode >= 0 {
			a.vpsubd(yCnt, yCnt, uint8(p.FilterNode))
		} else {
			a.vpaddd(yCnt, yCnt, yOne)
		}
	case SinkSumI64, SinkMinMaxSumCount:
		yv := uint8(p.ValueNode)
		if p.FilterNode >= 0 {
			yf := uint8(p.FilterNode)
			a.vpsubd(yCnt, yCnt, yf)
			a.vpand(yScr, yv, yf)
			if p.Sink == SinkMinMaxSumCount {
				// Update signed min/max: yTmp = yf ? yv : yMin.
				a.vpandn(yTmp, yf, yMin)
				a.vpor(yTmp, yTmp, yScr)
				a.vpminsd(yMin, yMin, yTmp)
				a.vpandn(yTmp, yf, yMax)
				a.vpor(yTmp, yTmp, yScr)
				a.vpmaxsd(yMax, yMax, yTmp)
			}
			// Widen masked 8x int32 -> 2x 4x int64 and accumulate into ySum.
			a.vpmovsxdq(yTmp, yScr)
			a.vpaddq(ySum, ySum, yTmp)
			a.vextracti128(yScr, yScr, 1)
			a.vpmovsxdq(yTmp, yScr)
			a.vpaddq(ySum, ySum, yTmp)
		} else {
			a.vpaddd(yCnt, yCnt, yOne)
			if p.Sink == SinkMinMaxSumCount {
				a.vpminsd(yMin, yMin, yv)
				a.vpmaxsd(yMax, yMax, yv)
			}
			a.vpmovsxdq(yTmp, yv)
			a.vpaddq(ySum, ySum, yTmp)
			a.vextracti128(yScr, yv, 1)
			a.vpmovsxdq(yTmp, yScr)
			a.vpaddq(ySum, ySum, yTmp)
		}
	}

	// Exact verifier-recognized 8-row loop advance: ADD RSI, 8; MOV R9, RSI; ADD R9, 7; CMP R9, R8; JL mainHead.
	a.addImm8(x64RSI, 8)
	a.movRR(x64R9, x64RSI)
	a.addImm8(x64R9, 7)
	a.cmpRR(x64R9, x64R8)
	backMain := a.jccRel32(x64CondL)
	a.patchRel32(backMain, mainHead)

	// Reduce 8x uint32 yCnt -> RDX via GPR (zero spill memory accesses).
	a.vextracti128(yScr, yCnt, 1)
	a.vpaddd(yCnt, yCnt, yScr)
	a.vmovqToGPR(x64RAX, yCnt)
	a.movRR(x64RDX, x64RAX)
	a.movImm64(x64R10, 0xFFFFFFFF)
	a.andRR(x64RDX, x64R10)
	a.shrImm(x64RAX, 32)
	a.addRR(x64RDX, x64RAX)
	a.vpunpckhqdq128(yScr, yCnt, yCnt)
	a.vmovqToGPR(x64RAX, yScr)
	a.movRR(x64RCX, x64RAX)
	a.andRR(x64RCX, x64R10)
	a.addRR(x64RDX, x64RCX)
	a.shrImm(x64RAX, 32)
	a.addRR(x64RDX, x64RAX)
	a.loadDisp32(x64RAX, x64RDI, offOutCount)
	a.addRR(x64RAX, x64RDX)
	a.storeDisp32(x64RDI, x64RAX, offOutCount)

	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		a.vextracti128(yScr, ySum, 1)
		a.vpaddq(ySum, ySum, yScr)
		a.vpunpckhqdq128(yScr, ySum, ySum)
		a.vpaddq(ySum, ySum, yScr)
		a.vmovqToGPR(x64RCX, ySum)
		a.loadDisp32(x64RAX, x64RDI, offOutSum)
		a.addRR(x64RAX, x64RCX)
		a.storeDisp32(x64RDI, x64RAX, offOutSum)
	}
	if p.Sink == SinkMinMaxSumCount {
		a.testRR(x64RDX, x64RDX)
		noHit := a.jccRel32(x64CondE)
		// Reduce yMin/yMax (8x int32 each) in vector regs down to 4 lanes, then GPR.
		a.vextracti128(yScr, yMin, 1)
		a.vpminsd(yMin, yMin, yScr)
		a.vextracti128(yScr, yMax, 1)
		a.vpmaxsd(yMax, yMax, yScr)
		// Pull 4 signed int32 lanes from each low 128-bit lane via VMOVQ + VPUNPCKHQDQ.
		extractMinMax4 := func(yVec, dst uint8, cond uint8) {
			a.vmovqToGPR(x64RCX, yVec)
			a.movRR(dst, x64RCX)
			a.shlImm(dst, 32)
			a.sarImm(dst, 32)
			a.shrImm(x64RCX, 32)
			a.shlImm(x64RCX, 32)
			a.sarImm(x64RCX, 32)
			a.cmpRR(x64RCX, dst)
			a.cmovCC(cond, dst, x64RCX)
			a.vpunpckhqdq128(yScr, yVec, yVec)
			a.vmovqToGPR(x64RCX, yScr)
			a.movRR(x64RAX, x64RCX)
			a.shlImm(x64RAX, 32)
			a.sarImm(x64RAX, 32)
			a.cmpRR(x64RAX, dst)
			a.cmovCC(cond, dst, x64RAX)
			a.shrImm(x64RCX, 32)
			a.shlImm(x64RCX, 32)
			a.sarImm(x64RCX, 32)
			a.cmpRR(x64RCX, dst)
			a.cmovCC(cond, dst, x64RCX)
		}
		extractMinMax4(yMin, x64R10, x64CondL)
		extractMinMax4(yMax, x64R11, x64CondG)
		a.loadDisp32(x64RCX, x64RDI, offHasMin)
		a.testRR(x64RCX, x64RCX)
		hasInit := a.jccRel32(x64CondNE)
		a.storeDisp32(x64RDI, x64R10, offOutMin)
		a.storeDisp32(x64RDI, x64R11, offOutMax)
		a.movImm64(x64RCX, 1)
		a.storeDisp32(x64RDI, x64RCX, offHasMin)
		doneMM := a.jmpRel32()
		a.patchRel32(hasInit, len(a.b))
		a.loadDisp32(x64RCX, x64RDI, offOutMin)
		a.cmpRR(x64R10, x64RCX)
		a.cmovCC(x64CondL, x64RCX, x64R10)
		a.storeDisp32(x64RDI, x64RCX, offOutMin)
		a.loadDisp32(x64RCX, x64RDI, offOutMax)
		a.cmpRR(x64R11, x64RCX)
		a.cmovCC(x64CondG, x64RCX, x64R11)
		a.storeDisp32(x64RDI, x64RCX, offOutMax)
		a.patchRel32(doneMM, len(a.b))
		a.patchRel32(noHit, len(a.b))
	}

	a.patchRel32(skipMain, len(a.b))
	// 1x scalar tail for remaining 0..7 rows.
	a.cmpRR(x64RSI, x64R8)
	skipTail := a.jccRel32(x64CondGE)
	tailHead := len(a.b)
	if err := a.emitCompressedScalarWithPrefetchBody(p); err != nil {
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

	return a.finalize(VerifyAMD64Code, "amd64-compressed-avx2-narrow32")
}

// Keep unused error import lint-free if signature changes.
var _ = fmt.Errorf
