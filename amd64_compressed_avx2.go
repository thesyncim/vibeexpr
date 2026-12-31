package exprjit

// EmitAMD64CompressedAVX2 compiles a pure compressed-column scan, filter, or
// aggregation program (SinkCount, SinkSumI64, SinkMinMaxSumCount,
// SinkFilterBitmask, SinkFilterIndices) into W^X-verified AMD64 machine code
// that decodes compressed pages directly without unpacking into []int64.
//
// For programs with up to 32 nodes whose operators fall in the 4-wide AVX2
// subset, it emits a 4-wide AVX2 main loop (using caller-saved YMM0..YMM7,
// guarded PREFETCHT0 on trusted compressed-column pointers, exact 4-bit-per-node
// SQL 3VL null masks in R10/R11, and VZEROUPPER before RET) followed by a 1x
// scalar tail loop. Other supported compressed integer programs emit a 1x
// compressed scalar loop with guarded PREFETCHT0 hints.
//
// Verified strictly by VerifyAMD64Code.
func (vp *VerifiedProgram) EmitAMD64CompressedAVX2() ([]byte, error) {
	if vp == nil {
		return nil, ErrInvalidIR
	}
	p := &vp.Program
	if vp.CompressedColMask == 0 || vp.UsedCol != vp.CompressedColMask || vp.UsesF64 || vp.UsesProbe {
		return nil, ErrUnsupported
	}
	switch p.Sink {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterBitmask, SinkFilterIndices:
	default:
		return nil, ErrUnsupported
	}
	for _, n := range p.Nodes {
		if n.Op == OpParamI64 && (n.Imm < 0 || n.Imm >= MaxParams) {
			return nil, ErrInvalidIR
		}
		if (n.Op == OpColRefBitPacked || n.Op == OpColRefZigZagW || n.Op == OpColRefFOR) && !isValidPackedWidth(n.Mask) {
			return nil, ErrInvalidIR
		}
	}

	if canEmitCompressedAVX2(p) {
		return vp.emitCompressedAVX2Wide()
	}
	return vp.emitCompressedScalarWithPrefetch()
}

func canEmitCompressedAVX2(p *Program) bool {
	if len(p.Nodes) == 0 || len(p.Nodes) > 32 {
		return false
	}
	nodes := p.Nodes
	for _, n := range nodes {
		switch n.Op {
		case OpColRefBitPacked, OpColRefZigZagW, OpColRefFOR,
			OpConstI64, OpParamI64,
			OpNeg, OpAbs,
			OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor,
			OpMin2, OpMax2,
			OpDivConst, OpModConst,
			OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpBetween,
			OpNot, OpAnd, OpOr, OpSelect, OpCoalesce,
			OpIsNull, OpIsNotNull,
			OpInBitset64:
		case OpShl, OpShr:
			if nodes[n.B].Op != OpConstI64 {
				return false
			}
		default:
			return false
		}
	}
	return true
}

func (a *x64Asm) emitCompressedPrefetchGuarded(col uint32, width uint64) {
	// Guard PREFETCHT0 [R9 + idx*8] so idx*8 + 8 <= needBytes even on tiny pages.
	var lookahead int64
	var shift uint8
	switch width {
	case 2:
		lookahead, shift = 32, 5 // byte off = (RSI>>5)*8 = RSI>>2 (8 bytes = 32 rows)
	case 4:
		lookahead, shift = 16, 4 // byte off = (RSI>>4)*8 = RSI>>1 (8 bytes = 16 rows)
	case 8:
		lookahead, shift = 8, 3 // byte off = (RSI>>3)*8 = RSI    (8 bytes = 8 rows)
	case 16:
		lookahead, shift = 4, 2 // byte off = (RSI>>2)*8 = RSI*2  (8 bytes = 4 rows)
	case 32:
		lookahead, shift = 2, 1 // byte off = (RSI>>1)*8 = RSI*4  (8 bytes = 2 rows)
	default:
		return
	}
	a.movRR(x64RCX, x64RSI)
	a.movImm64(x64RDX, lookahead)
	a.addRR(x64RCX, x64RDX)
	a.cmpRR(x64RCX, x64R8)
	skipPF := a.jccRel32(x64CondG)
	a.loadDisp32(x64R9, x64RDI, uint32(offCompressedCols)+col*8)
	a.movRR(x64RCX, x64RSI)
	a.shrImm(x64RCX, shift)
	a.prefetchT0(x64R9, x64RCX)
	a.patchRel32(skipPF, len(a.b))
}

func (a *x64Asm) emitCompressedScalarWithPrefetchBody(p *Program) error {
	a.xorRR(x64R10, x64R10)
	a.xorRR(x64R11, x64R11)

	for i, n := range p.Nodes {
		if n.Op == OpColRefBitPacked || n.Op == OpColRefZigZagW || n.Op == OpColRefFOR {
			a.emitCompressedPrefetchGuarded(uint32(n.Col), n.Mask)
		}
		ok, err := a.emitIntScalarNode(i, n)
		if err != nil {
			return err
		}
		if !ok {
			return ErrUnsupported
		}
	}

	skipA, skipB, skipVal := -1, -1, -1
	if p.FilterNode >= 0 {
		a.getNull(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipA = a.jccRel32(x64CondNE)
		a.loadNode(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipB = a.jccRel32(x64CondE)
	}
	skipVal = a.emitCompressedScalarSink(p)

	nextRow := len(a.b)
	for _, j := range []int{skipA, skipB, skipVal} {
		if j >= 0 {
			a.patchRel32(j, nextRow)
		}
	}
	return nil
}

func (a *x64Asm) emitCompressedScalarSink(p *Program) int {
	switch p.Sink {
	case SinkCount:
		a.emitIncOutCount()
	case SinkSumI64, SinkMinMaxSumCount:
		a.getNull(x64RAX, p.ValueNode)
		a.testRR(x64RAX, x64RAX)
		skipVal := a.jccRel32(x64CondNE)
		a.loadNode(x64RAX, p.ValueNode)
		a.loadDisp32(x64RCX, x64RDI, offOutSum)
		a.addRR(x64RCX, x64RAX)
		a.storeDisp32(x64RDI, x64RCX, offOutSum)
		if p.Sink == SinkMinMaxSumCount {
			a.emitUpdateMinMaxFromRAX()
		}
		a.emitIncOutCount()
		return skipVal
	case SinkFilterIndices:
		a.emitFilterIndicesSink()
	case SinkFilterBitmask:
		a.emitFilterBitmaskSink()
	}
	return -1
}

func (a *x64Asm) emitUpdateMinMaxFromRAX() {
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

func (vp *VerifiedProgram) emitCompressedScalarWithPrefetch() ([]byte, error) {
	p := &vp.Program
	var a x64Asm

	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI)

	loopHead := len(a.b)
	if err := a.emitCompressedScalarWithPrefetchBody(p); err != nil {
		return nil, err
	}
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)

	a.patchRel32(earlyRet, len(a.b))
	a.emit(0xC3)
	return a.finalize(VerifyAMD64Code, "amd64-compressed-scalar")
}

// 4-lane spill helpers for emitCompressedAVX2Wide.
// Inside the 4-wide main loop:
//   - args.Spill[nodeIdx*4 + 0..3] holds the 4 int64 lanes (nodeIdx in 0..31).
//   - R10 holds 4-bit null masks for nodes 0..15 (bits 4*i .. 4*i+3).
//   - R11 holds 4-bit null masks for nodes 16..31 (bits 4*(i-16) .. 4*(i-16)+3).
func (a *x64Asm) loadSpill4(yd uint8, nodeIdx int) {
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.movImm64(x64RCX, int64(nodeIdx*4))
	a.vmovdquLoadSIB(yd, x64R9, x64RCX)
}

func (a *x64Asm) storeSpill4(nodeIdx int, yd, yTmp uint8) {
	base := uint32(nodeIdx * 32)
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.vmovqToGPR(x64RAX, yd)
	a.storeDisp32(x64R9, x64RAX, base)
	a.vpunpckhqdq128(yTmp, yd, yd)
	a.vmovqToGPR(x64RAX, yTmp)
	a.storeDisp32(x64R9, x64RAX, base+8)
	a.vextracti128(yTmp, yd, 1)
	a.vmovqToGPR(x64RAX, yTmp)
	a.storeDisp32(x64R9, x64RAX, base+16)
	a.vpunpckhqdq128(yTmp, yTmp, yTmp)
	a.vmovqToGPR(x64RAX, yTmp)
	a.storeDisp32(x64R9, x64RAX, base+24)
}

func (a *x64Asm) getNull4(dst uint8, nodeIdx int) {
	if nodeIdx < 16 {
		a.movRR(dst, x64R10)
		if nodeIdx > 0 {
			a.shrImm(dst, uint8(nodeIdx*4))
		}
	} else {
		a.movRR(dst, x64R11)
		if nodeIdx > 16 {
			a.shrImm(dst, uint8((nodeIdx-16)*4))
		}
	}
	a.movImm64(x64RDX, 0xF)
	a.andRR(dst, x64RDX)
}

func (a *x64Asm) setNull4(nodeIdx int, src uint8) {
	shift := uint8((nodeIdx & 15) * 4)
	a.movRR(x64RDX, src)
	a.movImm64(x64RCX, 0xF)
	a.andRR(x64RDX, x64RCX)
	if shift > 0 {
		a.shlImm(x64RDX, shift)
	}
	if nodeIdx < 16 {
		a.orRR(x64R10, x64RDX)
	} else {
		a.orRR(x64R11, x64RDX)
	}
}

func (a *x64Asm) storeBool4FromMask(nodeIdx int, maskReg uint8) {
	// Writes 4 int64 {0,1} lanes from bits 0..3 of maskReg.
	// Clobbers RAX, RDX, R9; preserves maskReg (must not be RAX/RDX/R9).
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.movImm64(x64RDX, 1)
	for k := range 4 {
		a.movRR(x64RAX, maskReg)
		if k > 0 {
			a.shrImm(x64RAX, uint8(k))
		}
		a.andRR(x64RAX, x64RDX)
		a.storeDisp32(x64R9, x64RAX, uint32((nodeIdx*4+k)*8))
	}
}

func (a *x64Asm) loadBool4ToMask(dst uint8, nodeIdx int) {
	// Converts 4 int64 lanes (0 vs nonzero) into a 4-bit mask in dst.
	// Clobbers dst, RAX, R9; preserves RCX/RDX if dst is the other.
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.xorRR(dst, dst)
	for k := range 4 {
		a.loadDisp32(x64RAX, x64R9, uint32((nodeIdx*4+k)*8))
		a.testRR(x64RAX, x64RAX)
		a.setCC(x64CondNE, x64RAX)
		if k > 0 {
			a.shlImm(x64RAX, uint8(k))
		}
		a.orRR(dst, x64RAX)
	}
}

func (a *x64Asm) emitMux4FromMask(dstNode, trueNode, falseNode int, maskReg uint8) {
	// Picks lane k from trueNode when (maskReg>>k)&1 == 1, else falseNode.
	// Preserves maskReg in XMM5.
	a.vmovqFromGPR(5, maskReg)
	for k := range 4 {
		offD := uint32((dstNode*4 + k) * 8)
		offT := uint32((trueNode*4 + k) * 8)
		offF := uint32((falseNode*4 + k) * 8)
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64RAX, x64R9, offT)
		a.loadDisp32(x64RDX, x64R9, offF)
		a.vmovqToGPR(x64RCX, 5)
		if k > 0 {
			a.shrImm(x64RCX, uint8(k))
		}
		a.vmovqFromGPR(6, x64RAX)
		a.movImm64(x64RAX, 1)
		a.andRR(x64RCX, x64RAX)
		a.vmovqToGPR(x64RAX, 6)
		a.testRR(x64RCX, x64RCX)
		a.cmovCC(x64CondE, x64RAX, x64RDX)
		a.storeDisp32(x64R9, x64RAX, offD)
	}
}

func (a *x64Asm) emitCompressedLoad4ToSpill(i int, n Node) {
	c := uint32(n.Col)
	w := n.Mask
	a.emitCompressedPrefetchGuarded(c, w)

	// Unpack 4 consecutive values [RSI, RSI+3] directly from CompressedCols[c]
	// using exact-width loads (RSI is a multiple of 4 and RSI+4 <= RowCount).
	a.loadDisp32(x64R9, x64RDI, uint32(offCompressedCols)+c*8)
	base := uint32(i * 32)
	switch w {
	case 2, 4, 8, 16:
		a.movRR(x64RCX, x64RSI)
		a.shrImm(x64RCX, 2)
		switch w {
		case 2:
			a.loadZXByteIdx(x64RAX, x64R9, x64RCX)
		case 4:
			a.loadZXWordIdx(x64RAX, x64R9, x64RCX)
		case 8:
			a.loadDWordIdx(x64RAX, x64R9, x64RCX)
		case 16:
			a.loadIdx8(x64RAX, x64R9, x64RCX)
		}
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.movImm64(x64RCX, int64((uint64(1)<<w)-1))
		for k := range 4 {
			a.movRR(x64RDX, x64RAX)
			a.andRR(x64RDX, x64RCX)
			a.storeDisp32(x64R9, x64RDX, base+uint32(k*8))
			if k < 3 {
				a.shrImm(x64RAX, uint8(w))
			}
		}
	case 32:
		a.movRR(x64RCX, x64RSI)
		a.shrImm(x64RCX, 1)
		a.loadIdx8(x64RAX, x64R9, x64RCX)
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.movImm64(x64RCX, 0xFFFFFFFF)
		a.movRR(x64RDX, x64RAX)
		a.andRR(x64RDX, x64RCX)
		a.storeDisp32(x64R9, x64RDX, base)
		a.shrImm(x64RAX, 32)
		a.storeDisp32(x64R9, x64RAX, base+8)

		a.loadDisp32(x64R9, x64RDI, uint32(offCompressedCols)+c*8)
		a.movRR(x64RCX, x64RSI)
		a.shrImm(x64RCX, 1)
		a.addImm1(x64RCX)
		a.loadIdx8(x64RAX, x64R9, x64RCX)
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.movImm64(x64RCX, 0xFFFFFFFF)
		a.movRR(x64RDX, x64RAX)
		a.andRR(x64RDX, x64RCX)
		a.storeDisp32(x64R9, x64RDX, base+16)
		a.shrImm(x64RAX, 32)
		a.storeDisp32(x64R9, x64RAX, base+24)
	}

	// Optional 4-wide AVX2 decode for ZigZagW and FOR.
	switch n.Op {
	case OpColRefZigZagW:
		a.loadSpill4(0, i)
		a.vpsrlqImm(1, 0, 1)
		a.loadImmYMM(2, 1)
		a.vpand(0, 0, 2)
		a.vpxor(3, 3, 3)
		a.vpsubq(0, 3, 0)
		a.vpxor(0, 0, 1)
		a.storeSpill4(i, 0, 1)
	case OpColRefFOR:
		a.loadSpill4(0, i)
		a.loadDisp32(x64RCX, x64RDI, uint32(offCompressedBase)+c*8)
		if n.Imm != 0 {
			a.movImm64(x64RAX, n.Imm)
			a.addRR(x64RCX, x64RAX)
		}
		a.vmovqFromGPR(1, x64RCX)
		a.vpbroadcastq(1, 1)
		a.vpaddq(0, 0, 1)
		a.storeSpill4(i, 0, 1)
	}

	// Load 4-bit NULL nibble for rows [RSI, RSI+3] (RSI is a multiple of 4, so
	// all 4 bits live inside a single 64-bit word of ColNulls[c]).
	a.loadDisp32(x64R9, x64RDI, offColNulls+c*8)
	a.testRR(x64R9, x64R9)
	skipN := a.jccRel32(x64CondE)
	a.movRR(x64RCX, x64RSI)
	a.shrImm(x64RCX, 6)
	a.loadIdx8(x64RAX, x64R9, x64RCX)
	a.movRR(x64RCX, x64RSI)
	a.shrCL(x64RAX)
	a.setNull4(i, x64RAX)
	a.patchRel32(skipN, len(a.b))
}

func (a *x64Asm) emitCompressedAVX2Node(i int, n Node, nodes []Node) {
	propagateUnaryNull := func() {
		a.getNull4(x64RAX, int(n.A))
		a.setNull4(i, x64RAX)
	}
	propagateBinaryNull := func() {
		a.getNull4(x64RAX, int(n.A))
		a.getNull4(x64RCX, int(n.B))
		a.orRR(x64RAX, x64RCX)
		a.setNull4(i, x64RAX)
	}

	switch n.Op {
	case OpColRefBitPacked, OpColRefZigZagW, OpColRefFOR:
		a.emitCompressedLoad4ToSpill(i, n)
	case OpConstI64:
		a.loadImmYMM(0, n.Imm)
		a.storeSpill4(i, 0, 1)
	case OpParamI64:
		a.loadDisp32(x64RAX, x64RDI, uint32(offParams+int(n.Imm)*8))
		a.vmovqFromGPR(0, x64RAX)
		a.vpbroadcastq(0, 0)
		a.storeSpill4(i, 0, 1)
	case OpNeg:
		a.loadSpill4(0, int(n.A))
		a.vpxor(1, 1, 1)
		a.vpsubq(0, 1, 0)
		a.storeSpill4(i, 0, 1)
		propagateUnaryNull()
	case OpAbs:
		a.loadSpill4(0, int(n.A))
		a.vpxor(1, 1, 1)
		a.vpsubq(1, 1, 0)
		a.vblendvpd(0, 0, 1, 0)
		a.storeSpill4(i, 0, 1)
		propagateUnaryNull()
	case OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor, OpMin2, OpMax2:
		a.loadSpill4(0, int(n.A))
		a.loadSpill4(1, int(n.B))
		switch n.Op {
		case OpAdd:
			a.vpaddq(0, 0, 1)
		case OpSub:
			a.vpsubq(0, 0, 1)
		case OpMul:
			a.emitAVX2Mul(0, 0, 1, 2, 3)
		case OpBitAnd:
			a.vpand(0, 0, 1)
		case OpBitOr:
			a.vpor(0, 0, 1)
		case OpBitXor:
			a.vpxor(0, 0, 1)
		case OpMin2:
			a.vpcmpgtq(2, 0, 1)
			a.vblendvpd(0, 0, 1, 2)
		case OpMax2:
			a.vpcmpgtq(2, 1, 0)
			a.vblendvpd(0, 0, 1, 2)
		}
		a.storeSpill4(i, 0, 1)
		propagateBinaryNull()
	case OpShl, OpShr:
		sh := uint8(uint64(nodes[n.B].Imm) & 63)
		a.loadSpill4(0, int(n.A))
		if sh > 0 {
			if n.Op == OpShl {
				a.vpsllqImm(0, 0, sh)
			} else {
				maskHi := int64(^uint64(0) << (64 - sh))
				a.loadImmYMM(1, maskHi)
				a.vpxor(2, 2, 2)
				a.vblendvpd(1, 2, 1, 0)
				a.vpsrlqImm(0, 0, sh)
				a.vpor(0, 0, 1)
			}
		}
		a.storeSpill4(i, 0, 1)
		propagateBinaryNull()
	case OpDivConst, OpModConst:
		a.loadSpill4(0, int(n.A))
		a.emitAVX2DivModConst(0, 0, 1, 2, 3, n.Imm, n.Op == OpModConst)
		a.storeSpill4(i, 0, 1)
		propagateUnaryNull()
	case OpEq, OpNe, OpLt, OpLe, OpGt, OpGe:
		a.loadSpill4(0, int(n.A))
		a.loadSpill4(1, int(n.B))
		negate := false
		switch n.Op {
		case OpEq:
			a.vpcmpeqq(0, 0, 1)
		case OpNe:
			a.vpcmpeqq(0, 0, 1)
			negate = true
		case OpGt:
			a.vpcmpgtq(0, 0, 1)
		case OpLt:
			a.vpcmpgtq(0, 1, 0)
		case OpLe:
			a.vpcmpgtq(0, 0, 1)
			negate = true
		case OpGe:
			a.vpcmpgtq(0, 1, 0)
			negate = true
		}
		a.loadImmYMM(2, 1)
		a.vpand(0, 0, 2)
		if negate {
			a.vpxor(0, 0, 2)
		}
		a.storeSpill4(i, 0, 1)
		propagateBinaryNull()
	case OpBetween:
		// Exact 4-lane branchless SQL 3VL (A >= B) AND (A <= C).
		a.loadSpill4(0, int(n.A))
		a.loadSpill4(1, int(n.B))
		a.vpcmpgtq(2, 1, 0) // true where B > A (so NOT A >= B)
		a.vmovmskpd(x64RCX, 2)
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RCX, x64RDX) // ge4
		a.vmovqFromGPR(4, x64RCX)
		a.loadSpill4(1, int(n.C))
		a.vpcmpgtq(2, 0, 1) // true where A > C (so NOT A <= C)
		a.vmovmskpd(x64RCX, 2)
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RCX, x64RDX) // le4
		a.vmovqFromGPR(5, x64RCX)

		a.getNull4(x64RAX, int(n.A))
		a.getNull4(x64RCX, int(n.B))
		a.orRR(x64RAX, x64RCX) // gNull
		a.vmovqFromGPR(6, x64RAX)
		a.getNull4(x64RAX, int(n.A))
		a.getNull4(x64RCX, int(n.C))
		a.orRR(x64RAX, x64RCX) // lNull
		a.vmovqFromGPR(7, x64RAX)

		// notGF = ge4 | gNull, notLF = le4 | lNull, notAnyF = notGF & notLF
		a.vmovqToGPR(x64RAX, 4)
		a.vmovqToGPR(x64RCX, 6)
		a.orRR(x64RAX, x64RCX)
		a.vmovqToGPR(x64RDX, 5)
		a.vmovqToGPR(x64RCX, 7)
		a.orRR(x64RDX, x64RCX)
		a.andRR(x64RAX, x64RDX) // notAnyF
		a.vmovqToGPR(x64RCX, 6)
		a.vmovqToGPR(x64RDX, 7)
		a.orRR(x64RCX, x64RDX)  // gNull | lNull
		a.andRR(x64RCX, x64RAX) // outNull
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RDX, x64RCX) // ~outNull
		a.andRR(x64RAX, x64RDX) // outVal
		a.vmovqFromGPR(4, x64RAX)
		a.setNull4(i, x64RCX)
		a.vmovqToGPR(x64RCX, 4)
		a.storeBool4FromMask(i, x64RCX)
	case OpNot:
		a.loadSpill4(0, int(n.A))
		a.loadImmYMM(1, 1)
		a.vpxor(0, 0, 1)
		a.storeSpill4(i, 0, 1)
		propagateUnaryNull()
	case OpAnd:
		// Exact 4-lane branchless SQL 3VL AND.
		a.loadBool4ToMask(x64RCX, int(n.A))
		a.getNull4(x64RAX, int(n.A))
		a.vmovqFromGPR(6, x64RAX) // nullA
		a.orRR(x64RCX, x64RAX)
		a.vmovqFromGPR(4, x64RCX) // notAF
		a.loadBool4ToMask(x64RCX, int(n.B))
		a.getNull4(x64RAX, int(n.B))
		a.vmovqFromGPR(7, x64RAX) // nullB
		a.orRR(x64RCX, x64RAX)    // notBF
		a.vmovqToGPR(x64RAX, 4)   // notAF
		a.andRR(x64RAX, x64RCX)   // notAnyF
		a.vmovqToGPR(x64RCX, 6)   // nullA
		a.vmovqToGPR(x64RDX, 7)   // nullB
		a.orRR(x64RCX, x64RDX)    // nullA | nullB
		a.andRR(x64RCX, x64RAX)   // outNull
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RDX, x64RCX) // ~outNull
		a.andRR(x64RAX, x64RDX) // outVal
		a.vmovqFromGPR(4, x64RAX)
		a.setNull4(i, x64RCX)
		a.vmovqToGPR(x64RCX, 4)
		a.storeBool4FromMask(i, x64RCX)
	case OpOr:
		// Exact 4-lane branchless SQL 3VL OR.
		a.loadBool4ToMask(x64RCX, int(n.A))
		a.getNull4(x64RAX, int(n.A))
		a.vmovqFromGPR(6, x64RAX) // nullA
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RDX, x64RAX)
		a.andRR(x64RCX, x64RDX)
		a.vmovqFromGPR(4, x64RCX) // aT
		a.loadBool4ToMask(x64RCX, int(n.B))
		a.getNull4(x64RAX, int(n.B))
		a.vmovqFromGPR(7, x64RAX) // nullB
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RDX, x64RAX)
		a.andRR(x64RCX, x64RDX) // bT
		a.vmovqToGPR(x64RAX, 4) // aT
		a.orRR(x64RAX, x64RCX)  // anyT = outVal
		a.vmovqFromGPR(4, x64RAX)
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RDX, x64RAX) // ~anyT
		a.vmovqToGPR(x64RCX, 6) // nullA
		a.vmovqToGPR(x64RAX, 7) // nullB
		a.orRR(x64RCX, x64RAX)  // nullA | nullB
		a.andRR(x64RCX, x64RDX) // outNull
		a.setNull4(i, x64RCX)
		a.vmovqToGPR(x64RCX, 4)
		a.storeBool4FromMask(i, x64RCX)
	case OpSelect:
		a.loadBool4ToMask(x64RCX, int(n.A))
		a.getNull4(x64RAX, int(n.A))
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RDX, x64RAX)
		a.andRR(x64RCX, x64RDX)   // condTrue
		a.vmovqFromGPR(4, x64RCX) // save condTrue
		a.emitMux4FromMask(i, int(n.B), int(n.C), x64RCX)
		a.getNull4(x64RAX, int(n.B))
		a.vmovqToGPR(x64RCX, 4)
		a.andRR(x64RAX, x64RCX) // condTrue & nullB
		a.vmovqFromGPR(6, x64RAX)
		a.getNull4(x64RAX, int(n.C))
		a.vmovqToGPR(x64RCX, 4)
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RCX, x64RDX) // ~condTrue
		a.andRR(x64RAX, x64RCX) // ~condTrue & nullC
		a.vmovqToGPR(x64RCX, 6)
		a.orRR(x64RAX, x64RCX)
		a.setNull4(i, x64RAX)
	case OpCoalesce:
		a.getNull4(x64RAX, int(n.A))
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RDX, x64RAX)   // takeA = ~nullA & 0xF
		a.vmovqFromGPR(4, x64RDX) // save takeA
		a.movRR(x64RCX, x64RDX)
		a.emitMux4FromMask(i, int(n.A), int(n.B), x64RCX)
		a.getNull4(x64RAX, int(n.A))
		a.getNull4(x64RCX, int(n.B))
		a.andRR(x64RAX, x64RCX)
		a.setNull4(i, x64RAX)
	case OpIsNull:
		a.getNull4(x64RCX, int(n.A))
		a.storeBool4FromMask(i, x64RCX)
	case OpIsNotNull:
		a.getNull4(x64RCX, int(n.A))
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RCX, x64RDX)
		a.storeBool4FromMask(i, x64RCX)
	case OpInBitset64:
		a.loadSpill4(0, int(n.A))
		a.emitAVX2InBitset64(0, 0, 1, 2, n.Imm, n.Mask)
		a.loadImmYMM(1, 1)
		a.vpand(0, 0, 1)
		a.storeSpill4(i, 0, 1)
		propagateUnaryNull()
	}
}

func (a *x64Asm) emitCompressedAVX2Sink(p *Program) {
	// Compute 4-bit filter pass mask into RCX (0..15).
	if p.FilterNode >= 0 {
		a.loadBool4ToMask(x64RCX, p.FilterNode)
		a.getNull4(x64RAX, p.FilterNode)
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RDX, x64RAX)
		a.andRR(x64RCX, x64RDX)
	} else {
		a.movImm64(x64RCX, 0xF)
	}

	switch p.Sink {
	case SinkCount:
		a.loadDisp32(x64RAX, x64RDI, offOutCount)
		a.movImm64(x64RDX, 1)
		for k := range 4 {
			a.vmovqFromGPR(4, x64RCX)
			if k > 0 {
				a.shrImm(x64RCX, uint8(k))
			}
			a.andRR(x64RCX, x64RDX)
			a.addRR(x64RAX, x64RCX)
			a.vmovqToGPR(x64RCX, 4)
		}
		a.storeDisp32(x64RDI, x64RAX, offOutCount)

	case SinkFilterBitmask:
		a.testRR(x64RCX, x64RCX)
		skipBM := a.jccRel32(x64CondE)
		a.vmovqFromGPR(4, x64RCX) // save pass mask
		// RSI is a multiple of 4, so the 4 bits never cross a 64-bit word boundary.
		a.loadDisp32(x64R9, x64RDI, offOutBitmaskPtr)
		a.movRR(x64RDX, x64RSI)
		a.shrImm(x64RDX, 6)
		a.loadIdx8(x64RAX, x64R9, x64RDX)
		a.vmovqToGPR(x64RDX, 4)
		a.movRR(x64RCX, x64RSI)
		a.shlCL(x64RDX)
		a.orRR(x64RAX, x64RDX)
		a.movRR(x64RCX, x64RSI)
		a.shrImm(x64RCX, 6)
		a.storeIdx8(x64R9, x64RCX, x64RAX)
		// Add popcount(mask) to outCount.
		a.vmovqToGPR(x64RCX, 4)
		a.loadDisp32(x64RAX, x64RDI, offOutCount)
		a.movImm64(x64RDX, 1)
		for k := range 4 {
			a.vmovqFromGPR(4, x64RCX)
			if k > 0 {
				a.shrImm(x64RCX, uint8(k))
			}
			a.andRR(x64RCX, x64RDX)
			a.addRR(x64RAX, x64RCX)
			a.vmovqToGPR(x64RCX, 4)
		}
		a.storeDisp32(x64RDI, x64RAX, offOutCount)
		a.patchRel32(skipBM, len(a.b))

	case SinkFilterIndices:
		a.testRR(x64RCX, x64RCX)
		skipFI := a.jccRel32(x64CondE)
		a.vmovqFromGPR(4, x64RCX)
		for k := range 4 {
			a.vmovqToGPR(x64RCX, 4)
			if k > 0 {
				a.shrImm(x64RCX, uint8(k))
			}
			a.movImm64(x64RDX, 1)
			a.andRR(x64RCX, x64RDX)
			a.testRR(x64RCX, x64RCX)
			skipLane := a.jccRel32(x64CondE)
			a.loadDisp32(x64RAX, x64RDI, offOutCount)
			a.loadDisp32(x64R9, x64RDI, offOutIndices)
			a.loadDisp32(x64RCX, x64RDI, offRowBase)
			a.addRR(x64RCX, x64RSI)
			if k > 0 {
				a.addImm8(x64RCX, uint8(k))
			}
			a.storeWIdx4(x64R9, x64RAX, x64RCX)
			a.addImm1(x64RAX)
			a.storeDisp32(x64RDI, x64RAX, offOutCount)
			a.patchRel32(skipLane, len(a.b))
		}
		a.patchRel32(skipFI, len(a.b))

	case SinkSumI64:
		// Exclude lanes where ValueNode is NULL.
		a.getNull4(x64RAX, p.ValueNode)
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RDX, x64RAX)
		a.andRR(x64RCX, x64RDX)
		a.testRR(x64RCX, x64RCX)
		skipSum := a.jccRel32(x64CondE)

		// Fast path: all 4 lanes pass and non-null -> 4-wide AVX2 horizontal sum.
		a.movImm64(x64RDX, 0xF)
		a.cmpRR(x64RCX, x64RDX)
		notAll4 := a.jccRel32(x64CondNE)
		a.loadSpill4(0, p.ValueNode)
		a.vextracti128(1, 0, 1)
		a.vpaddq(0, 0, 1)
		a.vpunpckhqdq128(1, 0, 0)
		a.vpaddq(0, 0, 1)
		a.vmovqToGPR(x64RAX, 0)
		a.loadDisp32(x64RDX, x64RDI, offOutSum)
		a.addRR(x64RDX, x64RAX)
		a.storeDisp32(x64RDI, x64RDX, offOutSum)
		a.loadDisp32(x64RAX, x64RDI, offOutCount)
		a.addImm8(x64RAX, 4)
		a.storeDisp32(x64RDI, x64RAX, offOutCount)
		doneAll4 := a.jmpRel32()

		a.patchRel32(notAll4, len(a.b))
		a.vmovqFromGPR(4, x64RCX)
		for k := range 4 {
			a.vmovqToGPR(x64RCX, 4)
			if k > 0 {
				a.shrImm(x64RCX, uint8(k))
			}
			a.movImm64(x64RDX, 1)
			a.andRR(x64RCX, x64RDX)
			a.testRR(x64RCX, x64RCX)
			skipLane := a.jccRel32(x64CondE)
			a.loadDisp32(x64R9, x64RDI, offSpill)
			a.loadDisp32(x64RAX, x64R9, uint32((p.ValueNode*4+k)*8))
			a.loadDisp32(x64RDX, x64RDI, offOutSum)
			a.addRR(x64RDX, x64RAX)
			a.storeDisp32(x64RDI, x64RDX, offOutSum)
			a.emitIncOutCount()
			a.patchRel32(skipLane, len(a.b))
		}
		a.patchRel32(doneAll4, len(a.b))
		a.patchRel32(skipSum, len(a.b))

	case SinkMinMaxSumCount:
		a.getNull4(x64RAX, p.ValueNode)
		a.movImm64(x64RDX, 0xF)
		a.xorRR(x64RDX, x64RAX)
		a.andRR(x64RCX, x64RDX)
		a.testRR(x64RCX, x64RCX)
		skipMM := a.jccRel32(x64CondE)
		a.vmovqFromGPR(4, x64RCX)
		for k := range 4 {
			a.vmovqToGPR(x64RCX, 4)
			if k > 0 {
				a.shrImm(x64RCX, uint8(k))
			}
			a.movImm64(x64RDX, 1)
			a.andRR(x64RCX, x64RDX)
			a.testRR(x64RCX, x64RCX)
			skipLane := a.jccRel32(x64CondE)
			a.loadDisp32(x64R9, x64RDI, offSpill)
			a.loadDisp32(x64RAX, x64R9, uint32((p.ValueNode*4+k)*8))
			a.loadDisp32(x64RDX, x64RDI, offOutSum)
			a.addRR(x64RDX, x64RAX)
			a.storeDisp32(x64RDI, x64RDX, offOutSum)
			a.emitUpdateMinMaxFromRAX()
			a.emitIncOutCount()
			a.patchRel32(skipLane, len(a.b))
		}
		a.patchRel32(skipMM, len(a.b))
	}
}

func (vp *VerifiedProgram) emitCompressedAVX2Wide() ([]byte, error) {
	p := &vp.Program
	var a x64Asm

	// Prologue: exit immediately when rowCount == 0.
	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI)

	// Enter 4-wide AVX2 main loop only when rowCount >= 4 (3 < rowCount).
	a.movImm64(x64R9, 3)
	a.cmpRR(x64R9, x64R8)
	skipMain := a.jccRel32(x64CondGE)

	mainHead := len(a.b)
	a.xorRR(x64R10, x64R10)
	a.xorRR(x64R11, x64R11)
	for i, n := range p.Nodes {
		a.emitCompressedAVX2Node(i, n, p.Nodes)
	}
	a.emitCompressedAVX2Sink(p)

	// Exact verifier-recognized 4x unrolled loop advance:
	// ADD RSI, 4; MOV R9, RSI; ADD R9, 3; CMP R9, R8; JL mainHead
	a.addImm8(x64RSI, 4)
	a.movRR(x64R9, x64RSI)
	a.addImm8(x64R9, 3)
	a.cmpRR(x64R9, x64R8)
	backMain := a.jccRel32(x64CondL)
	a.patchRel32(backMain, mainHead)

	a.patchRel32(skipMain, len(a.b))

	// 1x scalar tail loop for remaining 0..3 rows.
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

	return a.finalize(VerifyAMD64Code, "amd64-compressed-avx2")
}

// emitAMD64HashProbeLoop emits a bounded open-addressed linear-probe lookup
// loop compatible with VerifyAMD64HashCode's probe-loop rule:
//
//	RDX = ProbeCap (kept intact so rdxIsCap remains true across the loop)
//	R10 = step counter (0 .. ProbeCap-1)
//	R11 = slot index = HashMix64(key) & (ProbeCap - 1)
//	RCX = search key
//
// Integration note for amd64_verify.go (to enable OpHashProbeExists /
// OpHashProbeI64 inside EmitAMD64): track prevIncR10, prevCmpR10, and rdxIsCap
// (set true only by `mov rdx, [rdi + offProbeCap]`, cleared on any write to
// RDX), and allow a second backward branch matching
// `cond == x64CondB && rdxIsCap && prevCmpR10 == start-3 && prevIncR10 == start-7`
// (same 5-line check already used by VerifyAMD64HashCode in amd64_hash.go).
//
// Returns patch positions (emptyJmp, matchJmp, fullFallthrough) for the caller
// to bind to miss/hit/exhausted blocks.
func (vp *VerifiedProgram) emitAMD64HashProbeLoop(a *x64Asm, withPayload bool) (emptyJmp, matchJmp, fullPos int) {
	// Precondition: RCX holds key; caller checked key is non-NULL.
	a.movRR(x64RAX, x64RCX)
	a.emitSplitMix64(x64RAX, x64RDX)
	a.loadDisp32(x64RDX, x64RDI, offProbeCap)
	a.testRR(x64RDX, x64RDX)
	emptyCap := a.jccRel32(x64CondE)

	a.movImm64(x64R10, -1)
	a.addRR(x64R10, x64RDX)
	a.andRR(x64RAX, x64R10)
	a.movRR(x64R11, x64RAX) // slot
	a.xorRR(x64R10, x64R10) // step = 0

	// Prefetch initial ProbeKeys[slot] cache line before probing ProbeOccupied.
	a.loadDisp32(x64R9, x64RDI, offProbeKeysPtr)
	a.prefetchT0(x64R9, x64R11)

	probeHead := len(a.b)
	// Test occupancy bit: (ProbeOccupied[slot>>6] >> (slot & 63)) & 1.
	// Stash search key in dedicated scratch spill slot MaxOps+2 (baseline x86-64, no AVX/XMM needed)
	// so RDX remains untouched holding ProbeCap across the probe loop.
	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.storeDisp32(x64R9, x64RCX, uint32((MaxOps+2)*8))
	a.loadDisp32(x64R9, x64RDI, offProbeOccupiedPtr)
	a.movRR(x64RAX, x64R11)
	a.shrImm(x64RAX, 6)
	a.loadIdx8(x64RAX, x64R9, x64RAX)
	a.movRR(x64RCX, x64R11)
	a.shrCL(x64RAX)
	a.movImm64(x64RCX, 1)
	a.andRR(x64RAX, x64RCX)
	a.testRR(x64RAX, x64RAX)
	emptyJmp = a.jccRel32(x64CondE)

	a.loadDisp32(x64R9, x64RDI, offSpill)
	a.loadDisp32(x64RCX, x64R9, uint32((MaxOps+2)*8))
	a.loadDisp32(x64R9, x64RDI, offProbeKeysPtr)
	a.loadIdx8(x64RAX, x64R9, x64R11)
	a.cmpRR(x64RAX, x64RCX)
	matchJmp = a.jccRel32(x64CondE)

	// slot = (slot + 1) & (ProbeCap - 1)
	a.addImm1(x64R11)
	a.movImm64(x64RAX, -1)
	a.addRR(x64RAX, x64RDX)
	a.andRR(x64R11, x64RAX)

	// Exact verifier-recognized probe-loop bound check:
	// ADD R10, 1; CMP R10, RDX; JB probeHead
	a.addImm1(x64R10)
	a.cmpRR(x64R10, x64RDX)
	back := a.jccRel32(x64CondB)
	a.patchRel32(back, probeHead)

	fullPos = len(a.b)
	_ = withPayload
	// Bind emptyCap to same miss block as emptyJmp by patching caller or note:
	// caller expects a single emptyJmp; keep emptyCap patched to fullPos (miss).
	a.patchRel32(emptyCap, fullPos)
	return emptyJmp, matchJmp, fullPos
}
