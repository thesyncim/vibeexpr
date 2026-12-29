package exprjit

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
