package exprjit

import (
	"encoding/binary"
	"fmt"
)

func (a *x64Asm) prefetcht0SIB(base, idx uint8) {
	a.emit(rex(0, 0, idx, base), 0x0F, 0x18, modrm(0, 1, 4), (3<<6)|((idx&7)<<3)|(base&7))
}

// EmitAMD64Hash compiles a verified SinkHashGroupSum or SinkHashGroupMinMaxSumCount
// program into AMD64 machine code with a bounded linear-probing loop (step < hashCap),
// verified by VerifyAMD64HashCode. Uses caller-saved registers {RAX, RCX, RDX, RSI, RDI, R8..R11}.
func (vp *VerifiedProgram) EmitAMD64Hash() ([]byte, error) {
	if vp == nil || (vp.Program.Sink != SinkHashGroupSum && vp.Program.Sink != SinkHashGroupMinMaxSumCount) {
		return nil, ErrInvalidIR
	}
	p := &vp.Program
	isMinMax := p.Sink == SinkHashGroupMinMaxSumCount
	var a x64Asm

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

	skipFiltN, skipFiltF, skipVal, skipGrpN, skipGrp2N := -1, -1, -1, -1, -1
	if p.FilterNode >= 0 {
		a.getNull(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipFiltN = a.jccRel32(x64CondNE)
		a.loadNode(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipFiltF = a.jccRel32(x64CondE)
	}
	a.getNull(x64RAX, p.ValueNode)
	a.testRR(x64RAX, x64RAX)
	skipVal = a.jccRel32(x64CondNE)

	gc := uint32(p.GroupCol)
	skipGrpN = a.emitGroupNullCheck(gc)
	if p.HasGroupCol2 {
		skipGrp2N = a.emitGroupNullCheck(uint32(p.GroupCol2))
	}

	// Null checks passed: R10 (step) and R11 (slot) are free.
	// Load key into RCX, compute SplitMix64(key) [or HashMix64(key ^ HashMix64(key2))] & (hashCap-1) into R11.
	a.loadDisp32(x64R9, x64RDI, offCols+gc*8)
	a.loadIdx8(x64RCX, x64R9, x64RSI)
	if p.HasGroupCol2 {
		a.loadDisp32(x64R9, x64RDI, offCols+uint32(p.GroupCol2)*8)
		a.loadIdx8(x64RAX, x64R9, x64RSI)
		a.emitSplitMix64(x64RAX, x64RDX)
		a.xorRR(x64RAX, x64RCX)
		a.emitSplitMix64(x64RAX, x64RDX)
	} else {
		a.movRR(x64RAX, x64RCX)
		a.emitSplitMix64(x64RAX, x64RDX)
	}
	a.loadDisp32(x64RDX, x64RDI, offHashCap)
	a.movImm64(x64R10, -1)
	a.addRR(x64RDX, x64R10)
	a.andRR(x64RAX, x64RDX)
	a.movRR(x64R11, x64RAX) // slot
	a.xorRR(x64R10, x64R10) // step = 0

	// Prefetch initial HashKeys[slot] line while probing HashCounts[slot].
	a.loadDisp32(x64R9, x64RDI, offHashKeysPtr)
	a.prefetcht0SIB(x64R9, x64R11)

	probeHead := len(a.b)
	a.loadDisp32(x64R9, x64RDI, offHashCountsPtr)
	a.loadIdx8(x64RAX, x64R9, x64R11)
	a.testRR(x64RAX, x64RAX)
	emptyJmp := a.jccRel32(x64CondE)

	a.loadDisp32(x64R9, x64RDI, offHashKeysPtr)
	a.loadIdx8(x64RAX, x64R9, x64R11)
	a.cmpRR(x64RAX, x64RCX)
	matchJmp := -1
	missK1 := -1
	missK2 := -1
	if p.HasGroupCol2 {
		missK1 = a.jccRel32(x64CondNE)
		a.loadDisp32(x64R9, x64RDI, offCols+uint32(p.GroupCol2)*8)
		a.loadIdx8(x64RDX, x64R9, x64RSI)
		a.loadDisp32(x64R9, x64RDI, offHashKeys2Ptr)
		a.loadIdx8(x64RAX, x64R9, x64R11)
		a.cmpRR(x64RAX, x64RDX)
		matchJmp = a.jccRel32(x64CondE)
		missK2 = a.jmpRel32()
	} else {
		matchJmp = a.jccRel32(x64CondE)
	}

	nextProbe := len(a.b)
	if missK1 >= 0 {
		a.patchRel32(missK1, nextProbe)
		a.patchRel32(missK2, nextProbe)
	}
	// slot = (slot + 1) & (hashCap - 1)
	a.addImm1(x64R11)
	a.loadDisp32(x64RDX, x64RDI, offHashCap)
	a.movImm64(x64RAX, -1)
	a.addRR(x64RAX, x64RDX)
	a.andRR(x64R11, x64RAX)
	// step++; if step < hashCap goto probeHead (exact verifier-recognized pattern)
	a.addImm1(x64R10)
	a.cmpRR(x64R10, x64RDX)
	probeBack := a.jccRel32(x64CondB)
	a.patchRel32(probeBack, probeHead)

	// Table full -> fail-closed HashOverflow = 1.
	a.movImm64(x64RAX, 1)
	a.storeDisp32(x64RDI, x64RAX, offHashOverflow)
	jmpDone1 := a.jmpRel32()

	// Empty slot: insert (key, [key2], val, [min=val, max=val], count=1), increment HashGroups & record HashTouched.
	a.patchRel32(emptyJmp, len(a.b))
	a.loadDisp32(x64R9, x64RDI, offHashKeysPtr)
	a.storeIdx8(x64R9, x64R11, x64RCX)
	if p.HasGroupCol2 {
		a.loadDisp32(x64R9, x64RDI, offCols+uint32(p.GroupCol2)*8)
		a.loadIdx8(x64RAX, x64R9, x64RSI)
		a.loadDisp32(x64R9, x64RDI, offHashKeys2Ptr)
		a.storeIdx8(x64R9, x64R11, x64RAX)
	}
	a.loadNode(x64RAX, p.ValueNode)
	a.loadDisp32(x64R9, x64RDI, offHashSumsPtr)
	a.storeIdx8(x64R9, x64R11, x64RAX)
	if isMinMax {
		a.loadDisp32(x64R9, x64RDI, offHashMinsPtr)
		a.storeIdx8(x64R9, x64R11, x64RAX)
		a.loadDisp32(x64R9, x64RDI, offHashMaxsPtr)
		a.storeIdx8(x64R9, x64R11, x64RAX)
	}
	a.movImm64(x64RAX, 1)
	a.loadDisp32(x64R9, x64RDI, offHashCountsPtr)
	a.storeIdx8(x64R9, x64R11, x64RAX)
	// HashGroups++
	a.loadDisp32(x64RAX, x64RDI, offHashGroups)
	a.addImm1(x64RAX)
	a.storeDisp32(x64RDI, x64RAX, offHashGroups)
	// If HashTouchedPtr != 0 && HashTouchedLen < HashTouchedCap, write uint32(slot) to HashTouched[HashTouchedLen].
	// Always increment HashTouchedLen on new slot insertion (matches EvalInterpreted overflow detection).
	a.loadDisp32(x64RDX, x64RDI, offHashTouchedLen)
	a.loadDisp32(x64R9, x64RDI, offHashTouchedPtr)
	a.testRR(x64R9, x64R9)
	skipHT1 := a.jccRel32(x64CondE)
	a.loadDisp32(x64RAX, x64RDI, offHashTouchedCap)
	a.cmpRR(x64RDX, x64RAX)
	skipHT2 := a.jccRel32(x64CondAE)
	a.storeWIdx4(x64R9, x64RDX, x64R11)
	a.patchRel32(skipHT1, len(a.b))
	a.patchRel32(skipHT2, len(a.b))
	a.addImm1(x64RDX)
	a.storeDisp32(x64RDI, x64RDX, offHashTouchedLen)
	a.emitIncOutCount()
	jmpDone2 := a.jmpRel32()

	// Match: HashSums[slot] += val; [update Min/Max]; HashCounts[slot]++; OutCount++.
	a.patchRel32(matchJmp, len(a.b))
	a.loadNode(x64RAX, p.ValueNode)
	a.loadDisp32(x64R9, x64RDI, offHashSumsPtr)
	a.loadIdx8(x64RDX, x64R9, x64R11)
	a.addRR(x64RDX, x64RAX)
	a.storeIdx8(x64R9, x64R11, x64RDX)
	if isMinMax {
		a.loadDisp32(x64R9, x64RDI, offHashMinsPtr)
		a.loadIdx8(x64RDX, x64R9, x64R11)
		a.cmpRR(x64RAX, x64RDX)
		a.cmovCC(x64CondL, x64RDX, x64RAX)
		a.storeIdx8(x64R9, x64R11, x64RDX)
		a.loadDisp32(x64R9, x64RDI, offHashMaxsPtr)
		a.loadIdx8(x64RDX, x64R9, x64R11)
		a.cmpRR(x64RAX, x64RDX)
		a.cmovCC(x64CondG, x64RDX, x64RAX)
		a.storeIdx8(x64R9, x64R11, x64RDX)
	}
	a.loadDisp32(x64R9, x64RDI, offHashCountsPtr)
	a.loadIdx8(x64RAX, x64R9, x64R11)
	a.addImm1(x64RAX)
	a.storeIdx8(x64R9, x64R11, x64RAX)
	a.emitIncOutCount()

	nextRow := len(a.b)
	for _, j := range []int{skipFiltN, skipFiltF, skipVal, skipGrpN, skipGrp2N, jmpDone1, jmpDone2} {
		if j >= 0 {
			a.patchRel32(j, nextRow)
		}
	}

	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)

	a.patchRel32(earlyRet, len(a.b))
	if vp.UsesF64 {
		a.vzeroupper()
	}
	a.emit(0xC3)

	return a.finalize(VerifyAMD64HashCode, "amd64-hash")
}

func (a *x64Asm) emitApplyGroupedMultiAgg(p *Program) error {
	// Preconditions:
	//   RCX = destination slot (hash slot or dense group code)
	//   R10 = null mask bits 0..63, R11 = null mask bits 64..127
	// Clobbers: RAX, RDX, R9, XMM0, XMM1. Preserves: RCX, RSI, RDI, R8, R10, R11.
	for ai, agg := range p.Aggs {
		valsPtrOff := uint32(offHashAggValsPtr + ai*8)
		cntsPtrOff := uint32(offHashAggCountsPtr + ai*8)
		skipAgg := -1

		switch agg.Op {
		case AggCount:
			if agg.ValueNode >= 0 {
				a.getNull(x64RAX, int(agg.ValueNode))
				a.testRR(x64RAX, x64RAX)
				skipAgg = a.jccRel32(x64CondNE)
			}
			a.loadDisp32(x64R9, x64RDI, cntsPtrOff)
			a.loadIdx8(x64RAX, x64R9, x64RCX)
			a.addImm1(x64RAX)
			a.storeIdx8(x64R9, x64RCX, x64RAX)

		case AggSumI64:
			a.getNull(x64RAX, int(agg.ValueNode))
			a.testRR(x64RAX, x64RAX)
			skipAgg = a.jccRel32(x64CondNE)
			a.loadNode(x64RAX, int(agg.ValueNode))
			a.loadDisp32(x64R9, x64RDI, valsPtrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.addRR(x64RDX, x64RAX)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.loadDisp32(x64R9, x64RDI, cntsPtrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.addImm1(x64RDX)
			a.storeIdx8(x64R9, x64RCX, x64RDX)

		case AggMinI64, AggMaxI64:
			a.getNull(x64RAX, int(agg.ValueNode))
			a.testRR(x64RAX, x64RAX)
			skipAgg = a.jccRel32(x64CondNE)
			a.loadNode(x64RAX, int(agg.ValueNode))
			a.loadDisp32(x64R9, x64RDI, cntsPtrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.testRR(x64RDX, x64RDX)
			hasVal := a.jccRel32(x64CondNE)
			a.loadDisp32(x64R9, x64RDI, valsPtrOff)
			a.storeIdx8(x64R9, x64RCX, x64RAX)
			a.loadDisp32(x64R9, x64RDI, cntsPtrOff)
			a.movImm64(x64RDX, 1)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			doneFirst := a.jmpRel32()
			a.patchRel32(hasVal, len(a.b))
			a.loadDisp32(x64R9, x64RDI, valsPtrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.cmpRR(x64RAX, x64RDX)
			cond := x64CondL
			if agg.Op == AggMaxI64 {
				cond = x64CondG
			}
			a.cmovCC(cond, x64RDX, x64RAX)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.loadDisp32(x64R9, x64RDI, cntsPtrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.addImm1(x64RDX)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.patchRel32(doneFirst, len(a.b))

		case AggSumF64:
			a.getNull(x64RAX, int(agg.ValueNode))
			a.testRR(x64RAX, x64RAX)
			skipAgg = a.jccRel32(x64CondNE)
			a.loadNode(x64RAX, int(agg.ValueNode))
			a.loadDisp32(x64R9, x64RDI, cntsPtrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.testRR(x64RDX, x64RDX)
			hasVal := a.jccRel32(x64CondNE)
			// Match EvalInterpreted: cur = 0.0 when count == 0 (+0.0 + (-0.0) == +0.0).
			a.vpxor(0, 0, 0)
			a.vmovqFromGPR(1, x64RAX)
			a.vaddsd(0, 0, 1)
			a.vmovqToGPR(x64RAX, 0)
			a.loadDisp32(x64R9, x64RDI, valsPtrOff)
			a.storeIdx8(x64R9, x64RCX, x64RAX)
			a.loadDisp32(x64R9, x64RDI, cntsPtrOff)
			a.movImm64(x64RDX, 1)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			doneFirst := a.jmpRel32()
			a.patchRel32(hasVal, len(a.b))
			a.loadDisp32(x64R9, x64RDI, valsPtrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.vmovqFromGPR(0, x64RDX)
			a.vmovqFromGPR(1, x64RAX)
			a.vaddsd(0, 0, 1)
			a.vmovqToGPR(x64RDX, 0)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.loadDisp32(x64R9, x64RDI, cntsPtrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.addImm1(x64RDX)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.patchRel32(doneFirst, len(a.b))

		case AggMinF64, AggMaxF64:
			a.getNull(x64RAX, int(agg.ValueNode))
			a.testRR(x64RAX, x64RAX)
			skipAgg = a.jccRel32(x64CondNE)
			a.loadNode(x64RAX, int(agg.ValueNode))
			a.loadDisp32(x64R9, x64RDI, cntsPtrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.testRR(x64RDX, x64RDX)
			hasVal := a.jccRel32(x64CondNE)
			a.loadDisp32(x64R9, x64RDI, valsPtrOff)
			a.storeIdx8(x64R9, x64RCX, x64RAX)
			a.loadDisp32(x64R9, x64RDI, cntsPtrOff)
			a.movImm64(x64RDX, 1)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			doneFirst := a.jmpRel32()
			a.patchRel32(hasVal, len(a.b))
			a.loadDisp32(x64R9, x64RDI, valsPtrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.vmovqFromGPR(0, x64RDX)
			a.vmovqFromGPR(1, x64RAX)
			pred := uint8(1) // new < cur
			if agg.Op == AggMaxF64 {
				pred = 14 // new > cur
			}
			a.vcmpsd(1, 1, 0, pred)
			a.vmovqToGPR(x64RDX, 1)
			a.testRR(x64RDX, x64RDX)
			a.vmovqToGPR(x64RDX, 0) // VMOVQ preserves RFLAGS
			a.cmovCC(x64CondNE, x64RDX, x64RAX)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.loadDisp32(x64R9, x64RDI, cntsPtrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.addImm1(x64RDX)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.patchRel32(doneFirst, len(a.b))

		case AggArgMaxI64, AggArgMinI64:
			argRowsOff := uint32(offHashAggArgRowsPtr + ai*8)
			a.getNull(x64RAX, int(agg.ValueNode))
			a.testRR(x64RAX, x64RAX)
			skipAgg = a.jccRel32(x64CondNE)
			a.loadNode(x64RAX, int(agg.ValueNode))
			a.loadDisp32(x64R9, x64RDI, cntsPtrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.testRR(x64RDX, x64RDX)
			hasVal := a.jccRel32(x64CondNE)
			// First non-null score for this group.
			a.loadDisp32(x64R9, x64RDI, valsPtrOff)
			a.storeIdx8(x64R9, x64RCX, x64RAX)
			a.loadDisp32(x64R9, x64RDI, cntsPtrOff)
			a.movImm64(x64RDX, 1)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.loadDisp32(x64RAX, x64RDI, offRowBase)
			a.addRR(x64RAX, x64RSI)
			a.loadDisp32(x64R9, x64RDI, argRowsOff)
			a.storeIdx8(x64R9, x64RCX, x64RAX)
			doneFirst := a.jmpRel32()
			// Existing group: count++, compare score vs bestScore, tie-break lowest rowID.
			a.patchRel32(hasVal, len(a.b))
			a.addImm1(x64RDX)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.loadDisp32(x64R9, x64RDI, valsPtrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.cmpRR(x64RAX, x64RDX)
			tieJmp := a.jccRel32(x64CondE)
			worseCond := uint8(x64CondLE)
			if agg.Op == AggArgMinI64 {
				worseCond = x64CondGE
			}
			skipWorse := a.jccRel32(worseCond)
			// Strictly better score: update both val and argRow.
			a.storeIdx8(x64R9, x64RCX, x64RAX)
			a.loadDisp32(x64RAX, x64RDI, offRowBase)
			a.addRR(x64RAX, x64RSI)
			a.loadDisp32(x64R9, x64RDI, argRowsOff)
			a.storeIdx8(x64R9, x64RCX, x64RAX)
			doneBetter := a.jmpRel32()
			// Tied score: update argRow iff rowID < bestRow.
			a.patchRel32(tieJmp, len(a.b))
			a.loadDisp32(x64RAX, x64RDI, offRowBase)
			a.addRR(x64RAX, x64RSI)
			a.loadDisp32(x64R9, x64RDI, argRowsOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.cmpRR(x64RAX, x64RDX)
			skipTie := a.jccRel32(x64CondGE)
			a.storeIdx8(x64R9, x64RCX, x64RAX)
			endPos := len(a.b)
			a.patchRel32(doneFirst, endPos)
			a.patchRel32(skipWorse, endPos)
			a.patchRel32(doneBetter, endPos)
			a.patchRel32(skipTie, endPos)

		default:
			return ErrInvalidIR
		}

		if skipAgg >= 0 {
			a.patchRel32(skipAgg, len(a.b))
		}
	}
	return nil
}

// EmitAMD64HashMultiAgg compiles a verified SinkHashGroupMultiAgg program
// (1-col or 2-col composite GROUP BY, 1..MaxAggs mixed I64/F64 aggs, optional
// FilterNode, PREFETCHT0, HashTouched/HashGroups/HashOverflow) into AMD64
// machine code verified by VerifyAMD64HashCode.
func (vp *VerifiedProgram) EmitAMD64HashMultiAgg() ([]byte, error) {
	if vp == nil || vp.Program.Sink != SinkHashGroupMultiAgg {
		return nil, ErrInvalidIR
	}
	p := &vp.Program
	if len(p.Aggs) == 0 || len(p.Aggs) > MaxAggs {
		return nil, ErrInvalidIR
	}
	var a x64Asm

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

	skipFiltN, skipFiltF, skipGrpN, skipGrp2N := -1, -1, -1, -1
	if p.FilterNode >= 0 {
		a.getNull(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipFiltN = a.jccRel32(x64CondNE)
		a.loadNode(x64RAX, p.FilterNode)
		a.testRR(x64RAX, x64RAX)
		skipFiltF = a.jccRel32(x64CondE)
	}

	gc := uint32(p.GroupCol)
	skipGrpN = a.emitGroupNullCheck(gc)
	if p.HasGroupCol2 {
		skipGrp2N = a.emitGroupNullCheck(uint32(p.GroupCol2))
	}

	// Preserve node null masks across linear probing (offOutSum/offOutMin are unused by SinkHashGroupMultiAgg).
	a.storeDisp32(x64RDI, x64R10, offOutSum)
	if len(p.Nodes) > 64 {
		a.storeDisp32(x64RDI, x64R11, offOutMin)
	}

	// Load key into RCX, compute SplitMix64(key) [or SplitMix64(key ^ SplitMix64(key2))] & (hashCap-1) into R11.
	a.loadDisp32(x64R9, x64RDI, offCols+gc*8)
	a.loadIdx8(x64RCX, x64R9, x64RSI)
	if p.HasGroupCol2 {
		a.loadDisp32(x64R9, x64RDI, offCols+uint32(p.GroupCol2)*8)
		a.loadIdx8(x64RAX, x64R9, x64RSI)
		a.emitSplitMix64(x64RAX, x64RDX)
		a.xorRR(x64RAX, x64RCX)
		a.emitSplitMix64(x64RAX, x64RDX)
	} else {
		a.movRR(x64RAX, x64RCX)
		a.emitSplitMix64(x64RAX, x64RDX)
	}
	a.loadDisp32(x64RDX, x64RDI, offHashCap)
	a.movImm64(x64R10, -1)
	a.addRR(x64RDX, x64R10)
	a.andRR(x64RAX, x64RDX)
	a.movRR(x64R11, x64RAX) // slot
	a.xorRR(x64R10, x64R10) // step = 0

	// Prefetch initial HashKeys[slot] line while probing HashCounts[slot].
	a.loadDisp32(x64R9, x64RDI, offHashKeysPtr)
	a.prefetcht0SIB(x64R9, x64R11)

	probeHead := len(a.b)
	a.loadDisp32(x64R9, x64RDI, offHashCountsPtr)
	a.loadIdx8(x64RAX, x64R9, x64R11)
	a.testRR(x64RAX, x64RAX)
	emptyJmp := a.jccRel32(x64CondE)

	a.loadDisp32(x64R9, x64RDI, offHashKeysPtr)
	a.loadIdx8(x64RAX, x64R9, x64R11)
	a.cmpRR(x64RAX, x64RCX)
	matchJmp, missK1, missK2 := -1, -1, -1
	if p.HasGroupCol2 {
		missK1 = a.jccRel32(x64CondNE)
		a.loadDisp32(x64R9, x64RDI, offCols+uint32(p.GroupCol2)*8)
		a.loadIdx8(x64RDX, x64R9, x64RSI)
		a.loadDisp32(x64R9, x64RDI, offHashKeys2Ptr)
		a.loadIdx8(x64RAX, x64R9, x64R11)
		a.cmpRR(x64RAX, x64RDX)
		matchJmp = a.jccRel32(x64CondE)
		missK2 = a.jmpRel32()
	} else {
		matchJmp = a.jccRel32(x64CondE)
	}

	nextProbe := len(a.b)
	if missK1 >= 0 {
		a.patchRel32(missK1, nextProbe)
		a.patchRel32(missK2, nextProbe)
	}
	a.addImm1(x64R11)
	a.loadDisp32(x64RDX, x64RDI, offHashCap)
	a.movImm64(x64RAX, -1)
	a.addRR(x64RAX, x64RDX)
	a.andRR(x64R11, x64RAX)
	a.addImm1(x64R10)
	a.cmpRR(x64R10, x64RDX)
	probeBack := a.jccRel32(x64CondB)
	a.patchRel32(probeBack, probeHead)

	// Table full -> fail-closed HashOverflow = 1.
	a.movImm64(x64RAX, 1)
	a.storeDisp32(x64RDI, x64RAX, offHashOverflow)
	jmpOverflow := a.jmpRel32()

	// Empty slot: insert key(s), HashCounts[slot]=1, HashGroups++, HashTouched.
	a.patchRel32(emptyJmp, len(a.b))
	a.loadDisp32(x64R9, x64RDI, offHashKeysPtr)
	a.storeIdx8(x64R9, x64R11, x64RCX)
	if p.HasGroupCol2 {
		a.loadDisp32(x64R9, x64RDI, offCols+uint32(p.GroupCol2)*8)
		a.loadIdx8(x64RAX, x64R9, x64RSI)
		a.loadDisp32(x64R9, x64RDI, offHashKeys2Ptr)
		a.storeIdx8(x64R9, x64R11, x64RAX)
	}
	a.movImm64(x64RAX, 1)
	a.loadDisp32(x64R9, x64RDI, offHashCountsPtr)
	a.storeIdx8(x64R9, x64R11, x64RAX)
	a.loadDisp32(x64RAX, x64RDI, offHashGroups)
	a.addImm1(x64RAX)
	a.storeDisp32(x64RDI, x64RAX, offHashGroups)
	a.loadDisp32(x64RDX, x64RDI, offHashTouchedLen)
	a.loadDisp32(x64R9, x64RDI, offHashTouchedPtr)
	a.testRR(x64R9, x64R9)
	skipHT1 := a.jccRel32(x64CondE)
	a.loadDisp32(x64RAX, x64RDI, offHashTouchedCap)
	a.cmpRR(x64RDX, x64RAX)
	skipHT2 := a.jccRel32(x64CondAE)
	a.storeWIdx4(x64R9, x64RDX, x64R11)
	a.patchRel32(skipHT1, len(a.b))
	a.patchRel32(skipHT2, len(a.b))
	a.addImm1(x64RDX)
	a.storeDisp32(x64RDI, x64RDX, offHashTouchedLen)
	jmpEmptyApply := a.jmpRel32()

	// Match slot: HashCounts[slot]++.
	a.patchRel32(matchJmp, len(a.b))
	a.loadDisp32(x64R9, x64RDI, offHashCountsPtr)
	a.loadIdx8(x64RAX, x64R9, x64R11)
	a.addImm1(x64RAX)
	a.storeIdx8(x64R9, x64R11, x64RAX)

	// Shared multi-agg update: move slot to RCX and restore node null masks.
	a.patchRel32(jmpEmptyApply, len(a.b))
	a.movRR(x64RCX, x64R11)
	a.loadDisp32(x64R10, x64RDI, offOutSum)
	if len(p.Nodes) > 64 {
		a.loadDisp32(x64R11, x64RDI, offOutMin)
	} else {
		a.xorRR(x64R11, x64R11)
	}
	if err := a.emitApplyGroupedMultiAgg(p); err != nil {
		return nil, err
	}
	a.emitIncOutCount()

	nextRow := len(a.b)
	for _, j := range []int{skipFiltN, skipFiltF, skipGrpN, skipGrp2N, jmpOverflow} {
		if j >= 0 {
			a.patchRel32(j, nextRow)
		}
	}

	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)

	// Clear scratch slots so res.Sum/res.Min remain 0.
	a.xorRR(x64RAX, x64RAX)
	a.storeDisp32(x64RDI, x64RAX, offOutSum)
	if len(p.Nodes) > 64 {
		a.storeDisp32(x64RDI, x64RAX, offOutMin)
	}

	a.patchRel32(earlyRet, len(a.b))
	if vp.UsesF64 {
		a.vzeroupper()
	}
	a.emit(0xC3)

	return a.finalize(VerifyAMD64HashCode, "amd64-hash-multiagg")
}

// EmitAMD64GroupMultiAgg compiles a verified direct-indexed dense
// SinkGroupMultiAgg program (0..MaxGroups-1, zero hashing, single unsigned
// bounds check, optional FilterNode, 1..MaxAggs mixed I64/F64 aggs) into
// AMD64 machine code verified by VerifyAMD64Code (and also accepted by
// VerifyAMD64HashCode).
func (vp *VerifiedProgram) EmitAMD64GroupMultiAgg() ([]byte, error) {
	if vp == nil || vp.Program.Sink != SinkGroupMultiAgg {
		return nil, ErrInvalidIR
	}
	p := &vp.Program
	if len(p.Aggs) == 0 || len(p.Aggs) > MaxAggs || p.MaxGroups <= 0 || p.MaxGroups > MaxGroups {
		return nil, ErrInvalidIR
	}
	var a x64Asm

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

	gc := uint32(p.GroupCol)
	skipGrpN := a.emitGroupNullCheck(gc)

	a.loadDisp32(x64R9, x64RDI, offCols+gc*8)
	a.loadIdx8(x64RCX, x64R9, x64RSI)
	// Single unsigned bounds check rejects both g < 0 and g >= MaxGroups.
	a.movImm64(x64RDX, int64(p.MaxGroups))
	a.cmpRR(x64RCX, x64RDX)
	skipGrpR := a.jccRel32(x64CondAE)

	if err := a.emitApplyGroupedMultiAgg(p); err != nil {
		return nil, err
	}
	a.emitIncOutCount()

	nextRow := len(a.b)
	for _, j := range []int{skipFiltN, skipFiltF, skipGrpN, skipGrpR} {
		if j >= 0 {
			a.patchRel32(j, nextRow)
		}
	}

	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)

	a.patchRel32(earlyRet, len(a.b))
	if vp.UsesF64 {
		a.vzeroupper()
	}
	a.emit(0xC3)

	return a.finalize(VerifyAMD64Code, "amd64-group-multiagg")
}

// VerifyAMD64HashCode statically validates an AMD64 SinkHashGroupSum stream.
// Enforces caller-saved GPR allowlist, immutable RDI (argsPtr), instruction-
// boundary targets, sound pointer-provenance taint proof, and strictly two
// bounded backward branches: outer row loop (ADD RSI,1; CMP RSI,R8; JL) and
// inner probe loop (MOV RDX,[RDI+offHashCap]; ...; ADD R10,1; CMP R10,RDX; JB).
func VerifyAMD64HashCode(code []byte) error {
	if len(code) == 0 {
		return fmt.Errorf("%w: empty AMD64 hash stream", ErrVerifyRejected)
	}
	if code[len(code)-1] != 0xC3 {
		return fmt.Errorf("%w: AMD64 hash stream must end with RET", ErrVerifyRejected)
	}
	validTarget := make([]bool, len(code))
	offsetToIdx := make([]int, len(code))
	for i := range offsetToIdx {
		offsetToIdx[i] = -1
	}
	var insts []x64Inst
	usesAVX2 := false
	prevIncRSI, prevCmpRSI := -1, -1
	prevIncR10, prevCmpR10 := -1, -1
	rdxIsCap, rdxIsProbeCap, rdxIsStrViewLen, rdxIsStrViewBound := false, false, false, false
	outerBacks, probeBacks, probeSlotBacks, strViewBacks := 0, 0, 0, 0

	pos := 0
	for pos < len(code)-1 {
		start := pos
		validTarget[start] = true
		offsetToIdx[start] = len(insts)
		b0 := code[pos]
		if b0 == 0xC5 {
			if pos+3 > len(code)-1 || code[pos+1] != x64VZeroUpperB1 || code[pos+2] != x64VZeroUpperB2 {
				return fmt.Errorf("%w: pc=%d forbidden VEX2 instruction", ErrVerifyRejected, start)
			}
			insts = append(insts, x64Inst{pc: start, next: pos + 3, kind: x64KindVZeroUpper})
			pos += 3
			continue
		}
		if b0 == 0xC4 {
			inst, end, err := decodeX64VEX3(code, pos)
			if err != nil {
				return err
			}
			usesAVX2 = true
			if (inst.clobMask & (1 << x64RDX)) != 0 {
				rdxIsCap = false
				rdxIsProbeCap = false
				rdxIsStrViewLen = false
				rdxIsStrViewBound = false
			}
			insts = append(insts, inst)
			pos = end
			continue
		}
		if b0 == 0xE9 {
			if pos+5 > len(code) {
				return fmt.Errorf("%w: pc=%d truncated JMP", ErrVerifyRejected, start)
			}
			rel := int32(binary.LittleEndian.Uint32(code[pos+1 : pos+5]))
			t := pos + 5 + int(rel)
			if t <= start || t >= len(code) {
				return fmt.Errorf("%w: pc=%d invalid JMP target %d", ErrVerifyRejected, start, t)
			}
			insts = append(insts, x64Inst{pc: start, next: pos + 5, target: t, kind: x64KindJMP})
			pos += 5
			continue
		}
		if b0 == 0x0F && pos+6 <= len(code) && code[pos+1] >= 0x80 && code[pos+1] <= 0x8F {
			rel := int32(binary.LittleEndian.Uint32(code[pos+2 : pos+6]))
			t := pos + 6 + int(rel)
			if t < 0 || t >= len(code) {
				return fmt.Errorf("%w: pc=%d Jcc out of bounds %d", ErrVerifyRejected, start, t)
			}
			cond := code[pos+1] & 0x0F
			isBack := t <= start
			if isBack {
				if cond == x64CondL && prevCmpRSI == start-3 && prevIncRSI == start-7 {
					outerBacks++
				} else if cond == x64CondB && rdxIsCap && prevCmpR10 == start-3 && prevIncR10 == start-7 {
					probeBacks++
				} else if cond == x64CondB && rdxIsProbeCap && prevCmpR10 == start-3 && prevIncR10 == start-7 {
					probeSlotBacks++
				} else if cond == x64CondB && (rdxIsStrViewLen || rdxIsStrViewBound) && prevCmpR10 == start-3 && prevIncR10 == start-7 {
					strViewBacks++
				} else {
					return fmt.Errorf("%w: pc=%d unguarded backward branch", ErrVerifyRejected, start)
				}
				if outerBacks > 1 || probeBacks > 1 || probeSlotBacks > 16 || strViewBacks > 32 {
					return fmt.Errorf("%w: pc=%d excessive backward branches", ErrVerifyRejected, start)
				}
			}
			insts = append(insts, x64Inst{pc: start, next: pos + 6, target: t, kind: x64KindJcc, isBack: isBack})
			pos += 6
			continue
		}
		if b0 < 0x40 || b0 > 0x4F {
			return fmt.Errorf("%w: pc=%d forbidden AMD64 hash byte %#02x", ErrVerifyRejected, start, b0)
		}
		rexR, rexX, rexB := (b0>>2)&1, (b0>>1)&1, b0&1
		pos++
		if pos >= len(code)-1 {
			return fmt.Errorf("%w: pc=%d truncated REX", ErrVerifyRejected, start)
		}
		op := code[pos]
		pos++
		if op >= 0xB8 && op <= 0xBF {
			rd := (rexB << 3) | (op - 0xB8)
			if !x64AllowedReg(rd) || rd == x64RDI || pos+8 > len(code)-1 {
				return fmt.Errorf("%w: pc=%d bad mov imm64 dst R%d", ErrVerifyRejected, start, rd)
			}
			if rd == x64RDX {
				rdxIsCap = false
				rdxIsProbeCap = false
				rdxIsStrViewLen = false
				rdxIsStrViewBound = false
			}
			insts = append(insts, x64Inst{pc: start, next: pos + 8, kind: x64KindClobberReg, dst: rd, clobMask: 1 << rd})
			pos += 8
			continue
		}
		if op == 0x0F {
			if pos >= len(code)-1 {
				return fmt.Errorf("%w: pc=%d truncated 0F", ErrVerifyRejected, start)
			}
			op2 := code[pos]
			// BSWAP rd (0F C8..CF)
			if op2 >= 0xC8 && op2 <= 0xCF {
				rd := (rexB << 3) | (op2 - 0xC8)
				if !x64AllowedReg(rd) || rd == x64RDI {
					return fmt.Errorf("%w: pc=%d forbidden BSWAP R%d", ErrVerifyRejected, start, rd)
				}
				pos++
				if rd == x64RDX {
					rdxIsCap = false
					rdxIsProbeCap = false
					rdxIsStrViewLen = false
					rdxIsStrViewBound = false
				}
				insts = append(insts, x64Inst{pc: start, next: pos, kind: x64KindClobberReg, dst: rd, clobMask: 1 << rd})
				continue
			}
			if pos+2 > len(code)-1 {
				return fmt.Errorf("%w: pc=%d truncated 0F", ErrVerifyRejected, start)
			}
			mod := code[pos+1] >> 6
			reg := (rexR << 3) | ((code[pos+1] >> 3) & 7)
			rm := (rexB << 3) | (code[pos+1] & 7)
			if op2 == 0x18 {
				// PREFETCHT0 [R9 + idx*8] (0F 18 /1 + SIB, scale=3)
				if pos+3 > len(code)-1 {
					return fmt.Errorf("%w: pc=%d truncated PREFETCHT0", ErrVerifyRejected, start)
				}
				mbyte := code[pos+1]
				sib := code[pos+2]
				pos += 3
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				scale := sib >> 6
				if mod != 0 || reg != 1 || (mbyte&7) != 4 || base != x64R9 || !x64AllowedReg(idx) || scale != 3 {
					return fmt.Errorf("%w: pc=%d invalid PREFETCHT0 (mod=%d ext=%d base=R%d idx=R%d scale=%d)", ErrVerifyRejected, start, mod, reg, base, idx, scale)
				}
				insts = append(insts, x64Inst{pc: start, next: pos, kind: x64KindDerefSIB, src: base})
				continue
			}
			if (op2 == 0xB6 || op2 == 0xB7) && mod == 0 && (code[pos+1]&7) == 4 {
				// MOVZX r64, byte/word [R9 + idx*scale] (0F B6 / 0F B7 SIB)
				if pos+3 > len(code)-1 {
					return fmt.Errorf("%w: pc=%d truncated MOVZX SIB", ErrVerifyRejected, start)
				}
				sib := code[pos+2]
				pos += 3
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				scale := sib >> 6
				wantScale := byte(0)
				if op2 == 0xB7 {
					wantScale = 1
				}
				if !x64AllowedReg(reg) || reg == x64RDI || base != x64R9 || !x64AllowedReg(idx) || scale != wantScale {
					return fmt.Errorf("%w: pc=%d invalid MOVZX SIB (reg=R%d base=R%d idx=R%d scale=%d)", ErrVerifyRejected, start, reg, base, idx, scale)
				}
				insts = append(insts, x64Inst{pc: start, next: pos, kind: x64KindDerefSIB, src: base, dst: reg, clobMask: 1 << reg})
				if reg == x64RDX {
					rdxIsCap = false
					rdxIsProbeCap = false
					rdxIsStrViewLen = false
					rdxIsStrViewBound = false
				}
				continue
			}
			pos += 2
			if mod != 3 || !x64AllowedReg(reg) || !x64AllowedReg(rm) {
				return fmt.Errorf("%w: pc=%d invalid 0F modrm", ErrVerifyRejected, start)
			}
			var clob uint16
			switch {
			case op2 == 0xAF || (op2 >= 0x40 && op2 <= 0x4F) || op2 == 0xB6:
				if reg == x64RDI {
					return fmt.Errorf("%w: pc=%d writes RDI", ErrVerifyRejected, start)
				}
				clob = 1 << reg
			case op2 >= 0x90 && op2 <= 0x9F:
				if rm == x64RDI {
					return fmt.Errorf("%w: pc=%d SETcc writes RDI", ErrVerifyRejected, start)
				}
				clob = 1 << rm
			default:
				return fmt.Errorf("%w: pc=%d forbidden 0F op %#02x", ErrVerifyRejected, start, op2)
			}
			if (clob & (1 << x64RDX)) != 0 {
				if op2 == 0xAF && reg == x64RDX && rdxIsStrViewLen {
					rdxIsStrViewBound = true
					rdxIsStrViewLen = false
				} else {
					rdxIsStrViewLen = false
					rdxIsStrViewBound = false
				}
				rdxIsCap = false
				rdxIsProbeCap = false
			}
			insts = append(insts, x64Inst{pc: start, next: pos, kind: x64KindClobberReg, clobMask: clob})
			continue
		}
		if pos >= len(code)-1 {
			return fmt.Errorf("%w: pc=%d missing ModRM", ErrVerifyRejected, start)
		}
		m := code[pos]
		pos++
		mod := m >> 6
		reg := (rexR << 3) | ((m >> 3) & 7)
		rm := (rexB << 3) | (m & 7)
		inst := x64Inst{pc: start, kind: x64KindOther}
		switch op {
		case 0x01, 0x09, 0x21, 0x29, 0x31, 0x39, 0x85:
			if mod != 3 || !x64AllowedReg(reg) || !x64AllowedReg(rm) {
				return fmt.Errorf("%w: pc=%d invalid ALU reg", ErrVerifyRejected, start)
			}
			if op != 0x39 && op != 0x85 && rm == x64RDI {
				return fmt.Errorf("%w: pc=%d ALU writes RDI", ErrVerifyRejected, start)
			}
			if op == 0x01 {
				inst.kind, inst.dst, inst.src = x64KindAddRR, rm, reg
			} else if op != 0x39 && op != 0x85 {
				inst.kind, inst.clobMask = x64KindClobberReg, 1<<rm
			}
			if op != 0x39 && op != 0x85 && rm == x64RDX {
				rdxIsCap = false
				rdxIsProbeCap = false
				rdxIsStrViewLen = false
				rdxIsStrViewBound = false
			}
			if op == 0x39 && rm == x64RSI && reg == x64R8 {
				prevCmpRSI = start
			}
			if op == 0x39 && rm == x64R10 && reg == x64RDX {
				prevCmpR10 = start
			}
		case 0x83:
			if mod != 3 || ((m>>3)&7) != 0 || !x64AllowedReg(rm) || rm == x64RDI || pos >= len(code)-1 {
				return fmt.Errorf("%w: pc=%d invalid 0x83", ErrVerifyRejected, start)
			}
			imm := code[pos]
			pos++
			if rm == x64RSI && imm == 1 {
				prevIncRSI = start
			}
			if rm == x64R10 && imm == 1 {
				prevIncR10 = start
			}
			if rm == x64RDX {
				rdxIsCap = false
				rdxIsProbeCap = false
				rdxIsStrViewLen = false
				rdxIsStrViewBound = false
			}
			inst.kind, inst.clobMask = x64KindClobberReg, 1<<rm
		case 0xC1:
			sub := (m >> 3) & 7
			if mod != 3 || (sub != 4 && sub != 5 && sub != 7) || !x64AllowedReg(rm) || rm == x64RDI || pos >= len(code)-1 {
				return fmt.Errorf("%w: pc=%d invalid 0xC1", ErrVerifyRejected, start)
			}
			pos++
			if rm == x64RDX {
				rdxIsCap = false
				rdxIsProbeCap = false
				rdxIsStrViewLen = false
				rdxIsStrViewBound = false
			}
			inst.kind, inst.clobMask = x64KindClobberReg, 1<<rm
		case 0xD3:
			sub := (m >> 3) & 7
			if mod != 3 || (sub != 4 && sub != 5 && sub != 7) || !x64AllowedReg(rm) || rm == x64RDI {
				return fmt.Errorf("%w: pc=%d invalid 0xD3", ErrVerifyRejected, start)
			}
			if rm == x64RDX {
				rdxIsCap = false
				rdxIsProbeCap = false
				rdxIsStrViewLen = false
				rdxIsStrViewBound = false
			}
			inst.kind, inst.clobMask = x64KindClobberReg, 1<<rm
		case 0xF7:
			sub := (m >> 3) & 7
			if mod != 3 || (sub != 3 && sub != 5) || !x64AllowedReg(rm) || rm == x64RDI {
				return fmt.Errorf("%w: pc=%d invalid 0xF7", ErrVerifyRejected, start)
			}
			inst.kind = x64KindClobberReg
			if sub == 3 {
				inst.clobMask = 1 << rm
				if rm == x64RDX {
					rdxIsCap = false
					rdxIsProbeCap = false
					rdxIsStrViewLen = false
					rdxIsStrViewBound = false
				}
			} else {
				inst.clobMask = (1 << x64RAX) | (1 << x64RDX)
				rdxIsCap = false
				rdxIsProbeCap = false
				rdxIsStrViewLen = false
				rdxIsStrViewBound = false
			}
		case 0x8B, 0x89:
			if !x64AllowedReg(reg) {
				return fmt.Errorf("%w: pc=%d forbidden MOV reg R%d", ErrVerifyRejected, start, reg)
			}
			if mod == 3 {
				if !x64AllowedReg(rm) || (op == 0x89 && rm == x64RDI) || (op == 0x8B && reg == x64RDI) {
					return fmt.Errorf("%w: pc=%d forbidden MOV rm", ErrVerifyRejected, start)
				}
				inst.kind = x64KindMovRR
				if op == 0x8B {
					inst.dst, inst.src = reg, rm
				} else {
					inst.dst, inst.src = rm, reg
				}
				if inst.dst == x64RDX {
					rdxIsCap = false
					rdxIsProbeCap = false
					rdxIsStrViewLen = false
					rdxIsStrViewBound = false
				}
			} else if mod == 2 {
				if !x64AllowedReg(rm) || pos+4 > len(code)-1 {
					return fmt.Errorf("%w: pc=%d invalid MOV disp32", ErrVerifyRejected, start)
				}
				disp := binary.LittleEndian.Uint32(code[pos : pos+4])
				pos += 4
				if rm == x64RDI {
					if disp >= batchArgsSize || (op == 0x89 && disp < offOutCount) {
						return fmt.Errorf("%w: pc=%d forbidden args disp %d", ErrVerifyRejected, start, disp)
					}
					if op == 0x8B {
						if reg == x64RDI {
							return fmt.Errorf("%w: pc=%d load into RDI", ErrVerifyRejected, start)
						}
						inst.kind, inst.dst, inst.isPtrLoad = x64KindLoadArgs, reg, isArgsPtrOffset(disp)
						if reg == x64RDX {
							rdxIsCap = disp == offHashCap
							rdxIsProbeCap = isProbeSlotCapOffset(disp)
							rdxIsStrViewLen = isStrViewTargetLenOffset(disp) || isStrViewArenaLenOffset(disp)
							rdxIsStrViewBound = false
						}
					}
				} else if rm == x64R9 {
					inst.kind, inst.src = x64KindDerefR9, x64R9
					if op == 0x8B {
						if reg == x64RDI {
							return fmt.Errorf("%w: pc=%d load into RDI", ErrVerifyRejected, start)
						}
						inst.dst, inst.clobMask = reg, 1<<reg
						if reg == x64RDX {
							rdxIsCap = false
							rdxIsProbeCap = false
							rdxIsStrViewLen = false
							rdxIsStrViewBound = false
						}
					}
				} else {
					return fmt.Errorf("%w: pc=%d forbidden disp base R%d", ErrVerifyRejected, start, rm)
				}
			} else if mod == 0 && (m&7) == 4 {
				if pos >= len(code)-1 {
					return fmt.Errorf("%w: pc=%d missing SIB", ErrVerifyRejected, start)
				}
				sib := code[pos]
				pos++
				base, idx, scale := (rexB<<3)|(sib&7), (rexX<<3)|((sib>>3)&7), sib>>6
				if base != x64R9 || !x64AllowedReg(idx) || (scale != 2 && scale != 3) {
					return fmt.Errorf("%w: pc=%d forbidden SIB", ErrVerifyRejected, start)
				}
				inst.kind, inst.src = x64KindDerefSIB, base
				if op == 0x8B {
					if reg == x64RDI {
						return fmt.Errorf("%w: pc=%d SIB load into RDI", ErrVerifyRejected, start)
					}
					inst.dst, inst.clobMask = reg, 1<<reg
					if reg == x64RDX {
						rdxIsCap = false
						rdxIsProbeCap = false
						rdxIsStrViewLen = false
						rdxIsStrViewBound = false
					}
				}
			} else {
				return fmt.Errorf("%w: pc=%d unsupported MOV mod=%d", ErrVerifyRejected, start, mod)
			}
		default:
			return fmt.Errorf("%w: pc=%d forbidden AMD64 hash op %#02x", ErrVerifyRejected, start, op)
		}
		inst.next = pos
		insts = append(insts, inst)
	}

	if usesAVX2 {
		if len(code) < 4 ||
			code[len(code)-4] != x64VZeroUpperB0 ||
			code[len(code)-3] != x64VZeroUpperB1 ||
			code[len(code)-2] != x64VZeroUpperB2 {
			return fmt.Errorf("%w: AVX2 hash stream missing mandatory VZEROUPPER before RET", ErrVerifyRejected)
		}
	}

	retPC := len(code) - 1
	for _, ins := range insts {
		if (ins.kind == x64KindJMP || ins.kind == x64KindJcc) &&
			ins.target != retPC && (ins.target >= len(validTarget) || !validTarget[ins.target]) {
			return fmt.Errorf("%w: pc=%d target %d not on instruction boundary", ErrVerifyRejected, ins.pc, ins.target)
		}
	}
	if len(insts) > 0 {
		inMask := make([]uint16, len(insts))
		visited := make([]bool, len(insts))
		visited[0] = true
		changed := true
		for iter := 0; changed && iter < 64; iter++ {
			changed = false
			for i, ins := range insts {
				if !visited[i] {
					continue
				}
				m := inMask[i]
				switch ins.kind {
				case x64KindMovRR:
					if (m & (1 << ins.src)) != 0 {
						m |= 1 << ins.dst
					} else {
						m &^= 1 << ins.dst
					}
				case x64KindLoadArgs:
					if ins.isPtrLoad {
						m |= 1 << ins.dst
					} else {
						m &^= 1 << ins.dst
					}
				case x64KindAddRR:
					if ((m & (1 << ins.dst)) != 0) != ((m & (1 << ins.src)) != 0) {
						m |= 1 << ins.dst
					} else {
						m &^= 1 << ins.dst
					}
				case x64KindClobberReg, x64KindDerefR9, x64KindDerefSIB:
					m &^= ins.clobMask
				}
				prop := func(off int) {
					if off == retPC {
						return
					}
					ti := offsetToIdx[off]
					if ti < 0 {
						return
					}
					if !visited[ti] {
						visited[ti], inMask[ti], changed = true, m, true
					} else if nm := inMask[ti] & m; nm != inMask[ti] {
						inMask[ti], changed = nm, true
					}
				}
				switch ins.kind {
				case x64KindJMP:
					prop(ins.target)
				case x64KindJcc:
					prop(ins.next)
					prop(ins.target)
				default:
					prop(ins.next)
				}
			}
		}
		for i, ins := range insts {
			if visited[i] && (ins.kind == x64KindDerefR9 || ins.kind == x64KindDerefSIB) && (inMask[i]&(1<<ins.src)) == 0 {
				return fmt.Errorf("%w: pc=%d dereferences untrusted base R%d", ErrVerifyRejected, ins.pc, ins.src)
			}
		}
	}
	return nil
}
