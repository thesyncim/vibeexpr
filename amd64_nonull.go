package exprjit

import (
	"math"
)

// EmitAMD64NoNull compiles a verified Program assuming zero SQL NULLs across
// all input columns. Uses a linear-scan GPR allocator over the full
// callee-save-preserving register file ({RBX, R12, R13, R15, R10, R11, RAX, RCX, RDX}),
// hoisted column base pointers, strength reduction (LEA *3/*5/*9, IMUL imm32,
// ADD/SUB/CMP imm32), branchless SETcc/CMOVcc and SinkFilterIndices, and a
// 4x-unrolled main loop + 1x tail loop.
//
// Forbidden (never read or written): RSP(4), RBP(5), R14(g).
func (vp *VerifiedProgram) EmitAMD64NoNull() ([]byte, error) {
	if vp == nil {
		return nil, ErrInvalidIR
	}
	p := &vp.Program
	switch p.Sink {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount,
		SinkFilterIndices, SinkGroupCodeSum, SinkGroupMinMaxSumCount:
	default:
		return nil, ErrUnsupported
	}
	for i := range p.Nodes {
		if !isNoNullAllowedOp(p.Nodes[i].Op) {
			return nil, ErrUnsupported
		}
		if p.Nodes[i].Op == OpParamI64 && (p.Nodes[i].Imm < 0 || p.Nodes[i].Imm >= MaxParams) {
			return nil, ErrInvalidIR
		}
	}

	nodes := p.Nodes
	nNodes := len(nodes)
	isConst, constVal := foldNoNullConsts(nodes)

	// Detect whether any node needs scratch RAX/RCX/RDX/R9 (div/mod, bitset, shifts).
	hasDivMod := false
	usedCol := make([]bool, p.NumCols)
	for i, n := range nodes {
		if isConst[i] {
			continue
		}
		switch n.Op {
		case OpColRef:
			if int(n.Col) < p.NumCols {
				usedCol[n.Col] = true
			}
		case OpDivConst, OpModConst:
			if n.Imm != 1 && n.Imm != -1 {
				hasDivMod = true
			}
		}
	}

	// Register allocation plan:
	//   RDI = argsPtr (immutable)
	//   RSI = rowIdx
	//   R8  = rowCount (rowCount - 3 inside 4x unrolled main loop)
	//   R9  = scratch / spill base pointer
	//   R10 = hoisted outCount accumulator
	//   R11 = hoisted outSum accumulator (when SinkSumI64 / SinkMinMaxSumCount)
	//   RAX, RCX, RDX = ALU scratch
	//   Callee-saved pool: RBX, R12, R15 (safe for SIB base), R13 (values only, no mod=0 SIB base)
	//
	// First hoist up to 3 active column base pointers into RBX, R12, R15 so
	// loads are a single MOV reg, [colBase + RSI*8] with zero args reload!
	// Any remaining callee-saved regs (plus R13) hold SSA node values.
	colReg := make([]int8, p.NumCols)
	for c := range colReg {
		colReg[c] = -1
	}
	basePool := [...]uint8{x64RBX, x64R12, x64R15}
	baseUsed := 0
	for c := range p.NumCols {
		if usedCol[c] && baseUsed < len(basePool) {
			colReg[c] = int8(basePool[baseUsed])
			baseUsed++
		}
	}
	// Remaining callee-saved regs hold live SSA values across the whole row.
	var valPool []uint8
	for i := baseUsed; i < len(basePool); i++ {
		valPool = append(valPool, basePool[i])
	}
	valPool = append(valPool, x64R13)

	// Also if SinkFilterIndices and no div/mod, hoist OutIndices & RowBase if regs free?
	// Keep OutIndices/RowBase loaded on match or if free in valPool? For SinkFilterIndices
	// we never need OutSum (R11), so hoist OutIndices into R11!
	hoistOutIdx := p.Sink == SinkFilterIndices && !hasDivMod

	// Compute exact emission-schedule-order liveness so conjunct scheduling never
	// frees a register still live for a later-scheduled conjunct or value node.
	cp := p.buildConjunctPlan()
	type schedStep struct {
		isCheck     bool
		node        int
		conjunctIdx int
	}
	var steps []schedStep
	if cp != nil {
		for k := range cp.conjuncts {
			for _, ni := range cp.sched[k] {
				steps = append(steps, schedStep{node: ni})
			}
			steps = append(steps, schedStep{isCheck: true, conjunctIdx: k})
		}
		for _, ni := range cp.sched[len(cp.conjuncts)] {
			steps = append(steps, schedStep{node: ni})
		}
	} else {
		steps = make([]schedStep, nNodes)
		for ni := range nNodes {
			steps[ni] = schedStep{node: ni}
		}
	}
	sinkStep := len(steps)
	lastUseStep := make([]int, nNodes)
	for i := range lastUseStep {
		lastUseStep[i] = -1
	}
	if cp == nil && p.FilterNode >= 0 {
		lastUseStep[p.FilterNode] = sinkStep
	}
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount ||
		p.Sink == SinkGroupCodeSum || p.Sink == SinkGroupMinMaxSumCount {
		if p.ValueNode >= 0 {
			lastUseStep[p.ValueNode] = sinkStep
		}
	}
	for s := len(steps) - 1; s >= 0; s-- {
		st := steps[s]
		mark := func(u int32) {
			if u >= 0 && int(u) < nNodes && !isConst[u] && lastUseStep[u] < s {
				lastUseStep[u] = s
			}
		}
		if st.isCheck {
			ct := cp.conjuncts[st.conjunctIdx]
			if ct.bitset {
				mark(nodes[ct.node].A)
			} else {
				mark(int32(ct.node))
			}
			continue
		}
		i := st.node
		if lastUseStep[i] < 0 || isConst[i] {
			continue
		}
		nd := nodes[i]
		switch nd.Op {
		case OpColRef, OpConstI64, OpParamI64:
		case OpNeg, OpAbs, OpNot, OpCoalesce, OpInBitset64, OpDivConst, OpModConst, OpBitsetLookup, OpBitsetSlot, OpHashMix64:
			mark(nd.A)
		case OpBetween, OpSelect:
			mark(nd.A)
			mark(nd.B)
			mark(nd.C)
		default:
			mark(nd.A)
			mark(nd.B)
		}
	}

	// Assign each live non-const node to either a GPR in valPool or a spill slot.
	nodeReg := make([]int8, nNodes)
	for i := range nodeReg {
		nodeReg[i] = -1
	}
	freeMask := uint8((1 << uint(len(valPool))) - 1)
	allocValReg := func() int8 {
		for slot := range valPool {
			if (freeMask & (1 << uint(slot))) != 0 {
				freeMask &^= 1 << uint(slot)
				return int8(valPool[slot])
			}
		}
		return -1
	}
	freeValReg := func(r int8) {
		if r < 0 {
			return
		}
		for slot, vr := range valPool {
			if int8(vr) == r {
				freeMask |= 1 << uint(slot)
				return
			}
		}
	}
	anySpill := false
	// Pin all live OpParamI64 nodes before the forward walk so they remain live across the entire loop.
	for i, nd := range nodes {
		if nd.Op == OpParamI64 && lastUseStep[i] >= 0 {
			lastUseStep[i] = sinkStep + 1
			if r := allocValReg(); r >= 0 {
				nodeReg[i] = r
			} else {
				anySpill = true
			}
		}
	}
	for s, st := range steps {
		tryFree := func(u int32) {
			if u >= 0 && int(u) < nNodes && nodeReg[u] >= 0 && lastUseStep[u] == s {
				freeValReg(nodeReg[u])
			}
		}
		if st.isCheck {
			ct := cp.conjuncts[st.conjunctIdx]
			if ct.bitset {
				tryFree(nodes[ct.node].A)
			} else {
				tryFree(int32(ct.node))
			}
			continue
		}
		i := st.node
		if lastUseStep[i] < 0 || isConst[i] || nodes[i].Op == OpParamI64 {
			continue
		}
		nd := nodes[i]
		freeAfter := nd.Op == OpBetween || nd.Op == OpSelect
		if !freeAfter {
			switch nd.Op {
			case OpColRef, OpConstI64, OpParamI64:
			case OpNeg, OpAbs, OpNot, OpCoalesce, OpInBitset64, OpDivConst, OpModConst, OpBitsetLookup, OpBitsetSlot, OpHashMix64:
				tryFree(nd.A)
			default:
				tryFree(nd.A)
				tryFree(nd.B)
			}
		}
		if r := allocValReg(); r >= 0 {
			nodeReg[i] = r
		} else {
			anySpill = true
		}
		if freeAfter {
			tryFree(nd.A)
			tryFree(nd.B)
			tryFree(nd.C)
		}
	}

	var a x64Asm

	// loadNode loads node idx into dst (or returns its pinned GPR when preferDirect is true).
	loadNode := func(dst uint8, idx int) {
		if isConst[idx] {
			a.movImm64(dst, constVal[idx])
			return
		}
		if nodeReg[idx] >= 0 {
			if dst != uint8(nodeReg[idx]) {
				a.movRR(dst, uint8(nodeReg[idx]))
			}
			return
		}
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(dst, x64R9, uint32(idx*8))
	}
	loadNodeRef := func(idx int, scratch uint8) uint8 {
		if !isConst[idx] && nodeReg[idx] >= 0 {
			return uint8(nodeReg[idx])
		}
		loadNode(scratch, idx)
		return scratch
	}
	storeNode := func(idx int, src uint8) {
		if nodeReg[idx] >= 0 {
			if uint8(nodeReg[idx]) != src {
				a.movRR(uint8(nodeReg[idx]), src)
			}
			return
		}
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.storeDisp32(x64R9, src, uint32(idx*8))
	}
	dstReg := func(idx int, fallback uint8) uint8 {
		if nodeReg[idx] >= 0 {
			return uint8(nodeReg[idx])
		}
		return fallback
	}

	emitNode := func(i int) {
		if isConst[i] || lastUseStep[i] < 0 {
			return
		}
		n := nodes[i]
		switch n.Op {
		case OpColRef:
			dst := dstReg(i, x64RAX)
			if r := colReg[n.Col]; r >= 0 {
				a.loadIdx8(dst, uint8(r), x64RSI)
			} else {
				a.loadDisp32(x64R9, x64RDI, offCols+uint32(n.Col)*8)
				a.loadIdx8(dst, x64R9, x64RSI)
			}
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpParamI64:
			// Hoisted into its GPR or args.Spill[i] once before loop entry.
		case OpNeg:
			ra := loadNodeRef(int(n.A), x64RAX)
			dst := dstReg(i, x64RAX)
			if dst != ra {
				a.movRR(dst, ra)
			}
			a.negR(dst)
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpAbs:
			ra := loadNodeRef(int(n.A), x64RAX)
			a.movRR(x64RDX, ra)
			a.negR(x64RDX)
			a.testRR(ra, ra)
			dst := dstReg(i, x64RAX)
			if dst != ra {
				a.movRR(dst, ra)
			}
			a.cmovCC(x64CondL, dst, x64RDX)
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpMul:
			if isConst[n.B] || isConst[n.A] {
				vIdx, cIdx := int(n.A), int(n.B)
				if isConst[n.A] {
					vIdx, cIdx = int(n.B), int(n.A)
				}
				cv := constVal[cIdx]
				dst := dstReg(i, x64RAX)
				if cv == 0 {
					a.xorRR(dst, dst)
				} else if cv == 1 {
					ra := loadNodeRef(vIdx, dst)
					if dst != ra {
						a.movRR(dst, ra)
					}
				} else if cv == -1 {
					ra := loadNodeRef(vIdx, dst)
					if dst != ra {
						a.movRR(dst, ra)
					}
					a.negR(dst)
				} else if cv == 3 {
					ra := loadNodeRef(vIdx, x64RAX)
					a.leaAddScale(dst, ra, ra, 1)
				} else if cv == 5 {
					ra := loadNodeRef(vIdx, x64RAX)
					a.leaAddScale(dst, ra, ra, 2)
				} else if cv == 9 {
					ra := loadNodeRef(vIdx, x64RAX)
					a.leaAddScale(dst, ra, ra, 3)
				} else if cv > 0 && (cv&(cv-1)) == 0 {
					var sh uint8
					for (int64(1) << sh) != cv {
						sh++
					}
					ra := loadNodeRef(vIdx, dst)
					if dst != ra {
						a.movRR(dst, ra)
					}
					a.shlImm(dst, sh)
				} else if cv >= math.MinInt32 && cv <= math.MaxInt32 {
					ra := loadNodeRef(vIdx, x64RAX)
					a.imulImm(dst, ra, int32(cv))
				} else {
					ra := loadNodeRef(vIdx, x64RAX)
					a.movImm64(x64RCX, cv)
					if dst != ra {
						a.movRR(dst, ra)
					}
					a.imulRR(dst, x64RCX)
				}
				if nodeReg[i] < 0 {
					storeNode(i, dst)
				}
				return
			}
			ra := loadNodeRef(int(n.A), x64RAX)
			rb := loadNodeRef(int(n.B), x64RCX)
			dst := dstReg(i, x64RAX)
			if dst == rb && dst != ra {
				a.imulRR(dst, ra)
			} else {
				if dst != ra {
					a.movRR(dst, ra)
				}
				a.imulRR(dst, rb)
			}
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpShl, OpShr:
			ra := loadNodeRef(int(n.A), x64RAX)
			dst := dstReg(i, x64RAX)
			if isConst[n.B] {
				if dst != ra {
					a.movRR(dst, ra)
				}
				sh := uint8(constVal[n.B] & 63)
				if n.Op == OpShl {
					a.shlImm(dst, sh)
				} else {
					a.sarImm(dst, sh)
				}
			} else {
				// Load shift count BEFORE writing dst so dst aliasing n.B cannot clobber it.
				loadNode(x64RCX, int(n.B))
				if dst != ra {
					a.movRR(dst, ra)
				}
				if n.Op == OpShl {
					a.shlCL(dst)
				} else {
					a.sarCL(dst)
				}
			}
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpAdd:
			dst := dstReg(i, x64RAX)
			if isConst[n.B] || isConst[n.A] {
				vIdx, cIdx := int(n.A), int(n.B)
				if isConst[n.A] {
					vIdx, cIdx = int(n.B), int(n.A)
				}
				ra := loadNodeRef(vIdx, dst)
				if dst != ra {
					a.movRR(dst, ra)
				}
				a.addImm32(dst, constVal[cIdx])
			} else {
				ra := loadNodeRef(int(n.A), x64RAX)
				rb := loadNodeRef(int(n.B), x64RCX)
				if dst != ra && dst != rb {
					a.leaAddScale(dst, ra, rb, 0)
				} else if dst == rb && dst != ra {
					a.addRR(dst, ra)
				} else {
					a.addRR(dst, rb)
				}
			}
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpSub:
			dst := dstReg(i, x64RAX)
			if isConst[n.B] {
				ra := loadNodeRef(int(n.A), dst)
				if dst != ra {
					a.movRR(dst, ra)
				}
				a.subImm32(dst, constVal[n.B])
			} else {
				ra := loadNodeRef(int(n.A), x64RAX)
				rb := loadNodeRef(int(n.B), x64RCX)
				if dst == rb && dst != ra {
					a.movRR(x64RAX, ra)
					a.subRR(x64RAX, rb)
					a.movRR(dst, x64RAX)
				} else {
					if dst != ra {
						a.movRR(dst, ra)
					}
					a.subRR(dst, rb)
				}
			}
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpBitAnd, OpBitOr, OpBitXor:
			ra := loadNodeRef(int(n.A), x64RAX)
			rb := loadNodeRef(int(n.B), x64RCX)
			dst := dstReg(i, x64RAX)
			if dst == rb && dst != ra {
				switch n.Op {
				case OpBitAnd:
					a.andRR(dst, ra)
				case OpBitOr:
					a.orRR(dst, ra)
				case OpBitXor:
					a.xorRR(dst, ra)
				}
			} else {
				if dst != ra {
					a.movRR(dst, ra)
				}
				switch n.Op {
				case OpBitAnd:
					a.andRR(dst, rb)
				case OpBitOr:
					a.orRR(dst, rb)
				case OpBitXor:
					a.xorRR(dst, rb)
				}
			}
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpPrefixEq, OpPrefixLt:
			dst := dstReg(i, x64RAX)
			if isConst[n.B] && constVal[n.B] >= math.MinInt32 && constVal[n.B] <= math.MaxInt32 {
				ra := loadNodeRef(int(n.A), x64RAX)
				a.cmpImm32(ra, constVal[n.B])
			} else {
				ra := loadNodeRef(int(n.A), x64RAX)
				rb := loadNodeRef(int(n.B), x64RCX)
				a.cmpRR(ra, rb)
			}
			a.setCC(x64CondForCmp(n.Op), dst)
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpBetween:
			dst := dstReg(i, x64RAX)
			if isConst[n.B] && isConst[n.C] {
				lo, hi := constVal[n.B], constVal[n.C]
				if hi < lo {
					a.xorRR(dst, dst)
					if nodeReg[i] < 0 {
						storeNode(i, dst)
					}
					return
				}
				span := uint64(hi) - uint64(lo)
				if span < math.MaxUint64 {
					ra := loadNodeRef(int(n.A), x64RAX)
					a.movRR(x64RAX, ra)
					a.subImm32(x64RAX, lo)
					if span <= math.MaxInt32 {
						a.cmpImm32(x64RAX, int64(span))
					} else {
						a.movImm64(x64RCX, int64(span))
						a.cmpRR(x64RAX, x64RCX)
					}
					a.setCC(x64CondBE, dst)
					if nodeReg[i] < 0 {
						storeNode(i, dst)
					}
					return
				}
			}
			ra := loadNodeRef(int(n.A), x64RAX)
			rb := loadNodeRef(int(n.B), x64RCX)
			a.cmpRR(ra, rb)
			a.setCC(x64CondGE, x64RDX)
			rc := loadNodeRef(int(n.C), x64RCX)
			a.cmpRR(ra, rc)
			a.setCC(x64CondLE, dst)
			a.andRR(dst, x64RDX)
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpNot:
			ra := loadNodeRef(int(n.A), x64RAX)
			dst := dstReg(i, x64RAX)
			if dst != ra {
				a.movRR(dst, ra)
			}
			a.movImm64(x64RDX, 1)
			a.xorRR(dst, x64RDX)
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpAnd:
			ra := loadNodeRef(int(n.A), x64RAX)
			rb := loadNodeRef(int(n.B), x64RCX)
			dst := dstReg(i, x64RAX)
			if dst != ra && dst != rb {
				a.movRR(dst, ra)
				a.andRR(dst, rb)
			} else if dst == rb {
				a.andRR(dst, ra)
			} else {
				a.andRR(dst, rb)
			}
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpOr:
			ra := loadNodeRef(int(n.A), x64RAX)
			rb := loadNodeRef(int(n.B), x64RCX)
			dst := dstReg(i, x64RAX)
			if dst != ra && dst != rb {
				a.movRR(dst, ra)
				a.orRR(dst, rb)
			} else if dst == rb {
				a.orRR(dst, ra)
			} else {
				a.orRR(dst, rb)
			}
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpSelect:
			rd := loadNodeRef(int(n.A), x64RDX)
			a.testRR(rd, rd)
			rb := loadNodeRef(int(n.B), x64RAX)
			rc := loadNodeRef(int(n.C), x64RCX)
			dst := dstReg(i, x64RAX)
			if dst == rc && dst != rb {
				a.cmovCC(x64CondNE, dst, rb)
			} else {
				if dst != rb {
					a.movRR(dst, rb)
				}
				a.cmovCC(x64CondE, dst, rc)
			}
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpCoalesce:
			ra := loadNodeRef(int(n.A), x64RAX)
			storeNode(i, ra)
		case OpMin2, OpMax2:
			ra := loadNodeRef(int(n.A), x64RAX)
			rb := loadNodeRef(int(n.B), x64RCX)
			a.cmpRR(ra, rb)
			dst := dstReg(i, x64RAX)
			cond := x64CondG
			if n.Op == OpMax2 {
				cond = x64CondL
			}
			if dst == rb && dst != ra {
				inv := x64CondL
				if n.Op == OpMax2 {
					inv = x64CondG
				}
				a.cmovCC(inv, dst, ra)
			} else {
				if dst != ra {
					a.movRR(dst, ra)
				}
				a.cmovCC(cond, dst, rb)
			}
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		case OpDivConst, OpModConst:
			loadNode(x64RAX, int(n.A))
			a.emitMagicDivMod(x64RAX, n.Imm, n.Op == OpModConst)
			storeNode(i, x64RAX)
		case OpInBitset64:
			loadNode(x64RAX, int(n.A))
			a.subImm32(x64RAX, n.Imm)
			a.movRR(x64RCX, x64RAX)
			a.movImm64(x64RDX, int64(n.Mask))
			a.shrCL(x64RDX)
			a.movImm64(x64R9, 1)
			a.andRR(x64RDX, x64R9)
			a.xorRR(x64RCX, x64RCX)
			a.cmpImm32(x64RAX, 64)
			a.cmovCC(x64CondAE, x64RDX, x64RCX)
			storeNode(i, x64RDX)
		case OpBitsetLookup, OpBitsetSlot:
			ptrOff, bitsOff := uint32(offBitsetPtr), uint32(offBitsetBits)
			if n.Op == OpBitsetSlot {
				slot := int(n.Imm) & (MaxBitsets - 1)
				ptrOff = uint32(offBitsetSlotsPtr + slot*8)
				bitsOff = uint32(offBitsetSlotsBits + slot*8)
			}
			loadNode(x64RAX, int(n.A))
			a.loadDisp32(x64RDX, x64RDI, bitsOff)
			a.cmpRR(x64RAX, x64RDX)
			oob := a.jccRel32(x64CondAE)
			a.movRR(x64RCX, x64RAX)
			a.shrImm(x64RCX, 6)
			a.loadDisp32(x64R9, x64RDI, ptrOff)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.movRR(x64RCX, x64RAX)
			a.shrCL(x64RDX)
			a.movImm64(x64RCX, 1)
			a.andRR(x64RDX, x64RCX)
			doneP := a.jmpRel32()
			a.patchRel32(oob, len(a.b))
			a.xorRR(x64RDX, x64RDX)
			a.patchRel32(doneP, len(a.b))
			storeNode(i, x64RDX)
		case OpHashMix64:
			loadNode(x64RAX, int(n.A))
			a.emitSplitMix64(x64RAX, x64RCX)
			storeNode(i, x64RAX)
		case OpIsDistinctFrom:
			ra := loadNodeRef(int(n.A), x64RAX)
			rb := loadNodeRef(int(n.B), x64RCX)
			dst := dstReg(i, x64RAX)
			a.cmpRR(ra, rb)
			a.setCC(x64CondNE, dst)
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		}
	}

	emitRowBody := func() {
		var skipFixups []int
		if cp != nil {
			for k, ct := range cp.conjuncts {
				for _, i := range cp.sched[k] {
					emitNode(i)
				}
				if ct.bitset {
					n := nodes[ct.node]
					ptrOff, bitsOff := uint32(offBitsetPtr), uint32(offBitsetBits)
					if n.Op == OpBitsetSlot {
						slot := int(n.Imm) & (MaxBitsets - 1)
						ptrOff = uint32(offBitsetSlotsPtr + slot*8)
						bitsOff = uint32(offBitsetSlotsBits + slot*8)
					}
					loadNode(x64RAX, int(n.A))
					a.loadDisp32(x64RDX, x64RDI, bitsOff)
					a.cmpRR(x64RAX, x64RDX)
					oob := a.jccRel32(x64CondAE)
					a.movRR(x64RCX, x64RAX)
					a.shrImm(x64RCX, 6)
					a.loadDisp32(x64R9, x64RDI, ptrOff)
					a.loadIdx8(x64RDX, x64R9, x64RCX)
					a.movRR(x64RCX, x64RAX)
					a.shrCL(x64RDX)
					a.testImm32(x64RDX, 1)
					if ct.negate {
						skipFixups = append(skipFixups, a.jccRel32(x64CondNE))
						a.patchRel32(oob, len(a.b))
					} else {
						skipFixups = append(skipFixups, oob)
						skipFixups = append(skipFixups, a.jccRel32(x64CondE))
					}
					continue
				}
				rd := loadNodeRef(ct.node, x64RDX)
				a.testRR(rd, rd)
				if ct.negate {
					skipFixups = append(skipFixups, a.jccRel32(x64CondNE))
				} else {
					skipFixups = append(skipFixups, a.jccRel32(x64CondE))
				}
			}
			for _, i := range cp.sched[len(cp.conjuncts)] {
				emitNode(i)
			}
			a.movImm64(x64RDX, 1)
		} else {
			for i := range nodes {
				emitNode(i)
			}
			if p.FilterNode >= 0 {
				loadNode(x64RDX, p.FilterNode)
			} else {
				a.movImm64(x64RDX, 1)
			}
		}

		switch p.Sink {
		case SinkCount:
			a.addRR(x64R10, x64RDX)
		case SinkSumI64:
			a.addRR(x64R10, x64RDX)
			rv := loadNodeRef(p.ValueNode, x64RAX)
			if cp != nil {
				// All conjuncts already passed!
				a.addRR(x64R11, rv)
			} else {
				a.xorRR(x64RCX, x64RCX)
				a.testRR(x64RDX, x64RDX)
				a.cmovCC(x64CondNE, x64RCX, rv)
				a.addRR(x64R11, x64RCX)
			}
		case SinkMinMaxSumCount:
			if cp == nil {
				a.testRR(x64RDX, x64RDX)
			}
			skipMM := -1
			if cp == nil {
				skipMM = a.jccRel32(x64CondE)
			}
			rv := loadNodeRef(p.ValueNode, x64RAX)
			a.addRR(x64R11, rv)
			a.loadDisp32(x64RCX, x64RDI, offHasMin)
			a.testRR(x64RCX, x64RCX)
			hasInit := a.jccRel32(x64CondNE)
			a.storeDisp32(x64RDI, rv, offOutMin)
			a.storeDisp32(x64RDI, rv, offOutMax)
			a.movImm64(x64RCX, 1)
			a.storeDisp32(x64RDI, x64RCX, offHasMin)
			doneMM := a.jmpRel32()
			a.patchRel32(hasInit, len(a.b))
			a.loadDisp32(x64RCX, x64RDI, offOutMin)
			a.cmpRR(rv, x64RCX)
			a.cmovCC(x64CondL, x64RCX, rv)
			a.storeDisp32(x64RDI, x64RCX, offOutMin)
			a.loadDisp32(x64RCX, x64RDI, offOutMax)
			a.cmpRR(rv, x64RCX)
			a.cmovCC(x64CondG, x64RCX, rv)
			a.storeDisp32(x64RDI, x64RCX, offOutMax)
			a.patchRel32(doneMM, len(a.b))
			a.addImm1(x64R10)
			if skipMM >= 0 {
				a.patchRel32(skipMM, len(a.b))
			}
		case SinkFilterIndices:
			a.loadDisp32(x64RCX, x64RDI, offRowBase)
			a.addRR(x64RCX, x64RSI)
			if hoistOutIdx {
				a.storeWIdx4(x64R11, x64R10, x64RCX)
			} else {
				a.loadDisp32(x64R9, x64RDI, offOutIndices)
				a.storeWIdx4(x64R9, x64R10, x64RCX)
			}
			a.addRR(x64R10, x64RDX)
		case SinkGroupCodeSum:
			skipG := -1
			if cp == nil {
				a.testRR(x64RDX, x64RDX)
				skipG = a.jccRel32(x64CondE)
			}
			gc := uint32(p.GroupCol)
			if int(gc) < len(colReg) && colReg[gc] >= 0 {
				a.loadIdx8(x64RCX, uint8(colReg[gc]), x64RSI)
			} else {
				a.loadDisp32(x64R9, x64RDI, offCols+gc*8)
				a.loadIdx8(x64RCX, x64R9, x64RSI)
			}
			a.loadDisp32(x64RDX, x64RDI, offMaxGroups)
			a.cmpRR(x64RCX, x64RDX)
			skipR := a.jccRel32(x64CondAE)
			rv := loadNodeRef(p.ValueNode, x64RAX)
			a.loadDisp32(x64R9, x64RDI, offGroupSums)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.addRR(x64RDX, rv)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.loadDisp32(x64R9, x64RDI, offGroupCounts)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.addImm1(x64RDX)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.addImm1(x64R10)
			if skipG >= 0 {
				a.patchRel32(skipG, len(a.b))
			}
			a.patchRel32(skipR, len(a.b))
		case SinkGroupMinMaxSumCount:
			skipG := -1
			if cp == nil {
				a.testRR(x64RDX, x64RDX)
				skipG = a.jccRel32(x64CondE)
			}
			gc := uint32(p.GroupCol)
			if int(gc) < len(colReg) && colReg[gc] >= 0 {
				a.loadIdx8(x64RCX, uint8(colReg[gc]), x64RSI)
			} else {
				a.loadDisp32(x64R9, x64RDI, offCols+gc*8)
				a.loadIdx8(x64RCX, x64R9, x64RSI)
			}
			a.loadDisp32(x64RDX, x64RDI, offMaxGroups)
			a.cmpRR(x64RCX, x64RDX)
			skipR := a.jccRel32(x64CondAE)
			rv := loadNodeRef(p.ValueNode, x64RAX)
			a.loadDisp32(x64R9, x64RDI, offGroupSums)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.addRR(x64RDX, rv)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.loadDisp32(x64R9, x64RDI, offGroupCounts)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.testRR(x64RDX, x64RDX)
			hasGI := a.jccRel32(x64CondNE)
			a.loadDisp32(x64R9, x64RDI, offGroupMins)
			a.storeIdx8(x64R9, x64RCX, rv)
			a.loadDisp32(x64R9, x64RDI, offGroupMaxs)
			a.storeIdx8(x64R9, x64RCX, rv)
			doneGM := a.jmpRel32()
			a.patchRel32(hasGI, len(a.b))
			a.loadDisp32(x64R9, x64RDI, offGroupMins)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.cmpRR(rv, x64RDX)
			a.cmovCC(x64CondL, x64RDX, rv)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.loadDisp32(x64R9, x64RDI, offGroupMaxs)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.cmpRR(rv, x64RDX)
			a.cmovCC(x64CondG, x64RDX, rv)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.patchRel32(doneGM, len(a.b))
			a.loadDisp32(x64R9, x64RDI, offGroupCounts)
			a.loadIdx8(x64RDX, x64R9, x64RCX)
			a.addImm1(x64RDX)
			a.storeIdx8(x64R9, x64RCX, x64RDX)
			a.addImm1(x64R10)
			if skipG >= 0 {
				a.patchRel32(skipG, len(a.b))
			}
			a.patchRel32(skipR, len(a.b))
		}
		for _, fx := range skipFixups {
			a.patchRel32(fx, len(a.b))
		}
	}

	// Prologue: load rowCount (R8), outCount (R10), outSum/outIndices (R11).
	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.loadDisp32(x64R10, x64RDI, offOutCount)
	if hoistOutIdx {
		a.loadDisp32(x64R11, x64RDI, offOutIndices)
	} else {
		a.loadDisp32(x64R11, x64RDI, offOutSum)
	}
	// Hoist active column base pointers outside loop.
	for c := range p.NumCols {
		if colReg[c] >= 0 {
			a.loadDisp32(uint8(colReg[c]), x64RDI, offCols+uint32(c)*8)
		}
	}
	// Hoist runtime OpParamI64 slots once before the loop.
	for i, n := range nodes {
		if n.Op == OpParamI64 && lastUseStep[i] >= 0 {
			dst := dstReg(i, x64RAX)
			a.loadDisp32(dst, x64RDI, uint32(offParams+int(n.Imm)*8))
			if nodeReg[i] < 0 {
				storeNode(i, dst)
			}
		}
	}
	_ = anySpill
	a.xorRR(x64RSI, x64RSI)

	// 4x-unrolled main loop when rowCount >= 4 (guarded via R8 = rowCount - 3).
	a.cmpImm32(x64R8, 4)
	skipUnroll := a.jccRel32(x64CondL)
	a.subImm32(x64R8, 3)
	unrollHead := len(a.b)
	emitRowBody()
	a.addImm1(x64RSI)
	emitRowBody()
	a.addImm1(x64RSI)
	emitRowBody()
	a.addImm1(x64RSI)
	emitRowBody()
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	backUnroll := a.jccRel32(x64CondL)
	a.patchRel32(backUnroll, unrollHead)
	a.addImm32(x64R8, 3)
	a.patchRel32(skipUnroll, len(a.b))

	// 1x tail loop for remainder rows (0..3).
	a.cmpRR(x64RSI, x64R8)
	skipTail := a.jccRel32(x64CondGE)
	tailHead := len(a.b)
	emitRowBody()
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	backTail := a.jccRel32(x64CondL)
	a.patchRel32(backTail, tailHead)
	a.patchRel32(skipTail, len(a.b))

	// Epilogue: store hoisted accumulators back to batchArgs.
	a.storeDisp32(x64RDI, x64R10, offOutCount)
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		a.storeDisp32(x64RDI, x64R11, offOutSum)
	}
	a.patchRel32(earlyRet, len(a.b))
	a.emit(0xC3) // RET

	return a.finalize(VerifyAMD64Code, "amd64-nonull")
}

// foldNoNullConsts propagates constant values across a DAG assuming zero NULLs,
// reusing foldBinaryConst from the optimizer.
func foldNoNullConsts(nodes []Node) (isConst []bool, constVal []int64) {
	isConst = make([]bool, len(nodes))
	constVal = make([]int64, len(nodes))
	for i, n := range nodes {
		switch n.Op {
		case OpConstI64:
			isConst[i], constVal[i] = true, n.Imm
		case OpNeg:
			if isConst[n.A] {
				isConst[i], constVal[i] = true, -constVal[n.A]
			}
		case OpAbs:
			if isConst[n.A] {
				v := constVal[n.A]
				if v < 0 {
					v = -v
				}
				isConst[i], constVal[i] = true, v
			}
		case OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor, OpShl, OpShr, OpMin2, OpMax2:
			if isConst[n.A] && isConst[n.B] {
				if fv, ok := foldBinaryConst(n.Op, constVal[n.A], constVal[n.B]); ok {
					isConst[i], constVal[i] = true, fv
				}
			}
		case OpEq, OpNe, OpLt, OpLe, OpGt, OpGe:
			if isConst[n.A] && isConst[n.B] {
				va, vb := constVal[n.A], constVal[n.B]
				if (n.Op == OpEq && va == vb) || (n.Op == OpNe && va != vb) ||
					(n.Op == OpLt && va < vb) || (n.Op == OpLe && va <= vb) ||
					(n.Op == OpGt && va > vb) || (n.Op == OpGe && va >= vb) {
					constVal[i] = 1
				}
				isConst[i] = true
			}
		case OpBetween:
			if isConst[n.A] && isConst[n.B] && isConst[n.C] {
				if constVal[n.A] >= constVal[n.B] && constVal[n.A] <= constVal[n.C] {
					constVal[i] = 1
				}
				isConst[i] = true
			}
		case OpNot:
			if isConst[n.A] {
				if constVal[n.A] == 0 {
					constVal[i] = 1
				}
				isConst[i] = true
			}
		case OpAnd:
			if isConst[n.A] && isConst[n.B] {
				if constVal[n.A] != 0 && constVal[n.B] != 0 {
					constVal[i] = 1
				}
				isConst[i] = true
			}
		case OpOr:
			if isConst[n.A] && isConst[n.B] {
				if constVal[n.A] != 0 || constVal[n.B] != 0 {
					constVal[i] = 1
				}
				isConst[i] = true
			}
		case OpSelect:
			if isConst[n.A] {
				if constVal[n.A] != 0 && isConst[n.B] {
					isConst[i], constVal[i] = true, constVal[n.B]
				} else if constVal[n.A] == 0 && isConst[n.C] {
					isConst[i], constVal[i] = true, constVal[n.C]
				}
			}
		case OpCoalesce:
			if isConst[n.A] {
				isConst[i], constVal[i] = true, constVal[n.A]
			}
		case OpIsNull:
			isConst[i], constVal[i] = true, 0
		case OpIsNotNull:
			isConst[i], constVal[i] = true, 1
		case OpDivConst:
			if isConst[n.A] {
				isConst[i] = true
				if n.Imm == -1 {
					constVal[i] = -constVal[n.A]
				} else {
					constVal[i] = constVal[n.A] / n.Imm
				}
			}
		case OpModConst:
			if isConst[n.A] {
				isConst[i] = true
				if n.Imm != -1 {
					constVal[i] = constVal[n.A] % n.Imm
				}
			}
		}
	}
	return isConst, constVal
}
