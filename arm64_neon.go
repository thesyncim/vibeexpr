package exprjit

import "fmt"

// Statically verified ARM64 NEON 2-wide 64-bit SIMD fast-path emitter.
// Uses all 24 AAPCS64 caller-saved vector registers V0..V7 and V16..V31
// (never callee-saved V8..V15).
// Processes 4 rows per iteration (2 x 2-wide pairs) using LDR Q, STR Q,
// ADD.2D, SUB.2D, CMEQ.2D, CMGT.2D, CMGE.2D, CMHS.2D, AND.16B, ORR.16B,
// EOR.16B, BSL.16B, and finishes any trailing 0..3 rows with a scalar tail.

// a64VecPool lists the 24 caller-saved ARM64 NEON registers in allocation order.
// Fixed sink accumulators reserve from the top of the pool (V28..V31).
var a64VecPool = [24]uint32{
	0, 1, 2, 3, 4, 5, 6, 7,
	16, 17, 18, 19, 20, 21, 22, 23,
	24, 25, 26, 27, 28, 29, 30, 31,
}

func (a *a64Asm) ldrQOff(vd, rn, byteOff uint32) {
	imm := a.checkScaledOff("ldrQOff", byteOff, 4)
	a.emit(0x3DC00000 | (imm << 10) | ((rn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) strQOff(vd, rn, byteOff uint32) {
	imm := a.checkScaledOff("strQOff", byteOff, 4)
	a.emit(0x3D800000 | (imm << 10) | ((rn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) dup2D(vd, rn uint32) {
	a.emit(0x4E080C00 | ((rn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) umovD(rd, vn, lane uint32) {
	op := uint32(0x4E083C00)
	if lane == 1 {
		op = 0x4E183C00
	}
	a.emit(op | ((vn & 31) << 5) | (rd & 31))
}
func (a *a64Asm) neonAdd2D(vd, vn, vm uint32) {
	a.emit(0x4EE08400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonSub2D(vd, vn, vm uint32) {
	a.emit(0x6EE08400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmeq2D(vd, vn, vm uint32) {
	a.emit(0x6EE08C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmtst2D(vd, vn, vm uint32) {
	a.emit(0x4EE08C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmgt2D(vd, vn, vm uint32) {
	a.emit(0x4EE03400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmge2D(vd, vn, vm uint32) {
	a.emit(0x4EE03C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmhs2D(vd, vn, vm uint32) {
	a.emit(0x6EE03C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonNot16B(vd, vn uint32) {
	a.emit(0x6E205800 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonNeg2D(vd, vn uint32) {
	a.emit(0x6EE0B800 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonAbs2D(vd, vn uint32) {
	a.emit(0x4EE0B800 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonAnd16B(vd, vn, vm uint32) {
	a.emit(0x4E201C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonBic16B(vd, vn, vm uint32) {
	a.emit(0x4E601C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonShl2DImm(vd, vn, shift uint32) {
	if shift == 0 || shift > 63 {
		a.setErr(fmt.Errorf("%w: neonShl2DImm shift %d out of range [1..63]", ErrVerifyRejected, shift))
		return
	}
	a.emit(0x4F405400 | (shift << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonSshr2DImm(vd, vn, shift uint32) {
	if shift == 0 || shift > 63 {
		a.setErr(fmt.Errorf("%w: neonSshr2DImm shift %d out of range [1..63]", ErrVerifyRejected, shift))
		return
	}
	a.emit(0x4F000400 | ((128 - shift) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonOrr16B(vd, vn, vm uint32) {
	a.emit(0x4EA01C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonEor16B(vd, vn, vm uint32) {
	a.emit(0x6E201C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonBsl16B(vd, vn, vm uint32) {
	a.emit(0x6E601C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}

type betweenKind uint8

const (
	betweenGeneral  betweenKind = iota
	betweenSpan                 // unsigned (x - lo) <= (hi - lo), hi in C
	betweenSpanZero             // unsigned x <= hi, lo == 0 (B unused)
	betweenEq                   // x == lo, lo == hi (C unused)
	betweenFalse                // lo > hi (A, B, C unused)
)

func classifyBetween(nodes []Node, refCount []int, i int) betweenKind {
	n := nodes[i]
	if n.Op != OpBetween || nodes[n.B].Op != OpConstI64 || nodes[n.C].Op != OpConstI64 {
		return betweenGeneral
	}
	lo, hi := nodes[n.B].Imm, nodes[n.C].Imm
	if lo > hi {
		return betweenFalse
	}
	if lo == hi {
		return betweenEq
	}
	if lo == 0 {
		return betweenSpanZero
	}
	if refCount[n.C] == 1 {
		return betweenSpan
	}
	return betweenGeneral
}

type neonPlan struct {
	live            []bool
	loc             []int8        // pool index [0..poolSize-1], or -1 if dead/scalar-hoisted
	constScalarReg  []int8        // hoisted scalar reg X(8+r) for unpinned OpConstI64/OpParamI64, or -1
	betweenScr      []int8        // pool index scratch for general OpBetween, or -1
	betweenMode     []betweenKind // strength-reduction classification for OpBetween
	constScrA       []int8        // pool index scratch for first scalar-hoisted operand
	constScrB       []int8        // pool index scratch for second scalar-hoisted operand
	constInit       []int64
	usedCols        [MaxCols]bool
	colReg          [MaxCols]int8 // hoisted GPR X8..X15, or -1 if reloaded on demand
	sinkScrReg      int8          // pool index scratch for masked SinkSumI64 / SinkMinMaxSumCount
	mmScrReg        int8          // pool index scratch for SinkMinMaxSumCount CMGT/BSL
	vCnt2           int8          // optional pool index dual accumulator for pair 2 (-1 if unavailable)
	vSum2           int8          // optional pool index dual accumulator for pair 2 (-1 if unavailable)
	vMin2           int8          // optional pool index dual min accumulator for pair 2 (-1 if unavailable)
	vMax2           int8          // optional pool index dual max accumulator for pair 2 (-1 if unavailable)
	invertRootCount bool          // SinkCount over OpNe/OpIsDistinctFrom counts eq and subtracts from vecRows
	poolSize        int
}

func isNEONBroadcastNode(op Op) bool {
	return op == OpConstI64 || op == OpParamI64
}

func (vp *VerifiedProgram) planARM64NEON() (*neonPlan, string) {
	if vp == nil {
		return nil, "nil program"
	}
	p := &vp.Program
	nodes := p.Nodes
	poolSize := 0
	switch p.Sink {
	case SinkCount, SinkFilterBitmask:
		poolSize = 23 // a64VecPool[0..22]; [23]=V31 (vCnt)
	case SinkSumI64:
		poolSize = 22 // a64VecPool[0..21]; [22]=V30 (vSum), [23]=V31 (vCnt)
	case SinkMinMaxSumCount:
		poolSize = 20 // a64VecPool[0..19]; [20]=V28 (vMax), [21]=V29 (vMin), [22]=V30 (vSum), [23]=V31 (vCnt)
	case SinkFilterIndices:
		poolSize = 24 // a64VecPool[0..23]; no vector accumulators needed
	case SinkProjectI64:
		if p.FilterNode >= 0 {
			return nil, "ProjectI64 with FilterNode is not SIMD-eligible"
		}
		poolSize = 24 // a64VecPool[0..23]; no vector accumulators needed
	default:
		sm, ok := LookupSinkMeta(p.Sink)
		if ok {
			return nil, fmt.Sprintf("unsupported sink %s", sm.Name)
		}
		return nil, fmt.Sprintf("unsupported sink %d", p.Sink)
	}

	// Compute refCounts over reachable nodes first so classifyBetween can
	// identify single-use upper-bound constants before final liveness pruning.
	reach := make([]bool, len(nodes))
	refCount := make([]int, len(nodes))
	var markReach func(idx int)
	markReach = func(idx int) {
		if idx < 0 || idx >= len(nodes) {
			return
		}
		refCount[idx]++
		if reach[idx] {
			return
		}
		reach[idx] = true
		n := nodes[idx]
		arity := opMeta[n.Op].Arity
		if arity >= 1 {
			markReach(int(n.A))
		}
		if arity >= 2 {
			markReach(int(n.B))
		}
		if arity >= 3 {
			markReach(int(n.C))
		}
	}
	if p.FilterNode >= 0 {
		markReach(p.FilterNode)
	}
	usesVal := p.ValueNode >= 0 && (p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount || p.Sink == SinkProjectI64)
	if usesVal {
		markReach(p.ValueNode)
	}

	betweenMode := make([]betweenKind, len(nodes))
	for i, n := range nodes {
		if reach[i] && n.Op == OpBetween {
			betweenMode[i] = classifyBetween(nodes, refCount, i)
		}
	}

	live := make([]bool, len(nodes))
	liveRef := make([]int, len(nodes))
	var usedCols [MaxCols]bool
	var markLive func(idx int)
	markLive = func(idx int) {
		if idx < 0 || idx >= len(nodes) {
			return
		}
		liveRef[idx]++
		if live[idx] {
			return
		}
		live[idx] = true
		n := nodes[idx]
		if n.Op == OpColRef {
			usedCols[n.Col] = true
		}
		if n.Op == OpBetween {
			switch betweenMode[idx] {
			case betweenFalse:
				return
			case betweenEq:
				markLive(int(n.A))
				markLive(int(n.B))
				return
			case betweenSpanZero:
				markLive(int(n.A))
				markLive(int(n.C))
				return
			}
		}
		if n.Op == OpShl || n.Op == OpShr {
			if n.B >= 0 && int(n.B) < len(nodes) && nodes[n.B].Op == OpConstI64 {
				markLive(int(n.A))
				return
			}
		}
		arity := opMeta[n.Op].Arity
		if arity >= 1 {
			markLive(int(n.A))
		}
		if arity >= 2 {
			markLive(int(n.B))
		}
		if arity >= 3 {
			markLive(int(n.C))
		}
	}
	if p.FilterNode >= 0 {
		markLive(p.FilterNode)
	}
	if usesVal {
		markLive(p.ValueNode)
	}

	constInit := make([]int64, len(nodes))
	var liveConsts []int
	for i, n := range nodes {
		if !live[i] {
			continue
		}
		switch n.Op {
		case OpColRef, OpConstI64, OpParamI64, OpNeg, OpAbs, OpAdd, OpSub, OpBitAnd, OpBitOr, OpBitXor,
			OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpAnd, OpOr, OpNot, OpSelect, OpBetween,
			OpIsDistinctFrom, OpCoalesce, OpIsNull, OpIsNotNull, OpPrefixEq, OpPrefixLt:
		case OpShl, OpShr:
			if n.B < 0 || int(n.B) >= len(nodes) || nodes[n.B].Op != OpConstI64 {
				return nil, "variable shift not supported in NEON"
			}
		default:
			om, ok := LookupOpMeta(n.Op)
			if ok {
				return nil, fmt.Sprintf("unsupported op %s", om.Name)
			}
			return nil, fmt.Sprintf("unsupported op %d", n.Op)
		}
		if isNEONBroadcastNode(n.Op) {
			if n.Op == OpConstI64 {
				constInit[i] = n.Imm
			}
			liveConsts = append(liveConsts, i)
		}
	}
	for i, n := range nodes {
		if live[i] && n.Op == OpBetween && betweenMode[i] == betweenSpan {
			constInit[n.C] = int64(uint64(nodes[n.C].Imm) - uint64(nodes[n.B].Imm))
		}
	}

	var colReg [MaxCols]int8
	for c := range colReg {
		colReg[c] = -1
	}
	var nextColGPR uint8
	for c := range p.NumCols {
		if usedCols[c] && nextColGPR < 8 {
			colReg[c] = int8(8 + nextColGPR)
			nextColGPR++
		}
	}
	var freeScalarRegs []int8
	for r := nextColGPR; r < 8; r++ {
		freeScalarRegs = append(freeScalarRegs, int8(r))
	}

	constPrio := make([]int, len(liveConsts))
	copy(constPrio, liveConsts)
	isSinkConst := func(idx int) bool {
		return (p.FilterNode >= 0 && idx == p.FilterNode) || (usesVal && idx == p.ValueNode)
	}
	for i := 1; i < len(constPrio); i++ {
		key := constPrio[i]
		keySink := isSinkConst(key)
		keyRef := liveRef[key]
		j := i - 1
		for j >= 0 {
			cur := constPrio[j]
			curSink := isSinkConst(cur)
			if curSink && !keySink {
				break
			}
			if curSink == keySink && liveRef[cur] >= keyRef {
				break
			}
			constPrio[j+1] = cur
			j--
		}
		constPrio[j+1] = key
	}

	minPin := 0
	for _, ci := range liveConsts {
		if isSinkConst(ci) {
			minPin++
		}
	}

	tryAlloc := func(pinLimit int) (*neonPlan, bool) {
		if pinLimit > len(constPrio) {
			pinLimit = len(constPrio)
		}
		if len(constPrio)-pinLimit > len(freeScalarRegs) {
			return nil, false
		}
		constPinned := make([]bool, len(nodes))
		constScalarReg := make([]int8, len(nodes))
		for i := range constScalarReg {
			constScalarReg[i] = -1
		}
		for k, ci := range constPrio {
			if k < pinLimit {
				constPinned[ci] = true
			} else {
				constScalarReg[ci] = freeScalarRegs[k-pinLimit]
			}
		}

		lastUse := make([]int, len(nodes))
		for i := range lastUse {
			lastUse[i] = -1
		}
		touch := func(opIdx, cur int) {
			if opIdx >= 0 && lastUse[opIdx] < cur {
				lastUse[opIdx] = cur
			}
		}
		for i, n := range nodes {
			if !live[i] {
				continue
			}
			if isNEONBroadcastNode(n.Op) {
				if constPinned[i] {
					lastUse[i] = len(nodes) + 1
				}
				continue
			}
			lastUse[i] = i
			if n.Op == OpBetween {
				switch betweenMode[i] {
				case betweenFalse:
					continue
				case betweenEq:
					touch(int(n.A), i)
					touch(int(n.B), i)
					continue
				case betweenSpanZero:
					touch(int(n.A), i)
					touch(int(n.C), i)
					continue
				}
			}
			if n.Op == OpShl || n.Op == OpShr {
				touch(int(n.A), i)
				continue
			}
			arity := opMeta[n.Op].Arity
			if arity >= 1 {
				touch(int(n.A), i)
			}
			if arity >= 2 {
				touch(int(n.B), i)
			}
			if arity >= 3 {
				touch(int(n.C), i)
			}
		}
		if p.FilterNode >= 0 && lastUse[p.FilterNode] < len(nodes) {
			lastUse[p.FilterNode] = len(nodes)
		}
		if usesVal && lastUse[p.ValueNode] < len(nodes) {
			lastUse[p.ValueNode] = len(nodes)
		}

		loc := make([]int8, len(nodes))
		betweenScr := make([]int8, len(nodes))
		constScrA := make([]int8, len(nodes))
		constScrB := make([]int8, len(nodes))
		for i := range loc {
			loc[i] = -1
			betweenScr[i] = -1
			constScrA[i] = -1
			constScrB[i] = -1
		}
		var owner [24]int
		for r := range owner {
			owner[r] = -1
		}
		freeMask := uint32((1 << uint(poolSize)) - 1)
		takeFree := func() int {
			for r := range poolSize {
				if freeMask&(1<<uint(r)) != 0 {
					return r
				}
			}
			return -1
		}

		for _, ci := range constPrio[:pinLimit] {
			picked := takeFree()
			if picked < 0 {
				return nil, false
			}
			freeMask &^= 1 << uint(picked)
			owner[picked] = ci
			loc[ci] = int8(picked)
		}

		for i, n := range nodes {
			if !live[i] || isNEONBroadcastNode(n.Op) {
				continue
			}
			canReuseAtI := n.Op != OpBetween && n.Op != OpSelect
			canReuseBetweenA := n.Op == OpBetween && (betweenMode[i] == betweenSpan || betweenMode[i] == betweenSpanZero || betweenMode[i] == betweenEq)
			for r := range poolSize {
				o := owner[r]
				if o < 0 {
					continue
				}
				isOp := false
				if canReuseAtI {
					arity := opMeta[n.Op].Arity
					isOp = (arity >= 1 && int32(o) == n.A) ||
						(arity >= 2 && int32(o) == n.B) ||
						(arity >= 3 && int32(o) == n.C)
				} else if canReuseBetweenA && int32(o) == n.A {
					isOp = true
				}
				if lastUse[o] < i || (lastUse[o] == i && isOp) {
					owner[r] = -1
					freeMask |= 1 << uint(r)
				}
			}
			picked := takeFree()
			if picked < 0 {
				return nil, false
			}
			freeMask &^= 1 << uint(picked)
			owner[picked] = i
			loc[i] = int8(picked)

			isScalarConst := func(idx int32) bool {
				return idx >= 0 && constScalarReg[idx] >= 0
			}
			needScr := func(exclude int8) (int8, bool) {
				for r := range poolSize {
					if freeMask&(1<<uint(r)) != 0 && int8(r) != exclude {
						return int8(r), true
					}
				}
				return -1, false
			}

			switch n.Op {
			case OpNeg, OpAbs, OpNot, OpCoalesce, OpShl, OpShr:
				if isScalarConst(n.A) {
					return nil, false
				}
			case OpIsNull, OpIsNotNull:
			case OpBetween:
				bm := betweenMode[i]
				if bm != betweenFalse && isScalarConst(n.A) {
					return nil, false
				}
				if bm == betweenGeneral {
					scr := takeFree()
					if scr < 0 {
						return nil, false
					}
					betweenScr[i] = int8(scr)
					if isScalarConst(n.B) && loc[i] == loc[n.A] {
						s, ok := needScr(betweenScr[i])
						if !ok {
							return nil, false
						}
						constScrA[i] = s
					}
				} else if bm == betweenSpanZero || bm == betweenEq {
					constIdx := n.C
					if bm == betweenEq {
						constIdx = n.B
					}
					if isScalarConst(constIdx) {
						if loc[i] != loc[n.A] {
							constScrA[i] = loc[i]
						} else {
							s, ok := needScr(-1)
							if !ok {
								return nil, false
							}
							constScrA[i] = s
						}
					}
				} else if bm == betweenSpan {
					if isScalarConst(n.B) || isScalarConst(n.C) {
						s, ok := needScr(-1)
						if !ok {
							if isScalarConst(n.B) && !isScalarConst(n.C) && loc[i] != loc[n.A] {
								constScrA[i] = loc[i]
							} else {
								return nil, false
							}
						} else {
							constScrA[i] = s
						}
					}
				}
			case OpSelect:
				if isScalarConst(n.A) {
					return nil, false
				}
				if isScalarConst(n.B) {
					s, ok := needScr(-1)
					if !ok {
						return nil, false
					}
					constScrA[i] = s
				}
				if isScalarConst(n.C) {
					s, ok := needScr(constScrA[i])
					if !ok {
						return nil, false
					}
					constScrB[i] = s
				}
			default:
				arity := opMeta[n.Op].Arity
				if arity == 2 {
					sA := isScalarConst(n.A)
					sB := isScalarConst(n.B)
					if sA && sB {
						s, ok := needScr(-1)
						if !ok {
							return nil, false
						}
						constScrA[i] = loc[i]
						constScrB[i] = s
					} else if sA || sB {
						other := n.B
						if sB {
							other = n.A
						}
						if loc[i] != loc[other] {
							constScrA[i] = loc[i]
						} else {
							s, ok := needScr(-1)
							if !ok {
								return nil, false
							}
							constScrA[i] = s
						}
					}
				}
			}
		}

		var usedVecMask uint32
		for i, lv := range live {
			if !lv {
				continue
			}
			if loc[i] >= 0 {
				usedVecMask |= 1 << uint(loc[i])
			}
			if betweenScr[i] >= 0 {
				usedVecMask |= 1 << uint(betweenScr[i])
			}
			if constScrA[i] >= 0 {
				usedVecMask |= 1 << uint(constScrA[i])
			}
			if constScrB[i] >= 0 {
				usedVecMask |= 1 << uint(constScrB[i])
			}
		}

		sinkScrReg := int8(-1)
		if (p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount) && p.FilterNode >= 0 {
			for r := range poolSize {
				o := owner[r]
				if o < 0 || (lastUse[o] < len(nodes) && !isNEONBroadcastNode(nodes[o].Op)) {
					sinkScrReg = int8(r)
					break
				}
			}
			if sinkScrReg < 0 {
				sinkScrReg = loc[p.FilterNode]
			}
			if sinkScrReg >= 0 {
				usedVecMask |= 1 << uint(sinkScrReg)
			}
		}

		mmScrReg := int8(-1)
		if p.Sink == SinkMinMaxSumCount {
			for r := range poolSize {
				o := owner[r]
				if o < 0 || (lastUse[o] < len(nodes) && !isNEONBroadcastNode(nodes[o].Op) && int8(r) != sinkScrReg) {
					mmScrReg = int8(r)
					break
				}
			}
			if mmScrReg < 0 {
				return nil, false
			}
			usedVecMask |= 1 << uint(mmScrReg)
		}

		vCnt2, vSum2, vMin2, vMax2 := int8(-1), int8(-1), int8(-1), int8(-1)
		if p.Sink == SinkCount || p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
			for r := range poolSize {
				if usedVecMask&(1<<uint(r)) != 0 {
					continue
				}
				if p.FilterNode >= 0 && vCnt2 < 0 {
					vCnt2 = int8(r)
				} else if (p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount) && vSum2 < 0 {
					vSum2 = int8(r)
				} else if p.Sink == SinkMinMaxSumCount && vMin2 < 0 {
					vMin2 = int8(r)
				} else if p.Sink == SinkMinMaxSumCount && vMax2 < 0 {
					vMax2 = int8(r)
				}
			}
			if vMin2 < 0 || vMax2 < 0 {
				vMin2, vMax2 = -1, -1
			}
		}
		invertRootCount := false
		if p.Sink == SinkCount && p.FilterNode >= 0 {
			rop := nodes[p.FilterNode].Op
			if rop == OpNe || rop == OpIsDistinctFrom {
				invertRootCount = true
			}
		}

		return &neonPlan{
			live:            live,
			loc:             loc,
			constScalarReg:  constScalarReg,
			betweenScr:      betweenScr,
			betweenMode:     betweenMode,
			constScrA:       constScrA,
			constScrB:       constScrB,
			constInit:       constInit,
			usedCols:        usedCols,
			colReg:          colReg,
			sinkScrReg:      sinkScrReg,
			mmScrReg:        mmScrReg,
			vCnt2:           vCnt2,
			vSum2:           vSum2,
			vMin2:           vMin2,
			vMax2:           vMax2,
			invertRootCount: invertRootCount,
			poolSize:        poolSize,
		}, true
	}

	startPin := poolSize
	if startPin > len(constPrio) {
		startPin = len(constPrio)
	}
	for pin := startPin; pin >= minPin; pin-- {
		if pl, ok := tryAlloc(pin); ok {
			return pl, ""
		}
	}
	return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
}

// EligibleForARM64NEON reports whether vp can be compiled to the pure-register
// 2-wide ARM64 NEON fast loop (caller-saved V0..V7, V16..V31; zero spills).
func EligibleForARM64NEON(vp *VerifiedProgram) bool {
	_, reason := vp.planARM64NEON()
	return reason == ""
}

// EmitARM64NEON compiles an eligible NOT-NULL VerifiedProgram into a verified
// 4-row unrolled (2 x 2-wide) 64-bit ARM64 NEON loop (V0..V7, V16..V31; zero
// spills) with a scalar tail for trailing 0..3 rows.
func (vp *VerifiedProgram) EmitARM64NEON() ([]uint32, []byte, error) {
	pl, reason := vp.planARM64NEON()
	if reason != "" {
		return nil, nil, fmt.Errorf("%w: %s", ErrUnsupported, reason)
	}
	p := &vp.Program
	nodes := p.Nodes
	var a a64Asm

	// Register plan:
	//   X0 = argsPtr (immutable)
	//   X1 = rowIdx
	//   X2 = rowCount
	//   X3, X4, X5 = scratch
	//   X6 = outCount (scalar accumulator)
	//   X7 = outSum (Sum/MinMax) | outI64Ptr (ProjectI64) | 4-row nibble (FilterBitmask/FilterIndices)
	//   X8..X15 = hoisted column base pointers / scalar-hoisted constants / optional bitAcc
	//   V0..V7, V16..V27 = allocated SSA node vectors
	//   V28 = vMax (MinMax), V29 = vMin (MinMax), V30 = vSum (Sum/MinMax), V31 = vCnt
	const (
		regCnt    uint32 = 6
		regSum    uint32 = 7
		regOutPtr uint32 = 7
		regNibble uint32 = 7
		vMax      uint32 = 28
		vMin      uint32 = 29
		vSum      uint32 = 30
		vCnt      uint32 = 31
	)
	vreg := func(slot int8) uint32 {
		return a64VecPool[slot]
	}

	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.ldrOff(regCnt, a64Args, offOutCount)
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		a.ldrOff(regSum, a64Args, offOutSum)
	} else if p.Sink == SinkProjectI64 {
		a.ldrOff(regOutPtr, a64Args, offOutI64Ptr)
	}
	a.movZ(a64Row, 0, 0)

	usesVecCnt := p.Sink == SinkCount || p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount || p.Sink == SinkFilterBitmask
	if usesVecCnt {
		a.neonEor16B(vCnt, vCnt, vCnt)
		if pl.vCnt2 >= 0 {
			a.neonEor16B(vreg(pl.vCnt2), vreg(pl.vCnt2), vreg(pl.vCnt2))
		}
	}
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		a.neonEor16B(vSum, vSum, vSum)
		if pl.vSum2 >= 0 {
			a.neonEor16B(vreg(pl.vSum2), vreg(pl.vSum2), vreg(pl.vSum2))
		}
	}
	if p.Sink == SinkMinMaxSumCount {
		// Seed lane min/max with identity sentinels; merged with args.OutMin/OutMax only when vecMatched > 0.
		a.loadImm64(a64TmpA, 0x7FFFFFFFFFFFFFFF) // MaxInt64
		a.dup2D(vMin, a64TmpA)
		if pl.vMin2 >= 0 {
			a.dup2D(vreg(pl.vMin2), a64TmpA)
		}
		a.loadImm64(a64TmpA, -1<<63) // MinInt64
		a.dup2D(vMax, a64TmpA)
		if pl.vMax2 >= 0 {
			a.dup2D(vreg(pl.vMax2), a64TmpA)
		}
	}

	// Skip 4-row unrolled NEON loop if RowCount < 4 (scalar tail handles 0..3).
	a.cmpImm(a64Count, 4)
	skipVec4 := a.pos()
	a.bCond(a64CondLT, 0)

	// Track which X8..X15 regs are used by columns or scalar-hoisted constants.
	var usedGPR uint8
	for c := range p.NumCols {
		if pl.colReg[c] >= 0 {
			usedGPR |= 1 << uint(pl.colReg[c]-8)
			a.ldrOff(uint32(pl.colReg[c]), a64Args, offCols+uint32(c)*8)
		}
	}
	for i, n := range nodes {
		if !pl.live[i] || !isNEONBroadcastNode(n.Op) {
			continue
		}
		if pl.loc[i] >= 0 {
			if n.Op == OpParamI64 {
				a.ldrOff(a64TmpA, a64Args, uint32(offParams+n.Imm*8))
			} else {
				a.loadImm64(a64TmpA, pl.constInit[i])
			}
			a.dup2D(vreg(pl.loc[i]), a64TmpA)
		} else if pl.constScalarReg[i] >= 0 {
			usedGPR |= 1 << uint(pl.constScalarReg[i])
			if n.Op == OpParamI64 {
				a.ldrOff(uint32(8+pl.constScalarReg[i]), a64Args, uint32(offParams+n.Imm*8))
			} else {
				a.loadImm64(uint32(8+pl.constScalarReg[i]), pl.constInit[i])
			}
		}
	}

	// Optional 64-bit word accumulator in a free X8..X15 reg for SinkFilterBitmask.
	regBitAcc := int8(-1)
	if p.Sink == SinkFilterBitmask {
		for r := range 8 {
			if usedGPR&(1<<uint(r)) == 0 {
				regBitAcc = int8(8 + r)
				a.movZ(uint32(regBitAcc), 0, 0)
				break
			}
		}
	}

	matVec := func(opIdx int32, scr int8) uint32 {
		if pl.loc[opIdx] >= 0 {
			return vreg(pl.loc[opIdx])
		}
		v := vreg(scr)
		a.dup2D(v, uint32(8+pl.constScalarReg[opIdx]))
		return v
	}

	binOps := func(n Node, scrA, scrB int8) (uint32, uint32) {
		va := matVec(n.A, scrA)
		bScr := scrA
		if pl.loc[n.A] < 0 {
			bScr = scrB
		}
		return va, matVec(n.B, bScr)
	}

	var colRowPtr [MaxCols]int8
	for c := range colRowPtr {
		colRowPtr[c] = -1
	}
	outRowPtr := int8(-1)
	numUsedCols := 0
	for c := range p.NumCols {
		if pl.usedCols[c] {
			numUsedCols++
		}
	}
	totalPtrs := numUsedCols
	if p.Sink == SinkProjectI64 {
		totalPtrs++
	}
	nextPtrReg := uint32(a64TmpA)
	if totalPtrs > 3 || p.Sink == SinkFilterBitmask || p.Sink == SinkFilterIndices {
		// Reserve a64TmpA (X3) as scratch for uncached columns and nibble packing.
		nextPtrReg = a64TmpB
	}
	for c := range p.NumCols {
		if pl.colReg[c] >= 0 && nextPtrReg <= a64TmpC {
			colRowPtr[c] = int8(nextPtrReg)
			nextPtrReg++
		}
	}
	if p.Sink == SinkProjectI64 && nextPtrReg <= a64TmpC {
		outRowPtr = int8(nextPtrReg)
	}

	emitNEONPair := func(rowOff uint32) {
		for i, n := range nodes {
			if !pl.live[i] || isNEONBroadcastNode(n.Op) {
				continue
			}
			vd := vreg(pl.loc[i])
			scrA := pl.constScrA[i]
			scrB := pl.constScrB[i]
			switch n.Op {
			case OpColRef:
				if colRowPtr[n.Col] >= 0 {
					a.ldrQOff(vd, uint32(colRowPtr[n.Col]), rowOff*8)
				} else if pl.colReg[n.Col] >= 0 {
					a.addLSL(a64TmpA, uint32(pl.colReg[n.Col]), a64Row, 3)
					a.ldrQOff(vd, a64TmpA, rowOff*8)
				} else {
					a.ldrOff(a64TmpA, a64Args, offCols+uint32(n.Col)*8)
					a.addLSL(a64TmpA, a64TmpA, a64Row, 3)
					a.ldrQOff(vd, a64TmpA, rowOff*8)
				}
			case OpShl, OpShr:
				va := vreg(pl.loc[n.A])
				sh := uint32(uint64(nodes[n.B].Imm) & 63)
				if sh == 0 {
					if vd != va {
						a.neonOrr16B(vd, va, va)
					}
				} else if n.Op == OpShl {
					a.neonShl2DImm(vd, va, sh)
				} else {
					a.neonSshr2DImm(vd, va, sh)
				}
			case OpNeg:
				a.neonNeg2D(vd, vreg(pl.loc[n.A]))
			case OpAbs:
				a.neonAbs2D(vd, vreg(pl.loc[n.A]))
			case OpCoalesce:
				va := vreg(pl.loc[n.A])
				if vd != va {
					a.neonOrr16B(vd, va, va)
				}
			case OpIsNull:
				a.neonEor16B(vd, vd, vd)
			case OpIsNotNull:
				a.neonCmeq2D(vd, vd, vd)
			case OpAdd:
				va, vb := binOps(n, scrA, scrB)
				a.neonAdd2D(vd, va, vb)
			case OpSub:
				va, vb := binOps(n, scrA, scrB)
				a.neonSub2D(vd, va, vb)
			case OpBitAnd, OpAnd:
				va, vb := binOps(n, scrA, scrB)
				a.neonAnd16B(vd, va, vb)
			case OpBitOr, OpOr:
				va, vb := binOps(n, scrA, scrB)
				a.neonOrr16B(vd, va, vb)
			case OpBitXor:
				va, vb := binOps(n, scrA, scrB)
				a.neonEor16B(vd, va, vb)
			case OpNot:
				a.neonNot16B(vd, vreg(pl.loc[n.A]))
			case OpEq, OpPrefixEq:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmeq2D(vd, va, vb)
			case OpNe, OpIsDistinctFrom:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmeq2D(vd, va, vb)
				if !(pl.invertRootCount && i == p.FilterNode) {
					a.neonNot16B(vd, vd)
				}
			case OpGt:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmgt2D(vd, va, vb)
			case OpLt:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmgt2D(vd, vb, va)
			case OpGe:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmge2D(vd, va, vb)
			case OpLe:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmge2D(vd, vb, va)
			case OpPrefixLt:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmhs2D(vd, va, vb)
				a.neonNot16B(vd, vd)
			case OpBetween:
				switch pl.betweenMode[i] {
				case betweenFalse:
					a.neonEor16B(vd, vd, vd)
				case betweenEq:
					va := vreg(pl.loc[n.A])
					vb := matVec(n.B, scrA)
					a.neonCmeq2D(vd, va, vb)
				case betweenSpanZero:
					va := vreg(pl.loc[n.A])
					vc := matVec(n.C, scrA)
					a.neonCmhs2D(vd, vc, va)
				case betweenSpan:
					va := vreg(pl.loc[n.A])
					vb := matVec(n.B, scrA)
					a.neonSub2D(vd, va, vb)
					vc := matVec(n.C, scrA)
					a.neonCmhs2D(vd, vc, vd)
				default:
					vScr := vreg(pl.betweenScr[i])
					va := vreg(pl.loc[n.A])
					vc := matVec(n.C, pl.betweenScr[i])
					a.neonCmge2D(vScr, vc, va)
					bScr := pl.loc[i]
					if pl.loc[i] == pl.loc[n.A] {
						bScr = scrA
					}
					vb := matVec(n.B, bScr)
					a.neonCmge2D(vd, va, vb)
					a.neonAnd16B(vd, vd, vScr)
				}
			case OpSelect:
				va := vreg(pl.loc[n.A])
				vb := matVec(n.B, scrA)
				vc := matVec(n.C, scrB)
				a.neonOrr16B(vd, va, va)
				a.neonBsl16B(vd, vb, vc)
			}
		}

		switch p.Sink {
		case SinkProjectI64:
			if outRowPtr >= 0 {
				a.strQOff(vreg(pl.loc[p.ValueNode]), uint32(outRowPtr), rowOff*8)
			} else {
				a.addLSL(a64TmpA, regOutPtr, a64Row, 3)
				a.strQOff(vreg(pl.loc[p.ValueNode]), a64TmpA, rowOff*8)
			}
		case SinkFilterBitmask, SinkFilterIndices:
			if p.FilterNode >= 0 {
				vf := vreg(pl.loc[p.FilterNode])
				if p.Sink == SinkFilterBitmask {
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
				if p.Sink == SinkFilterBitmask {
					a.addImm(regCnt, regCnt, 4)
				}
			}
		default:
			curCnt := vCnt
			curSum := vSum
			curMin := vMin
			curMax := vMax
			if rowOff == 2 {
				if pl.vCnt2 >= 0 {
					curCnt = vreg(pl.vCnt2)
				}
				if pl.vSum2 >= 0 {
					curSum = vreg(pl.vSum2)
				}
				if pl.vMin2 >= 0 {
					curMin = vreg(pl.vMin2)
				}
				if pl.vMax2 >= 0 {
					curMax = vreg(pl.vMax2)
				}
			}
			if p.FilterNode >= 0 {
				vf := vreg(pl.loc[p.FilterNode])
				a.neonSub2D(curCnt, curCnt, vf)
				if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
					vv := vreg(pl.loc[p.ValueNode])
					vScr := vreg(pl.sinkScrReg)
					if p.Sink == SinkMinMaxSumCount {
						// Update min/max BEFORE clobbering vf if vScr aliases vf.
						vMM := vreg(pl.mmScrReg)
						a.neonCmgt2D(vMM, curMin, vv)
						a.neonAnd16B(vMM, vMM, vf)
						a.neonBsl16B(vMM, vv, curMin)
						a.neonOrr16B(curMin, vMM, vMM)
						a.neonCmgt2D(vMM, vv, curMax)
						a.neonAnd16B(vMM, vMM, vf)
						a.neonBsl16B(vMM, vv, curMax)
						a.neonOrr16B(curMax, vMM, vMM)
					}
					a.neonAnd16B(vScr, vf, vv)
					a.neonAdd2D(curSum, curSum, vScr)
				}
			} else {
				if rowOff == 0 {
					a.addImm(regCnt, regCnt, 4)
				}
				if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
					vv := vreg(pl.loc[p.ValueNode])
					a.neonAdd2D(curSum, curSum, vv)
					if p.Sink == SinkMinMaxSumCount {
						vMM := vreg(pl.mmScrReg)
						a.neonCmgt2D(vMM, curMin, vv)
						a.neonBsl16B(vMM, vv, curMin)
						a.neonOrr16B(curMin, vMM, vMM)
						a.neonCmgt2D(vMM, vv, curMax)
						a.neonBsl16B(vMM, vv, curMax)
						a.neonOrr16B(curMax, vMM, vMM)
					}
				}
			}
		}
	}

	// 4-row unrolled NEON loop (2 x 2-wide pairs).
	vec4Head := a.pos()
	for c := range p.NumCols {
		if colRowPtr[c] >= 0 {
			a.addLSL(uint32(colRowPtr[c]), uint32(pl.colReg[c]), a64Row, 3)
		}
	}
	if outRowPtr >= 0 {
		a.addLSL(uint32(outRowPtr), regOutPtr, a64Row, 3)
	}
	emitNEONPair(0)
	emitNEONPair(2)

	if p.Sink == SinkFilterBitmask {
		if regBitAcc >= 0 {
			a.lslv(a64TmpB, regNibble, a64Row)
			a.orr(uint32(regBitAcc), uint32(regBitAcc), a64TmpB)
			a.addImm(a64TmpA, a64Row, 4)
			a.lslImm(a64TmpB, a64TmpA, 58)
			skipFlush := a.pos()
			a.cbnz(a64TmpB, 0)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.ldrOff(a64TmpC, a64Args, offOutBitmaskPtr)
			a.strIdx8(uint32(regBitAcc), a64TmpC, a64TmpB)
			a.movZ(uint32(regBitAcc), 0, 0)
			a.patchCBNZ(skipFlush, a64TmpB, a.pos())
		} else {
			skipZero := a.pos()
			a.cbz(regNibble, 0)
			a.ldrOff(a64TmpC, a64Args, offOutBitmaskPtr)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.ldrIdx8(a64TmpA, a64TmpC, a64TmpB)
			a.lslv(a64TmpB, regNibble, a64Row)
			a.orr(a64TmpA, a64TmpA, a64TmpB)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.strIdx8(a64TmpA, a64TmpC, a64TmpB)
			a.patchCBZ(skipZero, regNibble, a.pos())
		}
	} else if p.Sink == SinkFilterIndices {
		// Fast zero-mask skip: predicted-taken for low-selectivity filters.
		skipEmit := -1
		if p.FilterNode >= 0 {
			skipEmit = a.pos()
			a.cbz(regNibble, 0)
		}
		a.ldrOff(a64TmpC, a64Args, offOutIndices)
		a.ldrOff(a64TmpA, a64Args, offRowBase)
		a.add(a64TmpA, a64TmpA, a64Row)
		if p.FilterNode >= 0 {
			for k := range uint32(4) {
				a.strWIdx4(a64TmpA, a64TmpC, regCnt)
				a.ubfx1(a64TmpB, regNibble, k)
				a.add(regCnt, regCnt, a64TmpB)
				if k < 3 {
					a.addImm(a64TmpA, a64TmpA, 1)
				}
			}
		} else {
			for k := range uint32(4) {
				a.strWIdx4(a64TmpA, a64TmpC, regCnt)
				a.addImm(regCnt, regCnt, 1)
				if k < 3 {
					a.addImm(a64TmpA, a64TmpA, 1)
				}
			}
		}
		if skipEmit >= 0 {
			a.patchCBZ(skipEmit, regNibble, a.pos())
		}
	}

	// Verified 4-row advance tail: ADD X1, X1, #4; ADD X3, X1, #3; CMP X3, X2; B.LT
	a.addImm(a64Row, a64Row, 4)
	a.addImm(a64TmpA, a64Row, 3)
	a.cmp(a64TmpA, a64Count)
	a.bCond(a64CondLT, vec4Head-a.pos())

	if p.Sink == SinkFilterBitmask && regBitAcc >= 0 {
		skipFinal := a.pos()
		a.cbz(uint32(regBitAcc), 0)
		a.lsrImm(a64TmpB, a64Row, 6)
		a.ldrOff(a64TmpC, a64Args, offOutBitmaskPtr)
		a.strIdx8(uint32(regBitAcc), a64TmpC, a64TmpB)
		a.patchCBZ(skipFinal, uint32(regBitAcc), a.pos())
	}

	if usesVecCnt {
		if pl.vCnt2 >= 0 {
			a.neonAdd2D(vCnt, vCnt, vreg(pl.vCnt2))
		}
		a.umovD(a64TmpA, vCnt, 0)
		a.umovD(a64TmpB, vCnt, 1)
		a.add(a64TmpA, a64TmpA, a64TmpB)
		if pl.invertRootCount {
			a.sub(a64TmpA, a64Row, a64TmpA)
		}
		a.add(regCnt, regCnt, a64TmpA)
		if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
			if pl.vSum2 >= 0 {
				a.neonAdd2D(vSum, vSum, vreg(pl.vSum2))
			}
			a.umovD(a64TmpC, vSum, 0)
			a.add(regSum, regSum, a64TmpC)
			a.umovD(a64TmpC, vSum, 1)
			a.add(regSum, regSum, a64TmpC)
		}
		if p.Sink == SinkMinMaxSumCount {
			// Only merge min/max into args if at least one vector row passed.
			skipMerge := -1
			if p.FilterNode >= 0 {
				skipMerge = a.pos()
				a.cbz(a64TmpA, 0)
			}
			if pl.vMin2 >= 0 {
				vMM := vreg(pl.mmScrReg)
				vM2 := vreg(pl.vMin2)
				a.neonCmgt2D(vMM, vMin, vM2)
				a.neonBsl16B(vMM, vM2, vMin)
				a.neonOrr16B(vMin, vMM, vMM)
			}
			if pl.vMax2 >= 0 {
				vMM := vreg(pl.mmScrReg)
				vM2 := vreg(pl.vMax2)
				a.neonCmgt2D(vMM, vM2, vMax)
				a.neonBsl16B(vMM, vM2, vMax)
				a.neonOrr16B(vMax, vMM, vMM)
			}
			a.umovD(a64TmpA, vMin, 0)
			a.umovD(a64TmpB, vMin, 1)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, a64CondLT)
			a.ldrOff(a64TmpC, a64Args, offHasMin)
			hasInit := a.pos()
			a.cbnz(a64TmpC, 0)
			a.strOff(a64TmpA, a64Args, offOutMin)
			a.umovD(a64TmpA, vMax, 0)
			a.umovD(a64TmpB, vMax, 1)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, a64CondGT)
			a.strOff(a64TmpA, a64Args, offOutMax)
			a.movZ(a64TmpC, 1, 0)
			a.strOff(a64TmpC, a64Args, offHasMin)
			doneMerge := a.pos()
			a.b(0)
			a.patchCBNZ(hasInit, a64TmpC, a.pos())
			a.ldrOff(a64TmpB, a64Args, offOutMin)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, a64CondLT)
			a.strOff(a64TmpA, a64Args, offOutMin)
			a.umovD(a64TmpA, vMax, 0)
			a.umovD(a64TmpB, vMax, 1)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, a64CondGT)
			a.ldrOff(a64TmpB, a64Args, offOutMax)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, a64CondGT)
			a.strOff(a64TmpA, a64Args, offOutMax)
			a.patchB(doneMerge, a.pos())
			if skipMerge >= 0 {
				a.patchCBZ(skipMerge, a64TmpA, a.pos())
			}
		}
	}
	a.patchBCond(skipVec4, a64CondLT, a.pos())

	// Flush vector results to args before scalar tail (tail reads/updates args directly).
	if p.Sink == SinkProjectI64 {
		a.add(regCnt, regCnt, a64Row)
	}
	a.strOff(regCnt, a64Args, offOutCount)
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		a.strOff(regSum, a64Args, offOutSum)
	}

	a.emitNEONSpillTail(p)

	a.patchCBZ(earlyRet, a64Count, a.pos())
	a.emit(a64RET)

	return a.finalize(VerifyARM64Code, "neon")
}

// emitNEONSpillTail handles trailing 0..3 rows using spillEmitIntNodeOpt(..., false),
// so arbitrarily wide 24-vector-register DAGs, OpParamI64, and all NEON sinks
// share exact scalar semantics without GPR pressure limits.
func (a *a64Asm) emitNEONSpillTail(p *Program) {
	a.cmp(a64Row, a64Count)
	skipTail := a.pos()
	a.bCond(a64CondGE, 0)
	a.movZ(a64NullLo, 0, 0)
	a.movZ(a64NullHi, 0, 0)
	tailHead := a.pos()
	for i, n := range p.Nodes {
		_, _ = a.spillEmitIntNodeOpt(i, n, false)
	}
	if p.Sink == SinkProjectI64 {
		a.spillLoadNode(a64TmpA, p.ValueNode)
		a.ldrOff(a64TmpB, a64Args, offOutI64Ptr)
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
		case SinkSumI64, SinkMinMaxSumCount:
			a.spillLoadNode(a64TmpA, p.ValueNode)
			a.ldrOff(a64TmpB, a64Args, offOutSum)
			a.add(a64TmpB, a64TmpB, a64TmpA)
			a.strOff(a64TmpB, a64Args, offOutSum)
			if p.Sink == SinkMinMaxSumCount {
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
				a.cmp(a64TmpA, a64TmpB)
				a.csel(a64TmpB, a64TmpA, a64TmpB, a64CondLT)
				a.strOff(a64TmpB, a64Args, offOutMin)
				a.ldrOff(a64TmpB, a64Args, offOutMax)
				a.cmp(a64TmpA, a64TmpB)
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
}
