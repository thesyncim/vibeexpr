package exprjit

import (
	"fmt"
	"math"
)

// EmitARM64NEONNullable compiles a verified integer/3VL program into a
// vectorized 2-wide ARM64 NEON validity-mask kernel using caller-saved
// V0..V7, V16..V31 (24 vector registers total; zero spills inside the loop).
// Tracks compile-time mayNull[i] so constants, params, IsNull, IsNotNull, and
// IsDistinctFrom consume zero null registers. Finishes an odd trailing row
// (RowCount & 1) with an exact nullable scalar tail.
func (vp *VerifiedProgram) EmitARM64NEONNullable() ([]uint32, []byte, error) {
	pl, reason := vp.planARM64NEONNullable()
	if reason != "" {
		return nil, nil, fmt.Errorf("%w: %s", ErrUnsupported, reason)
	}
	p := &vp.Program
	nodes := p.Nodes
	ivs, hasIv := computeNodeIntervals(p)
	var a a64Asm

	const (
		regCnt    uint32 = 6
		regSum    uint32 = 7
		regPair   uint32 = 7
		rAggPtr   uint32 = 8
		rFiltered uint32 = 9
		rAggMatch uint32 = 10
	)
	vreg := func(slot int8) uint32 {
		return a64VecPool[slot]
	}
	vScr := vreg(pl.vScr)
	vScr2 := vreg(pl.vScr2)
	var vOpScr2 uint32
	if pl.opScr2 >= 0 {
		vOpScr2 = vreg(pl.opScr2)
	}

	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.ldrOff(regCnt, a64Args, offOutCount)
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		a.ldrOff(regSum, a64Args, offOutSum)
	}
	a.movZ(a64Row, 0, 0)

	// Skip 2-wide NEON loop if RowCount < 2 (scalar tail handles 0..1).
	a.cmpImm(a64Count, 2)
	skipVec := a.pos()
	a.bCond(a64CondLT, 0)

	// Initialize vLaneMask = {1, 2} via args.Spill[0..1] when any OpColRef exists.
	if pl.vLaneMask >= 0 {
		a.ldrOff(a64TmpC, a64Args, offSpill)
		a.movZ(a64TmpA, 1, 0)
		a.strOff(a64TmpA, a64TmpC, 0)
		a.movZ(a64TmpA, 2, 0)
		a.strOff(a64TmpA, a64TmpC, 8)
		a.ldrQOff(vreg(pl.vLaneMask), a64TmpC, 0)
	}

	// Hoist up to 8 active column base pointers into X8..X15.
	for c := range p.NumCols {
		if pl.colReg[c] >= 0 {
			a.ldrOff(uint32(pl.colReg[c]), a64Args, offCols+uint32(c)*8)
		}
	}
	// Hoist constant & runtime parameter broadcasts outside loop (zero null regs).
	for i, n := range nodes {
		if !pl.live[i] {
			continue
		}
		switch n.Op {
		case OpConstI64:
			a.loadImm64(a64TmpA, n.Imm)
			a.dup2D(vreg(pl.loc[i]), a64TmpA)
		case OpParamI64:
			a.ldrOff(a64TmpA, a64Args, offParams+uint32(n.Imm)*8)
			a.dup2D(vreg(pl.loc[i]), a64TmpA)
		}
		if pl.mulConstLo[i] >= 0 {
			a.neonUzp14S(vreg(pl.mulConstLo[i]), vreg(pl.loc[i]), vreg(pl.loc[i]))
		}
		if pl.mulConstHi[i] >= 0 {
			a.neonUzp24S(vreg(pl.mulConstHi[i]), vreg(pl.loc[i]), vreg(pl.loc[i]))
		}
	}
	if pl.bsOne >= 0 {
		a.movZ(a64TmpA, 1, 0)
		a.dup2D(vreg(pl.bsOne), a64TmpA)
		a.movZ(a64TmpA, 64, 0)
		a.dup2D(vreg(pl.bs64), a64TmpA)
	}
	for i, n := range nodes {
		if !pl.live[i] || n.Op != OpInBitset64 || n.Mask == 0 {
			continue
		}
		a.loadImm64(a64TmpA, int64(n.Mask))
		a.dup2D(vreg(pl.bsMask[i]), a64TmpA)
		if pl.bsBase[i] >= 0 {
			a.loadImm64(a64TmpA, n.Imm)
			a.dup2D(vreg(pl.bsBase[i]), a64TmpA)
		}
	}
	for _, slot := range pl.divSlots {
		if pl.shareDivRegs {
			break
		}
		if slot.bVec >= 0 {
			a.loadImm64(a64TmpA, slot.bVecVal)
			a.dup2D(vreg(slot.bVec), a64TmpA)
			if slot.bLo >= 0 {
				a.neonUzp14S(vreg(slot.bLo), vreg(slot.bVec), vreg(slot.bVec))
			}
			if slot.bHi >= 0 {
				a.neonUzp24S(vreg(slot.bHi), vreg(slot.bVec), vreg(slot.bVec))
			}
		}
		if slot.dLo >= 0 {
			a.loadImm64(a64TmpA, slot.dVal)
			a.dup2D(vreg(slot.dLo), a64TmpA)
			if slot.dHi >= 0 {
				a.neonUzp24S(vreg(slot.dHi), vreg(slot.dLo), vreg(slot.dLo))
			}
			a.neonUzp14S(vreg(slot.dLo), vreg(slot.dLo), vreg(slot.dLo))
		}
	}

	// Initialize vector accumulators.
	if pl.vCnt >= 0 {
		vc := vreg(pl.vCnt)
		a.neonEor16B(vc, vc, vc)
	}
	if pl.vSum >= 0 {
		vs := vreg(pl.vSum)
		a.neonEor16B(vs, vs, vs)
	}
	if pl.vMin >= 0 {
		a.loadImm64(a64TmpA, 0x7FFFFFFFFFFFFFFF) // MaxInt64
		a.dup2D(vreg(pl.vMin), a64TmpA)
	}
	if pl.vMax >= 0 {
		a.loadImm64(a64TmpA, -1<<63) // MinInt64
		a.dup2D(vreg(pl.vMax), a64TmpA)
	}
	if p.Sink == SinkMultiAgg {
		for ai, agg := range p.Aggs {
			if pl.aggCntReg[ai] >= 0 {
				vc := vreg(pl.aggCntReg[ai])
				a.neonEor16B(vc, vc, vc)
			}
			if agg.Op == AggCount {
				continue
			}
			va := vreg(pl.aggValReg[ai])
			switch agg.Op {
			case AggSumI64:
				a.neonEor16B(va, va, va)
			case AggMinI64:
				a.loadImm64(a64TmpA, 0x7FFFFFFFFFFFFFFF)
				a.dup2D(va, a64TmpA)
			case AggMaxI64:
				a.loadImm64(a64TmpA, -1<<63)
				a.dup2D(va, a64TmpA)
			}
		}
	}

	normBoolInto := func(dst, src uint32) {
		a.neonEor16B(dst, dst, dst)
		a.neonCmeq2D(dst, src, dst)
		a.neonNot16B(dst, dst)
	}

	// Main 2-wide nullable NEON loop (row is always even, so row&63 <= 62).
	vecHead := a.pos()
	for i, n := range nodes {
		if !pl.live[i] {
			continue
		}
		if n.Op == OpConstI64 || n.Op == OpParamI64 {
			continue
		}
		vd := vreg(pl.loc[i])
		nd := uint32(0)
		if pl.mayNull[i] {
			nd = vreg(pl.nloc[i])
		}
		switch n.Op {
		case OpColRef:
			c := uint32(n.Col)
			if r := pl.colReg[c]; r >= 0 {
				a.addLSL(a64TmpA, uint32(r), a64Row, 3)
			} else {
				a.ldrOff(a64TmpA, a64Args, offCols+c*8)
				a.addLSL(a64TmpA, a64TmpA, a64Row, 3)
			}
			a.ldrQOff(vd, a64TmpA, 0)
			// 2-bit null extraction: if colNullPtr == 0 => zero; else LSRV + DUP + CMTST {1, 2}.
			a.ldrOff(a64TmpA, a64Args, offColNulls+c*8)
			noNull := a.pos()
			a.cbz(a64TmpA, 0)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.ldrIdx8(a64TmpA, a64TmpA, a64TmpB)
			a.lsrv(a64TmpA, a64TmpA, a64Row)
			a.dup2D(nd, a64TmpA)
			a.neonCmtst2D(nd, nd, vreg(pl.vLaneMask))
			doneNull := a.pos()
			a.b(0)
			a.patchCBZ(noNull, a64TmpA, a.pos())
			a.neonEor16B(nd, nd, nd)
			a.patchB(doneNull, a.pos())

		case OpNeg:
			a.neonNeg2D(vd, vreg(pl.loc[n.A]))
			if pl.mayNull[i] {
				a.neonOrr16B(nd, vreg(pl.nloc[n.A]), vreg(pl.nloc[n.A]))
			}
		case OpAbs:
			a.neonAbs2D(vd, vreg(pl.loc[n.A]))
			if pl.mayNull[i] {
				a.neonOrr16B(nd, vreg(pl.nloc[n.A]), vreg(pl.nloc[n.A]))
			}
		case OpMul:
			mk := classifyMulInterval(&ivs, &hasIv, n.A, n.B)
			aB := nodes[n.A].Op == OpConstI64 || nodes[n.A].Op == OpParamI64
			bB := nodes[n.B].Op == OpConstI64 || nodes[n.B].Op == OpParamI64
			if aB != bB {
				cIdx, vIdx := n.B, n.A
				if aB {
					cIdx, vIdx = n.A, n.B
				}
				if mk == mulUnsigned32 {
					a.neonXtn2S(vScr, vreg(pl.loc[vIdx]))
					a.neonUmull2D(vd, vScr, vreg(pl.mulConstLo[cIdx]))
				} else if mk == mulSigned32 {
					a.neonXtn2S(vScr, vreg(pl.loc[vIdx]))
					a.neonSmull2D(vd, vScr, vreg(pl.mulConstLo[cIdx]))
				} else {
					var bHi uint32
					if pl.mulConstHi[cIdx] >= 0 {
						bHi = vreg(pl.mulConstHi[cIdx])
					}
					a.emitNEONMulByParts2D(vd, vreg(pl.loc[vIdx]), vreg(pl.mulConstLo[cIdx]), bHi, pl.mulConstHiZero[cIdx], vScr, vScr2)
				}
			} else if mk == mulUnsigned32 {
				a.neonXtn2S(vScr, vreg(pl.loc[n.A]))
				a.neonXtn2S(vScr2, vreg(pl.loc[n.B]))
				a.neonUmull2D(vd, vScr, vScr2)
			} else if mk == mulSigned32 {
				a.neonXtn2S(vScr, vreg(pl.loc[n.A]))
				a.neonXtn2S(vScr2, vreg(pl.loc[n.B]))
				a.neonSmull2D(vd, vScr, vScr2)
			} else {
				a.emitNEONMul2D(vd, vreg(pl.loc[n.A]), vreg(pl.loc[n.B]), vScr, vScr2, vOpScr2)
			}
			if pl.mayNull[i] {
				mA, mB := pl.mayNull[n.A], pl.mayNull[n.B]
				switch {
				case mA && mB:
					a.neonOrr16B(nd, vreg(pl.nloc[n.A]), vreg(pl.nloc[n.B]))
				case mA:
					a.neonOrr16B(nd, vreg(pl.nloc[n.A]), vreg(pl.nloc[n.A]))
				default:
					a.neonOrr16B(nd, vreg(pl.nloc[n.B]), vreg(pl.nloc[n.B]))
				}
			}
		case OpInBitset64:
			if n.Mask == 0 {
				a.neonEor16B(vd, vd, vd)
			} else {
				var vBase uint32
				if pl.bsBase[i] >= 0 {
					vBase = vreg(pl.bsBase[i])
				}
				a.emitNEONInBitset642D(vd, vreg(pl.loc[n.A]), vBase, vreg(pl.bsMask[i]), vreg(pl.bs64), vreg(pl.bsOne), vScr, vScr2, n.Imm, n.Mask)
			}
			if pl.mayNull[i] {
				a.neonOrr16B(nd, vreg(pl.nloc[n.A]), vreg(pl.nloc[n.A]))
			}
		case OpDivConst, OpModConst:
			slot := pl.divSlots[pl.divSlotIdx[i]]
			var bVec, bLo, bHi, dLo, dHi uint32
			if slot.bVec >= 0 {
				bVec = vreg(slot.bVec)
			}
			if slot.bLo >= 0 {
				bLo = vreg(slot.bLo)
				bHi = vreg(slot.bHi)
			}
			if slot.dLo >= 0 {
				dLo = vreg(slot.dLo)
			}
			if slot.dHi >= 0 {
				dHi = vreg(slot.dHi)
			}
			if pl.shareDivRegs {
				if slot.bVec >= 0 {
					a.loadImm64(a64TmpA, slot.bVecVal)
					a.dup2D(bVec, a64TmpA)
					if slot.bLo >= 0 {
						a.neonUzp14S(bLo, bVec, bVec)
					}
					if slot.bHi >= 0 {
						a.neonUzp24S(bHi, bVec, bVec)
					}
				}
				if n.Op == OpModConst && slot.dLo >= 0 {
					a.loadImm64(a64TmpA, slot.dVal)
					a.dup2D(dLo, a64TmpA)
					if slot.dHi >= 0 {
						a.neonUzp24S(dHi, dLo, dLo)
					}
					a.neonUzp14S(dLo, dLo, dLo)
				}
			}
			a.emitNEONMagicDivMod2D(vd, vreg(pl.loc[n.A]), n.Imm, n.Op == OpModConst, bVec, bLo, bHi, dLo, dHi, vScr, vScr2, vOpScr2)
			if pl.mayNull[i] {
				a.neonOrr16B(nd, vreg(pl.nloc[n.A]), vreg(pl.nloc[n.A]))
			}
		case OpNot:
			va := vreg(pl.loc[n.A])
			if pl.isMask[n.A] {
				a.neonNot16B(vd, va)
			} else {
				a.neonEor16B(vScr, vScr, vScr)
				a.neonCmeq2D(vd, va, vScr)
			}
			if pl.mayNull[i] {
				a.neonOrr16B(nd, vreg(pl.nloc[n.A]), vreg(pl.nloc[n.A]))
			}
		case OpShl, OpShr:
			va := vreg(pl.loc[n.A])
			sh := uint32(uint64(nodes[n.B].Imm) & 63)
			if sh == 0 {
				a.neonOrr16B(vd, va, va)
			} else if n.Op == OpShl {
				a.neonShl2DImm(vd, va, sh)
			} else {
				a.neonSshr2DImm(vd, va, sh)
			}
			if pl.mayNull[i] {
				a.neonOrr16B(nd, vreg(pl.nloc[n.A]), vreg(pl.nloc[n.A]))
			}

		case OpAdd, OpSub, OpBitAnd, OpBitOr, OpBitXor,
			OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpPrefixEq, OpPrefixLt:
			va := vreg(pl.loc[n.A])
			vb := vreg(pl.loc[n.B])
			switch n.Op {
			case OpAdd:
				a.neonAdd2D(vd, va, vb)
			case OpSub:
				a.neonSub2D(vd, va, vb)
			case OpBitAnd:
				a.neonAnd16B(vd, va, vb)
			case OpBitOr:
				a.neonOrr16B(vd, va, vb)
			case OpBitXor:
				a.neonEor16B(vd, va, vb)
			case OpEq, OpPrefixEq:
				a.neonCmeq2D(vd, va, vb)
			case OpNe:
				a.neonCmeq2D(vd, va, vb)
				a.neonNot16B(vd, vd)
			case OpGt:
				a.neonCmgt2D(vd, va, vb)
			case OpLt:
				a.neonCmgt2D(vd, vb, va)
			case OpGe:
				a.neonCmge2D(vd, va, vb)
			case OpLe:
				a.neonCmge2D(vd, vb, va)
			case OpPrefixLt:
				a.neonCmhs2D(vd, va, vb)
				a.neonNot16B(vd, vd)
			}
			if pl.mayNull[i] {
				mA, mB := pl.mayNull[n.A], pl.mayNull[n.B]
				switch {
				case mA && mB:
					a.neonOrr16B(nd, vreg(pl.nloc[n.A]), vreg(pl.nloc[n.B]))
				case mA:
					a.neonOrr16B(nd, vreg(pl.nloc[n.A]), vreg(pl.nloc[n.A]))
				default:
					a.neonOrr16B(nd, vreg(pl.nloc[n.B]), vreg(pl.nloc[n.B]))
				}
			}

		case OpBetween:
			va := vreg(pl.loc[n.A])
			vb := vreg(pl.loc[n.B])
			vc := vreg(pl.loc[n.C])
			mA, mB, mC := pl.mayNull[n.A], pl.mayNull[n.B], pl.mayNull[n.C]
			if !mB && !mC {
				a.neonCmge2D(vScr, vc, va)
				a.neonCmge2D(vd, va, vb)
				a.neonAnd16B(vd, vd, vScr)
				if mA {
					nA := vreg(pl.nloc[n.A])
					a.neonOrr16B(nd, nA, nA)
				}
			} else {
				// Exact branchless SQL 3VL: (A >= B) AND (A <= C).
				// vd, nd, vScr, vScr2 are strictly disjoint from va, vb, vc, nA, nB, nC.
				var nA, nB, nC uint32
				if mA {
					nA = vreg(pl.nloc[n.A])
				}
				if mB {
					nB = vreg(pl.nloc[n.B])
				}
				if mC {
					nC = vreg(pl.nloc[n.C])
				}
				orNull2 := func(dst uint32, has1 bool, r1 uint32, has2 bool, r2 uint32) {
					switch {
					case has1 && has2:
						a.neonOrr16B(dst, r1, r2)
					case has1:
						a.neonOrr16B(dst, r1, r1)
					case has2:
						a.neonOrr16B(dst, r2, r2)
					default:
						a.neonEor16B(dst, dst, dst)
					}
				}
				a.neonCmge2D(vd, va, vb)   // vGE
				a.neonCmge2D(vScr, vc, va) // vLE
				orNull2(nd, mA, nA, mB, nB)
				a.neonOrr16B(vScr2, nd, vd)
				a.neonNot16B(vScr2, vScr2) // gFalse
				orNull2(nd, mA, nA, mC, nC)
				a.neonOrr16B(nd, nd, vScr)
				a.neonNot16B(nd, nd)           // lFalse
				a.neonOrr16B(vScr2, vScr2, nd) // anyFalse
				a.neonAnd16B(vd, vd, vScr)     // vGE & vLE
				orNull2(vScr, mA, nA, mB, nB)  // nA | nB
				if mC {
					a.neonOrr16B(vScr, vScr, nC) // anyNull
				}
				a.neonBic16B(nd, vScr, vScr2) // outNull = anyNull &^ anyFalse
				a.neonBic16B(vd, vd, vScr)    // outVal  = (vGE & vLE) &^ anyNull
			}

		case OpAnd:
			va := vreg(pl.loc[n.A])
			vb := vreg(pl.loc[n.B])
			mA, mB := pl.mayNull[n.A], pl.mayNull[n.B]
			switch {
			case !mA && !mB:
				if !pl.isMask[n.A] {
					normBoolInto(vScr, va)
					va = vScr
				}
				if !pl.isMask[n.B] {
					normBoolInto(vScr2, vb)
					vb = vScr2
				}
				a.neonAnd16B(vd, va, vb)
			case mA && mB:
				nA := vreg(pl.nloc[n.A])
				nB := vreg(pl.nloc[n.B])
				// Normalize raw boolean operands into vd/nd before computing 3VL formula.
				if !pl.isMask[n.A] {
					normBoolInto(vd, va)
					va = vd
				}
				if !pl.isMask[n.B] {
					normBoolInto(nd, vb)
					vb = nd
				}
				a.neonOrr16B(vScr, va, nA)
				a.neonNot16B(vScr, vScr) // fA
				a.neonOrr16B(vScr2, vb, nB)
				a.neonNot16B(vScr2, vScr2) // fB
				a.neonOrr16B(vScr, vScr, vScr2)
				a.neonOrr16B(vScr2, nA, nB)
				a.neonBic16B(vScr, vScr2, vScr) // final nOut in vScr
				a.neonBic16B(vScr2, va, nA)     // tA
				a.neonBic16B(nd, vb, nB)        // tB (safe: vb either nB-independent or in nd)
				a.neonAnd16B(vd, vScr2, nd)
				a.neonOrr16B(nd, vScr, vScr)
			case mA:
				nA := vreg(pl.nloc[n.A])
				if !pl.isMask[n.A] {
					normBoolInto(vScr, va)
					va = vScr
				}
				if !pl.isMask[n.B] {
					normBoolInto(vScr2, vb)
					vb = vScr2
				}
				a.neonAnd16B(nd, nA, vb)
				a.neonBic16B(vd, va, nA)
				a.neonAnd16B(vd, vd, vb)
			default: // mB only
				nB := vreg(pl.nloc[n.B])
				if !pl.isMask[n.A] {
					normBoolInto(vScr, va)
					va = vScr
				}
				if !pl.isMask[n.B] {
					normBoolInto(vScr2, vb)
					vb = vScr2
				}
				a.neonAnd16B(nd, nB, va)
				a.neonBic16B(vd, vb, nB)
				a.neonAnd16B(vd, va, vd)
			}

		case OpOr:
			va := vreg(pl.loc[n.A])
			vb := vreg(pl.loc[n.B])
			mA, mB := pl.mayNull[n.A], pl.mayNull[n.B]
			switch {
			case !mA && !mB:
				if !pl.isMask[n.A] {
					normBoolInto(vScr, va)
					va = vScr
				}
				if !pl.isMask[n.B] {
					normBoolInto(vScr2, vb)
					vb = vScr2
				}
				a.neonOrr16B(vd, va, vb)
			case mA && mB:
				nA := vreg(pl.nloc[n.A])
				nB := vreg(pl.nloc[n.B])
				if !pl.isMask[n.A] {
					normBoolInto(vScr, va)
					va = vScr
				}
				if !pl.isMask[n.B] {
					normBoolInto(vScr2, vb)
					vb = vScr2
				}
				a.neonBic16B(vScr, va, nA)  // tA
				a.neonBic16B(vScr2, vb, nB) // tB
				a.neonOrr16B(vd, vScr, vScr2)
				a.neonOrr16B(vScr, nA, nB)
				a.neonBic16B(nd, vScr, vd)
			case mA:
				nA := vreg(pl.nloc[n.A])
				if !pl.isMask[n.A] {
					normBoolInto(vScr, va)
					va = vScr
				}
				if !pl.isMask[n.B] {
					normBoolInto(vScr2, vb)
					vb = vScr2
				}
				a.neonBic16B(vScr, va, nA)
				a.neonOrr16B(vd, vScr, vb)
				a.neonBic16B(nd, nA, vd)
			default: // mB only
				nB := vreg(pl.nloc[n.B])
				if !pl.isMask[n.A] {
					normBoolInto(vScr, va)
					va = vScr
				}
				if !pl.isMask[n.B] {
					normBoolInto(vScr2, vb)
					vb = vScr2
				}
				a.neonBic16B(vScr2, vb, nB)
				a.neonOrr16B(vd, va, vScr2)
				a.neonBic16B(nd, nB, vd)
			}

		case OpIsNull:
			if pl.mayNull[n.A] {
				nA := vreg(pl.nloc[n.A])
				a.neonOrr16B(vd, nA, nA)
			} else {
				a.neonEor16B(vd, vd, vd)
			}
		case OpIsNotNull:
			if pl.mayNull[n.A] {
				a.neonNot16B(vd, vreg(pl.nloc[n.A]))
			} else {
				a.neonCmeq2D(vd, vd, vd)
			}

		case OpSelect:
			va := vreg(pl.loc[n.A])
			vb := vreg(pl.loc[n.B])
			vc := vreg(pl.loc[n.C])
			if !pl.isMask[n.A] {
				normBoolInto(vScr, va)
				va = vScr
			}
			if pl.mayNull[n.A] {
				a.neonBic16B(vScr, va, vreg(pl.nloc[n.A])) // takeB
			} else if va != vScr {
				a.neonOrr16B(vScr, va, va)
			}
			a.neonOrr16B(vd, vScr, vScr)
			a.neonBsl16B(vd, vb, vc)
			if pl.mayNull[i] {
				mB, mC := pl.mayNull[n.B], pl.mayNull[n.C]
				switch {
				case mB && mC:
					a.neonOrr16B(nd, vScr, vScr)
					a.neonBsl16B(nd, vreg(pl.nloc[n.B]), vreg(pl.nloc[n.C]))
				case mB:
					a.neonAnd16B(nd, vScr, vreg(pl.nloc[n.B]))
				default:
					a.neonBic16B(nd, vreg(pl.nloc[n.C]), vScr)
				}
			}

		case OpCoalesce:
			va := vreg(pl.loc[n.A])
			vb := vreg(pl.loc[n.B])
			if !pl.mayNull[n.A] {
				a.neonOrr16B(vd, va, va)
			} else {
				nA := vreg(pl.nloc[n.A])
				a.neonOrr16B(vd, nA, nA)
				a.neonBsl16B(vd, vb, va)
				if pl.mayNull[i] {
					a.neonAnd16B(nd, nA, vreg(pl.nloc[n.B]))
				}
			}

		case OpNullIf:
			va := vreg(pl.loc[n.A])
			vb := vreg(pl.loc[n.B])
			mA, mB := pl.mayNull[n.A], pl.mayNull[n.B]
			a.neonCmeq2D(vScr, va, vb)
			switch {
			case mA && mB:
				a.neonOrr16B(vScr2, vreg(pl.nloc[n.A]), vreg(pl.nloc[n.B]))
				a.neonBic16B(vScr, vScr, vScr2)
			case mA:
				a.neonBic16B(vScr, vScr, vreg(pl.nloc[n.A]))
			case mB:
				a.neonBic16B(vScr, vScr, vreg(pl.nloc[n.B]))
			}
			a.neonBic16B(vd, va, vScr)
			if mA {
				a.neonOrr16B(nd, vreg(pl.nloc[n.A]), vScr)
			} else {
				a.neonOrr16B(nd, vScr, vScr)
			}

		case OpIsDistinctFrom:
			va := vreg(pl.loc[n.A])
			vb := vreg(pl.loc[n.B])
			mA, mB := pl.mayNull[n.A], pl.mayNull[n.B]
			a.neonCmeq2D(vd, va, vb)
			a.neonNot16B(vd, vd)
			switch {
			case mA && mB:
				nA := vreg(pl.nloc[n.A])
				nB := vreg(pl.nloc[n.B])
				a.neonOrr16B(vScr, nA, nB)
				a.neonBic16B(vd, vd, vScr)
				a.neonEor16B(vScr2, nA, nB)
				a.neonOrr16B(vd, vScr2, vd)
			case mA:
				a.neonOrr16B(vd, vreg(pl.nloc[n.A]), vd)
			case mB:
				a.neonOrr16B(vd, vreg(pl.nloc[n.B]), vd)
			}
		}
	}

	// Materialize vPass in vScr if filtered (zero-mask on null/false).
	hasFilter := p.FilterNode >= 0
	vPass := vScr
	if hasFilter {
		vf := vreg(pl.loc[p.FilterNode])
		if !pl.isMask[p.FilterNode] {
			normBoolInto(vScr, vf)
			vf = vScr
		}
		if pl.mayNull[p.FilterNode] {
			a.neonBic16B(vScr, vf, vreg(pl.nloc[p.FilterNode]))
			vPass = vScr
		} else {
			if vf != vScr {
				a.neonOrr16B(vScr, vf, vf)
			}
			vPass = vScr
		}
	}

	// Apply sink for 2-row vector step.
	switch p.Sink {
	case SinkCount:
		if hasFilter {
			a.neonSub2D(vreg(pl.vCnt), vreg(pl.vCnt), vPass)
		} else {
			a.addImm(regCnt, regCnt, 2)
		}

	case SinkSumI64, SinkMinMaxSumCount:
		vv := vreg(pl.loc[p.ValueNode])
		vAct := vPass
		switch {
		case hasFilter && pl.mayNull[p.ValueNode]:
			a.neonBic16B(vScr2, vPass, vreg(pl.nloc[p.ValueNode]))
			vAct = vScr2
		case hasFilter:
			vAct = vPass
		case pl.mayNull[p.ValueNode]:
			a.neonNot16B(vScr2, vreg(pl.nloc[p.ValueNode]))
			vAct = vScr2
		default:
			vAct = vScr2
			a.neonCmeq2D(vAct, vAct, vAct) // all-1s
		}
		if !hasFilter && !pl.mayNull[p.ValueNode] {
			a.addImm(regCnt, regCnt, 2)
		} else {
			a.neonSub2D(vreg(pl.vCnt), vreg(pl.vCnt), vAct)
		}
		if p.Sink == SinkMinMaxSumCount {
			vMin := vreg(pl.vMin)
			vMax := vreg(pl.vMax)
			// Save active mask before reusing vScr as CMGT/BSL scratch when vAct==vScr.
			if vAct == vScr {
				a.neonOrr16B(vScr2, vAct, vAct)
				vAct = vScr2
			}
			a.neonCmgt2D(vScr, vMin, vv)
			a.neonAnd16B(vScr, vScr, vAct)
			a.neonBsl16B(vScr, vv, vMin)
			a.neonOrr16B(vMin, vScr, vScr)
			a.neonCmgt2D(vScr, vv, vMax)
			a.neonAnd16B(vScr, vScr, vAct)
			a.neonBsl16B(vScr, vv, vMax)
			a.neonOrr16B(vMax, vScr, vScr)
		}
		a.neonAnd16B(vScr, vAct, vv)
		a.neonAdd2D(vreg(pl.vSum), vreg(pl.vSum), vScr)

	case SinkFilterBitmask:
		if hasFilter {
			a.neonSub2D(vreg(pl.vCnt), vreg(pl.vCnt), vPass)
			a.umovD(a64TmpA, vPass, 0)
			a.ubfx1(regPair, a64TmpA, 0)
			a.umovD(a64TmpA, vPass, 1)
			a.bfi1(regPair, a64TmpA, 1)
			skipZero := a.pos()
			a.cbz(regPair, 0)
			a.ldrOff(a64TmpC, a64Args, offOutBitmaskPtr)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.ldrIdx8(a64TmpA, a64TmpC, a64TmpB)
			a.lslv(a64TmpB, regPair, a64Row)
			a.orr(a64TmpA, a64TmpA, a64TmpB)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.strIdx8(a64TmpA, a64TmpC, a64TmpB)
			a.patchCBZ(skipZero, regPair, a.pos())
		} else {
			a.addImm(regCnt, regCnt, 2)
			a.movZ(regPair, 3, 0)
			a.ldrOff(a64TmpC, a64Args, offOutBitmaskPtr)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.ldrIdx8(a64TmpA, a64TmpC, a64TmpB)
			a.lslv(a64TmpB, regPair, a64Row)
			a.orr(a64TmpA, a64TmpA, a64TmpB)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.strIdx8(a64TmpA, a64TmpC, a64TmpB)
		}

	case SinkFilterIndices:
		if hasFilter {
			// Branchless speculative writes (matching arm64_nonull.go / amd64_nonull.go):
			// safe under the SinkFilterIndices contract (res.Count + RowCount <= len(OutIndices)
			// and prior matched count <= prior row index across spans).
			a.ldrOff(a64TmpC, a64Args, offOutIndices)
			a.ldrOff(a64TmpA, a64Args, offRowBase)
			a.add(a64TmpA, a64TmpA, a64Row)
			a.strWIdx4(a64TmpA, a64TmpC, regCnt)
			a.umovD(a64TmpB, vPass, 0)
			a.ubfx1(a64TmpB, a64TmpB, 0)
			a.add(regCnt, regCnt, a64TmpB)
			a.addImm(a64TmpA, a64TmpA, 1)
			a.strWIdx4(a64TmpA, a64TmpC, regCnt)
			a.umovD(a64TmpB, vPass, 1)
			a.ubfx1(a64TmpB, a64TmpB, 0)
			a.add(regCnt, regCnt, a64TmpB)
		} else {
			a.ldrOff(a64TmpC, a64Args, offOutIndices)
			a.ldrOff(a64TmpA, a64Args, offRowBase)
			a.add(a64TmpA, a64TmpA, a64Row)
			a.strWIdx4(a64TmpA, a64TmpC, regCnt)
			a.addImm(regCnt, regCnt, 1)
			a.addImm(a64TmpA, a64TmpA, 1)
			a.strWIdx4(a64TmpA, a64TmpC, regCnt)
			a.addImm(regCnt, regCnt, 1)
		}

	case SinkMultiAgg:
		if hasFilter {
			a.neonSub2D(vreg(pl.vCnt), vreg(pl.vCnt), vPass)
		}
		// Compute each distinct nullable ValueNode's active count once.
		var cntDone [MaxOps]bool
		for ai, agg := range p.Aggs {
			cr := pl.aggCntReg[ai]
			if cr < 0 {
				continue
			}
			vn := agg.ValueNode
			if vn >= 0 && cntDone[vn] {
				continue
			}
			if vn >= 0 {
				cntDone[vn] = true
			}
			if hasFilter {
				a.neonBic16B(vScr2, vPass, vreg(pl.nloc[vn]))
			} else {
				a.neonNot16B(vScr2, vreg(pl.nloc[vn]))
			}
			a.neonSub2D(vreg(cr), vreg(cr), vScr2)
		}
		for ai, agg := range p.Aggs {
			if agg.Op == AggCount {
				continue
			}
			vn := agg.ValueNode
			vv := vreg(pl.loc[vn])
			va := vreg(pl.aggValReg[ai])
			// Materialize vAct in vScr2 (vPass stays intact in vScr across aggs!).
			vAct := vScr2
			hasAct := false
			switch {
			case hasFilter && pl.mayNull[vn]:
				a.neonBic16B(vScr2, vPass, vreg(pl.nloc[vn]))
				hasAct = true
			case hasFilter:
				a.neonOrr16B(vScr2, vPass, vPass)
				hasAct = true
			case pl.mayNull[vn]:
				a.neonNot16B(vScr2, vreg(pl.nloc[vn]))
				hasAct = true
			}
			switch agg.Op {
			case AggSumI64:
				if hasAct {
					a.neonAnd16B(vScr2, vAct, vv)
					a.neonAdd2D(va, va, vScr2)
				} else {
					a.neonAdd2D(va, va, vv)
				}
			case AggMinI64:
				// Preserve vPass in vScr? Wait: vAct is in vScr2, we need a scratch reg for CMGT/BSL!
				// Use vScr only if we re-derive? Better: check if we need vPass saved in a temp or recompute!
				if hasAct {
					// vScr2 holds vAct; save vPass? We MUST NOT clobber vPass!
					// Emit using vAct directly with BSL: vAct = mask; compute cond in vAct? No, we need both!
					// Use pl.vScrMM! Guaranteed allocated when SinkMultiAgg has Min/Max!
					vMM := vreg(pl.vScrMM)
					a.neonCmgt2D(vMM, va, vv)
					a.neonAnd16B(vMM, vMM, vAct)
					a.neonBsl16B(vMM, vv, va)
					a.neonOrr16B(va, vMM, vMM)
				} else {
					a.neonCmgt2D(vScr2, va, vv)
					a.neonBsl16B(vScr2, vv, va)
					a.neonOrr16B(va, vScr2, vScr2)
				}
			case AggMaxI64:
				if hasAct {
					vMM := vreg(pl.vScrMM)
					a.neonCmgt2D(vMM, vv, va)
					a.neonAnd16B(vMM, vMM, vAct)
					a.neonBsl16B(vMM, vv, va)
					a.neonOrr16B(va, vMM, vMM)
				} else {
					a.neonCmgt2D(vScr2, vv, va)
					a.neonBsl16B(vScr2, vv, va)
					a.neonOrr16B(va, vScr2, vScr2)
				}
			}
		}
	}

	// Verified 2-row advance tail: ADD X1, X1, #2; ADD X3, X1, #1; CMP X3, X2; B.LT vecHead.
	a.addImm(a64Row, a64Row, 2)
	a.addImm(a64TmpA, a64Row, 1)
	a.cmp(a64TmpA, a64Count)
	a.bCond(a64CondLT, vecHead-a.pos())

	// Epilogue horizontal reduction.
	switch p.Sink {
	case SinkCount, SinkFilterBitmask:
		if hasFilter {
			a.umovD(a64TmpA, vreg(pl.vCnt), 0)
			a.umovD(a64TmpB, vreg(pl.vCnt), 1)
			a.add(a64TmpA, a64TmpA, a64TmpB)
			a.add(regCnt, regCnt, a64TmpA)
		}
	case SinkSumI64, SinkMinMaxSumCount:
		a.umovD(a64TmpA, vreg(pl.vCnt), 0)
		a.umovD(a64TmpB, vreg(pl.vCnt), 1)
		a.add(a64TmpA, a64TmpA, a64TmpB)
		a.add(regCnt, regCnt, a64TmpA)
		a.umovD(a64TmpC, vreg(pl.vSum), 0)
		a.add(regSum, regSum, a64TmpC)
		a.umovD(a64TmpC, vreg(pl.vSum), 1)
		a.add(regSum, regSum, a64TmpC)
		if p.Sink == SinkMinMaxSumCount {
			skipMerge := a.pos()
			a.cbz(a64TmpA, 0)
			a.umovD(a64TmpA, vreg(pl.vMin), 0)
			a.umovD(a64TmpB, vreg(pl.vMin), 1)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, a64CondLT)
			a.ldrOff(a64TmpC, a64Args, offHasMin)
			hasInit := a.pos()
			a.cbnz(a64TmpC, 0)
			a.strOff(a64TmpA, a64Args, offOutMin)
			a.umovD(a64TmpA, vreg(pl.vMax), 0)
			a.umovD(a64TmpB, vreg(pl.vMax), 1)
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
			a.umovD(a64TmpA, vreg(pl.vMax), 0)
			a.umovD(a64TmpB, vreg(pl.vMax), 1)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, a64CondGT)
			a.ldrOff(a64TmpB, a64Args, offOutMax)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, a64CondGT)
			a.strOff(a64TmpA, a64Args, offOutMax)
			a.patchB(doneMerge, a.pos())
			a.patchCBZ(skipMerge, a64TmpA, a.pos())
		}
	case SinkMultiAgg:
		if hasFilter {
			a.umovD(a64TmpA, vreg(pl.vCnt), 0)
			a.umovD(a64TmpB, vreg(pl.vCnt), 1)
			a.add(rFiltered, a64TmpA, a64TmpB)
		} else {
			a.orr(rFiltered, a64XZR, a64Row)
		}
		a.add(regCnt, regCnt, rFiltered)
		a.ldrOff(rAggPtr, a64Args, offMultiAggOutPtr)
		for ai, agg := range p.Aggs {
			valOff := uint32(ai * 16)
			cntOff := valOff + 8
			if cr := pl.aggCntReg[ai]; cr >= 0 {
				a.umovD(a64TmpA, vreg(cr), 0)
				a.umovD(a64TmpB, vreg(cr), 1)
				a.add(rAggMatch, a64TmpA, a64TmpB)
			} else {
				a.orr(rAggMatch, a64XZR, rFiltered)
			}
			skipAgg := a.pos()
			a.cbz(rAggMatch, 0)
			switch agg.Op {
			case AggCount:
				a.ldrOff(a64TmpB, rAggPtr, cntOff)
				a.add(a64TmpB, a64TmpB, rAggMatch)
				a.orr(a64TmpC, a64XZR, rAggPtr)
				a.strOff(a64TmpB, a64TmpC, cntOff)
			case AggSumI64:
				va := vreg(pl.aggValReg[ai])
				a.umovD(a64TmpA, va, 0)
				a.umovD(a64TmpB, va, 1)
				a.add(a64TmpA, a64TmpA, a64TmpB)
				a.ldrOff(a64TmpB, rAggPtr, valOff)
				a.add(a64TmpB, a64TmpB, a64TmpA)
				a.orr(a64TmpC, a64XZR, rAggPtr)
				a.strOff(a64TmpB, a64TmpC, valOff)
				a.ldrOff(a64TmpB, rAggPtr, cntOff)
				a.add(a64TmpB, a64TmpB, rAggMatch)
				a.strOff(a64TmpB, a64TmpC, cntOff)
			case AggMinI64, AggMaxI64:
				va := vreg(pl.aggValReg[ai])
				cond := a64CondLT
				if agg.Op == AggMaxI64 {
					cond = a64CondGT
				}
				a.umovD(a64TmpA, va, 0)
				a.umovD(a64TmpB, va, 1)
				a.cmp(a64TmpA, a64TmpB)
				a.csel(a64TmpA, a64TmpA, a64TmpB, cond)
				a.ldrOff(a64TmpB, rAggPtr, cntOff)
				isInit := a.pos()
				a.cbnz(a64TmpB, 0)
				a.orr(a64TmpC, a64XZR, rAggPtr)
				a.strOff(a64TmpA, a64TmpC, valOff)
				a.strOff(rAggMatch, a64TmpC, cntOff)
				doneMM := a.pos()
				a.b(0)
				a.patchCBNZ(isInit, a64TmpB, a.pos())
				a.add(a64TmpB, a64TmpB, rAggMatch)
				a.orr(a64TmpC, a64XZR, rAggPtr)
				a.strOff(a64TmpB, a64TmpC, cntOff)
				a.ldrOff(a64TmpB, rAggPtr, valOff)
				a.cmp(a64TmpA, a64TmpB)
				a.csel(a64TmpB, a64TmpA, a64TmpB, cond)
				a.strOff(a64TmpB, a64TmpC, valOff)
				a.patchB(doneMM, a.pos())
			}
			a.patchCBZ(skipAgg, rAggMatch, a.pos())
		}
	}

	a.patchBCond(skipVec, a64CondLT, a.pos())

	// Flush vector results to args before nullable scalar tail (tail uses X6/X7 for null masks).
	a.strOff(regCnt, a64Args, offOutCount)
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		a.strOff(regSum, a64Args, offOutSum)
	}

	if err := a.emitNEONNullTail(p); err != nil {
		return nil, nil, err
	}

	a.patchCBZ(earlyRet, a64Count, a.pos())
	a.emit(a64RET)

	return a.finalize(VerifyARM64Code, "neon-null")
}

func (a *a64Asm) emitNEONNullTail(p *Program) error {
	a.cmp(a64Row, a64Count)
	skipTail := a.pos()
	a.bCond(a64CondGE, 0)
	tailHead := a.pos()
	a.movZ(a64NullLo, 0, 0)
	a.movZ(a64NullHi, 0, 0)
	for i, n := range p.Nodes {
		if n.Op == OpDivConst {
			// Avoid pre-existing emitMagicDivMod aliasing bug when dst == ra == a64TmpA and md.AddSub == 1.
			a.spillLoadNode(a64TmpC, int(n.A))
			a.emitMagicDivMod(a64TmpA, a64TmpC, n.Imm, false)
			a.spillStoreNode(i, a64TmpA)
			a.getNull(a64TmpA, int(n.A))
			a.setNull(i, a64TmpA)
			continue
		}
		if _, err := a.spillEmitIntNodeOpt(i, n, true); err != nil {
			return err
		}
	}
	skipFiltNull, skipFiltFalse := -1, -1
	if p.FilterNode >= 0 {
		a.getNull(a64TmpA, p.FilterNode)
		skipFiltNull = a.pos()
		a.cbnz(a64TmpA, 0)
		a.spillLoadNode(a64TmpA, p.FilterNode)
		skipFiltFalse = a.pos()
		a.cbz(a64TmpA, 0)
	}
	switch p.Sink {
	case SinkCount:
		a.spillEmitIncOutCount()
	case SinkSumI64, SinkMinMaxSumCount:
		a.getNull(a64TmpA, p.ValueNode)
		skipValNull := a.pos()
		a.cbnz(a64TmpA, 0)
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
		a.patchCBNZ(skipValNull, a64TmpA, a.pos())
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
	case SinkMultiAgg:
		const rAggPtr uint32 = 8
		a.ldrOff(rAggPtr, a64Args, offMultiAggOutPtr)
		for ai, agg := range p.Aggs {
			valOff := uint32(ai * 16)
			cntOff := valOff + 8
			skipVN := -1
			if agg.ValueNode >= 0 {
				a.getNull(a64TmpA, int(agg.ValueNode))
				skipVN = a.pos()
				a.cbnz(a64TmpA, 0)
			}
			switch agg.Op {
			case AggCount:
				a.ldrOff(a64TmpB, rAggPtr, cntOff)
				a.addImm(a64TmpB, a64TmpB, 1)
				a.orr(a64TmpC, a64XZR, rAggPtr)
				a.strOff(a64TmpB, a64TmpC, cntOff)
			case AggSumI64:
				a.spillLoadNode(a64TmpA, int(agg.ValueNode))
				a.ldrOff(a64TmpB, rAggPtr, valOff)
				a.add(a64TmpB, a64TmpB, a64TmpA)
				a.orr(a64TmpC, a64XZR, rAggPtr)
				a.strOff(a64TmpB, a64TmpC, valOff)
				a.ldrOff(a64TmpB, rAggPtr, cntOff)
				a.addImm(a64TmpB, a64TmpB, 1)
				a.strOff(a64TmpB, a64TmpC, cntOff)
			case AggMinI64, AggMaxI64:
				a.spillLoadNode(a64TmpA, int(agg.ValueNode))
				a.ldrOff(a64TmpB, rAggPtr, cntOff)
				hasInit := a.pos()
				a.cbnz(a64TmpB, 0)
				a.orr(a64TmpC, a64XZR, rAggPtr)
				a.strOff(a64TmpA, a64TmpC, valOff)
				a.movZ(a64TmpB, 1, 0)
				a.strOff(a64TmpB, a64TmpC, cntOff)
				doneMM := a.pos()
				a.b(0)
				a.patchCBNZ(hasInit, a64TmpB, a.pos())
				a.addImm(a64TmpB, a64TmpB, 1)
				a.orr(a64TmpC, a64XZR, rAggPtr)
				a.strOff(a64TmpB, a64TmpC, cntOff)
				a.ldrOff(a64TmpB, rAggPtr, valOff)
				a.cmp(a64TmpA, a64TmpB)
				cond := a64CondLT
				if agg.Op == AggMaxI64 {
					cond = a64CondGT
				}
				a.csel(a64TmpB, a64TmpA, a64TmpB, cond)
				a.strOff(a64TmpB, a64TmpC, valOff)
				a.patchB(doneMM, a.pos())
			}
			if skipVN >= 0 {
				a.patchCBNZ(skipVN, a64TmpA, a.pos())
			}
		}
		a.spillEmitIncOutCount()
	}
	nextRow := a.pos()
	if skipFiltNull >= 0 {
		a.patchCBNZ(skipFiltNull, a64TmpA, nextRow)
	}
	if skipFiltFalse >= 0 {
		a.patchCBZ(skipFiltFalse, a64TmpA, nextRow)
	}
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, tailHead-a.pos())
	a.patchBCond(skipTail, a64CondGE, a.pos())
	return nil
}

type neonNullPlan struct {
	live           []bool
	mayNull        []bool
	isMask         []bool
	loc            []int8 // pool slot for value vector
	nloc           []int8 // pool slot for null vector (-1 if !mayNull)
	colReg         [MaxCols]int8
	vScr           int8
	vScr2          int8
	vScrMM         int8 // extra scratch for SinkMultiAgg Min/Max when filtered or nullable
	vLaneMask      int8
	vCnt           int8
	vSum           int8
	vMin           int8
	vMax           int8
	aggValReg      [MaxAggs]int8
	aggCntReg      [MaxAggs]int8
	opScr2         int8 // 3rd scratch vector for general OpMul / general OpDivConst / OpModConst
	mulConstLo     []int8
	mulConstHi     []int8
	mulConstHiZero []bool
	bsOne          int8
	bs64           int8
	bsBase         []int8
	bsMask         []int8
	divSlots       []neonDivConstSlot
	divSlotIdx     []int8
	shareDivRegs   bool
}

func (vp *VerifiedProgram) planARM64NEONNullable() (*neonNullPlan, string) {
	pl, reason := vp.planARM64NEONNullableMode(false)
	if reason == "" {
		return pl, ""
	}
	if vp != nil && len(vp.Program.Nodes) > 0 {
		if pl2, reason2 := vp.planARM64NEONNullableMode(true); reason2 == "" {
			return pl2, ""
		}
	}
	return nil, reason
}

func (vp *VerifiedProgram) planARM64NEONNullableMode(shareDivRegs bool) (*neonNullPlan, string) {
	if vp == nil {
		return nil, "nil program"
	}
	p := &vp.Program
	nodes := p.Nodes
	switch p.Sink {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterBitmask, SinkFilterIndices:
	case SinkMultiAgg:
		if len(p.Aggs) == 0 || len(p.Aggs) > MaxAggs {
			return nil, "invalid SinkMultiAgg aggregate count"
		}
		for _, agg := range p.Aggs {
			switch agg.Op {
			case AggCount:
				if agg.ValueNode != -1 && int(agg.ValueNode) >= len(nodes) {
					return nil, "invalid AggCount value node"
				}
			case AggSumI64, AggMinI64, AggMaxI64:
				if agg.ValueNode < 0 || int(agg.ValueNode) >= len(nodes) {
					return nil, "invalid integer agg value node"
				}
			default:
				return nil, "nullable NEON SinkMultiAgg supports integer aggregates only"
			}
		}
	default:
		if sm, ok := LookupSinkMeta(p.Sink); ok {
			return nil, fmt.Sprintf("unsupported nullable NEON sink %s", sm.Name)
		}
		return nil, fmt.Sprintf("unsupported nullable NEON sink %d", p.Sink)
	}

	// Mark live nodes backwards from sink roots.
	live := make([]bool, len(nodes))
	var usedCols [MaxCols]bool
	var markLive func(idx int)
	markLive = func(idx int) {
		if idx < 0 || idx >= len(nodes) || live[idx] {
			return
		}
		live[idx] = true
		n := nodes[idx]
		if n.Op == OpColRef {
			usedCols[n.Col] = true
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
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		markLive(p.ValueNode)
	}
	if p.Sink == SinkMultiAgg {
		for _, agg := range p.Aggs {
			if agg.ValueNode >= 0 {
				markLive(int(agg.ValueNode))
			}
		}
	}

	// Validate ops and compute compile-time mayNull and isMask.
	mayNull := make([]bool, len(nodes))
	isMask := make([]bool, len(nodes))
	needLaneMask := false
	for i, n := range nodes {
		if !live[i] {
			continue
		}
		switch n.Op {
		case OpColRef:
			mayNull[i] = true
			needLaneMask = true
		case OpConstI64, OpParamI64:
			mayNull[i] = false
		case OpNeg, OpAbs:
			mayNull[i] = mayNull[n.A]
		case OpNot:
			mayNull[i] = mayNull[n.A]
			isMask[i] = true
		case OpShl, OpShr:
			if n.B < 0 || int(n.B) >= len(nodes) || nodes[n.B].Op != OpConstI64 {
				return nil, "variable shift not supported in nullable NEON"
			}
			mayNull[i] = mayNull[n.A]
		case OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor:
			mayNull[i] = mayNull[n.A] || mayNull[n.B]
		case OpDivConst, OpModConst:
			if n.Imm == 0 {
				return nil, "div/mod by zero"
			}
			mayNull[i] = mayNull[n.A]
		case OpInBitset64:
			mayNull[i] = mayNull[n.A]
			isMask[i] = true
		case OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpPrefixEq, OpPrefixLt:
			mayNull[i] = mayNull[n.A] || mayNull[n.B]
			isMask[i] = true
		case OpBetween:
			mayNull[i] = mayNull[n.A] || mayNull[n.B] || mayNull[n.C]
			isMask[i] = true
		case OpAnd, OpOr:
			mayNull[i] = mayNull[n.A] || mayNull[n.B]
			isMask[i] = true
		case OpIsNull, OpIsNotNull:
			mayNull[i] = false
			isMask[i] = true
		case OpIsDistinctFrom:
			mayNull[i] = false
			isMask[i] = true
		case OpSelect:
			mayNull[i] = mayNull[n.B] || mayNull[n.C]
			isMask[i] = isMask[n.B] && isMask[n.C]
		case OpCoalesce:
			mayNull[i] = mayNull[n.A] && mayNull[n.B]
			isMask[i] = isMask[n.A] && isMask[n.B]
		case OpNullIf:
			mayNull[i] = true
			isMask[i] = isMask[n.A]
		default:
			if om, ok := LookupOpMeta(n.Op); ok {
				return nil, fmt.Sprintf("unsupported nullable NEON op %s", om.Name)
			}
			return nil, fmt.Sprintf("unsupported nullable NEON op %d", n.Op)
		}
	}

	// Reserve fixed registers from the top of a64VecPool[0..23].
	pl := &neonNullPlan{
		live:           live,
		mayNull:        mayNull,
		isMask:         isMask,
		loc:            make([]int8, len(nodes)),
		nloc:           make([]int8, len(nodes)),
		vScr:           -1,
		vScr2:          -1,
		vScrMM:         -1,
		vLaneMask:      -1,
		vCnt:           -1,
		vSum:           -1,
		vMin:           -1,
		vMax:           -1,
		opScr2:         -1,
		mulConstLo:     make([]int8, len(nodes)),
		mulConstHi:     make([]int8, len(nodes)),
		mulConstHiZero: make([]bool, len(nodes)),
		bsOne:          -1,
		bs64:           -1,
		bsBase:         make([]int8, len(nodes)),
		bsMask:         make([]int8, len(nodes)),
		divSlotIdx:     make([]int8, len(nodes)),
	}
	for i := range nodes {
		pl.loc[i] = -1
		pl.nloc[i] = -1
		pl.mulConstLo[i] = -1
		pl.mulConstHi[i] = -1
		pl.bsBase[i] = -1
		pl.bsMask[i] = -1
		pl.divSlotIdx[i] = -1
	}
	for c := range pl.colReg {
		pl.colReg[c] = -1
	}
	for ai := range MaxAggs {
		pl.aggValReg[ai] = -1
		pl.aggCntReg[ai] = -1
	}

	var nextColGPR uint8
	for c := range p.NumCols {
		if usedCols[c] && int(nextColGPR) < len(a64ColGPRPool) {
			pl.colReg[c] = int8(a64ColGPRPool[nextColGPR])
			nextColGPR++
		}
	}

	top := len(a64VecPool)
	takeTop := func() (int8, bool) {
		if top <= 0 {
			return -1, false
		}
		top--
		return int8(top), true
	}
	var ok bool
	if pl.vScr, ok = takeTop(); !ok {
		return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
	}
	if pl.vScr2, ok = takeTop(); !ok {
		return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
	}
	if needLaneMask {
		if pl.vLaneMask, ok = takeTop(); !ok {
			return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
		}
	}

	switch p.Sink {
	case SinkCount, SinkFilterBitmask:
		if p.FilterNode >= 0 {
			if pl.vCnt, ok = takeTop(); !ok {
				return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
			}
		}
	case SinkSumI64:
		if pl.vCnt, ok = takeTop(); !ok {
			return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
		}
		if pl.vSum, ok = takeTop(); !ok {
			return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
		}
	case SinkMinMaxSumCount:
		if pl.vCnt, ok = takeTop(); !ok {
			return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
		}
		if pl.vSum, ok = takeTop(); !ok {
			return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
		}
		if pl.vMin, ok = takeTop(); !ok {
			return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
		}
		if pl.vMax, ok = takeTop(); !ok {
			return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
		}
	case SinkMultiAgg:
		if p.FilterNode >= 0 {
			if pl.vCnt, ok = takeTop(); !ok {
				return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
			}
		}
		needMMScr := false
		cntByNode := make([]int8, len(nodes))
		for i := range cntByNode {
			cntByNode[i] = -1
		}
		for ai, agg := range p.Aggs {
			if agg.ValueNode >= 0 && mayNull[agg.ValueNode] {
				if cntByNode[agg.ValueNode] < 0 {
					r, ok := takeTop()
					if !ok {
						return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
					}
					cntByNode[agg.ValueNode] = r
				}
				pl.aggCntReg[ai] = cntByNode[agg.ValueNode]
			}
			if agg.Op == AggCount {
				continue
			}
			if pl.aggValReg[ai], ok = takeTop(); !ok {
				return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
			}
			if (agg.Op == AggMinI64 || agg.Op == AggMaxI64) && (p.FilterNode >= 0 || mayNull[agg.ValueNode]) {
				needMMScr = true
			}
		}
		if needMMScr {
			if pl.vScrMM, ok = takeTop(); !ok {
				return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
			}
		}
	}

	// Reserve 3rd scratch and hoisted constant vectors for OpMul/OpInBitset64/OpDivConst/OpModConst.
	pl.shareDivRegs = shareDivRegs
	needOpScr2 := false
	needBSConsts := false
	sharedBVec, sharedBLo, sharedBHi, sharedDLo, sharedDHi := int8(-1), int8(-1), int8(-1), int8(-1), int8(-1)
	divByD := make(map[int64]int8)
	for i, n := range nodes {
		if !live[i] {
			continue
		}
		switch n.Op {
		case OpMul:
			aB := nodes[n.A].Op == OpConstI64 || nodes[n.A].Op == OpParamI64
			bB := nodes[n.B].Op == OpConstI64 || nodes[n.B].Op == OpParamI64
			if aB != bB {
				cIdx := n.B
				if aB {
					cIdx = n.A
				}
				if pl.mulConstLo[cIdx] < 0 {
					r, ok := takeTop()
					if !ok {
						return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
					}
					pl.mulConstLo[cIdx] = r
					hiZero := nodes[cIdx].Op == OpConstI64 && uint64(nodes[cIdx].Imm) <= 0xFFFFFFFF
					pl.mulConstHiZero[cIdx] = hiZero
					if !hiZero {
						rh, ok := takeTop()
						if !ok {
							return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
						}
						pl.mulConstHi[cIdx] = rh
					}
				}
			} else {
				needOpScr2 = true
			}
		case OpInBitset64:
			if n.Mask != 0 {
				needBSConsts = true
				r, ok := takeTop()
				if !ok {
					return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
				}
				pl.bsMask[i] = r
				if n.Imm != 0 {
					rb, ok := takeTop()
					if !ok {
						return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
					}
					pl.bsBase[i] = rb
				}
			}
		case OpDivConst, OpModConst:
			isMod := n.Op == OpModConst
			nbv, nblh, ndl, ndh, sn := neonDivConstNeeds(n.Imm, isMod)
			if sn >= 3 {
				needOpScr2 = true
			}
			allocDivReg := func(dst *int8, shared *int8) bool {
				if shareDivRegs {
					if *shared < 0 {
						r, ok := takeTop()
						if !ok {
							return false
						}
						*shared = r
					}
					*dst = *shared
					return true
				}
				r, ok := takeTop()
				if !ok {
					return false
				}
				*dst = r
				return true
			}
			si, ok := divByD[n.Imm]
			if !ok {
				slot := neonDivConstSlot{d: n.Imm, needMod: isMod, bVec: -1, bLo: -1, bHi: -1, dLo: -1, dHi: -1, dVal: n.Imm}
				if nbv {
					if n.Imm == math.MinInt64 {
						slot.bVecVal = math.MinInt64
					} else {
						slot.bVecVal = ComputeMagicDiv64(n.Imm).Magic
					}
					if !allocDivReg(&slot.bVec, &sharedBVec) {
						return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
					}
				}
				if nblh {
					if !allocDivReg(&slot.bLo, &sharedBLo) || !allocDivReg(&slot.bHi, &sharedBHi) {
						return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
					}
				}
				if ndl {
					if !allocDivReg(&slot.dLo, &sharedDLo) {
						return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
					}
				}
				if ndh {
					if !allocDivReg(&slot.dHi, &sharedDHi) {
						return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
					}
				}
				si = int8(len(pl.divSlots))
				pl.divSlots = append(pl.divSlots, slot)
				divByD[n.Imm] = si
			} else if isMod && !pl.divSlots[si].needMod {
				slot := &pl.divSlots[si]
				slot.needMod = true
				if ndl && slot.dLo < 0 {
					if !allocDivReg(&slot.dLo, &sharedDLo) {
						return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
					}
				}
				if ndh && slot.dHi < 0 {
					if !allocDivReg(&slot.dHi, &sharedDHi) {
						return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
					}
				}
			}
			pl.divSlotIdx[i] = si
		}
	}
	if needBSConsts {
		if pl.bsOne, ok = takeTop(); !ok {
			return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
		}
		if pl.bs64, ok = takeTop(); !ok {
			return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
		}
	}
	if needOpScr2 {
		if pl.opScr2, ok = takeTop(); !ok {
			return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
		}
	}

	poolSize := top
	// Compute lastUse over live nodes (consts/params hoisted for entire loop).
	lastUse := make([]int, len(nodes))
	for i := range lastUse {
		lastUse[i] = -1
	}
	touch := func(idx int32, cur int) {
		if idx >= 0 && lastUse[idx] < cur {
			lastUse[idx] = cur
		}
	}
	for i, n := range nodes {
		if !live[i] {
			continue
		}
		if n.Op == OpConstI64 || n.Op == OpParamI64 {
			lastUse[i] = len(nodes) + 1
			continue
		}
		lastUse[i] = i
		if n.Op == OpShl || n.Op == OpShr {
			touch(n.A, i)
			continue
		}
		arity := opMeta[n.Op].Arity
		if arity >= 1 {
			touch(n.A, i)
		}
		if arity >= 2 {
			touch(n.B, i)
		}
		if arity >= 3 {
			touch(n.C, i)
		}
	}
	if p.FilterNode >= 0 {
		touch(int32(p.FilterNode), len(nodes))
	}
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		touch(int32(p.ValueNode), len(nodes))
	}
	if p.Sink == SinkMultiAgg {
		for _, agg := range p.Aggs {
			if agg.ValueNode >= 0 {
				touch(agg.ValueNode, len(nodes))
			}
		}
	}

	// Linear scan over poolSize regs; free strictly dead regs (lastUse[o] < i)
	// so destination value/null regs never alias inputs during multi-step 3VL ops.
	var owner [32]int
	for r := range owner {
		owner[r] = -1
	}
	freeMask := uint32((uint64(1) << uint(poolSize)) - 1)
	allocReg := func(nodeIdx int) (int8, bool) {
		for r := range poolSize {
			if freeMask&(1<<uint(r)) != 0 {
				freeMask &^= 1 << uint(r)
				owner[r] = nodeIdx
				return int8(r), true
			}
		}
		return -1, false
	}

	// Pre-allocate all hoisted OpConstI64 / OpParamI64 registers so they are
	// pinned for the entire vector loop and never clobbered by transient nodes.
	for i, n := range nodes {
		if !live[i] || (n.Op != OpConstI64 && n.Op != OpParamI64) {
			continue
		}
		vr, ok := allocReg(i)
		if !ok {
			return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
		}
		pl.loc[i] = vr
	}

	for i, n := range nodes {
		if !live[i] || n.Op == OpConstI64 || n.Op == OpParamI64 {
			continue
		}
		for r := range poolSize {
			if o := owner[r]; o >= 0 && lastUse[o] < i {
				owner[r] = -1
				freeMask |= 1 << uint(r)
			}
		}
		vr, ok := allocReg(i)
		if !ok {
			return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
		}
		pl.loc[i] = vr
		if mayNull[i] {
			nr, ok := allocReg(i)
			if !ok {
				return nil, "nullable NEON register pressure exceeds 24 caller-saved NEON registers"
			}
			pl.nloc[i] = nr
		}
	}
	return pl, ""
}
