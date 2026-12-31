package exprjit

import "fmt"

// EmitARM64CompressedNEON compiles a pure compressed-column scan/filter/aggregate
// program into a statically verified ARM64 kernel that processes 4 packed rows per
// iteration using single narrow loads (LDRB/LDRH/LDRW/LDR X) and 2-wide NEON
// extraction/ALU with zero unpacking into []int64.
//
// Supported sinks: SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterBitmask,
// SinkFilterIndices. Trailing 0..3 rows are finished by a scalar tail loop.
// Returns a descriptive ErrUnsupported for any unsupported program shape.
func (vp *VerifiedProgram) EmitARM64CompressedNEON() ([]uint32, []byte, error) {
	return vp.emitARM64CompressedNEON(false)
}

// EmitARM64CompressedNEONNoNull compiles a compressed-column ARM64 NEON kernel
// assuming every input column has zero NULLs (checked at dispatch time via
// ColNulls/ColNoNullMask). Dropping per-column null masks frees vector registers
// so multi-column queries keep pinned width constants and emit zero null checks.
func (vp *VerifiedProgram) EmitARM64CompressedNEONNoNull() ([]uint32, []byte, error) {
	return vp.emitARM64CompressedNEON(true)
}

func (vp *VerifiedProgram) emitARM64CompressedNEON(noNull bool) ([]uint32, []byte, error) {
	if vp == nil || len(vp.Program.Nodes) > MaxOps {
		return nil, nil, ErrInvalidIR
	}
	p := &vp.Program
	if noNull && canUseNarrow32Compressed(p) {
		if words, raw, err := vp.emitARM64CompressedNEONNarrow32(); err == nil {
			return words, raw, nil
		}
	}
	pl, err := planARM64CompressedNEON(p, noNull)
	if err != nil {
		return nil, nil, err
	}

	var a a64Scalar
	a.allocate(p)

	vreg := func(slot int8) uint32 {
		return a64VecPool[slot]
	}
	vScr0 := vreg(pl.vScr0)
	vScr1 := vreg(pl.vScr1)
	vScr2 := vreg(pl.vScr2)
	vOne := vreg(pl.vOne)
	var vLaneMask uint32
	if pl.vLaneMask >= 0 {
		vLaneMask = vreg(pl.vLaneMask)
	}

	// Prologue: load RowCount into X2; return immediately if 0.
	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.movZ(a64Row, 0, 0)

	// If RowCount < 4, skip the 4-row main loop and its NEON flush.
	a.cmpImm(a64Count, 4)
	skipMain := a.pos()
	a.bCond(a64CondLT, 0)

	// Initialize pinned vector constants once before the main loop.
	a.movZ(a64TmpA, 1, 0)
	a.dup2D(vOne, a64TmpA)
	if pl.vLaneMask >= 0 {
		// vLaneMask = {1, 2} via args.Spill[0..1].
		a.ldrOff(a64TmpC, a64Args, offSpill)
		a.movZ(a64TmpA, 1, 0)
		a.strOff(a64TmpA, a64TmpC, 0)
		a.movZ(a64TmpA, 2, 0)
		a.strOff(a64TmpA, a64TmpC, 8)
		a.ldrQOff(vLaneMask, a64TmpC, 0)
	}

	if pl.v64 >= 0 {
		a.movZ(a64TmpA, 64, 0)
		a.dup2D(vreg(pl.v64), a64TmpA)
	}
	for wi, w := range compressedWidths {
		wc := &pl.widthConst[wi]
		if !pl.pinWidths || wc.mask < 0 {
			continue
		}
		mask := uint64(1)<<w - 1
		a.loadImm64(a64TmpA, int64(mask))
		a.dup2D(vreg(wc.mask), a64TmpA)
		// Load pair 0 shift vector {0, -w} via args.Spill[0..1].
		a.ldrOff(a64TmpC, a64Args, offSpill)
		a.movZ(a64TmpA, 0, 0)
		a.strOff(a64TmpA, a64TmpC, 0)
		a.loadImm64(a64TmpA, -int64(w))
		a.strOff(a64TmpA, a64TmpC, 8)
		a.ldrQOff(vreg(wc.sh0), a64TmpC, 0)
		if w != 32 {
			// Load pair 1 shift vector {-2w, -3w} via args.Spill[0..1].
			a.loadImm64(a64TmpA, -int64(2*w))
			a.strOff(a64TmpA, a64TmpC, 0)
			a.loadImm64(a64TmpA, -int64(3*w))
			a.strOff(a64TmpA, a64TmpC, 8)
			a.ldrQOff(vreg(wc.sh1), a64TmpC, 0)
		}
	}

	// Hoist constants, runtime parameters, and InBitset64 masks/bases.
	for i, n := range p.Nodes {
		switch n.Op {
		case OpConstI64:
			a.loadImm64(a64TmpA, n.Imm)
			a.dup2D(vreg(pl.vLoc[i]), a64TmpA)
		case OpParamI64:
			a.ldrOff(a64TmpA, a64Args, offParams+uint32(n.Imm)*8)
			a.dup2D(vreg(pl.vLoc[i]), a64TmpA)
		case OpInBitset64:
			if n.Mask != 0 {
				a.loadImm64(a64TmpA, int64(n.Mask))
				a.dup2D(vreg(pl.bsMask[i]), a64TmpA)
				if n.Imm != 0 {
					a.loadImm64(a64TmpA, n.Imm)
					a.dup2D(vreg(pl.bsBase[i]), a64TmpA)
				}
			}
		case OpColRefFOR:
			if pl.forBase[i] >= 0 {
				a.ldrOff(a64TmpA, a64Args, offCompressedBase+uint32(n.Col)*8)
				if n.Imm != 0 {
					a.loadImm64(a64TmpB, n.Imm)
					a.add(a64TmpA, a64TmpA, a64TmpB)
				}
				a.dup2D(vreg(pl.forBase[i]), a64TmpA)
			}
		}
	}

	// Initialize NEON sink accumulators.
	if pl.vCnt >= 0 {
		vc := vreg(pl.vCnt)
		a.neonEor16B(vc, vc, vc)
	}
	if pl.vSum >= 0 {
		vs := vreg(pl.vSum)
		a.neonEor16B(vs, vs, vs)
	}
	if pl.vMin >= 0 {
		a.loadImm64(a64TmpA, 0x7FFFFFFFFFFFFFFF)
		a.dup2D(vreg(pl.vMin), a64TmpA)
	}
	if pl.vMax >= 0 {
		a.loadImm64(a64TmpA, -1<<63)
		a.dup2D(vreg(pl.vMax), a64TmpA)
	}

	// Hoist active compressed column base pointers into callee-saved X19..X26.
	var colPtrGPR [MaxCols]int8
	for c := range colPtrGPR {
		colPtrGPR[c] = -1
	}
	ptrPool := [8]uint32{19, 20, 21, 22, 23, 24, 25, 26}
	nextPtr := 0
	for c := range p.NumCols {
		if pl.colWidth[c] != 0 && nextPtr < len(ptrPool) {
			colPtrGPR[c] = int8(ptrPool[nextPtr])
			a.ldrOff(ptrPool[nextPtr], a64Args, offCompressedCols+uint32(c)*8)
			nextPtr++
		}
	}

	// 4-row unrolled packed main loop.
	mainLoop := a.pos()
	for c := range p.NumCols {
		if pl.colWidth[c] == 0 {
			continue
		}
		regLo := uint32(pl.colGPR[c])
		baseReg := a64TmpA
		if colPtrGPR[c] >= 0 {
			baseReg = uint32(colPtrGPR[c])
		} else {
			a.ldrOff(a64TmpA, a64Args, offCompressedCols+uint32(c)*8)
		}
		switch pl.colWidth[c] {
		case 2:
			a.lsrImm(a64TmpC, a64Row, 2)
			a.ldrbIdx(regLo, baseReg, a64TmpC)
		case 4:
			a.lsrImm(a64TmpC, a64Row, 2)
			a.ldrhIdx(regLo, baseReg, a64TmpC)
		case 8:
			a.lsrImm(a64TmpC, a64Row, 2)
			a.ldrwIdx(regLo, baseReg, a64TmpC)
		case 16:
			a.lsrImm(a64TmpC, a64Row, 2)
			a.ldrIdx8(regLo, baseReg, a64TmpC)
		case 32:
			regHi := uint32(pl.colGPRHi[c])
			a.lsrImm(a64TmpC, a64Row, 1)
			a.ldrIdx8(regLo, baseReg, a64TmpC)
			a.addImm(a64TmpC, a64TmpC, 1)
			a.ldrIdx8(regHi, baseReg, a64TmpC)
		}
	}

	if p.Sink == SinkFilterBitmask {
		a.movZ(a64NullLo, 0, 0) // X6 accumulates 4-bit pass mask for rows r..r+3
	}

	emitNullOrZero := func(slot int8, dst uint32) uint32 {
		if slot >= 0 {
			return vreg(slot)
		}
		a.neonEor16B(dst, dst, dst)
		return dst
	}

	emitPair := func(pairIdx uint32) {
		for i, n := range p.Nodes {
			if n.Op == OpConstI64 || n.Op == OpParamI64 {
				continue
			}
			vd := vreg(pl.vLoc[i])
			var vn uint32
			hasNull := pl.vNull[i] >= 0
			if hasNull {
				vn = vreg(pl.vNull[i])
			}
			switch n.Op {
			case OpColRefBitPacked, OpColRefZigZagW, OpColRefFOR:
				c := int(n.Col)
				wi := compressedWidthIndex(n.Mask)
				wc := &pl.widthConst[wi]
				gpr := uint32(pl.colGPR[c])
				if n.Mask == 32 && pairIdx == 1 {
					gpr = uint32(pl.colGPRHi[c])
				}
				if pl.pinWidths {
					sh := vreg(wc.sh0)
					if n.Mask != 32 && pairIdx == 1 {
						sh = vreg(wc.sh1)
					}
					a.dup2D(vd, gpr)
					a.neonUshl2D(vd, vd, sh)
					a.neonAnd16B(vd, vd, vreg(wc.mask))
				} else {
					w := n.Mask
					s0, s1 := int64(0), -int64(w)
					if w != 32 && pairIdx == 1 {
						s0, s1 = -int64(2*w), -int64(3*w)
					}
					a.ldrOff(a64TmpC, a64Args, offSpill)
					a.loadImm64(a64TmpA, s0)
					a.strOff(a64TmpA, a64TmpC, 0)
					a.loadImm64(a64TmpA, s1)
					a.strOff(a64TmpA, a64TmpC, 8)
					a.ldrQOff(vScr0, a64TmpC, 0)
					a.dup2D(vd, gpr)
					a.neonUshl2D(vd, vd, vScr0)
					mask := uint64(1)<<w - 1
					a.loadImm64(a64TmpA, int64(mask))
					a.dup2D(vScr0, a64TmpA)
					a.neonAnd16B(vd, vd, vScr0)
				}
				if n.Op == OpColRefZigZagW {
					a.neonAnd16B(vScr0, vd, vOne)
					a.neonNeg2D(vScr0, vScr0)
					a.neonUshr2DImm(vd, vd, 1)
					a.neonEor16B(vd, vd, vScr0)
				} else if n.Op == OpColRefFOR {
					if pl.forBase[i] >= 0 {
						a.neonAdd2D(vd, vd, vreg(pl.forBase[i]))
					} else {
						a.ldrOff(a64TmpA, a64Args, offCompressedBase+uint32(c)*8)
						if n.Imm != 0 {
							a.loadImm64(a64TmpB, n.Imm)
							a.add(a64TmpA, a64TmpA, a64TmpB)
						}
						a.dup2D(vScr0, a64TmpA)
						a.neonAdd2D(vd, vd, vScr0)
					}
				}
				if hasNull {
					// Expand 2-bit null mask for this pair from ColNulls[c].
					a.ldrOff(a64TmpB, a64Args, offColNulls+uint32(c)*8)
					noNullLbl := a.pos()
					a.cbz(a64TmpB, 0)
					a.lsrImm(a64TmpC, a64Row, 6)
					a.ldrIdx8(a64TmpB, a64TmpB, a64TmpC)
					a.lsrv(a64TmpB, a64TmpB, a64Row)
					if pairIdx == 1 {
						a.lsrImm(a64TmpB, a64TmpB, 2)
					}
					a.dup2D(vn, a64TmpB)
					a.neonCmtst2D(vn, vn, vLaneMask)
					doneNull := a.pos()
					a.b(0)
					a.patchCBZ(noNullLbl, a64TmpB, a.pos())
					a.neonEor16B(vn, vn, vn)
					a.patchB(doneNull, a.pos())
				}

			case OpNeg:
				a.neonNeg2D(vd, vreg(pl.vLoc[n.A]))
				if hasNull {
					a.neonOrr16B(vn, vreg(pl.vNull[n.A]), vreg(pl.vNull[n.A]))
				}
			case OpAbs:
				a.neonAbs2D(vd, vreg(pl.vLoc[n.A]))
				if hasNull {
					a.neonOrr16B(vn, vreg(pl.vNull[n.A]), vreg(pl.vNull[n.A]))
				}
			case OpNot:
				a.neonNot16B(vd, vreg(pl.vLoc[n.A]))
				if hasNull {
					a.neonOrr16B(vn, vreg(pl.vNull[n.A]), vreg(pl.vNull[n.A]))
				}
			case OpInBitset64:
				var bsBase uint32
				if n.Imm != 0 && n.Mask != 0 {
					bsBase = vreg(pl.bsBase[i])
				}
				var bsMask uint32
				if n.Mask != 0 {
					bsMask = vreg(pl.bsMask[i])
				}
				a.emitNEONInBitset642D(vd, vreg(pl.vLoc[n.A]), bsBase, bsMask, vreg(pl.v64), vOne, vScr0, vScr1, n.Imm, n.Mask)
				if hasNull {
					a.neonOrr16B(vn, vreg(pl.vNull[n.A]), vreg(pl.vNull[n.A]))
				}

			case OpShl, OpShr:
				va := vreg(pl.vLoc[n.A])
				sh := uint32(uint64(p.Nodes[n.B].Imm) & 63)
				if sh == 0 {
					a.neonOrr16B(vd, va, va)
				} else if n.Op == OpShl {
					a.neonShl2DImm(vd, va, sh)
				} else {
					a.neonSshr2DImm(vd, va, sh)
				}
				if hasNull {
					if pl.vNull[n.A] >= 0 {
						a.neonOrr16B(vn, vreg(pl.vNull[n.A]), vreg(pl.vNull[n.A]))
					} else {
						a.neonEor16B(vn, vn, vn)
					}
				}

			case OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor,
				OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpMin2, OpMax2:
				va := vreg(pl.vLoc[n.A])
				vb := vreg(pl.vLoc[n.B])
				switch n.Op {
				case OpAdd:
					a.neonAdd2D(vd, va, vb)
				case OpSub:
					a.neonSub2D(vd, va, vb)
				case OpMul:
					a.emitNEONMul2D(vd, va, vb, vScr0, vScr1, vScr2)
				case OpBitAnd:
					a.neonAnd16B(vd, va, vb)
				case OpBitOr:
					a.neonOrr16B(vd, va, vb)
				case OpBitXor:
					a.neonEor16B(vd, va, vb)
				case OpEq:
					a.neonCmeq2D(vd, va, vb)
				case OpNe:
					a.neonCmeq2D(vd, va, vb)
					a.neonNot16B(vd, vd)
				case OpGt:
					a.neonCmgt2D(vd, va, vb)
				case OpGe:
					a.neonCmge2D(vd, va, vb)
				case OpLt:
					a.neonCmgt2D(vd, vb, va)
				case OpLe:
					a.neonCmge2D(vd, vb, va)
				case OpMin2:
					a.neonCmgt2D(vScr0, va, vb)
					a.neonBsl16B(vScr0, vb, va)
					a.neonOrr16B(vd, vScr0, vScr0)
				case OpMax2:
					a.neonCmgt2D(vScr0, va, vb)
					a.neonBsl16B(vScr0, va, vb)
					a.neonOrr16B(vd, vScr0, vScr0)
				}
				if hasNull {
					aN := pl.vNull[n.A]
					bN := pl.vNull[n.B]
					switch {
					case aN >= 0 && bN >= 0:
						a.neonOrr16B(vn, vreg(aN), vreg(bN))
					case aN >= 0:
						a.neonOrr16B(vn, vreg(aN), vreg(aN))
					case bN >= 0:
						a.neonOrr16B(vn, vreg(bN), vreg(bN))
					default:
						a.neonEor16B(vn, vn, vn)
					}
				}

			case OpBetween:
				va := vreg(pl.vLoc[n.A])
				vb := vreg(pl.vLoc[n.B])
				vc := vreg(pl.vLoc[n.C])
				if !hasNull && pl.vNull[n.A] < 0 && pl.vNull[n.B] < 0 && pl.vNull[n.C] < 0 {
					a.neonCmge2D(vd, va, vb)
					a.neonCmge2D(vScr0, vc, va)
					a.neonAnd16B(vd, vd, vScr0)
					break
				}
				aN := emitNullOrZero(pl.vNull[n.A], vScr0)
				bN := emitNullOrZero(pl.vNull[n.B], vScr1)
				a.neonCmge2D(vd, va, vb)    // ge
				a.neonOrr16B(vScr0, aN, bN) // gNull
				a.neonOrr16B(vScr1, vd, vScr0)
				a.neonNot16B(vScr1, vScr1) // gFalse
				if hasNull {
					a.neonOrr16B(vn, vScr0, vScr0) // save gNull in vn temporarily
				}
				a.neonOrr16B(vScr2, vScr1, vScr1) // save gFalse in vScr2
				a.neonCmge2D(vScr0, vc, va)       // le
				var aN2, cN uint32
				if pl.vNull[n.A] >= 0 {
					aN2 = vreg(pl.vNull[n.A])
				} else {
					aN2 = vScr1
					a.neonEor16B(aN2, aN2, aN2)
				}
				if pl.vNull[n.C] >= 0 {
					cN = vreg(pl.vNull[n.C])
				} else if aN2 == vScr1 {
					cN = vScr1
				} else {
					cN = vScr1
					a.neonEor16B(cN, cN, cN)
				}
				a.neonOrr16B(vScr1, aN2, cN) // lNull
				if hasNull {
					a.neonOrr16B(vn, vn, vScr1) // anyNull = gNull | lNull
				}
				a.neonOrr16B(vScr1, vScr0, vScr1) // le | lNull
				a.neonNot16B(vScr1, vScr1)        // lFalse
				a.neonOrr16B(vScr2, vScr2, vScr1) // anyFalse = gFalse | lFalse
				a.neonAnd16B(vd, vd, vScr0)       // ge & le
				if hasNull {
					a.neonBic16B(vd, vd, vn)    // outVal = (ge & le) &^ anyNull
					a.neonBic16B(vn, vn, vScr2) // outNull = anyNull &^ anyFalse
				}

			case OpAnd:
				va := vreg(pl.vLoc[n.A])
				vb := vreg(pl.vLoc[n.B])
				a.neonAnd16B(vd, va, vb)
				if hasNull {
					aN := emitNullOrZero(pl.vNull[n.A], vScr0)
					bN := emitNullOrZero(pl.vNull[n.B], vScr1)
					a.neonOrr16B(vScr2, aN, bN) // anyNull
					a.neonBic16B(vd, vd, vScr2) // outVal = (a & b) &^ anyNull
					a.neonOrr16B(vn, vScr2, vScr2)
					// aF = NOT(va | aN), bF = NOT(vb | bN)
					a.neonOrr16B(vScr0, va, aN)
					a.neonNot16B(vScr0, vScr0)
					if pl.vNull[n.B] >= 0 {
						bN = vreg(pl.vNull[n.B])
					} else {
						bN = vScr1
						a.neonEor16B(bN, bN, bN)
					}
					a.neonOrr16B(vScr1, vb, bN)
					a.neonNot16B(vScr1, vScr1)
					a.neonOrr16B(vScr0, vScr0, vScr1) // anyFalse
					a.neonBic16B(vn, vn, vScr0)       // outNull = anyNull &^ anyFalse
				}

			case OpOr:
				va := vreg(pl.vLoc[n.A])
				vb := vreg(pl.vLoc[n.B])
				if !hasNull && pl.vNull[n.A] < 0 && pl.vNull[n.B] < 0 {
					a.neonOrr16B(vd, va, vb)
					break
				}
				aN := emitNullOrZero(pl.vNull[n.A], vScr0)
				a.neonBic16B(vScr0, va, aN) // aT
				bN := emitNullOrZero(pl.vNull[n.B], vScr1)
				a.neonBic16B(vScr1, vb, bN) // bT
				a.neonOrr16B(vd, vScr0, vScr1)
				if hasNull {
					aN2 := emitNullOrZero(pl.vNull[n.A], vScr0)
					bN2 := emitNullOrZero(pl.vNull[n.B], vScr1)
					a.neonOrr16B(vn, aN2, bN2)
					a.neonBic16B(vn, vn, vd)
				}

			case OpSelect:
				va := vreg(pl.vLoc[n.A])
				vb := vreg(pl.vLoc[n.B])
				vc := vreg(pl.vLoc[n.C])
				if !hasNull && pl.vNull[n.A] < 0 && pl.vNull[n.B] < 0 && pl.vNull[n.C] < 0 {
					a.neonOrr16B(vScr0, va, va)
					a.neonBsl16B(vScr0, vb, vc)
					a.neonOrr16B(vd, vScr0, vScr0)
					break
				}
				aN := emitNullOrZero(pl.vNull[n.A], vScr0)
				a.neonBic16B(vScr1, va, aN) // condT
				a.neonOrr16B(vScr0, vScr1, vScr1)
				a.neonBsl16B(vScr0, vb, vc)
				a.neonOrr16B(vd, vScr0, vScr0)
				if hasNull {
					bN := emitNullOrZero(pl.vNull[n.B], vScr0)
					cN := emitNullOrZero(pl.vNull[n.C], vScr2)
					a.neonBsl16B(vScr1, bN, cN)
					a.neonOrr16B(vn, vScr1, vScr1)
				}

			case OpCoalesce:
				va := vreg(pl.vLoc[n.A])
				vb := vreg(pl.vLoc[n.B])
				if !hasNull && pl.vNull[n.A] < 0 {
					a.neonOrr16B(vd, va, va)
					break
				}
				aN := emitNullOrZero(pl.vNull[n.A], vScr0)
				a.neonOrr16B(vScr1, aN, aN)
				a.neonBsl16B(vScr1, vb, va)
				a.neonOrr16B(vd, vScr1, vScr1)
				if hasNull {
					bN := emitNullOrZero(pl.vNull[n.B], vScr1)
					a.neonAnd16B(vn, aN, bN)
				}

			case OpIsNull:
				if pl.vNull[n.A] < 0 {
					a.neonEor16B(vd, vd, vd)
					break
				}
				aN := emitNullOrZero(pl.vNull[n.A], vScr0)
				a.neonOrr16B(vd, aN, aN)

			case OpIsNotNull:
				if pl.vNull[n.A] < 0 {
					a.neonCmeq2D(vd, vOne, vOne)
					break
				}
				aN := emitNullOrZero(pl.vNull[n.A], vScr0)
				a.neonNot16B(vd, aN)

			case OpNullIf:
				va := vreg(pl.vLoc[n.A])
				vb := vreg(pl.vLoc[n.B])
				a.neonCmeq2D(vScr0, va, vb)
				aN := emitNullOrZero(pl.vNull[n.A], vScr1)
				bN := emitNullOrZero(pl.vNull[n.B], vScr2)
				a.neonOrr16B(vScr2, aN, bN)
				a.neonBic16B(vScr0, vScr0, vScr2) // eq && !aN && !bN
				a.neonBic16B(vd, va, vScr0)
				if hasNull {
					a.neonOrr16B(vn, aN, vScr0)
				}

			case OpIsDistinctFrom:
				va := vreg(pl.vLoc[n.A])
				vb := vreg(pl.vLoc[n.B])
				if pl.vNull[n.A] < 0 && pl.vNull[n.B] < 0 {
					a.neonCmeq2D(vd, va, vb)
					a.neonNot16B(vd, vd)
					break
				}
				a.neonCmeq2D(vScr0, va, vb)
				a.neonNot16B(vScr0, vScr0) // valNe
				aN := emitNullOrZero(pl.vNull[n.A], vScr1)
				bN := emitNullOrZero(pl.vNull[n.B], vScr2)
				a.neonEor16B(vd, aN, bN)          // diffN
				a.neonOrr16B(vScr1, aN, bN)       // anyN
				a.neonNot16B(vScr1, vScr1)        // neitherNull
				a.neonAnd16B(vScr0, vScr0, vScr1) // neitherNull & valNe
				a.neonOrr16B(vd, vd, vScr0)
			}
		}

		// Compute passMask in vScr0 (all-1s where filter is non-null true).
		if p.FilterNode >= 0 {
			fv := vreg(pl.vLoc[p.FilterNode])
			if pl.vNull[p.FilterNode] >= 0 {
				a.neonBic16B(vScr0, fv, vreg(pl.vNull[p.FilterNode]))
			} else {
				a.neonOrr16B(vScr0, fv, fv)
			}
		} else {
			a.neonCmeq2D(vScr0, vOne, vOne)
		}

		switch p.Sink {
		case SinkCount:
			// valid is all-1s (-1) for passing lanes, 0 otherwise.
			a.neonSub2D(vreg(pl.vCnt), vreg(pl.vCnt), vScr0)

		case SinkSumI64, SinkMinMaxSumCount:
			vv := vreg(pl.vLoc[p.ValueNode])
			if pl.vNull[p.ValueNode] >= 0 {
				a.neonBic16B(vScr0, vScr0, vreg(pl.vNull[p.ValueNode]))
			}
			a.neonSub2D(vreg(pl.vCnt), vreg(pl.vCnt), vScr0)
			a.neonAnd16B(vScr1, vv, vScr0)
			a.neonAdd2D(vreg(pl.vSum), vreg(pl.vSum), vScr1)
			if p.Sink == SinkMinMaxSumCount {
				vm := vreg(pl.vMin)
				a.neonCmgt2D(vScr1, vm, vv)
				a.neonAnd16B(vScr1, vScr1, vScr0)
				a.neonBsl16B(vScr1, vv, vm)
				a.neonOrr16B(vm, vScr1, vScr1)

				vx := vreg(pl.vMax)
				a.neonCmgt2D(vScr1, vv, vx)
				a.neonAnd16B(vScr1, vScr1, vScr0)
				a.neonBsl16B(vScr1, vv, vx)
				a.neonOrr16B(vx, vScr1, vScr1)
			}

		case SinkFilterBitmask:
			a.umovD(a64TmpA, vScr0, 0)
			a.umovD(a64TmpB, vScr0, 1)
			a.movZ(a64TmpC, 1, 0)
			a.and(a64TmpA, a64TmpA, a64TmpC)
			a.and(a64TmpB, a64TmpB, a64TmpC)
			a.add(a64TmpB, a64TmpB, a64TmpB) // lane 1 << 1
			a.orr(a64TmpA, a64TmpA, a64TmpB) // 2-bit pair mask
			if pairIdx == 1 {
				a.add(a64TmpA, a64TmpA, a64TmpA)
				a.add(a64TmpA, a64TmpA, a64TmpA) // shift pair 1 into bits 2..3
			}
			a.orr(a64NullLo, a64NullLo, a64TmpA)

		case SinkFilterIndices:
			for lane := range uint32(2) {
				rowOff := pairIdx*2 + lane
				a.umovD(a64TmpA, vScr0, lane)
				skipLane := a.pos()
				a.cbz(a64TmpA, 0)
				a.ldrOff(a64TmpA, a64Args, offOutCount)
				a.ldrOff(a64TmpB, a64Args, offRowBase)
				a.add(a64TmpB, a64TmpB, a64Row)
				if rowOff > 0 {
					a.addImm(a64TmpB, a64TmpB, rowOff)
				}
				a.ldrOff(a64TmpC, a64Args, offOutIndices)
				a.strWIdx4(a64TmpB, a64TmpC, a64TmpA)
				a.addImm(a64TmpA, a64TmpA, 1)
				a.strOff(a64TmpA, a64Args, offOutCount)
				a.patchCBZ(skipLane, a64TmpA, a.pos())
			}
		}
	}

	emitPair(0)
	emitPair(1)

	if p.Sink == SinkFilterBitmask {
		// One bitmask RMW per 4-row batch (X1 % 4 == 0 guarantees same uint64 word).
		skipBM := a.pos()
		a.cbz(a64NullLo, 0)
		a.ldrOff(a64TmpA, a64Args, offOutBitmaskPtr)
		a.lsrImm(a64TmpB, a64Row, 6)
		a.ldrIdx8(a64TmpC, a64TmpA, a64TmpB)
		a.lslv(a64NullHi, a64NullLo, a64Row)
		a.orr(a64TmpC, a64TmpC, a64NullHi)
		a.strIdx8(a64TmpC, a64TmpA, a64TmpB)
		// Add 4-bit popcount(X6) to OutCount.
		a.movZ(a64TmpC, 1, 0)
		a.and(a64TmpA, a64NullLo, a64TmpC)
		a.lsrImm(a64TmpB, a64NullLo, 1)
		a.and(a64TmpB, a64TmpB, a64TmpC)
		a.add(a64TmpA, a64TmpA, a64TmpB)
		a.lsrImm(a64TmpB, a64NullLo, 2)
		a.and(a64TmpB, a64TmpB, a64TmpC)
		a.add(a64TmpA, a64TmpA, a64TmpB)
		a.lsrImm(a64TmpB, a64NullLo, 3)
		a.and(a64TmpB, a64TmpB, a64TmpC)
		a.add(a64TmpA, a64TmpA, a64TmpB)
		a.ldrOff(a64TmpB, a64Args, offOutCount)
		a.add(a64TmpB, a64TmpB, a64TmpA)
		a.strOff(a64TmpB, a64Args, offOutCount)
		a.patchCBZ(skipBM, a64NullLo, a.pos())
	}

	// Exact 4-row unroll loop tail required by VerifyARM64Code:
	// ADD X1, X1, #4; ADD X3, X1, #3; CMP X3, X2; B.LT mainLoop
	a.addImm(a64Row, a64Row, 4)
	a.addImm(a64TmpA, a64Row, 3)
	a.cmp(a64TmpA, a64Count)
	a.bCond(a64CondLT, mainLoop-a.pos())

	// Flush NEON accumulators into args.Out*.
	switch p.Sink {
	case SinkCount:
		a.umovD(a64TmpA, vreg(pl.vCnt), 0)
		a.umovD(a64TmpB, vreg(pl.vCnt), 1)
		a.add(a64TmpA, a64TmpA, a64TmpB)
		a.ldrOff(a64TmpB, a64Args, offOutCount)
		a.add(a64TmpB, a64TmpB, a64TmpA)
		a.strOff(a64TmpB, a64Args, offOutCount)

	case SinkSumI64, SinkMinMaxSumCount:
		if p.Sink == SinkMinMaxSumCount {
			for lane := range uint32(2) {
				a.umovD(a64TmpA, vreg(pl.vCnt), lane)
				skipLane := a.pos()
				a.cbz(a64TmpA, 0)
				a.umovD(a64NullLo, vreg(pl.vMin), lane)
				a.umovD(a64NullHi, vreg(pl.vMax), lane)
				a.ldrOff(a64TmpB, a64Args, offHasMin)
				hasInit := a.pos()
				a.cbnz(a64TmpB, 0)
				a.strOff(a64NullLo, a64Args, offOutMin)
				a.strOff(a64NullHi, a64Args, offOutMax)
				a.movZ(a64TmpB, 1, 0)
				a.strOff(a64TmpB, a64Args, offHasMin)
				doneLane := a.pos()
				a.b(0)
				a.patchCBNZ(hasInit, a64TmpB, a.pos())
				a.ldrOff(a64TmpB, a64Args, offOutMin)
				a.cmp(a64NullLo, a64TmpB)
				a.csel(a64TmpB, a64NullLo, a64TmpB, a64CondLT)
				a.strOff(a64TmpB, a64Args, offOutMin)
				a.ldrOff(a64TmpB, a64Args, offOutMax)
				a.cmp(a64NullHi, a64TmpB)
				a.csel(a64TmpB, a64NullHi, a64TmpB, a64CondGT)
				a.strOff(a64TmpB, a64Args, offOutMax)
				a.patchB(doneLane, a.pos())
				a.patchCBZ(skipLane, a64TmpA, a.pos())
			}
		}
		a.umovD(a64TmpA, vreg(pl.vSum), 0)
		a.umovD(a64TmpB, vreg(pl.vSum), 1)
		a.add(a64TmpA, a64TmpA, a64TmpB)
		a.ldrOff(a64TmpB, a64Args, offOutSum)
		a.add(a64TmpB, a64TmpB, a64TmpA)
		a.strOff(a64TmpB, a64Args, offOutSum)
		a.umovD(a64TmpA, vreg(pl.vCnt), 0)
		a.umovD(a64TmpB, vreg(pl.vCnt), 1)
		a.add(a64TmpA, a64TmpA, a64TmpB)
		a.ldrOff(a64TmpB, a64Args, offOutCount)
		a.add(a64TmpB, a64TmpB, a64TmpA)
		a.strOff(a64TmpB, a64Args, offOutCount)
	}

	// Scalar tail loop for remaining 0..3 rows.
	tailGuard := a.pos()
	a.patchBCond(skipMain, a64CondLT, tailGuard)
	a.cmp(a64Row, a64Count)
	skipTail := a.pos()
	a.bCond(a64CondHS, 0)

	tailHead := a.pos()
	a.movZ(a64NullLo, 0, 0)
	a.movZ(a64NullHi, 0, 0)
	for i, n := range p.Nodes {
		if err := a.emitNode(i, n); err != nil {
			return nil, nil, err
		}
	}
	a.emitSink(p)
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, tailHead-a.pos())

	retPos := a.pos()
	a.patchCBZ(earlyRet, a64Count, retPos)
	a.patchBCond(skipTail, a64CondHS, retPos)
	a.emit(a64RET)

	label := "compressed-neon"
	if noNull {
		label = "compressed-neon-nonull"
	}
	return a.finalize(VerifyARM64Code, label)
}

var compressedWidths = [5]uint64{2, 4, 8, 16, 32}

func compressedWidthIndex(w uint64) int {
	switch w {
	case 2:
		return 0
	case 4:
		return 1
	case 8:
		return 2
	case 16:
		return 3
	case 32:
		return 4
	default:
		return -1
	}
}

type compWidthConst struct {
	mask int8
	sh0  int8
	sh1  int8
}

type compNEONPlan struct {
	pinWidths           bool
	vScr0, vScr1, vScr2 int8
	vOne, vLaneMask     int8
	v64                 int8
	vCnt, vSum          int8
	vMin, vMax          int8
	widthConst          [5]compWidthConst
	colWidth            [MaxCols]uint64
	colGPR              [MaxCols]int8
	colGPRHi            [MaxCols]int8
	vLoc                [MaxOps]int8
	vNull               [MaxOps]int8
	bsMask              [MaxOps]int8
	bsBase              [MaxOps]int8
	forBase             [MaxOps]int8
}

func planARM64CompressedNEON(p *Program, noNull bool) (*compNEONPlan, error) {
	pl, err := tryPlanARM64CompressedNEON(p, true, noNull)
	if err == nil {
		return pl, nil
	}
	// Retry without pinning per-width shift/mask vectors if register pressure caused overflow.
	pl2, err2 := tryPlanARM64CompressedNEON(p, false, noNull)
	if err2 == nil {
		return pl2, nil
	}
	return nil, err
}

func tryPlanARM64CompressedNEON(p *Program, pinWidths, noNull bool) (*compNEONPlan, error) {
	switch p.Sink {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterBitmask, SinkFilterIndices:
	default:
		return nil, fmt.Errorf("%w: compressed NEON does not support sink %s", ErrUnsupported, sinkMeta[p.Sink].Name)
	}

	pl := &compNEONPlan{
		pinWidths: pinWidths,
		vLaneMask: -1,
		v64:       -1, vCnt: -1, vSum: -1, vMin: -1, vMax: -1,
	}
	for i := range pl.widthConst {
		pl.widthConst[i] = compWidthConst{mask: -1, sh0: -1, sh1: -1}
	}
	for i := range pl.colGPR {
		pl.colGPR[i] = -1
		pl.colGPRHi[i] = -1
	}
	for i := range pl.vLoc {
		pl.vLoc[i] = -1
		pl.vNull[i] = -1
		pl.bsMask[i] = -1
		pl.bsBase[i] = -1
		pl.forBase[i] = -1
	}

	hasComp := false
	hasBitset := false
	var widthUsed [5]bool
	var mayNull [MaxOps]bool

	for i, n := range p.Nodes {
		switch n.Op {
		case OpColRefBitPacked, OpColRefZigZagW, OpColRefFOR:
			wi := compressedWidthIndex(n.Mask)
			if wi < 0 {
				return nil, fmt.Errorf("%w: compressed NEON unsupported packed width %d", ErrUnsupported, n.Mask)
			}
			c := int(n.Col)
			if pl.colWidth[c] != 0 && pl.colWidth[c] != n.Mask {
				return nil, fmt.Errorf("%w: compressed NEON column %d referenced with mixed widths %d and %d", ErrUnsupported, c, pl.colWidth[c], n.Mask)
			}
			pl.colWidth[c] = n.Mask
			widthUsed[wi] = true
			hasComp = true
			mayNull[i] = !noNull
		case OpConstI64, OpParamI64:
			mayNull[i] = false
		case OpIsNull, OpIsNotNull, OpIsDistinctFrom:
			mayNull[i] = false
		case OpNullIf:
			mayNull[i] = true
		case OpCoalesce:
			mayNull[i] = mayNull[n.A] && mayNull[n.B]
		case OpSelect:
			mayNull[i] = mayNull[n.B] || mayNull[n.C]
		case OpInBitset64:
			hasBitset = true
			mayNull[i] = mayNull[n.A]
		case OpNeg, OpAbs, OpNot:
			mayNull[i] = mayNull[n.A]
		case OpShl, OpShr:
			if p.Nodes[n.B].Op != OpConstI64 {
				return nil, fmt.Errorf("%w: compressed NEON %s requires constant shift", ErrUnsupported, opMeta[n.Op].Name)
			}
			mayNull[i] = mayNull[n.A]
		case OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor,
			OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpMin2, OpMax2,
			OpAnd, OpOr:
			mayNull[i] = mayNull[n.A] || mayNull[n.B]
		case OpBetween:
			mayNull[i] = mayNull[n.A] || mayNull[n.B] || mayNull[n.C]
		default:
			return nil, fmt.Errorf("%w: compressed NEON does not support opcode %s", ErrUnsupported, opMeta[n.Op].Name)
		}
	}
	if !hasComp {
		return nil, fmt.Errorf("%w: compressed NEON requires at least one compressed column", ErrUnsupported)
	}

	// Assign GPR cache slots X8..X15 for single-load 4-row column reads.
	nextGPR := int8(a64ValBase)
	for c := range p.NumCols {
		w := pl.colWidth[c]
		if w == 0 {
			continue
		}
		need := int8(1)
		if w == 32 {
			need = 2
		}
		if nextGPR+need > int8(a64ValBase+a64ValCount) {
			return nil, fmt.Errorf("%w: compressed NEON exceeds 8 column GPR slots", ErrUnsupported)
		}
		pl.colGPR[c] = nextGPR
		nextGPR++
		if w == 32 {
			pl.colGPRHi[c] = nextGPR
			nextGPR++
		}
	}

	// Allocate pinned NEON registers from a64VecPool.
	nextVec := int8(0)
	allocVec := func() (int8, error) {
		if int(nextVec) >= len(a64VecPool) {
			return -1, fmt.Errorf("%w: compressed NEON exceeds %d caller-saved NEON registers", ErrUnsupported, len(a64VecPool))
		}
		s := nextVec
		nextVec++
		return s, nil
	}
	var err error
	if pl.vScr0, err = allocVec(); err != nil {
		return nil, err
	}
	if pl.vScr1, err = allocVec(); err != nil {
		return nil, err
	}
	if pl.vScr2, err = allocVec(); err != nil {
		return nil, err
	}
	if pl.vOne, err = allocVec(); err != nil {
		return nil, err
	}
	if !noNull {
		if pl.vLaneMask, err = allocVec(); err != nil {
			return nil, err
		}
	}
	if hasBitset {
		if pl.v64, err = allocVec(); err != nil {
			return nil, err
		}
	}
	if pinWidths {
		for wi, w := range compressedWidths {
			if !widthUsed[wi] {
				continue
			}
			if pl.widthConst[wi].mask, err = allocVec(); err != nil {
				return nil, err
			}
			if pl.widthConst[wi].sh0, err = allocVec(); err != nil {
				return nil, err
			}
			if w != 32 {
				if pl.widthConst[wi].sh1, err = allocVec(); err != nil {
					return nil, err
				}
			}
		}
	}
	if p.Sink == SinkCount || p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		if pl.vCnt, err = allocVec(); err != nil {
			return nil, err
		}
	}
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		if pl.vSum, err = allocVec(); err != nil {
			return nil, err
		}
	}
	if p.Sink == SinkMinMaxSumCount {
		if pl.vMin, err = allocVec(); err != nil {
			return nil, err
		}
		if pl.vMax, err = allocVec(); err != nil {
			return nil, err
		}
	}
	for i, n := range p.Nodes {
		if n.Op == OpConstI64 || n.Op == OpParamI64 {
			// Hoisted outside the loop; allocate from the pinned pool so no
			// in-loop node can ever reuse or overwrite this register.
			v, err := allocVec()
			if err != nil {
				return nil, err
			}
			pl.vLoc[i] = v
		} else if n.Op == OpInBitset64 && n.Mask != 0 {
			if pl.bsMask[i], err = allocVec(); err != nil {
				return nil, err
			}
			if n.Imm != 0 {
				if pl.bsBase[i], err = allocVec(); err != nil {
					return nil, err
				}
			}
		}
	}

	// Linear-scan allocate remaining vector regs for node values and null masks.
	var lastUse [MaxOps]int
	for i, n := range p.Nodes {
		lastUse[i] = i
		if n.A >= 0 && lastUse[n.A] < i {
			lastUse[n.A] = i
		}
		if n.B >= 0 && lastUse[n.B] < i {
			lastUse[n.B] = i
		}
		if n.C >= 0 && lastUse[n.C] < i {
			lastUse[n.C] = i
		}
	}
	if p.FilterNode >= 0 {
		lastUse[p.FilterNode] = len(p.Nodes)
	}
	if p.ValueNode >= 0 {
		lastUse[p.ValueNode] = len(p.Nodes)
	}

	dynCount := len(a64VecPool) - int(nextVec)
	var owner [32]int
	for r := range dynCount {
		owner[r] = -1
	}
	maxDynUsed := int8(0)
	takeDyn := func(nodeIdx int) (int8, error) {
		for r := range dynCount {
			if owner[r] >= 0 && lastUse[owner[r]] < nodeIdx {
				owner[r] = -1
			}
		}
		for r := range dynCount {
			if owner[r] < 0 {
				owner[r] = nodeIdx
				if int8(r+1) > maxDynUsed {
					maxDynUsed = int8(r + 1)
				}
				return nextVec + int8(r), nil
			}
		}
		return -1, fmt.Errorf("%w: compressed NEON exceeds %d caller-saved NEON registers", ErrUnsupported, len(a64VecPool))
	}

	for i, n := range p.Nodes {
		if n.Op == OpConstI64 || n.Op == OpParamI64 {
			continue
		}
		v, err := takeDyn(i)
		if err != nil {
			return nil, err
		}
		pl.vLoc[i] = v
		if mayNull[i] {
			nv, err := takeDyn(i)
			if err != nil {
				return nil, err
			}
			pl.vNull[i] = nv
		}
	}

	// Pin FOR base vectors only in genuinely spare registers so we never evict
	// pinned width constants or cause dynamic register exhaustion.
	spareVec := nextVec + maxDynUsed
	for i, n := range p.Nodes {
		if n.Op == OpColRefFOR && int(spareVec) < len(a64VecPool) {
			pl.forBase[i] = spareVec
			spareVec++
		}
	}

	return pl, nil
}
