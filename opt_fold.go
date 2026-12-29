package exprjit

import (
	"math"
	"math/bits"
)

func (o *optimizer) fold(n Node, ranges []ColRange) int32 {
	switch n.Op {
	case OpConstI64:
		return o.emitConst(n.Imm)
	case OpF64Const:
		return o.emitF64Const(uint64(n.Imm))
	case OpParamI64:
		return o.keep(n, TypeInt64, nsNever, fullRange(), false)
	case OpParamF64:
		return o.keepF64(n, nsNever, f64FullRange())
	case OpColRef:
		ns, iv := nsMaybe, fullRange()
		if int(n.Col) < len(ranges) {
			cr := ranges[n.Col]
			if cr.Min <= cr.Max {
				iv = ivRange{lo: cr.Min, hi: cr.Max}
				if cr.Min == cr.Max && !cr.HasNulls {
					return o.emitConst(cr.Min)
				}
			}
			if !cr.HasNulls {
				ns = nsNever
			}
		}
		return o.keep(n, TypeInt64, ns, iv, false)
	case OpColRefBitPacked, OpColRefZigZagW, OpColRefFOR:
		ns, iv := nsMaybe, compressedColRange(n)
		if int(n.Col) < len(ranges) {
			cr := ranges[n.Col]
			if !cr.HasNulls {
				ns = nsNever
			}
			if cr.Min <= cr.Max {
				lo := max(iv.lo, cr.Min)
				hi := min(iv.hi, cr.Max)
				if lo <= hi {
					iv = ivRange{lo: lo, hi: hi}
					if iv.lo == iv.hi && ns == nsNever {
						return o.emitConst(iv.lo)
					}
				}
			}
		}
		return o.keep(n, TypeInt64, ns, iv, false)
	case OpHashProbeExists:
		// Read-only probe table is invariant for the entire call.
		// Propagates NULL strictly from key (n.A); never constant-fold.
		return o.keep(n, TypeBool, o.nState[n.A], ivRange{lo: 0, hi: 1}, false)
	case OpHashProbeSlotExists, OpBloomProbe:
		return o.keep(n, TypeBool, o.nState[n.A], ivRange{lo: 0, hi: 1}, false)
	case OpHashProbeSlotI64:
		// Lookup miss returns SQL NULL even for non-NULL keys.
		return o.keep(n, TypeInt64, nsMaybe, fullRange(), false)
	case OpColRefALP:
		// Exception bitmap may contain NaN/±Inf/-0.0; keep conservative range/null state.
		return o.keepF64(n, nsMaybe, f64FullRange())
	case OpHashProbeI64:
		// Read-only probe table is invariant for the entire call.
		// May return SQL NULL even when key (n.A) is non-NULL; never constant-fold.
		return o.keep(n, TypeInt64, nsMaybe, fullRange(), false)
	case OpF64ColRef:
		ns, fr := nsMaybe, f64FullRange()
		if int(n.Col) < len(ranges) {
			cr := ranges[n.Col]
			if !cr.HasNulls {
				ns = nsNever
			}
			if cr.HasF64 && !math.IsNaN(cr.MinF64) && !math.IsNaN(cr.MaxF64) && cr.MinF64 <= cr.MaxF64 {
				fr = f64Range{lo: cr.MinF64, hi: cr.MaxF64, mayNaN: cr.HasNaN}
				// Guard against -0.0 / +0.0 sign-bit conflation: only fold non-zero exact singletons.
				if cr.MinF64 == cr.MaxF64 && cr.MinF64 != 0.0 && !cr.HasNaN && !cr.HasNulls {
					return o.emitF64Const(math.Float64bits(cr.MinF64))
				}
			}
		}
		return o.keepF64(n, ns, fr)
	case OpNeg, OpAbs, OpDivConst, OpModConst:
		return o.foldUnary(n)
	case OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor, OpShl, OpShr, OpMin2, OpMax2:
		return o.foldBinary(n)
	case OpEq, OpNe, OpLt, OpLe, OpGt, OpGe:
		return o.foldCompare(n)
	case OpBetween, OpInBitset64, OpNot, OpIsNull, OpIsNotNull:
		return o.foldPredicate(n)
	case OpF64Neg, OpF64Abs, OpF64Sqrt:
		return o.foldF64Unary(n)
	case OpF64Add, OpF64Sub, OpF64Mul, OpF64Div, OpF64Min2, OpF64Max2:
		return o.foldF64Binary(n)
	case OpF64Eq, OpF64Ne, OpF64Lt, OpF64Le, OpF64Gt, OpF64Ge:
		return o.foldF64Compare(n)
	case OpF64Between, OpF64IsNull, OpF64IsNotNull:
		return o.foldF64Predicate(n)
	case OpI64ToF64:
		return o.foldI64ToF64(n)
	case OpF64ToI64Trunc:
		return o.foldF64ToI64Trunc(n)
	case OpAnd:
		return o.foldAnd(n)
	case OpOr:
		return o.foldOr(n)
	case OpSelect, OpCoalesce, OpF64Select, OpF64Coalesce:
		return o.foldChoice(n)
	default:
		return -1
	}
}

func compressedColRange(n Node) ivRange {
	if !isValidPackedWidth(n.Mask) {
		return fullRange()
	}
	w := uint(n.Mask)
	switch n.Op {
	case OpColRefBitPacked:
		return ivRange{lo: 0, hi: int64((uint64(1) << w) - 1)}
	case OpColRefZigZagW:
		half := int64(1) << (w - 1)
		return ivRange{lo: -half, hi: half - 1}
	case OpColRefFOR:
		maxU := (uint64(1) << w) - 1
		if n.Imm <= math.MaxInt64-int64(maxU) {
			return ivRange{lo: n.Imm, hi: n.Imm + int64(maxU)}
		}
		return fullRange()
	default:
		return fullRange()
	}
}

func (o *optimizer) foldUnary(n Node) int32 {
	ns, iv := o.nState[n.A], fullRange()
	switch n.Op {
	case OpNeg:
		iv = negRange(o.ivs[n.A])
		if o.isConst[n.A] && ns == nsNever {
			return o.emitConst(-o.constVal[n.A])
		}
		if o.work[n.A].Op == OpNeg {
			return o.work[n.A].A
		}

	case OpAbs:
		aIV := o.ivs[n.A]
		if o.isConst[n.A] && ns == nsNever {
			v := o.constVal[n.A]
			if v < 0 {
				v = -v
			}
			return o.emitConst(v)
		}
		if aIV.lo >= 0 {
			return n.A
		}
		if aIV.hi <= 0 && aIV.lo > math.MinInt64 {
			iv = ivRange{lo: -aIV.hi, hi: -aIV.lo}
		} else if aIV.lo > math.MinInt64 {
			hi := aIV.hi
			if -aIV.lo > hi {
				hi = -aIV.lo
			}
			iv = ivRange{lo: 0, hi: hi}
		}

	case OpDivConst:
		if o.isConst[n.A] && ns == nsNever {
			if n.Imm == -1 {
				return o.emitConst(-o.constVal[n.A])
			}
			return o.emitConst(o.constVal[n.A] / n.Imm)
		}
		if n.Imm == 1 {
			return n.A
		}
		if n.Imm == -1 {
			n = Unary(OpNeg, n.A)
			iv = negRange(o.ivs[n.A])
		} else if o.ivs[n.A].lo >= 0 && n.Imm > 0 {
			if sh, ok := isPow2I64(n.Imm); ok && o.workLen+4 < MaxOps {
				shC := o.emitConst(sh)
				n = Binary(OpShr, n.A, shC)
				iv = ivRange{lo: o.ivs[n.A].lo >> uint(sh), hi: o.ivs[n.A].hi >> uint(sh)}
			} else {
				iv = ivRange{lo: o.ivs[n.A].lo / n.Imm, hi: o.ivs[n.A].hi / n.Imm}
			}
		}

	case OpModConst:
		if o.isConst[n.A] && ns == nsNever {
			if n.Imm == -1 {
				return o.emitConst(0)
			}
			return o.emitConst(o.constVal[n.A] % n.Imm)
		}
		if n.Imm == 1 || n.Imm == -1 {
			if ns == nsNever {
				return o.emitConst(0)
			}
			iv = ivRange{lo: 0, hi: 0}
		} else if o.ivs[n.A].lo >= 0 && n.Imm > 0 && o.workLen+4 < MaxOps {
			if _, ok := isPow2I64(n.Imm); ok {
				mask := n.Imm - 1
				maskC := o.emitConst(mask)
				n = Binary(OpBitAnd, n.A, maskC)
				iv = ivRange{lo: 0, hi: min(o.ivs[n.A].hi, mask)}
			}
		}
	}
	return o.keep(n, TypeInt64, ns, iv, false)
}

func (o *optimizer) foldBinary(n Node) int32 {
	ns, iv := nsMaybe, fullRange()
	nsA, nsB := o.nState[n.A], o.nState[n.B]
	if nsA == nsNever && nsB == nsNever {
		ns = nsNever
	}
	cA, vA := o.isConst[n.A] && nsA == nsNever, o.constVal[n.A]
	cB, vB := o.isConst[n.B] && nsB == nsNever, o.constVal[n.B]
	if cA && cB {
		if fv, ok := foldBinaryConst(n.Op, vA, vB); ok {
			return o.emitConst(fv)
		}
	}
	// A rewrite must also preserve the null state of both operands.
	switch n.Op {
	case OpAdd:
		iv = addRange(o.ivs[n.A], o.ivs[n.B])
		if cB && vB == 0 {
			return n.A
		}
		if cA && vA == 0 {
			return n.B
		}
	case OpSub:
		iv = subRange(o.ivs[n.A], o.ivs[n.B])
		if cB && vB == 0 {
			return n.A
		}
		if n.A == n.B && nsA == nsNever {
			return o.emitConst(0)
		}
	case OpMul:
		iv = mulRange(o.ivs[n.A], o.ivs[n.B])
		if cB && vB == 1 {
			return n.A
		}
		if cA && vA == 1 {
			return n.B
		}
		if (cB && vB == 0 && nsA == nsNever) || (cA && vA == 0 && nsB == nsNever) {
			return o.emitConst(0)
		}
		if cB && vB == -1 {
			return o.insertWork(Unary(OpNeg, n.A), TypeInt64, nsA, negRange(o.ivs[n.A]), false, 0, false)
		}
		if cA && vA == -1 {
			return o.insertWork(Unary(OpNeg, n.B), TypeInt64, nsB, negRange(o.ivs[n.B]), false, 0, false)
		}
		// Exact two's complement strength reduction: x * 2^k -> x << k,
		// plus shift-add/sub forms for (2^k ± 1)*2^s, 100, 1000, and negatives.
		if cB {
			if idx := o.tryFoldMulConst(n.A, vB, nsA); idx >= 0 {
				return idx
			}
		} else if cA {
			if idx := o.tryFoldMulConst(n.B, vA, nsB); idx >= 0 {
				return idx
			}
		}
	case OpBitAnd:
		if n.A == n.B {
			return n.A
		}
		if (cB && vB == 0 && nsA == nsNever) || (cA && vA == 0 && nsB == nsNever) {
			return o.emitConst(0)
		}
		if cB && vB == -1 {
			return n.A
		}
		if cA && vA == -1 {
			return n.B
		}
	case OpBitOr:
		if n.A == n.B {
			return n.A
		}
		if cB && vB == 0 {
			return n.A
		}
		if cA && vA == 0 {
			return n.B
		}
		if (cB && vB == -1 && nsA == nsNever) || (cA && vA == -1 && nsB == nsNever) {
			return o.emitConst(-1)
		}
	case OpBitXor:
		if n.A == n.B && nsA == nsNever {
			return o.emitConst(0)
		}
		if cB && vB == 0 {
			return n.A
		}
		if cA && vA == 0 {
			return n.B
		}
	case OpShl, OpShr:
		if cB && (uint64(vB)&63) == 0 {
			return n.A
		}
	case OpMin2:
		if n.A == n.B {
			return n.A
		}
		if o.ivs[n.A].hi <= o.ivs[n.B].lo && nsB == nsNever {
			return n.A
		}
		if o.ivs[n.B].hi <= o.ivs[n.A].lo && nsA == nsNever {
			return n.B
		}
		iv = ivRange{lo: min(o.ivs[n.A].lo, o.ivs[n.B].lo), hi: min(o.ivs[n.A].hi, o.ivs[n.B].hi)}
	case OpMax2:
		if n.A == n.B {
			return n.A
		}
		if o.ivs[n.A].lo >= o.ivs[n.B].hi && nsB == nsNever {
			return n.A
		}
		if o.ivs[n.B].lo >= o.ivs[n.A].hi && nsA == nsNever {
			return n.B
		}
		iv = ivRange{lo: max(o.ivs[n.A].lo, o.ivs[n.B].lo), hi: max(o.ivs[n.A].hi, o.ivs[n.B].hi)}
	}
	return o.keep(n, TypeInt64, ns, iv, false)
}

func (o *optimizer) foldF64Unary(n Node) int32 {
	ns := o.nState[n.A]
	cA := o.isConst[n.A] && ns == nsNever
	switch n.Op {
	case OpF64Neg:
		if cA {
			return o.emitF64Const(uint64(o.constVal[n.A]) ^ (uint64(1) << 63))
		}
		if o.work[n.A].Op == OpF64Neg {
			// Bit-exact for all 2^64 IEEE-754 patterns including -0.0, +0.0, ±Inf, subnormals, NaN.
			return o.work[n.A].A
		}
		return o.keepF64(n, ns, f64NegRange(o.f64s[n.A]))
	case OpF64Abs:
		if cA {
			return o.emitF64Const(uint64(o.constVal[n.A]) &^ (uint64(1) << 63))
		}
		if o.work[n.A].Op == OpF64Abs {
			return n.A
		}
		if o.work[n.A].Op == OpF64Neg {
			n = Unary(OpF64Abs, o.work[n.A].A)
		}
		return o.keepF64(n, ns, f64AbsRange(o.f64s[n.A]))
	case OpF64Sqrt:
		if cA {
			return o.emitF64Const(math.Float64bits(math.Sqrt(math.Float64frombits(uint64(o.constVal[n.A])))))
		}
		return o.keepF64(n, ns, f64SqrtRange(o.f64s[n.A]))
	}
	return -1
}

func (o *optimizer) foldF64Binary(n Node) int32 {
	ns := nsMaybe
	nsA, nsB := o.nState[n.A], o.nState[n.B]
	if nsA == nsNever && nsB == nsNever {
		ns = nsNever
	}
	cA := o.isConst[n.A] && nsA == nsNever
	cB := o.isConst[n.B] && nsB == nsNever
	bitsA, bitsB := uint64(o.constVal[n.A]), uint64(o.constVal[n.B])
	vA, vB := math.Float64frombits(bitsA), math.Float64frombits(bitsB)
	if cA && cB {
		if fb, ok := foldF64BinaryConst(n.Op, vA, vB); ok {
			return o.emitF64Const(fb)
		}
	}
	const f64PosOneBits = 0x3FF0000000000000
	const f64NegOneBits = 0xBFF0000000000000
	var fr f64Range
	switch n.Op {
	case OpF64Add:
		// NEVER fold x + 0.0 -> x because -0.0 + +0.0 == +0.0.
		fr = f64AddRange(o.f64s[n.A], o.f64s[n.B])
	case OpF64Sub:
		// NEVER fold x - x -> 0.0 (fails for ±Inf and NaN).
		fr = f64SubRange(o.f64s[n.A], o.f64s[n.B])
	case OpF64Mul:
		// NEVER fold x * 0.0 -> 0.0 (fails for negative x, -0.0, ±Inf, NaN).
		if cB && bitsB == f64PosOneBits {
			return n.A
		}
		if cA && bitsA == f64PosOneBits {
			return n.B
		}
		if cB && bitsB == f64NegOneBits {
			return o.keepF64(Unary(OpF64Neg, n.A), nsA, f64NegRange(o.f64s[n.A]))
		}
		if cA && bitsA == f64NegOneBits {
			return o.keepF64(Unary(OpF64Neg, n.B), nsB, f64NegRange(o.f64s[n.B]))
		}
		fr = f64MulRange(o.f64s[n.A], o.f64s[n.B])
	case OpF64Div:
		if cB && bitsB == f64PosOneBits {
			return n.A
		}
		if cB && bitsB == f64NegOneBits {
			return o.keepF64(Unary(OpF64Neg, n.A), nsA, f64NegRange(o.f64s[n.A]))
		}
		if cB && o.workLen+4 < MaxOps {
			if inv, ok := exactPow2ReciprocalF64(vB); ok {
				invC := o.emitF64Const(math.Float64bits(inv))
				if invC < 0 {
					return -1
				}
				return o.keepF64(Binary(OpF64Mul, n.A, invC), ns, f64DivRange(o.f64s[n.A], o.f64s[n.B]))
			}
		}
		fr = f64DivRange(o.f64s[n.A], o.f64s[n.B])
	case OpF64Min2:
		if math.IsNaN(o.f64s[n.A].lo) || math.IsNaN(o.f64s[n.A].hi) || math.IsNaN(o.f64s[n.B].lo) || math.IsNaN(o.f64s[n.B].hi) {
			fr = f64FullRange()
		} else {
			fr = f64Range{
				lo:     min(o.f64s[n.A].lo, o.f64s[n.B].lo),
				hi:     min(o.f64s[n.A].hi, o.f64s[n.B].hi),
				mayNaN: o.f64s[n.A].mayNaN || o.f64s[n.B].mayNaN,
			}
		}
	case OpF64Max2:
		if math.IsNaN(o.f64s[n.A].lo) || math.IsNaN(o.f64s[n.A].hi) || math.IsNaN(o.f64s[n.B].lo) || math.IsNaN(o.f64s[n.B].hi) {
			fr = f64FullRange()
		} else {
			fr = f64Range{
				lo:     max(o.f64s[n.A].lo, o.f64s[n.B].lo),
				hi:     max(o.f64s[n.A].hi, o.f64s[n.B].hi),
				mayNaN: o.f64s[n.A].mayNaN || o.f64s[n.B].mayNaN,
			}
		}
	default:
		fr = f64FullRange()
	}
	return o.keepF64(n, ns, fr)
}

func (o *optimizer) foldI64ToF64(n Node) int32 {
	ns := o.nState[n.A]
	if o.isConst[n.A] && ns == nsNever {
		return o.emitF64Const(math.Float64bits(float64(o.constVal[n.A])))
	}
	r := o.ivs[n.A]
	return o.keepF64(n, ns, f64Range{lo: float64(r.lo), hi: float64(r.hi), mayNaN: false})
}

func (o *optimizer) foldF64ToI64Trunc(n Node) int32 {
	ns := o.nState[n.A]
	if o.isConst[n.A] && ns == nsNever {
		return o.emitConst(F64ToI64Trunc(math.Float64frombits(uint64(o.constVal[n.A]))))
	}
	return o.keep(n, TypeInt64, ns, fullRange(), false)
}

func (o *optimizer) foldChoice(n Node) int32 {
	var tp ValueType
	ns, iv := nsMaybe, fullRange()
	fr := f64FullRange()
	switch n.Op {
	case OpSelect, OpF64Select:
		tp = o.workTypes[n.B]
		if o.isConst[n.A] && o.nState[n.A] == nsNever {
			if o.constVal[n.A] != 0 {
				return n.B
			}
			return n.C
		}
		if n.B == n.C {
			return n.B
		}
		if o.nState[n.B] == nsNever && o.nState[n.C] == nsNever {
			ns = nsNever
		}
		if tp == TypeFloat64 {
			fr = f64UnionRange(o.f64s[n.B], o.f64s[n.C])
		} else {
			iv = ivRange{lo: min(o.ivs[n.B].lo, o.ivs[n.C].lo), hi: max(o.ivs[n.B].hi, o.ivs[n.C].hi)}
		}

	case OpCoalesce, OpF64Coalesce:
		tp = o.workTypes[n.A]
		if o.nState[n.A] == nsNever {
			return n.A
		}
		if n.A == n.B {
			return n.A
		}
		if o.nState[n.B] == nsNever {
			ns = nsNever
		}
		if tp == TypeFloat64 {
			fr = f64UnionRange(o.f64s[n.A], o.f64s[n.B])
		} else {
			iv = ivRange{lo: min(o.ivs[n.A].lo, o.ivs[n.B].lo), hi: max(o.ivs[n.A].hi, o.ivs[n.B].hi)}
		}
	}
	if tp == TypeFloat64 {
		return o.keepF64(n, ns, fr)
	}
	return o.keep(n, tp, ns, iv, false)
}

// tryFoldMulConst reduces exact two's-complement integer multiplications by
// powers of two, (2^k ± 1)*2^s, 25*2^s (including 100), 125*2^s (including 1000),
// and their negatives into shifts and adds/subs. Returns -1 when no compact
// strength reduction applies.
func (o *optimizer) tryFoldMulConst(x int32, c int64, nsX nullState) int32 {
	if o.workLen+12 >= MaxOps {
		return -1
	}
	iv := mulRange(o.ivs[x], ivRange{lo: c, hi: c})
	if c == math.MinInt64 {
		sh := o.emitConst(63)
		return o.insertWork(Binary(OpShl, x, sh), TypeInt64, nsX, iv, false, 0, false)
	}
	neg := c < 0
	u := uint64(c)
	if neg {
		u = uint64(-c)
	}
	if u <= 1 {
		return -1
	}
	tz := bits.TrailingZeros64(u)
	odd := u >> uint(tz)
	emitShift := func(v int32, s int) int32 {
		if v < 0 {
			return -1
		}
		if s == 0 {
			return v
		}
		sh := o.emitConst(int64(s))
		return o.insertWork(Binary(OpShl, v, sh), TypeInt64, nsX, fullRange(), false, 0, false)
	}
	var res int32 = -1
	switch {
	case odd == 1:
		res = emitShift(x, tz)
	case bits.OnesCount64(odd-1) == 1:
		k := bits.TrailingZeros64(odd - 1)
		t := emitShift(x, k)
		res = o.insertWork(Binary(OpAdd, t, x), TypeInt64, nsX, fullRange(), false, 0, false)
		if tz > 0 {
			res = emitShift(res, tz)
		}
	case odd >= 7 && bits.OnesCount64(odd+1) == 1:
		k := bits.TrailingZeros64(odd + 1)
		t := emitShift(x, k)
		res = o.insertWork(Binary(OpSub, t, x), TypeInt64, nsX, fullRange(), false, 0, false)
		if tz > 0 {
			res = emitShift(res, tz)
		}
	case odd == 25:
		s2 := emitShift(x, 2)
		x5 := o.insertWork(Binary(OpAdd, s2, x), TypeInt64, nsX, fullRange(), false, 0, false)
		s2b := emitShift(x5, 2)
		res = o.insertWork(Binary(OpAdd, s2b, x5), TypeInt64, nsX, fullRange(), false, 0, false)
		if tz > 0 {
			res = emitShift(res, tz)
		}
	case odd == 125:
		s2 := emitShift(x, 2)
		x5 := o.insertWork(Binary(OpAdd, s2, x), TypeInt64, nsX, fullRange(), false, 0, false)
		s2b := emitShift(x5, 2)
		x25 := o.insertWork(Binary(OpAdd, s2b, x5), TypeInt64, nsX, fullRange(), false, 0, false)
		s2c := emitShift(x25, 2)
		res = o.insertWork(Binary(OpAdd, s2c, x25), TypeInt64, nsX, fullRange(), false, 0, false)
		if tz > 0 {
			res = emitShift(res, tz)
		}
	default:
		return -1
	}
	if res < 0 {
		return -1
	}
	if neg {
		res = o.insertWork(Unary(OpNeg, res), TypeInt64, nsX, iv, false, 0, false)
		if res < 0 {
			return -1
		}
	}
	o.ivs[res] = iv
	return res
}
