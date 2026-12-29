//go:build amd64 && goexperiment.simd

package exprjit

import (
	"math/bits"
	"simd/archsimd"
)

const avx512SimdBuildEnabled = true

// avx512ValPlan describes a supported 8-wide vector value expression.
type avx512ValPlan struct {
	op    Op // OpColRef, OpAdd, OpSub, OpMul, OpF64ColRef, OpF64Add, OpF64Sub, OpF64Mul
	colA  uint8
	colB  uint8
	isF64 bool
	isBin bool
	bImm  int64 // const/param RHS when bKind != 0
	bKind uint8 // 0=colB, 1=constI64, 2=constF64
	f64B  float64
}

func matchAVX512Val(p *Program, idx int, in *EvalInput, wantF64 bool) (avx512ValPlan, bool) {
	if idx < 0 || idx >= len(p.Nodes) {
		return avx512ValPlan{}, false
	}
	n := p.Nodes[idx]
	if !wantF64 {
		switch n.Op {
		case OpColRef:
			if len(in.Cols[n.Col]) < in.RowCount {
				return avx512ValPlan{}, false
			}
			return avx512ValPlan{op: OpColRef, colA: n.Col}, true
		case OpAdd, OpSub, OpMul:
			aN, bN := p.Nodes[n.A], p.Nodes[n.B]
			if aN.Op != OpColRef && (n.Op == OpAdd || n.Op == OpMul) && bN.Op == OpColRef {
				aN, bN = bN, aN
			}
			if aN.Op != OpColRef || len(in.Cols[aN.Col]) < in.RowCount {
				return avx512ValPlan{}, false
			}
			switch bN.Op {
			case OpColRef:
				if len(in.Cols[bN.Col]) < in.RowCount {
					return avx512ValPlan{}, false
				}
				return avx512ValPlan{op: n.Op, colA: aN.Col, colB: bN.Col, isBin: true}, true
			case OpConstI64:
				return avx512ValPlan{op: n.Op, colA: aN.Col, isBin: true, bKind: 1, bImm: bN.Imm}, true
			case OpParamI64:
				return avx512ValPlan{op: n.Op, colA: aN.Col, isBin: true, bKind: 1, bImm: in.ParamsI64[bN.Imm]}, true
			}
		}
		return avx512ValPlan{}, false
	}
	switch n.Op {
	case OpF64ColRef:
		if len(in.F64Cols[n.Col]) < in.RowCount {
			return avx512ValPlan{}, false
		}
		return avx512ValPlan{op: OpF64ColRef, colA: n.Col, isF64: true}, true
	case OpF64Add, OpF64Sub, OpF64Mul:
		aN, bN := p.Nodes[n.A], p.Nodes[n.B]
		if aN.Op != OpF64ColRef && (n.Op == OpF64Add || n.Op == OpF64Mul) && bN.Op == OpF64ColRef {
			aN, bN = bN, aN
		}
		if aN.Op != OpF64ColRef || len(in.F64Cols[aN.Col]) < in.RowCount {
			return avx512ValPlan{}, false
		}
		switch bN.Op {
		case OpF64ColRef:
			if len(in.F64Cols[bN.Col]) < in.RowCount {
				return avx512ValPlan{}, false
			}
			return avx512ValPlan{op: n.Op, colA: aN.Col, colB: bN.Col, isF64: true, isBin: true}, true
		case OpF64Const:
			return avx512ValPlan{op: n.Op, colA: aN.Col, isF64: true, isBin: true, bKind: 2, f64B: f64bits(bN.Imm)}, true
		case OpParamF64:
			return avx512ValPlan{op: n.Op, colA: aN.Col, isF64: true, isBin: true, bKind: 2, f64B: in.ParamsF64[bN.Imm]}, true
		}
	}
	return avx512ValPlan{}, false
}

func (vp avx512ValPlan) loadI64Vec(in *EvalInput, i int) archsimd.Int64x8 {
	va := archsimd.LoadInt64x8(in.Cols[vp.colA][i : i+8])
	if !vp.isBin {
		return va
	}
	var vb archsimd.Int64x8
	if vp.bKind == 0 {
		vb = archsimd.LoadInt64x8(in.Cols[vp.colB][i : i+8])
	} else {
		vb = archsimd.BroadcastInt64x8(vp.bImm)
	}
	switch vp.op {
	case OpAdd:
		return va.Add(vb)
	case OpSub:
		return va.Sub(vb)
	default:
		return va.Mul(vb)
	}
}

func (vp avx512ValPlan) loadI64Scalar(in *EvalInput, i int) int64 {
	a := in.Cols[vp.colA][i]
	if !vp.isBin {
		return a
	}
	b := vp.bImm
	if vp.bKind == 0 {
		b = in.Cols[vp.colB][i]
	}
	switch vp.op {
	case OpAdd:
		return a + b
	case OpSub:
		return a - b
	default:
		return a * b
	}
}

func (vp avx512ValPlan) loadF64Vec(in *EvalInput, i int) archsimd.Float64x8 {
	va := archsimd.LoadFloat64x8(in.F64Cols[vp.colA][i : i+8])
	if !vp.isBin {
		return va
	}
	var vb archsimd.Float64x8
	if vp.bKind == 0 {
		vb = archsimd.LoadFloat64x8(in.F64Cols[vp.colB][i : i+8])
	} else {
		vb = archsimd.BroadcastFloat64x8(vp.f64B)
	}
	switch vp.op {
	case OpF64Add:
		return va.Add(vb)
	case OpF64Sub:
		return va.Sub(vb)
	default:
		return va.Mul(vb)
	}
}

func (vp avx512ValPlan) loadF64Scalar(in *EvalInput, i int) float64 {
	a := in.F64Cols[vp.colA][i]
	if !vp.isBin {
		return a
	}
	b := vp.f64B
	if vp.bKind == 0 {
		b = in.F64Cols[vp.colB][i]
	}
	switch vp.op {
	case OpF64Add:
		return a + b
	case OpF64Sub:
		return a - b
	default:
		return a * b
	}
}

// avx512AtomCmp represents one leaf comparison: col cmp thresh (int64 or float64).
type avx512AtomCmp struct {
	op    Op
	col   uint8
	isF64 bool
	i64K  int64
	f64K  float64
}

// avx512PredPlan describes a single leaf comparison, OpBetween, or AND/OR of two leaves.
type avx512PredPlan struct {
	atoms   [2]avx512AtomCmp
	nAtoms  int
	combine Op // OpInvalid (1 atom), OpAnd, OpOr
}

func swapF64CmpOp(op Op) Op {
	switch op {
	case OpF64Lt:
		return OpF64Gt
	case OpF64Le:
		return OpF64Ge
	case OpF64Gt:
		return OpF64Lt
	case OpF64Ge:
		return OpF64Le
	default:
		return op
	}
}

func matchAVX512AtomCmp(p *Program, idx int, in *EvalInput) (avx512AtomCmp, bool) {
	if idx < 0 || idx >= len(p.Nodes) {
		return avx512AtomCmp{}, false
	}
	fn := p.Nodes[idx]
	switch fn.Op {
	case OpGt, OpGe, OpLt, OpLe, OpEq, OpNe:
		aN, bN := p.Nodes[fn.A], p.Nodes[fn.B]
		op := fn.Op
		if aN.Op != OpColRef && bN.Op == OpColRef {
			aN, bN = bN, aN
			op = swapCmpOp(op)
		}
		if aN.Op != OpColRef || len(in.Cols[aN.Col]) < in.RowCount {
			return avx512AtomCmp{}, false
		}
		if bN.Op == OpConstI64 {
			return avx512AtomCmp{op: op, col: aN.Col, i64K: bN.Imm}, true
		}
		if bN.Op == OpParamI64 {
			return avx512AtomCmp{op: op, col: aN.Col, i64K: in.ParamsI64[bN.Imm]}, true
		}
	case OpF64Gt, OpF64Ge, OpF64Lt, OpF64Le, OpF64Eq, OpF64Ne:
		aN, bN := p.Nodes[fn.A], p.Nodes[fn.B]
		op := fn.Op
		if aN.Op != OpF64ColRef && bN.Op == OpF64ColRef {
			aN, bN = bN, aN
			op = swapF64CmpOp(op)
		}
		if aN.Op != OpF64ColRef || len(in.F64Cols[aN.Col]) < in.RowCount {
			return avx512AtomCmp{}, false
		}
		if bN.Op == OpF64Const {
			return avx512AtomCmp{op: op, col: aN.Col, isF64: true, f64K: f64bits(bN.Imm)}, true
		}
		if bN.Op == OpParamF64 {
			return avx512AtomCmp{op: op, col: aN.Col, isF64: true, f64K: in.ParamsF64[bN.Imm]}, true
		}
	}
	return avx512AtomCmp{}, false
}

func matchAVX512Pred(p *Program, idx int, in *EvalInput) (avx512PredPlan, bool) {
	if idx < 0 || idx >= len(p.Nodes) {
		return avx512PredPlan{}, false
	}
	fn := p.Nodes[idx]
	if fn.Op == OpAnd || fn.Op == OpOr {
		a0, ok0 := matchAVX512AtomCmp(p, int(fn.A), in)
		a1, ok1 := matchAVX512AtomCmp(p, int(fn.B), in)
		if ok0 && ok1 {
			return avx512PredPlan{atoms: [2]avx512AtomCmp{a0, a1}, nAtoms: 2, combine: fn.Op}, true
		}
		return avx512PredPlan{}, false
	}
	if fn.Op == OpBetween {
		aN, bN, cN := p.Nodes[fn.A], p.Nodes[fn.B], p.Nodes[fn.C]
		if aN.Op == OpColRef && len(in.Cols[aN.Col]) >= in.RowCount {
			var lo, hi int64
			okLo, okHi := false, false
			switch bN.Op {
			case OpConstI64:
				lo, okLo = bN.Imm, true
			case OpParamI64:
				lo, okLo = in.ParamsI64[bN.Imm], true
			}
			switch cN.Op {
			case OpConstI64:
				hi, okHi = cN.Imm, true
			case OpParamI64:
				hi, okHi = in.ParamsI64[cN.Imm], true
			}
			if okLo && okHi {
				return avx512PredPlan{
					atoms: [2]avx512AtomCmp{
						{op: OpGe, col: aN.Col, i64K: lo},
						{op: OpLe, col: aN.Col, i64K: hi},
					},
					nAtoms:  2,
					combine: OpAnd,
				}, true
			}
		}
		return avx512PredPlan{}, false
	}
	a0, ok := matchAVX512AtomCmp(p, idx, in)
	if !ok {
		return avx512PredPlan{}, false
	}
	return avx512PredPlan{atoms: [2]avx512AtomCmp{a0}, nAtoms: 1}, true
}

func (a avx512AtomCmp) evalMaskVec(in *EvalInput, i int) archsimd.Mask64x8 {
	if !a.isF64 {
		vx := archsimd.LoadInt64x8(in.Cols[a.col][i : i+8])
		tv := archsimd.BroadcastInt64x8(a.i64K)
		switch a.op {
		case OpGt:
			return vx.Greater(tv)
		case OpGe:
			return vx.GreaterEqual(tv)
		case OpLt:
			return vx.Less(tv)
		case OpLe:
			return vx.LessEqual(tv)
		case OpEq:
			return vx.Equal(tv)
		default:
			return vx.NotEqual(tv)
		}
	}
	vx := archsimd.LoadFloat64x8(in.F64Cols[a.col][i : i+8])
	tv := archsimd.BroadcastFloat64x8(a.f64K)
	switch a.op {
	case OpF64Gt:
		return vx.Greater(tv)
	case OpF64Ge:
		return vx.GreaterEqual(tv)
	case OpF64Lt:
		return vx.Less(tv)
	case OpF64Le:
		return vx.LessEqual(tv)
	case OpF64Eq:
		return vx.Equal(tv)
	default:
		return vx.NotEqual(tv)
	}
}

func (a avx512AtomCmp) evalScalar(in *EvalInput, i int) bool {
	if !a.isF64 {
		x := in.Cols[a.col][i]
		switch a.op {
		case OpGt:
			return x > a.i64K
		case OpGe:
			return x >= a.i64K
		case OpLt:
			return x < a.i64K
		case OpLe:
			return x <= a.i64K
		case OpEq:
			return x == a.i64K
		default:
			return x != a.i64K
		}
	}
	x := in.F64Cols[a.col][i]
	switch a.op {
	case OpF64Gt:
		return x > a.f64K
	case OpF64Ge:
		return x >= a.f64K
	case OpF64Lt:
		return x < a.f64K
	case OpF64Le:
		return x <= a.f64K
	case OpF64Eq:
		return x == a.f64K
	default:
		return x != a.f64K
	}
}

func (pp avx512PredPlan) evalMaskVec(in *EvalInput, i int) archsimd.Mask64x8 {
	m := pp.atoms[0].evalMaskVec(in, i)
	if pp.nAtoms == 2 {
		m2 := pp.atoms[1].evalMaskVec(in, i)
		if pp.combine == OpAnd {
			return m.And(m2)
		}
		return m.Or(m2)
	}
	return m
}

func (pp avx512PredPlan) evalScalar(in *EvalInput, i int) bool {
	ok := pp.atoms[0].evalScalar(in, i)
	if pp.nAtoms == 2 {
		ok2 := pp.atoms[1].evalScalar(in, i)
		if pp.combine == OpAnd {
			return ok && ok2
		}
		return ok || ok2
	}
	return ok
}

// evalAVX512SimdFast evaluates common NOT-NULL 8-wide AVX-512 reductions,
// filters, and compound arithmetic/range expressions using Go 1.27
// compiler-intrinsic simd/archsimd vectors (zero unsafe, zero hand-encoded EVEX).
// Returns false when the host lacks AVX-512 or the program is not eligible.
func evalAVX512SimdFast(p *Program, in *EvalInput, res *EvalResult) bool {
	if !hostHasAVX512() || p == nil || in == nil || res == nil || in.RowCount == 0 {
		return false
	}
	switch p.Sink {
	case SinkSumI64, SinkCount, SinkSumF64,
		SinkMinMaxSumCount, SinkMinMaxSumCountF64,
		SinkFilterBitmask, SinkFilterIndices:
	default:
		return false
	}
	for c := range p.NumCols {
		if len(in.ColNulls[c]) > 0 && (in.ColNoNullMask&(uint32(1)<<uint(c))) == 0 {
			if chunkHasAnyNull(in.ColNulls[c], 0, in.RowCount) {
				return false
			}
		}
	}

	n := in.RowCount
	hasFilter := p.FilterNode >= 0
	var pp avx512PredPlan
	if hasFilter {
		var ok bool
		pp, ok = matchAVX512Pred(p, p.FilterNode, in)
		if !ok {
			return false
		}
	}

	switch p.Sink {
	case SinkCount:
		if !hasFilter {
			res.Count += uint64(n)
			return true
		}
		var cnt uint64
		i := 0
		for ; i+8 <= n; i += 8 {
			cnt += uint64(bits.OnesCount8(pp.evalMaskVec(in, i).ToBits()))
		}
		for ; i < n; i++ {
			if pp.evalScalar(in, i) {
				cnt++
			}
		}
		res.Count += cnt
		return true

	case SinkSumI64, SinkMinMaxSumCount:
		vp, ok := matchAVX512Val(p, p.ValueNode, in, false)
		if !ok {
			return false
		}
		wantMM := p.Sink == SinkMinMaxSumCount
		acc := archsimd.BroadcastInt64x8(0)
		var vMin, vMax archsimd.Int64x8
		hasMin := res.HasMin
		curMin, curMax := res.Min, res.Max
		if wantMM && hasMin {
			vMin = archsimd.BroadcastInt64x8(curMin)
			vMax = archsimd.BroadcastInt64x8(curMax)
		}
		var cnt uint64
		i := 0
		if !hasFilter {
			if wantMM && !hasMin {
				first := vp.loadI64Scalar(in, 0)
				vMin = archsimd.BroadcastInt64x8(first)
				vMax = vMin
				hasMin = true
			}
			for ; i+8 <= n; i += 8 {
				vy := vp.loadI64Vec(in, i)
				acc = acc.Add(vy)
				if wantMM {
					vMin = vMin.Min(vy)
					vMax = vMax.Max(vy)
				}
			}
			cnt = uint64(n)
		} else {
			for ; i+8 <= n; i += 8 {
				m := pp.evalMaskVec(in, i)
				mb := m.ToBits()
				if mb == 0 {
					continue
				}
				cnt += uint64(bits.OnesCount8(mb))
				vy := vp.loadI64Vec(in, i)
				acc = acc.Add(vy.Masked(m))
				if wantMM {
					if !hasMin {
						firstIdx := i + bits.TrailingZeros8(mb)
						first := vp.loadI64Scalar(in, firstIdx)
						vMin = archsimd.BroadcastInt64x8(first)
						vMax = vMin
						hasMin = true
					}
					vMin = vy.IfElse(m.And(vy.Less(vMin)), vMin)
					vMax = vy.IfElse(m.And(vy.Greater(vMax)), vMax)
				}
			}
		}
		var lanes [8]int64
		acc.Store(lanes[:])
		sum := res.Sum + lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7]
		if wantMM && hasMin {
			var minL, maxL [8]int64
			vMin.Store(minL[:])
			vMax.Store(maxL[:])
			curMin, curMax = minL[0], maxL[0]
			for k := 1; k < 8; k++ {
				if minL[k] < curMin {
					curMin = minL[k]
				}
				if maxL[k] > curMax {
					curMax = maxL[k]
				}
			}
		}
		for ; i < n; i++ {
			if hasFilter && !pp.evalScalar(in, i) {
				continue
			}
			v := vp.loadI64Scalar(in, i)
			sum += v
			if wantMM {
				if !hasMin {
					curMin, curMax, hasMin = v, v, true
				} else {
					if v < curMin {
						curMin = v
					}
					if v > curMax {
						curMax = v
					}
				}
			}
			if hasFilter {
				cnt++
			}
		}
		res.Sum = sum
		res.Count += cnt
		if wantMM && hasMin {
			res.Min, res.Max, res.HasMin = curMin, curMax, true
		}
		return true

	case SinkSumF64, SinkMinMaxSumCountF64:
		vp, ok := matchAVX512Val(p, p.ValueNode, in, true)
		if !ok {
			return false
		}
		wantMM := p.Sink == SinkMinMaxSumCountF64
		strictSum := p.FloatMode != FloatFast
		sum := res.SumF64
		acc := archsimd.BroadcastFloat64x8(0)
		var vMin, vMax archsimd.Float64x8
		hasMin := res.HasMin
		curMin, curMax := res.MinF64, res.MaxF64
		if wantMM && hasMin {
			vMin = archsimd.BroadcastFloat64x8(curMin)
			vMax = archsimd.BroadcastFloat64x8(curMax)
		}
		var cnt uint64
		var lanes [8]float64
		i := 0
		if !hasFilter {
			if wantMM && !hasMin {
				first := vp.loadF64Scalar(in, 0)
				vMin = archsimd.BroadcastFloat64x8(first)
				vMax = vMin
				hasMin = true
			}
			for ; i+8 <= n; i += 8 {
				vy := vp.loadF64Vec(in, i)
				if strictSum {
					// Fold lanes sequentially in row order 0..7 to match EvalInterpreted
					// bit-for-bit under FloatStrict/FloatReproducible.
					vy.Store(lanes[:])
					sum += lanes[0]
					sum += lanes[1]
					sum += lanes[2]
					sum += lanes[3]
					sum += lanes[4]
					sum += lanes[5]
					sum += lanes[6]
					sum += lanes[7]
				} else {
					acc = acc.Add(vy)
				}
				if wantMM {
					// Use ordered Less/Greater + IfElse instead of VMINPD/VMAXPD to
					// preserve exact IEEE-754 NaN and -0.0 semantics matching EvalInterpreted.
					vMin = vy.IfElse(vy.Less(vMin), vMin)
					vMax = vy.IfElse(vy.Greater(vMax), vMax)
				}
			}
			cnt = uint64(n)
		} else {
			for ; i+8 <= n; i += 8 {
				m := pp.evalMaskVec(in, i)
				mb := m.ToBits()
				if mb == 0 {
					continue
				}
				cnt += uint64(bits.OnesCount8(mb))
				vy := vp.loadF64Vec(in, i)
				if strictSum {
					// Skip masked-out lanes so -0.0 and cancellation match EvalInterpreted bit-for-bit.
					vy.Store(lanes[:])
					for b := mb; b != 0; b &= b - 1 {
						sum += lanes[bits.TrailingZeros8(b)]
					}
				} else {
					acc = acc.Add(vy.Masked(m))
				}
				if wantMM {
					if !hasMin {
						firstIdx := i + bits.TrailingZeros8(mb)
						first := vp.loadF64Scalar(in, firstIdx)
						vMin = archsimd.BroadcastFloat64x8(first)
						vMax = vMin
						hasMin = true
					}
					vMin = vy.IfElse(m.And(vy.Less(vMin)), vMin)
					vMax = vy.IfElse(m.And(vy.Greater(vMax)), vMax)
				}
			}
		}
		if !strictSum {
			acc.Store(lanes[:])
			for _, v := range lanes {
				sum += v
			}
		}
		if wantMM && hasMin {
			var minL, maxL [8]float64
			vMin.Store(minL[:])
			vMax.Store(maxL[:])
			curMin, curMax = minL[0], maxL[0]
			for k := 1; k < 8; k++ {
				if minL[k] < curMin {
					curMin = minL[k]
				}
				if maxL[k] > curMax {
					curMax = maxL[k]
				}
			}
		}
		for ; i < n; i++ {
			if hasFilter && !pp.evalScalar(in, i) {
				continue
			}
			v := vp.loadF64Scalar(in, i)
			sum += v
			if wantMM {
				if !hasMin {
					curMin, curMax, hasMin = v, v, true
				} else {
					if v < curMin {
						curMin = v
					}
					if v > curMax {
						curMax = v
					}
				}
			}
			if hasFilter {
				cnt++
			}
		}
		res.SumF64 = sum
		res.Count += cnt
		if wantMM && hasMin {
			res.MinF64, res.MaxF64, res.HasMin = curMin, curMax, true
		}
		return true

	case SinkFilterBitmask:
		needWords := (n + 63) >> 6
		if len(in.OutBitmask) < needWords {
			return false
		}
		bm := in.OutBitmask[:needWords]
		clear(bm)
		if !hasFilter {
			fullWords := n >> 6
			for w := range fullWords {
				bm[w] = ^uint64(0)
			}
			if rem := uint(n & 63); rem != 0 {
				bm[fullWords] = (uint64(1) << rem) - 1
			}
			res.Count += uint64(n)
			return true
		}
		var cnt uint64
		i := 0
		w := 0
		for ; i+64 <= n; i += 64 {
			var word uint64
			for b := range 8 {
				mb := pp.evalMaskVec(in, i+b*8).ToBits()
				word |= uint64(mb) << uint(b*8)
				cnt += uint64(bits.OnesCount8(mb))
			}
			bm[w] = word
			w++
		}
		var tailWord uint64
		shift := uint(0)
		for ; i+8 <= n; i += 8 {
			mb := pp.evalMaskVec(in, i).ToBits()
			tailWord |= uint64(mb) << shift
			cnt += uint64(bits.OnesCount8(mb))
			shift += 8
		}
		for ; i < n; i++ {
			if pp.evalScalar(in, i) {
				tailWord |= uint64(1) << shift
				cnt++
			}
			shift++
		}
		if w < len(bm) {
			bm[w] = tailWord
		}
		res.Count += cnt
		return true

	case SinkFilterIndices:
		if uint64(len(in.OutIndices)) < res.Count+uint64(n) {
			return false
		}
		out := in.OutIndices
		rowBase := uint32(in.RowBase)
		cnt := res.Count
		if !hasFilter {
			for i := range n {
				out[cnt+uint64(i)] = rowBase + uint32(i)
			}
			res.Count = cnt + uint64(n)
			return true
		}
		i := 0
		for ; i+8 <= n; i += 8 {
			mb := pp.evalMaskVec(in, i).ToBits()
			if mb == 0 {
				continue
			}
			base := rowBase + uint32(i)
			if mb == 0xFF {
				out[cnt] = base
				out[cnt+1] = base + 1
				out[cnt+2] = base + 2
				out[cnt+3] = base + 3
				out[cnt+4] = base + 4
				out[cnt+5] = base + 5
				out[cnt+6] = base + 6
				out[cnt+7] = base + 7
				cnt += 8
				continue
			}
			for mb != 0 {
				tz := uint32(bits.TrailingZeros8(mb))
				mb &= mb - 1
				out[cnt] = base + tz
				cnt++
			}
		}
		for ; i < n; i++ {
			if pp.evalScalar(in, i) {
				out[cnt] = rowBase + uint32(i)
				cnt++
			}
		}
		res.Count = cnt
		return true
	}

	return false
}
