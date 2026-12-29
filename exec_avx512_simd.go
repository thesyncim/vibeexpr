//go:build amd64 && goexperiment.simd

package exprjit

import (
	"math/bits"
	"simd/archsimd"
)

// evalAVX512SimdFast evaluates common NOT-NULL 8-wide AVX-512 reductions using
// Go 1.27 compiler-intrinsic simd/archsimd vectors (zero unsafe, zero hand-encoded
// EVEX). Returns false when the host lacks AVX-512 or the program is not eligible.
func evalAVX512SimdFast(p *Program, in *EvalInput, res *EvalResult) bool {
	if !hostHasAVX512() || p == nil || in == nil || res == nil || in.RowCount == 0 {
		return false
	}
	if p.Sink != SinkSumI64 && p.Sink != SinkCount && p.Sink != SinkSumF64 {
		return false
	}
	for c := range p.NumCols {
		if len(in.ColNulls[c]) > 0 && (in.ColNoNullMask&(uint32(1)<<uint(c))) == 0 {
			if chunkHasAnyNull(in.ColNulls[c], 0, in.RowCount) {
				return false
			}
		}
	}

	// Fast path 1: unfiltered SUM(col0) over int64.
	if p.Sink == SinkSumI64 && p.FilterNode < 0 && p.ValueNode >= 0 && p.Nodes[p.ValueNode].Op == OpColRef {
		col := in.Cols[p.Nodes[p.ValueNode].Col][:in.RowCount]
		acc := archsimd.BroadcastInt64x8(0)
		i := 0
		for ; i+8 <= len(col); i += 8 {
			acc = acc.Add(archsimd.LoadInt64x8(col[i : i+8]))
		}
		var lanes [8]int64
		acc.Store(lanes[:])
		sum := res.Sum + lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7]
		for ; i < len(col); i++ {
			sum += col[i]
		}
		res.Sum = sum
		res.Count += uint64(len(col))
		return true
	}

	// Fast path 2: unfiltered SUM(f64col0) over float64.
	if p.Sink == SinkSumF64 && p.FilterNode < 0 && p.ValueNode >= 0 && p.Nodes[p.ValueNode].Op == OpF64ColRef {
		col := in.F64Cols[p.Nodes[p.ValueNode].Col][:in.RowCount]
		acc := archsimd.BroadcastFloat64x8(0)
		i := 0
		for ; i+8 <= len(col); i += 8 {
			acc = acc.Add(archsimd.LoadFloat64x8(col[i : i+8]))
		}
		var lanes [8]float64
		acc.Store(lanes[:])
		sum := res.SumF64
		for _, v := range lanes {
			sum += v
		}
		for ; i < len(col); i++ {
			sum += col[i]
		}
		res.SumF64 = sum
		res.Count += uint64(len(col))
		return true
	}

	// Fast path 3: filtered COUNT(*) or SUM(colV) with single ColRef cmp (const/param).
	if (p.Sink == SinkCount || p.Sink == SinkSumI64) && p.FilterNode >= 0 && p.FilterNode < len(p.Nodes) {
		fn := p.Nodes[p.FilterNode]
		if fn.Op != OpGt && fn.Op != OpGe && fn.Op != OpLt && fn.Op != OpLe && fn.Op != OpEq && fn.Op != OpNe {
			return false
		}
		aN := p.Nodes[fn.A]
		bN := p.Nodes[fn.B]
		if aN.Op != OpColRef || (bN.Op != OpConstI64 && bN.Op != OpParamI64) {
			return false
		}
		var thresh int64
		if bN.Op == OpConstI64 {
			thresh = bN.Imm
		} else {
			thresh = in.ParamsI64[bN.Imm]
		}
		fcol := in.Cols[aN.Col][:in.RowCount]
		vCol := fcol
		isSum := p.Sink == SinkSumI64
		if isSum {
			if p.ValueNode < 0 || p.Nodes[p.ValueNode].Op != OpColRef {
				return false
			}
			vCol = in.Cols[p.Nodes[p.ValueNode].Col][:in.RowCount]
		}
		tv := archsimd.BroadcastInt64x8(thresh)
		acc := archsimd.BroadcastInt64x8(0)
		var cnt uint64
		i := 0
		for ; i+8 <= len(fcol); i += 8 {
			vx := archsimd.LoadInt64x8(fcol[i : i+8])
			var m archsimd.Mask64x8
			switch fn.Op {
			case OpGt:
				m = vx.Greater(tv)
			case OpGe:
				m = vx.GreaterEqual(tv)
			case OpLt:
				m = vx.Less(tv)
			case OpLe:
				m = vx.LessEqual(tv)
			case OpEq:
				m = vx.Equal(tv)
			case OpNe:
				m = vx.NotEqual(tv)
			}
			cnt += uint64(bits.OnesCount8(m.ToBits()))
			if isSum {
				vy := archsimd.LoadInt64x8(vCol[i : i+8])
				acc = acc.Add(vy.Masked(m))
			}
		}
		var sum int64
		if isSum {
			var lanes [8]int64
			acc.Store(lanes[:])
			sum = lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] + lanes[6] + lanes[7]
		}
		for ; i < len(fcol); i++ {
			x := fcol[i]
			var ok bool
			switch fn.Op {
			case OpGt:
				ok = x > thresh
			case OpGe:
				ok = x >= thresh
			case OpLt:
				ok = x < thresh
			case OpLe:
				ok = x <= thresh
			case OpEq:
				ok = x == thresh
			case OpNe:
				ok = x != thresh
			}
			if ok {
				cnt++
				if isSum {
					sum += vCol[i]
				}
			}
		}
		res.Count += cnt
		if isSum {
			res.Sum += sum
		}
		return true
	}

	return false
}
