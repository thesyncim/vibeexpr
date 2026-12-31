package exprjit

import "math"

// EvalInterpreted evaluates a verified program using pure safe Go with exact
// SQL 3-valued NULL semantics. Serves as both the automatic fallback (on -tags nojit,
// unsupported arch/OS, or rejected IR) and the differential fuzz oracle.
// Performs 0 B/op and 0 allocs/op warm.
func EvalInterpreted(p *Program, in *EvalInput, res *EvalResult) error {
	if err := p.CheckBounds(in); err != nil {
		return err
	}
	if res == nil {
		return ErrBounds
	}
	if in.RowCount == 0 {
		return nil
	}
	return p.evalRows(in, res)
}

func b2i64(b bool) int64 {
	if b {
		return 1
	}
	return 0
}

func f64bits(v int64) float64 { return math.Float64frombits(uint64(v)) }

func evalColNull(colNulls []uint64, wordIdx int, bitMask uint64) bool {
	return len(colNulls) > 0 && (colNulls[wordIdx]&bitMask) != 0
}

// readPackedUint reads row r's w-bit (w in {2,4,8,16,32}) LSB-first unsigned integer.
func readPackedUint(data []byte, r int, w uint) uint64 {
	switch w {
	case 2:
		return uint64((data[r>>2] >> (uint(r&3) * 2)) & 0x3)
	case 4:
		return uint64((data[r>>1] >> (uint(r&1) * 4)) & 0xF)
	case 8:
		return uint64(data[r])
	case 16:
		off := r << 1
		return uint64(data[off]) | (uint64(data[off+1]) << 8)
	case 32:
		off := r << 2
		return uint64(data[off]) | (uint64(data[off+1]) << 8) | (uint64(data[off+2]) << 16) | (uint64(data[off+3]) << 24)
	default:
		return 0
	}
}

func evalHashProbe(keys []int64, occ []uint64, key int64) (int, bool) {
	n := len(keys)
	if n == 0 {
		return 0, false
	}
	mask := uint64(n - 1)
	slot := HashMix64(uint64(key)) & mask
	for range n {
		if (occ[slot>>6] & (uint64(1) << (slot & 63))) == 0 {
			return 0, false
		}
		if keys[slot] == key {
			return int(slot), true
		}
		slot = (slot + 1) & mask
	}
	return 0, false
}

func evalBloomProbe(blocks []uint32, blockMask uint32, key int64) bool {
	if len(blocks) == 0 {
		return true
	}
	h := HashMix64(uint64(key))
	base := uint64(uint32(h)&blockMask) << 3
	h2 := uint32(h >> 32)
	for p := range uint(4) {
		w := uint64((h2 >> (p * 3)) & 7)
		b := (h2 >> (12 + p*5)) & 31
		if (blocks[base+w] & (uint32(1) << b)) == 0 {
			return false
		}
	}
	return true
}

func (in *EvalInput) topKI64Insert(res *EvalResult, rowID, score int64) {
	k := in.TopK
	if k <= 0 {
		return
	}
	worse := func(i, j int) bool {
		// In DESC mode (TopKMinMode=false), root holds smallest retained score (evict smallest).
		// In ASC mode (TopKMinMode=true), root holds largest retained score (evict largest).
		si, sj := in.OutTopKI64Score[i], in.OutTopKI64Score[j]
		if in.TopKMinMode {
			return si > sj || (si == sj && in.OutTopKIdx[i] > in.OutTopKIdx[j])
		}
		return si < sj || (si == sj && in.OutTopKIdx[i] > in.OutTopKIdx[j])
	}
	betterThanRoot := func() bool {
		sr := in.OutTopKI64Score[0]
		if in.TopKMinMode {
			return score < sr || (score == sr && int32(rowID) < in.OutTopKIdx[0])
		}
		return score > sr || (score == sr && int32(rowID) < in.OutTopKIdx[0])
	}
	n := int(res.Count)
	if n < k {
		in.OutTopKIdx[n] = int32(rowID)
		in.OutTopKI64Score[n] = score
		// Sift up
		idx := n
		for idx > 0 {
			parent := (idx - 1) >> 1
			if !worse(idx, parent) {
				break
			}
			in.OutTopKIdx[idx], in.OutTopKIdx[parent] = in.OutTopKIdx[parent], in.OutTopKIdx[idx]
			in.OutTopKI64Score[idx], in.OutTopKI64Score[parent] = in.OutTopKI64Score[parent], in.OutTopKI64Score[idx]
			idx = parent
		}
		res.Count++
		if int(res.Count) == k {
			res.TopKCutoffI64 = in.OutTopKI64Score[0]
			res.HasTopKCutoff = true
		}
		return
	}
	if !betterThanRoot() {
		return
	}
	in.OutTopKIdx[0] = int32(rowID)
	in.OutTopKI64Score[0] = score
	// Sift down
	idx := 0
	for {
		l := idx*2 + 1
		if l >= k {
			break
		}
		best := l
		if r := l + 1; r < k && worse(r, l) {
			best = r
		}
		if !worse(best, idx) {
			break
		}
		in.OutTopKIdx[idx], in.OutTopKIdx[best] = in.OutTopKIdx[best], in.OutTopKIdx[idx]
		in.OutTopKI64Score[idx], in.OutTopKI64Score[best] = in.OutTopKI64Score[best], in.OutTopKI64Score[idx]
		idx = best
	}
	res.TopKCutoffI64 = in.OutTopKI64Score[0]
	res.HasTopKCutoff = true
}

func (p *Program) evalRows(in *EvalInput, res *EvalResult) error {
	var vals [MaxOps]int64
	var nulls [MaxOps]bool
	nodes := p.Nodes
	nRows := in.RowCount
	bitsetBits := in.BitsetBits
	if bitsetBits == 0 && len(in.Bitset) > 0 {
		bitsetBits = uint64(len(in.Bitset)) * 64
	}
	var slotBits [MaxBitsets]uint64
	for s := range MaxBitsets {
		if in.BitsetSlotsBits[s] > 0 {
			slotBits[s] = in.BitsetSlotsBits[s]
		} else if len(in.Bitsets[s]) > 0 {
			slotBits[s] = uint64(len(in.Bitsets[s])) * 64
		}
	}

	if p.Sink == SinkFilterBitmask && len(in.OutBitmask) > 0 {
		clear(in.OutBitmask[:(nRows+63)>>6])
	}
	if (p.Sink == SinkProjectI64 || p.Sink == SinkProjectF64) && len(in.OutNulls) > 0 {
		clear(in.OutNulls[:(nRows+63)>>6])
	}

	for r := range nRows {
		wordIdx := r >> 6
		bitMask := uint64(1) << (uint(r) & 63)
		for i := range nodes {
			evalNode(&nodes[i], i, r, wordIdx, bitMask, in, bitsetBits, &slotBits, &vals, &nulls)
		}
		p.applyRowSink(in, res, r, wordIdx, bitMask, &vals, &nulls)
	}
	return nil
}

func evalNode(n *Node, i, r, wordIdx int, bitMask uint64, in *EvalInput, bitsetBits uint64, slotBits *[MaxBitsets]uint64, vals *[MaxOps]int64, nulls *[MaxOps]bool) {
	switch n.Op {
	case OpColRef:
		c := int(n.Col)
		vals[i] = in.Cols[c][r]
		nulls[i] = evalColNull(in.ColNulls[c], wordIdx, bitMask)
	case OpColRefBitPacked:
		c := int(n.Col)
		vals[i] = int64(readPackedUint(in.CompressedCols[c], r, uint(n.Mask)))
		nulls[i] = evalColNull(in.ColNulls[c], wordIdx, bitMask)
	case OpColRefZigZagW:
		c := int(n.Col)
		u := readPackedUint(in.CompressedCols[c], r, uint(n.Mask))
		vals[i] = int64((u >> 1) ^ -(u & 1))
		nulls[i] = evalColNull(in.ColNulls[c], wordIdx, bitMask)
	case OpColRefFOR:
		c := int(n.Col)
		vals[i] = int64(readPackedUint(in.CompressedCols[c], r, uint(n.Mask))) + n.Imm + in.CompressedBase[c]
		nulls[i] = evalColNull(in.ColNulls[c], wordIdx, bitMask)
	case OpHashProbeExists:
		if nulls[n.A] {
			vals[i], nulls[i] = 0, true
			break
		}
		_, ok := evalHashProbe(in.ProbeKeys, in.ProbeOccupied, vals[n.A])
		vals[i], nulls[i] = b2i64(ok), false
	case OpHashProbeI64:
		if nulls[n.A] {
			vals[i], nulls[i] = 0, true
			break
		}
		slot, ok := evalHashProbe(in.ProbeKeys, in.ProbeOccupied, vals[n.A])
		if !ok {
			vals[i], nulls[i] = 0, true
		} else {
			vals[i], nulls[i] = in.ProbeVals[slot], false
		}
	case OpHashProbeSlotExists:
		if nulls[n.A] {
			vals[i], nulls[i] = 0, true
			break
		}
		s := int(n.Imm)
		_, ok := evalHashProbe(in.ProbeSlotKeys[s], in.ProbeSlotOccupied[s], vals[n.A])
		vals[i], nulls[i] = b2i64(ok), false
	case OpHashProbeSlotI64:
		if nulls[n.A] {
			vals[i], nulls[i] = 0, true
			break
		}
		s := int(n.Imm)
		slot, ok := evalHashProbe(in.ProbeSlotKeys[s], in.ProbeSlotOccupied[s], vals[n.A])
		if !ok {
			vals[i], nulls[i] = 0, true
		} else {
			vals[i], nulls[i] = in.ProbeSlotVals[s][slot], false
		}
	case OpBloomProbe:
		if nulls[n.A] {
			vals[i], nulls[i] = 0, true
			break
		}
		s := int(n.Imm)
		vals[i], nulls[i] = b2i64(evalBloomProbe(in.BloomBlocks[s], in.BloomBlockMask[s], vals[n.A])), false
	case OpColRefFSSTEq, OpColRefFSSTPrefix:
		c := int(n.Col)
		nulls[i] = evalColNull(in.ColNulls[c], wordIdx, bitMask)
		if !nulls[i] {
			vals[i] = b2i64(evalFSSTMatch(in.FSSTCols[c], in.FSSTPatterns[n.Imm], r, n.Op == OpColRefFSSTPrefix))
		} else {
			vals[i] = 0
		}
	case OpJSONBGetI64:
		c := int(n.Col)
		if evalColNull(in.ColNulls[c], wordIdx, bitMask) {
			vals[i], nulls[i] = 0, true
		} else if v, ok := evalJSONBGetI64(in.JSONBCols[c], r, in.JSONBKeys[n.Imm]); ok {
			vals[i], nulls[i] = v, false
		} else {
			vals[i], nulls[i] = 0, true
		}
	case OpJSONBGetF64:
		c := int(n.Col)
		if evalColNull(in.ColNulls[c], wordIdx, bitMask) {
			vals[i], nulls[i] = 0, true
		} else if v, ok := evalJSONBGetF64(in.JSONBCols[c], r, in.JSONBKeys[n.Imm]); ok {
			vals[i], nulls[i] = int64(math.Float64bits(v)), false
		} else {
			vals[i], nulls[i] = 0, true
		}
	case OpJSONBHasKey:
		c := int(n.Col)
		if evalColNull(in.ColNulls[c], wordIdx, bitMask) {
			vals[i], nulls[i] = 0, true
		} else {
			vals[i], nulls[i] = b2i64(evalJSONBHasKey(in.JSONBCols[c], r, in.JSONBKeys[n.Imm])), false
		}
	case OpJSONBTypeOf:
		c := int(n.Col)
		if evalColNull(in.ColNulls[c], wordIdx, bitMask) {
			vals[i], nulls[i] = 0, true
		} else {
			vals[i], nulls[i] = evalJSONBTypeOf(in.JSONBCols[c], r, in.JSONBKeys[n.Imm]), false
		}
	case OpJSONBGetBool:
		c := int(n.Col)
		if evalColNull(in.ColNulls[c], wordIdx, bitMask) {
			vals[i], nulls[i] = 0, true
		} else if v, ok := evalJSONBGetBool(in.JSONBCols[c], r, in.JSONBKeys[n.Imm]); ok {
			vals[i], nulls[i] = v, false
		} else {
			vals[i], nulls[i] = 0, true
		}
	case OpJSONBStrEq:
		c := int(n.Col)
		if evalColNull(in.ColNulls[c], wordIdx, bitMask) {
			vals[i], nulls[i] = 0, true
		} else if m, ok := evalJSONBStrEq(in.JSONBCols[c], r, in.JSONBKeys[n.Imm], in.JSONBTargets[n.Mask]); ok {
			vals[i], nulls[i] = b2i64(m), false
		} else {
			vals[i], nulls[i] = 0, true
		}
	case OpJSONBStrPrefix:
		c := int(n.Col)
		if evalColNull(in.ColNulls[c], wordIdx, bitMask) {
			vals[i], nulls[i] = 0, true
		} else if m, ok := evalJSONBStrPrefix(in.JSONBCols[c], r, in.JSONBKeys[n.Imm], in.JSONBTargets[n.Mask]); ok {
			vals[i], nulls[i] = b2i64(m), false
		} else {
			vals[i], nulls[i] = 0, true
		}
	case OpColRefRLE:
		c := int(n.Col)
		nulls[i] = evalColNull(in.ColNulls[c], wordIdx, bitMask)
		if !nulls[i] {
			if v, ok := evalRLERow(in.RLECols[c], r); ok {
				vals[i] = v
			} else {
				vals[i], nulls[i] = 0, true
			}
		} else {
			vals[i] = 0
		}
	case OpColRefByteSlice:
		c := int(n.Col)
		nulls[i] = evalColNull(in.ColNulls[c], wordIdx, bitMask)
		if !nulls[i] {
			vals[i] = int64(in.ByteSliceCols[c].DecodeRow(r))
		} else {
			vals[i] = 0
		}
	case OpColRefALP:
		c := int(n.Col)
		nulls[i] = evalColNull(in.ColNulls[c], wordIdx, bitMask)
		if !nulls[i] {
			if len(in.ALPExcBitmap[c]) > 0 && (in.ALPExcBitmap[c][wordIdx]&bitMask) != 0 {
				vals[i] = int64(math.Float64bits(in.ALPExcVals[c][r]))
			} else {
				u := readPackedUint(in.CompressedCols[c], r, uint(n.Mask))
				vals[i] = int64(math.Float64bits(float64(int64(u)+n.Imm+in.CompressedBase[c]) * in.ALPScale[c]))
			}
		} else {
			vals[i] = 0
		}
	case OpStrView16Cmp:
		c := int(n.Col)
		op := StrView16Op(n.Mask)
		rowNull := evalColNull(in.StrViewNulls[c], wordIdx, bitMask)
		if op == StrOpIsNull {
			vals[i], nulls[i] = b2i64(rowNull), false
		} else if op == StrOpIsNotNull {
			vals[i], nulls[i] = b2i64(!rowNull), false
		} else if rowNull {
			vals[i], nulls[i] = 0, true
		} else {
			match, isNull := evalStrView16Node(in.StrViewCols[c][r], in.StrViewArenas[c], in.StrViewTargets[n.Imm], op)
			vals[i], nulls[i] = b2i64(match), isNull
		}
	case OpStrViewHashProbe:
		c := int(n.Col)
		if evalColNull(in.StrViewNulls[c], wordIdx, bitMask) {
			vals[i], nulls[i] = 0, true
		} else {
			match, isNull := evalStrViewHashProbe(in.StrViewCols[c][r], in.StrViewArenas[c], &in.StrProbeTables[n.Imm])
			vals[i], nulls[i] = b2i64(match), isNull
		}
	case OpF64ColRef:
		c := int(n.Col)
		vals[i] = int64(math.Float64bits(in.F64Cols[c][r]))
		nulls[i] = evalColNull(in.ColNulls[c], wordIdx, bitMask)
	case OpConstI64, OpF64Const:
		vals[i] = n.Imm
		nulls[i] = false
	case OpParamI64:
		vals[i] = in.ParamsI64[n.Imm]
		nulls[i] = false
	case OpParamF64:
		vals[i] = int64(math.Float64bits(in.ParamsF64[n.Imm]))
		nulls[i] = false
	case OpNeg:
		vals[i] = -vals[n.A]
		nulls[i] = nulls[n.A]
	case OpAbs:
		v := vals[n.A]
		if v < 0 {
			v = -v
		}
		vals[i] = v
		nulls[i] = nulls[n.A]
	case OpAdd:
		vals[i] = vals[n.A] + vals[n.B]
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpSub:
		vals[i] = vals[n.A] - vals[n.B]
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpMul:
		vals[i] = vals[n.A] * vals[n.B]
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpBitAnd:
		vals[i] = vals[n.A] & vals[n.B]
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpBitOr:
		vals[i] = vals[n.A] | vals[n.B]
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpBitXor:
		vals[i] = vals[n.A] ^ vals[n.B]
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpShl:
		vals[i] = vals[n.A] << (uint64(vals[n.B]) & 63)
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpShr:
		vals[i] = vals[n.A] >> (uint64(vals[n.B]) & 63)
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpEq:
		vals[i] = b2i64(vals[n.A] == vals[n.B])
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpNe:
		vals[i] = b2i64(vals[n.A] != vals[n.B])
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpLt:
		vals[i] = b2i64(vals[n.A] < vals[n.B])
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpLe:
		vals[i] = b2i64(vals[n.A] <= vals[n.B])
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpGt:
		vals[i] = b2i64(vals[n.A] > vals[n.B])
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpGe:
		vals[i] = b2i64(vals[n.A] >= vals[n.B])
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpBetween:
		v := vals[n.A]
		ge := v >= vals[n.B]
		le := v <= vals[n.C]
		gNull := nulls[n.A] || nulls[n.B]
		lNull := nulls[n.A] || nulls[n.C]
		gFalse := !gNull && !ge
		lFalse := !lNull && !le
		if gFalse || lFalse {
			vals[i], nulls[i] = 0, false
		} else if gNull || lNull {
			vals[i], nulls[i] = 0, true
		} else {
			vals[i], nulls[i] = 1, false
		}
	case OpNot:
		vals[i] = vals[n.A] ^ 1
		nulls[i] = nulls[n.A]
	case OpAnd:
		aF := !nulls[n.A] && vals[n.A] == 0
		bF := !nulls[n.B] && vals[n.B] == 0
		if aF || bF {
			vals[i], nulls[i] = 0, false
		} else if nulls[n.A] || nulls[n.B] {
			vals[i], nulls[i] = 0, true
		} else {
			vals[i], nulls[i] = vals[n.A]&vals[n.B], false
		}
	case OpOr:
		aT := !nulls[n.A] && vals[n.A] != 0
		bT := !nulls[n.B] && vals[n.B] != 0
		if aT || bT {
			vals[i], nulls[i] = 1, false
		} else if nulls[n.A] || nulls[n.B] {
			vals[i], nulls[i] = 0, true
		} else {
			vals[i], nulls[i] = 0, false
		}
	case OpSelect, OpF64Select:
		if !nulls[n.A] && vals[n.A] != 0 {
			vals[i], nulls[i] = vals[n.B], nulls[n.B]
		} else {
			vals[i], nulls[i] = vals[n.C], nulls[n.C]
		}
	case OpCoalesce, OpF64Coalesce:
		if !nulls[n.A] {
			vals[i], nulls[i] = vals[n.A], false
		} else {
			vals[i], nulls[i] = vals[n.B], nulls[n.B]
		}
	case OpIsNull, OpF64IsNull:
		vals[i], nulls[i] = b2i64(nulls[n.A]), false
	case OpIsNotNull, OpF64IsNotNull:
		vals[i], nulls[i] = b2i64(!nulls[n.A]), false
	case OpMin2:
		vals[i] = min(vals[n.A], vals[n.B])
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpMax2:
		vals[i] = max(vals[n.A], vals[n.B])
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpDivConst:
		if n.Imm == -1 {
			vals[i] = -vals[n.A]
		} else {
			vals[i] = vals[n.A] / n.Imm
		}
		nulls[i] = nulls[n.A]
	case OpModConst:
		if n.Imm == -1 {
			vals[i] = 0
		} else {
			vals[i] = vals[n.A] % n.Imm
		}
		nulls[i] = nulls[n.A]
	case OpInBitset64:
		d := uint64(vals[n.A]) - uint64(n.Imm)
		vals[i] = b2i64(d < 64 && ((n.Mask>>d)&1) != 0)
		nulls[i] = nulls[n.A]
	case OpBitsetLookup:
		k := uint64(vals[n.A])
		vals[i] = b2i64(k < bitsetBits && ((in.Bitset[k>>6]>>(k&63))&1) != 0)
		nulls[i] = nulls[n.A]
	case OpBitsetSlot:
		s := int(n.Imm)
		k := uint64(vals[n.A])
		vals[i] = b2i64(k < slotBits[s] && ((in.Bitsets[s][k>>6]>>(k&63))&1) != 0)
		nulls[i] = nulls[n.A]
	case OpF64Neg:
		vals[i] = int64(uint64(vals[n.A]) ^ (uint64(1) << 63))
		nulls[i] = nulls[n.A]
	case OpF64Abs:
		vals[i] = int64(uint64(vals[n.A]) &^ (uint64(1) << 63))
		nulls[i] = nulls[n.A]
	case OpF64Add:
		vals[i] = int64(math.Float64bits(f64bits(vals[n.A]) + f64bits(vals[n.B])))
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpF64Sub:
		vals[i] = int64(math.Float64bits(f64bits(vals[n.A]) - f64bits(vals[n.B])))
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpF64Mul:
		vals[i] = int64(math.Float64bits(f64bits(vals[n.A]) * f64bits(vals[n.B])))
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpF64Div:
		vals[i] = int64(math.Float64bits(f64bits(vals[n.A]) / f64bits(vals[n.B])))
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpF64Eq:
		vals[i] = b2i64(f64bits(vals[n.A]) == f64bits(vals[n.B]))
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpF64Ne:
		vals[i] = b2i64(f64bits(vals[n.A]) != f64bits(vals[n.B]))
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpF64Lt:
		vals[i] = b2i64(f64bits(vals[n.A]) < f64bits(vals[n.B]))
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpF64Le:
		vals[i] = b2i64(f64bits(vals[n.A]) <= f64bits(vals[n.B]))
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpF64Gt:
		vals[i] = b2i64(f64bits(vals[n.A]) > f64bits(vals[n.B]))
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpF64Ge:
		vals[i] = b2i64(f64bits(vals[n.A]) >= f64bits(vals[n.B]))
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpI64ToF64:
		vals[i] = int64(math.Float64bits(float64(vals[n.A])))
		nulls[i] = nulls[n.A]
	case OpPrefixEq:
		vals[i] = b2i64(uint64(vals[n.A]) == uint64(vals[n.B]))
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpPrefixLt:
		vals[i] = b2i64(uint64(vals[n.A]) < uint64(vals[n.B]))
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpHashMix64:
		vals[i] = int64(HashMix64(uint64(vals[n.A])))
		nulls[i] = nulls[n.A]
	case OpNullIf:
		if !nulls[n.A] && !nulls[n.B] && vals[n.A] == vals[n.B] {
			vals[i], nulls[i] = 0, true
		} else {
			vals[i], nulls[i] = vals[n.A], nulls[n.A]
		}
	case OpIsDistinctFrom:
		if nulls[n.A] && nulls[n.B] {
			vals[i] = 0
		} else {
			vals[i] = b2i64(nulls[n.A] != nulls[n.B] || vals[n.A] != vals[n.B])
		}
		nulls[i] = false
	case OpF64Between:
		a := f64bits(vals[n.A])
		ge := a >= f64bits(vals[n.B])
		le := a <= f64bits(vals[n.C])
		gNull := nulls[n.A] || nulls[n.B]
		lNull := nulls[n.A] || nulls[n.C]
		gFalse := !gNull && !ge
		lFalse := !lNull && !le
		if gFalse || lFalse {
			vals[i], nulls[i] = 0, false
		} else if gNull || lNull {
			vals[i], nulls[i] = 0, true
		} else {
			vals[i], nulls[i] = 1, false
		}
	case OpF64Min2:
		if f64bits(vals[n.A]) <= f64bits(vals[n.B]) {
			vals[i] = vals[n.A]
		} else {
			vals[i] = vals[n.B]
		}
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpF64Max2:
		if f64bits(vals[n.A]) >= f64bits(vals[n.B]) {
			vals[i] = vals[n.A]
		} else {
			vals[i] = vals[n.B]
		}
		nulls[i] = nulls[n.A] || nulls[n.B]
	case OpF64Sqrt:
		vals[i] = int64(math.Float64bits(math.Sqrt(f64bits(vals[n.A]))))
		nulls[i] = nulls[n.A]
	case OpF64ToI64Trunc:
		vals[i] = F64ToI64Trunc(f64bits(vals[n.A]))
		nulls[i] = nulls[n.A]
	}
}

func (p *Program) applyRowSink(in *EvalInput, res *EvalResult, r, wordIdx int, bitMask uint64, vals *[MaxOps]int64, nulls *[MaxOps]bool) {
	valIdx := p.ValueNode
	if p.Sink == SinkProjectI64 || p.Sink == SinkProjectF64 {
		if p.Sink == SinkProjectI64 {
			in.OutI64[r] = vals[valIdx]
		} else {
			in.OutF64[r] = f64bits(vals[valIdx])
		}
		if nulls[valIdx] {
			if len(in.OutNulls) > 0 {
				in.OutNulls[wordIdx] |= bitMask
			}
		} else {
			res.Count++
		}
		return
	}
	if p.FilterNode >= 0 && (nulls[p.FilterNode] || vals[p.FilterNode] == 0) {
		return
	}
	grpCol := p.GroupCol
	maxGrp := uint64(p.MaxGroups)
	rowBase := uint32(in.RowBase)
	switch p.Sink {
	case SinkCount:
		res.Count++
	case SinkSumI64:
		if !nulls[valIdx] {
			res.Sum += vals[valIdx]
			res.Count++
		}
	case SinkMinMaxSumCount:
		if !nulls[valIdx] {
			v := vals[valIdx]
			res.Sum += v
			if !res.HasMin {
				res.Min, res.Max, res.HasMin = v, v, true
			} else {
				res.Min = min(res.Min, v)
				res.Max = max(res.Max, v)
			}
			res.Count++
		}
	case SinkFilterIndices:
		in.OutIndices[res.Count] = rowBase + uint32(r)
		res.Count++
	case SinkFilterBitmask:
		in.OutBitmask[wordIdx] |= bitMask
		res.Count++
	case SinkGroupCodeSum, SinkGroupMinMaxSumCount:
		if nulls[valIdx] || evalColNull(in.ColNulls[grpCol], wordIdx, bitMask) {
			return
		}
		g := uint64(in.Cols[grpCol][r])
		if g >= maxGrp {
			return
		}
		v := vals[valIdx]
		in.GroupSums[g] += v
		if p.Sink == SinkGroupMinMaxSumCount {
			if in.GroupCounts[g] == 0 {
				in.GroupMins[g], in.GroupMaxs[g] = v, v
			} else {
				in.GroupMins[g] = min(in.GroupMins[g], v)
				in.GroupMaxs[g] = max(in.GroupMaxs[g], v)
			}
		}
		in.GroupCounts[g]++
		res.Count++
	case SinkSumF64:
		if !nulls[valIdx] {
			res.SumF64 += f64bits(vals[valIdx])
			res.Count++
		}
	case SinkMinMaxSumCountF64:
		if !nulls[valIdx] {
			v := f64bits(vals[valIdx])
			res.SumF64 += v
			if !res.HasMin {
				res.MinF64, res.MaxF64, res.HasMin = v, v, true
			} else {
				if v < res.MinF64 {
					res.MinF64 = v
				}
				if v > res.MaxF64 {
					res.MaxF64 = v
				}
			}
			res.Count++
		}
	case SinkGroupCodeSumF64:
		if nulls[valIdx] || evalColNull(in.ColNulls[grpCol], wordIdx, bitMask) {
			return
		}
		g := uint64(in.Cols[grpCol][r])
		if g < maxGrp {
			cur := f64bits(in.GroupSums[g])
			in.GroupSums[g] = int64(math.Float64bits(cur + f64bits(vals[valIdx])))
			in.GroupCounts[g]++
			res.Count++
		}
	case SinkHashGroupSum, SinkHashGroupMinMaxSumCount:
		if nulls[valIdx] || evalColNull(in.ColNulls[grpCol], wordIdx, bitMask) {
			return
		}
		if p.HasGroupCol2 && evalColNull(in.ColNulls[p.GroupCol2], wordIdx, bitMask) {
			return
		}
		key := in.Cols[grpCol][r]
		var key2 int64
		hCap := uint64(len(in.HashKeys))
		hMask := hCap - 1
		var slot uint64
		if p.HasGroupCol2 {
			key2 = in.Cols[p.GroupCol2][r]
			slot = HashMix64(uint64(key)^HashMix64(uint64(key2))) & hMask
		} else {
			slot = HashMix64(uint64(key)) & hMask
		}
		val := vals[valIdx]
		for range hCap {
			if in.HashCounts[slot] == 0 {
				in.HashKeys[slot], in.HashSums[slot], in.HashCounts[slot] = key, val, 1
				if p.HasGroupCol2 {
					in.HashKeys2[slot] = key2
				}
				if p.Sink == SinkHashGroupMinMaxSumCount {
					in.HashMins[slot], in.HashMaxs[slot] = val, val
				}
				res.HashGroups++
				if int(res.HashTouchedLen) < len(in.HashTouched) {
					in.HashTouched[res.HashTouchedLen] = uint32(slot)
				}
				res.HashTouchedLen++
				res.Count++
				return
			}
			if in.HashKeys[slot] == key && (!p.HasGroupCol2 || in.HashKeys2[slot] == key2) {
				in.HashSums[slot] += val
				if p.Sink == SinkHashGroupMinMaxSumCount {
					in.HashMins[slot] = min(in.HashMins[slot], val)
					in.HashMaxs[slot] = max(in.HashMaxs[slot], val)
				}
				in.HashCounts[slot]++
				res.Count++
				return
			}
			slot = (slot + 1) & hMask
		}
		res.HashOverflow = true
	case SinkMultiAgg:
		for ai, a := range p.Aggs {
			ar := &res.AggResults[ai]
			switch a.Op {
			case AggCount:
				if a.ValueNode < 0 || !nulls[a.ValueNode] {
					ar.Count++
				}
			case AggSumI64:
				if !nulls[a.ValueNode] {
					ar.SumI64 += vals[a.ValueNode]
					ar.Count++
					ar.HasVal = true
				}
			case AggMinI64:
				if !nulls[a.ValueNode] {
					v := vals[a.ValueNode]
					if !ar.HasVal {
						ar.MinI64, ar.HasVal = v, true
					} else if v < ar.MinI64 {
						ar.MinI64 = v
					}
					ar.Count++
				}
			case AggMaxI64:
				if !nulls[a.ValueNode] {
					v := vals[a.ValueNode]
					if !ar.HasVal {
						ar.MaxI64, ar.HasVal = v, true
					} else if v > ar.MaxI64 {
						ar.MaxI64 = v
					}
					ar.Count++
				}
			case AggSumF64:
				if !nulls[a.ValueNode] {
					ar.SumF64 += f64bits(vals[a.ValueNode])
					ar.Count++
					ar.HasVal = true
				}
			case AggMinF64:
				if !nulls[a.ValueNode] {
					v := f64bits(vals[a.ValueNode])
					if !ar.HasVal {
						ar.MinF64, ar.HasVal = v, true
					} else if v < ar.MinF64 {
						ar.MinF64 = v
					}
					ar.Count++
				}
			case AggMaxF64:
				if !nulls[a.ValueNode] {
					v := f64bits(vals[a.ValueNode])
					if !ar.HasVal {
						ar.MaxF64, ar.HasVal = v, true
					} else if v > ar.MaxF64 {
						ar.MaxF64 = v
					}
					ar.Count++
				}
			}
		}
		res.Count++
	case SinkHashGroupMultiAgg:
		if evalColNull(in.ColNulls[grpCol], wordIdx, bitMask) {
			return
		}
		if p.HasGroupCol2 && evalColNull(in.ColNulls[p.GroupCol2], wordIdx, bitMask) {
			return
		}
		key := in.Cols[grpCol][r]
		var key2 int64
		hCap := uint64(len(in.HashKeys))
		hMask := hCap - 1
		var slot uint64
		if p.HasGroupCol2 {
			key2 = in.Cols[p.GroupCol2][r]
			slot = HashMix64(uint64(key)^HashMix64(uint64(key2))) & hMask
		} else {
			slot = HashMix64(uint64(key)) & hMask
		}
		for range hCap {
			if in.HashCounts[slot] == 0 {
				in.HashKeys[slot] = key
				if p.HasGroupCol2 {
					in.HashKeys2[slot] = key2
				}
				in.HashCounts[slot] = 1
				res.HashGroups++
				if int(res.HashTouchedLen) < len(in.HashTouched) {
					in.HashTouched[res.HashTouchedLen] = uint32(slot)
				}
				res.HashTouchedLen++
				applyGroupedMultiAgg(p.Aggs, in, int(slot), int64(in.RowBase+r), vals, nulls)
				res.Count++
				return
			}
			if in.HashKeys[slot] == key && (!p.HasGroupCol2 || in.HashKeys2[slot] == key2) {
				in.HashCounts[slot]++
				applyGroupedMultiAgg(p.Aggs, in, int(slot), int64(in.RowBase+r), vals, nulls)
				res.Count++
				return
			}
			slot = (slot + 1) & hMask
		}
		res.HashOverflow = true
	case SinkGroupMultiAgg:
		if evalColNull(in.ColNulls[grpCol], wordIdx, bitMask) {
			return
		}
		g := in.Cols[grpCol][r]
		if g < 0 || g >= int64(p.MaxGroups) {
			return
		}
		applyGroupedMultiAgg(p.Aggs, in, int(g), int64(in.RowBase+r), vals, nulls)
		res.Count++
	case SinkTopKF64:
		if !nulls[valIdx] && in.TopK > 0 {
			in.topKF64Insert(res, int32(rowBase+uint32(r)), f64bits(vals[valIdx]))
			if int(res.Count) >= in.TopK {
				res.TopKCutoffF64 = in.OutTopKScore[0]
				res.HasTopKCutoff = true
			}
		}
	case SinkTopKI64:
		if !nulls[valIdx] && in.TopK > 0 {
			in.topKI64Insert(res, int64(rowBase+uint32(r)), vals[valIdx])
		}
	case SinkRadixPartition:
		if evalColNull(in.ColNulls[p.GroupCol], wordIdx, bitMask) || nulls[valIdx] || in.RadixBits == 0 {
			break
		}
		gVal := in.Cols[p.GroupCol][r]
		parts := 1 << in.RadixBits
		h := HashMix64(uint64(gVal))
		part := int((h >> in.RadixShift) & uint64(parts-1))
		idx := in.RadixOutCounts[part]
		if idx < len(in.RadixOutKeys[part]) && idx < len(in.RadixOutVals[part]) {
			in.RadixOutKeys[part][idx] = gVal
			in.RadixOutVals[part][idx] = vals[valIdx]
			in.RadixOutCounts[part] = idx + 1
			res.Count++
		} else {
			res.HashOverflow = true
		}
	}
}

func evalStrViewHashProbe(v StringView16, arena []byte, tbl *StrProbeTable) (match, isNull bool) {
	n := len(tbl.Keys)
	if n == 0 {
		return false, false
	}
	h, ok := strViewHash64(v, arena)
	if !ok {
		return false, true
	}
	mask := uint64(n - 1)
	slot := h & mask
	tArenaLen := uint64(len(tbl.Arena))
	for range n {
		if (tbl.Occupied[slot>>6] & (uint64(1) << (slot & 63))) == 0 {
			return false, false
		}
		k := tbl.Keys[slot]
		if k.Len == v.Len && k.Prefix == v.Prefix {
			if v.Len <= StringView16MaxInline {
				if k.Tail == v.Tail {
					return true, false
				}
			} else if k.Tail <= tArenaLen && uint64(k.Len) <= tArenaLen-k.Tail {
				eq := true
				for j := uint64(4); j < uint64(v.Len); j++ {
					if arena[v.Tail+j] != tbl.Arena[k.Tail+j] {
						eq = false
						break
					}
				}
				if eq {
					return true, false
				}
			}
		}
		slot = (slot + 1) & mask
	}
	return false, false
}

func applyGroupedMultiAgg(aggs []AggSpec, in *EvalInput, slot int, rowID int64, vals *[MaxOps]int64, nulls *[MaxOps]bool) {
	for ai, a := range aggs {
		switch a.Op {
		case AggCount:
			if a.ValueNode < 0 || !nulls[a.ValueNode] {
				in.HashAggCounts[ai][slot]++
			}
		case AggSumI64:
			if !nulls[a.ValueNode] {
				in.HashAggVals[ai][slot] += vals[a.ValueNode]
				in.HashAggCounts[ai][slot]++
			}
		case AggMinI64:
			if !nulls[a.ValueNode] {
				v := vals[a.ValueNode]
				if in.HashAggCounts[ai][slot] == 0 || v < in.HashAggVals[ai][slot] {
					in.HashAggVals[ai][slot] = v
				}
				in.HashAggCounts[ai][slot]++
			}
		case AggMaxI64:
			if !nulls[a.ValueNode] {
				v := vals[a.ValueNode]
				if in.HashAggCounts[ai][slot] == 0 || v > in.HashAggVals[ai][slot] {
					in.HashAggVals[ai][slot] = v
				}
				in.HashAggCounts[ai][slot]++
			}
		case AggSumF64:
			if !nulls[a.ValueNode] {
				cur := math.Float64frombits(uint64(in.HashAggVals[ai][slot]))
				if in.HashAggCounts[ai][slot] == 0 {
					cur = 0
				}
				in.HashAggVals[ai][slot] = int64(math.Float64bits(cur + f64bits(vals[a.ValueNode])))
				in.HashAggCounts[ai][slot]++
			}
		case AggMinF64:
			if !nulls[a.ValueNode] {
				v := f64bits(vals[a.ValueNode])
				if in.HashAggCounts[ai][slot] == 0 || v < math.Float64frombits(uint64(in.HashAggVals[ai][slot])) {
					in.HashAggVals[ai][slot] = int64(math.Float64bits(v))
				}
				in.HashAggCounts[ai][slot]++
			}
		case AggMaxF64:
			if !nulls[a.ValueNode] {
				v := f64bits(vals[a.ValueNode])
				if in.HashAggCounts[ai][slot] == 0 || v > math.Float64frombits(uint64(in.HashAggVals[ai][slot])) {
					in.HashAggVals[ai][slot] = int64(math.Float64bits(v))
				}
				in.HashAggCounts[ai][slot]++
			}
		case AggArgMaxI64:
			if !nulls[a.ValueNode] {
				v := vals[a.ValueNode]
				if in.HashAggCounts[ai][slot] == 0 || v > in.HashAggVals[ai][slot] || (v == in.HashAggVals[ai][slot] && rowID < in.HashAggArgRows[ai][slot]) {
					in.HashAggVals[ai][slot] = v
					in.HashAggArgRows[ai][slot] = rowID
				}
				in.HashAggCounts[ai][slot]++
			}
		case AggArgMinI64:
			if !nulls[a.ValueNode] {
				v := vals[a.ValueNode]
				if in.HashAggCounts[ai][slot] == 0 || v < in.HashAggVals[ai][slot] || (v == in.HashAggVals[ai][slot] && rowID < in.HashAggArgRows[ai][slot]) {
					in.HashAggVals[ai][slot] = v
					in.HashAggArgRows[ai][slot] = rowID
				}
				in.HashAggCounts[ai][slot]++
			}
		}
	}
}
