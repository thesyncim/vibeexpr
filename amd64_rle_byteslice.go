package exprjit

import "math"

// ByteSliceRangeBoundsI64 converts signed inclusive int64 bounds into the
// order-preserving unsigned keys stored by EncodeByteSliceInt64.
func ByteSliceRangeBoundsI64(lo, hi int64) (uint64, uint64) {
	const signBit = uint64(1) << 63
	return uint64(lo) ^ signBit, uint64(hi) ^ signBit
}

// EmitAMD64ByteSliceRange compiles a verified AMD64 MSB-first early-exit range
// filter matching EvalByteSliceRange bit-for-bit for lo <= col <= hi (honoring
// loIncl/hiIncl inclusivity).
//
// After folding any shared MSB prefix planes (exact-match reject on the first
// mismatching byte), the first diverging plane splits into two mutually
// exclusive straight-line chains (eqLo and eqHi), exiting immediately on the
// earliest byte plane that decides accept or reject.
//
// batchArgs ABI:
//   - RowCount:             number of rows (col.NumRows)
//   - CompressedCols[0..7]: byte planes (0 = LSB, 7 = MSB)
//   - OutBitmask:           optional pre-zeroed LSB-first output match bitmap
//   - OutCount:             incremented by 1 for each matching row
func EmitAMD64ByteSliceRange(lo, hi uint64, loIncl, hiIncl bool) ([]byte, error) {
	if !loIncl {
		if lo == math.MaxUint64 {
			return emitAMD64AlwaysEmpty(), nil
		}
		lo++
	}
	if !hiIncl {
		if hi == 0 {
			return emitAMD64AlwaysEmpty(), nil
		}
		hi--
	}
	if lo > hi {
		return emitAMD64AlwaysEmpty(), nil
	}

	var loB, hiB [ByteSlicePlanes]byte
	for p := range ByteSlicePlanes {
		loB[p] = byte(lo >> uint(p*8))
		hiB[p] = byte(hi >> uint(p*8))
	}

	var a x64Asm
	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI)

	loopHead := len(a.b)
	var rejects, accepts []int

	// Full uint64 range accepts every row without reading any plane.
	if lo == 0 && hi == math.MaxUint64 {
		a.emitSetBitmaskBitIfPresent()
		a.emitIncOutCount()
		a.addImm1(x64RSI)
		a.cmpRR(x64RSI, x64R8)
		back := a.jccRel32(x64CondL)
		a.patchRel32(back, loopHead)
		a.patchRel32(earlyRet, len(a.b))
		a.emit(0xC3)
		return a.finalize(VerifyAMD64Code, "amd64-byteslice-all")
	}

	// Step 1: shared MSB prefix where loB[p] == hiB[p].
	divPlane := -1
	for p := ByteSlicePlanes - 1; p >= 0; p-- {
		a.loadDisp32(x64R9, x64RDI, uint32(offCompressedCols+p*8))
		a.loadZXByteIdx(x64RAX, x64R9, x64RSI)
		if loB[p] == hiB[p] {
			a.movImm64(x64RDX, int64(loB[p]))
			a.cmpRR(x64RAX, x64RDX)
			rejects = append(rejects, a.jccRel32(x64CondNE))
			continue
		}
		divPlane = p
		break
	}

	// Step 2: first diverging plane (loB[divPlane] < hiB[divPlane]).
	if divPlane >= 0 {
		lb := int64(loB[divPlane])
		hb := int64(hiB[divPlane])
		a.movImm64(x64RDX, lb)
		a.cmpRR(x64RAX, x64RDX)
		rejects = append(rejects, a.jccRel32(x64CondL))
		eqLoJmp := a.jccRel32(x64CondE)

		a.movImm64(x64RDX, hb)
		a.cmpRR(x64RAX, x64RDX)
		rejects = append(rejects, a.jccRel32(x64CondG))
		// Strictly between lb and hb: early-exit accept without reading lower planes.
		accepts = append(accepts, a.jccRel32(x64CondL))

		// eqHi chain (b == hiB[divPlane]): check remaining planes against hiB.
		rejects, accepts = a.emitByteSliceBoundChain(divPlane-1, hiB, true, rejects, accepts)
		accepts = append(accepts, a.jmpRel32())

		// eqLo chain (b == loB[divPlane]): check remaining planes against loB.
		a.patchRel32(eqLoJmp, len(a.b))
		rejects, accepts = a.emitByteSliceBoundChain(divPlane-1, loB, false, rejects, accepts)
	}

	matchPos := len(a.b)
	for _, j := range accepts {
		a.patchRel32(j, matchPos)
	}
	a.emitSetBitmaskBitIfPresent()
	a.emitIncOutCount()

	nextRow := len(a.b)
	for _, j := range rejects {
		a.patchRel32(j, nextRow)
	}

	// Exact verifier-recognized 1x loop advance.
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)

	a.patchRel32(earlyRet, len(a.b))
	a.emit(0xC3)
	return a.finalize(VerifyAMD64Code, "amd64-byteslice-range")
}

// emitByteSliceBoundChain checks planes [startPlane..0] against a single bound.
// When isUpper is true, bytes > bound reject and bytes < bound accept early.
// When isUpper is false, bytes < bound reject and bytes > bound accept early.
func (a *x64Asm) emitByteSliceBoundChain(startPlane int, bound [ByteSlicePlanes]byte, isUpper bool, rejects, accepts []int) ([]int, []int) {
	for p := startPlane; p >= 0; p-- {
		a.loadDisp32(x64R9, x64RDI, uint32(offCompressedCols+p*8))
		a.loadZXByteIdx(x64RAX, x64R9, x64RSI)
		bv := bound[p]
		if isUpper {
			if bv == 255 {
				a.movImm64(x64RDX, 255)
				a.cmpRR(x64RAX, x64RDX)
				accepts = append(accepts, a.jccRel32(x64CondL))
			} else {
				a.movImm64(x64RDX, int64(bv))
				a.cmpRR(x64RAX, x64RDX)
				rejects = append(rejects, a.jccRel32(x64CondG))
				accepts = append(accepts, a.jccRel32(x64CondL))
			}
		} else {
			if bv == 0 {
				a.testRR(x64RAX, x64RAX)
				accepts = append(accepts, a.jccRel32(x64CondNE))
			} else {
				a.movImm64(x64RDX, int64(bv))
				a.cmpRR(x64RAX, x64RDX)
				rejects = append(rejects, a.jccRel32(x64CondL))
				accepts = append(accepts, a.jccRel32(x64CondG))
			}
		}
	}
	return rejects, accepts
}

func emitAMD64AlwaysEmpty() []byte {
	var a x64Asm
	a.xorRR(x64RAX, x64RAX)
	a.storeDisp32(x64RDI, x64RAX, offOutCount)
	a.emit(0xC3)
	code, _ := a.finalize(VerifyAMD64Code, "amd64-byteslice-empty")
	return code
}

// EmitAMD64RLEAgg compiles a verified AMD64 run-multiplicity aggregation kernel
// matching EvalRLEAgg bit-for-bit across COUNT, SUM (wrapping int64), MIN, MAX,
// HasMin, and exact signed overflow detection for both val*valid and sum+prod.
//
// batchArgs ABI:
//   - RowCount:     number of RLE runs
//   - Cols[0]:      run values ([]int64, len RowCount)
//   - Cols[1]:      valid row counts per run ([]int64, len RowCount)
//   - OutCount:     accumulated valid row count
//   - OutSum:       accumulated wrapping int64 sum
//   - OutMin/Max:   extremes of val across non-empty runs
//   - HasMin:       set to 1 once at least one non-empty run is seen
//   - HashOverflow: set to 1 if any signed multiply or add overflow occurs
func EmitAMD64RLEAgg() ([]byte, error) {
	var a x64Asm
	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI)

	loopHead := len(a.b)
	// Load valid count first; skip empty runs without touching min/max/sum/overflow.
	a.loadDisp32(x64R9, x64RDI, offCols+8)
	a.loadIdx8(x64R11, x64R9, x64RSI) // R11 = valid (preserved across emitUpdateMinMaxFromRAX)
	a.testRR(x64R11, x64R11)
	skipEmpty := a.jccRel32(x64CondE)

	a.loadDisp32(x64R9, x64RDI, offCols)
	a.loadIdx8(x64R10, x64R9, x64RSI) // R10 = val

	// res.Count += valid
	a.loadDisp32(x64RAX, x64RDI, offOutCount)
	a.addRR(x64RAX, x64R11)
	a.storeDisp32(x64RDI, x64RAX, offOutCount)

	// Update Min / Max / HasMin from val in R10 (clobbers RAX, RCX).
	a.movRR(x64RAX, x64R10)
	a.emitUpdateMinMaxFromRAX()

	// Exact signed-by-unsigned 128-bit product val * valid:
	// IMUL gives RDX:RAX = signed(val) * signed(valid).
	// When valid's sign bit is set (valid >= 2^63), add val to RDX to match
	// bits.Mul64(uint64(val), valid) - (val < 0 ? valid : 0).
	a.movRR(x64RAX, x64R10)
	a.imul1R(x64R11)
	a.testRR(x64R11, x64R11)
	noCorr := a.jccRel32(x64CondGE)
	a.addRR(x64RDX, x64R10)
	a.patchRel32(noCorr, len(a.b))

	// Product overflows int64 iff hi != signExtend(lo).
	a.movRR(x64RCX, x64RAX)
	a.sarImm(x64RCX, 63)
	a.cmpRR(x64RDX, x64RCX)
	noMulOvf := a.jccRel32(x64CondE)
	a.movImm64(x64RCX, 1)
	a.storeDisp32(x64RDI, x64RCX, offHashOverflow)
	a.patchRel32(noMulOvf, len(a.b))

	// next := res.Sum + prod; overflow iff ((sum^prod)>=0) && ((sum^next)<0).
	a.loadDisp32(x64R11, x64RDI, offOutSum)
	a.movRR(x64RCX, x64R11)
	a.addRR(x64RCX, x64RAX)
	a.storeDisp32(x64RDI, x64RCX, offOutSum)

	a.movRR(x64RDX, x64R11)
	a.xorRR(x64RDX, x64RAX)
	a.testRR(x64RDX, x64RDX)
	noAddOvfA := a.jccRel32(x64CondL)
	a.movRR(x64RDX, x64R11)
	a.xorRR(x64RDX, x64RCX)
	a.testRR(x64RDX, x64RDX)
	noAddOvfB := a.jccRel32(x64CondGE)
	a.movImm64(x64RDX, 1)
	a.storeDisp32(x64RDI, x64RDX, offHashOverflow)

	nextRow := len(a.b)
	a.patchRel32(skipEmpty, nextRow)
	a.patchRel32(noAddOvfA, nextRow)
	a.patchRel32(noAddOvfB, nextRow)

	// Exact verifier-recognized 1x loop advance.
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)

	a.patchRel32(earlyRet, len(a.b))
	a.emit(0xC3)
	return a.finalize(VerifyAMD64Code, "amd64-rle-agg")
}

// PackRLEValidLens validates col and writes the per-run non-null counts into
// dst (reusing dst when len(dst) >= len(col.Values)).
func PackRLEValidLens(col RLECol, nulls []uint64, dst []int64) ([]int64, error) {
	if err := col.Validate(); err != nil {
		return nil, err
	}
	n := len(col.Values)
	if len(dst) < n {
		dst = make([]int64, n)
	} else {
		dst = dst[:n]
	}
	if len(nulls) == 0 {
		for i, rl := range col.RunLens {
			dst[i] = int64(rl)
		}
		return dst, nil
	}
	rowBase := 0
	for i, rl := range col.RunLens {
		nrl := int(rl)
		dst[i] = int64(countValidBits(nulls, rowBase, nrl))
		rowBase += nrl
	}
	return dst, nil
}

// emitRadixHash transforms dst in-place to (HashMix64(dst) >> shift) & mask,
// clobbering tmp. Matches Go shift semantics for shift >= 64 (returns 0).
func (a *x64Asm) emitRadixHash(dst, tmp uint8, shift uint8, mask uint64) {
	a.emitSplitMix64(dst, tmp)
	if shift >= 64 {
		a.xorRR(dst, dst)
		return
	}
	if shift > 0 {
		a.shrImm(dst, shift)
	}
	a.movImm64(tmp, int64(mask))
	a.andRR(dst, tmp)
}

// EmitAMD64RadixHash compiles a verified AMD64 kernel computing
// (HashMix64(uint64(key)) >> shift) & mask for each key in Cols[0].
//
// batchArgs ABI:
//   - RowCount: number of keys
//   - Cols[0]:  input keys ([]int64, len RowCount)
//   - OutI64:   output partition indices ([]int64, len RowCount)
//   - OutCount: incremented by 1 per processed key
func EmitAMD64RadixHash(shift uint8, mask uint64) ([]byte, error) {
	var a x64Asm
	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI)

	loopHead := len(a.b)
	a.loadDisp32(x64R9, x64RDI, offCols)
	a.loadIdx8(x64RAX, x64R9, x64RSI)
	a.emitRadixHash(x64RAX, x64RCX, shift, mask)
	a.loadDisp32(x64R9, x64RDI, offOutI64Ptr)
	a.testRR(x64R9, x64R9)
	skipStore := a.jccRel32(x64CondE)
	a.storeIdx8(x64R9, x64RSI, x64RAX)
	a.patchRel32(skipStore, len(a.b))
	a.emitIncOutCount()

	// Exact verifier-recognized 1x loop advance.
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)

	a.patchRel32(earlyRet, len(a.b))
	a.emit(0xC3)
	return a.finalize(VerifyAMD64Code, "amd64-radix-hash")
}
