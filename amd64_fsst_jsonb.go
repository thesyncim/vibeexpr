package exprjit

// MaxFSSTDirectLen caps the unrolled compressed pattern length emitted by
// EmitAMD64FSSTMatch. Longer patterns fall back to EvalFSSTMatchFast.
const MaxFSSTDirectLen = 64

// EmitAMD64FSSTMatch compiles a verified AMD64 kernel for direct
// compressed-byte FSST exact (prefix==false) or prefix (prefix==true) matching.
//
// Precondition: either pat.Literal is empty, or pat.Direct is true with
// 1 <= len(pat.Compressed) <= MaxFSSTDirectLen. When pat.Direct is false or
// the pattern exceeds MaxFSSTDirectLen, ErrUnsupported is returned so callers
// use the streaming symbol decoder (EvalFSSTMatchFast).
//
// batchArgs ABI:
//   - RowCount:          number of rows
//   - CompressedCols[0]: contiguous FSST compressed byte buffer (col.Data)
//   - Cols[0]:           per-row start offsets ([]int64, len RowCount)
//   - Cols[1]:           per-row end offsets ([]int64, len RowCount)
//   - ColNulls[0]:       optional LSB-first NULL bitmap over rows
//   - Params[0]:         int64(len(col.Data)) bounds guard for start/end
//   - OutBitmask:        optional pre-zeroed LSB-first output match bitmap
//   - OutCount:          incremented by 1 for each matching row
func EmitAMD64FSSTMatch(pat FSSTPattern, prefix bool) ([]byte, error) {
	if len(pat.Literal) > 0 && (!pat.Direct || len(pat.Compressed) == 0 || len(pat.Compressed) > MaxFSSTDirectLen) {
		return nil, ErrUnsupported
	}

	var a x64Asm
	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI)

	loopHead := len(a.b)
	skipNull := a.emitRowNullSkip(0)

	// Load row [start, end) and reject malformed bounds (start < 0 || end < start || end > dataLen).
	a.loadDisp32(x64R9, x64RDI, offCols)
	a.loadIdx8(x64R10, x64R9, x64RSI) // R10 = start
	a.loadDisp32(x64R9, x64RDI, offCols+8)
	a.loadIdx8(x64R11, x64R9, x64RSI) // R11 = end

	a.testRR(x64R10, x64R10)
	badStart := a.jccRel32(x64CondL)
	a.cmpRR(x64R11, x64R10)
	badSpan := a.jccRel32(x64CondL)
	a.loadDisp32(x64RDX, x64RDI, offParams)
	a.cmpRR(x64R11, x64RDX)
	badEnd := a.jccRel32(x64CondG)

	// Compute compressed slice length in R11.
	a.subRR(x64R11, x64R10)

	var mismatches []int
	if len(pat.Literal) == 0 {
		if !prefix {
			a.testRR(x64R11, x64R11)
			mismatches = append(mismatches, a.jccRel32(x64CondNE))
		}
	} else {
		a.movImm64(x64RAX, int64(len(pat.Compressed)))
		a.cmpRR(x64R11, x64RAX)
		if prefix {
			mismatches = append(mismatches, a.jccRel32(x64CondL))
		} else {
			mismatches = append(mismatches, a.jccRel32(x64CondNE))
		}
		a.loadDisp32(x64R9, x64RDI, offCompressedCols)
		for k, want := range pat.Compressed {
			a.loadZXByteIdx(x64RAX, x64R9, x64R10)
			a.movImm64(x64RDX, int64(want))
			a.cmpRR(x64RAX, x64RDX)
			mismatches = append(mismatches, a.jccRel32(x64CondNE))
			if k+1 < len(pat.Compressed) {
				a.addImm1(x64R10)
			}
		}
	}

	a.emitSetBitmaskBitIfPresent()
	a.emitIncOutCount()

	nextRow := len(a.b)
	for _, j := range []int{skipNull, badStart, badSpan, badEnd} {
		if j >= 0 {
			a.patchRel32(j, nextRow)
		}
	}
	for _, j := range mismatches {
		a.patchRel32(j, nextRow)
	}

	// Exact verifier-recognized 1x loop advance.
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)

	a.patchRel32(earlyRet, len(a.b))
	a.emit(0xC3)
	return a.finalize(VerifyAMD64Code, "amd64-fsst-match")
}

// emitRowNullSkip emits a NULL check against ColNulls[col] for row RSI,
// returning the rel32 jump position that skips the current row when NULL.
func (a *x64Asm) emitRowNullSkip(col uint32) int {
	a.loadDisp32(x64R9, x64RDI, offColNulls+col*8)
	a.testRR(x64R9, x64R9)
	noNullPtr := a.jccRel32(x64CondE)
	a.movRR(x64RCX, x64RSI)
	a.shrImm(x64RCX, 6)
	a.loadIdx8(x64RAX, x64R9, x64RCX)
	a.movRR(x64RCX, x64RSI)
	a.shrCL(x64RAX)
	a.movImm64(x64RDX, 1)
	a.andRR(x64RAX, x64RDX)
	a.testRR(x64RAX, x64RAX)
	skipNull := a.jccRel32(x64CondNE)
	a.patchRel32(noNullPtr, len(a.b))
	return skipNull
}

// emitSetBitmaskBitIfPresent sets bit RSI in OutBitmask when OutBitmaskPtr != 0.
func (a *x64Asm) emitSetBitmaskBitIfPresent() {
	a.loadDisp32(x64R9, x64RDI, offOutBitmaskPtr)
	a.testRR(x64R9, x64R9)
	skip := a.jccRel32(x64CondE)
	a.movRR(x64RCX, x64RSI)
	a.shrImm(x64RCX, 6)
	a.loadIdx8(x64RAX, x64R9, x64RCX)
	a.movImm64(x64RDX, 1)
	a.movRR(x64RCX, x64RSI)
	a.shlCL(x64RDX)
	a.orRR(x64RAX, x64RDX)
	a.movRR(x64RCX, x64RSI)
	a.shrImm(x64RCX, 6)
	a.storeIdx8(x64R9, x64RCX, x64RAX)
	a.patchRel32(skip, len(a.b))
}

// EvalFSSTMatchFast is a zero-allocation wrapper matching evalFSSTMatch
// bit-for-bit across direct matches, escapes, empty literals, and bounds errors.
func EvalFSSTMatchFast(col FSSTCol, pat FSSTPattern, row int, prefix bool) bool {
	return evalFSSTMatch(col, pat, row, prefix)
}

// EvalFSSTBatch evaluates pat over all rows in col (honoring optional nulls),
// writing matching bits into outMask when non-nil and returning the match count.
// Allocates zero heap bytes.
func EvalFSSTBatch(col FSSTCol, pat FSSTPattern, prefix bool, nulls, outMask []uint64) uint64 {
	if len(col.Offsets) < 2 {
		return 0
	}
	rows := len(col.Offsets) - 1
	nWords := (rows + 63) >> 6
	if len(outMask) >= nWords {
		clear(outMask[:nWords])
	}
	var total uint64
	for r := range rows {
		if len(nulls) > 0 && evalColNull(nulls, r>>6, uint64(1)<<uint(r&63)) {
			continue
		}
		if evalFSSTMatch(col, pat, r, prefix) {
			if len(outMask) >= nWords {
				outMask[r>>6] |= uint64(1) << uint(r&63)
			}
			total++
		}
	}
	return total
}

// EvalJSONBGetI64Fast is a zero-allocation wrapper matching evalJSONBGetI64
// bit-for-bit.
func EvalJSONBGetI64Fast(col JSONBCol, row int, key []byte) (int64, bool) {
	return evalJSONBGetI64(col, row, key)
}

// EvalJSONBGetF64Fast is a zero-allocation wrapper matching evalJSONBGetF64
// bit-for-bit.
func EvalJSONBGetF64Fast(col JSONBCol, row int, key []byte) (float64, bool) {
	return evalJSONBGetF64(col, row, key)
}

// EvalJSONBHasKeyFast is a zero-allocation wrapper matching evalJSONBHasKey bit-for-bit.
func EvalJSONBHasKeyFast(col JSONBCol, row int, key []byte) bool {
	return evalJSONBHasKey(col, row, key)
}

// EvalJSONBTypeOfFast is a zero-allocation wrapper matching evalJSONBTypeOf bit-for-bit.
func EvalJSONBTypeOfFast(col JSONBCol, row int, key []byte) int64 {
	return evalJSONBTypeOf(col, row, key)
}

// EvalJSONBGetBoolFast is a zero-allocation wrapper matching evalJSONBGetBool bit-for-bit.
func EvalJSONBGetBoolFast(col JSONBCol, row int, key []byte) (int64, bool) {
	return evalJSONBGetBool(col, row, key)
}

// EvalJSONBStrEqFast is a zero-allocation wrapper matching evalJSONBStrEq bit-for-bit.
func EvalJSONBStrEqFast(col JSONBCol, row int, key, target []byte) (bool, bool) {
	return evalJSONBStrEq(col, row, key, target)
}

// EvalJSONBStrPrefixFast is a zero-allocation wrapper matching evalJSONBStrPrefix bit-for-bit.
func EvalJSONBStrPrefixFast(col JSONBCol, row int, key, target []byte) (bool, bool) {
	return evalJSONBStrPrefix(col, row, key, target)
}
