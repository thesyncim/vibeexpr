package exprjit

import "fmt"

// ARM64 StringView16 extra encodings (reusing a64Asm helpers from arm64_emit.go / arm64_nonull.go).
func (a *a64Asm) ldrWOff(rt, rn, byteOff uint32) {
	imm := a.checkScaledOff("ldrWOff", byteOff, 2)
	a.emit(0xB9400000 | (imm << 10) | ((rn & 31) << 5) | (rt & 31))
}

// swarLower64 folds ASCII 'A'..'Z' bytes to 'a'..'z' in src -> dst using
// tmpA and tmpB as scratch. Requires dst != src (and distinct from tmpA/tmpB).
// Non-ASCII bytes (0x80..0xFF) and all other bytes are untouched.
func (a *a64Asm) swarLower64(dst, src, tmpA, tmpB uint32) {
	if dst == src {
		a.setErr(fmt.Errorf("%w: swarLower64 requires dst != src", ErrVerifyRejected))
		return
	}
	// tmpA = src & 0x7F7F...
	a.loadImm64(tmpB, 0x7F7F7F7F7F7F7F7F)
	a.and(tmpA, src, tmpB)
	// dst = (src & 0x7F...) + 0x3F... -> bit 7 set iff (b&0x7F) >= 'A'
	a.loadImm64(tmpB, 0x3F3F3F3F3F3F3F3F)
	a.add(dst, tmpA, tmpB)
	// tmpA = (src & 0x7F...) + 0x25... -> bit 7 set iff (b&0x7F) >= '['
	a.loadImm64(tmpB, 0x2525252525252525)
	a.add(tmpA, tmpA, tmpB)
	// tmpA = ^t2
	a.movN(tmpB, 0, 0)
	a.eor(tmpA, tmpA, tmpB)
	// dst = t1 & ^t2
	a.and(dst, dst, tmpA)
	// tmpA = ^src
	a.eor(tmpA, src, tmpB)
	// dst = t1 & ^t2 & ^src & 0x8080...
	a.and(dst, dst, tmpA)
	a.loadImm64(tmpB, -9187201950435737472) // 0x8080808080808080
	a.and(dst, dst, tmpB)
	// dst = src | (isUpper >> 2)
	a.lsrImm(dst, dst, 2)
	a.orr(dst, src, dst)
}

// asciiLowerByteARM64 folds ASCII 'A'..'Z' in reg in place using tmp as scratch.
func (a *a64Asm) asciiLowerByte(reg, tmp uint32) {
	a.subImm(tmp, reg, 0x41)
	a.cmpImm(tmp, 26)
	a.movZ(tmp, 0x20, 0)
	a.orr(tmp, reg, tmp)
	a.csel(reg, tmp, reg, a64CondCC)
}

// emitInlineContainsARM64 emits a zero-loop, zero-memory inline substring check
// for StringView16 rows with rLen <= 12 and 0 < rTgtLen <= rLen.
// Preserves rOutCnt, a64Args, a64Row, a64Count. Clobbers rLen, rPrefix, rTail,
// rMatch, rTmp, plus caller-saved temps t1..t4. Leaves match (0/1) in rMatch.
// Note: rMatch/miss jumps are patched internally.
func (a *a64Asm) emitInlineContainsARM64(rLen, rPrefix, rTail, rTgtLen, rTgtPfx, rTgtTil, rMatch, rTmp, t1, t2, t3, t4 uint32, ci bool) {
	// maxStart = rLen - rTgtLen -> stored in t4 (wait: use rLen after packing hayLo/hayHi!).
	// Pack 96-bit BE haystack into (rPrefix=hayLo, rTail=hayHi).
	a.lslImm(rMatch, rPrefix, 32)
	a.lsrImm(rTmp, rTail, 32)
	a.orr(rPrefix, rMatch, rTmp) // hayLo = bytes 0..7 BE
	a.lslImm(rTail, rTail, 32)   // hayHi = bytes 8..11 BE in high 32 bits

	// Pack 96-bit BE needle into (t1=tgtLo, t2=tgtHi).
	a.lslImm(rMatch, rTgtPfx, 32)
	a.lsrImm(rTmp, rTgtTil, 32)
	a.orr(t1, rMatch, rTmp) // tgtLo = bytes 0..7 BE
	a.lslImm(t2, rTgtTil, 32)

	if ci {
		a.swarLower64(t3, rPrefix, rMatch, rTmp)
		a.orr(rPrefix, t3, t3)
		a.swarLower64(t3, rTail, rMatch, rTmp)
		a.orr(rTail, t3, t3)
		a.swarLower64(t3, t1, rMatch, rTmp)
		a.orr(t1, t3, t3)
		a.swarLower64(t3, t2, rMatch, rTmp)
		a.orr(t2, t3, t3)
	}

	// Build maskLo in t3 for min(rTgtLen, 8) bytes; maskHi in t4 for max(0, rTgtLen-8) bytes.
	a.cmpImm(rTgtLen, 8)
	maskLoFull := a.pos()
	a.bCond(a64CondHS, 0)
	// rTgtLen < 8: maskLo = ^0 << (64 - rTgtLen*8), maskHi = 0
	a.lslImm(rMatch, rTgtLen, 3)
	a.movZ(rTmp, 64, 0)
	a.sub(rMatch, rTmp, rMatch)
	a.movN(rTmp, 0, 0)
	a.lslv(t3, rTmp, rMatch)
	a.movZ(t4, 0, 0)
	maskDone := a.pos()
	a.b(0)

	// rTgtLen >= 8 (and <= 12): maskLo = ^0, maskHi = (rTgtLen==8 ? 0 : ^0 << (64 - (rTgtLen-8)*8))
	a.patchBCond(maskLoFull, a64CondHS, a.pos())
	a.movN(t3, 0, 0)
	a.movZ(t4, 0, 0)
	maskHiZero := a.pos()
	a.bCond(a64CondEQ, 0)
	a.subImm(rMatch, rTgtLen, 8)
	a.lslImm(rMatch, rMatch, 3)
	a.movZ(rTmp, 64, 0)
	a.sub(rMatch, rTmp, rMatch)
	a.movN(rTmp, 0, 0)
	a.lslv(t4, rTmp, rMatch)
	a.patchBCond(maskHiZero, a64CondEQ, a.pos())
	a.patchB(maskDone, a.pos())

	// maxStart = rLen - rTgtLen (keep in rLen).
	a.sub(rLen, rLen, rTgtLen)

	var hits []int
	var misses []int
	for pos := uint32(0); pos <= 11; pos++ {
		if pos > 0 {
			a.cmpImm(rLen, pos)
			misses = append(misses, a.pos())
			a.bCond(a64CondCC, 0)
		}
		switch {
		case pos == 0:
			a.and(rMatch, rPrefix, t3)
			a.cmp(rMatch, t1)
			noLo := a.pos()
			a.bCond(a64CondNE, 0)
			a.and(rMatch, rTail, t4)
			a.cmp(rMatch, t2)
			hits = append(hits, a.pos())
			a.bCond(a64CondEQ, 0)
			a.patchBCond(noLo, a64CondNE, a.pos())
		case pos < 8:
			sh := pos * 8
			a.lslImm(rMatch, rPrefix, sh)
			a.lsrImm(rTmp, rTail, 64-sh)
			a.orr(rMatch, rMatch, rTmp)
			a.and(rMatch, rMatch, t3)
			a.cmp(rMatch, t1)
			noLo := a.pos()
			a.bCond(a64CondNE, 0)
			a.lslImm(rMatch, rTail, sh)
			a.and(rMatch, rMatch, t4)
			a.cmp(rMatch, t2)
			hits = append(hits, a.pos())
			a.bCond(a64CondEQ, 0)
			a.patchBCond(noLo, a64CondNE, a.pos())
		case pos == 8:
			a.and(rMatch, rTail, t3)
			a.cmp(rMatch, t1)
			noLo := a.pos()
			a.bCond(a64CondNE, 0)
			a.cmpImm(t2, 0)
			hits = append(hits, a.pos())
			a.bCond(a64CondEQ, 0)
			a.patchBCond(noLo, a64CondNE, a.pos())
		default: // 9..11
			a.lslImm(rMatch, rTail, (pos-8)*8)
			a.and(rMatch, rMatch, t3)
			a.cmp(rMatch, t1)
			noLo := a.pos()
			a.bCond(a64CondNE, 0)
			a.cmpImm(t2, 0)
			hits = append(hits, a.pos())
			a.bCond(a64CondEQ, 0)
			a.patchBCond(noLo, a64CondNE, a.pos())
		}
	}

	missPos := a.pos()
	for _, b := range misses {
		a.patchBCond(b, a64CondCC, missPos)
	}
	a.movZ(rMatch, 0, 0)
	endPos := a.pos()
	a.b(0)

	hitPos := a.pos()
	for _, b := range hits {
		a.patchBCond(b, a64CondEQ, hitPos)
	}
	a.movZ(rMatch, 1, 0)
	a.patchB(endPos, a.pos())
}

// EmitARM64StrView16 compiles a native StringView16 predicate into verified
// ARM64 machine code using only caller-saved X0..X15 (X0 read-only argsPtr).
//   - Strings with Len <= 12 execute strictly inline with zero arena access.
//   - StrOpPrefix with TargetLen <= 4 executes with zero arena/tail access.
//   - Arena reads occur ONLY on Len > 12 prefix ties and are strictly
//     bounds-checked (overflow-safe) before dereference, setting OOBFlag=1
//     and returning cleanly on violation.
//   - SinkCount, SinkFilterIndices, and SinkFilterBitmask are branchless.
func EmitARM64StrView16(q StrView16Query) ([]uint32, []byte, error) {
	if err := ValidateStrView16Query(q); err != nil {
		return nil, nil, err
	}

	const (
		rLen    uint32 = 3
		rPrefix uint32 = 4
		rTail   uint32 = 5
		rCol    uint32 = 6
		rArena  uint32 = 7
		rArLen  uint32 = 8
		rTgtPtr uint32 = 9
		rTgtLen uint32 = 10
		rTgtPfx uint32 = 11
		rTgtTil uint32 = 12
		rOutCnt uint32 = 13
		rMatch  uint32 = 14
		rTmp    uint32 = 15
	)

	var a a64Asm

	// Prologue: load args; early return on RowCount == 0.
	a.ldrOff(a64Count, a64Args, offStr16RowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)

	a.ldrOff(rCol, a64Args, offStr16ColPtr)
	a.ldrOff(rArena, a64Args, offStr16ArenaPtr)
	a.ldrOff(rArLen, a64Args, offStr16ArenaLen)
	a.ldrOff(rTgtPtr, a64Args, offStr16TargetPtr)
	a.ldrOff(rTgtLen, a64Args, offStr16TargetLen)
	a.ldrOff(rTgtPfx, a64Args, offStr16TargetPrefix)
	a.ldrOff(rTgtTil, a64Args, offStr16TargetTail)
	a.ldrOff(rOutCnt, a64Args, offStr16OutCount)
	a.movZ(a64Row, 0, 0)

	outerHead := a.pos()

	// Optional NULL bitmap check.
	var skipNull = -1
	if q.Op == StrOpIsNull || q.Op == StrOpIsNotNull {
		a.ldrOff(rMatch, a64Args, offStr16HasNull)
		afterNull := a.pos()
		a.cbz(rMatch, 0)
		a.ldrOff(rTmp, a64Args, offStr16NullsPtr)
		a.lsrImm(rLen, a64Row, 6)
		a.ldrIdx8(rPrefix, rTmp, rLen)
		a.lsrv(rPrefix, rPrefix, a64Row)
		a.movZ(rTail, 1, 0)
		a.and(rMatch, rPrefix, rTail)
		if q.Op == StrOpIsNotNull {
			a.eor(rMatch, rMatch, rTail)
		}
		doneNull := a.pos()
		a.b(0)
		a.patchCBZ(afterNull, rMatch, a.pos())
		if q.Op == StrOpIsNull {
			a.movZ(rMatch, 0, 0)
		} else {
			a.movZ(rMatch, 1, 0)
		}
		a.patchB(doneNull, a.pos())
	} else {
		a.ldrOff(rMatch, a64Args, offStr16HasNull)
		afterNull := a.pos()
		a.cbz(rMatch, 0)
		a.ldrOff(rTmp, a64Args, offStr16NullsPtr)
		a.lsrImm(rLen, a64Row, 6)
		a.ldrIdx8(rPrefix, rTmp, rLen)
		a.lsrv(rPrefix, rPrefix, a64Row)
		a.movZ(rTail, 1, 0)
		a.and(rPrefix, rPrefix, rTail)
		skipNull = a.pos()
		a.cbnz(rPrefix, 0)
		a.patchCBZ(afterNull, rMatch, a.pos())

		// Load StringView16 descriptor at col[row]: 16 bytes per row.
		a.lslImm(rMatch, a64Row, 4)
		a.add(rTmp, rCol, rMatch)
		a.ldrWOff(rLen, rTmp, 0)
		a.ldrWOff(rPrefix, rTmp, 4)
		a.ldrOff(rTail, rTmp, 8)
	}

	var oobBranches []int
	var toSink []int

	switch q.Op {
	case StrOpEq, StrOpNe:
		a.cmp(rLen, rTgtLen)
		neLen := a.pos()
		a.bCond(a64CondNE, 0)

		a.cmp(rPrefix, rTgtPfx)
		nePfx := a.pos()
		a.bCond(a64CondNE, 0)

		a.cmpImm(rTgtLen, 4)
		isEq4 := a.pos()
		a.bCond(a64CondLS, 0)

		a.cmpImm(rTgtLen, StringView16MaxInline)
		goArena := a.pos()
		a.bCond(a64CondHI, 0)

		// Inline tail compare (5 <= targetLen == rowLen <= 12).
		a.cmp(rTail, rTgtTil)
		if q.Op == StrOpEq {
			a.cset(rMatch, a64CondEQ)
		} else {
			a.cset(rMatch, a64CondNE)
		}
		toSink = append(toSink, a.pos())
		a.b(0)

		// Arena compare (rowLen == targetLen > 12), strictly bounds-checked.
		a.patchBCond(goArena, a64CondHI, a.pos())
		a.cmp(rTail, rArLen)
		oobBranches = append(oobBranches, a.pos())
		a.bCond(a64CondHI, 0)
		a.sub(rMatch, rArLen, rTail)
		a.cmp(rLen, rMatch)
		oobBranches = append(oobBranches, a.pos())
		a.bCond(a64CondHI, 0)

		a.add(rTail, rArena, rTail)
		a.movZ(rTmp, 4, 0)
		innerHead := a.pos()
		a.ldrBIdx(rLen, rTail, rTmp)
		a.ldrBIdx(rPrefix, rTgtPtr, rTmp)
		a.cmp(rLen, rPrefix)
		neByte := a.pos()
		a.bCond(a64CondNE, 0)
		a.addImm(rTmp, rTmp, 1)
		a.cmp(rTmp, rTgtLen)
		a.bCond(a64CondLT, innerHead-a.pos())

		// Equal path.
		a.patchBCond(isEq4, a64CondLS, a.pos())
		if q.Op == StrOpEq {
			a.movZ(rMatch, 1, 0)
		} else {
			a.movZ(rMatch, 0, 0)
		}
		toSink = append(toSink, a.pos())
		a.b(0)

		// Not-equal path.
		a.patchBCond(neLen, a64CondNE, a.pos())
		a.patchBCond(nePfx, a64CondNE, a.pos())
		a.patchBCond(neByte, a64CondNE, a.pos())
		if q.Op == StrOpEq {
			a.movZ(rMatch, 0, 0)
		} else {
			a.movZ(rMatch, 1, 0)
		}

	case StrOpLt, StrOpLe, StrOpGt, StrOpGe:
		var cond uint32
		switch q.Op {
		case StrOpLt:
			cond = a64CondCC
		case StrOpLe:
			cond = a64CondLS
		case StrOpGt:
			cond = a64CondHI
		case StrOpGe:
			cond = a64CondHS
		}

		// Prefix mismatch resolves immediately (zero tail/arena access).
		a.cmp(rPrefix, rTgtPfx)
		pfxEq := a.pos()
		a.bCond(a64CondEQ, 0)
		a.cset(rMatch, cond)
		toSink = append(toSink, a.pos())
		a.b(0)

		a.patchBCond(pfxEq, a64CondEQ, a.pos())
		a.cmpImm(rLen, StringView16MaxInline)
		rowGt12 := a.pos()
		a.bCond(a64CondHI, 0)

		// Row Len <= 12: compare inline Tail against TargetTail (bytes 4..11 BE).
		a.cmp(rTail, rTgtTil)
		inlineLenTie := a.pos()
		a.bCond(a64CondEQ, 0)
		a.cset(rMatch, cond)
		toSink = append(toSink, a.pos())
		a.b(0)

		a.patchBCond(inlineLenTie, a64CondEQ, a.pos())
		a.cmp(rLen, rTgtLen)
		a.cset(rMatch, cond)
		toSink = append(toSink, a.pos())
		a.b(0)

		// Row Len > 12 and Prefix == TargetPrefix.
		a.patchBCond(rowGt12, a64CondHI, a.pos())
		a.cmpImm(rTgtLen, 4)
		lenTieNoLoad := a.pos()
		a.bCond(a64CondLS, 0)

		// Strict overflow-safe arena bounds check.
		a.cmp(rTail, rArLen)
		oobBranches = append(oobBranches, a.pos())
		a.bCond(a64CondHI, 0)
		a.sub(rMatch, rArLen, rTail)
		a.cmp(rLen, rMatch)
		oobBranches = append(oobBranches, a.pos())
		a.bCond(a64CondHI, 0)

		// rMatch = min(rowLen, targetLen) > 4.
		a.cmp(rLen, rTgtLen)
		a.csel(rMatch, rLen, rTgtLen, a64CondCC)
		a.add(rTail, rArena, rTail)
		a.movZ(rTmp, 4, 0)
		innerHead := a.pos()
		a.ldrBIdx(rLen, rTail, rTmp)
		a.ldrBIdx(rPrefix, rTgtPtr, rTmp)
		a.cmp(rLen, rPrefix)
		byteDiff := a.pos()
		a.bCond(a64CondNE, 0)
		a.addImm(rTmp, rTmp, 1)
		a.cmp(rTmp, rMatch)
		a.bCond(a64CondLT, innerHead-a.pos())

		// All compared bytes matched; reload rowLen for length tie-break.
		a.lslImm(rMatch, a64Row, 4)
		a.add(rTmp, rCol, rMatch)
		a.ldrWOff(rLen, rTmp, 0)

		a.patchBCond(lenTieNoLoad, a64CondLS, a.pos())
		a.cmp(rLen, rTgtLen)
		a.cset(rMatch, cond)
		toSink = append(toSink, a.pos())
		a.b(0)

		a.patchBCond(byteDiff, a64CondNE, a.pos())
		a.cset(rMatch, cond)

	case StrOpPrefix:
		a.cmp(rLen, rTgtLen)
		tooShort := a.pos()
		a.bCond(a64CondCC, 0)

		emptyPat := a.pos()
		a.cbz(rTgtLen, 0)

		// Branchless 32-bit BE prefix mask for top min(targetLen, 4) bytes.
		a.movZ(rMatch, 4, 0)
		a.cmp(rTgtLen, rMatch)
		a.csel(rMatch, rTgtLen, rMatch, a64CondCC)
		a.lslImm(rMatch, rMatch, 3)
		a.movZ(rTmp, 32, 0)
		a.sub(rMatch, rTmp, rMatch)
		a.movZ(rTmp, 0xFFFF, 0)
		a.movK(rTmp, 0xFFFF, 1)
		a.lslv(rMatch, rTmp, rMatch)
		a.and(rMatch, rMatch, rTmp)
		a.and(rMatch, rPrefix, rMatch)
		a.cmp(rMatch, rTgtPfx)
		nePfx := a.pos()
		a.bCond(a64CondNE, 0)

		// Pattern length <= 4: zero tail / arena access.
		a.cmpImm(rTgtLen, 4)
		shortPatMatch := a.pos()
		a.bCond(a64CondLS, 0)

		// Check if row is inline (Len <= 12).
		a.cmpImm(rLen, StringView16MaxInline)
		goArena := a.pos()
		a.bCond(a64CondHI, 0)

		// Inline tail prefix check: rowLen >= targetLen && 5 <= targetLen <= 12.
		a.subImm(rMatch, rTgtLen, 4)
		a.lslImm(rMatch, rMatch, 3)
		a.movZ(rTmp, 64, 0)
		a.sub(rMatch, rTmp, rMatch)
		a.movN(rTmp, 0, 0)
		a.lslv(rMatch, rTmp, rMatch)
		a.and(rMatch, rTail, rMatch)
		a.cmp(rMatch, rTgtTil)
		a.cset(rMatch, a64CondEQ)
		toSink = append(toSink, a.pos())
		a.b(0)

		// Arena prefix check (rowLen > 12, targetLen > 4, rowLen >= targetLen).
		a.patchBCond(goArena, a64CondHI, a.pos())
		a.cmp(rTail, rArLen)
		oobBranches = append(oobBranches, a.pos())
		a.bCond(a64CondHI, 0)
		a.sub(rMatch, rArLen, rTail)
		a.cmp(rLen, rMatch)
		oobBranches = append(oobBranches, a.pos())
		a.bCond(a64CondHI, 0)

		a.add(rTail, rArena, rTail)
		a.movZ(rTmp, 4, 0)
		innerHead := a.pos()
		a.ldrBIdx(rLen, rTail, rTmp)
		a.ldrBIdx(rPrefix, rTgtPtr, rTmp)
		a.cmp(rLen, rPrefix)
		neByte := a.pos()
		a.bCond(a64CondNE, 0)
		a.addImm(rTmp, rTmp, 1)
		a.cmp(rTmp, rTgtLen)
		a.bCond(a64CondLT, innerHead-a.pos())

		a.patchCBZ(emptyPat, rTgtLen, a.pos())
		a.patchBCond(shortPatMatch, a64CondLS, a.pos())
		a.movZ(rMatch, 1, 0)
		toSink = append(toSink, a.pos())
		a.b(0)

		a.patchBCond(tooShort, a64CondCC, a.pos())
		a.patchBCond(nePfx, a64CondNE, a.pos())
		a.patchBCond(neByte, a64CondNE, a.pos())
		a.movZ(rMatch, 0, 0)

	case StrOpIEq:
		a.cmp(rLen, rTgtLen)
		neLen := a.pos()
		a.bCond(a64CondNE, 0)

		emptyEq := a.pos()
		a.cbz(rTgtLen, 0)

		a.cmpImm(rLen, StringView16MaxInline)
		goArena := a.pos()
		a.bCond(a64CondHI, 0)

		// Inline ASCII case-insensitive equality (1 <= rowLen == tgtLen <= 12).
		a.swarLower64(rLen, rPrefix, rMatch, rTmp)
		a.swarLower64(rPrefix, rTgtPfx, rMatch, rTmp)
		a.cmp(rLen, rPrefix)
		nePfx := a.pos()
		a.bCond(a64CondNE, 0)
		a.cmpImm(rTgtLen, 4)
		eqShort := a.pos()
		a.bCond(a64CondLS, 0)
		a.swarLower64(rLen, rTail, rMatch, rTmp)
		a.swarLower64(rPrefix, rTgtTil, rMatch, rTmp)
		a.cmp(rLen, rPrefix)
		a.cset(rMatch, a64CondEQ)
		toSink = append(toSink, a.pos())
		a.b(0)

		// Arena ASCII case-insensitive equality (rowLen == tgtLen > 12).
		a.patchBCond(goArena, a64CondHI, a.pos())
		a.cmp(rTail, rArLen)
		oobBranches = append(oobBranches, a.pos())
		a.bCond(a64CondHI, 0)
		a.sub(rMatch, rArLen, rTail)
		a.cmp(rLen, rMatch)
		oobBranches = append(oobBranches, a.pos())
		a.bCond(a64CondHI, 0)

		a.add(rTail, rArena, rTail)
		a.movZ(rTmp, 0, 0)
		innerHead := a.pos()
		a.ldrBIdx(rLen, rTail, rTmp)
		a.ldrBIdx(rPrefix, rTgtPtr, rTmp)
		a.asciiLowerByte(rLen, rMatch)
		a.asciiLowerByte(rPrefix, rMatch)
		a.cmp(rLen, rPrefix)
		neByte := a.pos()
		a.bCond(a64CondNE, 0)
		a.addImm(rTmp, rTmp, 1)
		a.cmp(rTmp, rTgtLen)
		a.bCond(a64CondLT, innerHead-a.pos())

		a.patchCBZ(emptyEq, rTgtLen, a.pos())
		a.patchBCond(eqShort, a64CondLS, a.pos())
		a.movZ(rMatch, 1, 0)
		toSink = append(toSink, a.pos())
		a.b(0)

		missPos := a.pos()
		a.patchBCond(neLen, a64CondNE, missPos)
		a.patchBCond(nePfx, a64CondNE, missPos)
		a.patchBCond(neByte, a64CondNE, missPos)
		a.movZ(rMatch, 0, 0)

	case StrOpIPrefix:
		a.cmp(rLen, rTgtLen)
		tooShort := a.pos()
		a.bCond(a64CondCC, 0)

		emptyPat := a.pos()
		a.cbz(rTgtLen, 0)

		a.cmpImm(rLen, StringView16MaxInline)
		goArena := a.pos()
		a.bCond(a64CondHI, 0)

		// Inline ASCII case-insensitive prefix (rowLen <= 12, 1 <= tgtLen <= rowLen).
		a.swarLower64(rLen, rPrefix, rMatch, rTmp)
		a.movZ(rMatch, 4, 0)
		a.cmp(rTgtLen, rMatch)
		a.csel(rMatch, rTgtLen, rMatch, a64CondCC)
		a.lslImm(rMatch, rMatch, 3)
		a.movZ(rTmp, 32, 0)
		a.sub(rMatch, rTmp, rMatch)
		a.movZ(rTmp, 0xFFFF, 0)
		a.movK(rTmp, 0xFFFF, 1)
		a.lslv(rMatch, rTmp, rMatch)
		a.and(rMatch, rMatch, rTmp)
		a.and(rLen, rLen, rMatch)
		a.swarLower64(rPrefix, rTgtPfx, rMatch, rTmp)
		a.cmp(rLen, rPrefix)
		nePfx := a.pos()
		a.bCond(a64CondNE, 0)

		a.cmpImm(rTgtLen, 4)
		shortPat := a.pos()
		a.bCond(a64CondLS, 0)

		a.swarLower64(rLen, rTail, rMatch, rTmp)
		a.swarLower64(rPrefix, rTgtTil, rMatch, rTmp)
		a.subImm(rMatch, rTgtLen, 4)
		a.lslImm(rMatch, rMatch, 3)
		a.movZ(rTmp, 64, 0)
		a.sub(rMatch, rTmp, rMatch)
		a.movN(rTmp, 0, 0)
		a.lslv(rMatch, rTmp, rMatch)
		a.and(rLen, rLen, rMatch)
		a.cmp(rLen, rPrefix)
		a.cset(rMatch, a64CondEQ)
		toSink = append(toSink, a.pos())
		a.b(0)

		// Arena ASCII case-insensitive prefix (rowLen > 12, 1 <= tgtLen <= rowLen).
		a.patchBCond(goArena, a64CondHI, a.pos())
		a.cmp(rTail, rArLen)
		oobBranches = append(oobBranches, a.pos())
		a.bCond(a64CondHI, 0)
		a.sub(rMatch, rArLen, rTail)
		a.cmp(rLen, rMatch)
		oobBranches = append(oobBranches, a.pos())
		a.bCond(a64CondHI, 0)

		a.add(rTail, rArena, rTail)
		a.movZ(rTmp, 0, 0)
		innerHead := a.pos()
		a.ldrBIdx(rLen, rTail, rTmp)
		a.ldrBIdx(rPrefix, rTgtPtr, rTmp)
		a.asciiLowerByte(rLen, rMatch)
		a.asciiLowerByte(rPrefix, rMatch)
		a.cmp(rLen, rPrefix)
		neByte := a.pos()
		a.bCond(a64CondNE, 0)
		a.addImm(rTmp, rTmp, 1)
		a.cmp(rTmp, rTgtLen)
		a.bCond(a64CondLT, innerHead-a.pos())

		a.patchCBZ(emptyPat, rTgtLen, a.pos())
		a.patchBCond(shortPat, a64CondLS, a.pos())
		a.movZ(rMatch, 1, 0)
		toSink = append(toSink, a.pos())
		a.b(0)

		missPos := a.pos()
		a.patchBCond(tooShort, a64CondCC, missPos)
		a.patchBCond(nePfx, a64CondNE, missPos)
		a.patchBCond(neByte, a64CondNE, missPos)
		a.movZ(rMatch, 0, 0)

	case StrOpContains, StrOpIContains:
		ci := q.Op == StrOpIContains
		a.cmp(rLen, rTgtLen)
		tooShort := a.pos()
		a.bCond(a64CondCC, 0)

		emptyPat := a.pos()
		a.cbz(rTgtLen, 0)

		a.cmpImm(rLen, StringView16MaxInline)
		goArena := a.pos()
		a.bCond(a64CondHI, 0)

		// Inline zero-loop contains check (rLen <= 12).
		a.emitInlineContainsARM64(rLen, rPrefix, rTail, rTgtLen, rTgtPfx, rTgtTil, rMatch, rTmp, rCol, rArena, rArLen, rTgtPtr, ci)
		// Reload outer-loop registers clobbered as temps.
		a.ldrOff(rCol, a64Args, offStr16ColPtr)
		a.ldrOff(rArena, a64Args, offStr16ArenaPtr)
		a.ldrOff(rArLen, a64Args, offStr16ArenaLen)
		a.ldrOff(rTgtPtr, a64Args, offStr16TargetPtr)
		toSink = append(toSink, a.pos())
		a.b(0)

		// Arena single flattened loop (rowLen > 12, 1 <= tgtLen <= rowLen).
		a.patchBCond(goArena, a64CondHI, a.pos())
		a.cmp(rTail, rArLen)
		oobBranches = append(oobBranches, a.pos())
		a.bCond(a64CondHI, 0)
		a.sub(rMatch, rArLen, rTail)
		a.cmp(rLen, rMatch)
		oobBranches = append(oobBranches, a.pos())
		a.bCond(a64CondHI, 0)

		// Repurpose: rCol=step(0), rArLen=bound, rArena=pos(0), rTgtPfx=j(0), rTgtTil=maxStart.
		a.add(rTail, rArena, rTail)
		a.sub(rTgtTil, rLen, rTgtLen) // maxStart = rowLen - tgtLen
		a.addImm(rArLen, rTgtTil, 1)  // maxStart + 1
		a.mul(rArLen, rArLen, rTgtLen)
		a.movZ(rCol, 0, 0)    // step = 0
		a.movZ(rArena, 0, 0)  // pos = 0
		a.movZ(rTgtPfx, 0, 0) // j = 0

		innerHead := a.pos()
		a.add(rTmp, rArena, rTgtPfx) // pos + j
		a.ldrBIdx(rLen, rTail, rTmp)
		a.ldrBIdx(rPrefix, rTgtPtr, rTgtPfx)
		if ci {
			a.asciiLowerByte(rLen, rMatch)
			a.asciiLowerByte(rPrefix, rMatch)
		}
		a.cmp(rLen, rPrefix)
		byteNe := a.pos()
		a.bCond(a64CondNE, 0)
		// Byte matched: j++; if j == tgtLen -> HIT.
		a.addImm(rTgtPfx, rTgtPfx, 1)
		a.cmp(rTgtPfx, rTgtLen)
		foundHit := a.pos()
		a.bCond(a64CondEQ, 0)
		toTail := a.pos()
		a.b(0)
		// Byte mismatched: j = 0; pos++; if pos > maxStart -> MISS.
		a.patchBCond(byteNe, a64CondNE, a.pos())
		a.movZ(rTgtPfx, 0, 0)
		a.addImm(rArena, rArena, 1)
		a.cmp(rArena, rTgtTil)
		exhausted := a.pos()
		a.bCond(a64CondHI, 0)

		a.patchB(toTail, a.pos())
		a.addImm(rCol, rCol, 1)
		a.cmp(rCol, rArLen)
		a.bCond(a64CondLT, innerHead-a.pos())

		// Fallthrough / exhausted -> MISS (0).
		a.patchBCond(exhausted, a64CondHI, a.pos())
		a.movZ(rMatch, 0, 0)
		afterArena := a.pos()
		a.b(0)

		// Hit -> MATCH (1).
		a.patchBCond(foundHit, a64CondEQ, a.pos())
		a.movZ(rMatch, 1, 0)
		a.patchB(afterArena, a.pos())

		// Reload outer-loop registers after arena loop.
		a.ldrOff(rCol, a64Args, offStr16ColPtr)
		a.ldrOff(rArena, a64Args, offStr16ArenaPtr)
		a.ldrOff(rArLen, a64Args, offStr16ArenaLen)
		a.ldrOff(rTgtPfx, a64Args, offStr16TargetPrefix)
		a.ldrOff(rTgtTil, a64Args, offStr16TargetTail)
		toSink = append(toSink, a.pos())
		a.b(0)

		a.patchCBZ(emptyPat, rTgtLen, a.pos())
		a.movZ(rMatch, 1, 0)
		toSink = append(toSink, a.pos())
		a.b(0)

		a.patchBCond(tooShort, a64CondCC, a.pos())
		a.movZ(rMatch, 0, 0)
	}

	// Sink (rMatch in {0, 1}), strictly branchless.
	sinkPos := a.pos()
	for _, bIdx := range toSink {
		a.patchB(bIdx, sinkPos)
	}
	switch q.Sink {
	case SinkCount:
		a.add(rOutCnt, rOutCnt, rMatch)
	case SinkFilterIndices:
		a.ldrOff(rTmp, a64Args, offStr16RowBase)
		a.add(rLen, rTmp, a64Row)
		a.ldrOff(rTmp, a64Args, offStr16OutIndicesPtr)
		a.strWIdx4(rLen, rTmp, rOutCnt)
		a.add(rOutCnt, rOutCnt, rMatch)
	case SinkFilterBitmask:
		a.ldrOff(rTmp, a64Args, offStr16OutBitmaskPtr)
		a.lsrImm(rLen, a64Row, 6)
		a.ldrIdx8(rPrefix, rTmp, rLen)
		a.lslv(rTail, rMatch, a64Row)
		a.orr(rPrefix, rPrefix, rTail)
		a.strIdx8(rPrefix, rTmp, rLen)
		a.add(rOutCnt, rOutCnt, rMatch)
	}

	// Outer loop tail: strict monotone advance X1 += 1; CMP X1, X2; B.LT outerHead.
	nextRow := a.pos()
	if skipNull >= 0 {
		a.patchCBNZ(skipNull, rPrefix, nextRow)
	}
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, outerHead-a.pos())

	if len(oobBranches) > 0 {
		toStore := a.pos()
		a.b(0)

		// Fail-closed OOB exit: set OOBFlag = 1, flush current OutCount, return.
		oobPos := a.pos()
		for _, bIdx := range oobBranches {
			a.patchBCond(bIdx, a64CondHI, oobPos)
		}
		a.movZ(rMatch, 1, 0)
		a.strOff(rMatch, a64Args, offStr16OOBFlag)

		storePos := a.pos()
		a.patchB(toStore, storePos)
	}
	a.strOff(rOutCnt, a64Args, offStr16OutCount)

	retPos := a.pos()
	a.patchCBZ(earlyRet, a64Count, retPos)
	a.emit(a64RET)

	return a.finalize(VerifyARM64StrView16Code, "strview16")
}

func isStrView16ArgsReadOff(off uint32) bool {
	return off < strView16ArgsSize && off%8 == 0
}

func isStrView16ArgsWriteOff(off uint32) bool {
	return off == offStr16OutCount || off == offStr16OOBFlag
}

func isStrView16ArgsPtrOff(off uint32) (uint8, bool) {
	switch off {
	case offStr16ColPtr:
		return s16ProvColPtr, true
	case offStr16ArenaPtr:
		return s16ProvArenaPtr, true
	case offStr16NullsPtr:
		return s16ProvNullsPtr, true
	case offStr16TargetPtr:
		return s16ProvTargetPtr, true
	case offStr16OutIndicesPtr:
		return s16ProvOutIdxPtr, true
	case offStr16OutBitmaskPtr:
		return s16ProvOutMaskPtr, true
	default:
		return s16ProvNone, false
	}
}

const (
	s16ProvNone uint8 = iota
	s16ProvArgs
	s16ProvColPtr
	s16ProvColElem
	s16ProvArenaPtr
	s16ProvArenaElem
	s16ProvNullsPtr
	s16ProvTargetPtr
	s16ProvOutIdxPtr
	s16ProvOutMaskPtr
	s16ProvConflict uint8 = 255
)

func s16JoinProv(a, b uint8) uint8 {
	if a == b {
		return a
	}
	return s16ProvConflict
}

// VerifyARM64StrView16Code statically decodes and validates every 32-bit ARM64
// instruction word emitted by EmitARM64StrView16 before executable mapping.
//
// Enforces:
//   - Strict caller-saved X1..X15 register allowlist (X0 immutable argsPtr,
//     zero writes or reads of X16..X30/SP except XZR for CMP, zero NEON/FP).
//   - Zero syscalls, traps, calls, indirect branches, early RET, or unknown ops.
//   - Field-precise pointer-provenance taint proof against strView16Args pointer
//     fields (read-only inputs, writable only OutCount/OOBFlag/OutIndices/OutBitmask).
//   - Strict loop-termination proof for both outer row loop and inner arena loop
//     (at most 2 backward conditional B.LT branches, strict +1 counter advance,
//     disjoint counters, immutable upper bounds).
func VerifyARM64StrView16Code(words []uint32) error {
	if len(words) == 0 {
		return fmt.Errorf("%w: empty ARM64 strview16 stream", ErrVerifyRejected)
	}
	if words[len(words)-1] != a64RET {
		return fmt.Errorf("%w: ARM64 strview16 stream must end with RET", ErrVerifyRejected)
	}

	type s16A64Kind uint8
	const (
		kNone s16A64Kind = iota
		kBranch
		kCondBranch
		kMovImm
		kALU
		kAddReg
		kLdrXOff
		kStrXOff
		kLdrWOff
		kLdrBIdx
		kLdrXIdx8
		kStrXIdx8
		kStrWIdx4
	)
	type s16A64Inst struct {
		kind   s16A64Kind
		rd     uint32
		rn     uint32
		rm     uint32
		off    uint32
		cond   uint32
		target int
		isBack bool
	}

	n := len(words) - 1
	insts := make([]s16A64Inst, n)
	checkRegRead := func(pc int, r uint32, allowXZR bool) error {
		if allowXZR && r == 31 {
			return nil
		}
		if r >= 16 {
			return fmt.Errorf("%w: pc=%d reads forbidden register X%d", ErrVerifyRejected, pc, r)
		}
		return nil
	}
	checkRegWrite := func(pc int, r uint32, allowXZR bool) error {
		if allowXZR && r == 31 {
			return nil
		}
		if r >= 16 {
			return fmt.Errorf("%w: pc=%d writes forbidden register X%d", ErrVerifyRejected, pc, r)
		}
		if r == a64Args {
			return fmt.Errorf("%w: pc=%d modifies immutable argsPtr X0", ErrVerifyRejected, pc)
		}
		return nil
	}

	signExt := func(v uint32, bits uint) int {
		shift := 32 - bits
		return int(int32(v<<shift) >> shift)
	}

	type backEdge struct {
		pc     int
		target int
		idxReg uint32
		bndReg uint32
	}
	var backs []backEdge

	for pc := 0; pc < n; pc++ {
		w := words[pc]
		if (w&0xFFE0001F) == 0xD4000001 || // SVC/HVC/SMC
			(w&0xFFE00000) == 0xD4200000 || // BRK/HLT
			(w&0xFF000000) == 0xD5000000 || // MSR/MRS/SYS
			(w&0xFC000000) == 0x94000000 || // BL
			(w&0xFFFFFC1F) == 0xD61F0000 || // BR
			(w&0xFFFFFC1F) == 0xD63F0000 || // BLR
			w == a64RET {
			return fmt.Errorf("%w: pc=%d forbidden ARM64 opcode %#08x", ErrVerifyRejected, pc, w)
		}
		rd := w & 31
		rn := (w >> 5) & 31
		rm := (w >> 16) & 31
		var ins s16A64Inst

		switch {
		// MOVZ / MOVK / MOVN (64-bit)
		case (w&0xFF800000) == 0xD2800000 || (w&0xFF800000) == 0xF2800000 || (w&0xFF800000) == 0x92800000:
			if err := checkRegWrite(pc, rd, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kMovImm, rd: rd}

		// ADD Xd, Xn, #imm12 / SUB Xd, Xn, #imm12
		case (w&0xFFC00000) == 0x91000000 || (w&0xFFC00000) == 0xD1000000:
			if err := checkRegWrite(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kALU, rd: rd, rn: rn, rm: 31}

		// CMP Xn, #imm12
		case (w & 0xFFC0001F) == 0xF100001F:
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kALU, rd: 31, rn: rn, rm: 31}

		// ADD Xd, Xn, Xm
		case (w & 0xFFE0FC00) == 0x8B000000:
			if err := checkRegWrite(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rm, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kAddReg, rd: rd, rn: rn, rm: rm}

		// SUB / MUL Xd, Xn, Xm
		case (w&0xFFE0FC00) == 0xCB000000 || (w&0xFFE0FC00) == 0x9B007C00:
			if err := checkRegWrite(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rm, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kALU, rd: rd, rn: rn, rm: rm}

		// CMP Xn, Xm (SUBS XZR, Xn, Xm)
		case (w & 0xFFE0FC1F) == 0xEB00001F:
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rm, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kALU, rd: 31, rn: rn, rm: rm}

		// AND / ORR / EOR (64-bit reg)
		case (w&0xFFE0FC00) == 0x8A000000 || (w&0xFFE0FC00) == 0xAA000000 || (w&0xFFE0FC00) == 0xCA000000:
			if err := checkRegWrite(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, true); err != nil {
				return err
			}
			if err := checkRegRead(pc, rm, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kALU, rd: rd, rn: rn, rm: rm}

		// LSLV / LSRV (64-bit variable shift)
		case (w&0xFFE0FC00) == 0x9AC02000 || (w&0xFFE0FC00) == 0x9AC02400:
			if err := checkRegWrite(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rm, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kALU, rd: rd, rn: rn, rm: rm}

		// UBFM 64-bit: LSR imm (imms==63) or LSL imm (imms==immr-1)
		case (w & 0xFFC00000) == 0xD3400000:
			immr := (w >> 16) & 63
			imms := (w >> 10) & 63
			if imms != 63 && ((imms+1)&63) != immr {
				return fmt.Errorf("%w: pc=%d disallowed UBFM encoding %#08x", ErrVerifyRejected, pc, w)
			}
			if err := checkRegWrite(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kALU, rd: rd, rn: rn, rm: 31}

		// CSEL (64-bit)
		case (w & 0xFFE00C00) == 0x9A800000:
			if err := checkRegWrite(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rm, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kALU, rd: rd, rn: rn, rm: rm}
		case (w & 0xFFFF0FE0) == 0x9A9F07E0: // CSET Xd, cond (CSINC Xd, XZR, XZR, invCond)
			if err := checkRegWrite(pc, rd, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kMovImm, rd: rd}

		// LDR Xt, [Xn, #imm12*8]
		case (w & 0xFFC00000) == 0xF9400000:
			if err := checkRegWrite(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			off := ((w >> 10) & 0xFFF) << 3
			ins = s16A64Inst{kind: kLdrXOff, rd: rd, rn: rn, off: off}

		// STR Xt, [Xn, #imm12*8]
		case (w & 0xFFC00000) == 0xF9000000:
			if err := checkRegRead(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			off := ((w >> 10) & 0xFFF) << 3
			ins = s16A64Inst{kind: kStrXOff, rd: rd, rn: rn, off: off}

		// LDR Wt, [Xn, #imm12*4]
		case (w & 0xFFC00000) == 0xB9400000:
			if err := checkRegWrite(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			off := ((w >> 10) & 0xFFF) << 2
			ins = s16A64Inst{kind: kLdrWOff, rd: rd, rn: rn, off: off}

		// LDRB Wt, [Xn, Xm]
		case (w & 0xFFE0FC00) == 0x38606800:
			if err := checkRegWrite(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rm, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kLdrBIdx, rd: rd, rn: rn, rm: rm}

		// LDR Xt, [Xn, Xm, LSL #3]
		case (w & 0xFFE0FC00) == 0xF8607800:
			if err := checkRegWrite(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rm, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kLdrXIdx8, rd: rd, rn: rn, rm: rm}

		// STR Xt, [Xn, Xm, LSL #3]
		case (w & 0xFFE0FC00) == 0xF8207800:
			if err := checkRegRead(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rm, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kStrXIdx8, rd: rd, rn: rn, rm: rm}

		// STR Wt, [Xn, Xm, LSL #2]
		case (w & 0xFFE0FC00) == 0xB8207800:
			if err := checkRegRead(pc, rd, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rn, false); err != nil {
				return err
			}
			if err := checkRegRead(pc, rm, false); err != nil {
				return err
			}
			ins = s16A64Inst{kind: kStrWIdx4, rd: rd, rn: rn, rm: rm}

		// B #off26
		case (w & 0xFC000000) == 0x14000000:
			target := pc + signExt(w&0x03FFFFFF, 26)
			if target < 0 || target > n {
				return fmt.Errorf("%w: pc=%d branch target %d out of range", ErrVerifyRejected, pc, target)
			}
			if target <= pc {
				return fmt.Errorf("%w: pc=%d backward unconditional branch forbidden", ErrVerifyRejected, pc)
			}
			ins = s16A64Inst{kind: kBranch, target: target}

		// B.cond #off19
		case (w & 0xFF000010) == 0x54000000:
			cond := w & 15
			target := pc + signExt((w>>5)&0x7FFFF, 19)
			if target < 0 || target > n {
				return fmt.Errorf("%w: pc=%d b.cond target %d out of range", ErrVerifyRejected, pc, target)
			}
			isBack := target <= pc
			if isBack {
				if cond != a64CondLT {
					return fmt.Errorf("%w: pc=%d backward branch must use B.LT (got cond=%d)", ErrVerifyRejected, pc, cond)
				}
				if pc < 2 {
					return fmt.Errorf("%w: pc=%d unguarded backward branch", ErrVerifyRejected, pc)
				}
				wInc := words[pc-2]
				wCmp := words[pc-1]
				if (wInc&0xFFC00000) != 0x91000000 || ((wInc>>10)&0xFFF) != 1 {
					return fmt.Errorf("%w: pc=%d backward branch missing ADD idx, idx, #1", ErrVerifyRejected, pc)
				}
				idxR := wInc & 31
				if ((wInc>>5)&31) != idxR || idxR == 0 || idxR >= 16 {
					return fmt.Errorf("%w: pc=%d backward branch counter advance malformed", ErrVerifyRejected, pc)
				}
				if (wCmp&0xFFE0FC1F) != 0xEB00001F || ((wCmp>>5)&31) != idxR {
					return fmt.Errorf("%w: pc=%d backward branch missing CMP idx, bound", ErrVerifyRejected, pc)
				}
				bndR := (wCmp >> 16) & 31
				if bndR == idxR || bndR >= 16 {
					return fmt.Errorf("%w: pc=%d backward branch bound register invalid", ErrVerifyRejected, pc)
				}
				backs = append(backs, backEdge{pc: pc, target: target, idxReg: idxR, bndReg: bndR})
			}
			ins = s16A64Inst{kind: kCondBranch, cond: cond, target: target, isBack: isBack}

		// CBZ / CBNZ Xt, #off19
		case (w&0xFF000000) == 0xB4000000 || (w&0xFF000000) == 0xB5000000:
			if err := checkRegRead(pc, rd, false); err != nil {
				return err
			}
			target := pc + signExt((w>>5)&0x7FFFF, 19)
			if target < 0 || target > n {
				return fmt.Errorf("%w: pc=%d cbz/cbnz target %d out of range", ErrVerifyRejected, pc, target)
			}
			if target <= pc {
				return fmt.Errorf("%w: pc=%d backward CBZ/CBNZ forbidden", ErrVerifyRejected, pc)
			}
			ins = s16A64Inst{kind: kCondBranch, rn: rd, target: target}

		default:
			return fmt.Errorf("%w: pc=%d unknown/disallowed ARM64 opcode %#08x", ErrVerifyRejected, pc, w)
		}

		insts[pc] = ins
	}

	// Loop-termination structural checks: at most 2 backward edges; counter and
	// bound registers must be strictly immutable inside the loop body (except the
	// single ADD idx, idx, #1 immediately before CMP).
	if len(backs) > 2 {
		return fmt.Errorf("%w: %d backward branches exceed limit 2", ErrVerifyRejected, len(backs))
	}
	for i, be := range backs {
		if be.target >= be.pc-2 {
			return fmt.Errorf("%w: pc=%d degenerate backward loop", ErrVerifyRejected, be.pc)
		}
		for p := be.target; p < be.pc-2; p++ {
			ins := insts[p]
			writesReg := func(r uint32) bool {
				switch ins.kind {
				case kMovImm, kALU, kAddReg, kLdrXOff, kLdrWOff, kLdrBIdx, kLdrXIdx8:
					return ins.rd == r
				}
				return false
			}
			if writesReg(be.idxReg) {
				return fmt.Errorf("%w: pc=%d modifies loop counter X%d inside loop [%d,%d]", ErrVerifyRejected, p, be.idxReg, be.target, be.pc)
			}
			if writesReg(be.bndReg) {
				return fmt.Errorf("%w: pc=%d modifies loop bound X%d inside loop [%d,%d]", ErrVerifyRejected, p, be.bndReg, be.target, be.pc)
			}
		}
		for j := i + 1; j < len(backs); j++ {
			if be.idxReg == backs[j].idxReg {
				return fmt.Errorf("%w: nested/multiple loops share counter X%d", ErrVerifyRejected, be.idxReg)
			}
		}
	}

	// Forward-only fixed-point provenance taint analysis.
	type regState [16]uint8
	states := make([]regState, n)
	visited := make([]bool, n)
	var initState regState
	initState[a64Args] = s16ProvArgs
	states[0] = initState
	visited[0] = true

	propagate := func(dstPC int, st regState) bool {
		if dstPC >= n {
			return false
		}
		if !visited[dstPC] {
			states[dstPC] = st
			visited[dstPC] = true
			return true
		}
		changed := false
		for r := range 16 {
			merged := s16JoinProv(states[dstPC][r], st[r])
			if merged != states[dstPC][r] {
				states[dstPC][r] = merged
				changed = true
			}
		}
		return changed
	}

	// Fixed-point loop with bounded iteration safety.
	changed := true
	for iter := 0; changed; iter++ {
		if iter > n*16+16 {
			return fmt.Errorf("%w: provenance analysis failed to converge", ErrVerifyRejected)
		}
		changed = false
		for pc := 0; pc < n; pc++ {
			if !visited[pc] {
				continue
			}
			st := states[pc]
			ins := insts[pc]
			switch ins.kind {
			case kBranch:
				if propagate(ins.target, st) {
					changed = true
				}
			case kCondBranch:
				if propagate(ins.target, st) {
					changed = true
				}
				if propagate(pc+1, st) {
					changed = true
				}
			case kMovImm:
				st[ins.rd] = s16ProvNone
				if propagate(pc+1, st) {
					changed = true
				}
			case kALU:
				if ins.rd < 16 {
					pRn := s16ProvNone
					if ins.rn < 16 {
						pRn = st[ins.rn]
					}
					pRm := s16ProvNone
					if ins.rm < 16 {
						pRm = st[ins.rm]
					}
					if pRn == s16ProvNone && pRm == s16ProvNone {
						st[ins.rd] = s16ProvNone
					} else {
						st[ins.rd] = s16ProvConflict
					}
				}
				if propagate(pc+1, st) {
					changed = true
				}
			case kAddReg:
				pRn := st[ins.rn]
				pRm := st[ins.rm]
				switch {
				case pRn == s16ProvNone && pRm == s16ProvNone:
					st[ins.rd] = s16ProvNone
				case (pRn == s16ProvColPtr && pRm == s16ProvNone) || (pRn == s16ProvNone && pRm == s16ProvColPtr):
					st[ins.rd] = s16ProvColElem
				case (pRn == s16ProvArenaPtr && pRm == s16ProvNone) || (pRn == s16ProvNone && pRm == s16ProvArenaPtr):
					st[ins.rd] = s16ProvArenaElem
				default:
					st[ins.rd] = s16ProvConflict
				}
				if propagate(pc+1, st) {
					changed = true
				}
			case kLdrXOff:
				if st[ins.rn] == s16ProvArgs {
					if pt, ok := isStrView16ArgsPtrOff(ins.off); ok {
						st[ins.rd] = pt
					} else {
						st[ins.rd] = s16ProvNone
					}
				} else {
					st[ins.rd] = s16ProvNone
				}
				if propagate(pc+1, st) {
					changed = true
				}
			case kLdrWOff, kLdrBIdx, kLdrXIdx8:
				st[ins.rd] = s16ProvNone
				if propagate(pc+1, st) {
					changed = true
				}
			case kStrXOff, kStrXIdx8, kStrWIdx4:
				if propagate(pc+1, st) {
					changed = true
				}
			}
		}
	}

	// Verify every memory access against converged provenance state.
	for pc := 0; pc < n; pc++ {
		ins := insts[pc]
		isMem := ins.kind == kLdrXOff || ins.kind == kStrXOff || ins.kind == kLdrWOff ||
			ins.kind == kLdrBIdx || ins.kind == kLdrXIdx8 || ins.kind == kStrXIdx8 || ins.kind == kStrWIdx4
		if !isMem {
			continue
		}
		if !visited[pc] {
			return fmt.Errorf("%w: pc=%d unreachable memory instruction forbidden", ErrVerifyRejected, pc)
		}
		st := states[pc]
		switch ins.kind {
		case kLdrXOff:
			switch st[ins.rn] {
			case s16ProvArgs:
				if !isStrView16ArgsReadOff(ins.off) {
					return fmt.Errorf("%w: pc=%d LDR X from invalid args offset %d", ErrVerifyRejected, pc, ins.off)
				}
			case s16ProvColElem:
				if ins.off != 8 {
					return fmt.Errorf("%w: pc=%d LDR X from col elem invalid offset %d", ErrVerifyRejected, pc, ins.off)
				}
			default:
				return fmt.Errorf("%w: pc=%d LDR X dereferences untrusted base X%d (prov=%d)", ErrVerifyRejected, pc, ins.rn, st[ins.rn])
			}
		case kStrXOff:
			if st[ins.rn] != s16ProvArgs || !isStrView16ArgsWriteOff(ins.off) {
				return fmt.Errorf("%w: pc=%d STR X to forbidden target X%d+%d (prov=%d)", ErrVerifyRejected, pc, ins.rn, ins.off, st[ins.rn])
			}
			if st[ins.rd] != s16ProvNone {
				return fmt.Errorf("%w: pc=%d STR X leaks pointer X%d into args", ErrVerifyRejected, pc, ins.rd)
			}
		case kLdrWOff:
			if st[ins.rn] != s16ProvColElem || (ins.off != 0 && ins.off != 4) {
				return fmt.Errorf("%w: pc=%d LDR W forbidden target X%d+%d (prov=%d)", ErrVerifyRejected, pc, ins.rn, ins.off, st[ins.rn])
			}
		case kLdrBIdx:
			if (st[ins.rn] != s16ProvArenaElem && st[ins.rn] != s16ProvTargetPtr) || st[ins.rm] != s16ProvNone {
				return fmt.Errorf("%w: pc=%d LDRB forbidden base X%d (prov=%d) idx X%d (prov=%d)", ErrVerifyRejected, pc, ins.rn, st[ins.rn], ins.rm, st[ins.rm])
			}
		case kLdrXIdx8:
			if (st[ins.rn] != s16ProvNullsPtr && st[ins.rn] != s16ProvOutMaskPtr) || st[ins.rm] != s16ProvNone {
				return fmt.Errorf("%w: pc=%d LDR X idx8 forbidden base X%d (prov=%d) idx X%d (prov=%d)", ErrVerifyRejected, pc, ins.rn, st[ins.rn], ins.rm, st[ins.rm])
			}
		case kStrXIdx8:
			if st[ins.rn] != s16ProvOutMaskPtr || st[ins.rm] != s16ProvNone || st[ins.rd] != s16ProvNone {
				return fmt.Errorf("%w: pc=%d STR X idx8 forbidden base X%d (prov=%d)", ErrVerifyRejected, pc, ins.rn, st[ins.rn])
			}
		case kStrWIdx4:
			if st[ins.rn] != s16ProvOutIdxPtr || st[ins.rm] != s16ProvNone || st[ins.rd] != s16ProvNone {
				return fmt.Errorf("%w: pc=%d STR W idx4 forbidden base X%d (prov=%d)", ErrVerifyRejected, pc, ins.rn, st[ins.rn])
			}
		}
	}

	return nil
}
