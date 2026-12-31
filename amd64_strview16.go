package exprjit

import (
	"encoding/binary"
	"fmt"
)

const x64CondA uint8 = 0x7

// AMD64 StringView16 extra encodings (reusing x64Asm helpers from amd64_emit.go / amd64_packed.go).
func (a *x64Asm) cmpImm8(rn uint8, imm int8) {
	a.emit(rex(1, 0, 0, rn), 0x83, modrm(3, 7, rn), byte(imm))
}
func (a *x64Asm) subImm8(rd uint8, imm int8) {
	a.emit(rex(1, 0, 0, rd), 0x83, modrm(3, 5, rd), byte(imm))
}
func (a *x64Asm) loadWDisp8(rd, base uint8, disp int8) {
	a.emit(rex(0, rd, 0, base), 0x8B, modrm(1, rd, base), byte(disp))
}
func (a *x64Asm) loadQDisp8(rd, base uint8, disp int8) {
	a.emit(rex(1, rd, 0, base), 0x8B, modrm(1, rd, base), byte(disp))
}

// swarLower64 folds ASCII 'A'..'Z' bytes to 'a'..'z' in src -> dst using
// t1, t2, t3 as scratch (all 4 registers distinct from dst if needed; src may equal dst).
// Non-ASCII bytes (0x80..0xFF) and all other bytes are untouched.
func (a *x64Asm) swarLower64(dst, src, t1, t2, t3 uint8) {
	if dst != src {
		a.movRR(dst, src)
	}
	a.movImm64(t3, 0x7F7F7F7F7F7F7F7F)
	a.movRR(t1, dst)
	a.andRR(t1, t3) // t1 = low = x & 0x7F...
	a.movImm64(t2, 0x3F3F3F3F3F3F3F3F)
	a.addRR(t2, t1) // t2 = low + 0x3F... (bit7 set iff low >= 'A')
	a.movImm64(t3, 0x2525252525252525)
	a.addRR(t1, t3) // t1 = low + 0x25... (bit7 set iff low >= '[')
	a.movImm64(t3, -1)
	a.xorRR(t1, t3) // t1 = ^t2_hi
	a.andRR(t2, t1) // t2 = t1_hi & ^t2_hi
	a.movRR(t1, dst)
	a.xorRR(t1, t3) // t1 = ^src
	a.andRR(t2, t1)
	a.movImm64(t3, -9187201950435737472) // 0x8080808080808080
	a.andRR(t2, t3)                      // t2 = isUpper
	a.shrImm(t2, 2)
	a.orRR(dst, t2)
}

// asciiLowerByte folds ASCII 'A'..'Z' in reg in place using a single scratch reg tmp.
func (a *x64Asm) asciiLowerByte(reg, tmp uint8) {
	a.movRR(tmp, reg)
	a.subImm8(tmp, 0x41)
	a.cmpImm8(tmp, 26)
	a.setCC(x64CondB, tmp)
	a.shlImm(tmp, 5)
	a.orRR(reg, tmp)
}

// asciiLowerByteNode folds ASCII 'A'..'Z' in reg using t1, t2 without SUB/CMP imm8
// so both VerifyAMD64Code and VerifyAMD64HashCode accept it.
func (a *x64Asm) asciiLowerByteNode(reg, t1, t2 uint8) {
	a.movImm64(t1, 0x41)
	a.movRR(t2, reg)
	a.subRR(t2, t1)
	a.movImm64(t1, 26)
	a.cmpRR(t2, t1)
	a.setCC(x64CondB, t1)
	a.shlImm(t1, 5)
	a.orRR(reg, t1)
}

// emitInlineContainsAMD64 emits a zero-loop, zero-memory inline substring check
// for StringView16 rows with R9=rLen <= 12, R10=rPrefix, R11=rTail, and 0 < targetLen <= rLen.
// Uses {RAX, RCX, RDX, R9, R10, R11}; preserves RDI, RSI, R8. Leaves match (0/1) in RAX.
func (a *x64Asm) emitInlineContainsAMD64(ci bool) {
	reloadRowLen := func(dst uint8) {
		a.loadDisp32(x64RAX, x64RDI, offStr16ColPtr)
		a.movRR(x64RCX, x64RSI)
		a.shlImm(x64RCX, 4)
		a.addRR(x64RAX, x64RCX)
		a.loadWDisp8(dst, x64RAX, 0)
	}
	a.emitInlineContainsAMD64Off(ci, offStr16TargetLen, offStr16TargetPrefix, offStr16TargetTail, reloadRowLen, true)
}

func (a *x64Asm) emitInlineContainsAMD64Off(ci bool, tgtLenOff, tgtPfxOff, tgtTailOff uint32, reloadRowLen func(dst uint8), allowImm8 bool) {
	// Pack 96-bit BE haystack into (R9=hayLo, R10=hayHi) and stash maxStart in R11.
	a.movRR(x64RAX, x64R10) // rPrefix
	a.shlImm(x64RAX, 32)
	a.movRR(x64RDX, x64R11) // rTail
	a.shrImm(x64RDX, 32)
	a.orRR(x64RAX, x64RDX) // RAX = hayLo
	a.shlImm(x64R11, 32)   // R11 = hayHi
	a.loadDisp32(x64RCX, x64RDI, tgtLenOff)
	a.subRR(x64R9, x64RCX) // R9 = maxStart = rLen - targetLen
	a.movRR(x64R10, x64R11)
	a.movRR(x64R11, x64R9) // R11 = maxStart
	a.movRR(x64R9, x64RAX) // R9 = hayLo, R10 = hayHi
	if ci {
		a.swarLower64(x64R9, x64R9, x64RAX, x64RCX, x64RDX)
		a.swarLower64(x64R10, x64R10, x64RAX, x64RCX, x64RDX)
	}

	var hits []int
	var misses []int
	for pos := uint8(0); pos <= 11; pos++ {
		if pos > 0 {
			if allowImm8 {
				a.cmpImm8(x64R11, int8(pos))
			} else {
				a.movImm64(x64RCX, int64(pos))
				a.cmpRR(x64R11, x64RCX)
			}
			misses = append(misses, a.jccRel32(x64CondB))
		}
		a.loadDisp32(x64RAX, x64RDI, tgtPfxOff)
		a.shlImm(x64RAX, 32)
		a.loadDisp32(x64RDX, x64RDI, tgtTailOff)
		a.shrImm(x64RDX, 32)
		a.orRR(x64RAX, x64RDX) // RAX = tgtLo
		if ci {
			a.swarLower64(x64RAX, x64RAX, x64RCX, x64RDX, x64R11)
		}
		// Build maskLo in RDX for min(targetLen, 8) bytes.
		a.loadDisp32(x64RDX, x64RDI, tgtLenOff)
		a.movImm64(x64RCX, 8)
		a.cmpRR(x64RDX, x64RCX)
		loFull := a.jccRel32(x64CondAE)
		a.shlImm(x64RDX, 3)
		a.movImm64(x64RCX, 64)
		a.subRR(x64RCX, x64RDX)
		a.movImm64(x64RDX, -1)
		a.shlCL(x64RDX)
		loDone := a.jmpRel32()
		a.patchRel32(loFull, len(a.b))
		a.movImm64(x64RDX, -1)
		a.patchRel32(loDone, len(a.b))

		switch {
		case pos == 0:
			a.movRR(x64RCX, x64R9)
		case pos < 8:
			sh := pos * 8
			a.movRR(x64RCX, x64R9)
			a.shlImm(x64RCX, sh)
			a.movRR(x64R11, x64R10)
			a.shrImm(x64R11, 64-sh)
			a.orRR(x64RCX, x64R11)
		case pos == 8:
			a.movRR(x64RCX, x64R10)
		default: // 9..11
			a.movRR(x64RCX, x64R10)
			a.shlImm(x64RCX, (pos-8)*8)
		}
		a.andRR(x64RCX, x64RDX)
		a.cmpRR(x64RCX, x64RAX)
		noLo := a.jccRel32(x64CondNE)

		// Compare high 32 bits (bytes 8..11) if targetLen > 8.
		a.loadDisp32(x64RDX, x64RDI, tgtLenOff)
		if allowImm8 {
			a.cmpImm8(x64RDX, 8)
		} else {
			a.movImm64(x64RCX, 8)
			a.cmpRR(x64RDX, x64RCX)
		}
		hits = append(hits, a.jccRel32(x64CondBE))
		if pos <= 3 {
			a.loadDisp32(x64RAX, x64RDI, tgtTailOff)
			a.shlImm(x64RAX, 32)
			if ci {
				a.swarLower64(x64RAX, x64RAX, x64RCX, x64RDX, x64R11)
			}
			a.loadDisp32(x64RDX, x64RDI, tgtLenOff)
			if allowImm8 {
				a.subImm8(x64RDX, 8)
			} else {
				a.movImm64(x64RCX, 8)
				a.subRR(x64RDX, x64RCX)
			}
			a.shlImm(x64RDX, 3)
			a.movImm64(x64RCX, 64)
			a.subRR(x64RCX, x64RDX)
			a.movImm64(x64RDX, -1)
			a.shlCL(x64RDX)
			a.movRR(x64RCX, x64R10)
			if pos > 0 {
				a.shlImm(x64RCX, pos*8)
			}
			a.andRR(x64RCX, x64RDX)
			a.cmpRR(x64RCX, x64RAX)
			hits = append(hits, a.jccRel32(x64CondE))
		}
		a.patchRel32(noLo, len(a.b))
		if pos < 11 {
			reloadRowLen(x64R11)
			a.loadDisp32(x64RCX, x64RDI, tgtLenOff)
			a.subRR(x64R11, x64RCX)
		}
	}

	missPos := len(a.b)
	for _, j := range misses {
		a.patchRel32(j, missPos)
	}
	a.xorRR(x64RAX, x64RAX)
	endPos := a.jmpRel32()

	hitPos := len(a.b)
	for _, j := range hits {
		a.patchRel32(j, hitPos)
	}
	a.movImm64(x64RAX, 1)
	a.patchRel32(endPos, len(a.b))
}

// EmitAMD64StrView16 compiles a native StringView16 predicate into verified
// AMD64 machine code using only caller-saved {RAX, RCX, RDX, RSI, RDI, R8..R11}
// (RDI read-only argsPtr).
//   - Strings with Len <= 12 execute strictly inline with zero arena access.
//   - StrOpPrefix with TargetLen <= 4 executes with zero arena/tail access.
//   - Arena reads occur ONLY on Len > 12 prefix ties and are strictly
//     bounds-checked (overflow-safe) before dereference, setting OOBFlag=1
//     and returning cleanly on violation.
//   - SinkCount, SinkFilterIndices, and SinkFilterBitmask are branchless.
func EmitAMD64StrView16(q StrView16Query) ([]byte, error) {
	if err := ValidateStrView16Query(q); err != nil {
		return nil, err
	}

	var a x64Asm

	// Prologue: load RowCount into R8; early return if 0.
	a.loadDisp32(x64R8, x64RDI, offStr16RowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI) // row = 0

	outerHead := len(a.b)

	// Optional NULL bitmap check.
	emitLoadDesc := func(lenOnly bool) {
		a.loadDisp32(x64RAX, x64RDI, offStr16ColPtr)
		a.movRR(x64RCX, x64RSI)
		a.shlImm(x64RCX, 4)
		a.addRR(x64RAX, x64RCX)
		a.loadWDisp8(x64R9, x64RAX, 0)
		if !lenOnly {
			a.loadWDisp8(x64R10, x64RAX, 4)
			a.loadQDisp8(x64R11, x64RAX, 8)
		}
	}
	skipNull := -1
	if q.Op == StrOpIsNull || q.Op == StrOpIsNotNull {
		a.loadDisp32(x64RAX, x64RDI, offStr16HasNull)
		a.testRR(x64RAX, x64RAX)
		afterNull := a.jccRel32(x64CondE)
		a.loadDisp32(x64R9, x64RDI, offStr16NullsPtr)
		a.movRR(x64RDX, x64RSI)
		a.shrImm(x64RDX, 6)
		a.loadIdx8(x64RAX, x64R9, x64RDX)
		a.movRR(x64RCX, x64RSI)
		a.shrCL(x64RAX)
		a.movImm64(x64RDX, 1)
		a.andRR(x64RAX, x64RDX)
		if q.Op == StrOpIsNotNull {
			a.xorRR(x64RAX, x64RDX)
		}
		doneNull := a.jmpRel32()
		a.patchRel32(afterNull, len(a.b))
		if q.Op == StrOpIsNull {
			a.xorRR(x64RAX, x64RAX)
		} else {
			a.movImm64(x64RAX, 1)
		}
		a.patchRel32(doneNull, len(a.b))
	} else {
		a.loadDisp32(x64RAX, x64RDI, offStr16HasNull)
		a.testRR(x64RAX, x64RAX)
		afterNull := a.jccRel32(x64CondE)
		a.loadDisp32(x64R9, x64RDI, offStr16NullsPtr)
		a.movRR(x64RDX, x64RSI)
		a.shrImm(x64RDX, 6)
		a.loadIdx8(x64RAX, x64R9, x64RDX)
		a.movRR(x64RCX, x64RSI)
		a.shrCL(x64RAX)
		a.movImm64(x64RDX, 1)
		a.andRR(x64RAX, x64RDX)
		a.testRR(x64RAX, x64RAX)
		skipNull = a.jccRel32(x64CondNE)
		a.patchRel32(afterNull, len(a.b))

		// Load StringView16 descriptor at col[row]: R9=Len, R10=Prefix, R11=Tail.
		emitLoadDesc(false)
	}

	var oobBranches []int
	var toSink []int

	// Emit bounds check for (R11=offset, R9=len) against ArenaLen.
	emitArenaBoundsCheck := func() {
		a.loadDisp32(x64RAX, x64RDI, offStr16ArenaLen)
		a.cmpRR(x64R11, x64RAX)
		oobBranches = append(oobBranches, a.jccRel32(x64CondA))
		a.subRR(x64RAX, x64R11)
		a.cmpRR(x64R9, x64RAX)
		oobBranches = append(oobBranches, a.jccRel32(x64CondA))
	}

	switch q.Op {
	case StrOpEq, StrOpNe:
		a.loadDisp32(x64RAX, x64RDI, offStr16TargetLen)
		a.cmpRR(x64R9, x64RAX)
		neLen := a.jccRel32(x64CondNE)

		a.loadDisp32(x64RCX, x64RDI, offStr16TargetPrefix)
		a.cmpRR(x64R10, x64RCX)
		nePfx := a.jccRel32(x64CondNE)

		a.cmpImm8(x64RAX, 4)
		isEq4 := a.jccRel32(x64CondBE)

		a.cmpImm8(x64RAX, StringView16MaxInline)
		goArena := a.jccRel32(x64CondA)

		// Inline tail compare (5 <= targetLen == rowLen <= 12).
		a.loadDisp32(x64RCX, x64RDI, offStr16TargetTail)
		a.cmpRR(x64R11, x64RCX)
		if q.Op == StrOpEq {
			a.setCC(x64CondE, x64RAX)
		} else {
			a.setCC(x64CondNE, x64RAX)
		}
		toSink = append(toSink, a.jmpRel32())

		// Arena compare (rowLen == targetLen > 12).
		a.patchRel32(goArena, len(a.b))
		emitArenaBoundsCheck()
		a.loadDisp32(x64R9, x64RDI, offStr16ArenaPtr)
		a.addRR(x64R9, x64R11)
		a.loadDisp32(x64R10, x64RDI, offStr16TargetPtr)
		a.loadDisp32(x64RCX, x64RDI, offStr16TargetLen)
		a.movImm64(x64R11, 4)
		innerHead := len(a.b)
		a.loadZXByteSIB(x64RAX, x64R9, x64R11)
		a.loadZXByteSIB(x64RDX, x64R10, x64R11)
		a.cmpRR(x64RAX, x64RDX)
		neByte := a.jccRel32(x64CondNE)
		a.addImm1(x64R11)
		a.cmpRR(x64R11, x64RCX)
		backInner := a.jccRel32(x64CondB)
		a.patchRel32(backInner, innerHead)

		a.patchRel32(isEq4, len(a.b))
		if q.Op == StrOpEq {
			a.movImm64(x64RAX, 1)
		} else {
			a.xorRR(x64RAX, x64RAX)
		}
		toSink = append(toSink, a.jmpRel32())

		a.patchRel32(neLen, len(a.b))
		a.patchRel32(nePfx, len(a.b))
		a.patchRel32(neByte, len(a.b))
		if q.Op == StrOpEq {
			a.xorRR(x64RAX, x64RAX)
		} else {
			a.movImm64(x64RAX, 1)
		}

	case StrOpLt, StrOpLe, StrOpGt, StrOpGe:
		var cond uint8
		switch q.Op {
		case StrOpLt:
			cond = x64CondB
		case StrOpLe:
			cond = x64CondBE
		case StrOpGt:
			cond = x64CondA
		case StrOpGe:
			cond = x64CondAE
		}

		// Prefix comparison resolves immediately on mismatch.
		a.loadDisp32(x64RAX, x64RDI, offStr16TargetPrefix)
		a.cmpRR(x64R10, x64RAX)
		pfxEq := a.jccRel32(x64CondE)
		a.setCC(cond, x64RAX)
		toSink = append(toSink, a.jmpRel32())

		a.patchRel32(pfxEq, len(a.b))
		a.cmpImm8(x64R9, StringView16MaxInline)
		rowGt12 := a.jccRel32(x64CondA)

		// Row Len <= 12: compare inline Tail against TargetTail (bytes 4..11 BE).
		a.loadDisp32(x64RCX, x64RDI, offStr16TargetTail)
		a.cmpRR(x64R11, x64RCX)
		inlineLenTie := a.jccRel32(x64CondE)
		a.setCC(cond, x64RAX)
		toSink = append(toSink, a.jmpRel32())

		a.patchRel32(inlineLenTie, len(a.b))
		a.loadDisp32(x64RCX, x64RDI, offStr16TargetLen)
		a.cmpRR(x64R9, x64RCX)
		a.setCC(cond, x64RAX)
		toSink = append(toSink, a.jmpRel32())

		// Row Len > 12 and Prefix == TargetPrefix.
		a.patchRel32(rowGt12, len(a.b))
		a.loadDisp32(x64RCX, x64RDI, offStr16TargetLen)
		a.cmpImm8(x64RCX, 4)
		lenTieNoLoad := a.jccRel32(x64CondBE)

		emitArenaBoundsCheck()

		// RCX = min(rowLen, targetLen) > 4.
		a.loadDisp32(x64RCX, x64RDI, offStr16TargetLen)
		a.cmpRR(x64R9, x64RCX)
		a.cmovCC(x64CondB, x64RCX, x64R9)
		a.loadDisp32(x64R9, x64RDI, offStr16ArenaPtr)
		a.addRR(x64R9, x64R11)
		a.loadDisp32(x64R10, x64RDI, offStr16TargetPtr)
		a.movImm64(x64R11, 4)
		innerHead := len(a.b)
		a.loadZXByteSIB(x64RAX, x64R9, x64R11)
		a.loadZXByteSIB(x64RDX, x64R10, x64R11)
		a.cmpRR(x64RAX, x64RDX)
		byteDiff := a.jccRel32(x64CondNE)
		a.addImm1(x64R11)
		a.cmpRR(x64R11, x64RCX)
		backInner := a.jccRel32(x64CondB)
		a.patchRel32(backInner, innerHead)

		// Reload rowLen for length tie-break.
		emitLoadDesc(true)
		a.loadDisp32(x64RCX, x64RDI, offStr16TargetLen)

		a.patchRel32(lenTieNoLoad, len(a.b))
		a.cmpRR(x64R9, x64RCX)
		a.setCC(cond, x64RAX)
		toSink = append(toSink, a.jmpRel32())

		a.patchRel32(byteDiff, len(a.b))
		a.setCC(cond, x64RAX)

	case StrOpPrefix:
		a.loadDisp32(x64RAX, x64RDI, offStr16TargetLen)
		a.cmpRR(x64R9, x64RAX)
		tooShort := a.jccRel32(x64CondB)

		a.testRR(x64RAX, x64RAX)
		emptyPat := a.jccRel32(x64CondE)

		// Branchless 32-bit BE prefix mask for top min(targetLen, 4) bytes.
		a.movImm64(x64RDX, 4)
		a.cmpRR(x64RAX, x64RDX)
		a.cmovCC(x64CondB, x64RDX, x64RAX) // RDX = min(targetLen, 4)
		a.shlImm(x64RDX, 3)                // RDX = min4 * 8
		a.movImm64(x64RCX, 32)
		a.subRR(x64RCX, x64RDX) // RCX = 32 - min4 * 8
		a.movImm64(x64RDX, 0xFFFFFFFF)
		a.shlCL(x64RDX)
		a.movImm64(x64RCX, 0xFFFFFFFF)
		a.andRR(x64RDX, x64RCX) // RDX = prefixMask
		a.andRR(x64RDX, x64R10) // rowPrefix & prefixMask
		a.loadDisp32(x64RCX, x64RDI, offStr16TargetPrefix)
		a.cmpRR(x64RDX, x64RCX)
		nePfx := a.jccRel32(x64CondNE)

		// Pattern length <= 4: zero tail / arena access.
		a.cmpImm8(x64RAX, 4)
		shortPatMatch := a.jccRel32(x64CondBE)

		// Check if row is inline (Len <= 12).
		a.cmpImm8(x64R9, StringView16MaxInline)
		goArena := a.jccRel32(x64CondA)

		// Inline tail prefix check: rowLen >= targetLen && 5 <= targetLen <= 12.
		a.subImm8(x64RAX, 4)
		a.shlImm(x64RAX, 3)
		a.movImm64(x64RCX, 64)
		a.subRR(x64RCX, x64RAX) // RCX = 64 - (targetLen - 4) * 8
		a.movImm64(x64RDX, -1)
		a.shlCL(x64RDX)
		a.andRR(x64RDX, x64R11)
		a.loadDisp32(x64RCX, x64RDI, offStr16TargetTail)
		a.cmpRR(x64RDX, x64RCX)
		a.setCC(x64CondE, x64RAX)
		toSink = append(toSink, a.jmpRel32())

		// Arena prefix check (rowLen > 12, targetLen > 4, rowLen >= targetLen).
		a.patchRel32(goArena, len(a.b))
		emitArenaBoundsCheck()
		a.loadDisp32(x64R9, x64RDI, offStr16ArenaPtr)
		a.addRR(x64R9, x64R11)
		a.loadDisp32(x64R10, x64RDI, offStr16TargetPtr)
		a.loadDisp32(x64RCX, x64RDI, offStr16TargetLen)
		a.movImm64(x64R11, 4)
		innerHead := len(a.b)
		a.loadZXByteSIB(x64RAX, x64R9, x64R11)
		a.loadZXByteSIB(x64RDX, x64R10, x64R11)
		a.cmpRR(x64RAX, x64RDX)
		neByte := a.jccRel32(x64CondNE)
		a.addImm1(x64R11)
		a.cmpRR(x64R11, x64RCX)
		backInner := a.jccRel32(x64CondB)
		a.patchRel32(backInner, innerHead)

		a.patchRel32(emptyPat, len(a.b))
		a.patchRel32(shortPatMatch, len(a.b))
		a.movImm64(x64RAX, 1)
		toSink = append(toSink, a.jmpRel32())

		a.patchRel32(tooShort, len(a.b))
		a.patchRel32(nePfx, len(a.b))
		a.patchRel32(neByte, len(a.b))
		a.xorRR(x64RAX, x64RAX)

	case StrOpIEq:
		a.loadDisp32(x64RAX, x64RDI, offStr16TargetLen)
		a.cmpRR(x64R9, x64RAX)
		neLen := a.jccRel32(x64CondNE)

		a.testRR(x64RAX, x64RAX)
		emptyEq := a.jccRel32(x64CondE)

		a.cmpImm8(x64R9, StringView16MaxInline)
		goArena := a.jccRel32(x64CondA)

		// Inline ASCII case-insensitive equality (1 <= rowLen == targetLen <= 12).
		a.swarLower64(x64R10, x64R10, x64RCX, x64RDX, x64R9)
		a.loadDisp32(x64RAX, x64RDI, offStr16TargetPrefix)
		a.swarLower64(x64RAX, x64RAX, x64RCX, x64RDX, x64R9)
		a.cmpRR(x64R10, x64RAX)
		nePfx := a.jccRel32(x64CondNE)

		a.loadDisp32(x64RAX, x64RDI, offStr16TargetLen)
		a.cmpImm8(x64RAX, 4)
		eqShort := a.jccRel32(x64CondBE)

		a.swarLower64(x64R11, x64R11, x64RCX, x64RDX, x64R9)
		a.loadDisp32(x64RAX, x64RDI, offStr16TargetTail)
		a.swarLower64(x64RAX, x64RAX, x64RCX, x64RDX, x64R9)
		a.cmpRR(x64R11, x64RAX)
		a.setCC(x64CondE, x64RAX)
		toSink = append(toSink, a.jmpRel32())

		// Arena ASCII case-insensitive equality (rowLen == targetLen > 12).
		a.patchRel32(goArena, len(a.b))
		emitArenaBoundsCheck()
		a.loadDisp32(x64R9, x64RDI, offStr16ArenaPtr)
		a.addRR(x64R9, x64R11)
		a.loadDisp32(x64RCX, x64RDI, offStr16TargetLen)
		a.xorRR(x64R11, x64R11)
		innerHead := len(a.b)
		a.loadZXByteSIB(x64RAX, x64R9, x64R11)
		a.asciiLowerByte(x64RAX, x64RDX)
		a.loadDisp32(x64R10, x64RDI, offStr16TargetPtr)
		a.loadZXByteSIB(x64RDX, x64R10, x64R11)
		a.asciiLowerByte(x64RDX, x64R10)
		a.cmpRR(x64RAX, x64RDX)
		neByte := a.jccRel32(x64CondNE)
		a.addImm1(x64R11)
		a.cmpRR(x64R11, x64RCX)
		backInner := a.jccRel32(x64CondB)
		a.patchRel32(backInner, innerHead)

		a.patchRel32(emptyEq, len(a.b))
		a.patchRel32(eqShort, len(a.b))
		a.movImm64(x64RAX, 1)
		toSink = append(toSink, a.jmpRel32())

		missPos := len(a.b)
		a.patchRel32(neLen, missPos)
		a.patchRel32(nePfx, missPos)
		a.patchRel32(neByte, missPos)
		a.xorRR(x64RAX, x64RAX)

	case StrOpIPrefix:
		a.loadDisp32(x64RAX, x64RDI, offStr16TargetLen)
		a.cmpRR(x64R9, x64RAX)
		tooShort := a.jccRel32(x64CondB)

		a.testRR(x64RAX, x64RAX)
		emptyPat := a.jccRel32(x64CondE)

		a.cmpImm8(x64R9, StringView16MaxInline)
		goArena := a.jccRel32(x64CondA)

		// Inline ASCII case-insensitive prefix (rowLen <= 12, 1 <= targetLen <= rowLen).
		a.swarLower64(x64R10, x64R10, x64RCX, x64RDX, x64R9)
		a.movImm64(x64RDX, 4)
		a.cmpRR(x64RAX, x64RDX)
		a.cmovCC(x64CondB, x64RDX, x64RAX)
		a.shlImm(x64RDX, 3)
		a.movImm64(x64RCX, 32)
		a.subRR(x64RCX, x64RDX)
		a.movImm64(x64RDX, 0xFFFFFFFF)
		a.shlCL(x64RDX)
		a.movImm64(x64RCX, 0xFFFFFFFF)
		a.andRR(x64RDX, x64RCX)
		a.andRR(x64R10, x64RDX)
		a.loadDisp32(x64RAX, x64RDI, offStr16TargetPrefix)
		a.swarLower64(x64RAX, x64RAX, x64RCX, x64RDX, x64R9)
		a.cmpRR(x64R10, x64RAX)
		nePfx := a.jccRel32(x64CondNE)

		a.loadDisp32(x64RAX, x64RDI, offStr16TargetLen)
		a.cmpImm8(x64RAX, 4)
		shortPat := a.jccRel32(x64CondBE)

		a.swarLower64(x64R11, x64R11, x64RCX, x64RDX, x64R9)
		a.loadDisp32(x64RAX, x64RDI, offStr16TargetLen)
		a.subImm8(x64RAX, 4)
		a.shlImm(x64RAX, 3)
		a.movImm64(x64RCX, 64)
		a.subRR(x64RCX, x64RAX)
		a.movImm64(x64RDX, -1)
		a.shlCL(x64RDX)
		a.andRR(x64R11, x64RDX)
		a.loadDisp32(x64RAX, x64RDI, offStr16TargetTail)
		a.swarLower64(x64RAX, x64RAX, x64RCX, x64RDX, x64R9)
		a.cmpRR(x64R11, x64RAX)
		a.setCC(x64CondE, x64RAX)
		toSink = append(toSink, a.jmpRel32())

		// Arena ASCII case-insensitive prefix (rowLen > 12, 1 <= targetLen <= rowLen).
		a.patchRel32(goArena, len(a.b))
		emitArenaBoundsCheck()
		a.loadDisp32(x64R9, x64RDI, offStr16ArenaPtr)
		a.addRR(x64R9, x64R11)
		a.loadDisp32(x64RCX, x64RDI, offStr16TargetLen)
		a.xorRR(x64R11, x64R11)
		innerHead := len(a.b)
		a.loadZXByteSIB(x64RAX, x64R9, x64R11)
		a.asciiLowerByte(x64RAX, x64RDX)
		a.loadDisp32(x64R10, x64RDI, offStr16TargetPtr)
		a.loadZXByteSIB(x64RDX, x64R10, x64R11)
		a.asciiLowerByte(x64RDX, x64R10)
		a.cmpRR(x64RAX, x64RDX)
		neByte := a.jccRel32(x64CondNE)
		a.addImm1(x64R11)
		a.cmpRR(x64R11, x64RCX)
		backInner := a.jccRel32(x64CondB)
		a.patchRel32(backInner, innerHead)

		a.patchRel32(emptyPat, len(a.b))
		a.patchRel32(shortPat, len(a.b))
		a.movImm64(x64RAX, 1)
		toSink = append(toSink, a.jmpRel32())

		missPos := len(a.b)
		a.patchRel32(tooShort, missPos)
		a.patchRel32(nePfx, missPos)
		a.patchRel32(neByte, missPos)
		a.xorRR(x64RAX, x64RAX)

	case StrOpContains, StrOpIContains:
		ci := q.Op == StrOpIContains
		a.loadDisp32(x64RAX, x64RDI, offStr16TargetLen)
		a.cmpRR(x64R9, x64RAX)
		tooShort := a.jccRel32(x64CondB)

		a.testRR(x64RAX, x64RAX)
		emptyPat := a.jccRel32(x64CondE)

		a.cmpImm8(x64R9, StringView16MaxInline)
		goArena := a.jccRel32(x64CondA)

		// Inline zero-loop contains check (rowLen <= 12).
		a.emitInlineContainsAMD64(ci)
		toSink = append(toSink, a.jmpRel32())

		// Arena single flattened loop (rowLen > 12, 1 <= targetLen <= rowLen).
		// R11 = step (0..bound-1, immutable in body), RCX = bound (immutable in body),
		// R9 = packed (j << 32) | pos, RAX/RDX/R10 = scratch.
		a.patchRel32(goArena, len(a.b))
		emitArenaBoundsCheck()
		a.loadDisp32(x64RCX, x64RDI, offStr16TargetLen)
		a.movRR(x64RAX, x64R9)
		a.subRR(x64RAX, x64RCX)  // maxStart = rowLen - tgtLen
		a.addImm1(x64RAX)        // maxStart + 1
		a.imulRR(x64RCX, x64RAX) // RCX = bound
		a.xorRR(x64R11, x64R11)  // step = 0
		a.xorRR(x64R9, x64R9)    // pos = 0, j = 0

		innerHead := len(a.b)
		// Load hb = arena[rowTail + pos + j] into RAX.
		a.loadDisp32(x64R10, x64RDI, offStr16ColPtr)
		a.movRR(x64RAX, x64RSI)
		a.shlImm(x64RAX, 4)
		a.addRR(x64R10, x64RAX)
		a.loadQDisp8(x64RDX, x64R10, 8) // rowTail
		a.loadDisp32(x64R10, x64RDI, offStr16ArenaPtr)
		a.addRR(x64R10, x64RDX) // R10 = arenaPtr + rowTail (s16ProvArenaElem)
		a.movImm64(x64RDX, 0xFFFFFFFF)
		a.andRR(x64RDX, x64R9) // pos
		a.movRR(x64RAX, x64R9)
		a.shrImm(x64RAX, 32)    // j
		a.addRR(x64RDX, x64RAX) // pos + j
		a.loadZXByteSIB(x64RAX, x64R10, x64RDX)
		if ci {
			a.asciiLowerByte(x64RAX, x64RDX)
		}
		// Load nb = target[j] into RDX.
		a.loadDisp32(x64R10, x64RDI, offStr16TargetPtr)
		a.movRR(x64RDX, x64R9)
		a.shrImm(x64RDX, 32) // j
		a.loadZXByteSIB(x64RDX, x64R10, x64RDX)
		if ci {
			a.asciiLowerByte(x64RDX, x64R10)
		}
		a.cmpRR(x64RAX, x64RDX)
		byteNe := a.jccRel32(x64CondNE)

		// Byte matched: j++; if j == tgtLen -> HIT.
		a.movImm64(x64R10, 1<<32)
		a.addRR(x64R9, x64R10)
		a.movRR(x64RAX, x64R9)
		a.shrImm(x64RAX, 32)
		a.loadDisp32(x64RDX, x64RDI, offStr16TargetLen)
		a.cmpRR(x64RAX, x64RDX)
		foundHit := a.jccRel32(x64CondE)
		toTail := a.jmpRel32()

		// Byte mismatched: j = 0; pos++; if pos > maxStart -> MISS.
		a.patchRel32(byteNe, len(a.b))
		a.movImm64(x64RDX, 0xFFFFFFFF)
		a.andRR(x64R9, x64RDX)
		a.addImm1(x64R9)
		a.loadDisp32(x64R10, x64RDI, offStr16ColPtr)
		a.movRR(x64RAX, x64RSI)
		a.shlImm(x64RAX, 4)
		a.addRR(x64R10, x64RAX)
		a.loadWDisp8(x64RAX, x64R10, 0) // rowLen
		a.loadDisp32(x64RDX, x64RDI, offStr16TargetLen)
		a.subRR(x64RAX, x64RDX) // maxStart
		a.cmpRR(x64R9, x64RAX)
		exhausted := a.jccRel32(x64CondA)

		a.patchRel32(toTail, len(a.b))
		a.addImm1(x64R11)
		a.cmpRR(x64R11, x64RCX)
		backInner := a.jccRel32(x64CondB)
		a.patchRel32(backInner, innerHead)

		a.patchRel32(exhausted, len(a.b))
		a.xorRR(x64RAX, x64RAX)
		toSink = append(toSink, a.jmpRel32())

		a.patchRel32(foundHit, len(a.b))
		a.patchRel32(emptyPat, len(a.b))
		a.movImm64(x64RAX, 1)
		toSink = append(toSink, a.jmpRel32())

		a.patchRel32(tooShort, len(a.b))
		a.xorRR(x64RAX, x64RAX)
	}

	// Sink (RAX in {0, 1}), strictly branchless.
	sinkPos := len(a.b)
	for _, j := range toSink {
		a.patchRel32(j, sinkPos)
	}
	switch q.Sink {
	case SinkCount:
		a.loadDisp32(x64RCX, x64RDI, offStr16OutCount)
		a.addRR(x64RCX, x64RAX)
		a.storeDisp32(x64RDI, x64RCX, offStr16OutCount)
	case SinkFilterIndices:
		a.loadDisp32(x64R9, x64RDI, offStr16OutCount)
		a.loadDisp32(x64R10, x64RDI, offStr16RowBase)
		a.addRR(x64R10, x64RSI)
		a.loadDisp32(x64R11, x64RDI, offStr16OutIndicesPtr)
		a.storeWIdx4(x64R11, x64R9, x64R10)
		a.addRR(x64R9, x64RAX)
		a.storeDisp32(x64RDI, x64R9, offStr16OutCount)
	case SinkFilterBitmask:
		a.movRR(x64RDX, x64RSI)
		a.shrImm(x64RDX, 6)
		a.loadDisp32(x64R11, x64RDI, offStr16OutBitmaskPtr)
		a.loadIdx8(x64R9, x64R11, x64RDX)
		a.movRR(x64RCX, x64RSI)
		a.movRR(x64R10, x64RAX)
		a.shlCL(x64R10)
		a.orRR(x64R9, x64R10)
		a.storeIdx8(x64R11, x64RDX, x64R9)
		a.loadDisp32(x64RCX, x64RDI, offStr16OutCount)
		a.addRR(x64RCX, x64RAX)
		a.storeDisp32(x64RDI, x64RCX, offStr16OutCount)
	}

	// Outer loop tail: strict monotone advance ADD RSI, 1; CMP RSI, R8; JB outerHead.
	nextRow := len(a.b)
	if skipNull >= 0 {
		a.patchRel32(skipNull, nextRow)
	}
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	backOuter := a.jccRel32(x64CondB)
	a.patchRel32(backOuter, outerHead)

	if len(oobBranches) > 0 {
		donePos := a.jmpRel32()

		// Fail-closed OOB exit: set OOBFlag = 1 and return.
		oobPos := len(a.b)
		for _, j := range oobBranches {
			a.patchRel32(j, oobPos)
		}
		a.movImm64(x64RAX, 1)
		a.storeDisp32(x64RDI, x64RAX, offStr16OOBFlag)

		endPos := len(a.b)
		a.patchRel32(donePos, endPos)
	}
	endPos := len(a.b)
	a.patchRel32(earlyRet, endPos)
	a.emit(0xC3) // RET

	return a.finalize(VerifyAMD64StrView16Code, "amd64_strview16")
}

// VerifyAMD64StrView16Code statically decodes and validates every x86-64
// instruction emitted by EmitAMD64StrView16 before executable mapping.
//
// Enforces:
//   - Strict caller-saved GPR allowlist {RAX, RCX, RDX, RSI, RDI(read-only), R8..R11}.
//   - Zero syscalls, traps, calls, indirect branches, early RET, VEX, or unknown ops.
//   - Exact instruction-boundary CFG target validation.
//   - Field-precise pointer-provenance taint proof against strView16Args pointer
//     fields (read-only inputs, writable only OutCount/OOBFlag/OutIndices/OutBitmask).
//   - Strict loop-termination proof for both outer row loop and inner arena loop
//     (at most 2 backward conditional JB branches, strict +1 counter advance,
//     disjoint counters, immutable upper bounds).
func VerifyAMD64StrView16Code(code []byte) error {
	if len(code) == 0 {
		return fmt.Errorf("%w: empty AMD64 strview16 stream", ErrVerifyRejected)
	}
	if code[len(code)-1] != 0xC3 {
		return fmt.Errorf("%w: AMD64 strview16 stream must end with RET", ErrVerifyRejected)
	}

	type s16X64Kind uint8
	const (
		kNone s16X64Kind = iota
		kJMP
		kJcc
		kMovImm
		kMovRR
		kAddRR
		kALU
		kCmpRR
		kAddImm1
		kLoadArgs
		kStoreArgs
		kLoadWDisp8
		kLoadQDisp8
		kLoadZXByteSIB
		kLoadIdx8
		kStoreIdx8
		kStoreWIdx4
	)
	type s16X64Inst struct {
		pc     int
		next   int
		target int
		kind   s16X64Kind
		dst    uint8
		src    uint8
		idx    uint8
		off    uint32
		disp8  int8
		cond   uint8
		isBack bool
	}

	end := len(code) - 1
	validTarget := make([]bool, len(code))
	offsetToIdx := make([]int, len(code))
	for i := range offsetToIdx {
		offsetToIdx[i] = -1
	}
	validTarget[end] = true

	var insts []s16X64Inst
	checkReg := func(pc int, r uint8) error {
		if !x64AllowedReg(r) {
			return fmt.Errorf("%w: pc=%d uses forbidden GPR %d", ErrVerifyRejected, pc, r)
		}
		return nil
	}
	checkWrite := func(pc int, r uint8) error {
		if err := checkReg(pc, r); err != nil {
			return err
		}
		if r == x64RDI {
			return fmt.Errorf("%w: pc=%d modifies immutable argsPtr RDI", ErrVerifyRejected, pc)
		}
		return nil
	}

	pos := 0
	for pos < end {
		start := pos
		validTarget[start] = true
		offsetToIdx[start] = len(insts)
		b0 := code[pos]

		// JMP rel32
		if b0 == 0xE9 {
			if pos+5 > end {
				return fmt.Errorf("%w: pc=%d truncated JMP rel32", ErrVerifyRejected, start)
			}
			rel := int32(binary.LittleEndian.Uint32(code[pos+1 : pos+5]))
			target := pos + 5 + int(rel)
			if target < 0 || target > end {
				return fmt.Errorf("%w: pc=%d JMP target %d out of range", ErrVerifyRejected, start, target)
			}
			if target <= start {
				return fmt.Errorf("%w: pc=%d backward unconditional JMP forbidden", ErrVerifyRejected, start)
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos + 5, target: target, kind: kJMP})
			pos += 5
			continue
		}

		// Jcc rel32
		if b0 == 0x0F && pos+6 <= end && (code[pos+1]&0xF0) == 0x80 {
			cond := code[pos+1] & 0x0F
			rel := int32(binary.LittleEndian.Uint32(code[pos+2 : pos+6]))
			target := pos + 6 + int(rel)
			if target < 0 || target > end {
				return fmt.Errorf("%w: pc=%d Jcc target %d out of range", ErrVerifyRejected, start, target)
			}
			isBack := target <= start
			insts = append(insts, s16X64Inst{pc: start, next: pos + 6, target: target, kind: kJcc, cond: cond, isBack: isBack})
			pos += 6
			continue
		}

		// Must have REX prefix (0x40..0x4F) for all remaining emitted ops.
		if b0 < 0x40 || b0 > 0x4F {
			return fmt.Errorf("%w: pc=%d unexpected/forbidden opcode %#02x", ErrVerifyRejected, start, b0)
		}
		rexW := (b0 >> 3) & 1
		rexR := ((b0 >> 2) & 1) << 3
		rexX := ((b0 >> 1) & 1) << 3
		rexB := (b0 & 1) << 3
		pos++
		if pos >= end {
			return fmt.Errorf("%w: pc=%d truncated after REX", ErrVerifyRejected, start)
		}
		op := code[pos]
		pos++

		// MOV r64, imm64
		if rexW == 1 && op >= 0xB8 && op <= 0xBF {
			if pos+8 > end {
				return fmt.Errorf("%w: pc=%d truncated MOV imm64", ErrVerifyRejected, start)
			}
			rd := (op - 0xB8) | rexB
			if err := checkWrite(start, rd); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos + 8, kind: kMovImm, dst: rd})
			pos += 8
			continue
		}

		if pos >= end {
			return fmt.Errorf("%w: pc=%d truncated ModRM", ErrVerifyRejected, start)
		}
		mrm := code[pos]
		pos++
		mod := mrm >> 6
		reg := ((mrm >> 3) & 7) | rexR
		rm := (mrm & 7) | rexB

		switch {
		// MOV r64, [base+disp32]
		case rexW == 1 && op == 0x8B && mod == 2:
			if pos+4 > end {
				return fmt.Errorf("%w: pc=%d truncated load disp32", ErrVerifyRejected, start)
			}
			if (rm & 7) == 4 {
				return fmt.Errorf("%w: pc=%d unexpected SIB in load disp32", ErrVerifyRejected, start)
			}
			disp := binary.LittleEndian.Uint32(code[pos : pos+4])
			pos += 4
			if err := checkWrite(start, reg); err != nil {
				return err
			}
			if err := checkReg(start, rm); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kLoadArgs, dst: reg, src: rm, off: disp})

		// MOV [base+disp32], r64
		case rexW == 1 && op == 0x89 && mod == 2:
			if pos+4 > end {
				return fmt.Errorf("%w: pc=%d truncated store disp32", ErrVerifyRejected, start)
			}
			if (rm & 7) == 4 {
				return fmt.Errorf("%w: pc=%d unexpected SIB in store disp32", ErrVerifyRejected, start)
			}
			disp := binary.LittleEndian.Uint32(code[pos : pos+4])
			pos += 4
			if err := checkReg(start, reg); err != nil {
				return err
			}
			if err := checkReg(start, rm); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kStoreArgs, dst: rm, src: reg, off: disp})

		// MOV r32, [base+disp8] (zero-extending)
		case rexW == 0 && op == 0x8B && mod == 1:
			if pos+1 > end {
				return fmt.Errorf("%w: pc=%d truncated loadW disp8", ErrVerifyRejected, start)
			}
			if (rm & 7) == 4 {
				return fmt.Errorf("%w: pc=%d unexpected SIB in loadW disp8", ErrVerifyRejected, start)
			}
			disp := int8(code[pos])
			pos++
			if err := checkWrite(start, reg); err != nil {
				return err
			}
			if err := checkReg(start, rm); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kLoadWDisp8, dst: reg, src: rm, disp8: disp})

		// MOV r64, [base+disp8]
		case rexW == 1 && op == 0x8B && mod == 1:
			if pos+1 > end {
				return fmt.Errorf("%w: pc=%d truncated loadQ disp8", ErrVerifyRejected, start)
			}
			if (rm & 7) == 4 {
				return fmt.Errorf("%w: pc=%d unexpected SIB in loadQ disp8", ErrVerifyRejected, start)
			}
			disp := int8(code[pos])
			pos++
			if err := checkWrite(start, reg); err != nil {
				return err
			}
			if err := checkReg(start, rm); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kLoadQDisp8, dst: reg, src: rm, disp8: disp})

		// MOV r64, [base+idx*8]
		case rexW == 1 && op == 0x8B && mod == 0 && (rm&7) == 4:
			if pos+1 > end {
				return fmt.Errorf("%w: pc=%d truncated SIB loadIdx8", ErrVerifyRejected, start)
			}
			sib := code[pos]
			pos++
			scale := sib >> 6
			idx := ((sib >> 3) & 7) | rexX
			base := (sib & 7) | rexB
			if scale != 3 {
				return fmt.Errorf("%w: pc=%d loadIdx8 invalid scale %d", ErrVerifyRejected, start, scale)
			}
			if err := checkWrite(start, reg); err != nil {
				return err
			}
			if err := checkReg(start, base); err != nil {
				return err
			}
			if err := checkReg(start, idx); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kLoadIdx8, dst: reg, src: base, idx: idx})

		// MOV [base+idx*8], r64
		case rexW == 1 && op == 0x89 && mod == 0 && (rm&7) == 4:
			if pos+1 > end {
				return fmt.Errorf("%w: pc=%d truncated SIB storeIdx8", ErrVerifyRejected, start)
			}
			sib := code[pos]
			pos++
			scale := sib >> 6
			idx := ((sib >> 3) & 7) | rexX
			base := (sib & 7) | rexB
			if scale != 3 {
				return fmt.Errorf("%w: pc=%d storeIdx8 invalid scale %d", ErrVerifyRejected, start, scale)
			}
			if err := checkReg(start, reg); err != nil {
				return err
			}
			if err := checkReg(start, base); err != nil {
				return err
			}
			if err := checkReg(start, idx); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kStoreIdx8, dst: base, idx: idx, src: reg})

		// MOV dword [base+idx*4], r32
		case rexW == 0 && op == 0x89 && mod == 0 && (rm&7) == 4:
			if pos+1 > end {
				return fmt.Errorf("%w: pc=%d truncated SIB storeWIdx4", ErrVerifyRejected, start)
			}
			sib := code[pos]
			pos++
			scale := sib >> 6
			idx := ((sib >> 3) & 7) | rexX
			base := (sib & 7) | rexB
			if scale != 2 {
				return fmt.Errorf("%w: pc=%d storeWIdx4 invalid scale %d", ErrVerifyRejected, start, scale)
			}
			if err := checkReg(start, reg); err != nil {
				return err
			}
			if err := checkReg(start, base); err != nil {
				return err
			}
			if err := checkReg(start, idx); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kStoreWIdx4, dst: base, idx: idx, src: reg})

		// MOV r64, r64
		case rexW == 1 && op == 0x89 && mod == 3:
			if err := checkWrite(start, rm); err != nil {
				return err
			}
			if err := checkReg(start, reg); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kMovRR, dst: rm, src: reg})

		// ADD r64, r64
		case rexW == 1 && op == 0x01 && mod == 3:
			if err := checkWrite(start, rm); err != nil {
				return err
			}
			if err := checkReg(start, reg); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kAddRR, dst: rm, src: reg})

		// SUB / AND / OR / XOR r64, r64
		case rexW == 1 && (op == 0x29 || op == 0x21 || op == 0x09 || op == 0x31) && mod == 3:
			if err := checkWrite(start, rm); err != nil {
				return err
			}
			if err := checkReg(start, reg); err != nil {
				return err
			}
			if op == 0x31 && rm == reg {
				insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kMovImm, dst: rm})
			} else {
				insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kALU, dst: rm, src: reg})
			}

		// CMP r64, r64
		case rexW == 1 && op == 0x39 && mod == 3:
			if err := checkReg(start, rm); err != nil {
				return err
			}
			if err := checkReg(start, reg); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kCmpRR, dst: rm, src: reg})

		// TEST r64, r64
		case rexW == 1 && op == 0x85 && mod == 3:
			if err := checkReg(start, rm); err != nil {
				return err
			}
			if err := checkReg(start, reg); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kNone})

		// ADD/SUB/CMP r64, imm8
		case rexW == 1 && op == 0x83 && mod == 3:
			if pos+1 > end {
				return fmt.Errorf("%w: pc=%d truncated 0x83 imm8", ErrVerifyRejected, start)
			}
			imm := code[pos]
			pos++
			switch (mrm >> 3) & 7 {
			case 0: // ADD
				if err := checkWrite(start, rm); err != nil {
					return err
				}
				if imm == 1 {
					insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kAddImm1, dst: rm})
				} else {
					insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kALU, dst: rm, src: rm})
				}
			case 5: // SUB
				if err := checkWrite(start, rm); err != nil {
					return err
				}
				insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kALU, dst: rm, src: rm})
			case 7: // CMP
				if err := checkReg(start, rm); err != nil {
					return err
				}
				insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kNone})
			default:
				return fmt.Errorf("%w: pc=%d disallowed 0x83 /%d", ErrVerifyRejected, start, (mrm>>3)&7)
			}

		// SHL / SHR r64, imm8
		case rexW == 1 && op == 0xC1 && mod == 3:
			if pos+1 > end {
				return fmt.Errorf("%w: pc=%d truncated 0xC1 imm8", ErrVerifyRejected, start)
			}
			pos++
			subOp := (mrm >> 3) & 7
			if subOp != 4 && subOp != 5 {
				return fmt.Errorf("%w: pc=%d disallowed 0xC1 /%d", ErrVerifyRejected, start, subOp)
			}
			if err := checkWrite(start, rm); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kALU, dst: rm, src: rm})

		// SHL / SHR r64, CL
		case rexW == 1 && op == 0xD3 && mod == 3:
			subOp := (mrm >> 3) & 7
			if subOp != 4 && subOp != 5 {
				return fmt.Errorf("%w: pc=%d disallowed 0xD3 /%d", ErrVerifyRejected, start, subOp)
			}
			if err := checkWrite(start, rm); err != nil {
				return err
			}
			insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kALU, dst: rm, src: x64RCX})

		// Two-byte 0x0F opcodes: SETcc, MOVZX, CMOVcc
		case op == 0x0F:
			// Re-read: `mrm` was actually op2!
			op2 := mrm
			if pos >= end {
				return fmt.Errorf("%w: pc=%d truncated 0x0F ModRM", ErrVerifyRejected, start)
			}
			mrm2 := code[pos]
			pos++
			mod2 := mrm2 >> 6
			reg2 := ((mrm2 >> 3) & 7) | rexR
			rm2 := (mrm2 & 7) | rexB

			switch {
			// SETcc r8
			case rexW == 0 && (op2&0xF0) == 0x90 && mod2 == 3:
				if err := checkWrite(start, rm2); err != nil {
					return err
				}
				insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kMovImm, dst: rm2})

			// MOVZX r32, r8
			case rexW == 0 && op2 == 0xB6 && mod2 == 3:
				if err := checkWrite(start, reg2); err != nil {
					return err
				}
				if err := checkReg(start, rm2); err != nil {
					return err
				}
				insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kMovImm, dst: reg2})

			// MOVZX r64, byte ptr [base+idx]
			case rexW == 1 && op2 == 0xB6 && mod2 == 0 && (rm2&7) == 4:
				if pos+1 > end {
					return fmt.Errorf("%w: pc=%d truncated SIB movzx byte", ErrVerifyRejected, start)
				}
				sib := code[pos]
				pos++
				scale := sib >> 6
				idx := ((sib >> 3) & 7) | rexX
				base := (sib & 7) | rexB
				if scale != 0 {
					return fmt.Errorf("%w: pc=%d movzx byte invalid scale %d", ErrVerifyRejected, start, scale)
				}
				if err := checkWrite(start, reg2); err != nil {
					return err
				}
				if err := checkReg(start, base); err != nil {
					return err
				}
				if err := checkReg(start, idx); err != nil {
					return err
				}
				insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kLoadZXByteSIB, dst: reg2, src: base, idx: idx})

			// CMOVcc / IMUL r64, r64
			case rexW == 1 && ((op2&0xF0) == 0x40 || op2 == 0xAF) && mod2 == 3:
				if err := checkWrite(start, reg2); err != nil {
					return err
				}
				if err := checkReg(start, rm2); err != nil {
					return err
				}
				insts = append(insts, s16X64Inst{pc: start, next: pos, kind: kALU, dst: reg2, src: rm2})

			default:
				return fmt.Errorf("%w: pc=%d disallowed 0x0F %#02x opcode", ErrVerifyRejected, start, op2)
			}

		default:
			return fmt.Errorf("%w: pc=%d unknown/disallowed AMD64 opcode %#02x", ErrVerifyRejected, start, op)
		}
	}

	// Validate all branch targets land on exact instruction boundaries.
	type backEdge struct {
		idxPos int
		target int
		idxReg uint8
		bndReg uint8
	}
	var backs []backEdge
	for i, ins := range insts {
		if ins.kind == kJMP || ins.kind == kJcc {
			if !validTarget[ins.target] {
				return fmt.Errorf("%w: pc=%d branch target %d not on instruction boundary", ErrVerifyRejected, ins.pc, ins.target)
			}
			if ins.isBack {
				if ins.cond != x64CondB {
					return fmt.Errorf("%w: pc=%d backward branch must use JB (got cond=%#x)", ErrVerifyRejected, ins.pc, ins.cond)
				}
				if i < 2 {
					return fmt.Errorf("%w: pc=%d unguarded backward branch", ErrVerifyRejected, ins.pc)
				}
				inc := insts[i-2]
				cmp := insts[i-1]
				if inc.kind != kAddImm1 {
					return fmt.Errorf("%w: pc=%d backward branch missing ADD idx, 1", ErrVerifyRejected, ins.pc)
				}
				if cmp.kind != kCmpRR || cmp.dst != inc.dst || cmp.src == inc.dst {
					return fmt.Errorf("%w: pc=%d backward branch missing CMP idx, bound", ErrVerifyRejected, ins.pc)
				}
				tIdx := offsetToIdx[ins.target]
				if tIdx < 0 || tIdx >= i-2 {
					return fmt.Errorf("%w: pc=%d degenerate backward loop", ErrVerifyRejected, ins.pc)
				}
				backs = append(backs, backEdge{idxPos: i, target: tIdx, idxReg: inc.dst, bndReg: cmp.src})
			}
		}
	}

	if len(backs) > 2 {
		return fmt.Errorf("%w: %d backward branches exceed limit 2", ErrVerifyRejected, len(backs))
	}
	for i, be := range backs {
		for p := be.target; p < be.idxPos-2; p++ {
			ins := insts[p]
			writesReg := func(r uint8) bool {
				switch ins.kind {
				case kMovImm, kMovRR, kAddRR, kALU, kAddImm1, kLoadArgs, kLoadWDisp8, kLoadQDisp8, kLoadZXByteSIB, kLoadIdx8:
					return ins.dst == r
				}
				return false
			}
			if writesReg(be.idxReg) {
				return fmt.Errorf("%w: pc=%d modifies loop counter %d inside loop", ErrVerifyRejected, ins.pc, be.idxReg)
			}
			if writesReg(be.bndReg) {
				return fmt.Errorf("%w: pc=%d modifies loop bound %d inside loop", ErrVerifyRejected, ins.pc, be.bndReg)
			}
		}
		for j := i + 1; j < len(backs); j++ {
			if be.idxReg == backs[j].idxReg {
				return fmt.Errorf("%w: nested/multiple loops share counter %d", ErrVerifyRejected, be.idxReg)
			}
		}
	}

	// Field-precise pointer-provenance taint fixed-point analysis.
	type regState [16]uint8
	n := len(insts)
	if n == 0 {
		return fmt.Errorf("%w: empty AMD64 instruction list", ErrVerifyRejected)
	}
	states := make([]regState, n)
	visited := make([]bool, n)
	var initState regState
	initState[x64RDI] = s16ProvArgs
	states[0] = initState
	visited[0] = true

	propagate := func(dstIdx int, st regState) bool {
		if dstIdx < 0 || dstIdx >= n {
			return false
		}
		if !visited[dstIdx] {
			states[dstIdx] = st
			visited[dstIdx] = true
			return true
		}
		changed := false
		for r := range 16 {
			merged := s16JoinProv(states[dstIdx][r], st[r])
			if merged != states[dstIdx][r] {
				states[dstIdx][r] = merged
				changed = true
			}
		}
		return changed
	}

	targetIdx := func(off int) int {
		if off == end {
			return -1
		}
		return offsetToIdx[off]
	}

	changed := true
	for iter := 0; changed; iter++ {
		if iter > n*16+16 {
			return fmt.Errorf("%w: AMD64 provenance analysis failed to converge", ErrVerifyRejected)
		}
		changed = false
		for i := 0; i < n; i++ {
			if !visited[i] {
				continue
			}
			st := states[i]
			ins := insts[i]
			switch ins.kind {
			case kJMP:
				if propagate(targetIdx(ins.target), st) {
					changed = true
				}
			case kJcc:
				if propagate(targetIdx(ins.target), st) {
					changed = true
				}
				if propagate(i+1, st) {
					changed = true
				}
			case kMovImm, kLoadWDisp8, kLoadQDisp8, kLoadZXByteSIB, kLoadIdx8:
				st[ins.dst] = s16ProvNone
				if propagate(i+1, st) {
					changed = true
				}
			case kMovRR:
				st[ins.dst] = st[ins.src]
				if propagate(i+1, st) {
					changed = true
				}
			case kAddRR:
				pd, ps := st[ins.dst], st[ins.src]
				switch {
				case pd == s16ProvNone && ps == s16ProvNone:
					st[ins.dst] = s16ProvNone
				case (pd == s16ProvColPtr && ps == s16ProvNone) || (pd == s16ProvNone && ps == s16ProvColPtr):
					st[ins.dst] = s16ProvColElem
				case (pd == s16ProvArenaPtr && ps == s16ProvNone) || (pd == s16ProvNone && ps == s16ProvArenaPtr):
					st[ins.dst] = s16ProvArenaElem
				default:
					st[ins.dst] = s16ProvConflict
				}
				if propagate(i+1, st) {
					changed = true
				}
			case kALU, kAddImm1:
				if st[ins.dst] == s16ProvNone && st[ins.src] == s16ProvNone {
					st[ins.dst] = s16ProvNone
				} else {
					st[ins.dst] = s16ProvConflict
				}
				if propagate(i+1, st) {
					changed = true
				}
			case kLoadArgs:
				if st[ins.src] == s16ProvArgs {
					if pt, ok := isStrView16ArgsPtrOff(ins.off); ok {
						st[ins.dst] = pt
					} else {
						st[ins.dst] = s16ProvNone
					}
				} else {
					st[ins.dst] = s16ProvNone
				}
				if propagate(i+1, st) {
					changed = true
				}
			case kNone, kCmpRR, kStoreArgs, kStoreIdx8, kStoreWIdx4:
				if propagate(i+1, st) {
					changed = true
				}
			}
		}
	}

	// Verify every memory access against converged provenance state.
	for i, ins := range insts {
		isMem := ins.kind == kLoadArgs || ins.kind == kStoreArgs || ins.kind == kLoadWDisp8 ||
			ins.kind == kLoadQDisp8 || ins.kind == kLoadZXByteSIB || ins.kind == kLoadIdx8 ||
			ins.kind == kStoreIdx8 || ins.kind == kStoreWIdx4
		if !isMem {
			continue
		}
		if !visited[i] {
			return fmt.Errorf("%w: pc=%d unreachable memory instruction forbidden", ErrVerifyRejected, ins.pc)
		}
		st := states[i]
		switch ins.kind {
		case kLoadArgs:
			if st[ins.src] != s16ProvArgs || !isStrView16ArgsReadOff(ins.off) {
				return fmt.Errorf("%w: pc=%d forbidden load [%d+%d] (prov=%d)", ErrVerifyRejected, ins.pc, ins.src, ins.off, st[ins.src])
			}
		case kStoreArgs:
			if st[ins.dst] != s16ProvArgs || !isStrView16ArgsWriteOff(ins.off) {
				return fmt.Errorf("%w: pc=%d forbidden store [%d+%d] (prov=%d)", ErrVerifyRejected, ins.pc, ins.dst, ins.off, st[ins.dst])
			}
			if st[ins.src] != s16ProvNone {
				return fmt.Errorf("%w: pc=%d store leaks pointer reg %d into args", ErrVerifyRejected, ins.pc, ins.src)
			}
		case kLoadWDisp8:
			if st[ins.src] != s16ProvColElem || (ins.disp8 != 0 && ins.disp8 != 4) {
				return fmt.Errorf("%w: pc=%d forbidden loadW [%d+%d] (prov=%d)", ErrVerifyRejected, ins.pc, ins.src, ins.disp8, st[ins.src])
			}
		case kLoadQDisp8:
			if st[ins.src] != s16ProvColElem || ins.disp8 != 8 {
				return fmt.Errorf("%w: pc=%d forbidden loadQ [%d+%d] (prov=%d)", ErrVerifyRejected, ins.pc, ins.src, ins.disp8, st[ins.src])
			}
		case kLoadZXByteSIB:
			if (st[ins.src] != s16ProvArenaElem && st[ins.src] != s16ProvTargetPtr) || st[ins.idx] != s16ProvNone {
				return fmt.Errorf("%w: pc=%d forbidden movzx byte [%d+%d] (prov=%d,%d)", ErrVerifyRejected, ins.pc, ins.src, ins.idx, st[ins.src], st[ins.idx])
			}
		case kLoadIdx8:
			if (st[ins.src] != s16ProvNullsPtr && st[ins.src] != s16ProvOutMaskPtr) || st[ins.idx] != s16ProvNone {
				return fmt.Errorf("%w: pc=%d forbidden loadIdx8 [%d+%d*8] (prov=%d,%d)", ErrVerifyRejected, ins.pc, ins.src, ins.idx, st[ins.src], st[ins.idx])
			}
		case kStoreIdx8:
			if st[ins.dst] != s16ProvOutMaskPtr || st[ins.idx] != s16ProvNone || st[ins.src] != s16ProvNone {
				return fmt.Errorf("%w: pc=%d forbidden storeIdx8 [%d+%d*8] (prov=%d)", ErrVerifyRejected, ins.pc, ins.dst, ins.idx, st[ins.dst])
			}
		case kStoreWIdx4:
			if st[ins.dst] != s16ProvOutIdxPtr || st[ins.idx] != s16ProvNone || st[ins.src] != s16ProvNone {
				return fmt.Errorf("%w: pc=%d forbidden storeWIdx4 [%d+%d*4] (prov=%d)", ErrVerifyRejected, ins.pc, ins.dst, ins.idx, st[ins.dst])
			}
		}
	}

	return nil
}
