package exprjit

import (
	"encoding/binary"
	"fmt"
)

// AMD64 Int128 register discipline (caller-saved {RAX, RCX, RDX, RSI, RDI, R8..R11}):
//
//	RDI = argsPtr (*int128Args, immutable)
//	RSI = rowIdx (loop counter, strictly incremented by 1)
//	R8  = rowCount (loop bound)
//	RAX, RCX, RDX, R9, R10, R11 = scratch (in SinkHashGroupSum: R10=step, R11=slot)
func (a *x64Asm) adcRR(rd, rs uint8) { a.emit(rex(1, rs, 0, rd), 0x11, modrm(3, rs, rd)) }
func (a *x64Asm) sbbRR(rd, rs uint8) { a.emit(rex(1, rs, 0, rd), 0x19, modrm(3, rs, rd)) }

func (a *x64Asm) emitI128LoadCol(loReg, hiReg, ptrReg uint8) {
	a.movRR(loReg, x64RSI)
	a.shlImm(loReg, 4)
	a.loadDisp32(ptrReg, x64RDI, offI128ColPtr)
	a.addRR(ptrReg, loReg)
	a.loadDisp32(loReg, ptrReg, 0)
	a.loadDisp32(hiReg, ptrReg, 8)
}

func (a *x64Asm) emitI128CmpSetCC(dst, aLo, aHi, bLo, bHi, tmp, cond uint8) {
	a.movRR(tmp, aLo)
	a.subRR(tmp, bLo)
	a.movRR(tmp, aHi)
	a.sbbRR(tmp, bHi)
	a.setCC(cond, dst)
}

func (a *x64Asm) emitI128Pred(q Int128Query) {
	// Expects xLo in RAX, xHi in RCX. Writes pass (0/1) into R10.
	ltCond := x64CondL
	geCond := x64CondGE
	if q.Unsigned {
		ltCond = x64CondB
		geCond = x64CondAE
	}
	switch q.Op {
	case Int128OpNone:
		a.movImm64(x64R10, 1)
	case Int128OpEq, Int128OpNe:
		a.loadDisp32(x64RDX, x64RDI, offI128ParamALo)
		a.loadDisp32(x64R9, x64RDI, offI128ParamAHi)
		a.movRR(x64R10, x64RAX)
		a.xorRR(x64R10, x64RDX)
		a.movRR(x64R11, x64RCX)
		a.xorRR(x64R11, x64R9)
		a.orRR(x64R10, x64R11)
		a.testRR(x64R10, x64R10)
		if q.Op == Int128OpEq {
			a.setCC(x64CondE, x64R10)
		} else {
			a.setCC(x64CondNE, x64R10)
		}
	case Int128OpLt:
		a.loadDisp32(x64RDX, x64RDI, offI128ParamALo)
		a.loadDisp32(x64R9, x64RDI, offI128ParamAHi)
		a.emitI128CmpSetCC(x64R10, x64RAX, x64RCX, x64RDX, x64R9, x64R11, ltCond)
	case Int128OpGe:
		a.loadDisp32(x64RDX, x64RDI, offI128ParamALo)
		a.loadDisp32(x64R9, x64RDI, offI128ParamAHi)
		a.emitI128CmpSetCC(x64R10, x64RAX, x64RCX, x64RDX, x64R9, x64R11, geCond)
	case Int128OpGt:
		// x > a  <==>  a < x
		a.loadDisp32(x64RDX, x64RDI, offI128ParamALo)
		a.loadDisp32(x64R9, x64RDI, offI128ParamAHi)
		a.emitI128CmpSetCC(x64R10, x64RDX, x64R9, x64RAX, x64RCX, x64R11, ltCond)
	case Int128OpLe:
		// x <= a  <==>  a >= x
		a.loadDisp32(x64RDX, x64RDI, offI128ParamALo)
		a.loadDisp32(x64R9, x64RDI, offI128ParamAHi)
		a.emitI128CmpSetCC(x64R10, x64RDX, x64R9, x64RAX, x64RCX, x64R11, geCond)
	case Int128OpBetween:
		// x >= a && b >= x
		a.loadDisp32(x64RDX, x64RDI, offI128ParamALo)
		a.loadDisp32(x64R9, x64RDI, offI128ParamAHi)
		a.emitI128CmpSetCC(x64R10, x64RAX, x64RCX, x64RDX, x64R9, x64R11, geCond)
		a.loadDisp32(x64RDX, x64RDI, offI128ParamBLo)
		a.loadDisp32(x64R9, x64RDI, offI128ParamBHi)
		a.emitI128CmpSetCC(x64RDX, x64RDX, x64R9, x64RAX, x64RCX, x64R11, geCond)
		a.andRR(x64R10, x64RDX)
	}
}

func (a *x64Asm) emitI128SplitMix64(val, tmp uint8) {
	a.movRR(tmp, val)
	a.shrImm(tmp, 30)
	a.xorRR(val, tmp)
	a.movImm64(tmp, splitMix64C1)
	a.imulRR(val, tmp)
	a.movRR(tmp, val)
	a.shrImm(tmp, 27)
	a.xorRR(val, tmp)
	a.movImm64(tmp, splitMix64C2)
	a.imulRR(val, tmp)
	a.movRR(tmp, val)
	a.shrImm(tmp, 31)
	a.xorRR(val, tmp)
}

// EmitAMD64Int128 compiles q into verified AMD64 machine code operating on *int128Args in RDI.
func EmitAMD64Int128(q Int128Query) ([]byte, error) {
	if err := ValidateInt128Query(q); err != nil {
		return nil, err
	}

	var a x64Asm
	a.loadDisp32(x64R8, x64RDI, offI128RowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)
	a.xorRR(x64RSI, x64RSI)

	loopHead := len(a.b)

	// Load Col[rowIdx] -> (RAX=Lo, RCX=Hi).
	a.emitI128LoadCol(x64RAX, x64RCX, x64R9)

	// Evaluate predicate -> R10 (0 or 1).
	a.emitI128Pred(q)

	// Apply optional null bitmap: pass &= (nullBit ^ 1).
	a.loadDisp32(x64RDX, x64RDI, offI128HasNull)
	a.testRR(x64RDX, x64RDX)
	skipNull := a.jccRel32(x64CondE)
	a.loadDisp32(x64R9, x64RDI, offI128NullsPtr)
	a.movRR(x64RDX, x64RSI)
	a.shrImm(x64RDX, 6)
	a.loadIdx8(x64RDX, x64R9, x64RDX)
	a.movRR(x64R11, x64RCX) // save xHi
	a.movRR(x64RCX, x64RSI)
	a.shrCL(x64RDX)
	a.movRR(x64RCX, x64R11) // restore xHi
	a.movImm64(x64R11, 1)
	a.andRR(x64RDX, x64R11)
	a.xorRR(x64RDX, x64R11)
	a.andRR(x64R10, x64RDX)
	a.patchRel32(skipNull, len(a.b))

	switch q.Sink {
	case SinkCount:
		a.loadDisp32(x64RDX, x64RDI, offI128OutCount)
		a.addRR(x64RDX, x64R10)
		a.storeDisp32(x64RDI, x64RDX, offI128OutCount)

	case SinkSumI64:
		// Branchless 128-bit sum: mask = -pass; sum += (x & mask); count += pass.
		a.movRR(x64R11, x64R10)
		a.negR(x64R11)
		a.andRR(x64RAX, x64R11)
		a.andRR(x64RCX, x64R11)
		a.loadDisp32(x64RDX, x64RDI, offI128OutSumLo)
		a.loadDisp32(x64R9, x64RDI, offI128OutSumHi)
		a.addRR(x64RDX, x64RAX)
		a.adcRR(x64R9, x64RCX)
		a.storeDisp32(x64RDI, x64RDX, offI128OutSumLo)
		a.storeDisp32(x64RDI, x64R9, offI128OutSumHi)
		a.loadDisp32(x64RDX, x64RDI, offI128OutCount)
		a.addRR(x64RDX, x64R10)
		a.storeDisp32(x64RDI, x64RDX, offI128OutCount)

	case SinkMinMaxSumCount:
		a.testRR(x64R10, x64R10)
		skipMM := a.jccRel32(x64CondE)
		// Exact 128-bit Sum.
		a.loadDisp32(x64RDX, x64RDI, offI128OutSumLo)
		a.loadDisp32(x64R9, x64RDI, offI128OutSumHi)
		a.addRR(x64RDX, x64RAX)
		a.adcRR(x64R9, x64RCX)
		a.storeDisp32(x64RDI, x64RDX, offI128OutSumLo)
		a.storeDisp32(x64RDI, x64R9, offI128OutSumHi)
		// Min / Max init or branchless CMOVcc update.
		a.loadDisp32(x64RDX, x64RDI, offI128HasMin)
		a.testRR(x64RDX, x64RDX)
		hasInit := a.jccRel32(x64CondNE)
		a.storeDisp32(x64RDI, x64RAX, offI128OutMinLo)
		a.storeDisp32(x64RDI, x64RCX, offI128OutMinHi)
		a.storeDisp32(x64RDI, x64RAX, offI128OutMaxLo)
		a.storeDisp32(x64RDI, x64RCX, offI128OutMaxHi)
		a.movImm64(x64RDX, 1)
		a.storeDisp32(x64RDI, x64RDX, offI128HasMin)
		doneMM := a.jmpRel32()

		a.patchRel32(hasInit, len(a.b))
		ltCond := x64CondL
		geCond := x64CondGE
		if q.Unsigned {
			ltCond = x64CondB
			geCond = x64CondAE
		}
		// Update Min: flags from (x - curMin); CMOVcc preserves flags.
		a.loadDisp32(x64RDX, x64RDI, offI128OutMinLo)
		a.loadDisp32(x64R9, x64RDI, offI128OutMinHi)
		a.movRR(x64R10, x64RAX)
		a.movRR(x64R11, x64RCX)
		a.subRR(x64R10, x64RDX)
		a.sbbRR(x64R11, x64R9)
		a.cmovCC(ltCond, x64RDX, x64RAX)
		a.cmovCC(ltCond, x64R9, x64RCX)
		a.storeDisp32(x64RDI, x64RDX, offI128OutMinLo)
		a.storeDisp32(x64RDI, x64R9, offI128OutMinHi)
		// Update Max: if x >= curMax, pick x.
		a.loadDisp32(x64RDX, x64RDI, offI128OutMaxLo)
		a.loadDisp32(x64R9, x64RDI, offI128OutMaxHi)
		a.movRR(x64R10, x64RAX)
		a.movRR(x64R11, x64RCX)
		a.subRR(x64R10, x64RDX)
		a.sbbRR(x64R11, x64R9)
		a.cmovCC(geCond, x64RDX, x64RAX)
		a.cmovCC(geCond, x64R9, x64RCX)
		a.storeDisp32(x64RDI, x64RDX, offI128OutMaxLo)
		a.storeDisp32(x64RDI, x64R9, offI128OutMaxHi)

		a.patchRel32(doneMM, len(a.b))
		a.loadDisp32(x64RDX, x64RDI, offI128OutCount)
		a.addImm1(x64RDX)
		a.storeDisp32(x64RDI, x64RDX, offI128OutCount)
		a.patchRel32(skipMM, len(a.b))

	case SinkFilterIndices:
		// Branchless write to OutIndices[OutCount]; advance OutCount by pass.
		a.loadDisp32(x64RAX, x64RDI, offI128RowBase)
		a.addRR(x64RAX, x64RSI)
		a.loadDisp32(x64RCX, x64RDI, offI128OutCount)
		a.loadDisp32(x64R9, x64RDI, offI128OutIndicesPtr)
		a.storeWIdx4(x64R9, x64RCX, x64RAX)
		a.addRR(x64RCX, x64R10)
		a.storeDisp32(x64RDI, x64RCX, offI128OutCount)

	case SinkFilterBitmask:
		// Branchless OutBitmask[row>>6] |= pass << (row & 63); OutCount += pass.
		a.loadDisp32(x64R9, x64RDI, offI128OutBitmaskPtr)
		a.movRR(x64RDX, x64RSI)
		a.shrImm(x64RDX, 6)
		a.loadIdx8(x64RAX, x64R9, x64RDX)
		a.movRR(x64RCX, x64RSI)
		a.movRR(x64R11, x64R10)
		a.shlCL(x64R11)
		a.orRR(x64RAX, x64R11)
		a.storeIdx8(x64R9, x64RDX, x64RAX)
		a.loadDisp32(x64RDX, x64RDI, offI128OutCount)
		a.addRR(x64RDX, x64R10)
		a.storeDisp32(x64RDI, x64RDX, offI128OutCount)

	case SinkHashGroupSum:
		a.testRR(x64R10, x64R10)
		skipRow := a.jccRel32(x64CondE)

		// Compute slot = SplitMix64(xLo ^ SplitMix64(xHi)) & (hashCap - 1) -> R11.
		a.emitI128SplitMix64(x64RCX, x64RDX)
		a.xorRR(x64RAX, x64RCX)
		a.emitI128SplitMix64(x64RAX, x64RDX)
		a.loadDisp32(x64RDX, x64RDI, offI128HashCap)
		a.movImm64(x64R10, -1)
		a.addRR(x64RDX, x64R10)
		a.andRR(x64RAX, x64RDX)
		a.movRR(x64R11, x64RAX) // slot
		a.xorRR(x64R10, x64R10) // step = 0

		probeHead := len(a.b)
		// Empty sentinel: HashCounts[slot] == 0.
		a.loadDisp32(x64R9, x64RDI, offI128HashCountsPtr)
		a.loadIdx8(x64RAX, x64R9, x64R11)
		a.testRR(x64RAX, x64RAX)
		emptyJmp := a.jccRel32(x64CondE)

		// Compare HashKeys[slot] == Col[rowIdx].
		a.movRR(x64RDX, x64R11)
		a.shlImm(x64RDX, 4)
		a.loadDisp32(x64R9, x64RDI, offI128HashKeysPtr)
		a.addRR(x64R9, x64RDX)
		a.loadDisp32(x64RAX, x64R9, 0)
		a.loadDisp32(x64RCX, x64R9, 8)
		// Reload Col[rowIdx] into (RDX=Lo, R9=Hi).
		a.movRR(x64RDX, x64RSI)
		a.shlImm(x64RDX, 4)
		a.loadDisp32(x64R9, x64RDI, offI128ColPtr)
		a.addRR(x64R9, x64RDX)
		a.loadDisp32(x64RDX, x64R9, 0)
		a.loadDisp32(x64R9, x64R9, 8)
		a.xorRR(x64RAX, x64RDX)
		a.xorRR(x64RCX, x64R9)
		a.orRR(x64RAX, x64RCX)
		a.testRR(x64RAX, x64RAX)
		matchJmp := a.jccRel32(x64CondE)

		// Advance probe slot and strictly increment step counter (R10).
		a.addImm1(x64R11)
		a.loadDisp32(x64RDX, x64RDI, offI128HashCap)
		a.movImm64(x64RAX, -1)
		a.addRR(x64RDX, x64RAX)
		a.andRR(x64R11, x64RDX)
		a.addImm1(x64R10)
		a.loadDisp32(x64RAX, x64RDI, offI128HashCap)
		a.cmpRR(x64R10, x64RAX)
		probeBack := a.jccRel32(x64CondB)
		a.patchRel32(probeBack, probeHead)

		// Overflow: table is full.
		a.movImm64(x64RAX, 1)
		a.storeDisp32(x64RDI, x64RAX, offI128HashOverflow)
		jmpOverflowDone := a.jmpRel32()

		// Empty slot: insert key, sum=key, count=1, groups++, optional touched log, outCount++.
		a.patchRel32(emptyJmp, len(a.b))
		a.emitI128LoadCol(x64RAX, x64RCX, x64R9)
		a.movRR(x64RDX, x64R11)
		a.shlImm(x64RDX, 4)
		a.loadDisp32(x64R9, x64RDI, offI128HashKeysPtr)
		a.addRR(x64R9, x64RDX)
		a.storeDisp32(x64R9, x64RAX, 0)
		a.storeDisp32(x64R9, x64RCX, 8)
		a.loadDisp32(x64R9, x64RDI, offI128HashSumsPtr)
		a.addRR(x64R9, x64RDX)
		a.storeDisp32(x64R9, x64RAX, 0)
		a.storeDisp32(x64R9, x64RCX, 8)
		a.loadDisp32(x64R9, x64RDI, offI128HashCountsPtr)
		a.movImm64(x64RAX, 1)
		a.storeIdx8(x64R9, x64R11, x64RAX)
		a.loadDisp32(x64RAX, x64RDI, offI128HashGroups)
		a.addImm1(x64RAX)
		a.storeDisp32(x64RDI, x64RAX, offI128HashGroups)
		// Touched slot log: only when ptr != 0 && len < cap.
		a.loadDisp32(x64R9, x64RDI, offI128HashTouchedPtr)
		a.testRR(x64R9, x64R9)
		skipTouchPtr := a.jccRel32(x64CondE)
		a.loadDisp32(x64RAX, x64RDI, offI128HashTouchedLen)
		a.loadDisp32(x64RCX, x64RDI, offI128HashTouchedCap)
		a.cmpRR(x64RAX, x64RCX)
		skipTouchCap := a.jccRel32(x64CondAE)
		a.storeWIdx4(x64R9, x64RAX, x64R11)
		a.addImm1(x64RAX)
		a.storeDisp32(x64RDI, x64RAX, offI128HashTouchedLen)
		skipTouchEnd := len(a.b)
		a.patchRel32(skipTouchPtr, skipTouchEnd)
		a.patchRel32(skipTouchCap, skipTouchEnd)
		a.loadDisp32(x64RAX, x64RDI, offI128OutCount)
		a.addImm1(x64RAX)
		a.storeDisp32(x64RDI, x64RAX, offI128OutCount)
		jmpInsertDone := a.jmpRel32()

		// Matching slot: exact 128-bit sum += x, count++, outCount++.
		a.patchRel32(matchJmp, len(a.b))
		a.emitI128LoadCol(x64RAX, x64RCX, x64R9)
		a.movRR(x64RDX, x64R11)
		a.shlImm(x64RDX, 4)
		a.loadDisp32(x64R9, x64RDI, offI128HashSumsPtr)
		a.addRR(x64R9, x64RDX)
		a.loadDisp32(x64RDX, x64R9, 0)
		a.loadDisp32(x64R10, x64R9, 8)
		a.addRR(x64RDX, x64RAX)
		a.adcRR(x64R10, x64RCX)
		a.storeDisp32(x64R9, x64RDX, 0)
		a.storeDisp32(x64R9, x64R10, 8)
		a.loadDisp32(x64R9, x64RDI, offI128HashCountsPtr)
		a.loadIdx8(x64RAX, x64R9, x64R11)
		a.addImm1(x64RAX)
		a.storeIdx8(x64R9, x64R11, x64RAX)
		a.loadDisp32(x64RAX, x64RDI, offI128OutCount)
		a.addImm1(x64RAX)
		a.storeDisp32(x64RDI, x64RAX, offI128OutCount)

		doneHash := len(a.b)
		a.patchRel32(jmpOverflowDone, doneHash)
		a.patchRel32(jmpInsertDone, doneHash)
		a.patchRel32(skipRow, doneHash)
	}

	// Outer loop strict advance: ADD RSI, 1; CMP RSI, R8; JL loopHead.
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	back := a.jccRel32(x64CondL)
	a.patchRel32(back, loopHead)

	a.patchRel32(earlyRet, len(a.b))
	a.emit(0xC3) // RET

	return a.finalize(VerifyAMD64Int128Code, "amd64-int128")
}

// VerifyAMD64Int128Code statically decodes and validates an AMD64 Int128 stream:
//   - Strict caller-saved GPR allowlist ({RAX, RCX, RDX, RSI, RDI(read-only), R8..R11}).
//   - Zero syscalls/traps/calls/indirect jumps/unknown opcodes.
//   - Single final RET (0xC3), no early RET.
//   - Exact instruction-boundary CFG targets.
//   - At most 2 strictly guarded backward branches (outer row loop + bounded linear-probe loop).
//   - Sound pointer-provenance taint proof (read-only and writable pointers).
func VerifyAMD64Int128Code(code []byte) error {
	if len(code) == 0 {
		return fmt.Errorf("%w: empty AMD64 int128 stream", ErrVerifyRejected)
	}
	if code[len(code)-1] != 0xC3 {
		return fmt.Errorf("%w: AMD64 int128 stream must end with RET", ErrVerifyRejected)
	}

	type kind uint8
	const (
		kOther kind = iota
		kJMP
		kJcc
		kMovRR
		kLoadArgs
		kAddRR
		kClob
		kLoadDeref
		kStoreDeref
	)
	type inst struct {
		pc, next, target int
		k                kind
		dst, src         uint8
		isPtrLoad        bool
		isWritePtrLd     bool
		isJL, isJB       bool
		isBack           bool
		clobMask         uint16
	}

	validTarget := make([]bool, len(code))
	offsetToIdx := make([]int, len(code))
	for i := range offsetToIdx {
		offsetToIdx[i] = -1
	}

	var insts []inst
	pos := 0
	rowInitSeen := false

	for pos < len(code)-1 {
		start := pos
		validTarget[start] = true
		offsetToIdx[start] = len(insts)
		b0 := code[pos]

		// Unconditional rel32 JMP (E9)
		if b0 == 0xE9 {
			if pos+5 > len(code) {
				return fmt.Errorf("%w: pc=%d truncated JMP", ErrVerifyRejected, start)
			}
			rel := int32(binary.LittleEndian.Uint32(code[pos+1 : pos+5]))
			t := pos + 5 + int(rel)
			if t <= start || t >= len(code) {
				return fmt.Errorf("%w: pc=%d invalid JMP target %d", ErrVerifyRejected, start, t)
			}
			insts = append(insts, inst{pc: start, next: pos + 5, target: t, k: kJMP})
			pos += 5
			continue
		}

		// Conditional rel32 Jcc (0F 80..8F)
		if b0 == 0x0F && pos+6 <= len(code) && code[pos+1] >= 0x80 && code[pos+1] <= 0x8F {
			rel := int32(binary.LittleEndian.Uint32(code[pos+2 : pos+6]))
			t := pos + 6 + int(rel)
			if t < 0 || t >= len(code) {
				return fmt.Errorf("%w: pc=%d out-of-bounds Jcc target %d", ErrVerifyRejected, start, t)
			}
			insts = append(insts, inst{
				pc:     start,
				next:   pos + 6,
				target: t,
				k:      kJcc,
				isJL:   code[pos+1] == 0x80|x64CondL,
				isJB:   code[pos+1] == 0x80|x64CondB,
				isBack: t <= start,
			})
			pos += 6
			continue
		}

		// Strictly require REX prefix (rejects embedded RET, INT, SYSCALL, CALL, etc.).
		if b0 < 0x40 || b0 > 0x4F {
			return fmt.Errorf("%w: pc=%d forbidden/unexpected AMD64 byte %#02x", ErrVerifyRejected, start, b0)
		}
		rexR := (b0 >> 2) & 1
		rexX := (b0 >> 1) & 1
		rexB := b0 & 1
		pos++
		if pos >= len(code)-1 {
			return fmt.Errorf("%w: pc=%d truncated REX instruction", ErrVerifyRejected, start)
		}
		op := code[pos]
		pos++

		// mov rd, imm64 (REX.W B8..BF + imm64)
		if op >= 0xB8 && op <= 0xBF {
			rd := (rexB << 3) | (op - 0xB8)
			if !x64AllowedReg(rd) || rd == x64RDI || rd == x64RSI {
				return fmt.Errorf("%w: pc=%d forbidden mov imm64 dst R%d", ErrVerifyRejected, start, rd)
			}
			if pos+8 > len(code)-1 {
				return fmt.Errorf("%w: pc=%d truncated mov imm64", ErrVerifyRejected, start)
			}
			insts = append(insts, inst{pc: start, next: pos + 8, k: kClob, dst: rd, clobMask: 1 << rd})
			pos += 8
			continue
		}

		// Two-byte opcode (0F xx): CMOVcc, SETcc, MOVZX, IMUL
		if op == 0x0F {
			if pos+2 > len(code)-1 {
				return fmt.Errorf("%w: pc=%d truncated 0F opcode", ErrVerifyRejected, start)
			}
			op2 := code[pos]
			mod := code[pos+1] >> 6
			reg := (rexR << 3) | ((code[pos+1] >> 3) & 7)
			rm := (rexB << 3) | (code[pos+1] & 7)
			pos += 2
			if mod != 3 || !x64AllowedReg(reg) || !x64AllowedReg(rm) {
				return fmt.Errorf("%w: pc=%d invalid 0F modrm reg=R%d rm=R%d mod=%d", ErrVerifyRejected, start, reg, rm, mod)
			}
			var clob uint16
			switch {
			case op2 == 0xAF || (op2 >= 0x40 && op2 <= 0x4F) || op2 == 0xB6:
				if reg == x64RDI || reg == x64RSI {
					return fmt.Errorf("%w: pc=%d 0F op writes protected reg R%d", ErrVerifyRejected, start, reg)
				}
				clob = 1 << reg
			case op2 >= 0x90 && op2 <= 0x9F:
				if rm == x64RDI || rm == x64RSI {
					return fmt.Errorf("%w: pc=%d SETcc writes protected reg R%d", ErrVerifyRejected, start, rm)
				}
				clob = 1 << rm
			default:
				return fmt.Errorf("%w: pc=%d forbidden 0F opcode %#02x", ErrVerifyRejected, start, op2)
			}
			insts = append(insts, inst{pc: start, next: pos, k: kClob, clobMask: clob})
			continue
		}

		if pos >= len(code)-1 {
			return fmt.Errorf("%w: pc=%d missing ModRM", ErrVerifyRejected, start)
		}
		m := code[pos]
		pos++
		mod := m >> 6
		reg := (rexR << 3) | ((m >> 3) & 7)
		rm := (rexB << 3) | (m & 7)

		ins := inst{pc: start, k: kOther}
		switch op {
		case 0x01, 0x09, 0x11, 0x19, 0x21, 0x29, 0x31, 0x39, 0x85: // ADD/OR/ADC/SBB/AND/SUB/XOR/CMP/TEST r,r
			if mod != 3 || !x64AllowedReg(reg) || !x64AllowedReg(rm) {
				return fmt.Errorf("%w: pc=%d invalid ALU reg/mod", ErrVerifyRejected, start)
			}
			if op != 0x39 && op != 0x85 {
				if rm == x64RDI {
					return fmt.Errorf("%w: pc=%d ALU writes immutable argsPtr RDI", ErrVerifyRejected, start)
				}
				if rm == x64RSI {
					if op == 0x31 && reg == x64RSI && !rowInitSeen {
						rowInitSeen = true
					} else {
						return fmt.Errorf("%w: pc=%d unexpected ALU write to loop counter RSI", ErrVerifyRejected, start)
					}
				}
			}
			if op == 0x01 {
				ins.k = kAddRR
				ins.dst, ins.src = rm, reg
			} else if op != 0x39 && op != 0x85 {
				ins.k = kClob
				ins.clobMask = 1 << rm
			}

		case 0x83: // ADD rm, 1
			if mod != 3 || ((m>>3)&7) != 0 || !x64AllowedReg(rm) || rm == x64RDI || pos >= len(code)-1 {
				return fmt.Errorf("%w: pc=%d invalid 0x83 op", ErrVerifyRejected, start)
			}
			imm := code[pos]
			pos++
			if rm == x64RSI && imm != 1 {
				return fmt.Errorf("%w: pc=%d RSI step must be 1", ErrVerifyRejected, start)
			}
			ins.k = kClob
			ins.clobMask = 1 << rm

		case 0xC1: // SHL/SHR rm, imm8
			sub := (m >> 3) & 7
			if mod != 3 || (sub != 4 && sub != 5) || !x64AllowedReg(rm) || rm == x64RDI || rm == x64RSI || pos >= len(code)-1 {
				return fmt.Errorf("%w: pc=%d invalid 0xC1 shift", ErrVerifyRejected, start)
			}
			pos++
			ins.k = kClob
			ins.clobMask = 1 << rm

		case 0xD3: // SHL/SHR rm, CL
			sub := (m >> 3) & 7
			if mod != 3 || (sub != 4 && sub != 5) || !x64AllowedReg(rm) || rm == x64RDI || rm == x64RSI {
				return fmt.Errorf("%w: pc=%d invalid 0xD3 shift", ErrVerifyRejected, start)
			}
			ins.k = kClob
			ins.clobMask = 1 << rm

		case 0xF7: // NEG rm (/3)
			sub := (m >> 3) & 7
			if mod != 3 || sub != 3 || !x64AllowedReg(rm) || rm == x64RDI || rm == x64RSI {
				return fmt.Errorf("%w: pc=%d invalid 0xF7 op", ErrVerifyRejected, start)
			}
			ins.k = kClob
			ins.clobMask = 1 << rm

		case 0x8B, 0x89: // MOV load / store
			if !x64AllowedReg(reg) {
				return fmt.Errorf("%w: pc=%d forbidden MOV reg R%d", ErrVerifyRejected, start, reg)
			}
			if mod == 3 {
				if !x64AllowedReg(rm) {
					return fmt.Errorf("%w: pc=%d forbidden MOV rm R%d", ErrVerifyRejected, start, rm)
				}
				dst, src := rm, reg
				if op == 0x8B {
					dst, src = reg, rm
				}
				if dst == x64RDI || dst == x64RSI {
					return fmt.Errorf("%w: pc=%d MOV writes protected reg R%d", ErrVerifyRejected, start, dst)
				}
				ins.k = kMovRR
				ins.dst, ins.src = dst, src
			} else if mod == 2 {
				if !x64AllowedReg(rm) || pos+4 > len(code)-1 {
					return fmt.Errorf("%w: pc=%d invalid MOV disp32", ErrVerifyRejected, start)
				}
				disp := binary.LittleEndian.Uint32(code[pos : pos+4])
				pos += 4
				if op == 0x8B && (reg == x64RDI || reg == x64RSI) {
					return fmt.Errorf("%w: pc=%d load into protected reg R%d", ErrVerifyRejected, start, reg)
				}
				if rm == x64RDI {
					if disp >= int128ArgsSize {
						return fmt.Errorf("%w: pc=%d int128Args disp %d out of bounds", ErrVerifyRejected, start, disp)
					}
					if op == 0x89 {
						if !isInt128ArgsWritableScalarOffset(disp) {
							return fmt.Errorf("%w: pc=%d forbidden store to int128Args disp %d", ErrVerifyRejected, start, disp)
						}
					} else {
						ins.k = kLoadArgs
						ins.dst = reg
						ins.isPtrLoad = isInt128ArgsPtrOffset(disp)
						ins.isWritePtrLd = isInt128ArgsWritePtrOffset(disp)
					}
				} else if rm == x64R9 {
					if disp != 0 && disp != 8 {
						return fmt.Errorf("%w: pc=%d forbidden R9 field disp %d", ErrVerifyRejected, start, disp)
					}
					ins.src = x64R9
					if op == 0x8B {
						ins.k = kLoadDeref
						ins.dst = reg
						ins.clobMask = 1 << reg
					} else {
						ins.k = kStoreDeref
					}
				} else {
					return fmt.Errorf("%w: pc=%d forbidden disp base R%d", ErrVerifyRejected, start, rm)
				}
			} else if mod == 0 && (m&7) == 4 {
				if pos >= len(code)-1 {
					return fmt.Errorf("%w: pc=%d missing SIB byte", ErrVerifyRejected, start)
				}
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				scale := sib >> 6
				if base != x64R9 || !x64AllowedReg(idx) || (scale != 2 && scale != 3) {
					return fmt.Errorf("%w: pc=%d forbidden SIB base=R%d idx=R%d scale=%d", ErrVerifyRejected, start, base, idx, scale)
				}
				if op == 0x8B && (reg == x64RDI || reg == x64RSI) {
					return fmt.Errorf("%w: pc=%d SIB load into protected reg R%d", ErrVerifyRejected, start, reg)
				}
				ins.src = base
				if op == 0x8B {
					ins.k = kLoadDeref
					ins.dst = reg
					ins.clobMask = 1 << reg
				} else {
					ins.k = kStoreDeref
				}
			} else {
				return fmt.Errorf("%w: pc=%d unsupported MOV mod=%d", ErrVerifyRejected, start, mod)
			}

		default:
			return fmt.Errorf("%w: pc=%d forbidden AMD64 int128 opcode %#02x", ErrVerifyRejected, start, op)
		}
		ins.next = pos
		insts = append(insts, ins)
	}

	// Verify exact CFG instruction boundaries and strictly guarded backward branches.
	retPC := len(code) - 1
	backCount := 0
	hasOuterBack := false
	hasProbeBack := false
	matchesBytes := func(off int, want []byte) bool {
		if off < 0 || off+len(want) > len(code) {
			return false
		}
		for i, b := range want {
			if code[off+i] != b {
				return false
			}
		}
		return true
	}
	outerGuard := []byte{
		rex(1, 0, 0, x64RSI), 0x83, modrm(3, 0, x64RSI), 1, // ADD RSI, 1
		rex(1, x64R8, 0, x64RSI), 0x39, modrm(3, x64R8, x64RSI), // CMP RSI, R8
	}
	probeGuard := []byte{
		rex(1, 0, 0, x64R10), 0x83, modrm(3, 0, x64R10), 1, // ADD R10, 1
		rex(1, x64RAX, 0, x64RDI), 0x8B, modrm(2, x64RAX, x64RDI),
		byte(offI128HashCap), byte(offI128HashCap >> 8), byte(offI128HashCap >> 16), byte(offI128HashCap >> 24), // MOV RAX, [RDI+HashCap]
		rex(1, x64RAX, 0, x64R10), 0x39, modrm(3, x64RAX, x64R10), // CMP R10, RAX
	}

	for _, ins := range insts {
		if ins.k != kJMP && ins.k != kJcc {
			continue
		}
		if ins.target != retPC && (ins.target >= len(validTarget) || !validTarget[ins.target]) {
			return fmt.Errorf("%w: pc=%d branch target %d not on instruction boundary", ErrVerifyRejected, ins.pc, ins.target)
		}
		if ins.isBack {
			backCount++
			isOuter := ins.isJL && matchesBytes(ins.pc-len(outerGuard), outerGuard)
			isProbe := ins.isJB && matchesBytes(ins.pc-len(probeGuard), probeGuard)
			if isOuter && !hasOuterBack {
				hasOuterBack = true
			} else if isProbe && !hasProbeBack {
				// Ensure probe step counter R10 is never modified inside [target, probeGuard).
				guardStart := ins.pc - len(probeGuard)
				for _, body := range insts {
					if body.pc < ins.target || body.pc >= guardStart {
						continue
					}
					if body.dst == x64R10 && (body.k == kMovRR || body.k == kLoadArgs || body.k == kAddRR || body.k == kLoadDeref || body.k == kClob) {
						return fmt.Errorf("%w: pc=%d probe loop modifies step counter R10", ErrVerifyRejected, body.pc)
					}
					if (body.clobMask & (1 << x64R10)) != 0 {
						return fmt.Errorf("%w: pc=%d probe loop clobbers step counter R10", ErrVerifyRejected, body.pc)
					}
				}
				hasProbeBack = true
			} else {
				return fmt.Errorf("%w: pc=%d unguarded or excessive backward branch", ErrVerifyRejected, ins.pc)
			}
			if backCount > 2 {
				return fmt.Errorf("%w: pc=%d too many backward branches", ErrVerifyRejected, ins.pc)
			}
		}
	}

	// Sound forward abstract pointer-provenance fixpoint (all-ptr + writable-ptr).
	if len(insts) > 0 {
		inPtr := make([]uint16, len(insts))
		inWPtr := make([]uint16, len(insts))
		visited := make([]bool, len(insts))
		visited[0] = true
		changed := true
		for iter := 0; changed && iter < 64; iter++ {
			changed = false
			for i, ins := range insts {
				if !visited[i] {
					continue
				}
				pm := inPtr[i]
				wm := inWPtr[i]
				switch ins.k {
				case kMovRR:
					if (pm & (1 << ins.src)) != 0 {
						pm |= 1 << ins.dst
					} else {
						pm &^= 1 << ins.dst
					}
					if (wm & (1 << ins.src)) != 0 {
						wm |= 1 << ins.dst
					} else {
						wm &^= 1 << ins.dst
					}
				case kLoadArgs:
					if ins.isPtrLoad {
						pm |= 1 << ins.dst
						if ins.isWritePtrLd {
							wm |= 1 << ins.dst
						} else {
							wm &^= 1 << ins.dst
						}
					} else {
						pm &^= 1 << ins.dst
						wm &^= 1 << ins.dst
					}
				case kAddRR:
					pD := (pm & (1 << ins.dst)) != 0
					pS := (pm & (1 << ins.src)) != 0
					if pD != pS {
						pm |= 1 << ins.dst
					} else {
						pm &^= 1 << ins.dst
					}
					wD := (wm & (1 << ins.dst)) != 0
					wS := (wm & (1 << ins.src)) != 0
					if (wD && !pS) || (wS && !pD) {
						wm |= 1 << ins.dst
					} else {
						wm &^= 1 << ins.dst
					}
				case kClob, kLoadDeref:
					pm &^= ins.clobMask
					wm &^= ins.clobMask
				}
				prop := func(off int) {
					if off == retPC {
						return
					}
					ti := offsetToIdx[off]
					if ti < 0 {
						return
					}
					if !visited[ti] {
						visited[ti] = true
						inPtr[ti] = pm
						inWPtr[ti] = wm
						changed = true
					} else {
						npm := inPtr[ti] & pm
						nwm := inWPtr[ti] & wm
						if npm != inPtr[ti] || nwm != inWPtr[ti] {
							inPtr[ti] = npm
							inWPtr[ti] = nwm
							changed = true
						}
					}
				}
				switch ins.k {
				case kJMP:
					prop(ins.target)
				case kJcc:
					prop(ins.next)
					prop(ins.target)
				default:
					prop(ins.next)
				}
			}
		}
		for i, ins := range insts {
			if !visited[i] {
				continue
			}
			if ins.k == kLoadDeref && (inPtr[i]&(1<<ins.src)) == 0 {
				return fmt.Errorf("%w: pc=%d load dereferences untrusted base R%d", ErrVerifyRejected, ins.pc, ins.src)
			}
			if ins.k == kStoreDeref && (inWPtr[i]&(1<<ins.src)) == 0 {
				return fmt.Errorf("%w: pc=%d store dereferences non-writable/untrusted base R%d", ErrVerifyRejected, ins.pc, ins.src)
			}
		}
	}
	return nil
}
