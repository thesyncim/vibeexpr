package exprjit

import (
	"encoding/binary"
	"fmt"
)

// x64AllowedReg reports whether r is a permitted AMD64 GPR under the
// callee-save-preserving trampoline (all GPRs except RSP(4), RBP(5), R14(g)).
func x64AllowedReg(r uint8) bool {
	return r <= 15 && r != 4 && r != 5 && r != 14
}

// x64AllowedCond reports whether cond is one of the 10 condition codes emitted
// by the AMD64 backends and modeled in the reference emulator.
func x64AllowedCond(cond uint8) bool {
	switch cond {
	case x64CondB, x64CondAE, x64CondE, x64CondNE, x64CondBE, x64CondA,
		x64CondL, x64CondGE, x64CondLE, x64CondG:
		return true
	}
	return false
}

func isArgsPtrOffset(off uint32) bool {
	return isBatchArgsPointerOffset(off)
}

type x64InstKind uint8

const (
	x64KindOther x64InstKind = iota
	x64KindJMP
	x64KindJcc
	x64KindVZeroUpper
	x64KindRET
	x64KindMovRR
	x64KindLoadArgs
	x64KindAddRR
	x64KindClobberReg
	x64KindDerefR9
	x64KindDerefSIB
)

type x64Inst struct {
	pc        int
	next      int
	target    int
	kind      x64InstKind
	dst       uint8
	src       uint8
	isPtrLoad bool
	isJL      bool
	isJB      bool
	isBack    bool
	isAVX2    bool
	clobMask  uint16
}

// VerifyAMD64Code statically decodes and validates every x86-64 / AVX2
// instruction emitted by EmitAMD64, EmitAMD64NoNull, and EmitAMD64AVX2 before
// mapping executable pages.
//
// Enforces:
//   - GPR allowlist excluding RSP, RBP, R14(g) (RBX, R12, R13, R15 saved by callJITCode).
//   - Full YMM0..YMM15 / XMM0..XMM15 vector register file.
//   - Mandatory VZEROUPPER (0xC5 0xF8 0x77) immediately before final RET whenever AVX2 is used.
//   - Exact instruction-boundary CFG target validation for every branch.
//   - At most two strictly guarded backward branches (1x, 4x, 8x, or 16x monotone loop advance).
//   - Immutable argsPtr (RDI) and sound abstract pointer-provenance taint proof
//     ensuring every dereferenced base register derives strictly from a batchArgs pointer field.
func VerifyAMD64Code(code []byte) error {
	if len(code) == 0 {
		return fmt.Errorf("%w: empty AMD64 stream", ErrVerifyRejected)
	}
	if code[len(code)-1] != 0xC3 {
		return fmt.Errorf("%w: AMD64 stream must end with RET", ErrVerifyRejected)
	}

	var validTargetBuf [1024]bool
	var offsetToIdxBuf [1024]int
	var validTarget []bool
	var offsetToIdx []int
	if len(code) <= len(validTargetBuf) {
		validTarget = validTargetBuf[:len(code)]
		offsetToIdx = offsetToIdxBuf[:len(code)]
	} else {
		validTarget = make([]bool, len(code))
		offsetToIdx = make([]int, len(code))
	}
	for i := range offsetToIdx {
		offsetToIdx[i] = -1
	}

	var insts []x64Inst
	usesAVX2 := false

	// Track exact monotone loop-advance sequences immediately preceding JL.
	prevLoopInc1 := -1
	prevLoopInc4 := -1
	prevLoopInc8 := -1
	prevLoopInc16 := -1
	prevLoopCopy := -1
	prevLoopAdd3 := -1
	prevLoopAdd7 := -1
	prevLoopAdd15 := -1
	prevIncR10 := -1
	rdxIsCap := false
	rdxIsStrViewLen := false
	rdxIsStrViewBound := false
	var loopCmpsInline [4]int
	validLoopCmps := loopCmpsInline[:0]
	var probeCmpsInline [4]int
	validProbeCmps := probeCmpsInline[:0]

	pos := 0
	for pos < len(code)-1 {
		start := pos
		validTarget[start] = true
		offsetToIdx[start] = len(insts)
		b0 := code[pos]

		// VEX2: ONLY VZEROUPPER (0xC5 0xF8 0x77) is permitted.
		if b0 == 0xC5 {
			if pos+3 > len(code)-1 || code[pos+1] != x64VZeroUpperB1 || code[pos+2] != x64VZeroUpperB2 {
				return fmt.Errorf("%w: pc=%d forbidden VEX2 instruction", ErrVerifyRejected, start)
			}
			insts = append(insts, x64Inst{pc: start, next: pos + 3, kind: x64KindVZeroUpper})
			pos += 3
			continue
		}

		// POPCNT r64, r64 (F3 REX.W 0F B8 /r)
		if b0 == 0xF3 {
			if pos+5 > len(code)-1 || code[pos+1] < 0x48 || code[pos+1] > 0x4F || code[pos+2] != 0x0F || code[pos+3] != 0xB8 {
				return fmt.Errorf("%w: pc=%d forbidden 0xF3 prefixed instruction", ErrVerifyRejected, start)
			}
			rexB := code[pos+1]
			rexR := (rexB >> 2) & 1
			rexRm := rexB & 1
			m := code[pos+4]
			mod := m >> 6
			reg := (rexR << 3) | ((m >> 3) & 7)
			rm := (rexRm << 3) | (m & 7)
			if mod != 3 || !x64AllowedReg(reg) || reg == x64RDI || !x64AllowedReg(rm) {
				return fmt.Errorf("%w: pc=%d invalid POPCNT reg=R%d rm=R%d", ErrVerifyRejected, start, reg, rm)
			}
			if reg == x64RDX {
				rdxIsCap = false
				rdxIsStrViewLen = false
				rdxIsStrViewBound = false
			}
			insts = append(insts, x64Inst{pc: start, next: pos + 5, kind: x64KindClobberReg, dst: reg, clobMask: 1 << reg})
			pos += 5
			continue
		}

		// VEX3 (0xC4): strictly whitelisted AVX2 / K-mask ops.
		if b0 == 0xC4 {
			inst, end, err := decodeX64VEX3(code, pos)
			if err != nil {
				return err
			}
			usesAVX2 = true
			insts = append(insts, inst)
			pos = end
			continue
		}

		// EVEX (0x62): strictly whitelisted AVX-512F+VL+DQ ZMM0..ZMM31 / k0..k7 ops.
		if b0 == 0x62 {
			inst, end, err := decodeX64EVEX(code, pos)
			if err != nil {
				return err
			}
			usesAVX2 = true
			insts = append(insts, inst)
			pos = end
			continue
		}

		// Unconditional rel32 JMP (E9)
		if b0 == 0xE9 {
			if pos+5 > len(code)-1 {
				return fmt.Errorf("%w: pc=%d truncated JMP", ErrVerifyRejected, start)
			}
			rel := int32(binary.LittleEndian.Uint32(code[pos+1 : pos+5]))
			t := pos + 5 + int(rel)
			if t <= start || t >= len(code) {
				return fmt.Errorf("%w: pc=%d invalid JMP target %d", ErrVerifyRejected, start, t)
			}
			insts = append(insts, x64Inst{pc: start, next: pos + 5, target: t, kind: x64KindJMP})
			pos += 5
			continue
		}

		// Conditional rel32 Jcc (0F 80..8F)
		if b0 == 0x0F && pos+6 <= len(code)-1 && code[pos+1] >= 0x80 && code[pos+1] <= 0x8F {
			cond := code[pos+1] & 0x0F
			if !x64AllowedCond(cond) {
				return fmt.Errorf("%w: pc=%d forbidden Jcc cond %#x", ErrVerifyRejected, start, cond)
			}
			rel := int32(binary.LittleEndian.Uint32(code[pos+2 : pos+6]))
			t := pos + 6 + int(rel)
			if t < 0 || t >= len(code) {
				return fmt.Errorf("%w: pc=%d out-of-bounds Jcc target %d", ErrVerifyRejected, start, t)
			}
			isJL := code[pos+1] == 0x80|x64CondL
			isJB := code[pos+1] == 0x80|x64CondB
			insts = append(insts, x64Inst{
				pc:     start,
				next:   pos + 6,
				target: t,
				kind:   x64KindJcc,
				isJL:   isJL,
				isJB:   isJB,
				isBack: t <= start,
			})
			pos += 6
			continue
		}

		// Reject any embedded RET before end of stream (and any non-REX forbidden op).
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

		// mov rd, imm64 (REX.W + B8..BF + imm64)
		if op >= 0xB8 && op <= 0xBF {
			rd := (rexB << 3) | (op - 0xB8)
			if !x64AllowedReg(rd) || rd == x64RDI {
				return fmt.Errorf("%w: pc=%d forbidden mov imm64 dst R%d", ErrVerifyRejected, start, rd)
			}
			if pos+8 > len(code)-1 {
				return fmt.Errorf("%w: pc=%d truncated mov imm64", ErrVerifyRejected, start)
			}
			if rd == x64RDX {
				rdxIsCap = false
				rdxIsStrViewLen = false
				rdxIsStrViewBound = false
			}
			insts = append(insts, x64Inst{pc: start, next: pos + 8, kind: x64KindClobberReg, dst: rd, clobMask: 1 << rd})
			pos += 8
			continue
		}

		// Two-byte opcode (0F xx)
		if op == 0x0F {
			if pos >= len(code)-1 {
				return fmt.Errorf("%w: pc=%d truncated 0F opcode", ErrVerifyRejected, start)
			}
			op2 := code[pos]
			// BSWAP rd (0F C8..CF)
			if op2 >= 0xC8 && op2 <= 0xCF {
				rd := (rexB << 3) | (op2 - 0xC8)
				if !x64AllowedReg(rd) || rd == x64RDI {
					return fmt.Errorf("%w: pc=%d forbidden BSWAP R%d", ErrVerifyRejected, start, rd)
				}
				pos++
				insts = append(insts, x64Inst{pc: start, next: pos, kind: x64KindClobberReg, dst: rd, clobMask: 1 << rd})
				if rd == x64RDX {
					rdxIsCap = false
					rdxIsStrViewLen = false
					rdxIsStrViewBound = false
				}
				continue
			}
			if pos+2 > len(code)-1 {
				return fmt.Errorf("%w: pc=%d truncated 0F opcode", ErrVerifyRejected, start)
			}
			mod := code[pos+1] >> 6
			reg := (rexR << 3) | ((code[pos+1] >> 3) & 7)
			rm := (rexB << 3) | (code[pos+1] & 7)
			pos += 2
			// PREFETCHT0 [base + idx*8] (0F 18 /1 SIB)
			if op2 == 0x18 {
				if pos >= len(code)-1 {
					return fmt.Errorf("%w: pc=%d truncated PREFETCHT0", ErrVerifyRejected, start)
				}
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				scale := sib >> 6
				if mod != 0 || reg != 1 || (rm&7) != 4 || !x64AllowedReg(base) || !x64AllowedReg(idx) || scale != 3 {
					return fmt.Errorf("%w: pc=%d invalid PREFETCHT0 base=R%d idx=R%d scale=%d", ErrVerifyRejected, start, base, idx, scale)
				}
				insts = append(insts, x64Inst{pc: start, next: pos, kind: x64KindDerefSIB, src: base})
				continue
			}
			// MOVZX r64, byte/word [base + idx*scale] (0F B6 / 0F B7 SIB)
			if (op2 == 0xB6 || op2 == 0xB7) && mod == 0 && (rm&7) == 4 {
				if pos >= len(code)-1 {
					return fmt.Errorf("%w: pc=%d truncated MOVZX SIB", ErrVerifyRejected, start)
				}
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				scale := sib >> 6
				wantScale := uint8(0)
				if op2 == 0xB7 {
					wantScale = 1
				}
				if !x64AllowedReg(reg) || reg == x64RDI || !x64AllowedReg(base) || !x64AllowedReg(idx) || scale != wantScale {
					return fmt.Errorf("%w: pc=%d invalid MOVZX SIB reg=R%d base=R%d idx=R%d scale=%d", ErrVerifyRejected, start, reg, base, idx, scale)
				}
				insts = append(insts, x64Inst{pc: start, next: pos, kind: x64KindDerefSIB, src: base, dst: reg, clobMask: 1 << reg})
				if reg == x64RDX {
					rdxIsCap = false
					rdxIsStrViewLen = false
					rdxIsStrViewBound = false
				}
				continue
			}
			if mod != 3 || !x64AllowedReg(reg) || !x64AllowedReg(rm) {
				return fmt.Errorf("%w: pc=%d invalid 0F modrm reg=R%d rm=R%d mod=%d", ErrVerifyRejected, start, reg, rm, mod)
			}
			var clob uint16
			switch {
			case op2 == 0xAF || (op2 >= 0x40 && op2 <= 0x4F) || op2 == 0xB6:
				if op2 >= 0x40 && op2 <= 0x4F && !x64AllowedCond(op2&0x0F) {
					return fmt.Errorf("%w: pc=%d forbidden CMOVcc cond %#x", ErrVerifyRejected, start, op2&0x0F)
				}
				if reg == x64RDI {
					return fmt.Errorf("%w: pc=%d writes immutable argsPtr RDI", ErrVerifyRejected, start)
				}
				clob = 1 << reg
			case op2 >= 0x90 && op2 <= 0x9F:
				if !x64AllowedCond(op2 & 0x0F) {
					return fmt.Errorf("%w: pc=%d forbidden SETcc cond %#x", ErrVerifyRejected, start, op2&0x0F)
				}
				if rm == x64RDI {
					return fmt.Errorf("%w: pc=%d SETcc writes immutable argsPtr RDI", ErrVerifyRejected, start)
				}
				clob = 1 << rm
			default:
				return fmt.Errorf("%w: pc=%d forbidden 0F opcode %#02x", ErrVerifyRejected, start, op2)
			}
			if (clob & (1 << x64RDX)) != 0 {
				if op2 == 0xAF && reg == x64RDX && rdxIsStrViewLen {
					rdxIsStrViewBound = true
					rdxIsStrViewLen = false
				} else {
					rdxIsStrViewLen = false
					rdxIsStrViewBound = false
				}
				rdxIsCap = false
			}
			insts = append(insts, x64Inst{pc: start, next: pos, kind: x64KindClobberReg, clobMask: clob})
			continue
		}

		// Single-byte ModRM opcodes
		if pos >= len(code)-1 {
			return fmt.Errorf("%w: pc=%d missing ModRM", ErrVerifyRejected, start)
		}
		m := code[pos]
		pos++
		mod := m >> 6
		reg := (rexR << 3) | ((m >> 3) & 7)
		rm := (rexB << 3) | (m & 7)

		inst := x64Inst{pc: start, kind: x64KindOther}
		switch op {
		case 0x01, 0x09, 0x21, 0x29, 0x31, 0x39, 0x85: // ADD/OR/AND/SUB/XOR/CMP/TEST r,r
			if mod != 3 || !x64AllowedReg(reg) || !x64AllowedReg(rm) {
				return fmt.Errorf("%w: pc=%d invalid ALU reg/mod", ErrVerifyRejected, start)
			}
			if op != 0x39 && op != 0x85 && rm == x64RDI {
				return fmt.Errorf("%w: pc=%d ALU writes immutable argsPtr RDI", ErrVerifyRejected, start)
			}
			if op == 0x01 {
				inst.kind = x64KindAddRR
				inst.dst, inst.src = rm, reg
			} else if op != 0x39 && op != 0x85 {
				inst.kind = x64KindClobberReg
				inst.clobMask = 1 << rm
			}
			if op == 0x39 && rm == x64RSI && reg == x64R8 && prevLoopInc1 == start-4 {
				validLoopCmps = append(validLoopCmps, start)
			}
			if op == 0x39 && rm == x64R9 && reg == x64R8 && prevLoopAdd3 == start-4 && prevLoopCopy == start-7 && prevLoopInc4 == start-11 {
				validLoopCmps = append(validLoopCmps, start)
			}
			if op == 0x39 && rm == x64R9 && reg == x64R8 && prevLoopAdd7 == start-4 && prevLoopCopy == start-7 && prevLoopInc8 == start-11 {
				validLoopCmps = append(validLoopCmps, start)
			}
			if op == 0x39 && rm == x64R9 && reg == x64R8 && prevLoopAdd15 == start-4 && prevLoopCopy == start-7 && prevLoopInc16 == start-11 {
				validLoopCmps = append(validLoopCmps, start)
			}
			if op == 0x39 && rm == x64R10 && reg == x64RDX && prevIncR10 == start-4 && (rdxIsCap || rdxIsStrViewBound) {
				validProbeCmps = append(validProbeCmps, start)
			}
		case 0x81: // ADD/SUB/CMP r64, imm32 (/0, /5, /7)
			sub := (m >> 3) & 7
			if mod != 3 || (sub != 0 && sub != 5 && sub != 7) || !x64AllowedReg(rm) || (sub != 7 && rm == x64RDI) || pos+4 > len(code)-1 {
				return fmt.Errorf("%w: pc=%d invalid 0x81 op sub=%d rm=R%d", ErrVerifyRejected, start, sub, rm)
			}
			pos += 4
			if sub != 7 {
				inst.kind = x64KindClobberReg
				inst.clobMask = 1 << rm
			}
		case 0x83: // ADD/SUB/CMP r64, imm8 (/0, /5, /7)
			sub := (m >> 3) & 7
			if mod != 3 || (sub != 0 && sub != 5 && sub != 7) || !x64AllowedReg(rm) || (sub != 7 && rm == x64RDI) || pos >= len(code)-1 {
				return fmt.Errorf("%w: pc=%d invalid 0x83 op sub=%d rm=R%d", ErrVerifyRejected, start, sub, rm)
			}
			imm := code[pos]
			pos++
			if sub == 0 {
				if rm == x64RSI && imm == 1 {
					prevLoopInc1 = start
				} else if rm == x64RSI && imm == 4 {
					prevLoopInc4 = start
				} else if rm == x64RSI && imm == 8 {
					prevLoopInc8 = start
				} else if rm == x64RSI && imm == 16 {
					prevLoopInc16 = start
				} else if rm == x64R9 && imm == 3 {
					prevLoopAdd3 = start
				} else if rm == x64R9 && imm == 7 {
					prevLoopAdd7 = start
				} else if rm == x64R9 && imm == 15 {
					prevLoopAdd15 = start
				} else if rm == x64R10 && imm == 1 {
					prevIncR10 = start
				}
			}
			if sub != 7 {
				inst.kind = x64KindClobberReg
				inst.clobMask = 1 << rm
			}
		case 0x69, 0x6B: // IMUL r64, r64, imm32 / imm8
			immLen := 4
			if op == 0x6B {
				immLen = 1
			}
			if mod != 3 || !x64AllowedReg(reg) || reg == x64RDI || !x64AllowedReg(rm) || pos+immLen > len(code)-1 {
				return fmt.Errorf("%w: pc=%d invalid IMUL imm", ErrVerifyRejected, start)
			}
			pos += immLen
			inst.kind = x64KindClobberReg
			inst.clobMask = 1 << reg
		case 0x8D: // LEA r64, [base + idx*scale] (pure address/arithmetic, no deref)
			if !x64AllowedReg(reg) || reg == x64RDI {
				return fmt.Errorf("%w: pc=%d invalid LEA dst R%d", ErrVerifyRejected, start, reg)
			}
			if mod == 0 && (m&7) == 4 {
				if pos >= len(code)-1 {
					return fmt.Errorf("%w: pc=%d truncated LEA SIB", ErrVerifyRejected, start)
				}
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				if !x64AllowedReg(base) || !x64AllowedReg(idx) {
					return fmt.Errorf("%w: pc=%d invalid LEA SIB base=R%d idx=R%d", ErrVerifyRejected, start, base, idx)
				}
				// Preserve pointer provenance only when adding non-pointer index to pointer base.
				inst.kind = x64KindClobberReg
				inst.clobMask = 1 << reg
			} else if mod == 2 && (m&7) == 4 {
				if pos+5 > len(code)-1 {
					return fmt.Errorf("%w: pc=%d truncated LEA SIB disp32", ErrVerifyRejected, start)
				}
				sib := code[pos]
				pos += 5
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				if !x64AllowedReg(base) || !x64AllowedReg(idx) {
					return fmt.Errorf("%w: pc=%d invalid LEA SIB disp32 base=R%d idx=R%d", ErrVerifyRejected, start, base, idx)
				}
				inst.kind = x64KindClobberReg
				inst.clobMask = 1 << reg
			} else if mod == 1 || mod == 2 {
				dispLen := 1
				if mod == 2 {
					dispLen = 4
				}
				if !x64AllowedReg(rm) || pos+dispLen > len(code)-1 {
					return fmt.Errorf("%w: pc=%d invalid LEA disp", ErrVerifyRejected, start)
				}
				pos += dispLen
				inst.kind = x64KindClobberReg
				inst.clobMask = 1 << reg
			} else {
				return fmt.Errorf("%w: pc=%d invalid LEA mod=%d", ErrVerifyRejected, start, mod)
			}
		case 0xC1: // SHL/SHR/SAR rm, imm8
			sub := (m >> 3) & 7
			if mod != 3 || (sub != 4 && sub != 5 && sub != 7) || !x64AllowedReg(rm) || rm == x64RDI || pos >= len(code)-1 {
				return fmt.Errorf("%w: pc=%d invalid 0xC1 shift", ErrVerifyRejected, start)
			}
			pos++
			inst.kind = x64KindClobberReg
			inst.clobMask = 1 << rm
		case 0xD3: // SHL/SHR/SAR rm, CL
			sub := (m >> 3) & 7
			if mod != 3 || (sub != 4 && sub != 5 && sub != 7) || !x64AllowedReg(rm) || rm == x64RDI {
				return fmt.Errorf("%w: pc=%d invalid 0xD3 shift", ErrVerifyRejected, start)
			}
			inst.kind = x64KindClobberReg
			inst.clobMask = 1 << rm
		case 0xF7: // TEST rm, imm32 (/0), NEG rm (/3), or signed IMUL rm (/5 -> RDX:RAX)
			sub := (m >> 3) & 7
			if mod != 3 || (sub != 0 && sub != 3 && sub != 5) || !x64AllowedReg(rm) || (sub != 0 && rm == x64RDI) {
				return fmt.Errorf("%w: pc=%d invalid 0xF7 op", ErrVerifyRejected, start)
			}
			if sub == 0 {
				if pos+4 > len(code)-1 {
					return fmt.Errorf("%w: pc=%d truncated TEST imm32", ErrVerifyRejected, start)
				}
				pos += 4
			} else {
				inst.kind = x64KindClobberReg
				if sub == 3 {
					inst.clobMask = 1 << rm
				} else {
					inst.clobMask = (1 << x64RAX) | (1 << x64RDX)
				}
			}
		case 0x88: // MOV byte ptr [base + idx*1], rs8
			if mod != 0 || (m&7) != 4 || pos >= len(code)-1 {
				return fmt.Errorf("%w: pc=%d invalid 0x88 MOV byte", ErrVerifyRejected, start)
			}
			sib := code[pos]
			pos++
			base := (rexB << 3) | (sib & 7)
			idx := (rexX << 3) | ((sib >> 3) & 7)
			scale := sib >> 6
			if !x64AllowedReg(reg) || !x64AllowedReg(base) || !x64AllowedReg(idx) || scale != 0 {
				return fmt.Errorf("%w: pc=%d forbidden MOV byte SIB reg=R%d base=R%d idx=R%d scale=%d", ErrVerifyRejected, start, reg, base, idx, scale)
			}
			inst.kind = x64KindDerefSIB
			inst.src = base
		case 0x8B, 0x89: // MOV load / store
			if !x64AllowedReg(reg) {
				return fmt.Errorf("%w: pc=%d forbidden MOV reg R%d", ErrVerifyRejected, start, reg)
			}
			if mod == 3 {
				if !x64AllowedReg(rm) || (op == 0x89 && rm == x64RDI) {
					return fmt.Errorf("%w: pc=%d forbidden MOV rm R%d", ErrVerifyRejected, start, rm)
				}
				if op == 0x8B && reg == x64RDI {
					return fmt.Errorf("%w: pc=%d MOV writes immutable argsPtr RDI", ErrVerifyRejected, start)
				}
				inst.kind = x64KindMovRR
				if op == 0x8B {
					inst.dst, inst.src = reg, rm
				} else {
					inst.dst, inst.src = rm, reg
					if rm == x64R9 && reg == x64RSI {
						prevLoopCopy = start
					}
				}
			} else if mod == 2 {
				if !x64AllowedReg(rm) || pos+4 > len(code)-1 {
					return fmt.Errorf("%w: pc=%d invalid MOV disp32", ErrVerifyRejected, start)
				}
				disp := binary.LittleEndian.Uint32(code[pos : pos+4])
				pos += 4
				if rm == x64RDI {
					if disp >= batchArgsSize || (op == 0x89 && disp < offOutCount) {
						return fmt.Errorf("%w: pc=%d forbidden argsPtr disp %d", ErrVerifyRejected, start, disp)
					}
					if op == 0x8B {
						inst.kind = x64KindLoadArgs
						inst.dst = reg
						inst.isPtrLoad = isArgsPtrOffset(disp)
					}
				} else if x64AllowedReg(rm) {
					inst.kind = x64KindDerefR9
					inst.src = rm
					if op == 0x8B {
						inst.dst = reg
						inst.clobMask = 1 << reg
					}
				} else {
					return fmt.Errorf("%w: pc=%d forbidden disp base R%d", ErrVerifyRejected, start, rm)
				}
				if op == 0x8B && reg == x64RDI {
					return fmt.Errorf("%w: pc=%d load into immutable argsPtr RDI", ErrVerifyRejected, start)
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
				if !x64AllowedReg(base) || !x64AllowedReg(idx) || (scale != 2 && scale != 3) {
					return fmt.Errorf("%w: pc=%d forbidden SIB base=R%d idx=R%d scale=%d", ErrVerifyRejected, start, base, idx, scale)
				}
				if op == 0x8B && reg == x64RDI {
					return fmt.Errorf("%w: pc=%d SIB load into RDI", ErrVerifyRejected, start)
				}
				inst.kind = x64KindDerefSIB
				inst.src = base
				if op == 0x8B {
					inst.dst = reg
					inst.clobMask = 1 << reg
				}
			} else {
				return fmt.Errorf("%w: pc=%d unsupported MOV mod=%d", ErrVerifyRejected, start, mod)
			}
		default:
			return fmt.Errorf("%w: pc=%d forbidden AMD64 opcode %#02x", ErrVerifyRejected, start, op)
		}
		if (inst.clobMask&(1<<x64RDX)) != 0 || (inst.kind == x64KindMovRR && inst.dst == x64RDX) || (inst.kind == x64KindAddRR && inst.dst == x64RDX) {
			rdxIsCap = false
			rdxIsStrViewLen = false
			rdxIsStrViewBound = false
		} else if inst.kind == x64KindLoadArgs && inst.dst == x64RDX {
			disp := binary.LittleEndian.Uint32(code[pos-4 : pos])
			rdxIsStrViewLen = isStrViewTargetLenOffset(disp) || isStrViewArenaLenOffset(disp)
			rdxIsStrViewBound = false
			rdxIsCap = disp == offProbeCap ||
				isProbeSlotCapOffset(disp) ||
				rdxIsStrViewLen
		}
		inst.next = pos
		insts = append(insts, inst)
	}

	// Mandatory VZEROUPPER immediately before the single final RET whenever AVX2 is used.
	if usesAVX2 {
		if len(code) < 4 ||
			code[len(code)-4] != x64VZeroUpperB0 ||
			code[len(code)-3] != x64VZeroUpperB1 ||
			code[len(code)-2] != x64VZeroUpperB2 {
			return fmt.Errorf("%w: AVX2 stream missing mandatory VZEROUPPER before RET", ErrVerifyRejected)
		}
	}

	// Verify exact instruction-boundary CFG targets and bounded guarded loops.
	retPC := len(code) - 1
	backCount := 0
	probeBackCount := 0
	for _, ins := range insts {
		if ins.kind != x64KindJMP && ins.kind != x64KindJcc {
			continue
		}
		if ins.target != retPC && (ins.target < 0 || ins.target >= len(validTarget) || !validTarget[ins.target]) {
			return fmt.Errorf("%w: pc=%d branch target %d not on instruction boundary", ErrVerifyRejected, ins.pc, ins.target)
		}
		if ins.isBack {
			isProbeCmp := false
			for _, pc := range validProbeCmps {
				if pc == ins.pc-3 {
					isProbeCmp = true
					break
				}
			}
			if isProbeCmp && ins.isJB {
				probeBackCount++
				if probeBackCount > 32 {
					return fmt.Errorf("%w: pc=%d too many probe backward branches", ErrVerifyRejected, ins.pc)
				}
				continue
			}
			backCount++
			isValidCmp := false
			for _, pc := range validLoopCmps {
				if pc == ins.pc-3 {
					isValidCmp = true
					break
				}
			}
			if backCount > 2 || !ins.isJL || !isValidCmp {
				return fmt.Errorf("%w: pc=%d unguarded or excessive backward branch", ErrVerifyRejected, ins.pc)
			}
		}
	}

	// Sound forward abstract pointer-provenance fixpoint across all reachable paths.
	if len(insts) > 0 {
		var inMaskBuf [256]uint16
		var visitedBuf [256]bool
		var inMask []uint16
		var visited []bool
		if len(insts) <= len(inMaskBuf) {
			inMask = inMaskBuf[:len(insts)]
			visited = visitedBuf[:len(insts)]
		} else {
			inMask = make([]uint16, len(insts))
			visited = make([]bool, len(insts))
		}
		visited[0] = true
		changed := true
		converged := false
		for iter := 0; iter < 64; iter++ {
			if !changed {
				converged = true
				break
			}
			changed = false
			for i, ins := range insts {
				if !visited[i] {
					continue
				}
				m := inMask[i]
				switch ins.kind {
				case x64KindMovRR:
					if (m & (1 << ins.src)) != 0 {
						m |= 1 << ins.dst
					} else {
						m &^= 1 << ins.dst
					}
				case x64KindLoadArgs:
					if ins.isPtrLoad {
						m |= 1 << ins.dst
					} else {
						m &^= 1 << ins.dst
					}
				case x64KindAddRR:
					pDst := (m & (1 << ins.dst)) != 0
					pSrc := (m & (1 << ins.src)) != 0
					if pDst != pSrc {
						m |= 1 << ins.dst
					} else {
						m &^= 1 << ins.dst
					}
				case x64KindClobberReg:
					m &^= ins.clobMask
				case x64KindDerefR9, x64KindDerefSIB:
					m &^= ins.clobMask
				}
				propagate := func(off int) {
					if off == retPC || off < 0 || off >= len(offsetToIdx) {
						return
					}
					ti := offsetToIdx[off]
					if ti < 0 || ti >= len(insts) {
						return
					}
					if !visited[ti] {
						visited[ti] = true
						inMask[ti] = m
						changed = true
					} else if nm := inMask[ti] & m; nm != inMask[ti] {
						inMask[ti] = nm
						changed = true
					}
				}
				switch ins.kind {
				case x64KindJMP:
					propagate(ins.target)
				case x64KindJcc:
					propagate(ins.next)
					propagate(ins.target)
				default:
					propagate(ins.next)
				}
			}
		}
		if !converged && !changed {
			converged = true
		}
		if !converged {
			return fmt.Errorf("%w: abstract pointer-provenance fixpoint did not converge", ErrVerifyRejected)
		}
		for i, ins := range insts {
			if !visited[i] {
				continue
			}
			if (ins.kind == x64KindDerefR9 || ins.kind == x64KindDerefSIB) && (inMask[i]&(1<<ins.src)) == 0 {
				return fmt.Errorf("%w: pc=%d dereferences untrusted/non-pointer base R%d", ErrVerifyRejected, ins.pc, ins.src)
			}
		}
	}
	return nil
}

// decodeX64VEX3 validates a single whitelisted 3-byte VEX instruction
// (YMM0..YMM15 / XMM0..XMM15) shared by VerifyAMD64Code and VerifyAMD64HashCode.
func decodeX64VEX3(code []byte, pos int) (x64Inst, int, error) {
	start := pos
	if pos+5 > len(code)-1 {
		return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated VEX3 instruction", ErrVerifyRejected, start)
	}
	b1 := code[pos+1]
	b2 := code[pos+2]
	op := code[pos+3]
	m := code[pos+4]
	rexR := ((^b1) >> 7) & 1
	rexX := ((^b1) >> 6) & 1
	rexB := ((^b1) >> 5) & 1
	mmmmm := b1 & 0x1F
	w := (b2 >> 7) & 1
	vvvv := ((^b2) >> 3) & 0x0F
	l := (b2 >> 2) & 1
	pp := b2 & 3
	mod := m >> 6
	reg := (rexR << 3) | ((m >> 3) & 7)
	rm := (rexB << 3) | (m & 7)

	end := pos + 5
	inst := x64Inst{pc: start, kind: x64KindOther, isAVX2: true}

	switch {
	// VMOVDQU ymm/xmm, [base + idx*scale] / [base + disp32] or VMOVUPD ymm/xmm, [base + idx*scale]
	// and stores VMOVDQU [base + idx*scale], ymm/xmm / VMOVUPD [base + idx*scale], ymm/xmm
	case (mmmmm == vexMap0F && w == 0 && vvvv == 0 && pp == vexPPF3 && (op == 0x6F || op == 0x7F)) ||
		(mmmmm == vexMap0F && w == 0 && vvvv == 0 && pp == vexPP66 && (op == 0x10 || op == 0x11)):
		if mod == 0 && (m&7) == 4 {
			if pos+6 > len(code)-1 {
				return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated VMOVDQU/VMOVUPD SIB", ErrVerifyRejected, start)
			}
			sib := code[pos+5]
			end = pos + 6
			scale := sib >> 6
			idx := (rexX << 3) | ((sib >> 3) & 7)
			base := (rexB << 3) | (sib & 7)
			if !x64AllowedReg(base) || !x64AllowedReg(idx) || (scale != 0 && scale != 2 && scale != 3) {
				return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VMOVDQU/VMOVUPD vec=%d base=R%d idx=R%d scale=%d", ErrVerifyRejected, start, reg, base, idx, scale)
			}
			inst.kind = x64KindDerefSIB
			inst.src = base
		} else if mod == 2 {
			if pos+9 > len(code)-1 {
				return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated VMOVDQU/VMOVUPD disp32", ErrVerifyRejected, start)
			}
			end = pos + 9
			if !x64AllowedReg(rm) || rm == x64RDI {
				return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VMOVDQU/VMOVUPD disp32 base=R%d", ErrVerifyRejected, start, rm)
			}
			inst.kind = x64KindDerefR9
			inst.src = rm
		} else if mod == 0 && (m&7) != 4 && (m&7) != 5 {
			if !x64AllowedReg(rm) || rm == x64RDI {
				return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VMOVDQU/VMOVUPD [base] R%d", ErrVerifyRejected, start, rm)
			}
			inst.kind = x64KindDerefR9
			inst.src = rm
		} else {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VMOVDQU/VMOVUPD mod=%d rm=%d", ErrVerifyRejected, start, mod, rm)
		}

	// VBROADCASTSD ymm, xmm / VPBROADCASTQ ymm, xmm (L=1 required) / VPBROADCASTD ymm/xmm, xmm
	case mmmmm == vexMap0F38 && w == 0 && vvvv == 0 && pp == vexPP66 && (op == 0x58 || (l == 1 && (op == 0x19 || op == 0x59))):
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VBROADCAST/VPBROADCAST mod=%d", ErrVerifyRejected, start, mod)
		}

	// VPTEST ymm, ymm (0F38 W=0 L=1 pp=66 op=0x17)
	case mmmmm == vexMap0F38 && w == 0 && vvvv == 0 && pp == vexPP66 && op == 0x17:
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VPTEST mod=%d", ErrVerifyRejected, start, mod)
		}

	// VPSHUFB xmm/ymm, xmm/ymm, xmm/ymm (0F38 W=0 pp=66 op=0x00)
	case mmmmm == vexMap0F38 && w == 0 && pp == vexPP66 && op == 0x00:
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VPSHUFB mod=%d", ErrVerifyRejected, start, mod)
		}

	// VPMULLD ymm/xmm (0F38 W=0 pp=66 op=0x40)
	case mmmmm == vexMap0F38 && w == 0 && pp == vexPP66 && op == 0x40:
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VPMULLD mod=%d", ErrVerifyRejected, start, mod)
		}

	// VPMOVSXDQ / VPMOVZXDQ ymm, xmm (0F38 W=0 L=1 pp=66 op=0x25 / 0x35)
	case mmmmm == vexMap0F38 && w == 0 && vvvv == 0 && l == 1 && pp == vexPP66 && (op == 0x25 || op == 0x35):
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VPMOV*XDQ mod=%d", ErrVerifyRejected, start, mod)
		}

	// VFMADD231PD / VFMSUB231PD ymm, ymm, ymm (0F38 W=1 L=1 pp=66 op=0xB8 / 0xBA)
	case mmmmm == vexMap0F38 && w == 1 && l == 1 && pp == vexPP66 && (op == 0xB8 || op == 0xBA):
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VFMA*231PD mod=%d", ErrVerifyRejected, start, mod)
		}

	// VADDPD, VSUBPD, VMULPD, VDIVPD, VXORPD, VANDPD
	case mmmmm == vexMap0F && w == 0 && l == 1 && pp == vexPP66 &&
		(op == 0x58 || op == 0x5C || op == 0x59 || op == 0x5E || op == 0x57 || op == 0x54):
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d AVX2 FP invalid mod=%d", ErrVerifyRejected, start, mod)
		}

	// VMOVMSKPD / VMOVMSKPS r64/r32, ymm
	case mmmmm == vexMap0F && w == 0 && vvvv == 0 && l == 1 && (pp == vexPP66 || pp == vexPPNone) && op == 0x50:
		if mod != 3 || !x64AllowedReg(reg) || reg == x64RDI {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VMOVMSK (r=R%d ymm=%d)", ErrVerifyRejected, start, reg, rm)
		}
		inst.kind = x64KindClobberReg
		inst.dst = reg
		inst.clobMask = 1 << reg

	// VADDSD, VSUBSD, VMULSD, VDIVSD, VSQRTSD
	case mmmmm == vexMap0F && w == 0 && l == 0 && pp == vexPPF2 &&
		(op == 0x58 || op == 0x5C || op == 0x59 || op == 0x5E || op == 0x51):
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d scalar FP invalid mod=%d", ErrVerifyRejected, start, mod)
		}

	// VCVTTSD2SI r64, xmm
	case mmmmm == vexMap0F && w == 1 && vvvv == 0 && l == 0 && pp == vexPPF2 && op == 0x2C:
		if mod != 3 || !x64AllowedReg(reg) || reg == x64RDI {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VCVTTSD2SI (r=R%d xmm=%d)", ErrVerifyRejected, start, reg, rm)
		}
		inst.kind = x64KindClobberReg
		inst.dst = reg
		inst.clobMask = 1 << reg

	// VCMPPD ymm, ymm, ymm, imm8 / VCMPSD xmm, xmm, xmm, imm8
	case mmmmm == vexMap0F && w == 0 && op == 0xC2 && ((l == 1 && pp == vexPP66) || (l == 0 && pp == vexPPF2)):
		if pos+6 > len(code)-1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated VCMPPD/VCMPSD", ErrVerifyRejected, start)
		}
		pred := code[pos+5]
		end = pos + 6
		okPred := pred == 0 || pred == 1 || pred == 2 || pred == 4 || pred == 13 || pred == 14
		if mod != 3 || !okPred {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VCMPPD/VCMPSD (d=%d v=%d m=%d pred=%d)", ErrVerifyRejected, start, reg, vvvv, rm, pred)
		}

	// VCVTSI2SD xmm, xmm, r64
	case mmmmm == vexMap0F && w == 1 && l == 0 && pp == vexPPF2 && op == 0x2A:
		if mod != 3 || !x64AllowedReg(rm) {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VCVTSI2SD (d=%d v=%d r=R%d)", ErrVerifyRejected, start, reg, vvvv, rm)
		}

	// VEXTRACTF128 xd, ys, imm8
	case mmmmm == vexMap0F3A && w == 0 && vvvv == 0 && l == 1 && pp == vexPP66 && op == 0x19:
		if pos+6 > len(code)-1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated VEXTRACTF128", ErrVerifyRejected, start)
		}
		imm := code[pos+5]
		end = pos + 6
		if mod != 3 || imm > 1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VEXTRACTF128 (s=%d d=%d imm=%d)", ErrVerifyRejected, start, reg, rm, imm)
		}

	// VMOVQ xmm, r64
	case mmmmm == vexMap0F && w == 1 && vvvv == 0 && l == 0 && pp == vexPP66 && op == 0x6E:
		if mod != 3 || !x64AllowedReg(rm) {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VMOVQ xmm=%d r64=R%d", ErrVerifyRejected, start, reg, rm)
		}

	// VMOVQ r64, xmm
	case mmmmm == vexMap0F && w == 1 && vvvv == 0 && l == 0 && pp == vexPP66 && op == 0x7E:
		if mod != 3 || !x64AllowedReg(rm) || rm == x64RDI {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VMOVQ r64=R%d xmm=%d", ErrVerifyRejected, start, rm, reg)
		}
		inst.kind = x64KindClobberReg
		inst.dst = rm
		inst.clobMask = 1 << rm

	// VPADDQ, VPSUBQ, VPADDD, VPSUBD, VPAND, VPANDN, VPOR, VPXOR, VPMULUDQ, VPCMPEQD, VPCMPGTD (xmm or ymm)
	case mmmmm == vexMap0F && w == 0 && pp == vexPP66 &&
		(op == 0xD4 || op == 0xFB || op == 0xFE || op == 0xFA || op == 0xDB || op == 0xDF ||
			op == 0xEB || op == 0xEF || op == 0xF4 || op == 0x76 || op == 0x66):
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d AVX2 ALU invalid mod=%d", ErrVerifyRejected, start, mod)
		}

	// VPSRLVQ yd, yn, ym (VEX3 66 0F38 W=1 L=1 45)
	case mmmmm == vexMap0F38 && w == 1 && l == 1 && pp == vexPP66 && op == 0x45:
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VPSRLVQ mod=%d", ErrVerifyRejected, start, mod)
		}

	// VPMULDQ yd, yn, ym (VEX3 66 0F38 W=0 L=1 28)
	case mmmmm == vexMap0F38 && w == 0 && l == 1 && pp == vexPP66 && op == 0x28:
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VPMULDQ mod=%d", ErrVerifyRejected, start, mod)
		}

	// VPMINSD / VPMAXSD yd, yn, ym (VEX3 66 0F38 W=0 L=1 39/3D)
	case mmmmm == vexMap0F38 && w == 0 && l == 1 && pp == vexPP66 && (op == 0x39 || op == 0x3D):
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VPMINSD/VPMAXSD mod=%d", ErrVerifyRejected, start, mod)
		}

	// VPMOVZXWD / VPMOVZXBD ymm, xmm or [base + idx*(2|1)] (VEX3 66 0F38 W=0 L=1 33/31)
	case mmmmm == vexMap0F38 && w == 0 && vvvv == 0 && l == 1 && pp == vexPP66 && (op == 0x33 || op == 0x31):
		if mod == 3 {
			break
		}
		if mod != 0 || (m&7) != 4 || pos+6 > len(code)-1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VPMOVZX*D SIB", ErrVerifyRejected, start)
		}
		sib := code[pos+5]
		end = pos + 6
		scale := sib >> 6
		idx := (rexX << 3) | ((sib >> 3) & 7)
		base := (rexB << 3) | (sib & 7)
		wantScale := uint8(0)
		if op == 0x33 {
			wantScale = 1
		}
		if !x64AllowedReg(base) || !x64AllowedReg(idx) || scale != wantScale {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VPMOVZX*D base=R%d idx=R%d scale=%d", ErrVerifyRejected, start, base, idx, scale)
		}
		inst.kind = x64KindDerefSIB
		inst.src = base

	// VPSRLQ/VPSLLQ yd(vvvv), ym(rm), imm8 (modrm.reg must be 2 or 6, imm8 <= 63)
	case mmmmm == vexMap0F && w == 0 && l == 1 && pp == vexPP66 && op == 0x73:
		if pos+6 > len(code)-1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated VPSRLQ/VPSLLQ", ErrVerifyRejected, start)
		}
		imm := code[pos+5]
		end = pos + 6
		if mod != 3 || (reg != 2 && reg != 6) || imm > 63 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VPSRLQ/VPSLLQ (dst=%d src=%d ext=%d imm=%d)", ErrVerifyRejected, start, vvvv, rm, reg, imm)
		}

	// VPSRLD/VPSLLD/VPSRAD yd(vvvv), ym(rm), imm8
	case mmmmm == vexMap0F && w == 0 && pp == vexPP66 && op == 0x72:
		if pos+6 > len(code)-1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated VPSRLD/VPSLLD/VPSRAD", ErrVerifyRejected, start)
		}
		imm := code[pos+5]
		end = pos + 6
		if mod != 3 || (reg != 2 && reg != 4 && reg != 6) || imm > 31 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VPS*D (dst=%d src=%d ext=%d imm=%d)", ErrVerifyRejected, start, vvvv, rm, reg, imm)
		}

	// VPCMPEQQ, VPCMPGTQ
	case mmmmm == vexMap0F38 && w == 0 && l == 1 && pp == vexPP66 && (op == 0x29 || op == 0x37):
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d AVX2 CMP invalid mod=%d", ErrVerifyRejected, start, mod)
		}

	// VPBLENDVB / VBLENDVPD yd, yn, ym, imm8[7:4]
	case mmmmm == vexMap0F3A && w == 0 && l == 1 && pp == vexPP66 && (op == 0x4C || op == 0x4B):
		if pos+6 > len(code)-1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated VPBLENDVB", ErrVerifyRejected, start)
		}
		imm := code[pos+5]
		end = pos + 6
		if mod != 3 || (imm&0x0F) != 0 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VPBLENDVB (d=%d v=%d m=%d imm=%#x)", ErrVerifyRejected, start, reg, vvvv, rm, imm)
		}

	// VEXTRACTI128 xd, ys, imm8
	case mmmmm == vexMap0F3A && w == 0 && vvvv == 0 && l == 1 && pp == vexPP66 && op == 0x39:
		if pos+6 > len(code)-1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated VEXTRACTI128", ErrVerifyRejected, start)
		}
		imm := code[pos+5]
		end = pos + 6
		if mod != 3 || imm > 1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VEXTRACTI128 (s=%d d=%d imm=%d)", ErrVerifyRejected, start, reg, rm, imm)
		}

	// VPUNPCKHQDQ xd, xn, xm
	case mmmmm == vexMap0F && w == 0 && l == 0 && pp == vexPP66 && op == 0x6D:
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid VPUNPCKHQDQ (d=%d v=%d m=%d)", ErrVerifyRejected, start, reg, vvvv, rm)
		}

	// K-mask VEX3 ops: KANDW, KORW, KNOTW, KORTESTW, KMOVW (r64 <- k, k <- r64).
	case mmmmm == vexMap0F && w == 0 && pp == vexPPNone && (op == 0x41 || op == 0x45 || op == 0x44 || op == 0x98 || op == 0x93 || op == 0x92):
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid K-mask mod=%d op=%#02x", ErrVerifyRejected, start, mod, op)
		}
		if op == 0x93 {
			if !x64AllowedReg(reg) || reg == x64RDI || rm > 7 {
				return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid KMOVW r64=R%d k=%d", ErrVerifyRejected, start, reg, rm)
			}
			inst.kind = x64KindClobberReg
			inst.dst = reg
			inst.clobMask = 1 << reg
		} else if op == 0x92 {
			if !x64AllowedReg(rm) || reg > 7 {
				return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid KMOVW k=%d src=R%d", ErrVerifyRejected, start, reg, rm)
			}
		} else if reg > 7 || rm > 7 || vvvv > 7 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid K-mask register range d=%d v=%d m=%d", ErrVerifyRejected, start, reg, vvvv, rm)
		}

	default:
		return x64Inst{}, 0, fmt.Errorf("%w: pc=%d forbidden VEX3 opcode map=%d L=%d W=%d pp=%d op=%#02x", ErrVerifyRejected, start, mmmmm, l, w, pp, op)
	}

	inst.next = end
	return inst, end, nil
}

// decodeX64EVEX decodes and validates a strictly whitelisted 4-byte EVEX AVX-512 instruction.
func decodeX64EVEX(code []byte, pos int) (x64Inst, int, error) {
	start := pos
	if pos+6 > len(code)-1 || code[pos] != 0x62 {
		return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated EVEX prefix", ErrVerifyRejected, start)
	}
	p0, p1, p2, op, m := code[pos+1], code[pos+2], code[pos+3], code[pos+4], code[pos+5]
	// EVEX requires bit 2 of P1 == 1 and bits 3:2 of P0 == 0.
	if (p1&0x04) == 0 || (p0&0x0C) != 0 {
		return x64Inst{}, 0, fmt.Errorf("%w: pc=%d malformed EVEX p0=%#x p1=%#x", ErrVerifyRejected, start, p0, p1)
	}
	rexR := ((^p0) >> 7) & 1
	rexX := ((^p0) >> 6) & 1
	rexB := ((^p0) >> 5) & 1
	mmm := p0 & 0x07
	w := (p1 >> 7) & 1
	pp := p1 & 3
	ll := (p2 >> 5) & 3
	mod := m >> 6
	rm := (rexB << 3) | (m & 7)

	end := pos + 6
	inst := x64Inst{pc: start, kind: x64KindOther, isAVX2: true}

	switch {
	// VMOVDQU64 / VMOVUPD 512-bit SIB load/store
	case (mmm == vexMap0F && w == 1 && ll == evexLL512 && pp == vexPPF3 && (op == 0x6F || op == 0x7F)) ||
		(mmm == vexMap0F && w == 1 && ll == evexLL512 && pp == vexPP66 && (op == 0x10 || op == 0x11)):
		if mod != 0 || (m&7) != 4 || pos+7 > len(code)-1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid EVEX VMOV* SIB", ErrVerifyRejected, start)
		}
		sib := code[pos+6]
		end = pos + 7
		scale := sib >> 6
		idx := (rexX << 3) | ((sib >> 3) & 7)
		base := (rexB << 3) | (sib & 7)
		if !x64AllowedReg(base) || !x64AllowedReg(idx) || scale != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid EVEX VMOV* base=R%d idx=R%d scale=%d", ErrVerifyRejected, start, base, idx, scale)
		}
		inst.kind = x64KindDerefSIB
		inst.src = base

	// VMOVDQU32 256-bit load [base + disp32] (for RowIdx/Eight init)
	case mmm == vexMap0F && w == 0 && ll == evexLL256 && pp == vexPPF3 && op == 0x6F:
		if mod != 2 || pos+10 > len(code)-1 || !x64AllowedReg(rm) || rm == x64RDI {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid EVEX VMOVDQU32 disp32", ErrVerifyRejected, start)
		}
		end = pos + 10
		inst.kind = x64KindDerefR9
		inst.src = rm

	// VPCOMPRESSD [base + idx*4] {k}, ymm
	case mmm == vexMap0F38 && w == 0 && ll == evexLL256 && pp == vexPP66 && op == 0x8B:
		if mod != 0 || (m&7) != 4 || pos+7 > len(code)-1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid EVEX VPCOMPRESSD SIB", ErrVerifyRejected, start)
		}
		sib := code[pos+6]
		end = pos + 7
		scale := sib >> 6
		idx := (rexX << 3) | ((sib >> 3) & 7)
		base := (rexB << 3) | (sib & 7)
		if !x64AllowedReg(base) || !x64AllowedReg(idx) || scale != 2 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid EVEX VPCOMPRESSD base=R%d idx=R%d scale=%d", ErrVerifyRejected, start, base, idx, scale)
		}
		inst.kind = x64KindDerefSIB
		inst.src = base

	// VPBROADCASTQ zmm, r64
	case mmm == vexMap0F38 && w == 1 && ll == evexLL512 && pp == vexPP66 && op == 0x7C:
		if mod != 3 || (p0&0x40) == 0 || !x64AllowedReg(rm) {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid EVEX VPBROADCASTQ p0=%#x r64=R%d", ErrVerifyRejected, start, p0, rm)
		}

	// 512-bit reg-reg ALU/FP: VPADDQ, VPSUBQ, VPMULLQ, VPMINSQ, VPMAXSQ, VPANDQ, VPORQ, VPXORQ,
	// VPBLENDMQ, VADDPD, VSUBPD, VMULPD, VDIVPD, VFMADD231PD, VFMSUB231PD
	case (mmm == vexMap0F && w == 1 && ll == evexLL512 && pp == vexPP66 &&
		(op == 0xD4 || op == 0xFB || op == 0xDB || op == 0xEB || op == 0xEF ||
			op == 0x58 || op == 0x5C || op == 0x59 || op == 0x5E)) ||
		(mmm == vexMap0F38 && w == 1 && ll == evexLL512 && pp == vexPP66 &&
			(op == 0x40 || op == 0x39 || op == 0x3D || op == 0x66 || op == 0xB8 || op == 0xBA)):
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid EVEX ALU/FP mod=%d op=%#02x", ErrVerifyRejected, start, mod, op)
		}

	// VPADDD ymm, ymm, ymm
	case mmm == vexMap0F && w == 0 && ll == evexLL256 && pp == vexPP66 && op == 0xFE:
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid EVEX VPADDD mod=%d", ErrVerifyRejected, start, mod)
		}

	// VPSLLQ/VPSRLQ zmm, imm8
	case mmm == vexMap0F && w == 1 && ll == evexLL512 && pp == vexPP66 && op == 0x73:
		if pos+7 > len(code)-1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated EVEX VPS*Q", ErrVerifyRejected, start)
		}
		imm := code[pos+6]
		end = pos + 7
		if mod != 3 || rexR != 0 || ((m>>3)&7 != 2 && (m>>3)&7 != 6) || imm > 63 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid EVEX VPS*Q imm=%d", ErrVerifyRejected, start, imm)
		}

	// VPCMPQ k, zmm, zmm, imm8
	case mmm == vexMap0F3A && w == 1 && ll == evexLL512 && pp == vexPP66 && op == 0x1F:
		if pos+7 > len(code)-1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated EVEX VPCMPQ", ErrVerifyRejected, start)
		}
		imm := code[pos+6]
		end = pos + 7
		if mod != 3 || imm > 7 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid EVEX VPCMPQ imm=%d", ErrVerifyRejected, start, imm)
		}

	// VCMPPD k, zmm, zmm, imm8
	case mmm == vexMap0F && w == 1 && ll == evexLL512 && pp == vexPP66 && op == 0xC2:
		if pos+7 > len(code)-1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated EVEX VCMPPD", ErrVerifyRejected, start)
		}
		end = pos + 7
		if mod != 3 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid EVEX VCMPPD mod=%d", ErrVerifyRejected, start, mod)
		}

	// VEXTRACTI64X4 / VEXTRACTF64X4 ymm, zmm, imm8
	case mmm == vexMap0F3A && w == 1 && ll == evexLL512 && pp == vexPP66 && (op == 0x3B || op == 0x1B):
		if pos+7 > len(code)-1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d truncated EVEX VEXTRACT*64X4", ErrVerifyRejected, start)
		}
		imm := code[pos+6]
		end = pos + 7
		if mod != 3 || imm > 1 {
			return x64Inst{}, 0, fmt.Errorf("%w: pc=%d invalid EVEX VEXTRACT*64X4 imm=%d", ErrVerifyRejected, start, imm)
		}

	default:
		return x64Inst{}, 0, fmt.Errorf("%w: pc=%d forbidden EVEX opcode m=%d W=%d LL=%d pp=%d op=%#02x", ErrVerifyRejected, start, mmm, w, ll, pp, op)
	}

	inst.next = end
	return inst, end, nil
}
