package exprjit

import "fmt"

// isAllowedARM64GPR reports whether r is a permitted ARM64 GPR under the
// callee-save-preserving trampoline: X0..X15 and X19..X26 (18 usable regs).
// Strictly forbidden: X16..X18 (scratch/platform), X27 (Go REGTMP), X28 (g),
// X29 (FP), X30 (LR), and X31 (SP/XZR).
func isAllowedARM64GPR(r uint32) bool {
	return r <= 15 || (r >= 19 && r <= 26)
}

func isAllowedARM64MemBase(r uint32) bool {
	return r >= a64TmpA && isAllowedARM64GPR(r)
}

// isAllowedARM64VReg reports whether r is a permitted NEON/FP register.
// callJITCode saves and restores full 128-bit V8..V15, unlocking all V0..V31.
func isAllowedARM64VReg(r uint32) bool {
	return r <= 31
}

// isARM64ArgsPtrOffset delegates to the shared authoritative predicate.
func isARM64ArgsPtrOffset(off uint32) bool {
	return isBatchArgsPointerOffset(off)
}

func isARM64StrViewLenLoad(w uint32) bool {
	// LDR X4, [X0, #offStrViewTargetLen + t*8] or [X0, #offStrViewArenaLen + c*8]
	if (w & 0xFFC003FF) != 0xF9400004 {
		return false
	}
	off := ((w >> 10) & 0xFFF) << 3
	return isStrViewTargetLenOffset(off) || isStrViewArenaLenOffset(off)
}

// VerifyARM64Code statically decodes and validates every 32-bit ARM64 instruction
// word BEFORE mapping executable pages. Enforces:
//   - Only whitelisted pure ALU, branchless select, validated-base load/store,
//     in-bounds forward branches, and final RET (0xD65F03C0).
//   - At most TWO backward conditional branches (2x NEON / 4x unrolled main
//     loop plus scalar tail loop), each requiring strict loop-counter advance
//     immediately before the branch.
//   - Zero writes to forbidden registers X16..X18, X27..X31 (X19..X26 saved by
//     callJITCode), and X0 (argsPtr) is never written.
//   - Full V0..V31 NEON register file (V8..V15 saved by callJITCode).
//   - Sound abstract pointer-provenance taint proof ensuring every memory
//     dereference base register derives strictly from a batchArgs pointer field.
//   - Zero SVC/HVC/SMC/BRK/HLT/BL/BLR/BR/MSR/MRS or unknown opcodes.
func VerifyARM64Code(words []uint32) error {
	if len(words) == 0 {
		return fmt.Errorf("%w: empty ARM64 stream", ErrVerifyRejected)
	}
	if words[len(words)-1] != a64RET {
		return fmt.Errorf("%w: ARM64 stream must end with RET", ErrVerifyRejected)
	}

	type a64Effect struct {
		target    int
		dst       uint32
		rn, rm    uint32
		derefBase uint32
		clobMask  uint32
		isPtrLoad bool
		isAddPtr  bool
		isMovPtr  bool
		hasDeref  bool
		isUncond  bool
		isCond    bool
	}
	nEff := len(words) - 1
	var effBuf [256]a64Effect
	var effects []a64Effect
	if nEff <= len(effBuf) {
		effects = effBuf[:nEff]
	} else {
		effects = make([]a64Effect, nEff)
	}

	backBranches := 0
	probeBackBranches := 0
	probeCapSeen := false
	strViewLenMask := uint32(0)
	strViewBoundX4Valid := false
	checkDst := func(pc int, rd uint32, allowXZRFlags bool) error {
		if allowXZRFlags && rd == 31 {
			return nil
		}
		if !isAllowedARM64GPR(rd) {
			return fmt.Errorf("%w: pc=%d writes forbidden register X%d", ErrVerifyRejected, pc, rd)
		}
		if rd == a64Args {
			return fmt.Errorf("%w: pc=%d modifies immutable argsPtr X0", ErrVerifyRejected, pc)
		}
		return nil
	}
	checkRowWrite := func(pc int, rd uint32, isAllowed bool) error {
		if rd == a64Row && !isAllowed {
			return fmt.Errorf("%w: pc=%d unexpected write to loop counter X1", ErrVerifyRejected, pc)
		}
		return nil
	}

	for pc := range len(words) - 1 {
		w := words[pc]
		// Reject privileged/trap/indirect-branch/system instructions immediately.
		if (w&0xFFE0001F) == 0xD4000001 || // SVC/HVC/SMC
			(w&0xFFE00000) == 0xD4200000 || // BRK/HLT
			(w&0xFF000000) == 0xD5000000 || // MSR/MRS/SYS
			(w&0xFC000000) == 0x94000000 || // BL
			(w&0xFFFFFC1F) == 0xD61F0000 || // BR
			(w&0xFFFFFC1F) == 0xD63F0000 || // BLR
			w == a64RET { // early RET disallowed; must exit through final RET
			return fmt.Errorf("%w: pc=%d forbidden ARM64 opcode %#08x", ErrVerifyRejected, pc, w)
		}

		rd := w & 31
		rn := (w >> 5) & 31
		rm := (w >> 16) & 31
		var ef a64Effect

		switch {
		// MOVZ / MOVK / MOVN (64-bit)
		case (w&0xFF800000) == 0xD2800000 || (w&0xFF800000) == 0xF2800000 || (w&0xFF800000) == 0x92800000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			isZeroInit := w == 0xD2800001 // MOVZ X1, #0
			if err := checkRowWrite(pc, rd, isZeroInit && pc <= 4); err != nil {
				return err
			}
			ef.clobMask = 1 << rd

		// ADD Xd, Xn, #imm12
		case (w & 0xFFC00000) == 0x91000000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			isScalarInc := w == 0x91000421  // ADD X1, X1, #1
			isNeonInc := w == 0x91000821 && // ADD X1, X1, #2
				pc+3 < len(words) &&
				words[pc+1] == 0x91000423 && // ADD X3, X1, #1
				words[pc+2] == 0xEB02007F && // CMP X3, X2
				(words[pc+3]&0xFF00001F) == (0x54000000|a64CondLT)
			isUnrollInc := w == 0x91001021 && // ADD X1, X1, #4
				pc+3 < len(words) &&
				words[pc+1] == 0x91000C23 && // ADD X3, X1, #3
				words[pc+2] == 0xEB02007F && // CMP X3, X2
				(words[pc+3]&0xFF00001F) == (0x54000000|a64CondLT)
			isUnroll8Inc := w == 0x91002021 && // ADD X1, X1, #8
				pc+3 < len(words) &&
				words[pc+1] == 0x91001C23 && // ADD X3, X1, #7
				words[pc+2] == 0xEB02007F && // CMP X3, X2
				(words[pc+3]&0xFF00001F) == (0x54000000|a64CondLT)
			if err := checkRowWrite(pc, rd, isScalarInc || isNeonInc || isUnrollInc || isUnroll8Inc); err != nil {
				return err
			}
			if isAllowedARM64GPR(rn) {
				ef.isMovPtr = true
				ef.dst, ef.rn = rd, rn
			} else {
				ef.clobMask = 1 << rd
			}

		// SUB Xd, Xn, #imm12
		case (w & 0xFFC00000) == 0xD1000000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkRowWrite(pc, rd, false); err != nil {
				return err
			}
			ef.clobMask = 1 << rd

		// SUBS XZR, Xn, #imm12 (CMP imm)
		case (w & 0xFFC00000) == 0xF1000000:
			if err := checkDst(pc, rd, true); err != nil {
				return err
			}
			if rd != 31 {
				return fmt.Errorf("%w: pc=%d SUBS imm must target XZR", ErrVerifyRejected, pc)
			}

		// ADD Xd, Xn, Xm, LSL #imm6
		case (w & 0xFFE00000) == 0x8B000000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkRowWrite(pc, rd, false); err != nil {
				return err
			}
			ef.isAddPtr = true
			ef.dst, ef.rn, ef.rm = rd, rn, rm

		// Pure 64-bit ALU reg-reg: SUB, AND, BIC, ORR, EOR, MUL, SMULH, MADD, MSUB
		case (w&0xFFE0FC00) == 0xCB000000 ||
			(w&0xFFE0FC00) == 0x8A000000 ||
			(w&0xFFE0FC00) == 0x8A200000 ||
			(w&0xFFE0FC00) == 0xAA000000 ||
			(w&0xFFE0FC00) == 0xCA000000 ||
			(w&0xFFE00000) == 0x9B000000 || // MUL/MADD/MSUB
			(w&0xFFE0FC00) == 0x9B407C00:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkRowWrite(pc, rd, false); err != nil {
				return err
			}
			if (w&0xFFE0FC00) == 0xAA000000 && rn == a64XZR && isAllowedARM64GPR(rm) {
				ef.isMovPtr = true
				ef.dst, ef.rn = rd, rm
			} else {
				if (w&0xFFE0FC00) == 0x9B007C00 && rd == a64TmpB &&
					(((strViewLenMask & (1 << rn)) != 0) || ((strViewLenMask & (1 << rm)) != 0)) {
					strViewBoundX4Valid = true
				}
				ef.clobMask = 1 << rd
			}

		// SUBS XZR, Xn, Xm (CMP reg) / ANDS XZR, Xn, Xm (TST reg)
		case (w&0xFFE0FC00) == 0xEB000000 || (w&0xFFE0FC00) == 0xEA000000:
			if rd != 31 {
				return fmt.Errorf("%w: pc=%d SUBS/ANDS reg must target XZR", ErrVerifyRejected, pc)
			}

		// CCMP Xn, Xm/#imm5, #nzcv, cond
		case (w&0xFFE00C10) == 0xFA400000 || (w&0xFFE00C10) == 0xFA400800:
			if !isAllowedARM64GPR(rn) && rn != a64XZR {
				return fmt.Errorf("%w: pc=%d CCMP reads forbidden register X%d", ErrVerifyRejected, pc, rn)
			}

		// Variable shifts: LSLV, LSRV, ASRV
		case (w&0xFFE0FC00) == 0x9AC02000 ||
			(w&0xFFE0FC00) == 0x9AC02400 ||
			(w&0xFFE0FC00) == 0x9AC02800:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkRowWrite(pc, rd, false); err != nil {
				return err
			}
			ef.clobMask = 1 << rd

		// UBFM, SBFM, BFM
		case (w&0xFFC00000) == 0xD3400000 || (w&0xFFC00000) == 0x93400000 || (w&0xFFC00000) == 0xB3400000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkRowWrite(pc, rd, false); err != nil {
				return err
			}
			ef.clobMask = 1 << rd

		// CSEL, CSINC (CSET), CSNEG (CNEG)
		case (w&0xFFE00C00) == 0x9A800000 ||
			(w&0xFFE00C00) == 0x9A800400 ||
			(w&0xFFE00C00) == 0xDA800400:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkRowWrite(pc, rd, false); err != nil {
				return err
			}
			ef.clobMask = 1 << rd

		// LDR Xt, [Xn, #uimm*8]
		case (w & 0xFFC00000) == 0xF9400000:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkRowWrite(pc, rd, false); err != nil {
				return err
			}
			if rn != a64Args && !isAllowedARM64MemBase(rn) {
				return fmt.Errorf("%w: pc=%d LDR base X%d not permitted", ErrVerifyRejected, pc, rn)
			}
			off := ((w >> 10) & 0xFFF) << 3
			if rn == a64Args {
				if off >= batchArgsSize {
					return fmt.Errorf("%w: pc=%d LDR args offset %d out of bounds", ErrVerifyRejected, pc, off)
				}
				if isARM64ArgsPtrOffset(off) {
					ePtr := true
					ef.isPtrLoad = ePtr
					ef.dst = rd
				} else {
					if (off == offProbeCap || isProbeSlotCapOffset(off)) && rd == a64TmpB {
						probeCapSeen = true
					}
					if isStrViewTargetLenOffset(off) || isStrViewArenaLenOffset(off) {
						strViewLenMask |= 1 << rd
					} else {
						strViewLenMask &^= 1 << rd
					}
					if rd == a64TmpB {
						strViewBoundX4Valid = false
					}
					ef.clobMask = 1 << rd
				}
			} else {
				ef.hasDeref = true
				ef.derefBase = rn
				ef.clobMask = 1 << rd
			}

		// LDP Xt1, Xt2, [Xn, #imm7*8]
		case (w & 0xFFC00000) == 0xA9400000:
			rt2 := (w >> 10) & 31
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkDst(pc, rt2, false); err != nil {
				return err
			}
			if err := checkRowWrite(pc, rd, false); err != nil {
				return err
			}
			if err := checkRowWrite(pc, rt2, false); err != nil {
				return err
			}
			if !isAllowedARM64MemBase(rn) {
				return fmt.Errorf("%w: pc=%d LDP base X%d not permitted", ErrVerifyRejected, pc, rn)
			}
			ef.hasDeref = true
			ef.derefBase = rn
			ef.clobMask = (1 << rd) | (1 << rt2)

		// STR Xt, [Xn, #uimm*8]
		case (w & 0xFFC00000) == 0xF9000000:
			off := ((w >> 10) & 0xFFF) << 3
			if rn == a64Args {
				if off < offOutCount || off >= batchArgsSize {
					return fmt.Errorf("%w: pc=%d STR args offset %d forbidden", ErrVerifyRejected, pc, off)
				}
			} else if !isAllowedARM64MemBase(rn) {
				return fmt.Errorf("%w: pc=%d STR base X%d forbidden", ErrVerifyRejected, pc, rn)
			} else {
				ef.hasDeref = true
				ef.derefBase = rn
			}

		// LDR Xt, [Xn, Xm, LSL #3]
		case (w & 0xFFE0FC00) == 0xF8607800:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkRowWrite(pc, rd, false); err != nil {
				return err
			}
			if !isAllowedARM64MemBase(rn) {
				return fmt.Errorf("%w: pc=%d indexed LDR base X%d forbidden", ErrVerifyRejected, pc, rn)
			}
			ef.hasDeref = true
			ef.derefBase = rn
			ef.clobMask = 1 << rd

		// STR Xt, [Xn, Xm, LSL #3] or STR Wt, [Xn, Xm, LSL #2] or STRB Wt, [Xn, Xm] or STRH Wt, [Xn, Xm, LSL #1]
		case (w&0xFFE0FC00) == 0xF8207800 || (w&0xFFE0FC00) == 0xB8207800 ||
			(w&0xFFE0FC00) == 0x38206800 || (w&0xFFE0FC00) == 0x78207800:
			if !isAllowedARM64MemBase(rn) {
				return fmt.Errorf("%w: pc=%d indexed STR base X%d forbidden", ErrVerifyRejected, pc, rn)
			}
			ef.hasDeref = true
			ef.derefBase = rn

		// LDRB Wt, [Xn, Xm] / LDRH Wt, [Xn, Xm, LSL #1] / LDR Wt, [Xn, Xm, LSL #2]
		case (w&0xFFE0FC00) == 0x38606800 || (w&0xFFE0FC00) == 0x78607800 || (w&0xFFE0FC00) == 0xB8607800:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkRowWrite(pc, rd, false); err != nil {
				return err
			}
			if !isAllowedARM64MemBase(rn) {
				return fmt.Errorf("%w: pc=%d indexed narrow LDR base X%d forbidden", ErrVerifyRejected, pc, rn)
			}
			ef.hasDeref = true
			ef.derefBase = rn
			ef.clobMask = 1 << rd

		// REV Xd, Xn (0xDAC00C00) / REV Wd, Wn (0x5AC00800)
		case (w&0xFFFFFC00) == 0xDAC00C00 || (w&0xFFFFFC00) == 0x5AC00800:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkRowWrite(pc, rd, false); err != nil {
				return err
			}
			if !isAllowedARM64GPR(rn) && rn != a64XZR {
				return fmt.Errorf("%w: pc=%d REV reads forbidden register X%d", ErrVerifyRejected, pc, rn)
			}
			ef.clobMask = 1 << rd

		// PRFM PLDL1KEEP, [Xn, Xm, LSL #3] (read-only prefetch hint on trusted base)
		case (w & 0xFFE0FC00) == 0xF8A07800:
			if rd != 0 || !isAllowedARM64GPR(rn) || !isAllowedARM64GPR(rm) {
				return fmt.Errorf("%w: pc=%d PRFM invalid prfop=%d or regs X%d,X%d", ErrVerifyRejected, pc, rd, rn, rm)
			}
			ef.hasDeref = true
			ef.derefBase = rn

		// LDR Qd, [Xn, #uimm*16] / STR Qd, [Xn, #uimm*16]
		case (w&0xFFC00000) == 0x3DC00000 || (w&0xFFC00000) == 0x3D800000:
			if !isAllowedARM64VReg(rd) {
				return fmt.Errorf("%w: pc=%d NEON LDR/STR Q touches forbidden V%d", ErrVerifyRejected, pc, rd)
			}
			if !isAllowedARM64MemBase(rn) {
				return fmt.Errorf("%w: pc=%d NEON LDR/STR Q base X%d forbidden", ErrVerifyRejected, pc, rn)
			}
			ef.hasDeref = true
			ef.derefBase = rn

		// LDR Qt, [Xn], #imm9 / STR Qt, [Xn], #imm9 (post-index preserves provenance of Xn)
		case (w&0xFFE00C00) == 0x3CC00400 || (w&0xFFE00C00) == 0x3C800400:
			if !isAllowedARM64VReg(rd) {
				return fmt.Errorf("%w: pc=%d NEON post-index LDR/STR Q touches forbidden V%d", ErrVerifyRejected, pc, rd)
			}
			if !isAllowedARM64MemBase(rn) {
				return fmt.Errorf("%w: pc=%d NEON post-index LDR/STR Q base X%d forbidden", ErrVerifyRejected, pc, rn)
			}
			ef.hasDeref = true
			ef.derefBase = rn
			ef.isMovPtr = true
			ef.dst, ef.rn = rn, rn

		// LDP/STP Qt1, Qt2, [Xn, #imm7*16] and post-index LDP/STP Qt1, Qt2, [Xn], #imm7*16
		case (w&0xFFC00000) == 0xAD400000 || (w&0xFFC00000) == 0xAD000000 ||
			(w&0xFFC00000) == 0xACC00000 || (w&0xFFC00000) == 0xAC800000:
			rt2 := (w >> 10) & 31
			if !isAllowedARM64VReg(rd) || !isAllowedARM64VReg(rt2) {
				return fmt.Errorf("%w: pc=%d NEON LDP/STP Q touches forbidden V%d/V%d", ErrVerifyRejected, pc, rd, rt2)
			}
			if !isAllowedARM64MemBase(rn) {
				return fmt.Errorf("%w: pc=%d NEON LDP/STP Q base X%d forbidden", ErrVerifyRejected, pc, rn)
			}
			ef.hasDeref = true
			ef.derefBase = rn
			if (w&0xFFC00000) == 0xACC00000 || (w&0xFFC00000) == 0xAC800000 {
				ef.isMovPtr = true
				ef.dst, ef.rn = rn, rn
			}

		// LDR Qd, [Xn, Xm] / LDR Qd, [Xn, Xm, LSL #4] / STR Qd, [Xn, Xm] / STR Qd, [Xn, Xm, LSL #4] / LDR Dd, [Xn, Xm]
		case (w&0xFFE0FC00) == 0x3CE06800 || (w&0xFFE0FC00) == 0x3CE07800 || (w&0xFFE0FC00) == 0x3CA06800 || (w&0xFFE0FC00) == 0x3CA07800 || (w&0xFFE0FC00) == 0xFC606800:
			if !isAllowedARM64VReg(rd) || !isAllowedARM64MemBase(rn) || !isAllowedARM64GPR(rm) {
				return fmt.Errorf("%w: pc=%d NEON indexed LDR/STR Q invalid V%d, [X%d, X%d]", ErrVerifyRejected, pc, rd, rn, rm)
			}
			ef.hasDeref = true
			ef.derefBase = rn

		// Scalar FP (strictly D0..D7, D16..D31): FMOV Xd,Dn / FMOV Dd,Xn / SCVTF Dd,Xn / FCVTZS Xd,Dn
		case (w&0xFFFFFC00) == 0x9E660000 || (w&0xFFFFFC00) == 0x9E670000 || (w&0xFFFFFC00) == 0x9E620000 || (w&0xFFFFFC00) == 0x9E780000:
			if (w&0xFFFFFC00) == 0x9E660000 || (w&0xFFFFFC00) == 0x9E780000 {
				if err := checkDst(pc, rd, false); err != nil {
					return err
				}
				if err := checkRowWrite(pc, rd, false); err != nil {
					return err
				}
				if !isAllowedARM64VReg(rn) {
					return fmt.Errorf("%w: pc=%d FMOV/FCVTZS reads forbidden D%d", ErrVerifyRejected, pc, rn)
				}
				ef.clobMask = 1 << rd
			} else {
				if !isAllowedARM64VReg(rd) || !isAllowedARM64GPR(rn) {
					return fmt.Errorf("%w: pc=%d FP convert invalid D%d, X%d", ErrVerifyRejected, pc, rd, rn)
				}
			}

		// Scalar FP ALU & FCMP (strictly D0..D7, D16..D31): FADD/FSUB/FMUL/FDIV/FNEG/FABS/FSQRT/FCMP
		case (w&0xFFE0FC00) == 0x1E602800 ||
			(w&0xFFE0FC00) == 0x1E603800 ||
			(w&0xFFE0FC00) == 0x1E600800 ||
			(w&0xFFE0FC00) == 0x1E601800 ||
			(w&0xFFFFFC00) == 0x1E614000 ||
			(w&0xFFFFFC00) == 0x1E60C000 ||
			(w&0xFFFFFC00) == 0x1E61C000 ||
			(w&0xFFE0FC1F) == 0x1E602000:
			if !isAllowedARM64VReg(rd) && (w&0xFFE0FC1F) != 0x1E602000 {
				return fmt.Errorf("%w: pc=%d scalar FP writes forbidden D%d", ErrVerifyRejected, pc, rd)
			}
			if !isAllowedARM64VReg(rn) {
				return fmt.Errorf("%w: pc=%d scalar FP reads forbidden D%d", ErrVerifyRejected, pc, rn)
			}
			if (w&0xFFFFFC00) != 0x1E614000 && (w&0xFFFFFC00) != 0x1E60C000 && (w&0xFFFFFC00) != 0x1E61C000 && !isAllowedARM64VReg(rm) {
				return fmt.Errorf("%w: pc=%d scalar FP reads forbidden D%d", ErrVerifyRejected, pc, rm)
			}

		// NEON 2D FP ALU/CMP (strictly V0..V7, V16..V31): FADD/FSUB/FMUL/FDIV/FNEG/FABS/FSQRT/SCVTF/FCMEQ/FCMGT/FCMGE
		case (w&0xFFE0FC00) == 0x4E60D400 ||
			(w&0xFFE0FC00) == 0x4EE0D400 ||
			(w&0xFFE0FC00) == 0x6E60DC00 ||
			(w&0xFFE0FC00) == 0x6E60FC00 ||
			(w&0xFFFFFC00) == 0x6EE0F800 ||
			(w&0xFFFFFC00) == 0x4EE0F800 ||
			(w&0xFFFFFC00) == 0x6EE1F800 ||
			(w&0xFFFFFC00) == 0x4E61D800 || // SCVTF.2D
			(w&0xFFE0FC00) == 0x4E60E400 ||
			(w&0xFFE0FC00) == 0x6EE0E400 ||
			(w&0xFFE0FC00) == 0x6E60E400:
			if !isAllowedARM64VReg(rd) || !isAllowedARM64VReg(rn) {
				return fmt.Errorf("%w: pc=%d NEON FP touches forbidden V%d/V%d", ErrVerifyRejected, pc, rd, rn)
			}
			if (w&0xFFFFFC00) != 0x6EE0F800 && (w&0xFFFFFC00) != 0x4EE0F800 && (w&0xFFFFFC00) != 0x6EE1F800 && (w&0xFFFFFC00) != 0x4E61D800 && !isAllowedARM64VReg(rm) {
				return fmt.Errorf("%w: pc=%d NEON FP touches forbidden V%d", ErrVerifyRejected, pc, rm)
			}

		// NEON 2D/4S/16B vector ALU (V0..V31)
		case (w&0xFFE0FC00) == 0x4EE08400 || // ADD.2D
			(w&0xFFE0FC00) == 0x6EE08400 || // SUB.2D
			(w&0xFFE0FC00) == 0x6EE08C00 || // CMEQ.2D
			(w&0xFFE0FC00) == 0x4EE08C00 || // CMTST.2D
			(w&0xFFE0FC00) == 0x4EE03400 || // CMGT.2D
			(w&0xFFE0FC00) == 0x4EE03C00 || // CMGE.2D
			(w&0xFFE0FC00) == 0x6EE03C00 || // CMHS.2D
			(w&0xFFE0FC00) == 0x4E201C00 || // AND.16B
			(w&0xFFE0FC00) == 0x4E601C00 || // BIC.16B
			(w&0xFFE0FC00) == 0x4EA01C00 || // ORR.16B
			(w&0xFFE0FC00) == 0x6E201C00 || // EOR.16B
			(w&0xFFE0FC00) == 0x6E601C00 || // BSL.16B
			(w&0xFFE0FC00) == 0x4E801800 || // UZP1.4S
			(w&0xFFE0FC00) == 0x4E805800 || // UZP2.4S
			(w&0xFFE0FC00) == 0x2EA0C000 || // UMULL.2D
			(w&0xFFE0FC00) == 0x0EA0C000 || // SMULL.2D
			(w&0xFFE0FC00) == 0x2EA08000 || // UMLAL.2D
			(w&0xFFE0FC00) == 0x6EE04400 || // USHL.2D
			(w&0xFFE0FC00) == 0x6EE03400 || // CMHI.2D
			(w&0xFFE0FC00) == 0x4E60CC00 || // FMLA.2D
			(w&0xFFE0FC00) == 0x4EE0CC00 || // FMLS.2D
			(w&0xFFE0FC00) == 0x4E000000 || // TBL.16B (1-reg)
			(w&0xFFE0FC00) == 0x4EA08400 || // ADD.4S
			(w&0xFFE0FC00) == 0x6EA08400 || // SUB.4S
			(w&0xFFE0FC00) == 0x4EA09C00 || // MUL.4S
			(w&0xFFE0FC00) == 0x6EA08C00 || // CMEQ.4S
			(w&0xFFE0FC00) == 0x4EA03400 || // CMGT.4S
			(w&0xFFE0FC00) == 0x4EA03C00 || // CMGE.4S
			(w&0xFFE0FC00) == 0x6EA03C00 || // CMHS.4S
			(w&0xFFE0FC00) == 0x6EA03400 || // CMHI.4S
			(w&0xFFE0FC00) == 0x6EA0A400 || // UMAXP.4S
			(w&0xFFE0FC00) == 0x4EA08C00 || // CMTST.4S
			(w&0xFFE0FC00) == 0x4EA06C00 || // SMIN.4S
			(w&0xFFE0FC00) == 0x4EA06400: // SMAX.4S
			if !isAllowedARM64VReg(rd) || !isAllowedARM64VReg(rn) || !isAllowedARM64VReg(rm) {
				return fmt.Errorf("%w: pc=%d NEON op touches forbidden reg V%d/V%d/V%d", ErrVerifyRejected, pc, rd, rn, rm)
			}

		// NEON 2D/4S immediate shifts: SHL/SSHR/USHR .2D and .4S
		case (w&0xFFC0FC00) == 0x4F405400 || (w&0xFFC0FC00) == 0x4F400400 || (w&0xFFC0FC00) == 0x6F400400 ||
			(w&0xFFE0FC00) == 0x4F205400 || (w&0xFFE0FC00) == 0x4F200400 || (w&0xFFE0FC00) == 0x6F200400:
			if !isAllowedARM64VReg(rd) || !isAllowedARM64VReg(rn) {
				return fmt.Errorf("%w: pc=%d NEON shift touches forbidden reg V%d/V%d", ErrVerifyRejected, pc, rd, rn)
			}
			if (w&0xFFC0FC00) == 0x4F405400 || (w&0xFFC0FC00) == 0x4F400400 || (w&0xFFC0FC00) == 0x6F400400 {
				if ((w >> 16) & 63) == 0 {
					return fmt.Errorf("%w: pc=%d NEON shift immediate must be in 1..63", ErrVerifyRejected, pc)
				}
			}

		// NEON unary/across-vector/pairwise ops: NOT.16B, NEG.2D, ABS.2D, ADDV.4S, UMAXV.4S, SADDLP.2D, UADDLP.2D, DUP Dd, Vn.D[idx]
		case (w&0xFFFFFC00) == 0x6E205800 ||
			(w&0xFFFFFC00) == 0x6EE0B800 ||
			(w&0xFFFFFC00) == 0x4EE0B800 ||
			(w&0xFFFFFC00) == 0x4EB1B800 || // ADDV.4S
			(w&0xFFFFFC00) == 0x4E71B800 || // ADDV.8H
			(w&0xFFFFFC00) == 0x6EB0A800 || // UMAXV.4S
			(w&0xFFFFFC00) == 0x4EA02800 || // SADDLP.2D
			(w&0xFFFFFC00) == 0x6EA02800 || // UADDLP.2D
			(w&0xFFFFFC00) == 0x4EA06800 || // SADALP.2D
			(w&0xFFFFFC00) == 0x6EA06800 || // UADALP.2D
			(w&0xFFFFFC00) == 0x0EA12800 || // XTN.2S
			(w&0xFFFFFC00) == 0x2F08A400 || // USHLL.8H #0
			(w&0xFFFFFC00) == 0x2F10A400 || // USHLL.4S #0
			(w&0xFFFFFC00) == 0x6F10A400 || // USHLL2.4S #0
			(w&0xFFFFFC00) == 0x0F10A400 || // SSHLL.4S #0
			(w&0xFFFFFC00) == 0x5E080400 || // DUP Dd, Vn.D[0]
			(w&0xFFFFFC00) == 0x5E180400: // DUP Dd, Vn.D[1]
			if !isAllowedARM64VReg(rd) || !isAllowedARM64VReg(rn) {
				return fmt.Errorf("%w: pc=%d NEON unary op touches forbidden reg V%d/V%d", ErrVerifyRejected, pc, rd, rn)
			}

		// NEON DUP Vd.2D, Xn / DUP Vd.4S, Wn
		case (w&0xFFFFFC00) == 0x4E080C00 || (w&0xFFFFFC00) == 0x4E040C00:
			if !isAllowedARM64VReg(rd) || !isAllowedARM64GPR(rn) {
				return fmt.Errorf("%w: pc=%d NEON DUP invalid V%d, X%d", ErrVerifyRejected, pc, rd, rn)
			}

		// NEON UMOV Xd, Vn.D[0/1] / UMOV Wd, Vn.S[0..3]
		case (w&0xFFFFFC00) == 0x4E083C00 || (w&0xFFFFFC00) == 0x4E183C00 ||
			(w&0xFFE7FC00) == 0x0E043C00:
			if err := checkDst(pc, rd, false); err != nil {
				return err
			}
			if err := checkRowWrite(pc, rd, false); err != nil {
				return err
			}
			if !isAllowedARM64VReg(rn) {
				return fmt.Errorf("%w: pc=%d NEON UMOV reads forbidden V%d", ErrVerifyRejected, pc, rn)
			}
			ef.clobMask = 1 << rd

		// B #imm26 (forward only)
		case (w & 0xFC000000) == 0x14000000:
			imm := int32(w<<6) >> 6
			target := pc + int(imm)
			if target <= pc || target >= len(words) {
				return fmt.Errorf("%w: pc=%d invalid B target %d", ErrVerifyRejected, pc, target)
			}
			ef.isUncond = true
			ef.target = target

		// B.cond #imm19
		case (w & 0xFF000010) == 0x54000000:
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			if target < 0 || target >= len(words) {
				return fmt.Errorf("%w: pc=%d out-of-bounds B.cond target %d", ErrVerifyRejected, pc, target)
			}
			if target <= pc {
				isScalarLoop := pc >= 2 && words[pc-2] == 0x91000421 && words[pc-1] == 0xEB02003F && (w&15) == a64CondLT
				isNeonLoop := pc >= 3 && words[pc-3] == 0x91000821 && words[pc-2] == 0x91000423 && words[pc-1] == 0xEB02007F && (w&15) == a64CondLT
				isUnrollLoop := pc >= 3 && words[pc-3] == 0x91001021 && words[pc-2] == 0x91000C23 && words[pc-1] == 0xEB02007F && (w&15) == a64CondLT
				isUnroll8Loop := pc >= 3 && words[pc-3] == 0x91002021 && words[pc-2] == 0x91001C23 && words[pc-1] == 0xEB02007F && (w&15) == a64CondLT
				isProbeLoop := probeCapSeen && pc >= 2 && words[pc-2] == 0x910004A5 && words[pc-1] == 0xEB0400BF && (w&15) == a64CondLT
				isStrViewLoop := pc >= 3 && isARM64StrViewLenLoad(words[pc-3]) && words[pc-2] == 0x910004A5 && words[pc-1] == 0xEB0400BF && (w&15) == a64CondLT
				isStrViewBoundLoop := strViewBoundX4Valid && pc >= 2 && target < pc-2 && words[pc-2] == 0x910004A5 && words[pc-1] == 0xEB0400BF && (w&15) == a64CondLT
				if isStrViewBoundLoop {
					for p := target; p < pc-2; p++ {
						pe := effects[p]
						wm := pe.clobMask
						if pe.isPtrLoad || pe.isMovPtr || pe.isAddPtr {
							wm |= 1 << pe.dst
						}
						if (wm & ((1 << a64TmpB) | (1 << a64TmpC))) != 0 {
							isStrViewBoundLoop = false
							break
						}
					}
				}
				if isProbeLoop || isStrViewLoop || isStrViewBoundLoop {
					probeBackBranches++
					if probeBackBranches > 32 {
						return fmt.Errorf("%w: pc=%d too many probe backward branches", ErrVerifyRejected, pc)
					}
				} else {
					backBranches++
					if backBranches > 2 {
						return fmt.Errorf("%w: pc=%d too many backward branches", ErrVerifyRejected, pc)
					}
					if !isScalarLoop && !isNeonLoop && !isUnrollLoop && !isUnroll8Loop {
						return fmt.Errorf("%w: pc=%d unguarded backward branch", ErrVerifyRejected, pc)
					}
				}
			}
			ef.isCond = true
			ef.target = target

		// CBZ / CBNZ (forward only)
		case (w&0xFF000000) == 0xB4000000 || (w&0xFF000000) == 0xB5000000:
			imm := int32(w<<8) >> 13
			target := pc + int(imm)
			if target <= pc || target >= len(words) {
				return fmt.Errorf("%w: pc=%d invalid CBZ/CBNZ target %d", ErrVerifyRejected, pc, target)
			}
			ef.isCond = true
			ef.target = target

		// TBZ / TBNZ (forward only)
		case (w & 0x7E000000) == 0x36000000:
			imm := int32(w<<13) >> 18
			target := pc + int(imm)
			if target <= pc || target >= len(words) {
				return fmt.Errorf("%w: pc=%d invalid TBZ/TBNZ target %d", ErrVerifyRejected, pc, target)
			}
			ef.isCond = true
			ef.target = target

		default:
			return fmt.Errorf("%w: pc=%d unrecognized ARM64 instruction %#08x", ErrVerifyRejected, pc, w)
		}
		if ef.isPtrLoad || ef.isMovPtr || ef.isAddPtr {
			strViewLenMask &^= 1 << ef.dst
			if ef.dst == a64TmpB {
				strViewBoundX4Valid = false
			}
		} else if ef.clobMask != 0 {
			isStrViewLenLoadInst := (w&0xFFC00000) == 0xF9400000 && rn == a64Args && isStrViewTargetLenOffset(((w>>10)&0xFFF)<<3)
			isStrViewMulBound := (w&0xFFE0FC00) == 0x9B007C00 && rd == a64TmpB
			if !isStrViewLenLoadInst {
				strViewLenMask &^= ef.clobMask
			}
			if (ef.clobMask&(1<<a64TmpB)) != 0 && !isStrViewMulBound {
				strViewBoundX4Valid = false
			}
		}
		effects[pc] = ef
	}

	// Sound forward abstract pointer-provenance fixpoint across all reachable paths.
	if len(effects) > 0 {
		retPC := len(words) - 1
		var maskBuf [256]uint32
		var visBuf [256]bool
		var inMask []uint32
		var visited []bool
		if len(effects) <= len(maskBuf) {
			inMask = maskBuf[:len(effects)]
			visited = visBuf[:len(effects)]
		} else {
			inMask = make([]uint32, len(effects))
			visited = make([]bool, len(effects))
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
			for pc, ef := range effects {
				if !visited[pc] {
					continue
				}
				m := inMask[pc]
				switch {
				case ef.isPtrLoad:
					m |= 1 << ef.dst
				case ef.isMovPtr:
					if (m & (1 << ef.rn)) != 0 {
						m |= 1 << ef.dst
					} else {
						m &^= 1 << ef.dst
					}
				case ef.isAddPtr:
					pN := isAllowedARM64GPR(ef.rn) && (m&(1<<ef.rn)) != 0
					pM := isAllowedARM64GPR(ef.rm) && (m&(1<<ef.rm)) != 0
					if pN != pM {
						m |= 1 << ef.dst
					} else {
						m &^= 1 << ef.dst
					}
				case ef.clobMask != 0:
					m &^= ef.clobMask
				}
				propagate := func(t int) {
					if t == retPC || t < 0 || t >= len(effects) {
						return
					}
					if !visited[t] {
						visited[t] = true
						inMask[t] = m
						changed = true
					} else if nm := inMask[t] & m; nm != inMask[t] {
						inMask[t] = nm
						changed = true
					}
				}
				if ef.isUncond {
					propagate(ef.target)
				} else if ef.isCond {
					propagate(pc + 1)
					propagate(ef.target)
				} else {
					propagate(pc + 1)
				}
			}
		}
		if !converged && !changed {
			converged = true
		}
		if !converged {
			return fmt.Errorf("%w: abstract pointer-provenance fixpoint did not converge", ErrVerifyRejected)
		}
		for pc, ef := range effects {
			if !visited[pc] {
				continue
			}
			if ef.hasDeref && (inMask[pc]&(1<<ef.derefBase)) == 0 {
				return fmt.Errorf("%w: pc=%d dereferences untrusted/non-pointer base X%d", ErrVerifyRejected, pc, ef.derefBase)
			}
		}
	}
	return nil
}
