package exprjit

import (
	"fmt"
	"math"
	"math/bits"
)

// Statically verified ARM64 NEON 2-wide 64-bit SIMD fast-path emitter.
// Uses all 24 AAPCS64 caller-saved vector registers V0..V7 and V16..V31
// (never callee-saved V8..V15).
// Processes 4 rows per iteration (2 x 2-wide pairs) using LDR Q, STR Q,
// ADD.2D, SUB.2D, CMEQ.2D, CMGT.2D, CMGE.2D, CMHS.2D, AND.16B, ORR.16B,
// EOR.16B, BSL.16B, and finishes any trailing 0..3 rows with a scalar tail.

// a64VecPool lists all 32 ARM64 NEON registers in allocation order.
// Callee-saved V8..V15 are preserved by callJITCode (call_arm64*.s).
// Fixed sink accumulators reserve from the top of the pool (V28..V31).
var a64VecPool = [32]uint32{
	0, 1, 2, 3, 4, 5, 6, 7,
	8, 9, 10, 11, 12, 13, 14, 15,
	16, 17, 18, 19, 20, 21, 22, 23,
	24, 25, 26, 27, 28, 29, 30, 31,
}

// a64ColGPRPool lists the 16 GPRs available for hoisted column base pointers
// and scalar-hoisted constants (X19..X26 are saved by call_arm64*.s).
var a64ColGPRPool = [16]uint32{
	8, 9, 10, 11, 12, 13, 14, 15,
	19, 20, 21, 22, 23, 24, 25, 26,
}

func (a *a64Asm) ldrQOff(vd, rn, byteOff uint32) {
	imm := a.checkScaledOff("ldrQOff", byteOff, 4)
	a.emit(0x3DC00000 | (imm << 10) | ((rn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) strQOff(vd, rn, byteOff uint32) {
	imm := a.checkScaledOff("strQOff", byteOff, 4)
	a.emit(0x3D800000 | (imm << 10) | ((rn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) ldpQOff(vt1, vt2, rn uint32, byteOff int32) {
	if byteOff%16 != 0 || byteOff < -1024 || byteOff > 1008 {
		a.setErr(fmt.Errorf("%w: ldpQOff offset %d out of range", ErrVerifyRejected, byteOff))
		return
	}
	imm7 := uint32((byteOff / 16) & 0x7F)
	a.emit(0xAD400000 | (imm7 << 15) | ((vt2 & 31) << 10) | ((rn & 31) << 5) | (vt1 & 31))
}
func (a *a64Asm) stpQOff(vt1, vt2, rn uint32, byteOff int32) {
	if byteOff%16 != 0 || byteOff < -1024 || byteOff > 1008 {
		a.setErr(fmt.Errorf("%w: stpQOff offset %d out of range", ErrVerifyRejected, byteOff))
		return
	}
	imm7 := uint32((byteOff / 16) & 0x7F)
	a.emit(0xAD000000 | (imm7 << 15) | ((vt2 & 31) << 10) | ((rn & 31) << 5) | (vt1 & 31))
}
func (a *a64Asm) dupD(vd, vn, lane uint32) {
	op := uint32(0x5E080400)
	if lane == 1 {
		op = 0x5E180400
	}
	a.emit(op | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonFmla2D(vd, vn, vm uint32) {
	a.emit(0x4E60CC00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonFmls2D(vd, vn, vm uint32) {
	a.emit(0x4EE0CC00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonUmaxv4S(vd, vn uint32) {
	a.emit(0x6EB0A800 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonAddv4S(vd, vn uint32) {
	a.emit(0x4EB1B800 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonTbl16B(vd, vn, vm uint32) {
	a.emit(0x4E000000 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonAdd4S(vd, vn, vm uint32) {
	a.emit(0x4EA08400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) umovW(rd, vn, lane uint32) {
	imm5 := ((lane & 3) << 3) | 0x4
	a.emit(0x0E003C00 | (imm5 << 16) | ((vn & 31) << 5) | (rd & 31))
}
func (a *a64Asm) ldrQIdx16(vd, rn, rm uint32) {
	a.emit(0x3CE07800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) ldrQIdx(vd, rn, rm uint32) {
	a.emit(0x3CE06800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) strQIdx(vd, rn, rm uint32) {
	a.emit(0x3CA06800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) ldrDIdx(vd, rn, rm uint32) {
	a.emit(0xFC606800 | ((rm & 31) << 16) | ((rn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonXtn2S(vd, vn uint32) {
	a.emit(0x0EA12800 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonSmull2D(vd, vn, vm uint32) {
	a.emit(0x0EA0C000 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonSadalp2D(vd, vn uint32) {
	a.emit(0x4EA06800 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonUadalp2D(vd, vn uint32) {
	a.emit(0x6EA06800 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonUshll8H(vd, vn uint32) {
	a.emit(0x2F08A400 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonUshll4S(vd, vn uint32) {
	a.emit(0x2F10A400 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonUshll24S(vd, vn uint32) {
	a.emit(0x6F10A400 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonSshll4S(vd, vn uint32) {
	a.emit(0x0F10A400 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonSmin4S(vd, vn, vm uint32) {
	a.emit(0x4EA06C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonSmax4S(vd, vn, vm uint32) {
	a.emit(0x4EA06400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonSub4S(vd, vn, vm uint32) {
	a.emit(0x6EA08400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonMul4S(vd, vn, vm uint32) {
	a.emit(0x4EA09C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmeq4S(vd, vn, vm uint32) {
	a.emit(0x6EA08C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmgt4S(vd, vn, vm uint32) {
	a.emit(0x4EA03400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmge4S(vd, vn, vm uint32) {
	a.emit(0x4EA03C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonDup4SW(vd, rn uint32) {
	a.emit(0x4E040C00 | ((rn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) dup2D(vd, rn uint32) {
	a.emit(0x4E080C00 | ((rn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) umovD(rd, vn, lane uint32) {
	op := uint32(0x4E083C00)
	if lane == 1 {
		op = 0x4E183C00
	}
	a.emit(op | ((vn & 31) << 5) | (rd & 31))
}
func (a *a64Asm) neonAdd2D(vd, vn, vm uint32) {
	a.emit(0x4EE08400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonSub2D(vd, vn, vm uint32) {
	a.emit(0x6EE08400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmeq2D(vd, vn, vm uint32) {
	a.emit(0x6EE08C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmtst2D(vd, vn, vm uint32) {
	a.emit(0x4EE08C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmgt2D(vd, vn, vm uint32) {
	a.emit(0x4EE03400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmge2D(vd, vn, vm uint32) {
	a.emit(0x4EE03C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmhs2D(vd, vn, vm uint32) {
	a.emit(0x6EE03C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonNot16B(vd, vn uint32) {
	a.emit(0x6E205800 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonNeg2D(vd, vn uint32) {
	a.emit(0x6EE0B800 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonAbs2D(vd, vn uint32) {
	a.emit(0x4EE0B800 | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonAnd16B(vd, vn, vm uint32) {
	a.emit(0x4E201C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonBic16B(vd, vn, vm uint32) {
	a.emit(0x4E601C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonShl2DImm(vd, vn, shift uint32) {
	if shift == 0 || shift > 63 {
		a.setErr(fmt.Errorf("%w: neonShl2DImm shift %d out of range [1..63]", ErrVerifyRejected, shift))
		return
	}
	a.emit(0x4F405400 | (shift << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonSshr2DImm(vd, vn, shift uint32) {
	if shift == 0 || shift > 63 {
		a.setErr(fmt.Errorf("%w: neonSshr2DImm shift %d out of range [1..63]", ErrVerifyRejected, shift))
		return
	}
	a.emit(0x4F000400 | ((128 - shift) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonOrr16B(vd, vn, vm uint32) {
	a.emit(0x4EA01C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonEor16B(vd, vn, vm uint32) {
	a.emit(0x6E201C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonBsl16B(vd, vn, vm uint32) {
	a.emit(0x6E601C00 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonUzp14S(vd, vn, vm uint32) {
	a.emit(0x4E801800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonUzp24S(vd, vn, vm uint32) {
	a.emit(0x4E805800 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonUmull2D(vd, vn, vm uint32) {
	a.emit(0x2EA0C000 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonUmlal2D(vd, vn, vm uint32) {
	a.emit(0x2EA08000 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonUshl2D(vd, vn, vm uint32) {
	a.emit(0x6EE04400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonUshr2DImm(vd, vn, shift uint32) {
	if shift == 0 || shift > 63 {
		a.setErr(fmt.Errorf("%w: neonUshr2DImm shift %d out of range [1..63]", ErrVerifyRejected, shift))
		return
	}
	a.emit(0x6F400400 | ((128 - shift) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) neonCmhi2D(vd, vn, vm uint32) {
	a.emit(0x6EE03400 | ((vm & 31) << 16) | ((vn & 31) << 5) | (vd & 31))
}
func (a *a64Asm) prfmL1KeepIdx(rn, rm uint32) {
	a.emit(0xF8A07800 | ((rm & 31) << 16) | ((rn & 31) << 5))
}

const neonPrefetchRows uint32 = 32

func classifyPow2Div(d int64) (shift uint32, neg bool, ok bool) {
	if d == math.MinInt64 || d == 0 || d == 1 || d == -1 {
		return 0, false, false
	}
	u := uint64(d)
	if d < 0 {
		u = uint64(-d)
		neg = true
	}
	if u&(u-1) != 0 {
		return 0, false, false
	}
	return uint32(bits.TrailingZeros64(u)), neg, true
}

// emitNEONMul2D emits exact mod-2^64 2-wide multiply: vd = va * vb.
// Requires vd != va, vd != vb, and t0, t1, t2 distinct from each other and from vd, va, vb.
func (a *a64Asm) emitNEONMul2D(vd, va, vb, t0, t1, t2 uint32) {
	a.neonUzp14S(t0, va, va)  // aLo
	a.neonUzp14S(t1, vb, vb)  // bLo
	a.neonUmull2D(vd, t0, t1) // aLo * bLo
	a.neonUzp24S(t2, vb, vb)  // bHi
	a.neonUmull2D(t0, t0, t2) // aLo * bHi
	a.neonUzp24S(t2, va, va)  // aHi
	a.neonUmlal2D(t0, t2, t1) // aLo * bHi + aHi * bLo
	a.neonShl2DImm(t0, t0, 32)
	a.neonAdd2D(vd, vd, t0)
}

// emitNEONMulByParts2D emits exact mod-2^64 2-wide multiply by a loop-invariant
// operand whose UZP1/UZP2 parts are hoisted in bLo (and bHi when !bHiZero).
// Safe even when vd == va. Requires t0, t1 distinct from each other and from vd, va, bLo, bHi.
func (a *a64Asm) emitNEONMulByParts2D(vd, va, bLo, bHi uint32, bHiZero bool, t0, t1 uint32) {
	a.neonUzp14S(t0, va, va)   // aLo
	a.neonUzp24S(t1, va, va)   // aHi
	a.neonUmull2D(vd, t0, bLo) // aLo * bLo
	if bHiZero {
		a.neonUmull2D(t1, t1, bLo) // aHi * bLo
		a.neonShl2DImm(t1, t1, 32)
		a.neonAdd2D(vd, vd, t1)
		return
	}
	a.neonUmull2D(t0, t0, bHi) // aLo * bHi
	a.neonUmlal2D(t0, t1, bLo) // aLo * bHi + aHi * bLo
	a.neonShl2DImm(t0, t0, 32)
	a.neonAdd2D(vd, vd, t0)
}

// emitNEONInBitset642D emits branchless 2-wide membership test returning all-1s/0 masks.
// When mask == 0, emits zero regardless of other regs.
// Safe when vd == va or vd == t0. Requires t0, t1 distinct from each other and from vBase, vMask, v64, v1 (and t1 != vd, t1 != va).
func (a *a64Asm) emitNEONInBitset642D(vd, va, vBase, vMask, v64, v1, t0, t1 uint32, imm int64, mask uint64) {
	if mask == 0 {
		a.neonEor16B(vd, vd, vd)
		return
	}
	tD := va
	if imm != 0 {
		a.neonSub2D(t0, va, vBase)
		tD = t0
	}
	a.neonNeg2D(t1, tD)
	a.neonUshl2D(t1, vMask, t1)
	a.neonCmtst2D(t1, t1, v1)
	a.neonCmhi2D(vd, v64, tD)
	a.neonAnd16B(vd, vd, t1)
}

// emitNEONMagicDivMod2D emits exact signed 2-wide 64-bit division or remainder by constant d
// (truncated toward zero, bit-exact across all int64 including MinInt64, MaxInt64, -1).
// Safe when vd == va. Requires t0, t1, t2 distinct from each other and from va, bVec, bLo, bHi, dLo, dHi.
func (a *a64Asm) emitNEONMagicDivMod2D(vd, va uint32, d int64, isMod bool, bVec, bLo, bHi, dLo, dHi, t0, t1, t2 uint32) {
	if d == 1 {
		if isMod {
			a.neonEor16B(vd, vd, vd)
		} else if vd != va {
			a.neonOrr16B(vd, va, va)
		}
		return
	}
	if d == -1 {
		if isMod {
			a.neonEor16B(vd, vd, vd)
		} else {
			a.neonNeg2D(vd, va)
		}
		return
	}
	if d == math.MinInt64 {
		a.neonCmeq2D(t0, va, bVec)
		if isMod {
			a.neonBic16B(vd, va, t0)
		} else {
			a.neonNeg2D(vd, t0)
		}
		return
	}
	if shift, neg, ok := classifyPow2Div(d); ok {
		a.neonSshr2DImm(t0, va, 63)
		a.neonUshr2DImm(t0, t0, 64-shift)
		a.neonAdd2D(t0, va, t0)
		a.neonSshr2DImm(t0, t0, shift)
		if isMod {
			a.neonShl2DImm(t0, t0, shift)
			a.neonSub2D(vd, va, t0)
		} else if neg {
			a.neonNeg2D(vd, t0)
		} else if vd != t0 {
			a.neonOrr16B(vd, t0, t0)
		}
		return
	}

	md := ComputeMagicDiv64(d)
	// Exact 64x64->high-64 unsigned multiply: t1 = umulh(va, md.Magic)
	a.neonUzp14S(t0, va, va)    // t0 = aLo
	a.neonUzp24S(t1, va, va)    // t1 = aHi
	a.neonUmull2D(t2, t0, bLo)  // t2 = p00 = aLo * bLo
	a.neonUshr2DImm(t2, t2, 32) // t2 = p00 >> 32
	a.neonUmlal2D(t2, t0, bHi)  // t2 = t1_val = (p00 >> 32) + aLo * bHi (never overflows uint64)
	a.neonUshr2DImm(t0, t2, 32) // t0 = c1 = t1_val >> 32
	a.neonShl2DImm(t2, t2, 32)  // clear high 32 bits
	a.neonUshr2DImm(t2, t2, 32) // t2 = uint32(t1_val)
	a.neonUmlal2D(t2, t1, bLo)  // t2 = t2_val = uint32(t1_val) + aHi * bLo (never overflows uint64)
	a.neonUshr2DImm(t2, t2, 32) // t2 = c2 = t2_val >> 32
	a.neonUmull2D(t1, t1, bHi)  // t1 = p11 = aHi * bHi
	a.neonAdd2D(t1, t1, t0)     // t1 = p11 + c1
	a.neonAdd2D(t1, t1, t2)     // t1 = umulh(va, b)

	// Convert umulh(va, b) -> smulh(va, b)
	a.neonSshr2DImm(t0, va, 63) // all-1s if va < 0
	a.neonAnd16B(t0, t0, bVec)  // b if va < 0 else 0
	a.neonSub2D(t1, t1, t0)     // if va < 0: hi -= b
	if md.Magic < 0 {
		a.neonSub2D(t1, t1, va) // if b < 0: hi -= va
	}
	if md.AddSub == 1 {
		a.neonAdd2D(t1, t1, va)
	}
	if md.Shift > 0 {
		a.neonSshr2DImm(t1, t1, uint32(md.Shift))
	}
	a.neonUshr2DImm(t0, t1, 63) // 1 if q < 0 else 0
	a.neonAdd2D(t1, t1, t0)     // round negative quotient toward zero
	if md.Negate {
		a.neonNeg2D(t1, t1)
	}
	if !isMod {
		if vd != t1 {
			a.neonOrr16B(vd, t1, t1)
		}
		return
	}
	// Remainder: vd = va - q * d (mod 2^64).
	a.neonUzp14S(t0, t1, t1)   // qLo
	a.neonUzp24S(t1, t1, t1)   // qHi
	a.neonUmull2D(t2, t0, dLo) // qLo * dLo
	if uint64(d) <= 0xFFFFFFFF {
		a.neonUmull2D(t1, t1, dLo) // qHi * dLo
		a.neonShl2DImm(t1, t1, 32)
		a.neonAdd2D(t2, t2, t1)
	} else {
		a.neonUmull2D(t0, t0, dHi) // qLo * dHi
		a.neonUmlal2D(t0, t1, dLo) // qLo * dHi + qHi * dLo
		a.neonShl2DImm(t0, t0, 32)
		a.neonAdd2D(t2, t2, t0)
	}
	a.neonSub2D(vd, va, t2)
}

type neonDivConstSlot struct {
	d       int64
	needMod bool
	bVec    int8
	bLo     int8
	bHi     int8
	dLo     int8
	dHi     int8
	bVecVal int64
	dVal    int64
}

func neonDivConstNeeds(d int64, isMod bool) (needBVec, needBLoHi, needDLo, needDHi bool, scrNeed int) {
	if d == 1 || d == -1 {
		return false, false, false, false, 0
	}
	if d == math.MinInt64 {
		return true, false, false, false, 1
	}
	if _, _, ok := classifyPow2Div(d); ok {
		return false, false, false, false, 1
	}
	return true, true, isMod, isMod && uint64(d) > 0xFFFFFFFF, 3
}

type betweenKind uint8

const (
	betweenGeneral  betweenKind = iota
	betweenSpan                 // unsigned (x - lo) <= (hi - lo), hi in C
	betweenSpanZero             // unsigned x <= hi, lo == 0 (B unused)
	betweenEq                   // x == lo, lo == hi (C unused)
	betweenFalse                // lo > hi (A, B, C unused)
)

func classifyBetween(nodes []Node, refCount []int, i int) betweenKind {
	n := nodes[i]
	if n.Op != OpBetween || nodes[n.B].Op != OpConstI64 || nodes[n.C].Op != OpConstI64 {
		return betweenGeneral
	}
	lo, hi := nodes[n.B].Imm, nodes[n.C].Imm
	if lo > hi {
		return betweenFalse
	}
	if lo == hi {
		return betweenEq
	}
	if lo == 0 {
		return betweenSpanZero
	}
	if refCount[n.C] == 1 {
		return betweenSpan
	}
	return betweenGeneral
}

type neonPlan struct {
	live            []bool
	loc             []int8        // pool index [0..poolSize-1], or -1 if dead/scalar-hoisted
	constScalarReg  []int8        // hoisted scalar reg X(8+r) for unpinned OpConstI64/OpParamI64, or -1
	betweenScr      []int8        // pool index scratch for general OpBetween, or -1
	betweenMode     []betweenKind // strength-reduction classification for OpBetween
	constScrA       []int8        // pool index scratch for first scalar-hoisted operand
	constScrB       []int8        // pool index scratch for second scalar-hoisted operand
	constInit       []int64
	usedCols        [MaxCols]bool
	colReg          [MaxCols]int8 // hoisted GPR X8..X15, or -1 if reloaded on demand
	sinkScrReg      int8          // pool index scratch for masked SinkSumI64 / SinkMinMaxSumCount
	mmScrReg        int8          // pool index scratch for SinkMinMaxSumCount CMGT/BSL
	vCnt2           int8          // optional pool index dual accumulator for pair 2 (-1 if unavailable)
	vSum2           int8          // optional pool index dual accumulator for pair 2 (-1 if unavailable)
	vMin2           int8          // optional pool index dual min accumulator for pair 2 (-1 if unavailable)
	vMax2           int8          // optional pool index dual max accumulator for pair 2 (-1 if unavailable)
	invertRootCount bool          // SinkCount over OpNe/OpIsDistinctFrom counts eq and subtracts from vecRows
	poolSize        int
	opScr           [3]int8 // shared scratch pool indices for OpMul/OpDivConst/OpModConst/OpInBitset64
	mulConstLo      []int8  // hoisted UZP1.4S pool index for const/param operand of OpMul (-1 if unused)
	mulConstHi      []int8  // hoisted UZP2.4S pool index for const/param operand of OpMul (-1 if unused)
	mulConstHiZero  []bool  // true iff OpConstI64 operand has uint64(Imm) <= 0xFFFFFFFF
	bsOne           int8    // shared hoisted 1 for OpInBitset64
	bs64            int8    // shared hoisted 64 for OpInBitset64
	bsBase          []int8  // per-node hoisted n.Imm for OpInBitset64 (-1 if unused)
	bsMask          []int8  // per-node hoisted n.Mask for OpInBitset64 (-1 if unused)
	divSlots        []neonDivConstSlot
	divSlotIdx      []int8 // per-node index into divSlots (-1 if unused)
}

func isNEONBroadcastNode(op Op) bool {
	return op == OpConstI64 || op == OpParamI64
}

func (vp *VerifiedProgram) planARM64NEON() (*neonPlan, string) {
	if vp == nil {
		return nil, "nil program"
	}
	p := &vp.Program
	nodes := p.Nodes
	poolSize := 0
	switch p.Sink {
	case SinkCount, SinkFilterBitmask:
		poolSize = 31 // a64VecPool[0..30]; [31]=V31 (vCnt)
	case SinkSumI64:
		poolSize = 30 // a64VecPool[0..29]; [30]=V30 (vSum), [31]=V31 (vCnt)
	case SinkMinMaxSumCount:
		poolSize = 28 // a64VecPool[0..27]; [28]=V28 (vMax), [29]=V29 (vMin), [30]=V30 (vSum), [31]=V31 (vCnt)
	case SinkFilterIndices:
		poolSize = 32 // a64VecPool[0..31]; no vector accumulators needed
	case SinkProjectI64:
		if p.FilterNode >= 0 {
			return nil, "ProjectI64 with FilterNode is not SIMD-eligible"
		}
		poolSize = 32 // a64VecPool[0..31]; no vector accumulators needed
	default:
		sm, ok := LookupSinkMeta(p.Sink)
		if ok {
			return nil, fmt.Sprintf("unsupported sink %s", sm.Name)
		}
		return nil, fmt.Sprintf("unsupported sink %d", p.Sink)
	}

	// Compute refCounts over reachable nodes first so classifyBetween can
	// identify single-use upper-bound constants before final liveness pruning.
	reach := make([]bool, len(nodes))
	refCount := make([]int, len(nodes))
	var markReach func(idx int)
	markReach = func(idx int) {
		if idx < 0 || idx >= len(nodes) {
			return
		}
		refCount[idx]++
		if reach[idx] {
			return
		}
		reach[idx] = true
		n := nodes[idx]
		arity := opMeta[n.Op].Arity
		if arity >= 1 {
			markReach(int(n.A))
		}
		if arity >= 2 {
			markReach(int(n.B))
		}
		if arity >= 3 {
			markReach(int(n.C))
		}
	}
	if p.FilterNode >= 0 {
		markReach(p.FilterNode)
	}
	usesVal := p.ValueNode >= 0 && (p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount || p.Sink == SinkProjectI64)
	if usesVal {
		markReach(p.ValueNode)
	}

	betweenMode := make([]betweenKind, len(nodes))
	for i, n := range nodes {
		if reach[i] && n.Op == OpBetween {
			betweenMode[i] = classifyBetween(nodes, refCount, i)
		}
	}

	live := make([]bool, len(nodes))
	liveRef := make([]int, len(nodes))
	var usedCols [MaxCols]bool
	var markLive func(idx int)
	markLive = func(idx int) {
		if idx < 0 || idx >= len(nodes) {
			return
		}
		liveRef[idx]++
		if live[idx] {
			return
		}
		live[idx] = true
		n := nodes[idx]
		if n.Op == OpColRef {
			usedCols[n.Col] = true
		}
		if n.Op == OpBetween {
			switch betweenMode[idx] {
			case betweenFalse:
				return
			case betweenEq:
				markLive(int(n.A))
				markLive(int(n.B))
				return
			case betweenSpanZero:
				markLive(int(n.A))
				markLive(int(n.C))
				return
			}
		}
		if n.Op == OpShl || n.Op == OpShr {
			if n.B >= 0 && int(n.B) < len(nodes) && nodes[n.B].Op == OpConstI64 {
				markLive(int(n.A))
				return
			}
		}
		arity := opMeta[n.Op].Arity
		if arity >= 1 {
			markLive(int(n.A))
		}
		if arity >= 2 {
			markLive(int(n.B))
		}
		if arity >= 3 {
			markLive(int(n.C))
		}
	}
	if p.FilterNode >= 0 {
		markLive(p.FilterNode)
	}
	if usesVal {
		markLive(p.ValueNode)
	}

	constInit := make([]int64, len(nodes))
	var liveConsts []int
	for i, n := range nodes {
		if !live[i] {
			continue
		}
		switch n.Op {
		case OpColRef, OpConstI64, OpParamI64, OpNeg, OpAbs, OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor,
			OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpAnd, OpOr, OpNot, OpSelect, OpBetween,
			OpIsDistinctFrom, OpCoalesce, OpIsNull, OpIsNotNull, OpPrefixEq, OpPrefixLt,
			OpInBitset64:
		case OpDivConst, OpModConst:
			if n.Imm == 0 {
				return nil, "div/mod by zero"
			}
		case OpShl, OpShr:
			if n.B < 0 || int(n.B) >= len(nodes) || nodes[n.B].Op != OpConstI64 {
				return nil, "variable shift not supported in NEON"
			}
		default:
			om, ok := LookupOpMeta(n.Op)
			if ok {
				return nil, fmt.Sprintf("unsupported op %s", om.Name)
			}
			return nil, fmt.Sprintf("unsupported op %d", n.Op)
		}
		if isNEONBroadcastNode(n.Op) {
			if n.Op == OpConstI64 {
				constInit[i] = n.Imm
			}
			liveConsts = append(liveConsts, i)
		}
	}

	// Reserve shared scratch & hoisted vector slots for OpMul, OpInBitset64, OpDivConst, OpModConst.
	mulConstLo := make([]int8, len(nodes))
	mulConstHi := make([]int8, len(nodes))
	mulConstHiZero := make([]bool, len(nodes))
	bsBase := make([]int8, len(nodes))
	bsMask := make([]int8, len(nodes))
	divSlotIdx := make([]int8, len(nodes))
	for i := range nodes {
		mulConstLo[i] = -1
		mulConstHi[i] = -1
		bsBase[i] = -1
		bsMask[i] = -1
		divSlotIdx[i] = -1
	}
	opScr := [3]int8{-1, -1, -1}
	bsOne := int8(-1)
	bs64 := int8(-1)
	var divSlots []neonDivConstSlot
	divByD := make(map[int64]int8)

	topPool := poolSize
	takeExtra := func() (int8, bool) {
		if topPool <= 0 {
			return -1, false
		}
		topPool--
		return int8(topPool), true
	}
	scrNeed := 0
	needBSConsts := false
	for i, n := range nodes {
		if !live[i] {
			continue
		}
		switch n.Op {
		case OpMul:
			aB := isNEONBroadcastNode(nodes[n.A].Op)
			bB := isNEONBroadcastNode(nodes[n.B].Op)
			if aB != bB {
				cIdx := n.B
				if aB {
					cIdx = n.A
				}
				if mulConstLo[cIdx] < 0 {
					r, ok := takeExtra()
					if !ok {
						return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
					}
					mulConstLo[cIdx] = r
					hiZero := nodes[cIdx].Op == OpConstI64 && uint64(nodes[cIdx].Imm) <= 0xFFFFFFFF
					mulConstHiZero[cIdx] = hiZero
					if !hiZero {
						rh, ok := takeExtra()
						if !ok {
							return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
						}
						mulConstHi[cIdx] = rh
					}
				}
				if scrNeed < 2 {
					scrNeed = 2
				}
			} else {
				if scrNeed < 3 {
					scrNeed = 3
				}
			}
		case OpInBitset64:
			if n.Mask != 0 {
				needBSConsts = true
				r, ok := takeExtra()
				if !ok {
					return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
				}
				bsMask[i] = r
				if n.Imm != 0 {
					rb, ok := takeExtra()
					if !ok {
						return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
					}
					bsBase[i] = rb
				}
				if scrNeed < 2 {
					scrNeed = 2
				}
			}
		case OpDivConst, OpModConst:
			isMod := n.Op == OpModConst
			nbv, nblh, ndl, ndh, sn := neonDivConstNeeds(n.Imm, isMod)
			if sn > scrNeed {
				scrNeed = sn
			}
			si, ok := divByD[n.Imm]
			if !ok {
				slot := neonDivConstSlot{d: n.Imm, needMod: isMod, bVec: -1, bLo: -1, bHi: -1, dLo: -1, dHi: -1, dVal: n.Imm}
				if nbv {
					if n.Imm == math.MinInt64 {
						slot.bVecVal = math.MinInt64
					} else {
						slot.bVecVal = ComputeMagicDiv64(n.Imm).Magic
					}
					r, ok := takeExtra()
					if !ok {
						return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
					}
					slot.bVec = r
				}
				if nblh {
					rl, ok := takeExtra()
					if !ok {
						return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
					}
					rh, ok := takeExtra()
					if !ok {
						return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
					}
					slot.bLo, slot.bHi = rl, rh
				}
				if ndl {
					rl, ok := takeExtra()
					if !ok {
						return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
					}
					slot.dLo = rl
				}
				if ndh {
					rh, ok := takeExtra()
					if !ok {
						return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
					}
					slot.dHi = rh
				}
				si = int8(len(divSlots))
				divSlots = append(divSlots, slot)
				divByD[n.Imm] = si
			} else if isMod && !divSlots[si].needMod {
				slot := &divSlots[si]
				slot.needMod = true
				if ndl && slot.dLo < 0 {
					rl, ok := takeExtra()
					if !ok {
						return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
					}
					slot.dLo = rl
				}
				if ndh && slot.dHi < 0 {
					rh, ok := takeExtra()
					if !ok {
						return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
					}
					slot.dHi = rh
				}
			}
			divSlotIdx[i] = si
		}
	}
	if needBSConsts {
		r1, ok := takeExtra()
		if !ok {
			return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
		}
		r64, ok := takeExtra()
		if !ok {
			return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
		}
		bsOne, bs64 = r1, r64
	}
	for k := range scrNeed {
		r, ok := takeExtra()
		if !ok {
			return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
		}
		opScr[k] = r
	}
	workPoolSize := topPool
	for i, n := range nodes {
		if live[i] && n.Op == OpBetween && betweenMode[i] == betweenSpan {
			constInit[n.C] = int64(uint64(nodes[n.C].Imm) - uint64(nodes[n.B].Imm))
		}
	}

	var colReg [MaxCols]int8
	for c := range colReg {
		colReg[c] = -1
	}
	var nextColGPR uint8
	for c := range p.NumCols {
		if usedCols[c] && int(nextColGPR) < len(a64ColGPRPool) {
			colReg[c] = int8(a64ColGPRPool[nextColGPR])
			nextColGPR++
		}
	}
	var freeScalarRegs []int8
	for r := int(nextColGPR); r < len(a64ColGPRPool); r++ {
		freeScalarRegs = append(freeScalarRegs, int8(r))
	}

	constPrio := make([]int, len(liveConsts))
	copy(constPrio, liveConsts)
	isSinkConst := func(idx int) bool {
		return (p.FilterNode >= 0 && idx == p.FilterNode) || (usesVal && idx == p.ValueNode)
	}
	for i := 1; i < len(constPrio); i++ {
		key := constPrio[i]
		keySink := isSinkConst(key)
		keyRef := liveRef[key]
		j := i - 1
		for j >= 0 {
			cur := constPrio[j]
			curSink := isSinkConst(cur)
			if curSink && !keySink {
				break
			}
			if curSink == keySink && liveRef[cur] >= keyRef {
				break
			}
			constPrio[j+1] = cur
			j--
		}
		constPrio[j+1] = key
	}

	minPin := 0
	for _, ci := range liveConsts {
		if isSinkConst(ci) {
			minPin++
		}
	}

	tryAlloc := func(pinLimit int) (*neonPlan, bool) {
		if pinLimit > len(constPrio) {
			pinLimit = len(constPrio)
		}
		if len(constPrio)-pinLimit > len(freeScalarRegs) {
			return nil, false
		}
		constPinned := make([]bool, len(nodes))
		constScalarReg := make([]int8, len(nodes))
		for i := range constScalarReg {
			constScalarReg[i] = -1
		}
		for k, ci := range constPrio {
			if k < pinLimit {
				constPinned[ci] = true
			} else {
				constScalarReg[ci] = freeScalarRegs[k-pinLimit]
			}
		}

		lastUse := make([]int, len(nodes))
		for i := range lastUse {
			lastUse[i] = -1
		}
		touch := func(opIdx, cur int) {
			if opIdx >= 0 && lastUse[opIdx] < cur {
				lastUse[opIdx] = cur
			}
		}
		for i, n := range nodes {
			if !live[i] {
				continue
			}
			if isNEONBroadcastNode(n.Op) {
				if constPinned[i] {
					lastUse[i] = len(nodes) + 1
				}
				continue
			}
			lastUse[i] = i
			if n.Op == OpBetween {
				switch betweenMode[i] {
				case betweenFalse:
					continue
				case betweenEq:
					touch(int(n.A), i)
					touch(int(n.B), i)
					continue
				case betweenSpanZero:
					touch(int(n.A), i)
					touch(int(n.C), i)
					continue
				}
			}
			if n.Op == OpShl || n.Op == OpShr {
				touch(int(n.A), i)
				continue
			}
			arity := opMeta[n.Op].Arity
			if arity >= 1 {
				touch(int(n.A), i)
			}
			if arity >= 2 {
				touch(int(n.B), i)
			}
			if arity >= 3 {
				touch(int(n.C), i)
			}
		}
		if p.FilterNode >= 0 && lastUse[p.FilterNode] < len(nodes) {
			lastUse[p.FilterNode] = len(nodes)
		}
		if usesVal && lastUse[p.ValueNode] < len(nodes) {
			lastUse[p.ValueNode] = len(nodes)
		}

		loc := make([]int8, len(nodes))
		betweenScr := make([]int8, len(nodes))
		constScrA := make([]int8, len(nodes))
		constScrB := make([]int8, len(nodes))
		for i := range loc {
			loc[i] = -1
			betweenScr[i] = -1
			constScrA[i] = -1
			constScrB[i] = -1
		}
		var owner [32]int
		for r := range owner {
			owner[r] = -1
		}
		freeMask := uint32((uint64(1) << uint(workPoolSize)) - 1)
		takeFree := func() int {
			for r := range workPoolSize {
				if freeMask&(1<<uint(r)) != 0 {
					return r
				}
			}
			return -1
		}

		for _, ci := range constPrio[:pinLimit] {
			picked := takeFree()
			if picked < 0 {
				return nil, false
			}
			freeMask &^= 1 << uint(picked)
			owner[picked] = ci
			loc[ci] = int8(picked)
		}

		for i, n := range nodes {
			if !live[i] || isNEONBroadcastNode(n.Op) {
				continue
			}
			canReuseAtI := n.Op != OpBetween && n.Op != OpSelect && n.Op != OpMul
			canReuseBetweenA := n.Op == OpBetween && (betweenMode[i] == betweenSpan || betweenMode[i] == betweenSpanZero || betweenMode[i] == betweenEq)
			for r := range workPoolSize {
				o := owner[r]
				if o < 0 {
					continue
				}
				isOp := false
				if canReuseAtI {
					arity := opMeta[n.Op].Arity
					isOp = (arity >= 1 && int32(o) == n.A) ||
						(arity >= 2 && int32(o) == n.B) ||
						(arity >= 3 && int32(o) == n.C)
				} else if canReuseBetweenA && int32(o) == n.A {
					isOp = true
				}
				if lastUse[o] < i || (lastUse[o] == i && isOp) {
					owner[r] = -1
					freeMask |= 1 << uint(r)
				}
			}
			picked := takeFree()
			if picked < 0 {
				return nil, false
			}
			freeMask &^= 1 << uint(picked)
			owner[picked] = i
			loc[i] = int8(picked)

			isScalarConst := func(idx int32) bool {
				return idx >= 0 && constScalarReg[idx] >= 0
			}
			needScr := func(exclude int8) (int8, bool) {
				for r := range workPoolSize {
					if freeMask&(1<<uint(r)) != 0 && int8(r) != exclude {
						return int8(r), true
					}
				}
				return -1, false
			}

			switch n.Op {
			case OpNeg, OpAbs, OpNot, OpCoalesce, OpShl, OpShr, OpInBitset64, OpDivConst, OpModConst:
				if isScalarConst(n.A) {
					return nil, false
				}
			case OpMul:
				aB := isNEONBroadcastNode(nodes[n.A].Op)
				bB := isNEONBroadcastNode(nodes[n.B].Op)
				if aB != bB {
					if (aB && isScalarConst(n.B)) || (bB && isScalarConst(n.A)) {
						return nil, false
					}
				} else {
					sA := isScalarConst(n.A)
					sB := isScalarConst(n.B)
					if sA && sB {
						s1, ok := needScr(-1)
						if !ok {
							return nil, false
						}
						s2, ok := needScr(s1)
						if !ok {
							return nil, false
						}
						constScrA[i] = s1
						constScrB[i] = s2
					} else if sA || sB {
						s, ok := needScr(-1)
						if !ok {
							return nil, false
						}
						constScrA[i] = s
					}
				}
			case OpIsNull, OpIsNotNull:
			case OpBetween:
				bm := betweenMode[i]
				if bm != betweenFalse && isScalarConst(n.A) {
					return nil, false
				}
				if bm == betweenGeneral {
					scr := takeFree()
					if scr < 0 {
						return nil, false
					}
					betweenScr[i] = int8(scr)
					if isScalarConst(n.B) && loc[i] == loc[n.A] {
						s, ok := needScr(betweenScr[i])
						if !ok {
							return nil, false
						}
						constScrA[i] = s
					}
				} else if bm == betweenSpanZero || bm == betweenEq {
					constIdx := n.C
					if bm == betweenEq {
						constIdx = n.B
					}
					if isScalarConst(constIdx) {
						if loc[i] != loc[n.A] {
							constScrA[i] = loc[i]
						} else {
							s, ok := needScr(-1)
							if !ok {
								return nil, false
							}
							constScrA[i] = s
						}
					}
				} else if bm == betweenSpan {
					if isScalarConst(n.B) || isScalarConst(n.C) {
						s, ok := needScr(-1)
						if !ok {
							if isScalarConst(n.B) && !isScalarConst(n.C) && loc[i] != loc[n.A] {
								constScrA[i] = loc[i]
							} else {
								return nil, false
							}
						} else {
							constScrA[i] = s
						}
					}
				}
			case OpSelect:
				if isScalarConst(n.A) {
					return nil, false
				}
				if isScalarConst(n.B) {
					s, ok := needScr(-1)
					if !ok {
						return nil, false
					}
					constScrA[i] = s
				}
				if isScalarConst(n.C) {
					s, ok := needScr(constScrA[i])
					if !ok {
						return nil, false
					}
					constScrB[i] = s
				}
			default:
				arity := opMeta[n.Op].Arity
				if arity == 2 {
					sA := isScalarConst(n.A)
					sB := isScalarConst(n.B)
					if sA && sB {
						s1, ok := needScr(-1)
						if !ok {
							return nil, false
						}
						s2, ok := needScr(s1)
						if !ok {
							return nil, false
						}
						constScrA[i] = s1
						constScrB[i] = s2
					} else if sA || sB {
						other := n.B
						if sB {
							other = n.A
						}
						if loc[i] != loc[other] {
							constScrA[i] = loc[i]
						} else {
							s, ok := needScr(-1)
							if !ok {
								return nil, false
							}
							constScrA[i] = s
						}
					}
				}
			}
		}

		var usedVecMask uint32
		for i, lv := range live {
			if !lv {
				continue
			}
			if loc[i] >= 0 {
				usedVecMask |= 1 << uint(loc[i])
			}
			if betweenScr[i] >= 0 {
				usedVecMask |= 1 << uint(betweenScr[i])
			}
			if constScrA[i] >= 0 {
				usedVecMask |= 1 << uint(constScrA[i])
			}
			if constScrB[i] >= 0 {
				usedVecMask |= 1 << uint(constScrB[i])
			}
		}

		sinkScrReg := int8(-1)
		if (p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount) && p.FilterNode >= 0 {
			for r := range workPoolSize {
				o := owner[r]
				if o < 0 || (lastUse[o] < len(nodes) && !isNEONBroadcastNode(nodes[o].Op)) {
					sinkScrReg = int8(r)
					break
				}
			}
			if sinkScrReg < 0 {
				sinkScrReg = loc[p.FilterNode]
			}
			if sinkScrReg >= 0 {
				usedVecMask |= 1 << uint(sinkScrReg)
			}
		}

		mmScrReg := int8(-1)
		if p.Sink == SinkMinMaxSumCount {
			for r := range workPoolSize {
				o := owner[r]
				if o < 0 || (lastUse[o] < len(nodes) && !isNEONBroadcastNode(nodes[o].Op) && int8(r) != sinkScrReg) {
					mmScrReg = int8(r)
					break
				}
			}
			if mmScrReg < 0 {
				return nil, false
			}
			usedVecMask |= 1 << uint(mmScrReg)
		}

		vCnt2, vSum2, vMin2, vMax2 := int8(-1), int8(-1), int8(-1), int8(-1)
		if p.Sink == SinkCount || p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
			for r := range workPoolSize {
				if usedVecMask&(1<<uint(r)) != 0 {
					continue
				}
				if p.FilterNode >= 0 && vCnt2 < 0 {
					vCnt2 = int8(r)
				} else if (p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount) && vSum2 < 0 {
					vSum2 = int8(r)
				} else if p.Sink == SinkMinMaxSumCount && vMin2 < 0 {
					vMin2 = int8(r)
				} else if p.Sink == SinkMinMaxSumCount && vMax2 < 0 {
					vMax2 = int8(r)
				}
			}
			if vMin2 < 0 || vMax2 < 0 {
				vMin2, vMax2 = -1, -1
			}
		}
		invertRootCount := false
		if p.Sink == SinkCount && p.FilterNode >= 0 {
			rop := nodes[p.FilterNode].Op
			if rop == OpNe || rop == OpIsDistinctFrom {
				invertRootCount = true
			}
		}

		return &neonPlan{
			live:            live,
			loc:             loc,
			constScalarReg:  constScalarReg,
			betweenScr:      betweenScr,
			betweenMode:     betweenMode,
			constScrA:       constScrA,
			constScrB:       constScrB,
			constInit:       constInit,
			usedCols:        usedCols,
			colReg:          colReg,
			sinkScrReg:      sinkScrReg,
			mmScrReg:        mmScrReg,
			vCnt2:           vCnt2,
			vSum2:           vSum2,
			vMin2:           vMin2,
			vMax2:           vMax2,
			invertRootCount: invertRootCount,
			poolSize:        poolSize,
			opScr:           opScr,
			mulConstLo:      mulConstLo,
			mulConstHi:      mulConstHi,
			mulConstHiZero:  mulConstHiZero,
			bsOne:           bsOne,
			bs64:            bs64,
			bsBase:          bsBase,
			bsMask:          bsMask,
			divSlots:        divSlots,
			divSlotIdx:      divSlotIdx,
		}, true
	}

	startPin := workPoolSize
	if startPin > len(constPrio) {
		startPin = len(constPrio)
	}
	for pin := startPin; pin >= minPin; pin-- {
		if pl, ok := tryAlloc(pin); ok {
			return pl, ""
		}
	}
	return nil, "vector register pressure exceeds 24 caller-saved NEON registers"
}

// EligibleForARM64NEON reports whether vp can be compiled to the pure-register
// 2-wide ARM64 NEON fast loop (caller-saved V0..V7, V16..V31; zero spills).
func EligibleForARM64NEON(vp *VerifiedProgram) bool {
	_, reason := vp.planARM64NEON()
	return reason == ""
}

// EmitARM64NEON compiles an eligible NOT-NULL VerifiedProgram into a verified
// 4-row unrolled (2 x 2-wide) 64-bit ARM64 NEON loop (V0..V7, V16..V31; zero
// spills) with a scalar tail for trailing 0..3 rows.
func (vp *VerifiedProgram) EmitARM64NEON() ([]uint32, []byte, error) {
	pl, reason := vp.planARM64NEON()
	if reason != "" {
		return nil, nil, fmt.Errorf("%w: %s", ErrUnsupported, reason)
	}
	p := &vp.Program
	nodes := p.Nodes
	ivs, hasIv := computeNodeIntervals(p)
	var a a64Asm

	// Register plan:
	//   X0 = argsPtr (immutable)
	//   X1 = rowIdx
	//   X2 = rowCount
	//   X3, X4, X5 = scratch
	//   X6 = outCount (scalar accumulator)
	//   X7 = outSum (Sum/MinMax) | outI64Ptr (ProjectI64) | 4-row nibble (FilterBitmask/FilterIndices)
	//   X8..X15 = hoisted column base pointers / scalar-hoisted constants / optional bitAcc
	//   V0..V7, V16..V27 = allocated SSA node vectors
	//   V28 = vMax (MinMax), V29 = vMin (MinMax), V30 = vSum (Sum/MinMax), V31 = vCnt
	const (
		regCnt    uint32 = 6
		regSum    uint32 = 7
		regOutPtr uint32 = 7
		regNibble uint32 = 7
		vMax      uint32 = 28
		vMin      uint32 = 29
		vSum      uint32 = 30
		vCnt      uint32 = 31
	)
	vreg := func(slot int8) uint32 {
		return a64VecPool[slot]
	}

	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.ldrOff(regCnt, a64Args, offOutCount)
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		a.ldrOff(regSum, a64Args, offOutSum)
	} else if p.Sink == SinkProjectI64 {
		a.ldrOff(regOutPtr, a64Args, offOutI64Ptr)
	}
	a.movZ(a64Row, 0, 0)

	usesVecCnt := p.Sink == SinkCount || p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount || p.Sink == SinkFilterBitmask
	if usesVecCnt {
		a.neonEor16B(vCnt, vCnt, vCnt)
		if pl.vCnt2 >= 0 {
			a.neonEor16B(vreg(pl.vCnt2), vreg(pl.vCnt2), vreg(pl.vCnt2))
		}
	}
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		a.neonEor16B(vSum, vSum, vSum)
		if pl.vSum2 >= 0 {
			a.neonEor16B(vreg(pl.vSum2), vreg(pl.vSum2), vreg(pl.vSum2))
		}
	}
	if p.Sink == SinkMinMaxSumCount {
		// Seed lane min/max with identity sentinels; merged with args.OutMin/OutMax only when vecMatched > 0.
		a.loadImm64(a64TmpA, 0x7FFFFFFFFFFFFFFF) // MaxInt64
		a.dup2D(vMin, a64TmpA)
		if pl.vMin2 >= 0 {
			a.dup2D(vreg(pl.vMin2), a64TmpA)
		}
		a.loadImm64(a64TmpA, -1<<63) // MinInt64
		a.dup2D(vMax, a64TmpA)
		if pl.vMax2 >= 0 {
			a.dup2D(vreg(pl.vMax2), a64TmpA)
		}
	}

	// Skip 4-row unrolled NEON loop if RowCount < 4 (scalar tail handles 0..3).
	a.cmpImm(a64Count, 4)
	skipVec4 := a.pos()
	a.bCond(a64CondLT, 0)

	// Track which a64ColGPRPool regs are used by columns or scalar-hoisted constants.
	var usedGPR uint16
	markGPRUsed := func(reg uint32) {
		for s, gr := range a64ColGPRPool {
			if gr == reg {
				usedGPR |= 1 << uint(s)
				return
			}
		}
	}
	for c := range p.NumCols {
		if pl.colReg[c] >= 0 {
			markGPRUsed(uint32(pl.colReg[c]))
			a.ldrOff(uint32(pl.colReg[c]), a64Args, offCols+uint32(c)*8)
		}
	}
	for i, n := range nodes {
		if !pl.live[i] || !isNEONBroadcastNode(n.Op) {
			continue
		}
		if pl.loc[i] >= 0 {
			if n.Op == OpParamI64 {
				a.ldrOff(a64TmpA, a64Args, uint32(offParams+n.Imm*8))
			} else {
				a.loadImm64(a64TmpA, pl.constInit[i])
			}
			a.dup2D(vreg(pl.loc[i]), a64TmpA)
			if pl.mulConstLo[i] >= 0 {
				a.neonUzp14S(vreg(pl.mulConstLo[i]), vreg(pl.loc[i]), vreg(pl.loc[i]))
			}
			if pl.mulConstHi[i] >= 0 {
				a.neonUzp24S(vreg(pl.mulConstHi[i]), vreg(pl.loc[i]), vreg(pl.loc[i]))
			}
		} else if pl.constScalarReg[i] >= 0 {
			sr := a64ColGPRPool[pl.constScalarReg[i]]
			usedGPR |= 1 << uint(pl.constScalarReg[i])
			if n.Op == OpParamI64 {
				a.ldrOff(sr, a64Args, uint32(offParams+n.Imm*8))
			} else {
				a.loadImm64(sr, pl.constInit[i])
			}
			if pl.mulConstLo[i] >= 0 {
				vLo := vreg(pl.mulConstLo[i])
				a.dup2D(vLo, sr)
				a.neonUzp14S(vLo, vLo, vLo)
			}
			if pl.mulConstHi[i] >= 0 {
				vHi := vreg(pl.mulConstHi[i])
				a.dup2D(vHi, sr)
				a.neonUzp24S(vHi, vHi, vHi)
			}
		}
	}
	if pl.bsOne >= 0 {
		a.movZ(a64TmpA, 1, 0)
		a.dup2D(vreg(pl.bsOne), a64TmpA)
		a.movZ(a64TmpA, 64, 0)
		a.dup2D(vreg(pl.bs64), a64TmpA)
	}
	for i, n := range nodes {
		if !pl.live[i] || n.Op != OpInBitset64 || n.Mask == 0 {
			continue
		}
		a.loadImm64(a64TmpA, int64(n.Mask))
		a.dup2D(vreg(pl.bsMask[i]), a64TmpA)
		if pl.bsBase[i] >= 0 {
			a.loadImm64(a64TmpA, n.Imm)
			a.dup2D(vreg(pl.bsBase[i]), a64TmpA)
		}
	}
	for _, slot := range pl.divSlots {
		if slot.bVec >= 0 {
			a.loadImm64(a64TmpA, slot.bVecVal)
			a.dup2D(vreg(slot.bVec), a64TmpA)
			if slot.bLo >= 0 {
				a.neonUzp14S(vreg(slot.bLo), vreg(slot.bVec), vreg(slot.bVec))
			}
			if slot.bHi >= 0 {
				a.neonUzp24S(vreg(slot.bHi), vreg(slot.bVec), vreg(slot.bVec))
			}
		}
		if slot.dLo >= 0 {
			a.loadImm64(a64TmpA, slot.dVal)
			a.dup2D(vreg(slot.dLo), a64TmpA)
			if slot.dHi >= 0 {
				a.neonUzp24S(vreg(slot.dHi), vreg(slot.dLo), vreg(slot.dLo))
			}
			a.neonUzp14S(vreg(slot.dLo), vreg(slot.dLo), vreg(slot.dLo))
		}
	}

	// Optional 64-bit word accumulator in a free a64ColGPRPool reg for SinkFilterBitmask.
	regBitAcc := int8(-1)
	if p.Sink == SinkFilterBitmask {
		for r, gr := range a64ColGPRPool {
			if usedGPR&(1<<uint(r)) == 0 {
				regBitAcc = int8(gr)
				a.movZ(gr, 0, 0)
				break
			}
		}
	}

	matVec := func(opIdx int32, scr int8) uint32 {
		if pl.loc[opIdx] >= 0 {
			return vreg(pl.loc[opIdx])
		}
		v := vreg(scr)
		a.dup2D(v, a64ColGPRPool[pl.constScalarReg[opIdx]])
		return v
	}

	binOps := func(n Node, scrA, scrB int8) (uint32, uint32) {
		va := matVec(n.A, scrA)
		bScr := scrA
		if pl.loc[n.A] < 0 {
			bScr = scrB
		}
		return va, matVec(n.B, bScr)
	}

	// Wave 4: Predicate-first late materialization plan (check slot safety vs payloadNodes).
	predNodes, payloadNodes, hasSharedNonConst, useLateMat := splitSIMDPredicatePhases(p)
	if useLateMat {
		var predLiveSlot uint32
		predSet := make(map[int]bool, len(predNodes))
		for _, pi := range predNodes {
			predSet[pi] = true
		}
		markNeed := func(idx int) {
			if idx >= 0 && pl.live[idx] && pl.loc[idx] >= 0 && pl.loc[idx] < 32 {
				predLiveSlot |= 1 << uint(pl.loc[idx])
			}
		}
		markNeed(p.FilterNode)
		for _, qi := range payloadNodes {
			nd := nodes[qi]
			for _, u := range [3]int32{nd.A, nd.B, nd.C} {
				if u >= 0 && predSet[int(u)] {
					markNeed(int(u))
				}
			}
		}
		for _, qi := range payloadNodes {
			if pl.live[qi] && pl.loc[qi] >= 0 && (predLiveSlot&(1<<uint(pl.loc[qi]))) != 0 {
				useLateMat = false
				break
			}
		}
		for _, qi := range payloadNodes {
			nd := nodes[qi]
			for _, u := range [3]int32{nd.A, nd.B, nd.C} {
				if u >= 0 && predSet[int(u)] && pl.live[u] && pl.loc[u] >= 0 {
					for _, pi := range predNodes {
						if pi > int(u) && pl.live[pi] && pl.loc[pi] == pl.loc[u] {
							useLateMat = false
							break
						}
					}
				}
			}
		}
	}

	var colRowPtr [MaxCols]int8
	for c := range colRowPtr {
		colRowPtr[c] = -1
	}
	outRowPtr := int8(-1)
	numUsedCols := 0
	for c := range p.NumCols {
		if pl.usedCols[c] {
			numUsedCols++
		}
	}
	totalPtrs := numUsedCols
	if p.Sink == SinkProjectI64 {
		totalPtrs++
	}
	hasDiv32U := false
	for _, nd := range nodes {
		if nd.Op == OpDivConst && nd.A >= 0 && hasIv[nd.A] && fitsUnsigned32(ivs[nd.A]) && nd.Imm > 1 && nd.Imm <= math.MaxUint32 {
			hasDiv32U = true
			break
		}
	}
	nextPtrReg := uint32(a64TmpA)
	if totalPtrs > 3 || p.Sink == SinkFilterBitmask || p.Sink == SinkFilterIndices || hasDiv32U {
		// Reserve a64TmpA (X3) as scratch for uncached columns, nibble packing, and magic32u loads.
		nextPtrReg = a64TmpB
	}
	if !useLateMat {
		for c := range p.NumCols {
			if pl.colReg[c] >= 0 && nextPtrReg <= a64TmpC {
				colRowPtr[c] = int8(nextPtrReg)
				nextPtrReg++
			}
		}
	}
	if p.Sink == SinkProjectI64 && nextPtrReg <= a64TmpC {
		outRowPtr = int8(nextPtrReg)
	}

	// Track all used pool slots so Wave 3/4 helpers (STP Q, late-mat, compress-store) never alias.
	var usedPoolSlots uint32
	markPoolSlot := func(slot int8) {
		if slot >= 0 && int(slot) < 32 {
			usedPoolSlots |= 1 << uint(slot)
		}
	}
	for i, slot := range pl.loc {
		if pl.live[i] {
			markPoolSlot(slot)
		}
	}
	for _, slot := range pl.betweenScr {
		markPoolSlot(slot)
	}
	for _, slot := range pl.constScrA {
		markPoolSlot(slot)
	}
	for _, slot := range pl.constScrB {
		markPoolSlot(slot)
	}
	for _, slot := range pl.opScr {
		markPoolSlot(slot)
	}
	for _, slot := range pl.mulConstLo {
		markPoolSlot(slot)
	}
	for _, slot := range pl.mulConstHi {
		markPoolSlot(slot)
	}
	markPoolSlot(pl.bsOne)
	markPoolSlot(pl.bs64)
	for _, slot := range pl.bsBase {
		markPoolSlot(slot)
	}
	for _, slot := range pl.bsMask {
		markPoolSlot(slot)
	}
	for _, ds := range pl.divSlots {
		markPoolSlot(ds.bVec)
		markPoolSlot(ds.bLo)
		markPoolSlot(ds.bHi)
		markPoolSlot(ds.dLo)
		markPoolSlot(ds.dHi)
	}
	markPoolSlot(pl.vCnt2)
	markPoolSlot(pl.vSum2)
	markPoolSlot(pl.vMin2)
	markPoolSlot(pl.vMax2)
	takeSparePoolV := func() (uint32, bool) {
		for s := pl.poolSize - 1; s >= 0; s-- {
			if (usedPoolSlots & (1 << uint(s))) == 0 {
				usedPoolSlots |= 1 << uint(s)
				return a64VecPool[s], true
			}
		}
		return 0, false
	}

	// Reserve one spare pool register to pair SinkProjectI64 stores into STP Q (32B/inst).
	var vProj0 uint32
	useStpProj := false
	if p.Sink == SinkProjectI64 {
		if r, ok := takeSparePoolV(); ok {
			vProj0 = r
			useStpProj = true
		}
	}

	// Wave 4: Predicate-first late materialization register reservation.
	var vPred0 uint32
	useLateMat4 := false
	if useLateMat && !hasSharedNonConst && pl.sinkScrReg >= 0 && pl.sinkScrReg != pl.loc[p.FilterNode] {
		if r, ok := takeSparePoolV(); ok {
			vPred0 = r
			useLateMat4 = true
		}
	}

	// Wave 4: Branchless SinkFilterIndices compress-store plan (TBL.16B + compressLUT16 + STR Q).
	useCompressFI := false
	var fiOutIdxGPR, fiLutPtrGPR, fiPopLUTGPR, fiMaskFGPR uint32
	var vFIM4, vFIBitMask, vFIRowIdx, vFIFour uint32
	if p.Sink == SinkFilterIndices && p.FilterNode >= 0 {
		var freeGPRs [4]uint32
		nFreeGPR := 0
		for r, gr := range a64ColGPRPool {
			if usedGPR&(1<<uint(r)) == 0 {
				freeGPRs[nFreeGPR] = gr
				nFreeGPR++
				if nFreeGPR == 4 {
					break
				}
			}
		}
		var freeV [4]uint32
		nFreeV := 0
		for s := pl.poolSize - 1; s >= 0; s-- {
			if (usedPoolSlots & (1 << uint(s))) == 0 {
				freeV[nFreeV] = a64VecPool[s]
				nFreeV++
				if nFreeV == 4 {
					break
				}
			}
		}
		if nFreeGPR == 4 && nFreeV == 4 {
			useCompressFI = true
			fiOutIdxGPR, fiLutPtrGPR, fiPopLUTGPR, fiMaskFGPR = freeGPRs[0], freeGPRs[1], freeGPRs[2], freeGPRs[3]
			vFIM4, vFIBitMask, vFIRowIdx, vFIFour = freeV[0], freeV[1], freeV[2], freeV[3]
			a.ldrOff(fiOutIdxGPR, a64Args, offOutIndices)
			a.ldrOff(fiLutPtrGPR, a64Args, offCompressLUTPtr)
			a.loadImm64(fiPopLUTGPR, 0x4332322132212110)
			a.movZ(fiMaskFGPR, 0xF, 0)
			a.ldrOff(a64TmpC, a64Args, offSpill)
			a.loadImm64(a64TmpA, int64((uint64(2)<<32)|1))
			a.strOff(a64TmpA, a64TmpC, 0)
			a.loadImm64(a64TmpA, int64((uint64(8)<<32)|4))
			a.strOff(a64TmpA, a64TmpC, 8)
			a.ldrQOff(vFIBitMask, a64TmpC, 0)
			a.loadImm64(a64TmpA, int64((uint64(4)<<32)|4))
			a.strOff(a64TmpA, a64TmpC, 0)
			a.strOff(a64TmpA, a64TmpC, 8)
			a.ldrQOff(vFIFour, a64TmpC, 0)
			a.ldrOff(a64TmpA, a64Args, offRowBase)
			a.lslImm(a64TmpB, a64TmpA, 32)
			a.lsrImm(a64TmpB, a64TmpB, 32)
			a.addImm(a64TmpA, a64TmpA, 1)
			a.lslImm(a64TmpA, a64TmpA, 32)
			a.orr(a64TmpB, a64TmpB, a64TmpA)
			a.strOff(a64TmpB, a64TmpC, 0)
			a.ldrOff(a64TmpA, a64Args, offRowBase)
			a.addImm(a64TmpA, a64TmpA, 2)
			a.lslImm(a64TmpB, a64TmpA, 32)
			a.lsrImm(a64TmpB, a64TmpB, 32)
			a.addImm(a64TmpA, a64TmpA, 1)
			a.lslImm(a64TmpA, a64TmpA, 32)
			a.orr(a64TmpB, a64TmpB, a64TmpA)
			a.strOff(a64TmpB, a64TmpC, 8)
			a.ldrQOff(vFIRowIdx, a64TmpC, 0)
		}
	}

	emitNEONNode := func(i int, rowOff uint32) {
		n := nodes[i]
		if !pl.live[i] || isNEONBroadcastNode(n.Op) {
			return
		}
		vd := vreg(pl.loc[i])
		scrA := pl.constScrA[i]
		scrB := pl.constScrB[i]
		switch n.Op {
			case OpColRef:
				if colRowPtr[n.Col] >= 0 {
					a.ldrQOff(vd, uint32(colRowPtr[n.Col]), rowOff*8)
				} else if pl.colReg[n.Col] >= 0 {
					a.addLSL(a64TmpA, uint32(pl.colReg[n.Col]), a64Row, 3)
					a.ldrQOff(vd, a64TmpA, rowOff*8)
				} else {
					a.ldrOff(a64TmpA, a64Args, offCols+uint32(n.Col)*8)
					a.addLSL(a64TmpA, a64TmpA, a64Row, 3)
					a.ldrQOff(vd, a64TmpA, rowOff*8)
				}
			case OpShl, OpShr:
				va := vreg(pl.loc[n.A])
				sh := uint32(uint64(nodes[n.B].Imm) & 63)
				if sh == 0 {
					if vd != va {
						a.neonOrr16B(vd, va, va)
					}
				} else if n.Op == OpShl {
					a.neonShl2DImm(vd, va, sh)
				} else {
					a.neonSshr2DImm(vd, va, sh)
				}
			case OpNeg:
				a.neonNeg2D(vd, vreg(pl.loc[n.A]))
			case OpAbs:
				a.neonAbs2D(vd, vreg(pl.loc[n.A]))
			case OpCoalesce:
				va := vreg(pl.loc[n.A])
				if vd != va {
					a.neonOrr16B(vd, va, va)
				}
			case OpIsNull:
				a.neonEor16B(vd, vd, vd)
			case OpIsNotNull:
				a.neonCmeq2D(vd, vd, vd)
			case OpAdd:
				va, vb := binOps(n, scrA, scrB)
				a.neonAdd2D(vd, va, vb)
			case OpSub:
				va, vb := binOps(n, scrA, scrB)
				a.neonSub2D(vd, va, vb)
			case OpMul:
				mk := classifyMulInterval(&ivs, &hasIv, n.A, n.B)
				aB := isNEONBroadcastNode(nodes[n.A].Op)
				bB := isNEONBroadcastNode(nodes[n.B].Op)
				if aB != bB {
					cIdx, vIdx := n.B, n.A
					if aB {
						cIdx, vIdx = n.A, n.B
					}
					t0 := vreg(pl.opScr[0])
					if mk == mulUnsigned32 {
						a.neonXtn2S(t0, vreg(pl.loc[vIdx]))
						a.neonUmull2D(vd, t0, vreg(pl.mulConstLo[cIdx]))
					} else if mk == mulSigned32 {
						a.neonXtn2S(t0, vreg(pl.loc[vIdx]))
						a.neonSmull2D(vd, t0, vreg(pl.mulConstLo[cIdx]))
					} else {
						var bHi uint32
						if pl.mulConstHi[cIdx] >= 0 {
							bHi = vreg(pl.mulConstHi[cIdx])
						}
						a.emitNEONMulByParts2D(vd, vreg(pl.loc[vIdx]), vreg(pl.mulConstLo[cIdx]), bHi, pl.mulConstHiZero[cIdx], t0, vreg(pl.opScr[1]))
					}
				} else {
					va, vb := binOps(n, scrA, scrB)
					if mk == mulUnsigned32 {
						t0, t1 := vreg(pl.opScr[0]), vreg(pl.opScr[1])
						a.neonXtn2S(t0, va)
						a.neonXtn2S(t1, vb)
						a.neonUmull2D(vd, t0, t1)
					} else if mk == mulSigned32 {
						t0, t1 := vreg(pl.opScr[0]), vreg(pl.opScr[1])
						a.neonXtn2S(t0, va)
						a.neonXtn2S(t1, vb)
						a.neonSmull2D(vd, t0, t1)
					} else {
						a.emitNEONMul2D(vd, va, vb, vreg(pl.opScr[0]), vreg(pl.opScr[1]), vreg(pl.opScr[2]))
					}
				}
			case OpInBitset64:
				if n.Mask == 0 {
					a.neonEor16B(vd, vd, vd)
				} else {
					var vBase uint32
					if pl.bsBase[i] >= 0 {
						vBase = vreg(pl.bsBase[i])
					}
					a.emitNEONInBitset642D(vd, vreg(pl.loc[n.A]), vBase, vreg(pl.bsMask[i]), vreg(pl.bs64), vreg(pl.bsOne), vreg(pl.opScr[0]), vreg(pl.opScr[1]), n.Imm, n.Mask)
				}
			case OpDivConst, OpModConst:
				if n.Op == OpDivConst && n.A >= 0 && hasIv[n.A] && fitsUnsigned32(ivs[n.A]) && n.Imm > 1 && n.Imm <= math.MaxUint32 &&
					pl.opScr[0] >= 0 && pl.opScr[1] >= 0 && pl.opScr[2] >= 0 {
					if md, ok := computeMagicDiv32U(uint32(n.Imm)); ok {
						va := vreg(pl.loc[n.A])
						t0, t1, t2 := vreg(pl.opScr[0]), vreg(pl.opScr[1]), vreg(pl.opScr[2])
						if md.pow2 {
							a.neonUshr2DImm(vd, va, md.shift)
							break
						}
						a.loadImm64(a64TmpA, int64(md.mult))
						a.dup2D(t0, a64TmpA)
						a.neonXtn2S(t0, t0)
						a.neonXtn2S(t1, va)
						if !md.add {
							a.neonUmull2D(vd, t1, t0)
							a.neonUshr2DImm(vd, vd, 32+md.shift)
						} else {
							a.neonUmull2D(t2, t1, t0)
							a.neonUshr2DImm(t2, t2, 32)
							a.neonSub2D(t1, va, t2)
							a.neonUshr2DImm(t1, t1, 1)
							a.neonAdd2D(t2, t2, t1)
							a.neonUshr2DImm(vd, t2, md.shift-1)
						}
						break
					}
				}
				slot := pl.divSlots[pl.divSlotIdx[i]]
				var bVec, bLo, bHi, dLo, dHi, t0, t1, t2 uint32
				if slot.bVec >= 0 {
					bVec = vreg(slot.bVec)
				}
				if slot.bLo >= 0 {
					bLo = vreg(slot.bLo)
					bHi = vreg(slot.bHi)
				}
				if slot.dLo >= 0 {
					dLo = vreg(slot.dLo)
				}
				if slot.dHi >= 0 {
					dHi = vreg(slot.dHi)
				}
				if pl.opScr[0] >= 0 {
					t0 = vreg(pl.opScr[0])
				}
				if pl.opScr[1] >= 0 {
					t1 = vreg(pl.opScr[1])
				}
				if pl.opScr[2] >= 0 {
					t2 = vreg(pl.opScr[2])
				}
				a.emitNEONMagicDivMod2D(vd, vreg(pl.loc[n.A]), n.Imm, n.Op == OpModConst, bVec, bLo, bHi, dLo, dHi, t0, t1, t2)
			case OpBitAnd, OpAnd:
				va, vb := binOps(n, scrA, scrB)
				a.neonAnd16B(vd, va, vb)
			case OpBitOr, OpOr:
				va, vb := binOps(n, scrA, scrB)
				a.neonOrr16B(vd, va, vb)
			case OpBitXor:
				va, vb := binOps(n, scrA, scrB)
				a.neonEor16B(vd, va, vb)
			case OpNot:
				a.neonNot16B(vd, vreg(pl.loc[n.A]))
			case OpEq, OpPrefixEq:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmeq2D(vd, va, vb)
			case OpNe, OpIsDistinctFrom:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmeq2D(vd, va, vb)
				if !(pl.invertRootCount && i == p.FilterNode) {
					a.neonNot16B(vd, vd)
				}
			case OpGt:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmgt2D(vd, va, vb)
			case OpLt:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmgt2D(vd, vb, va)
			case OpGe:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmge2D(vd, va, vb)
			case OpLe:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmge2D(vd, vb, va)
			case OpPrefixLt:
				va, vb := binOps(n, scrA, scrB)
				a.neonCmhs2D(vd, va, vb)
				a.neonNot16B(vd, vd)
			case OpBetween:
				switch pl.betweenMode[i] {
				case betweenFalse:
					a.neonEor16B(vd, vd, vd)
				case betweenEq:
					va := vreg(pl.loc[n.A])
					vb := matVec(n.B, scrA)
					a.neonCmeq2D(vd, va, vb)
				case betweenSpanZero:
					va := vreg(pl.loc[n.A])
					vc := matVec(n.C, scrA)
					a.neonCmhs2D(vd, vc, va)
				case betweenSpan:
					va := vreg(pl.loc[n.A])
					vb := matVec(n.B, scrA)
					a.neonSub2D(vd, va, vb)
					vc := matVec(n.C, scrA)
					a.neonCmhs2D(vd, vc, vd)
				default:
					vScr := vreg(pl.betweenScr[i])
					va := vreg(pl.loc[n.A])
					vc := matVec(n.C, pl.betweenScr[i])
					a.neonCmge2D(vScr, vc, va)
					bScr := pl.loc[i]
					if pl.loc[i] == pl.loc[n.A] {
						bScr = scrA
					}
					vb := matVec(n.B, bScr)
					a.neonCmge2D(vd, va, vb)
					a.neonAnd16B(vd, vd, vScr)
				}
			case OpSelect:
				va := vreg(pl.loc[n.A])
				vb := matVec(n.B, scrA)
				vc := matVec(n.C, scrB)
				a.neonOrr16B(vd, va, va)
				a.neonBsl16B(vd, vb, vc)
		}
	}

	emitNEONSink := func(rowOff uint32, vfOverride uint32, hasOverride bool) {
		switch p.Sink {
		case SinkProjectI64:
			if useStpProj {
				if rowOff == 0 {
					a.neonOrr16B(vProj0, vreg(pl.loc[p.ValueNode]), vreg(pl.loc[p.ValueNode]))
				} else if outRowPtr >= 0 {
					a.stpQOff(vProj0, vreg(pl.loc[p.ValueNode]), uint32(outRowPtr), 0)
				} else {
					a.addLSL(a64TmpA, regOutPtr, a64Row, 3)
					a.stpQOff(vProj0, vreg(pl.loc[p.ValueNode]), a64TmpA, 0)
				}
			} else if outRowPtr >= 0 {
				a.strQOff(vreg(pl.loc[p.ValueNode]), uint32(outRowPtr), rowOff*8)
			} else {
				a.addLSL(a64TmpA, regOutPtr, a64Row, 3)
				a.strQOff(vreg(pl.loc[p.ValueNode]), a64TmpA, rowOff*8)
			}
		case SinkFilterBitmask, SinkFilterIndices:
			if p.FilterNode >= 0 {
				vf := vreg(pl.loc[p.FilterNode])
				if p.Sink == SinkFilterBitmask {
					a.neonSub2D(vCnt, vCnt, vf)
				}
				if rowOff == 0 {
					a.umovD(a64TmpA, vf, 0)
					a.ubfx1(regNibble, a64TmpA, 0)
					a.umovD(a64TmpA, vf, 1)
					a.bfi1(regNibble, a64TmpA, 1)
				} else {
					a.umovD(a64TmpA, vf, 0)
					a.bfi1(regNibble, a64TmpA, 2)
					a.umovD(a64TmpA, vf, 1)
					a.bfi1(regNibble, a64TmpA, 3)
				}
			} else if rowOff == 0 {
				a.movZ(regNibble, 0xF, 0)
				if p.Sink == SinkFilterBitmask {
					a.addImm(regCnt, regCnt, 4)
				}
			}
		default:
			curCnt := vCnt
			curSum := vSum
			curMin := vMin
			curMax := vMax
			if rowOff == 2 {
				if pl.vCnt2 >= 0 {
					curCnt = vreg(pl.vCnt2)
				}
				if pl.vSum2 >= 0 {
					curSum = vreg(pl.vSum2)
				}
				if pl.vMin2 >= 0 {
					curMin = vreg(pl.vMin2)
				}
				if pl.vMax2 >= 0 {
					curMax = vreg(pl.vMax2)
				}
			}
			if p.FilterNode >= 0 {
				vf := vreg(pl.loc[p.FilterNode])
				if hasOverride {
					vf = vfOverride
				}
				a.neonSub2D(curCnt, curCnt, vf)
				if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
					vv := vreg(pl.loc[p.ValueNode])
					vScr := vreg(pl.sinkScrReg)
					if p.Sink == SinkMinMaxSumCount {
						// Update min/max BEFORE clobbering vf if vScr aliases vf.
						vMM := vreg(pl.mmScrReg)
						a.neonCmgt2D(vMM, curMin, vv)
						a.neonAnd16B(vMM, vMM, vf)
						a.neonBsl16B(vMM, vv, curMin)
						a.neonOrr16B(curMin, vMM, vMM)
						a.neonCmgt2D(vMM, vv, curMax)
						a.neonAnd16B(vMM, vMM, vf)
						a.neonBsl16B(vMM, vv, curMax)
						a.neonOrr16B(curMax, vMM, vMM)
					}
					a.neonAnd16B(vScr, vf, vv)
					a.neonAdd2D(curSum, curSum, vScr)
				}
			} else {
				if rowOff == 0 {
					a.addImm(regCnt, regCnt, 4)
				}
				if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
					vv := vreg(pl.loc[p.ValueNode])
					a.neonAdd2D(curSum, curSum, vv)
					if p.Sink == SinkMinMaxSumCount {
						vMM := vreg(pl.mmScrReg)
						a.neonCmgt2D(vMM, curMin, vv)
						a.neonBsl16B(vMM, vv, curMin)
						a.neonOrr16B(curMin, vMM, vMM)
						a.neonCmgt2D(vMM, vv, curMax)
						a.neonBsl16B(vMM, vv, curMax)
						a.neonOrr16B(curMax, vMM, vMM)
					}
				}
			}
		}
	}

	emitNEONPair := func(rowOff uint32) {
		for i := range nodes {
			emitNEONNode(i, rowOff)
		}
		emitNEONSink(rowOff, 0, false)
	}

	// 4-row unrolled NEON loop (2 x 2-wide pairs; HW stream prefetcher handles sequential reads).
	vec4Head := a.pos()
	for c := range p.NumCols {
		if colRowPtr[c] >= 0 {
			a.addLSL(uint32(colRowPtr[c]), uint32(pl.colReg[c]), a64Row, 3)
		}
	}
	if outRowPtr >= 0 {
		a.addLSL(uint32(outRowPtr), regOutPtr, a64Row, 3)
	}
	switch {
	case useCompressFI:
		for i := range nodes {
			emitNEONNode(i, 0)
		}
		a.neonOrr16B(vFIM4, vreg(pl.loc[p.FilterNode]), vreg(pl.loc[p.FilterNode]))
		for i := range nodes {
			emitNEONNode(i, 2)
		}
		vf1 := vreg(pl.loc[p.FilterNode])
		a.neonUzp14S(vFIM4, vFIM4, vf1)
		a.neonAnd16B(vFIM4, vFIM4, vFIBitMask)
		a.neonAddv4S(vFIM4, vFIM4)
		a.umovW(regNibble, vFIM4, 0)
		skipStore := a.pos()
		a.cbz(regNibble, 0)
		a.ldrQIdx16(vFIM4, fiLutPtrGPR, regNibble)
		a.neonTbl16B(vFIM4, vFIRowIdx, vFIM4)
		a.addLSL(a64TmpA, fiOutIdxGPR, regCnt, 2)
		a.strQOff(vFIM4, a64TmpA, 0)
		a.lslImm(a64TmpA, regNibble, 2)
		a.lsrv(a64TmpA, fiPopLUTGPR, a64TmpA)
		a.and(a64TmpA, a64TmpA, fiMaskFGPR)
		a.add(regCnt, regCnt, a64TmpA)
		a.patchCBZ(skipStore, regNibble, a.pos())
		a.neonAdd4S(vFIRowIdx, vFIRowIdx, vFIFour)

	case useLateMat4:
		for _, i := range predNodes {
			emitNEONNode(i, 0)
		}
		vf := vreg(pl.loc[p.FilterNode])
		a.neonOrr16B(vPred0, vf, vf)
		for _, i := range predNodes {
			emitNEONNode(i, 2)
		}
		vTmp := vreg(pl.sinkScrReg)
		a.neonOrr16B(vTmp, vPred0, vf)
		a.neonUmaxv4S(vTmp, vTmp)
		a.umovW(a64TmpA, vTmp, 0)
		skipPayload := a.pos()
		a.cbz(a64TmpA, 0)
		for _, i := range payloadNodes {
			emitNEONNode(i, 0)
		}
		emitNEONSink(0, vPred0, true)
		for _, i := range payloadNodes {
			emitNEONNode(i, 2)
		}
		emitNEONSink(2, 0, false)
		a.patchCBZ(skipPayload, a64TmpA, a.pos())

	case useLateMat:
		for _, rowOff := range [2]uint32{0, 2} {
			for _, i := range predNodes {
				emitNEONNode(i, rowOff)
			}
			vf := vreg(pl.loc[p.FilterNode])
			a.umovD(a64TmpA, vf, 0)
			a.umovD(a64TmpB, vf, 1)
			a.orr(a64TmpA, a64TmpA, a64TmpB)
			skipPair := a.pos()
			a.cbz(a64TmpA, 0)
			for _, i := range payloadNodes {
				emitNEONNode(i, rowOff)
			}
			emitNEONSink(rowOff, 0, false)
			a.patchCBZ(skipPair, a64TmpA, a.pos())
		}

	default:
		emitNEONPair(0)
		emitNEONPair(2)
	}

	if p.Sink == SinkFilterBitmask {
		if regBitAcc >= 0 {
			a.lslv(a64TmpB, regNibble, a64Row)
			a.orr(uint32(regBitAcc), uint32(regBitAcc), a64TmpB)
			a.addImm(a64TmpA, a64Row, 4)
			a.lslImm(a64TmpB, a64TmpA, 58)
			skipFlush := a.pos()
			a.cbnz(a64TmpB, 0)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.ldrOff(a64TmpC, a64Args, offOutBitmaskPtr)
			a.strIdx8(uint32(regBitAcc), a64TmpC, a64TmpB)
			a.movZ(uint32(regBitAcc), 0, 0)
			a.patchCBNZ(skipFlush, a64TmpB, a.pos())
		} else {
			skipZero := a.pos()
			a.cbz(regNibble, 0)
			a.ldrOff(a64TmpC, a64Args, offOutBitmaskPtr)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.ldrIdx8(a64TmpA, a64TmpC, a64TmpB)
			a.lslv(a64TmpB, regNibble, a64Row)
			a.orr(a64TmpA, a64TmpA, a64TmpB)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.strIdx8(a64TmpA, a64TmpC, a64TmpB)
			a.patchCBZ(skipZero, regNibble, a.pos())
		}
	} else if p.Sink == SinkFilterIndices && !useCompressFI {
		// Fast zero-mask skip: predicted-taken for low-selectivity filters.
		skipEmit := -1
		if p.FilterNode >= 0 {
			skipEmit = a.pos()
			a.cbz(regNibble, 0)
		}
		a.ldrOff(a64TmpC, a64Args, offOutIndices)
		a.ldrOff(a64TmpA, a64Args, offRowBase)
		a.add(a64TmpA, a64TmpA, a64Row)
		if p.FilterNode >= 0 {
			for k := range uint32(4) {
				a.strWIdx4(a64TmpA, a64TmpC, regCnt)
				a.ubfx1(a64TmpB, regNibble, k)
				a.add(regCnt, regCnt, a64TmpB)
				if k < 3 {
					a.addImm(a64TmpA, a64TmpA, 1)
				}
			}
		} else {
			for k := range uint32(4) {
				a.strWIdx4(a64TmpA, a64TmpC, regCnt)
				a.addImm(regCnt, regCnt, 1)
				if k < 3 {
					a.addImm(a64TmpA, a64TmpA, 1)
				}
			}
		}
		if skipEmit >= 0 {
			a.patchCBZ(skipEmit, regNibble, a.pos())
		}
	}

	// Verified 4-row advance tail: ADD X1, X1, #4; ADD X3, X1, #3; CMP X3, X2; B.LT
	a.addImm(a64Row, a64Row, 4)
	a.addImm(a64TmpA, a64Row, 3)
	a.cmp(a64TmpA, a64Count)
	a.bCond(a64CondLT, vec4Head-a.pos())

	if p.Sink == SinkFilterBitmask && regBitAcc >= 0 {
		skipFinal := a.pos()
		a.cbz(uint32(regBitAcc), 0)
		a.lsrImm(a64TmpB, a64Row, 6)
		a.ldrOff(a64TmpC, a64Args, offOutBitmaskPtr)
		a.strIdx8(uint32(regBitAcc), a64TmpC, a64TmpB)
		a.patchCBZ(skipFinal, uint32(regBitAcc), a.pos())
	}

	if usesVecCnt {
		if pl.vCnt2 >= 0 {
			a.neonAdd2D(vCnt, vCnt, vreg(pl.vCnt2))
		}
		a.umovD(a64TmpA, vCnt, 0)
		a.umovD(a64TmpB, vCnt, 1)
		a.add(a64TmpA, a64TmpA, a64TmpB)
		if pl.invertRootCount {
			a.sub(a64TmpA, a64Row, a64TmpA)
		}
		a.add(regCnt, regCnt, a64TmpA)
		if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
			if pl.vSum2 >= 0 {
				a.neonAdd2D(vSum, vSum, vreg(pl.vSum2))
			}
			a.umovD(a64TmpC, vSum, 0)
			a.add(regSum, regSum, a64TmpC)
			a.umovD(a64TmpC, vSum, 1)
			a.add(regSum, regSum, a64TmpC)
		}
		if p.Sink == SinkMinMaxSumCount {
			// Only merge min/max into args if at least one vector row passed.
			skipMerge := -1
			if p.FilterNode >= 0 {
				skipMerge = a.pos()
				a.cbz(a64TmpA, 0)
			}
			if pl.vMin2 >= 0 {
				vMM := vreg(pl.mmScrReg)
				vM2 := vreg(pl.vMin2)
				a.neonCmgt2D(vMM, vMin, vM2)
				a.neonBsl16B(vMM, vM2, vMin)
				a.neonOrr16B(vMin, vMM, vMM)
			}
			if pl.vMax2 >= 0 {
				vMM := vreg(pl.mmScrReg)
				vM2 := vreg(pl.vMax2)
				a.neonCmgt2D(vMM, vM2, vMax)
				a.neonBsl16B(vMM, vM2, vMax)
				a.neonOrr16B(vMax, vMM, vMM)
			}
			a.umovD(a64TmpA, vMin, 0)
			a.umovD(a64TmpB, vMin, 1)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, a64CondLT)
			a.ldrOff(a64TmpC, a64Args, offHasMin)
			hasInit := a.pos()
			a.cbnz(a64TmpC, 0)
			a.strOff(a64TmpA, a64Args, offOutMin)
			a.umovD(a64TmpA, vMax, 0)
			a.umovD(a64TmpB, vMax, 1)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, a64CondGT)
			a.strOff(a64TmpA, a64Args, offOutMax)
			a.movZ(a64TmpC, 1, 0)
			a.strOff(a64TmpC, a64Args, offHasMin)
			doneMerge := a.pos()
			a.b(0)
			a.patchCBNZ(hasInit, a64TmpC, a.pos())
			a.ldrOff(a64TmpB, a64Args, offOutMin)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, a64CondLT)
			a.strOff(a64TmpA, a64Args, offOutMin)
			a.umovD(a64TmpA, vMax, 0)
			a.umovD(a64TmpB, vMax, 1)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, a64CondGT)
			a.ldrOff(a64TmpB, a64Args, offOutMax)
			a.cmp(a64TmpA, a64TmpB)
			a.csel(a64TmpA, a64TmpA, a64TmpB, a64CondGT)
			a.strOff(a64TmpA, a64Args, offOutMax)
			a.patchB(doneMerge, a.pos())
			if skipMerge >= 0 {
				a.patchCBZ(skipMerge, a64TmpA, a.pos())
			}
		}
	}
	a.patchBCond(skipVec4, a64CondLT, a.pos())

	// Flush vector results to args before scalar tail (tail reads/updates args directly).
	if p.Sink == SinkProjectI64 {
		a.add(regCnt, regCnt, a64Row)
	}
	a.strOff(regCnt, a64Args, offOutCount)
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount {
		a.strOff(regSum, a64Args, offOutSum)
	}

	a.emitNEONSpillTail(p)

	a.patchCBZ(earlyRet, a64Count, a.pos())
	a.emit(a64RET)

	return a.finalize(VerifyARM64Code, "neon")
}

// emitNEONSpillTail handles trailing 0..3 rows using spillEmitIntNodeOpt(..., false),
// so arbitrarily wide 24-vector-register DAGs, OpParamI64, and all NEON sinks
// share exact scalar semantics without GPR pressure limits.
func (a *a64Asm) emitNEONSpillTail(p *Program) {
	a.cmp(a64Row, a64Count)
	skipTail := a.pos()
	a.bCond(a64CondGE, 0)
	a.movZ(a64NullLo, 0, 0)
	a.movZ(a64NullHi, 0, 0)
	tailHead := a.pos()
	for i, n := range p.Nodes {
		if n.Op == OpDivConst {
			// Avoid pre-existing emitMagicDivMod aliasing bug when dst == ra == a64TmpA and md.AddSub == 1.
			a.spillLoadNode(a64TmpC, int(n.A))
			a.emitMagicDivMod(a64TmpA, a64TmpC, n.Imm, false)
			a.spillStoreNode(i, a64TmpA)
			a.getNull(a64TmpA, int(n.A))
			a.setNull(i, a64TmpA)
			continue
		}
		_, _ = a.spillEmitIntNodeOpt(i, n, false)
	}
	if p.Sink == SinkProjectI64 {
		a.spillLoadNode(a64TmpA, p.ValueNode)
		a.ldrOff(a64TmpB, a64Args, offOutI64Ptr)
		a.strIdx8(a64TmpA, a64TmpB, a64Row)
		a.spillEmitIncOutCount()
	} else {
		skipF := -1
		if p.FilterNode >= 0 {
			a.spillLoadNode(a64TmpA, p.FilterNode)
			skipF = a.pos()
			a.cbz(a64TmpA, 0)
		}
		switch p.Sink {
		case SinkCount:
			a.spillEmitIncOutCount()
		case SinkSumI64, SinkMinMaxSumCount:
			a.spillLoadNode(a64TmpA, p.ValueNode)
			a.ldrOff(a64TmpB, a64Args, offOutSum)
			a.add(a64TmpB, a64TmpB, a64TmpA)
			a.strOff(a64TmpB, a64Args, offOutSum)
			if p.Sink == SinkMinMaxSumCount {
				a.ldrOff(a64TmpB, a64Args, offHasMin)
				hasM := a.pos()
				a.cbnz(a64TmpB, 0)
				a.strOff(a64TmpA, a64Args, offOutMin)
				a.strOff(a64TmpA, a64Args, offOutMax)
				a.movZ(a64TmpB, 1, 0)
				a.strOff(a64TmpB, a64Args, offHasMin)
				doneM := a.pos()
				a.b(0)
				a.patchCBNZ(hasM, a64TmpB, a.pos())
				a.ldrOff(a64TmpB, a64Args, offOutMin)
				a.cmp(a64TmpA, a64TmpB)
				a.csel(a64TmpB, a64TmpA, a64TmpB, a64CondLT)
				a.strOff(a64TmpB, a64Args, offOutMin)
				a.ldrOff(a64TmpB, a64Args, offOutMax)
				a.cmp(a64TmpA, a64TmpB)
				a.csel(a64TmpB, a64TmpA, a64TmpB, a64CondGT)
				a.strOff(a64TmpB, a64Args, offOutMax)
				a.patchB(doneM, a.pos())
			}
			a.spillEmitIncOutCount()
		case SinkFilterIndices:
			a.ldrOff(a64TmpA, a64Args, offOutCount)
			a.ldrOff(a64TmpB, a64Args, offRowBase)
			a.add(a64TmpB, a64TmpB, a64Row)
			a.ldrOff(a64TmpC, a64Args, offOutIndices)
			a.strWIdx4(a64TmpB, a64TmpC, a64TmpA)
			a.addImm(a64TmpA, a64TmpA, 1)
			a.strOff(a64TmpA, a64Args, offOutCount)
		case SinkFilterBitmask:
			a.ldrOff(a64TmpC, a64Args, offOutBitmaskPtr)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.ldrIdx8(a64TmpA, a64TmpC, a64TmpB)
			a.movZ(a64TmpB, 1, 0)
			a.lslv(a64TmpB, a64TmpB, a64Row)
			a.orr(a64TmpA, a64TmpA, a64TmpB)
			a.lsrImm(a64TmpB, a64Row, 6)
			a.strIdx8(a64TmpA, a64TmpC, a64TmpB)
			a.spillEmitIncOutCount()
		}
		if skipF >= 0 {
			a.patchCBZ(skipF, a64TmpA, a.pos())
		}
	}
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, tailHead-a.pos())
	a.patchBCond(skipTail, a64CondGE, a.pos())
}
