package exprjit

import (
	"fmt"
	"math"
)

func (a *x64Asm) addImm8(rd, imm uint8) {
	a.emit(rex(1, 0, 0, rd), 0x83, modrm(3, 0, rd), imm)
}

// Statically verified 4-wide 64-bit AVX2 fast-path emitter for amd64.
// Strictly uses caller-saved vector registers YMM0..YMM7 (never YMM8..YMM15)
// and emits VZEROUPPER (0xC5 0xF8 0x77) before every RET to prevent AVX-SSE
// transition penalties inside the Go runtime.
const (
	x64VZeroUpperB0 byte = 0xC5
	x64VZeroUpperB1 byte = 0xF8
	x64VZeroUpperB2 byte = 0x77

	vexMap0F   uint8 = 1
	vexMap0F38 uint8 = 2
	vexMap0F3A uint8 = 3

	vexPPNone uint8 = 0
	vexPP66   uint8 = 1
	vexPPF3   uint8 = 2
)

// vex3 emits a 3-byte VEX prefix (0xC4) for YMM0..YMM7 and GPRs R0..R15.
func (a *x64Asm) vex3(mmmmm, w, vvvv, l, pp, reg, idx, rm uint8) {
	b1 := (((^(reg >> 3)) & 1) << 7) | (((^(idx >> 3)) & 1) << 6) | (((^(rm >> 3)) & 1) << 5) | (mmmmm & 0x1F)
	b2 := ((w & 1) << 7) | (((^vvvv) & 0x0F) << 3) | ((l & 1) << 2) | (pp & 3)
	a.emit(0xC4, b1, b2)
}

func (a *x64Asm) vzeroupper() {
	a.emit(x64VZeroUpperB0, x64VZeroUpperB1, x64VZeroUpperB2)
}

// vmovdquLoadSIB emits VMOVDQU ymm, [rBase + rIdx*8].
func (a *x64Asm) vmovdquLoadSIB(yd, rBase, rIdx uint8) {
	a.vex3(vexMap0F, 0, 0, 1, vexPPF3, yd, rIdx, rBase)
	a.emit(0x6F, modrm(0, yd, 4), (3<<6)|((rIdx&7)<<3)|(rBase&7))
}

// vmovdquStoreSIB emits VMOVDQU [rBase + rIdx*8], ys.
func (a *x64Asm) vmovdquStoreSIB(rBase, rIdx, ys uint8) {
	a.vex3(vexMap0F, 0, 0, 1, vexPPF3, ys, rIdx, rBase)
	a.emit(0x7F, modrm(0, ys, 4), (3<<6)|((rIdx&7)<<3)|(rBase&7))
}

// vmovupdStoreSIB emits VMOVUPD [rBase + rIdx*8], ys.
func (a *x64Asm) vmovupdStoreSIB(rBase, rIdx, ys uint8) {
	a.vex3(vexMap0F, 0, 0, 1, vexPP66, ys, rIdx, rBase)
	a.emit(0x11, modrm(0, ys, 4), (3<<6)|((rIdx&7)<<3)|(rBase&7))
}

// vmovdquLoad128SIB1 emits VMOVDQU xmm, [rBase + rIdx*1].
func (a *x64Asm) vmovdquLoad128SIB1(xd, rBase, rIdx uint8) {
	a.vex3(vexMap0F, 0, 0, 0, vexPPF3, xd, rIdx, rBase)
	a.emit(0x6F, modrm(0, xd, 4), ((rIdx&7)<<3)|(rBase&7))
}

// vmovdquStore128SIB4 emits VMOVDQU [rBase + rIdx*4], xs.
func (a *x64Asm) vmovdquStore128SIB4(rBase, rIdx, xs uint8) {
	a.vex3(vexMap0F, 0, 0, 0, vexPPF3, xs, rIdx, rBase)
	a.emit(0x7F, modrm(0, xs, 4), (2<<6)|((rIdx&7)<<3)|(rBase&7))
}

// vptest emits VPTEST ya, yb (sets ZF iff (ya & yb) == 0).
func (a *x64Asm) vptest(ya, yb uint8) {
	a.vex3(vexMap0F38, 0, 0, 1, vexPP66, ya, 0, yb)
	a.emit(0x17, modrm(3, ya, yb))
}

// vpshufb128 emits VPSHUFB xd, xn, xm.
func (a *x64Asm) vpshufb128(xd, xn, xm uint8) {
	a.vex3(vexMap0F38, 0, xn, 0, vexPP66, xd, 0, xm)
	a.emit(0x00, modrm(3, xd, xm))
}

// vpaddd128 emits VPADDD xd, xn, xm.
func (a *x64Asm) vpaddd128(xd, xn, xm uint8) {
	a.vex3(vexMap0F, 0, xn, 0, vexPP66, xd, 0, xm)
	a.emit(0xFE, modrm(3, xd, xm))
}

// vfmadd231pd emits VFMADD231PD yd, yn, ym (yd = yn*ym + yd).
func (a *x64Asm) vfmadd231pd(yd, yn, ym uint8) {
	a.vex3(vexMap0F38, 1, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xB8, modrm(3, yd, ym))
}

// vfmsub231pd emits VFMSUB231PD yd, yn, ym (yd = yn*ym - yd).
func (a *x64Asm) vfmsub231pd(yd, yn, ym uint8) {
	a.vex3(vexMap0F38, 1, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xBA, modrm(3, yd, ym))
}

// vpbroadcastd emits VPBROADCASTD yd/xd, xm.
func (a *x64Asm) vpbroadcastd(yd, xm uint8, l uint8) {
	a.vex3(vexMap0F38, 0, 0, l, vexPP66, yd, 0, xm)
	a.emit(0x58, modrm(3, yd, xm))
}

func (a *x64Asm) vpaddd(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xFE, modrm(3, yd, ym))
}
func (a *x64Asm) vpsubd(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xFA, modrm(3, yd, ym))
}
func (a *x64Asm) vpmulld(yd, yn, ym uint8) {
	a.vex3(vexMap0F38, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x40, modrm(3, yd, ym))
}
func (a *x64Asm) vpcmpeqd(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x76, modrm(3, yd, ym))
}
func (a *x64Asm) vpcmpgtd(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x66, modrm(3, yd, ym))
}
func (a *x64Asm) vpmovsxdq(yd, xm uint8) {
	a.vex3(vexMap0F38, 0, 0, 1, vexPP66, yd, 0, xm)
	a.emit(0x25, modrm(3, yd, xm))
}
func (a *x64Asm) vpmovzxdq(yd, xm uint8) {
	a.vex3(vexMap0F38, 0, 0, 1, vexPP66, yd, 0, xm)
	a.emit(0x35, modrm(3, yd, xm))
}
func (a *x64Asm) vpslldImm(yd, ym, imm uint8) {
	a.vex3(vexMap0F, 0, yd, 1, vexPP66, 0, 0, ym)
	a.emit(0x72, modrm(3, 6, ym), imm&31)
}
func (a *x64Asm) vpsrldImm(yd, ym, imm uint8) {
	a.vex3(vexMap0F, 0, yd, 1, vexPP66, 0, 0, ym)
	a.emit(0x72, modrm(3, 2, ym), imm&31)
}
func (a *x64Asm) vpsradImm(yd, ym, imm uint8) {
	a.vex3(vexMap0F, 0, yd, 1, vexPP66, 0, 0, ym)
	a.emit(0x72, modrm(3, 4, ym), imm&31)
}
func (a *x64Asm) vmovmskps(rd, ym uint8) {
	a.vex3(vexMap0F, 0, 0, 1, vexPPNone, rd, 0, ym)
	a.emit(0x50, modrm(3, rd, ym))
}

// vmovqFromGPR emits VMOVQ xmm, r64.
func (a *x64Asm) vmovqFromGPR(xd, rs uint8) {
	a.vex3(vexMap0F, 1, 0, 0, vexPP66, xd, 0, rs)
	a.emit(0x6E, modrm(3, xd, rs))
}

// vmovqToGPR emits VMOVQ r64, xmm (note: xmm in modrm.reg, gpr in modrm.rm).
func (a *x64Asm) vmovqToGPR(rd, xs uint8) {
	a.vex3(vexMap0F, 1, 0, 0, vexPP66, xs, 0, rd)
	a.emit(0x7E, modrm(3, xs, rd))
}

// vmovmskpd emits VMOVMSKPD r32/r64, ymm (extracts sign bit of each 64-bit lane into bits 0..3).
func (a *x64Asm) vmovmskpd(rd, ym uint8) {
	a.vex3(vexMap0F, 0, 0, 1, vexPP66, rd, 0, ym)
	a.emit(0x50, modrm(3, rd, ym))
}

// vpbroadcastq emits VPBROADCASTQ ymm, xmm.
func (a *x64Asm) vpbroadcastq(yd, xm uint8) {
	a.vex3(vexMap0F38, 0, 0, 1, vexPP66, yd, 0, xm)
	a.emit(0x59, modrm(3, yd, xm))
}

func (a *x64Asm) vpaddq(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xD4, modrm(3, yd, ym))
}
func (a *x64Asm) vpsubq(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xFB, modrm(3, yd, ym))
}
func (a *x64Asm) vpand(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xDB, modrm(3, yd, ym))
}

// vpandn emits VPANDN yd, yn, ym (computes (~yn) & ym).
func (a *x64Asm) vpandn(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xDF, modrm(3, yd, ym))
}

// vpsllqImm emits VPSLLQ yd, ym, imm8 (NOTE: dst in VEX.vvvv, src in ModRM.rm, ModRM.reg=6).
func (a *x64Asm) vpsllqImm(yd, ym, imm uint8) {
	a.vex3(vexMap0F, 0, yd, 1, vexPP66, 0, 0, ym)
	a.emit(0x73, modrm(3, 6, ym), imm&63)
}

// vpsrlqImm emits VPSRLQ yd, ym, imm8 (NOTE: dst in VEX.vvvv, src in ModRM.rm, ModRM.reg=2).
func (a *x64Asm) vpsrlqImm(yd, ym, imm uint8) {
	a.vex3(vexMap0F, 0, yd, 1, vexPP66, 0, 0, ym)
	a.emit(0x73, modrm(3, 2, ym), imm&63)
}

// vpmuludq emits VPMULUDQ yd, yn, ym (unsigned 32x32->64 multiply of low 32 bits per 64-bit lane).
func (a *x64Asm) vpmuludq(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xF4, modrm(3, yd, ym))
}

// vpmuldq emits VPMULDQ yd, yn, ym (signed 32x32->64 multiply of low 32 bits per 64-bit lane).
func (a *x64Asm) vpmuldq(yd, yn, ym uint8) {
	a.vex3(vexMap0F38, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x28, modrm(3, yd, ym))
}

// vpsrlvq emits VPSRLVQ yd, yn, ym (per-lane logical right shift; counts >= 64 yield 0).
func (a *x64Asm) vpsrlvq(yd, yn, ym uint8) {
	a.vex3(vexMap0F38, 1, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x45, modrm(3, yd, ym))
}

// vblendvpd emits VBLENDVPD yd, yn(false), ym(true), mask (selects by sign bit of mask per 64-bit lane).
func (a *x64Asm) vblendvpd(yd, yn, ym, mask uint8) {
	a.vex3(vexMap0F3A, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x4B, modrm(3, yd, ym), (mask&0xF)<<4)
}

func (a *x64Asm) loadImmYMM(yd uint8, v int64) {
	a.movImm64(x64RCX, v)
	a.vmovqFromGPR(yd, x64RCX)
	a.vpbroadcastq(yd, yd)
}

// emitAVX2Mul emits exact mod-2^64 4-wide multiplication yd = ya * yb.
// Requires t1, t2 distinct from each other and from {ya, yb}; yd may alias ya or yb.
func (a *x64Asm) emitAVX2Mul(yd, ya, yb, t1, t2 uint8) {
	a.vpsrlqImm(t1, ya, 32) // aH
	a.vpmuludq(t1, t1, yb)  // aH * bL
	a.vpsrlqImm(t2, yb, 32) // bH
	a.vpmuludq(t2, t2, ya)  // bH * aL
	a.vpaddq(t1, t1, t2)    // aH*bL + bH*aL
	a.vpsllqImm(t1, t1, 32) // (aH*bL + bH*aL) << 32
	a.vpmuludq(t2, ya, yb)  // aL * bL
	a.vpaddq(yd, t1, t2)    // lo64(a * b)
}

func (a *x64Asm) constYMMOrLoad(fallback uint8, v int64, constYMM map[int64]uint8) uint8 {
	if constYMM != nil {
		if r, ok := constYMM[v]; ok {
			return r
		}
	}
	a.loadImmYMM(fallback, v)
	return fallback
}

// emitAVX2InBitset64 emits exact 4-wide unsigned bitset membership check:
// yd = (uint64(ya - base) < 64 && ((mask >> uint64(ya - base)) & 1) != 0) ? -1 : 0.
// Requires t1, t2 distinct from each other and from ya; yd may alias ya.
func (a *x64Asm) emitAVX2InBitset64(yd, ya, t1, t2 uint8, base int64, mask uint64) {
	a.emitAVX2InBitset64Const(yd, ya, t1, t2, base, mask, nil)
}

func (a *x64Asm) emitAVX2InBitset64Const(yd, ya, t1, t2 uint8, base int64, mask uint64, constYMM map[int64]uint8) {
	rBase := a.constYMMOrLoad(t1, base, constYMM)
	a.vpsubq(yd, ya, rBase) // d = uint64(a) - uint64(base)
	a.vpsrlqImm(t1, yd, 6)  // d >> 6 == 0 iff unsigned d < 64
	a.vpxor(t2, t2, t2)
	a.vpcmpeqq(t1, t1, t2) // t1 = (d < 64) ? -1 : 0
	rMask := a.constYMMOrLoad(t2, int64(mask), constYMM)
	a.vpsrlvq(yd, rMask, yd) // yd = (d < 64) ? (mask >> d) : 0
	rOne := a.constYMMOrLoad(t2, 1, constYMM)
	a.vpand(yd, yd, rOne) // bit 0 or 0
	a.vpand(yd, yd, t1)   // masked by unsigned d < 64
	a.vpcmpeqq(yd, yd, rOne)
}

// emitAVX2DivModConst emits exact 4-wide signed 64-bit constant division or
// remainder (truncated toward zero, matching Go semantics for all int64 values
// including MinInt64, MaxInt64, and -1).
// Requires t1, t2, t3 distinct from each other and from ya; yd may alias ya.
func (a *x64Asm) emitAVX2DivModConst(yd, ya, t1, t2, t3 uint8, d int64, isMod bool) {
	a.emitAVX2DivModConstHoisted(yd, ya, t1, t2, t3, d, isMod, nil)
}

func (a *x64Asm) emitAVX2DivModConstHoisted(yd, ya, t1, t2, t3 uint8, d int64, isMod bool, constYMM map[int64]uint8) {
	switch d {
	case 1:
		if isMod {
			a.vpxor(yd, yd, yd)
		} else if yd != ya {
			a.vpor(yd, ya, ya)
		}
		return
	case -1:
		if isMod {
			a.vpxor(yd, yd, yd)
		} else {
			a.vpxor(t1, t1, t1)
			a.vpsubq(yd, t1, ya)
		}
		return
	case math.MinInt64:
		rMin := a.constYMMOrLoad(t1, math.MinInt64, constYMM)
		a.vpcmpeqq(t2, ya, rMin)
		if isMod {
			// MinInt64 % MinInt64 == 0; x % MinInt64 == x otherwise.
			a.vpandn(yd, t2, ya)
		} else {
			// MinInt64 / MinInt64 == 1; x / MinInt64 == 0 otherwise.
			rOne := a.constYMMOrLoad(t1, 1, constYMM)
			a.vpand(yd, t2, rOne)
		}
		return
	}

	md := ComputeMagicDiv64(d)
	mL := int64(uint64(uint32(md.Magic)))
	mH := int64(uint64(md.Magic) >> 32)

	// Step 1: t1 = t0_hi = (xL * mL) >> 32
	rML := a.constYMMOrLoad(t1, mL, constYMM)
	a.vpmuludq(t1, ya, rML)
	a.vpsrlqImm(t1, t1, 32)

	// Step 2: t1 = T1 = t0_hi + xH * mL
	a.vpsrlqImm(t2, ya, 32)
	rML = a.constYMMOrLoad(t3, mL, constYMM)
	a.vpmuludq(t2, t2, rML)
	a.vpaddq(t1, t1, t2)

	// Step 3: t2 = T2_hi = ((T1 & 0xFFFFFFFF) + xL * mH) >> 32
	a.vpsllqImm(t2, t1, 32)
	a.vpsrlqImm(t2, t2, 32)
	rMH := a.constYMMOrLoad(t3, mH, constYMM)
	a.vpmuludq(t3, ya, rMH)
	a.vpaddq(t2, t2, t3)
	a.vpsrlqImm(t2, t2, 32)

	// Step 4: t1 = T1_hi + T2_hi
	a.vpsrlqImm(t1, t1, 32)
	a.vpaddq(t1, t1, t2)

	// Step 5: t1 = hi_u = t1 + xH * mH
	a.vpsrlqImm(t2, ya, 32)
	rMH = a.constYMMOrLoad(t3, mH, constYMM)
	a.vpmuludq(t2, t2, rMH)
	a.vpaddq(t1, t1, t2)

	// Step 6: signed adjustment for mulhi_signed64(ya, md.Magic) + (addSub==1 ? ya : 0).
	// For ya < 0: subtract md.Magic. For md.Magic < 0: magicdiv.go sets addSub=1 iff
	// md.Magic < 0, so the -ya (signed mulhi) and +ya (addSub) terms cancel mod 2^64.
	rMagic := a.constYMMOrLoad(t2, md.Magic, constYMM)
	a.vpxor(t3, t3, t3)
	a.vblendvpd(t2, t3, rMagic, ya)
	a.vpsubq(t1, t1, t2)
	if md.Magic < 0 && md.AddSub != 1 {
		a.vpsubq(t1, t1, ya)
	} else if md.Magic >= 0 && md.AddSub == 1 {
		a.vpaddq(t1, t1, ya)
	}

	// Step 7: arithmetic right shift by md.Shift, round negative toward zero, optional negate.
	if md.Shift > 0 {
		maskHi := int64(^uint64(0) << (64 - md.Shift))
		rMaskHi := a.constYMMOrLoad(t2, maskHi, constYMM)
		a.vpxor(t3, t3, t3)
		a.vblendvpd(t2, t3, rMaskHi, t1)
		a.vpsrlqImm(t1, t1, md.Shift)
		a.vpor(t1, t1, t2)
	}
	a.vpsrlqImm(t2, t1, 63)
	a.vpaddq(t1, t1, t2)
	if md.Negate {
		a.vpxor(t2, t2, t2)
		a.vpsubq(t1, t2, t1)
	}

	if !isMod {
		if yd != t1 {
			a.vpor(yd, t1, t1)
		}
		return
	}

	// Step 8: remainder yd = ya - lo64(q * d) using t1=q, scratch t2/t3.
	dL := int64(uint64(uint32(d)))
	dH := int64(uint64(d) >> 32)
	a.vpsrlqImm(t2, t1, 32) // qH
	rDL := a.constYMMOrLoad(t3, dL, constYMM)
	a.vpmuludq(t2, t2, rDL) // qH * dL
	rDH := a.constYMMOrLoad(t3, dH, constYMM)
	a.vpmuludq(t3, t1, rDH) // qL * dH
	a.vpaddq(t2, t2, t3)    // qH*dL + qL*dH
	a.vpsllqImm(t2, t2, 32) // (qH*dL + qL*dH) << 32
	rDL = a.constYMMOrLoad(t3, dL, constYMM)
	a.vpmuludq(t3, t1, rDL) // qL * dL
	a.vpaddq(t1, t2, t3)    // lo64(q * d)
	a.vpsubq(yd, ya, t1)    // ya - lo64(q * d)
}

func avx2NeedsExtraScratch(nodes []Node) int {
	extra := 0
	for _, n := range nodes {
		switch n.Op {
		case OpDivConst, OpModConst:
			if n.Imm != 0 && n.Imm != 1 && n.Imm != -1 && n.Imm != math.MinInt64 {
				return 2
			}
			if n.Imm == math.MinInt64 && extra < 1 {
				extra = 1
			}
		case OpMul, OpInBitset64:
			if extra < 1 {
				extra = 1
			}
		}
	}
	return extra
}
func (a *x64Asm) vpor(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xEB, modrm(3, yd, ym))
}
func (a *x64Asm) vpxor(yd, yn, ym uint8) {
	a.vex3(vexMap0F, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0xEF, modrm(3, yd, ym))
}
func (a *x64Asm) vpcmpeqq(yd, yn, ym uint8) {
	a.vex3(vexMap0F38, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x29, modrm(3, yd, ym))
}
func (a *x64Asm) vpcmpgtq(yd, yn, ym uint8) {
	a.vex3(vexMap0F38, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x37, modrm(3, yd, ym))
}

// vpblendvb emits VPBLENDVB yd, yn(false), ym(true), mask.
func (a *x64Asm) vpblendvb(yd, yn, ym, mask uint8) {
	a.vex3(vexMap0F3A, 0, yn, 1, vexPP66, yd, 0, ym)
	a.emit(0x4C, modrm(3, yd, ym), (mask&0xF)<<4)
}

// vextracti128 emits VEXTRACTI128 xd, ys, imm8 (note: ys in modrm.reg, xd in modrm.rm).
func (a *x64Asm) vextracti128(xd, ys, imm uint8) {
	a.vex3(vexMap0F3A, 0, 0, 1, vexPP66, ys, 0, xd)
	a.emit(0x39, modrm(3, ys, xd), imm&1)
}

// vpunpckhqdq128 emits VPUNPCKHQDQ xd, xn, xm (128-bit lane copy when xn == xm).
func (a *x64Asm) vpunpckhqdq128(xd, xn, xm uint8) {
	a.vex3(vexMap0F, 0, xn, 0, vexPP66, xd, 0, xm)
	a.emit(0x6D, modrm(3, xd, xm))
}

func avx2IntOpRejectReason(nodes []Node, n Node) string {
	switch n.Op {
	case OpColRef, OpConstI64, OpNeg, OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor,
		OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpAnd, OpOr, OpNot, OpSelect,
		OpIsDistinctFrom, OpCoalesce, OpInBitset64:
		return ""
	case OpDivConst, OpModConst:
		if n.Imm == 0 {
			return "division by zero"
		}
		return ""
	case OpParamI64:
		if n.Imm < 0 || n.Imm >= MaxParams {
			return fmt.Sprintf("param slot %d out of range", n.Imm)
		}
		return ""
	case OpShl:
		if n.B < 0 || int(n.B) >= len(nodes) || nodes[n.B].Op != OpConstI64 {
			return "OpShl requires constant shift count"
		}
		return ""
	default:
		m, _ := LookupOpMeta(n.Op)
		return fmt.Sprintf("unsupported op %s", m.Name)
	}
}

// allocAVX2ValRegs allocates YMM registers from [0..poolSize-1] for NOT-NULL
// 4-wide AVX2 evaluation using exact liveness. OpConstI64 nodes used solely as
// OpShl.B shift counts receive nodeReg == -1 (zero YMM registers consumed).
// When pinConsts is true, loop-invariant OpConstI64/OpParamI64 nodes remain
// live across the whole loop for pre-broadcasting.
func allocAVX2ValRegs(p *Program, poolSize int, sinkRefs []int, pinConsts bool) (nodeReg []int, pinned []bool, lastUse []int, ok bool) {
	nodes := p.Nodes
	n := len(nodes)
	nodeReg = make([]int, n)
	pinned = make([]bool, n)
	lastUse = make([]int, n)
	for i := range n {
		nodeReg[i] = -1
		lastUse[i] = -1
	}
	sinkUse := n
	for _, r := range sinkRefs {
		if r >= 0 && r < n {
			lastUse[r] = sinkUse
		}
	}
	// Walk backward so dead nodes are never marked live.
	for i := n - 1; i >= 0; i-- {
		if lastUse[i] < 0 {
			continue
		}
		nd := nodes[i]
		mark := func(u int32) {
			if u >= 0 && int(u) < i && lastUse[u] < i {
				lastUse[u] = i
			}
		}
		switch nd.Op {
		case OpColRef, OpConstI64, OpParamI64:
		case OpNeg, OpNot, OpIsNull, OpIsNotNull, OpInBitset64, OpDivConst, OpModConst:
			mark(nd.A)
		case OpShl:
			mark(nd.A)
		case OpSelect:
			mark(nd.A)
			mark(nd.B)
			mark(nd.C)
		default:
			mark(nd.A)
			mark(nd.B)
		}
	}
	freeMask := uint16((1 << uint(poolSize)) - 1)
	allocReg := func() int {
		for r := range poolSize {
			if (freeMask & (1 << uint(r))) != 0 {
				freeMask &^= 1 << uint(r)
				return r
			}
		}
		return -1
	}
	if pinConsts {
		for i, nd := range nodes {
			if lastUse[i] >= 0 && (nd.Op == OpConstI64 || nd.Op == OpParamI64) {
				r := allocReg()
				if r < 0 {
					return nil, nil, nil, false
				}
				nodeReg[i] = r
				pinned[i] = true
				lastUse[i] = sinkUse + 1
			}
		}
	}
	freeDead := func(i int) {
		nd := nodes[i]
		tryFree := func(u int32) {
			if u >= 0 && int(u) < i && !pinned[u] && lastUse[u] == i && nodeReg[u] >= 0 {
				freeMask |= 1 << uint(nodeReg[u])
			}
		}
		switch nd.Op {
		case OpColRef, OpConstI64, OpParamI64:
		case OpNeg, OpNot, OpIsNull, OpIsNotNull, OpInBitset64, OpDivConst, OpModConst:
			tryFree(nd.A)
		case OpShl:
			tryFree(nd.A)
		case OpSelect:
			tryFree(nd.A)
			tryFree(nd.B)
			tryFree(nd.C)
		default:
			tryFree(nd.A)
			tryFree(nd.B)
		}
	}
	for i := range n {
		if lastUse[i] < 0 || pinned[i] {
			continue
		}
		// All NOT-NULL AVX2 node ops read sources before writing dst, so dead inputs may be reused.
		freeDead(i)
		r := allocReg()
		if r < 0 {
			return nil, nil, nil, false
		}
		nodeReg[i] = r
	}
	return nodeReg, pinned, lastUse, true
}

func (vp *VerifiedProgram) avx2SinkRefs() []int {
	p := &vp.Program
	var refs []int
	if p.FilterNode >= 0 {
		refs = append(refs, p.FilterNode)
	}
	if p.Sink == SinkSumI64 || p.Sink == SinkMinMaxSumCount || p.Sink == SinkProjectI64 {
		refs = append(refs, p.ValueNode)
	}
	return refs
}

func (vp *VerifiedProgram) amd64AVX2Plan() (nodeReg []int, pinned []bool, lastUse []int, poolSize int, yScr, yTmp1, yTmp2 uint8, reason string) {
	if vp == nil {
		return nil, nil, nil, 0, 0, 0, 0, "AMD64 AVX2: nil program"
	}
	p := &vp.Program
	for _, n := range p.Nodes {
		if r := avx2IntOpRejectReason(p.Nodes, n); r != "" {
			return nil, nil, nil, 0, 0, 0, 0, "AMD64 AVX2: " + r
		}
	}
	extra := avx2NeedsExtraScratch(p.Nodes)
	// Full 16-YMM register file (YMM0..YMM15; callee-saved regs preserved by callJITCode).
	switch p.Sink {
	case SinkCount, SinkFilterBitmask, SinkFilterIndices, SinkProjectI64:
		yScr = 13
		poolSize = 13 // YMM0..YMM12
		if extra >= 1 {
			yTmp1 = 12
			poolSize = 12
		}
		if extra >= 2 {
			yTmp2 = 11
			poolSize = 11
		}
	case SinkSumI64:
		yScr = 13
		poolSize = 13 // YMM0..YMM12 (YMM14=vSum, YMM15=vCnt)
		if extra >= 1 {
			yTmp1 = 12
			poolSize = 12
		}
		if extra >= 2 {
			yTmp2 = 11
			poolSize = 11
		}
	case SinkMinMaxSumCount:
		yScr = 15
		poolSize = 12 // YMM0..YMM11 (YMM12=vMin, YMM13=vMax, YMM14=vSum, YMM15=yScr)
		if extra >= 1 {
			yTmp1 = 11
			poolSize = 11
		}
		if extra >= 2 {
			yTmp2 = 10
			poolSize = 10
		}
	default:
		sm, _ := LookupSinkMeta(p.Sink)
		return nil, nil, nil, 0, 0, 0, 0, fmt.Sprintf("AMD64 AVX2: unsupported sink %s", sm.Name)
	}
	refs := vp.avx2SinkRefs()
	if nodeReg, pinned, lastUse, ok := allocAVX2ValRegs(p, poolSize, refs, true); ok {
		return nodeReg, pinned, lastUse, poolSize, yScr, yTmp1, yTmp2, ""
	}
	if nodeReg, pinned, lastUse, ok := allocAVX2ValRegs(p, poolSize, refs, false); ok {
		return nodeReg, pinned, lastUse, poolSize, yScr, yTmp1, yTmp2, ""
	}
	return nil, nil, nil, 0, 0, 0, 0, fmt.Sprintf("AMD64 AVX2: live values exceed %d-YMM register budget for sink", poolSize)
}

func (vp *VerifiedProgram) amd64AVX2RejectReason() string {
	_, _, _, _, _, _, _, reason := vp.amd64AVX2Plan()
	return reason
}

// EligibleForAMD64AVX2 reports whether vp can execute on the 4-wide AVX2
// YMM0..YMM15 zero-spill fast path.
func (vp *VerifiedProgram) EligibleForAMD64AVX2() bool {
	return vp.amd64AVX2RejectReason() == ""
}

// emitAVX2IntNodes emits a subset of nodes (in slice order) for the 4 rows starting at rIdx.
func (a *x64Asm) emitAVX2IntNodes(nodes []Node, idxs []int, nodeReg []int, pinned []bool, lastUse []int, colReg *[MaxCols]int8, rIdx, yScr, yTmp1, yTmp2 uint8, constYMM map[int64]uint8, ivs *[MaxOps]ivRange, hasIv *[MaxOps]bool) {
	for _, i := range idxs {
		if lastUse[i] < 0 {
			continue
		}
		n := nodes[i]
		yd := uint8(nodeReg[i])
		switch n.Op {
		case OpColRef:
			if r := colReg[n.Col]; r >= 0 {
				a.vmovdquLoadSIB(yd, uint8(r), rIdx)
			} else {
				a.loadDisp32(x64R9, x64RDI, offCols+uint32(n.Col)*8)
				a.vmovdquLoadSIB(yd, x64R9, rIdx)
			}
		case OpConstI64:
			if !pinned[i] {
				a.movImm64(x64RCX, n.Imm)
				a.vmovqFromGPR(yd, x64RCX)
				a.vpbroadcastq(yd, yd)
			}
		case OpParamI64:
			if !pinned[i] {
				a.loadDisp32(x64RCX, x64RDI, uint32(offParams+int(n.Imm)*8))
				a.vmovqFromGPR(yd, x64RCX)
				a.vpbroadcastq(yd, yd)
			}
		case OpNeg:
			a.vpxor(yScr, yScr, yScr)
			a.vpsubq(yd, yScr, uint8(nodeReg[n.A]))
		case OpCoalesce:
			ya := uint8(nodeReg[n.A])
			if yd != ya {
				a.vpor(yd, ya, ya)
			}
		case OpAdd:
			a.vpaddq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpSub:
			a.vpsubq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpMul:
			if ivs != nil && hasIv != nil {
				switch classifyMulInterval(ivs, hasIv, n.A, n.B) {
				case mulUnsigned32:
					a.vpmuludq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
					continue
				case mulSigned32:
					a.vpmuldq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
					continue
				}
			}
			a.emitAVX2Mul(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]), yScr, yTmp1)
		case OpInBitset64:
			a.emitAVX2InBitset64Const(yd, uint8(nodeReg[n.A]), yScr, yTmp1, n.Imm, n.Mask, constYMM)
		case OpDivConst, OpModConst:
			if n.Op == OpDivConst && ivs != nil && hasIv != nil && n.A >= 0 && hasIv[n.A] && fitsUnsigned32(ivs[n.A]) && n.Imm > 1 && n.Imm <= math.MaxUint32 {
				if md, ok := computeMagicDiv32U(uint32(n.Imm)); ok {
					ya := uint8(nodeReg[n.A])
					if md.pow2 {
						a.vpsrlqImm(yd, ya, uint8(md.shift))
						continue
					}
					rM := a.constYMMOrLoad(yScr, int64(md.mult), constYMM)
					if !md.add {
						a.vpmuludq(yd, ya, rM)
						a.vpsrlqImm(yd, yd, uint8(32+md.shift))
					} else {
						a.vpmuludq(yTmp2, ya, rM)
						a.vpsrlqImm(yTmp2, yTmp2, 32)
						a.vpsubq(yTmp1, ya, yTmp2)
						a.vpsrlqImm(yTmp1, yTmp1, 1)
						a.vpaddq(yTmp2, yTmp2, yTmp1)
						a.vpsrlqImm(yd, yTmp2, uint8(md.shift-1))
					}
					continue
				}
			}
			a.emitAVX2DivModConstHoisted(yd, uint8(nodeReg[n.A]), yScr, yTmp1, yTmp2, n.Imm, n.Op == OpModConst, constYMM)
		case OpBitAnd, OpAnd:
			a.vpand(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpBitOr, OpOr:
			a.vpor(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpBitXor:
			a.vpxor(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpShl:
			a.vpsllqImm(yd, uint8(nodeReg[n.A]), uint8(nodes[n.B].Imm)&63)
		case OpNot:
			a.vpcmpeqq(yScr, yScr, yScr)
			a.vpxor(yd, uint8(nodeReg[n.A]), yScr)
		case OpEq:
			a.vpcmpeqq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpNe, OpIsDistinctFrom:
			a.vpcmpeqq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
			a.vpcmpeqq(yScr, yScr, yScr)
			a.vpxor(yd, yd, yScr)
		case OpGt:
			a.vpcmpgtq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
		case OpLt:
			a.vpcmpgtq(yd, uint8(nodeReg[n.B]), uint8(nodeReg[n.A]))
		case OpLe:
			a.vpcmpgtq(yd, uint8(nodeReg[n.A]), uint8(nodeReg[n.B]))
			a.vpcmpeqq(yScr, yScr, yScr)
			a.vpxor(yd, yd, yScr)
		case OpGe:
			a.vpcmpgtq(yd, uint8(nodeReg[n.B]), uint8(nodeReg[n.A]))
			a.vpcmpeqq(yScr, yScr, yScr)
			a.vpxor(yd, yd, yScr)
		case OpSelect:
			// VPBLENDVB yd, yn(C=false), ym(B=true), mask(A)
			a.vpblendvb(yd, uint8(nodeReg[n.C]), uint8(nodeReg[n.B]), uint8(nodeReg[n.A]))
		}
	}
}

// emitAVX2IntBody emits the 4-wide vector DAG body for the 4 rows starting at rIdx.
func (a *x64Asm) emitAVX2IntBody(nodes []Node, nodeReg []int, pinned []bool, lastUse []int, colReg *[MaxCols]int8, rIdx, yScr, yTmp1, yTmp2 uint8, constYMM map[int64]uint8, ivs *[MaxOps]ivRange, hasIv *[MaxOps]bool) {
	idxs := make([]int, len(nodes))
	for i := range nodes {
		idxs[i] = i
	}
	a.emitAVX2IntNodes(nodes, idxs, nodeReg, pinned, lastUse, colReg, rIdx, yScr, yTmp1, yTmp2, constYMM, ivs, hasIv)
}

// EmitAMD64AVX2 compiles an eligible NOT-NULL VerifiedProgram into a verified
// 4-wide 64-bit AVX2 loop (with 2× unrolled 8-row main loop when spare YMMs allow
// for SinkCount/SinkSumI64, hoisted bitset/divmod constants, forward 4-row cleanup,
// 1-row scalar tail, and mandatory VZEROUPPER before RET).
func (vp *VerifiedProgram) EmitAMD64AVX2() ([]byte, error) {
	nodeReg, pinned, lastUse, poolSize, yScr, yTmp1, yTmp2, reason := vp.amd64AVX2Plan()
	if reason != "" {
		return nil, fmt.Errorf("%w: %s", ErrUnsupported, reason)
	}
	p := &vp.Program
	nodes := p.Nodes
	ivs, hasIv := computeNodeIntervals(p)
	var a x64Asm

	const (
		rCnt uint8 = x64RAX
		rSum uint8 = x64R10
		yMin uint8 = 12
		yMax uint8 = 13
		ySum uint8 = 14
	)
	isMinMax := p.Sink == SinkMinMaxSumCount
	yCnt := uint8(15)

	// Identify spare YMMs in [0..poolSize-1] for 2× unroll accumulators and hoisted constants.
	var usedYMM uint16
	for i, r := range nodeReg {
		if lastUse[i] >= 0 && r >= 0 {
			usedYMM |= 1 << uint(r)
		}
	}
	takeSpareYMM := func() (uint8, bool) {
		for r := poolSize - 1; r >= 0; r-- {
			if (usedYMM & (1 << uint(r))) == 0 {
				usedYMM |= 1 << uint(r)
				return uint8(r), true
			}
		}
		return 0, false
	}
	freeYMMCount := 0
	for r := range poolSize {
		if (usedYMM & (1 << uint(r))) == 0 {
			freeYMMCount++
		}
	}
	unroll2 := false
	var yCnt2, ySum2 uint8
	if p.Sink == SinkCount && freeYMMCount >= 1 {
		yCnt2, _ = takeSpareYMM()
		unroll2 = true
	} else if p.Sink == SinkSumI64 && freeYMMCount >= 2 {
		yCnt2, _ = takeSpareYMM()
		ySum2, _ = takeSpareYMM()
		unroll2 = true
	}

	// Hoist OpInBitset64 and OpDivConst/OpModConst constants into remaining spare YMMs.
	constYMM := make(map[int64]uint8)
	hoistConst := func(v int64) {
		if _, exists := constYMM[v]; exists {
			return
		}
		if r, ok := takeSpareYMM(); ok {
			constYMM[v] = r
		}
	}
	for i, n := range nodes {
		if lastUse[i] < 0 {
			continue
		}
		switch n.Op {
		case OpInBitset64:
			hoistConst(n.Imm)
			hoistConst(int64(n.Mask))
			hoistConst(1)
		case OpDivConst, OpModConst:
			d := n.Imm
			if d == 0 || d == 1 || d == -1 {
				continue
			}
			if d == math.MinInt64 {
				hoistConst(math.MinInt64)
				if n.Op == OpDivConst {
					hoistConst(1)
				}
				continue
			}
			md := ComputeMagicDiv64(d)
			hoistConst(int64(uint64(uint32(md.Magic))))
			hoistConst(int64(uint64(md.Magic) >> 32))
			hoistConst(md.Magic)
			if md.Shift > 0 {
				hoistConst(int64(^uint64(0) << (64 - md.Shift)))
			}
			if n.Op == OpModConst {
				hoistConst(int64(uint64(uint32(d))))
				hoistConst(int64(uint64(d) >> 32))
			}
		}
	}

	// Hoist up to 3 active column base pointers into callee-saved RBX, R12, R15 (all SIB-safe).
	var colReg [MaxCols]int8
	for c := range colReg {
		colReg[c] = -1
	}
	basePool := [...]uint8{x64RBX, x64R12, x64R15}
	baseUsed := 0
	for i, n := range nodes {
		if lastUse[i] >= 0 && n.Op == OpColRef && colReg[n.Col] < 0 && baseUsed < len(basePool) {
			colReg[n.Col] = int8(basePool[baseUsed])
			baseUsed++
		}
	}
	hoistOutPtr := p.Sink == SinkFilterIndices || p.Sink == SinkProjectI64
	outPtrReg := uint8(x64R11)
	if hoistOutPtr && baseUsed < len(basePool) {
		outPtrReg = basePool[baseUsed]
		baseUsed++
	} else if hoistOutPtr {
		hoistOutPtr = false
	}

	a.loadDisp32(x64R8, x64RDI, offRowCount)
	a.testRR(x64R8, x64R8)
	earlyRet := a.jccRel32(x64CondE)

	a.loadDisp32(rCnt, x64RDI, offOutCount)
	if p.Sink == SinkSumI64 || isMinMax {
		a.loadDisp32(rSum, x64RDI, offOutSum)
	}
	a.xorRR(x64RSI, x64RSI) // rowIdx = 0
	if !isMinMax {
		a.vpxor(yCnt, yCnt, yCnt)
		if unroll2 {
			a.vpxor(yCnt2, yCnt2, yCnt2)
		}
	}
	if p.Sink == SinkSumI64 || isMinMax {
		a.vpxor(ySum, ySum, ySum)
		if unroll2 && p.Sink == SinkSumI64 {
			a.vpxor(ySum2, ySum2, ySum2)
		}
	}

	// Skip vector path when RowCount < 4.
	a.movImm64(x64R9, 4)
	a.cmpRR(x64R8, x64R9)
	skipVec := a.jccRel32(x64CondL)

	// Hoist column base pointers outside vector loops.
	for c := range p.NumCols {
		if colReg[c] >= 0 {
			a.loadDisp32(uint8(colReg[c]), x64RDI, offCols+uint32(c)*8)
		}
	}
	if hoistOutPtr {
		if p.Sink == SinkProjectI64 {
			a.loadDisp32(outPtrReg, x64RDI, offOutI64Ptr)
		} else {
			a.loadDisp32(outPtrReg, x64RDI, offOutIndices)
		}
	}
	if isMinMax {
		a.movImm64(x64RCX, math.MaxInt64)
		a.vmovqFromGPR(yMin, x64RCX)
		a.vpbroadcastq(yMin, yMin)
		a.movImm64(x64RCX, math.MinInt64)
		a.vmovqFromGPR(yMax, x64RCX)
		a.vpbroadcastq(yMax, yMax)
	}

	// Pre-broadcast pinned OpConstI64 and OpParamI64 nodes into their permanent YMM slots.
	for i, n := range nodes {
		if !pinned[i] {
			continue
		}
		yd := uint8(nodeReg[i])
		if n.Op == OpConstI64 {
			a.movImm64(x64RCX, n.Imm)
			a.vmovqFromGPR(yd, x64RCX)
			a.vpbroadcastq(yd, yd)
		} else if n.Op == OpParamI64 {
			a.loadDisp32(x64RCX, x64RDI, uint32(offParams+int(n.Imm)*8))
			a.vmovqFromGPR(yd, x64RCX)
			a.vpbroadcastq(yd, yd)
		}
	}
	// Pre-broadcast hoisted OpInBitset64 / OpDivConst / OpModConst constants in deterministic order.
	if len(constYMM) > 0 {
		type kv struct {
			v int64
			r uint8
		}
		var list []kv
		for v, r := range constYMM {
			list = append(list, kv{v: v, r: r})
		}
		for i := 1; i < len(list); i++ {
			for j := i; j > 0 && list[j].r < list[j-1].r; j-- {
				list[j], list[j-1] = list[j-1], list[j]
			}
		}
		for _, c := range list {
			a.loadImmYMM(c.r, c.v)
		}
	}

	// Wave 4: Branchless SinkFilterIndices compress-store plan (VPSHUFB + compressLUT16 + VMOVDQU).
	useCompressFI := false
	var yRowIdx, yFour uint8
	hoistLUTPtr := false
	lutPtrReg := uint8(x64R9)
	if p.Sink == SinkFilterIndices && p.FilterNode >= 0 && freeYMMCount >= 2 {
		yRowIdx, _ = takeSpareYMM()
		yFour, _ = takeSpareYMM()
		useCompressFI = true
		if baseUsed < len(basePool) {
			lutPtrReg = basePool[baseUsed]
			baseUsed++
			hoistLUTPtr = true
		}
	}
	if hoistLUTPtr {
		a.loadDisp32(lutPtrReg, x64RDI, offCompressLUTPtr)
	}
	if useCompressFI {
		a.loadDisp32(x64R9, x64RDI, offSpill)
		a.loadDisp32(x64RCX, x64RDI, offRowBase)
		a.movRR(x64RDX, x64RCX)
		a.addImm8(x64RDX, 1)
		a.shlImm(x64RDX, 32)
		a.shlImm(x64RCX, 32)
		a.shrImm(x64RCX, 32)
		a.orRR(x64RCX, x64RDX)
		a.storeDisp32(x64R9, x64RCX, 0)
		a.loadDisp32(x64RCX, x64RDI, offRowBase)
		a.addImm8(x64RCX, 2)
		a.movRR(x64RDX, x64RCX)
		a.addImm8(x64RDX, 1)
		a.shlImm(x64RDX, 32)
		a.shlImm(x64RCX, 32)
		a.shrImm(x64RCX, 32)
		a.orRR(x64RCX, x64RDX)
		a.storeDisp32(x64R9, x64RCX, 8)
		a.xorRR(x64RDX, x64RDX)
		a.vmovdquLoad128SIB1(yRowIdx, x64R9, x64RDX)
		a.movImm64(x64RCX, int64((uint64(4)<<32)|4))
		a.storeDisp32(x64R9, x64RCX, 0)
		a.storeDisp32(x64R9, x64RCX, 8)
		a.vmovdquLoad128SIB1(yFour, x64R9, x64RDX)
	}

	predNodes, payloadNodes, _, useLateMat := splitSIMDPredicatePhases(p)
	if useLateMat {
		var predLiveMask uint16
		predSet := make(map[int]bool, len(predNodes))
		for _, pi := range predNodes {
			predSet[pi] = true
		}
		if p.FilterNode >= 0 && nodeReg[p.FilterNode] >= 0 {
			predLiveMask |= 1 << uint(nodeReg[p.FilterNode])
		}
		for _, qi := range payloadNodes {
			nd := nodes[qi]
			for _, u := range [3]int32{nd.A, nd.B, nd.C} {
				if u >= 0 && predSet[int(u)] && nodeReg[u] >= 0 {
					predLiveMask |= 1 << uint(nodeReg[u])
				}
			}
		}
		for _, qi := range payloadNodes {
			if lastUse[qi] >= 0 && nodeReg[qi] >= 0 && (predLiveMask&(1<<uint(nodeReg[qi]))) != 0 {
				useLateMat = false
				break
			}
		}
		// Also reject if any later predNode clobbers a predNode needed by payloadNodes (when payload < pred in DAG order).
		for _, qi := range payloadNodes {
			nd := nodes[qi]
			for _, u := range [3]int32{nd.A, nd.B, nd.C} {
				if u >= 0 && predSet[int(u)] && nodeReg[u] >= 0 {
					for _, pi := range predNodes {
						if pi > int(u) && lastUse[pi] >= 0 && nodeReg[pi] == nodeReg[u] {
							useLateMat = false
							break
						}
					}
				}
			}
		}
	}

	emitSinkCountSum := func(accCnt, accSum uint8) {
		if p.FilterNode >= 0 {
			yf := uint8(nodeReg[p.FilterNode])
			// True lanes hold -1, so subtracting adds +1 per matching row.
			a.vpsubq(accCnt, accCnt, yf)
			if p.Sink == SinkSumI64 {
				a.vpand(yScr, yf, uint8(nodeReg[p.ValueNode]))
				a.vpaddq(accSum, accSum, yScr)
			}
		} else {
			a.addImm8(rCnt, 4)
			if p.Sink == SinkSumI64 {
				a.vpaddq(accSum, accSum, uint8(nodeReg[p.ValueNode]))
			}
		}
	}

	emitCountSumBlock := func(rIdx, accCnt, accSum uint8) {
		if useLateMat {
			a.emitAVX2IntNodes(nodes, predNodes, nodeReg, pinned, lastUse, &colReg, rIdx, yScr, yTmp1, yTmp2, constYMM, &ivs, &hasIv)
			yf := uint8(nodeReg[p.FilterNode])
			a.vptest(yf, yf)
			skipPayload := a.jccRel32(x64CondE)
			a.emitAVX2IntNodes(nodes, payloadNodes, nodeReg, pinned, lastUse, &colReg, rIdx, yScr, yTmp1, yTmp2, constYMM, &ivs, &hasIv)
			emitSinkCountSum(accCnt, accSum)
			a.patchRel32(skipPayload, len(a.b))
			return
		}
		a.emitAVX2IntBody(nodes, nodeReg, pinned, lastUse, &colReg, rIdx, yScr, yTmp1, yTmp2, constYMM, &ivs, &hasIv)
		emitSinkCountSum(accCnt, accSum)
	}

	if unroll2 {
		// 2× unrolled 8-row main loop with dual accumulators; backCount stays <= 2.
		a.movImm64(x64R9, 8)
		a.cmpRR(x64R8, x64R9)
		skipVec8 := a.jccRel32(x64CondL)
		vec8Head := len(a.b)
		emitCountSumBlock(x64RSI, yCnt, ySum)
		a.movRR(x64R11, x64RSI)
		a.addImm8(x64R11, 4)
		emitCountSumBlock(x64R11, yCnt2, ySum2)
		// Verified 8-row loop advance: ADD RSI, 8; MOV R9, RSI; ADD R9, 7; CMP R9, R8; JL vec8Head
		a.addImm8(x64RSI, 8)
		a.movRR(x64R9, x64RSI)
		a.addImm8(x64R9, 7)
		a.cmpRR(x64R9, x64R8)
		backVec8 := a.jccRel32(x64CondL)
		a.patchRel32(backVec8, vec8Head)
		a.patchRel32(skipVec8, len(a.b))
		// Fold dual accumulators before optional single 4-row cleanup.
		a.vpaddq(yCnt, yCnt, yCnt2)
		if p.Sink == SinkSumI64 {
			a.vpaddq(ySum, ySum, ySum2)
		}
		// Optional forward 4-row cleanup block (at most one 4-row group left).
		a.movRR(x64R9, x64RSI)
		a.addImm8(x64R9, 3)
		a.cmpRR(x64R9, x64R8)
		skipCleanup4 := a.jccRel32(x64CondGE)
		emitCountSumBlock(x64RSI, yCnt, ySum)
		a.addImm8(x64RSI, 4)
		a.patchRel32(skipCleanup4, len(a.b))
	} else {
		vecHead := len(a.b)
		skipLateMM := -1
		if useLateMat && isMinMax {
			a.emitAVX2IntNodes(nodes, predNodes, nodeReg, pinned, lastUse, &colReg, x64RSI, yScr, yTmp1, yTmp2, constYMM, &ivs, &hasIv)
			yf := uint8(nodeReg[p.FilterNode])
			a.vptest(yf, yf)
			skipLateMM = a.jccRel32(x64CondE)
			a.emitAVX2IntNodes(nodes, payloadNodes, nodeReg, pinned, lastUse, &colReg, x64RSI, yScr, yTmp1, yTmp2, constYMM, &ivs, &hasIv)
		} else {
			a.emitAVX2IntBody(nodes, nodeReg, pinned, lastUse, &colReg, x64RSI, yScr, yTmp1, yTmp2, constYMM, &ivs, &hasIv)
		}

		switch p.Sink {
		case SinkCount, SinkSumI64:
			emitSinkCountSum(yCnt, ySum)

		case SinkMinMaxSumCount:
			yv := uint8(nodeReg[p.ValueNode])
			if p.FilterNode >= 0 {
				yf := uint8(nodeReg[p.FilterNode])
				// Signed min: if (match && val < vMin) vMin = val
				a.vpcmpgtq(yScr, yMin, yv)
				a.vpand(yScr, yScr, yf)
				a.vpblendvb(yMin, yMin, yv, yScr)
				// Signed max: if (match && val > vMax) vMax = val
				a.vpcmpgtq(yScr, yv, yMax)
				a.vpand(yScr, yScr, yf)
				a.vpblendvb(yMax, yMax, yv, yScr)
				// Masked sum
				a.vpand(yScr, yf, yv)
				a.vpaddq(ySum, ySum, yScr)
				// Count via VMOVMSKPD + hardware POPCNT.
				a.vmovmskpd(x64RDX, yf)
				a.popcnt(x64R11, x64RDX)
				a.addRR(rCnt, x64R11)
			} else {
				a.vpcmpgtq(yScr, yMin, yv)
				a.vpblendvb(yMin, yMin, yv, yScr)
				a.vpcmpgtq(yScr, yv, yMax)
				a.vpblendvb(yMax, yMax, yv, yScr)
				a.vpaddq(ySum, ySum, yv)
				a.addImm8(rCnt, 4)
			}
			if skipLateMM >= 0 {
				a.patchRel32(skipLateMM, len(a.b))
			}

		case SinkFilterBitmask:
			if p.FilterNode >= 0 {
				yf := uint8(nodeReg[p.FilterNode])
				a.vpsubq(yCnt, yCnt, yf)
				a.vmovmskpd(x64RDX, yf)
				a.testRR(x64RDX, x64RDX)
				skipBM := a.jccRel32(x64CondE)
				a.movRR(x64RCX, x64RSI)
				a.shlCL(x64RDX)
				a.movRR(x64RCX, x64RSI)
				a.shrImm(x64RCX, 6)
				a.loadDisp32(x64R9, x64RDI, offOutBitmaskPtr)
				a.loadIdx8(x64R11, x64R9, x64RCX)
				a.orRR(x64R11, x64RDX)
				a.storeIdx8(x64R9, x64RCX, x64R11)
				a.patchRel32(skipBM, len(a.b))
			} else {
				a.addImm8(rCnt, 4)
				a.movImm64(x64RDX, 0xF)
				a.movRR(x64RCX, x64RSI)
				a.shlCL(x64RDX)
				a.movRR(x64RCX, x64RSI)
				a.shrImm(x64RCX, 6)
				a.loadDisp32(x64R9, x64RDI, offOutBitmaskPtr)
				a.loadIdx8(x64R11, x64R9, x64RCX)
				a.orRR(x64R11, x64RDX)
				a.storeIdx8(x64R9, x64RCX, x64R11)
			}

		case SinkProjectI64:
			yv := uint8(nodeReg[p.ValueNode])
			if hoistOutPtr {
				a.vmovdquStoreSIB(outPtrReg, x64RSI, yv)
			} else {
				a.loadDisp32(x64R9, x64RDI, offOutI64Ptr)
				a.vmovdquStoreSIB(x64R9, x64RSI, yv)
			}
			a.addImm8(rCnt, 4)

		case SinkFilterIndices:
			if p.FilterNode >= 0 && useCompressFI {
				yf := uint8(nodeReg[p.FilterNode])
				a.vmovmskpd(x64RDX, yf)
				a.testRR(x64RDX, x64RDX)
				skipEmit := a.jccRel32(x64CondE)
				a.popcnt(x64R11, x64RDX)
				a.shlImm(x64RDX, 4)
				lReg := lutPtrReg
				if !hoistLUTPtr {
					a.loadDisp32(x64R9, x64RDI, offCompressLUTPtr)
					lReg = x64R9
				}
				a.vmovdquLoad128SIB1(yScr, lReg, x64RDX)
				a.vpshufb128(yScr, yRowIdx, yScr)
				outR := uint8(x64R9)
				if hoistOutPtr {
					outR = outPtrReg
				} else {
					a.loadDisp32(x64R9, x64RDI, offOutIndices)
				}
				a.vmovdquStore128SIB4(outR, rCnt, yScr)
				a.addRR(rCnt, x64R11)
				a.patchRel32(skipEmit, len(a.b))
				a.vpaddd128(yRowIdx, yRowIdx, yFour)
			} else if p.FilterNode >= 0 {
				yf := uint8(nodeReg[p.FilterNode])
				a.vmovmskpd(x64RDX, yf)
				a.testRR(x64RDX, x64RDX)
				skipEmit := a.jccRel32(x64CondE)
				outR := uint8(x64R9)
				if hoistOutPtr {
					outR = outPtrReg
				} else {
					a.loadDisp32(x64R9, x64RDI, offOutIndices)
				}
				a.loadDisp32(x64RCX, x64RDI, offRowBase)
				a.addRR(x64RCX, x64RSI)
				for lane := range 4 {
					a.storeWIdx4(outR, rCnt, x64RCX)
					a.movImm64(x64R11, 1)
					a.andRR(x64R11, x64RDX)
					a.addRR(rCnt, x64R11)
					if lane < 3 {
						a.shrImm(x64RDX, 1)
						a.addImm1(x64RCX)
					}
				}
				a.patchRel32(skipEmit, len(a.b))
			} else {
				outR := uint8(x64R9)
				if hoistOutPtr {
					outR = outPtrReg
				} else {
					a.loadDisp32(x64R9, x64RDI, offOutIndices)
				}
				a.loadDisp32(x64RCX, x64RDI, offRowBase)
				a.addRR(x64RCX, x64RSI)
				for lane := range 4 {
					a.storeWIdx4(outR, rCnt, x64RCX)
					a.addImm1(rCnt)
					if lane < 3 {
						a.addImm1(x64RCX)
					}
				}
			}
		}

		// Verified 4-row loop advance: ADD RSI, 4; MOV R9, RSI; ADD R9, 3; CMP R9, R8; JL vecHead
		a.addImm8(x64RSI, 4)
		a.movRR(x64R9, x64RSI)
		a.addImm8(x64R9, 3)
		a.cmpRR(x64R9, x64R8)
		backVec := a.jccRel32(x64CondL)
		a.patchRel32(backVec, vecHead)
	}

	// Horizontal reduce 4x64-bit lanes of yCnt / ySum using yScr.
	reduceYMM := func(srcY, dstGPR uint8) {
		a.vextracti128(yScr, srcY, 1)
		a.vpaddq(srcY, srcY, yScr)
		a.vpunpckhqdq128(yScr, srcY, srcY)
		a.vpaddq(srcY, srcY, yScr)
		a.vmovqToGPR(x64RCX, srcY)
		a.addRR(dstGPR, x64RCX)
	}
	if !isMinMax && (p.Sink == SinkCount || p.Sink == SinkSumI64 || p.Sink == SinkFilterBitmask) {
		reduceYMM(yCnt, rCnt)
	}
	if p.Sink == SinkSumI64 || isMinMax {
		reduceYMM(ySum, rSum)
	}
	if isMinMax {
		// Merge vector min/max only if at least one row matched in the vector loop.
		a.loadDisp32(x64RCX, x64RDI, offOutCount)
		a.cmpRR(rCnt, x64RCX)
		noVecMatch := a.jccRel32(x64CondE)

		reduceMinMax4 := func(srcY, dst, tmp uint8, isMax bool) {
			cond := x64CondL
			if isMax {
				cond = x64CondG
			}
			a.vmovqToGPR(dst, srcY)
			a.vpunpckhqdq128(yScr, srcY, srcY)
			a.vmovqToGPR(tmp, yScr)
			a.cmpRR(tmp, dst)
			a.cmovCC(cond, dst, tmp)
			a.vextracti128(yScr, srcY, 1)
			a.vmovqToGPR(tmp, yScr)
			a.cmpRR(tmp, dst)
			a.cmovCC(cond, dst, tmp)
			a.vpunpckhqdq128(yScr, yScr, yScr)
			a.vmovqToGPR(tmp, yScr)
			a.cmpRR(tmp, dst)
			a.cmovCC(cond, dst, tmp)
		}
		reduceMinMax4(yMin, x64R11, x64RCX, false)
		reduceMinMax4(yMax, x64RDX, x64RCX, true)

		a.loadDisp32(x64RCX, x64RDI, offHasMin)
		a.testRR(x64RCX, x64RCX)
		hasInit := a.jccRel32(x64CondNE)
		a.storeDisp32(x64RDI, x64R11, offOutMin)
		a.storeDisp32(x64RDI, x64RDX, offOutMax)
		a.movImm64(x64RCX, 1)
		a.storeDisp32(x64RDI, x64RCX, offHasMin)
		doneMM := a.jmpRel32()
		a.patchRel32(hasInit, len(a.b))
		a.loadDisp32(x64RCX, x64RDI, offOutMin)
		a.cmpRR(x64R11, x64RCX)
		a.cmovCC(x64CondL, x64RCX, x64R11)
		a.storeDisp32(x64RDI, x64RCX, offOutMin)
		a.loadDisp32(x64RCX, x64RDI, offOutMax)
		a.cmpRR(x64RDX, x64RCX)
		a.cmovCC(x64CondG, x64RCX, x64RDX)
		a.storeDisp32(x64RDI, x64RCX, offOutMax)
		a.patchRel32(doneMM, len(a.b))
		a.patchRel32(noVecMatch, len(a.b))
	}
	a.patchRel32(skipVec, len(a.b))

	// 1-row scalar tail loop for RowCount % 4 != 0.
	a.cmpRR(x64RSI, x64R8)
	skipTail := a.jccRel32(x64CondGE)
	hasTailDivMod := false
	for _, n := range nodes {
		if n.Op == OpDivConst || n.Op == OpModConst {
			hasTailDivMod = true
			break
		}
	}
	// Hoist spill base into R9 for node temps.
	a.loadDisp32(x64R9, x64RDI, offSpill)
	tailHead := len(a.b)
	if hasTailDivMod {
		// emitMagicDivMod clobbers RAX (rCnt) and R9 (spill base); spill rCnt per iteration.
		a.storeDisp32(x64RDI, rCnt, offOutCount)
	}
	for i, n := range nodes {
		off := uint32(i) * 8
		switch n.Op {
		case OpColRef:
			a.loadDisp32(x64RDX, x64RDI, offCols+uint32(n.Col)*8)
			a.movRR(x64R11, x64R9)
			a.movRR(x64R9, x64RDX)
			a.loadIdx8(x64RCX, x64R9, x64RSI)
			a.movRR(x64R9, x64R11)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpConstI64:
			a.movImm64(x64RCX, n.Imm)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpParamI64:
			a.loadDisp32(x64RCX, x64RDI, uint32(offParams+int(n.Imm)*8))
			a.storeDisp32(x64R9, x64RCX, off)
		case OpNeg:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.negR(x64RCX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpCoalesce:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpAdd:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.addRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpSub:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.subRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpMul:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.imulRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpInBitset64:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.movImm64(x64RDX, n.Imm)
			a.subRR(x64RCX, x64RDX)
			a.movImm64(x64RDX, int64(n.Mask))
			a.shrCL(x64RDX)
			a.movImm64(x64R11, 1)
			a.andRR(x64RDX, x64R11)
			a.movImm64(x64R11, 64)
			a.cmpRR(x64RCX, x64R11)
			a.movImm64(x64RCX, 0)
			a.cmovCC(x64CondAE, x64RDX, x64RCX)
			a.negR(x64RDX) // -1 / 0 mask convention
			a.storeDisp32(x64R9, x64RDX, off)
		case OpDivConst, OpModConst:
			a.loadDisp32(x64RAX, x64R9, uint32(n.A)*8)
			a.emitMagicDivMod(x64RAX, n.Imm, n.Op == OpModConst)
			a.loadDisp32(x64R9, x64RDI, offSpill)
			a.storeDisp32(x64R9, x64RAX, off)
		case OpBitAnd, OpAnd:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.andRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpBitOr, OpOr:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.orRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpBitXor:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.xorRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpShl:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.shlImm(x64RCX, uint8(nodes[n.B].Imm)&63)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpNot:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.movImm64(x64RDX, -1)
			a.xorRR(x64RCX, x64RDX)
			a.storeDisp32(x64R9, x64RCX, off)
		case OpEq, OpNe, OpLt, OpLe, OpGt, OpGe, OpIsDistinctFrom:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.cmpRR(x64RCX, x64RDX)
			cond := x64CondE
			switch n.Op {
			case OpNe, OpIsDistinctFrom:
				cond = x64CondNE
			case OpLt:
				cond = x64CondL
			case OpLe:
				cond = x64CondLE
			case OpGt:
				cond = x64CondG
			case OpGe:
				cond = x64CondGE
			}
			a.setCC(cond, x64RCX)
			a.negR(x64RCX) // -1 / 0 mask convention
			a.storeDisp32(x64R9, x64RCX, off)
		case OpSelect:
			a.loadDisp32(x64RCX, x64R9, uint32(n.A)*8)
			a.loadDisp32(x64RDX, x64R9, uint32(n.B)*8)
			a.loadDisp32(x64R11, x64R9, uint32(n.C)*8)
			a.testRR(x64RCX, x64RCX)
			a.cmovCC(x64CondNE, x64R11, x64RDX)
			a.storeDisp32(x64R9, x64R11, off)
		}
	}

	if hasTailDivMod {
		a.loadDisp32(rCnt, x64RDI, offOutCount)
	}
	switch p.Sink {
	case SinkCount, SinkSumI64:
		if p.FilterNode >= 0 {
			a.loadDisp32(x64RCX, x64R9, uint32(p.FilterNode)*8)
			a.subRR(rCnt, x64RCX)
			if p.Sink == SinkSumI64 {
				a.loadDisp32(x64RDX, x64R9, uint32(p.ValueNode)*8)
				a.andRR(x64RDX, x64RCX)
				a.addRR(rSum, x64RDX)
			}
		} else {
			a.addImm8(rCnt, 1)
			if p.Sink == SinkSumI64 {
				a.loadDisp32(x64RDX, x64R9, uint32(p.ValueNode)*8)
				a.addRR(rSum, x64RDX)
			}
		}

	case SinkMinMaxSumCount:
		skipTailMM := -1
		if p.FilterNode >= 0 {
			a.loadDisp32(x64RCX, x64R9, uint32(p.FilterNode)*8)
			a.testRR(x64RCX, x64RCX)
			skipTailMM = a.jccRel32(x64CondE)
		}
		a.loadDisp32(x64RDX, x64R9, uint32(p.ValueNode)*8)
		a.addRR(rSum, x64RDX)
		a.loadDisp32(x64RCX, x64RDI, offHasMin)
		a.testRR(x64RCX, x64RCX)
		hasInit := a.jccRel32(x64CondNE)
		a.storeDisp32(x64RDI, x64RDX, offOutMin)
		a.storeDisp32(x64RDI, x64RDX, offOutMax)
		a.movImm64(x64RCX, 1)
		a.storeDisp32(x64RDI, x64RCX, offHasMin)
		doneMM := a.jmpRel32()
		a.patchRel32(hasInit, len(a.b))
		a.loadDisp32(x64RCX, x64RDI, offOutMin)
		a.cmpRR(x64RDX, x64RCX)
		a.cmovCC(x64CondL, x64RCX, x64RDX)
		a.storeDisp32(x64RDI, x64RCX, offOutMin)
		a.loadDisp32(x64RCX, x64RDI, offOutMax)
		a.cmpRR(x64RDX, x64RCX)
		a.cmovCC(x64CondG, x64RCX, x64RDX)
		a.storeDisp32(x64RDI, x64RCX, offOutMax)
		a.patchRel32(doneMM, len(a.b))
		a.addImm8(rCnt, 1)
		if skipTailMM >= 0 {
			a.patchRel32(skipTailMM, len(a.b))
		}

	case SinkFilterBitmask:
		skipTailBM := -1
		if p.FilterNode >= 0 {
			a.loadDisp32(x64RCX, x64R9, uint32(p.FilterNode)*8)
			a.testRR(x64RCX, x64RCX)
			skipTailBM = a.jccRel32(x64CondE)
		}
		a.movRR(x64R11, x64R9)
		a.loadDisp32(x64R9, x64RDI, offOutBitmaskPtr)
		a.movRR(x64RCX, x64RSI)
		a.shrImm(x64RCX, 6)
		a.loadIdx8(x64RDX, x64R9, x64RCX)
		a.movImm64(x64R10, 1)
		a.movRR(x64RCX, x64RSI)
		a.shlCL(x64R10)
		a.orRR(x64RDX, x64R10)
		a.movRR(x64RCX, x64RSI)
		a.shrImm(x64RCX, 6)
		a.storeIdx8(x64R9, x64RCX, x64RDX)
		a.movRR(x64R9, x64R11)
		a.addImm8(rCnt, 1)
		if skipTailBM >= 0 {
			a.patchRel32(skipTailBM, len(a.b))
		}

	case SinkProjectI64:
		a.loadDisp32(x64RDX, x64R9, uint32(p.ValueNode)*8)
		a.movRR(x64R11, x64R9)
		a.loadDisp32(x64R9, x64RDI, offOutI64Ptr)
		a.storeIdx8(x64R9, x64RSI, x64RDX)
		a.movRR(x64R9, x64R11)
		a.addImm8(rCnt, 1)

	case SinkFilterIndices:
		skipTailFI := -1
		if p.FilterNode >= 0 {
			a.loadDisp32(x64RCX, x64R9, uint32(p.FilterNode)*8)
			a.testRR(x64RCX, x64RCX)
			skipTailFI = a.jccRel32(x64CondE)
		}
		a.movRR(x64R11, x64R9)
		a.loadDisp32(x64R9, x64RDI, offOutIndices)
		a.loadDisp32(x64RCX, x64RDI, offRowBase)
		a.addRR(x64RCX, x64RSI)
		a.storeWIdx4(x64R9, rCnt, x64RCX)
		a.movRR(x64R9, x64R11)
		a.addImm8(rCnt, 1)
		if skipTailFI >= 0 {
			a.patchRel32(skipTailFI, len(a.b))
		}
	}

	a.addImm8(x64RSI, 1)
	a.cmpRR(x64RSI, x64R8)
	backTail := a.jccRel32(x64CondL)
	a.patchRel32(backTail, tailHead)
	a.patchRel32(skipTail, len(a.b))

	// Epilogue: store accumulators, mandatory VZEROUPPER, RET.
	a.storeDisp32(x64RDI, rCnt, offOutCount)
	if p.Sink == SinkSumI64 || isMinMax {
		a.storeDisp32(x64RDI, rSum, offOutSum)
	}
	a.patchRel32(earlyRet, len(a.b))
	a.vzeroupper()
	a.emit(0xC3)

	return a.finalize(VerifyAMD64Code, "avx2")
}
