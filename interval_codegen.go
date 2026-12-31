package exprjit

import (
	"math"
	"math/bits"
)

type mulWidthKind uint8

const (
	mulFull64 mulWidthKind = iota
	mulSigned32
	mulUnsigned32
)

// computeNodeIntervals propagates sound signed int64 intervals across p.Nodes
// using declared Program.ColRanges and intrinsic bounds of compressed columns.
func computeNodeIntervals(p *Program) (ivs [MaxOps]ivRange, hasIv [MaxOps]bool) {
	if p == nil {
		return ivs, hasIv
	}
	for i, n := range p.Nodes {
		if i >= MaxOps {
			break
		}
		switch n.Op {
		case OpConstI64:
			ivs[i] = ivRange{lo: n.Imm, hi: n.Imm}
			hasIv[i] = true
		case OpColRef:
			if r, ok := p.ColRangeAt(int(n.Col)); ok && r.Min <= r.Max {
				ivs[i] = ivRange{lo: r.Min, hi: r.Max}
				hasIv[i] = true
			}
		case OpColRefBitPacked:
			if n.Mask > 0 && n.Mask <= 31 {
				ivs[i] = ivRange{lo: 0, hi: int64((uint64(1) << n.Mask) - 1)}
				hasIv[i] = true
			}
		case OpColRefZigZagW:
			if n.Mask > 0 && n.Mask <= 31 {
				hi := int64((uint64(1) << (n.Mask - 1)) - 1)
				lo := -hi - 1
				ivs[i] = ivRange{lo: lo, hi: hi}
				hasIv[i] = true
			}
		case OpNeg:
			if n.A >= 0 && hasIv[n.A] {
				r := negRange(ivs[n.A])
				if r != fullRange() {
					ivs[i], hasIv[i] = r, true
				}
			}
		case OpAbs:
			if n.A >= 0 && hasIv[n.A] && ivs[n.A].lo != math.MinInt64 {
				a := ivs[n.A]
				if a.lo >= 0 {
					ivs[i], hasIv[i] = a, true
				} else if a.hi <= 0 {
					ivs[i], hasIv[i] = ivRange{lo: -a.hi, hi: -a.lo}, true
				} else {
					ivs[i], hasIv[i] = ivRange{lo: 0, hi: max(-a.lo, a.hi)}, true
				}
			}
		case OpAdd:
			if n.A >= 0 && n.B >= 0 && hasIv[n.A] && hasIv[n.B] {
				r := addRange(ivs[n.A], ivs[n.B])
				if r != fullRange() {
					ivs[i], hasIv[i] = r, true
				}
			}
		case OpSub:
			if n.A >= 0 && n.B >= 0 && hasIv[n.A] && hasIv[n.B] {
				r := subRange(ivs[n.A], ivs[n.B])
				if r != fullRange() {
					ivs[i], hasIv[i] = r, true
				}
			}
		case OpMul:
			if n.A >= 0 && n.B >= 0 && hasIv[n.A] && hasIv[n.B] {
				r := mulRange(ivs[n.A], ivs[n.B])
				if r != fullRange() {
					ivs[i], hasIv[i] = r, true
				}
			}
		case OpBitAnd:
			if n.A >= 0 && n.B >= 0 && hasIv[n.A] && hasIv[n.B] {
				a, b := ivs[n.A], ivs[n.B]
				if a.lo >= 0 && b.lo >= 0 {
					ivs[i], hasIv[i] = ivRange{lo: 0, hi: min(a.hi, b.hi)}, true
				} else if b.lo == b.hi && b.lo >= 0 {
					ivs[i], hasIv[i] = ivRange{lo: 0, hi: b.hi}, true
				} else if a.lo == a.hi && a.lo >= 0 {
					ivs[i], hasIv[i] = ivRange{lo: 0, hi: a.hi}, true
				}
			}
		case OpBitOr:
			if n.A >= 0 && n.B >= 0 && hasIv[n.A] && hasIv[n.B] {
				a, b := ivs[n.A], ivs[n.B]
				if a.lo >= 0 && b.lo >= 0 {
					bitsHi := max(bits.Len64(uint64(a.hi)), bits.Len64(uint64(b.hi)))
					if bitsHi < 63 {
						ivs[i], hasIv[i] = ivRange{lo: max(a.lo, b.lo), hi: int64((uint64(1) << bitsHi) - 1)}, true
					}
				}
			}
		case OpBitXor:
			if n.A >= 0 && n.B >= 0 && hasIv[n.A] && hasIv[n.B] {
				a, b := ivs[n.A], ivs[n.B]
				if a.lo >= 0 && b.lo >= 0 {
					bitsHi := max(bits.Len64(uint64(a.hi)), bits.Len64(uint64(b.hi)))
					if bitsHi < 63 {
						ivs[i], hasIv[i] = ivRange{lo: 0, hi: int64((uint64(1) << bitsHi) - 1)}, true
					}
				}
			}
		case OpMin2:
			if n.A >= 0 && n.B >= 0 && hasIv[n.A] && hasIv[n.B] {
				ivs[i] = ivRange{lo: min(ivs[n.A].lo, ivs[n.B].lo), hi: min(ivs[n.A].hi, ivs[n.B].hi)}
				hasIv[i] = true
			}
		case OpMax2:
			if n.A >= 0 && n.B >= 0 && hasIv[n.A] && hasIv[n.B] {
				ivs[i] = ivRange{lo: max(ivs[n.A].lo, ivs[n.B].lo), hi: max(ivs[n.A].hi, ivs[n.B].hi)}
				hasIv[i] = true
			}
		case OpSelect:
			if n.B >= 0 && n.C >= 0 && hasIv[n.B] && hasIv[n.C] {
				ivs[i] = ivRange{lo: min(ivs[n.B].lo, ivs[n.C].lo), hi: max(ivs[n.B].hi, ivs[n.C].hi)}
				hasIv[i] = true
			}
		case OpDivConst:
			if n.A >= 0 && hasIv[n.A] && n.Imm > 0 && ivs[n.A].lo >= 0 {
				ivs[i] = ivRange{lo: ivs[n.A].lo / n.Imm, hi: ivs[n.A].hi / n.Imm}
				hasIv[i] = true
			}
		case OpModConst:
			if n.A >= 0 && hasIv[n.A] && n.Imm > 0 && ivs[n.A].lo >= 0 {
				ivs[i] = ivRange{lo: 0, hi: min(ivs[n.A].hi, n.Imm-1)}
				hasIv[i] = true
			}
		}
	}
	return ivs, hasIv
}

func fitsSigned32(r ivRange) bool {
	return r.lo >= math.MinInt32 && r.hi <= math.MaxInt32
}

func fitsUnsigned32(r ivRange) bool {
	return r.lo >= 0 && r.hi <= math.MaxUint32
}

func classifyMulInterval(ivs *[MaxOps]ivRange, hasIv *[MaxOps]bool, a, b int32) mulWidthKind {
	if a < 0 || b < 0 || !hasIv[a] || !hasIv[b] {
		return mulFull64
	}
	if fitsUnsigned32(ivs[a]) && fitsUnsigned32(ivs[b]) {
		return mulUnsigned32
	}
	if fitsSigned32(ivs[a]) && fitsSigned32(ivs[b]) {
		return mulSigned32
	}
	return mulFull64
}

// magicDiv32U holds exact Hacker's Delight unsigned 32-bit reciprocal division
// constants for all a in [0, 2^32-1]:
//   - If pow2: q = a >> shift
//   - Else if !add: q = (uint64(a) * uint64(mult)) >> (32 + shift)
//   - Else: t = (uint64(a) * uint64(mult)) >> 32; q = (t + ((a - t) >> 1)) >> (shift - 1)
type magicDiv32U struct {
	mult  uint32
	shift uint32
	pow2  bool
	add   bool
}

func computeMagicDiv32U(d uint32) (magicDiv32U, bool) {
	if d == 0 || d == 1 {
		return magicDiv32U{}, false
	}
	if d&(d-1) == 0 {
		return magicDiv32U{shift: uint32(bits.TrailingZeros32(d)), pow2: true}, true
	}
	// Hacker's Delight magicu(d) using exact uint64 arithmetic for all non-pow2 d in [3, 2^32-1].
	l := uint32(bits.Len32(d - 1)) // 2..32
	// Compute ceil(2^(32+l) / d) with 128-bit numerator (1 << (32 + l)).
	var numHi, numLo uint64
	if l < 32 {
		numLo = uint64(1) << (32 + l)
	} else {
		numHi = 1
	}
	q, r := bits.Div64(numHi, numLo, uint64(d))
	if r != 0 {
		q++
	}
	// Exact sufficiency condition (Hacker's Delight Theorem 4.1):
	// nc = (2^32 - 1) - ((2^32 - d) % d) < 2^32.
	// A 32-bit multiplier cand = ceil(2^(32+s)/d) is exact for all uint32 dividends
	// iff nc * (d*cand - 2^(32+s)) < 2^(32+s). Since nc < 2^32 and errRem < d <= 2^32-1,
	// nc * errRem fits in uint64 without overflow.
	nc := ((uint64(1) << 32) - 1) - (((uint64(1) << 32) - uint64(d)) % uint64(d))
	for s := uint32(0); s < l; s++ {
		cand, rem := bits.Div64(0, uint64(1)<<(32+s), uint64(d))
		if rem != 0 {
			cand++
		}
		if cand <= math.MaxUint32 {
			var errRem uint64
			if rem != 0 {
				errRem = uint64(d) - rem
			}
			if nc*errRem < (uint64(1) << (32 + s)) {
				return magicDiv32U{mult: uint32(cand), shift: s, add: false}, true
			}
		}
	}
	if q <= math.MaxUint32 {
		return magicDiv32U{mult: uint32(q), shift: l, add: false}, true
	}
	// q is in (2^32, 2^33 - 1]: use add-half-diff form with mult = uint32(q - 2^32) and shift = l >= 2.
	return magicDiv32U{mult: uint32(q), shift: l, add: true}, true
}
