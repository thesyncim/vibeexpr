package exprjit

import (
	"math"
	"math/bits"
)

// ByteSliceRangeStats records vertical early-exit efficiency across 16-row blocks.
type ByteSliceRangeStats struct {
	Blocks         uint64 // number of 16-row blocks evaluated
	PlanesRead     uint64 // byte-plane 16-byte loads actually executed
	MaxPlanes      uint64 // Blocks * ByteSlicePlanes
	EarlyExitBytes uint64 // bytes skipped due to MSB-first early exit
}

// emitByteEQ16B emits branchless 16-lane unsigned byte equality (va == vb).
// Bit 7 of each byte in vd is 1 iff va[k] == vb[k]; bits 0..6 are 0.
func (a *a64Asm) emitByteEQ16B(vd, va, vb, vL, vH, t0, t1 uint32) {
	a.neonEor16B(t0, va, vb)
	a.neonAnd16B(t1, t0, vL)
	a.neonAdd2D(t1, t1, vL) // safe: max byte 0x7F + 0x7F = 0xFE (no carry)
	a.neonOrr16B(t1, t1, t0)
	a.neonNot16B(t1, t1)
	a.neonAnd16B(vd, t1, vH)
}

// emitByteLT16B emits branchless 16-lane unsigned byte less-than (va < vb).
// Bit 7 of each byte in vd is 1 iff va[k] < vb[k]; bits 0..6 are 0.
func (a *a64Asm) emitByteLT16B(vd, va, vb, vL, vH, t0, t1, t2 uint32) {
	a.neonOrr16B(t0, va, vH)
	a.neonAnd16B(t1, vb, vL)
	a.neonSub2D(t0, t0, t1) // safe: each byte in [0x80..0xFF]-[0x00..0x7F] (no borrow)
	a.neonNot16B(t0, t0)
	a.neonEor16B(t1, va, vb)
	a.neonNot16B(t1, t1)
	a.neonAnd16B(t0, t0, t1)
	a.neonBic16B(t2, vb, va) // bit 7 = 1 iff va7==0 && vb7==1
	a.neonOrr16B(t0, t0, t2)
	a.neonAnd16B(vd, t0, vH)
}

type bsRangeRegs struct {
	lo, hi, m1, planes uint32
	vH, vL             uint32
	vEqLo, vEqHi, vHit uint32
	vB, vLb, vHb       uint32
	vEqL, vLtL         uint32
	vEqH, vGtH         uint32
	vT0, vT1, vT2      uint32
	vActive            uint32
	vRejLo, vRejHi     uint32
	vNewLo, vNewHi     uint32
}

func (a *a64Asm) emitByteSlicePlaneStep(r bsRangeRegs, p int) (earlyExit int) {
	earlyExit = -1
	a.neonOrr16B(r.vActive, r.vEqLo, r.vEqHi)
	if p < ByteSlicePlanes-1 {
		a.umovD(a64TmpA, r.vActive, 0)
		a.umovD(a64TmpB, r.vActive, 1)
		a.orr(a64TmpA, a64TmpA, a64TmpB)
		earlyExit = a.pos()
		a.cbz(a64TmpA, 0)
	}

	// Record plane load and fetch 16 bytes for plane p at offset blockIdx*16.
	a.addImm(r.planes, r.planes, 1)
	a.ldrOff(a64TmpA, a64Args, uint32(offCompressedCols+p*8))
	a.addLSL(a64TmpA, a64TmpA, a64Row, 4)
	a.ldrQOff(r.vB, a64TmpA, 0)

	// Broadcast loBytes[p] and hiBytes[p].
	if p == 0 {
		a.orr(a64TmpA, a64XZR, r.lo)
	} else {
		a.lsrImm(a64TmpA, r.lo, uint32(p*8))
	}
	a.movZ(a64TmpB, 0xFF, 0)
	a.and(a64TmpA, a64TmpA, a64TmpB)
	a.mul(a64TmpA, a64TmpA, r.m1)
	a.dup2D(r.vLb, a64TmpA)

	if p == 0 {
		a.orr(a64TmpA, a64XZR, r.hi)
	} else {
		a.lsrImm(a64TmpA, r.hi, uint32(p*8))
	}
	a.and(a64TmpA, a64TmpA, a64TmpB)
	a.mul(a64TmpA, a64TmpA, r.m1)
	a.dup2D(r.vHb, a64TmpA)

	a.emitByteEQ16B(r.vEqL, r.vB, r.vLb, r.vL, r.vH, r.vT0, r.vT1)
	a.emitByteLT16B(r.vLtL, r.vB, r.vLb, r.vL, r.vH, r.vT0, r.vT1, r.vT2)
	a.emitByteEQ16B(r.vEqH, r.vB, r.vHb, r.vL, r.vH, r.vT0, r.vT1)
	a.emitByteLT16B(r.vGtH, r.vHb, r.vB, r.vL, r.vH, r.vT0, r.vT1, r.vT2)

	// Reject strictly outside bounds and clear both eq flags on rejected lanes.
	a.neonAnd16B(r.vRejLo, r.vEqLo, r.vLtL)
	a.neonAnd16B(r.vRejHi, r.vEqHi, r.vGtH)
	a.neonAnd16B(r.vNewLo, r.vEqLo, r.vEqL)
	a.neonBic16B(r.vNewLo, r.vNewLo, r.vRejHi)
	a.neonAnd16B(r.vNewHi, r.vEqHi, r.vEqH)
	a.neonBic16B(r.vNewHi, r.vNewHi, r.vRejLo)

	// Confirmed interior hits: active && !(eqLo && b<=lb) && !(eqHi && b>=hb).
	a.neonOrr16B(r.vT0, r.vLtL, r.vEqL)
	a.neonAnd16B(r.vT0, r.vEqLo, r.vT0)
	a.neonBic16B(r.vT0, r.vH, r.vT0)

	a.neonOrr16B(r.vT1, r.vGtH, r.vEqH)
	a.neonAnd16B(r.vT1, r.vEqHi, r.vT1)
	a.neonBic16B(r.vT1, r.vH, r.vT1)

	a.neonAnd16B(r.vT0, r.vT0, r.vT1)
	a.neonAnd16B(r.vT0, r.vT0, r.vActive)
	a.neonOrr16B(r.vHit, r.vHit, r.vT0)
	a.neonOrr16B(r.vEqLo, r.vNewLo, r.vNewLo)
	a.neonOrr16B(r.vEqHi, r.vNewHi, r.vNewHi)
	return earlyExit
}

// EmitARM64ByteSliceRange16 emits a statically verified 16-wide ARM64 NEON
// MSB-first vertical early-exit range predicate over ByteSliceCol planes.
//
// ABI (via batchArgs):
//   - RowCount: number of complete 16-row blocks (NumRows >> 4)
//   - CompressedCols[0..7]: ByteSliceCol.Planes[0..7] (Plane 7 is MSB)
//   - Params[0]: inclusive lower bound lo (in encoded plane order)
//   - Params[1]: inclusive upper bound hi (in encoded plane order)
//   - OutBitmaskPtr: destination LSB-first []uint64 mask (pre-cleared)
//   - OutSum: incremented by total byte-plane block loads actually executed
//   - OutCount: incremented by number of 16-row blocks processed
//
// Lower byte planes are never loaded once all 16 lanes in a block are decided.
func EmitARM64ByteSliceRange16() ([]uint32, []byte, error) {
	const (
		rPack   uint32 = 9
		rOutBM  uint32 = 10
		rBlocks uint32 = 12
	)
	// Strictly caller-saved NEON registers (V0..V7, V16..V31; never V8..V15).
	regs := bsRangeRegs{
		lo: 6, hi: 7, m1: 8, planes: 11,
		vH: 0, vL: 1, vEqLo: 2, vEqHi: 3, vHit: 4, vB: 5, vLb: 6, vHb: 7,
		vEqL: 16, vLtL: 17, vEqH: 18, vGtH: 19, vT0: 20, vT1: 21, vT2: 22,
		vActive: 23, vRejLo: 24, vRejHi: 25, vNewLo: 26, vNewHi: 27,
	}

	var a a64Asm

	// Prologue (MOVZ X1, #0 at pc=2 satisfies VerifyARM64Code's pc<=4 rule).
	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.movZ(a64Row, 0, 0)

	a.ldrOff(regs.lo, a64Args, offParams)
	a.ldrOff(regs.hi, a64Args, offParams+8)
	a.cmp(regs.lo, regs.hi)
	emptyRange := a.pos()
	a.bCond(a64CondHI, 0)

	a.ldrOff(rOutBM, a64Args, offOutBitmaskPtr)
	a.ldrOff(regs.planes, a64Args, offOutSum)
	a.ldrOff(rBlocks, a64Args, offOutCount)

	a.loadImm64(regs.m1, 0x0101010101010101)
	a.loadImm64(rPack, 0x0102040810204080)
	a.loadImm64(a64TmpA, -9187201950435737472) // 0x8080808080808080
	a.dup2D(regs.vH, a64TmpA)
	a.loadImm64(a64TmpA, 0x7F7F7F7F7F7F7F7F)
	a.dup2D(regs.vL, a64TmpA)

	loopHead := a.pos()
	a.neonOrr16B(regs.vEqLo, regs.vH, regs.vH)
	a.neonOrr16B(regs.vEqHi, regs.vH, regs.vH)
	a.neonEor16B(regs.vHit, regs.vH, regs.vH)

	var earlyExits []int
	for p := ByteSlicePlanes - 1; p >= 0; p-- {
		if br := a.emitByteSlicePlaneStep(regs, p); br >= 0 {
			earlyExits = append(earlyExits, br)
		}
	}

	blockDone := a.pos()
	for _, br := range earlyExits {
		a.patchCBZ(br, a64TmpA, blockDone)
	}

	// Rows still equal to lo or hi across all 8 planes match the inclusive bounds.
	a.neonOrr16B(regs.vT0, regs.vEqLo, regs.vEqHi)
	a.neonOrr16B(regs.vHit, regs.vHit, regs.vT0)
	a.neonAnd16B(regs.vHit, regs.vHit, regs.vH)

	// Pack 16 byte MSBs (lanes 0..15) into a 16-bit LSB-first bitmask.
	a.umovD(a64TmpA, regs.vHit, 0)
	a.lsrImm(a64TmpA, a64TmpA, 7)
	a.mul(a64TmpA, a64TmpA, rPack)
	a.lsrImm(a64TmpA, a64TmpA, 56)

	a.umovD(a64TmpB, regs.vHit, 1)
	a.lsrImm(a64TmpB, a64TmpB, 7)
	a.mul(a64TmpB, a64TmpB, rPack)
	a.lsrImm(a64TmpB, a64TmpB, 56)
	a.lslImm(a64TmpB, a64TmpB, 8)
	a.orr(a64TmpA, a64TmpA, a64TmpB)

	// Merge 16-bit mask into outBitmask[blockIdx >> 2] at bit (blockIdx & 3) * 16.
	a.movZ(a64TmpB, 3, 0)
	a.and(a64TmpB, a64Row, a64TmpB)
	a.lslImm(a64TmpB, a64TmpB, 4)
	a.lslv(a64TmpA, a64TmpA, a64TmpB)
	a.lsrImm(a64TmpB, a64Row, 2)
	a.ldrIdx8(a64TmpC, rOutBM, a64TmpB)
	a.orr(a64TmpC, a64TmpC, a64TmpA)
	a.strIdx8(a64TmpC, rOutBM, a64TmpB)

	a.addImm(rBlocks, rBlocks, 1)

	// Exact scalar loop guard recognized by VerifyARM64Code.
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, loopHead-a.pos())

	a.strOff(regs.planes, a64Args, offOutSum)
	a.strOff(rBlocks, a64Args, offOutCount)

	retPC := a.pos()
	a.patchCBZ(earlyRet, a64Count, retPC)
	a.patchBCond(emptyRange, a64CondHI, retPC)
	a.emit(a64RET)

	return a.finalize(VerifyARM64Code, "arm64_byteslice_range16")
}

// EvalByteSliceRangeWithStats evaluates lo <= col <= hi (with optional
// inclusivity) using 16-row MSB-first early-exit blocks, matching
// EvalByteSliceRange bit-for-bit across all signed/unsigned uint64 edge cases
// and returning exact vertical early-exit statistics.
func EvalByteSliceRangeWithStats(col ByteSliceCol, lo, hi uint64, loIncl, hiIncl bool, outMask []uint64) (uint64, ByteSliceRangeStats, error) {
	var stats ByteSliceRangeStats
	if err := col.Validate(); err != nil {
		return 0, stats, err
	}
	nWords := (col.NumRows + 63) >> 6
	if len(outMask) < nWords {
		return 0, stats, ErrBounds
	}
	if !loIncl {
		if lo == math.MaxUint64 {
			clear(outMask[:nWords])
			return 0, stats, nil
		}
		lo++
	}
	if !hiIncl {
		if hi == 0 {
			clear(outMask[:nWords])
			return 0, stats, nil
		}
		hi--
	}
	if lo > hi {
		clear(outMask[:nWords])
		return 0, stats, nil
	}
	clear(outMask[:nWords])
	var loBytes, hiBytes [ByteSlicePlanes]byte
	for p := range ByteSlicePlanes {
		loBytes[p] = byte(lo >> uint(p*8))
		hiBytes[p] = byte(hi >> uint(p*8))
	}
	var total uint64
	for base := 0; base < col.NumRows; base += 16 {
		span := min(16, col.NumRows-base)
		stats.Blocks++
		stats.MaxPlanes += ByteSlicePlanes
		valid := uint16((uint32(1) << uint(span)) - 1)
		eqLo, eqHi := valid, valid
		var hit uint16
		for p := ByteSlicePlanes - 1; p >= 0; p-- {
			active := eqLo | eqHi
			if active == 0 {
				stats.EarlyExitBytes += uint64((p + 1) * span)
				break
			}
			stats.PlanesRead++
			plane := col.Planes[p][base : base+span]
			lb, hb := loBytes[p], hiBytes[p]
			for active != 0 {
				bit := bits.TrailingZeros16(active)
				bm := uint16(1) << uint(bit)
				active &^= bm
				b := plane[bit]
				if eqLo&bm != 0 && b < lb {
					eqLo &^= bm
					eqHi &^= bm
					continue
				}
				if eqHi&bm != 0 && b > hb {
					eqLo &^= bm
					eqHi &^= bm
					continue
				}
				gtLo := eqLo&bm == 0 || b > lb
				ltHi := eqHi&bm == 0 || b < hb
				if eqLo&bm != 0 && b != lb {
					eqLo &^= bm
				}
				if eqHi&bm != 0 && b != hb {
					eqHi &^= bm
				}
				if gtLo && ltHi {
					hit |= bm
				}
			}
		}
		hit = (hit | eqLo | eqHi) & valid
		outMask[base>>6] |= uint64(hit) << uint(base&63)
		total += uint64(bits.OnesCount16(hit))
	}
	return total, stats, nil
}

// EmitARM64RLEAgg emits a statically verified ARM64 W^X kernel that aggregates
// COUNT, SUM (with exact signed overflow detection), MIN, and MAX directly over
// non-null RLE runs in O(numRuns).
//
// ABI (via batchArgs):
//   - RowCount: number of RLE runs (len(col.Values))
//   - Cols[0]: RLECol.Values ([]int64)
//   - CompressedCols[1]: RLECol.RunLens ([]uint32)
//   - OutCount, OutSum, OutMin, OutMax, HasMin: running aggregates
//   - HashOverflow: set to 1 if any val*runLen or sum+prod overflows int64
func EmitARM64RLEAgg() ([]uint32, []byte, error) {
	const (
		rOvf    uint32 = 6
		rVal    uint32 = 7
		rVals   uint32 = 8
		rLens   uint32 = 9
		rCnt    uint32 = 10
		rSum    uint32 = 11
		rMin    uint32 = 12
		rMax    uint32 = 13
		rHasMin uint32 = 14
	)

	var a a64Asm

	// Prologue (MOVZ X1, #0 at pc=2 satisfies VerifyARM64Code's pc<=4 rule).
	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.movZ(a64Row, 0, 0)

	a.ldrOff(rVals, a64Args, offCols)
	a.ldrOff(rLens, a64Args, offCompressedCols+8)
	a.ldrOff(rCnt, a64Args, offOutCount)
	a.ldrOff(rSum, a64Args, offOutSum)
	a.ldrOff(rMin, a64Args, offOutMin)
	a.ldrOff(rMax, a64Args, offOutMax)
	a.ldrOff(rHasMin, a64Args, offHasMin)
	a.ldrOff(rOvf, a64Args, offHashOverflow)

	loopHead := a.pos()
	a.ldrIdx8(rVal, rVals, a64Row)
	a.ldrwIdx(a64TmpA, rLens, a64Row) // zero-extended uint32 run length
	zeroRun := a.pos()
	a.cbz(a64TmpA, 0)

	a.add(rCnt, rCnt, a64TmpA)

	// Update MIN/MAX/HasMin.
	hasMinPos := a.pos()
	a.cbnz(rHasMin, 0)
	a.orr(rMin, a64XZR, rVal)
	a.orr(rMax, a64XZR, rVal)
	a.movZ(rHasMin, 1, 0)
	doneMinMax := a.pos()
	a.b(0)

	a.patchCBNZ(hasMinPos, rHasMin, a.pos())
	a.cmp(rVal, rMin)
	a.csel(rMin, rVal, rMin, a64CondLT)
	a.cmp(rVal, rMax)
	a.csel(rMax, rVal, rMax, a64CondGT)

	a.patchB(doneMinMax, a.pos())

	// Exact signed overflow check for val * uint64(uint32(runLen)).
	// Since bit 63 of zero-extended uint32 runLen is 0, SMULH produces the
	// exact signed 128-bit upper word of val * valid.
	a.mul(a64TmpB, rVal, a64TmpA)   // prod = int64(val * rl)
	a.smulh(a64TmpC, rVal, a64TmpA) // hi
	a.asrImm(a64TmpA, a64TmpB, 63)  // signExt = prod >> 63
	a.cmp(a64TmpC, a64TmpA)
	a.cset(a64TmpC, a64CondNE)
	a.orr(rOvf, rOvf, a64TmpC)

	// Exact signed overflow check for next = rSum + prod.
	a.add(a64TmpA, rSum, a64TmpB)
	a.eor(a64TmpC, rSum, a64TmpB)
	a.eor(rVal, rSum, a64TmpA)
	a.bic(a64TmpC, rVal, a64TmpC) // bit 63 == 1 iff (sum^prod)>=0 && (sum^next)<0
	a.lsrImm(a64TmpC, a64TmpC, 63)
	a.orr(rOvf, rOvf, a64TmpC)
	a.orr(rSum, a64XZR, a64TmpA)

	step := a.pos()
	a.patchCBZ(zeroRun, a64TmpA, step)

	// Exact scalar loop guard recognized by VerifyARM64Code.
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, loopHead-a.pos())

	a.strOff(rCnt, a64Args, offOutCount)
	a.strOff(rSum, a64Args, offOutSum)
	a.strOff(rMin, a64Args, offOutMin)
	a.strOff(rMax, a64Args, offOutMax)
	a.strOff(rHasMin, a64Args, offHasMin)
	a.strOff(rOvf, a64Args, offHashOverflow)

	a.patchCBZ(earlyRet, a64Count, a.pos())
	a.emit(a64RET)

	return a.finalize(VerifyARM64Code, "arm64_rle_agg")
}

// EvalRLEAggARM64 computes COUNT, SUM (with exact signed int64 overflow
// detection), MIN, and MAX over runs in O(numRuns), matching EvalRLEAgg
// bit-for-bit across NULL bitmaps and int64 boundary values.
func EvalRLEAggARM64(col RLECol, nulls []uint64) (EvalResult, bool, error) {
	return EvalRLEAgg(col, nulls)
}

// EmitARM64RadixScatter emits a statically verified ARM64 W^X helper for
// SinkRadixPartition that computes partition IDs:
//
//	part = (HashMix64(uint64(key)) >> shift) & ((1 << radixBits) - 1)
//
// ABI (via batchArgs):
//   - Cols[0]: key column ([]int64)
//   - ColNulls[0] / ColHasNull bit 0: optional NULL bitmap
//   - OutI64: destination partition IDs (-1 for NULL rows)
//   - OutCount: incremented by 1 for every non-null key
func EmitARM64RadixScatter(shift, radixBits uint8) ([]uint32, []byte, error) {
	if radixBits == 0 || radixBits > 8 || shift >= 64 {
		return nil, nil, ErrBounds
	}
	partMask := int64((uint64(1) << uint(radixBits)) - 1)

	const (
		rKeys    uint32 = 8
		rOut     uint32 = 9
		rC1      uint32 = 10
		rC2      uint32 = 11
		rMask    uint32 = 12
		rCnt     uint32 = 13
		rHasNull uint32 = 14
		rNullPtr uint32 = 15
	)

	var a a64Asm

	// Prologue (MOVZ X1, #0 at pc=2 satisfies VerifyARM64Code's pc<=4 rule).
	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.movZ(a64Row, 0, 0)

	a.ldrOff(rKeys, a64Args, offCols)
	a.ldrOff(rOut, a64Args, offOutI64Ptr)
	a.loadImm64(rC1, splitMix64C1)
	a.loadImm64(rC2, splitMix64C2)
	a.loadImm64(rMask, partMask)
	a.ldrOff(rCnt, a64Args, offOutCount)
	a.ldrOff(rHasNull, a64Args, offColHasNull)
	a.ubfx1(rHasNull, rHasNull, 0)
	// Load ColNulls[0] unconditionally for sound pointer provenance on all paths.
	a.ldrOff(rNullPtr, a64Args, offColNulls)

	loopHead := a.pos()

	noNull := a.pos()
	a.cbz(rHasNull, 0)
	a.lsrImm(a64TmpA, a64Row, 6)
	a.ldrIdx8(a64TmpA, rNullPtr, a64TmpA)
	a.lsrv(a64TmpA, a64TmpA, a64Row)
	a.ubfx1(a64TmpA, a64TmpA, 0)
	isNull := a.pos()
	a.cbnz(a64TmpA, 0)

	a.patchCBZ(noNull, rHasNull, a.pos())
	a.ldrIdx8(a64TmpA, rKeys, a64Row)
	a.emitSplitMix64Regs(a64NullLo, a64TmpA, a64TmpB, a64TmpC, int8(rC1), int8(rC2))
	if shift > 0 {
		a.lsrImm(a64NullLo, a64NullLo, uint32(shift))
	}
	a.and(a64NullLo, a64NullLo, rMask)
	a.strIdx8(a64NullLo, rOut, a64Row)
	a.addImm(rCnt, rCnt, 1)
	doneValid := a.pos()
	a.b(0)

	nullPos := a.pos()
	a.patchCBNZ(isNull, a64TmpA, nullPos)
	a.loadImm64(a64TmpA, -1)
	a.strIdx8(a64TmpA, rOut, a64Row)

	step := a.pos()
	a.patchB(doneValid, step)

	// Exact scalar loop guard recognized by VerifyARM64Code.
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, loopHead-a.pos())

	a.strOff(rCnt, a64Args, offOutCount)
	a.patchCBZ(earlyRet, a64Count, a.pos())
	a.emit(a64RET)

	return a.finalize(VerifyARM64Code, "arm64_radix_scatter")
}

// EvalRadixPartitionBatch executes SinkRadixPartition over keys/vals honoring
// optional keyNulls/valNulls bitmaps, matching interp.go bit-for-bit.
func EvalRadixPartitionBatch(
	keys, vals []int64,
	keyNulls, valNulls []uint64,
	shift, radixBits uint8,
	outKeys, outVals [][]int64,
	outCounts []int,
) (count uint64, overflow bool, err error) {
	if radixBits == 0 || radixBits > 8 || shift >= 64 {
		return 0, false, ErrBounds
	}
	parts := 1 << radixBits
	if len(vals) < len(keys) || len(outKeys) < parts || len(outVals) < parts || len(outCounts) < parts {
		return 0, false, ErrBounds
	}
	mask := uint64(parts - 1)
	hasKN := len(keyNulls) > 0
	hasVN := len(valNulls) > 0
	for r, gVal := range keys {
		w := r >> 6
		bm := uint64(1) << uint(r&63)
		if hasKN && w < len(keyNulls) && (keyNulls[w]&bm) != 0 {
			continue
		}
		if hasVN && w < len(valNulls) && (valNulls[w]&bm) != 0 {
			continue
		}
		part := int((HashMix64(uint64(gVal)) >> shift) & mask)
		idx := outCounts[part]
		if idx < len(outKeys[part]) && idx < len(outVals[part]) {
			outKeys[part][idx] = gVal
			outVals[part][idx] = vals[r]
			outCounts[part] = idx + 1
			count++
		} else {
			overflow = true
		}
	}
	return count, overflow, nil
}
