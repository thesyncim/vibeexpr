package exprjit

import "math/bits"

// subBlockRows is the granularity used for adaptive per-sub-block NULL dispatch
// when a MorselRows (16,384) chunk contains sparse NULL bits. Must be a
// multiple of 64 so bitmap word offsets stay aligned.
const (
	nullSubBlockRows   = 1024
	nullAdaptiveMinRow = 2048
)

// multiAggSlot is the 16-byte ABI slot written by SinkMultiAgg native kernels
// and read back into EvalResult.AggResults.
// Layout: Val at +0 (int64 or IEEE-754 float64 bits), Count at +8 (also tracks
// non-empty state for MIN/MAX where Count==0 means no non-null row seen).
type multiAggSlot struct {
	Val   uint64
	Count uint64
}

// chunkHasAnyNull reports whether any bit in [wordOff*64, wordOff*64+chunkRows)
// is set in bitmap. Uses a 4-way unrolled OR reduction with an exact mask on the
// trailing partial word so bits beyond chunkRows are never consulted.
func chunkHasAnyNull(bitmap []uint64, wordOff, chunkRows int) bool {
	if len(bitmap) == 0 || chunkRows <= 0 {
		return false
	}
	fullWords := chunkRows >> 6
	rem := uint(chunkRows & 63)
	s := bitmap[wordOff : wordOff+fullWords]
	var acc0, acc1, acc2, acc3 uint64
	i := 0
	for ; i+3 < len(s); i += 4 {
		acc0 |= s[i]
		acc1 |= s[i+1]
		acc2 |= s[i+2]
		acc3 |= s[i+3]
	}
	acc := acc0 | acc1 | acc2 | acc3
	for ; i < len(s); i++ {
		acc |= s[i]
	}
	if rem != 0 {
		mask := (uint64(1) << rem) - 1
		acc |= bitmap[wordOff+fullWords] & mask
	}
	return acc != 0
}

// anyColHasNull reports whether any used column in usedMask has a NULL bit set
// in [off, off+chunkRows), skipping columns whose ColNoNullMask bit is set.
func anyColHasNull(usedMask, noNullMask uint32, colNulls *[MaxCols][]uint64, off, chunkRows int) uint64 {
	wordOff := off >> 6
	var hasNull uint64
	rem := usedMask &^ noNullMask
	for rem != 0 {
		c := bits.TrailingZeros32(rem)
		bit := uint32(1) << uint(c)
		rem &^= bit
		if len(colNulls[c]) > 0 && chunkHasAnyNull(colNulls[c], wordOff, chunkRows) {
			hasNull |= uint64(bit)
		}
	}
	return hasNull
}
