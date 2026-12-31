package exprjit

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
)

// Int128 is a pointer-free 16-byte two's-complement 128-bit integer suitable
// for DECIMAL(38, s) values and RFC 4122 UUIDs (stored in host little-endian
// word order: Lo at byte offset 0, Hi at byte offset 8).
type Int128 struct {
	Lo uint64
	Hi int64
}

// Int128FromI64 sign-extends a 64-bit signed integer into an Int128.
func Int128FromI64(v int64) Int128 {
	return Int128{Lo: uint64(v), Hi: v >> 63}
}

// Int128FromU128 constructs an Int128 from raw unsigned high and low 64-bit halves.
func Int128FromU128(hi, lo uint64) Int128 {
	return Int128{Lo: lo, Hi: int64(hi)}
}

// Int128FromUUID converts a 16-byte big-endian RFC 4122 UUID into an Int128
// such that CmpUnsigned matches lexicographic byte order.
func Int128FromUUID(u [16]byte) Int128 {
	hi := binary.BigEndian.Uint64(u[:8])
	lo := binary.BigEndian.Uint64(u[8:])
	return Int128{Lo: lo, Hi: int64(hi)}
}

// ToUUID converts an Int128 back to a 16-byte big-endian RFC 4122 UUID.
func (x Int128) ToUUID() [16]byte {
	var u [16]byte
	binary.BigEndian.PutUint64(u[:8], uint64(x.Hi))
	binary.BigEndian.PutUint64(u[8:], x.Lo)
	return u
}

// Add returns x + y using exact 128-bit two's-complement wrapping arithmetic.
func (x Int128) Add(y Int128) Int128 {
	lo, carry := bits.Add64(x.Lo, y.Lo, 0)
	hi := uint64(x.Hi) + uint64(y.Hi) + carry
	return Int128{Lo: lo, Hi: int64(hi)}
}

// Sub returns x - y using exact 128-bit two's-complement wrapping arithmetic.
func (x Int128) Sub(y Int128) Int128 {
	lo, borrow := bits.Sub64(x.Lo, y.Lo, 0)
	hi := uint64(x.Hi) - uint64(y.Hi) - borrow
	return Int128{Lo: lo, Hi: int64(hi)}
}

// CmpSigned compares x and y as signed 128-bit two's-complement integers.
// Returns -1 if x < y, 0 if x == y, +1 if x > y.
func (x Int128) CmpSigned(y Int128) int {
	if x.Hi < y.Hi {
		return -1
	}
	if x.Hi > y.Hi {
		return 1
	}
	if x.Lo < y.Lo {
		return -1
	}
	if x.Lo > y.Lo {
		return 1
	}
	return 0
}

// CmpUnsigned compares x and y as unsigned 128-bit integers (e.g., UUID order).
// Returns -1 if x < y, 0 if x == y, +1 if x > y.
func (x Int128) CmpUnsigned(y Int128) int {
	xh, yh := uint64(x.Hi), uint64(y.Hi)
	if xh < yh {
		return -1
	}
	if xh > yh {
		return 1
	}
	if x.Lo < y.Lo {
		return -1
	}
	if x.Lo > y.Lo {
		return 1
	}
	return 0
}

func splitMix64U(z uint64) uint64 {
	c1, c2 := splitMix64C1, splitMix64C2
	z ^= z >> 30
	z *= uint64(c1)
	z ^= z >> 27
	z *= uint64(c2)
	return z ^ (z >> 31)
}

// Hash returns a deterministic 64-bit hash combining Lo and Hi via SplitMix64.
func (x Int128) Hash() uint64 {
	return splitMix64U(x.Lo ^ splitMix64U(uint64(x.Hi)))
}

// Int128Op identifies the predicate evaluated over an Int128 column.
type Int128Op uint8

const (
	Int128OpNone Int128Op = iota
	Int128OpEq
	Int128OpNe
	Int128OpLt
	Int128OpLe
	Int128OpGt
	Int128OpGe
	Int128OpBetween
	int128OpMax
)

// Int128Query specifies a native Int128 / DECIMAL(38, s) / UUID scan query.
// Supported sinks: SinkCount, SinkSumI64 (exact 128-bit Sum), SinkMinMaxSumCount,
// SinkFilterIndices, SinkFilterBitmask, and SinkHashGroupSum.
type Int128Query struct {
	Op       Int128Op
	Unsigned bool
	Sink     SinkKind
}

// Int128Input holds the columnar input slices and output buffers for one batch.
type Int128Input struct {
	RowCount    int
	RowBase     int
	Col         []Int128
	Nulls       []uint64
	ColNoNull   bool
	ParamA      Int128
	ParamB      Int128
	OutIndices  []uint32
	OutBitmask  []uint64
	HashKeys    []Int128
	HashSums    []Int128
	HashCounts  []uint64
	HashTouched []uint32
}

// Int128Result accumulates exact 128-bit aggregate and hash-group metadata.
type Int128Result struct {
	Count          uint64
	Sum            Int128
	Min            Int128
	Max            Int128
	HasMin         bool
	HashGroups     uint64
	HashTouchedLen uint64
	HashOverflow   bool
}

// int128Args is the pointer-free ABI frame passed in X0 (ARM64) or RDI (AMD64).
// Every field is strictly 8-byte aligned and contains zero Go pointers.
type int128Args struct {
	RowCount       uint64  // offset 0
	RowBase        uint64  // offset 8
	ColPtr         uintptr // offset 16
	NullsPtr       uintptr // offset 24
	HasNull        uint64  // offset 32 (1 iff NullsPtr != 0)
	ParamALo       uint64  // offset 40
	ParamAHi       int64   // offset 48
	ParamBLo       uint64  // offset 56
	ParamBHi       int64   // offset 64
	OutCount       uint64  // offset 72
	OutSumLo       uint64  // offset 80
	OutSumHi       int64   // offset 88
	OutMinLo       uint64  // offset 96
	OutMinHi       int64   // offset 104
	OutMaxLo       uint64  // offset 112
	OutMaxHi       int64   // offset 120
	HasMin         uint64  // offset 128
	OutIndicesPtr  uintptr // offset 136
	OutBitmaskPtr  uintptr // offset 144
	HashKeysPtr    uintptr // offset 152
	HashSumsPtr    uintptr // offset 160
	HashCountsPtr  uintptr // offset 168
	HashCap        uint64  // offset 176
	HashGroups     uint64  // offset 184
	HashTouchedPtr uintptr // offset 192
	HashTouchedLen uint64  // offset 200
	HashTouchedCap uint64  // offset 208
	HashOverflow   uint64  // offset 216
}

const (
	offI128RowCount       uint32 = 0
	offI128RowBase        uint32 = 8
	offI128ColPtr         uint32 = 16
	offI128NullsPtr       uint32 = 24
	offI128HasNull        uint32 = 32
	offI128ParamALo       uint32 = 40
	offI128ParamAHi       uint32 = 48
	offI128ParamBLo       uint32 = 56
	offI128ParamBHi       uint32 = 64
	offI128OutCount       uint32 = 72
	offI128OutSumLo       uint32 = 80
	offI128OutSumHi       uint32 = 88
	offI128OutMinLo       uint32 = 96
	offI128OutMinHi       uint32 = 104
	offI128OutMaxLo       uint32 = 112
	offI128OutMaxHi       uint32 = 120
	offI128HasMin         uint32 = 128
	offI128OutIndicesPtr  uint32 = 136
	offI128OutBitmaskPtr  uint32 = 144
	offI128HashKeysPtr    uint32 = 152
	offI128HashSumsPtr    uint32 = 160
	offI128HashCountsPtr  uint32 = 168
	offI128HashCap        uint32 = 176
	offI128HashGroups     uint32 = 184
	offI128HashTouchedPtr uint32 = 192
	offI128HashTouchedLen uint32 = 200
	offI128HashTouchedCap uint32 = 208
	offI128HashOverflow   uint32 = 216
	int128ArgsSize        uint32 = 224
)

func isInt128ArgsPtrOffset(off uint32) bool {
	return off == offI128ColPtr ||
		off == offI128NullsPtr ||
		off == offI128OutIndicesPtr ||
		off == offI128OutBitmaskPtr ||
		off == offI128HashKeysPtr ||
		off == offI128HashSumsPtr ||
		off == offI128HashCountsPtr ||
		off == offI128HashTouchedPtr
}

func isInt128ArgsWritePtrOffset(off uint32) bool {
	return off == offI128OutIndicesPtr ||
		off == offI128OutBitmaskPtr ||
		off == offI128HashKeysPtr ||
		off == offI128HashSumsPtr ||
		off == offI128HashCountsPtr ||
		off == offI128HashTouchedPtr
}

func isInt128ArgsWritableScalarOffset(off uint32) bool {
	return (off >= offI128OutCount && off <= offI128HasMin && off%8 == 0) ||
		off == offI128HashGroups ||
		off == offI128HashTouchedLen ||
		off == offI128HashOverflow
}

// ValidateInt128Query checks that q specifies a supported predicate and sink.
func ValidateInt128Query(q Int128Query) error {
	if q.Op >= int128OpMax {
		return ErrInvalidIR
	}
	switch q.Sink {
	case SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterIndices, SinkFilterBitmask, SinkHashGroupSum:
		return nil
	default:
		return ErrInvalidIR
	}
}

// CheckInt128Bounds validates input and output slice capacities for q.
func CheckInt128Bounds(q Int128Query, in *Int128Input) error {
	if err := ValidateInt128Query(q); err != nil {
		return err
	}
	if in == nil || in.RowCount < 0 {
		return ErrBounds
	}
	if in.RowCount == 0 {
		return nil
	}
	if len(in.Col) < in.RowCount {
		return ErrBounds
	}
	nullWords := (in.RowCount + 63) >> 6
	if !in.ColNoNull && len(in.Nulls) > 0 && len(in.Nulls) < nullWords {
		return ErrBounds
	}
	switch q.Sink {
	case SinkFilterIndices:
		if len(in.OutIndices) < in.RowCount {
			return ErrBounds
		}
	case SinkFilterBitmask:
		if len(in.OutBitmask) < nullWords {
			return ErrBounds
		}
	case SinkHashGroupSum:
		cap := len(in.HashKeys)
		if cap == 0 || (cap&(cap-1)) != 0 || len(in.HashSums) < cap || len(in.HashCounts) < cap {
			return ErrBounds
		}
	}
	return nil
}

func evalInt128Pred(q Int128Query, x, a, b Int128) uint64 {
	var c int
	switch q.Op {
	case Int128OpNone:
		return 1
	case Int128OpEq:
		if x.Lo == a.Lo && x.Hi == a.Hi {
			return 1
		}
		return 0
	case Int128OpNe:
		if x.Lo != a.Lo || x.Hi != a.Hi {
			return 1
		}
		return 0
	case Int128OpLt:
		if q.Unsigned {
			c = x.CmpUnsigned(a)
		} else {
			c = x.CmpSigned(a)
		}
		if c < 0 {
			return 1
		}
		return 0
	case Int128OpLe:
		if q.Unsigned {
			c = x.CmpUnsigned(a)
		} else {
			c = x.CmpSigned(a)
		}
		if c <= 0 {
			return 1
		}
		return 0
	case Int128OpGt:
		if q.Unsigned {
			c = x.CmpUnsigned(a)
		} else {
			c = x.CmpSigned(a)
		}
		if c > 0 {
			return 1
		}
		return 0
	case Int128OpGe:
		if q.Unsigned {
			c = x.CmpUnsigned(a)
		} else {
			c = x.CmpSigned(a)
		}
		if c >= 0 {
			return 1
		}
		return 0
	case Int128OpBetween:
		var c1, c2 int
		if q.Unsigned {
			c1 = x.CmpUnsigned(a)
			c2 = x.CmpUnsigned(b)
		} else {
			c1 = x.CmpSigned(a)
			c2 = x.CmpSigned(b)
		}
		if c1 >= 0 && c2 <= 0 {
			return 1
		}
		return 0
	default:
		return 0
	}
}

// EvalInt128Fallback evaluates q in pure safe Go with zero heap allocations.
func EvalInt128Fallback(q Int128Query, in *Int128Input, res *Int128Result) error {
	if err := CheckInt128Bounds(q, in); err != nil {
		return err
	}
	if res == nil {
		return ErrBounds
	}
	if in.RowCount == 0 {
		return nil
	}
	if q.Sink == SinkFilterIndices && (uint64(in.RowCount) > uint64(len(in.OutIndices)) || res.Count > uint64(len(in.OutIndices))-uint64(in.RowCount)) {
		return ErrBounds
	}

	nRows := in.RowCount
	col := in.Col[:nRows]
	var nulls []uint64
	hasNull := !in.ColNoNull && len(in.Nulls) > 0
	if hasNull {
		nulls = in.Nulls
	}

	if q.Sink == SinkFilterBitmask {
		clear(in.OutBitmask[:(nRows+63)>>6])
	}

	paramA := in.ParamA
	paramB := in.ParamB
	rowBase := uint32(in.RowBase)

	var hashCap, hashMask uint64
	if q.Sink == SinkHashGroupSum {
		hashCap = uint64(len(in.HashKeys))
		hashMask = hashCap - 1
	}

	for r := range nRows {
		var isNull uint64
		if hasNull {
			isNull = (nulls[r>>6] >> (uint(r) & 63)) & 1
		}
		x := col[r]
		pass := evalInt128Pred(q, x, paramA, paramB) & (isNull ^ 1)

		switch q.Sink {
		case SinkCount:
			res.Count += pass
		case SinkSumI64:
			mask := -pass
			res.Sum = res.Sum.Add(Int128{Lo: x.Lo & mask, Hi: x.Hi & int64(mask)})
			res.Count += pass
		case SinkMinMaxSumCount:
			mask := -pass
			res.Sum = res.Sum.Add(Int128{Lo: x.Lo & mask, Hi: x.Hi & int64(mask)})
			if pass != 0 {
				if !res.HasMin {
					res.Min = x
					res.Max = x
					res.HasMin = true
				} else if q.Unsigned {
					if x.CmpUnsigned(res.Min) < 0 {
						res.Min = x
					}
					if x.CmpUnsigned(res.Max) > 0 {
						res.Max = x
					}
				} else {
					if x.CmpSigned(res.Min) < 0 {
						res.Min = x
					}
					if x.CmpSigned(res.Max) > 0 {
						res.Max = x
					}
				}
			}
			res.Count += pass
		case SinkFilterIndices:
			in.OutIndices[res.Count] = rowBase + uint32(r)
			res.Count += pass
		case SinkFilterBitmask:
			in.OutBitmask[r>>6] |= pass << (uint(r) & 63)
			res.Count += pass
		case SinkHashGroupSum:
			if pass == 0 {
				continue
			}
			slot := x.Hash() & hashMask
			inserted := false
			for step := uint64(0); step < hashCap; step++ {
				cnt := in.HashCounts[slot]
				if cnt == 0 {
					in.HashKeys[slot] = x
					in.HashSums[slot] = x
					in.HashCounts[slot] = 1
					res.HashGroups++
					if res.HashTouchedLen < uint64(len(in.HashTouched)) {
						in.HashTouched[res.HashTouchedLen] = uint32(slot)
						res.HashTouchedLen++
					}
					res.Count++
					inserted = true
					break
				}
				k := in.HashKeys[slot]
				if k.Lo == x.Lo && k.Hi == x.Hi {
					in.HashSums[slot] = in.HashSums[slot].Add(x)
					in.HashCounts[slot] = cnt + 1
					res.Count++
					inserted = true
					break
				}
				slot = (slot + 1) & hashMask
			}
			if !inserted {
				res.HashOverflow = true
			}
		}
	}
	return nil
}

// verifyInt128SelfCheck runs deterministic edge-case vectors through run and
// compares every output against EvalInt128Fallback. Returns an error on any
// discrepancy so native compilation fails closed.
func verifyInt128SelfCheck(q Int128Query, run func(*Int128Input, *Int128Result) error) error {
	if err := ValidateInt128Query(q); err != nil {
		return err
	}
	if run == nil {
		return ErrInvalidIR
	}

	minI128 := Int128{Lo: 0, Hi: math.MinInt64}
	maxI128 := Int128{Lo: math.MaxUint64, Hi: math.MaxInt64}
	edges := [...]Int128{
		minI128,
		{Lo: 1, Hi: math.MinInt64},
		{Lo: math.MaxUint64, Hi: -2},
		{Lo: 0, Hi: -1},
		{Lo: math.MaxUint64, Hi: -1}, // -1 signed, 2^128-1 unsigned
		{Lo: 0, Hi: 0},
		{Lo: 1, Hi: 0},
		{Lo: math.MaxUint64, Hi: 0},
		{Lo: 0, Hi: 1},
		{Lo: 1, Hi: 1},
		{Lo: math.MaxUint64, Hi: math.MaxInt64 - 1},
		maxI128,
	}

	paramA := Int128{Lo: math.MaxUint64, Hi: -1}
	paramB := Int128{Lo: 0, Hi: 1}
	if q.Unsigned {
		paramA = Int128{Lo: 0, Hi: 1}
		paramB = Int128{Lo: math.MaxUint64, Hi: -1}
	}

	for _, n := range [...]int{0, 1, 7, 64, 65} {
		col := make([]Int128, n)
		for i := range n {
			col[i] = edges[i%len(edges)]
		}
		nulls := make([]uint64, (n+63)>>6)
		for i := range n {
			if i%5 == 0 {
				nulls[i>>6] |= 1 << (uint(i) & 63)
			}
		}

		for _, useNull := range [...]bool{false, true} {
			makeInput := func() Int128Input {
				in := Int128Input{
					RowCount:  n,
					RowBase:   17,
					Col:       col,
					ColNoNull: !useNull,
					ParamA:    paramA,
					ParamB:    paramB,
				}
				if useNull {
					in.Nulls = nulls
				}
				switch q.Sink {
				case SinkFilterIndices:
					in.OutIndices = make([]uint32, n)
				case SinkFilterBitmask:
					in.OutBitmask = make([]uint64, (n+63)>>6)
				case SinkHashGroupSum:
					in.HashKeys = make([]Int128, 16)
					in.HashSums = make([]Int128, 16)
					in.HashCounts = make([]uint64, 16)
					in.HashTouched = make([]uint32, 8)
				}
				return in
			}

			wantIn := makeInput()
			gotIn := makeInput()
			var wantRes, gotRes Int128Result
			if err := EvalInt128Fallback(q, &wantIn, &wantRes); err != nil {
				return err
			}
			if err := run(&gotIn, &gotRes); err != nil {
				return err
			}
			if gotRes != wantRes {
				return fmt.Errorf("%w: int128 selfcheck mismatch (n=%d null=%v): got %+v want %+v",
					ErrVerifyRejected, n, useNull, gotRes, wantRes)
			}
			switch q.Sink {
			case SinkFilterIndices:
				for i := uint64(0); i < wantRes.Count; i++ {
					if gotIn.OutIndices[i] != wantIn.OutIndices[i] {
						return fmt.Errorf("%w: int128 selfcheck OutIndices[%d] mismatch", ErrVerifyRejected, i)
					}
				}
			case SinkFilterBitmask:
				for i := range wantIn.OutBitmask {
					if gotIn.OutBitmask[i] != wantIn.OutBitmask[i] {
						return fmt.Errorf("%w: int128 selfcheck OutBitmask[%d] mismatch", ErrVerifyRejected, i)
					}
				}
			case SinkHashGroupSum:
				for i := range wantIn.HashKeys {
					if gotIn.HashCounts[i] != wantIn.HashCounts[i] ||
						gotIn.HashKeys[i] != wantIn.HashKeys[i] ||
						gotIn.HashSums[i] != wantIn.HashSums[i] {
						return fmt.Errorf("%w: int128 selfcheck hash slot %d mismatch", ErrVerifyRejected, i)
					}
				}
				for i := uint64(0); i < wantRes.HashTouchedLen; i++ {
					if gotIn.HashTouched[i] != wantIn.HashTouched[i] {
						return fmt.Errorf("%w: int128 selfcheck HashTouched[%d] mismatch", ErrVerifyRejected, i)
					}
				}
			}
		}
	}
	return nil
}
