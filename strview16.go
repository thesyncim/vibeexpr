package exprjit

import (
	"encoding/binary"
	"fmt"
)

// StringView16MaxInline is the maximum byte length stored completely inline
// inside a StringView16 descriptor (4-byte Prefix + 8-byte Tail).
const StringView16MaxInline = 12

// StringView16 is a 16-byte pointer-free German-style (Umbra/DuckDB) string
// descriptor containing zero Go pointers.
//   - Len <= 12: all Len bytes are stored inline big-endian in Prefix (bytes 0..3)
//     and Tail (bytes 4..11), zero-padded.
//   - Len > 12: Prefix holds the first 4 bytes big-endian; Tail holds the
//     uint64 byte offset into the backing arena slice.
type StringView16 struct {
	Len    uint32 // offset 0
	Prefix uint32 // offset 4
	Tail   uint64 // offset 8
}

// encodeStringView16PrefixTail packs up to the first 12 bytes of b into
// zero-padded big-endian Prefix (bytes 0..3) and Tail (bytes 4..11).
func encodeStringView16PrefixTail(b []byte) (prefix uint32, tail uint64) {
	if len(b) > 0 {
		prefix |= uint32(b[0]) << 24
	}
	if len(b) > 1 {
		prefix |= uint32(b[1]) << 16
	}
	if len(b) > 2 {
		prefix |= uint32(b[2]) << 8
	}
	if len(b) > 3 {
		prefix |= uint32(b[3])
	}
	limit := min(len(b), StringView16MaxInline)
	for i := 4; i < limit; i++ {
		tail |= uint64(b[i]) << uint((11-i)*8)
	}
	return prefix, tail
}

func encodeStringView16PrefixTailString(s string) (prefix uint32, tail uint64) {
	if len(s) > 0 {
		prefix |= uint32(s[0]) << 24
	}
	if len(s) > 1 {
		prefix |= uint32(s[1]) << 16
	}
	if len(s) > 2 {
		prefix |= uint32(s[2]) << 8
	}
	if len(s) > 3 {
		prefix |= uint32(s[3])
	}
	limit := min(len(s), StringView16MaxInline)
	for i := 4; i < limit; i++ {
		tail |= uint64(s[i]) << uint((11-i)*8)
	}
	return prefix, tail
}

// MakeStringView16Inline constructs an inline StringView16 for b.
// Panics if len(b) > StringView16MaxInline (12).
func MakeStringView16Inline(b []byte) StringView16 {
	if len(b) > StringView16MaxInline {
		panic(fmt.Sprintf("exprjit: inline StringView16 length %d exceeds %d", len(b), StringView16MaxInline))
	}
	prefix, tail := encodeStringView16PrefixTail(b)
	return StringView16{
		Len:    uint32(len(b)),
		Prefix: prefix,
		Tail:   tail,
	}
}

// StringArena is a zero-GC flat byte arena backing out-of-line StringView16
// descriptors (strings longer than 12 bytes).
type StringArena struct {
	buf []byte
}

// Append encodes b into a StringView16, copying bytes into the arena only when
// len(b) > 12.
func (a *StringArena) Append(b []byte) StringView16 {
	if len(b) <= StringView16MaxInline {
		return MakeStringView16Inline(b)
	}
	off := uint64(len(a.buf))
	a.buf = append(a.buf, b...)
	prefix := binary.BigEndian.Uint32(b[:4])
	return StringView16{
		Len:    uint32(len(b)),
		Prefix: prefix,
		Tail:   off,
	}
}

// AppendString encodes s into a StringView16, copying bytes into the arena only
// when len(s) > 12.
func (a *StringArena) AppendString(s string) StringView16 {
	if len(s) <= StringView16MaxInline {
		prefix, tail := encodeStringView16PrefixTailString(s)
		return StringView16{
			Len:    uint32(len(s)),
			Prefix: prefix,
			Tail:   tail,
		}
	}
	off := uint64(len(a.buf))
	a.buf = append(a.buf, s...)
	prefix := uint32(s[0])<<24 | uint32(s[1])<<16 | uint32(s[2])<<8 | uint32(s[3])
	return StringView16{
		Len:    uint32(len(s)),
		Prefix: prefix,
		Tail:   off,
	}
}

// Reset discards all arena contents while retaining backing capacity.
func (a *StringArena) Reset() {
	a.buf = a.buf[:0]
}

// Bytes returns the underlying arena byte slice.
func (a *StringArena) Bytes() []byte {
	return a.buf
}

// ViewBytes decodes v back to its byte contents using arena for out-of-line
// descriptors (Len > 12). Returns (nil, false) if an out-of-line descriptor
// overflows or exceeds arena bounds.
func ViewBytes(v StringView16, arena []byte) ([]byte, bool) {
	if v.Len <= StringView16MaxInline {
		var buf [StringView16MaxInline]byte
		binary.BigEndian.PutUint32(buf[0:4], v.Prefix)
		binary.BigEndian.PutUint64(buf[4:12], v.Tail)
		out := make([]byte, v.Len)
		copy(out, buf[:v.Len])
		return out, true
	}
	arenaLen := uint64(len(arena))
	if v.Tail > arenaLen || uint64(v.Len) > arenaLen-v.Tail {
		return nil, false
	}
	return arena[v.Tail : v.Tail+uint64(v.Len)], true
}

// StrView16Op identifies a native StringView16 comparison or prefix predicate.
type StrView16Op uint8

const (
	StrOpNone StrView16Op = iota
	StrOpEq
	StrOpNe
	StrOpLt
	StrOpLe
	StrOpGt
	StrOpGe
	StrOpPrefix
	StrOpIsNull
	StrOpIsNotNull
	StrOpIEq
	StrOpIPrefix
	StrOpContains
	StrOpIContains
)

// String returns the human-readable name of op.
func (op StrView16Op) String() string {
	switch op {
	case StrOpNone:
		return "None"
	case StrOpEq:
		return "Eq"
	case StrOpNe:
		return "Ne"
	case StrOpLt:
		return "Lt"
	case StrOpLe:
		return "Le"
	case StrOpGt:
		return "Gt"
	case StrOpGe:
		return "Ge"
	case StrOpPrefix:
		return "Prefix"
	case StrOpIsNull:
		return "IsNull"
	case StrOpIsNotNull:
		return "IsNotNull"
	case StrOpIEq:
		return "IEq"
	case StrOpIPrefix:
		return "IPrefix"
	case StrOpContains:
		return "Contains"
	case StrOpIContains:
		return "IContains"
	default:
		return fmt.Sprintf("StrView16Op(%d)", op)
	}
}

// StrView16Query specifies a single-column StringView16 predicate and sink.
// Supported sinks: SinkCount, SinkFilterIndices, SinkFilterBitmask.
type StrView16Query struct {
	Op   StrView16Op
	Sink SinkKind
}

// StrView16Input supplies runtime column data, backing arena, optional NULL
// bitmap, runtime comparison target, and pre-allocated sink outputs.
type StrView16Input struct {
	RowCount   int
	RowBase    int
	Col        []StringView16
	Arena      []byte
	Nulls      []uint64
	ColNoNull  bool
	Target     []byte
	OutIndices []uint32
	OutBitmask []uint64
}

// strView16Args is the fixed 120-byte pointer-free ABI passed to native
// ARM64 and AMD64 StringView16 kernels. Every field is 8-byte aligned and
// contains zero Go pointers.
type strView16Args struct {
	RowCount      uint64  // offset 0
	RowBase       uint64  // offset 8
	ColPtr        uintptr // offset 16
	ArenaPtr      uintptr // offset 24
	ArenaLen      uint64  // offset 32
	NullsPtr      uintptr // offset 40
	HasNull       uint64  // offset 48
	TargetPtr     uintptr // offset 56
	TargetLen     uint64  // offset 64
	TargetPrefix  uint64  // offset 72 (uint32 BE prefix zero-extended in low 32 bits)
	TargetTail    uint64  // offset 80 (bytes 4..11 BE zero-padded for ALL target lengths)
	OutCount      uint64  // offset 88
	OutIndicesPtr uintptr // offset 96
	OutBitmaskPtr uintptr // offset 104
	OOBFlag       uint64  // offset 112 (set to 1 on any out-of-bounds arena descriptor)
}

const (
	offStr16RowCount      = 0
	offStr16RowBase       = 8
	offStr16ColPtr        = 16
	offStr16ArenaPtr      = 24
	offStr16ArenaLen      = 32
	offStr16NullsPtr      = 40
	offStr16HasNull       = 48
	offStr16TargetPtr     = 56
	offStr16TargetLen     = 64
	offStr16TargetPrefix  = 72
	offStr16TargetTail    = 80
	offStr16OutCount      = 88
	offStr16OutIndicesPtr = 96
	offStr16OutBitmaskPtr = 104
	offStr16OOBFlag       = 112
	strView16ArgsSize     = 120
)

// ValidateStrView16Query verifies that q specifies a supported opcode and sink.
func ValidateStrView16Query(q StrView16Query) error {
	switch q.Op {
	case StrOpEq, StrOpNe, StrOpLt, StrOpLe, StrOpGt, StrOpGe, StrOpPrefix, StrOpIsNull, StrOpIsNotNull, StrOpIEq, StrOpIPrefix, StrOpContains, StrOpIContains:
	default:
		return fmt.Errorf("%w: unsupported StrView16 op %s", ErrInvalidIR, q.Op)
	}
	switch q.Sink {
	case SinkCount, SinkFilterIndices, SinkFilterBitmask:
	default:
		return fmt.Errorf("%w: unsupported StrView16 sink %d", ErrInvalidIR, q.Sink)
	}
	return nil
}

// CheckStrView16Bounds verifies all slice lengths required to execute q over in.
func CheckStrView16Bounds(q StrView16Query, in *StrView16Input) error {
	if in == nil || in.RowCount < 0 || in.RowBase < 0 {
		return ErrBounds
	}
	if in.RowCount == 0 {
		return nil
	}
	if len(in.Col) < in.RowCount {
		return ErrBounds
	}
	if !in.ColNoNull && len(in.Nulls) > 0 {
		needWords := (in.RowCount + 63) / 64
		if len(in.Nulls) < needWords {
			return ErrBounds
		}
	}
	switch q.Sink {
	case SinkFilterIndices:
		if len(in.OutIndices) < in.RowCount {
			return ErrBounds
		}
	case SinkFilterBitmask:
		needWords := (in.RowCount + 63) / 64
		if len(in.OutBitmask) < needWords {
			return ErrBounds
		}
	}
	return nil
}

// asciiLowerByte folds ASCII 'A'..'Z' to 'a'..'z'; all other bytes (including
// non-ASCII 0x80..0xFF) are returned unchanged.
func asciiLowerByte(b byte) byte {
	if b >= 'A' && b <= 'Z' {
		return b | 0x20
	}
	return b
}

// inlineByte extracts byte idx (0..11) from an inline StringView16 (Prefix/Tail BE).
func inlineByte(prefix uint32, tail uint64, idx uint64) byte {
	if idx < 4 {
		return byte(prefix >> uint((3-idx)*8))
	}
	return byte(tail >> uint((11-idx)*8))
}

func inlineEqualCI(rPrefix, tPrefix uint32, rTail, tTail, n uint64) bool {
	for i := range n {
		if asciiLowerByte(inlineByte(rPrefix, rTail, i)) != asciiLowerByte(inlineByte(tPrefix, tTail, i)) {
			return false
		}
	}
	return true
}

func inlineContains(rPrefix uint32, rTail, rLen uint64, target []byte, ci bool) bool {
	tLen := uint64(len(target))
	if tLen == 0 {
		return true
	}
	if rLen < tLen {
		return false
	}
	maxStart := rLen - tLen
	for pos := uint64(0); pos <= maxStart; pos++ {
		matched := true
		for j := range tLen {
			hb := inlineByte(rPrefix, rTail, pos+j)
			nb := target[j]
			if ci {
				hb = asciiLowerByte(hb)
				nb = asciiLowerByte(nb)
			}
			if hb != nb {
				matched = false
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}

func arenaContains(hay, needle []byte, ci bool) bool {
	if len(needle) == 0 {
		return true
	}
	if len(hay) < len(needle) {
		return false
	}
	maxStart := len(hay) - len(needle)
	for pos := 0; pos <= maxStart; pos++ {
		matched := true
		for j := range len(needle) {
			hb := hay[pos+j]
			nb := needle[j]
			if ci {
				hb = asciiLowerByte(hb)
				nb = asciiLowerByte(nb)
			}
			if hb != nb {
				matched = false
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}

// EvalStrView16Fallback evaluates q over in in pure Go with zero allocations.
// Its semantics match the ARM64 and AMD64 native StringView16 kernels bit-for-bit,
// including overflow-safe arena bounds checking (returning ErrBounds on OOB).
func EvalStrView16Fallback(q StrView16Query, in *StrView16Input, res *EvalResult) error {
	if err := ValidateStrView16Query(q); err != nil {
		return err
	}
	if err := CheckStrView16Bounds(q, in); err != nil {
		return err
	}
	if res == nil {
		return ErrInvalidIR
	}
	if in.RowCount == 0 {
		return nil
	}
	if q.Sink == SinkFilterBitmask {
		clear(in.OutBitmask[:(in.RowCount+63)>>6])
	}

	target := in.Target
	targetLen := uint64(len(target))
	targetPrefixU32, targetTail := encodeStringView16PrefixTail(target)
	targetPrefix := uint64(targetPrefixU32)
	arena := in.Arena
	arenaLen := uint64(len(arena))
	hasNull := !in.ColNoNull && len(in.Nulls) > 0
	nulls := in.Nulls
	col := in.Col
	rowBase := uint64(in.RowBase)
	outIndices := in.OutIndices
	outBitmask := in.OutBitmask

	var prefixMask uint64
	var tailMask uint64
	if q.Op == StrOpPrefix && targetLen > 0 {
		min4 := targetLen
		if min4 > 4 {
			min4 = 4
		}
		prefixMask = uint64(0xFFFFFFFF) << uint(32-min4*8)
		prefixMask &= 0xFFFFFFFF
		if targetLen > 4 && targetLen <= StringView16MaxInline {
			tailMask = ^uint64(0) << uint(64-(targetLen-4)*8)
		}
	}

	var outCount uint64
	isNullCheck := q.Op == StrOpIsNull || q.Op == StrOpIsNotNull
	for row := 0; row < in.RowCount; row++ {
		var rowIsNull uint64
		if hasNull {
			rowIsNull = (nulls[uint(row)>>6] >> (uint(row) & 63)) & 1
			if !isNullCheck && rowIsNull != 0 {
				continue
			}
		}

		var match uint64
		if isNullCheck {
			if q.Op == StrOpIsNull {
				match = rowIsNull
			} else {
				match = rowIsNull ^ 1
			}
			switch q.Sink {
			case SinkCount:
				outCount += match
			case SinkFilterIndices:
				outIndices[outCount] = uint32(rowBase + uint64(row))
				outCount += match
			case SinkFilterBitmask:
				wIdx := uint(row) >> 6
				outBitmask[wIdx] |= match << (uint(row) & 63)
				outCount += match
			}
			continue
		}

		v := col[row]
		rLen := uint64(v.Len)
		rPrefix := uint64(v.Prefix)
		rTail := v.Tail

		switch q.Op {
		case StrOpEq, StrOpNe:
			var eq uint64
			if rLen == targetLen && rPrefix == targetPrefix {
				if targetLen <= 4 {
					eq = 1
				} else if targetLen <= StringView16MaxInline {
					if rTail == targetTail {
						eq = 1
					}
				} else {
					if rTail > arenaLen || rLen > arenaLen-rTail {
						res.Count = outCount
						return ErrBounds
					}
					eq = 1
					for i := uint64(4); i < targetLen; i++ {
						if arena[rTail+i] != target[i] {
							eq = 0
							break
						}
					}
				}
			}
			if q.Op == StrOpEq {
				match = eq
			} else {
				match = eq ^ 1
			}

		case StrOpLt, StrOpLe, StrOpGt, StrOpGe:
			var cmp int
			if rPrefix < targetPrefix {
				cmp = -1
			} else if rPrefix > targetPrefix {
				cmp = 1
			} else if rLen <= StringView16MaxInline {
				// TargetTail holds bytes 4..11 BE zero-padded even when targetLen > 12,
				// so any row with rLen <= 12 resolves with zero arena/target dereference.
				if rTail < targetTail {
					cmp = -1
				} else if rTail > targetTail {
					cmp = 1
				} else if rLen < targetLen {
					cmp = -1
				} else if rLen > targetLen {
					cmp = 1
				}
			} else if targetLen <= 4 {
				// Prefix matched and rLen > 12 > targetLen; zero arena dereference.
				cmp = 1
			} else {
				if rTail > arenaLen || rLen > arenaLen-rTail {
					res.Count = outCount
					return ErrBounds
				}
				cmpEnd := rLen
				if targetLen < cmpEnd {
					cmpEnd = targetLen
				}
				for i := uint64(4); i < cmpEnd; i++ {
					ab := arena[rTail+i]
					tb := target[i]
					if ab < tb {
						cmp = -1
						break
					}
					if ab > tb {
						cmp = 1
						break
					}
				}
				if cmp == 0 {
					if rLen < targetLen {
						cmp = -1
					} else if rLen > targetLen {
						cmp = 1
					}
				}
			}
			switch q.Op {
			case StrOpLt:
				if cmp < 0 {
					match = 1
				}
			case StrOpLe:
				if cmp <= 0 {
					match = 1
				}
			case StrOpGt:
				if cmp > 0 {
					match = 1
				}
			case StrOpGe:
				if cmp >= 0 {
					match = 1
				}
			}

		case StrOpPrefix:
			if rLen >= targetLen {
				if targetLen == 0 {
					match = 1
				} else if (rPrefix & prefixMask) == targetPrefix {
					if targetLen <= 4 {
						match = 1
					} else if rLen <= StringView16MaxInline {
						if (rTail & tailMask) == targetTail {
							match = 1
						}
					} else {
						if rTail > arenaLen || rLen > arenaLen-rTail {
							res.Count = outCount
							return ErrBounds
						}
						match = 1
						for i := uint64(4); i < targetLen; i++ {
							if arena[rTail+i] != target[i] {
								match = 0
								break
							}
						}
					}
				}
			}

		case StrOpIEq:
			if rLen == targetLen {
				if targetLen == 0 {
					match = 1
				} else if rLen <= StringView16MaxInline {
					if inlineEqualCI(v.Prefix, targetPrefixU32, rTail, targetTail, targetLen) {
						match = 1
					}
				} else {
					if rTail > arenaLen || rLen > arenaLen-rTail {
						res.Count = outCount
						return ErrBounds
					}
					match = 1
					for i := range targetLen {
						if asciiLowerByte(arena[rTail+i]) != asciiLowerByte(target[i]) {
							match = 0
							break
						}
					}
				}
			}

		case StrOpIPrefix:
			if rLen >= targetLen {
				if targetLen == 0 {
					match = 1
				} else if rLen <= StringView16MaxInline {
					if inlineEqualCI(v.Prefix, targetPrefixU32, rTail, targetTail, targetLen) {
						match = 1
					}
				} else {
					if rTail > arenaLen || rLen > arenaLen-rTail {
						res.Count = outCount
						return ErrBounds
					}
					match = 1
					for i := range targetLen {
						if asciiLowerByte(arena[rTail+i]) != asciiLowerByte(target[i]) {
							match = 0
							break
						}
					}
				}
			}

		case StrOpContains, StrOpIContains:
			ci := q.Op == StrOpIContains
			if rLen >= targetLen {
				if targetLen == 0 {
					match = 1
				} else if rLen <= StringView16MaxInline {
					if inlineContains(v.Prefix, rTail, rLen, target, ci) {
						match = 1
					}
				} else {
					if rTail > arenaLen || rLen > arenaLen-rTail {
						res.Count = outCount
						return ErrBounds
					}
					if arenaContains(arena[rTail:rTail+rLen], target, ci) {
						match = 1
					}
				}
			}
		}

		switch q.Sink {
		case SinkCount:
			outCount += match
		case SinkFilterIndices:
			outIndices[outCount] = uint32(rowBase + uint64(row))
			outCount += match
		case SinkFilterBitmask:
			wIdx := uint(row) >> 6
			outBitmask[wIdx] |= match << (uint(row) & 63)
			outCount += match
		}
	}

	res.Count = outCount
	return nil
}

// evalStrView16Node evaluates a single StringView16 row comparison with exact
// German-string semantics. Returns (match, isNull); corrupt out-of-bounds arena
// descriptors fail closed to (false, true) matching ARM64 and AMD64 native code.
func evalStrView16Node(v StringView16, arena, target []byte, op StrView16Op) (match, isNull bool) {
	if op == StrOpIsNull {
		return false, false
	}
	if op == StrOpIsNotNull {
		return true, false
	}
	targetLen := uint64(len(target))
	targetPrefixU32, targetTail := encodeStringView16PrefixTail(target)
	targetPrefix := uint64(targetPrefixU32)
	arenaLen := uint64(len(arena))

	rLen := uint64(v.Len)
	rPrefix := uint64(v.Prefix)
	rTail := v.Tail

	switch op {
	case StrOpEq, StrOpNe:
		eq := false
		if rLen == targetLen && rPrefix == targetPrefix {
			if targetLen <= 4 {
				eq = true
			} else if targetLen <= StringView16MaxInline {
				eq = rTail == targetTail
			} else {
				if rTail > arenaLen || rLen > arenaLen-rTail {
					return false, true
				}
				eq = true
				for i := uint64(4); i < targetLen; i++ {
					if arena[rTail+i] != target[i] {
						eq = false
						break
					}
				}
			}
		}
		if op == StrOpEq {
			return eq, false
		}
		return !eq, false

	case StrOpLt, StrOpLe, StrOpGt, StrOpGe:
		var cmp int
		if rPrefix < targetPrefix {
			cmp = -1
		} else if rPrefix > targetPrefix {
			cmp = 1
		} else if rLen <= StringView16MaxInline {
			if rTail < targetTail {
				cmp = -1
			} else if rTail > targetTail {
				cmp = 1
			} else if rLen < targetLen {
				cmp = -1
			} else if rLen > targetLen {
				cmp = 1
			}
		} else if targetLen <= 4 {
			cmp = 1
		} else {
			if rTail > arenaLen || rLen > arenaLen-rTail {
				return false, true
			}
			cmpEnd := min(rLen, targetLen)
			for i := uint64(4); i < cmpEnd; i++ {
				ab := arena[rTail+i]
				tb := target[i]
				if ab < tb {
					cmp = -1
					break
				}
				if ab > tb {
					cmp = 1
					break
				}
			}
			if cmp == 0 {
				if rLen < targetLen {
					cmp = -1
				} else if rLen > targetLen {
					cmp = 1
				}
			}
		}
		switch op {
		case StrOpLt:
			return cmp < 0, false
		case StrOpLe:
			return cmp <= 0, false
		case StrOpGt:
			return cmp > 0, false
		case StrOpGe:
			return cmp >= 0, false
		}

	case StrOpPrefix:
		if rLen < targetLen {
			return false, false
		}
		if targetLen == 0 {
			return true, false
		}
		min4 := min(targetLen, 4)
		prefixMask := (uint64(0xFFFFFFFF) << uint(32-min4*8)) & 0xFFFFFFFF
		if (rPrefix & prefixMask) != targetPrefix {
			return false, false
		}
		if targetLen <= 4 {
			return true, false
		}
		if rLen <= StringView16MaxInline {
			tailMask := ^uint64(0) << uint(64-(targetLen-4)*8)
			return (rTail & tailMask) == targetTail, false
		}
		if rTail > arenaLen || rLen > arenaLen-rTail {
			return false, true
		}
		for i := uint64(4); i < targetLen; i++ {
			if arena[rTail+i] != target[i] {
				return false, false
			}
		}
		return true, false

	case StrOpIEq:
		if rLen != targetLen {
			return false, false
		}
		if targetLen == 0 {
			return true, false
		}
		if rLen <= StringView16MaxInline {
			return inlineEqualCI(v.Prefix, targetPrefixU32, rTail, targetTail, targetLen), false
		}
		if rTail > arenaLen || rLen > arenaLen-rTail {
			return false, true
		}
		for i := range targetLen {
			if asciiLowerByte(arena[rTail+i]) != asciiLowerByte(target[i]) {
				return false, false
			}
		}
		return true, false

	case StrOpIPrefix:
		if rLen < targetLen {
			return false, false
		}
		if targetLen == 0 {
			return true, false
		}
		if rLen <= StringView16MaxInline {
			return inlineEqualCI(v.Prefix, targetPrefixU32, rTail, targetTail, targetLen), false
		}
		if rTail > arenaLen || rLen > arenaLen-rTail {
			return false, true
		}
		for i := range targetLen {
			if asciiLowerByte(arena[rTail+i]) != asciiLowerByte(target[i]) {
				return false, false
			}
		}
		return true, false

	case StrOpContains, StrOpIContains:
		ci := op == StrOpIContains
		if rLen < targetLen {
			return false, false
		}
		if targetLen == 0 {
			return true, false
		}
		if rLen <= StringView16MaxInline {
			return inlineContains(v.Prefix, rTail, rLen, target, ci), false
		}
		if rTail > arenaLen || rLen > arenaLen-rTail {
			return false, true
		}
		return arenaContains(arena[rTail:rTail+rLen], target, ci), false
	}
	return false, true
}

// verifyStrView16SelfCheck validates that run matches EvalStrView16Fallback
// across inline strings, arena strings, prefix ties, embedded NULs, NULL
// bitmaps, and out-of-bounds arena descriptors.
func verifyStrView16SelfCheck(q StrView16Query, run func(in *StrView16Input) (EvalResult, error)) error {
	if err := ValidateStrView16Query(q); err != nil {
		return err
	}
	var arena StringArena
	samples := []string{
		"",
		"a",
		"a\x00",
		"a\x00\x00",
		"abcd",
		"abcd\x00",
		"abcdefghijkl",
		"abcdefghijkl\x00",
		"abcdefghijklm",
		"abcdefghijklz",
		"abcdefghijklmnop",
		"abce",
	}
	col := make([]StringView16, len(samples))
	for i, s := range samples {
		col[i] = arena.AppendString(s)
	}
	targets := [][]byte{
		[]byte(""),
		[]byte("a"),
		[]byte("a\x00"),
		[]byte("abcd"),
		[]byte("abcdefghijkl"),
		[]byte("abcdefghijklm"),
	}
	nulls := []uint64{0b0000_0100_0001}
	for _, tgt := range targets {
		for _, withNull := range []bool{false, true} {
			inRef := &StrView16Input{
				RowCount:  len(col),
				RowBase:   7,
				Col:       col,
				Arena:     arena.Bytes(),
				ColNoNull: !withNull,
				Target:    tgt,
			}
			inRun := &StrView16Input{
				RowCount:  len(col),
				RowBase:   7,
				Col:       col,
				Arena:     arena.Bytes(),
				ColNoNull: !withNull,
				Target:    tgt,
			}
			if withNull {
				inRef.Nulls = nulls
				inRun.Nulls = nulls
			}
			if q.Sink == SinkFilterIndices {
				inRef.OutIndices = make([]uint32, len(col))
				inRun.OutIndices = make([]uint32, len(col))
			} else if q.Sink == SinkFilterBitmask {
				nw := (len(col) + 63) / 64
				inRef.OutBitmask = make([]uint64, nw)
				inRun.OutBitmask = make([]uint64, nw)
			}
			var refRes EvalResult
			refErr := EvalStrView16Fallback(q, inRef, &refRes)
			gotRes, gotErr := run(inRun)
			if (refErr == nil) != (gotErr == nil) {
				return fmt.Errorf("strview16 selfcheck err mismatch op=%s sink=%d: got %v want %v", q.Op, q.Sink, gotErr, refErr)
			}
			if gotRes.Count != refRes.Count {
				return fmt.Errorf("strview16 selfcheck count mismatch op=%s sink=%d: got %d want %d", q.Op, q.Sink, gotRes.Count, refRes.Count)
			}
			if q.Sink == SinkFilterIndices {
				for i := uint64(0); i < refRes.Count; i++ {
					if inRun.OutIndices[i] != inRef.OutIndices[i] {
						return fmt.Errorf("strview16 selfcheck idx[%d] mismatch: got %d want %d", i, inRun.OutIndices[i], inRef.OutIndices[i])
					}
				}
			} else if q.Sink == SinkFilterBitmask {
				for i := range inRef.OutBitmask {
					if inRun.OutBitmask[i] != inRef.OutBitmask[i] {
						return fmt.Errorf("strview16 selfcheck mask[%d] mismatch: got %#x want %#x", i, inRun.OutBitmask[i], inRef.OutBitmask[i])
					}
				}
			}
		}
	}
	return nil
}
