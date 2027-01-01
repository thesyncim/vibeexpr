package exprjit

import (
	"encoding/binary"
	"math"
	"strconv"

	"github.com/thesyncim/vibekit/fastconv"
)

// WireColStrView16 selects a German-style 16-byte StringView16 column for
// zero-copy PGv3 DataRow ('D') binary encoding (inline bytes <= 12 straight
// from the descriptor, out-of-line bytes from the shared arena).
const WireColStrView16 PipelineWireColKind = WireColBytes + 1

// WireColInt4 emits int64 values as 4-byte big-endian PGv3 INT4 (OID 23) binary cells.
const WireColInt4 PipelineWireColKind = WireColStrView16 + 1

// WireColInt2 emits int64 values as 2-byte big-endian PGv3 INT2 (OID 21) binary cells.
const WireColInt2 PipelineWireColKind = WireColStrView16 + 2

// WireColUUID16 emits a 128-bit UUID split across Cols[c] (high 64 bits) and
// UUIDLoCols[c] (low 64 bits) as a 16-byte big-endian PGv3 UUID (OID 2950) binary cell.
const WireColUUID16 PipelineWireColKind = WireColInt2 + 1

// WireColUUID16Biased emits a sign-biased ordered-comparison 128-bit UUID split
// across Cols[c] and UUIDLoCols[c], XORing bit 63 on both 64-bit halves to emit
// an exact 16-byte big-endian PGv3 UUID (OID 2950) binary cell without copying.
const WireColUUID16Biased PipelineWireColKind = WireColUUID16 + 1

// PGEpochUnixMicros is the offset in microseconds between the Unix epoch
// (1970-01-01 00:00:00 UTC) and the PostgreSQL epoch (2000-01-01 00:00:00 UTC).
const PGEpochUnixMicros int64 = 946_684_800_000_000

// WireColInt64Text emits int64 values as PGv3 text-format (format code 0)
// length-prefixed ASCII decimal cells (5..24 bytes: be32(len) + digits).
const WireColInt64Text PipelineWireColKind = WireColUUID16Biased + 1

// WireColBoolText emits int64 boolean values (0 = false, non-zero = true)
// as 5-byte PGv3 text-format cells (\x00\x00\x00\x01f or \x00\x00\x00\x01t).
const WireColBoolText PipelineWireColKind = WireColInt64Text + 1

// WireColTimestamp64 emits int64 Unix microsecond timestamps as 12-byte PGv3
// binary TIMESTAMP/TIMESTAMPTZ cells (be32(8) + be64(unixMicros - PGEpochUnixMicros)).
const WireColTimestamp64 PipelineWireColKind = WireColBoolText + 1

func appendPGInt32Bin(dst []byte, v int64) []byte {
	u := uint32(int32(v))
	return append(dst, 0, 0, 0, 4, byte(u>>24), byte(u>>16), byte(u>>8), byte(u))
}

func appendPGInt16Bin(dst []byte, v int64) []byte {
	u := uint16(int16(v))
	return append(dst, 0, 0, 0, 2, byte(u>>8), byte(u))
}

func beginDataRow(dst []byte, numCols uint16) (out []byte, start int) {
	start = len(dst)
	out = append(dst, 'D', 0, 0, 0, 0, byte(numCols>>8), byte(numCols))
	return out, start
}

func finishDataRow(dst []byte, start int) []byte {
	binary.BigEndian.PutUint32(dst[start+1:start+5], uint32(len(dst)-start-1))
	return dst
}

func appendPGNull(dst []byte) []byte {
	return append(dst, 0xff, 0xff, 0xff, 0xff)
}

func appendPGBoolText(dst []byte, v bool) []byte {
	if v {
		return append(dst, 0, 0, 0, 1, 't')
	}
	return append(dst, 0, 0, 0, 1, 'f')
}

func appendPGBoolBin(dst []byte, v bool) []byte {
	if v {
		return append(dst, 0, 0, 0, 1, 1)
	}
	return append(dst, 0, 0, 0, 1, 0)
}

func appendPGInt64Bin(dst []byte, v int64) []byte {
	return append(dst, 0, 0, 0, 8,
		byte(v>>56), byte(v>>48), byte(v>>40), byte(v>>32),
		byte(v>>24), byte(v>>16), byte(v>>8), byte(v))
}

func appendPGInt64Text(dst []byte, v int64) []byte {
	at := len(dst)
	dst = fastconv.AppendInt64(append(dst, 0, 0, 0, 0), v)
	binary.BigEndian.PutUint32(dst[at:at+4], uint32(len(dst)-at-4))
	return dst
}

func appendPGFloat64Text(dst []byte, v float64) []byte {
	at := len(dst)
	dst = append(dst, 0, 0, 0, 0)
	switch abs := math.Abs(v); {
	case v != v:
		dst = append(dst, "NaN"...)
	case abs > math.MaxFloat64:
		if v < 0 {
			dst = append(dst, '-')
		}
		dst = append(dst, "Infinity"...)
	default:
		fmtByte := byte('e')
		if abs >= 1e-4 && abs < 1e15 || abs == 0 {
			fmtByte = 'f'
		}
		dst = strconv.AppendFloat(dst, v, fmtByte, -1, 64)
	}
	binary.BigEndian.PutUint32(dst[at:at+4], uint32(len(dst)-at-4))
	return dst
}

func appendPGFloat64Bin(dst []byte, v float64) []byte {
	u := math.Float64bits(v)
	return append(dst, 0, 0, 0, 8,
		byte(u>>56), byte(u>>48), byte(u>>40), byte(u>>32),
		byte(u>>24), byte(u>>16), byte(u>>8), byte(u))
}

func appendPGBytes(dst []byte, b []byte) []byte {
	n := uint32(len(b))
	dst = append(dst, byte(n>>24), byte(n>>16), byte(n>>8), byte(n))
	return append(dst, b...)
}

// appendPGStrView16 appends a PGv3 binary length-prefixed StringView16 value
// directly into dst with zero heap allocations. Inline strings (<= 12 bytes)
// are decoded straight from v.Prefix and v.Tail; out-of-line strings (> 12
// bytes) are copied zero-intermediate from arena after overflow-safe bounds
// validation (returning ErrBounds on violation).
func appendPGStrView16(dst []byte, v StringView16, arena []byte) ([]byte, error) {
	sLen := uint64(v.Len)
	if sLen <= StringView16MaxInline {
		var inline [StringView16MaxInline]byte
		binary.BigEndian.PutUint32(inline[0:4], v.Prefix)
		binary.BigEndian.PutUint64(inline[4:12], v.Tail)
		dst = append(dst, byte(v.Len>>24), byte(v.Len>>16), byte(v.Len>>8), byte(v.Len))
		return append(dst, inline[:v.Len]...), nil
	}
	arenaLen := uint64(len(arena))
	if v.Tail > arenaLen || sLen > arenaLen-v.Tail {
		return dst, ErrBounds
	}
	dst = append(dst, byte(v.Len>>24), byte(v.Len>>16), byte(v.Len>>8), byte(v.Len))
	return append(dst, arena[v.Tail:v.Tail+sLen]...), nil
}

// appendPGStrView16Into writes a PGv3 binary length-prefixed StringView16
// value into fixed-capacity dst starting at pos with zero heap allocations and
// strict overflow-safe destination and arena bounds checks.
func appendPGStrView16Into(dst []byte, pos int, v StringView16, arena []byte) (int, error) {
	sLen := uint64(v.Len)
	need := 4 + sLen
	if uint64(pos) > uint64(len(dst)) || need > uint64(len(dst))-uint64(pos) {
		return pos, ErrBounds
	}
	if sLen <= StringView16MaxInline {
		var inline [StringView16MaxInline]byte
		binary.BigEndian.PutUint32(inline[0:4], v.Prefix)
		binary.BigEndian.PutUint64(inline[4:12], v.Tail)
		binary.BigEndian.PutUint32(dst[pos:pos+4], v.Len)
		copy(dst[pos+4:pos+4+int(v.Len)], inline[:v.Len])
		return pos + int(need), nil
	}
	arenaLen := uint64(len(arena))
	if v.Tail > arenaLen || sLen > arenaLen-v.Tail {
		return pos, ErrBounds
	}
	binary.BigEndian.PutUint32(dst[pos:pos+4], v.Len)
	copy(dst[pos+4:pos+int(need)], arena[v.Tail:v.Tail+sLen])
	return pos + int(need), nil
}

// validateWireCols checks upfront that every projected wire column and
// optional NULL bitmap covers cols.RowCount, so inner emission loops skip
// per-row bounds errors.
func (cols *PipelineCols) validateWireCols(wireCols []PipelineWireCol) error {
	rowCount := cols.RowCount
	if rowCount == 0 {
		return nil
	}
	needWords := (rowCount + 63) >> 6
	for _, wc := range wireCols {
		c := wc.ColIdx
		if c < 0 || c >= MaxCols {
			return ErrBounds
		}
		switch wc.Kind {
		case WireColInt64, WireColInt4, WireColInt2, WireColBool:
			if len(cols.Cols[c]) < rowCount {
				return ErrBounds
			}
		case WireColFloat64:
			if len(cols.F64Cols[c]) < rowCount {
				return ErrBounds
			}
		case WireColBytes:
			if len(cols.BytesCols[c]) < rowCount {
				return ErrBounds
			}
		case WireColStrView16, WireColUUID16, WireColUUID16Biased,
			WireColInt64Text, WireColBoolText, WireColTimestamp64:
			return ErrUnsupported
		default:
			return ErrInvalidIR
		}
		if len(cols.ColNulls[c]) > 0 && len(cols.ColNulls[c]) < needWords {
			return ErrBounds
		}
	}
	return nil
}

// appendWireRowsNoNull emits PGv3 DataRow ('D') frames directly into
// dst for dense NOT-NULL projected columns with zero heap allocations when dst
// has spare capacity.
func (cols *PipelineCols) appendWireRowsNoNull(dst []byte, wireCols []PipelineWireCol, indices []uint32) []byte {
	numCols := uint16(len(wireCols))
	for _, rawIdx := range indices {
		r := int(rawIdx)
		var start int
		dst, start = beginDataRow(dst, numCols)
		for _, wc := range wireCols {
			c := wc.ColIdx
			switch wc.Kind {
			case WireColInt64:
				v := cols.Cols[c][r]
				if wc.Binary {
					dst = appendPGInt64Bin(dst, v)
				} else {
					dst = appendPGInt64Text(dst, v)
				}
			case WireColInt4:
				v := cols.Cols[c][r]
				if wc.Binary {
					dst = appendPGInt32Bin(dst, v)
				} else {
					dst = appendPGInt64Text(dst, int64(int32(v)))
				}
			case WireColInt2:
				v := cols.Cols[c][r]
				if wc.Binary {
					dst = appendPGInt16Bin(dst, v)
				} else {
					dst = appendPGInt64Text(dst, int64(int16(v)))
				}
			case WireColFloat64:
				v := cols.F64Cols[c][r]
				if wc.Binary {
					dst = appendPGFloat64Bin(dst, v)
				} else {
					dst = appendPGFloat64Text(dst, v)
				}
			case WireColBool:
				v := cols.Cols[c][r] != 0
				if wc.Binary {
					dst = appendPGBoolBin(dst, v)
				} else {
					dst = appendPGBoolText(dst, v)
				}
			case WireColBytes:
				dst = appendPGBytes(dst, cols.BytesCols[c][r])
			}
		}
		dst = finishDataRow(dst, start)
	}
	return dst
}

// appendWireRowsNulls emits PGv3 DataRow ('D') frames directly into dst
// honoring per-column LSB-first 64-bit NULL bitmaps (1 = SQL NULL).
func (cols *PipelineCols) appendWireRowsNulls(dst []byte, wireCols []PipelineWireCol, indices []uint32) []byte {
	numCols := uint16(len(wireCols))
	for _, rawIdx := range indices {
		r := int(rawIdx)
		wordIdx := r >> 6
		bitMask := uint64(1) << (uint(r) & 63)
		var start int
		dst, start = beginDataRow(dst, numCols)
		for _, wc := range wireCols {
			c := wc.ColIdx
			nulls := cols.ColNulls[c]
			if len(nulls) > 0 && (nulls[wordIdx]&bitMask) != 0 {
				dst = appendPGNull(dst)
				continue
			}
			switch wc.Kind {
			case WireColInt64:
				v := cols.Cols[c][r]
				if wc.Binary {
					dst = appendPGInt64Bin(dst, v)
				} else {
					dst = appendPGInt64Text(dst, v)
				}
			case WireColInt4:
				v := cols.Cols[c][r]
				if wc.Binary {
					dst = appendPGInt32Bin(dst, v)
				} else {
					dst = appendPGInt64Text(dst, int64(int32(v)))
				}
			case WireColInt2:
				v := cols.Cols[c][r]
				if wc.Binary {
					dst = appendPGInt16Bin(dst, v)
				} else {
					dst = appendPGInt64Text(dst, int64(int16(v)))
				}
			case WireColFloat64:
				v := cols.F64Cols[c][r]
				if wc.Binary {
					dst = appendPGFloat64Bin(dst, v)
				} else {
					dst = appendPGFloat64Text(dst, v)
				}
			case WireColBool:
				v := cols.Cols[c][r] != 0
				if wc.Binary {
					dst = appendPGBoolBin(dst, v)
				} else {
					dst = appendPGBoolText(dst, v)
				}
			case WireColBytes:
				dst = appendPGBytes(dst, cols.BytesCols[c][r])
			}
		}
		dst = finishDataRow(dst, start)
	}
	return dst
}
