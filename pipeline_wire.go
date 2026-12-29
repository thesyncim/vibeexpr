package exprjit

import (
	"encoding/binary"
	"math"
	"strconv"

	"github.com/thesyncim/vibekit/fastconv"
)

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
		case WireColInt64, WireColBool:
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
