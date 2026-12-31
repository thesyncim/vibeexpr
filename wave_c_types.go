package exprjit

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"math/bits"

	"github.com/thesyncim/vibeexpr/jsonb"
)

// Wave C limits keep batchArgs compact, 8-byte aligned, and statically verifiable.
const (
	MaxFSSTCols      = 4
	MaxJSONBCols     = 4
	MaxRLECols       = 4
	MaxByteSliceCols = 2
	FSSTEscapeCode   = 255
	ByteSlicePlanes  = 8
)

var (
	// ErrFSSTInvalid reports a malformed FSST table, offset vector, or payload.
	ErrFSSTInvalid = errors.New("exprjit: invalid FSST column descriptor")
	// ErrRLEInvalid reports a malformed RLE column descriptor.
	ErrRLEInvalid = errors.New("exprjit: invalid RLE column descriptor")
	// ErrByteSliceInvalid reports a malformed ByteSlice column descriptor.
	ErrByteSliceInvalid = errors.New("exprjit: invalid ByteSlice column descriptor")
)

// FSSTTable holds a compact 255-entry FSST symbol table (code 255 is the raw
// escape byte). Symbols are packed little-endian into Syms so comparisons and
// inline decoding operate on registers with zero allocations.
type FSSTTable struct {
	Syms    [256]uint64
	Lens    [256]uint8
	NumSyms int
}

// FSSTCol represents a borrowed compressed string column encoded with Table.
// Offsets has length RowCount+1 with non-decreasing byte offsets into Data.
type FSSTCol struct {
	Table   *FSSTTable
	Data    []byte
	Offsets []uint32
}

// FSSTPattern is a precompiled literal/prefix for zero-decompression matching.
// When Direct is true, every byte in Compressed is uniquely encoded (no
// ambiguous multi-byte overlap), so exact equality checks compare raw
// compressed bytes directly and prefix checks compare the leading bytes.
type FSSTPattern struct {
	Literal    []byte
	Compressed []byte
	Direct     bool
}

// CompileFSSTPattern prepares lit for fast matching against table.
// For exact equality or prefix matching, it greedily encodes lit using the
// longest matching symbol in table. Direct is true when no encoded symbol
// stops strictly inside a single literal boundary ambiguity (checked strictly).
func CompileFSSTPattern(table *FSSTTable, lit []byte) FSSTPattern {
	pat := FSSTPattern{Literal: append([]byte(nil), lit...)}
	if table == nil || table.NumSyms <= 0 || len(lit) == 0 {
		return pat
	}
	var comp []byte
	direct := true
	for i := 0; i < len(lit); {
		bestCode := -1
		bestLen := 0
		for c := 0; c < table.NumSyms && c < FSSTEscapeCode; c++ {
			l := int(table.Lens[c])
			if l <= bestLen || l == 0 || i+l > len(lit) {
				continue
			}
			if fsstSymMatches(table.Syms[c], l, lit[i:i+l]) {
				bestCode = c
				bestLen = l
			}
		}
		if bestCode < 0 {
			comp = append(comp, FSSTEscapeCode, lit[i])
			i++
			direct = false
			continue
		}
		comp = append(comp, byte(bestCode))
		i += bestLen
	}
	pat.Compressed = comp
	pat.Direct = direct && len(comp) > 0
	return pat
}

func fsstSymMatches(sym uint64, length int, raw []byte) bool {
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], sym)
	return bytes.Equal(buf[:length], raw)
}

// EncodeFSST compresses rows using table into a contiguous FSSTCol.
func EncodeFSST(table *FSSTTable, rows [][]byte) FSSTCol {
	offsets := make([]uint32, len(rows)+1)
	data := make([]byte, 0, len(rows)*8)
	for r, src := range rows {
		offsets[r] = uint32(len(data))
		for i := 0; i < len(src); {
			bestCode := -1
			bestLen := 0
			if table != nil {
				for c := 0; c < table.NumSyms && c < FSSTEscapeCode; c++ {
					l := int(table.Lens[c])
					if l <= bestLen || l == 0 || i+l > len(src) {
						continue
					}
					if fsstSymMatches(table.Syms[c], l, src[i:i+l]) {
						bestCode = c
						bestLen = l
					}
				}
			}
			if bestCode < 0 {
				data = append(data, FSSTEscapeCode, src[i])
				i++
			} else {
				data = append(data, byte(bestCode))
				i += bestLen
			}
		}
	}
	offsets[len(rows)] = uint32(len(data))
	return FSSTCol{Table: table, Data: data, Offsets: offsets}
}

// evalFSSTMatch checks exact equality (prefix==false) or prefix match
// (prefix==true) for row r without allocating. It uses raw compressed-byte
// fast matching when pat.Direct holds and the row contains no escape boundary,
// falling back to exact streaming symbol comparison otherwise.
func evalFSSTMatch(col FSSTCol, pat FSSTPattern, row int, prefix bool) bool {
	if row < 0 || row+1 >= len(col.Offsets) {
		return false
	}
	start, end := int(col.Offsets[row]), int(col.Offsets[row+1])
	if start < 0 || end < start || end > len(col.Data) {
		return false
	}
	comp := col.Data[start:end]
	if len(pat.Literal) == 0 {
		return prefix || len(comp) == 0
	}
	t := col.Table
	if t == nil {
		return false
	}
	if pat.Direct && len(comp) >= len(pat.Compressed) {
		if !prefix && len(comp) == len(pat.Compressed) && bytes.Equal(comp, pat.Compressed) {
			return true
		}
		if prefix && bytes.HasPrefix(comp, pat.Compressed) {
			return true
		}
	}
	// Exact streaming symbol-by-symbol comparison (zero heap allocation).
	pos := 0
	lit := pat.Literal
	var symBuf [8]byte
	for i := 0; i < len(comp); i++ {
		code := comp[i]
		if code == FSSTEscapeCode {
			if i+1 >= len(comp) {
				return false
			}
			i++
			if pos >= len(lit) {
				return prefix
			}
			if comp[i] != lit[pos] {
				return false
			}
			pos++
			continue
		}
		l := int(t.Lens[code])
		if l == 0 {
			return false
		}
		binary.LittleEndian.PutUint64(symBuf[:], t.Syms[code])
		for k := 0; k < l; k++ {
			if pos >= len(lit) {
				return prefix
			}
			if symBuf[k] != lit[pos] {
				return false
			}
			pos++
		}
		if prefix && pos == len(lit) {
			return true
		}
	}
	return pos == len(lit)
}

// JSONBCol represents a borrowed column of vibeexpr/jsonb binary documents.
// Offsets has length RowCount+1 with non-decreasing byte offsets into Data.
type JSONBCol struct {
	Data    []byte
	Offsets []uint32
}

// evalJSONBValue returns the encoded sub-value for key in row, or false when
// missing/out-of-bounds/non-object. Zero heap allocations.
func evalJSONBValue(col JSONBCol, row int, key []byte) (jsonb.Value, bool) {
	if row < 0 || row+1 >= len(col.Offsets) {
		return nil, false
	}
	start, end := int(col.Offsets[row]), int(col.Offsets[row+1])
	if start < 0 || end < start || end > len(col.Data) {
		return nil, false
	}
	val, ok := jsonbLookupInline(col.Data[start:end], key)
	if !ok {
		return nil, false
	}
	return jsonb.Value(val), true
}

func evalJSONBGetI64(col JSONBCol, row int, key []byte) (int64, bool) {
	v, ok := evalJSONBValue(col, row, key)
	if !ok {
		return 0, false
	}
	return v.Int64()
}

func evalJSONBGetF64(col JSONBCol, row int, key []byte) (float64, bool) {
	v, ok := evalJSONBValue(col, row, key)
	if !ok {
		return 0, false
	}
	return v.Float64()
}

func evalJSONBHasKey(col JSONBCol, row int, key []byte) bool {
	if row < 0 || row+1 >= len(col.Offsets) {
		return false
	}
	start, end := int(col.Offsets[row]), int(col.Offsets[row+1])
	if start < 0 || end < start || end > len(col.Data) {
		return false
	}
	_, ok := jsonbLookupInline(col.Data[start:end], key)
	return ok
}

func evalJSONBTypeOf(col JSONBCol, row int, key []byte) int64 {
	if row < 0 || row+1 >= len(col.Offsets) {
		return JSONBTypeMissing
	}
	start, end := int(col.Offsets[row]), int(col.Offsets[row+1])
	if start < 0 || end < start || end > len(col.Data) {
		return JSONBTypeMissing
	}
	sub, ok := jsonbLookupInline(col.Data[start:end], key)
	if !ok {
		return JSONBTypeMissing
	}
	return jsonbDecodeTypeOfInline(sub)
}

func evalJSONBGetBool(col JSONBCol, row int, key []byte) (int64, bool) {
	if row < 0 || row+1 >= len(col.Offsets) {
		return 0, false
	}
	start, end := int(col.Offsets[row]), int(col.Offsets[row+1])
	if start < 0 || end < start || end > len(col.Data) {
		return 0, false
	}
	sub, ok := jsonbLookupInline(col.Data[start:end], key)
	if !ok {
		return 0, false
	}
	return jsonbDecodeBoolInline(sub)
}

func evalJSONBStrEq(col JSONBCol, row int, key, target []byte) (match bool, ok bool) {
	if row < 0 || row+1 >= len(col.Offsets) {
		return false, false
	}
	start, end := int(col.Offsets[row]), int(col.Offsets[row+1])
	if start < 0 || end < start || end > len(col.Data) {
		return false, false
	}
	sub, found := jsonbLookupInline(col.Data[start:end], key)
	if !found {
		return false, false
	}
	s, isStr := jsonbDecodeStrInline(sub)
	if !isStr {
		return false, false
	}
	return bytes.Equal(s, target), true
}

func evalJSONBStrPrefix(col JSONBCol, row int, key, target []byte) (match bool, ok bool) {
	if row < 0 || row+1 >= len(col.Offsets) {
		return false, false
	}
	start, end := int(col.Offsets[row]), int(col.Offsets[row+1])
	if start < 0 || end < start || end > len(col.Data) {
		return false, false
	}
	sub, found := jsonbLookupInline(col.Data[start:end], key)
	if !found {
		return false, false
	}
	s, isStr := jsonbDecodeStrInline(sub)
	if !isStr {
		return false, false
	}
	return bytes.HasPrefix(s, target), true
}

// evalJSONBGetStrView16 extracts key as a German string StringView16. Short
// strings (<= 12 bytes) are inlined directly with zero arena dependency.
func evalJSONBGetStrView16(col JSONBCol, row int, key []byte) (StringView16, bool) {
	v, ok := evalJSONBValue(col, row, key)
	if !ok {
		return StringView16{}, false
	}
	s, ok := v.Str()
	if !ok {
		return StringView16{}, false
	}
	prefix, tail := encodeStringView16PrefixTail(s)
	if len(s) > StringView16MaxInline {
		tail = 0
	}
	return StringView16{Len: uint32(len(s)), Prefix: prefix, Tail: tail}, true
}

// MakeInlineStringView16 packs a string of length <= 12 into a self-contained
// StringView16 without touching any StringArena.
func MakeInlineStringView16(s []byte) StringView16 {
	if len(s) > StringView16MaxInline {
		s = s[:StringView16MaxInline]
	}
	prefix, tail := encodeStringView16PrefixTail(s)
	return StringView16{Len: uint32(len(s)), Prefix: prefix, Tail: tail}
}

// RLECol represents a borrowed run-length encoded int64 column.
// Values and RunLens have equal length NumRuns; sum(RunLens) == TotalRows.
type RLECol struct {
	Values    []int64
	RunLens   []uint32
	TotalRows int
}

// Validate checks RLECol invariants in O(numRuns).
func (c RLECol) Validate() error {
	if len(c.Values) != len(c.RunLens) || c.TotalRows < 0 {
		return ErrRLEInvalid
	}
	var sum uint64
	for _, rl := range c.RunLens {
		if rl == 0 {
			return ErrRLEInvalid
		}
		sum += uint64(rl)
	}
	if int(sum) != c.TotalRows || sum > math.MaxInt {
		return ErrRLEInvalid
	}
	return nil
}

// EvalRLEAgg computes COUNT, SUM (with exact int64 overflow detection), MIN,
// and MAX directly over runs in O(numRuns) instead of O(totalRows).
// Optional nulls (LSB-first bitmap over rows) are honored exactly.
func EvalRLEAgg(col RLECol, nulls []uint64) (res EvalResult, overflow bool, err error) {
	if err = col.Validate(); err != nil {
		return res, false, err
	}
	rowBase := 0
	for i, val := range col.Values {
		rl := int(col.RunLens[i])
		valid := uint64(rl)
		if len(nulls) > 0 {
			valid = countValidBits(nulls, rowBase, rl)
		}
		rowBase += rl
		if valid == 0 {
			continue
		}
		res.Count += valid
		if !res.HasMin {
			res.Min, res.Max, res.HasMin = val, val, true
		} else {
			if val < res.Min {
				res.Min = val
			}
			if val > res.Max {
				res.Max = val
			}
		}
		// Exact signed overflow check for val * valid and res.Sum + prod.
		hi, lo := bits.Mul64(uint64(val), valid)
		if val < 0 {
			// Two's complement signed-by-unsigned upper word correction.
			hi -= valid
		}
		prod := int64(lo)
		signExt := uint64(prod >> 63)
		if hi != signExt {
			overflow = true
		}
		next := res.Sum + prod
		if ((res.Sum ^ prod) >= 0) && ((res.Sum ^ next) < 0) {
			overflow = true
		}
		res.Sum = next
	}
	return res, overflow, nil
}

func countValidBits(nulls []uint64, start, length int) uint64 {
	var nullCount uint64
	end := start + length
	for r := start; r < end; {
		w := r >> 6
		if w >= len(nulls) {
			break
		}
		bit := uint(r & 63)
		take := min(64-int(bit), end-r)
		mask := uint64(math.MaxUint64)
		if take < 64 {
			mask = (uint64(1) << uint(take)) - 1
		}
		nullCount += uint64(bits.OnesCount64((nulls[w] >> bit) & mask))
		r += take
	}
	return uint64(length) - nullCount
}

// evalRLERow returns the value at logical row index r (used by interpreter).
func evalRLERow(col RLECol, r int) (int64, bool) {
	if r < 0 || r >= col.TotalRows {
		return 0, false
	}
	acc := 0
	for i, rl := range col.RunLens {
		next := acc + int(rl)
		if r < next {
			return col.Values[i], true
		}
		acc = next
	}
	return 0, false
}

// ByteSliceCol stores NumRows 64-bit values vertically across 8 MSB-first byte
// planes (Planes[7] is the MSB, Planes[0] is the LSB). Signed int64 values are
// stored order-preserving via XOR with 1<<63 (sign bit flip).
type ByteSliceCol struct {
	Planes  [ByteSlicePlanes][]byte
	NumRows int
	Signed  bool
}

// EncodeByteSliceInt64 transposes src into 8 order-preserving MSB-first planes.
func EncodeByteSliceInt64(src []int64) ByteSliceCol {
	n := len(src)
	var col ByteSliceCol
	col.NumRows = n
	col.Signed = true
	for p := range ByteSlicePlanes {
		col.Planes[p] = make([]byte, n)
	}
	const signBit = uint64(1) << 63
	for r, v := range src {
		u := uint64(v) ^ signBit
		for p := range ByteSlicePlanes {
			col.Planes[p][r] = byte(u >> uint(p*8))
		}
	}
	return col
}

// EncodeByteSliceUint64 transposes src into 8 MSB-first planes.
func EncodeByteSliceUint64(src []uint64) ByteSliceCol {
	n := len(src)
	var col ByteSliceCol
	col.NumRows = n
	for p := range ByteSlicePlanes {
		col.Planes[p] = make([]byte, n)
	}
	for r, u := range src {
		for p := range ByteSlicePlanes {
			col.Planes[p][r] = byte(u >> uint(p*8))
		}
	}
	return col
}

// DecodeByteSliceRow reconstructs the raw uint64 value at row r.
func (c ByteSliceCol) DecodeRow(r int) uint64 {
	var u uint64
	for p := range ByteSlicePlanes {
		u |= uint64(c.Planes[p][r]) << uint(p*8)
	}
	if c.Signed {
		u ^= uint64(1) << 63
	}
	return u
}

// Validate checks ByteSliceCol plane lengths.
func (c ByteSliceCol) Validate() error {
	if c.NumRows < 0 {
		return ErrByteSliceInvalid
	}
	for p := range ByteSlicePlanes {
		if len(c.Planes[p]) < c.NumRows {
			return ErrByteSliceInvalid
		}
	}
	return nil
}

// EvalByteSliceRange evaluates lo <= col <= hi (with optional inclusivity) using
// MSB-first vertical early-exit per 64-row block: once every row in a block is
// strictly decided (definitely matching or definitely rejected), lower byte
// planes are never read from RAM.
func EvalByteSliceRange(col ByteSliceCol, lo, hi uint64, loIncl, hiIncl bool, outMask []uint64) (uint64, error) {
	if err := col.Validate(); err != nil {
		return 0, err
	}
	nWords := (col.NumRows + 63) >> 6
	if len(outMask) < nWords {
		return 0, ErrBounds
	}
	if !loIncl {
		if lo == math.MaxUint64 {
			clear(outMask[:nWords])
			return 0, nil
		}
		lo++
	}
	if !hiIncl {
		if hi == 0 {
			clear(outMask[:nWords])
			return 0, nil
		}
		hi--
	}
	if lo > hi {
		clear(outMask[:nWords])
		return 0, nil
	}
	var loBytes, hiBytes [ByteSlicePlanes]byte
	for p := range ByteSlicePlanes {
		loBytes[p] = byte(lo >> uint(p*8))
		hiBytes[p] = byte(hi >> uint(p*8))
	}
	var total uint64
	for w := 0; w < nWords; w++ {
		base := w << 6
		span := min(64, col.NumRows-base)
		validMask := uint64(math.MaxUint64)
		if span < 64 {
			validMask = (uint64(1) << uint(span)) - 1
		}
		eqLo := validMask
		eqHi := validMask
		hit := uint64(0)
		for p := ByteSlicePlanes - 1; p >= 0; p-- {
			if (eqLo | eqHi) == 0 {
				break // Early exit: all 64 rows decided without reading lower planes!
			}
			plane := col.Planes[p][base : base+span]
			lb := loBytes[p]
			hb := hiBytes[p]
			active := eqLo | eqHi
			for active != 0 {
				bit := bits.TrailingZeros64(active)
				bm := uint64(1) << uint(bit)
				active &^= bm
				b := plane[bit]
				nextEqLo := eqLo&bm != 0 && b == lb
				nextEqHi := eqHi&bm != 0 && b == hb
				gtLo := eqLo&bm == 0 || b > lb
				ltHi := eqHi&bm == 0 || b < hb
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
				if !nextEqLo {
					eqLo &^= bm
				}
				if !nextEqHi {
					eqHi &^= bm
				}
				if gtLo && ltHi {
					hit |= bm
				}
			}
		}
		// Rows still equal on all 8 planes match the inclusive bounds.
		hit |= eqLo | eqHi
		hit &= validMask
		outMask[w] = hit
		total += uint64(bits.OnesCount64(hit))
	}
	return total, nil
}
