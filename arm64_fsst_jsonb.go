package exprjit

import (
	"bytes"
	"encoding/binary"

	"github.com/thesyncim/vibeexpr/jsonb"
)

// FSST ARM64 direct-match per-row classifications written into OutI64 by
// EmitARM64FSSTMatch. Returning fsstARM64MatchFallback for non-direct rows
// guarantees exact bit-for-bit parity with evalFSSTMatch across escape bytes
// and non-canonical greedy encodings.
const (
	fsstARM64MatchFalse    int64 = 0
	fsstARM64MatchTrue     int64 = 1
	fsstARM64MatchFallback int64 = 2

	maxARM64FSSTPatternBytes = 32
)

// JSONB binary format tag nibbles matching vibeexpr/jsonb/format.go.
const (
	jsonbTagNull     byte = 0x00
	jsonbTagFalse    byte = 0x01
	jsonbTagTrue     byte = 0x02
	jsonbTagSmallInt byte = 0x10
	jsonbTagInt      byte = 0x20
	jsonbTagDecimal  byte = 0x30
	jsonbTagShortStr byte = 0x40
	jsonbTagString   byte = 0x50
	jsonbTagArray    byte = 0x60
	jsonbTagObject   byte = 0x70
	jsonbTagScaled   byte = 0x80
)

// JSONBTypeCode constants returned by OpJSONBTypeOf and EvalJSONBTypeOfBatch.
const (
	JSONBTypeMissing int64 = 0
	JSONBTypeNull    int64 = 1
	JSONBTypeBool    int64 = 2
	JSONBTypeNumber  int64 = 3
	JSONBTypeString  int64 = 4
	JSONBTypeArray   int64 = 5
	JSONBTypeObject  int64 = 6
)

// EmitARM64FSSTMatch emits a statically verified ARM64 W^X kernel that scans
// direct compressed FSST rows without decompressing or allocating.
//
// ABI (via batchArgs):
//   - CompressedCols[0]: FSSTCol.Data ([]byte)
//   - CompressedCols[1]: FSSTCol.Offsets ([]uint32, length RowCount+1)
//   - ColNulls[0] / ColHasNull bit 0: optional NULL bitmap
//   - OutI64: per-row status (0=NULL, 1=confirmed direct match, 2=fallback)
//   - OutCount: incremented by 1 for every confirmed direct match
//
// Only direct patterns with 1 <= len(pat.Compressed) <= 32 are compiled;
// non-direct or longer patterns return ErrUnsupported so callers execute
// EvalFSSTMatchBatch directly.
func EmitARM64FSSTMatch(pat FSSTPattern, prefix bool) ([]uint32, []byte, error) {
	if !pat.Direct || len(pat.Compressed) == 0 || len(pat.Compressed) > maxARM64FSSTPatternBytes {
		return nil, nil, ErrUnsupported
	}
	patLen := uint32(len(pat.Compressed))

	const (
		rData    uint32 = 8
		rOffs    uint32 = 9
		rOut     uint32 = 10
		rHasNull uint32 = 11
		rNullPtr uint32 = 12
		rCnt     uint32 = 13
		rStart   uint32 = 14
		rEnd     uint32 = 15
	)

	var a a64Asm

	// Prologue (MOVZ X1, #0 at pc=2 satisfies VerifyARM64Code's pc<=4 rule).
	a.ldrOff(a64Count, a64Args, offRowCount)
	earlyRet := a.pos()
	a.cbz(a64Count, 0)
	a.movZ(a64Row, 0, 0)

	a.ldrOff(rData, a64Args, offCompressedCols)
	a.ldrOff(rOffs, a64Args, offCompressedCols+8)
	a.ldrOff(rOut, a64Args, offOutI64Ptr)
	a.ldrOff(rHasNull, a64Args, offColHasNull)
	a.ubfx1(rHasNull, rHasNull, 0)
	// Load ColNulls[0] unconditionally for sound pointer provenance on all paths.
	a.ldrOff(rNullPtr, a64Args, offColNulls)
	a.ldrOff(rCnt, a64Args, offOutCount)

	loopHead := a.pos()

	// Optional NULL check: NULL rows emit 0 without incrementing OutCount.
	noNull := a.pos()
	a.cbz(rHasNull, 0)
	a.lsrImm(a64TmpA, a64Row, 6)
	a.ldrIdx8(a64TmpA, rNullPtr, a64TmpA)
	a.lsrv(a64TmpA, a64TmpA, a64Row)
	a.ubfx1(a64TmpA, a64TmpA, 0)
	isNull := a.pos()
	a.cbnz(a64TmpA, 0)

	a.patchCBZ(noNull, rHasNull, a.pos())

	// Load start = Offsets[row], end = Offsets[row+1] (zero-copy uint32 loads).
	a.ldrwIdx(rStart, rOffs, a64Row)
	a.addImm(a64TmpA, a64Row, 1)
	a.ldrwIdx(rEnd, rOffs, a64TmpA)

	// Guard corrupt/inverted offsets and length requirement.
	a.cmp(rEnd, rStart)
	badSpan := a.pos()
	a.bCond(a64CondCC, 0)
	a.sub(a64TmpB, rEnd, rStart)
	a.cmpImm(a64TmpB, patLen)
	badLen := a.pos()
	if prefix {
		a.bCond(a64CondCC, 0)
	} else {
		a.bCond(a64CondNE, 0)
	}

	// Base pointer for this row's compressed slice: a64TmpA = rData + rStart.
	a.add(a64TmpA, rData, rStart)

	var mismatches []int
	for k, want := range pat.Compressed {
		a.movZ(a64TmpB, uint32(k), 0)
		a.ldrbIdx(a64TmpB, a64TmpA, a64TmpB)
		a.movZ(a64TmpC, uint32(want), 0)
		a.cmp(a64TmpB, a64TmpC)
		mismatches = append(mismatches, a.pos())
		a.bCond(a64CondNE, 0)
	}

	// Confirmed direct match (zero escapes within matched bytes).
	a.movZ(a64TmpA, uint32(fsstARM64MatchTrue), 0)
	a.strIdx8(a64TmpA, rOut, a64Row)
	a.addImm(rCnt, rCnt, 1)
	doneMatch := a.pos()
	a.b(0)

	// Non-direct or escaped row: defer to exact streaming evalFSSTMatch.
	fallbackPos := a.pos()
	a.patchBCond(badSpan, a64CondCC, fallbackPos)
	if prefix {
		a.patchBCond(badLen, a64CondCC, fallbackPos)
	} else {
		a.patchBCond(badLen, a64CondNE, fallbackPos)
	}
	for _, br := range mismatches {
		a.patchBCond(br, a64CondNE, fallbackPos)
	}
	a.movZ(a64TmpA, uint32(fsstARM64MatchFallback), 0)
	a.strIdx8(a64TmpA, rOut, a64Row)
	doneFallback := a.pos()
	a.b(0)

	// NULL row.
	nullPos := a.pos()
	a.patchCBNZ(isNull, a64TmpA, nullPos)
	a.movZ(a64TmpA, uint32(fsstARM64MatchFalse), 0)
	a.strIdx8(a64TmpA, rOut, a64Row)

	step := a.pos()
	a.patchB(doneMatch, step)
	a.patchB(doneFallback, step)

	// Exact scalar loop guard recognized by VerifyARM64Code.
	a.addImm(a64Row, a64Row, 1)
	a.cmp(a64Row, a64Count)
	a.bCond(a64CondLT, loopHead-a.pos())

	a.strOff(rCnt, a64Args, offOutCount)
	a.patchCBZ(earlyRet, a64Count, a.pos())
	a.emit(a64RET)

	return a.finalize(VerifyARM64Code, "arm64_fsst_match")
}

// EvalFSSTMatchBatch evaluates exact (prefix==false) or prefix (prefix==true)
// matching over col into the LSB-first bitmask outMask with zero heap
// allocations, matching evalFSSTMatch and interp.go bit-for-bit across escape
// boundaries and NULL rows.
func EvalFSSTMatchBatch(col FSSTCol, pat FSSTPattern, prefix bool, nulls []uint64, outMask []uint64) (matchCount uint64, err error) {
	if len(col.Offsets) == 0 {
		return 0, nil
	}
	n := len(col.Offsets) - 1
	nWords := (n + 63) >> 6
	if len(outMask) < nWords {
		return 0, ErrBounds
	}
	clear(outMask[:nWords])
	hasNulls := len(nulls) > 0
	for r := range n {
		if hasNulls {
			w := r >> 6
			if w < len(nulls) && (nulls[w]&(uint64(1)<<uint(r&63))) != 0 {
				continue
			}
		}
		if evalFSSTMatch(col, pat, r, prefix) {
			outMask[r>>6] |= uint64(1) << uint(r&63)
			matchCount++
		}
	}
	return matchCount, nil
}

// jsonbKeyCompare matches vibeexpr/jsonb key storage order (length first,
// then lexicographical byte order) with zero heap allocations.
func jsonbKeyCompare(a, b []byte) int {
	if len(a) != len(b) {
		if len(a) < len(b) {
			return -1
		}
		return 1
	}
	if len(a) == 0 {
		return 0
	}
	if len(a) <= 16 {
		for i := range a {
			if a[i] != b[i] {
				if a[i] < b[i] {
					return -1
				}
				return 1
			}
		}
		return 0
	}
	return bytes.Compare(a, b)
}

func jsonbReadOff(b []byte, w int) int {
	switch w {
	case 1:
		return int(b[0])
	case 2:
		return int(binary.LittleEndian.Uint16(b))
	case 4:
		return int(binary.LittleEndian.Uint32(b))
	default:
		return int(binary.LittleEndian.Uint64(b))
	}
}

func jsonbSpan(doc []byte, table, w, i int) (int, int, bool) {
	at := table + i*w
	if at < 0 || at+w > len(doc) {
		return 0, 0, false
	}
	end := jsonbReadOff(doc[at:], w)
	start := 0
	if i > 0 {
		start = jsonbReadOff(doc[at-w:], w)
	}
	if start < 0 || start > end {
		return 0, 0, false
	}
	return start, end, true
}

// jsonbLookupInline performs a zero-allocation binary-search object lookup
// matching jsonb.Value.Get(key) bit-for-bit, including corrupt/truncated guards.
func jsonbLookupInline(doc, key []byte) ([]byte, bool) {
	if len(doc) < 2 || doc[0]&0xf0 != jsonbTagObject {
		return nil, false
	}
	u, k := binary.Uvarint(doc[1:])
	if k <= 0 || u > uint64(len(doc)) {
		return nil, false
	}
	n := int(u)
	w := 1 << (doc[0] & 0x03)
	table := 1 + k
	keysStart := table + 2*n*w
	if keysStart > len(doc) {
		return nil, false
	}
	keyBytes := 0
	if n > 0 {
		keyBytes = jsonbReadOff(doc[table+(n-1)*w:], w)
	}
	valsStart := keysStart + keyBytes
	if valsStart < keysStart || valsStart > len(doc) {
		return nil, false
	}
	lo, hi := 0, n
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		ks, ke, ok := jsonbSpan(doc, table, w, m)
		if !ok || keysStart+ke > valsStart {
			return nil, false
		}
		c := jsonbKeyCompare(doc[keysStart+ks:keysStart+ke], key)
		if c == 0 {
			vs, ve, ok := jsonbSpan(doc, table+n*w, w, m)
			if !ok || valsStart+ve > len(doc) {
				return nil, false
			}
			return doc[valsStart+vs : valsStart+ve], true
		}
		if c < 0 {
			lo = m + 1
		} else {
			hi = m
		}
	}
	return nil, false
}

func jsonbDecodeI64Inline(sub []byte) (int64, bool) {
	if len(sub) == 0 {
		return 0, false
	}
	tag := sub[0]
	switch tag & 0xf0 {
	case jsonbTagSmallInt:
		return int64(tag & 0x0f), true
	case jsonbTagInt:
		n := int(tag & 0x0f)
		if n == 0 || n > 8 || 1+n > len(sub) {
			return 0, false
		}
		var u uint64
		for k := range n {
			u |= uint64(sub[1+k]) << (8 * k)
		}
		shift := uint(64 - 8*n)
		return int64(u<<shift) >> shift, true
	default:
		return 0, false
	}
}

func jsonbDecodeF64Inline(sub []byte) (float64, bool) {
	if len(sub) == 0 {
		return 0, false
	}
	switch sub[0] & 0xf0 {
	case jsonbTagSmallInt, jsonbTagInt:
		v, ok := jsonbDecodeI64Inline(sub)
		if !ok {
			return 0, false
		}
		return float64(v), true
	case jsonbTagScaled, jsonbTagDecimal:
		return jsonb.Value(sub).Float64()
	default:
		return 0, false
	}
}

// EvalJSONBGetI64Batch extracts key as int64 for every row in col using inline
// zero-allocation binary lookup matching vibeexpr/jsonb doc.Get(key).Int64()
// bit-for-bit. outNulls (when non-empty) receives 1 for NULL/missing/non-int rows.
func EvalJSONBGetI64Batch(col JSONBCol, key []byte, nulls []uint64, out []int64, outNulls []uint64) (nonNull uint64, err error) {
	if len(col.Offsets) == 0 {
		return 0, nil
	}
	n := len(col.Offsets) - 1
	if len(out) < n {
		return 0, ErrBounds
	}
	nWords := (n + 63) >> 6
	writeNulls := len(outNulls) > 0
	if writeNulls {
		if len(outNulls) < nWords {
			return 0, ErrBounds
		}
		clear(outNulls[:nWords])
	}
	hasNulls := len(nulls) > 0
	dataLen := len(col.Data)
	for r := range n {
		if hasNulls {
			w := r >> 6
			if w < len(nulls) && (nulls[w]&(uint64(1)<<uint(r&63))) != 0 {
				out[r] = 0
				if writeNulls {
					outNulls[r>>6] |= uint64(1) << uint(r&63)
				}
				continue
			}
		}
		start, end := int(col.Offsets[r]), int(col.Offsets[r+1])
		if start < 0 || end < start || end > dataLen {
			out[r] = 0
			if writeNulls {
				outNulls[r>>6] |= uint64(1) << uint(r&63)
			}
			continue
		}
		sub, ok := jsonbLookupInline(col.Data[start:end], key)
		if !ok {
			out[r] = 0
			if writeNulls {
				outNulls[r>>6] |= uint64(1) << uint(r&63)
			}
			continue
		}
		v, ok := jsonbDecodeI64Inline(sub)
		if !ok {
			out[r] = 0
			if writeNulls {
				outNulls[r>>6] |= uint64(1) << uint(r&63)
			}
			continue
		}
		out[r] = v
		nonNull++
	}
	return nonNull, nil
}

// EvalJSONBGetF64Batch extracts key as float64 for every row in col using inline
// zero-allocation binary lookup matching vibeexpr/jsonb doc.Get(key).Float64()
// bit-for-bit. outNulls (when non-empty) receives 1 for NULL/missing/non-number rows.
func EvalJSONBGetF64Batch(col JSONBCol, key []byte, nulls []uint64, out []float64, outNulls []uint64) (nonNull uint64, err error) {
	if len(col.Offsets) == 0 {
		return 0, nil
	}
	n := len(col.Offsets) - 1
	if len(out) < n {
		return 0, ErrBounds
	}
	nWords := (n + 63) >> 6
	writeNulls := len(outNulls) > 0
	if writeNulls {
		if len(outNulls) < nWords {
			return 0, ErrBounds
		}
		clear(outNulls[:nWords])
	}
	hasNulls := len(nulls) > 0
	dataLen := len(col.Data)
	for r := range n {
		if hasNulls {
			w := r >> 6
			if w < len(nulls) && (nulls[w]&(uint64(1)<<uint(r&63))) != 0 {
				out[r] = 0
				if writeNulls {
					outNulls[r>>6] |= uint64(1) << uint(r&63)
				}
				continue
			}
		}
		start, end := int(col.Offsets[r]), int(col.Offsets[r+1])
		if start < 0 || end < start || end > dataLen {
			out[r] = 0
			if writeNulls {
				outNulls[r>>6] |= uint64(1) << uint(r&63)
			}
			continue
		}
		sub, ok := jsonbLookupInline(col.Data[start:end], key)
		if !ok {
			out[r] = 0
			if writeNulls {
				outNulls[r>>6] |= uint64(1) << uint(r&63)
			}
			continue
		}
		v, ok := jsonbDecodeF64Inline(sub)
		if !ok {
			out[r] = 0
			if writeNulls {
				outNulls[r>>6] |= uint64(1) << uint(r&63)
			}
			continue
		}
		out[r] = v
		nonNull++
	}
	return nonNull, nil
}

func jsonbDecodeTypeOfInline(sub []byte) int64 {
	if len(sub) == 0 {
		return JSONBTypeMissing
	}
	tag := sub[0]
	switch tag & 0xf0 {
	case 0x00:
		switch tag {
		case jsonbTagNull:
			return JSONBTypeNull
		case jsonbTagFalse, jsonbTagTrue:
			return JSONBTypeBool
		}
		return JSONBTypeMissing
	case jsonbTagSmallInt, jsonbTagInt, jsonbTagDecimal, jsonbTagScaled:
		return JSONBTypeNumber
	case jsonbTagShortStr, jsonbTagString:
		return JSONBTypeString
	case jsonbTagArray:
		return JSONBTypeArray
	case jsonbTagObject:
		return JSONBTypeObject
	default:
		return JSONBTypeMissing
	}
}

func jsonbDecodeBoolInline(sub []byte) (int64, bool) {
	if len(sub) == 1 {
		if sub[0] == jsonbTagFalse {
			return 0, true
		}
		if sub[0] == jsonbTagTrue {
			return 1, true
		}
	}
	return 0, false
}

func jsonbDecodeStrInline(sub []byte) ([]byte, bool) {
	if len(sub) == 0 {
		return nil, false
	}
	switch sub[0] & 0xf0 {
	case jsonbTagShortStr:
		n := int(sub[0] & 0x0f)
		if 1+n > len(sub) {
			return nil, false
		}
		return sub[1 : 1+n], true
	case jsonbTagString:
		u, k := binary.Uvarint(sub[1:])
		if k <= 0 || u > uint64(len(sub)-(1+k)) {
			return nil, false
		}
		return sub[1+k : 1+k+int(u)], true
	default:
		return nil, false
	}
}

// EvalJSONBHasKeyBatch tests whether key exists at the top level of each object
// document in col using inline zero-allocation binary search.
// SQL NULL docs are skipped (and marked in outNulls when non-empty).
func EvalJSONBHasKeyBatch(col JSONBCol, key []byte, nulls []uint64, outMask, outNulls []uint64) (hitCount uint64, err error) {
	if len(col.Offsets) == 0 {
		return 0, nil
	}
	n := len(col.Offsets) - 1
	nWords := (n + 63) >> 6
	if len(outMask) < nWords {
		return 0, ErrBounds
	}
	clear(outMask[:nWords])
	writeNulls := len(outNulls) > 0
	if writeNulls {
		if len(outNulls) < nWords {
			return 0, ErrBounds
		}
		clear(outNulls[:nWords])
	}
	hasNulls := len(nulls) > 0
	dataLen := len(col.Data)
	for r := range n {
		if hasNulls {
			w := r >> 6
			if w < len(nulls) && (nulls[w]&(uint64(1)<<uint(r&63))) != 0 {
				if writeNulls {
					outNulls[w] |= uint64(1) << uint(r&63)
				}
				continue
			}
		}
		start, end := int(col.Offsets[r]), int(col.Offsets[r+1])
		if start < 0 || end < start || end > dataLen {
			continue
		}
		if _, ok := jsonbLookupInline(col.Data[start:end], key); ok {
			outMask[r>>6] |= uint64(1) << uint(r&63)
			hitCount++
		}
	}
	return hitCount, nil
}

// EvalJSONBTypeOfBatch writes the JSON value type code (0=missing, 1=null,
// 2=bool, 3=number, 4=string, 5=array, 6=object) for key in each row of col.
// SQL NULL docs emit 0 and set their bit in outNulls (when non-empty).
func EvalJSONBTypeOfBatch(col JSONBCol, key []byte, nulls []uint64, out []int64, outNulls []uint64) (nonNull uint64, err error) {
	if len(col.Offsets) == 0 {
		return 0, nil
	}
	n := len(col.Offsets) - 1
	if len(out) < n {
		return 0, ErrBounds
	}
	nWords := (n + 63) >> 6
	writeNulls := len(outNulls) > 0
	if writeNulls {
		if len(outNulls) < nWords {
			return 0, ErrBounds
		}
		clear(outNulls[:nWords])
	}
	hasNulls := len(nulls) > 0
	dataLen := len(col.Data)
	for r := range n {
		if hasNulls {
			w := r >> 6
			if w < len(nulls) && (nulls[w]&(uint64(1)<<uint(r&63))) != 0 {
				out[r] = 0
				if writeNulls {
					outNulls[w] |= uint64(1) << uint(r&63)
				}
				continue
			}
		}
		start, end := int(col.Offsets[r]), int(col.Offsets[r+1])
		if start < 0 || end < start || end > dataLen {
			out[r] = JSONBTypeMissing
			nonNull++
			continue
		}
		sub, ok := jsonbLookupInline(col.Data[start:end], key)
		if !ok {
			out[r] = JSONBTypeMissing
		} else {
			out[r] = jsonbDecodeTypeOfInline(sub)
		}
		nonNull++
	}
	return nonNull, nil
}

// EvalJSONBGetBoolBatch extracts key as int64 (0 or 1) for every row in col.
// Rows with SQL NULL doc, missing key, or non-bool value emit 0 and set outNulls (when non-empty).
func EvalJSONBGetBoolBatch(col JSONBCol, key []byte, nulls []uint64, out []int64, outNulls []uint64) (nonNull uint64, err error) {
	if len(col.Offsets) == 0 {
		return 0, nil
	}
	n := len(col.Offsets) - 1
	if len(out) < n {
		return 0, ErrBounds
	}
	nWords := (n + 63) >> 6
	writeNulls := len(outNulls) > 0
	if writeNulls {
		if len(outNulls) < nWords {
			return 0, ErrBounds
		}
		clear(outNulls[:nWords])
	}
	hasNulls := len(nulls) > 0
	dataLen := len(col.Data)
	for r := range n {
		if hasNulls {
			w := r >> 6
			if w < len(nulls) && (nulls[w]&(uint64(1)<<uint(r&63))) != 0 {
				out[r] = 0
				if writeNulls {
					outNulls[w] |= uint64(1) << uint(r&63)
				}
				continue
			}
		}
		start, end := int(col.Offsets[r]), int(col.Offsets[r+1])
		if start < 0 || end < start || end > dataLen {
			out[r] = 0
			if writeNulls {
				outNulls[r>>6] |= uint64(1) << uint(r&63)
			}
			continue
		}
		sub, ok := jsonbLookupInline(col.Data[start:end], key)
		if !ok {
			out[r] = 0
			if writeNulls {
				outNulls[r>>6] |= uint64(1) << uint(r&63)
			}
			continue
		}
		v, ok := jsonbDecodeBoolInline(sub)
		if !ok {
			out[r] = 0
			if writeNulls {
				outNulls[r>>6] |= uint64(1) << uint(r&63)
			}
			continue
		}
		out[r] = v
		nonNull++
	}
	return nonNull, nil
}

func evalJSONBStrCmpBatch(col JSONBCol, key, target []byte, prefix bool, nulls, outMask, outNulls []uint64) (hitCount uint64, err error) {
	if len(col.Offsets) == 0 {
		return 0, nil
	}
	n := len(col.Offsets) - 1
	nWords := (n + 63) >> 6
	if len(outMask) < nWords {
		return 0, ErrBounds
	}
	clear(outMask[:nWords])
	writeNulls := len(outNulls) > 0
	if writeNulls {
		if len(outNulls) < nWords {
			return 0, ErrBounds
		}
		clear(outNulls[:nWords])
	}
	hasNulls := len(nulls) > 0
	dataLen := len(col.Data)
	for r := range n {
		if hasNulls {
			w := r >> 6
			if w < len(nulls) && (nulls[w]&(uint64(1)<<uint(r&63))) != 0 {
				if writeNulls {
					outNulls[w] |= uint64(1) << uint(r&63)
				}
				continue
			}
		}
		start, end := int(col.Offsets[r]), int(col.Offsets[r+1])
		if start < 0 || end < start || end > dataLen {
			if writeNulls {
				outNulls[r>>6] |= uint64(1) << uint(r&63)
			}
			continue
		}
		sub, ok := jsonbLookupInline(col.Data[start:end], key)
		if !ok {
			if writeNulls {
				outNulls[r>>6] |= uint64(1) << uint(r&63)
			}
			continue
		}
		s, ok := jsonbDecodeStrInline(sub)
		if !ok {
			if writeNulls {
				outNulls[r>>6] |= uint64(1) << uint(r&63)
			}
			continue
		}
		var match bool
		if prefix {
			match = bytes.HasPrefix(s, target)
		} else {
			match = bytes.Equal(s, target)
		}
		if match {
			outMask[r>>6] |= uint64(1) << uint(r&63)
			hitCount++
		}
	}
	return hitCount, nil
}

// EvalJSONBStrEqBatch compares the binary JSONB string at key directly against
// target without decoding or allocating. Rows with SQL NULL doc, missing key,
// or non-string value are marked in outNulls (when non-empty).
func EvalJSONBStrEqBatch(col JSONBCol, key, target []byte, nulls, outMask, outNulls []uint64) (hitCount uint64, err error) {
	return evalJSONBStrCmpBatch(col, key, target, false, nulls, outMask, outNulls)
}

// EvalJSONBStrPrefixBatch checks whether the binary JSONB string at key starts
// with target without decoding or allocating. Rows with SQL NULL doc, missing key,
// or non-string value are marked in outNulls (when non-empty).
func EvalJSONBStrPrefixBatch(col JSONBCol, key, target []byte, nulls, outMask, outNulls []uint64) (hitCount uint64, err error) {
	return evalJSONBStrCmpBatch(col, key, target, true, nulls, outMask, outNulls)
}
