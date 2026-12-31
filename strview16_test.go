package exprjit

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"math/rand"
	"reflect"
	"testing"
)

// Dedicated synthetic base addresses for pure-Go bounds-checked emulators
// (zero unsafe). Every memory access is strictly validated against its region.
const (
	s16EmuArgsBase    uint64 = 0x1000_0000_0000
	s16EmuColBase     uint64 = 0x2000_0000_0000
	s16EmuArenaBase   uint64 = 0x3000_0000_0000
	s16EmuNullsBase   uint64 = 0x4000_0000_0000
	s16EmuTargetBase  uint64 = 0x5000_0000_0000
	s16EmuIndicesBase uint64 = 0x6000_0000_0000
	s16EmuBitmaskBase uint64 = 0x7000_0000_0000
	s16EmuRegionSpan  uint64 = 0x0FFF_FFFF_FFFF
)

type s16EmuMem struct {
	args       [strView16ArgsSize]byte
	col        []byte
	arena      []byte
	nulls      []byte
	target     []byte
	indices    []byte
	bitmask    []byte
	arenaReads int
	oobFlag    uint64
}

func newS16EmuMem(t *testing.T, in *StrView16Input) *s16EmuMem {
	t.Helper()
	m := &s16EmuMem{}

	colBytes := make([]byte, len(in.Col)*16)
	for i, v := range in.Col {
		binary.LittleEndian.PutUint32(colBytes[i*16+0:], v.Len)
		binary.LittleEndian.PutUint32(colBytes[i*16+4:], v.Prefix)
		binary.LittleEndian.PutUint64(colBytes[i*16+8:], v.Tail)
	}
	m.col = colBytes
	m.arena = append([]byte(nil), in.Arena...)
	if !in.ColNoNull && len(in.Nulls) > 0 {
		m.nulls = make([]byte, len(in.Nulls)*8)
		for i, w := range in.Nulls {
			binary.LittleEndian.PutUint64(m.nulls[i*8:], w)
		}
	}
	m.target = append([]byte(nil), in.Target...)
	if len(in.OutIndices) > 0 {
		m.indices = make([]byte, len(in.OutIndices)*4)
		for i, v := range in.OutIndices {
			binary.LittleEndian.PutUint32(m.indices[i*4:], v)
		}
	}
	if len(in.OutBitmask) > 0 {
		m.bitmask = make([]byte, len(in.OutBitmask)*8)
		for i, v := range in.OutBitmask {
			binary.LittleEndian.PutUint64(m.bitmask[i*8:], v)
		}
	}

	tgtPfx, tgtTail := encodeStringView16PrefixTail(in.Target)
	var hasNull uint64
	var nullsPtr uint64
	if !in.ColNoNull && len(in.Nulls) > 0 {
		hasNull = 1
		nullsPtr = s16EmuNullsBase
	}
	var arenaPtr uint64
	if len(in.Arena) > 0 {
		arenaPtr = s16EmuArenaBase
	}
	var tgtPtr uint64
	if len(in.Target) > 0 {
		tgtPtr = s16EmuTargetBase
	}
	var idxPtr uint64
	if len(in.OutIndices) > 0 {
		idxPtr = s16EmuIndicesBase
	}
	var maskPtr uint64
	if len(in.OutBitmask) > 0 {
		maskPtr = s16EmuBitmaskBase
	}

	put := func(off uint32, v uint64) {
		binary.LittleEndian.PutUint64(m.args[off:off+8], v)
	}
	put(offStr16RowCount, uint64(in.RowCount))
	put(offStr16RowBase, uint64(in.RowBase))
	put(offStr16ColPtr, s16EmuColBase)
	put(offStr16ArenaPtr, arenaPtr)
	put(offStr16ArenaLen, uint64(len(in.Arena)))
	put(offStr16NullsPtr, nullsPtr)
	put(offStr16HasNull, hasNull)
	put(offStr16TargetPtr, tgtPtr)
	put(offStr16TargetLen, uint64(len(in.Target)))
	put(offStr16TargetPrefix, uint64(tgtPfx))
	put(offStr16TargetTail, tgtTail)
	put(offStr16OutCount, 0)
	put(offStr16OutIndicesPtr, idxPtr)
	put(offStr16OutBitmaskPtr, maskPtr)
	put(offStr16OOBFlag, 0)
	return m
}

func (m *s16EmuMem) syncOut(in *StrView16Input) EvalResult {
	for i := range in.OutIndices {
		in.OutIndices[i] = binary.LittleEndian.Uint32(m.indices[i*4:])
	}
	for i := range in.OutBitmask {
		in.OutBitmask[i] = binary.LittleEndian.Uint64(m.bitmask[i*8:])
	}
	m.oobFlag = binary.LittleEndian.Uint64(m.args[offStr16OOBFlag:])
	return EvalResult{
		Count: binary.LittleEndian.Uint64(m.args[offStr16OutCount:]),
	}
}

func (m *s16EmuMem) readRegion(t *testing.T, addr uint64, size int) []byte {
	t.Helper()
	switch {
	case addr >= s16EmuArgsBase && addr < s16EmuArgsBase+s16EmuRegionSpan:
		off := addr - s16EmuArgsBase
		if off+uint64(size) > uint64(len(m.args)) {
			t.Fatalf("OOB read args off=%d size=%d", off, size)
		}
		return m.args[off : off+uint64(size)]
	case addr >= s16EmuColBase && addr < s16EmuColBase+s16EmuRegionSpan:
		off := addr - s16EmuColBase
		if off+uint64(size) > uint64(len(m.col)) {
			t.Fatalf("OOB read col off=%d size=%d len=%d", off, size, len(m.col))
		}
		return m.col[off : off+uint64(size)]
	case addr >= s16EmuArenaBase && addr < s16EmuArenaBase+s16EmuRegionSpan:
		off := addr - s16EmuArenaBase
		if off+uint64(size) > uint64(len(m.arena)) {
			t.Fatalf("OOB read arena off=%d size=%d len=%d", off, size, len(m.arena))
		}
		m.arenaReads++
		return m.arena[off : off+uint64(size)]
	case addr >= s16EmuNullsBase && addr < s16EmuNullsBase+s16EmuRegionSpan:
		off := addr - s16EmuNullsBase
		if off+uint64(size) > uint64(len(m.nulls)) {
			t.Fatalf("OOB read nulls off=%d size=%d len=%d", off, size, len(m.nulls))
		}
		return m.nulls[off : off+uint64(size)]
	case addr >= s16EmuTargetBase && addr < s16EmuTargetBase+s16EmuRegionSpan:
		off := addr - s16EmuTargetBase
		if off+uint64(size) > uint64(len(m.target)) {
			t.Fatalf("OOB read target off=%d size=%d len=%d", off, size, len(m.target))
		}
		return m.target[off : off+uint64(size)]
	case addr >= s16EmuBitmaskBase && addr < s16EmuBitmaskBase+s16EmuRegionSpan:
		off := addr - s16EmuBitmaskBase
		if off+uint64(size) > uint64(len(m.bitmask)) {
			t.Fatalf("OOB read bitmask off=%d size=%d len=%d", off, size, len(m.bitmask))
		}
		return m.bitmask[off : off+uint64(size)]
	default:
		t.Fatalf("invalid read address %#x size=%d", addr, size)
		return nil
	}
}

func (m *s16EmuMem) writeRegion(t *testing.T, addr uint64, size int) []byte {
	t.Helper()
	switch {
	case addr >= s16EmuArgsBase && addr < s16EmuArgsBase+s16EmuRegionSpan:
		off := addr - s16EmuArgsBase
		if off+uint64(size) > uint64(len(m.args)) {
			t.Fatalf("OOB write args off=%d size=%d", off, size)
		}
		return m.args[off : off+uint64(size)]
	case addr >= s16EmuIndicesBase && addr < s16EmuIndicesBase+s16EmuRegionSpan:
		off := addr - s16EmuIndicesBase
		if off+uint64(size) > uint64(len(m.indices)) {
			t.Fatalf("OOB write indices off=%d size=%d len=%d", off, size, len(m.indices))
		}
		return m.indices[off : off+uint64(size)]
	case addr >= s16EmuBitmaskBase && addr < s16EmuBitmaskBase+s16EmuRegionSpan:
		off := addr - s16EmuBitmaskBase
		if off+uint64(size) > uint64(len(m.bitmask)) {
			t.Fatalf("OOB write bitmask off=%d size=%d len=%d", off, size, len(m.bitmask))
		}
		return m.bitmask[off : off+uint64(size)]
	default:
		t.Fatalf("invalid/read-only write address %#x size=%d", addr, size)
		return nil
	}
}

func emuCondARM64(cond uint32, n, z, c, v bool) bool {
	switch cond & 15 {
	case a64CondEQ:
		return z
	case a64CondNE:
		return !z
	case a64CondHS:
		return c
	case a64CondCC:
		return !c
	case a64CondHI:
		return c && !z
	case a64CondLS:
		return !c || z
	case a64CondGE:
		return n == v
	case a64CondLT:
		return n != v
	case a64CondGT:
		return !z && n == v
	case a64CondLE:
		return z || n != v
	default:
		return false
	}
}

func emuARM64StrView16(t *testing.T, words []uint32, m *s16EmuMem) {
	t.Helper()
	var r [16]uint64
	r[0] = s16EmuArgsBase
	var fN, fZ, fC, fV bool
	setSubFlags := func(a, b uint64) {
		res := a - b
		fN = (res >> 63) != 0
		fZ = res == 0
		fC = a >= b
		sa, sb, sr := a>>63, b>>63, res>>63
		fV = (sa != sb) && (sr != sa)
	}
	getR := func(idx uint32) uint64 {
		if idx == 31 {
			return 0
		}
		return r[idx]
	}
	signExt := func(v uint32, bits uint) int {
		shift := 32 - bits
		return int(int32(v<<shift) >> shift)
	}

	pc := 0
	const maxSteps = 20_000_000
	for step := 0; step < maxSteps; step++ {
		if pc < 0 || pc >= len(words) {
			t.Fatalf("ARM64 pc=%d out of bounds [0,%d)", pc, len(words))
		}
		w := words[pc]
		if w == a64RET {
			return
		}
		rd := w & 31
		rn := (w >> 5) & 31
		rm := (w >> 16) & 31

		switch {
		case (w & 0xFF800000) == 0xD2800000: // MOVZ
			hw := (w >> 21) & 3
			imm := uint64((w >> 5) & 0xFFFF)
			r[rd] = imm << (hw * 16)
			pc++
		case (w & 0xFF800000) == 0xF2800000: // MOVK
			hw := (w >> 21) & 3
			imm := uint64((w >> 5) & 0xFFFF)
			shift := hw * 16
			r[rd] = (r[rd] & ^(uint64(0xFFFF) << shift)) | (imm << shift)
			pc++
		case (w & 0xFF800000) == 0x92800000: // MOVN
			hw := (w >> 21) & 3
			imm := uint64((w >> 5) & 0xFFFF)
			r[rd] = ^(imm << (hw * 16))
			pc++
		case (w & 0xFFC00000) == 0x91000000: // ADD imm12
			r[rd] = r[rn] + uint64((w>>10)&0xFFF)
			pc++
		case (w & 0xFFC00000) == 0xD1000000: // SUB imm12
			r[rd] = r[rn] - uint64((w>>10)&0xFFF)
			pc++
		case (w & 0xFFC0001F) == 0xF100001F: // CMP imm12
			setSubFlags(r[rn], uint64((w>>10)&0xFFF))
			pc++
		case (w & 0xFFE0FC00) == 0x8B000000: // ADD reg
			r[rd] = r[rn] + r[rm]
			pc++
		case (w & 0xFFE0FC00) == 0xCB000000: // SUB reg
			r[rd] = r[rn] - r[rm]
			pc++
		case (w & 0xFFE0FC00) == 0x9B007C00: // MUL reg
			r[rd] = r[rn] * r[rm]
			pc++
		case (w & 0xFFE0FC1F) == 0xEB00001F: // CMP reg
			setSubFlags(r[rn], r[rm])
			pc++
		case (w & 0xFFE0FC00) == 0x8A000000: // AND
			r[rd] = getR(rn) & r[rm]
			pc++
		case (w & 0xFFE0FC00) == 0xAA000000: // ORR
			r[rd] = getR(rn) | r[rm]
			pc++
		case (w & 0xFFE0FC00) == 0xCA000000: // EOR
			r[rd] = getR(rn) ^ r[rm]
			pc++
		case (w & 0xFFE0FC00) == 0x9AC02000: // LSLV
			r[rd] = r[rn] << (r[rm] & 63)
			pc++
		case (w & 0xFFE0FC00) == 0x9AC02400: // LSRV
			r[rd] = r[rn] >> (r[rm] & 63)
			pc++
		case (w & 0xFFC00000) == 0xD3400000: // UBFM (LSR/LSL imm)
			immr := (w >> 16) & 63
			imms := (w >> 10) & 63
			if imms == 63 {
				r[rd] = r[rn] >> immr
			} else {
				shift := (64 - immr) & 63
				r[rd] = r[rn] << shift
			}
			pc++
		case (w & 0xFFE00C00) == 0x9A800000: // CSEL
			cond := (w >> 12) & 15
			if emuCondARM64(cond, fN, fZ, fC, fV) {
				r[rd] = r[rn]
			} else {
				r[rd] = r[rm]
			}
			pc++
		case (w & 0xFFFF0FE0) == 0x9A9F07E0: // CSET
			invCond := (w >> 12) & 15
			if emuCondARM64(invCond^1, fN, fZ, fC, fV) {
				r[rd] = 1
			} else {
				r[rd] = 0
			}
			pc++
		case (w & 0xFFC00000) == 0xF9400000: // LDR X off
			off := uint64(((w >> 10) & 0xFFF) << 3)
			r[rd] = binary.LittleEndian.Uint64(m.readRegion(t, r[rn]+off, 8))
			pc++
		case (w & 0xFFC00000) == 0xF9000000: // STR X off
			off := uint64(((w >> 10) & 0xFFF) << 3)
			binary.LittleEndian.PutUint64(m.writeRegion(t, r[rn]+off, 8), r[rd])
			pc++
		case (w & 0xFFC00000) == 0xB9400000: // LDR W off
			off := uint64(((w >> 10) & 0xFFF) << 2)
			r[rd] = uint64(binary.LittleEndian.Uint32(m.readRegion(t, r[rn]+off, 4)))
			pc++
		case (w & 0xFFE0FC00) == 0x38606800: // LDRB idx
			r[rd] = uint64(m.readRegion(t, r[rn]+r[rm], 1)[0])
			pc++
		case (w & 0xFFE0FC00) == 0xF8607800: // LDR X idx8
			r[rd] = binary.LittleEndian.Uint64(m.readRegion(t, r[rn]+(r[rm]<<3), 8))
			pc++
		case (w & 0xFFE0FC00) == 0xF8207800: // STR X idx8
			binary.LittleEndian.PutUint64(m.writeRegion(t, r[rn]+(r[rm]<<3), 8), r[rd])
			pc++
		case (w & 0xFFE0FC00) == 0xB8207800: // STR W idx4
			binary.LittleEndian.PutUint32(m.writeRegion(t, r[rn]+(r[rm]<<2), 4), uint32(r[rd]))
			pc++
		case (w & 0xFC000000) == 0x14000000: // B
			pc += signExt(w&0x03FFFFFF, 26)
		case (w & 0xFF000010) == 0x54000000: // B.cond
			if emuCondARM64(w&15, fN, fZ, fC, fV) {
				pc += signExt((w>>5)&0x7FFFF, 19)
			} else {
				pc++
			}
		case (w & 0xFF000000) == 0xB4000000: // CBZ
			if r[rd] == 0 {
				pc += signExt((w>>5)&0x7FFFF, 19)
			} else {
				pc++
			}
		case (w & 0xFF000000) == 0xB5000000: // CBNZ
			if r[rd] != 0 {
				pc += signExt((w>>5)&0x7FFFF, 19)
			} else {
				pc++
			}
		default:
			t.Fatalf("ARM64 emu unknown opcode %#08x at pc=%d", w, pc)
		}
	}
	t.Fatalf("ARM64 emu exceeded maxSteps=%d", maxSteps)
}

func emuCondAMD64(cond uint8, zf, cf, sf, of bool) bool {
	switch cond & 0xF {
	case x64CondB:
		return cf
	case x64CondAE:
		return !cf
	case x64CondE:
		return zf
	case x64CondNE:
		return !zf
	case x64CondBE:
		return cf || zf
	case x64CondA:
		return !cf && !zf
	case x64CondL:
		return sf != of
	case x64CondGE:
		return sf == of
	case x64CondLE:
		return zf || sf != of
	case x64CondG:
		return !zf && sf == of
	default:
		return false
	}
}

func emuAMD64StrView16(t *testing.T, code []byte, m *s16EmuMem) {
	t.Helper()
	var r [16]uint64
	r[x64RDI] = s16EmuArgsBase
	var zf, cf, sf, of bool
	setSubFlags := func(a, b uint64) {
		res := a - b
		zf = res == 0
		cf = a < b
		sf = (res >> 63) != 0
		sa, sb, sr := a>>63, b>>63, res>>63
		of = (sa != sb) && (sr != sa)
	}
	setLogicFlags := func(res uint64) {
		zf = res == 0
		sf = (res >> 63) != 0
		cf = false
		of = false
	}

	pos := 0
	const maxSteps = 20_000_000
	for step := 0; step < maxSteps; step++ {
		if pos < 0 || pos >= len(code) {
			t.Fatalf("AMD64 pos=%d out of bounds [0,%d)", pos, len(code))
		}
		b0 := code[pos]
		if b0 == 0xC3 {
			return
		}
		if b0 == 0xE9 {
			rel := int32(binary.LittleEndian.Uint32(code[pos+1 : pos+5]))
			pos = pos + 5 + int(rel)
			continue
		}
		if b0 == 0x0F && (code[pos+1]&0xF0) == 0x80 {
			cond := code[pos+1] & 0xF
			rel := int32(binary.LittleEndian.Uint32(code[pos+2 : pos+6]))
			if emuCondAMD64(cond, zf, cf, sf, of) {
				pos = pos + 6 + int(rel)
			} else {
				pos += 6
			}
			continue
		}
		if b0 < 0x40 || b0 > 0x4F {
			t.Fatalf("AMD64 emu unexpected opcode %#02x at pos=%d", b0, pos)
		}
		rexW := (b0 >> 3) & 1
		rexR := ((b0 >> 2) & 1) << 3
		rexX := ((b0 >> 1) & 1) << 3
		rexB := (b0 & 1) << 3
		op := code[pos+1]
		pos += 2

		if rexW == 1 && op >= 0xB8 && op <= 0xBF {
			rd := (op - 0xB8) | rexB
			r[rd] = binary.LittleEndian.Uint64(code[pos : pos+8])
			pos += 8
			continue
		}
		mrm := code[pos]
		pos++
		mod := mrm >> 6
		reg := ((mrm >> 3) & 7) | rexR
		rm := (mrm & 7) | rexB

		switch {
		case rexW == 1 && op == 0x8B && mod == 2: // mov r64, [base+disp32]
			disp := uint64(binary.LittleEndian.Uint32(code[pos : pos+4]))
			pos += 4
			r[reg] = binary.LittleEndian.Uint64(m.readRegion(t, r[rm]+disp, 8))
		case rexW == 1 && op == 0x89 && mod == 2: // mov [base+disp32], r64
			disp := uint64(binary.LittleEndian.Uint32(code[pos : pos+4]))
			pos += 4
			binary.LittleEndian.PutUint64(m.writeRegion(t, r[rm]+disp, 8), r[reg])
		case rexW == 0 && op == 0x8B && mod == 1: // mov r32, [base+disp8]
			disp := int64(int8(code[pos]))
			pos++
			r[reg] = uint64(binary.LittleEndian.Uint32(m.readRegion(t, uint64(int64(r[rm])+disp), 4)))
		case rexW == 1 && op == 0x8B && mod == 1: // mov r64, [base+disp8]
			disp := int64(int8(code[pos]))
			pos++
			r[reg] = binary.LittleEndian.Uint64(m.readRegion(t, uint64(int64(r[rm])+disp), 8))
		case rexW == 1 && op == 0x8B && mod == 0 && (rm&7) == 4: // loadIdx8
			sib := code[pos]
			pos++
			idx := ((sib >> 3) & 7) | rexX
			base := (sib & 7) | rexB
			r[reg] = binary.LittleEndian.Uint64(m.readRegion(t, r[base]+(r[idx]<<3), 8))
		case rexW == 1 && op == 0x89 && mod == 0 && (rm&7) == 4: // storeIdx8
			sib := code[pos]
			pos++
			idx := ((sib >> 3) & 7) | rexX
			base := (sib & 7) | rexB
			binary.LittleEndian.PutUint64(m.writeRegion(t, r[base]+(r[idx]<<3), 8), r[reg])
		case rexW == 0 && op == 0x89 && mod == 0 && (rm&7) == 4: // storeWIdx4
			sib := code[pos]
			pos++
			idx := ((sib >> 3) & 7) | rexX
			base := (sib & 7) | rexB
			binary.LittleEndian.PutUint32(m.writeRegion(t, r[base]+(r[idx]<<2), 4), uint32(r[reg]))
		case rexW == 1 && op == 0x89 && mod == 3:
			r[rm] = r[reg]
		case rexW == 1 && op == 0x01 && mod == 3:
			r[rm] += r[reg]
		case rexW == 1 && op == 0x29 && mod == 3:
			setSubFlags(r[rm], r[reg])
			r[rm] -= r[reg]
		case rexW == 1 && op == 0x21 && mod == 3:
			r[rm] &= r[reg]
			setLogicFlags(r[rm])
		case rexW == 1 && op == 0x09 && mod == 3:
			r[rm] |= r[reg]
			setLogicFlags(r[rm])
		case rexW == 1 && op == 0x31 && mod == 3:
			r[rm] ^= r[reg]
			setLogicFlags(r[rm])
		case rexW == 1 && op == 0x39 && mod == 3:
			setSubFlags(r[rm], r[reg])
		case rexW == 1 && op == 0x85 && mod == 3:
			setLogicFlags(r[rm] & r[reg])
		case rexW == 1 && op == 0x83 && mod == 3:
			imm := uint64(int64(int8(code[pos])))
			pos++
			switch (mrm >> 3) & 7 {
			case 0:
				r[rm] += imm
			case 5:
				setSubFlags(r[rm], imm)
				r[rm] -= imm
			case 7:
				setSubFlags(r[rm], imm)
			}
		case rexW == 1 && op == 0xC1 && mod == 3:
			s := code[pos] & 63
			pos++
			if ((mrm >> 3) & 7) == 4 {
				r[rm] <<= s
			} else {
				r[rm] >>= s
			}
		case rexW == 1 && op == 0xD3 && mod == 3:
			s := r[x64RCX] & 63
			if ((mrm >> 3) & 7) == 4 {
				r[rm] <<= s
			} else {
				r[rm] >>= s
			}
		case op == 0x0F:
			op2 := mrm
			mrm2 := code[pos]
			pos++
			mod2 := mrm2 >> 6
			reg2 := ((mrm2 >> 3) & 7) | rexR
			rm2 := (mrm2 & 7) | rexB
			switch {
			case rexW == 0 && (op2&0xF0) == 0x90 && mod2 == 3:
				var b uint64
				if emuCondAMD64(op2&0xF, zf, cf, sf, of) {
					b = 1
				}
				r[rm2] = (r[rm2] & ^uint64(0xFF)) | b
			case rexW == 0 && op2 == 0xB6 && mod2 == 3:
				r[reg2] = r[rm2] & 0xFF
			case rexW == 1 && op2 == 0xB6 && mod2 == 0 && (rm2&7) == 4:
				sib := code[pos]
				pos++
				idx := ((sib >> 3) & 7) | rexX
				base := (sib & 7) | rexB
				r[reg2] = uint64(m.readRegion(t, r[base]+r[idx], 1)[0])
			case rexW == 1 && (op2&0xF0) == 0x40 && mod2 == 3:
				if emuCondAMD64(op2&0xF, zf, cf, sf, of) {
					r[reg2] = r[rm2]
				}
			case rexW == 1 && op2 == 0xAF && mod2 == 3:
				r[reg2] = r[reg2] * r[rm2]
			default:
				t.Fatalf("AMD64 emu unknown 0F %#02x at pos=%d", op2, pos)
			}
		default:
			t.Fatalf("AMD64 emu unknown op %#02x at pos=%d", op, pos)
		}
	}
	t.Fatalf("AMD64 emu exceeded maxSteps=%d", maxSteps)
}

func runStrView16Parity(t *testing.T, q StrView16Query, col []StringView16, arena []byte, nulls []uint64, rowBase int, target []byte, wantZeroArenaReads bool) {
	t.Helper()
	words, _, err := EmitARM64StrView16(q)
	if err != nil {
		t.Fatalf("EmitARM64StrView16(%v): %v", q, err)
	}
	x64Code, err := EmitAMD64StrView16(q)
	if err != nil {
		t.Fatalf("EmitAMD64StrView16(%v): %v", q, err)
	}

	makeIn := func() *StrView16Input {
		in := &StrView16Input{
			RowCount:  len(col),
			RowBase:   rowBase,
			Col:       col,
			Arena:     arena,
			Nulls:     nulls,
			ColNoNull: len(nulls) == 0,
			Target:    target,
		}
		if q.Sink == SinkFilterIndices {
			in.OutIndices = make([]uint32, len(col))
		} else if q.Sink == SinkFilterBitmask {
			in.OutBitmask = make([]uint64, (len(col)+63)/64)
		}
		return in
	}

	inRef := makeIn()
	var refRes EvalResult
	refErr := EvalStrView16Fallback(q, inRef, &refRes)

	inA64 := makeIn()
	memA64 := newS16EmuMem(t, inA64)
	emuARM64StrView16(t, words, memA64)
	resA64 := memA64.syncOut(inA64)

	inX64 := makeIn()
	memX64 := newS16EmuMem(t, inX64)
	emuAMD64StrView16(t, x64Code, memX64)
	resX64 := memX64.syncOut(inX64)

	if errors.Is(refErr, ErrBounds) {
		if memA64.oobFlag != 1 || memX64.oobFlag != 1 {
			t.Fatalf("OOB mismatch op=%s sink=%d: ref=ErrBounds a64OOB=%d x64OOB=%d", q.Op, q.Sink, memA64.oobFlag, memX64.oobFlag)
		}
		return
	}
	if refErr != nil {
		t.Fatalf("unexpected fallback err: %v", refErr)
	}
	if memA64.oobFlag != 0 || memX64.oobFlag != 0 {
		t.Fatalf("unexpected OOB flag op=%s sink=%d: a64=%d x64=%d", q.Op, q.Sink, memA64.oobFlag, memX64.oobFlag)
	}
	if wantZeroArenaReads && (memA64.arenaReads != 0 || memX64.arenaReads != 0) {
		t.Fatalf("expected ZERO arena reads op=%s target=%q: a64=%d x64=%d", q.Op, target, memA64.arenaReads, memX64.arenaReads)
	}
	if resA64.Count != refRes.Count || resX64.Count != refRes.Count {
		t.Fatalf("count mismatch op=%s sink=%d target=%q: ref=%d a64=%d x64=%d", q.Op, q.Sink, target, refRes.Count, resA64.Count, resX64.Count)
	}
	if q.Sink == SinkFilterIndices {
		for i := uint64(0); i < refRes.Count; i++ {
			if inA64.OutIndices[i] != inRef.OutIndices[i] || inX64.OutIndices[i] != inRef.OutIndices[i] {
				t.Fatalf("indices[%d] mismatch op=%s target=%q: ref=%d a64=%d x64=%d",
					i, q.Op, target, inRef.OutIndices[i], inA64.OutIndices[i], inX64.OutIndices[i])
			}
		}
	}
	if q.Sink == SinkFilterBitmask {
		for i := range inRef.OutBitmask {
			if inA64.OutBitmask[i] != inRef.OutBitmask[i] || inX64.OutBitmask[i] != inRef.OutBitmask[i] {
				t.Fatalf("bitmask[%d] mismatch op=%s target=%q: ref=%#x a64=%#x x64=%#x",
					i, q.Op, target, inRef.OutBitmask[i], inA64.OutBitmask[i], inX64.OutBitmask[i])
			}
		}
	}
}

func TestStrView16ArenaAndDescriptor(t *testing.T) {
	var arena StringArena
	cases := []string{
		"", "a", "a\x00", "abcd", "abcde", "abcdefghijkl",
		"abcdefghijklm", "café_utf8_long_string_\xff\xfe",
		string(bytes.Repeat([]byte("z"), 1024)),
	}
	for _, s := range cases {
		v := arena.AppendString(s)
		got, ok := ViewBytes(v, arena.Bytes())
		if !ok || string(got) != s {
			t.Fatalf("ViewBytes mismatch for len=%d: ok=%v got=%q", len(s), ok, got)
		}
		if len(s) <= 12 {
			v2 := MakeInlineStringView16([]byte(s))
			if v2 != v {
				t.Fatalf("MakeInlineStringView16 mismatch for %q", s)
			}
		}
	}
	if len(arena.Bytes()) == 0 {
		t.Fatal("expected arena bytes for long strings")
	}
	// Out-of-bounds arena view must fail closed cleanly.
	if _, ok := ViewBytes(StringView16{Len: 13, Tail: uint64(len(arena.Bytes()))}, arena.Bytes()); ok {
		t.Fatal("expected OOB ViewBytes to return false")
	}
	if _, ok := ViewBytes(StringView16{Len: 13, Tail: math.MaxUint64 - 4}, arena.Bytes()); ok {
		t.Fatal("expected wraparound OOB ViewBytes to return false")
	}
	arena.Reset()
	if len(arena.Bytes()) != 0 {
		t.Fatal("expected empty arena after Reset")
	}
}

func TestStrView16ExhaustiveParity(t *testing.T) {
	ops := []StrView16Op{StrOpEq, StrOpNe, StrOpLt, StrOpLe, StrOpGt, StrOpGe, StrOpPrefix}
	sinks := []SinkKind{SinkCount, SinkFilterIndices, SinkFilterBitmask}

	var arena StringArena
	stringsList := []string{
		"",
		"\x00",
		"\x00\x00",
		"a",
		"a\x00",
		"a\x00\x00",
		"ab",
		"abc",
		"abcd",
		"abcd\x00",
		"abcde",
		"abce",
		"abcdef",
		"abcdefg",
		"abcdefgh",
		"abcdefghi",
		"abcdefghij",
		"abcdefghijk",
		"abcdefghijkl",
		"abcdefghijkl\x00",
		"abcdefghijkl\x00\x00",
		"abcdefghijkl\x00x",
		"abcdefghijklm",
		"abcdefghijkln",
		"abcdefghijklz",
		"abcdefghijklmnop",
		"abcdefghijk\xff",
		"abcdefghijkl\xff",
		"café",
		"café_1234567890",
		"\x80\x81\x82\x83",
		"\x80\x81\x82\x83\x84\x85\x86\x87\x88\x89\x8a\x8b\x8c",
		string(bytes.Repeat([]byte("a"), 255)),
		string(bytes.Repeat([]byte("a"), 255)) + "b",
		string(bytes.Repeat([]byte("a"), 1024)),
	}
	col := make([]StringView16, len(stringsList))
	for i, s := range stringsList {
		col[i] = arena.AppendString(s)
	}
	targets := [][]byte{
		[]byte(""),
		[]byte("\x00"),
		[]byte("a"),
		[]byte("a\x00"),
		[]byte("abcd"),
		[]byte("abcd\x00"),
		[]byte("abcdefghijk"),
		[]byte("abcdefghijkl"),
		[]byte("abcdefghijkl\x00"),
		[]byte("abcdefghijklm"),
		[]byte("café"),
		[]byte("café_1234567890"),
		[]byte("\x80\x81\x82\x83"),
		bytes.Repeat([]byte("a"), 255),
		bytes.Repeat([]byte("a"), 1024),
	}
	nulls := []uint64{0b0000_1001_0000_0100_0000_0001}

	for _, op := range ops {
		for _, sink := range sinks {
			q := StrView16Query{Op: op, Sink: sink}
			for _, tgt := range targets {
				runStrView16Parity(t, q, col, arena.Bytes(), nil, 17, tgt, false)
				runStrView16Parity(t, q, col, arena.Bytes(), nulls, 1000, tgt, false)
			}
		}
	}
}

func TestStrView16ZeroArenaDereference(t *testing.T) {
	ops := []StrView16Op{StrOpEq, StrOpNe, StrOpLt, StrOpLe, StrOpGt, StrOpGe, StrOpPrefix}
	// All inline rows (Len <= 12) with zero arena must never touch arena.
	inlineStrings := []string{"", "a", "a\x00", "abcd", "abcde", "abcdefghijkl"}
	inlineCol := make([]StringView16, len(inlineStrings))
	for i, s := range inlineStrings {
		inlineCol[i] = MakeInlineStringView16([]byte(s))
	}
	for _, op := range ops {
		for _, tgt := range [][]byte{[]byte(""), []byte("abcd"), []byte("abcdefghijkl"), []byte("abcdefghijklm")} {
			runStrView16Parity(t, StrView16Query{Op: op, Sink: SinkCount}, inlineCol, nil, nil, 0, tgt, true)
		}
	}

	// Long rows (Len > 12) with corrupt Tail MUST perform zero arena reads when:
	//   - StrOpPrefix with TargetLen <= 4
	//   - StrOpEq / StrOpNe with different length
	//   - StrOpLt / StrOpLe / StrOpGt / StrOpGe with different 4-byte Prefix or TargetLen <= 4
	longCorrupt := []StringView16{
		{Len: 20, Prefix: 0x61626364, Tail: 0xDEADBEEF}, // "abcd..."
		{Len: 50, Prefix: 0x78797a7a, Tail: 0xCAFEBABE}, // "xyzz..."
	}
	runStrView16Parity(t, StrView16Query{Op: StrOpPrefix, Sink: SinkCount}, longCorrupt, nil, nil, 0, []byte(""), true)
	runStrView16Parity(t, StrView16Query{Op: StrOpPrefix, Sink: SinkCount}, longCorrupt, nil, nil, 0, []byte("ab"), true)
	runStrView16Parity(t, StrView16Query{Op: StrOpPrefix, Sink: SinkCount}, longCorrupt, nil, nil, 0, []byte("abcd"), true)
	runStrView16Parity(t, StrView16Query{Op: StrOpEq, Sink: SinkCount}, longCorrupt, nil, nil, 0, []byte("abcd"), true)
	runStrView16Parity(t, StrView16Query{Op: StrOpNe, Sink: SinkCount}, longCorrupt, nil, nil, 0, []byte("abcd"), true)
	runStrView16Parity(t, StrView16Query{Op: StrOpLt, Sink: SinkCount}, longCorrupt, nil, nil, 0, []byte("abcd"), true)
	runStrView16Parity(t, StrView16Query{Op: StrOpGt, Sink: SinkCount}, longCorrupt, nil, nil, 0, []byte("zzzzzzzzzzzzzzzz"), true)
}

func TestStrView16OOBArenaSafety(t *testing.T) {
	arena := []byte("abcdefghijklmnopqrstuvwx") // 24 bytes
	tgt := []byte("abcdefghijklm")              // 13 bytes (matches prefix "abcd")
	oobDescriptors := []StringView16{
		{Len: 13, Prefix: 0x61626364, Tail: uint64(len(arena)) + 1},
		{Len: 13, Prefix: 0x61626364, Tail: uint64(len(arena)) - 5},
		{Len: 13, Prefix: 0x61626364, Tail: math.MaxUint64 - 4},
		{Len: 0xFFFFFFFF, Prefix: 0x61626364, Tail: 0},
	}
	ops := []StrView16Op{StrOpEq, StrOpNe, StrOpLt, StrOpLe, StrOpGt, StrOpGe, StrOpPrefix}
	for _, op := range ops {
		for _, desc := range oobDescriptors {
			col := []StringView16{desc}
			// Eq/Ne short-circuit on Len != targetLen (13) with zero arena reads.
			if (op == StrOpEq || op == StrOpNe) && desc.Len != uint32(len(tgt)) {
				runStrView16Parity(t, StrView16Query{Op: op, Sink: SinkCount}, col, arena, nil, 0, tgt, true)
				continue
			}
			in := &StrView16Input{RowCount: 1, Col: col, Arena: arena, ColNoNull: true, Target: tgt}
			var res EvalResult
			if err := EvalStrView16Fallback(StrView16Query{Op: op, Sink: SinkCount}, in, &res); !errors.Is(err, ErrBounds) {
				t.Fatalf("fallback expected ErrBounds op=%s desc=%+v got %v", op, desc, err)
			}
			runStrView16Parity(t, StrView16Query{Op: op, Sink: SinkCount}, col, arena, nil, 0, tgt, true)
		}
	}
}

func TestStrView16BatchBoundariesAndFuzz(t *testing.T) {
	sizes := []int{0, 1, 7, 64, 65, 1025}
	rng := rand.New(rand.NewSource(42))
	var arena StringArena
	maxN := 1025
	col := make([]StringView16, maxN)
	nulls := make([]uint64, (maxN+63)/64)
	alphabet := []byte{'a', 'b', 'c', 'd', 0, 0x7f, 0x80, 0xff}
	for i := range maxN {
		var l int
		switch i % 6 {
		case 0:
			l = rng.Intn(5)
		case 1:
			l = 4 + rng.Intn(9)
		case 2:
			l = 12
		case 3:
			l = 13 + rng.Intn(20)
		case 4:
			l = 13
		default:
			l = rng.Intn(40)
		}
		buf := make([]byte, l)
		// Force frequent 4-byte and 12-byte prefix ties.
		for j := range l {
			if j < 4 && i%3 == 0 {
				buf[j] = 'a'
			} else if j < 12 && i%5 == 0 {
				buf[j] = 'a'
			} else {
				buf[j] = alphabet[rng.Intn(len(alphabet))]
			}
		}
		col[i] = arena.Append(buf)
		if i%7 == 0 {
			nulls[uint(i)>>6] |= 1 << (uint(i) & 63)
		}
	}
	ops := []StrView16Op{StrOpEq, StrOpNe, StrOpLt, StrOpLe, StrOpGt, StrOpGe, StrOpPrefix}
	sinks := []SinkKind{SinkCount, SinkFilterIndices, SinkFilterBitmask}
	target := []byte("aaaaaaaaaaaa")
	for _, n := range sizes {
		nw := (n + 63) / 64
		for _, op := range ops {
			for _, sink := range sinks {
				q := StrView16Query{Op: op, Sink: sink}
				runStrView16Parity(t, q, col[:n], arena.Bytes(), nulls[:nw], 33, target, false)
			}
		}
	}

	// Randomized stress loop scaled for -race.
	iters := scaleRaceIters(100)
	for range iters {
		op := ops[rng.Intn(len(ops))]
		sink := sinks[rng.Intn(len(sinks))]
		tl := rng.Intn(18)
		tgt := make([]byte, tl)
		for j := range tl {
			if j < 4 && rng.Intn(2) == 0 {
				tgt[j] = 'a'
			} else {
				tgt[j] = alphabet[rng.Intn(len(alphabet))]
			}
		}
		n := 1 + rng.Intn(80)
		nw := (n + 63) / 64
		runStrView16Parity(t, StrView16Query{Op: op, Sink: sink}, col[:n], arena.Bytes(), nulls[:nw], rng.Intn(500), tgt, false)
	}
}

func TestStrView16FallbackZeroAllocs(t *testing.T) {
	var arena StringArena
	col := make([]StringView16, 128)
	for i := range col {
		switch i % 4 {
		case 0:
			col[i] = arena.AppendString("abcd")
		case 1:
			col[i] = arena.AppendString("abcdefghijkl")
		case 2:
			col[i] = arena.AppendString("abcdefghijklm_long_arena_str")
		default:
			col[i] = arena.AppendString("xyz")
		}
	}
	nulls := []uint64{0x5555, 0xAAAA}
	outIdx := make([]uint32, len(col))
	outMask := make([]uint64, (len(col)+63)/64)
	target := []byte("abcdefghijklm")
	for _, op := range []StrView16Op{StrOpEq, StrOpNe, StrOpLt, StrOpGt, StrOpPrefix} {
		for _, sink := range []SinkKind{SinkCount, SinkFilterIndices, SinkFilterBitmask} {
			q := StrView16Query{Op: op, Sink: sink}
			in := &StrView16Input{
				RowCount:   len(col),
				Col:        col,
				Arena:      arena.Bytes(),
				Nulls:      nulls,
				Target:     target,
				OutIndices: outIdx,
				OutBitmask: outMask,
			}
			var res EvalResult
			allocs := testing.AllocsPerRun(50, func() {
				if err := EvalStrView16Fallback(q, in, &res); err != nil {
					t.Fatalf("unexpected err: %v", err)
				}
			})
			if allocs != 0 {
				t.Fatalf("EvalStrView16Fallback op=%s sink=%d allocated %.2f allocs/run (want 0)", op, sink, allocs)
			}
		}
	}
}

func TestStrView16SelfCheckAndValidation(t *testing.T) {
	if err := ValidateStrView16Query(StrView16Query{Op: StrOpNone, Sink: SinkCount}); !errors.Is(err, ErrInvalidIR) {
		t.Fatalf("expected ErrInvalidIR for StrOpNone, got %v", err)
	}
	if err := ValidateStrView16Query(StrView16Query{Op: StrOpEq, Sink: SinkSumI64}); !errors.Is(err, ErrInvalidIR) {
		t.Fatalf("expected ErrInvalidIR for SinkSumI64, got %v", err)
	}
	if err := CheckStrView16Bounds(StrView16Query{Op: StrOpEq, Sink: SinkFilterIndices}, &StrView16Input{RowCount: 4, Col: make([]StringView16, 4)}); !errors.Is(err, ErrBounds) {
		t.Fatalf("expected ErrBounds for missing OutIndices, got %v", err)
	}
	if err := CheckStrView16Bounds(StrView16Query{Op: StrOpEq, Sink: SinkFilterBitmask}, &StrView16Input{RowCount: 4, Col: make([]StringView16, 4)}); !errors.Is(err, ErrBounds) {
		t.Fatalf("expected ErrBounds for missing OutBitmask, got %v", err)
	}
	for _, op := range []StrView16Op{StrOpEq, StrOpLt, StrOpPrefix} {
		for _, sink := range []SinkKind{SinkCount, SinkFilterIndices, SinkFilterBitmask} {
			q := StrView16Query{Op: op, Sink: sink}
			words, _, err := EmitARM64StrView16(q)
			if err != nil {
				t.Fatal(err)
			}
			if err := verifyStrView16SelfCheck(q, func(in *StrView16Input) (EvalResult, error) {
				mem := newS16EmuMem(t, in)
				emuARM64StrView16(t, words, mem)
				res := mem.syncOut(in)
				if mem.oobFlag != 0 {
					return res, ErrBounds
				}
				return res, nil
			}); err != nil {
				t.Fatalf("selfcheck failed op=%s sink=%d: %v", op, sink, err)
			}
		}
	}
}

func TestStrView16ARM64VerifierRejectsAdversarial(t *testing.T) {
	bad := []struct {
		name  string
		words []uint32
	}{
		{"empty", nil},
		{"no_ret", []uint32{0xD2800001}},
		{"early_ret", []uint32{a64RET, a64RET}},
		{"svc", []uint32{0xD4000001, a64RET}},
		{"brk", []uint32{0xD4200000, a64RET}},
		{"bl", []uint32{0x94000001, a64RET}},
		{"br", []uint32{0xD61F0020, a64RET}},
		{"msr", []uint32{0xD5181000, a64RET}},
		{"write_x0", []uint32{0xD2800000, a64RET}},
		{"write_x16", []uint32{0xD2800010, a64RET}},
		{"write_x19", []uint32{0xD2800013, a64RET}},
		{"write_x30", []uint32{0xD280001E, a64RET}},
		{"read_x19", []uint32{0xAA1303E1, a64RET}},
		{"forged_ptr_deref", []uint32{0xD2800003, 0xF9400064, a64RET}},     // MOVZ X3,#0; LDR X4,[X3,#0]
		{"write_readonly_args", []uint32{0xD2800023, 0xF9000803, a64RET}},  // STR X3,[X0,#16] (ColPtr)
		{"leak_ptr_to_outcount", []uint32{0xF9400803, 0xF9002C03, a64RET}}, // LDR X3,[X0,#16]; STR X3,[X0,#88]
		{"double_indirection", []uint32{
			0xF9400806, // LDR X6,[X0,#16] (colPtr)
			0x8B0100C7, // ADD X7,X6,X1 (colElem)
			0xF94004E5, // LDR X5,[X7,#8] (row.Tail -> untainted!)
			0x386168A4, // LDRB W4,[X5,X1] (MUST REJECT!)
			a64RET,
		}},
		{"write_col_ptr_memory", []uint32{
			0xF9400806, // LDR X6,[X0,#16] (colPtr)
			0xF82178C1, // STR X1,[X6,X1,LSL #3]
			a64RET,
		}},
		{"backward_uncond_b", []uint32{0xD2800003, 0x17FFFFFF, a64RET}},
		{"backward_wrong_cond", []uint32{0x91000421, 0xEB02003F, 0x54FFFFC1, a64RET}}, // B.NE
		{"backward_no_inc", []uint32{0xD2800003, 0xEB02003F, 0x54FFFFCB, a64RET}},
		{"backward_clobber_counter", []uint32{
			0xD2800001, // pc=0: MOVZ X1,#0
			0xD2800001, // pc=1: MOVZ X1,#0 (clobbers counter!)
			0x91000421, // pc=2: ADD X1,X1,#1
			0xEB02003F, // pc=3: CMP X1,X2
			0x54FFFF8B, // pc=4: B.LT pc=0
			a64RET,
		}},
		{"unreachable_mem", []uint32{
			0x14000002, // B pc=2 (RET)
			0xF9400003, // pc=1: unreachable LDR
			a64RET,
		}},
		{"three_backward_loops", []uint32{
			0xD2800003, 0x91000463, 0xEB02007F, 0x54FFFFAB,
			0xD2800004, 0x91000484, 0xEB02009F, 0x54FFFFAB,
			0xD2800005, 0x910004A5, 0xEB0200BF, 0x54FFFFAB,
			a64RET,
		}},
	}
	for _, tc := range bad {
		if err := VerifyARM64StrView16Code(tc.words); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("ARM64 verifier accepted adversarial case %q: err=%v", tc.name, err)
		}
	}
}

func TestStrView16AMD64VerifierRejectsAdversarial(t *testing.T) {
	mustReject := func(name string, code []byte) {
		t.Helper()
		if err := VerifyAMD64StrView16Code(code); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("AMD64 verifier accepted adversarial case %q: err=%v", name, err)
		}
	}

	mustReject("empty", nil)
	mustReject("no_ret", []byte{0x48, 0x31, 0xC0})
	mustReject("early_ret", []byte{0xC3, 0xC3})
	mustReject("syscall", []byte{0x0F, 0x05, 0xC3})
	mustReject("int3", []byte{0xCC, 0xC3})
	mustReject("call_rel32", []byte{0xE8, 0, 0, 0, 0, 0xC3})
	mustReject("vex_prefix", []byte{0xC5, 0xF8, 0x77, 0xC3})

	// Write forbidden registers (RBP, R14, RDI).
	var a x64Asm
	a.movImm64(5, 0) // RBP
	a.emit(0xC3)
	mustReject("write_rbp", a.b)

	a = x64Asm{}
	a.movImm64(14, 0) // R14 (g)
	a.emit(0xC3)
	mustReject("write_r14", a.b)

	a = x64Asm{}
	a.movImm64(x64RDI, 0) // argsPtr
	a.emit(0xC3)
	mustReject("write_rdi", a.b)

	// Forged pointer dereference.
	a = x64Asm{}
	a.movImm64(x64RAX, 0)
	a.loadWDisp8(x64R9, x64RAX, 0)
	a.emit(0xC3)
	mustReject("forged_ptr_deref", a.b)

	// Write to read-only args field (offStr16ColPtr = 16).
	a = x64Asm{}
	a.movImm64(x64RAX, 1)
	a.storeDisp32(x64RDI, x64RAX, offStr16ColPtr)
	a.emit(0xC3)
	mustReject("write_readonly_args", a.b)

	// Leak pointer into offStr16OutCount.
	a = x64Asm{}
	a.loadDisp32(x64RAX, x64RDI, offStr16ColPtr)
	a.storeDisp32(x64RDI, x64RAX, offStr16OutCount)
	a.emit(0xC3)
	mustReject("leak_ptr_to_outcount", a.b)

	// Double indirection through row.Tail.
	a = x64Asm{}
	a.loadDisp32(x64RAX, x64RDI, offStr16ColPtr)
	a.addRR(x64RAX, x64RSI)
	a.loadQDisp8(x64R9, x64RAX, 8)
	a.loadZXByteSIB(x64RDX, x64R9, x64RSI)
	a.emit(0xC3)
	mustReject("double_indirection", a.b)

	// Backward unconditional JMP.
	a = x64Asm{}
	loop := len(a.b)
	a.movImm64(x64RAX, 1)
	j := a.jmpRel32()
	a.patchRel32(j, loop)
	a.emit(0xC3)
	mustReject("backward_jmp", a.b)

	// Backward Jcc with wrong condition (JNE instead of JB).
	a = x64Asm{}
	loop = len(a.b)
	a.movImm64(x64RAX, 1)
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	j = a.jccRel32(x64CondNE)
	a.patchRel32(j, loop)
	a.emit(0xC3)
	mustReject("backward_wrong_cond", a.b)

	// Clobber loop counter inside loop.
	a = x64Asm{}
	loop = len(a.b)
	a.movImm64(x64RSI, 0)
	a.addImm1(x64RSI)
	a.cmpRR(x64RSI, x64R8)
	j = a.jccRel32(x64CondB)
	a.patchRel32(j, loop)
	a.emit(0xC3)
	mustReject("backward_clobber_counter", a.b)

	// Mid-instruction branch target.
	a = x64Asm{}
	j = a.jmpRel32()
	a.movImm64(x64RAX, 0)
	a.patchRel32(j, j+5) // inside movImm64
	a.emit(0xC3)
	mustReject("mid_inst_branch", a.b)

	// Unreachable memory instruction.
	a = x64Asm{}
	j = a.jmpRel32()
	a.loadDisp32(x64RAX, x64RDI, offStr16RowCount)
	a.patchRel32(j, len(a.b))
	a.emit(0xC3)
	mustReject("unreachable_mem", a.b)
}

func TestBuildStrProbeTableIntoParityAndZeroAlloc(t *testing.T) {
	strs := []string{
		"", "a", "paid", "123456789012", // inline <= 12 B
		"1234567890123",                        // 13 B arena
		"550e8400-e29b-41d4-a716-446655440000", // 36 B UUID
		"paid",                                 // duplicate inline
		"550e8400-e29b-41d4-a716-446655440000", // duplicate arena
		"shipped_express_international_priority",
	}
	bs := make([][]byte, len(strs))
	for i, s := range strs {
		bs[i] = []byte(s)
	}
	want := BuildStrProbeTable(bs)

	var gotB, gotS StrProbeTable
	BuildStrProbeTableInto(&gotB, bs)
	BuildStrProbeTableStringsInto(&gotS, strs)
	if !reflect.DeepEqual(gotB, want) {
		t.Fatalf("BuildStrProbeTableInto mismatch:\ngot:  %+v\nwant: %+v", gotB, want)
	}
	if !reflect.DeepEqual(gotS, want) {
		t.Fatalf("BuildStrProbeTableStringsInto mismatch:\ngot:  %+v\nwant: %+v", gotS, want)
	}

	// Empty input resets lengths without nil-ing capacity.
	BuildStrProbeTableInto(&gotB, nil)
	BuildStrProbeTableStringsInto(&gotS, nil)
	if len(gotB.Keys) != 0 || len(gotB.Arena) != 0 || len(gotB.Occupied) != 0 {
		t.Fatalf("BuildStrProbeTableInto(nil) not empty: %+v", gotB)
	}
	if len(gotS.Keys) != 0 || len(gotS.Arena) != 0 || len(gotS.Occupied) != 0 {
		t.Fatalf("BuildStrProbeTableStringsInto(nil) not empty: %+v", gotS)
	}

	// Warm rebuild must allocate 0 B/op.
	BuildStrProbeTableInto(&gotB, bs)
	BuildStrProbeTableStringsInto(&gotS, strs)
	if allocs := testing.AllocsPerRun(100, func() {
		BuildStrProbeTableInto(&gotB, bs)
	}); allocs != 0 {
		t.Fatalf("BuildStrProbeTableInto warm allocs = %.2f, want 0", allocs)
	}
	if allocs := testing.AllocsPerRun(100, func() {
		BuildStrProbeTableStringsInto(&gotS, strs)
	}); allocs != 0 {
		t.Fatalf("BuildStrProbeTableStringsInto warm allocs = %.2f, want 0", allocs)
	}
}
