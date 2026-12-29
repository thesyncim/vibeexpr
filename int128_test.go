package exprjit

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"math/rand/v2"
	"testing"
)

// Pure-Go virtual memory for deterministic ARM64 & AMD64 emulation (zero unsafe).
type i128MemRegion struct {
	base uint64
	data []byte
}

type i128Mem struct {
	regions []i128MemRegion
	next    uint64
}

func newI128Mem() *i128Mem {
	return &i128Mem{next: 0x1000_0000}
}

func (m *i128Mem) alloc(size int) uint64 {
	addr := m.next
	allocSize := size
	if allocSize == 0 {
		allocSize = 16
	}
	m.regions = append(m.regions, i128MemRegion{base: addr, data: make([]byte, allocSize)})
	step := (uint64(allocSize) + 0xFFFF) &^ 0xFFFF
	m.next += step + 0x10000
	return addr
}

func (m *i128Mem) slice(t *testing.T, addr uint64, size int) []byte {
	t.Helper()
	for i := range m.regions {
		r := &m.regions[i]
		if addr >= r.base && addr+uint64(size) <= r.base+uint64(len(r.data)) {
			off := addr - r.base
			return r.data[off : off+uint64(size)]
		}
	}
	t.Fatalf("emulated memory fault: addr=%#x size=%d", addr, size)
	return nil
}

func (m *i128Mem) loadU64(t *testing.T, addr uint64) uint64 {
	return binary.LittleEndian.Uint64(m.slice(t, addr, 8))
}

func (m *i128Mem) storeU64(t *testing.T, addr, v uint64) {
	binary.LittleEndian.PutUint64(m.slice(t, addr, 8), v)
}

func (m *i128Mem) storeU32(t *testing.T, addr uint64, v uint32) {
	binary.LittleEndian.PutUint32(m.slice(t, addr, 4), v)
}

func (m *i128Mem) storeI128s(t *testing.T, addr uint64, xs []Int128) {
	if len(xs) == 0 {
		return
	}
	b := m.slice(t, addr, len(xs)*16)
	for i, x := range xs {
		binary.LittleEndian.PutUint64(b[i*16:], x.Lo)
		binary.LittleEndian.PutUint64(b[i*16+8:], uint64(x.Hi))
	}
}

func (m *i128Mem) loadI128s(t *testing.T, addr uint64, dst []Int128) {
	if len(dst) == 0 {
		return
	}
	b := m.slice(t, addr, len(dst)*16)
	for i := range dst {
		dst[i] = Int128{
			Lo: binary.LittleEndian.Uint64(b[i*16:]),
			Hi: int64(binary.LittleEndian.Uint64(b[i*16+8:])),
		}
	}
}

func (m *i128Mem) storeU64s(t *testing.T, addr uint64, xs []uint64) {
	if len(xs) == 0 {
		return
	}
	b := m.slice(t, addr, len(xs)*8)
	for i, x := range xs {
		binary.LittleEndian.PutUint64(b[i*8:], x)
	}
}

func (m *i128Mem) loadU64s(t *testing.T, addr uint64, dst []uint64) {
	if len(dst) == 0 {
		return
	}
	b := m.slice(t, addr, len(dst)*8)
	for i := range dst {
		dst[i] = binary.LittleEndian.Uint64(b[i*8:])
	}
}

func (m *i128Mem) loadU32s(t *testing.T, addr uint64, dst []uint32) {
	if len(dst) == 0 {
		return
	}
	b := m.slice(t, addr, len(dst)*4)
	for i := range dst {
		dst[i] = binary.LittleEndian.Uint32(b[i*4:])
	}
}

type i128EmuSetup struct {
	mem                                      *i128Mem
	argsAddr                                 uint64
	outIdxAddr, outBmAddr                    uint64
	hashKeysAddr, hashSumsAddr, hashCntsAddr uint64
	hashTouchedAddr                          uint64
	hasNull                                  bool
}

func setupI128Emu(t *testing.T, in *Int128Input, res *Int128Result) i128EmuSetup {
	t.Helper()
	m := newI128Mem()
	s := i128EmuSetup{mem: m, argsAddr: m.alloc(int(int128ArgsSize))}
	m.storeU64(t, s.argsAddr+uint64(offI128RowCount), uint64(in.RowCount))
	m.storeU64(t, s.argsAddr+uint64(offI128RowBase), uint64(in.RowBase))
	if len(in.Col) > 0 {
		colAddr := m.alloc(len(in.Col) * 16)
		m.storeI128s(t, colAddr, in.Col)
		m.storeU64(t, s.argsAddr+uint64(offI128ColPtr), colAddr)
	}
	if !in.ColNoNull && len(in.Nulls) > 0 {
		nullAddr := m.alloc(len(in.Nulls) * 8)
		m.storeU64s(t, nullAddr, in.Nulls)
		m.storeU64(t, s.argsAddr+uint64(offI128NullsPtr), nullAddr)
		m.storeU64(t, s.argsAddr+uint64(offI128HasNull), 1)
		s.hasNull = true
	}
	m.storeU64(t, s.argsAddr+uint64(offI128ParamALo), in.ParamA.Lo)
	m.storeU64(t, s.argsAddr+uint64(offI128ParamAHi), uint64(in.ParamA.Hi))
	m.storeU64(t, s.argsAddr+uint64(offI128ParamBLo), in.ParamB.Lo)
	m.storeU64(t, s.argsAddr+uint64(offI128ParamBHi), uint64(in.ParamB.Hi))

	m.storeU64(t, s.argsAddr+uint64(offI128OutCount), res.Count)
	m.storeU64(t, s.argsAddr+uint64(offI128OutSumLo), res.Sum.Lo)
	m.storeU64(t, s.argsAddr+uint64(offI128OutSumHi), uint64(res.Sum.Hi))
	m.storeU64(t, s.argsAddr+uint64(offI128OutMinLo), res.Min.Lo)
	m.storeU64(t, s.argsAddr+uint64(offI128OutMinHi), uint64(res.Min.Hi))
	m.storeU64(t, s.argsAddr+uint64(offI128OutMaxLo), res.Max.Lo)
	m.storeU64(t, s.argsAddr+uint64(offI128OutMaxHi), uint64(res.Max.Hi))
	if res.HasMin {
		m.storeU64(t, s.argsAddr+uint64(offI128HasMin), 1)
	}
	if len(in.OutIndices) > 0 {
		s.outIdxAddr = m.alloc(len(in.OutIndices) * 4)
		m.storeU64(t, s.argsAddr+uint64(offI128OutIndicesPtr), s.outIdxAddr)
	}
	if len(in.OutBitmask) > 0 {
		s.outBmAddr = m.alloc(len(in.OutBitmask) * 8)
		m.storeU64(t, s.argsAddr+uint64(offI128OutBitmaskPtr), s.outBmAddr)
	}
	if len(in.HashKeys) > 0 {
		s.hashKeysAddr = m.alloc(len(in.HashKeys) * 16)
		m.storeI128s(t, s.hashKeysAddr, in.HashKeys)
		m.storeU64(t, s.argsAddr+uint64(offI128HashKeysPtr), s.hashKeysAddr)
		s.hashSumsAddr = m.alloc(len(in.HashSums) * 16)
		m.storeI128s(t, s.hashSumsAddr, in.HashSums)
		m.storeU64(t, s.argsAddr+uint64(offI128HashSumsPtr), s.hashSumsAddr)
		s.hashCntsAddr = m.alloc(len(in.HashCounts) * 8)
		m.storeU64s(t, s.hashCntsAddr, in.HashCounts)
		m.storeU64(t, s.argsAddr+uint64(offI128HashCountsPtr), s.hashCntsAddr)
		m.storeU64(t, s.argsAddr+uint64(offI128HashCap), uint64(len(in.HashKeys)))
	}
	m.storeU64(t, s.argsAddr+uint64(offI128HashGroups), res.HashGroups)
	if len(in.HashTouched) > 0 {
		s.hashTouchedAddr = m.alloc(len(in.HashTouched) * 4)
		m.storeU64(t, s.argsAddr+uint64(offI128HashTouchedPtr), s.hashTouchedAddr)
		m.storeU64(t, s.argsAddr+uint64(offI128HashTouchedCap), uint64(len(in.HashTouched)))
	}
	m.storeU64(t, s.argsAddr+uint64(offI128HashTouchedLen), res.HashTouchedLen)
	if res.HashOverflow {
		m.storeU64(t, s.argsAddr+uint64(offI128HashOverflow), 1)
	}
	return s
}

func (s *i128EmuSetup) finish(t *testing.T, in *Int128Input, res *Int128Result) {
	t.Helper()
	m := s.mem
	res.Count = m.loadU64(t, s.argsAddr+uint64(offI128OutCount))
	res.Sum = Int128{
		Lo: m.loadU64(t, s.argsAddr+uint64(offI128OutSumLo)),
		Hi: int64(m.loadU64(t, s.argsAddr+uint64(offI128OutSumHi))),
	}
	res.Min = Int128{
		Lo: m.loadU64(t, s.argsAddr+uint64(offI128OutMinLo)),
		Hi: int64(m.loadU64(t, s.argsAddr+uint64(offI128OutMinHi))),
	}
	res.Max = Int128{
		Lo: m.loadU64(t, s.argsAddr+uint64(offI128OutMaxLo)),
		Hi: int64(m.loadU64(t, s.argsAddr+uint64(offI128OutMaxHi))),
	}
	res.HasMin = m.loadU64(t, s.argsAddr+uint64(offI128HasMin)) != 0
	res.HashGroups = m.loadU64(t, s.argsAddr+uint64(offI128HashGroups))
	res.HashTouchedLen = m.loadU64(t, s.argsAddr+uint64(offI128HashTouchedLen))
	res.HashOverflow = m.loadU64(t, s.argsAddr+uint64(offI128HashOverflow)) != 0
	if s.outIdxAddr != 0 {
		m.loadU32s(t, s.outIdxAddr, in.OutIndices)
	}
	if s.outBmAddr != 0 {
		m.loadU64s(t, s.outBmAddr, in.OutBitmask)
	}
	if s.hashKeysAddr != 0 {
		m.loadI128s(t, s.hashKeysAddr, in.HashKeys)
		m.loadI128s(t, s.hashSumsAddr, in.HashSums)
		m.loadU64s(t, s.hashCntsAddr, in.HashCounts)
	}
	if s.hashTouchedAddr != 0 {
		m.loadU32s(t, s.hashTouchedAddr, in.HashTouched)
	}
}

func i128AddFlags(a, b, cin uint64) (sum uint64, n, z, c, v bool) {
	s1, c1 := bits.Add64(a, b, 0)
	s2, c2 := bits.Add64(s1, cin, 0)
	sum = s2
	n = (sum >> 63) != 0
	z = sum == 0
	c = (c1 | c2) != 0
	v = ((^(a ^ b)) & (a ^ sum) >> 63) != 0
	return
}

func a64CondTrue(cond uint32, n, z, c, v bool) bool {
	switch cond & 15 {
	case a64CondEQ:
		return z
	case a64CondNE:
		return !z
	case a64CondHS:
		return c
	case a64CondCC:
		return !c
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

func x64CondTrue(cond uint8, cf, zf, sf, of bool) bool {
	switch cond & 15 {
	case x64CondE:
		return zf
	case x64CondNE:
		return !zf
	case x64CondB:
		return cf
	case x64CondAE:
		return !cf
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

func emuARM64Int128(t *testing.T, words []uint32, m *i128Mem, argsAddr uint64) {
	t.Helper()
	var regs [16]uint64
	regs[0] = argsAddr
	var nf, zf, cf, vf bool
	getReg := func(r uint32) uint64 {
		if r == 31 {
			return 0
		}
		return regs[r]
	}
	setReg := func(r uint32, val uint64) {
		if r == 31 {
			return
		}
		if r == 0 || r >= 16 {
			t.Fatalf("ARM64 emu forbidden dst write X%d", r)
		}
		regs[r] = val
	}

	pc := 0
	for steps := 0; steps < 5_000_000; steps++ {
		if pc < 0 || pc >= len(words) {
			t.Fatalf("ARM64 emu pc=%d out of range", pc)
		}
		w := words[pc]
		if w == a64RET {
			return
		}
		rd := w & 31
		rn := (w >> 5) & 31
		rm := (w >> 16) & 31
		nextPC := pc + 1

		switch {
		case (w & 0xFF800000) == 0xD2800000: // MOVZ
			hw := (w >> 21) & 3
			imm16 := uint64((w >> 5) & 0xFFFF)
			setReg(rd, imm16<<(hw*16))
		case (w & 0xFF800000) == 0xF2800000: // MOVK
			hw := (w >> 21) & 3
			imm16 := uint64((w >> 5) & 0xFFFF)
			shift := hw * 16
			setReg(rd, (getReg(rd)&^(uint64(0xFFFF)<<shift))|(imm16<<shift))
		case (w & 0xFF800000) == 0x92800000: // MOVN
			hw := (w >> 21) & 3
			imm16 := uint64((w >> 5) & 0xFFFF)
			setReg(rd, ^(imm16 << (hw * 16)))
		case (w & 0xFFC00000) == 0x91000000: // ADD imm
			imm := uint64((w >> 10) & 0xFFF)
			setReg(rd, getReg(rn)+imm)
		case (w & 0xFFC00000) == 0xD1000000: // SUB imm
			imm := uint64((w >> 10) & 0xFFF)
			setReg(rd, getReg(rn)-imm)
		case (w & 0xFFC00000) == 0xF1000000: // SUBS imm
			imm := uint64((w >> 10) & 0xFFF)
			var res uint64
			res, nf, zf, cf, vf = i128AddFlags(getReg(rn), ^imm, 1)
			setReg(rd, res)
		case (w & 0xFFE0FC00) == 0x8B000000: // ADD reg
			setReg(rd, getReg(rn)+getReg(rm))
		case (w & 0xFFE0FC00) == 0xCB000000: // SUB reg
			setReg(rd, getReg(rn)-getReg(rm))
		case (w & 0xFFE0FC00) == 0xAB000000: // ADDS
			var res uint64
			res, nf, zf, cf, vf = i128AddFlags(getReg(rn), getReg(rm), 0)
			setReg(rd, res)
		case (w & 0xFFE0FC00) == 0xBA000000: // ADCS
			var cin uint64
			if cf {
				cin = 1
			}
			var res uint64
			res, nf, zf, cf, vf = i128AddFlags(getReg(rn), getReg(rm), cin)
			setReg(rd, res)
		case (w & 0xFFE0FC00) == 0xEB000000: // SUBS
			var res uint64
			res, nf, zf, cf, vf = i128AddFlags(getReg(rn), ^getReg(rm), 1)
			setReg(rd, res)
		case (w & 0xFFE0FC00) == 0xFA000000: // SBCS
			var cin uint64
			if cf {
				cin = 1
			}
			var res uint64
			res, nf, zf, cf, vf = i128AddFlags(getReg(rn), ^getReg(rm), cin)
			setReg(rd, res)
		case (w & 0xFFE0FC00) == 0x8A000000: // AND
			setReg(rd, getReg(rn)&getReg(rm))
		case (w & 0xFFE0FC00) == 0xAA000000: // ORR
			setReg(rd, getReg(rn)|getReg(rm))
		case (w & 0xFFE0FC00) == 0xCA000000: // EOR
			setReg(rd, getReg(rn)^getReg(rm))
		case (w & 0xFFE0FC00) == 0x9B007C00: // MUL
			setReg(rd, getReg(rn)*getReg(rm))
		case (w & 0xFFE0FC00) == 0x9AC02000: // LSLV
			setReg(rd, getReg(rn)<<(getReg(rm)&63))
		case (w & 0xFFE0FC00) == 0x9AC02400: // LSRV
			setReg(rd, getReg(rn)>>(getReg(rm)&63))
		case (w & 0xFFC00000) == 0xD3400000: // UBFM
			immr := (w >> 16) & 63
			imms := (w >> 10) & 63
			src := getReg(rn)
			if imms == 63 {
				setReg(rd, src>>immr)
			} else if imms < immr {
				shift := 64 - immr
				setReg(rd, (src<<(shift))&(^uint64(0)))
			} else {
				t.Fatalf("ARM64 emu unsupported UBFM immr=%d imms=%d", immr, imms)
			}
		case (w & 0xFFE00C00) == 0x9A800000: // CSEL
			cond := (w >> 12) & 15
			if a64CondTrue(cond, nf, zf, cf, vf) {
				setReg(rd, getReg(rn))
			} else {
				setReg(rd, getReg(rm))
			}
		case (w & 0xFFE00C00) == 0x9A800400: // CSINC
			cond := (w >> 12) & 15
			if a64CondTrue(cond, nf, zf, cf, vf) {
				setReg(rd, getReg(rn))
			} else {
				setReg(rd, getReg(rm)+1)
			}
		case (w & 0xFFC00000) == 0xF9400000: // LDR [Xn, #uimm*8]
			off := uint64(((w >> 10) & 0xFFF) << 3)
			setReg(rd, m.loadU64(t, getReg(rn)+off))
		case (w & 0xFFC00000) == 0xF9000000: // STR [Xn, #uimm*8]
			off := uint64(((w >> 10) & 0xFFF) << 3)
			m.storeU64(t, getReg(rn)+off, getReg(rd))
		case (w & 0xFFE0FC00) == 0xF8607800: // LDR [Xn, Xm, LSL #3]
			setReg(rd, m.loadU64(t, getReg(rn)+(getReg(rm)<<3)))
		case (w & 0xFFE0FC00) == 0xF8207800: // STR [Xn, Xm, LSL #3]
			m.storeU64(t, getReg(rn)+(getReg(rm)<<3), getReg(rd))
		case (w & 0xFFE0FC00) == 0xB8207800: // STR Wt, [Xn, Xm, LSL #2]
			m.storeU32(t, getReg(rn)+(getReg(rm)<<2), uint32(getReg(rd)))
		case (w & 0xFC000000) == 0x14000000: // B
			imm := int32(w<<6) >> 6
			nextPC = pc + int(imm)
		case (w & 0xFF000010) == 0x54000000: // B.cond
			imm := int32(w<<8) >> 13
			if a64CondTrue(w&15, nf, zf, cf, vf) {
				nextPC = pc + int(imm)
			}
		case (w & 0xFF000000) == 0xB4000000: // CBZ
			imm := int32(w<<8) >> 13
			if getReg(rd) == 0 {
				nextPC = pc + int(imm)
			}
		case (w & 0xFF000000) == 0xB5000000: // CBNZ
			imm := int32(w<<8) >> 13
			if getReg(rd) != 0 {
				nextPC = pc + int(imm)
			}
		default:
			t.Fatalf("ARM64 emu unrecognized pc=%d word=%#08x", pc, w)
		}
		pc = nextPC
	}
	t.Fatalf("ARM64 emu exceeded step limit")
}

func emuAMD64Int128(t *testing.T, code []byte, m *i128Mem, argsAddr uint64) {
	t.Helper()
	var regs [16]uint64
	regs[x64RDI] = argsAddr
	var cf, zf, sf, of bool
	setLogicFlags := func(v uint64) {
		cf = false
		of = false
		zf = v == 0
		sf = (v >> 63) != 0
	}

	pc := 0
	for steps := 0; steps < 5_000_000; steps++ {
		if pc < 0 || pc >= len(code) {
			t.Fatalf("AMD64 emu pc=%d out of range", pc)
		}
		b0 := code[pc]
		if b0 == 0xC3 {
			return
		}
		if b0 == 0xE9 {
			rel := int32(binary.LittleEndian.Uint32(code[pc+1 : pc+5]))
			pc = pc + 5 + int(rel)
			continue
		}
		if b0 == 0x0F && code[pc+1] >= 0x80 && code[pc+1] <= 0x8F {
			rel := int32(binary.LittleEndian.Uint32(code[pc+2 : pc+6]))
			if x64CondTrue(code[pc+1]&15, cf, zf, sf, of) {
				pc = pc + 6 + int(rel)
			} else {
				pc += 6
			}
			continue
		}
		if b0 < 0x40 || b0 > 0x4F {
			t.Fatalf("AMD64 emu unexpected byte %#02x at pc=%d", b0, pc)
		}
		rexR := (b0 >> 2) & 1
		rexX := (b0 >> 1) & 1
		rexB := b0 & 1
		op := code[pc+1]
		pos := pc + 2

		if op >= 0xB8 && op <= 0xBF {
			rd := (rexB << 3) | (op - 0xB8)
			regs[rd] = binary.LittleEndian.Uint64(code[pos : pos+8])
			pc = pos + 8
			continue
		}
		if op == 0x0F {
			op2 := code[pos]
			modrmB := code[pos+1]
			reg := (rexR << 3) | ((modrmB >> 3) & 7)
			rm := (rexB << 3) | (modrmB & 7)
			pos += 2
			switch {
			case op2 == 0xAF: // IMUL r, r
				regs[reg] *= regs[rm]
			case op2 >= 0x40 && op2 <= 0x4F: // CMOVcc
				if x64CondTrue(op2&15, cf, zf, sf, of) {
					regs[reg] = regs[rm]
				}
			case op2 == 0xB6: // MOVZX r32, r8
				regs[reg] = uint64(byte(regs[rm]))
			case op2 >= 0x90 && op2 <= 0x9F: // SETcc r8
				v := uint64(0)
				if x64CondTrue(op2&15, cf, zf, sf, of) {
					v = 1
				}
				regs[rm] = (regs[rm] &^ 0xFF) | v
			default:
				t.Fatalf("AMD64 emu unexpected 0F %#02x at pc=%d", op2, pc)
			}
			pc = pos
			continue
		}

		modrmB := code[pos]
		pos++
		mod := modrmB >> 6
		reg := (rexR << 3) | ((modrmB >> 3) & 7)
		rm := (rexB << 3) | (modrmB & 7)

		switch op {
		case 0x01: // ADD rm, reg
			res, n, z, c, v := i128AddFlags(regs[rm], regs[reg], 0)
			regs[rm], sf, zf, cf, of = res, n, z, c, v
		case 0x11: // ADC rm, reg
			var cin uint64
			if cf {
				cin = 1
			}
			res, n, z, c, v := i128AddFlags(regs[rm], regs[reg], cin)
			regs[rm], sf, zf, cf, of = res, n, z, c, v
		case 0x29: // SUB rm, reg
			res, n, z, c, v := i128AddFlags(regs[rm], ^regs[reg], 1)
			regs[rm], sf, zf, cf, of = res, n, z, !c, v
		case 0x19: // SBB rm, reg
			var cin uint64 = 1
			if cf {
				cin = 0
			}
			res, n, z, c, v := i128AddFlags(regs[rm], ^regs[reg], cin)
			regs[rm], sf, zf, cf, of = res, n, z, !c, v
		case 0x39: // CMP rm, reg
			_, n, z, c, v := i128AddFlags(regs[rm], ^regs[reg], 1)
			sf, zf, cf, of = n, z, !c, v
		case 0x09: // OR rm, reg
			regs[rm] |= regs[reg]
			setLogicFlags(regs[rm])
		case 0x21: // AND rm, reg
			regs[rm] &= regs[reg]
			setLogicFlags(regs[rm])
		case 0x31: // XOR rm, reg
			regs[rm] ^= regs[reg]
			setLogicFlags(regs[rm])
		case 0x85: // TEST rm, reg
			setLogicFlags(regs[rm] & regs[reg])
		case 0x83: // ADD rm, imm8
			imm := uint64(int64(int8(code[pos])))
			pos++
			res, n, z, c, v := i128AddFlags(regs[rm], imm, 0)
			regs[rm], sf, zf, cf, of = res, n, z, c, v
		case 0xC1: // SHL/SHR rm, imm8
			sub := (modrmB >> 3) & 7
			sh := code[pos] & 63
			pos++
			if sub == 4 {
				regs[rm] <<= sh
			} else {
				regs[rm] >>= sh
			}
		case 0xD3: // SHL/SHR rm, CL
			sub := (modrmB >> 3) & 7
			sh := regs[x64RCX] & 63
			if sub == 4 {
				regs[rm] <<= sh
			} else {
				regs[rm] >>= sh
			}
		case 0xF7: // NEG rm
			res, n, z, c, v := i128AddFlags(0, ^regs[rm], 1)
			regs[rm], sf, zf, cf, of = res, n, z, !c, v
		case 0x8B, 0x89:
			if mod == 3 {
				if op == 0x8B {
					regs[reg] = regs[rm]
				} else {
					regs[rm] = regs[reg]
				}
			} else if mod == 2 {
				disp := uint64(binary.LittleEndian.Uint32(code[pos : pos+4]))
				pos += 4
				addr := regs[rm] + disp
				if op == 0x8B {
					regs[reg] = m.loadU64(t, addr)
				} else {
					m.storeU64(t, addr, regs[reg])
				}
			} else if mod == 0 && (modrmB&7) == 4 {
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				scale := sib >> 6
				addr := regs[base] + (regs[idx] << scale)
				if op == 0x8B {
					regs[reg] = m.loadU64(t, addr)
				} else if (b0 & 8) != 0 {
					m.storeU64(t, addr, regs[reg])
				} else {
					m.storeU32(t, addr, uint32(regs[reg]))
				}
			} else {
				t.Fatalf("AMD64 emu unsupported MOV mod=%d at pc=%d", mod, pc)
			}
		default:
			t.Fatalf("AMD64 emu unexpected op %#02x at pc=%d", op, pc)
		}
		pc = pos
	}
	t.Fatalf("AMD64 emu exceeded step limit")
}

func runI128ARM64(t *testing.T, words []uint32, in *Int128Input, res *Int128Result) error {
	if err := VerifyARM64Int128Code(words); err != nil {
		return err
	}
	s := setupI128Emu(t, in, res)
	emuARM64Int128(t, words, s.mem, s.argsAddr)
	s.finish(t, in, res)
	return nil
}

func runI128AMD64(t *testing.T, code []byte, in *Int128Input, res *Int128Result) error {
	if err := VerifyAMD64Int128Code(code); err != nil {
		return err
	}
	s := setupI128Emu(t, in, res)
	emuAMD64Int128(t, code, s.mem, s.argsAddr)
	s.finish(t, in, res)
	return nil
}

func TestInt128Helpers(t *testing.T) {
	if got := Int128FromI64(-1); got.Lo != math.MaxUint64 || got.Hi != -1 {
		t.Fatalf("Int128FromI64(-1) = %+v", got)
	}
	if got := Int128FromI64(42); got.Lo != 42 || got.Hi != 0 {
		t.Fatalf("Int128FromI64(42) = %+v", got)
	}
	if got := Int128FromU128(0xABCD, 0x1234); got.Hi != 0xABCD || got.Lo != 0x1234 {
		t.Fatalf("Int128FromU128 = %+v", got)
	}

	// Carry across Lo = 0xFFFFFFFFFFFFFFFF.
	a := Int128{Lo: math.MaxUint64, Hi: 0}
	b := Int128{Lo: 1, Hi: 0}
	if got := a.Add(b); got != (Int128{Lo: 0, Hi: 1}) {
		t.Fatalf("carry add got %+v", got)
	}
	// Borrow across Lo = 0.
	c := Int128{Lo: 0, Hi: 1}
	if got := c.Sub(b); got != (Int128{Lo: math.MaxUint64, Hi: 0}) {
		t.Fatalf("borrow sub got %+v", got)
	}
	// Negative borrow: 0 - 1 = -1.
	if got := (Int128{}).Sub(b); got != Int128FromI64(-1) {
		t.Fatalf("0-1 got %+v", got)
	}
	// Signed vs unsigned compare on -1 vs 0.
	neg1 := Int128FromI64(-1)
	zero := Int128{}
	if neg1.CmpSigned(zero) >= 0 {
		t.Fatal("expected -1 < 0 signed")
	}
	if neg1.CmpUnsigned(zero) <= 0 {
		t.Fatal("expected 2^128-1 > 0 unsigned")
	}
	// RFC 4122 UUID round-trip & lexicographic ordering.
	u1 := [16]byte{0x01, 0x8f, 0x12, 0x34, 0, 0, 0x70, 0, 0x80, 0, 0, 0, 0, 0, 0, 1}
	u2 := [16]byte{0x7f, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
	u3 := [16]byte{0x80, 0x00, 0x00, 0x00, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}
	u4 := [16]byte{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff}
	uuids := [][16]byte{u1, u2, u3, u4}
	for i, u := range uuids {
		x := Int128FromUUID(u)
		if x.ToUUID() != u {
			t.Fatalf("UUID round-trip failed for %x", u)
		}
		for j, v := range uuids {
			want := bytes.Compare(u[:], v[:])
			if got := x.CmpUnsigned(Int128FromUUID(v)); got != want {
				t.Fatalf("UUID cmp(%d,%d) got %d want %d", i, j, got, want)
			}
		}
	}
	// Hash determinism & distinctness on edge values.
	if neg1.Hash() == zero.Hash() || (Int128{Lo: 1}).Hash() == (Int128{Hi: 1}).Hash() {
		t.Fatal("unexpected hash collision on trivial edge values")
	}
}

func TestInt128ValidationAndBounds(t *testing.T) {
	if err := ValidateInt128Query(Int128Query{Op: int128OpMax, Sink: SinkCount}); !errors.Is(err, ErrInvalidIR) {
		t.Fatalf("expected ErrInvalidIR for op, got %v", err)
	}
	if err := ValidateInt128Query(Int128Query{Op: Int128OpEq, Sink: SinkProjectI64}); !errors.Is(err, ErrInvalidIR) {
		t.Fatalf("expected ErrInvalidIR for sink, got %v", err)
	}
	if err := CheckInt128Bounds(Int128Query{Sink: SinkCount}, nil); !errors.Is(err, ErrBounds) {
		t.Fatalf("expected ErrBounds for nil input, got %v", err)
	}
	if err := CheckInt128Bounds(Int128Query{Sink: SinkCount}, &Int128Input{RowCount: -1}); !errors.Is(err, ErrBounds) {
		t.Fatalf("expected ErrBounds for negative RowCount, got %v", err)
	}
	if err := CheckInt128Bounds(Int128Query{Sink: SinkCount}, &Int128Input{RowCount: 4, Col: make([]Int128, 3)}); !errors.Is(err, ErrBounds) {
		t.Fatalf("expected ErrBounds for short Col, got %v", err)
	}
	if err := CheckInt128Bounds(Int128Query{Sink: SinkCount}, &Int128Input{RowCount: 65, Col: make([]Int128, 65), Nulls: make([]uint64, 1)}); !errors.Is(err, ErrBounds) {
		t.Fatalf("expected ErrBounds for short Nulls, got %v", err)
	}
	if err := CheckInt128Bounds(Int128Query{Sink: SinkFilterIndices}, &Int128Input{RowCount: 4, Col: make([]Int128, 4), OutIndices: make([]uint32, 3)}); !errors.Is(err, ErrBounds) {
		t.Fatalf("expected ErrBounds for short OutIndices, got %v", err)
	}
	if err := CheckInt128Bounds(Int128Query{Sink: SinkFilterBitmask}, &Int128Input{RowCount: 65, Col: make([]Int128, 65), OutBitmask: make([]uint64, 1)}); !errors.Is(err, ErrBounds) {
		t.Fatalf("expected ErrBounds for short OutBitmask, got %v", err)
	}
	if err := CheckInt128Bounds(Int128Query{Sink: SinkHashGroupSum}, &Int128Input{RowCount: 4, Col: make([]Int128, 4), HashKeys: make([]Int128, 3), HashSums: make([]Int128, 3), HashCounts: make([]uint64, 3)}); !errors.Is(err, ErrBounds) {
		t.Fatalf("expected ErrBounds for non-pow2 HashKeys, got %v", err)
	}
}

func TestInt128ParityAllOpsAndSinks(t *testing.T) {
	minI128 := Int128{Lo: 0, Hi: math.MinInt64}
	maxI128 := Int128{Lo: math.MaxUint64, Hi: math.MaxInt64}
	edges := []Int128{
		minI128,
		{Lo: 1, Hi: math.MinInt64},
		{Lo: math.MaxUint64, Hi: -2},
		{Lo: 0, Hi: -1},
		{Lo: math.MaxUint64, Hi: -1}, // -1 signed / MaxUint128 unsigned
		{Lo: 0, Hi: 0},
		{Lo: 1, Hi: 0},
		{Lo: math.MaxUint64, Hi: 0},
		{Lo: 0, Hi: 1},
		{Lo: 1, Hi: 1},
		{Lo: math.MaxUint64, Hi: math.MaxInt64 - 1},
		maxI128,
	}
	ops := []Int128Op{
		Int128OpNone, Int128OpEq, Int128OpNe, Int128OpLt,
		Int128OpLe, Int128OpGt, Int128OpGe, Int128OpBetween,
	}
	sinks := []SinkKind{
		SinkCount, SinkSumI64, SinkMinMaxSumCount,
		SinkFilterIndices, SinkFilterBitmask, SinkHashGroupSum,
	}

	rng := rand.New(rand.NewPCG(42, 99))
	rowCounts := []int{0, 1, 7, 64, 65, scaleRaceIters(1025)}

	for _, unsigned := range []bool{false, true} {
		for _, op := range ops {
			for _, sink := range sinks {
				q := Int128Query{Op: op, Unsigned: unsigned, Sink: sink}
				words, _, err := EmitARM64Int128(q)
				if err != nil {
					t.Fatalf("EmitARM64Int128(%+v): %v", q, err)
				}
				amdCode, err := EmitAMD64Int128(q)
				if err != nil {
					t.Fatalf("EmitAMD64Int128(%+v): %v", q, err)
				}

				if err := verifyInt128SelfCheck(q, func(in *Int128Input, res *Int128Result) error {
					return runI128ARM64(t, words, in, res)
				}); err != nil {
					t.Fatalf("ARM64 selfcheck(%+v): %v", q, err)
				}
				if err := verifyInt128SelfCheck(q, func(in *Int128Input, res *Int128Result) error {
					return runI128AMD64(t, amdCode, in, res)
				}); err != nil {
					t.Fatalf("AMD64 selfcheck(%+v): %v", q, err)
				}

				for _, n := range rowCounts {
					col := make([]Int128, n)
					for i := range n {
						if i < len(edges) {
							col[i] = edges[i]
						} else if i%7 == 0 {
							col[i] = edges[rng.IntN(len(edges))]
						} else {
							col[i] = Int128{Lo: rng.Uint64(), Hi: int64(rng.Uint64())}
						}
					}
					nulls := make([]uint64, (n+63)>>6)
					for i := range n {
						if i == 63 || i == 64 || i%3 == 0 {
							nulls[i>>6] |= 1 << (uint(i) & 63)
						}
					}
					paramA := Int128{Lo: math.MaxUint64, Hi: -1}
					paramB := Int128{Lo: math.MaxUint64, Hi: 0}
					if unsigned {
						paramA = Int128{Lo: 0, Hi: 1}
						paramB = Int128{Lo: math.MaxUint64, Hi: -1}
					}
					// Exercise MinInt128 / MaxInt128 boundary explicitly on small batches.
					if n == 65 {
						paramA = minI128
						paramB = maxI128
					}

					for _, nullMode := range []int{0, 1, 2} {
						makeIn := func() Int128Input {
							in := Int128Input{
								RowCount:  n,
								RowBase:   101,
								Col:       col,
								ColNoNull: nullMode == 0,
								ParamA:    paramA,
								ParamB:    paramB,
							}
							if nullMode == 1 {
								in.Nulls = nulls
							} else if nullMode == 2 && n > 0 {
								all := make([]uint64, (n+63)>>6)
								for i := range all {
									all[i] = ^uint64(0)
								}
								in.Nulls = all
							}
							switch sink {
							case SinkFilterIndices:
								in.OutIndices = make([]uint32, n)
							case SinkFilterBitmask:
								in.OutBitmask = make([]uint64, (n+63)>>6)
							case SinkHashGroupSum:
								in.HashKeys = make([]Int128, 2048)
								in.HashSums = make([]Int128, 2048)
								in.HashCounts = make([]uint64, 2048)
								in.HashTouched = make([]uint32, 2048)
							}
							return in
						}

						inGo, inA, inX := makeIn(), makeIn(), makeIn()
						var resGo, resA, resX Int128Result
						if err := EvalInt128Fallback(q, &inGo, &resGo); err != nil {
							t.Fatalf("fallback(%+v n=%d null=%d): %v", q, n, nullMode, err)
						}
						if err := runI128ARM64(t, words, &inA, &resA); err != nil {
							t.Fatalf("arm64(%+v n=%d null=%d): %v", q, n, nullMode, err)
						}
						if err := runI128AMD64(t, amdCode, &inX, &resX); err != nil {
							t.Fatalf("amd64(%+v n=%d null=%d): %v", q, n, nullMode, err)
						}
						if resA != resGo || resX != resGo {
							t.Fatalf("result mismatch q=%+v n=%d null=%d:\n  go:    %+v\n  arm64: %+v\n  amd64: %+v",
								q, n, nullMode, resGo, resA, resX)
						}
						switch sink {
						case SinkFilterIndices:
							for i := uint64(0); i < resGo.Count; i++ {
								if inA.OutIndices[i] != inGo.OutIndices[i] || inX.OutIndices[i] != inGo.OutIndices[i] {
									t.Fatalf("OutIndices[%d] mismatch q=%+v n=%d", i, q, n)
								}
							}
						case SinkFilterBitmask:
							for i := range inGo.OutBitmask {
								if inA.OutBitmask[i] != inGo.OutBitmask[i] || inX.OutBitmask[i] != inGo.OutBitmask[i] {
									t.Fatalf("OutBitmask[%d] mismatch q=%+v n=%d", i, q, n)
								}
							}
						case SinkHashGroupSum:
							for i := uint64(0); i < resGo.HashTouchedLen; i++ {
								if inA.HashTouched[i] != inGo.HashTouched[i] || inX.HashTouched[i] != inGo.HashTouched[i] {
									t.Fatalf("HashTouched[%d] mismatch", i)
								}
								sl := inGo.HashTouched[i]
								if inA.HashCounts[sl] != inGo.HashCounts[sl] || inX.HashCounts[sl] != inGo.HashCounts[sl] ||
									inA.HashKeys[sl] != inGo.HashKeys[sl] || inX.HashKeys[sl] != inGo.HashKeys[sl] ||
									inA.HashSums[sl] != inGo.HashSums[sl] || inX.HashSums[sl] != inGo.HashSums[sl] {
									t.Fatalf("hash slot %d mismatch", sl)
								}
							}
						}
					}
				}
			}
		}
	}
}

func TestInt128HashCollisionsOverflowAndTouched(t *testing.T) {
	q := Int128Query{Op: Int128OpNone, Sink: SinkHashGroupSum}
	words, _, err := EmitARM64Int128(q)
	if err != nil {
		t.Fatal(err)
	}
	amdCode, err := EmitAMD64Int128(q)
	if err != nil {
		t.Fatal(err)
	}

	// 12 distinct keys forced into a 4-slot table => collisions + overflow, with HashTouchedCap=2.
	col := make([]Int128, 24)
	for i := range 12 {
		col[i] = Int128{Lo: uint64(i) * math.MaxUint64, Hi: int64(i) - 5}
		col[i+12] = col[i]
	}

	for _, touchedCap := range []int{0, 2, 4} {
		makeIn := func() Int128Input {
			in := Int128Input{
				RowCount:   len(col),
				Col:        col,
				ColNoNull:  true,
				HashKeys:   make([]Int128, 4),
				HashSums:   make([]Int128, 4),
				HashCounts: make([]uint64, 4),
			}
			if touchedCap > 0 {
				in.HashTouched = make([]uint32, touchedCap)
			}
			return in
		}

		inGo, inA, inX := makeIn(), makeIn(), makeIn()
		var resGo, resA, resX Int128Result
		if err := EvalInt128Fallback(q, &inGo, &resGo); err != nil {
			t.Fatal(err)
		}
		if !resGo.HashOverflow || resGo.HashGroups != 4 || resGo.HashTouchedLen != uint64(touchedCap) {
			t.Fatalf("unexpected overflow stats: %+v (touchedCap=%d)", resGo, touchedCap)
		}
		if err := runI128ARM64(t, words, &inA, &resA); err != nil {
			t.Fatal(err)
		}
		if err := runI128AMD64(t, amdCode, &inX, &resX); err != nil {
			t.Fatal(err)
		}
		if resA != resGo || resX != resGo {
			t.Fatalf("overflow mismatch: go=%+v arm64=%+v amd64=%+v", resGo, resA, resX)
		}
		for i := range 4 {
			if inA.HashKeys[i] != inGo.HashKeys[i] || inX.HashKeys[i] != inGo.HashKeys[i] ||
				inA.HashSums[i] != inGo.HashSums[i] || inX.HashSums[i] != inGo.HashSums[i] ||
				inA.HashCounts[i] != inGo.HashCounts[i] || inX.HashCounts[i] != inGo.HashCounts[i] {
				t.Fatalf("slot %d mismatch", i)
			}
		}
		for i := range touchedCap {
			if inA.HashTouched[i] != inGo.HashTouched[i] || inX.HashTouched[i] != inGo.HashTouched[i] {
				t.Fatalf("touched[%d] mismatch", i)
			}
		}
	}
}

func TestInt128SelfCheckCatchesMismatch(t *testing.T) {
	q := Int128Query{Op: Int128OpNone, Sink: SinkCount}
	err := verifyInt128SelfCheck(q, func(in *Int128Input, res *Int128Result) error {
		res.Count = uint64(in.RowCount) + 1
		return nil
	})
	if !errors.Is(err, ErrVerifyRejected) {
		t.Fatalf("expected ErrVerifyRejected, got %v", err)
	}
}

func TestInt128VerifierAdversarialARM64(t *testing.T) {
	cases := []struct {
		name  string
		words []uint32
	}{
		{"empty", nil},
		{"missing_ret", []uint32{0xD2800003}},
		{"early_ret", []uint32{a64RET, a64RET}},
		{"svc", []uint32{0xD4000001, a64RET}},
		{"brk", []uint32{0xD4200000, a64RET}},
		{"msr", []uint32{0xD51B4203, a64RET}},
		{"bl", []uint32{0x94000001, a64RET}},
		{"blr", []uint32{0xD63F0060, a64RET}},
		{"br", []uint32{0xD61F0060, a64RET}},
		{"write_x0_args", []uint32{0xD2800000, a64RET}},
		{"write_x16", []uint32{0xD2800010, a64RET}},
		{"write_x29_fp", []uint32{0xD280001D, a64RET}},
		{"write_x30_lr", []uint32{0xD280001E, a64RET}},
		{"read_x18", []uint32{0xAA1203E3, a64RET}},
		{"untrusted_deref", []uint32{0xD2800003, 0xF9400064, a64RET}},
		{"store_readonly_colptr", []uint32{0xF9400803, 0xF9000064, a64RET}},
		{"store_readonly_arg", []uint32{0xF9000003, a64RET}},
		{"oob_arg_load", []uint32{0xF9407003, a64RET}},
		{"unguarded_back_branch", []uint32{0xD2800003, 0x54FFFFE0, a64RET}},
		{"modify_x1_row", []uint32{0xD2800021, a64RET}},
		{"modify_x12_step", []uint32{0xD280002C, a64RET}},
		{"unknown_opcode", []uint32{0xFFFFFFFF, a64RET}},
	}
	for _, tc := range cases {
		if err := VerifyARM64Int128Code(tc.words); !errors.Is(err, ErrVerifyRejected) {
			t.Errorf("ARM64 attack %q was not rejected: err=%v", tc.name, err)
		}
	}

	// Mutating an emitted HashGroupSum stream with a third backward branch must fail.
	words, _, err := EmitARM64Int128(Int128Query{Op: Int128OpNone, Sink: SinkHashGroupSum})
	if err != nil {
		t.Fatal(err)
	}
	mut := append([]uint32{0x54000000 | a64CondLT}, words...)
	if err := VerifyARM64Int128Code(mut); !errors.Is(err, ErrVerifyRejected) {
		t.Errorf("ARM64 3rd backward branch not rejected: %v", err)
	}
}

func TestInt128VerifierAdversarialAMD64(t *testing.T) {
	cases := []struct {
		name string
		code []byte
	}{
		{"empty", nil},
		{"missing_ret", []byte{0x48, 0x31, 0xC0}},
		{"early_ret", []byte{0xC3, 0xC3}},
		{"syscall", []byte{0x0F, 0x05, 0xC3}},
		{"int3", []byte{0xCC, 0xC3}},
		{"call", []byte{0xE8, 0, 0, 0, 0, 0xC3}},
		{"write_rdi_args", []byte{0x48, 0x31, 0xFF, 0xC3}},
		{"write_rbx", []byte{0x48, 0x31, 0xDB, 0xC3}},
		{"write_rsp", []byte{0x48, 0x31, 0xE4, 0xC3}},
		{"write_rbp", []byte{0x48, 0x31, 0xED, 0xC3}},
		{"write_r12", []byte{0x49, 0x31, 0xE4, 0xC3}},
		{"write_r14", []byte{0x49, 0x31, 0xF6, 0xC3}},
		{"write_r15", []byte{0x49, 0x31, 0xFF, 0xC3}},
		{"untrusted_deref_r9", []byte{0x49, 0x31, 0xC9, 0x49, 0x8B, 0x81, 0, 0, 0, 0, 0xC3}},
		{"store_readonly_colptr", []byte{
			0x4C, 0x8B, 0x8F, byte(offI128ColPtr), 0, 0, 0, // MOV R9, [RDI+ColPtr]
			0x49, 0x89, 0x81, 0, 0, 0, 0, // MOV [R9+0], RAX
			0xC3,
		}},
		{"store_readonly_arg", []byte{0x48, 0x89, 0x87, 0, 0, 0, 0, 0xC3}},
		{"oob_arg_load", []byte{0x48, 0x8B, 0x87, byte(int128ArgsSize), 0, 0, 0, 0xC3}},
		{"unguarded_back_branch", []byte{0x0F, 0x84, 0xFA, 0xFF, 0xFF, 0xFF, 0xC3}},
		{"modify_rsi_in_loop", []byte{0x48, 0x31, 0xF6, 0x48, 0x31, 0xF6, 0xC3}},
		{"unknown_opcode", []byte{0x90, 0xC3}},
		{"misaligned_jmp_target", []byte{0xE9, 0x01, 0, 0, 0, 0x48, 0x31, 0xC0, 0xC3}},
	}
	for _, tc := range cases {
		if err := VerifyAMD64Int128Code(tc.code); !errors.Is(err, ErrVerifyRejected) {
			t.Errorf("AMD64 attack %q was not rejected: err=%v", tc.name, err)
		}
	}

	// Injecting XOR R10, R10 inside the probe loop of a real HashGroupSum stream must fail.
	base, err := EmitAMD64Int128(Int128Query{Op: Int128OpNone, Sink: SinkHashGroupSum})
	if err != nil {
		t.Fatal(err)
	}
	// Find ADD R10, 1 (49 83 C2 01) and insert XOR R10, R10 (4D 31 D2) right before it.
	needle := []byte{0x49, 0x83, 0xC2, 0x01}
	idx := bytes.Index(base, needle)
	if idx < 0 {
		t.Fatal("could not locate probe guard ADD R10, 1")
	}
	_ = fmt.Sprintf("%d", idx)
	injected := make([]byte, 0, len(base)+3)
	injected = append(injected, base[:idx]...)
	injected = append(injected, 0x4D, 0x31, 0xD2)
	injected = append(injected, base[idx:]...)
	if err := VerifyAMD64Int128Code(injected); !errors.Is(err, ErrVerifyRejected) {
		t.Errorf("AMD64 probe-loop R10 clobber was not rejected: err=%v", err)
	}
}

func TestInt128FallbackZeroAllocs(t *testing.T) {
	const n = 128
	col := make([]Int128, n)
	nulls := make([]uint64, (n+63)>>6)
	for i := range n {
		col[i] = Int128{Lo: uint64(i * 17), Hi: int64(i - 64)}
		if i%5 == 0 {
			nulls[i>>6] |= 1 << (uint(i) & 63)
		}
	}
	in := Int128Input{
		RowCount:    n,
		Col:         col,
		Nulls:       nulls,
		ParamA:      Int128FromI64(-10),
		ParamB:      Int128FromI64(10),
		OutIndices:  make([]uint32, n),
		OutBitmask:  make([]uint64, (n+63)>>6),
		HashKeys:    make([]Int128, 256),
		HashSums:    make([]Int128, 256),
		HashCounts:  make([]uint64, 256),
		HashTouched: make([]uint32, 256),
	}

	sinks := []SinkKind{
		SinkCount, SinkSumI64, SinkMinMaxSumCount,
		SinkFilterIndices, SinkFilterBitmask, SinkHashGroupSum,
	}
	for _, sink := range sinks {
		q := Int128Query{Op: Int128OpBetween, Sink: sink}
		allocs := testing.AllocsPerRun(100, func() {
			clear(in.HashCounts)
			var res Int128Result
			if err := EvalInt128Fallback(q, &in, &res); err != nil {
				t.Fatal(err)
			}
		})
		if allocs != 0 {
			t.Errorf("EvalInt128Fallback(sink=%d) allocated %.2f allocs/op, want 0", sink, allocs)
		}
	}
}
