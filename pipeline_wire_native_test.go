package exprjit

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"runtime"
	"testing"
)

// Pure-Go byte-addressable virtual memory for ARM64/AMD64 wire emulators.
// Zero unsafe; enforces strict bounds on every read/write.
type wireEmuMem struct {
	args       [wireArgsSize]byte
	out        []byte
	cols       [MaxCols][]byte
	aux        [MaxCols][]byte
	nulls      [MaxCols][]byte
	sel        []byte
	outBase    uint64
	colsBase   uint64
	nullsBase  uint64
	selBase    uint64
	auxBase    uint64
	stride     uint64
	argsBase   uint64
	maxSteps   int
	writeCount int
}

func newWireEmuMem(specs []WireColSpec, in *WireBinaryInput) *wireEmuMem {
	m := &wireEmuMem{
		argsBase:  0x1000_0000,
		outBase:   0x2000_0000,
		colsBase:  0x3000_0000,
		nullsBase: 0x5000_0000,
		selBase:   0x7000_0000,
		auxBase:   0x9000_0000,
		stride:    0x0010_0000,
		maxSteps:  4_000_000,
	}
	m.out = make([]byte, len(in.Out))
	copy(m.out, in.Out)

	put := func(off uint32, v uint64) {
		binary.LittleEndian.PutUint64(m.args[off:off+8], v)
	}
	put(offWireRowCount, uint64(in.RowCount))
	put(offWireOutPtr, m.outBase)
	put(offWireOutCap, uint64(len(in.Out)))
	put(offWireOutPos, 0)
	put(offWireColCount, uint64(len(specs)))
	put(offWireOOBFlag, 0)

	if len(in.SelIndices) > 0 {
		m.sel = make([]byte, len(in.SelIndices)*4)
		for i, idx := range in.SelIndices {
			binary.LittleEndian.PutUint32(m.sel[i*4:], idx)
		}
		put(offWireSelIndicesPtr, m.selBase)
		put(offWireSelCount, uint64(len(in.SelIndices)))
	}

	for i, s := range specs {
		put(offWireColKinds+uint32(i)*8, uint64(s.Kind))
		c := s.ColIdx
		switch s.Kind {
		case WireColInt64, WireColInt4, WireColInt2, WireColBool,
			WireColInt64Text, WireColBoolText, WireColTimestamp64:
			buf := make([]byte, len(in.Cols[c])*8)
			for r, v := range in.Cols[c] {
				binary.LittleEndian.PutUint64(buf[r*8:], uint64(v))
			}
			m.cols[i] = buf
		case WireColUUID16, WireColUUID16Biased:
			buf := make([]byte, len(in.Cols[c])*8)
			abuf := make([]byte, len(in.UUIDLoCols[c])*8)
			for r, v := range in.Cols[c] {
				binary.LittleEndian.PutUint64(buf[r*8:], uint64(v))
			}
			for r, v := range in.UUIDLoCols[c] {
				binary.LittleEndian.PutUint64(abuf[r*8:], uint64(v))
			}
			m.cols[i] = buf
			m.aux[i] = abuf
			put(offWireColAuxPtrs+uint32(i)*8, m.auxBase+uint64(i)*m.stride)
		case WireColFloat64:
			buf := make([]byte, len(in.F64Cols[c])*8)
			for r, v := range in.F64Cols[c] {
				binary.LittleEndian.PutUint64(buf[r*8:], math.Float64bits(v))
			}
			m.cols[i] = buf
		case WireColStrView16:
			buf := make([]byte, len(in.StrCols[c])*16)
			for r, v := range in.StrCols[c] {
				binary.LittleEndian.PutUint32(buf[r*16:], v.Len)
				binary.LittleEndian.PutUint32(buf[r*16+4:], v.Prefix)
				binary.LittleEndian.PutUint64(buf[r*16+8:], v.Tail)
			}
			m.cols[i] = buf
			colArena := in.StrArenas[c]
			if len(colArena) == 0 {
				colArena = in.Arena
			}
			if len(colArena) > 0 {
				m.aux[i] = append([]byte(nil), colArena...)
				put(offWireColAuxPtrs+uint32(i)*8, m.auxBase+uint64(i)*m.stride)
				put(offWireColAuxLens+uint32(i)*8, uint64(len(colArena)))
			}
		}
		if len(m.cols[i]) > 0 {
			put(offWireColPtrs+uint32(i)*8, m.colsBase+uint64(i)*m.stride)
		} else {
			put(offWireColPtrs+uint32(i)*8, m.colsBase+uint64(i)*m.stride)
		}
		if len(in.ColNulls[c]) > 0 {
			nbuf := make([]byte, len(in.ColNulls[c])*8)
			for w, v := range in.ColNulls[c] {
				binary.LittleEndian.PutUint64(nbuf[w*8:], v)
			}
			m.nulls[i] = nbuf
			put(offWireColNullsPtrs+uint32(i)*8, m.nullsBase+uint64(i)*m.stride)
		}
	}
	return m
}

func (m *wireEmuMem) outPos() uint64 {
	return binary.LittleEndian.Uint64(m.args[offWireOutPos:])
}

func (m *wireEmuMem) oobFlag() uint64 {
	return binary.LittleEndian.Uint64(m.args[offWireOOBFlag:])
}

func (m *wireEmuMem) resolve(addr, size uint64, write bool) ([]byte, uint64, error) {
	switch {
	case addr >= m.argsBase && addr+size <= m.argsBase+uint64(len(m.args)):
		off := addr - m.argsBase
		if write && off < offWireOutPos {
			return nil, 0, fmt.Errorf("illegal write to args offset %d", off)
		}
		return m.args[:], off, nil
	case addr >= m.outBase && addr+size <= m.outBase+uint64(len(m.out)):
		return m.out, addr - m.outBase, nil
	case !write && addr >= m.selBase && addr+size <= m.selBase+uint64(len(m.sel)):
		return m.sel, addr - m.selBase, nil
	case !write && addr >= m.colsBase && addr < m.colsBase+MaxCols*m.stride:
		i := (addr - m.colsBase) / m.stride
		off := (addr - m.colsBase) % m.stride
		if int(i) >= MaxCols || off+size > uint64(len(m.cols[i])) {
			return nil, 0, fmt.Errorf("OOB col read i=%d off=%d size=%d len=%d", i, off, size, len(m.cols[i]))
		}
		return m.cols[i], off, nil
	case !write && addr >= m.nullsBase && addr < m.nullsBase+MaxCols*m.stride:
		i := (addr - m.nullsBase) / m.stride
		off := (addr - m.nullsBase) % m.stride
		if int(i) >= MaxCols || off+size > uint64(len(m.nulls[i])) {
			return nil, 0, fmt.Errorf("OOB null read i=%d off=%d size=%d len=%d", i, off, size, len(m.nulls[i]))
		}
		return m.nulls[i], off, nil
	case !write && addr >= m.auxBase && addr < m.auxBase+MaxCols*m.stride:
		i := (addr - m.auxBase) / m.stride
		off := (addr - m.auxBase) % m.stride
		if int(i) >= MaxCols || off+size > uint64(len(m.aux[i])) {
			return nil, 0, fmt.Errorf("OOB aux read i=%d off=%d size=%d len=%d", i, off, size, len(m.aux[i]))
		}
		return m.aux[i], off, nil
	default:
		op := "read"
		if write {
			op = "write"
		}
		return nil, 0, fmt.Errorf("OOB %s addr=%#x size=%d", op, addr, size)
	}
}

func (m *wireEmuMem) readU8(addr uint64) (byte, error) {
	b, off, err := m.resolve(addr, 1, false)
	if err != nil {
		return 0, err
	}
	return b[off], nil
}

func (m *wireEmuMem) readU32(addr uint64) (uint32, error) {
	b, off, err := m.resolve(addr, 4, false)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(b[off : off+4]), nil
}

func (m *wireEmuMem) readU64(addr uint64) (uint64, error) {
	b, off, err := m.resolve(addr, 8, false)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(b[off : off+8]), nil
}

func (m *wireEmuMem) writeU8(addr uint64, v byte) error {
	b, off, err := m.resolve(addr, 1, true)
	if err != nil {
		return err
	}
	b[off] = v
	m.writeCount++
	return nil
}

func (m *wireEmuMem) writeU16(addr uint64, v uint16) error {
	b, off, err := m.resolve(addr, 2, true)
	if err != nil {
		return err
	}
	binary.LittleEndian.PutUint16(b[off:off+2], v)
	m.writeCount++
	return nil
}

func (m *wireEmuMem) writeU32(addr uint64, v uint32) error {
	b, off, err := m.resolve(addr, 4, true)
	if err != nil {
		return err
	}
	binary.LittleEndian.PutUint32(b[off:off+4], v)
	m.writeCount++
	return nil
}

func (m *wireEmuMem) writeU64(addr, v uint64) error {
	b, off, err := m.resolve(addr, 8, true)
	if err != nil {
		return err
	}
	binary.LittleEndian.PutUint64(b[off:off+8], v)
	m.writeCount++
	return nil
}

// runARM64WireEmu executes verified ARM64 wire machine code in a strict subset emulator.
func runARM64WireEmu(words []uint32, m *wireEmuMem) error {
	if err := VerifyARM64WireCode(words); err != nil {
		return err
	}
	var regs [32]uint64
	regs[0] = m.argsBase
	var flagN, flagZ, flagC, flagV bool

	getReg := func(r uint32) uint64 {
		if r == 31 {
			return 0
		}
		return regs[r]
	}
	setReg := func(r uint32, v uint64) error {
		if r == 31 {
			return nil
		}
		if !isAllowedARM64GPR(r) {
			return fmt.Errorf("ARM64 emu forbidden write X%d", r)
		}
		regs[r] = v
		return nil
	}
	setFlagsSub := func(a, b uint64) {
		res := a - b
		flagZ = res == 0
		flagN = (res >> 63) != 0
		flagC = a >= b
		flagV = ((a ^ b) & (a ^ res) >> 63) != 0
	}
	evalCond := func(cond uint32) bool {
		switch cond {
		case a64CondEQ:
			return flagZ
		case a64CondNE:
			return !flagZ
		case a64CondHS:
			return flagC
		case a64CondCC:
			return !flagC
		case a64CondHI:
			return flagC && !flagZ
		case a64CondLS:
			return !flagC || flagZ
		case a64CondGE:
			return flagN == flagV
		case a64CondLT:
			return flagN != flagV
		case a64CondGT:
			return !flagZ && flagN == flagV
		case a64CondLE:
			return flagZ || flagN != flagV
		default:
			panic(fmt.Sprintf("unsupported ARM64 cond %d", cond))
		}
	}

	pc := 0
	for step := 0; step < m.maxSteps; step++ {
		if pc < 0 || pc >= len(words) {
			return fmt.Errorf("ARM64 emu pc=%d out of range", pc)
		}
		w := words[pc]
		if w == a64RET {
			return nil
		}
		rd := w & 31
		rn := (w >> 5) & 31
		rm := (w >> 16) & 31
		nextPC := pc + 1

		switch {
		case (w & 0xFF800000) == 0xD2800000: // MOVZ
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			if err := setReg(rd, imm16<<hw); err != nil {
				return err
			}
		case (w & 0xFF800000) == 0xF2800000: // MOVK
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			mask := ^(uint64(0xFFFF) << hw)
			if err := setReg(rd, (getReg(rd)&mask)|(imm16<<hw)); err != nil {
				return err
			}
		case (w & 0xFF800000) == 0x92800000: // MOVN
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			if err := setReg(rd, ^(imm16 << hw)); err != nil {
				return err
			}
		case (w & 0xFFC00000) == 0x91000000: // ADD imm12
			imm := uint64((w >> 10) & 0xFFF)
			if err := setReg(rd, getReg(rn)+imm); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x8B000000: // ADD reg
			if err := setReg(rd, getReg(rn)+getReg(rm)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xCB000000: // SUB reg
			if err := setReg(rd, getReg(rn)-getReg(rm)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x9B007C00: // MUL reg
			if err := setReg(rd, getReg(rn)*getReg(rm)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x9BC07C00: // UMULH reg
			hi, _ := bits.Mul64(getReg(rn), getReg(rm))
			if err := setReg(rd, hi); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x8A000000: // AND reg
			if err := setReg(rd, getReg(rn)&getReg(rm)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xAA000000: // ORR reg
			if err := setReg(rd, getReg(rn)|getReg(rm)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xCA000000: // EOR reg
			if err := setReg(rd, getReg(rn)^getReg(rm)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x9AC02400: // LSRV
			if err := setReg(rd, getReg(rn)>>(getReg(rm)&63)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x9AC02000: // LSLV
			if err := setReg(rd, getReg(rn)<<(getReg(rm)&63)); err != nil {
				return err
			}
		case (w & 0xFFC00000) == 0xD3400000: // UBFM (LSR imm)
			s := (w >> 16) & 63
			if err := setReg(rd, getReg(rn)>>s); err != nil {
				return err
			}
		case (w & 0xFFFFFC00) == 0xDAC00C00: // REV64
			if err := setReg(rd, bits.ReverseBytes64(getReg(rn))); err != nil {
				return err
			}
		case (w & 0xFFFFFC00) == 0x5AC00800: // REV32
			if err := setReg(rd, uint64(bits.ReverseBytes32(uint32(getReg(rn))))); err != nil {
				return err
			}
		case (w & 0xFFE00C00) == 0x9A800400: // CSINC / CSET
			cond := (w >> 12) & 15
			var v uint64
			if evalCond(cond) {
				v = getReg(rn)
			} else {
				v = getReg(rm) + 1
			}
			if err := setReg(rd, v); err != nil {
				return err
			}
		case (w & 0xFFC00000) == 0xF1000000: // CMP Xn, #imm12
			imm := uint64((w >> 10) & 0xFFF)
			setFlagsSub(getReg(rn), imm)
		case (w & 0xFFE0FC00) == 0xEB000000: // CMP reg
			setFlagsSub(getReg(rn), getReg(rm))
		case (w & 0xFFC00000) == 0xF9400000: // LDR X [Xn, #uimm*8]
			off := uint64(((w >> 10) & 0xFFF) << 3)
			v, err := m.readU64(getReg(rn) + off)
			if err != nil {
				return err
			}
			if err := setReg(rd, v); err != nil {
				return err
			}
		case (w & 0xFFC00000) == 0xF9000000: // STR X [Xn, #uimm*8]
			off := uint64(((w >> 10) & 0xFFF) << 3)
			if err := m.writeU64(getReg(rn)+off, getReg(rd)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x38606800: // LDRB Wt, [Xn, Xm]
			v, err := m.readU8(getReg(rn) + getReg(rm))
			if err != nil {
				return err
			}
			if err := setReg(rd, uint64(v)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xB8607800: // LDR Wt, [Xn, Xm, LSL #2]
			v, err := m.readU32(getReg(rn) + (getReg(rm) << 2))
			if err != nil {
				return err
			}
			if err := setReg(rd, uint64(v)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xF8607800: // LDR Xt, [Xn, Xm, LSL #3]
			v, err := m.readU64(getReg(rn) + (getReg(rm) << 3))
			if err != nil {
				return err
			}
			if err := setReg(rd, v); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x38206800: // STRB Wt, [Xn, Xm]
			if err := m.writeU8(getReg(rn)+getReg(rm), byte(getReg(rd))); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x78207800: // STRH Wt, [Xn, Xm, LSL #1]
			if err := m.writeU16(getReg(rn)+(getReg(rm)<<1), uint16(getReg(rd))); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xB8207800: // STR Wt, [Xn, Xm, LSL #2]
			if err := m.writeU32(getReg(rn)+(getReg(rm)<<2), uint32(getReg(rd))); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xF8206800: // STR Xt, [Xn, Xm]
			if err := m.writeU64(getReg(rn)+getReg(rm), getReg(rd)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xF8207800: // STR Xt, [Xn, Xm, LSL #3]
			if err := m.writeU64(getReg(rn)+(getReg(rm)<<3), getReg(rd)); err != nil {
				return err
			}
		case (w & 0xFFE00C00) == 0x38000000: // STURB
			imm9 := uint64((w >> 12) & 0x1FF)
			if err := m.writeU8(getReg(rn)+imm9, byte(getReg(rd))); err != nil {
				return err
			}
		case (w & 0xFFE00C00) == 0x78000000: // STURH
			imm9 := uint64((w >> 12) & 0x1FF)
			if err := m.writeU16(getReg(rn)+imm9, uint16(getReg(rd))); err != nil {
				return err
			}
		case (w & 0xFFE00C00) == 0xB8000000: // STURW
			imm9 := uint64((w >> 12) & 0x1FF)
			if err := m.writeU32(getReg(rn)+imm9, uint32(getReg(rd))); err != nil {
				return err
			}
		case (w & 0xFFE00C00) == 0xF8000000: // STURX
			imm9 := uint64((w >> 12) & 0x1FF)
			if err := m.writeU64(getReg(rn)+imm9, getReg(rd)); err != nil {
				return err
			}
		case (w & 0xFC000000) == 0x14000000: // B
			imm := int32(w<<6) >> 6
			nextPC = pc + int(imm)
		case (w & 0xFF000010) == 0x54000000: // B.cond
			if evalCond(w & 15) {
				imm := int32(w<<8) >> 13
				nextPC = pc + int(imm)
			}
		case (w & 0xFF000000) == 0xB4000000: // CBZ
			if getReg(rd) == 0 {
				imm := int32(w<<8) >> 13
				nextPC = pc + int(imm)
			}
		case (w & 0xFF000000) == 0xB5000000: // CBNZ
			if getReg(rd) != 0 {
				imm := int32(w<<8) >> 13
				nextPC = pc + int(imm)
			}
		default:
			return fmt.Errorf("ARM64 emu unhandled opcode %#08x at pc=%d", w, pc)
		}
		pc = nextPC
	}
	return fmt.Errorf("ARM64 emu exceeded maxSteps=%d", m.maxSteps)
}

// runAMD64WireEmu executes verified AMD64 wire machine code in a strict subset emulator.
func runAMD64WireEmu(code []byte, m *wireEmuMem) error {
	if err := VerifyAMD64WireCode(code); err != nil {
		return err
	}
	var regs [16]uint64
	regs[x64RDI] = m.argsBase
	var flagZ, flagS, flagC, flagO bool

	setFlagsLogic := func(v uint64) {
		flagZ = v == 0
		flagS = (v >> 63) != 0
		flagC = false
		flagO = false
	}
	setFlagsSub := func(a, b uint64) {
		res := a - b
		flagZ = res == 0
		flagS = (res >> 63) != 0
		flagC = a < b // borrow (CF=1 when a < b)
		flagO = ((a ^ b) & (a ^ res) >> 63) != 0
	}
	setFlagsAdd := func(a, b uint64) {
		res := a + b
		flagZ = res == 0
		flagS = (res >> 63) != 0
		flagC = res < a
		flagO = ((^(a ^ b)) & (a ^ res) >> 63) != 0
	}
	evalCond := func(cond uint8) bool {
		switch cond {
		case x64CondE:
			return flagZ
		case x64CondNE:
			return !flagZ
		case x64CondB:
			return flagC
		case x64CondAE:
			return !flagC
		case x64CondBE:
			return flagC || flagZ
		case 0x7: // A
			return !flagC && !flagZ
		case x64CondL:
			return flagS != flagO
		case x64CondGE:
			return flagS == flagO
		case x64CondLE:
			return flagZ || flagS != flagO
		case x64CondG:
			return !flagZ && flagS == flagO
		default:
			panic(fmt.Sprintf("unsupported AMD64 cond %#x", cond))
		}
	}

	pc := 0
	for step := 0; step < m.maxSteps; step++ {
		if pc < 0 || pc >= len(code) {
			return fmt.Errorf("AMD64 emu pc=%d out of range", pc)
		}
		b0 := code[pc]
		if b0 == 0xC3 {
			return nil
		}
		if b0 == 0xE9 {
			rel := int32(binary.LittleEndian.Uint32(code[pc+1 : pc+5]))
			pc = pc + 5 + int(rel)
			continue
		}
		if b0 == 0x0F && code[pc+1] >= 0x80 && code[pc+1] <= 0x8F {
			cond := code[pc+1] & 0x0F
			rel := int32(binary.LittleEndian.Uint32(code[pc+2 : pc+6]))
			if evalCond(cond) {
				pc = pc + 6 + int(rel)
			} else {
				pc += 6
			}
			continue
		}

		if b0 < 0x40 || b0 > 0x4F {
			return fmt.Errorf("AMD64 emu unexpected byte %#02x at pc=%d", b0, pc)
		}
		rexW := (b0 >> 3) & 1
		rexR := (b0 >> 2) & 1
		rexX := (b0 >> 1) & 1
		rexB := b0 & 1
		pos := pc + 1
		op := code[pos]
		pos++

		if op >= 0xB8 && op <= 0xBF {
			rd := (rexB << 3) | (op - 0xB8)
			regs[rd] = binary.LittleEndian.Uint64(code[pos : pos+8])
			pc = pos + 8
			continue
		}

		if op == 0x0F {
			op2 := code[pos]
			pos++
			if op2 >= 0xC8 && op2 <= 0xCF {
				rd := (rexB << 3) | (op2 - 0xC8)
				if rexW == 1 {
					regs[rd] = bits.ReverseBytes64(regs[rd])
				} else {
					regs[rd] = uint64(bits.ReverseBytes32(uint32(regs[rd])))
				}
				pc = pos
				continue
			}
			modrmB := code[pos]
			pos++
			mod := modrmB >> 6
			reg := (rexR << 3) | ((modrmB >> 3) & 7)
			rm := (rexB << 3) | (modrmB & 7)
			if op2 == 0xB6 && mod == 0 && (rm&7) == 4 {
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				v, err := m.readU8(regs[base] + regs[idx])
				if err != nil {
					return err
				}
				regs[reg] = uint64(v)
				pc = pos
				continue
			}
			if op2 >= 0x90 && op2 <= 0x9F {
				if evalCond(op2 & 0x0F) {
					regs[rm] = (regs[rm] &^ 0xFF) | 1
				} else {
					regs[rm] = regs[rm] &^ 0xFF
				}
				pc = pos
				continue
			}
			if op2 == 0xB6 {
				regs[reg] = uint64(byte(regs[rm]))
				pc = pos
				continue
			}
			return fmt.Errorf("AMD64 emu unhandled 0F %#02x at pc=%d", op2, pc)
		}

		modrmB := code[pos]
		pos++
		mod := modrmB >> 6
		reg := (rexR << 3) | ((modrmB >> 3) & 7)
		rm := (rexB << 3) | (modrmB & 7)

		switch op {
		case 0x01: // ADD rm, reg
			setFlagsAdd(regs[rm], regs[reg])
			regs[rm] += regs[reg]
		case 0x29: // SUB rm, reg
			setFlagsSub(regs[rm], regs[reg])
			regs[rm] -= regs[reg]
		case 0x09: // OR rm, reg
			regs[rm] |= regs[reg]
			setFlagsLogic(regs[rm])
		case 0x21: // AND rm, reg
			regs[rm] &= regs[reg]
			setFlagsLogic(regs[rm])
		case 0x31: // XOR rm, reg
			regs[rm] ^= regs[reg]
			setFlagsLogic(regs[rm])
		case 0x39: // CMP rm, reg
			setFlagsSub(regs[rm], regs[reg])
		case 0x85: // TEST rm, reg
			setFlagsLogic(regs[rm] & regs[reg])
		case 0xF7: // MUL r64 (RDX:RAX = RAX * rm)
			hi, lo := bits.Mul64(regs[x64RAX], regs[rm])
			regs[x64RAX], regs[x64RDX] = lo, hi
			flagC, flagO = hi != 0, hi != 0
		case 0x83: // ADD rm, imm8
			imm := uint64(int64(int8(code[pos])))
			pos++
			setFlagsAdd(regs[rm], imm)
			regs[rm] += imm
		case 0xC1: // shift imm8
			sub := (modrmB >> 3) & 7
			sh := code[pos] & 63
			pos++
			switch sub {
			case 4:
				regs[rm] <<= sh
			case 5:
				regs[rm] >>= sh
			case 7:
				regs[rm] = uint64(int64(regs[rm]) >> sh)
			}
		case 0xD3: // shift CL
			sub := (modrmB >> 3) & 7
			sh := regs[x64RCX] & 63
			switch sub {
			case 4:
				regs[rm] <<= sh
			case 5:
				regs[rm] >>= sh
			case 7:
				regs[rm] = uint64(int64(regs[rm]) >> sh)
			}
		case 0x88: // MOV byte [base+idx], rs8 or [base+disp32], rs8
			if mod == 2 {
				disp := uint64(binary.LittleEndian.Uint32(code[pos : pos+4]))
				pos += 4
				if err := m.writeU8(regs[rm]+disp, byte(regs[reg])); err != nil {
					return err
				}
				break
			}
			sib := code[pos]
			pos++
			base := (rexB << 3) | (sib & 7)
			idx := (rexX << 3) | ((sib >> 3) & 7)
			if err := m.writeU8(regs[base]+regs[idx], byte(regs[reg])); err != nil {
				return err
			}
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
				if op == 0x8B {
					v, err := m.readU64(regs[rm] + disp)
					if err != nil {
						return err
					}
					regs[reg] = v
				} else if (b0 & 0x08) == 0 {
					if err := m.writeU32(regs[rm]+disp, uint32(regs[reg])); err != nil {
						return err
					}
				} else {
					if err := m.writeU64(regs[rm]+disp, regs[reg]); err != nil {
						return err
					}
				}
			} else if mod == 0 && (rm&7) == 4 {
				sib := code[pos]
				pos++
				scale := sib >> 6
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				addr := regs[base] + (regs[idx] << scale)
				if op == 0x8B {
					if scale == 2 {
						v, err := m.readU32(addr)
						if err != nil {
							return err
						}
						regs[reg] = uint64(v)
					} else {
						v, err := m.readU64(addr)
						if err != nil {
							return err
						}
						regs[reg] = v
					}
				} else {
					if scale == 3 {
						if err := m.writeU64(addr, regs[reg]); err != nil {
							return err
						}
					} else if err := m.writeU32(addr, uint32(regs[reg])); err != nil {
						return err
					}
				}
			} else {
				return fmt.Errorf("AMD64 emu unsupported MOV mod=%d at pc=%d", mod, pc)
			}
		default:
			return fmt.Errorf("AMD64 emu unhandled op %#02x at pc=%d", op, pc)
		}
		pc = pos
	}
	return fmt.Errorf("AMD64 emu exceeded maxSteps=%d", m.maxSteps)
}

func makeWireFixedDataset(rows int, withNulls bool) (PipelineCols, WireBinaryInput) {
	var pc PipelineCols
	var wi WireBinaryInput
	pc.RowCount = rows
	wi.RowCount = rows

	i64Col := make([]int64, rows)
	f64Col := make([]float64, rows)
	boolCol := make([]int64, rows)
	edgeI64 := []int64{0, -1, 1, math.MinInt64, math.MaxInt64, 42, -999999999999}
	edgeF64 := []float64{0, math.Copysign(0, -1), 1.5, -3.25e12, math.NaN(), math.Inf(1), math.Inf(-1)}

	for r := range rows {
		if r < len(edgeI64) {
			i64Col[r] = edgeI64[r]
			f64Col[r] = edgeF64[r]
		} else {
			i64Col[r] = int64(r*131 - 50000)
			f64Col[r] = float64(r)*0.125 - 10.5
		}
		if r%3 == 0 {
			boolCol[r] = 0
		} else if r%3 == 1 {
			boolCol[r] = 1
		} else {
			boolCol[r] = 42 // non-zero truthy -> must encode as 1
		}
	}
	pc.Cols[0] = i64Col
	pc.F64Cols[1] = f64Col
	pc.Cols[2] = boolCol
	wi.Cols[0] = i64Col
	wi.F64Cols[1] = f64Col
	wi.Cols[2] = boolCol

	if withNulls && rows > 0 {
		words := (rows + 63) >> 6
		n0 := make([]uint64, words)
		n1 := make([]uint64, words)
		n2 := make([]uint64, words)
		for r := range rows {
			if r%5 == 0 {
				n0[r>>6] |= uint64(1) << (uint(r) & 63)
			}
			if r%7 == 1 || r == 63 || r == 64 {
				n1[r>>6] |= uint64(1) << (uint(r) & 63)
			}
			if r%11 == 2 || r == rows-1 {
				n2[r>>6] |= uint64(1) << (uint(r) & 63)
			}
		}
		pc.ColNulls[0] = n0
		pc.ColNulls[1] = n1
		pc.ColNulls[2] = n2
		wi.ColNulls[0] = n0
		wi.ColNulls[1] = n1
		wi.ColNulls[2] = n2
	}
	return pc, wi
}

func pipelineWireRefBytes(pc *PipelineCols, specs []WireColSpec, sel []uint32) []byte {
	wcols := make([]PipelineWireCol, len(specs))
	hasNull := false
	for i, s := range specs {
		wcols[i] = PipelineWireCol{ColIdx: s.ColIdx, Kind: s.Kind, Binary: true}
		if len(pc.ColNulls[s.ColIdx]) > 0 {
			hasNull = true
		}
	}
	indices := sel
	if len(indices) == 0 {
		indices = make([]uint32, pc.RowCount)
		for i := range indices {
			indices[i] = uint32(i)
		}
	}
	if len(indices) == 0 {
		return nil
	}
	if hasNull {
		return pc.appendWireRowsNulls(nil, wcols, indices)
	}
	return pc.appendWireRowsNoNull(nil, wcols, indices)
}

func TestWireNativeParityAllBackends(t *testing.T) {
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColFloat64, ColIdx: 1},
		{Kind: WireColBool, ColIdx: 2},
		{Kind: WireColInt64, ColIdx: 0}, // repeated ColIdx
	}

	armWords, _, err := EmitARM64WireBinary(specs)
	if err != nil {
		t.Fatalf("EmitARM64WireBinary: %v", err)
	}
	amdCode, err := EmitAMD64WireBinary(specs)
	if err != nil {
		t.Fatalf("EmitAMD64WireBinary: %v", err)
	}

	for _, rows := range []int{0, 1, 7, 64, 1025} {
		for _, withNulls := range []bool{false, true} {
			for _, useSel := range []bool{false, true} {
				if useSel && rows == 0 {
					continue
				}
				name := fmt.Sprintf("rows=%d/null=%v/sel=%v", rows, withNulls, useSel)
				t.Run(name, func(t *testing.T) {
					pc, wi := makeWireFixedDataset(rows, withNulls)
					if useSel {
						sel := make([]uint32, 0, rows)
						for r := rows - 1; r >= 0; r -= 2 {
							sel = append(sel, uint32(r))
						}
						if rows > 1 {
							sel = append(sel, 0, uint32(rows-1), 0) // duplicates
						}
						wi.SelIndices = sel
					}

					want := pipelineWireRefBytes(&pc, specs, wi.SelIndices)

					// 1. Exact-fit EvalWireBinaryFallback.
					wi.Out = make([]byte, len(want))
					gotN, err := EvalWireBinaryFallback(specs, &wi)
					if err != nil {
						t.Fatalf("EvalWireBinaryFallback exact-fit: %v", err)
					}
					if gotN != len(want) || !bytes.Equal(wi.Out[:gotN], want) {
						t.Fatalf("fallback mismatch: len got=%d want=%d", gotN, len(want))
					}

					// 2. Exact-fit ARM64 emulator.
					armMem := newWireEmuMem(specs, &wi)
					if err := runARM64WireEmu(armWords, armMem); err != nil {
						t.Fatalf("runARM64WireEmu: %v", err)
					}
					if armMem.oobFlag() != 0 {
						t.Fatalf("ARM64 unexpected OOBFlag=%d", armMem.oobFlag())
					}
					if int(armMem.outPos()) != len(want) || !bytes.Equal(armMem.out[:armMem.outPos()], want) {
						t.Fatalf("ARM64 mismatch: len got=%d want=%d", armMem.outPos(), len(want))
					}

					// 3. Exact-fit AMD64 emulator.
					amdMem := newWireEmuMem(specs, &wi)
					if err := runAMD64WireEmu(amdCode, amdMem); err != nil {
						t.Fatalf("runAMD64WireEmu: %v", err)
					}
					if amdMem.oobFlag() != 0 {
						t.Fatalf("AMD64 unexpected OOBFlag=%d", amdMem.oobFlag())
					}
					if int(amdMem.outPos()) != len(want) || !bytes.Equal(amdMem.out[:amdMem.outPos()], want) {
						t.Fatalf("AMD64 mismatch: len got=%d want=%d", amdMem.outPos(), len(want))
					}

					// 4. 1-byte-short buffer MUST reject with ErrBounds / OOBFlag=1 and zero overflow.
					if len(want) > 0 {
						shortIn := wi
						shortIn.Out = make([]byte, len(want)-1)
						if _, err := EvalWireBinaryFallback(specs, &shortIn); !errors.Is(err, ErrBounds) {
							t.Fatalf("fallback 1-byte-short: got err=%v, want ErrBounds", err)
						}

						armShort := newWireEmuMem(specs, &shortIn)
						if err := runARM64WireEmu(armWords, armShort); err != nil {
							t.Fatalf("ARM64 1-byte-short emu fault: %v", err)
						}
						if armShort.oobFlag() != 1 {
							t.Fatalf("ARM64 1-byte-short: got OOBFlag=%d, want 1", armShort.oobFlag())
						}

						amdShort := newWireEmuMem(specs, &shortIn)
						if err := runAMD64WireEmu(amdCode, amdShort); err != nil {
							t.Fatalf("AMD64 1-byte-short emu fault: %v", err)
						}
						if amdShort.oobFlag() != 1 {
							t.Fatalf("AMD64 1-byte-short: got OOBFlag=%d, want 1", amdShort.oobFlag())
						}
					}
				})
			}
		}
	}
}

func TestWireNativeMaxColsAndSameColIdxDualType(t *testing.T) {
	// Same ColIdx=0 projected as Int64 and Float64, plus full MaxCols=32 plan.
	var specs []WireColSpec
	for i := range MaxCols {
		switch i % 3 {
		case 0:
			specs = append(specs, WireColSpec{Kind: WireColInt64, ColIdx: 0})
		case 1:
			specs = append(specs, WireColSpec{Kind: WireColFloat64, ColIdx: 0})
		case 2:
			specs = append(specs, WireColSpec{Kind: WireColBool, ColIdx: 1})
		}
	}
	var wi WireBinaryInput
	wi.RowCount = 5
	wi.Cols[0] = []int64{1, -2, 3, -4, 5}
	wi.F64Cols[0] = []float64{1.25, -2.5, 3.75, math.NaN(), math.Inf(1)}
	wi.Cols[1] = []int64{0, 1, 9, 0, -1}

	var pc PipelineCols
	pc.RowCount = wi.RowCount
	pc.Cols[0] = wi.Cols[0]
	pc.F64Cols[0] = wi.F64Cols[0]
	pc.Cols[1] = wi.Cols[1]
	want := pipelineWireRefBytes(&pc, specs, nil)

	armWords, _, err := EmitARM64WireBinary(specs)
	if err != nil {
		t.Fatalf("EmitARM64WireBinary(32 cols): %v", err)
	}
	amdCode, err := EmitAMD64WireBinary(specs)
	if err != nil {
		t.Fatalf("EmitAMD64WireBinary(32 cols): %v", err)
	}

	wi.Out = make([]byte, len(want))
	if n, err := EvalWireBinaryFallback(specs, &wi); err != nil || n != len(want) || !bytes.Equal(wi.Out[:n], want) {
		t.Fatalf("fallback 32-col mismatch: n=%d want=%d err=%v", n, len(want), err)
	}
	armMem := newWireEmuMem(specs, &wi)
	if err := runARM64WireEmu(armWords, armMem); err != nil || armMem.oobFlag() != 0 || !bytes.Equal(armMem.out[:armMem.outPos()], want) {
		t.Fatalf("ARM64 32-col mismatch: pos=%d want=%d oob=%d err=%v", armMem.outPos(), len(want), armMem.oobFlag(), err)
	}
	amdMem := newWireEmuMem(specs, &wi)
	if err := runAMD64WireEmu(amdCode, amdMem); err != nil || amdMem.oobFlag() != 0 || !bytes.Equal(amdMem.out[:amdMem.outPos()], want) {
		t.Fatalf("AMD64 32-col mismatch: pos=%d want=%d oob=%d err=%v", amdMem.outPos(), len(want), amdMem.oobFlag(), err)
	}
}

func TestWireNativeSelIndicesBounds(t *testing.T) {
	specs := []WireColSpec{{Kind: WireColInt64, ColIdx: 0}}
	armWords, _, err := EmitARM64WireBinary(specs)
	if err != nil {
		t.Fatal(err)
	}
	amdCode, err := EmitAMD64WireBinary(specs)
	if err != nil {
		t.Fatal(err)
	}

	// Case 1: SelIndices[1] >= RowCount.
	inOOB := WireBinaryInput{
		RowCount:   3,
		SelIndices: []uint32{0, 3},
		Out:        make([]byte, 128),
	}
	inOOB.Cols[0] = []int64{10, 20, 30}
	if _, err := EvalWireBinaryFallback(specs, &inOOB); !errors.Is(err, ErrBounds) {
		t.Fatalf("fallback OOB sel: got %v want ErrBounds", err)
	}
	am := newWireEmuMem(specs, &inOOB)
	if err := runARM64WireEmu(armWords, am); err != nil || am.oobFlag() != 1 {
		t.Fatalf("ARM64 OOB sel: oob=%d err=%v", am.oobFlag(), err)
	}
	xm := newWireEmuMem(specs, &inOOB)
	if err := runAMD64WireEmu(amdCode, xm); err != nil || xm.oobFlag() != 1 {
		t.Fatalf("AMD64 OOB sel: oob=%d err=%v", xm.oobFlag(), err)
	}

	// Case 2: RowCount == 0 with non-empty SelIndices.
	inEmpty := WireBinaryInput{
		RowCount:   0,
		SelIndices: []uint32{0},
		Out:        make([]byte, 64),
	}
	if _, err := EvalWireBinaryFallback(specs, &inEmpty); !errors.Is(err, ErrBounds) {
		t.Fatalf("fallback empty RowCount + sel: got %v want ErrBounds", err)
	}
	am2 := newWireEmuMem(specs, &inEmpty)
	if err := runARM64WireEmu(armWords, am2); err != nil || am2.oobFlag() != 1 {
		t.Fatalf("ARM64 empty RowCount + sel: oob=%d err=%v", am2.oobFlag(), err)
	}
	xm2 := newWireEmuMem(specs, &inEmpty)
	if err := runAMD64WireEmu(amdCode, xm2); err != nil || xm2.oobFlag() != 1 {
		t.Fatalf("AMD64 empty RowCount + sel: oob=%d err=%v", xm2.oobFlag(), err)
	}
}

func TestWireStrView16ParityAndBounds(t *testing.T) {
	var arena StringArena
	samples := []string{
		"",
		"x",
		"ab\x00d",
		"123456789012",  // exact inline limit (12)
		"1234567890123", // first out-of-line (13)
		"hello, world! this is an out-of-line German string with \x00 NUL bytes",
		string(bytes.Repeat([]byte("Q"), 2048)),
	}
	sv := make([]StringView16, len(samples))
	rawBytes := make([][]byte, len(samples))
	ids := make([]int64, len(samples))
	for i, s := range samples {
		sv[i] = arena.AppendString(s)
		rawBytes[i] = []byte(s)
		ids[i] = int64(100 + i)
	}

	var pc PipelineCols
	pc.RowCount = len(samples)
	pc.Cols[0] = ids
	pc.BytesCols[1] = rawBytes
	nulls := []uint64{0b0010_0001} // row 0 (empty) and row 5 (out-of-line) are NULL
	pc.ColNulls[1] = nulls

	refSpecs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColBytes, ColIdx: 1},
	}
	want := pipelineWireRefBytes(&pc, refSpecs, nil)

	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColStrView16, ColIdx: 1},
	}
	var wi WireBinaryInput
	wi.RowCount = len(samples)
	wi.Cols[0] = ids
	wi.StrCols[1] = sv
	wi.ColNulls[1] = nulls
	wi.Arena = arena.Bytes()
	wi.Out = make([]byte, len(want))

	gotN, err := EvalWireBinaryFallback(specs, &wi)
	if err != nil {
		t.Fatalf("EvalWireBinaryFallback StrView16: %v", err)
	}
	if gotN != len(want) || !bytes.Equal(wi.Out[:gotN], want) {
		t.Fatalf("StrView16 wire mismatch: got len=%d want len=%d", gotN, len(want))
	}

	// 1-byte-short Out must return ErrBounds.
	wi.Out = make([]byte, len(want)-1)
	if _, err := EvalWireBinaryFallback(specs, &wi); !errors.Is(err, ErrBounds) {
		t.Fatalf("StrView16 1-byte-short: got %v want ErrBounds", err)
	}

	// appendPGStrView16 direct check (inline + out-of-line + OOB).
	var buf []byte
	for i, v := range sv {
		buf, err = appendPGStrView16(buf, v, arena.Bytes())
		if err != nil {
			t.Fatalf("appendPGStrView16[%d]: %v", i, err)
		}
	}
	var wantDirect []byte
	for _, b := range rawBytes {
		wantDirect = appendPGBytes(wantDirect, b)
	}
	if !bytes.Equal(buf, wantDirect) {
		t.Fatalf("appendPGStrView16 direct mismatch")
	}

	// OOB arena descriptor cases (tail > arenaLen, len > arenaLen-tail, wraparound).
	oobViews := []StringView16{
		{Len: 13, Tail: uint64(len(arena.Bytes()))},
		{Len: 20, Tail: uint64(len(arena.Bytes()) - 10)},
		{Len: 16, Tail: math.MaxUint64 - 4},
	}
	for i, bad := range oobViews {
		if _, err := appendPGStrView16(nil, bad, arena.Bytes()); !errors.Is(err, ErrBounds) {
			t.Fatalf("appendPGStrView16 OOB[%d]: got %v want ErrBounds", i, err)
		}
		if _, err := appendPGStrView16Into(make([]byte, 128), 0, bad, arena.Bytes()); !errors.Is(err, ErrBounds) {
			t.Fatalf("appendPGStrView16Into OOB[%d]: got %v want ErrBounds", i, err)
		}
		badIn := wi
		badIn.Out = make([]byte, len(want)+64)
		badIn.StrCols[1] = []StringView16{bad}
		badIn.ColNulls[1] = nil
		badIn.RowCount = 1
		if _, err := EvalWireBinaryFallback(specs, &badIn); !errors.Is(err, ErrBounds) {
			t.Fatalf("EvalWireBinaryFallback OOB[%d]: got %v want ErrBounds", i, err)
		}
	}

	// PipelineCols.validateWireCols rejects WireColStrView16 cleanly.
	if err := pc.validateWireCols([]PipelineWireCol{{ColIdx: 1, Kind: WireColStrView16}}); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("validateWireCols(WireColStrView16): got %v want ErrUnsupported", err)
	}

	// Native full-width emitters now support WireColStrView16; fixed-width NoNull emitters reject it cleanly.
	if _, _, err := EmitARM64WireBinary(specs); err != nil {
		t.Fatalf("EmitARM64WireBinary(StrView16): unexpected err %v", err)
	}
	if _, err := EmitAMD64WireBinary(specs); err != nil {
		t.Fatalf("EmitAMD64WireBinary(StrView16): unexpected err %v", err)
	}
	if _, _, err := EmitARM64WireBinaryNoNull(specs); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("EmitARM64WireBinaryNoNull(StrView16): got %v want ErrUnsupported", err)
	}
	if _, err := EmitAMD64WireBinaryNoNull(specs); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("EmitAMD64WireBinaryNoNull(StrView16): got %v want ErrUnsupported", err)
	}
}

func TestWireBinaryZeroAllocsWarm(t *testing.T) {
	var arena StringArena
	rows := 64
	i64 := make([]int64, rows)
	f64 := make([]float64, rows)
	bcol := make([]int64, rows)
	sv := make([]StringView16, rows)
	for r := range rows {
		i64[r] = int64(r)
		f64[r] = float64(r) * 0.5
		bcol[r] = int64(r & 1)
		if r%2 == 0 {
			sv[r] = arena.AppendString("inline12")
		} else {
			sv[r] = arena.AppendString("out-of-line-string-payload")
		}
	}
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColFloat64, ColIdx: 1},
		{Kind: WireColBool, ColIdx: 2},
		{Kind: WireColStrView16, ColIdx: 3},
	}
	var wi WireBinaryInput
	wi.RowCount = rows
	wi.Cols[0] = i64
	wi.F64Cols[1] = f64
	wi.Cols[2] = bcol
	wi.StrCols[3] = sv
	wi.Arena = arena.Bytes()
	wi.Out = make([]byte, rows*128)

	allocs := testing.AllocsPerRun(50, func() {
		n, err := EvalWireBinaryFallback(specs, &wi)
		if err != nil || n == 0 {
			t.Fatalf("unexpected err=%v n=%d", err, n)
		}
	})
	if allocs != 0 {
		t.Fatalf("EvalWireBinaryFallback warm allocs=%.2f, want 0", allocs)
	}
}

func TestWireCompileAndHookLifecycle(t *testing.T) {
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColBool, ColIdx: 1},
	}

	// Fallback path (no hook).
	prevHook := compileWireBinaryHook
	compileWireBinaryHook = nil
	t.Cleanup(func() { compileWireBinaryHook = prevHook })

	c, err := CompileWireBinary(specs)
	if err != nil {
		t.Fatalf("CompileWireBinary fallback: %v", err)
	}
	if c.IsNative() {
		t.Fatalf("expected fallback encoder (IsNative=false)")
	}
	if !c.Plan().FixedWidthOnly() || c.Plan().NumCols() != 2 || c.Plan().MaxRowBytes() != 24 {
		t.Fatalf("unexpected plan: %+v", c.Plan())
	}

	var wi WireBinaryInput
	wi.RowCount = 2
	wi.Cols[0] = []int64{10, 20}
	wi.Cols[1] = []int64{1, 0}
	wi.Out = make([]byte, 48)
	n, err := c.Emit(&wi)
	if err != nil || n != 48 {
		t.Fatalf("fallback Emit: n=%d err=%v", n, err)
	}
	if err := c.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := c.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	var nilEnc *CompiledWireBinary
	if err := nilEnc.Close(); err != nil || nilEnc.IsNative() {
		t.Fatalf("nil receiver Close/IsNative unexpected")
	}

	// Hook path (native).
	closed := false
	compileWireBinaryHook = func(got []WireColSpec) (func(*WireBinaryInput) (int, error), func() error, error) {
		return func(in *WireBinaryInput) (int, error) {
				return EvalWireBinaryFallback(got, in)
			}, func() error {
				closed = true
				return nil
			}, nil
	}
	cn, err := CompileWireBinary(specs)
	if err != nil {
		t.Fatalf("CompileWireBinary hook: %v", err)
	}
	if !cn.IsNative() {
		t.Fatalf("expected native encoder (IsNative=true)")
	}
	if n, err := cn.Emit(&wi); err != nil || n != 48 {
		t.Fatalf("hook Emit: n=%d err=%v", n, err)
	}
	if err := cn.Close(); err != nil || !closed {
		t.Fatalf("hook Close: closed=%v err=%v", closed, err)
	}
}

func TestWireARM64VerifierNegative(t *testing.T) {
	specs := []WireColSpec{{Kind: WireColInt64, ColIdx: 0}}
	good, _, err := EmitARM64WireBinary(specs)
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name  string
		words []uint32
	}{
		{"empty", nil},
		{"no_ret", []uint32{0xD2800003}},
		{"early_ret", []uint32{a64RET, a64RET}},
		{"forbidden_svc", []uint32{0xD4000001, a64RET}},
		{"forbidden_x16", []uint32{0xD2800010, a64RET}}, // MOVZ X16, #0
		{"modify_x0_args", []uint32{0xD2800000, a64RET}},
		{"modify_x1_loop", []uint32{0xD2800021, a64RET}}, // MOVZ X1, #1
		{"untrusted_ldr_base", []uint32{0xD2800003, 0xF9400064, a64RET}},
		{"unguarded_back_branch", []uint32{0xD2800003, 0x54FFFFE0, a64RET}},
		{"write_aux_elem", []uint32{
			0xF9400000 | ((offWireColAuxPtrs >> 3) << 10) | 9, // LDR X9, [X0, offWireColAuxPtrs]
			0x38206800 | (10 << 16) | (9 << 5) | 10,           // STRB W10, [X9, X10]
			a64RET,
		}},
		{"unguarded_copy_loop", []uint32{
			0xD2800015, // MOVZ X21, #0 (clobbers X21 inside loop body!)
			0x910006B5, // ADD X21, X21, #1
			0xEB1602BF, // CMP X21, X22
			0x54FFFFAB, // B.LT -3
			a64RET,
		}},
		{"missing_bounds_check", func() []uint32 {
			cp := append([]uint32(nil), good...)
			// Replace the `CMP rowBytes, rem; B.HI oob` branch with harmless NOP-like MOVZ X10, #0.
			for i := 0; i < len(cp)-1; i++ {
				// Find B.HI (0x54xxxx08) immediately following CMP (0xEBxxxxxx)
				if (cp[i]&0xFFE0FC00) == 0xEB000000 && (cp[i+1]&0xFF00001F) == (0x54000000|a64CondHI) {
					rn := (cp[i] >> 5) & 31
					rm := (cp[i] >> 16) & 31
					if rn == w64RowBytes && rm == w64TmpA {
						cp[i+1] = 0xD280000A // MOVZ X10, #0
						break
					}
				}
			}
			return cp
		}()},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := VerifyARM64WireCode(tc.words); !errors.Is(err, ErrVerifyRejected) {
				t.Fatalf("VerifyARM64WireCode(%s): got err=%v, want ErrVerifyRejected", tc.name, err)
			}
		})
	}
}

func TestWireAMD64VerifierNegative(t *testing.T) {
	specs := []WireColSpec{{Kind: WireColInt64, ColIdx: 0}}
	good, err := EmitAMD64WireBinary(specs)
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name string
		code []byte
	}{
		{"empty", nil},
		{"no_ret", []byte{0x48, 0x31, 0xC0}},
		{"forbidden_syscall", []byte{0x0F, 0x05, 0xC3}},
		{"forbidden_rbx", []byte{0x48, 0xB8 + 5, 0, 0, 0, 0, 0, 0, 0, 0, 0xC3}}, // RBP
		{"forbidden_r14", []byte{0x49, 0xB8 + 6, 0, 0, 0, 0, 0, 0, 0, 0, 0xC3}},
		{"modify_rdi", []byte{0x48, 0x31, 0xFF, 0xC3}},
		{"untrusted_deref", []byte{0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0x48, 0x8B, 0x88, 0, 0, 0, 0, 0xC3}},
		{"write_aux_elem", func() []byte {
			var a x64Asm
			a.loadDisp32(x64R9, x64RDI, offWireColAuxPtrs)
			a.xorRR(x64RCX, x64RCX)
			a.storeBIdx(x64R9, x64RCX, x64RCX)
			a.emit(0xC3)
			return a.b
		}()},
		{"unguarded_copy_loop", func() []byte {
			var a x64Asm
			head := len(a.b)
			a.addImm1(x64R13)
			a.cmpRR(x64R13, x64R15)
			j := a.jccRel32(x64CondL)
			a.patchRel32(j, head)
			a.emit(0xC3)
			return a.b
		}()},
		{"missing_bounds_check", func() []byte {
			cp := append([]byte(nil), good...)
			// Overwrite the last JA (0x0F 0x87 rel32) — the rowBytes <= OutCap - OutPos
			// check after SUB RAX, R10; CMP RDX, RAX — with harmless MOV RAX, RAX.
			lastJA := -1
			for i := 0; i < len(cp)-6; i++ {
				if cp[i] == 0x0F && cp[i+1] == 0x87 {
					lastJA = i
				}
			}
			if lastJA >= 0 {
				// Replace 6-byte Jcc with two 3-byte `mov rax, rax` (0x48 0x89 0xC0).
				cp[lastJA] = 0x48
				cp[lastJA+1] = 0x89
				cp[lastJA+2] = 0xC0
				cp[lastJA+3] = 0x48
				cp[lastJA+4] = 0x89
				cp[lastJA+5] = 0xC0
			}
			return cp
		}()},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := VerifyAMD64WireCode(tc.code); !errors.Is(err, ErrVerifyRejected) {
				t.Fatalf("VerifyAMD64WireCode(%s): got err=%v, want ErrVerifyRejected", tc.name, err)
			}
		})
	}
}

func TestWireBinaryInt4Int2AllArchsParityAndZeroAlloc(t *testing.T) {
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColInt4, ColIdx: 1},
		{Kind: WireColInt2, ColIdx: 2},
		{Kind: WireColFloat64, ColIdx: 3},
		{Kind: WireColBool, ColIdx: 4},
	}
	const rows = 9 // odd count to exercise 2x unroll + tail
	i64 := []int64{0, 1, -1, 42, -42, math.MinInt32, math.MaxInt32, math.MinInt64, math.MaxInt64}
	i4 := []int64{0, 1, -1, 123456, -123456, math.MinInt32, math.MaxInt32, 0x01020304, -0x01020304}
	i2 := []int64{0, 1, -1, 1234, -1234, math.MinInt16, math.MaxInt16, 0x1234, -0x1234}
	f64 := []float64{0, 1.5, -2.5, 3.125, -4.25, 5.5, 6.75, 7.0, -8.0}
	bcol := []int64{0, 1, 1, 0, 1, 0, 1, 0, 1}
	nulls := []uint64{0b000101001} // rows 0, 3, 5 NULL

	makeInput := func(withNulls, withSel bool, outCap int) WireBinaryInput {
		var in WireBinaryInput
		in.RowCount = rows
		in.Cols[0] = i64
		in.Cols[1] = i4
		in.Cols[2] = i2
		in.F64Cols[3] = f64
		in.Cols[4] = bcol
		if withNulls {
			in.ColNulls[1] = nulls
			in.ColNulls[2] = nulls
			in.ColNulls[4] = nulls
		}
		if withSel {
			in.SelIndices = []uint32{8, 5, 2, 0, 6}
		}
		in.Out = make([]byte, outCap)
		return in
	}

	armNull, _, err := EmitARM64WireBinary(specs)
	if err != nil {
		t.Fatalf("EmitARM64WireBinary: %v", err)
	}
	armNoNull, _, err := EmitARM64WireBinaryNoNull(specs)
	if err != nil {
		t.Fatalf("EmitARM64WireBinaryNoNull: %v", err)
	}
	amdNull, err := EmitAMD64WireBinary(specs)
	if err != nil {
		t.Fatalf("EmitAMD64WireBinary: %v", err)
	}
	amdNoNull, err := EmitAMD64WireBinaryNoNull(specs)
	if err != nil {
		t.Fatalf("EmitAMD64WireBinaryNoNull: %v", err)
	}

	for _, withNulls := range []bool{false, true} {
		for _, withSel := range []bool{false, true} {
			name := fmt.Sprintf("nulls=%v/sel=%v", withNulls, withSel)
			t.Run(name, func(t *testing.T) {
				wantIn := makeInput(withNulls, withSel, rows*64)
				wantN, err := EvalWireBinaryFallback(specs, &wantIn)
				if err != nil {
					t.Fatalf("fallback: %v", err)
				}
				want := wantIn.Out[:wantN]

				// ARM64 nullable
				inA := makeInput(withNulls, withSel, rows*64)
				mA := newWireEmuMem(specs, &inA)
				if err := runARM64WireEmu(armNull, mA); err != nil {
					t.Fatalf("ARM64 nullable emu: %v", err)
				}
				if mA.oobFlag() != 0 || !bytes.Equal(mA.out[:mA.outPos()], want) {
					t.Fatalf("ARM64 nullable mismatch: oob=%d got=%x want=%x", mA.oobFlag(), mA.out[:mA.outPos()], want)
				}
				// AMD64 nullable
				inX := makeInput(withNulls, withSel, rows*64)
				mX := newWireEmuMem(specs, &inX)
				if err := runAMD64WireEmu(amdNull, mX); err != nil {
					t.Fatalf("AMD64 nullable emu: %v", err)
				}
				if mX.oobFlag() != 0 || !bytes.Equal(mX.out[:mX.outPos()], want) {
					t.Fatalf("AMD64 nullable mismatch: oob=%d got=%x want=%x", mX.oobFlag(), mX.out[:mX.outPos()], want)
				}
				if !withNulls {
					// ARM64 NoNull
					inAN := makeInput(false, withSel, rows*64)
					mAN := newWireEmuMem(specs, &inAN)
					if err := runARM64WireEmu(armNoNull, mAN); err != nil {
						t.Fatalf("ARM64 NoNull emu: %v", err)
					}
					if mAN.oobFlag() != 0 || !bytes.Equal(mAN.out[:mAN.outPos()], want) {
						t.Fatalf("ARM64 NoNull mismatch: oob=%d", mAN.oobFlag())
					}
					// AMD64 NoNull
					inXN := makeInput(false, withSel, rows*64)
					mXN := newWireEmuMem(specs, &inXN)
					if err := runAMD64WireEmu(amdNoNull, mXN); err != nil {
						t.Fatalf("AMD64 NoNull emu: %v", err)
					}
					if mXN.oobFlag() != 0 || !bytes.Equal(mXN.out[:mXN.outPos()], want) {
						t.Fatalf("AMD64 NoNull mismatch: oob=%d", mXN.oobFlag())
					}
				}
				// OOB guard check (output 1 byte too short).
				inOOB := makeInput(withNulls, withSel, wantN-1)
				mOA := newWireEmuMem(specs, &inOOB)
				if err := runARM64WireEmu(armNull, mOA); err != nil {
					t.Fatalf("ARM64 OOB emu: %v", err)
				}
				if mOA.oobFlag() == 0 {
					t.Fatalf("ARM64 expected OOB flag for short buffer")
				}
				mOX := newWireEmuMem(specs, &inOOB)
				if err := runAMD64WireEmu(amdNull, mOX); err != nil {
					t.Fatalf("AMD64 OOB emu: %v", err)
				}
				if mOX.oobFlag() == 0 {
					t.Fatalf("AMD64 expected OOB flag for short buffer")
				}
			})
		}
	}

	// Engine.CompileWire native end-to-end + warm 0 allocs/op.
	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		t.Fatalf("NewEngine: %v", err)
	}
	defer func() { _ = eng.Close() }()
	cw, err := eng.CompileWire(specs)
	if err != nil {
		t.Fatalf("CompileWire: %v", err)
	}
	if NativeJITSupported() && (runtime.GOARCH == "arm64" || runtime.GOARCH == "amd64") && !cw.IsNative() {
		t.Fatalf("expected native CompileWire for WireColInt4/Int2")
	}
	if cw.Plan().MaxRowBytes() != 7+12+8+6+12+5 {
		t.Fatalf("MaxRowBytes = %d, want 50", cw.Plan().MaxRowBytes())
	}
	inNat := makeInput(false, false, rows*64)
	nNat, err := cw.Emit(&inNat)
	if err != nil {
		t.Fatalf("native Emit: %v", err)
	}
	inRef := makeInput(false, false, rows*64)
	nRef, err := EvalWireBinaryFallback(specs, &inRef)
	if err != nil || nNat != nRef || !bytes.Equal(inNat.Out[:nNat], inRef.Out[:nRef]) {
		t.Fatalf("native vs fallback mismatch: nNat=%d nRef=%d err=%v", nNat, nRef, err)
	}
	allocs := testing.AllocsPerRun(50, func() {
		if n, e := cw.Emit(&inNat); e != nil || n != nNat {
			t.Fatalf("warm Emit: n=%d err=%v", n, e)
		}
	})
	if allocs != 0 {
		t.Fatalf("native CompileWire warm allocs = %.2f, want 0", allocs)
	}
}

func BenchmarkWireBinaryInt4Int2(b *testing.B) {
	const rows = 4096
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColInt4, ColIdx: 1},
		{Kind: WireColInt2, ColIdx: 2},
		{Kind: WireColBool, ColIdx: 3},
	}
	var in WireBinaryInput
	in.RowCount = rows
	in.Cols[0] = make([]int64, rows)
	in.Cols[1] = make([]int64, rows)
	in.Cols[2] = make([]int64, rows)
	in.Cols[3] = make([]int64, rows)
	for i := range rows {
		in.Cols[0][i] = int64(i * 1000)
		in.Cols[1][i] = int64(i - 2048)
		in.Cols[2][i] = int64(i % 1000)
		in.Cols[3][i] = int64(i & 1)
	}
	in.Out = make([]byte, rows*64)
	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		b.Fatal(err)
	}
	defer func() { _ = eng.Close() }()
	cw, err := eng.CompileWire(specs)
	if err != nil {
		b.Fatal(err)
	}
	b.Run("NativeJIT", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, err := cw.Emit(&in); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Fallback", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, err := EvalWireBinaryFallback(specs, &in); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func TestWireStrView16NativeAllArchsParityAndBounds(t *testing.T) {
	// Every inline length 0..12 plus OOL boundaries 13, 15, 16, 17, 24, 36, 100.
	lengths := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 24, 36, 100}
	var arenaA, arenaB StringArena
	rows := len(lengths)
	ids := make([]int64, rows)
	svA := make([]StringView16, rows)
	svB := make([]StringView16, rows)
	for i, n := range lengths {
		ids[i] = int64(i + 1)
		bufA := make([]byte, n)
		bufB := make([]byte, n)
		for k := range n {
			bufA[k] = byte('a' + ((i + k) % 26))
			bufB[k] = byte('A' + ((i*3 + k) % 26))
		}
		if n > 2 {
			bufA[n/2] = 0 // embed NUL bytes
		}
		svA[i] = arenaA.Append(bufA)
		svB[i] = arenaB.Append(bufB)
	}
	nullsA := []uint64{0b00001000000100000101} // rows 0, 2, 8, 15
	nullsB := []uint64{0b01000000001000000010} // rows 1, 9, 18
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColStrView16, ColIdx: 1},
		{Kind: WireColStrView16, ColIdx: 2},
	}
	makeIn := func(withNulls, withSel bool, outCap int) WireBinaryInput {
		var in WireBinaryInput
		in.RowCount = rows
		in.Cols[0] = ids
		in.StrCols[1] = svA
		in.StrCols[2] = svB
		in.StrArenas[1] = arenaA.Bytes()
		in.StrArenas[2] = arenaB.Bytes()
		if withNulls {
			in.ColNulls[1] = nullsA
			in.ColNulls[2] = nullsB
		}
		if withSel {
			in.SelIndices = []uint32{19, 13, 12, 11, 8, 7, 4, 3, 2, 1, 0}
		}
		in.Out = make([]byte, outCap)
		return in
	}

	armWords, _, err := EmitARM64WireBinary(specs)
	if err != nil {
		t.Fatalf("EmitARM64WireBinary: %v", err)
	}
	amdCode, err := EmitAMD64WireBinary(specs)
	if err != nil {
		t.Fatalf("EmitAMD64WireBinary: %v", err)
	}

	for _, withNulls := range []bool{false, true} {
		for _, withSel := range []bool{false, true} {
			name := fmt.Sprintf("nulls=%v/sel=%v", withNulls, withSel)
			t.Run(name, func(t *testing.T) {
				wantIn := makeIn(withNulls, withSel, rows*512)
				wantN, err := EvalWireBinaryFallback(specs, &wantIn)
				if err != nil {
					t.Fatalf("fallback: %v", err)
				}
				want := wantIn.Out[:wantN]

				// Exact-fit Out buffer check on both emulators.
				inA := makeIn(withNulls, withSel, wantN)
				mA := newWireEmuMem(specs, &inA)
				if err := runARM64WireEmu(armWords, mA); err != nil {
					t.Fatalf("ARM64 emu: %v", err)
				}
				if mA.oobFlag() != 0 || int(mA.outPos()) != wantN || !bytes.Equal(mA.out[:mA.outPos()], want) {
					t.Fatalf("ARM64 mismatch: oob=%d pos=%d want=%d", mA.oobFlag(), mA.outPos(), wantN)
				}
				inX := makeIn(withNulls, withSel, wantN)
				mX := newWireEmuMem(specs, &inX)
				if err := runAMD64WireEmu(amdCode, mX); err != nil {
					t.Fatalf("AMD64 emu: %v", err)
				}
				if mX.oobFlag() != 0 || int(mX.outPos()) != wantN || !bytes.Equal(mX.out[:mX.outPos()], want) {
					t.Fatalf("AMD64 mismatch: oob=%d pos=%d want=%d", mX.oobFlag(), mX.outPos(), wantN)
				}

				// 1-byte-short Out buffer must set OOB flag.
				shortA := makeIn(withNulls, withSel, wantN-1)
				mSA := newWireEmuMem(specs, &shortA)
				if err := runARM64WireEmu(armWords, mSA); err != nil {
					t.Fatalf("ARM64 short emu: %v", err)
				}
				if mSA.oobFlag() == 0 {
					t.Fatalf("ARM64 short buffer missed OOB flag")
				}
				shortX := makeIn(withNulls, withSel, wantN-1)
				mSX := newWireEmuMem(specs, &shortX)
				if err := runAMD64WireEmu(amdCode, mSX); err != nil {
					t.Fatalf("AMD64 short emu: %v", err)
				}
				if mSX.oobFlag() == 0 {
					t.Fatalf("AMD64 short buffer missed OOB flag")
				}
			})
		}
	}

	// Out-of-bounds arena descriptor check (tail OOB, len OOB, wraparound).
	for i, bad := range []StringView16{
		{Len: 13, Tail: uint64(len(arenaA.Bytes()))},
		{Len: 20, Tail: uint64(len(arenaA.Bytes()) - 10)},
		{Len: 16, Tail: math.MaxUint64 - 4},
	} {
		badIn := makeIn(false, false, 1024)
		badIn.RowCount = 1
		badIn.StrCols[1] = []StringView16{bad}
		badIn.StrCols[2] = svB[:1]
		mA := newWireEmuMem(specs, &badIn)
		if err := runARM64WireEmu(armWords, mA); err != nil || mA.oobFlag() == 0 || mA.outPos() != 0 {
			t.Fatalf("ARM64 arena OOB[%d]: err=%v oob=%d pos=%d", i, err, mA.oobFlag(), mA.outPos())
		}
		mX := newWireEmuMem(specs, &badIn)
		if err := runAMD64WireEmu(amdCode, mX); err != nil || mX.oobFlag() == 0 || mX.outPos() != 0 {
			t.Fatalf("AMD64 arena OOB[%d]: err=%v oob=%d pos=%d", i, err, mX.oobFlag(), mX.outPos())
		}
	}

	// Native host end-to-end + warm 0 allocs/op.
	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()
	cw, err := eng.CompileWire(specs)
	if err != nil {
		t.Fatalf("CompileWire(StrView16): %v", err)
	}
	if NativeJITSupported() && (runtime.GOARCH == "arm64" || runtime.GOARCH == "amd64") && !cw.IsNative() {
		t.Fatalf("expected native CompileWire for WireColStrView16")
	}
	inNat := makeIn(true, false, rows*512)
	nNat, err := cw.Emit(&inNat)
	if err != nil {
		t.Fatalf("native Emit: %v", err)
	}
	inRef := makeIn(true, false, rows*512)
	nRef, err := EvalWireBinaryFallback(specs, &inRef)
	if err != nil || nNat != nRef || !bytes.Equal(inNat.Out[:nNat], inRef.Out[:nRef]) {
		t.Fatalf("native StrView16 mismatch: nNat=%d nRef=%d err=%v", nNat, nRef, err)
	}
	allocs := testing.AllocsPerRun(50, func() {
		if n, e := cw.Emit(&inNat); e != nil || n != nNat {
			t.Fatalf("warm Emit: n=%d err=%v", n, e)
		}
	})
	if allocs != 0 {
		t.Fatalf("native StrView16 warm allocs = %.2f, want 0", allocs)
	}

	// All-inline StrView16 column with nil Arena must succeed cleanly.
	var inlineArena StringArena
	inOnly := WireBinaryInput{
		RowCount: 3,
		Cols:     [MaxCols][]int64{0: {1, 2, 3}},
		StrCols: [MaxCols][]StringView16{
			1: {inlineArena.AppendString(""), inlineArena.AppendString("abc"), inlineArena.AppendString("123456789012")},
			2: {inlineArena.AppendString("x"), inlineArena.AppendString("12345"), inlineArena.AppendString("abcdefgh")},
		},
		Out: make([]byte, 256),
	}
	nIn, err := cw.Emit(&inOnly)
	if err != nil || nIn == 0 {
		t.Fatalf("all-inline nil-arena Emit: n=%d err=%v", nIn, err)
	}
	refOnly := inOnly
	refOnly.Out = make([]byte, 256)
	nRO, err := EvalWireBinaryFallback(specs, &refOnly)
	if err != nil || nIn != nRO || !bytes.Equal(inOnly.Out[:nIn], refOnly.Out[:nRO]) {
		t.Fatalf("all-inline nil-arena mismatch: nIn=%d nRO=%d err=%v", nIn, nRO, err)
	}
}

func TestWireUUID16AllArchsParityAndZeroAlloc(t *testing.T) {
	const bias = uint64(1) << 63
	const rows = 9 // odd count exercises 2x unroll + tail
	ids := make([]int64, rows)
	rawHi := make([]int64, rows)
	rawLo := make([]int64, rows)
	biasedHi := make([]int64, rows)
	biasedLo := make([]int64, rows)
	for r := range rows {
		ids[r] = int64(r + 1)
		hi := uint64(0x0102030405060708) ^ (uint64(r) * 0x1111222233334444)
		lo := uint64(0x8899aabbccddeeff) ^ (uint64(r) * 0x05060708090a0b0c)
		rawHi[r] = int64(hi)
		rawLo[r] = int64(lo)
		biasedHi[r] = int64(hi ^ bias)
		biasedLo[r] = int64(lo ^ bias)
	}
	nulls := []uint64{0b001010010}
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColUUID16, ColIdx: 1},
		{Kind: WireColUUID16Biased, ColIdx: 2},
	}
	makeIn := func(withNulls, withSel bool, outCap int) WireBinaryInput {
		var in WireBinaryInput
		in.RowCount = rows
		in.Cols[0] = ids
		in.Cols[1] = rawHi
		in.UUIDLoCols[1] = rawLo
		in.Cols[2] = biasedHi
		in.UUIDLoCols[2] = biasedLo
		if withNulls {
			in.ColNulls[1] = nulls
			in.ColNulls[2] = nulls
		}
		if withSel {
			in.SelIndices = []uint32{8, 4, 1, 0, 7}
		}
		in.Out = make([]byte, outCap)
		return in
	}

	armNull, _, err := EmitARM64WireBinary(specs)
	if err != nil {
		t.Fatalf("EmitARM64WireBinary: %v", err)
	}
	armNN, _, err := EmitARM64WireBinaryNoNull(specs)
	if err != nil {
		t.Fatalf("EmitARM64WireBinaryNoNull: %v", err)
	}
	amdNull, err := EmitAMD64WireBinary(specs)
	if err != nil {
		t.Fatalf("EmitAMD64WireBinary: %v", err)
	}
	amdNN, err := EmitAMD64WireBinaryNoNull(specs)
	if err != nil {
		t.Fatalf("EmitAMD64WireBinaryNoNull: %v", err)
	}

	for _, withNulls := range []bool{false, true} {
		for _, withSel := range []bool{false, true} {
			wantIn := makeIn(withNulls, withSel, rows*80)
			wantN, err := EvalWireBinaryFallback(specs, &wantIn)
			if err != nil {
				t.Fatalf("fallback: %v", err)
			}
			want := wantIn.Out[:wantN]

			mA := newWireEmuMem(specs, &wantIn)
			if err := runARM64WireEmu(armNull, mA); err != nil || mA.oobFlag() != 0 || !bytes.Equal(mA.out[:mA.outPos()], want) {
				t.Fatalf("ARM64 UUID null=%v sel=%v err=%v oob=%d", withNulls, withSel, err, mA.oobFlag())
			}
			mX := newWireEmuMem(specs, &wantIn)
			if err := runAMD64WireEmu(amdNull, mX); err != nil || mX.oobFlag() != 0 || !bytes.Equal(mX.out[:mX.outPos()], want) {
				t.Fatalf("AMD64 UUID null=%v sel=%v err=%v oob=%d", withNulls, withSel, err, mX.oobFlag())
			}
			if !withNulls {
				mAN := newWireEmuMem(specs, &wantIn)
				if err := runARM64WireEmu(armNN, mAN); err != nil || mAN.oobFlag() != 0 || !bytes.Equal(mAN.out[:mAN.outPos()], want) {
					t.Fatalf("ARM64 UUID NoNull sel=%v err=%v oob=%d", withSel, err, mAN.oobFlag())
				}
				mXN := newWireEmuMem(specs, &wantIn)
				if err := runAMD64WireEmu(amdNN, mXN); err != nil || mXN.oobFlag() != 0 || !bytes.Equal(mXN.out[:mXN.outPos()], want) {
					t.Fatalf("AMD64 UUID NoNull sel=%v err=%v oob=%d", withSel, err, mXN.oobFlag())
				}
			}
		}
	}

	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()
	cw, err := eng.CompileWire(specs)
	if err != nil {
		t.Fatal(err)
	}
	if cw.Plan().MaxRowBytes() != 7+12+20+20 || !cw.Plan().FixedWidthOnly() {
		t.Fatalf("unexpected UUID plan: %+v", cw.Plan())
	}
	inNat := makeIn(false, false, rows*80)
	nNat, err := cw.Emit(&inNat)
	if err != nil {
		t.Fatal(err)
	}
	allocs := testing.AllocsPerRun(50, func() {
		if n, e := cw.Emit(&inNat); e != nil || n != nNat {
			t.Fatalf("warm UUID Emit: n=%d err=%v", n, e)
		}
	})
	if allocs != 0 {
		t.Fatalf("native UUID warm allocs = %.2f, want 0", allocs)
	}
}

func BenchmarkWireBinaryMixedStrUUID(b *testing.B) {
	const rows = 4096
	const bias = uint64(1) << 63
	var arenaInl, arenaOOL StringArena
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColInt4, ColIdx: 1},
		{Kind: WireColUUID16Biased, ColIdx: 2},
		{Kind: WireColStrView16, ColIdx: 3},
		{Kind: WireColStrView16, ColIdx: 4},
	}
	var in WireBinaryInput
	in.RowCount = rows
	in.Cols[0] = make([]int64, rows)
	in.Cols[1] = make([]int64, rows)
	in.Cols[2] = make([]int64, rows)
	in.UUIDLoCols[2] = make([]int64, rows)
	in.StrCols[3] = make([]StringView16, rows)
	in.StrCols[4] = make([]StringView16, rows)
	for i := range rows {
		in.Cols[0][i] = int64(i * 100)
		in.Cols[1][i] = int64(i - 2048)
		in.Cols[2][i] = int64(uint64(i+1) ^ bias)
		in.UUIDLoCols[2][i] = int64(uint64(i*7+3) ^ bias)
		in.StrCols[3][i] = arenaInl.AppendString(fmt.Sprintf("user-%04d", i))
		in.StrCols[4][i] = arenaOOL.AppendString(fmt.Sprintf("user-%04d@example.vibedb.io", i))
	}
	in.StrArenas[3] = arenaInl.Bytes()
	in.StrArenas[4] = arenaOOL.Bytes()
	in.Out = make([]byte, rows*128)

	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		b.Fatal(err)
	}
	defer func() { _ = eng.Close() }()
	cw, err := eng.CompileWire(specs)
	if err != nil {
		b.Fatal(err)
	}
	b.Run("NativeJIT", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, err := cw.Emit(&in); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Fallback", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, err := EvalWireBinaryFallback(specs, &in); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func TestWireTextAndTimestampAllArchsParityAndBounds(t *testing.T) {
	intEdges := []int64{
		0, 1, -1, 9, -9, 10, -10, 99, -99, 100, -100, 999, -999, 1000, -1000,
		math.MinInt16, math.MaxInt16, math.MinInt32, math.MaxInt32,
		math.MaxInt64, math.MinInt64,
	}
	p := int64(10)
	for range 17 {
		intEdges = append(intEdges, p-1, p, p+1, -(p - 1), -p, -(p + 1))
		p *= 10
	}
	// p is now 10^18
	intEdges = append(intEdges, p-1, p, p+1, -(p - 1), -p, -(p + 1))

	boolEdges := []int64{0, 1, -1, 2, 0x100, math.MinInt64, math.MaxInt64}
	tsEdges := []int64{
		0, -1, 1, PGEpochUnixMicros, PGEpochUnixMicros - 1, PGEpochUnixMicros + 1,
		1_781_533_800_000_000, math.MinInt64, math.MaxInt64,
	}
	rows := len(intEdges)
	intCol := append([]int64(nil), intEdges...)
	boolCol := make([]int64, rows)
	tsCol := make([]int64, rows)
	uuidHi := make([]int64, rows)
	uuidLo := make([]int64, rows)
	var arena StringArena
	strCol := make([]StringView16, rows)
	const bias = uint64(1) << 63
	for i := range rows {
		boolCol[i] = boolEdges[i%len(boolEdges)]
		tsCol[i] = tsEdges[i%len(tsEdges)]
		uuidHi[i] = int64(uint64(i+1) ^ bias)
		uuidLo[i] = int64(uint64(i*31+7) ^ bias)
		switch i % 4 {
		case 0:
			strCol[i] = arena.Append(nil)
		case 1:
			strCol[i] = arena.AppendString(fmt.Sprintf("s%d", i%10))
		case 2:
			strCol[i] = arena.AppendString(fmt.Sprintf("in-%09d", i))
		default:
			strCol[i] = arena.AppendString(fmt.Sprintf("row-%04d@vibedb.local/payload", i))
		}
	}
	nullWords := (rows + 63) >> 6
	nullA := make([]uint64, nullWords)
	nullB := make([]uint64, nullWords)
	for i := range rows {
		if i%5 == 0 {
			nullA[i>>6] |= uint64(1) << uint(i&63)
		}
		if i%7 == 0 {
			nullB[i>>6] |= uint64(1) << uint(i&63)
		}
	}
	sel := []uint32{0, 1, 5, uint32(rows - 1), 12, 2, 7, 19, uint32(rows - 2)}

	buildWant := func(specs []WireColSpec, withNulls, withSel bool) ([]byte, WireBinaryInput) {
		var in WireBinaryInput
		in.RowCount = rows
		in.Cols[0] = intCol
		in.Cols[1] = boolCol
		in.Cols[2] = tsCol
		in.StrCols[3] = strCol
		in.StrArenas[3] = arena.Bytes()
		in.Cols[4] = uuidHi
		in.UUIDLoCols[4] = uuidLo
		if withNulls {
			in.ColNulls[0] = nullA
			in.ColNulls[1] = nullB
			in.ColNulls[2] = nullA
			in.ColNulls[3] = nullB
			in.ColNulls[4] = nullA
		}
		if withSel {
			in.SelIndices = sel
		}
		nRows := rows
		idxs := make([]int, nRows)
		for i := range nRows {
			idxs[i] = i
		}
		if withSel {
			idxs = make([]int, len(sel))
			for i, s := range sel {
				idxs[i] = int(s)
			}
		}
		var out []byte
		for _, r := range idxs {
			var start int
			out, start = beginDataRow(out, uint16(len(specs)))
			for _, sp := range specs {
				if withNulls && len(in.ColNulls[sp.ColIdx]) > 0 && (in.ColNulls[sp.ColIdx][r>>6]>>uint(r&63))&1 != 0 {
					out = appendPGNull(out)
					continue
				}
				switch sp.Kind {
				case WireColInt64:
					out = appendPGInt64Bin(out, intCol[r])
				case WireColInt64Text:
					out = appendPGInt64Text(out, intCol[r])
				case WireColBoolText:
					out = appendPGBoolText(out, boolCol[r] != 0)
				case WireColTimestamp64:
					out = appendPGInt64Bin(out, tsCol[r]-PGEpochUnixMicros)
				case WireColStrView16:
					var err error
					out, err = appendPGStrView16(out, strCol[r], arena.Bytes())
					if err != nil {
						t.Fatal(err)
					}
				case WireColUUID16Biased:
					out = append(out, 0, 0, 0, 16)
					out = binary.BigEndian.AppendUint64(out, uint64(uuidHi[r])^bias)
					out = binary.BigEndian.AppendUint64(out, uint64(uuidLo[r])^bias)
				}
			}
			out = finishDataRow(out, start)
		}
		return out, in
	}

	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	// Matrix 1: variable-width mixed (Int64Text + BoolText + Timestamp64 + StrView16 + UUID16Biased)
	mixedSpecs := []WireColSpec{
		{Kind: WireColInt64Text, ColIdx: 0},
		{Kind: WireColBoolText, ColIdx: 1},
		{Kind: WireColTimestamp64, ColIdx: 2},
		{Kind: WireColStrView16, ColIdx: 3},
		{Kind: WireColUUID16Biased, ColIdx: 4},
	}
	// Matrix 2: fixed-width (eligible for 2x unrolled NoNull!)
	fixedSpecs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColBoolText, ColIdx: 1},
		{Kind: WireColTimestamp64, ColIdx: 2},
		{Kind: WireColUUID16Biased, ColIdx: 4},
	}

	for _, tc := range []struct {
		name  string
		specs []WireColSpec
		fixed bool
	}{
		{"mixed_text_ts", mixedSpecs, false},
		{"fixed_booltext_ts", fixedSpecs, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			armNull, _, err := EmitARM64WireBinary(tc.specs)
			if err != nil {
				t.Fatalf("EmitARM64WireBinary: %v", err)
			}
			amdNull, err := EmitAMD64WireBinary(tc.specs)
			if err != nil {
				t.Fatalf("EmitAMD64WireBinary: %v", err)
			}
			var armNN []uint32
			var amdNN []byte
			if tc.fixed {
				armNN, _, err = EmitARM64WireBinaryNoNull(tc.specs)
				if err != nil {
					t.Fatalf("EmitARM64WireBinaryNoNull: %v", err)
				}
				amdNN, err = EmitAMD64WireBinaryNoNull(tc.specs)
				if err != nil {
					t.Fatalf("EmitAMD64WireBinaryNoNull: %v", err)
				}
			}
			cw, err := eng.CompileWire(tc.specs)
			if err != nil {
				t.Fatalf("CompileWire: %v", err)
			}
			if cw.Plan().FixedWidthOnly() != tc.fixed {
				t.Fatalf("FixedWidthOnly = %v, want %v", cw.Plan().FixedWidthOnly(), tc.fixed)
			}
			if NativeJITSupported() && !cw.IsNative() {
				t.Fatalf("expected native JIT wire encoder for %s", tc.name)
			}

			for _, withNulls := range []bool{false, true} {
				for _, withSel := range []bool{false, true} {
					want, in := buildWant(tc.specs, withNulls, withSel)
					in.Out = make([]byte, len(want))
					nFb, err := EvalWireBinaryFallback(tc.specs, &in)
					if err != nil || nFb != len(want) || !bytes.Equal(in.Out[:nFb], want) {
						t.Fatalf("Fallback null=%v sel=%v: n=%d want=%d err=%v", withNulls, withSel, nFb, len(want), err)
					}
					clear(in.Out)
					nNat, err := cw.Emit(&in)
					if err != nil || nNat != len(want) || !bytes.Equal(in.Out[:nNat], want) {
						t.Fatalf("Native null=%v sel=%v: n=%d want=%d err=%v", withNulls, withSel, nNat, len(want), err)
					}
					// Exact-fit OutCap - 1 must return ErrBounds.
					if len(want) > 0 {
						shortIn := in
						shortIn.Out = make([]byte, len(want)-1)
						if _, err := cw.Emit(&shortIn); !errors.Is(err, ErrBounds) {
							t.Fatalf("short OutCap expected ErrBounds, got %v", err)
						}
					}
					// Pure-Go ARM64 & AMD64 emulators.
					inA := in
					inA.Out = make([]byte, len(want))
					mA := newWireEmuMem(tc.specs, &inA)
					if err := runARM64WireEmu(armNull, mA); err != nil || mA.oobFlag() != 0 || !bytes.Equal(mA.out[:mA.outPos()], want) {
						t.Fatalf("ARM64 emu null=%v sel=%v: err=%v oob=%d got=%d want=%d", withNulls, withSel, err, mA.oobFlag(), mA.outPos(), len(want))
					}
					inX := in
					inX.Out = make([]byte, len(want))
					mX := newWireEmuMem(tc.specs, &inX)
					if err := runAMD64WireEmu(amdNull, mX); err != nil || mX.oobFlag() != 0 || !bytes.Equal(mX.out[:mX.outPos()], want) {
						t.Fatalf("AMD64 emu null=%v sel=%v: err=%v oob=%d got=%d want=%d", withNulls, withSel, err, mX.oobFlag(), mX.outPos(), len(want))
					}
					if tc.fixed && !withNulls {
						inAN := in
						inAN.Out = make([]byte, len(want))
						mAN := newWireEmuMem(tc.specs, &inAN)
						if err := runARM64WireEmu(armNN, mAN); err != nil || mAN.oobFlag() != 0 || !bytes.Equal(mAN.out[:mAN.outPos()], want) {
							t.Fatalf("ARM64 NoNull emu sel=%v: err=%v oob=%d", withSel, err, mAN.oobFlag())
						}
						inXN := in
						inXN.Out = make([]byte, len(want))
						mXN := newWireEmuMem(tc.specs, &inXN)
						if err := runAMD64WireEmu(amdNN, mXN); err != nil || mXN.oobFlag() != 0 || !bytes.Equal(mXN.out[:mXN.outPos()], want) {
							t.Fatalf("AMD64 NoNull emu sel=%v: err=%v oob=%d", withSel, err, mXN.oobFlag())
						}
					}
					if !withNulls && !withSel {
						allocs := testing.AllocsPerRun(50, func() {
							if n, e := cw.Emit(&in); e != nil || n != len(want) {
								t.Fatalf("warm Emit: n=%d err=%v", n, e)
							}
						})
						if allocs != 0 {
							t.Fatalf("warm native allocs = %.2f, want 0", allocs)
						}
					}
				}
			}
		})
	}
}

func BenchmarkWireTextMixed(b *testing.B) {
	const rows = 4096
	var arenaInl, arenaOOL StringArena
	specs := []WireColSpec{
		{Kind: WireColInt64Text, ColIdx: 0},
		{Kind: WireColInt64Text, ColIdx: 1},
		{Kind: WireColStrView16, ColIdx: 2},
		{Kind: WireColStrView16, ColIdx: 3},
		{Kind: WireColBoolText, ColIdx: 4},
	}
	var in WireBinaryInput
	in.RowCount = rows
	in.Cols[0] = make([]int64, rows)
	in.Cols[1] = make([]int64, rows)
	in.StrCols[2] = make([]StringView16, rows)
	in.StrCols[3] = make([]StringView16, rows)
	in.Cols[4] = make([]int64, rows)
	for i := range rows {
		in.Cols[0][i] = int64(i + 1)
		in.Cols[1][i] = int64((i - 2048) * 1000003)
		in.StrCols[2][i] = arenaInl.AppendString(fmt.Sprintf("user-%04d", i))
		in.StrCols[3][i] = arenaOOL.AppendString(fmt.Sprintf("user-%04d@example.vibedb.io", i))
		in.Cols[4][i] = int64(i & 1)
	}
	in.StrArenas[2] = arenaInl.Bytes()
	in.StrArenas[3] = arenaOOL.Bytes()
	in.Out = make([]byte, rows*160)

	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		b.Fatal(err)
	}
	defer func() { _ = eng.Close() }()
	cw, err := eng.CompileWire(specs)
	if err != nil {
		b.Fatal(err)
	}
	b.Run("NativeJIT", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, err := cw.Emit(&in); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Fallback", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, err := EvalWireBinaryFallback(specs, &in); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func BenchmarkWireTimestampBoolTextNoNull(b *testing.B) {
	const rows = 4096
	const bias = uint64(1) << 63
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColTimestamp64, ColIdx: 1},
		{Kind: WireColBoolText, ColIdx: 2},
		{Kind: WireColUUID16Biased, ColIdx: 3},
	}
	var in WireBinaryInput
	in.RowCount = rows
	in.Cols[0] = make([]int64, rows)
	in.Cols[1] = make([]int64, rows)
	in.Cols[2] = make([]int64, rows)
	in.Cols[3] = make([]int64, rows)
	in.UUIDLoCols[3] = make([]int64, rows)
	for i := range rows {
		in.Cols[0][i] = int64(i * 100)
		in.Cols[1][i] = 1_781_533_800_000_000 + int64(i)*1000
		in.Cols[2][i] = int64(i & 1)
		in.Cols[3][i] = int64(uint64(i+1) ^ bias)
		in.UUIDLoCols[3][i] = int64(uint64(i*7+3) ^ bias)
	}
	in.Out = make([]byte, rows*80)

	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		b.Fatal(err)
	}
	defer func() { _ = eng.Close() }()
	cw, err := eng.CompileWire(specs)
	if err != nil {
		b.Fatal(err)
	}
	b.Run("NativeJIT_NoNull", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, err := cw.Emit(&in); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Fallback", func(b *testing.B) {
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, err := EvalWireBinaryFallback(specs, &in); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func TestWirePartialErrBoundsParity(t *testing.T) {
	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()

	bias := uint64(1) << 63
	var arena StringArena
	s0 := arena.AppendString("short-0")
	s1 := arena.AppendString("longer-out-of-line-payload-0001")
	s2 := arena.AppendString("tail-2")

	nullableSpecs := []WireColSpec{
		{Kind: WireColInt64Text, ColIdx: 0},
		{Kind: WireColBoolText, ColIdx: 1},
		{Kind: WireColTimestamp64, ColIdx: 2},
		{Kind: WireColStrView16, ColIdx: 3},
	}
	fixedSpecs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColBoolText, ColIdx: 1},
		{Kind: WireColTimestamp64, ColIdx: 2},
		{Kind: WireColUUID16Biased, ColIdx: 4},
	}

	makeInput := func(withNulls bool, sel []uint32) WireBinaryInput {
		var in WireBinaryInput
		in.RowCount = 3
		in.Cols[0] = []int64{42, -99999, 7}
		in.Cols[1] = []int64{1, 0, 1}
		in.Cols[2] = []int64{1_700_000_000_000_000, 1_700_000_000_000_001, 1_700_000_000_000_002}
		in.StrCols[3] = []StringView16{s0, s1, s2}
		in.StrArenas[3] = arena.Bytes()
		in.Cols[4] = []int64{int64(uint64(1) ^ bias), int64(uint64(2) ^ bias), int64(uint64(3) ^ bias)}
		in.UUIDLoCols[4] = []int64{int64(uint64(10) ^ bias), int64(uint64(20) ^ bias), int64(uint64(30) ^ bias)}
		if withNulls {
			in.ColNulls[1] = []uint64{0b010} // row 1 col 1 is NULL
		}
		in.SelIndices = sel
		return in
	}

	for _, tc := range []struct {
		name      string
		specs     []WireColSpec
		withNulls bool
		sel       []uint32
		selOOB    bool
	}{
		{"nullable_short_out", nullableSpecs, true, nil, false},
		{"nonull_short_out", fixedSpecs, false, nil, false},
		{"nonull_sel_oob", fixedSpecs, false, []uint32{0, 99}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cw, err := eng.CompileWire(tc.specs)
			if err != nil {
				t.Fatalf("CompileWire: %v", err)
			}
			// Compute exact row0 length via fallback on RowCount=1.
			row0In := makeInput(tc.withNulls, []uint32{0})
			row0In.Out = make([]byte, 256)
			row0Len, err := EvalWireBinaryFallback(tc.specs, &row0In)
			if err != nil {
				t.Fatalf("row0 fallback: %v", err)
			}
			wantRow0 := append([]byte(nil), row0In.Out[:row0Len]...)

			outCap := row0Len + 1
			if tc.selOOB {
				outCap = 256
			}
			fbIn := makeInput(tc.withNulls, tc.sel)
			fbIn.Out = make([]byte, outCap)
			nFb, errFb := EvalWireBinaryFallback(tc.specs, &fbIn)
			if !errors.Is(errFb, ErrBounds) || nFb != row0Len || !bytes.Equal(fbIn.Out[:nFb], wantRow0) {
				t.Fatalf("fallback: n=%d want=%d err=%v", nFb, row0Len, errFb)
			}

			natIn := makeInput(tc.withNulls, tc.sel)
			natIn.Out = make([]byte, outCap)
			nNat, errNat := cw.Emit(&natIn)
			if !errors.Is(errNat, ErrBounds) || nNat != row0Len || !bytes.Equal(natIn.Out[:nNat], wantRow0) {
				t.Fatalf("native: n=%d want=%d err=%v", nNat, row0Len, errNat)
			}

			if tc.withNulls {
				armCode, _, err := EmitARM64WireBinary(tc.specs)
				if err != nil {
					t.Fatalf("EmitARM64WireBinary: %v", err)
				}
				amdCode, err := EmitAMD64WireBinary(tc.specs)
				if err != nil {
					t.Fatalf("EmitAMD64WireBinary: %v", err)
				}
				emuA := makeInput(true, tc.sel)
				emuA.Out = make([]byte, outCap)
				mA := newWireEmuMem(tc.specs, &emuA)
				if err := runARM64WireEmu(armCode, mA); err != nil || mA.oobFlag() != 1 || mA.outPos() != uint64(row0Len) || !bytes.Equal(mA.out[:mA.outPos()], wantRow0) {
					t.Fatalf("ARM64 emu: err=%v oob=%d pos=%d want=%d", err, mA.oobFlag(), mA.outPos(), row0Len)
				}
				emuX := makeInput(true, tc.sel)
				emuX.Out = make([]byte, outCap)
				mX := newWireEmuMem(tc.specs, &emuX)
				if err := runAMD64WireEmu(amdCode, mX); err != nil || mX.oobFlag() != 1 || mX.outPos() != uint64(row0Len) || !bytes.Equal(mX.out[:mX.outPos()], wantRow0) {
					t.Fatalf("AMD64 emu: err=%v oob=%d pos=%d want=%d", err, mX.oobFlag(), mX.outPos(), row0Len)
				}
			}
		})
	}

	// Pass 1 32-bit rowBytes overflow guard after a near-4GiB StrView16 column.
	for _, tc := range []struct {
		name  string
		spec1 WireColSpec
		null1 bool
	}{
		{"strview_then_null", WireColSpec{Kind: WireColInt64, ColIdx: 1}, true},
		{"strview_then_int64", WireColSpec{Kind: WireColInt64, ColIdx: 1}, false},
		{"strview_then_uuid16", WireColSpec{Kind: WireColUUID16, ColIdx: 1}, false},
	} {
		t.Run("rowbytes_overflow_"+tc.name, func(t *testing.T) {
			specs := []WireColSpec{{Kind: WireColStrView16, ColIdx: 0}, tc.spec1}
			var in WireBinaryInput
			in.RowCount = 1
			in.StrCols[0] = []StringView16{{Len: 0xFFFFFFF4, Tail: 0}} // 7 + 4 + 0xFFFFFFF4 == 0xFFFFFFFF
			in.Cols[1] = []int64{1}
			in.UUIDLoCols[1] = []int64{2}
			if tc.null1 {
				in.ColNulls[1] = []uint64{1}
			}
			in.Out = make([]byte, 64)

			armCode, _, err := EmitARM64WireBinary(specs)
			if err != nil {
				t.Fatalf("EmitARM64WireBinary: %v", err)
			}
			amdCode, err := EmitAMD64WireBinary(specs)
			if err != nil {
				t.Fatalf("EmitAMD64WireBinary: %v", err)
			}
			// Set synthetic 64-bit OutCap and ArenaLen descriptors so only the
			// per-column rowBytes <= 0xFFFFFFFF guard stops Pass 2.
			patchDesc := func(m *wireEmuMem) {
				binary.LittleEndian.PutUint64(m.args[offWireOutCap:], 0x2_0000_0000)
				binary.LittleEndian.PutUint64(m.args[offWireColAuxPtrs:], m.auxBase)
				binary.LittleEndian.PutUint64(m.args[offWireColAuxLens:], 0xFFFF_FFFF)
			}
			mA := newWireEmuMem(specs, &in)
			patchDesc(mA)
			if err := runARM64WireEmu(armCode, mA); err != nil || mA.oobFlag() != 1 || mA.outPos() != 0 {
				t.Fatalf("ARM64 overflow guard: err=%v oob=%d pos=%d", err, mA.oobFlag(), mA.outPos())
			}
			mX := newWireEmuMem(specs, &in)
			patchDesc(mX)
			if err := runAMD64WireEmu(amdCode, mX); err != nil || mX.oobFlag() != 1 || mX.outPos() != 0 {
				t.Fatalf("AMD64 overflow guard: err=%v oob=%d pos=%d", err, mX.oobFlag(), mX.outPos())
			}
		})
	}
}

func TestWireStrView16OverlapParity(t *testing.T) {
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColStrView16, ColIdx: 1},
	}
	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()
	cw, err := eng.CompileWire(specs)
	if err != nil {
		t.Fatalf("CompileWire: %v", err)
	}

	payload := []byte("overlapping-arena-payload-0123456789abcdefghijklmnopqrstuvwxyz")
	rowCount := 4
	cols0 := []int64{1, 2, 3, 4}
	strCol := make([]StringView16, rowCount)
	for i := range rowCount {
		p, _ := encodeStringView16PrefixTail(payload)
		strCol[i] = StringView16{Prefix: p, Len: uint32(len(payload)), Tail: 0}
	}

	for _, perCol := range []bool{false, true} {
		name := "shared_arena"
		if perCol {
			name = "per_col_arena"
		}
		t.Run(name, func(t *testing.T) {
			// Place source payload at offset 0 of a shared backing buffer and
			// overlap Out starting at offset 8 (inside the live source range).
			backingFb := make([]byte, 1024)
			copy(backingFb[0:], payload)
			var inFb WireBinaryInput
			inFb.RowCount = rowCount
			inFb.Cols[0] = cols0
			inFb.StrCols[1] = strCol
			if perCol {
				inFb.StrArenas[1] = backingFb[:len(payload)]
			} else {
				inFb.Arena = backingFb[:len(payload)]
			}
			inFb.Out = backingFb[8:]
			nFb, err := EvalWireBinaryFallback(specs, &inFb)
			if err != nil {
				t.Fatalf("fallback overlap: %v", err)
			}
			want := append([]byte(nil), inFb.Out[:nFb]...)

			backingNat := make([]byte, 1024)
			copy(backingNat[0:], payload)
			var inNat WireBinaryInput
			inNat.RowCount = rowCount
			inNat.Cols[0] = cols0
			inNat.StrCols[1] = strCol
			if perCol {
				inNat.StrArenas[1] = backingNat[:len(payload)]
			} else {
				inNat.Arena = backingNat[:len(payload)]
			}
			inNat.Out = backingNat[8:]
			nNat, err := cw.Emit(&inNat)
			if err != nil {
				t.Fatalf("native overlap: %v", err)
			}
			if nNat != nFb || !bytes.Equal(inNat.Out[:nNat], want) {
				t.Fatalf("overlap mismatch: got n=%d want n=%d", nNat, nFb)
			}
		})
	}

	// Non-overlapping fast path must remain 0 allocs/op.
	var arena StringArena
	var fastIn WireBinaryInput
	fastIn.RowCount = rowCount
	fastIn.Cols[0] = cols0
	fastIn.StrCols[1] = make([]StringView16, rowCount)
	for i := range rowCount {
		fastIn.StrCols[1][i] = arena.Append(payload)
	}
	fastIn.StrArenas[1] = arena.Bytes()
	fastIn.Out = make([]byte, 1024)
	allocs := testing.AllocsPerRun(50, func() {
		if _, err := cw.Emit(&fastIn); err != nil {
			t.Fatalf("warm Emit: %v", err)
		}
	})
	if allocs != 0 {
		t.Fatalf("non-overlapping native allocs = %.2f, want 0", allocs)
	}
}

func TestValidateWireColsUnsupportedPR14Kinds(t *testing.T) {
	var cols PipelineCols
	cols.RowCount = 1
	for _, kind := range []PipelineWireColKind{
		WireColInt64Text,
		WireColBoolText,
		WireColTimestamp64,
	} {
		err := cols.validateWireCols([]PipelineWireCol{{Kind: kind, ColIdx: 0}})
		if !errors.Is(err, ErrUnsupported) {
			t.Fatalf("validateWireCols(kind=%d): got %v, want ErrUnsupported", kind, err)
		}
	}
}

func TestWireMaxCols32VerifierAndEmuParity(t *testing.T) {
	const bias = uint64(1) << 63
	kinds := [6]PipelineWireColKind{
		WireColInt64,
		WireColInt64Text,
		WireColBoolText,
		WireColTimestamp64,
		WireColStrView16,
		WireColUUID16Biased,
	}
	specs := make([]WireColSpec, MaxCols)
	for i := range MaxCols {
		specs[i] = WireColSpec{Kind: kinds[i%len(kinds)], ColIdx: i}
	}

	armCode, _, err := EmitARM64WireBinary(specs)
	if err != nil {
		t.Fatalf("EmitARM64WireBinary(MaxCols=%d): %v", MaxCols, err)
	}
	if err := VerifyARM64WireCode(armCode); err != nil {
		t.Fatalf("VerifyARM64WireCode(MaxCols=%d): %v", MaxCols, err)
	}
	amdCode, err := EmitAMD64WireBinary(specs)
	if err != nil {
		t.Fatalf("EmitAMD64WireBinary(MaxCols=%d): %v", MaxCols, err)
	}
	if err := VerifyAMD64WireCode(amdCode); err != nil {
		t.Fatalf("VerifyAMD64WireCode(MaxCols=%d): %v", MaxCols, err)
	}

	const rows = 5
	var arena StringArena
	var base WireBinaryInput
	base.RowCount = rows
	for i := range MaxCols {
		switch specs[i].Kind {
		case WireColInt64:
			col := make([]int64, rows)
			for r := range rows {
				col[r] = int64((i+1)*100 + r)
			}
			base.Cols[i] = col
		case WireColInt64Text:
			col := make([]int64, rows)
			for r := range rows {
				v := int64((i+1)*1000 + r*17)
				if r%2 == 1 {
					v = -v
				}
				col[r] = v
			}
			base.Cols[i] = col
		case WireColBoolText:
			col := make([]int64, rows)
			for r := range rows {
				col[r] = int64((i + r) & 1)
			}
			base.Cols[i] = col
		case WireColTimestamp64:
			col := make([]int64, rows)
			for r := range rows {
				col[r] = 1_750_000_000_000_000 + int64(i*1000+r)
			}
			base.Cols[i] = col
		case WireColStrView16:
			col := make([]StringView16, rows)
			for r := range rows {
				if r%2 == 0 {
					col[r] = arena.AppendString(fmt.Sprintf("c%02dr%d", i, r))
				} else {
					col[r] = arena.AppendString(fmt.Sprintf("col-%02d-row-%d-out-of-line-value", i, r))
				}
			}
			base.StrCols[i] = col
		case WireColUUID16Biased:
			hi := make([]int64, rows)
			lo := make([]int64, rows)
			for r := range rows {
				hi[r] = int64(uint64(i+1) ^ bias)
				lo[r] = int64(uint64(r+100) ^ bias)
			}
			base.Cols[i] = hi
			base.UUIDLoCols[i] = lo
		}
	}
	base.Arena = arena.Bytes()

	eng, err := NewEngine(EngineOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = eng.Close() }()
	cw, err := eng.CompileWire(specs)
	if err != nil {
		t.Fatalf("CompileWire(MaxCols=%d): %v", MaxCols, err)
	}

	for _, withNulls := range []bool{false, true} {
		in := base
		if withNulls {
			for i := range MaxCols {
				if i%3 == 0 || i == MaxCols-1 {
					in.ColNulls[i] = []uint64{uint64(1) << uint(i%rows)}
				}
			}
		}
		in.Out = make([]byte, 8192)
		nFb, err := EvalWireBinaryFallback(specs, &in)
		if err != nil {
			t.Fatalf("fallback null=%v: %v", withNulls, err)
		}
		want := append([]byte(nil), in.Out[:nFb]...)

		clear(in.Out)
		nNat, err := cw.Emit(&in)
		if err != nil || nNat != len(want) || !bytes.Equal(in.Out[:nNat], want) {
			t.Fatalf("native null=%v: n=%d want=%d err=%v", withNulls, nNat, len(want), err)
		}

		inA := in
		inA.Out = make([]byte, len(want))
		mA := newWireEmuMem(specs, &inA)
		if err := runARM64WireEmu(armCode, mA); err != nil || mA.oobFlag() != 0 || !bytes.Equal(mA.out[:mA.outPos()], want) {
			t.Fatalf("ARM64 emu null=%v: err=%v oob=%d pos=%d want=%d", withNulls, err, mA.oobFlag(), mA.outPos(), len(want))
		}

		inX := in
		inX.Out = make([]byte, len(want))
		mX := newWireEmuMem(specs, &inX)
		if err := runAMD64WireEmu(amdCode, mX); err != nil || mX.oobFlag() != 0 || !bytes.Equal(mX.out[:mX.outPos()], want) {
			t.Fatalf("AMD64 emu null=%v: err=%v oob=%d pos=%d want=%d", withNulls, err, mX.oobFlag(), mX.outPos(), len(want))
		}
	}
}
