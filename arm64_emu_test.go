package exprjit

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
	"testing"
)

const (
	a64EmuHashTouchedBase uint64 = 0x9700_0000
	a64EmuHashMinsBase    uint64 = 0x9800_0000
	a64EmuHashMaxsBase    uint64 = 0x9900_0000
	a64EmuMultiAggBase    uint64 = 0x9A00_0000
	a64EmuBitsetSlotBase  uint64 = 0x9B00_0000
	a64EmuCompColsBase    uint64 = 0xC000_0000
	a64EmuProbeKeysBase   uint64 = 0xD000_0000
	a64EmuProbeValsBase   uint64 = 0xD100_0000
	a64EmuProbeOccBase    uint64 = 0xD200_0000
	a64EmuProbeSKeysBase  uint64 = 0xE000_0000
	a64EmuProbeSValsBase  uint64 = 0xE400_0000
	a64EmuProbeSOccBase   uint64 = 0xE800_0000
	a64EmuBloomBase       uint64 = 0xEC00_0000
	a64EmuALPExcBMBase    uint64 = 0xF000_0000
	a64EmuALPExcValBase   uint64 = 0x1_0000_0000
)

type a64EmuMemIF interface {
	readU64(addr uint64) (uint64, error)
	writeU64(addr, val uint64) error
	writeU32(addr uint64, val uint32) error
}

type a64EmuNarrowMemIF interface {
	readU8(addr uint64) (byte, error)
	readU16(addr uint64) (uint16, error)
	readU32(addr uint64) (uint32, error)
}

// a64EmuMem wraps *emuMem to handle v0.3.0 batchArgs fields (Params, HashGroups,
// HashTouched, HashMins, HashMaxs, MultiAggOut, BitsetSlots) without touching
// amd64_emu_test.go.
type a64EmuMem struct {
	*emuMem
	aggSlots [MaxAggs]multiAggSlot
}

func newARM64EmuMem(p *Program, in *EvalInput, res *EvalResult) *a64EmuMem {
	base := newEmuMem(p, in, res)
	m := &a64EmuMem{emuMem: base}
	put := func(off int, v uint64) { binary.LittleEndian.PutUint64(m.args[off:], v) }
	for s := range MaxParams {
		isF64 := false
		for i := range p.Nodes {
			if p.Nodes[i].Op == OpParamF64 && int(p.Nodes[i].Imm) == s {
				isF64 = true
				break
			}
		}
		if isF64 {
			put(offParams+s*8, math.Float64bits(in.ParamsF64[s]))
		} else {
			put(offParams+s*8, uint64(in.ParamsI64[s]))
		}
	}
	for s := range MaxBitsets {
		if len(in.Bitsets[s]) > 0 {
			put(offBitsetSlotsPtr+s*8, a64EmuBitsetSlotBase+uint64(s)*emuStride)
			if in.BitsetSlotsBits[s] > 0 {
				put(offBitsetSlotsBits+s*8, in.BitsetSlotsBits[s])
			} else {
				put(offBitsetSlotsBits+s*8, uint64(len(in.Bitsets[s]))*64)
			}
		}
	}
	for c := range p.NumCols {
		if len(in.CompressedCols[c]) > 0 {
			put(offCompressedCols+c*8, a64EmuCompColsBase+uint64(c)*emuStride)
		}
	}
	if len(in.ProbeKeys) > 0 {
		put(offProbeKeysPtr, a64EmuProbeKeysBase)
		put(offProbeOccupiedPtr, a64EmuProbeOccBase)
		put(offProbeCap, uint64(len(in.ProbeKeys)))
		if len(in.ProbeVals) > 0 {
			put(offProbeValsPtr, a64EmuProbeValsBase)
		}
	}
	for s := range MaxProbeTables {
		if len(in.ProbeSlotKeys[s]) > 0 {
			put(offProbeSlotKeysPtr+s*8, a64EmuProbeSKeysBase+uint64(s)*emuStride)
			put(offProbeSlotOccPtr+s*8, a64EmuProbeSOccBase+uint64(s)*emuStride)
			put(offProbeSlotCap+s*8, uint64(len(in.ProbeSlotKeys[s])))
			if len(in.ProbeSlotVals[s]) > 0 {
				put(offProbeSlotValsPtr+s*8, a64EmuProbeSValsBase+uint64(s)*emuStride)
			}
		}
	}
	for s := range MaxBlooms {
		if len(in.BloomBlocks[s]) > 0 {
			put(offBloomBlocksPtr+s*8, a64EmuBloomBase+uint64(s)*emuStride)
			put(offBloomBlockMask+s*8, uint64(in.BloomBlockMask[s]))
		}
	}
	for c := range p.NumCols {
		put(offALPScale+c*8, math.Float64bits(in.ALPScale[c]))
		if len(in.ALPExcBitmap[c]) > 0 {
			put(offALPExcBitmapPtr+c*8, a64EmuALPExcBMBase+uint64(c)*emuStride)
			put(offALPExcValsPtr+c*8, a64EmuALPExcValBase+uint64(c)*emuStride)
		}
	}
	if (p.Sink == SinkHashGroupSum || p.Sink == SinkHashGroupMinMaxSumCount || p.Sink == SinkHashGroupMultiAgg) && len(in.HashKeys) > 0 {
		put(offHashKeysPtr, emuHashKeysBase)
		if p.HasGroupCol2 && len(in.HashKeys2) > 0 {
			put(offHashKeys2Ptr, emuHashKeys2Base)
		}
		if len(in.HashSums) > 0 {
			put(offHashSumsPtr, emuHashSumsBase)
		}
		put(offHashCountsPtr, emuHashCntsBase)
		put(offHashCap, uint64(len(in.HashKeys)))
		put(offHashGroups, res.HashGroups)
		put(offHashTouchedLen, res.HashTouchedLen)
		if len(in.HashTouched) > 0 {
			put(offHashTouchedPtr, a64EmuHashTouchedBase)
			put(offHashTouchedCap, uint64(len(in.HashTouched)))
		}
		if p.Sink == SinkHashGroupMinMaxSumCount {
			put(offHashMinsPtr, a64EmuHashMinsBase)
			put(offHashMaxsPtr, a64EmuHashMaxsBase)
		}
	}
	if p.Sink == SinkHashGroupMultiAgg || p.Sink == SinkGroupMultiAgg {
		for ai := range p.Aggs {
			if len(in.HashAggVals[ai]) > 0 {
				put(offHashAggValsPtr+ai*8, emuHashAggValsBase+uint64(ai)*emuStride)
			}
			if len(in.HashAggCounts[ai]) > 0 {
				put(offHashAggCountsPtr+ai*8, emuHashAggCntsBase+uint64(ai)*emuStride)
			}
		}
	}
	if len(in.OutIndices) > 0 {
		put(offCompressLUTPtr, emuCompressLUTBase)
	}
	if p.Sink == SinkMultiAgg {
		for ai, a := range p.Aggs {
			ar := &res.AggResults[ai]
			m.aggSlots[ai].Count = ar.Count
			switch a.Op {
			case AggSumI64:
				m.aggSlots[ai].Val = uint64(ar.SumI64)
			case AggMinI64:
				m.aggSlots[ai].Val = uint64(ar.MinI64)
				if !ar.HasVal {
					m.aggSlots[ai].Count = 0
				}
			case AggMaxI64:
				m.aggSlots[ai].Val = uint64(ar.MaxI64)
				if !ar.HasVal {
					m.aggSlots[ai].Count = 0
				}
			case AggSumF64:
				m.aggSlots[ai].Val = math.Float64bits(ar.SumF64)
			case AggMinF64:
				m.aggSlots[ai].Val = math.Float64bits(ar.MinF64)
				if !ar.HasVal {
					m.aggSlots[ai].Count = 0
				}
			case AggMaxF64:
				m.aggSlots[ai].Val = math.Float64bits(ar.MaxF64)
				if !ar.HasVal {
					m.aggSlots[ai].Count = 0
				}
			}
		}
		put(offMultiAggOutPtr, a64EmuMultiAggBase)
	}
	return m
}

func (m *a64EmuMem) readU64(addr uint64) (uint64, error) {
	switch {
	case addr >= a64EmuHashMinsBase && addr < a64EmuHashMinsBase+uint64(len(m.in.HashMins))*8:
		return uint64(m.in.HashMins[(addr-a64EmuHashMinsBase)/8]), nil
	case addr >= a64EmuHashMaxsBase && addr < a64EmuHashMaxsBase+uint64(len(m.in.HashMaxs))*8:
		return uint64(m.in.HashMaxs[(addr-a64EmuHashMaxsBase)/8]), nil
	case addr >= a64EmuMultiAggBase && addr+8 <= a64EmuMultiAggBase+MaxAggs*16:
		off := addr - a64EmuMultiAggBase
		idx := off / 16
		if off%16 == 0 {
			return m.aggSlots[idx].Val, nil
		}
		if off%16 == 8 {
			return m.aggSlots[idx].Count, nil
		}
		return 0, fmt.Errorf("unaligned multiagg read off=%d", off)
	case addr >= a64EmuBitsetSlotBase && addr < a64EmuBitsetSlotBase+MaxBitsets*emuStride:
		s := (addr - a64EmuBitsetSlotBase) / emuStride
		off := (addr - a64EmuBitsetSlotBase) % emuStride
		if off%8 != 0 || int(off/8) >= len(m.in.Bitsets[s]) {
			return 0, fmt.Errorf("OOB bitset slot read s=%d off=%d", s, off)
		}
		return m.in.Bitsets[s][off/8], nil
	case addr >= a64EmuCompColsBase && addr < a64EmuCompColsBase+MaxCols*emuStride:
		c := (addr - a64EmuCompColsBase) / emuStride
		off := (addr - a64EmuCompColsBase) % emuStride
		if int(c) >= m.p.NumCols || int(off)+8 > len(m.in.CompressedCols[c]) {
			return 0, fmt.Errorf("OOB comp col read64 c=%d off=%d", c, off)
		}
		return binary.LittleEndian.Uint64(m.in.CompressedCols[c][off:]), nil
	case addr >= a64EmuProbeKeysBase && addr < a64EmuProbeKeysBase+uint64(len(m.in.ProbeKeys))*8:
		return uint64(m.in.ProbeKeys[(addr-a64EmuProbeKeysBase)/8]), nil
	case addr >= a64EmuProbeValsBase && addr < a64EmuProbeValsBase+uint64(len(m.in.ProbeVals))*8:
		return uint64(m.in.ProbeVals[(addr-a64EmuProbeValsBase)/8]), nil
	case addr >= a64EmuProbeOccBase && addr < a64EmuProbeOccBase+uint64(len(m.in.ProbeOccupied))*8:
		return m.in.ProbeOccupied[(addr-a64EmuProbeOccBase)/8], nil
	case addr >= a64EmuProbeSKeysBase && addr < a64EmuProbeSKeysBase+MaxProbeTables*emuStride:
		s := (addr - a64EmuProbeSKeysBase) / emuStride
		off := (addr - a64EmuProbeSKeysBase) % emuStride
		if off%8 != 0 || int(off/8) >= len(m.in.ProbeSlotKeys[s]) {
			return 0, fmt.Errorf("OOB probe slot key read s=%d off=%d", s, off)
		}
		return uint64(m.in.ProbeSlotKeys[s][off/8]), nil
	case addr >= a64EmuProbeSValsBase && addr < a64EmuProbeSValsBase+MaxProbeTables*emuStride:
		s := (addr - a64EmuProbeSValsBase) / emuStride
		off := (addr - a64EmuProbeSValsBase) % emuStride
		if off%8 != 0 || int(off/8) >= len(m.in.ProbeSlotVals[s]) {
			return 0, fmt.Errorf("OOB probe slot val read s=%d off=%d", s, off)
		}
		return uint64(m.in.ProbeSlotVals[s][off/8]), nil
	case addr >= a64EmuProbeSOccBase && addr < a64EmuProbeSOccBase+MaxProbeTables*emuStride:
		s := (addr - a64EmuProbeSOccBase) / emuStride
		off := (addr - a64EmuProbeSOccBase) % emuStride
		if off%8 != 0 || int(off/8) >= len(m.in.ProbeSlotOccupied[s]) {
			return 0, fmt.Errorf("OOB probe slot occ read s=%d off=%d", s, off)
		}
		return m.in.ProbeSlotOccupied[s][off/8], nil
	case addr >= a64EmuALPExcBMBase && addr < a64EmuALPExcBMBase+MaxCols*emuStride:
		c := (addr - a64EmuALPExcBMBase) / emuStride
		off := (addr - a64EmuALPExcBMBase) % emuStride
		if int(c) >= m.p.NumCols || off%8 != 0 || int(off/8) >= len(m.in.ALPExcBitmap[c]) {
			return 0, fmt.Errorf("OOB alp exc bitmap read c=%d off=%d", c, off)
		}
		return m.in.ALPExcBitmap[c][off/8], nil
	case addr >= a64EmuALPExcValBase && addr < a64EmuALPExcValBase+MaxCols*emuStride:
		c := (addr - a64EmuALPExcValBase) / emuStride
		off := (addr - a64EmuALPExcValBase) % emuStride
		if int(c) >= m.p.NumCols || off%8 != 0 || int(off/8) >= len(m.in.ALPExcVals[c]) {
			return 0, fmt.Errorf("OOB alp exc val read c=%d off=%d", c, off)
		}
		return math.Float64bits(m.in.ALPExcVals[c][off/8]), nil
	}
	return m.emuMem.readU64(addr)
}

func (m *a64EmuMem) readU8(addr uint64) (byte, error) {
	if addr >= a64EmuCompColsBase && addr < a64EmuCompColsBase+MaxCols*emuStride {
		c := (addr - a64EmuCompColsBase) / emuStride
		off := (addr - a64EmuCompColsBase) % emuStride
		if int(c) >= m.p.NumCols || int(off) >= len(m.in.CompressedCols[c]) {
			return 0, fmt.Errorf("OOB comp col read8 c=%d off=%d", c, off)
		}
		return m.in.CompressedCols[c][off], nil
	}
	return 0, fmt.Errorf("OOB read8 addr=%#x", addr)
}

func (m *a64EmuMem) readU16(addr uint64) (uint16, error) {
	if addr >= a64EmuCompColsBase && addr < a64EmuCompColsBase+MaxCols*emuStride {
		c := (addr - a64EmuCompColsBase) / emuStride
		off := (addr - a64EmuCompColsBase) % emuStride
		if int(c) >= m.p.NumCols || int(off)+2 > len(m.in.CompressedCols[c]) {
			return 0, fmt.Errorf("OOB comp col read16 c=%d off=%d", c, off)
		}
		return binary.LittleEndian.Uint16(m.in.CompressedCols[c][off:]), nil
	}
	return 0, fmt.Errorf("OOB read16 addr=%#x", addr)
}

func (m *a64EmuMem) readU32(addr uint64) (uint32, error) {
	if addr >= a64EmuBloomBase && addr < a64EmuBloomBase+MaxBlooms*emuStride {
		s := (addr - a64EmuBloomBase) / emuStride
		off := (addr - a64EmuBloomBase) % emuStride
		if off%4 != 0 || int(off/4) >= len(m.in.BloomBlocks[s]) {
			return 0, fmt.Errorf("OOB bloom read32 s=%d off=%d", s, off)
		}
		return m.in.BloomBlocks[s][off/4], nil
	}
	if addr >= a64EmuCompColsBase && addr < a64EmuCompColsBase+MaxCols*emuStride {
		c := (addr - a64EmuCompColsBase) / emuStride
		off := (addr - a64EmuCompColsBase) % emuStride
		if int(c) >= m.p.NumCols || int(off)+4 > len(m.in.CompressedCols[c]) {
			return 0, fmt.Errorf("OOB comp col read32 c=%d off=%d", c, off)
		}
		return binary.LittleEndian.Uint32(m.in.CompressedCols[c][off:]), nil
	}
	return 0, fmt.Errorf("OOB read32 addr=%#x", addr)
}

func (m *a64EmuMem) writeU64(addr, val uint64) error {
	switch {
	case addr >= a64EmuHashMinsBase && addr < a64EmuHashMinsBase+uint64(len(m.in.HashMins))*8:
		m.in.HashMins[(addr-a64EmuHashMinsBase)/8] = int64(val)
		return nil
	case addr >= a64EmuHashMaxsBase && addr < a64EmuHashMaxsBase+uint64(len(m.in.HashMaxs))*8:
		m.in.HashMaxs[(addr-a64EmuHashMaxsBase)/8] = int64(val)
		return nil
	case addr >= a64EmuMultiAggBase && addr+8 <= a64EmuMultiAggBase+MaxAggs*16:
		off := addr - a64EmuMultiAggBase
		idx := off / 16
		if off%16 == 0 {
			m.aggSlots[idx].Val = val
			return nil
		}
		if off%16 == 8 {
			m.aggSlots[idx].Count = val
			return nil
		}
		return fmt.Errorf("unaligned multiagg write off=%d", off)
	}
	return m.emuMem.writeU64(addr, val)
}

func (m *a64EmuMem) writeU32(addr uint64, val uint32) error {
	if addr >= a64EmuHashTouchedBase && addr+4 <= a64EmuHashTouchedBase+uint64(len(m.in.HashTouched))*4 && (addr-a64EmuHashTouchedBase)%4 == 0 {
		m.in.HashTouched[(addr-a64EmuHashTouchedBase)/4] = val
		return nil
	}
	return m.emuMem.writeU32(addr, val)
}

func (m *a64EmuMem) syncResult(res *EvalResult) {
	m.emuMem.syncResult(res)
	get := func(off int) uint64 { return binary.LittleEndian.Uint64(m.args[off:]) }
	res.HashGroups = get(offHashGroups)
	res.HashTouchedLen = get(offHashTouchedLen)
	if m.p.Sink == SinkMultiAgg {
		for ai, a := range m.p.Aggs {
			ar := &res.AggResults[ai]
			sl := m.aggSlots[ai]
			ar.Count = sl.Count
			switch a.Op {
			case AggSumI64:
				ar.SumI64 = int64(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggMinI64:
				ar.MinI64 = int64(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggMaxI64:
				ar.MaxI64 = int64(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggSumF64:
				ar.SumF64 = math.Float64frombits(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggMinF64:
				ar.MinF64 = math.Float64frombits(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggMaxF64:
				ar.MaxF64 = math.Float64frombits(sl.Val)
				ar.HasVal = sl.Count > 0
			}
		}
	}
}

type a64Flags struct{ n, z, c, v bool }

func (fl *a64Flags) setSub(a, b uint64) {
	r := a - b
	fl.n = int64(r) < 0
	fl.z = r == 0
	fl.c = a >= b
	fl.v = (int64(a^b) < 0) && (int64(a^r) < 0)
}

func (fl a64Flags) eval(cond uint32) bool {
	switch cond {
	case 0: // EQ
		return fl.z
	case 1: // NE
		return !fl.z
	case 2: // CS/HS
		return fl.c
	case 3: // CC/LO
		return !fl.c
	case 4: // MI
		return fl.n
	case 5: // PL
		return !fl.n
	case 6: // VS
		return fl.v
	case 7: // VC
		return !fl.v
	case 8: // HI
		return fl.c && !fl.z
	case 9: // LS
		return !fl.c || fl.z
	case 10: // GE
		return fl.n == fl.v
	case 11: // LT
		return fl.n != fl.v
	case 12: // GT
		return !fl.z && fl.n == fl.v
	case 13: // LE
		return fl.z || fl.n != fl.v
	case 14, 15: // AL/NV
		return true
	}
	panic(fmt.Sprintf("unsupported ARM64 cond %#x", cond))
}

func runARM64Emu(words []uint32, m *emuMem) error {
	return runARM64EmuMem(words, m)
}

func runARM64EmuMem(words []uint32, m a64EmuMemIF) error {
	var x [32]uint64
	var v [32][2]uint64 // 128-bit NEON regs (two 64-bit lanes)
	x[a64Args] = emuArgsBase
	var fl a64Flags
	pc := 0
	steps := 0
	const maxSteps = 2_000_000

	getX := func(r uint32) uint64 {
		if r == 31 {
			return 0
		}
		return x[r]
	}
	setX := func(r uint32, val uint64) error {
		if r == 31 {
			return nil
		}
		if !isAllowedARM64GPR(r) || r == a64Args {
			return fmt.Errorf("sandbox trap: ARM64 write to forbidden X%d at pc=%d", r, pc)
		}
		x[r] = val
		return nil
	}
	checkV := func(r uint32) error {
		if !isAllowedARM64VReg(r) {
			return fmt.Errorf("sandbox trap: ARM64 touched forbidden V%d at pc=%d", r, pc)
		}
		return nil
	}

	for {
		if steps++; steps > maxSteps {
			return fmt.Errorf("arm64 emulator step cap exceeded")
		}
		if pc < 0 || pc >= len(words) {
			return fmt.Errorf("arm64 pc out of bounds: %d", pc)
		}
		w := words[pc]
		if w == a64RET {
			return nil
		}
		rd := w & 31
		rn := (w >> 5) & 31
		rm := (w >> 16) & 31

		switch {
		case (w & 0xFF800000) == 0xD2800000: // MOVZ
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			if err := setX(rd, imm16<<hw); err != nil {
				return err
			}
		case (w & 0xFF800000) == 0xF2800000: // MOVK
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			cur := getX(rd) &^ (uint64(0xFFFF) << hw)
			if err := setX(rd, cur|(imm16<<hw)); err != nil {
				return err
			}
		case (w & 0xFF800000) == 0x92800000: // MOVN
			imm16 := uint64((w >> 5) & 0xFFFF)
			hw := ((w >> 21) & 3) * 16
			if err := setX(rd, ^(imm16 << hw)); err != nil {
				return err
			}
		case (w & 0xFFC00000) == 0x91000000: // ADD imm12
			imm := uint64((w >> 10) & 0xFFF)
			if err := setX(rd, getX(rn)+imm); err != nil {
				return err
			}
		case (w & 0xFFC00000) == 0xD1000000: // SUB imm12
			imm := uint64((w >> 10) & 0xFFF)
			if err := setX(rd, getX(rn)-imm); err != nil {
				return err
			}
		case (w & 0xFFC00000) == 0xF1000000: // SUBS XZR, Xn, #imm12
			imm := uint64((w >> 10) & 0xFFF)
			fl.setSub(getX(rn), imm)
		case (w & 0xFFE00000) == 0x8B000000: // ADD Xd, Xn, Xm, LSL #imm6
			sh := (w >> 10) & 63
			if err := setX(rd, getX(rn)+(getX(rm)<<sh)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xCB000000: // SUB
			if err := setX(rd, getX(rn)-getX(rm)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x8A000000: // AND
			if err := setX(rd, getX(rn)&getX(rm)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x8A200000: // BIC
			if err := setX(rd, getX(rn)&^getX(rm)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xAA000000: // ORR
			if err := setX(rd, getX(rn)|getX(rm)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xCA000000: // EOR
			if err := setX(rd, getX(rn)^getX(rm)); err != nil {
				return err
			}
		case (w & 0xFFE00000) == 0x9B000000: // MUL / MADD / MSUB
			ra := (w >> 10) & 31
			prod := uint64(int64(getX(rn)) * int64(getX(rm)))
			var res uint64
			if (w & (1 << 15)) != 0 {
				res = getX(ra) - prod
			} else {
				res = getX(ra) + prod
			}
			if err := setX(rd, res); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xEA000000: // ANDS XZR, Xn, Xm (TST)
			tv := getX(rn) & getX(rm)
			fl = a64Flags{n: int64(tv) < 0, z: tv == 0}
		case (w & 0xFFE0FC00) == 0x9B407C00: // SMULH
			a, b := int64(getX(rn)), int64(getX(rm))
			hi, _ := bits.Mul64(uint64(a), uint64(b))
			if a < 0 {
				hi -= uint64(b)
			}
			if b < 0 {
				hi -= uint64(a)
			}
			if err := setX(rd, hi); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xEB000000: // SUBS XZR, Xn, Xm
			fl.setSub(getX(rn), getX(rm))
		case (w & 0xFFE00C10) == 0xFA400000: // CCMP Xn, Xm, #nzcv, cond
			cond := (w >> 12) & 15
			nzcv := w & 15
			if fl.eval(cond) {
				fl.setSub(getX(rn), getX(rm))
			} else {
				fl.n = (nzcv & 8) != 0
				fl.z = (nzcv & 4) != 0
				fl.c = (nzcv & 2) != 0
				fl.v = (nzcv & 1) != 0
			}
		case (w & 0xFFE00C10) == 0xFA400800: // CCMP Xn, #imm5, #nzcv, cond
			cond := (w >> 12) & 15
			nzcv := w & 15
			imm5 := uint64((w >> 16) & 31)
			if fl.eval(cond) {
				fl.setSub(getX(rn), imm5)
			} else {
				fl.n = (nzcv & 8) != 0
				fl.z = (nzcv & 4) != 0
				fl.c = (nzcv & 2) != 0
				fl.v = (nzcv & 1) != 0
			}
		case (w & 0xFFE0FC00) == 0x9AC02000: // LSLV
			if err := setX(rd, getX(rn)<<(getX(rm)&63)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x9AC02400: // LSRV
			if err := setX(rd, getX(rn)>>(getX(rm)&63)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x9AC02800: // ASRV
			if err := setX(rd, uint64(int64(getX(rn))>>(getX(rm)&63))); err != nil {
				return err
			}
		case (w & 0xFFC00000) == 0xD3400000: // UBFM (LSR/UBFX)
			immr := (w >> 16) & 63
			imms := (w >> 10) & 63
			src := getX(rn)
			var out uint64
			if imms >= immr {
				width := imms - immr + 1
				mask := ^uint64(0)
				if width < 64 {
					mask = (uint64(1) << width) - 1
				}
				out = (src >> immr) & mask
			} else {
				// ARM64 UBFM wrap (used for LSL imm): dst[(64-immr) .. (64-immr+imms)] = src[0 .. imms].
				width := imms + 1
				srcMask := ^uint64(0)
				if width < 64 {
					srcMask = (uint64(1) << width) - 1
				}
				out = (src & srcMask) << (64 - immr)
			}
			if err := setX(rd, out); err != nil {
				return err
			}
		case (w & 0xFFC00000) == 0x93400000: // SBFM (ASR imm)
			immr := (w >> 16) & 63
			imms := (w >> 10) & 63
			if imms != 63 {
				return fmt.Errorf("unsupported SBFM immr=%d imms=%d", immr, imms)
			}
			if err := setX(rd, uint64(int64(getX(rn))>>immr)); err != nil {
				return err
			}
		case (w & 0xFFC00000) == 0xB3400000: // BFM (BFI 1-bit)
			immr := (w >> 16) & 63
			imms := (w >> 10) & 63
			lsb := (64 - immr) & 63
			width := imms + 1
			mask := ((uint64(1) << width) - 1) << lsb
			val := (getX(rn) << lsb) & mask
			cur := getX(rd) &^ mask
			if err := setX(rd, cur|val); err != nil {
				return err
			}
		case (w & 0xFFE00C00) == 0x9A800000: // CSEL
			cond := (w >> 12) & 15
			val := getX(rm)
			if fl.eval(cond) {
				val = getX(rn)
			}
			if err := setX(rd, val); err != nil {
				return err
			}
		case (w & 0xFFE00C00) == 0x9A800400: // CSINC
			cond := (w >> 12) & 15
			val := getX(rm) + 1
			if fl.eval(cond) {
				val = getX(rn)
			}
			if err := setX(rd, val); err != nil {
				return err
			}
		case (w & 0xFFE00C00) == 0xDA800400: // CSNEG
			cond := (w >> 12) & 15
			val := 0 - getX(rm)
			if fl.eval(cond) {
				val = getX(rn)
			}
			if err := setX(rd, val); err != nil {
				return err
			}
		case (w & 0xFFC00000) == 0xF9400000: // LDR Xt, [Xn, #uimm*8]
			off := uint64(((w >> 10) & 0xFFF) << 3)
			val, err := m.readU64(getX(rn) + off)
			if err != nil {
				return err
			}
			if err := setX(rd, val); err != nil {
				return err
			}
		case (w & 0xFFC00000) == 0xA9400000: // LDP Xt1, Xt2, [Xn, #imm7*8]
			imm7 := int64(int32((w>>15)&0x7F)<<25>>25) * 8
			base := uint64(int64(getX(rn)) + imm7)
			v1, err := m.readU64(base)
			if err != nil {
				return err
			}
			v2, err := m.readU64(base + 8)
			if err != nil {
				return err
			}
			rt2 := (w >> 10) & 31
			if err := setX(rd, v1); err != nil {
				return err
			}
			if err := setX(rt2, v2); err != nil {
				return err
			}
		case (w & 0xFFC00000) == 0xF9000000: // STR Xt, [Xn, #uimm*8]
			off := uint64(((w >> 10) & 0xFFF) << 3)
			if err := m.writeU64(getX(rn)+off, getX(rd)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xF8607800: // LDR Xt, [Xn, Xm, LSL #3]
			val, err := m.readU64(getX(rn) + (getX(rm) << 3))
			if err != nil {
				return err
			}
			if err := setX(rd, val); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xF8207800: // STR Xt, [Xn, Xm, LSL #3]
			if err := m.writeU64(getX(rn)+(getX(rm)<<3), getX(rd)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xB8207800: // STR Wt, [Xn, Xm, LSL #2]
			if err := m.writeU32(getX(rn)+(getX(rm)<<2), uint32(getX(rd))); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x38606800: // LDRB Wt, [Xn, Xm]
			nm, ok := m.(a64EmuNarrowMemIF)
			if !ok {
				return fmt.Errorf("OOB read8 unsupported by emuMem at pc=%d", pc)
			}
			bv, err := nm.readU8(getX(rn) + getX(rm))
			if err != nil {
				return err
			}
			if err := setX(rd, uint64(bv)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x78607800: // LDRH Wt, [Xn, Xm, LSL #1]
			nm, ok := m.(a64EmuNarrowMemIF)
			if !ok {
				return fmt.Errorf("OOB read16 unsupported by emuMem at pc=%d", pc)
			}
			hv, err := nm.readU16(getX(rn) + (getX(rm) << 1))
			if err != nil {
				return err
			}
			if err := setX(rd, uint64(hv)); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xB8607800: // LDR Wt, [Xn, Xm, LSL #2]
			nm, ok := m.(a64EmuNarrowMemIF)
			if !ok {
				return fmt.Errorf("OOB read32 unsupported by emuMem at pc=%d", pc)
			}
			wv, err := nm.readU32(getX(rn) + (getX(rm) << 2))
			if err != nil {
				return err
			}
			if err := setX(rd, uint64(wv)); err != nil {
				return err
			}
		case (w & 0xFFFFFC00) == 0xDAC00C00: // REV Xd, Xn
			if err := setX(rd, bits.ReverseBytes64(getX(rn))); err != nil {
				return err
			}
		case (w & 0xFFFFFC00) == 0x5AC00800: // REV Wd, Wn
			if err := setX(rd, uint64(bits.ReverseBytes32(uint32(getX(rn))))); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0xF8A07800: // PRFM PLDL1KEEP, [Xn, Xm, LSL #3]
			if rd != 0 || !isAllowedARM64GPR(rn) || !isAllowedARM64GPR(rm) {
				return fmt.Errorf("sandbox trap: invalid PRFM at pc=%d (%#08x)", pc, w)
			}
			if _, err := m.readU64(getX(rn) + (getX(rm) << 3)); err != nil {
				return fmt.Errorf("PRFM bounds check failed at pc=%d: %w", pc, err)
			}
		case (w&0xFFE00C00) == 0x3CC00400 || (w&0xFFE00C00) == 0x3C800400: // LDR/STR Qt, [Xn], #imm9
			if err := checkV(rd); err != nil {
				return err
			}
			imm9 := int64(int32((w>>12)&0x1FF)<<23) >> 23
			addr := getX(rn)
			if (w & (1 << 22)) != 0 { // LDR
				lo, err := m.readU64(addr)
				if err != nil {
					return err
				}
				hi, err := m.readU64(addr + 8)
				if err != nil {
					return err
				}
				v[rd][0], v[rd][1] = lo, hi
			} else { // STR
				if err := m.writeU64(addr, v[rd][0]); err != nil {
					return err
				}
				if err := m.writeU64(addr+8, v[rd][1]); err != nil {
					return err
				}
			}
			if err := setX(rn, uint64(int64(addr)+imm9)); err != nil {
				return err
			}
		case (w&0xFFC00000) == 0xAD400000 || (w&0xFFC00000) == 0xAD000000 ||
			(w&0xFFC00000) == 0xACC00000 || (w&0xFFC00000) == 0xAC800000: // LDP/STP Qt1, Qt2, [Xn, #imm7*16] / [Xn], #imm7*16
			rt2 := (w >> 10) & 31
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rt2); err != nil {
				return err
			}
			imm7 := int64(int32((w>>15)&0x7F)<<25>>25) * 16
			isPost := (w & 0x01800000) == 0x00800000
			isLoad := (w & (1 << 22)) != 0
			base := getX(rn)
			addr := base
			if !isPost {
				addr = uint64(int64(base) + imm7)
			}
			if isLoad {
				lo1, err := m.readU64(addr)
				if err != nil {
					return err
				}
				hi1, err := m.readU64(addr + 8)
				if err != nil {
					return err
				}
				lo2, err := m.readU64(addr + 16)
				if err != nil {
					return err
				}
				hi2, err := m.readU64(addr + 24)
				if err != nil {
					return err
				}
				v[rd][0], v[rd][1] = lo1, hi1
				v[rt2][0], v[rt2][1] = lo2, hi2
			} else {
				if err := m.writeU64(addr, v[rd][0]); err != nil {
					return err
				}
				if err := m.writeU64(addr+8, v[rd][1]); err != nil {
					return err
				}
				if err := m.writeU64(addr+16, v[rt2][0]); err != nil {
					return err
				}
				if err := m.writeU64(addr+24, v[rt2][1]); err != nil {
					return err
				}
			}
			if isPost {
				if err := setX(rn, uint64(int64(base)+imm7)); err != nil {
					return err
				}
			}
		case (w & 0xFFE0FC00) == 0xFC606800: // LDR Dd, [Xn, Xm]
			if err := checkV(rd); err != nil {
				return err
			}
			val, err := m.readU64(getX(rn) + getX(rm))
			if err != nil {
				return err
			}
			v[rd][0], v[rd][1] = val, 0
		case (w&0xFFE0FC00) == 0x3CE06800 || (w&0xFFE0FC00) == 0x3CE07800 || (w&0xFFE0FC00) == 0x3CA06800 || (w&0xFFE0FC00) == 0x3CA07800: // indexed LDR/STR Q
			if err := checkV(rd); err != nil {
				return err
			}
			shift := uint(0)
			if (w & (1 << 12)) != 0 {
				shift = 4
			}
			addr := getX(rn) + (getX(rm) << shift)
			if (w & (1 << 22)) != 0 {
				lo, err := m.readU64(addr)
				if err != nil {
					return err
				}
				hi, err := m.readU64(addr + 8)
				if err != nil {
					return err
				}
				v[rd][0], v[rd][1] = lo, hi
			} else {
				if err := m.writeU64(addr, v[rd][0]); err != nil {
					return err
				}
				if err := m.writeU64(addr+8, v[rd][1]); err != nil {
					return err
				}
			}
		case (w & 0xFFC00000) == 0x3DC00000: // LDR Qd, [Xn, #uimm*16]
			if err := checkV(rd); err != nil {
				return err
			}
			off := uint64(((w >> 10) & 0xFFF) << 4)
			addr := getX(rn) + off
			lo, err := m.readU64(addr)
			if err != nil {
				return err
			}
			hi, err := m.readU64(addr + 8)
			if err != nil {
				return err
			}
			v[rd][0], v[rd][1] = lo, hi
		case (w & 0xFFFFFC00) == 0x9E660000: // FMOV Xd, Dn
			if err := checkV(rn); err != nil {
				return err
			}
			if err := setX(rd, v[rn][0]); err != nil {
				return err
			}
		case (w & 0xFFFFFC00) == 0x9E670000: // FMOV Dd, Xn
			if err := checkV(rd); err != nil {
				return err
			}
			v[rd][0] = getX(rn)
		case (w & 0xFFFFFC00) == 0x9E620000: // SCVTF Dd, Xn
			if err := checkV(rd); err != nil {
				return err
			}
			v[rd][0] = math.Float64bits(float64(int64(getX(rn))))
		case (w & 0xFFE0FC00) == 0x1E602800: // FADD D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			v[rd][0] = math.Float64bits(math.Float64frombits(v[rn][0]) + math.Float64frombits(v[rm][0]))
		case (w & 0xFFE0FC00) == 0x1E603800: // FSUB D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			v[rd][0] = math.Float64bits(math.Float64frombits(v[rn][0]) - math.Float64frombits(v[rm][0]))
		case (w & 0xFFE0FC00) == 0x1E600800: // FMUL D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			v[rd][0] = math.Float64bits(math.Float64frombits(v[rn][0]) * math.Float64frombits(v[rm][0]))
		case (w & 0xFFE0FC00) == 0x1E601800: // FDIV D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			v[rd][0] = math.Float64bits(math.Float64frombits(v[rn][0]) / math.Float64frombits(v[rm][0]))
		case (w & 0xFFFFFC00) == 0x1E614000: // FNEG D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			v[rd][0] = v[rn][0] ^ (uint64(1) << 63)
		case (w & 0xFFFFFC00) == 0x1E60C000: // FABS D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			v[rd][0] = v[rn][0] &^ (uint64(1) << 63)
		case (w & 0xFFFFFC00) == 0x1E61C000: // FSQRT D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			v[rd][0] = math.Float64bits(math.Sqrt(math.Float64frombits(v[rn][0])))
		case (w & 0xFFFFFC00) == 0x9E780000: // FCVTZS Xd, Dn
			if err := checkV(rn); err != nil {
				return err
			}
			x[rd] = uint64(F64ToI64Trunc(math.Float64frombits(v[rn][0])))
		case (w & 0xFFE0FC1F) == 0x1E602000: // FCMP Dn, Dm
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			a, b := math.Float64frombits(v[rn][0]), math.Float64frombits(v[rm][0])
			switch {
			case math.IsNaN(a) || math.IsNaN(b):
				fl = a64Flags{n: false, z: false, c: true, v: true}
			case a == b:
				fl = a64Flags{n: false, z: true, c: true, v: false}
			case a < b:
				fl = a64Flags{n: true, z: false, c: false, v: false}
			default:
				fl = a64Flags{n: false, z: false, c: true, v: false}
			}
		case (w & 0xFFE0FC00) == 0x4E60D400: // FADD.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				v[rd][l] = math.Float64bits(math.Float64frombits(v[rn][l]) + math.Float64frombits(v[rm][l]))
			}
		case (w & 0xFFE0FC00) == 0x4EE0D400: // FSUB.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				v[rd][l] = math.Float64bits(math.Float64frombits(v[rn][l]) - math.Float64frombits(v[rm][l]))
			}
		case (w & 0xFFE0FC00) == 0x6E60DC00: // FMUL.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				v[rd][l] = math.Float64bits(math.Float64frombits(v[rn][l]) * math.Float64frombits(v[rm][l]))
			}
		case (w & 0xFFE0FC00) == 0x6E60FC00: // FDIV.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				v[rd][l] = math.Float64bits(math.Float64frombits(v[rn][l]) / math.Float64frombits(v[rm][l]))
			}
		case (w & 0xFFC00000) == 0x3D800000: // STR Qd, [Xn, #uimm*16]
			if err := checkV(rd); err != nil {
				return err
			}
			off := uint64((w>>10)&0xFFF) << 4
			addr := getX(rn) + off
			if err := m.writeU64(addr, v[rd][0]); err != nil {
				return err
			}
			if err := m.writeU64(addr+8, v[rd][1]); err != nil {
				return err
			}
		case (w & 0xFFFFFC00) == 0x6EE1F800: // FSQRT.2D
			if err := checkV(rd | 0); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			for l := range 2 {
				v[rd][l] = math.Float64bits(math.Sqrt(math.Float64frombits(v[rn][l])))
			}
		case (w & 0xFFFFFC00) == 0x4E61D800: // SCVTF.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			for l := range 2 {
				v[rd][l] = math.Float64bits(float64(int64(v[rn][l])))
			}
		case (w & 0xFFFFFC00) == 0x6EE0F800: // FNEG.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			for l := range 2 {
				v[rd][l] = v[rn][l] ^ (uint64(1) << 63)
			}
		case (w & 0xFFFFFC00) == 0x4EE0F800: // FABS.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			for l := range 2 {
				v[rd][l] = v[rn][l] &^ (uint64(1) << 63)
			}
		case (w & 0xFFE0FC00) == 0x4E60E400: // FCMEQ.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				if math.Float64frombits(v[rn][l]) == math.Float64frombits(v[rm][l]) {
					v[rd][l] = ^uint64(0)
				} else {
					v[rd][l] = 0
				}
			}
		case (w & 0xFFE0FC00) == 0x6EE0E400: // FCMGT.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				if math.Float64frombits(v[rn][l]) > math.Float64frombits(v[rm][l]) {
					v[rd][l] = ^uint64(0)
				} else {
					v[rd][l] = 0
				}
			}
		case (w & 0xFFE0FC00) == 0x6E60E400: // FCMGE.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				if math.Float64frombits(v[rn][l]) >= math.Float64frombits(v[rm][l]) {
					v[rd][l] = ^uint64(0)
				} else {
					v[rd][l] = 0
				}
			}
		case (w & 0xFFE0FC00) == 0x4EE08400: // ADD.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			v[rd][0] = v[rn][0] + v[rm][0]
			v[rd][1] = v[rn][1] + v[rm][1]
		case (w & 0xFFE0FC00) == 0x6EE08400: // SUB.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			v[rd][0] = v[rn][0] - v[rm][0]
			v[rd][1] = v[rn][1] - v[rm][1]
		case (w & 0xFFE0FC00) == 0x6EE08C00: // CMEQ.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				if v[rn][l] == v[rm][l] {
					v[rd][l] = ^uint64(0)
				} else {
					v[rd][l] = 0
				}
			}
		case (w & 0xFFE0FC00) == 0x4EE08C00: // CMTST.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				if (v[rn][l] & v[rm][l]) != 0 {
					v[rd][l] = ^uint64(0)
				} else {
					v[rd][l] = 0
				}
			}
		case (w & 0xFFE0FC00) == 0x4EE03400: // CMGT.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				if int64(v[rn][l]) > int64(v[rm][l]) {
					v[rd][l] = ^uint64(0)
				} else {
					v[rd][l] = 0
				}
			}
		case (w & 0xFFE0FC00) == 0x4EE03C00: // CMGE.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				if int64(v[rn][l]) >= int64(v[rm][l]) {
					v[rd][l] = ^uint64(0)
				} else {
					v[rd][l] = 0
				}
			}
		case (w & 0xFFE0FC00) == 0x6EE03C00: // CMHS.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				if v[rn][l] >= v[rm][l] {
					v[rd][l] = ^uint64(0)
				} else {
					v[rd][l] = 0
				}
			}
		case (w & 0xFFFFFC00) == 0x6E205800: // NOT.16B
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			v[rd][0] = ^v[rn][0]
			v[rd][1] = ^v[rn][1]
		case (w & 0xFFFFFC00) == 0x6EE0B800: // NEG.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			v[rd][0] = uint64(-int64(v[rn][0]))
			v[rd][1] = uint64(-int64(v[rn][1]))
		case (w & 0xFFFFFC00) == 0x4EE0B800: // ABS.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			for l := range 2 {
				sv := int64(v[rn][l])
				if sv < 0 {
					sv = -sv
				}
				v[rd][l] = uint64(sv)
			}
		case (w & 0xFFE0FC00) == 0x4E201C00: // AND.16B
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			v[rd][0] = v[rn][0] & v[rm][0]
			v[rd][1] = v[rn][1] & v[rm][1]
		case (w & 0xFFE0FC00) == 0x4E601C00: // BIC.16B
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			v[rd][0] = v[rn][0] &^ v[rm][0]
			v[rd][1] = v[rn][1] &^ v[rm][1]
		case (w & 0xFFC0FC00) == 0x4F405400: // SHL.2D #imm
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			sh := (w >> 16) & 63
			if sh == 0 {
				return fmt.Errorf("sandbox trap: SHL.2D shift==0 at pc=%d", pc)
			}
			v[rd][0] = v[rn][0] << sh
			v[rd][1] = v[rn][1] << sh
		case (w & 0xFFC0FC00) == 0x4F400400: // SSHR.2D #imm
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			immb := (w >> 16) & 63
			if immb == 0 {
				return fmt.Errorf("sandbox trap: SSHR.2D invalid immb==0 at pc=%d", pc)
			}
			sh := 64 - immb
			v[rd][0] = uint64(int64(v[rn][0]) >> sh)
			v[rd][1] = uint64(int64(v[rn][1]) >> sh)
		case (w & 0xFFC0FC00) == 0x6F400400: // USHR.2D #imm
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			immb := (w >> 16) & 63
			if immb == 0 {
				return fmt.Errorf("sandbox trap: USHR.2D invalid immb==0 at pc=%d", pc)
			}
			sh := 64 - immb
			v[rd][0] = v[rn][0] >> sh
			v[rd][1] = v[rn][1] >> sh
		case (w & 0xFFE0FC00) == 0x6EE04400: // USHL.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				sh := int8(v[rm][l])
				switch {
				case sh >= 64 || sh <= -64:
					v[rd][l] = 0
				case sh >= 0:
					v[rd][l] = v[rn][l] << uint(sh)
				default:
					v[rd][l] = v[rn][l] >> uint(-sh)
				}
			}
		case (w & 0xFFE0FC00) == 0x6EE03400: // CMHI.2D
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			for l := range 2 {
				if v[rn][l] > v[rm][l] {
					v[rd][l] = ^uint64(0)
				} else {
					v[rd][l] = 0
				}
			}
		case (w & 0xFFE0FC00) == 0x4E801800: // UZP1.4S
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			s0, s1 := uint64(uint32(v[rn][0])), uint64(uint32(v[rn][1]))
			s2, s3 := uint64(uint32(v[rm][0])), uint64(uint32(v[rm][1]))
			v[rd][0] = s0 | (s1 << 32)
			v[rd][1] = s2 | (s3 << 32)
		case (w & 0xFFE0FC00) == 0x4E805800: // UZP2.4S
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			s0, s1 := uint64(uint32(v[rn][0]>>32)), uint64(uint32(v[rn][1]>>32))
			s2, s3 := uint64(uint32(v[rm][0]>>32)), uint64(uint32(v[rm][1]>>32))
			v[rd][0] = s0 | (s1 << 32)
			v[rd][1] = s2 | (s3 << 32)
		case (w & 0xFFE0FC00) == 0x2EA0C000: // UMULL.2D Vd, Vn.2S, Vm.2S
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			a0, a1 := uint64(uint32(v[rn][0])), uint64(uint32(v[rn][0]>>32))
			b0, b1 := uint64(uint32(v[rm][0])), uint64(uint32(v[rm][0]>>32))
			v[rd][0] = a0 * b0
			v[rd][1] = a1 * b1
		case (w & 0xFFE0FC00) == 0x0EA0C000: // SMULL.2D Vd, Vn.2S, Vm.2S
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			a0, a1 := int64(int32(v[rn][0])), int64(int32(v[rn][0]>>32))
			b0, b1 := int64(int32(v[rm][0])), int64(int32(v[rm][0]>>32))
			v[rd][0] = uint64(a0 * b0)
			v[rd][1] = uint64(a1 * b1)
		case (w & 0xFFE0FC00) == 0x2EA08000: // UMLAL.2D Vd, Vn.2S, Vm.2S
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			a0, a1 := uint64(uint32(v[rn][0])), uint64(uint32(v[rn][0]>>32))
			b0, b1 := uint64(uint32(v[rm][0])), uint64(uint32(v[rm][0]>>32))
			v[rd][0] += a0 * b0
			v[rd][1] += a1 * b1
		case (w & 0xFFE0FC00) == 0x4E60CC00: // FMLA.2D
			for l := range 2 {
				va := math.Float64frombits(v[rn][l])
				vb := math.Float64frombits(v[rm][l])
				vc := math.Float64frombits(v[rd][l])
				v[rd][l] = math.Float64bits(math.FMA(va, vb, vc))
			}
		case (w & 0xFFE0FC00) == 0x4EE0CC00: // FMLS.2D
			for l := range 2 {
				va := math.Float64frombits(v[rn][l])
				vb := math.Float64frombits(v[rm][l])
				vc := math.Float64frombits(v[rd][l])
				v[rd][l] = math.Float64bits(math.FMA(-va, vb, vc))
			}
		case (w & 0xFFE0FC00) == 0x0EA0C000: // SMULL.2D Vd, Vn.2S, Vm.2S
			a0, a1 := int64(int32(v[rn][0])), int64(int32(v[rn][0]>>32))
			b0, b1 := int64(int32(v[rm][0])), int64(int32(v[rm][0]>>32))
			v[rd][0] = uint64(a0 * b0)
			v[rd][1] = uint64(a1 * b1)
		case (w & 0xFFE0FC00) == 0x4E000000: // TBL Vd.16B, {Vn.16B}, Vm.16B
			var tbl [16]byte
			binary.LittleEndian.PutUint64(tbl[0:8], v[rn][0])
			binary.LittleEndian.PutUint64(tbl[8:16], v[rn][1])
			var idx, out [16]byte
			binary.LittleEndian.PutUint64(idx[0:8], v[rm][0])
			binary.LittleEndian.PutUint64(idx[8:16], v[rm][1])
			for i := range 16 {
				if idx[i] < 16 {
					out[i] = tbl[idx[i]]
				}
			}
			v[rd][0] = binary.LittleEndian.Uint64(out[0:8])
			v[rd][1] = binary.LittleEndian.Uint64(out[8:16])
		case (w & 0xFFE0FC00) == 0x4EA08400: // ADD.4S
			for l := range 4 {
				sh := uint((l & 1) * 32)
				wi := l >> 1
				sum := uint32(v[rn][wi]>>sh) + uint32(v[rm][wi]>>sh)
				v[rd][wi] = (v[rd][wi] &^ (uint64(0xFFFFFFFF) << sh)) | (uint64(sum) << sh)
			}
		case (w & 0xFFE0FC00) == 0x6EA08400: // SUB.4S
			for l := range 4 {
				sh := uint((l & 1) * 32)
				wi := l >> 1
				diff := uint32(v[rn][wi]>>sh) - uint32(v[rm][wi]>>sh)
				v[rd][wi] = (v[rd][wi] &^ (uint64(0xFFFFFFFF) << sh)) | (uint64(diff) << sh)
			}
		case (w & 0xFFE0FC00) == 0x4EA09C00: // MUL.4S
			for l := range 4 {
				sh := uint((l & 1) * 32)
				wi := l >> 1
				prod := uint32(v[rn][wi]>>sh) * uint32(v[rm][wi]>>sh)
				v[rd][wi] = (v[rd][wi] &^ (uint64(0xFFFFFFFF) << sh)) | (uint64(prod) << sh)
			}
		case (w & 0xFFE0FC00) == 0x6EA08C00: // CMEQ.4S
			for l := range 4 {
				sh := uint((l & 1) * 32)
				wi := l >> 1
				var m uint64
				if uint32(v[rn][wi]>>sh) == uint32(v[rm][wi]>>sh) {
					m = 0xFFFFFFFF
				}
				v[rd][wi] = (v[rd][wi] &^ (uint64(0xFFFFFFFF) << sh)) | (m << sh)
			}
		case (w & 0xFFE0FC00) == 0x4EA03400: // CMGT.4S
			for l := range 4 {
				sh := uint((l & 1) * 32)
				wi := l >> 1
				var m uint64
				if int32(v[rn][wi]>>sh) > int32(v[rm][wi]>>sh) {
					m = 0xFFFFFFFF
				}
				v[rd][wi] = (v[rd][wi] &^ (uint64(0xFFFFFFFF) << sh)) | (m << sh)
			}
		case (w & 0xFFE0FC00) == 0x4EA03C00: // CMGE.4S
			for l := range 4 {
				sh := uint((l & 1) * 32)
				wi := l >> 1
				var m uint64
				if int32(v[rn][wi]>>sh) >= int32(v[rm][wi]>>sh) {
					m = 0xFFFFFFFF
				}
				v[rd][wi] = (v[rd][wi] &^ (uint64(0xFFFFFFFF) << sh)) | (m << sh)
			}
		case (w & 0xFFE0FC00) == 0x6EA03C00: // CMHS.4S
			for l := range 4 {
				sh := uint((l & 1) * 32)
				wi := l >> 1
				var m uint64
				if uint32(v[rn][wi]>>sh) >= uint32(v[rm][wi]>>sh) {
					m = 0xFFFFFFFF
				}
				v[rd][wi] = (v[rd][wi] &^ (uint64(0xFFFFFFFF) << sh)) | (m << sh)
			}
		case (w & 0xFFE0FC00) == 0x6EA03400: // CMHI.4S
			for l := range 4 {
				sh := uint((l & 1) * 32)
				wi := l >> 1
				var m uint64
				if uint32(v[rn][wi]>>sh) > uint32(v[rm][wi]>>sh) {
					m = 0xFFFFFFFF
				}
				v[rd][wi] = (v[rd][wi] &^ (uint64(0xFFFFFFFF) << sh)) | (m << sh)
			}
		case (w & 0xFFE0FC00) == 0x4EA08C00: // CMTST.4S
			for l := range 4 {
				sh := uint((l & 1) * 32)
				wi := l >> 1
				var m uint64
				if (uint32(v[rn][wi]>>sh) & uint32(v[rm][wi]>>sh)) != 0 {
					m = 0xFFFFFFFF
				}
				v[rd][wi] = (v[rd][wi] &^ (uint64(0xFFFFFFFF) << sh)) | (m << sh)
			}
		case (w & 0xFFE0FC00) == 0x6EA0A400: // UMAXP.4S
			a0, a1 := uint32(v[rn][0]), uint32(v[rn][0]>>32)
			a2, a3 := uint32(v[rn][1]), uint32(v[rn][1]>>32)
			b0, b1 := uint32(v[rm][0]), uint32(v[rm][0]>>32)
			b2, b3 := uint32(v[rm][1]), uint32(v[rm][1]>>32)
			v[rd][0] = uint64(max(a0, a1)) | (uint64(max(a2, a3)) << 32)
			v[rd][1] = uint64(max(b0, b1)) | (uint64(max(b2, b3)) << 32)
		case (w & 0xFFFFFC00) == 0x4EB1B800: // ADDV.4S
			sum := uint32(v[rn][0]) + uint32(v[rn][0]>>32) + uint32(v[rn][1]) + uint32(v[rn][1]>>32)
			v[rd][0], v[rd][1] = uint64(sum), 0
		case (w & 0xFFFFFC00) == 0x4E71B800: // ADDV.8H
			var sum uint16
			for i := range 4 {
				sum += uint16(v[rn][0]>>(i*16)) + uint16(v[rn][1]>>(i*16))
			}
			v[rd][0], v[rd][1] = uint64(sum), 0
		case (w & 0xFFFFFC00) == 0x6EB0A800: // UMAXV.4S
			mx := max(max(uint32(v[rn][0]), uint32(v[rn][0]>>32)), max(uint32(v[rn][1]), uint32(v[rn][1]>>32)))
			v[rd][0], v[rd][1] = uint64(mx), 0
		case (w & 0xFFFFFC00) == 0x4EA02800: // SADDLP.2D
			v[rd][0] = uint64(int64(int32(v[rn][0])) + int64(int32(v[rn][0]>>32)))
			v[rd][1] = uint64(int64(int32(v[rn][1])) + int64(int32(v[rn][1]>>32)))
		case (w & 0xFFFFFC00) == 0x6EA02800: // UADDLP.2D
			v[rd][0] = uint64(uint32(v[rn][0])) + uint64(uint32(v[rn][0]>>32))
			v[rd][1] = uint64(uint32(v[rn][1])) + uint64(uint32(v[rn][1]>>32))
		case (w & 0xFFFFFC00) == 0x4EA06800: // SADALP.2D
			v[rd][0] += uint64(int64(int32(v[rn][0])) + int64(int32(v[rn][0]>>32)))
			v[rd][1] += uint64(int64(int32(v[rn][1])) + int64(int32(v[rn][1]>>32)))
		case (w & 0xFFFFFC00) == 0x6EA06800: // UADALP.2D
			v[rd][0] += uint64(uint32(v[rn][0])) + uint64(uint32(v[rn][0]>>32))
			v[rd][1] += uint64(uint32(v[rn][1])) + uint64(uint32(v[rn][1]>>32))
		case (w & 0xFFFFFC00) == 0x0EA12800: // XTN.2S
			v[rd][0] = uint64(uint32(v[rn][0])) | (uint64(uint32(v[rn][1])) << 32)
			v[rd][1] = 0
		case (w & 0xFFFFFC00) == 0x2F08A400: // USHLL.8H #0
			src := v[rn][0]
			var lo, hi uint64
			for k := range 4 {
				lo |= uint64(uint8(src>>uint(k*8))) << uint(k*16)
				hi |= uint64(uint8(src>>uint((k+4)*8))) << uint(k*16)
			}
			v[rd][0], v[rd][1] = lo, hi
		case (w & 0xFFFFFC00) == 0x2F10A400: // USHLL.4S #0
			src := v[rn][0]
			v[rd][0] = uint64(uint16(src)) | (uint64(uint16(src>>16)) << 32)
			v[rd][1] = uint64(uint16(src>>32)) | (uint64(uint16(src>>48)) << 32)
		case (w & 0xFFFFFC00) == 0x6F10A400: // USHLL2.4S #0
			src := v[rn][1]
			v[rd][0] = uint64(uint16(src)) | (uint64(uint16(src>>16)) << 32)
			v[rd][1] = uint64(uint16(src>>32)) | (uint64(uint16(src>>48)) << 32)
		case (w & 0xFFFFFC00) == 0x0F10A400: // SSHLL.4S #0
			src := v[rn][0]
			v[rd][0] = uint64(uint32(int32(int16(src)))) | (uint64(uint32(int32(int16(src>>16)))) << 32)
			v[rd][1] = uint64(uint32(int32(int16(src>>32)))) | (uint64(uint32(int32(int16(src>>48)))) << 32)
		case (w & 0xFFE0FC00) == 0x4EA06C00: // SMIN.4S
			for half := range 2 {
				a0, a1 := int32(v[rn][half]), int32(v[rn][half]>>32)
				b0, b1 := int32(v[rm][half]), int32(v[rm][half]>>32)
				v[rd][half] = uint64(uint32(min(a0, b0))) | (uint64(uint32(min(a1, b1))) << 32)
			}
		case (w & 0xFFE0FC00) == 0x4EA06400: // SMAX.4S
			for half := range 2 {
				a0, a1 := int32(v[rn][half]), int32(v[rn][half]>>32)
				b0, b1 := int32(v[rm][half]), int32(v[rm][half]>>32)
				v[rd][half] = uint64(uint32(max(a0, b0))) | (uint64(uint32(max(a1, b1))) << 32)
			}
		case (w & 0xFFFFFC00) == 0x5E080400: // DUP Dd, Vn.D[0]
			v[rd][0], v[rd][1] = v[rn][0], 0
		case (w & 0xFFFFFC00) == 0x5E180400: // DUP Dd, Vn.D[1]
			v[rd][0], v[rd][1] = v[rn][1], 0
		case (w & 0xFFFFFC00) == 0x4E040C00: // DUP Vd.4S, Wn
			u := uint64(uint32(getX(rn)))
			v[rd][0] = u | (u << 32)
			v[rd][1] = u | (u << 32)
		case (w & 0xFFE7FC00) == 0x0E043C00: // UMOV Wd, Vn.S[idx]
			idx := (w >> 19) & 3
			sh := uint((idx & 1) * 32)
			if err := setX(rd, uint64(uint32(v[rn][idx>>1]>>sh))); err != nil {
				return err
			}
		case (w & 0xFFE0FC00) == 0x4F205400: // SHL.4S #imm
			sh := uint((w >> 16) & 31)
			for l := range 4 {
				off := uint((l & 1) * 32)
				wi := l >> 1
				res := uint32(v[rn][wi]>>off) << sh
				v[rd][wi] = (v[rd][wi] &^ (uint64(0xFFFFFFFF) << off)) | (uint64(res) << off)
			}
		case (w & 0xFFE0FC00) == 0x4F200400: // SSHR.4S #imm
			sh := uint(32 - ((w >> 16) & 31))
			for l := range 4 {
				off := uint((l & 1) * 32)
				wi := l >> 1
				res := uint32(int32(v[rn][wi]>>off) >> sh)
				v[rd][wi] = (v[rd][wi] &^ (uint64(0xFFFFFFFF) << off)) | (uint64(res) << off)
			}
		case (w & 0xFFE0FC00) == 0x6F200400: // USHR.4S #imm
			sh := uint(32 - ((w >> 16) & 31))
			for l := range 4 {
				off := uint((l & 1) * 32)
				wi := l >> 1
				res := uint32(v[rn][wi]>>off) >> sh
				v[rd][wi] = (v[rd][wi] &^ (uint64(0xFFFFFFFF) << off)) | (uint64(res) << off)
			}
		case (w & 0x7E000000) == 0x36000000: // TBZ / TBNZ
			bit := ((w >> 31) << 5) | ((w >> 19) & 31)
			isNZ := (w & (1 << 24)) != 0
			imm := int32(w<<13) >> 18
			set := ((getX(rd) >> bit) & 1) != 0
			if set == isNZ {
				pc += int(imm)
				continue
			}
		case (w & 0xFFE0FC00) == 0x4EA01C00: // ORR.16B
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			v[rd][0] = v[rn][0] | v[rm][0]
			v[rd][1] = v[rn][1] | v[rm][1]
		case (w & 0xFFE0FC00) == 0x6E201C00: // EOR.16B
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			v[rd][0] = v[rn][0] ^ v[rm][0]
			v[rd][1] = v[rn][1] ^ v[rm][1]
		case (w & 0xFFE0FC00) == 0x6E601C00: // BSL.16B
			if err := checkV(rd); err != nil {
				return err
			}
			if err := checkV(rn); err != nil {
				return err
			}
			if err := checkV(rm); err != nil {
				return err
			}
			v[rd][0] = (v[rd][0] & v[rn][0]) | (^v[rd][0] & v[rm][0])
			v[rd][1] = (v[rd][1] & v[rn][1]) | (^v[rd][1] & v[rm][1])
		case (w & 0xFFFFFC00) == 0x4E080C00: // DUP Vd.2D, Xn
			if err := checkV(rd); err != nil {
				return err
			}
			val := getX(rn)
			v[rd][0], v[rd][1] = val, val
		case (w & 0xFFFFFC00) == 0x4E083C00: // UMOV Xd, Vn.D[0]
			if err := checkV(rn); err != nil {
				return err
			}
			if err := setX(rd, v[rn][0]); err != nil {
				return err
			}
		case (w & 0xFFFFFC00) == 0x4E183C00: // UMOV Xd, Vn.D[1]
			if err := checkV(rn); err != nil {
				return err
			}
			if err := setX(rd, v[rn][1]); err != nil {
				return err
			}
		case (w & 0xFC000000) == 0x14000000: // B
			imm := int32(w<<6) >> 6
			pc += int(imm)
			continue
		case (w & 0xFF000010) == 0x54000000: // B.cond
			imm := int32(w<<8) >> 13
			if fl.eval(w & 15) {
				pc += int(imm)
				continue
			}
		case (w & 0xFF000000) == 0xB4000000: // CBZ
			imm := int32(w<<8) >> 13
			if getX(rd) == 0 {
				pc += int(imm)
				continue
			}
		case (w & 0xFF000000) == 0xB5000000: // CBNZ
			imm := int32(w<<8) >> 13
			if getX(rd) != 0 {
				pc += int(imm)
				continue
			}
		default:
			return fmt.Errorf("arm64 unsupported instruction %#08x at pc=%d", w, pc)
		}
		pc++
	}
}

func TestARM64EmulatorSmoke(t *testing.T) {
	cols := [MaxCols][]int64{}
	cols[0] = []int64{math.MinInt64, -1, 0, 1, 7, 10, 42, math.MaxInt64, 99}
	p := &Program{
		NumCols:    1,
		Nodes:      []Node{{Op: OpColRef, Col: 0}, {Op: OpConstI64, Imm: 5}, {Op: OpGt, A: 0, B: 1}},
		FilterNode: 2,
		ValueNode:  0,
		Sink:       SinkSumI64,
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatal(err)
	}
	wScalar, _, err := vp.EmitARM64()
	if err != nil {
		t.Fatal(err)
	}
	wNoNull, _, err := vp.EmitARM64NoNull()
	if err != nil {
		t.Fatal(err)
	}
	wNeon, _, err := vp.EmitARM64NEON()
	if err != nil {
		t.Fatal(err)
	}
	in := EvalInput{RowCount: len(cols[0]), Cols: cols}
	var want EvalResult
	if err := EvalInterpreted(p, &in, &want); err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name string
		w    []uint32
	}{{"scalar", wScalar}, {"nonull", wNoNull}, {"neon", wNeon}} {
		var got EvalResult
		mem := newEmuMem(p, &in, &got)
		if err := runARM64Emu(tc.w, mem); err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		mem.syncResult(&got)
		if got != want {
			t.Fatalf("%s: got %+v want %+v", tc.name, got, want)
		}
	}
}
