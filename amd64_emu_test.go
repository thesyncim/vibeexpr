package exprjit

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
	"math/rand/v2"
	"slices"
	"testing"
)

// Pure-Go deterministic x86-64 subset CPU emulator used to verify EVERY byte
// emitted by EmitAMD64 and EmitAMD64NoNull on any host architecture (including
// darwin/arm64), enforcing register-sandbox and memory-bounds invariants.
const (
	emuArgsBase        uint64 = 0x1000_0000
	emuSpillBase       uint64 = 0x2000_0000
	emuOutBase         uint64 = 0x3000_0000
	emuGSumBase        uint64 = 0x4000_0000
	emuGCntBase        uint64 = 0x5000_0000
	emuGMinBase        uint64 = 0x5100_0000
	emuGMaxBase        uint64 = 0x5200_0000
	emuColsBase        uint64 = 0x6000_0000
	emuNullBase        uint64 = 0x7000_0000
	emuBitsetBase      uint64 = 0x7800_0000
	emuF64ColsBase     uint64 = 0x8000_0000
	emuHashKeysBase    uint64 = 0x9000_0000
	emuHashSumsBase    uint64 = 0x9100_0000
	emuHashCntsBase    uint64 = 0x9200_0000
	emuOutI64Base      uint64 = 0x9300_0000
	emuOutF64Base      uint64 = 0x9400_0000
	emuOutNullsBase    uint64 = 0x9500_0000
	emuOutBitmaskBase  uint64 = 0x9600_0000
	emuHashMinsBase    uint64 = 0x9700_0000
	emuHashMaxsBase    uint64 = 0x9800_0000
	emuHashTouchedBase uint64 = 0x9900_0000
	emuMultiAggBase    uint64 = 0x9A00_0000
	emuHashKeys2Base   uint64 = 0x9C00_0000
	emuHashAggValsBase uint64 = 0xA000_0000
	emuHashAggCntsBase uint64 = 0xB000_0000
	emuCompColsBase    uint64 = 0xC000_0000
	emuProbeKeysBase   uint64 = 0xD000_0000
	emuProbeValsBase   uint64 = 0xD100_0000
	emuProbeOccBase    uint64 = 0xD200_0000
	emuProbeSKeysBase  uint64 = 0xE000_0000
	emuProbeSValsBase  uint64 = 0xE400_0000
	emuProbeSOccBase   uint64 = 0xE800_0000
	emuBloomBase       uint64 = 0xEC00_0000
	emuALPExcBMBase    uint64 = 0xF000_0000
	emuALPExcValBase   uint64 = 0x1_0000_0000
	emuSVColsBase      uint64 = 0x2_0000_0000
	emuSVArenaBase     uint64 = 0x2_1000_0000
	emuSVNullsBase     uint64 = 0x2_2000_0000
	emuSVTargetBase    uint64 = 0x2_3000_0000
	emuHashAggArgBase  uint64 = 0x2_4000_0000
	emuSPKeysBase      uint64 = 0x2_5000_0000
	emuSPArenaBase     uint64 = 0x2_6000_0000
	emuSPOccBase       uint64 = 0x2_7000_0000
	emuCompressLUTBase uint64 = 0x2_8000_0000
	emuStride          uint64 = 0x0010_0000 // 1 MiB per column slot
)

type emuMem struct {
	args     [batchArgsSize]byte
	spill    [MaxOps + spillScratchSlots]int64
	aggSlots [MaxAggs]multiAggSlot
	in       *EvalInput
	p        *Program
}

func (m *emuMem) readU64(addr uint64) (uint64, error) {
	switch {
	case addr >= emuArgsBase && addr+8 <= emuArgsBase+batchArgsSize:
		return binary.LittleEndian.Uint64(m.args[addr-emuArgsBase:]), nil
	case addr >= emuSpillBase && addr+8 <= emuSpillBase+(MaxOps+spillScratchSlots)*8:
		return uint64(m.spill[(addr-emuSpillBase)/8]), nil
	case addr >= emuGSumBase && addr < emuGSumBase+uint64(len(m.in.GroupSums))*8:
		return uint64(m.in.GroupSums[(addr-emuGSumBase)/8]), nil
	case addr >= emuGCntBase && addr < emuGCntBase+uint64(len(m.in.GroupCounts))*8:
		return m.in.GroupCounts[(addr-emuGCntBase)/8], nil
	case addr >= emuGMinBase && addr < emuGMinBase+uint64(len(m.in.GroupMins))*8:
		return uint64(m.in.GroupMins[(addr-emuGMinBase)/8]), nil
	case addr >= emuGMaxBase && addr < emuGMaxBase+uint64(len(m.in.GroupMaxs))*8:
		return uint64(m.in.GroupMaxs[(addr-emuGMaxBase)/8]), nil
	case addr >= emuColsBase && addr < emuColsBase+MaxCols*emuStride:
		c := (addr - emuColsBase) / emuStride
		off := (addr - emuColsBase) % emuStride
		if int(c) >= m.p.NumCols || off%8 != 0 || int(off/8) >= len(m.in.Cols[c]) {
			return 0, fmt.Errorf("OOB col read c=%d off=%d", c, off)
		}
		return uint64(m.in.Cols[c][off/8]), nil
	case addr >= emuNullBase && addr < emuNullBase+MaxCols*emuStride:
		c := (addr - emuNullBase) / emuStride
		off := (addr - emuNullBase) % emuStride
		if int(c) >= m.p.NumCols || off%8 != 0 || int(off/8) >= len(m.in.ColNulls[c]) {
			return 0, fmt.Errorf("OOB null read c=%d off=%d", c, off)
		}
		return m.in.ColNulls[c][off/8], nil
	case addr >= emuBitsetBase && addr < emuBitsetBase+uint64(len(m.in.Bitset))*8:
		off := addr - emuBitsetBase
		if off%8 != 0 {
			return 0, fmt.Errorf("unaligned bitset read off=%d", off)
		}
		return m.in.Bitset[off/8], nil
	case addr >= emuF64ColsBase && addr < emuF64ColsBase+MaxCols*emuStride:
		c := (addr - emuF64ColsBase) / emuStride
		off := (addr - emuF64ColsBase) % emuStride
		if int(c) >= m.p.NumCols || off%8 != 0 || int(off/8) >= len(m.in.F64Cols[c]) {
			return 0, fmt.Errorf("OOB f64 col read c=%d off=%d", c, off)
		}
		return math.Float64bits(m.in.F64Cols[c][off/8]), nil
	case addr >= emuHashKeysBase && addr < emuHashKeysBase+uint64(len(m.in.HashKeys))*8:
		return uint64(m.in.HashKeys[(addr-emuHashKeysBase)/8]), nil
	case addr >= emuHashKeys2Base && addr < emuHashKeys2Base+uint64(len(m.in.HashKeys2))*8:
		return uint64(m.in.HashKeys2[(addr-emuHashKeys2Base)/8]), nil
	case addr >= emuHashSumsBase && addr < emuHashSumsBase+uint64(len(m.in.HashSums))*8:
		return uint64(m.in.HashSums[(addr-emuHashSumsBase)/8]), nil
	case addr >= emuHashCntsBase && addr < emuHashCntsBase+uint64(len(m.in.HashCounts))*8:
		return m.in.HashCounts[(addr-emuHashCntsBase)/8], nil
	case addr >= emuHashMinsBase && addr < emuHashMinsBase+uint64(len(m.in.HashMins))*8:
		return uint64(m.in.HashMins[(addr-emuHashMinsBase)/8]), nil
	case addr >= emuHashMaxsBase && addr < emuHashMaxsBase+uint64(len(m.in.HashMaxs))*8:
		return uint64(m.in.HashMaxs[(addr-emuHashMaxsBase)/8]), nil
	case addr >= emuMultiAggBase && addr+8 <= emuMultiAggBase+MaxAggs*16:
		off := addr - emuMultiAggBase
		sl := m.aggSlots[off/16]
		if (off % 16) == 0 {
			return sl.Val, nil
		}
		return sl.Count, nil
	case addr >= emuOutI64Base && addr < emuOutI64Base+uint64(len(m.in.OutI64))*8:
		return uint64(m.in.OutI64[(addr-emuOutI64Base)/8]), nil
	case addr >= emuOutF64Base && addr < emuOutF64Base+uint64(len(m.in.OutF64))*8:
		return math.Float64bits(m.in.OutF64[(addr-emuOutF64Base)/8]), nil
	case addr >= emuOutNullsBase && addr < emuOutNullsBase+uint64(len(m.in.OutNulls))*8:
		return m.in.OutNulls[(addr-emuOutNullsBase)/8], nil
	case addr >= emuOutBitmaskBase && addr < emuOutBitmaskBase+uint64(len(m.in.OutBitmask))*8:
		return m.in.OutBitmask[(addr-emuOutBitmaskBase)/8], nil
	case addr >= emuHashAggValsBase && addr < emuHashAggValsBase+MaxAggs*emuStride:
		ai := (addr - emuHashAggValsBase) / emuStride
		off := (addr - emuHashAggValsBase) % emuStride
		if off%8 != 0 || int(off/8) >= len(m.in.HashAggVals[ai]) {
			return 0, fmt.Errorf("OOB hashAggVals read ai=%d off=%d", ai, off)
		}
		return uint64(m.in.HashAggVals[ai][off/8]), nil
	case addr >= emuHashAggCntsBase && addr < emuHashAggCntsBase+MaxAggs*emuStride:
		ai := (addr - emuHashAggCntsBase) / emuStride
		off := (addr - emuHashAggCntsBase) % emuStride
		if off%8 != 0 || int(off/8) >= len(m.in.HashAggCounts[ai]) {
			return 0, fmt.Errorf("OOB hashAggCounts read ai=%d off=%d", ai, off)
		}
		return m.in.HashAggCounts[ai][off/8], nil
	case addr >= emuHashAggArgBase && addr < emuHashAggArgBase+MaxAggs*emuStride:
		ai := (addr - emuHashAggArgBase) / emuStride
		off := (addr - emuHashAggArgBase) % emuStride
		if off%8 != 0 || int(off/8) >= len(m.in.HashAggArgRows[ai]) {
			return 0, fmt.Errorf("OOB hashAggArgRows read ai=%d off=%d", ai, off)
		}
		return uint64(m.in.HashAggArgRows[ai][off/8]), nil
	case addr >= emuSPKeysBase && addr < emuSPKeysBase+MaxStrProbeTables*emuStride:
		s := (addr - emuSPKeysBase) / emuStride
		off := (addr - emuSPKeysBase) % emuStride
		if int(s) >= MaxStrProbeTables || off%8 != 0 {
			return 0, fmt.Errorf("OOB strprobe key read s=%d off=%d", s, off)
		}
		row := int(off / 16)
		if row >= len(m.in.StrProbeTables[s].Keys) {
			return 0, fmt.Errorf("OOB strprobe key row=%d len=%d", row, len(m.in.StrProbeTables[s].Keys))
		}
		v := m.in.StrProbeTables[s].Keys[row]
		if off%16 == 0 {
			return (uint64(v.Prefix) << 32) | uint64(v.Len), nil
		}
		return v.Tail, nil
	case addr >= emuSPOccBase && addr < emuSPOccBase+MaxStrProbeTables*emuStride:
		s := (addr - emuSPOccBase) / emuStride
		off := (addr - emuSPOccBase) % emuStride
		if int(s) >= MaxStrProbeTables || off%8 != 0 || int(off/8) >= len(m.in.StrProbeTables[s].Occupied) {
			return 0, fmt.Errorf("OOB strprobe occ read s=%d off=%d", s, off)
		}
		return m.in.StrProbeTables[s].Occupied[off/8], nil
	case addr >= emuCompColsBase && addr < emuCompColsBase+MaxCols*emuStride:
		c := (addr - emuCompColsBase) / emuStride
		off := (addr - emuCompColsBase) % emuStride
		if int(c) >= m.p.NumCols || int(off)+8 > len(m.in.CompressedCols[c]) {
			return 0, fmt.Errorf("OOB comp col read64 c=%d off=%d", c, off)
		}
		return binary.LittleEndian.Uint64(m.in.CompressedCols[c][off:]), nil
	case addr >= emuProbeKeysBase && addr < emuProbeKeysBase+uint64(len(m.in.ProbeKeys))*8:
		return uint64(m.in.ProbeKeys[(addr-emuProbeKeysBase)/8]), nil
	case addr >= emuProbeValsBase && addr < emuProbeValsBase+uint64(len(m.in.ProbeVals))*8:
		return uint64(m.in.ProbeVals[(addr-emuProbeValsBase)/8]), nil
	case addr >= emuProbeOccBase && addr < emuProbeOccBase+uint64(len(m.in.ProbeOccupied))*8:
		return m.in.ProbeOccupied[(addr-emuProbeOccBase)/8], nil
	case addr >= emuProbeSKeysBase && addr < emuProbeSKeysBase+MaxProbeTables*emuStride:
		s := (addr - emuProbeSKeysBase) / emuStride
		off := (addr - emuProbeSKeysBase) % emuStride
		if off%8 != 0 || int(off/8) >= len(m.in.ProbeSlotKeys[s]) {
			return 0, fmt.Errorf("OOB probe slot key read s=%d off=%d", s, off)
		}
		return uint64(m.in.ProbeSlotKeys[s][off/8]), nil
	case addr >= emuProbeSValsBase && addr < emuProbeSValsBase+MaxProbeTables*emuStride:
		s := (addr - emuProbeSValsBase) / emuStride
		off := (addr - emuProbeSValsBase) % emuStride
		if off%8 != 0 || int(off/8) >= len(m.in.ProbeSlotVals[s]) {
			return 0, fmt.Errorf("OOB probe slot val read s=%d off=%d", s, off)
		}
		return uint64(m.in.ProbeSlotVals[s][off/8]), nil
	case addr >= emuProbeSOccBase && addr < emuProbeSOccBase+MaxProbeTables*emuStride:
		s := (addr - emuProbeSOccBase) / emuStride
		off := (addr - emuProbeSOccBase) % emuStride
		if off%8 != 0 || int(off/8) >= len(m.in.ProbeSlotOccupied[s]) {
			return 0, fmt.Errorf("OOB probe slot occ read s=%d off=%d", s, off)
		}
		return m.in.ProbeSlotOccupied[s][off/8], nil
	case addr >= emuALPExcBMBase && addr < emuALPExcBMBase+MaxCols*emuStride:
		c := (addr - emuALPExcBMBase) / emuStride
		off := (addr - emuALPExcBMBase) % emuStride
		if int(c) >= m.p.NumCols || off%8 != 0 || int(off/8) >= len(m.in.ALPExcBitmap[c]) {
			return 0, fmt.Errorf("OOB alp exc bitmap read c=%d off=%d", c, off)
		}
		return m.in.ALPExcBitmap[c][off/8], nil
	case addr >= emuALPExcValBase && addr < emuALPExcValBase+MaxCols*emuStride:
		c := (addr - emuALPExcValBase) / emuStride
		off := (addr - emuALPExcValBase) % emuStride
		if int(c) >= m.p.NumCols || off%8 != 0 || int(off/8) >= len(m.in.ALPExcVals[c]) {
			return 0, fmt.Errorf("OOB alp exc val read c=%d off=%d", c, off)
		}
		return math.Float64bits(m.in.ALPExcVals[c][off/8]), nil
	case addr >= emuSVColsBase && addr < emuSVColsBase+MaxStrViewCols*emuStride:
		s := (addr - emuSVColsBase) / emuStride
		off := (addr - emuSVColsBase) % emuStride
		if int(s) >= MaxStrViewCols || off%8 != 0 {
			return 0, fmt.Errorf("OOB strview col read s=%d off=%d", s, off)
		}
		row := int(off / 16)
		if row >= len(m.in.StrViewCols[s]) {
			return 0, fmt.Errorf("OOB strview col row=%d len=%d", row, len(m.in.StrViewCols[s]))
		}
		v := m.in.StrViewCols[s][row]
		if off%16 == 0 {
			return (uint64(v.Prefix) << 32) | uint64(v.Len), nil
		}
		return v.Tail, nil
	case addr >= emuSVNullsBase && addr < emuSVNullsBase+MaxStrViewCols*emuStride:
		s := (addr - emuSVNullsBase) / emuStride
		off := (addr - emuSVNullsBase) % emuStride
		if int(s) >= MaxStrViewCols || off%8 != 0 || int(off/8) >= len(m.in.StrViewNulls[s]) {
			return 0, fmt.Errorf("OOB strview null read s=%d off=%d", s, off)
		}
		return m.in.StrViewNulls[s][off/8], nil
	case addr >= emuSVArenaBase && addr < emuSVArenaBase+MaxStrViewCols*emuStride:
		s := (addr - emuSVArenaBase) / emuStride
		off := (addr - emuSVArenaBase) % emuStride
		if int(s) >= MaxStrViewCols || int(off)+8 > len(m.in.StrViewArenas[s]) {
			return 0, fmt.Errorf("OOB strview arena read64 s=%d off=%d", s, off)
		}
		return binary.LittleEndian.Uint64(m.in.StrViewArenas[s][off:]), nil
	case addr >= emuSPArenaBase && addr < emuSPArenaBase+MaxStrProbeTables*emuStride:
		s := (addr - emuSPArenaBase) / emuStride
		off := (addr - emuSPArenaBase) % emuStride
		if int(s) >= MaxStrProbeTables || int(off)+8 > len(m.in.StrProbeTables[s].Arena) {
			return 0, fmt.Errorf("OOB strprobe arena read64 s=%d off=%d", s, off)
		}
		return binary.LittleEndian.Uint64(m.in.StrProbeTables[s].Arena[off:]), nil
	case addr >= emuCompressLUTBase && addr+8 <= emuCompressLUTBase+256:
		off := int(addr - emuCompressLUTBase)
		row, col := off/16, off%16
		return binary.LittleEndian.Uint64(compressLUT16[row][col:]), nil
	}
	return 0, fmt.Errorf("OOB read64 addr=%#x", addr)
}

func (m *emuMem) readU8(addr uint64) (byte, error) {
	if addr >= emuCompColsBase && addr < emuCompColsBase+MaxCols*emuStride {
		c := (addr - emuCompColsBase) / emuStride
		off := (addr - emuCompColsBase) % emuStride
		if int(c) >= m.p.NumCols || int(off) >= len(m.in.CompressedCols[c]) {
			return 0, fmt.Errorf("OOB comp col read8 c=%d off=%d", c, off)
		}
		return m.in.CompressedCols[c][off], nil
	}
	if addr >= emuSVArenaBase && addr < emuSVArenaBase+MaxStrViewCols*emuStride {
		s := (addr - emuSVArenaBase) / emuStride
		off := (addr - emuSVArenaBase) % emuStride
		if int(s) >= MaxStrViewCols || int(off) >= len(m.in.StrViewArenas[s]) {
			return 0, fmt.Errorf("OOB strview arena read8 s=%d off=%d", s, off)
		}
		return m.in.StrViewArenas[s][off], nil
	}
	if addr >= emuSVTargetBase && addr < emuSVTargetBase+MaxStrViewCols*emuStride {
		t := (addr - emuSVTargetBase) / emuStride
		off := (addr - emuSVTargetBase) % emuStride
		if int(t) >= MaxStrViewCols || int(off) >= len(m.in.StrViewTargets[t]) {
			return 0, fmt.Errorf("OOB strview target read8 t=%d off=%d", t, off)
		}
		return m.in.StrViewTargets[t][off], nil
	}
	if addr >= emuSPArenaBase && addr < emuSPArenaBase+MaxStrProbeTables*emuStride {
		s := (addr - emuSPArenaBase) / emuStride
		off := (addr - emuSPArenaBase) % emuStride
		if int(s) >= MaxStrProbeTables || int(off) >= len(m.in.StrProbeTables[s].Arena) {
			return 0, fmt.Errorf("OOB strprobe arena read8 s=%d off=%d", s, off)
		}
		return m.in.StrProbeTables[s].Arena[off], nil
	}
	return 0, fmt.Errorf("OOB read8 addr=%#x", addr)
}

func (m *emuMem) readU16(addr uint64) (uint16, error) {
	if addr >= emuCompColsBase && addr < emuCompColsBase+MaxCols*emuStride {
		c := (addr - emuCompColsBase) / emuStride
		off := (addr - emuCompColsBase) % emuStride
		if int(c) >= m.p.NumCols || int(off)+2 > len(m.in.CompressedCols[c]) {
			return 0, fmt.Errorf("OOB comp col read16 c=%d off=%d", c, off)
		}
		return binary.LittleEndian.Uint16(m.in.CompressedCols[c][off:]), nil
	}
	return 0, fmt.Errorf("OOB read16 addr=%#x", addr)
}

func (m *emuMem) readU32(addr uint64) (uint32, error) {
	if addr >= emuBloomBase && addr < emuBloomBase+MaxBlooms*emuStride {
		s := (addr - emuBloomBase) / emuStride
		off := (addr - emuBloomBase) % emuStride
		if off%4 != 0 || int(off/4) >= len(m.in.BloomBlocks[s]) {
			return 0, fmt.Errorf("OOB bloom read32 s=%d off=%d", s, off)
		}
		return m.in.BloomBlocks[s][off/4], nil
	}
	if addr >= emuCompColsBase && addr < emuCompColsBase+MaxCols*emuStride {
		c := (addr - emuCompColsBase) / emuStride
		off := (addr - emuCompColsBase) % emuStride
		if int(c) >= m.p.NumCols || int(off)+4 > len(m.in.CompressedCols[c]) {
			return 0, fmt.Errorf("OOB comp col read32 c=%d off=%d", c, off)
		}
		return binary.LittleEndian.Uint32(m.in.CompressedCols[c][off:]), nil
	}
	return 0, fmt.Errorf("OOB read32 addr=%#x", addr)
}

func (m *emuMem) writeU64(addr, val uint64) error {
	switch {
	case addr >= emuArgsBase+offOutCount && addr+8 <= emuArgsBase+batchArgsSize:
		binary.LittleEndian.PutUint64(m.args[addr-emuArgsBase:], val)
		return nil
	case addr >= emuSpillBase && addr+8 <= emuSpillBase+(MaxOps+spillScratchSlots)*8:
		m.spill[(addr-emuSpillBase)/8] = int64(val)
		return nil
	case addr >= emuOutBase && addr+8 <= emuOutBase+uint64(len(m.in.OutIndices))*4 && (addr-emuOutBase)%4 == 0:
		idx := (addr - emuOutBase) / 4
		m.in.OutIndices[idx] = uint32(val)
		m.in.OutIndices[idx+1] = uint32(val >> 32)
		return nil
	case addr >= emuGSumBase && addr < emuGSumBase+uint64(len(m.in.GroupSums))*8:
		m.in.GroupSums[(addr-emuGSumBase)/8] = int64(val)
		return nil
	case addr >= emuGCntBase && addr < emuGCntBase+uint64(len(m.in.GroupCounts))*8:
		m.in.GroupCounts[(addr-emuGCntBase)/8] = val
		return nil
	case addr >= emuGMinBase && addr < emuGMinBase+uint64(len(m.in.GroupMins))*8:
		m.in.GroupMins[(addr-emuGMinBase)/8] = int64(val)
		return nil
	case addr >= emuGMaxBase && addr < emuGMaxBase+uint64(len(m.in.GroupMaxs))*8:
		m.in.GroupMaxs[(addr-emuGMaxBase)/8] = int64(val)
		return nil
	case addr >= emuHashKeysBase && addr < emuHashKeysBase+uint64(len(m.in.HashKeys))*8:
		m.in.HashKeys[(addr-emuHashKeysBase)/8] = int64(val)
		return nil
	case addr >= emuHashKeys2Base && addr < emuHashKeys2Base+uint64(len(m.in.HashKeys2))*8:
		m.in.HashKeys2[(addr-emuHashKeys2Base)/8] = int64(val)
		return nil
	case addr >= emuHashSumsBase && addr < emuHashSumsBase+uint64(len(m.in.HashSums))*8:
		m.in.HashSums[(addr-emuHashSumsBase)/8] = int64(val)
		return nil
	case addr >= emuHashCntsBase && addr < emuHashCntsBase+uint64(len(m.in.HashCounts))*8:
		m.in.HashCounts[(addr-emuHashCntsBase)/8] = val
		return nil
	case addr >= emuHashMinsBase && addr < emuHashMinsBase+uint64(len(m.in.HashMins))*8:
		m.in.HashMins[(addr-emuHashMinsBase)/8] = int64(val)
		return nil
	case addr >= emuHashMaxsBase && addr < emuHashMaxsBase+uint64(len(m.in.HashMaxs))*8:
		m.in.HashMaxs[(addr-emuHashMaxsBase)/8] = int64(val)
		return nil
	case addr >= emuMultiAggBase && addr+8 <= emuMultiAggBase+MaxAggs*16:
		off := addr - emuMultiAggBase
		if (off % 16) == 0 {
			m.aggSlots[off/16].Val = val
		} else {
			m.aggSlots[off/16].Count = val
		}
		return nil
	case addr >= emuOutI64Base && addr < emuOutI64Base+uint64(len(m.in.OutI64))*8:
		m.in.OutI64[(addr-emuOutI64Base)/8] = int64(val)
		return nil
	case addr >= emuOutF64Base && addr < emuOutF64Base+uint64(len(m.in.OutF64))*8:
		m.in.OutF64[(addr-emuOutF64Base)/8] = math.Float64frombits(val)
		return nil
	case addr >= emuOutNullsBase && addr < emuOutNullsBase+uint64(len(m.in.OutNulls))*8:
		m.in.OutNulls[(addr-emuOutNullsBase)/8] = val
		return nil
	case addr >= emuOutBitmaskBase && addr < emuOutBitmaskBase+uint64(len(m.in.OutBitmask))*8:
		m.in.OutBitmask[(addr-emuOutBitmaskBase)/8] = val
		return nil
	case addr >= emuHashAggValsBase && addr < emuHashAggValsBase+MaxAggs*emuStride:
		ai := (addr - emuHashAggValsBase) / emuStride
		off := (addr - emuHashAggValsBase) % emuStride
		if off%8 != 0 || int(off/8) >= len(m.in.HashAggVals[ai]) {
			return fmt.Errorf("OOB hashAggVals write ai=%d off=%d", ai, off)
		}
		m.in.HashAggVals[ai][off/8] = int64(val)
		return nil
	case addr >= emuHashAggCntsBase && addr < emuHashAggCntsBase+MaxAggs*emuStride:
		ai := (addr - emuHashAggCntsBase) / emuStride
		off := (addr - emuHashAggCntsBase) % emuStride
		if off%8 != 0 || int(off/8) >= len(m.in.HashAggCounts[ai]) {
			return fmt.Errorf("OOB hashAggCounts write ai=%d off=%d", ai, off)
		}
		m.in.HashAggCounts[ai][off/8] = val
		return nil
	case addr >= emuHashAggArgBase && addr < emuHashAggArgBase+MaxAggs*emuStride:
		ai := (addr - emuHashAggArgBase) / emuStride
		off := (addr - emuHashAggArgBase) % emuStride
		if off%8 != 0 || int(off/8) >= len(m.in.HashAggArgRows[ai]) {
			return fmt.Errorf("OOB hashAggArgRows write ai=%d off=%d", ai, off)
		}
		m.in.HashAggArgRows[ai][off/8] = int64(val)
		return nil
	}
	return fmt.Errorf("OOB/forbidden write64 addr=%#x", addr)
}

func (m *emuMem) writeU32(addr uint64, val uint32) error {
	if addr >= emuOutBase && addr+4 <= emuOutBase+uint64(len(m.in.OutIndices))*4 && (addr-emuOutBase)%4 == 0 {
		m.in.OutIndices[(addr-emuOutBase)/4] = val
		return nil
	}
	if addr >= emuHashTouchedBase && addr+4 <= emuHashTouchedBase+uint64(len(m.in.HashTouched))*4 && (addr-emuHashTouchedBase)%4 == 0 {
		m.in.HashTouched[(addr-emuHashTouchedBase)/4] = val
		return nil
	}
	return fmt.Errorf("OOB write32 addr=%#x", addr)
}

func newEmuMem(p *Program, in *EvalInput, res *EvalResult) *emuMem {
	m := &emuMem{in: in, p: p}
	put := func(off int, v uint64) { binary.LittleEndian.PutUint64(m.args[off:], v) }
	put(offRowCount, uint64(in.RowCount))
	put(offRowBase, uint64(in.RowBase))
	for c := range p.NumCols {
		if len(in.F64Cols[c]) > 0 {
			put(offF64Cols+c*8, emuF64ColsBase+uint64(c)*emuStride)
		}
		if len(in.Cols[c]) > 0 {
			put(offCols+c*8, emuColsBase+uint64(c)*emuStride)
		}
		if len(in.ColNulls[c]) > 0 {
			put(offColNulls+c*8, emuNullBase+uint64(c)*emuStride)
		}
		if len(in.CompressedCols[c]) > 0 {
			put(offCompressedCols+c*8, emuCompColsBase+uint64(c)*emuStride)
		}
	}
	if len(in.ProbeKeys) > 0 {
		put(offProbeKeysPtr, emuProbeKeysBase)
		put(offProbeOccupiedPtr, emuProbeOccBase)
		put(offProbeCap, uint64(len(in.ProbeKeys)))
		if len(in.ProbeVals) > 0 {
			put(offProbeValsPtr, emuProbeValsBase)
		}
	}
	for s := range MaxProbeTables {
		if len(in.ProbeSlotKeys[s]) > 0 {
			put(offProbeSlotKeysPtr+s*8, emuProbeSKeysBase+uint64(s)*emuStride)
			put(offProbeSlotOccPtr+s*8, emuProbeSOccBase+uint64(s)*emuStride)
			put(offProbeSlotCap+s*8, uint64(len(in.ProbeSlotKeys[s])))
			if len(in.ProbeSlotVals[s]) > 0 {
				put(offProbeSlotValsPtr+s*8, emuProbeSValsBase+uint64(s)*emuStride)
			}
		}
	}
	for s := range MaxBlooms {
		if len(in.BloomBlocks[s]) > 0 {
			put(offBloomBlocksPtr+s*8, emuBloomBase+uint64(s)*emuStride)
			put(offBloomBlockMask+s*8, uint64(in.BloomBlockMask[s]))
		}
	}
	for c := range p.NumCols {
		put(offCompressedBase+c*8, uint64(in.CompressedBase[c]))
		put(offALPScale+c*8, math.Float64bits(in.ALPScale[c]))
		if len(in.ALPExcBitmap[c]) > 0 {
			put(offALPExcBitmapPtr+c*8, emuALPExcBMBase+uint64(c)*emuStride)
			put(offALPExcValsPtr+c*8, emuALPExcValBase+uint64(c)*emuStride)
		}
	}
	if len(in.Bitset) > 0 {
		put(offBitsetPtr, emuBitsetBase)
		if in.BitsetBits > 0 {
			put(offBitsetBits, in.BitsetBits)
		} else {
			put(offBitsetBits, uint64(len(in.Bitset))*64)
		}
	}
	put(offOutCount, res.Count)
	if p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64 {
		put(offOutSum, math.Float64bits(res.SumF64))
		put(offOutMin, math.Float64bits(res.MinF64))
		put(offOutMax, math.Float64bits(res.MaxF64))
	} else {
		put(offOutSum, uint64(res.Sum))
		put(offOutMin, uint64(res.Min))
		put(offOutMax, uint64(res.Max))
	}
	if res.HasMin {
		put(offHasMin, 1)
	}
	if p.Sink == SinkFilterIndices && len(in.OutIndices) > 0 {
		put(offOutIndices, emuOutBase)
	}
	if (p.Sink == SinkGroupCodeSum || p.Sink == SinkGroupMinMaxSumCount || p.Sink == SinkGroupCodeSumF64) && len(in.GroupSums) > 0 {
		put(offGroupSums, emuGSumBase)
		put(offGroupCounts, emuGCntBase)
		put(offMaxGroups, uint64(p.MaxGroups))
		if p.Sink == SinkGroupMinMaxSumCount {
			put(offGroupMins, emuGMinBase)
			put(offGroupMaxs, emuGMaxBase)
		}
	}
	var f64ParamMask uint16
	for i := range p.Nodes {
		if p.Nodes[i].Op == OpParamF64 {
			f64ParamMask |= uint16(1) << uint(p.Nodes[i].Imm)
		}
	}
	for s := range MaxParams {
		if (f64ParamMask & (uint16(1) << uint(s))) != 0 {
			put(offParams+s*8, math.Float64bits(in.ParamsF64[s]))
		} else {
			put(offParams+s*8, uint64(in.ParamsI64[s]))
		}
	}
	if p.Sink == SinkGroupMultiAgg {
		put(offMaxGroups, uint64(p.MaxGroups))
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
			put(offHashTouchedPtr, emuHashTouchedBase)
			put(offHashTouchedCap, uint64(len(in.HashTouched)))
		}
		if p.Sink == SinkHashGroupMinMaxSumCount {
			put(offHashMinsPtr, emuHashMinsBase)
			put(offHashMaxsPtr, emuHashMaxsBase)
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
			if len(in.HashAggArgRows[ai]) > 0 {
				put(offHashAggArgRowsPtr+ai*8, emuHashAggArgBase+uint64(ai)*emuStride)
			}
		}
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
		put(offMultiAggOutPtr, emuMultiAggBase)
	}
	if res.HashOverflow {
		put(offHashOverflow, 1)
	}
	if p.Sink == SinkProjectI64 && len(in.OutI64) > 0 {
		put(offOutI64Ptr, emuOutI64Base)
	}
	if p.Sink == SinkProjectF64 && len(in.OutF64) > 0 {
		put(offOutF64Ptr, emuOutF64Base)
	}
	if (p.Sink == SinkProjectI64 || p.Sink == SinkProjectF64) && len(in.OutNulls) > 0 {
		clear(in.OutNulls[:(in.RowCount+63)>>6])
		put(offOutNullsPtr, emuOutNullsBase)
	}
	if p.Sink == SinkFilterBitmask && len(in.OutBitmask) > 0 {
		clear(in.OutBitmask[:(in.RowCount+63)>>6])
		put(offOutBitmaskPtr, emuOutBitmaskBase)
	}
	for s := range MaxStrViewCols {
		if len(in.StrViewCols[s]) > 0 {
			put(offStrViewColsPtr+s*8, emuSVColsBase+uint64(s)*emuStride)
		}
		if len(in.StrViewArenas[s]) > 0 {
			put(offStrViewArenaPtr+s*8, emuSVArenaBase+uint64(s)*emuStride)
			put(offStrViewArenaLen+s*8, uint64(len(in.StrViewArenas[s])))
		}
		if len(in.StrViewNulls[s]) > 0 {
			put(offStrViewNullsPtr+s*8, emuSVNullsBase+uint64(s)*emuStride)
		}
		if tgt := in.StrViewTargets[s]; len(tgt) > 0 {
			put(offStrViewTargetPtr+s*8, emuSVTargetBase+uint64(s)*emuStride)
			put(offStrViewTargetLen+s*8, uint64(len(tgt)))
			pfx, tail := encodeStringView16PrefixTail(tgt)
			put(offStrViewTargetPrefix+s*8, uint64(pfx))
			put(offStrViewTargetTail+s*8, tail)
		}
	}
	for s := range MaxStrProbeTables {
		tbl := &in.StrProbeTables[s]
		if len(tbl.Keys) > 0 {
			put(offStrProbeKeysPtr+s*8, emuSPKeysBase+uint64(s)*emuStride)
			put(offStrProbeOccPtr+s*8, emuSPOccBase+uint64(s)*emuStride)
			put(offStrProbeCap+s*8, uint64(len(tbl.Keys)))
		}
		if len(tbl.Arena) > 0 {
			put(offStrProbeArenaPtr+s*8, emuSPArenaBase+uint64(s)*emuStride)
			put(offStrProbeArenaLen+s*8, uint64(len(tbl.Arena)))
		}
	}
	if len(in.OutIndices) > 0 {
		put(offCompressLUTPtr, emuCompressLUTBase)
	}
	put(offSpill, emuSpillBase)
	return m
}

func (m *emuMem) syncResult(res *EvalResult) {
	get := func(off int) uint64 { return binary.LittleEndian.Uint64(m.args[off:]) }
	res.Count = get(offOutCount)
	if m.p.Sink == SinkSumF64 || m.p.Sink == SinkMinMaxSumCountF64 {
		res.SumF64 = math.Float64frombits(get(offOutSum))
		res.MinF64 = math.Float64frombits(get(offOutMin))
		res.MaxF64 = math.Float64frombits(get(offOutMax))
	} else {
		res.Sum = int64(get(offOutSum))
		res.Min = int64(get(offOutMin))
		res.Max = int64(get(offOutMax))
	}
	res.HasMin = get(offHasMin) != 0
	res.HashOverflow = get(offHashOverflow) != 0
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

type x64Flags struct{ zf, sf, of, cf bool }

func (fl *x64Flags) setLogic(v uint64) {
	fl.zf, fl.sf, fl.of, fl.cf = v == 0, int64(v) < 0, false, false
}
func (fl *x64Flags) setSub(a, b uint64) {
	r := a - b
	fl.zf = r == 0
	fl.sf = int64(r) < 0
	fl.cf = a < b
	fl.of = (int64(a^b) < 0) && (int64(a^r) < 0)
}
func (fl *x64Flags) setAdd(a, b uint64) {
	r := a + b
	fl.zf = r == 0
	fl.sf = int64(r) < 0
	fl.cf = r < a
	fl.of = (int64(a^b) >= 0) && (int64(a^r) < 0)
}
func (fl x64Flags) eval(cond uint8) bool {
	switch cond {
	case x64CondE:
		return fl.zf
	case x64CondNE:
		return !fl.zf
	case x64CondB:
		return fl.cf
	case x64CondAE:
		return !fl.cf
	case x64CondBE:
		return fl.cf || fl.zf
	case x64CondA:
		return !fl.cf && !fl.zf
	case x64CondL:
		return fl.sf != fl.of
	case x64CondGE:
		return fl.sf == fl.of
	case x64CondLE:
		return fl.zf || fl.sf != fl.of
	case x64CondG:
		return !fl.zf && fl.sf == fl.of
	}
	panic(fmt.Sprintf("unsupported cond %#x", cond))
}

type amd64EmuMetrics struct {
	Insts    uint64
	MemLoads uint64
	MemStore uint64
	Branches uint64
	VecOps   uint64
}

func runAMD64Emu(code []byte, m *emuMem) error {
	return runAMD64EmuMetrics(code, m, nil)
}

func runAMD64EmuMetrics(code []byte, m *emuMem, met *amd64EmuMetrics) error {
	var regs [16]uint64
	var ymms [32][4]uint64
	var zhi [32][4]uint64
	var kmasks [8]uint16
	regs[x64RDI] = emuArgsBase
	var fl x64Flags
	ymmDirty := false
	pc := 0
	steps := 0
	const maxSteps = 2_000_000
	checkAllowed := func(r uint8) error {
		if !x64AllowedReg(r) {
			return fmt.Errorf("sandbox trap: touched forbidden register R%d at pc=%d", r, pc)
		}
		return nil
	}
	checkYMM := func(r uint8) error {
		if r > 15 {
			return fmt.Errorf("sandbox trap: touched forbidden YMM%d at pc=%d", r, pc)
		}
		return nil
	}

	for {
		if steps++; steps > maxSteps {
			return fmt.Errorf("emulator step cap exceeded")
		}
		if met != nil {
			met.Insts++
		}
		if pc < 0 || pc >= len(code) {
			return fmt.Errorf("pc out of bounds: %d", pc)
		}
		b0 := code[pc]
		if b0 == 0xC3 {
			if ymmDirty {
				return fmt.Errorf("sandbox trap: RET reached without VZEROUPPER while YMM upper lanes dirty at pc=%d", pc)
			}
			return nil
		}
		// POPCNT r64, r64 (F3 REX.W 0F B8 /r)
		if b0 == 0xF3 {
			if pc+5 > len(code) || code[pc+1] < 0x48 || code[pc+1] > 0x4F || code[pc+2] != 0x0F || code[pc+3] != 0xB8 {
				return fmt.Errorf("unexpected 0xF3 instruction at pc=%d", pc)
			}
			rexB := code[pc+1]
			modrm := code[pc+4]
			reg := (((rexB >> 2) & 1) << 3) | ((modrm >> 3) & 7)
			rm := ((rexB & 1) << 3) | (modrm & 7)
			if err := checkAllowed(reg); err != nil {
				return err
			}
			if err := checkAllowed(rm); err != nil {
				return err
			}
			cnt := uint64(bits.OnesCount64(regs[rm]))
			regs[reg] = cnt
			fl = x64Flags{zf: cnt == 0}
			pc += 5
			continue
		}
		// VEX2: VZEROUPPER (C5 F8 77)
		if b0 == 0xC5 {
			if pc+3 > len(code) || code[pc+1] != x64VZeroUpperB1 || code[pc+2] != x64VZeroUpperB2 {
				return fmt.Errorf("unexpected VEX2 instruction at pc=%d", pc)
			}
			for r := range 16 {
				ymms[r][2], ymms[r][3] = 0, 0
			}
			ymmDirty = false
			pc += 3
			continue
		}
		// EVEX AVX-512 (0x62 P0 P1 P2 op modrm ...)
		if b0 == 0x62 {
			if pc+6 > len(code) {
				return fmt.Errorf("truncated EVEX at pc=%d", pc)
			}
			p0, p1, p2, op, modrm := code[pc+1], code[pc+2], code[pc+3], code[pc+4], code[pc+5]
			rexR := ((^p0) >> 7) & 1
			rexX := ((^p0) >> 6) & 1
			rexB := ((^p0) >> 5) & 1
			rexRP := ((^p0) >> 4) & 1
			mmm := p0 & 0x07
			w := (p1 >> 7) & 1
			vP := ((^p2) >> 3) & 1
			vvvv := (vP << 4) | (((^p1) >> 3) & 0x0F)
			ll := (p2 >> 5) & 3
			pp := p1 & 3
			zBit := (p2 >> 7) & 1
			aaa := p2 & 7
			mod := modrm >> 6
			reg := (rexRP << 4) | (rexR << 3) | ((modrm >> 3) & 7)
			rm := (rexB << 3) | (modrm & 7)
			if mod == 3 {
				rm = (rexX << 4) | rm
			}
			nextPC := pc + 6
			getZ := func(r uint8, lane int) uint64 {
				if lane < 4 {
					return ymms[r][lane]
				}
				return zhi[r][lane-4]
			}
			setZ := func(r uint8, lane int, v uint64) {
				if lane < 4 {
					ymms[r][lane] = v
				} else {
					zhi[r][lane-4] = v
				}
			}
			maskBit := func(k uint8, lane int) bool {
				if k == 0 {
					return true
				}
				return (kmasks[k]>>uint(lane))&1 != 0
			}
			if met != nil {
				met.VecOps++
			}
			ymmDirty = true
			switch {
			case (mmm == vexMap0F && w == 1 && ll == evexLL512 && pp == vexPPF3 && (op == 0x6F || op == 0x7F)) ||
				(mmm == vexMap0F && w == 1 && ll == evexLL512 && pp == vexPP66 && (op == 0x10 || op == 0x11)):
				sib := code[pc+6]
				nextPC = pc + 7
				idx := (rexX << 3) | ((sib >> 3) & 7)
				base := (rexB << 3) | (sib & 7)
				if err := checkAllowed(base); err != nil {
					return err
				}
				if err := checkAllowed(idx); err != nil {
					return err
				}
				addr := regs[base] + (regs[idx] << (sib >> 6))
				if op == 0x7F || op == 0x11 {
					if met != nil {
						met.MemStore++
					}
					for lane := range 8 {
						if err := m.writeU64(addr+uint64(lane)*8, getZ(reg, lane)); err != nil {
							return err
						}
					}
				} else {
					if met != nil {
						met.MemLoads++
					}
					for lane := range 8 {
						v, err := m.readU64(addr + uint64(lane)*8)
						if err != nil {
							return err
						}
						setZ(reg, lane, v)
					}
				}
			case mmm == vexMap0F && w == 0 && ll == evexLL256 && pp == vexPPF3 && op == 0x6F: // VMOVDQU32 ymm, [base+disp32]
				disp := int64(int32(binary.LittleEndian.Uint32(code[pc+6 : pc+10])))
				nextPC = pc + 10
				if err := checkAllowed(rm); err != nil {
					return err
				}
				addr := uint64(int64(regs[rm]) + disp)
				if met != nil {
					met.MemLoads++
				}
				for lane := range 4 {
					v, err := m.readU64(addr + uint64(lane)*8)
					if err != nil {
						return err
					}
					ymms[reg][lane] = v
					zhi[reg][lane] = 0
				}
			case mmm == vexMap0F38 && w == 0 && ll == evexLL256 && pp == vexPP66 && op == 0x8B: // VPCOMPRESSD [base+idx*4]{k}, ymm
				sib := code[pc+6]
				nextPC = pc + 7
				idx := (rexX << 3) | ((sib >> 3) & 7)
				base := (rexB << 3) | (sib & 7)
				if err := checkAllowed(base); err != nil {
					return err
				}
				if err := checkAllowed(idx); err != nil {
					return err
				}
				addr := regs[base] + (regs[idx] << (sib >> 6))
				outPos := 0
				for lane := range 8 {
					if maskBit(aaa, lane) {
						d := uint32(ymms[reg][lane>>1] >> uint((lane&1)*32))
						if err := m.writeU32(addr+uint64(outPos)*4, d); err != nil {
							return err
						}
						outPos++
					}
				}
				if met != nil && outPos > 0 {
					met.MemStore++
				}
			case mmm == vexMap0F38 && w == 1 && ll == evexLL512 && pp == vexPP66 && op == 0x7C: // VPBROADCASTQ zmm, r64
				if err := checkAllowed(rm); err != nil {
					return err
				}
				v := regs[rm]
				for lane := range 8 {
					setZ(reg, lane, v)
				}
			case mmm == vexMap0F && w == 1 && ll == evexLL512 && pp == vexPP66 && op == 0xD4: // VPADDQ
				for lane := range 8 {
					if maskBit(aaa, lane) {
						setZ(reg, lane, getZ(vvvv, lane)+getZ(rm, lane))
					} else if zBit != 0 {
						setZ(reg, lane, 0)
					}
				}
			case mmm == vexMap0F && w == 1 && ll == evexLL512 && pp == vexPP66 && op == 0xFB: // VPSUBQ
				for lane := range 8 {
					setZ(reg, lane, getZ(vvvv, lane)-getZ(rm, lane))
				}
			case mmm == vexMap0F38 && w == 1 && ll == evexLL512 && pp == vexPP66 && op == 0x40: // VPMULLQ
				for lane := range 8 {
					setZ(reg, lane, getZ(vvvv, lane)*getZ(rm, lane))
				}
			case mmm == vexMap0F38 && w == 1 && ll == evexLL512 && pp == vexPP66 && (op == 0x39 || op == 0x3D): // VPMINSQ/VPMAXSQ
				for lane := range 8 {
					if maskBit(aaa, lane) {
						a, b := int64(getZ(vvvv, lane)), int64(getZ(rm, lane))
						if (op == 0x39 && a < b) || (op == 0x3D && a > b) {
							setZ(reg, lane, uint64(a))
						} else {
							setZ(reg, lane, uint64(b))
						}
					} else if zBit != 0 {
						setZ(reg, lane, 0)
					}
				}
			case mmm == vexMap0F && w == 1 && ll == evexLL512 && pp == vexPP66 && (op == 0xDB || op == 0xEB || op == 0xEF): // VPANDQ/VPORQ/VPXORQ
				for lane := range 8 {
					a, b := getZ(vvvv, lane), getZ(rm, lane)
					switch op {
					case 0xDB:
						setZ(reg, lane, a&b)
					case 0xEB:
						setZ(reg, lane, a|b)
					case 0xEF:
						setZ(reg, lane, a^b)
					}
				}
			case mmm == vexMap0F && w == 1 && ll == evexLL512 && pp == vexPP66 && op == 0x73: // VPSLLQ/VPSRLQ imm
				imm := code[pc+6] & 63
				nextPC = pc + 7
				sub := (modrm >> 3) & 7
				for lane := range 8 {
					if sub == 6 {
						setZ(vvvv, lane, getZ(rm, lane)<<imm)
					} else {
						setZ(vvvv, lane, getZ(rm, lane)>>imm)
					}
				}
			case mmm == vexMap0F3A && w == 1 && ll == evexLL512 && pp == vexPP66 && op == 0x1F: // VPCMPQ k, zmm, zmm, imm
				imm := code[pc+6] & 7
				nextPC = pc + 7
				var mask uint16
				for lane := range 8 {
					a, b := int64(getZ(vvvv, lane)), int64(getZ(rm, lane))
					var hit bool
					switch imm {
					case 0:
						hit = a == b
					case 1:
						hit = a < b
					case 2:
						hit = a <= b
					case 4:
						hit = a != b
					case 5:
						hit = a >= b
					case 6:
						hit = a > b
					case 7:
						hit = true
					}
					if hit {
						mask |= 1 << uint(lane)
					}
				}
				kmasks[reg&7] = mask
			case mmm == vexMap0F && w == 1 && ll == evexLL512 && pp == vexPP66 && (op == 0x58 || op == 0x5C || op == 0x59 || op == 0x5E): // VADDPD/VSUBPD/VMULPD/VDIVPD
				for lane := range 8 {
					if maskBit(aaa, lane) {
						a, b := math.Float64frombits(getZ(vvvv, lane)), math.Float64frombits(getZ(rm, lane))
						var r float64
						switch op {
						case 0x58:
							r = a + b
						case 0x5C:
							r = a - b
						case 0x59:
							r = a * b
						case 0x5E:
							r = a / b
						}
						setZ(reg, lane, math.Float64bits(r))
					} else if zBit != 0 {
						setZ(reg, lane, 0)
					}
				}
			case mmm == vexMap0F38 && w == 1 && ll == evexLL512 && pp == vexPP66 && (op == 0xB8 || op == 0xBA): // VFMADD231PD/VFMSUB231PD
				for lane := range 8 {
					a, b, c := math.Float64frombits(getZ(vvvv, lane)), math.Float64frombits(getZ(rm, lane)), math.Float64frombits(getZ(reg, lane))
					if op == 0xBA {
						c = -c
					}
					setZ(reg, lane, math.Float64bits(math.FMA(a, b, c)))
				}
			case mmm == vexMap0F && w == 1 && ll == evexLL512 && pp == vexPP66 && op == 0xC2: // VCMPPD k, zmm, zmm, pred
				pred := code[pc+6]
				nextPC = pc + 7
				var mask uint16
				for lane := range 8 {
					a, b := math.Float64frombits(getZ(vvvv, lane)), math.Float64frombits(getZ(rm, lane))
					var hit bool
					switch pred {
					case 0:
						hit = a == b
					case 1:
						hit = a < b
					case 2:
						hit = a <= b
					case 4:
						hit = a != b
					case 13:
						hit = a >= b
					case 14:
						hit = a > b
					default:
						return fmt.Errorf("unsupported EVEX VCMPPD pred=%d at pc=%d", pred, pc)
					}
					if hit {
						mask |= 1 << uint(lane)
					}
				}
				kmasks[reg&7] = mask
			case mmm == vexMap0F && w == 0 && ll == evexLL256 && pp == vexPP66 && op == 0xFE: // VPADDD ymm
				for lane := range 4 {
					a, b := getZ(vvvv, lane), getZ(rm, lane)
					lo := uint32(a) + uint32(b)
					hi := uint32(a>>32) + uint32(b>>32)
					ymms[reg][lane] = uint64(lo) | (uint64(hi) << 32)
					zhi[reg][lane] = 0
				}
			case mmm == vexMap0F3A && w == 1 && ll == evexLL512 && pp == vexPP66 && (op == 0x3B || op == 0x1B): // VEXTRACTI64X4 / VEXTRACTF64X4
				imm := code[pc+6] & 1
				nextPC = pc + 7
				for lane := range 4 {
					if imm == 0 {
						ymms[rm][lane] = ymms[reg][lane]
					} else {
						ymms[rm][lane] = zhi[reg][lane]
					}
					zhi[rm][lane] = 0
				}
			default:
				return fmt.Errorf("unsupported EVEX m=%d w=%d ll=%d pp=%d op=%#x at pc=%d", mmm, w, ll, pp, op, pc)
			}
			pc = nextPC
			continue
		}
		// VEX3 AVX2
		if b0 == 0xC4 {
			b1, b2, op, modrm := code[pc+1], code[pc+2], code[pc+3], code[pc+4]
			rexR := ((^b1) >> 7) & 1
			rexX := ((^b1) >> 6) & 1
			rexB := ((^b1) >> 5) & 1
			mmmmm := b1 & 0x1F
			w := (b2 >> 7) & 1
			vvvv := ((^b2) >> 3) & 0x0F
			l := (b2 >> 2) & 1
			pp := b2 & 3
			reg := (rexR << 3) | ((modrm >> 3) & 7)
			rm := (rexB << 3) | (modrm & 7)
			nextPC := pc + 5

			switch {
			case (mmmmm == vexMap0F && w == 0 && pp == vexPPF3 && (op == 0x6F || op == 0x7F)) ||
				(mmmmm == vexMap0F && w == 0 && pp == vexPP66 && (op == 0x10 || op == 0x11)): // VMOVDQU/VMOVUPD load/store 128/256
				mod := modrm >> 6
				isStore := op == 0x7F || op == 0x11
				var addr uint64
				if mod == 0 && (modrm&7) == 4 {
					sib := code[pc+5]
					nextPC = pc + 6
					idx := (rexX << 3) | ((sib >> 3) & 7)
					base := (rexB << 3) | (sib & 7)
					if err := checkAllowed(base); err != nil {
						return err
					}
					if err := checkAllowed(idx); err != nil {
						return err
					}
					addr = regs[base] + (regs[idx] << (sib >> 6))
				} else if mod == 2 {
					disp := int64(int32(binary.LittleEndian.Uint32(code[pc+5 : pc+9])))
					nextPC = pc + 9
					if err := checkAllowed(rm); err != nil {
						return err
					}
					addr = uint64(int64(regs[rm]) + disp)
				} else if mod == 0 && (modrm&7) != 4 && (modrm&7) != 5 {
					if err := checkAllowed(rm); err != nil {
						return err
					}
					addr = regs[rm]
				} else {
					return fmt.Errorf("unsupported VMOVDQU/VMOVUPD mod=%d at pc=%d", mod, pc)
				}
				if err := checkYMM(reg); err != nil {
					return err
				}
				lanes := 2
				if l == 1 {
					lanes = 4
				}
				if isStore {
					if met != nil {
						met.MemStore++
					}
					for lane := range lanes {
						if err := m.writeU64(addr+uint64(lane)*8, ymms[reg][lane]); err != nil {
							return err
						}
					}
				} else {
					if met != nil {
						met.MemLoads++
					}
					for lane := range lanes {
						val, err := m.readU64(addr + uint64(lane)*8)
						if err != nil {
							return err
						}
						ymms[reg][lane] = val
					}
					if l == 0 {
						ymms[reg][2], ymms[reg][3] = 0, 0
					}
				}
				if l == 1 {
					ymmDirty = true
				}
			case mmmmm == vexMap0F38 && w == 0 && pp == vexPP66 && op == 0x17: // VPTEST ymm, ymm
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				var andAcc, andnAcc uint64
				lanes := 2
				if l == 1 {
					lanes = 4
				}
				for lane := range lanes {
					andAcc |= ymms[reg][lane] & ymms[rm][lane]
					andnAcc |= (^ymms[reg][lane]) & ymms[rm][lane]
				}
				fl = x64Flags{zf: andAcc == 0, cf: andnAcc == 0}
			case mmmmm == vexMap0F38 && w == 0 && pp == vexPP66 && op == 0x00: // VPSHUFB xmm/ymm
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(vvvv); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				chunks := 1
				if l == 1 {
					chunks = 2
					ymmDirty = true
				}
				for ch := range chunks {
					var src, ctl, out [16]byte
					binary.LittleEndian.PutUint64(src[0:8], ymms[vvvv][ch*2])
					binary.LittleEndian.PutUint64(src[8:16], ymms[vvvv][ch*2+1])
					binary.LittleEndian.PutUint64(ctl[0:8], ymms[rm][ch*2])
					binary.LittleEndian.PutUint64(ctl[8:16], ymms[rm][ch*2+1])
					for i := range 16 {
						if (ctl[i] & 0x80) != 0 {
							out[i] = 0
						} else {
							out[i] = src[ctl[i]&0x0F]
						}
					}
					ymms[reg][ch*2] = binary.LittleEndian.Uint64(out[0:8])
					ymms[reg][ch*2+1] = binary.LittleEndian.Uint64(out[8:16])
				}
				if l == 0 {
					ymms[reg][2], ymms[reg][3] = 0, 0
				}
			case mmmmm == vexMap0F38 && w == 0 && pp == vexPP66 && op == 0x40: // VPMULLD
				if err := checkYMM(reg); err != nil {
					return err
				}
				lanes := 2
				if l == 1 {
					lanes = 4
					ymmDirty = true
				}
				for lane := range lanes {
					a0, a1 := uint32(ymms[vvvv][lane]), uint32(ymms[vvvv][lane]>>32)
					b0, b1 := uint32(ymms[rm][lane]), uint32(ymms[rm][lane]>>32)
					ymms[reg][lane] = uint64(a0*b0) | (uint64(a1*b1) << 32)
				}
				if l == 0 {
					ymms[reg][2], ymms[reg][3] = 0, 0
				}
			case mmmmm == vexMap0F38 && w == 0 && vvvv == 0 && l == 1 && pp == vexPP66 && (op == 0x25 || op == 0x35): // VPMOVSXDQ / VPMOVZXDQ
				if err := checkYMM(reg); err != nil {
					return err
				}
				for lane := range 4 {
					raw := uint32(ymms[rm][lane>>1] >> uint((lane&1)*32))
					if op == 0x25 {
						ymms[reg][lane] = uint64(int64(int32(raw)))
					} else {
						ymms[reg][lane] = uint64(raw)
					}
				}
				ymmDirty = true
			case mmmmm == vexMap0F38 && w == 0 && vvvv == 0 && pp == vexPP66 && op == 0x58: // VPBROADCASTD
				if err := checkYMM(reg); err != nil {
					return err
				}
				d := uint64(uint32(ymms[rm][0]))
				rep := d | (d << 32)
				if l == 1 {
					ymms[reg] = [4]uint64{rep, rep, rep, rep}
					ymmDirty = true
				} else {
					ymms[reg] = [4]uint64{rep, rep, 0, 0}
				}
			case mmmmm == vexMap0F38 && w == 1 && l == 1 && pp == vexPP66 && (op == 0xB8 || op == 0xBA): // VFMADD231PD / VFMSUB231PD
				if err := checkYMM(reg); err != nil {
					return err
				}
				for lane := range 4 {
					va := math.Float64frombits(ymms[vvvv][lane])
					vb := math.Float64frombits(ymms[rm][lane])
					vc := math.Float64frombits(ymms[reg][lane])
					if op == 0xBA {
						vc = -vc
					}
					ymms[reg][lane] = math.Float64bits(math.FMA(va, vb, vc))
				}
				ymmDirty = true
			case mmmmm == vexMap0F && w == 0 && vvvv == 0 && l == 1 && pp == vexPPNone && op == 0x50: // VMOVMSKPS
				if err := checkAllowed(reg); err != nil {
					return err
				}
				var mask uint64
				for lane := range 8 {
					w32 := uint32(ymms[rm][lane>>1] >> uint((lane&1)*32))
					if (w32 >> 31) != 0 {
						mask |= 1 << uint(lane)
					}
				}
				regs[reg] = mask
			case mmmmm == vexMap0F && w == 0 && pp == vexPP66 && op == 0x72: // VPSRLD/VPSRAD/VPSLLD
				imm := uint(code[pc+5] & 31)
				nextPC = pc + 6
				if err := checkYMM(vvvv); err != nil {
					return err
				}
				lanes := 2
				if l == 1 {
					lanes = 4
					ymmDirty = true
				}
				for lane := range lanes {
					var out uint64
					for sub := range 2 {
						sh := uint(sub * 32)
						v32 := uint32(ymms[rm][lane] >> sh)
						var r32 uint32
						switch reg {
						case 2:
							r32 = v32 >> imm
						case 4:
							r32 = uint32(int32(v32) >> imm)
						case 6:
							r32 = v32 << imm
						}
						out |= uint64(r32) << sh
					}
					ymms[vvvv][lane] = out
				}
				if l == 0 {
					ymms[vvvv][2], ymms[vvvv][3] = 0, 0
				}
			case mmmmm == vexMap0F38 && w == 0 && l == 1 && pp == vexPP66 && op == 0x19: // VBROADCASTSD ymm, xmm
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				val := ymms[rm][0]
				ymms[reg] = [4]uint64{val, val, val, val}
				ymmDirty = true
			case mmmmm == vexMap0F && w == 0 && vvvv == 0 && l == 1 && pp == vexPP66 && op == 0x50: // VMOVMSKPD r64/r32, ymm
				if err := checkAllowed(reg); err != nil {
					return err
				}
				if reg == x64RDI {
					return fmt.Errorf("sandbox trap: VMOVMSKPD writes RDI at pc=%d", pc)
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				var mask uint64
				for lane := range 4 {
					if (ymms[rm][lane] >> 63) != 0 {
						mask |= 1 << uint(lane)
					}
				}
				regs[reg] = mask
			case mmmmm == vexMap0F && w == 0 && l == 1 && pp == vexPP66 &&
				(op == 0x58 || op == 0x5C || op == 0x59 || op == 0x5E || op == 0x57 || op == 0x54): // VADDPD/VSUBPD/VMULPD/VDIVPD/VXORPD/VANDPD
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(vvvv); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				for lane := range 4 {
					ua, ub := ymms[vvvv][lane], ymms[rm][lane]
					fa, fb := math.Float64frombits(ua), math.Float64frombits(ub)
					switch op {
					case 0x58:
						ymms[reg][lane] = math.Float64bits(fa + fb)
					case 0x5C:
						ymms[reg][lane] = math.Float64bits(fa - fb)
					case 0x59:
						ymms[reg][lane] = math.Float64bits(fa * fb)
					case 0x5E:
						ymms[reg][lane] = math.Float64bits(fa / fb)
					case 0x57:
						ymms[reg][lane] = ua ^ ub
					case 0x54:
						ymms[reg][lane] = ua & ub
					}
				}
				ymmDirty = true
			case mmmmm == vexMap0F && w == 0 && l == 0 && pp == vexPPF2 &&
				(op == 0x58 || op == 0x5C || op == 0x59 || op == 0x5E || op == 0x51): // VADDSD/VSUBSD/VMULSD/VDIVSD/VSQRTSD
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(vvvv); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				fa, fb := math.Float64frombits(ymms[vvvv][0]), math.Float64frombits(ymms[rm][0])
				var out float64
				switch op {
				case 0x58:
					out = fa + fb
				case 0x5C:
					out = fa - fb
				case 0x59:
					out = fa * fb
				case 0x5E:
					out = fa / fb
				case 0x51:
					out = math.Sqrt(fb)
				}
				ymms[reg][0] = math.Float64bits(out)
			case mmmmm == vexMap0F && w == 1 && vvvv == 0 && l == 0 && pp == vexPPF2 && op == 0x2C: // VCVTTSD2SI
				if !x64AllowedReg(reg) || reg == x64RDI {
					return fmt.Errorf("sandbox trap: invalid VCVTTSD2SI r=R%d", reg)
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				regs[reg] = uint64(F64ToI64Trunc(math.Float64frombits(ymms[rm][0])))
			case mmmmm == vexMap0F && w == 0 && op == 0xC2 && ((l == 1 && pp == vexPP66) || (l == 0 && pp == vexPPF2)): // VCMPPD / VCMPSD
				pred := code[pc+5]
				nextPC = pc + 6
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(vvvv); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				lanes := 1
				if l == 1 {
					lanes = 4
					ymmDirty = true
				}
				for lane := range lanes {
					fa, fb := math.Float64frombits(ymms[vvvv][lane]), math.Float64frombits(ymms[rm][lane])
					ok := false
					switch pred {
					case 0:
						ok = fa == fb
					case 1:
						ok = fa < fb
					case 2:
						ok = fa <= fb
					case 4:
						ok = fa != fb
					case 13:
						ok = fa >= fb
					case 14:
						ok = fa > fb
					default:
						return fmt.Errorf("unsupported VCMP pred %d", pred)
					}
					if ok {
						ymms[reg][lane] = ^uint64(0)
					} else {
						ymms[reg][lane] = 0
					}
				}
			case mmmmm == vexMap0F && w == 1 && l == 0 && pp == vexPPF2 && op == 0x2A: // VCVTSI2SD
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(vvvv); err != nil {
					return err
				}
				if err := checkAllowed(rm); err != nil {
					return err
				}
				ymms[reg][0] = math.Float64bits(float64(int64(regs[rm])))
			case mmmmm == vexMap0F3A && w == 0 && l == 1 && pp == vexPP66 && op == 0x19: // VEXTRACTF128
				imm := code[pc+5]
				nextPC = pc + 6
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				if imm == 0 {
					ymms[rm] = [4]uint64{ymms[reg][0], ymms[reg][1], 0, 0}
				} else {
					ymms[rm] = [4]uint64{ymms[reg][2], ymms[reg][3], 0, 0}
				}
				ymmDirty = true
			case mmmmm == vexMap0F && w == 1 && l == 0 && pp == vexPP66 && op == 0x6E: // VMOVQ xmm, r64
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkAllowed(rm); err != nil {
					return err
				}
				ymms[reg] = [4]uint64{regs[rm], 0, 0, 0}
			case mmmmm == vexMap0F && w == 1 && l == 0 && pp == vexPP66 && op == 0x7E: // VMOVQ r64, xmm
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkAllowed(rm); err != nil {
					return err
				}
				regs[rm] = ymms[reg][0]
			case mmmmm == vexMap0F38 && w == 0 && l == 1 && pp == vexPP66 && op == 0x59: // VPBROADCASTQ ymm, xmm
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				val := ymms[rm][0]
				ymms[reg] = [4]uint64{val, val, val, val}
				ymmDirty = true
			case mmmmm == vexMap0F && w == 0 && l == 1 && pp == vexPP66 && op == 0x73: // VPSRLQ/VPSLLQ yd(vvvv), ym(rm), imm8
				imm := code[pc+5]
				nextPC = pc + 6
				if (reg != 2 && reg != 6) || imm > 63 {
					return fmt.Errorf("sandbox trap: invalid VPSRLQ/VPSLLQ ext=%d imm=%d at pc=%d", reg, imm, pc)
				}
				if err := checkYMM(vvvv); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				if reg == 2 {
					for lane := range 4 {
						ymms[vvvv][lane] = ymms[rm][lane] >> imm
					}
				} else {
					for lane := range 4 {
						ymms[vvvv][lane] = ymms[rm][lane] << imm
					}
				}
				ymmDirty = true
			case mmmmm == vexMap0F38 && w == 1 && l == 1 && pp == vexPP66 && op == 0x45: // VPSRLVQ yd, yn, ym
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(vvvv); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				for lane := range 4 {
					sh := ymms[rm][lane]
					if sh >= 64 {
						ymms[reg][lane] = 0
					} else {
						ymms[reg][lane] = ymms[vvvv][lane] >> sh
					}
				}
				ymmDirty = true
			case mmmmm == vexMap0F38 && w == 0 && l == 1 && pp == vexPP66 && op == 0x28: // VPMULDQ yd, yn, ym
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(vvvv); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				for lane := range 4 {
					a := int64(int32(ymms[vvvv][lane]))
					b := int64(int32(ymms[rm][lane]))
					ymms[reg][lane] = uint64(a * b)
				}
				ymmDirty = true
			case mmmmm == vexMap0F38 && w == 0 && l == 1 && pp == vexPP66 && (op == 0x39 || op == 0x3D): // VPMINSD/VPMAXSD
				for lane := range 4 {
					a0, a1 := int32(ymms[vvvv][lane]), int32(ymms[vvvv][lane]>>32)
					b0, b1 := int32(ymms[rm][lane]), int32(ymms[rm][lane]>>32)
					if op == 0x39 {
						ymms[reg][lane] = uint64(uint32(min(a0, b0))) | (uint64(uint32(min(a1, b1))) << 32)
					} else {
						ymms[reg][lane] = uint64(uint32(max(a0, b0))) | (uint64(uint32(max(a1, b1))) << 32)
					}
				}
				ymmDirty = true
			case mmmmm == vexMap0F38 && w == 0 && vvvv == 0 && l == 1 && pp == vexPP66 && (op == 0x33 || op == 0x31): // VPMOVZXWD / VPMOVZXBD
				mod := modrm >> 6
				var src [16]byte
				if mod == 3 {
					binary.LittleEndian.PutUint64(src[0:8], ymms[rm][0])
					binary.LittleEndian.PutUint64(src[8:16], ymms[rm][1])
				} else {
					sib := code[pc+5]
					nextPC = pc + 6
					idx := (rexX << 3) | ((sib >> 3) & 7)
					base := (rexB << 3) | (sib & 7)
					addr := regs[base] + (regs[idx] << (sib >> 6))
					nBytes := 8
					if op == 0x33 {
						nBytes = 16
					}
					if met != nil {
						met.MemLoads++
					}
					for bi := range nBytes {
						bVal, err := m.readU8(addr + uint64(bi))
						if err != nil {
							return err
						}
						src[bi] = bVal
					}
				}
				for lane := range 4 {
					var d0, d1 uint32
					if op == 0x33 {
						d0 = uint32(binary.LittleEndian.Uint16(src[lane*4 : lane*4+2]))
						d1 = uint32(binary.LittleEndian.Uint16(src[lane*4+2 : lane*4+4]))
					} else {
						d0 = uint32(src[lane*2])
						d1 = uint32(src[lane*2+1])
					}
					ymms[reg][lane] = uint64(d0) | (uint64(d1) << 32)
				}
				ymmDirty = true
			case mmmmm == vexMap0F && w == 0 && l == 1 && pp == vexPP66 && op == 0x72: // VPSRLD imm
				imm := code[pc+5] & 31
				nextPC = pc + 6
				for lane := range 4 {
					d0 := uint32(ymms[rm][lane]) >> imm
					d1 := uint32(ymms[rm][lane]>>32) >> imm
					ymms[vvvv][lane] = uint64(d0) | (uint64(d1) << 32)
				}
				ymmDirty = true
			case mmmmm == vexMap0F && w == 0 && pp == vexPP66 &&
				(op == 0xD4 || op == 0xFB || op == 0xFE || op == 0xFA || op == 0xDB || op == 0xDF ||
					op == 0xEB || op == 0xEF || op == 0xF4 || op == 0x76 || op == 0x66): // VPADD/SUB/AND/OR/XOR/PMULUDQ/CMP*D
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(vvvv); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				lanes := 2
				if l == 1 {
					lanes = 4
				}
				for lane := range lanes {
					a, b := ymms[vvvv][lane], ymms[rm][lane]
					switch op {
					case 0xD4:
						ymms[reg][lane] = a + b
					case 0xFB:
						ymms[reg][lane] = a - b
					case 0xDB:
						ymms[reg][lane] = a & b
					case 0xDF:
						ymms[reg][lane] = (^a) & b
					case 0xEB:
						ymms[reg][lane] = a | b
					case 0xEF:
						ymms[reg][lane] = a ^ b
					case 0xF4:
						ymms[reg][lane] = uint64(uint32(a)) * uint64(uint32(b))
					case 0xFE: // VPADDD
						ymms[reg][lane] = uint64(uint32(a)+uint32(b)) | (uint64(uint32(a>>32)+uint32(b>>32)) << 32)
					case 0xFA: // VPSUBD
						ymms[reg][lane] = uint64(uint32(a)-uint32(b)) | (uint64(uint32(a>>32)-uint32(b>>32)) << 32)
					case 0x76: // VPCMPEQD
						var out uint64
						if uint32(a) == uint32(b) {
							out |= 0xFFFFFFFF
						}
						if uint32(a>>32) == uint32(b>>32) {
							out |= 0xFFFFFFFF << 32
						}
						ymms[reg][lane] = out
					case 0x66: // VPCMPGTD
						var out uint64
						if int32(a) > int32(b) {
							out |= 0xFFFFFFFF
						}
						if int32(a>>32) > int32(b>>32) {
							out |= 0xFFFFFFFF << 32
						}
						ymms[reg][lane] = out
					default:
						return fmt.Errorf("unsupported AVX2 0F op %#x", op)
					}
				}
				if l == 1 {
					ymmDirty = true
				} else {
					ymms[reg][2], ymms[reg][3] = 0, 0
				}
			case mmmmm == vexMap0F38 && w == 0 && l == 1 && pp == vexPP66 && (op == 0x29 || op == 0x37): // VPCMPEQQ / VPCMPGTQ
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(vvvv); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				for lane := range 4 {
					a, b := ymms[vvvv][lane], ymms[rm][lane]
					match := false
					if op == 0x29 {
						match = a == b
					} else {
						match = int64(a) > int64(b)
					}
					if match {
						ymms[reg][lane] = ^uint64(0)
					} else {
						ymms[reg][lane] = 0
					}
				}
				ymmDirty = true
			case mmmmm == vexMap0F3A && w == 0 && l == 1 && pp == vexPP66 && (op == 0x4C || op == 0x4B): // VPBLENDVB / VBLENDVPD
				imm := code[pc+5]
				nextPC = pc + 6
				maskReg := imm >> 4
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(vvvv); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				if err := checkYMM(maskReg); err != nil {
					return err
				}
				if op == 0x4B {
					for lane := range 4 {
						if (ymms[maskReg][lane] >> 63) != 0 {
							ymms[reg][lane] = ymms[rm][lane]
						} else {
							ymms[reg][lane] = ymms[vvvv][lane]
						}
					}
				} else {
					for lane := range 4 {
						var out uint64
						a, b, mk := ymms[vvvv][lane], ymms[rm][lane], ymms[maskReg][lane]
						for bi := range 8 {
							sh := uint(bi * 8)
							if ((mk >> sh) & 0x80) != 0 {
								out |= ((b >> sh) & 0xFF) << sh
							} else {
								out |= ((a >> sh) & 0xFF) << sh
							}
						}
						ymms[reg][lane] = out
					}
				}
				ymmDirty = true
			case mmmmm == vexMap0F3A && w == 0 && l == 1 && pp == vexPP66 && op == 0x39: // VEXTRACTI128
				imm := code[pc+5]
				nextPC = pc + 6
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				if imm == 0 {
					ymms[rm] = [4]uint64{ymms[reg][0], ymms[reg][1], 0, 0}
				} else {
					ymms[rm] = [4]uint64{ymms[reg][2], ymms[reg][3], 0, 0}
				}
				ymmDirty = true
			case mmmmm == vexMap0F && w == 0 && l == 0 && pp == vexPP66 && op == 0x6D: // VPUNPCKHQDQ xmm
				if err := checkYMM(reg); err != nil {
					return err
				}
				if err := checkYMM(vvvv); err != nil {
					return err
				}
				if err := checkYMM(rm); err != nil {
					return err
				}
				ymms[reg] = [4]uint64{ymms[vvvv][1], ymms[rm][1], 0, 0}
			case mmmmm == vexMap0F && w == 0 && pp == vexPPNone && op == 0x41: // KANDW
				kmasks[reg&7] = kmasks[vvvv&7] & kmasks[rm&7]
			case mmmmm == vexMap0F && w == 0 && pp == vexPPNone && op == 0x45: // KORW
				kmasks[reg&7] = kmasks[vvvv&7] | kmasks[rm&7]
			case mmmmm == vexMap0F && w == 0 && pp == vexPPNone && op == 0x44: // KNOTW
				kmasks[reg&7] = ^kmasks[rm&7]
			case mmmmm == vexMap0F && w == 0 && pp == vexPPNone && op == 0x98: // KORTESTW
				orVal := kmasks[reg&7] | kmasks[rm&7]
				fl = x64Flags{zf: orVal == 0, cf: orVal == 0xFFFF}
			case mmmmm == vexMap0F && w == 0 && pp == vexPPNone && op == 0x93: // KMOVW r32, k
				if err := checkAllowed(reg); err != nil {
					return err
				}
				regs[reg] = uint64(kmasks[rm&7])
			case mmmmm == vexMap0F && w == 0 && pp == vexPPNone && op == 0x92: // KMOVW k, r32
				if err := checkAllowed(rm); err != nil {
					return err
				}
				kmasks[reg&7] = uint16(regs[rm])
			default:
				return fmt.Errorf("unsupported VEX3 map=%d w=%d l=%d pp=%d op=%#x at pc=%d", mmmmm, w, l, pp, op, pc)
			}
			pc = nextPC
			continue
		}
		if b0 == 0xE9 {
			rel := int32(binary.LittleEndian.Uint32(code[pc+1 : pc+5]))
			pc = pc + 5 + int(rel)
			continue
		}
		if b0 == 0x0F && code[pc+1] >= 0x80 && code[pc+1] <= 0x8F {
			cond := code[pc+1] & 0x0F
			rel := int32(binary.LittleEndian.Uint32(code[pc+2 : pc+6]))
			if fl.eval(cond) {
				pc = pc + 6 + int(rel)
			} else {
				pc += 6
			}
			continue
		}
		if b0 < 0x40 || b0 > 0x4F {
			return fmt.Errorf("unexpected opcode byte %#x at pc=%d", b0, pc)
		}
		rexR := (b0 >> 2) & 1
		rexX := (b0 >> 1) & 1
		rexB := b0 & 1
		op := code[pc+1]
		pos := pc + 2

		if op >= 0xB8 && op <= 0xBF {
			rd := (rexB << 3) | (op - 0xB8)
			if err := checkAllowed(rd); err != nil {
				return err
			}
			regs[rd] = binary.LittleEndian.Uint64(code[pos : pos+8])
			pc = pos + 8
			continue
		}
		if op == 0x0F {
			op2 := code[pos]
			if op2 >= 0xC8 && op2 <= 0xCF { // BSWAP rd
				rd := (rexB << 3) | (op2 - 0xC8)
				if err := checkAllowed(rd); err != nil {
					return err
				}
				if (b0 & 0x08) != 0 {
					regs[rd] = bits.ReverseBytes64(regs[rd])
				} else {
					regs[rd] = uint64(bits.ReverseBytes32(uint32(regs[rd])))
				}
				pc = pos + 1
				continue
			}
			modrm := code[pos+1]
			mod := modrm >> 6
			reg := (rexR << 3) | ((modrm >> 3) & 7)
			rm := (rexB << 3) | (modrm & 7)
			if (op2 == 0xB6 || op2 == 0xB7) && mod == 0 && (modrm&7) == 4 { // MOVZX r64, byte/word [base+idx*scale]
				sib := code[pos+2]
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				scale := uint(sib >> 6)
				if err := checkAllowed(reg); err != nil {
					return err
				}
				if err := checkAllowed(base); err != nil {
					return err
				}
				if err := checkAllowed(idx); err != nil {
					return err
				}
				addr := regs[base] + (regs[idx] << scale)
				if op2 == 0xB6 {
					bv, err := m.readU8(addr)
					if err != nil {
						return err
					}
					regs[reg] = uint64(bv)
				} else {
					hv, err := m.readU16(addr)
					if err != nil {
						return err
					}
					regs[reg] = uint64(hv)
				}
				pc = pos + 3
				continue
			}
			if op2 == 0x18 { // PREFETCHT0 [base + idx*8]
				sib := code[pos+2]
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				scale := uint(sib >> 6)
				if mod != 0 || reg != 1 || (modrm&7) != 4 || scale != 3 {
					return fmt.Errorf("sandbox trap: invalid PREFETCHT0 mod=%d ext=%d scale=%d at pc=%d", mod, reg, scale, pc)
				}
				if err := checkAllowed(base); err != nil {
					return err
				}
				if err := checkAllowed(idx); err != nil {
					return err
				}
				addr := regs[base] + (regs[idx] << scale)
				if _, err := m.readU64(addr); err != nil {
					return fmt.Errorf("PREFETCHT0 OOB at pc=%d: %w", pc, err)
				}
				pc = pos + 3
				continue
			}
			if err := checkAllowed(reg); err != nil {
				return err
			}
			if err := checkAllowed(rm); err != nil {
				return err
			}
			switch {
			case op2 == 0xAF: // IMUL
				regs[reg] = uint64(int64(regs[reg]) * int64(regs[rm]))
			case op2 == 0xB6: // MOVZX r32, r8
				regs[reg] = uint64(byte(regs[rm]))
			case op2 >= 0x40 && op2 <= 0x4F: // CMOVcc
				if fl.eval(op2 & 0x0F) {
					regs[reg] = regs[rm]
				}
			case op2 >= 0x90 && op2 <= 0x9F: // SETcc
				var v uint64
				if fl.eval(op2 & 0x0F) {
					v = 1
				}
				regs[rm] = (regs[rm] &^ 0xFF) | v
			default:
				return fmt.Errorf("unsupported 0F %#x", op2)
			}
			pc = pos + 2
			continue
		}
		modrm := code[pos]
		pos++
		mod := modrm >> 6
		reg := (rexR << 3) | ((modrm >> 3) & 7)
		rm := (rexB << 3) | (modrm & 7)
		isSIB := (op == 0x8B || op == 0x89 || op == 0x8D) && (mod == 0 || mod == 2) && (modrm&7) == 4
		if !isSIB {
			if err := checkAllowed(rm); err != nil {
				return err
			}
		}
		switch op {
		case 0x01:
			a, b := regs[rm], regs[reg]
			fl.setAdd(a, b)
			regs[rm] = a + b
		case 0x09:
			v := regs[rm] | regs[reg]
			fl.setLogic(v)
			regs[rm] = v
		case 0x21:
			v := regs[rm] & regs[reg]
			fl.setLogic(v)
			regs[rm] = v
		case 0x29:
			a, b := regs[rm], regs[reg]
			fl.setSub(a, b)
			regs[rm] = a - b
		case 0x31:
			v := regs[rm] ^ regs[reg]
			fl.setLogic(v)
			regs[rm] = v
		case 0x39:
			fl.setSub(regs[rm], regs[reg])
		case 0x85:
			fl.setLogic(regs[rm] & regs[reg])
		case 0x81:
			sub := (modrm >> 3) & 7
			imm := uint64(int64(int32(binary.LittleEndian.Uint32(code[pos : pos+4]))))
			pos += 4
			switch sub {
			case 0:
				fl.setAdd(regs[rm], imm)
				regs[rm] += imm
			case 5:
				fl.setSub(regs[rm], imm)
				regs[rm] -= imm
			case 7:
				fl.setSub(regs[rm], imm)
			default:
				return fmt.Errorf("unsupported 0x81 /%d", sub)
			}
		case 0x83:
			sub := (modrm >> 3) & 7
			imm := uint64(int64(int8(code[pos])))
			pos++
			switch sub {
			case 0:
				fl.setAdd(regs[rm], imm)
				regs[rm] += imm
			case 5:
				fl.setSub(regs[rm], imm)
				regs[rm] -= imm
			case 7:
				fl.setSub(regs[rm], imm)
			default:
				return fmt.Errorf("unsupported 0x83 /%d", sub)
			}
		case 0x69, 0x6B: // IMUL r64, r64, imm32 / imm8
			if err := checkAllowed(reg); err != nil {
				return err
			}
			var imm int64
			if op == 0x69 {
				imm = int64(int32(binary.LittleEndian.Uint32(code[pos : pos+4])))
				pos += 4
			} else {
				imm = int64(int8(code[pos]))
				pos++
			}
			regs[reg] = uint64(int64(regs[rm]) * imm)
		case 0x8D: // LEA r64, [base + idx*scale + disp]
			if err := checkAllowed(reg); err != nil {
				return err
			}
			var addr uint64
			if (mod == 0 || mod == 2) && (modrm&7) == 4 {
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				scale := uint(sib >> 6)
				addr = regs[base] + (regs[idx] << scale)
				if mod == 2 {
					addr += uint64(int64(int32(binary.LittleEndian.Uint32(code[pos : pos+4]))))
					pos += 4
				}
			} else if mod == 1 {
				addr = uint64(int64(regs[rm]) + int64(int8(code[pos])))
				pos++
			} else if mod == 2 {
				addr = uint64(int64(regs[rm]) + int64(int32(binary.LittleEndian.Uint32(code[pos:pos+4]))))
				pos += 4
			}
			regs[reg] = addr
		case 0xC1:
			sh := uint(code[pos] & 63)
			pos++
			sub := (modrm >> 3) & 7
			if sub == 4 {
				regs[rm] <<= sh
			} else if sub == 5 {
				regs[rm] >>= sh
			} else {
				regs[rm] = uint64(int64(regs[rm]) >> sh)
			}
		case 0xD3:
			sh := uint(regs[x64RCX] & 63)
			sub := (modrm >> 3) & 7
			if sub == 4 {
				regs[rm] <<= sh
			} else if sub == 5 {
				regs[rm] >>= sh
			} else {
				regs[rm] = uint64(int64(regs[rm]) >> sh)
			}
		case 0xF7:
			sub := (modrm >> 3) & 7
			if sub == 0 {
				imm := uint64(int64(int32(binary.LittleEndian.Uint32(code[pos : pos+4]))))
				pos += 4
				fl.setLogic(regs[rm] & imm)
			} else if sub == 3 {
				a := regs[rm]
				fl.setSub(0, a)
				regs[rm] = 0 - a
			} else if sub == 5 {
				if err := checkAllowed(x64RAX); err != nil {
					return err
				}
				if err := checkAllowed(x64RDX); err != nil {
					return err
				}
				x := int64(regs[x64RAX])
				y := int64(regs[rm])
				hi, lo := bits.Mul64(uint64(x), uint64(y))
				if x < 0 {
					hi -= uint64(y)
				}
				if y < 0 {
					hi -= uint64(x)
				}
				regs[x64RAX] = lo
				regs[x64RDX] = hi
			} else {
				return fmt.Errorf("unsupported 0xF7 /%d", sub)
			}
		case 0x8B, 0x89:
			if err := checkAllowed(reg); err != nil {
				return err
			}
			if mod == 3 {
				if op == 0x8B {
					regs[reg] = regs[rm]
				} else {
					regs[rm] = regs[reg]
				}
			} else if mod == 2 {
				disp := int64(int32(binary.LittleEndian.Uint32(code[pos : pos+4])))
				pos += 4
				addr := uint64(int64(regs[rm]) + disp)
				if op == 0x8B {
					if met != nil {
						met.MemLoads++
					}
					v, err := m.readU64(addr)
					if err != nil {
						return err
					}
					regs[reg] = v
				} else {
					if met != nil {
						met.MemStore++
					}
					if err := m.writeU64(addr, regs[reg]); err != nil {
						return err
					}
				}
			} else if mod == 0 && (modrm&7) == 4 {
				sib := code[pos]
				pos++
				base := (rexB << 3) | (sib & 7)
				idx := (rexX << 3) | ((sib >> 3) & 7)
				if err := checkAllowed(base); err != nil {
					return err
				}
				if err := checkAllowed(idx); err != nil {
					return err
				}
				scale := uint(sib >> 6)
				addr := regs[base] + (regs[idx] << scale)
				if op == 0x8B {
					if met != nil {
						met.MemLoads++
					}
					if scale == 2 && (b0&0x08) == 0 {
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
				} else if scale == 2 {
					if met != nil {
						met.MemStore++
					}
					if err := m.writeU32(addr, uint32(regs[reg])); err != nil {
						return err
					}
				} else {
					if met != nil {
						met.MemStore++
					}
					if err := m.writeU64(addr, regs[reg]); err != nil {
						return err
					}
				}
			} else {
				return fmt.Errorf("unsupported MOV mod=%d", mod)
			}
		default:
			return fmt.Errorf("unsupported opcode %#x", op)
		}
		pc = pos
	}
}

func TestAMD64EmulatorDifferentialFuzz20000(t *testing.T) {
	rng := rand.New(rand.NewPCG(2026, 7777))
	const maxRows = 1024
	var cols [MaxCols][]int64
	var nulls [MaxCols][]uint64
	edgeVals := []int64{0, 1, -1, 2, 7, 63, 64, -64, 100, -100, math.MinInt64, math.MaxInt64}
	needWords := (maxRows + 63) >> 6
	for c := range MaxCols {
		cols[c] = make([]int64, maxRows)
		nulls[c] = make([]uint64, needWords)
		for r := range maxRows {
			if rng.IntN(5) == 0 {
				cols[c][r] = edgeVals[rng.IntN(len(edgeVals))]
			} else {
				cols[c][r] = rng.Int64N(200) - 50
			}
			if rng.IntN(6) == 0 {
				nulls[c][r>>6] |= 1 << (uint(r) & 63)
			}
		}
	}

	rowSchedule := []int{0, 1, 2, 3, 4, 7, 63, 64, 65, 1024}
	idxA, idxB := make([]uint32, maxRows), make([]uint32, maxRows)
	gSumA, gCntA := make([]int64, 64), make([]uint64, 64)
	gSumB, gCntB := make([]int64, 64), make([]uint64, 64)
	gMinA, gMaxA := make([]int64, 64), make([]int64, 64)
	gMinB, gMaxB := make([]int64, 64), make([]int64, 64)

	for iter := range scaleRaceIters(10000) {
		p := genRandomProgram(rng)
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatalf("iter %d VerifyIR: %v", iter, err)
		}
		codeNull, err := vp.EmitAMD64()
		if err != nil {
			t.Fatalf("iter %d EmitAMD64: %v", iter, err)
		}
		codeNoNull, err := vp.EmitAMD64NoNull()
		if err != nil {
			t.Fatalf("iter %d EmitAMD64NoNull: %v", iter, err)
		}
		rows := rowSchedule[iter%len(rowSchedule)]
		for pass := range 2 {
			inA := EvalInput{RowCount: rows, RowBase: iter & 255, Cols: cols, OutIndices: idxA, GroupSums: gSumA, GroupCounts: gCntA, GroupMins: gMinA, GroupMaxs: gMaxA}
			inB := EvalInput{RowCount: rows, RowBase: iter & 255, Cols: cols, OutIndices: idxB, GroupSums: gSumB, GroupCounts: gCntB, GroupMins: gMinB, GroupMaxs: gMaxB}
			code := codeNoNull
			if pass == 1 {
				code = codeNull
				for c := range p.NumCols {
					if rng.IntN(2) == 0 {
						inA.ColNulls[c] = nulls[c]
						inB.ColNulls[c] = nulls[c]
					}
				}
			}
			if p.Sink == SinkGroupCodeSum || p.Sink == SinkGroupMinMaxSumCount {
				clear(gSumA[:p.MaxGroups])
				clear(gCntA[:p.MaxGroups])
				clear(gSumB[:p.MaxGroups])
				clear(gCntB[:p.MaxGroups])
				clear(gMinA[:p.MaxGroups])
				clear(gMaxA[:p.MaxGroups])
				clear(gMinB[:p.MaxGroups])
				clear(gMaxB[:p.MaxGroups])
			}
			var resA, resB EvalResult
			if err := EvalInterpreted(p, &inA, &resA); err != nil {
				t.Fatalf("iter %d pass %d interp: %v", iter, pass, err)
			}
			mem := newEmuMem(p, &inB, &resB)
			if err := runAMD64Emu(code, mem); err != nil {
				t.Fatalf("iter %d pass %d emu trap (rows=%d sink=%d): %v", iter, pass, rows, p.Sink, err)
			}
			mem.syncResult(&resB)
			if resA != resB {
				t.Fatalf("iter %d pass %d rows=%d sink=%d filt=%d val=%d mismatch:\n  nodes=%+v\n  spill[0..20]=%v\n  interp=%+v\n  emu=%+v", iter, pass, rows, p.Sink, p.FilterNode, p.ValueNode, p.Nodes, mem.spill[:len(p.Nodes)], resA, resB)
			}
			if p.Sink == SinkFilterIndices && !slices.Equal(idxA[:resA.Count], idxB[:resB.Count]) {
				t.Fatalf("iter %d pass %d filter indices mismatch", iter, pass)
			}
			if (p.Sink == SinkGroupCodeSum || p.Sink == SinkGroupMinMaxSumCount) &&
				(!slices.Equal(gSumA[:p.MaxGroups], gSumB[:p.MaxGroups]) || !slices.Equal(gCntA[:p.MaxGroups], gCntB[:p.MaxGroups])) {
				t.Fatalf("iter %d pass %d group sum/count mismatch", iter, pass)
			}
			if p.Sink == SinkGroupMinMaxSumCount &&
				(!slices.Equal(gMinA[:p.MaxGroups], gMinB[:p.MaxGroups]) || !slices.Equal(gMaxA[:p.MaxGroups], gMaxB[:p.MaxGroups])) {
				t.Fatalf("iter %d pass %d group min/max mismatch", iter, pass)
			}
		}
	}
	t.Logf("20,000 AMD64 emulated executions (10k nullable + 10k 4x-unrolled NOT-NULL) passed 100%%")
}

func TestAMD64VerifierNegativeSecurity(t *testing.T) {
	cases := []struct {
		name string
		code []byte
	}{
		{"syscall", []byte{0x0F, 0x05, 0xC3}},
		{"int80", []byte{0xCD, 0x80, 0xC3}},
		{"call_rel32", []byte{0xE8, 0, 0, 0, 0, 0xC3}},
		{"indirect_jmp_rax", []byte{0xFF, 0xE0, 0xC3}},
		{"write_r14_g", []byte{0x49, 0xC7, 0xC6, 0, 0, 0, 0, 0xC3}},
		{"mov_r14_imm64", []byte{0x49, 0xBE, 0, 0, 0, 0, 0, 0, 0, 0, 0xC3}},
		{"mov_rbp_imm64", []byte{0x48, 0xBD, 0, 0, 0, 0, 0, 0, 0, 0, 0xC3}},
		{"mov_rsp_imm64", []byte{0x48, 0xBC, 0, 0, 0, 0, 0, 0, 0, 0, 0xC3}},
		{"missing_ret", []byte{0x48, 0x31, 0xC0}},
		{"empty", nil},
	}
	for _, tc := range cases {
		if err := VerifyAMD64Code(tc.code); err == nil {
			t.Errorf("VerifyAMD64Code(%s) unexpectedly accepted %x", tc.name, tc.code)
		}
	}
}

func TestAMD64AVX2ExpandedOps(t *testing.T) {
	const maxRows = 69
	var cols [MaxCols][]int64
	edge := []int64{math.MinInt64, math.MinInt64 + 1, -100, -1, 0, 1, 42, math.MaxInt64 - 1, math.MaxInt64}
	for c := range 2 {
		cols[c] = make([]int64, maxRows)
		for r := range maxRows {
			if r < len(edge) {
				cols[c][r] = edge[(r+c*3)%len(edge)]
			} else {
				cols[c][r] = int64((r*53+c*19)%200) - 100
			}
		}
	}

	progs := []struct {
		name string
		p    *Program
	}{
		{"neg_sum", &Program{NumCols: 1, FilterNode: -1, ValueNode: 1, Sink: SinkSumI64, Nodes: []Node{ColRef(0), Unary(OpNeg, 0)}}},
		{"coalesce_sum", &Program{NumCols: 2, FilterNode: -1, ValueNode: 2, Sink: SinkSumI64, Nodes: []Node{ColRef(0), ColRef(1), Binary(OpCoalesce, 0, 1)}}},
		{"ne_count", &Program{NumCols: 2, FilterNode: 2, ValueNode: -1, Sink: SinkCount, Nodes: []Node{ColRef(0), ColRef(1), Binary(OpNe, 0, 1)}}},
		{"distinct_sum", &Program{NumCols: 2, FilterNode: 2, ValueNode: 0, Sink: SinkSumI64, Nodes: []Node{ColRef(0), ColRef(1), Binary(OpIsDistinctFrom, 0, 1)}}},
		{"lt_count", &Program{NumCols: 2, FilterNode: 2, ValueNode: -1, Sink: SinkCount, Nodes: []Node{ColRef(0), ColRef(1), Binary(OpLt, 0, 1)}}},
		{"le_sum", &Program{NumCols: 2, FilterNode: 2, ValueNode: 1, Sink: SinkSumI64, Nodes: []Node{ColRef(0), ColRef(1), Binary(OpLe, 0, 1)}}},
		{"ge_count", &Program{NumCols: 2, FilterNode: 2, ValueNode: -1, Sink: SinkCount, Nodes: []Node{ColRef(0), ColRef(1), Binary(OpGe, 0, 1)}}},
		{"not_eq_sum", &Program{NumCols: 2, FilterNode: 3, ValueNode: 0, Sink: SinkSumI64, Nodes: []Node{ColRef(0), ColRef(1), Binary(OpEq, 0, 1), Unary(OpNot, 2)}}},
	}

	for _, tc := range progs {
		vp, err := VerifyIR(tc.p)
		if err != nil {
			t.Fatalf("%s VerifyIR: %v", tc.name, err)
		}
		if !vp.EligibleForAMD64AVX2() {
			t.Fatalf("%s expected EligibleForAMD64AVX2", tc.name)
		}
		code, err := vp.EmitAMD64AVX2()
		if err != nil {
			t.Fatalf("%s EmitAMD64AVX2: %v", tc.name, err)
		}
		for _, rows := range []int{0, 1, 2, 3, 4, 5, 17, 65, maxRows} {
			in := EvalInput{RowCount: rows, Cols: cols}
			var want, got EvalResult
			if err := EvalInterpreted(tc.p, &in, &want); err != nil {
				t.Fatalf("%s rows=%d interp: %v", tc.name, rows, err)
			}
			mem := newEmuMem(tc.p, &in, &got)
			if err := runAMD64Emu(code, mem); err != nil {
				t.Fatalf("%s rows=%d emu: %v", tc.name, rows, err)
			}
			mem.syncResult(&got)
			if got != want {
				t.Fatalf("%s rows=%d mismatch: got=%+v want=%+v", tc.name, rows, got, want)
			}
		}
	}
}

func TestAMD64ParamsParity(t *testing.T) {
	const maxRows = 65
	var cols [MaxCols][]int64
	var f64Cols [MaxCols][]float64
	var nulls [MaxCols][]uint64
	iEdges := []int64{math.MinInt64, -100, -1, 0, 1, 10, 42, math.MaxInt64}
	fEdges := []float64{0.0, math.Copysign(0, -1), -3.5, 1.25, 10.0, math.Inf(-1), math.Inf(1), math.NaN()}
	for c := range 3 {
		cols[c] = make([]int64, maxRows)
		f64Cols[c] = make([]float64, maxRows)
		nulls[c] = make([]uint64, (maxRows+63)>>6)
		for r := range maxRows {
			cols[c][r] = iEdges[(r+c*3)%len(iEdges)]
			f64Cols[c][r] = fEdges[(r+c*2)%len(fEdges)]
			if (r+c)%7 == 0 {
				nulls[c][r>>6] |= 1 << uint(r&63)
			}
		}
	}
	paramSets := []struct {
		i [MaxParams]int64
		f [MaxParams]float64
	}{
		{i: [MaxParams]int64{10, -5, 42, math.MinInt64, math.MaxInt64}, f: [MaxParams]float64{0, 1.5, -2.5, math.Inf(1)}},
		{i: [MaxParams]int64{-1, 100, 0, 7, -99}, f: [MaxParams]float64{0, -0.5, 10.0, math.NaN()}},
	}
	rowCounts := []int{0, 1, 2, 3, 4, 5, 17, 65}

	intProg := &Program{
		NumCols:    2,
		FilterNode: 2,
		ValueNode:  4,
		Sink:       SinkSumI64,
		Nodes: []Node{
			ColRef(0),
			ParamI64(0),
			Binary(OpGt, 0, 1),
			ParamI64(1),
			Binary(OpAdd, 0, 3),
		},
	}
	vpI, err := VerifyIR(intProg)
	if err != nil {
		t.Fatalf("VerifyIR intProg: %v", err)
	}
	codeIScalar, err := vpI.EmitAMD64()
	if err != nil {
		t.Fatalf("EmitAMD64: %v", err)
	}
	codeINoNull, err := vpI.EmitAMD64NoNull()
	if err != nil {
		t.Fatalf("EmitAMD64NoNull: %v", err)
	}
	codeIAVX2, err := vpI.EmitAMD64AVX2()
	if err != nil {
		t.Fatalf("EmitAMD64AVX2: %v", err)
	}
	for psIdx, ps := range paramSets {
		for _, rows := range rowCounts {
			for _, withNulls := range []bool{false, true} {
				in := EvalInput{RowCount: rows, Cols: cols, ParamsI64: ps.i}
				if withNulls {
					in.ColNulls[0] = nulls[0]
				}
				var want EvalResult
				if err := EvalInterpreted(intProg, &in, &want); err != nil {
					t.Fatalf("interp: %v", err)
				}
				codes := []struct {
					name string
					code []byte
				}{{"scalar", codeIScalar}}
				if !withNulls {
					codes = append(codes, struct {
						name string
						code []byte
					}{"nonull", codeINoNull}, struct {
						name string
						code []byte
					}{"avx2", codeIAVX2})
				}
				for _, cc := range codes {
					var got EvalResult
					mem := newEmuMem(intProg, &in, &got)
					if err := runAMD64Emu(cc.code, mem); err != nil {
						t.Fatalf("intProg %s ps=%d rows=%d nulls=%v emu: %v", cc.name, psIdx, rows, withNulls, err)
					}
					mem.syncResult(&got)
					if got != want {
						t.Fatalf("intProg %s ps=%d rows=%d nulls=%v got=%+v want=%+v", cc.name, psIdx, rows, withNulls, got, want)
					}
				}
			}
		}
	}

	f64Prog := &Program{
		NumCols:    1,
		FilterNode: 2,
		ValueNode:  4,
		Sink:       SinkSumF64,
		Nodes: []Node{
			F64ColRef(0),
			ParamF64(1),
			Binary(OpF64Gt, 0, 1),
			ParamF64(2),
			Binary(OpF64Add, 0, 3),
		},
	}
	vpF, err := VerifyIR(f64Prog)
	if err != nil {
		t.Fatalf("VerifyIR f64Prog: %v", err)
	}
	codeFScalar, err := vpF.EmitAMD64F64()
	if err != nil {
		t.Fatalf("EmitAMD64F64: %v", err)
	}
	codeFAVX2, err := vpF.EmitAMD64F64AVX2()
	if err != nil {
		t.Fatalf("EmitAMD64F64AVX2: %v", err)
	}
	for psIdx, ps := range paramSets {
		for _, rows := range rowCounts {
			for _, withNulls := range []bool{false, true} {
				in := EvalInput{RowCount: rows, F64Cols: f64Cols, ParamsF64: ps.f}
				if withNulls {
					in.ColNulls[0] = nulls[0]
				}
				var want EvalResult
				if err := EvalInterpreted(f64Prog, &in, &want); err != nil {
					t.Fatalf("f64 interp: %v", err)
				}
				codes := []struct {
					name string
					code []byte
				}{{"f64-scalar", codeFScalar}}
				if !withNulls {
					codes = append(codes, struct {
						name string
						code []byte
					}{"f64-avx2", codeFAVX2})
				}
				for _, cc := range codes {
					var got EvalResult
					mem := newEmuMem(f64Prog, &in, &got)
					if err := runAMD64Emu(cc.code, mem); err != nil {
						t.Fatalf("f64Prog %s ps=%d rows=%d nulls=%v emu: %v", cc.name, psIdx, rows, withNulls, err)
					}
					mem.syncResult(&got)
					if got.Count != want.Count || !f64BitsOrNaNEq(got.SumF64, want.SumF64) {
						t.Fatalf("f64Prog %s ps=%d rows=%d nulls=%v got=%+v want=%+v", cc.name, psIdx, rows, withNulls, got, want)
					}
				}
			}
		}
	}
}

func f64BitsOrNaNEq(a, b float64) bool {
	if math.IsNaN(a) && math.IsNaN(b) {
		return true
	}
	return math.Float64bits(a) == math.Float64bits(b)
}

func TestAMD64HashMinMaxAndTouched(t *testing.T) {
	const maxRows = 65
	var cols [MaxCols][]int64
	var f64Cols [MaxCols][]float64
	var nulls [MaxCols][]uint64
	keys := []int64{0, 1, 2, -1, 100, math.MinInt64, math.MaxInt64, 1, 2, 0, 100}
	vals := []int64{math.MaxInt64, -50, 0, math.MinInt64, 17, 42, -99, 100, -100, 1, 2}
	for c := range 3 {
		cols[c] = make([]int64, maxRows)
		f64Cols[c] = make([]float64, maxRows)
		nulls[c] = make([]uint64, (maxRows+63)>>6)
	}
	for r := range maxRows {
		cols[0][r] = keys[r%len(keys)]
		cols[1][r] = vals[r%len(vals)]
		f64Cols[2][r] = float64(r%10) - 3.0
		if r%9 == 0 {
			nulls[0][r>>6] |= 1 << uint(r&63)
		}
		if r%11 == 0 {
			nulls[1][r>>6] |= 1 << uint(r&63)
		}
	}

	progs := []struct {
		name string
		p    *Program
	}{
		{
			name: "hash_minmax_param_i64",
			p: &Program{
				NumCols:    2,
				GroupCol:   0,
				FilterNode: 3,
				ValueNode:  1,
				Sink:       SinkHashGroupMinMaxSumCount,
				Nodes:      []Node{ColRef(0), ColRef(1), ParamI64(0), Binary(OpGe, 1, 2)},
			},
		},
		{
			name: "hash_minmax_param_f64",
			p: &Program{
				NumCols:    3,
				GroupCol:   0,
				FilterNode: 4,
				ValueNode:  1,
				Sink:       SinkHashGroupMinMaxSumCount,
				Nodes:      []Node{ColRef(0), ColRef(1), F64ColRef(2), ParamF64(1), Binary(OpF64Gt, 2, 3)},
			},
		},
		{
			name: "hash_sum_touched",
			p: &Program{
				NumCols:    2,
				GroupCol:   0,
				FilterNode: -1,
				ValueNode:  1,
				Sink:       SinkHashGroupSum,
				Nodes:      []Node{ColRef(0), ColRef(1)},
			},
		},
	}

	for _, tc := range progs {
		vp, err := VerifyIR(tc.p)
		if err != nil {
			t.Fatalf("%s VerifyIR: %v", tc.name, err)
		}
		code, err := vp.EmitAMD64Hash()
		if err != nil {
			t.Fatalf("%s EmitAMD64Hash: %v", tc.name, err)
		}
		for _, rows := range []int{0, 1, 4, 17, 65} {
			for _, touchedCap := range []int{0, 2, 64} {
				for _, hashCap := range []int{4, 32} {
					inA := EvalInput{
						RowCount:    rows,
						Cols:        cols,
						F64Cols:     f64Cols,
						ColNulls:    nulls,
						ParamsI64:   [MaxParams]int64{-1000},
						ParamsF64:   [MaxParams]float64{0, -1.5},
						HashKeys:    make([]int64, hashCap),
						HashSums:    make([]int64, hashCap),
						HashCounts:  make([]uint64, hashCap),
						HashMins:    make([]int64, hashCap),
						HashMaxs:    make([]int64, hashCap),
						HashTouched: make([]uint32, touchedCap),
					}
					inB := inA
					inB.HashKeys = make([]int64, hashCap)
					inB.HashSums = make([]int64, hashCap)
					inB.HashCounts = make([]uint64, hashCap)
					inB.HashMins = make([]int64, hashCap)
					inB.HashMaxs = make([]int64, hashCap)
					inB.HashTouched = make([]uint32, touchedCap)

					var want, got EvalResult
					if err := EvalInterpreted(tc.p, &inA, &want); err != nil {
						t.Fatalf("%s interp: %v", tc.name, err)
					}
					mem := newEmuMem(tc.p, &inB, &got)
					if err := runAMD64Emu(code, mem); err != nil {
						t.Fatalf("%s rows=%d tcap=%d hcap=%d emu: %v", tc.name, rows, touchedCap, hashCap, err)
					}
					mem.syncResult(&got)
					if got != want {
						t.Fatalf("%s rows=%d tcap=%d hcap=%d res mismatch:\n got=%+v\nwant=%+v", tc.name, rows, touchedCap, hashCap, got, want)
					}
					if !slices.Equal(inB.HashKeys, inA.HashKeys) ||
						!slices.Equal(inB.HashSums, inA.HashSums) ||
						!slices.Equal(inB.HashCounts, inA.HashCounts) ||
						!slices.Equal(inB.HashTouched, inA.HashTouched) {
						t.Fatalf("%s rows=%d tcap=%d hcap=%d hash table mismatch", tc.name, rows, touchedCap, hashCap)
					}
					if tc.p.Sink == SinkHashGroupMinMaxSumCount &&
						(!slices.Equal(inB.HashMins, inA.HashMins) || !slices.Equal(inB.HashMaxs, inA.HashMaxs)) {
						t.Fatalf("%s rows=%d tcap=%d hcap=%d hash min/max mismatch", tc.name, rows, touchedCap, hashCap)
					}
				}
			}
		}
	}
}

func TestAMD64MultiAggParity(t *testing.T) {
	const maxRows = 65
	var cols [MaxCols][]int64
	var f64Cols [MaxCols][]float64
	var nulls [MaxCols][]uint64
	iEdges := []int64{math.MinInt64, -50, -1, 0, 1, 17, math.MaxInt64}
	fEdges := []float64{math.Copysign(0, -1), 0.0, -3.25, 2.5, 1e6, math.Inf(-1), math.Inf(1), math.NaN()}
	for c := range 2 {
		cols[c] = make([]int64, maxRows)
		f64Cols[c] = make([]float64, maxRows)
		nulls[c] = make([]uint64, (maxRows+63)>>6)
		for r := range maxRows {
			cols[c][r] = iEdges[(r+c*2)%len(iEdges)]
			f64Cols[c][r] = fEdges[(r+c*3)%len(fEdges)]
			if (r+c)%4 == 0 {
				nulls[c][r>>6] |= 1 << uint(r&63)
			}
		}
	}

	p := &Program{
		NumCols:    2,
		FilterNode: -1,
		ValueNode:  -1,
		Sink:       SinkMultiAgg,
		Nodes: []Node{
			ColRef(0),
			F64ColRef(1),
			ParamI64(0),
			Binary(OpAdd, 0, 2),
			Unary(OpI64ToF64, 0),
			ParamF64(1),
			Binary(OpF64Add, 1, 5),
		},
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggCount, ValueNode: 0},
			{Op: AggSumI64, ValueNode: 3},
			{Op: AggMinI64, ValueNode: 0},
			{Op: AggMaxI64, ValueNode: 0},
			{Op: AggSumF64, ValueNode: 6},
			{Op: AggMinF64, ValueNode: 1},
			{Op: AggMaxF64, ValueNode: 4},
		},
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatalf("VerifyIR: %v", err)
	}
	code, err := vp.EmitAMD64MultiAgg()
	if err != nil {
		t.Fatalf("EmitAMD64MultiAgg: %v", err)
	}
	allNull := make([]uint64, (maxRows+63)>>6)
	for i := range allNull {
		allNull[i] = ^uint64(0)
	}
	for _, rows := range []int{0, 1, 2, 3, 4, 5, 17, 65} {
		for mode := range 3 {
			in := EvalInput{
				RowCount:  rows,
				Cols:      cols,
				F64Cols:   f64Cols,
				ParamsI64: [MaxParams]int64{3},
				ParamsF64: [MaxParams]float64{0, 1.5},
			}
			if mode == 1 {
				in.ColNulls = nulls
			} else if mode == 2 {
				in.ColNulls[0] = allNull
				in.ColNulls[1] = allNull
			}
			var want, got EvalResult
			if err := EvalInterpreted(p, &in, &want); err != nil {
				t.Fatalf("interp: %v", err)
			}
			mem := newEmuMem(p, &in, &got)
			if err := runAMD64Emu(code, mem); err != nil {
				t.Fatalf("rows=%d mode=%d emu: %v", rows, mode, err)
			}
			mem.syncResult(&got)
			if got.Count != want.Count {
				t.Fatalf("rows=%d mode=%d count got=%d want=%d", rows, mode, got.Count, want.Count)
			}
			for ai, a := range p.Aggs {
				ga, wa := got.AggResults[ai], want.AggResults[ai]
				if ga.Count != wa.Count || ga.HasVal != wa.HasVal {
					t.Fatalf("rows=%d mode=%d agg[%d] op=%d count/hasVal got=(%d,%t) want=(%d,%t)", rows, mode, ai, a.Op, ga.Count, ga.HasVal, wa.Count, wa.HasVal)
				}
				switch a.Op {
				case AggSumI64:
					if ga.SumI64 != wa.SumI64 {
						t.Fatalf("rows=%d mode=%d agg[%d] SumI64 got=%d want=%d", rows, mode, ai, ga.SumI64, wa.SumI64)
					}
				case AggMinI64:
					if wa.HasVal && ga.MinI64 != wa.MinI64 {
						t.Fatalf("rows=%d mode=%d agg[%d] MinI64 got=%d want=%d", rows, mode, ai, ga.MinI64, wa.MinI64)
					}
				case AggMaxI64:
					if wa.HasVal && ga.MaxI64 != wa.MaxI64 {
						t.Fatalf("rows=%d mode=%d agg[%d] MaxI64 got=%d want=%d", rows, mode, ai, ga.MaxI64, wa.MaxI64)
					}
				case AggSumF64:
					if !f64BitsOrNaNEq(ga.SumF64, wa.SumF64) {
						t.Fatalf("rows=%d mode=%d agg[%d] SumF64 got=%g want=%g", rows, mode, ai, ga.SumF64, wa.SumF64)
					}
				case AggMinF64:
					if wa.HasVal && !f64BitsOrNaNEq(ga.MinF64, wa.MinF64) {
						t.Fatalf("rows=%d mode=%d agg[%d] MinF64 got=%g want=%g", rows, mode, ai, ga.MinF64, wa.MinF64)
					}
				case AggMaxF64:
					if wa.HasVal && !f64BitsOrNaNEq(ga.MaxF64, wa.MaxF64) {
						t.Fatalf("rows=%d mode=%d agg[%d] MaxF64 got=%g want=%g", rows, mode, ai, ga.MaxF64, wa.MaxF64)
					}
				}
			}
		}
	}
}

func TestAMD64AVX2NewSinks(t *testing.T) {
	const maxRows = 65
	var cols [MaxCols][]int64
	edges := []int64{math.MinInt64, math.MinInt64 + 1, -100, -1, 0, 1, 10, 42, math.MaxInt64 - 1, math.MaxInt64}
	for c := range 2 {
		cols[c] = make([]int64, maxRows)
		for r := range maxRows {
			if r < len(edges) {
				cols[c][r] = edges[(r+c*3)%len(edges)]
			} else {
				cols[c][r] = int64((r*37+c*13)%200) - 100
			}
		}
	}
	rowCounts := []int{0, 1, 2, 3, 4, 5, 17, 65}

	progs := []struct {
		name string
		p    *Program
	}{
		{"minmax_unfiltered", &Program{NumCols: 1, FilterNode: -1, ValueNode: 0, Sink: SinkMinMaxSumCount, Nodes: []Node{ColRef(0)}}},
		{"minmax_filtered_param", &Program{NumCols: 2, FilterNode: 2, ValueNode: 3, Sink: SinkMinMaxSumCount, Nodes: []Node{ColRef(0), ParamI64(0), Binary(OpGt, 0, 1), ColRef(1)}}},
		{"minmax_all_filtered_out", &Program{NumCols: 1, FilterNode: 2, ValueNode: 0, Sink: SinkMinMaxSumCount, Nodes: []Node{ColRef(0), ConstI64(math.MaxInt64), Binary(OpGt, 0, 1)}}},
		{"minmax_only_maxint64", &Program{NumCols: 1, FilterNode: 2, ValueNode: 0, Sink: SinkMinMaxSumCount, Nodes: []Node{ColRef(0), ConstI64(math.MaxInt64), Binary(OpEq, 0, 1)}}},
		{"bitmask_filtered", &Program{NumCols: 2, FilterNode: 2, ValueNode: -1, Sink: SinkFilterBitmask, Nodes: []Node{ColRef(0), ParamI64(0), Binary(OpGe, 0, 1)}}},
		{"bitmask_unfiltered", &Program{NumCols: 1, FilterNode: -1, ValueNode: -1, Sink: SinkFilterBitmask, Nodes: []Node{ColRef(0)}}},
		{"indices_filtered", &Program{NumCols: 2, FilterNode: 2, ValueNode: -1, Sink: SinkFilterIndices, Nodes: []Node{ColRef(0), ParamI64(0), Binary(OpLt, 0, 1)}}},
		{"indices_unfiltered", &Program{NumCols: 1, FilterNode: -1, ValueNode: -1, Sink: SinkFilterIndices, Nodes: []Node{ColRef(0)}}},
	}

	for _, tc := range progs {
		vp, err := VerifyIR(tc.p)
		if err != nil {
			t.Fatalf("%s VerifyIR: %v", tc.name, err)
		}
		if !vp.EligibleForAMD64AVX2() {
			t.Fatalf("%s expected EligibleForAMD64AVX2", tc.name)
		}
		code, err := vp.EmitAMD64AVX2()
		if err != nil {
			t.Fatalf("%s EmitAMD64AVX2: %v", tc.name, err)
		}
		for _, rows := range rowCounts {
			nw := (rows + 63) >> 6
			inA := EvalInput{RowCount: rows, RowBase: 17, Cols: cols, ParamsI64: [MaxParams]int64{5}}
			inB := inA
			if tc.p.Sink == SinkFilterBitmask && nw > 0 {
				inA.OutBitmask = make([]uint64, nw)
				inB.OutBitmask = make([]uint64, nw)
			}
			if tc.p.Sink == SinkFilterIndices && rows > 0 {
				inA.OutIndices = make([]uint32, rows)
				inB.OutIndices = make([]uint32, rows)
			}
			var want, got EvalResult
			if err := EvalInterpreted(tc.p, &inA, &want); err != nil {
				t.Fatalf("%s rows=%d interp: %v", tc.name, rows, err)
			}
			mem := newEmuMem(tc.p, &inB, &got)
			if err := runAMD64Emu(code, mem); err != nil {
				t.Fatalf("%s rows=%d emu: %v", tc.name, rows, err)
			}
			mem.syncResult(&got)
			if got != want {
				t.Fatalf("%s rows=%d mismatch: got=%+v want=%+v", tc.name, rows, got, want)
			}
			if tc.p.Sink == SinkFilterBitmask && !slices.Equal(inB.OutBitmask, inA.OutBitmask) {
				t.Fatalf("%s rows=%d bitmask got=%#x want=%#x", tc.name, rows, inB.OutBitmask, inA.OutBitmask)
			}
			if tc.p.Sink == SinkFilterIndices && !slices.Equal(inB.OutIndices[:got.Count], inA.OutIndices[:want.Count]) {
				t.Fatalf("%s rows=%d indices got=%v want=%v", tc.name, rows, inB.OutIndices[:got.Count], inA.OutIndices[:want.Count])
			}
		}
	}

	// Verify multi-morsel HasMin continuity for SinkMinMaxSumCount.
	mmP := &Program{NumCols: 1, FilterNode: -1, ValueNode: 0, Sink: SinkMinMaxSumCount, Nodes: []Node{ColRef(0)}}
	mmVP, _ := VerifyIR(mmP)
	mmCode, err := mmVP.EmitAMD64AVX2()
	if err != nil {
		t.Fatalf("EmitAMD64AVX2 minmax: %v", err)
	}
	var wantM, gotM EvalResult
	for _, slice := range [][]int64{{5, 2, 8, 1, 9}, {math.MinInt64, 3, 4, 5}, {100, math.MaxInt64, 0, -1, 7}} {
		var c [MaxCols][]int64
		c[0] = slice
		in := EvalInput{RowCount: len(slice), Cols: c}
		_ = EvalInterpreted(mmP, &in, &wantM)
		mem := newEmuMem(mmP, &in, &gotM)
		if err := runAMD64Emu(mmCode, mem); err != nil {
			t.Fatalf("multi-morsel emu: %v", err)
		}
		mem.syncResult(&gotM)
	}
	if gotM != wantM {
		t.Fatalf("multi-morsel mismatch: got=%+v want=%+v", gotM, wantM)
	}

	// Verify descriptive SIMDRejectReason errors.
	hashP := &Program{NumCols: 2, GroupCol: 0, FilterNode: -1, ValueNode: 1, Sink: SinkHashGroupSum, Nodes: []Node{ColRef(0), ColRef(1)}}
	hashVP, _ := VerifyIR(hashP)
	if _, err := hashVP.EmitAMD64AVX2(); err == nil || err.Error() == ErrUnsupported.Error() {
		t.Fatalf("expected descriptive EmitAMD64AVX2 rejection, got %v", err)
	}
	if _, err := hashVP.EmitAMD64F64AVX2(); err == nil || err.Error() == ErrUnsupported.Error() {
		t.Fatalf("expected descriptive EmitAMD64F64AVX2 rejection, got %v", err)
	}
}

func TestAMD64VerifierNewOffsetsAndVMovMskPD(t *testing.T) {
	// Pointer offsets MUST be whitelisted.
	for _, off := range []uint32{offHashTouchedPtr, offHashMinsPtr, offHashMaxsPtr, offMultiAggOutPtr, offHashKeys2Ptr} {
		if !isArgsPtrOffset(off) {
			t.Errorf("offset %d should be whitelisted as pointer", off)
		}
	}
	// Scalar offsets MUST NOT be whitelisted as pointers.
	for _, off := range []uint32{offParams, offParams + (MaxParams-1)*8, offHashGroups, offHashTouchedLen, offHashTouchedCap} {
		if isArgsPtrOffset(off) {
			t.Errorf("scalar offset %d must NOT be whitelisted as pointer", off)
		}
	}
	// Verify VMOVMSKPD into RDI or from YMM8 is rejected.
	var badRDI x64Asm
	badRDI.vmovmskpd(x64RDI, 0)
	badRDI.vzeroupper()
	badRDI.emit(0xC3)
	if err := VerifyAMD64Code(badRDI.b); err == nil {
		t.Errorf("VerifyAMD64Code accepted VMOVMSKPD writing RDI")
	}
	var okYMM x64Asm
	okYMM.vmovmskpd(x64RDX, 8)
	okYMM.vzeroupper()
	okYMM.emit(0xC3)
	if err := VerifyAMD64Code(okYMM.b); err != nil {
		t.Errorf("VerifyAMD64Code rejected VMOVMSKPD reading YMM8: %v", err)
	}
}

func TestAMD64CoversAllOpsAndSinks(t *testing.T) {
	for op := OpInvalid + 1; op < opMax; op++ {
		m, ok := LookupOpMeta(op)
		if !ok || m.Name == "" {
			t.Fatalf("op %d missing opMeta entry", op)
		}
		p := buildCanonicalOpProgram(op)
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatalf("op %s VerifyIR failed: %v", m.Name, err)
		}
		switch op {
		case OpColRefFSSTEq, OpColRefFSSTPrefix:
			var tbl FSSTTable
			tbl.NumSyms = 1
			tbl.Syms[0] = uint64('a')
			tbl.Lens[0] = 1
			pat := CompileFSSTPattern(&tbl, []byte("a"))
			if _, err := EmitAMD64FSSTMatch(pat, op == OpColRefFSSTPrefix); err != nil {
				t.Fatalf("op %s EmitAMD64FSSTMatch failed: %v", m.Name, err)
			}
		case OpJSONBGetI64, OpJSONBGetF64, OpJSONBHasKey, OpJSONBTypeOf, OpJSONBGetBool, OpJSONBStrEq, OpJSONBStrPrefix:
			if _, err := vp.EmitAMD64(); err == nil {
				t.Fatalf("op %s EmitAMD64 unexpectedly succeeded", m.Name)
			}
		case OpColRefRLE:
			if _, err := EmitAMD64RLEAgg(); err != nil {
				t.Fatalf("op %s EmitAMD64RLEAgg failed: %v", m.Name, err)
			}
		case OpColRefByteSlice:
			if _, err := EmitAMD64ByteSliceRange(0, 10, true, true); err != nil {
				t.Fatalf("op %s EmitAMD64ByteSliceRange failed: %v", m.Name, err)
			}
		default:
			if vp.UsesF64 {
				if _, err := vp.EmitAMD64F64(); err != nil {
					t.Fatalf("op %s EmitAMD64F64 failed: %v", m.Name, err)
				}
			} else {
				if _, err := vp.EmitAMD64(); err != nil {
					t.Fatalf("op %s EmitAMD64 failed: %v", m.Name, err)
				}
			}
		}
	}
	for s := SinkInvalid + 1; s < sinkMax; s++ {
		sm, ok := LookupSinkMeta(s)
		if !ok || sm.Name == "" {
			t.Fatalf("sink %d missing sinkMeta entry", s)
		}
		p := buildCanonicalSinkProgram(s)
		if s == SinkMultiAgg && len(p.Aggs) == 0 {
			p = &Program{
				NumCols:    2,
				FilterNode: -1,
				ValueNode:  -1,
				Sink:       SinkMultiAgg,
				Nodes:      []Node{ColRef(0), F64ColRef(1)},
				Aggs: []AggSpec{
					{Op: AggCount, ValueNode: -1},
					{Op: AggSumI64, ValueNode: 0},
					{Op: AggMinI64, ValueNode: 0},
					{Op: AggMaxI64, ValueNode: 0},
					{Op: AggSumF64, ValueNode: 1},
					{Op: AggMinF64, ValueNode: 1},
					{Op: AggMaxF64, ValueNode: 1},
				},
			}
		}
		if s == SinkHashGroupMinMaxSumCount && p.GroupCol < 0 {
			p = &Program{
				NumCols:    2,
				GroupCol:   0,
				FilterNode: -1,
				ValueNode:  1,
				Sink:       SinkHashGroupMinMaxSumCount,
				Nodes:      []Node{ColRef(0), ColRef(1)},
			}
		}
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatalf("sink %s VerifyIR failed: %v", sm.Name, err)
		}
		switch {
		case s == SinkHashGroupSum || s == SinkHashGroupMinMaxSumCount:
			if _, err := vp.EmitAMD64Hash(); err != nil {
				t.Fatalf("sink %s EmitAMD64Hash failed: %v", sm.Name, err)
			}
			if _, err := vp.EmitAMD64(); err == nil {
				t.Fatalf("sink %s EmitAMD64 unexpectedly succeeded", sm.Name)
			}
		case s == SinkMultiAgg:
			if _, err := vp.EmitAMD64MultiAgg(); err != nil {
				t.Fatalf("sink %s EmitAMD64MultiAgg failed: %v", sm.Name, err)
			}
			if _, err := vp.EmitAMD64(); err == nil {
				t.Fatalf("sink %s EmitAMD64 unexpectedly succeeded", sm.Name)
			}
		case s == SinkHashGroupMultiAgg:
			if _, err := vp.EmitAMD64HashMultiAgg(); err != nil {
				t.Fatalf("sink %s EmitAMD64HashMultiAgg failed: %v", sm.Name, err)
			}
			if _, err := vp.EmitAMD64(); err == nil {
				t.Fatalf("sink %s EmitAMD64 unexpectedly succeeded", sm.Name)
			}
		case s == SinkGroupMultiAgg:
			if _, err := vp.EmitAMD64GroupMultiAgg(); err != nil {
				t.Fatalf("sink %s EmitAMD64GroupMultiAgg failed: %v", sm.Name, err)
			}
			if _, err := vp.EmitAMD64(); err == nil {
				t.Fatalf("sink %s EmitAMD64 unexpectedly succeeded", sm.Name)
			}
		case s == SinkTopKF64 || s == SinkTopKI64:
			if _, err := vp.EmitAMD64F64(); err == nil {
				t.Fatalf("sink %s EmitAMD64F64 unexpectedly succeeded", sm.Name)
			}
		case s == SinkRadixPartition:
			if _, err := EmitAMD64RadixHash(0, 15); err != nil {
				t.Fatalf("sink %s EmitAMD64RadixHash failed: %v", sm.Name, err)
			}
			if _, err := vp.EmitAMD64(); err == nil {
				t.Fatalf("sink %s EmitAMD64 unexpectedly succeeded", sm.Name)
			}
		case vp.UsesF64:
			if _, err := vp.EmitAMD64F64(); err != nil {
				t.Fatalf("sink %s EmitAMD64F64 failed: %v", sm.Name, err)
			}
		default:
			if _, err := vp.EmitAMD64(); err != nil {
				t.Fatalf("sink %s EmitAMD64 failed: %v", sm.Name, err)
			}
		}
	}
}
