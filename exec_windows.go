//go:build (amd64 || arm64) && windows && !nojit

package exprjit

import (
	"math"
	"math/bits"
	"runtime"
	"sync/atomic"
	"unsafe"

	"golang.org/x/sys/windows"
)

// Windows strict W^X runtime:
//   1. VirtualAlloc(0, allocLen, MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE)
//   2. Copy statically verified machine code into writable mapping
//   3. VirtualProtect(addr, allocLen, PAGE_EXECUTE_READ, &oldProt) (never RWX!)
//   4. FlushInstructionCache (needed on arm64; no-op on amd64)
//   5. Invoke via NOSPLIT|NOFRAME trampoline with runtime.KeepAlive.

//go:noescape
func callJITCode(codePtr uintptr, args unsafe.Pointer)

type execSlab struct {
	base     uintptr
	allocLen uintptr
	refs     atomic.Int64
}

func (s *execSlab) dropRef() {
	if s != nil && s.refs.Add(-1) == 0 && s.base != 0 {
		if err := windows.VirtualFree(s.base, 0, windows.MEM_RELEASE); err != nil {
			s.refs.Add(1)
			return
		}
		recordExecFree(uint64(s.allocLen))
		s.base = 0
		s.allocLen = 0
	}
}

type execMapping struct {
	slab     *execSlab
	byteSize int
}

func (m *execMapping) size() int { return m.byteSize }
func nativePageSize() int        { return 4096 }

func (e *execEntry) mapCode(code, noNullCode []byte, pageSize int) error {
	base, allocLen, ptr, noNullPtr, err := mapWXWindowsPair(code, noNullCode, pageSize)
	if err != nil {
		return err
	}
	slab := &execSlab{base: base, allocLen: allocLen}
	slab.refs.Store(1)
	e.slab = slab
	e.byteSize = int(allocLen)
	e.codePtr = ptr
	e.codeNoNullPtr = noNullPtr
	return nil
}

func (cp *CompiledPacked) mapCode(code []byte) error {
	base, allocLen, ptr, _, err := mapWXWindowsPair(code, nil, nativePageSize())
	if err != nil {
		return err
	}
	slab := &execSlab{base: base, allocLen: allocLen}
	slab.refs.Store(1)
	cp.slab = slab
	cp.base = ptr
	return nil
}

func (e *execEntry) release() {
	if e.slab != nil {
		s := e.slab
		e.slab = nil
		e.codePtr = 0
		e.codeNoNullPtr = 0
		s.dropRef()
	}
}

type batchCodeItem struct {
	code       []byte
	noNullCode []byte
}

type batchMappedItem struct {
	slab          *execSlab
	byteSize      int
	codePtr       uintptr
	codeNoNullPtr uintptr
}

func mapWXBatch(items []batchCodeItem, pageSize int) ([]batchMappedItem, error) {
	if len(items) == 0 {
		return nil, nil
	}
	if pageSize <= 0 {
		pageSize = 4096
	}
	offsets := make([]struct{ off, noNullOff, padded int }, len(items))
	total := 0
	for i, it := range items {
		if len(it.code) == 0 {
			return nil, ErrVerifyRejected
		}
		off := total
		nnOff := 0
		sz := (len(it.code) + 15) &^ 15
		if len(it.noNullCode) > 0 {
			nnOff = off + sz
			sz += (len(it.noNullCode) + 15) &^ 15
		}
		offsets[i].off = off
		offsets[i].noNullOff = nnOff
		offsets[i].padded = sz
		total += sz
	}
	allocLen := uintptr((total + pageSize - 1) &^ (pageSize - 1))
	base, err := windows.VirtualAlloc(0, allocLen, windows.MEM_COMMIT|windows.MEM_RESERVE, windows.PAGE_READWRITE)
	if err != nil {
		return nil, err
	}
	recordExecAlloc(uint64(allocLen))
	mem := unsafe.Slice((*byte)(unsafe.Pointer(base)), int(allocLen))
	for i, it := range items {
		copy(mem[offsets[i].off:], it.code)
		if len(it.noNullCode) > 0 {
			copy(mem[offsets[i].noNullOff:], it.noNullCode)
		}
	}
	var oldProt uint32
	if err := windows.VirtualProtect(base, allocLen, windows.PAGE_EXECUTE_READ, &oldProt); err != nil {
		if ferr := windows.VirtualFree(base, 0, windows.MEM_RELEASE); ferr == nil {
			recordExecFree(uint64(allocLen))
		}
		return nil, err
	}
	flushICacheHost(base, uintptr(total))
	slab := &execSlab{base: base, allocLen: allocLen}
	slab.refs.Store(int64(len(items)))
	out := make([]batchMappedItem, len(items))
	for i, it := range items {
		var nnPtr uintptr
		if len(it.noNullCode) > 0 {
			nnPtr = base + uintptr(offsets[i].noNullOff)
		}
		out[i] = batchMappedItem{
			slab:          slab,
			byteSize:      offsets[i].padded,
			codePtr:       base + uintptr(offsets[i].off),
			codeNoNullPtr: nnPtr,
		}
	}
	return out, nil
}

func carveOffHeapScratch(buf []byte, sc *PipelineScratch, capPow2, topK int) bool {
	if len(buf) == 0 || sc == nil {
		return false
	}
	base := unsafe.Pointer(&buf[0])
	off := 0
	take := func(nBytes int) unsafe.Pointer {
		if off+nBytes > len(buf) {
			return nil
		}
		p := unsafe.Add(base, off)
		off += align8(nBytes)
		return p
	}
	pIdx := take(pipelineWireMorselRows * 4)
	if pIdx == nil {
		return false
	}
	sc.Indices = unsafe.Slice((*uint32)(pIdx), pipelineWireMorselRows)
	if capPow2 > 0 {
		pK := take(capPow2 * 8)
		pK2 := take(capPow2 * 8)
		pS := take(capPow2 * 8)
		pC := take(capPow2 * 8)
		pMn := take(capPow2 * 8)
		pMx := take(capPow2 * 8)
		pT := take(capPow2 * 4)
		if pK == nil || pK2 == nil || pS == nil || pC == nil || pMn == nil || pMx == nil || pT == nil {
			return false
		}
		sc.HashKeys = unsafe.Slice((*int64)(pK), capPow2)
		sc.HashKeys2 = unsafe.Slice((*int64)(pK2), capPow2)
		sc.HashSums = unsafe.Slice((*int64)(pS), capPow2)
		sc.HashCounts = unsafe.Slice((*uint64)(pC), capPow2)
		sc.HashMins = unsafe.Slice((*int64)(pMn), capPow2)
		sc.HashMaxs = unsafe.Slice((*int64)(pMx), capPow2)
		sc.HashTouched = unsafe.Slice((*uint32)(pT), capPow2)
	}
	if topK > 0 {
		pTI := take(topK * 4)
		pTS := take(topK * 8)
		if pTI == nil || pTS == nil {
			return false
		}
		sc.TopKIdx = unsafe.Slice((*int32)(pTI), topK)
		sc.TopKScore = unsafe.Slice((*float64)(pTS), topK)
	}
	runtime.KeepAlive(buf)
	return true
}

func init() {
	var a batchArgs
	if unsafe.Offsetof(a.RowCount) != offRowCount ||
		unsafe.Offsetof(a.RowBase) != offRowBase ||
		unsafe.Offsetof(a.Cols) != offCols ||
		unsafe.Offsetof(a.ColNulls) != offColNulls ||
		unsafe.Offsetof(a.OutCount) != offOutCount ||
		unsafe.Offsetof(a.OutSum) != offOutSum ||
		unsafe.Offsetof(a.OutMin) != offOutMin ||
		unsafe.Offsetof(a.OutMax) != offOutMax ||
		unsafe.Offsetof(a.OutIndices) != offOutIndices ||
		unsafe.Offsetof(a.GroupSums) != offGroupSums ||
		unsafe.Offsetof(a.GroupCounts) != offGroupCounts ||
		unsafe.Offsetof(a.MaxGroups) != offMaxGroups ||
		unsafe.Offsetof(a.Spill) != offSpill ||
		unsafe.Offsetof(a.ColHasNull) != offColHasNull ||
		unsafe.Offsetof(a.HasMin) != offHasMin ||
		unsafe.Offsetof(a.GroupMins) != offGroupMins ||
		unsafe.Offsetof(a.GroupMaxs) != offGroupMaxs ||
		unsafe.Offsetof(a.BitsetPtr) != offBitsetPtr ||
		unsafe.Offsetof(a.BitsetBits) != offBitsetBits ||
		unsafe.Offsetof(a.F64Cols) != offF64Cols ||
		unsafe.Offsetof(a.HashKeysPtr) != offHashKeysPtr ||
		unsafe.Offsetof(a.HashSumsPtr) != offHashSumsPtr ||
		unsafe.Offsetof(a.HashCountsPtr) != offHashCountsPtr ||
		unsafe.Offsetof(a.HashCap) != offHashCap ||
		unsafe.Offsetof(a.HashOverflow) != offHashOverflow ||
		unsafe.Offsetof(a.OutI64Ptr) != offOutI64Ptr ||
		unsafe.Offsetof(a.OutF64Ptr) != offOutF64Ptr ||
		unsafe.Offsetof(a.OutNullsPtr) != offOutNullsPtr ||
		unsafe.Offsetof(a.OutBitmaskPtr) != offOutBitmaskPtr ||
		unsafe.Offsetof(a.BitsetSlotsPtr) != offBitsetSlotsPtr ||
		unsafe.Offsetof(a.BitsetSlotsBits) != offBitsetSlotsBits ||
		unsafe.Offsetof(a.Params) != offParams ||
		unsafe.Offsetof(a.HashGroups) != offHashGroups ||
		unsafe.Offsetof(a.HashTouchedPtr) != offHashTouchedPtr ||
		unsafe.Offsetof(a.HashTouchedLen) != offHashTouchedLen ||
		unsafe.Offsetof(a.HashTouchedCap) != offHashTouchedCap ||
		unsafe.Offsetof(a.HashMinsPtr) != offHashMinsPtr ||
		unsafe.Offsetof(a.HashMaxsPtr) != offHashMaxsPtr ||
		unsafe.Offsetof(a.MultiAggOutPtr) != offMultiAggOutPtr ||
		unsafe.Offsetof(a.HashKeys2Ptr) != offHashKeys2Ptr ||
		unsafe.Offsetof(a.HashAggValsPtr) != offHashAggValsPtr ||
		unsafe.Offsetof(a.HashAggCountsPtr) != offHashAggCountsPtr ||
		unsafe.Sizeof(a) != batchArgsSize {
		panic("exprjit: batchArgs ABI offset mismatch")
	}
}

// Eval executes cp in MorselRows chunks with 0 B/op and 0 allocs/op warm.
func evalExecEntry(entry *execEntry, in *EvalInput, res *EvalResult) error {
	if entry == nil || entry.vp == nil || res == nil {
		return ErrBounds
	}
	return evalNativeCore(entry, entry.vp, in, res)
}

func (cp *CompiledProgram) Eval(in *EvalInput, res *EvalResult) error {
	if cp == nil || cp.vp == nil || res == nil {
		return ErrBounds
	}
	if cp.released.Load() {
		recordExecUseAfterClose()
		return ErrCacheClosed
	}
	if !cp.IsNative() {
		if err := cp.vp.CheckBounds(in); err != nil {
			return err
		}
		if cp.vp.Program.Sink == SinkTopKF64 {
			return cp.vp.Program.evalTopKF64Fast(in, res)
		}
		return EvalInterpreted(&cp.vp.Program, in, res)
	}
	err := evalNativeCore(cp.entry, cp.vp, in, res)
	runtime.KeepAlive(cp)
	return err
}

func evalNativeCore(entry *execEntry, vp *VerifiedProgram, in *EvalInput, res *EvalResult) error {
	if err := vp.CheckBounds(in); err != nil {
		return err
	}
	if in.RowCount == 0 {
		return nil
	}
	p := &vp.Program

	var args batchArgs
	var spill [MaxOps]int64
	var aggSlots [MaxAggs]multiAggSlot
	args.OutCount = res.Count
	if p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64 {
		args.OutSum = int64(math.Float64bits(res.SumF64))
		args.OutMin = int64(math.Float64bits(res.MinF64))
		args.OutMax = int64(math.Float64bits(res.MaxF64))
	} else {
		args.OutSum = res.Sum
		args.OutMin = res.Min
		args.OutMax = res.Max
	}
	if res.HasMin {
		args.HasMin = 1
	}
	args.MaxGroups = uint64(p.MaxGroups)

	if vp.ParamMask != 0 {
		pm := vp.ParamMask
		for pm != 0 {
			s := bits.TrailingZeros16(pm)
			bit := uint16(1) << uint(s)
			pm &^= bit
			if (vp.F64ParamMask & bit) != 0 {
				args.Params[s] = math.Float64bits(in.ParamsF64[s])
			} else {
				args.Params[s] = uint64(in.ParamsI64[s])
			}
		}
	}

	if vp.UsesBitset && len(in.Bitset) > 0 {
		args.BitsetPtr = uintptr(unsafe.Pointer(&in.Bitset[0]))
		if in.BitsetBits > 0 {
			args.BitsetBits = in.BitsetBits
		} else {
			args.BitsetBits = uint64(len(in.Bitset)) * 64
		}
	}
	if vp.BitsetSlotMask != 0 {
		for s := range MaxBitsets {
			if (vp.BitsetSlotMask&(1<<uint8(s))) != 0 && len(in.Bitsets[s]) > 0 {
				args.BitsetSlotsPtr[s] = uintptr(unsafe.Pointer(&in.Bitsets[s][0]))
				if in.BitsetSlotsBits[s] > 0 {
					args.BitsetSlotsBits[s] = in.BitsetSlotsBits[s]
				} else {
					args.BitsetSlotsBits[s] = uint64(len(in.Bitsets[s])) * 64
				}
			}
		}
	}

	if p.Sink == SinkFilterIndices && len(in.OutIndices) > 0 {
		args.OutIndices = uintptr(unsafe.Pointer(&in.OutIndices[0]))
	}
	if (p.Sink == SinkGroupCodeSum || p.Sink == SinkGroupMinMaxSumCount || p.Sink == SinkGroupCodeSumF64) && len(in.GroupSums) > 0 {
		args.GroupSums = uintptr(unsafe.Pointer(&in.GroupSums[0]))
		args.GroupCounts = uintptr(unsafe.Pointer(&in.GroupCounts[0]))
	}
	if p.Sink == SinkGroupMinMaxSumCount && len(in.GroupMins) > 0 {
		args.GroupMins = uintptr(unsafe.Pointer(&in.GroupMins[0]))
		args.GroupMaxs = uintptr(unsafe.Pointer(&in.GroupMaxs[0]))
	}
	if (p.Sink == SinkHashGroupSum || p.Sink == SinkHashGroupMinMaxSumCount || p.Sink == SinkHashGroupMultiAgg) && len(in.HashKeys) > 0 {
		args.HashKeysPtr = uintptr(unsafe.Pointer(&in.HashKeys[0]))
		if p.HasGroupCol2 && len(in.HashKeys2) > 0 {
			args.HashKeys2Ptr = uintptr(unsafe.Pointer(&in.HashKeys2[0]))
		}
		if len(in.HashSums) > 0 {
			args.HashSumsPtr = uintptr(unsafe.Pointer(&in.HashSums[0]))
		}
		args.HashCountsPtr = uintptr(unsafe.Pointer(&in.HashCounts[0]))
		args.HashCap = uint64(len(in.HashKeys))
		args.HashGroups = res.HashGroups
		args.HashTouchedLen = res.HashTouchedLen
		if len(in.HashTouched) > 0 {
			args.HashTouchedPtr = uintptr(unsafe.Pointer(&in.HashTouched[0]))
			args.HashTouchedCap = uint64(len(in.HashTouched))
		}
		if p.Sink == SinkHashGroupMinMaxSumCount {
			args.HashMinsPtr = uintptr(unsafe.Pointer(&in.HashMins[0]))
			args.HashMaxsPtr = uintptr(unsafe.Pointer(&in.HashMaxs[0]))
		}
	}
	if p.Sink == SinkHashGroupMultiAgg || p.Sink == SinkGroupMultiAgg {
		for ai := range p.Aggs {
			if len(in.HashAggVals[ai]) > 0 {
				args.HashAggValsPtr[ai] = uintptr(unsafe.Pointer(&in.HashAggVals[ai][0]))
			}
			if len(in.HashAggCounts[ai]) > 0 {
				args.HashAggCountsPtr[ai] = uintptr(unsafe.Pointer(&in.HashAggCounts[ai][0]))
			}
		}
	}
	if res.HashOverflow {
		args.HashOverflow = 1
	}
	if p.Sink == SinkMultiAgg {
		for ai, a := range p.Aggs {
			ar := &res.AggResults[ai]
			aggSlots[ai].Count = ar.Count
			switch a.Op {
			case AggSumI64:
				aggSlots[ai].Val = uint64(ar.SumI64)
			case AggMinI64:
				aggSlots[ai].Val = uint64(ar.MinI64)
				if !ar.HasVal {
					aggSlots[ai].Count = 0
				}
			case AggMaxI64:
				aggSlots[ai].Val = uint64(ar.MaxI64)
				if !ar.HasVal {
					aggSlots[ai].Count = 0
				}
			case AggSumF64:
				aggSlots[ai].Val = math.Float64bits(ar.SumF64)
			case AggMinF64:
				aggSlots[ai].Val = math.Float64bits(ar.MinF64)
				if !ar.HasVal {
					aggSlots[ai].Count = 0
				}
			case AggMaxF64:
				aggSlots[ai].Val = math.Float64bits(ar.MaxF64)
				if !ar.HasVal {
					aggSlots[ai].Count = 0
				}
			}
		}
		args.MultiAggOutPtr = uintptr(unsafe.Pointer(&aggSlots[0]))
	}

	codePtr := entry.codePtr
	noNullPtr := entry.codeNoNullPtr
	allowNoNull := noNullPtr != 0
	if p.Sink == SinkFilterIndices && int(res.Count)+in.RowCount > len(in.OutIndices) {
		allowNoNull = false
	}
	usedCol := vp.UsedCol
	f64Col := vp.F64ColMask
	noNullMask := in.ColNoNullMask
	total := in.RowCount

	runSpan := func(off, span int, colHasNull uint64, useNoNull bool) {
		args.RowCount = uint64(span)
		args.RowBase = uint64(in.RowBase + off)
		wordOff := off >> 6
		nWords := (span + 63) >> 6

		if p.Sink == SinkProjectI64 {
			args.OutI64Ptr = uintptr(unsafe.Pointer(&in.OutI64[off]))
		}
		if p.Sink == SinkProjectF64 {
			args.OutF64Ptr = uintptr(unsafe.Pointer(&in.OutF64[off]))
		}
		if (p.Sink == SinkProjectI64 || p.Sink == SinkProjectF64) && len(in.OutNulls) > 0 {
			clear(in.OutNulls[wordOff : wordOff+nWords])
			args.OutNullsPtr = uintptr(unsafe.Pointer(&in.OutNulls[wordOff]))
		} else {
			args.OutNullsPtr = 0
		}
		if p.Sink == SinkFilterBitmask {
			clear(in.OutBitmask[wordOff : wordOff+nWords])
			args.OutBitmaskPtr = uintptr(unsafe.Pointer(&in.OutBitmask[wordOff]))
		}

		rem := usedCol
		for rem != 0 {
			c := bits.TrailingZeros32(rem)
			bit := uint32(1) << uint(c)
			rem &^= bit
			if (f64Col & bit) != 0 {
				args.F64Cols[c] = uintptr(unsafe.Pointer(&in.F64Cols[c][off]))
			} else {
				args.Cols[c] = uintptr(unsafe.Pointer(&in.Cols[c][off]))
			}
			if (colHasNull&uint64(bit)) != 0 && len(in.ColNulls[c]) > 0 {
				args.ColNulls[c] = uintptr(unsafe.Pointer(&in.ColNulls[c][wordOff]))
			} else {
				args.ColNulls[c] = 0
			}
		}
		args.ColHasNull = colHasNull
		args.Spill = uintptr(unsafe.Pointer(&spill[0]))
		if p.Sink == SinkMultiAgg {
			args.MultiAggOutPtr = uintptr(unsafe.Pointer(&aggSlots[0]))
		}
		if useNoNull && colHasNull == 0 {
			callJITCode(noNullPtr, unsafe.Pointer(&args))
		} else {
			callJITCode(codePtr, unsafe.Pointer(&args))
		}
	}

	for off := 0; off < total; off += MorselRows {
		chunk := min(MorselRows, total-off)
		if !allowNoNull {
			var staticNull uint64
			rem := usedCol
			for rem != 0 {
				c := bits.TrailingZeros32(rem)
				bit := uint32(1) << uint(c)
				rem &^= bit
				if len(in.ColNulls[c]) > 0 && (noNullMask&bit) == 0 {
					staticNull |= uint64(bit)
				}
			}
			runSpan(off, chunk, staticNull, false)
			continue
		}

		morselNull := anyColHasNull(usedCol, noNullMask, &in.ColNulls, off, chunk)
		if morselNull == 0 {
			runSpan(off, chunk, 0, true)
			continue
		}
		if chunk < nullAdaptiveMinRow {
			runSpan(off, chunk, morselNull, false)
			continue
		}

		spanStart := off
		spanNull := anyColHasNull(usedCol, noNullMask, &in.ColNulls, off, min(nullSubBlockRows, chunk))
		for sub := off + nullSubBlockRows; sub < off+chunk; sub += nullSubBlockRows {
			subLen := min(nullSubBlockRows, off+chunk-sub)
			subNull := anyColHasNull(usedCol, noNullMask, &in.ColNulls, sub, subLen)
			if (spanNull == 0) == (subNull == 0) {
				spanNull |= subNull
				continue
			}
			runSpan(spanStart, sub-spanStart, spanNull, spanNull == 0)
			spanStart = sub
			spanNull = subNull
		}
		runSpan(spanStart, off+chunk-spanStart, spanNull, spanNull == 0)
	}

	res.Count = args.OutCount
	if p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64 {
		res.SumF64 = math.Float64frombits(uint64(args.OutSum))
		res.MinF64 = math.Float64frombits(uint64(args.OutMin))
		res.MaxF64 = math.Float64frombits(uint64(args.OutMax))
	} else {
		res.Sum = args.OutSum
		res.Min = args.OutMin
		res.Max = args.OutMax
	}
	res.HasMin = args.HasMin != 0
	res.HashOverflow = args.HashOverflow != 0
	res.HashGroups = args.HashGroups
	res.HashTouchedLen = args.HashTouchedLen
	if p.Sink == SinkMultiAgg {
		for ai, a := range p.Aggs {
			ar := &res.AggResults[ai]
			sl := aggSlots[ai]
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

	runtime.KeepAlive(entry)
	runtime.KeepAlive(in)
	runtime.KeepAlive(&spill)
	runtime.KeepAlive(&aggSlots)
	runtime.KeepAlive(&args)
	return nil
}

var procRtlMoveMemory = windows.NewLazySystemDLL("kernel32.dll").NewProc("RtlMoveMemory")

func mapWXWindowsPair(code, noNullCode []byte, pageSize int) (uintptr, uintptr, uintptr, uintptr, error) {
	noNullOff, total, size := codeLayout(code, noNullCode, pageSize)
	allocLen := uintptr(size)
	if allocLen == 0 {
		return 0, 0, 0, 0, ErrVerifyRejected
	}
	base, err := windows.VirtualAlloc(0, allocLen, windows.MEM_COMMIT|windows.MEM_RESERVE, windows.PAGE_READWRITE)
	if err != nil {
		return 0, 0, 0, 0, err
	}
	recordExecAlloc(uint64(allocLen))
	if len(code) > 0 {
		_, _, _ = procRtlMoveMemory.Call(base, uintptr(unsafe.Pointer(&code[0])), uintptr(len(code)))
		runtime.KeepAlive(code)
	}
	if len(noNullCode) > 0 {
		_, _, _ = procRtlMoveMemory.Call(base+uintptr(noNullOff), uintptr(unsafe.Pointer(&noNullCode[0])), uintptr(len(noNullCode)))
		runtime.KeepAlive(noNullCode)
	}
	var oldProt uint32
	if err := windows.VirtualProtect(base, allocLen, windows.PAGE_EXECUTE_READ, &oldProt); err != nil {
		if ferr := windows.VirtualFree(base, 0, windows.MEM_RELEASE); ferr == nil {
			recordExecFree(uint64(allocLen))
		}
		return 0, 0, 0, 0, err
	}
	flushICacheHost(base, uintptr(total))
	var noNullPtr uintptr
	if len(noNullCode) > 0 {
		noNullPtr = base + uintptr(noNullOff)
	}
	return base, allocLen, base, noNullPtr, nil
}

// CompiledPacked holds a verified Windows W^X packed-column SIMD kernel (or fallback).
type CompiledPacked struct {
	q        PackedQuery
	pl       packedPlan
	slab     *execSlab
	base     uintptr
	cleanup  runtime.Cleanup
	native   bool
	released atomic.Bool
}

// IsNative reports whether cp executes verified native machine code.
func (cp *CompiledPacked) IsNative() bool { return cp != nil && cp.native }

// Release frees the VirtualAlloc page backing cp.
func (cp *CompiledPacked) Release() {
	if cp != nil && cp.released.CompareAndSwap(false, true) {
		cp.cleanup.Stop()
		if cp.slab != nil {
			s := cp.slab
			cp.slab = nil
			cp.base = 0
			cp.native = false
			s.dropRef()
		}
	}
}

// Eval evaluates q directly over compressed bytes with 0 B/op and 0 allocs/op warm.
func (cp *CompiledPacked) Eval(col PackedCol, rowCount, rowBase int, outIndices []uint32, res *EvalResult) error {
	if cp == nil || res == nil || rowCount < 0 {
		return ErrBounds
	}
	if cp.released.Load() {
		recordExecUseAfterClose()
		return ErrCacheClosed
	}
	if !cp.native {
		return EvalPackedFallback(cp.q, col, rowCount, rowBase, outIndices, res)
	}
	if cp.q.Width != col.Width || cp.q.Base != col.Base {
		return ErrInvalidIR
	}
	stride := int(cp.q.Width >> 3)
	if len(col.Data) < rowCount*stride {
		return ErrBounds
	}
	if cp.q.Sink == SinkFilterIndices && len(outIndices) < rowCount {
		return ErrBounds
	}
	if rowCount == 0 || cp.pl.kind == packedAlwaysFalse {
		return nil
	}
	var args packedArgs
	args.DataPtr = uintptr(unsafe.Pointer(&col.Data[0]))
	args.RowCount = uint64(rowCount)
	args.RowBase = uint64(rowBase)
	args.OutCount = res.Count
	if cp.q.Sink == SinkFilterIndices && len(outIndices) > 0 {
		args.OutIndices = uintptr(unsafe.Pointer(&outIndices[0]))
	}
	callJITCode(cp.base, unsafe.Pointer(&args))
	delta := args.OutCount - res.Count
	res.Count = args.OutCount
	if cp.q.Sink == SinkSumI64 {
		res.Sum += int64(args.OutSum) + int64(delta)*cp.q.Base
	}
	runtime.KeepAlive(cp)
	runtime.KeepAlive(col.Data)
	runtime.KeepAlive(outIndices)
	runtime.KeepAlive(&args)
	return nil
}
