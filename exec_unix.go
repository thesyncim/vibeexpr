//go:build (arm64 || amd64) && unix && !nojit

package exprjit

import (
	"math"
	"math/bits"
	"runtime"
	"sync/atomic"
	"unsafe"

	"golang.org/x/sys/unix"
)

// Strict W^X lifecycle:
//   1. unix.Mmap(..., PROT_READ|PROT_WRITE, MAP_ANON|MAP_PRIVATE)
//   2. Copy verified machine-code bytes into writable mapping
//   3. Run VerifyARM64Code / VerifyAMD64Code BEFORE changing protections
//   4. unix.Mprotect(buf, PROT_READ|PROT_EXEC) (never RWX simultaneously!)
//   5. Flush instruction cache on arm64
//   6. Invoke via 3-instruction NOSPLIT|NOFRAME leaf trampoline with KeepAlive

func callJITCode(codePtr, argsPtr uintptr)

type execMapping struct {
	mem []byte
}

func (m *execMapping) size() int { return len(m.mem) }
func nativePageSize() int        { return unix.Getpagesize() }

func (e *execEntry) mapCode(code, noNullCode []byte, pageSize int) error {
	var err error
	e.mem, e.codePtr, e.codeNoNullPtr, err = mapWXExecutablePair(code, noNullCode, pageSize)
	return err
}

func (cp *CompiledPacked) mapCode(code []byte) error {
	var err error
	cp.mem, cp.codePtr, _, err = mapWXExecutablePair(code, nil, nativePageSize())
	return err
}

func (e *execEntry) release() {
	if e.mem != nil {
		mem := e.mem
		if err := unix.Munmap(mem); err != nil {
			// Leave e.mem intact so live charge stays exact.
			return
		}
		recordExecFree(uint64(cap(mem)))
		e.mem = nil
		e.codePtr = 0
		e.codeNoNullPtr = 0
	}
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
		unsafe.Sizeof(a) != batchArgsSize {
		panic("exprjit: batchArgs ABI offset mismatch")
	}
}

// evalExecEntry executes a pinned execEntry without allocating a CompiledProgram
// handle or registering a finalizer.
func evalExecEntry(entry *execEntry, in *EvalInput, res *EvalResult) error {
	if entry == nil || entry.vp == nil || res == nil {
		return ErrBounds
	}
	return evalNativeCore(entry, entry.vp, in, res)
}

// Eval executes cp in MorselRows chunks with adaptive per-sub-block NULL
// dispatch so Go safepoints and async preemption remain responsive.
// Performs 0 B/op and 0 allocs/op warm.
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
	if (p.Sink == SinkHashGroupSum || p.Sink == SinkHashGroupMinMaxSumCount) && len(in.HashKeys) > 0 {
		args.HashKeysPtr = uintptr(unsafe.Pointer(&in.HashKeys[0]))
		if p.HasGroupCol2 && len(in.HashKeys2) > 0 {
			args.HashKeys2Ptr = uintptr(unsafe.Pointer(&in.HashKeys2[0]))
		}
		args.HashSumsPtr = uintptr(unsafe.Pointer(&in.HashSums[0]))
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
	// Branchless SinkFilterIndices writes outIndices[outCount] before incrementing;
	// only select it when res.Count + RowCount is guaranteed <= len(OutIndices).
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
		// Recompute stack-derived pointers immediately before entering NOSPLIT
		// callJITCode so a stack copy/shrink between morsels can never leave
		// stale uintptr values in args.
		args.Spill = uintptr(unsafe.Pointer(&spill[0]))
		if p.Sink == SinkMultiAgg {
			args.MultiAggOutPtr = uintptr(unsafe.Pointer(&aggSlots[0]))
		}
		if useNoNull && colHasNull == 0 {
			callJITCode(noNullPtr, uintptr(unsafe.Pointer(&args)))
		} else {
			callJITCode(codePtr, uintptr(unsafe.Pointer(&args)))
		}
	}

	// Execute in MorselRows (16,384) chunks so GC safepoints never stall.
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

		// Adaptive sub-block coalescing: consecutive clean 1024-row blocks run
		// together on NEON/AVX2; consecutive dirty blocks coalesce into one call.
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

	// Keep entry and all borrowed Go slices alive until after the final native call returns.
	runtime.KeepAlive(entry)
	runtime.KeepAlive(in)
	runtime.KeepAlive(&spill)
	runtime.KeepAlive(&aggSlots)
	runtime.KeepAlive(&args)
	return nil
}

func mapWXExecutablePair(code, noNullCode []byte, pageSize int) ([]byte, uintptr, uintptr, error) {
	noNullOff, total, allocLen := codeLayout(code, noNullCode, pageSize)
	if allocLen == 0 {
		return nil, 0, 0, ErrVerifyRejected
	}
	mem, err := unix.Mmap(-1, 0, allocLen, unix.PROT_READ|unix.PROT_WRITE, unix.MAP_ANON|unix.MAP_PRIVATE)
	if err != nil {
		return nil, 0, 0, err
	}
	recordExecAlloc(uint64(cap(mem)))
	copy(mem, code)
	if len(noNullCode) > 0 {
		copy(mem[noNullOff:], noNullCode)
	}
	if err := unix.Mprotect(mem, unix.PROT_READ|unix.PROT_EXEC); err != nil {
		if uerr := unix.Munmap(mem); uerr == nil {
			recordExecFree(uint64(cap(mem)))
		}
		return nil, 0, 0, err
	}
	ptr := uintptr(unsafe.Pointer(&mem[0]))
	var noNullPtr uintptr
	if len(noNullCode) > 0 {
		noNullPtr = ptr + uintptr(noNullOff)
	}
	flushICacheHost(ptr, uintptr(total))
	return mem, ptr, noNullPtr, nil
}

// CompiledPacked holds a verified native zero-decompression packed-column
// SIMD kernel (or safe pure-Go fallback) with strict W^X lifecycle.
type CompiledPacked struct {
	q        PackedQuery
	pl       packedPlan
	mem      []byte
	codePtr  uintptr
	native   bool
	released atomic.Bool
}

// IsNative reports whether cp executes verified native machine code.
func (cp *CompiledPacked) IsNative() bool { return cp != nil && cp.native }

// Release unmaps the executable page backing cp.
func (cp *CompiledPacked) Release() {
	if cp != nil && cp.released.CompareAndSwap(false, true) {
		runtime.SetFinalizer(cp, nil)
		if cp.mem != nil {
			mem := cp.mem
			if err := unix.Munmap(mem); err != nil {
				cp.released.Store(false)
				return
			}
			recordExecFree(uint64(cap(mem)))
			cp.mem = nil
			cp.codePtr = 0
			cp.native = false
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
	callJITCode(cp.codePtr, uintptr(unsafe.Pointer(&args)))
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
