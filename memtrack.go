package exprjit

import "sync/atomic"

// MemoryStats is a point-in-time snapshot of native executable W^X mapping
// lifecycle counters across all CodeCache and CompiledPacked allocations.
type MemoryStats struct {
	LiveBytes     uint64
	LiveAllocs    uint64
	PeakBytes     uint64
	TotalAllocs   uint64
	TotalFrees    uint64
	UseAfterClose uint64
}

// execMemCounters is padded to 128 bytes to avoid false sharing on Apple
// Silicon and x86 prefetcher pairs.
type execMemCounters struct {
	liveBytes     atomic.Int64
	liveAllocs    atomic.Int64
	peakBytes     atomic.Int64
	totalAllocs   atomic.Uint64
	totalFrees    atomic.Uint64
	useAfterClose atomic.Uint64
	_             [80]byte
}

var execMem execMemCounters

func recordExecAlloc(size uint64) {
	execMem.totalAllocs.Add(1)
	execMem.liveAllocs.Add(1)
	cur := execMem.liveBytes.Add(int64(size))
	for {
		peak := execMem.peakBytes.Load()
		if cur <= peak {
			return
		}
		if execMem.peakBytes.CompareAndSwap(peak, cur) {
			return
		}
	}
}

func recordExecFree(size uint64) {
	execMem.totalFrees.Add(1)
	execMem.liveAllocs.Add(-1)
	execMem.liveBytes.Add(-int64(size))
}

func recordExecUseAfterClose() {
	execMem.useAfterClose.Add(1)
}

// ExecMemoryStats returns a point-in-time snapshot of native executable W^X
// mapping memory lifecycle counters.
func ExecMemoryStats() MemoryStats {
	return MemoryStats{
		LiveBytes:     uint64(max(execMem.liveBytes.Load(), 0)),
		LiveAllocs:    uint64(max(execMem.liveAllocs.Load(), 0)),
		PeakBytes:     uint64(max(execMem.peakBytes.Load(), 0)),
		TotalAllocs:   execMem.totalAllocs.Load(),
		TotalFrees:    execMem.totalFrees.Load(),
		UseAfterClose: execMem.useAfterClose.Load(),
	}
}
