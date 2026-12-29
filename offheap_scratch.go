package exprjit

import "github.com/thesyncim/vibemem"

// NewOffHeapPipelineScratch allocates a GC-invisible PipelineScratch whose
// working arrays (indices, hash tables, touched log, and top-K heap) are carved
// from a single vibemem.Allocator lease. Call Close() when finished to return
// the slab immediately to vibemem (enabling MADV_DONTNEED reclamation and
// -tags memguard hardware guard-page sanitization).
func NewOffHeapPipelineScratch(alloc *vibemem.Allocator, maxGroups, topK int) (*PipelineScratch, error) {
	if alloc == nil {
		return NewPipelineScratch(maxGroups, topK), nil
	}
	capPow2 := 0
	if maxGroups > 0 {
		capPow2 = nextPow2Int(maxGroups)
	}
	// Layout (all 8-byte aligned):
	//   Indices:     pipelineWireMorselRows * 4 B
	//   HashKeys:    capPow2 * 8 B
	//   HashKeys2:   capPow2 * 8 B
	//   HashSums:    capPow2 * 8 B
	//   HashCounts:  capPow2 * 8 B
	//   HashMins:    capPow2 * 8 B
	//   HashMaxs:    capPow2 * 8 B
	//   HashTouched: capPow2 * 4 B
	//   TopKIdx:     topK * 4 B
	//   TopKScore:   topK * 8 B
	idxBytes := align8(pipelineWireMorselRows * 4)
	hashBytes := align8(capPow2 * 8)
	touchedBytes := align8(capPow2 * 4)
	topKIdxBytes := align8(max(topK, 0) * 4)
	topKScoreBytes := align8(max(topK, 0) * 8)
	total := idxBytes + hashBytes*6 + touchedBytes + topKIdxBytes + topKScoreBytes

	lease, err := alloc.Acquire(total)
	if err != nil {
		return nil, err
	}
	buf := lease.Bytes()
	clear(buf[:total])
	sc := &PipelineScratch{
		lease:   lease,
		offHeap: true,
	}
	if !carveOffHeapScratch(buf[:total], sc, capPow2, max(topK, 0)) {
		lease.Release()
		return NewPipelineScratch(maxGroups, topK), nil
	}
	return sc, nil
}

func align8(n int) int { return (n + 7) &^ 7 }

// Close releases any backing vibemem.Lease held by s. Idempotent and safe on
// heap-allocated or nil PipelineScratch instances.
func (s *PipelineScratch) Close() error {
	if s == nil || !s.offHeap {
		return nil
	}
	s.offHeap = false
	s.Indices = nil
	s.HashKeys = nil
	s.HashKeys2 = nil
	s.HashSums = nil
	s.HashCounts = nil
	s.HashMins = nil
	s.HashMaxs = nil
	s.HashTouched = nil
	s.TopKIdx = nil
	s.TopKScore = nil
	s.lease.Release()
	return nil
}
