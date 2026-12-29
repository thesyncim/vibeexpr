package exprjit

import (
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/thesyncim/vibemem"
	"github.com/thesyncim/vibemem/memlife"
)

var (
	defaultOffHeapOnce  sync.Once
	defaultOffHeapAlloc *vibemem.Allocator
)

// DefaultOffHeapAllocator returns the lazily initialized process-wide
// jemalloc-style off-heap vibemem.Allocator (zero GC scan, zero CGO).
func DefaultOffHeapAllocator() *vibemem.Allocator {
	defaultOffHeapOnce.Do(func() {
		defaultOffHeapAlloc = vibemem.New()
	})
	return defaultOffHeapAlloc
}

type offHeapLeaseBox struct {
	lease  vibemem.Lease
	closed atomic.Bool
}

func releaseOffHeapLeaseBox(lb *offHeapLeaseBox) {
	if lb == nil || !lb.closed.CompareAndSwap(false, true) {
		return
	}
	lb.lease.Release()
}

func clampMaxAggs(maxAggs int) int {
	if maxAggs < 0 {
		return 0
	}
	if maxAggs > MaxAggs {
		return MaxAggs
	}
	return maxAggs
}

func offHeapMultiAggScratchBytes(capPow2, maxAggs, topK int) int {
	// Layout (all 8-byte aligned):
	//   Indices:       pipelineWireMorselRows * 4 B
	//   HashKeys:      capPow2 * 8 B
	//   HashKeys2:     capPow2 * 8 B
	//   HashSums:      capPow2 * 8 B
	//   HashCounts:    capPow2 * 8 B
	//   HashMins:      capPow2 * 8 B
	//   HashMaxs:      capPow2 * 8 B
	//   HashTouched:   capPow2 * 4 B
	//   TopKIdx:       topK * 4 B
	//   TopKScore:     topK * 8 B
	//   HashAggVals:   maxAggs * capPow2 * 8 B
	//   HashAggCounts: maxAggs * capPow2 * 8 B
	idxBytes := align8(pipelineWireMorselRows * 4)
	hashBytes := align8(capPow2 * 8)
	touchedBytes := align8(capPow2 * 4)
	topKIdxBytes := align8(max(topK, 0) * 4)
	topKScoreBytes := align8(max(topK, 0) * 8)
	aggBytes := 0
	if capPow2 > 0 && maxAggs > 0 {
		aggBytes = hashBytes * 2 * maxAggs
	}
	return idxBytes + hashBytes*6 + touchedBytes + topKIdxBytes + topKScoreBytes + aggBytes
}

// NewOffHeapPipelineScratch allocates a GC-invisible PipelineScratch whose
// working arrays (indices, hash tables, touched log, and top-K heap) are carved
// from a single vibemem.Allocator lease. When alloc is nil, it falls back to
// heap-allocated NewPipelineScratch for backward compatibility. Call Close()
// when finished to return the slab immediately to vibemem (enabling
// MADV_DONTNEED reclamation and -tags memguard guard-page sanitization).
func NewOffHeapPipelineScratch(alloc *vibemem.Allocator, maxGroups, topK int) (*PipelineScratch, error) {
	if alloc == nil {
		return NewPipelineScratch(maxGroups, topK), nil
	}
	return NewOffHeapMultiAggPipelineScratch(alloc, maxGroups, 0, topK)
}

// NewOffHeapMultiAggPipelineScratch allocates a GC-invisible PipelineScratch
// including HashAggVals and HashAggCounts for up to maxAggs (clamped to
// [0, MaxAggs]) hash aggregates. When alloc is nil, DefaultOffHeapAllocator()
// is used. A runtime.AddCleanup hook guarantees the off-heap lease is released
// even if Close() is omitted or the scratch is evicted from a memlife.Pool.
func NewOffHeapMultiAggPipelineScratch(alloc *vibemem.Allocator, maxGroups, maxAggs, topK int) (*PipelineScratch, error) {
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	maxAggs = clampMaxAggs(maxAggs)
	capPow2 := 0
	if maxGroups > 0 {
		capPow2 = nextPow2Int(maxGroups)
	}
	total := offHeapMultiAggScratchBytes(capPow2, maxAggs, topK)

	lease, err := alloc.Acquire(total)
	if err != nil {
		return nil, err
	}
	buf := lease.Bytes()
	clear(buf[:total])
	lb := &offHeapLeaseBox{lease: lease}
	sc := &PipelineScratch{
		leaseBox: lb,
		offHeap:  true,
	}
	if !carveOffHeapMultiAggScratch(buf[:total], sc, capPow2, maxAggs, max(topK, 0)) {
		releaseOffHeapLeaseBox(lb)
		fallback := NewPipelineScratch(maxGroups, topK)
		if capPow2 > 0 && maxAggs > 0 {
			for i := range maxAggs {
				fallback.HashAggVals[i] = make([]int64, capPow2)
				fallback.HashAggCounts[i] = make([]uint64, capPow2)
			}
		}
		return fallback, nil
	}
	sc.cleanup = runtime.AddCleanup(sc, releaseOffHeapLeaseBox, lb)
	return sc, nil
}

// OffHeapScratchPool pools GC-invisible PipelineScratch slabs backed by
// vibemem/memlife.Pool and a vibemem.Allocator. Idle slabs evicted by GC still
// release their vibemem leases deterministically via runtime.AddCleanup.
type OffHeapScratchPool struct {
	alloc     *vibemem.Allocator
	maxGroups int
	maxAggs   int
	topK      int
	pool      memlife.Pool[PipelineScratch]
}

// NewOffHeapScratchPool creates a memlife.Pool-backed pool of off-heap
// PipelineScratch instances. Defaults alloc to DefaultOffHeapAllocator() when nil.
func NewOffHeapScratchPool(alloc *vibemem.Allocator, maxGroups, topK int) *OffHeapScratchPool {
	return NewOffHeapMultiAggScratchPool(alloc, maxGroups, 0, topK)
}

// NewOffHeapMultiAggScratchPool creates a memlife.Pool-backed pool of off-heap
// multi-aggregate PipelineScratch instances (clamping maxAggs to [0, MaxAggs]).
// Defaults alloc to DefaultOffHeapAllocator() when nil.
func NewOffHeapMultiAggScratchPool(alloc *vibemem.Allocator, maxGroups, maxAggs, topK int) *OffHeapScratchPool {
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	p := &OffHeapScratchPool{
		alloc:     alloc,
		maxGroups: maxGroups,
		maxAggs:   clampMaxAggs(maxAggs),
		topK:      topK,
	}
	p.pool = memlife.NewPool(
		func() *PipelineScratch { return nil },
		p.resetForPool,
	)
	return p
}

// Get returns a reusable off-heap PipelineScratch from the pool (0 B/op,
// 0 allocs/op warm) or leases a new off-heap slab from the configured allocator.
func (p *OffHeapScratchPool) Get() (*PipelineScratch, error) {
	if p == nil {
		return nil, ErrBounds
	}
	if sc := p.pool.Get(); sc != nil && sc.offHeap {
		return sc, nil
	}
	return NewOffHeapMultiAggPipelineScratch(p.alloc, p.maxGroups, p.maxAggs, p.topK)
}

// Put resets hash-table occupancy and caller slice references on sc and returns
// it to the pool. Nil or non-off-heap scratches are ignored.
func (p *OffHeapScratchPool) Put(sc *PipelineScratch) {
	if p == nil {
		return
	}
	p.pool.Put(sc)
}

func (p *OffHeapScratchPool) resetForPool(sc *PipelineScratch) bool {
	if sc == nil || !sc.offHeap {
		return false
	}
	hc := len(sc.HashCounts)
	if hc > 0 {
		if sc.hashTouchedValid && sc.hashTouchedLen <= len(sc.HashTouched) && sc.hashTouchedLen*2 < hc {
			for _, slot := range sc.HashTouched[:sc.hashTouchedLen] {
				sc.HashCounts[slot] = 0
				for i := range p.maxAggs {
					if int(slot) < len(sc.HashAggCounts[i]) {
						sc.HashAggCounts[i][slot] = 0
					}
				}
			}
		} else {
			clear(sc.HashCounts[:hc])
			for i := range p.maxAggs {
				if len(sc.HashAggCounts[i]) > 0 {
					clear(sc.HashAggCounts[i])
				}
			}
		}
	}
	sc.hashTouchedValid = false
	sc.hashTouchedLen = 0
	sc.EvalIn = EvalInput{}
	sc.EvalRes = EvalResult{}
	return true
}

func align8(n int) int { return (n + 7) &^ 7 }

// Close releases any backing vibemem.Lease held by s and stops its cleanup hook.
// Idempotent and safe on heap-allocated or nil PipelineScratch instances.
func (s *PipelineScratch) Close() error {
	if s == nil || !s.offHeap {
		return nil
	}
	s.offHeap = false
	s.cleanup.Stop()
	s.Indices = nil
	s.HashKeys = nil
	s.HashKeys2 = nil
	s.HashSums = nil
	s.HashCounts = nil
	s.HashMins = nil
	s.HashMaxs = nil
	s.HashAggVals = [MaxAggs][]int64{}
	s.HashAggCounts = [MaxAggs][]uint64{}
	s.HashTouched = nil
	s.TopKIdx = nil
	s.TopKScore = nil
	s.EvalIn = EvalInput{}
	s.EvalRes = EvalResult{}
	s.hashTouchedValid = false
	s.hashTouchedLen = 0
	lb := s.leaseBox
	s.leaseBox = nil
	releaseOffHeapLeaseBox(lb)
	return nil
}

// OffHeapInt128HashScratch holds GC-invisible hash-group arrays for Int128
// workloads backed by a single 16-byte-aligned vibemem.Allocator lease.
type OffHeapInt128HashScratch struct {
	Keys     []Int128
	Sums     []Int128
	Counts   []uint64
	leaseBox *offHeapLeaseBox
	cleanup  runtime.Cleanup
	offHeap  bool
}

// NewOffHeapInt128HashScratch allocates off-heap Int128 hash-group arrays sized
// for at least maxGroups slots (rounded up to a power of 2). When alloc is nil,
// DefaultOffHeapAllocator() is used.
func NewOffHeapInt128HashScratch(alloc *vibemem.Allocator, maxGroups int) (*OffHeapInt128HashScratch, error) {
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	if maxGroups <= 0 {
		maxGroups = 1
	}
	capPow2 := nextPow2Int(maxGroups)
	// Reserve 15 bytes so Keys and Sums can be aligned to a 16-byte boundary.
	total := capPow2*16*2 + capPow2*8 + 15
	lease, err := alloc.Acquire(total)
	if err != nil {
		return nil, err
	}
	buf := lease.Bytes()
	clear(buf[:total])
	keys, sums, counts, ok := carveOffHeapInt128Hash(buf[:total], capPow2)
	if !ok {
		lease.Release()
		return &OffHeapInt128HashScratch{
			Keys:   make([]Int128, capPow2),
			Sums:   make([]Int128, capPow2),
			Counts: make([]uint64, capPow2),
		}, nil
	}
	lb := &offHeapLeaseBox{lease: lease}
	s := &OffHeapInt128HashScratch{
		Keys:     keys,
		Sums:     sums,
		Counts:   counts,
		leaseBox: lb,
		offHeap:  true,
	}
	s.cleanup = runtime.AddCleanup(s, releaseOffHeapLeaseBox, lb)
	return s, nil
}

// Clear resets all hash-group slot counts to empty with zero allocations.
func (s *OffHeapInt128HashScratch) Clear() {
	if s == nil {
		return
	}
	clear(s.Counts)
}

// Close releases the backing vibemem.Lease. Idempotent and safe on nil or
// heap-fallback instances.
func (s *OffHeapInt128HashScratch) Close() error {
	if s == nil || !s.offHeap {
		return nil
	}
	s.offHeap = false
	s.cleanup.Stop()
	s.Keys = nil
	s.Sums = nil
	s.Counts = nil
	lb := s.leaseBox
	s.leaseBox = nil
	releaseOffHeapLeaseBox(lb)
	return nil
}

// OffHeapStrView16HashScratch holds GC-invisible hash-group arrays for
// StringView16 workloads backed by a single 16-byte-aligned vibemem.Allocator lease.
type OffHeapStrView16HashScratch struct {
	Keys     []StringView16
	Sums     []int64
	Counts   []uint64
	leaseBox *offHeapLeaseBox
	cleanup  runtime.Cleanup
	offHeap  bool
}

// NewOffHeapStrView16HashScratch allocates off-heap StringView16 hash-group
// arrays sized for at least maxGroups slots (rounded up to a power of 2).
// When alloc is nil, DefaultOffHeapAllocator() is used.
func NewOffHeapStrView16HashScratch(alloc *vibemem.Allocator, maxGroups int) (*OffHeapStrView16HashScratch, error) {
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	if maxGroups <= 0 {
		maxGroups = 1
	}
	capPow2 := nextPow2Int(maxGroups)
	// Reserve 15 bytes so Keys can be aligned to a 16-byte boundary.
	total := capPow2*16 + capPow2*8*2 + 15
	lease, err := alloc.Acquire(total)
	if err != nil {
		return nil, err
	}
	buf := lease.Bytes()
	clear(buf[:total])
	keys, sums, counts, ok := carveOffHeapStrView16Hash(buf[:total], capPow2)
	if !ok {
		lease.Release()
		return &OffHeapStrView16HashScratch{
			Keys:   make([]StringView16, capPow2),
			Sums:   make([]int64, capPow2),
			Counts: make([]uint64, capPow2),
		}, nil
	}
	lb := &offHeapLeaseBox{lease: lease}
	s := &OffHeapStrView16HashScratch{
		Keys:     keys,
		Sums:     sums,
		Counts:   counts,
		leaseBox: lb,
		offHeap:  true,
	}
	s.cleanup = runtime.AddCleanup(s, releaseOffHeapLeaseBox, lb)
	return s, nil
}

// Clear resets all hash-group slot counts to empty with zero allocations.
func (s *OffHeapStrView16HashScratch) Clear() {
	if s == nil {
		return
	}
	clear(s.Counts)
}

// Close releases the backing vibemem.Lease. Idempotent and safe on nil or
// heap-fallback instances.
func (s *OffHeapStrView16HashScratch) Close() error {
	if s == nil || !s.offHeap {
		return nil
	}
	s.offHeap = false
	s.cleanup.Stop()
	s.Keys = nil
	s.Sums = nil
	s.Counts = nil
	lb := s.leaseBox
	s.leaseBox = nil
	releaseOffHeapLeaseBox(lb)
	return nil
}
