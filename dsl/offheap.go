package dsl

import (
	exprjit "github.com/thesyncim/vibeexpr"
	"github.com/thesyncim/vibemem"
	"github.com/thesyncim/vibemem/memlife"
)

// NewOffHeapScratch allocates a GC-invisible Scratch backed by a vibemem.Allocator
// lease. When alloc is nil, exprjit.DefaultOffHeapAllocator() is used. Call
// Close() when finished to return memory to vibemem immediately.
func NewOffHeapScratch(alloc *vibemem.Allocator, maxGroups int) (*Scratch, error) {
	if alloc == nil {
		alloc = exprjit.DefaultOffHeapAllocator()
	}
	ps, err := exprjit.NewOffHeapPipelineScratch(alloc, maxGroups, 0)
	if err != nil {
		return nil, err
	}
	s := &Scratch{ps: ps}
	if len(ps.HashKeys) > 0 {
		s.groups = make([]GroupRow, len(ps.HashKeys))
	}
	return s, nil
}

// OffHeapScratchPool pools GC-invisible Scratch instances backed by
// vibemem/memlife.Pool and exprjit.OffHeapScratchPool.
type OffHeapScratchPool struct {
	psPool      *exprjit.OffHeapScratchPool
	scratchPool memlife.Pool[Scratch]
}

// NewOffHeapScratchPool creates a pool of off-heap Scratch buffers sized for
// maxGroups hash-group slots. When alloc is nil, exprjit.DefaultOffHeapAllocator()
// is used.
func NewOffHeapScratchPool(alloc *vibemem.Allocator, maxGroups int) *OffHeapScratchPool {
	return &OffHeapScratchPool{
		psPool: exprjit.NewOffHeapScratchPool(alloc, maxGroups, 0),
		scratchPool: memlife.NewPool(nil, func(s *Scratch) bool {
			s.ps = nil
			s.hashTouchedValid = false
			s.hashTouchedLen = 0
			return true
		}),
	}
}

// Get retrieves a reusable off-heap Scratch (0 B/op, 0 allocs/op warm).
func (p *OffHeapScratchPool) Get() (*Scratch, error) {
	if p == nil || p.psPool == nil {
		return nil, exprjit.ErrBounds
	}
	ps, err := p.psPool.Get()
	if err != nil {
		return nil, err
	}
	s := p.scratchPool.Get()
	s.ps = ps
	s.hashTouchedValid = false
	s.hashTouchedLen = 0
	if len(ps.HashKeys) > 0 {
		if cap(s.groups) < len(ps.HashKeys) {
			s.groups = make([]GroupRow, len(ps.HashKeys))
		} else {
			s.groups = s.groups[:len(ps.HashKeys)]
		}
	} else {
		s.groups = s.groups[:0]
	}
	return s, nil
}

// Put resets s and returns both the underlying off-heap PipelineScratch and the
// Scratch wrapper to their memlife.Pools. Safe on nil receivers or nil arguments.
func (p *OffHeapScratchPool) Put(s *Scratch) {
	if p == nil || p.psPool == nil || s == nil {
		return
	}
	if s.ps != nil {
		p.psPool.Put(s.ps)
	}
	p.scratchPool.Put(s)
}

// Close releases any off-heap vibemem lease held by s. Idempotent and safe on
// heap-allocated or nil Scratch instances.
func (s *Scratch) Close() error {
	if s == nil || s.ps == nil {
		return nil
	}
	return s.ps.Close()
}
