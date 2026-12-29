package dsl

import (
	exprjit "github.com/thesyncim/vibeexpr"
	"github.com/thesyncim/vibemem"
)

// NewOffHeapScratch allocates a GC-invisible Scratch backed by a vibemem.Allocator
// lease. Call Close() when finished to return memory to vibemem immediately.
func NewOffHeapScratch(alloc *vibemem.Allocator, maxGroups int) (*Scratch, error) {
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

// Close releases any off-heap vibemem lease held by s. Idempotent and safe on
// heap-allocated or nil Scratch instances.
func (s *Scratch) Close() error {
	if s == nil || s.ps == nil {
		return nil
	}
	return s.ps.Close()
}
