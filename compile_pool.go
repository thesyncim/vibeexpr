package exprjit

import (
	"github.com/thesyncim/vibemem/memlife"
)

type oracleDedupNode struct {
	uIdx int
	next int
}

// CompileScratch holds reusable scratch buffers for cold IR verification,
// optimization, batch deduplication, and assembler encoding scratch.
// Pooled via vibemem/memlife.Pool (zero raw sync.Pool, zero unsafe).
type CompileScratch struct {
	Types         [MaxOps]ValueType
	OptNodes      [MaxOps]Node
	Words         []uint32
	Raw           []byte
	dedupHeads    map[uint64]int
	dedupChain    []oracleDedupNode
	dedupUnique   []*Program
	dedupRemap    []int
	dedupAssigned []bool
}

const (
	compileScratchInitWords = 256
	compileScratchInitRaw   = 1024
	compileScratchMaxWords  = 16384
	compileScratchMaxRaw    = 65536
	compileScratchMaxDedup  = 4096
)

var compileScratchPool = memlife.NewPool(
	func() *CompileScratch {
		return &CompileScratch{
			Words: make([]uint32, 0, compileScratchInitWords),
			Raw:   make([]byte, 0, compileScratchInitRaw),
		}
	},
	func(s *CompileScratch) bool {
		if s == nil {
			return false
		}
		if cap(s.Words) > compileScratchMaxWords {
			s.Words = make([]uint32, 0, compileScratchInitWords)
		} else {
			s.Words = s.Words[:0]
		}
		if cap(s.Raw) > compileScratchMaxRaw {
			s.Raw = make([]byte, 0, compileScratchInitRaw)
		} else {
			s.Raw = s.Raw[:0]
		}
		if cap(s.dedupUnique) > compileScratchMaxDedup {
			s.dedupHeads = nil
			s.dedupChain = nil
			s.dedupUnique = nil
			s.dedupRemap = nil
			s.dedupAssigned = nil
		} else {
			if s.dedupHeads != nil {
				clear(s.dedupHeads)
			}
			clear(s.dedupUnique)
			s.dedupChain = s.dedupChain[:0]
			s.dedupUnique = s.dedupUnique[:0]
			s.dedupRemap = s.dedupRemap[:0]
			s.dedupAssigned = s.dedupAssigned[:0]
		}
		return true
	},
)

// AcquireCompileScratch borrows a reusable CompileScratch from the package
// memlife.Pool. Call ReleaseCompileScratch when done.
func AcquireCompileScratch() *CompileScratch {
	return compileScratchPool.Get()
}

// ReleaseCompileScratch resets and returns s to the package memlife.Pool.
func ReleaseCompileScratch(s *CompileScratch) {
	if s == nil {
		return
	}
	compileScratchPool.Put(s)
}

// Reset clears variable-length scratch buffers without discarding backing arrays.
func (s *CompileScratch) Reset() {
	s.Words = s.Words[:0]
	s.Raw = s.Raw[:0]
	if s.dedupHeads != nil {
		clear(s.dedupHeads)
	}
	clear(s.dedupUnique)
	s.dedupChain = s.dedupChain[:0]
	s.dedupUnique = s.dedupUnique[:0]
	s.dedupRemap = s.dedupRemap[:0]
	s.dedupAssigned = s.dedupAssigned[:0]
}

// VerifyIRPooled validates p using pooled scratch storage for type checking.
// Returns a newly owned VerifiedProgram (without retaining the pooled buffer).
func VerifyIRPooled(p *Program) (*VerifiedProgram, error) {
	s := AcquireCompileScratch()
	defer ReleaseCompileScratch(s)
	var vp VerifiedProgram
	if err := p.verifyOpts(&vp, true, false, &s.Types); err != nil {
		return nil, err
	}
	vp.Program = p.clone()
	vp.FP = vp.Program.Fingerprint()
	return &vp, nil
}

// OptimizePooled runs 3VL-exact optimization using pooled node storage and
// returns a Program whose Nodes slice references s.OptNodes (valid until s is
// released or reused).
func (s *CompileScratch) OptimizePooled(p *Program) (Program, error) {
	if err := p.verifyOpts(nil, true, false, &s.Types); err != nil {
		return Program{}, err
	}
	out, _ := p.optimizeCore(nil, s.OptNodes[:0])
	return out, nil
}

// ensureDedup prepares reusable batch-dedup containers sized for n programs.
func (s *CompileScratch) ensureDedup(n int) {
	if s.dedupHeads == nil {
		s.dedupHeads = make(map[uint64]int, n)
	} else {
		clear(s.dedupHeads)
	}
	if cap(s.dedupChain) < n {
		s.dedupChain = make([]oracleDedupNode, 0, n)
	} else {
		s.dedupChain = s.dedupChain[:0]
	}
	if cap(s.dedupUnique) < n {
		s.dedupUnique = make([]*Program, 0, n)
	} else {
		clear(s.dedupUnique)
		s.dedupUnique = s.dedupUnique[:0]
	}
	if cap(s.dedupRemap) < n {
		s.dedupRemap = make([]int, n)
	} else {
		s.dedupRemap = s.dedupRemap[:n]
	}
}

func (s *CompileScratch) ensureDedupAssigned(n int) []bool {
	if cap(s.dedupAssigned) < n {
		s.dedupAssigned = make([]bool, n)
	} else {
		s.dedupAssigned = s.dedupAssigned[:n]
		clear(s.dedupAssigned)
	}
	return s.dedupAssigned
}
