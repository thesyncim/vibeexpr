package exprjit

import (
	"sync"
	"sync/atomic"
)

const tieredShardCount = 16

type tieredEntry struct {
	hits     atomic.Uint64
	compiled atomic.Pointer[CompiledProgram]
}

type tieredShard struct {
	mu      sync.RWMutex
	entries map[uint64]*tieredEntry
}

// TieredExecutor combines fast pure-Go evaluation (for cold, tiny batches) with
// automatic promotion to verified native machine code in a shared CodeCache
// once a program sees either >= PromoteRows rows or >= PromoteHits calls.
// Safe for concurrent use across goroutines with 0 B/op and 0 allocs/op warm.
type TieredExecutor struct {
	cache       *CodeCache
	promoteRows int
	promoteHits uint64
	shards      [tieredShardCount]tieredShard
}

// NewTieredExecutor creates a TieredExecutor backed by a bounded CodeCache.
// Passing <= 0 for maxCodeBytes, promoteRows, or promoteHits uses sensible defaults
// (DefaultCodeCacheBytes, 4096 rows, 4 hits).
func NewTieredExecutor(maxCodeBytes, promoteRows, promoteHits int) *TieredExecutor {
	if promoteRows <= 0 {
		promoteRows = 4096
	}
	if promoteHits <= 0 {
		promoteHits = 4
	}
	te := &TieredExecutor{
		cache:       NewCodeCache(maxCodeBytes),
		promoteRows: promoteRows,
		promoteHits: uint64(promoteHits),
	}
	for i := range te.shards {
		te.shards[i].entries = make(map[uint64]*tieredEntry)
	}
	return te
}

// Cache returns the underlying bounded CodeCache.
func (e *TieredExecutor) Cache() *CodeCache {
	if e == nil {
		return nil
	}
	return e.cache
}

// Close releases all compiled native code mappings retained by the executor.
func (e *TieredExecutor) Close() error {
	if e == nil || e.cache == nil {
		return nil
	}
	for i := range e.shards {
		sh := &e.shards[i]
		sh.mu.Lock()
		for k, ent := range sh.entries {
			if cp := ent.compiled.Swap(nil); cp != nil {
				cp.Release()
			}
			delete(sh.entries, k)
		}
		sh.mu.Unlock()
	}
	return e.cache.Close()
}

// IsCompiled reports whether p currently has a promoted native handle.
func (e *TieredExecutor) IsCompiled(p *Program) bool {
	if e == nil || p == nil {
		return false
	}
	fp := p.Fingerprint()
	sh := &e.shards[fp&(tieredShardCount-1)]
	sh.mu.RLock()
	ent := sh.entries[fp]
	sh.mu.RUnlock()
	return ent != nil && ent.compiled.Load() != nil
}

// Eval runs p over in, accumulating into res. Cold/tiny calls run through the
// fast pure-Go path; hot or large calls promote to verified native code and
// remain 0 B/op, 0 allocs/op warm.
func (e *TieredExecutor) Eval(p *Program, in *EvalInput, res *EvalResult) error {
	if e == nil || p == nil || in == nil || res == nil {
		return ErrBounds
	}
	fp := p.Fingerprint()
	sh := &e.shards[fp&(tieredShardCount-1)]
	sh.mu.RLock()
	ent := sh.entries[fp]
	sh.mu.RUnlock()

	if ent != nil {
		if cp := ent.compiled.Load(); cp != nil {
			return cp.Eval(in, res)
		}
	}

	if ent == nil {
		sh.mu.Lock()
		ent = sh.entries[fp]
		if ent == nil {
			ent = &tieredEntry{}
			sh.entries[fp] = ent
		}
		sh.mu.Unlock()
	}

	hits := ent.hits.Add(1)
	if in.RowCount >= e.promoteRows || hits >= e.promoteHits {
		if cp, err := e.cache.Compile(p); err == nil {
			if !ent.compiled.CompareAndSwap(nil, cp) {
				cp.Release()
				cp = ent.compiled.Load()
			}
			if cp != nil {
				return cp.Eval(in, res)
			}
		}
	}
	if err := p.CheckBounds(in); err != nil {
		return err
	}
	if p.Sink == SinkTopKF64 {
		return p.evalTopKF64Fast(in, res)
	}
	if p.evalFallbackFastNoNull(in, res) {
		return nil
	}
	return EvalInterpreted(p, in, res)
}
