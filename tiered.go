package exprjit

import (
	"sync"
	"sync/atomic"
)

const (
	tieredShardCount = 16
	tieredFastSlots  = 32 // 512 lock-free inline fast slots across 16 shards
)

type tieredEntry struct {
	fp       uint64
	hits     atomic.Uint64
	compiled atomic.Pointer[CompiledProgram]
}

type tieredSlot struct {
	key uint64
	ent *tieredEntry
}

type tieredShard struct {
	// Lock-free open-addressed fast table for hot promoted entries.
	fast    [tieredFastSlots]atomic.Pointer[tieredEntry]
	mu      sync.RWMutex
	entries []tieredSlot
	count   int
}

func mixExecFP(k uint64) uint64 {
	k ^= k >> 33
	k *= 0xff51afd7ed558ccd
	k ^= k >> 33
	k *= 0xc4ceb9fe1a85ec53
	return k ^ (k >> 33)
}

func (sh *tieredShard) lookupTableLocked(fp uint64) *tieredEntry {
	if sh.count == 0 {
		return nil
	}
	mask := uint64(len(sh.entries) - 1)
	i := mixExecFP(fp) & mask
	for {
		sl := sh.entries[i]
		if sl.ent == nil {
			return nil
		}
		if sl.key == fp {
			return sl.ent
		}
		i = (i + 1) & mask
	}
}

func (sh *tieredShard) insertTableLocked(fp uint64, ent *tieredEntry) {
	if len(sh.entries) == 0 {
		sh.entries = make([]tieredSlot, 16)
	} else if (sh.count+1)*5 > len(sh.entries)*4 {
		old := sh.entries
		sh.entries = make([]tieredSlot, len(old)<<1)
		mask := uint64(len(sh.entries) - 1)
		for _, sl := range old {
			if sl.ent == nil {
				continue
			}
			j := mixExecFP(sl.key) & mask
			for sh.entries[j].ent != nil {
				j = (j + 1) & mask
			}
			sh.entries[j] = sl
		}
	}
	mask := uint64(len(sh.entries) - 1)
	i := mixExecFP(fp) & mask
	for {
		sl := sh.entries[i]
		if sl.ent == nil {
			sh.entries[i] = tieredSlot{key: fp, ent: ent}
			sh.count++
			return
		}
		if sl.key == fp {
			sh.entries[i].ent = ent
			return
		}
		i = (i + 1) & mask
	}
}

func (sh *tieredShard) lookupFast(fp uint64) *tieredEntry {
	idx := mixExecFP(fp) & (tieredFastSlots - 1)
	for range 4 {
		ent := sh.fast[idx].Load()
		if ent == nil {
			return nil
		}
		if ent.fp == fp {
			return ent
		}
		idx = (idx + 1) & (tieredFastSlots - 1)
	}
	return nil
}

func (sh *tieredShard) insertFast(ent *tieredEntry) {
	idx := mixExecFP(ent.fp) & (tieredFastSlots - 1)
	for range 4 {
		cur := sh.fast[idx].Load()
		if cur == ent {
			return
		}
		if cur == nil {
			if sh.fast[idx].CompareAndSwap(nil, ent) {
				return
			}
		}
		idx = (idx + 1) & (tieredFastSlots - 1)
	}
}

// TieredExecutor combines fast pure-Go evaluation (for cold, tiny batches) with
// automatic promotion to verified native machine code in a shared CodeCache
// once a program sees either >= PromoteRows rows or >= PromoteHits calls.
// Hot promoted hits take zero mutexes, 0 B/op, and 0 allocs/op.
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
		for j := range sh.fast {
			sh.fast[j].Store(nil)
		}
		for j, sl := range sh.entries {
			if sl.ent != nil {
				if cp := sl.ent.compiled.Swap(nil); cp != nil {
					cp.Release()
				}
				sh.entries[j] = tieredSlot{}
			}
		}
		sh.count = 0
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
	if ent := sh.lookupFast(fp); ent != nil && ent.compiled.Load() != nil {
		return true
	}
	sh.mu.RLock()
	ent := sh.lookupTableLocked(fp)
	sh.mu.RUnlock()
	return ent != nil && ent.compiled.Load() != nil
}

// Eval runs p over in, accumulating into res. Cold/tiny calls run through the
// fast pure-Go path; hot or large calls promote to verified native code and
// execute lock-free with 0 B/op, 0 allocs/op warm.
func (e *TieredExecutor) Eval(p *Program, in *EvalInput, res *EvalResult) error {
	if e == nil || p == nil || in == nil || res == nil {
		return ErrBounds
	}
	fp := p.Fingerprint()
	sh := &e.shards[fp&(tieredShardCount-1)]

	// Zero-mutex fast path for promoted entries.
	if ent := sh.lookupFast(fp); ent != nil {
		if cp := ent.compiled.Load(); cp != nil {
			return cp.Eval(in, res)
		}
	}

	sh.mu.RLock()
	ent := sh.lookupTableLocked(fp)
	sh.mu.RUnlock()

	if ent != nil {
		if cp := ent.compiled.Load(); cp != nil {
			sh.insertFast(ent)
			return cp.Eval(in, res)
		}
	}

	if ent == nil {
		sh.mu.Lock()
		ent = sh.lookupTableLocked(fp)
		if ent == nil {
			ent = &tieredEntry{fp: fp}
			sh.insertTableLocked(fp, ent)
		}
		sh.mu.Unlock()
	}

	hits := ent.hits.Add(1)
	if in.RowCount >= e.promoteRows || hits >= e.promoteHits {
		if cp, err := e.cache.Compile(p); err == nil {
			if !ent.compiled.CompareAndSwap(nil, cp) {
				cp.Release()
				cp = ent.compiled.Load()
			} else {
				sh.insertFast(ent)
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
