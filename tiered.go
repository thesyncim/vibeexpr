package exprjit

import (
	"runtime"
	"sync"
	"sync/atomic"
)

const (
	tieredShardCount = 16
	tieredFastSlots  = 32 // 512 lock-free inline fast slots across 16 shards
)

type tieredEntry struct {
	fp       uint64
	origProg Program
	hits     atomic.Uint64
	compiled atomic.Pointer[CompiledProgram]
}

type tieredSlot struct {
	key uint64
	ent *tieredEntry
}

type tieredShard struct {
	// Lock-free atomic fast-slot table for hot promoted entries.
	fast    [tieredFastSlots]atomic.Pointer[tieredEntry]
	active  atomic.Int64 // in-flight compiled Eval calls; drained by Close before Release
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

func (sh *tieredShard) lookupTableLocked(fp uint64, p *Program) *tieredEntry {
	if sh.count == 0 || p == nil {
		return nil
	}
	mask := uint64(len(sh.entries) - 1)
	i := mixExecFP(fp) & mask
	for {
		sl := sh.entries[i]
		if sl.ent == nil {
			return nil
		}
		if sl.key == fp && sl.ent.origProg.Equal(p) {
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
		if sl.key == fp && sl.ent.origProg.Equal(&ent.origProg) {
			sh.entries[i].ent = ent
			return
		}
		i = (i + 1) & mask
	}
}

func (sh *tieredShard) lookupFast(fp uint64, p *Program) *tieredEntry {
	if p == nil {
		return nil
	}
	idx := mixExecFP(fp) & (tieredFastSlots - 1)
	for range 4 {
		ent := sh.fast[idx].Load()
		if ent == nil {
			return nil
		}
		if ent.fp == fp && ent.origProg.Equal(p) {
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
// Promoted lookups probe a sharded lock-free atomic fast-slot table with exact
// structural Program.Equal confirmation, taking zero mutexes, 0 B/op, and 0 allocs/op.
type TieredExecutor struct {
	cache       *CodeCache
	promoteRows int
	promoteHits uint64
	closed      atomic.Bool
	closeMu     sync.Mutex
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

// Close drains in-flight promoted evaluations, releases all compiled native
// code handles retained by the executor, and closes the backing CodeCache.
func (e *TieredExecutor) Close() error {
	if e == nil || e.cache == nil {
		return nil
	}
	e.closeMu.Lock()
	defer e.closeMu.Unlock()
	if e.closed.Load() {
		return nil
	}
	e.closed.Store(true)
	var toRelease []*CompiledProgram
	for i := range e.shards {
		sh := &e.shards[i]
		sh.mu.Lock()
		for j := range sh.fast {
			sh.fast[j].Store(nil)
		}
		for j, sl := range sh.entries {
			if sl.ent != nil {
				if cp := sl.ent.compiled.Swap(nil); cp != nil {
					toRelease = append(toRelease, cp)
				}
				sh.entries[j] = tieredSlot{}
			}
		}
		sh.count = 0
		sh.mu.Unlock()
		for sh.active.Load() != 0 {
			runtime.Gosched()
		}
	}
	for _, cp := range toRelease {
		cp.Release()
	}
	return e.cache.Close()
}

// IsCompiled reports whether p currently has a promoted native handle.
func (e *TieredExecutor) IsCompiled(p *Program) bool {
	if e == nil || p == nil || e.closed.Load() {
		return false
	}
	fp := p.Fingerprint()
	sh := &e.shards[fp&(tieredShardCount-1)]
	if ent := sh.lookupFast(fp, p); ent != nil && ent.compiled.Load() != nil {
		return true
	}
	sh.mu.RLock()
	ent := sh.lookupTableLocked(fp, p)
	compiled := ent != nil && ent.compiled.Load() != nil
	sh.mu.RUnlock()
	return compiled
}

// Eval runs p over in, accumulating into res. Cold/tiny calls run through the
// fast pure-Go path; hot or large calls promote to verified native code.
// Warm promoted hits perform lock-free atomic fast-slot lookup with structural
// Program.Equal verification, taking zero mutexes, 0 B/op, and 0 allocs/op.
func (e *TieredExecutor) Eval(p *Program, in *EvalInput, res *EvalResult) error {
	if e == nil || p == nil || in == nil || res == nil {
		return ErrBounds
	}
	fp := p.Fingerprint()
	sh := &e.shards[fp&(tieredShardCount-1)]

	// Lock-free atomic fast-slot path for promoted entries.
	if ent := sh.lookupFast(fp, p); ent != nil {
		sh.active.Add(1)
		if cp := ent.compiled.Load(); cp != nil {
			err := cp.Eval(in, res)
			sh.active.Add(-1)
			return err
		}
		sh.active.Add(-1)
	}

	if e.closed.Load() {
		return ErrCacheClosed
	}

	sh.mu.RLock()
	if e.closed.Load() {
		sh.mu.RUnlock()
		return ErrCacheClosed
	}
	ent := sh.lookupTableLocked(fp, p)
	if ent != nil {
		sh.active.Add(1)
		if cp := ent.compiled.Load(); cp != nil {
			sh.insertFast(ent)
			sh.mu.RUnlock()
			err := cp.Eval(in, res)
			sh.active.Add(-1)
			return err
		}
		sh.active.Add(-1)
	}
	sh.mu.RUnlock()

	if ent == nil {
		sh.mu.Lock()
		if e.closed.Load() {
			sh.mu.Unlock()
			return ErrCacheClosed
		}
		ent = sh.lookupTableLocked(fp, p)
		if ent == nil {
			ent = &tieredEntry{fp: fp, origProg: p.clone()}
			sh.insertTableLocked(fp, ent)
		}
		sh.mu.Unlock()
	}

	hits := ent.hits.Add(1)
	if in.RowCount >= e.promoteRows || hits >= e.promoteHits {
		cp, err := e.cache.Compile(p)
		if err == ErrCacheClosed {
			return ErrCacheClosed
		}
		if err == nil {
			sh.mu.Lock()
			if e.closed.Load() {
				sh.mu.Unlock()
				cp.Release()
				return ErrCacheClosed
			}
			if !ent.compiled.CompareAndSwap(nil, cp) {
				cp.Release()
				cp = ent.compiled.Load()
			} else {
				sh.insertFast(ent)
			}
			sh.active.Add(1)
			sh.mu.Unlock()
			if cp != nil {
				err = cp.Eval(in, res)
				sh.active.Add(-1)
				return err
			}
			sh.active.Add(-1)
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
