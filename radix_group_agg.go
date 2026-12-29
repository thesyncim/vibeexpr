package exprjit

import (
	"fmt"
	"math/bits"
	"runtime"
	"sync"
	"sync/atomic"

	"github.com/thesyncim/vibemem"
	"github.com/thesyncim/vibemem/memlife"
)

const (
	// DefaultRadixBits selects 64 radix partitions (2^6).
	DefaultRadixBits = 6
	// MinRadixBits is the minimum supported RadixBits value (16 partitions).
	MinRadixBits = 4
	// MaxRadixBits is the maximum supported RadixBits value (256 partitions).
	MaxRadixBits = 8
	// DefaultRadixTwoPassThresh switches from 1-pass L2 hash aggregation to
	// 2-pass radix-partitioned parallel aggregation at >= 16,384 rows.
	DefaultRadixTwoPassThresh = 16384

	radixChunkRows = 4096
	maxRadixParts  = 1 << MaxRadixBits

	// Compact AoS slot layout inside a single OffHeapInt64Slice (40 B/entry).
	rhKey    = 0
	rhCount  = 1
	rhSum    = 2
	rhMin    = 3
	rhMax    = 4
	rhStride = 5
)

// RadixGroupAggConfig configures a RadixParallelGroupAggExecutor.
type RadixGroupAggConfig struct {
	// RadixBits selects 2^RadixBits partitions (valid range [4, 8]; defaults to 6).
	RadixBits int
	// RadixShift is the right-shift applied to HashMix64(key) before masking,
	// matching SinkRadixPartition (valid range [0, 63]; defaults to 0).
	RadixShift uint8
	// Workers sets the parallel worker count for Pass 1 and Pass 2.
	// Defaults to runtime.GOMAXPROCS(0) when <= 0; clamped to >= 1.
	Workers int
	// TwoPassThreshold selects 2-pass radix partitioning when len(keys) >=
	// TwoPassThreshold and Workers > 1. Defaults to DefaultRadixTwoPassThresh.
	TwoPassThreshold int
	// Alloc supplies the off-heap vibemem allocator. When nil,
	// DefaultOffHeapAllocator() is used.
	Alloc *vibemem.Allocator
}

// RadixGroupAggResult holds grouped COUNT, SUM(int64), MIN(int64), and
// MAX(int64) arrays backed by off-heap vibemem storage owned by the executor.
// Returned slices remain valid until the next Execute call or Close.
type RadixGroupAggResult struct {
	Keys      []int64
	Counts    []uint64
	Sums      []int64
	Mins      []int64
	Maxs      []int64
	NumGroups int
	Used2Pass bool
}

type radixPhase uint8

const (
	radixPhaseHist radixPhase = iota
	radixPhaseScatter
	radixPhaseAgg
	radixPhaseCollect
)

type radixOutSpan struct {
	worker int
	start  int
	count  int
}

type radixHashTable struct {
	alloc      *vibemem.Allocator
	data       *OffHeapInt64Slice
	touched    *OffHeapUint64Slice
	capPow2    int
	groups     int
	denseClear bool
}

func newRadixHashTable(alloc *vibemem.Allocator) *radixHashTable {
	return &radixHashTable{alloc: alloc}
}

func (t *radixHashTable) release() {
	if t == nil {
		return
	}
	if t.data != nil {
		t.data.Release()
		t.data = nil
	}
	if t.touched != nil {
		t.touched.Release()
		t.touched = nil
	}
	t.capPow2 = 0
	t.groups = 0
	t.denseClear = false
}

func (t *radixHashTable) initOrReset(hintCap int) error {
	if t.capPow2 == 0 {
		capPow2 := max(nextPow2Int(hintCap), 64)
		return t.allocTable(capPow2)
	}
	if t.groups == 0 {
		return nil
	}
	data := t.data.Data()
	if t.denseClear || t.groups*4 >= t.capPow2 {
		clear(data)
	} else {
		touched := t.touched.Data()[:t.groups]
		for _, slot := range touched {
			data[int(slot)*rhStride+rhCount] = 0
		}
	}
	t.groups = 0
	t.denseClear = false
	return nil
}

func (t *radixHashTable) allocTable(capPow2 int) error {
	d, err := NewOffHeapInt64Slice(t.alloc, capPow2*rhStride)
	if err != nil {
		return err
	}
	if err := d.SetLen(capPow2 * rhStride); err != nil {
		d.Release()
		return err
	}
	tr, err := NewOffHeapUint64Slice(t.alloc, capPow2)
	if err != nil {
		d.Release()
		return err
	}
	if err := tr.SetLen(capPow2); err != nil {
		d.Release()
		tr.Release()
		return err
	}
	t.data = d
	t.touched = tr
	t.capPow2 = capPow2
	t.groups = 0
	t.denseClear = false
	return nil
}

func (t *radixHashTable) grow(slotShift uint) error {
	oldCap := t.capPow2
	newCap := oldCap * 2
	if newCap <= oldCap {
		return ErrBounds
	}
	newData, err := NewOffHeapInt64Slice(t.alloc, newCap*rhStride)
	if err != nil {
		return err
	}
	if err := newData.SetLen(newCap * rhStride); err != nil {
		newData.Release()
		return err
	}
	newTouched, err := NewOffHeapUint64Slice(t.alloc, newCap)
	if err != nil {
		newData.Release()
		return err
	}
	if err := newTouched.SetLen(newCap); err != nil {
		newData.Release()
		newTouched.Release()
		return err
	}

	oldD := t.data.Data()
	oldT := t.touched.Data()[:t.groups]
	newD := newData.Data()
	newT := newTouched.Data()
	mask := uint64(newCap - 1)

	for i, oldSlot := range oldT {
		ob := int(oldSlot) * rhStride
		key := oldD[ob+rhKey]
		h := HashMix64(uint64(key))
		slot := bits.RotateLeft64(h, -int(slotShift)) & mask
		for {
			nb := int(slot) * rhStride
			if newD[nb+rhCount] == 0 {
				newD[nb+rhKey] = key
				newD[nb+rhCount] = oldD[ob+rhCount]
				newD[nb+rhSum] = oldD[ob+rhSum]
				newD[nb+rhMin] = oldD[ob+rhMin]
				newD[nb+rhMax] = oldD[ob+rhMax]
				newT[i] = slot
				break
			}
			slot = (slot + 1) & mask
		}
	}

	t.data.Release()
	t.touched.Release()
	t.data = newData
	t.touched = newTouched
	t.capPow2 = newCap
	t.denseClear = false
	return nil
}

func (t *radixHashTable) insert(key, val int64, slotShift uint) error {
	if t.groups*2 >= t.capPow2 {
		if err := t.grow(slotShift); err != nil {
			return err
		}
	}
	data := t.data.Data()
	mask := uint64(t.capPow2 - 1)
	h := HashMix64(uint64(key))
	slot := bits.RotateLeft64(h, -int(slotShift)) & mask
	for {
		base := int(slot) * rhStride
		_ = data[base+rhMax]
		cnt := data[base+rhCount]
		if cnt == 0 {
			data[base+rhKey] = key
			data[base+rhCount] = 1
			data[base+rhSum] = val
			data[base+rhMin] = val
			data[base+rhMax] = val
			t.touched.Data()[t.groups] = slot
			t.groups++
			return nil
		}
		if data[base+rhKey] == key {
			data[base+rhCount] = cnt + 1
			data[base+rhSum] += val
			if val < data[base+rhMin] {
				data[base+rhMin] = val
			}
			if val > data[base+rhMax] {
				data[base+rhMax] = val
			}
			return nil
		}
		slot = (slot + 1) & mask
	}
}

func (t *radixHashTable) emitCompact(dst *OffHeapInt64Slice) (start, count int, err error) {
	count = t.groups
	if count == 0 {
		return dst.Len(), 0, nil
	}
	need := count * rhStride
	if dst.Cap()-dst.Len() < need {
		if err = dst.Grow(need); err != nil {
			return 0, 0, err
		}
	}
	start = dst.Len()
	if err = dst.SetLen(start + need); err != nil {
		return 0, 0, err
	}
	src := t.data.Data()
	out := dst.Data()[start : start+need]
	touched := t.touched.Data()[:count]
	for i, slot := range touched {
		sb := int(slot) * rhStride
		db := i * rhStride
		_ = src[sb+rhMax]
		_ = out[db+rhMax]
		out[db+rhKey] = src[sb+rhKey]
		out[db+rhCount] = src[sb+rhCount]
		out[db+rhSum] = src[sb+rhSum]
		out[db+rhMin] = src[sb+rhMin]
		out[db+rhMax] = src[sb+rhMax]
	}
	return start, count, nil
}

// RadixParallelGroupAggExecutor computes exact grouped COUNT, SUM(int64),
// MIN(int64), and MAX(int64) with adaptive 1-pass vs 2-pass off-heap
// radix-partitioned parallel hash aggregation. All backing buffers live in
// vibemem off-heap leases with zero GC pointers, zero unsafe, and zero raw
// sync.Pool.
//
// A single executor instance is NOT safe for concurrent Execute calls; reuse
// instances across concurrent callers via NewRadixGroupAggPool.
type RadixParallelGroupAggExecutor struct {
	alloc         *vibemem.Allocator
	radixBits     int
	radixShift    uint8
	slotShift     uint
	numParts      int
	workers       int
	twoPassThresh int

	// Current call inputs (read-only across workers between channel syncs).
	keys      []int64
	vals      []int64
	keyNulls  []uint64
	valNulls  []uint64
	numChunks int
	phase     radixPhase
	workerErr []error

	// Pass 1 reusable off-heap buffers.
	hist       *OffHeapInt64Slice
	scatterOff *OffHeapInt64Slice
	partBase   *OffHeapInt64Slice
	partKeys   *OffHeapInt64Slice
	partVals   *OffHeapInt64Slice

	// Pass 2 per-worker private tables and compact output buffers.
	workerTables []*radixHashTable
	workerOut    []*OffHeapInt64Slice
	partOutSpan  []radixOutSpan
	outOff       *OffHeapInt64Slice

	// Final materialized off-heap output columns (disjoint partition order).
	outKeys   *OffHeapInt64Slice
	outCounts *OffHeapUint64Slice
	outSums   *OffHeapInt64Slice
	outMins   *OffHeapInt64Slice
	outMaxs   *OffHeapInt64Slice

	// Persistent worker pool for 0 allocs/op warm 2-pass execution.
	poolStarted bool
	jobCh       []chan struct{}
	doneCh      chan struct{}
	workerWG    sync.WaitGroup

	closed atomic.Bool
}

// NewRadixParallelGroupAggExecutor creates a RadixParallelGroupAggExecutor
// with validated defaults. Call Close to release all vibemem allocations.
func NewRadixParallelGroupAggExecutor(cfg RadixGroupAggConfig) (*RadixParallelGroupAggExecutor, error) {
	bitsVal := cfg.RadixBits
	if bitsVal == 0 {
		bitsVal = DefaultRadixBits
	}
	if bitsVal < MinRadixBits || bitsVal > MaxRadixBits {
		return nil, fmt.Errorf("%w: RadixBits=%d must be in [%d, %d]", ErrInvalidIR, bitsVal, MinRadixBits, MaxRadixBits)
	}
	if cfg.RadixShift >= 64 {
		return nil, fmt.Errorf("%w: RadixShift=%d must be in [0, 63]", ErrInvalidIR, cfg.RadixShift)
	}
	workers := cfg.Workers
	if workers <= 0 {
		workers = runtime.GOMAXPROCS(0)
	}
	if workers < 1 {
		workers = 1
	}
	thresh := cfg.TwoPassThreshold
	if thresh <= 0 {
		thresh = DefaultRadixTwoPassThresh
	}
	alloc := cfg.Alloc
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	numParts := 1 << bitsVal
	e := &RadixParallelGroupAggExecutor{
		alloc:         alloc,
		radixBits:     bitsVal,
		radixShift:    cfg.RadixShift,
		slotShift:     uint((int(cfg.RadixShift) + bitsVal) & 63),
		numParts:      numParts,
		workers:       workers,
		twoPassThresh: thresh,
		workerErr:     make([]error, workers),
		workerTables:  make([]*radixHashTable, workers),
		workerOut:     make([]*OffHeapInt64Slice, workers),
		partOutSpan:   make([]radixOutSpan, numParts),
	}
	for w := range workers {
		e.workerTables[w] = newRadixHashTable(alloc)
	}
	return e, nil
}

// NewRadixGroupAggPool returns a memlife.Pool backed by reusable
// RadixParallelGroupAggExecutor instances (zero raw sync.Pool).
func NewRadixGroupAggPool(cfg RadixGroupAggConfig) *memlife.Pool[RadixParallelGroupAggExecutor] {
	p := memlife.NewPool(
		func() *RadixParallelGroupAggExecutor {
			e, err := NewRadixParallelGroupAggExecutor(cfg)
			if err != nil {
				return nil
			}
			return e
		},
		func(e *RadixParallelGroupAggExecutor) bool {
			return e != nil && !e.closed.Load()
		},
	)
	return &p
}

// Close stops worker goroutines and releases all off-heap vibemem leases.
// Idempotent and safe on a nil receiver.
func (e *RadixParallelGroupAggExecutor) Close() error {
	if e == nil || !e.closed.CompareAndSwap(false, true) {
		return nil
	}
	if e.poolStarted {
		for _, ch := range e.jobCh {
			close(ch)
		}
		e.workerWG.Wait()
		e.poolStarted = false
		e.jobCh = nil
		e.doneCh = nil
	}
	releaseInt64Slice(&e.hist)
	releaseInt64Slice(&e.scatterOff)
	releaseInt64Slice(&e.partBase)
	releaseInt64Slice(&e.partKeys)
	releaseInt64Slice(&e.partVals)
	releaseInt64Slice(&e.outOff)
	releaseInt64Slice(&e.outKeys)
	releaseUint64Slice(&e.outCounts)
	releaseInt64Slice(&e.outSums)
	releaseInt64Slice(&e.outMins)
	releaseInt64Slice(&e.outMaxs)
	for i := range e.workerTables {
		if e.workerTables[i] != nil {
			e.workerTables[i].release()
			e.workerTables[i] = nil
		}
	}
	for i := range e.workerOut {
		releaseInt64Slice(&e.workerOut[i])
	}
	e.keys = nil
	e.vals = nil
	e.keyNulls = nil
	e.valNulls = nil
	return nil
}

// Execute computes exact grouped COUNT, SUM, MIN, and MAX over
// (keys, vals, keyNulls, valNulls). Rows where either key or val is NULL are
// skipped, matching SinkRadixPartition and SinkHashGroupMinMaxSumCount.
func (e *RadixParallelGroupAggExecutor) Execute(keys, vals []int64, keyNulls, valNulls []uint64) (RadixGroupAggResult, error) {
	if e == nil || e.closed.Load() {
		return RadixGroupAggResult{}, vibemem.ErrClosed
	}
	if len(keys) != len(vals) {
		return RadixGroupAggResult{}, ErrBounds
	}
	n := len(keys)
	if n == 0 {
		return RadixGroupAggResult{}, nil
	}
	needWords := (n + 63) >> 6
	if (len(keyNulls) > 0 && len(keyNulls) < needWords) ||
		(len(valNulls) > 0 && len(valNulls) < needWords) {
		return RadixGroupAggResult{}, ErrBounds
	}
	if n < e.twoPassThresh || e.workers <= 1 {
		return e.execOnePass(keys, vals, keyNulls, valNulls)
	}
	return e.execTwoPass(keys, vals, keyNulls, valNulls)
}

func (e *RadixParallelGroupAggExecutor) execOnePass(keys, vals []int64, keyNulls, valNulls []uint64) (RadixGroupAggResult, error) {
	t := e.workerTables[0]
	if err := t.initOrReset(min(len(keys), 4096)); err != nil {
		return RadixGroupAggResult{}, err
	}
	if err := aggSliceIntoTable(t, keys, vals, keyNulls, valNulls, e.slotShift); err != nil {
		return RadixGroupAggResult{}, err
	}
	groups := t.groups
	if groups == 0 {
		return RadixGroupAggResult{}, nil
	}
	if err := e.ensureOutputs(groups); err != nil {
		return RadixGroupAggResult{}, err
	}
	d := t.data.Data()
	touched := t.touched.Data()[:groups]
	oK := e.outKeys.Data()
	oC := e.outCounts.Data()
	oS := e.outSums.Data()
	oMin := e.outMins.Data()
	oMax := e.outMaxs.Data()
	for i, slot := range touched {
		b := int(slot) * rhStride
		_ = d[b+rhMax]
		oK[i] = d[b+rhKey]
		oC[i] = uint64(d[b+rhCount])
		oS[i] = d[b+rhSum]
		oMin[i] = d[b+rhMin]
		oMax[i] = d[b+rhMax]
	}
	return RadixGroupAggResult{
		Keys:      oK[:groups],
		Counts:    oC[:groups],
		Sums:      oS[:groups],
		Mins:      oMin[:groups],
		Maxs:      oMax[:groups],
		NumGroups: groups,
		Used2Pass: false,
	}, nil
}

func (e *RadixParallelGroupAggExecutor) execTwoPass(keys, vals []int64, keyNulls, valNulls []uint64) (RadixGroupAggResult, error) {
	n := len(keys)
	numChunks := (n + radixChunkRows - 1) / radixChunkRows
	numParts := e.numParts

	histLen := numChunks * numParts
	if err := e.ensureInt64(&e.hist, histLen); err != nil {
		return RadixGroupAggResult{}, err
	}
	if err := e.ensureInt64(&e.scatterOff, histLen); err != nil {
		return RadixGroupAggResult{}, err
	}
	if err := e.ensureInt64(&e.partBase, numParts+1); err != nil {
		return RadixGroupAggResult{}, err
	}
	if err := e.ensureInt64(&e.outOff, numParts+1); err != nil {
		return RadixGroupAggResult{}, err
	}
	for w := range e.workers {
		if e.workerOut[w] == nil {
			s, err := NewOffHeapInt64Slice(e.alloc, 1024*rhStride)
			if err != nil {
				return RadixGroupAggResult{}, err
			}
			e.workerOut[w] = s
		} else {
			e.workerOut[w].Reset()
		}
	}

	e.keys = keys
	e.vals = vals
	e.keyNulls = keyNulls
	e.valNulls = valNulls
	e.numChunks = numChunks
	defer func() {
		e.keys = nil
		e.vals = nil
		e.keyNulls = nil
		e.valNulls = nil
	}()

	// Pass 1a: parallel radix histogram per fixed chunk (worker-independent).
	if err := e.runPhase(radixPhaseHist); err != nil {
		return RadixGroupAggResult{}, err
	}

	// Deterministic exclusive prefix sum over chunks in ascending order.
	validRows := e.computeScatterOffsets(numChunks, numParts)
	if validRows == 0 {
		return RadixGroupAggResult{Used2Pass: true}, nil
	}
	if err := e.ensureInt64(&e.partKeys, validRows); err != nil {
		return RadixGroupAggResult{}, err
	}
	if err := e.ensureInt64(&e.partVals, validRows); err != nil {
		return RadixGroupAggResult{}, err
	}

	// Pass 1b: parallel lock-free scatter into contiguous off-heap partitions.
	if err := e.runPhase(radixPhaseScatter); err != nil {
		return RadixGroupAggResult{}, err
	}

	// Pass 2: parallel lock-free per-partition hash aggregation.
	if err := e.runPhase(radixPhaseAgg); err != nil {
		return RadixGroupAggResult{}, err
	}

	totalGroups := e.computeOutputOffsets(numParts)
	if totalGroups == 0 {
		return RadixGroupAggResult{Used2Pass: true}, nil
	}
	if err := e.ensureOutputs(totalGroups); err != nil {
		return RadixGroupAggResult{}, err
	}

	// Pass 3: deterministic disjoint copy into materialized output columns.
	if totalGroups >= e.twoPassThresh {
		if err := e.runPhase(radixPhaseCollect); err != nil {
			return RadixGroupAggResult{}, err
		}
	} else {
		e.collectWorker(0, 1)
	}

	return RadixGroupAggResult{
		Keys:      e.outKeys.Data()[:totalGroups],
		Counts:    e.outCounts.Data()[:totalGroups],
		Sums:      e.outSums.Data()[:totalGroups],
		Mins:      e.outMins.Data()[:totalGroups],
		Maxs:      e.outMaxs.Data()[:totalGroups],
		NumGroups: totalGroups,
		Used2Pass: true,
	}, nil
}

func (e *RadixParallelGroupAggExecutor) startPoolLocked() {
	if e.poolStarted || e.workers <= 1 {
		return
	}
	extra := e.workers - 1
	e.jobCh = make([]chan struct{}, extra)
	e.doneCh = make(chan struct{}, extra)
	for i := range extra {
		ch := make(chan struct{}, 1)
		e.jobCh[i] = ch
		wid := i + 1
		e.workerWG.Add(1)
		go func(id int, in <-chan struct{}) {
			defer e.workerWG.Done()
			for range in {
				e.execWorker(id)
				e.doneCh <- struct{}{}
			}
		}(wid, ch)
	}
	e.poolStarted = true
}

func (e *RadixParallelGroupAggExecutor) runPhase(p radixPhase) error {
	e.phase = p
	for i := range e.workerErr {
		e.workerErr[i] = nil
	}
	if !e.poolStarted {
		e.startPoolLocked()
	}
	extra := len(e.jobCh)
	for i := range extra {
		e.jobCh[i] <- struct{}{}
	}
	e.execWorker(0)
	for range extra {
		<-e.doneCh
	}
	for _, err := range e.workerErr {
		if err != nil {
			return err
		}
	}
	return nil
}

func (e *RadixParallelGroupAggExecutor) execWorker(w int) {
	var err error
	switch e.phase {
	case radixPhaseHist:
		e.histWorker(w)
	case radixPhaseScatter:
		e.scatterWorker(w)
	case radixPhaseAgg:
		err = e.aggWorker(w)
	case radixPhaseCollect:
		e.collectWorker(w, e.workers)
	}
	e.workerErr[w] = err
}

func (e *RadixParallelGroupAggExecutor) histWorker(w int) {
	keys := e.keys
	kNulls := e.keyNulls
	vNulls := e.valNulls
	hasNulls := len(kNulls) > 0 || len(vNulls) > 0
	numParts := e.numParts
	mask := uint64(numParts - 1)
	shift := e.radixShift
	histAll := e.hist.Data()
	n := len(keys)

	for c := w; c < e.numChunks; c += e.workers {
		start := c * radixChunkRows
		end := min(start+radixChunkRows, n)
		h := histAll[c*numParts : (c+1)*numParts]
		clear(h)
		if !hasNulls {
			for _, k := range keys[start:end] {
				part := (HashMix64(uint64(k)) >> shift) & mask
				h[part]++
			}
			continue
		}
		for base := start; base < end; base += 64 {
			limit := min(64, end-base)
			wi := base >> 6
			var nw uint64
			if len(kNulls) > 0 {
				nw |= kNulls[wi]
			}
			if len(vNulls) > 0 {
				nw |= vNulls[wi]
			}
			if nw == ^uint64(0) {
				continue
			}
			if nw == 0 {
				for _, k := range keys[base : base+limit] {
					part := (HashMix64(uint64(k)) >> shift) & mask
					h[part]++
				}
				continue
			}
			valid := ^nw
			if limit < 64 {
				valid &= (uint64(1) << uint(limit)) - 1
			}
			for valid != 0 {
				b := bits.TrailingZeros64(valid)
				valid &= valid - 1
				part := (HashMix64(uint64(keys[base+b])) >> shift) & mask
				h[part]++
			}
		}
	}
}

func (e *RadixParallelGroupAggExecutor) computeScatterOffsets(numChunks, numParts int) int {
	histAll := e.hist.Data()
	offAll := e.scatterOff.Data()
	base := e.partBase.Data()
	cur := 0
	for p := range numParts {
		base[p] = int64(cur)
		for c := range numChunks {
			idx := c*numParts + p
			offAll[idx] = int64(cur)
			cur += int(histAll[idx])
		}
	}
	base[numParts] = int64(cur)
	return cur
}

func (e *RadixParallelGroupAggExecutor) scatterWorker(w int) {
	keys := e.keys
	vals := e.vals
	kNulls := e.keyNulls
	vNulls := e.valNulls
	hasNulls := len(kNulls) > 0 || len(vNulls) > 0
	numParts := e.numParts
	mask := uint64(numParts - 1)
	shift := e.radixShift
	offAll := e.scatterOff.Data()
	pKeys := e.partKeys.Data()
	pVals := e.partVals.Data()
	n := len(keys)
	var cur [maxRadixParts]int

	for c := w; c < e.numChunks; c += e.workers {
		start := c * radixChunkRows
		end := min(start+radixChunkRows, n)
		srcOff := offAll[c*numParts : (c+1)*numParts]
		for p := range numParts {
			cur[p] = int(srcOff[p])
		}
		if !hasNulls {
			for i := start; i < end; i++ {
				k := keys[i]
				part := (HashMix64(uint64(k)) >> shift) & mask
				pos := cur[part]
				pKeys[pos] = k
				pVals[pos] = vals[i]
				cur[part] = pos + 1
			}
			continue
		}
		for base := start; base < end; base += 64 {
			limit := min(64, end-base)
			wi := base >> 6
			var nw uint64
			if len(kNulls) > 0 {
				nw |= kNulls[wi]
			}
			if len(vNulls) > 0 {
				nw |= vNulls[wi]
			}
			if nw == ^uint64(0) {
				continue
			}
			if nw == 0 {
				for i := base; i < base+limit; i++ {
					k := keys[i]
					part := (HashMix64(uint64(k)) >> shift) & mask
					pos := cur[part]
					pKeys[pos] = k
					pVals[pos] = vals[i]
					cur[part] = pos + 1
				}
				continue
			}
			valid := ^nw
			if limit < 64 {
				valid &= (uint64(1) << uint(limit)) - 1
			}
			for valid != 0 {
				b := bits.TrailingZeros64(valid)
				valid &= valid - 1
				i := base + b
				k := keys[i]
				part := (HashMix64(uint64(k)) >> shift) & mask
				pos := cur[part]
				pKeys[pos] = k
				pVals[pos] = vals[i]
				cur[part] = pos + 1
			}
		}
	}
}

func (e *RadixParallelGroupAggExecutor) aggWorker(w int) error {
	t := e.workerTables[w]
	dst := e.workerOut[w]
	base := e.partBase.Data()
	pKeys := e.partKeys.Data()
	pVals := e.partVals.Data()
	slotShift := e.slotShift

	for p := w; p < e.numParts; p += e.workers {
		start := int(base[p])
		end := int(base[p+1])
		cnt := end - start
		if cnt == 0 {
			e.partOutSpan[p] = radixOutSpan{worker: w}
			continue
		}
		if err := t.initOrReset(min(cnt, 16384)); err != nil {
			return err
		}
		ks := pKeys[start:end]
		vs := pVals[start:end]
		for i, k := range ks {
			if err := t.insert(k, vs[i], slotShift); err != nil {
				return err
			}
		}
		off, groups, err := t.emitCompact(dst)
		if err != nil {
			return err
		}
		e.partOutSpan[p] = radixOutSpan{worker: w, start: off, count: groups}
	}
	return nil
}

func (e *RadixParallelGroupAggExecutor) computeOutputOffsets(numParts int) int {
	off := e.outOff.Data()
	cur := 0
	for p := range numParts {
		off[p] = int64(cur)
		cur += e.partOutSpan[p].count
	}
	off[numParts] = int64(cur)
	return cur
}

func (e *RadixParallelGroupAggExecutor) collectWorker(w, step int) {
	off := e.outOff.Data()
	oK := e.outKeys.Data()
	oC := e.outCounts.Data()
	oS := e.outSums.Data()
	oMin := e.outMins.Data()
	oMax := e.outMaxs.Data()
	for p := w; p < e.numParts; p += step {
		sp := e.partOutSpan[p]
		if sp.count == 0 {
			continue
		}
		src := e.workerOut[sp.worker].Data()[sp.start : sp.start+sp.count*rhStride]
		dstBase := int(off[p])
		for i := range sp.count {
			sb := i * rhStride
			_ = src[sb+rhMax]
			di := dstBase + i
			oK[di] = src[sb+rhKey]
			oC[di] = uint64(src[sb+rhCount])
			oS[di] = src[sb+rhSum]
			oMin[di] = src[sb+rhMin]
			oMax[di] = src[sb+rhMax]
		}
	}
}

func aggSliceIntoTable(t *radixHashTable, keys, vals []int64, kNulls, vNulls []uint64, slotShift uint) error {
	n := len(keys)
	if len(kNulls) == 0 && len(vNulls) == 0 {
		for i, k := range keys {
			if err := t.insert(k, vals[i], slotShift); err != nil {
				return err
			}
		}
		return nil
	}
	for base := 0; base < n; base += 64 {
		limit := min(64, n-base)
		wi := base >> 6
		var nw uint64
		if len(kNulls) > 0 {
			nw |= kNulls[wi]
		}
		if len(vNulls) > 0 {
			nw |= vNulls[wi]
		}
		if nw == ^uint64(0) {
			continue
		}
		if nw == 0 {
			for i := base; i < base+limit; i++ {
				if err := t.insert(keys[i], vals[i], slotShift); err != nil {
					return err
				}
			}
			continue
		}
		valid := ^nw
		if limit < 64 {
			valid &= (uint64(1) << uint(limit)) - 1
		}
		for valid != 0 {
			b := bits.TrailingZeros64(valid)
			valid &= valid - 1
			i := base + b
			if err := t.insert(keys[i], vals[i], slotShift); err != nil {
				return err
			}
		}
	}
	return nil
}

func (e *RadixParallelGroupAggExecutor) ensureOutputs(groups int) error {
	if err := e.ensureInt64(&e.outKeys, groups); err != nil {
		return err
	}
	if err := e.ensureUint64(&e.outCounts, groups); err != nil {
		return err
	}
	if err := e.ensureInt64(&e.outSums, groups); err != nil {
		return err
	}
	if err := e.ensureInt64(&e.outMins, groups); err != nil {
		return err
	}
	return e.ensureInt64(&e.outMaxs, groups)
}

func (e *RadixParallelGroupAggExecutor) ensureInt64(slot **OffHeapInt64Slice, need int) error {
	s := *slot
	if s != nil && s.Cap() >= need {
		return s.SetLen(need)
	}
	newCap := need
	if s != nil {
		newCap = max(need, growCap(s.Cap(), need))
		s.Release()
		*slot = nil
	}
	ns, err := NewOffHeapInt64Slice(e.alloc, newCap)
	if err != nil {
		return err
	}
	if err := ns.SetLen(need); err != nil {
		ns.Release()
		return err
	}
	*slot = ns
	return nil
}

func (e *RadixParallelGroupAggExecutor) ensureUint64(slot **OffHeapUint64Slice, need int) error {
	s := *slot
	if s != nil && s.Cap() >= need {
		return s.SetLen(need)
	}
	newCap := need
	if s != nil {
		newCap = max(need, growCap(s.Cap(), need))
		s.Release()
		*slot = nil
	}
	ns, err := NewOffHeapUint64Slice(e.alloc, newCap)
	if err != nil {
		return err
	}
	if err := ns.SetLen(need); err != nil {
		ns.Release()
		return err
	}
	*slot = ns
	return nil
}

func releaseInt64Slice(slot **OffHeapInt64Slice) {
	if *slot != nil {
		(*slot).Release()
		*slot = nil
	}
}

func releaseUint64Slice(slot **OffHeapUint64Slice) {
	if *slot != nil {
		(*slot).Release()
		*slot = nil
	}
}
