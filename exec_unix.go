//go:build (arm64 || amd64) && unix && !nojit

package exprjit

import (
	"math"
	"math/bits"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"golang.org/x/sys/unix"
)

// Strict W^X lifecycle:
//   1. Acquire a page-aligned slab (either fresh unix.Mmap(..., PROT_READ|PROT_WRITE,
//      MAP_ANON|MAP_PRIVATE) or a recycled dead slab from wxPool transitioned
//      PROT_READ|PROT_EXEC -> PROT_READ|PROT_WRITE and cleared over prior bytes).
//   2. Copy verified machine-code bytes into writable mapping
//   3. Run VerifyARM64Code / VerifyAMD64Code BEFORE changing protections
//   4. unix.Mprotect(buf, PROT_READ|PROT_EXEC) (never RWX simultaneously!)
//   5. Flush instruction cache on arm64
//   6. Invoke via 3-instruction NOSPLIT|NOFRAME leaf trampoline with KeepAlive
//   7. On final dropRef() (refs == 0), return RX slab to bounded wxPool (still RX)
//      or munmap immediately if oversized or pool is at capacity.

const (
	wxSlabPoolMinShift = 12 // 4 KiB
	wxSlabPoolMaxShift = 16 // 64 KiB
	wxSlabPoolBuckets  = wxSlabPoolMaxShift - wxSlabPoolMinShift + 1
	wxSlabPoolMaxBytes = 2 << 20 // 2 MiB total retained RX slabs
)

type wxPooledSlab struct {
	mem  []byte // strictly PROT_READ|PROT_EXEC while idle in pool
	used int    // high-water bytes populated before sealing
}

type wxSlabPoolStats struct {
	Hits          uint64
	Misses        uint64
	Puts          uint64
	Evicts        uint64
	Mmaps         uint64
	Munmaps       uint64
	Mprotects     uint64
	RetainedBytes int64
	RetainedSlabs int64
}

type wxSlabPool struct {
	mu            sync.Mutex
	buckets       [wxSlabPoolBuckets][]wxPooledSlab
	retainedBytes int
	retainedSlabs int

	hits      atomic.Uint64
	misses    atomic.Uint64
	puts      atomic.Uint64
	evicts    atomic.Uint64
	mmaps     atomic.Uint64
	munmaps   atomic.Uint64
	mprotects atomic.Uint64
}

var wxPool wxSlabPool

// wxSlabBucket returns the bucket index for an exact power-of-two slab size
// within [4 KiB, 64 KiB], or -1 if the size should not be pooled.
func wxSlabBucket(size int) int {
	if size < (1<<wxSlabPoolMinShift) || size > (1<<wxSlabPoolMaxShift) {
		return -1
	}
	if size&(size-1) != 0 {
		return -1
	}
	return bits.TrailingZeros(uint(size)) - wxSlabPoolMinShift
}

func (p *wxSlabPool) get(size int) (wxPooledSlab, bool) {
	b := wxSlabBucket(size)
	if b < 0 {
		return wxPooledSlab{}, false
	}
	p.mu.Lock()
	list := p.buckets[b]
	if len(list) == 0 {
		p.mu.Unlock()
		return wxPooledSlab{}, false
	}
	last := len(list) - 1
	s := list[last]
	list[last] = wxPooledSlab{}
	p.buckets[b] = list[:last]
	p.retainedBytes -= len(s.mem)
	p.retainedSlabs--
	p.mu.Unlock()
	return s, true
}

func (p *wxSlabPool) put(mem []byte, used int) bool {
	b := wxSlabBucket(len(mem))
	if b < 0 || cap(mem) != len(mem) {
		p.evicts.Add(1)
		return false
	}
	p.mu.Lock()
	if p.retainedBytes+len(mem) > wxSlabPoolMaxBytes {
		p.mu.Unlock()
		p.evicts.Add(1)
		return false
	}
	p.buckets[b] = append(p.buckets[b], wxPooledSlab{mem: mem, used: used})
	p.retainedBytes += len(mem)
	p.retainedSlabs++
	p.mu.Unlock()
	p.puts.Add(1)
	return true
}

func (p *wxSlabPool) drain() int {
	var toUnmap [][]byte
	p.mu.Lock()
	for i := range p.buckets {
		for _, s := range p.buckets[i] {
			toUnmap = append(toUnmap, s.mem)
		}
		p.buckets[i] = nil
	}
	p.retainedBytes = 0
	p.retainedSlabs = 0
	p.mu.Unlock()

	unmapped := 0
	for _, mem := range toUnmap {
		if err := unix.Munmap(mem); err == nil {
			p.munmaps.Add(1)
			unmapped++
		}
	}
	return unmapped
}

func (p *wxSlabPool) stats() wxSlabPoolStats {
	p.mu.Lock()
	rb := int64(p.retainedBytes)
	rs := int64(p.retainedSlabs)
	p.mu.Unlock()
	return wxSlabPoolStats{
		Hits:          p.hits.Load(),
		Misses:        p.misses.Load(),
		Puts:          p.puts.Load(),
		Evicts:        p.evicts.Load(),
		Mmaps:         p.mmaps.Load(),
		Munmaps:       p.munmaps.Load(),
		Mprotects:     p.mprotects.Load(),
		RetainedBytes: rb,
		RetainedSlabs: rs,
	}
}

func execSlabPoolStats() wxSlabPoolStats { return wxPool.stats() }
func drainExecSlabPool() int             { return wxPool.drain() }

// acquireWritableWXSlab returns a page-aligned PROT_READ|PROT_WRITE slice of
// length allocLen. Recycled slabs are transitioned RX -> RW and cleared over
// their prior populated region before returning. Pages are never RWX.
func acquireWritableWXSlab(allocLen int) ([]byte, error) {
	if pooled, ok := wxPool.get(allocLen); ok {
		mem := pooled.mem
		if err := unix.Mprotect(mem, unix.PROT_READ|unix.PROT_WRITE); err == nil {
			wxPool.mprotects.Add(1)
			wxPool.hits.Add(1)
			if pooled.used > 0 {
				clear(mem[:min(pooled.used, len(mem))])
			}
			recordExecAlloc(uint64(cap(mem)))
			return mem, nil
		}
		if uerr := unix.Munmap(mem); uerr == nil {
			wxPool.munmaps.Add(1)
		}
	}
	wxPool.misses.Add(1)
	mem, err := unix.Mmap(-1, 0, allocLen, unix.PROT_READ|unix.PROT_WRITE, unix.MAP_ANON|unix.MAP_PRIVATE)
	if err != nil {
		return nil, err
	}
	wxPool.mmaps.Add(1)
	recordExecAlloc(uint64(cap(mem)))
	return mem, nil
}

// sealWXSlab transitions a writable slab to PROT_READ|PROT_EXEC and flushes
// the instruction cache on architectures that require it.
func sealWXSlab(mem []byte, total int) error {
	if err := unix.Mprotect(mem, unix.PROT_READ|unix.PROT_EXEC); err != nil {
		if uerr := unix.Munmap(mem); uerr == nil {
			wxPool.munmaps.Add(1)
			recordExecFree(uint64(cap(mem)))
		}
		return err
	}
	wxPool.mprotects.Add(1)
	base := uintptr(unsafe.Pointer(&mem[0]))
	flushICacheHost(base, uintptr(total))
	return nil
}

//go:noescape
func callJITCode(codePtr uintptr, args unsafe.Pointer)

type execSlab struct {
	mem  []byte
	used int
	refs atomic.Int64
}

func (s *execSlab) dropRef() {
	if s == nil || s.refs.Add(-1) != 0 || s.mem == nil {
		return
	}
	mem := s.mem
	used := s.used
	if wxPool.put(mem, used) {
		recordExecFree(uint64(cap(mem)))
		s.mem = nil
		s.used = 0
		return
	}
	if err := unix.Munmap(mem); err != nil {
		s.refs.Add(1)
		return
	}
	wxPool.munmaps.Add(1)
	recordExecFree(uint64(cap(mem)))
	s.mem = nil
	s.used = 0
}

type execMapping struct {
	slab     *execSlab
	byteSize int
}

func (m *execMapping) size() int { return m.byteSize }
func nativePageSize() int        { return unix.Getpagesize() }

func (e *execEntry) mapCode(code, noNullCode []byte, pageSize int) error {
	mem, ptr, noNullPtr, used, err := mapWXExecutablePair(code, noNullCode, pageSize)
	if err != nil {
		return err
	}
	slab := &execSlab{mem: mem, used: used}
	slab.refs.Store(1)
	e.slab = slab
	e.byteSize = len(mem)
	e.codePtr = ptr
	e.codeNoNullPtr = noNullPtr
	return nil
}

func (cp *CompiledPacked) mapCode(code []byte) error {
	mem, ptr, _, used, err := mapWXExecutablePair(code, nil, nativePageSize())
	if err != nil {
		return err
	}
	slab := &execSlab{mem: mem, used: used}
	slab.refs.Store(1)
	cp.slab = slab
	cp.codePtr = ptr
	return nil
}

func (e *execEntry) release() {
	if e.slab != nil {
		s := e.slab
		e.slab = nil
		e.codePtr = 0
		e.codeNoNullPtr = 0
		s.dropRef()
	}
}

type batchCodeItem struct {
	code       []byte
	noNullCode []byte
}

type batchMappedItem struct {
	slab          *execSlab
	byteSize      int
	codePtr       uintptr
	codeNoNullPtr uintptr
}

// mapWXBatch packs multiple verified machine-code pairs (16-byte aligned) into
// a single W^X executable slab (RW -> RX flipped once on seal). Never RWX.
func mapWXBatch(items []batchCodeItem, pageSize int) ([]batchMappedItem, error) {
	if len(items) == 0 {
		return nil, nil
	}
	if pageSize <= 0 {
		pageSize = 4096
	}
	offsets := make([]struct{ off, noNullOff, padded int }, len(items))
	total := 0
	for i, it := range items {
		if len(it.code) == 0 {
			return nil, ErrVerifyRejected
		}
		off := total
		nnOff := 0
		sz := (len(it.code) + 15) &^ 15
		if len(it.noNullCode) > 0 {
			nnOff = off + sz
			sz += (len(it.noNullCode) + 15) &^ 15
		}
		offsets[i].off = off
		offsets[i].noNullOff = nnOff
		offsets[i].padded = sz
		total += sz
	}
	allocLen := (total + pageSize - 1) &^ (pageSize - 1)
	mem, err := acquireWritableWXSlab(allocLen)
	if err != nil {
		return nil, err
	}
	for i, it := range items {
		copy(mem[offsets[i].off:], it.code)
		if len(it.noNullCode) > 0 {
			copy(mem[offsets[i].noNullOff:], it.noNullCode)
		}
	}
	if err := sealWXSlab(mem, total); err != nil {
		return nil, err
	}
	base := uintptr(unsafe.Pointer(&mem[0]))
	slab := &execSlab{mem: mem, used: total}
	slab.refs.Store(int64(len(items)))
	out := make([]batchMappedItem, len(items))
	for i, it := range items {
		var nnPtr uintptr
		if len(it.noNullCode) > 0 {
			nnPtr = base + uintptr(offsets[i].noNullOff)
		}
		out[i] = batchMappedItem{
			slab:          slab,
			byteSize:      offsets[i].padded,
			codePtr:       base + uintptr(offsets[i].off),
			codeNoNullPtr: nnPtr,
		}
	}
	return out, nil
}

// carveOffHeapScratch interprets an 8-byte-aligned vibemem lease buffer as
// typed non-overlapping slices for PipelineScratch (zero GC scanning).
func carveOffHeapScratch(buf []byte, sc *PipelineScratch, capPow2, topK int) bool {
	return carveOffHeapMultiAggScratch(buf, sc, capPow2, 0, topK)
}

// carveOffHeapMultiAggScratch interprets an 8-byte-aligned vibemem lease buffer
// as typed non-overlapping slices for PipelineScratch including up to maxAggs
// per-group aggregate arrays (zero GC scanning).
func carveOffHeapMultiAggScratch(buf []byte, sc *PipelineScratch, capPow2, maxAggs, topK int) bool {
	if len(buf) == 0 || sc == nil {
		return false
	}
	base := unsafe.Pointer(&buf[0])
	off := 0
	take := func(nBytes int) unsafe.Pointer {
		if off+nBytes > len(buf) {
			return nil
		}
		p := unsafe.Add(base, off)
		off += align8(nBytes)
		return p
	}
	pIdx := take(pipelineWireMorselRows * 4)
	if pIdx == nil {
		return false
	}
	sc.Indices = unsafe.Slice((*uint32)(pIdx), pipelineWireMorselRows)
	if capPow2 > 0 {
		pK := take(capPow2 * 8)
		pK2 := take(capPow2 * 8)
		pS := take(capPow2 * 8)
		pC := take(capPow2 * 8)
		pMn := take(capPow2 * 8)
		pMx := take(capPow2 * 8)
		pT := take(capPow2 * 4)
		if pK == nil || pK2 == nil || pS == nil || pC == nil || pMn == nil || pMx == nil || pT == nil {
			return false
		}
		sc.HashKeys = unsafe.Slice((*int64)(pK), capPow2)
		sc.HashKeys2 = unsafe.Slice((*int64)(pK2), capPow2)
		sc.HashSums = unsafe.Slice((*int64)(pS), capPow2)
		sc.HashCounts = unsafe.Slice((*uint64)(pC), capPow2)
		sc.HashMins = unsafe.Slice((*int64)(pMn), capPow2)
		sc.HashMaxs = unsafe.Slice((*int64)(pMx), capPow2)
		sc.HashTouched = unsafe.Slice((*uint32)(pT), capPow2)
	}
	if topK > 0 {
		pTI := take(topK * 4)
		pTS := take(topK * 8)
		if pTI == nil || pTS == nil {
			return false
		}
		sc.TopKIdx = unsafe.Slice((*int32)(pTI), topK)
		sc.TopKScore = unsafe.Slice((*float64)(pTS), topK)
	}
	if capPow2 > 0 && maxAggs > 0 {
		if maxAggs > MaxAggs {
			maxAggs = MaxAggs
		}
		for i := range maxAggs {
			pV := take(capPow2 * 8)
			pC := take(capPow2 * 8)
			if pV == nil || pC == nil {
				return false
			}
			sc.HashAggVals[i] = unsafe.Slice((*int64)(pV), capPow2)
			sc.HashAggCounts[i] = unsafe.Slice((*uint64)(pC), capPow2)
		}
	}
	runtime.KeepAlive(buf)
	return true
}

// carveOffHeapInt128Hash carves 16-byte-aligned Int128 Keys/Sums and
// 8-byte-aligned Counts from buf.
func carveOffHeapInt128Hash(buf []byte, capPow2 int) (keys []Int128, sums []Int128, counts []uint64, ok bool) {
	if len(buf) == 0 || capPow2 <= 0 {
		return nil, nil, nil, false
	}
	baseAddr := uintptr(unsafe.Pointer(&buf[0]))
	pad := int((16 - (baseAddr & 15)) & 15)
	keysBytes := capPow2 * 16
	sumsBytes := capPow2 * 16
	countsBytes := capPow2 * 8
	if pad+keysBytes+sumsBytes+countsBytes > len(buf) {
		return nil, nil, nil, false
	}
	base := unsafe.Add(unsafe.Pointer(&buf[0]), pad)
	keys = unsafe.Slice((*Int128)(base), capPow2)
	sums = unsafe.Slice((*Int128)(unsafe.Add(base, keysBytes)), capPow2)
	counts = unsafe.Slice((*uint64)(unsafe.Add(base, keysBytes+sumsBytes)), capPow2)
	runtime.KeepAlive(buf)
	return keys, sums, counts, true
}

// carveOffHeapStrView16Hash carves 16-byte-aligned StringView16 Keys and
// 8-byte-aligned Sums/Counts from buf.
func carveOffHeapStrView16Hash(buf []byte, capPow2 int) (keys []StringView16, sums []int64, counts []uint64, ok bool) {
	if len(buf) == 0 || capPow2 <= 0 {
		return nil, nil, nil, false
	}
	baseAddr := uintptr(unsafe.Pointer(&buf[0]))
	pad := int((16 - (baseAddr & 15)) & 15)
	keysBytes := capPow2 * 16
	sumsBytes := capPow2 * 8
	countsBytes := capPow2 * 8
	if pad+keysBytes+sumsBytes+countsBytes > len(buf) {
		return nil, nil, nil, false
	}
	base := unsafe.Add(unsafe.Pointer(&buf[0]), pad)
	keys = unsafe.Slice((*StringView16)(base), capPow2)
	sums = unsafe.Slice((*int64)(unsafe.Add(base, keysBytes)), capPow2)
	counts = unsafe.Slice((*uint64)(unsafe.Add(base, keysBytes+sumsBytes)), capPow2)
	runtime.KeepAlive(buf)
	return keys, sums, counts, true
}

// carveOffHeapInt64 carves an 8-byte-aligned []int64 of length elemCap from buf.
func carveOffHeapInt64(buf []byte, elemCap int) ([]int64, bool) {
	if len(buf) == 0 || elemCap <= 0 {
		return nil, false
	}
	baseAddr := uintptr(unsafe.Pointer(&buf[0]))
	pad := int((8 - (baseAddr & 7)) & 7)
	if pad > len(buf) || elemCap > (len(buf)-pad)/8 {
		return nil, false
	}
	p := unsafe.Add(unsafe.Pointer(&buf[0]), pad)
	out := unsafe.Slice((*int64)(p), elemCap)
	runtime.KeepAlive(buf)
	return out, true
}

// carveOffHeapFloat64 carves an 8-byte-aligned []float64 of length elemCap from buf.
func carveOffHeapFloat64(buf []byte, elemCap int) ([]float64, bool) {
	if len(buf) == 0 || elemCap <= 0 {
		return nil, false
	}
	baseAddr := uintptr(unsafe.Pointer(&buf[0]))
	pad := int((8 - (baseAddr & 7)) & 7)
	if pad > len(buf) || elemCap > (len(buf)-pad)/8 {
		return nil, false
	}
	p := unsafe.Add(unsafe.Pointer(&buf[0]), pad)
	out := unsafe.Slice((*float64)(p), elemCap)
	runtime.KeepAlive(buf)
	return out, true
}

// carveOffHeapUint64 carves an 8-byte-aligned []uint64 of length elemCap from buf.
func carveOffHeapUint64(buf []byte, elemCap int) ([]uint64, bool) {
	if len(buf) == 0 || elemCap <= 0 {
		return nil, false
	}
	baseAddr := uintptr(unsafe.Pointer(&buf[0]))
	pad := int((8 - (baseAddr & 7)) & 7)
	if pad > len(buf) || elemCap > (len(buf)-pad)/8 {
		return nil, false
	}
	p := unsafe.Add(unsafe.Pointer(&buf[0]), pad)
	out := unsafe.Slice((*uint64)(p), elemCap)
	runtime.KeepAlive(buf)
	return out, true
}

// carveOffHeapInt128 carves a 16-byte-aligned []Int128 of length elemCap from buf.
func carveOffHeapInt128(buf []byte, elemCap int) ([]Int128, bool) {
	if len(buf) == 0 || elemCap <= 0 {
		return nil, false
	}
	baseAddr := uintptr(unsafe.Pointer(&buf[0]))
	pad := int((16 - (baseAddr & 15)) & 15)
	if pad > len(buf) || elemCap > (len(buf)-pad)/16 {
		return nil, false
	}
	p := unsafe.Add(unsafe.Pointer(&buf[0]), pad)
	out := unsafe.Slice((*Int128)(p), elemCap)
	runtime.KeepAlive(buf)
	return out, true
}

// carveOffHeapStrView16 carves a 16-byte-aligned []StringView16 of length elemCap from buf.
func carveOffHeapStrView16(buf []byte, elemCap int) ([]StringView16, bool) {
	if len(buf) == 0 || elemCap <= 0 {
		return nil, false
	}
	baseAddr := uintptr(unsafe.Pointer(&buf[0]))
	pad := int((16 - (baseAddr & 15)) & 15)
	if pad > len(buf) || elemCap > (len(buf)-pad)/16 {
		return nil, false
	}
	p := unsafe.Add(unsafe.Pointer(&buf[0]), pad)
	out := unsafe.Slice((*StringView16)(p), elemCap)
	runtime.KeepAlive(buf)
	return out, true
}

// carveOffHeapHashTable carves 8-byte-aligned non-overlapping arrays for an
// OffHeapHashTable from buf.
func carveOffHeapHashTable(buf []byte, capPow2, maxAggs int) (
	keys []int64,
	keys2 []int64,
	sums []int64,
	counts []uint64,
	mins []int64,
	maxs []int64,
	touched []uint32,
	aggVals [MaxAggs][]int64,
	aggCounts [MaxAggs][]uint64,
	ok bool,
) {
	if len(buf) == 0 || capPow2 <= 0 {
		return
	}
	maxAggs = clampMaxAggs(maxAggs)
	baseAddr := uintptr(unsafe.Pointer(&buf[0]))
	pad := int((8 - (baseAddr & 7)) & 7)
	if pad >= len(buf) {
		return
	}
	base := unsafe.Add(unsafe.Pointer(&buf[0]), pad)
	avail := len(buf) - pad
	off := 0
	take := func(nBytes int) unsafe.Pointer {
		if nBytes < 0 || off > avail-nBytes {
			return nil
		}
		p := unsafe.Add(base, off)
		off += align8(nBytes)
		return p
	}
	hashBytes := capPow2 * 8
	if capPow2 > avail/8 {
		return
	}
	pK := take(hashBytes)
	pK2 := take(hashBytes)
	pS := take(hashBytes)
	pC := take(hashBytes)
	pMn := take(hashBytes)
	pMx := take(hashBytes)
	pT := take(capPow2 * 4)
	if pK == nil || pK2 == nil || pS == nil || pC == nil || pMn == nil || pMx == nil || pT == nil {
		return
	}
	keys = unsafe.Slice((*int64)(pK), capPow2)
	keys2 = unsafe.Slice((*int64)(pK2), capPow2)
	sums = unsafe.Slice((*int64)(pS), capPow2)
	counts = unsafe.Slice((*uint64)(pC), capPow2)
	mins = unsafe.Slice((*int64)(pMn), capPow2)
	maxs = unsafe.Slice((*int64)(pMx), capPow2)
	touched = unsafe.Slice((*uint32)(pT), capPow2)
	for i := range maxAggs {
		pV := take(hashBytes)
		pAC := take(hashBytes)
		if pV == nil || pAC == nil {
			return nil, nil, nil, nil, nil, nil, nil, [MaxAggs][]int64{}, [MaxAggs][]uint64{}, false
		}
		aggVals[i] = unsafe.Slice((*int64)(pV), capPow2)
		aggCounts[i] = unsafe.Slice((*uint64)(pAC), capPow2)
	}
	runtime.KeepAlive(buf)
	ok = true
	return
}

func init() {
	var a batchArgs
	if unsafe.Offsetof(a.RowCount) != offRowCount ||
		unsafe.Offsetof(a.RowBase) != offRowBase ||
		unsafe.Offsetof(a.Cols) != offCols ||
		unsafe.Offsetof(a.ColNulls) != offColNulls ||
		unsafe.Offsetof(a.OutCount) != offOutCount ||
		unsafe.Offsetof(a.OutSum) != offOutSum ||
		unsafe.Offsetof(a.OutMin) != offOutMin ||
		unsafe.Offsetof(a.OutMax) != offOutMax ||
		unsafe.Offsetof(a.OutIndices) != offOutIndices ||
		unsafe.Offsetof(a.GroupSums) != offGroupSums ||
		unsafe.Offsetof(a.GroupCounts) != offGroupCounts ||
		unsafe.Offsetof(a.MaxGroups) != offMaxGroups ||
		unsafe.Offsetof(a.Spill) != offSpill ||
		unsafe.Offsetof(a.ColHasNull) != offColHasNull ||
		unsafe.Offsetof(a.HasMin) != offHasMin ||
		unsafe.Offsetof(a.GroupMins) != offGroupMins ||
		unsafe.Offsetof(a.GroupMaxs) != offGroupMaxs ||
		unsafe.Offsetof(a.BitsetPtr) != offBitsetPtr ||
		unsafe.Offsetof(a.BitsetBits) != offBitsetBits ||
		unsafe.Offsetof(a.F64Cols) != offF64Cols ||
		unsafe.Offsetof(a.HashKeysPtr) != offHashKeysPtr ||
		unsafe.Offsetof(a.HashSumsPtr) != offHashSumsPtr ||
		unsafe.Offsetof(a.HashCountsPtr) != offHashCountsPtr ||
		unsafe.Offsetof(a.HashCap) != offHashCap ||
		unsafe.Offsetof(a.HashOverflow) != offHashOverflow ||
		unsafe.Offsetof(a.OutI64Ptr) != offOutI64Ptr ||
		unsafe.Offsetof(a.OutF64Ptr) != offOutF64Ptr ||
		unsafe.Offsetof(a.OutNullsPtr) != offOutNullsPtr ||
		unsafe.Offsetof(a.OutBitmaskPtr) != offOutBitmaskPtr ||
		unsafe.Offsetof(a.BitsetSlotsPtr) != offBitsetSlotsPtr ||
		unsafe.Offsetof(a.BitsetSlotsBits) != offBitsetSlotsBits ||
		unsafe.Offsetof(a.Params) != offParams ||
		unsafe.Offsetof(a.HashGroups) != offHashGroups ||
		unsafe.Offsetof(a.HashTouchedPtr) != offHashTouchedPtr ||
		unsafe.Offsetof(a.HashTouchedLen) != offHashTouchedLen ||
		unsafe.Offsetof(a.HashTouchedCap) != offHashTouchedCap ||
		unsafe.Offsetof(a.HashMinsPtr) != offHashMinsPtr ||
		unsafe.Offsetof(a.HashMaxsPtr) != offHashMaxsPtr ||
		unsafe.Offsetof(a.MultiAggOutPtr) != offMultiAggOutPtr ||
		unsafe.Offsetof(a.HashKeys2Ptr) != offHashKeys2Ptr ||
		unsafe.Offsetof(a.HashAggValsPtr) != offHashAggValsPtr ||
		unsafe.Offsetof(a.HashAggCountsPtr) != offHashAggCountsPtr ||
		unsafe.Offsetof(a.CompressedCols) != offCompressedCols ||
		unsafe.Offsetof(a.ProbeKeysPtr) != offProbeKeysPtr ||
		unsafe.Offsetof(a.ProbeValsPtr) != offProbeValsPtr ||
		unsafe.Offsetof(a.ProbeOccupiedPtr) != offProbeOccupiedPtr ||
		unsafe.Offsetof(a.ProbeCap) != offProbeCap ||
		unsafe.Offsetof(a.ProbeSlotKeysPtr) != offProbeSlotKeysPtr ||
		unsafe.Offsetof(a.ProbeSlotValsPtr) != offProbeSlotValsPtr ||
		unsafe.Offsetof(a.ProbeSlotOccPtr) != offProbeSlotOccPtr ||
		unsafe.Offsetof(a.ProbeSlotCap) != offProbeSlotCap ||
		unsafe.Offsetof(a.BloomBlocksPtr) != offBloomBlocksPtr ||
		unsafe.Offsetof(a.BloomBlockMask) != offBloomBlockMask ||
		unsafe.Offsetof(a.ALPScale) != offALPScale ||
		unsafe.Offsetof(a.ALPExcBitmapPtr) != offALPExcBitmapPtr ||
		unsafe.Offsetof(a.ALPExcValsPtr) != offALPExcValsPtr ||
		unsafe.Sizeof(a) != batchArgsSize {
		panic("exprjit: batchArgs ABI offset mismatch")
	}
	var i128 int128Args
	if uint32(unsafe.Offsetof(i128.RowCount)) != offI128RowCount ||
		uint32(unsafe.Offsetof(i128.RowBase)) != offI128RowBase ||
		uint32(unsafe.Offsetof(i128.ColPtr)) != offI128ColPtr ||
		uint32(unsafe.Offsetof(i128.NullsPtr)) != offI128NullsPtr ||
		uint32(unsafe.Offsetof(i128.HasNull)) != offI128HasNull ||
		uint32(unsafe.Offsetof(i128.ParamALo)) != offI128ParamALo ||
		uint32(unsafe.Offsetof(i128.ParamAHi)) != offI128ParamAHi ||
		uint32(unsafe.Offsetof(i128.ParamBLo)) != offI128ParamBLo ||
		uint32(unsafe.Offsetof(i128.ParamBHi)) != offI128ParamBHi ||
		uint32(unsafe.Offsetof(i128.OutCount)) != offI128OutCount ||
		uint32(unsafe.Offsetof(i128.OutSumLo)) != offI128OutSumLo ||
		uint32(unsafe.Offsetof(i128.OutSumHi)) != offI128OutSumHi ||
		uint32(unsafe.Offsetof(i128.OutMinLo)) != offI128OutMinLo ||
		uint32(unsafe.Offsetof(i128.OutMinHi)) != offI128OutMinHi ||
		uint32(unsafe.Offsetof(i128.OutMaxLo)) != offI128OutMaxLo ||
		uint32(unsafe.Offsetof(i128.OutMaxHi)) != offI128OutMaxHi ||
		uint32(unsafe.Offsetof(i128.HasMin)) != offI128HasMin ||
		uint32(unsafe.Offsetof(i128.OutIndicesPtr)) != offI128OutIndicesPtr ||
		uint32(unsafe.Offsetof(i128.OutBitmaskPtr)) != offI128OutBitmaskPtr ||
		uint32(unsafe.Offsetof(i128.HashKeysPtr)) != offI128HashKeysPtr ||
		uint32(unsafe.Offsetof(i128.HashSumsPtr)) != offI128HashSumsPtr ||
		uint32(unsafe.Offsetof(i128.HashCountsPtr)) != offI128HashCountsPtr ||
		uint32(unsafe.Offsetof(i128.HashCap)) != offI128HashCap ||
		uint32(unsafe.Offsetof(i128.HashGroups)) != offI128HashGroups ||
		uint32(unsafe.Offsetof(i128.HashTouchedPtr)) != offI128HashTouchedPtr ||
		uint32(unsafe.Offsetof(i128.HashTouchedLen)) != offI128HashTouchedLen ||
		uint32(unsafe.Offsetof(i128.HashTouchedCap)) != offI128HashTouchedCap ||
		uint32(unsafe.Offsetof(i128.HashOverflow)) != offI128HashOverflow ||
		uint32(unsafe.Sizeof(i128)) != int128ArgsSize {
		panic("exprjit: int128Args ABI offset mismatch")
	}
	var s16 strView16Args
	if unsafe.Offsetof(s16.RowCount) != offStr16RowCount ||
		unsafe.Offsetof(s16.RowBase) != offStr16RowBase ||
		unsafe.Offsetof(s16.ColPtr) != offStr16ColPtr ||
		unsafe.Offsetof(s16.ArenaPtr) != offStr16ArenaPtr ||
		unsafe.Offsetof(s16.ArenaLen) != offStr16ArenaLen ||
		unsafe.Offsetof(s16.NullsPtr) != offStr16NullsPtr ||
		unsafe.Offsetof(s16.HasNull) != offStr16HasNull ||
		unsafe.Offsetof(s16.TargetPtr) != offStr16TargetPtr ||
		unsafe.Offsetof(s16.TargetLen) != offStr16TargetLen ||
		unsafe.Offsetof(s16.TargetPrefix) != offStr16TargetPrefix ||
		unsafe.Offsetof(s16.TargetTail) != offStr16TargetTail ||
		unsafe.Offsetof(s16.OutCount) != offStr16OutCount ||
		unsafe.Offsetof(s16.OutIndicesPtr) != offStr16OutIndicesPtr ||
		unsafe.Offsetof(s16.OutBitmaskPtr) != offStr16OutBitmaskPtr ||
		unsafe.Offsetof(s16.OOBFlag) != offStr16OOBFlag ||
		unsafe.Sizeof(s16) != strView16ArgsSize {
		panic("exprjit: strView16Args ABI offset mismatch")
	}
	var sv StringView16
	if unsafe.Sizeof(sv) != 16 || unsafe.Offsetof(sv.Len) != 0 || unsafe.Offsetof(sv.Prefix) != 4 || unsafe.Offsetof(sv.Tail) != 8 {
		panic("exprjit: StringView16 layout mismatch")
	}
	var iv Int128
	if unsafe.Sizeof(iv) != 16 || unsafe.Offsetof(iv.Lo) != 0 || unsafe.Offsetof(iv.Hi) != 8 {
		panic("exprjit: Int128 layout mismatch")
	}
	var wa wireArgs
	if unsafe.Offsetof(wa.RowCount) != offWireRowCount ||
		unsafe.Offsetof(wa.OutPtr) != offWireOutPtr ||
		unsafe.Offsetof(wa.OutCap) != offWireOutCap ||
		unsafe.Offsetof(wa.OutPos) != offWireOutPos ||
		unsafe.Offsetof(wa.ColCount) != offWireColCount ||
		unsafe.Offsetof(wa.SelIndicesPtr) != offWireSelIndicesPtr ||
		unsafe.Offsetof(wa.SelCount) != offWireSelCount ||
		unsafe.Offsetof(wa.OOBFlag) != offWireOOBFlag ||
		unsafe.Offsetof(wa.ColKinds) != offWireColKinds ||
		unsafe.Offsetof(wa.ColPtrs) != offWireColPtrs ||
		unsafe.Offsetof(wa.ColNullsPtrs) != offWireColNullsPtrs ||
		unsafe.Sizeof(wa) != wireArgsSize {
		panic("exprjit: wireArgs ABI offset mismatch")
	}
	compileWireBinaryHook = compileWireBinaryNative
}

func compileWireBinaryNative(specs []WireColSpec) (func(in *WireBinaryInput) (int, error), func() error, error) {
	var code []byte
	var err error
	switch runtime.GOARCH {
	case "arm64":
		_, code, err = EmitARM64WireBinary(specs)
	case "amd64":
		code, err = EmitAMD64WireBinary(specs)
	default:
		return nil, nil, ErrUnsupported
	}
	if err != nil {
		return nil, nil, err
	}
	mem, ptr, _, used, err := mapWXExecutablePair(code, nil, nativePageSize())
	if err != nil {
		return nil, nil, err
	}
	slab := &execSlab{mem: mem, used: used}
	slab.refs.Store(1)
	specCopy := append([]WireColSpec(nil), specs...)
	emitFn := func(in *WireBinaryInput) (int, error) {
		if in == nil || in.RowCount < 0 {
			return 0, ErrBounds
		}
		if in.RowCount == 0 || (len(in.SelIndices) == 0 && in.RowCount == 0) {
			return 0, nil
		}
		needWords := (in.RowCount + 63) >> 6
		var wa wireArgs
		wa.RowCount = uint64(in.RowCount)
		wa.ColCount = uint64(len(specCopy))
		if len(in.Out) > 0 {
			wa.OutPtr = uintptr(unsafe.Pointer(&in.Out[0]))
			wa.OutCap = uint64(len(in.Out))
		}
		if len(in.SelIndices) > 0 {
			wa.SelIndicesPtr = uintptr(unsafe.Pointer(&in.SelIndices[0]))
			wa.SelCount = uint64(len(in.SelIndices))
		}
		for i, sp := range specCopy {
			c := sp.ColIdx
			wa.ColKinds[i] = uint64(sp.Kind)
			switch sp.Kind {
			case WireColInt64, WireColBool:
				if len(in.Cols[c]) < in.RowCount {
					return 0, ErrBounds
				}
				wa.ColPtrs[i] = uintptr(unsafe.Pointer(&in.Cols[c][0]))
			case WireColFloat64:
				if len(in.F64Cols[c]) < in.RowCount {
					return 0, ErrBounds
				}
				wa.ColPtrs[i] = uintptr(unsafe.Pointer(&in.F64Cols[c][0]))
			default:
				return 0, ErrUnsupported
			}
			if len(in.ColNulls[c]) > 0 {
				if len(in.ColNulls[c]) < needWords {
					return 0, ErrBounds
				}
				wa.ColNullsPtrs[i] = uintptr(unsafe.Pointer(&in.ColNulls[c][0]))
			}
		}
		callJITCode(ptr, unsafe.Pointer(&wa))
		runtime.KeepAlive(slab)
		runtime.KeepAlive(in)
		runtime.KeepAlive(&wa)
		if wa.OOBFlag != 0 {
			return 0, ErrBounds
		}
		return int(wa.OutPos), nil
	}
	closeFn := func() error {
		slab.dropRef()
		return nil
	}
	return emitFn, closeFn, nil
}

// evalExecEntry executes a pinned execEntry without allocating a CompiledProgram
// handle or registering a finalizer.
func evalExecEntry(entry *execEntry, in *EvalInput, res *EvalResult) error {
	if entry == nil || entry.vp == nil || res == nil {
		return ErrBounds
	}
	return evalNativeCore(entry, entry.vp, in, res)
}

// Eval executes cp in MorselRows chunks with adaptive per-sub-block NULL
// dispatch so Go safepoints and async preemption remain responsive.
// Performs 0 B/op and 0 allocs/op warm.
func (cp *CompiledProgram) Eval(in *EvalInput, res *EvalResult) error {
	if cp == nil || cp.vp == nil || res == nil {
		return ErrBounds
	}
	if cp.released.Load() {
		recordExecUseAfterClose()
		return ErrCacheClosed
	}
	if !cp.IsNative() {
		if err := cp.vp.CheckBounds(in); err != nil {
			return err
		}
		if cp.vp.Program.Sink == SinkTopKF64 {
			return cp.vp.Program.evalTopKF64Fast(in, res)
		}
		return EvalInterpreted(&cp.vp.Program, in, res)
	}
	err := evalNativeCore(cp.entry, cp.vp, in, res)
	runtime.KeepAlive(cp)
	return err
}

func evalNativeCore(entry *execEntry, vp *VerifiedProgram, in *EvalInput, res *EvalResult) error {
	if err := vp.CheckBounds(in); err != nil {
		return err
	}
	if in.RowCount == 0 {
		return nil
	}
	p := &vp.Program

	var args batchArgs
	var spill [MaxOps]int64
	var aggSlots [MaxAggs]multiAggSlot
	args.OutCount = res.Count
	if p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64 {
		args.OutSum = int64(math.Float64bits(res.SumF64))
		args.OutMin = int64(math.Float64bits(res.MinF64))
		args.OutMax = int64(math.Float64bits(res.MaxF64))
	} else {
		args.OutSum = res.Sum
		args.OutMin = res.Min
		args.OutMax = res.Max
	}
	if res.HasMin {
		args.HasMin = 1
	}
	args.MaxGroups = uint64(p.MaxGroups)

	if vp.ParamMask != 0 {
		pm := vp.ParamMask
		for pm != 0 {
			s := bits.TrailingZeros16(pm)
			bit := uint16(1) << uint(s)
			pm &^= bit
			if (vp.F64ParamMask & bit) != 0 {
				args.Params[s] = math.Float64bits(in.ParamsF64[s])
			} else {
				args.Params[s] = uint64(in.ParamsI64[s])
			}
		}
	}

	if vp.UsesBitset && len(in.Bitset) > 0 {
		args.BitsetPtr = uintptr(unsafe.Pointer(&in.Bitset[0]))
		if in.BitsetBits > 0 {
			args.BitsetBits = in.BitsetBits
		} else {
			args.BitsetBits = uint64(len(in.Bitset)) * 64
		}
	}
	if vp.UsesProbe && len(in.ProbeKeys) > 0 {
		args.ProbeKeysPtr = uintptr(unsafe.Pointer(&in.ProbeKeys[0]))
		args.ProbeOccupiedPtr = uintptr(unsafe.Pointer(&in.ProbeOccupied[0]))
		if vp.UsesProbeVals && len(in.ProbeVals) > 0 {
			args.ProbeValsPtr = uintptr(unsafe.Pointer(&in.ProbeVals[0]))
		}
		args.ProbeCap = uint64(len(in.ProbeKeys))
	}
	if vp.ProbeSlotMask != 0 {
		for s := range MaxProbeTables {
			bit := uint8(1) << uint8(s)
			if (vp.ProbeSlotMask&bit) != 0 && len(in.ProbeSlotKeys[s]) > 0 {
				args.ProbeSlotKeysPtr[s] = uintptr(unsafe.Pointer(&in.ProbeSlotKeys[s][0]))
				args.ProbeSlotOccPtr[s] = uintptr(unsafe.Pointer(&in.ProbeSlotOccupied[s][0]))
				args.ProbeSlotCap[s] = uint64(len(in.ProbeSlotKeys[s]))
				if (vp.ProbeSlotValMask&bit) != 0 && len(in.ProbeSlotVals[s]) > 0 {
					args.ProbeSlotValsPtr[s] = uintptr(unsafe.Pointer(&in.ProbeSlotVals[s][0]))
				}
			}
		}
	}
	if vp.BloomSlotMask != 0 {
		for s := range MaxBlooms {
			if (vp.BloomSlotMask&(1<<uint8(s))) != 0 && len(in.BloomBlocks[s]) > 0 {
				args.BloomBlocksPtr[s] = uintptr(unsafe.Pointer(&in.BloomBlocks[s][0]))
				args.BloomBlockMask[s] = uint64(in.BloomBlockMask[s])
			}
		}
	}
	if vp.ALPColMask != 0 {
		rem := vp.ALPColMask
		for rem != 0 {
			c := bits.TrailingZeros32(rem)
			rem &^= uint32(1) << uint(c)
			args.ALPScale[c] = math.Float64bits(in.ALPScale[c])
		}
	}
	if vp.BitsetSlotMask != 0 {
		for s := range MaxBitsets {
			if (vp.BitsetSlotMask&(1<<uint8(s))) != 0 && len(in.Bitsets[s]) > 0 {
				args.BitsetSlotsPtr[s] = uintptr(unsafe.Pointer(&in.Bitsets[s][0]))
				if in.BitsetSlotsBits[s] > 0 {
					args.BitsetSlotsBits[s] = in.BitsetSlotsBits[s]
				} else {
					args.BitsetSlotsBits[s] = uint64(len(in.Bitsets[s])) * 64
				}
			}
		}
	}

	if p.Sink == SinkFilterIndices && len(in.OutIndices) > 0 {
		args.OutIndices = uintptr(unsafe.Pointer(&in.OutIndices[0]))
	}
	if (p.Sink == SinkGroupCodeSum || p.Sink == SinkGroupMinMaxSumCount || p.Sink == SinkGroupCodeSumF64) && len(in.GroupSums) > 0 {
		args.GroupSums = uintptr(unsafe.Pointer(&in.GroupSums[0]))
		args.GroupCounts = uintptr(unsafe.Pointer(&in.GroupCounts[0]))
	}
	if p.Sink == SinkGroupMinMaxSumCount && len(in.GroupMins) > 0 {
		args.GroupMins = uintptr(unsafe.Pointer(&in.GroupMins[0]))
		args.GroupMaxs = uintptr(unsafe.Pointer(&in.GroupMaxs[0]))
	}
	if (p.Sink == SinkHashGroupSum || p.Sink == SinkHashGroupMinMaxSumCount || p.Sink == SinkHashGroupMultiAgg) && len(in.HashKeys) > 0 {
		args.HashKeysPtr = uintptr(unsafe.Pointer(&in.HashKeys[0]))
		if p.HasGroupCol2 && len(in.HashKeys2) > 0 {
			args.HashKeys2Ptr = uintptr(unsafe.Pointer(&in.HashKeys2[0]))
		}
		if len(in.HashSums) > 0 {
			args.HashSumsPtr = uintptr(unsafe.Pointer(&in.HashSums[0]))
		}
		args.HashCountsPtr = uintptr(unsafe.Pointer(&in.HashCounts[0]))
		args.HashCap = uint64(len(in.HashKeys))
		args.HashGroups = res.HashGroups
		args.HashTouchedLen = res.HashTouchedLen
		if len(in.HashTouched) > 0 {
			args.HashTouchedPtr = uintptr(unsafe.Pointer(&in.HashTouched[0]))
			args.HashTouchedCap = uint64(len(in.HashTouched))
		}
		if p.Sink == SinkHashGroupMinMaxSumCount {
			args.HashMinsPtr = uintptr(unsafe.Pointer(&in.HashMins[0]))
			args.HashMaxsPtr = uintptr(unsafe.Pointer(&in.HashMaxs[0]))
		}
	}
	if p.Sink == SinkHashGroupMultiAgg || p.Sink == SinkGroupMultiAgg {
		for ai := range p.Aggs {
			if len(in.HashAggVals[ai]) > 0 {
				args.HashAggValsPtr[ai] = uintptr(unsafe.Pointer(&in.HashAggVals[ai][0]))
			}
			if len(in.HashAggCounts[ai]) > 0 {
				args.HashAggCountsPtr[ai] = uintptr(unsafe.Pointer(&in.HashAggCounts[ai][0]))
			}
		}
	}
	if res.HashOverflow {
		args.HashOverflow = 1
	}
	if p.Sink == SinkMultiAgg {
		for ai, a := range p.Aggs {
			ar := &res.AggResults[ai]
			aggSlots[ai].Count = ar.Count
			switch a.Op {
			case AggSumI64:
				aggSlots[ai].Val = uint64(ar.SumI64)
			case AggMinI64:
				aggSlots[ai].Val = uint64(ar.MinI64)
				if !ar.HasVal {
					aggSlots[ai].Count = 0
				}
			case AggMaxI64:
				aggSlots[ai].Val = uint64(ar.MaxI64)
				if !ar.HasVal {
					aggSlots[ai].Count = 0
				}
			case AggSumF64:
				aggSlots[ai].Val = math.Float64bits(ar.SumF64)
			case AggMinF64:
				aggSlots[ai].Val = math.Float64bits(ar.MinF64)
				if !ar.HasVal {
					aggSlots[ai].Count = 0
				}
			case AggMaxF64:
				aggSlots[ai].Val = math.Float64bits(ar.MaxF64)
				if !ar.HasVal {
					aggSlots[ai].Count = 0
				}
			}
		}
		args.MultiAggOutPtr = uintptr(unsafe.Pointer(&aggSlots[0]))
	}

	codePtr := entry.codePtr
	noNullPtr := entry.codeNoNullPtr
	// Branchless SinkFilterIndices writes outIndices[outCount] before incrementing;
	// fail safe to interpreter when res.Count + RowCount exceeds len(OutIndices).
	if p.Sink == SinkFilterIndices && int(res.Count)+in.RowCount > len(in.OutIndices) {
		return EvalInterpreted(p, in, res)
	}
	allowNoNull := noNullPtr != 0
	usedCol := vp.UsedCol
	f64Col := vp.F64ColMask
	compCol := vp.CompressedColMask
	alpCol := vp.ALPColMask
	compWidth := vp.CompressedColWidth
	noNullMask := in.ColNoNullMask
	total := in.RowCount

	runSpan := func(off, span int, colHasNull uint64, useNoNull bool) {
		args.RowCount = uint64(span)
		args.RowBase = uint64(in.RowBase + off)
		wordOff := off >> 6
		nWords := (span + 63) >> 6

		if p.Sink == SinkProjectI64 {
			args.OutI64Ptr = uintptr(unsafe.Pointer(&in.OutI64[off]))
		}
		if p.Sink == SinkProjectF64 {
			args.OutF64Ptr = uintptr(unsafe.Pointer(&in.OutF64[off]))
		}
		if (p.Sink == SinkProjectI64 || p.Sink == SinkProjectF64) && len(in.OutNulls) > 0 {
			clear(in.OutNulls[wordOff : wordOff+nWords])
			args.OutNullsPtr = uintptr(unsafe.Pointer(&in.OutNulls[wordOff]))
		} else {
			args.OutNullsPtr = 0
		}
		if p.Sink == SinkFilterBitmask {
			clear(in.OutBitmask[wordOff : wordOff+nWords])
			args.OutBitmaskPtr = uintptr(unsafe.Pointer(&in.OutBitmask[wordOff]))
		}

		rem := usedCol
		for rem != 0 {
			c := bits.TrailingZeros32(rem)
			bit := uint32(1) << uint(c)
			rem &^= bit
			if (f64Col & bit) != 0 {
				args.F64Cols[c] = uintptr(unsafe.Pointer(&in.F64Cols[c][off]))
			} else if (compCol & bit) != 0 {
				byteOff := (off * int(compWidth[c])) >> 3
				args.CompressedCols[c] = uintptr(unsafe.Pointer(&in.CompressedCols[c][byteOff]))
				if (alpCol & bit) != 0 {
					if len(in.ALPExcBitmap[c]) > 0 {
						args.ALPExcBitmapPtr[c] = uintptr(unsafe.Pointer(&in.ALPExcBitmap[c][wordOff]))
						args.ALPExcValsPtr[c] = uintptr(unsafe.Pointer(&in.ALPExcVals[c][off]))
					} else {
						args.ALPExcBitmapPtr[c] = 0
						args.ALPExcValsPtr[c] = 0
					}
				}
			} else {
				args.Cols[c] = uintptr(unsafe.Pointer(&in.Cols[c][off]))
			}
			if (colHasNull&uint64(bit)) != 0 && len(in.ColNulls[c]) > 0 {
				args.ColNulls[c] = uintptr(unsafe.Pointer(&in.ColNulls[c][wordOff]))
			} else {
				args.ColNulls[c] = 0
			}
		}
		args.ColHasNull = colHasNull
		// Recompute stack-derived pointers immediately before entering NOSPLIT
		// callJITCode so a stack copy/shrink between morsels can never leave
		// stale uintptr values in args.
		args.Spill = uintptr(unsafe.Pointer(&spill[0]))
		if p.Sink == SinkMultiAgg {
			args.MultiAggOutPtr = uintptr(unsafe.Pointer(&aggSlots[0]))
		}
		if useNoNull && colHasNull == 0 {
			callJITCode(noNullPtr, unsafe.Pointer(&args))
		} else {
			callJITCode(codePtr, unsafe.Pointer(&args))
		}
	}

	// Execute in MorselRows (16,384) chunks so GC safepoints never stall.
	for off := 0; off < total; off += MorselRows {
		chunk := min(MorselRows, total-off)
		if !allowNoNull {
			var staticNull uint64
			rem := usedCol
			for rem != 0 {
				c := bits.TrailingZeros32(rem)
				bit := uint32(1) << uint(c)
				rem &^= bit
				if len(in.ColNulls[c]) > 0 && (noNullMask&bit) == 0 {
					staticNull |= uint64(bit)
				}
			}
			runSpan(off, chunk, staticNull, false)
			continue
		}

		morselNull := anyColHasNull(usedCol, noNullMask, &in.ColNulls, off, chunk)
		if morselNull == 0 {
			runSpan(off, chunk, 0, true)
			continue
		}
		if chunk < nullAdaptiveMinRow {
			runSpan(off, chunk, morselNull, false)
			continue
		}

		// Adaptive sub-block coalescing: consecutive clean 1024-row blocks run
		// together on NEON/AVX2; consecutive dirty blocks coalesce into one call.
		spanStart := off
		spanNull := anyColHasNull(usedCol, noNullMask, &in.ColNulls, off, min(nullSubBlockRows, chunk))
		for sub := off + nullSubBlockRows; sub < off+chunk; sub += nullSubBlockRows {
			subLen := min(nullSubBlockRows, off+chunk-sub)
			subNull := anyColHasNull(usedCol, noNullMask, &in.ColNulls, sub, subLen)
			if (spanNull == 0) == (subNull == 0) {
				spanNull |= subNull
				continue
			}
			runSpan(spanStart, sub-spanStart, spanNull, spanNull == 0)
			spanStart = sub
			spanNull = subNull
		}
		runSpan(spanStart, off+chunk-spanStart, spanNull, spanNull == 0)
	}

	res.Count = args.OutCount
	if p.Sink == SinkSumF64 || p.Sink == SinkMinMaxSumCountF64 {
		res.SumF64 = math.Float64frombits(uint64(args.OutSum))
		res.MinF64 = math.Float64frombits(uint64(args.OutMin))
		res.MaxF64 = math.Float64frombits(uint64(args.OutMax))
	} else {
		res.Sum = args.OutSum
		res.Min = args.OutMin
		res.Max = args.OutMax
	}
	res.HasMin = args.HasMin != 0
	res.HashOverflow = args.HashOverflow != 0
	res.HashGroups = args.HashGroups
	res.HashTouchedLen = args.HashTouchedLen
	if p.Sink == SinkMultiAgg {
		for ai, a := range p.Aggs {
			ar := &res.AggResults[ai]
			sl := aggSlots[ai]
			ar.Count = sl.Count
			switch a.Op {
			case AggSumI64:
				ar.SumI64 = int64(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggMinI64:
				ar.MinI64 = int64(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggMaxI64:
				ar.MaxI64 = int64(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggSumF64:
				ar.SumF64 = math.Float64frombits(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggMinF64:
				ar.MinF64 = math.Float64frombits(sl.Val)
				ar.HasVal = sl.Count > 0
			case AggMaxF64:
				ar.MaxF64 = math.Float64frombits(sl.Val)
				ar.HasVal = sl.Count > 0
			}
		}
	}

	// Keep entry and all borrowed Go slices alive until after the final native call returns.
	runtime.KeepAlive(entry)
	runtime.KeepAlive(in)
	runtime.KeepAlive(&spill)
	runtime.KeepAlive(&aggSlots)
	runtime.KeepAlive(&args)
	return nil
}

func mapWXExecutablePair(code, noNullCode []byte, pageSize int) ([]byte, uintptr, uintptr, int, error) {
	noNullOff, total, allocLen := codeLayout(code, noNullCode, pageSize)
	if allocLen == 0 {
		return nil, 0, 0, 0, ErrVerifyRejected
	}
	mem, err := acquireWritableWXSlab(allocLen)
	if err != nil {
		return nil, 0, 0, 0, err
	}
	copy(mem, code)
	if len(noNullCode) > 0 {
		copy(mem[noNullOff:], noNullCode)
	}
	if err := sealWXSlab(mem, total); err != nil {
		return nil, 0, 0, 0, err
	}
	ptr := uintptr(unsafe.Pointer(&mem[0]))
	var noNullPtr uintptr
	if len(noNullCode) > 0 {
		noNullPtr = ptr + uintptr(noNullOff)
	}
	return mem, ptr, noNullPtr, total, nil
}

// CompiledPacked holds a verified native zero-decompression packed-column
// SIMD kernel (or safe pure-Go fallback) with strict W^X lifecycle.
type CompiledPacked struct {
	q        PackedQuery
	pl       packedPlan
	slab     *execSlab
	codePtr  uintptr
	cleanup  runtime.Cleanup
	native   bool
	released atomic.Bool
}

// IsNative reports whether cp executes verified native machine code.
func (cp *CompiledPacked) IsNative() bool { return cp != nil && cp.native }

// Release unmaps the executable page backing cp.
func (cp *CompiledPacked) Release() {
	if cp != nil && cp.released.CompareAndSwap(false, true) {
		cp.cleanup.Stop()
		if cp.slab != nil {
			s := cp.slab
			cp.slab = nil
			cp.codePtr = 0
			cp.native = false
			s.dropRef()
		}
	}
}

// Eval evaluates q directly over compressed bytes with 0 B/op and 0 allocs/op warm.
func (cp *CompiledPacked) Eval(col PackedCol, rowCount, rowBase int, outIndices []uint32, res *EvalResult) error {
	if cp == nil || res == nil || rowCount < 0 {
		return ErrBounds
	}
	if cp.released.Load() {
		recordExecUseAfterClose()
		return ErrCacheClosed
	}
	if !cp.native {
		return EvalPackedFallback(cp.q, col, rowCount, rowBase, outIndices, res)
	}
	if cp.q.Width != col.Width || cp.q.Base != col.Base {
		return ErrInvalidIR
	}
	stride := int(cp.q.Width >> 3)
	if len(col.Data) < rowCount*stride {
		return ErrBounds
	}
	if cp.q.Sink == SinkFilterIndices && len(outIndices) < rowCount {
		return ErrBounds
	}
	if rowCount == 0 || cp.pl.kind == packedAlwaysFalse {
		return nil
	}
	var args packedArgs
	args.DataPtr = uintptr(unsafe.Pointer(&col.Data[0]))
	args.RowCount = uint64(rowCount)
	args.RowBase = uint64(rowBase)
	args.OutCount = res.Count
	if cp.q.Sink == SinkFilterIndices && len(outIndices) > 0 {
		args.OutIndices = uintptr(unsafe.Pointer(&outIndices[0]))
	}
	callJITCode(cp.codePtr, unsafe.Pointer(&args))
	delta := args.OutCount - res.Count
	res.Count = args.OutCount
	if cp.q.Sink == SinkSumI64 {
		res.Sum += int64(args.OutSum) + int64(delta)*cp.q.Base
	}
	runtime.KeepAlive(cp)
	runtime.KeepAlive(col.Data)
	runtime.KeepAlive(outIndices)
	runtime.KeepAlive(&args)
	return nil
}

// CompiledInt128 holds a verified native 128-bit integer (DECIMAL(38,s) / UUID)
// kernel (or safe pure-Go fallback) with strict W^X lifecycle.
type CompiledInt128 struct {
	q        Int128Query
	slab     *execSlab
	codePtr  uintptr
	cleanup  runtime.Cleanup
	native   bool
	released atomic.Bool
}

// IsNative reports whether cp executes verified native machine code.
func (cp *CompiledInt128) IsNative() bool { return cp != nil && cp.native }

func (cp *CompiledInt128) mapCode(code []byte) error {
	mem, ptr, _, used, err := mapWXExecutablePair(code, nil, nativePageSize())
	if err != nil {
		return err
	}
	slab := &execSlab{mem: mem, used: used}
	slab.refs.Store(1)
	cp.slab = slab
	cp.codePtr = ptr
	return nil
}

// Release unmaps the executable page backing cp.
func (cp *CompiledInt128) Release() {
	if cp != nil && cp.released.CompareAndSwap(false, true) {
		cp.cleanup.Stop()
		if cp.slab != nil {
			s := cp.slab
			cp.slab = nil
			cp.codePtr = 0
			cp.native = false
			s.dropRef()
		}
	}
}

// Eval executes q over 128-bit values with 0 B/op and 0 allocs/op warm.
func (cp *CompiledInt128) Eval(in *Int128Input, res *Int128Result) error {
	if cp == nil || in == nil || res == nil {
		return ErrBounds
	}
	if cp.released.Load() {
		recordExecUseAfterClose()
		return ErrCacheClosed
	}
	if !cp.native {
		return EvalInt128Fallback(cp.q, in, res)
	}
	if err := CheckInt128Bounds(cp.q, in); err != nil {
		return err
	}
	if in.RowCount == 0 {
		return nil
	}
	if cp.q.Sink == SinkFilterIndices && int(res.Count)+in.RowCount > len(in.OutIndices) {
		return EvalInt128Fallback(cp.q, in, res)
	}
	if cp.q.Sink == SinkFilterBitmask {
		clear(in.OutBitmask[:(in.RowCount+63)>>6])
	}
	var args int128Args
	args.RowCount = uint64(in.RowCount)
	args.RowBase = uint64(in.RowBase)
	args.ColPtr = uintptr(unsafe.Pointer(&in.Col[0]))
	if !in.ColNoNull && len(in.Nulls) > 0 && chunkHasAnyNull(in.Nulls, 0, in.RowCount) {
		args.NullsPtr = uintptr(unsafe.Pointer(&in.Nulls[0]))
		args.HasNull = 1
	}
	args.ParamALo = in.ParamA.Lo
	args.ParamAHi = in.ParamA.Hi
	args.ParamBLo = in.ParamB.Lo
	args.ParamBHi = in.ParamB.Hi
	args.OutCount = res.Count
	args.OutSumLo = res.Sum.Lo
	args.OutSumHi = res.Sum.Hi
	args.OutMinLo = res.Min.Lo
	args.OutMinHi = res.Min.Hi
	args.OutMaxLo = res.Max.Lo
	args.OutMaxHi = res.Max.Hi
	if res.HasMin {
		args.HasMin = 1
	}
	if cp.q.Sink == SinkFilterIndices && len(in.OutIndices) > 0 {
		args.OutIndicesPtr = uintptr(unsafe.Pointer(&in.OutIndices[0]))
	}
	if cp.q.Sink == SinkFilterBitmask && len(in.OutBitmask) > 0 {
		args.OutBitmaskPtr = uintptr(unsafe.Pointer(&in.OutBitmask[0]))
	}
	if cp.q.Sink == SinkHashGroupSum && len(in.HashKeys) > 0 {
		args.HashKeysPtr = uintptr(unsafe.Pointer(&in.HashKeys[0]))
		args.HashSumsPtr = uintptr(unsafe.Pointer(&in.HashSums[0]))
		args.HashCountsPtr = uintptr(unsafe.Pointer(&in.HashCounts[0]))
		args.HashCap = uint64(len(in.HashKeys))
		args.HashGroups = res.HashGroups
		args.HashTouchedLen = res.HashTouchedLen
		if len(in.HashTouched) > 0 {
			args.HashTouchedPtr = uintptr(unsafe.Pointer(&in.HashTouched[0]))
			args.HashTouchedCap = uint64(len(in.HashTouched))
		}
		if res.HashOverflow {
			args.HashOverflow = 1
		}
	}
	callJITCode(cp.codePtr, unsafe.Pointer(&args))
	res.Count = args.OutCount
	res.Sum = Int128{Lo: args.OutSumLo, Hi: args.OutSumHi}
	res.Min = Int128{Lo: args.OutMinLo, Hi: args.OutMinHi}
	res.Max = Int128{Lo: args.OutMaxLo, Hi: args.OutMaxHi}
	res.HasMin = args.HasMin != 0
	if cp.q.Sink == SinkHashGroupSum {
		res.HashGroups = args.HashGroups
		res.HashTouchedLen = args.HashTouchedLen
		res.HashOverflow = args.HashOverflow != 0
	}
	runtime.KeepAlive(cp)
	runtime.KeepAlive(in.Col)
	runtime.KeepAlive(in.Nulls)
	runtime.KeepAlive(in.OutIndices)
	runtime.KeepAlive(in.OutBitmask)
	runtime.KeepAlive(in.HashKeys)
	runtime.KeepAlive(in.HashSums)
	runtime.KeepAlive(in.HashCounts)
	runtime.KeepAlive(in.HashTouched)
	runtime.KeepAlive(&args)
	return nil
}

// CompiledStrView16 holds a verified native 16-byte German-style string kernel
// (or safe pure-Go fallback) with strict W^X lifecycle.
type CompiledStrView16 struct {
	q        StrView16Query
	slab     *execSlab
	codePtr  uintptr
	cleanup  runtime.Cleanup
	native   bool
	released atomic.Bool
}

// IsNative reports whether cp executes verified native machine code.
func (cp *CompiledStrView16) IsNative() bool { return cp != nil && cp.native }

func (cp *CompiledStrView16) mapCode(code []byte) error {
	mem, ptr, _, used, err := mapWXExecutablePair(code, nil, nativePageSize())
	if err != nil {
		return err
	}
	slab := &execSlab{mem: mem, used: used}
	slab.refs.Store(1)
	cp.slab = slab
	cp.codePtr = ptr
	return nil
}

// Release unmaps the executable page backing cp.
func (cp *CompiledStrView16) Release() {
	if cp != nil && cp.released.CompareAndSwap(false, true) {
		cp.cleanup.Stop()
		if cp.slab != nil {
			s := cp.slab
			cp.slab = nil
			cp.codePtr = 0
			cp.native = false
			s.dropRef()
		}
	}
}

// Eval executes q over 16-byte German-style string views with 0 B/op and 0 allocs/op warm.
func (cp *CompiledStrView16) Eval(in *StrView16Input, res *EvalResult) error {
	if cp == nil || in == nil || res == nil {
		return ErrBounds
	}
	if cp.released.Load() {
		recordExecUseAfterClose()
		return ErrCacheClosed
	}
	if !cp.native {
		return EvalStrView16Fallback(cp.q, in, res)
	}
	if err := CheckStrView16Bounds(cp.q, in); err != nil {
		return err
	}
	if in.RowCount == 0 {
		return nil
	}
	if cp.q.Sink == SinkFilterIndices && int(res.Count)+in.RowCount > len(in.OutIndices) {
		return EvalStrView16Fallback(cp.q, in, res)
	}
	if cp.q.Sink == SinkFilterBitmask {
		clear(in.OutBitmask[:(in.RowCount+63)>>6])
	}
	var args strView16Args
	args.RowCount = uint64(in.RowCount)
	args.RowBase = uint64(in.RowBase)
	args.ColPtr = uintptr(unsafe.Pointer(&in.Col[0]))
	if len(in.Arena) > 0 {
		args.ArenaPtr = uintptr(unsafe.Pointer(&in.Arena[0]))
		args.ArenaLen = uint64(len(in.Arena))
	}
	if !in.ColNoNull && len(in.Nulls) > 0 && chunkHasAnyNull(in.Nulls, 0, in.RowCount) {
		args.NullsPtr = uintptr(unsafe.Pointer(&in.Nulls[0]))
		args.HasNull = 1
	}
	if len(in.Target) > 0 {
		args.TargetPtr = uintptr(unsafe.Pointer(&in.Target[0]))
		args.TargetLen = uint64(len(in.Target))
		var pfx [4]byte
		copy(pfx[:], in.Target)
		args.TargetPrefix = uint64(uint32(pfx[0])<<24 | uint32(pfx[1])<<16 | uint32(pfx[2])<<8 | uint32(pfx[3]))
		if len(in.Target) > 4 {
			var tail [8]byte
			copy(tail[:], in.Target[4:])
			args.TargetTail = uint64(tail[0])<<56 | uint64(tail[1])<<48 | uint64(tail[2])<<40 | uint64(tail[3])<<32 |
				uint64(tail[4])<<24 | uint64(tail[5])<<16 | uint64(tail[6])<<8 | uint64(tail[7])
		}
	}
	args.OutCount = res.Count
	if cp.q.Sink == SinkFilterIndices && len(in.OutIndices) > 0 {
		args.OutIndicesPtr = uintptr(unsafe.Pointer(&in.OutIndices[0]))
	}
	if cp.q.Sink == SinkFilterBitmask && len(in.OutBitmask) > 0 {
		args.OutBitmaskPtr = uintptr(unsafe.Pointer(&in.OutBitmask[0]))
	}
	callJITCode(cp.codePtr, unsafe.Pointer(&args))
	if args.OOBFlag != 0 {
		return ErrBounds
	}
	res.Count = args.OutCount
	runtime.KeepAlive(cp)
	runtime.KeepAlive(in.Col)
	runtime.KeepAlive(in.Arena)
	runtime.KeepAlive(in.Nulls)
	runtime.KeepAlive(in.Target)
	runtime.KeepAlive(in.OutIndices)
	runtime.KeepAlive(in.OutBitmask)
	runtime.KeepAlive(&args)
	return nil
}
