//go:build (arm64 || amd64) && unix && !nojit

package exprjit

import (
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
func callBatchArgsDirect(codePtr uintptr, args *batchArgs) {
	callJITCode(codePtr, unsafe.Pointer(args))
	runtime.KeepAlive(args)
}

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

func compileWireBinaryNative(specs []WireColSpec) (func(in *WireBinaryInput) (int, error), func() error, error) {
	var code, noNullCode []byte
	var err error
	switch runtime.GOARCH {
	case "arm64":
		_, code, err = EmitARM64WireBinary(specs)
		if err == nil && validateNativeWireNoNullSpecs(specs) == nil {
			_, noNullCode, _ = EmitARM64WireBinaryNoNull(specs)
		}
	case "amd64":
		code, err = EmitAMD64WireBinary(specs)
		if err == nil && validateNativeWireNoNullSpecs(specs) == nil {
			noNullCode, _ = EmitAMD64WireBinaryNoNull(specs)
		}
	default:
		return nil, nil, ErrUnsupported
	}
	if err != nil {
		return nil, nil, err
	}
	mem, ptr, noNullPtr, used, err := mapWXExecutablePair(code, noNullCode, nativePageSize())
	if err != nil {
		return nil, nil, err
	}
	slab := &execSlab{mem: mem, used: used}
	slab.refs.Store(1)
	var closeMu sync.RWMutex
	var closed bool
	specCopy := append([]WireColSpec(nil), specs...)
	hasStrView16 := false
	for _, sp := range specCopy {
		if sp.Kind == WireColStrView16 {
			hasStrView16 = true
			break
		}
	}
	emitFn := func(in *WireBinaryInput) (int, error) {
		if in == nil || in.RowCount < 0 {
			return 0, ErrBounds
		}
		if in.RowCount == 0 {
			if len(in.SelIndices) > 0 {
				return 0, ErrBounds
			}
			return 0, nil
		}
		var wa wireArgs
		if err := prepareWireBinaryArgs(specCopy, in, &wa); err != nil {
			return 0, err
		}
		if hasStrView16 && wireArgsStrArenaOverlapsOut(specCopy, &wa) {
			closeMu.RLock()
			if closed {
				closeMu.RUnlock()
				recordExecUseAfterClose()
				return 0, ErrCacheClosed
			}
			closeMu.RUnlock()
			return EvalWireBinaryFallback(specCopy, in)
		}
		target := ptr
		if noNullPtr != 0 {
			allNoNull := true
			for i := range specCopy {
				if wa.ColNullsPtrs[i] != 0 {
					allNoNull = false
					break
				}
			}
			if allNoNull {
				target = noNullPtr
			}
		}
		closeMu.RLock()
		if closed {
			closeMu.RUnlock()
			recordExecUseAfterClose()
			return 0, ErrCacheClosed
		}
		slab.refs.Add(1)
		closeMu.RUnlock()
		callJITCode(target, unsafe.Pointer(&wa))
		slab.dropRef()
		runtime.KeepAlive(in)
		runtime.KeepAlive(&wa)
		if wa.OOBFlag != 0 {
			if target == noNullPtr {
				return EvalWireBinaryFallback(specCopy, in)
			}
			return int(wa.OutPos), ErrBounds
		}
		return int(wa.OutPos), nil
	}
	closeFn := func() error {
		closeMu.Lock()
		if closed {
			closeMu.Unlock()
			return nil
		}
		closed = true
		closeMu.Unlock()
		slab.dropRef()
		return nil
	}
	return emitFn, closeFn, nil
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
	if cp.q.Sink == SinkFilterIndices && (uint64(in.RowCount) > uint64(len(in.OutIndices)) || res.Count > uint64(len(in.OutIndices))-uint64(in.RowCount)) {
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
	if cp.q.Sink == SinkFilterIndices && (uint64(in.RowCount) > uint64(len(in.OutIndices)) || res.Count > uint64(len(in.OutIndices))-uint64(in.RowCount)) {
		return EvalStrView16Fallback(cp.q, in, res)
	}
	var args strView16Args
	prepareStrView16Args(cp.q, in, res, &args)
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
