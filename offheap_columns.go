package exprjit

import (
	"math"
	"runtime"
	"sync/atomic"

	"github.com/thesyncim/vibemem"
	"github.com/thesyncim/vibemem/memlife"
)

func offHeapSliceBytes(elemCap, elemSize, align int) (int, bool) {
	if elemCap <= 0 || elemSize <= 0 || align <= 0 {
		return 0, false
	}
	pad := align - 1
	if elemCap > (math.MaxInt-pad)/elemSize {
		return 0, false
	}
	return elemCap*elemSize + pad, true
}

func offHeapHashTableBytes(capPow2, maxAggs int) (int, bool) {
	if capPow2 <= 0 {
		return 0, false
	}
	maxAggs = clampMaxAggs(maxAggs)
	// Reserve 7 bytes for 8-byte base alignment, then:
	//   Keys, Keys2, Sums, Counts, Mins, Maxs: 6 * align8(capPow2 * 8)
	//   Touched:                                   align8(capPow2 * 4)
	//   AggVals, AggCounts:            2*maxAggs * align8(capPow2 * 8)
	if capPow2 > (math.MaxInt-7)/8 {
		return 0, false
	}
	hashBytes := align8(capPow2 * 8)
	touchedBytes := align8(capPow2 * 4)
	arrays := 6 + 2*maxAggs
	if hashBytes > (math.MaxInt-7-touchedBytes)/arrays {
		return 0, false
	}
	return 7 + arrays*hashBytes + touchedBytes, true
}

func growCap(curCap, need int) int {
	if curCap >= need {
		return curCap
	}
	doubled := curCap * 2
	if curCap > math.MaxInt/2 || doubled < need {
		return need
	}
	return doubled
}

func allocOffHeapTyped[T any](
	alloc *vibemem.Allocator,
	elemCap, elemSize, align int,
	carve func([]byte, int) ([]T, bool),
) ([]T, *offHeapLeaseBox, bool, error) {
	total, ok := offHeapSliceBytes(elemCap, elemSize, align)
	if !ok {
		return nil, nil, false, ErrBounds
	}
	lease, err := alloc.Acquire(total)
	if err != nil {
		return nil, nil, false, err
	}
	buf := lease.Bytes()
	clear(buf[:total])
	data, carved := carve(buf[:total], elemCap)
	if !carved {
		lease.Release()
		return make([]T, elemCap), nil, false, nil
	}
	return data, &offHeapLeaseBox{lease: lease}, true, nil
}

func growOffHeapTyped[O, T any](
	owner *O,
	alloc *vibemem.Allocator,
	leaseBox *atomic.Pointer[offHeapLeaseBox],
	cleanup *runtime.Cleanup,
	offHeap *atomic.Bool,
	data *[]T,
	curLen int,
	elemSize, align int,
	n int,
	carve func([]byte, int) ([]T, bool),
) error {
	if n < 0 {
		return ErrBounds
	}
	if n <= len(*data)-curLen {
		return nil
	}
	if curLen > math.MaxInt-n {
		return ErrBounds
	}
	newCap := growCap(len(*data), curLen+n)
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	newData, newLB, isOffHeap, err := allocOffHeapTyped(alloc, newCap, elemSize, align, carve)
	if err != nil {
		return err
	}
	copy(newData, (*data)[:curLen])
	cleanup.Stop()
	oldLB := leaseBox.Swap(newLB)
	releaseOffHeapLeaseBox(oldLB)
	*data = newData
	offHeap.Store(isOffHeap)
	if newLB != nil {
		*cleanup = runtime.AddCleanup(owner, releaseOffHeapLeaseBox, newLB)
	}
	return nil
}

func shouldReusePooledCap(curCap, baseCap int) bool {
	if baseCap <= 0 {
		return true
	}
	if baseCap > math.MaxInt/4 {
		return curCap <= baseCap
	}
	return curCap <= baseCap*4
}

// OffHeapInt64Slice is a GC-invisible, 8-byte-aligned []int64 backed by a
// vibemem.Allocator lease (with pure-Go heap fallback when off-heap carving is
// unavailable, such as -tags nojit builds). Slices returned by Data remain valid
// only until Release is called or the slice becomes unreachable.
type OffHeapInt64Slice struct {
	alloc    *vibemem.Allocator
	data     []int64
	len      int
	leaseBox atomic.Pointer[offHeapLeaseBox]
	cleanup  runtime.Cleanup
	released atomic.Bool
	offHeap  atomic.Bool
}

// NewOffHeapInt64Slice allocates an OffHeapInt64Slice with initial capacity
// elemCap and length 0. When alloc is nil, DefaultOffHeapAllocator() is used.
func NewOffHeapInt64Slice(alloc *vibemem.Allocator, elemCap int) (*OffHeapInt64Slice, error) {
	if elemCap < 0 {
		return nil, ErrBounds
	}
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	s := &OffHeapInt64Slice{alloc: alloc}
	if elemCap == 0 {
		return s, nil
	}
	data, lb, isOffHeap, err := allocOffHeapTyped(alloc, elemCap, 8, 8, carveOffHeapInt64)
	if err != nil {
		return nil, err
	}
	s.data = data
	s.offHeap.Store(isOffHeap)
	if lb != nil {
		s.leaseBox.Store(lb)
		s.cleanup = runtime.AddCleanup(s, releaseOffHeapLeaseBox, lb)
	}
	return s, nil
}

// Data returns the live subslice of length Len() and capacity Cap().
func (s *OffHeapInt64Slice) Data() []int64 {
	if s == nil {
		return nil
	}
	return s.data[:s.len]
}

// Len returns the logical element count.
func (s *OffHeapInt64Slice) Len() int {
	if s == nil {
		return 0
	}
	return s.len
}

// Cap returns the allocated element capacity.
func (s *OffHeapInt64Slice) Cap() int {
	if s == nil {
		return 0
	}
	return len(s.data)
}

// IsOffHeap reports whether the backing storage lives outside the Go heap.
func (s *OffHeapInt64Slice) IsOffHeap() bool {
	return s != nil && s.offHeap.Load()
}

// SetLen sets the logical length to n (requiring 0 <= n <= Cap()).
func (s *OffHeapInt64Slice) SetLen(n int) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if n < 0 || n > len(s.data) {
		return ErrBounds
	}
	s.len = n
	return nil
}

// Append appends v, growing off-heap capacity if needed.
func (s *OffHeapInt64Slice) Append(v int64) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if s.len == len(s.data) {
		if err := s.Grow(1); err != nil {
			return err
		}
	}
	s.data[s.len] = v
	s.len++
	return nil
}

// AppendSlice appends all elements of vals, growing off-heap capacity if needed.
func (s *OffHeapInt64Slice) AppendSlice(vals []int64) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if len(vals) == 0 {
		return nil
	}
	if len(vals) > len(s.data)-s.len {
		if err := s.Grow(len(vals)); err != nil {
			return err
		}
	}
	copy(s.data[s.len:], vals)
	s.len += len(vals)
	return nil
}

// Grow guarantees space for at least n additional elements beyond Len().
func (s *OffHeapInt64Slice) Grow(n int) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	return growOffHeapTyped(s, s.alloc, &s.leaseBox, &s.cleanup, &s.offHeap, &s.data, s.len, 8, 8, n, carveOffHeapInt64)
}

// Reset sets Len() to 0 while retaining the allocated off-heap capacity.
func (s *OffHeapInt64Slice) Reset() {
	if s == nil {
		return
	}
	s.len = 0
}

// Release releases the backing vibemem.Lease and stops the cleanup hook.
// Idempotent and safe under concurrent calls.
func (s *OffHeapInt64Slice) Release() {
	if s == nil || !s.released.CompareAndSwap(false, true) {
		return
	}
	s.cleanup.Stop()
	s.data = nil
	s.len = 0
	s.offHeap.Store(false)
	releaseOffHeapLeaseBox(s.leaseBox.Swap(nil))
}

// NewOffHeapInt64Pool returns a memlife.Pool backed by off-heap
// OffHeapInt64Slice instances (zero raw sync.Pool). Idle slices evicted by GC
// still release their leases via runtime.AddCleanup.
func NewOffHeapInt64Pool(alloc *vibemem.Allocator, elemCap int) *memlife.Pool[OffHeapInt64Slice] {
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	p := memlife.NewPool(
		func() *OffHeapInt64Slice {
			s, err := NewOffHeapInt64Slice(alloc, elemCap)
			if err != nil {
				return nil
			}
			return s
		},
		func(s *OffHeapInt64Slice) bool {
			if s == nil || s.released.Load() || !shouldReusePooledCap(s.Cap(), elemCap) {
				return false
			}
			s.Reset()
			return true
		},
	)
	return &p
}

// OffHeapFloat64Slice is a GC-invisible, 8-byte-aligned []float64 backed by a
// vibemem.Allocator lease (with pure-Go heap fallback when off-heap carving is
// unavailable, such as -tags nojit builds).
type OffHeapFloat64Slice struct {
	alloc    *vibemem.Allocator
	data     []float64
	len      int
	leaseBox atomic.Pointer[offHeapLeaseBox]
	cleanup  runtime.Cleanup
	released atomic.Bool
	offHeap  atomic.Bool
}

// NewOffHeapFloat64Slice allocates an OffHeapFloat64Slice with initial capacity
// elemCap and length 0. When alloc is nil, DefaultOffHeapAllocator() is used.
func NewOffHeapFloat64Slice(alloc *vibemem.Allocator, elemCap int) (*OffHeapFloat64Slice, error) {
	if elemCap < 0 {
		return nil, ErrBounds
	}
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	s := &OffHeapFloat64Slice{alloc: alloc}
	if elemCap == 0 {
		return s, nil
	}
	data, lb, isOffHeap, err := allocOffHeapTyped(alloc, elemCap, 8, 8, carveOffHeapFloat64)
	if err != nil {
		return nil, err
	}
	s.data = data
	s.offHeap.Store(isOffHeap)
	if lb != nil {
		s.leaseBox.Store(lb)
		s.cleanup = runtime.AddCleanup(s, releaseOffHeapLeaseBox, lb)
	}
	return s, nil
}

// Data returns the live subslice of length Len() and capacity Cap().
func (s *OffHeapFloat64Slice) Data() []float64 {
	if s == nil {
		return nil
	}
	return s.data[:s.len]
}

// Len returns the logical element count.
func (s *OffHeapFloat64Slice) Len() int {
	if s == nil {
		return 0
	}
	return s.len
}

// Cap returns the allocated element capacity.
func (s *OffHeapFloat64Slice) Cap() int {
	if s == nil {
		return 0
	}
	return len(s.data)
}

// IsOffHeap reports whether the backing storage lives outside the Go heap.
func (s *OffHeapFloat64Slice) IsOffHeap() bool {
	return s != nil && s.offHeap.Load()
}

// SetLen sets the logical length to n (requiring 0 <= n <= Cap()).
func (s *OffHeapFloat64Slice) SetLen(n int) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if n < 0 || n > len(s.data) {
		return ErrBounds
	}
	s.len = n
	return nil
}

// Append appends v, growing off-heap capacity if needed.
func (s *OffHeapFloat64Slice) Append(v float64) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if s.len == len(s.data) {
		if err := s.Grow(1); err != nil {
			return err
		}
	}
	s.data[s.len] = v
	s.len++
	return nil
}

// AppendSlice appends all elements of vals, growing off-heap capacity if needed.
func (s *OffHeapFloat64Slice) AppendSlice(vals []float64) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if len(vals) == 0 {
		return nil
	}
	if len(vals) > len(s.data)-s.len {
		if err := s.Grow(len(vals)); err != nil {
			return err
		}
	}
	copy(s.data[s.len:], vals)
	s.len += len(vals)
	return nil
}

// Grow guarantees space for at least n additional elements beyond Len().
func (s *OffHeapFloat64Slice) Grow(n int) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	return growOffHeapTyped(s, s.alloc, &s.leaseBox, &s.cleanup, &s.offHeap, &s.data, s.len, 8, 8, n, carveOffHeapFloat64)
}

// Reset sets Len() to 0 while retaining the allocated off-heap capacity.
func (s *OffHeapFloat64Slice) Reset() {
	if s == nil {
		return
	}
	s.len = 0
}

// Release releases the backing vibemem.Lease and stops the cleanup hook.
// Idempotent and safe under concurrent calls.
func (s *OffHeapFloat64Slice) Release() {
	if s == nil || !s.released.CompareAndSwap(false, true) {
		return
	}
	s.cleanup.Stop()
	s.data = nil
	s.len = 0
	s.offHeap.Store(false)
	releaseOffHeapLeaseBox(s.leaseBox.Swap(nil))
}

// NewOffHeapFloat64Pool returns a memlife.Pool backed by off-heap
// OffHeapFloat64Slice instances (zero raw sync.Pool).
func NewOffHeapFloat64Pool(alloc *vibemem.Allocator, elemCap int) *memlife.Pool[OffHeapFloat64Slice] {
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	p := memlife.NewPool(
		func() *OffHeapFloat64Slice {
			s, err := NewOffHeapFloat64Slice(alloc, elemCap)
			if err != nil {
				return nil
			}
			return s
		},
		func(s *OffHeapFloat64Slice) bool {
			if s == nil || s.released.Load() || !shouldReusePooledCap(s.Cap(), elemCap) {
				return false
			}
			s.Reset()
			return true
		},
	)
	return &p
}

// OffHeapUint64Slice is a GC-invisible, 8-byte-aligned []uint64 backed by a
// vibemem.Allocator lease (with pure-Go heap fallback when off-heap carving is
// unavailable, such as -tags nojit builds).
type OffHeapUint64Slice struct {
	alloc    *vibemem.Allocator
	data     []uint64
	len      int
	leaseBox atomic.Pointer[offHeapLeaseBox]
	cleanup  runtime.Cleanup
	released atomic.Bool
	offHeap  atomic.Bool
}

// NewOffHeapUint64Slice allocates an OffHeapUint64Slice with initial capacity
// elemCap and length 0. When alloc is nil, DefaultOffHeapAllocator() is used.
func NewOffHeapUint64Slice(alloc *vibemem.Allocator, elemCap int) (*OffHeapUint64Slice, error) {
	if elemCap < 0 {
		return nil, ErrBounds
	}
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	s := &OffHeapUint64Slice{alloc: alloc}
	if elemCap == 0 {
		return s, nil
	}
	data, lb, isOffHeap, err := allocOffHeapTyped(alloc, elemCap, 8, 8, carveOffHeapUint64)
	if err != nil {
		return nil, err
	}
	s.data = data
	s.offHeap.Store(isOffHeap)
	if lb != nil {
		s.leaseBox.Store(lb)
		s.cleanup = runtime.AddCleanup(s, releaseOffHeapLeaseBox, lb)
	}
	return s, nil
}

// Data returns the live subslice of length Len() and capacity Cap().
func (s *OffHeapUint64Slice) Data() []uint64 {
	if s == nil {
		return nil
	}
	return s.data[:s.len]
}

// Len returns the logical element count.
func (s *OffHeapUint64Slice) Len() int {
	if s == nil {
		return 0
	}
	return s.len
}

// Cap returns the allocated element capacity.
func (s *OffHeapUint64Slice) Cap() int {
	if s == nil {
		return 0
	}
	return len(s.data)
}

// IsOffHeap reports whether the backing storage lives outside the Go heap.
func (s *OffHeapUint64Slice) IsOffHeap() bool {
	return s != nil && s.offHeap.Load()
}

// SetLen sets the logical length to n (requiring 0 <= n <= Cap()).
func (s *OffHeapUint64Slice) SetLen(n int) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if n < 0 || n > len(s.data) {
		return ErrBounds
	}
	s.len = n
	return nil
}

// Append appends v, growing off-heap capacity if needed.
func (s *OffHeapUint64Slice) Append(v uint64) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if s.len == len(s.data) {
		if err := s.Grow(1); err != nil {
			return err
		}
	}
	s.data[s.len] = v
	s.len++
	return nil
}

// AppendSlice appends all elements of vals, growing off-heap capacity if needed.
func (s *OffHeapUint64Slice) AppendSlice(vals []uint64) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if len(vals) == 0 {
		return nil
	}
	if len(vals) > len(s.data)-s.len {
		if err := s.Grow(len(vals)); err != nil {
			return err
		}
	}
	copy(s.data[s.len:], vals)
	s.len += len(vals)
	return nil
}

// Grow guarantees space for at least n additional elements beyond Len().
func (s *OffHeapUint64Slice) Grow(n int) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	return growOffHeapTyped(s, s.alloc, &s.leaseBox, &s.cleanup, &s.offHeap, &s.data, s.len, 8, 8, n, carveOffHeapUint64)
}

// Reset sets Len() to 0 while retaining the allocated off-heap capacity.
func (s *OffHeapUint64Slice) Reset() {
	if s == nil {
		return
	}
	s.len = 0
}

// Release releases the backing vibemem.Lease and stops the cleanup hook.
// Idempotent and safe under concurrent calls.
func (s *OffHeapUint64Slice) Release() {
	if s == nil || !s.released.CompareAndSwap(false, true) {
		return
	}
	s.cleanup.Stop()
	s.data = nil
	s.len = 0
	s.offHeap.Store(false)
	releaseOffHeapLeaseBox(s.leaseBox.Swap(nil))
}

// NewOffHeapUint64Pool returns a memlife.Pool backed by off-heap
// OffHeapUint64Slice instances (zero raw sync.Pool).
func NewOffHeapUint64Pool(alloc *vibemem.Allocator, elemCap int) *memlife.Pool[OffHeapUint64Slice] {
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	p := memlife.NewPool(
		func() *OffHeapUint64Slice {
			s, err := NewOffHeapUint64Slice(alloc, elemCap)
			if err != nil {
				return nil
			}
			return s
		},
		func(s *OffHeapUint64Slice) bool {
			if s == nil || s.released.Load() || !shouldReusePooledCap(s.Cap(), elemCap) {
				return false
			}
			s.Reset()
			return true
		},
	)
	return &p
}

// OffHeapInt128Slice is a GC-invisible, 16-byte-aligned []Int128 backed by a
// vibemem.Allocator lease (with pure-Go heap fallback when off-heap carving is
// unavailable, such as -tags nojit builds).
type OffHeapInt128Slice struct {
	alloc    *vibemem.Allocator
	data     []Int128
	len      int
	leaseBox atomic.Pointer[offHeapLeaseBox]
	cleanup  runtime.Cleanup
	released atomic.Bool
	offHeap  atomic.Bool
}

// NewOffHeapInt128Slice allocates an OffHeapInt128Slice with initial capacity
// elemCap (16-byte aligned) and length 0. When alloc is nil,
// DefaultOffHeapAllocator() is used.
func NewOffHeapInt128Slice(alloc *vibemem.Allocator, elemCap int) (*OffHeapInt128Slice, error) {
	if elemCap < 0 {
		return nil, ErrBounds
	}
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	s := &OffHeapInt128Slice{alloc: alloc}
	if elemCap == 0 {
		return s, nil
	}
	data, lb, isOffHeap, err := allocOffHeapTyped(alloc, elemCap, 16, 16, carveOffHeapInt128)
	if err != nil {
		return nil, err
	}
	s.data = data
	s.offHeap.Store(isOffHeap)
	if lb != nil {
		s.leaseBox.Store(lb)
		s.cleanup = runtime.AddCleanup(s, releaseOffHeapLeaseBox, lb)
	}
	return s, nil
}

// Data returns the live subslice of length Len() and capacity Cap().
func (s *OffHeapInt128Slice) Data() []Int128 {
	if s == nil {
		return nil
	}
	return s.data[:s.len]
}

// Len returns the logical element count.
func (s *OffHeapInt128Slice) Len() int {
	if s == nil {
		return 0
	}
	return s.len
}

// Cap returns the allocated element capacity.
func (s *OffHeapInt128Slice) Cap() int {
	if s == nil {
		return 0
	}
	return len(s.data)
}

// IsOffHeap reports whether the backing storage lives outside the Go heap.
func (s *OffHeapInt128Slice) IsOffHeap() bool {
	return s != nil && s.offHeap.Load()
}

// SetLen sets the logical length to n (requiring 0 <= n <= Cap()).
func (s *OffHeapInt128Slice) SetLen(n int) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if n < 0 || n > len(s.data) {
		return ErrBounds
	}
	s.len = n
	return nil
}

// Append appends v, growing off-heap capacity if needed.
func (s *OffHeapInt128Slice) Append(v Int128) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if s.len == len(s.data) {
		if err := s.Grow(1); err != nil {
			return err
		}
	}
	s.data[s.len] = v
	s.len++
	return nil
}

// AppendSlice appends all elements of vals, growing off-heap capacity if needed.
func (s *OffHeapInt128Slice) AppendSlice(vals []Int128) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if len(vals) == 0 {
		return nil
	}
	if len(vals) > len(s.data)-s.len {
		if err := s.Grow(len(vals)); err != nil {
			return err
		}
	}
	copy(s.data[s.len:], vals)
	s.len += len(vals)
	return nil
}

// Grow guarantees space for at least n additional elements beyond Len().
func (s *OffHeapInt128Slice) Grow(n int) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	return growOffHeapTyped(s, s.alloc, &s.leaseBox, &s.cleanup, &s.offHeap, &s.data, s.len, 16, 16, n, carveOffHeapInt128)
}

// Reset sets Len() to 0 while retaining the allocated off-heap capacity.
func (s *OffHeapInt128Slice) Reset() {
	if s == nil {
		return
	}
	s.len = 0
}

// Release releases the backing vibemem.Lease and stops the cleanup hook.
// Idempotent and safe under concurrent calls.
func (s *OffHeapInt128Slice) Release() {
	if s == nil || !s.released.CompareAndSwap(false, true) {
		return
	}
	s.cleanup.Stop()
	s.data = nil
	s.len = 0
	s.offHeap.Store(false)
	releaseOffHeapLeaseBox(s.leaseBox.Swap(nil))
}

// NewOffHeapInt128Pool returns a memlife.Pool backed by off-heap
// OffHeapInt128Slice instances (zero raw sync.Pool).
func NewOffHeapInt128Pool(alloc *vibemem.Allocator, elemCap int) *memlife.Pool[OffHeapInt128Slice] {
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	p := memlife.NewPool(
		func() *OffHeapInt128Slice {
			s, err := NewOffHeapInt128Slice(alloc, elemCap)
			if err != nil {
				return nil
			}
			return s
		},
		func(s *OffHeapInt128Slice) bool {
			if s == nil || s.released.Load() || !shouldReusePooledCap(s.Cap(), elemCap) {
				return false
			}
			s.Reset()
			return true
		},
	)
	return &p
}

// OffHeapStrView16Slice is a GC-invisible, 16-byte-aligned []StringView16
// backed by a vibemem.Allocator lease (with pure-Go heap fallback when off-heap
// carving is unavailable, such as -tags nojit builds).
type OffHeapStrView16Slice struct {
	alloc    *vibemem.Allocator
	data     []StringView16
	len      int
	leaseBox atomic.Pointer[offHeapLeaseBox]
	cleanup  runtime.Cleanup
	released atomic.Bool
	offHeap  atomic.Bool
}

// NewOffHeapStrView16Slice allocates an OffHeapStrView16Slice with initial
// capacity elemCap (16-byte aligned) and length 0. When alloc is nil,
// DefaultOffHeapAllocator() is used.
func NewOffHeapStrView16Slice(alloc *vibemem.Allocator, elemCap int) (*OffHeapStrView16Slice, error) {
	if elemCap < 0 {
		return nil, ErrBounds
	}
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	s := &OffHeapStrView16Slice{alloc: alloc}
	if elemCap == 0 {
		return s, nil
	}
	data, lb, isOffHeap, err := allocOffHeapTyped(alloc, elemCap, 16, 16, carveOffHeapStrView16)
	if err != nil {
		return nil, err
	}
	s.data = data
	s.offHeap.Store(isOffHeap)
	if lb != nil {
		s.leaseBox.Store(lb)
		s.cleanup = runtime.AddCleanup(s, releaseOffHeapLeaseBox, lb)
	}
	return s, nil
}

// Data returns the live subslice of length Len() and capacity Cap().
func (s *OffHeapStrView16Slice) Data() []StringView16 {
	if s == nil {
		return nil
	}
	return s.data[:s.len]
}

// Len returns the logical element count.
func (s *OffHeapStrView16Slice) Len() int {
	if s == nil {
		return 0
	}
	return s.len
}

// Cap returns the allocated element capacity.
func (s *OffHeapStrView16Slice) Cap() int {
	if s == nil {
		return 0
	}
	return len(s.data)
}

// IsOffHeap reports whether the backing storage lives outside the Go heap.
func (s *OffHeapStrView16Slice) IsOffHeap() bool {
	return s != nil && s.offHeap.Load()
}

// SetLen sets the logical length to n (requiring 0 <= n <= Cap()).
func (s *OffHeapStrView16Slice) SetLen(n int) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if n < 0 || n > len(s.data) {
		return ErrBounds
	}
	s.len = n
	return nil
}

// Append appends v, growing off-heap capacity if needed.
func (s *OffHeapStrView16Slice) Append(v StringView16) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if s.len == len(s.data) {
		if err := s.Grow(1); err != nil {
			return err
		}
	}
	s.data[s.len] = v
	s.len++
	return nil
}

// AppendSlice appends all elements of vals, growing off-heap capacity if needed.
func (s *OffHeapStrView16Slice) AppendSlice(vals []StringView16) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	if len(vals) == 0 {
		return nil
	}
	if len(vals) > len(s.data)-s.len {
		if err := s.Grow(len(vals)); err != nil {
			return err
		}
	}
	copy(s.data[s.len:], vals)
	s.len += len(vals)
	return nil
}

// Grow guarantees space for at least n additional elements beyond Len().
func (s *OffHeapStrView16Slice) Grow(n int) error {
	if s == nil || s.released.Load() {
		return vibemem.ErrClosed
	}
	return growOffHeapTyped(s, s.alloc, &s.leaseBox, &s.cleanup, &s.offHeap, &s.data, s.len, 16, 16, n, carveOffHeapStrView16)
}

// Reset sets Len() to 0 while retaining the allocated off-heap capacity.
func (s *OffHeapStrView16Slice) Reset() {
	if s == nil {
		return
	}
	s.len = 0
}

// Release releases the backing vibemem.Lease and stops the cleanup hook.
// Idempotent and safe under concurrent calls.
func (s *OffHeapStrView16Slice) Release() {
	if s == nil || !s.released.CompareAndSwap(false, true) {
		return
	}
	s.cleanup.Stop()
	s.data = nil
	s.len = 0
	s.offHeap.Store(false)
	releaseOffHeapLeaseBox(s.leaseBox.Swap(nil))
}

// NewOffHeapStrView16Pool returns a memlife.Pool backed by off-heap
// OffHeapStrView16Slice instances (zero raw sync.Pool).
func NewOffHeapStrView16Pool(alloc *vibemem.Allocator, elemCap int) *memlife.Pool[OffHeapStrView16Slice] {
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	p := memlife.NewPool(
		func() *OffHeapStrView16Slice {
			s, err := NewOffHeapStrView16Slice(alloc, elemCap)
			if err != nil {
				return nil
			}
			return s
		},
		func(s *OffHeapStrView16Slice) bool {
			if s == nil || s.released.Load() || !shouldReusePooledCap(s.Cap(), elemCap) {
				return false
			}
			s.Reset()
			return true
		},
	)
	return &p
}

// OffHeapHashTable holds power-of-2 GC-invisible hash-group arrays carved from
// a single vibemem.Allocator lease (with pure-Go heap fallback when off-heap
// carving is unavailable).
type OffHeapHashTable struct {
	Keys      []int64
	Keys2     []int64
	Sums      []int64
	Counts    []uint64
	Mins      []int64
	Maxs      []int64
	Touched   []uint32
	AggVals   [MaxAggs][]int64
	AggCounts [MaxAggs][]uint64

	capPow2  int
	maxAggs  int
	leaseBox atomic.Pointer[offHeapLeaseBox]
	cleanup  runtime.Cleanup
	released atomic.Bool
	offHeap  atomic.Bool
}

// NewOffHeapHashTable allocates a power-of-2 off-heap hash table sized for at
// least maxGroups slots and up to maxAggs (clamped to [0, MaxAggs]) per-group
// aggregate slots. When alloc is nil, DefaultOffHeapAllocator() is used.
func NewOffHeapHashTable(alloc *vibemem.Allocator, maxGroups, maxAggs int) (*OffHeapHashTable, error) {
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	if maxGroups <= 0 {
		maxGroups = 1
	}
	capPow2 := nextPow2Int(maxGroups)
	maxAggs = clampMaxAggs(maxAggs)
	total, ok := offHeapHashTableBytes(capPow2, maxAggs)
	if !ok {
		return nil, ErrBounds
	}
	lease, err := alloc.Acquire(total)
	if err != nil {
		return nil, err
	}
	buf := lease.Bytes()
	clear(buf[:total])
	keys, keys2, sums, counts, mins, maxs, touched, aggVals, aggCounts, carved :=
		carveOffHeapHashTable(buf[:total], capPow2, maxAggs)
	if !carved {
		lease.Release()
		t := &OffHeapHashTable{
			Keys:    make([]int64, capPow2),
			Keys2:   make([]int64, capPow2),
			Sums:    make([]int64, capPow2),
			Counts:  make([]uint64, capPow2),
			Mins:    make([]int64, capPow2),
			Maxs:    make([]int64, capPow2),
			Touched: make([]uint32, capPow2),
			capPow2: capPow2,
			maxAggs: maxAggs,
		}
		for i := range maxAggs {
			t.AggVals[i] = make([]int64, capPow2)
			t.AggCounts[i] = make([]uint64, capPow2)
		}
		return t, nil
	}
	lb := &offHeapLeaseBox{lease: lease}
	t := &OffHeapHashTable{
		Keys:      keys,
		Keys2:     keys2,
		Sums:      sums,
		Counts:    counts,
		Mins:      mins,
		Maxs:      maxs,
		Touched:   touched,
		AggVals:   aggVals,
		AggCounts: aggCounts,
		capPow2:   capPow2,
		maxAggs:   maxAggs,
	}
	t.offHeap.Store(true)
	t.leaseBox.Store(lb)
	t.cleanup = runtime.AddCleanup(t, releaseOffHeapLeaseBox, lb)
	return t, nil
}

// Cap returns the power-of-2 slot capacity (0 if nil or released).
func (t *OffHeapHashTable) Cap() int {
	if t == nil {
		return 0
	}
	return t.capPow2
}

// MaxAggs returns the number of allocated per-group aggregate slots.
func (t *OffHeapHashTable) MaxAggs() int {
	if t == nil {
		return 0
	}
	return t.maxAggs
}

// IsOffHeap reports whether the backing storage lives outside the Go heap.
func (t *OffHeapHashTable) IsOffHeap() bool {
	return t != nil && t.offHeap.Load()
}

// ClearAll clears every slot count in Counts and AggCounts with zero allocations.
func (t *OffHeapHashTable) ClearAll() {
	if t == nil || t.released.Load() {
		return
	}
	if len(t.Counts) > 0 {
		clear(t.Counts)
	}
	for i := range t.maxAggs {
		if len(t.AggCounts[i]) > 0 {
			clear(t.AggCounts[i])
		}
	}
}

// ClearTouched resets occupancy in O(groups) for the first n slot indices
// recorded in Touched. When n exceeds len(Touched) or covers at least half the
// table, it falls back to ClearAll.
func (t *OffHeapHashTable) ClearTouched(n uint64) {
	if t == nil || t.released.Load() || len(t.Counts) == 0 || n == 0 {
		return
	}
	if n > uint64(len(t.Touched)) || n*2 >= uint64(len(t.Counts)) {
		t.ClearAll()
		return
	}
	for _, slot := range t.Touched[:n] {
		if uint64(slot) < uint64(len(t.Counts)) {
			t.Counts[slot] = 0
		}
		for i := range t.maxAggs {
			if uint64(slot) < uint64(len(t.AggCounts[i])) {
				t.AggCounts[i][slot] = 0
			}
		}
	}
}

// Reset clears all hash-table occupancy counts for reuse.
func (t *OffHeapHashTable) Reset() {
	t.ClearAll()
}

// Release releases the backing vibemem.Lease and stops the cleanup hook.
// Idempotent and safe under concurrent calls.
func (t *OffHeapHashTable) Release() {
	if t == nil || !t.released.CompareAndSwap(false, true) {
		return
	}
	t.cleanup.Stop()
	t.Keys = nil
	t.Keys2 = nil
	t.Sums = nil
	t.Counts = nil
	t.Mins = nil
	t.Maxs = nil
	t.Touched = nil
	t.AggVals = [MaxAggs][]int64{}
	t.AggCounts = [MaxAggs][]uint64{}
	t.capPow2 = 0
	t.maxAggs = 0
	t.offHeap.Store(false)
	releaseOffHeapLeaseBox(t.leaseBox.Swap(nil))
}

// NewOffHeapHashTablePool returns a memlife.Pool backed by off-heap
// OffHeapHashTable instances (zero raw sync.Pool).
func NewOffHeapHashTablePool(alloc *vibemem.Allocator, maxGroups, maxAggs int) *memlife.Pool[OffHeapHashTable] {
	if alloc == nil {
		alloc = DefaultOffHeapAllocator()
	}
	p := memlife.NewPool(
		func() *OffHeapHashTable {
			t, err := NewOffHeapHashTable(alloc, maxGroups, maxAggs)
			if err != nil {
				return nil
			}
			return t
		},
		func(t *OffHeapHashTable) bool {
			if t == nil || t.released.Load() {
				return false
			}
			t.ClearAll()
			return true
		},
	)
	return &p
}
