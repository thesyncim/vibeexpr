package exprjit

import (
	"fmt"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/thesyncim/vibemem"
)

func checkPtrAlignment(t *testing.T, ptrStr string, align uint64) {
	t.Helper()
	hex := strings.TrimPrefix(ptrStr, "0x")
	addr, err := strconv.ParseUint(hex, 16, 64)
	if err != nil {
		t.Fatalf("parse pointer %q: %v", ptrStr, err)
	}
	if addr&(align-1) != 0 {
		t.Fatalf("pointer %s is not %d-byte aligned", ptrStr, align)
	}
}

func waitForVibememZero(t *testing.T, alloc *vibemem.Allocator) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for (alloc.Stats().LiveObjects != 0 || alloc.Stats().LiveBytes != 0) && time.Now().Before(deadline) {
		runtime.GC()
		runtime.Gosched()
		time.Sleep(10 * time.Millisecond)
	}
	st := alloc.Stats()
	if st.LiveObjects != 0 || st.LiveBytes != 0 {
		t.Fatalf("expected vibemem LiveObjects=0 LiveBytes=0 after GC cleanup, got %+v", st)
	}
}

func TestOffHeapInt64SliceLifecycle(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		if err := alloc.Close(); err != nil {
			t.Fatalf("vibemem Close: %v", err)
		}
	}()

	s, err := NewOffHeapInt64Slice(alloc, 16)
	if err != nil {
		t.Fatalf("NewOffHeapInt64Slice: %v", err)
	}
	if s.Len() != 0 || s.Cap() != 16 {
		t.Fatalf("unexpected len/cap: got (%d,%d), want (0,16)", s.Len(), s.Cap())
	}
	if err := s.SetLen(4); err != nil {
		t.Fatalf("SetLen: %v", err)
	}
	for i := range 4 {
		s.Data()[i] = int64(i * 10)
	}
	checkPtrAlignment(t, fmt.Sprintf("%p", &s.Data()[0]), 8)
	if s.IsOffHeap() && alloc.Stats().LiveObjects != 1 {
		t.Fatalf("expected 1 live object, got %+v", alloc.Stats())
	}

	// Grow preserves existing elements and replaces the lease without leaking.
	if err := s.Grow(64); err != nil {
		t.Fatalf("Grow: %v", err)
	}
	if s.Cap() < 68 || s.Len() != 4 {
		t.Fatalf("after Grow unexpected len/cap: (%d,%d)", s.Len(), s.Cap())
	}
	if s.IsOffHeap() && alloc.Stats().LiveObjects != 1 {
		t.Fatalf("Grow leaked a lease: %+v", alloc.Stats())
	}
	for i := range 4 {
		if got := s.Data()[i]; got != int64(i*10) {
			t.Fatalf("Data[%d] after Grow = %d, want %d", i, got, i*10)
		}
	}
	if err := s.Grow(-1); err != ErrBounds {
		t.Fatalf("Grow(-1) = %v, want ErrBounds", err)
	}

	// Reset + Append + SetLen are 0 allocs/op within capacity.
	s.Reset()
	if s.Len() != 0 {
		t.Fatalf("Reset left Len=%d", s.Len())
	}
	if allocs := testing.AllocsPerRun(50, func() {
		s.Reset()
		for i := range 32 {
			if err := s.Append(int64(i)); err != nil {
				t.Fatal(err)
			}
		}
	}); allocs != 0 {
		t.Fatalf("OffHeapInt64Slice Reset+Append allocated %v times", allocs)
	}

	// Concurrent double-Release is idempotent and race-free.
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			s.Release()
			s.Release()
		}()
	}
	wg.Wait()
	if err := s.Grow(4); err != vibemem.ErrClosed {
		t.Fatalf("Grow after Release = %v, want ErrClosed", err)
	}
	if st := alloc.Stats(); st.LiveObjects != 0 || st.LiveBytes != 0 {
		t.Fatalf("expected zero live stats after Release, got %+v", st)
	}

	// Zero-cap slice grows seamlessly and handles negative cap.
	if _, err := NewOffHeapInt64Slice(alloc, -1); err != ErrBounds {
		t.Fatalf("negative cap = %v, want ErrBounds", err)
	}
	z, err := NewOffHeapInt64Slice(alloc, 0)
	if err != nil {
		t.Fatalf("zero-cap NewOffHeapInt64Slice: %v", err)
	}
	if err := z.AppendSlice([]int64{7, 8, 9}); err != nil {
		t.Fatalf("AppendSlice on zero-cap: %v", err)
	}
	if z.Len() != 3 || z.Data()[0] != 7 || z.Data()[2] != 9 {
		t.Fatalf("unexpected data after AppendSlice: %v", z.Data())
	}
	z.Release()
	if st := alloc.Stats(); st.LiveObjects != 0 || st.LiveBytes != 0 {
		t.Fatalf("expected zero live stats after zero-cap Release, got %+v", st)
	}
}

func TestOffHeapFloat64AndUint64Slices(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		if err := alloc.Close(); err != nil {
			t.Fatalf("vibemem Close: %v", err)
		}
	}()

	fs, err := NewOffHeapFloat64Slice(alloc, 8)
	if err != nil {
		t.Fatalf("NewOffHeapFloat64Slice: %v", err)
	}
	for i := range 20 {
		if err := fs.Append(float64(i) * 0.5); err != nil {
			t.Fatalf("fs.Append: %v", err)
		}
	}
	checkPtrAlignment(t, fmt.Sprintf("%p", &fs.Data()[0]), 8)
	for i := range 20 {
		if fs.Data()[i] != float64(i)*0.5 {
			t.Fatalf("fs.Data[%d] = %v, want %v", i, fs.Data()[i], float64(i)*0.5)
		}
	}
	fs.Reset()
	if allocs := testing.AllocsPerRun(50, func() {
		fs.Reset()
		if err := fs.Append(1.25); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("OffHeapFloat64Slice Reset+Append allocated %v times", allocs)
	}
	fs.Release()
	fs.Release()

	us, err := NewOffHeapUint64Slice(alloc, 8)
	if err != nil {
		t.Fatalf("NewOffHeapUint64Slice: %v", err)
	}
	for i := range 20 {
		if err := us.Append(uint64(1) << uint(i)); err != nil {
			t.Fatalf("us.Append: %v", err)
		}
	}
	checkPtrAlignment(t, fmt.Sprintf("%p", &us.Data()[0]), 8)
	for i := range 20 {
		if us.Data()[i] != uint64(1)<<uint(i) {
			t.Fatalf("us.Data[%d] = %d, want %d", i, us.Data()[i], uint64(1)<<uint(i))
		}
	}
	us.Reset()
	if allocs := testing.AllocsPerRun(50, func() {
		us.Reset()
		if err := us.Append(0xdeadbeef); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("OffHeapUint64Slice Reset+Append allocated %v times", allocs)
	}
	us.Release()
	us.Release()

	if st := alloc.Stats(); st.LiveObjects != 0 || st.LiveBytes != 0 {
		t.Fatalf("expected zero live stats, got %+v", st)
	}
}

func TestOffHeapInt128AndStrView16Alignment(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		if err := alloc.Close(); err != nil {
			t.Fatalf("vibemem Close: %v", err)
		}
	}()

	// Allocate odd-sized noise buffer first to stress alignment padding.
	noise, err := alloc.Acquire(3)
	if err != nil {
		t.Fatalf("noise Acquire: %v", err)
	}
	defer noise.Release()

	i128, err := NewOffHeapInt128Slice(alloc, 16)
	if err != nil {
		t.Fatalf("NewOffHeapInt128Slice: %v", err)
	}
	for i := range 32 {
		if err := i128.Append(Int128FromI64(int64(i) - 10)); err != nil {
			t.Fatalf("i128.Append: %v", err)
		}
	}
	checkPtrAlignment(t, fmt.Sprintf("%p", &i128.Data()[0]), 16)
	for i := range 32 {
		want := Int128FromI64(int64(i) - 10)
		if i128.Data()[i] != want {
			t.Fatalf("i128[%d] = %+v, want %+v", i, i128.Data()[i], want)
		}
	}
	i128.Release()
	i128.Release()

	var arena StringArena
	sv, err := NewOffHeapStrView16Slice(alloc, 16)
	if err != nil {
		t.Fatalf("NewOffHeapStrView16Slice: %v", err)
	}
	words := []string{"alpha", "beta-longer-than-twelve", "gamma", "delta-1234567890"}
	for i := range 32 {
		if err := sv.Append(arena.AppendString(words[i%len(words)])); err != nil {
			t.Fatalf("sv.Append: %v", err)
		}
	}
	checkPtrAlignment(t, fmt.Sprintf("%p", &sv.Data()[0]), 16)
	for i := range 32 {
		b, ok := ViewBytes(sv.Data()[i], arena.Bytes())
		if !ok || string(b) != words[i%len(words)] {
			t.Fatalf("sv[%d] = (%q,%v), want %q", i, string(b), ok, words[i%len(words)])
		}
	}
	sv.Release()
	sv.Release()

	noise.Release()
	if st := alloc.Stats(); st.LiveObjects != 0 || st.LiveBytes != 0 {
		t.Fatalf("expected zero live stats, got %+v", st)
	}
}

func TestOffHeapHashTable(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		if err := alloc.Close(); err != nil {
			t.Fatalf("vibemem Close: %v", err)
		}
	}()

	ht, err := NewOffHeapHashTable(alloc, 100, 3)
	if err != nil {
		t.Fatalf("NewOffHeapHashTable: %v", err)
	}
	if ht.Cap() != 128 || ht.MaxAggs() != 3 {
		t.Fatalf("unexpected cap/maxAggs: (%d,%d), want (128,3)", ht.Cap(), ht.MaxAggs())
	}
	if len(ht.Keys) != 128 || len(ht.Keys2) != 128 || len(ht.Sums) != 128 ||
		len(ht.Counts) != 128 || len(ht.Mins) != 128 || len(ht.Maxs) != 128 ||
		len(ht.Touched) != 128 {
		t.Fatalf("unexpected table slice lengths")
	}
	for i := range 3 {
		if len(ht.AggVals[i]) != 128 || len(ht.AggCounts[i]) != 128 {
			t.Fatalf("unexpected Agg[%d] lengths", i)
		}
	}
	for i := 3; i < MaxAggs; i++ {
		if ht.AggVals[i] != nil || ht.AggCounts[i] != nil {
			t.Fatalf("expected unused Agg[%d] to be nil", i)
		}
	}

	// Sparse ClearTouched resets only touched slots.
	touchedSlots := []uint32{3, 19, 77}
	for i, slot := range touchedSlots {
		ht.Touched[i] = slot
		ht.Keys[slot] = int64(slot + 1)
		ht.Keys2[slot] = int64(slot * 2)
		ht.Sums[slot] = int64(slot * 10)
		ht.Counts[slot] = uint64(i + 1)
		ht.Mins[slot] = -int64(slot)
		ht.Maxs[slot] = int64(slot)
		for a := range 3 {
			ht.AggVals[a][slot] = int64(a + 1)
			ht.AggCounts[a][slot] = uint64(a + 10)
		}
	}
	// Mark an untouched sentinel slot; sparse ClearTouched must leave it alone.
	ht.Counts[5] = 99
	ht.AggCounts[2][5] = 88
	ht.ClearTouched(uint64(len(touchedSlots)))
	for _, slot := range touchedSlots {
		if ht.Counts[slot] != 0 {
			t.Fatalf("slot %d Counts = %d, want 0", slot, ht.Counts[slot])
		}
		for a := range 3 {
			if ht.AggCounts[a][slot] != 0 {
				t.Fatalf("slot %d AggCounts[%d] = %d, want 0", slot, a, ht.AggCounts[a][slot])
			}
		}
	}
	if ht.Counts[5] != 99 || ht.AggCounts[2][5] != 88 {
		t.Fatalf("sparse ClearTouched modified untouched sentinel slot")
	}

	// Dense/overflow ClearTouched falls back to ClearAll.
	ht.ClearTouched(64)
	if ht.Counts[5] != 0 || ht.AggCounts[2][5] != 0 {
		t.Fatalf("dense ClearTouched did not clear sentinel slot")
	}

	// Zero-alloc sparse ClearTouched.
	if allocs := testing.AllocsPerRun(50, func() {
		ht.Touched[0] = 7
		ht.Counts[7] = 1
		ht.AggCounts[0][7] = 1
		ht.ClearTouched(1)
	}); allocs != 0 {
		t.Fatalf("ClearTouched allocated %v times", allocs)
	}

	// Concurrent double-Release is idempotent and race-free.
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ht.Release()
			ht.Release()
		}()
	}
	wg.Wait()
	if st := alloc.Stats(); st.LiveObjects != 0 || st.LiveBytes != 0 {
		t.Fatalf("expected zero live stats after Release, got %+v", st)
	}
}

func TestOffHeapColumnsCleanupAndPools(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		if err := alloc.Close(); err != nil {
			t.Fatalf("vibemem Close: %v", err)
		}
	}()

	// Allocate all types without calling Release; GC AddCleanup must reclaim them.
	func() {
		i64, err := NewOffHeapInt64Slice(alloc, 16)
		if err != nil {
			t.Fatal(err)
		}
		f64, err := NewOffHeapFloat64Slice(alloc, 16)
		if err != nil {
			t.Fatal(err)
		}
		u64, err := NewOffHeapUint64Slice(alloc, 16)
		if err != nil {
			t.Fatal(err)
		}
		i128, err := NewOffHeapInt128Slice(alloc, 16)
		if err != nil {
			t.Fatal(err)
		}
		sv16, err := NewOffHeapStrView16Slice(alloc, 16)
		if err != nil {
			t.Fatal(err)
		}
		ht, err := NewOffHeapHashTable(alloc, 32, 2)
		if err != nil {
			t.Fatal(err)
		}
		if i64.IsOffHeap() && alloc.Stats().LiveObjects != 6 {
			t.Fatalf("expected 6 live objects, got %+v", alloc.Stats())
		}
		_ = f64
		_ = u64
		_ = i128
		_ = sv16
		_ = ht
	}()
	waitForVibememZero(t, alloc)

	// Exercise all memlife.Pool constructors, warm reuse, oversized drop, and GC eviction.
	pI64 := NewOffHeapInt64Pool(alloc, 16)
	pF64 := NewOffHeapFloat64Pool(alloc, 16)
	pU64 := NewOffHeapUint64Pool(alloc, 16)
	pI128 := NewOffHeapInt128Pool(alloc, 16)
	pSV16 := NewOffHeapStrView16Pool(alloc, 16)
	pHT := NewOffHeapHashTablePool(alloc, 32, 2)

	s1 := pI64.Get()
	if s1 == nil || s1.Cap() != 16 {
		t.Fatalf("pI64.Get unexpected: %v", s1)
	}
	if err := s1.Append(42); err != nil {
		t.Fatal(err)
	}
	pI64.Put(s1)
	if !raceEnabled {
		if allocs := testing.AllocsPerRun(50, func() {
			s := pI64.Get()
			if s == nil {
				t.Fatal("nil from pI64.Get")
			}
			pI64.Put(s)
		}); allocs != 0 {
			t.Fatalf("warm pI64 Get/Put allocated %v times", allocs)
		}
	}

	// Put oversized slice; pool reset drops it so GC reclaims it.
	big := pI64.Get()
	if err := big.Grow(16 * 10); err != nil {
		t.Fatal(err)
	}
	pI64.Put(big)
	big = nil

	// Put released slice; pool reset rejects it.
	rel := pI64.Get()
	rel.Release()
	pI64.Put(rel)
	rel = nil

	pF64.Put(pF64.Get())
	pU64.Put(pU64.Get())
	pI128.Put(pI128.Get())
	pSV16.Put(pSV16.Get())
	pHT.Put(pHT.Get())

	waitForVibememZero(t, alloc)
}
