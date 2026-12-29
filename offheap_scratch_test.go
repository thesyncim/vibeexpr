package exprjit

import (
	"bytes"
	"fmt"
	"runtime"
	"sync"
	"testing"
	"time"

	"github.com/thesyncim/vibemem"
)

func TestOffHeapPipelineScratchWithVibeMem(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		if err := alloc.Close(); err != nil {
			t.Fatalf("vibemem Close: %v", err)
		}
	}()

	sc, err := NewOffHeapPipelineScratch(alloc, 1024, 16)
	if err != nil {
		t.Fatalf("NewOffHeapPipelineScratch: %v", err)
	}
	defer func() {
		if err := sc.Close(); err != nil {
			t.Fatalf("sc.Close: %v", err)
		}
	}()

	const rows = 512
	k1 := make([]int64, rows)
	v1 := make([]int64, rows)
	var want int64
	for r := range rows {
		k1[r] = int64(r % 17)
		v1[r] = int64(r + 1)
		want += v1[r]
	}

	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()

	cp, err := CompilePipeline(cache, PipelineSpec{
		NumCols:    2,
		Nodes:      []Node{ColRef(0), ColRef(1)},
		FilterNode: -1,
		ValueNode:  1,
		GroupCol:   0,
		MaxGroups:  64,
		Sink:       PipelineSinkHashGroupMinMaxSumCount,
	})
	if err != nil {
		t.Fatalf("CompilePipeline: %v", err)
	}
	defer cp.Release()

	var cols PipelineCols
	cols.RowCount = rows
	cols.Cols[0] = k1
	cols.Cols[1] = v1
	cols.ColNoNullMask = 0x3

	res, err := cp.ExecInto(sc, &cols, nil, nil)
	if err != nil {
		t.Fatalf("ExecInto off-heap: %v", err)
	}
	if res.HashGroups != 17 || res.HashOverflow {
		t.Fatalf("unexpected groups=%d overflow=%t", res.HashGroups, res.HashOverflow)
	}
	var gotSum int64
	for i := range sc.HashKeys {
		if sc.HashCounts[i] > 0 {
			gotSum += sc.HashSums[i]
		}
	}
	if gotSum != want {
		t.Fatalf("sum mismatch: got=%d want=%d", gotSum, want)
	}
	if allocs := testing.AllocsPerRun(20, func() {
		if _, err := cp.ExecInto(sc, &cols, nil, nil); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("off-heap ExecInto allocated %v times", allocs)
	}

	// Idempotent double-close.
	if err := sc.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := sc.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

func TestCompileBatchSlabAndAddCleanup(t *testing.T) {
	before := ExecMemoryStats()
	cache := NewCodeCache(0)

	progs := make([]*Program, 12)
	for i := range progs {
		progs[i] = &Program{
			NumCols:    1,
			Nodes:      []Node{ColRef(0), ConstI64(int64(i * 10)), Binary(OpGt, 0, 1)},
			FilterNode: 2,
			ValueNode:  0,
			Sink:       SinkSumI64,
		}
	}
	cps, err := cache.CompileBatch(progs...)
	if err != nil {
		t.Fatalf("CompileBatch: %v", err)
	}
	afterBatch := ExecMemoryStats()
	// All 12 kernels pack into 1 slab instead of 12 separate OS pages!
	if got := afterBatch.TotalAllocs - before.TotalAllocs; got > 2 {
		t.Fatalf("expected CompileBatch to pack 12 programs into <=2 W^X slabs, got %d mmaps", got)
	}

	const rows = 128
	c0 := make([]int64, rows)
	for r := range rows {
		c0[r] = int64(r)
	}
	var in EvalInput
	in.RowCount = rows
	in.Cols[0] = c0
	in.ColNoNullMask = 0x1
	for i, cp := range cps {
		var r1, r2 EvalResult
		if err := EvalInterpreted(progs[i], &in, &r1); err != nil {
			t.Fatal(err)
		}
		if err := cp.Eval(&in, &r2); err != nil {
			t.Fatal(err)
		}
		if r1 != r2 {
			t.Fatalf("batch[%d] mismatch: got=%+v want=%+v", i, r2, r1)
		}
		cp.Release()
	}
	if err := cache.Close(); err != nil {
		t.Fatal(err)
	}
	afterClose := ExecMemoryStats()
	if afterClose.LiveAllocs != before.LiveAllocs || afterClose.LiveBytes != before.LiveBytes {
		t.Fatalf("W^X slab leak after Close: before=%+v after=%+v", before, afterClose)
	}
}

func TestOffHeapDefaultAllocator(t *testing.T) {
	a1 := DefaultOffHeapAllocator()
	a2 := DefaultOffHeapAllocator()
	if a1 == nil || a2 == nil {
		t.Fatal("DefaultOffHeapAllocator returned nil")
	}
	if a1 != a2 {
		t.Fatal("DefaultOffHeapAllocator did not return singleton")
	}
}

func TestOffHeapScratchPool(t *testing.T) {
	pool := NewOffHeapScratchPool(nil, 256, 16)
	pool.Put(nil)
	pool.Put(NewPipelineScratch(64, 0)) // non-offHeap Put must be a no-op

	const rows = 512
	k1 := make([]int64, rows)
	v1 := make([]int64, rows)
	var want int64
	for r := range rows {
		k1[r] = int64(r % 19)
		v1[r] = int64(r + 3)
		want += v1[r]
	}

	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()

	cp, err := CompilePipeline(cache, PipelineSpec{
		NumCols:    2,
		Nodes:      []Node{ColRef(0), ColRef(1)},
		FilterNode: -1,
		ValueNode:  1,
		GroupCol:   0,
		MaxGroups:  64,
		Sink:       PipelineSinkHashGroupMinMaxSumCount,
	})
	if err != nil {
		t.Fatalf("CompilePipeline: %v", err)
	}
	defer cp.Release()

	var cols PipelineCols
	cols.RowCount = rows
	cols.Cols[0] = k1
	cols.Cols[1] = v1
	cols.ColNoNullMask = 0x3

	sc, err := pool.Get()
	if err != nil {
		t.Fatalf("pool.Get: %v", err)
	}
	isOffHeap := sc.offHeap
	res, err := cp.ExecInto(sc, &cols, nil, nil)
	if err != nil {
		t.Fatalf("ExecInto: %v", err)
	}
	if res.HashGroups != 19 || res.HashOverflow {
		t.Fatalf("unexpected groups=%d overflow=%t", res.HashGroups, res.HashOverflow)
	}
	var gotSum int64
	for i := range sc.HashKeys {
		if sc.HashCounts[i] > 0 {
			gotSum += sc.HashSums[i]
		}
	}
	if gotSum != want {
		t.Fatalf("sum mismatch: got=%d want=%d", gotSum, want)
	}
	pool.Put(sc)

	if isOffHeap && !raceEnabled {
		if allocs := testing.AllocsPerRun(50, func() {
			s, err := pool.Get()
			if err != nil {
				t.Fatal(err)
			}
			if _, err := cp.ExecInto(s, &cols, nil, nil); err != nil {
				t.Fatal(err)
			}
			pool.Put(s)
		}); allocs != 0 {
			t.Fatalf("warm OffHeapScratchPool Get+ExecInto+Put allocated %v times", allocs)
		}
	}

	// Explicit Close + idempotent double Close + safe Put of closed scratch.
	sc2, err := pool.Get()
	if err != nil {
		t.Fatalf("pool.Get after warm loop: %v", err)
	}
	if err := sc2.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := sc2.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	pool.Put(sc2)

	// MultiAgg pool clamps maxAggs to [0, MaxAggs].
	maPool := NewOffHeapMultiAggScratchPool(nil, 128, MaxAggs+5, 8)
	if maPool.maxAggs != MaxAggs {
		t.Fatalf("expected maxAggs clamped to %d, got %d", MaxAggs, maPool.maxAggs)
	}
	negPool := NewOffHeapMultiAggScratchPool(nil, 128, -3, 0)
	if negPool.maxAggs != 0 {
		t.Fatalf("expected negative maxAggs clamped to 0, got %d", negPool.maxAggs)
	}
	masc, err := maPool.Get()
	if err != nil {
		t.Fatalf("maPool.Get: %v", err)
	}
	for i := range MaxAggs {
		if len(masc.HashAggVals[i]) != 128 || len(masc.HashAggCounts[i]) != 128 {
			t.Fatalf("HashAgg[%d] len=(%d,%d), want (128,128)", i, len(masc.HashAggVals[i]), len(masc.HashAggCounts[i]))
		}
	}
	maPool.Put(masc)

	// Concurrent stress under -race.
	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 100 {
				s, err := pool.Get()
				if err != nil {
					errCh <- err
					return
				}
				r, err := cp.ExecInto(s, &cols, nil, nil)
				if err != nil {
					pool.Put(s)
					errCh <- err
					return
				}
				if r.HashGroups != 19 || r.HashOverflow {
					pool.Put(s)
					errCh <- fmt.Errorf("unexpected groups=%d overflow=%t", r.HashGroups, r.HashOverflow)
					return
				}
				var sum int64
				for i := range s.HashKeys {
					if s.HashCounts[i] > 0 {
						sum += s.HashSums[i]
					}
				}
				pool.Put(s)
				if sum != want {
					errCh <- fmt.Errorf("concurrent sum mismatch: got=%d want=%d", sum, want)
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
}

func TestOffHeapScratchPoolGCEvictionCleanup(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		if err := alloc.Close(); err != nil {
			t.Fatalf("vibemem Close: %v", err)
		}
	}()

	pool := NewOffHeapScratchPool(alloc, 256, 8)
	sc, err := pool.Get()
	if err != nil {
		t.Fatalf("pool.Get: %v", err)
	}
	if !sc.offHeap {
		t.Skip("off-heap carving unavailable on this build target")
	}
	if got := alloc.Stats().LiveObjects; got != 1 {
		t.Fatalf("expected 1 live vibemem object, got %d", got)
	}
	pool.Put(sc)
	sc = nil

	deadline := time.Now().Add(5 * time.Second)
	for alloc.Stats().LiveObjects != 0 && time.Now().Before(deadline) {
		runtime.GC()
		runtime.Gosched()
		time.Sleep(10 * time.Millisecond)
	}
	if st := alloc.Stats(); st.LiveObjects != 0 {
		t.Fatalf("expected vibemem LiveObjects == 0 after GC eviction, got %+v", st)
	}
}

func TestOffHeapInt128HashScratch(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		if err := alloc.Close(); err != nil {
			t.Fatalf("vibemem Close: %v", err)
		}
	}()

	hs, err := NewOffHeapInt128HashScratch(alloc, 128)
	if err != nil {
		t.Fatalf("NewOffHeapInt128HashScratch: %v", err)
	}
	defer func() { _ = hs.Close() }()

	const rows = 256
	col := make([]Int128, rows)
	for r := range rows {
		col[r] = Int128FromI64(int64(r%13) - 3)
	}

	q := Int128Query{Op: Int128OpGt, Sink: SinkHashGroupSum}
	cp, err := CompileInt128(q)
	if err != nil {
		t.Fatalf("CompileInt128: %v", err)
	}
	defer cp.Release()

	wantIn := Int128Input{
		RowCount:   rows,
		Col:        col,
		ColNoNull:  true,
		ParamA:     Int128FromI64(-1),
		HashKeys:   make([]Int128, len(hs.Keys)),
		HashSums:   make([]Int128, len(hs.Sums)),
		HashCounts: make([]uint64, len(hs.Counts)),
	}
	var wantRes Int128Result
	if err := EvalInt128Fallback(q, &wantIn, &wantRes); err != nil {
		t.Fatalf("EvalInt128Fallback: %v", err)
	}

	in := Int128Input{
		RowCount:   rows,
		Col:        col,
		ColNoNull:  true,
		ParamA:     Int128FromI64(-1),
		HashKeys:   hs.Keys,
		HashSums:   hs.Sums,
		HashCounts: hs.Counts,
	}
	var res Int128Result
	if err := cp.Eval(&in, &res); err != nil {
		t.Fatalf("cp.Eval: %v", err)
	}
	if res.HashGroups != wantRes.HashGroups || res.Count != wantRes.Count || res.HashOverflow != wantRes.HashOverflow {
		t.Fatalf("result mismatch: got=%+v want=%+v", res, wantRes)
	}
	for i := range hs.Counts {
		if hs.Counts[i] != wantIn.HashCounts[i] {
			t.Fatalf("slot %d count mismatch: got=%d want=%d", i, hs.Counts[i], wantIn.HashCounts[i])
		}
		if hs.Counts[i] > 0 && (hs.Keys[i] != wantIn.HashKeys[i] || hs.Sums[i] != wantIn.HashSums[i]) {
			t.Fatalf("slot %d value mismatch: got=(%v,%v) want=(%v,%v)", i, hs.Keys[i], hs.Sums[i], wantIn.HashKeys[i], wantIn.HashSums[i])
		}
	}

	hs.Clear()
	res = Int128Result{}
	if err := cp.Eval(&in, &res); err != nil {
		t.Fatalf("cp.Eval after Clear: %v", err)
	}
	if res.HashGroups != wantRes.HashGroups || res.Count != wantRes.Count {
		t.Fatalf("after Clear mismatch: got=%+v want=%+v", res, wantRes)
	}

	if allocs := testing.AllocsPerRun(50, func() {
		hs.Clear()
		var r Int128Result
		if err := cp.Eval(&in, &r); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("OffHeapInt128HashScratch Eval allocated %v times", allocs)
	}

	if err := hs.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := hs.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if st := alloc.Stats(); st.LiveObjects != 0 {
		t.Fatalf("expected LiveObjects == 0 after Close, got %+v", st)
	}
}

func TestOffHeapStrView16HashScratch(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		if err := alloc.Close(); err != nil {
			t.Fatalf("vibemem Close: %v", err)
		}
	}()

	hs, err := NewOffHeapStrView16HashScratch(alloc, 128)
	if err != nil {
		t.Fatalf("NewOffHeapStrView16HashScratch: %v", err)
	}
	defer func() { _ = hs.Close() }()

	samples := []string{
		"alpha",
		"alpha-long-value-1234",
		"alpha-mid",
		"beta-skip",
		"alpha",
		"alpha-long-value-1234",
	}
	const rows = 120
	var arena StringArena
	col := make([]StringView16, rows)
	vals := make([]int64, rows)
	raw := make([]string, rows)
	wantCnt := make(map[string]uint64)
	wantSum := make(map[string]int64)
	for r := range rows {
		s := samples[r%len(samples)]
		raw[r] = s
		col[r] = arena.AppendString(s)
		vals[r] = int64(r + 1)
		if len(s) >= 5 && s[:5] == "alpha" {
			wantCnt[s]++
			wantSum[s] += vals[r]
		}
	}

	q := StrView16Query{Op: StrOpPrefix, Sink: SinkFilterIndices}
	cp, err := CompileStrView16(q)
	if err != nil {
		t.Fatalf("CompileStrView16: %v", err)
	}
	defer cp.Release()

	outIdx := make([]uint32, rows)
	in := StrView16Input{
		RowCount:   rows,
		Col:        col,
		Arena:      arena.Bytes(),
		ColNoNull:  true,
		Target:     []byte("alpha"),
		OutIndices: outIdx,
	}

	arenaBytes := arena.Bytes()
	hashView := func(k StringView16) uint64 {
		h := uint64(k.Len)<<32 ^ uint64(k.Prefix)
		if k.Len <= StringView16MaxInline {
			h ^= splitMix64U(k.Tail)
		} else {
			for _, b := range arenaBytes[k.Tail : k.Tail+uint64(k.Len)] {
				h = splitMix64U(h ^ uint64(b))
			}
		}
		return splitMix64U(h)
	}
	equalView := func(a, b StringView16) bool {
		if a.Len != b.Len || a.Prefix != b.Prefix {
			return false
		}
		if a.Len <= StringView16MaxInline {
			return a.Tail == b.Tail
		}
		return bytes.Equal(arenaBytes[a.Tail:a.Tail+uint64(a.Len)], arenaBytes[b.Tail:b.Tail+uint64(b.Len)])
	}

	hashMask := uint64(len(hs.Keys) - 1)
	groupRun := func() error {
		hs.Clear()
		var r EvalResult
		if err := cp.Eval(&in, &r); err != nil {
			return err
		}
		for _, idx := range outIdx[:r.Count] {
			k := col[idx]
			slot := hashView(k) & hashMask
			for range len(hs.Keys) {
				if hs.Counts[slot] == 0 {
					hs.Keys[slot] = k
					hs.Sums[slot] = vals[idx]
					hs.Counts[slot] = 1
					break
				}
				if equalView(hs.Keys[slot], k) {
					hs.Sums[slot] += vals[idx]
					hs.Counts[slot]++
					break
				}
				slot = (slot + 1) & hashMask
			}
		}
		return nil
	}

	if err := groupRun(); err != nil {
		t.Fatalf("groupRun: %v", err)
	}
	gotGroups := 0
	for i := range hs.Counts {
		if hs.Counts[i] == 0 {
			continue
		}
		gotGroups++
		b, ok := ViewBytes(hs.Keys[i], arena.Bytes())
		if !ok {
			t.Fatalf("ViewBytes failed at slot %d", i)
		}
		s := string(b)
		if hs.Counts[i] != wantCnt[s] || hs.Sums[i] != wantSum[s] {
			t.Fatalf("group %q mismatch: got=(cnt=%d,sum=%d) want=(cnt=%d,sum=%d)",
				s, hs.Counts[i], hs.Sums[i], wantCnt[s], wantSum[s])
		}
	}
	if gotGroups != len(wantCnt) {
		t.Fatalf("group count mismatch: got=%d want=%d", gotGroups, len(wantCnt))
	}

	if allocs := testing.AllocsPerRun(50, func() {
		if err := groupRun(); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("OffHeapStrView16HashScratch groupRun allocated %v times", allocs)
	}

	if err := hs.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := hs.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if st := alloc.Stats(); st.LiveObjects != 0 {
		t.Fatalf("expected LiveObjects == 0 after Close, got %+v", st)
	}
}
