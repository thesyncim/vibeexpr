package dsl

import (
	"fmt"
	"runtime"
	"runtime/debug"
	"sync"
	"testing"
	"time"

	exprjit "github.com/thesyncim/vibeexpr"
	"github.com/thesyncim/vibemem"
)

func isRaceBuild() bool {
	bi, ok := debug.ReadBuildInfo()
	if !ok {
		return false
	}
	for _, s := range bi.Settings {
		if s.Key == "-race" && s.Value == "true" {
			return true
		}
	}
	return false
}

func TestGroupBy2AndOffHeapScratch(t *testing.T) {
	k1 := Int64("k1")
	k2 := Int64("k2")
	val := Int64("val")

	plan, err := GroupBy2(k1, k2).Aggregate(Count(), Sum(val), Min(val), Max(val)).Compile()
	if err != nil {
		t.Fatalf("Compile GroupBy2: %v", err)
	}
	defer plan.Close()
	if !plan.HasGroupCol2() {
		t.Fatal("expected HasGroupCol2() == true")
	}

	const rows = 512
	c1 := make([]int64, rows)
	c2 := make([]int64, rows)
	cv := make([]int64, rows)
	type keyPair struct{ a, b int64 }
	want := make(map[keyPair]struct {
		cnt uint64
		sum int64
		mn  int64
		mx  int64
	})
	for r := range rows {
		a, b, v := int64(r%5), int64(r%7), int64(r-100)
		c1[r], c2[r], cv[r] = a, b, v
		kp := keyPair{a, b}
		w := want[kp]
		if w.cnt == 0 {
			w.mn, w.mx = v, v
		} else {
			w.mn = min(w.mn, v)
			w.mx = max(w.mx, v)
		}
		w.cnt++
		w.sum += v
		want[kp] = w
	}

	alloc := vibemem.New()
	defer func() {
		if err := alloc.Close(); err != nil {
			t.Fatalf("vibemem Close: %v", err)
		}
	}()
	sc, err := NewOffHeapScratch(alloc, 256)
	if err != nil {
		t.Fatalf("NewOffHeapScratch: %v", err)
	}
	defer func() { _ = sc.Close() }()

	s1, _ := plan.ColumnSlot("k1")
	s2, _ := plan.ColumnSlot("k2")
	sv, _ := plan.ColumnSlot("val")
	var batch Batch
	batch.Reset(rows).SetInt64(s1, c1).SetInt64(s2, c2).SetInt64(sv, cv)

	res, err := plan.EvalInto(sc, &batch)
	if err != nil {
		t.Fatalf("EvalInto: %v", err)
	}
	if len(res.Groups) != len(want) {
		t.Fatalf("group count mismatch: got=%d want=%d", len(res.Groups), len(want))
	}
	for _, g := range res.Groups {
		w, ok := want[keyPair{g.Key, g.Key2}]
		if !ok || g.Count != w.cnt || g.Sum != w.sum || g.Min != w.mn || g.Max != w.mx {
			t.Fatalf("group (%d,%d) mismatch: got=%+v want=%+v", g.Key, g.Key2, g, w)
		}
	}
	if allocs := testing.AllocsPerRun(20, func() {
		if _, err := plan.EvalInto(sc, &batch); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("off-heap GroupBy2 EvalInto allocated %v times", allocs)
	}
}

func TestOffHeapScratchNilAllocDefault(t *testing.T) {
	sc, err := NewOffHeapScratch(nil, 128)
	if err != nil {
		t.Fatalf("NewOffHeapScratch(nil): %v", err)
	}
	defer func() {
		if err := sc.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
	}()
	if sc.PipelineScratch() == nil || len(sc.PipelineScratch().HashKeys) != 128 {
		t.Fatalf("unexpected scratch state: ps=%v", sc.PipelineScratch())
	}
}

func TestOffHeapScratchPool(t *testing.T) {
	k1 := Int64("k1")
	k2 := Int64("k2")
	val := Int64("val")

	plan, err := GroupBy2(k1, k2).Aggregate(Count(), Sum(val), Min(val), Max(val)).Compile()
	if err != nil {
		t.Fatalf("Compile GroupBy2: %v", err)
	}
	defer plan.Close()

	const rows = 512
	c1 := make([]int64, rows)
	c2 := make([]int64, rows)
	cv := make([]int64, rows)
	type keyPair struct{ a, b int64 }
	want := make(map[keyPair]struct {
		cnt uint64
		sum int64
		mn  int64
		mx  int64
	})
	for r := range rows {
		a, b, v := int64(r%5), int64(r%7), int64(r-100)
		c1[r], c2[r], cv[r] = a, b, v
		kp := keyPair{a, b}
		w := want[kp]
		if w.cnt == 0 {
			w.mn, w.mx = v, v
		} else {
			w.mn = min(w.mn, v)
			w.mx = max(w.mx, v)
		}
		w.cnt++
		w.sum += v
		want[kp] = w
	}

	alloc := vibemem.New()
	defer func() {
		// Allow sync.Pool-evicted items to release via runtime.AddCleanup before Close.
		deadline := time.Now().Add(5 * time.Second)
		for alloc.Stats().LiveObjects != 0 && time.Now().Before(deadline) {
			runtime.GC()
			runtime.Gosched()
			time.Sleep(10 * time.Millisecond)
		}
		if st := alloc.Stats(); st.LiveObjects != 0 {
			t.Errorf("expected LiveObjects == 0 after GC eviction, got %+v", st)
		}
		if err := alloc.Close(); err != nil {
			t.Fatalf("vibemem Close: %v", err)
		}
	}()

	pool := NewOffHeapScratchPool(alloc, 256)
	pool.Put(nil)

	s1, _ := plan.ColumnSlot("k1")
	s2, _ := plan.ColumnSlot("k2")
	sv, _ := plan.ColumnSlot("val")
	var batch Batch
	batch.Reset(rows).SetInt64(s1, c1).SetInt64(s2, c2).SetInt64(sv, cv)

	sc, err := pool.Get()
	if err != nil {
		t.Fatalf("pool.Get: %v", err)
	}
	res, err := plan.EvalInto(sc, &batch)
	if err != nil {
		t.Fatalf("EvalInto: %v", err)
	}
	if len(res.Groups) != len(want) {
		t.Fatalf("group count mismatch: got=%d want=%d", len(res.Groups), len(want))
	}
	for _, g := range res.Groups {
		w, ok := want[keyPair{g.Key, g.Key2}]
		if !ok || g.Count != w.cnt || g.Sum != w.sum || g.Min != w.mn || g.Max != w.mx {
			t.Fatalf("group (%d,%d) mismatch: got=%+v want=%+v", g.Key, g.Key2, g, w)
		}
	}
	pool.Put(sc)
	sc = nil

	if exprjit.NativeJITSupported() && !isRaceBuild() {
		if allocs := testing.AllocsPerRun(50, func() {
			s, err := pool.Get()
			if err != nil {
				t.Fatal(err)
			}
			if _, err := plan.EvalInto(s, &batch); err != nil {
				t.Fatal(err)
			}
			pool.Put(s)
		}); allocs != 0 {
			t.Fatalf("warm dsl OffHeapScratchPool Get+EvalInto+Put allocated %v times", allocs)
		}
	}

	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 50 {
				s, err := pool.Get()
				if err != nil {
					errCh <- err
					return
				}
				r, err := plan.EvalInto(s, &batch)
				if err != nil {
					pool.Put(s)
					errCh <- err
					return
				}
				if len(r.Groups) != len(want) {
					pool.Put(s)
					errCh <- fmt.Errorf("group count mismatch: got=%d want=%d", len(r.Groups), len(want))
					return
				}
				for _, g := range r.Groups {
					w, ok := want[keyPair{g.Key, g.Key2}]
					if !ok || g.Count != w.cnt || g.Sum != w.sum || g.Min != w.mn || g.Max != w.mx {
						pool.Put(s)
						errCh <- fmt.Errorf("group (%d,%d) mismatch: got=%+v want=%+v", g.Key, g.Key2, g, w)
						return
					}
				}
				pool.Put(s)
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatal(err)
	}
}
