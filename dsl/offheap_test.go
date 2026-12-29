package dsl

import (
	"testing"

	"github.com/thesyncim/vibemem"
)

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
