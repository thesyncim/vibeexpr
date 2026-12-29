package dsl

import (
	"testing"

	exprjit "github.com/thesyncim/vibeexpr"
	"github.com/thesyncim/vibemem"
)

func TestOffHeapAdaptiveColumnsAndBatch(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		if err := alloc.Close(); err != nil {
			t.Fatalf("vibemem Close: %v", err)
		}
	}()

	const rows = 512
	idCol, err := exprjit.NewOffHeapInt64Slice(alloc, rows)
	if err != nil {
		t.Fatalf("NewOffHeapInt64Slice: %v", err)
	}
	defer idCol.Release()

	priceCol, err := exprjit.NewOffHeapFloat64Slice(alloc, rows)
	if err != nil {
		t.Fatalf("NewOffHeapFloat64Slice: %v", err)
	}
	defer priceCol.Release()

	nullCol, err := exprjit.NewOffHeapUint64Slice(alloc, (rows+63)/64)
	if err != nil {
		t.Fatalf("NewOffHeapUint64Slice: %v", err)
	}
	defer nullCol.Release()

	if err := idCol.SetLen(rows); err != nil {
		t.Fatal(err)
	}
	if err := priceCol.SetLen(rows); err != nil {
		t.Fatal(err)
	}
	if err := nullCol.SetLen((rows + 63) / 64); err != nil {
		t.Fatal(err)
	}

	var wantSum float64
	var wantCount uint64
	for r := range rows {
		id := int64(r)
		price := float64(r%10) + 0.5
		idCol.Data()[r] = id
		priceCol.Data()[r] = price
		isNull := r%16 == 0
		if isNull {
			nullCol.Data()[r>>6] |= uint64(1) << uint(r&63)
		} else if id >= 100 {
			wantSum += price
			wantCount++
		}
	}

	id := Int64("id")
	price := Float64("price")
	plan, err := Where(id.Expr().Ge(int64(100))).Aggregate(CountOf(price), Sum(price)).Compile()
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	defer plan.Close()

	// Named Binding helpers with Plan.Eval.
	evalRes, err := plan.Eval(
		BindOffHeapInt64(id, idCol),
		BindOffHeapFloat64Nullable(price, priceCol, nullCol),
	)
	if err != nil {
		t.Fatalf("Plan.Eval: %v", err)
	}
	if evalRes.Aggs[0].Count != wantCount || evalRes.Aggs[1].SumF64 != wantSum {
		t.Fatalf("Plan.Eval mismatch: got=(cnt=%d,sum=%v) want=(cnt=%d,sum=%v)",
			evalRes.Aggs[0].Count, evalRes.Aggs[1].SumF64, wantCount, wantSum)
	}

	// Zero-alloc Batch + EvalInto with off-heap columns.
	sID, _ := plan.ColumnSlot("id")
	sPrice, _ := plan.ColumnSlot("price")
	var batch Batch
	batch.Reset(rows).
		SetOffHeapInt64(sID, idCol).
		SetOffHeapFloat64Nullable(sPrice, priceCol, nullCol)

	sc := NewScratch(0)
	res, err := plan.EvalInto(sc, &batch)
	if err != nil {
		t.Fatalf("EvalInto: %v", err)
	}
	if res.Aggs[0].Count != wantCount || res.Aggs[1].SumF64 != wantSum {
		t.Fatalf("EvalInto mismatch: got=(cnt=%d,sum=%v) want=(cnt=%d,sum=%v)",
			res.Aggs[0].Count, res.Aggs[1].SumF64, wantCount, wantSum)
	}

	if allocs := testing.AllocsPerRun(25, func() {
		batch.Reset(rows).
			SetOffHeapInt64(sID, idCol).
			SetOffHeapFloat64Nullable(sPrice, priceCol, nullCol)
		if _, err := plan.EvalInto(sc, &batch); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("off-heap adaptive Batch+EvalInto allocated %v times", allocs)
	}

	idCol.Release()
	priceCol.Release()
	nullCol.Release()
	if st := alloc.Stats(); st.LiveObjects != 0 || st.LiveBytes != 0 {
		t.Fatalf("expected zero live vibemem stats, got %+v", st)
	}
}

func TestOffHeapAdaptiveHashTableEndToEnd(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		if err := alloc.Close(); err != nil {
			t.Fatalf("vibemem Close: %v", err)
		}
	}()

	const rows = 512
	k1, err := exprjit.NewOffHeapInt64Slice(alloc, rows)
	if err != nil {
		t.Fatal(err)
	}
	defer k1.Release()
	k2, err := exprjit.NewOffHeapInt64Slice(alloc, rows)
	if err != nil {
		t.Fatal(err)
	}
	defer k2.Release()
	val, err := exprjit.NewOffHeapInt64Slice(alloc, rows)
	if err != nil {
		t.Fatal(err)
	}
	defer val.Release()

	ht, err := exprjit.NewOffHeapHashTable(alloc, 256, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer ht.Release()

	_ = k1.SetLen(rows)
	_ = k2.SetLen(rows)
	_ = val.SetLen(rows)
	type kp struct{ a, b int64 }
	want := make(map[kp]struct {
		cnt uint64
		sum int64
		mn  int64
		mx  int64
	})
	for r := range rows {
		a, b, v := int64(r%5), int64(r%7), int64(r-50)
		k1.Data()[r], k2.Data()[r], val.Data()[r] = a, b, v
		key := kp{a, b}
		w := want[key]
		if w.cnt == 0 {
			w.mn, w.mx = v, v
		} else {
			w.mn = min(w.mn, v)
			w.mx = max(w.mx, v)
		}
		w.cnt++
		w.sum += v
		want[key] = w
	}

	c1, c2, cv := Int64("k1"), Int64("k2"), Int64("val")
	plan, err := GroupBy2(c1, c2).Aggregate(Count(), Sum(cv), Min(cv), Max(cv)).Compile()
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	defer plan.Close()

	s1, _ := plan.ColumnSlot("k1")
	s2, _ := plan.ColumnSlot("k2")
	sv, _ := plan.ColumnSlot("val")
	var batch Batch
	batch.Reset(rows).
		SetOffHeapInt64(s1, k1).
		SetOffHeapInt64(s2, k2).
		SetOffHeapInt64(sv, val)

	res, touched, err := plan.EvalIntoOffHeapTable(ht, &batch)
	if err != nil {
		t.Fatalf("EvalIntoOffHeapTable: %v", err)
	}
	if res.HashOverflow {
		t.Fatalf("unexpected HashOverflow")
	}
	gotGroups := 0
	for i := range ht.Counts {
		if ht.Counts[i] == 0 {
			continue
		}
		gotGroups++
		w, ok := want[kp{ht.Keys[i], ht.Keys2[i]}]
		if !ok || ht.Counts[i] != w.cnt || ht.Sums[i] != w.sum || ht.Mins[i] != w.mn || ht.Maxs[i] != w.mx {
			t.Fatalf("slot %d mismatch: got=(k=%d,%d cnt=%d sum=%d min=%d max=%d) want=%+v",
				i, ht.Keys[i], ht.Keys2[i], ht.Counts[i], ht.Sums[i], ht.Mins[i], ht.Maxs[i], w)
		}
	}
	if gotGroups != len(want) {
		t.Fatalf("group count mismatch: got=%d want=%d", gotGroups, len(want))
	}
	ht.ClearTouched(touched)

	if allocs := testing.AllocsPerRun(25, func() {
		_, n, err := plan.EvalIntoOffHeapTable(ht, &batch)
		if err != nil {
			t.Fatal(err)
		}
		ht.ClearTouched(n)
	}); allocs != 0 {
		t.Fatalf("EvalIntoOffHeapTable + ClearTouched allocated %v times", allocs)
	}

	k1.Release()
	k2.Release()
	val.Release()
	ht.Release()
	if st := alloc.Stats(); st.LiveObjects != 0 || st.LiveBytes != 0 {
		t.Fatalf("expected zero live vibemem stats, got %+v", st)
	}
}
