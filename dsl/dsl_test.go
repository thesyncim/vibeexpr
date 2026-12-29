package dsl_test

import (
	"errors"
	"math"
	"math/rand"
	"sort"
	"strings"
	"sync"
	"testing"

	exprjit "github.com/thesyncim/vibeexpr"
	"github.com/thesyncim/vibeexpr/dsl"
)

func makeNullBitmap(n int, pct int, rng *rand.Rand) []uint64 {
	if pct <= 0 {
		return nil
	}
	words := (n + 63) >> 6
	bm := make([]uint64, words)
	for i := range n {
		if pct >= 100 || rng.Intn(100) < pct {
			bm[i>>6] |= uint64(1) << (uint(i) & 63)
		}
	}
	return bm
}

func isNull(bm []uint64, i int) bool {
	return len(bm) > 0 && (bm[i>>6]&(uint64(1)<<(uint(i)&63))) != 0
}

func compileTestPlan(t *testing.T, eng *dsl.Engine, q *dsl.Query, preMergePending bool) *dsl.Plan {
	t.Helper()
	var plan *dsl.Plan
	var err error
	if eng != nil {
		plan, err = q.CompileWith(eng)
	} else {
		plan, err = q.Compile()
	}
	if err != nil {
		if preMergePending && exprjit.NativeJITSupported() && errors.Is(err, exprjit.ErrUnsupported) {
			t.Skipf("native backend does not yet support this sink/op: %v", err)
		}
		t.Fatalf("Compile failed: %v", err)
	}
	t.Cleanup(plan.Close)
	return plan
}

func approxEqual(a, b, tol float64) bool {
	if math.IsNaN(a) && math.IsNaN(b) {
		return true
	}
	diff := math.Abs(a - b)
	return diff <= tol*(1+math.Max(math.Abs(a), math.Abs(b)))
}

func TestSimpleSumAndCount(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	const n = 2000
	ages := make([]int64, n)
	salaries := make([]int64, n)
	for i := range n {
		ages[i] = int64(rng.Intn(70))
		salaries[i] = int64(rng.Intn(200_000) - 5000)
	}

	var wantCount uint64
	var wantSum int64
	for i := range n {
		if ages[i] > 20 {
			wantCount++
			wantSum += salaries[i]
		}
	}

	age := dsl.Int64("age")
	salary := dsl.Int64("salary")

	sumPlan := compileTestPlan(t, nil, dsl.Where(age.Gt(20)).Sum(salary), false)
	if got := sumPlan.Info().Sink; got != exprjit.SinkSumI64 {
		t.Fatalf("Sum sink = %v, want SinkSumI64", got)
	}
	res, err := sumPlan.Eval(age.Bind(ages), salary.Bind(salaries))
	if err != nil {
		t.Fatalf("Eval sum: %v", err)
	}
	if res.Count != wantCount || res.SumI64 != wantSum || !res.HasVal {
		t.Fatalf("sum got (count=%d sum=%d has=%t), want (%d %d true)", res.Count, res.SumI64, res.HasVal, wantCount, wantSum)
	}

	cntPlan := compileTestPlan(t, nil, dsl.Where(age.Gt(20)).Count(), false)
	if got := cntPlan.Info().Sink; got != exprjit.SinkCount {
		t.Fatalf("Count sink = %v, want SinkCount", got)
	}
	cntRes, err := cntPlan.Eval(age.Bind(ages))
	if err != nil {
		t.Fatalf("Eval count: %v", err)
	}
	if cntRes.Count != wantCount {
		t.Fatalf("count got %d, want %d", cntRes.Count, wantCount)
	}

	// Unfiltered COUNT(*)
	allCntPlan := compileTestPlan(t, nil, dsl.NewQuery().Count(), false)
	allCntRes, err := allCntPlan.EvalInto(dsl.NewScratch(0), dsl.NewBatch(n))
	if err != nil {
		t.Fatalf("EvalInto unfiltered count: %v", err)
	}
	if allCntRes.Count != n {
		t.Fatalf("unfiltered count got %d, want %d", allCntRes.Count, n)
	}
}

func TestCompoundExprAndBetween(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	const n = 1500
	prices := make([]int64, n)
	quantities := make([]int64, n)
	discounts := make([]int64, n)
	for i := range n {
		prices[i] = int64(rng.Intn(600))
		quantities[i] = int64(rng.Intn(20) - 2)
		discounts[i] = int64(rng.Intn(100))
	}

	var wantCount uint64
	var wantSum, wantMin, wantMax int64
	hasVal := false
	for i := range n {
		if prices[i] >= 10 && prices[i] <= 500 && quantities[i] > 0 {
			net := prices[i]*quantities[i] - discounts[i]
			wantCount++
			wantSum += net
			if !hasVal {
				wantMin, wantMax, hasVal = net, net, true
			} else {
				wantMin = min(wantMin, net)
				wantMax = max(wantMax, net)
			}
		}
	}

	price := dsl.Int64("price")
	quantity := dsl.Int64("quantity")
	discount := dsl.Int64("discount")

	net := price.Mul(quantity).Sub(discount)
	pred := price.Between(10, 500).And(quantity.Gt(0))

	plan := compileTestPlan(t, nil, dsl.Where(pred).Min(net), false)
	if got := plan.Info().Sink; got != exprjit.SinkMinMaxSumCount {
		t.Fatalf("sink = %v, want SinkMinMaxSumCount", got)
	}

	res, err := plan.Eval(price.Bind(prices), quantity.Bind(quantities), discount.Bind(discounts))
	if err != nil {
		t.Fatalf("Eval: %v", err)
	}
	if res.Count != wantCount || res.SumI64 != wantSum || res.MinI64 != wantMin || res.MaxI64 != wantMax || res.HasVal != hasVal {
		t.Fatalf("got (cnt=%d sum=%d min=%d max=%d has=%t), want (%d %d %d %d %t)",
			res.Count, res.SumI64, res.MinI64, res.MaxI64, res.HasVal,
			wantCount, wantSum, wantMin, wantMax, hasVal)
	}

	avg, ok := res.AvgI64()
	if !ok || !approxEqual(avg, float64(wantSum)/float64(wantCount), 1e-12) {
		t.Fatalf("AvgI64 got (%v, %t), want %v", avg, ok, float64(wantSum)/float64(wantCount))
	}
}

func TestNullableColumnsAllDensities(t *testing.T) {
	densities := []struct {
		name string
		pct  int
	}{
		{"0pct", 0},
		{"sparse", 5},
		{"50pct", 50},
		{"100pct", 100},
	}

	age := dsl.Int64("age")
	salary := dsl.Int64("salary")
	plan := compileTestPlan(t, nil, dsl.Where(age.Gte(18)).Sum(salary), false)

	for _, tc := range densities {
		t.Run(tc.name, func(t *testing.T) {
			rng := rand.New(rand.NewSource(int64(100 + tc.pct)))
			const n = 1024
			ages := make([]int64, n)
			salaries := make([]int64, n)
			for i := range n {
				ages[i] = int64(rng.Intn(60))
				salaries[i] = int64(rng.Intn(1000) - 200)
			}
			ageNulls := makeNullBitmap(n, tc.pct, rng)
			salNulls := makeNullBitmap(n, tc.pct, rng)

			var wantCount uint64
			var wantSum int64
			for i := range n {
				if isNull(ageNulls, i) || ages[i] < 18 {
					continue
				}
				if isNull(salNulls, i) {
					continue
				}
				wantCount++
				wantSum += salaries[i]
			}

			res, err := plan.Eval(
				age.BindNullable(ages, ageNulls),
				salary.BindNullable(salaries, salNulls),
			)
			if err != nil {
				t.Fatalf("Eval: %v", err)
			}
			if res.Count != wantCount || res.SumI64 != wantSum {
				t.Fatalf("density %s: got (cnt=%d sum=%d), want (%d %d)", tc.name, res.Count, res.SumI64, wantCount, wantSum)
			}
		})
	}
}

func TestMultiAggAndCSE(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	const n = 1000
	prices := make([]int64, n)
	qty := make([]int64, n)
	disc := make([]int64, n)
	rates := make([]float64, n)
	for i := range n {
		prices[i] = int64(rng.Intn(500))
		qty[i] = int64(rng.Intn(10) + 1)
		disc[i] = int64(rng.Intn(50))
		rates[i] = float64(rng.Intn(100)) / 10.0
	}
	discNulls := makeNullBitmap(n, 20, rng)

	price := dsl.Int64("price")
	quantity := dsl.Int64("quantity")
	discount := dsl.Int64("discount")
	rate := dsl.Float64("rate")

	net := price.Mul(quantity).Sub(discount)
	q := dsl.Where(price.Gt(100)).Aggregate(
		dsl.Count(),
		dsl.CountOf(discount),
		dsl.Sum(net),
		dsl.Min(net),
		dsl.Max(net),
		dsl.Sum(rate),
		dsl.Min(rate),
		dsl.Max(rate),
	)
	plan := compileTestPlan(t, nil, q, true)
	if got := plan.Info().Sink; got != exprjit.SinkMultiAgg {
		t.Fatalf("sink = %v, want SinkMultiAgg", got)
	}

	var wantRows, wantDiscCnt uint64
	var wantSum, wantMin, wantMax int64
	var wantSumF, wantMinF, wantMaxF float64
	hasI, hasF := false, false
	for i := range n {
		if prices[i] <= 100 {
			continue
		}
		wantRows++
		if !isNull(discNulls, i) {
			wantDiscCnt++
			nv := prices[i]*qty[i] - disc[i]
			wantSum += nv
			if !hasI {
				wantMin, wantMax, hasI = nv, nv, true
			} else {
				wantMin = min(wantMin, nv)
				wantMax = max(wantMax, nv)
			}
		}
		rv := rates[i]
		wantSumF += rv
		if !hasF {
			wantMinF, wantMaxF, hasF = rv, rv, true
		} else {
			if rv < wantMinF {
				wantMinF = rv
			}
			if rv > wantMaxF {
				wantMaxF = rv
			}
		}
	}

	res, err := plan.Eval(
		price.Bind(prices),
		quantity.Bind(qty),
		discount.BindNullable(disc, discNulls),
		rate.Bind(rates),
	)
	if err != nil {
		t.Fatalf("Eval: %v", err)
	}
	if len(res.Aggs) != 8 {
		t.Fatalf("len(res.Aggs) = %d, want 8", len(res.Aggs))
	}
	if res.Aggs[0].Count != wantRows {
		t.Fatalf("COUNT(*) got %d, want %d", res.Aggs[0].Count, wantRows)
	}
	if res.Aggs[1].Count != wantDiscCnt {
		t.Fatalf("COUNT(discount) got %d, want %d", res.Aggs[1].Count, wantDiscCnt)
	}
	if res.Aggs[2].SumI64 != wantSum || res.Aggs[3].MinI64 != wantMin || res.Aggs[4].MaxI64 != wantMax {
		t.Fatalf("int aggs got (sum=%d min=%d max=%d), want (%d %d %d)",
			res.Aggs[2].SumI64, res.Aggs[3].MinI64, res.Aggs[4].MaxI64, wantSum, wantMin, wantMax)
	}
	if !approxEqual(res.Aggs[5].SumF64, wantSumF, 1e-10) || res.Aggs[6].MinF64 != wantMinF || res.Aggs[7].MaxF64 != wantMaxF {
		t.Fatalf("f64 aggs got (sum=%v min=%v max=%v), want (%v %v %v)",
			res.Aggs[5].SumF64, res.Aggs[6].MinF64, res.Aggs[7].MaxF64, wantSumF, wantMinF, wantMaxF)
	}
}

func TestGroupBySumAndMinMaxSumCount(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	const n = 2000
	countries := make([]int64, n)
	ages := make([]int64, n)
	salaries := make([]int64, n)
	for i := range n {
		countries[i] = int64(rng.Intn(17) - 5) // negative + zero + positive keys
		ages[i] = int64(rng.Intn(60))
		salaries[i] = int64(rng.Intn(100_000) - 1000)
	}
	countryNulls := makeNullBitmap(n, 10, rng)
	salNulls := makeNullBitmap(n, 10, rng)

	type gAgg struct {
		cnt      uint64
		sum      int64
		min, max int64
	}
	want := make(map[int64]*gAgg)
	for i := range n {
		if ages[i] < 18 || isNull(countryNulls, i) || isNull(salNulls, i) {
			continue
		}
		g := want[countries[i]]
		if g == nil {
			want[countries[i]] = &gAgg{cnt: 1, sum: salaries[i], min: salaries[i], max: salaries[i]}
		} else {
			g.cnt++
			g.sum += salaries[i]
			g.min = min(g.min, salaries[i])
			g.max = max(g.max, salaries[i])
		}
	}

	country := dsl.Int64("country")
	age := dsl.Int64("age")
	salary := dsl.Int64("salary")

	// 1. GroupBy Sum -> SinkHashGroupSum
	sumPlan := compileTestPlan(t, nil, dsl.Where(age.Gte(18)).GroupBy(country).Sum(salary), true)
	if got := sumPlan.Info().Sink; got != exprjit.SinkHashGroupSum {
		t.Fatalf("sum group sink = %v, want SinkHashGroupSum", got)
	}
	sumRes, err := sumPlan.Eval(
		age.Bind(ages),
		country.BindNullable(countries, countryNulls),
		salary.BindNullable(salaries, salNulls),
	)
	if err != nil {
		t.Fatalf("GroupBy Sum Eval: %v", err)
	}
	if sumRes.HashOverflow || len(sumRes.Groups) != len(want) {
		t.Fatalf("GroupBy Sum groups=%d overflow=%t, want %d", len(sumRes.Groups), sumRes.HashOverflow, len(want))
	}
	for _, g := range sumRes.Groups {
		w := want[g.Key]
		if w == nil || g.Count != w.cnt || g.Sum != w.sum || !g.HasVal {
			t.Fatalf("GroupBy Sum key %d mismatch: got %+v, want %+v", g.Key, g, w)
		}
	}

	// 2. GroupBy Count/Sum/Min/Max -> SinkHashGroupMinMaxSumCount
	mmPlan := compileTestPlan(t, nil,
		dsl.Where(age.Gte(18)).GroupBy(country).Aggregate(
			dsl.Count(), dsl.Sum(salary), dsl.Min(salary), dsl.Max(salary),
		), true)
	if got := mmPlan.Info().Sink; got != exprjit.SinkHashGroupMinMaxSumCount {
		t.Fatalf("mm group sink = %v, want SinkHashGroupMinMaxSumCount", got)
	}
	mmRes, err := mmPlan.Eval(
		age.Bind(ages),
		country.BindNullable(countries, countryNulls),
		salary.BindNullable(salaries, salNulls),
	)
	if err != nil {
		t.Fatalf("GroupBy MM Eval: %v", err)
	}
	if mmRes.HashOverflow || len(mmRes.Groups) != len(want) {
		t.Fatalf("GroupBy MM groups=%d overflow=%t, want %d", len(mmRes.Groups), mmRes.HashOverflow, len(want))
	}
	sort.Slice(mmRes.Groups, func(i, j int) bool { return mmRes.Groups[i].Key < mmRes.Groups[j].Key })
	for _, g := range mmRes.Groups {
		w := want[g.Key]
		if w == nil || g.Count != w.cnt || g.Sum != w.sum || g.Min != w.min || g.Max != w.max {
			t.Fatalf("GroupBy MM key %d mismatch: got %+v, want %+v", g.Key, g, w)
		}
	}
}

func TestFilterIntoAndBitmaskInto(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	const n = 1000
	ages := make([]int64, n)
	scores := make([]int64, n)
	for i := range n {
		ages[i] = int64(rng.Intn(80))
		scores[i] = int64(rng.Intn(100))
	}
	ageNulls := makeNullBitmap(n, 15, rng)

	var want []uint32
	for i := range n {
		if !isNull(ageNulls, i) && ages[i] >= 21 && scores[i] >= 50 {
			want = append(want, uint32(i))
		}
	}

	age := dsl.Int64("age")
	score := dsl.Int64("score")
	pred := age.Gte(21).And(score.Gte(50))

	idxPlan := compileTestPlan(t, nil, dsl.Where(pred), false)
	if got := idxPlan.Info().Sink; got != exprjit.SinkFilterIndices {
		t.Fatalf("sink = %v, want SinkFilterIndices", got)
	}
	ageSlot, _ := idxPlan.ColumnSlot("age")
	scoreSlot, _ := idxPlan.ColumnSlot("score")

	batch := dsl.NewBatch(n).
		SetInt64Nullable(ageSlot, ages, ageNulls).
		SetInt64(scoreSlot, scores)
	indices := make([]uint32, n)
	cnt, err := idxPlan.FilterInto(indices, batch)
	if err != nil {
		t.Fatalf("FilterInto: %v", err)
	}
	if cnt != len(want) {
		t.Fatalf("FilterInto count = %d, want %d", cnt, len(want))
	}
	for i := range want {
		if indices[i] != want[i] {
			t.Fatalf("FilterInto[%d] = %d, want %d", i, indices[i], want[i])
		}
	}

	maskPlan := compileTestPlan(t, nil, dsl.Where(pred).FilterBitmask(), false)
	if got := maskPlan.Info().Sink; got != exprjit.SinkFilterBitmask {
		t.Fatalf("sink = %v, want SinkFilterBitmask", got)
	}
	bitmask := make([]uint64, (n+63)>>6)
	mcnt, err := maskPlan.FilterBitmaskInto(bitmask, batch)
	if err != nil {
		t.Fatalf("FilterBitmaskInto: %v", err)
	}
	if mcnt != len(want) {
		t.Fatalf("FilterBitmaskInto count = %d, want %d", mcnt, len(want))
	}
	var gotMask []uint32
	for i := range n {
		if (bitmask[i>>6] & (uint64(1) << (uint(i) & 63))) != 0 {
			gotMask = append(gotMask, uint32(i))
		}
	}
	if len(gotMask) != len(want) {
		t.Fatalf("bitmask set bits = %d, want %d", len(gotMask), len(want))
	}
	for i := range want {
		if gotMask[i] != want[i] {
			t.Fatalf("bitmask[%d] = %d, want %d", i, gotMask[i], want[i])
		}
	}
}

func TestProjectInt64AndFloat64Into(t *testing.T) {
	rng := rand.New(rand.NewSource(6))
	const n = 512
	a := make([]int64, n)
	b := make([]int64, n)
	f := make([]float64, n)
	for i := range n {
		a[i] = int64(rng.Intn(1000) - 500)
		b[i] = int64(rng.Intn(100) + 1)
		f[i] = float64(rng.Intn(1000)) / 4.0
	}
	aNulls := makeNullBitmap(n, 20, rng)

	colA := dsl.Int64("a")
	colB := dsl.Int64("b")
	colF := dsl.Float64("f")

	pI64 := compileTestPlan(t, nil, dsl.ProjectI64(colA.Mul(colB).Abs().DivConst(3)), false)
	if got := pI64.Info().Sink; got != exprjit.SinkProjectI64 {
		t.Fatalf("sink = %v, want SinkProjectI64", got)
	}
	aSlot, _ := pI64.ColumnSlot("a")
	bSlot, _ := pI64.ColumnSlot("b")
	batchI := dsl.NewBatch(n).SetInt64Nullable(aSlot, a, aNulls).SetInt64(bSlot, b)
	outI := make([]int64, n)
	outNullsI := make([]uint64, (n+63)>>6)
	nnI, err := pI64.ProjectInt64Into(outI, outNullsI, batchI)
	if err != nil {
		t.Fatalf("ProjectInt64Into: %v", err)
	}
	wantNNI := 0
	for i := range n {
		if isNull(aNulls, i) {
			if !isNull(outNullsI, i) {
				t.Fatalf("row %d expected NULL", i)
			}
			continue
		}
		wantNNI++
		v := a[i] * b[i]
		if v < 0 {
			v = -v
		}
		want := v / 3
		if outI[i] != want || isNull(outNullsI, i) {
			t.Fatalf("row %d got (%d null=%t), want (%d false)", i, outI[i], isNull(outNullsI, i), want)
		}
	}
	if nnI != wantNNI {
		t.Fatalf("non-null int64 count = %d, want %d", nnI, wantNNI)
	}

	pF64 := compileTestPlan(t, nil, dsl.ProjectF64(colF.Sqrt().Add(colA.ToFloat64())), false)
	if got := pF64.Info().Sink; got != exprjit.SinkProjectF64 {
		t.Fatalf("sink = %v, want SinkProjectF64", got)
	}
	fSlot, _ := pF64.ColumnSlot("f")
	afSlot, _ := pF64.ColumnSlot("a")
	batchF := dsl.NewBatch(n).SetFloat64(fSlot, f).SetInt64Nullable(afSlot, a, aNulls)
	outF := make([]float64, n)
	outNullsF := make([]uint64, (n+63)>>6)
	nnF, err := pF64.ProjectFloat64Into(outF, outNullsF, batchF)
	if err != nil {
		t.Fatalf("ProjectFloat64Into: %v", err)
	}
	if nnF != wantNNI {
		t.Fatalf("non-null f64 count = %d, want %d", nnF, wantNNI)
	}
	for i := range n {
		if isNull(aNulls, i) {
			if !isNull(outNullsF, i) {
				t.Fatalf("f64 row %d expected NULL", i)
			}
			continue
		}
		want := math.Sqrt(f[i]) + float64(a[i])
		if !approxEqual(outF[i], want, 1e-12) || isNull(outNullsF, i) {
			t.Fatalf("f64 row %d got %v, want %v", i, outF[i], want)
		}
	}
}

func TestParamReuseAndCacheEntryCount(t *testing.T) {
	eng := dsl.NewEngine(0)
	defer eng.Close()

	age := dsl.Int64("age")
	salary := dsl.Int64("salary")
	minAge := dsl.ParamInt64("min_age")
	scale := dsl.ParamFloat64("scale")

	p1, err := dsl.Where(age.Gt(minAge)).Sum(salary).CompileWith(eng)
	if err != nil {
		if exprjit.NativeJITSupported() && (errors.Is(err, exprjit.ErrUnsupported) || errors.Is(err, exprjit.ErrInvalidIR)) {
			t.Skipf("native backend does not yet support OpParamI64: %v", err)
		}
		t.Fatalf("CompileWith param i64: %v", err)
	}
	defer p1.Close()

	p2, err := dsl.Where(age.Gt(minAge)).Sum(salary).CompileWith(eng)
	if err != nil {
		t.Fatalf("second CompileWith: %v", err)
	}
	defer p2.Close()

	if exprjit.NativeJITSupported() && eng.Cache().EntryCount() != 1 {
		t.Fatalf("cache EntryCount = %d, want 1", eng.Cache().EntryCount())
	}

	ages := []int64{10, 20, 30, 40, 50}
	salaries := []int64{1, 2, 4, 8, 16}
	ageSlot, _ := p1.ColumnSlot("age")
	salSlot, _ := p1.ColumnSlot("salary")
	paramSlot, ok := p1.ParamSlot("min_age")
	if !ok {
		t.Fatalf("missing param slot min_age")
	}

	batch := dsl.NewBatch(len(ages)).SetInt64(ageSlot, ages).SetInt64(salSlot, salaries)
	scratch := dsl.NewScratch(0)
	for _, tc := range []struct {
		min int64
		cnt uint64
		sum int64
	}{
		{0, 5, 31},
		{20, 3, 28},
		{35, 2, 24},
		{100, 0, 0},
	} {
		res, err := p1.EvalInto(scratch, batch, dsl.BindParamI64(paramSlot, tc.min))
		if err != nil {
			t.Fatalf("EvalInto min=%d: %v", tc.min, err)
		}
		if res.Count != tc.cnt || res.SumI64 != tc.sum {
			t.Fatalf("min=%d got (cnt=%d sum=%d), want (%d %d)", tc.min, res.Count, res.SumI64, tc.cnt, tc.sum)
		}
	}

	if exprjit.NativeJITSupported() && eng.Cache().EntryCount() != 1 {
		t.Fatalf("cache EntryCount after reuse = %d, want 1", eng.Cache().EntryCount())
	}

	// Test float64 param via Plan.Eval.
	val := dsl.Float64("val")
	fp := compileTestPlan(t, eng, dsl.NewQuery().Sum(val.Mul(scale)), true)
	fres, err := fp.Eval(val.Bind([]float64{1.5, 2.5, 4.0}), scale.Bind(3.0))
	if err != nil {
		t.Fatalf("Eval f64 param: %v", err)
	}
	if !approxEqual(fres.SumF64, 24.0, 1e-12) {
		t.Fatalf("f64 param sum got %v, want 24", fres.SumF64)
	}
}

func TestAllOpsCoverage(t *testing.T) {
	a := dsl.Int64("a")
	b := dsl.Int64("b")
	f := dsl.Float64("f")
	flag := dsl.Bool("flag")

	aVals := []int64{0, 1, 2, 3, 4, 5, -6, 7}
	bVals := []int64{1, 1, 3, 2, 4, 0, 6, 8}
	fVals := []float64{4.0, 9.0, 16.0, 25.0, -1.0, 0.0, 1.0, 2.0}
	flags := []bool{true, false, true, false, true, false, true, false}

	// Bitwise + ModConst + InBitset64 + NullIf + IsDistinctFrom + SelectI64 + Bool col + LitBool
	pred := flag.Expr().And(dsl.LitBool(true)).And(a.InBitset64(0, (1<<0)|(1<<2)|(1<<4)))
	expr := pred.SelectI64(
		a.Add(b).BitOr(1).BitAnd(0xff).BitXor(0).ModConst(7).Neg().Abs(),
		a.NullIf(b).Min(b).Max(dsl.LitI64(-10)),
	)
	p := compileTestPlan(t, nil, dsl.Where(a.IsDistinctFrom(b).Or(b.IsNotNull())).Sum(expr), false)
	res, err := p.Eval(a.Bind(aVals), b.Bind(bVals), flag.Bind(flags))
	if err != nil {
		t.Fatalf("Eval ops i64: %v", err)
	}
	if res.Count != 7 {
		// Row 1 has a=1, b=1, flag=false -> NullIf(1,1)=NULL, propagated through Min/Max.
		t.Fatalf("count = %d, want 7", res.Count)
	}
	var wantSum int64
	for i := range aVals {
		av, bv := aVals[i], bVals[i]
		inSet := uint64(av) < 64 && (((1<<0)|(1<<2)|(1<<4))>>uint64(av))&1 != 0
		if flags[i] && inSet {
			v := ((((av + bv) | 1) & 0xff) ^ 0) % 7
			v = -v
			if v < 0 {
				v = -v
			}
			wantSum += v
		} else if av != bv {
			wantSum += max(min(av, bv), -10)
		}
	}
	if res.SumI64 != wantSum {
		t.Fatalf("sum = %d, want %d", res.SumI64, wantSum)
	}

	// Float64 ops: Neg, Abs, Div, Min, Max, Between, ToInt64Trunc, SelectF64, LitF64
	fExpr := f.Gt(dsl.LitF64(0)).SelectF64(f.Abs().Div(2.0).Min(10.0).Max(1.0), f.Neg())
	fp := compileTestPlan(t, nil, dsl.Where(f.Between(-2.0, 100.0)).Sum(fExpr.ToInt64Trunc()), false)
	fres, err := fp.Eval(f.Bind(fVals))
	if err != nil {
		t.Fatalf("Eval ops f64: %v", err)
	}
	var wantFSum int64
	for _, fv := range fVals {
		var s float64
		if fv > 0 {
			s = math.Max(math.Min(math.Abs(fv)/2.0, 10.0), 1.0)
		} else {
			s = -fv
		}
		wantFSum += int64(s)
	}
	if fres.Count != uint64(len(fVals)) || fres.SumI64 != wantFSum {
		t.Fatalf("f64 got (count=%d sum=%d), want (%d %d)", fres.Count, fres.SumI64, len(fVals), wantFSum)
	}
}

func TestZeroAllocsWarm(t *testing.T) {
	const n = 2048
	ages := make([]int64, n)
	salaries := make([]int64, n)
	countries := make([]int64, n)
	floats := make([]float64, n)
	for i := range n {
		ages[i] = int64(i % 70)
		salaries[i] = int64(1000 + i)
		countries[i] = int64(i % 16)
		floats[i] = float64(i) * 0.5
	}

	age := dsl.Int64("age")
	salary := dsl.Int64("salary")
	country := dsl.Int64("country")
	val := dsl.Float64("val")

	sumPlan := compileTestPlan(t, nil, dsl.Where(age.Gt(20)).Sum(salary), false)
	scratch := dsl.NewScratch(64)
	batch := dsl.NewBatch(n).SetInt64(0, ages).SetInt64(1, salaries)

	// Warmup
	if _, err := sumPlan.EvalInto(scratch, batch); err != nil {
		t.Fatalf("warmup EvalInto: %v", err)
	}
	if allocs := testing.AllocsPerRun(50, func() {
		if _, err := sumPlan.EvalInto(scratch, batch); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("EvalInto (sum) allocs = %v, want 0", allocs)
	}

	grpPlan := compileTestPlan(t, nil, dsl.Where(age.Gte(18)).GroupBy(country).Sum(salary), true)
	gbBatch := dsl.NewBatch(n).SetInt64(0, ages).SetInt64(1, countries).SetInt64(2, salaries)
	if _, err := grpPlan.EvalInto(scratch, gbBatch); err != nil {
		t.Fatalf("warmup GroupBy: %v", err)
	}
	if allocs := testing.AllocsPerRun(50, func() {
		if _, err := grpPlan.EvalInto(scratch, gbBatch); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("EvalInto (group by) allocs = %v, want 0", allocs)
	}

	filterPlan := compileTestPlan(t, nil, dsl.Where(age.Gt(20)), false)
	indices := make([]uint32, n)
	fBatch := dsl.NewBatch(n).SetInt64(0, ages)
	if allocs := testing.AllocsPerRun(50, func() {
		if _, err := filterPlan.FilterInto(indices, fBatch); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("FilterInto allocs = %v, want 0", allocs)
	}

	maskPlan := compileTestPlan(t, nil, dsl.Where(age.Gt(20)).FilterBitmask(), false)
	bitmask := make([]uint64, (n+63)>>6)
	if allocs := testing.AllocsPerRun(50, func() {
		if _, err := maskPlan.FilterBitmaskInto(bitmask, fBatch); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("FilterBitmaskInto allocs = %v, want 0", allocs)
	}

	projI := compileTestPlan(t, nil, dsl.ProjectI64(age.Add(salary)), false)
	outI := make([]int64, n)
	if allocs := testing.AllocsPerRun(50, func() {
		if _, err := projI.ProjectInt64Into(outI, nil, batch); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("ProjectInt64Into allocs = %v, want 0", allocs)
	}

	projF := compileTestPlan(t, nil, dsl.ProjectF64(val.Mul(2.0)), false)
	outF := make([]float64, n)
	vfBatch := dsl.NewBatch(n).SetFloat64(0, floats)
	if allocs := testing.AllocsPerRun(50, func() {
		if _, err := projF.ProjectFloat64Into(outF, nil, vfBatch); err != nil {
			t.Fatal(err)
		}
	}); allocs != 0 {
		t.Fatalf("ProjectFloat64Into allocs = %v, want 0", allocs)
	}
}

func TestConcurrentPlanSafety(t *testing.T) {
	const n = 4096
	ages := make([]int64, n)
	salaries := make([]int64, n)
	var wantSum int64
	var wantCnt uint64
	for i := range n {
		ages[i] = int64(i % 65)
		salaries[i] = int64(i * 3)
		if ages[i] > 25 {
			wantCnt++
			wantSum += salaries[i]
		}
	}

	age := dsl.Int64("age")
	salary := dsl.Int64("salary")
	plan := compileTestPlan(t, nil, dsl.Where(age.Gt(25)).Sum(salary), false)
	ageSlot, _ := plan.ColumnSlot("age")
	salSlot, _ := plan.ColumnSlot("salary")

	const goroutines = 8
	const iters = 32
	var wg sync.WaitGroup
	errCh := make(chan error, goroutines)
	for range goroutines {
		wg.Add(1)
		go func() {
			defer wg.Done()
			scratch := dsl.NewScratch(0)
			batch := dsl.NewBatch(n).SetInt64(ageSlot, ages).SetInt64(salSlot, salaries)
			for range iters {
				res, err := plan.EvalInto(scratch, batch)
				if err != nil {
					errCh <- err
					return
				}
				if res.Count != wantCnt || res.SumI64 != wantSum {
					errCh <- errors.New("concurrent result mismatch")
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

func TestExplainAndErrors(t *testing.T) {
	age := dsl.Int64("age")
	salary := dsl.Int64("salary")
	rate := dsl.Float64("rate")

	plan := compileTestPlan(t, nil, dsl.Where(age.Gt(20)).Sum(salary), false)
	exp := plan.Explain()
	if exp == "" || !strings.Contains(exp, "DSL Plan:") || !strings.Contains(exp, "age") || !strings.Contains(exp, "salary") || !strings.Contains(exp, "Sink:") {
		t.Fatalf("unexpected Explain output:\n%s", exp)
	}

	// Type mismatch: int64 + float64 column
	if _, err := dsl.NewQuery().Sum(age.Add(rate)).Compile(); err == nil {
		t.Fatal("expected compile error for int64 + float64")
	}
	// DivConst(0)
	if _, err := dsl.NewQuery().Sum(age.DivConst(0)).Compile(); err == nil {
		t.Fatal("expected compile error for DivConst(0)")
	}
	// Where with ProjectI64
	if _, err := dsl.Where(age.Gt(0)).ProjectI64(salary).Compile(); err == nil {
		t.Fatal("expected compile error for Where + ProjectI64")
	}
	// Empty Aggregate
	if _, err := dsl.NewQuery().Aggregate().Compile(); err == nil {
		t.Fatal("expected compile error for empty Aggregate")
	}
	// Column name reused with conflicting types
	badAge := dsl.Float64("age")
	if _, err := dsl.Where(age.Gt(0).And(badAge.Gt(0.0))).Count().Compile(); err == nil {
		t.Fatal("expected compile error for conflicting column types")
	}
	// GroupBy with conflicting value expressions
	country := dsl.Int64("country")
	if _, err := dsl.GroupBy(country).Aggregate(dsl.Sum(age), dsl.Max(salary)).Compile(); err == nil {
		t.Fatal("expected compile error for GroupBy with two distinct value expressions")
	}
}
