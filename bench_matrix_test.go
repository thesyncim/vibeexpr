package exprjit

import (
	"fmt"
	"math"
	"sync"
	"testing"
)

// Benchmark sinks prevent dead-code elimination of baseline Go loops.
var (
	benchSinkI64 int64
	benchSinkU64 uint64
)

func fillPseudoRandomCols(n int, seed uint64) (c0, c1, c2 []int64) {
	c0 = make([]int64, n)
	c1 = make([]int64, n)
	c2 = make([]int64, n)
	x := seed
	next := func() int64 {
		x = HashMix64(x + 0x9e3779b97f4a7c15)
		return int64(x%1000) - 500
	}
	for i := range n {
		c0[i] = next()
		c1[i] = next()
		c2[i] = next()
	}
	return
}

func fillNullBitmap(n int, pctX10 int, seed uint64) []uint64 {
	if pctX10 <= 0 {
		return nil
	}
	words := (n + 63) >> 6
	bm := make([]uint64, words)
	x := seed
	for r := range n {
		x = HashMix64(x + 1)
		if int(x%1000) < pctX10 {
			bm[r>>6] |= uint64(1) << uint(r&63)
		}
	}
	return bm
}

// BenchmarkMatrixBatchSize compares handwritten Go vs verified JIT across batch sizes 1..1M.
func BenchmarkMatrixBatchSize(b *testing.B) {
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	// SELECT SUM(c1) WHERE c0 > $0
	var bld Builder
	bld.Reset(2)
	c0 := bld.Col(0)
	p0 := bld.ParamI64(0)
	gt := bld.Binary(OpGt, c0, p0)
	c1 := bld.Col(1)
	prog, err := bld.Program(SinkSumI64, gt, c1)
	if err != nil {
		b.Fatal(err)
	}
	cp, err := cache.Compile(&prog)
	if err != nil {
		b.Fatal(err)
	}
	defer cp.Release()

	for _, rows := range []int{1, 16, 64, 256, 1024, 16384, 1 << 20} {
		col0, col1, _ := fillPseudoRandomCols(rows, 42)
		in := EvalInput{RowCount: rows}
		in.Cols[0] = col0
		in.Cols[1] = col1
		in.ParamsI64[0] = 0

		b.Run(fmt.Sprintf("JIT/rows=%d", rows), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var res EvalResult
				if err := cp.Eval(&in, &res); err != nil {
					b.Fatal(err)
				}
				benchSinkI64 = res.Sum
				benchSinkU64 = res.Count
			}
		})
		b.Run(fmt.Sprintf("Go/rows=%d", rows), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var sum int64
				var cnt uint64
				for r := range rows {
					if col0[r] > 0 {
						sum += col1[r]
						cnt++
					}
				}
				benchSinkI64 = sum
				benchSinkU64 = cnt
			}
		})
	}
}

// BenchmarkMatrixNullDensity measures adaptive per-sub-block NULL dispatch across 0%..50%.
func BenchmarkMatrixNullDensity(b *testing.B) {
	const rows = 65536
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	col0, col1, _ := fillPseudoRandomCols(rows, 99)
	var bld Builder
	bld.Reset(2)
	c0 := bld.Col(0)
	p0 := bld.ParamI64(0)
	gt := bld.Binary(OpGt, c0, p0)
	c1 := bld.Col(1)
	prog, err := bld.Program(SinkSumI64, gt, c1)
	if err != nil {
		b.Fatal(err)
	}
	cp, err := cache.Compile(&prog)
	if err != nil {
		b.Fatal(err)
	}
	defer cp.Release()

	for _, tc := range []struct {
		name   string
		pctX10 int
		hint   uint8
	}{
		{"0pct_no_bitmap", 0, 0},
		{"0pct_allzero_bitmap", 0, 0},
		{"0pct_hint_mask", 0, 0x3},
		{"0.1pct", 1, 0},
		{"1pct", 10, 0},
		{"10pct", 100, 0},
		{"50pct", 500, 0},
	} {
		in := EvalInput{RowCount: rows, ColNoNullMask: tc.hint}
		in.Cols[0] = col0
		in.Cols[1] = col1
		in.ParamsI64[0] = 0
		if tc.name == "0pct_allzero_bitmap" || tc.name == "0pct_hint_mask" {
			in.ColNulls[0] = make([]uint64, (rows+63)>>6)
			in.ColNulls[1] = make([]uint64, (rows+63)>>6)
		} else if tc.pctX10 > 0 {
			in.ColNulls[0] = fillNullBitmap(rows, tc.pctX10, 1234)
		}
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var res EvalResult
				if err := cp.Eval(&in, &res); err != nil {
					b.Fatal(err)
				}
				benchSinkI64 = res.Sum
			}
		})
	}
}

// BenchmarkMatrixSelectivity measures SinkMinMaxSumCount and SinkFilterIndices across 0%..100%.
func BenchmarkMatrixSelectivity(b *testing.B) {
	const rows = 65536
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	col0, col1, _ := fillPseudoRandomCols(rows, 7)
	outIdx := make([]uint32, rows)

	var bMM, bFI Builder
	bMM.Reset(2)
	c0 := bMM.Col(0)
	p0 := bMM.ParamI64(0)
	gt := bMM.Binary(OpGt, c0, p0)
	c1 := bMM.Col(1)
	progMM, _ := bMM.Program(SinkMinMaxSumCount, gt, c1)
	cpMM, err := cache.Compile(&progMM)
	if err != nil {
		b.Fatal(err)
	}
	defer cpMM.Release()

	bFI.Reset(1)
	f0 := bFI.Col(0)
	fp0 := bFI.ParamI64(0)
	fgt := bFI.Binary(OpGt, f0, fp0)
	progFI, _ := bFI.Program(SinkFilterIndices, fgt, -1)
	cpFI, err := cache.Compile(&progFI)
	if err != nil {
		b.Fatal(err)
	}
	defer cpFI.Release()

	// Values span [-500, 499].
	for _, tc := range []struct {
		name string
		thr  int64
	}{
		{"0pct", 1000},
		{"1pct", 489},
		{"10pct", 399},
		{"50pct", 0},
		{"100pct", -1000},
	} {
		inMM := EvalInput{RowCount: rows}
		inMM.Cols[0] = col0
		inMM.Cols[1] = col1
		inMM.ParamsI64[0] = tc.thr
		b.Run("MinMaxSumCount/"+tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var res EvalResult
				if err := cpMM.Eval(&inMM, &res); err != nil {
					b.Fatal(err)
				}
				benchSinkI64 = res.Sum ^ res.Min ^ res.Max
				benchSinkU64 = res.Count
			}
		})

		inFI := EvalInput{RowCount: rows, OutIndices: outIdx}
		inFI.Cols[0] = col0
		inFI.ParamsI64[0] = tc.thr
		b.Run("FilterIndices/"+tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var res EvalResult
				if err := cpFI.Eval(&inFI, &res); err != nil {
					b.Fatal(err)
				}
				benchSinkU64 = res.Count
			}
		})
	}
}

// BenchmarkMatrixParamCache verifies zero recompilation overhead across rotating parameter values.
func BenchmarkMatrixParamCache(b *testing.B) {
	const rows = 16384
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	col0, col1, _ := fillPseudoRandomCols(rows, 55)
	var bld Builder
	bld.Reset(2)
	c0 := bld.Col(0)
	p0 := bld.ParamI64(0)
	gt := bld.Binary(OpGt, c0, p0)
	c1 := bld.Col(1)
	prog, _ := bld.Program(SinkSumI64, gt, c1)
	cp, err := cache.Compile(&prog)
	if err != nil {
		b.Fatal(err)
	}
	defer cp.Release()

	in := EvalInput{RowCount: rows}
	in.Cols[0] = col0
	in.Cols[1] = col1
	b.Run("ParamCompileOnce_64Values", func(b *testing.B) {
		b.ReportAllocs()
		i := int64(0)
		for b.Loop() {
			in.ParamsI64[0] = (i & 63) * 10 - 320
			i++
			var res EvalResult
			if err := cp.Eval(&in, &res); err != nil {
				b.Fatal(err)
			}
			benchSinkI64 = res.Sum
		}
		if cache.EntryCount() != 1 {
			b.Fatalf("expected 1 cache entry, got %d", cache.EntryCount())
		}
	})
}

// BenchmarkMatrixMultiAgg compares fused single-pass SinkMultiAgg vs handwritten Go.
func BenchmarkMatrixMultiAgg(b *testing.B) {
	const rows = 65536
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	col0, col1, col2 := fillPseudoRandomCols(rows, 314)
	var bld Builder
	bld.Reset(3)
	c0 := bld.Col(0)
	p0 := bld.ParamI64(0)
	gt := bld.Binary(OpGt, c0, p0)
	c1 := bld.Col(1)
	c2 := bld.Col(2)
	bld.AddAgg(AggCount, -1)
	bld.AddAgg(AggSumI64, c1)
	bld.AddAgg(AggMinI64, c2)
	bld.AddAgg(AggMaxI64, c2)
	prog, _ := bld.Program(SinkMultiAgg, gt, -1)
	cp, err := cache.Compile(&prog)
	if err != nil {
		b.Fatal(err)
	}
	defer cp.Release()

	in := EvalInput{RowCount: rows}
	in.Cols[0] = col0
	in.Cols[1] = col1
	in.Cols[2] = col2
	in.ParamsI64[0] = 0

	b.Run("JIT_MultiAgg", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			var res EvalResult
			if err := cp.Eval(&in, &res); err != nil {
				b.Fatal(err)
			}
			benchSinkI64 = res.AggResults[1].SumI64 ^ res.AggResults[2].MinI64 ^ res.AggResults[3].MaxI64
			benchSinkU64 = res.AggResults[0].Count
		}
	})
	b.Run("Go_MultiAgg", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			var cnt uint64
			var sum int64
			mn, mx := int64(math.MaxInt64), int64(math.MinInt64)
			for r := range rows {
				if col0[r] > 0 {
					cnt++
					sum += col1[r]
					v := col2[r]
					if v < mn {
						mn = v
					}
					if v > mx {
						mx = v
					}
				}
			}
			benchSinkI64 = sum ^ mn ^ mx
			benchSinkU64 = cnt
		}
	})
}

// BenchmarkMatrixCacheConcurrent measures warm sharded CodeCache lookup throughput across goroutines.
func BenchmarkMatrixCacheConcurrent(b *testing.B) {
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	var progs [16]Program
	for i := range progs {
		var bld Builder
		bld.Reset(2)
		c0 := bld.Col(0)
		k := bld.ConstI64(int64(i))
		gt := bld.Binary(OpGt, c0, k)
		c1 := bld.Col(1)
		p, _ := bld.Program(SinkSumI64, gt, c1)
		progs[i] = p
		cp, err := cache.Compile(&progs[i])
		if err != nil {
			b.Fatal(err)
		}
		cp.Release()
	}

	b.ResetTimer()
	var wg sync.WaitGroup
	b.RunParallel(func(pb *testing.PB) {
		_ = wg
		idx := 0
		for pb.Next() {
			cp, err := cache.Compile(&progs[idx&15])
			if err != nil {
				b.Fatal(err)
			}
			cp.Release()
			idx++
		}
	})
}
