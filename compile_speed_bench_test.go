package exprjit

import (
	"errors"
	"math"
	"testing"
)

type oracleTestCase struct {
	name string
	prog *Program
}

func oracleTestPrograms() []oracleTestCase {
	out := append(oracleScalarTestPrograms(), oracleGroupTestPrograms()...)
	return append(out, oracleDelegatedTestPrograms()...)
}

func oracleScalarTestPrograms() []oracleTestCase {
	return []oracleTestCase{
		{
			name: "Count_InBitset64_ParamI64",
			prog: &Program{
				NumCols: 1,
				Nodes: []Node{
					ColRef(0),
					InBitset64(0, 0, 0x8000_0000_0000_0055),
					ParamI64(0),
					Binary(OpGt, 0, 2),
					Binary(OpAnd, 1, 3),
				},
				FilterNode: 4,
				ValueNode:  -1,
				Sink:       SinkCount,
			},
		},
		{
			name: "SumI64_Arith_ParamI64",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(0),
					ColRef(1),
					ParamI64(1),
					Binary(OpAdd, 0, 1),
					Binary(OpGe, 0, 2),
				},
				FilterNode: 4,
				ValueNode:  3,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "MinMaxSumCount_I64",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(0),
					ColRef(1),
					ConstI64(-10),
					Binary(OpGt, 0, 2),
				},
				FilterNode: 3,
				ValueNode:  1,
				Sink:       SinkMinMaxSumCount,
			},
		},
		{
			name: "SumF64_Strict_ParamF64",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					F64ColRef(0),
					F64ColRef(1),
					ParamF64(0),
					Binary(OpF64Add, 0, 1),
					Binary(OpF64Gt, 0, 2),
				},
				FilterNode: 4,
				ValueNode:  3,
				Sink:       SinkSumF64,
				FloatMode:  FloatStrict,
			},
		},
		{
			name: "SumF64_Fast",
			prog: &Program{
				NumCols: 1,
				Nodes: []Node{
					F64ColRef(0),
					F64Const(0.0),
					Binary(OpF64Ge, 0, 1),
				},
				FilterNode: 2,
				ValueNode:  0,
				Sink:       SinkSumF64,
				FloatMode:  FloatFast,
			},
		},
		{
			name: "MinMaxSumCountF64",
			prog: &Program{
				NumCols: 1,
				Nodes: []Node{
					F64ColRef(0),
					F64Const(-1.0),
					Binary(OpF64Ne, 0, 1),
				},
				FilterNode: 2,
				ValueNode:  0,
				Sink:       SinkMinMaxSumCountF64,
			},
		},
		{
			name: "FilterIndices_MultiInBitset64",
			prog: &Program{
				NumCols: 1,
				Nodes: []Node{
					ColRef(0),
					InBitset64(0, -10, 0x00FF),
					InBitset64(0, 60, 0x00AA),
					Binary(OpOr, 1, 2),
				},
				FilterNode: 3,
				ValueNode:  -1,
				Sink:       SinkFilterIndices,
			},
		},
		{
			name: "FilterBitmask",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(0),
					ColRef(1),
					Binary(OpLt, 0, 1),
				},
				FilterNode: 2,
				ValueNode:  -1,
				Sink:       SinkFilterBitmask,
			},
		},
	}
}

func oracleGroupTestPrograms() []oracleTestCase {
	return []oracleTestCase{
		{
			name: "ProjectI64",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(0),
					ColRef(1),
					Binary(OpAdd, 0, 1),
				},
				FilterNode: -1,
				ValueNode:  2,
				Sink:       SinkProjectI64,
			},
		},
		{
			name: "ProjectF64",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					F64ColRef(0),
					F64ColRef(1),
					Binary(OpF64Mul, 0, 1),
				},
				FilterNode: -1,
				ValueNode:  2,
				Sink:       SinkProjectF64,
			},
		},
		{
			name: "GroupCodeSum",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(1),
					ConstI64(-50),
					Binary(OpGt, 0, 1),
				},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   0,
				MaxGroups:  16,
				Sink:       SinkGroupCodeSum,
			},
		},
		{
			name: "GroupCodeSumF64",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					F64ColRef(1),
				},
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   0,
				MaxGroups:  8,
				Sink:       SinkGroupCodeSumF64,
			},
		},
		{
			name: "GroupMinMaxSumCount",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(1),
					ConstI64(0),
					Binary(OpGe, 0, 1),
				},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   0,
				MaxGroups:  12,
				Sink:       SinkGroupMinMaxSumCount,
			},
		},
		{
			name: "HashGroupSum_1Col",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(1),
					ConstI64(0),
					Binary(OpGe, 0, 1),
				},
				FilterNode: 2,
				ValueNode:  0,
				GroupCol:   0,
				Sink:       SinkHashGroupSum,
			},
		},
		{
			name: "HashGroupSum_2Col",
			prog: &Program{
				NumCols: 3,
				Nodes: []Node{
					ColRef(2),
				},
				FilterNode:   -1,
				ValueNode:    0,
				GroupCol:     0,
				GroupCol2:    1,
				HasGroupCol2: true,
				Sink:         SinkHashGroupSum,
			},
		},
		{
			name: "HashGroupMinMaxSumCount",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(1),
				},
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   0,
				Sink:       SinkHashGroupMinMaxSumCount,
			},
		},
	}
}

func oracleDelegatedTestPrograms() []oracleTestCase {
	return []oracleTestCase{
		{
			name: "MultiAgg_Mixed",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(0),
					F64ColRef(1),
					ConstI64(0),
					Binary(OpGe, 0, 2),
				},
				FilterNode: 3,
				ValueNode:  -1,
				Sink:       SinkMultiAgg,
				Aggs: []AggSpec{
					{Op: AggCount, ValueNode: -1},
					{Op: AggSumI64, ValueNode: 0},
					{Op: AggMinI64, ValueNode: 0},
					{Op: AggMaxI64, ValueNode: 0},
					{Op: AggSumF64, ValueNode: 1},
					{Op: AggMinF64, ValueNode: 1},
					{Op: AggMaxF64, ValueNode: 1},
				},
			},
		},
		{
			name: "GroupMultiAgg",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(1),
				},
				FilterNode: -1,
				ValueNode:  -1,
				GroupCol:   0,
				MaxGroups:  8,
				Sink:       SinkGroupMultiAgg,
				Aggs: []AggSpec{
					{Op: AggCount, ValueNode: -1},
					{Op: AggSumI64, ValueNode: 0},
					{Op: AggMinI64, ValueNode: 0},
					{Op: AggMaxI64, ValueNode: 0},
				},
			},
		},
		{
			name: "HashGroupMultiAgg",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(1),
				},
				FilterNode: -1,
				ValueNode:  -1,
				GroupCol:   0,
				Sink:       SinkHashGroupMultiAgg,
				Aggs: []AggSpec{
					{Op: AggCount, ValueNode: -1},
					{Op: AggSumI64, ValueNode: 0},
					{Op: AggMinI64, ValueNode: 0},
					{Op: AggMaxI64, ValueNode: 0},
				},
			},
		},
		// Exotic / delegated paths ensure zero coverage regression.
		{
			name: "Delegated_BitsetLookup",
			prog: &Program{
				NumCols: 1,
				Nodes: []Node{
					ColRef(0),
					BitsetLookup(0),
				},
				FilterNode: 1,
				ValueNode:  -1,
				Sink:       SinkCount,
			},
		},
		{
			name: "Delegated_HashProbeExists",
			prog: &Program{
				NumCols: 1,
				Nodes: []Node{
					ColRef(0),
					HashProbeExists(0),
				},
				FilterNode: 1,
				ValueNode:  -1,
				Sink:       SinkCount,
			},
		},
		{
			name: "Delegated_TopKF64",
			prog: &Program{
				NumCols: 1,
				Nodes: []Node{
					F64ColRef(0),
				},
				FilterNode: -1,
				ValueNode:  0,
				Sink:       SinkTopKF64,
			},
		},
		{
			name: "Delegated_LargeMaxGroups",
			prog: &Program{
				NumCols: 2,
				Nodes: []Node{
					ColRef(1),
				},
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   0,
				MaxGroups:  512,
				Sink:       SinkGroupCodeSum,
			},
		},
	}
}

func TestVerifyAgainstOracleFastParity(t *testing.T) {
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	// Nil arguments must fail closed with ErrInvalidIR.
	var nilCP *CompiledProgram
	if err := nilCP.VerifyAgainstOracleFast(nil); !errors.Is(err, ErrInvalidIR) {
		t.Fatalf("nil receiver err = %v, want ErrInvalidIR", err)
	}

	for _, tc := range oracleTestPrograms() {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(tc.prog)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			cp, err := cache.Compile(tc.prog)
			if err != nil {
				t.Fatalf("Compile: %v", err)
			}
			defer cp.Release()

			if err := cp.VerifyAgainstOracle(vp); err != nil {
				t.Fatalf("VerifyAgainstOracle failed: %v", err)
			}
			if err := cp.VerifyAgainstOracleFast(vp); err != nil {
				t.Fatalf("VerifyAgainstOracleFast failed: %v", err)
			}
		})
	}

	// Deliberately mismatched oracle check must be rejected by both oracles.
	t.Run("RejectsMismatchedOracle", func(t *testing.T) {
		cases := []struct {
			name string
			a, b *Program
		}{
			{
				name: "Count",
				a: &Program{
					NumCols:    1,
					Nodes:      []Node{ColRef(0), ConstI64(0), Binary(OpGt, 0, 1)},
					FilterNode: 2, ValueNode: -1, Sink: SinkCount,
				},
				b: &Program{
					NumCols:    1,
					Nodes:      []Node{ColRef(0), ConstI64(7), Binary(OpGt, 0, 1)},
					FilterNode: 2, ValueNode: -1, Sink: SinkCount,
				},
			},
			{
				name: "SumI64",
				a: &Program{
					NumCols:    1,
					Nodes:      []Node{ColRef(0), ConstI64(1), Binary(OpAdd, 0, 1)},
					FilterNode: -1, ValueNode: 2, Sink: SinkSumI64,
				},
				b: &Program{
					NumCols:    1,
					Nodes:      []Node{ColRef(0), ConstI64(2), Binary(OpAdd, 0, 1)},
					FilterNode: -1, ValueNode: 2, Sink: SinkSumI64,
				},
			},
			{
				name: "FilterBitmask",
				a: &Program{
					NumCols:    1,
					Nodes:      []Node{ColRef(0), ConstI64(0), Binary(OpGe, 0, 1)},
					FilterNode: 2, ValueNode: -1, Sink: SinkFilterBitmask,
				},
				b: &Program{
					NumCols:    1,
					Nodes:      []Node{ColRef(0), ConstI64(0), Binary(OpLt, 0, 1)},
					FilterNode: 2, ValueNode: -1, Sink: SinkFilterBitmask,
				},
			},
			{
				name: "ProjectI64",
				a: &Program{
					NumCols:    1,
					Nodes:      []Node{ColRef(0), ConstI64(3), Binary(OpAdd, 0, 1)},
					FilterNode: -1, ValueNode: 2, Sink: SinkProjectI64,
				},
				b: &Program{
					NumCols:    1,
					Nodes:      []Node{ColRef(0), ConstI64(4), Binary(OpAdd, 0, 1)},
					FilterNode: -1, ValueNode: 2, Sink: SinkProjectI64,
				},
			},
		}
		for _, tc := range cases {
			cp, err := cache.Compile(tc.a)
			if err != nil {
				t.Fatalf("%s Compile: %v", tc.name, err)
			}
			vpWrong, err := VerifyIR(tc.b)
			if err != nil {
				cp.Release()
				t.Fatalf("%s VerifyIR: %v", tc.name, err)
			}
			legacyErr := cp.VerifyAgainstOracle(vpWrong)
			fastErr := cp.VerifyAgainstOracleFast(vpWrong)
			cp.Release()
			if legacyErr == nil {
				t.Fatalf("%s: expected VerifyAgainstOracle to reject wrong oracle", tc.name)
			}
			if fastErr == nil {
				t.Fatalf("%s: expected VerifyAgainstOracleFast to reject wrong oracle", tc.name)
			}
		}
	})
}

func TestVerifyAgainstOracleFastZeroAllocs(t *testing.T) {
	if raceEnabled {
		t.Skip("allocation count check requires non-race build")
	}
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	for _, tc := range oracleTestPrograms() {
		vp, err := VerifyIR(tc.prog)
		if err != nil {
			t.Fatalf("%s VerifyIR: %v", tc.name, err)
		}
		if !canUseOracleFast(vp) {
			continue
		}
		cp, err := cache.Compile(tc.prog)
		if err != nil {
			t.Fatalf("%s Compile: %v", tc.name, err)
		}
		// Warm pooled arena.
		if err := cp.VerifyAgainstOracleFast(vp); err != nil {
			cp.Release()
			t.Fatalf("%s warmup: %v", tc.name, err)
		}
		allocs := testing.AllocsPerRun(50, func() {
			if err := cp.VerifyAgainstOracleFast(vp); err != nil {
				t.Fatalf("%s VerifyAgainstOracleFast: %v", tc.name, err)
			}
		})
		cp.Release()
		if allocs != 0 {
			t.Fatalf("%s: VerifyAgainstOracleFast allocated %.2f allocs/run, want 0", tc.name, allocs)
		}
	}
}

func makeDedupBatch64() []*Program {
	unique := make([]*Program, 16)
	for i := range unique {
		switch i % 4 {
		case 0:
			unique[i] = &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), ConstI64(int64(i * 5)), Binary(OpGt, 0, 1)},
				FilterNode: 2,
				ValueNode:  0,
				Sink:       SinkSumI64,
			}
		case 1:
			unique[i] = &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), ConstI64(int64(i * 3)), Binary(OpGe, 0, 1)},
				FilterNode: 2,
				ValueNode:  -1,
				Sink:       SinkCount,
			}
		case 2:
			unique[i] = &Program{
				NumCols:    1,
				Nodes:      []Node{F64ColRef(0), F64Const(float64(i) * 0.5), Binary(OpF64Gt, 0, 1)},
				FilterNode: 2,
				ValueNode:  0,
				Sink:       SinkSumF64,
			}
		default:
			unique[i] = &Program{
				NumCols:    1,
				Nodes:      []Node{ColRef(0), ConstI64(int64(i + 1)), Binary(OpAdd, 0, 1)},
				FilterNode: -1,
				ValueNode:  2,
				Sink:       SinkProjectI64,
			}
		}
	}
	progs := make([]*Program, 64)
	for i := range progs {
		// Copy struct so duplicates are distinct pointers with identical structure.
		src := unique[i%16]
		nodes := make([]Node, len(src.Nodes))
		copy(nodes, src.Nodes)
		cp := *src
		cp.Nodes = nodes
		progs[i] = &cp
	}
	return progs
}

func TestCompileBatchFastDedupAndParity(t *testing.T) {
	if _, err := CompileBatchFast(nil, makeDedupBatch64()[:1]); !errors.Is(err, ErrInvalidIR) {
		t.Fatalf("nil cache err = %v, want ErrInvalidIR", err)
	}
	cache := NewCodeCache(DefaultCodeCacheBytes)
	if cps, err := CompileBatchFast(cache, nil); err != nil || len(cps) != 0 {
		t.Fatalf("empty batch = (%v, %v), want (nil, nil)", cps, err)
	}
	if _, err := CompileBatchFast(cache, []*Program{nil}); !errors.Is(err, ErrInvalidIR) {
		t.Fatalf("nil program err = %v, want ErrInvalidIR", err)
	}

	progs := makeDedupBatch64()
	before := ExecMemoryStats()
	cps, err := CompileBatchFast(cache, progs)
	if err != nil {
		_ = cache.Close()
		t.Fatalf("CompileBatchFast: %v", err)
	}
	if len(cps) != len(progs) {
		_ = cache.Close()
		t.Fatalf("len(cps) = %d, want %d", len(cps), len(progs))
	}
	if NativeJITSupported() && cache.EntryCount() != 16 {
		_ = cache.Close()
		t.Fatalf("cache.EntryCount() = %d, want 16 deduplicated entries", cache.EntryCount())
	}

	// Build test inputs covering both int64 and float64 columns.
	const rows = 65
	i64Col := make([]int64, rows)
	f64Col := make([]float64, rows)
	outI64Got := make([]int64, rows)
	outI64Want := make([]int64, rows)
	outNullsGot := make([]uint64, 2)
	outNullsWant := make([]uint64, 2)
	for r := range rows {
		i64Col[r] = int64(r*3 - 30)
		f64Col[r] = float64(r)*0.75 - 10.0
	}

	// Close cache before releasing handles to verify shared slab ref-counting.
	if err := cache.Close(); err != nil {
		t.Fatalf("cache.Close: %v", err)
	}
	if NativeJITSupported() {
		mid := ExecMemoryStats()
		if mid.LiveBytes <= before.LiveBytes {
			t.Fatalf("expected shared slab to stay mapped after Close (before=%d mid=%d)", before.LiveBytes, mid.LiveBytes)
		}
	}

	for i, p := range progs {
		var inGot, inWant EvalInput
		inGot.RowCount = rows
		inWant.RowCount = rows
		if p.Sink == SinkSumF64 {
			inGot.F64Cols[0] = f64Col
			inWant.F64Cols[0] = f64Col
		} else {
			inGot.Cols[0] = i64Col
			inWant.Cols[0] = i64Col
		}
		if p.Sink == SinkProjectI64 {
			clear(outI64Got)
			clear(outI64Want)
			clear(outNullsGot)
			clear(outNullsWant)
			inGot.OutI64, inGot.OutNulls = outI64Got, outNullsGot
			inWant.OutI64, inWant.OutNulls = outI64Want, outNullsWant
		}
		var got, want EvalResult
		if err := cps[i].Eval(&inGot, &got); err != nil {
			t.Fatalf("handle %d Eval: %v", i, err)
		}
		if err := EvalInterpreted(p, &inWant, &want); err != nil {
			t.Fatalf("handle %d EvalInterpreted: %v", i, err)
		}
		if got.Count != want.Count || got.Sum != want.Sum || math.Float64bits(got.SumF64) != math.Float64bits(want.SumF64) {
			t.Fatalf("handle %d mismatch: got=%+v want=%+v", i, got, want)
		}
		if p.Sink == SinkProjectI64 {
			for r := range rows {
				if outI64Got[r] != outI64Want[r] {
					t.Fatalf("handle %d OutI64[%d] got=%d want=%d", i, r, outI64Got[r], outI64Want[r])
				}
			}
		}
		cps[i].Release()
		if NativeJITSupported() && i < len(cps)-1 {
			still := ExecMemoryStats()
			if still.LiveBytes <= before.LiveBytes {
				t.Fatalf("slab unmapped early at release %d", i)
			}
		}
	}
	if NativeJITSupported() {
		after := ExecMemoryStats()
		if after.LiveBytes > before.LiveBytes {
			t.Fatalf("LiveBytes leak after releasing all handles: before=%d after=%d", before.LiveBytes, after.LiveBytes)
		}
	}

	// Verify duplicate fallback handles (TopKF64) also work cleanly.
	fbCache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = fbCache.Close() }()
	topK := &Program{
		NumCols:    1,
		Nodes:      []Node{F64ColRef(0)},
		FilterNode: -1,
		ValueNode:  0,
		Sink:       SinkTopKF64,
	}
	fbCPs, err := CompileBatchFast(fbCache, []*Program{topK, topK, topK, topK})
	if err != nil {
		t.Fatalf("CompileBatchFast fallback: %v", err)
	}
	for _, h := range fbCPs {
		h.Release()
	}
}

func BenchmarkCompileSpeed(b *testing.B) {
	baseProg := &Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(0), ColRef(1), ConstI64(10), Binary(OpGt, 0, 2), Binary(OpAdd, 0, 1)},
		FilterNode: 3,
		ValueNode:  4,
		Sink:       SinkSumI64,
	}
	baseVP, err := VerifyIR(baseProg)
	if err != nil {
		b.Fatal(err)
	}
	batch64 := makeDedupBatch64()

	b.Run("LegacyColdCompile", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			c := NewCodeCache(DefaultCodeCacheBytes)
			cp, err := c.Compile(baseProg)
			if err != nil {
				b.Fatal(err)
			}
			cp.Release()
			_ = c.Close()
		}
	})

	b.Run("FastOracleCold/Legacy_VerifyAgainstOracle", func(b *testing.B) {
		c := NewCodeCache(DefaultCodeCacheBytes)
		defer func() { _ = c.Close() }()
		cp, err := c.Compile(baseProg)
		if err != nil {
			b.Fatal(err)
		}
		defer cp.Release()
		b.ReportAllocs()
		b.ResetTimer()
		for b.Loop() {
			if err := cp.VerifyAgainstOracle(baseVP); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("FastOracleCold/Fast_VerifyAgainstOracleFast", func(b *testing.B) {
		c := NewCodeCache(DefaultCodeCacheBytes)
		defer func() { _ = c.Close() }()
		cp, err := c.Compile(baseProg)
		if err != nil {
			b.Fatal(err)
		}
		defer cp.Release()
		// Warm pool outside measurement window.
		if err := cp.VerifyAgainstOracleFast(baseVP); err != nil {
			b.Fatal(err)
		}
		b.ReportAllocs()
		b.ResetTimer()
		for b.Loop() {
			if err := cp.VerifyAgainstOracleFast(baseVP); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("BatchDedup64/Individual_64", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			c := NewCodeCache(DefaultCodeCacheBytes)
			for _, p := range batch64 {
				cp, err := c.Compile(p)
				if err != nil {
					b.Fatal(err)
				}
				cp.Release()
			}
			_ = c.Close()
		}
	})

	b.Run("BatchDedup64/CompileBatch_64_NoDedup", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			c := NewCodeCache(DefaultCodeCacheBytes)
			cps, err := c.CompileBatch(batch64...)
			if err != nil {
				b.Fatal(err)
			}
			for _, cp := range cps {
				cp.Release()
			}
			_ = c.Close()
		}
	})

	b.Run("BatchDedup64/CompileBatchFast_64_Dedup16x4", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			c := NewCodeCache(DefaultCodeCacheBytes)
			cps, err := CompileBatchFast(c, batch64)
			if err != nil {
				b.Fatal(err)
			}
			for _, cp := range cps {
				cp.Release()
			}
			_ = c.Close()
		}
	})

	b.Run("WarmCacheHit", func(b *testing.B) {
		c := NewCodeCache(DefaultCodeCacheBytes)
		defer func() { _ = c.Close() }()
		warm, err := c.Compile(baseProg)
		if err != nil {
			b.Fatal(err)
		}
		defer warm.Release()
		b.ReportAllocs()
		b.ResetTimer()
		for b.Loop() {
			cp, err := c.Compile(baseProg)
			if err != nil {
				b.Fatal(err)
			}
			cp.Release()
		}
	})
}
