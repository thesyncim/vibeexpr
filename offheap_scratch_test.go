package exprjit

import (
	"testing"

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
