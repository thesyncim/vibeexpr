package exprjit

import (
	"fmt"
	"math"
	"math/rand/v2"
	"testing"
)

func TestCompiledInt128NativeParityAndZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewPCG(20261229, 128001))
	const rows = 512
	col := make([]Int128, rows)
	nulls := make([]uint64, (rows+63)>>6)
	for i := range rows {
		col[i] = Int128{Lo: rng.Uint64(), Hi: int64(rng.IntN(16) - 8)}
		if i%17 == 0 {
			nulls[i>>6] |= 1 << uint(i&63)
		}
	}
	col[0] = Int128{Lo: 0, Hi: math.MinInt64}
	col[1] = Int128{Lo: ^uint64(0), Hi: math.MaxInt64}
	col[2] = Int128{Lo: ^uint64(0), Hi: 0}
	col[3] = Int128{Lo: 0, Hi: 1}
	col[4] = Int128{Lo: 0, Hi: 0}
	col[5] = Int128{Lo: ^uint64(0), Hi: -1}

	ops := []Int128Op{Int128OpNone, Int128OpEq, Int128OpNe, Int128OpLt, Int128OpLe, Int128OpGt, Int128OpGe, Int128OpBetween}
	sinks := []SinkKind{SinkCount, SinkSumI64, SinkMinMaxSumCount, SinkFilterIndices, SinkFilterBitmask, SinkHashGroupSum}

	for _, unsigned := range []bool{false, true} {
		for _, op := range ops {
			for _, sink := range sinks {
				q := Int128Query{Op: op, Unsigned: unsigned, Sink: sink}
				cp, err := CompileInt128(q)
				if err != nil {
					t.Fatalf("CompileInt128(%+v): %v", q, err)
				}
				if NativeJITSupported() && !cp.IsNative() {
					cp.Release()
					t.Fatalf("expected native JIT for %+v", q)
				}
				for _, withNull := range []bool{false, true} {
					makeIn := func() Int128Input {
						in := Int128Input{
							RowCount:  rows,
							RowBase:   7,
							Col:       col,
							ColNoNull: !withNull,
							ParamA:    col[3],
							ParamB:    col[1],
						}
						if withNull {
							in.Nulls = nulls
						}
						if sink == SinkFilterIndices {
							in.OutIndices = make([]uint32, rows)
						}
						if sink == SinkFilterBitmask {
							in.OutBitmask = make([]uint64, (rows+63)>>6)
						}
						if sink == SinkHashGroupSum {
							in.HashKeys = make([]Int128, 1024)
							in.HashSums = make([]Int128, 1024)
							in.HashCounts = make([]uint64, 1024)
							in.HashTouched = make([]uint32, 1024)
						}
						return in
					}
					inGot, inWant := makeIn(), makeIn()
					var got, want Int128Result
					if err := cp.Eval(&inGot, &got); err != nil {
						cp.Release()
						t.Fatalf("native eval %+v null=%t: %v", q, withNull, err)
					}
					if err := EvalInt128Fallback(q, &inWant, &want); err != nil {
						cp.Release()
						t.Fatalf("fallback eval %+v null=%t: %v", q, withNull, err)
					}
					if got != want {
						cp.Release()
						t.Fatalf("Int128 mismatch %+v null=%t: got=%+v want=%+v", q, withNull, got, want)
					}
					if sink == SinkFilterIndices {
						for i := range int(want.Count) {
							if inGot.OutIndices[i] != inWant.OutIndices[i] {
								cp.Release()
								t.Fatalf("Int128 idx[%d] mismatch %+v", i, q)
							}
						}
					}
					if sink == SinkFilterBitmask {
						for w := range len(inWant.OutBitmask) {
							if inGot.OutBitmask[w] != inWant.OutBitmask[w] {
								cp.Release()
								t.Fatalf("Int128 bitmask[%d] mismatch %+v", w, q)
							}
						}
					}
					if sink == SinkHashGroupSum {
						for s := range len(inWant.HashCounts) {
							if inGot.HashCounts[s] != inWant.HashCounts[s] ||
								(inWant.HashCounts[s] > 0 && (inGot.HashKeys[s] != inWant.HashKeys[s] || inGot.HashSums[s] != inWant.HashSums[s])) {
								cp.Release()
								t.Fatalf("Int128 hash slot %d mismatch %+v", s, q)
							}
						}
					}
				}
				if op == Int128OpBetween && sink == SinkMinMaxSumCount && !unsigned {
					inZ := Int128Input{RowCount: rows, Col: col, ColNoNull: true, ParamA: col[4], ParamB: col[1]}
					allocs := testing.AllocsPerRun(50, func() {
						var r Int128Result
						if err := cp.Eval(&inZ, &r); err != nil {
							t.Fatal(err)
						}
					})
					if allocs != 0 {
						cp.Release()
						t.Fatalf("CompiledInt128.Eval allocated %v/op, want 0", allocs)
					}
				}
				cp.Release()
			}
		}
	}
}

func TestCompiledStrView16NativeParityAndZeroAlloc(t *testing.T) {
	const rows = 512
	var arena StringArena
	col := make([]StringView16, rows)
	nulls := make([]uint64, (rows+63)>>6)
	seeds := []string{
		"", "a", "a\x00", "a\x00\x00", "abcd", "abcde", "abcdefghijkl",
		"abcdefghijklm", "abcdefghijkl_longer_suffix_1", "abcdefghijkl_longer_suffix_2",
		"prefix_match_inline", "prefix_match_arena_very_long_string_payload_0123456789",
		"utf8_café_naïve_🚀", "zz", "zzzzzzzzzzzzz",
	}
	for i := range rows {
		s := seeds[i%len(seeds)]
		if i%5 == 0 {
			s = fmt.Sprintf("order_%04d_payload_%d", i%17, i)
		}
		col[i] = arena.AppendString(s)
		if i%13 == 0 {
			nulls[i>>6] |= 1 << uint(i&63)
		}
	}
	targets := [][]byte{
		{}, []byte("a"), []byte("a\x00"), []byte("abcd"), []byte("abcdefghijkl"),
		[]byte("abcdefghijklm"), []byte("order_0003"), []byte("prefix_match_"),
		[]byte("utf8_café"),
	}
	ops := []StrView16Op{StrOpEq, StrOpNe, StrOpLt, StrOpLe, StrOpGt, StrOpGe, StrOpPrefix}
	sinks := []SinkKind{SinkCount, SinkFilterIndices, SinkFilterBitmask}

	for _, op := range ops {
		for _, sink := range sinks {
			cp, err := CompileStrView16(StrView16Query{Op: op, Sink: sink})
			if err != nil {
				t.Fatalf("CompileStrView16(%v,%v): %v", op, sink, err)
			}
			if NativeJITSupported() && !cp.IsNative() {
				cp.Release()
				t.Fatalf("expected native JIT for StrView16(%v,%v)", op, sink)
			}
			for _, tgt := range targets {
				for _, withNull := range []bool{false, true} {
					makeIn := func() StrView16Input {
						in := StrView16Input{
							RowCount:  rows,
							RowBase:   3,
							Col:       col,
							Arena:     arena.Bytes(),
							ColNoNull: !withNull,
							Target:    tgt,
						}
						if withNull {
							in.Nulls = nulls
						}
						if sink == SinkFilterIndices {
							in.OutIndices = make([]uint32, rows)
						}
						if sink == SinkFilterBitmask {
							in.OutBitmask = make([]uint64, (rows+63)>>6)
						}
						return in
					}
					inGot, inWant := makeIn(), makeIn()
					var got, want EvalResult
					if err := cp.Eval(&inGot, &got); err != nil {
						cp.Release()
						t.Fatalf("native StrView16 eval op=%v sink=%v tgt=%q null=%t: %v", op, sink, tgt, withNull, err)
					}
					if err := EvalStrView16Fallback(StrView16Query{Op: op, Sink: sink}, &inWant, &want); err != nil {
						cp.Release()
						t.Fatalf("fallback StrView16 eval: %v", err)
					}
					if got.Count != want.Count {
						cp.Release()
						t.Fatalf("StrView16 count mismatch op=%v sink=%v tgt=%q null=%t: got=%d want=%d", op, sink, tgt, withNull, got.Count, want.Count)
					}
					if sink == SinkFilterIndices {
						for i := range int(want.Count) {
							if inGot.OutIndices[i] != inWant.OutIndices[i] {
								cp.Release()
								t.Fatalf("StrView16 idx[%d] mismatch op=%v tgt=%q", i, op, tgt)
							}
						}
					}
					if sink == SinkFilterBitmask {
						for w := range len(inWant.OutBitmask) {
							if inGot.OutBitmask[w] != inWant.OutBitmask[w] {
								cp.Release()
								t.Fatalf("StrView16 bitmask[%d] mismatch op=%v tgt=%q", w, op, tgt)
							}
						}
					}
				}
			}
			if op == StrOpPrefix && sink == SinkCount {
				inZ := StrView16Input{RowCount: rows, Col: col, Arena: arena.Bytes(), ColNoNull: true, Target: []byte("order_0003")}
				allocs := testing.AllocsPerRun(50, func() {
					var r EvalResult
					if err := cp.Eval(&inZ, &r); err != nil {
						t.Fatal(err)
					}
				})
				if allocs != 0 {
					cp.Release()
					t.Fatalf("CompiledStrView16.Eval allocated %v/op, want 0", allocs)
				}
			}
			// OOB arena descriptor must fail closed with ErrBounds.
			if op == StrOpEq && sink == SinkCount {
				bad := []StringView16{{Len: 32, Prefix: 0x61626364, Tail: uint64(len(arena.Bytes())) + 10}}
				inBad := StrView16Input{RowCount: 1, Col: bad, Arena: arena.Bytes(), ColNoNull: true, Target: []byte("abcd_longer_than_twelve_bytes_xx")}
				var r EvalResult
				if err := cp.Eval(&inBad, &r); err != ErrBounds {
					cp.Release()
					t.Fatalf("expected ErrBounds on OOB arena descriptor, got %v", err)
				}
			}
			cp.Release()
		}
	}
}

func BenchmarkInt128AndStrView16(b *testing.B) {
	const rows = 65536
	rng := rand.New(rand.NewPCG(77, 88))
	col128 := make([]Int128, rows)
	for i := range rows {
		col128[i] = Int128{Lo: rng.Uint64(), Hi: int64(rng.IntN(1000) - 500)}
	}
	lo, hi := Int128{Hi: -100}, Int128{Hi: 100}
	cp128, err := CompileInt128(Int128Query{Op: Int128OpBetween, Sink: SinkMinMaxSumCount})
	if err != nil {
		b.Fatal(err)
	}
	defer cp128.Release()
	in128 := Int128Input{RowCount: rows, Col: col128, ColNoNull: true, ParamA: lo, ParamB: hi}
	b.Run("Int128_Between_MinMaxSumCount_64k", func(b *testing.B) {
		b.SetBytes(int64(rows * 16))
		b.ReportAllocs()
		for b.Loop() {
			var r Int128Result
			if err := cp128.Eval(&in128, &r); err != nil {
				b.Fatal(err)
			}
			benchSinkI64 = int64(r.Count)
		}
	})

	cpUUIDGrp, err := CompileInt128(Int128Query{Op: Int128OpNone, Unsigned: true, Sink: SinkHashGroupSum})
	if err != nil {
		b.Fatal(err)
	}
	defer cpUUIDGrp.Release()
	uuidCol := make([]Int128, rows)
	for i := range rows {
		uuidCol[i] = Int128{Lo: uint64(i & 255), Hi: int64(i & 255)}
	}
	inGrp := Int128Input{
		RowCount: rows, Col: uuidCol, ColNoNull: true,
		HashKeys: make([]Int128, 1024), HashSums: make([]Int128, 1024),
		HashCounts: make([]uint64, 1024), HashTouched: make([]uint32, 1024),
	}
	b.Run("UUID_HashGroupSum_256g_64k", func(b *testing.B) {
		b.SetBytes(int64(rows * 16))
		b.ReportAllocs()
		for b.Loop() {
			clear(inGrp.HashCounts)
			var r Int128Result
			if err := cpUUIDGrp.Eval(&inGrp, &r); err != nil {
				b.Fatal(err)
			}
			benchSinkI64 = int64(r.HashGroups)
		}
	})

	var arena StringArena
	svCol := make([]StringView16, rows)
	for i := range rows {
		svCol[i] = arena.AppendString(fmt.Sprintf("tenant_%03d", i&511))
	}
	cpSV, err := CompileStrView16(StrView16Query{Op: StrOpPrefix, Sink: SinkCount})
	if err != nil {
		b.Fatal(err)
	}
	defer cpSV.Release()
	inSV := StrView16Input{RowCount: rows, Col: svCol, Arena: arena.Bytes(), ColNoNull: true, Target: []byte("tenant_042")}
	b.Run("StrView16_InlinePrefix_Count_64k", func(b *testing.B) {
		b.SetBytes(int64(rows * 16))
		b.ReportAllocs()
		for b.Loop() {
			var r EvalResult
			if err := cpSV.Eval(&inSV, &r); err != nil {
				b.Fatal(err)
			}
			benchSinkI64 = int64(r.Count)
		}
	})
}
