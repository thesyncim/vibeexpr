package exprjit

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/thesyncim/vibemem"
)

type refGroupStats struct {
	count uint64
	sum   int64
	min   int64
	max   int64
}

func naiveGroupAgg(keys, vals []int64, keyNulls, valNulls []uint64) map[int64]refGroupStats {
	out := make(map[int64]refGroupStats)
	for i, k := range keys {
		w, b := i>>6, uint64(1)<<uint(i&63)
		if (len(keyNulls) > 0 && (keyNulls[w]&b) != 0) ||
			(len(valNulls) > 0 && (valNulls[w]&b) != 0) {
			continue
		}
		v := vals[i]
		st, ok := out[k]
		if !ok {
			out[k] = refGroupStats{count: 1, sum: v, min: v, max: v}
			continue
		}
		st.count++
		st.sum += v
		if v < st.min {
			st.min = v
		}
		if v > st.max {
			st.max = v
		}
		out[k] = st
	}
	return out
}

func assertRadixMatchesRef(t *testing.T, got RadixGroupAggResult, want map[int64]refGroupStats) {
	t.Helper()
	if got.NumGroups != len(want) {
		t.Fatalf("NumGroups=%d, want %d", got.NumGroups, len(want))
	}
	if len(got.Keys) != got.NumGroups ||
		len(got.Counts) != got.NumGroups ||
		len(got.Sums) != got.NumGroups ||
		len(got.Mins) != got.NumGroups ||
		len(got.Maxs) != got.NumGroups {
		t.Fatalf("mismatched result slice lengths: num=%d k=%d c=%d s=%d min=%d max=%d",
			got.NumGroups, len(got.Keys), len(got.Counts), len(got.Sums), len(got.Mins), len(got.Maxs))
	}
	seen := make(map[int64]struct{}, got.NumGroups)
	for i := range got.NumGroups {
		k := got.Keys[i]
		if _, dup := seen[k]; dup {
			t.Fatalf("duplicate output key %d at index %d", k, i)
		}
		seen[k] = struct{}{}
		w, ok := want[k]
		if !ok {
			t.Fatalf("unexpected output key %d", k)
		}
		if got.Counts[i] != w.count || got.Sums[i] != w.sum || got.Mins[i] != w.min || got.Maxs[i] != w.max {
			t.Fatalf("key %d mismatch: got (c=%d s=%d min=%d max=%d), want (c=%d s=%d min=%d max=%d)",
				k, got.Counts[i], got.Sums[i], got.Mins[i], got.Maxs[i], w.count, w.sum, w.min, w.max)
		}
	}
}

func makeRadixTestData(n, cardinality int, seed uint64, nullMode int) (keys, vals []int64, kNulls, vNulls []uint64) {
	keys = make([]int64, n)
	vals = make([]int64, n)
	if cardinality <= 0 {
		cardinality = 1
	}
	st := seed
	nextU64 := func() uint64 {
		st += 0x9e3779b97f4a7c15
		return HashMix64(st)
	}
	for i := range n {
		h := nextU64()
		switch cardinality {
		case 1:
			keys[i] = -42
		default:
			k := int64(h % uint64(cardinality))
			if h&1 != 0 {
				k = -k - 1
			}
			keys[i] = k
		}
		v := int64(nextU64())
		switch i & 127 {
		case 0:
			v = math.MinInt64
		case 1:
			v = math.MaxInt64
		case 2:
			v = 0
		case 3:
			v = -1
		}
		vals[i] = v
	}
	if n > 0 && nullMode > 0 {
		words := (n + 63) >> 6
		if nullMode == 1 || nullMode == 3 {
			kNulls = make([]uint64, words)
		}
		if nullMode == 2 || nullMode == 3 {
			vNulls = make([]uint64, words)
		}
		for w := range words {
			// Exercise all-null words, zero-null words, and mixed words.
			switch w % 7 {
			case 0:
				// Leave clean (0).
			case 3:
				if len(kNulls) > 0 {
					kNulls[w] = ^uint64(0)
				}
			case 5:
				if len(vNulls) > 0 {
					vNulls[w] = ^uint64(0)
				}
			default:
				if len(kNulls) > 0 {
					kNulls[w] = nextU64() & 0x0f0f0f0f0f0f0f0f
				}
				if len(vNulls) > 0 {
					vNulls[w] = nextU64() & 0xf0f0f0f0f0f0f0f0
				}
			}
		}
	}
	return keys, vals, kNulls, vNulls
}

func cloneRadixResult(r RadixGroupAggResult) RadixGroupAggResult {
	return RadixGroupAggResult{
		Keys:      slices.Clone(r.Keys),
		Counts:    slices.Clone(r.Counts),
		Sums:      slices.Clone(r.Sums),
		Mins:      slices.Clone(r.Mins),
		Maxs:      slices.Clone(r.Maxs),
		NumGroups: r.NumGroups,
		Used2Pass: r.Used2Pass,
	}
}

func TestRadixGroupAggParityMatrix(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		alloc.AssertNoLeaks(t)
		if err := alloc.Close(); err != nil {
			t.Fatalf("alloc.Close: %v", err)
		}
	}()

	rowCounts := []int{0, 1, 17, 1000, 16384, 65536, 262144}
	cards := []int{1, 8, 256, 10000, 100000}
	if testing.Short() || raceEnabled {
		rowCounts = []int{0, 1, 17, 1000, 16384, 65536}
		cards = []int{1, 8, 256, 10000}
	}
	workerCounts := []int{1, 2, 4, 8}

	for _, n := range rowCounts {
		for _, card := range cards {
			if n > 0 && card > n*2 && card > 256 {
				continue
			}
			for nullMode := range 4 {
				if n == 0 && nullMode > 0 {
					continue
				}
				// Limit full matrix size on very large inputs while covering all modes.
				if n >= 65536 && nullMode != 0 && nullMode != 3 {
					continue
				}
				keys, vals, kNulls, vNulls := makeRadixTestData(n, card, uint64(n*31+card*7+nullMode), nullMode)
				want := naiveGroupAgg(keys, vals, kNulls, vNulls)

				var base2Pass RadixGroupAggResult
				haveBase := false

				for _, w := range workerCounts {
					exec, err := NewRadixParallelGroupAggExecutor(RadixGroupAggConfig{
						RadixBits: 6,
						Workers:   w,
						Alloc:     alloc,
					})
					if err != nil {
						t.Fatalf("new exec: %v", err)
					}
					got, err := exec.Execute(keys, vals, kNulls, vNulls)
					if err != nil {
						_ = exec.Close()
						t.Fatalf("n=%d card=%d null=%d w=%d Execute: %v", n, card, nullMode, w, err)
					}
					want2Pass := n >= DefaultRadixTwoPassThresh && w > 1
					if got.Used2Pass != want2Pass {
						_ = exec.Close()
						t.Fatalf("n=%d w=%d Used2Pass=%v want %v", n, w, got.Used2Pass, want2Pass)
					}
					assertRadixMatchesRef(t, got, want)
					if want2Pass {
						if !haveBase {
							base2Pass = cloneRadixResult(got)
							haveBase = true
						} else if !slices.Equal(got.Keys, base2Pass.Keys) ||
							!slices.Equal(got.Counts, base2Pass.Counts) ||
							!slices.Equal(got.Sums, base2Pass.Sums) ||
							!slices.Equal(got.Mins, base2Pass.Mins) ||
							!slices.Equal(got.Maxs, base2Pass.Maxs) {
							_ = exec.Close()
							t.Fatalf("n=%d card=%d null=%d w=%d non-deterministic 2-pass output order", n, card, nullMode, w)
						}
					}
					if err := exec.Close(); err != nil {
						t.Fatalf("exec.Close: %v", err)
					}
				}
			}
		}
	}
	alloc.AssertNoLeaks(t)
}

func TestRadixGroupAggRadixBitsAndShift(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		alloc.AssertNoLeaks(t)
		_ = alloc.Close()
	}()

	keys, vals, kNulls, vNulls := makeRadixTestData(40000, 5000, 0xdeadbeef, 3)
	// Inject extreme key values explicitly.
	keys[0], keys[1], keys[2], keys[3] = math.MinInt64, math.MaxInt64, 0, -1
	vals[0], vals[1], vals[2], vals[3] = math.MinInt64, math.MaxInt64, math.MinInt64, math.MaxInt64
	kNulls[0] &^= 0xF
	vNulls[0] &^= 0xF
	want := naiveGroupAgg(keys, vals, kNulls, vNulls)

	for _, rb := range []int{4, 5, 6, 7, 8} {
		for _, shift := range []uint8{0, 7, 31, 56} {
			exec, err := NewRadixParallelGroupAggExecutor(RadixGroupAggConfig{
				RadixBits:  rb,
				RadixShift: shift,
				Workers:    4,
				Alloc:      alloc,
			})
			if err != nil {
				t.Fatalf("rb=%d shift=%d new: %v", rb, shift, err)
			}
			got, err := exec.Execute(keys, vals, kNulls, vNulls)
			if err != nil {
				_ = exec.Close()
				t.Fatalf("rb=%d shift=%d exec: %v", rb, shift, err)
			}
			assertRadixMatchesRef(t, got, want)
			_ = exec.Close()
		}
	}
}

func TestRadixGroupAggMatchesSinkRadixPartition(t *testing.T) {
	const (
		n         = 20000
		radixBits = 6
		parts     = 1 << radixBits
		shift     = uint8(8)
	)
	alloc := vibemem.New()
	defer func() {
		alloc.AssertNoLeaks(t)
		_ = alloc.Close()
	}()

	keys, vals, kNulls, vNulls := makeRadixTestData(n, 2000, 0xcafebabe, 3)

	p := Program{
		NumCols:    2,
		Nodes:      []Node{{Op: OpColRef, Col: 1, A: -1, B: -1, C: -1}},
		ValueNode:  0,
		FilterNode: -1,
		GroupCol:   0,
		Sink:       SinkRadixPartition,
	}
	in := EvalInput{
		RowCount:       n,
		Cols:           [MaxCols][]int64{keys, vals},
		ColNulls:       [MaxCols][]uint64{kNulls, vNulls},
		RadixBits:      radixBits,
		RadixShift:     shift,
		RadixOutKeys:   make([][]int64, parts),
		RadixOutVals:   make([][]int64, parts),
		RadixOutCounts: make([]int, parts),
	}
	for i := range parts {
		in.RadixOutKeys[i] = make([]int64, n)
		in.RadixOutVals[i] = make([]int64, n)
	}
	var res EvalResult
	if err := EvalInterpreted(&p, &in, &res); err != nil {
		t.Fatalf("EvalInterpreted SinkRadixPartition: %v", err)
	}
	if res.HashOverflow {
		t.Fatal("unexpected SinkRadixPartition overflow")
	}

	// Build reference map by partition using SinkRadixPartition output.
	partRef := make(map[int64]refGroupStats)
	for part := range parts {
		cnt := in.RadixOutCounts[part]
		for i := range cnt {
			k := in.RadixOutKeys[part][i]
			v := in.RadixOutVals[part][i]
			if int((HashMix64(uint64(k))>>shift)&uint64(parts-1)) != part {
				t.Fatalf("partition mismatch for key %d", k)
			}
			st, ok := partRef[k]
			if !ok {
				partRef[k] = refGroupStats{count: 1, sum: v, min: v, max: v}
			} else {
				st.count++
				st.sum += v
				st.min = min(st.min, v)
				st.max = max(st.max, v)
				partRef[k] = st
			}
		}
	}

	exec, err := NewRadixParallelGroupAggExecutor(RadixGroupAggConfig{
		RadixBits:  radixBits,
		RadixShift: shift,
		Workers:    4,
		Alloc:      alloc,
	})
	if err != nil {
		t.Fatalf("new exec: %v", err)
	}
	defer exec.Close()
	got, err := exec.Execute(keys, vals, kNulls, vNulls)
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	assertRadixMatchesRef(t, got, partRef)
}

func TestRadixGroupAggValidationAndLifecycle(t *testing.T) {
	alloc := vibemem.New()
	defer func() {
		alloc.AssertNoLeaks(t)
		_ = alloc.Close()
	}()

	for _, bad := range []RadixGroupAggConfig{
		{RadixBits: 3, Alloc: alloc},
		{RadixBits: 9, Alloc: alloc},
		{RadixShift: 64, Alloc: alloc},
	} {
		if _, err := NewRadixParallelGroupAggExecutor(bad); err == nil {
			t.Fatalf("expected error for config %+v", bad)
		}
	}

	exec, err := NewRadixParallelGroupAggExecutor(RadixGroupAggConfig{
		RadixBits: 6,
		Workers:   4,
		Alloc:     alloc,
	})
	if err != nil {
		t.Fatalf("new exec: %v", err)
	}
	if _, err := exec.Execute([]int64{1, 2}, []int64{1}, nil, nil); !errors.Is(err, ErrBounds) {
		t.Fatalf("mismatched lengths err=%v, want ErrBounds", err)
	}
	keys := make([]int64, 65)
	vals := make([]int64, 65)
	if _, err := exec.Execute(keys, vals, make([]uint64, 1), nil); !errors.Is(err, ErrBounds) {
		t.Fatalf("short keyNulls err=%v, want ErrBounds", err)
	}
	if _, err := exec.Execute(keys, vals, nil, make([]uint64, 1)); !errors.Is(err, ErrBounds) {
		t.Fatalf("short valNulls err=%v, want ErrBounds", err)
	}

	// All-null input returns empty result cleanly in both 1-pass and 2-pass.
	allNull := make([]uint64, (20000+63)>>6)
	for i := range allNull {
		allNull[i] = ^uint64(0)
	}
	bigK := make([]int64, 20000)
	bigV := make([]int64, 20000)
	res, err := exec.Execute(bigK, bigV, allNull, nil)
	if err != nil || res.NumGroups != 0 || !res.Used2Pass {
		t.Fatalf("all-null 2-pass got res=%+v err=%v", res, err)
	}

	// Double Close is idempotent, subsequent Execute returns ErrClosed.
	if err := exec.Close(); err != nil {
		t.Fatalf("first Close: %v", err)
	}
	if err := exec.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if _, err := exec.Execute([]int64{1}, []int64{2}, nil, nil); !errors.Is(err, vibemem.ErrClosed) {
		t.Fatalf("Execute after Close err=%v, want ErrClosed", err)
	}
	if st := alloc.Stats(); st.LiveObjects != 0 || st.LiveBytes != 0 {
		t.Fatalf("expected zero live vibemem objects after Close, got %+v", st)
	}

	// Verify memlife.Pool helper works and releases cleanly.
	pool := NewRadixGroupAggPool(RadixGroupAggConfig{RadixBits: 6, Workers: 2, Alloc: alloc})
	pe := pool.Get()
	if pe == nil {
		t.Fatal("pool.Get returned nil")
	}
	if r, err := pe.Execute(bigK[:100], bigV[:100], nil, nil); err != nil || r.NumGroups != 1 {
		t.Fatalf("pooled Execute got groups=%d err=%v", r.NumGroups, err)
	}
	if err := pe.Close(); err != nil {
		t.Fatalf("pooled Close: %v", err)
	}
	pool.Put(pe) // reset rejects closed instance
	alloc.AssertNoLeaks(t)
}

func TestRadixGroupAggWarmZeroAllocs(t *testing.T) {
	if raceEnabled {
		t.Skip("alloc count check skipped under -race")
	}
	alloc := vibemem.New()
	defer func() {
		alloc.AssertNoLeaks(t)
		_ = alloc.Close()
	}()

	cases := []struct {
		name      string
		n         int
		card      int
		workers   int
		want2Pass bool
	}{
		{"OnePass_4k_W1", 4096, 512, 1, false},
		{"TwoPass_64k_W4", 65536, 16384, 4, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			keys, vals, kNulls, vNulls := makeRadixTestData(tc.n, tc.card, 0x12345678, 3)
			exec, err := NewRadixParallelGroupAggExecutor(RadixGroupAggConfig{
				RadixBits: 6,
				Workers:   tc.workers,
				Alloc:     alloc,
			})
			if err != nil {
				t.Fatalf("new exec: %v", err)
			}
			defer exec.Close()

			// Warm up off-heap buffers and persistent workers.
			res, err := exec.Execute(keys, vals, kNulls, vNulls)
			if err != nil {
				t.Fatalf("warmup: %v", err)
			}
			if res.Used2Pass != tc.want2Pass {
				t.Fatalf("Used2Pass=%v want %v", res.Used2Pass, tc.want2Pass)
			}
			allocs := testing.AllocsPerRun(50, func() {
				r, err := exec.Execute(keys, vals, kNulls, vNulls)
				if err != nil || r.NumGroups != res.NumGroups {
					t.Fatalf("warm run failed: groups=%d err=%v", r.NumGroups, err)
				}
			})
			if allocs != 0 {
				t.Fatalf("%s warm allocs/op = %v, want 0", tc.name, allocs)
			}
		})
	}
}

func BenchmarkRadixGroupAgg(b *testing.B) {
	cases := []struct {
		n    int
		card int
	}{
		{262144, 100000},
		{262144, 262144},
		{1048576, 100000},
		{1048576, 524288},
	}
	for _, tc := range cases {
		keys, vals, _, _ := makeRadixTestData(tc.n, tc.card, uint64(tc.n^tc.card), 0)
		label := fmt.Sprintf("N%d_G%d", tc.n, tc.card)

		b.Run(label+"/SingleTable_W1", func(b *testing.B) {
			exec, err := NewRadixParallelGroupAggExecutor(RadixGroupAggConfig{
				RadixBits:        6,
				Workers:          1,
				TwoPassThreshold: math.MaxInt,
			})
			if err != nil {
				b.Fatal(err)
			}
			defer exec.Close()
			if _, err := exec.Execute(keys, vals, nil, nil); err != nil {
				b.Fatal(err)
			}
			b.ResetTimer()
			b.ReportAllocs()
			for range b.N {
				res, err := exec.Execute(keys, vals, nil, nil)
				if err != nil {
					b.Fatal(err)
				}
				if res.NumGroups == 0 {
					b.Fatal("empty")
				}
			}
		})

		for _, w := range []int{2, 4, 8} {
			b.Run(fmt.Sprintf("%s/Radix2Pass_W%d", label, w), func(b *testing.B) {
				exec, err := NewRadixParallelGroupAggExecutor(RadixGroupAggConfig{
					RadixBits: 6,
					Workers:   w,
				})
				if err != nil {
					b.Fatal(err)
				}
				defer exec.Close()
				if _, err := exec.Execute(keys, vals, nil, nil); err != nil {
					b.Fatal(err)
				}
				b.ResetTimer()
				b.ReportAllocs()
				for range b.N {
					res, err := exec.Execute(keys, vals, nil, nil)
					if err != nil {
						b.Fatal(err)
					}
					if res.NumGroups == 0 {
						b.Fatal("empty")
					}
				}
			})
		}

		b.Run(label+"/GoMapRef", func(b *testing.B) {
			b.ResetTimer()
			b.ReportAllocs()
			for range b.N {
				m := naiveGroupAgg(keys, vals, nil, nil)
				if len(m) == 0 {
					b.Fatal("empty")
				}
			}
		})
	}
}
