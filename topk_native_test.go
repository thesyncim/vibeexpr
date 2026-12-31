package exprjit

import (
	"math"
	"math/rand"
	"sort"
	"testing"
)

func makeTopKNullBitmap(n int, seed int64, pct int) []uint64 {
	if pct <= 0 || n == 0 {
		return nil
	}
	rng := rand.New(rand.NewSource(seed))
	bm := make([]uint64, (n+63)>>6)
	for i := range n {
		if rng.Intn(100) < pct {
			bm[i>>6] |= uint64(1) << (uint(i) & 63)
		}
	}
	return bm
}

func TestDynamicTopKI64Parity(t *testing.T) {
	ks := []int{1, 5, 10, 100}
	rowCounts := []int{0, 1, 7, 65, 1025, 65536}
	modes := []struct {
		name    string
		minMode bool
	}{
		{"DESC", false},
		{"ASC", true},
	}

	cache := NewCodeCache(0)
	defer cache.Close()

	for _, mode := range modes {
		for _, k := range ks {
			for _, rows := range rowCounts {
				// Use small morsel size on larger inputs to exercise multi-morsel loop.
				morsel := 256
				if rows == 65536 {
					morsel = 4096
				}
				exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{
					K:          k,
					MinMode:    mode.minMode,
					MorselRows: morsel,
					Cache:      cache,
				})
				if err != nil {
					t.Fatalf("NewDynamicTopKExecutor failed: %v", err)
				}

				rng := rand.New(rand.NewSource(int64(rows*31 + k*7)))
				col := make([]int64, rows)
				for i := range rows {
					switch {
					case i%29 == 0:
						col[i] = 1000 // deliberate ties
					case i == 0 && rows > 0:
						col[i] = math.MinInt64
					case i == rows-1 && rows > 1:
						col[i] = math.MaxInt64
					default:
						col[i] = int64(rng.Intn(500) - 250)
					}
				}
				nulls := makeTopKNullBitmap(rows, int64(rows+k), 15)

				prog := &Program{
					Nodes:      []Node{ColRef(0)},
					NumCols:    1,
					FilterNode: -1,
					ValueNode:  0,
					GroupCol:   -1,
					Sink:       SinkTopKI64,
				}
				inBase := EvalInput{
					RowCount:    rows,
					RowBase:     13,
					Cols:        [MaxCols][]int64{0: col},
					ColNulls:    [MaxCols][]uint64{0: nulls},
					TopK:        k,
					TopKMinMode: mode.minMode,
				}

				// Oracle via EvalInterpreted.
				wantIdx := make([]int32, k)
				wantScore := make([]int64, k)
				wantIn := inBase
				wantIn.OutTopKIdx = wantIdx
				wantIn.OutTopKI64Score = wantScore
				var wantRes EvalResult
				if err := EvalInterpreted(prog, &wantIn, &wantRes); err != nil {
					t.Fatalf("EvalInterpreted failed (%s k=%d rows=%d): %v", mode.name, k, rows, err)
				}

				// DynamicTopKExecutor.
				gotIdx := make([]int32, k)
				gotScore := make([]int64, k)
				gotN, gotCutoff, err := exec.EvalTopKI64(prog, &inBase, gotIdx, gotScore)
				if err != nil {
					t.Fatalf("EvalTopKI64 failed (%s k=%d rows=%d): %v", mode.name, k, rows, err)
				}
				_ = exec.Close()

				if int(wantRes.Count) >= k {
					if gotN != int(wantRes.Count) {
						t.Fatalf("%s k=%d rows=%d: count got=%d want=%d", mode.name, k, rows, gotN, wantRes.Count)
					}
					for i := range gotN {
						if gotIdx[i] != wantIdx[i] || gotScore[i] != wantScore[i] {
							t.Fatalf("%s k=%d rows=%d: heap[%d] got=(%d,%d) want=(%d,%d)",
								mode.name, k, rows, i, gotIdx[i], gotScore[i], wantIdx[i], wantScore[i])
						}
					}
					if gotN == k && gotCutoff != wantRes.TopKCutoffI64 {
						t.Fatalf("%s k=%d rows=%d: cutoff got=%d want=%d", mode.name, k, rows, gotCutoff, wantRes.TopKCutoffI64)
					}
				} else {
					// Fewer than K non-NULL rows: DynamicTopKExecutor preserves SQL NULLS LAST
					// (retaining NULL rows up to min(rows, K)) instead of dropping them.
					wantTotal := min(rows, k)
					if gotN != wantTotal {
						t.Fatalf("%s k=%d rows=%d (NULLS LAST): count got=%d want=%d", mode.name, k, rows, gotN, wantTotal)
					}
				}
			}
		}
	}
}

func TestDynamicTopKI64ExprFilterAndParamCollision(t *testing.T) {
	const rows = 4096
	const k = 12
	rng := rand.New(rand.NewSource(42))
	a := make([]int64, rows)
	b := make([]int64, rows)
	for i := range rows {
		a[i] = int64(rng.Intn(400) - 200)
		b[i] = int64(rng.Intn(50))
	}
	nullA := makeTopKNullBitmap(rows, 101, 10)
	nullB := makeTopKNullBitmap(rows, 202, 5)

	// Score = (a * 3) + ParamsI64[0], filter = (b >= 10) — exercises:
	//   - computed expression DAG
	//   - pre-existing FilterNode combined with cutoff filter
	//   - user OpParamI64(0) forcing DynamicTopKExecutor onto a free param slot
	//   - unaligned MorselRows=100 with nullable columns
	prog := &Program{
		Nodes: []Node{
			ColRef(0),           // 0: a
			ConstI64(3),         // 1: 3
			Binary(OpMul, 0, 1), // 2: a*3
			{Op: OpParamI64, Imm: 0, A: -1, B: -1, C: -1}, // 3: user param[0]
			Binary(OpAdd, 2, 3),                           // 4: a*3 + param[0]
			ColRef(1),                                     // 5: b
			ConstI64(10),                                  // 6: 10
			Binary(OpGe, 5, 6),                            // 7: b >= 10
		},
		NumCols:    2,
		FilterNode: 7,
		ValueNode:  4,
		GroupCol:   -1,
		Sink:       SinkTopKI64,
	}

	for _, minMode := range []bool{false, true} {
		in := EvalInput{
			RowCount:    rows,
			RowBase:     7,
			Cols:        [MaxCols][]int64{0: a, 1: b},
			ColNulls:    [MaxCols][]uint64{0: nullA, 1: nullB},
			ParamsI64:   [MaxParams]int64{0: 17},
			TopK:        k,
			TopKMinMode: minMode,
		}
		wantIdx := make([]int32, k)
		wantScore := make([]int64, k)
		inW := in
		inW.OutTopKIdx = wantIdx
		inW.OutTopKI64Score = wantScore
		var wRes EvalResult
		if err := EvalInterpreted(prog, &inW, &wRes); err != nil {
			t.Fatalf("EvalInterpreted failed: %v", err)
		}

		exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{K: k, MinMode: minMode, MorselRows: 100})
		if err != nil {
			t.Fatalf("NewDynamicTopKExecutor failed: %v", err)
		}
		gotIdx := make([]int32, k)
		gotScore := make([]int64, k)
		gotN, gotCutoff, err := exec.EvalTopKI64(prog, &in, gotIdx, gotScore)
		_ = exec.Close()
		if err != nil {
			t.Fatalf("EvalTopKI64 failed (minMode=%v): %v", minMode, err)
		}
		if gotN != int(wRes.Count) {
			t.Fatalf("minMode=%v: count got=%d want=%d", minMode, gotN, wRes.Count)
		}
		for i := range gotN {
			if gotIdx[i] != wantIdx[i] || gotScore[i] != wantScore[i] {
				t.Fatalf("minMode=%v: heap[%d] got=(%d,%d) want=(%d,%d)",
					minMode, i, gotIdx[i], gotScore[i], wantIdx[i], wantScore[i])
			}
		}
		if gotN == k && gotCutoff != wRes.TopKCutoffI64 {
			t.Fatalf("minMode=%v: cutoff got=%d want=%d", minMode, gotCutoff, wRes.TopKCutoffI64)
		}
	}
}

func refTopKF64(col []float64, nulls []uint64, rowBase, k int, minMode bool) ([]int32, []float64) {
	type cand struct {
		id int32
		sc float64
	}
	var cands []cand
	for r, v := range col {
		if len(nulls) > 0 && (nulls[r>>6]&(uint64(1)<<(uint(r)&63))) != 0 {
			continue
		}
		if math.IsNaN(v) {
			continue
		}
		cands = append(cands, cand{id: int32(rowBase + r), sc: v})
	}
	sort.Slice(cands, func(i, j int) bool {
		if cands[i].sc != cands[j].sc {
			if minMode {
				return cands[i].sc < cands[j].sc
			}
			return cands[i].sc > cands[j].sc
		}
		return cands[i].id < cands[j].id
	})
	n := min(k, len(cands))
	idx := make([]int32, n)
	sc := make([]float64, n)
	for i := range n {
		idx[i] = cands[i].id
		sc[i] = cands[i].sc
	}
	return idx, sc
}

func sortTopKF64(idx []int32, scores []float64, minMode bool) {
	n := min(len(idx), len(scores))
	type pair struct {
		id int32
		sc float64
	}
	ps := make([]pair, n)
	for i := range n {
		ps[i] = pair{id: idx[i], sc: scores[i]}
	}
	sort.Slice(ps, func(i, j int) bool {
		if ps[i].sc != ps[j].sc {
			if minMode {
				return ps[i].sc < ps[j].sc
			}
			return ps[i].sc > ps[j].sc
		}
		return ps[i].id < ps[j].id
	})
	for i := range n {
		idx[i] = ps[i].id
		scores[i] = ps[i].sc
	}
}

func TestDynamicTopKF64Parity(t *testing.T) {
	ks := []int{1, 5, 10, 100}
	rowCounts := []int{0, 1, 7, 65, 1025, 65536}
	cache := NewCodeCache(0)
	defer cache.Close()

	for _, minMode := range []bool{false, true} {
		modeName := "DESC"
		if minMode {
			modeName = "ASC"
		}
		for _, k := range ks {
			for _, rows := range rowCounts {
				morsel := 256
				if rows == 65536 {
					morsel = 4096
				}
				exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{
					K:          k,
					MinMode:    minMode,
					MorselRows: morsel,
					Cache:      cache,
				})
				if err != nil {
					t.Fatalf("NewDynamicTopKExecutor failed: %v", err)
				}

				rng := rand.New(rand.NewSource(int64(rows*17 + k*13)))
				col := make([]float64, rows)
				for i := range rows {
					switch i % 41 {
					case 0:
						col[i] = math.NaN()
					case 1:
						col[i] = math.Inf(1)
					case 2:
						col[i] = math.Inf(-1)
					case 3:
						col[i] = math.Copysign(0, -1) // -0.0
					case 4:
						col[i] = 0.0 // +0.0 (ties with -0.0; lowest row index wins!)
					case 5:
						col[i] = 42.5 // deliberate tie
					default:
						col[i] = float64(rng.Intn(400)-200) * 0.25
					}
				}
				nulls := makeTopKNullBitmap(rows, int64(rows*3+k), 12)

				prog := &Program{
					Nodes:      []Node{F64ColRef(0)},
					NumCols:    1,
					FilterNode: -1,
					ValueNode:  0,
					GroupCol:   -1,
					Sink:       SinkTopKF64,
				}
				in := EvalInput{
					RowCount:    rows,
					RowBase:     11,
					F64Cols:     [MaxCols][]float64{0: col},
					ColNulls:    [MaxCols][]uint64{0: nulls},
					TopK:        k,
					TopKMinMode: minMode,
				}
				gotIdx := make([]int32, k)
				gotScore := make([]float64, k)
				gotN, gotCutoff, err := exec.EvalTopKF64(prog, &in, gotIdx, gotScore)
				_ = exec.Close()
				if err != nil {
					t.Fatalf("EvalTopKF64 failed (%s k=%d rows=%d): %v", modeName, k, rows, err)
				}

				if !minMode {
					// DESC mode: exact heap-order + cutoff parity with EvalInterpreted.
					wantIdx := make([]int32, k)
					wantScore := make([]float64, k)
					wantIn := in
					wantIn.OutTopKIdx = wantIdx
					wantIn.OutTopKScore = wantScore
					var wantRes EvalResult
					if err := EvalInterpreted(prog, &wantIn, &wantRes); err != nil {
						t.Fatalf("EvalInterpreted failed: %v", err)
					}
					if int(wantRes.Count) >= k {
						if gotN != int(wantRes.Count) {
							t.Fatalf("%s k=%d rows=%d: count got=%d want=%d", modeName, k, rows, gotN, wantRes.Count)
						}
						for i := range gotN {
							if gotIdx[i] != wantIdx[i] || math.Float64bits(gotScore[i]) != math.Float64bits(wantScore[i]) {
								t.Fatalf("%s k=%d rows=%d: heap[%d] got=(%d,%v) want=(%d,%v)",
									modeName, k, rows, i, gotIdx[i], gotScore[i], wantIdx[i], wantScore[i])
							}
						}
						if gotN == k && math.Float64bits(gotCutoff) != math.Float64bits(wantRes.TopKCutoffF64) {
							t.Fatalf("%s k=%d rows=%d: cutoff got=%v want=%v", modeName, k, rows, gotCutoff, wantRes.TopKCutoffF64)
						}
					} else {
						nonNaN := 0
						for r := range rows {
							isNull := len(nulls) > 0 && (nulls[r>>6]&(1<<(uint(r)&63))) != 0
							if isNull || !math.IsNaN(col[r]) {
								nonNaN++
							}
						}
						wantTotal := min(nonNaN, k)
						if gotN != wantTotal {
							t.Fatalf("%s k=%d rows=%d (NULLS LAST): count got=%d want=%d", modeName, k, rows, gotN, wantTotal)
						}
					}
				} else {
					// ASC mode: verify against exact IEEE-754 ASC reference oracle.
					// (Note: jsonb_tin_bridge.go's topKF64Insert does not inspect TopKMinMode.)
					wantIdx, wantScore := refTopKF64(col, nulls, 11, k, true)
					if len(wantIdx) >= k {
						if gotN != len(wantIdx) {
							t.Fatalf("%s k=%d rows=%d: count got=%d want=%d", modeName, k, rows, gotN, len(wantIdx))
						}
						if gotN == k && gotCutoff != gotScore[0] {
							t.Fatalf("%s k=%d rows=%d: cutoff=%v != heapRoot=%v", modeName, k, rows, gotCutoff, gotScore[0])
						}
						gIdx := append([]int32(nil), gotIdx[:gotN]...)
						gScore := append([]float64(nil), gotScore[:gotN]...)
						sortTopKF64(gIdx, gScore, true)
						for i := range gotN {
							if gIdx[i] != wantIdx[i] || math.Float64bits(gScore[i]) != math.Float64bits(wantScore[i]) {
								t.Fatalf("%s k=%d rows=%d: sorted[%d] got=(%d,%v) want=(%d,%v)",
									modeName, k, rows, i, gIdx[i], gScore[i], wantIdx[i], wantScore[i])
							}
						}
					} else {
						nonNaN := 0
						for r := range rows {
							isNull := len(nulls) > 0 && (nulls[r>>6]&(1<<(uint(r)&63))) != 0
							if isNull || !math.IsNaN(col[r]) {
								nonNaN++
							}
						}
						wantTotal := min(nonNaN, k)
						if gotN != wantTotal {
							t.Fatalf("%s k=%d rows=%d (NULLS LAST): count got=%d want=%d", modeName, k, rows, gotN, wantTotal)
						}
					}
				}
			}
		}
	}
}

func TestDynamicTopKZoneMapAndCutoffStats(t *testing.T) {
	const morselRows = 1024
	const numMorsels = 16
	const rows = morselRows * numMorsels
	const k = 10

	t.Run("I64", func(t *testing.T) {
		for _, minMode := range []bool{false, true} {
			col := make([]int64, rows)
			zms := make([]ZoneMap, numMorsels)
			for m := range numMorsels {
				lo := int64(math.MaxInt64)
				hi := int64(math.MinInt64)
				for r := range morselRows {
					var v int64
					if minMode {
						// Early morsels contain strictly smallest values; tail morsels are higher.
						// Morsel 2 has constant value equal to cutoff-like boundary (still skippable via <).
						v = int64(m*1000 + r%500)
						if m == 0 {
							v = int64(r) // 0..1023 -> top-10 smallest are 0..9, cutoff=9
						}
					} else {
						// DESC: morsel 0 holds huge values; later morsels are strictly lower.
						v = int64((numMorsels-m)*1000 + r%500)
						if m == 0 {
							v = int64(100000 + r) // cutoff tightens upward to 101014
						} else if m == 1 {
							v = 101014 // constant equal to cutoff -> strict (score > 101014) skips!
						}
					}
					col[m*morselRows+r] = v
					lo = min(lo, v)
					hi = max(hi, v)
				}
				zms[m] = ZoneMap{Cols: []ColRange{{Min: lo, Max: hi}}}
			}

			prog := &Program{
				Nodes:      []Node{ColRef(0)},
				NumCols:    1,
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkTopKI64,
			}
			in := EvalInput{
				RowCount:    rows,
				Cols:        [MaxCols][]int64{0: col},
				TopK:        k,
				TopKMinMode: minMode,
			}
			exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{
				K:          k,
				MinMode:    minMode,
				MorselRows: morselRows,
				ZoneMaps:   zms,
			})
			if err != nil {
				t.Fatalf("NewDynamicTopKExecutor: %v", err)
			}
			gotIdx := make([]int32, k)
			gotScore := make([]int64, k)
			gotN, gotCutoff, err := exec.EvalTopKI64(prog, &in, gotIdx, gotScore)
			st := exec.Stats()
			_ = exec.Close()
			if err != nil {
				t.Fatalf("EvalTopKI64: %v", err)
			}
			if st.MorselsTotal != numMorsels {
				t.Fatalf("minMode=%v: MorselsTotal=%d want=%d", minMode, st.MorselsTotal, numMorsels)
			}
			if st.MorselsZoneSkipped == 0 {
				t.Fatalf("minMode=%v: expected MorselsZoneSkipped > 0, got %+v", minMode, st)
			}
			if st.CutoffUpdates == 0 {
				t.Fatalf("minMode=%v: expected CutoffUpdates > 0, got %+v", minMode, st)
			}
			if !minMode && st.MorselsZoneSkipped != numMorsels-1 {
				t.Fatalf("DESC: expected all %d tail morsels (including exact-tie morsel) skipped, got %d",
					numMorsels-1, st.MorselsZoneSkipped)
			}

			wantIdx := make([]int32, k)
			wantScore := make([]int64, k)
			inW := in
			inW.OutTopKIdx = wantIdx
			inW.OutTopKI64Score = wantScore
			var wRes EvalResult
			if err := EvalInterpreted(prog, &inW, &wRes); err != nil {
				t.Fatalf("EvalInterpreted: %v", err)
			}
			if gotN != int(wRes.Count) || gotCutoff != wRes.TopKCutoffI64 {
				t.Fatalf("minMode=%v: got (n=%d,cutoff=%d) want (n=%d,cutoff=%d)", minMode, gotN, gotCutoff, wRes.Count, wRes.TopKCutoffI64)
			}
			for i := range gotN {
				if gotIdx[i] != wantIdx[i] || gotScore[i] != wantScore[i] {
					t.Fatalf("minMode=%v: heap[%d] got=(%d,%d) want=(%d,%d)", minMode, i, gotIdx[i], gotScore[i], wantIdx[i], wantScore[i])
				}
			}
		}
	})

	t.Run("F64", func(t *testing.T) {
		for _, minMode := range []bool{false, true} {
			col := make([]float64, rows)
			zms := make([]ZoneMap, numMorsels)
			for m := range numMorsels {
				lo := math.Inf(1)
				hi := math.Inf(-1)
				for r := range morselRows {
					var v float64
					if minMode {
						v = float64(m*1000+r%500) + 0.5
						if m == 0 {
							v = float64(r) + 0.5
						}
					} else {
						v = float64((numMorsels-m)*1000+r%500) + 0.5
						if m == 0 {
							v = float64(100000+r) + 0.5
						}
					}
					col[m*morselRows+r] = v
					lo = min(lo, v)
					hi = max(hi, v)
				}
				zms[m] = ZoneMap{Cols: []ColRange{{HasF64: true, MinF64: lo, MaxF64: hi}}}
			}

			prog := &Program{
				Nodes:      []Node{F64ColRef(0)},
				NumCols:    1,
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   -1,
				Sink:       SinkTopKF64,
			}
			in := EvalInput{
				RowCount:    rows,
				F64Cols:     [MaxCols][]float64{0: col},
				TopK:        k,
				TopKMinMode: minMode,
			}
			exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{
				K:          k,
				MinMode:    minMode,
				MorselRows: morselRows,
				ZoneMaps:   zms,
			})
			if err != nil {
				t.Fatalf("NewDynamicTopKExecutor: %v", err)
			}
			gotIdx := make([]int32, k)
			gotScore := make([]float64, k)
			gotN, gotCutoff, err := exec.EvalTopKF64(prog, &in, gotIdx, gotScore)
			st := exec.Stats()
			_ = exec.Close()
			if err != nil {
				t.Fatalf("EvalTopKF64: %v", err)
			}
			if st.MorselsZoneSkipped == 0 || st.CutoffUpdates == 0 {
				t.Fatalf("minMode=%v: expected skips & cutoff updates, got %+v", minMode, st)
			}
			wantIdx, wantScore := refTopKF64(col, nil, 0, k, minMode)
			if gotN != len(wantIdx) || gotCutoff != gotScore[0] {
				t.Fatalf("minMode=%v: got (n=%d,cutoff=%v) want n=%d", minMode, gotN, gotCutoff, len(wantIdx))
			}
			sortTopKF64(gotIdx[:gotN], gotScore[:gotN], minMode)
			for i := range gotN {
				if gotIdx[i] != wantIdx[i] || math.Float64bits(gotScore[i]) != math.Float64bits(wantScore[i]) {
					t.Fatalf("minMode=%v: sorted[%d] got=(%d,%v) want=(%d,%v)", minMode, i, gotIdx[i], gotScore[i], wantIdx[i], wantScore[i])
				}
			}
		}
	})
}

func TestTopKCutoffFilterARM64Emu(t *testing.T) {
	prog := &Program{
		Nodes:      []Node{ColRef(0), {Op: OpParamI64, Imm: 0, A: -1, B: -1, C: -1}, Binary(OpGe, 0, 1)},
		NumCols:    1,
		FilterNode: 2,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkFilterIndices,
	}
	for _, minMode := range []bool{false, true} {
		words, raw, err := EmitARM64TopKCutoffFilterI64(minMode)
		if err != nil {
			t.Fatalf("EmitARM64TopKCutoffFilterI64(minMode=%v) failed: %v", minMode, err)
		}
		if len(words) == 0 || len(raw) != len(words)*4 {
			t.Fatalf("unexpected ARM64 code sizes words=%d raw=%d", len(words), len(raw))
		}
		if err := VerifyARM64Code(words); err != nil {
			t.Fatalf("VerifyARM64Code failed: %v", err)
		}
		verifyTopKCutoffKernelEmu(t, "arm64", minMode, prog, func(m *a64EmuMem) error {
			return runARM64EmuMem(words, m)
		})
	}
}

func TestTopKCutoffFilterAMD64Emu(t *testing.T) {
	prog := &Program{
		Nodes:      []Node{ColRef(0), {Op: OpParamI64, Imm: 0, A: -1, B: -1, C: -1}, Binary(OpGe, 0, 1)},
		NumCols:    1,
		FilterNode: 2,
		ValueNode:  -1,
		GroupCol:   -1,
		Sink:       SinkFilterIndices,
	}
	for _, minMode := range []bool{false, true} {
		code, err := EmitAMD64TopKCutoffFilterI64(minMode)
		if err != nil {
			t.Fatalf("EmitAMD64TopKCutoffFilterI64(minMode=%v) failed: %v", minMode, err)
		}
		if err := VerifyAMD64Code(code); err != nil {
			t.Fatalf("VerifyAMD64Code failed: %v", err)
		}
		verifyTopKCutoffKernelEmu(t, "amd64", minMode, prog, func(m *a64EmuMem) error {
			return runAMD64Emu(code, m.emuMem)
		})
	}
}

func verifyTopKCutoffKernelEmu(t *testing.T, arch string, minMode bool, prog *Program, run func(*a64EmuMem) error) {
	t.Helper()
	rowCounts := []int{0, 1, 2, 3, 4, 5, 7, 65, 130}
	cutoffs := []int64{math.MinInt64, -5, 0, 42, math.MaxInt64}
	bases := []int{0, 1337}
	for _, n := range rowCounts {
		for _, withNull := range []bool{false, true} {
			for _, cutoff := range cutoffs {
				for _, rowBase := range bases {
					col := make([]int64, n)
					for r := range n {
						switch r % 11 {
						case 0:
							col[r] = cutoff // exact tie must pass!
						case 1:
							col[r] = math.MinInt64
						case 2:
							col[r] = math.MaxInt64
						default:
							col[r] = int64((r*17)%120 - 60)
						}
					}
					var nulls []uint64
					if withNull {
						nulls = makeTopKNullBitmap(n, int64(n*7+rowBase), 25)
					}
					initCnt := 0
					if n > 0 && rowBase != 0 {
						initCnt = 2
					}
					outIdx := make([]uint32, n+initCnt)
					in := EvalInput{
						RowCount:   n,
						RowBase:    rowBase,
						Cols:       [MaxCols][]int64{0: col},
						ColNulls:   [MaxCols][]uint64{0: nulls},
						ParamsI64:  [MaxParams]int64{0: cutoff},
						OutIndices: outIdx,
					}
					var res EvalResult
					res.Count = uint64(initCnt)
					m := newARM64EmuMem(prog, &in, &res)
					if len(nulls) > 0 {
						m.args[offColHasNull] |= 1
					}
					if err := run(m); err != nil {
						t.Fatalf("%s minMode=%v n=%d null=%v cutoff=%d base=%d: emu err: %v",
							arch, minMode, n, withNull, cutoff, rowBase, err)
					}
					m.syncResult(&res)

					var want []uint32
					for r := range n {
						if len(nulls) > 0 && (nulls[r>>6]&(uint64(1)<<(uint(r)&63))) != 0 {
							continue
						}
						pass := col[r] >= cutoff
						if minMode {
							pass = col[r] <= cutoff
						}
						if pass {
							want = append(want, uint32(rowBase+r))
						}
					}
					if int(res.Count) != initCnt+len(want) {
						t.Fatalf("%s minMode=%v n=%d null=%v cutoff=%d base=%d: count got=%d want=%d",
							arch, minMode, n, withNull, cutoff, rowBase, res.Count, initCnt+len(want))
					}
					for i, w := range want {
						if outIdx[initCnt+i] != w {
							t.Fatalf("%s minMode=%v n=%d null=%v cutoff=%d base=%d: out[%d]=%d want=%d",
								arch, minMode, n, withNull, cutoff, rowBase, i, outIdx[initCnt+i], w)
						}
					}
				}
			}
		}
	}
}

func TestDynamicTopKConfigAndBounds(t *testing.T) {
	if _, err := NewDynamicTopKExecutor(DynamicTopKConfig{K: 0}); err == nil {
		t.Fatal("expected error for K=0")
	}
	if _, err := NewDynamicTopKExecutor(DynamicTopKConfig{K: -3}); err == nil {
		t.Fatal("expected error for K=-3")
	}
	exec, err := NewDynamicTopKExecutor(DynamicTopKConfig{K: 5})
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	defer exec.Close()

	prog := &Program{Nodes: []Node{ColRef(0)}, NumCols: 1, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkTopKI64}
	in := EvalInput{RowCount: 10, Cols: [MaxCols][]int64{0: make([]int64, 10)}}
	if _, _, err := exec.EvalTopKI64(prog, &in, make([]int32, 4), make([]int64, 5)); err == nil {
		t.Fatal("expected ErrBounds for short outIdx")
	}
	if _, _, err := exec.EvalTopKI64(prog, &in, make([]int32, 5), make([]int64, 4)); err == nil {
		t.Fatal("expected ErrBounds for short outScore")
	}
	exec.ResetStats()
	if st := exec.Stats(); st != (DynamicTopKStats{}) {
		t.Fatalf("expected zeroed stats, got %+v", st)
	}
	if err := exec.Close(); err != nil {
		t.Fatalf("first Close failed: %v", err)
	}
	if err := exec.Close(); err != nil {
		t.Fatalf("second Close failed: %v", err)
	}
}

func BenchmarkDynamicTopK1M(b *testing.B) {
	const rows = 1_000_000
	const k = 10
	rng := rand.New(rand.NewSource(20261229))

	colI64 := make([]int64, rows)
	colF64 := make([]float64, rows)
	for i := range rows {
		v := rng.Int63n(10_000_000)
		colI64[i] = v
		colF64[i] = float64(v)
	}

	progI64 := &Program{Nodes: []Node{ColRef(0)}, NumCols: 1, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkTopKI64}
	progF64 := &Program{Nodes: []Node{F64ColRef(0)}, NumCols: 1, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkTopKF64}

	cache := NewCodeCache(0)
	defer cache.Close()

	execI64, err := NewDynamicTopKExecutor(DynamicTopKConfig{K: k, MorselRows: MorselRows, Cache: cache})
	if err != nil {
		b.Fatal(err)
	}
	execF64, err := NewDynamicTopKExecutor(DynamicTopKConfig{K: k, MorselRows: MorselRows, Cache: cache})
	if err != nil {
		b.Fatal(err)
	}

	outIdx := make([]int32, k)
	outI64 := make([]int64, k)
	outF64 := make([]float64, k)

	b.Run("I64_DESC_Interpreted", func(b *testing.B) {
		in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: colI64}, TopK: k, OutTopKIdx: outIdx, OutTopKI64Score: outI64}
		b.ReportAllocs()
		for range b.N {
			var res EvalResult
			if err := EvalInterpreted(progI64, &in, &res); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("I64_DESC_DynamicTopK", func(b *testing.B) {
		in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{0: colI64}}
		if _, _, err := execI64.EvalTopKI64(progI64, &in, outIdx, outI64); err != nil {
			b.Fatal(err)
		}
		execI64.ResetStats()
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, _, err := execI64.EvalTopKI64(progI64, &in, outIdx, outI64); err != nil {
				b.Fatal(err)
			}
		}
		st := execI64.Stats()
		b.ReportMetric(float64(st.RowsPassedCutoff)/float64(b.N), "passed/op")
		b.ReportMetric(float64(st.CutoffUpdates)/float64(b.N), "cutoffs/op")
	})

	b.Run("F64_DESC_Interpreted", func(b *testing.B) {
		in := EvalInput{RowCount: rows, F64Cols: [MaxCols][]float64{0: colF64}, TopK: k, OutTopKIdx: outIdx, OutTopKScore: outF64}
		b.ReportAllocs()
		for range b.N {
			var res EvalResult
			if err := EvalInterpreted(progF64, &in, &res); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("F64_DESC_DynamicTopK", func(b *testing.B) {
		in := EvalInput{RowCount: rows, F64Cols: [MaxCols][]float64{0: colF64}}
		if _, _, err := execF64.EvalTopKF64(progF64, &in, outIdx, outF64); err != nil {
			b.Fatal(err)
		}
		execF64.ResetStats()
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, _, err := execF64.EvalTopKF64(progF64, &in, outIdx, outF64); err != nil {
				b.Fatal(err)
			}
		}
		st := execF64.Stats()
		b.ReportMetric(float64(st.RowsPassedCutoff)/float64(b.N), "passed/op")
		b.ReportMetric(float64(st.CutoffUpdates)/float64(b.N), "cutoffs/op")
	})
}
