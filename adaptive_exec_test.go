package exprjit

import (
	"math"
	"math/rand"
	"sync"
	"testing"
)

func adaptiveSetNullBit(bm []uint64, row int) {
	bm[row>>6] |= uint64(1) << uint(row&63)
}

func assertEvalResultEqual(t *testing.T, name string, p *Program, got, want EvalResult) {
	t.Helper()
	if got.Count != want.Count {
		t.Fatalf("%s: Count got=%d want=%d", name, got.Count, want.Count)
	}
	switch p.Sink {
	case SinkSumI64:
		if got.Sum != want.Sum {
			t.Fatalf("%s: Sum got=%d want=%d", name, got.Sum, want.Sum)
		}
	case SinkMinMaxSumCount:
		if got.Sum != want.Sum || got.HasMin != want.HasMin {
			t.Fatalf("%s: Sum/HasMin got=(%d,%v) want=(%d,%v)", name, got.Sum, got.HasMin, want.Sum, want.HasMin)
		}
		if want.HasMin && (got.Min != want.Min || got.Max != want.Max) {
			t.Fatalf("%s: Min/Max got=(%d,%d) want=(%d,%d)", name, got.Min, got.Max, want.Min, want.Max)
		}
	case SinkSumF64:
		if math.Float64bits(got.SumF64) != math.Float64bits(want.SumF64) {
			t.Fatalf("%s: SumF64 got=%v (%x) want=%v (%x)", name, got.SumF64, math.Float64bits(got.SumF64), want.SumF64, math.Float64bits(want.SumF64))
		}
	case SinkMinMaxSumCountF64:
		if math.Float64bits(got.SumF64) != math.Float64bits(want.SumF64) || got.HasMin != want.HasMin {
			t.Fatalf("%s: SumF64/HasMin got=(%v,%v) want=(%v,%v)", name, got.SumF64, got.HasMin, want.SumF64, want.HasMin)
		}
		if want.HasMin && (math.Float64bits(got.MinF64) != math.Float64bits(want.MinF64) || math.Float64bits(got.MaxF64) != math.Float64bits(want.MaxF64)) {
			t.Fatalf("%s: MinF64/MaxF64 got=(%v,%v) want=(%v,%v)", name, got.MinF64, got.MaxF64, want.MinF64, want.MaxF64)
		}
	case SinkMultiAgg:
		for ai, a := range p.Aggs {
			g, w := got.AggResults[ai], want.AggResults[ai]
			if g.Count != w.Count || g.HasVal != w.HasVal {
				t.Fatalf("%s: agg[%d] op=%d Count/HasVal got=(%d,%v) want=(%d,%v)", name, ai, a.Op, g.Count, g.HasVal, w.Count, w.HasVal)
			}
			switch a.Op {
			case AggSumI64:
				if g.SumI64 != w.SumI64 {
					t.Fatalf("%s: agg[%d] SumI64 got=%d want=%d", name, ai, g.SumI64, w.SumI64)
				}
			case AggMinI64:
				if w.HasVal && g.MinI64 != w.MinI64 {
					t.Fatalf("%s: agg[%d] MinI64 got=%d want=%d", name, ai, g.MinI64, w.MinI64)
				}
			case AggMaxI64:
				if w.HasVal && g.MaxI64 != w.MaxI64 {
					t.Fatalf("%s: agg[%d] MaxI64 got=%d want=%d", name, ai, g.MaxI64, w.MaxI64)
				}
			case AggSumF64:
				if math.Float64bits(g.SumF64) != math.Float64bits(w.SumF64) {
					t.Fatalf("%s: agg[%d] SumF64 got=%v want=%v", name, ai, g.SumF64, w.SumF64)
				}
			case AggMinF64:
				if w.HasVal && math.Float64bits(g.MinF64) != math.Float64bits(w.MinF64) {
					t.Fatalf("%s: agg[%d] MinF64 got=%v want=%v", name, ai, g.MinF64, w.MinF64)
				}
			case AggMaxF64:
				if w.HasVal && math.Float64bits(g.MaxF64) != math.Float64bits(w.MaxF64) {
					t.Fatalf("%s: agg[%d] MaxF64 got=%v want=%v", name, ai, g.MaxF64, w.MaxF64)
				}
			}
		}
	}
}

func TestAdaptiveFilterAggAllSkipped(t *testing.T) {
	const rows = 4096
	c0 := make([]int64, rows)
	c1 := make([]int64, rows)
	for i := range rows {
		c0[i] = int64(i % 100) // all < 100
		c1[i] = int64(i*7 + 3)
	}
	// Filter: col0 >= 500 -> provably FALSE on every morsel.
	filterProg := &Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(0), ConstI64(500), Binary(OpGe, 0, 1)},
		FilterNode: 2,
		ValueNode:  -1,
		Sink:       SinkFilterIndices,
	}
	aggProg := &Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(0), ConstI64(500), Binary(OpGe, 0, 1), ColRef(1)},
		FilterNode: 2,
		ValueNode:  3,
		Sink:       SinkMinMaxSumCount,
	}

	ae, err := NewAdaptiveExecutor(AdaptiveConfig{
		MorselRows: 1024,
		ZoneMaps: []ZoneMap{
			{Cols: []ColRange{{Min: 0, Max: 99, HasNulls: false}}},
		},
	})
	if err != nil {
		t.Fatalf("NewAdaptiveExecutor: %v", err)
	}
	defer func() { _ = ae.Close() }()

	var in EvalInput
	in.RowCount = rows
	in.Cols[0] = c0
	in.Cols[1] = c1

	var got, want EvalResult
	if err := ae.EvalFilterAgg(filterProg, aggProg, &in, &got); err != nil {
		t.Fatalf("EvalFilterAgg: %v", err)
	}
	if err := EvalInterpreted(aggProg, &in, &want); err != nil {
		t.Fatalf("EvalInterpreted: %v", err)
	}
	assertEvalResultEqual(t, "all_skipped", aggProg, got, want)

	st := ae.Stats()
	if st.MorselsTotal != 4 || st.MorselsZoneSkipped != 4 {
		t.Fatalf("unexpected zone-skip stats: %+v", st)
	}
	if st.RowsScanned != 0 || st.RowsMatched != 0 || st.MorselsLateMat != 0 || st.MorselsDirectSIMD != 0 {
		t.Fatalf("expected zero scanned/matched/exec morsels, got %+v", st)
	}
}

func TestAdaptiveFilterAggSelectivityPaths(t *testing.T) {
	const rows = 4096
	rng := rand.New(rand.NewSource(42))
	c0 := make([]int64, rows)
	c1 := make([]int64, rows)
	f2 := make([]float64, rows)
	n0 := make([]uint64, (rows+63)>>6)
	n1 := make([]uint64, (rows+63)>>6)
	n2 := make([]uint64, (rows+63)>>6)

	for i := range rows {
		c0[i] = int64(i % 100) // clean uniform selectivity by threshold
		c1[i] = int64(rng.Intn(2000) - 1000)
		f2[i] = float64(rng.Intn(1000)-500) * 0.25
		if i%23 == 0 {
			adaptiveSetNullBit(n0, i)
		}
		if i%17 == 0 {
			adaptiveSetNullBit(n1, i)
		}
		if i%29 == 0 {
			adaptiveSetNullBit(n2, i)
		}
	}

	cases := []struct {
		name       string
		threshold  int64
		wantLate   bool
		wantDirect bool
	}{
		{"sel_0pct", 100, true, false},
		{"sel_1pct", 1, true, false},
		{"sel_50pct", 50, false, true},
		{"sel_100pct", 101, false, true}, // handled with OpGe/OpLt below
	}

	for _, tc := range cases {
		for _, aggKind := range []struct {
			name string
			sink SinkKind
		}{
			{"Count", SinkCount},
			{"SumI64", SinkSumI64},
			{"MinMaxSumCount", SinkMinMaxSumCount},
			{"SumF64", SinkSumF64},
			{"MinMaxSumCountF64", SinkMinMaxSumCountF64},
			{"MultiAgg", SinkMultiAgg},
		} {
			for _, morselRows := range []int{1024, 100} {
				name := tc.name + "_" + aggKind.name + "_morsel"
				if morselRows == 100 {
					name += "100"
				}
				t.Run(name, func(t *testing.T) {
					// Predicate: col0 < threshold (for sel_100pct use col0 < 200).
					thresh := tc.threshold
					if tc.name == "sel_100pct" {
						thresh = 200
					}
					filterProg := &Program{
						NumCols:    3,
						Nodes:      []Node{ColRef(0), ConstI64(thresh), Binary(OpLt, 0, 1)},
						FilterNode: 2,
						ValueNode:  -1,
						Sink:       SinkFilterIndices,
					}
					// Separate aggProg (FilterNode == -1) so EvalFilterAgg tests fusion AND late-mat!
					aggProg := &Program{
						NumCols:    3,
						FilterNode: -1,
						ValueNode:  -1,
						Sink:       aggKind.sink,
					}
					oracleProg := &Program{
						NumCols:    3,
						FilterNode: 2,
						ValueNode:  -1,
						Sink:       aggKind.sink,
					}
					switch aggKind.sink {
					case SinkCount:
						aggProg.Nodes = []Node{ColRef(1)}
						oracleProg.NumCols = 2
						oracleProg.Nodes = []Node{ColRef(0), ConstI64(thresh), Binary(OpLt, 0, 1)}
					case SinkSumI64, SinkMinMaxSumCount:
						aggProg.Nodes = []Node{ColRef(1)}
						aggProg.ValueNode = 0
						oracleProg.NumCols = 2
						oracleProg.Nodes = []Node{ColRef(0), ConstI64(thresh), Binary(OpLt, 0, 1), ColRef(1)}
						oracleProg.ValueNode = 3
					case SinkSumF64, SinkMinMaxSumCountF64:
						aggProg.Nodes = []Node{F64ColRef(2)}
						aggProg.ValueNode = 0
						oracleProg.Nodes = []Node{ColRef(0), ConstI64(thresh), Binary(OpLt, 0, 1), F64ColRef(2)}
						oracleProg.ValueNode = 3
					case SinkMultiAgg:
						aggProg.Nodes = []Node{ColRef(1), F64ColRef(2)}
						aggProg.Aggs = []AggSpec{
							{Op: AggCount, ValueNode: -1},
							{Op: AggCount, ValueNode: 0},
							{Op: AggSumI64, ValueNode: 0},
							{Op: AggMinI64, ValueNode: 0},
							{Op: AggMaxI64, ValueNode: 0},
							{Op: AggSumF64, ValueNode: 1},
							{Op: AggMinF64, ValueNode: 1},
							{Op: AggMaxF64, ValueNode: 1},
						}
						oracleProg.Nodes = []Node{ColRef(0), ConstI64(thresh), Binary(OpLt, 0, 1), ColRef(1), F64ColRef(2)}
						oracleProg.Aggs = []AggSpec{
							{Op: AggCount, ValueNode: -1},
							{Op: AggCount, ValueNode: 3},
							{Op: AggSumI64, ValueNode: 3},
							{Op: AggMinI64, ValueNode: 3},
							{Op: AggMaxI64, ValueNode: 3},
							{Op: AggSumF64, ValueNode: 4},
							{Op: AggMinF64, ValueNode: 4},
							{Op: AggMaxF64, ValueNode: 4},
						}
					}

					var in EvalInput
					in.RowCount = rows
					in.Cols[0] = c0
					in.Cols[1] = c1
					in.F64Cols[2] = f2
					// For sel_0pct use threshold 0 so zero rows match even with nulls.
					if tc.name == "sel_0pct" {
						filterProg.Nodes[1] = ConstI64(0)
						oracleProg.Nodes[1] = ConstI64(0)
					}
					if tc.name != "sel_100pct" {
						in.ColNulls[0] = n0
					}
					in.ColNulls[1] = n1
					in.ColNulls[2] = n2

					ae, err := NewAdaptiveExecutor(AdaptiveConfig{
						LateMatSelectivity: 0.10,
						MorselRows:         morselRows,
					})
					if err != nil {
						t.Fatalf("NewAdaptiveExecutor: %v", err)
					}
					defer func() { _ = ae.Close() }()

					var got, want EvalResult
					if err := ae.EvalFilterAgg(filterProg, aggProg, &in, &got); err != nil {
						t.Fatalf("EvalFilterAgg: %v", err)
					}
					if err := EvalInterpreted(oracleProg, &in, &want); err != nil {
						t.Fatalf("EvalInterpreted: %v", err)
					}
					assertEvalResultEqual(t, name, oracleProg, got, want)

					st := ae.Stats()
					if tc.wantLate && st.MorselsLateMat == 0 {
						t.Fatalf("%s: expected MorselsLateMat > 0, got %+v", name, st)
					}
					if tc.wantDirect && st.MorselsDirectSIMD == 0 {
						t.Fatalf("%s: expected MorselsDirectSIMD > 0, got %+v", name, st)
					}
					if st.RowsScanned != rows {
						t.Fatalf("%s: RowsScanned got=%d want=%d", name, st.RowsScanned, rows)
					}
				})
			}
		}
	}
}

func TestAdaptiveFilterAggZoneMapMixedMorsels(t *testing.T) {
	const morsel = 1024
	const rows = morsel * 4
	c0 := make([]int64, rows)
	c1 := make([]int64, rows)
	for i := range rows {
		c1[i] = int64(i + 1)
	}
	// Morsel 0: [0..9] -> skip for col0 >= 100
	for i := range morsel {
		c0[i] = int64(i % 10)
	}
	// Morsel 1: [100..199] -> all match for col0 >= 100
	for i := morsel; i < 2*morsel; i++ {
		c0[i] = 100 + int64(i%100)
	}
	// Morsel 2: 1% match (low selectivity -> late mat)
	for i := 2 * morsel; i < 3*morsel; i++ {
		if i%100 == 0 {
			c0[i] = 150
		} else {
			c0[i] = 50
		}
	}
	// Morsel 3: 50% match (high selectivity -> direct SIMD)
	for i := 3 * morsel; i < 4*morsel; i++ {
		if i%2 == 0 {
			c0[i] = 200
		} else {
			c0[i] = 20
		}
	}

	filterProg := &Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(0), ConstI64(100), Binary(OpGe, 0, 1)},
		FilterNode: 2,
		ValueNode:  -1,
		Sink:       SinkFilterIndices,
	}
	aggProg := &Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(0), ConstI64(100), Binary(OpGe, 0, 1), ColRef(1)},
		FilterNode: 2,
		ValueNode:  3,
		Sink:       SinkMinMaxSumCount,
	}

	ae, err := NewAdaptiveExecutor(AdaptiveConfig{
		MorselRows:         morsel,
		LateMatSelectivity: 0.10,
		ZoneMaps: []ZoneMap{
			{Cols: []ColRange{{Min: 0, Max: 9}}},
			{Cols: []ColRange{{Min: 100, Max: 199}}},
			{Cols: []ColRange{{Min: 50, Max: 150}}},
			{Cols: []ColRange{{Min: 20, Max: 200}}},
		},
	})
	if err != nil {
		t.Fatalf("NewAdaptiveExecutor: %v", err)
	}
	defer func() { _ = ae.Close() }()

	var in EvalInput
	in.RowCount = rows
	in.Cols[0] = c0
	in.Cols[1] = c1

	var got, want EvalResult
	if err := ae.EvalFilterAgg(filterProg, aggProg, &in, &got); err != nil {
		t.Fatalf("EvalFilterAgg: %v", err)
	}
	if err := EvalInterpreted(aggProg, &in, &want); err != nil {
		t.Fatalf("EvalInterpreted: %v", err)
	}
	assertEvalResultEqual(t, "mixed_morsels", aggProg, got, want)

	st := ae.Stats()
	if st.MorselsTotal != 4 || st.MorselsZoneSkipped != 1 || st.MorselsLateMat != 1 || st.MorselsDirectSIMD != 2 {
		t.Fatalf("unexpected mixed-morsel stats: %+v", st)
	}
	if st.RowsScanned != 3*morsel {
		t.Fatalf("RowsScanned got=%d want=%d", st.RowsScanned, 3*morsel)
	}
}

func assertGroupMultiAggMatchesOracle(t *testing.T, name string, prog *Program, in *EvalInput, res EvalResult, out *AdaptiveGroupResult) {
	t.Helper()
	// Build oracle using SinkHashGroupMultiAgg with generous power-of-2 capacity.
	hCap := nextPow2Int(max(in.RowCount*2, 128))
	oracleProg := prog.clone()
	oracleProg.Sink = SinkHashGroupMultiAgg
	oracleProg.MaxGroups = 0

	oIn := *in
	oIn.HashKeys = make([]int64, hCap)
	if prog.HasGroupCol2 {
		oIn.HashKeys2 = make([]int64, hCap)
	}
	oIn.HashCounts = make([]uint64, hCap)
	for ai := range prog.Aggs {
		oIn.HashAggVals[ai] = make([]int64, hCap)
		oIn.HashAggCounts[ai] = make([]uint64, hCap)
	}
	var wantRes EvalResult
	if err := EvalInterpreted(&oracleProg, &oIn, &wantRes); err != nil {
		t.Fatalf("%s: EvalInterpreted oracle: %v", name, err)
	}
	if wantRes.HashOverflow {
		t.Fatalf("%s: oracle overflowed", name)
	}
	if res.Count != wantRes.Count {
		t.Fatalf("%s: res.Count got=%d want=%d", name, res.Count, wantRes.Count)
	}
	if out.GroupCount != int(wantRes.HashGroups) {
		t.Fatalf("%s: GroupCount got=%d want=%d (isHash=%v)", name, out.GroupCount, wantRes.HashGroups, out.IsHash)
	}

	type gKey struct{ k1, k2 int64 }
	wantMap := make(map[gKey]int, wantRes.HashGroups)
	for s := range hCap {
		if oIn.HashCounts[s] == 0 {
			continue
		}
		k2 := int64(0)
		if prog.HasGroupCol2 {
			k2 = oIn.HashKeys2[s]
		}
		wantMap[gKey{oIn.HashKeys[s], k2}] = s
	}

	gotSeen := 0
	checkGroup := func(k1, k2 int64, rowCnt uint64, getAgg func(ai int) (uint64, int64)) {
		ws, ok := wantMap[gKey{k1, k2}]
		if !ok {
			t.Fatalf("%s: unexpected group (%d,%d)", name, k1, k2)
		}
		gotSeen++
		if out.IsHash && rowCnt != oIn.HashCounts[ws] {
			t.Fatalf("%s: group (%d,%d) HashCounts got=%d want=%d", name, k1, k2, rowCnt, oIn.HashCounts[ws])
		}
		for ai, a := range prog.Aggs {
			gc, gv := getAgg(ai)
			wc, wv := oIn.HashAggCounts[ai][ws], oIn.HashAggVals[ai][ws]
			if gc != wc {
				t.Fatalf("%s: group (%d,%d) agg[%d] op=%d count got=%d want=%d", name, k1, k2, ai, a.Op, gc, wc)
			}
			if a.Op == AggCount {
				continue
			}
			if wc == 0 {
				continue
			}
			if gv != wv {
				t.Fatalf("%s: group (%d,%d) agg[%d] op=%d val got=%d (%x) want=%d (%x)", name, k1, k2, ai, a.Op, gv, uint64(gv), wv, uint64(wv))
			}
		}
	}

	if out.IsHash {
		for s := range out.HashKeys {
			if out.HashCounts[s] == 0 {
				continue
			}
			k2 := int64(0)
			if prog.HasGroupCol2 {
				k2 = out.HashKeys2[s]
			}
			checkGroup(out.HashKeys[s], k2, out.HashCounts[s], func(ai int) (uint64, int64) {
				var v int64
				if prog.Aggs[ai].Op != AggCount {
					v = out.HashVals[ai][s]
				}
				return out.HashAggCounts[ai][s], v
			})
		}
	} else {
		for g := range out.DenseCounts[0] {
			has := false
			for ai := range prog.Aggs {
				if out.DenseCounts[ai][g] > 0 {
					has = true
					break
				}
			}
			if !has {
				continue
			}
			checkGroup(int64(g), 0, 0, func(ai int) (uint64, int64) {
				var v int64
				if prog.Aggs[ai].Op != AggCount {
					v = out.DenseVals[ai][g]
				}
				return out.DenseCounts[ai][g], v
			})
		}
	}

	if gotSeen != len(wantMap) {
		t.Fatalf("%s: matched %d groups, want %d", name, gotSeen, len(wantMap))
	}
}

func makeGroupedTestProgram(sink SinkKind, maxGroups int, twoCol bool) *Program {
	// Filter: col1 > -500 (col0 = grp1, col1 = valI64, col2 = valF64, col3 = grp2)
	p := &Program{
		NumCols:      4,
		Nodes:        []Node{ColRef(1), ConstI64(-500), Binary(OpGt, 0, 1), F64ColRef(2)},
		FilterNode:   2,
		ValueNode:    -1,
		GroupCol:     0,
		GroupCol2:    3,
		HasGroupCol2: twoCol,
		MaxGroups:    maxGroups,
		Sink:         sink,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggCount, ValueNode: 0},
			{Op: AggSumI64, ValueNode: 0},
			{Op: AggMinI64, ValueNode: 0},
			{Op: AggMaxI64, ValueNode: 0},
			{Op: AggSumF64, ValueNode: 3},
			{Op: AggMinF64, ValueNode: 3},
			{Op: AggMaxF64, ValueNode: 3},
		},
	}
	return p
}

func TestAdaptiveGroupedMultiAggDenseOnly(t *testing.T) {
	const rows = 2048
	rng := rand.New(rand.NewSource(7))
	g1 := make([]int64, rows)
	v1 := make([]int64, rows)
	v2 := make([]float64, rows)
	g2 := make([]int64, rows)
	n0 := make([]uint64, (rows+63)>>6)
	n1 := make([]uint64, (rows+63)>>6)
	n2 := make([]uint64, (rows+63)>>6)

	for i := range rows {
		g1[i] = int64(i % 16) // all in [0, 64)
		v1[i] = int64(rng.Intn(2000) - 800)
		v2[i] = float64(rng.Intn(1000)-500) * 0.5
		if i%19 == 0 {
			adaptiveSetNullBit(n0, i)
		}
		if i%13 == 0 {
			adaptiveSetNullBit(n1, i)
		}
		if i%17 == 0 {
			adaptiveSetNullBit(n2, i)
		}
	}

	prog := makeGroupedTestProgram(SinkGroupMultiAgg, 64, false)
	ae, err := NewAdaptiveExecutor(AdaptiveConfig{
		DenseMaxGroups: 64,
		MorselRows:     512,
	})
	if err != nil {
		t.Fatalf("NewAdaptiveExecutor: %v", err)
	}
	defer func() { _ = ae.Close() }()

	var in EvalInput
	in.RowCount = rows
	in.Cols[0] = g1
	in.Cols[1] = v1
	in.F64Cols[2] = v2
	in.Cols[3] = g2
	in.ColNulls[0] = n0
	in.ColNulls[1] = n1
	in.ColNulls[2] = n2

	// Run twice to confirm scratch pool reuse leaves zero stale state.
	for run := range 2 {
		var res EvalResult
		var out AdaptiveGroupResult
		if err := ae.EvalGroupedMultiAgg(prog, &in, &res, &out); err != nil {
			t.Fatalf("run %d EvalGroupedMultiAgg: %v", run, err)
		}
		if out.IsHash {
			out.Release()
			t.Fatalf("run %d expected dense mode (IsHash=false)", run)
		}
		assertGroupMultiAggMatchesOracle(t, "dense_only", prog, &in, res, &out)
		out.Release()
		out.Release() // idempotent
	}

	st := ae.Stats()
	if st.DenseSpillsToHash != 0 {
		t.Fatalf("expected 0 spills, got %+v", st)
	}
}

func TestAdaptiveGroupedMultiAggDenseToHashSpill(t *testing.T) {
	const morsel = 512
	const rows = morsel * 3
	rng := rand.New(rand.NewSource(99))
	g1 := make([]int64, rows)
	v1 := make([]int64, rows)
	v2 := make([]float64, rows)
	g2 := make([]int64, rows)
	n0 := make([]uint64, (rows+63)>>6)
	n1 := make([]uint64, (rows+63)>>6)
	n2 := make([]uint64, (rows+63)>>6)

	for i := range rows {
		v1[i] = int64(rng.Intn(2000) - 800)
		v2[i] = float64(rng.Intn(2000)-1000) * 0.125
		if i < morsel {
			// Morsel 0: strictly dense [0, 32).
			g1[i] = int64(i % 32)
		} else {
			// Morsel 1 & 2: mix of dense keys, negative keys, high keys, MinInt64/MaxInt64.
			switch i % 11 {
			case 0:
				g1[i] = -int64(i%7 + 1)
			case 1:
				g1[i] = 1000 + int64(i%25)
			case 2:
				g1[i] = math.MinInt64
			case 3:
				g1[i] = math.MaxInt64
			default:
				g1[i] = int64(i % 32)
			}
		}
		if i%23 == 0 {
			adaptiveSetNullBit(n0, i)
		}
		if i%17 == 0 {
			adaptiveSetNullBit(n1, i)
		}
		if i%19 == 0 {
			adaptiveSetNullBit(n2, i)
		}
	}

	prog := makeGroupedTestProgram(SinkHashGroupMultiAgg, 0, false)
	ae, err := NewAdaptiveExecutor(AdaptiveConfig{
		DenseMaxGroups: 64,
		MorselRows:     morsel,
	})
	if err != nil {
		t.Fatalf("NewAdaptiveExecutor: %v", err)
	}
	defer func() { _ = ae.Close() }()

	var in EvalInput
	in.RowCount = rows
	in.Cols[0] = g1
	in.Cols[1] = v1
	in.F64Cols[2] = v2
	in.Cols[3] = g2
	in.ColNulls[0] = n0
	in.ColNulls[1] = n1
	in.ColNulls[2] = n2

	// Run twice to verify clean pool reuse after a dense->hash spill.
	for run := range 2 {
		var res EvalResult
		var out AdaptiveGroupResult
		if err := ae.EvalGroupedMultiAgg(prog, &in, &res, &out); err != nil {
			t.Fatalf("run %d EvalGroupedMultiAgg: %v", run, err)
		}
		if !out.IsHash || out.HashOverflow {
			out.Release()
			t.Fatalf("run %d expected spilled hash mode without overflow, got isHash=%v overflow=%v", run, out.IsHash, out.HashOverflow)
		}
		assertGroupMultiAggMatchesOracle(t, "dense_to_hash_spill", prog, &in, res, &out)
		out.Release()
	}

	st := ae.Stats()
	if st.DenseSpillsToHash != 2 {
		t.Fatalf("expected 2 spills across 2 runs, got %+v", st)
	}
}

func TestAdaptiveGroupedMultiAggHashOverflowGrow(t *testing.T) {
	const rows = 512
	g1 := make([]int64, rows)
	v1 := make([]int64, rows)
	v2 := make([]float64, rows)
	g2 := make([]int64, rows)
	for i := range rows {
		// 512 distinct keys forcing off-heap slab growth beyond initial 64-slot pool.
		g1[i] = int64(10000 + i)
		v1[i] = int64(i + 1)
		v2[i] = float64(i) * 0.5
	}

	pool := NewOffHeapMultiAggScratchPool(nil, 64, MaxAggs, 0)
	ae, err := NewAdaptiveExecutor(AdaptiveConfig{
		DenseMaxGroups: 32,
		MorselRows:     128,
		ScratchPool:    pool,
	})
	if err != nil {
		t.Fatalf("NewAdaptiveExecutor: %v", err)
	}
	defer func() { _ = ae.Close() }()

	prog := makeGroupedTestProgram(SinkHashGroupMultiAgg, 0, false)
	var in EvalInput
	in.RowCount = rows
	in.Cols[0] = g1
	in.Cols[1] = v1
	in.F64Cols[2] = v2
	in.Cols[3] = g2

	var res EvalResult
	var out AdaptiveGroupResult
	if err := ae.EvalGroupedMultiAgg(prog, &in, &res, &out); err != nil {
		t.Fatalf("EvalGroupedMultiAgg: %v", err)
	}
	defer out.Release()
	if !out.IsHash || out.HashOverflow {
		t.Fatalf("expected grown hash table without overflow, got isHash=%v overflow=%v", out.IsHash, out.HashOverflow)
	}
	assertGroupMultiAggMatchesOracle(t, "hash_overflow_grow", prog, &in, res, &out)
}

func TestAdaptiveGroupedMultiAggTwoColComposite(t *testing.T) {
	const rows = 1024
	g1 := make([]int64, rows)
	v1 := make([]int64, rows)
	v2 := make([]float64, rows)
	g2 := make([]int64, rows)
	for i := range rows {
		g1[i] = int64(i % 7)
		g2[i] = int64((i * 3) % 11)
		v1[i] = int64(i - 200)
		v2[i] = float64(i%50) * 0.25
	}

	prog := makeGroupedTestProgram(SinkHashGroupMultiAgg, 0, true)
	ae, err := NewAdaptiveExecutor(AdaptiveConfig{MorselRows: 256})
	if err != nil {
		t.Fatalf("NewAdaptiveExecutor: %v", err)
	}
	defer func() { _ = ae.Close() }()

	var in EvalInput
	in.RowCount = rows
	in.Cols[0] = g1
	in.Cols[1] = v1
	in.F64Cols[2] = v2
	in.Cols[3] = g2

	var res EvalResult
	var out AdaptiveGroupResult
	if err := ae.EvalGroupedMultiAgg(prog, &in, &res, &out); err != nil {
		t.Fatalf("EvalGroupedMultiAgg: %v", err)
	}
	defer out.Release()
	if !out.IsHash {
		t.Fatalf("expected hash mode for 2-col composite GROUP BY")
	}
	assertGroupMultiAggMatchesOracle(t, "two_col_composite", prog, &in, res, &out)
	if st := ae.Stats(); st.DenseSpillsToHash != 0 {
		t.Fatalf("expected 0 dense spills for 2-col GROUP BY, got %+v", st)
	}
}

func TestAdaptiveExecutorConcurrentAndClose(t *testing.T) {
	const rows = 2048
	c0 := make([]int64, rows)
	c1 := make([]int64, rows)
	for i := range rows {
		c0[i] = int64(i % 20)
		c1[i] = int64(i + 1)
	}
	filterProg := &Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(0), ConstI64(10), Binary(OpLt, 0, 1)},
		FilterNode: 2,
		ValueNode:  -1,
		Sink:       SinkFilterIndices,
	}
	aggProg := &Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(1)},
		FilterNode: -1,
		ValueNode:  0,
		Sink:       SinkSumI64,
	}
	grpProg := &Program{
		NumCols:    2,
		Nodes:      []Node{ColRef(1)},
		FilterNode: -1,
		ValueNode:  -1,
		GroupCol:   0,
		Sink:       SinkHashGroupMultiAgg,
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggSumI64, ValueNode: 0},
		},
	}

	var in EvalInput
	in.RowCount = rows
	in.Cols[0] = c0
	in.Cols[1] = c1

	ae, err := NewAdaptiveExecutor(AdaptiveConfig{DenseMaxGroups: 8, MorselRows: 512})
	if err != nil {
		t.Fatalf("NewAdaptiveExecutor: %v", err)
	}

	var wg sync.WaitGroup
	errs := make(chan error, 8)
	for range 4 {
		wg.Add(2)
		go func() {
			defer wg.Done()
			var r EvalResult
			if err := ae.EvalFilterAgg(filterProg, aggProg, &in, &r); err != nil {
				errs <- err
			}
		}()
		go func() {
			defer wg.Done()
			var r EvalResult
			var out AdaptiveGroupResult
			if err := ae.EvalGroupedMultiAgg(grpProg, &in, &r, &out); err != nil {
				errs <- err
				return
			}
			out.Release()
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatalf("concurrent error: %v", err)
	}

	if err := ae.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := ae.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	var r EvalResult
	if err := ae.EvalFilterAgg(filterProg, aggProg, &in, &r); err != ErrCacheClosed {
		t.Fatalf("expected ErrCacheClosed after Close, got %v", err)
	}
	var out AdaptiveGroupResult
	if err := ae.EvalGroupedMultiAgg(grpProg, &in, &r, &out); err != ErrCacheClosed {
		t.Fatalf("expected ErrCacheClosed after Close, got %v", err)
	}
}
