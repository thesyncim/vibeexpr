package exprjit

import (
	"errors"
	"math"
	"math/rand"
	"strings"
	"sync"
	"testing"
)

func eddiesPackUint(vals []uint64, width uint) []byte {
	n := len(vals)
	out := make([]byte, (n*int(width)+7)>>3)
	for r, v := range vals {
		switch width {
		case 2:
			out[r>>2] |= byte((v & 0x3) << (uint(r&3) * 2))
		case 4:
			out[r>>1] |= byte((v & 0xF) << (uint(r&1) * 4))
		case 8:
			out[r] = byte(v)
		case 16:
			off := r << 1
			out[off] = byte(v)
			out[off+1] = byte(v >> 8)
		case 32:
			off := r << 2
			out[off] = byte(v)
			out[off+1] = byte(v >> 8)
			out[off+2] = byte(v >> 16)
			out[off+3] = byte(v >> 24)
		}
	}
	return out
}

func makeCmpConstConjunct(col uint8, op Op, val int64, hint float64) EddiesConjunct {
	return EddiesConjunct{
		Nodes: []Node{
			ColRef(col),
			ConstI64(val),
			Binary(op, 0, 1),
		},
		Root:     2,
		CostHint: hint,
	}
}

func makeExpensiveModConjunct(col uint8, div, want int64, hint float64) EddiesConjunct {
	return EddiesConjunct{
		Nodes: []Node{
			ColRef(col),
			{Op: OpDivConst, A: 0, B: -1, C: -1, Imm: div},
			{Op: OpModConst, A: 1, B: -1, C: -1, Imm: 97},
			ConstI64(want),
			Binary(OpNe, 2, 3),
		},
		Root:     4,
		CostHint: hint,
	}
}

func buildStaticAndProgram(conjuncts []EddiesConjunct, aggProg *Program, numCols int) *Program {
	var sc eddiesScratch
	order := make([]int, len(conjuncts))
	for i := range order {
		order[i] = i
	}
	p, err := buildOrderedConjunctProgram(conjuncts, aggProg, order, numCols, &sc)
	if err != nil {
		panic(err)
	}
	out := p.clone()
	return &out
}

func eddiesDecodePerm(id uint64, k int) []int {
	if k <= 1 {
		return []int{0}
	}
	avail := make([]int, k)
	for i := range k {
		avail[i] = i
	}
	facts := make([]uint64, k)
	facts[0] = 1
	for i := 1; i < k; i++ {
		facts[i] = facts[i-1] * uint64(i)
	}
	out := make([]int, k)
	rem := id
	for i := range k {
		f := facts[k-1-i]
		q := rem / f
		rem %= f
		out[i] = avail[q]
		avail = append(avail[:q], avail[q+1:]...)
	}
	return out
}

func TestEddiesParitySkewed(t *testing.T) {
	const rows = 32768
	rng := rand.New(rand.NewSource(42))

	var in EvalInput
	in.RowCount = rows
	for c := range 6 {
		in.Cols[c] = make([]int64, rows)
		bm := make([]uint64, (rows+63)>>6)
		for r := range rows {
			switch c {
			case 0:
				in.Cols[c][r] = int64(rng.Intn(100)) // != 999 passes ~99%
			case 1:
				in.Cols[c][r] = int64(rng.Intn(100)) // < 95 passes ~95%
			case 2:
				in.Cols[c][r] = int64(rng.Intn(100)) // >= 20 passes ~80%
			case 3:
				in.Cols[c][r] = int64(rng.Intn(100)) // < 50 passes ~50%
			case 4:
				if rng.Intn(200) == 0 {
					in.Cols[c][r] = 7 // == 7 passes ~0.5%
				} else {
					in.Cols[c][r] = int64(10 + rng.Intn(100))
				}
			case 5:
				in.Cols[c][r] = int64(rng.Intn(1000) - 500)
			}
			if rng.Intn(32) == 0 {
				bm[r>>6] |= uint64(1) << uint(r&63)
			}
		}
		in.ColNulls[c] = bm
	}

	// Worst static order: unselective expensive first, ultra-selective cheap last.
	conjuncts := []EddiesConjunct{
		makeExpensiveModConjunct(0, 3, -999, 10.0),
		makeCmpConstConjunct(1, OpLt, 95, 1.0),
		makeCmpConstConjunct(2, OpGe, 20, 1.0),
		makeCmpConstConjunct(3, OpLt, 50, 1.0),
		makeCmpConstConjunct(4, OpEq, 7, 1.0),
	}

	sinks := []struct {
		name string
		agg  *Program
	}{
		{
			name: "Count",
			agg: &Program{
				Nodes:      []Node{ConstI64(1)},
				NumCols:    6,
				FilterNode: -1,
				ValueNode:  -1,
				GroupCol:   -1,
				GroupCol2:  -1,
				Sink:       SinkCount,
			},
		},
		{
			name: "SumI64",
			agg: &Program{
				Nodes:      []Node{ColRef(5)},
				NumCols:    6,
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   -1,
				GroupCol2:  -1,
				Sink:       SinkSumI64,
			},
		},
		{
			name: "MinMaxSumCount",
			agg: &Program{
				Nodes:      []Node{ColRef(5)},
				NumCols:    6,
				FilterNode: -1,
				ValueNode:  0,
				GroupCol:   -1,
				GroupCol2:  -1,
				Sink:       SinkMinMaxSumCount,
			},
		},
		{
			name: "MultiAgg",
			agg: &Program{
				Nodes:      []Node{ColRef(5)},
				NumCols:    6,
				FilterNode: -1,
				ValueNode:  -1,
				GroupCol:   -1,
				GroupCol2:  -1,
				Sink:       SinkMultiAgg,
				Aggs: []AggSpec{
					{Op: AggCount, ValueNode: -1},
					{Op: AggSumI64, ValueNode: 0},
					{Op: AggMinI64, ValueNode: 0},
					{Op: AggMaxI64, ValueNode: 0},
				},
			},
		},
	}

	exec, err := NewEddiesExecutor(nil, EddiesConfig{
		ProfileRows:       1024,
		ReprofileInterval: 64,
		MorselRows:        8192,
	})
	if err != nil {
		t.Fatalf("NewEddiesExecutor: %v", err)
	}
	defer func() { _ = exec.Close() }()

	for _, tc := range sinks {
		t.Run(tc.name, func(t *testing.T) {
			staticProg := buildStaticAndProgram(conjuncts, tc.agg, 6)
			var want, got EvalResult
			if err := EvalInterpreted(staticProg, &in, &want); err != nil {
				t.Fatalf("EvalInterpreted: %v", err)
			}
			if err := exec.EvalConjunctAgg(conjuncts, tc.agg, &in, &got); err != nil {
				t.Fatalf("EvalConjunctAgg: %v", err)
			}
			assertEvalResultEqual(t, tc.name, tc.agg, got, want)
		})
	}

	st := exec.Stats()
	if st.ProfiledMorsels == 0 {
		t.Fatalf("expected ProfiledMorsels > 0, got %+v", st)
	}
	if st.ReorderCount == 0 {
		t.Fatalf("expected ReorderCount > 0 on skewed query, got %+v", st)
	}
	if st.SelectedOrderIdx == st.InitialOrderIdx {
		t.Fatalf("expected SelectedOrderIdx != InitialOrderIdx, got %+v", st)
	}
	order := eddiesDecodePerm(st.SelectedOrderIdx, len(conjuncts))
	if order[0] != 4 {
		t.Fatalf("expected most selective cheap conjunct 4 at slot 0, got order %v (sel=%v cost=%v)", order, st.ConjunctSelectivity, st.ConjunctCostNs)
	}
}

func TestEddiesParityCorrelated(t *testing.T) {
	const rows = 8192
	rng := rand.New(rand.NewSource(99))

	var in EvalInput
	in.RowCount = rows
	for c := range 4 {
		in.Cols[c] = make([]int64, rows)
		in.ColNulls[c] = make([]uint64, (rows+63)>>6)
	}
	for r := range rows {
		base := int64(rng.Intn(10))
		in.Cols[0][r] = base
		in.Cols[1][r] = base * 2 // strongly correlated with col0
		in.Cols[2][r] = int64(rng.Intn(3))
		in.Cols[3][r] = int64(r%17 - 8)
		// Deliberate 3VL matrix at start of table.
		if r < 16 {
			if (r & 1) != 0 {
				adaptiveSetNullBit(in.ColNulls[0], r)
			}
			if (r & 2) != 0 {
				adaptiveSetNullBit(in.ColNulls[1], r)
			}
			if (r & 4) != 0 {
				adaptiveSetNullBit(in.ColNulls[2], r)
			}
			if (r & 8) != 0 {
				adaptiveSetNullBit(in.ColNulls[3], r)
			}
			continue
		}
		for c := range 4 {
			if rng.Intn(5) == 0 {
				adaptiveSetNullBit(in.ColNulls[c], r)
			}
		}
	}

	conjuncts := []EddiesConjunct{
		makeCmpConstConjunct(0, OpGe, 3, 1.0),
		makeCmpConstConjunct(1, OpLe, 10, 1.0),
		makeCmpConstConjunct(2, OpEq, 1, 1.0),
	}
	agg := &Program{
		Nodes:      []Node{ColRef(3)},
		NumCols:    4,
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		GroupCol2:  -1,
		Sink:       SinkMinMaxSumCount,
	}

	exec, err := NewEddiesExecutor(nil, EddiesConfig{
		ProfileRows:       512,
		ReprofileInterval: 2,
		MorselRows:        1024,
	})
	if err != nil {
		t.Fatalf("NewEddiesExecutor: %v", err)
	}
	defer func() { _ = exec.Close() }()

	staticProg := buildStaticAndProgram(conjuncts, agg, 4)
	var want, got EvalResult
	if err := EvalInterpreted(staticProg, &in, &want); err != nil {
		t.Fatalf("EvalInterpreted: %v", err)
	}
	if err := exec.EvalConjunctAgg(conjuncts, agg, &in, &got); err != nil {
		t.Fatalf("EvalConjunctAgg: %v", err)
	}
	assertEvalResultEqual(t, "correlated", agg, got, want)
}

func TestEddiesRegimeShift(t *testing.T) {
	const morselRows = 1024
	const halfMorsels = 8
	const totalRows = morselRows * halfMorsels * 2
	rng := rand.New(rand.NewSource(7))

	var in EvalInput
	in.RowCount = totalRows
	for c := range 5 {
		in.Cols[c] = make([]int64, totalRows)
		in.ColNulls[c] = make([]uint64, (totalRows+63)>>6)
	}

	for r := range totalRows {
		firstHalf := r < totalRows/2
		if firstHalf {
			// Regime 1: conjunct 0 passes ~99%, conjunct 3 passes ~0.5%.
			in.Cols[0][r] = 1
			if rng.Intn(100) == 0 {
				in.Cols[0][r] = 0
			}
			in.Cols[1][r] = 1
			in.Cols[2][r] = 1
			if rng.Intn(200) == 0 {
				in.Cols[3][r] = 1
			}
		} else {
			// Regime 2: flipped! Conjunct 0 passes ~0.5%, conjunct 3 passes ~99%.
			if rng.Intn(200) == 0 {
				in.Cols[0][r] = 1
			}
			in.Cols[1][r] = 1
			in.Cols[2][r] = 1
			in.Cols[3][r] = 1
			if rng.Intn(100) == 0 {
				in.Cols[3][r] = 0
			}
		}
		in.Cols[4][r] = int64(r%100 - 50)
		if rng.Intn(64) == 0 {
			adaptiveSetNullBit(in.ColNulls[0], r)
		}
		if rng.Intn(64) == 0 {
			adaptiveSetNullBit(in.ColNulls[3], r)
		}
	}

	conjuncts := []EddiesConjunct{
		makeCmpConstConjunct(0, OpEq, 1, 1.0),
		makeCmpConstConjunct(1, OpEq, 1, 1.0),
		makeCmpConstConjunct(2, OpEq, 1, 1.0),
		makeCmpConstConjunct(3, OpEq, 1, 1.0),
	}
	agg := &Program{
		Nodes:      []Node{ColRef(4)},
		NumCols:    5,
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		GroupCol2:  -1,
		Sink:       SinkSumI64,
	}

	exec, err := NewEddiesExecutor(nil, EddiesConfig{
		ProfileRows:       512,
		ReprofileInterval: 4,
		MorselRows:        morselRows,
	})
	if err != nil {
		t.Fatalf("NewEddiesExecutor: %v", err)
	}
	defer func() { _ = exec.Close() }()

	// Run first half, check slot 0 == 3.
	firstIn := in
	firstIn.RowCount = totalRows / 2
	for c := range 5 {
		firstIn.Cols[c] = in.Cols[c][:totalRows/2]
		firstIn.ColNulls[c] = in.ColNulls[c][:(totalRows/2+63)>>6]
	}
	var got1, want1 EvalResult
	staticProg := buildStaticAndProgram(conjuncts, agg, 5)
	if err := EvalInterpreted(staticProg, &firstIn, &want1); err != nil {
		t.Fatalf("EvalInterpreted half1: %v", err)
	}
	if err := exec.EvalConjunctAgg(conjuncts, agg, &firstIn, &got1); err != nil {
		t.Fatalf("EvalConjunctAgg half1: %v", err)
	}
	assertEvalResultEqual(t, "regime1", agg, got1, want1)
	st1 := exec.Stats()
	order1 := eddiesDecodePerm(st1.SelectedOrderIdx, len(conjuncts))
	if order1[0] != 3 {
		t.Fatalf("regime1: expected conjunct 3 at slot 0, got order %v (sel=%v cost=%v)", order1, st1.ConjunctSelectivity, st1.ConjunctCostNs)
	}
	reorders1 := st1.ReorderCount

	// Run second half across the same executor, proving mid-scan adaptation flips slot 0 -> 0.
	secondIn := in
	half := totalRows / 2
	secondIn.RowCount = half
	for c := range 5 {
		secondIn.Cols[c] = in.Cols[c][half:]
		secondIn.ColNulls[c] = in.ColNulls[c][half>>6:]
	}
	var got2, want2 EvalResult
	if err := EvalInterpreted(staticProg, &secondIn, &want2); err != nil {
		t.Fatalf("EvalInterpreted half2: %v", err)
	}
	if err := exec.EvalConjunctAgg(conjuncts, agg, &secondIn, &got2); err != nil {
		t.Fatalf("EvalConjunctAgg half2: %v", err)
	}
	assertEvalResultEqual(t, "regime2", agg, got2, want2)
	st2 := exec.Stats()
	order2 := eddiesDecodePerm(st2.SelectedOrderIdx, len(conjuncts))
	if st2.ReorderCount <= reorders1 {
		t.Fatalf("expected ReorderCount to increase after regime shift: before=%d after=%d (order1=%v order2=%v)", reorders1, st2.ReorderCount, order1, order2)
	}
	if order2[0] != 0 {
		t.Fatalf("regime2: expected conjunct 0 at slot 0 after flip, got order %v (sel=%v cost=%v)", order2, st2.ConjunctSelectivity, st2.ConjunctCostNs)
	}

	// Also verify a single continuous call spanning both regimes reorders mid-scan and keeps exact parity.
	execFull, err := NewEddiesExecutor(nil, EddiesConfig{
		ProfileRows:       512,
		ReprofileInterval: 4,
		MorselRows:        morselRows,
	})
	if err != nil {
		t.Fatalf("NewEddiesExecutor full: %v", err)
	}
	defer func() { _ = execFull.Close() }()
	var gotFull, wantFull EvalResult
	if err := EvalInterpreted(staticProg, &in, &wantFull); err != nil {
		t.Fatalf("EvalInterpreted full: %v", err)
	}
	if err := execFull.EvalConjunctAgg(conjuncts, agg, &in, &gotFull); err != nil {
		t.Fatalf("EvalConjunctAgg full: %v", err)
	}
	assertEvalResultEqual(t, "regime-full", agg, gotFull, wantFull)
	stFull := execFull.Stats()
	if stFull.ReorderCount < 2 {
		t.Fatalf("expected >= 2 reorders on full regime-shifting scan (initial->regime1->regime2), got %+v", stFull)
	}
	orderFull := eddiesDecodePerm(stFull.SelectedOrderIdx, len(conjuncts))
	if orderFull[0] != 0 {
		t.Fatalf("regime-full: expected final slot 0 == 0, got order %v", orderFull)
	}
}

func TestEddiesEdgeCases(t *testing.T) {
	exec, err := NewEddiesExecutor(nil, EddiesConfig{
		ProfileRows:       64,
		ReprofileInterval: 4,
		MorselRows:        100, // deliberately unaligned to 64
	})
	if err != nil {
		t.Fatalf("NewEddiesExecutor: %v", err)
	}

	agg := &Program{
		Nodes:      []Node{ColRef(1)},
		NumCols:    2,
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		GroupCol2:  -1,
		Sink:       SinkSumI64,
	}

	// Nil / invalid guards.
	var res EvalResult
	var empty EvalInput
	if !errors.Is(exec.EvalConjunctAgg(nil, nil, &empty, &res), ErrBounds) {
		t.Fatalf("expected ErrBounds for nil aggProg")
	}
	if !errors.Is(exec.EvalConjunctAgg(nil, agg, nil, &res), ErrBounds) {
		t.Fatalf("expected ErrBounds for nil input")
	}
	if !errors.Is(exec.EvalConjunctAgg(nil, agg, &empty, nil), ErrBounds) {
		t.Fatalf("expected ErrBounds for nil result")
	}
	badAgg := &Program{Nodes: []Node{ColRef(0)}, NumCols: 1, FilterNode: -1, ValueNode: 0, Sink: SinkProjectI64}
	if !errors.Is(exec.EvalConjunctAgg(nil, badAgg, &empty, &res), ErrInvalidIR) {
		t.Fatalf("expected ErrInvalidIR for non-agg sink")
	}

	// Zero rows.
	if err := exec.EvalConjunctAgg(nil, agg, &empty, &res); err != nil {
		t.Fatalf("zero rows nil conjuncts: %v", err)
	}
	conj := []EddiesConjunct{makeCmpConstConjunct(0, OpGt, 5, 1.0)}
	if err := exec.EvalConjunctAgg(conj, agg, &empty, &res); err != nil {
		t.Fatalf("zero rows with conjuncts: %v", err)
	}

	// Unaligned morsel size with NULLs and aggProg.FilterNode >= 0.
	const rows = 333
	rng := rand.New(rand.NewSource(123))
	in := EvalInput{RowCount: rows}
	for c := range 2 {
		in.Cols[c] = make([]int64, rows)
		in.ColNulls[c] = make([]uint64, (rows+63)>>6)
		for r := range rows {
			in.Cols[c][r] = int64(rng.Intn(20))
			if rng.Intn(4) == 0 {
				adaptiveSetNullBit(in.ColNulls[c], r)
			}
		}
	}
	aggWithFilter := &Program{
		Nodes: []Node{
			ColRef(1),
			ConstI64(10),
			Binary(OpLt, 0, 1),
		},
		NumCols:    2,
		FilterNode: 2,
		ValueNode:  0,
		GroupCol:   -1,
		GroupCol2:  -1,
		Sink:       SinkSumI64,
	}
	staticProg := buildStaticAndProgram(conj, aggWithFilter, 2)
	var want, got EvalResult
	if err := EvalInterpreted(staticProg, &in, &want); err != nil {
		t.Fatalf("EvalInterpreted unaligned: %v", err)
	}
	if err := exec.EvalConjunctAgg(conj, aggWithFilter, &in, &got); err != nil {
		t.Fatalf("EvalConjunctAgg unaligned: %v", err)
	}
	assertEvalResultEqual(t, "unaligned-with-filter", aggWithFilter, got, want)

	// Zero conjuncts with non-empty input.
	var want0, got0 EvalResult
	if err := EvalInterpreted(agg, &in, &want0); err != nil {
		t.Fatalf("EvalInterpreted 0 conj: %v", err)
	}
	if err := exec.EvalConjunctAgg(nil, agg, &in, &got0); err != nil {
		t.Fatalf("EvalConjunctAgg 0 conj: %v", err)
	}
	assertEvalResultEqual(t, "0-conj", agg, got0, want0)

	// Bounds error on short column.
	shortIn := EvalInput{RowCount: 16}
	shortIn.Cols[0] = make([]int64, 4)
	shortIn.Cols[1] = make([]int64, 16)
	if !errors.Is(exec.EvalConjunctAgg(conj, agg, &shortIn, &res), ErrBounds) {
		t.Fatalf("expected ErrBounds on short column")
	}

	// Close idempotency and use-after-close.
	if err := exec.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := exec.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
	if !errors.Is(exec.EvalConjunctAgg(conj, agg, &in, &res), ErrCacheClosed) {
		t.Fatalf("expected ErrCacheClosed after Close")
	}
}

func TestEddiesConcurrent(t *testing.T) {
	const rows = 4096
	rng := rand.New(rand.NewSource(55))
	in := EvalInput{RowCount: rows}
	for c := range 4 {
		in.Cols[c] = make([]int64, rows)
		in.ColNulls[c] = make([]uint64, (rows+63)>>6)
		for r := range rows {
			in.Cols[c][r] = int64(rng.Intn(20))
			if rng.Intn(16) == 0 {
				adaptiveSetNullBit(in.ColNulls[c], r)
			}
		}
	}
	conjuncts := []EddiesConjunct{
		makeCmpConstConjunct(0, OpLt, 18, 1.0),
		makeCmpConstConjunct(1, OpEq, 3, 1.0),
		makeCmpConstConjunct(2, OpGe, 5, 1.0),
	}
	agg := &Program{
		Nodes:      []Node{ColRef(3)},
		NumCols:    4,
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		GroupCol2:  -1,
		Sink:       SinkSumI64,
	}
	staticProg := buildStaticAndProgram(conjuncts, agg, 4)
	var want EvalResult
	if err := EvalInterpreted(staticProg, &in, &want); err != nil {
		t.Fatalf("EvalInterpreted: %v", err)
	}

	exec, err := NewEddiesExecutor(nil, EddiesConfig{
		ProfileRows:       256,
		ReprofileInterval: 4,
		MorselRows:        1024,
	})
	if err != nil {
		t.Fatalf("NewEddiesExecutor: %v", err)
	}
	defer func() { _ = exec.Close() }()

	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 16 {
				var got EvalResult
				if err := exec.EvalConjunctAgg(conjuncts, agg, &in, &got); err != nil {
					errCh <- err
					return
				}
				if got.Count != want.Count || got.Sum != want.Sum {
					errCh <- errors.New("concurrent result mismatch")
					return
				}
				_ = exec.Stats()
			}
		}()
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent error: %v", err)
	}
}

func TestEddiesWarmAllocs(t *testing.T) {
	const rows = 4096
	rng := rand.New(rand.NewSource(77))
	in := EvalInput{RowCount: rows}
	for c := range 4 {
		in.Cols[c] = make([]int64, rows)
		for r := range rows {
			in.Cols[c][r] = int64(rng.Intn(100))
		}
	}
	conjuncts := []EddiesConjunct{
		makeCmpConstConjunct(0, OpLt, 90, 1.0),
		makeCmpConstConjunct(1, OpEq, 7, 1.0),
		makeCmpConstConjunct(2, OpGe, 10, 1.0),
	}
	agg := &Program{
		Nodes:      []Node{ColRef(3)},
		NumCols:    4,
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		GroupCol2:  -1,
		Sink:       SinkSumI64,
	}

	exec, err := NewEddiesExecutor(nil, EddiesConfig{
		ProfileRows:       512,
		ReprofileInterval: 64,
		MorselRows:        4096,
	})
	if err != nil {
		t.Fatalf("NewEddiesExecutor: %v", err)
	}
	defer func() { _ = exec.Close() }()

	// Warm up cache.
	var res EvalResult
	if err := exec.EvalConjunctAgg(conjuncts, agg, &in, &res); err != nil {
		t.Fatalf("warmup: %v", err)
	}
	if raceEnabled {
		t.Skip("exact 0-alloc check skipped under -race")
	}
	allocs := testing.AllocsPerRun(50, func() {
		if err := exec.EvalConjunctAgg(conjuncts, agg, &in, &res); err != nil {
			t.Fatalf("eval: %v", err)
		}
	})
	if allocs != 0 {
		t.Fatalf("expected 0 allocs/op warm, got %.2f", allocs)
	}
}

func TestEddiesWithDictPredConjuncts(t *testing.T) {
	const rows = 4096
	rng := rand.New(rand.NewSource(31))

	smallDict := []string{"alpha", "beta", "gamma", "delta"}
	largeDict := make([]string, 100)
	for i := range largeDict {
		if i%10 == 0 {
			largeDict[i] = "us-" + string(rune('a'+(i/10)))
		} else {
			largeDict[i] = "eu-" + string(rune('0'+(i%10)))
		}
	}

	codes0 := make([]uint64, rows)
	codes1 := make([]uint64, rows)
	vals2 := make([]int64, rows)
	n0 := make([]uint64, (rows+63)>>6)
	n1 := make([]uint64, (rows+63)>>6)
	for r := range rows {
		codes0[r] = uint64(rng.Intn(len(smallDict)))
		codes1[r] = uint64(rng.Intn(len(largeDict)))
		vals2[r] = int64(rng.Intn(500))
		if rng.Intn(20) == 0 {
			adaptiveSetNullBit(n0, r)
		}
		if rng.Intn(20) == 0 {
			adaptiveSetNullBit(n1, r)
		}
	}

	pSmall, bmSmall, ok := RewriteDictPredicate(smallDict, 0, 2, DictPredIn, "", []string{"beta", "delta"})
	if !ok || bmSmall != nil {
		t.Fatalf("small dict rewrite failed: ok=%v bm=%v", ok, bmSmall)
	}
	pLarge, bmLarge, ok := RewriteDictPredicate(largeDict, 1, 8, DictPredPrefix, "us-", nil)
	if !ok || bmLarge == nil {
		t.Fatalf("large dict rewrite failed: ok=%v bmLen=%d", ok, len(bmLarge))
	}

	in := EvalInput{
		RowCount:   rows,
		Bitset:     bmLarge,
		BitsetBits: uint64(len(largeDict)),
	}
	in.CompressedCols[0] = eddiesPackUint(codes0, 2)
	in.CompressedCols[1] = eddiesPackUint(codes1, 8)
	in.Cols[2] = vals2
	in.ColNulls[0] = n0
	in.ColNulls[1] = n1

	conjuncts := []EddiesConjunct{
		{Nodes: pSmall.Nodes, Root: int32(pSmall.FilterNode), CostHint: 1.0},
		{Nodes: pLarge.Nodes, Root: int32(pLarge.FilterNode), CostHint: 2.0},
	}
	agg := &Program{
		Nodes:      []Node{ColRef(2)},
		NumCols:    3,
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		GroupCol2:  -1,
		Sink:       SinkSumI64,
	}

	exec, err := NewEddiesExecutor(nil, EddiesConfig{
		ProfileRows:       512,
		ReprofileInterval: 2,
		MorselRows:        1024,
	})
	if err != nil {
		t.Fatalf("NewEddiesExecutor: %v", err)
	}
	defer func() { _ = exec.Close() }()

	staticProg := buildStaticAndProgram(conjuncts, agg, 3)
	var want, got EvalResult
	if err := EvalInterpreted(staticProg, &in, &want); err != nil {
		t.Fatalf("EvalInterpreted: %v", err)
	}
	if err := exec.EvalConjunctAgg(conjuncts, agg, &in, &got); err != nil {
		t.Fatalf("EvalConjunctAgg: %v", err)
	}
	assertEvalResultEqual(t, "eddies-dict", agg, got, want)
}

func dictOracleCount(dict []string, codes []uint64, nulls []uint64, kind DictPredKind, target string, inSet []string) uint64 {
	set := make(map[string]struct{}, len(inSet))
	for _, s := range inSet {
		set[s] = struct{}{}
	}
	var cnt uint64
	for r, c := range codes {
		if len(nulls) > 0 && (nulls[r>>6]&(uint64(1)<<uint(r&63))) != 0 {
			continue
		}
		if int(c) >= len(dict) {
			continue
		}
		s := dict[c]
		var m bool
		switch kind {
		case DictPredEq:
			m = s == target
		case DictPredNotEq:
			m = s != target
		case DictPredPrefix:
			m = strings.HasPrefix(s, target)
		case DictPredIn:
			_, m = set[s]
		}
		if m {
			cnt++
		}
	}
	return cnt
}

func dictOracleIsNullCount(nulls []uint64, n int) uint64 {
	var cnt uint64
	for r := range n {
		if (nulls[r>>6] & (uint64(1) << uint(r&63))) != 0 {
			cnt++
		}
	}
	return cnt
}

func TestDictPredRewriterSmall(t *testing.T) {
	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()

	widths := []struct {
		width    uint64
		dictSize int
	}{
		{2, 4},
		{4, 16},
		{8, 64},
		{16, 64},
	}

	rng := rand.New(rand.NewSource(2026))
	const rows = 512

	for _, wc := range widths {
		dict := make([]string, wc.dictSize)
		for i := range dict {
			switch i % 4 {
			case 0:
				dict[i] = "us-" + string(rune('a'+(i%26)))
			case 1:
				dict[i] = "eu-" + string(rune('a'+(i%26)))
			case 2:
				dict[i] = "ap-" + string(rune('a'+(i%26)))
			default:
				dict[i] = "sa-" + string(rune('a'+(i%26)))
			}
		}

		codes := make([]uint64, rows)
		nulls := make([]uint64, (rows+63)>>6)
		for r := range rows {
			codes[r] = uint64(rng.Intn(wc.dictSize))
			if rng.Intn(8) == 0 {
				adaptiveSetNullBit(nulls, r)
			}
		}
		packed := eddiesPackUint(codes, uint(wc.width))
		in := EvalInput{RowCount: rows}
		in.CompressedCols[0] = packed
		in.ColNulls[0] = nulls

		cases := []struct {
			name   string
			kind   DictPredKind
			target string
			inSet  []string
		}{
			{"EqHit", DictPredEq, dict[0], nil},
			{"EqMiss", DictPredEq, "nonexistent", nil},
			{"NotEqHit", DictPredNotEq, dict[0], nil},
			{"NotEqAllMatch", DictPredNotEq, "nonexistent", nil},
			{"PrefixHit", DictPredPrefix, "us-", nil},
			{"PrefixMiss", DictPredPrefix, "zz-", nil},
			{"InSmall", DictPredIn, "", []string{dict[0], dict[wc.dictSize-1], "missing"}},
			{"InEmpty", DictPredIn, "", nil},
		}
		if wc.dictSize >= 12 {
			bigIn := make([]string, 10)
			for i := range bigIn {
				bigIn[i] = dict[i*1]
			}
			cases = append(cases, struct {
				name   string
				kind   DictPredKind
				target string
				inSet  []string
			}{"InLargeSet", DictPredIn, "", bigIn})
		}

		for _, tc := range cases {
			p, bm, ok := RewriteDictPredicate(dict, 0, wc.width, tc.kind, tc.target, tc.inSet)
			if !ok {
				t.Fatalf("w=%d %s: RewriteDictPredicate returned ok=false", wc.width, tc.name)
			}
			if bm != nil {
				t.Fatalf("w=%d %s: expected nil bitmap for len(dict)<=64, got len=%d", wc.width, tc.name, len(bm))
			}
			if p.Nodes[0].Op != OpColRefBitPacked || p.Nodes[1].Op != OpInBitset64 {
				t.Fatalf("w=%d %s: expected OpColRefBitPacked+OpInBitset64, got %v,%v", wc.width, tc.name, p.Nodes[0].Op, p.Nodes[1].Op)
			}

			wantCnt := dictOracleCount(dict, codes, nulls, tc.kind, tc.target, tc.inSet)
			var interpRes, jitRes EvalResult
			if err := EvalInterpreted(p, &in, &interpRes); err != nil {
				t.Fatalf("w=%d %s EvalInterpreted: %v", wc.width, tc.name, err)
			}
			if err := cache.Eval(p, &in, &jitRes); err != nil {
				t.Fatalf("w=%d %s cache.Eval: %v", wc.width, tc.name, err)
			}
			if interpRes.Count != wantCnt || jitRes.Count != wantCnt {
				t.Fatalf("w=%d %s: count got interp=%d jit=%d want=%d", wc.width, tc.name, interpRes.Count, jitRes.Count, wantCnt)
			}

			// Verify 3VL NULL propagation: IS NULL(pred) must equal null count (even for empty match & NotEq!).
			isNullProg := p.clone()
			isNullProg.Nodes = append(isNullProg.Nodes, Unary(OpIsNull, int32(isNullProg.FilterNode)))
			isNullProg.FilterNode = len(isNullProg.Nodes) - 1
			var nullInterp, nullJIT EvalResult
			if err := EvalInterpreted(&isNullProg, &in, &nullInterp); err != nil {
				t.Fatalf("w=%d %s IS NULL interp: %v", wc.width, tc.name, err)
			}
			if err := cache.Eval(&isNullProg, &in, &nullJIT); err != nil {
				t.Fatalf("w=%d %s IS NULL jit: %v", wc.width, tc.name, err)
			}
			wantNulls := dictOracleIsNullCount(nulls, rows)
			if nullInterp.Count != wantNulls || nullJIT.Count != wantNulls {
				t.Fatalf("w=%d %s 3VL IS NULL: interp=%d jit=%d want=%d", wc.width, tc.name, nullInterp.Count, nullJIT.Count, wantNulls)
			}
		}
	}

	// Empty-match NotEq: all entries equal target, NULL rows must stay NULL.
	sameDict := []string{"x", "x", "x", "x"}
	p, bm, ok := RewriteDictPredicate(sameDict, 0, 2, DictPredNotEq, "x", nil)
	if !ok || bm != nil || p.Nodes[1].Mask != 0 {
		t.Fatalf("sameDict NotEq: ok=%v bm=%v mask=%x", ok, bm, p.Nodes[1].Mask)
	}
	codes := []uint64{0, 1, 2, 3}
	nulls := []uint64{0b0101} // rows 0 and 2 NULL
	in := EvalInput{RowCount: 4}
	in.CompressedCols[0] = eddiesPackUint(codes, 2)
	in.ColNulls[0] = nulls
	var res EvalResult
	if err := cache.Eval(p, &in, &res); err != nil || res.Count != 0 {
		t.Fatalf("sameDict NotEq: err=%v count=%d", err, res.Count)
	}
	notProg := p.clone()
	notProg.Nodes = append(notProg.Nodes, Unary(OpNot, int32(notProg.FilterNode)))
	notProg.FilterNode = len(notProg.Nodes) - 1
	var notRes EvalResult
	if err := cache.Eval(&notProg, &in, &notRes); err != nil || notRes.Count != 2 {
		t.Fatalf("NOT(sameDict NotEq) should match only non-NULL rows (2), got err=%v count=%d", err, notRes.Count)
	}
}

func TestDictPredRewriterLarge(t *testing.T) {
	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()

	const dictSize = 200
	dict := make([]string, dictSize)
	for i := range dict {
		if i%5 == 0 {
			dict[i] = "prod-" + string(rune('a'+(i%26)))
		} else {
			dict[i] = "dev-" + string(rune('0'+(i%10)))
		}
	}

	const rows = 1024
	rng := rand.New(rand.NewSource(808))
	codes := make([]uint64, rows)
	nulls := make([]uint64, (rows+63)>>6)
	for r := range rows {
		if r%97 == 0 {
			codes[r] = 240 // out-of-range code (> len(dict))
		} else {
			codes[r] = uint64(rng.Intn(dictSize))
		}
		if rng.Intn(10) == 0 {
			adaptiveSetNullBit(nulls, r)
		}
	}

	for _, width := range []uint64{8, 16} {
		inBase := EvalInput{RowCount: rows}
		inBase.CompressedCols[0] = eddiesPackUint(codes, uint(width))
		inBase.ColNulls[0] = nulls

		cases := []struct {
			name      string
			kind      DictPredKind
			target    string
			inSet     []string
			wantEmpty bool
		}{
			{"EqHit", DictPredEq, dict[123], nil, false},
			{"EqMiss", DictPredEq, "nope", nil, true},
			{"NotEqHit", DictPredNotEq, dict[123], nil, false},
			{"PrefixHit", DictPredPrefix, "prod-", nil, false},
			{"PrefixMiss", DictPredPrefix, "zzz-", nil, true},
			{"InHit", DictPredIn, "", []string{dict[1], dict[65], dict[199]}, false},
			{"InEmpty", DictPredIn, "", nil, true},
		}

		for _, tc := range cases {
			p, bm, ok := RewriteDictPredicate(dict, 0, width, tc.kind, tc.target, tc.inSet)
			if !ok {
				t.Fatalf("large w=%d %s: ok=false", width, tc.name)
			}
			if tc.wantEmpty {
				if bm != nil {
					t.Fatalf("large w=%d %s: expected nil bitmap on empty match", width, tc.name)
				}
				if p.Nodes[1].Op != OpInBitset64 || p.Nodes[1].Mask != 0 {
					t.Fatalf("large w=%d %s: expected OpInBitset64 mask 0, got %+v", width, tc.name, p.Nodes[1])
				}
			} else {
				if len(bm) != (dictSize+63)>>6 {
					t.Fatalf("large w=%d %s: bitmap len=%d want=%d", width, tc.name, len(bm), (dictSize+63)>>6)
				}
				if p.Nodes[0].Op != OpColRefBitPacked || p.Nodes[1].Op != OpBitsetLookup {
					t.Fatalf("large w=%d %s: expected OpColRefBitPacked+OpBitsetLookup, got %v,%v", width, tc.name, p.Nodes[0].Op, p.Nodes[1].Op)
				}
			}

			in := inBase
			in.Bitset = bm
			in.BitsetBits = uint64(len(dict))

			wantCnt := dictOracleCount(dict, codes, nulls, tc.kind, tc.target, tc.inSet)
			var interpRes, jitRes EvalResult
			if err := EvalInterpreted(p, &in, &interpRes); err != nil {
				t.Fatalf("large w=%d %s EvalInterpreted: %v", width, tc.name, err)
			}
			if err := cache.Eval(p, &in, &jitRes); err != nil {
				t.Fatalf("large w=%d %s cache.Eval: %v", width, tc.name, err)
			}
			if interpRes.Count != wantCnt || jitRes.Count != wantCnt {
				t.Fatalf("large w=%d %s: count interp=%d jit=%d want=%d", width, tc.name, interpRes.Count, jitRes.Count, wantCnt)
			}

			// Verify 3VL NULL propagation on large dict too.
			isNullProg := p.clone()
			isNullProg.Nodes = append(isNullProg.Nodes, Unary(OpIsNull, int32(isNullProg.FilterNode)))
			isNullProg.FilterNode = len(isNullProg.Nodes) - 1
			var nullInterp, nullJIT EvalResult
			if err := EvalInterpreted(&isNullProg, &in, &nullInterp); err != nil {
				t.Fatalf("large w=%d %s IS NULL interp: %v", width, tc.name, err)
			}
			if err := cache.Eval(&isNullProg, &in, &nullJIT); err != nil {
				t.Fatalf("large w=%d %s IS NULL jit: %v", width, tc.name, err)
			}
			wantNulls := dictOracleIsNullCount(nulls, rows)
			if nullInterp.Count != wantNulls || nullJIT.Count != wantNulls {
				t.Fatalf("large w=%d %s 3VL IS NULL: interp=%d jit=%d want=%d", width, tc.name, nullInterp.Count, nullJIT.Count, wantNulls)
			}
		}
	}
}

func TestDictPredRewriterInvalid(t *testing.T) {
	dict := []string{"a", "b", "c", "d", "e"}
	if _, _, ok := RewriteDictPredicate(dict, MaxCols, 8, DictPredEq, "a", nil); ok {
		t.Fatalf("expected invalid col to fail")
	}
	for _, badW := range []uint64{0, 1, 3, 7, 12, 64} {
		if _, _, ok := RewriteDictPredicate(dict, 0, badW, DictPredEq, "a", nil); ok {
			t.Fatalf("expected invalid width %d to fail", badW)
		}
	}
	if _, _, ok := RewriteDictPredicate(dict, 0, 8, DictPredKind(99), "a", nil); ok {
		t.Fatalf("expected invalid kind to fail")
	}
	// len(dict)=5 does not fit in width=2 (max 4 codes).
	if _, _, ok := RewriteDictPredicate(dict, 0, 2, DictPredEq, "a", nil); ok {
		t.Fatalf("expected overflowing dict len for width=2 to fail")
	}
	// Empty dict succeeds with constant-FALSE predicate (nil bitmap).
	p, bm, ok := RewriteDictPredicate(nil, 0, 8, DictPredNotEq, "a", nil)
	if !ok || bm != nil || p.Nodes[1].Mask != 0 {
		t.Fatalf("expected empty dict to return false pred: ok=%v bm=%v p=%+v", ok, bm, p)
	}
}

func makeBitsetSlotConjunct(slot, col uint8, hint float64) EddiesConjunct {
	return EddiesConjunct{
		Nodes: []Node{
			ColRef(col),
			BitsetSlot(slot, 0),
		},
		Root:     1,
		CostHint: hint,
	}
}

func BenchmarkEddiesSkewed5Conjunct(b *testing.B) {
	const rows = 1 << 18 // 262,144 rows
	const bitsetWords = 1 << 16
	const bitsetBits = uint64(bitsetWords) * 64
	rng := rand.New(rand.NewSource(42))

	var in EvalInput
	in.RowCount = rows
	for s := range 3 {
		bm := make([]uint64, bitsetWords)
		for w := range bm {
			bm[w] = ^uint64(0) // ~99%+ pass rate, random cache-line lookups
		}
		bm[0] = 0
		in.Bitsets[s] = bm
		in.BitsetSlotsBits[s] = bitsetBits
	}
	for c := range 6 {
		in.Cols[c] = make([]int64, rows)
		for r := range rows {
			switch c {
			case 0, 1, 2:
				// Random offsets across the 512 KiB bitset to trigger real cache pressure.
				in.Cols[c][r] = int64(rng.Intn(int(bitsetBits)-64) + 64)
			case 3:
				in.Cols[c][r] = int64(rng.Intn(100)) // < 95 -> ~95% pass
			case 4:
				if rng.Intn(200) == 0 {
					in.Cols[c][r] = 7 // == 7 -> 0.5% pass
				} else {
					in.Cols[c][r] = int64(10 + rng.Intn(100))
				}
			case 5:
				in.Cols[c][r] = int64(r)
			}
		}
	}

	// Worst static order: 3 expensive unselective semi-join bitset probes + 95% cmp first,
	// 0.5% ultra-selective cheap equality conjunct LAST.
	conjuncts := []EddiesConjunct{
		makeBitsetSlotConjunct(0, 0, 10.0),
		makeBitsetSlotConjunct(1, 1, 10.0),
		makeBitsetSlotConjunct(2, 2, 10.0),
		makeCmpConstConjunct(3, OpLt, 95, 1.0),
		makeCmpConstConjunct(4, OpEq, 7, 1.0),
	}
	agg := &Program{
		Nodes:      []Node{ColRef(5)},
		NumCols:    6,
		FilterNode: -1,
		ValueNode:  0,
		GroupCol:   -1,
		GroupCol2:  -1,
		Sink:       SinkSumI64,
	}

	staticProg := buildStaticAndProgram(conjuncts, agg, 6)
	cache := NewCodeCache(0)
	defer func() { _ = cache.Close() }()
	staticCP, err := cache.Compile(staticProg)
	if err != nil {
		b.Fatalf("compile static: %v", err)
	}
	defer staticCP.Release()

	exec, err := NewEddiesExecutor(cache, EddiesConfig{
		ProfileRows:       1024,
		ReprofileInterval: 64,
		MorselRows:        MorselRows,
	})
	if err != nil {
		b.Fatalf("NewEddiesExecutor: %v", err)
	}
	defer func() { _ = exec.Close() }()

	// Warm up Eddies cache.
	var res EvalResult
	if err := exec.EvalConjunctAgg(conjuncts, agg, &in, &res); err != nil {
		b.Fatalf("warmup eddies: %v", err)
	}
	var staticRes EvalResult
	if err := staticCP.Eval(&in, &staticRes); err != nil {
		b.Fatalf("warmup static: %v", err)
	}
	if staticRes.Count != res.Count || staticRes.Sum != res.Sum {
		b.Fatalf("parity mismatch: static=(%d,%d) eddies=(%d,%d)", staticRes.Count, staticRes.Sum, res.Count, res.Sum)
	}
	st := exec.Stats()
	if order := eddiesDecodePerm(st.SelectedOrderIdx, len(conjuncts)); order[0] != 4 {
		b.Fatalf("expected Eddies to move conjunct 4 to slot 0, got order %v (sel=%v cost=%v)", order, st.ConjunctSelectivity, st.ConjunctCostNs)
	}
	_ = math.Float64bits(0)

	b.Run("WorstStatic", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(rows * 6 * 8))
		for range b.N {
			var r EvalResult
			if err := staticCP.Eval(&in, &r); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("Eddies", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(rows * 6 * 8))
		for range b.N {
			var r EvalResult
			if err := exec.EvalConjunctAgg(conjuncts, agg, &in, &r); err != nil {
				b.Fatal(err)
			}
		}
	})
}
