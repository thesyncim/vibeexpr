package exprjit

import (
	"math"
	"runtime"
	"testing"
)

func setBit64(words []uint64, row int) {
	words[row>>6] |= uint64(1) << uint(row&63)
}

func getBit64(words []uint64, row int) bool {
	return (words[row>>6] & (uint64(1) << uint(row&63))) != 0
}

func TestARM64Between3VL(t *testing.T) {
	type i64Val struct {
		v    int64
		null bool
	}
	// 8 values -> 8*8*8 = 512 combinations covering ordering, boundaries, extremes, and NULL.
	i64Domain := []i64Val{
		{v: math.MinInt64},
		{v: -1},
		{v: 0},
		{v: 5},
		{v: 10},
		{v: 15},
		{v: math.MaxInt64},
		{null: true},
	}

	const nRows = 512
	const nWords = (nRows + 63) >> 6

	makeI64Input := func() EvalInput {
		cols := [MaxCols][]int64{
			0: make([]int64, nRows),
			1: make([]int64, nRows),
			2: make([]int64, nRows),
		}
		nulls := [MaxCols][]uint64{
			0: make([]uint64, nWords),
			1: make([]uint64, nWords),
			2: make([]uint64, nWords),
		}
		row := 0
		for _, a := range i64Domain {
			for _, b := range i64Domain {
				for _, c := range i64Domain {
					cols[0][row] = a.v
					cols[1][row] = b.v
					cols[2][row] = c.v
					if a.null {
						setBit64(nulls[0], row)
					}
					if b.null {
						setBit64(nulls[1], row)
					}
					if c.null {
						setBit64(nulls[2], row)
					}
					row++
				}
			}
		}
		return EvalInput{
			RowCount:   nRows,
			Cols:       cols,
			ColNulls:   nulls,
			OutI64:     make([]int64, nRows),
			OutNulls:   make([]uint64, nWords),
			OutBitmask: make([]uint64, nWords),
			OutIndices: make([]uint32, nRows),
		}
	}

	// Wrap a boolean node into a 3VL-preserving int64 (TRUE -> 1, FALSE -> 0, NULL -> NULL)
	// for SinkProjectI64.
	projectBool3VL := func(nodes []Node, b int32) ([]Node, int) {
		c0 := int32(len(nodes))
		nodes = append(nodes, ConstI64(0))
		c1 := int32(len(nodes))
		nodes = append(nodes, ConstI64(1))
		nullVal := int32(len(nodes))
		nodes = append(nodes, Node{Op: OpNullIf, A: c0, B: c0})
		isN := int32(len(nodes))
		nodes = append(nodes, Node{Op: OpIsNull, A: b})
		fn := int32(len(nodes))
		nodes = append(nodes, Node{Op: OpSelect, A: isN, B: nullVal, C: c0})
		out := int32(len(nodes))
		nodes = append(nodes, Node{Op: OpSelect, A: b, B: c1, C: fn})
		return nodes, int(out)
	}

	makeI64Proj := func(negate bool) *Program {
		nodes := []Node{ColRef(0), ColRef(1), ColRef(2), {Op: OpBetween, A: 0, B: 1, C: 2}}
		b := int32(3)
		if negate {
			b = int32(len(nodes))
			nodes = append(nodes, Node{Op: OpNot, A: 3})
		}
		nodes, out := projectBool3VL(nodes, b)
		return &Program{NumCols: 3, Nodes: nodes, FilterNode: -1, ValueNode: out, Sink: SinkProjectI64}
	}

	// Build a program with live pressure to force OpBetween onto spill slots in EmitARM64.
	makeSpilledI64Between := func(negate bool) *Program {
		nodes := make([]Node, 0, 28)
		// 3 columns: 0, 1, 2
		nodes = append(nodes, ColRef(0), ColRef(1), ColRef(2))
		// 8 live dummy values occupying remaining regs so the BETWEEN node spills.
		for k := range 8 {
			nodes = append(nodes, ConstI64(int64(k+1)))
		}
		betIdx := int32(len(nodes))
		nodes = append(nodes, Node{Op: OpBetween, A: 0, B: 1, C: 2})
		resIdx := betIdx
		if negate {
			resIdx = int32(len(nodes))
			nodes = append(nodes, Node{Op: OpNot, A: betIdx})
		}
		// Keep dummy nodes live past BETWEEN so the register allocator keeps them pinned.
		acc := int32(3)
		for k := 4; k < 11; k++ {
			sum := int32(len(nodes))
			nodes = append(nodes, Node{Op: OpAdd, A: acc, B: int32(k)})
			acc = sum
		}
		// Preserve exact 3VL result while keeping dummies live via (acc & 0).
		nodes, projIdx := projectBool3VL(nodes, resIdx)
		c0 := int32(len(nodes))
		nodes = append(nodes, ConstI64(0))
		masked := int32(len(nodes))
		nodes = append(nodes, Node{Op: OpBitAnd, A: acc, B: c0})
		out := int32(len(nodes))
		nodes = append(nodes, Node{Op: OpBitOr, A: int32(projIdx), B: masked})
		return &Program{
			NumCols:    3,
			Nodes:      nodes,
			FilterNode: -1,
			ValueNode:  int(out),
			Sink:       SinkProjectI64,
		}
	}

	i64Cases := []struct {
		name   string
		p      *Program
		isProj bool
		negate bool
		neonOK bool
	}{
		{
			name:   "I64Between_Project",
			p:      makeI64Proj(false),
			isProj: true,
		},
		{
			name:   "I64NotBetween_Project",
			p:      makeI64Proj(true),
			isProj: true,
			negate: true,
		},
		{
			name:   "I64Between_Spilled_Project",
			p:      makeSpilledI64Between(false),
			isProj: true,
		},
		{
			name:   "I64NotBetween_Spilled_Project",
			p:      makeSpilledI64Between(true),
			isProj: true,
			negate: true,
		},
		{
			name:   "I64Between_FilterBitmask",
			p:      &Program{NumCols: 3, Nodes: []Node{ColRef(0), ColRef(1), ColRef(2), {Op: OpBetween, A: 0, B: 1, C: 2}}, FilterNode: 3, ValueNode: -1, Sink: SinkFilterBitmask},
			neonOK: true,
		},
		{
			name:   "I64NotBetween_FilterBitmask",
			p:      &Program{NumCols: 3, Nodes: []Node{ColRef(0), ColRef(1), ColRef(2), {Op: OpBetween, A: 0, B: 1, C: 2}, {Op: OpNot, A: 3}}, FilterNode: 4, ValueNode: -1, Sink: SinkFilterBitmask},
			negate: true,
			neonOK: true,
		},
		{
			name:   "I64Between_IsNull_FilterBitmask",
			p:      &Program{NumCols: 3, Nodes: []Node{ColRef(0), ColRef(1), ColRef(2), {Op: OpBetween, A: 0, B: 1, C: 2}, {Op: OpIsNull, A: 3}}, FilterNode: 4, ValueNode: -1, Sink: SinkFilterBitmask},
			neonOK: true,
		},
		{
			name:   "I64Between_FilterCount",
			p:      &Program{NumCols: 3, Nodes: []Node{ColRef(0), ColRef(1), ColRef(2), {Op: OpBetween, A: 0, B: 1, C: 2}}, FilterNode: 3, ValueNode: -1, Sink: SinkCount},
			neonOK: true,
		},
		{
			name:   "I64NotBetween_FilterCount",
			p:      &Program{NumCols: 3, Nodes: []Node{ColRef(0), ColRef(1), ColRef(2), {Op: OpBetween, A: 0, B: 1, C: 2}, {Op: OpNot, A: 3}}, FilterNode: 4, ValueNode: -1, Sink: SinkCount},
			negate: true,
			neonOK: true,
		},
		{
			name:   "I64Between_NonNullBounds_FilterBitmask",
			p:      &Program{NumCols: 1, Nodes: []Node{ColRef(0), ConstI64(5), ConstI64(10), {Op: OpBetween, A: 0, B: 1, C: 2}}, FilterNode: 3, ValueNode: -1, Sink: SinkFilterBitmask},
			neonOK: true,
		},
	}

	// Verify explicit SQL 3VL truth cases on interpreter first.
	checkExplicitI64 := func(t *testing.T, label string, in *EvalInput, negate bool) {
		t.Helper()
		findRow := func(x, lo, hi i64Val) int {
			idx := 0
			for _, a := range i64Domain {
				for _, b := range i64Domain {
					for _, c := range i64Domain {
						if a == x && b == lo && c == hi {
							return idx
						}
						idx++
					}
				}
			}
			t.Fatalf("row not found")
			return -1
		}
		tests := []struct {
			desc     string
			x, lo    i64Val
			hi       i64Val
			wantVal  int64
			wantNull bool
		}{
			{"5 BETWEEN 10 AND NULL -> FALSE", i64Val{v: 5}, i64Val{v: 10}, i64Val{null: true}, 0, false},
			{"15 BETWEEN NULL AND 10 -> FALSE", i64Val{v: 15}, i64Val{null: true}, i64Val{v: 10}, 0, false},
			{"15 BETWEEN 10 AND NULL -> NULL", i64Val{v: 15}, i64Val{v: 10}, i64Val{null: true}, 0, true},
			{"5 BETWEEN NULL AND 10 -> NULL", i64Val{v: 5}, i64Val{null: true}, i64Val{v: 10}, 0, true},
			{"NULL BETWEEN 10 AND 5 -> NULL", i64Val{null: true}, i64Val{v: 10}, i64Val{v: 5}, 0, true},
			{"5 BETWEEN 10 AND 15 -> FALSE", i64Val{v: 5}, i64Val{v: 10}, i64Val{v: 15}, 0, false},
			{"10 BETWEEN 10 AND 15 -> TRUE", i64Val{v: 10}, i64Val{v: 10}, i64Val{v: 15}, 1, false},
		}
		for _, tc := range tests {
			r := findRow(tc.x, tc.lo, tc.hi)
			gotNull := getBit64(in.OutNulls, r)
			gotVal := in.OutI64[r]
			wantVal := tc.wantVal
			if negate && !tc.wantNull {
				wantVal ^= 1
			}
			if gotNull != tc.wantNull || (!tc.wantNull && gotVal != wantVal) {
				t.Fatalf("%s: %s (negate=%v): got (val=%d, null=%v), want (val=%d, null=%v)", label, tc.desc, negate, gotVal, gotNull, wantVal, tc.wantNull)
			}
		}
	}

	cloneI64In := func(src *EvalInput) EvalInput {
		dst := *src
		dst.OutI64 = make([]int64, len(src.OutI64))
		dst.OutNulls = make([]uint64, len(src.OutNulls))
		dst.OutBitmask = make([]uint64, len(src.OutBitmask))
		dst.OutIndices = make([]uint32, len(src.OutIndices))
		return dst
	}

	checkParity := func(t *testing.T, label string, p *Program, gotIn, wantIn *EvalInput, gotRes, wantRes *EvalResult) {
		t.Helper()
		if gotRes.Count != wantRes.Count {
			t.Fatalf("%s: Count got=%d want=%d", label, gotRes.Count, wantRes.Count)
		}
		if p.Sink == SinkProjectI64 {
			for r := range wantIn.RowCount {
				gn := getBit64(gotIn.OutNulls, r)
				wn := getBit64(wantIn.OutNulls, r)
				if gn != wn {
					t.Fatalf("%s: row %d OutNull got=%v want=%v (gotVal=%d wantVal=%d)", label, r, gn, wn, gotIn.OutI64[r], wantIn.OutI64[r])
				}
				if !wn && gotIn.OutI64[r] != wantIn.OutI64[r] {
					t.Fatalf("%s: row %d OutI64 got=%d want=%d", label, r, gotIn.OutI64[r], wantIn.OutI64[r])
				}
			}
		}
		if p.Sink == SinkFilterBitmask {
			for w := range (wantIn.RowCount + 63) >> 6 {
				if gotIn.OutBitmask[w] != wantIn.OutBitmask[w] {
					t.Fatalf("%s: OutBitmask[%d] got=%#x want=%#x", label, w, gotIn.OutBitmask[w], wantIn.OutBitmask[w])
				}
			}
		}
	}

	baseI64 := makeI64Input()
	cache := NewCodeCache(0)
	defer cache.Close()

	for _, tc := range i64Cases {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(tc.p)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			in := baseI64
			wantIn := cloneI64In(&in)
			var wantRes EvalResult
			if err := EvalInterpreted(tc.p, &wantIn, &wantRes); err != nil {
				t.Fatalf("EvalInterpreted: %v", err)
			}
			if tc.isProj {
				checkExplicitI64(t, "interp", &wantIn, tc.negate)
			}

			// 1. EmitARM64 (scalar)
			wS, _, err := vp.EmitARM64()
			if err != nil {
				t.Fatalf("EmitARM64: %v", err)
			}
			gotIn := cloneI64In(&in)
			var gotRes EvalResult
			mem := newARM64EmuMem(tc.p, &gotIn, &gotRes)
			if err := runARM64EmuMem(wS, mem); err != nil {
				t.Fatalf("EmitARM64 emu: %v", err)
			}
			mem.syncResult(&gotRes)
			checkParity(t, "EmitARM64", tc.p, &gotIn, &wantIn, &gotRes, &wantRes)
			if tc.isProj {
				checkExplicitI64(t, "EmitARM64", &gotIn, tc.negate)
			}

			// 2. EmitARM64F64 (shared spillEmitIntNodeOpt)
			wF, _, err := vp.EmitARM64F64()
			if err != nil {
				t.Fatalf("EmitARM64F64: %v", err)
			}
			gotInF := cloneI64In(&in)
			var gotResF EvalResult
			memF := newARM64EmuMem(tc.p, &gotInF, &gotResF)
			if err := runARM64EmuMem(wF, memF); err != nil {
				t.Fatalf("EmitARM64F64 emu: %v", err)
			}
			memF.syncResult(&gotResF)
			checkParity(t, "EmitARM64F64", tc.p, &gotInF, &wantIn, &gotResF, &wantRes)
			if tc.isProj {
				checkExplicitI64(t, "EmitARM64F64", &gotInF, tc.negate)
			}

			// 3. EmitARM64NEONNullable (including odd row count 511 to exercise scalar tail!)
			if tc.neonOK {
				wN, rawN, err := vp.EmitARM64NEONNullable()
				if err != nil {
					t.Fatalf("EmitARM64NEONNullable: %v", err)
				}
				for _, rc := range []int{nRows, nRows - 1} {
					subIn := cloneI64In(&in)
					subIn.RowCount = rc
					subWantIn := cloneI64In(&subIn)
					var subWantRes EvalResult
					if err := EvalInterpreted(tc.p, &subWantIn, &subWantRes); err != nil {
						t.Fatalf("EvalInterpreted(%d): %v", rc, err)
					}
					var subGotRes EvalResult
					memN := newARM64EmuMem(tc.p, &subIn, &subGotRes)
					if err := runARM64EmuMem(wN, memN); err != nil {
						t.Fatalf("EmitARM64NEONNullable(%d) emu: %v", rc, err)
					}
					memN.syncResult(&subGotRes)
					checkParity(t, "EmitARM64NEONNullable", tc.p, &subIn, &subWantIn, &subGotRes, &subWantRes)
					if runtime.GOARCH == "arm64" && NativeJITSupported() {
						natIn := cloneI64In(&in)
						natIn.RowCount = rc
						var natRes EvalResult
						if err := runARM64NativePair(vp, rawN, nil, func(eval func(*EvalInput, *EvalResult) error) {
							if err := eval(&natIn, &natRes); err != nil {
								t.Fatalf("native(%d): %v", rc, err)
							}
						}); err != nil {
							t.Fatalf("runARM64NativePair(%d): %v", rc, err)
						}
						checkParity(t, "EmitARM64NEONNullable-native", tc.p, &natIn, &subWantIn, &natRes, &subWantRes)
					}
				}
			}

			// 4. Native CodeCache.Compile (assert cp.IsNative() on arm64)
			cp, err := cache.Compile(tc.p)
			if err != nil {
				t.Fatalf("CodeCache.Compile: %v", err)
			}
			defer cp.Release()
			if runtime.GOARCH == "arm64" && NativeJITSupported() && !cp.IsNative() {
				t.Fatalf("expected cp.IsNative() == true on arm64")
			}
			cpIn := cloneI64In(&in)
			var cpRes EvalResult
			if err := cp.Eval(&cpIn, &cpRes); err != nil {
				t.Fatalf("cp.Eval: %v", err)
			}
			checkParity(t, "CodeCache", tc.p, &cpIn, &wantIn, &cpRes, &wantRes)
			if tc.isProj {
				checkExplicitI64(t, "CodeCache", &cpIn, tc.negate)
			}
			if err := cp.VerifyAgainstOracle(vp); err != nil {
				t.Fatalf("VerifyAgainstOracle: %v", err)
			}
		})
	}

	// Float64 BETWEEN: 8*8*8 = 512 combinations including NaN, -0.0, +0.0, ±Inf, and NULL.
	type f64Val struct {
		v    float64
		null bool
	}
	f64Domain := []f64Val{
		{v: math.Inf(-1)},
		{v: math.Copysign(0, -1)}, // -0.0
		{v: 0.0},                  // +0.0
		{v: 5.0},
		{v: 10.0},
		{v: 15.0},
		{v: math.NaN()},
		{null: true},
	}

	makeF64Input := func() EvalInput {
		cols := [MaxCols][]float64{
			0: make([]float64, nRows),
			1: make([]float64, nRows),
			2: make([]float64, nRows),
		}
		nulls := [MaxCols][]uint64{
			0: make([]uint64, nWords),
			1: make([]uint64, nWords),
			2: make([]uint64, nWords),
		}
		row := 0
		for _, a := range f64Domain {
			for _, b := range f64Domain {
				for _, c := range f64Domain {
					cols[0][row] = a.v
					cols[1][row] = b.v
					cols[2][row] = c.v
					if a.null {
						setBit64(nulls[0], row)
					}
					if b.null {
						setBit64(nulls[1], row)
					}
					if c.null {
						setBit64(nulls[2], row)
					}
					row++
				}
			}
		}
		return EvalInput{
			RowCount:   nRows,
			F64Cols:    cols,
			ColNulls:   nulls,
			OutI64:     make([]int64, nRows),
			OutNulls:   make([]uint64, nWords),
			OutBitmask: make([]uint64, nWords),
		}
	}

	checkExplicitF64 := func(t *testing.T, label string, in *EvalInput, negate bool) {
		t.Helper()
		sameF := func(a, b f64Val) bool {
			if a.null != b.null {
				return false
			}
			if a.null {
				return true
			}
			if math.IsNaN(a.v) && math.IsNaN(b.v) {
				return true
			}
			return math.Float64bits(a.v) == math.Float64bits(b.v)
		}
		findRow := func(x, lo, hi f64Val) int {
			idx := 0
			for _, a := range f64Domain {
				for _, b := range f64Domain {
					for _, c := range f64Domain {
						if sameF(a, x) && sameF(b, lo) && sameF(c, hi) {
							return idx
						}
						idx++
					}
				}
			}
			t.Fatalf("f64 row not found")
			return -1
		}
		negZ := f64Val{v: math.Copysign(0, -1)}
		posZ := f64Val{v: 0.0}
		nan := f64Val{v: math.NaN()}
		nul := f64Val{null: true}
		tests := []struct {
			desc     string
			x, lo    f64Val
			hi       f64Val
			wantVal  int64
			wantNull bool
		}{
			{"5.0 BETWEEN 10.0 AND NULL -> FALSE", f64Val{v: 5}, f64Val{v: 10}, nul, 0, false},
			{"15.0 BETWEEN NULL AND 10.0 -> FALSE", f64Val{v: 15}, nul, f64Val{v: 10}, 0, false},
			{"15.0 BETWEEN 10.0 AND NULL -> NULL", f64Val{v: 15}, f64Val{v: 10}, nul, 0, true},
			{"NaN BETWEEN 10.0 AND NULL -> FALSE", nan, f64Val{v: 10}, nul, 0, false},
			{"NaN BETWEEN NULL AND 10.0 -> FALSE", nan, nul, f64Val{v: 10}, 0, false},
			{"NaN BETWEEN 0.0 AND 15.0 -> FALSE", nan, posZ, f64Val{v: 15}, 0, false},
			{"-0.0 BETWEEN +0.0 AND +0.0 -> TRUE", negZ, posZ, posZ, 1, false},
			{"-0.0 BETWEEN +0.0 AND NULL -> NULL", negZ, posZ, nul, 0, true},
			{"-0.0 BETWEEN NULL AND +0.0 -> NULL", negZ, nul, posZ, 0, true},
			{"-0.0 BETWEEN 5.0 AND NULL -> FALSE", negZ, f64Val{v: 5}, nul, 0, false},
		}
		for _, tc := range tests {
			r := findRow(tc.x, tc.lo, tc.hi)
			gotNull := getBit64(in.OutNulls, r)
			gotVal := in.OutI64[r]
			wantVal := tc.wantVal
			if negate && !tc.wantNull {
				wantVal ^= 1
			}
			if gotNull != tc.wantNull || (!tc.wantNull && gotVal != wantVal) {
				t.Fatalf("%s: %s (negate=%v): got (val=%d, null=%v), want (val=%d, null=%v)", label, tc.desc, negate, gotVal, gotNull, wantVal, tc.wantNull)
			}
		}
	}

	makeF64Proj := func(negate bool) *Program {
		nodes := []Node{F64ColRef(0), F64ColRef(1), F64ColRef(2), {Op: OpF64Between, A: 0, B: 1, C: 2}}
		b := int32(3)
		if negate {
			b = int32(len(nodes))
			nodes = append(nodes, Node{Op: OpNot, A: 3})
		}
		nodes, out := projectBool3VL(nodes, b)
		return &Program{NumCols: 3, Nodes: nodes, FilterNode: -1, ValueNode: out, Sink: SinkProjectI64}
	}

	baseF64 := makeF64Input()
	f64Cases := []struct {
		name   string
		p      *Program
		isProj bool
		negate bool
	}{
		{
			name:   "F64Between_Project",
			p:      makeF64Proj(false),
			isProj: true,
		},
		{
			name:   "F64NotBetween_Project",
			p:      makeF64Proj(true),
			isProj: true,
			negate: true,
		},
		{
			name: "F64Between_FilterBitmask",
			p:    &Program{NumCols: 3, Nodes: []Node{F64ColRef(0), F64ColRef(1), F64ColRef(2), {Op: OpF64Between, A: 0, B: 1, C: 2}}, FilterNode: 3, ValueNode: -1, Sink: SinkFilterBitmask},
		},
		{
			name:   "F64NotBetween_FilterBitmask",
			p:      &Program{NumCols: 3, Nodes: []Node{F64ColRef(0), F64ColRef(1), F64ColRef(2), {Op: OpF64Between, A: 0, B: 1, C: 2}, {Op: OpNot, A: 3}}, FilterNode: 4, ValueNode: -1, Sink: SinkFilterBitmask},
			negate: true,
		},
		{
			name: "F64Between_IsNull_FilterBitmask",
			p:    &Program{NumCols: 3, Nodes: []Node{F64ColRef(0), F64ColRef(1), F64ColRef(2), {Op: OpF64Between, A: 0, B: 1, C: 2}, {Op: OpIsNull, A: 3}}, FilterNode: 4, ValueNode: -1, Sink: SinkFilterBitmask},
		},
	}

	for _, tc := range f64Cases {
		t.Run(tc.name, func(t *testing.T) {
			vp, err := VerifyIR(tc.p)
			if err != nil {
				t.Fatalf("VerifyIR: %v", err)
			}
			wantIn := cloneI64In(&baseF64)
			var wantRes EvalResult
			if err := EvalInterpreted(tc.p, &wantIn, &wantRes); err != nil {
				t.Fatalf("EvalInterpreted: %v", err)
			}
			if tc.isProj {
				checkExplicitF64(t, "interp", &wantIn, tc.negate)
			}

			wF, _, err := vp.EmitARM64F64()
			if err != nil {
				t.Fatalf("EmitARM64F64: %v", err)
			}
			gotInF := cloneI64In(&baseF64)
			var gotResF EvalResult
			memF := newARM64EmuMem(tc.p, &gotInF, &gotResF)
			if err := runARM64EmuMem(wF, memF); err != nil {
				t.Fatalf("EmitARM64F64 emu: %v", err)
			}
			memF.syncResult(&gotResF)
			checkParity(t, "EmitARM64F64", tc.p, &gotInF, &wantIn, &gotResF, &wantRes)
			if tc.isProj {
				checkExplicitF64(t, "EmitARM64F64", &gotInF, tc.negate)
			}

			cp, err := cache.Compile(tc.p)
			if err != nil {
				t.Fatalf("CodeCache.Compile: %v", err)
			}
			defer cp.Release()
			if runtime.GOARCH == "arm64" && NativeJITSupported() && !cp.IsNative() {
				t.Fatalf("expected cp.IsNative() == true on arm64")
			}
			cpIn := cloneI64In(&baseF64)
			var cpRes EvalResult
			if err := cp.Eval(&cpIn, &cpRes); err != nil {
				t.Fatalf("cp.Eval: %v", err)
			}
			checkParity(t, "CodeCache", tc.p, &cpIn, &wantIn, &cpRes, &wantRes)
			if tc.isProj {
				checkExplicitF64(t, "CodeCache", &cpIn, tc.negate)
			}
			if err := cp.VerifyAgainstOracle(vp); err != nil {
				t.Fatalf("VerifyAgainstOracle: %v", err)
			}
		})
	}
}

func TestARM64FloatModeSums(t *testing.T) {
	vals := []float64{1e16, 1, -1e16, 1}
	modes := []struct {
		mode FloatMode
		want float64
	}{
		{FloatStrict, 1.0},
		{FloatReproducible, 1.0},
		{FloatFast, 2.0},
	}

	cache := NewCodeCache(0)
	defer cache.Close()

	for _, mc := range modes {
		t.Run(mc.mode.String(), func(t *testing.T) {
			sinks := []struct {
				name string
				p    Program
			}{
				{
					name: "SinkSumF64",
					p: Program{
						NumCols:    1,
						Nodes:      []Node{F64ColRef(0)},
						FilterNode: -1,
						ValueNode:  0,
						Sink:       SinkSumF64,
						FloatMode:  mc.mode,
					},
				},
				{
					name: "SinkMinMaxSumCountF64",
					p: Program{
						NumCols:    1,
						Nodes:      []Node{F64ColRef(0)},
						FilterNode: -1,
						ValueNode:  0,
						Sink:       SinkMinMaxSumCountF64,
						FloatMode:  mc.mode,
					},
				},
				{
					name: "SinkMultiAgg",
					p: Program{
						NumCols:    1,
						Nodes:      []Node{F64ColRef(0)},
						FilterNode: -1,
						ValueNode:  -1,
						Sink:       SinkMultiAgg,
						FloatMode:  mc.mode,
						Aggs: []AggSpec{
							{Op: AggSumF64, ValueNode: 0},
							{Op: AggMinF64, ValueNode: 0},
							{Op: AggMaxF64, ValueNode: 0},
							{Op: AggCount, ValueNode: -1},
						},
					},
				},
			}

			for _, sc := range sinks {
				t.Run(sc.name, func(t *testing.T) {
					vp, err := VerifyIR(&sc.p)
					if err != nil {
						t.Fatalf("VerifyIR: %v", err)
					}
					var words []uint32
					var raw []byte
					if sc.p.Sink == SinkMultiAgg {
						words, raw, err = vp.EmitARM64F64MultiAggNEON()
					} else {
						words, raw, err = vp.EmitARM64F64NEON()
					}
					if err != nil {
						t.Fatalf("emit NEON: %v", err)
					}

					// Emulator check
					in := EvalInput{RowCount: len(vals), F64Cols: [MaxCols][]float64{0: vals}}
					var res EvalResult
					mem := newARM64EmuMem(&sc.p, &in, &res)
					if err := runARM64EmuMem(words, mem); err != nil {
						t.Fatalf("emu: %v", err)
					}
					mem.syncResult(&res)
					gotSum := res.SumF64
					if sc.p.Sink == SinkMultiAgg {
						gotSum = res.AggResults[0].SumF64
					}
					if math.Float64bits(gotSum) != math.Float64bits(mc.want) {
						t.Fatalf("emu sum: got %g (%#x) want %g (%#x)", gotSum, math.Float64bits(gotSum), mc.want, math.Float64bits(mc.want))
					}

					// Direct native NEON kernel check
					if runtime.GOARCH == "arm64" && NativeJITSupported() {
						var natRes EvalResult
						if err := runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
							if err := eval(&in, &natRes); err != nil {
								t.Fatalf("native eval: %v", err)
							}
						}); err != nil {
							t.Fatalf("runARM64NativePair: %v", err)
						}
						natSum := natRes.SumF64
						if sc.p.Sink == SinkMultiAgg {
							natSum = natRes.AggResults[0].SumF64
						}
						if math.Float64bits(natSum) != math.Float64bits(mc.want) {
							t.Fatalf("native NEON sum: got %g (%#x) want %g (%#x)", natSum, math.Float64bits(natSum), mc.want, math.Float64bits(mc.want))
						}
					}

					// CodeCache check
					cp, err := cache.Compile(&sc.p)
					if err != nil {
						t.Fatalf("CodeCache.Compile: %v", err)
					}
					defer cp.Release()
					if runtime.GOARCH == "arm64" && NativeJITSupported() && !cp.IsNative() {
						t.Fatalf("expected cp.IsNative() == true on arm64")
					}
					var cpRes EvalResult
					if err := cp.Eval(&in, &cpRes); err != nil {
						t.Fatalf("cp.Eval: %v", err)
					}
					cpSum := cpRes.SumF64
					if sc.p.Sink == SinkMultiAgg {
						cpSum = cpRes.AggResults[0].SumF64
					}
					wantCP := mc.want
					if mc.mode == FloatFast && !NativeJITSupported() {
						wantCP = 1.0
					}
					if mc.mode == FloatFast && runtime.GOARCH == "amd64" && cp.IsNative() && hostHasAVX512() && len(vals) < 8 && sc.p.Sink == SinkSumF64 {
						// AVX-512 skips the 8-wide loop when RowCount < 8 and evaluates
						// sequentially in the scalar tail (1.0); FloatFast permits lane reassociation.
						if math.Float64bits(cpSum) != math.Float64bits(1.0) && math.Float64bits(cpSum) != math.Float64bits(2.0) {
							t.Fatalf("CodeCache sum: got %g (%#x) want 1 or 2", cpSum, math.Float64bits(cpSum))
						}
					} else if math.Float64bits(cpSum) != math.Float64bits(wantCP) {
						t.Fatalf("CodeCache sum: got %g (%#x) want %g (%#x)", cpSum, math.Float64bits(cpSum), wantCP, math.Float64bits(wantCP))
					}
					if err := cp.VerifyAgainstOracle(vp); err != nil {
						t.Fatalf("VerifyAgainstOracle: %v", err)
					}
				})
			}
		})
	}
}

func TestARM64FloatModeFilteredNegZeroPreservation(t *testing.T) {
	negZero := math.Copysign(0, -1)
	vals := []float64{10.0, 20.0, 30.0, 40.0}
	flags := []int64{0, 0, 0, 0}

	for _, mode := range []FloatMode{FloatStrict, FloatReproducible} {
		t.Run(mode.String(), func(t *testing.T) {
			sinks := []struct {
				name string
				p    Program
			}{
				{
					name: "SinkSumF64",
					p: Program{
						NumCols:    2,
						Nodes:      []Node{F64ColRef(0), ColRef(1), ConstI64(1), {Op: OpEq, A: 1, B: 2}},
						FilterNode: 3,
						ValueNode:  0,
						Sink:       SinkSumF64,
						FloatMode:  mode,
					},
				},
				{
					name: "SinkMinMaxSumCountF64",
					p: Program{
						NumCols:    2,
						Nodes:      []Node{F64ColRef(0), ColRef(1), ConstI64(1), {Op: OpEq, A: 1, B: 2}},
						FilterNode: 3,
						ValueNode:  0,
						Sink:       SinkMinMaxSumCountF64,
						FloatMode:  mode,
					},
				},
				{
					name: "SinkMultiAgg",
					p: Program{
						NumCols:    2,
						Nodes:      []Node{F64ColRef(0), ColRef(1), ConstI64(1), {Op: OpEq, A: 1, B: 2}},
						FilterNode: 3,
						ValueNode:  -1,
						Sink:       SinkMultiAgg,
						FloatMode:  mode,
						Aggs: []AggSpec{
							{Op: AggSumF64, ValueNode: 0},
							{Op: AggCount, ValueNode: -1},
						},
					},
				},
			}

			for _, sc := range sinks {
				t.Run(sc.name, func(t *testing.T) {
					// Keep FilterNode float64-typed so SinkSumF64 / SinkMinMaxSumCountF64 also hit EmitARM64F64NEON.
					p := sc.p
					p.Nodes = []Node{
						F64ColRef(0),
						F64ColRef(1),
						F64Const(1.0),
						{Op: OpF64Eq, A: 1, B: 2},
					}
					fFlags := make([]float64, len(flags))
					in := EvalInput{
						RowCount: len(vals),
						F64Cols:  [MaxCols][]float64{0: vals, 1: fFlags},
					}
					vp, err := VerifyIR(&p)
					if err != nil {
						t.Fatalf("VerifyIR: %v", err)
					}
					var words []uint32
					var raw []byte
					if p.Sink == SinkMultiAgg {
						words, raw, err = vp.EmitARM64F64MultiAggNEON()
					} else {
						words, raw, err = vp.EmitARM64F64NEON()
					}
					if err != nil {
						t.Fatalf("emit NEON: %v", err)
					}

					// Seed -0.0 in the accumulator before executing a 4-row all-filtered-out batch.
					var res EvalResult
					res.SumF64 = negZero
					res.AggResults[0].SumF64 = negZero
					mem := newARM64EmuMem(&p, &in, &res)
					if err := runARM64EmuMem(words, mem); err != nil {
						t.Fatalf("emu: %v", err)
					}
					mem.syncResult(&res)
					gotSum := res.SumF64
					if p.Sink == SinkMultiAgg {
						gotSum = res.AggResults[0].SumF64
					}
					if math.Float64bits(gotSum) != math.Float64bits(negZero) {
						t.Fatalf("emu filtered -0.0 corrupted: got %#x want %#x", math.Float64bits(gotSum), math.Float64bits(negZero))
					}

					if runtime.GOARCH == "arm64" && NativeJITSupported() {
						// Use a mixed batch where row 0 passes with -0.0 and rows 1..3 are filtered out.
						mixVals := []float64{negZero, 20.0, 30.0, 40.0}
						mixFlags := []float64{1.0, 0.0, 0.0, 0.0}
						mixIn := EvalInput{
							RowCount: len(mixVals),
							F64Cols:  [MaxCols][]float64{0: mixVals, 1: mixFlags},
						}
						var natRes EvalResult
						natRes.SumF64 = negZero
						natRes.AggResults[0].SumF64 = negZero
						if err := runARM64NativePair(vp, raw, nil, func(eval func(*EvalInput, *EvalResult) error) {
							if err := eval(&mixIn, &natRes); err != nil {
								t.Fatalf("native eval: %v", err)
							}
						}); err != nil {
							t.Fatalf("runARM64NativePair: %v", err)
						}
						natSum := natRes.SumF64
						if p.Sink == SinkMultiAgg {
							natSum = natRes.AggResults[0].SumF64
						}
						if math.Float64bits(natSum) != math.Float64bits(negZero) {
							t.Fatalf("native filtered -0.0 corrupted: got %#x want %#x", math.Float64bits(natSum), math.Float64bits(negZero))
						}
					}
				})
			}
		})
	}
}
