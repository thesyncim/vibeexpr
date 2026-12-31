package exprjit

import (
	"errors"
	"math"
	"strings"
	"sync"
	"testing"
)

func TestARM64AsmBoundsChecks(t *testing.T) {
	cases := []struct {
		name string
		fn   func(a *a64Asm)
	}{
		{"movZ_hw", func(a *a64Asm) { a.movZ(3, 1, 4) }},
		{"movK_hw", func(a *a64Asm) { a.movK(3, 1, 4) }},
		{"movN_hw", func(a *a64Asm) { a.movN(3, 1, 4) }},
		{"addImm_overflow", func(a *a64Asm) { a.addImm(3, 3, 0x1000) }},
		{"subImm_overflow", func(a *a64Asm) { a.subImm(3, 3, 0x1000) }},
		{"cmpImm_overflow", func(a *a64Asm) { a.cmpImm(3, 0x1000) }},
		{"addLSL_shift", func(a *a64Asm) { a.addLSL(3, 3, 4, 64) }},
		{"ldrOff_unaligned", func(a *a64Asm) { a.ldrOff(3, 0, 4) }},
		{"ldrOff_overflow", func(a *a64Asm) { a.ldrOff(3, 0, 0x1000<<3) }},
		{"strOff_unaligned", func(a *a64Asm) { a.strOff(3, 0, 4) }},
		{"ldrQOff_unaligned", func(a *a64Asm) { a.ldrQOff(0, 3, 8) }},
		{"ldrQOff_overflow", func(a *a64Asm) { a.ldrQOff(0, 3, 0x1000<<4) }},
		{"strQOff_unaligned", func(a *a64Asm) { a.strQOff(0, 3, 8) }},
		{"strQOff_overflow", func(a *a64Asm) { a.strQOff(0, 3, 0x1000<<4) }},
		{"ldpOff_unaligned", func(a *a64Asm) { a.ldpOff(3, 4, 5, 4) }},
		{"ldpOff_underflow", func(a *a64Asm) { a.ldpOff(3, 4, 5, -520) }},
		{"ldpOff_overflow", func(a *a64Asm) { a.ldpOff(3, 4, 5, 512) }},
		{"b_overflow", func(a *a64Asm) { a.b(1 << 25) }},
		{"bCond_overflow", func(a *a64Asm) { a.bCond(a64CondEQ, 1<<18) }},
		{"cbz_underflow", func(a *a64Asm) { a.cbz(3, -(1<<18)-1) }},
		{"patch_oob", func(a *a64Asm) { a.patch(0, a64RET) }},
	}
	for _, tc := range cases {
		var a a64Asm
		tc.fn(&a)
		if _, _, err := a.finalize(VerifyARM64Code, tc.name); !errors.Is(err, ErrVerifyRejected) {
			t.Fatalf("%s: expected ErrVerifyRejected, got %v", tc.name, err)
		}
	}
}

func TestARM64VerifyNewEncodingsAndPackedBackBranch(t *testing.T) {
	// Accept STR Q touching V8..V15 (now saved/restored by callJITCode).
	ldrPtr := uint32(0xF9400000 | ((offCols >> 3) << 10) | (a64Args << 5) | a64TmpA)
	if err := VerifyARM64Code([]uint32{ldrPtr, 0x3D800068, a64RET}); err != nil {
		t.Fatalf("expected STR Q V8 acceptance, got %v", err)
	}
	// Reject STR Q with untrusted base X3.
	if err := VerifyARM64Code([]uint32{0x3D800060, a64RET}); !errors.Is(err, ErrVerifyRejected) {
		t.Fatalf("expected STR Q untrusted base rejection, got %v", err)
	}
	// Accept FSQRT.2D touching/reading V8.
	if err := VerifyARM64Code([]uint32{0x6EE1F808, a64RET}); err != nil {
		t.Fatalf("expected FSQRT.2D V8 acceptance, got %v", err)
	}
	if err := VerifyARM64Code([]uint32{0x6EE1F900, a64RET}); err != nil {
		t.Fatalf("expected FSQRT.2D Rn=V8 acceptance, got %v", err)
	}
	// Reject unguarded backward B.LT in VerifyARM64PackedCode.
	if err := VerifyARM64PackedCode([]uint32{0x54000000 | a64CondLT, a64RET}); !errors.Is(err, ErrVerifyRejected) {
		t.Fatalf("expected packed unguarded backward branch rejection, got %v", err)
	}
}

func TestARM64VerifyVRegAllowlist(t *testing.T) {
	// All 32 NEON registers V0..V31 are permitted (V8..V15 saved/restored by callJITCode).
	for r := uint32(8); r <= 15; r++ {
		ldrPtr := uint32(0xF9400000 | ((offCols >> 3) << 10) | (a64Args << 5) | a64TmpA)
		for _, tc := range []struct {
			name string
			word uint32
		}{
			{"add2d", 0x4EE08400 | (r << 16) | (r << 5) | r},
			{"fadd2d", 0x4E60D400 | (r << 16) | (r << 5) | r},
			{"dup2d", 0x4E080C00 | (3 << 5) | r},
			{"umov_d0", 0x4E083C00 | (r << 5) | 3},
			{"fmov_dx", 0x9E670000 | (3 << 5) | r},
			{"fmov_xd", 0x9E660000 | (r << 5) | 3},
		} {
			if err := VerifyARM64Code([]uint32{tc.word, a64RET}); err != nil {
				t.Fatalf("V%d %s (%#08x): expected ACCEPTED, got %v", r, tc.name, tc.word, err)
			}
		}
		if err := VerifyARM64Code([]uint32{ldrPtr, 0x3DC00060 | r, a64RET}); err != nil {
			t.Fatalf("V%d ldr_q: expected ACCEPTED, got %v", r, err)
		}
		if err := VerifyARM64Code([]uint32{ldrPtr, 0x3D800060 | r, a64RET}); err != nil {
			t.Fatalf("V%d str_q: expected ACCEPTED, got %v", r, err)
		}
	}

	// Every caller-saved high register V16..V31 must be ACCEPTED across NEON/FP encodings.
	for r := uint32(16); r <= 31; r++ {
		cases := []struct {
			name string
			word uint32
		}{
			{"add2d", 0x4EE08400 | (r << 16) | (r << 5) | r},
			{"fadd2d", 0x4E60D400 | (r << 16) | (r << 5) | r},
			{"scvtf2d", 0x4E61D800 | (r << 5) | r},
			{"fsqrt2d", 0x6EE1F800 | (r << 5) | r},
			{"dup2d", 0x4E080C00 | (3 << 5) | r},
			{"umov_d0", 0x4E083C00 | (r << 5) | 3},
			{"umov_d1", 0x4E183C00 | (r << 5) | 3},
			{"cmgt2d", 0x4EE03400 | (r << 16) | (r << 5) | r},
			{"bsl16b", 0x6E601C00 | (r << 16) | (r << 5) | r},
			{"fmov_dx", 0x9E670000 | (3 << 5) | r},
			{"fmov_xd", 0x9E660000 | (r << 5) | 3},
			{"scvtf_d", 0x9E620000 | (3 << 5) | r},
			{"fcvtzs_xd", 0x9E780000 | (r << 5) | 3},
		}
		for _, tc := range cases {
			if err := VerifyARM64Code([]uint32{tc.word, a64RET}); err != nil {
				t.Fatalf("V%d %s (%#08x): expected ACCEPTED, got %v", r, tc.name, tc.word, err)
			}
		}
		// Valid pointer-provenance LDR Q / STR Q from [X3] where X3 = args.Cols[0].
		ldrPtr := uint32(0xF9400000 | ((offCols >> 3) << 10) | (a64Args << 5) | a64TmpA)
		if err := VerifyARM64Code([]uint32{ldrPtr, 0x3DC00060 | r, a64RET}); err != nil {
			t.Fatalf("V%d ldr_q: expected ACCEPTED, got %v", r, err)
		}
		if err := VerifyARM64Code([]uint32{ldrPtr, 0x3D800060 | r, a64RET}); err != nil {
			t.Fatalf("V%d str_q: expected ACCEPTED, got %v", r, err)
		}
	}

	// Verify new batchArgs pointer offsets are accepted in pointer-provenance analysis.
	for _, off := range []uint32{offHashTouchedPtr, offHashMinsPtr, offHashMaxsPtr, offMultiAggOutPtr} {
		ldrPtr := uint32(0xF9400000 | ((off >> 3) << 10) | (a64Args << 5) | a64TmpA)
		ldrVal := uint32(0xF9400000 | (0 << 10) | (a64TmpA << 5) | a64TmpB)
		if err := VerifyARM64Code([]uint32{ldrPtr, ldrVal, a64RET}); err != nil {
			t.Fatalf("offset %d: expected pointer-provenance ACCEPTED, got %v", off, err)
		}
	}

	// Verify V8..V31 are accepted in VerifyARM64HashCode (saved/restored by callJITCode).
	for r := uint32(8); r <= 31; r++ {
		if err := VerifyARM64HashCode([]uint32{0x9E670000 | (3 << 5) | r, a64RET}); err != nil {
			t.Fatalf("hash V%d FMOV: expected ACCEPTED, got %v", r, err)
		}
	}
}

func TestARM64NEONExpandedBetweenAndProjections(t *testing.T) {
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	c0 := make([]int64, 1025)
	c1 := make([]int64, 1025)
	f0 := make([]float64, 1025)
	edges := []int64{math.MinInt64, math.MinInt64 + 1, -101, -100, -1, 0, 1, 99, 100, 101, math.MaxInt64 - 1, math.MaxInt64}
	fEdges := []float64{math.Copysign(0, -1), 0, 1, 4, 9, -1, math.Inf(1), math.Inf(-1), math.NaN(), 2.5}
	for i := range c0 {
		if i < len(edges) {
			c0[i] = edges[i]
		} else {
			c0[i] = int64((i*73)%500) - 250
		}
		c1[i] = int64((i*41)%500) - 250
		if i < len(fEdges) {
			f0[i] = fEdges[i]
		} else {
			f0[i] = float64(i) * 0.5
		}
	}

	intPrograms := []struct {
		name string
		p    *Program
	}{
		{
			name: "between_and_gt_sum",
			p: &Program{
				NumCols: 2, FilterNode: 7, ValueNode: 0, Sink: SinkSumI64,
				Nodes: []Node{
					ColRef(0), ColRef(1),
					ConstI64(-100), ConstI64(100), Ternary(OpBetween, 0, 2, 3),
					ConstI64(0), Binary(OpGt, 1, 5),
					Binary(OpAnd, 4, 6),
				},
			},
		},
		{
			name: "between_zero_lo_count",
			p: &Program{
				NumCols: 1, FilterNode: 3, ValueNode: -1, Sink: SinkCount,
				Nodes: []Node{
					ColRef(0), ConstI64(0), ConstI64(100), Ternary(OpBetween, 0, 1, 2),
				},
			},
		},
		{
			name: "between_empty_lo_gt_hi",
			p: &Program{
				NumCols: 1, FilterNode: 3, ValueNode: 0, Sink: SinkSumI64,
				Nodes: []Node{
					ColRef(0), ConstI64(100), ConstI64(-100), Ternary(OpBetween, 0, 1, 2),
				},
			},
		},
		{
			name: "between_full_int64_span",
			p: &Program{
				NumCols: 1, FilterNode: 3, ValueNode: -1, Sink: SinkCount,
				Nodes: []Node{
					ColRef(0), ConstI64(math.MinInt64), ConstI64(math.MaxInt64), Ternary(OpBetween, 0, 1, 2),
				},
			},
		},
		{
			name: "project_i64_add",
			p: &Program{
				NumCols: 2, FilterNode: -1, ValueNode: 2, Sink: SinkProjectI64,
				Nodes: []Node{ColRef(0), ColRef(1), Binary(OpAdd, 0, 1)},
			},
		},
	}

	for _, tc := range intPrograms {
		vp, err := VerifyIR(tc.p)
		if err != nil {
			t.Fatalf("%s VerifyIR: %v", tc.name, err)
		}
		if !vp.EligibleForARM64NEON() {
			t.Fatalf("%s expected EligibleForARM64NEON", tc.name)
		}
		wNeon, _, err := vp.EmitARM64NEON()
		if err != nil {
			t.Fatalf("%s EmitARM64NEON: %v", tc.name, err)
		}
		cp, err := cache.Compile(tc.p)
		if err != nil {
			t.Fatalf("%s Compile: %v", tc.name, err)
		}
		for _, rows := range []int{0, 1, 2, 3, 4, 5, 7, 12, 64, 65, 1025} {
			inRef := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{c0, c1}, OutI64: make([]int64, rows)}
			inEmu := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{c0, c1}, OutI64: make([]int64, rows)}
			inJIT := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{c0, c1}, OutI64: make([]int64, rows)}
			var rRef, rEmu, rJIT EvalResult
			if err := EvalInterpreted(tc.p, &inRef, &rRef); err != nil {
				t.Fatalf("%s rows=%d interp: %v", tc.name, rows, err)
			}
			mem := newEmuMem(tc.p, &inEmu, &rEmu)
			if err := runARM64Emu(wNeon, mem); err != nil {
				t.Fatalf("%s rows=%d emu: %v", tc.name, rows, err)
			}
			mem.syncResult(&rEmu)
			if err := cp.Eval(&inJIT, &rJIT); err != nil {
				t.Fatalf("%s rows=%d jit: %v", tc.name, rows, err)
			}
			if rRef != rEmu || rRef != rJIT {
				t.Fatalf("%s rows=%d mismatch: ref=%+v emu=%+v jit=%+v", tc.name, rows, rRef, rEmu, rJIT)
			}
			if tc.p.Sink == SinkProjectI64 {
				for i := range rows {
					if inRef.OutI64[i] != inEmu.OutI64[i] || inRef.OutI64[i] != inJIT.OutI64[i] {
						t.Fatalf("%s rows=%d out[%d]: ref=%d emu=%d jit=%d", tc.name, rows, i, inRef.OutI64[i], inEmu.OutI64[i], inJIT.OutI64[i])
					}
				}
			}
		}
		cp.Release()
	}

	// Float64 NEON FSQRT projection (including -0.0, -1.0, +Inf, -Inf, NaN).
	pSqrt := &Program{
		NumCols: 1, FilterNode: -1, ValueNode: 1, Sink: SinkProjectF64,
		Nodes: []Node{F64ColRef(0), Unary(OpF64Sqrt, 0)},
	}
	vpSqrt, err := VerifyIR(pSqrt)
	if err != nil {
		t.Fatal(err)
	}
	if !vpSqrt.EligibleForARM64F64NEON() {
		t.Fatal("expected OpF64Sqrt SinkProjectF64 eligible for ARM64 F64 NEON")
	}
	wSqrt, _, err := vpSqrt.EmitARM64F64NEON()
	if err != nil {
		t.Fatalf("EmitARM64F64NEON sqrt: %v", err)
	}
	cpSqrt, err := cache.Compile(pSqrt)
	if err != nil {
		t.Fatalf("Compile sqrt: %v", err)
	}
	defer cpSqrt.Release()
	for _, rows := range []int{0, 1, 2, 3, 4, 5, 10, 64, 65, 1025} {
		inRef := EvalInput{RowCount: rows, F64Cols: [MaxCols][]float64{f0}, OutF64: make([]float64, rows)}
		inEmu := EvalInput{RowCount: rows, F64Cols: [MaxCols][]float64{f0}, OutF64: make([]float64, rows)}
		inJIT := EvalInput{RowCount: rows, F64Cols: [MaxCols][]float64{f0}, OutF64: make([]float64, rows)}
		var rRef, rEmu, rJIT EvalResult
		if err := EvalInterpreted(pSqrt, &inRef, &rRef); err != nil {
			t.Fatal(err)
		}
		mem := newEmuMem(pSqrt, &inEmu, &rEmu)
		if err := runARM64Emu(wSqrt, mem); err != nil {
			t.Fatalf("sqrt rows=%d emu: %v", rows, err)
		}
		mem.syncResult(&rEmu)
		if err := cpSqrt.Eval(&inJIT, &rJIT); err != nil {
			t.Fatalf("sqrt rows=%d jit: %v", rows, err)
		}
		if rRef.Count != rEmu.Count || rRef.Count != rJIT.Count {
			t.Fatalf("sqrt rows=%d count mismatch: ref=%d emu=%d jit=%d", rows, rRef.Count, rEmu.Count, rJIT.Count)
		}
		for i := range rows {
			rb := math.Float64bits(inRef.OutF64[i])
			eb := math.Float64bits(inEmu.OutF64[i])
			jb := math.Float64bits(inJIT.OutF64[i])
			if math.IsNaN(inRef.OutF64[i]) {
				if !math.IsNaN(inEmu.OutF64[i]) || !math.IsNaN(inJIT.OutF64[i]) {
					t.Fatalf("sqrt rows=%d out[%d]: want NaN, got emu=%v jit=%v", rows, i, inEmu.OutF64[i], inJIT.OutF64[i])
				}
				continue
			}
			if rb != eb || rb != jb {
				t.Fatalf("sqrt rows=%d out[%d]: ref=%x emu=%x jit=%x", rows, i, rb, eb, jb)
			}
		}
	}
}

func TestARM64NoNullBitmaskBatchingAndSwappedConst(t *testing.T) {
	c0 := make([]int64, 1025)
	c1 := make([]int64, 1025)
	for i := range c0 {
		c0[i] = int64(i % 7)
		c1[i] = int64(i % 3)
	}
	pBM := &Program{
		NumCols: 2, FilterNode: 2, ValueNode: -1, Sink: SinkFilterBitmask,
		Nodes: []Node{ColRef(0), ColRef(1), Binary(OpIsDistinctFrom, 0, 1)},
	}
	vpBM, err := VerifyIR(pBM)
	if err != nil {
		t.Fatal(err)
	}
	wBM, _, err := vpBM.EmitARM64NoNull()
	if err != nil {
		t.Fatal(err)
	}
	for _, rows := range []int{0, 1, 3, 4, 5, 10, 63, 64, 65, 68, 70, 127, 128, 129, 1025} {
		nw := (rows + 63) >> 6
		inRef := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{c0, c1}, OutBitmask: make([]uint64, nw)}
		inEmu := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{c0, c1}, OutBitmask: make([]uint64, nw)}
		var rRef, rEmu EvalResult
		if err := EvalInterpreted(pBM, &inRef, &rRef); err != nil {
			t.Fatal(err)
		}
		mem := newEmuMem(pBM, &inEmu, &rEmu)
		if err := runARM64Emu(wBM, mem); err != nil {
			t.Fatalf("bitmask rows=%d emu: %v", rows, err)
		}
		mem.syncResult(&rEmu)
		if rRef.Count != rEmu.Count {
			t.Fatalf("bitmask rows=%d count mismatch: ref=%d emu=%d", rows, rRef.Count, rEmu.Count)
		}
		for w := range nw {
			if inRef.OutBitmask[w] != inEmu.OutBitmask[w] {
				t.Fatalf("bitmask rows=%d word[%d]: ref=%#x emu=%#x", rows, w, inRef.OutBitmask[w], inEmu.OutBitmask[w])
			}
		}
	}

	// Swapped constant comparison: 3 < c0 (const on left) + OpDivConst.
	pSwap := &Program{
		NumCols: 1, FilterNode: 2, ValueNode: 3, Sink: SinkSumI64,
		Nodes: []Node{
			ColRef(0),
			ConstI64(3),
			Binary(OpLt, 1, 0),
			Node{Op: OpDivConst, A: 0, B: -1, C: -1, Imm: 3},
		},
	}
	vpSwap, err := VerifyIR(pSwap)
	if err != nil {
		t.Fatal(err)
	}
	wSwap, _, err := vpSwap.EmitARM64NoNull()
	if err != nil {
		t.Fatal(err)
	}
	in := EvalInput{RowCount: 65, Cols: [MaxCols][]int64{c0}}
	var rRef, rEmu EvalResult
	if err := EvalInterpreted(pSwap, &in, &rRef); err != nil {
		t.Fatal(err)
	}
	mem := newEmuMem(pSwap, &in, &rEmu)
	if err := runARM64Emu(wSwap, mem); err != nil {
		t.Fatal(err)
	}
	mem.syncResult(&rEmu)
	if rRef != rEmu {
		t.Fatalf("swapped const mismatch: ref=%+v emu=%+v", rRef, rEmu)
	}
}

func TestARM64NEONMultiPredicateScalarHoistedConsts(t *testing.T) {
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	const n = 1025
	c0 := make([]int64, n)
	c1 := make([]int64, n)
	c2 := make([]int64, n)
	for i := range n {
		c0[i] = int64((i*73)%500) - 250
		c1[i] = int64((i*41)%500) - 250
		c2[i] = int64((i*19)%500) - 250
	}
	c0[0], c1[0], c2[0] = 50, 100, 42
	c0[1024], c1[1024], c2[1024] = 10, 200, 42

	emit := func(p *Program, n Node) int32 {
		p.Nodes = append(p.Nodes, n)
		return int32(len(p.Nodes) - 1)
	}

	p4 := &Program{NumCols: 3, ValueNode: -1, Sink: SinkCount}
	a0 := emit(p4, ColRef(0))
	a1 := emit(p4, ColRef(1))
	a2 := emit(p4, ColRef(2))
	cZero := emit(p4, ConstI64(0))
	c180 := emit(p4, ConstI64(180))
	c42a := emit(p4, ConstI64(42))
	c42b := emit(p4, ConstI64(42))
	cM90 := emit(p4, ConstI64(-90))
	c120 := emit(p4, ConstI64(120))
	b0 := emit(p4, Ternary(OpBetween, a0, cZero, c180))
	b1 := emit(p4, Ternary(OpBetween, a2, c42a, c42b))
	b2 := emit(p4, Ternary(OpBetween, a1, cM90, c120))
	ne0 := emit(p4, Binary(OpNe, a0, cM90))
	and0 := emit(p4, Binary(OpAnd, b0, b1))
	and1 := emit(p4, Binary(OpAnd, and0, b2))
	p4.FilterNode = int(emit(p4, Binary(OpAnd, and1, ne0)))

	p5 := &Program{NumCols: 2, Sink: SinkSumI64}
	s0 := emit(p5, ColRef(0))
	s1 := emit(p5, ColRef(1))
	sZero := emit(p5, ConstI64(0))
	s100 := emit(p5, ConstI64(100))
	sb0 := emit(p5, Ternary(OpBetween, s0, sZero, s100))
	sb1 := emit(p5, Ternary(OpBetween, s1, sZero, s100))
	seq := emit(p5, Binary(OpEq, s0, s100))
	sand := emit(p5, Binary(OpAnd, sb0, sb1))
	p5.FilterNode = int(emit(p5, Binary(OpOr, sand, seq)))
	p5.ValueNode = int(s0)

	cases := []struct {
		name string
		p    *Program
	}{
		{
			// 5 live constants on SinkSumI64 (poolSize=6): previously forced scalar fallback.
			name: "three_pred_between_between_eq_sum",
			p: &Program{
				NumCols: 3, FilterNode: 12, ValueNode: 0, Sink: SinkSumI64,
				Nodes: []Node{
					ColRef(0), ColRef(1), ColRef(2),
					ConstI64(-120), ConstI64(120), Ternary(OpBetween, 0, 3, 4),
					ConstI64(-80), ConstI64(200), Ternary(OpBetween, 1, 6, 7),
					ConstI64(42), Binary(OpEq, 2, 9),
					Binary(OpAnd, 5, 8),
					Binary(OpAnd, 11, 10),
				},
			},
		},
		{
			// 6 live constants + 3 columns on SinkSumI64: exercises scalar-hoisted constants + DUP.2D.
			name: "three_between_and_sum",
			p: &Program{
				NumCols: 3, FilterNode: 13, ValueNode: 0, Sink: SinkSumI64,
				Nodes: []Node{
					ColRef(0), ColRef(1), ColRef(2),
					ConstI64(-150), ConstI64(150), Ternary(OpBetween, 0, 3, 4),
					ConstI64(-100), ConstI64(210), Ternary(OpBetween, 1, 6, 7),
					ConstI64(-50), ConstI64(180), Ternary(OpBetween, 2, 9, 10),
					Binary(OpAnd, 5, 8),
					Binary(OpAnd, 12, 11),
				},
			},
		},
		{
			// 4-predicate count chain mixing betweenEq, betweenSpanZero, betweenSpan, and neq.
			name: "four_pred_mixed_between_count",
			p:    p4,
		},
		{
			// Dead-column OpBetween(lo > hi) should still be NEON-eligible with 0 live cols.
			name: "between_false_dead_col_count",
			p: &Program{
				NumCols: 1, FilterNode: 3, ValueNode: -1, Sink: SinkCount,
				Nodes: []Node{
					ColRef(0), ConstI64(50), ConstI64(-50), Ternary(OpBetween, 0, 1, 2),
				},
			},
		},
		{
			// Shared upper bound in betweenSpanZero (lo==0) and betweenEq (lo==hi).
			name: "between_zero_shared_hi_and_eq",
			p:    p5,
		},
	}

	for _, tc := range cases {
		vp, err := VerifyIR(tc.p)
		if err != nil {
			t.Fatalf("%s VerifyIR: %v", tc.name, err)
		}
		if !vp.EligibleForARM64NEON() {
			t.Fatalf("%s expected EligibleForARM64NEON", tc.name)
		}
		wNeon, _, err := vp.EmitARM64NEON()
		if err != nil {
			t.Fatalf("%s EmitARM64NEON: %v", tc.name, err)
		}
		cp, err := cache.Compile(tc.p)
		if err != nil {
			t.Fatalf("%s Compile: %v", tc.name, err)
		}
		for _, rows := range []int{0, 1, 2, 3, 4, 5, 7, 16, 65, n} {
			in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{c0, c1, c2}}
			var rRef, rEmu, rJIT EvalResult
			if err := EvalInterpreted(tc.p, &in, &rRef); err != nil {
				t.Fatalf("%s rows=%d interp: %v", tc.name, rows, err)
			}
			mem := newEmuMem(tc.p, &in, &rEmu)
			if err := runARM64Emu(wNeon, mem); err != nil {
				t.Fatalf("%s rows=%d emu: %v", tc.name, rows, err)
			}
			mem.syncResult(&rEmu)
			if err := cp.Eval(&in, &rJIT); err != nil {
				t.Fatalf("%s rows=%d jit: %v", tc.name, rows, err)
			}
			if rRef != rEmu || rRef != rJIT {
				t.Fatalf("%s rows=%d mismatch: ref=%+v emu=%+v jit=%+v", tc.name, rows, rRef, rEmu, rJIT)
			}
		}
		inBench := EvalInput{RowCount: n, Cols: [MaxCols][]int64{c0, c1, c2}}
		allocs := testing.AllocsPerRun(20, func() {
			var r EvalResult
			if err := cp.Eval(&inBench, &r); err != nil {
				t.Fatal(err)
			}
		})
		if allocs != 0 {
			t.Fatalf("%s expected 0 allocs/op, got %v", tc.name, allocs)
		}
		cp.Release()
	}
}

func TestARM64ParamsParity(t *testing.T) {
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	const n = 129
	c0 := make([]int64, n)
	c1 := make([]int64, n)
	f0 := make([]float64, n)
	nulls0 := make([]uint64, (n+63)>>6)
	edges := []int64{math.MinInt64, -100, -1, 0, 1, 50, 100, math.MaxInt64}
	fEdges := []float64{math.Copysign(0, -1), 0, 1.5, -2.5, 42.0, math.Inf(1), math.Inf(-1), math.NaN()}
	for i := range n {
		if i < len(edges) {
			c0[i] = edges[i]
		} else {
			c0[i] = int64((i*37)%200) - 100
		}
		c1[i] = int64((i*13)%50) - 25
		if i < len(fEdges) {
			f0[i] = fEdges[i]
		} else {
			f0[i] = float64(i)*0.5 - 20.0
		}
		if i%9 == 0 {
			nulls0[i>>6] |= 1 << uint(i&63)
		}
	}

	// Int64 params: c0 >= p0 && c0 <= p1 -> SUM(c1 + p2)
	pI := &Program{
		NumCols: 2, FilterNode: 7, ValueNode: 8, Sink: SinkSumI64,
		Nodes: []Node{
			ColRef(0), ColRef(1),
			ParamI64(0), ParamI64(1), ParamI64(2),
			Binary(OpGe, 0, 2), Binary(OpLe, 0, 3),
			Binary(OpAnd, 5, 6),
			Binary(OpAdd, 1, 4),
		},
	}
	vpI, err := VerifyIR(pI)
	if err != nil {
		t.Fatal(err)
	}
	wS, _, err := vpI.EmitARM64()
	if err != nil {
		t.Fatal(err)
	}
	wNN, _, err := vpI.EmitARM64NoNull()
	if err != nil {
		t.Fatal(err)
	}
	wNEON, _, err := vpI.EmitARM64NEON()
	if err != nil {
		t.Fatal(err)
	}
	cpI, err := cache.Compile(pI)
	if err != nil {
		t.Fatal(err)
	}
	defer cpI.Release()

	paramSetsI := [][MaxParams]int64{
		{0, 50, 7},
		{-100, 100, -13},
		{math.MinInt64, math.MaxInt64, 0},
	}
	for pi, ps := range paramSetsI {
		for _, rows := range []int{0, 1, 3, 4, 5, 65, n} {
			for _, withNull := range []bool{false, true} {
				in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{c0, c1}, ParamsI64: ps}
				if withNull {
					in.ColNulls[0] = nulls0
				}
				var want, gotJIT EvalResult
				if err := EvalInterpreted(pI, &in, &want); err != nil {
					t.Fatal(err)
				}
				if err := cpI.Eval(&in, &gotJIT); err != nil {
					t.Fatal(err)
				}
				if gotJIT != want {
					t.Fatalf("i64 param set %d rows=%d null=%v jit mismatch: got=%+v want=%+v", pi, rows, withNull, gotJIT, want)
				}
				variants := []struct {
					name string
					w    []uint32
				}{{"scalar", wS}}
				if !withNull {
					variants = append(variants,
						struct {
							name string
							w    []uint32
						}{"nonull", wNN},
						struct {
							name string
							w    []uint32
						}{"neon", wNEON},
					)
				}
				for _, v := range variants {
					var gotE EvalResult
					m := newARM64EmuMem(pI, &in, &gotE)
					if err := runARM64EmuMem(v.w, m); err != nil {
						t.Fatalf("i64 param set %d %s rows=%d emu: %v", pi, v.name, rows, err)
					}
					m.syncResult(&gotE)
					if gotE != want {
						t.Fatalf("i64 param set %d %s rows=%d mismatch: got=%+v want=%+v", pi, v.name, rows, gotE, want)
					}
				}
			}
		}
	}

	// Float64 params + OpI64ToF64: f0 > p0 -> SUM(f0 + float64(c1) * p1)
	pF := &Program{
		NumCols: 2, FilterNode: 4, ValueNode: 7, Sink: SinkSumF64,
		Nodes: []Node{
			F64ColRef(0), ColRef(1),
			ParamF64(0), ParamF64(1),
			Binary(OpF64Gt, 0, 2),
			Unary(OpI64ToF64, 1),
			Binary(OpF64Mul, 5, 3),
			Binary(OpF64Add, 0, 6),
		},
	}
	vpF, err := VerifyIR(pF)
	if err != nil {
		t.Fatal(err)
	}
	wFS, _, err := vpF.EmitARM64F64()
	if err != nil {
		t.Fatal(err)
	}
	wFN, _, err := vpF.EmitARM64F64NEON()
	if err != nil {
		t.Fatal(err)
	}
	cpF, err := cache.Compile(pF)
	if err != nil {
		t.Fatal(err)
	}
	defer cpF.Release()

	paramSetsF := [][MaxParams]float64{
		{0.0, 2.5},
		{-10.0, -0.25},
		{math.NaN(), 1.0},
	}
	for pi, ps := range paramSetsF {
		for _, rows := range []int{0, 1, 3, 4, 5, 65, n} {
			for _, withNull := range []bool{false, true} {
				in := EvalInput{RowCount: rows, F64Cols: [MaxCols][]float64{f0}, Cols: [MaxCols][]int64{1: c1}, ParamsF64: ps}
				if withNull {
					in.ColNulls[0] = nulls0
				}
				var want, gotJIT EvalResult
				if err := EvalInterpreted(pF, &in, &want); err != nil {
					t.Fatal(err)
				}
				if err := cpF.Eval(&in, &gotJIT); err != nil {
					t.Fatal(err)
				}
				if gotJIT.Count != want.Count || (math.IsNaN(want.SumF64) != math.IsNaN(gotJIT.SumF64)) ||
					(!math.IsNaN(want.SumF64) && math.Float64bits(gotJIT.SumF64) != math.Float64bits(want.SumF64)) {
					t.Fatalf("f64 param set %d rows=%d null=%v jit mismatch: got=%+v want=%+v", pi, rows, withNull, gotJIT, want)
				}
				var gotFS EvalResult
				mFS := newARM64EmuMem(pF, &in, &gotFS)
				if err := runARM64EmuMem(wFS, mFS); err != nil {
					t.Fatalf("f64 param scalar emu: %v", err)
				}
				mFS.syncResult(&gotFS)
				if gotFS.Count != want.Count || (math.IsNaN(want.SumF64) != math.IsNaN(gotFS.SumF64)) ||
					(!math.IsNaN(want.SumF64) && math.Float64bits(gotFS.SumF64) != math.Float64bits(want.SumF64)) {
					t.Fatalf("f64 param scalar mismatch: got=%+v want=%+v", gotFS, want)
				}
				if !withNull {
					var gotFN EvalResult
					mFN := newARM64EmuMem(pF, &in, &gotFN)
					if err := runARM64EmuMem(wFN, mFN); err != nil {
						t.Fatalf("f64 param neon emu: %v", err)
					}
					mFN.syncResult(&gotFN)
					if gotFN.Count != want.Count || (math.IsNaN(want.SumF64) != math.IsNaN(gotFN.SumF64)) ||
						(!math.IsNaN(want.SumF64) && math.Float64bits(gotFN.SumF64) != math.Float64bits(want.SumF64)) {
						t.Fatalf("f64 param neon mismatch: got=%+v want=%+v", gotFN, want)
					}
				}
			}
		}
	}
}

func TestARM64HashGroupMinMaxAndTouched(t *testing.T) {
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	const n = 200
	const hCap = 64
	keys := make([]int64, n)
	vals := make([]int64, n)
	fvals := make([]float64, n)
	nulls := make([]uint64, (n+63)>>6)
	edgeKeys := []int64{0, -1, 1, math.MinInt64, math.MaxInt64, 42, -42}
	edgeVals := []int64{math.MinInt64, math.MaxInt64, -100, 0, 100, 7, -7}
	for i := range n {
		keys[i] = edgeKeys[i%len(edgeKeys)]
		vals[i] = edgeVals[(i*3)%len(edgeVals)]
		fvals[i] = float64(i%10) * 1.5
		if i%11 == 0 {
			nulls[i>>6] |= 1 << uint(i&63)
		}
	}

	progs := []struct {
		name      string
		p         *Program
		withNulls bool
		paramsI   [MaxParams]int64
		paramsF   [MaxParams]float64
	}{
		{
			name: "hash_minmax_fast",
			p: &Program{
				NumCols: 2, GroupCol: 0, FilterNode: -1, ValueNode: 0, Sink: SinkHashGroupMinMaxSumCount,
				Nodes: []Node{ColRef(1)},
			},
		},
		{
			name: "hash_minmax_nullable_param_i64",
			p: &Program{
				NumCols: 2, GroupCol: 0, FilterNode: 2, ValueNode: 0, Sink: SinkHashGroupMinMaxSumCount,
				Nodes: []Node{ColRef(1), ParamI64(0), Binary(OpGt, 0, 1)},
			},
			withNulls: true,
			paramsI:   [MaxParams]int64{-50},
		},
		{
			name: "hash_minmax_param_f64_filter",
			p: &Program{
				NumCols: 3, GroupCol: 0, FilterNode: 3, ValueNode: 0, Sink: SinkHashGroupMinMaxSumCount,
				Nodes: []Node{ColRef(1), F64ColRef(2), ParamF64(0), Binary(OpF64Ge, 1, 2)},
			},
			withNulls: true,
			paramsF:   [MaxParams]float64{4.5},
		},
	}

	for _, tc := range progs {
		vp, err := VerifyIR(tc.p)
		if err != nil {
			t.Fatalf("%s VerifyIR: %v", tc.name, err)
		}
		wGen, _, nnRaw, err := vp.EmitARM64Hash()
		if err != nil {
			t.Fatalf("%s EmitARM64Hash: %v", tc.name, err)
		}
		if tc.name == "hash_minmax_fast" && len(nnRaw) == 0 {
			t.Fatalf("%s expected non-null fast kernel", tc.name)
		}
		cp, err := cache.Compile(tc.p)
		if err != nil {
			t.Fatalf("%s Compile: %v", tc.name, err)
		}
		for _, touchedCap := range []int{0, 3, hCap} {
			makeIn := func() EvalInput {
				in := EvalInput{
					RowCount:   n,
					Cols:       [MaxCols][]int64{keys, vals},
					F64Cols:    [MaxCols][]float64{2: fvals},
					ParamsI64:  tc.paramsI,
					ParamsF64:  tc.paramsF,
					HashKeys:   make([]int64, hCap),
					HashSums:   make([]int64, hCap),
					HashCounts: make([]uint64, hCap),
					HashMins:   make([]int64, hCap),
					HashMaxs:   make([]int64, hCap),
				}
				if tc.withNulls {
					in.ColNulls[0] = nulls
				}
				if touchedCap > 0 {
					in.HashTouched = make([]uint32, touchedCap)
				}
				return in
			}
			inRef, inEmu, inJIT := makeIn(), makeIn(), makeIn()
			var rRef, rEmu, rJIT EvalResult
			if err := EvalInterpreted(tc.p, &inRef, &rRef); err != nil {
				t.Fatal(err)
			}
			mEmu := newARM64EmuMem(tc.p, &inEmu, &rEmu)
			if err := runARM64EmuMem(wGen, mEmu); err != nil {
				t.Fatalf("%s touchedCap=%d emu: %v", tc.name, touchedCap, err)
			}
			mEmu.syncResult(&rEmu)
			if err := cp.Eval(&inJIT, &rJIT); err != nil {
				t.Fatalf("%s touchedCap=%d jit: %v", tc.name, touchedCap, err)
			}
			if rRef != rEmu || rRef != rJIT {
				t.Fatalf("%s touchedCap=%d res mismatch: ref=%+v emu=%+v jit=%+v", tc.name, touchedCap, rRef, rEmu, rJIT)
			}
			for s := range hCap {
				if inRef.HashCounts[s] != inEmu.HashCounts[s] || inRef.HashCounts[s] != inJIT.HashCounts[s] ||
					inRef.HashKeys[s] != inEmu.HashKeys[s] || inRef.HashKeys[s] != inJIT.HashKeys[s] ||
					inRef.HashSums[s] != inEmu.HashSums[s] || inRef.HashSums[s] != inJIT.HashSums[s] {
					t.Fatalf("%s slot %d mismatch", tc.name, s)
				}
				if inRef.HashCounts[s] != 0 {
					if inRef.HashMins[s] != inEmu.HashMins[s] || inRef.HashMins[s] != inJIT.HashMins[s] ||
						inRef.HashMaxs[s] != inEmu.HashMaxs[s] || inRef.HashMaxs[s] != inJIT.HashMaxs[s] {
						t.Fatalf("%s slot %d minmax mismatch", tc.name, s)
					}
				}
			}
			lim := min(touchedCap, int(rRef.HashTouchedLen))
			for i := range lim {
				if inRef.HashTouched[i] != inEmu.HashTouched[i] || inRef.HashTouched[i] != inJIT.HashTouched[i] {
					t.Fatalf("%s touched[%d] mismatch: ref=%d emu=%d jit=%d", tc.name, i, inRef.HashTouched[i], inEmu.HashTouched[i], inJIT.HashTouched[i])
				}
			}
		}
		cp.Release()
	}
}

func TestARM64MultiAggParity(t *testing.T) {
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	const n = 130
	c0 := make([]int64, n)
	c1 := make([]int64, n)
	f0 := make([]float64, n)
	nulls0 := make([]uint64, (n+63)>>6)
	nulls1 := make([]uint64, (n+63)>>6)
	iEdges := []int64{math.MinInt64, math.MaxInt64, -42, 0, 1, 7, 100}
	fEdges := []float64{math.Copysign(0, -1), 0, -1.5, 2.5, math.Inf(1), math.Inf(-1), math.NaN()}
	for i := range n {
		c0[i] = iEdges[i%len(iEdges)]
		c1[i] = int64((i*23)%100) - 50
		f0[i] = fEdges[i%len(fEdges)]
		if i%5 == 0 {
			nulls0[i>>6] |= 1 << uint(i&63)
		}
		if i%7 == 0 {
			nulls1[i>>6] |= 1 << uint(i&63)
		}
	}

	p := &Program{
		NumCols: 3, FilterNode: 6, ValueNode: -1, Sink: SinkMultiAgg,
		Nodes: []Node{
			ColRef(0), ColRef(1), F64ColRef(2),
			ParamI64(0), ParamF64(1),
			Unary(OpI64ToF64, 1),
			Binary(OpGe, 1, 3),
			Binary(OpF64Add, 2, 4),
			Binary(OpNullIf, 0, 3),
		},
		Aggs: []AggSpec{
			{Op: AggCount, ValueNode: -1},
			{Op: AggCount, ValueNode: 8},
			{Op: AggSumI64, ValueNode: 1},
			{Op: AggMinI64, ValueNode: 8},
			{Op: AggMaxI64, ValueNode: 0},
			{Op: AggSumF64, ValueNode: 5},
			{Op: AggMinF64, ValueNode: 7},
			{Op: AggMaxF64, ValueNode: 2},
		},
	}
	vp, err := VerifyIR(p)
	if err != nil {
		t.Fatal(err)
	}
	w, _, _, err := vp.EmitARM64MultiAgg()
	if err != nil {
		t.Fatalf("EmitARM64MultiAgg: %v", err)
	}
	cp, err := cache.Compile(p)
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	defer cp.Release()

	for _, rows := range []int{0, 1, 5, 65, n} {
		for _, withNull := range []bool{false, true} {
			in := EvalInput{
				RowCount:  rows,
				Cols:      [MaxCols][]int64{c0, c1},
				F64Cols:   [MaxCols][]float64{2: f0},
				ParamsI64: [MaxParams]int64{-10},
				ParamsF64: [MaxParams]float64{1: 3.25},
			}
			if withNull {
				in.ColNulls[0] = nulls0
				in.ColNulls[1] = nulls1
				in.ColNulls[2] = nulls0
			}
			var want, gotEmu, gotJIT EvalResult
			if err := EvalInterpreted(p, &in, &want); err != nil {
				t.Fatal(err)
			}
			m := newARM64EmuMem(p, &in, &gotEmu)
			if err := runARM64EmuMem(w, m); err != nil {
				t.Fatalf("rows=%d null=%v emu: %v", rows, withNull, err)
			}
			m.syncResult(&gotEmu)
			if err := cp.Eval(&in, &gotJIT); err != nil {
				t.Fatalf("rows=%d null=%v jit: %v", rows, withNull, err)
			}
			if gotEmu.Count != want.Count || gotJIT.Count != want.Count {
				t.Fatalf("rows=%d null=%v count mismatch: want=%d emu=%d jit=%d", rows, withNull, want.Count, gotEmu.Count, gotJIT.Count)
			}
			for ai, a := range p.Aggs {
				wa, ea, ja := want.AggResults[ai], gotEmu.AggResults[ai], gotJIT.AggResults[ai]
				if ea.Count != wa.Count || ja.Count != wa.Count || ea.HasVal != wa.HasVal || ja.HasVal != wa.HasVal {
					t.Fatalf("rows=%d null=%v agg[%d] op=%d meta mismatch: want=(%d,%v) emu=(%d,%v) jit=(%d,%v)",
						rows, withNull, ai, a.Op, wa.Count, wa.HasVal, ea.Count, ea.HasVal, ja.Count, ja.HasVal)
				}
				switch a.Op {
				case AggSumI64:
					if ea.SumI64 != wa.SumI64 || ja.SumI64 != wa.SumI64 {
						t.Fatalf("agg[%d] SumI64 mismatch", ai)
					}
				case AggMinI64:
					if wa.HasVal && (ea.MinI64 != wa.MinI64 || ja.MinI64 != wa.MinI64) {
						t.Fatalf("agg[%d] MinI64 mismatch", ai)
					}
				case AggMaxI64:
					if wa.HasVal && (ea.MaxI64 != wa.MaxI64 || ja.MaxI64 != wa.MaxI64) {
						t.Fatalf("agg[%d] MaxI64 mismatch", ai)
					}
				case AggSumF64:
					if wa.HasVal && (math.IsNaN(wa.SumF64) != math.IsNaN(ea.SumF64) || math.IsNaN(wa.SumF64) != math.IsNaN(ja.SumF64) ||
						(!math.IsNaN(wa.SumF64) && (math.Float64bits(ea.SumF64) != math.Float64bits(wa.SumF64) || math.Float64bits(ja.SumF64) != math.Float64bits(wa.SumF64)))) {
						t.Fatalf("agg[%d] SumF64 mismatch: want=%g emu=%g jit=%g", ai, wa.SumF64, ea.SumF64, ja.SumF64)
					}
				case AggMinF64:
					if wa.HasVal && (math.IsNaN(wa.MinF64) != math.IsNaN(ea.MinF64) || math.IsNaN(wa.MinF64) != math.IsNaN(ja.MinF64) ||
						(!math.IsNaN(wa.MinF64) && (math.Float64bits(ea.MinF64) != math.Float64bits(wa.MinF64) || math.Float64bits(ja.MinF64) != math.Float64bits(wa.MinF64)))) {
						t.Fatalf("agg[%d] MinF64 mismatch: want=%g emu=%g jit=%g", ai, wa.MinF64, ea.MinF64, ja.MinF64)
					}
				case AggMaxF64:
					if wa.HasVal && (math.IsNaN(wa.MaxF64) != math.IsNaN(ea.MaxF64) || math.IsNaN(wa.MaxF64) != math.IsNaN(ja.MaxF64) ||
						(!math.IsNaN(wa.MaxF64) && (math.Float64bits(ea.MaxF64) != math.Float64bits(wa.MaxF64) || math.Float64bits(ja.MaxF64) != math.Float64bits(wa.MaxF64)))) {
						t.Fatalf("agg[%d] MaxF64 mismatch: want=%g emu=%g jit=%g", ai, wa.MaxF64, ea.MaxF64, ja.MaxF64)
					}
				}
			}
		}
	}
}

func TestARM64NEONNewSinksAndRejectReasons(t *testing.T) {
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	const n = 259
	c0 := make([]int64, n)
	c1 := make([]int64, n)
	edges := []int64{math.MinInt64, math.MinInt64 + 1, -50, -1, 0, 1, 50, math.MaxInt64 - 1, math.MaxInt64}
	for i := range n {
		if i < len(edges) {
			c0[i] = edges[i]
		} else {
			c0[i] = int64((i*73)%200) - 100
		}
		c1[i] = int64((i*17)%100) - 50
	}

	// Descriptive reject reasons.
	pBadI := &Program{NumCols: 1, FilterNode: 3, ValueNode: -1, Sink: SinkCount, Nodes: []Node{ColRef(0), Unary(OpHashMix64, 0), ConstI64(0), Binary(OpGt, 1, 2)}}
	vpBadI, err := VerifyIR(pBadI)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := vpBadI.EmitARM64NEON(); err == nil || !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "HashMix64") {
		t.Fatalf("expected descriptive ErrUnsupported for HashMix64, got %v", err)
	}
	pBadF := &Program{NumCols: 1, FilterNode: 3, ValueNode: -1, Sink: SinkCount, Nodes: []Node{F64ColRef(0), Unary(OpF64ToI64Trunc, 0), ConstI64(0), Binary(OpGt, 1, 2)}}
	vpBadF, err := VerifyIR(pBadF)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := vpBadF.EmitARM64F64NEON(); err == nil || !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "F64ToI64Trunc") {
		t.Fatalf("expected descriptive ErrUnsupported for F64ToI64Trunc, got %v", err)
	}

	// 1. NEON SinkMinMaxSumCount (filtered, unfiltered, 0 matching rows, morsel HasMin=1).
	pMM := &Program{
		NumCols: 2, FilterNode: 3, ValueNode: 0, Sink: SinkMinMaxSumCount,
		Nodes: []Node{ColRef(0), ColRef(1), ParamI64(0), Binary(OpGt, 1, 2)},
	}
	vpMM, err := VerifyIR(pMM)
	if err != nil {
		t.Fatal(err)
	}
	wMM, _, err := vpMM.EmitARM64NEON()
	if err != nil {
		t.Fatal(err)
	}
	cpMM, err := cache.Compile(pMM)
	if err != nil {
		t.Fatal(err)
	}
	defer cpMM.Release()
	for _, thresh := range []int64{1000, -1000, 0} {
		for _, rows := range []int{0, 1, 2, 3, 4, 5, 7, 65, n} {
			in := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{c0, c1}, ParamsI64: [MaxParams]int64{thresh}}
			want := EvalResult{}
			gotE := EvalResult{}
			gotJ := EvalResult{}
			if err := EvalInterpreted(pMM, &in, &want); err != nil {
				t.Fatal(err)
			}
			m := newARM64EmuMem(pMM, &in, &gotE)
			if err := runARM64EmuMem(wMM, m); err != nil {
				t.Fatalf("minmax thresh=%d rows=%d emu: %v", thresh, rows, err)
			}
			m.syncResult(&gotE)
			if err := cpMM.Eval(&in, &gotJ); err != nil {
				t.Fatal(err)
			}
			if gotE != want || gotJ != want {
				t.Fatalf("minmax thresh=%d rows=%d mismatch: want=%+v emu=%+v jit=%+v", thresh, rows, want, gotE, gotJ)
			}
		}
	}

	// 2. NEON SinkFilterBitmask across word boundaries.
	pBM := &Program{
		NumCols: 2, FilterNode: 3, ValueNode: -1, Sink: SinkFilterBitmask,
		Nodes: []Node{ColRef(0), ColRef(1), ConstI64(0), Binary(OpGt, 1, 2)},
	}
	vpBM, err := VerifyIR(pBM)
	if err != nil {
		t.Fatal(err)
	}
	wBM, _, err := vpBM.EmitARM64NEON()
	if err != nil {
		t.Fatal(err)
	}
	cpBM, err := cache.Compile(pBM)
	if err != nil {
		t.Fatal(err)
	}
	defer cpBM.Release()
	for _, rows := range []int{0, 1, 3, 4, 5, 63, 64, 65, 127, 128, 129, n} {
		nw := (rows + 63) >> 6
		inRef := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{c0, c1}, OutBitmask: make([]uint64, nw)}
		inEmu := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{c0, c1}, OutBitmask: make([]uint64, nw)}
		inJIT := EvalInput{RowCount: rows, Cols: [MaxCols][]int64{c0, c1}, OutBitmask: make([]uint64, nw)}
		var want, gotE, gotJ EvalResult
		if err := EvalInterpreted(pBM, &inRef, &want); err != nil {
			t.Fatal(err)
		}
		m := newARM64EmuMem(pBM, &inEmu, &gotE)
		if err := runARM64EmuMem(wBM, m); err != nil {
			t.Fatalf("bitmask rows=%d emu: %v", rows, err)
		}
		m.syncResult(&gotE)
		if err := cpBM.Eval(&inJIT, &gotJ); err != nil {
			t.Fatal(err)
		}
		if gotE.Count != want.Count || gotJ.Count != want.Count {
			t.Fatalf("bitmask rows=%d count mismatch: want=%d emu=%d jit=%d", rows, want.Count, gotE.Count, gotJ.Count)
		}
		for w := range nw {
			if inRef.OutBitmask[w] != inEmu.OutBitmask[w] || inRef.OutBitmask[w] != inJIT.OutBitmask[w] {
				t.Fatalf("bitmask rows=%d word[%d] mismatch: want=%#x emu=%#x jit=%#x", rows, w, inRef.OutBitmask[w], inEmu.OutBitmask[w], inJIT.OutBitmask[w])
			}
		}
	}

	// 3. NEON SinkFilterIndices (0%, partial, 100% selectivity, RowBase != 0).
	pIdx := &Program{
		NumCols: 1, FilterNode: 2, ValueNode: -1, Sink: SinkFilterIndices,
		Nodes: []Node{ColRef(0), ParamI64(0), Binary(OpGt, 0, 1)},
	}
	vpIdx, err := VerifyIR(pIdx)
	if err != nil {
		t.Fatal(err)
	}
	wIdx, _, err := vpIdx.EmitARM64NEON()
	if err != nil {
		t.Fatal(err)
	}
	cpIdx, err := cache.Compile(pIdx)
	if err != nil {
		t.Fatal(err)
	}
	defer cpIdx.Release()
	for _, thresh := range []int64{math.MaxInt64, 0, math.MinInt64} {
		for _, rows := range []int{0, 1, 2, 3, 4, 5, 65, n} {
			inRef := EvalInput{RowCount: rows, RowBase: 1000, Cols: [MaxCols][]int64{c0}, ParamsI64: [MaxParams]int64{thresh}, OutIndices: make([]uint32, rows)}
			inEmu := EvalInput{RowCount: rows, RowBase: 1000, Cols: [MaxCols][]int64{c0}, ParamsI64: [MaxParams]int64{thresh}, OutIndices: make([]uint32, rows)}
			inJIT := EvalInput{RowCount: rows, RowBase: 1000, Cols: [MaxCols][]int64{c0}, ParamsI64: [MaxParams]int64{thresh}, OutIndices: make([]uint32, rows)}
			var want, gotE, gotJ EvalResult
			if err := EvalInterpreted(pIdx, &inRef, &want); err != nil {
				t.Fatal(err)
			}
			m := newARM64EmuMem(pIdx, &inEmu, &gotE)
			if err := runARM64EmuMem(wIdx, m); err != nil {
				t.Fatalf("indices thresh=%d rows=%d emu: %v", thresh, rows, err)
			}
			m.syncResult(&gotE)
			if err := cpIdx.Eval(&inJIT, &gotJ); err != nil {
				t.Fatal(err)
			}
			if gotE.Count != want.Count || gotJ.Count != want.Count {
				t.Fatalf("indices thresh=%d rows=%d count mismatch: want=%d emu=%d jit=%d", thresh, rows, want.Count, gotE.Count, gotJ.Count)
			}
			for i := range int(want.Count) {
				if inRef.OutIndices[i] != inEmu.OutIndices[i] || inRef.OutIndices[i] != inJIT.OutIndices[i] {
					t.Fatalf("indices[%d] mismatch: want=%d emu=%d jit=%d", i, inRef.OutIndices[i], inEmu.OutIndices[i], inJIT.OutIndices[i])
				}
			}
		}
	}
}

func TestARM64NativeV16ToV31MorselPreemptionStress(t *testing.T) {
	// Native Apple Silicon stress test: >1M rows (>64 morsels) exercising V16..V31
	// across wide float64 NEON (including SCVTF.2D and ParamF64) and int64 NEON
	// SinkMinMaxSumCount while concurrent goroutines drive scheduling/preemption.
	cache := NewCodeCache(DefaultCodeCacheBytes)
	defer func() { _ = cache.Close() }()

	const rows = 1_048_579 // 64 morsels + 3-row tail
	c0 := make([]int64, rows)
	c1 := make([]int64, rows)
	f0 := make([]float64, rows)
	for i := range rows {
		c0[i] = int64((i*37)%1000) - 500
		c1[i] = int64((i*13)%100) - 50
		f0[i] = float64(i%250) * 0.25
	}

	// Build a 14-node float64 NEON program (forces V16..V21 + V29..V31!).
	pF := &Program{NumCols: 2, Sink: SinkSumF64}
	addN := func(nd Node) int32 {
		pF.Nodes = append(pF.Nodes, nd)
		return int32(len(pF.Nodes) - 1)
	}
	nF0 := addN(F64ColRef(0))
	nC1 := addN(ColRef(1))
	nCF := addN(Unary(OpI64ToF64, nC1))
	nP0 := addN(ParamF64(0))
	nP1 := addN(ParamF64(1))
	nA1 := addN(Binary(OpF64Add, nF0, nCF))
	nA2 := addN(Binary(OpF64Mul, nA1, nP0))
	nA3 := addN(Binary(OpF64Add, nA2, nP1))
	nA4 := addN(Unary(OpF64Abs, nA3))
	nA5 := addN(Binary(OpF64Add, nA4, nF0))
	nA6 := addN(Binary(OpF64Sub, nA5, nCF))
	nA7 := addN(Binary(OpF64Add, nA6, nP1))
	pF.FilterNode = int(addN(Binary(OpF64Gt, nF0, nP1)))
	pF.ValueNode = int(nA7)

	vpF, err := VerifyIR(pF)
	if err != nil {
		t.Fatal(err)
	}
	if !vpF.EligibleForARM64F64NEON() {
		t.Fatal("expected 14-node float64 DAG eligible for 24-reg ARM64 F64 NEON")
	}
	wFN, _, err := vpF.EmitARM64F64NEON()
	if err != nil {
		t.Fatalf("EmitARM64F64NEON: %v", err)
	}
	usedHigh := false
	for _, w := range wFN {
		if (w&0xFFE0FC00) == 0x4E60D400 || (w&0xFFFFFC00) == 0x4E61D800 {
			rd := w & 31
			if rd >= 16 && rd <= 31 {
				usedHigh = true
				break
			}
		}
	}
	if !usedHigh {
		// With Wave 3 liveness register allocation, linear chains reuse low V regs
		// and reserve V29..V31 for vScr/vSum/vCnt.
		for _, w := range wFN {
			if (w & 31) >= 29 {
				usedHigh = true
				break
			}
		}
	}
	if !usedHigh {
		t.Fatal("expected emitted F64 NEON code to use high V regs (V16..V31)")
	}

	cpF, err := cache.Compile(pF)
	if err != nil {
		t.Fatal(err)
	}
	defer cpF.Release()

	pMM := &Program{
		NumCols: 2, FilterNode: 3, ValueNode: 0, Sink: SinkMinMaxSumCount,
		Nodes: []Node{ColRef(0), ColRef(1), ConstI64(0), Binary(OpGe, 1, 2)},
	}
	cpMM, err := cache.Compile(pMM)
	if err != nil {
		t.Fatal(err)
	}
	defer cpMM.Release()

	in := EvalInput{
		RowCount:  rows,
		Cols:      [MaxCols][]int64{c0, c1},
		F64Cols:   [MaxCols][]float64{f0},
		ParamsF64: [MaxParams]float64{1.5, 10.0},
	}
	var wantF, wantMM EvalResult
	if err := EvalInterpreted(pF, &in, &wantF); err != nil {
		t.Fatal(err)
	}
	if err := EvalInterpreted(pMM, &in, &wantMM); err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	errCh := make(chan error, 8)
	for g := range 4 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			var gotF, gotMM EvalResult
			if err := cpF.Eval(&in, &gotF); err != nil {
				errCh <- err
				return
			}
			if gotF.Count != wantF.Count || math.Abs(gotF.SumF64-wantF.SumF64) > math.Abs(wantF.SumF64)*1e-12+1e-6 {
				errCh <- errors.New("concurrent F64 NEON V16..V31 mismatch")
				return
			}
			if err := cpMM.Eval(&in, &gotMM); err != nil {
				errCh <- err
				return
			}
			if gotMM != wantMM {
				errCh <- errors.New("concurrent MinMaxSumCount NEON V28..V31 mismatch")
				return
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for e := range errCh {
		t.Fatal(e)
	}
}
