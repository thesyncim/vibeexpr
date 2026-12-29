package exprjit

import (
	"math"
	"math/rand/v2"
	"testing"
)

func f64BitsEqual(a, b float64) bool {
	if math.IsNaN(a) && math.IsNaN(b) {
		return true
	}
	return math.Float64bits(a) == math.Float64bits(b)
}

func f64CornerValues() []float64 {
	return []float64{
		math.Copysign(0, -1), // -0.0
		0.0,                  // +0.0
		math.NaN(),
		math.Inf(1),
		math.Inf(-1),
		math.SmallestNonzeroFloat64,
		-math.SmallestNonzeroFloat64,
		math.Ldexp(1, -1022), // smallest normal positive
		-math.Ldexp(1, -1022),
		math.Ldexp(1, -1023), // largest-exponent subnormal
		math.Ldexp(1, -1),    // 0.5
		-0.5,
		1.0,
		-1.0,
		2.0,
		-2.0,
		4.0,
		8.0,
		0.1,
		0.2,
		0.3,
		1.5,
		-1.5,
		42.75,
		math.MaxFloat64,
		-math.MaxFloat64,
		9223372036854775808.0,  // 2^63
		-9223372036854775808.0, // -2^63
		math.Ldexp(1, 1022),
		math.Ldexp(1, 1023),
	}
}

func genRandomF64OrMixedProgram(rng *rand.Rand) *Program {
	// 4 columns: cols 0,1 are float64; cols 2,3 are int64.
	const numCols = 4
	nodes := make([]Node, 0, 28)
	var f64Nodes, i64Nodes, boolNodes []int32

	corners := f64CornerValues()
	i64Corners := []int64{math.MinInt64, math.MinInt64 + 1, -100, -8, -2, -1, 0, 1, 2, 4, 7, 8, 100, math.MaxInt64 - 1, math.MaxInt64}

	// Seed base leaves.
	nodes = append(nodes, F64ColRef(0), F64ColRef(1), ColRef(2), ColRef(3))
	f64Nodes = append(f64Nodes, 0, 1)
	i64Nodes = append(i64Nodes, 2, 3)

	nSteps := 4 + rng.IntN(14)
	for range nSteps {
		if len(nodes) >= MaxOps-4 {
			break
		}
		pick := rng.IntN(100)
		idx := int32(len(nodes))
		switch {
		case pick < 12:
			c := corners[rng.IntN(len(corners))]
			nodes = append(nodes, F64Const(c))
			f64Nodes = append(f64Nodes, idx)
		case pick < 20:
			c := i64Corners[rng.IntN(len(i64Corners))]
			nodes = append(nodes, ConstI64(c))
			i64Nodes = append(i64Nodes, idx)
		case pick < 32:
			a := f64Nodes[rng.IntN(len(f64Nodes))]
			ops := []Op{OpF64Neg, OpF64Abs, OpF64Sqrt}
			nodes = append(nodes, Unary(ops[rng.IntN(len(ops))], a))
			f64Nodes = append(f64Nodes, idx)
		case pick < 52:
			a := f64Nodes[rng.IntN(len(f64Nodes))]
			b := f64Nodes[rng.IntN(len(f64Nodes))]
			ops := []Op{OpF64Add, OpF64Sub, OpF64Mul, OpF64Div, OpF64Min2, OpF64Max2}
			nodes = append(nodes, Binary(ops[rng.IntN(len(ops))], a, b))
			f64Nodes = append(f64Nodes, idx)
		case pick < 58:
			a := i64Nodes[rng.IntN(len(i64Nodes))]
			nodes = append(nodes, Unary(OpI64ToF64, a))
			f64Nodes = append(f64Nodes, idx)
		case pick < 63:
			a := f64Nodes[rng.IntN(len(f64Nodes))]
			nodes = append(nodes, Unary(OpF64ToI64Trunc, a))
			i64Nodes = append(i64Nodes, idx)
		case pick < 72:
			a := i64Nodes[rng.IntN(len(i64Nodes))]
			if rng.IntN(2) == 0 {
				d := i64Corners[rng.IntN(len(i64Corners))]
				if d == 0 {
					d = 1
				}
				n := Unary(OpDivConst, a)
				if rng.IntN(2) == 0 {
					n.Op = OpModConst
				}
				n.Imm = d
				nodes = append(nodes, n)
			} else {
				b := i64Nodes[rng.IntN(len(i64Nodes))]
				ops := []Op{OpAdd, OpSub, OpMul, OpBitAnd, OpBitOr, OpBitXor, OpMin2, OpMax2}
				nodes = append(nodes, Binary(ops[rng.IntN(len(ops))], a, b))
			}
			i64Nodes = append(i64Nodes, idx)
		case pick < 84:
			a := f64Nodes[rng.IntN(len(f64Nodes))]
			b := f64Nodes[rng.IntN(len(f64Nodes))]
			ops := []Op{OpF64Eq, OpF64Ne, OpF64Lt, OpF64Le, OpF64Gt, OpF64Ge}
			nodes = append(nodes, Binary(ops[rng.IntN(len(ops))], a, b))
			boolNodes = append(boolNodes, idx)
		case pick < 88:
			a := f64Nodes[rng.IntN(len(f64Nodes))]
			b := f64Nodes[rng.IntN(len(f64Nodes))]
			c := f64Nodes[rng.IntN(len(f64Nodes))]
			nodes = append(nodes, Ternary(OpF64Between, a, b, c))
			boolNodes = append(boolNodes, idx)
		case pick < 92 && len(boolNodes) > 0:
			a := boolNodes[rng.IntN(len(boolNodes))]
			b := f64Nodes[rng.IntN(len(f64Nodes))]
			c := f64Nodes[rng.IntN(len(f64Nodes))]
			nodes = append(nodes, Ternary(OpF64Select, a, b, c))
			f64Nodes = append(f64Nodes, idx)
		case pick < 95:
			a := f64Nodes[rng.IntN(len(f64Nodes))]
			b := f64Nodes[rng.IntN(len(f64Nodes))]
			nodes = append(nodes, Binary(OpF64Coalesce, a, b))
			f64Nodes = append(f64Nodes, idx)
		case pick < 98:
			a := f64Nodes[rng.IntN(len(f64Nodes))]
			op := OpF64IsNull
			if rng.IntN(2) == 0 {
				op = OpF64IsNotNull
			}
			nodes = append(nodes, Unary(op, a))
			boolNodes = append(boolNodes, idx)
		default:
			if len(boolNodes) >= 2 {
				a := boolNodes[rng.IntN(len(boolNodes))]
				b := boolNodes[rng.IntN(len(boolNodes))]
				op := OpAnd
				switch rng.IntN(3) {
				case 1:
					op = OpOr
				case 2:
					nodes = append(nodes, Unary(OpNot, a))
					boolNodes = append(boolNodes, idx)
					continue
				}
				nodes = append(nodes, Binary(op, a, b))
				boolNodes = append(boolNodes, idx)
			} else {
				a := f64Nodes[rng.IntN(len(f64Nodes))]
				nodes = append(nodes, Unary(OpF64Neg, a))
				f64Nodes = append(f64Nodes, idx)
			}
		}
	}

	filter := -1
	if len(boolNodes) > 0 && rng.IntN(2) == 0 {
		filter = int(boolNodes[rng.IntN(len(boolNodes))])
	}
	switch rng.IntN(3) {
	case 0:
		val := int(f64Nodes[rng.IntN(len(f64Nodes))])
		return &Program{Nodes: nodes, NumCols: numCols, FilterNode: -1, ValueNode: val, GroupCol: -1, Sink: SinkProjectF64}
	case 1:
		val := int(i64Nodes[rng.IntN(len(i64Nodes))])
		return &Program{Nodes: nodes, NumCols: numCols, FilterNode: -1, ValueNode: val, GroupCol: -1, Sink: SinkProjectI64}
	default:
		if filter < 0 && len(boolNodes) > 0 {
			filter = int(boolNodes[rng.IntN(len(boolNodes))])
		}
		return &Program{Nodes: nodes, NumCols: numCols, FilterNode: filter, ValueNode: -1, GroupCol: -1, Sink: SinkCount}
	}
}

// TestOptSOTARandomF64MixedAndInt64DAGs proves bit-exact IEEE-754 and SQL 3VL
// parity of Optimize(P) vs EvalInterpreted(P) across 12,000+ randomized F64,
// mixed, and int64 DAGs (scaled under -race).
func TestOptSOTARandomF64MixedAndInt64DAGs(t *testing.T) {
	rng := rand.New(rand.NewPCG(20261229, 77777))
	corners := f64CornerValues()
	i64Corners := []int64{math.MinInt64, math.MinInt64 + 1, -100, -8, -1, 0, 1, 2, 7, 8, 100, math.MaxInt64 - 1, math.MaxInt64}
	const nRows = 65
	needWords := (nRows + 63) >> 6

	var f64Cols [MaxCols][]float64
	var i64Cols [MaxCols][]int64
	var nulls [MaxCols][]uint64
	for c := range 4 {
		f64Cols[c] = make([]float64, nRows)
		i64Cols[c] = make([]int64, nRows)
		nulls[c] = make([]uint64, needWords)
		for r := range nRows {
			if r < len(corners) {
				f64Cols[c][r] = corners[(r+c*7)%len(corners)]
			} else {
				f64Cols[c][r] = rng.NormFloat64() * 1000
			}
			if r < len(i64Corners) {
				i64Cols[c][r] = i64Corners[(r+c*3)%len(i64Corners)]
			} else {
				i64Cols[c][r] = rng.Int64N(200) - 100
			}
			if rng.IntN(6) == 0 {
				nulls[c][r>>6] |= uint64(1) << (uint(r) & 63)
			}
		}
	}

	outI64A, outI64B := make([]int64, nRows), make([]int64, nRows)
	outF64A, outF64B := make([]float64, nRows), make([]float64, nRows)
	outNullA, outNullB := make([]uint64, needWords), make([]uint64, needWords)

	iters := scaleRaceIters(12000)
	for iter := range iters {
		p := genRandomF64OrMixedProgram(rng)
		if _, err := VerifyIR(p); err != nil {
			t.Fatalf("iter %d VerifyIR(orig): %v", iter, err)
		}
		opt, err := Optimize(p)
		if err != nil {
			t.Fatalf("iter %d Optimize: %v", iter, err)
		}
		if _, err := VerifyIR(opt); err != nil {
			t.Fatalf("iter %d VerifyIR(opt): %v\norig=%+v\nopt=%+v", iter, err, p.Nodes, opt.Nodes)
		}
		withNulls := iter%2 == 0
		inA := EvalInput{RowCount: nRows, Cols: i64Cols, F64Cols: f64Cols, OutI64: outI64A, OutF64: outF64A, OutNulls: outNullA}
		inB := EvalInput{RowCount: nRows, Cols: i64Cols, F64Cols: f64Cols, OutI64: outI64B, OutF64: outF64B, OutNulls: outNullB}
		if withNulls {
			inA.ColNulls = nulls
			inB.ColNulls = nulls
		}
		var rA, rB EvalResult
		if err := EvalInterpreted(p, &inA, &rA); err != nil {
			t.Fatalf("iter %d interp(orig): %v", iter, err)
		}
		if err := EvalInterpreted(opt, &inB, &rB); err != nil {
			t.Fatalf("iter %d interp(opt): %v", iter, err)
		}
		if rA != rB {
			t.Fatalf("iter %d result mismatch nulls=%v sink=%v got=%+v want=%+v\norig=%+v\nopt=%+v",
				iter, withNulls, p.Sink, rB, rA, p.Nodes, opt.Nodes)
		}
		switch p.Sink {
		case SinkProjectF64:
			for r := range nRows {
				wN := (outNullA[r>>6] & (uint64(1) << (uint(r) & 63))) != 0
				gN := (outNullB[r>>6] & (uint64(1) << (uint(r) & 63))) != 0
				if wN != gN || (!wN && !f64BitsEqual(outF64A[r], outF64B[r])) {
					t.Fatalf("iter %d row %d F64 mismatch nulls=%v got=(%v/%#x,%v) want=(%v/%#x,%v)\norig=%+v\nopt=%+v",
						iter, r, withNulls, outF64B[r], math.Float64bits(outF64B[r]), gN,
						outF64A[r], math.Float64bits(outF64A[r]), wN, p.Nodes, opt.Nodes)
				}
			}
		case SinkProjectI64:
			for r := range nRows {
				wN := (outNullA[r>>6] & (uint64(1) << (uint(r) & 63))) != 0
				gN := (outNullB[r>>6] & (uint64(1) << (uint(r) & 63))) != 0
				if wN != gN || (!wN && outI64A[r] != outI64B[r]) {
					t.Fatalf("iter %d row %d I64 mismatch nulls=%v got=(%d,%v) want=(%d,%v)\norig=%+v\nopt=%+v",
						iter, r, withNulls, outI64B[r], gN, outI64A[r], wN, p.Nodes, opt.Nodes)
				}
			}
		}
	}
	t.Logf("%d random F64/mixed/int64 DAGs passed bit-exact optimizer parity", iters)
}

func TestOptSOTAF64EdgeIdentities(t *testing.T) {
	corners := f64CornerValues()
	checkBitExact := func(name string, p *Program, check func(opt *Program)) {
		t.Helper()
		opt, err := Optimize(p)
		if err != nil {
			t.Fatalf("%s Optimize: %v", name, err)
		}
		if _, err := VerifyIR(opt); err != nil {
			t.Fatalf("%s VerifyIR(opt): %v", name, err)
		}
		if check != nil {
			check(opt)
		}
		inA := EvalInput{RowCount: len(corners), F64Cols: [MaxCols][]float64{0: corners}, OutF64: make([]float64, len(corners)), OutNulls: make([]uint64, 1)}
		inB := EvalInput{RowCount: len(corners), F64Cols: [MaxCols][]float64{0: corners}, OutF64: make([]float64, len(corners)), OutNulls: make([]uint64, 1)}
		var rA, rB EvalResult
		if err := EvalInterpreted(p, &inA, &rA); err != nil {
			t.Fatalf("%s interp(orig): %v", name, err)
		}
		if err := EvalInterpreted(opt, &inB, &rB); err != nil {
			t.Fatalf("%s interp(opt): %v", name, err)
		}
		for i := range corners {
			if p.Sink == SinkProjectF64 && !f64BitsEqual(inA.OutF64[i], inB.OutF64[i]) {
				t.Fatalf("%s x=%v (%#x): got %v (%#x) want %v (%#x)", name, corners[i], math.Float64bits(corners[i]),
					inB.OutF64[i], math.Float64bits(inB.OutF64[i]), inA.OutF64[i], math.Float64bits(inA.OutF64[i]))
			}
		}
		if rA != rB {
			t.Fatalf("%s result mismatch got=%+v want=%+v", name, rB, rA)
		}
	}

	// Safe exact identities that MUST optimize.
	checkBitExact("mul_1", &Program{NumCols: 1, Nodes: []Node{F64ColRef(0), F64Const(1.0), Binary(OpF64Mul, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkProjectF64}, func(opt *Program) {
		if len(opt.Nodes) != 1 || opt.Nodes[0].Op != OpF64ColRef {
			t.Fatalf("expected x * 1.0 -> x, got %+v", opt.Nodes)
		}
	})
	checkBitExact("div_1", &Program{NumCols: 1, Nodes: []Node{F64ColRef(0), F64Const(1.0), Binary(OpF64Div, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkProjectF64}, func(opt *Program) {
		if len(opt.Nodes) != 1 || opt.Nodes[0].Op != OpF64ColRef {
			t.Fatalf("expected x / 1.0 -> x, got %+v", opt.Nodes)
		}
	})
	checkBitExact("neg_neg", &Program{NumCols: 1, Nodes: []Node{F64ColRef(0), Unary(OpF64Neg, 0), Unary(OpF64Neg, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkProjectF64}, func(opt *Program) {
		if len(opt.Nodes) != 1 || opt.Nodes[0].Op != OpF64ColRef {
			t.Fatalf("expected --x -> x, got %+v", opt.Nodes)
		}
	})
	checkBitExact("div_pow2_pos", &Program{NumCols: 1, Nodes: []Node{F64ColRef(0), F64Const(8.0), Binary(OpF64Div, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkProjectF64}, func(opt *Program) {
		if len(opt.Nodes) != 3 || opt.Nodes[2].Op != OpF64Mul || math.Float64frombits(uint64(opt.Nodes[1].Imm)) != 0.125 {
			t.Fatalf("expected x / 8.0 -> x * 0.125, got %+v", opt.Nodes)
		}
	})
	checkBitExact("div_pow2_neg", &Program{NumCols: 1, Nodes: []Node{F64ColRef(0), F64Const(-4.0), Binary(OpF64Div, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkProjectF64}, func(opt *Program) {
		if len(opt.Nodes) != 3 || opt.Nodes[2].Op != OpF64Mul || math.Float64frombits(uint64(opt.Nodes[1].Imm)) != -0.25 {
			t.Fatalf("expected x / -4.0 -> x * -0.25, got %+v", opt.Nodes)
		}
	})
	checkBitExact("div_pow2_max_normal", &Program{NumCols: 1, Nodes: []Node{F64ColRef(0), F64Const(math.Ldexp(1, 1022)), Binary(OpF64Div, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkProjectF64}, func(opt *Program) {
		if opt.Nodes[2].Op != OpF64Mul {
			t.Fatalf("expected x / 2^1022 -> x * 2^-1022, got %+v", opt.Nodes)
		}
	})

	// Unsafe identities that MUST NOT fold.
	checkBitExact("no_mul_0", &Program{NumCols: 1, Nodes: []Node{F64ColRef(0), F64Const(0.0), Binary(OpF64Mul, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkProjectF64}, func(opt *Program) {
		if len(opt.Nodes) != 3 || opt.Nodes[2].Op != OpF64Mul {
			t.Fatalf("UNSOUND: folded x * 0.0: %+v", opt.Nodes)
		}
	})
	checkBitExact("no_add_0", &Program{NumCols: 1, Nodes: []Node{F64ColRef(0), F64Const(0.0), Binary(OpF64Add, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkProjectF64}, func(opt *Program) {
		if len(opt.Nodes) != 3 || opt.Nodes[2].Op != OpF64Add {
			t.Fatalf("UNSOUND: folded x + 0.0: %+v", opt.Nodes)
		}
	})
	checkBitExact("no_sub_self", &Program{NumCols: 1, Nodes: []Node{F64ColRef(0), Binary(OpF64Sub, 0, 0)}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkProjectF64}, func(opt *Program) {
		if len(opt.Nodes) != 2 || opt.Nodes[1].Op != OpF64Sub {
			t.Fatalf("UNSOUND: folded x - x: %+v", opt.Nodes)
		}
	})
	checkBitExact("no_div_non_pow2", &Program{NumCols: 1, Nodes: []Node{F64ColRef(0), F64Const(3.0), Binary(OpF64Div, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkProjectF64}, func(opt *Program) {
		if opt.Nodes[2].Op != OpF64Div {
			t.Fatalf("UNSOUND: strength-reduced x / 3.0: %+v", opt.Nodes)
		}
	})
	checkBitExact("no_div_2_1023", &Program{NumCols: 1, Nodes: []Node{F64ColRef(0), F64Const(math.Ldexp(1, 1023)), Binary(OpF64Div, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkProjectF64}, func(opt *Program) {
		if opt.Nodes[2].Op != OpF64Div {
			t.Fatalf("UNSOUND: strength-reduced x / 2^1023 (subnormal reciprocal): %+v", opt.Nodes)
		}
	})
	checkBitExact("no_div_subnormal", &Program{NumCols: 1, Nodes: []Node{F64ColRef(0), F64Const(math.SmallestNonzeroFloat64), Binary(OpF64Div, 0, 1)}, FilterNode: -1, ValueNode: 2, GroupCol: -1, Sink: SinkProjectF64}, func(opt *Program) {
		if opt.Nodes[2].Op != OpF64Div {
			t.Fatalf("UNSOUND: strength-reduced x / subnormal: %+v", opt.Nodes)
		}
	})
	checkBitExact("no_invert_f64_lt", &Program{NumCols: 1, Nodes: []Node{F64ColRef(0), F64Const(0.0), Binary(OpF64Lt, 0, 1), Unary(OpNot, 2)}, FilterNode: 3, ValueNode: -1, GroupCol: -1, Sink: SinkCount}, func(opt *Program) {
		for _, n := range opt.Nodes {
			if n.Op == OpF64Ge {
				t.Fatalf("UNSOUND: inverted NOT(x < 0.0) to x >= 0.0 (breaks NaN!): %+v", opt.Nodes)
			}
		}
	})
}

func TestOptSOTAInt64Algebraic(t *testing.T) {
	// x / 1 -> x
	div1 := Unary(OpDivConst, 0)
	div1.Imm = 1
	pDiv1 := &Program{NumCols: 1, Nodes: []Node{ColRef(0), div1}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkProjectI64}
	optDiv1, err := Optimize(pDiv1)
	if err != nil || len(optDiv1.Nodes) != 1 || optDiv1.Nodes[0].Op != OpColRef {
		t.Fatalf("expected x / 1 -> x, got err=%v nodes=%+v", err, optDiv1.Nodes)
	}

	// MinInt64 / -1 -> MinInt64 (const folding matching interp.go/magicdiv.go)
	divNeg1 := Unary(OpDivConst, 0)
	divNeg1.Imm = -1
	pMinDiv := &Program{NumCols: 1, Nodes: []Node{ConstI64(math.MinInt64), divNeg1}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkProjectI64}
	optMinDiv, err := Optimize(pMinDiv)
	if err != nil || len(optMinDiv.Nodes) != 1 || optMinDiv.Nodes[0].Imm != math.MinInt64 {
		t.Fatalf("expected MinInt64 / -1 -> MinInt64, got err=%v nodes=%+v", err, optMinDiv.Nodes)
	}

	// x % 1 and x % -1 preserve NULLs when nullable, fold to 0 when non-null.
	for _, d := range []int64{1, -1} {
		modD := Unary(OpModConst, 0)
		modD.Imm = d
		pMod := &Program{NumCols: 1, Nodes: []Node{ColRef(0), modD}, FilterNode: -1, ValueNode: 1, GroupCol: -1, Sink: SinkProjectI64}
		optNullable, err := Optimize(pMod)
		if err != nil {
			t.Fatal(err)
		}
		if len(optNullable.Nodes) == 1 && optNullable.Nodes[0].Op == OpConstI64 {
			t.Fatalf("UNSOUND: nullable x %% %d folded to constant 0!", d)
		}
		vpMod, _ := VerifyIR(pMod)
		peNonNull, _ := vpMod.PartialEval([]ColRange{{Min: -100, Max: 100, HasNulls: false}})
		if len(peNonNull.Nodes) != 1 || peNonNull.Nodes[0].Op != OpConstI64 || peNonNull.Nodes[0].Imm != 0 {
			t.Fatalf("expected non-null x %% %d -> 0, got %+v", d, peNonNull.Nodes)
		}
	}

	// Absorption (non-null): a && (a || b) -> a, a || (a && b) -> a.
	pAbsAnd := &Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(0), ConstI64(10), Binary(OpGt, 0, 1), // 2: a
			ColRef(1), ConstI64(20), Binary(OpLt, 3, 4), // 5: b
			Binary(OpOr, 2, 5),  // 6: a || b
			Binary(OpAnd, 2, 6), // 7: a && (a || b)
		},
		FilterNode: 7, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
	}
	vpAbsAnd, _ := VerifyIR(pAbsAnd)
	peAbsAnd, _ := vpAbsAnd.PartialEval([]ColRange{{Min: 0, Max: 100, HasNulls: false}, {Min: 0, Max: 100, HasNulls: false}})
	if len(peAbsAnd.Nodes) != 3 {
		t.Fatalf("expected a && (a || b) to absorb to 3 nodes, got %d: %+v", len(peAbsAnd.Nodes), peAbsAnd.Nodes)
	}

	pAbsOr := &Program{
		NumCols: 2,
		Nodes: []Node{
			ColRef(0), ConstI64(10), Binary(OpGt, 0, 1), // 2: a
			ColRef(1), ConstI64(20), Binary(OpLt, 3, 4), // 5: b
			Binary(OpAnd, 2, 5), // 6: a && b
			Binary(OpOr, 2, 6),  // 7: a || (a && b)
		},
		FilterNode: 7, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
	}
	vpAbsOr, _ := VerifyIR(pAbsOr)
	peAbsOr, _ := vpAbsOr.PartialEval([]ColRange{{Min: 0, Max: 100, HasNulls: false}, {Min: 0, Max: 100, HasNulls: false}})
	if len(peAbsOr.Nodes) != 3 {
		t.Fatalf("expected a || (a && b) to absorb to 3 nodes, got %d: %+v", len(peAbsOr.Nodes), peAbsOr.Nodes)
	}

	// De Morgan canonicalization: (!p) && (!q) -> !(p || q) strictly reduces OpNot count.
	pDM := &Program{
		NumCols: 2,
		Nodes: []Node{
			F64ColRef(0), F64Const(1.0), Binary(OpF64Lt, 0, 1), // 2: p (F64 so NOT is not inverted)
			F64ColRef(1), F64Const(2.0), Binary(OpF64Lt, 3, 4), // 5: q
			Unary(OpNot, 2),     // 6: !p
			Unary(OpNot, 5),     // 7: !q
			Binary(OpAnd, 6, 7), // 8: !p && !q -> !(p || q)
		},
		FilterNode: 8, ValueNode: -1, GroupCol: -1, Sink: SinkCount,
	}
	optDM, err := Optimize(pDM)
	if err != nil {
		t.Fatal(err)
	}
	notCnt := 0
	for _, n := range optDM.Nodes {
		if n.Op == OpNot {
			notCnt++
		}
	}
	if notCnt != 1 || len(optDM.Nodes) >= len(pDM.Nodes) {
		t.Fatalf("expected De Morgan to fold 2 OpNots into 1, got notCnt=%d nodes=%+v", notCnt, optDM.Nodes)
	}
}

// TestOptSOTATpCHQ1CSEAndDCE proves CSE & DCE across SinkMultiAgg,
// SinkHashGroupMultiAgg (1-col and 2-col), and SinkGroupMultiAgg.
func TestOptSOTATpCHQ1CSEAndDCE(t *testing.T) {
	// TPC-H Q1 style: cols 0=returnflag, 1=linestatus, 2=price, 3=discount, 4=tax.
	buildNodes := func() []Node {
		return []Node{
			F64ColRef(2),           // 0: price
			F64ColRef(3),           // 1: discount
			F64Const(1.0),          // 2: 1.0
			Binary(OpF64Sub, 2, 1), // 3: 1.0 - discount
			Binary(OpF64Mul, 0, 3), // 4: price * (1.0 - discount)   [sum_disc_price]

			// Duplicate subtree with commuted operands + duplicate F64ColRef/F64Const!
			F64ColRef(2),            // 5: price (dup)
			F64ColRef(3),            // 6: discount (dup)
			F64Const(1.0),           // 7: 1.0 (dup)
			Binary(OpF64Sub, 7, 6),  // 8: 1.0 - discount (dup)
			Binary(OpF64Mul, 8, 5),  // 9: (1.0 - discount) * price (commuted dup!)
			F64ColRef(4),            // 10: tax
			Binary(OpF64Add, 2, 10), // 11: 1.0 + tax
			Binary(OpF64Mul, 9, 11), // 12: disc_price * (1.0 + tax)  [sum_charge]

			// Dead unreachable nodes (must be eliminated by DCE).
			F64Const(999.0),         // 13: dead
			Binary(OpF64Add, 0, 13), // 14: dead
		}
	}
	aggs := []AggSpec{
		{Op: AggCount, ValueNode: -1},
		{Op: AggSumF64, ValueNode: 0},
		{Op: AggSumF64, ValueNode: 4},
		{Op: AggSumF64, ValueNode: 12},
		{Op: AggMinF64, ValueNode: 4},
		{Op: AggMaxF64, ValueNode: 12},
	}

	g0 := []int64{0, 1, 0, 2, 1, 0, 2, 1}
	g1 := []int64{0, 1, 0, 0, 1, 1, 0, 1}
	price := []float64{10.5, 20.0, 15.25, 100.0, 7.5, -0.0, 50.0, 12.0}
	disc := []float64{0.05, 0.1, 0.0, 0.25, 0.02, 0.0, 0.5, 0.1}
	tax := []float64{0.08, 0.05, 0.07, 0.0, 0.04, 0.02, 0.1, 0.06}

	sinks := []struct {
		name string
		sink SinkKind
		col2 bool
	}{
		{"MultiAgg", SinkMultiAgg, false},
		{"HashGroupMultiAgg_1col", SinkHashGroupMultiAgg, false},
		{"HashGroupMultiAgg_2col", SinkHashGroupMultiAgg, true},
		{"GroupMultiAgg", SinkGroupMultiAgg, false},
	}

	for _, sc := range sinks {
		t.Run(sc.name, func(t *testing.T) {
			p := &Program{
				Nodes:      buildNodes(),
				NumCols:    5,
				FilterNode: -1,
				ValueNode:  -1,
				GroupCol:   -1,
				Sink:       sc.sink,
				Aggs:       append([]AggSpec(nil), aggs...),
			}
			if sc.sink != SinkMultiAgg {
				p.GroupCol = 0
				p.MaxGroups = 4
			}
			if sc.col2 {
				p.GroupCol2 = 1
				p.HasGroupCol2 = true
			}
			opt, err := Optimize(p)
			if err != nil {
				t.Fatalf("Optimize: %v", err)
			}
			if _, err := VerifyIR(opt); err != nil {
				t.Fatalf("VerifyIR(opt): %v", err)
			}
			// 15 original nodes -> 8 fused live nodes:
			// price, discount, 1.0, 1.0-discount, disc_price, tax, 1.0+tax, charge.
			if len(opt.Nodes) != 8 {
				t.Fatalf("expected 15 -> 8 nodes after Q1 CSE+DCE, got %d: %+v", len(opt.Nodes), opt.Nodes)
			}
			if opt.GroupCol != p.GroupCol || opt.GroupCol2 != p.GroupCol2 || opt.HasGroupCol2 != p.HasGroupCol2 || opt.MaxGroups != p.MaxGroups {
				t.Fatalf("metadata not preserved: got=%+v want=%+v", opt, p)
			}

			makeIn := func() EvalInput {
				const hCap = 16
				in := EvalInput{
					RowCount: len(g0),
					Cols:     [MaxCols][]int64{0: g0, 1: g1},
					F64Cols:  [MaxCols][]float64{2: price, 3: disc, 4: tax},
				}
				if sc.sink == SinkHashGroupMultiAgg {
					in.HashKeys = make([]int64, hCap)
					in.HashKeys2 = make([]int64, hCap)
					in.HashCounts = make([]uint64, hCap)
					in.HashTouched = make([]uint32, hCap)
					for ai := range aggs {
						in.HashAggVals[ai] = make([]int64, hCap)
						in.HashAggCounts[ai] = make([]uint64, hCap)
					}
				} else if sc.sink == SinkGroupMultiAgg {
					for ai := range aggs {
						in.HashAggVals[ai] = make([]int64, 4)
						in.HashAggCounts[ai] = make([]uint64, 4)
					}
				}
				return in
			}
			inA, inB := makeIn(), makeIn()
			var rA, rB EvalResult
			if err := EvalInterpreted(p, &inA, &rA); err != nil {
				t.Fatal(err)
			}
			if err := EvalInterpreted(opt, &inB, &rB); err != nil {
				t.Fatal(err)
			}
			if rA.Count != rB.Count || rA.HashGroups != rB.HashGroups {
				t.Fatalf("result header mismatch got=%+v want=%+v", rB, rA)
			}
			for ai := range aggs {
				if sc.sink == SinkMultiAgg {
					a, b := rA.AggResults[ai], rB.AggResults[ai]
					if a.Count != b.Count || a.HasVal != b.HasVal || !f64BitsEqual(a.SumF64, b.SumF64) || !f64BitsEqual(a.MinF64, b.MinF64) || !f64BitsEqual(a.MaxF64, b.MaxF64) {
						t.Fatalf("agg[%d] mismatch got=%+v want=%+v", ai, b, a)
					}
				} else {
					for sl := range inA.HashAggCounts[ai] {
						if inA.HashAggCounts[ai][sl] != inB.HashAggCounts[ai][sl] || inA.HashAggVals[ai][sl] != inB.HashAggVals[ai][sl] {
							t.Fatalf("agg[%d] slot %d mismatch got=(%d,%d) want=(%d,%d)",
								ai, sl, inB.HashAggVals[ai][sl], inB.HashAggCounts[ai][sl], inA.HashAggVals[ai][sl], inA.HashAggCounts[ai][sl])
						}
					}
				}
			}
		})
	}
}

func TestOptSOTAF64ZoneMapZeroFalseSkips(t *testing.T) {
	rng := rand.New(rand.NewPCG(20261229, 99999))
	vals := f64CornerValues()
	cmpOps := []Op{OpF64Eq, OpF64Ne, OpF64Lt, OpF64Le, OpF64Gt, OpF64Ge}

	for iter := range scaleRaceIters(5000) {
		lo := vals[rng.IntN(len(vals))]
		hi := vals[rng.IntN(len(vals))]
		if math.IsNaN(lo) || math.IsNaN(hi) || lo > hi {
			lo, hi = -10.0, 10.0
		}
		hasNaN := rng.IntN(2) == 0
		hasNulls := rng.IntN(2) == 0
		hasF64 := rng.IntN(8) != 0
		k := vals[rng.IntN(len(vals))]
		op := cmpOps[rng.IntN(len(cmpOps))]

		p := &Program{
			NumCols:    1,
			Nodes:      []Node{F64ColRef(0), F64Const(k), Binary(op, 0, 1)},
			FilterNode: 2,
			ValueNode:  -1,
			GroupCol:   -1,
			Sink:       SinkCount,
		}
		vp, err := VerifyIR(p)
		if err != nil {
			t.Fatal(err)
		}
		cr := ColRange{HasNulls: hasNulls, HasF64: hasF64, MinF64: lo, MaxF64: hi, HasNaN: hasNaN}
		peP, status := vp.PartialEval([]ColRange{cr})
		if _, err := VerifyIR(peP); err != nil {
			t.Fatalf("iter %d VerifyIR(pe): %v", iter, err)
		}

		// Build concrete sample consistent with cr.
		var rows []float64
		for _, v := range vals {
			if !hasF64 || (math.IsNaN(v) && hasNaN) || (!math.IsNaN(v) && v >= lo && v <= hi) {
				rows = append(rows, v)
			}
		}
		if hasNaN {
			rows = append(rows, math.NaN())
		}
		var rowNulls []uint64
		if hasNulls {
			rows = append(rows, lo)
			rowNulls = make([]uint64, (len(rows)+63)>>6)
			rowNulls[(len(rows)-1)>>6] |= uint64(1) << (uint(len(rows)-1) & 63)
		}
		if len(rows) == 0 {
			continue
		}
		in := EvalInput{RowCount: len(rows), F64Cols: [MaxCols][]float64{0: rows}, ColNulls: [MaxCols][]uint64{0: rowNulls}}
		var res EvalResult
		if err := EvalInterpreted(p, &in, &res); err != nil {
			t.Fatal(err)
		}
		if status == BlockSkip && res.Count != 0 {
			t.Fatalf("FALSE F64 BlockSkip iter %d: op=%s k=%v cr=%+v matched=%d/%d", iter, opMeta[op].Name, k, cr, res.Count, len(rows))
		}
		if status == BlockAllMatch && res.Count != uint64(len(rows)) {
			t.Fatalf("FALSE F64 BlockAllMatch iter %d: op=%s k=%v cr=%+v matched=%d/%d", iter, opMeta[op].Name, k, cr, res.Count, len(rows))
		}
	}

	// Ensure singleton [0.0, 0.0] does NOT fold away -0.0 sign bit.
	pZero := &Program{NumCols: 1, Nodes: []Node{F64ColRef(0)}, FilterNode: -1, ValueNode: 0, GroupCol: -1, Sink: SinkProjectF64}
	vpZero, _ := VerifyIR(pZero)
	peZero, _ := vpZero.PartialEval([]ColRange{{HasF64: true, MinF64: 0.0, MaxF64: 0.0, HasNaN: false, HasNulls: false}})
	if len(peZero.Nodes) != 1 || peZero.Nodes[0].Op != OpF64ColRef {
		t.Fatalf("UNSOUND: folded [0.0, 0.0] singleton F64ColRef (loses -0.0 sign bit!): %+v", peZero.Nodes)
	}
}
