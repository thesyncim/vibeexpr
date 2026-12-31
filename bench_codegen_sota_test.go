package exprjit

import (
	"fmt"
	"math"
	"testing"
)

var (
	benchCSinkI64 int64
	benchCSinkU64 uint64
	benchCSinkF64 float64
	benchCSinkInt int
)

func makeBenchCols(rows int) (cols [4][]int64, f64 [4][]float64, outIdx []uint32, outI64 []int64, outF64 []float64) {
	for c := range 4 {
		cols[c] = make([]int64, rows)
		f64[c] = make([]float64, rows)
	}
	x := uint64(0x9e3779b97f4a7c15)
	for r := range rows {
		x = HashMix64(x + 1)
		cols[0][r] = int64(x % 1000) // selectivity driver in [0, 999]
		x = HashMix64(x + 1)
		cols[1][r] = int64(x%500) + 1
		x = HashMix64(x + 1)
		cols[2][r] = int64(x%100) + 1
		x = HashMix64(x + 1)
		cols[3][r] = int64(x%10000) + 1

		f64[0][r] = float64(cols[0][r])
		f64[1][r] = float64(cols[1][r]) * 0.25
		f64[2][r] = float64(cols[2][r]) * 0.125
		f64[3][r] = float64(cols[3][r]) * 0.0625
	}
	outIdx = make([]uint32, rows)
	outI64 = make([]int64, rows)
	outF64 = make([]float64, rows)
	return
}

func BenchmarkCodegenSOTASelectiveSumI64(b *testing.B) {
	const rows = MorselRows
	cols, _, _, _, _ := makeBenchCols(rows)
	cache := NewCodeCache(0)
	defer cache.Close()

	for _, pct := range []int{1, 10, 50} {
		thresh := int64(pct * 10)
		// WHERE col0 < thresh; SUM(col1 * col2 + col3)
		p := &Program{
			NumCols: 4,
			Nodes: []Node{
				ColRef(0),
				ConstI64(thresh),
				Binary(OpLt, 0, 1),
				ColRef(1),
				ColRef(2),
				Binary(OpMul, 3, 4),
				ColRef(3),
				Binary(OpAdd, 5, 6),
			},
			FilterNode: 2,
			ValueNode:  7,
			Sink:       SinkSumI64,
		}
		cp, err := cache.Compile(p)
		if err != nil {
			b.Fatal(err)
		}
		in := EvalInput{RowCount: rows}
		for c := range 4 {
			in.Cols[c] = cols[c]
		}
		b.Run(fmt.Sprintf("sel%dpct", pct), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(rows * 32)
			var res EvalResult
			for range b.N {
				res = EvalResult{}
				if err := cp.Eval(&in, &res); err != nil {
					b.Fatal(err)
				}
			}
			benchCSinkI64 = res.Sum
		})
		cp.Release()
	}
}

func BenchmarkCodegenSOTAFilterIndices(b *testing.B) {
	const rows = MorselRows
	cols, f64, outIdx, _, _ := makeBenchCols(rows)
	cache := NewCodeCache(0)
	defer cache.Close()

	for _, pct := range []int{1, 10, 50, 90} {
		thresh := int64(pct * 10)
		pi := &Program{
			NumCols: 1,
			Nodes: []Node{
				ColRef(0),
				ConstI64(thresh),
				Binary(OpLt, 0, 1),
			},
			FilterNode: 2,
			ValueNode:  -1,
			Sink:       SinkFilterIndices,
		}
		cpi, err := cache.Compile(pi)
		if err != nil {
			b.Fatal(err)
		}
		in := EvalInput{RowCount: rows, OutIndices: outIdx}
		in.Cols[0] = cols[0]
		b.Run(fmt.Sprintf("i64_sel%dpct", pct), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(rows * 8)
			var res EvalResult
			for range b.N {
				res = EvalResult{}
				if err := cpi.Eval(&in, &res); err != nil {
					b.Fatal(err)
				}
			}
			benchCSinkU64 = res.Count
		})
		cpi.Release()

		pf := &Program{
			NumCols: 1,
			Nodes: []Node{
				F64ColRef(0),
				F64Const(float64(thresh)),
				Binary(OpF64Lt, 0, 1),
			},
			FilterNode: 2,
			ValueNode:  -1,
			Sink:       SinkFilterIndices,
		}
		cpf, err := cache.Compile(pf)
		if err != nil {
			b.Fatal(err)
		}
		inF := EvalInput{RowCount: rows, OutIndices: outIdx}
		inF.F64Cols[0] = f64[0]
		b.Run(fmt.Sprintf("f64_sel%dpct", pct), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(rows * 8)
			var res EvalResult
			for range b.N {
				res = EvalResult{}
				if err := cpf.Eval(&inF, &res); err != nil {
					b.Fatal(err)
				}
			}
			benchCSinkU64 = res.Count
		})
		cpf.Release()
	}
}

func BenchmarkCodegenSOTAMinMaxMulDivBitset(b *testing.B) {
	const rows = MorselRows
	cols, _, _, _, _ := makeBenchCols(rows)
	cache := NewCodeCache(0)
	defer cache.Close()

	// WHERE (col0 IN {1,5,17,42,99}) ; MinMaxSumCount((col1 * col2) / 7)
	p := &Program{
		NumCols: 3,
		Nodes: []Node{
			ColRef(0),
			{Op: OpInBitset64, A: 0, B: -1, C: -1, Imm: 0, Mask: (1 << 1) | (1 << 5) | (1 << 17) | (1 << 42)},
			ColRef(1),
			ColRef(2),
			Binary(OpMul, 2, 3),
			{Op: OpDivConst, A: 4, B: -1, C: -1, Imm: 7},
		},
		FilterNode: 1,
		ValueNode:  5,
		Sink:       SinkMinMaxSumCount,
	}
	cp, err := cache.Compile(p)
	if err != nil {
		b.Fatal(err)
	}
	defer cp.Release()
	in := EvalInput{RowCount: rows}
	for c := range 3 {
		in.Cols[c] = cols[c]
	}
	b.ReportAllocs()
	b.SetBytes(rows * 24)
	var res EvalResult
	for range b.N {
		res = EvalResult{}
		if err := cp.Eval(&in, &res); err != nil {
			b.Fatal(err)
		}
	}
	benchCSinkI64 = res.Sum + res.Min + res.Max
}

func BenchmarkCodegenSOTAF64(b *testing.B) {
	const rows = MorselRows
	_, f64, _, _, outF64 := makeBenchCols(rows)
	cache := NewCodeCache(0)
	defer cache.Close()

	for _, mode := range []struct {
		name string
		m    FloatMode
	}{{"strict", FloatStrict}, {"fast", FloatFast}} {
		// SUM(col0 * col1 + col2)
		p := &Program{
			NumCols: 3,
			Nodes: []Node{
				F64ColRef(0),
				F64ColRef(1),
				Binary(OpF64Mul, 0, 1),
				F64ColRef(2),
				Binary(OpF64Add, 2, 3),
			},
			FilterNode: -1,
			ValueNode:  4,
			Sink:       SinkSumF64,
			FloatMode:  mode.m,
		}
		cp, err := cache.Compile(p)
		if err != nil {
			b.Fatal(err)
		}
		in := EvalInput{RowCount: rows}
		for c := range 3 {
			in.F64Cols[c] = f64[c]
		}
		b.Run("sum_fma_"+mode.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(rows * 24)
			var res EvalResult
			for range b.N {
				res = EvalResult{}
				if err := cp.Eval(&in, &res); err != nil {
					b.Fatal(err)
				}
			}
			benchCSinkF64 = res.SumF64
		})
		cp.Release()
	}

	// ProjectF64: out = col0 * col1 + col2
	pp := &Program{
		NumCols: 3,
		Nodes: []Node{
			F64ColRef(0),
			F64ColRef(1),
			Binary(OpF64Mul, 0, 1),
			F64ColRef(2),
			Binary(OpF64Add, 2, 3),
		},
		FilterNode: -1,
		ValueNode:  4,
		Sink:       SinkProjectF64,
		FloatMode:  FloatFast,
	}
	cpp, err := cache.Compile(pp)
	if err != nil {
		b.Fatal(err)
	}
	defer cpp.Release()
	inP := EvalInput{RowCount: rows, OutF64: outF64}
	for c := range 3 {
		inP.F64Cols[c] = f64[c]
	}
	b.Run("project_fma", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(rows * 32)
		var res EvalResult
		for range b.N {
			res = EvalResult{}
			if err := cpp.Eval(&inP, &res); err != nil {
				b.Fatal(err)
			}
		}
		benchCSinkF64 = outF64[rows-1]
	})
}

func BenchmarkCodegenSOTACompressed(b *testing.B) {
	const rows = MorselRows
	cache := NewCodeCache(0)
	defer cache.Close()

	for _, w := range []uint{4, 8, 16, 32} {
		mask := (uint64(1) << w) - 1
		vals := make([]uint64, rows)
		for r := range rows {
			vals[r] = uint64(r*37+11) & mask
		}
		packed := make([]byte, (rows*int(w)+7)>>3)
		for r, v := range vals {
			bitOff := r * int(w)
			byteOff := bitOff >> 3
			shift := uint(bitOff & 7)
			for i := 0; i < (int(w)+7)/8; i++ {
				if byteOff+i < len(packed) {
					packed[byteOff+i] |= byte((v << shift) >> uint(i*8))
				}
			}
		}
		thresh := int64(mask >> 1)
		p := &Program{
			NumCols: 1,
			Nodes: []Node{
				{Op: OpColRefBitPacked, Col: 0, A: -1, B: -1, C: -1, Mask: uint64(w)},
				ConstI64(thresh),
				Binary(OpLt, 0, 1),
			},
			FilterNode: 2,
			ValueNode:  0,
			Sink:       SinkSumI64,
		}
		cp, err := cache.Compile(p)
		if err != nil {
			b.Fatal(err)
		}
		in := EvalInput{RowCount: rows}
		in.CompressedCols[0] = packed
		b.Run(fmt.Sprintf("bitpacked_w%d_sum", w), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(packed)))
			var res EvalResult
			for range b.N {
				res = EvalResult{}
				if err := cp.Eval(&in, &res); err != nil {
					b.Fatal(err)
				}
			}
			benchCSinkI64 = res.Sum
		})
		cp.Release()
	}
}

func BenchmarkCodegenSOTAWireBinary(b *testing.B) {
	const rows = 4096
	cols, f64, _, _, _ := makeBenchCols(rows)
	specs := []WireColSpec{
		{Kind: WireColInt64, ColIdx: 0},
		{Kind: WireColInt64, ColIdx: 1},
		{Kind: WireColFloat64, ColIdx: 2},
		{Kind: WireColBool, ColIdx: 3},
	}
	cw, err := CompileWireBinary(specs)
	if err != nil {
		b.Fatal(err)
	}
	defer cw.Close()

	out := make([]byte, rows*64)
	sel := make([]uint32, rows/2)
	for i := range sel {
		sel[i] = uint32(i * 2)
	}
	nulls := make([]uint64, (rows+63)>>6)
	for r := 0; r < rows; r += 16 {
		nulls[r>>6] |= 1 << (uint(r) & 63)
	}

	inNoNull := WireBinaryInput{RowCount: rows, Out: out}
	inNoNull.Cols[0], inNoNull.Cols[1], inNoNull.F64Cols[2], inNoNull.Cols[3] = cols[0], cols[1], f64[2], cols[3]
	for i := range inNoNull.Cols[3] {
		inNoNull.Cols[3][i] = int64(i & 1)
	}
	b.Run("nonull_seq", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(rows * 36)
		var n int
		for range b.N {
			var err error
			n, err = cw.Emit(&inNoNull)
			if err != nil {
				b.Fatal(err)
			}
		}
		benchCSinkInt = n
	})

	inSel := inNoNull
	inSel.SelIndices = sel
	b.Run("nonull_sel", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(sel)) * 36)
		var n int
		for range b.N {
			var err error
			n, err = cw.Emit(&inSel)
			if err != nil {
				b.Fatal(err)
			}
		}
		benchCSinkInt = n
	})

	inNull := inNoNull
	inNull.ColNulls[1] = nulls
	b.Run("nullable_seq", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(rows * 36)
		var n int
		for range b.N {
			var err error
			n, err = cw.Emit(&inNull)
			if err != nil {
				b.Fatal(err)
			}
		}
		benchCSinkInt = n
	})
	_ = math.Float64bits(0)
}
