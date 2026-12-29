package dsl_test

import (
	"math/rand"
	"testing"

	exprjit "github.com/thesyncim/vibeexpr"
	"github.com/thesyncim/vibeexpr/dsl"
)

func BenchmarkDSLVsRawVsHandwritten(b *testing.B) {
	const n = 100_000
	rng := rand.New(rand.NewSource(42))
	ages := make([]int64, n)
	salaries := make([]int64, n)
	for i := range n {
		ages[i] = int64(rng.Intn(80))
		salaries[i] = int64(rng.Intn(200_000))
	}

	b.Run("DSL_EvalInto", func(b *testing.B) {
		eng := dsl.NewEngine(0)
		defer eng.Close()

		age := dsl.Int64("age")
		salary := dsl.Int64("salary")
		plan, err := dsl.Where(age.Gt(20)).Sum(salary).CompileWith(eng)
		if err != nil {
			b.Fatal(err)
		}
		defer plan.Close()

		ageSlot, _ := plan.ColumnSlot("age")
		salSlot, _ := plan.ColumnSlot("salary")
		batch := dsl.NewBatch(n).SetInt64(ageSlot, ages).SetInt64(salSlot, salaries)
		scratch := dsl.NewScratch(0)

		b.ResetTimer()
		b.ReportAllocs()
		var sink int64
		for range b.N {
			res, err := plan.EvalInto(scratch, batch)
			if err != nil {
				b.Fatal(err)
			}
			sink += res.SumI64
		}
		_ = sink
	})

	b.Run("Raw_exprjit", func(b *testing.B) {
		cache := exprjit.NewCodeCache(0)
		defer cache.Close()

		prog := &exprjit.Program{
			NumCols: 2,
			Nodes: []exprjit.Node{
				exprjit.ColRef(0),
				exprjit.ConstI64(20),
				exprjit.Binary(exprjit.OpGt, 0, 1),
				exprjit.ColRef(1),
			},
			FilterNode: 2,
			ValueNode:  3,
			Sink:       exprjit.SinkSumI64,
		}
		cp, err := cache.Compile(prog)
		if err != nil {
			b.Fatal(err)
		}
		defer cp.Release()

		var in exprjit.EvalInput
		in.RowCount = n
		in.Cols[0] = ages
		in.Cols[1] = salaries
		in.ColNoNullMask = 0x3
		var res exprjit.EvalResult

		b.ResetTimer()
		b.ReportAllocs()
		var sink int64
		for range b.N {
			res = exprjit.EvalResult{}
			if err := cp.Eval(&in, &res); err != nil {
				b.Fatal(err)
			}
			sink += res.Sum
		}
		_ = sink
	})

	b.Run("Handwritten_Go", func(b *testing.B) {
		b.ResetTimer()
		b.ReportAllocs()
		var sink int64
		for range b.N {
			var sum int64
			for i := range n {
				if ages[i] > 20 {
					sum += salaries[i]
				}
			}
			sink += sum
		}
		_ = sink
	})
}
