# Typed Go DSL (`github.com/thesyncim/vibeexpr/dsl`)

Package `dsl` is a thin, typed, declarative query builder layered over
`github.com/thesyncim/vibeexpr` (`exprjit`). All column names, parameter names,
and expression trees are resolved to fixed integer slots once at `Compile()`
time — there is **zero `unsafe`**, **zero `reflect`**, **zero maps**, **zero
string lookups**, and **zero heap allocations** during warm execution.

## Quickstart

```go
package main

import (
	"fmt"

	"github.com/thesyncim/vibeexpr/dsl"
)

func main() {
	age := dsl.Int64("age")
	salary := dsl.Int64("salary")
	minAge := dsl.ParamInt64("min_age")

	plan, err := dsl.Where(age.Gt(minAge)).Sum(salary).Compile()
	if err != nil {
		panic(err)
	}
	defer plan.Close()

	fmt.Println(plan.Explain())

	ages := []int64{17, 22, 31, 45}
	salaries := []int64{0, 80_000, 120_000, 150_000}

	res, err := plan.Eval(age.Bind(ages), salary.Bind(salaries), minAge.Bind(20))
	if err != nil {
		panic(err)
	}
	fmt.Printf("count=%d sum=%d\n", res.Count, res.SumI64)
}
```

## Zero-Allocation Warm Execution

Use `Plan.EvalInto`, `Plan.FilterInto`, `Plan.FilterBitmaskInto`,
`Plan.ProjectInt64Into`, or `Plan.ProjectFloat64Into` with a pre-bound `Batch`
and reusable `Scratch`:

```go
batch := dsl.NewBatch(len(ages))
ageSlot, _ := plan.ColumnSlot("age")
salSlot, _ := plan.ColumnSlot("salary")
paramSlot, _ := plan.ParamSlot("min_age")

batch.SetInt64(ageSlot, ages)
batch.SetInt64(salSlot, salaries)
batch.SetParamI64(paramSlot, 25)

scratch := dsl.NewScratch(0)
res, err := plan.EvalInto(scratch, batch) // 0 B/op, 0 allocs/op warm
```

## `FloatMode` & Off-Heap `vibemem` Scratch Pooling

Use `(*Query).WithFloatMode` to control `float64` sum reduction semantics
(`exprjit.FloatStrict` default for bit-for-bit IEEE-754 parity on non-NaN
results, `exprjit.FloatFast` to opt into SIMD lane reassociation, or
`exprjit.FloatReproducible` for deterministic cross-architecture sequential
reduction):

```go
price := dsl.Float64("price")
plan, err := dsl.Where(price.Gt(dsl.Float64Const(0))).
	WithFloatMode(exprjit.FloatFast).
	Sum(price).
	Compile()
if err != nil {
	panic(err)
}
defer plan.Close()
```

For zero-GC-scan scratch buffers backed by `github.com/thesyncim/vibemem` and
`github.com/thesyncim/vibemem/memlife` (`memlife.NewPool`), use
`dsl.NewOffHeapScratchPool`:

```go
pool := dsl.NewOffHeapScratchPool(exprjit.DefaultOffHeapAllocator(), 1024)
sc, err := pool.Get()
if err != nil {
	panic(err)
}
defer pool.Put(sc)

res, err := plan.EvalInto(sc, batch) // 0 B/op, 0 allocs/op warm
```

## Parameter Reuse & Diagnostics

- Changing `Param` values between calls reuses the **same** compiled native
  kernel (`engine.Cache().EntryCount() == 1`).
- `plan.Explain()` and `plan.Info()` report the selected backend, kernel kind,
  vector width, unroll factor, parameter count, NULL strategy, and any SIMD
  rejection reason.
- One compiled `Plan` is immutable and safe to share concurrently across
  goroutines (use one `Scratch` per goroutine).

## Benchmarks (Apple M4 Max, `darwin/arm64`, `GOMAXPROCS=2`)

| Benchmark | Time | Alloc |
| --- | ---: | ---: |
| `DSLVsRawVsHandwritten/DSL_EvalInto` | **`19,583 ns/op`** | `0 B/op`, `0 allocs/op` |
| `DSLVsRawVsHandwritten/Raw_exprjit` | `20,502 ns/op` | `0 B/op`, `0 allocs/op` |
| `DSLVsRawVsHandwritten/Handwritten_Go` | `322,912 ns/op` | `0 B/op`, `0 allocs/op` |
