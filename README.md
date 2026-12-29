# vibeexpr

A statically verified ARM64 and AMD64 expression JIT compiler for Go, featuring strict W^X, SMT-verified optimizer & 3VL proofs, symbolic translation validation, differential execution checks, SIMD acceleration, and zero-allocation warm evaluation for supported workloads.

`module github.com/thesyncim/vibeexpr` exports root package **`exprjit`** — drop-in compatible with `import exprjit "github.com/thesyncim/vibeexpr"`. Zero CGO. Minimal dependencies: `golang.org/x/sys`, `github.com/cespare/xxhash/v2`, `github.com/thesyncim/vibekit` (`cpufeatures`), `github.com/thesyncim/vibemem` (off-heap scratch), and `github.com/thesyncim/vibejson` (zero-dep).

## Highlights

- **Multi-architecture native backends**: ARM64 (NEON 2×`int64`/2×`float64`, 16×`uint8`/8×`uint16`) and AMD64 (AVX2 4×`int64`/4×`float64`, 32×`uint8`/16×`uint16`, SysV and Windows x64), plus a 4×-unrolled pure-Go fallback for non-JIT targets and `-tags nojit`.
- **Exact SQL 3-valued logic (3VL) & explicit `FloatMode` contract**:
  - Three-valued `AND`/`OR`, `NULLIF`, `IS DISTINCT FROM`, and exact SQL 3VL `OpBetween` / `OpF64Between` semantics defined as `(x >= lo) AND (x <= hi)` (for example, `5 BETWEEN 10 AND NULL` evaluates to `FALSE`, and `NOT (5 BETWEEN 10 AND NULL)` evaluates to `TRUE`).
  - `FloatStrict` (default): exact sequential interpreter order with bit-for-bit IEEE-754 parity on non-NaN results and zero tolerance.
  - `FloatFast`: explicitly opts into SIMD lane reassociation for float64 sums.
  - `FloatReproducible`: enforces deterministic cross-architecture sequential reduction across ARM64, AMD64, and portable backends.
- **Strict W^X + static verification + SMT proofs + oracle self-check**:
  1. `VerifyIR` enforces DAG ordering, type soundness, bounds, and non-zero divisors.
  2. Architecture verifiers (`VerifyARM64*`, `VerifyAMD64*`) enforce opcode/register allowlists, CFG instruction-boundary targets, bounded backward branches, and pointer-provenance taint proofs before mapping pages RX.
  3. Z3 SMT-LIB2 proofs (`proofs/` via `bash proofs/verify.sh`) and independent straight-line symbolic translation validation (`tv_smt_test.go`) verify optimizer rewrites, 3VL semantics, and straight-line lowering.
  4. Compile-time differential oracle self-checks every newly compiled entry against unoptimized `EvalInterpreted` and fails closed to the interpreter on any mismatch.
  5. `import "unsafe"` is strictly confined to `exec_unix.go` and `exec_windows.go` (enforced by `TestUnsafeStrictlyIsolated`).
  - *Verification scope*: static instruction verification, SMT optimizer proofs, straight-line translation validation, and differential testing do **not** constitute a machine-checked end-to-end proof of the entire compiler or runtime (such as Rocq or Lean 4).
- **Zero allocations warm (supported workloads)**: `Eval` runs in `MorselRows` (16,384) chunks over caller-owned buffers with `0 B/op` and `0 allocs/op` for supported warm evaluation paths, and collision-safe `CodeCache` / `TieredExecutor` lookups confirm `Fingerprint()` hits via canonical `Program.Equal`.
- **Off-heap scratch & encoder pooling**: `github.com/thesyncim/vibemem` (off-heap Go jemalloc-style allocator) and `github.com/thesyncim/vibemem/memlife` (`memlife.NewPool`) power zero-GC off-heap scratch pooling (`DefaultOffHeapAllocator`, `OffHeapScratchPool`, `dsl.NewOffHeapScratchPool`) and `jsonb.Encoder` pooling.
- **Fused query pipelines**: compiles predicates/expressions directly into counts, sums, hash groups, Top-K float64, or PostgreSQL v3 DataRow (`'D'`) wire frames.
- **Zero-decompression packed-column SIMD**: evaluates uint8/uint16 FOR/dictionary predicates and sums directly over compressed bytes.
- **Zero-copy CRC32C IR wire framing**: `EncodeIRFrame`, `DecodeIRFrameInto`, and zero-alloc multi-aggregate `DecodeIRFrameAllInto` with caller-owned node and `AggSpec` buffers.
- **v0.5.0 Wave C kernels & `InstantJITExecutor`** (see [docs/v0.5.0-sota.md](docs/v0.5.0-sota.md)): zero-decompression FSST exact/prefix matching (`OpColRefFSSTEq`/`Prefix`), zero-alloc binary `jsonb` field extraction (`OpJSONBGetI64`/`F64`), O(runs) RLE aggregation with exact overflow proofs (`EvalRLEAgg`, up to 129× faster at 315 GB/s on M4 Max), vertical MSB-first early-exit `ByteSlice` filtering (ARM64 NEON at 4.89 GB/s), 2-pass off-heap `vibemem` `RadixParallelGroupAggExecutor` (4.6× vs single-table, 7.4× vs Go map at 1M rows / 524k groups, 0 allocs/op warm), and 3-tier `InstantJITExecutor` (87-stencil single-slab `StencilBank` `11.5 ns/op` / 2,209×, 512×2-way 1,024-slot `FastCompiler` `41.4 ns/op` / 565×, strict W^X `wxSlabPool`, `VerifyAgainstOracleFast` `3.57 µs/op` / 15.5×, `OptimizePooled` `0 B/op`, `0 B/op, 0 allocs/op` warm). SMT proof suite expanded to **21 files / 370 `unsat` checks**.

## Quickstart

### Raw IR (`exprjit`)

```go
package main

import (
	"fmt"

	exprjit "github.com/thesyncim/vibeexpr"
)

func main() {
	cache := exprjit.NewCodeCache(1 << 20)
	defer cache.Close()

	// Filter rows where col0 > 20 and sum col1.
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
		panic(err)
	}
	defer cp.Release()

	var in exprjit.EvalInput
	in.RowCount = 4
	in.Cols[0] = []int64{10, 25, 30, 5}
	in.Cols[1] = []int64{100, 200, 300, 400}

	var res exprjit.EvalResult
	if err := cp.Eval(&in, &res); err != nil {
		panic(err)
	}
	fmt.Printf("count=%d sum=%d\n", res.Count, res.Sum) // count=2 sum=500
}
```

### Typed DSL + `FloatMode` + Off-Heap `vibemem` Scratch Pool

```go
price := dsl.Float64("price")
plan, err := dsl.Where(price.Gt(dsl.Float64Const(0))).
	WithFloatMode(exprjit.FloatStrict). // default: bit-for-bit IEEE-754 parity
	Sum(price).
	Compile()
if err != nil {
	panic(err)
}
defer plan.Close()

// Zero-GC off-heap scratch pool backed by vibemem + memlife.NewPool.
pool := dsl.NewOffHeapScratchPool(exprjit.DefaultOffHeapAllocator(), 0)
sc, err := pool.Get()
if err != nil {
	panic(err)
}
defer pool.Put(sc)
```

See [docs/api.md](docs/api.md) and [docs/dsl.md](docs/dsl.md) for full cookbook examples (`DecodeIRFrameAllInto`, `OffHeapScratchPool`, `CompileInt128`, `CompileStrView16`, and `CompileBatch` W^X slabs).

## `FloatMode` Contract

| Mode | Reduction Order | IEEE-754 Parity | Use Case |
| --- | --- | --- | --- |
| `FloatStrict` *(default)* | Exact sequential interpreter order | Bit-for-bit parity on non-NaN results (zero tolerance) | Exact SQL/financial parity |
| `FloatFast` | SIMD lane reassociation for `float64` sums | Within floating-point reassociation | Maximum SIMD throughput |
| `FloatReproducible` | Deterministic cross-architecture sequential reduction | Identical across ARM64, AMD64, and portable backends | Cross-platform determinism |

## Verification Layers

| Layer | Artifact / Suite | What It Verifies |
| --- | --- | --- |
| IR Static Verification | `VerifyIR` (`verify.go`) | Strict DAG order, types, `MaxCols=32`/`MaxParams=16`/`MaxAggs=16` bounds, non-zero divisors |
| SMT Optimizer & 3VL Proofs | `proofs/` (`bash proofs/verify.sh`, Z3) | 21 SMT-LIB 2.6 files / 370 `unsat` checks for optimizer rewrites, Wave C primitives & exact SQL 3VL (`OpBetween`/`OpF64Between`) |
| Symbolic Translation Validation | `tv_smt_test.go` (`REQUIRE_Z3=1`) | Independent straight-line SMT validation: 22 ARM64 + 22 AMD64 = 44/44 `unsat` |
| Static ISA Verifiers | `VerifyARM64*`, `VerifyAMD64*` | Opcode/register allowlists, CFG instruction boundaries, bounded backward branches, pointer-provenance taint proof |
| Differential Oracle Self-Check | `selfcheck.go` | Compares every newly compiled entry against unoptimized `EvalInterpreted`; fails closed on mismatch |
| SQLite3 Cross-Check & Fuzz/Mutation | `formal_sota_test.go`, `formal_verify_test.go`, `FuzzDecodeIRFrame` | SQLite3 3VL cross-check, metamorphic & boundary tests, mutation soundness, adversarial attack matrix |

> *Scope:* These layers provide defense-in-depth static, SMT, and differential verification, **not** an end-to-end machine-checked compiler proof (such as Rocq or Lean 4).

## Architecture Summary

| Layer | Files | Purpose |
| --- | --- | --- |
| IR & Metadata | `ir.go`, `verify.go`, `opt*.go`, `magicdiv.go`, `conjunct_shortcircuit.go` | Declarative `opMeta`/`sinkMeta`, DAG verification, 3VL constant folding/CSE/DCE, zone-map partial eval |
| Differential Oracle | `interp.go`, `selfcheck.go` | Exact SQL 3VL reference interpreter & compile-time self-check |
| ARM64 Backend | `arm64_*.go`, `flush_arm64.go`, `call_arm64*.s` | Scalar, no-null, NEON, F64, hash-group, packed-column emitters & static verifier |
| AMD64 Backend | `amd64_*.go`, `flush_amd64.go`, `call_amd64*.s` | Scalar, no-null, AVX2, F64, hash-group, packed-column emitters & static verifier |
| W^X Runtime | `exec_native.go`, `exec_unix.go`, `exec_windows.go`, `exec_fallback*.go`, `memtrack.go` | LRU `CodeCache`, strict W^X page lifecycle, atomic memory stats, pure-Go fallback |
| Wire & Pipelines | `ir_wire.go`, `pipeline_compiler.go`, `pipeline_wire.go`, `packed.go`, `jsonb_tin_bridge.go` | CRC32C IR framing (`DecodeIRFrameAllInto`), fused pipelines, direct PGv3 DataRow emission, JSONB/BM25 builders |
| Runtime & Ergonomics (`v0.3.0`) | `null_scan.go`, `explain.go`, `tiered.go`, `builder.go`, `arm64_multiagg.go`, `amd64_multiagg.go`, `dsl/` | Runtime `OpParamI64`/`OpParamF64`, adaptive per-sub-block NULL dispatch, 16-shard singleflight CLOCK `CodeCache`, lock-free fast-slot `TieredExecutor`, `Explain()`, NEON `SinkMultiAgg`, `SinkHashGroupMinMaxSumCount` + `HashGroups`/`HashTouched`, 24-reg ARM64 NEON (`V0..V7,V16..V31`), NEON/AVX2 `MinMaxSumCount`/`FilterBitmask`/`FilterIndices`, stack `Builder`, typed `dsl` package |
| SOTA JIT & New Types (`v0.4.0`) | `arm64_{neon,neon_null,f64_neon,multiagg,hash,compressed_neon,starjoin_alp,topk,wire}.go`, `amd64_{avx2,avx2_null,f64,multiagg,hash,compressed_avx2,starjoin_alp,topk,wire}.go`, `adaptive_exec.go`, `topk_native.go`, `eddies_exec.go`, `offheap_columns.go`, `pipeline_wire_native.go`, `opt*.go`, `exec_avx512_simd.go`, `int128.go`, `strview16.go`, `offheap_scratch.go`, `proofs/`, `tv_smt_test.go`, `tv_simd_smt_test.go`, `formal_sota_test.go` | `MaxCols=32`/`MaxParams=16`/`MaxAggs=16`/`MaxProbeTables=4`/`MaxBlooms=4`, `FloatMode`, collision-safe `Program.Equal` cache, zero-decomp `OpColRefBitPacked`/`ZigZagW`/`FOR`/`ALP`, multi-table star-join `OpHashProbeSlot*` + blocked `OpBloomProbe` (0.069% FPR), `DynamicTopKExecutor` (**16.3×–18.7×** over 1M rows), `EddiesExecutor` (**9.81×** / 37.15 GB/s) + dict predicate rewriter, direct PGv3 `'D'` native wire framing + `WireColStrView16`, `AdaptiveExecutor`, off-heap `vibemem` + `memlife.NewPool` columns & hash table, `Int128`, `StringView16`, `CompileBatch` W^X slabs, **17-file 328-`unsat` SMT suite**, **60/60 SIMD/`Int128`/`StringView16` Z3 TV**, shared `vibekit/cpufeatures` |
| SQL Scalar Packages (`v0.2.0`) | `sqldecimal/`, `sqltext/`, `sqldatetime/`, `sqlregex/`, `sqlarray/`, `sqlval/`, `sqljson/` | Pure, zero-`unsafe`, zero-alloc SQL decimal, text, datetime, Pike-VM regex, array, cast/3VL, and JSON scalar kernels |
| Extracted Packages (`v0.3.0`) | `jsonb/`, `pginput/`, `sqlfunc/` | Pure, zero-`unsafe`, zero-CGO PostgreSQL 16 binary `jsonb`, textual input grammars/formatters, and SQL/PLpgSQL function compiler & VM |

See [docs/](docs/README.md) for full details:
- [docs/v0.4.0-sota.md](docs/v0.4.0-sota.md) — `v0.4.0` engine upgrades, `Int128`, `StringView16`, TPC-H Q1/Q6 benchmarks
- [docs/architecture.md](docs/architecture.md)
- [docs/api.md](docs/api.md)
- [docs/dsl.md](docs/dsl.md)
- [docs/sql-scalar-packages.md](docs/sql-scalar-packages.md)
- [docs/extracted-packages.md](docs/extracted-packages.md)
- [docs/testing.md](docs/testing.md)

## Benchmarks (Apple M4 Max, `darwin/arm64`, `GOMAXPROCS=2`, `v0.3.0`)

Measured with:
```sh
GOMAXPROCS=2 go test -run='^$' -bench='Benchmark(Matrix|ExprJIT65k|DSLVsRawVsHandwritten)' -benchtime=250ms -benchmem -count=1 . ./dsl
```

| Benchmark | Time | Comparison / Notes | Alloc |
| --- | ---: | ---: | ---: |
| `ExprJIT65k/Compound_Interpreted` | `3,913,365 ns/op` | 1.0× | `0 B/op`, `0 allocs/op` |
| `ExprJIT65k/Compound_HandCompiledGo` | `88,512 ns/op` | 44.2× | `0 B/op`, `0 allocs/op` |
| `ExprJIT65k/Compound_VerifiedJIT` | **`63,943 ns/op`** | **61.2×** vs interp, **1.38×** vs Go (was `127 µs`) | **`0 B/op`, `0 allocs/op`** |
| `ExprJIT65k/GroupSum_VerifiedJIT` | **`50,843 ns/op`** | **20.6×** vs interp (was `96.8 µs`) | **`0 B/op`, `0 allocs/op`** |
| `ExprJIT65k/FilterIdx_VerifiedJIT` | **`37,114 ns/op`** | **59.3×** vs interp, **2.0×** vs Go (was `60.7 µs`) | **`0 B/op`, `0 allocs/op`** |
| `ExprJIT65k/CompileAndVerify` | **`56,504 ns/op`** | was `86.0 µs` | `21,228 B/op`, `42 allocs/op` |
| `MatrixBatchSize/JIT/rows=256` | **`102.3 ns/op`** | **2.32×** vs Go (`237.2 ns`) | **`0 B/op`, `0 allocs/op`** |
| `MatrixBatchSize/JIT/rows=1024` | **`223.3 ns/op`** | **5.11×** vs Go (`1,142 ns`) | **`0 B/op`, `0 allocs/op`** |
| `MatrixBatchSize/JIT/rows=16384` | **`3,099 ns/op`** | **15.7×** vs Go (`48,768 ns`) | **`0 B/op`, `0 allocs/op`** |
| `MatrixBatchSize/JIT/rows=1048576` | **`212,301 ns/op`** | **20.3×** vs Go (`4.31 ms`, 4.94 Brows/s) | **`0 B/op`, `0 allocs/op`** |
| `MatrixNullDensity/0pct_allzero_bitmap` | **`12,153 ns/op`** | **32.4×** vs 50% nullable (`393 µs`) | **`0 B/op`, `0 allocs/op`** |
| `MatrixNullDensity/0pct_hint_mask` | **`11,623 ns/op`** | skips bitmap scan via `ColNoNullMask` | **`0 B/op`, `0 allocs/op`** |
| `MatrixNullDensity/0.1pct` | **`120,442 ns/op`** | 3.26× faster than full-morsel nullable | **`0 B/op`, `0 allocs/op`** |
| `MatrixSelectivity/FilterIndices/0pct` | **`28,411 ns/op`** | 65,536 rows, 2.31 Brows/s | **`0 B/op`, `0 allocs/op`** |
| `MatrixSelectivity/MinMaxSumCount/50pct` | **`64,307 ns/op`** | 65,536 rows, NEON 2-wide `CMGT+BSL` | **`0 B/op`, `0 allocs/op`** |
| `MatrixParamCache/ParamCompileOnce_64Values` | **`3,872 ns/op`** | **1** cache entry across 64 rotating params | **`0 B/op`, `0 allocs/op`** |
| `MatrixCacheConcurrent` | **`518.8 ns/op`** | 16-shard `RLock` warm hit | `128 B/op`, `1 allocs/op` |
| `MatrixMultiAgg/JIT_MultiAgg` | **`60,227 ns/op`** | **2.67×** vs Go (`160,555 ns/op`), 24-reg NEON | **`0 B/op`, `0 allocs/op`** |
| `DSLVsRawVsHandwritten/DSL_EvalInto` | **`19,583 ns/op`** | **16.5×** vs Go (`322.9 µs`), parity w/ raw (`20.5 µs`) | **`0 B/op`, `0 allocs/op`** |

## License

[MIT](LICENSE) — Copyright (c) 2026 Marcelo Pires.
