# vibeexpr

Formally verified, strict W^X, zero-allocation expression JIT compiler for Go.

`module github.com/thesyncim/vibeexpr` exports root package **`exprjit`** — drop-in compatible with `import exprjit "github.com/thesyncim/vibeexpr"`. Zero CGO. Zero external runtime dependencies beyond `golang.org/x/sys`, `github.com/cespare/xxhash/v2`, and `github.com/thesyncim/vibekit`.

## Highlights

- **Multi-architecture native backends**: ARM64 (NEON 2×`int64`/2×`float64`, 16×`uint8`/8×`uint16`) and AMD64 (AVX2 4×`int64`/4×`float64`, 32×`uint8`/16×`uint16`, SysV and Windows x64), plus a 4×-unrolled pure-Go fallback for non-JIT targets and `-tags nojit`.
- **Exact SQL 3-valued logic (3VL)**: bit-for-bit parity with `EvalInterpreted` on NULLs, three-valued `AND`/`OR`, `NULLIF`, `IS DISTINCT FROM`, and IEEE-754 edge values (`NaN`, `-0.0`, `±Inf`, subnormals).
- **Strict W^X + static verification + oracle self-check**:
  1. `VerifyIR` enforces DAG ordering, type soundness, bounds, and non-zero divisors.
  2. Architecture verifiers (`VerifyARM64*`, `VerifyAMD64*`) enforce opcode/register allowlists, CFG instruction-boundary targets, bounded backward branches, and pointer-provenance taint proofs before mapping pages RX.
  3. Compile-time differential oracle self-checks every newly compiled entry against unoptimized `EvalInterpreted` and fails closed to the interpreter on any mismatch.
  4. `import "unsafe"` is strictly confined to `exec_unix.go` and `exec_windows.go` (enforced by `TestUnsafeStrictlyIsolated`).
- **Zero allocations warm**: `Eval` runs in `MorselRows` (16,384) chunks over caller-owned buffers with `0 B/op` and `0 allocs/op`.
- **Fused query pipelines**: compiles predicates/expressions directly into counts, sums, hash groups, Top-K float64, or PostgreSQL v3 DataRow (`'D'`) wire frames.
- **Zero-decompression packed-column SIMD**: evaluates uint8/uint16 FOR/dictionary predicates and sums directly over compressed bytes.
- **Zero-copy CRC32C IR wire framing**: `EncodeIRFrame` / `DecodeIRFrameInto` with caller-owned node buffers.

## Quickstart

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

## Architecture Summary

| Layer | Files | Purpose |
| --- | --- | --- |
| IR & Metadata | `ir.go`, `verify.go`, `opt*.go`, `magicdiv.go`, `conjunct_shortcircuit.go` | Declarative `opMeta`/`sinkMeta`, DAG verification, 3VL constant folding/CSE/DCE, zone-map partial eval |
| Differential Oracle | `interp.go`, `selfcheck.go` | Exact SQL 3VL reference interpreter & compile-time self-check |
| ARM64 Backend | `arm64_*.go`, `flush_arm64.go`, `call_arm64*.s` | Scalar, no-null, NEON, F64, hash-group, packed-column emitters & static verifier |
| AMD64 Backend | `amd64_*.go`, `flush_amd64.go`, `call_amd64*.s` | Scalar, no-null, AVX2, F64, hash-group, packed-column emitters & static verifier |
| W^X Runtime | `exec_native.go`, `exec_unix.go`, `exec_windows.go`, `exec_fallback*.go`, `memtrack.go` | LRU `CodeCache`, strict W^X page lifecycle, atomic memory stats, pure-Go fallback |
| Wire & Pipelines | `ir_wire.go`, `pipeline_compiler.go`, `pipeline_wire.go`, `packed.go`, `jsonb_tin_bridge.go` | CRC32C IR framing, fused pipelines, direct PGv3 DataRow emission, JSONB/BM25 builders |
| SQL Scalar Packages (`v0.2.0`) | `sqldecimal/`, `sqltext/`, `sqldatetime/`, `sqlregex/`, `sqlarray/`, `sqlval/`, `sqljson/` | Pure, zero-`unsafe`, zero-alloc SQL decimal, text, datetime, Pike-VM regex, array, cast/3VL, and JSON scalar kernels |

See [docs/](docs/README.md) for full details:
- [docs/architecture.md](docs/architecture.md)
- [docs/api.md](docs/api.md)
- [docs/sql-scalar-packages.md](docs/sql-scalar-packages.md)
- [docs/testing.md](docs/testing.md)

## Benchmarks (Apple M4 Max, `darwin/arm64`, `GOMAXPROCS=2`)

Measured with:
```sh
GOMAXPROCS=2 go test -run=^$ -bench='Benchmark(ExprJIT65k|Float64AndSemijoin|PackedDirect1MRows|PrefixAndHashGroup1M|IRWireEncodeDecode|PipelineCompiledVsRowCell)' -benchmem -count=1 .
```

| Benchmark | Time | Throughput / Speedup | Alloc |
| --- | ---: | ---: | ---: |
| `ExprJIT65k/Compound_Interpreted` | `4,102,504 ns/op` | 1.0× | `0 B/op`, `0 allocs/op` |
| `ExprJIT65k/Compound_HandCompiledGo` | `187,581 ns/op` | 21.9× | `0 B/op`, `0 allocs/op` |
| `ExprJIT65k/Compound_VerifiedJIT` | **`127,135 ns/op`** | **32.3×** | **`0 B/op`, `0 allocs/op`** |
| `ExprJIT65k/GroupSum_Interpreted` | `1,783,182 ns/op` | 1.0× | `0 B/op`, `0 allocs/op` |
| `ExprJIT65k/GroupSum_VerifiedJIT` | **`96,768 ns/op`** | **18.4×** | **`0 B/op`, `0 allocs/op`** |
| `ExprJIT65k/FilterIdx_Interpreted` | `2,907,492 ns/op` | 1.0× | `0 B/op`, `0 allocs/op` |
| `ExprJIT65k/FilterIdx_VerifiedJIT` | **`60,726 ns/op`** | **47.9×** | **`0 B/op`, `0 allocs/op`** |
| `ExprJIT65k/CompileAndVerify` | `85,956 ns/op` | — | `18,505 B/op`, `28 allocs/op` |
| `Float64AndSemijoin/f64_interp` | `525,166 ns/op` | 1.0× | `0 B/op`, `0 allocs/op` |
| `Float64AndSemijoin/f64_native_neon` | **`12,878 ns/op`** | **40.8×** | **`0 B/op`, `0 allocs/op`** |
| `Float64AndSemijoin/semijoin_f64_native` | **`70,207 ns/op`** | **4.8×** vs `338,275 ns/op` | **`0 B/op`, `0 allocs/op`** |
| `PackedDirect1MRows/u8_eq_count_native_neon` | **`35,585 ns/op`** | **28.10 Brows/s** | **`0 B/op`, `0 allocs/op`** |
| `PackedDirect1MRows/u8_range_count_native_neon` | **`41,228 ns/op`** | **24.26 Brows/s** (64.1× vs fallback) | **`0 B/op`, `0 allocs/op`** |
| `PackedDirect1MRows/u16_range_count_native_neon` | **`69,324 ns/op`** | **14.43 Brows/s** | **`0 B/op`, `0 allocs/op`** |
| `PackedDirect1MRows/int64_range_count_native_neon` | **`301,508 ns/op`** | **3.32 Brows/s** | **`0 B/op`, `0 allocs/op`** |
| `PrefixAndHashGroup1M/prefix_eq_native_1M` | **`168,436 ns/op`** | **6.23 Brows/s** (72.9× vs interp) | **`0 B/op`, `0 allocs/op`** |
| `PrefixAndHashGroup1M/hashmix64_native_1M` | **`528,387 ns/op`** | **1.98 Brows/s** (14.6× vs interp) | **`0 B/op`, `0 allocs/op`** |
| `PrefixAndHashGroup1M/hashgroup_100k_native_1M` | **`6,692,082 ns/op`** | **2.1×** vs Go map (`13.87 ms`) | **`0 B/op`, `0 allocs/op`** |
| `IRWireEncodeDecode/Encode` | **`159.5 ns/op`** | **263.37 MB/s** | **`0 B/op`, `0 allocs/op`** |
| `IRWireEncodeDecode/DecodeVerify` | **`226.2 ns/op`** | **185.70 MB/s** | **`0 B/op`, `0 allocs/op`** |
| `PipelineCompiledVsRowCell/Count/Compiled` | **`406,723 ns/op`** | **15.1×** vs RowCell (`6.14 ms`) | **`0 B/op`, `0 allocs/op`** |
| `PipelineCompiledVsRowCell/SumI64/Compiled` | **`408,395 ns/op`** | **16.2×** vs RowCell (`6.62 ms`) | **`0 B/op`, `0 allocs/op`** |
| `PipelineCompiledVsRowCell/HashGroupSum/Compiled` | **`2,221,298 ns/op`** | **8.8×** vs RowCell (`19.60 ms`) | **`0 B/op`, `0 allocs/op`** |
| `PipelineCompiledVsRowCell/TopKF64/Compiled` | **`1,856,979 ns/op`** | **3.0×** vs RowCell (`5.51 ms`, `1.43 MB`, `46 allocs`) | **`0 B/op`, `0 allocs/op`** |
| `PipelineCompiledVsRowCell/DirectPGv3_Text/Compiled` | **`1,961,976 ns/op`** | **3.1×** vs RowCell (`6.12 ms`, `616 KB`, `76,877 allocs`) | **`0 B/op`, `0 allocs/op`** |
| `PipelineCompiledVsRowCell/DirectPGv3_Binary/Compiled` | **`610,143 ns/op`** | **6.9×** vs RowCell (`4.20 ms`) | **`0 B/op`, `0 allocs/op`** |

## License

[MIT](LICENSE) — Copyright (c) 2026 Marcelo Pires.
