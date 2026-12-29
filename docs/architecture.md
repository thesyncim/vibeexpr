# Architecture & Specification

[Documentation](README.md) / Architecture

`vibeexpr` (root package `exprjit`) is a statically verified ARM64 and AMD64
expression JIT compiler for Go, featuring strict W^X, SMT-verified optimizer &
3VL proofs, symbolic translation validation, differential execution checks, SIMD
acceleration, and zero-allocation warm evaluation for supported workloads
(pure relational predicates, projections, aggregations, hash grouping, and
zero-decompression packed-column scans).

## 1. Execution Targets

| Target | Backend | Vector / FP | Memory Protection |
| --- | --- | --- | --- |
| `darwin/arm64`, `linux/arm64` | `arm64_*.go` | NEON 2×`int64`/2×`float64`, 16×`uint8`/8×`uint16`, `FSQRT`, `FCVTZS` | `mmap(RW)` → verify → `mprotect(RX)` + icache flush |
| `linux/amd64`, `darwin/amd64` | `amd64_*.go` | AVX2 4×`int64`/4×`float64`, 32×`uint8`/16×`uint16` (`VZEROUPPER`), `VSQRTSD`, `VCVTTSD2SI` | `mmap(RW)` → verify → `mprotect(RX)` |
| `windows/amd64`, `windows/arm64` | `exec_windows.go` | Same emitters as Unix | `VirtualAlloc(RW)` → `RtlMoveMemory` → `VirtualProtect(RX)` → `FlushInstructionCache` |
| `ppc64le`, `s390x`, `loong64`, `wasm`, `386`, `arm`, `-tags nojit` | `exec_fallback.go` + `exec_fallback_fast.go` | 4×-unrolled pure Go NOT-NULL fast path + full 3VL `EvalInterpreted` | No executable memory |

## 2. `unsafe` Isolation

`import "unsafe"` is strictly confined to exactly **2 files** (enforced by
`TestUnsafeStrictlyIsolated` via Go AST parsing):

| File | Build Tag | Responsibility |
| --- | --- | --- |
| `exec_unix.go` | `(arm64 \|\| amd64) && unix && !nojit` | Strict W^X `unix.Mmap`/`unix.Mprotect`/`unix.Munmap`, instruction-cache flush handoff, `batchArgs`/`packedArgs` slice-header pointer marshaling with `runtime.KeepAlive`, and `callJITCode` trampoline invocation. |
| `exec_windows.go` | `(amd64 \|\| arm64) && windows && !nojit` | Strict W^X `windows.VirtualAlloc`/`RtlMoveMemory`/`windows.VirtualProtect`/`windows.VirtualFree`, instruction-cache flush handoff, `batchArgs`/`packedArgs` pointer marshaling with `runtime.KeepAlive`, and `callJITCode` trampoline invocation. |

No other `.go` file in the repository imports `unsafe`. There is zero CGO.

The 4 tiny assembly trampoline files (`call_amd64.s`, `call_amd64_windows.s`,
`call_arm64.s`, `call_arm64_windows.s`) are `NOSPLIT|NOFRAME` stubs that jump
into verified RX pages while preserving ABI invariants (including saving
`RDI`/`RSI` on Windows x64).

## 3. SSA IR & Declarative Metadata (`opMeta`, `sinkMeta`)

- Programs contain `1..MaxOps` (`128`) nodes in strictly topological order
  (`A, B, C < node index`), referencing `0..MaxCols` (`32`) typed columns.
- `opMeta[opMax]` (`ir.go`) is the single source of truth for each opcode's
  `Name`, `Arity`, `ArgTypes`, `RetType`, `Pure`, `Commutative`, `NullRule`,
  `SIMDEligible`, and `FPEligible`.
- `sinkMeta[sinkMax]` (`ir.go`) declares `NeedsValue`, `ValueType`,
  `NeedsGroup`, and `NeedsF64`.
- `VerifyIR` (`verify.go`) and `Optimize` (`opt.go`) read `opMeta` and
  `sinkMeta` directly so adding an opcode or sink cannot silently drift.
- `TestAllBackendsCoverAllOpsAndSinks` fails CI if any `Op` or `SinkKind` lacks
  metadata or fails to compile and match `EvalInterpreted` across ARM64, AMD64,
  and fallback.

### Value Types

| Type | Representation |
| --- | --- |
| `TypeInt64` | Two's-complement 64-bit signed integer (`int64`) |
| `TypeBool` | `0` (false) or `1` (true) stored in 64-bit slot |
| `TypeFloat64` | Raw IEEE-754 binary64 bits stored in 64-bit slot |

## 4. SQL 3-Valued NULL Rules

| Rule / Op | Behavior |
| --- | --- |
| `NullStrict` | Output is NULL if any operand is NULL. |
| `NullNever` | Output is never NULL (`ConstI64`, `F64Const`, `IsNull`, `IsNotNull`, `F64IsNull`, `F64IsNotNull`, `IsDistinctFrom`). |
| `AND` | `FALSE` if either operand is non-null `0`; else `NULL` if either is `NULL`; else `A & B`. |
| `OR` | `TRUE` if either operand is non-null `1`; else `NULL` if either is `NULL`; else `0`. |
| `Select` / `F64Select` | If `!null(A) && A != 0` return `(B, null(B))`; else `(C, null(C))`. |
| `Coalesce` / `F64Coalesce` | If `!null(A)` return `(A, false)`; else `(B, null(B))`. |
| `NullIf(A, B)` | If `!null(A) && !null(B) && A == B` return `(0, true)`; else `(A, null(A))`. |
| `IsDistinctFrom(A, B)` | If both NULL → `0`; if exactly one NULL → `1`; else `b2i(A != B)`. Always non-NULL. |
| `OpBetween` / `OpF64Between` | Exact SQL 3VL semantics `(x >= lo) AND (x <= hi)`. Example: `5 BETWEEN 10 AND NULL` is `FALSE`, and `NOT (5 BETWEEN 10 AND NULL)` is `TRUE`. |
| `F64ToI64Trunc(x)` | `NaN` → `0`, `x >= 2^63` → `MaxInt64`, `x <= -2^63` → `MinInt64`, else truncate toward zero. Matches ARM64 `FCVTZS` and guarded AMD64 under exact integer conversion rules. |

### `FloatMode` Contract

Floating-point sum reduction behavior is explicitly controlled by
`Program.FloatMode` (encoded in EJI1 wire header flags and included in
`Program.Fingerprint()` and `Program.Equal`):

| Mode | Reduction Semantics |
| --- | --- |
| `FloatStrict` (default) | Exact sequential interpreter order, bit-for-bit IEEE-754 parity on non-NaN results, zero tolerance. |
| `FloatFast` | Explicitly opts into SIMD lane reassociation for float64 sums. |
| `FloatReproducible` | Deterministic cross-architecture sequential reduction across ARM64, AMD64, and portable backends. |

## 5. Register Contracts

- **ARM64:** `X0` = immutable `argsPtr`; `X1` = `rowIdx`; `X2` = `rowCount`;
  `X3..X5` = scratch; `X6..X7` = 3VL null bitmasks (nodes 0..127); `X8..X15` =
  caller-saved value/pointer registers; `V0..V7` / `D0..D7` only. Never writes
  `X16..X28`, `X29/FP`, `X30/LR`, `SP`, or `V8..V31`.
- **AMD64 (SysV & Windows x64):** `RDI` = immutable `argsPtr`; `RSI` = `rowIdx`;
  `R8` = `rowCount`; `RAX, RCX, RDX, R9, R10, R11` = caller-saved scratch;
  `XMM0..XMM7` / `YMM0..YMM7` only; mandatory `VZEROUPPER` before final `RET`
  whenever VEX/AVX2 is used.

## 6. Static Verification, SMT Proofs & Security Pipeline

> **Scope note:** Static instruction verification, SMT optimizer proofs,
> straight-line symbolic translation validation, and differential testing do
> **not** constitute a machine-checked end-to-end proof of the entire compiler
> or runtime (for example, in Rocq or Lean 4).

1. **IR Verification (`VerifyIR`):** DAG order, type soundness, column/group
   bounds, non-zero divisors, metadata lookup.
2. **Optional Optimization (`Optimize`):** 3VL-exact constant folding, strength
   reduction, CSE, DCE (preserving `sinkMeta.NeedsValue` roots), and zone-map
   partial evaluation (`BlockSkip`, `BlockAllMatch`, `BlockPartial`). Optimizer
   rewrites and 3VL semantics are checked by Z3 SMT-LIB2 proofs in `proofs/`
   (`bash proofs/verify.sh`).
3. **Static Machine-Code Verification (`VerifyARM64Code`, `VerifyAMD64Code`,
   `VerifyARM64HashCode`, `VerifyAMD64HashCode`, `VerifyARM64PackedCode`,
   `VerifyAMD64PackedCode`):**
   - Exact opcode & register allowlists (no traps, syscalls, indirect calls,
     callee-saved writes, or embedded early `RET`).
   - Instruction-boundary CFG target check for every branch.
   - Strict bounded backward-branch guard (outer row loop + inner probe loop in
     `*HashCode`, chunk/tail loops in `*PackedCode`).
   - Forward abstract pointer-provenance taint proof verifying every dereferenced
     base derives solely from a valid pointer field offset in `batchArgs`.
4. **Symbolic Translation Validation (`tv_smt_test.go`):** independent
   straight-line SMT translation validation checks emitted straight-line
   lowering against the IR semantics when Z3 is available (`REQUIRE_Z3=1`).
5. **Strict W^X Mapping:** writable → verify → executable (`PROT_READ|PROT_EXEC`
   / `PAGE_EXECUTE_READ`), never RWX simultaneously.
6. **Compile-Time Differential Oracle (`selfcheck.go`):** every newly compiled
   native entry is executed on edge cases (`0..65` rows, NULL word boundaries,
   `NaN`/`-0.0`/`±Inf`/subnormals, `MinInt64`/`MaxInt64`, collisions) against
   the **unoptimized** `EvalInterpreted` oracle (honoring `Program.FloatMode`).
   Any mismatch fails closed to the pure-Go interpreter.
7. **Memory Lifecycle Tracking (`memtrack.go`):** cache-line-padded atomic
   counters track live bytes, live allocations, peak bytes, total allocs/frees,
   and use-after-close attempts via `ExecMemoryStats()` with zero allocations.

## v0.3.0 Architecture Updates

- **ARM64 caller-saved vector pool**: Expanded from `V0..V7` to `V0..V7` and `V16..V31` (24 caller-saved registers). AAPCS64 callee-saved `V8..V15` remain strictly rejected by `VerifyARM64Code`.
- **Append-only `batchArgs` ABI (656 bytes)**: Existing offsets `0..535` remain unchanged. Appended `Params` (`536`), `HashGroups` (`600`), `HashTouchedPtr` (`608`), `HashTouchedLen` (`616`), `HashTouchedCap` (`624`), `HashMinsPtr` (`632`), `HashMaxsPtr` (`640`), and `MultiAggOutPtr` (`648`), verified in `exec_unix.go` `init()`.
- **Sharded singleflight CLOCK cache**: 16 open-addressed shards with `RLock` warm hits, per-fingerprint singleflight compilation, and approximate CLOCK eviction.
- **Off-heap scratch & encoder pooling**: `DefaultOffHeapAllocator`, `OffHeapScratchPool`, and `dsl.NewOffHeapScratchPool` (plus `jsonb.Encoder` pooling) use `github.com/thesyncim/vibemem` (off-heap Go jemalloc-style allocator) and `github.com/thesyncim/vibemem/memlife` (`memlife.NewPool`) for zero-GC pooling.
- **Collision-safe caching & EJI1 backward compatibility**: `CodeCache` and `TieredExecutor` confirm `Fingerprint()` lookups with canonical `Program.Equal`. Header flag bit `0x01` indicates an appended `Program.Aggs` block, `0x02` indicates `HasGroupCol2`, `0x04` indicates `FloatFast`, and `0x08` indicates `FloatReproducible` (both float bits set is rejected as corrupt); frames with `flags == 0` decode identically to `v0.1.0`/`v0.2.0`.
