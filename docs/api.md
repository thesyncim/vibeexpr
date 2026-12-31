# API Reference

[Documentation](README.md) / API

Import path: `github.com/thesyncim/vibeexpr` (package name `exprjit`).

## Core Execution & Cache

- `NativeJITSupported() bool` — reports whether native W^X compilation is active
  for the current target and build tags.
- `NewCodeCache(maxBytes int) *CodeCache` — creates an LRU-evicting compiled
  code cache (pass `0` for default capacity).
- `(*CodeCache).Compile(p *Program) (*CompiledProgram, error)` — verifies,
  optimizes, emits, statically verifies, maps W^X, and oracle-self-checks `p`.
  Caches by structural `Fingerprint()` confirmed via canonical
  `(*Program).Equal` (collision-safe).
- `(*CodeCache).Close()` — evicts entries and releases unreferenced mappings.
- `(*CompiledProgram).Eval(in *EvalInput, res *EvalResult) error` — executes in
  `MorselRows` (16,384) chunks over caller-owned buffers (`0 B/op`, `0 allocs/op`
  on supported warm workloads).
- `(*CompiledProgram).IsNative() bool` — reports whether verified native code is
  used.
- `(*CompiledProgram).Release()` — decrements refcount; unmaps RX pages when
  zero.
- `ExecMemoryStats() MemoryStats` — returns live/peak W^X executable mapping
  bytes, allocation/free counts, and use-after-close counts.

## IR & Verification

- `Program`, `Node`, `Op`, `SinkKind`, `ValueType`, `NullRule`, `OpMeta`,
  `SinkMeta`, `FloatMode` (`FloatStrict`, `FloatFast`, `FloatReproducible`) —
  declarative SSA DAG representation, metadata tables, and explicit
  floating-point reduction contract (`FloatStrict` is the default with exact
  sequential interpreter order and bit-for-bit IEEE-754 parity on non-NaN
  results, zero tolerance; `FloatFast` opts into SIMD lane reassociation for
  float64 sums; `FloatReproducible` enforces deterministic cross-architecture
  sequential reduction).
- `(*Program).Equal(other *Program) bool` — canonical structural equality used
  by `CodeCache` and `TieredExecutor` to eliminate hash-collision risks.
- `ColRef`, `ConstI64`, `Unary`, `Binary`, `Ternary`, `InBitset64`,
  `BitsetLookup`, `BitsetSlot`, `F64ColRef`, `F64Const` — node builders.
- `LookupOpMeta(op Op) (OpMeta, bool)` / `LookupSinkMeta(s SinkKind) (SinkMeta, bool)`
  — inspect operator/sink contracts.
- `VerifyIR(p *Program) (*VerifiedProgram, error)` — validates DAG ordering,
  types, bounds, and divisors.
- `Optimize(p *Program) (*Program, error)` — 3VL-exact constant folding,
  strength reduction, CSE, and DCE.
- `PartialEvalInto(vp *VerifiedProgram, ranges []ColRange, dstNodes []Node) (Program, BlockStatus)`
  — zone-map partial evaluation returning `BlockSkip`, `BlockAllMatch`, or
  `BlockPartial`.
- `EvalInterpreted(p *Program, in *EvalInput, res *EvalResult) error` — exact
  SQL 3VL pure-Go differential oracle.

## Zero-Copy IR Wire Framing

- `EncodeIRFrame(dst []byte, prog *Program) ([]byte, error)` — encodes a
  CRC32C-framed binary IR payload into `dst`.
- `DecodeIRFrameInto(raw []byte, nodes []Node) (VerifiedProgram, error)` —
  validates framing/checksum, decodes into caller-owned `nodes`, and runs
  `VerifyIR`.
- `DecodeIRFrameAllInto(raw []byte, nodes []Node, aggs []AggSpec) (VerifiedProgram, error)` —
  zero-allocation decoder for multi-aggregate and standard EJI1 frames using
  caller-owned `nodes` and `aggs` buffers (returns `ErrIRWireAggBufferTooSmall`
  when `aggs` is too short).

## Zero-Decompression Packed-Column SIMD

- `PackedCol`, `PackedQuery`, `CompiledPacked`
- `CompilePacked(q PackedQuery) (*CompiledPacked, error)` — compiles and
  verifies native uint8/uint16 FOR/dictionary SIMD kernels (with pure-Go
  fallback on unsupported targets).
- `EvalPackedFallback(q PackedQuery, col PackedCol, rowCount, rowBase int, outIndices []uint32, res *EvalResult) error`

## Fused Query Pipelines & Direct PGv3 Wire Emission

- `PipelineSpec`, `PipelineCols`, `PipelineBitsets`, `PipelineScratch`,
  `PipelineResult`, `PipelineWireCol`, `PipelineWireColKind`, `PipelineSinkKind`
- `NewPipelineScratch(maxGroups, topK int) *PipelineScratch`
- `CompilePipeline(cache *CodeCache, spec PipelineSpec) (*CompiledPipeline, error)`
- `(*CompiledPipeline).ExecInto(...)` — runs predicate/expression evaluation and
  streams passing rows straight into counts, sums, hash groups, BM25/F64 Top-K,
  or PostgreSQL v3 DataRow (`'D'`) wire frames without intermediate allocations.

## JSONB & Inverted-Index Bridge Helpers

- `BuildIndexedJSONBProgram(spec IndexedJSONBSpec) (*Program, error)`
- `BuildTINBM25TopKProgram(spec BM25TopKSpec) (*Program, error)`
- `SortTopKF64Desc(idx []int32, scores []float64)`

## Standalone Verifiers & Helpers

- `VerifyARM64Code`, `VerifyARM64HashCode`, `VerifyARM64PackedCode`
- `VerifyAMD64Code`, `VerifyAMD64HashCode`, `VerifyAMD64PackedCode`
- `EmitARM64Packed`, `EmitAMD64Packed`, `(*VerifiedProgram).EligibleForARM64NEON`
- `ComputeMagicDiv64`, `HashMix64`, `EncodePrefixBE`, `F64ToI64Trunc`

## v0.3.0 Additions

- **Runtime scalar parameters**: `OpParamI64` / `OpParamF64` (`ParamI64(slot)`, `ParamF64(slot)`), `EvalInput.ParamsI64` / `ParamsF64` (`MaxParams = 8` in `v0.3.0`, expanded to `MaxParams = 16` in `v0.4.0`). Parameters are loaded once outside vector loops and never baked into `Program.Fingerprint()`.
- **Fused multi-aggregate & hash min/max**: `SinkMultiAgg` (`Program.Aggs`, `MaxAggs = 8` in `v0.3.0`, expanded to `MaxAggs = 16` in `v0.4.0`, `AggCount`/`AggSumI64`/`AggMinI64`/`AggMaxI64`/`AggSumF64`/`AggMinF64`/`AggMaxF64`) with a 24-register ARM64 NEON fast path for integer DAGs; `SinkHashGroupMinMaxSumCount` with incremental `EvalResult.HashGroups` and optional `EvalInput.HashTouched` for O(groups) clearing.
- **Adaptive NULL dispatch**: `EvalInput.ColNoNullMask` hint plus automatic per-morsel and 1,024-row sub-block NULL-bitmap reduction on Unix and Windows so clean spans execute NEON/AVX2 even when `ColNulls[c]` is allocated.
- **O(1) bounds & diagnostics**: `(*VerifiedProgram).CheckBounds(in)`, single `VerifyIR` in `CompilePipeline`, `CompileInfo` / `Explain()` on `CompiledProgram` and `CompiledPipeline`.
- **Concurrency & ergonomics**: 16-shard singleflight CLOCK `CodeCache`, lock-free fast-slot `TieredExecutor` (collision-safe via `Program.Equal`), zero-alloc stack `Builder`, and typed declarative `github.com/thesyncim/vibeexpr/dsl`.

## v0.4.0 Additions

- **Wide IR limits**: `MaxCols = 32`, `MaxParams = 16`, `MaxAggs = 16`.
- **Explicit `FloatMode` contract**: `Program.FloatMode` (`FloatStrict`, `FloatFast`, `FloatReproducible`) and `(*dsl.Query).WithFloatMode(...)`:

  | Mode | Behavior |
  | --- | --- |
  | `FloatStrict` *(default)* | Exact sequential interpreter order, bit-for-bit IEEE-754 parity on non-NaN results, zero tolerance. |
  | `FloatFast` | Explicitly opts into SIMD lane reassociation for `float64` sums. |
  | `FloatReproducible` | Deterministic cross-architecture sequential reduction across ARM64, AMD64, and portable backends. |

- **Exact SQL 3VL `OpBetween` & `OpF64Between`**: `(x >= lo) AND (x <= hi)` (e.g., `5 BETWEEN 10 AND NULL -> FALSE`, `NOT (5 BETWEEN 10 AND NULL) -> TRUE`).
- **Off-heap scratch & encoder pooling**: `DefaultOffHeapAllocator`, `OffHeapScratchPool`, `NewOffHeapScratchPool`, `NewOffHeapMultiAggScratchPool`, `NewOffHeapPipelineScratch`, `NewOffHeapMultiAggPipelineScratch`, `OffHeapInt128HashScratch`, `OffHeapStrView16HashScratch`, `dsl.NewOffHeapScratch`, and `dsl.NewOffHeapScratchPool`, backed by `github.com/thesyncim/vibemem` (off-heap Go jemalloc-style allocator) and `github.com/thesyncim/vibemem/memlife` (`memlife.NewPool`) for zero-GC off-heap scratch pooling and `jsonb.Encoder` pooling.
- **Native `Int128`, `StringView16`, and W^X slab packing**: `CompileInt128`, `CompileStrView16`, and `(*CodeCache).CompileBatch`.

## Cookbook Examples

### Zero-Alloc Multi-Aggregate Wire Decode (`DecodeIRFrameAllInto`)

```go
raw, err := exprjit.EncodeIRFrame(nil, prog)
if err != nil {
	panic(err)
}

var nodeBuf [exprjit.MaxOps]exprjit.Node
var aggBuf [exprjit.MaxAggs]exprjit.AggSpec
vp, err := exprjit.DecodeIRFrameAllInto(raw, nodeBuf[:], aggBuf[:])
if err != nil {
	panic(err)
}
_ = vp // verified, 0 allocs/op on caller-owned buffers
```

### Off-Heap Scratch Pooling (`vibemem` + `memlife.NewPool`)

```go
pool := exprjit.NewOffHeapMultiAggScratchPool(
	exprjit.DefaultOffHeapAllocator(),
	1024, // maxGroups
	4,    // maxAggs
	0,    // topK
)
sc, err := pool.Get()
if err != nil {
	panic(err)
}
defer pool.Put(sc) // resets hash occupancy and returns slab to memlife.Pool
```

### Native `Int128` & `StringView16` Kernels

```go
// Int128 (DECIMAL(38,s) / UUID) range filter + exact 128-bit Min/Max/Sum/Count:
c128, err := exprjit.CompileInt128(exprjit.Int128Query{
	Op:   exprjit.Int128OpBetween,
	Sink: exprjit.SinkMinMaxSumCount,
})
if err != nil {
	panic(err)
}
defer c128.Release()

// StringView16 (German-style inline/prefix string) prefix filter:
cStr, err := exprjit.CompileStrView16(exprjit.StrView16Query{
	Op:   exprjit.StrOpPrefix,
	Sink: exprjit.SinkCount,
})
if err != nil {
	panic(err)
}
defer cStr.Release()
```

### W^X Slab Batch Compilation (`CompileBatch`)

```go
compiled, err := cache.CompileBatch(progA, progB, progC)
if err != nil {
	panic(err)
}
for _, cp := range compiled {
	defer cp.Release()
}
```
