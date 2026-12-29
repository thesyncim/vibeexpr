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
  Caches by structural fingerprint.
- `(*CodeCache).Close()` — evicts entries and releases unreferenced mappings.
- `(*CompiledProgram).Eval(in *EvalInput, res *EvalResult) error` — executes in
  `MorselRows` (16,384) chunks over caller-owned buffers (`0 B/op`, `0 allocs/op`
  warm).
- `(*CompiledProgram).IsNative() bool` — reports whether verified native code is
  used.
- `(*CompiledProgram).Release()` — decrements refcount; unmaps RX pages when
  zero.
- `ExecMemoryStats() MemoryStats` — returns live/peak W^X executable mapping
  bytes, allocation/free counts, and use-after-close counts.

## IR & Verification

- `Program`, `Node`, `Op`, `SinkKind`, `ValueType`, `NullRule`, `OpMeta`,
  `SinkMeta` — declarative SSA DAG representation and metadata tables.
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
- `EmitARM64Packed`, `EmitAMD64Packed`, `EligibleForARM64NEON`
- `ComputeMagicDiv64`, `HashMix64`, `EncodePrefixBE`, `F64ToI64Trunc`

## v0.3.0 Additions

- **Runtime scalar parameters**: `OpParamI64` / `OpParamF64` (`ParamI64(slot)`, `ParamF64(slot)`), `EvalInput.ParamsI64` / `ParamsF64` (`MaxParams = 8`). Parameters are loaded once outside vector loops and never baked into `Program.Fingerprint()`.
- **Fused multi-aggregate & hash min/max**: `SinkMultiAgg` (`Program.Aggs`, `MaxAggs = 8`, `AggCount`/`AggSumI64`/`AggMinI64`/`AggMaxI64`/`AggSumF64`/`AggMinF64`/`AggMaxF64`) with a 24-register ARM64 NEON fast path for integer DAGs; `SinkHashGroupMinMaxSumCount` with incremental `EvalResult.HashGroups` and optional `EvalInput.HashTouched` for O(groups) clearing.
- **Adaptive NULL dispatch**: `EvalInput.ColNoNullMask` hint plus automatic per-morsel and 1,024-row sub-block NULL-bitmap reduction on Unix and Windows so clean spans execute NEON/AVX2 even when `ColNulls[c]` is allocated.
- **O(1) bounds & diagnostics**: `(*VerifiedProgram).CheckBounds(in)`, single `VerifyIR` in `CompilePipeline`, `CompileInfo` / `Explain()` on `CompiledProgram` and `CompiledPipeline`.
- **Concurrency & ergonomics**: 16-shard singleflight CLOCK `CodeCache`, `TieredExecutor`, zero-alloc stack `Builder`, and typed declarative `github.com/thesyncim/vibeexpr/dsl`.
