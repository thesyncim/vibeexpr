# vibeexpr Documentation

Package `exprjit` (`module github.com/thesyncim/vibeexpr`) is a statically
verified ARM64 and AMD64 expression JIT compiler for Go, featuring strict W^X,
SMT-verified optimizer & 3VL proofs, symbolic translation validation,
differential execution checks, SIMD acceleration, and zero-allocation warm
evaluation for supported workloads.

Static instruction verification, SMT optimizer proofs, straight-line
translation validation, and differential testing do not constitute a
machine-checked end-to-end proof of the entire compiler or runtime (e.g. Rocq
or Lean 4).

- [v0.4.0 SOTA Engine, Int128 & StringView16](v0.4.0-sota.md) — wide 32-col
  IR, NEON/AVX2/AVX-512 SOTA kernels, IEEE-754 Float64 optimizer, grouped
  multi-agg, `CompileInt128`, `CompileStrView16`, W^X `CompileBatch` slabs,
  `vibemem` off-heap scratch, shared `vibekit/cpufeatures`, and M4 Max
  benchmarks.
- [Architecture & Specification](architecture.md) — execution targets, IR &
  3VL NULL rules, `batchArgs` ABI layout, register contracts, security
  verification pipeline, and `unsafe` isolation boundaries.
- [API Reference](api.md) — core types, compilation & caching lifecycle, IR
  builders, wire framing, packed-column SIMD kernels, fused pipelines, and
  executable memory tracking.
- [Typed Go DSL](dsl.md) — high-level zero-alloc declarative expression API
  (`github.com/thesyncim/vibeexpr/dsl`) added in `v0.3.0`.
- [SQL Scalar Packages](sql-scalar-packages.md) — pure, zero-alloc scalar
  evaluation packages added in `v0.2.0` (`sqldecimal`, `sqltext`,
  `sqldatetime`, `sqlregex`, `sqlarray`, `sqlval`, `sqljson`).
- [Extracted Packages](extracted-packages.md) — pure, storage-independent
  `jsonb`, `pginput`, and `sqlfunc` packages extracted in `v0.3.0`.
- [Testing & Verification](testing.md) — unit, race, emulator, formal
  verifier, adversarial attack matrix, fuzzing, cross-build, and benchmark
  commands.
