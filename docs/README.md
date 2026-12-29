# vibeexpr Documentation

Package `exprjit` (`module github.com/thesyncim/vibeexpr`) compiles verified,
pure, branch-bounded SQL expression DAGs into native ARM64 (NEON) and AMD64
(AVX2) machine code with strict W^X memory protection, static instruction
verification, and compile-time differential oracle self-checks.

- [Architecture & Specification](architecture.md) — execution targets, IR &
  3VL NULL rules, `batchArgs` ABI layout, register contracts, security
  verification pipeline, and `unsafe` isolation boundaries.
- [API Reference](api.md) — core types, compilation & caching lifecycle, IR
  builders, wire framing, packed-column SIMD kernels, fused pipelines, and
  executable memory tracking.
- [Testing & Verification](testing.md) — unit, race, emulator, formal
  verifier, adversarial attack matrix, fuzzing, cross-build, and benchmark
  commands.
