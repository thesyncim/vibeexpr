// Package exprjit is a statically verified ARM64 and AMD64 expression JIT
// compiler for Go (SysV and Windows x64), featuring strict W^X, SMT-verified
// optimizer & 3VL proofs, symbolic translation validation, differential
// execution checks, SIMD acceleration, and zero-allocation warm evaluation
// for supported workloads.
//
// # Core Contracts
//
//   - Declarative metadata: opMeta[opMax] and sinkMeta[sinkMax] in ir.go are the
//     single source of truth for opcode arity, operand/return types, purity,
//     commutativity, 3VL null rules, SIMD eligibility, and FP eligibility.
//     TestAllBackendsCoverAllOpsAndSinks enforces end-to-end backend parity.
//   - Strict DAG IR: programs contain 1..MaxOps (128) pure nodes in topological
//     order (operand index < user index) over 0..MaxCols (32) typed columns.
//   - Exact SQL 3VL & FloatMode contract: every backend honors SQL 3VL on
//     NULLs, three-valued AND/OR, NULLIF, IS DISTINCT FROM, and
//     OpBetween/OpF64Between defined as (x >= lo) AND (x <= hi) (e.g.
//     5 BETWEEN 10 AND NULL is FALSE; NOT (5 BETWEEN 10 AND NULL) is TRUE).
//     FloatStrict (default) preserves sequential interpreter order with
//     bit-for-bit IEEE-754 parity on non-NaN results and zero tolerance;
//     FloatFast explicitly opts into SIMD lane reassociation for float64 sums;
//     FloatReproducible enforces deterministic cross-architecture sequential
//     reduction.
//   - Collision-safe caching: CodeCache and TieredExecutor pair Fingerprint()
//     lookups with canonical Program.Equal confirmation.
//   - Zero allocations warm (supported workloads): CompiledProgram.Eval executes
//     in MorselRows (16,384) chunks over caller-owned buffers with 0 B/op and
//     0 allocs/op; DecodeIRFrameAllInto decodes multi-aggregate frames into
//     caller-owned buffers with zero allocations.
//   - Off-heap scratch pooling: DefaultOffHeapAllocator and OffHeapScratchPool
//     (and dsl.NewOffHeapScratchPool) use github.com/thesyncim/vibemem
//     (off-heap Go jemalloc-style allocator) and
//     github.com/thesyncim/vibemem/memlife (memlife.NewPool) for zero-GC
//     scratch and jsonb.Encoder pooling.
//   - Security, verification scope & unsafe isolation: unsafe is permitted ONLY
//     in exec_unix.go and exec_windows.go (enforced by
//     TestUnsafeStrictlyIsolated). Every emitted stream passes its architecture
//     verifier before RW->RX transition and is self-checked against the
//     unoptimized interpreter oracle. Additional checks include the proofs/
//     Z3 SMT-LIB2 suite (bash proofs/verify.sh) and straight-line symbolic
//     translation validation (tv_smt_test.go). These checks do not constitute
//     a machine-checked end-to-end proof of the entire compiler/runtime (e.g.
//     Rocq/Lean 4).
//   - Non-JIT targets: ppc64le, s390x, loong64, wasm, 386, arm, and -tags nojit
//     execute evalFallbackFastNoNull (4x-unrolled pure Go) or EvalInterpreted.
//
// See docs/architecture.md for the full ABI offset table, register contracts,
// static verifier invariants, and maintainer guide for adding new ops or sinks.
package exprjit
