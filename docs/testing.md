# Testing & Verification

[Documentation](README.md) / Testing

## Standard Commands

```sh
# Static analysis
go vet ./...

# Full test suite with race detector
GOMAXPROCS=2 go test -race -count=1 ./...

# Go SIMD experiment build & test
GOMAXPROCS=2 GOEXPERIMENT=simd go test -count=1 ./...

# Pure-Go non-JIT fallback build & test
GOMAXPROCS=2 go test -tags nojit -count=1 ./...

# Hardware guard-page off-heap scratch & W^X slab tests
GOMAXPROCS=2 go test -tags memguard -count=1 -run 'TestOffHeap|TestCompileBatch' . ./dsl

# Z3 SMT-LIB2 proofs & straight-line symbolic translation validation (requires z3)
bash proofs/verify.sh
REQUIRE_Z3=1 GOMAXPROCS=2 go test -v -count=1 -run 'TestSMTOptimizerAndSemanticsProofs|TestTranslationValidation' .

# Fuzz smoke tests
go test -fuzz=FuzzDecodeIRFrame -fuzztime=15s .
go test -fuzz=FuzzEncode -fuzztime=2s ./jsonb
go test -fuzz=FuzzDecode -fuzztime=2s ./jsonb
go test -fuzz=FuzzJSONBSIMD -fuzztime=2s ./jsonb
go test -fuzz=FuzzParseInterval -fuzztime=2s ./pginput
go test -fuzz=FuzzParseDate -fuzztime=2s ./pginput
go test -fuzz=FuzzParseTime -fuzztime=2s ./pginput
go test -fuzz=FuzzAppendByteaHex -fuzztime=2s ./pginput
go test -fuzz=FuzzParseCreateFunction -fuzztime=2s ./sqlfunc
go test -fuzz=FuzzCompileTrigger -fuzztime=2s ./sqlfunc
```

## Key Safety & Correctness Suites

> **Verification scope:** Static instruction verification, SMT optimizer proofs,
> straight-line translation validation, and differential testing do **not**
> constitute a machine-checked end-to-end proof of the entire compiler or
> runtime (for example, Rocq or Lean 4).

- `TestUnsafeStrictlyIsolated` (`formal_verify_test.go`) — parses AST imports
  for every `.go` file and verifies only `exec_unix.go` and `exec_windows.go`
  import `unsafe`.
- `TestAllBackendsCoverAllOpsAndSinks` — verifies every `Op` and `SinkKind` in
  `opMeta`/`sinkMeta` matches `EvalInterpreted` across ARM64, AMD64, and
  fallback emitters.
- `TestSelfCheckCatchesCorruption` — confirms oracle self-check fails closed on
  any mismatch.
- `proofs/` (`bash proofs/verify.sh`) — Z3 SMT-LIB2 proof suite covering
  optimizer rewrites and SQL 3VL semantics (including `OpBetween` /
  `OpF64Between`).
- `tv_smt_test.go` (`TestTranslationValidation`) — independent straight-line
  symbolic translation validation against the IR semantics.
- `arm64_emu_test.go` / `amd64_emu_test.go` — software instruction emulators
  that execute emitted machine code for both architectures regardless of host
  CPU, verifying exact SQL 3VL parity and `FloatMode` semantics (`FloatStrict`
  for bit-for-bit IEEE-754 parity on non-NaN results, zero tolerance;
  `FloatFast` for SIMD lane reassociation; `FloatReproducible` for
  deterministic cross-architecture sequential reduction).
- `formal_verify_test.go` — adversarial machine-code attack matrix covering
  traps, syscalls, indirect calls, callee-saved register clobbers, early `RET`,
  unbounded backward branches, and tainted pointer provenance.

## CI Jobs (`.github/workflows/ci.yml`)

- `test` (`ubuntu-latest`, `macos-latest`): prints `sqlite3 --version`, runs
  `go vet`, `-race`, `GOEXPERIMENT=simd`, `-tags nojit`, `-tags memguard`
  (`TestOffHeap|TestCompileBatch`), and `FuzzDecodeIRFrame` (15s smoke).
- `smt-proofs` (`ubuntu-latest`): installs `z3`, runs `bash proofs/verify.sh`,
  and runs `REQUIRE_Z3=1` SMT optimizer and translation validation tests.
- `test-windows` (`windows-latest`): runs native Windows x64 JIT tests.
- `cross-build` (`ubuntu-latest`): cross-compiles Linux, 386, ARM64, and
  Windows targets.

## Cross-Compilation Matrix

```sh
GOOS=linux GOARCH=amd64 GOEXPERIMENT=simd go build ./...
GOOS=linux GOARCH=arm64 go build ./...
GOOS=linux GOARCH=386 go build ./...
GOOS=windows GOARCH=386 go build ./...
GOOS=windows GOARCH=amd64 go build ./...
GOOS=windows GOARCH=amd64 go test -c -o /dev/null .
```

## Benchmarks

```sh
GOMAXPROCS=2 go test -run=^$ -bench='Benchmark(ExprJIT65k|Float64AndSemijoin|PackedDirect1MRows|PrefixAndHashGroup1M|IRWireEncodeDecode|PipelineCompiledVsRowCell)' -benchmem -count=1 .
```
