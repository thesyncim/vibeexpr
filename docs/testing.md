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

# Fuzz smoke tests
go test -fuzz=FuzzDecodeIRFrame -fuzztime=5s .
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

- `TestUnsafeStrictlyIsolated` (`formal_verify_test.go`) — parses AST imports
  for every `.go` file and verifies only `exec_unix.go` and `exec_windows.go`
  import `unsafe`.
- `TestAllBackendsCoverAllOpsAndSinks` — verifies every `Op` and `SinkKind` in
  `opMeta`/`sinkMeta` matches `EvalInterpreted` across ARM64, AMD64, and
  fallback emitters.
- `TestSelfCheckCatchesCorruption` — confirms oracle self-check fails closed on
  any mismatch.
- `arm64_emu_test.go` / `amd64_emu_test.go` — software instruction emulators
  that execute emitted machine code for both architectures regardless of host
  CPU, verifying exact bit-for-bit parity with `EvalInterpreted`.
- `formal_verify_test.go` — adversarial machine-code attack matrix covering
  traps, syscalls, indirect calls, callee-saved register clobbers, early `RET`,
  unbounded backward branches, and tainted pointer provenance.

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
