# Extracted Storage-Independent Packages (`v0.3.0`)

[Documentation](README.md) / Extracted Packages

In `v0.3.0`, `github.com/thesyncim/vibeexpr` additionally exports three pure,
storage-independent, zero-CGO, zero-`unsafe` packages extracted from `vibedb`
with zero `vibedb/sql/driver` or `store` dependencies:

| Package | Import Path | Prod LOC | External Deps | Key Features & Warm Allocs |
| --- | --- | ---: | --- | --- |
| `jsonb` | `github.com/thesyncim/vibeexpr/jsonb` | `2,713` | `vibemem/memlife` | PostgreSQL 16 binary `jsonb` format (`Encode`, `Validate`, `Compare`, `Equal`, `Contains`, `Value` accessors, canonical formatting, Go 1.27 `GOEXPERIMENT=simd` AVX2/NEON string & whitespace scanners, pooled `Encoder` via `memlife.NewPool`). Warm hot paths: `0 allocs/op`. |
| `pginput` | `github.com/thesyncim/vibeexpr/pginput` | `4,309` | `vibekit/textscan`, `vibekit/fastconv`, `vibejson/x/byteview` | Allocation-free PostgreSQL textual input grammars & formatters (`Boolean`, `Integer`, `Float`, `Numeric`, `NumericScale`, `Bytea`, `AppendByteaHex`, `BitString`, `UUID`, `AppendUUID`, `MAC`, `Network`, `OID`, `TID`, `LSN`, `JSONBScalars`, `ParseDate`/`AppendDate`, `ParseTime`/`AppendTime`, `ParseTimestamp`, `ParseInterval`/`AppendInterval`, SIMD scanners). Warm hot paths: `0 allocs/op`. |
| `sqlfunc` | `github.com/thesyncim/vibeexpr/sqlfunc` | `10,188` | `vibeexpr/sql{array,regex,text,val}`, `vibekit/{textscan,bytemap}`, `vibejson/x/byteview` | SQL/PLpgSQL function lexer, parser, compiler, bytecode VM, `Registry` (RCU lookup), `CompiledFunc`, builtins (including pure-stdlib `appendUnaccent` folding Latin-1/Extended-A, combining marks, and ligatures), trigger compiler/VM, cursor/procedure/exception interfaces. Warm hot paths: `0 allocs/op`. |

## Dependency Cleanliness

- `jsonb` uses `github.com/thesyncim/vibemem/memlife` (`memlife.NewPool`) for zero-GC `Encoder` pooling in production (matching `vibeexpr`'s `DefaultOffHeapAllocator`, `OffHeapScratchPool`, and `dsl.NewOffHeapScratchPool` built on `vibemem` and `vibemem/memlife`). `bench_test.go` uses `github.com/thesyncim/vibejson` for comparative baseline benchmarks.
- `sqlfunc` inlines a pure-stdlib `appendUnaccent` helper instead of importing `github.com/thesyncim/vibedb-ext`, avoiding heavy transitive dependencies.
- All three packages have zero `import "unsafe"` statements and zero CGO across all cross-compilation targets (`linux/amd64` with `GOEXPERIMENT=simd`, `linux/arm64`, `linux/386`, `windows/amd64`, `windows/386`, and `darwin/arm64`).
- `github.com/thesyncim/vibejson v0.11.1` has zero external dependencies; `github.com/thesyncim/vibekit v0.3.1` depends only on `golang.org/x/sys`.

## Verification Matrix

- Unit & PostgreSQL 16 golden corpus tests (`jsonb/testdata/pg16.jsonl.gz`)
- Round-trip & `testing.AllocsPerRun == 0` tests across `jsonb`, `pginput`, and `sqlfunc`
- Fuzz targets:
  - `jsonb`: `FuzzEncode`, `FuzzDecode`, `FuzzJSONBSIMD`
  - `pginput`: `FuzzParseInterval`, `FuzzParseDate`, `FuzzParseTime`, `FuzzAppendByteaHex`
  - `sqlfunc`: `FuzzParseCreateFunction`, `FuzzCompileTrigger`
