# SQL Scalar & Builtin Evaluation Packages (`v0.2.0`)

[Documentation](README.md) / SQL Scalar Packages

Starting in `v0.2.0`, `github.com/thesyncim/vibeexpr` ships seven pure,
storage-independent, zero-CGO, zero-`unsafe` SQL scalar/builtin evaluation
packages extracted from `vibedb` (`11f9c6045`: `query/sql_scalar_*.go` and
`internal/sqlfunc/`), with zero new external dependencies:

| Package | Import Path | External Deps | Warm Allocs | Primary Extracted Kernels |
| --- | --- | --- | ---: | --- |
| `sqldecimal` | `github.com/thesyncim/vibeexpr/sqldecimal` | stdlib | `0 allocs/op` | Exact arbitrary-precision `Decimal.Binary` (`+`, `-`, `*`, `/`, `%`, div), PG `select_div_scale` (base-10000 weight, display scale preservation), `Budget`/`Lease`, `RoundToInt64`, `AppendPositionalNumber`, `AppendSQLNumeric`, `RoundOrTruncScale`, checked `int64` math & ASCII parsers (`query/sql_scalar_decimal.go`, `query/number_text.go`, `query/sql_scalar_cast.go`, `query/sql_scalar_func_math.go`, `query/sql_scalar_integer.go`) |
| `sqltext` | `github.com/thesyncim/vibeexpr/sqltext` | `vibekit/textscan` | `0 allocs/op` | SWAR `IsASCII`/`IsASCIIString`, `RuneCount`/`RuneCountString`, 16-byte-unrolled carry-free `AppendCaseBytes`, `TrimSpaceBytes`, `TrimCutsetBytes`, `TrimLeftSpace`/`TrimRightSpace`, `SplitPartBytes`/`SplitPartSlice`, `SubstringBytes`/`SubstrSlice`, `LeftBytes`/`RightBytes`/`LeftSlice`/`RightSlice`, `StrposBytes`, `AppendPadBytes`, `AppendReplaceBytes`, `AppendReverseBytes`, `AppendInitcapBytes`, `AppendTranslateBytes`, `MatchLike` (LIKE/ILIKE with escape), `IdentifierBuffer`, `MatchWord` (`query/sql_scalar_string.go`, `internal/sqlfunc/text.go`, `internal/sqlfunc/identifiers.go`) |
| `sqldatetime` | `github.com/thesyncim/vibeexpr/sqldatetime` | stdlib | `0 allocs/op` | `ParseTimestamp`, `ParseTimestampNoTZ`, `ParseTimestampWithTime`, `ParseFlexibleTimestamp`, `ClassifyTimestampSQLType`, `IsCanonicalTimestamptzString`/`ASCII`, `AppendCanonicalTimestamptzUTC`, `FormatCanonicalTimestamptzUTC`, `AppendISODate`, `AppendPGTimeOfDay`, `InfiniteTimestamp`, `AddPGInterval` (PG month-end clamping), `AppendTimestampIntervalArith`, `TimestampFromEpochSeconds` (PG 2000-01-01 epoch shift + round-to-even), `RoundTimestampToPrecision` (`query/sql_scalar_func_datetime.go`, `sql/timestamp.go`) |
| `sqlregex` | `github.com/thesyncim/vibeexpr/sqlregex` | stdlib | `0 allocs/op` | Allocation-free Pike-VM `Regex`/`PikeScratch` (`CompilePG`, `Match`, `FindSubmatch`, `AppendReplacePG`, `AppendMatchJSON`) with greedy single-class ASCII fast path, plus `ExtractExpandName`, `ExpandLen`, `CountMatches` (`internal/sqlfunc/regex.go`, `query/sql_scalar_func_regexp.go`) |
| `sqlarray` | `github.com/thesyncim/vibeexpr/sqlarray` | `vibekit/textscan` | `0 allocs/op` | JSON `[...]` & PostgreSQL `{...}` array `AppendArrayToString`, `CountArrayElements` (`array_length`/`cardinality`), `AppendStringToArray`, `AppendArrayElement` (1-based subscript), `SkipJSONString`, `AppendJSONStringUnescaped` (with UTF-16 surrogate pairs), `AppendJSONQuotedBytes` (`internal/sqlfunc/array.go`) |
| `sqlval` | `github.com/thesyncim/vibeexpr/sqlval` | `vibekit/textscan` | `0 allocs/op` | Flat tagged `Value`/`Kind`, `ParseCastTarget`, `EvalCast`, `AsInt64`/`AsFloat64`/`AsBool`, `ParseInt64Bytes`, `ParseFloat64Bytes`, `ParseSimpleDecimalFloat`, `CompareValues`/`CompareFloat64` (PG NaN ordering), `EvalArith`, `EvalLogic3VL` (`internal/sqlfunc/spec.go`, `internal/sqlfunc/cast.go`, `internal/sqlfunc/operators.go`) |
| `sqljson` | `github.com/thesyncim/vibeexpr/sqljson` | stdlib | `0 allocs/op` | `AppendEscapedByte`/`Bytes`/`String`, `AppendQuotedBytes`/`String`, `EscapedStringLen`, `Scalar`, `AppendScalar`, `AppendBuildArray`, `AppendBuildObject` (with `jsonb` last-key-wins dedup) (`query/sql_scalar_cast.go`, `query/sql_scalar_func_json.go`) |

## Safety Guarantees

- **Zero `unsafe`**: none of the seven packages import `unsafe`.
- **Zero CGO**: pure Go across `linux/amd64`, `linux/arm64`, `linux/386`,
  `windows/amd64`, `windows/386`, and `darwin/arm64`.
- **Zero new dependencies**: only Go stdlib and existing `github.com/thesyncim/vibekit/textscan`.
- **Race & Zero-Alloc Verified**: every package includes unit tests for exact
  PostgreSQL edge cases and `testing.AllocsPerRun == 0` assertions on warm hot
  paths (skipped automatically under `-race`).
