package exprjit

import (
	"fmt"
	"runtime"
	"strings"
)

// KernelKind identifies the emitted execution kernel selected for a compiled program.
type KernelKind uint8

const (
	KernelInterpreted KernelKind = iota
	KernelFallbackFast
	KernelARM64Scalar
	KernelARM64NoNull
	KernelARM64NEON
	KernelARM64NEONNullable
	KernelARM64F64Scalar
	KernelARM64F64NEON
	KernelARM64Hash
	KernelARM64MultiAgg
	KernelAMD64Scalar
	KernelAMD64NoNull
	KernelAMD64AVX2
	KernelAMD64AVX512
	KernelAMD64AVX2Nullable
	KernelAMD64F64Scalar
	KernelAMD64F64AVX2
	KernelAMD64Hash
	KernelAMD64MultiAgg
)

// String returns a concise human-readable name for k.
func (k KernelKind) String() string {
	switch k {
	case KernelInterpreted:
		return "interpreted"
	case KernelFallbackFast:
		return "go-fast-4x"
	case KernelARM64Scalar:
		return "arm64-scalar"
	case KernelARM64NoNull:
		return "arm64-scalar-nonull"
	case KernelARM64NEON:
		return "arm64-neon"
	case KernelARM64NEONNullable:
		return "arm64-neon-nullable"
	case KernelARM64F64Scalar:
		return "arm64-f64-scalar"
	case KernelARM64F64NEON:
		return "arm64-f64-neon"
	case KernelARM64Hash:
		return "arm64-hash"
	case KernelARM64MultiAgg:
		return "arm64-multi-agg"
	case KernelAMD64Scalar:
		return "amd64-scalar"
	case KernelAMD64NoNull:
		return "amd64-scalar-nonull"
	case KernelAMD64AVX2:
		return "amd64-avx2"
	case KernelAMD64AVX512:
		return "amd64-avx512"
	case KernelAMD64AVX2Nullable:
		return "amd64-avx2-nullable"
	case KernelAMD64F64Scalar:
		return "amd64-f64-scalar"
	case KernelAMD64F64AVX2:
		return "amd64-f64-avx2"
	case KernelAMD64Hash:
		return "amd64-hash"
	case KernelAMD64MultiAgg:
		return "amd64-multi-agg"
	default:
		return "unknown"
	}
}

// CompileInfo summarizes backend selection, vectorization, parameters, and
// diagnostics for a CompiledProgram or CompiledPipeline. Populated once at
// compile time with zero runtime overhead.
type CompileInfo struct {
	Sink             SinkKind
	FloatMode        FloatMode
	Arch             string
	CPU              CPUFeatures
	Native           bool
	PrimaryKernel    KernelKind
	FastKernel       KernelKind
	HasFastKernel    bool
	SIMDRejectReason string
	VectorWidth      int
	Unroll           int
	NumCols          int
	NodeCount        int
	ParamCount       int
	CodeBytes        int
	NoNullCodeBytes  int
}

// Format returns a compact multi-line execution plan suitable for EXPLAIN output.
func (ci CompileInfo) Format() string {
	sm, _ := LookupSinkMeta(ci.Sink)
	sinkName := sm.Name
	if sinkName == "" {
		sinkName = fmt.Sprintf("sink(%d)", ci.Sink)
	}
	var b strings.Builder
	fmt.Fprintf(&b, "Sink: %s\n", sinkName)
	fmt.Fprintf(&b, "Float mode: %s\n", ci.FloatMode)
	fmt.Fprintf(&b, "Arch: %s (native=%t)\n", ci.Arch, ci.Native)
	if ci.CPU.Source != "" {
		fmt.Fprintf(&b, "CPU: %s\n", ci.CPU.String())
	}
	fmt.Fprintf(&b, "Primary kernel: %s (%d B)\n", ci.PrimaryKernel, ci.CodeBytes)
	if ci.HasFastKernel {
		fmt.Fprintf(&b, "Fast kernel: %s (%d B)\n", ci.FastKernel, ci.NoNullCodeBytes)
	}
	if ci.SIMDRejectReason != "" {
		fmt.Fprintf(&b, "SIMD rejected: %s\n", ci.SIMDRejectReason)
	}
	if ci.VectorWidth > 0 {
		fmt.Fprintf(&b, "Vector width: %d lanes (unroll=%d)\n", ci.VectorWidth, ci.Unroll)
	}
	fmt.Fprintf(&b, "Columns: %d  Nodes: %d  Params: %d\n", ci.NumCols, ci.NodeCount, ci.ParamCount)
	fmt.Fprintf(&b, "Null strategy: adaptive (morsel=%d, subblock=%d)", MorselRows, nullSubBlockRows)
	return b.String()
}

// CompileStats reports PostgreSQL-style JIT compilation timing and backend
// telemetry for a single compile operation (suitable for EXPLAIN ANALYZE JIT:
// blocks). On warm cache hits, GenNS and EmitNS are 0 and CacheHit is true.
// On cold cache-miss compiles, GenNS measures IR verification and optimization
// and EmitNS measures machine-code emission, static verification, W^X mapping,
// and oracle self-check.
type CompileStats struct {
	GenNS     int64
	EmitNS    int64
	CacheHit  bool
	Backend   string
	Funcs     int
	CodeBytes int
}

func (s CompileStats) asHit() CompileStats {
	s.GenNS = 0
	s.EmitNS = 0
	s.CacheHit = true
	return s
}

func compileStatsBackend(info CompileInfo) string {
	if !info.Native {
		return "scalar"
	}
	k := info.PrimaryKernel
	if info.HasFastKernel && info.FastKernel != KernelInterpreted {
		k = info.FastKernel
	}
	switch k {
	case KernelARM64NEON, KernelARM64NEONNullable, KernelARM64F64NEON:
		return "arm64-neon"
	case KernelAMD64AVX512:
		return "amd64-avx512"
	case KernelAMD64AVX2, KernelAMD64AVX2Nullable, KernelAMD64F64AVX2:
		return "amd64-avx2"
	case KernelARM64Scalar, KernelARM64NoNull, KernelARM64F64Scalar,
		KernelAMD64Scalar, KernelAMD64NoNull, KernelAMD64F64Scalar:
		return "scalar"
	case KernelARM64Hash, KernelARM64MultiAgg, KernelAMD64Hash, KernelAMD64MultiAgg:
		return k.String()
	default:
		return "scalar"
	}
}

func compileStatsFromInfo(info CompileInfo, genNS, emitNS int64, cacheHit bool) CompileStats {
	if cacheHit {
		genNS = 0
		emitNS = 0
	}
	funcs := 0
	codeBytes := 0
	if info.Native {
		funcs = 1
		codeBytes = info.CodeBytes
		if info.HasFastKernel && info.NoNullCodeBytes > 0 {
			funcs = 2
			codeBytes += info.NoNullCodeBytes
		}
	}
	return CompileStats{
		GenNS:     genNS,
		EmitNS:    emitNS,
		CacheHit:  cacheHit,
		Backend:   compileStatsBackend(info),
		Funcs:     funcs,
		CodeBytes: codeBytes,
	}
}

func baseCompileInfo(vp *VerifiedProgram) CompileInfo {
	if vp == nil {
		return CompileInfo{Arch: runtime.GOARCH, CPU: HostCPUFeatures(), PrimaryKernel: KernelInterpreted}
	}
	return CompileInfo{
		Sink:          vp.Program.Sink,
		FloatMode:     vp.Program.FloatMode,
		Arch:          runtime.GOARCH,
		CPU:           HostCPUFeatures(),
		PrimaryKernel: KernelInterpreted,
		NumCols:       vp.Program.NumCols,
		NodeCount:     len(vp.Program.Nodes),
		ParamCount:    vp.ParamCount,
	}
}
