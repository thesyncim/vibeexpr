package exprjit

import (
	"runtime"
	"strings"
	"sync/atomic"
)

// CPUFeatures describes runtime-detected SIMD/vector ISA capabilities and the
// detection source ("simd/archsimd", "x/sys/cpu", "override", or "portable").
type CPUFeatures struct {
	Arch   string
	AVX    bool
	AVX2   bool
	AVX512 bool
	FMA    bool
	ASIMD  bool
	PMULL  bool
	Source string
}

// String formats detected ISA capabilities in a compact single-line summary.
func (f CPUFeatures) String() string {
	var flags [6]string
	n := 0
	if f.AVX {
		flags[n] = "AVX"
		n++
	}
	if f.AVX2 {
		flags[n] = "AVX2"
		n++
	}
	if f.AVX512 {
		flags[n] = "AVX512"
		n++
	}
	if f.FMA {
		flags[n] = "FMA"
		n++
	}
	if f.ASIMD {
		flags[n] = "ASIMD"
		n++
	}
	if f.PMULL {
		flags[n] = "PMULL"
		n++
	}
	if n == 0 {
		return f.Arch + " [none] (" + f.Source + ")"
	}
	return f.Arch + " [" + strings.Join(flags[:n], ",") + "] (" + f.Source + ")"
}

var (
	detectedCPUFeatures = detectHostCPUFeatures()
	cpuFeatureOverride  atomic.Pointer[CPUFeatures]
)

// HostCPUFeatures returns the active CPU feature snapshot (honoring any
// test-installed override).
func HostCPUFeatures() CPUFeatures {
	if ov := cpuFeatureOverride.Load(); ov != nil {
		return *ov
	}
	return detectedCPUFeatures
}

// setCPUFeatureOverride installs an override for deterministic fallback-tier
// testing and returns a restore function. Passing nil clears the override.
func setCPUFeatureOverride(f *CPUFeatures) func() {
	prev := cpuFeatureOverride.Swap(f)
	return func() { cpuFeatureOverride.Store(prev) }
}

func hostHasAVX() bool {
	if ov := cpuFeatureOverride.Load(); ov != nil {
		return ov.AVX
	}
	return detectedCPUFeatures.AVX
}

func hostHasAVX2() bool {
	if ov := cpuFeatureOverride.Load(); ov != nil {
		return ov.AVX2
	}
	return detectedCPUFeatures.AVX2
}

func hostHasAVX512() bool {
	if ov := cpuFeatureOverride.Load(); ov != nil {
		return ov.AVX512
	}
	return detectedCPUFeatures.AVX512
}

func hostHasASIMD() bool {
	if ov := cpuFeatureOverride.Load(); ov != nil {
		return ov.ASIMD
	}
	return detectedCPUFeatures.ASIMD
}

var _ = runtime.GOARCH
