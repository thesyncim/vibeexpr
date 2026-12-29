package exprjit

import "github.com/thesyncim/vibekit/cpufeatures"

// CPUFeatures describes runtime-detected SIMD/vector ISA capabilities and the
// detection source ("simd/archsimd", "x/sys/cpu", "override", or "portable").
type CPUFeatures = cpufeatures.Features

// HostCPUFeatures returns the active CPU feature snapshot (honoring any
// test-installed override).
func HostCPUFeatures() CPUFeatures { return cpufeatures.Host() }

func setCPUFeatureOverride(f *CPUFeatures) func() { return cpufeatures.OverrideForTest(f) }
func hostHasAVX() bool                            { return cpufeatures.HasAVX() }
func hostHasAVX2() bool                           { return cpufeatures.HasAVX2() }
func hostHasAVX512() bool                         { return cpufeatures.HasAVX512() }
func hostHasASIMD() bool                          { return cpufeatures.HasASIMD() }
