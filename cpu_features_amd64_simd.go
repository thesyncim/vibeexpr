//go:build amd64 && goexperiment.simd

package exprjit

import "simd/archsimd"

func detectHostCPUFeatures() CPUFeatures {
	return CPUFeatures{
		Arch:   "amd64",
		AVX:    archsimd.X86.AVX(),
		AVX2:   archsimd.X86.AVX2(),
		AVX512: archsimd.X86.AVX512(),
		FMA:    archsimd.X86.FMA(),
		Source: "simd/archsimd",
	}
}
