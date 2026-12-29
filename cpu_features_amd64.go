//go:build amd64 && !goexperiment.simd

package exprjit

import "golang.org/x/sys/cpu"

func detectHostCPUFeatures() CPUFeatures {
	return CPUFeatures{
		Arch:   "amd64",
		AVX:    cpu.X86.HasAVX,
		AVX2:   cpu.X86.HasAVX2,
		AVX512: cpu.X86.HasAVX512F && cpu.X86.HasAVX512VL && cpu.X86.HasAVX512DQ && cpu.X86.HasAVX512BW,
		FMA:    cpu.X86.HasFMA,
		Source: "x/sys/cpu",
	}
}
