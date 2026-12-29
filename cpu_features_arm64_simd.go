//go:build arm64 && goexperiment.simd

package exprjit

import (
	"runtime"
	"simd/archsimd"

	"golang.org/x/sys/cpu"
)

func detectHostCPUFeatures() CPUFeatures {
	return CPUFeatures{
		Arch:   "arm64",
		ASIMD:  runtime.GOOS == "darwin" || cpu.ARM64.HasASIMD,
		PMULL:  archsimd.ARM64.PMULL(),
		Source: "simd/archsimd",
	}
}
