//go:build arm64 && !goexperiment.simd

package exprjit

import (
	"runtime"

	"golang.org/x/sys/cpu"
)

func detectHostCPUFeatures() CPUFeatures {
	return CPUFeatures{
		Arch:   "arm64",
		ASIMD:  runtime.GOOS == "darwin" || cpu.ARM64.HasASIMD,
		PMULL:  cpu.ARM64.HasPMULL,
		Source: "x/sys/cpu",
	}
}
