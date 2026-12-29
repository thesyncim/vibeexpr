//go:build !amd64 && !arm64

package exprjit

import "runtime"

func detectHostCPUFeatures() CPUFeatures {
	return CPUFeatures{
		Arch:   runtime.GOARCH,
		Source: "portable",
	}
}
