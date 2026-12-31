//go:build linux && arm64

package exprjit

import "golang.org/x/sys/cpu"

func hostHasSVE2() bool {
	return cpu.ARM64.HasSVE2
}
