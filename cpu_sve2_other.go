//go:build !(linux && arm64)

package exprjit

func hostHasSVE2() bool {
	return false
}
