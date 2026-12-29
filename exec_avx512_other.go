//go:build !(amd64 && goexperiment.simd)

package exprjit

func evalAVX512SimdFast(_ *Program, _ *EvalInput, _ *EvalResult) bool {
	return false
}
