//go:build !(amd64 && goexperiment.simd)

package exprjit

const avx512SimdBuildEnabled = false

func evalAVX512SimdFast(_ *Program, _ *EvalInput, _ *EvalResult) bool {
	return false
}
