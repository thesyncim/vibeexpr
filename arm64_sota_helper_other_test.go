//go:build !(arm64 && !nojit && (unix || windows))

package exprjit

func runARM64NativePair(_ *VerifiedProgram, _, _ []byte, _ func(eval func(*EvalInput, *EvalResult) error)) error {
	return nil
}
