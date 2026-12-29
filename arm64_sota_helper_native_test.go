//go:build arm64 && !nojit && (unix || windows)

package exprjit

func runARM64NativePair(vp *VerifiedProgram, raw, noNullRaw []byte, fn func(eval func(*EvalInput, *EvalResult) error)) error {
	entry := execEntry{vp: vp}
	if err := entry.mapCode(raw, noNullRaw, nativePageSize()); err != nil {
		return err
	}
	defer entry.release()
	fn(func(in *EvalInput, res *EvalResult) error {
		return evalExecEntry(&entry, in, res)
	})
	return nil
}
