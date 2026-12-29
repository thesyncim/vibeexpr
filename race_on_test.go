//go:build race

package exprjit

const raceEnabled = true

func scaleRaceIters(full int) int {
	if full < 8 {
		return full
	}
	return full / 8
}
