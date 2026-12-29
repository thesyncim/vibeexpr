//go:build race

package exprjit

import "testing"

const raceEnabled = true

func scaleRaceIters(full int) int {
	if full < 8 {
		return full
	}
	if testing.Short() {
		return max(full/16, 1)
	}
	return max(full/8, 1)
}
