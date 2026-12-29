//go:build !race

package exprjit

import "testing"

const raceEnabled = false

func scaleRaceIters(full int) int {
	if full < 8 {
		return full
	}
	if testing.Short() {
		return max(full/8, 1)
	}
	return full
}
