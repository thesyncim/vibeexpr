//go:build !race

package exprjit

const raceEnabled = false

func scaleRaceIters(full int) int { return full }
