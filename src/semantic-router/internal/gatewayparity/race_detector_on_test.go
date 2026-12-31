//go:build race

package gatewayparity

// raceDetector reports a test binary built with -race, in which a sync.Pool drops
// some of what it is given, so that memory is made again and again.
const raceDetector = true
