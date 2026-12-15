package sessionpolicy

import (
	"encoding/json"
	"fmt"
	"os"
)

// Priors are the base success rates the policy starts from: the chance an
// instruction succeeds first time at a step, by the step's place on its
// ladder and the instruction's complexity, as a bench measures them. A file
// names its calibration, and a config that names another refuses it.
type Priors struct {
	CalibrationID string `json:"calibration_id"`
	// Success is by place (bottom, middle, top) and complexity (easy,
	// medium, hard).
	Success map[string]map[string]float64 `json:"success"`
}

// The places of a step on its ladder.
const (
	PlaceBottom = "bottom"
	PlaceMiddle = "middle"
	PlaceTop    = "top"
)

// DefaultPriors are placeholder rates, ordered as a bench finds them, for a
// policy that observes until its deployment's own file replaces them.
func DefaultPriors() Priors {
	return Priors{
		CalibrationID: "placeholder@0",
		Success: map[string]map[string]float64{
			PlaceBottom: {"easy": 0.95, "medium": 0.75, "hard": 0.45},
			PlaceMiddle: {"easy": 0.96, "medium": 0.88, "hard": 0.70},
			PlaceTop:    {"easy": 0.97, "medium": 0.93, "hard": 0.85},
		},
	}
}

// LoadPriors reads a priors file and checks it is the calibration the
// config names.
func LoadPriors(path, calibrationID string) (Priors, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Priors{}, err
	}
	var priors Priors
	if err := json.Unmarshal(data, &priors); err != nil {
		return Priors{}, fmt.Errorf("%s: %w", path, err)
	}
	if priors.CalibrationID == "" || priors.CalibrationID != calibrationID {
		return Priors{}, fmt.Errorf("%s is calibration %q, not %q", path, priors.CalibrationID, calibrationID)
	}
	for _, place := range []string{PlaceBottom, PlaceMiddle, PlaceTop} {
		for _, complexity := range []string{"easy", "medium", "hard"} {
			rate, ok := priors.Success[place][complexity]
			if !ok || rate <= 0 || rate >= 1 {
				return Priors{}, fmt.Errorf("%s: success.%s.%s must be within (0, 1)", path, place, complexity)
			}
		}
	}
	return priors, nil
}

// rate is the base success rate at a place for a complexity, the medium
// rate for a complexity the priors do not list.
func (p Priors) rate(place, complexity string) float64 {
	rates := p.Success[place]
	if rate, ok := rates[complexity]; ok {
		return rate
	}
	return rates["medium"]
}

// placeOf is a rung's place on a ladder of rungs 0 to top.
func placeOf(rung, top int) string {
	switch {
	case top <= 0 || rung*3 < top:
		return PlaceBottom
	case rung*3 >= 2*top:
		return PlaceTop
	}
	return PlaceMiddle
}
