package config

import (
	"strings"
	"testing"
)

func TestCallResilienceValidation(t *testing.T) {
	systemone := func(change func(*ModelDeployment)) ModelDeployment {
		d := ModelDeployment{Provider: SystemOneProvider, TimeoutMs: 3000}
		change(&d)
		return d
	}
	for _, tc := range []struct {
		name       string
		deployment ModelDeployment
		want       string
	}{
		{"none", systemone(func(*ModelDeployment) {}), ""},
		{"all set", systemone(func(d *ModelDeployment) {
			d.HedgeAfterMs, d.MaxInFlight, d.MaxInFlightPerKey, d.Breaker = 1200, 4, 2, &DeploymentBreaker{Failures: 3, OpenMs: 5000}
		}), ""},
		{"hedge at the timeout", systemone(func(d *ModelDeployment) { d.HedgeAfterMs = 3000 }), "below the call's timeout"},
		{"hedge above the default timeout", systemone(func(d *ModelDeployment) { d.TimeoutMs, d.HedgeAfterMs = 0, 1500 }), "below the call's timeout"},
		{"negative cap", systemone(func(d *ModelDeployment) { d.MaxInFlight = -1 }), "must not be negative"},
		{"negative per-key cap", systemone(func(d *ModelDeployment) { d.MaxInFlightPerKey = -1 }), "must not be negative"},
		{"breaker without failures", systemone(func(d *ModelDeployment) { d.Breaker = &DeploymentBreaker{} }), "breaker.failures"},
		{"breaker open too long", systemone(func(d *ModelDeployment) { d.Breaker = &DeploymentBreaker{Failures: 1, OpenMs: 700000} }), "breaker.open_ms"},
		{"not systemone", ModelDeployment{Provider: OpenAIChatProvider, MaxInFlight: 2}, "apply to systemone deployments"},
		{"per-key cap not systemone", ModelDeployment{Provider: OpenAIChatProvider, MaxInFlightPerKey: 2}, "apply to systemone deployments"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.deployment.validateCallResilience()
			if tc.want == "" && err != nil {
				t.Fatalf("validateCallResilience() = %v", err)
			}
			if tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)) {
				t.Fatalf("validateCallResilience() = %v, want %q", err, tc.want)
			}
		})
	}
	original := map[string]ModelDeployment{"d": {Breaker: &DeploymentBreaker{Failures: 2}}}
	cloned := cloneModelMap(original)
	cloned["d"].Breaker.Failures = 9
	if original["d"].Breaker.Failures != 2 {
		t.Fatal("a cloned deployment shares its breaker settings")
	}
}
