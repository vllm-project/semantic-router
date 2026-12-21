package extproc

import (
	"strconv"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

// A configured timeout below one millisecond must not reach Envoy as 0, the
// value that disables the timeout it was set to apply.
func TestEnvoyPositiveSubMillisecondTimeoutStaysPositive(t *testing.T) {
	decision := &config.Decision{Reliability: &config.DecisionReliability{
		TotalTimeout: "500us", PerTryTimeout: "500us",
	}}
	got := headerValues(envoyReliabilityHeaders(callReliability(decision), true))
	for _, name := range []string{headers.EnvoyUpstreamRqTimeoutMs, headers.EnvoyUpstreamRqPerTryTimeoutMs} {
		ms, err := strconv.ParseInt(got[name], 10, 64)
		if err != nil || ms <= 0 {
			t.Errorf("%s = %q for configured 500us; want a positive timeout", name, got[name])
		}
	}
}
