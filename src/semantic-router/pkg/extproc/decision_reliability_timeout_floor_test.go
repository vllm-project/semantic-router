package extproc

import (
	"testing"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

// A configured timeout below one millisecond must not reach Envoy as 0, the
// disabled value. Longer timeouts retain the existing millisecond truncation.
func TestEnvoyTimeoutHeadersPreserveMilliseconds(t *testing.T) {
	for _, tt := range []struct {
		name, configured, want string
	}{
		{name: "unset"},
		{name: "disabled", configured: "0s", want: "0"},
		{name: "one nanosecond", configured: "1ns", want: "1"},
		{name: "sub-millisecond", configured: "500us", want: "1"},
		{name: "one millisecond", configured: "1ms", want: "1"},
		{name: "fractional milliseconds", configured: "1500us", want: "1"},
		{name: "two milliseconds", configured: "2ms", want: "2"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctx := &RequestContext{VSRSelectedDecision: reliableDecision(config.DecisionReliability{
				TotalTimeout: tt.configured, PerTryTimeout: tt.configured,
			})}
			response := &ext_proc.ProcessingResponse{Response: &ext_proc.ProcessingResponse_RequestBody{
				RequestBody: &ext_proc.BodyResponse{},
			}}
			(&OpenAIRouter{}).addEnvoyReliabilityHeaders(response, ctx)
			got := headerValues(response.GetRequestBody().GetResponse().GetHeaderMutation().GetSetHeaders())
			want := map[string]string{}
			if tt.want != "" {
				want[headers.EnvoyUpstreamRqTimeoutMs] = tt.want
				want[headers.EnvoyUpstreamRqPerTryTimeoutMs] = tt.want
			}
			require.Equal(t, want, got)
		})
	}
}
