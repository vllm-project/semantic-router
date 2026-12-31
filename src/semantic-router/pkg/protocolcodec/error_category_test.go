package protocolcodec

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A provider that names no type tells by its code whose fault an error is. One that
// nobody knows is taken for the provider's own.
func TestAnErrorsCodeSaysWhoseItIs(t *testing.T) {
	for code, want := range map[string]llmprotocol.ErrorCategory{
		"invalid_prompt":          llmprotocol.ErrorInvalidRequest,
		"context_length_exceeded": llmprotocol.ErrorInvalidRequest,
		"rate_limit_exceeded":     llmprotocol.ErrorRateLimited,
		"insufficient_quota":      llmprotocol.ErrorRateLimited,
		"server_error":            llmprotocol.ErrorUpstreamUnavailable,
		"a_new_one":               llmprotocol.ErrorUpstreamUnavailable,
	} {
		if got := decodeProviderErrorCategory("", code); got != want {
			t.Errorf("%s is %s, want %s", code, got, want)
		}
	}
}
