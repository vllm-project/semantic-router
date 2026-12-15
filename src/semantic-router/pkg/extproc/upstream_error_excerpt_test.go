package extproc

import (
	"context"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// lengthRefusalOfSize is an OpenAI context_length_exceeded error whose whole
// body is size bytes, its code ahead of a long message.
func lengthRefusalOfSize(t *testing.T, size int) []byte {
	t.Helper()
	head := `{"error":{"code":"context_length_exceeded","type":"invalid_request_error","param":"messages","message":"`
	tail := `"}}`
	require.Greater(t, size, len(head)+len(tail))
	return []byte(head + strings.Repeat("x", size-len(head)-len(tail)) + tail)
}

// excerpt is what the native gateway hands the fallback of a failed reply:
// at most maxFailedReplyExcerptBytes of its body.
func excerpt(body []byte) []byte {
	return body[:min(len(body), maxFailedReplyExcerptBytes)]
}

// A backend's length refusal goes on to a wider window when its body is
// longer than the excerpt the fallback reads of it (#7982).
func TestNativeFallbackReadsALengthRefusalPastTheExcerptBound(t *testing.T) {
	for _, size := range []int{1228, maxFailedReplyExcerptBytes, maxFailedReplyExcerptBytes + 1, 73932} {
		session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
		step, err := session.Fallback().Next(context.Background(),
			failedWith(http.StatusBadRequest, string(excerpt(lengthRefusalOfSize(t, size)))))
		require.NoError(t, err, "size %d", size)
		require.NotNil(t, step.Call, "size %d: the refusal did not reach the candidate", size)
		require.Equal(t, "model-fallback-1", step.Call.Route)
		require.True(t, session.ctx.FallbackRecord.Attempts[0].ContextLengthExceeded, "size %d", size)
	}
}

func TestRefusedForLengthFromAnExcerpt(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	long := strings.Repeat("x", maxFailedReplyExcerptBytes)
	cut := func(body string) []byte { return excerpt([]byte(body)) }

	tests := []struct {
		name   string
		format llmprotocol.WireFormat
		status int
		body   []byte
		want   bool
	}{
		{
			"code ahead of the cut", llmprotocol.OpenAIChatV1, http.StatusBadRequest,
			cut(`{"error":{"code":"context_length_exceeded","message":"` + long + `"}}`), true,
		},
		{
			"vLLM input_tokens param ahead of the cut", llmprotocol.OpenAIChatV1, http.StatusBadRequest,
			cut(`{"error":{"type":"BadRequestError","param":"input_tokens","code":400,"message":"` + long + `"}}`), true,
		},
		{
			"legacy flat vLLM error", llmprotocol.OpenAIChatV1, http.StatusBadRequest,
			cut(`{"object":"error","code":"context_length_exceeded","message":"` + long + `"}`), true,
		},
		{
			"Anthropic prompt too long ahead of the cut", llmprotocol.AnthropicMessagesV1, http.StatusBadRequest,
			cut(`{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 250000 tokens > 200000 maximum"},"request_id":"` + long + `"}`), true,
		},
		{
			"code cut short", llmprotocol.OpenAIChatV1, http.StatusBadRequest,
			cut(`{"error":{"message":"` + long + `","code":"context_length_exceeded"}}`), false,
		},
		{
			"another error cut short", llmprotocol.OpenAIChatV1, http.StatusBadRequest,
			cut(`{"error":{"code":"invalid_value","param":"temperature","message":"` + long + `"}}`), false,
		},
		{
			"code under another member", llmprotocol.OpenAIChatV1, http.StatusBadRequest,
			cut(`{"detail":{"code":"context_length_exceeded"},"error":{"message":"` + long + `"}}`), false,
		},
		{
			"flat code without the error object marker", llmprotocol.OpenAIChatV1, http.StatusBadRequest,
			cut(`{"code":"context_length_exceeded","message":"` + long + `"}`), false,
		},
		{
			"status outside 400 and 413", llmprotocol.OpenAIChatV1, http.StatusServiceUnavailable,
			cut(`{"error":{"code":"context_length_exceeded","message":"` + long + `"}}`), false,
		},
		{
			"complete body that is not JSON", llmprotocol.OpenAIChatV1, http.StatusBadRequest,
			[]byte(`{"error":{"code":"context_length_exceeded",}}`), false,
		},
		{
			"plain text", llmprotocol.OpenAIChatV1, http.StatusBadRequest,
			cut("context_length_exceeded " + long), false,
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			require.Equal(t, test.want, router.refusedForLength(test.format, test.status, test.body))
		})
	}
}
