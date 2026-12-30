package extproc

import (
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// A fallback that answers names the model that failed and its status: in
// x-vsr-warnings to every client and in x-vsr-trace to a caller allowed it,
// beside the model that answered. A chain whose models all failed names each
// in x-vsr-warnings.
func TestAFallbackNamesTheModelThatFailed(t *testing.T) {
	h := newServedModelHarness(t, withDebugHeaders)
	answer := h.send(t, "/v1/chat/completions", chatBody("FAILOVER question", ""), routing.HeaderField{Name: headers.VSRDebug, Value: "true"})
	require.Equal(t, http.StatusOK, answer.status)
	require.Equal(t, headers.ResponsePathFallback, answer.header.Get(headers.VSRResponsePath))
	require.Equal(t, "cheap-model", answer.header.Get(headers.VSRSelectedModel))
	require.Equal(t, `fallback;model="fail-model";status=503`, answer.header.Get(headers.VSRWarnings))
	trace := traceMembersOf(t, answer.header.Get(headers.VSRTrace))
	require.Equal(t, "2", trace[headers.TraceFallbackAttempts])
	require.Equal(t, `("fail-model";status=503)`, trace[headers.TraceFallbackFrom])

	plain := h.send(t, "/v1/chat/completions", chatBody("plain question", ""))
	require.Empty(t, plain.header.Get(headers.VSRWarnings), "a response no fallback served carries no fallback warning")

	failed := h.send(t, "/v1/chat/completions", chatBody("ALLFAIL question", ""))
	require.Equal(t, http.StatusServiceUnavailable, failed.status)
	require.Equal(t, []string{"fail-model", "fail-model"}, failed.called)
	require.Equal(t, `fallback;model="fail-model";status=503, fallback;model="fail-msg";status=503`, failed.header.Get(headers.VSRWarnings))
}

// An upstream error whose body the client's protocol cannot carry, such as
// the empty 500 a gateway answered, reaches the client with its status and
// says what came back.
func TestAnEmptyUpstreamErrorSaysSo(t *testing.T) {
	h := newServedModelHarness(t, withHeldLadder)
	question := "TOPTASK " + failingTurnMarker("flaky-model")
	for path, body := range map[string]string{
		"/v1/messages":         `{"model":"vllm-sr/auto","max_tokens":50,"messages":[{"role":"user","content":"` + question + `"}]}`,
		"/v1/chat/completions": chatBody(question, ""),
	} {
		answer := h.send(t, path, body)
		require.Equal(t, http.StatusInternalServerError, answer.status, path)
		require.Contains(t, string(answer.body), "the model service answered HTTP 500 with an empty body", path)
	}
}
