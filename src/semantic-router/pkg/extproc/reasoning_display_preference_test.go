package extproc

import (
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"
)

// A Chat client's reasoning display is a preference: a route to a backend
// whose protocol cannot carry it keeps its model and sends no display, and a
// route to a Messages model asks it to show its thinking.
func TestAReasoningDisplayIsAPreferenceNotAFilter(t *testing.T) {
	h := newServedModelHarness(t)

	chat := h.send(t, "/v1/chat/completions", chatBody("STEADY question", `,"reasoning_display":"summarized"`))
	require.Equal(t, http.StatusOK, chat.status)
	require.Equal(t, []string{"cheap-model"}, chat.called, "the decision's first model still serves")
	require.NotContains(t, chat.bodies[0], "reasoning_display")

	claude := h.send(t, "/v1/chat/completions", chatBody("PLAINMSG question", `,"reasoning_display":"summarized"`))
	require.Equal(t, http.StatusOK, claude.status)
	require.Equal(t, map[string]any{"type": "adaptive", "display": "summarized"}, claude.bodies[0]["thinking"])
}
