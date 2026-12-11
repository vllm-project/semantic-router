package extproc

import (
	"fmt"
	"net/http"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

type chatStreamDelta struct {
	after time.Duration
	delta string
}

// writeChatStream streams a Chat answer as an on-prem model server does: a
// chunk with the role and empty content, then each delta after its pause,
// then the finish, usage and [DONE]. It stops when the caller goes away.
func writeChatStream(w http.ResponseWriter, r *http.Request, model string, deltas ...chatStreamDelta) {
	w.Header().Set("Content-Type", "text/event-stream")
	chunk := func(delta, finish string) {
		_, _ = fmt.Fprintf(w, `data: {"id":"chat-1","object":"chat.completion.chunk","created":1,"model":%q,"choices":[{"index":0,"delta":%s,"finish_reason":%s}]}`+"\n\n",
			model, delta, finish)
		w.(http.Flusher).Flush()
	}
	chunk(`{"role":"assistant","content":""}`, "null")
	for _, next := range deltas {
		select {
		case <-time.After(next.after):
		case <-r.Context().Done():
			return
		}
		chunk(next.delta, "null")
	}
	chunk(`{}`, `"stop"`)
	_, _ = fmt.Fprintf(w, `data: {"id":"chat-1","object":"chat.completion.chunk","created":1,"model":%q,"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25}}`+"\n\ndata: [DONE]\n\n", model)
}

func streamedQuestion(text string) string {
	return `{"model":"vllm-sr/auto","max_tokens":50,"stream":true,"messages":[{"role":"user","content":"` + text + `"}]}`
}

// A model that opens its stream with a role and an empty chunk and then
// stalls has not started its answer: within its first-byte timeout the
// request falls over to the next candidate, and the client, a Chat or a
// Messages one, receives only the candidate's answer.
func TestAStreamThatStallsAfterItsRoleFallsOver(t *testing.T) {
	for _, path := range []string{"/v1/chat/completions", "/v1/messages"} {
		t.Run(path, func(t *testing.T) {
			h := newServedModelHarness(t)
			start := time.Now()
			answer := h.send(t, path, streamedQuestion("STALLSTREAM question"))
			require.Less(t, time.Since(start), 5*time.Second, "the request waited out the stalled stream")
			require.Equal(t, []string{"stall-model", "stream-model"}, answer.called)
			require.Equal(t, http.StatusOK, answer.status)
			require.Contains(t, string(answer.body), "ok from stream-model")
			require.NotContains(t, string(answer.body), "stall-model", "the stalled stream's opening reached the client")
			require.Equal(t, "stream-model", answer.record.SelectedModel)
		})
	}
}

// A fallback candidate's stream is read the same way: one that stalls after
// its role gives the request to the next candidate.
func TestACandidateThatStallsAfterItsRoleFallsOver(t *testing.T) {
	h := newServedModelHarness(t)
	start := time.Now()
	answer := h.send(t, "/v1/chat/completions", streamedQuestion("STALLCANDIDATE question"))
	require.Less(t, time.Since(start), 5*time.Second, "the request waited out the stalled candidate")
	require.Equal(t, []string{"fail-model", "stall-model", "stream-model"}, answer.called)
	require.Equal(t, http.StatusOK, answer.status)
	require.Contains(t, string(answer.body), "ok from stream-model")
	require.Equal(t, "stream-model", answer.record.SelectedModel)
}

// Reasoning starts an answer: a model that reasons past its first-byte
// timeout before its text keeps the request.
func TestAStreamThatReasonsFirstKeepsTheRequest(t *testing.T) {
	h := newServedModelHarness(t)
	answer := h.send(t, "/v1/chat/completions", streamedQuestion("MUSINGSTREAM question"))
	require.Equal(t, []string{"musing-model"}, answer.called)
	require.Equal(t, http.StatusOK, answer.status)
	require.Contains(t, string(answer.body), "ok from musing-model")
	require.Contains(t, string(answer.body), "Checking the question.")
	require.Equal(t, "musing-model", answer.record.SelectedModel)
}
