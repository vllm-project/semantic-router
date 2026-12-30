package extproc

import (
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

// wholeQuestions are a request for a whole answer in each client API.
var wholeQuestions = map[string]string{
	"/v1/chat/completions": `{"model":"vllm-sr/auto","max_tokens":50,"messages":[{"role":"user","content":%q}]}`,
	"/v1/messages":         `{"model":"vllm-sr/auto","max_tokens":50,"stream":false,"messages":[{"role":"user","content":%q}]}`,
	"/v1/responses":        `{"model":"vllm-sr/auto","max_output_tokens":50,"input":%q}`,
}

// thenPlain makes cheap-model, which answers whole, the last of the slow decisions, and
// gives it settings of its own.
func thenPlain(settings string) func(string) string {
	return func(document string) string {
		document = strings.ReplaceAll(document, "{model: stream-model}]\n", "{model: cheap-model}]\n")
		return strings.Replace(document, "      provider_model_id: cheap-model\n", "      provider_model_id: cheap-model\n"+settings, 1)
	}
}

// A backend sends a whole answer when it has written all of it, so a model that writes for
// longer than its first-byte timeout looked like one that stalls. It is asked for a stream
// now, which tells the two apart, and the client gets the answer whole.
func TestAWholeAnswerTakesItsTime(t *testing.T) {
	for path, question := range wholeQuestions {
		t.Run(path, func(t *testing.T) {
			h := newServedModelHarness(t)
			for text, called := range map[string][]string{"MUSINGSTREAM question": {"musing-model"}, "FAILOVER question": {"fail-model", "musing-model"}} {
				if called[0] == "fail-model" {
					h.load(t, func(document string) string {
						return strings.Replace(document, "{model: fail-model}, {model: cheap-model}", "{model: fail-model}, {model: musing-model}", 1)
					})
				}
				answer := h.send(t, path, fmt.Sprintf(question, text))
				require.Equal(t, called, answer.called, text)
				require.Equal(t, http.StatusOK, answer.status)
				require.Equal(t, "application/json", answer.header.Get("content-type"))
				require.True(t, gjson.ValidBytes(answer.body), "%s", answer.body)
				require.Contains(t, string(answer.body), "ok from musing-model")
				require.Equal(t, true, answer.bodies[len(answer.bodies)-1]["stream"])
				require.Equal(t, "musing-model", answer.record.SelectedModel)
				require.False(t, answer.record.Streaming)
				require.Equal(t, 20, *answer.record.PromptTokens)
				require.Equal(t, 5, *answer.record.CompletionTokens)
			}
		})
	}
}

// A model that has written nothing when its first-byte timeout is over is left for the
// next, as when the client streams.
func TestAWholeAnswerThatStallsFallsOver(t *testing.T) {
	for path, question := range wholeQuestions {
		h := newServedModelHarness(t, thenPlain(""))
		for text, called := range map[string][]string{
			"STALLSTREAM question":    {"stall-model", "cheap-model"},
			"STALLCANDIDATE question": {"fail-model", "stall-model", "cheap-model"},
		} {
			start := time.Now()
			answer := h.send(t, path, fmt.Sprintf(question, text))
			require.Less(t, time.Since(start), 5*time.Second, "the request waited out the stalled model")
			require.Equal(t, called, answer.called, "%s, %s", path, text)
			require.Equal(t, http.StatusOK, answer.status)
			require.Contains(t, string(answer.body), "ok from cheap-model")
			require.Equal(t, true, answer.bodies[len(answer.bodies)-1]["stream"], "a model that takes over has a deadline to start")
		}
	}
}

// A model that takes over has per_attempt_timeout to start its answer, not to have written
// all of it, also for a client that doesn't stream. One that stalls is left as before.
func TestAModelThatTakesOverHasItsTime(t *testing.T) {
	h := newServedModelHarness(t, thenPlain(""), func(document string) string {
		document = strings.ReplaceAll(document, "      reliability: {first_byte_timeout: 300ms}\n", "")
		document = strings.Replace(document, "[{model: fail-model}, {model: cheap-model}]", "[{model: fail-model}, {model: musing-model}]", 1)
		return strings.NewReplacer("max_attempts: 2}", "max_attempts: 2, per_attempt_timeout: 300ms}", "max_attempts: 3}", "max_attempts: 3, per_attempt_timeout: 300ms}").Replace(document)
	})
	h.backend.answer = func(w http.ResponseWriter, _ *http.Request, body map[string]any) bool {
		if body["model"] != "musing-model" || body["stream"] == true {
			return false
		}
		time.Sleep(600 * time.Millisecond) // for as long as it writes
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"c","object":"chat.completion","created":1,"model":"musing-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok from musing-model"},"finish_reason":"stop"}]}`))
		return true
	}
	for path, question := range wholeQuestions {
		for _, tc := range []struct {
			text   string
			called []string
		}{
			{"FAILOVER question", []string{"fail-model", "musing-model"}},
			{"STALLCANDIDATE question", []string{"fail-model", "stall-model", "cheap-model"}},
			{"STEADY question", []string{"cheap-model"}},
		} {
			start := time.Now()
			answer := h.send(t, path, fmt.Sprintf(question, tc.text))
			require.Equal(t, http.StatusOK, answer.status, "%s, %s: %s", path, tc.text, answer.body)
			require.Equal(t, tc.called, answer.called, "%s, %s", path, tc.text)
			require.Less(t, time.Since(start), 5*time.Second)
			require.Contains(t, string(answer.body), "ok from "+tc.called[len(tc.called)-1])
			require.NotContains(t, answer.bodies[0], "stream", "the first model has no timeout for its first byte")
		}
	}
}

// A gateway that waits for its model keeps the connection alive with lines that say
// nothing. None of them starts an answer, for a client that streams or for one that
// doesn't.
func TestLinesThatSayNothingStartNoAnswer(t *testing.T) {
	for name, line := range map[string]string{
		"a comment":              ": keep-alive",
		"an empty line":          "",
		"an empty chunk":         `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"stall-model","choices":[]}`,
		"a role":                 `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"stall-model","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}`,
		"a delta without a word": `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"stall-model","choices":[{"index":0,"delta":{},"finish_reason":null}],"usage":null}`,
	} {
		for _, stream := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s, streamed %t", name, stream), func(t *testing.T) {
				h := newServedModelHarness(t, thenPlain("      reliability: {first_byte_timeout: 5s}\n"))
				h.backend.answer = func(w http.ResponseWriter, r *http.Request, body map[string]any) bool {
					w.Header().Set("Content-Type", "text/event-stream")
					if body["model"] != "stall-model" {
						writeChatStream(w, r, "cheap-model", chatStreamDelta{delta: `{"content":"ok from cheap-model"}`})
						return true
					}
					for range 100 { // each comes before the timeout, and they go on for longer
						_, _ = fmt.Fprint(w, line, "\n\n")
						w.(http.Flusher).Flush()
						select {
						case <-time.After(50 * time.Millisecond):
						case <-r.Context().Done():
							return true
						}
					}
					return true
				}
				start := time.Now()
				answer := h.send(t, "/v1/chat/completions", strings.Replace(streamedQuestion("STALLSTREAM question"), `"stream":true`, fmt.Sprintf(`"stream":%t`, stream), 1))
				require.Less(t, time.Since(start), 3*time.Second)
				require.Equal(t, []string{"stall-model", "cheap-model"}, answer.called)
				require.Equal(t, http.StatusOK, answer.status)
				require.Contains(t, string(answer.body), "ok from cheap-model")
				require.Equal(t, stream, strings.HasPrefix(string(answer.body), "data: "), "a client gets what it asked for")
			})
		}
	}
}

// A backend that answers whole though it is asked for a stream is taken at its word, and
// so is one that refuses to stream.
func TestABackendWithoutStreamsAnswersWhole(t *testing.T) {
	h := newServedModelHarness(t, thenPlain("      reliability: {first_byte_timeout: 5s}\n"))
	answer := h.send(t, "/v1/messages", fmt.Sprintf(wholeQuestions["/v1/messages"], "STEADY question"))
	require.Equal(t, []string{"cheap-model"}, answer.called)
	require.Equal(t, true, answer.bodies[0]["stream"])
	require.Contains(t, string(answer.body), "ok from cheap-model")

	h.backend.answer = func(w http.ResponseWriter, _ *http.Request, _ map[string]any) bool {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"this model doesn't stream","type":"invalid_request_error"}}`))
		return true
	}
	answer = h.send(t, "/v1/messages", fmt.Sprintf(wholeQuestions["/v1/messages"], "STEADY question"))
	require.Equal(t, []string{"cheap-model"}, answer.called)
	require.Equal(t, http.StatusBadRequest, answer.status)
	require.Contains(t, string(answer.body), "this model doesn't stream")
}

// What the provider charged is in the last event of a stream, and a whole answer keeps it.
func TestAWholeAnswerKeepsWhatItCost(t *testing.T) {
	h := newServedModelHarness(t, thenPlain("      reliability: {first_byte_timeout: 5s}\n"))
	h.backend.answer = func(w http.ResponseWriter, _ *http.Request, body map[string]any) bool {
		require.Equal(t, map[string]any{"include_usage": true}, body["stream_options"])
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte(`data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"cheap-model","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi."},"finish_reason":"stop"}]}

data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"cheap-model","choices":[],"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25,"total_cost":0.0125}}

data: [DONE]

`))
		return true
	}
	for path, question := range wholeQuestions {
		answer := h.send(t, path, fmt.Sprintf(question, "STEADY question"))
		require.Equal(t, http.StatusOK, answer.status, "%s", answer.body)
		require.InDelta(t, 0.0125, *answer.record.ActualCost, 1e-9, path)
		require.InDelta(t, 0.0125, gjson.GetBytes(answer.body, "usage.total_cost").Float(), 1e-9, "%s: %s", path, answer.body)
	}
}

// Counting tokens asks for no answer, so there is nothing to stream.
func TestCountingTokensIsNotAskedForAsAStream(t *testing.T) {
	h := newServedModelHarness(t, func(document string) string {
		return strings.Replace(document, "      provider_model_id: plain-msg\n", "      provider_model_id: plain-msg\n      reliability: {first_byte_timeout: 5s}\n", 1)
	})
	h.backend.answer = func(w http.ResponseWriter, _ *http.Request, _ map[string]any) bool {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"input_tokens":7}`))
		return true
	}
	answer := h.exchange(t, "/v1/messages/count_tokens", `{"model":"plain-msg","messages":[{"role":"user","content":"Hi."}]}`)
	require.Equal(t, http.StatusOK, answer.status)
	require.Len(t, answer.bodies, 1)
	require.NotContains(t, answer.bodies[0], "stream")
}
