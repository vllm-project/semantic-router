package extproc

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
)

// A whole client answer may be built from a backend stream when the model
// has a first-byte timeout. Keep its terminal audio token detail too.
func TestWholeChatAudioUsageFromBackendStream(t *testing.T) {
	for _, tc := range []struct {
		name, detail string
		count        int64
		known        bool
	}{
		{"positive", `,"audio_tokens":3`, 3, true},
		{"zero", `,"audio_tokens":0`, 0, true},
		{"omitted", "", 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			h := newServedModelHarness(t, thenPlain("      reliability: {first_byte_timeout: 5s}\n"))
			h.backend.answer = func(w http.ResponseWriter, _ *http.Request, body map[string]any) bool {
				require.Equal(t, true, body["stream"])
				require.Equal(t, map[string]any{"include_usage": true}, body["stream_options"])
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprint(w, `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"cheap-model","choices":[{"index":0,"delta":{"role":"assistant","content":"Hi."},"finish_reason":"stop"}]}`+"\n\n"+`data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"cheap-model","choices":[],"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25,"completion_tokens_details":{"reasoning_tokens":1`+tc.detail+`}}}`+"\n\ndata: [DONE]\n\n")
				return true
			}
			for _, path := range []string{"/v1/chat/completions", "/v1/responses", "/v1/messages"} {
				t.Run(path, func(t *testing.T) {
					req := fmt.Sprintf(wholeQuestions[path], "STEADY question "+tc.name)
					answer := h.send(t, path, req)
					require.Equal(t, http.StatusOK, answer.status, "%s", answer.body)
					require.Equal(t, "application/json", answer.header.Get("content-type"))
					require.Equal(t, []string{"cheap-model"}, answer.called)
					require.False(t, answer.record.Streaming)
					require.Equal(t, 5, *answer.record.CompletionTokens)
					warnings := answer.header.Get("x-vsr-warnings")
					if path == "/v1/chat/completions" {
						audio := gjson.GetBytes(answer.body, "usage.completion_tokens_details.audio_tokens")
						require.Equal(t, tc.known, audio.Exists(), "%s", answer.body)
						if tc.known {
							require.Equal(t, tc.count, audio.Int())
						}
						require.EqualValues(t, 5, gjson.GetBytes(answer.body, "usage.completion_tokens").Int())
						require.EqualValues(t, 25, gjson.GetBytes(answer.body, "usage.total_tokens").Int())
					} else {
						require.NotContains(t, string(answer.body), `"audio_tokens"`)
					}
					require.Equal(t, path != "/v1/chat/completions" && tc.known && tc.count > 0, strings.Contains(warnings, "completion_tokens_details.audio_tokens"), "warnings=%s body=%s", warnings, answer.body)
				})
			}
		})
	}
}
