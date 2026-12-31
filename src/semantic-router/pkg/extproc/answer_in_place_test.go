package extproc

import (
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// What the Router answers in place of a model's reply is an error of the client's API,
// whichever of its phases finds the reply broken. An SDK looks nowhere else for the message.
func TestAnAnswerInPlaceOfAModelsSpeaksTheClientsProtocol(t *testing.T) {
	questions := map[string]string{
		"/v1/chat/completions": `{"model":"vllm-sr/auto","max_tokens":50,"messages":[{"role":"user","content":"Hi."}]}`,
		"/v1/messages":         `{"model":"vllm-sr/auto","max_tokens":50,"messages":[{"role":"user","content":"Hi."}]}`,
		"/v1/responses":        `{"model":"vllm-sr/auto","max_output_tokens":50,"input":"Hi."}`,
	}
	openAI := `{"error":{"message":%q,"type":"server_error","param":null,"code":%q}}`
	says := map[string]string{
		"/v1/chat/completions": openAI, "/v1/responses": openAI, "/v1/messages": `{"type":"error","error":{"type":"api_error","message":%q}}`,
	}
	const invalid = "The selected model returned an invalid response"
	h := newServedModelHarness(t)
	for name, broken := range map[string]func(w http.ResponseWriter){
		"no JSON":     func(w http.ResponseWriter) { _, _ = io.WriteString(w, "not JSON") },
		"another API": func(w http.ResponseWriter) { _, _ = io.WriteString(w, `{"ok":true}`) },
		"nothing":     func(http.ResponseWriter) {},
		"not what it says": func(w http.ResponseWriter) {
			w.Header().Set("Content-Encoding", "gzip")
			_, _ = io.WriteString(w, "plain")
		},
	} {
		h.backend.answer = func(w http.ResponseWriter, _ *http.Request, _ map[string]any) bool {
			w.Header().Set("Content-Type", "application/json")
			broken(w)
			return true
		}
		for path, question := range questions {
			answer := h.send(t, path, question)
			require.Equal(t, http.StatusBadGateway, answer.status, "%s, %s", name, path)
			want := strings.TrimSuffix(fmt.Sprintf(says[path], invalid, "upstream_invalid_response"), `%!(EXTRA string=upstream_invalid_response)`)
			require.JSONEq(t, want, string(answer.body), "%s, %s", name, path)
			require.Equal(t, "application/json", answer.header.Get("content-type"))
			require.Equal(t, "upstream_invalid_response", answer.record.TerminalReason)
		}
	}
	for format, want := range map[llmprotocol.WireFormat]string{
		llmprotocol.OpenAIChatV1:        `{"error":{"message":"The selected model did not answer in time","type":"server_error","param":null,"code":"upstream_timeout"}}`,
		llmprotocol.AnthropicMessagesV1: `{"type":"error","error":{"type":"timeout_error","message":"The selected model did not answer in time"}}`,
	} {
		ctx := &RequestContext{SourceFormat: format, Headers: map[string]string{}}
		cut := h.router.cutResponseBodyReply(ctx, &upstream.Error{Kind: upstream.KindTimeout, Stage: upstream.StageIdle}).GetImmediateResponse()
		require.Equal(t, http.StatusGatewayTimeout, int(cut.GetStatus().GetCode()))
		require.JSONEq(t, want, string(cut.GetBody()))
	}
}
