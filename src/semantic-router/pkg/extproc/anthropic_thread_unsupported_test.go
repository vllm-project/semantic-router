package extproc

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/parity"
)

// The ext_proc request-body phase alone answers the same Anthropic body with
// HTTP 400 and the SDK's error envelope, before any backend is selected.
func TestAnthropicThreadIsRefusedByTheExtProcBodyPhase(t *testing.T) {
	router := &OpenAIRouter{}
	ctx := &RequestContext{
		Headers:      map[string]string{},
		SourceFormat: llmprotocol.AnthropicMessagesV1,
	}
	response, err := router.HandleRequestBody(&ext_proc.ProcessingRequest_RequestBody{
		RequestBody: &ext_proc.HttpBody{Body: []byte(
			`{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"thread":{"type":"create"}}`,
		)},
	}, ctx)
	require.NoError(t, err)
	response = router.encodeImmediateResponseForClient(response, ctx)
	immediate := response.GetImmediateResponse()
	require.NotNil(t, immediate)
	require.Equal(t, typev3.StatusCode_BadRequest, immediate.GetStatus().GetCode())
	require.Equal(t, "application/json", immediateHeaderValue(response, "content-type"))
	var decoded struct {
		Type  string `json:"type"`
		Error struct {
			Type    string            `json:"type"`
			Message string            `json:"message"`
			Details map[string]string `json:"details"`
		} `json:"error"`
	}
	require.NoError(t, json.Unmarshal(immediate.GetBody(), &decoded), "%s", immediate.GetBody())
	require.Equal(t, "error", decoded.Type)
	require.Equal(t, "invalid_request_error", decoded.Error.Type)
	require.NotEmpty(t, decoded.Error.Message)
	require.Equal(t, "thread_unsupported_request", decoded.Error.Details["error_code"])
}

func anthropicThreadConfig(apiFormat, provider string) string {
	return `version: v0.5
listeners:
  - name: http-8899
    address: 0.0.0.0
    port: 8899
    timeout: 30s
providers:
  models:
    - name: thread-model
      api_format: ` + apiFormat + `
      backend_refs:
        - name: thread-backend
          endpoint: 127.0.0.1:18100
          protocol: http
          provider: ` + provider + `
recipes:
  - name: default
    decisions:
      - name: default_route
        priority: 10
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: thread-model
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
`
}

// The Anthropic SDK tool runner sends `thread` on its first request. The Router
// refuses it before selecting any backend, with the Anthropic error code that
// makes the SDK retry without `thread` and send the full conversation.
func TestAnthropicMessageThreadIsRefusedBeforeAnyBackend(t *testing.T) {
	for _, backend := range []struct {
		name      string
		apiFormat string
		provider  string
		fixture   llmprotocol.WireFormat
	}{
		{name: "native Anthropic", apiFormat: "messages", provider: "anthropic", fixture: llmprotocol.AnthropicMessagesV1},
		{name: "Chat translation", apiFormat: "chat_completions", provider: "vllm", fixture: llmprotocol.OpenAIChatV1},
	} {
		t.Run(backend.name, func(t *testing.T) {
			cfg, err := config.ParseYAMLBytes([]byte(anthropicThreadConfig(backend.apiFormat, backend.provider)))
			require.NoError(t, err)
			recorder := parity.NewRecorder(newParityRouter(t, cfg), routing.DefaultOptions)
			send := func(body string, upstream *parity.Upstream) *parity.Record {
				t.Helper()
				record := recorder.Run(context.Background(), parity.Case{
					Name: t.Name(),
					Request: parity.CaseRequest{
						Method: "POST", Path: "/v1/messages",
						Headers: [][]string{
							{"content-type", "application/json"},
							{"anthropic-version", "2023-06-01"},
						},
						Body: body,
					},
					Upstream: upstream,
				})
				require.Empty(t, record.Error)
				require.NotNil(t, record.Response)
				return record
			}

			for name, body := range map[string]string{
				"create": `{"model":"vllm-sr/auto","max_tokens":64,"messages":[{"role":"user","content":"hi"}],"thread":{"type":"create"}}`,
				"continue": `{"model":"vllm-sr/auto","max_tokens":64,"messages":[{"role":"user","content":"hi"}],` +
					`"thread":{"type":"continue","previous_message_id":"msg_1"}}`,
				"stream": `{"model":"vllm-sr/auto","max_tokens":64,"stream":true,` +
					`"messages":[{"role":"user","content":"hi"}],"thread":{"type":"create"}}`,
			} {
				t.Run(name, func(t *testing.T) {
					record := send(body, nil)
					require.Nil(t, record.Upstream, "the refused request reached a backend")
					require.Equal(t, http.StatusBadRequest, record.Response.Status)
					var decoded struct {
						Type  string `json:"type"`
						Error struct {
							Type    string            `json:"type"`
							Message string            `json:"message"`
							Details map[string]string `json:"details"`
						} `json:"error"`
					}
					require.NoError(t, json.Unmarshal(record.Response.Body, &decoded), "%s", record.Response.Body)
					require.Equal(t, "error", decoded.Type)
					require.Equal(t, "invalid_request_error", decoded.Error.Type)
					require.NotEmpty(t, decoded.Error.Message)
					require.Equal(t, "thread_unsupported_request", decoded.Error.Details["error_code"])
				})
			}

			plain := send(`{"model":"vllm-sr/auto","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`,
				&parity.Upstream{
					Status:  http.StatusOK,
					Headers: [][]string{{"content-type", "application/json"}},
					Body:    string(extProcResponseFixture(backend.fixture)),
				})
			require.NotNil(t, plain.Upstream, "a request without thread must still reach the backend")
			require.Equal(t, http.StatusOK, plain.Response.Status, "%s", plain.Response.Body)
			require.NotContains(t, strings.ToLower(string(plain.Upstream.Body)), `"thread"`)
			var response struct {
				Type    string `json:"type"`
				Content []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"content"`
			}
			require.NoError(t, json.Unmarshal(plain.Response.Body, &response), "%s", plain.Response.Body)
			require.Equal(t, "message", response.Type)
			require.Len(t, response.Content, 1)
			require.Equal(t, "hello", response.Content[0].Text)
		})
	}
}
