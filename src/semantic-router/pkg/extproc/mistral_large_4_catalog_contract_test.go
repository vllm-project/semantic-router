package extproc

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"testing"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/authz"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/entropy"
)

func mistralLarge4CatalogConfig(control string) []byte {
	return []byte(fmt.Sprintf(`version: v0.5
providers:
  models:
    - name: routed
      catalog: mistral/mistral-large-4
      api_format: %s
      backend_refs: [{name: primary, provider: mistral, api_key: fixture-key}]
recipes:
  - name: default
    decisions:
      - name: route
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: routed, %s}]
`, config.APIFormatChatCompletions, control))
}

func TestMistralLarge4CatalogRequest(t *testing.T) {
	for _, level := range []string{"default", "low", "medium", "high"} {
		t.Run(level, func(t *testing.T) {
			control := "use_reasoning: true"
			wantLevel := level
			if level == "default" {
				wantLevel = "high"
			} else {
				control += ", reasoning_effort: " + level
			}
			cfg, err := config.ParseYAMLBytes(mistralLarge4CatalogConfig(control))
			require.NoError(t, err)
			decision := cfg.GetDecisionByName("route")
			require.NotNil(t, decision)
			router := &OpenAIRouter{
				Config:             cfg,
				CredentialResolver: authz.NewCredentialResolver(authz.NewStaticConfigProvider(cfg)),
			}
			ctx := routingTestContext(llmprotocol.OpenAIChatV1, nil)
			ctx.VSRSelectedDecision = decision
			request, immediate := router.prepareProtocolRequest([]byte(`{"model":"routed","messages":[{"role":"user","content":"Hello"}]}`), ctx)
			require.Nil(t, immediate)
			response, err := router.handleEntrypointModelRouting(request, "routed", decision.Name,
				entropy.ReasoningDecision{UseReasoning: true}, "routed", ctx)
			require.NoError(t, err)
			require.Nil(t, response.GetImmediateResponse())
			outbound := response.GetRequestBody().GetResponse()
			require.NotNil(t, outbound)
			headers := headerValuesByName(outbound.GetHeaderMutation().GetSetHeaders())
			body := unmarshalReasoningRequest(t, outbound.GetBodyMutation().GetBody())
			require.Equal(t, "mistral-large-4-0", body["model"])
			require.Equal(t, "Bearer fixture-key", headers["Authorization"])
			require.Equal(t, "/v1/chat/completions", headers[":path"])
			require.Equal(t, map[string]any{"reasoning_effort": wantLevel}, providerReasoningControls(body))
		})
	}
}

func TestMistralLarge4CatalogRejectsUnsupportedReasoning(t *testing.T) {
	for _, tc := range []struct{ control, wantErr string }{
		{"use_reasoning: false", "always-on reasoning family"},
		{"use_reasoning: true, reasoning_effort: none", `reasoning_effort "none" is not supported`},
		{"use_reasoning: true, reasoning_effort: minimal", `reasoning_effort "minimal" is not supported`},
		{"use_reasoning: true, reasoning_effort: xhigh", `reasoning_effort "xhigh" is not supported`},
		{"use_reasoning: true, reasoning_effort: max", `reasoning_effort "max" is not supported`},
	} {
		t.Run(tc.control, func(t *testing.T) {
			_, err := config.ParseYAMLBytes(mistralLarge4CatalogConfig(tc.control))
			require.ErrorContains(t, err, tc.wantErr)
		})
	}
}

func TestMistralLarge4CatalogResponseRoundTrip(t *testing.T) {
	cfg, err := config.ParseYAMLBytes(mistralLarge4CatalogConfig("use_reasoning: true"))
	require.NoError(t, err)
	decision := cfg.GetDecisionByName("route")
	require.NotNil(t, decision)

	newRoutedContext := func(t *testing.T) (*OpenAIRouter, *RequestContext) {
		t.Helper()
		router := &OpenAIRouter{
			Config:             cfg,
			CredentialResolver: authz.NewCredentialResolver(authz.NewStaticConfigProvider(cfg)),
		}
		ctx := routingTestContext(llmprotocol.OpenAIChatV1, nil)
		ctx.VSRSelectedDecision = decision
		request, immediate := router.prepareProtocolRequest(
			[]byte(`{"model":"routed","messages":[{"role":"user","content":"What is 2 + 2?"}]}`), ctx,
		)
		require.Nil(t, immediate)
		reqResp, reqErr := router.handleEntrypointModelRouting(
			request, "routed", decision.Name, entropy.ReasoningDecision{UseReasoning: true}, "routed", ctx,
		)
		require.NoError(t, reqErr)
		require.Nil(t, reqResp.GetImmediateResponse())
		return router, ctx
	}

	sendUpstream200 := func(t *testing.T, router *OpenAIRouter, ctx *RequestContext, body []byte) (*ext_proc.ProcessingResponse, *ext_proc.ProcessingResponse) {
		t.Helper()
		hdrResp, hdrErr := router.handleResponseHeaders(&ext_proc.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &ext_proc.HttpHeaders{
				Headers: &core.HeaderMap{Headers: []*core.HeaderValue{
					{Key: ":status", Value: "200"},
					{Key: "content-type", Value: "application/json"},
					{Key: "content-length", Value: strconv.Itoa(len(body))},
				}},
			},
		}, ctx)
		require.NoError(t, hdrErr)
		require.Nil(t, hdrResp.GetImmediateResponse())

		bodyResp, bodyErr := router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
			ResponseBody: &ext_proc.HttpBody{Body: body, EndOfStream: true},
		}, ctx)
		require.NoError(t, bodyErr)
		return hdrResp, bodyResp
	}

	t.Run("plain string content reaches client", func(t *testing.T) {
		router, ctx := newRoutedContext(t)
		upstream := []byte(`{"id":"cmpl-plain","object":"chat.completion","created":1791279240,"model":"mistral-large-4-0","choices":[{"index":0,"message":{"role":"assistant","content":"4"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}`)

		_, bodyResp := sendUpstream200(t, router, ctx, upstream)
		require.Nil(t, bodyResp.GetImmediateResponse())
		require.NotNil(t, bodyResp.GetResponseBody())
		require.Nil(t, bodyResp.GetResponseBody().GetResponse().GetBodyMutation())
		require.NotNil(t, ctx.SemanticResponse)
		require.Len(t, ctx.SemanticResponse.Output, 1)
		require.Equal(t, "4", ctx.SemanticResponse.Output[0].Content[0].Text)
	})

	t.Run("mistral thinking and text blocks reach client with reasoning kept separate", func(t *testing.T) {
		router, ctx := newRoutedContext(t)
		upstream := []byte(`{"id":"cmpl-thinking","object":"chat.completion","created":1791279240,"model":"mistral-large-4-0","choices":[{"index":0,"message":{"role":"assistant","tool_calls":null,"content":[{"type":"thinking","thinking":[{"type":"text","text":"Compute 2 + 2."}]},{"type":"text","text":"4"}]},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":14,"total_tokens":24}}`)

		hdrResp, bodyResp := sendUpstream200(t, router, ctx, upstream)
		require.Contains(t, hdrResp.GetResponseHeaders().GetResponse().GetHeaderMutation().GetRemoveHeaders(), "content-length")
		require.Nil(t, bodyResp.GetImmediateResponse(), "Mistral thinking + text HTTP 200 must not become a 502")
		require.NotNil(t, bodyResp.GetResponseBody())

		common := bodyResp.GetResponseBody().GetResponse()
		require.NotNil(t, common)
		require.Contains(t, common.GetHeaderMutation().GetRemoveHeaders(), "content-length")
		mutated := common.GetBodyMutation().GetBody()
		require.NotEmpty(t, mutated)

		var clientPayload map[string]any
		require.NoError(t, json.Unmarshal(mutated, &clientPayload))
		choices, ok := clientPayload["choices"].([]any)
		require.True(t, ok)
		require.Len(t, choices, 1)
		message, ok := choices[0].(map[string]any)["message"].(map[string]any)
		require.True(t, ok)
		require.Equal(t, "4", message["content"])
		require.Equal(t, "Compute 2 + 2.", message["reasoning_content"])
	})
}

func TestMistralLarge4CatalogStreamingRoundTrip(t *testing.T) {
	cfg, err := config.ParseYAMLBytes(mistralLarge4CatalogConfig("use_reasoning: true"))
	require.NoError(t, err)
	decision := cfg.GetDecisionByName("route")
	require.NotNil(t, decision)

	upstreamReads := []string{
		`data: {"id":"cmpl-stream-rt","object":"chat.completion.chunk","created":1791279240,"model":"mistral-large-4-0","choices":[{"index":0,"delta":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"Compute "}]}]},"finish_reason":null}]}` + "\n\n",
		`data: {"id":"cmpl-stream-rt","object":"chat.completion.chunk","created":1791279240,"model":"mistral-large-4-0","choices":[{"index":0,"delta":{"content":[{"type":"thinking","closed":true,"thinking":[{"type":"text","text":"2 + 2."}]}]},"finish_reason":null}]}` + "\n\n",
		`data: {"id":"cmpl-stream-rt","object":"chat.completion.chunk","created":1791279240,"model":"mistral-large-4-0","choices":[{"index":0,"delta":{"content":[{"type":"text","text":"4"}]},"finish_reason":null}]}` + "\n\n",
		`data: {"id":"cmpl-stream-rt","object":"chat.completion.chunk","created":1791279240,"model":"mistral-large-4-0","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":8,"total_tokens":18}}` + "\n\n" +
			"data: [DONE]\n\n",
	}

	driveStream := func(t *testing.T, clientFormat llmprotocol.WireFormat, reqJSON []byte) (string, *RequestContext) {
		t.Helper()
		router := &OpenAIRouter{
			Config:             cfg,
			CredentialResolver: authz.NewCredentialResolver(authz.NewStaticConfigProvider(cfg)),
		}
		ctx := routingTestContext(clientFormat, nil)
		ctx.VSRSelectedDecision = decision
		request, immediate := router.prepareProtocolRequest(reqJSON, ctx)
		require.Nil(t, immediate)
		reqResp, reqErr := router.handleEntrypointModelRouting(
			request, "routed", decision.Name, entropy.ReasoningDecision{UseReasoning: true}, "routed", ctx,
		)
		require.NoError(t, reqErr)
		require.Nil(t, reqResp.GetImmediateResponse())

		hdrResp, hdrErr := router.handleResponseHeaders(&ext_proc.ProcessingRequest_ResponseHeaders{
			ResponseHeaders: &ext_proc.HttpHeaders{
				Headers: &core.HeaderMap{Headers: []*core.HeaderValue{
					{Key: ":status", Value: "200"},
					{Key: "content-type", Value: "text/event-stream"},
				}},
			},
		}, ctx)
		require.NoError(t, hdrErr)
		require.Nil(t, hdrResp.GetImmediateResponse())

		var clientSSE strings.Builder
		for idx, chunk := range upstreamReads {
			bodyResp, bodyErr := router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
				ResponseBody: &ext_proc.HttpBody{Body: []byte(chunk), EndOfStream: idx == len(upstreamReads)-1},
			}, ctx)
			require.NoError(t, bodyErr)
			require.Nil(t, bodyResp.GetImmediateResponse())
			out := chunk
			if mutation := bodyResp.GetResponseBody().GetResponse().GetBodyMutation(); mutation != nil {
				out = string(mutation.GetBody())
			}
			clientSSE.WriteString(out)
		}
		require.False(t, ctx.StreamingAborted, "stream aborted unexpectedly on Mistral thinking chunks")
		return clientSSE.String(), ctx
	}

	t.Run("chat client stream normalizes thinking and text blocks", func(t *testing.T) {
		clientSSE, _ := driveStream(t, llmprotocol.OpenAIChatV1,
			[]byte(`{"model":"routed","stream":true,"messages":[{"role":"user","content":"What is 2 + 2?"}]}`))
		require.NotContains(t, clientSSE, `"type":"thinking"`)

		var reasoningText, contentText strings.Builder
		for _, line := range strings.Split(clientSSE, "\n") {
			raw, ok := strings.CutPrefix(line, "data:")
			raw = strings.TrimSpace(raw)
			if !ok || raw == "" || raw == "[DONE]" {
				continue
			}
			var payload map[string]any
			require.NoError(t, json.Unmarshal([]byte(raw), &payload))
			choices, _ := payload["choices"].([]any)
			if len(choices) == 0 {
				continue
			}
			delta, _ := choices[0].(map[string]any)["delta"].(map[string]any)
			if r, ok := delta["reasoning_content"].(string); ok {
				reasoningText.WriteString(r)
			}
			if c, exists := delta["content"]; exists && c != nil {
				str, ok := c.(string)
				require.True(t, ok, "delta.content must be a plain string, got %T", c)
				contentText.WriteString(str)
			}
		}
		require.Equal(t, "Compute 2 + 2.", reasoningText.String())
		require.Equal(t, "4!", contentText.String())
	})

	t.Run("responses client stream separates reasoning and answer deltas", func(t *testing.T) {
		clientSSE, _ := driveStream(t, llmprotocol.OpenAIResponsesV1,
			[]byte(`{"model":"routed","stream":true,"input":"What is 2 + 2?"}`))
		var reasoningText, answerText strings.Builder
		for _, line := range strings.Split(clientSSE, "\n") {
			raw, ok := strings.CutPrefix(line, "data:")
			raw = strings.TrimSpace(raw)
			if !ok || raw == "" || raw == "[DONE]" {
				continue
			}
			var payload map[string]any
			require.NoError(t, json.Unmarshal([]byte(raw), &payload))
			switch payload["type"] {
			case "response.reasoning_text.delta":
				delta, _ := payload["delta"].(string)
				reasoningText.WriteString(delta)
			case "response.output_text.delta":
				delta, _ := payload["delta"].(string)
				answerText.WriteString(delta)
			}
		}
		require.Equal(t, "Compute 2 + 2.", reasoningText.String())
		require.Equal(t, "4!", answerText.String())
	})
}
