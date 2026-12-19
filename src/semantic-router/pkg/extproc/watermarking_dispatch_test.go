package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// watermarkingDispatchConfig serves the chat decision from three vLLM models:
// marked-model declares watermarking, plain-model and plain-messages, which
// serves Messages, do not.
const watermarkingDispatchConfig = `
version: v0.5
providers:
  models:
    - name: marked-model
      provider_model_id: marked-model
      api_format: chat_completions
      watermarking: true
      backend_refs:
        - name: marked-backend
          endpoint: 127.0.0.1:18001
          protocol: http
          provider: vllm
    - name: plain-model
      provider_model_id: plain-model
      api_format: chat_completions
      backend_refs:
        - name: plain-backend
          endpoint: 127.0.0.1:18002
          protocol: http
          provider: vllm
    - name: plain-messages
      provider_model_id: plain-messages
      api_format: messages
      backend_refs:
        - name: plain-messages-backend
          endpoint: 127.0.0.1:18003
          protocol: http
          provider: vllm
recipes:
  - name: default
    decisions:
      - name: chat
        priority: 10
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: marked-model
          - model: plain-model
          - model: plain-messages
`

const droppedWatermarkingWarning = `protocol;action=dropped;reason="the selected model does not declare watermarking";field="watermarking"`

func watermarkingDispatchRouter(t *testing.T) *OpenAIRouter {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(watermarkingDispatchConfig))
	require.NoError(t, err)
	policy := fallback.DefaultEnabledPolicy()
	return &OpenAIRouter{
		Config:               cfg,
		CredentialResolver:   newTestCredentialResolver(cfg),
		FallbackOrchestrator: fallback.NewOrchestrator(policy, fallback.NewBackendCircuitBreaker(policy.CircuitBreaker)),
	}
}

func watermarkingDispatchContext(t *testing.T, router *OpenAIRouter, stream bool) *RequestContext {
	t.Helper()
	body := fmt.Sprintf(`{"model":"vllm-sr/auto","stream":%t,"watermarking":false,`+
		`"max_tokens":16,"messages":[{"role":"user","content":"Name a color."}]}`, stream)
	return watermarkingClientContext(t, router, llmprotocol.OpenAIChatV1, body, stream)
}

func watermarkingClientContext(t *testing.T, router *OpenAIRouter, source llmprotocol.WireFormat, body string, stream bool) *RequestContext {
	t.Helper()
	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(source, []byte(body))
	require.NoError(t, err)
	ctx := routingTestContext(source, &request)
	ctx.ProtocolEnvelope = envelope
	ctx.ExpectStreamingResponse = stream
	ctx.StartTime, ctx.ProcessingStartTime = time.Now(), time.Now()
	decision := router.Config.GetDecisionByName("chat")
	require.NotNil(t, decision)
	ctx.VSRSelectedDecision = decision
	ctx.VSRSelectedDecisionName = decision.Name
	ctx.VSREligibleModelRefs = cloneModelRefs(decision.ModelRefs)
	return ctx
}

func sentWatermarking(t *testing.T, body []byte) (json.RawMessage, bool) {
	t.Helper()
	var sent map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(body, &sent), "%s", body)
	value, ok := sent["watermarking"]
	return value, ok
}

// The client's watermarking reaches the decision's model that declares it,
// and the other model gets the request without it, which x-vsr-warnings
// reports, buffered or streamed.
func TestDispatchSendsWatermarkingOnlyToADeclaringModel(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, tc := range []struct {
			model string
			drops bool
		}{{model: "marked-model"}, {model: "plain-model", drops: true}} {
			t.Run(fmt.Sprintf("%s/stream=%t", tc.model, stream), func(t *testing.T) {
				router := watermarkingDispatchRouter(t)
				ctx := watermarkingDispatchContext(t, router, stream)
				_, err := router.prepareProviderDispatch(ctx.SemanticRequest, tc.model, "chat", false, ctx)
				require.NoError(t, err)
				body, err := router.encodeDispatchRequest(ctx)
				require.NoError(t, err)
				value, sent := sentWatermarking(t, body)
				require.Equal(t, !tc.drops, sent, "watermarking in the call to %s: %s", tc.model, body)
				if sent {
					require.JSONEq(t, "false", string(value))
				}
				contentType := "application/json"
				if stream {
					contentType = "text/event-stream"
				}
				response, err := router.handleResponseHeaders(samplingResponseHeaders(contentType), ctx)
				require.NoError(t, err)
				warnings := protocolDiagnosticsHeader(response.GetResponseHeaders().GetResponse().GetHeaderMutation())
				require.Equal(t, tc.drops, strings.Contains(warnings, droppedWatermarkingWarning), "x-vsr-warnings = %q", warnings)
			})
		}
	}
}

// Each fallback candidate is projected again: watermarking follows the
// candidate that answers, not the primary that failed.
func TestFallbackSendsWatermarkingOnlyToADeclaringCandidate(t *testing.T) {
	for _, tc := range []struct {
		primary, candidate string
		drops              bool
	}{
		{primary: "marked-model", candidate: "plain-model", drops: true},
		{primary: "plain-model", candidate: "marked-model"},
	} {
		t.Run(tc.primary+" to "+tc.candidate, func(t *testing.T) {
			router := watermarkingDispatchRouter(t)
			ctx := watermarkingDispatchContext(t, router, false)
			_, err := router.prepareProviderDispatch(ctx.SemanticRequest, tc.primary, "chat", false, ctx)
			require.NoError(t, err)
			_, err = router.encodeDispatchRequest(ctx)
			require.NoError(t, err)
			snapshot, err := cloneSemanticRequestForReplay(ctx.SemanticRequest)
			require.NoError(t, err)
			ctx.FallbackRequest = snapshot

			var sent []byte
			router.fallbackCaller = func(_ context.Context, model string, body []byte, _ map[string]string) ([]byte, int, error) {
				require.Equal(t, tc.candidate, model)
				sent = body
				return []byte(samplingCandidateAnswer), http.StatusOK, nil
			}
			response, err := router.handleResponseHeaders(status503(), ctx)
			require.NoError(t, err)
			require.NotNil(t, sent, "the candidate was never called")
			_, carried := sentWatermarking(t, sent)
			require.Equal(t, !tc.drops, carried, "watermarking in the call to %s: %s", tc.candidate, sent)

			immediate := response.GetImmediateResponse()
			require.NotNil(t, immediate, "no fallback answer: %+v", response)
			require.Equal(t, typev3.StatusCode_OK, immediate.GetStatus().GetCode(), "%s", immediate.GetBody())
			require.Equal(t, tc.candidate, ctx.VSRSelectedModel)
			if tc.drops {
				require.Contains(t, immediateHeaderValue(response, headers.VSRWarnings), droppedWatermarkingWarning)
			}
		})
	}
}

// Responses and Messages clients reach a declaring Chat model with their
// watermarking, and a model that does not declare it without.
func TestDispatchTranslatesWatermarkingFromEveryClientProtocol(t *testing.T) {
	for _, client := range []struct {
		format llmprotocol.WireFormat
		body   string
	}{
		{llmprotocol.OpenAIResponsesV1, `{"model":"vllm-sr/auto","watermarking":true,"input":"Name a color."}`},
		{llmprotocol.AnthropicMessagesV1, `{"model":"vllm-sr/auto","watermarking":true,"max_tokens":16,"messages":[{"role":"user","content":"Name a color."}]}`},
	} {
		for _, tc := range []struct {
			model string
			sent  bool
		}{{model: "marked-model", sent: true}, {model: "plain-model"}} {
			t.Run(fmt.Sprintf("%s/%s", client.format, tc.model), func(t *testing.T) {
				router := watermarkingDispatchRouter(t)
				ctx := watermarkingClientContext(t, router, client.format, client.body, false)
				_, err := router.prepareProviderDispatch(ctx.SemanticRequest, tc.model, "chat", false, ctx)
				require.NoError(t, err)
				body, err := router.encodeDispatchRequest(ctx)
				require.NoError(t, err)
				value, sent := sentWatermarking(t, body)
				require.Equal(t, tc.sent, sent, "watermarking in the call to %s: %s", tc.model, body)
				if sent {
					require.JSONEq(t, "true", string(value))
				}
			})
		}
	}
}

// A config that allowlisted watermarking before the Router modelled it keeps
// its behavior end to end: a Chat client's value still reaches a Chat model
// that does not declare it, and a Messages model gets the request without it.
func TestAllowlistedWatermarkingDispatchMatchesTheExtensionBehavior(t *testing.T) {
	for _, tc := range []struct {
		model string
		sent  bool
	}{{model: "plain-model", sent: true}, {model: "plain-messages"}} {
		t.Run(tc.model, func(t *testing.T) {
			router := watermarkingDispatchRouter(t)
			router.Config.AllowRequestExtensionFields = []string{"watermarking"}
			ctx := watermarkingDispatchContext(t, router, false)
			_, err := router.prepareProviderDispatch(ctx.SemanticRequest, tc.model, "chat", false, ctx)
			require.NoError(t, err)
			body, err := router.encodeDispatchRequest(ctx)
			require.NoError(t, err)
			value, sent := sentWatermarking(t, body)
			require.Equal(t, tc.sent, sent, "watermarking in the call to %s: %s", tc.model, body)
			if sent {
				require.JSONEq(t, "false", string(value))
			}
		})
	}
}

// Looper hops and context-recovery follow-ups re-encode the request through
// the OpenAI SDK types, which keep watermarking as an extra field.
func TestParseOpenAIRequestKeepsWatermarking(t *testing.T) {
	parsed, err := parseOpenAIRequest([]byte(`{"model":"m","watermarking":false,"reasoning_budget_tokens":64,` +
		`"messages":[{"role":"user","content":"hi"}]}`))
	require.NoError(t, err)
	body, err := json.Marshal(parsed)
	require.NoError(t, err)
	value, sent := sentWatermarking(t, body)
	require.True(t, sent, "%s", body)
	require.JSONEq(t, "false", string(value))
	require.Contains(t, string(body), `"reasoning_budget_tokens":64`)
}
