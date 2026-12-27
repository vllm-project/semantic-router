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
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// optionalSamplingConfig pins one decision to claude, a Messages model, and
// lets another fall back from chat-model to claude. seedless-chat is a Chat
// model whose backends reject seed and the penalties.
const optionalSamplingConfig = `
version: v0.5
providers:
  models:
    - name: claude
      provider_model_id: claude
      api_format: messages
      backend_refs:
        - {name: claude-backend, endpoint: 127.0.0.1:18101, protocol: http, provider: anthropic}
    - name: chat-model
      provider_model_id: chat-model
      api_format: chat_completions
      backend_refs:
        - {name: chat-backend, endpoint: 127.0.0.1:18102, protocol: http, provider: vllm}
    - name: seedless-chat
      provider_model_id: seedless-chat
      api_format: chat_completions
      unsupported_capabilities: [sampling_seed, sampling_penalties]
      backend_refs:
        - {name: seedless-backend, endpoint: 127.0.0.1:18103, protocol: http, provider: vllm}
recipes:
  - name: default
    decisions:
      - name: claude_only
        priority: 20
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: claude}]
      - name: chat_then_claude
        priority: 10
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: chat-model}, {model: claude}, {model: seedless-chat}]
`

// optionalSamplingFields are the optional sampling controls of
// optionalSamplingRequest; Messages carries none of them, top_k=-1 included.
var optionalSamplingFields = []string{"seed", "top_k", "frequency_penalty", "presence_penalty", "repetition_penalty", "min_p", "logit_bias"}

const optionalSamplingRequest = `{"model":"vllm-sr/auto","stream":%t,"max_tokens":16,"temperature":0,"stop":["END"],` +
	`"seed":7,"top_k":-1,"frequency_penalty":0.5,"presence_penalty":0.25,"repetition_penalty":1.1,"min_p":0.05,` +
	`"logit_bias":{"42":-100},%s"messages":[{"role":"user","content":"Name a color."}]}`

const claudeAnswer = `{"id":"msg_color","type":"message","role":"assistant","model":"claude",` +
	`"content":[{"type":"text","text":"Teal is a color."}],"stop_reason":"end_turn","stop_sequence":null,` +
	`"usage":{"input_tokens":5,"output_tokens":4}}`

func optionalSamplingRouter(t *testing.T) *OpenAIRouter {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(optionalSamplingConfig))
	require.NoError(t, err)
	policy := fallback.DefaultEnabledPolicy()
	return &OpenAIRouter{
		Config:               cfg,
		CredentialResolver:   newTestCredentialResolver(cfg),
		FallbackOrchestrator: fallback.NewOrchestrator(policy, fallback.NewBackendCircuitBreaker(policy.CircuitBreaker)),
	}
}

func optionalSamplingContext(t *testing.T, router *OpenAIRouter, decisionName string, stream bool, extra string) *RequestContext {
	t.Helper()
	body := fmt.Sprintf(optionalSamplingRequest, stream, extra)
	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, []byte(body))
	require.NoError(t, err)
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, &request)
	ctx.ProtocolEnvelope = envelope
	ctx.ExpectStreamingResponse = stream
	ctx.StartTime, ctx.ProcessingStartTime = time.Now(), time.Now()
	decision := router.Config.GetDecisionByName(decisionName)
	require.NotNil(t, decision)
	ctx.VSRSelectedDecision = decision
	ctx.VSRSelectedDecisionName = decision.Name
	ctx.VSREligibleModelRefs = cloneModelRefs(decision.ModelRefs)
	return ctx
}

func sentFields(t *testing.T, body []byte) map[string]json.RawMessage {
	t.Helper()
	var sent map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(body, &sent), "%s", body)
	return sent
}

func messagesDroppedWarning(field string) string {
	reason := "Anthropic Messages has no " + field + " control"
	if field == "top_k" {
		reason = "Anthropic Messages cannot carry top_k=-1 and samples without a top_k limit by default"
	}
	return `protocol;action=dropped;reason="` + reason + `";field="` + field + `"`
}

// An optional sampling control Messages lacks never passes a Messages model
// over: a Claude-only decision still has its model. A real requirement, such
// as several choices, still does.
func TestOptionalSamplingKeepsAMessagesModelEligible(t *testing.T) {
	router := optionalSamplingRouter(t)
	ctx := optionalSamplingContext(t, router, "claude_only", false, "")
	claude := ctx.VSRSelectedDecision.ModelRefs[0]
	require.NoError(t, router.candidateCapabilityMismatch(ctx, claude, ctx.SemanticRequest, ctx.VSRSelectedDecision, nil, nil, true))
	filtered, err := router.capabilityEligibleSelectionContext(&selection.SelectionContext{
		DecisionName: "claude_only", CandidateModels: []config.ModelRef{claude},
	}, nil, ctx)
	require.NoError(t, err)
	require.Equal(t, []config.ModelRef{claude}, filtered.CandidateModels)

	// A ModelRef sampling default for a field Messages drops (e.g. min_p: 0.05)
	// is projected before capability validation, so the Messages candidate
	// remains eligible and the outbound request omits min_p.
	minPDefault := 0.05
	claudeWithMinP := claude
	claudeWithMinP.RequestParams = &config.RequestParamsPluginConfig{MinP: &minPDefault}
	defaultCtx := optionalSamplingContext(t, router, "claude_only", false, "")
	defaultCtx.SemanticRequest.Sampling.MinP = nil
	defaultDecision := *defaultCtx.VSRSelectedDecision
	defaultDecision.ModelRefs = []config.ModelRef{claudeWithMinP}
	defaultCtx.VSRSelectedDecision = &defaultDecision
	defaultCtx.VSREligibleModelRefs = cloneModelRefs(defaultDecision.ModelRefs)
	require.NoError(t, router.candidateCapabilityMismatch(defaultCtx, claudeWithMinP, defaultCtx.SemanticRequest, defaultCtx.VSRSelectedDecision, nil, nil, true))
	filteredWithDefault, err := router.capabilityEligibleSelectionContext(&selection.SelectionContext{
		DecisionName: "claude_only", CandidateModels: []config.ModelRef{claudeWithMinP},
	}, nil, defaultCtx)
	require.NoError(t, err)
	require.Equal(t, []config.ModelRef{claudeWithMinP}, filteredWithDefault.CandidateModels)
	_, err = router.prepareProviderDispatch(defaultCtx.SemanticRequest, "claude", "claude_only", false, defaultCtx)
	require.NoError(t, err)
	body, err := router.encodeDispatchRequest(defaultCtx)
	require.NoError(t, err)
	require.NotContains(t, sentFields(t, body), "min_p", "min_p default reached Messages: %s", body)

	several := optionalSamplingContext(t, router, "claude_only", false, `"n":2,`)
	require.Error(t, router.candidateCapabilityMismatch(several, claude, several.SemanticRequest, several.VSRSelectedDecision, nil, nil, true),
		"n=2 is a real requirement Messages cannot meet")
}

// A Claude-only route sends Claude the request without the controls Messages
// lacks, keeps what it carries, and reports each left out in x-vsr-warnings,
// buffered or streamed; the client's request keeps them.
func TestAClaudeOnlyRouteLeavesOutWhatMessagesLacks(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			router := optionalSamplingRouter(t)
			ctx := optionalSamplingContext(t, router, "claude_only", stream, "")
			_, err := router.prepareProviderDispatch(ctx.SemanticRequest, "claude", "claude_only", false, ctx)
			require.NoError(t, err)
			body, err := router.encodeDispatchRequest(ctx)
			require.NoError(t, err)
			sent := sentFields(t, body)
			for _, field := range optionalSamplingFields {
				require.NotContains(t, sent, field, "%s reached Messages: %s", field, body)
			}
			require.JSONEq(t, `["END"]`, string(sent["stop_sequences"]), "stop is carried: %s", body)
			require.JSONEq(t, `0`, string(sent["temperature"]), "temperature is carried: %s", body)
			require.NotNil(t, ctx.SemanticRequest.Sampling.Seed, "the client's request lost seed")

			contentType := "application/json"
			if stream {
				contentType = "text/event-stream"
			}
			response, err := router.handleResponseHeaders(samplingResponseHeaders(contentType), ctx)
			require.NoError(t, err)
			warnings := protocolDiagnosticsHeader(response.GetResponseHeaders().GetResponse().GetHeaderMutation())
			for _, field := range optionalSamplingFields {
				require.Contains(t, warnings, messagesDroppedWarning(field))
			}
		})
	}
}

// When chat-model fails, claude answers from the request without the controls
// Messages lacks, and the answer warns about each.
func TestFallbackToAMessagesModelLeavesOutWhatMessagesLacks(t *testing.T) {
	router := optionalSamplingRouter(t)
	ctx := optionalSamplingContext(t, router, "chat_then_claude", false, "")
	_, err := router.prepareProviderDispatch(ctx.SemanticRequest, "chat-model", "chat_then_claude", false, ctx)
	require.NoError(t, err)
	primary, err := router.encodeDispatchRequest(ctx)
	require.NoError(t, err)
	for _, field := range optionalSamplingFields {
		require.Contains(t, sentFields(t, primary), field, "Chat carries %s", field)
	}
	snapshot, err := cloneSemanticRequestForReplay(ctx.SemanticRequest)
	require.NoError(t, err)
	ctx.FallbackRequest = snapshot

	var sent []byte
	router.fallbackCaller = func(_ context.Context, model string, body []byte, _ map[string]string) ([]byte, int, error) {
		require.Equal(t, "claude", model)
		sent = body
		return []byte(claudeAnswer), http.StatusOK, nil
	}
	response, err := router.handleResponseHeaders(status503(), ctx)
	require.NoError(t, err)
	require.NotNil(t, sent, "claude was never called")
	for _, field := range optionalSamplingFields {
		require.NotContains(t, sentFields(t, sent), field, "%s reached Messages: %s", field, sent)
	}
	immediate := response.GetImmediateResponse()
	require.NotNil(t, immediate, "no fallback answer: %+v", response)
	require.Equal(t, typev3.StatusCode_OK, immediate.GetStatus().GetCode(), "%s", immediate.GetBody())
	require.Contains(t, string(immediate.GetBody()), "Teal is a color.")
	require.Equal(t, "claude", ctx.VSRSelectedModel)
	warnings := immediateHeaderValue(response, headers.VSRWarnings)
	for _, field := range optionalSamplingFields {
		require.Contains(t, warnings, messagesDroppedWarning(field))
	}
}

// A Chat model can declare that its backends reject seed and the penalties;
// it then gets the request without them, and only them.
func TestADeclaredSamplingControlIsLeftOutOnlyForItsModel(t *testing.T) {
	for _, tc := range []struct {
		model   string
		dropped []string
	}{
		{model: "seedless-chat", dropped: []string{"seed", "frequency_penalty", "presence_penalty"}},
		{model: "chat-model"},
	} {
		t.Run(tc.model, func(t *testing.T) {
			router := optionalSamplingRouter(t)
			ctx := optionalSamplingContext(t, router, "chat_then_claude", false, "")
			_, err := router.prepareProviderDispatch(ctx.SemanticRequest, tc.model, "chat_then_claude", false, ctx)
			require.NoError(t, err)
			body, err := router.encodeDispatchRequest(ctx)
			require.NoError(t, err)
			sent := sentFields(t, body)
			for _, field := range optionalSamplingFields {
				dropped := strings.Contains(strings.Join(tc.dropped, ","), field)
				require.Equal(t, !dropped, sent[field] != nil, "%s in the call to %s: %s", field, tc.model, body)
			}
			response, err := router.handleResponseHeaders(samplingResponseHeaders("application/json"), ctx)
			require.NoError(t, err)
			warnings := protocolDiagnosticsHeader(response.GetResponseHeaders().GetResponse().GetHeaderMutation())
			for _, field := range tc.dropped {
				require.Contains(t, warnings, droppedSamplingWarning(field))
			}
		})
	}
}
