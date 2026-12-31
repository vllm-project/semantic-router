package extproc

import (
	"encoding/json"
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

const openRouterThinkingTurn = `{"model":"model-primary","max_tokens":128,"messages":[
 {"role":"user","content":"Price?"},
 {"role":"assistant","content":[
  {"type":"thinking","thinking":"Look up.","signature":"signed"},
  {"type":"redacted_thinking","data":"opaque"},
  {"type":"tool_use","id":"toolu_1","name":"price","input":{}}]},
 {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"120"}]}]}`

func requireOpenRouterTurn(t *testing.T, body []byte) {
	t.Helper()
	var turn struct {
		Messages []struct {
			Details json.RawMessage `json:"reasoning_details"`
		}
	}
	require.NoError(t, json.Unmarshal(body, &turn))
	require.Len(t, turn.Messages, 3)
	require.JSONEq(t, `[{"type":"reasoning.text","format":"anthropic-claude-v1","text":"Look up.","signature":"signed"},{"type":"reasoning.encrypted","format":"anthropic-claude-v1","data":"opaque"}]`, string(turn.Messages[1].Details))
}

func TestOpenRouterThinkingFallback(t *testing.T) {
	session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
	r, ctx := session.router, session.ctx
	r.Config.ProviderProfiles["gateway"] = config.ProviderProfile{Type: "openrouter", BaseURL: "https://gateway.example.org/v1"}
	r.Config.VLLMEndpoints[1].ProviderProfileName = "gateway"
	request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, []byte(openRouterThinkingTurn))
	require.NoError(t, err)
	ctx.SourceFormat, ctx.SemanticRequest, ctx.ProtocolEnvelope = llmprotocol.AnthropicMessagesV1, &request, envelope
	ctx.FallbackRequest, err = cloneSemanticRequestForReplay(&request)
	require.NoError(t, err)
	step, err := session.Fallback().Next(t.Context(), failedWith(http.StatusServiceUnavailable, "unavailable"))
	require.NoError(t, err)
	require.NotNil(t, step.Call)
	requireOpenRouterTurn(t, step.Call.Request.Body)
	require.Equal(t, "signed", request.Messages[1].Content[0].Signature)
}

func TestOpenRouterThinkingStreamModelSwitch(t *testing.T) {
	resetReasoningSigners(t)
	router, cfg := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	cfg.ProviderProfiles["prof-openai"] = config.ProviderProfile{Type: "openrouter", BaseURL: "https://gateway.example.org/v1"}
	ctx := claudeContext(t, llmprotocol.AnthropicMessagesV1, "model-primary")
	ctx.TargetFormat = llmprotocol.OpenAIChatV1
	engine := protocolcodec.NewBuiltinEngine()
	stream, err := engine.NewStream(ctx.TargetFormat, ctx.SourceFormat, llmprotocol.StreamContext{Context: t.Context()})
	require.NoError(t, err)
	state := &semanticResponseStreamState{items: make(map[int]*semanticStreamItem)}
	frame := `data: {"id":"r","model":"m","choices":[{"index":0,"delta":{"reasoning_details":[{"type":"reasoning.text","format":"anthropic-claude-v1","text":"Look up.","signature":"signed"},{"type":"reasoning.encrypted","format":"anthropic-claude-v1","data":"opaque"}]},"finish_reason":"stop"}]}` + "\n\ndata: [DONE]\n\n"
	_, events, _, err := stream.Push([]byte(frame))
	require.NoError(t, err)
	state.observe(events)
	_, events, _, err = stream.Finalize(nil)
	require.NoError(t, err)
	state.observe(events)
	reply, err := state.response()
	require.NoError(t, err)
	require.Len(t, reply.Output[0].Content, 2)
	router.recordReasoningSigners(ctx, reply, "model-primary")

	dispatch := func(body, model string) []byte {
		t.Helper()
		request, envelope, _, err := engine.DecodeRequestForMutation(ctx.SourceFormat, []byte(body))
		require.NoError(t, err)
		ctx.VSRSelectedModel, ctx.RequestModel = model, model
		ctx.SemanticRequest, ctx.ProtocolEnvelope = &request, envelope
		sent, err := router.encodeDispatchRequest(ctx)
		require.NoError(t, err)
		return sent
	}
	// The current tool loop and unknown signatures survive a switch.
	requireOpenRouterTurn(t, dispatch(openRouterThinkingTurn, "model-fallback-1"))
	require.Contains(t, string(dispatch(escalation("unknown"), "model-fallback-1")), "unknown")
	for _, sig := range []string{"signed", "opaque"} {
		require.NotContains(t, string(dispatch(escalation(sig), "model-fallback-1")), "reasoning_details")
		require.Contains(t, string(dispatch(escalation(sig), "model-primary")), "reasoning_details")
	}
}

func TestOpenRouterThinkingOnlyForOpenRouterPools(t *testing.T) {
	for _, mode := range []string{"other", "mixed"} {
		t.Run(mode, func(t *testing.T) {
			session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
			cfg, ctx := session.router.Config, session.ctx
			cfg.ProviderProfiles["prof-openai"] = config.ProviderProfile{Type: "openrouter", BaseURL: "https://gateway.example.org/v1"}
			cfg.ProviderProfiles["other"] = config.ProviderProfile{Type: "openai", BaseURL: "https://openrouter.ai/api/v1"}
			cfg.VLLMEndpoints[1].ProviderProfileName = "other"
			if mode == "mixed" {
				params := cfg.ModelConfig["model-fallback-1"]
				params.PreferredEndpoints = append(params.PreferredEndpoints, "backend-primary")
				cfg.ModelConfig["model-fallback-1"] = params
			}
			request, envelope, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, []byte(openRouterThinkingTurn))
			require.NoError(t, err)
			ctx.SourceFormat, ctx.SemanticRequest, ctx.ProtocolEnvelope = llmprotocol.AnthropicMessagesV1, &request, envelope
			_, err = session.router.projectRequestForBackend(ctx, request, "model-fallback-1", llmprotocol.OpenAIChatV1)
			require.ErrorContains(t, err, "reasoning.signature")
			cfg.AllowLossyTranslation = []string{llmprotocol.LossyFieldReasoningSignature}
			ctx.FallbackRequest, err = cloneSemanticRequestForReplay(&request)
			require.NoError(t, err)
			step, err := session.Fallback().Next(t.Context(), failedWith(http.StatusServiceUnavailable, "unavailable"))
			require.NoError(t, err)
			require.NotNil(t, step.Call)
			wire := string(step.Call.Request.Body)
			require.Contains(t, wire, "Look up.")
			for _, field := range []string{"reasoning_details", "signed", "opaque"} {
				require.NotContains(t, wire, field)
			}
		})
	}
}

func TestOpenRouterThinkingUsesShadowDestination(t *testing.T) {
	router, cfg := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, []byte(openRouterThinkingTurn))
	require.NoError(t, err)
	ctx := claudeContext(t, llmprotocol.AnthropicMessagesV1, "model-primary")
	openRouter := &config.ProviderProfile{Type: "openrouter"}
	other := &config.ProviderProfile{Type: "openai"}
	for _, primary := range []*config.ProviderProfile{openRouter, other} {
		cfg.ProviderProfiles["prof-openai"] = *primary
		shadow := &shadowTarget{profile: openRouter, logicalModel: "model-primary"}
		projected, err := router.projectRequestForBackend(ctx, request, "model-primary", llmprotocol.OpenAIChatV1, shadow)
		require.NoError(t, err)
		require.NotNil(t, projected.Messages[1].Content[0].ReasoningDetail)
		shadow.profile = other
		_, err = router.projectRequestForBackend(ctx, request, "model-primary", llmprotocol.OpenAIChatV1, shadow)
		require.ErrorContains(t, err, "reasoning.signature")
	}
}
