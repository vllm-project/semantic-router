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
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

const contextualOutputInput = `{"model":"worker","prompt_cache_key":"goal-thread","input":[
	{"type":"function_call","call_id":"call_echo","name":"echo","arguments":"{}"},
	{"type":"function_call_output","call_id":"call_echo","output":"echo result"},
	{"type":"function_call_output","id":"fco_goal","namespace":"agent","name":"goal_objective","output":"Reply OK."}
]}`

const goalContextText = `<external_context>{"namespace":"agent","name":"goal_objective","output":"Reply OK."}</external_context>`

func TestContextualOutputResponsesDispatch(t *testing.T) {
	hosted := config.ProviderProfile{Type: "openai", BaseURL: "https://api.openai.com/v1"}
	strict := config.ProviderProfile{Type: "vllm", BaseURL: "http://127.0.0.1:8000/v1"}
	for _, test := range []struct {
		name    string
		primary config.ProviderProfile
		shadow  config.ProviderProfile
		native  bool
	}{
		{"strict primary and hosted shadow", strict, hosted, false},
		{"hosted primary and strict shadow", hosted, strict, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			router := routingTestRouter("worker")
			setContextualOutputTarget(router, "worker", "provider", test.primary)
			engine := protocolcodec.NewBuiltinEngine()
			request, envelope, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, []byte(contextualOutputInput))
			require.NoError(t, err)
			ctx := routingTestContext(llmprotocol.OpenAIResponsesV1, &request)
			ctx.ProtocolEnvelope = envelope
			dispatch, err := router.prepareProviderDispatch(&request, "worker", "", false, ctx)
			require.NoError(t, err)
			body, err := router.encodeDispatchRequest(ctx)
			require.NoError(t, err)
			requireContextualOutputWire(t, body, test.native)
			shadowBody, err := router.shadowRequestEncoder(ctx, dispatch, engine)(request, &shadowTarget{
				logicalModel: "worker", upstreamModel: "worker", profile: &test.shadow,
				baseURL: test.shadow.BaseURL, format: llmprotocol.OpenAIResponsesV1,
			})
			require.NoError(t, err)
			requireContextualOutputWire(t, shadowBody, !test.native)
			require.Equal(t, "goal_objective", request.Messages[2].ContextualOutput.Name)
			if !test.native {
				body, err = router.encodeStructuredOutputRequest(dispatch, ctx)
				require.NoError(t, err)
				requireContextualOutputWire(t, body, false)
			}
		})
	}
}

func TestContextualOutputResponsesFallback(t *testing.T) {
	session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
	router, ctx := session.router, session.ctx
	strict := config.ProviderProfile{Type: "vllm", BaseURL: "http://127.0.0.1:8002/v1"}
	setContextualOutputTarget(router, "model-fallback-1", "strict", strict)
	router.Config.VLLMEndpoints[1].ProviderProfileName = "strict"
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, []byte(contextualOutputInput))
	require.NoError(t, err)
	ctx.SemanticRequest = &request
	ctx.FallbackRequest, err = cloneSemanticRequestForReplay(&request)
	require.NoError(t, err)
	step, err := session.Fallback().Next(t.Context(), failedWith(http.StatusServiceUnavailable, "unavailable"))
	require.NoError(t, err)
	require.NotNil(t, step.Call)
	requireContextualOutputWire(t, step.Call.Request.Body, false)
	require.Equal(t, "goal_objective", ctx.SemanticRequest.Messages[2].ContextualOutput.Name)
}

func TestRetainedContextualOutputReachesStrictResponsesBackend(t *testing.T) {
	router := routingTestRouter("worker")
	setContextualOutputTarget(router, "worker", "provider", config.ProviderProfile{Type: "vllm", BaseURL: "http://127.0.0.1:8000/v1"})
	engine := protocolcodec.NewBuiltinEngine()
	request, envelope, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1,
		[]byte(`{"model":"worker","previous_response_id":"resp_prior","input":"Continue."}`))
	require.NoError(t, err)
	var stored struct{ Input []responseapi.InputItem }
	require.NoError(t, json.Unmarshal([]byte(contextualOutputInput), &stored))
	ctx := routingTestContext(llmprotocol.OpenAIResponsesV1, &request)
	ctx.ProtocolEnvelope = envelope
	ctx.ResponseObjectState = &ResponseObjectState{ConversationHistory: []*responseapi.StoredResponse{{Input: stored.Input}}}
	_, err = router.prepareProviderDispatch(&request, "worker", "", false, ctx)
	require.NoError(t, err)
	body, err := router.encodeDispatchRequest(ctx)
	require.NoError(t, err)
	requireContextualOutputWire(t, body, false)
	require.NotContains(t, string(body), "previous_response_id")
	require.Equal(t, "goal_objective", ctx.ResponseObjectState.ConversationHistory[0].Input[2].Name)
}

func setContextualOutputTarget(router *OpenAIRouter, model, profileName string, profile config.ProviderProfile) {
	params := router.Config.ModelConfig[model]
	params.APIFormat = config.APIFormatResponses
	router.Config.ModelConfig[model] = params
	router.Config.ProviderProfiles[profileName] = profile
}

func requireContextualOutputWire(t *testing.T, body []byte, native bool) {
	t.Helper()
	var wire struct{ Input []responseapi.InputItem }
	require.NoError(t, json.Unmarshal(body, &wire))
	require.GreaterOrEqual(t, len(wire.Input), 3, "%s", body)
	require.Equal(t, "function_call", wire.Input[0].Type)
	require.Equal(t, "call_echo", wire.Input[0].CallID)
	require.Equal(t, "function_call_output", wire.Input[1].Type)
	require.Equal(t, "call_echo", wire.Input[1].CallID)
	if native {
		require.Equal(t, "function_call_output", wire.Input[2].Type)
		require.Equal(t, "fco_goal", wire.Input[2].ID)
		require.Equal(t, "goal_objective", wire.Input[2].Name)
		require.Equal(t, "agent", wire.Input[2].Namespace)
		require.JSONEq(t, `"Reply OK."`, string(wire.Input[2].Output))
		return
	}
	for _, item := range wire.Input {
		if item.Type == "function_call_output" {
			require.NotEmpty(t, item.CallID, "a strict Responses backend rejects missing call IDs")
		}
	}
	require.Equal(t, "message", wire.Input[2].Type)
	require.Equal(t, "user", wire.Input[2].Role)
	var content []responseapi.ContentPart
	require.NoError(t, json.Unmarshal(wire.Input[2].Content, &content))
	require.Len(t, content, 1)
	require.Equal(t, goalContextText, content[0].Text)
}
