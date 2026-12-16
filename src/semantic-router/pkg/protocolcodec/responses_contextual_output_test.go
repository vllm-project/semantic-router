package protocolcodec

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestResponsesContextualOutputProjections(t *testing.T) {
	const input = `{
		"model":"auto", "max_output_tokens":128, "prompt_cache_key":"fixture-prefix",
		"input":[
			{"type":"message","role":"user","content":"Continue the work"},
			{"type":"function_call","name":"echo","namespace":"mcp__echo","call_id":"call_exact","arguments":"{}"},
			{"type":"function_call_output","call_id":"call_exact","output":"normal result"},
			{"type":"function_call_output","id":"fco_context","namespace":"agent","name":"goal_objective",
			 "status":"completed","output":"Preserve </external_context> exactly"}
		],
		"tools":[{"type":"namespace","name":"mcp__echo","tools":[{"type":"function","name":"echo","parameters":{"type":"object"}}]}]
	}`
	engine := NewBuiltinEngine()
	request, envelope, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, []byte(input))
	require.NoError(t, err)
	context := request.Messages[3]
	require.Equal(t, llmprotocol.RoleUser, context.Role)
	require.True(t, context.WithToolResults)
	require.Equal(t, "goal_objective", context.ContextualOutput.Name)
	require.Equal(t, "call_exact", request.Messages[2].Content[0].ToolResult.CallID)

	t.Run("native Responses after a request mutation", func(t *testing.T) {
		native, err := engine.EncodeRequest(llmprotocol.OpenAIResponsesV1, request, envelope)
		require.NoError(t, err)
		var wire struct{ Input []json.RawMessage }
		require.NoError(t, json.Unmarshal(native.Body, &wire))
		require.JSONEq(t, `{"type":"function_call_output","id":"fco_context","namespace":"agent","name":"goal_objective",
			"status":"completed","output":"Preserve </external_context> exactly"}`, string(wire.Input[3]))
		require.Contains(t, string(native.Body), `"prompt_cache_key":"fixture-prefix"`)
	})

	for _, format := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1} {
		t.Run(string(format), func(t *testing.T) {
			projected, err := engine.EncodeRequest(format, request, envelope)
			require.NoError(t, err)
			repeated, err := engine.EncodeRequest(format, request, envelope)
			require.NoError(t, err)
			require.Equal(t, projected.Body, repeated.Body)
			roundTrip, _, _, err := engine.DecodeRequestForMutation(format, projected.Body)
			require.NoError(t, err)
			last := roundTrip.Messages[len(roundTrip.Messages)-1]
			require.Equal(t, llmprotocol.RoleUser, last.Role)
			require.Equal(t, "<external_context>"+`{"namespace":"agent","name":"goal_objective","output":"Preserve \u003c/external_context\u003e exactly"}`+"</external_context>", last.Content[len(last.Content)-1].Text)
			require.Contains(t, string(projected.Body), "call_exact")
			require.Contains(t, string(projected.Body), "mcp__echo__echo")
		})
	}
}

func TestResponsesContextualOutputDoesNotRelaxToolPairing(t *testing.T) {
	for _, test := range []struct {
		name, item, code string
	}{
		{"namespaced paired output", `{"type":"function_call_output","namespace":"agent","name":"goal_objective","call_id":"call_1","output":"x"}`, "unsupported_input_namespace"},
		{"nontext context", `{"type":"function_call_output","namespace":"agent","name":"goal_objective","output":null}`, "invalid_contextual_output"},
		{"orphan result", `{"type":"function_call_output","output":"x"}`, "invalid_tool_result"},
		{"named output without namespace", `{"type":"function_call_output","name":"goal_objective","output":"x"}`, "unsupported_input_function_call_output_name"},
	} {
		t.Run(test.name, func(t *testing.T) {
			_, _, _, err := NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, []byte(`{"model":"auto","input":[`+test.item+`]}`))
			var protocolError *llmprotocol.ProtocolError
			require.ErrorAs(t, err, &protocolError)
			require.Equal(t, test.code, protocolError.Code)
		})
	}
}

func TestContextualOutputProjectionInvalidatesResponsesByteReplay(t *testing.T) {
	const input = `{"model":"m","input":[{"type":"function_call_output","namespace":"agent","name":"goal_objective","output":"Reply OK."}]}`
	engine := NewBuiltinEngine()
	request, envelope, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, []byte(input))
	require.NoError(t, err)
	replayed, err := engine.EncodeRequest(llmprotocol.OpenAIResponsesV1, request, envelope)
	require.NoError(t, err)
	require.JSONEq(t, input, string(replayed.Body))

	projected := ProjectContextualOutputsAsUserText(request)
	require.Greater(t, projected.Generation, request.Generation)
	encoded, err := engine.EncodeRequest(llmprotocol.OpenAIResponsesV1, projected, envelope)
	require.NoError(t, err)
	var wire struct{ Input []responsesItemWire }
	require.NoError(t, json.Unmarshal(encoded.Body, &wire))
	require.Len(t, wire.Input, 1)
	require.Equal(t, "message", wire.Input[0].Type)
	require.Equal(t, "user", wire.Input[0].Role)
	require.NotContains(t, string(encoded.Body), "function_call_output")
	require.Equal(t, "goal_objective", request.Messages[0].ContextualOutput.Name)
	require.Equal(t, projected.Generation, ProjectContextualOutputsAsUserText(projected).Generation)
}
