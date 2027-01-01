package protocolcodec

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const responsesEffortChange = `{"model":"m","store":false,"reasoning":{"effort":"low"},"input":[
	{"type":"message","role":"user","content":"Plan it."},
	{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Planned."}]},
	{"type":"configuration_update","reasoning":{"effort":"high"}},
	{"type":"message","role":"user","content":"Now do it."}]}`

func sentInput(t *testing.T, format llmprotocol.WireFormat, request llmprotocol.Request, envelope llmprotocol.Envelope) ([]map[string]any, llmprotocol.Diagnostics) {
	t.Helper()
	encoded, err := NewBuiltinEngine().EncodeRequest(format, request, envelope)
	require.NoError(t, err)
	var wire struct{ Input, Messages []map[string]any }
	require.NoError(t, json.Unmarshal(encoded.Body, &wire))
	return append(wire.Input, wire.Messages...), encoded.Diagnostics
}

// OpenAI and Anthropic have the same change of the effort in two forms. It
// reaches a backend that takes it where the client put it.
func TestAConfigurationUpdateStaysWhereItStands(t *testing.T) {
	request, envelope, diagnostics, err := NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, []byte(responsesEffortChange))
	require.NoError(t, err)
	require.Empty(t, diagnostics)
	require.Equal(t, llmprotocol.Message{Role: llmprotocol.RoleSystem, ReasoningEffort: "high"}, request.Messages[2])
	request.Model = "routed"
	request.Generation++

	request.KeepMessageEfforts = true
	input, diagnostics := sentInput(t, llmprotocol.OpenAIResponsesV1, request, envelope)
	require.Empty(t, diagnostics)
	require.Len(t, input, 4)
	require.Equal(t, map[string]any{"type": "configuration_update", "reasoning": map[string]any{"effort": "high"}}, input[2])

	limit := int64(64)
	request.Sampling.MaxOutputTokens = &limit
	messages, _ := sentInput(t, llmprotocol.AnthropicMessagesV1, request, envelope)
	require.Len(t, messages, 4)
	require.Equal(t, map[string]any{"role": "system", "content": []any{}, "output_config": map[string]any{"effort": "high"}}, messages[2])

	// Nobody has said that this backend takes it.
	request.KeepMessageEfforts = false
	input, diagnostics = sentInput(t, llmprotocol.OpenAIResponsesV1, request, envelope)
	require.Len(t, input, 3)
	require.True(t, hasDiagnostic(diagnostics, "messages[].output_config.effort", llmprotocol.DiagnosticDropped), "%+v", diagnostics)
}

// A Claude's effort in its own form becomes the item.
func TestAnEffortOfAMessageBecomesAConfigurationUpdate(t *testing.T) {
	request, envelope, _, err := NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.AnthropicMessagesV1, []byte(anthropicPerMessageEffortRequest))
	require.NoError(t, err)
	request.Generation++
	request.KeepMessageEfforts = true
	input, diagnostics := sentInput(t, llmprotocol.OpenAIResponsesV1, request, envelope)
	require.Empty(t, diagnostics)
	var kinds []any
	for _, item := range input {
		kinds = append(kinds, item["type"])
	}
	require.Equal(t, []any{"message", "configuration_update", "message", "message", "configuration_update", "message"}, kinds)
}

func TestAConfigurationUpdateHasToMakeSense(t *testing.T) {
	for item, code := range map[string]string{
		`{"type":"configuration_update"}`:                                                                       "invalid_input_item_variant",
		`{"type":"configuration_update","reasoning":{}}`:                                                        "invalid_input_item_variant",
		`{"type":"configuration_update","reasoning":{"effort":"turbo"}}`:                                        "invalid_message_reasoning_effort",
		`{"type":"configuration_update","reasoning":{"effort":"low"},"text":{"format":{"type":"json_object"}}}`: "unsupported_input_configuration_update_text",
		`{"type":"configuration_update","tools":{"remove":[{"reference":{"type":"function","name":"run"}}]}}`:   "unsupported_input_configuration_update_tools",
	} {
		body := `{"model":"m","input":[{"role":"user","content":"Hi."},` + item + `]}`
		_, _, _, err := NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, []byte(body))
		var refusal *llmprotocol.ProtocolError
		require.ErrorAs(t, err, &refusal, item)
		require.Equal(t, code, refusal.Code, item)
	}
}
