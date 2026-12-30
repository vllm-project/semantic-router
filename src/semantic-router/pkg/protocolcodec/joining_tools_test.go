package protocolcodec

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A GPT gets the tools of a changed conversation where each came: the client's
// own list without those that wait, and an item behind what named one.
func TestToolsJoinAGPTWhereTheyWereNamed(t *testing.T) {
	request, envelope := decodeChangedConversation(t, changedConversation)
	request.KeepConversationForms = llmprotocol.ConversationForms{AdditionalTools: true}
	encoded, err := NewBuiltinEngine().EncodeRequest(llmprotocol.OpenAIResponsesV1, request, envelope)
	require.NoError(t, err)
	require.False(t, hasDiagnostic(encoded.Diagnostics, llmprotocol.LossyFieldToolDeferLoading, llmprotocol.DiagnosticDropped), "nothing is lost")
	var wire struct {
		Tools []struct{ Name string }
		Input []struct {
			Type, Role string
			Tools      json.RawMessage
			Output     json.RawMessage
		}
	}
	require.NoError(t, json.Unmarshal(encoded.Body, &wire))
	require.Empty(t, wire.Tools, "read was taken back, and the others waited")
	var kinds []string
	for _, item := range wire.Input {
		kinds = append(kinds, item.Type+" "+item.Role)
	}
	require.Equal(t, []string{
		"message user", "function_call ", "function_call_output ", "additional_tools developer", // the search found clock
		"message system", "additional_tools developer", // it offers docs and defines weather
		"message assistant", "message user", "message system",
	}, kinds)
	require.JSONEq(t, `[{"type":"input_text","text":"clock"}]`, string(wire.Input[2].Output))
	require.JSONEq(t, `[{"type":"function","name":"clock","parameters":{"type":"object"}}]`, string(wire.Input[3].Tools))
	require.JSONEq(t, `[{"type":"function","name":"docs","parameters":{"type":"object"}},{"type":"function","name":"weather","parameters":{"type":"object"}}]`,
		string(wire.Input[5].Tools))
}
