package protocolcodec

import (
	"encoding/json"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A configuration_update input item changes the effort from its place in the
// conversation on, as Anthropic's per-message output_config does. The setting of
// the request itself stays what it was, and with it the prompt the provider has
// cached:
// https://developers.openai.com/api/docs/guides/reasoning#change-reasoning-mid-conversation
const responsesConfigurationUpdateItem = "configuration_update"

type responsesConfigurationUpdateWire struct {
	Type      string `json:"type"`
	ID        string `json:"id,omitempty"`
	Reasoning *struct {
		Effort string `json:"effort"`
	} `json:"reasoning,omitempty"`
	Text  json.RawMessage `json:"text,omitempty"`
	Tools json.RawMessage `json:"tools,omitempty"`
}

// decodeResponsesConfigurationUpdate reads such an item as a system message
// that says nothing and only sets the effort, the neutral form of both APIs. The
// item can also change the answer's format and the tools, which have none.
func decodeResponsesConfigurationUpdate(body json.RawMessage, request *llmprotocol.Request, policy llmprotocol.Policy) error {
	var wire responsesConfigurationUpdateWire
	if err := decodeWireValue(body, &wire, policy); err != nil {
		return err
	}
	if err := rejectUnsupportedRequestFields(map[string]json.RawMessage{
		"input.configuration_update.text": wire.Text, "input.configuration_update.tools": wire.Tools,
	}); err != nil {
		return err
	}
	if wire.Reasoning == nil || wire.Reasoning.Effort == "" {
		return responsesItemDecodeError(false, "configuration_update item changes no setting", nil)
	}
	request.Messages = append(request.Messages, llmprotocol.Message{ID: wire.ID, Role: llmprotocol.RoleSystem, ReasoningEffort: wire.Reasoning.Effort})
	return nil
}

func encodeResponsesConfigurationUpdate(message llmprotocol.Message) responsesItemWire {
	raw, _ := json.Marshal(map[string]any{
		"type": responsesConfigurationUpdateItem, "reasoning": map[string]string{"effort": message.ReasoningEffort},
	})
	return responsesItemWire{raw: raw}
}
