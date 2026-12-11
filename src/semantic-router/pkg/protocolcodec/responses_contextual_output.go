package protocolcodec

import (
	"encoding/json"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func isResponsesContextualOutput(item responsesItemWire) bool {
	return item.Type == "function_call_output" && item.CallID == "" && item.Name != "" && item.Namespace != ""
}

func decodeResponsesContextualOutput(item responsesItemWire, request *llmprotocol.Request) error {
	var text *string
	if err := json.Unmarshal(item.Output, &text); err != nil || text == nil {
		return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_contextual_output", "named contextual output requires a text output", err)
	}
	request.Messages = append(request.Messages, llmprotocol.Message{
		ID: item.ID, Role: llmprotocol.RoleUser, WithToolResults: true,
		ContextualOutput: &llmprotocol.ContextualOutput{Name: item.Name, Namespace: item.Namespace, Status: item.Status},
		Content:          []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: *text}},
	})
	return nil
}

func encodeResponsesContextualOutput(message llmprotocol.Message) responsesItemWire {
	context := message.ContextualOutput
	output, _ := json.Marshal(message.Content[0].Text)
	return responsesItemWire{
		Type: "function_call_output", ID: message.ID, Name: context.Name,
		Namespace: context.Namespace, Status: context.Status, Output: output,
	}
}

// ProjectContextualOutputsAsUserText adapts named outputs for Responses
// backends that require every tool result to reference a real call.
func ProjectContextualOutputsAsUserText(request llmprotocol.Request) llmprotocol.Request {
	var messages []llmprotocol.Message
	for index, message := range request.Messages {
		projected := projectContextualOutputAsUserText(message)
		if message.ContextualOutput == nil || projected.ContextualOutput != nil {
			continue
		}
		if messages == nil {
			messages = slices.Clone(request.Messages)
		}
		messages[index] = projected
	}
	if messages != nil {
		request.Messages = messages
		// A same-format encode must not replay the original input item.
		request.Generation++
	}
	return request
}

func projectContextualOutputAsUserText(message llmprotocol.Message) llmprotocol.Message {
	context := message.ContextualOutput
	if context == nil || len(message.Content) != 1 || message.Content[0].Kind != llmprotocol.ContentText {
		return message
	}
	// Encode delimiters in the untrusted data so text cannot close the frame.
	payload, _ := json.Marshal(struct {
		Namespace string `json:"namespace"`
		Name      string `json:"name"`
		Output    string `json:"output"`
	}{context.Namespace, context.Name, message.Content[0].Text})
	message.ID = ""
	message.ContextualOutput = nil
	message.Content = []llmprotocol.Content{{
		Kind: llmprotocol.ContentText,
		Text: "<external_context>" + string(payload) + "</external_context>",
	}}
	return message
}
