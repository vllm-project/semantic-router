package protocolcodec

import (
	"bytes"
	"encoding/json"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// chatExtraContent is the extra_content object of a Chat message or tool call, or nil for
// any other value: a provider's reply is never refused for what it puts there.
func chatExtraContent(raw json.RawMessage) json.RawMessage {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || raw[0] != '{' {
		return nil
	}
	return raw
}

// validateChatExtraContent refuses a client's extra_content that is not an
// object. A null means there is none.
func validateChatExtraContent(path string, raw json.RawMessage) error {
	if !jsonFieldPresent(raw) || chatExtraContent(raw) != nil {
		return nil
	}
	token, err := json.NewDecoder(bytes.NewReader(raw)).Token()
	return invalidTypeError(path, "an object", jsonTokenName(token), err)
}

// validateChatMessageExtraContent takes extra_content on an assistant message
// only: on any other it is a member the API does not define.
func validateChatMessageExtraContent(role llmprotocol.Role, raw json.RawMessage) error {
	const path = "messages[].extra_content"
	if len(raw) != 0 && role != llmprotocol.RoleAssistant {
		return requestFieldError(unknownJSONField{path: path}, true)
	}
	return validateChatExtraContent(path, raw)
}

// chatRepliesHaveExtraContent reports whether a reply has extra_content on a
// message. A reply rendered again leaves it out, so it counts as undeclared.
func chatRepliesHaveExtraContent(choices []chatChoiceWire) bool {
	return slices.ContainsFunc(choices, func(choice chatChoiceWire) bool { return carriesValue(choice.Message.ExtraContent) })
}

func chatHistoryHasNullExtraContent(messages []chatMessageWire) bool {
	for _, message := range messages {
		if len(message.ExtraContent) != 0 && !jsonFieldPresent(message.ExtraContent) {
			return true
		}
		for _, call := range message.ToolCalls {
			if len(call.ExtraContent) != 0 && !jsonFieldPresent(call.ExtraContent) {
				return true
			}
		}
	}
	return false
}

// takeExtraContent returns the call's extra_content the first time and nothing
// after: a client would join the strings of a second copy to the first.
func (state *chatStreamToolCall) takeExtraContent(call llmprotocol.ToolCall) json.RawMessage {
	if state.hasExtraContent || !call.HasExtraContent() {
		return nil
	}
	state.hasExtraContent = true
	return call.ExtraContent
}
