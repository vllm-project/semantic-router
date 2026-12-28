package protocolcodec

import (
	"bytes"
	"encoding/json"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// chatExtraContent is the extra_content object of a Chat tool call, or nil for
// any other value: a provider's reply is never refused for what it puts there.
func chatExtraContent(raw json.RawMessage) json.RawMessage {
	raw = bytes.TrimSpace(raw)
	if len(raw) == 0 || raw[0] != '{' {
		return nil
	}
	return raw
}

// An empty object in a stream can precede the call's actual extra_content.
func hasStreamExtraContent(raw json.RawMessage) bool {
	raw = chatExtraContent(raw)
	return len(raw) > 2 && len(bytes.TrimSpace(raw[1:len(raw)-1])) != 0
}

// validateChatExtraContent refuses a client's extra_content that is not an
// object. A null means the call has none.
func validateChatExtraContent(raw json.RawMessage) error {
	if !jsonFieldPresent(raw) || chatExtraContent(raw) != nil {
		return nil
	}
	token, err := json.NewDecoder(bytes.NewReader(raw)).Token()
	return invalidTypeError("messages[].tool_calls[].extra_content", "an object", jsonTokenName(token), err)
}

func chatCallsHaveNullExtraContent(messages []chatMessageWire) bool {
	for _, message := range messages {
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
	if state.hasExtraContent || !hasStreamExtraContent(call.ExtraContent) {
		return nil
	}
	state.hasExtraContent = true
	return call.ExtraContent
}
