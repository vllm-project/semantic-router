package protocolcodec

import (
	"bytes"
	"encoding/json"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// chatMistralContentBlockWire models one item in Mistral's structured
// reasoning response content array: either a ThinkChunk (type "thinking") or a
// TextChunk (type "text").
type chatMistralContentBlockWire struct {
	Type     string                        `json:"type"`
	Text     *string                       `json:"text,omitempty"`
	Thinking []chatMistralThinkingPartWire `json:"thinking,omitempty"`
	Closed   *bool                         `json:"closed,omitempty"`
}

// chatMistralThinkingPartWire models one text fragment inside a Mistral
// ThinkChunk's thinking array.
type chatMistralThinkingPartWire struct {
	Type string  `json:"type"`
	Text *string `json:"text,omitempty"`
}

type chatMistralContentParts struct {
	thinkingText string
	answerText   string
	hasText      bool
}

func chatChoicesHaveStructuredContent(choices []chatChoiceWire) bool {
	for _, choice := range choices {
		if hasJSONArrayEnvelope(choice.Message.Content) {
			return true
		}
	}
	return false
}

func hasJSONArrayEnvelope(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) > 0 && trimmed[0] == '['
}

// decodeChatMistralContentParts validates and extracts thinking and answer text
// from Mistral's documented reasoning content array (thinking + text blocks).
// Buffered replies require a thinking block so canonical OpenAI Chat responses
// remain strict (string or null only), while streaming delta chunks may carry
// text-only block lists.
func decodeChatMistralContentParts(raw json.RawMessage, policy llmprotocol.Policy, requireThinking bool) (chatMistralContentParts, error) {
	var blocks []chatMistralContentBlockWire
	if err := decodeProviderValue(raw, &blocks, policy); err != nil {
		return chatMistralContentParts{}, invalidProviderResponseWithCause(
			"invalid_response_content",
			invalidChatResponseContentMessage,
			err,
		)
	}
	limit := policy.Limits.ContentBlocks
	if limit > 0 && len(blocks) > limit {
		return chatMistralContentParts{}, invalidProviderResponse("content_blocks_limit", "Upstream response content block limit exceeded")
	}

	var (
		thinkingText strings.Builder
		answerText   strings.Builder
		hasThinking  bool
		hasText      bool
		thinkingPart int
	)
	for _, block := range blocks {
		switch block.Type {
		case "thinking":
			if block.Text != nil || block.Thinking == nil {
				return chatMistralContentParts{}, invalidProviderResponse("invalid_response_content", "Chat Completions thinking block is invalid")
			}
			thinkingPart += len(block.Thinking)
			if limit > 0 && thinkingPart > limit {
				return chatMistralContentParts{}, invalidProviderResponse("content_blocks_limit", "Upstream response content block limit exceeded")
			}
			for _, part := range block.Thinking {
				if part.Type != "text" || part.Text == nil {
					return chatMistralContentParts{}, invalidProviderResponse("invalid_response_content", "Chat Completions thinking block content must be text")
				}
				thinkingText.WriteString(*part.Text)
			}
			hasThinking = true
		case "text":
			if block.Thinking != nil || block.Closed != nil || block.Text == nil {
				return chatMistralContentParts{}, invalidProviderResponse("invalid_response_content", "Chat Completions text block is invalid")
			}
			answerText.WriteString(*block.Text)
			hasText = true
		default:
			return chatMistralContentParts{}, invalidProviderResponse("invalid_response_content", invalidChatResponseContentMessage)
		}
	}
	if !hasThinking && (requireThinking || !hasText) {
		return chatMistralContentParts{}, invalidProviderResponse("invalid_response_content", invalidChatResponseContentMessage)
	}

	return chatMistralContentParts{
		thinkingText: thinkingText.String(),
		answerText:   answerText.String(),
		hasText:      hasText,
	}, nil
}

// decodeChatMistralResponseContent decodes Mistral's documented reasoning
// response array into protocol-neutral reasoning and text content.
func decodeChatMistralResponseContent(raw json.RawMessage, policy llmprotocol.Policy) ([]llmprotocol.Content, error) {
	parts, err := decodeChatMistralContentParts(raw, policy, true)
	if err != nil {
		return nil, err
	}
	contents := make([]llmprotocol.Content, 0, 2)
	if parts.thinkingText != "" {
		contents = append(contents, llmprotocol.Content{
			Kind:      llmprotocol.ContentReasoning,
			Text:      parts.thinkingText,
			Reasoning: llmprotocol.ReasoningScopeText,
		})
	}
	if parts.hasText {
		contents = append(contents, llmprotocol.Content{
			Kind: llmprotocol.ContentText,
			Text: parts.answerText,
		})
	}
	return contents, nil
}
