package extproc

import (
	"errors"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

// These limits apply to persistence preparation, independently of ingress body
// limits. Oversized snapshots are rejected intact, preserving session stride.
const (
	maxMemorySnapshotMessages = 256
	maxMemorySnapshotBytes    = 1 << 20
	maxMemorySnapshotNodes    = 4096
	maxMemorySnapshotDepth    = 32
)

var errMemoryHistoryTooLarge = errors.New("memory history exceeds snapshot budget")

type memoryHistoryBudget struct {
	bytes, nodes, messages int
}

func takeMemoryBudget(remaining *int, count int) bool {
	if count > *remaining {
		return false
	}
	*remaining -= count
	return true
}

func (b *memoryHistoryBudget) strings(values ...string) bool {
	for _, value := range values {
		if !takeMemoryBudget(&b.bytes, len(value)) {
			return false
		}
	}
	return true
}

// validateMemorySnapshotBudget walks only bounded structure and string lengths
// before admission, cloning, JSON decoding, text joining, or think-tag stripping.
func validateMemorySnapshotBudget(messages []llmprotocol.Message, retained []*responseapi.StoredResponse, response *llmprotocol.Response) error {
	b := memoryHistoryBudget{
		bytes:    maxMemorySnapshotBytes,
		nodes:    maxMemorySnapshotNodes,
		messages: maxMemorySnapshotMessages,
	}
	if !b.assistantResponse(response) {
		return errMemoryHistoryTooLarge
	}
	if !takeMemoryBudget(&b.messages, len(messages)) {
		return errMemoryHistoryTooLarge
	}
	for _, message := range messages {
		if !b.strings(message.ID, string(message.Role)) || !b.contents(message.Content, 0) {
			return errMemoryHistoryTooLarge
		}
	}
	if len(retained) > 0 {
		if !takeMemoryBudget(&b.nodes, len(retained)) {
			return errMemoryHistoryTooLarge
		}
		for _, stored := range retained {
			if stored == nil {
				continue
			}
			if !takeMemoryBudget(&b.messages, len(stored.Input)) || !b.storedOutput(stored) {
				return errMemoryHistoryTooLarge
			}
			for _, input := range stored.Input {
				if !takeMemoryBudget(&b.bytes, len(input.Content)) || !b.strings(input.Role) {
					return errMemoryHistoryTooLarge
				}
			}
		}
	}
	return nil
}

// Match appendOutputMessages: OutputText replaces all output items. Otherwise
// only nonempty output_text parts of message items enter the snapshot. Bound
// fallback traversal separately so ignored items cannot cause unbounded work.
func (b *memoryHistoryBudget) storedOutput(stored *responseapi.StoredResponse) bool {
	if stored.OutputText != "" {
		return takeMemoryBudget(&b.messages, 1) && b.strings(stored.OutputText)
	}
	if !takeMemoryBudget(&b.nodes, len(stored.Output)) {
		return false
	}
	for _, output := range stored.Output {
		if output.Type != "message" {
			continue
		}
		if !takeMemoryBudget(&b.nodes, len(output.Content)) {
			return false
		}
		hasText := false
		for _, part := range output.Content {
			if part.Type == "output_text" && part.Text != "" {
				hasText = true
				if !b.strings(part.Text) {
					return false
				}
			}
		}
		if hasText && (!takeMemoryBudget(&b.messages, 1) || !b.strings(output.Role)) {
			return false
		}
	}
	return true
}

// Count the primary assistant answer consumed by semanticAssistantContent:
// text, refusals, and each tool call's name, namespace, and arguments. Also
// charge generated audio conservatively at the admission boundary, even
// though today's text-only extraction does not retain the current response's
// audio. Charge raw bytes so stripping think tags cannot hide an oversized input.
func (b *memoryHistoryBudget) assistantResponse(response *llmprotocol.Response) bool {
	if response == nil {
		return true
	}
	if !takeMemoryBudget(&b.nodes, len(response.Output)) {
		return false
	}
	for _, item := range response.Output {
		if item.Role != llmprotocol.RoleAssistant {
			continue
		}
		if !takeMemoryBudget(&b.nodes, len(item.Content)) {
			return false
		}
		for _, content := range item.Content {
			if !b.generatedAudio(content.GeneratedAudio) {
				return false
			}
			switch content.Kind {
			case llmprotocol.ContentText, llmprotocol.ContentRefusal:
				if !b.strings(content.Text) {
					return false
				}
			case llmprotocol.ContentToolCall:
				if content.ToolCall != nil && !b.strings(content.ToolCall.Name, content.ToolCall.Namespace, content.ToolCall.Arguments) {
					return false
				}
			}
		}
	}
	return true
}

func (b *memoryHistoryBudget) contents(contents []llmprotocol.Content, depth int) bool {
	if depth > maxMemorySnapshotDepth || !takeMemoryBudget(&b.nodes, len(contents)) {
		return false
	}
	for _, c := range contents {
		if !b.strings(string(c.Kind), c.Text, c.MediaType, c.URL, c.Data, c.FileID,
			c.Filename, c.Detail, c.Signature, string(c.Reasoning)) || !takeMemoryBudget(&b.nodes, len(c.Citations)) {
			return false
		}
		for _, citation := range c.Citations {
			if !b.strings(citation.URL, citation.Title) {
				return false
			}
		}
		if c.Cache != nil && !b.strings(c.Cache.Type, c.Cache.TTL) {
			return false
		}
		if c.ToolCall != nil && !b.strings(c.ToolCall.ID, c.ToolCall.Name, c.ToolCall.Namespace, c.ToolCall.Arguments) {
			return false
		}
		if c.ToolResult != nil && (!b.strings(c.ToolResult.CallID) || !b.contents(c.ToolResult.Content, depth+1)) {
			return false
		}
		if !b.generatedAudio(c.GeneratedAudio) {
			return false
		}
		if c.GeneratedImage != nil {
			g := c.GeneratedImage
			if !b.strings(string(g.Status), g.PartialImage, g.Size, g.Quality, g.Background, g.OutputFormat) ||
				(g.Result != nil && !b.strings(*g.Result)) {
				return false
			}
		}
	}
	return true
}

// generatedAudio charges the artifact strings on both bounded admission walks.
// Expiry is fixed-width; its pointer is detached by the snapshot clone.
func (b *memoryHistoryBudget) generatedAudio(audio *llmprotocol.GeneratedAudio) bool {
	return audio == nil || b.strings(audio.ID, audio.Data, audio.Transcript)
}
