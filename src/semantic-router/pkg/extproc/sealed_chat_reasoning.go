package extproc

import (
	"encoding/json"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// sealedThought is a piece of a reply's reasoning as a Chat or a Responses client
// carries it. A Chat message has one place for all of the reasoning, so it says where
// in the reply it stood. It has its words as well: OpenCode sends reasoning_content
// back beside reasoning_details, and Pi doesn't. Codex returns a summary, and no other
// words. They are all that an open model wants back.
type sealedThought struct {
	// Text and Calls count the bytes of text and the tool calls before it.
	Text  int    `json:"text,omitempty"`
	Calls int    `json:"calls,omitempty"`
	Words string `json:"words,omitempty"`
	// ID and Encrypted are of a GPT's item, Signature is of a Claude's block. A
	// Redacted block is nothing else.
	ID        string `json:"id,omitempty"`
	Encrypted string `json:"encrypted_content,omitempty"`
	Signature string `json:"signature,omitempty"`
	Redacted  bool   `json:"redacted,omitempty"`
}

func sealThought(thought sealedThought, model string) string {
	payload, _ := json.Marshal(thought)
	owner := shortDigest(model)
	return sealPrefix + strings.Join([]string{sealedChatReasoning, owner, shortDigest(owner, string(payload)), string(payload)}, ".")
}

// openThought is the thought in a seal, nil when it came back changed, and whether
// it is model's.
func openThought(seal, model string) (thought *sealedThought, own bool) {
	parts := strings.SplitN(strings.TrimPrefix(seal, sealPrefix), ".", 4)
	if !isSealed(seal) || len(parts) != 4 || parts[0] != sealedChatReasoning || parts[2] != shortDigest(parts[1], parts[3]) ||
		json.Unmarshal([]byte(parts[3]), &thought) != nil {
		return nil, false
	}
	return thought, parts[1] == shortDigest(model)
}

// content is the thought in the form of the API it came from, false for any other.
func (thought *sealedThought) content(target llmprotocol.WireFormat) (llmprotocol.Content, bool) {
	switch {
	case target == llmprotocol.OpenAIResponsesV1 && thought.Encrypted != "":
		return llmprotocol.Content{Kind: llmprotocol.ContentReasoning, ReasoningDetail: encryptedReasoning(thought.ID, thought.Encrypted)}, true
	case target == llmprotocol.AnthropicMessagesV1 && thought.Redacted:
		return llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Signature: thought.Signature, Reasoning: llmprotocol.ReasoningScopeRedacted}, true
	case target == llmprotocol.AnthropicMessagesV1 && thought.Signature != "":
		return llmprotocol.Content{
			Kind: llmprotocol.ContentReasoning, Text: thought.Words, Signature: thought.Signature, Reasoning: llmprotocol.ReasoningScopeText,
		}, true
	case target == llmprotocol.OpenAIChatV1 && thought.Encrypted == "" && thought.Signature == "":
		return llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Text: thought.Words, Reasoning: llmprotocol.ReasoningScopeText}, true
	}
	return llmprotocol.Content{}, false
}

// sealDetailEvent is sealEvent for a Chat and a Responses client.
func (sealer *reasoningSealer) sealDetailEvent(event *llmprotocol.Event) {
	switch event.Type {
	case llmprotocol.EventOutputTextDelta:
		sealer.next.Text += len(event.Delta)
	case llmprotocol.EventOutputItemStarted:
		if event.ToolCall != nil {
			sealer.next.Calls++
		}
		if event.Content != nil && llmprotocol.IsRedactedReasoning(*event.Content) {
			sealer.sealEnd(event) // It comes whole with its start.
		}
	case llmprotocol.EventReasoningDelta:
		sealer.words.WriteString(event.Delta)
		if event.Content != nil {
			sealer.sealEnd(event)
		}
	}
}

// sealEnd puts the seal where event has the state that ends a thought.
func (sealer *reasoningSealer) sealEnd(event *llmprotocol.Event) {
	if seal, ended := sealer.endThought(*event.Content); ended {
		event.Content = &llmprotocol.Content{Kind: llmprotocol.ContentReasoning}
		if seal != nil {
			event.Content = seal
		}
	}
}

// sealDetail is what a Chat or a Responses client gets of a piece of a whole reply: of
// a thought its words and its seal.
func (sealer *reasoningSealer) sealDetail(content llmprotocol.Content) []llmprotocol.Content {
	switch content.Kind {
	case llmprotocol.ContentText:
		sealer.next.Text += len(content.Text)
	case llmprotocol.ContentToolCall:
		sealer.next.Calls++
	case llmprotocol.ContentReasoning:
		sealer.words.WriteString(content.Text)
		seal, ended := sealer.endThought(content)
		if !ended {
			return []llmprotocol.Content{content}
		}
		var pieces []llmprotocol.Content
		if seal != nil {
			pieces = append(pieces, *seal)
		}
		if content.Text != "" {
			content.Signature = ""
			pieces = append(pieces, content)
		}
		return pieces
	}
	return append(sealer.endPlainThought(), content)
}

// endThought seals the thought that ends with content, a GPT's item or a Claude's
// signature. The seal is nil when it doesn't fit.
func (sealer *reasoningSealer) endThought(content llmprotocol.Content) (seal *llmprotocol.Content, ended bool) {
	thought := sealer.next
	switch {
	case llmprotocol.IsResponsesReasoning(content.ReasoningDetail):
		thought.ID, thought.Encrypted = content.ReasoningDetail.ID.Value, content.ReasoningDetail.Data.Value
	case content.Signature != "":
		thought.Signature, thought.Redacted = content.Signature, llmprotocol.IsRedactedReasoning(content)
	default:
		return nil, false
	}
	thought.Words = sealer.words.String()
	sealer.words.Reset()
	return sealer.sealThought(thought), true
}

// endPlainThought seals the words of a whole reply's thought when it is nothing else,
// as an open model's. A Chat client returns such words itself.
func (sealer *reasoningSealer) endPlainThought() []llmprotocol.Content {
	if sealer.format != llmprotocol.ReasoningFormatResponses || sealer.words.Len() == 0 {
		return nil
	}
	thought := sealedThought{Words: sealer.words.String()}
	sealer.words.Reset()
	if seal := sealer.sealThought(thought); seal != nil {
		return []llmprotocol.Content{*seal}
	}
	return nil
}

// sealWords is endPlainThought for the item that a stream ends
// (llmprotocol.StreamContext.EncryptReasoning).
func (sealer *reasoningSealer) sealWords(words string) string {
	if words == "" {
		return ""
	}
	if seal := sealer.sealThought(sealedThought{Words: words}); seal != nil {
		return seal.ReasoningDetail.Data.Value
	}
	return ""
}

// sealThought is a thought in the client's form, nil when it doesn't fit.
func (sealer *reasoningSealer) sealThought(thought sealedThought) *llmprotocol.Content {
	data := sealThought(thought, sealer.model)
	if sealer.full = sealer.full || sealer.sealed+len(data) > sealedReplyBytes; sealer.full {
		return nil
	}
	sealer.sealed += len(data)
	index := sealer.count
	sealer.count++
	return &llmprotocol.Content{Kind: llmprotocol.ContentReasoning, ReasoningDetail: &llmprotocol.ReasoningDetail{
		Type: llmprotocol.ReasoningDetailEncrypted, Index: &index,
		Format: llmprotocol.OptionalString{Present: true, Value: sealer.format},
		Data:   llmprotocol.OptionalString{Present: true, Value: data},
	}}
}

// openReasoningDetails opens the seals in a Chat or a Responses client's reply. The
// model that thought it gets each thought where it stood. Any other gets the words in
// front of the answer, once, as from every such client.
func openReasoningDetails(sealed []llmprotocol.Content, model string, target llmprotocol.WireFormat) []llmprotocol.Content {
	var contents []llmprotocol.Content
	var thoughts []sealedThought
	words := ""
	for _, content := range sealed {
		if !isSealedDetail(content) {
			contents = append(contents, content)
			continue
		}
		thought, own := openThought(content.ReasoningDetail.Data.Value, model)
		if thought == nil {
			continue
		}
		words += thought.Words
		if _, readable := thought.content(target); own && readable {
			thoughts = append(thoughts, *thought)
		}
	}
	if len(thoughts) > 0 {
		return placeThoughts(thoughts, slices.DeleteFunc(contents, isUnsignedReasoning), target)
	}
	if words != "" && !slices.ContainsFunc(contents, isUnsignedReasoning) {
		return slices.Insert(contents, 0, llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Text: words, Reasoning: llmprotocol.ReasoningScopeText})
	}
	return contents
}

// placeThoughts puts thoughts back where they stood in a reply, which a Chat client
// returns with all of its text before the calls. The model checks the order.
func placeThoughts(thoughts []sealedThought, contents []llmprotocol.Content, target llmprotocol.WireFormat) []llmprotocol.Content {
	placed := make([]llmprotocol.Content, 0, len(contents)+len(thoughts)+1)
	text, calls := 0, 0
	put := func(due func(sealedThought) bool) {
		for len(thoughts) > 0 && due(thoughts[0]) {
			content, _ := thoughts[0].content(target)
			placed = append(placed, content)
			thoughts = thoughts[1:]
		}
	}
	for _, content := range contents {
		switch content.Kind {
		case llmprotocol.ContentToolCall:
			put(func(thought sealedThought) bool { return thought.Calls <= calls })
			calls++
		case llmprotocol.ContentText:
			for {
				put(func(thought sealedThought) bool { return thought.Calls == 0 && thought.Text <= text })
				if len(thoughts) == 0 || thoughts[0].Calls > 0 {
					break
				}
				cut := thoughts[0].Text - text
				if cut >= len(content.Text) || !utf8.RuneStart(content.Text[cut]) {
					break
				}
				before := content
				before.Text, before.Cache, content.Text = content.Text[:cut], nil, content.Text[cut:]
				placed = append(placed, before)
				text += cut
			}
			text += len(content.Text)
		}
		placed = append(placed, content)
	}
	put(func(sealedThought) bool { return true })
	return placed
}
