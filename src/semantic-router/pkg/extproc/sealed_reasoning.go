package extproc

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A model wants its reasoning back while its turn goes on. Without it the model
// starts each step of a tool loop from nothing. OpenAI gives it out in an encrypted
// item, Anthropic in a signed block, and only their own API has a place for it. Codex
// returns no reasoning at all that isn't encrypted, an open model's either. But the
// clients of every API return a model's opaque state, each in a place of its own. So
// they get the reasoning there, where the operator says so
// (config.ModelParams.SealedReasoning), and the model gets it from there again:
//
//   - A Messages client that asks for thinking gets a GPT's item as the signature of a
//     thinking block: vsr1.r.<model>.<check>.<item>.<state>
//   - A Chat client gets a GPT's or a Claude's in an entry of reasoning_details, a
//     field of OpenRouter's: vsr1.c.<model>.<check>.<sealedThought>
//   - A Responses client that asks for encrypted reasoning gets a Claude's and an open
//     model's as the encrypted_content of a reasoning item, in the same form.
//
// The Router remembers nothing of it. A seal is good for the model it names. For any
// other, or when it comes back changed, the reasoning is what it would be without: its
// words, unsigned. No provider ever sees a seal.
const (
	sealPrefix               = "vsr1."
	sealedResponsesReasoning = "r"
	sealedChatReasoning      = "c"

	// The client sends all of it again with every request. OpenAI writes a long
	// thought in many items of up to 10 KB, and Anthropic in one block.
	sealedItemBytes  = 64 << 10
	sealedReplyBytes = 1 << 20
)

func isSealed(signature string) bool { return strings.HasPrefix(signature, sealPrefix) }

func shortDigest(parts ...string) string {
	sum := sha256.Sum256([]byte(strings.Join(parts, "\x00")))
	return hex.EncodeToString(sum[:4])
}

// sealReasoning is an encrypted reasoning item of model's as a signature.
func sealReasoning(detail *llmprotocol.ReasoningDetail, model string) string {
	item := base64.RawURLEncoding.EncodeToString([]byte(detail.ID.Value)) + "." + detail.Data.Value
	return sealPrefix + strings.Join([]string{sealedResponsesReasoning, shortDigest(model), shortDigest(model, item), item}, ".")
}

// openReasoning is the item in a signature that sealReasoning made for model, nil
// for any other.
func openReasoning(signature, model string) *llmprotocol.ReasoningDetail {
	parts := strings.SplitN(strings.TrimPrefix(signature, sealPrefix), ".", 5)
	if !isSealed(signature) || len(parts) != 5 || parts[0] != sealedResponsesReasoning || parts[1] != shortDigest(model) ||
		parts[2] != shortDigest(model, parts[3]+"."+parts[4]) {
		return nil
	}
	id, _ := base64.RawURLEncoding.DecodeString(parts[3])
	return encryptedReasoning(string(id), parts[4])
}

func encryptedReasoning(id, state string) *llmprotocol.ReasoningDetail {
	return &llmprotocol.ReasoningDetail{
		Type:   llmprotocol.ReasoningDetailEncrypted,
		Format: llmprotocol.OptionalString{Present: true, Value: llmprotocol.ReasoningFormatResponses},
		ID:     llmprotocol.OptionalString{Present: id != "", Value: id},
		Data:   llmprotocol.OptionalString{Present: true, Value: state},
	}
}

// sealsReasoning reports whether the client of a request gets the reasoning of
// model sealed. The operator says so. A client also has to ask for thinking on the
// Messages API and for encrypted reasoning on the Responses API, since that is what
// it returns. The Chat API has no word for it, and a client that doesn't know the
// field leaves it alone.
func (r *OpenAIRouter) sealsReasoning(ctx *RequestContext, model string) bool {
	if r == nil || r.Config == nil || ctx == nil || !ctx.clientCarries && ctx.SourceFormat != llmprotocol.OpenAIChatV1 {
		return false
	}
	client := map[llmprotocol.WireFormat]string{
		llmprotocol.AnthropicMessagesV1: config.SealedReasoningMessages,
		llmprotocol.OpenAIChatV1:        config.SealedReasoningChat,
		llmprotocol.OpenAIResponsesV1:   config.SealedReasoningResponses,
	}[ctx.SourceFormat]
	return slices.Contains(r.Config.ModelConfig[model].SealedReasoning, client)
}

// reasoningSealer seals the reasoning of one reply for its client.
type reasoningSealer struct {
	model  string
	sealed int // bytes so far
	// full says that a piece didn't fit. None is sealed after it: a model leaves
	// out, or refuses, reasoning that others are missing before.
	full bool
	// block is where a stream's client has the words of the item under way.
	block int
	// format is what a Chat or a Responses client calls a seal, "" for a Messages
	// client. next has the place of the next thought, words what it said so far,
	// and count the thoughts sealed.
	format string
	next   sealedThought
	words  strings.Builder
	count  int64
}

// reasoningSealer is nil for a reply without such reasoning for its client.
func (r *OpenAIRouter) reasoningSealer(ctx *RequestContext, backend llmprotocol.WireFormat, model string) *reasoningSealer {
	if !r.sealsReasoning(ctx, model) || backend == ctx.SourceFormat {
		return nil
	}
	switch ctx.SourceFormat {
	case llmprotocol.OpenAIChatV1:
		return &reasoningSealer{model: model, format: llmprotocol.ReasoningFormatSealed}
	case llmprotocol.OpenAIResponsesV1:
		return &reasoningSealer{model: model, format: llmprotocol.ReasoningFormatResponses}
	}
	if backend != llmprotocol.OpenAIResponsesV1 {
		return nil // An open model's thinking is a thinking block as it is.
	}
	return &reasoningSealer{model: model}
}

// seal turns an encrypted item into the signature of a thinking block. It leaves
// any other content as it is, and an item that doesn't fit.
func (sealer *reasoningSealer) seal(content llmprotocol.Content) (llmprotocol.Content, bool) {
	if sealer == nil || sealer.full || !llmprotocol.IsResponsesReasoning(content.ReasoningDetail) {
		return content, false
	}
	signature := sealReasoning(content.ReasoningDetail, sealer.model)
	if sealer.full = len(signature) > sealedItemBytes || sealer.sealed+len(signature) > sealedReplyBytes; sealer.full {
		return content, false
	}
	sealer.sealed += len(signature)
	return llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Signature: signature}, true
}

// sealEvent seals the item that an event of a stream brings, in the block of the
// item's words, which a client may not get, and reports whether a Messages client gets
// a seal with it.
func (sealer *reasoningSealer) sealEvent(event *llmprotocol.Event, wordless bool) bool {
	switch {
	case sealer == nil:
		return false
	case sealer.format != "":
		sealer.sealDetailEvent(event)
		return false
	case event.Content == nil || event.Content.Kind != llmprotocol.ContentReasoning:
		return false
	}
	content, sealed := sealer.seal(*event.Content)
	switch {
	case sealed:
		event.Content, event.ContentIndex = &content, sealer.block
	case event.Type == llmprotocol.EventOutputItemStarted || !wordless:
		sealer.block = event.ContentIndex
	}
	return sealed
}

// sealResponse seals the reasoning of a whole reply. The words that an item shows
// have the item for their signature. As thinking they are no summary any more.
func (sealer *reasoningSealer) sealResponse(response *llmprotocol.Response) {
	if sealer == nil || response == nil {
		return
	}
	for index := range response.Output {
		var contents []llmprotocol.Content
		for _, block := range response.Output[index].Content {
			if sealer.format != "" {
				contents = append(contents, sealer.sealDetail(block)...)
				continue
			}
			content, sealed := sealer.seal(block)
			if last := len(contents) - 1; sealed && last >= 0 && isUnsignedReasoning(contents[last]) {
				contents[last].Signature, contents[last].Reasoning = content.Signature, llmprotocol.ReasoningScopeText
				continue
			}
			contents = append(contents, content)
		}
		contents = append(contents, sealer.endPlainThought()...)
		response.Output[index].Content = contents
	}
}

func isUnsignedReasoning(content llmprotocol.Content) bool {
	return content.Kind == llmprotocol.ContentReasoning && content.Signature == "" && content.ReasoningDetail == nil
}

// openSealedReasoning gives model the reasoning its client carried for it in the
// form of its own API. The words the client saw with it stay behind: they are a
// summary, and the item has all of it.
func openSealedReasoning(request llmprotocol.Request, model string, target llmprotocol.WireFormat) llmprotocol.Request {
	var messages []llmprotocol.Message
	for index, message := range request.Messages {
		open := openThinkingBlocks
		switch {
		case slices.ContainsFunc(message.Content, isSealedBlock):
		case slices.ContainsFunc(message.Content, isSealedDetail):
			open = openReasoningDetails
		default:
			if messages != nil {
				messages = append(messages, message)
			}
			continue
		}
		if messages == nil {
			messages = slices.Clone(request.Messages[:index])
		}
		if message.Content = open(message.Content, model, target); len(message.Content) > 0 {
			messages = append(messages, message)
		}
	}
	if messages == nil {
		return request
	}
	request.Messages = messages
	request.Generation++
	return request
}

func isSealedBlock(content llmprotocol.Content) bool {
	return content.Kind == llmprotocol.ContentReasoning && isSealed(content.Signature)
}

// isSealedDetail reports whether a Chat or a Responses client returns a seal with
// content.
func isSealedDetail(content llmprotocol.Content) bool {
	detail := content.ReasoningDetail
	return llmprotocol.IsSealedReasoning(detail) || llmprotocol.IsResponsesReasoning(detail) && isSealed(detail.Data.Value)
}

// openThinkingBlocks opens the seals in a Messages client's reply.
func openThinkingBlocks(sealed []llmprotocol.Content, model string, target llmprotocol.WireFormat) []llmprotocol.Content {
	var contents []llmprotocol.Content
	for _, content := range sealed {
		if !isSealedBlock(content) {
			contents = append(contents, content)
			continue
		}
		detail := openReasoning(content.Signature, model)
		if detail == nil || target != llmprotocol.OpenAIResponsesV1 {
			if content.Signature = ""; content.Text != "" {
				contents = append(contents, content)
			}
			continue
		}
		for len(contents) > 0 && isUnsignedReasoning(contents[len(contents)-1]) {
			contents = contents[:len(contents)-1]
		}
		contents = append(contents, llmprotocol.Content{Kind: llmprotocol.ContentReasoning, ReasoningDetail: detail})
	}
	return contents
}
