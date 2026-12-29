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

// A GPT wants its reasoning back while its turn goes on. Without it the model
// starts each step of a tool loop from nothing. OpenAI gives it out in an encrypted
// item, for which only the Responses API has a place. But the Messages API has one
// for a model's opaque state, the signature of a thinking block, and its clients
// send such a block back as they got it. So a Messages client that asks for thinking
// gets the item there, where the operator says so
// (config.ModelParams.SealedReasoning), and the model gets it from there again:
//
//	vsr1.<kind>.<model>.<check>.<item>.<state>
//
// The Router remembers nothing of it. A seal is good for the model it names. For any
// other, or when it comes back changed, the block is what it would be without: its
// words, unsigned. No provider ever sees a seal.
const (
	sealPrefix = "vsr1."
	// sealedResponsesReasoning is the kind of an encrypted reasoning item.
	sealedResponsesReasoning = "r"

	// The client sends all of it again with every request. OpenAI writes a long
	// thought in many items of up to 10 KB.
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
	return &llmprotocol.ReasoningDetail{
		Type:   llmprotocol.ReasoningDetailEncrypted,
		Format: llmprotocol.OptionalString{Present: true, Value: llmprotocol.ReasoningFormatResponses},
		ID:     llmprotocol.OptionalString{Present: len(id) > 0, Value: string(id)},
		Data:   llmprotocol.OptionalString{Present: true, Value: parts[4]},
	}
}

// sealsReasoning reports whether the client of a request gets the reasoning of
// model sealed: the operator says so, and the client asked for thinking. Only the
// Messages API has a word for that, and it has such a client return the blocks
// unchanged.
func (r *OpenAIRouter) sealsReasoning(ctx *RequestContext, model string) bool {
	return r != nil && r.Config != nil && ctx != nil && ctx.clientThinks &&
		slices.Contains(r.Config.ModelConfig[model].SealedReasoning, config.SealedReasoningMessages)
}

// reasoningSealer seals the encrypted reasoning of one reply for its client.
type reasoningSealer struct {
	model  string
	sealed int // bytes so far
	// full says that an item didn't fit. None is sealed after it: OpenAI leaves
	// out reasoning that others are missing before.
	full bool
	// block is where a stream's client has the words of the item under way.
	block int
}

// reasoningSealer is nil for a reply without encrypted reasoning for its client.
func (r *OpenAIRouter) reasoningSealer(ctx *RequestContext, backend llmprotocol.WireFormat, model string) *reasoningSealer {
	if backend != llmprotocol.OpenAIResponsesV1 || !r.sealsReasoning(ctx, model) {
		return nil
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
// item's words, which a client may not get, and reports whether there was one.
func (sealer *reasoningSealer) sealEvent(event *llmprotocol.Event, wordless bool) bool {
	if sealer == nil || event.Content == nil || event.Content.Kind != llmprotocol.ContentReasoning {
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
			content, sealed := sealer.seal(block)
			if last := len(contents) - 1; sealed && last >= 0 && isUnsignedReasoning(contents[last]) {
				contents[last].Signature, contents[last].Reasoning = content.Signature, llmprotocol.ReasoningScopeText
				continue
			}
			contents = append(contents, content)
		}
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
	sealed := func(content llmprotocol.Content) bool {
		return content.Kind == llmprotocol.ContentReasoning && isSealed(content.Signature)
	}
	var messages []llmprotocol.Message
	for index, message := range request.Messages {
		if !slices.ContainsFunc(message.Content, sealed) {
			if messages != nil {
				messages = append(messages, message)
			}
			continue
		}
		if messages == nil {
			messages = slices.Clone(request.Messages[:index])
		}
		var contents []llmprotocol.Content
		for _, content := range message.Content {
			if !sealed(content) {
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
		if message.Content = contents; len(contents) > 0 {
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
