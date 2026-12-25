package extproc

import (
	"crypto/sha256"
	"encoding/hex"
	"slices"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A model signs its reasoning, such as Anthropic's thinking blocks, so that the
// reasoning can come back to it in later turns, and another model may refuse
// that signature: Claude-Fable-5-2 answers an empty 500 to a request whose
// history holds one thinking block Claude-Opus-5-5 signed. The Router remembers
// which model signed each block it hands a session's client, and leaves out of
// a request the blocks of earlier turns that another model signed. The turn in
// progress keeps its blocks, since a model must find its thinking in the tool
// loop it is answering, and so do blocks the session does not know.

// routerReasoningSigners keeps, per session, the model that signed each block
// of reasoning, by a digest of its signature.
var routerReasoningSigners = newSessionMemo("reasoning-signers", sessionMemoLimit, sessionMemoBytes)

func resetReasoningSignersForTesting() {
	routerReasoningSigners = newSessionMemo("reasoning-signers", sessionMemoLimit, sessionMemoBytes)
}

// reasoningSignature is the opaque part of a signed block of reasoning: a
// thinking block's signature, a redacted block's data, or a typed detail's
// signature or encrypted data. It is "" for unsigned reasoning and any other
// content.
func reasoningSignature(content llmprotocol.Content) string {
	if content.Kind != llmprotocol.ContentReasoning {
		return ""
	}
	if content.Signature != "" {
		return content.Signature
	}
	if detail := content.ReasoningDetail; detail != nil {
		if detail.Signature.Value != "" {
			return detail.Signature.Value
		}
		return detail.Data.Value
	}
	return ""
}

func reasoningSignatureKey(signature string) string {
	sum := sha256.Sum256([]byte(signature))
	return hex.EncodeToString(sum[:16])
}

// recordReasoningSigners remembers model as the signer of the signed reasoning
// in a reply the session's client receives.
func (r *OpenAIRouter) recordReasoningSigners(ctx *RequestContext, response *llmprotocol.Response, model string) {
	scope := sessionMemoScope(ctx)
	if scope == "" || response == nil || model == "" {
		return
	}
	ttl, now := r.sessionMemoTTL(), time.Now()
	for _, items := range append([][]llmprotocol.OutputItem{response.Output}, response.Alternatives...) {
		for _, item := range items {
			for _, content := range item.Content {
				if signature := reasoningSignature(content); signature != "" {
					routerReasoningSigners.put(sessionMemoKey{scope: scope, id: reasoningSignatureKey(signature)}, "", model, ttl, now)
				}
			}
		}
	}
}

// projectReasoningSigners sends model the request without the signed reasoning
// of earlier turns that the session's record names another model as signer
// of. An assistant turn left with no content goes too.
func (r *OpenAIRouter) projectReasoningSigners(ctx *RequestContext, request llmprotocol.Request, model string) llmprotocol.Request {
	scope := sessionMemoScope(ctx)
	if scope == "" || model == "" {
		return request
	}
	ttl, now, newest := r.sessionMemoTTL(), time.Now(), newestReply(request.Messages)
	var messages []llmprotocol.Message
	for index, message := range request.Messages[:turnInProgress(request.Messages)] {
		signedByAnother := func(content llmprotocol.Content) bool {
			signature := reasoningSignature(content)
			if signature == "" {
				return false
			}
			entry, ok := routerReasoningSigners.getHeld(sessionMemoKey{scope: scope, id: reasoningSignatureKey(signature)}, index >= newest, ttl, now)
			return ok && entry.model != model
		}
		if message.Role != llmprotocol.RoleAssistant || !slices.ContainsFunc(message.Content, signedByAnother) {
			continue
		}
		if messages == nil {
			messages = slices.Clone(request.Messages)
		}
		messages[index].Content = slices.DeleteFunc(slices.Clone(message.Content), signedByAnother)
	}
	if messages == nil {
		return request
	}
	request.Messages = slices.DeleteFunc(messages, func(message llmprotocol.Message) bool {
		return message.Role == llmprotocol.RoleAssistant && len(message.Content) == 0
	})
	request.Generation++ // The source envelope still carries the client's history.
	return request
}

// turnInProgress is the index of the user message that opened the turn in
// progress: the last one that does not continue a tool loop, as text a client
// sends beside its tool results does. The messages from it on, the turn's
// tool loop among them, belong to that turn.
func turnInProgress(messages []llmprotocol.Message) int {
	for index := len(messages) - 1; index >= 0; index-- {
		if messages[index].Role == llmprotocol.RoleUser && !messages[index].WithToolResults {
			return index
		}
	}
	return 0
}
