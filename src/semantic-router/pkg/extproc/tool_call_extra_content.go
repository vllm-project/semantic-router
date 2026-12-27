package extproc

import (
	"slices"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// Gemini's Chat API puts a thought signature in a tool call's extra_content,
// and Gemini 3 refuses the call's result unless the signature comes back with
// the call. A Chat client receives the object with the call, but many clients
// keep only the members OpenAI defines, and the Responses and Messages APIs
// have no place for it. The Router therefore remembers the object for the
// session and gives it back to Gemini, or to the model that sent it. Any other
// model gets the call without it, since a backend may refuse a member it does
// not know.

const (
	geminiProviderType   = "gemini"
	vertexAIProviderType = "vertex-ai"
)

// routerToolCallExtraContent keeps, per session, the extra_content of each
// tool call by the id the client holds, with the model that made the call.
var routerToolCallExtraContent = newSessionMemo("tool-call-extra-content", sessionMemoLimit, sessionMemoBytes)

// toolCallExtraContentTTL keeps the object as long as the record of a block of
// reasoning, since the client sends the call for as long as it keeps the
// conversation.
func (r *OpenAIRouter) toolCallExtraContentTTL() time.Duration {
	return max(r.sessionMemoTTL(), reasoningRecordMinTTL)
}

// recordToolCallExtraContent remembers the extra_content of the tool calls in
// a reply of model that the session's client receives.
func (r *OpenAIRouter) recordToolCallExtraContent(ctx *RequestContext, response *llmprotocol.Response, model string) {
	scope := sessionMemoScope(ctx)
	if scope == "" || response == nil || model == "" {
		return
	}
	received := *response
	if ctx.SourceFormat == llmprotocol.AnthropicMessagesV1 {
		source, _ := responseWireFormats(ctx)
		received = protocolcodec.AnthropicReplyIdentifiers(source, received)
	}
	ttl, now := r.toolCallExtraContentTTL(), time.Now()
	for _, items := range append([][]llmprotocol.OutputItem{received.Output}, received.Alternatives...) {
		for _, item := range items {
			for _, content := range item.Content {
				if call := content.ToolCall; call != nil && call.ID != "" && len(call.ExtraContent) != 0 {
					key := sessionMemoKey{scope: scope, id: issuedShortToolCallID(call.ID)}
					routerToolCallExtraContent.put(key, string(call.ExtraContent), model, ttl, now)
				}
			}
		}
	}
}

// losesToolCallExtraContent reports whether the reply has a tool call with
// extra_content that the client's API cannot carry.
func losesToolCallExtraContent(ctx *RequestContext) bool {
	if ctx.SemanticResponse == nil || (ctx.SourceFormat != llmprotocol.OpenAIResponsesV1 && ctx.SourceFormat != llmprotocol.AnthropicMessagesV1) {
		return false
	}
	signed := func(content llmprotocol.Content) bool {
		return content.ToolCall != nil && len(content.ToolCall.ExtraContent) != 0
	}
	for _, items := range append([][]llmprotocol.OutputItem{ctx.SemanticResponse.Output}, ctx.SemanticResponse.Alternatives...) {
		if slices.ContainsFunc(items, func(item llmprotocol.OutputItem) bool { return slices.ContainsFunc(item.Content, signed) }) {
			return true
		}
	}
	return false
}

// projectToolCallExtraContent gives model the extra_content of each tool call
// in the history if it is a Gemini model or made that call, from the client
// or else from the session's record, and leaves it out otherwise. It runs
// while the calls still have the ids the client holds.
func (r *OpenAIRouter) projectToolCallExtraContent(
	ctx *RequestContext,
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics) {
	chat := target == llmprotocol.OpenAIChatV1
	gemini := chat && r.servesGemini(model)
	scope, ttl, now, newest := sessionMemoScope(ctx), r.toolCallExtraContentTTL(), time.Now(), newestReply(request.Messages)
	project := func(index int, call llmprotocol.ToolCall) llmprotocol.ToolCall {
		var remembered sessionMemoEntry
		if chat && scope != "" && call.ID != "" && (!gemini || len(call.ExtraContent) == 0) {
			key := sessionMemoKey{scope: scope, id: issuedShortToolCallID(call.ID)}
			if !gemini && len(call.ExtraContent) == 0 {
				// A gateway may have signed the call locally even if the client dropped the object.
				remembered, _ = routerToolCallExtraContent.getLocal(key, ttl, now)
			} else {
				remembered, _ = routerToolCallExtraContent.getHeld(key, index >= newest, ttl, now)
			}
		}
		switch {
		case !gemini && (remembered.model == "" || remembered.model != model):
			call.ExtraContent = nil
		case len(call.ExtraContent) == 0 && remembered.value != "":
			call.ExtraContent = []byte(remembered.value)
		}
		return call
	}
	var messages []llmprotocol.Message
	dropped := false
	for index, message := range request.Messages {
		cloned := false
		for position, content := range message.Content {
			if content.ToolCall == nil {
				continue
			}
			call := project(index, *content.ToolCall)
			if len(call.ExtraContent) == len(content.ToolCall.ExtraContent) {
				continue
			}
			dropped = dropped || len(call.ExtraContent) == 0
			if messages == nil {
				messages = slices.Clone(request.Messages)
			}
			if !cloned {
				messages[index].Content, cloned = slices.Clone(message.Content), true
			}
			messages[index].Content[position].ToolCall = &call
		}
	}
	if messages == nil {
		return request, nil
	}
	request.Messages = messages
	request.Generation++ // The source envelope still carries the client's calls.
	if !dropped {
		return request, nil
	}
	return request, llmprotocol.Diagnostics{{
		Source: request.Trusted.SourceFormat, Target: target, Field: "tool_calls.extra_content",
		Action: llmprotocol.DiagnosticDropped, Reason: "only Gemini and the model that made a tool call receive its extra_content",
	}}
}

// servesGemini reports whether one of Google's Gemini APIs serves model.
func (r *OpenAIRouter) servesGemini(model string) bool {
	provider, err := r.providerTypeForModel(model)
	return err == nil && (provider == geminiProviderType || provider == vertexAIProviderType)
}
