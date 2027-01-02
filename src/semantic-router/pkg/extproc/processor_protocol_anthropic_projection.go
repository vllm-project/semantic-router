package extproc

import (
	"bytes"
	"encoding/json"
	"fmt"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// projectAnthropicRequestForBackend keeps the public request intact while
// deriving the controls that a different backend wire format can honor. The
// same projection is used for selection, final qualification, and encoding.
func (r *OpenAIRouter) projectAnthropicRequestForBackend(
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, error) {
	projected, _, err := r.projectAnthropicRequestForBackendWithDiagnostics(request, model, target)
	return projected, err
}

func (r *OpenAIRouter) projectAnthropicRequestForBackendWithDiagnostics(
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics, error) {
	if request.Trusted.SourceFormat != llmprotocol.AnthropicMessagesV1 ||
		(target != llmprotocol.OpenAIChatV1 && target != llmprotocol.OpenAIResponsesV1) {
		return request, nil, nil
	}
	projected := request
	changed := false
	if len(request.ContextManagement) > 0 {
		if !noopAnthropicContextManagement(request.ContextManagement) {
			return request, nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "lossy_translation",
				"the selected backend cannot apply Anthropic context_management edits", nil)
		}
		projected.ContextManagement = nil
		changed = true
	}
	switch request.ReasoningMode {
	case llmprotocol.ReasoningModeAdaptive, llmprotocol.ReasoningModeBetweenTools:
		// Adaptive means the model decides. An OpenAI-compatible backend's
		// default is the only portable representation; effort still translates.
		projected.ReasoningMode = ""
		changed = true
	case llmprotocol.ReasoningModeDisabled:
		// A generic Chat or Responses endpoint has no portable off switch.
		// Its configured family must provide a provider-specific one.
		if !anthropicBackendCanDisableReasoning(r.getModelReasoningFamily(model)) {
			return request, nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_capability",
				fmt.Sprintf("model %q has no configured reasoning-off control", model), nil)
		}
		// Here an effort is how much to think. Only a Claude has one without that.
		projected.ReasoningMode, projected.ReasoningEffort = "", ""
		changed = true
	}
	if changed {
		projected.Generation++ // The source envelope no longer describes this request.
	}
	projected, cacheDiagnostics := llmprotocol.ProjectAnthropicCacheDirectives(projected, target)
	return projected, cacheDiagnostics, nil
}

func anthropicBackendCanDisableReasoning(family *config.ReasoningFamilyConfig) bool {
	if !reasoningFamilyCanDisable(family) ||
		(len(family.Modes) > 0 && !reasoningFamilySupportsMode(family, string(llmprotocol.ReasoningModeDisabled))) {
		return false
	}
	// A top-level effort with no disabled sentinel cannot express off even if
	// the family metadata advertises the mode.
	return family.Type != config.ReasoningFamilyTypeTopLevelReasoningEffort || family.Disabled != ""
}

// Only keep:all has no effect. Restrict the accepted shape so a future edit
// option cannot be silently lost by an OpenAI-compatible backend.
func noopAnthropicContextManagement(raw json.RawMessage) bool {
	var object map[string]json.RawMessage
	if json.Unmarshal(raw, &object) != nil || len(object) != 1 {
		return false
	}
	rawEdits, found := object["edits"]
	rawEdits = bytes.TrimSpace(rawEdits)
	if !found || len(rawEdits) == 0 || rawEdits[0] != '[' {
		return false
	}
	var edits []map[string]json.RawMessage
	if json.Unmarshal(rawEdits, &edits) != nil {
		return false
	}
	for _, edit := range edits {
		if len(edit) != 2 {
			return false
		}
		var kind, keep string
		if json.Unmarshal(edit["type"], &kind) != nil ||
			json.Unmarshal(edit["keep"], &keep) != nil ||
			kind != "clear_thinking_20251015" || keep != "all" {
			return false
		}
	}
	return true
}

// omitCrossFormatReasoning keeps a model's reasoning from a Messages client that
// doesn't want to see it, or has turned thinking off for a model that always
// thinks.
func omitCrossFormatReasoning(ctx *RequestContext, backend llmprotocol.WireFormat) bool {
	return ctx != nil && ctx.SemanticRequest != nil &&
		ctx.SourceFormat == llmprotocol.AnthropicMessagesV1 &&
		backend != "" && backend != llmprotocol.AnthropicMessagesV1 &&
		(ctx.SemanticRequest.ReasoningDisplay == "omitted" || ctx.SemanticRequest.ReasoningMode == llmprotocol.ReasoningModeDisabled)
}

func explicitAnthropicReasoningDisabled(ctx *RequestContext, dispatch *providerDispatch) bool {
	return ctx != nil && dispatch != nil && thinkingIsOff(ctx.SemanticRequest) &&
		ctx.SourceFormat == llmprotocol.AnthropicMessagesV1 &&
		dispatch.targetFormat != llmprotocol.AnthropicMessagesV1
}

// thinkingIsOff reports a request whose thinking is turned off, by its client or by
// a decision for a Claude.
func thinkingIsOff(request *llmprotocol.Request) bool {
	return request != nil && request.ReasoningMode == llmprotocol.ReasoningModeDisabled
}

// offOrOn is what becomes of such a request at a model: "off", or "on" where its
// family always thinks. For any other request it is "".
func (r *OpenAIRouter) offOrOn(ctx *RequestContext, request *llmprotocol.Request, dispatch *providerDispatch) string {
	switch {
	case !thinkingIsOff(request):
		if r.noneIsASwitch(ctx, dispatch) {
			return "off"
		}
		return ""
	case alwaysThinks(r.getModelReasoningFamily(dispatch.effectiveBackendModel())):
		return "on"
	}
	return "off"
}

// preserveExplicitAnthropicReasoningOff keeps an Anthropic client's explicit
// thinking-off on a Chat or Responses backend, as the Chat path does. Adaptive
// thinking leaves the choice to the decision on every backend format.
func preserveExplicitAnthropicReasoningOff(request *llmprotocol.Request, target llmprotocol.WireFormat) bool {
	return request != nil && request.Trusted.SourceFormat == llmprotocol.AnthropicMessagesV1 &&
		target != llmprotocol.AnthropicMessagesV1 &&
		request.ReasoningMode == llmprotocol.ReasoningModeDisabled
}

// requestToolNamespaces reads the tools this request dispatched, whose flat names
// are the only ones a backend can answer with.
func requestToolNamespaces(ctx *RequestContext) llmprotocol.ToolNamespaces {
	if ctx == nil || ctx.SemanticRequest == nil {
		return nil
	}
	return llmprotocol.RequestToolNamespaces(ctx.SemanticRequest.Tools)
}

// requestCustomTools reads the custom tools this request sent a Messages
// backend as functions (projectCustomToolsForBackend), whose calls go back to
// the client as custom calls. They are keyed on flat names, so they are
// restored before namespaces are.
func requestCustomTools(ctx *RequestContext, backend llmprotocol.WireFormat) llmprotocol.CustomTools {
	if ctx == nil || ctx.SemanticRequest == nil || backend != llmprotocol.AnthropicMessagesV1 {
		return nil
	}
	return llmprotocol.RequestCustomTools(ctx.SemanticRequest.Tools)
}

func clientResponseMutation(ctx *RequestContext, backend llmprotocol.WireFormat) protocolcodec.ResponseMutation {
	return clientResponseMutationWithIDs(ctx, backend, nil, nil)
}

// chatClientNeedsCreated reports whether a Chat client's reply is being
// re-encoded from another backend format. Chat objects require `created`,
// and a Messages backend reports no creation time, so the mutations below
// supply the Router's time when the backend reported none, as they already
// do for Responses clients. Same-format Chat replies keep the backend's
// bytes and need no mutation.
func chatClientNeedsCreated(ctx *RequestContext, backend llmprotocol.WireFormat) bool {
	return ctx != nil && ctx.SourceFormat == llmprotocol.OpenAIChatV1 &&
		backend != "" && backend != llmprotocol.OpenAIChatV1
}

// clientResponseMutationWithIDs also gives the reply's tool calls the ids
// shorten returns (toolCallIDShortener), and seals its reasoning
// (reasoningSealer). A reply it leaves as decoded reports
// ErrResponseUnchanged, so a same-format client keeps the provider's bytes.
func clientResponseMutationWithIDs(ctx *RequestContext, backend llmprotocol.WireFormat, shorten func(string) string, sealer *reasoningSealer) protocolcodec.ResponseMutation {
	responseID := responseObjectPublicID(ctx)
	omitReasoning := omitCrossFormatReasoning(ctx, backend)
	namespaces := requestToolNamespaces(ctx)
	customs := requestCustomTools(ctx, backend)
	needsCreated := chatClientNeedsCreated(ctx, backend)
	rewrites := responseID != "" || omitReasoning || len(namespaces) > 0 || len(customs) > 0 || needsCreated || sealer != nil
	if !rewrites && shorten == nil {
		return nil
	}
	return func(response *llmprotocol.Response) error {
		if responseID != "" {
			// The Router owns the Responses object: its ID, and its creation
			// time when the backend reports none, as Messages backends don't.
			response.ID = responseID
			if response.CreatedAt.IsZero() {
				response.CreatedAt = time.Now().UTC()
			}
		}
		if needsCreated && response.CreatedAt.IsZero() {
			response.CreatedAt = time.Now().UTC()
		}
		customs.RestoreResponse(response)
		namespaces.RestoreResponse(response)
		sealer.sealResponse(response)
		if omitReasoning {
			omitResponseReasoning(response)
		}
		shortened := shortenResponseToolCallIDs(response, shorten)
		if !rewrites && !shortened {
			return protocolcodec.ErrResponseUnchanged
		}
		return nil
	}
}

func clientStreamMutation(ctx *RequestContext, backend llmprotocol.WireFormat) protocolcodec.StreamEventMutation {
	return clientStreamMutationWithIDs(ctx, backend, nil, nil)
}

// clientStreamMutationWithIDs also gives each streamed tool call the id
// shorten returns (toolCallIDShortener), and seals the reasoning
// (reasoningSealer), which comes with the end of its item.
func clientStreamMutationWithIDs(ctx *RequestContext, backend llmprotocol.WireFormat, shorten func(string) string, sealer *reasoningSealer) protocolcodec.StreamEventMutation {
	responseID := responseObjectPublicID(ctx)
	omitReasoning := omitCrossFormatReasoning(ctx, backend)
	namespaces := requestToolNamespaces(ctx)
	customs := requestCustomTools(ctx, backend).Stream()
	needsCreated := chatClientNeedsCreated(ctx, backend)
	if responseID == "" && !omitReasoning && len(namespaces) == 0 && customs == nil && shorten == nil && !needsCreated && sealer == nil {
		return nil
	}
	hiddenItems := make(map[int]struct{})
	return func(event *llmprotocol.Event) error {
		if responseID != "" {
			event.ResponseID = responseID
		}
		if (responseID != "" || needsCreated) && event.CreatedAt.IsZero() &&
			(event.Type == llmprotocol.EventResponseStarted || event.Type == llmprotocol.EventResponseFailed) {
			event.CreatedAt = time.Now().UTC()
		}
		customs.Restore(event)
		event.ToolCall = shortenToolCallID(namespaces.RestoreCall(event.ToolCall), shorten)
		if event.Content != nil && event.Content.ToolCall != nil && shorten != nil {
			content := *event.Content
			content.ToolCall = shortenToolCallID(content.ToolCall, shorten)
			event.Content = &content
		}
		if sealer.sealEvent(event, omitReasoning) || !omitReasoning {
			return nil
		}
		switch event.Type {
		case llmprotocol.EventOutputItemStarted:
			// Sealed reasoning comes without its words.
			if sealer == nil && event.Content != nil && event.Content.Kind == llmprotocol.ContentReasoning {
				hiddenItems[event.ItemIndex] = struct{}{}
				return protocolcodec.ErrOmitStreamEvent
			}
		case llmprotocol.EventReasoningDelta:
			return protocolcodec.ErrOmitStreamEvent
		case llmprotocol.EventOutputItemCompleted:
			if _, hidden := hiddenItems[event.ItemIndex]; hidden {
				delete(hiddenItems, event.ItemIndex)
				return protocolcodec.ErrOmitStreamEvent
			}
		}
		return nil
	}
}

func omitResponseReasoning(response *llmprotocol.Response) {
	if response == nil {
		return
	}
	response.Output = withoutReasoningOutputItems(response.Output)
	for alternative := range response.Alternatives {
		response.Alternatives[alternative] = withoutReasoningOutputItems(response.Alternatives[alternative])
	}
}

func withoutReasoningOutputItems(items []llmprotocol.OutputItem) []llmprotocol.OutputItem {
	kept := make([]llmprotocol.OutputItem, 0, len(items))
	for _, item := range items {
		content := withoutReasoningContent(item.Content)
		if len(item.Content) > 0 && len(content) == 0 {
			continue
		}
		item.Content = content
		kept = append(kept, item)
	}
	return kept
}

// withoutReasoningContent keeps sealed reasoning without its words, as Anthropic
// does with thinking that a client wants omitted.
func withoutReasoningContent(content []llmprotocol.Content) []llmprotocol.Content {
	kept := make([]llmprotocol.Content, 0, len(content))
	for _, block := range content {
		if isSealed(block.Signature) {
			block.Text = ""
		}
		if block.Kind != llmprotocol.ContentReasoning || isSealed(block.Signature) {
			kept = append(kept, block)
		}
	}
	return kept
}

// shortenToolCallID returns call with the id shorten gives it, as a copy when
// the id changes.
func shortenToolCallID(call *llmprotocol.ToolCall, shorten func(string) string) *llmprotocol.ToolCall {
	if call == nil || call.ID == "" || shorten == nil {
		return call
	}
	short := shorten(call.ID)
	if short == call.ID {
		return call
	}
	renamed := *call
	renamed.ID = short
	return &renamed
}
