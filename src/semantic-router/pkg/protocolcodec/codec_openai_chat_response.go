package protocolcodec

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func (OpenAIChatCodec) DecodeResponse(body []byte, policy llmprotocol.Policy) (llmprotocol.Response, llmprotocol.Envelope, llmprotocol.Diagnostics, error) {
	var wire chatResponseWire
	_, unknownFields, err := decodeChatProviderWire(body, &wire, policy)
	if err != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, err
	}
	if reservedErr := rejectRouterExtensionFields(unknownFields); reservedErr != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, reservedErr
	}
	if err := validateChatResponseResource(wire); err != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, err
	}
	if err := validateChatExecutionMetadata(wire.SystemFingerprint); err != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, err
	}
	response := decodeChatResponseEnvelope(wire)
	var diagnostics llmprotocol.Diagnostics
	appendUnknownFieldDiagnostics(&diagnostics, policy, llmprotocol.OpenAIChatV1, unknownFields)
	appendProviderFieldOmissions(&diagnostics, policy, llmprotocol.OpenAIChatV1, map[string]bool{
		"choices.message.tool_calls.function.TokenizedArguments": chatChoicesHaveTokenizedArguments(wire.Choices),
		"choices.message.tool_calls.index":                       chatChoicesHaveToolCallIndex(wire.Choices),
		"choices.message.provider_specific_fields":               chatChoicesHaveMessageProviderSpecificFields(wire.Choices),
		"choices.provider_specific_fields":                       chatChoicesHaveProviderSpecificFields(wire.Choices),
		"provider":                                               wire.Provider != nil,
		"choices.native_finish_reason":                           chatChoicesHaveNativeFinishReason(wire.Choices),
		"kv_transfer":                                            wire.hasLegacyKVTransferMetadata(),
		"metadata":                                               wire.hasMetadata(),
		"moderation":                                             len(wire.Moderation) > 0,
		"x_groq":                                                 len(wire.XGroq) > 0,
		"usage_breakdown":                                        wire.hasUsageBreakdown(),
		"citations":                                              wire.hasCitations(),
		"search_results":                                         wire.hasSearchResults(),
	}, "response request metadata is not model output")
	appendProviderFieldOmissions(&diagnostics, policy, llmprotocol.OpenAIChatV1, wire.vllmServingMetadata(), vllmServingMetadataReason)
	if vllmMetadataPresent(wire.Stats) {
		appendProviderFieldOmission(&diagnostics, policy, llmprotocol.OpenAIChatV1, "stats", lmStudioStatsReason)
	}
	if wire.hasTimeInfo() {
		// A same-format response replays the original bytes, so unlike the
		// shared family message this reason also states what the client sees.
		appendProviderFieldOmission(&diagnostics, policy, llmprotocol.OpenAIChatV1, "time_info",
			"provider serving timing metadata is not model output; a same-format replay forwards it unchanged")
	}
	emptyAnswers, err := decodeChatChoices(wire, &response, policy)
	if err != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, diagnostics, err
	}
	if err := decodeChatResponseUsage(wire.Usage, &response, &diagnostics, policy); err != nil {
		return llmprotocol.Response{}, llmprotocol.Envelope{}, diagnostics, err
	}
	// A same-format encode may replay the response byte-for-byte. OpenRouter's
	// provider, native finish reason and accounting decorations were dropped
	// from the neutral response, so render it again instead of leaking them.
	// LiteLLM's provider_specific_fields are similarly non-canonical and must
	// not be replayed. Mistral's structured thinking/text content arrays are
	// normalized to canonical string content and separate reasoning_content.
	needsReencode := wire.hasOpenRouterDecorations() || wire.hasLiteLLMDecorations() ||
		chatChoicesHaveReasoningDetails(wire.Choices) || chatChoicesHaveStructuredContent(wire.Choices) ||
		wire.hasDeepSeekDecorations()
	var replay []byte
	public := false
	if !needsReencode {
		if replay, public, err = publicChatResponseBody(body); err != nil {
			return llmprotocol.Response{}, llmprotocol.Envelope{}, diagnostics, invalidProviderResponse("invalid_upstream_json", "upstream response JSON is invalid")
		}
		if len(emptyAnswers) > 0 {
			// A reply that can't be edited is rendered again, which writes "" too.
			replay, public = writeEmptyChatContent(replay, emptyAnswers)
			needsReencode = !public
		}
	}
	envelope := responseEnvelope(llmprotocol.OpenAIChatV1, replay, response.Generation, response.SourceStopReason, policy)
	// Public bytes too large to keep are rendered again rather than forwarded.
	envelope.ResponseReencodeRequired = needsReencode || public && len(envelope.Response) == 0
	return response, envelope, diagnostics, nil
}

func (wire chatResponseWire) hasDeepSeekDecorations() bool {
	if wire.Usage == nil {
		return false
	}
	return wire.Usage.PromptCacheHitTokens != nil || wire.Usage.PromptCacheMissTokens != nil
}

func chatChoicesHaveNativeFinishReason(choices []chatChoiceWire) bool {
	for _, choice := range choices {
		if choice.NativeFinishReason != nil {
			return true
		}
	}
	return false
}

func (wire chatResponseWire) hasOpenRouterDecorations() bool {
	if wire.Provider != nil || chatChoicesHaveNativeFinishReason(wire.Choices) {
		return true
	}
	if wire.Usage == nil {
		return false
	}
	usage := wire.Usage
	return usage.Cost != nil || usage.IsBYOK != nil || usage.CostDetails != nil || usage.ServerToolUse != nil ||
		usage.PromptTokensDetails != nil && usage.PromptTokensDetails.VideoTokens != nil ||
		usage.CompletionTokensDetails != nil && usage.CompletionTokensDetails.ImageTokens != nil
}

func chatChoicesHaveProviderSpecificFields(choices []chatChoiceWire) bool {
	for _, choice := range choices {
		if len(choice.ProviderSpecificFields) > 0 {
			return true
		}
	}
	return false
}

func chatChoicesHaveMessageProviderSpecificFields(choices []chatChoiceWire) bool {
	for _, choice := range choices {
		if len(choice.Message.ProviderSpecificFields) > 0 {
			return true
		}
	}
	return false
}

func (wire chatResponseWire) hasLiteLLMDecorations() bool {
	return chatChoicesHaveProviderSpecificFields(wire.Choices) ||
		chatChoicesHaveMessageProviderSpecificFields(wire.Choices)
}

func chatChoicesHaveTokenizedArguments(choices []chatChoiceWire) bool {
	for _, choice := range choices {
		for _, call := range choice.Message.ToolCalls {
			if call.Function.TokenizedArguments != nil {
				return true
			}
		}
	}
	return false
}

func chatChoicesHaveToolCallIndex(choices []chatChoiceWire) bool {
	for _, choice := range choices {
		for _, call := range choice.Message.ToolCalls {
			if call.Index != nil {
				return true
			}
		}
	}
	return false
}

func decodeChatResponseUsage(
	wire *chatUsageWire,
	response *llmprotocol.Response,
	diagnostics *llmprotocol.Diagnostics,
	policy llmprotocol.Policy,
) error {
	if wire == nil {
		return nil
	}
	usage, err := decodeChatUsage(*wire)
	if err != nil {
		return err
	}
	response.Usage = usage
	appendProviderFieldOmissions(
		diagnostics, policy, llmprotocol.OpenAIChatV1,
		chatUsageFieldOmissions(*wire, "usage."), chatUsageOmissionReason,
	)
	return nil
}

const chatUsageOmissionReason = "provider accounting detail has no separate protocol-neutral bucket"

// chatUsageFieldOmissions lists usage detail with no neutral bucket. Buffered
// responses and final stream chunks share one usage wire, so they share this
// inventory and report the same omissions under their own field prefix.
func chatUsageFieldOmissions(wire chatUsageWire, prefix string) map[string]bool {
	return map[string]bool{
		prefix + "service_tier":                                         wire.ServiceTier != nil,
		prefix + "compute_units":                                        len(wire.ComputeUnits) > 0,
		prefix + "prompt_tokens_details.audio_tokens":                   wire.PromptTokensDetails != nil && wire.PromptTokensDetails.AudioTokens != 0,
		prefix + "prompt_tokens_details.image_tokens":                   wire.PromptTokensDetails != nil && wire.PromptTokensDetails.ImageTokens != 0,
		prefix + "prompt_tokens_details.video_tokens":                   wire.PromptTokensDetails != nil && wire.PromptTokensDetails.VideoTokens != nil,
		prefix + "prompt_tokens_details.text_tokens":                    wire.PromptTokensDetails != nil && wire.PromptTokensDetails.TextTokens != 0,
		prefix + "prompt_tokens_details.multimodal_tokens":              wire.PromptTokensDetails != nil && len(wire.PromptTokensDetails.MultimodalTokens) > 0,
		prefix + "completion_tokens_details.accepted_prediction_tokens": wire.CompletionTokensDetails != nil && wire.CompletionTokensDetails.AcceptedPredictionTokens != 0,
		prefix + "completion_tokens_details.audio_tokens":               wire.CompletionTokensDetails != nil && wire.CompletionTokensDetails.AudioTokens != 0,
		prefix + "completion_tokens_details.image_tokens":               wire.CompletionTokensDetails != nil && wire.CompletionTokensDetails.ImageTokens != nil,
		prefix + "completion_tokens_details.rejected_prediction_tokens": wire.CompletionTokensDetails != nil && wire.CompletionTokensDetails.RejectedPredictionTokens != 0,
		prefix + "completion_tokens_details.text_tokens":                wire.CompletionTokensDetails != nil && wire.CompletionTokensDetails.TextTokens != 0,
		prefix + "cost_in_usd_ticks":                                    wire.CostInUSDTicks != nil,
		prefix + "num_sources_used":                                     wire.NumSourcesUsed != nil && *wire.NumSourcesUsed != 0,
		prefix + "queue_time":                                           wire.QueueTime != nil,
		prefix + "prompt_time":                                          wire.PromptTime != nil,
		prefix + "completion_time":                                      wire.CompletionTime != nil,
		prefix + "total_time":                                           wire.TotalTime != nil,
		prefix + "cost":                                                 wire.Cost != nil,
		prefix + "is_byok":                                              wire.IsBYOK != nil,
		prefix + "cost_details":                                         wire.CostDetails != nil,
		prefix + "server_tool_use":                                      wire.ServerToolUse != nil,
		prefix + "prompt_cache_hit_tokens":                              wire.PromptCacheHitTokens != nil,
		prefix + "prompt_cache_miss_tokens":                             wire.PromptCacheMissTokens != nil,
	}
}

func decodeChatResponseEnvelope(wire chatResponseWire) llmprotocol.Response {
	response := llmprotocol.Response{
		Generation: 1, ID: wire.ID, Model: wire.Model,
		Usage: llmprotocol.Usage{State: llmprotocol.UsageUnavailable},
	}
	if wire.Created > 0 {
		response.CreatedAt = time.Unix(wire.Created, 0).UTC()
	}
	if wire.Error != nil {
		response.Error = &llmprotocol.ProtocolError{
			Category: decodeProviderErrorCategory(wire.Error.Type, string(wire.Error.Code)),
			Code:     string(wire.Error.Code), Message: wire.Error.Message, Parameter: wire.Error.Param,
			ProviderFramed: true,
		}
		response.StopReason = llmprotocol.StopError
	}
	return response
}

// decodeChatChoices also returns the indexes of the choices whose null content
// it read as an empty answer.
func decodeChatChoices(wire chatResponseWire, response *llmprotocol.Response, policy llmprotocol.Policy) ([]int, error) {
	choices, err := normalizedChatChoices(wire.Choices)
	if err != nil {
		return nil, err
	}
	var emptyAnswers []int
	for choiceIndex, choice := range choices {
		item, err := decodeChatChoiceItem(choice, wire.ID, policy)
		if err != nil {
			return nil, err
		}
		if chatNullReadAsEmptyAnswer(choice, item) {
			emptyAnswers = append(emptyAnswers, choice.Index)
		}
		if choiceIndex == 0 {
			response.Output = append(response.Output, item)
			response.Evidence.TokenLogprobs = decodeChatTokenLogprobs(choice.Logprobs)
			if choice.FinishReason != nil {
				response.SourceStopReason = *choice.FinishReason
				response.StopReason, response.MatchedStopSequence = decodeChatStopWithMatch(*choice.FinishReason, choice.StopReason, policy)
			}
			continue
		}
		response.Alternatives = append(response.Alternatives, []llmprotocol.OutputItem{item})
		var stop llmprotocol.StopReason
		var sourceStop string
		if choice.FinishReason != nil {
			sourceStop = *choice.FinishReason
			stop = decodeChatStop(*choice.FinishReason)
		}
		response.AlternativeStopReasons = append(response.AlternativeStopReasons, stop)
		response.AlternativeSourceStopReasons = append(response.AlternativeSourceStopReasons, sourceStop)
	}
	return emptyAnswers, nil
}

// chatNullReadAsEmptyAnswer reports a choice whose null content became empty
// text under a standard stop. A reply under a provider's own stop reason is still
// forwarded as it came.
func chatNullReadAsEmptyAnswer(choice chatChoiceWire, item llmprotocol.OutputItem) bool {
	return !jsonFieldPresent(choice.Message.Content) && len(item.Content) == 1 &&
		item.Content[0].Kind == llmprotocol.ContentText && item.Content[0].Text == "" &&
		choice.FinishReason != nil && !isProviderChatFinishReason(*choice.FinishReason)
}

// writeEmptyChatContent writes "" for the null content of the choices with these
// indexes and keeps the rest of the reply. A client sends the message back with
// its next request, and there the Router refuses null content without a tool
// call.
func writeEmptyChatContent(reply []byte, indexes []int) ([]byte, bool) {
	return editChatReplyMessages(reply, func(choice, message map[string]json.RawMessage) bool {
		index := 0
		if raw, found := choice["index"]; found && json.Unmarshal(raw, &index) != nil {
			return false
		}
		if !slices.Contains(indexes, index) {
			return false
		}
		message["content"] = json.RawMessage(`""`)
		return true
	})
}

func decodeChatChoiceItem(choice chatChoiceWire, responseID string, policy llmprotocol.Policy) (llmprotocol.OutputItem, error) {
	if err := validateChatChoiceExtensions(choice); err != nil {
		return llmprotocol.OutputItem{}, err
	}
	message, err := decodeChatResponseMessage(choice.Message, choice.Index, policy)
	if err != nil {
		return llmprotocol.OutputItem{}, err
	}
	item := llmprotocol.OutputItem{ID: message.ID, Role: message.Role, Content: message.Content}
	if len(item.Content) == 0 && choice.FinishReason != nil && chatStopExplainsEmptyReply(*choice.FinishReason) {
		// Represent the empty assistant reply as an empty text block, what
		// message.content "" decodes to, so buffered validation accepts it.
		item.Content = []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: ""}}
	}
	if item.ID == "" && policy.MissingStableIDs == llmprotocol.MissingIDGenerateStable {
		item.ID = llmprotocol.StableID("chat-response", responseID, fmt.Sprint(choice.Index))
	}
	return item, nil
}

// chatStopExplainsEmptyReply reports a finish_reason that a reply with
// message.content null and nothing else can end with. vLLM can send one when the
// model ends its turn with nothing to say, or when the output limit cuts it
// right after <tool_call>. Provider stops such as abort or error can also come
// before the first token. A tool-call stop that names no call remains an invalid
// reply.
func chatStopExplainsEmptyReply(reason string) bool {
	return isProviderChatFinishReason(reason) || llmprotocol.StopAllowsEmptyOutput(decodeChatStop(reason))
}

func decodeChatTokenLogprobs(wire *chatLogprobsWire) []llmprotocol.TokenLogprob {
	if wire == nil {
		return nil
	}
	tokens := make([]llmprotocol.TokenLogprob, 0, len(wire.Content))
	for _, token := range wire.Content {
		decoded := llmprotocol.TokenLogprob{Token: token.Token, Logprob: token.Logprob}
		for _, alternative := range token.TopLogprobs {
			decoded.Alternatives = append(decoded.Alternatives, llmprotocol.TokenLogprobAlternative{
				Token: alternative.Token, Logprob: alternative.Logprob,
			})
		}
		tokens = append(tokens, decoded)
	}
	return tokens
}

func decodeChatUsage(wire chatUsageWire) (llmprotocol.Usage, error) {
	usage := llmprotocol.Usage{
		State:           llmprotocol.UsageAvailable,
		InputUncached:   unknownCount(),
		InputCacheRead:  unknownCount(),
		InputCacheWrite: unknownCount(),
		OutputReasoning: unknownCount(),
		OutputOther:     unknownCount(),
		InputTotal:      authoritative(wire.PromptTokens),
		OutputTotal:     authoritative(wire.CompletionTokens),
		Total:           authoritative(wire.TotalTokens),
	}
	var cachedTokens *int64
	var cacheWriteTokens *int64
	var createdCacheTokens *int64
	var cacheCreationTokens *int64
	if wire.PromptTokensDetails != nil {
		cachedTokens = wire.PromptTokensDetails.CachedTokens
		cacheWriteTokens = wire.PromptTokensDetails.CacheWriteTokens
		createdCacheTokens = wire.PromptTokensDetails.CreatedCacheTokens
		cacheCreationTokens = wire.PromptTokensDetails.CacheCreationTokens
	}
	if cachedTokens == nil {
		cachedTokens = wire.PromptCacheHitTokens
	}
	if cachedTokens != nil || cacheWriteTokens != nil || createdCacheTokens != nil || cacheCreationTokens != nil {
		if err := decodeInputCacheUsage(&usage, cachedTokens, cacheWriteTokens, createdCacheTokens, cacheCreationTokens); err != nil {
			return llmprotocol.Usage{}, err
		}
	}
	if usage.InputUncached.Value == nil && wire.PromptCacheMissTokens != nil {
		if *wire.PromptCacheMissTokens >= 0 && *wire.PromptCacheMissTokens <= wire.PromptTokens {
			usage.InputUncached = authoritative(*wire.PromptCacheMissTokens)
		}
	}
	if wire.CompletionTokensDetails != nil {
		usage.OutputReasoning, usage.OutputOther = splitOutputUsage(
			wire.CompletionTokens, wire.CompletionTokensDetails.ReasoningTokens, llmprotocol.UsageDerived)
	}
	usage.BilledCost = llmprotocol.ProviderBilledCost(wire.TotalCost)
	return usage, nil
}

// splitOutputUsage splits an output total into reasoning and other tokens. A
// reasoning count above the total is an upstream accounting inconsistency, not
// a reason to reject the response, so the breakdown stays unknown and only the
// total is kept. A negative count still fails validation.
func splitOutputUsage(total, reasoning int64, otherProvenance llmprotocol.UsageProvenance) (llmprotocol.TokenCount, llmprotocol.TokenCount) {
	if reasoning < 0 {
		return authoritative(reasoning), unknownCount()
	}
	if reasoning > total {
		return unknownCount(), unknownCount()
	}
	return authoritative(reasoning), llmprotocol.TokenCount{
		Value: llmprotocol.Int64(total - reasoning), Provenance: otherProvenance,
	}
}

func (OpenAIChatCodec) EncodeResponse(response llmprotocol.Response, envelope llmprotocol.Envelope, policy llmprotocol.Policy) ([]byte, llmprotocol.Diagnostics, error) {
	for _, items := range append([][]llmprotocol.OutputItem{response.Output}, response.Alternatives...) {
		for _, item := range items {
			if err := requireReasoningRepresentation(llmprotocol.OpenAIChatV1, item.Content); err != nil {
				return nil, nil, err
			}
		}
	}

	if response.Error != nil {
		var diagnostics llmprotocol.Diagnostics
		if response.Usage.State == llmprotocol.UsageAvailable {
			appendAccountingOmission(&diagnostics, policy, envelope.Format, llmprotocol.OpenAIChatV1, "usage", "Chat Completions error envelopes cannot carry token usage")
		}
		return OpenAIChatCodec{}.EncodeTransportError(llmprotocol.TransportError{Error: response.Error}), diagnostics, nil
	}
	if envelope.CanReplay(llmprotocol.OpenAIChatV1, response.Generation, policy, true) {
		return append([]byte(nil), envelope.Response...), nil, nil
	}
	var diagnostics llmprotocol.Diagnostics
	finishReason, err := resolveChatFinishReason(&diagnostics, response.StopReason, response.SourceStopReason, envelope.Format, policy)
	if err != nil {
		return nil, diagnostics, err
	}
	appendChatCacheCreationOmission(&diagnostics, policy, envelope.Format, response.Usage)
	wire := chatResponseWire{ID: response.ID, Object: "chat.completion", Model: response.Model}
	if !response.CreatedAt.IsZero() {
		wire.Created = response.CreatedAt.Unix()
	}
	choices, err := encodeChatChoices(response, finishReason, envelope.Format, policy, &diagnostics)
	if err != nil {
		return nil, diagnostics, err
	}
	wire.Choices = choices
	wire.Usage = encodeChatUsage(response.Usage)
	body, err := marshalWire(wire)
	return body, diagnostics, err
}

func resolveChatFinishReason(
	diagnostics *llmprotocol.Diagnostics,
	stopReason llmprotocol.StopReason,
	sourceStop string,
	source llmprotocol.WireFormat,
	policy llmprotocol.Policy,
) (string, error) {
	if preserved, ok := preservedChatSourceStop(source, stopReason, sourceStop); ok {
		return preserved, nil
	}
	if err := appendChatStopReasonDiagnostic(diagnostics, stopReason, source, policy); err != nil {
		return "", err
	}
	return encodeChatStop(stopReason), nil
}

// preservedChatSourceStop keeps a validated Chat provider finish_reason when
// re-encoding a same-format Chat reply or stream so documented provider
// extensions survive re-encoding (for example after stripping provider
// decorations or rewriting the model) without failing as a lossy translation.
// Cross-protocol translations keep strict neutral stop-reason handling.
func preservedChatSourceStop(
	source llmprotocol.WireFormat,
	stopReason llmprotocol.StopReason,
	sourceStop string,
) (string, bool) {
	if source != "" && source != llmprotocol.OpenAIChatV1 {
		return "", false
	}
	if !isProviderChatFinishReason(sourceStop) || decodeChatStop(sourceStop) != stopReason {
		return "", false
	}
	return sourceStop, true
}

func appendChatStopReasonDiagnostic(
	diagnostics *llmprotocol.Diagnostics,
	stopReason llmprotocol.StopReason,
	source llmprotocol.WireFormat,
	policy llmprotocol.Policy,
) error {
	switch stopReason {
	case llmprotocol.StopPaused, llmprotocol.StopCanceled, llmprotocol.StopUnknown:
		return appendLossy(
			diagnostics, policy, source, llmprotocol.OpenAIChatV1,
			"response.stop_reason", "Chat Completions cannot represent the source terminal reason",
		)
	case llmprotocol.StopContextWindow:
		appendContextWindowProjection(diagnostics, policy, source, llmprotocol.OpenAIChatV1)
		return nil
	default:
		return nil
	}
}

func encodeChatChoices(
	response llmprotocol.Response,
	primaryFinishReason string,
	source llmprotocol.WireFormat,
	policy llmprotocol.Policy,
	diagnostics *llmprotocol.Diagnostics,
) ([]chatChoiceWire, error) {
	primary, err := encodeChatOutput(response.Output, 0, primaryFinishReason)
	if err != nil {
		return nil, err
	}
	choices := []chatChoiceWire{primary}
	for index, alternative := range response.Alternatives {
		finishReason := primaryFinishReason
		if index < len(response.AlternativeStopReasons) && response.AlternativeStopReasons[index] != "" {
			var altSourceStop string
			if index < len(response.AlternativeSourceStopReasons) {
				altSourceStop = response.AlternativeSourceStopReasons[index]
			}
			finishReason, err = resolveChatFinishReason(
				diagnostics, response.AlternativeStopReasons[index], altSourceStop, source, policy,
			)
			if err != nil {
				return nil, err
			}
		}
		choice, choiceErr := encodeChatOutput(alternative, index+1, finishReason)
		if choiceErr != nil {
			return nil, choiceErr
		}
		choices = append(choices, choice)
	}
	return choices, nil
}

func encodeChatOutput(items []llmprotocol.OutputItem, index int, finishReason string) (chatChoiceWire, error) {
	combined := llmprotocol.Message{Role: llmprotocol.RoleAssistant}
	for _, item := range items {
		if item.Role != "" {
			combined.Role = item.Role
		}
		combined.Content = append(combined.Content, item.Content...)
	}
	combined.Content = joinChatResponseText(combined.Content)
	message, err := encodeChatMessage(combined)
	if err != nil {
		return chatChoiceWire{}, err
	}
	if len(combined.Content) == 0 {
		// A reply with no output, such as a turn the model ended with nothing
		// to say, is an empty assistant message, as OpenAI sends one.
		message.Content = json.RawMessage(`""`)
	}
	reason := finishReason
	return chatChoiceWire{Index: index, Message: message, FinishReason: &reason}, nil
}

// joinChatResponseText gives a reply in several text blocks, such as a
// Messages answer in two text blocks or a Responses answer in two message
// items, the one string a Chat Completions message carries: the text a
// streamed reply's deltas add up to. A request message may hold an array of
// text parts; a response message may not, and the Chat decoder refuses one.
// Citations move with their text: their offsets count code points from the
// start of the joined string.
func joinChatResponseText(contents []llmprotocol.Content) []llmprotocol.Content {
	joined := make([]llmprotocol.Content, 0, len(contents))
	first := -1
	var text strings.Builder
	var length int64
	var citations []llmprotocol.Citation
	for _, content := range contents {
		if content.Kind != llmprotocol.ContentText {
			joined = append(joined, content)
			continue
		}
		if first < 0 {
			first = len(joined)
			joined = append(joined, content)
		}
		for _, citation := range content.Citations {
			citation.StartIndex += length
			citation.EndIndex += length
			citations = append(citations, citation)
		}
		text.WriteString(content.Text)
		length += int64(utf8.RuneCountInString(content.Text))
	}
	if first >= 0 {
		joined[first].Text = text.String()
		joined[first].Citations = citations
	}
	return joined
}

func encodeChatUsage(usage llmprotocol.Usage) *chatUsageWire {
	if usage.State == llmprotocol.UsageUnavailable || usage.InputTotal.Value == nil && usage.OutputTotal.Value == nil && usage.Total.Value == nil {
		return nil
	}
	prompt := tokenValue(usage.InputTotal)
	completion := tokenValue(usage.OutputTotal)
	total := tokenValue(usage.Total)
	if total == 0 {
		total = prompt + completion
	}
	wire := &chatUsageWire{
		PromptTokens: prompt, CompletionTokens: completion, TotalTokens: total,
		TotalCost: llmprotocol.ProviderBilledCost(usage.BilledCost),
	}
	if usage.InputCacheRead.Value != nil || usage.InputCacheWrite.Value != nil {
		wire.PromptTokensDetails = &chatPromptTokensDetailsWire{
			CachedTokens: usage.InputCacheRead.Value, CacheWriteTokens: usage.InputCacheWrite.Value,
		}
	}
	if usage.OutputReasoning.Value != nil {
		wire.CompletionTokensDetails = &chatCompletionTokensDetailsWire{ReasoningTokens: tokenValue(usage.OutputReasoning)}
	}
	return wire
}

// decodeChatStopWithMatch reads vLLM's non-standard choices[].stop_reason when
// the target can carry it. With finish_reason "stop", a string there is the stop
// sequence that ended the generation; an integer is a stop token id and null is
// end of sequence.
func decodeChatStopWithMatch(reason string, detail *chatStopReasonWire, policy llmprotocol.Policy) (llmprotocol.StopReason, string) {
	if policy.ProviderStopSequences && reason == "stop" && detail != nil && detail.Text != nil {
		return llmprotocol.StopSequence, *detail.Text
	}
	return decodeChatStop(reason), ""
}

func decodeChatStop(reason string) llmprotocol.StopReason {
	switch reason {
	case "stop":
		return llmprotocol.StopEndTurn
	case "length":
		return llmprotocol.StopMaxTokens
	case "model_length":
		return llmprotocol.StopContextWindow
	case "abort":
		return llmprotocol.StopCanceled
	case "tool_calls", "function_call":
		return llmprotocol.StopToolCall
	case "content_filter":
		return llmprotocol.StopContentFilter
	default:
		return llmprotocol.StopUnknown
	}
}

// appendContextWindowProjection reports that a full context window reaches a
// Chat or Responses client as its output-limit stop, the way vLLM reports
// generation that reaches max_model_len. The reply is not refused.
func appendContextWindowProjection(diagnostics *llmprotocol.Diagnostics, policy llmprotocol.Policy, source, target llmprotocol.WireFormat) {
	*diagnostics = appendDiagnostics(*diagnostics, llmprotocol.Diagnostics{{
		Source: source, Target: target, Field: "response.stop_reason", Action: llmprotocol.DiagnosticApproximated,
		Reason: "a full context window is reported as the output token limit",
	}}, policy.Limits.Diagnostics)
}

func encodeChatStop(reason llmprotocol.StopReason) string {
	switch reason {
	case llmprotocol.StopMaxTokens, llmprotocol.StopContextWindow:
		return "length"
	case llmprotocol.StopToolCall:
		return "tool_calls"
	case llmprotocol.StopContentFilter:
		return "content_filter"
	default:
		return "stop"
	}
}

func (OpenAIChatCodec) DecodeTransportError(
	body []byte,
	policy llmprotocol.Policy,
) (llmprotocol.TransportError, llmprotocol.Diagnostics, error) {
	if policy.ResponseVendor == llmprotocol.ResponseVendorSnowflake {
		return decodeSnowflakeTransportError(body, policy, llmprotocol.OpenAIChatV1)
	}
	if policy.ResponseVendor == llmprotocol.ResponseVendorCloudflare {
		return decodeCloudflareTransportError(body, policy, llmprotocol.OpenAIChatV1)
	}
	if policy.ResponseVendor == llmprotocol.ResponseVendorOpenRouter {
		return decodeOpenRouterTransportError(body, policy, llmprotocol.OpenAIChatV1)
	}
	return decodeOpenAITransportError(body, policy, llmprotocol.OpenAIChatV1)
}

func (OpenAIChatCodec) EncodeTransportError(transportError llmprotocol.TransportError) []byte {
	return encodeOpenAITransportError(transportError)
}
