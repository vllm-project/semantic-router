package protocolcodec

import (
	"bytes"
	"encoding/json"
	"strconv"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

type anthropicStreamDecoder struct {
	streamState
	framer       sseFramer
	stopSequence string
	serverTool   *anthropicServerToolStream
}
type anthropicStreamEncoder struct {
	streamState
	blocks         map[streamContentKey]llmprotocol.ContentKind
	blockIndexes   map[streamContentKey]int
	blockStarted   map[streamContentKey]bool
	blockStopped   map[streamContentKey]bool
	blockSigned    map[streamContentKey]bool
	blockRedacted  map[streamContentKey]bool
	itemBlockKeys  map[int][]streamContentKey
	activeBlock    streamContentKey
	hasActiveBlock bool
	nextBlockIndex int
}

func (AnthropicMessagesCodec) NewDecoder(context llmprotocol.StreamContext, policy llmprotocol.Policy) llmprotocol.StreamDecoder {
	return &anthropicStreamDecoder{streamState: streamState{context: context, policy: policy}, framer: newSSEFramer(policy.Limits.SSEFrameBytes)}
}

func (AnthropicMessagesCodec) NewEncoder(context llmprotocol.StreamContext, policy llmprotocol.Policy) llmprotocol.StreamEncoder {
	return newSearchTranslatingEncoder(&anthropicStreamEncoder{
		streamState:   streamState{context: context, policy: policy},
		blocks:        make(map[streamContentKey]llmprotocol.ContentKind),
		blockIndexes:  make(map[streamContentKey]int),
		blockStarted:  make(map[streamContentKey]bool),
		blockStopped:  make(map[streamContentKey]bool),
		blockSigned:   make(map[streamContentKey]bool),
		blockRedacted: make(map[streamContentKey]bool),
		itemBlockKeys: make(map[int][]streamContentKey),
	}, llmprotocol.AnthropicMessagesV1)
}

type anthropicEventWire struct {
	Type              string                          `json:"type"`
	Message           *anthropicResponseWire          `json:"message,omitempty"`
	Index             *int                            `json:"index,omitempty"`
	ContentBlock      *anthropicContentWire           `json:"content_block,omitempty"`
	Delta             *anthropicDeltaWire             `json:"delta,omitempty"`
	Usage             *anthropicMessageDeltaUsageWire `json:"usage,omitempty"`
	Error             *anthropicErrorWire             `json:"error,omitempty"`
	ContextManagement json.RawMessage                 `json:"context_management,omitempty"`
}

type anthropicMessageDeltaUsageWire struct {
	// Anthropic's MessageDeltaUsage marks each input counter independently
	// optional. A field the delta omits carries no evidence, so the nil
	// pointer keeps the running value during the merge instead of settling
	// a fabricated zero.
	CacheCreationInputTokens *int64                           `json:"cache_creation_input_tokens,omitempty"`
	CacheReadInputTokens     *int64                           `json:"cache_read_input_tokens,omitempty"`
	InputTokens              *int64                           `json:"input_tokens,omitempty"`
	OutputTokens             int64                            `json:"output_tokens"`
	CacheCreation            *anthropicCacheCreationUsageWire `json:"cache_creation,omitempty"`
	OutputTokensDetails      anthropicOutputUsageDetailsWire  `json:"output_tokens_details"`
	ServerToolUse            anthropicServerToolUsageWire     `json:"server_tool_use"`
	Iterations               []json.RawMessage                `json:"iterations,omitempty"`
	// A gateway that bills per call reports its charge once the call is done.
	TotalCost *float64 `json:"total_cost,omitempty"`
}

type anthropicDeltaWire struct {
	Type            string          `json:"type"`
	Text            string          `json:"text,omitempty"`
	Thinking        string          `json:"thinking,omitempty"`
	PartialJSON     string          `json:"partial_json,omitempty"`
	Signature       string          `json:"signature,omitempty"`
	StopReason      *string         `json:"stop_reason,omitempty"`
	StopSequence    *string         `json:"stop_sequence,omitempty"`
	Container       json.RawMessage `json:"container,omitempty"`
	StopDetails     json.RawMessage `json:"stop_details,omitempty"`
	Citation        json.RawMessage `json:"citation,omitempty"`
	EstimatedTokens *int64          `json:"estimated_tokens,omitempty"`
}

func (wire anthropicDeltaWire) MarshalJSON() ([]byte, error) {
	if wire.Type == "signature_delta" {
		return json.Marshal(struct {
			Type      string `json:"type"`
			Signature string `json:"signature"`
		}{Type: wire.Type, Signature: wire.Signature})
	}
	if wire.Type == "message_delta" {
		return json.Marshal(struct {
			Container    json.RawMessage `json:"container,omitempty"`
			StopDetails  json.RawMessage `json:"stop_details,omitempty"`
			StopReason   *string         `json:"stop_reason"`
			StopSequence *string         `json:"stop_sequence"`
		}{
			Container: wire.Container, StopDetails: wire.StopDetails,
			StopReason: wire.StopReason, StopSequence: wire.StopSequence,
		})
	}
	type deltaAlias anthropicDeltaWire
	return json.Marshal(deltaAlias(wire))
}

func (decoder *anthropicStreamDecoder) Push(chunk []byte) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	if err := decoder.observeProviderStreamBytes(chunk); err != nil {
		return nil, nil, err
	}
	frames, err := decoder.framer.Push(chunk)
	var events []llmprotocol.Event
	var diagnostics llmprotocol.Diagnostics
	// The framer hands back the frames it accepted before the read hit the
	// frame limit; decode them and deliver them with the error, like a split
	// read would.
	for _, frame := range frames {
		decoded, frameDiagnostics, decodeErr := decoder.pushFrame(frame)
		events = append(events, decoded...)
		diagnostics = appendDiagnostics(diagnostics, frameDiagnostics, decoder.policy.Limits.Diagnostics)
		if decodeErr != nil {
			return events, diagnostics, decodeErr
		}
	}
	if err != nil {
		return events, diagnostics, err
	}
	return events, diagnostics, nil
}

func (decoder *anthropicStreamDecoder) pushFrame(frame []byte) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	parsed, err := decoder.parseProviderSSEFrame(frame)
	if err != nil || !parsed.HasData {
		return nil, nil, err
	}
	if decoder.terminal {
		// vLLM 0.11 through 0.18 end their Messages stream with an OpenAI [DONE] line.
		if bytes.Equal(bytes.TrimSpace(parsed.Data), []byte("[DONE]")) {
			return nil, nil, nil
		}
		return nil, nil, invalidProviderResponse("stream_event_after_terminal", "Anthropic stream emitted data after message_stop")
	}
	eventType, err := decodeProviderEventType(parsed.Data, parsed.Event, decoder.policy)
	if err != nil {
		return nil, nil, err
	}
	if !isSupportedAnthropicEvent(eventType) {
		return decoder.decodeUnknownAnthropicEvent(frame)
	}
	return decoder.decodeAnthropicWireFrame(parsed.Data, eventType, frame)
}

func (decoder *anthropicStreamDecoder) decodeAnthropicWireFrame(
	data []byte,
	eventType string,
	frame []byte,
) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	var wire anthropicEventWire
	_, unknownFields, err := decodeProviderWireTolerant(data, &wire, decoder.policy)
	if err != nil {
		return nil, nil, err
	}
	var unknownFieldDiagnostics llmprotocol.Diagnostics
	decoder.appendStreamUnknownFields(&unknownFieldDiagnostics, llmprotocol.AnthropicMessagesV1, unknownFields)
	if wire.Type == "" {
		wire.Type = eventType
	}
	if err = validateAnthropicStreamEvent(wire, data); err != nil {
		return nil, nil, err
	}
	if wire.Type == "content_block_start" && anthropicEventIndex(wire) != len(decoder.items) {
		return nil, nil, invalidProviderResponse("stream_output_index_order", "Anthropic content block indexes must be contiguous from zero")
	}
	if wire.Message != nil {
		if err = decoder.observeProviderIdentity(wire.Message.ID, wire.Message.Model); err != nil {
			return nil, nil, err
		}
	}
	if events, held, serverErr := decoder.decodeAnthropicServerToolEvent(wire, data); held {
		return events, unknownFieldDiagnostics, serverErr
	}
	events, diagnostics, err := decoder.decodeEvent(wire, frame)
	diagnostics = appendDiagnostics(unknownFieldDiagnostics, diagnostics, decoder.policy.Limits.Diagnostics)
	if err != nil {
		return events, diagnostics, err
	}
	presenceDiagnostics, err := anthropicStreamStopSequenceDiagnostics(data, wire.Type, decoder.policy)
	diagnostics = appendDiagnostics(diagnostics, presenceDiagnostics, decoder.policy.Limits.Diagnostics)
	return events, diagnostics, err
}

func isSupportedAnthropicEvent(eventType string) bool {
	switch eventType {
	case "message_start", "message_delta", "message_stop",
		"content_block_start", "content_block_delta", "content_block_stop",
		"error", "ping":
		return true
	default:
		return false
	}
}

func (decoder *anthropicStreamDecoder) decodeEvent(
	wire anthropicEventWire,
	frame []byte,
) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	switch wire.Type {
	case "message_start":
		var startDiagnostics llmprotocol.Diagnostics
		event := decoder.decodeAnthropicMessageStart(wire, &startDiagnostics)
		events, diagnostics, err := decoder.emitAnthropicEvent(event)
		diagnostics = appendDiagnostics(startDiagnostics, diagnostics, decoder.policy.Limits.Diagnostics)
		if wire.Message != nil && len(wire.Message.Diagnostics) > 0 && !bytes.Equal(bytes.TrimSpace(wire.Message.Diagnostics), []byte("null")) {
			appendProviderFieldOmission(&diagnostics, decoder.policy, llmprotocol.AnthropicMessagesV1,
				"stream.message.diagnostics", "prompt-cache miss diagnostics have no neutral representation")
		}
		if wire.Message != nil && wire.Message.Usage != nil && len(wire.Message.Usage.Iterations) > 0 {
			appendProviderFieldOmission(&diagnostics, decoder.policy, llmprotocol.AnthropicMessagesV1,
				"stream.message.usage.iterations", "per-iteration usage has no neutral accounting bucket")
		}
		if wire.Message != nil && wire.Message.Usage != nil {
			usage := wire.Message.Usage
			appendProviderFieldOmissions(&diagnostics, decoder.policy, llmprotocol.AnthropicMessagesV1, map[string]bool{
				"stream.message.usage.inference_geo": usage.InferenceGeo != "",
				"stream.message.usage.service_tier":  usage.ServiceTier != "",
				"stream.message.usage.speed":         usage.Speed != "",
			}, anthropicUsageMetadataReason)
		}
		return events, diagnostics, err
	case "content_block_start":
		return decoder.emitDecodedAnthropicEvent(decodeAnthropicContentStart(wire))
	case "content_block_delta":
		return decoder.emitDecodedAnthropicEvent(decodeAnthropicContentDelta(wire))
	case "content_block_stop":
		return decoder.emitAnthropicEvent(llmprotocol.Event{Type: llmprotocol.EventOutputItemCompleted, ItemIndex: anthropicEventIndex(wire)})
	case "message_delta":
		return decoder.decodeAnthropicMessageDelta(wire)
	case "message_stop":
		return decoder.decodeAnthropicMessageStop()
	case "error":
		return decoder.emitAnthropicEvent(decodeAnthropicStreamError(wire))
	case "ping":
		return nil, nil, nil
	default:
		return decoder.decodeUnknownAnthropicEvent(frame)
	}
}

func (decoder *anthropicStreamDecoder) emitDecodedAnthropicEvent(
	event llmprotocol.Event,
	err error,
) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	if err != nil {
		return nil, nil, err
	}
	return decoder.emitAnthropicEvent(event)
}

func (decoder *anthropicStreamDecoder) decodeAnthropicMessageStop() ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	if decoder.stop == "" {
		return nil, nil, invalidProviderResponse("stream_stop_reason_missing", "Anthropic message_stop requires a preceding terminal message_delta")
	}
	return decoder.emitAnthropicEvent(llmprotocol.Event{
		Type: llmprotocol.EventResponseCompleted, StopReason: decoder.stop,
		MatchedStopSequence: decoder.stopSequence, Usage: &decoder.usage,
	})
}

func (decoder *anthropicStreamDecoder) decodeAnthropicMessageStart(wire anthropicEventWire, diagnostics *llmprotocol.Diagnostics) llmprotocol.Event {
	event := llmprotocol.Event{Type: llmprotocol.EventResponseStarted}
	if wire.Message == nil {
		return event
	}
	event.ResponseID, event.Model = wire.Message.ID, wire.Message.Model
	if wire.Message.Usage != nil {
		usage := decodeAnthropicMessageStartUsage(*wire.Message.Usage, decoder.policy, diagnostics)
		event.Usage = &usage
	}
	return event
}

func (decoder *anthropicStreamDecoder) decodeAnthropicMessageDelta(
	wire anthropicEventWire,
) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	if err := decoder.observeAnthropicStop(wire.Delta); err != nil {
		return nil, nil, err
	}
	diagnostics := decoder.anthropicMessageDeltaDiagnostics(wire.Delta)
	if len(wire.ContextManagement) > 0 && !bytes.Equal(bytes.TrimSpace(wire.ContextManagement), []byte("null")) {
		appendProviderFieldOmission(&diagnostics, decoder.policy, llmprotocol.AnthropicMessagesV1,
			"stream.context_management", "applied context edits have no protocol-neutral representation")
	}
	if wire.Usage == nil {
		return nil, diagnostics, nil
	}
	if len(wire.Usage.Iterations) > 0 {
		appendProviderFieldOmission(&diagnostics, decoder.policy, llmprotocol.AnthropicMessagesV1,
			"stream.usage.iterations", "per-iteration usage has no neutral accounting bucket")
	}
	usage := decodeAnthropicMessageDeltaUsage(*wire.Usage)
	events, eventDiagnostics, err := decoder.emitAnthropicEvent(llmprotocol.Event{Type: llmprotocol.EventUsageUpdated, Usage: &usage})
	return events, appendDiagnostics(diagnostics, eventDiagnostics, decoder.policy.Limits.Diagnostics), err
}

func (decoder *anthropicStreamDecoder) observeAnthropicStop(delta *anthropicDeltaWire) error {
	if delta == nil || delta.StopReason == nil {
		return nil
	}
	stop := decodeAnthropicStop(*delta.StopReason)
	if decoder.stop != "" && decoder.stop != stop {
		return invalidProviderResponse("stream_stop_reason_mismatch", "Anthropic stream changed its terminal reason")
	}
	decoder.stop = stop
	if stop != llmprotocol.StopSequence || delta.StopSequence == nil {
		return nil
	}
	if decoder.stopSequence != "" && decoder.stopSequence != *delta.StopSequence {
		return invalidProviderResponse("stream_stop_sequence_mismatch", "Anthropic stream changed its matched stop sequence")
	}
	decoder.stopSequence = *delta.StopSequence
	return nil
}

func (decoder *anthropicStreamDecoder) anthropicMessageDeltaDiagnostics(delta *anthropicDeltaWire) llmprotocol.Diagnostics {
	var diagnostics llmprotocol.Diagnostics
	if delta == nil {
		return diagnostics
	}
	if len(delta.Container) > 0 && !bytes.Equal(bytes.TrimSpace(delta.Container), []byte("null")) {
		appendProviderFieldOmission(
			&diagnostics, decoder.policy, llmprotocol.AnthropicMessagesV1,
			"stream.delta.container", "container metadata has no protocol-neutral representation",
		)
	}
	if len(delta.StopDetails) > 0 && !bytes.Equal(bytes.TrimSpace(delta.StopDetails), []byte("null")) {
		appendProviderFieldOmission(
			&diagnostics, decoder.policy, llmprotocol.AnthropicMessagesV1,
			"stream.delta.stop_details", "refusal details have no protocol-neutral representation",
		)
	}
	return diagnostics
}

func decodeAnthropicStreamError(wire anthropicEventWire) llmprotocol.Event {
	protocolError := llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "upstream_stream_error", "upstream stream failed", nil)
	if wire.Error != nil {
		protocolError.Category = decodeProviderErrorCategory(wire.Error.Type)
		protocolError.Code, protocolError.Message = wire.Error.Type, wire.Error.Message
		protocolError.ProviderFramed = true
	}
	return llmprotocol.Event{
		Type: llmprotocol.EventResponseFailed, Error: protocolError,
		StopReason: llmprotocol.StopError, Failure: llmprotocol.FailureTransport,
	}
}

func (decoder *anthropicStreamDecoder) decodeUnknownAnthropicEvent(
	frame []byte,
) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	if decoder.policy.UnknownFields != llmprotocol.UnknownPreserveSameFormat || decoder.context.Source != decoder.context.Target {
		return nil, nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unknown_stream_event", "Anthropic stream event is unsupported", nil)
	}
	return decoder.emitAnthropicEvent(llmprotocol.Event{Type: llmprotocol.EventProviderOpaque, Opaque: append([]byte(nil), frame...)})
}

func (decoder *anthropicStreamDecoder) emitAnthropicEvent(
	event llmprotocol.Event,
) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	normalized, err := decoder.next(event)
	if err != nil {
		return nil, nil, err
	}
	return []llmprotocol.Event{normalized}, nil, nil
}

func decodeAnthropicContentStart(wire anthropicEventWire) (llmprotocol.Event, error) {
	event := llmprotocol.Event{Type: llmprotocol.EventOutputItemStarted, ItemIndex: anthropicEventIndex(wire), Role: llmprotocol.RoleAssistant}
	if wire.ContentBlock == nil {
		return event, nil
	}
	if wire.ContentBlock.Type == "tool_use" {
		// Same response row as the buffered decoder, so a stream cannot admit what a body rejects.
		if err := validateAnthropicContentExtensions(*wire.ContentBlock, anthropicResponseContentFields["tool_use"], true); err != nil {
			return llmprotocol.Event{}, err
		}
	} else if err := validateAnthropicToolCaller(wire.ContentBlock.Caller, true); err != nil {
		return llmprotocol.Event{}, err
	}
	event.ItemID = wire.ContentBlock.ID
	switch wire.ContentBlock.Type {
	case "tool_use":
		event.ToolCall = &llmprotocol.ToolCall{ID: wire.ContentBlock.ID, Name: wire.ContentBlock.Name, Arguments: string(wire.ContentBlock.Input)}
	case "thinking":
		event.Content = &llmprotocol.Content{
			Kind: llmprotocol.ContentReasoning, Signature: wire.ContentBlock.Signature,
			Reasoning: llmprotocol.ReasoningScopeText,
		}
	case "redacted_thinking":
		// The block carries only opaque data. Signature is the field the
		// capability gate already treats as untranslatable.
		event.Content = &llmprotocol.Content{
			Kind: llmprotocol.ContentReasoning, Signature: wire.ContentBlock.Data,
			Reasoning: llmprotocol.ReasoningScopeRedacted,
		}
	case "text":
		citations, err := anthropicTextCitations("text", wire.ContentBlock.Citations)
		if bytes.Equal(bytes.TrimSpace(wire.ContentBlock.Citations), []byte("[]")) {
			citations = json.RawMessage(`[]`)
		}
		event.Content = &llmprotocol.Content{Kind: llmprotocol.ContentText, Raw: citations}
		return event, err
	default:
		return llmprotocol.Event{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_content", "Anthropic stream content block "+strconv.Quote(wire.ContentBlock.Type)+" is unsupported", nil)
	}
	return event, nil
}

func decodeAnthropicContentDelta(wire anthropicEventWire) (llmprotocol.Event, error) {
	if wire.Delta == nil {
		return llmprotocol.Event{}, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "invalid_stream_delta", "Anthropic stream delta is missing", nil)
	}
	event := llmprotocol.Event{ItemIndex: anthropicEventIndex(wire)}
	switch wire.Delta.Type {
	case "text_delta":
		event.Type, event.Delta, event.Content = llmprotocol.EventOutputTextDelta, wire.Delta.Text, &llmprotocol.Content{Kind: llmprotocol.ContentText, Text: wire.Delta.Text}
	case "thinking_delta":
		if wire.Delta.EstimatedTokens != nil && *wire.Delta.EstimatedTokens < 0 {
			return llmprotocol.Event{}, invalidProviderResponse("invalid_estimated_tokens", "thinking token estimate must be non-negative")
		}
		event.Type, event.Delta, event.Content = llmprotocol.EventReasoningDelta, wire.Delta.Thinking, &llmprotocol.Content{
			Kind: llmprotocol.ContentReasoning, Text: wire.Delta.Thinking,
			Reasoning: llmprotocol.ReasoningScopeText,
		}
	case "input_json_delta":
		event.Type, event.ToolCall = llmprotocol.EventToolCallDelta, &llmprotocol.ToolCall{Arguments: wire.Delta.PartialJSON}
	case "signature_delta":
		event.Type, event.Content = llmprotocol.EventReasoningDelta, &llmprotocol.Content{
			Kind: llmprotocol.ContentReasoning, Signature: wire.Delta.Signature,
			Reasoning: llmprotocol.ReasoningScopeText,
		}
	case "citations_delta":
		citations := append(append([]byte("["), wire.Delta.Citation...), ']')
		event.Type, event.Content = llmprotocol.EventOutputTextDelta, &llmprotocol.Content{Kind: llmprotocol.ContentText, Raw: citations}
	default:
		return llmprotocol.Event{}, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unknown_stream_delta", "Anthropic stream delta "+strconv.Quote(wire.Delta.Type)+" is unsupported", nil)
	}
	return event, nil
}

func decodeAnthropicMessageStartUsage(wire anthropicUsageWire, policy llmprotocol.Policy, diagnostics *llmprotocol.Diagnostics) llmprotocol.Usage {
	cacheWrite := wire.CacheCreationInputTokens
	cacheWrite5m, cacheWrite1h, derivedAggregate := decodeAnthropicCacheCreationTiers(
		wire.CacheCreation, cacheWrite, policy, diagnostics,
	)
	if derivedAggregate != nil {
		cacheWrite = *derivedAggregate
	}
	usage := llmprotocol.Usage{
		State:             llmprotocol.UsageAvailable,
		InputUncached:     authoritative(wire.InputTokens),
		InputCacheRead:    authoritative(wire.CacheReadInputTokens),
		InputCacheWrite:   authoritative(cacheWrite),
		InputCacheWrite5m: cacheWrite5m,
		InputCacheWrite1h: cacheWrite1h,
		InputTotal:        authoritative(wire.InputTokens + wire.CacheReadInputTokens + cacheWrite),
		BilledCost:        llmprotocol.ProviderBilledCost(wire.TotalCost),
	}
	// message_start's output count is provisional. A reasoning/other split
	// taken from it can shrink once message_delta reports the thinking count,
	// so only the total is settled here.
	if wire.OutputTokens > 0 {
		usage.OutputTotal = authoritative(wire.OutputTokens)
	}
	return usage
}

func decodeAnthropicMessageDeltaUsage(wire anthropicMessageDeltaUsageWire) llmprotocol.Usage {
	// Presence-aware partial update: only the input buckets the delta
	// explicitly reports settle evidence of their own. A delta that reports
	// every bucket also settles the input total; otherwise the total is left
	// for the merge to refresh from the combined buckets.
	usage := llmprotocol.Usage{State: llmprotocol.UsageAvailable}
	cacheWrite := wire.CacheCreationInputTokens
	if wire.CacheCreation != nil {
		aggregate := int64(0)
		if cacheWrite != nil {
			aggregate = *cacheWrite
		}
		cacheWrite5m, cacheWrite1h, derivedAggregate := decodeAnthropicCacheCreationTiers(
			wire.CacheCreation, aggregate, llmprotocol.Policy{}, nil,
		)
		usage.InputCacheWrite5m, usage.InputCacheWrite1h = cacheWrite5m, cacheWrite1h
		if derivedAggregate != nil {
			cacheWrite = derivedAggregate
		}
	}
	if wire.InputTokens != nil {
		usage.InputUncached = authoritative(*wire.InputTokens)
	}
	if wire.CacheReadInputTokens != nil {
		usage.InputCacheRead = authoritative(*wire.CacheReadInputTokens)
	}
	if cacheWrite != nil {
		usage.InputCacheWrite = authoritative(*cacheWrite)
	}
	if wire.InputTokens != nil && wire.CacheReadInputTokens != nil && cacheWrite != nil {
		usage.InputTotal = authoritative(*wire.InputTokens + *wire.CacheReadInputTokens + *cacheWrite)
	}
	reasoning := wire.OutputTokensDetails.ThinkingTokens
	other := wire.OutputTokens - reasoning
	if other < 0 {
		other = 0
	}
	usage.OutputReasoning = authoritative(reasoning)
	usage.OutputOther = authoritative(other)
	usage.OutputTotal = authoritative(wire.OutputTokens)
	usage.BilledCost = llmprotocol.ProviderBilledCost(wire.TotalCost)
	return usage
}

func encodeAnthropicMessageDeltaUsage(usage llmprotocol.Usage) *anthropicMessageDeltaUsageWire {
	full := encodeAnthropicUsage(usage)
	var creation *anthropicCacheCreationUsageWire
	if usage.InputCacheWrite5m.Value != nil || usage.InputCacheWrite1h.Value != nil {
		creation = full.CacheCreation
	}
	return &anthropicMessageDeltaUsageWire{
		CacheCreationInputTokens: &full.CacheCreationInputTokens,
		CacheReadInputTokens:     &full.CacheReadInputTokens,
		InputTokens:              &full.InputTokens,
		OutputTokens:             full.OutputTokens,
		CacheCreation:            creation,
		OutputTokensDetails:      full.OutputTokensDetails,
		ServerToolUse:            full.ServerToolUse,
		TotalCost:                full.TotalCost,
	}
}

func (decoder *anthropicStreamDecoder) Finalize(reason error) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	events, diagnostics, frameErr := finalizeDecoderFrames(decoder.framer.Finalize, decoder.pushFrame, decoder.policy.Limits.Diagnostics)
	if frameErr != nil {
		return events, diagnostics, frameErr
	}
	terminalEvents, finalizeDiagnostics, err := decoder.finalize(reason)
	events = append(events, terminalEvents...)
	diagnostics = appendDiagnostics(diagnostics, finalizeDiagnostics, decoder.policy.Limits.Diagnostics)
	return events, diagnostics, err
}

func (encoder *anthropicStreamEncoder) Push(event llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	if event.Content != nil {
		if err := requireReasoningRepresentation(llmprotocol.AnthropicMessagesV1, []llmprotocol.Content{*event.Content}); err != nil {
			return nil, nil, err
		}
	}
	if err := rejectReasoningContinuity(llmprotocol.AnthropicMessagesV1, llmprotocol.RequiredEventCapabilities(event)); err != nil {
		return nil, nil, err
	}
	if encoder.terminal {
		return nil, nil, llmprotocol.NewError(llmprotocol.ErrorConflict, "stream_terminal", "stream is already terminal", nil)
	}
	normalized, pushErr := encoder.next(event)
	if pushErr != nil {
		return nil, nil, pushErr
	}
	event = normalized
	if event.Type == llmprotocol.EventResponseCompleted {
		return encoder.encodeAnthropicCompletion(event)
	}
	if event.Type == llmprotocol.EventProviderOpaque {
		return encoder.encodeAnthropicOpaque(event)
	}
	if isAnthropicContentEvent(event.Type) {
		return encoder.encodeAnthropicContentEvent(event)
	}
	return encoder.encodeAnthropicLifecycleEvent(event)
}

func isAnthropicContentEvent(eventType llmprotocol.EventType) bool {
	return eventType == llmprotocol.EventOutputItemStarted ||
		eventType == llmprotocol.EventOutputTextDelta ||
		eventType == llmprotocol.EventReasoningDelta ||
		eventType == llmprotocol.EventToolCallDelta ||
		eventType == llmprotocol.EventOutputItemCompleted
}

func (encoder *anthropicStreamEncoder) encodeAnthropicContentEvent(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	switch event.Type {
	case llmprotocol.EventOutputItemStarted:
		return encoder.encodeAnthropicItemStartEvent(event)
	case llmprotocol.EventOutputTextDelta:
		return encoder.encodeAnthropicTextDelta(event)
	case llmprotocol.EventReasoningDelta:
		return encoder.encodeAnthropicReasoningDelta(event)
	case llmprotocol.EventToolCallDelta:
		return validateAnthropicToolDelta(event)
	case llmprotocol.EventOutputItemCompleted:
		return encoder.completeAnthropicItem(event)
	default:
		return nil, nil, nil
	}
}

func (encoder *anthropicStreamEncoder) encodeAnthropicItemStartEvent(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	if event.ToolCall == nil && event.Content == nil || event.ToolCall != nil {
		return nil, nil, nil
	}
	kind := llmprotocol.ContentText
	if event.Content.Kind != "" {
		kind = event.Content.Kind
	}
	frames, key, err := encoder.ensureAnthropicBlockStarted(event, kind)
	if err == nil {
		frames, err = encodeAnthropicServerToolStart(frames, encoder.blockIndexes[key], event.Content)
	}
	if err == nil && kind == llmprotocol.ContentText {
		frames, err = encodeAnthropicCitationDeltas(frames, encoder.blockIndexes[key], event.Content)
	}
	return frames, nil, err
}

func (encoder *anthropicStreamEncoder) encodeAnthropicReasoningDelta(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	frames, key, err := encoder.ensureAnthropicBlockStarted(event, llmprotocol.ContentReasoning)
	if err != nil {
		return nil, nil, err
	}
	if encoder.blockRedacted[key] {
		// Redacted blocks carry their opaque data only in the start frame. An
		// attempt to stream text or a signature into one has no safe rendering.
		if event.Delta != "" || event.Content != nil && event.Content.Signature != "" {
			return nil, nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_content", "redacted reasoning cannot carry a delta", nil)
		}
		return frames, nil, nil
	}
	blockIndex := encoder.blockIndexes[key]
	frames, err = appendAnthropicReasoningText(frames, blockIndex, event.Delta)
	if err != nil {
		return nil, nil, err
	}
	if event.Content != nil && event.Content.Signature != "" {
		encoder.blockSigned[key] = true
	}
	frames, err = appendAnthropicReasoningSignature(frames, blockIndex, event.Content)
	return frames, nil, err
}

func appendAnthropicReasoningText(frames [][]byte, blockIndex int, text string) ([][]byte, error) {
	if text == "" {
		return frames, nil
	}
	wire := anthropicEventWire{
		Type: "content_block_delta", Index: anthropicIndex(blockIndex),
		Delta: &anthropicDeltaWire{Type: "thinking_delta", Thinking: text},
	}
	delta, _, err := encodeAnthropicWireFrame(wire)
	if err != nil {
		return frames, err
	}
	return append(frames, delta...), nil
}

func appendAnthropicReasoningSignature(
	frames [][]byte,
	blockIndex int,
	content *llmprotocol.Content,
) ([][]byte, error) {
	if content == nil || content.Signature == "" {
		return frames, nil
	}
	wire := anthropicEventWire{
		Type: "content_block_delta", Index: anthropicIndex(blockIndex),
		Delta: &anthropicDeltaWire{Type: "signature_delta", Signature: content.Signature},
	}
	delta, _, err := encodeAnthropicWireFrame(wire)
	if err != nil {
		return frames, err
	}
	return append(frames, delta...), nil
}

func validateAnthropicToolDelta(event llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	if event.ToolCall == nil {
		return nil, nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "tool_event_invalid", "tool event is invalid", nil)
	}
	return nil, nil, nil
}

func (encoder *anthropicStreamEncoder) encodeAnthropicLifecycleEvent(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	var wire anthropicEventWire
	var diagnostics llmprotocol.Diagnostics
	switch event.Type {
	case llmprotocol.EventResponseStarted:
		wire = encodeAnthropicMessageStart(event, encoder.context)
	case llmprotocol.EventUsageUpdated:
		if event.Usage == nil {
			return nil, nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "usage_event_invalid", "usage event is invalid", nil)
		}
		// streamState carries the merged usage into the terminal message_delta.
		// Emitting here would duplicate usage for source streams that publish a
		// usage update immediately before their terminal event.
		return nil, nil, nil
	case llmprotocol.EventResponseFailed:
		failed, err := encoder.encodeAnthropicFailure(event)
		if err != nil {
			return nil, nil, err
		}
		if event.Usage != nil && event.Usage.State == llmprotocol.UsageAvailable {
			appendAccountingOmission(&diagnostics, encoder.policy, encoder.context.Source, encoder.context.Target, "usage", "Messages error events cannot carry token usage")
		}
		wire = failed
	default:
		return nil, nil, nil
	}
	frames, _, err := encodeAnthropicWireFrame(wire)
	return frames, diagnostics, err
}

func encodeAnthropicWireFrame(wire anthropicEventWire) ([][]byte, llmprotocol.Diagnostics, error) {
	frame, err := encodeSSE(wire.Type, wire)
	return [][]byte{frame}, nil, err
}

// encodeAnthropicMessageStart reports the provider's input usage when the
// provider reported it by now, and the Router's own estimate otherwise: a
// Chat or Responses provider reports usage only at the end, and the final
// message_delta carries it.
func encodeAnthropicMessageStart(event llmprotocol.Event, context llmprotocol.StreamContext) anthropicEventWire {
	usage := newAnthropicUsageWire()
	if event.Usage != nil && event.Usage.State == llmprotocol.UsageAvailable {
		usage = encodeAnthropicUsage(*event.Usage)
	} else {
		usage.InputTokens = context.EstimatedInputTokens
	}
	return anthropicEventWire{
		Type: "message_start",
		Message: &anthropicResponseWire{
			ID:   anthropicReplyID(context.Source, anthropicMessageIDPrefix, event.ResponseID),
			Type: "message", Role: "assistant", Model: event.Model,
			Content: json.RawMessage(`[]`), Usage: usage,
		},
	}
}

func (encoder *anthropicStreamEncoder) ensureAnthropicBlockStarted(
	event llmprotocol.Event,
	kind llmprotocol.ContentKind,
) ([][]byte, streamContentKey, error) {
	key := contentKey(event)
	if encoder.blockStarted[key] {
		if encoder.blockStopped[key] {
			return nil, key, llmprotocol.NewError(
				llmprotocol.ErrorUnsupportedFeature,
				"anthropic_content_interleaving",
				"Messages cannot resume a content block after another block starts",
				nil,
			)
		}
		if encoder.blocks[key] != kind {
			return nil, key, llmprotocol.NewError(
				llmprotocol.ErrorUpstreamUnavailable,
				"stream_content_kind_mismatch",
				"upstream stream changed a content block kind",
				nil,
			)
		}
		return nil, key, nil
	}
	var frames [][]byte
	if encoder.hasActiveBlock && encoder.activeBlock != key {
		stopped, err := encoder.stopAnthropicBlock(encoder.activeBlock)
		if err != nil {
			return nil, key, err
		}
		frames = append(frames, stopped...)
	}
	encoder.blockStarted[key] = true
	encoder.blocks[key] = kind
	encoder.blockIndexes[key] = encoder.nextBlockIndex
	encoder.nextBlockIndex++
	encoder.itemBlockKeys[event.ItemIndex] = append(encoder.itemBlockKeys[event.ItemIndex], key)
	wire := encoder.encodeAnthropicItemStart(event, key, kind)
	frame, err := encodeSSE(wire.Type, wire)
	if err != nil {
		return nil, key, err
	}
	encoder.activeBlock = key
	encoder.hasActiveBlock = true
	return append(frames, frame), key, nil
}

func (encoder *anthropicStreamEncoder) encodeAnthropicItemStart(
	event llmprotocol.Event,
	key streamContentKey,
	kind llmprotocol.ContentKind,
) anthropicEventWire {
	block := &anthropicContentWire{Type: "text", Text: ""}
	switch kind {
	case llmprotocol.ContentText:
		if event.Content != nil && len(event.Content.Raw) > 0 {
			block.Citations = json.RawMessage(`[]`)
		}
	case llmprotocol.ContentServerTool:
		block.raw, _ = splitAnthropicServerToolInput(event.Content.Raw)
	case llmprotocol.ContentToolCall:
		block.Type, block.Name, block.Input = "tool_use", event.ToolCall.Name, json.RawMessage(`{}`)
		block.ID = anthropicReplyID(encoder.context.Source, anthropicToolUseIDPrefix, event.ToolCall.ID)
	case llmprotocol.ContentReasoning:
		if event.Content != nil && event.Content.Reasoning == llmprotocol.ReasoningScopeRedacted {
			// Opaque redacted state is carried whole in the start frame; there
			// is no text or signature delta to follow it.
			block.Type, block.Data = "redacted_thinking", event.Content.Signature
			encoder.blockRedacted[key] = true
			break
		}
		signature := ""
		if event.Content != nil {
			signature = event.Content.Signature
		}
		block.Type, block.Text, block.Thinking, block.Signature, block.signed = "thinking", "", "", signature, true
		encoder.blockSigned[key] = signature != ""
	}
	return anthropicEventWire{Type: "content_block_start", Index: anthropicIndex(encoder.blockIndexes[key]), ContentBlock: block}
}

func (encoder *anthropicStreamEncoder) completeAnthropicItem(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	keys := append([]streamContentKey(nil), encoder.itemBlockKeys[event.ItemIndex]...)
	var frames [][]byte
	if event.ToolCall != nil && len(keys) == 0 {
		started, key, err := encoder.ensureAnthropicBlockStarted(event, llmprotocol.ContentToolCall)
		if err != nil {
			return nil, nil, err
		}
		frames = append(frames, started...)
		// A call cut right after its name has no arguments, and Messages has
		// no empty input_json_delta, so the block stops after it starts.
		if event.ToolCall.Arguments != "" {
			delta := anthropicEventWire{
				Type: "content_block_delta", Index: anthropicIndex(encoder.blockIndexes[key]),
				Delta: &anthropicDeltaWire{Type: "input_json_delta", PartialJSON: event.ToolCall.Arguments},
			}
			deltaFrames, _, err := encodeAnthropicWireFrame(delta)
			if err != nil {
				return nil, nil, err
			}
			frames = append(frames, deltaFrames...)
		}
		keys = append(keys, key)
	}
	if len(keys) == 0 {
		kind := llmprotocol.ContentText
		if event.ToolCall != nil {
			kind = llmprotocol.ContentToolCall
		} else if event.Content != nil && event.Content.Kind != "" {
			kind = event.Content.Kind
		}
		// Reasoning that streamed nothing, all of it omitted or dropped, has no
		// block: an unsigned empty thinking block carries nothing, and the
		// buffered reply leaves such an item out.
		if kind == llmprotocol.ContentReasoning && event.Content.Signature == "" {
			return frames, nil, nil
		}
		started, key, err := encoder.ensureAnthropicBlockStarted(event, kind)
		if err != nil {
			return nil, nil, err
		}
		frames = append(frames, started...)
		keys = append(keys, key)
	}
	for _, key := range keys {
		stopped, err := encoder.stopAnthropicBlock(key)
		if err != nil {
			return nil, nil, err
		}
		frames = append(frames, stopped...)
	}
	return frames, nil, nil
}

func (encoder *anthropicStreamEncoder) stopAnthropicBlock(key streamContentKey) ([][]byte, error) {
	if !encoder.blockStarted[key] || encoder.blockStopped[key] {
		return nil, nil
	}
	var frames [][]byte
	// A thinking block ends with its signature, empty when the backend gave
	// none. A redacted block already carried its data in the start frame, so
	// there is no signature delta to append.
	if encoder.blocks[key] == llmprotocol.ContentReasoning && !encoder.blockSigned[key] && !encoder.blockRedacted[key] {
		delta := anthropicEventWire{
			Type: "content_block_delta", Index: anthropicIndex(encoder.blockIndexes[key]),
			Delta: &anthropicDeltaWire{Type: "signature_delta"},
		}
		frame, err := encodeSSE(delta.Type, delta)
		if err != nil {
			return nil, err
		}
		frames = append(frames, frame)
	}
	wire := anthropicEventWire{Type: "content_block_stop", Index: anthropicIndex(encoder.blockIndexes[key])}
	frame, err := encodeSSE(wire.Type, wire)
	if err != nil {
		return nil, err
	}
	encoder.blockStopped[key] = true
	if encoder.hasActiveBlock && encoder.activeBlock == key {
		encoder.hasActiveBlock = false
	}
	return append(frames, frame), nil
}

func (encoder *anthropicStreamEncoder) encodeAnthropicCompletion(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	if event.Usage == nil {
		return nil, nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "usage_event_invalid", "terminal usage is invalid", nil)
	}
	toolUse := false
	for _, kind := range encoder.blocks {
		toolUse = toolUse || kind == llmprotocol.ContentToolCall
	}
	stop := encodeAnthropicStop(event.StopReason, toolUse)
	deltaWire := &anthropicDeltaWire{Type: "message_delta", StopReason: &stop}
	if event.StopReason == llmprotocol.StopSequence {
		deltaWire.StopSequence = &event.MatchedStopSequence
	}
	delta := anthropicEventWire{Type: "message_delta", Delta: deltaWire, Usage: encodeAnthropicMessageDeltaUsage(*event.Usage)}
	first, err := encodeSSE(delta.Type, delta)
	if err != nil {
		return nil, nil, err
	}
	encoder.terminal = true
	stopEvent := anthropicEventWire{Type: "message_stop"}
	second, err := encodeSSE(stopEvent.Type, stopEvent)
	var diagnostics llmprotocol.Diagnostics
	appendAnthropicPartialCacheOmission(&diagnostics, encoder.policy, encoder.context.Source, *event.Usage)
	appendAnthropicPartialOutputOmission(&diagnostics, encoder.policy, encoder.context.Source, *event.Usage)
	return [][]byte{first, second}, diagnostics, err
}

func (encoder *anthropicStreamEncoder) encodeAnthropicFailure(event llmprotocol.Event) (anthropicEventWire, error) {
	if event.Error == nil {
		return anthropicEventWire{}, llmprotocol.NewError(llmprotocol.ErrorInternal, "error_event_invalid", "error event is invalid", nil)
	}
	encoder.terminal = true
	return anthropicEventWire{
		Type:  "error",
		Error: &anthropicErrorWire{Type: canonicalAnthropicErrorType(event.Error), Message: event.Error.Message},
	}, nil
}

func (encoder *anthropicStreamEncoder) encodeAnthropicOpaque(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	if encoder.policy.UnknownFields != llmprotocol.UnknownPreserveSameFormat || encoder.context.Source != encoder.context.Target {
		return nil, nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "opaque_event", "opaque provider event cannot cross formats", nil)
	}
	return [][]byte{append([]byte(nil), event.Opaque...)}, nil, nil
}

func (encoder *anthropicStreamEncoder) encodeAnthropicTextDelta(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	var diagnostics llmprotocol.Diagnostics
	if event.Content != nil && len(event.Content.Citations) > 0 {
		if err := appendLossy(
			&diagnostics, encoder.policy, encoder.context.Source, encoder.context.Target,
			"content.citations", "Messages cannot represent URL citations",
		); err != nil {
			return nil, diagnostics, err
		}
	}
	if event.Content != nil && event.Content.Kind == llmprotocol.ContentRefusal {
		if err := appendLossy(
			&diagnostics, encoder.policy, encoder.context.Source, encoder.context.Target,
			"content.refusal", "Messages represents refusal as ordinary text",
		); err != nil {
			return nil, diagnostics, err
		}
	}
	frames, key, err := encoder.ensureAnthropicBlockStarted(event, llmprotocol.ContentText)
	if err != nil {
		return nil, diagnostics, err
	}
	if frames, err = encodeAnthropicCitationDeltas(frames, encoder.blockIndexes[key], event.Content); err != nil || event.Delta == "" {
		return frames, diagnostics, err
	}
	wire := anthropicEventWire{
		Type: "content_block_delta", Index: anthropicIndex(encoder.blockIndexes[key]),
		Delta: &anthropicDeltaWire{Type: "text_delta", Text: event.Delta},
	}
	frame, err := encodeSSE(wire.Type, wire)
	if err != nil {
		return frames, diagnostics, err
	}
	return append(frames, frame), diagnostics, nil
}

func (encoder *anthropicStreamEncoder) Finalize(reason error) ([][]byte, llmprotocol.Diagnostics, error) {
	if encoder.terminal {
		return nil, nil, nil
	}
	encoder.terminal = true
	protocolError := streamFinalizationError(reason, "stream ended before completion")
	wire := anthropicEventWire{Type: "error", Error: &anthropicErrorWire{
		Type: canonicalAnthropicErrorType(protocolError), Message: protocolError.Message,
	}}
	frame, err := encodeSSE(wire.Type, wire)
	return [][]byte{frame}, nil, err
}
