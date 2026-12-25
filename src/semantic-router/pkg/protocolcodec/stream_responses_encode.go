package protocolcodec

import (
	"encoding/json"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func (encoder *responsesStreamEncoder) Push(event llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	if event.Content != nil {
		if err := requireReasoningRepresentation(llmprotocol.OpenAIResponsesV1, []llmprotocol.Content{*event.Content}); err != nil {
			return nil, nil, err
		}
	}
	if encoder.terminal {
		return nil, nil, llmprotocol.NewError(llmprotocol.ErrorConflict, "stream_terminal", "stream is already terminal", nil)
	}
	normalized, err := encoder.next(event)
	if err != nil {
		return nil, nil, err
	}
	event = normalized
	if encoder.createdAt == 0 {
		encoder.createdAt = responsesCreatedAt(event.CreatedAt)
	}
	var released [][]byte
	if releasesHeldResponsesMessage(event.Type) {
		cut := event.Type == llmprotocol.EventResponseCompleted && responsesOutputLimitStop(event.StopReason)
		if released, err = encoder.releaseHeldMessage(cut); err != nil {
			return nil, nil, err
		}
	}
	frames, diagnostics, err := encoder.encodeResponsesEvent(event)
	return append(released, frames...), diagnostics, err
}

// releasesHeldResponsesMessage reports the events whose frames follow a held
// message's done event. The next output releases it when it starts.
func releasesHeldResponsesMessage(eventType llmprotocol.EventType) bool {
	return eventType == llmprotocol.EventResponseCompleted || eventType == llmprotocol.EventResponseFailed ||
		eventType == llmprotocol.EventProviderOpaque
}

// releaseHeldMessage sends the held message's done event, marking the message
// incomplete when the output limit ended it.
func (encoder *responsesStreamEncoder) releaseHeldMessage(cut bool) ([][]byte, error) {
	held := encoder.heldMessage
	if held == nil {
		return nil, nil
	}
	encoder.heldMessage = nil
	if cut {
		held.item.Status = "incomplete"
	}
	wire := responsesEventWire{
		Type: "response.output_item.done", Sequence: encoder.nextWireSequence(),
		OutputIndex: responsesOutputIndex(held.outputIndex), Item: marshalResponsesEventItem(held.item),
	}
	encoder.recordResponsesCompletedOutput(held.outputIndex, wire.Item)
	frame, err := encoder.encodeResponsesStreamFrame(wire)
	if err != nil {
		return nil, err
	}
	return [][]byte{frame}, nil
}

func (encoder *responsesStreamEncoder) encodeResponsesEvent(event llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	if event.Content != nil && event.Content.ReasoningDetail != nil {
		// Ciphertext is recorded by streamState but never rendered as a text part.
		frames, key, startErr := encoder.openResponsesOutput(event, responsesOutputReasoning)
		encoder.bindResponsesContent(contentKey(event), key)
		return frames, nil, startErr
	}
	if frames, diagnostics, handled, directErr := encoder.encodeDirectResponsesEvent(event); handled {
		return frames, diagnostics, directErr
	}
	wire, diagnostics, err := encoder.responsesWireForEvent(event)
	if err != nil || wire.Type == "" {
		return nil, diagnostics, err
	}
	wire.Sequence = encoder.nextWireSequence()
	frame, err := encoder.encodeResponsesStreamFrame(wire)
	return [][]byte{frame}, diagnostics, err
}

func (encoder *responsesStreamEncoder) encodeDirectResponsesEvent(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, bool, error) {
	if event.Type == llmprotocol.EventResponseFailed {
		if event.Failure == llmprotocol.FailureResponse {
			return nil, nil, false, nil
		}
		frames, err := encoder.encodeResponsesTransportFailure(event)
		return frames, nil, true, err
	}
	return encoder.encodeDirectResponsesNonFailureEvent(event)
}

func (encoder *responsesStreamEncoder) encodeDirectResponsesNonFailureEvent(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, bool, error) {
	switch event.Type {
	case llmprotocol.EventResponseStarted:
		frames, err := encoder.encodeResponsesStart(event)
		return frames, nil, true, err
	case llmprotocol.EventOutputItemStarted:
		frames, err := encoder.encodeResponsesItemStart(event)
		return frames, nil, true, err
	case llmprotocol.EventOutputTextDelta:
		frames, diagnostics, err := encoder.encodeResponsesTextDelta(event)
		return frames, diagnostics, true, err
	case llmprotocol.EventReasoningDelta:
		frames, diagnostics, err := encoder.encodeResponsesReasoningDelta(event)
		return frames, diagnostics, true, err
	case llmprotocol.EventToolCallDelta:
		frames, diagnostics, err := encoder.encodeResponsesToolDelta(event)
		return frames, diagnostics, true, err
	case llmprotocol.EventImageGenerationProgress:
		frames, err := encoder.encodeResponsesImageGenerationProgress(event)
		return frames, nil, true, err
	case llmprotocol.EventOutputItemCompleted:
		frames, diagnostics, err := encoder.encodeCompletedResponsesItem(event)
		return frames, diagnostics, true, err
	case llmprotocol.EventUsageUpdated:
		return nil, nil, true, nil
	case llmprotocol.EventProviderOpaque:
		frames, err := encoder.encodeResponsesOpaque(event)
		return frames, nil, true, err
	default:
		return nil, nil, false, nil
	}
}

func (encoder *responsesStreamEncoder) responsesWireForEvent(
	event llmprotocol.Event,
) (responsesEventWire, llmprotocol.Diagnostics, error) {
	switch event.Type {
	case llmprotocol.EventResponseCompleted:
		return encoder.responsesCompletionWire(event)
	case llmprotocol.EventResponseFailed:
		return encoder.responsesFailureWire(event)
	default:
		return responsesEventWire{}, nil, nil
	}
}

func (encoder *responsesStreamEncoder) encodeResponsesItemStart(event llmprotocol.Event) ([][]byte, error) {
	encoder.neutralItemIDs[event.ItemIndex] = event.ItemID
	if event.ToolCall != nil {
		// A Chat stream may reveal the call ID, name, kind, and input in
		// separate deltas. A Responses item needs the full identity at start.
		if !encoder.responsesToolIdentityReady(event.ToolCall) {
			return nil, nil
		}
		frames, _, err := encoder.openResponsesOutput(event, responsesOutputTool)
		return frames, err
	}
	if event.Content != nil && event.Content.Kind == llmprotocol.ContentGeneratedImage {
		frames, _, err := encoder.openResponsesOutput(event, responsesOutputImage)
		return frames, err
	}
	if event.Content != nil && event.Content.Kind == llmprotocol.ContentServerTool {
		frames, _, err := encoder.openResponsesOutput(event, responsesOutputHostedTool)
		return frames, err
	}
	if event.Content != nil && event.Content.Kind == llmprotocol.ContentReasoning {
		key := contentKey(event)
		encoder.encodedKinds[key] = llmprotocol.ContentReasoning
		// An item-start event may identify a reasoning item without identifying
		// whether its later content is summary or encrypted reasoning text. Bind
		// the scope only when the source actually supplies it; the first content
		// event otherwise establishes the scope for its neutral content index.
		if event.Content.Reasoning != "" {
			encoder.reasoningScopes[key] = normalizedReasoningScope(event.Content.Reasoning)
		}
		frames, _, err := encoder.openResponsesOutput(event, responsesOutputReasoning)
		return frames, err
	}
	if event.Content != nil {
		encoder.encodedKinds[contentKey(event)] = event.Content.Kind
		frames, _, err := encoder.openResponsesOutput(event, responsesOutputMessage)
		return frames, err
	}
	return nil, nil
}

func (encoder *responsesStreamEncoder) startResponsesOutput(event llmprotocol.Event, key responsesOutputKey) ([][]byte, error) {
	if encoder.outputStarted[key] {
		return nil, nil
	}
	encoder.outputStarted[key] = true
	encoder.outputIndexes[key] = encoder.nextOutputIndex
	encoder.nextOutputIndex++
	encoder.openOutputs = append(encoder.openOutputs, key)
	encoder.itemOutputKeys[event.ItemIndex] = append(encoder.itemOutputKeys[event.ItemIndex], key)
	if key.kind == responsesOutputHostedTool {
		return encoder.startResponsesHostedTool(event, key)
	}
	item := responsesItemWire{Type: string(key.kind), Status: "in_progress"}
	switch key.kind {
	case responsesOutputMessage:
		item.Role = "assistant"
	case responsesOutputTool:
		item.Type = "function_call"
		if event.ToolCall != nil {
			item.CallID, item.Name, item.Namespace = event.ToolCall.ID, event.ToolCall.Name, event.ToolCall.Namespace
			// The input is carried by delta events. Starting with the first
			// fragment here would duplicate it when clients reconstruct the call.
			item.Arguments = ""
			if event.ToolCall.Kind == llmprotocol.ToolKindCustom {
				item.Type = "custom_tool_call"
			}
		}
	case responsesOutputImage:
		item.Type = "image_generation_call"
	}
	item.ID = encoder.responsesOutputID(event, key, item.Type)
	encoder.outputIDs[key] = item.ID
	wire := responsesEventWire{
		Type:        "response.output_item.added",
		Sequence:    encoder.nextWireSequence(),
		OutputIndex: responsesOutputIndex(encoder.outputIndexes[key]),
		Item:        marshalResponsesEventItem(item),
	}
	frame, err := encoder.encodeResponsesStreamFrame(wire)
	if err != nil {
		return nil, err
	}
	return [][]byte{frame}, nil
}

// responsesOutputID is the id of the wire item of key, of itemType, named as
// the buffered encoder names it from its neutral item's id.
func (encoder *responsesStreamEncoder) responsesOutputID(event llmprotocol.Event, key responsesOutputKey, itemType string) string {
	base := event.ItemID
	if base == "" {
		base = encoder.neutralItemIDs[event.ItemIndex]
	}
	if base == "" {
		base = llmprotocol.StableID("responses-output", event.ResponseID, string(key.kind), strconv.Itoa(event.ItemIndex))
	}
	return responsesItemID(base, len(encoder.itemOutputKeys[event.ItemIndex])-1, itemType)
}

func (encoder *responsesStreamEncoder) encodeResponsesStart(event llmprotocol.Event) ([][]byte, error) {
	if encoder.responseStarted {
		return nil, nil
	}
	encoder.responseStarted = true
	response := newResponsesResponseWire(event.ResponseID, event.Model, "in_progress", encoder.createdAt, encoder.context.ResponseRender)
	frames := make([][]byte, 0, 2)
	for _, eventType := range []string{"response.created", "response.in_progress"} {
		if eventType == "response.created" && event.DynamoNVExt != nil {
			var err error
			response.NVExt, err = encodeDynamoResponseNVExt(event.DynamoNVExt, encoder.policy)
			if err != nil {
				return nil, err
			}
		} else {
			response.NVExt = nil
		}
		wire := responsesEventWire{
			Type: eventType, Sequence: encoder.nextWireSequence(), Response: &response,
		}
		frame, err := encoder.encodeResponsesStreamFrame(wire)
		if err != nil {
			return nil, err
		}
		frames = append(frames, frame)
	}
	return frames, nil
}

func (encoder *responsesStreamEncoder) encodeResponsesToolDelta(event llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	if event.ToolCall == nil {
		return nil, nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "tool_event_invalid", "tool event is invalid", nil)
	}
	frames, err := encoder.encodeResponsesToolProgress(event, string(encoder.toolArguments[event.ItemIndex]))
	return frames, nil, err
}

func (encoder *responsesStreamEncoder) responsesToolIdentityReady(call *llmprotocol.ToolCall) bool {
	if call == nil || call.ID == "" || call.Name == "" {
		return false
	}
	// An empty Kind denotes a function, but an early Chat fragment also has an
	// empty Kind. Its decoder marks the kind known once a type or payload is
	// declared. Other source protocols declare the kind on item start.
	return encoder.context.Source != llmprotocol.OpenAIChatV1 || call.KindKnown || call.Kind == llmprotocol.ToolKindCustom
}

func (encoder *responsesStreamEncoder) encodeResponsesToolProgress(
	event llmprotocol.Event,
	allArguments string,
) ([][]byte, error) {
	if !encoder.responsesToolIdentityReady(event.ToolCall) {
		return nil, nil
	}
	emitted := encoder.toolArgumentsEmitted[event.ItemIndex]
	if emitted > len(allArguments) {
		// A stream that ends mid-call closes the members the model finished:
		// the close is shorter than the fragments the deltas already carried,
		// so nothing is appended and the done events name the close.
		streamed, repaired := encoder.closedToolArguments[event.ItemIndex]
		var closed string
		var ok bool
		if repaired {
			closed, ok = llmprotocol.TruncatedJSONObject(streamed, encoder.policy.Limits.JSONDepth)
		}
		if !repaired || !ok || closed != allArguments {
			return nil, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable,
				"stream_tool_arguments_mismatch", "upstream tool input changed after it was streamed", nil)
		}
		return nil, nil
	}
	if encoder.outputDone[encoder.currentResponsesOutput(event.ItemIndex, responsesOutputTool)] {
		// A call closed before its item once its arguments formed a JSON
		// object, which only whitespace can follow.
		if strings.TrimSpace(allArguments[emitted:]) == "" {
			return nil, nil
		}
		return nil, nonObjectToolArgumentsErrorWithShape([]byte(allArguments))
	}
	frames, key, err := encoder.openResponsesOutput(event, responsesOutputTool)
	if err != nil {
		return nil, err
	}
	if emitted == len(allArguments) {
		return frames, nil
	}
	if encoder.context.Source == llmprotocol.AnthropicMessagesV1 && event.Type == llmprotocol.EventToolCallDelta &&
		event.ToolCall.Arguments == "" && emitted == 0 && strings.TrimSpace(allArguments) == "{}" {
		// Anthropic starts a tool_use with an input of {}, a placeholder the
		// first input_json_delta replaces, and Claude sends an empty one first.
		// Emitted here, the placeholder would precede the arguments, and every
		// later delta would start two bytes late. Completion emits {} when no
		// argument follows.
		return frames, nil
	}
	if encoder.context.Source == llmprotocol.OpenAIChatV1 && event.ToolCall.Kind == "" && event.Type == llmprotocol.EventToolCallDelta &&
		emitted == 0 && strings.TrimSpace(allArguments) == "" {
		// Keep an empty/whitespace prefix private until the call finishes.
		// If an object follows, emit its original prefix with that object;
		// otherwise completion emits the one normalized {} delta.
		return frames, nil
	}
	wire := responsesEventWire{
		Type:        "response.function_call_arguments.delta",
		Sequence:    encoder.nextWireSequence(),
		ItemID:      encoder.outputIDs[key],
		OutputIndex: responsesOutputIndex(encoder.outputIndexes[key]),
		Delta:       allArguments[emitted:],
	}
	if event.ToolCall.Kind == llmprotocol.ToolKindCustom {
		wire.Type = "response.custom_tool_call_input.delta"
	}
	frame, err := encoder.encodeResponsesStreamFrame(wire)
	if err != nil {
		return frames, err
	}
	encoder.toolArgumentsEmitted[event.ItemIndex] = len(allArguments)
	return append(frames, frame), nil
}

func (encoder *responsesStreamEncoder) responsesCompletionWire(
	event llmprotocol.Event,
) (responsesEventWire, llmprotocol.Diagnostics, error) {
	if event.Usage == nil {
		return responsesEventWire{}, nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "usage_event_invalid", "terminal usage is invalid", nil)
	}
	encoder.terminal = true
	response := newResponsesResponseWire(event.ResponseID, event.Model, "completed", encoder.createdAt, encoder.context.ResponseRender)
	output, err := encoder.responsesCompletedOutput()
	if err != nil {
		return responsesEventWire{}, nil, err
	}
	response.Output = output
	response.Usage = encodeResponsesUsage(*event.Usage)
	if event.DynamoNVExt != nil {
		response.NVExt, err = encodeDynamoResponseNVExt(event.DynamoNVExt, encoder.policy)
		if err != nil {
			return responsesEventWire{}, nil, err
		}
	}
	wire := responsesEventWire{
		Type:     "response.completed",
		Response: &response,
	}
	var diagnostics llmprotocol.Diagnostics
	if err := applyResponsesStopReason(&response, event.StopReason, encoder.context.Source, encoder.policy, &diagnostics); err != nil {
		return responsesEventWire{}, diagnostics, err
	}
	if response.Status == "incomplete" {
		wire.Type = "response.incomplete"
	}
	return wire, diagnostics, nil
}

func (encoder *responsesStreamEncoder) responsesFailureWire(
	event llmprotocol.Event,
) (responsesEventWire, llmprotocol.Diagnostics, error) {
	if event.Error == nil {
		return responsesEventWire{}, nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "error_event_invalid", "error event is invalid", nil)
	}
	encoder.terminal = true
	response := newResponsesResponseWire(event.ResponseID, event.Model, "failed", encoder.createdAt, encoder.context.ResponseRender)
	output, err := encoder.responsesCompletedOutput()
	if err != nil {
		return responsesEventWire{}, nil, err
	}
	response.Output = output
	response.Error = &responsesErrorWire{Code: responsesErrorCode(event.Error), Message: event.Error.Message}
	if event.Usage != nil && event.Usage.State == llmprotocol.UsageAvailable {
		response.Usage = encodeResponsesUsage(*event.Usage)
	}
	if event.DynamoNVExt != nil {
		response.NVExt, err = encodeDynamoResponseNVExt(event.DynamoNVExt, encoder.policy)
		if err != nil {
			return responsesEventWire{}, nil, err
		}
	}
	return responsesEventWire{
		Type:     "response.failed",
		Response: &response,
	}, nil, nil
}

func (encoder *responsesStreamEncoder) encodeResponsesTransportFailure(event llmprotocol.Event) ([][]byte, error) {
	if event.Error == nil {
		return nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "error_event_invalid", "error event is invalid", nil)
	}
	encoder.terminal = true
	frame, err := encoder.encodeTransportError(event.Error)
	return [][]byte{frame}, err
}

func (encoder *responsesStreamEncoder) encodeResponsesReasoningDelta(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	var diagnostics llmprotocol.Diagnostics
	if event.Content != nil && event.Content.Signature != "" {
		if err := appendLossy(&diagnostics, encoder.policy, encoder.context.Source, encoder.context.Target, "reasoning.signature", "Responses cannot represent a signed reasoning delta"); err != nil {
			return nil, diagnostics, err
		}
	}
	key := contentKey(event)
	reasoningScope := eventReasoningScope(event)
	if existing := encoder.reasoningScopes[key]; existing != "" && existing != reasoningScope {
		return nil, diagnostics, llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"stream_reasoning_scope_mismatch",
			"upstream stream changed a reasoning content scope",
			nil,
		)
	}
	if event.Delta == "" && encoder.chatSource() {
		return nil, diagnostics, nil
	}
	frames, outputKey, err := encoder.openResponsesOutput(event, responsesOutputReasoning)
	if err != nil {
		return nil, diagnostics, err
	}
	encoder.bindResponsesContent(key, outputKey)
	encoder.encodedKinds[key] = llmprotocol.ContentReasoning
	encoder.reasoningScopes[key] = reasoningScope
	encoder.responsesContentBuilder(key).WriteString(event.Delta)
	started, err := encoder.startResponsesContent(event, outputKey, llmprotocol.ContentReasoning)
	if err != nil {
		return nil, diagnostics, err
	}
	frames = append(frames, started...)
	if event.Delta == "" {
		return frames, diagnostics, nil
	}
	scope := responsesScopeForReasoning(reasoningScope)
	contentIndex := encoder.responsesContentWireIndex(event, outputKey, scope)
	wire := responsesEventWire{
		Type: responsesReasoningDeltaType(reasoningScope), Sequence: encoder.nextWireSequence(),
		ItemID: encoder.outputIDs[outputKey], OutputIndex: responsesOutputIndex(encoder.outputIndexes[outputKey]),
		Delta: event.Delta,
	}
	setResponsesReasoningIndex(&wire, reasoningScope, contentIndex)
	frame, err := encoder.encodeResponsesStreamFrame(wire)
	if err != nil {
		return frames, diagnostics, err
	}
	return append(frames, frame), diagnostics, nil
}

func (encoder *responsesStreamEncoder) encodeResponsesOpaque(event llmprotocol.Event) ([][]byte, error) {
	if event.DynamoRequestID {
		return nil, llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature, "unsupported_dynamo_request_id_translation",
			"Dynamo request_id SSE events cannot be translated across wire formats", nil,
		)
	}
	if event.DynamoNVExt != nil {
		return encoder.encodeDynamoResponsesLifecycle(event)
	}
	if encoder.policy.UnknownFields != llmprotocol.UnknownPreserveSameFormat || encoder.context.Source != encoder.context.Target {
		return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "opaque_event", "opaque provider event cannot cross formats", nil)
	}
	return [][]byte{append([]byte(nil), event.Opaque...)}, nil
}

func (encoder *responsesStreamEncoder) encodeResponsesTextDelta(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	kind, err := encoder.responsesTextKind(event)
	if err != nil {
		return nil, nil, err
	}
	if event.Delta == "" && (event.Content == nil || len(event.Content.Citations) == 0) && encoder.chatSource() {
		return nil, nil, nil
	}
	frames, outputKey, err := encoder.openResponsesOutput(event, responsesOutputMessage)
	if err != nil {
		return nil, nil, err
	}
	encoder.bindResponsesContent(contentKey(event), outputKey)
	content := encoder.recordResponsesTextDelta(event, kind)
	contentIndex := encoder.responsesContentWireIndex(event, outputKey, responsesContentMessage)
	started, err := encoder.startResponsesContent(event, outputKey, content.kind)
	if err != nil {
		return nil, nil, err
	}
	frames = append(frames, started...)
	frames, err = encoder.appendResponsesTextFrame(frames, outputKey, contentIndex, content.kind, event.Delta)
	if err != nil {
		return nil, nil, err
	}
	frames, err = encoder.appendResponsesAnnotations(frames, outputKey, contentIndex, content)
	if err != nil {
		return nil, nil, err
	}
	return frames, nil, nil
}

type responsesRecordedTextDelta struct {
	kind           llmprotocol.ContentKind
	newCitations   []llmprotocol.Citation
	annotationBase int
}

func (encoder *responsesStreamEncoder) responsesTextKind(event llmprotocol.Event) (llmprotocol.ContentKind, error) {
	kind := llmprotocol.ContentText
	if event.Content != nil && event.Content.Kind == llmprotocol.ContentRefusal {
		kind = llmprotocol.ContentRefusal
	}
	if event.Content != nil && len(event.Content.Raw) > 0 {
		return "", errForeignCitations
	}
	if existing := encoder.encodedKinds[contentKey(event)]; existing != "" && existing != kind {
		return "", llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable, "stream_content_kind_mismatch", "upstream stream changed a content block kind", nil,
		)
	}
	return kind, nil
}

func (encoder *responsesStreamEncoder) recordResponsesTextDelta(
	event llmprotocol.Event,
	kind llmprotocol.ContentKind,
) responsesRecordedTextDelta {
	key := contentKey(event)
	encoder.encodedKinds[key] = kind
	encoder.responsesContentBuilder(key).WriteString(event.Delta)
	recorded := responsesRecordedTextDelta{kind: kind, annotationBase: len(encoder.contentCitations[key])}
	if event.Content != nil && len(event.Content.Citations) > 0 {
		recorded.newCitations = event.Content.Citations
		encoder.contentCitations[key] = append(encoder.contentCitations[key], recorded.newCitations...)
	}
	return recorded
}

func (encoder *responsesStreamEncoder) responsesContentBuilder(key streamContentKey) *strings.Builder {
	builder := encoder.contentText[key]
	if builder == nil {
		builder = &strings.Builder{}
		encoder.contentText[key] = builder
	}
	return builder
}

func (encoder *responsesStreamEncoder) appendResponsesTextFrame(
	frames [][]byte,
	outputKey responsesOutputKey,
	contentIndex int,
	kind llmprotocol.ContentKind,
	delta string,
) ([][]byte, error) {
	if delta == "" {
		return frames, nil
	}
	wire := responsesEventWire{
		Type: responsesTextDeltaType(kind), Sequence: encoder.nextWireSequence(),
		ItemID: encoder.outputIDs[outputKey], OutputIndex: responsesOutputIndex(encoder.outputIndexes[outputKey]),
		ContentIndex: responsesContentIndex(contentIndex), Delta: delta,
	}
	frame, err := encoder.encodeResponsesStreamFrame(wire)
	if err != nil {
		return frames, err
	}
	return append(frames, frame), nil
}

func (encoder *responsesStreamEncoder) appendResponsesAnnotations(
	frames [][]byte,
	outputKey responsesOutputKey,
	contentIndex int,
	content responsesRecordedTextDelta,
) ([][]byte, error) {
	for offset, annotation := range encodeResponsesAnnotations(content.newCitations) {
		index := content.annotationBase + offset
		wire := responsesEventWire{
			Type: "response.output_text.annotation.added", Sequence: encoder.nextWireSequence(),
			ItemID: encoder.outputIDs[outputKey], OutputIndex: responsesOutputIndex(encoder.outputIndexes[outputKey]), ContentIndex: responsesContentIndex(contentIndex),
			AnnotationIndex: &index, Annotation: &annotation,
		}
		frame, err := encoder.encodeResponsesStreamFrame(wire)
		if err != nil {
			return nil, err
		}
		frames = append(frames, frame)
	}
	return frames, nil
}

func (encoder *responsesStreamEncoder) responsesContentWireIndex(
	event llmprotocol.Event,
	outputKey responsesOutputKey,
	scope responsesContentScope,
) int {
	key := contentKey(event)
	if index, found := encoder.contentIndexes[key]; found {
		return index
	}
	sequence := responsesOutputContentKey{output: outputKey, scope: scope}
	index := encoder.nextContentIndex[sequence]
	encoder.nextContentIndex[sequence] = index + 1
	encoder.contentIndexes[key] = index
	return index
}

func (encoder *responsesStreamEncoder) encodeCompletedResponsesItem(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	var frames [][]byte
	if event.ToolCall != nil {
		progress, err := encoder.encodeResponsesToolProgress(event, event.ToolCall.Arguments)
		if err != nil {
			return nil, nil, err
		}
		frames = append(frames, progress...)
	}
	keys := append([]responsesOutputKey(nil), encoder.itemOutputKeys[event.ItemIndex]...)
	if len(keys) == 0 {
		kind := responsesCompletionOutputKind(event)
		started, key, err := encoder.openResponsesOutput(event, kind)
		if err != nil {
			return nil, nil, err
		}
		frames = append(frames, started...)
		keys = append(keys, key)
	}
	for _, key := range keys {
		if encoder.outputDone[key] {
			continue
		}
		// A later output of the same item follows a held message.
		released, err := encoder.releaseHeldMessage(false)
		if err != nil {
			return nil, nil, err
		}
		frames = append(frames, released...)
		completed, diagnostics, err := encoder.encodeCompletedResponsesOutput(event, key, true)
		if err != nil {
			return nil, diagnostics, err
		}
		frames = append(frames, completed...)
	}
	return frames, nil, nil
}

func responsesCompletionOutputKind(event llmprotocol.Event) responsesOutputKind {
	if event.ToolCall != nil {
		return responsesOutputTool
	}
	if event.Content == nil {
		return responsesOutputMessage
	}
	switch event.Content.Kind {
	case llmprotocol.ContentReasoning:
		return responsesOutputReasoning
	case llmprotocol.ContentGeneratedImage:
		return responsesOutputImage
	case llmprotocol.ContentServerTool:
		return responsesOutputHostedTool
	default:
		return responsesOutputMessage
	}
}

// encodeCompletedResponsesOutput sends an output's done events. A message
// its item completes is held, since it may be the one the output limit cut.
func (encoder *responsesStreamEncoder) encodeCompletedResponsesOutput(
	event llmprotocol.Event,
	key responsesOutputKey,
	hold bool,
) ([][]byte, llmprotocol.Diagnostics, error) {
	defer encoder.finishResponsesOutput(key)
	if key.kind == responsesOutputMessage || key.kind == responsesOutputReasoning {
		return encoder.encodeCompletedResponsesContent(event, key, hold)
	}
	if key.kind == responsesOutputImage {
		return encoder.encodeCompletedResponsesImage(event, key)
	}
	if key.kind == responsesOutputHostedTool {
		return encoder.encodeCompletedResponsesHostedTool(event, key)
	}
	if event.ToolCall == nil {
		return nil, nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "tool_event_invalid", "tool event is invalid", nil)
	}
	index, id := encoder.outputIndexes[key], encoder.outputIDs[key]
	done := responsesEventWire{
		Type: "response.function_call_arguments.done", Sequence: encoder.nextWireSequence(),
		ItemID: id, OutputIndex: responsesOutputIndex(index),
		Name: event.ToolCall.Name, Arguments: event.ToolCall.Arguments,
	}
	if event.ToolCall.Kind == llmprotocol.ToolKindCustom {
		done.Type, done.Input, done.Name, done.Arguments = "response.custom_tool_call_input.done", event.ToolCall.Arguments, "", ""
	}
	doneFrame, err := encoder.encodeResponsesStreamFrame(done)
	if err != nil {
		return nil, nil, err
	}
	wire := responsesEventWire{
		Type: "response.output_item.done", Sequence: encoder.nextWireSequence(), OutputIndex: responsesOutputIndex(index),
	}
	item := responsesItemWire{
		Type: "function_call", ID: id, Status: "completed",
		CallID: event.ToolCall.ID, Name: event.ToolCall.Name, Namespace: event.ToolCall.Namespace, Arguments: event.ToolCall.Arguments,
	}
	if event.ToolCall.Kind == llmprotocol.ToolKindCustom {
		item.Type, item.Input, item.Arguments = "custom_tool_call", event.ToolCall.Arguments, ""
	}
	wire.Item = marshalResponsesEventItem(item)
	encoder.recordResponsesCompletedOutput(index, wire.Item)
	frame, err := encoder.encodeResponsesStreamFrame(wire)
	return [][]byte{doneFrame, frame}, nil, err
}

func marshalResponsesEventItem(item responsesItemWire) json.RawMessage {
	body, _ := json.Marshal(item)
	return body
}

func (encoder *responsesStreamEncoder) encodeCompletedResponsesContent(
	event llmprotocol.Event,
	outputKey responsesOutputKey,
	hold bool,
) ([][]byte, llmprotocol.Diagnostics, error) {
	parts, frames, err := encoder.collectCompletedResponsesContent(event, outputKey)
	if err != nil {
		return nil, nil, err
	}
	index, id := encoder.outputIndexes[outputKey], encoder.outputIDs[outputKey]
	item, err := marshalCompletedResponsesItem(outputKey, id, parts)
	if err != nil {
		return nil, nil, err
	}
	// An item has one encrypted_content field. Prefer the lowest neutral content
	// index so multiple details cannot make the replay snapshot depend on map order.
	lowest := -1
	for key, detail := range encoder.reasoningDetails {
		if outputKey.kind == responsesOutputReasoning && key.item == event.ItemIndex && encoder.contentSegments[key] == outputKey.segment &&
			llmprotocol.IsResponsesReasoning(&detail) && (lowest < 0 || key.content < lowest) {
			lowest = key.content
			item.EncryptedContent, _ = json.Marshal(detail.Data.Value)
		}
	}
	if outputKey.kind == responsesOutputMessage && hold {
		encoder.heldMessage = &responsesHeldItem{outputIndex: index, item: item}
		return frames, nil, nil
	}
	wire := responsesEventWire{
		Type: "response.output_item.done", Sequence: encoder.nextWireSequence(),
		OutputIndex: responsesOutputIndex(index), Item: marshalResponsesEventItem(item),
	}
	encoder.recordResponsesCompletedOutput(index, wire.Item)
	done, err := encoder.encodeResponsesStreamFrame(wire)
	return append(frames, done), nil, err
}
