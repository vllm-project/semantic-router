package protocolcodec

import (
	"encoding/json"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func (decoder *responsesStreamDecoder) decodeResponsesLifecycleEvent(
	event llmprotocol.Event,
	wire responsesEventWire,
	frame []byte,
) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	var err error
	event, err = decoder.withResponsesDynamoNVExt(event, wire.Response)
	if err != nil {
		return nil, nil, err
	}
	switch wire.Type {
	case "response.created", "response.queued", "response.in_progress":
		if decoder.started {
			if event.DynamoNVExt == nil {
				return nil, nil, nil
			}
			event.Type = llmprotocol.EventProviderOpaque
			event.DynamoResponsesLifecycle = wire.Type
			event.ResponseID, event.Model = wire.Response.ID, wire.Response.Model
			return decoder.emitResponsesEvent(event)
		}
		applyResponsesStart(&event, wire)
	case "response.completed", "response.incomplete":
		if err := decoder.applyResponsesCompletion(&event, wire); err != nil {
			return nil, nil, err
		}
	case "response.failed":
		if err := applyResponseFailure(&event, wire); err != nil {
			return nil, nil, err
		}
	case "error":
		applyResponsesTransportFailure(&event, wire)
	case "response.content_part.added", "response.content_part.done",
		"response.output_text.done", "response.refusal.done",
		"response.reasoning_summary_part.added", "response.reasoning_summary_part.done",
		"response.reasoning_summary_text.done", "response.reasoning_text.done",
		// A web search's progress carries nothing but its item: the item's
		// added and done events hold it, and a Responses client gets the
		// progress again around them.
		"response.web_search_call.in_progress", "response.web_search_call.searching", "response.web_search_call.completed":
		return nil, nil, nil
	case "response.metadata":
		// ChatGPT's Codex backend reports moderation results mid-stream. The
		// event carries no output, so it is reported and dropped.
		var diagnostics llmprotocol.Diagnostics
		appendProviderFieldOmission(&diagnostics, decoder.policy, llmprotocol.OpenAIResponsesV1,
			"stream.response.metadata", "provider moderation metadata has no protocol-neutral representation")
		return nil, diagnostics, nil
	case "response.function_call_arguments.done", "response.custom_tool_call_input.done":
		if err := decoder.validateResponsesToolDone(wire); err != nil {
			return nil, nil, err
		}
		return nil, nil, nil
	default:
		if err := decoder.applyUnknownResponsesEvent(&event, frame); err != nil {
			return nil, nil, err
		}
	}
	return decoder.emitResponsesEvent(event)
}

func (decoder *responsesStreamDecoder) withResponsesDynamoNVExt(
	event llmprotocol.Event,
	response *responsesResponseWire,
) (llmprotocol.Event, error) {
	if response == nil {
		return event, nil
	}
	nvext, err := decoder.decodeResponsesDynamoNVExt(response.NVExt)
	if err != nil {
		return llmprotocol.Event{}, err
	}
	event.DynamoNVExt = nvext
	return event, nil
}

func (decoder *responsesStreamDecoder) decodeResponsesDynamoNVExt(
	raw json.RawMessage,
) (*llmprotocol.DynamoResponseNVExt, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	if decoder.context.Source != llmprotocol.OpenAIResponsesV1 || decoder.context.Target != llmprotocol.OpenAIResponsesV1 {
		return nil, llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature, "unsupported_dynamo_nvext_translation",
			"Dynamo nvext stream resources cannot be translated across wire formats", nil,
		)
	}
	limit := decoder.policy.Limits.DynamoNVExtStreamBytes
	if limit > 0 && (decoder.dynamoNVExtBytes > limit || len(raw) > limit-decoder.dynamoNVExtBytes) {
		return nil, llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable, "dynamo_nvext_stream_size_limit",
			"upstream Dynamo nvext stream exceeds the configured cumulative limit", nil,
		)
	}
	extension, err := decodeDynamoResponseNVExt(raw, decoder.policy)
	if err != nil {
		return nil, err
	}
	decoder.dynamoNVExtBytes += len(raw)
	return extension, nil
}

func (decoder *responsesStreamDecoder) validateResponsesToolDone(wire responsesEventWire) error {
	index := responsesWireOutputIndex(wire)
	call := decoder.toolCalls[index]
	if wire.Type == "response.function_call_arguments.done" && wire.Name != "" && wire.Name != call.Name {
		return invalidProviderResponse("stream_tool_identity_mismatch", "Responses function-call done event changed the tool name")
	}
	arguments := decoder.toolArguments[index]
	complete := wire.Arguments
	if wire.Type == "response.custom_tool_call_input.done" {
		complete = wire.Input
	}
	if len(arguments) == 0 {
		// A cut call's arguments stop inside an object; the stream state decides it at the terminal event.
		if wire.Type == "response.function_call_arguments.done" && !isJSONObject([]byte(complete), decoder.policy.Limits.JSONDepth) &&
			!isTruncatedJSONObject([]byte(complete), decoder.policy.Limits.JSONDepth) {
			return invalidProviderResponseWithCause(
				"invalid_stream_tool_arguments",
				"Responses function-call done arguments must be a JSON object",
				toolArgumentsEvidence([]byte(complete)),
			)
		}
		decoder.toolArguments[index] = []byte(complete)
		decoder.toolArgumentsDone[index] = true
		return nil
	}
	if string(arguments) != complete {
		return invalidProviderResponse("stream_tool_arguments_mismatch", "Responses function-call done arguments do not match streamed arguments")
	}
	decoder.toolArgumentsDone[index] = true
	return nil
}

func applyResponsesStart(event *llmprotocol.Event, wire responsesEventWire) {
	event.Type = llmprotocol.EventResponseStarted
	if wire.Response != nil {
		event.ResponseID, event.Model = wire.Response.ID, wire.Response.Model
		event.CreatedAt = responsesCreatedTime(wire.Response.CreatedAt)
	}
}

func (decoder *responsesStreamDecoder) applyResponsesItemStart(event *llmprotocol.Event, wire responsesEventWire) error {
	event.Type = llmprotocol.EventOutputItemStarted
	if len(wire.Item) == 0 {
		return nil
	}
	item, err := decodeResponsesItemWire(wire.Item, decoder.policy, true)
	if err != nil {
		return err
	}
	if err := validateResponsesOutputItemResource(wire.Item, item, decoder.policy.Limits); err != nil {
		return err
	}
	if item.Status != "" && item.Status != "in_progress" {
		return invalidProviderResponse(
			"stream_item_status_mismatch",
			"Responses output item added event requires in_progress status",
		)
	}
	event.ItemID = item.ID
	decoder.itemTypes[responsesWireOutputIndex(wire)] = item.Type
	event.Role = llmprotocol.RoleAssistant
	switch item.Type {
	case "function_call", "custom_tool_call":
		call := llmprotocol.ToolCall{ID: item.CallID, Name: item.Name, Arguments: item.Arguments, Namespace: item.Namespace}
		if item.Type == "custom_tool_call" {
			call.Kind, call.Arguments = llmprotocol.ToolKindCustom, item.Input
		}
		event.ToolCall = &call
	case "reasoning":
		event.Content = &llmprotocol.Content{Kind: llmprotocol.ContentReasoning}
	case "image_generation_call":
		event.Content = &llmprotocol.Content{
			Kind:           llmprotocol.ContentGeneratedImage,
			GeneratedImage: decodeResponsesGeneratedImage(item),
		}
	case "web_search_call":
		content := responsesHostedToolContent(item)
		event.Content = &content
	}
	return nil
}

func (decoder *responsesStreamDecoder) applyResponsesToolDelta(event *llmprotocol.Event, wire responsesEventWire) error {
	event.Type = llmprotocol.EventToolCallDelta
	call := decoder.toolCalls[responsesWireOutputIndex(wire)]
	if wire.Type == "response.custom_tool_call_input.delta" {
		call.Kind = llmprotocol.ToolKindCustom
	}
	if len(wire.Item) > 0 {
		item, err := decodeResponsesItemWire(wire.Item, decoder.policy, true)
		if err != nil {
			return err
		}
		if item.CallID != "" {
			call.ID = item.CallID
		}
	}
	if wire.Name != "" {
		call.Name = wire.Name
	}
	call.Arguments = wire.Delta
	event.ToolCall = &call
	return nil
}

func (decoder *responsesStreamDecoder) applyResponsesCompletion(event *llmprotocol.Event, wire responsesEventWire) error {
	event.Type = llmprotocol.EventResponseCompleted
	event.StopReason = llmprotocol.StopEndTurn
	if wire.Type == "response.completed" && decoder.hasCompletedToolCall() {
		event.StopReason = llmprotocol.StopToolCall
	}
	if wire.Type == "response.incomplete" {
		event.StopReason = llmprotocol.StopUnknown
		if wire.Response != nil && wire.Response.IncompleteDetails != nil {
			switch wire.Response.IncompleteDetails.Reason {
			case "max_output_tokens":
				event.StopReason = llmprotocol.StopMaxTokens
			case "content_filter":
				event.StopReason = llmprotocol.StopContentFilter
			}
		}
	}
	if wire.Response != nil && wire.Response.Usage != nil {
		usage, err := decodeResponsesUsage(*wire.Response.Usage)
		if err != nil {
			return err
		}
		event.Usage = &usage
	}
	return nil
}

func (decoder *responsesStreamDecoder) hasCompletedToolCall() bool {
	for index, itemType := range decoder.itemTypes {
		if (itemType == "function_call" || itemType == "custom_tool_call") && decoder.completedItems[index] {
			return true
		}
	}
	return false
}

func (decoder *responsesStreamDecoder) applyUnknownResponsesEvent(event *llmprotocol.Event, frame []byte) error {
	if decoder.policy.UnknownFields != llmprotocol.UnknownPreserveSameFormat || decoder.context.Source != decoder.context.Target {
		return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unknown_stream_event", "Responses stream event is unsupported", nil)
	}
	event.Type, event.Opaque = llmprotocol.EventProviderOpaque, append([]byte(nil), frame...)
	return nil
}

func (decoder *responsesStreamDecoder) emitResponsesEvent(
	event llmprotocol.Event,
) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	normalized, err := decoder.next(event)
	if err != nil {
		return nil, nil, err
	}
	return []llmprotocol.Event{normalized}, nil, nil
}

func (decoder *responsesStreamDecoder) applyResponseAnnotation(
	event *llmprotocol.Event, wire responsesEventWire,
) error {
	if wire.Annotation == nil {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_annotation_missing", "Responses citation event is missing its annotation", nil)
	}
	outputIndex := responsesWireOutputIndex(wire)
	itemID, itemFound := decoder.itemIDs[outputIndex]
	if !itemFound || wire.ItemID == "" || wire.ItemID != itemID {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_annotation_item", "Responses citation event does not match its active output item", nil)
	}
	if wire.ContentIndex == nil {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_annotation_content_index", "Responses citation event is missing its content index", nil)
	}
	key := streamContentKey{item: outputIndex, content: *wire.ContentIndex}
	expected := decoder.nextAnnotationIndexes[key]
	if wire.AnnotationIndex == nil || *wire.AnnotationIndex != expected {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_annotation_index", "Responses citation indexes must be monotonic and contiguous", nil)
	}
	citations, err := decodeResponsesAnnotations([]responsesAnnotationWire{*wire.Annotation})
	if err != nil {
		return err
	}
	event.Type = llmprotocol.EventOutputTextDelta
	event.Content = &llmprotocol.Content{Kind: llmprotocol.ContentText, Citations: citations}
	decoder.nextAnnotationIndexes[key] = expected + 1
	return nil
}

func (decoder *responsesStreamDecoder) applyCompletedResponseItem(
	event *llmprotocol.Event, wire responsesEventWire,
) error {
	event.Type = llmprotocol.EventOutputItemCompleted
	if len(wire.Item) == 0 {
		return nil
	}
	item, err := decoder.validateCompletedResponseItem(wire)
	if err != nil {
		return err
	}
	event.ItemID = item.ID
	if err := decoder.applyCompletedResponseItemKind(event, wire, item); err != nil {
		return err
	}
	decoder.completedOutput[responsesWireOutputIndex(wire)] = append(json.RawMessage(nil), wire.Item...)
	return nil
}

func (decoder *responsesStreamDecoder) validateCompletedResponseItem(wire responsesEventWire) (responsesItemWire, error) {
	item, err := decodeResponsesItemWire(wire.Item, decoder.policy, true)
	if err != nil {
		return responsesItemWire{}, err
	}
	if err := validateResponsesOutputItemResource(wire.Item, item, decoder.policy.Limits); err != nil {
		return responsesItemWire{}, err
	}
	if item.Type == "image_generation_call" && item.Status != "completed" && item.Status != "failed" {
		return responsesItemWire{}, invalidProviderResponse(
			"stream_item_status_mismatch", "Responses image generation item done event requires completed or failed status",
		)
	}
	if item.Type == "web_search_call" && item.Status != "completed" && item.Status != "failed" {
		return responsesItemWire{}, invalidProviderResponse(
			"stream_item_status_mismatch", "Responses web search item done event requires completed or failed status",
		)
	}
	if item.Type != "image_generation_call" && item.Type != "web_search_call" && item.Status != "" && item.Status != "completed" && item.Status != "incomplete" {
		return responsesItemWire{}, invalidProviderResponse(
			"stream_item_status_mismatch", "Responses output item done event requires completed or incomplete status",
		)
	}
	if expected := decoder.itemTypes[responsesWireOutputIndex(wire)]; expected == "" || item.Type != expected {
		return responsesItemWire{}, invalidProviderResponse(
			"stream_item_kind_mismatch", "Responses output item completion changed its item type",
		)
	}
	return item, nil
}

func (decoder *responsesStreamDecoder) applyCompletedResponseItemKind(
	event *llmprotocol.Event,
	wire responsesEventWire,
	item responsesItemWire,
) error {
	switch item.Type {
	case "function_call":
		event.ToolCall = &llmprotocol.ToolCall{ID: item.CallID, Name: item.Name, Arguments: item.Arguments, Namespace: item.Namespace}
	case "custom_tool_call":
		event.ToolCall = &llmprotocol.ToolCall{Kind: llmprotocol.ToolKindCustom, ID: item.CallID, Name: item.Name, Arguments: item.Input, Namespace: item.Namespace}
	case "message":
		if decoder.itemKinds[responsesWireOutputIndex(wire)] == llmprotocol.ContentToolCall {
			return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "stream_item_kind_mismatch", "upstream completed a tool item as a message", nil)
		}
	case "reasoning":
		event.Content = &llmprotocol.Content{Kind: llmprotocol.ContentReasoning}
		encrypted, err := decodeResponsesEncryptedReasoning(item, decoder.policy, true)
		if err != nil {
			return err
		}
		if encrypted != nil {
			event.Content = encrypted
		}
	case "image_generation_call":
		event.Content = &llmprotocol.Content{
			Kind:           llmprotocol.ContentGeneratedImage,
			GeneratedImage: decodeResponsesGeneratedImage(item),
		}
	case "web_search_call":
		content := responsesHostedToolContent(item)
		event.Content = &content
	default:
		return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_output_item", "Responses completed an unsupported output item", nil)
	}
	return nil
}

func applyResponseFailure(event *llmprotocol.Event, wire responsesEventWire) error {
	event.Type = llmprotocol.EventResponseFailed
	event.StopReason = llmprotocol.StopError
	event.Failure = llmprotocol.FailureResponse
	event.Error = llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "upstream_stream_error", "upstream stream failed", nil)
	var upstreamError *responsesErrorWire
	if wire.Response != nil {
		event.ResponseID, event.Model = wire.Response.ID, wire.Response.Model
		upstreamError = wire.Response.Error
		if wire.Response.Usage != nil {
			usage, err := decodeResponsesUsage(*wire.Response.Usage)
			if err != nil {
				return err
			}
			event.Usage = &usage
		}
	}
	if upstreamError != nil {
		event.Error.Category = decodeProviderErrorCategory(upstreamError.Code)
		event.Error.Code, event.Error.Message = upstreamError.Code, upstreamError.Message
		event.Error.ProviderFramed = true
	}
	return nil
}

func applyResponsesTransportFailure(event *llmprotocol.Event, wire responsesEventWire) {
	event.Type = llmprotocol.EventResponseFailed
	event.StopReason = llmprotocol.StopError
	event.Failure = llmprotocol.FailureTransport
	event.Error = llmprotocol.NewError(
		llmprotocol.ErrorUpstreamUnavailable, "upstream_stream_error", "upstream stream failed", nil,
	)
	if wire.Code != nil {
		event.Error.Code = *wire.Code
		event.Error.Category = decodeProviderErrorCategory(*wire.Code)
		event.Error.ProviderFramed = true
	}
	if wire.Message != "" {
		event.Error.Message = wire.Message
		event.Error.ProviderFramed = true
	}
	if wire.Param != nil {
		event.Error.Parameter = *wire.Param
		event.Error.ProviderFramed = true
	}
}

func (decoder *responsesStreamDecoder) Finalize(reason error) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	events, diagnostics, frameErr := finalizeDecoderFrames(decoder.framer.Finalize, decoder.pushFrame, decoder.policy.Limits.Diagnostics)
	if frameErr != nil {
		return events, diagnostics, frameErr
	}
	terminalEvents, finalizeDiagnostics, err := decoder.finalize(reason)
	events = append(events, terminalEvents...)
	diagnostics = appendDiagnostics(diagnostics, finalizeDiagnostics, decoder.policy.Limits.Diagnostics)
	return events, diagnostics, err
}
