package protocolcodec

import (
	"bytes"
	"cmp"
	"encoding/json"
	"sort"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

type chatStreamDecoder struct {
	streamState
	framer                 sseFramer
	contentIndexes         map[chatContentKey]int
	nextContentIndexes     map[int]int
	lastWasReasoning       bool                 // choice 0's last text was reasoning; decodeChoice rejects other choices
	heldChoice             *chatChunkChoiceWire // a first delta with an answer and reasoning, held until their order is chosen
	answerFirst            bool                 // the delta after heldChoice had reasoning and no answer text
	toolKinds              map[int]llmprotocol.ToolKind
	providerReported       bool
	nativeReasonReported   bool
	reportedOmissions      map[string]bool
	sourceStop             string
	stopSequence           string
	deferredToolCompletion bool         // empty calls wait for trailing output-limit usage
	nullToolArguments      map[int]bool // raw null placeholders, indexed by neutral item
	reasoningDetails       *chatReasoningDetailState
	toolIndexes            chatToolIndexAssigner // positions for tool calls that omit "index"
	dynamoNVExtBytes       int
}

type chatContentKey struct {
	item int
	kind llmprotocol.ContentKind
}
type chatStreamEncoder struct {
	streamState
	itemStarted bool
	toolCalls   map[string]*chatStreamToolCall
}

// chatStreamToolCall is what a Chat client already holds of one call. Clients
// join the string fields of a call's deltas, so each identity field goes out
// once: the ID and type with the first delta, the name with the first delta
// that knows it.
type chatStreamToolCall struct {
	index                          int
	announced, named, hasArguments bool
}

func (OpenAIChatCodec) NewDecoder(context llmprotocol.StreamContext, policy llmprotocol.Policy) llmprotocol.StreamDecoder {
	return &chatStreamDecoder{
		streamState:        streamState{context: context, policy: policy},
		framer:             newSSEFramer(policy.Limits.SSEFrameBytes),
		contentIndexes:     make(map[chatContentKey]int),
		nextContentIndexes: make(map[int]int),
		toolKinds:          make(map[int]llmprotocol.ToolKind),
	}
}

func (OpenAIChatCodec) NewEncoder(context llmprotocol.StreamContext, policy llmprotocol.Policy) llmprotocol.StreamEncoder {
	return &chatStreamEncoder{
		streamState: streamState{context: context, policy: policy},
		toolCalls:   make(map[string]*chatStreamToolCall),
	}
}

type chatChunkWire struct {
	ID                string                `json:"id"`
	Object            string                `json:"object,omitempty"`
	Created           int64                 `json:"created,omitempty"`
	Model             string                `json:"model,omitempty"`
	Provider          *string               `json:"provider,omitempty"`
	Choices           []chatChunkChoiceWire `json:"choices,omitempty"`
	Usage             *chatUsageWire        `json:"usage,omitempty"`
	Moderation        json.RawMessage       `json:"moderation,omitempty"`
	Obfuscation       string                `json:"obfuscation,omitempty"`
	Error             *chatErrorWire        `json:"error,omitempty"`
	ServiceTier       *chatServiceTierWire  `json:"service_tier,omitempty"`
	SystemFingerprint *string               `json:"system_fingerprint,omitempty"`
	PromptTokenIDs    []int64               `json:"prompt_token_ids,omitempty"`
	// vLLM's serving metadata, as in chatResponseWire. vLLM-Omni sends an
	// empty metrics object on every chunk.
	PromptLogprobs   json.RawMessage `json:"prompt_logprobs,omitempty"`
	PromptText       json.RawMessage `json:"prompt_text,omitempty"`
	KVTransferParams json.RawMessage `json:"kv_transfer_params,omitempty"`
	ECTransferParams json.RawMessage `json:"ec_transfer_params,omitempty"`
	Metrics          json.RawMessage `json:"metrics,omitempty"`
	// vLLM-Omni names the output modality of every chunk. A text chunk
	// carries answer text; any other modality is refused, because its
	// delta.content holds encoded media, not text.
	Modality        *string         `json:"modality,omitempty"`
	DoRemoteDecode  *bool           `json:"do_remote_decode,omitempty"`
	DoRemotePrefill *bool           `json:"do_remote_prefill,omitempty"`
	RemoteBlockIDs  []int64         `json:"remote_block_ids,omitempty"`
	RemoteEngineID  *string         `json:"remote_engine_id,omitempty"`
	RemoteHost      *string         `json:"remote_host,omitempty"`
	RemotePort      *int64          `json:"remote_port,omitempty"`
	XGroq           json.RawMessage `json:"x_groq,omitempty"`
	// Cerebras reports serving timing metadata on every response. It is
	// provider timing metadata, not output content.
	TimeInfo json.RawMessage `json:"time_info,omitempty"`
	NVExt    json.RawMessage `json:"nvext,omitempty"`
	// Ollama reports generation timings in an object beside the final usage.
	Timings map[string]json.RawMessage `json:"timings,omitempty"`
	// Aggregator gateways may report the handling agent alongside a chunk.
	// It is transport metadata, not response content.
	Agent json.RawMessage `json:"agent,omitempty"`
	// Mistral reports a stream transport marker alongside chunks.
	// It is transport metadata, not response content.
	P *string `json:"p,omitempty"`
	// Perplexity Sonar chunks carry model source citations and search
	// results at the top level. Neither has a neutral slot, so both are
	// dropped with a diagnostic instead of failing the strict decode.
	Citations     json.RawMessage `json:"citations,omitempty"`
	SearchResults json.RawMessage `json:"search_results,omitempty"`
}

// chatUsageChunkWire is the usage-only chunk that ends a stream whose client
// asked for usage. OpenAI sends its choices as an empty list, and clients find
// the chunk by that list, so it is never left out.
type chatUsageChunkWire struct {
	chatChunkWire
	Choices []chatChunkChoiceWire `json:"choices"`
}

// chatNullUsageChunkWire is any other chunk of a stream whose client asked for
// usage, which OpenAI sends with "usage": null.
type chatNullUsageChunkWire struct {
	chatChunkWire
	Usage *chatUsageWire `json:"usage"`
}

// vllmServingMetadata is chatResponseWire.vllmServingMetadata for a chunk.
func (wire chatChunkWire) vllmServingMetadata() map[string]bool {
	fields := map[string]bool{
		"stream.prompt_logprobs":    vllmMetadataPresent(wire.PromptLogprobs),
		"stream.prompt_text":        vllmMetadataPresent(wire.PromptText),
		"stream.kv_transfer_params": vllmMetadataPresent(wire.KVTransferParams),
		"stream.ec_transfer_params": vllmMetadataPresent(wire.ECTransferParams),
		"stream.metrics":            vllmMetadataPresent(wire.Metrics),
	}
	for _, choice := range wire.Choices {
		fields["stream.choices.routed_experts"] = fields["stream.choices.routed_experts"] || vllmMetadataPresent(choice.RoutedExperts)
		fields["stream.choices.weight_versions"] = fields["stream.choices.weight_versions"] || vllmMetadataPresent(choice.WeightVersions)
	}
	return fields
}

func (wire chatChunkWire) hasLegacyKVTransferMetadata() bool {
	return wire.DoRemoteDecode != nil || wire.DoRemotePrefill != nil || wire.RemoteBlockIDs != nil ||
		wire.RemoteEngineID != nil || wire.RemoteHost != nil || wire.RemotePort != nil
}

func (wire chatChunkWire) hasTokenizedToolArguments() bool {
	for _, choice := range wire.Choices {
		for _, call := range choice.Delta.ToolCalls {
			if call.Function.TokenizedArguments != nil {
				return true
			}
		}
	}
	return false
}

type chatChunkChoiceWire struct {
	Index              int                 `json:"index"`
	Delta              chatChunkDeltaWire  `json:"delta"`
	FinishReason       *string             `json:"finish_reason"`
	NativeFinishReason *string             `json:"native_finish_reason,omitempty"`
	Logprobs           *chatLogprobsWire   `json:"logprobs,omitempty"`
	StopReason         *chatStopReasonWire `json:"stop_reason,omitempty"`
	TokenIDs           []int64             `json:"token_ids,omitempty"`
	// vLLM serving metadata, as in chatChoiceWire; weight_versions comes on
	// the final chunk of a choice.
	RoutedExperts  json.RawMessage `json:"routed_experts,omitempty"`
	WeightVersions json.RawMessage `json:"weight_versions,omitempty"`
}

type chatChunkDeltaWire struct {
	Role               string                    `json:"role,omitempty"`
	Content            json.RawMessage           `json:"content,omitempty"`
	Reasoning          *string                   `json:"reasoning_content,omitempty"`
	AlternateReasoning *string                   `json:"reasoning,omitempty"`
	ReasoningDetails   []chatReasoningDetailWire `json:"reasoning_details,omitempty"`
	Refusal            *string                   `json:"refusal,omitempty"`
	Audio              *chatAudioOutputWire      `json:"audio,omitempty"`
	LegacyFunctionCall *chatLegacyCallWire       `json:"function_call,omitempty"`
	ToolCalls          []chatChunkToolCallWire   `json:"tool_calls,omitempty"`
	Annotations        []chatAnnotationWire      `json:"annotations,omitempty"`
}

type chatChunkToolCallWire struct {
	Index    int                  `json:"index"`
	ID       string               `json:"id,omitempty"`
	Type     string               `json:"type,omitempty"`
	Function chatFunctionCallWire `json:"function,omitzero"`
	Custom   *chatCustomCallWire  `json:"custom,omitempty"`
}

func (decoder *chatStreamDecoder) Push(chunk []byte) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	events, diagnostics, err := decoder.push(chunk)
	if err != nil {
		// The engine encodes the valid prefix before it surfaces the error, so
		// a held choice goes out with it. An error of its own came first, so
		// it is the one to report.
		held, heldErr := decoder.releaseHeld(nil)
		events = append(events, held...)
		if heldErr != nil {
			err = heldErr
		}
	}
	return events, diagnostics, err
}

func (decoder *chatStreamDecoder) push(chunk []byte) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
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

func (decoder *chatStreamDecoder) pushFrame(frame []byte) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	parsed, err := decoder.parseProviderSSEFrame(frame)
	if err != nil {
		return nil, nil, err
	}
	if parsed.Event == "request_id" {
		if decoder.terminal {
			return nil, nil, invalidProviderResponse("stream_event_after_terminal", "Chat stream emitted a request_id event after its terminal sentinel")
		}
		event, eventErr := decoder.next(llmprotocol.Event{
			Type: llmprotocol.EventProviderOpaque, Opaque: append([]byte(nil), frame...), DynamoRequestID: true,
		})
		return []llmprotocol.Event{event}, nil, eventErr
	}
	if !parsed.HasData {
		return nil, nil, nil
	}
	if bytes.Equal(bytes.TrimSpace(parsed.Data), []byte("[DONE]")) {
		// A repeated sentinel is not data after the terminal: gateways that
		// re-split frames can send it twice. The stream is already complete,
		// so treat it as a no-op like the Anthropic decoder does.
		if decoder.terminal {
			return nil, nil, nil
		}
		var completed []llmprotocol.Event
		if decoder.deferredToolCompletion {
			if llmprotocol.ToolCallStopAtOutputLimit(decoder.stop, decoder.usage, decoder.policy.RequestOutputLimit) {
				decoder.stop = llmprotocol.StopMaxTokens
			}
			completed, err = decoder.completeActiveChatItems()
			if err != nil {
				return completed, nil, err
			}
			decoder.deferredToolCompletion = false
		}
		events, doneErr := decoder.completeResponse()
		return append(completed, events...), nil, doneErr
	}
	if decoder.terminal {
		return nil, nil, invalidProviderResponse("stream_event_after_terminal", "Chat stream emitted data after its terminal sentinel")
	}
	var chunk chatChunkWire
	_, unknownFields, err := decodeChatProviderWire(parsed.Data, &chunk, decoder.policy)
	if err != nil {
		return nil, nil, err
	}
	if reservedErr := rejectRouterExtensionFields(unknownFields); reservedErr != nil {
		return nil, nil, reservedErr
	}
	var diagnostics llmprotocol.Diagnostics
	decoder.appendStreamUnknownFields(&diagnostics, llmprotocol.OpenAIChatV1, unknownFields)
	decoder.toolIndexes.assign(parsed.Data, chunk.Choices)
	if err := validateChatStreamChunk(chunk); err != nil {
		return nil, diagnostics, err
	}
	dynamoNVExt, err := decoder.decodeDynamoNVExt(chunk.NVExt)
	if err != nil {
		return nil, nil, err
	}
	if normalizeErr := normalizeChatStreamChoices(chunk.Choices, decoder.policy); normalizeErr != nil {
		return nil, diagnostics, normalizeErr
	}
	if decoder.context.Target == llmprotocol.OpenAIResponsesV1 && len(chunk.Choices) == 1 && len(chunk.Choices[0].Delta.ToolCalls) > 0 {
		if nullErr := decoder.observeNullChatStreamArguments(parsed.Data, chunk.Choices[0].Delta.ToolCalls); nullErr != nil {
			return nil, diagnostics, nullErr
		}
	}
	// Some gateways emit empty synthetic chunks while waiting for the first
	// model token. Before a response has started, any such chunk is a
	// heartbeat: it must not establish the response ID or model identity, or
	// it would poison a stream that later switches to its real identity. Once
	// a response has started, only the exact keepalive sentinel stays exempt,
	// so a post-start empty chunk carrying a different response ID still
	// fails closed through identity observation.
	if dynamoNVExt == nil && isGatewayChatKeepalive(chunk) && (!decoder.started || isExactGatewayKeepalive(chunk)) {
		diagnostics = decoder.appendProviderChunkDiagnostics(chunk, diagnostics)
		return nil, diagnostics, nil
	}
	if err := decoder.observeProviderIdentity(chunk.ID, chunk.Model); err != nil {
		return nil, diagnostics, err
	}
	return decoder.decodeValidatedChunk(chunk, dynamoNVExt, diagnostics)
}

func (decoder *chatStreamDecoder) decodeValidatedChunk(chunk chatChunkWire, dynamoNVExt *llmprotocol.DynamoResponseNVExt, diagnostics llmprotocol.Diagnostics) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	if chunk.Error != nil {
		if dynamoNVExt != nil {
			return nil, nil, invalidProviderResponse("dynamo_nvext_error_chunk", "Chat stream error chunks cannot carry Dynamo nvext")
		}
		events, failureErr := decoder.nextAfterHeld(chatStreamFailureEvent(chunk.Error))
		return events, diagnostics, failureErr
	}
	events, chunkDiagnostics, err := decoder.decodeOrHoldChunk(chunk)
	diagnostics = appendDiagnostics(diagnostics, chunkDiagnostics, decoder.policy.Limits.Diagnostics)
	if err == nil && dynamoNVExt != nil {
		extensionEvent, extensionErr := decoder.next(llmprotocol.Event{
			Type: llmprotocol.EventProviderOpaque, ResponseID: chunk.ID, Model: chunk.Model,
			DynamoNVExt: dynamoNVExt,
		})
		if extensionErr != nil {
			return events, diagnostics, extensionErr
		}
		events = append(events, extensionEvent)
	}
	diagnostics = decoder.appendProviderChunkDiagnostics(chunk, diagnostics)
	return events, diagnostics, err
}

func (decoder *chatStreamDecoder) decodeDynamoNVExt(raw json.RawMessage) (*llmprotocol.DynamoResponseNVExt, error) {
	if len(raw) == 0 {
		return nil, nil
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

// A first delta with both the answer and reasoning has lost their order.
// vLLM's basic think-first parsers put the reasoning first, but Mistral's
// parser starts in content and can put the answer first. Unless the delta
// finishes the choice, its choice is held until the next chunk that is not
// quiet, which sets the order, or the end of the stream; the rest of the
// chunk, such as the response start and usage, decodes now.
func (decoder *chatStreamDecoder) decodeOrHoldChunk(chunk chatChunkWire) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	var events []llmprotocol.Event
	if decoder.heldChoice != nil && (!chatChunkIsQuiet(chunk) || decoder.heldChoiceNeedsBudget()) {
		released, err := decoder.releaseHeld(&chunk)
		if err != nil {
			return released, nil, err
		}
		events = released
	}
	holds := decoder.opensWithoutOrder(chunk)
	if holds {
		choice := chunk.Choices[0]
		decoder.heldChoice = &choice
		chunk.Choices = nil
	}
	chunkEvents, diagnostics, err := decoder.decodeChunkEvents(chunk)
	if holds && err != nil {
		// A failing chunk emits none of its events.
		decoder.heldChoice = nil
	}
	return append(events, chunkEvents...), diagnostics, err
}

// A held opening choice already carries answer text; only its event order
// is pending. Partial frames and rejected chunks never become held choices.
func (decoder *chatStreamDecoder) hasPendingContent() bool {
	return decoder.heldChoice != nil
}

func (decoder *chatStreamDecoder) opensWithoutOrder(chunk chatChunkWire) bool {
	// A Chat target carries reasoning and answer in separate fields, so there is
	// no block order to choose.
	if len(chunk.Choices) != 1 || decoder.lastWasReasoning || decoder.context.Target == llmprotocol.OpenAIChatV1 {
		return false
	}
	choice := chunk.Choices[0]
	_, textStarted := decoder.contentIndexes[chatContentKey{item: choice.Index, kind: llmprotocol.ContentText}]
	return choice.Index == 0 && choice.FinishReason == nil && !textStarted &&
		chatDeltaHasText(choice) && chatDeltaReasoning(choice) != nil
}

// The held choice needs an event for its item and each text part, and two
// per tool call. It goes out before a quiet chunk could spend that budget.
func (decoder *chatStreamDecoder) heldChoiceNeedsBudget() bool {
	limit := decoder.policy.Limits.Events
	need := 1 + 4 + 2*len(decoder.heldChoice.Delta.ToolCalls)
	return limit > 0 && decoder.events+need+1 > limit
}

// releaseHeld decodes the held choice. If the next delta is a single choice
// with reasoning and no answer text, as when Mistral's answer-first opening
// goes on, the held answer goes first. Any other next delta, or the end of the
// stream (next is nil), puts the reasoning first.
func (decoder *chatStreamDecoder) releaseHeld(next *chatChunkWire) ([]llmprotocol.Event, error) {
	held := decoder.heldChoice
	if held == nil {
		return nil, nil
	}
	decoder.heldChoice = nil
	decoder.answerFirst = next != nil && len(next.Choices) == 1 &&
		chatDeltaReasoning(next.Choices[0]) != nil && !chatDeltaHasText(next.Choices[0])
	defer func() { decoder.answerFirst = false }()
	return decoder.decodeChoice(*held)
}

func (decoder *chatStreamDecoder) nextAfterHeld(event llmprotocol.Event) ([]llmprotocol.Event, error) {
	events, err := decoder.releaseHeld(nil)
	if err != nil {
		return events, err
	}
	terminal, err := decoder.next(event)
	if err != nil {
		return events, err
	}
	return append(events, terminal), nil
}

// chatChunkIsQuiet reports a chunk whose choices decode to no events, such
// as vLLM's empty delta with token IDs. It may still carry usage.
func chatChunkIsQuiet(chunk chatChunkWire) bool {
	for _, choice := range chunk.Choices {
		if choice.Index != 0 || chatChoiceNeedsItem(choice) || len(choice.Delta.ToolCalls) > 0 || choice.FinishReason != nil {
			return false
		}
	}
	return true
}

// appendStreamOmission records a provider-field omission once per stream.
// A field that rides every chunk (Mistral's p, Groq's x_groq) would
// otherwise append one diagnostic per chunk: each Push starts its list
// empty, so the repeats survive into the caller's accumulation, inflating
// llm_translation_lossy_total and the structured debug events per chunk and
// spending the diagnostics budget so a distinct late loss - the usage
// omissions on the final chunk - is truncated away.
func (decoder *chatStreamDecoder) appendStreamOmission(
	diagnostics *llmprotocol.Diagnostics, field, reason string,
) {
	key := field + "\x00" + reason
	if decoder.reportedOmissions[key] {
		return
	}
	if decoder.reportedOmissions == nil {
		decoder.reportedOmissions = make(map[string]bool, 8)
	}
	decoder.reportedOmissions[key] = true
	appendProviderFieldOmission(diagnostics, decoder.policy, llmprotocol.OpenAIChatV1, field, reason)
}

// appendStreamFieldOmissions is the plural form: the same once-per-stream
// guarantee for a computed omission set, in the map's sorted order.
func (decoder *chatStreamDecoder) appendStreamFieldOmissions(
	diagnostics *llmprotocol.Diagnostics, fields map[string]bool, reason string,
) {
	names := make([]string, 0, len(fields))
	for name, present := range fields {
		if present {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	for _, name := range names {
		decoder.appendStreamOmission(diagnostics, name, reason)
	}
}

func (decoder *chatStreamDecoder) appendProviderChunkDiagnostics(
	chunk chatChunkWire,
	diagnostics llmprotocol.Diagnostics,
) llmprotocol.Diagnostics {
	if chunk.Provider != nil && !decoder.providerReported {
		appendProviderFieldOmission(&diagnostics, decoder.policy, llmprotocol.OpenAIChatV1,
			"stream.provider", "upstream provider identity is not model output")
		decoder.providerReported = true
	}
	if !decoder.nativeReasonReported {
		for _, choice := range chunk.Choices {
			if choice.NativeFinishReason != nil {
				appendProviderFieldOmission(&diagnostics, decoder.policy, llmprotocol.OpenAIChatV1,
					"stream.choices.native_finish_reason", "provider-native finish detail has no neutral representation")
				decoder.nativeReasonReported = true
				break
			}
		}
	}
	if chunk.hasTokenizedToolArguments() {
		decoder.appendStreamOmission(
			&diagnostics,
			"choices.delta.tool_calls.function.TokenizedArguments",
			"provider tokenization metadata is not model output",
		)
	}
	decoder.appendStreamFieldOmissions(&diagnostics, chunk.vllmServingMetadata(), vllmServingMetadataReason)
	if chunk.hasLegacyKVTransferMetadata() {
		decoder.appendStreamOmission(
			&diagnostics,
			"stream.kv_transfer",
			"provider KV-transfer metadata is not model output",
		)
	}
	if len(chunk.XGroq) > 0 {
		decoder.appendStreamOmission(
			&diagnostics,
			"stream.x_groq",
			"provider request metadata is not model output",
		)
	}
	if len(chunk.Timings) > 0 {
		decoder.appendStreamOmission(
			&diagnostics,
			"stream.timings",
			"provider generation timings are not model output",
		)
	}
	if len(chunk.TimeInfo) > 0 && !bytes.Equal(bytes.TrimSpace(chunk.TimeInfo), []byte("null")) {
		decoder.appendStreamOmission(
			&diagnostics,
			"stream.time_info",
			"provider serving timing metadata has no protocol-neutral representation; a same-format replay forwards it unchanged",
		)
	}
	if len(chunk.Agent) > 0 && !bytes.Equal(bytes.TrimSpace(chunk.Agent), []byte("null")) {
		decoder.appendStreamOmission(
			&diagnostics,
			"stream.agent",
			"gateway agent metadata is not model output",
		)
	}
	if chunk.P != nil {
		decoder.appendStreamOmission(
			&diagnostics,
			"stream.p",
			"provider stream metadata is not model output",
		)
	}
	if len(chunk.Moderation) > 0 && !bytes.Equal(bytes.TrimSpace(chunk.Moderation), []byte("null")) {
		decoder.appendStreamOmission(
			&diagnostics,
			"stream.moderation",
			"moderation metadata has no protocol-neutral representation",
		)
	}
	if jsonFieldPresent(chunk.Citations) {
		decoder.appendStreamOmission(
			&diagnostics,
			"stream.citations",
			"provider source citations have no protocol-neutral representation",
		)
	}
	if jsonFieldPresent(chunk.SearchResults) {
		decoder.appendStreamOmission(
			&diagnostics,
			"stream.search_results",
			"provider search results have no protocol-neutral representation",
		)
	}
	if chunk.Usage != nil {
		decoder.appendStreamFieldOmissions(
			&diagnostics, chatUsageFieldOmissions(*chunk.Usage, "stream.usage."), chatUsageOmissionReason,
		)
	}
	return diagnostics
}

// isGatewayChatKeepalive recognizes synthetic heartbeat chunks that cannot
// carry model output, so they neither establish the response ID/model identity
// nor poison a stream that later switches to its real identity. Two shapes
// qualify: the exact "chatcmpl-keepalive" chunk emitted by aggregator
// gateways, and any chunk without choices, usage, or error — an empty chunk
// holds nothing a client could consume, but aggregator gateways do emit them
// (often with their own synthetic IDs) and the strict identity pinning would
// otherwise reject the real chunks that follow. Callers scope the broad
// empty-chunk shape to before a real response starts via isExactGatewayKeepalive.
func isGatewayChatKeepalive(chunk chatChunkWire) bool {
	if chunk.Usage != nil || chunk.Error != nil {
		return false
	}
	return len(chunk.Choices) == 0 || isExactGatewayKeepalive(chunk)
}

// isExactGatewayKeepalive recognizes the exact "chatcmpl-keepalive" sentinel,
// the only keepalive shape that stays exempt once a response identity is
// pinned.
func isExactGatewayKeepalive(chunk chatChunkWire) bool {
	if len(chunk.Choices) != 1 || chunk.ID != "chatcmpl-keepalive" || chunk.Created != 0 || chunk.Model != "keepalive" {
		return false
	}
	choice := chunk.Choices[0]
	delta := choice.Delta
	return choice.Index == 0 && choice.FinishReason == nil && choice.Logprobs == nil &&
		choice.StopReason == nil && len(choice.TokenIDs) == 0 && choice.RoutedExperts == nil &&
		delta.Role == "" && delta.Content == nil && delta.Reasoning == nil &&
		delta.AlternateReasoning == nil && delta.Refusal == nil && delta.Audio == nil &&
		delta.LegacyFunctionCall == nil && len(delta.ToolCalls) == 0 && len(delta.Annotations) == 0
}

// RequireStreamableCandidates rejects a request for several choices that the
// backend would stream over Chat. The Chat stream decoder reads choice index 0
// only, so without this check the backend generates every choice and the
// client gets the decoder's error only at the backend's end of stream.
func RequireStreamableCandidates(format llmprotocol.WireFormat, request llmprotocol.Request) error {
	if format != llmprotocol.OpenAIChatV1 || !request.Stream {
		return nil
	}
	if request.CandidateCount == nil || *request.CandidateCount <= 1 {
		return nil
	}
	return errStreamMultipleChoices()
}

func errStreamMultipleChoices() error {
	return llmprotocol.NewError(
		llmprotocol.ErrorUnsupportedFeature,
		"stream_multiple_choices",
		"streaming multiple choices is unsupported",
		nil,
	)
}

func validateChatStreamChunk(chunk chatChunkWire) error {
	if err := validateChatStreamEnvelope(chunk); err != nil {
		return err
	}
	if err := validateChatChunkModality(chunk.Modality); err != nil {
		return err
	}
	if len(chunk.Choices) > 1 {
		return errStreamMultipleChoices()
	}
	for _, choice := range chunk.Choices {
		if choice.FinishReason != nil && !validChatFinishReason(*choice.FinishReason) {
			return invalidProviderResponse("invalid_chat_finish_reason", "Chat finish reason is not recognized")
		}
		if err := validateChatChunkChoiceExtensions(choice); err != nil {
			return err
		}
		if err := validateChatChunkToolIndexes(choice.Delta.ToolCalls); err != nil {
			return err
		}
	}
	return nil
}

// validateChatChunkToolIndexes lets entries that share an index continue one
// call, in order, as clients join them: vLLM's last chunk can carry a call's
// latest fragment and its tool parser's flush of the rest as two entries. Two
// entries with one index that name different calls fail.
func validateChatChunkToolIndexes(calls []chatChunkToolCallWire) error {
	type identity struct{ id, name string }
	seen := make(map[int]identity, len(calls))
	for _, call := range calls {
		if call.Index < 0 {
			return invalidProviderResponse("invalid_stream_tool_index", "Chat stream tool index must be non-negative")
		}
		current := identity{id: call.ID, name: call.Function.Name}
		if call.Custom != nil {
			current.name = call.Custom.Name
		}
		earlier, repeated := seen[call.Index]
		if repeated && (conflictingIdentity(earlier.id, current.id) || conflictingIdentity(earlier.name, current.name)) {
			return invalidProviderResponse("duplicate_stream_tool_index", "Chat stream tool entries with one index name different calls")
		}
		seen[call.Index] = identity{id: cmp.Or(earlier.id, current.id), name: cmp.Or(earlier.name, current.name)}
	}
	return nil
}

// Go decodes JSON null into a string's zero value. Record the placeholder per
// call, but allow subsequent argument text before deciding at completion.
func (decoder *chatStreamDecoder) observeNullChatStreamArguments(data []byte, calls []chatChunkToolCallWire) error {
	var chunk struct {
		Choices []struct {
			Delta struct {
				ToolCalls []struct {
					Function struct {
						Arguments json.RawMessage `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"delta"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(data, &chunk); err != nil {
		return err // the provider wire parser has already validated this JSON
	}
	if len(chunk.Choices) != 1 || len(chunk.Choices[0].Delta.ToolCalls) != len(calls) {
		return nil
	}
	// The raw chunk only tells which arguments are null. The call they belong
	// to is the decoded one, whose index the decoder has already completed for
	// providers that leave it out.
	for position, raw := range chunk.Choices[0].Delta.ToolCalls {
		if bytes.Equal(bytes.TrimSpace(raw.Function.Arguments), []byte("null")) {
			if decoder.nullToolArguments == nil {
				decoder.nullToolArguments = make(map[int]bool)
			}
			decoder.nullToolArguments[calls[position].Index+1] = true
		}
	}
	return nil
}

func conflictingIdentity(earlier, current string) bool {
	return earlier != "" && current != "" && earlier != current
}

func validateChatStreamEnvelope(chunk chatChunkWire) error {
	if chunk.Object != "" && chunk.Object != "chat.completion.chunk" {
		return invalidProviderResponse("invalid_chat_stream_object", "Chat stream object must be chat.completion.chunk")
	}
	if chunk.Error != nil {
		return validateTransportErrorDetails(chunk.Error.Type, chunk.Error.Message)
	}
	return validateChatExecutionMetadata(chunk.SystemFingerprint)
}

func chatStreamFailureEvent(wire *chatErrorWire) llmprotocol.Event {
	return llmprotocol.Event{
		Type: llmprotocol.EventResponseFailed,
		Error: &llmprotocol.ProtocolError{
			Category: decodeProviderErrorCategory(wire.Type, string(wire.Code)),
			Code:     string(wire.Code), Message: wire.Message, Parameter: wire.Param,
			ProviderFramed: true,
		},
		StopReason: llmprotocol.StopError,
		Failure:    llmprotocol.FailureTransport,
	}
}

func (decoder *chatStreamDecoder) decodeChunkEvents(chunk chatChunkWire) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	events := make([]llmprotocol.Event, 0, 8)
	if !decoder.started {
		start := llmprotocol.Event{Type: llmprotocol.EventResponseStarted, ResponseID: chunk.ID, Model: chunk.Model}
		if chunk.Created > 0 {
			start.CreatedAt = time.Unix(chunk.Created, 0).UTC()
		}
		event, nextErr := decoder.next(start)
		if nextErr != nil {
			return nil, nil, nextErr
		}
		events = append(events, event)
	}
	for _, choice := range chunk.Choices {
		choiceEvents, choiceErr := decoder.decodeChoice(choice)
		if choiceErr != nil {
			return nil, nil, choiceErr
		}
		events = append(events, choiceEvents...)
	}
	if chunk.Usage != nil {
		usage, usageErr := decodeChatUsage(*chunk.Usage)
		if usageErr != nil {
			return nil, nil, usageErr
		}
		event, nextErr := decoder.next(llmprotocol.Event{Type: llmprotocol.EventUsageUpdated, Usage: &usage})
		if nextErr != nil {
			return nil, nil, nextErr
		}
		events = append(events, event)
	}
	return events, nil, nil
}

func (decoder *chatStreamDecoder) decodeChoice(choice chatChunkChoiceWire) ([]llmprotocol.Event, error) {
	if choice.Index != 0 {
		return nil, errStreamMultipleChoices()
	}
	if decoder.deferredToolCompletion && (chatChoiceNeedsItem(choice) || len(choice.Delta.ToolCalls) > 0) {
		return nil, invalidProviderResponse("invalid_item_lifecycle", "Chat stream emitted output after its finish reason")
	}
	events, err := decoder.decodeChoiceTextEvents(choice)
	if err != nil {
		return nil, err
	}
	toolEvents, err := decoder.decodeToolCalls(choice.Delta.ToolCalls)
	if err != nil {
		return nil, err
	}
	events = append(events, toolEvents...)
	completed, err := decoder.completeChoice(choice.FinishReason, choice.StopReason)
	return append(events, completed...), err
}

func (decoder *chatStreamDecoder) decodeChoiceTextEvents(choice chatChunkChoiceWire) ([]llmprotocol.Event, error) {
	events := make([]llmprotocol.Event, 0, 5)
	if chatChoiceNeedsItem(choice) && !decoder.items[choice.Index] {
		event, err := decoder.next(llmprotocol.Event{Type: llmprotocol.EventOutputItemStarted, ItemIndex: choice.Index, Role: llmprotocol.RoleAssistant})
		if err != nil {
			return nil, err
		}
		events = append(events, event)
	}
	for _, create := range decoder.chatChoiceEventFactories(choice) {
		event, err := create()
		if err != nil {
			return nil, err
		}
		if event != nil {
			events = append(events, event...)
		}
	}
	return events, nil
}

func chatChoiceNeedsItem(choice chatChunkChoiceWire) bool {
	return chatDeltaHasText(choice) || len(choice.Delta.Annotations) > 0 ||
		chatDeltaReasoning(choice) != nil || len(choice.Delta.ReasoningDetails) > 0 || choice.Delta.Refusal != nil
}

func chatDeltaReasoning(choice chatChunkChoiceWire) *string {
	if choice.Delta.Reasoning != nil {
		return choice.Delta.Reasoning
	}
	return choice.Delta.AlternateReasoning
}

// Ollama sends "content":"" beside reasoning and tool call deltas. An empty
// string carries no output, so it must not open or resume a text part.
func chatDeltaHasText(choice chatChunkChoiceWire) bool {
	text, ok := chatDeltaText(choice)
	return ok && text != ""
}

func chatDeltaText(choice chatChunkChoiceWire) (string, bool) {
	if len(choice.Delta.Content) == 0 {
		return "", false
	}
	var text string
	if json.Unmarshal(choice.Delta.Content, &text) != nil {
		return "", false
	}
	return text, true
}

// normalizeChatStreamChoices validates every choice's delta.content and
// projects Mistral's structured thinking/text arrays onto canonical string
// content and reasoning_content so downstream stream state stays uniform.
func normalizeChatStreamChoices(choices []chatChunkChoiceWire, policy llmprotocol.Policy) error {
	for index := range choices {
		trimmed := bytes.TrimSpace(choices[index].Delta.Content)
		if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
			choices[index].Delta.Content = nil
			continue
		}
		var text string
		if json.Unmarshal(trimmed, &text) == nil {
			continue
		}
		if !hasJSONArrayEnvelope(trimmed) {
			return invalidProviderResponse("invalid_response_content", invalidChatResponseContentMessage)
		}
		parts, err := decodeChatMistralContentParts(trimmed, policy, false)
		if err != nil {
			return err
		}
		choices[index].Delta.Content = nil
		if parts.hasText && parts.answerText != "" {
			encoded, marshalErr := json.Marshal(parts.answerText)
			if marshalErr != nil {
				return marshalErr
			}
			choices[index].Delta.Content = encoded
		}
		if parts.thinkingText != "" {
			reasoning := parts.thinkingText
			if choices[index].Delta.Reasoning == nil {
				choices[index].Delta.Reasoning = &reasoning
			} else {
				*choices[index].Delta.Reasoning += reasoning
			}
		}
	}
	return nil
}

type chatEventFactory func() ([]llmprotocol.Event, error)

func (decoder *chatStreamDecoder) chatChoiceEventFactories(choice chatChunkChoiceWire) []chatEventFactory {
	reasoning := func() ([]llmprotocol.Event, error) { return decoder.decodeReasoningDelta(choice) }
	content := func() ([]llmprotocol.Event, error) { return decoder.decodeContentDelta(choice) }
	annotations := func() ([]llmprotocol.Event, error) { return decoder.decodeAnnotations(choice) }
	refusal := func() ([]llmprotocol.Event, error) { return decoder.decodeRefusalDelta(choice) }
	// vLLM can end the reasoning and start the answer in one delta, and a short
	// think block can fit whole in the choice's first delta with text. So the
	// reasoning goes first while it is in progress (the choice's last text was
	// reasoning) or the delta starts the text, unless it is a held opening whose
	// next delta had reasoning and no answer text. Otherwise the content goes
	// first.
	_, textStarted := decoder.contentIndexes[chatContentKey{item: choice.Index, kind: llmprotocol.ContentText}]
	if !decoder.answerFirst && (decoder.lastWasReasoning || !textStarted && chatDeltaHasText(choice)) {
		return []chatEventFactory{reasoning, content, annotations, refusal}
	}
	return []chatEventFactory{content, annotations, reasoning, refusal}
}

func (decoder *chatStreamDecoder) decodeContentDelta(choice chatChunkChoiceWire) ([]llmprotocol.Event, error) {
	text, ok := chatDeltaText(choice)
	if !ok || text == "" {
		return nil, nil
	}
	decoder.lastWasReasoning = false
	content := llmprotocol.Content{Kind: llmprotocol.ContentText, Text: text}
	event, err := decoder.next(llmprotocol.Event{
		Type: llmprotocol.EventOutputTextDelta, ItemIndex: choice.Index,
		ContentIndex: decoder.chatContentIndex(choice.Index, llmprotocol.ContentText),
		Delta:        text, Content: &content,
	})
	return []llmprotocol.Event{event}, err
}

// OpenRouter sends the plain reasoning text beside the typed blocks in each
// delta. Both are kept, as in a buffered reply: clients render the text, and
// the provider needs the blocks back.
func (decoder *chatStreamDecoder) decodeReasoningDelta(choice chatChunkChoiceWire) ([]llmprotocol.Event, error) {
	events, err := decoder.decodeReasoningDetails(choice)
	if err != nil {
		return nil, err
	}
	reasoning := chatDeltaReasoning(choice)
	if reasoning == nil {
		return events, nil
	}
	decoder.lastWasReasoning = true
	content := llmprotocol.Content{
		Kind: llmprotocol.ContentReasoning, Text: *reasoning, Reasoning: llmprotocol.ReasoningScopeText,
	}
	event, err := decoder.next(llmprotocol.Event{
		Type: llmprotocol.EventReasoningDelta, ItemIndex: choice.Index,
		ContentIndex: decoder.chatContentIndex(choice.Index, llmprotocol.ContentReasoning),
		Delta:        *reasoning, Content: &content,
	})
	return append(events, event), err
}

func (decoder *chatStreamDecoder) decodeRefusalDelta(choice chatChunkChoiceWire) ([]llmprotocol.Event, error) {
	if choice.Delta.Refusal == nil {
		return nil, nil
	}
	content := llmprotocol.Content{Kind: llmprotocol.ContentRefusal, Text: *choice.Delta.Refusal}
	event, err := decoder.next(llmprotocol.Event{
		Type: llmprotocol.EventOutputTextDelta, ItemIndex: choice.Index,
		ContentIndex: decoder.chatContentIndex(choice.Index, llmprotocol.ContentRefusal),
		Delta:        *choice.Delta.Refusal, Content: &content,
	})
	return []llmprotocol.Event{event}, err
}

func (decoder *chatStreamDecoder) decodeAnnotations(choice chatChunkChoiceWire) ([]llmprotocol.Event, error) {
	if len(choice.Delta.Annotations) == 0 {
		return nil, nil
	}
	citations, err := decodeChatAnnotations(choice.Delta.Annotations)
	if err != nil {
		return nil, err
	}
	content := llmprotocol.Content{Kind: llmprotocol.ContentText, Citations: citations}
	event, err := decoder.next(llmprotocol.Event{
		Type: llmprotocol.EventOutputTextDelta, ItemIndex: choice.Index,
		ContentIndex: decoder.chatContentIndex(choice.Index, llmprotocol.ContentText), Content: &content,
	})
	return []llmprotocol.Event{event}, err
}

func (decoder *chatStreamDecoder) chatContentIndex(itemIndex int, kind llmprotocol.ContentKind) int {
	lookup := chatContentKey{item: itemIndex, kind: kind}
	if index, found := decoder.contentIndexes[lookup]; found {
		return index
	}
	index := decoder.nextContentIndexes[itemIndex]
	decoder.nextContentIndexes[itemIndex] = index + 1
	decoder.contentIndexes[lookup] = index
	return index
}

func (decoder *chatStreamDecoder) decodeToolCalls(calls []chatChunkToolCallWire) ([]llmprotocol.Event, error) {
	events := make([]llmprotocol.Event, 0, len(calls)*2)
	for _, call := range calls {
		delta, deltaErr := decodeChatToolCallDelta(call)
		if deltaErr != nil {
			return nil, deltaErr
		}
		itemIndex := call.Index + 1
		if err := decoder.observeToolKind(itemIndex, call, delta.Kind); err != nil {
			return nil, err
		}
		if !decoder.items[itemIndex] {
			started, err := decoder.next(llmprotocol.Event{Type: llmprotocol.EventOutputItemStarted, ItemIndex: itemIndex, Role: llmprotocol.RoleAssistant, ToolCall: &llmprotocol.ToolCall{Kind: delta.Kind, KindKnown: delta.KindKnown, ID: delta.ID, Name: delta.Name}})
			if err != nil {
				return nil, err
			}
			events = append(events, started)
		}
		event, err := decoder.next(llmprotocol.Event{Type: llmprotocol.EventToolCallDelta, ItemIndex: itemIndex, ToolCall: &delta})
		if err != nil {
			return nil, err
		}
		events = append(events, event)
	}
	return events, nil
}

// An explicit and an omitted function type both decode to the empty kind, so
// only a delta with a type or a function or custom payload declares its kind.
func (decoder *chatStreamDecoder) observeToolKind(itemIndex int, call chatChunkToolCallWire, kind llmprotocol.ToolKind) error {
	if call.Type == "" && call.Custom == nil && call.Function == (chatFunctionCallWire{}) {
		return nil
	}
	if declared, found := decoder.toolKinds[itemIndex]; found && declared != kind {
		return invalidProviderResponse("stream_tool_identity_mismatch", "Chat stream changed a tool call kind")
	}
	decoder.toolKinds[itemIndex] = kind
	return nil
}

func (decoder *chatStreamDecoder) completeChoice(reason *string, detail *chatStopReasonWire) ([]llmprotocol.Event, error) {
	if reason == nil {
		return nil, nil
	}
	stop, matched := decodeChatStopWithMatch(*reason, detail, decoder.policy)
	if len(decoder.items) == 0 {
		decoder.stop, decoder.sourceStop, decoder.stopSequence = stop, *reason, matched
		if stop == llmprotocol.StopToolCall {
			return nil, invalidProviderResponse("stream_tool_output_missing", "Chat stream ended with tool_calls but emitted no tool call")
		}
		started, err := decoder.next(llmprotocol.Event{
			Type: llmprotocol.EventOutputItemStarted, ItemIndex: 0,
			Role: llmprotocol.RoleAssistant, Content: &llmprotocol.Content{Kind: llmprotocol.ContentText},
		})
		if err != nil {
			return nil, err
		}
		completed, err := decoder.next(llmprotocol.Event{
			Type: llmprotocol.EventOutputItemCompleted, ItemIndex: 0, StopReason: decoder.stop,
			Content: &llmprotocol.Content{Kind: llmprotocol.ContentText},
		})
		return []llmprotocol.Event{started, completed}, err
	}
	active := make([]int, 0, len(decoder.items))
	for itemIndex := range decoder.items {
		if !decoder.completedItems[itemIndex] {
			active = append(active, itemIndex)
		}
	}
	// OpenRouter repeats the finish reason in its content-free final usage
	// chunk. Accept the repeat without emitting a second completion, but keep
	// rejecting a changed terminal reason.
	if len(active) == 0 {
		if decoder.stop == llmprotocol.StopSequence && detail == nil && *reason == "stop" {
			// A repeat may omit stop_reason or send null; one that names it must agree.
			return nil, nil
		}
		if decoder.finishReasonChanged(stop, *reason, matched) {
			return nil, invalidProviderResponse("stream_finish_reason_changed", "Chat stream changed its finish reason")
		}
		return nil, nil
	}
	if decoder.deferredToolCompletion && decoder.finishReasonChanged(stop, *reason, matched) {
		return nil, invalidProviderResponse("stream_finish_reason_changed", "Chat stream changed its finish reason")
	}
	decoder.stop, decoder.sourceStop, decoder.stopSequence = stop, *reason, matched
	if decoder.context.Target == llmprotocol.OpenAIResponsesV1 && stop == llmprotocol.StopToolCall && decoder.policy.RequestOutputLimit > 0 {
		for _, index := range active {
			if decoder.itemKinds[index] == llmprotocol.ContentToolCall && decoder.toolCalls[index].Kind == "" &&
				len(bytes.TrimSpace(decoder.toolArguments[index])) == 0 {
				// Usage can arrive after finish_reason; wait before deciding that
				// omitted arguments belong to a normally finished call.
				decoder.deferredToolCompletion = true
				return nil, nil
			}
		}
	}
	return decoder.completeActiveChatItems()
}

func (decoder *chatStreamDecoder) finishReasonChanged(stop llmprotocol.StopReason, source, matched string) bool {
	if decoder.stop != stop || decoder.stopSequence != matched {
		return true
	}
	return (isProviderChatFinishReason(decoder.sourceStop) || isProviderChatFinishReason(source)) && decoder.sourceStop != source
}

func (decoder *chatStreamDecoder) completeActiveChatItems() ([]llmprotocol.Event, error) {
	active := make([]int, 0, len(decoder.items))
	for index := range decoder.items {
		if !decoder.completedItems[index] {
			active = append(active, index)
		}
	}
	sort.Ints(active)
	events := make([]llmprotocol.Event, 0, len(active))
	for _, itemIndex := range active {
		if decoder.nullToolArguments[itemIndex] && len(bytes.TrimSpace(decoder.toolArguments[itemIndex])) == 0 &&
			(decoder.stop == llmprotocol.StopToolCall || decoder.stop == llmprotocol.StopEndTurn || decoder.stop == llmprotocol.StopSequence) {
			// A finished null placeholder is still not an object. Name it by
			// length and shape, the same evidence other non-object rejections keep.
			return nil, nonObjectToolArgumentsErrorWithShape(decoder.toolArguments[itemIndex])
		}
		event, err := decoder.next(llmprotocol.Event{Type: llmprotocol.EventOutputItemCompleted, ItemIndex: itemIndex, StopReason: decoder.stop})
		if err != nil {
			return nil, err
		}
		events = append(events, event)
	}
	return events, nil
}

func (decoder *chatStreamDecoder) Finalize(reason error) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	// Bytes after the last complete frame mean the stream was cut mid-frame.
	cutFrame := len(bytes.TrimSpace(decoder.framer.buffer)) > 0
	events, diagnostics, frameErr := finalizeDecoderFrames(decoder.framer.Finalize, decoder.pushFrame, decoder.policy.Limits.Diagnostics)
	held, heldErr := decoder.releaseHeld(nil)
	events = append(events, held...)
	// An error in the held choice came before any frame error.
	if heldErr != nil {
		return events, diagnostics, heldErr
	}
	if frameErr != nil {
		return events, diagnostics, frameErr
	}
	if decoder.deferredToolCompletion && !decoder.terminal {
		// A finish reason without the terminal sentinel is not confirmation
		// that the response completed; do not repair a held empty call.
		failure := streamFinalizationError(reason, "upstream stream ended before completion")
		failed, err := decoder.next(llmprotocol.Event{Type: llmprotocol.EventResponseFailed, Error: failure, StopReason: llmprotocol.StopError})
		return append(events, failed), diagnostics, err
	}
	if reason == nil && !cutFrame && decoder.finishedWithoutSentinel() {
		// Some OpenAI-compatible upstreams close the stream cleanly after the
		// finish reason without sending [DONE]. The finish reason already ended
		// every item, so a clean EOF on a frame boundary completes the response
		// as [DONE] would. A transport error or a cut frame still fails it below.
		completed, err := decoder.completeResponse()
		return append(events, completed...), diagnostics, err
	}
	terminalEvents, finalizeDiagnostics, err := decoder.finalize(reason)
	events = append(events, terminalEvents...)
	diagnostics = appendDiagnostics(diagnostics, finalizeDiagnostics, decoder.policy.Limits.Diagnostics)
	return events, diagnostics, err
}

func (decoder *chatStreamDecoder) completeResponse() ([]llmprotocol.Event, error) {
	return decoder.nextAfterHeld(llmprotocol.Event{
		Type: llmprotocol.EventResponseCompleted, StopReason: decoder.stop,
		SourceStopReason: decoder.sourceStop, MatchedStopSequence: decoder.stopSequence,
		Usage: &decoder.usage,
	})
}

// finishedWithoutSentinel reports a stream that received a finish reason
// which completed every output item but has not seen [DONE].
func (decoder *chatStreamDecoder) finishedWithoutSentinel() bool {
	if decoder.terminal || decoder.sourceStop == "" || len(decoder.items) == 0 {
		return false
	}
	for index := range decoder.items {
		if !decoder.completedItems[index] {
			return false
		}
	}
	return true
}

func (encoder *chatStreamEncoder) Push(event llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	if event.Content != nil {
		if err := requireReasoningRepresentation(llmprotocol.OpenAIChatV1, []llmprotocol.Content{*event.Content}); err != nil {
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
	if directChatStreamEvent(event.Type) {
		return encoder.encodeDirectEvent(event)
	}
	if event.Type == llmprotocol.EventOutputItemCompleted {
		return encoder.encodeUnsentToolArguments(event)
	}
	chunk := chatChunkWire{ID: event.ResponseID, Object: "chat.completion.chunk", Model: event.Model}
	choice := chatChunkChoiceWire{Index: 0}
	diagnostics, emitChunk, err := encoder.applyChunkEvent(event, &chunk, &choice)
	if err != nil || !emitChunk {
		return nil, diagnostics, err
	}
	if event.Type != llmprotocol.EventUsageUpdated {
		chunk.Choices = []chatChunkChoiceWire{choice}
	}
	frame, err := encodeChatStreamFrame(encoder.context, chunk)
	return [][]byte{frame}, diagnostics, err
}

func directChatStreamEvent(eventType llmprotocol.EventType) bool {
	return eventType == llmprotocol.EventResponseCompleted ||
		eventType == llmprotocol.EventResponseFailed || eventType == llmprotocol.EventProviderOpaque
}

func (encoder *chatStreamEncoder) applyChunkEvent(
	event llmprotocol.Event,
	chunk *chatChunkWire,
	choice *chatChunkChoiceWire,
) (llmprotocol.Diagnostics, bool, error) {
	switch event.Type {
	case llmprotocol.EventResponseStarted:
		encoder.startChatItem(choice)
	case llmprotocol.EventOutputItemStarted:
		encoder.reserveToolCall(event)
		return nil, encoder.startChatItem(choice), nil
	case llmprotocol.EventOutputTextDelta:
		applyChatTextDelta(event, choice)
	case llmprotocol.EventReasoningDelta:
		return encoder.applyChatReasoningDelta(event, choice)
	case llmprotocol.EventToolCallDelta:
		if err := encoder.applyToolCallDelta(event, choice); err != nil {
			return nil, false, err
		}
	case llmprotocol.EventUsageUpdated:
		if event.Usage == nil {
			return nil, false, llmprotocol.NewError(llmprotocol.ErrorInternal, "usage_event_invalid", "usage event is invalid", nil)
		}
		// Usage evidence is accumulated by streamState and rendered exactly once
		// from the terminal event when the public client requested it.
		return nil, false, nil
	default:
		return nil, false, nil
	}
	return nil, true, nil
}

func (encoder *chatStreamEncoder) startChatItem(choice *chatChunkChoiceWire) bool {
	if encoder.itemStarted {
		return false
	}
	choice.Delta.Role = "assistant"
	encoder.itemStarted = true
	return true
}

func applyChatTextDelta(event llmprotocol.Event, choice *chatChunkChoiceWire) {
	if event.Content != nil && event.Content.Kind == llmprotocol.ContentRefusal {
		choice.Delta.Refusal = &event.Delta
	} else {
		choice.Delta.Content, _ = json.Marshal(event.Delta)
	}
	if event.Content != nil && len(event.Content.Citations) > 0 {
		choice.Delta.Annotations = encodeChatAnnotations(event.Content.Citations)
	}
}

func (encoder *chatStreamEncoder) applyChatReasoningDelta(
	event llmprotocol.Event,
	choice *chatChunkChoiceWire,
) (llmprotocol.Diagnostics, bool, error) {
	if event.Content != nil && event.Content.ReasoningDetail != nil {
		choice.Delta.ReasoningDetails = []chatReasoningDetailWire{encodeChatReasoningDetail(*event.Content.ReasoningDetail)}
		return nil, true, nil
	}
	diagnostics, err := encoder.reasoningDiagnostics(event)
	if err != nil {
		return diagnostics, false, err
	}
	choice.Delta.Reasoning = &event.Delta
	return diagnostics, true, nil
}

func (encoder *chatStreamEncoder) reasoningDiagnostics(event llmprotocol.Event) (llmprotocol.Diagnostics, error) {
	if event.Content == nil || event.Content.Signature == "" {
		return nil, nil
	}
	var diagnostics llmprotocol.Diagnostics
	err := appendLossy(
		&diagnostics, encoder.policy, encoder.context.Source, encoder.context.Target,
		"reasoning.signature", "Chat Completions cannot represent a signed reasoning delta",
	)
	return diagnostics, err
}

func (encoder *chatStreamEncoder) applyToolCallDelta(event llmprotocol.Event, choice *chatChunkChoiceWire) error {
	if event.ToolCall == nil {
		return llmprotocol.NewError(llmprotocol.ErrorInternal, "tool_event_invalid", "tool event is invalid", nil)
	}
	state := encoder.toolCall(event.ToolCall.ID)
	call := encodeChatToolCall(*event.ToolCall)
	delta := chatChunkToolCallWire{Index: state.index, Function: call.Function, Custom: call.Custom}
	if !state.announced {
		delta.ID, delta.Type = call.ID, call.Type
	}
	if state.named {
		delta.Function.Name = ""
		if delta.Custom != nil {
			delta.Custom.Name = ""
		}
	}
	state.announced = true
	state.named = state.named || event.ToolCall.Name != ""
	state.hasArguments = state.hasArguments || event.ToolCall.Arguments != ""
	choice.Delta.ToolCalls = []chatChunkToolCallWire{delta}
	return nil
}

// toolCall returns the client's view of a call, giving a new call the next
// Chat index.
func (encoder *chatStreamEncoder) toolCall(id string) *chatStreamToolCall {
	call, found := encoder.toolCalls[id]
	if !found {
		call = &chatStreamToolCall{index: len(encoder.toolCalls)}
		encoder.toolCalls[id] = call
	}
	return call
}

// reserveToolCall gives a call its Chat index when it starts, so the indexes
// follow the backend's output order even when calls finish out of order.
func (encoder *chatStreamEncoder) reserveToolCall(event llmprotocol.Event) {
	if event.ToolCall != nil && event.ToolCall.ID != "" {
		encoder.toolCall(event.ToolCall.ID)
	}
}

// encodeUnsentToolArguments sends a completed call when no delta carried its
// arguments: Messages and Responses backends can stream a call without any,
// and Chat carries a call only in deltas.
func (encoder *chatStreamEncoder) encodeUnsentToolArguments(event llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	call := event.ToolCall
	if call == nil {
		return nil, nil, nil
	}
	if state := encoder.toolCalls[call.ID]; state != nil && state.announced && (state.hasArguments || call.Arguments == "") {
		return nil, nil, nil
	}
	choice := chatChunkChoiceWire{Index: 0}
	if err := encoder.applyToolCallDelta(event, &choice); err != nil {
		return nil, nil, err
	}
	chunk := chatChunkWire{ID: event.ResponseID, Object: "chat.completion.chunk", Model: event.Model, Choices: []chatChunkChoiceWire{choice}}
	frame, err := encodeChatStreamFrame(encoder.context, chunk)
	return [][]byte{frame}, nil, err
}

func (encoder *chatStreamEncoder) encodeDirectEvent(event llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	switch event.Type {
	case llmprotocol.EventResponseCompleted:
		return encoder.encodeCompletion(event)
	case llmprotocol.EventResponseFailed:
		encoder.terminal = true
		if event.Error == nil {
			return nil, nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "error_event_invalid", "error event is invalid", nil)
		}
		var diagnostics llmprotocol.Diagnostics
		if event.Usage != nil && event.Usage.State == llmprotocol.UsageAvailable {
			appendAccountingOmission(&diagnostics, encoder.policy, encoder.context.Source, encoder.context.Target, "usage", "Chat Completions error events cannot carry token usage")
		}
		frame, err := encodeSSE("", openAITransportErrorEnvelope(event.Error))
		return [][]byte{frame}, diagnostics, err
	case llmprotocol.EventProviderOpaque:
		return encoder.encodeProviderOpaqueEvent(event)
	default:
		return nil, nil, nil
	}
}

func (encoder *chatStreamEncoder) encodeProviderOpaqueEvent(event llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	if event.DynamoRequestID {
		if encoder.context.Source != llmprotocol.OpenAIChatV1 || encoder.context.Target != llmprotocol.OpenAIChatV1 {
			return nil, nil, llmprotocol.NewError(
				llmprotocol.ErrorUnsupportedFeature, "unsupported_dynamo_request_id_translation",
				"Dynamo request_id SSE events cannot be translated across wire formats", nil,
			)
		}
		if len(event.Opaque) == 0 {
			return nil, nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "invalid_dynamo_request_id_event", "Dynamo request_id SSE event has no source frame", nil)
		}
		return [][]byte{append([]byte(nil), event.Opaque...)}, nil, nil
	}
	if event.DynamoNVExt != nil {
		return encoder.encodeDynamoProviderEvent(event)
	}
	if encoder.policy.UnknownFields != llmprotocol.UnknownPreserveSameFormat || encoder.context.Source != encoder.context.Target {
		return nil, nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "opaque_event", "opaque provider event cannot cross formats", nil)
	}
	return [][]byte{append([]byte(nil), event.Opaque...)}, nil, nil
}

func (encoder *chatStreamEncoder) encodeDynamoProviderEvent(event llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	if encoder.context.Source != llmprotocol.OpenAIChatV1 || encoder.context.Target != llmprotocol.OpenAIChatV1 {
		return nil, nil, llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature, "unsupported_dynamo_nvext_translation",
			"Dynamo nvext stream chunks cannot be translated across wire formats", nil,
		)
	}
	if len(event.Opaque) != 0 {
		return nil, nil, llmprotocol.NewError(llmprotocol.ErrorInternal, "invalid_dynamo_nvext_event", "Dynamo nvext stream event mixes structured and opaque data", nil)
	}
	raw, err := encodeDynamoResponseNVExt(event.DynamoNVExt, encoder.policy)
	if err != nil {
		return nil, nil, err
	}
	frame, err := encodeChatStreamFrame(encoder.context, chatChunkWire{
		ID: event.ResponseID, Object: "chat.completion.chunk", Model: event.Model,
		NVExt: raw,
		Choices: []chatChunkChoiceWire{{
			Index: 0,
			Delta: chatChunkDeltaWire{},
		}},
	})
	return [][]byte{frame}, nil, err
}

func (encoder *chatStreamEncoder) encodeCompletion(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	encoder.terminal = true
	var diagnostics llmprotocol.Diagnostics
	reason, err := resolveChatFinishReason(&diagnostics, event.StopReason, event.SourceStopReason, encoder.context.Source, encoder.policy)
	if err != nil {
		return nil, diagnostics, err
	}
	finishFrame, err := encodeChatStreamFrame(encoder.context, chatChunkWire{
		ID: event.ResponseID, Object: "chat.completion.chunk", Model: event.Model,
		Choices: []chatChunkChoiceWire{{Index: 0, Delta: chatChunkDeltaWire{}, FinishReason: &reason}},
	})
	if err != nil {
		return nil, nil, err
	}
	if streamUsageRequested(encoder.context) && event.Usage != nil && event.Usage.State == llmprotocol.UsageAvailable {
		usageFrame, err := encodeChatUsageFrame(encoder.context, chatChunkWire{
			ID: event.ResponseID, Object: "chat.completion.chunk", Model: event.Model,
			Usage: encodeChatUsage(*event.Usage),
		})
		if err != nil {
			return nil, nil, err
		}
		return [][]byte{finishFrame, usageFrame, []byte("data: [DONE]\n\n")}, diagnostics, nil
	}
	return [][]byte{finishFrame, []byte("data: [DONE]\n\n")}, diagnostics, nil
}

func encodeChatStreamFrame(context llmprotocol.StreamContext, chunk chatChunkWire) ([]byte, error) {
	obfuscation, err := newStreamObfuscation(context)
	if err != nil {
		return nil, err
	}
	chunk.Obfuscation = obfuscation
	if streamUsageRequested(context) {
		return encodeSSE("", chatNullUsageChunkWire{chatChunkWire: chunk})
	}
	return encodeSSE("", chunk)
}

func encodeChatUsageFrame(context llmprotocol.StreamContext, chunk chatChunkWire) ([]byte, error) {
	obfuscation, err := newStreamObfuscation(context)
	if err != nil {
		return nil, err
	}
	chunk.Obfuscation = obfuscation
	return encodeSSE("", chatUsageChunkWire{chatChunkWire: chunk, Choices: []chatChunkChoiceWire{}})
}

func (encoder *chatStreamEncoder) Finalize(reason error) ([][]byte, llmprotocol.Diagnostics, error) {
	if encoder.terminal {
		return nil, nil, nil
	}
	encoder.terminal = true
	if reason != nil {
		body := OpenAIChatCodec{}.EncodeTransportError(llmprotocol.TransportError{
			Error: streamFinalizationError(reason, "stream ended before completion"),
		})
		return [][]byte{append([]byte("data: "), append(body, []byte("\n\n")...)...)}, nil, nil
	}
	return [][]byte{[]byte("data: [DONE]\n\n")}, nil, nil
}
