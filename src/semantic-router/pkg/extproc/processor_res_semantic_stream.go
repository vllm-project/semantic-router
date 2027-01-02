package extproc

import (
	"bytes"
	"cmp"
	"compress/gzip"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"sort"
	"strings"
	"time"
	"unicode/utf8"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/inflight"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/latency"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/principal"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// semanticResponseStreamState is request-scoped reconstruction state for
// telemetry, replay, memory, and cache policy. It consumes neutral events from
// the same codec contract as buffered responses and never inspects client SSE JSON.
type semanticResponseStreamState struct {
	responseID string
	model      string
	// reported is what the provider's stream said about who answered it.
	reported llmprotocol.ReportedIdentity
	// sawContent marks the first model content, including a choice held by
	// the decoder for ordering. It ignores keepalive and metadata frames.
	sawContent bool
	// sawAnswer marks the first content that answers: text, a refusal, a tool
	// call or an image. Reasoning is content but no answer.
	sawAnswer  bool
	createdAt  time.Time
	stop       llmprotocol.StopReason
	sourceStop string
	stopSeq    string
	usage      llmprotocol.Usage
	items      map[int]*semanticStreamItem
	order      []int
	terminal   bool
	failed     *llmprotocol.ProtocolError
	// decoded reports that the stream decoder read at least one event.
	decoded bool
}

type semanticStreamItem struct {
	id   string
	role llmprotocol.Role
	// phase is a message item's label, from its start.
	phase llmprotocol.MessagePhase
	// textParts are the item's text parts by content index.
	textParts      map[int]*semanticTextPart
	hasText        bool
	refusal        string
	reasoning      string
	reasoningSig   string
	reasoningScope llmprotocol.ReasoningScope
	// thinks marks an item of reasoning, which can end with nothing that the
	// client gets: a GPT's without a summary, whose encrypted part has no place in
	// the client's API.
	thinks           bool
	toolCall         *llmprotocol.ToolCall
	image            *llmprotocol.GeneratedImage
	completed        bool
	reasoningDetails map[int]llmprotocol.ReasoningDetail
	// serverTool is the call or result of a tool the provider ran, as written
	// and in the wire format it names. citations are those an Anthropic server
	// tool left on this item's text.
	serverTool *llmprotocol.Content
	citations  json.RawMessage
}

// semanticTextPart is one text part of an item: its text so far and its typed
// citations, whose offsets count code points from the start of the part.
type semanticTextPart struct {
	text      string
	citations []llmprotocol.Citation
}

func (item *semanticStreamItem) appendText(index int, text string, citations []llmprotocol.Citation) {
	part := item.textParts[index]
	if part == nil {
		if item.textParts == nil {
			item.textParts = make(map[int]*semanticTextPart)
		}
		part = &semanticTextPart{}
		item.textParts[index] = part
	}
	part.text += text
	part.citations = append(part.citations, citations...)
}

// joinText joins the item's text parts in the order of their indexes, however
// their events were mixed. Citations move with their part, as
// joinChatResponseText moves a buffered answer's. A citation outside its own
// part is the error it is in a buffered answer, since the joined text could
// hide it; the text is whole all the same.
func (item *semanticStreamItem) joinText() (string, []llmprotocol.Citation, error) {
	indices := make([]int, 0, len(item.textParts))
	for index := range item.textParts {
		indices = append(indices, index)
	}
	sort.Ints(indices)
	var text strings.Builder
	var length int64
	var citations []llmprotocol.Citation
	var invalid error
	for _, index := range indices {
		part := item.textParts[index]
		runes := int64(utf8.RuneCountInString(part.text))
		if err := llmprotocol.ValidateCitationBatch(runes, len(part.citations), part.citations, llmprotocol.Limits{}); err != nil && invalid == nil {
			invalid = err
		}
		for _, citation := range part.citations {
			citation.StartIndex += length
			citation.EndIndex += length
			citations = append(citations, citation)
		}
		text.WriteString(part.text)
		length += runes
	}
	return text.String(), citations, invalid
}

func (r *OpenAIRouter) handleSemanticStreamingResponseBody(
	responseBody []byte,
	endOfStream bool,
	ctx *RequestContext,
) *ext_proc.ProcessingResponse {
	if ctx.ResponseGuardHold != nil {
		return r.handleHeldStreamBody(responseBody, endOfStream, ctx)
	}
	r.initializeSemanticResponseStream(ctx)
	startContentHold(ctx)
	buffers := semanticStreamBuffers{}
	responseBody, endOfStream = r.bridgeBufferedBody(&buffers, responseBody, endOfStream, ctx)
	buffers.push(responseBody, ctx)
	if endOfStream && buffers.unread(ctx) {
		// The client gets what a buffered client gets for such a body.
		return r.invalidUpstreamResponse(ctx, "The selected model returned an invalid response")
	}
	// TTFT waits for the first upstream content: a keepalive or comment
	// frame a gateway sends while it queues is not the model's answer.
	// It is recorded before the stream settles, because the turn's session
	// evidence is written there and takes the latency it has by then.
	recordStreamingTTFT(ctx)
	if endOfStream {
		buffers.finalize(ctx)
		if replayed := r.replayFilteredEmptyStream(ctx, buffers.streamErr); replayed != nil {
			return heldStreamPart(replayed)
		}
		r.finalizeSemanticStreamingResponse(ctx, buffers.streamErr)
	}
	return ctx.contentHold.pass(ctx, buffers.processingResponse(ctx), responseBody, endOfStream)
}

// bridgeBufferedBody replaces a buffered provider object with stream events.
// Only a provider body that is not SSE can be a buffered answer. Such a reply
// arrives as one body message, whose end_of_stream is false when trailers
// follow, so a complete object ends the read rather than the flag.
func (r *OpenAIRouter) bridgeBufferedBody(
	buffers *semanticStreamBuffers,
	body []byte,
	endOfStream bool,
	ctx *RequestContext,
) ([]byte, bool) {
	bridged, ok := r.bridgeBufferedResponsesBody(body, ctx)
	if !ok {
		return body, endOfStream
	}
	buffers.bridged = true
	return bridged, true
}

func (r *OpenAIRouter) initializeSemanticResponseStream(ctx *RequestContext) {
	if err := r.ensureSemanticResponseStream(ctx); err != nil {
		ctx.StreamingAborted = true
		logging.ComponentErrorEvent("extproc", "neutral_stream_init_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"format":     ctx.SourceFormat,
			"error":      err.Error(),
		})
	}
}

type semanticStreamBuffers struct {
	translated []byte
	public     []byte
	errorFrame []byte
	streamErr  error
	// passed is the upstream's part, which a client gets as it is when neither
	// a rewrite nor a filter stands between them.
	passed []byte
	// bridged marks a body the Router rewrote from a buffered provider object
	// into stream events, so the client keeps the codec's frames instead of the
	// upstream bytes.
	bridged bool
}

func (buffers *semanticStreamBuffers) push(responseBody []byte, ctx *RequestContext) {
	buffers.passed = responseBody
	if ctx.PublicChatUsageFilter != nil {
		// An empty final read still marks the boundary for a codec failure
		// discovered while finalizing an unterminated frame.
		filtered, err := ctx.PublicChatUsageFilter.Push(responseBody)
		buffers.public = append(buffers.public, filtered...)
		buffers.recordError(ctx, err, true)
	}
	if len(responseBody) != 0 && ctx.ProtocolResponseStream != nil {
		frames, events, diagnostics, err := ctx.ProtocolResponseStream.Push(responseBody)
		buffers.translated = appendProtocolFrames(buffers.translated, frames)
		if frame := failureFrame(frames, events); frame != nil {
			buffers.errorFrame = frame
		}
		observeProtocolStream(ctx, events, diagnostics)
		if state := ctx.SemanticStreamState; err == nil && state != nil && ctx.ProtocolResponseStream.HasPendingContent() {
			// A held opening choice carries answer text.
			state.sawContent, state.sawAnswer = true, true
		}
		buffers.recordError(ctx, err, true)
	}
}

// unread reports a body the provider answered whole, which its client has not
// seen yet, that neither the bridge nor the stream decoder could read
// anything from.
func (buffers *semanticStreamBuffers) unread(ctx *RequestContext) bool {
	state := ctx.SemanticStreamState
	return !ctx.UpstreamBodyStreamed && !buffers.bridged && ctx.ProtocolResponseStream != nil && state != nil && !state.decoded
}

func (buffers *semanticStreamBuffers) finalize(ctx *RequestContext) {
	if ctx.streamCut != nil {
		buffers.recordError(ctx, ctx.streamCut, false)
	}
	if ctx.ProtocolResponseStream != nil {
		// A failure the Router raised, in this read or an earlier one, is not the
		// provider's error event, so its frame stays on the abort path.
		routerFailed := buffers.streamErr != nil || ctx.StreamingAborted
		frames, events, diagnostics, err := ctx.ProtocolResponseStream.Finalize(buffers.streamErr)
		buffers.translated = appendProtocolFrames(buffers.translated, frames)
		if frame := failureFrame(frames, events); frame != nil && !routerFailed {
			buffers.errorFrame = frame
		}
		observeProtocolStream(ctx, events, diagnostics)
		buffers.recordError(ctx, err, true)
		if !routerFailed && endedEarly(events, err) {
			ctx.streamCut = cutStreamError(io.ErrUnexpectedEOF)
		}
	}
	if ctx.PublicChatUsageFilter != nil {
		filtered, err := ctx.PublicChatUsageFilter.Finalize()
		buffers.public = append(buffers.public, filtered...)
		buffers.recordError(ctx, err, false)
	}
}

func (buffers *semanticStreamBuffers) recordError(ctx *RequestContext, err error, overwrite bool) {
	if err == nil || !overwrite && buffers.streamErr != nil {
		return
	}
	buffers.streamErr = err
	ctx.StreamingAborted = true
}

// bridgeBufferedResponsesBody renders a buffered provider answer as the event
// stream the provider would have sent, for a Responses client that asked for a
// stream; the client stream then translates it. A provider may ignore
// stream:true and reply with one JSON object; that body carries no data: line
// for the SSE decoder, so the forced streaming path would drop every byte and
// report stream_incomplete. The neutral response is decoded and re-emitted
// through the same encoder synthetic producers and cache replay use.
//
// It only applies to a body the provider did not send as SSE, and only once the
// body is complete: the header phase keeps such an answer out of streamed reads
// so the whole object arrives in one message. A gzip reply is decoded here,
// since the streaming path leaves content coding to the client; the client body
// is encoded again under that header.
func (r *OpenAIRouter) bridgeBufferedResponsesBody(body []byte, ctx *RequestContext) ([]byte, bool) {
	if !isResponseAPIStreamRequest(ctx) || ctx.UpstreamBodyStreamed {
		return nil, false
	}
	if ctx.UpstreamResponseGzip {
		decoded, err := gunzipBounded(ctx.TraceContext, body, maxDecodedUpstreamBodyBytes)
		if err != nil {
			return nil, false
		}
		body = decoded
	}
	if !bytes.HasPrefix(bytes.TrimSpace(body), []byte("{")) || !json.Valid(body) {
		return nil, false
	}
	source, _ := responseWireFormats(ctx)
	if !isBufferedStreamResource(ctx, source, body) {
		return nil, false
	}
	engine, err := r.protocolEngineForBackend(ctx)
	if err != nil {
		return nil, false
	}
	response, _, diagnostics, err := engine.DecodeResponse(source, body)
	if err != nil {
		return nil, false
	}
	// The frames stand in for the provider's own stream, which the client
	// stream then translates like any other. That stream carries the usage the
	// Router asks a Chat backend for.
	streamContext := responseStreamContext(ctx, source, source)
	includeUsage := true
	streamContext.Options.IncludeUsage = &includeUsage
	frames, encoded, err := engine.EncodeResponseStream(source, response, streamContext)
	if err != nil || len(frames) == 0 {
		return nil, false
	}
	// The synthesized stream cannot report what decoding already stripped, so
	// the buffered path's diagnostics are recorded here.
	reportStreamLosses(ctx, append(diagnostics, encoded...))
	return frames, true
}

// isBufferedStreamResource reports whether body is the answer a provider that
// ignored stream: true sends: a Responses object, or a Chat completion from the
// Chat backend of a Looper stage streamed to a Responses client. A Chat
// completion may omit its object but always carries choices, which an HTTP 200
// error object does not.
func isBufferedStreamResource(ctx *RequestContext, source llmprotocol.WireFormat, body []byte) bool {
	var probe struct {
		Object  string          `json:"object"`
		Choices json.RawMessage `json:"choices"`
	}
	if err := json.Unmarshal(body, &probe); err != nil {
		return false
	}
	if ctx.LooperStreamingActive && source == llmprotocol.OpenAIChatV1 {
		return (probe.Object == "" || probe.Object == "chat.completion") &&
			bytes.HasPrefix(bytes.TrimSpace(probe.Choices), []byte("["))
	}
	return probe.Object == "response"
}

// encodeGzip encodes frames under the coding the client's content-encoding
// header still names.
func encodeGzip(frames []byte) ([]byte, error) {
	var out bytes.Buffer
	writer := gzip.NewWriter(&out)
	if _, err := writer.Write(frames); err != nil {
		return nil, err
	}
	if err := writer.Close(); err != nil {
		return nil, err
	}
	return out.Bytes(), nil
}

func appendProtocolFrames(body []byte, frames [][]byte) []byte {
	for _, frame := range frames {
		body = append(body, frame...)
	}
	return body
}

func observeProtocolStream(
	ctx *RequestContext,
	events []llmprotocol.Event,
	diagnostics []llmprotocol.Diagnostic,
) {
	if requiresClientResponseRewrite(ctx) {
		reportStreamLosses(ctx, diagnostics)
	} else {
		ctx.replyLosses = append(ctx.replyLosses, diagnostics...)
	}
	ctx.SemanticStreamState.observe(events)
}

// reportStreamLosses adds what the client of a stream misses of it. Streaming
// headers have already been emitted. Keep late compatibility warnings
// observable through the same counter and structured diagnostics as buffered
// responses instead of retaining them only in request state.
func reportStreamLosses(ctx *RequestContext, losses llmprotocol.Diagnostics) {
	known := len(ctx.ProtocolDiagnostics)
	appendReplyLosses(ctx, losses)
	recordProtocolDiagnostics(ctx, ctx.ProtocolDiagnostics[known:])
	ctx.protocolDiagnosticsReported = len(ctx.ProtocolDiagnostics)
}

func estimateAbortedLooperOutputTokens(state *semanticResponseStreamState) int {
	if state == nil || len(state.items) == 0 {
		return 0
	}
	var b strings.Builder
	for _, item := range state.items {
		if item == nil {
			continue
		}
		if text, _, _ := item.joinText(); text != "" {
			b.WriteString(text)
		}
		if item.reasoning != "" {
			b.WriteString(item.reasoning)
		}
		if item.refusal != "" {
			b.WriteString(item.refusal)
		}
		if item.toolCall != nil {
			if item.toolCall.Name != "" {
				b.WriteString(item.toolCall.Name)
			}
			if item.toolCall.Arguments != "" {
				b.WriteString(item.toolCall.Arguments)
			}
		}
	}
	combined := b.String()
	if combined == "" {
		return 0
	}
	return contextcompression.EstimateTokens(combined)
}

// failureFrame returns the frame the encoder wrote for an upstream failure in
// this batch. The Chat encoder writes a failure as the batch's last frame
// (TestChatStreamFailureEndsItsBatch).
func failureFrame(frames [][]byte, events []llmprotocol.Event) []byte {
	for _, event := range events {
		if event.Type == llmprotocol.EventResponseFailed && len(frames) > 0 {
			return frames[len(frames)-1]
		}
	}
	return nil
}

func (buffers *semanticStreamBuffers) processingResponse(ctx *RequestContext) *ext_proc.ProcessingResponse {
	// A Chat client of a Chat upstream gets the public filter's output up to an
	// upstream error event, then the Router's error frame for it, however the
	// upstream body is split into reads. A client that needs a rewrite keeps the
	// codec's frames.
	if ctx.PublicChatUsageFilter.UpstreamFailed() && len(buffers.errorFrame) > 0 && !requiresClientResponseRewrite(ctx) {
		return buildResponseBodyContinueResponse(&ext_proc.BodyMutation{
			Mutation: &ext_proc.BodyMutation_Body{Body: append(buffers.public, buffers.errorFrame...)},
		}, nil)
	}
	if ctx.ProtocolResponseStream != nil &&
		(requiresClientResponseRewrite(ctx) || ctx.StreamingAborted || buffers.bridged) {
		body := buffers.translated
		if ctx.passedInsideEvent && len(body) > 0 {
			// The upstream broke off inside an event the client has the start of.
			body = append([]byte("\n\n"), body...)
		}
		// A bridged answer replaces a gzip provider body, and the client's
		// content-encoding still names that coding, so the frames carry it too.
		if buffers.bridged && ctx.UpstreamResponseGzip {
			if encoded, err := encodeGzip(body); err == nil {
				body = encoded
			}
		}
		return buildResponseBodyContinueResponse(&ext_proc.BodyMutation{
			Mutation: &ext_proc.BodyMutation_Body{Body: body},
		}, nil)
	}
	if ctx.PublicChatUsageFilter != nil {
		return buildResponseBodyContinueResponse(&ext_proc.BodyMutation{
			Mutation: &ext_proc.BodyMutation_Body{Body: buffers.public},
		}, nil)
	}
	if len(buffers.passed) > 0 {
		ctx.passedInsideEvent = !bytes.HasSuffix(buffers.passed, []byte("\n\n"))
	}
	return buildResponseBodyContinueResponse(nil, nil)
}

func recordStreamingTTFT(ctx *RequestContext) {
	if ctx == nil || ctx.TTFTRecorded || ctx.ProcessingStartTime.IsZero() || ctx.RequestModel == "" {
		return
	}
	if state := ctx.SemanticStreamState; state == nil || !state.sawContent {
		return
	}

	ttft := time.Since(ctx.ProcessingStartTime).Seconds()
	if ttft <= 0 {
		return
	}

	ctx.TTFTSeconds = ttft
	ctx.TTFTRecorded = true
	if !ctx.LooperStreamingActive {
		metrics.RecordModelFirstResponseObservation(ctx.RequestModel, ttft)
		latency.UpdateTTFT(ctx.RequestModel, ttft)
	}
	ctx.CacheWarmthEstimate = latency.EstimateCacheProbability(latency.CacheEstimationInput{
		Model:       ctx.RequestModel,
		TTFTSeconds: ttft,
	})
	maybeEmitTransitionEvent(ctx)
	logging.Debugf("Recorded TTFT on first streamed body chunk: model=%q, TTFT=%.4fs", ctx.RequestModel, ttft)
}

func responseStreamContext(
	ctx *RequestContext,
	source, target llmprotocol.WireFormat,
) llmprotocol.StreamContext {
	streamContext := llmprotocol.StreamContext{
		Context: ctx.TraceContext, Source: source, Target: target,
		Options:     clientStreamOptions(ctx),
		PublicModel: ctx.RequestModel, ResponseRender: responseObjectRender(ctx),
		// The model the upstream reports, as buffered and same-format replies pass it through.
		// A Looper stage streamed to a Responses client names the requested model,
		// as Chat's public stream filter does.
		PreferProviderModel: !ctx.LooperStreamingActive || target != llmprotocol.OpenAIResponsesV1,
	}
	if responseID := responseObjectPublicID(ctx); responseID != "" {
		streamContext.ResponseID = responseID
	}
	// Chat and Responses providers report usage only at the end, after the
	// message_start a Messages client reads input usage from.
	if target == llmprotocol.AnthropicMessagesV1 && source != llmprotocol.AnthropicMessagesV1 && ctx.SemanticRequest != nil {
		streamContext.EstimatedInputTokens = int64(estimateCountTokens(ctx.SemanticRequest))
	}
	return streamContext
}

func (r *OpenAIRouter) ensureSemanticResponseStream(ctx *RequestContext) error {
	if ctx == nil {
		return fmt.Errorf("request context is unavailable")
	}
	if ctx.ProtocolResponseStream != nil {
		return nil
	}
	engine, err := r.protocolEngineForBackend(ctx)
	if err != nil {
		return err
	}
	source, target := responseWireFormats(ctx)
	streamContext := responseStreamContext(ctx, source, target)
	shortenToolCallIDs := r.toolCallIDShortener(ctx, func() string { return ctx.VSRSelectedModel })
	sealer := r.reasoningSealer(ctx, source, firstNonEmpty(ctx.VSRSelectedModel, ctx.RequestModel))
	if sealer != nil {
		streamContext.EncryptReasoning = sealer.sealWords
	}
	mutation := clientStreamMutationWithIDs(ctx, source, shortenToolCallIDs, sealer)
	stream, err := engine.NewStreamWithMutation(source, target, streamContext, mutation)
	if err != nil {
		return err
	}
	ctx.ProtocolResponseStream = stream
	if source == llmprotocol.OpenAIChatV1 && target == llmprotocol.OpenAIChatV1 {
		ctx.PublicChatUsageFilter = engine.NewChatPublicStreamFilter(streamUsageRequestedByClient(ctx))
		ctx.PublicChatUsageFilter.SetToolCallIDMapper(shortenToolCallIDs)
		if ctx.LooperStreamingActive && ctx.RequestModel != "" {
			ctx.PublicChatUsageFilter.SetPublicModel(ctx.RequestModel)
		}
	}
	ctx.SemanticStreamState = &semanticResponseStreamState{
		usage: llmprotocol.Usage{State: llmprotocol.UsageUnavailable},
		items: make(map[int]*semanticStreamItem),
	}
	return nil
}

func streamUsageRequestedByClient(ctx *RequestContext) bool {
	options := clientStreamOptions(ctx)
	return options.IncludeUsage != nil && *options.IncludeUsage
}

//nolint:gocognit,cyclop,funlen // Observation is an exhaustive reducer over the closed neutral event contract.
func (state *semanticResponseStreamState) observe(events []llmprotocol.Event) {
	if state == nil {
		return
	}
	state.decoded = state.decoded || len(events) > 0
	for _, event := range events {
		state.sawContent = state.sawContent || streamEventCarriesContent(event)
		state.sawAnswer = state.sawAnswer || streamEventCarriesAnswer(event)
		if event.ResponseID != "" {
			state.responseID = event.ResponseID
		}
		if event.Model != "" {
			state.model = event.Model
		}
		if event.Reported != (llmprotocol.ReportedIdentity{}) {
			state.reported = event.Reported
		}
		if state.createdAt.IsZero() {
			state.createdAt = event.CreatedAt
		}
		if event.Usage != nil {
			state.usage = *event.Usage
		}
		if event.StopReason != "" {
			state.stop = event.StopReason
		}
		switch event.Type {
		case llmprotocol.EventOutputItemStarted:
			item := state.item(event.ItemIndex)
			item.id = event.ItemID
			item.role = event.Role
			item.phase = event.Phase
			if event.ToolCall != nil {
				call := *event.ToolCall
				item.toolCall = &call
			}
			if event.Content != nil {
				switch event.Content.Kind {
				case llmprotocol.ContentText:
					item.hasText = true
					item.appendText(event.ContentIndex, event.Content.Text, event.Content.Citations)
					if len(event.Content.Raw) > 0 {
						if len(item.citations) == 0 {
							item.citations = append(json.RawMessage(nil), event.Content.Raw...)
						} else {
							item.citations = llmprotocol.AppendCitations(item.citations, event.Content.Raw)
						}
					}
				case llmprotocol.ContentReasoning:
					item.thinks = true
					item.reasoningSig = event.Content.Signature
					item.reasoningScope = event.Content.Reasoning
					if detail := event.Content.ReasoningDetail; detail != nil {
						item.reasoningDetails = map[int]llmprotocol.ReasoningDetail{event.ContentIndex: *detail}
					}
				case llmprotocol.ContentServerTool:
					item.keepServerTool(*event.Content)
				}
			}
		case llmprotocol.EventOutputTextDelta:
			item := state.item(event.ItemIndex)
			var citations []llmprotocol.Citation
			if event.Content != nil {
				item.citations = llmprotocol.AppendCitations(item.citations, event.Content.Raw)
				citations = event.Content.Citations
			}
			if event.Content != nil && event.Content.Kind == llmprotocol.ContentRefusal {
				item.refusal += event.Delta
			} else {
				item.appendText(event.ContentIndex, event.Delta, citations)
			}
		case llmprotocol.EventReasoningDelta:
			item := state.item(event.ItemIndex)
			if event.Content != nil && event.Content.ReasoningDetail != nil {
				if item.reasoningDetails == nil {
					item.reasoningDetails = make(map[int]llmprotocol.ReasoningDetail)
				}
				detail := *event.Content.ReasoningDetail
				if current, found := item.reasoningDetails[event.ContentIndex]; found {
					merged, err := llmprotocol.MergeReasoningDetail(current, detail)
					if err != nil {
						state.failed = llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "reasoning_detail_identity_mismatch", "upstream reasoning detail changed identity", err)
						continue
					}
					detail = merged
				}
				item.reasoningDetails[event.ContentIndex] = detail
				continue
			}
			item.reasoning += event.Delta
			if event.Content != nil {
				if event.Content.Signature != "" {
					item.reasoningSig = event.Content.Signature
				}
				if event.Content.Reasoning != "" {
					item.reasoningScope = event.Content.Reasoning
				}
			}
		case llmprotocol.EventToolCallDelta:
			item := state.item(event.ItemIndex)
			if item.toolCall == nil {
				item.toolCall = &llmprotocol.ToolCall{}
			}
			if event.ToolCall != nil {
				if event.ToolCall.Kind != "" {
					item.toolCall.Kind = event.ToolCall.Kind
				}
				if event.ToolCall.ID != "" {
					item.toolCall.ID = event.ToolCall.ID
				}
				if event.ToolCall.Name != "" {
					item.toolCall.Name = event.ToolCall.Name
				}
				if event.ToolCall.Namespace != "" {
					item.toolCall.Namespace = event.ToolCall.Namespace
				}
				item.toolCall.Arguments += event.ToolCall.Arguments
			}
		case llmprotocol.EventOutputItemCompleted:
			item := state.item(event.ItemIndex)
			item.completed = true
			if event.Phase != "" {
				item.phase = event.Phase
			}
			if event.ToolCall != nil {
				call := *event.ToolCall
				item.toolCall = &call
			}
			if event.Content != nil && event.Content.GeneratedImage != nil {
				image := *event.Content.GeneratedImage
				item.image = &image
			}
			if event.Content != nil && event.Content.Kind == llmprotocol.ContentServerTool {
				item.keepServerTool(*event.Content)
			}
		case llmprotocol.EventResponseCompleted:
			state.terminal = true
			state.sourceStop = event.SourceStopReason
			state.stopSeq = event.MatchedStopSequence
		case llmprotocol.EventResponseFailed:
			state.terminal = true
			state.failed = event.Error
		}
	}
}

// keepServerTool keeps a copy of a provider tool's call or result. A Responses
// item starts without its action and completes with it, so the last one
// stands; an Anthropic block is whole when it starts, and completes without one.
func (item *semanticStreamItem) keepServerTool(content llmprotocol.Content) {
	if len(content.Raw) > 0 {
		content.Raw = append(json.RawMessage(nil), content.Raw...)
		item.serverTool = &content
	}
}

// refused reports whether the streamed answer is a provider's refusal, as
// responseRefused does for a buffered one: it stopped content_filter, or it
// is whole and says a refusal and nothing else but reasoning. A stream cut
// short in a refusal may have had more to say.
func (state *semanticResponseStreamState) refused() bool {
	if state.stop == llmprotocol.StopContentFilter {
		return true
	}
	if !state.delivered() {
		return false
	}
	refusal := false
	for _, item := range state.items {
		text, citations, _ := item.joinText()
		if text != "" || len(citations) > 0 || item.hasText || item.toolCall != nil || item.image != nil || item.serverTool != nil {
			return false
		}
		refusal = refusal || item.refusal != ""
	}
	return refusal
}

// streamEventCarriesContent recognizes the first model output for TTFT.
func streamEventCarriesContent(event llmprotocol.Event) bool {
	switch {
	case event.Delta != "":
		return true
	case event.ToolCall != nil:
		call := event.ToolCall
		return call.ID != "" || call.Name != "" || call.Arguments != ""
	case event.GeneratedImage != nil:
		return event.GeneratedImage.PartialImage != ""
	default:
		return streamBlockCarriesContent(event.Content)
	}
}

// streamEventCarriesAnswer reports content that answers: any but reasoning.
func streamEventCarriesAnswer(event llmprotocol.Event) bool {
	if event.Type == llmprotocol.EventReasoningDelta || event.Content != nil && event.Content.Kind == llmprotocol.ContentReasoning {
		return false
	}
	return streamEventCarriesContent(event)
}

func streamBlockCarriesContent(block *llmprotocol.Content) bool {
	if block == nil {
		return false
	}
	switch block.Kind {
	case llmprotocol.ContentReasoning:
		return block.Text != "" || block.ReasoningDetail != nil && block.ReasoningDetail.PayloadBytes() > 0
	case llmprotocol.ContentServerTool:
		return len(block.Raw) > 0
	case llmprotocol.ContentGeneratedImage:
		image := block.GeneratedImage
		return image != nil && image.Result != nil && *image.Result != ""
	default:
		return block.Text != ""
	}
}

func (state *semanticResponseStreamState) item(index int) *semanticStreamItem {
	item := state.items[index]
	if item != nil {
		return item
	}
	item = &semanticStreamItem{role: llmprotocol.RoleAssistant}
	state.items[index] = item
	state.order = append(state.order, index)
	return item
}

// delivered reports whether the stream reached its terminal event without a
// failure, which makes it a whole answer for its client.
func (state *semanticResponseStreamState) delivered() bool {
	return state != nil && state.failed == nil && state.terminal
}

// serverFailure is a failure in the stream that the model's server is to blame for: its
// own word that it failed, which before the stream is a server error's status, or an
// event that can't be read. Nil for any other end, such as an error of the request's own.
func (state *semanticResponseStreamState) serverFailure() *llmprotocol.ProtocolError {
	if state == nil || state.failed == nil ||
		state.failed.Category != llmprotocol.ErrorUpstreamUnavailable && state.failed.Category != llmprotocol.ErrorUpstreamTimeout {
		return nil
	}
	return state.failed
}

// streamFailureSummary names a protocol failure by its normalized category and,
// for an error the Router authored, its code. A decoder copies a provider
// frame's code, message and parameter verbatim, and those can echo request
// content, so a provider-framed error contributes only its category. Only a
// Router-authored ErrorDiagnostic is printed from the cause chain: a parser
// error's text can name provider fields. The client keeps the failure it always
// saw.
func streamFailureSummary(err *llmprotocol.ProtocolError) string {
	summary := "category=" + string(err.Category)
	if err.ProviderFramed {
		return summary
	}
	if err.Code != "" {
		summary += ", code=" + err.Code
	}
	var diagnostic llmprotocol.ErrorDiagnostic
	if errors.As(err, &diagnostic) {
		summary += "; " + string(diagnostic)
	}
	return summary
}

// streamFailure is a failed stream's error: its text is the summary, and it
// unwraps to the protocol failure so a caller can read its category and code.
type streamFailure struct{ failed *llmprotocol.ProtocolError }

func (failure streamFailure) Error() string {
	return "semantic stream did not complete successfully: " + streamFailureSummary(failure.failed)
}

func (failure streamFailure) Unwrap() error { return failure.failed }

//nolint:cyclop // Response assembly validates every terminal stream invariant in one place.
func (state *semanticResponseStreamState) response() (*llmprotocol.Response, error) {
	if state != nil && state.failed != nil {
		return nil, streamFailure{state.failed}
	}
	if !state.delivered() {
		return nil, fmt.Errorf("semantic stream did not complete successfully")
	}
	indices := append([]int(nil), state.order...)
	sort.SliceStable(indices, func(left, right int) bool { return indices[left] < indices[right] })
	output := make([]llmprotocol.OutputItem, 0, len(indices))
	for _, index := range indices {
		item := state.items[index]
		if item == nil || !item.completed {
			return nil, fmt.Errorf("semantic stream output item is incomplete")
		}
		contents := make([]llmprotocol.Content, 0, 4)
		detailIndices := make([]int, 0, len(item.reasoningDetails))
		for contentIndex := range item.reasoningDetails {
			detailIndices = append(detailIndices, contentIndex)
		}
		sort.Ints(detailIndices)
		for _, contentIndex := range detailIndices {
			detail := item.reasoningDetails[contentIndex]
			contents = append(contents, llmprotocol.Content{Kind: llmprotocol.ContentReasoning, ReasoningDetail: &detail})
		}
		if item.reasoning != "" || item.reasoningSig != "" {
			contents = append(contents, llmprotocol.Content{
				Kind: llmprotocol.ContentReasoning, Text: item.reasoning,
				Signature: item.reasoningSig, Reasoning: item.reasoningScope,
			})
		}
		if item.refusal != "" {
			contents = append(contents, llmprotocol.Content{Kind: llmprotocol.ContentRefusal, Text: item.refusal})
		}
		text, citations, err := item.joinText()
		if err != nil {
			return nil, err
		}
		if text != "" || len(citations) > 0 || item.hasText {
			contents = append(contents, llmprotocol.Content{Kind: llmprotocol.ContentText, Text: text, Citations: citations, Raw: item.citations})
		}
		if item.serverTool != nil {
			contents = append(contents, *item.serverTool)
		}
		if item.toolCall != nil {
			call := *item.toolCall
			contents = append(contents, llmprotocol.Content{Kind: llmprotocol.ContentToolCall, ToolCall: &call})
		}
		if item.image != nil {
			image := *item.image
			contents = append(contents, llmprotocol.Content{Kind: llmprotocol.ContentGeneratedImage, GeneratedImage: &image})
		}
		if len(contents) == 0 && item.thinks {
			continue
		}
		if len(contents) == 0 {
			return nil, fmt.Errorf("semantic stream output item is empty")
		}
		itemID := item.id
		if itemID == "" {
			itemID = fmt.Sprintf("item_%d", index)
		}
		output = append(output, llmprotocol.OutputItem{ID: itemID, Role: item.role, Content: contents, Phase: item.phase})
	}
	if state.stop == "" {
		state.stop = llmprotocol.StopUnknown
	}
	createdAt := state.createdAt
	if createdAt.IsZero() {
		createdAt = time.Now().UTC()
	}
	return &llmprotocol.Response{
		Generation: 1, ID: state.responseID, CreatedAt: createdAt,
		Model: state.model, Output: output, StopReason: state.stop,
		SourceStopReason:    state.sourceStop,
		MatchedStopSequence: state.stopSeq, Usage: state.usage, Reported: state.reported,
	}, nil
}

func (r *OpenAIRouter) finalizeSemanticStreamingResponse(ctx *RequestContext, streamErr error) {
	r.finalizeSemanticStreamingResponseWith(ctx, streamErr, nil)
}

// finalizeSemanticStreamingResponseWith settles a stream as
// finalizeSemanticStreamingResponse does, with the answer replace makes of the
// stream's in its place, when replace is set.
func (r *OpenAIRouter) finalizeSemanticStreamingResponseWith(
	ctx *RequestContext, streamErr error, replace func(*llmprotocol.Response) *llmprotocol.Response,
) {
	clean, ended := streamErr == nil && !ctx.StreamingAborted, ctx.StreamingComplete
	semanticResponse := r.completeSemanticStreamWith(ctx, streamErr, replace)
	if semanticResponse != nil && !ctx.StreamingAborted {
		r.finishNativeFallbackResponse(ctx, "")
	}
	// A fallback candidate that answered has taken the session over by now, so
	// its refusal hands the session on from it.
	if replace == nil && !ended {
		r.noteStreamedRefusal(ctx)
	}
	if semanticResponse != nil {
		r.commitStreamedAnswer(ctx, semanticResponse)
	}
	r.endStreamRouterReplay(ctx, clean)
}

// completeSemanticStream settles a stream once it ended: its latency, usage
// and inflight admission. It returns the answer the stream reconstructs, or
// nil when the stream ended without one or was settled before.
func (r *OpenAIRouter) completeSemanticStream(ctx *RequestContext, streamErr error) *llmprotocol.Response {
	return r.completeSemanticStreamWith(ctx, streamErr, nil)
}

// completeSemanticStreamWith settles a stream as completeSemanticStream does,
// with the answer replace makes of the whole answer the stream reconstructs
// in place of that answer, when replace is set.
func (r *OpenAIRouter) completeSemanticStreamWith(
	ctx *RequestContext, streamErr error, replace func(*llmprotocol.Response) *llmprotocol.Response,
) *llmprotocol.Response {
	if ctx == nil || ctx.StreamingComplete {
		return nil
	}
	ctx.StreamingComplete = true
	if streamErr != nil || ctx.SemanticStreamState == nil || !ctx.SemanticStreamState.terminal {
		ctx.StreamingAborted = true
	}
	semanticResponse, responseErr := ctx.SemanticStreamState.response()
	if responseErr == nil {
		if ctx.SourceFormat == llmprotocol.AnthropicMessagesV1 {
			// The answer the Router keeps carries the identifiers the client read.
			source, _ := responseWireFormats(ctx)
			*semanticResponse = protocolcodec.AnthropicReplyIdentifiers(source, *semanticResponse)
		}
		ctx.SemanticResponse = semanticResponse
		if replace != nil && !ctx.StreamingAborted {
			semanticResponse = replace(semanticResponse)
		}
		r.recordReasoningSigners(ctx, semanticResponse, ctx.VSRSelectedModel)
		r.recordToolCallExtraContent(ctx, semanticResponse, ctx.VSRSelectedModel)
		r.recordLoopCalls(ctx, semanticResponse)
	} else {
		ctx.StreamingAborted = true
	}
	completionLatency := time.Duration(0)
	if !ctx.StartTime.IsZero() {
		completionLatency = time.Since(ctx.StartTime)
		if !ctx.LooperStreamingActive && ctx.RequestModel != "" {
			metrics.RecordModelCompletionLatency(ctx.RequestModel, completionLatency.Seconds())
		}
	}
	inflight.End(ctx.InflightModel, ctx.InflightToken)
	ctx.InflightToken = 0

	usage := r.takeNeutralResponseUsage(ctx)
	// The buffered path records the response's model; the stream reconstructs
	// the same answer, so the span names the model it observed too. A stream
	// that never initialised (unsupported source format) still settles here.
	responseModel := ""
	if state := ctx.SemanticStreamState; state != nil {
		responseModel = state.model
	}
	observeUpstreamResponse(ctx, responseModel, usage)
	if responseErr == nil {
		// The stream's answer, or the second call's that replaced it.
		r.recordReplayUpstream(ctx, semanticResponse)
	}
	r.reportSemanticStreamingUsage(ctx, completionLatency, usage)
	if ctx.LooperStreamingActive {
		if !usage.invalid {
			ctx.LooperUsageSettled = true
			logging.ComponentEvent("extproc", "looper_streaming_completed", map[string]interface{}{
				"request_id":        ctx.RequestID,
				"decision":          ctx.VSRSelectedDecisionName,
				"algorithm":         ctx.VSRSelectionMethod,
				"models_used":       ctx.LooperModelsUsed,
				"iterations":        ctx.LooperIterations,
				"selected_model":    firstNonEmpty(ctx.LooperTargetModel, ctx.VSRSelectedModel),
				"prompt_tokens":     usage.promptTokens,
				"completion_tokens": usage.completionTokens,
				"total_tokens":      responseUsageTotal(usage),
				"trace_recorded":    ctx.LooperExecutionTrace != nil,
			})
		} else {
			abortErr := streamErr
			if abortErr == nil {
				abortErr = responseErr
			}
			r.settleAbortedLooperStreamingUsage(ctx, abortErr)
		}
	}

	if state := ctx.SemanticStreamState; state != nil {
		// The count of this one call. usage may have a Looper's calls before it too, or the
		// second one for an answer that the stream did not have.
		r.calibrateTokenEstimator(ctx, responseUsageFromSemanticUsage(state.usage).promptTokens)
	}

	if ctx.LooperStreamingActive && (responseErr != nil || usage.invalid) {
		ctx.StreamingAborted = true
		r.finalizeRouterReplay(ctx, routerreplay.LifecycleFailed, "upstream_stream_incomplete")
	}

	if failure := cmp.Or(ctx.streamCut, ctx.SemanticStreamState.serverFailure()); failure != nil {
		_, status := brokenStream(failure)
		r.noteBrokenAnswer(ctx, status)
	} else if !ctx.StreamingAborted {
		r.recordPrimarySuccess(ctx)
	}

	if responseErr != nil {
		observeStreamedApprovalReviewFailure(ctx)
		fields := map[string]interface{}{"request_id": ctx.RequestID}
		// The stream's own failure event carries the provider's code.
		upstream := ctx.SemanticStreamState != nil && ctx.SemanticStreamState.failed != nil
		addStreamFailureReason(fields, "error", responseErr, upstream)
		if streamErr != nil {
			addStreamFailureReason(fields, "cause", streamErr, false)
		}
		logging.ComponentWarnEvent("extproc", "neutral_stream_reconstruction_skipped", fields)
		r.recordUnscheduledResponseMemoryStore(ctx, "skipped", "stream_incomplete", true)
		return nil
	}
	return semanticResponse
}

// addStreamFailureReason logs a protocol failure by its category and code
// only: the message can quote the upstream provider's own error text, and so
// can an upstream code no provider documents, which logs as
// upstream_stream_error.
func addStreamFailureReason(fields map[string]interface{}, key string, err error, upstream bool) {
	var protocolErr *llmprotocol.ProtocolError
	if errors.As(err, &protocolErr) {
		code := protocolErr.Code
		if upstream && !protocolcodec.DocumentedProviderErrorCode(code) {
			code = "upstream_stream_error"
		}
		fields[key+"_category"] = string(protocolErr.Category)
		fields[key+"_code"] = code
		return
	}
	fields[key] = err.Error()
}

// commitStreamedAnswer keeps an answer the client received as it streamed:
// the selected decision's response_guard, which neither blocks nor writes
// notes, reads it and records what it found, and the answer reaches the
// cache, memory, the Responses object and Router Replay. An answer the guard
// could not read for want of the request's delegated credential reaches
// Router Replay only.
func (r *OpenAIRouter) commitStreamedAnswer(ctx *RequestContext, semanticResponse *llmprotocol.Response) {
	recordPrimaryOutputDigest(ctx, semanticResponse)
	observeApprovalReviewVerdict(ctx, semanticResponse)
	observeSessionTitle(ctx, semanticResponse)
	ctx.ResponseGuard = r.runResponseGuard(ctx, semanticAssistantContent(semanticResponse))
	if ctx.ResponseGuard != nil {
		ctx.ResponseGuard.live = true
	}
	r.recordRouterReplayResponseGuard(ctx)
	encoded, err := r.encodeClientResponse(*semanticResponse, ctx)
	if err != nil {
		logging.ComponentWarnEvent("extproc", "neutral_stream_replay_encode_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"format":     ctx.SourceFormat,
			"error":      err.Error(),
		})
		r.recordUnscheduledResponseMemoryStore(ctx, "skipped", "stream_encode_failed", true)
		return
	}
	r.updateKVAddressRegistry(ctx)
	if principal.Refused(ctx.TraceContext) {
		// The client already has the answer, so it is not refused, but
		// nothing keeps an answer nothing checked.
		logging.ComponentWarnEvent("extproc", "streamed_answer_not_kept", map[string]interface{}{
			"request_id": ctx.RequestID,
			"reason":     delegatedCredentialCode,
		})
		metrics.RecordCacheWriteSkipped(delegatedCredentialCode)
		r.recordUnscheduledResponseMemoryStore(ctx, "policy_blocked", delegatedCredentialCode, false)
	} else {
		if !ctx.LooperStreamingActive {
			r.updateResponseCache(ctx, encoded)
		}
		r.scheduleSemanticResponseMemoryStore(ctx, semanticResponse)
		r.persistResponseObject(ctx)
	}
	r.attachRouterReplayResponse(ctx, attachLooperTraceToReplaySnapshot(ctx, encoded), true)
}

func attachLooperTraceToReplaySnapshot(ctx *RequestContext, encoded []byte) []byte {
	if ctx == nil || !ctx.LooperStreamingActive || ctx.LooperExecutionTrace == nil || len(encoded) == 0 {
		return encoded
	}
	traceJSON, err := json.Marshal(ctx.LooperExecutionTrace)
	if err != nil || len(traceJSON) == 0 || string(traceJSON) == "null" {
		return encoded
	}
	field := "looper_trace"
	switch ctx.VSRSelectionMethod {
	case config.DecisionAlgorithmFusion:
		field = "fusion"
	case config.DecisionAlgorithmWorkflows:
		field = "flow"
	case config.DecisionAlgorithmReMoM:
		field = llmprotocol.RouterExtensionReMoM
	}
	return restoreLooperFieldJSON(encoded, traceJSON, field)
}

// reportStreamingAnswerEstimate debits a stream that carried no usage from its
// rate-limit budget, with the provider-calibrated estimate of the answer the
// stream reconstructed. The metrics stay unreported - nothing measured them -
// but a token budget must not treat the output as free.
func (r *OpenAIRouter) reportStreamingAnswerEstimate(ctx *RequestContext, response *llmprotocol.Response) int {
	if r == nil || ctx == nil || r.RateLimiter == nil || ctx.RateLimitCtx == nil || response == nil {
		return 0
	}
	bytes := 0
	for _, item := range response.Output {
		for _, content := range item.Content {
			bytes += len(content.Text)
		}
	}
	if bytes == 0 {
		return 0
	}
	tokens, _ := r.classifierForRequest(ctx).EstimateTokens(tokenCalibrationCategory(ctx), bytes)
	if tokens <= 0 {
		return 0
	}
	r.RateLimiter.Report(*ctx.RateLimitCtx, ratelimit.TokenUsage{OutputTokens: tokens, TotalTokens: tokens})
	return tokens
}

func (r *OpenAIRouter) reportSemanticStreamingUsage(
	ctx *RequestContext,
	completionLatency time.Duration,
	usage responseUsageMetrics,
) {
	if ctx == nil {
		return
	}
	pricing := r.sessionTurnPricing(ctx.RequestModel)
	if ctx.LooperStreamingActive {
		pricing = sessiontelemetry.TurnPricing{}
	}
	recordSessionTurnOutcome(ctx, usage, pricing)
	if usage.invalid {
		if r.recordInterruptedStreamUsage(ctx) {
			// Request finalization settles the partial charge.
			return
		}
		// The stream carried no usable usage, so the request is settled with
		// what it knows, as the buffered path does: skipping the report would
		// leave its output tokens out of a token budget. What it knows is an
		// estimate of the answer it reconstructed.
		r.updateRouterReplayUsageCost(ctx, r.buildReplayUsageCost(ctx, usage))
		r.reportStreamingAnswerEstimate(ctx, ctx.SemanticResponse)
		usage = responseUsageMetrics{}
	}
	totalTokens := responseUsageTotal(usage)
	if r.RateLimiter != nil && ctx.RateLimitCtx != nil {
		r.RateLimiter.Report(*ctx.RateLimitCtx, ratelimit.TokenUsage{
			InputTokens:  usage.promptTokens,
			OutputTokens: usage.completionTokens,
			TotalTokens:  totalTokens,
		})
	}
	if totalTokens > 0 {
		recordSessionTurn(ctx, usage, pricing)
	} else if responseUsageHasPricableBreakdown(usage) {
		endSessionHold(ctx, false) // the provider counted, and counted nothing
	}
	if ctx.RequestModel == "" {
		return
	}
	if !ctx.LooperStreamingActive {
		recordModelUsageTokens(ctx.RequestModel, usage)
		metrics.RecordModelWindowedRequest(
			ctx.RequestModel,
			completionLatency.Seconds(),
			int64(usage.promptTokens),
			int64(usage.completionTokens),
		)
		if usage.completionTokens > 0 && completionLatency > 0 {
			timePerToken := completionLatency.Seconds() / float64(usage.completionTokens)
			metrics.RecordModelResponseDurationPerOutputToken(ctx.RequestModel, timePerToken)
			latency.UpdateTPOT(ctx.RequestModel, timePerToken)
		}
	}
	replayUsage := r.recordResponseCost(ctx, completionLatency, usage)
	r.settleRequestSpend(ctx, &replayUsage)
	r.updateRouterReplayUsageCost(ctx, replayUsage)
	r.observeRouterLearningUsageTelemetry(ctx, completionLatency, usage, replayUsage)
	r.keepPromptWarm(ctx, usage)
}
