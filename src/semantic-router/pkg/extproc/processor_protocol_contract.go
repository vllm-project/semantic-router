package extproc

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"

	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

func (r *OpenAIRouter) encodeSyntheticTextResponse(
	ctx *RequestContext,
	text string,
	streaming bool,
) ([]byte, string, *llmprotocol.Response, error) {
	if ctx == nil {
		return nil, "", nil, fmt.Errorf("request context is unavailable")
	}
	return r.encodeSyntheticResponse(ctx, syntheticTextResponse(ctx, text), streaming)
}

// encodeSyntheticResponse encodes an answer of the Router's own for the
// client, buffered or streamed.
func (r *OpenAIRouter) encodeSyntheticResponse(
	ctx *RequestContext,
	response *llmprotocol.Response,
	streaming bool,
) ([]byte, string, *llmprotocol.Response, error) {
	// A synthetic response terminates at the Router and is never sent to the
	// selected backend. Its wire contract therefore belongs exclusively to the
	// client-facing ingress protocol; TargetFormat must not leak into it.
	format := ctx.SourceFormat
	if format == "" {
		format = llmprotocol.OpenAIChatV1
	}
	engine, err := r.protocolEngine(ctx)
	if err != nil {
		return nil, "", nil, err
	}
	if !streaming {
		envelope := llmprotocol.Envelope{ResponseRender: responseObjectRender(ctx)}
		encoded, encodeErr := engine.EncodeResponse(format, *response, envelope)
		if encodeErr != nil {
			return nil, "", nil, encodeErr
		}
		ctx.SemanticResponse = response
		ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, encoded.Diagnostics...)
		return encoded.Body, "application/json", response, nil
	}
	body, diagnostics, err := engine.EncodeResponseStream(format, *response, llmprotocol.StreamContext{
		Context: ctx.TraceContext, Source: format, Target: format,
		Options:     clientStreamOptions(ctx),
		PublicModel: response.Model, ResponseID: response.ID,
		ResponseRender: responseObjectRender(ctx),
	})
	if err != nil {
		return nil, "", nil, err
	}
	ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, diagnostics...)
	ctx.SemanticResponse = response
	return body, "text/event-stream", response, nil
}

// syntheticTextResponse is a finished answer of the Router's own whose text
// is text, with no model call behind it.
func syntheticTextResponse(ctx *RequestContext, text string) *llmprotocol.Response {
	responseID := routerResponseID(ctx, "synthetic-response")
	return &llmprotocol.Response{
		Generation: 1,
		ID:         responseID,
		CreatedAt:  time.Now().UTC(),
		Model:      ctx.RequestModel,
		Output: []llmprotocol.OutputItem{{
			ID: llmprotocol.StableID(responseID, "0"), Role: llmprotocol.RoleAssistant,
			Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}},
		}},
		StopReason: llmprotocol.StopEndTurn,
		Usage:      authoritativeZeroUsage(),
	}
}

func authoritativeZeroUsage() llmprotocol.Usage {
	zero := int64(0)
	authoritative := func() llmprotocol.TokenCount {
		return llmprotocol.TokenCount{Value: &zero, Provenance: llmprotocol.UsageAuthoritative}
	}
	return llmprotocol.Usage{
		State:         llmprotocol.UsageAvailable,
		InputUncached: authoritative(), OutputOther: authoritative(),
		InputTotal: authoritative(), OutputTotal: authoritative(), Total: authoritative(),
	}
}

// protocolEngine is the codec for ctx's request, with the losses its
// entrypoint accepts. A nil ctx takes the global losses.
func (r *OpenAIRouter) protocolEngine(ctx *RequestContext) (*protocolcodec.Engine, error) {
	return r.protocolEngineForReply(ctx, "", nil)
}

// protocolEngineFor serves callers that hold only the registry and the
// accepted losses, such as detached work that must not capture the router.
// It keeps the strict unknown-fields contract: passthrough capture is a
// router-level decision that detached work must not make.
func protocolEngineFor(registry *protocolcodec.Registry, allowedLossyFields []string) (*protocolcodec.Engine, error) {
	if registry == nil {
		registry = protocolcodec.NewBuiltinRegistry()
	}
	policy := llmprotocol.DefaultPolicy()
	policy.AllowedLossyFields = allowedLossyFields
	return protocolcodec.NewEngine(registry, policy)
}

// protocolEngineForReply decodes a backend's reply to request, the request as
// the backend received it: vendor selects the backend's failure envelope, and
// the request's output limit is the one a tool-call stop may have reached.
func (r *OpenAIRouter) protocolEngineForReply(ctx *RequestContext, vendor llmprotocol.ResponseVendor, request *llmprotocol.Request) (*protocolcodec.Engine, error) {
	if r == nil {
		return nil, fmt.Errorf("protocol runtime is unavailable")
	}
	registry := r.ProtocolCodecs
	if registry == nil {
		registry = protocolcodec.NewBuiltinRegistry()
	}
	policy := llmprotocol.DefaultPolicy()
	policy.Limits.Tools = r.Config.EffectiveMaxToolsPerRequest()
	if r.Config != nil && r.Config.PreserveUnknownChatFields {
		policy.UnknownFields = llmprotocol.UnknownPreserveSameFormat
	}
	policy.ResponseVendor = vendor
	if request != nil && request.Sampling.MaxOutputTokens != nil && *request.Sampling.MaxOutputTokens > 0 {
		policy.RequestOutputLimit = *request.Sampling.MaxOutputTokens
	}
	if ctx != nil && ctx.responseGroundingRequest != nil {
		policy.SummarizedThinking = ctx.responseGroundingRequest.ReasoningDisplay == "summarized"
	}
	policy.AllowedLossyFields = r.acceptedLosses(ctx)
	if r.Config != nil {
		policy.AllowedRequestExtensions = r.Config.AllowRequestExtensionFields
	}
	return protocolcodec.NewEngine(registry, policy)
}

// protocolEngineForBackend permits extensions only for live provider responses.
func (r *OpenAIRouter) protocolEngineForBackend(ctx *RequestContext) (*protocolcodec.Engine, error) {
	var vendor llmprotocol.ResponseVendor
	var request *llmprotocol.Request
	if ctx != nil {
		vendor, request = ctx.ResponseVendor, ctx.SemanticRequest
	}
	return r.protocolEngineForReply(ctx, vendor, request)
}

// prepareProtocolRequest decodes every public wire format exactly once. The
// neutral request is the sole mutable request contract after this boundary.
func (r *OpenAIRouter) prepareProtocolRequest(
	body []byte,
	ctx *RequestContext,
) (*llmprotocol.Request, *ext_proc.ProcessingResponse) {
	if ctx.SourceFormat == "" {
		ctx.SourceFormat = llmprotocol.OpenAIChatV1
	}
	body = withAzureDeploymentModel(body, ctx.Headers[":path"])
	r.resolveIngressEntrypoint(body, ctx)
	engine, err := r.protocolEngine(ctx)
	if err != nil {
		return nil, r.createErrorResponse(503, "protocol runtime unavailable")
	}
	if ctx.LooperRequest {
		// Looper internal requests keep the closed field contract: decode
		// them with the strict engine so passthrough capture never replaces
		// the logprobs evidence extraction. A strict engine that cannot be
		// built fails closed rather than degrading to the loose policy.
		// AllowedLossyTranslation still applies: it is a separate, explicit
		// router setting the looper shares with every other decode path.
		var looperLossy []string
		if r.Config != nil {
			looperLossy = r.Config.AllowLossyTranslation
		}
		strictEngine, strictErr := protocolEngineFor(r.ProtocolCodecs, looperLossy)
		if strictErr != nil {
			return nil, r.createErrorResponse(503, "protocol runtime unavailable")
		}
		engine = strictEngine
	}
	request, envelope, diagnostics, err := decodeRequestWithLooperEvidence(engine, body, ctx)
	if err == nil {
		err = llmprotocol.RefuseUnansweredToolCalls(request)
	}
	if err == nil {
		err = r.refuseConversationChanges(ctx, request)
	}
	if err != nil {
		return nil, r.ingressDecodeErrorResponse(ctx, err)
	}
	// Admit the requested name before any observer, stored object or session
	// reads the request.
	if refused := r.clientAdmissionRefusal(ctx, request.Model); refused != nil {
		return nil, refused
	}
	if ctx.SourceFormat == llmprotocol.OpenAIResponsesV1 {
		state, stateErr := r.prepareResponseObjectState(ctx, request, body)
		if stateErr != nil {
			var protocolError *llmprotocol.ProtocolError
			if errors.As(stateErr, &protocolError) {
				return nil, r.responseObjectProtocolError(ctx, protocolError)
			}
			return nil, r.createErrorResponse(503, "retained response history is unavailable")
		}
		ctx.ResponseObjectState = state
		// Snapshot the request echo with the rest of the ingress state: the
		// envelope is replaced on later looper/retry paths, and a stored
		// response must keep the settings the client sent at creation.
		state.RequestEcho = append(json.RawMessage(nil), envelope.ResponseRender.RequestEcho...)
	}
	request.Trusted.SourceFormat = ctx.SourceFormat
	request.Trusted.CorrelationID = ctx.RequestID
	ctx.IngressBodyBytes = len(body)
	attachSemanticRequest(ctx, &request)
	observeAgentTurn(ctx, body, r.Config != nil && r.Config.RouterLearning.Protection.Identity.IgnoresBody())
	r.observeApprovalReview(ctx, body, &request)
	observeSessionTitleRequest(ctx, &request)
	ctx.RequestAutoStore = cloneBoolPtr(request.AutoStore)
	ctx.unstatedReasoningOutputLimit = unstatedReasoningOutputLimit(request)
	ctx.unstatedReasoningStopSequences = unstatedReasoningStopSequences(request)
	ctx.clientReasoningEffort = clientReasoningEffort(request)
	ctx.clientCarries = request.IncludeEncryptedReasoning || request.ReasoningMode != "" && request.ReasoningMode != llmprotocol.ReasoningModeDisabled
	ctx.ProtocolEnvelope = envelope
	// Neither the cache key nor the singleflight key includes opaque Chat
	// fields. Even a schema change can require a different answer.
	if r.Config != nil && r.Config.PreserveUnknownChatFields &&
		(len(envelope.RequestPassthrough) != 0 || llmprotocol.RequestCarriesMessagePassthrough(request)) {
		ctx.CacheReadBypass, ctx.CacheWriteBypass = true, true
	}
	ctx.ProtocolDiagnostics = append(llmprotocol.Diagnostics(nil), diagnostics...)
	ctx.ExpectStreamingResponse = ctx.ExpectStreamingResponse || request.Stream
	populateSessionTransitionFields(ctx)
	return &request, nil
}

// ingressDecodeErrorResponse is the single client-facing 400 for a public wire
// request the ingress codec rejected.
func (r *OpenAIRouter) ingressDecodeErrorResponse(ctx *RequestContext, err error) *ext_proc.ProcessingResponse {
	recordIngressProtocolError(ctx, err)
	var protocolError *llmprotocol.ProtocolError
	if errors.As(err, &protocolError) {
		copy := *protocolError
		ctx.ImmediateProtocolError = &copy
	}
	return r.createErrorResponse(400, "invalid inference request")
}

func (r *OpenAIRouter) responseObjectProtocolError(ctx *RequestContext, protocolError *llmprotocol.ProtocolError) *ext_proc.ProcessingResponse {
	ctx.ImmediateProtocolError = protocolError
	if protocolError.Category == llmprotocol.ErrorAuthentication {
		response := r.createErrorResponse(401, protocolError.Message)
		appendImmediateResponseHeader(response, "WWW-Authenticate", clientKeyChallenge)
		return response
	}
	return r.createErrorResponse(responseObjectStateHTTPStatus(protocolError), protocolError.Message)
}

func responseObjectStateHTTPStatus(protocolError *llmprotocol.ProtocolError) int {
	switch {
	case protocolError == nil:
		return 503
	case protocolError.Category == llmprotocol.ErrorNotFound:
		return 404
	case protocolError.Category == llmprotocol.ErrorUnsupportedFeature:
		return 400
	}
	return 503
}

func recordIngressProtocolError(ctx *RequestContext, err error) {
	model := ""
	if ctx != nil {
		model = ctx.RequestModel
	}
	reason := "invalid_request"
	var protocolError *llmprotocol.ProtocolError
	if errors.As(err, &protocolError) {
		switch protocolError.Code {
		case "body_limit", "duplicate_json_field", "invalid_json", "trailing_json":
			reason = "parse_error"
		}
	}
	metrics.RecordRequestError(model, reason)
	metrics.RecordModelRequest(model)
}

func (r *OpenAIRouter) encodeDispatchRequest(ctx *RequestContext) ([]byte, error) {
	if ctx == nil || ctx.SemanticRequest == nil {
		return nil, fmt.Errorf("neutral inference request is unavailable")
	}
	engine, err := r.protocolEngine(ctx)
	if err != nil {
		return nil, err
	}
	format := ctx.TargetFormat
	if format == "" {
		format = ctx.SourceFormat
	}
	if format == "" {
		format = llmprotocol.OpenAIChatV1
	}
	dispatchRequest := *ctx.SemanticRequest
	if ctx.structuredOutputPass != nil {
		// A model server holds the whole completion to the format, so the
		// tools are callable only without it.
		dispatchRequest.OutputFormat = llmprotocol.OutputFormat{}
		dispatchRequest.Generation++
	}
	model := ctx.backendModelForCandidate(ctx.RequestModel)
	if policyErr := r.applyPromptCachePolicy(&dispatchRequest, ctx, format, model); policyErr != nil {
		return nil, policyErr
	}
	dispatchRequest, projectionDiagnostics, err := r.projectRequestForBackendWithDiagnostics(ctx, dispatchRequest, model, format)
	if err != nil {
		return nil, err
	}
	requestBackendStreamUsage(format, &dispatchRequest)
	r.requestClientStore(ctx, format, &dispatchRequest)
	r.keepPromptCached(&dispatchRequest, ctx, format, model)
	defer projectionGuard(dispatchRequest)()
	encoded, err := engine.EncodeRequest(format, dispatchRequest, ctx.ProtocolEnvelope)
	if err != nil {
		return nil, err
	}
	appendRequestProjectionDiagnostics(ctx, projectionDiagnostics)
	ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, encoded.Diagnostics...)
	body, err := r.encodeKVHandoff(encoded.Body, format, ctx)
	if err != nil {
		return nil, err
	}
	body, err = encodeLooperEvidence(body, format, ctx)
	if err != nil {
		return nil, err
	}
	ctx.responseGroundingRequest = &dispatchRequest
	return body, nil
}

// appendUnheldDiagnostics adds the losses another encode of the request
// reports, past the copies the request already holds: two of the same loss
// still count as two.
func appendUnheldDiagnostics(ctx *RequestContext, diagnostics llmprotocol.Diagnostics) {
	type loss struct{ action, field, reason string }
	held := map[loss]int{}
	for _, seen := range ctx.ProtocolDiagnostics {
		held[loss{string(seen.Action), seen.Field, seen.Reason}]++
	}
	for _, diagnostic := range diagnostics {
		if key := (loss{string(diagnostic.Action), diagnostic.Field, diagnostic.Reason}); held[key] > 0 {
			held[key]--
			continue
		}
		ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, diagnostic)
	}
}

// requestBackendStreamUsage asks a Chat backend for the final usage chunk of
// a streamed call, whatever the client asked, so accounting observes
// authoritative tokens. Public stream rendering uses the original client
// preference retained in ctx.SemanticRequest.
func requestBackendStreamUsage(format llmprotocol.WireFormat, dispatchRequest *llmprotocol.Request) {
	if format != llmprotocol.OpenAIChatV1 || !dispatchRequest.Stream ||
		streamUsageAlreadyRequested(dispatchRequest.StreamOptions) {
		return
	}
	includeUsage := true
	dispatchRequest.StreamOptions.IncludeUsage = &includeUsage
	// Source bytes no longer describe the dispatch request, so retire the
	// replay claim on them. Without this the encoder forwards the original
	// client bytes and the forced flag never reaches the backend.
	dispatchRequest.Generation++
}

func streamUsageAlreadyRequested(options llmprotocol.StreamOptions) bool {
	return options.IncludeUsage != nil && *options.IncludeUsage
}

func clientStreamOptions(ctx *RequestContext) llmprotocol.StreamOptions {
	if ctx == nil || ctx.SemanticRequest == nil {
		return llmprotocol.StreamOptions{}
	}
	return ctx.SemanticRequest.StreamOptions
}

func (r *OpenAIRouter) decodeClientResponse(
	body []byte,
	ctx *RequestContext,
) (*llmprotocol.Response, error) {
	if ctx == nil {
		return nil, fmt.Errorf("request context is unavailable")
	}
	engine, err := r.protocolEngineForBackend(ctx)
	if err != nil {
		return nil, err
	}
	source, target := responseWireFormats(ctx)
	mutation := clientResponseMutationWithIDs(ctx, source,
		r.toolCallIDShortener(ctx, func() string { return ctx.VSRSelectedModel }), r.reasoningSealer(ctx, source, firstNonEmpty(ctx.VSRSelectedModel, ctx.RequestModel)))
	decoded, err := engine.TranslateResponse(source, target, body, mutation)
	if err != nil {
		return nil, err
	}
	ctx.SemanticResponse = &decoded.Response
	// A stream's replacement answer is recorded when stream settlement resumes.
	if !ctx.StreamingComplete {
		r.recordReasoningSigners(ctx, ctx.SemanticResponse, ctx.VSRSelectedModel)
		r.recordToolCallExtraContent(ctx, ctx.SemanticResponse, ctx.VSRSelectedModel)
	}
	r.recordLoopCalls(ctx, ctx.SemanticResponse)
	ctx.ResponseEnvelope = decoded.Envelope
	ctx.ResponseBodyNeedsRewrite = decoded.Envelope.ResponseReencodeRequired || len(decoded.Envelope.Response) > 0 && !bytes.Equal(decoded.Envelope.Response, body) ||
		decoded.Envelope.Generation != 0 && decoded.Response.Generation != decoded.Envelope.Generation // the mutation changed the reply
	ctx.ResponseUnknownFields = decoded.Envelope.UndeclaredMembers
	ctx.replyLosses = decoded.Diagnostics
	return ctx.SemanticResponse, nil
}

// decodeCachedClientResponse decodes the cache's public response contract.
// Cache partitions include the ingress protocol and cache writes persist the
// client-facing buffered body, so the selected backend format must not affect
// replay decoding.
func (r *OpenAIRouter) decodeCachedClientResponse(
	body []byte,
	ctx *RequestContext,
) (*llmprotocol.Response, error) {
	if ctx == nil {
		return nil, fmt.Errorf("request context is unavailable")
	}
	engine, err := r.protocolEngine(ctx)
	if err != nil {
		return nil, err
	}
	format := ctx.SourceFormat
	if format == "" {
		format = llmprotocol.OpenAIChatV1
	}
	decoded, err := engine.TranslateResponse(format, format, body, nil)
	if err != nil {
		return nil, err
	}
	ctx.SemanticResponse = &decoded.Response
	ctx.ResponseEnvelope = decoded.Envelope
	ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, decoded.Diagnostics...)
	return ctx.SemanticResponse, nil
}

func (r *OpenAIRouter) encodeClientResponse(
	response llmprotocol.Response,
	ctx *RequestContext,
) ([]byte, error) {
	return r.encodeClientResponseWithReplay(response, ctx, true)
}

// encodeCanonicalClientResponse renders the client wire from the neutral
// response without replaying the upstream bytes, which may carry members the
// wire contract does not declare.
func (r *OpenAIRouter) encodeCanonicalClientResponse(
	response llmprotocol.Response,
	ctx *RequestContext,
) ([]byte, error) {
	return r.encodeClientResponseWithReplay(response, ctx, false)
}

func (r *OpenAIRouter) encodeClientResponseWithReplay(
	response llmprotocol.Response,
	ctx *RequestContext,
	replay bool,
) ([]byte, error) {
	engine, err := r.protocolEngine(ctx)
	if err != nil {
		return nil, err
	}
	format := llmprotocol.OpenAIChatV1
	envelope := llmprotocol.Envelope{}
	if ctx != nil {
		if ctx.SourceFormat != "" {
			format = ctx.SourceFormat
		}
		envelope = ctx.ResponseEnvelope
		envelope.ResponseRender = responseObjectRender(ctx)
	}
	if !replay {
		// Cache entries must not carry request-specific backend metadata.
		envelope.ResponsePassthrough = nil
		envelope.ResponseReencodeRequired = true
	}
	encoded, err := engine.EncodeResponse(format, response, envelope)
	if err != nil {
		return nil, err
	}
	if ctx != nil {
		ctx.SemanticResponse = &encoded.Response
		appendReplyLosses(ctx, encoded.Diagnostics)
		// Encoding replayed the envelope's upstream bytes rather than
		// rendering them fresh from the neutral response when the body
		// matches what went in: a pristine forward, or an in-place patch such
		// as the answer separator trim, either of which can still carry
		// members the wire contract does not declare.
		ctx.ResponseClientBodyReplayed = replay && len(envelope.Response) > 0 && bytes.Equal(encoded.Body, envelope.Response)
	}
	return encoded.Body, nil
}

func requestWirePath(format llmprotocol.WireFormat) string {
	if format == llmprotocol.OpenAIImageEditsV1 {
		return imagesEditsPath
	}
	registry, err := modelcatalog.BuiltIn()
	if err != nil {
		return "/v1/chat/completions"
	}
	path, err := registry.ResolveProtocolOperationPath(requestWireProtocol(format), "create")
	if err == nil {
		return path
	}
	return "/v1/chat/completions"
}

func requestWireProtocol(format llmprotocol.WireFormat) string {
	switch format {
	case llmprotocol.OpenAIResponsesV1:
		return "openai/responses@1"
	case llmprotocol.AnthropicMessagesV1:
		return "anthropic/messages@1"
	case llmprotocol.OpenAIImagesV1:
		return "openai/images@1"
	case llmprotocol.OpenAIImageEditsV1:
		return "openai/image-edits@1"
	case llmprotocol.OpenAISpeechV1:
		return "openai/audio-speech@1"
	default:
		return "openai/chat-completions@1"
	}
}

//nolint:cyclop // Immediate responses exhaustively normalize the supported body and protocol combinations.
func (r *OpenAIRouter) encodeImmediateResponseForClient(
	response *ext_proc.ProcessingResponse,
	ctx *RequestContext,
) *ext_proc.ProcessingResponse {
	if response == nil || ctx == nil || ctx.ImmediateResponseEncoded {
		return response
	}
	immediate := response.GetImmediateResponse()
	if immediate == nil || len(immediate.Body) == 0 {
		return response
	}
	format := ctx.SourceFormat
	if format == "" {
		format = llmprotocol.OpenAIChatV1
	}
	engine, err := r.protocolEngine(ctx)
	if err != nil {
		return response
	}
	status := int(immediate.GetStatus().GetCode())
	if status >= 400 {
		protocolError := immediateProtocolError(status)
		if ctx.ImmediateProtocolError != nil {
			protocolError = ctx.ImmediateProtocolError
			logProtocolRejection(ctx, protocolError, status)
		}
		if body, encodeErr := engine.EncodeError(format, protocolError); encodeErr == nil {
			immediate.Body = body
			setImmediateContentType(immediate, "application/json")
			ctx.ImmediateResponseEncoded = true
		}
		return response
	}
	if ctx.SemanticRequest == nil {
		// Successful management/object endpoints are not inference responses and
		// therefore do not participate in the LLM wire matrix.
		ctx.ImmediateResponseEncoded = true
		return response
	}

	// Every successful short-circuit must be created from neutral semantics or
	// explicitly mark an object/management response as already encoded. Treat a
	// missed producer as an internal contract violation instead of guessing that
	// its body is Chat Completions.
	protocolError := llmprotocol.NewError(llmprotocol.ErrorInternal, "unencoded_response", "request failed", nil)
	if body, encodeErr := engine.EncodeError(format, protocolError); encodeErr == nil {
		immediate.Body = body
		if immediate.Status == nil {
			immediate.Status = &typev3.HttpStatus{}
		}
		immediate.Status.Code = typev3.StatusCode_InternalServerError
		setImmediateContentType(immediate, "application/json")
		ctx.ImmediateResponseEncoded = true
	}
	return response
}

func immediateProtocolError(status int) *llmprotocol.ProtocolError {
	category, code, message := llmprotocol.ErrorInternal, "request_failed", "request failed"
	switch status {
	case 400, 413, 415, 422:
		category, code, message = llmprotocol.ErrorInvalidRequest, "invalid_request", "invalid inference request"
	case 401:
		category, code, message = llmprotocol.ErrorAuthentication, "authentication_failed", "authentication failed"
	case 403:
		category, code, message = llmprotocol.ErrorPermission, "permission_denied", "permission denied"
	case 404:
		category, code, message = llmprotocol.ErrorNotFound, "not_found", "resource not found"
	case 405, 409:
		category, code, message = llmprotocol.ErrorConflict, "request_conflict", "request cannot be completed"
	case 429:
		category, code, message = llmprotocol.ErrorRateLimited, "rate_limited", "rate limit exceeded"
	case 504:
		category, code, message = llmprotocol.ErrorUpstreamTimeout, "request_timeout", "request timed out"
	case 502, 503:
		category, code, message = llmprotocol.ErrorUpstreamUnavailable, "upstream_unavailable", "model service unavailable"
	}
	return llmprotocol.NewError(category, code, message, nil)
}

func setImmediateContentType(response *ext_proc.ImmediateResponse, value string) {
	if response.Headers == nil {
		response.Headers = &ext_proc.HeaderMutation{}
	}
	for _, option := range response.Headers.SetHeaders {
		if option != nil && option.Header != nil && option.Header.Key == "content-type" {
			option.Header.Value = ""
			option.Header.RawValue = []byte(value)
			return
		}
	}
	response.Headers.SetHeaders = append(
		response.Headers.SetHeaders,
		newHeaderValueOption("content-type", value),
	)
}

// logProtocolRejection records why the Router refused a request. Every refusal
// that carries a protocol error leaves through encodeImmediateResponseForClient,
// and the client's error body is otherwise the only trace of a refusal before
// routing, which never reaches replay. Only the protocol error's own message
// is logged, never the request body.
func logProtocolRejection(ctx *RequestContext, protocolError *llmprotocol.ProtocolError, status int) {
	logging.ComponentWarnEvent("extproc", "protocol_request_rejected", map[string]interface{}{
		"request_id": ctx.RequestID,
		"model":      ctx.RequestModel,
		"status":     status,
		"code":       protocolError.Code,
		"category":   string(protocolError.Category),
		"message":    protocolError.Message,
	})
}
