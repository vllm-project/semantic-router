package protocolcodec

import (
	"errors"
	"fmt"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

type (
	RequestMutation        func(*llmprotocol.Request) error
	ResponseMutation       func(*llmprotocol.Response) error
	TransportErrorMutation func(*llmprotocol.TransportError) error
)

// ErrResponseUnchanged is what a ResponseMutation returns when it left the
// response as decoded, so that a same-format reply keeps its bytes.
var ErrResponseUnchanged = errors.New("response unchanged by its mutation")

type RequestResult struct {
	Request     llmprotocol.Request
	Envelope    llmprotocol.Envelope
	Body        []byte
	Diagnostics llmprotocol.Diagnostics
}

type ResponseResult struct {
	Response    llmprotocol.Response
	Envelope    llmprotocol.Envelope
	Body        []byte
	Diagnostics llmprotocol.Diagnostics
}

type TransportErrorResult struct {
	TransportError llmprotocol.TransportError
	Body           []byte
	Diagnostics    llmprotocol.Diagnostics
}

type Engine struct {
	registry *Registry
	policy   llmprotocol.Policy
}

func NewEngine(registry *Registry, policy llmprotocol.Policy) (*Engine, error) {
	if registry == nil || len(registry.codecs) == 0 {
		return nil, fmt.Errorf("codec registry is required")
	}
	if err := validatePolicy(policy); err != nil {
		return nil, err
	}
	return &Engine{registry: registry, policy: policy}, nil
}

func NewBuiltinEngine() *Engine {
	engine, err := NewEngine(NewBuiltinRegistry(), llmprotocol.DefaultPolicy())
	if err != nil {
		panic(err)
	}
	return engine
}

func (engine *Engine) Registry() *Registry {
	if engine == nil {
		return nil
	}
	return engine.registry
}

func (engine *Engine) DecodeRequest(format llmprotocol.WireFormat, body []byte) (llmprotocol.Request, llmprotocol.Envelope, llmprotocol.Diagnostics, error) {
	return engine.decodeRequest(format, body, engine.policy)
}

// DecodeRequestForMutation rejects wire fields that cannot survive neutral
// translation. Router ingress uses this contract because model selection and
// policy plugins necessarily mutate the request after decoding; accepting an
// opaque field there would guarantee that it is silently erased on dispatch.
func (engine *Engine) DecodeRequestForMutation(
	format llmprotocol.WireFormat,
	body []byte,
) (llmprotocol.Request, llmprotocol.Envelope, llmprotocol.Diagnostics, error) {
	return engine.decodeRequest(format, body, engine.translationDecodePolicy(format, format, true))
}

func (engine *Engine) decodeRequest(
	format llmprotocol.WireFormat,
	body []byte,
	policy llmprotocol.Policy,
) (llmprotocol.Request, llmprotocol.Envelope, llmprotocol.Diagnostics, error) {
	pair, err := engine.codec(format)
	if err != nil {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, err
	}
	captured, decodeBody, captureErr := captureRequestExtensions(format, body, policy)
	if captureErr != nil {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, captureErr
	}
	request, envelope, diagnostics, err := pair.buffered.DecodeRequest(decodeBody, policy)
	if err != nil {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, diagnostics, err
	}
	if len(captured) > 0 {
		request.ExtensionFields = captured
		request.ExtensionFieldsFormat = format
		restoreSourceEnvelope(policy, body, &envelope)
	}
	applyRequestSemanticDefaults(&request)
	llmprotocol.MarkDeferredToolLinks(&request)
	diagnostics = appendDiagnostics(diagnostics, closeTruncatedHistoryCalls(format, &request, engine.policy.Limits), engine.policy.Limits.Diagnostics)
	diagnostics = appendDiagnostics(diagnostics, llmprotocol.DropTranslatedSearches(&request), engine.policy.Limits.Diagnostics)
	if err := llmprotocol.ValidateRequest(request, engine.policy.Limits); err != nil {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, diagnostics, err
	}
	return request, envelope, diagnostics, nil
}

// closeTruncatedHistoryCalls accepts the calls an output limit cut at the end
// of an assistant turn in the request's history, as a client keeps a cut call
// the Router passed on. Every backend receives the members completed before
// the cut.
func closeTruncatedHistoryCalls(source llmprotocol.WireFormat, request *llmprotocol.Request, limits llmprotocol.Limits) llmprotocol.Diagnostics {
	if llmprotocol.CloseTruncatedHistoryCalls(request, limits.JSONDepth) == 0 {
		return nil
	}
	// The source bytes still carry the cut arguments.
	request.Generation++
	return llmprotocol.Diagnostics{{
		Source: source, Field: "tool_call.arguments", Action: llmprotocol.DiagnosticApproximated,
		Reason: "a tool call an output limit cut at the end of its assistant turn is sent with the members completed before the cut",
	}}
}

// applyRequestSemanticDefaults makes provider-documented defaults explicit in
// the neutral contract. Tool choice defaults to automatic selection whenever
// tools are present in all built-in request formats. Keeping that semantic fact
// in one place prevents routing plugins from behaving differently based on
// whether a client serialized the default explicitly.
func applyRequestSemanticDefaults(request *llmprotocol.Request) {
	if request != nil && (len(request.Tools) > 0 || request.ImageGeneration != nil) && request.ToolChoice.Mode == "" {
		request.ToolChoice.Mode = llmprotocol.ToolChoiceAuto
	}
}

// EncodeRequest validates and encodes an already-neutral request. Callers that
// mutate semantic state do not need to manufacture an intermediate wire body.
func (engine *Engine) EncodeRequest(format llmprotocol.WireFormat, request llmprotocol.Request, envelope llmprotocol.Envelope) (RequestResult, error) {
	pair, encodeRequestErr := engine.codec(format)
	if encodeRequestErr != nil {
		return RequestResult{Request: request, Envelope: envelope}, encodeRequestErr
	}
	if err := llmprotocol.ValidateRequest(request, engine.policy.Limits); err != nil {
		return RequestResult{Request: request, Envelope: envelope}, err
	}
	projected, projectionDiagnostics, err := projectConversationChanges(request, format, engine.policy)
	if err != nil {
		return RequestResult{Request: request, Envelope: envelope}, err
	}
	projected, cacheDiagnostics := llmprotocol.ProjectAnthropicCacheDirectives(projected, format)
	projectionDiagnostics = appendDiagnostics(projectionDiagnostics, cacheDiagnostics, engine.policy.Limits.Diagnostics)
	projected, verbosityDiagnostics := llmprotocol.ProjectTextVerbosity(projected, format)
	projectionDiagnostics = appendDiagnostics(projectionDiagnostics, verbosityDiagnostics, engine.policy.Limits.Diagnostics)
	projected, metadataDiagnostics := llmprotocol.ProjectResponsesMetadataForMessages(projected, format)
	projectionDiagnostics = appendDiagnostics(projectionDiagnostics, metadataDiagnostics, engine.policy.Limits.Diagnostics)
	projected, samplingDiagnostics := llmprotocol.ProjectSamplingForFormat(projected, pair.buffered.Capabilities(), format)
	projectionDiagnostics = appendDiagnostics(projectionDiagnostics, samplingDiagnostics, engine.policy.Limits.Diagnostics)
	projected, serverToolDiagnostics, err := llmprotocol.ProjectServerToolsForFormat(projected, format, engine.policy)
	if err != nil {
		return RequestResult{Request: projected, Envelope: envelope, Diagnostics: projectionDiagnostics}, err
	}
	projectionDiagnostics = appendDiagnostics(projectionDiagnostics, serverToolDiagnostics, engine.policy.Limits.Diagnostics)
	projected, citationDiagnostics := llmprotocol.ProjectCitationHistory(projected, format)
	projectionDiagnostics = appendDiagnostics(projectionDiagnostics, citationDiagnostics, engine.policy.Limits.Diagnostics)
	projected, reasoningDiagnostics := llmprotocol.ProjectUnsignedReasoning(projected, format)
	projectionDiagnostics = appendDiagnostics(projectionDiagnostics, reasoningDiagnostics, engine.policy.Limits.Diagnostics)
	if err := llmprotocol.RequireCapabilities(format, pair.buffered.Capabilities(), llmprotocol.RequiredCapabilities(projected)); err != nil {
		return RequestResult{Request: projected, Envelope: envelope, Diagnostics: projectionDiagnostics}, err
	}
	body, encodeDiagnostics, encodeRequestErr := pair.buffered.EncodeRequest(projected, envelope, engine.policy)
	diagnostics := appendDiagnostics(projectionDiagnostics, encodeDiagnostics, engine.policy.Limits.Diagnostics)
	if encodeRequestErr != nil {
		return RequestResult{Request: projected, Envelope: envelope, Body: body, Diagnostics: diagnostics}, encodeRequestErr
	}
	merged, extensionDiagnostics, mergeErr := mergeRequestExtensions(format, projected, envelope, body)
	diagnostics = appendDiagnostics(diagnostics, extensionDiagnostics, engine.policy.Limits.Diagnostics)
	if mergeErr != nil {
		return RequestResult{Request: projected, Envelope: envelope, Body: body, Diagnostics: diagnostics}, mergeErr
	}
	return RequestResult{Request: projected, Envelope: envelope, Body: merged, Diagnostics: diagnostics}, nil
}

// EncodeResponse validates and encodes an already-neutral response. Settlement
// retains the semantic response independently from client representation.
func (engine *Engine) EncodeResponse(format llmprotocol.WireFormat, response llmprotocol.Response, envelope llmprotocol.Envelope) (ResponseResult, error) {
	pair, encodeResponseErr := engine.codec(format)
	if encodeResponseErr != nil {
		return ResponseResult{Response: response, Envelope: envelope}, encodeResponseErr
	}
	if err := llmprotocol.ValidateResponse(response, engine.policy.Limits); err != nil {
		return ResponseResult{Response: response, Envelope: envelope}, err
	}
	diagnostics := engine.projectResponse(envelope.Format, format, pair.buffered.Capabilities(), &response)
	if err := llmprotocol.RequireCapabilities(format, pair.buffered.Capabilities(), llmprotocol.RequiredResponseCapabilities(response)); err != nil {
		return ResponseResult{Response: response, Envelope: envelope, Diagnostics: diagnostics}, err
	}
	body, encodeDiagnostics, encodeResponseErr := pair.buffered.EncodeResponse(response, envelope, engine.policy)
	diagnostics = appendDiagnostics(diagnostics, encodeDiagnostics, engine.policy.Limits.Diagnostics)
	return ResponseResult{Response: response, Envelope: envelope, Body: body, Diagnostics: diagnostics}, encodeResponseErr
}

func (engine *Engine) TranslateRequest(source, target llmprotocol.WireFormat, body []byte, mutate RequestMutation) (RequestResult, error) {
	decodePolicy := engine.translationDecodePolicy(source, target, mutate != nil)
	sourcePair, translateRequestErr := engine.codec(source)
	if translateRequestErr != nil {
		return RequestResult{}, translateRequestErr
	}
	captured, decodeBody, captureErr := captureRequestExtensions(source, body, engine.policy)
	if captureErr != nil {
		return RequestResult{}, captureErr
	}
	request, envelope, diagnostics, translateRequestErr := sourcePair.buffered.DecodeRequest(decodeBody, decodePolicy)
	if translateRequestErr != nil {
		return RequestResult{Diagnostics: diagnostics}, translateRequestErr
	}
	if len(captured) > 0 {
		request.ExtensionFields = captured
		request.ExtensionFieldsFormat = source
		restoreSourceEnvelope(engine.policy, body, &envelope)
	}
	applyRequestSemanticDefaults(&request)
	llmprotocol.MarkDeferredToolLinks(&request)
	diagnostics = appendDiagnostics(diagnostics, closeTruncatedHistoryCalls(source, &request, engine.policy.Limits), engine.policy.Limits.Diagnostics)
	diagnostics = appendDiagnostics(diagnostics, llmprotocol.DropTranslatedSearches(&request), engine.policy.Limits.Diagnostics)
	if err := llmprotocol.ValidateRequest(request, engine.policy.Limits); err != nil {
		return RequestResult{Request: request, Envelope: envelope, Diagnostics: diagnostics}, err
	}
	targetPair, translateRequestErr := engine.codec(target)
	if translateRequestErr != nil {
		return RequestResult{Request: request, Envelope: envelope, Diagnostics: diagnostics}, translateRequestErr
	}
	if mutate != nil {
		if err := mutate(&request); err != nil {
			return RequestResult{Request: request, Envelope: envelope, Diagnostics: diagnostics}, err
		}
		request.Generation++
	}
	if err := llmprotocol.ValidateRequest(request, engine.policy.Limits); err != nil {
		return RequestResult{Request: request, Envelope: envelope, Diagnostics: diagnostics}, err
	}
	request, projectionDiagnostics, translateRequestErr := projectConversationChanges(request, target, engine.policy)
	if translateRequestErr != nil {
		return RequestResult{Request: request, Envelope: envelope, Diagnostics: diagnostics}, translateRequestErr
	}
	diagnostics = appendDiagnostics(diagnostics, projectionDiagnostics, engine.policy.Limits.Diagnostics)
	request, projectionDiagnostics = llmprotocol.ProjectAnthropicCacheDirectives(request, target)
	diagnostics = appendDiagnostics(diagnostics, projectionDiagnostics, engine.policy.Limits.Diagnostics)
	request, projectionDiagnostics = llmprotocol.ProjectTextVerbosity(request, target)
	diagnostics = appendDiagnostics(diagnostics, projectionDiagnostics, engine.policy.Limits.Diagnostics)
	request, projectionDiagnostics = llmprotocol.ProjectResponsesMetadataForMessages(request, target)
	diagnostics = appendDiagnostics(diagnostics, projectionDiagnostics, engine.policy.Limits.Diagnostics)
	request, projectionDiagnostics = llmprotocol.ProjectSamplingForFormat(request, targetPair.buffered.Capabilities(), target)
	diagnostics = appendDiagnostics(diagnostics, projectionDiagnostics, engine.policy.Limits.Diagnostics)
	request, projectionDiagnostics, translateRequestErr = llmprotocol.ProjectServerToolsForFormat(request, target, engine.policy)
	if translateRequestErr != nil {
		return RequestResult{Request: request, Envelope: envelope, Diagnostics: diagnostics}, translateRequestErr
	}
	diagnostics = appendDiagnostics(diagnostics, projectionDiagnostics, engine.policy.Limits.Diagnostics)
	request, projectionDiagnostics = llmprotocol.ProjectCitationHistory(request, target)
	diagnostics = appendDiagnostics(diagnostics, projectionDiagnostics, engine.policy.Limits.Diagnostics)
	request, projectionDiagnostics = llmprotocol.ProjectUnsignedReasoning(request, target)
	diagnostics = appendDiagnostics(diagnostics, projectionDiagnostics, engine.policy.Limits.Diagnostics)
	if err := llmprotocol.RequireCapabilities(target, targetPair.buffered.Capabilities(), llmprotocol.RequiredCapabilities(request)); err != nil {
		return RequestResult{Request: request, Envelope: envelope, Diagnostics: diagnostics}, err
	}
	encoded, encodeDiagnostics, translateRequestErr := targetPair.buffered.EncodeRequest(request, envelope, engine.policy)
	diagnostics = appendDiagnostics(diagnostics, encodeDiagnostics, engine.policy.Limits.Diagnostics)
	if translateRequestErr != nil {
		return RequestResult{Request: request, Envelope: envelope, Body: encoded, Diagnostics: diagnostics}, translateRequestErr
	}
	merged, extensionDiagnostics, mergeErr := mergeRequestExtensions(target, request, envelope, encoded)
	diagnostics = appendDiagnostics(diagnostics, extensionDiagnostics, engine.policy.Limits.Diagnostics)
	if mergeErr != nil {
		return RequestResult{Request: request, Envelope: envelope, Body: encoded, Diagnostics: diagnostics}, mergeErr
	}
	return RequestResult{Request: request, Envelope: envelope, Body: merged, Diagnostics: diagnostics}, nil
}

func (engine *Engine) TranslateResponse(source, target llmprotocol.WireFormat, body []byte, mutate ResponseMutation) (ResponseResult, error) {
	sourcePair, translateResponseErr := engine.codec(source)
	if translateResponseErr != nil {
		return ResponseResult{}, translateResponseErr
	}
	decodePolicy := engine.translationDecodePolicy(source, target, mutate != nil)
	decodePolicy.ProviderStopSequences = engine.carriesMatchedStopSequence(target)
	response, envelope, diagnostics, translateResponseErr := sourcePair.buffered.DecodeResponse(body, decodePolicy)
	if translateResponseErr != nil {
		return ResponseResult{Diagnostics: diagnostics}, translateResponseErr
	}
	diagnostics = appendDiagnostics(diagnostics, engine.stopAtRequestOutputLimit(source, &response, &envelope), engine.policy.Limits.Diagnostics)
	diagnostics = appendDiagnostics(diagnostics, llmprotocol.ReconcileUsageTotals(&response.Usage), engine.policy.Limits.Diagnostics)
	if err := llmprotocol.ValidateResponse(response, engine.policy.Limits); err != nil {
		return ResponseResult{Response: response, Envelope: envelope, Diagnostics: diagnostics}, err
	}
	targetPair, translateResponseErr := engine.codec(target)
	if translateResponseErr != nil {
		return ResponseResult{Response: response, Envelope: envelope, Diagnostics: diagnostics}, translateResponseErr
	}
	trimDecodedAnswerSeparator(sourcePair.buffered, source == target, &response, &envelope)
	if mutate != nil {
		switch err := mutate(&response); {
		case errors.Is(err, ErrResponseUnchanged):
		case err != nil:
			return ResponseResult{Response: response, Envelope: envelope, Diagnostics: diagnostics}, err
		default:
			response.Generation++
		}
	}
	if err := llmprotocol.ValidateResponse(response, engine.policy.Limits); err != nil {
		return ResponseResult{Response: response, Envelope: envelope, Diagnostics: diagnostics}, err
	}
	diagnostics = appendDiagnostics(diagnostics,
		engine.projectResponse(source, target, targetPair.buffered.Capabilities(), &response), engine.policy.Limits.Diagnostics)
	if err := llmprotocol.RequireCapabilities(target, targetPair.buffered.Capabilities(), llmprotocol.RequiredResponseCapabilities(response)); err != nil {
		return ResponseResult{Response: response, Envelope: envelope, Diagnostics: diagnostics}, err
	}
	encoded, encodeDiagnostics, translateResponseErr := targetPair.buffered.EncodeResponse(response, envelope, engine.policy)
	diagnostics = appendDiagnostics(diagnostics, encodeDiagnostics, engine.policy.Limits.Diagnostics)
	return ResponseResult{Response: response, Envelope: envelope, Body: encoded, Diagnostics: diagnostics}, translateResponseErr
}

// projectResponse leaves out of a reply what the client's format has no place
// for, and reports each loss. Every way a reply leaves the Router goes through
// it: translated, or encoded from one the Router holds, such as a cached one,
// in one piece or as a stream.
func (engine *Engine) projectResponse(
	source, target llmprotocol.WireFormat,
	capabilities llmprotocol.CapabilitySet,
	response *llmprotocol.Response,
) llmprotocol.Diagnostics {
	var diagnostics llmprotocol.Diagnostics
	if !engine.carriesMatchedStopSequence(target) {
		diagnostics = appendDiagnostics(diagnostics, projectMatchedStopSequence(source, target, response), engine.policy.Limits.Diagnostics)
	}
	for _, losses := range []llmprotocol.Diagnostics{
		projectReasoningContinuity(source, target, capabilities, response),
		projectReasoningSignature(engine.policy, source, target, capabilities, response),
		projectToolCallNamespaces(source, target, response),
	} {
		diagnostics = appendDiagnostics(diagnostics, losses, engine.policy.Limits.Diagnostics)
	}
	return diagnostics
}

// projectMatchedStopSequence drops a matched stop sequence the client format
// cannot carry, projecting the terminal to the generic stop it can represent
// instead of failing the whole reply. SourceStopReason keeps the provider's
// terminal and the drop is diagnosed, so the loss is never silent; targets
// that carry CapabilityMatchedStopSequence keep the exact terminal.
func projectMatchedStopSequence(
	source, target llmprotocol.WireFormat,
	response *llmprotocol.Response,
) llmprotocol.Diagnostics {
	stopReason, diagnostics := projectedMatchedStop(source, target, response.StopReason, response.MatchedStopSequence)
	if len(diagnostics) == 0 {
		return nil
	}
	response.StopReason = stopReason
	response.MatchedStopSequence = ""
	return diagnostics
}

// projectMatchedStopSequenceEvent is the streaming counterpart of
// projectMatchedStopSequence: it rewrites the completion event before the
// capability gate, so a stream that ends on a stop sequence finishes with the
// client's success terminal instead of an error frame after its content.
func projectMatchedStopSequenceEvent(
	source, target llmprotocol.WireFormat,
	event *llmprotocol.Event,
) llmprotocol.Diagnostics {
	stopReason, diagnostics := projectedMatchedStop(source, target, event.StopReason, event.MatchedStopSequence)
	if len(diagnostics) == 0 {
		return nil
	}
	event.StopReason = stopReason
	event.MatchedStopSequence = ""
	return diagnostics
}

// projectedMatchedStop is the shared projection core for the buffered and
// streaming matched-stop rewrites: a terminal that ends on a matched stop
// sequence projects to the generic stop with a drop diagnostic, and anything
// else comes back untouched. Keeping the condition and the diagnostic in one
// place is what stops the buffered and stream paths from drifting apart.
func projectedMatchedStop(
	source, target llmprotocol.WireFormat,
	stopReason llmprotocol.StopReason,
	matched string,
) (llmprotocol.StopReason, llmprotocol.Diagnostics) {
	if stopReason != llmprotocol.StopSequence || matched == "" {
		return stopReason, nil
	}
	return llmprotocol.StopEndTurn, llmprotocol.Diagnostics{{
		Source: source, Target: target,
		Field:  "matched_stop_sequence",
		Action: llmprotocol.DiagnosticDropped,
		Reason: "matched stop sequence has no representation in the client format; the terminal projects to the generic stop",
	}}
}

// TranslateTransportError translates an HTTP non-2xx body through the neutral
// error contract. It intentionally does not use DecodeResponse: a failed model
// Response resource and an API transport error are different wire objects.
func (engine *Engine) TranslateTransportError(
	source,
	target llmprotocol.WireFormat,
	body []byte,
	mutate TransportErrorMutation,
) (TransportErrorResult, error) {
	sourcePair, err := engine.codec(source)
	if err != nil {
		return TransportErrorResult{}, err
	}
	decodePolicy := engine.policy
	decodePolicy.UnknownFields = llmprotocol.UnknownReject
	decodePolicy.SourcePreservation = llmprotocol.SourceDisabled
	transportError, diagnostics, err := decodeTransportError(sourcePair.buffered, body, decodePolicy)
	if err != nil {
		return TransportErrorResult{Diagnostics: diagnostics}, err
	}
	if validationErr := llmprotocol.ValidateTransportError(transportError, engine.policy.Limits); validationErr != nil {
		return TransportErrorResult{TransportError: transportError, Diagnostics: diagnostics}, validationErr
	}
	targetPair, err := engine.codec(target)
	if err != nil {
		return TransportErrorResult{TransportError: transportError, Diagnostics: diagnostics}, err
	}
	if mutate != nil {
		if mutationErr := mutate(&transportError); mutationErr != nil {
			return TransportErrorResult{TransportError: transportError, Diagnostics: diagnostics}, mutationErr
		}
	}
	if validationErr := llmprotocol.ValidateTransportError(transportError, engine.policy.Limits); validationErr != nil {
		return TransportErrorResult{TransportError: transportError, Diagnostics: diagnostics}, validationErr
	}
	return TransportErrorResult{
		TransportError: transportError,
		Body:           targetPair.buffered.EncodeTransportError(transportError),
		Diagnostics:    diagnostics,
	}, nil
}

// DecodeTransportError decodes a provider-native HTTP error body without
// conflating it with a failed model response resource. It is the symmetric
// ingress operation for EncodeTransportError and uses the strict provider
// boundary regardless of same-format source preservation policy.
func (engine *Engine) DecodeTransportError(
	format llmprotocol.WireFormat,
	body []byte,
) (llmprotocol.TransportError, llmprotocol.Diagnostics, error) {
	pair, err := engine.codec(format)
	if err != nil {
		return llmprotocol.TransportError{}, nil, err
	}
	decodePolicy := engine.policy
	decodePolicy.UnknownFields = llmprotocol.UnknownReject
	decodePolicy.SourcePreservation = llmprotocol.SourceDisabled
	transportError, diagnostics, err := decodeTransportError(pair.buffered, body, decodePolicy)
	if err != nil {
		return llmprotocol.TransportError{}, diagnostics, err
	}
	if err := llmprotocol.ValidateTransportError(transportError, engine.policy.Limits); err != nil {
		return transportError, diagnostics, err
	}
	return transportError, diagnostics, nil
}

// Preserve-same-format is legal only for byte-identical replay. Once a
// translation crosses formats or a semantic mutation is possible, decoding is
// strict so an unknown field can never disappear without an explicit error.
func (engine *Engine) translationDecodePolicy(source, target llmprotocol.WireFormat, mutated bool) llmprotocol.Policy {
	policy := engine.policy
	if policy.UnknownFields == llmprotocol.UnknownPreserveSameFormat && (source != target || mutated) {
		policy.UnknownFields = llmprotocol.UnknownReject
		policy.SourcePreservation = llmprotocol.SourceDisabled
	}
	return policy
}

func (engine *Engine) carriesMatchedStopSequence(target llmprotocol.WireFormat) bool {
	pair, err := engine.codec(target)
	return err == nil && pair.buffered.Capabilities().Supports(llmprotocol.CapabilityMatchedStopSequence)
}

func (engine *Engine) EncodeError(format llmprotocol.WireFormat, protocolError *llmprotocol.ProtocolError) ([]byte, error) {
	if protocolError == nil {
		protocolError = llmprotocol.NewError(llmprotocol.ErrorInternal, "internal", "request failed", nil)
	}
	return engine.EncodeTransportError(format, llmprotocol.TransportError{Error: protocolError})
}

func (engine *Engine) EncodeTransportError(
	format llmprotocol.WireFormat,
	transportError llmprotocol.TransportError,
) ([]byte, error) {
	pair, err := engine.codec(format)
	if err != nil {
		return nil, err
	}
	if err := llmprotocol.ValidateTransportError(transportError, engine.policy.Limits); err != nil {
		return nil, err
	}
	return pair.buffered.EncodeTransportError(transportError), nil
}

func (engine *Engine) NewStream(source, target llmprotocol.WireFormat, context llmprotocol.StreamContext) (*StreamEngine, error) {
	return engine.NewStreamWithMutation(source, target, context, nil)
}

// StreamEventMutation applies request-scoped policy to decoded neutral events
// before they reach a public wire encoder. Returning ErrOmitStreamEvent removes
// an event from public output and from the accepted semantic event stream.
// It cannot observe provider bytes or HTTP headers.
type StreamEventMutation func(*llmprotocol.Event) error

var ErrOmitStreamEvent = errors.New("omit neutral stream event")

func (engine *Engine) NewStreamWithMutation(
	source,
	target llmprotocol.WireFormat,
	context llmprotocol.StreamContext,
	mutation StreamEventMutation,
) (*StreamEngine, error) {
	sourcePair, err := engine.codec(source)
	if err != nil {
		return nil, err
	}
	targetPair, err := engine.codec(target)
	if err != nil {
		return nil, err
	}
	for _, side := range []struct {
		format llmprotocol.WireFormat
		pair   codecPair
	}{{source, sourcePair}, {target, targetPair}} {
		if !side.pair.buffered.Capabilities().Supports(llmprotocol.CapabilityStreaming) {
			return nil, llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "streaming_unsupported",
				fmt.Sprintf("the %s API does not stream", side.format.APIName()), nil)
		}
	}
	context.Source = source
	context.Target = target
	streamPolicy := engine.strictStreamPolicy()
	streamPolicy.ProviderStopSequences = engine.carriesMatchedStopSequence(target)
	return &StreamEngine{
		decoder:            sourcePair.stream.NewDecoder(context, streamPolicy),
		encoder:            targetPair.stream.NewEncoder(context, streamPolicy),
		mutation:           mutation,
		sourceFormat:       source,
		targetFormat:       target,
		targetCapabilities: targetPair.buffered.Capabilities(),
		maxDiagnostics:     engine.policy.Limits.Diagnostics,
		dropsSignatures: !targetPair.buffered.Capabilities().Supports(llmprotocol.CapabilityReasoningSignature) &&
			slices.Contains(engine.policy.AllowedLossyFields, llmprotocol.LossyFieldReasoningSignature),
	}, nil
}

// Streams are always decoded into neutral events before re-encoding or
// accumulation. Unlike buffered same-format envelopes, they have no complete
// byte-for-byte replay path, so accepting unknown fields would silently drop
// provider semantics.
func (engine *Engine) strictStreamPolicy() llmprotocol.Policy {
	policy := engine.policy
	if policy.UnknownFields == llmprotocol.UnknownPreserveSameFormat {
		policy.UnknownFields = llmprotocol.UnknownReject
		policy.SourcePreservation = llmprotocol.SourceDisabled
	}
	return policy
}

// EventStreamEncoder renders router-produced semantic events directly into a
// public wire format. Synthetic responses never need to manufacture a Chat SSE
// body merely to feed it back through a decoder.
type EventStreamEncoder struct {
	encoder      llmprotocol.StreamEncoder
	format       llmprotocol.WireFormat
	capabilities llmprotocol.CapabilitySet
	terminal     bool
	finalized    bool
	failure      error
}

func (engine *Engine) NewEventStreamEncoder(
	format llmprotocol.WireFormat,
	context llmprotocol.StreamContext,
) (*EventStreamEncoder, error) {
	pair, err := engine.codec(format)
	if err != nil {
		return nil, err
	}
	if !pair.buffered.Capabilities().Supports(llmprotocol.CapabilityStreaming) {
		return nil, llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"streaming_unsupported",
			fmt.Sprintf("the %s API does not stream", format.APIName()),
			nil,
		)
	}
	context.Source = format
	context.Target = format
	return &EventStreamEncoder{
		encoder: pair.stream.NewEncoder(context, engine.policy),
		format:  format, capabilities: pair.buffered.Capabilities(),
	}, nil
}

func (stream *EventStreamEncoder) Push(
	event llmprotocol.Event,
) ([][]byte, llmprotocol.Diagnostics, error) {
	if stream == nil || stream.encoder == nil {
		return nil, nil, fmt.Errorf("event stream encoder is unavailable")
	}
	if stream.finalized || stream.terminal {
		if stream.failure != nil {
			return nil, nil, stream.failure
		}
		return nil, nil, llmprotocol.NewError(
			llmprotocol.ErrorConflict,
			"stream_terminal",
			"stream is already terminal",
			nil,
		)
	}
	if err := llmprotocol.RequireCapabilities(
		stream.format,
		stream.capabilities,
		llmprotocol.RequiredEventCapabilities(event),
	); err != nil {
		stream.failure = err
		stream.terminal = true
		return nil, nil, err
	}
	frames, diagnostics, err := stream.encoder.Push(event)
	if err != nil {
		stream.failure = err
		stream.terminal = true
		return frames, diagnostics, err
	}
	if event.Type == llmprotocol.EventResponseCompleted || event.Type == llmprotocol.EventResponseFailed {
		stream.terminal = true
	}
	return frames, diagnostics, nil
}

func (stream *EventStreamEncoder) Finalize(
	reason error,
) ([][]byte, llmprotocol.Diagnostics, error) {
	if stream == nil || stream.encoder == nil {
		return nil, nil, fmt.Errorf("event stream encoder is unavailable")
	}
	if stream.finalized {
		return nil, nil, nil
	}
	stream.finalized = true
	if stream.failure != nil {
		reason = stream.failure
	}
	if !stream.terminal && reason == nil {
		reason = fmt.Errorf("semantic event stream ended without a terminal event")
	}
	return stream.encoder.Finalize(reason)
}

func (engine *Engine) codec(format llmprotocol.WireFormat) (codecPair, error) {
	if engine == nil || engine.registry == nil {
		return codecPair{}, fmt.Errorf("protocol codec engine is unavailable")
	}
	pair, ok := engine.registry.resolve(format)
	if !ok {
		return codecPair{}, llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature, "wire_format_unavailable",
			fmt.Sprintf("the Router does not serve the %s API", format.APIName()), nil,
		)
	}
	return pair, nil
}

func validatePolicy(policy llmprotocol.Policy) error {
	if policy.UnknownFields != llmprotocol.UnknownReject && policy.UnknownFields != llmprotocol.UnknownPreserveSameFormat {
		return fmt.Errorf("unknown-field policy is invalid")
	}
	if policy.LossyFeatures != llmprotocol.LossyReject && policy.LossyFeatures != llmprotocol.LossyAllowWithDiagnostic {
		return fmt.Errorf("lossy-feature policy is invalid")
	}
	if policy.MissingStableIDs != llmprotocol.MissingIDReject && policy.MissingStableIDs != llmprotocol.MissingIDGenerateStable {
		return fmt.Errorf("missing-ID policy is invalid")
	}
	if policy.SourcePreservation != llmprotocol.SourceDisabled && policy.SourcePreservation != llmprotocol.SourceBoundedSameFormat {
		return fmt.Errorf("source-preservation policy is invalid")
	}
	if policy.ResponseVendor != "" && policy.ResponseVendor != llmprotocol.ResponseVendorCloudflare &&
		policy.ResponseVendor != llmprotocol.ResponseVendorSnowflake &&
		policy.ResponseVendor != llmprotocol.ResponseVendorOpenRouter {
		return fmt.Errorf("response-vendor policy is invalid")
	}
	if !positiveProtocolLimits(policy.Limits) {
		return fmt.Errorf("protocol limits must be positive")
	}
	if policy.RequestOutputLimit < 0 {
		return fmt.Errorf("request output limit must not be negative")
	}
	return nil
}

func positiveProtocolLimits(limits llmprotocol.Limits) bool {
	values := []int{
		limits.BodyBytes, limits.SourceEnvelopeBytes, limits.ModelBytes,
		limits.Instructions, limits.Messages, limits.Candidates, limits.Alternatives,
		limits.OutputItems, limits.ContentBlocks, limits.Citations,
		limits.CitationURLBytes, limits.CitationTitleBytes, limits.JSONDepth,
		limits.ToolResultDepth, limits.Tools, limits.ToolNameBytes,
		limits.ToolDescriptionBytes, limits.IdentifierBytes, limits.ToolCallIDBytes, limits.SchemaBytes,
		limits.MetadataBytes, limits.MetadataEntries, limits.MetadataKeyBytes,
		limits.MetadataValueBytes, limits.ToolArgumentsBytes, limits.ReasoningEffortBytes,
		limits.StopSequences, limits.StopBytes, limits.LogitBiasEntries, limits.TextBytes,
		limits.MediaReferenceBytes, limits.MediaDataBytes, limits.SSEFrameBytes,
		limits.UnfinishedArguments, limits.Events, limits.Diagnostics,
		limits.RequestExtensionBytes, limits.RequestExtensionMembers,
	}
	for _, value := range values {
		if value <= 0 {
			return false
		}
	}
	return true
}

func appendDiagnostics(left, right llmprotocol.Diagnostics, limit int) llmprotocol.Diagnostics {
	result := append(append(llmprotocol.Diagnostics(nil), left...), right...)
	if limit > 0 && len(result) > limit {
		result = append(result[:limit-1], llmprotocol.Diagnostic{
			Field: "diagnostics", Action: llmprotocol.DiagnosticTruncated,
			Reason: "additional fidelity diagnostics were truncated",
		})
	}
	return result
}

type StreamEngine struct {
	decoder            llmprotocol.StreamDecoder
	encoder            llmprotocol.StreamEncoder
	mutation           StreamEventMutation
	sourceFormat       llmprotocol.WireFormat
	targetFormat       llmprotocol.WireFormat
	targetCapabilities llmprotocol.CapabilitySet
	maxDiagnostics     int
	terminal           bool
	finalized          bool
	failure            error
	pendingCompletion  *llmprotocol.Event
	answerSeparator    answerSeparator
	// continuityDropped reports the continuity drop once per stream.
	continuityDropped bool
	// dropsSignatures says that the operator accepts the loss of reasoning
	// signatures for this client, and redacted is the item left out over it.
	dropsSignatures bool
	redacted        map[int]bool
	// reconciledUsage reports each reconciled usage total field once per stream.
	reconciledUsage map[string]bool
}

func (engine *StreamEngine) Push(frame []byte) ([][]byte, []llmprotocol.Event, llmprotocol.Diagnostics, error) {
	if err := engine.validatePushState(); err != nil {
		return nil, nil, nil, err
	}
	events, diagnostics, decodeErr := engine.decoder.Push(frame)
	if decodeErr != nil {
		events = suppressSuccessfulTerminal(events)
		engine.pendingCompletion = nil
	} else {
		events = engine.deferSuccessfulTerminal(events)
	}
	frames, acceptedEvents, diagnostics, encodeErr := engine.encodeEvents(events, diagnostics)
	if encodeErr != nil {
		engine.poison(encodeErr)
		return frames, acceptedEvents, diagnostics, encodeErr
	}
	// A transport read may contain several complete SSE frames followed by a
	// malformed one. The decoder deliberately returns the valid semantic prefix
	// together with the trailing error; encode that prefix before surfacing the
	// error so network chunk coalescing cannot erase already accepted output.
	if decodeErr != nil {
		engine.poison(decodeErr)
		return frames, acceptedEvents, diagnostics, decodeErr
	}
	return frames, acceptedEvents, diagnostics, nil
}

// HasPendingContent reports provider content that the decoder has accepted
// but not emitted as events yet. It is available after a successful Push and
// does not change event delivery or order.
func (engine *StreamEngine) HasPendingContent() bool {
	decoder, ok := engine.decoder.(interface{ hasPendingContent() bool })
	return ok && decoder.hasPendingContent()
}

// ObservedProviderModel returns the model identity decoded from the provider's
// wire stream. It remains distinct from the public model projected onto events.
func (engine *StreamEngine) ObservedProviderModel() string {
	if engine == nil || engine.decoder == nil {
		return ""
	}
	decoder, ok := engine.decoder.(interface{ observedProviderModel() string })
	if !ok {
		return ""
	}
	return decoder.observedProviderModel()
}

func (engine *StreamEngine) validatePushState() error {
	if engine == nil || engine.decoder == nil || engine.encoder == nil {
		return fmt.Errorf("stream codec engine is unavailable")
	}
	if !engine.terminal {
		return nil
	}
	if engine.failure != nil {
		return engine.failure
	}
	return llmprotocol.NewError(llmprotocol.ErrorConflict, "stream_terminal", "stream is already terminal", nil)
}

func (engine *StreamEngine) encodeEvents(
	events []llmprotocol.Event,
	diagnostics llmprotocol.Diagnostics,
) ([][]byte, []llmprotocol.Event, llmprotocol.Diagnostics, error) {
	frames := make([][]byte, 0, len(events))
	accepted := make([]llmprotocol.Event, 0, len(events))
	for index := range events {
		eventDiagnostics, err := engine.prepareEvent(&events[index])
		diagnostics = appendDiagnostics(diagnostics, eventDiagnostics, engine.maxDiagnostics)
		if errors.Is(err, ErrOmitStreamEvent) {
			continue
		} else if err != nil {
			return frames, accepted, diagnostics, err
		}
		encoded, encoderDiagnostics, err := engine.encoder.Push(events[index])
		diagnostics = appendDiagnostics(diagnostics, encoderDiagnostics, engine.maxDiagnostics)
		if err != nil {
			return frames, accepted, diagnostics, err
		}
		frames = append(frames, encoded...)
		accepted = append(accepted, events[index])
		engine.recordTerminalEvent(events[index])
	}
	return frames, accepted, diagnostics, nil
}

func (engine *StreamEngine) prepareEvent(event *llmprotocol.Event) (llmprotocol.Diagnostics, error) {
	// The separator is judged before request policy can hide the reasoning.
	if err := engine.answerSeparator.trimEvent(event); err != nil {
		return nil, err
	}
	diagnostics := engine.reconcileUsage(event)
	if engine.mutation != nil {
		if err := engine.mutation(event); err != nil {
			return diagnostics, err
		}
	}
	if !engine.targetCapabilities.Supports(llmprotocol.CapabilityMatchedStopSequence) {
		diagnostics = append(diagnostics, projectMatchedStopSequenceEvent(engine.sourceFormat, engine.targetFormat, event)...)
	}
	if dropped, omitted := engine.omitRedactedReasoning(event); omitted {
		return append(diagnostics, dropped...), ErrOmitStreamEvent
	}
	if err := projectReasoningContinuityEvent(engine.targetFormat, engine.targetCapabilities, *event); err != nil {
		if !engine.continuityDropped {
			engine.continuityDropped = true
			diagnostics = append(diagnostics, reasoningContinuityDropped(engine.sourceFormat, engine.targetFormat)...)
		}
		return diagnostics, err
	}
	return diagnostics, llmprotocol.RequireCapabilities(
		engine.targetFormat,
		engine.targetCapabilities,
		llmprotocol.RequiredEventCapabilities(*event),
	)
}

func (engine *StreamEngine) reconcileUsage(event *llmprotocol.Event) llmprotocol.Diagnostics {
	if event.Usage == nil {
		return nil
	}
	usage := *event.Usage
	reconciled := llmprotocol.ReconcileUsageTotals(&usage)
	if len(reconciled) == 0 {
		return nil
	}
	event.Usage = &usage
	var diagnostics llmprotocol.Diagnostics
	for _, diagnostic := range reconciled {
		if engine.reconciledUsage[diagnostic.Field] {
			continue
		}
		if engine.reconciledUsage == nil {
			engine.reconciledUsage = make(map[string]bool, 2)
		}
		engine.reconciledUsage[diagnostic.Field] = true
		diagnostics = append(diagnostics, diagnostic)
	}
	return diagnostics
}

func (engine *StreamEngine) recordTerminalEvent(event llmprotocol.Event) {
	if event.Type == llmprotocol.EventResponseCompleted || event.Type == llmprotocol.EventResponseFailed {
		engine.terminal = true
	}
}

func suppressSuccessfulTerminal(events []llmprotocol.Event) []llmprotocol.Event {
	result := events[:0]
	for _, event := range events {
		if event.Type != llmprotocol.EventResponseCompleted {
			result = append(result, event)
		}
	}
	return result
}

// A provider's semantic success event is held until the HTTP body reaches a
// clean end-of-stream. Otherwise a terminal frame followed by a malformed
// unterminated fragment in a later transport read could publish success before
// the codec has had an opportunity to validate the trailing bytes.
func (engine *StreamEngine) deferSuccessfulTerminal(events []llmprotocol.Event) []llmprotocol.Event {
	result := events[:0]
	for index := range events {
		if events[index].Type != llmprotocol.EventResponseCompleted {
			result = append(result, events[index])
			continue
		}
		completion := events[index]
		engine.pendingCompletion = &completion
	}
	return result
}

func (engine *StreamEngine) poison(err error) {
	if err == nil {
		return
	}
	if engine.failure == nil {
		engine.failure = err
	}
	engine.pendingCompletion = nil
	engine.terminal = true
}

func (engine *StreamEngine) Finalize(reason error) ([][]byte, []llmprotocol.Event, llmprotocol.Diagnostics, error) {
	if engine == nil || engine.decoder == nil || engine.encoder == nil {
		return nil, nil, nil, fmt.Errorf("stream codec engine is unavailable")
	}
	if engine.finalized {
		return nil, nil, nil, nil
	}
	engine.finalized = true
	finalization := engine.prepareFinalization(reason)
	frames, acceptedEvents, diagnostics, eventErr := engine.encodeEvents(
		finalization.events,
		finalization.diagnostics,
	)
	if eventErr != nil {
		return engine.finalizeFailure(frames, acceptedEvents, diagnostics, eventErr)
	}
	encoded, encodeDiagnostics, encodeErr := engine.encoder.Finalize(finalization.terminalReason)
	diagnostics = appendDiagnostics(diagnostics, encodeDiagnostics, engine.maxDiagnostics)
	engine.terminal = true
	if encodeErr == nil {
		frames = append(frames, encoded...)
	}
	if finalization.decodeErr != nil {
		return frames, acceptedEvents, diagnostics, finalization.resultError()
	}
	return frames, acceptedEvents, diagnostics, encodeErr
}

type streamFinalization struct {
	events         []llmprotocol.Event
	diagnostics    llmprotocol.Diagnostics
	terminalReason error
	decodeErr      error
	firstFailure   error
}

func (engine *StreamEngine) prepareFinalization(reason error) streamFinalization {
	firstFailure := engine.failure
	if firstFailure != nil {
		reason = firstFailure
	}
	events, diagnostics, decodeErr := engine.decoder.Finalize(reason)
	result := streamFinalization{
		events: events, diagnostics: diagnostics, terminalReason: reason,
		decodeErr: decodeErr, firstFailure: firstFailure,
	}
	switch {
	case decodeErr != nil:
		result.events = suppressSuccessfulTerminal(events)
		engine.pendingCompletion = nil
		result.terminalReason = decodeErr
		if firstFailure != nil {
			result.terminalReason = firstFailure
		}
	case reason != nil:
		result.events = engine.transportFailureEvents(events, reason)
	case engine.pendingCompletion != nil:
		result.events = append(events, *engine.pendingCompletion)
		engine.pendingCompletion = nil
	}
	return result
}

func (engine *StreamEngine) transportFailureEvents(
	events []llmprotocol.Event,
	reason error,
) []llmprotocol.Event {
	events = suppressSuccessfulTerminal(events)
	engine.pendingCompletion = nil
	if containsFailedTerminal(events) {
		return events
	}
	return append(events, llmprotocol.Event{
		Type:       llmprotocol.EventResponseFailed,
		StopReason: llmprotocol.StopError,
		Error:      streamFinalizationError(reason),
		Failure:    llmprotocol.FailureTransport,
	})
}

func (finalization streamFinalization) resultError() error {
	if finalization.firstFailure != nil {
		return finalization.firstFailure
	}
	return finalization.decodeErr
}

func containsFailedTerminal(events []llmprotocol.Event) bool {
	for _, event := range events {
		if event.Type == llmprotocol.EventResponseFailed {
			return true
		}
	}
	return false
}

func (engine *StreamEngine) finalizeFailure(
	frames [][]byte,
	events []llmprotocol.Event,
	diagnostics llmprotocol.Diagnostics,
	cause error,
) ([][]byte, []llmprotocol.Event, llmprotocol.Diagnostics, error) {
	engine.poison(cause)
	encoded, finalDiagnostics, finalizeErr := engine.encoder.Finalize(cause)
	diagnostics = appendDiagnostics(diagnostics, finalDiagnostics, engine.maxDiagnostics)
	if finalizeErr != nil {
		return frames, events, diagnostics, finalizeErr
	}
	frames = append(frames, encoded...)
	return frames, events, diagnostics, cause
}
