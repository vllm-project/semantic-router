package extproc

import (
	"context"
	"errors"
	"net/http"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/inflight"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

func (r *OpenAIRouter) extractRequestSignalSnapshot(
	ctx *RequestContext,
) (*requestSignalSnapshot, error) {
	if ctx == nil || ctx.SemanticRequest == nil {
		return nil, status.Error(codes.InvalidArgument, "neutral inference request is unavailable")
	}
	// Resolve retained history before any signal, context estimate, or plugin
	// consumes the neutral request. Provider dispatch is idempotent and must not
	// later reintroduce history removed by the selected decision's tool policy.
	if changed, err := r.materializeResponseObjectContext(ctx.SemanticRequest, ctx); err != nil {
		return nil, err
	} else if changed {
		ctx.SemanticRequest.Generation++
	}
	captureOriginalContextHistory(ctx)
	snapshot := extractSemanticRequestSignalsWith(ctx.SemanticRequest, r.routingInputSelector())
	ctx.RoutingInput = snapshot.RoutingInput
	r.captureOriginalRequestDemand(ctx, ctx.SemanticRequest, snapshot)
	if snapshot.Stream {
		logging.ComponentDebugEvent("extproc", "stream_parameter_detected", map[string]interface{}{
			"request_id": ctx.RequestID,
		})
		ctx.ExpectStreamingResponse = true
	}
	return snapshot, nil
}

func (r *OpenAIRouter) runRequestPreRoutingStages(
	originalModel string,
	request *llmprotocol.Request,
	snapshot *requestSignalSnapshot,
	ctx *RequestContext,
) (requestDecisionState, *ext_proc.ProcessingResponse) {
	if !ctx.Routing.IsResolved() {
		r.resolveEntrypointForRequest(originalModel, ctx)
	}
	observeStreamedBodyArrival(ctx)
	populatePinnedSessionFromHeaders(ctx)
	if refusal := r.refuseExhaustedSpend(ctx); refusal != nil {
		return requestDecisionState{}, r.respondBudgetRefused(ctx, "", refusal)
	}
	ctx.responseThread = r.openResponseThread(ctx)
	// Keep the general snapshot payload-free, but attach tool-result text at the
	// signal-history boundary so opt-in PII rules can inspect it. This is the
	// only pre-routing path for normal request-body processing.
	history := signalConversationHistoryFromRequest(request, snapshot)
	applyRequestContextEstimate(snapshot, ctx)
	r.startContextAdmission(originalModel, ctx)
	decisionName, _, reasoningDecision, selectedModel, decisionErr := r.performDecisionEvaluation(
		originalModel,
		history,
		ctx,
	)
	if refusal := r.contextAdmissionRefusal(ctx); refusal != nil {
		// The count runs beside the signals, so the decision may or may not
		// have finished; the refusal is the same either way.
		ctx.refusedBeforeRouting = true
		logRoutingFailure(ctx, "context_window_exceeded", routingFailureContextLength.code, refusal)
		return requestDecisionState{}, r.routingFailureResponse(ctx, refuseForLength(refusal, ctx.SourceFormat))
	}
	if decisionErr == nil {
		decisionErr = r.benchmarkCallLimitCheck(ctx)
	}
	if decisionErr != nil {
		if errors.Is(decisionErr, errBenchmarkCallLimit) {
			return requestDecisionState{}, r.createErrorResponse(412, errBenchmarkCallLimit.Error())
		}
		if errors.Is(decisionErr, context.DeadlineExceeded) {
			ctx.ImmediateProtocolError = llmprotocol.NewError(llmprotocol.ErrorUpstreamTimeout, "request_timeout", "request timed out", decisionErr)
			return requestDecisionState{}, r.createErrorResponse(http.StatusGatewayTimeout, "request timed out")
		}
		if errors.Is(decisionErr, context.Canceled) {
			// Envoy's HttpStatus enum cannot represent 499. Preserve cancellation
			// in the protocol error while using a supported HTTP error status.
			ctx.ImmediateProtocolError = llmprotocol.NewError(llmprotocol.ErrorInternal, "request_canceled", "request canceled", decisionErr)
			return requestDecisionState{}, r.createErrorResponse(http.StatusInternalServerError, "request canceled")
		}
		if errors.Is(decisionErr, errNoContextEligibleDecisionModel) {
			logRoutingFailure(ctx, "decision_context_ineligible", routingFailureContextLength.code, decisionErr)
			var refusal *contextLengthError
			errors.As(decisionErr, &refusal)
			return requestDecisionState{}, r.routingFailureResponse(ctx, refuseForLength(refusal, ctx.SourceFormat))
		}
		if errors.Is(decisionErr, selection.ErrNoEligibleCandidates) {
			return requestDecisionState{}, r.respondSelectionRejected(ctx, originalModel, decisionErr)
		}
		if response, handled := r.processBodyRoutingError(decisionErr, ctx); handled {
			return requestDecisionState{}, response
		}
		if errors.Is(decisionErr, decision.ErrDecisionUnresolved) {
			return requestDecisionState{}, r.respondDecisionUnresolved(ctx, originalModel, decisionErr)
		}
		logging.Errorf("[Request Body] Decision evaluation failed: %v", decisionErr)
		return requestDecisionState{}, r.createErrorResponse(403, decisionErr.Error())
	}
	if resp := r.guardOverloadResponse(ctx); resp != nil {
		return requestDecisionState{}, resp
	}
	ctx.PluginBackendModel = selectedModel
	if response := r.runPostDecisionImmediateStages(originalModel, selectedModel, decisionName, ctx); response != nil {
		return requestDecisionState{}, response
	}
	return requestDecisionState{
		decisionName:      decisionName,
		reasoningDecision: reasoningDecision,
		selectedModel:     selectedModel,
	}, nil
}

func (r *OpenAIRouter) runPostDecisionImmediateStages(
	originalModel string,
	selectedModel string,
	decisionName string,
	ctx *RequestContext,
) *ext_proc.ProcessingResponse {
	targetModel := selectedModel
	if targetModel == "" {
		targetModel = originalModel
	}
	if r.shouldUseLooper(ctx.VSRSelectedDecision) && hasDynamoRequestExtension(ctx, ctx.ProtocolEnvelope) {
		protocolError := llmprotocol.NewError(
			llmprotocol.ErrorUnsupportedFeature,
			"unsupported_dynamo_nvext_looper",
			"Dynamo target-bound request state cannot be safely fanned out by Looper",
			nil,
		)
		ctx.ImmediateProtocolError = protocolError
		metrics.RecordRequestError(targetModel, "unsupported_dynamo_nvext_looper")
		inflight.End(ctx.InflightModel, ctx.InflightToken)
		ctx.InflightToken = 0
		return r.createErrorResponse(http.StatusBadRequest, protocolError.Error())
	}
	if err := validateDynamoBackendPool(r.Config, ctx.backendModelForCandidate(targetModel), ctx, ctx.ProtocolEnvelope); err != nil {
		var protocolError *llmprotocol.ProtocolError
		if errors.As(err, &protocolError) {
			copy := *protocolError
			ctx.ImmediateProtocolError = &copy
		}
		metrics.RecordRequestError(targetModel, "unsupported_dynamo_nvext_backend")
		inflight.End(ctx.InflightModel, ctx.InflightToken)
		ctx.InflightToken = 0
		return r.createErrorResponse(http.StatusBadRequest, err.Error())
	}
	if resp := r.handleFastResponse(ctx, decisionName); resp != nil {
		r.recordFastResponse(ctx, resp, originalModel, selectedModel, decisionName)
		return resp
	}
	metrics.RecordModelRequest(selectedModel)
	ctx.InflightModel = selectedModel
	ctx.InflightToken = inflight.Begin(selectedModel)
	checkRateLimit := r.applyRateLimit
	if r.RateLimiter != nil && selectedModel != originalModel && ctx.Routing.SelectedRecipe() != nil &&
		!r.routeExecutesLooper(ctx) && len(ctx.VSREligibleModelRefs) > 0 {
		checkRateLimit = r.reserveRateLimit
	}
	if resp := checkRateLimit(ctx, selectedModel); resp != nil {
		inflight.End(ctx.InflightModel, ctx.InflightToken)
		ctx.InflightToken = 0
		return resp
	}
	if resp := r.applyCacheChecks(ctx, selectedModel, decisionName); resp != nil {
		inflight.End(ctx.InflightModel, ctx.InflightToken)
		ctx.InflightToken = 0
		return resp

	}
	return nil
}

// respondDecisionUnresolved builds the fail_request 503 and finalizes the
// replay record as failed, matching the looper-failure path. Its trace names
// the unknown policies the decisions applied.
func (r *OpenAIRouter) respondDecisionUnresolved(
	ctx *RequestContext,
	originalModel string,
	decisionErr error,
) *ext_proc.ProcessingResponse {
	return r.respondRoutingRejected(ctx, originalModel, decisionErr, routingFailureDecisionUnresolved, "decision_unresolved")
}

// respondSelectionRejected preserves an explicit fail-closed selection policy
// all the way to the client instead of silently routing to a fallback model.
func (r *OpenAIRouter) respondSelectionRejected(
	ctx *RequestContext,
	originalModel string,
	selectionErr error,
) *ext_proc.ProcessingResponse {
	return r.respondRoutingRejected(ctx, originalModel, selectionErr, routingFailureNoEligibleModel, "selection_rejected")
}

func (r *OpenAIRouter) respondRoutingRejected(
	ctx *RequestContext,
	originalModel string,
	routingErr error,
	failure routingFailure,
	terminalReason string,
) *ext_proc.ProcessingResponse {
	status := failure.status
	var resp *ext_proc.ProcessingResponse
	var budgetError *selection.RequestBudgetError
	if errors.As(routingErr, &budgetError) {
		status = http.StatusBadRequest
		terminalReason = "request_budget_exceeded"
		ctx.ImmediateProtocolError = llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, budgetError.Code, budgetError.Message, routingErr)
		resp = r.createErrorResponse(status, routingErr.Error())
		logRoutingFailure(ctx, terminalReason, budgetError.Code, routingErr)
	} else {
		resp = r.routingFailureResponse(ctx, failure)
		logRoutingFailure(ctx, terminalReason, failure.code, routingErr)
	}
	return r.recordRejection(ctx, originalModel, "", status, resp, terminalReason)
}

// recordRejection records a request the Router answered itself with an
// error, before any provider was called, as failed with terminalReason.
func (r *OpenAIRouter) recordRejection(
	ctx *RequestContext,
	originalModel string,
	selectedModel string,
	status int,
	resp *ext_proc.ProcessingResponse,
	terminalReason string,
) *ext_proc.ProcessingResponse {
	// Retain exactly the client-visible error in Replay, including streams
	// rejected before the provider has started an SSE response.
	resp = r.encodeImmediateResponseForClient(resp, ctx)
	if r.Config != nil {
		ctx.RouterReplayPluginConfig = r.effectiveReplayConfigForRequest(ctx, ctx.VSRSelectedDecision)
	}
	// The matched decision is known even when selection rejects the request:
	// pass its name so the per-decision recorder is resolved. An empty name
	// would fall back to the global recorder, which does not exist when only
	// per-decision router_replay plugins are configured, and the rejection
	// would leave no trace at all.
	decisionName := ""
	if ctx.VSRSelectedDecision != nil {
		decisionName = ctx.VSRSelectedDecision.Name
	}
	r.startRouterReplay(ctx, originalModel, selectedModel, decisionName)
	r.updateRouterReplayStatus(ctx, status, false)
	if immediate := resp.GetImmediateResponse(); immediate != nil {
		r.attachRouterReplayResponse(ctx, immediate.Body, false)
	}
	// Failed, not aborted: the router itself rejected the request with a
	// terminal response; aborted is reserved for streams that end early.
	r.finalizeRouterReplay(ctx, routerreplay.LifecycleFailed, terminalReason)
	return resp
}

func applyRequestContextEstimate(snapshot *requestSignalSnapshot, ctx *RequestContext) {
	if snapshot == nil || ctx == nil {
		return
	}
	ctx.VSRContextTokenCount = snapshot.ContextTokenFloor
	ctx.VSRContextTextBytes = snapshot.ContextTextBytes
	ctx.VSRContextEquivalentBytes = snapshot.ContextEquivalentBytes
	ctx.VSRContextHasNonText = snapshot.ContextHasNonText
	ctx.VSRContextReserveTokens = snapshot.ContextReserveTokens
}

func (r *OpenAIRouter) applyCacheChecks(
	ctx *RequestContext,
	selectedModel string,
	decisionName string,
) *ext_proc.ProcessingResponse {
	if response, shouldReturn := r.handleCaching(ctx, decisionName, selectedModel); shouldReturn {
		logging.ComponentDebugEvent("extproc", "cache_short_circuit", map[string]interface{}{
			"request_id": ctx.RequestID,
			"decision":   decisionName,
		})
		return response
	}
	return nil
}

func (r *OpenAIRouter) prepareRequestForModelRouting(
	request *llmprotocol.Request,
	userContent string,
	ctx *RequestContext,
) (*llmprotocol.Request, *ext_proc.ProcessingResponse, error) {
	if request == nil {
		return nil, nil, status.Error(codes.InvalidArgument, "neutral inference request is unavailable")
	}
	populateSessionTransitionFields(ctx)
	if err := r.retrieveContextSources(ctx, userContent, request); err != nil {
		inflight.End(ctx.InflightModel, ctx.InflightToken)
		ctx.InflightToken = 0
		return nil, r.createErrorResponse(503, "RAG retrieval failed"), nil
	}
	if compressionErr := r.applyContextTransformationPlan(ctx, request); compressionErr != nil {
		return nil, r.createErrorResponse(500, "Context compression failed under fail_closed policy"), nil
	}
	return request, nil, nil
}
