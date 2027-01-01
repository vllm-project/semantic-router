package extproc

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strconv"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/authz"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/inflight"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelruntime/connector"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/pluginruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/principal"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

type fallbackTransportCaller func(ctx context.Context, model string, body []byte, headers map[string]string) ([]byte, int, error)

// isClientStreamingRequested reports whether the original downstream client requested a streaming response.
func isClientStreamingRequested(ctx *RequestContext) bool {
	if ctx == nil {
		return false
	}
	return ctx.ExpectStreamingResponse || (ctx.SemanticRequest != nil && ctx.SemanticRequest.Stream)
}

// candidateReasoningChoice resolves the effective reasoning policy for a
// fallback candidate, off when a request that states no reasoning preference
// sets an output limit too small for it or stop sequences.
func (r *OpenAIRouter) candidateReasoningChoice(ctx *RequestContext, candidateModel string) bool {
	if ctx == nil {
		return false
	}
	return r.decisionReasoningChoice(ctx, candidateModel) && r.unstatedReasoningOffReason(ctx, candidateModel) == ""
}

// noteReasoningChoice is candidateReasoningChoice for a model that is about to be asked:
// it notes the choice, and why it is off where the decision wants it on, for the trace.
func (r *OpenAIRouter) noteReasoningChoice(ctx *RequestContext, ref config.ModelRef) bool {
	model := candidateModelIdentity(ref)
	wanted := r.decisionReasoningChoice(ctx, model)
	if ref.UseReasoning != nil {
		wanted = *ref.UseReasoning
	}
	ctx.VSRReasoningMode, ctx.VSRReasoningReason = "off", ""
	if wanted {
		ctx.VSRReasoningReason = r.unstatedReasoningOffReason(ctx, ctx.backendModelForCandidate(model))
		wanted = ctx.VSRReasoningReason == ""
	}
	if wanted {
		ctx.VSRReasoningMode = "on"
	}
	return wanted
}

func (r *OpenAIRouter) decisionReasoningChoice(ctx *RequestContext, candidateModel string) bool {
	for i := range ctx.VSREligibleModelRefs {
		ref := &ctx.VSREligibleModelRefs[i]
		if candidateModelIdentity(*ref) == candidateModel {
			if ref.UseReasoning != nil {
				return *ref.UseReasoning
			}
			break
		}
	}
	if ctx.VSRSelectedDecision != nil {
		useReasoning, _ := r.getReasoningInfoFromDecision(ctx.VSRSelectedDecision, candidateModel)
		return useReasoning
	}
	return false
}

// recordPrimarySuccess resets consecutive failures for the primary backend when an attempt succeeds.
func (r *OpenAIRouter) recordPrimarySuccess(ctx *RequestContext) {
	if r == nil || ctx == nil || ctx.nativeFallbackResponse != nil {
		return
	}
	orch := r.fallbackOrchestratorForContext(ctx)
	if orch == nil || orch.CircuitBreaker() == nil {
		return
	}
	primaryModel := ctx.VSRSelectedModel
	if primaryModel == "" {
		primaryModel = ctx.RequestModel
	}
	backendName := r.primaryBackendForAccounting(ctx, primaryModel)
	// StartTime tells the breaker whether this request began after the breaker
	// opened; a late success from an older attempt must not close it. The
	// session ends its own backoff at the same time.
	orch.CircuitBreaker().RecordSessionSuccessAt(backendName, breakerSessionKey(ctx), ctx.StartTime)
}

// breakerSessionKey is the session the circuit breaker counts a request under.
func breakerSessionKey(ctx *RequestContext) string {
	return sessionKey(ctx, config.DefaultRecipeName, ctx.SessionID)
}

func (r *OpenAIRouter) primaryBackendForAccounting(ctx *RequestContext, primaryModel string) string {
	if ctx != nil && ctx.primaryBackendName != "" {
		return ctx.primaryBackendName
	}
	backendName := primaryModel
	if ctx != nil {
		if dispatch, err := r.resolveProviderDispatchForCandidate(primaryModel, ctx.VSRSelectedDecisionName, false, ctx); err == nil && dispatch != nil {
			backendName = dispatch.backendName
		}
	}
	return backendName
}

// shouldAttemptFallback reports whether fallback evaluation should be attempted for the request context.
func (r *OpenAIRouter) shouldAttemptFallback(ctx *RequestContext) bool {
	orch := r.fallbackOrchestratorForContext(ctx)
	if r == nil || orch == nil || ctx == nil || ctx.SemanticRequest == nil {
		return false
	}
	if !orch.Policy().Enabled {
		return false
	}
	if ctx.LooperRequest || ctx.LooperStreamingActive || ctx.ResponseHeadersContinued || ctx.fallbackExecutedByCaller {
		return false
	}
	return ctx.hasOtherCandidates()
}

func ensureFallbackRecord(orch *fallback.Orchestrator, ctx *RequestContext, model string) *fallback.ExecutionRecord {
	if ctx.FallbackRecord == nil {
		record := orch.NewExecutionRecord(ctx.RequestID, ctx.VSRSelectedDecisionName, model)
		record.TraceID = requestTraceID(ctx)
		record.SessionID, record.SessionKey = ctx.SessionID, breakerSessionKey(ctx)
		if ctx.SemanticRequest != nil {
			record.ConversationID = ctx.SemanticRequest.ConversationID
		}
		if record.ConversationID == "" && ctx.ResponseObjectState != nil {
			record.ConversationID = ctx.ResponseObjectState.ConversationID
		}
		ctx.FallbackRecord = record
	} else if ctx.FallbackRecord.TraceID == "" {
		ctx.FallbackRecord.TraceID = requestTraceID(ctx)
	}
	return ctx.FallbackRecord
}

// maybeExecuteFallback evaluates the upstream failure and, if eligible, coordinates
// bounded fallback across candidate models from the decision's hard-eligible list.
// bodyRead reports that body is the failed reply's whole body: false at the
// response-header phase while the body is still to come.
func (r *OpenAIRouter) maybeExecuteFallback(body []byte, bodyRead bool, ctx *RequestContext) *ext_proc.ProcessingResponse {
	orch := r.fallbackOrchestratorForContext(ctx)
	if !r.shouldAttemptFallback(ctx) || orch == nil {
		return nil
	}

	commit := fallbackCommitState(ctx)
	commit.ResponseCommitted = ctx.ResponseHeadersContinued || ctx.StreamingComplete || (ctx.IsStreamingResponse && ctx.TTFTRecorded)

	primaryModel := ctx.VSRSelectedModel
	if primaryModel == "" {
		primaryModel = ctx.RequestModel
	}
	backendName := r.primaryBackendForAccounting(ctx, primaryModel)

	ensureFallbackRecord(orch, ctx, primaryModel)
	defer r.recordFallbackExecution(ctx)

	var primaryDuration time.Duration
	if !ctx.ProcessingStartTime.IsZero() {
		primaryDuration = time.Since(ctx.ProcessingStartTime)
	}

	primaryErrorMsg := fmt.Sprintf("upstream returned status %d", ctx.UpstreamStatusCode)
	if len(body) > 0 {
		primaryErrorMsg = fmt.Sprintf("upstream returned status %d: %s", ctx.UpstreamStatusCode, string(body))
	}
	primaryError := errors.New(primaryErrorMsg)

	primaryOutcome := fallback.AttemptOutcome{
		SpanID:       spanIDString(ctx.UpstreamSpan),
		Model:        primaryModel,
		Backend:      backendName,
		Publisher:    r.primaryPublisher(ctx, primaryModel),
		StatusCode:   ctx.UpstreamStatusCode,
		Error:        primaryError,
		ErrorMessage: primaryErrorMsg,
		Duration:     primaryDuration,
		Discarded:    true,
	}

	callCtx := ctx.TraceContext
	if callCtx == nil {
		callCtx = context.Background()
	}

	source, _ := responseWireFormats(ctx)
	r.noteLengthRefusal(ctx, &primaryOutcome, source, body)
	noteEscalationFailure(ctx, &primaryOutcome, body, bodyRead)
	evalResult := orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, primaryOutcome, commit)
	failure := attemptFailure{status: ctx.UpstreamStatusCode, hint: ctx.upstreamRetryHint, took: primaryDuration}
	retry := evalResult.CanFallback && r.sameModelRetry(ctx, orch, ctx.FallbackRecord, failure)
	if !retry {
		r.noteFailedVendor(ctx, ctx.FallbackRecord)
	}
	if !evalResult.CanFallback {
		logging.ComponentDebugEvent("extproc", "fallback_not_allowed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"reason":     evalResult.Reason,
			"error":      evalResult.Err,
		})
		return nil
	}

	if orch.Policy().TotalTimeout > 0 {
		var elapsed time.Duration
		if !ctx.ProcessingStartTime.IsZero() {
			elapsed = time.Since(ctx.ProcessingStartTime)
		}
		remainingTotal := orch.Policy().TotalTimeout - elapsed
		if remainingTotal <= 0 {
			ctx.FallbackRecord.TotalDuration = elapsed
			ctx.FallbackRecord.FinalStatus = "total_deadline_exceeded"
			fallback.CorrelateExecution(ctx.FallbackRecord)
			logging.ComponentDebugEvent("extproc", "fallback_total_timeout_exceeded", map[string]interface{}{
				"request_id": ctx.RequestID,
				"elapsed":    elapsed.String(),
			})
			return nil
		}
		var cancel context.CancelFunc
		callCtx, cancel = context.WithTimeout(callCtx, remainingTotal)
		defer cancel()
	}

	logging.ComponentEvent("extproc", "fallback_initiated", map[string]interface{}{
		"request_id":    ctx.RequestID,
		"primary_model": primaryModel,
		"status":        ctx.UpstreamStatusCode,
		"candidates":    len(ctx.VSREligibleModelRefs),
	})
	finishFailedUpstreamSpan(ctx, ctx.UpstreamStatusCode, "request_failed")

	halted := false
	if retry {
		if waitSameModelRetry(callCtx, failure.wait()) {
			resp, retryEval, attemptErr := r.executeFallbackCandidate(callCtx, ctx.VSRSelectedCandidate, commit, ctx, orch)
			if attemptErr == nil && resp != nil {
				return resp
			}
			if !retryEval.CanFallback {
				if ctx.FallbackRecord.FinalStatus == "" {
					ctx.FallbackRecord.FinalStatus = fallbackHaltStatus(attemptErr)
				}
				halted = true
			}
		}
		r.noteFailedVendor(ctx, ctx.FallbackRecord)
	}

	for !halted {
		candIdx, err := r.nextFallbackCandidate(
			orch,
			ctx,
			ctx.FallbackRecord,
			func(model string) (string, error) {
				useReasoning := r.candidateReasoningChoice(ctx, model)
				dispatch, err := r.resolveProviderDispatch(model, ctx.VSRSelectedDecisionName, useReasoning)
				if err != nil {
					for _, ref := range ctx.VSREligibleModelRefs {
						if candidateModelIdentity(ref) == model && ref.Model != "" {
							if baseDispatch, baseErr := r.resolveProviderDispatch(ref.Model, ctx.VSRSelectedDecisionName, useReasoning); baseErr == nil {
								return baseDispatch.backendName, nil
							}
						}
					}
					return model, nil
				}
				return dispatch.backendName, nil
			},
		)
		if err != nil || candIdx < 0 || candIdx >= len(ctx.VSREligibleModelRefs) {
			logging.ComponentWarnEvent("extproc", "fallback_candidates_exhausted", map[string]interface{}{
				"request_id": ctx.RequestID,
				"attempts":   len(ctx.FallbackRecord.Attempts),
			})
			break
		}
		nextCandidate := &ctx.VSREligibleModelRefs[candIdx]

		resp, candidateEval, attemptErr := r.executeFallbackCandidate(callCtx, nextCandidate, commit, ctx, orch)
		if attemptErr == nil && resp != nil {
			return resp
		}
		r.noteFailedVendor(ctx, ctx.FallbackRecord)

		if !candidateEval.CanFallback {
			if ctx.FallbackRecord.FinalStatus == "" {
				ctx.FallbackRecord.FinalStatus = fallbackHaltStatus(attemptErr)
			}
			logging.ComponentDebugEvent("extproc", "fallback_loop_halted", map[string]interface{}{
				"request_id":   ctx.RequestID,
				"final_status": ctx.FallbackRecord.FinalStatus,
				"reason":       candidateEval.Reason,
			})
			break
		}
	}

	if refused := r.fallbackCredentialRefusal(ctx); refused != nil {
		return refused
	}
	return r.failedAttemptResponse(ctx, ctx.fallbackLastFailure)
}

// fallbackHaltStatus names why a chain stopped at a candidate that could not
// be tried.
func fallbackHaltStatus(err error) string {
	switch {
	case errors.Is(err, context.DeadlineExceeded):
		return "total_deadline_exceeded"
	case errors.Is(err, context.Canceled):
		return "context_canceled"
	case errors.Is(err, principal.ErrCredentialMissing):
		return delegatedCredentialCode
	default:
		return "fallback_halted"
	}
}

func (r *OpenAIRouter) executeFallbackCandidate(
	callCtx context.Context,
	candidateRef *config.ModelRef,
	commit fallback.CommitState,
	ctx *RequestContext,
	orch *fallback.Orchestrator,
) (*ext_proc.ProcessingResponse, fallback.EvaluationResult, error) {
	if orch == nil {
		orch = r.fallbackOrchestratorForContext(ctx)
	}
	if callCtx == nil {
		callCtx = context.Background()
	}
	attemptCtx := callCtx
	if orch != nil {
		var cancel context.CancelFunc
		attemptCtx, cancel = orch.AttemptContext(callCtx)
		defer cancel()
	}
	if isContextExpired(callCtx) {
		return nil, fallback.EvaluationResult{CanFallback: false}, context.DeadlineExceeded
	}
	if err := attemptCtx.Err(); err != nil {
		return nil, fallback.EvaluationResult{CanFallback: false}, err
	}

	origSelectedCandidate := ctx.VSRSelectedCandidate
	ctx.VSRSelectedCandidate = candidateRef
	origTraceContext := ctx.TraceContext
	ctx.TraceContext = attemptCtx
	origSemanticRequest := ctx.SemanticRequest
	origGroundingRequest := ctx.responseGroundingRequest
	origRateLimitCtx := ctx.RateLimitCtx
	origDiags, origReplyLosses := ctx.ProtocolDiagnostics, ctx.replyLosses
	origTargetFormat := ctx.TargetFormat
	var candidateSucceeded bool
	defer func() {
		ctx.TraceContext = origTraceContext
		if !candidateSucceeded {
			ctx.VSRSelectedCandidate = origSelectedCandidate
			ctx.SemanticRequest = origSemanticRequest
			ctx.responseGroundingRequest = origGroundingRequest
			ctx.RateLimitCtx = origRateLimitCtx
			ctx.ProtocolDiagnostics, ctx.replyLosses = origDiags, origReplyLosses
		}
	}()
	primaryModel := ctx.FallbackRecord.InitialModel
	primaryStatusCode := ctx.UpstreamStatusCode
	origPath := ctx.ResponsePath
	wasStreaming := ctx.IsStreamingResponse
	// The response-phase fallback answers with a buffered immediate response.
	candidate, prepared, err := r.prepareFallbackCandidate(callCtx, candidateRef, ctx, true)
	if err != nil {
		logSkippedFallbackCandidate(ctx, candidateRef, prepared, err)
		return nil, prepared, err
	}
	candidateModel, dispatch, reqCopy, requestBody := candidate.model, candidate.dispatch, candidate.request, candidate.body
	engine := candidate.engine
	var resBody []byte
	var statusCode int
	var callErr error
	candidate.trackInflight(ctx)
	attemptStart := time.Now()
	spanCtx, candidateSpan := tracing.StartSpan(
		attemptCtx, tracing.SpanUpstreamRequest, trace.WithSpanKind(trace.SpanKindClient),
		trace.WithAttributes(genAIRequestAttributes(dispatch)...),
	)
	tracing.SetSpanAttributes(candidateSpan,
		attribute.String(tracing.AttrModelName, dispatch.logicalModel),
		attribute.String(tracing.AttrEndpointAddress, dispatch.backendAddress),
	)
	attemptSpanID := spanIDString(candidateSpan)
	var candidatePromoted bool
	defer func() {
		if candidatePromoted {
			return
		}
		finishUpstreamAttemptSpan(candidateSpan, statusCode, callErr)
	}()

	if r.fallbackCaller != nil {
		extraHeaders := fallbackRequestHeaders(ctx, dispatch, orch)
		tracing.InjectSpanContext(spanCtx, extraHeaders)
		resBody, statusCode, callErr = r.fallbackCaller(spanCtx, candidateModel, requestBody, extraHeaders)
	} else {
		resBody, statusCode, callErr = r.dispatchFallbackHTTP(spanCtx, ctx, dispatch, requestBody, orch)
	}
	attemptDuration := time.Since(attemptStart)

	attemptOutcome := fallback.AttemptOutcome{
		SpanID:           attemptSpanID,
		Model:            candidateModel,
		Backend:          dispatch.backendName,
		Publisher:        r.dispatchPublisher(dispatch),
		StatusCode:       statusCode,
		Error:            callErr,
		Duration:         attemptDuration,
		Discarded:        callErr != nil || statusCode < 200 || statusCode >= 300,
		ForwardedHeaders: forwardedFallbackHeaders(ctx, orch),
		RetrySameModel:   retriesRoutedModel(ctx, candidateModel),
	}

	if callErr != nil || statusCode < 200 || statusCode >= 300 {
		attemptOutcome.ErrorMessage = string(resBody)
		r.noteDisplayRefusal(ctx, dispatch.effectiveBackendModel(), dispatch.targetFormat, statusCode, resBody, candidate.projectedRequest)
		r.noteLengthRefusal(ctx, &attemptOutcome, dispatch.targetFormat, resBody)
		noteEscalationFailure(ctx, &attemptOutcome, resBody, true)
		ctx.fallbackLastFailure = failedCandidateAttempt(dispatch, statusCode, resBody, callErr)
		evalResult := orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, attemptOutcome, commit)
		logging.ComponentWarnEvent("extproc", "fallback_candidate_attempt_failed", map[string]interface{}{
			"request_id":        ctx.RequestID,
			"candidate_model":   candidateModel,
			"status":            statusCode,
			"error":             callErr,
			"can_fallback":      evalResult.CanFallback,
			"final_status":      ctx.FallbackRecord.FinalStatus,
			"forwarded_headers": attemptOutcome.ForwardedHeaders,
		})
		return nil, evalResult, fmt.Errorf("candidate %s failed with status %d: %w", candidateModel, statusCode, callErr)
	}

	if ctx.SourceFormat == llmprotocol.OpenAISpeechV1 {
		// Speech audio has no neutral response, so the candidate's bytes are
		// already the client's answer: skip decoding, response policy and the
		// response cache, as the primary path does (processor_res_body.go).
		// Usage stays unknown, which releases the in-flight slot.
		ctx.RequestModel, ctx.VSRSelectedModel = candidateModel, candidateModel
		ctx.ResponsePath, ctx.UpstreamStatusCode = headers.ResponsePathFallback, statusCode
		ctx.TargetFormat = dispatch.targetFormat
		ctx.ResponseVendor = resolveResponseVendor(dispatch.profile)
		reqCopy.Stream, reqCopy.StreamOptions = origSemanticRequest.Stream, origSemanticRequest.StreamOptions
		ctx.SemanticRequest = reqCopy
		evalResult := orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, attemptOutcome, commit)
		if !evalResult.Succeeded {
			return nil, evalResult, fmt.Errorf("fallback attempt evaluation: %s", evalResult.Reason)
		}
		if ctx.UpstreamSpan != nil {
			ctx.UpstreamSpan.End()
		}
		ctx.UpstreamSpan = candidateSpan
		candidatePromoted = true
		recordNonStreamingFirstResponse(ctx, attemptDuration)
		completionLatency := attemptDuration
		if !ctx.StartTime.IsZero() {
			completionLatency = time.Since(ctx.StartTime)
		}
		r.reportNonStreamingUsage(ctx, completionLatency, responseUsageMetrics{})
		metrics.RecordModelRouting(primaryModel, candidateModel)
		r.updateRouterReplayStatus(ctx, statusCode, false)
		r.recordServedFallback(ctx, candidate)
		candidateSucceeded = true
		return r.buildFallbackImmediateResponse(resBody, protocolcodec.SpeechResponseMediaType(reqCopy), ctx), evalResult, nil
	}

	ctx.responseGroundingRequest = candidate.projectedRequest
	responseEngine, engineErr := r.protocolEngineForReply(ctx, resolveResponseVendor(dispatch.profile), reqCopy)
	if engineErr != nil {
		attemptOutcome.Error = engineErr
		attemptOutcome.Discarded = true
		evalResult := orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, attemptOutcome, commit)
		return nil, evalResult, engineErr
	}

	mutation := clientResponseMutationWithIDs(ctx, dispatch.targetFormat,
		r.toolCallIDShortener(ctx, func() string { return candidateModel }), r.reasoningSealer(ctx, dispatch.targetFormat, candidateModel))
	translated, translateErr := responseEngine.TranslateResponse(dispatch.targetFormat, ctx.SourceFormat, resBody, mutation)
	if translateErr != nil {
		attemptOutcome.Error = translateErr
		attemptOutcome.Discarded = true
		evalResult := orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, attemptOutcome, commit)
		logging.ComponentWarnEvent("extproc", "fallback_candidate_attempt_failed", map[string]interface{}{
			"request_id":      ctx.RequestID,
			"candidate_model": candidateModel,
			"status":          statusCode,
			"error":           translateErr.Error(),
			"can_fallback":    evalResult.CanFallback,
			"final_status":    ctx.FallbackRecord.FinalStatus,
		})
		return nil, evalResult, translateErr
	}

	if translated.Response.Usage.InputTotal.Value != nil {
		attemptOutcome.PromptTokens = int(*translated.Response.Usage.InputTotal.Value)
	}
	if translated.Response.Usage.OutputTotal.Value != nil {
		attemptOutcome.CompletionTokens = int(*translated.Response.Usage.OutputTotal.Value)
	}
	if translated.Response.Usage.Total.Value != nil {
		attemptOutcome.TotalTokens = int(*translated.Response.Usage.Total.Value)
	}

	candidateResponse := translated.Response
	attemptOutcome.ProviderRequestID = candidateResponse.ProviderRequestID
	if candidateResponse.Model == "" {
		candidateResponse.Model = candidateModel
	}
	if publicID := responseObjectPublicID(ctx); publicID != "" {
		candidateResponse.ID = publicID
	} else if candidateResponse.ID == "" {
		candidateResponse.ID = "chatcmpl-" + ctx.RequestID
	}
	if ctx.SourceFormat == llmprotocol.AnthropicMessagesV1 {
		// A streaming client's answer is rendered from this response.
		candidateResponse = protocolcodec.AnthropicReplyIdentifiers(dispatch.targetFormat, candidateResponse)
	}

	var responseBody []byte
	var streamDiags []llmprotocol.Diagnostic
	contentType := "application/json"
	isStreaming := isClientStreamingRequested(ctx)
	if isStreaming {
		format := ctx.SourceFormat
		if format == "" {
			format = llmprotocol.OpenAIChatV1
		}
		streamBody, diags, streamErr := engine.EncodeResponseStream(format, candidateResponse, llmprotocol.StreamContext{
			Context:        ctx.TraceContext,
			Source:         format,
			Target:         format,
			Options:        clientStreamOptions(ctx),
			PublicModel:    candidateModel,
			ResponseID:     candidateResponse.ID,
			ResponseRender: responseObjectRender(ctx),
		})
		if streamErr != nil {
			attemptOutcome.Error = streamErr
			attemptOutcome.Discarded = true
			evalResult := orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, attemptOutcome, commit)
			return nil, evalResult, fmt.Errorf("fallback stream encoding failed: %w", streamErr)
		}
		if validateErr := engine.ValidateEncodedResponse(streamBody, true); validateErr != nil {
			attemptOutcome.Error = validateErr
			attemptOutcome.Discarded = true
			evalResult := orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, attemptOutcome, commit)
			return nil, evalResult, fmt.Errorf("fallback stream wire validation failed: %w", validateErr)
		}
		streamDiags = diags
		responseBody = streamBody
		contentType = "text/event-stream"
	} else {
		if validateErr := engine.ValidateEncodedResponse(translated.Body, false); validateErr != nil {
			attemptOutcome.Error = validateErr
			attemptOutcome.Discarded = true
			evalResult := orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, attemptOutcome, commit)
			return nil, evalResult, fmt.Errorf("fallback body wire validation failed: %w", validateErr)
		}
		responseBody = translated.Body
	}

	ctx.RequestModel = candidateModel
	ctx.VSRSelectedModel = candidateModel
	ctx.ResponsePath = headers.ResponsePathFallback
	ctx.UpstreamStatusCode = statusCode
	ctx.TargetFormat = dispatch.targetFormat
	ctx.ResponseVendor = resolveResponseVendor(dispatch.profile)
	ctx.SemanticResponse = &candidateResponse
	// The call was buffered, but the client still reads its own stream, which
	// is rendered with its own stream options.
	reqCopy.Stream, reqCopy.StreamOptions = origSemanticRequest.Stream, origSemanticRequest.StreamOptions
	ctx.SemanticRequest = reqCopy
	r.recordReasoningSigners(ctx, &candidateResponse, candidateModel)
	r.recordToolCallExtraContent(ctx, &candidateResponse, candidateModel)
	r.recordLoopCalls(ctx, &candidateResponse)
	ctx.ResponseEnvelope = translated.Envelope
	ctx.ResponseUnknownFields = translated.Envelope.UndeclaredMembers

	ctx.IsStreamingResponse = ctx.IsStreamingResponse || isStreaming
	ctx.replyLosses = slices.Concat(translated.Diagnostics, streamDiags)
	if isStreaming || !bytes.Equal(translated.Body, translated.Envelope.Response) {
		appendReplyLosses(ctx, ctx.replyLosses)
	}

	// Evaluate response policy and body mutations first, but delay its persistence
	// side effects until the final public wire has passed validation.
	policyPlan := r.prepareResponsePolicy(ctx, ctx.SemanticResponse, translated.Body)
	if policyPlan.blocked != nil {
		blockedStatus := http.StatusBadRequest
		if imm := policyPlan.blocked.GetImmediateResponse(); imm != nil && imm.GetStatus() != nil {
			if code := int(imm.GetStatus().GetCode()); code != 0 {
				blockedStatus = code
			}
		}
		ctx.UpstreamStatusCode = blockedStatus
		evalResult := orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, attemptOutcome, commit)
		if !evalResult.Succeeded {
			return nil, evalResult, fmt.Errorf("fallback attempt evaluation: %s", evalResult.Reason)
		}
		if ctx.UpstreamSpan != nil {
			ctx.UpstreamSpan.End()
		}
		ctx.UpstreamSpan = candidateSpan
		candidatePromoted = true
		ctx.FallbackRecord.FinalStatus = "policy_blocked"
		r.settleFallbackCandidateUsage(ctx, candidate, attemptDuration)
		policyPlan.commit()
		metrics.RecordModelRouting(primaryModel, candidateModel)
		candidateSucceeded = true
		if isStreaming {
			r.updateRouterReplayStatus(ctx, http.StatusOK, true)
			return r.streamedFallbackRefusal(ctx, policyPlan.refusal), evalResult, nil
		}
		r.updateRouterReplayStatus(ctx, blockedStatus, false)
		return policyPlan.blocked, evalResult, nil
	}
	finalBody := policyPlan.finalBody
	if isStreaming {
		if !bytes.Equal(finalBody, translated.Body) {
			format := ctx.SourceFormat
			if format == "" {
				format = llmprotocol.OpenAIChatV1
			}
			streamResp := *ctx.SemanticResponse
			streamContext := llmprotocol.StreamContext{
				Context:        ctx.TraceContext,
				Source:         format,
				Target:         format,
				Options:        clientStreamOptions(ctx),
				PublicModel:    candidateModel,
				ResponseID:     ctx.SemanticResponse.ID,
				ResponseRender: responseObjectRender(ctx),
			}
			reencodedStream, _, streamErr := engine.EncodeResponseStream(format, streamResp, streamContext)
			if streamErr == nil {
				if validateErr := engine.ValidateEncodedResponse(reencodedStream, true); validateErr == nil {
					responseBody = reencodedStream
				} else {
					// Wire validation failed, for example because a policy warning pushed one text frame over
					// Limits.SSEFrameBytes.
					// Encode the same answer again with each long text block sent as several deltas. The block
					// is not cut, so its citations are sent once. The second stream is validated like the first.
					boundedStream, _, boundedErr := engine.EncodeResponseStreamInDeltas(format, streamResp, streamContext, fallbackStreamTextDeltaBytes)
					if boundedErr == nil && engine.ValidateEncodedResponse(boundedStream, true) == nil {
						responseBody = boundedStream
					} else {
						attemptOutcome.Error = validateErr
						attemptOutcome.Discarded = true
						r.rollbackFallbackContext(ctx, primaryModel, primaryStatusCode, origPath, origDiags, wasStreaming, origTargetFormat)
						evalResult := orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, attemptOutcome, commit)
						return nil, evalResult, fmt.Errorf("finalized fallback stream validation failed: %w", validateErr)
					}
				}
			} else {
				attemptOutcome.Error = streamErr
				attemptOutcome.Discarded = true
				r.rollbackFallbackContext(ctx, primaryModel, primaryStatusCode, origPath, origDiags, wasStreaming, origTargetFormat)
				evalResult := orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, attemptOutcome, commit)
				return nil, evalResult, fmt.Errorf("finalized fallback stream encoding failed: %w", streamErr)
			}
		}
	} else {
		if validateErr := engine.ValidateEncodedResponse(finalBody, false); validateErr != nil {
			attemptOutcome.Error = validateErr
			attemptOutcome.Discarded = true
			r.rollbackFallbackContext(ctx, primaryModel, primaryStatusCode, origPath, origDiags, wasStreaming, origTargetFormat)
			evalResult := orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, attemptOutcome, commit)
			return nil, evalResult, fmt.Errorf("finalized fallback body wire validation failed: %w", validateErr)
		}
		responseBody = finalBody
	}

	evalResult := orch.EvaluateAttempt(callCtx, ctx.FallbackRecord, attemptOutcome, commit)
	if !evalResult.Succeeded {
		return nil, evalResult, fmt.Errorf("fallback attempt evaluation: %s", evalResult.Reason)
	}
	if ctx.UpstreamSpan != nil {
		ctx.UpstreamSpan.End()
	}
	ctx.UpstreamSpan = candidateSpan
	candidatePromoted = true

	// Settle usage, cost, session state, and response-policy persistence only
	// after the final public wire and the attempt itself are accepted.
	r.settleFallbackCandidateUsage(ctx, candidate, attemptDuration)
	policyPlan.commit()
	if unavailable := r.responseStoreUnavailable(ctx); unavailable != nil {
		r.failAnsweredRouterReplay(ctx, http.StatusServiceUnavailable,
			unavailable.GetImmediateResponse().GetBody(), "response_store_unavailable")
		return unavailable, evalResult, nil
	}
	policyHeaders := policyPlan.headerOptions()

	metrics.RecordModelRouting(primaryModel, candidateModel)
	r.updateRouterReplayStatus(ctx, statusCode, isStreaming)
	r.recordServedFallback(ctx, candidate)
	ctx.replayUpstream = dispatchUpstream(dispatch)
	r.recordReplayUpstream(ctx, &candidateResponse)

	// Write the finalized public response to cache only after response policy and wire validation succeed.
	// Blocked responses (jailbreak/hallucination) or rejected frames are never cached.
	r.updateResponseCache(ctx, r.cacheableClientResponse(finalBody, requiresClientResponseRewrite(ctx), *ctx.SemanticResponse, ctx))

	logging.ComponentEvent("extproc", "fallback_candidate_succeeded", map[string]interface{}{
		"request_id":      ctx.RequestID,
		"primary_model":   primaryModel,
		"candidate_model": candidateModel,
		"attempts":        len(ctx.FallbackRecord.Attempts),
	})

	immediateResp := r.buildFallbackImmediateResponse(responseBody, contentType, ctx, policyHeaders...)
	r.persistImmediateResponseObject(immediateResp, ctx)
	candidateSucceeded = true
	return immediateResp, evalResult, nil
}

// logSkippedFallbackCandidate says why a candidate was dropped before its
// call. The chain's record lists such a candidate as visited, with no attempt,
// and keeps the reason in Skipped, so Replay has it after the log rotates.
func logSkippedFallbackCandidate(
	ctx *RequestContext, candidateRef *config.ModelRef, prepared fallback.EvaluationResult, err error,
) {
	model := candidateModelIdentity(*candidateRef)
	reason := fallbackSkipReason(err)
	logging.ComponentWarnEvent("extproc", "fallback_candidate_skipped", map[string]interface{}{
		"request_id":      ctx.RequestID,
		"candidate_model": model,
		"reason":          reason,
		"error":           err.Error(),
		"can_fallback":    prepared.CanFallback,
	})
	if ctx.FallbackRecord != nil {
		ctx.FallbackRecord.Skipped = append(ctx.FallbackRecord.Skipped, fallback.SkippedCandidate{
			Model: model, Reason: reason, ErrorMessage: err.Error(),
		})
	}
}

func fallbackSkipReason(err error) string {
	var protocolErr *llmprotocol.ProtocolError
	if errors.As(err, &protocolErr) && protocolErr.Code != "" {
		return protocolErr.Code
	}
	if status := fallbackHaltStatus(err); status != "fallback_halted" {
		return status
	}
	return "preparation_failed"
}

// fallbackCandidate is a fallback candidate's request, prepared the way the
// primary dispatch was prepared.
type fallbackCandidate struct {
	model            string
	ref              *config.ModelRef
	dispatch         *providerDispatch
	request          *llmprotocol.Request
	projectedRequest *llmprotocol.Request
	body             []byte
	engine           *protocolcodec.Engine
	// tracedMode and tracedReason are what the trace says of its reasoning.
	tracedMode, tracedReason string
}

// takeOver has the reply, its record and the session's memory say how this candidate
// was asked to think, and no longer how the one it answers for was.
func (c *fallbackCandidate) takeOver(ctx *RequestContext) {
	ctx.VSRReasoningMode, ctx.VSRReasoningReason = c.tracedMode, c.tracedReason
	ctx.dispatchReasoningMode, ctx.dispatchReasoningEffort = c.dispatch.reasoningMode, c.dispatch.reasoningEffort
	if first := ctx.firstDispatch; first != nil {
		// Its own losses are still to be counted.
		ctx.protocolDiagnosticsReported = min(ctx.protocolDiagnosticsReported, len(first.callerDiagnostics))
	}
}

// trackInflight moves the load as soon as the candidate is ready to send.
// Response accounting still waits for the candidate's answer.
func (c *fallbackCandidate) trackInflight(ctx *RequestContext) {
	if ctx.InflightToken == 0 || ctx.InflightModel == c.model {
		return
	}
	ctx.InflightToken = inflight.Move(ctx.InflightModel, c.model, ctx.InflightToken)
	ctx.InflightModel = c.model
}

// prepareFallbackCandidate resolves a candidate's provider dispatch and
// encodes its request: reasoning, decision and request parameters,
// capability checks, codec encoding, provider adaptation and the rate limit,
// as for the primary. buffered asks for a non-streaming response, which the
// response-phase fallback needs to answer at once, so the call carries none of
// the client's stream options either; the native gateway keeps the client's
// streaming mode, and a streamed call asks a Chat backend for its usage as the
// primary's does.
func (r *OpenAIRouter) prepareFallbackCandidate(
	callCtx context.Context,
	candidateRef *config.ModelRef,
	ctx *RequestContext,
	buffered bool,
) (*fallbackCandidate, fallback.EvaluationResult, error) {
	candidateModel := candidateModelIdentity(*candidateRef)
	if err := r.fallbackWindowSkip(ctx, candidateRef); err != nil {
		return nil, fallback.EvaluationResult{CanFallback: true}, err
	}
	// What the trace says of this candidate's reasoning is true once it answers.
	said := *ctx
	useReasoning := r.noteReasoningChoice(&said, *candidateRef)
	dispatch, err := r.resolveProviderDispatchForCandidate(
		candidateModel, ctx.VSRSelectedDecisionName, useReasoning, ctx,
	)
	if err != nil {
		return nil, fallback.EvaluationResult{CanFallback: true}, err
	}
	if dispatch.profile.Delegated() {
		// A candidate the request cannot pay for ends the chain before its
		// call, and the request answers 401, as for the primary.
		if _, err := principal.Delegated(ctx.TraceContext); err != nil {
			return nil, fallback.EvaluationResult{CanFallback: false}, err
		}
	}

	requestBase := ctx.FallbackRequest
	if requestBase == nil {
		requestBase = ctx.SemanticRequest
	}
	reqCopy, cloneErr := cloneSemanticRequestForReplay(requestBase)
	if cloneErr != nil {
		return nil, fallback.EvaluationResult{CanFallback: true}, cloneErr
	}
	reqCopy.Model = dispatch.upstreamModel
	if buffered {
		reqCopy.Stream = false
		reqCopy.StreamOptions = llmprotocol.StreamOptions{}
	}
	if first := ctx.firstDispatch; first != nil {
		first.restoreCaller(reqCopy)
		// What the client lost with the first model it need not lose with this one.
		ctx.ProtocolDiagnostics = first.callerDiagnostics
	}
	r.applyDispatchReasoning(reqCopy, dispatch, &said)
	// What the client asked for is back, and with it what the route limits of that.
	if _, paramsErr := pluginruntime.ApplyRequestParams(reqCopy, r.dispatchRequestParams(ctx)); paramsErr != nil {
		return nil, fallback.EvaluationResult{CanFallback: true}, paramsErr
	}

	previous := ctx.projectionObservations
	var observations []func()
	ctx.projectionObservations = &observations
	defer func() { ctx.projectionObservations = previous }()
	if ctx.fallbackNeedsCompression {
		view := *ctx
		view.SemanticRequest = reqCopy
		if preparationErr := r.compressAndMaskDispatch(&view, dispatch); preparationErr != nil {
			var maskingErr *maskingDispatchError
			return nil, fallback.EvaluationResult{CanFallback: !errors.As(preparationErr, &maskingErr) && !isContextExpired(callCtx)}, preparationErr
		}
	}

	engine, engineErr := r.protocolEngine(ctx)
	if engineErr != nil {
		return nil, fallback.EvaluationResult{CanFallback: true}, engineErr
	}

	requestBody, projected, err := r.prepareFallbackCandidateBody(engine, reqCopy, dispatch, ctx)
	if err == nil {
		err = r.rejectDispatchCapabilityMismatch(reqCopy, dispatch, ctx)
	}
	if err != nil {
		return nil, fallback.EvaluationResult{CanFallback: !isContextExpired(callCtx)}, err
	}
	if rateLimitResponse := r.applyRateLimit(ctx, candidateModel); rateLimitResponse != nil {
		logging.ComponentEvent("extproc", "fallback_candidate_rate_limited", map[string]interface{}{
			"request_id":      ctx.RequestID,
			"candidate_model": candidateModel,
		})
		return nil, fallback.EvaluationResult{
			CanFallback: true,
			Reason:      "candidate_rate_limited",
		}, fmt.Errorf("fallback candidate %q rejected by rate limit", candidateModel)
	}
	// The primary's reservation ends here; a candidate the budget cannot
	// cover gives way to the next, which may cost less.
	if refusal := r.reserveDispatchSpend(ctx, candidateModel, reqCopy); refusal != nil {
		return nil, fallback.EvaluationResult{
			CanFallback: true,
			Reason:      "candidate_" + refusal.code,
		}, fmt.Errorf("fallback candidate %q refused by the spend budget: %s", candidateModel, refusal.message)
	}

	ctx.projectionObservations = previous
	for _, record := range observations {
		ctx.observeProjection(record)
	}

	r.noteSentPrompt(ctx, dispatch, requestBody)
	notePlacedEffort(dispatch)
	return &fallbackCandidate{
		model: candidateModel, ref: candidateRef, dispatch: dispatch, request: reqCopy, body: requestBody,
		engine: engine, projectedRequest: projected,
		tracedMode: said.VSRReasoningMode, tracedReason: said.VSRReasoningReason,
	}, fallback.EvaluationResult{CanFallback: true}, nil
}

// prepareFallbackCandidateBody returns the candidate's admitted body and the
// projected request it encodes, which grounds the candidate's response guard.
func (r *OpenAIRouter) prepareFallbackCandidateBody(engine *protocolcodec.Engine, request *llmprotocol.Request, dispatch *providerDispatch, ctx *RequestContext) ([]byte, *llmprotocol.Request, error) {
	diagnostics := len(ctx.ProtocolDiagnostics)
	observations := len(*ctx.projectionObservations)
	body, projected, admission, err := r.encodeAndAdmitFallbackBody(engine, request, dispatch, ctx)
	if request.Sampling.AutomaticOutput && isFinalContextOverflow(err) {
		ctx.ProtocolDiagnostics = ctx.ProtocolDiagnostics[:diagnostics]
		*ctx.projectionObservations = (*ctx.projectionObservations)[:observations]
		err = r.compressAutomaticOverflow(ctx, request, dispatch, err)
		if err == nil {
			body, projected, admission, err = r.encodeAndAdmitFallbackBody(engine, request, dispatch, ctx)
		}
	}
	if admission.Source != "" {
		metrics.RecordFinalAdmission(admission.Source, admission.Verdict)
	}
	return body, projected, err
}

func (r *OpenAIRouter) encodeAndAdmitFallbackBody(engine *protocolcodec.Engine, request *llmprotocol.Request, dispatch *providerDispatch, ctx *RequestContext) ([]byte, *llmprotocol.Request, dispatchAdmission, error) {
	dispatchRequest := *request
	model := dispatch.effectiveBackendModel()
	if err := r.applyPromptCachePolicy(&dispatchRequest, ctx, dispatch.targetFormat, model); err != nil {
		return nil, nil, dispatchAdmission{}, err
	}
	projected, diagnostics, err := r.projectRequestForBackendWithDiagnostics(ctx, dispatchRequest, model, dispatch.targetFormat)
	if err != nil {
		return nil, nil, dispatchAdmission{}, err
	}
	requestBackendStreamUsage(dispatch.targetFormat, &projected)
	r.requestClientStore(ctx, dispatch.targetFormat, &projected)
	r.keepPromptCached(&projected, ctx, dispatch.targetFormat, model)
	defer projectionGuard(projected)()
	encoded, err := engine.EncodeRequest(dispatch.targetFormat, projected, ctx.ProtocolEnvelope)
	if err != nil {
		return nil, nil, dispatchAdmission{}, err
	}
	appendRequestProjectionDiagnostics(ctx, diagnostics)
	ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, encoded.Diagnostics...)

	// The adapter reads the request of its dispatch from ctx, where the failed one is.
	failed := ctx.SemanticRequest
	ctx.SemanticRequest = request
	body, err := r.adaptProviderRequest(encoded.Body, dispatch, ctx)
	ctx.SemanticRequest = failed
	if err != nil {
		return nil, nil, dispatchAdmission{}, err
	}
	if len(body) == 0 {
		body = encoded.Body
	}
	body, admission, err := r.admitProviderBody(body, request, dispatch, ctx)
	return body, &projected, admission, err
}

func (r *OpenAIRouter) settleFallbackCandidateUsage(ctx *RequestContext, candidate *fallbackCandidate, attemptDuration time.Duration) {
	if r == nil || ctx == nil {
		return
	}
	candidate.takeOver(ctx)
	completionLatency := attemptDuration
	if !ctx.StartTime.IsZero() {
		completionLatency = time.Since(ctx.StartTime)
	}
	// The answer replaces the failed primary's response headers, so the
	// candidate's own call time is its first response time.
	recordNonStreamingFirstResponse(ctx, attemptDuration)
	usage := r.takeNeutralResponseUsage(ctx)
	responseModel := ""
	if ctx.SemanticResponse != nil {
		responseModel = ctx.SemanticResponse.Model
	}
	observeUpstreamResponse(ctx, responseModel, usage)
	r.reportNonStreamingUsage(ctx, completionLatency, usage)
	r.calibrateTokenEstimator(ctx, usage.promptTokens)

	if ctx.FallbackRecord == nil || len(ctx.FallbackRecord.Attempts) == 0 {
		return
	}
	servedAttempt := &ctx.FallbackRecord.Attempts[len(ctx.FallbackRecord.Attempts)-1]
	if ctx.RequestCostPriced {
		servedAttempt.Cost = ctx.RequestCost
		servedAttempt.Currency = ctx.RequestCostCurrency
	}
	fallback.CorrelateExecution(ctx.FallbackRecord)
}

// fallbackProviderAuthorizer resolves provider credentials for user-request fallback attempts,
// preserving request-scoped headers (per-user/injected API keys) alongside static configuration.
func (r *OpenAIRouter) fallbackProviderAuthorizer(
	reqCtx *RequestContext,
	profile *config.ProviderProfile,
	model string,
) (func(context.Context, *http.Request) error, error) {
	provider, providerAuth, err := resolveProviderAuth(profile)
	if err != nil {
		return nil, err
	}
	if profile.Caller() {
		// The same contract as primary dispatch: only the client's own login,
		// and the attempt fails before the call without it.
		present, err := callerCredentialAuthorizer(reqCtx, profile)
		if err != nil {
			return nil, err
		}
		return func(_ context.Context, request *http.Request) error {
			present(request)
			return nil
		}, nil
	}
	if profile.Delegated() {
		// The same contract as primary dispatch: only the request's delegated
		// credential, and the attempt fails before the call without it.
		credential, ok := requestDelegatedCredential(reqCtx)
		if !ok {
			return nil, principal.ErrCredentialMissing
		}
		if providerAuth.Strategy == "none" || providerAuth.Header == "" {
			return nil, fmt.Errorf("delegated backend has no auth header to carry the credential")
		}
		return func(_ context.Context, request *http.Request) error {
			value := credential
			if providerAuth.Prefix != "" {
				value = providerAuth.Prefix + " " + credential
			}
			request.Header.Set(providerAuth.Header, value)
			return nil
		}, nil
	}
	if providerAuth.Strategy == "none" {
		return nil, nil
	}
	var headers map[string]string
	if reqCtx != nil {
		headers = reqCtx.Headers
	}
	return func(_ context.Context, request *http.Request) error {
		var accessKey string
		if r != nil && r.CredentialResolver != nil {
			var keyErr error
			accessKey, keyErr = r.CredentialResolver.KeyForProvider(provider, model, headers)
			if keyErr != nil {
				return fmt.Errorf("resolve credential for provider %s: %w", provider, keyErr)
			}
		} else if r != nil && r.Config != nil {
			accessKey = authz.NewStaticConfigProvider(r.Config).GetKey(provider, model, headers)
		}
		if accessKey == "" {
			return nil
		}
		if providerAuth.Prefix != "" {
			accessKey = providerAuth.Prefix + " " + accessKey
		}
		request.Header.Set(providerAuth.Header, accessKey)
		return nil
	}, nil
}

// dispatchFallbackHTTP issues a network request to the candidate backend via the connector.
func (r *OpenAIRouter) dispatchFallbackHTTP(
	ctx context.Context,
	reqCtx *RequestContext,
	dispatch *providerDispatch,
	body []byte,
	orch *fallback.Orchestrator,
) ([]byte, int, error) {
	timeout := 30 * time.Second
	if orch != nil && orch.Policy().PerAttemptTimeout > 0 {
		timeout = orch.Policy().PerAttemptTimeout
	}
	reqHeaders := fallbackRequestHeaders(reqCtx, dispatch, orch)
	tracing.InjectSpanContext(ctx, reqHeaders)
	return r.dispatchProviderHTTP(ctx, reqCtx, dispatch, providerCall{
		name: "fallback_dispatch", body: body,
		headers: reqHeaders, timeout: timeout,
	})
}

// providerCall is a call the Router sends a backend itself, besides the
// credential the connector sets last.
type providerCall struct {
	name    string
	body    []byte
	headers map[string]string
	timeout time.Duration
}

// dispatchProviderHTTP sends call to dispatch's backend through the
// connector, with the request's credential for that backend, within
// call.timeout and ctx's deadline.
func (r *OpenAIRouter) dispatchProviderHTTP(
	ctx context.Context,
	reqCtx *RequestContext,
	dispatch *providerDispatch,
	call providerCall,
) ([]byte, int, error) {
	endpoint, query, err := splitProviderEndpoint(providerEndpointPath(dispatch.profile, dispatch.targetFormat))
	if err != nil {
		return nil, 0, err
	}
	authorize, err := r.fallbackProviderAuthorizer(reqCtx, dispatch.profile, dispatch.effectiveBackendModel())
	if err != nil {
		return nil, 0, err
	}
	base := providerEndpointScheme(r.Config, dispatch.backendName, dispatch.profile) + "://" + dispatch.backendAddress
	timeout := call.timeout
	if deadline, ok := ctx.Deadline(); ok {
		if remaining := time.Until(deadline); remaining > 0 && remaining < timeout {
			timeout = remaining
		}
	}
	tlsConfig, err := providerTLSConfig(dispatch.profile)
	if err != nil {
		return nil, 0, err
	}
	client, err := connector.New(base, authorize, connector.Options{
		AttemptTimeout: timeout,
		// As much as the Router takes from a client: a conversation with many
		// pictures, which its first model was sent, has to reach a fallback.
		MaxRequestBytes:  int64(llmprotocol.DefaultPolicy().Limits.BodyBytes),
		MaxResponseBytes: 32 << 20,
		MaxErrorBytes:    8 << 10,
		TLSConfig:        tlsConfig,
	})
	if err != nil {
		return nil, 0, err
	}
	defer func() { _ = client.Close() }()

	if ctx == nil {
		ctx = context.Background()
	}
	operation := connector.Operation{
		Name:              call.name,
		Method:            http.MethodPost,
		Path:              endpoint,
		Query:             query,
		SuccessStatusCode: http.StatusOK,
	}
	resp, err := client.DoRequest(ctx, operation, connector.Request{
		Body:    call.body,
		Headers: call.headers,
	})
	if err != nil {
		var connErr *connector.Error
		if errors.As(err, &connErr) && connErr.Kind == connector.KindStatus {
			errBody, _ := connErr.ResponseBody()
			return redactCallerCredential(reqCtx, errBody), connErr.StatusCode, err
		}
		return nil, 0, err
	}
	return resp.Body, resp.StatusCode, nil
}

// buildFallbackImmediateResponse constructs the terminal HTTP 200 response. It
// carries the public set of any routed response, as the native gateway's
// fallback answer does through the response phases; the trace counts the
// attempts it took.
func (r *OpenAIRouter) buildFallbackImmediateResponse(
	responseBody []byte,
	contentType string,
	ctx *RequestContext,
	extraHeaders ...*core.HeaderValueOption,
) *ext_proc.ProcessingResponse {
	if contentType == "" {
		contentType = "application/json"
	}
	builder := newResponseHeaderMutationBuilder()
	builder.addString("content-type", contentType)
	builder.addKeystone(ctx)
	builder.addPublicRoutingHeaders(ctx)
	builder.addWarnings(ctx)
	setHeaders := builder.setHeaders
	if len(extraHeaders) > 0 {
		setHeaders = append(setHeaders, extraHeaders...)
	}
	if ctx != nil && ctx.RequestCostPriced {
		hasCost := false
		for _, h := range extraHeaders {
			if h != nil && h.GetHeader() != nil && h.GetHeader().GetKey() == headers.VSRCost {
				hasCost = true
				break
			}
		}
		if !hasCost {
			setHeaders = append(setHeaders, &core.HeaderValueOption{
				Header: &core.HeaderValue{
					Key:      headers.VSRCost,
					RawValue: []byte(strconv.FormatFloat(ctx.RequestCost, 'f', -1, 64)),
				},
			})
			if ctx.RequestCostCurrency != "" {
				setHeaders = append(setHeaders, &core.HeaderValueOption{
					Header: &core.HeaderValue{
						Key:      headers.VSRCostCurrency,
						RawValue: []byte(ctx.RequestCostCurrency),
					},
				})
			}
			if ctx.RequestCostSource != "" {
				setHeaders = append(setHeaders, &core.HeaderValueOption{
					Header: &core.HeaderValue{
						Key:      headers.VSRCostSource,
						RawValue: []byte(ctx.RequestCostSource),
					},
				})
			}
		}
	}

	return &ext_proc.ProcessingResponse{
		Response: &ext_proc.ProcessingResponse_ImmediateResponse{
			ImmediateResponse: &ext_proc.ImmediateResponse{
				Status: &typev3.HttpStatus{
					Code: typev3.StatusCode_OK,
				},
				Headers: &ext_proc.HeaderMutation{
					SetHeaders: setHeaders,
				},
				Body: responseBody,
			},
		},
	}
}

// fallbackOutcomeSource is the source of the outcome the fallback audit
// appends to a request's replay record.
const fallbackOutcomeSource = routerreplay.OutcomeSourceFallback

// recordFallbackExecution persists one bounded terminal audit record containing
// every correlated attempt. It runs for success, exhaustion, cancellation, and
// policy rejection so replay consumers never have to infer missing attempts.
// A record without attempts is a chain that never started, because the first
// model answered, so it leaves no outcome.
func (r *OpenAIRouter) recordFallbackExecution(ctx *RequestContext) {
	if ctx == nil || ctx.FallbackRecord == nil || len(ctx.FallbackRecord.Attempts) == 0 || ctx.FallbackAuditRecorded {
		return
	}

	record := *fallback.CorrelateExecution(ctx.FallbackRecord)
	record.Attempts = append([]fallback.AttemptOutcome(nil), record.Attempts...)
	for i := range record.Attempts {
		record.Attempts[i].ErrorMessage = boundedFallbackAuditText(record.Attempts[i].ErrorMessage, 1024)
	}
	executionJSON, err := json.Marshal(record)
	if err != nil {
		logging.ComponentErrorEvent("extproc", "fallback_outcome_encode_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"error":      err.Error(),
		})
		return
	}

	selectedModel := record.SelectedModel
	if selectedModel == "" {
		selectedModel = record.InitialModel
	}
	verdict := "failed"
	switch record.FinalStatus {
	case "succeeded":
		verdict = "completed"
	case "policy_blocked":
		verdict = "blocked"
	}
	logging.ComponentEvent("extproc", "fallback_execution_complete", map[string]interface{}{
		"request_id":        record.RequestID,
		"session_id":        record.SessionID,
		"conversation_id":   record.ConversationID,
		"initial_model":     record.InitialModel,
		"selected_model":    record.SelectedModel,
		"attempts":          len(record.Attempts),
		"total_duration_ms": record.TotalDuration.Milliseconds(),
		"final_status":      record.FinalStatus,
		"usage":             record.UsageSummary,
		"execution_record":  string(executionJSON),
	})

	recorder := ctx.RouterReplayRecorder
	if recorder == nil && r != nil {
		recorder = r.ReplayRecorder
	}
	// Replay already records a primary response that ends the chain before
	// a candidate is tried.
	primaryResponseEndedChain := record.FinalStatus == "non_retryable" && len(record.Attempts) == 1 &&
		!record.Attempts[0].LocalReply && record.Attempts[0].StatusCode >= http.StatusMultipleChoices
	if recorder == nil || ctx.RouterReplayID == "" || primaryResponseEndedChain {
		ctx.FallbackAuditRecorded = true
		return
	}
	metadata := map[string]string{
		"initial_model":          record.InitialModel,
		"fallback_model":         record.SelectedModel,
		"attempts":               strconv.Itoa(len(record.Attempts)),
		"final_status":           record.FinalStatus,
		"billable_total_tokens":  strconv.Itoa(record.UsageSummary.BillableTotalTokens),
		"discarded_total_tokens": strconv.Itoa(record.UsageSummary.DiscardedTotalTokens),
		"execution_record":       string(executionJSON),
	}
	addFailoverOutcomeMetadata(ctx, record, metadata)
	outcome := routerreplay.Outcome{
		Timestamp: time.Now().UTC(),
		Source:    fallbackOutcomeSource,
		Target:    "request",
		TargetRef: selectedModel,
		Verdict:   verdict,
		Reason:    record.FinalStatus,
		Metadata:  metadata,
	}
	if err := recorder.AppendOutcome(ctx.RouterReplayID, outcome); err != nil {
		logging.ComponentErrorEvent("extproc", "fallback_outcome_persist_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"replay_id":  ctx.RouterReplayID,
			"error":      err.Error(),
		})
		return
	}
	ctx.FallbackAuditRecorded = true
}

func boundedFallbackAuditText(value string, maxRunes int) string {
	if maxRunes <= 0 {
		return ""
	}
	runes := []rune(value)
	if len(runes) <= maxRunes {
		return value
	}
	return string(runes[:maxRunes])
}

// rollbackFallbackContext restores RequestContext to the primary attempt's state
// when a candidate fails finalized stream encoding or wire validation.
func (r *OpenAIRouter) rollbackFallbackContext(
	ctx *RequestContext,
	primaryModel string,
	primaryStatusCode int,
	origPath string,
	origDiags []llmprotocol.Diagnostic,
	wasStreaming bool,
	origTargetFormat llmprotocol.WireFormat,
) {
	if ctx == nil {
		return
	}
	ctx.RequestModel = primaryModel
	ctx.VSRSelectedModel = primaryModel
	ctx.ResponsePath = origPath
	ctx.UpstreamStatusCode = primaryStatusCode
	ctx.TargetFormat = origTargetFormat
	ctx.ProtocolDiagnostics = origDiags
	ctx.IsStreamingResponse = wasStreaming
	ctx.ResponseVendor = ""
	ctx.SemanticResponse = nil
	ctx.ResponseEnvelope = llmprotocol.Envelope{}
	ctx.ResponseUnknownFields = false
	ctx.RequestCostPriced = false
	ctx.RequestCost = 0
	ctx.RequestCostCurrency = ""
	ctx.RequestCostSource = ""
	ctx.ResponseGuard = nil
	ctx.PrimaryOutputDigest = ""
	ctx.PrimaryOutputChars = 0
	ctx.PrimaryOutputStop = ""
	r.updateRouterReplayStatus(ctx, primaryStatusCode, wasStreaming)
}

// fallbackStreamTextDeltaBytes bounds the text in one delta of a fallback answer
// that is encoded again because its first stream failed wire validation, as a
// stream with one text frame over the SSE frame limit does.
const fallbackStreamTextDeltaBytes = 64 * 1024

func isContextExpired(ctx context.Context) bool {
	if ctx == nil {
		return false
	}
	if ctx.Err() != nil {
		return true
	}
	if deadline, ok := ctx.Deadline(); ok && !deadline.After(time.Now()) {
		return true
	}
	return false
}
