package extproc

import (
	"bytes"
	"errors"
	"net/http"
	"slices"
	"strconv"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

func (r *OpenAIRouter) handleNonStreamingResponseBody(
	responseBody []byte,
	ctx *RequestContext,
	completionLatency time.Duration,
	bodyReplaced bool,
) *ext_proc.ProcessingResponse {
	diagnosticsBeforeBody := len(ctx.ProtocolDiagnostics)
	semanticResponse, err := r.decodeClientResponse(responseBody, ctx)
	if err != nil {
		metrics.RecordRequestError(ctx.RequestModel, "parse_error")
		decodeEvent := map[string]interface{}{
			"request_id":     ctx.RequestID,
			"backend_format": ctx.TargetFormat,
			"client_format":  ctx.SourceFormat,
			"error":          err.Error(),
		}
		// Log the private cause while keeping the client-facing message generic.
		if cause := errors.Unwrap(err); cause != nil {
			decodeEvent["cause"] = cause.Error()
		}
		logging.ComponentErrorEvent("extproc", "neutral_response_decode_failed", decodeEvent)
		return r.invalidUpstreamResponse(ctx, "The selected model returned an invalid response")
	}
	if retried := r.retryRefusedAnswer(ctx, semanticResponse); retried != nil {
		return retried
	}
	second, err := r.structuredOutputAnswer(ctx, semanticResponse, diagnosticsBeforeBody)
	if err != nil {
		r.settleNonStreamingUsage(ctx, semanticResponse, completionLatency)
		return r.refuseStructuredOutput(ctx, err)
	}
	if second != nil {
		semanticResponse, completionLatency = second, time.Since(ctx.StartTime)
	}
	decodedDiagnosticsEnd := len(ctx.ProtocolDiagnostics)
	clientBody := responseBody
	// Same-format Chat usually forwards upstream bytes. When codec translation
	// changed those bytes (for example, by dropping provider decorations or the
	// separator after reasoning), or a second call answered in their place, send
	// the translated response instead.
	rewriteClientBody := second != nil || requiresClientResponseRewrite(ctx) || ctx.ResponseBodyNeedsRewrite
	if rewriteClientBody {
		clientBody, err = r.encodeClientResponse(*semanticResponse, ctx)
		if err != nil {
			return r.invalidUpstreamResponse(ctx, "The selected model returned an incompatible response")
		}
		ctx.ProtocolDiagnostics = deduplicateReencodedResponseDiagnostics(
			ctx.ProtocolDiagnostics, diagnosticsBeforeBody, decodedDiagnosticsEnd,
		)
	}
	r.settleNonStreamingUsage(ctx, semanticResponse, completionLatency)
	if goneOn, body := r.escalateAnswer(ctx, semanticResponse, diagnosticsBeforeBody); goneOn != nil {
		semanticResponse, clientBody, rewriteClientBody = goneOn, body, true
	}

	r.updateKVAddressRegistry(ctx)
	cacheable := r.cacheableClientResponse(clientBody, rewriteClientBody, *semanticResponse, ctx)

	blocked, finalBody, headerOptions := r.finalizeResponsePolicy(ctx, semanticResponse, clientBody)
	warnings, hasBufferedWarnings := bufferedWarnings(ctx)
	if blocked != nil {
		// The refusal replaces the answer, and no later phase sees it.
		immediate := blocked.GetImmediateResponse()
		r.failAnsweredRouterReplay(ctx, int(immediate.GetStatus().GetCode()), immediate.GetBody(), "request_rejected")
		return blocked
	}
	// The cache keeps the answer the client receives: the guard passed it, and
	// a rule with details wrote its note into it.
	if !bytes.Equal(finalBody, clientBody) {
		cacheable = finalBody
	}
	r.updateResponseCache(ctx, cacheable)

	response := buildResponseBodyContinueResponse(nil, nil)
	if len(headerOptions) > 0 {
		response.GetResponseBody().GetResponse().HeaderMutation = &ext_proc.HeaderMutation{
			SetHeaders: headerOptions,
		}
	}
	if hasBufferedWarnings {
		setResponseBodyHeaderOverwrite(response, headers.VSRWarnings, warnings)
	}
	if reason := refusalFinishReason(ctx); reason != "" {
		setResponseBodyHeaderOverwrite(response, headers.VSRFinishReason, reason)
	}
	if (rewriteClientBody || bodyReplaced || !bytes.Equal(finalBody, clientBody)) &&
		response.GetResponseBody().GetResponse().GetBodyMutation() == nil {
		setResponseBodyMutation(response, finalBody)
	}
	return response
}

// settleNonStreamingUsage settles the usage of a buffered answer: rate limits,
// cost, spend, session telemetry and the token estimator.
func (r *OpenAIRouter) settleNonStreamingUsage(ctx *RequestContext, response *llmprotocol.Response, completionLatency time.Duration) {
	usage := r.takeNeutralResponseUsage(ctx)
	observeUpstreamResponse(ctx, response.Model, usage)
	r.recordReplayUpstream(ctx, response)
	r.reportNonStreamingUsage(ctx, completionLatency, usage)
	r.calibrateTokenEstimator(ctx, usage.promptTokens)
}

// Translation validates and renders the client wire before response policy
// runs. The buffered path renders it again to apply response mutations; a
// warning emitted by both renders describes one loss, not two.
func deduplicateReencodedResponseDiagnostics(
	diagnostics llmprotocol.Diagnostics,
	existingStart, reencodeStart int,
) llmprotocol.Diagnostics {
	existing := diagnostics[existingStart:reencodeStart]
	encoded := diagnostics[reencodeStart:]
	kept := diagnostics[:reencodeStart]
	for _, diagnostic := range encoded {
		if !slices.Contains(existing, diagnostic) {
			kept = append(kept, diagnostic)
		}
	}
	return kept
}

// finalizeResponsePolicy runs the shared response-stage processing across normal and fallback paths:
// the selected decision's response_guard, which blocks or annotates the answer, memory suppression,
// warnings and cost headers, persisting Responses objects, and updating replay audit records.
func (r *OpenAIRouter) finalizeResponsePolicy(
	ctx *RequestContext,
	semanticResponse *llmprotocol.Response,
	clientBody []byte,
) (*ext_proc.ProcessingResponse, []byte, []*core.HeaderValueOption) {
	plan := r.prepareResponsePolicy(ctx, semanticResponse, clientBody)
	if plan.blocked == nil {
		r.finishNativeFallbackResponse(ctx, "")
	} else {
		r.finishNativeFallbackResponse(ctx, "policy_blocked")
	}
	plan.commit()
	if plan.blocked == nil {
		if unavailable := r.responseStoreUnavailable(ctx); unavailable != nil {
			// The client gets 503 here, so the replay records 503, the body it
			// got and a failed lifecycle instead of the success above.
			r.failAnsweredRouterReplay(ctx, http.StatusServiceUnavailable,
				unavailable.GetImmediateResponse().GetBody(), "response_store_unavailable")
			return unavailable, plan.finalBody, nil
		}
	}
	return plan.blocked, plan.finalBody, plan.headerOptions()
}

// responsePolicyPlan separates response-policy evaluation and body mutation
// from irreversible persistence. Fallback can therefore validate the final
// public wire before committing memory, Responses, and replay side effects.
type responsePolicyPlan struct {
	blocked *ext_proc.ProcessingResponse
	// refusal is the error a streaming client receives for blocked.
	refusal *llmprotocol.ProtocolError
	// finalBody is the answer with the guard's notes, which Router Replay
	// keeps at commit: a caller that sends the client another form of it
	// replaces it first.
	finalBody  []byte
	response   *ext_proc.ProcessingResponse
	commitFunc func()
}

func (p *responsePolicyPlan) commit() {
	if p == nil || p.commitFunc == nil {
		return
	}
	commit := p.commitFunc
	p.commitFunc = nil
	commit()
}

func (p *responsePolicyPlan) headerOptions() []*core.HeaderValueOption {
	if p == nil || p.response == nil {
		return nil
	}
	bodyResp := p.response.GetResponseBody()
	if bodyResp == nil || bodyResp.GetResponse() == nil || bodyResp.GetResponse().GetHeaderMutation() == nil {
		return nil
	}
	return bodyResp.GetResponse().GetHeaderMutation().GetSetHeaders()
}

func (r *OpenAIRouter) prepareResponsePolicy(
	ctx *RequestContext,
	semanticResponse *llmprotocol.Response,
	clientBody []byte,
) *responsePolicyPlan {
	if r == nil || ctx == nil || semanticResponse == nil {
		return &responsePolicyPlan{finalBody: clientBody}
	}

	// The guard reads the answer before anything rewrites it, and what it read
	// is recorded before a block returns, so a blocked response leaves the same
	// evidence in Router Replay as a delivered one.
	recordPrimaryOutputDigest(ctx, semanticResponse)
	observeApprovalReviewVerdict(ctx, semanticResponse)
	observeSessionTitle(ctx, semanticResponse)
	ctx.ResponseGuard = r.runResponseGuard(ctx, semanticAssistantContent(semanticResponse), semanticAlternativeContents(semanticResponse)...)
	logResponseGuard(ctx, ctx.ResponseGuard)
	if refused := r.delegatedCredentialRefusal(ctx); refused != nil {
		return &responsePolicyPlan{blocked: r.encodeImmediateResponseForClient(refused, ctx), refusal: ctx.ImmediateProtocolError}
	}
	if rule := ctx.ResponseGuard.blocking(); rule != nil {
		ctx.ResponsePath = headers.ResponsePathBlocked
		refusal := responseGuardRefusal(rule)
		ctx.ImmediateProtocolError = refusal
		return &responsePolicyPlan{
			blocked: r.encodeImmediateResponseForClient(
				r.createErrorResponseOnPath(http.StatusBadRequest, refusal.Message, ctx.ResponsePath), ctx),
			refusal: refusal,
			commitFunc: func() {
				r.recordRouterReplayResponseGuard(ctx)
				r.recordUnscheduledResponseMemoryStore(ctx, "policy_blocked", "response_blocked", false)
			},
		}
	}

	memoryResponse := semanticResponse
	if _, _, suppressed := r.suppressedResponseMemoryStore(ctx); !suppressed {
		if cloned, err := cloneSemanticResponseForCommit(semanticResponse); err == nil {
			memoryResponse = cloned
		} else {
			logging.ComponentErrorEvent("extproc", "response_policy_commit_snapshot_failed", map[string]interface{}{
				"request_id": ctx.RequestID,
				"error":      err.Error(),
			})
		}
	}

	response, finalBody := r.applySemanticResponseWarnings(ctx, semanticResponse, clientBody)
	plan := &responsePolicyPlan{finalBody: finalBody, response: response}
	plan.commitFunc = func() {
		r.recordRouterReplayResponseGuard(ctx)
		r.scheduleSemanticResponseMemoryStore(ctx, memoryResponse)
		addResponseCostHeaders(ctx, response)
		r.persistResponseObject(ctx)
		// A buffered turn whose store write failed records the 503 that
		// replaces the answer. A held stream still releases its answer.
		r.attachRouterReplayResponse(ctx, plan.finalBody, ctx.IsStreamingResponse || ctx.ResponseObjectState == nil || ctx.ResponseObjectState.PersistenceErr == nil)
	}
	return plan
}

func (r *OpenAIRouter) applySemanticResponseWarnings(
	ctx *RequestContext,
	semanticResponse *llmprotocol.Response,
	originalBody []byte,
) (*ext_proc.ProcessingResponse, []byte) {
	response := buildResponseBodyContinueResponse(nil, nil)
	changed, noteCodes := ctx.ResponseGuard.prependNotes(semanticResponse)
	addResponseStageTrace(ctx, response)
	if escalation := ctx.answerEscalation; escalation != nil && escalation.answered {
		// The headers phase named the model that gave the first answer.
		setResponseBodyHeaderOverwrite(response, headers.VSRSelectedModel, ctx.VSRSelectedModel)
		setResponseBodyHeaderOverwrite(response, headers.VSRSelectedReasoningEffort, ctx.dispatchReasoningEffort)
	}
	if !changed {
		return response, originalBody
	}
	diagnosticsBeforeEncode := len(ctx.ProtocolDiagnostics)
	encoded, err := r.encodeClientResponse(*semanticResponse, ctx)
	if err != nil {
		ctx.ProtocolDiagnostics = ctx.ProtocolDiagnostics[:diagnosticsBeforeEncode]
		logging.ComponentErrorEvent("extproc", "neutral_response_warning_encode_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"format":     ctx.SourceFormat,
			"error":      err.Error(),
		})
		return response, originalBody
	}
	ctx.ProtocolDiagnostics = deduplicateReencodedResponseDiagnostics(
		ctx.ProtocolDiagnostics, 0, diagnosticsBeforeEncode,
	)
	setResponseBodyMutation(response, encoded)
	ctx.ResponseGuard.bodyNoteCodes = noteCodes
	return response, encoded
}

// addResponseStageTrace rewrites x-vsr-trace once the guard has read the
// answer, so it carries the guard's outcome and its signals the
// response-stage matches, and once a structured output pass made a second
// call, which a benchmark receipt counts: the response headers phase wrote
// the trace before the body existed. Only for a caller allowed the debug
// headers.
func addResponseStageTrace(ctx *RequestContext, response *ext_proc.ProcessingResponse) {
	if ctx.ResponseGuard == nil && (ctx.structuredOutputPass == nil || !ctx.structuredOutputPass.answered) {
		return
	}
	if trace := responseTrace(ctx); trace != "" {
		setResponseBodyHeaderOverwrite(response, headers.VSRTrace, trace)
	}
}

// addResponseCostHeaders reports the cost of a buffered response, billed or
// priced, and its reasoning tokens. A streamed response has already sent its
// headers by the time usage arrives; its client reads a billed cost and the
// reasoning tokens in the stream's usage.
func addResponseCostHeaders(ctx *RequestContext, response *ext_proc.ProcessingResponse) {
	if ctx == nil {
		return
	}
	addResponseBudgetHeaders(ctx, response)
	if ctx.reasoningTokens > 0 {
		setResponseBodyHeader(response, headers.VSRReasoningTokens, strconv.Itoa(ctx.reasoningTokens))
	}
	if !ctx.RequestCostPriced {
		return
	}
	setResponseBodyHeader(response, headers.VSRCost, strconv.FormatFloat(ctx.RequestCost, 'f', -1, 64))
	if ctx.RequestCostCurrency != "" {
		setResponseBodyHeader(response, headers.VSRCostCurrency, ctx.RequestCostCurrency)
	}
	if ctx.RequestCostSource != "" {
		setResponseBodyHeader(response, headers.VSRCostSource, ctx.RequestCostSource)
	}
}

// setResponseBodyHeader sets one response header from the body phase, merging
// with any header mutation the response already carries.
func setResponseBodyHeader(response *ext_proc.ProcessingResponse, key, value string) {
	setResponseBodyHeaderWithAction(response, key, value, core.HeaderValueOption_APPEND_IF_EXISTS_OR_ADD)
}

func setResponseBodyHeaderOverwrite(response *ext_proc.ProcessingResponse, key, value string) {
	setResponseBodyHeaderWithAction(response, key, value, core.HeaderValueOption_OVERWRITE_IF_EXISTS_OR_ADD)
}

func setResponseBodyHeaderWithAction(response *ext_proc.ProcessingResponse, key, value string, action core.HeaderValueOption_HeaderAppendAction) {
	bodyResponse, ok := response.Response.(*ext_proc.ProcessingResponse_ResponseBody)
	if !ok {
		return
	}
	if bodyResponse.ResponseBody.Response == nil {
		bodyResponse.ResponseBody.Response = &ext_proc.CommonResponse{}
	}
	opt := &core.HeaderValueOption{
		Header: &core.HeaderValue{
			Key:      key,
			RawValue: []byte(value),
		},
		AppendAction: action,
	}
	if hm := bodyResponse.ResponseBody.Response.HeaderMutation; hm != nil {
		hm.SetHeaders = append(hm.SetHeaders, opt)
		return
	}
	bodyResponse.ResponseBody.Response.HeaderMutation = &ext_proc.HeaderMutation{
		SetHeaders: []*core.HeaderValueOption{opt},
	}
}

func setResponseBodyMutation(response *ext_proc.ProcessingResponse, body []byte) {
	bodyResponse, ok := response.Response.(*ext_proc.ProcessingResponse_ResponseBody)
	if !ok {
		return
	}
	if bodyResponse.ResponseBody.Response == nil {
		bodyResponse.ResponseBody.Response = &ext_proc.CommonResponse{}
	}
	bodyResponse.ResponseBody.Response.BodyMutation = &ext_proc.BodyMutation{
		Mutation: &ext_proc.BodyMutation_Body{
			Body: body,
		},
	}
	if bodyResponse.ResponseBody.Response.HeaderMutation == nil {
		bodyResponse.ResponseBody.Response.HeaderMutation = &ext_proc.HeaderMutation{}
	}
	// A body rewrite invalidates the upstream byte count. Let Envoy derive the
	// correct framing instead of forwarding a stale content-length.
	ensureHeaderRemoved(bodyResponse.ResponseBody.Response.HeaderMutation, "content-length")
}

func setResponseContentType(response *ext_proc.ProcessingResponse, contentType string) {
	bodyResponse, ok := response.Response.(*ext_proc.ProcessingResponse_ResponseBody)
	if !ok {
		return
	}
	if bodyResponse.ResponseBody.Response == nil {
		bodyResponse.ResponseBody.Response = &ext_proc.CommonResponse{}
	}
	if bodyResponse.ResponseBody.Response.HeaderMutation == nil {
		bodyResponse.ResponseBody.Response.HeaderMutation = &ext_proc.HeaderMutation{}
	}
	mutation := bodyResponse.ResponseBody.Response.HeaderMutation
	for _, option := range mutation.SetHeaders {
		if option.GetHeader().GetKey() != "content-type" {
			continue
		}
		option.Header.Value = ""
		option.Header.RawValue = []byte(contentType)
		option.AppendAction = core.HeaderValueOption_OVERWRITE_IF_EXISTS_OR_ADD
		return
	}
	mutation.SetHeaders = append(mutation.SetHeaders, &core.HeaderValueOption{
		Header: &core.HeaderValue{
			Key:      "content-type",
			RawValue: []byte(contentType),
		},
		AppendAction: core.HeaderValueOption_OVERWRITE_IF_EXISTS_OR_ADD,
	})
}

func isResponseAPIRequest(ctx *RequestContext) bool {
	return ctx != nil && ctx.SourceFormat == llmprotocol.OpenAIResponsesV1
}

// cacheableClientResponse returns the bytes that may be persisted as the public
// response. A cache partition is keyed on the ingress protocol and may be
// served to a request that never touches the same backend, so an entry holds
// only the canonical contract.
//
// A same-format response is forwarded to the client verbatim, so when the
// upstream added members its wire contract does not declare, such as a
// gateway's own cost or trace fields, those bytes still carry them. Persisting
// them would replay one request's gateway metadata to later clients.
// Re-encoding from the neutral response yields the canonical equivalent. When
// that encode fails, nothing is cached: a miss is recoverable, a wrong entry
// is not.
//
// A rewrite that replayed the envelope's bytes, such as the answer separator's
// in-place trim, carries the same risk as a verbatim forward: it still
// preserves whatever the upstream wrote outside the wire contract, so it needs
// the same canonical re-encode rather than the trust a fresh render earns.
func (r *OpenAIRouter) cacheableClientResponse(
	clientBody []byte,
	rewritten bool,
	response llmprotocol.Response,
	ctx *RequestContext,
) []byte {
	if ctx == nil || !ctx.ResponseUnknownFields || (rewritten && !ctx.ResponseClientBodyReplayed) {
		return clientBody
	}
	canonical, err := r.encodeCanonicalClientResponse(response, ctx)
	if err != nil {
		logging.ComponentWarnEvent("extproc", "cache_write_skipped_noncanonical_response", map[string]interface{}{
			"request_id": ctx.RequestID,
			"format":     ctx.SourceFormat,
			"vendor":     string(ctx.ResponseVendor),
			"error":      err.Error(),
		})
		return nil
	}
	return canonical
}
