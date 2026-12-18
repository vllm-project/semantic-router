package extproc

import (
	"context"
	"strings"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
)

// handleRequestHeaders processes the request headers.
func (r *OpenAIRouter) handleRequestHeaders(v *ext_proc.ProcessingRequest_RequestHeaders, ctx *RequestContext) (*ext_proc.ProcessingResponse, error) {
	ctx.StartTime = time.Now()

	// Skip-processing would bypass the listener's model allow-list,
	// strict entrypoint names, and entrypoint client keys.
	method, path := captureRequestHeaders(v, ctx, r.skipProcessingEnabled() && ctx.ListenerModels == nil && !r.targetAdmissionRequired())
	clientTarget := path
	// A path under the listener's API prefix is read as the API's own path.
	if canonical := r.apiRequestTarget(ctx, path); canonical != path {
		ctx.Headers[":path"] = canonical
		path = canonical
	}
	r.captureDelegatedCredential(ctx)
	r.captureCallerCredential(ctx)
	if r.Config != nil {
		ctx.sessionIDHeaders = r.Config.Headers.SessionIDHeaderNames()
		ctx.identity = r.Config.Authz.Identity
	}
	r.gateDebugHeaders(ctx)
	// A request without trace context joins its agent run's trace.
	run := r.requestTraceRun(ctx)
	ctx.TraceContext = tracing.WithRunParent(tracing.ExtractTraceContext(ctx.TraceContext, ctx.Headers), run)
	span := startRequestHeaderSpan(v, ctx)
	if run.SessionID != "" {
		span.SetAttributes(run.Attributes()...)
	}
	setRequestHeaderSpanAttributes(span, ctx, method, path)
	// The listener's grant reads the path the client sent, before the
	// skip-processing opt-out and before any phase rewrites it.
	if rejected := r.listenerPathRejection(method, clientTarget, ctx); rejected != nil {
		return rejected, nil
	}
	if rejected := r.benchmarkConfigPrecondition(ctx); rejected != nil {
		return rejected, nil
	}

	detectSourceFormat(path, ctx)
	// With Router-owned Responses, even a public request may name retained
	// history belonging to another alias. Its object operation needs admission.
	if ctx.SourceFormat == llmprotocol.OpenAIResponsesV1 && (r.ResponseAPIFilter != nil || (r.Config != nil && r.Config.ResponseAPI.Enabled)) {
		ctx.SkipProcessing = false
	}
	applyHeaderPassThroughPolicy(ctx)

	// Router Replay contains captured request, response, and tool data. It is a
	// management API only: the public inference listener must fail closed even
	// when a caller supplies the otherwise valid skip-processing opt-out.
	if isRouterReplayRequestTarget(path) {
		return r.createErrorResponse(404, "endpoint not found"), nil
	}

	// Model discovery is a Router-owned response and always checks visibility.
	if modelsResp := r.handleModelsRequestHeaders(method, path, ctx); modelsResp != nil {
		ctx.SkipProcessing = false
		detectStreamingExpectation(ctx)
		return modelsResp, nil
	}

	// Honor x-vsr-skip-processing as early as possible: once captured we bypass
	// every router-side header check (replay API, validation, response-API
	// translation) and emit a plain CONTINUE so the request flows through.
	// Streaming detection still runs because the same flag drives mode selection
	// for downstream filters and is cheap; the body and response handlers will
	// also short-circuit in the no-op path.
	if ctx.SkipProcessing {
		detectStreamingExpectation(ctx)
		mutation := buildLooperInternalHeaderRemovalMutation(ctx.identity)
		r.appendDelegatedCredentialRemoval(mutation)
		mutation.RemoveHeaders = append(mutation.RemoveHeaders, r.protectionReleaseHeaderForRemoval()...)
		// Per-user keys reach a provider only as its credential, which a
		// skipped request never gets.
		mutation.RemoveHeaders = append(mutation.RemoveHeaders, r.CredentialResolver.HeadersToStrip()...)
		if isAzureOpenAIPath(path) {
			mutation.RemoveHeaders = append(mutation.RemoveHeaders, azureAPIKeyHeader)
		}
		// No later reply sets a provider path for a skipped request.
		forwardAPIPath(mutation, clientTarget, path)
		response := newContinueRequestHeadersResponse(mutation)
		if requestCarriesHeader(v, headers.VSRRouteModel) {
			// A caller-supplied route key may have selected a provider route
			// before ext_proc ran. Skip-processing does not materialize a
			// provider path, so remove the untrusted key and re-evaluate onto
			// the default route, which owns the ingress path-prefix rewrite.
			response.GetRequestHeaders().GetResponse().ClearRouteCache = true
		}
		return response, nil
	}

	detectStreamingExpectation(ctx)
	if responseAPIResp, err := r.handleResponseAPIRequestHeaders(method, path, ctx); err != nil || responseAPIResp != nil {
		if method == "GET" || method == "DELETE" {
			// A cached object would outlive key rotation or removal of its alias.
			appendImmediateResponseHeader(responseAPIResp, "cache-control", "no-store")
		}
		return responseAPIResp, err
	}
	if videosResp, err := r.handleVideosRequestHeaders(method, path, ctx); err != nil || videosResp != nil {
		return videosResp, err
	}
	validationResp, requiresBody := r.classifyRequestHeaders(method, path)
	if validationResp != nil {
		return validationResp, nil
	}
	// Envoy sends no body stage after end_of_stream headers, so reject here.
	if requiresBody && v.RequestHeaders.GetEndOfStream() {
		return r.rejectBodylessInferenceRequest(ctx), nil
	}
	mutation := r.buildRequestHeadersMutation(ctx, path)
	// The request-body reply sets the provider's path over this one. Setting
	// it here too keeps the prefix from the upstream whichever reply follows.
	forwardAPIPath(mutation, clientTarget, path)
	return newContinueRequestHeadersResponse(mutation), nil
}

func (r *OpenAIRouter) buildRequestHeadersMutation(ctx *RequestContext, path string) *ext_proc.HeaderMutation {
	mutation := buildIdentityEncodingRequestMutation(ctx.identity)
	r.appendDelegatedCredentialRemoval(mutation)
	mutation.RemoveHeaders = append(mutation.RemoveHeaders, r.protectionReleaseHeaderForRemoval()...)
	if isAzureOpenAIPath(path) {
		// The Azure client key authenticates to the Router, never to a provider.
		mutation.RemoveHeaders = append(mutation.RemoveHeaders, azureAPIKeyHeader)
	}
	return mutation
}

// apiRequestTarget is path as the API the request asks for answers it: under
// the prefixes of the listener the request arrived on. A standalone session
// knows them, and an Envoy gateway names the listener in x-vsr-listener. A
// request with neither is read under any listener's, so a client that an
// Envoy lets name the listener can only narrow the prefixes it is read under.
func (r *OpenAIRouter) apiRequestTarget(ctx *RequestContext, path string) string {
	if ctx != nil && ctx.APIPath != nil {
		return config.PrefixedRequestTarget(path, ctx.APIPath)
	}
	if r.Config == nil {
		return path
	}
	if ctx != nil && ctx.GatewayListener != "" {
		// A name the configuration does not have mounts no prefix; the
		// listener's grant answers it 503 (listenerPathRejection).
		listener, _ := r.Config.ListenerByName(ctx.GatewayListener)
		return config.PrefixedRequestTarget(path, listener.APIPath)
	}
	return r.Config.APIRequestTarget(path)
}

// forwardAPIPath makes a request-header reply forward the API's own path when
// the client sent it under a listener's API prefix. The request-body reply
// sets the provider's path, but a reply that sets none would leave the
// gateway forwarding the prefix, which no provider serves.
func forwardAPIPath(mutation *ext_proc.HeaderMutation, clientTarget, apiTarget string) {
	if apiTarget == clientTarget {
		return
	}
	mutation.SetHeaders = append(mutation.SetHeaders, &core.HeaderValueOption{Header: &core.HeaderValue{
		Key: ":path", RawValue: []byte(apiTarget),
	}})
}

func startRequestHeaderSpan(
	v *ext_proc.ProcessingRequest_RequestHeaders,
	ctx *RequestContext,
) trace.Span {
	baseCtx := ctx.TraceContext
	if baseCtx == nil {
		baseCtx = context.Background()
	}
	headerMap := make(map[string]string, len(v.RequestHeaders.Headers.Headers))
	for _, header := range v.RequestHeaders.Headers.Headers {
		headerMap[header.Key] = extractHeaderValue(header)
	}

	ctx.TraceContext = tracing.ExtractTraceContext(baseCtx, headerMap)
	spanCtx, span := tracing.StartSpan(
		ctx.TraceContext,
		tracing.SpanRequest,
		trace.WithSpanKind(trace.SpanKindServer),
	)
	ctx.TraceContext = spanCtx
	// Internal hops charge auxiliary calls to the inherited parent meter;
	// their own replay records defer generation costs to that parent too.
	if ctx.Hop == nil {
		ctx.TraceContext, ctx.ModelCallMeter = modelservice.WithRequestMeter(spanCtx)
	}
	ctx.RequestSpan = span
	return span
}

func captureRequestHeaders(
	v *ext_proc.ProcessingRequest_RequestHeaders,
	ctx *RequestContext,
	skipProcessingGateEnabled bool,
) (string, string) {
	requestHeaders := v.RequestHeaders.Headers
	var acceptEncoding []string
	for _, header := range requestHeaders.Headers {
		headerValue := extractHeaderValue(header)
		ctx.Headers[header.Key] = headerValue

		// HTTP/2 lowercases header names, but we accept either case for the
		// external skip-processing opt-out so upstream filters do not have to
		// worry about casing. Internal request authentication runs after all
		// headers have been captured so header order cannot affect validation.
		lowerKey := strings.ToLower(header.Key)
		// Accept-Encoding is a list, so its field lines form one value (RFC 9110
		// section 5.3) that upstream encoding negotiation judges as a whole.
		// Other repeated headers keep the last line, as before.
		if lowerKey == "accept-encoding" {
			acceptEncoding = append(acceptEncoding, headerValue)
			ctx.Headers[header.Key] = strings.Join(acceptEncoding, ", ")
		}
		if lowerKey == headers.RequestID {
			ctx.RequestID = headerValue
		}
		// The x-vsr-skip-processing opt-out is gated by the deployment-level
		// global.router.skip_processing.enabled flag. When disabled (the
		// default), the header is ignored entirely so an unauthenticated
		// upstream caller cannot bypass router policy by injecting it.
		if skipProcessingGateEnabled &&
			lowerKey == headers.VSRSkipProcessing &&
			strings.EqualFold(strings.TrimSpace(headerValue), "true") {
			ctx.SkipProcessing = true
		}
	}
	markLooperHop(ctx)

	method := ctx.Headers[":method"]
	path := ctx.Headers[":path"]
	logging.ComponentDebugEvent("extproc", "request_headers_captured", map[string]interface{}{
		"request_id":      ctx.RequestID,
		"method":          method,
		"path":            path,
		"header_count":    len(requestHeaders.Headers),
		"looper_request":  ctx.LooperRequest,
		"skip_processing": ctx.SkipProcessing,
	})

	return method, path
}

func setRequestHeaderSpanAttributes(
	span trace.Span,
	ctx *RequestContext,
	method string,
	path string,
) {
	route, kind := requestTraceRoute(path)
	if kind == "inference" && ctx.LooperRequest {
		kind = "inference_internal"
	}
	ctx.TraceTrafficKind = kind
	switch method {
	case "GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS":
	default:
		method = "OTHER"
	}
	if ctx.RequestID != "" {
		tracing.SetSpanAttributes(
			span,
			attribute.String(tracing.AttrRequestID, ctx.RequestID),
		)
	}

	tracing.SetSpanAttributes(
		span,
		attribute.String(tracing.AttrHTTPMethod, method),
		attribute.String(tracing.AttrHTTPPath, route),
		attribute.String("http.route", route),
		attribute.String("traffic.kind", kind),
	)
}

func detectStreamingExpectation(ctx *RequestContext) {
	accept, ok := ctx.Headers["accept"]
	if !ok {
		return
	}

	if strings.Contains(strings.ToLower(accept), "text/event-stream") {
		ctx.ExpectStreamingResponse = true
		logging.ComponentDebugEvent("extproc", "streaming_expectation_detected", map[string]interface{}{
			"request_id": ctx.RequestID,
			"source":     "accept_header",
		})
	}
}

// requestCarriesHeader reports whether the client's request carried name,
// which markLooperHop may since have dropped from the context.
func requestCarriesHeader(v *ext_proc.ProcessingRequest_RequestHeaders, name string) bool {
	for _, header := range v.RequestHeaders.GetHeaders().GetHeaders() {
		if strings.EqualFold(header.GetKey(), name) && extractHeaderValue(header) != "" {
			return true
		}
	}
	return false
}

func extractHeaderValue(header interface {
	GetValue() string
	GetRawValue() []byte
},
) string {
	headerValue := header.GetValue()
	if headerValue == "" && len(header.GetRawValue()) > 0 {
		return string(header.GetRawValue())
	}
	return headerValue
}

func buildIdentityEncodingRequestMutation(identity config.IdentityConfig) *ext_proc.HeaderMutation {
	return &ext_proc.HeaderMutation{
		SetHeaders: []*core.HeaderValueOption{{
			Header: &core.HeaderValue{
				Key:   "accept-encoding",
				Value: "identity",
			},
		}},
		RemoveHeaders: providerBoundRemovals(identity),
	}
}

// hopByHopDropList is the set of HTTP framing headers we strip from
// ctx.Headers before any downstream filter or body-phase routing sees
// them. Envoy already strips most of these from the request before
// extproc receives it; we re-apply the policy as defense-in-depth and
// to make the contract explicit in code.
var hopByHopDropList = []string{
	"host",
	"content-length",
	"connection",
	"keep-alive",
	"proxy-connection",
	"transfer-encoding",
	"upgrade",
	"te",
	"trailer",
	"expect",
}

// applyHeaderPassThroughPolicy enforces the request-header pass-through
// contract by stripping transport framing from the semantic request view.
// Provider headers are supplied by the selected provider profile rather than
// copied from an untrusted client request.
func applyHeaderPassThroughPolicy(ctx *RequestContext) {
	if ctx == nil || ctx.Headers == nil {
		return
	}

	for _, name := range hopByHopDropList {
		delete(ctx.Headers, name)
	}
}

func newContinueRequestHeadersResponse(headerMutation ...*ext_proc.HeaderMutation) *ext_proc.ProcessingResponse {
	var mutation *ext_proc.HeaderMutation
	if len(headerMutation) > 0 {
		mutation = headerMutation[0]
	}
	return &ext_proc.ProcessingResponse{
		Response: &ext_proc.ProcessingResponse_RequestHeaders{
			RequestHeaders: &ext_proc.HeadersResponse{
				Response: &ext_proc.CommonResponse{
					Status:         ext_proc.CommonResponse_CONTINUE,
					HeaderMutation: mutation,
				},
			},
		},
	}
}
