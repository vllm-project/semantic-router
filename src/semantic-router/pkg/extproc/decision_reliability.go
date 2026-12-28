package extproc

import (
	"slices"
	"strconv"
	"strings"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

var _ routing.ReliabilitySession = (*routingSession)(nil)

// Reliability is the planned call's override: the matched decision's
// reliability block, tightened by any active Looper streaming budget.
func (s *routingSession) Reliability() *routing.Reliability {
	return s.router.effectiveCallReliability(s.ctx)
}

func (r *OpenAIRouter) effectiveCallReliability(ctx *RequestContext) *routing.Reliability {
	if ctx == nil {
		return nil
	}
	override := callReliability(ctx.VSRSelectedDecision)
	if !ctx.LooperStreamingActive {
		return override
	}
	if !ctx.looperBudgetDeadline.IsZero() {
		remaining := max(time.Millisecond, time.Until(ctx.looperBudgetDeadline))
		effectiveTotal := r.providerTotalTimeoutForCall(ctx)
		if override != nil && override.TotalTimeout != nil {
			effectiveTotal = *override.TotalTimeout
		}
		if effectiveTotal == 0 || remaining < effectiveTotal {
			if override == nil {
				override = &routing.Reliability{}
			}
			override.TotalTimeout = &remaining
		}
	}
	if ctx.looperRemainingRetries != nil {
		capRetries := max(0, *ctx.looperRemainingRetries)
		if capRetries < r.baseRetryCountForCall(ctx, override) {
			if override == nil {
				override = &routing.Reliability{}
			}
			override.RetryCount = &capRetries
		}
	}
	return override
}

const defaultRouteTotalTimeout = 300 * time.Second

func (r *OpenAIRouter) providerTotalTimeoutForCall(ctx *RequestContext) time.Duration {
	if r == nil || r.Config == nil || ctx == nil {
		return 0
	}
	model := ctx.backendModelForCandidate(firstNonEmpty(ctx.LooperTargetModel, ctx.VSRSelectedModel))
	raw := strings.TrimSpace(r.Config.ModelConfig[model].Reliability.TotalTimeout)
	if raw != "" {
		if d := reliabilityDuration(raw); d != nil {
			if *d <= 0 {
				return 0
			}
			return *d
		}
	}
	return r.listenerTotalTimeoutForCall(ctx)
}

func (r *OpenAIRouter) listenerTotalTimeoutForCall(ctx *RequestContext) time.Duration {
	if r == nil || r.Config == nil {
		return defaultRouteTotalTimeout
	}
	if ctx != nil && ctx.GatewayListener != "" {
		if listener, ok := r.Config.ListenerByName(ctx.GatewayListener); ok {
			return parseListenerTotalTimeout(listener.Timeout)
		}
		return defaultRouteTotalTimeout
	}
	if len(r.Config.Listeners) == 0 {
		return defaultRouteTotalTimeout
	}
	tightest := time.Duration(0)
	for _, listener := range r.Config.Listeners {
		d := parseListenerTotalTimeout(listener.Timeout)
		if d > 0 && (tightest == 0 || d < tightest) {
			tightest = d
		}
	}
	return tightest
}

func parseListenerTotalTimeout(raw string) time.Duration {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return defaultRouteTotalTimeout
	}
	d := reliabilityDuration(trimmed)
	if d == nil {
		return defaultRouteTotalTimeout
	}
	if *d <= 0 {
		return 0
	}
	return *d
}

func (r *OpenAIRouter) baseRetryCountForCall(ctx *RequestContext, override *routing.Reliability) int {
	if override != nil && override.RetryCount != nil {
		return *override.RetryCount
	}
	providerRetries := config.DefaultProviderRetryCount
	if r != nil && r.Config != nil && ctx != nil {
		model := ctx.backendModelForCandidate(firstNonEmpty(ctx.LooperTargetModel, ctx.VSRSelectedModel))
		providerRetries = r.Config.ModelConfig[model].Reliability.Retries()
	}
	if override != nil && providerRetries == 0 &&
		(len(override.RetryOn) > 0 || len(override.RetriableStatusCodes) > 0 ||
			override.RetryBackOffBase != nil || override.RetryBackOffMax != nil || override.RetryAfterMax != nil) {
		return 1
	}
	return providerRetries
}

// callReliability converts a decision's reliability block to the routing
// core's neutral override; nil when the decision sets none.
func callReliability(decision *config.Decision) *routing.Reliability {
	if decision == nil || decision.Reliability == nil {
		return nil
	}
	r := decision.Reliability
	out := &routing.Reliability{
		TotalTimeout:         reliabilityDuration(r.TotalTimeout),
		PerTryTimeout:        reliabilityDuration(r.PerTryTimeout),
		IdleTimeout:          reliabilityDuration(r.IdleTimeout),
		FirstByteTimeout:     reliabilityDuration(r.FirstByteTimeout),
		RetriableStatusCodes: slices.Clone(r.RetriableStatusCodes),
		RetryBackOffBase:     reliabilityDuration(r.RetryBackOffBase),
		RetryBackOffMax:      reliabilityDuration(r.RetryBackOffMax),
		RetryAfterMax:        reliabilityDuration(r.RetryAfterMax),
	}
	if r.RetryCount != nil {
		count := *r.RetryCount
		out.RetryCount = &count
	}
	for _, token := range strings.Split(r.RetryOn, ",") {
		if token = strings.TrimSpace(token); token != "" {
			out.RetryOn = append(out.RetryOn, token)
		}
	}
	return out
}

// reliabilityDuration reads a duration the config loader validated; empty is
// unset.
func reliabilityDuration(value string) *time.Duration {
	d, err := time.ParseDuration(strings.TrimSpace(value))
	if err != nil {
		return nil
	}
	return &d
}

// addEnvoyReliabilityHeaders asks Envoy's router to apply the matched
// decision's override to this request. It runs only where the Router answers
// Envoy over gRPC: the native gateway takes the same override from
// routing.Call.Reliability, so its requests never carry these headers.
func (r *OpenAIRouter) addEnvoyReliabilityHeaders(response *ext_proc.ProcessingResponse, ctx *RequestContext) {
	if ctx == nil || response == nil || response.GetImmediateResponse() != nil {
		return
	}
	override := r.effectiveCallReliability(ctx)
	if override == nil {
		return
	}
	// The route mutation travels with the held header reply in full-duplex
	// mode, and with the body reply otherwise.
	var mutation *ext_proc.HeaderMutation
	if hold := ctx.fullDuplexHold; hold != nil {
		if hold.routeMutation == nil {
			hold.routeMutation = &ext_proc.HeaderMutation{}
		}
		mutation = hold.routeMutation
	} else if body := response.GetRequestBody(); body != nil {
		if body.Response == nil {
			body.Response = &ext_proc.CommonResponse{}
		}
		if body.Response.HeaderMutation == nil {
			body.Response.HeaderMutation = &ext_proc.HeaderMutation{}
		}
		mutation = body.Response.HeaderMutation
	} else {
		return
	}
	route := routeKeyOf(mutation)
	if route == "" {
		route = ctx.backendModelForCandidate(ctx.VSRSelectedModel)
	}
	mutation.SetHeaders = append(mutation.SetHeaders, envoyReliabilityHeaders(override, r.routeHasRetryPolicy(route))...)
}

// envoyReliabilityHeaders renders an override as Envoy's per-request
// headers: the route and per-try timeouts in milliseconds (0 disables them),
// the retry count, and the retry conditions and statuses Envoy adds to the
// route's. A route without a retry policy has no conditions for the count to
// apply to, so it gets the default ones, as the native merge does. Envoy has
// no per-request header for the other fields; validation keeps them to the
// native gateway.
func envoyReliabilityHeaders(r *routing.Reliability, routeRetries bool) []*core.HeaderValueOption {
	var out []*core.HeaderValueOption
	set := func(name, value string) {
		out = append(out, &core.HeaderValueOption{
			Header:       &core.HeaderValue{Key: name, RawValue: []byte(value)},
			AppendAction: core.HeaderValueOption_OVERWRITE_IF_EXISTS_OR_ADD,
		})
	}
	if r.TotalTimeout != nil {
		set(headers.EnvoyUpstreamRqTimeoutMs, strconv.FormatInt(envoyTimeoutMillis(*r.TotalTimeout), 10))
	}
	if r.PerTryTimeout != nil {
		set(headers.EnvoyUpstreamRqPerTryTimeoutMs, strconv.FormatInt(envoyTimeoutMillis(*r.PerTryTimeout), 10))
	}
	if r.RetryCount != nil {
		set(headers.EnvoyMaxRetries, strconv.Itoa(*r.RetryCount))
	}
	retryOn := r.RetryOn
	if len(retryOn) == 0 && !routeRetries && (r.RetryCount != nil || len(r.RetriableStatusCodes) > 0) {
		retryOn = []string{config.DefaultProviderRetryOn}
	}
	if len(retryOn) > 0 {
		set(headers.EnvoyRetryOn, strings.Join(retryOn, ","))
	}
	if len(r.RetriableStatusCodes) > 0 {
		codes := make([]string, len(r.RetriableStatusCodes))
		for i, code := range r.RetriableStatusCodes {
			codes[i] = strconv.Itoa(code)
		}
		set(headers.EnvoyRetriableStatusCodes, strings.Join(codes, ","))
	}
	return out
}

// envoyTimeoutMillis keeps a configured timeout at least 1 ms: Envoy reads 0 as
// no timeout at all, so truncating a positive sub-millisecond duration would
// turn the configured guard into its opposite.
func envoyTimeoutMillis(timeout time.Duration) int64 {
	if timeout <= 0 {
		return 0 // an explicit zero keeps Envoy's disabled-timeout value
	}
	return max(timeout.Milliseconds(), 1)
}

// routeHasRetryPolicy reports whether the Envoy route for a provider model
// has a retry policy wherever Envoy runs: the configuration asks for one with
// a retry count or a per-try timeout. The default retries are on the route
// only in the Envoy configuration the CLI renders; an Envoy configured
// elsewhere has no retry policy for them, so a decision's count carries its
// conditions itself, which on the CLI's route repeat the route's own.
func (r *OpenAIRouter) routeHasRetryPolicy(model string) bool {
	if r == nil || r.Config == nil {
		return false
	}
	reliability := r.Config.ModelConfig[model].Reliability
	return (reliability.RetryCount != nil && *reliability.RetryCount > 0) ||
		strings.TrimSpace(reliability.PerTryTimeout) != ""
}

// routeKeyOf is the route key a header mutation sets, if any.
func routeKeyOf(mutation *ext_proc.HeaderMutation) string {
	for _, option := range mutation.GetSetHeaders() {
		if strings.EqualFold(option.GetHeader().GetKey(), routing.RouteHeader) {
			return string(option.GetHeader().GetRawValue())
		}
	}
	return ""
}
