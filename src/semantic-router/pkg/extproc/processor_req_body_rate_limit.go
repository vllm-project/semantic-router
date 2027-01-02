package extproc

import (
	"cmp"
	"fmt"
	"math"
	"strings"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	typev3 "github.com/envoyproxy/go-control-plane/envoy/type/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"
	httputil "github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/http"
)

// applyRateLimit preserves the existing optional data-plane limiter at the
// post-selection boundary. The selected logical model is part of the rule key,
// and actual provider usage is settled by the response pipeline.
func (r *OpenAIRouter) applyRateLimit(ctx *RequestContext, selectedModel string) *ext_proc.ProcessingResponse {
	if r == nil || r.RateLimiter == nil || ctx == nil {
		return nil
	}
	limitContext := r.buildRateLimitContext(ctx, selectedModel)
	decision, err := r.RateLimiter.Check(limitContext)
	return r.finishRateLimitCheck(ctx, limitContext, decision, err)
}

func (r *OpenAIRouter) reserveRateLimit(ctx *RequestContext, model string) *ext_proc.ProcessingResponse {
	limitContext := r.buildRateLimitContext(ctx, model)
	// When the model can't change, keep checking external providers before retrieval.
	if len(ctx.VSREligibleModelRefs) == 1 || finalModelLocked(ctx) {
		decision, charges, err := r.RateLimiter.CheckWithCharges(limitContext)
		ctx.immediateCharges = charges
		return r.finishRateLimitCheck(ctx, limitContext, decision, err)
	}
	reservation, decision := r.RateLimiter.ReserveLocal(limitContext)
	if denial := r.finishRateLimitCheck(ctx, limitContext, decision, nil); denial != nil {
		return denial
	}
	ctx.rateLimitReservation = reservation
	return nil
}

func (r *OpenAIRouter) finishRateLimitCheck(ctx *RequestContext, limitContext ratelimit.Context, decision *ratelimit.Decision, err error) *ext_proc.ProcessingResponse {
	model := cmp.Or(limitContext.Model, limitContext.NamedModel)
	if err != nil {
		logging.ComponentErrorEvent("extproc", "rate_limit_check_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"model":      model,
			"error":      err.Error(),
		})
		return r.createRateLimitResponse(decision)
	}
	if decision != nil && !decision.Allowed {
		logging.ComponentEvent("extproc", "rate_limit_rejected", map[string]interface{}{
			"request_id":         ctx.RequestID,
			"model":              model,
			"provider":           decision.Provider,
			"remaining":          decision.Remaining,
			"user_scope_present": limitContext.UserID != "",
		})
		return r.createRateLimitResponse(decision)
	}
	limitContext.AdmittedAt = time.Now()
	ctx.RateLimitCtx = &limitContext
	return nil
}

func (ctx *RequestContext) releaseModelQuota() {
	switch {
	case ctx.rateLimitReservation != nil:
		ctx.rateLimitReservation.ReleaseModelQuota()
		ctx.rateLimitReservation = nil
	case ctx.immediateCharges != nil:
		ctx.immediateCharges.ReleaseModelQuota()
		ctx.immediateCharges = nil
	default:
		return
	}
	ctx.RateLimitCtx = nil
}

func (r *OpenAIRouter) checkFinalModelRateLimit(ctx *RequestContext, model string) *ext_proc.ProcessingResponse {
	ctx.immediateCharges = nil
	reservation := ctx.rateLimitReservation
	if reservation == nil {
		return nil
	}
	ctx.rateLimitReservation = nil
	limitContext := r.buildRateLimitContext(ctx, model)
	limitContext.RequestModel = ctx.RateLimitCtx.Model
	ctx.RateLimitCtx = nil
	decision, err := r.RateLimiter.Finalize(limitContext, reservation)
	return r.finishRateLimitCheck(ctx, limitContext, decision, err)
}

func (r *OpenAIRouter) buildRateLimitContext(ctx *RequestContext, selectedModel string) ratelimit.Context {
	userHeader, groupsHeader := "", ""
	if r != nil && r.Config != nil {
		userHeader = r.Config.Authz.Identity.GetUserIDHeader()
		groupsHeader = r.Config.Authz.Identity.GetUserGroupsHeader()
	}
	namedModel := ""
	// Any other name is only text of the client's: the Router answers it itself.
	if selectedModel == "" && requestBypassesRouting(ctx) && r.servesModel(ctx.RequestModel) {
		namedModel = ctx.RequestModel
	}
	return ratelimit.Context{
		UserID:     ctx.Headers[userHeader],
		Groups:     splitRateLimitGroups(ctx.Headers[groupsHeader]),
		Model:      selectedModel,
		NamedModel: namedModel,
		Headers:    ctx.Headers,
		TokenCount: rateLimitTokenCount(ctx),
	}
}

// rateLimitTokenCount is the token cost charged against tokens_per_unit at
// admission. A Speech API request completes with zero token usage, so its
// input text is not charged either: tokens_per_unit never rejects it, while
// requests_per_unit still applies.
func rateLimitTokenCount(ctx *RequestContext) int {
	if ctx.SourceFormat == llmprotocol.OpenAISpeechV1 {
		return 0
	}
	return ctx.VSRContextTokenCount
}

func splitRateLimitGroups(value string) []string {
	groups := make([]string, 0)
	for _, group := range strings.Split(value, ",") {
		if group = strings.TrimSpace(group); group != "" {
			groups = append(groups, group)
		}
	}
	return groups
}

func (r *OpenAIRouter) createRateLimitResponse(decision *ratelimit.Decision) *ext_proc.ProcessingResponse {
	retryAfter := "60"
	if decision != nil && decision.RetryAfter > 0 {
		// Retry-After is whole seconds; round up so the client does not retry inside the window.
		retryAfter = fmt.Sprintf("%d", int(math.Ceil(decision.RetryAfter.Seconds())))
	}
	body := []byte(fmt.Sprintf(
		`{"error":{"message":"Rate limit exceeded. Retry after %s seconds.","type":"rate_limit_error","code":429}}`,
		retryAfter,
	))
	responseHeaders := []*core.HeaderValueOption{
		{Header: &core.HeaderValue{Key: "content-type", RawValue: []byte("application/json")}},
		{Header: &core.HeaderValue{Key: "retry-after", RawValue: []byte(retryAfter)}},
	}
	if decision != nil {
		responseHeaders = append(responseHeaders,
			&core.HeaderValueOption{Header: &core.HeaderValue{Key: headers.RateLimitLimit, RawValue: []byte(fmt.Sprintf("%d", decision.Limit))}},
			&core.HeaderValueOption{Header: &core.HeaderValue{Key: headers.RateLimitRemaining, RawValue: []byte(fmt.Sprintf("%d", decision.Remaining))}},
		)
		if !decision.ResetAt.IsZero() {
			reset := decision.ResetAt.Unix()
			if decision.ResetAt.Nanosecond() != 0 {
				reset++
			}
			responseHeaders = append(responseHeaders, &core.HeaderValueOption{Header: &core.HeaderValue{
				Key: headers.RateLimitReset, RawValue: []byte(fmt.Sprintf("%d", reset)),
			}})
		}
	}
	responseHeaders = append(responseHeaders, httputil.KeystoneHeaderOptions(headers.ResponsePathRateLimited)...)
	return &ext_proc.ProcessingResponse{Response: &ext_proc.ProcessingResponse_ImmediateResponse{
		ImmediateResponse: &ext_proc.ImmediateResponse{
			Status:  &typev3.HttpStatus{Code: typev3.StatusCode_TooManyRequests},
			Headers: &ext_proc.HeaderMutation{SetHeaders: responseHeaders},
			Body:    body,
		},
	}}
}
