package extproc

import (
	"context"
	"sync"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"
)

// looperTokenChargeKey marks a Looper run's context with its looperTokenCharge.
type looperTokenChargeKey struct{}

// looperTokenCharge charges the model calls of a Looper run to the token limits
// its request was admitted under, each as it is answered: an answered call is
// paid for however the run ends. Calls may be answered at once.
type looperTokenCharge struct {
	mu      sync.Mutex
	limiter *ratelimit.RateLimitResolver
	// admitted is the request's RateLimitCtx when the run starts. A fallback
	// that answers for the final stage is admitted, and charged, on its own.
	admitted *ratelimit.Context
}

// withLooperTokenCharge gives the hops of reqCtx's Looper run, whose sessions
// derive their context from ctx, the token limits to charge their answers to.
func (r *OpenAIRouter) withLooperTokenCharge(ctx context.Context, reqCtx *RequestContext) context.Context {
	if r.RateLimiter == nil || reqCtx.RateLimitCtx == nil {
		return ctx
	}
	reqCtx.looperTokenCharge = &looperTokenCharge{limiter: r.RateLimiter, admitted: reqCtx.RateLimitCtx}
	return context.WithValue(ctx, looperTokenChargeKey{}, reqCtx.looperTokenCharge)
}

// chargeHopTokens charges what a hop's answer used to its Looper run's token
// limits. A hop outside a Looper run, such as a context recovery's, is charged
// with the answer it is part of.
func chargeHopTokens(ctx *RequestContext, answer *llmprotocol.Response) {
	if ctx.TraceContext == nil || answer == nil {
		return
	}
	charge, ok := ctx.TraceContext.Value(looperTokenChargeKey{}).(*looperTokenCharge)
	if !ok {
		return
	}
	if usage := responseUsageFromSemanticUsage(answer.Usage); !usage.invalid {
		charge.add(ctx.RequestModel, limitedTokens(usage))
	}
}

func (c *looperTokenCharge) add(model string, used ratelimit.TokenUsage) {
	used.Model = model
	c.mu.Lock()
	defer c.mu.Unlock()
	c.limiter.Report(*c.admitted, used)
	if used.InputTokens > 0 {
		// The provider's count has replaced the estimate charged at admission.
		c.admitted.TokenCount = 0
	}
}

func limitedTokens(usage responseUsageMetrics) ratelimit.TokenUsage {
	return ratelimit.TokenUsage{
		InputTokens:  usage.promptTokens,
		OutputTokens: usage.completionTokens,
		TotalTokens:  responseUsageTotal(usage),
	}
}

// reportLimitedTokens charges what a request used to the token limits it was
// admitted under. Of a Looper run whose final stage streamed, usage holds every
// call, and the hops' are charged already.
func (r *OpenAIRouter) reportLimitedTokens(ctx *RequestContext, usage responseUsageMetrics) {
	used := limitedTokens(usage)
	if ctx.looperTokenCharge != nil && used.TotalTokens > 0 {
		used.InputTokens -= int(ctx.LooperIntermediateUsage.PromptTokens)
		used.OutputTokens -= int(ctx.LooperIntermediateUsage.CompletionTokens)
		used.TotalTokens -= int(ctx.LooperIntermediateUsage.TotalTokens)
	}
	r.chargeTokens(ctx, used)
}

// chargeTokens charges the call that answered the client to the token limits it
// was admitted under.
func (r *OpenAIRouter) chargeTokens(ctx *RequestContext, used ratelimit.TokenUsage) {
	switch run := ctx.looperTokenCharge; {
	case run != nil && run.admitted == ctx.RateLimitCtx:
		run.add(ctx.LooperTargetModel, used)
	case r.RateLimiter != nil && ctx.RateLimitCtx != nil:
		r.RateLimiter.Report(*ctx.RateLimitCtx, used)
	}
}
