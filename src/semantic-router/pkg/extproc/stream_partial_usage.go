package extproc

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"

// recordInterruptedStreamUsage keeps the usage a stream reported before it was
// cut short, by its client or its backend, priced and marked partial, so the
// call is not left unpriced:
// Anthropic counts the prompt in message_start and the output only as far as
// the stream had counted it. A stream that reported none, as an OpenAI stream
// does before its last chunk, keeps none. It reports whether it kept usage.
func (r *OpenAIRouter) recordInterruptedStreamUsage(ctx *RequestContext) bool {
	state := ctx.SemanticStreamState
	if state == nil || (state.terminal && state.failed == nil) {
		return false
	}
	usage := responseUsageFromSemanticUsage(state.usage)
	if usage.invalid {
		return false
	}
	replayUsage := r.buildReplayUsageCost(ctx, usage)
	replayUsage.CostAccounting.PartialUsage = true
	if replayUsage.ActualCost != nil && replayUsage.Currency != nil {
		// The spend budget settles the reservation at this price.
		ctx.RequestCost, ctx.RequestCostCurrency, ctx.RequestCostPriced = *replayUsage.ActualCost, *replayUsage.Currency, true
		ctx.RequestCostSource = replayUsage.CostAccounting.CostSource
	}
	r.writeRouterReplayUsageCost(ctx, replayUsage)
	return true
}

// reportInterruptedStreamTokens debits a stream that was cut short, by its
// client or its backend, from its rate-limit budget: the provider generated
// what it streamed, whether or not its usage arrived. The output counts as
// what the provider had reported or, when that is more, the estimate of what
// it streamed, since Anthropic counts the whole output only in its last event.
// An aborted Looper stream is debited with its calls when it settles.
func (r *OpenAIRouter) reportInterruptedStreamTokens(ctx *RequestContext) {
	if ctx.SemanticStreamState == nil || ctx.LooperStreamingActive {
		return
	}
	usage := responseUsageFromSemanticUsage(ctx.SemanticStreamState.usage)
	if usage.invalid {
		usage = responseUsageMetrics{}
	}
	r.debitTokenBudget(ctx, usage.promptTokens, max(usage.completionTokens, estimateStreamedOutputTokens(ctx.SemanticStreamState)))
}

func (r *OpenAIRouter) debitTokenBudget(ctx *RequestContext, promptTokens, outputTokens int) {
	if r.RateLimiter == nil || ctx.RateLimitCtx == nil || promptTokens+outputTokens <= 0 {
		return
	}
	r.RateLimiter.Report(*ctx.RateLimitCtx, ratelimit.TokenUsage{
		InputTokens: promptTokens, OutputTokens: outputTokens, TotalTokens: promptTokens + outputTokens,
	})
}

// looperAnswerPromptTokens is the prompt of the call whose answer a Looper
// streams: what its provider reported or, if the stream ended before that, the
// estimate the request was admitted with. The limiter sets the input of a
// report off against that estimate, so without this call it would refund it.
func looperAnswerPromptTokens(ctx *RequestContext) int {
	if ctx.SemanticStreamState == nil {
		return 0
	}
	if usage := responseUsageFromSemanticUsage(ctx.SemanticStreamState.usage); !usage.invalid && usage.promptTokens > 0 {
		return usage.promptTokens
	}
	if ctx.RateLimitCtx == nil {
		return 0
	}
	return max(0, ctx.RateLimitCtx.TokenCount)
}
