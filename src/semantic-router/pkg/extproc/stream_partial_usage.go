package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"
)

// settleInterruptedStream settles a streamed answer whose request ends before
// it does, because the client or the backend is gone or a reply could not be
// sent to the gateway.
func (r *OpenAIRouter) settleInterruptedStream(ctx *RequestContext) {
	if !ctx.IsStreamingResponse || ctx.StreamingComplete {
		return
	}
	if state := ctx.SemanticStreamState; state != nil && state.failed != nil {
		// An error had ended the answer, and the client left at that.
		r.finalizeSemanticStreamingResponse(ctx, nil)
		return
	}
	ctx.StreamingAborted = true
	// The evidence window is count-bounded, so a turn that never reaches EOS
	// must still land as a fact. Without it the newest failed turns cannot
	// displace older regressions and a later request could switch on
	// evidence that is no longer from the latest turns. The recorder is
	// idempotent and empty usage stays non-attributable.
	recordSessionTurnOutcome(ctx, responseUsageMetrics{})
	r.recordInterruptedStreamUsage(ctx)
	r.reportInterruptedStreamTokens(ctx)
	logging.Debugf("Streaming response aborted before completion, will not cache")
}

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
// what it streamed, whether or not its usage arrived. An aborted Looper stream
// is debited with its calls when it settles.
func (r *OpenAIRouter) reportInterruptedStreamTokens(ctx *RequestContext) {
	if ctx.SemanticStreamState == nil || ctx.LooperStreamingActive {
		return
	}
	usage := responseUsageFromSemanticUsage(ctx.SemanticStreamState.usage)
	if usage.invalid {
		usage = responseUsageMetrics{}
	}
	r.debitTokenBudget(ctx, usage.promptTokens, interruptedOutputTokens(ctx.SemanticStreamState))
}

// interruptedOutputTokens is the output of a stream that was cut short: what
// the provider had reported or, when that is more, the estimate of what it
// streamed, since Anthropic counts the whole output only in its last event.
func interruptedOutputTokens(state *semanticResponseStreamState) int {
	estimate := estimateStreamedOutputTokens(state)
	if state == nil {
		return estimate
	}
	if usage := responseUsageFromSemanticUsage(state.usage); !usage.invalid {
		return max(usage.completionTokens, estimate)
	}
	return estimate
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
// streams: what its provider reported or, once it has answered with successful
// headers, the estimate the request was admitted with. The limiter sets the
// input of a report off against that estimate, so without this call it would
// refund it.
func looperAnswerPromptTokens(ctx *RequestContext) int {
	if state := ctx.SemanticStreamState; state != nil {
		if usage := responseUsageFromSemanticUsage(state.usage); !usage.invalid && usage.promptTokens > 0 {
			return usage.promptTokens
		}
	}
	if !ctx.IsStreamingResponse || ctx.RateLimitCtx == nil {
		return 0
	}
	return max(0, ctx.RateLimitCtx.TokenCount)
}
