package extproc

import (
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// noteAttemptUsage gives an attempt the usage its call reported and the
// charge its gateway reported in a unit of its own. A count or charge the
// call did not report stays unset.
func noteAttemptUsage(attempt *fallback.AttemptOutcome, usage llmprotocol.Usage) {
	if usage.InputTotal.Value != nil {
		attempt.PromptTokens = int(*usage.InputTotal.Value)
	}
	if usage.OutputTotal.Value != nil {
		attempt.CompletionTokens = int(*usage.OutputTotal.Value)
	}
	if usage.Total.Value != nil {
		attempt.TotalTokens = int(*usage.Total.Value)
	}
	if charge := usage.ReportedCharge; charge != nil {
		amount := charge.Amount
		attempt.ReportedCharge, attempt.ReportedChargeUnit = &amount, charge.Unit
	}
}

// noteAttemptCost gives the attempt whose answer the Router settled what its
// call cost, priced from its own usage as any call is (callCost): the
// request's cost, even when a guard then refused the answer or its stream was
// cut short. A call that reported no usage keeps no cost: a finish reason is
// no evidence of a zero charge.
func (r *OpenAIRouter) noteAttemptCost(attempt *fallback.AttemptOutcome, usage llmprotocol.Usage) {
	if cost, currency, source, ok := r.callCost(attempt.Model, responseUsageFromSemanticUsage(usage)); ok {
		attempt.Cost, attempt.Currency, attempt.CostSource = &cost, currency, source
	}
}

// settledAttemptUsage is the usage the Router settled for the call serving the
// response: its settled answer's, which counts a second call where one
// replaced an empty filtered stream, else as far as its stream reported it.
func settledAttemptUsage(ctx *RequestContext) llmprotocol.Usage {
	state := ctx.SemanticStreamState
	if ctx.SemanticResponse != nil && (state == nil || ctx.StreamingComplete && !ctx.StreamingAborted) {
		return ctx.SemanticResponse.Usage
	}
	if state != nil {
		return state.usage
	}
	return llmprotocol.Usage{State: llmprotocol.UsageUnavailable}
}

// unpricedFallbackAttempts counts the failed attempts of the fallback chain
// before the candidate whose answer the Router is settling, whatever path the
// response then takes, that reached a provider. Replay records no cost for
// such a call, so theirs is unknown, never zero; the candidate's own cost is
// the request's, even once its attempt is recorded as failed. A call that got
// no reply, whose connection failed, was reset or timed out, charged nothing,
// as a request no provider answered does.
func unpricedFallbackAttempts(ctx *RequestContext) int {
	if ctx.FallbackRecord == nil {
		return 0
	}
	count := 0
	for _, attempt := range ctx.FallbackRecord.Attempts[:fallbackAnswerAttempt(ctx)] {
		if attempt.Discarded && !attempt.LocalReply && attempt.StatusCode != 0 {
			count++
		}
	}
	return count
}

// fallbackAnswerAttempt is the position in the fallback chain of the
// candidate whose answer the Router settles: the attempt the chain recorded
// as served, such as another vendor's in place of a refused answer, or else
// the native gateway's candidate from its headers on, before and after its
// attempt closes as a failure. It is 0 when the answer is no candidate's.
func fallbackAnswerAttempt(ctx *RequestContext) int {
	attempts := ctx.FallbackRecord.Attempts
	if served := slices.IndexFunc(attempts, func(attempt fallback.AttemptOutcome) bool { return !attempt.Discarded }); served >= 0 {
		return served
	}
	return min(ctx.nativeFallbackAnswer, len(attempts))
}
