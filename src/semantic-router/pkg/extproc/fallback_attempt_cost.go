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
// response then takes, that reached a provider. Replay records no cost for a
// failed call, so theirs is unknown, never zero. A call that got no reply,
// whose connection failed, was reset or timed out, charged nothing, as a
// request no provider answered does.
func unpricedFallbackAttempts(ctx *RequestContext) int {
	record := ctx.FallbackRecord
	if record == nil || !settlingFallbackCandidate(ctx) {
		return 0
	}
	count := 0
	for _, attempt := range record.Attempts {
		if attempt.Discarded && !attempt.LocalReply && attempt.StatusCode != 0 {
			count++
		}
	}
	return count
}

// settlingFallbackCandidate reports that the answer being settled is a
// fallback candidate's: the native gateway's candidate still in flight, or
// the response-phase candidate the chain recorded as served.
func settlingFallbackCandidate(ctx *RequestContext) bool {
	if ctx.nativeFallbackResponse != nil {
		return true
	}
	return slices.ContainsFunc(ctx.FallbackRecord.Attempts, func(attempt fallback.AttemptOutcome) bool {
		return !attempt.Discarded
	})
}
