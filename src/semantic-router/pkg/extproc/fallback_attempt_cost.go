package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// noteAttemptTokens gives an attempt the token counts its call's usage
// reported; a count it did not report stays 0.
func noteAttemptTokens(attempt *fallback.AttemptOutcome, usage llmprotocol.Usage) {
	if usage.InputTotal.Value != nil {
		attempt.PromptTokens = int(*usage.InputTotal.Value)
	}
	if usage.OutputTotal.Value != nil {
		attempt.CompletionTokens = int(*usage.OutputTotal.Value)
	}
	if usage.Total.Value != nil {
		attempt.TotalTokens = int(*usage.Total.Value)
	}
}

// noteAttemptCost gives the attempt serving the response the cost the Router
// settled for its call, once its usage settled, and the charge its gateway
// reported in a unit of its own. A call that reported no usage keeps no cost:
// a finish reason alone is no evidence of a zero charge.
func noteAttemptCost(ctx *RequestContext, attempt *fallback.AttemptOutcome, usage llmprotocol.Usage) {
	if usage.State != llmprotocol.UsageAvailable {
		return
	}
	if ctx.RequestCostPriced {
		cost := ctx.RequestCost
		attempt.Cost, attempt.Currency, attempt.CostSource = &cost, ctx.RequestCostCurrency, ctx.RequestCostSource
	}
	if charge := usage.ReportedCharge; charge != nil {
		amount := charge.Amount
		attempt.ReportedCharge, attempt.ReportedChargeUnit = &amount, charge.Unit
	}
}

// settledAttemptUsage is the usage the Router settled for the call serving the
// response: as far as its stream reported it, or its buffered answer's.
func settledAttemptUsage(ctx *RequestContext) llmprotocol.Usage {
	if ctx.SemanticStreamState != nil {
		return ctx.SemanticStreamState.usage
	}
	if ctx.SemanticResponse != nil {
		return ctx.SemanticResponse.Usage
	}
	return llmprotocol.Usage{State: llmprotocol.UsageUnavailable}
}

// unpricedFallbackAttempts counts the failed attempts before the fallback
// candidate serving the response that reached a provider. Replay records no
// cost for a failed call, so what they cost is unknown, never zero. A call
// the gateway answered itself, or that got no reply, reached none.
func unpricedFallbackAttempts(ctx *RequestContext) int {
	count := 0
	for _, attempt := range fallbackFailures(ctx) {
		if !attempt.LocalReply && attempt.StatusCode != 0 {
			count++
		}
	}
	return count
}
