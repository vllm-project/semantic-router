package extproc

import (
	"math"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/spendbudget"
)

type shadowSpend struct {
	pricing    config.ModelPricing
	currency   string
	usage      responseUsageMetrics
	estimate   float64
	accounted  float64
	costSource string
	dispatched bool
}

// admitShadowGroup returns the candidates of a group that run under its
// budget. A candidate that cannot be prepared fails on its own, as it does
// without a budget, and the budget is checked over the others.
func (d *shadowDispatcher) admitShadowGroup(jobs []*shadowJob, budget config.ShadowBudgetConfig) []*shadowJob {
	if jobs[0].context.Err() != nil {
		for _, job := range jobs {
			d.recordUnstarted(job)
		}
		return nil
	}
	prepared := make([]*shadowJob, 0, len(jobs))
	calls := make([]*preparedShadowCall, 0, len(jobs))
	for _, job := range jobs {
		call, reason, err := d.prepareShadowCall(job)
		if err != nil {
			d.record(job, d.failShadow(shadowResult{startedAt: d.now()}, reason, err))
			continue
		}
		prepared, calls = append(prepared, job), append(calls, call)
	}
	if !d.withinShadowBudget(prepared, calls, budget) {
		return nil
	}
	for i, job := range prepared {
		job.prepared = calls[i]
	}
	return prepared
}

// withinShadowBudget checks the group's budget over the prepared calls of its
// jobs, calls[i] being jobs[i]'s, and records a refusal on every job.
func (d *shadowDispatcher) withinShadowBudget(jobs []*shadowJob, calls []*preparedShadowCall, budget config.ShadowBudgetConfig) bool {
	var remainingTokens int64
	if budget.MaxEstimatedTokens != nil {
		remainingTokens = int64(*budget.MaxEstimatedTokens)
	}
	totalCost := 0.0
	for i, job := range jobs {
		tokens, err := calls[i].estimateTokens(job.engine)
		if err != nil {
			d.recordShadowBudgetRefusal(jobs, shadowReasonBudgetUnbounded, err)
			return false
		}
		if tokens.output == 0 {
			tokens.output = defaultSpendOutputTokens(job.routerConfig, job.model)
		}
		if budget.MaxEstimatedTokens != nil {
			input := int64(tokens.input)
			if tokens.output > remainingTokens-input {
				d.recordShadowBudgetRefusal(jobs, shadowReasonTokenExhausted, nil)
				return false
			}
			remainingTokens -= input + tokens.output
		}
		if budget.MaxEstimatedCost != nil {
			spend, ok := estimateShadowSpend(job, tokens)
			if !ok {
				d.recordShadowBudgetRefusal(jobs, shadowReasonBudgetUnpriced, nil)
				return false
			}
			job.spend = spend
			totalCost += spend.estimate
		}
	}
	if limit := budget.MaxEstimatedCost; limit != nil && spendbudget.Round(*limit-totalCost) < 0 {
		d.recordShadowBudgetRefusal(jobs, shadowReasonBudgetExhausted, nil)
		return false
	}
	return true
}

func estimateShadowSpend(job *shadowJob, tokens shadowTokenEstimate) (*shadowSpend, bool) {
	currency := job.routerConfig.Budgets.EffectiveCurrency()
	pricing, ok := job.routerConfig.GetFullModelPricing(job.model)
	if !ok || normalizeReplayCurrency(pricing.Currency) != currency {
		return nil, false
	}
	estimate := estimateDispatchCost(tokens.input, tokens.output, pricing)
	if math.IsInf(estimate, 1) {
		return nil, false
	}
	return &shadowSpend{pricing: pricing, currency: currency, estimate: estimate, costSource: "not_dispatched"}, true
}

func (d *shadowDispatcher) recordShadowBudgetRefusal(jobs []*shadowJob, reason string, err error) {
	for _, job := range jobs {
		job.spend = nil
		d.record(job, d.failShadow(shadowResult{startedAt: d.now()}, reason, err))
	}
}

func (s *shadowSpend) account(result shadowResult) {
	switch {
	case s.usage.billedCost != nil:
		s.accounted = *s.usage.billedCost
		s.costSource = "billed"
	case result.inputKnown && result.outputKnown && responseUsagePricable(s.usage):
		s.accounted = costForResponseUsage(s.usage, s.pricing)
		s.costSource = "usage"
	case result.inputKnown && result.outputKnown:
		// Known tokens the rates cannot price, such as audio output.
		s.accounted = 0
		s.costSource = "unpriced"
	case s.dispatched:
		s.accounted = s.estimate
		s.costSource = "estimate"
	}
}
