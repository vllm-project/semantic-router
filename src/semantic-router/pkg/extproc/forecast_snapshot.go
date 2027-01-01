package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/forecast"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selectiontrace"
)

func forecastFromContext(ctx *RequestContext, selectedModel string) *forecast.Snapshot {
	if ctx == nil {
		return nil
	}
	in := forecast.Input{
		Scope:                 forecastScope(ctx),
		InputTokens:           ctx.VSRContextTokenCount,
		DefaultRemainingTurns: defaultRemainingTurnsFromContext(ctx),
	}
	if ctx.VSRSelectedDecision != nil && ctx.VSRSelectedDecision.Algorithm != nil &&
		ctx.VSRSelectedDecision.Algorithm.MultiFactor != nil {
		in.ConfiguredOutputTokens = ctx.VSRSelectedDecision.Algorithm.MultiFactor.ExpectedOutputTokens
	}
	if tokens, apply := candidateOutputTokens(ctx.VSRSelectionTrace, selectedModel); tokens != nil {
		in.CandidateOutputTokens = tokens
		in.CandidateEstimatesApply = apply
	}
	if prior, ok := remainingTurnPriorFromContext(ctx); ok {
		in.RemainingTurnsPrior = &prior
		in.RemainingTurnsPriorOK = true
	}
	if steps, apply := remainingStepsFromContext(ctx); steps != nil {
		in.RemainingSteps = steps
		in.SessionPolicyApply = apply
	}
	return forecast.Assemble(in)
}

func forecastScope(ctx *RequestContext) string {
	if ctx.requestAgentID() != "" {
		return forecast.ScopeSubagent
	}
	if ctx.SessionID != "" || ctx.VSRLearningSessionID != "" {
		return forecast.ScopeMain
	}
	return forecast.ScopeRequest
}

func candidateOutputTokens(trace *selectiontrace.MultiFactorObjective, selectedModel string) (*int, bool) {
	if trace == nil || trace.Estimates == nil {
		return nil, false
	}
	for _, candidate := range trace.Estimates.Candidates {
		if candidate.Candidate.Model != selectedModel || candidate.ExpectedOutputTokens == nil {
			continue
		}
		tokens := *candidate.ExpectedOutputTokens
		return &tokens, trace.Estimates.Applied
	}
	return nil, false
}

func defaultRemainingTurnsFromContext(ctx *RequestContext) int {
	if policy, ok := protectionLearningPolicyForContext(ctx); ok {
		if mapped := policy.ToMap(); mapped != nil {
			if economics, ok := mapped["cache_economics"].(map[string]interface{}); ok {
				if turns, ok := asFloat(economics["remaining_turns"]); ok && turns >= 1 {
					if source, _ := economics["remaining_turns_source"].(string); source == "default" {
						return int(turns)
					}
				}
			}
		}
	}
	return 3
}

func remainingTurnPriorFromContext(ctx *RequestContext) (float64, bool) {
	policy, ok := protectionLearningPolicyForContext(ctx)
	if !ok {
		return 0, false
	}
	mapped := policy.ToMap()
	if mapped == nil {
		return 0, false
	}
	if economics, ok := mapped["cache_economics"].(map[string]interface{}); ok {
		if source, _ := economics["remaining_turns_source"].(string); source == "prior" {
			if turns, ok := asFloat(economics["remaining_turns"]); ok {
				return turns, true
			}
		}
	}
	if okFlag, _ := mapped["remaining_turn_prior_ok"].(bool); okFlag {
		if turns, ok := asFloat(mapped["remaining_turns_estimate"]); ok {
			return turns, true
		}
	}
	return 0, false
}

func remainingStepsFromContext(ctx *RequestContext) (*float64, bool) {
	if ctx.routingMemory == nil || ctx.routingMemory.trace == nil {
		return nil, false
	}
	steps := ctx.routingMemory.trace.Evidence.Requests
	if steps <= 0 {
		return nil, false
	}
	apply := ctx.routingMemory.policy.Mode == config.DecisionAdaptationModeApply ||
		ctx.routingMemory.policy.Mode == "apply"
	return &steps, apply
}

func asFloat(value interface{}) (float64, bool) {
	switch typed := value.(type) {
	case float64:
		return typed, true
	case float32:
		return float64(typed), true
	case int:
		return float64(typed), true
	case int64:
		return float64(typed), true
	default:
		return 0, false
	}
}
