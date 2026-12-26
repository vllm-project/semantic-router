package config

import "fmt"

func decisionHasAutomaticOutput(decision Decision) bool {
	if params := decision.GetRequestParamsConfig(); params != nil && params.DefaultMaxTokens.IsAuto() {
		return true
	}
	for i := range decision.ModelRefs {
		if params := decision.EffectiveRequestParams(&decision.ModelRefs[i]); params != nil && params.DefaultMaxTokens.IsAuto() {
			return true
		}
	}
	return false
}

func validateDecisionAutomaticOutput(decision Decision) error {
	if !decisionHasAutomaticOutput(decision) {
		return nil
	}
	if replay := decision.GetRouterReplayConfig(); replay != nil && replay.Shadow != nil {
		return fmt.Errorf("decision %q: automatic output does not support a router_replay shadow", decision.Name)
	}
	if decision.Algorithm == nil {
		return nil
	}
	if IsExecutorAlgorithmType(decision.Algorithm.Type) {
		return fmt.Errorf("decision %q: automatic output does not support executor algorithms", decision.Name)
	}
	if decision.Algorithm.Type == DecisionAlgorithmMultiFactor && decision.Algorithm.MultiFactor != nil && decision.Algorithm.MultiFactor.ExpectedOutputTokens == nil {
		return fmt.Errorf("decision %q: automatic output with multi_factor requires expected_output_tokens as a cost forecast", decision.Name)
	}
	return nil
}

// validateDecisionAutomaticOutputCandidates refuses automatic output over a
// delegated candidate: the render that sizes the output is a Router-own call.
func validateDecisionAutomaticOutputCandidates(cfg *RouterConfig, decision Decision) error {
	if cfg == nil {
		return nil
	}
	for i := range decision.ModelRefs {
		params := decision.EffectiveRequestParams(&decision.ModelRefs[i])
		if params == nil || !params.DefaultMaxTokens.IsAuto() {
			continue
		}
		if path, mode, ok := cfg.CredentialBackendOf(decision.ModelRefs[i].Model); ok {
			return requestCredentialRouterOwnError(path, mode, fmt.Sprintf("the automatic output render (decisions[%s]) calls it as the Router", decision.Name))
		}
	}
	return nil
}
