package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
)

// inheritCircuitBreakers has the next generation go on with what the previous
// one learned of backends that fail, so a reload doesn't send requests to them
// again: the fallback's circuit breakers, by their settings, while the backends
// are the same, and those of the decision deployments that are the same. What a
// reload changes, it may have mended, so that starts afresh.
func inheritCircuitBreakers(previous, next *OpenAIRouter, before, after *configsnapshot.Snapshot) {
	if previous == nil || next == nil {
		return
	}
	if previous.signals != nil && next.signals != nil && previous.signals != next.signals {
		next.signals.systemOne.InheritBreakers(previous.signals.systemOne)
	}
	if before == nil || before.ComponentKey(configsnapshot.ComponentUpstream) != after.ComponentKey(configsnapshot.ComponentUpstream) {
		return
	}
	known := map[fallback.CircuitBreakerConfig]*fallback.BackendCircuitBreaker{}
	for _, orchestrator := range previous.RecipeFallbackOrchestrators {
		known[orchestrator.CircuitBreaker().Config()] = orchestrator.CircuitBreaker()
	}
	if orchestrator := previous.FallbackOrchestrator; orchestrator != nil {
		known[orchestrator.CircuitBreaker().Config()] = orchestrator.CircuitBreaker()
	}
	inherit := func(orchestrator *fallback.Orchestrator) *fallback.Orchestrator {
		if breaker := known[orchestrator.CircuitBreaker().Config()]; breaker != nil {
			return fallback.NewOrchestrator(orchestrator.Policy(), breaker)
		}
		return orchestrator
	}
	if next.FallbackOrchestrator != nil {
		next.FallbackOrchestrator = inherit(next.FallbackOrchestrator)
	}
	for recipe, orchestrator := range next.RecipeFallbackOrchestrators {
		next.RecipeFallbackOrchestrators[recipe] = inherit(orchestrator)
	}
}
