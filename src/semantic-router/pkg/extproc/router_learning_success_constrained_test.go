package extproc

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestSuccessConstrainedStrategyRegistered(t *testing.T) {
	t.Parallel()
	cfg := config.RouterLearningAdaptationConfig{
		Strategy: config.RouterLearningStrategySuccessConstrained,
	}
	strategy, ok := routerLearningAdaptationStrategies.Strategy(cfg)
	if !ok {
		t.Fatal("expected success_constrained strategy to be registered")
	}
	if strategy.Name() != config.RouterLearningStrategySuccessConstrained {
		t.Fatalf("got strategy %q", strategy.Name())
	}
}
