package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// successConstrainedAdaptationStrategy is the day-0 RSI P3 plug-in.
// It reuses routing_sampling candidate scoring on the request path while the
// public strategy name remains success_constrained so IntentSpec / offline
// calibration can graduate behavior without a second hot-path stack.
type successConstrainedAdaptationStrategy struct{}

func (successConstrainedAdaptationStrategy) Name() string {
	return config.RouterLearningStrategySuccessConstrained
}

func (successConstrainedAdaptationStrategy) Select(
	router *OpenAIRouter,
	input routerLearningInput,
	preflight routerLearningProtectionPreflight,
	cfg config.RouterLearningAdaptationConfig,
) routerLearningDecision {
	if router == nil {
		return routerLearningDecision{}
	}
	return router.applyRoutingSamplingAdaptation(input, preflight, cfg)
}
