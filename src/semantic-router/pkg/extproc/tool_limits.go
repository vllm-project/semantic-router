package extproc

import (
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// modelToolLimitMismatch refuses a request that declares more tools than
// model's backends accept (providers.models[].max_tools). Its category is
// unsupported_feature, so auto routing passes over the model to a candidate
// that takes them, and answers the client with it when none does.
func (r *OpenAIRouter) modelToolLimitMismatch(model string, tools int) error {
	if r == nil || r.Config == nil {
		return nil
	}
	limit := r.Config.ModelConfig[model].MaxTools
	if limit <= 0 || tools <= limit {
		return nil
	}
	refusal := llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "tools_limit", fmt.Sprintf(
		"tool limit exceeded: the request declares %d tools, and model %q accepts at most %d", tools, model, limit,
	), nil)
	refusal.Parameter = "tools"
	return refusal
}
