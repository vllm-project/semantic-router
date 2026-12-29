package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// A model priced without cached_input_per_1m has no cache discount on record,
// so its cache reads cost the prompt rate, as its cache writes do without
// cache_write_per_1m. Only an explicit zero makes them free. The spend budgets
// settle at this cost.
func TestCacheReadsWithoutARateCostThePromptRate(t *testing.T) {
	for name, tc := range map[string]struct {
		rate string
		want float64
	}{
		"left out":      {"", 0.0208},
		"explicit zero": {", cached_input_per_1m: 0", 0.0028},
		"discount":      {", cached_input_per_1m: 0.5", 0.0073},
	} {
		t.Run(name, func(t *testing.T) {
			cfg, err := config.ParseYAMLBytes([]byte(`version: v0.5
listeners: [{name: public, address: 127.0.0.1, port: 8899}]
providers:
  defaults: {model: model-a}
  models:
    - name: model-a
      pricing: {currency: USD, prompt_per_1m: 2, completion_per_1m: 8` + tc.rate + `}
      backend_refs: [{name: a, endpoint: "127.0.0.1:8000", protocol: http, provider: vllm}]
recipes: [{name: default}]
entrypoints: [{model_names: [auto], recipe: default, default: true}]
`))
			require.NoError(t, err)
			ctx := &RequestContext{RequestModel: "model-a"}

			(&OpenAIRouter{Config: cfg}).recordResponseCost(ctx, 0, responseUsageMetrics{
				promptTokens: 10_000, promptTokensReported: true,
				cachedPromptTokens: 9_000, cachedPromptTokensReported: true,
				completionTokens: 100, completionTokensReported: true,
			})

			require.True(t, ctx.RequestCostPriced)
			require.InDelta(t, tc.want, ctx.RequestCost, 1e-9)
		})
	}
}
