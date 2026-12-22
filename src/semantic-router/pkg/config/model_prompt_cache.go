package config

import (
	"fmt"
	"sort"
)

// ModelPromptCache is providers.models[].prompt_cache: how the Router marks
// prompt-cache breakpoints in the requests it sends the model.
type ModelPromptCache struct {
	// Automatic has the Router add breakpoints to a request it sends the
	// model over Anthropic Messages when the client sent no cache_control:
	// the end of the tools and system prompt, the end of the conversation,
	// and the end of the previous user turn. A request with a breakpoint of
	// the client's keeps its own and gets none, and so does one sent over
	// another API. It takes over from a route's prompt_cache plugin for this
	// model.
	Automatic bool `yaml:"automatic,omitempty"`
	// TTL is how long the provider keeps what the breakpoints mark: 5m, the
	// default, or 1h.
	TTL string `yaml:"ttl,omitempty" jsonschema:"enum=5m,enum=1h"`
}

// EffectiveTTL is the lifetime the breakpoints ask for.
func (c ModelPromptCache) EffectiveTTL() string {
	if c.TTL == "" {
		return promptCacheDefaultTTL
	}
	return c.TTL
}

func validateModelPromptCache(model string, c ModelPromptCache) error {
	switch c.TTL {
	case "", "5m", "1h":
		return nil
	default:
		return fmt.Errorf("providers.models[%s].prompt_cache.ttl must be 5m or 1h, got %q", model, c.TTL)
	}
}

// promptCacheWarnings name the models whose automatic breakpoints can never
// apply, because the Router reaches them over an API other than Anthropic
// Messages.
func promptCacheWarnings(cfg *RouterConfig) []ConfigWarning {
	names := make([]string, 0, len(cfg.ModelConfig))
	for name, params := range cfg.ModelConfig {
		if params.PromptCache.Automatic && CanonicalAPIFormat(params.APIFormat) != APIFormatMessages {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	var warnings []ConfigWarning
	for _, name := range names {
		warnings = append(warnings, ConfigWarning{
			Code:  CodePromptCacheNotMessages,
			Field: fmt.Sprintf("providers.models[%s].prompt_cache.automatic", name),
			Message: "the Router adds prompt-cache breakpoints only to requests it sends over Anthropic Messages, " +
				"and this model's api_format is another API, so its requests get none",
		})
	}
	return warnings
}
