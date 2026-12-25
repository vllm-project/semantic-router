package config

import (
	"fmt"
	"sort"
)

// ModelPromptCache is providers.models[].prompt_cache: how the Router marks
// prompt-cache breakpoints in the requests it sends the model, and whether it
// keeps the prompts they mark cached while a client runs tools.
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
	// KeepWarm has the Router read a prompt again while the client runs the
	// tools its answer asked for, so the provider still holds it when their
	// results come back.
	KeepWarm PromptCacheKeepWarm `yaml:"keep_warm,omitempty"`
}

// PromptCacheKeepWarm is providers.models[].prompt_cache.keep_warm. Anthropic
// keeps a cached prompt for five minutes from its last read, so the result of
// a tool that ran longer has the whole conversation written again. With it,
// the Router reads the prompt again shortly before then, for as long as the
// client's tools run.
type PromptCacheKeepWarm struct {
	// Enabled turns it on for the prompts the Router sends the model over
	// Anthropic Messages, whoever placed their breakpoints.
	Enabled bool `yaml:"enabled,omitempty"`
	// MaxReads is how many times a prompt is read again after one answer: 4
	// by default, which covers a tool that runs for 23 minutes.
	MaxReads int `yaml:"max_reads,omitempty" jsonschema:"minimum=0,maximum=12"`
	// MinPromptTokens is the smallest cached prompt worth reading again:
	// 20000 tokens by default.
	MinPromptTokens int `yaml:"min_prompt_tokens,omitempty" jsonschema:"minimum=0"`
}

const (
	defaultKeepWarmReads           = 4
	maxKeepWarmReads               = 12
	defaultKeepWarmMinPromptTokens = 20000
)

// EffectiveTTL is the lifetime the breakpoints ask for.
func (c ModelPromptCache) EffectiveTTL() string {
	if c.TTL == "" {
		return promptCacheDefaultTTL
	}
	return c.TTL
}

// EffectiveMaxReads is how many times a prompt is read again after one answer.
func (k PromptCacheKeepWarm) EffectiveMaxReads() int {
	if k.MaxReads == 0 {
		return defaultKeepWarmReads
	}
	return k.MaxReads
}

// EffectiveMinPromptTokens is the smallest cached prompt worth reading again.
func (k PromptCacheKeepWarm) EffectiveMinPromptTokens() int {
	if k.MinPromptTokens == 0 {
		return defaultKeepWarmMinPromptTokens
	}
	return k.MinPromptTokens
}

// KeepsPromptsWarm reports whether any model has its prompts read again while
// a client runs tools.
func (c *RouterConfig) KeepsPromptsWarm() bool {
	if c == nil {
		return false
	}
	for _, params := range c.ModelConfig {
		if params.PromptCache.KeepWarm.Enabled {
			return true
		}
	}
	return false
}

func validateModelPromptCache(model string, c ModelPromptCache) error {
	switch c.TTL {
	case "", "5m", "1h":
	default:
		return fmt.Errorf("providers.models[%s].prompt_cache.ttl must be 5m or 1h, got %q", model, c.TTL)
	}
	if reads := c.KeepWarm.MaxReads; reads < 0 || reads > maxKeepWarmReads {
		return fmt.Errorf("providers.models[%s].prompt_cache.keep_warm.max_reads must be between 1 and %d, got %d", model, maxKeepWarmReads, reads)
	}
	if tokens := c.KeepWarm.MinPromptTokens; tokens < 0 {
		return fmt.Errorf("providers.models[%s].prompt_cache.keep_warm.min_prompt_tokens must not be negative, got %d", model, tokens)
	}
	return nil
}

// promptCacheWarnings name the models whose automatic breakpoints or warm
// prompts can never apply, because the Router reaches them over an API other
// than Anthropic Messages.
func promptCacheWarnings(cfg *RouterConfig) []ConfigWarning {
	names := make([]string, 0, len(cfg.ModelConfig))
	for name, params := range cfg.ModelConfig {
		if CanonicalAPIFormat(params.APIFormat) != APIFormatMessages {
			names = append(names, name)
		}
	}
	sort.Strings(names)
	var warnings []ConfigWarning
	warn := func(name, field, message string) {
		warnings = append(warnings, ConfigWarning{
			Code:    CodePromptCacheNotMessages,
			Field:   fmt.Sprintf("providers.models[%s].prompt_cache.%s", name, field),
			Message: message,
		})
	}
	for _, name := range names {
		settings := cfg.ModelConfig[name].PromptCache
		if settings.Automatic {
			warn(name, "automatic", "the Router adds prompt-cache breakpoints only to requests it sends over Anthropic Messages, "+
				"and this model's api_format is another API, so its requests get none")
		}
		if settings.KeepWarm.Enabled {
			warn(name, "keep_warm", "the Router reads again only prompts it sent over Anthropic Messages, "+
				"and this model's api_format is another API, so its prompts are never kept warm")
		}
	}
	return warnings
}
