package config

import (
	"encoding/json"
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

const (
	ResponseCacheModeSemantic          = "semantic"
	ResponseCacheModeExact             = "exact"
	ResponseCacheModeExactThenSemantic = "exact_then_semantic"
)

// DecisionPlugin represents a plugin configuration for a decision.
// Type is the plugin identifier; the authoritative supported set is registered in
// routing_surface_catalog (and DSL/compiler surfaces), not duplicated here.
type DecisionPlugin struct {
	Type string `yaml:"type" json:"type" jsonschema:"required"`

	// Configuration stores the plugin payload as normalized structured bytes.
	Configuration *StructuredPayload `yaml:"configuration,omitempty" json:"configuration,omitempty" jsonschema:"required"`
}

// ResponseCacheSemanticConfig controls the semantic tier: a request reuses
// the answer of a cached request that asks the same thing.
type ResponseCacheSemanticConfig struct {
	// Match finds the cached requests a request may reuse: recall bounds
	// their similarity, and a same_request judge confirms them. Without one
	// the response cache's default runs: the 3 most similar at 0.8 or more,
	// each confirmed by same_request on the decision model.
	Match *MatchConfig `json:"match,omitempty" yaml:"match,omitempty"`
}

// ResponseCacheRequestControlsConfig authorizes bounded request-level cache directives.
type ResponseCacheRequestControlsConfig struct {
	Enabled       bool     `json:"enabled,omitempty" yaml:"enabled,omitempty"`
	Header        string   `json:"header,omitempty" yaml:"header,omitempty"`
	Allowed       []string `json:"allowed,omitempty" yaml:"allowed,omitempty"`
	MaxTTLSeconds *int     `json:"max_ttl_seconds,omitempty" yaml:"max_ttl_seconds,omitempty"`
}

// ResponseCachePersonalizedConfig controls post-enrichment response caching.
type ResponseCachePersonalizedConfig struct {
	Mode string `json:"mode,omitempty" yaml:"mode,omitempty"`
}

type ResponseCacheRevisionConfig struct {
	CacheEpoch     string `json:"cache_epoch,omitempty" yaml:"cache_epoch,omitempty"`
	ModelRevision  string `json:"model_revision,omitempty" yaml:"model_revision,omitempty"`
	PromptRevision string `json:"prompt_revision,omitempty" yaml:"prompt_revision,omitempty"`
	PolicyRevision string `json:"policy_revision,omitempty" yaml:"policy_revision,omitempty"`
}

// ResponseCachePluginConfig represents route-local response reuse policy.
type ResponseCachePluginConfig struct {
	Enabled         bool                                `json:"enabled" yaml:"enabled"`
	Mode            string                              `json:"mode,omitempty" yaml:"mode,omitempty"`
	Scope           string                              `json:"scope,omitempty" yaml:"scope,omitempty"`
	TTLSeconds      *int                                `json:"ttl_seconds,omitempty" yaml:"ttl_seconds,omitempty"`
	Semantic        *ResponseCacheSemanticConfig        `json:"semantic,omitempty" yaml:"semantic,omitempty"`
	RequestControls *ResponseCacheRequestControlsConfig `json:"request_controls,omitempty" yaml:"request_controls,omitempty"`
	Personalized    *ResponseCachePersonalizedConfig    `json:"personalized,omitempty" yaml:"personalized,omitempty"`
	Revision        *ResponseCacheRevisionConfig        `json:"revision,omitempty" yaml:"revision,omitempty"`
}

// SemanticMatch is the match block the semantic tier runs as written; nil
// runs the response cache's default.
func (c *ResponseCachePluginConfig) SemanticMatch() *MatchConfig {
	if c == nil || c.Semantic == nil {
		return nil
	}
	return c.Semantic.Match
}

// EffectiveRequestControls are the request-level cache directives the plugin
// allows; none without request_controls.
func (c *ResponseCachePluginConfig) EffectiveRequestControls() ResponseCacheRequestControlsConfig {
	if c == nil || c.RequestControls == nil {
		return ResponseCacheRequestControlsConfig{}
	}
	return *c.RequestControls
}

// FastResponsePluginConfig represents configuration for fast_response plugin.
type FastResponsePluginConfig struct {
	// Enabled false turns off the fast_response a decision inherits.
	Enabled *bool  `json:"enabled,omitempty" yaml:"enabled,omitempty"`
	Message string `json:"message" yaml:"message"`
	// Block refuses the request with HTTP 400 and Message as the error,
	// instead of answering with Message as the model's reply.
	Block bool `json:"block,omitempty" yaml:"block,omitempty"`
}

// IsEnabled reports whether the fast_response runs: unless enabled is false.
func (c *FastResponsePluginConfig) IsEnabled() bool {
	return c != nil && (c.Enabled == nil || *c.Enabled)
}

// RequestParamsPluginConfig represents configuration for request_params plugin.
// This plugin validates, defaults, caps, and strips request body parameters.
type RequestParamsPluginConfig struct {
	// DefaultMaxTokens supplies an output bound only when the caller omits it.
	DefaultMaxTokens *OutputTokenDefault `json:"default_max_tokens,omitempty" yaml:"default_max_tokens,omitempty"`
	// BlockedParams is a list of parameters that should be blocked/stripped.
	BlockedParams []string `json:"blocked_params,omitempty" yaml:"blocked_params,omitempty"`
	// MaxTokensLimit sets the maximum allowed value for max_tokens.
	MaxTokensLimit *int `json:"max_tokens_limit,omitempty" yaml:"max_tokens_limit,omitempty"`
	// MaxN is the maximum allowed value for n (number of completions).
	MaxN *int `json:"max_n,omitempty" yaml:"max_n,omitempty"`
	// Sampling defaults supply scalar parameters only when the caller omits them
	// and the field is not present in the effective blocked_params.
	Temperature       *float64 `json:"temperature,omitempty" yaml:"temperature,omitempty" jsonschema:"minimum=0,maximum=2"`
	TopP              *float64 `json:"top_p,omitempty" yaml:"top_p,omitempty" jsonschema:"minimum=0,maximum=1"`
	TopK              *int64   `json:"top_k,omitempty" yaml:"top_k,omitempty" jsonschema:"minimum=-1"`
	MinP              *float64 `json:"min_p,omitempty" yaml:"min_p,omitempty" jsonschema:"minimum=0,maximum=1"`
	RepetitionPenalty *float64 `json:"repetition_penalty,omitempty" yaml:"repetition_penalty,omitempty" jsonschema:"exclusiveMinimum=0"`
	FrequencyPenalty  *float64 `json:"frequency_penalty,omitempty" yaml:"frequency_penalty,omitempty" jsonschema:"minimum=-2,maximum=2"`
	PresencePenalty   *float64 `json:"presence_penalty,omitempty" yaml:"presence_penalty,omitempty" jsonschema:"minimum=-2,maximum=2"`
}

// How system_prompt applies its prompt: insert puts it before the first
// system block's content, replace takes the place of every system and
// developer block.
const (
	SystemPromptModeInsert  = "insert"
	SystemPromptModeReplace = "replace"
)

// SystemPromptPluginConfig represents configuration for system_prompt plugin.
type SystemPromptPluginConfig struct {
	Enabled      *bool  `json:"enabled,omitempty" yaml:"enabled,omitempty"`
	SystemPrompt string `json:"system_prompt,omitempty" yaml:"system_prompt,omitempty"`
	Mode         string `json:"mode,omitempty" yaml:"mode,omitempty" jsonschema:"enum=insert,enum=replace"`
}

// IsEnabled preserves the implicit activation of a nonempty system prompt.
func (c *SystemPromptPluginConfig) IsEnabled() bool {
	if c == nil {
		return false
	}
	if c.Enabled != nil {
		return *c.Enabled
	}
	return c.SystemPrompt != ""
}

func (c *SystemPromptPluginConfig) EffectiveMode() string {
	if c == nil || c.Mode == "" {
		return SystemPromptModeInsert
	}
	return c.Mode
}

func validateSystemPromptPlugin(at PluginAt, p *SystemPromptPluginConfig) error {
	switch p.Mode {
	case "", SystemPromptModeInsert, SystemPromptModeReplace:
		return nil
	}
	return at.Errorf("mode must be insert or replace")
}

// HeaderMutationPluginConfig represents configuration for header_mutation plugin.
type HeaderMutationPluginConfig struct {
	Add    []HeaderPair `json:"add,omitempty" yaml:"add,omitempty"`
	Update []HeaderPair `json:"update,omitempty" yaml:"update,omitempty"`
	Delete []string     `json:"delete,omitempty" yaml:"delete,omitempty"`
}

// HeaderPair represents a header name-value pair.
type HeaderPair struct {
	Name  string `json:"name" yaml:"name"`
	Value string `json:"value" yaml:"value"`
}

// RouterReplayPluginConfig represents configuration for router_replay plugin.
type RouterReplayPluginConfig struct {
	Enabled bool `json:"enabled" yaml:"enabled"`
	// PromptCapture is what a record keeps of the request and its answer
	// besides routing data: none, raw or verified (PromptCaptureMode). Unset
	// is none.
	PromptCapture       string `json:"prompt_capture,omitempty" yaml:"prompt_capture,omitempty" jsonschema:"enum=none,enum=raw,enum=verified"`
	MaxRecords          int    `json:"max_records,omitempty" yaml:"max_records,omitempty"`
	CaptureRequestBody  bool   `json:"capture_request_body,omitempty" yaml:"capture_request_body,omitempty"`
	CaptureResponseBody bool   `json:"capture_response_body,omitempty" yaml:"capture_response_body,omitempty"`
	// CaptureToolResults keeps client tool-result text in the captured request
	// body and in each client_tool_result step's Output, bounded by
	// MaxToolTraceBytes. It stores nothing unless PromptCapture is raw and
	// CaptureRequestBody is on, and principals without replay.detail still
	// read the results redacted.
	CaptureToolResults bool `json:"capture_tool_results,omitempty" yaml:"capture_tool_results,omitempty"`
	// CaptureSessionName keeps the name a run reads by, whatever
	// PromptCapture says: the name the client's harness gave the session, its
	// title or a /rename, else the first 120 characters of the main agent's
	// first prompt. Nil where no layer sets it, which keeps it. Never kept on
	// a masking route, and principals without replay.detail read it cleared.
	CaptureSessionName *bool `json:"capture_session_name,omitempty" yaml:"capture_session_name,omitempty"`
	// CaptureToolNames keeps a run's tool history whatever PromptCapture
	// says: each tool call's name and call id, the status of its result, the
	// names of the tools each request offered, and the subagent kind the
	// harness sends, but no arguments, results, schemas or other text. Nil
	// where no layer sets it, which keeps it. Never kept on a masking route.
	CaptureToolNames *bool `json:"capture_tool_names,omitempty" yaml:"capture_tool_names,omitempty"`
	MaxBodyBytes     int   `json:"max_body_bytes,omitempty" yaml:"max_body_bytes,omitempty"`
	// MaxPromptBytes caps the prompt a record keeps under raw and verified,
	// cut on a UTF-8 boundary; a cut record keeps the whole prompt's size and
	// SHA-256. 0 means no limit. Nil where no layer sets it, so that
	// PromptByteLimit can fall back to MaxToolTraceBytes.
	MaxPromptBytes *int `json:"max_prompt_bytes,omitempty" yaml:"max_prompt_bytes,omitempty" jsonschema:"minimum=0"`
	// MaxToolTraceBytes caps each structured tool text field
	// (ToolDefinitions, ToolTraceStep.Text, Arguments and Output).
	// 0 means no limit. Configurable independently of MaxBodyBytes so that
	// structured fields remain complete even when the raw body is truncated.
	// Nil where no layer sets it: then ToolTraceByteLimit is 64 KiB, which
	// bounds the steps' raw copies too, and the trace has a total budget.
	MaxToolTraceBytes *int `json:"max_tool_trace_bytes,omitempty" yaml:"max_tool_trace_bytes,omitempty"`
	// MaxToolTraceTotalBytes caps the text all steps of a record keep
	// together, raw copies included: the oldest steps are dropped first, and
	// the newest is always kept. 0 means no limit. Nil where no layer sets it:
	// see ToolTraceTotalByteLimit.
	MaxToolTraceTotalBytes *int `json:"max_tool_trace_total_bytes,omitempty" yaml:"max_tool_trace_total_bytes,omitempty" jsonschema:"minimum=0"`
	// MaxToolTraceSteps caps the number of ToolTraceStep entries retained per
	// record. Long agent sessions produce one step per tool-call turn, so an
	// unbounded chain (e.g. a runaway hermes-style loop) can otherwise grow
	// without limit and OOM the router process. When the cap is exceeded the
	// oldest steps are dropped and ToolTrace.StepsTruncated is set so callers
	// can see that a cap was applied. 0 means no limit.
	MaxToolTraceSteps int `json:"max_tool_trace_steps,omitempty" yaml:"max_tool_trace_steps,omitempty"`
	// CostBaselineModel is the configured model a record's savings compare
	// with: the same recorded tokens at that model's rates, so a request
	// routed to a dearer model saves a negative amount. Unset, the baseline is
	// the most expensive model of the selected recipe's pool.
	CostBaselineModel string `json:"cost_baseline_model,omitempty" yaml:"cost_baseline_model,omitempty"`
	// Shadow sends sampled copies of the decision's requests to candidate
	// models, whose outcomes the replay record keeps. It runs while the
	// decision records replays.
	Shadow *RouterReplayShadowConfig `json:"shadow,omitempty" yaml:"shadow,omitempty" jsonschema:"nullable"`
	// CapturePersonalData is the deprecated form of PromptCapture: false
	// meant verified and true raw. Loading a configuration rewrites it as
	// prompt_capture in its own layer, with a warning; in a policy assembled
	// otherwise it decides only where PromptCapture is unset.
	CapturePersonalData *bool `json:"capture_personal_data,omitempty" yaml:"capture_personal_data,omitempty"`
}

// RouterReplayShadowConfig sends bounded, sampled copies of the approved
// provider-bound request to candidate models and captures their outcomes in Replay.
type RouterReplayShadowConfig struct {
	// Models names the configured backends observed for the same approved input.
	Models []string `json:"models" yaml:"models"`
	// SampleRate is the fraction of eligible requests that are shadowed, in
	// [0, 1]. nil means every eligible request; 0 disables dispatch while
	// keeping the shadow declared.
	SampleRate *float64              `json:"sample_rate,omitempty" yaml:"sample_rate,omitempty" jsonschema:"nullable"`
	Execution  ShadowExecutionConfig `json:"execution,omitempty" yaml:"execution,omitempty"`
	Budget     ShadowBudgetConfig    `json:"budget,omitempty" yaml:"budget,omitempty"`
	Capture    ShadowCaptureConfig   `json:"capture,omitempty" yaml:"capture,omitempty"`
	// ForwardHeaders lists decision header mutations explicitly allowed on shadow copies.
	ForwardHeaders []string `json:"forward_headers,omitempty" yaml:"forward_headers,omitempty"`
}

// ShadowExecutionConfig bounds all observations of one recipe and decision.
type ShadowExecutionConfig struct {
	MaxConcurrency *int `json:"max_concurrency,omitempty" yaml:"max_concurrency,omitempty" jsonschema:"nullable"`
	MaxQueueSize   *int `json:"max_queue_size,omitempty" yaml:"max_queue_size,omitempty" jsonschema:"nullable"`
	// Timeout includes queue wait and every candidate's execution.
	Timeout string `json:"timeout,omitempty" yaml:"timeout,omitempty" jsonschema:"minLength=1,maxLength=128"`
}

// ShadowBudgetConfig applies to one sampled request, across all candidates.
type ShadowBudgetConfig struct {
	MaxResponseBytes *int `json:"max_response_bytes,omitempty" yaml:"max_response_bytes,omitempty" jsonschema:"nullable"`
	// MaxEstimatedTokens bounds the estimated input and reserved output across the group.
	MaxEstimatedTokens *int `json:"max_estimated_tokens,omitempty" yaml:"max_estimated_tokens,omitempty" jsonschema:"nullable,minimum=1,maximum=9007199254740991"`
	// MaxEstimatedCost admits a sampled group in the configured budget currency.
	MaxEstimatedCost *float64 `json:"max_estimated_cost,omitempty" yaml:"max_estimated_cost,omitempty" jsonschema:"nullable,exclusiveMinimum=0"`
}

// ShadowCaptureConfig controls aggregate answer-text capture for one request.
type ShadowCaptureConfig struct {
	Enabled  bool `json:"enabled" yaml:"enabled"`
	MaxBytes *int `json:"max_bytes,omitempty" yaml:"max_bytes,omitempty" jsonschema:"nullable"`
}

// GetPlugin returns the plugin entry for a specific plugin type.
func (d *Decision) GetPlugin(pluginType string) *DecisionPlugin {
	normalizedTarget := NormalizeDecisionPluginType(pluginType)
	for i := range d.Plugins {
		if NormalizeDecisionPluginType(d.Plugins[i].Type) == normalizedTarget {
			return &d.Plugins[i]
		}
	}
	return nil
}

// HasPlugin reports whether the decision includes a plugin of the given type.
func (d *Decision) HasPlugin(pluginType string) bool {
	return d.GetPlugin(pluginType) != nil
}

// UnmarshalPluginConfig converts a plugin payload into the given target struct.
func UnmarshalPluginConfig(config *StructuredPayload, target interface{}) error {
	if config == nil {
		return fmt.Errorf("plugin configuration is nil")
	}
	return config.DecodeInto(target)
}

// GetResponseCacheConfig returns route-local response cache settings.
func (d *Decision) GetResponseCacheConfig() *ResponseCachePluginConfig {
	result := &ResponseCachePluginConfig{}
	return decodeDecisionPlugin(d, DecisionPluginResponseCache, result)
}

// GetSystemPromptConfig returns the system_prompt plugin configuration.
func (d *Decision) GetSystemPromptConfig() *SystemPromptPluginConfig {
	return SystemPromptPluginOf(d.Plugins)
}

// SystemPromptPluginOf is the system_prompt plugin among a request's
// plugins, nil without one.
func SystemPromptPluginOf(plugins []DecisionPlugin) *SystemPromptPluginConfig {
	return decodePlugin(plugins, DecisionPluginSystemPrompt, &SystemPromptPluginConfig{})
}

// GetHeaderMutationConfig returns the header_mutation plugin configuration.
func (d *Decision) GetHeaderMutationConfig() *HeaderMutationPluginConfig {
	return HeaderMutationPluginOf(d.Plugins)
}

// HeaderMutationPluginOf is the header_mutation plugin among a request's
// plugins, nil without one.
func HeaderMutationPluginOf(plugins []DecisionPlugin) *HeaderMutationPluginConfig {
	return decodePlugin(plugins, DecisionPluginHeaderMutation, &HeaderMutationPluginConfig{})
}

// GetRouterReplayConfig returns the router_replay plugin configuration.
func (d *Decision) GetRouterReplayConfig() *RouterReplayPluginConfig {
	result := &RouterReplayPluginConfig{}
	return decodeDecisionPlugin(d, "router_replay", result)
}

// GetFastResponseConfig returns the fast_response plugin configuration.
func (d *Decision) GetFastResponseConfig() *FastResponsePluginConfig {
	return FastResponsePluginOf(d.Plugins)
}

// FastResponsePluginOf is the fast_response plugin among a request's plugins,
// nil without one or when disabled.
func FastResponsePluginOf(plugins []DecisionPlugin) *FastResponsePluginConfig {
	plugin := decodePlugin(plugins, DecisionPluginFastResponse, &FastResponsePluginConfig{})
	if !plugin.IsEnabled() {
		return nil
	}
	return plugin
}

// GetRequestParamsConfig returns the request_params plugin configuration.
func (d *Decision) GetRequestParamsConfig() *RequestParamsPluginConfig {
	if d == nil {
		return nil
	}
	return RequestParamsPluginOf(d.Plugins)
}

// EffectiveRequestParams returns the request_params policy for a specific
// candidate ModelRef on the decision, merging ref.RequestParams field-by-field
// over the decision's own effective request_params plugin.
func (d *Decision) EffectiveRequestParams(ref *ModelRef) *RequestParamsPluginConfig {
	var base *RequestParamsPluginConfig
	if d != nil {
		base = d.GetRequestParamsConfig()
	}
	var over *RequestParamsPluginConfig
	if ref != nil {
		over = ref.RequestParams
	}
	return MergeRequestParamsConfig(base, over)
}

// RequestParamsPluginOf is the request_params plugin among a request's
// plugins, nil without one.
func RequestParamsPluginOf(plugins []DecisionPlugin) *RequestParamsPluginConfig {
	return decodePlugin(plugins, DecisionPluginRequestParams, &RequestParamsPluginConfig{})
}

// MergeRequestParamsConfig layers over field-by-field onto base, matching how
// decision plugins layer over recipe and global plugins.
func MergeRequestParamsConfig(base, over *RequestParamsPluginConfig) *RequestParamsPluginConfig {
	if over == nil {
		return base.Clone()
	}
	if base == nil {
		return over.Clone()
	}
	merged := base.Clone()
	if over.DefaultMaxTokens != nil {
		v := *over.DefaultMaxTokens
		merged.DefaultMaxTokens = &v
	}
	if over.BlockedParams != nil {
		merged.BlockedParams = append([]string(nil), over.BlockedParams...)
	}
	if over.MaxTokensLimit != nil {
		v := *over.MaxTokensLimit
		merged.MaxTokensLimit = &v
	}
	if over.MaxN != nil {
		v := *over.MaxN
		merged.MaxN = &v
	}
	if over.Temperature != nil {
		v := *over.Temperature
		merged.Temperature = &v
	}
	if over.TopP != nil {
		v := *over.TopP
		merged.TopP = &v
	}
	if over.TopK != nil {
		v := *over.TopK
		merged.TopK = &v
	}
	if over.MinP != nil {
		v := *over.MinP
		merged.MinP = &v
	}
	if over.RepetitionPenalty != nil {
		v := *over.RepetitionPenalty
		merged.RepetitionPenalty = &v
	}
	if over.FrequencyPenalty != nil {
		v := *over.FrequencyPenalty
		merged.FrequencyPenalty = &v
	}
	if over.PresencePenalty != nil {
		v := *over.PresencePenalty
		merged.PresencePenalty = &v
	}
	return merged
}

// MarshalYAML preserves an explicit empty blocked_params slice ([]string{})
// while omitting a nil BlockedParams so inheritance vs. explicit clearing
// survives YAML round-trips.
func (c RequestParamsPluginConfig) MarshalYAML() (interface{}, error) {
	if c.BlockedParams != nil && len(c.BlockedParams) == 0 {
		type withBlocked struct {
			DefaultMaxTokens  *OutputTokenDefault `yaml:"default_max_tokens,omitempty"`
			BlockedParams     []string            `yaml:"blocked_params"`
			MaxTokensLimit    *int                `yaml:"max_tokens_limit,omitempty"`
			MaxN              *int                `yaml:"max_n,omitempty"`
			Temperature       *float64            `yaml:"temperature,omitempty"`
			TopP              *float64            `yaml:"top_p,omitempty"`
			TopK              *int64              `yaml:"top_k,omitempty"`
			MinP              *float64            `yaml:"min_p,omitempty"`
			RepetitionPenalty *float64            `yaml:"repetition_penalty,omitempty"`
			FrequencyPenalty  *float64            `yaml:"frequency_penalty,omitempty"`
			PresencePenalty   *float64            `yaml:"presence_penalty,omitempty"`
		}
		return withBlocked{
			DefaultMaxTokens:  c.DefaultMaxTokens,
			BlockedParams:     []string{},
			MaxTokensLimit:    c.MaxTokensLimit,
			MaxN:              c.MaxN,
			Temperature:       c.Temperature,
			TopP:              c.TopP,
			TopK:              c.TopK,
			MinP:              c.MinP,
			RepetitionPenalty: c.RepetitionPenalty,
			FrequencyPenalty:  c.FrequencyPenalty,
			PresencePenalty:   c.PresencePenalty,
		}, nil
	}
	type plain RequestParamsPluginConfig
	return plain(c), nil
}

// MarshalJSON preserves an explicit empty blocked_params slice ([]string{})
// while omitting a nil BlockedParams so inheritance vs. explicit clearing
// survives JSON and StructuredPayload round-trips.
func (c RequestParamsPluginConfig) MarshalJSON() ([]byte, error) {
	if c.BlockedParams != nil && len(c.BlockedParams) == 0 {
		type plain RequestParamsPluginConfig
		out := struct {
			plain
			BlockedParams []string `json:"blocked_params"`
		}{
			plain:         plain(c),
			BlockedParams: []string{},
		}
		return json.Marshal(out)
	}
	type plain RequestParamsPluginConfig
	return json.Marshal(plain(c))
}

// Clone returns a deep copy of RequestParamsPluginConfig.
func (c *RequestParamsPluginConfig) Clone() *RequestParamsPluginConfig {
	if c == nil {
		return nil
	}
	copyCfg := *c
	if c.DefaultMaxTokens != nil {
		v := *c.DefaultMaxTokens
		copyCfg.DefaultMaxTokens = &v
	}
	if c.BlockedParams != nil {
		copyCfg.BlockedParams = make([]string, len(c.BlockedParams))
		copy(copyCfg.BlockedParams, c.BlockedParams)
	}
	if c.MaxTokensLimit != nil {
		v := *c.MaxTokensLimit
		copyCfg.MaxTokensLimit = &v
	}
	if c.MaxN != nil {
		v := *c.MaxN
		copyCfg.MaxN = &v
	}
	if c.Temperature != nil {
		v := *c.Temperature
		copyCfg.Temperature = &v
	}
	if c.TopP != nil {
		v := *c.TopP
		copyCfg.TopP = &v
	}
	if c.TopK != nil {
		v := *c.TopK
		copyCfg.TopK = &v
	}
	if c.MinP != nil {
		v := *c.MinP
		copyCfg.MinP = &v
	}
	if c.RepetitionPenalty != nil {
		v := *c.RepetitionPenalty
		copyCfg.RepetitionPenalty = &v
	}
	if c.FrequencyPenalty != nil {
		v := *c.FrequencyPenalty
		copyCfg.FrequencyPenalty = &v
	}
	if c.PresencePenalty != nil {
		v := *c.PresencePenalty
		copyCfg.PresencePenalty = &v
	}
	return &copyCfg
}

func decodeDecisionPlugin[T any](d *Decision, pluginType string, result *T) *T {
	plugin := d.GetPlugin(pluginType)
	if plugin == nil || plugin.Configuration == nil {
		return nil
	}

	if err := UnmarshalPluginConfig(plugin.Configuration, result); err != nil {
		logging.Errorf("Failed to unmarshal %s config: %v", pluginType, err)
		return nil
	}
	return result
}
