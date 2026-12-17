package config

import (
	"fmt"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// What a replay record keeps of the request and its answer besides routing
// data (the decision, model, signals, timing, ids and usage).
const (
	// PromptCaptureNone keeps no request or response text, and reads no
	// prompt for personal data. It is the default.
	PromptCaptureNone = "none"
	// PromptCaptureRaw keeps the prompt, and the bodies and tool traces the
	// capture switches allow, as they came.
	PromptCaptureRaw = "raw"
	// PromptCaptureVerified keeps the exact prompt alone, once the recipe's
	// pii rules read it whole and find no personal data.
	PromptCaptureVerified = "verified"
)

const (
	defaultRouterReplayMaxRecords   = 10000
	defaultRouterReplayMaxBodyBytes = 4096
	// defaultRouterReplayMaxToolTraceSteps caps the per-record tool-trace
	// step count by default so an agentic session that loops forever can't
	// drive the router to OOM (see #1835). 100 covers normal multi-tool
	// flows without losing the user query at the head of the timeline; the
	// truncation policy is "drop oldest" so the most recent steps stay.
	defaultRouterReplayMaxToolTraceSteps = 100
	// defaultRouterReplayMaxPromptBytes caps the prompt a record keeps under
	// raw and verified capture when neither max_prompt_bytes nor
	// max_tool_trace_bytes is set: 64 KiB, about 16K tokens of English text,
	// keeps nearly every chat prompt whole and the head of a long one, so
	// 10,000 records of 1M-token prompts take some 640 MiB, not 40 GB.
	defaultRouterReplayMaxPromptBytes = 64 << 10
	// defaultRouterReplayMaxToolTraceBytes caps each text field of a trace
	// step, and the tool definitions, where no layer sets
	// max_tool_trace_bytes: the prompt's 64 KiB, so that a long user turn
	// keeps no more in the trace than in the prompt.
	defaultRouterReplayMaxToolTraceBytes = 64 << 10
	// defaultRouterReplayMaxToolTraceTotalBytes caps the text of all steps of
	// a record together where neither trace limit is set: 256 KiB, so that
	// 100 steps cannot keep 100 times a field's limit, and 10,000 records of
	// long agent sessions take some 2.5 GiB of trace, not tens of GB.
	defaultRouterReplayMaxToolTraceTotalBytes = 256 << 10
)

// DefaultRouterReplayPluginConfig leaves PromptCapture unset, which is none,
// so that a deprecated capture_personal_data still decides where it is set.
func DefaultRouterReplayPluginConfig() RouterReplayPluginConfig {
	return RouterReplayPluginConfig{
		Enabled:             true,
		MaxRecords:          defaultRouterReplayMaxRecords,
		CaptureRequestBody:  true,
		CaptureResponseBody: true,
		MaxBodyBytes:        defaultRouterReplayMaxBodyBytes,
		MaxToolTraceSteps:   defaultRouterReplayMaxToolTraceSteps,
	}
}

// defaultRouterReplayPolicy is the policy of a request none of whose layers
// has a router_replay plugin: a record of its routing data (the route,
// decision, models, usage, cost, latency, status and ids) and no request or
// response text, in the store's default bounds.
func defaultRouterReplayPolicy() *RouterReplayPluginConfig {
	policy := DefaultRouterReplayPluginConfig()
	return &policy
}

// RecordsByDefault reports whether a request runs the default record: no
// layer of its plugins, those of the decision or, for a request that matched
// none, the default recipe's, has a router_replay plugin.
func (c *RouterConfig) RecordsByDefault(decision *Decision) bool {
	return pluginIndex(c.RequestPlugins(decision), DecisionPluginRouterReplay) < 0
}

// EffectiveRouterReplayConfig resolves the replay policy a request runs, from
// an already scoped decision (nil for a request that matched none): its
// router_replay plugin, layered as RequestPlugins says, over the capture
// defaults. Without one on any layer the request records its routing data
// only; with one, recording is off unless a layer enables it. A native
// decision takes no Chat plugins and records nothing. Request-time callers
// pass the decision because decision names are recipe-local and therefore
// cannot identify a decision globally.
func (c *RouterConfig) EffectiveRouterReplayConfig(decision *Decision) *RouterReplayPluginConfig {
	if decision != nil && decision.Algorithm.IsNative() {
		return nil
	}
	return RouterReplayPolicyOf(c.RequestPlugins(decision))
}

// UsesRouterReplay reports whether a reachable request records replay: a
// passthrough request, or one of a reachable recipe, with or without a
// decision.
func (c *RouterConfig) UsesRouterReplay() bool {
	if RouterReplayPolicyOf(c.GlobalPlugins) != nil {
		return true
	}
	for _, recipe := range c.ReachableRoutingRecipes() {
		if RouterReplayPolicyOf(recipe.Profile.DefaultPlugins) != nil {
			return true
		}
		for i := range recipe.Profile.Decisions {
			if c.EffectiveRouterReplayConfig(&recipe.Profile.Decisions[i]) != nil {
				return true
			}
		}
	}
	return false
}

// RouterReplayPolicyOf is the replay policy of a request's plugins, nil when
// none records: the default record without a router_replay plugin, else the
// plugin's.
func RouterReplayPolicyOf(plugins []DecisionPlugin) *RouterReplayPluginConfig {
	index := pluginIndex(plugins, DecisionPluginRouterReplay)
	if index < 0 {
		return defaultRouterReplayPolicy()
	}
	if plugins[index].Configuration == nil {
		return nil
	}
	plugin := plugins[index]
	base := DefaultRouterReplayPluginConfig()
	base.Enabled = false
	if err := UnmarshalPluginConfig(plugin.Configuration, &base); err != nil {
		logging.Errorf("Failed to unmarshal %s config: %v", DecisionPluginRouterReplay, err)
		return nil
	}
	if !base.Enabled {
		return nil
	}
	return &base
}

// KeepsSessionName reports whether records keep the name a run reads by: on
// unless a layer sets capture_session_name: false.
func (p *RouterReplayPluginConfig) KeepsSessionName() bool {
	return p != nil && (p.CaptureSessionName == nil || *p.CaptureSessionName)
}

// KeepsToolNames reports whether records keep a run's tool history, its tool
// names, call ids, result statuses and subagent kinds: on unless a layer sets
// capture_tool_names: false.
func (p *RouterReplayPluginConfig) KeepsToolNames() bool {
	return p != nil && (p.CaptureToolNames == nil || *p.CaptureToolNames)
}

// PromptCaptureMode is the policy's prompt capture mode: the prompt_capture
// set, else what a deprecated capture_personal_data meant, else none. A value
// loading refuses is none too, so that no unknown mode keeps text.
func (p *RouterReplayPluginConfig) PromptCaptureMode() string {
	if p == nil {
		return PromptCaptureNone
	}
	mode := p.PromptCapture
	if mode == "" && p.CapturePersonalData != nil {
		mode = personalDataPromptCapture(*p.CapturePersonalData)
	}
	if mode == PromptCaptureRaw || mode == PromptCaptureVerified {
		return mode
	}
	return PromptCaptureNone
}

// personalDataPromptCapture is the prompt capture mode a deprecated
// capture_personal_data value meant.
func personalDataPromptCapture(capture bool) string {
	if capture {
		return PromptCaptureRaw
	}
	return PromptCaptureVerified
}

// ValidatePromptCapture refuses a prompt_capture other than none, raw or
// verified, and a negative max_prompt_bytes or max_tool_trace_total_bytes.
func (p *RouterReplayPluginConfig) ValidatePromptCapture() error {
	switch p.PromptCapture {
	case "", PromptCaptureNone, PromptCaptureRaw, PromptCaptureVerified:
	default:
		return fmt.Errorf("prompt_capture must be none, raw or verified, not %q", p.PromptCapture)
	}
	if p.MaxPromptBytes != nil && *p.MaxPromptBytes < 0 {
		return fmt.Errorf("max_prompt_bytes cannot be negative; 0 keeps the whole prompt")
	}
	if p.MaxToolTraceTotalBytes != nil && *p.MaxToolTraceTotalBytes < 0 {
		return fmt.Errorf("max_tool_trace_total_bytes cannot be negative; 0 keeps every step")
	}
	return nil
}

// validateRouterReplayCostBaseline refuses a cost_baseline_model that names
// no model with rates, against which no record's savings could be priced.
// cost_baseline_model names a providers.models entry, so a document validated
// without any models in scope, such as the global block the Dashboard checks
// alone (ParseGlobalYAMLBytesWithoutEnvExpansion), defers the reference to the
// whole-config load that resolves it.
func validateRouterReplayCostBaseline(cfg *RouterConfig, path string, p *RouterReplayPluginConfig) error {
	model := strings.TrimSpace(p.CostBaselineModel)
	if model == "" || len(cfg.ModelConfig) == 0 {
		return nil
	}
	if _, priced := cfg.GetFullModelPricing(model); priced {
		return nil
	}
	if _, configured := cfg.resolveModelConfig(model); !configured {
		return fmt.Errorf("%s.cost_baseline_model: %q is not a configured model", path, model)
	}
	return fmt.Errorf("%s.cost_baseline_model: model %q has no pricing to compare savings with; set its providers.models[].pricing", path, model)
}

// ToolTraceByteLimit is how many bytes each tool text field a record keeps
// may hold (the tool definitions, and a trace step's text, arguments and
// output), 0 for no limit: max_tool_trace_bytes from the most specific layer
// that sets it, a negative value meaning no limit as before; else 64 KiB.
func (p *RouterReplayPluginConfig) ToolTraceByteLimit() int {
	if p == nil || p.MaxToolTraceBytes == nil {
		return defaultRouterReplayMaxToolTraceBytes
	}
	return max(*p.MaxToolTraceBytes, 0)
}

// RawToolTraceByteLimit is how many bytes a trace step's raw copies of its
// arguments and output may hold, 0 for no limit. A configured
// max_tool_trace_bytes keeps them whole, as before the default existed, for
// readers that replay a call byte for byte; where no layer sets it, they keep
// the default 64 KiB, since whole copies would leave the trace unbounded.
func (p *RouterReplayPluginConfig) RawToolTraceByteLimit() int {
	if p == nil || p.MaxToolTraceBytes == nil {
		return defaultRouterReplayMaxToolTraceBytes
	}
	return 0
}

// ToolTraceTotalByteLimit is how many bytes the steps of a record's trace may
// hold together, raw copies included, 0 for no limit: max_tool_trace_total_bytes
// from the most specific layer that sets it; where none does, 256 KiB while
// max_tool_trace_bytes is unset too, and no limit where a layer sets it, which
// kept every step before the budget existed.
func (p *RouterReplayPluginConfig) ToolTraceTotalByteLimit() int {
	switch {
	case p != nil && p.MaxToolTraceTotalBytes != nil:
		return *p.MaxToolTraceTotalBytes
	case p != nil && p.MaxToolTraceBytes != nil:
		return 0
	default:
		return defaultRouterReplayMaxToolTraceTotalBytes
	}
}

// PromptByteLimit is how many bytes of the prompt a record keeps under raw and
// verified, 0 for the whole prompt: max_prompt_bytes from the most specific
// layer that sets it; where none does, a max_tool_trace_bytes a layer sets
// above 0, since it bounded the prompt before max_prompt_bytes existed and no
// configuration may keep more of the prompt after an upgrade; else 64 KiB.
// The trace's own default never feeds it.
func (p *RouterReplayPluginConfig) PromptByteLimit() int {
	switch {
	case p == nil:
		return defaultRouterReplayMaxPromptBytes
	case p.MaxPromptBytes != nil:
		return *p.MaxPromptBytes
	case p.MaxToolTraceBytes != nil && *p.MaxToolTraceBytes > 0:
		return *p.MaxToolTraceBytes
	default:
		return defaultRouterReplayMaxPromptBytes
	}
}

// CapturesRawContent reports whether records keep request and response text
// as it came, without reading it for personal data.
func (p *RouterReplayPluginConfig) CapturesRawContent() bool {
	return p.PromptCaptureMode() == PromptCaptureRaw
}

// VerifiesPrompt reports whether records keep the prompt alone, once the
// recipe's pii rules find it clean.
func (p *RouterReplayPluginConfig) VerifiesPrompt() bool {
	return p.PromptCaptureMode() == PromptCaptureVerified
}

// CapturesRequestText reports whether a record may hold request text at all:
// the prompt, the body and the request's tool trace. prompt_capture: none
// holds none, whatever capture_request_body says.
func (p *RouterReplayPluginConfig) CapturesRequestText() bool {
	return p != nil && p.CaptureRequestBody && p.PromptCaptureMode() != PromptCaptureNone
}

// CapturesResponseText reports the same for the answer: the body, its tool
// trace, detector excerpts and provider replies.
func (p *RouterReplayPluginConfig) CapturesResponseText() bool {
	return p != nil && p.CaptureResponseBody && p.PromptCaptureMode() != PromptCaptureNone
}

// CapturesToolResults reports whether client tool-result text is stored.
// Tool results are raw client data, so only raw capture stores them;
// configuration loading refuses them with verified.
func (p *RouterReplayPluginConfig) CapturesToolResults() bool {
	return p != nil && p.CaptureToolResults && p.CapturesRawContent()
}

// ReplayNeedsPIIEvidence marks existing PII rules as consumers whenever an
// enabled global default or possible selected decision keeps prompts only
// once verified. none and raw read no prompt for personal data. No rules
// means no model dependency: verified capture omits the prompt
// conservatively at runtime.
func (c *RouterConfig) ReplayNeedsPIIEvidence() bool {
	if c == nil || len(c.PIIRules) == 0 {
		return false
	}
	return c.replayNeedsPIIEvidenceForDecisions(c.Decisions)
}

func (c *RouterConfig) replayNeedsPIIEvidenceForDecisions(decisions []Decision) bool {
	if c == nil || len(c.PIIRules) == 0 {
		return false
	}
	if c.EffectiveRouterReplayConfig(nil).VerifiesPrompt() {
		return true
	}
	for i := range decisions {
		if c.EffectiveRouterReplayConfig(&decisions[i]).VerifiesPrompt() {
			return true
		}
	}
	return false
}

// StoreBackendName is the store store_backend names, else the one a
// connection block implies, else memory.
func (c RouterReplayConfig) StoreBackendName() string {
	if backend := strings.ToLower(strings.TrimSpace(c.StoreBackend)); backend != "" {
		return backend
	}
	switch {
	case c.Postgres != nil:
		return "postgres"
	case c.Redis != nil:
		return "redis"
	case c.Milvus != nil:
		return "milvus"
	case c.Qdrant != nil:
		return "qdrant"
	}
	return "memory"
}

// RouterReplayStoreBackend is the store that keeps the configuration's Replay
// records. The file store holds routing data, run names and tool names only,
// so where a router_replay plugin of some layer a request can run captures a
// prompt, the records stay in memory instead.
func (c *RouterConfig) RouterReplayStoreBackend() string {
	backend := c.RouterReplay.StoreBackendName()
	if backend != "file" {
		return backend
	}
	keepsText := false
	c.VisitEveryPlugins(func(plugins []DecisionPlugin) {
		keepsText = keepsText || RouterReplayPolicyOf(plugins).PromptCaptureMode() != PromptCaptureNone
	})
	if keepsText {
		return "memory"
	}
	return backend
}

// RouterReplayPreDecisionPolicy sizes the store for requests without a
// decision. A recipe's defaults layer its own plugins over the global ones,
// so a recipe can record before a decision when the global plugins do not.
// Each request still captures under its own recipe's policy.
func (c *RouterConfig) RouterReplayPreDecisionPolicy() *RouterReplayPluginConfig {
	policy := c.EffectiveRouterReplayConfig(nil)
	for i := 0; policy == nil && i < len(c.Recipes); i++ {
		policy = RouterReplayPolicyOf(c.Recipes[i].Profile.DefaultPlugins)
	}
	return policy
}

// RouterReplayMemoryStore is one store a Router keeps Replay records in while
// they stay in memory: its recorder's name, the policy that sizes it, and the
// routing decision keys whose records it keeps.
type RouterReplayMemoryStore struct {
	Name      string
	Global    bool
	Policy    *RouterReplayPluginConfig
	Decisions []string
}

// RouterReplayMemoryStores lists those stores in the order the Router opens
// them: the global one for requests before a decision, when some layer
// records then, and one per decision with its own policy. The decisions on
// the default record share the global store when it records by default, else
// the first of them names the store they share.
func (c *RouterConfig) RouterReplayMemoryStores() []RouterReplayMemoryStore {
	var stores []RouterReplayMemoryStore
	shared := -1
	if policy := c.RouterReplayPreDecisionPolicy(); policy != nil {
		stores = append(stores, RouterReplayMemoryStore{Name: "global", Global: true, Policy: policy})
		if c.RecordsByDefault(nil) {
			shared = 0
		}
	}
	for _, ref := range c.RoutingDecisionRefs() {
		policy := c.EffectiveRouterReplayConfig(ref.Decision)
		if policy == nil {
			continue
		}
		key := RoutingDecisionKey(ref.Recipe, ref.Decision.Name)
		byDefault := c.RecordsByDefault(ref.Decision)
		if byDefault && shared >= 0 {
			stores[shared].Decisions = append(stores[shared].Decisions, key)
			continue
		}
		stores = append(stores, RouterReplayMemoryStore{Name: key, Policy: policy, Decisions: []string{key}})
		if byDefault {
			shared = len(stores) - 1
		}
	}
	return stores
}
