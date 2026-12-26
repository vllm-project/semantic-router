package config

import (
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

const (
	// RouterLearningScopeConversation protects one agent conversation while
	// allowing later conversations in the same session to be re-evaluated.
	RouterLearningScopeConversation = "conversation"
	// RouterLearningScopeSession protects the whole declared agent session.
	RouterLearningScopeSession = "session"

	// DecisionAdaptationModeApply lets learning affect the final selected model.
	DecisionAdaptationModeApply = "apply"
	// DecisionAdaptationModeObserve computes diagnostics but leaves selection unchanged.
	DecisionAdaptationModeObserve = "observe"
	// DecisionAdaptationModeBypass disables learning for a hard policy route.
	DecisionAdaptationModeBypass = "bypass"

	// RouterLearningCandidateSetDecision lets adaptation search within the matched decision.
	RouterLearningCandidateSetDecision = "decision"
	// RouterLearningCandidateSetTier lets adaptation search the matched decision tier.
	RouterLearningCandidateSetTier = "tier"
	// RouterLearningCandidateSetGlobal lets adaptation search the deployed model inventory.
	RouterLearningCandidateSetGlobal = "global"

	// RouterLearningStrategyRoutingSampling is the default online model-choice algorithm.
	RouterLearningStrategyRoutingSampling = "routing_sampling"
	// RouterLearningStrategySuccessConstrained is the calibrated success/cost strategy.
	// See issue #8428 (success-constrained selection and RSI control plane).
	RouterLearningStrategySuccessConstrained = "success_constrained"
)

const (
	routerLearningDefaultConversationHeader = headers.XConversationID

	defaultProtectionReleaseMinUserTurnsBetween = 2
)

// RouterLearningConfig is the public cross-request routing intelligence
// surface. Adaptation proposes model-choice improvements; protection controls
// exploration and model switches for agent continuity.
type RouterLearningConfig struct {
	Enabled    bool                           `yaml:"enabled,omitempty"`
	Adaptation RouterLearningAdaptationConfig `yaml:"adaptation,omitempty"`
	Protection RouterLearningProtectionConfig `yaml:"protection,omitempty"`
	StateStore RouterLearningStateStoreConfig `yaml:"state_store,omitempty"`
}

// RouterLearningStateStoreConfig configures optional shared protection state.
type RouterLearningStateStoreConfig struct {
	Backend    string                              `yaml:"backend,omitempty"`
	TTLSeconds int                                 `yaml:"ttl_seconds,omitempty"`
	TimeoutMS  int                                 `yaml:"timeout_ms,omitempty"`
	Redis      RouterLearningRedisStateStoreConfig `yaml:"redis,omitempty"`
	// ExperienceShare enables best-effort cross-replica experience snapshot
	// sync via the same Redis backend used for protection (issue #8428 P3).
	// Request path never blocks on durable experience reads.
	ExperienceShare bool `yaml:"experience_share,omitempty"`
}

// RouterLearningRedisStateStoreConfig configures Redis connectivity.
type RouterLearningRedisStateStoreConfig struct {
	Address   string `yaml:"address,omitempty"`
	Password  string `yaml:"password,omitempty"`
	Database  int    `yaml:"database,omitempty"`
	KeyPrefix string `yaml:"key_prefix,omitempty"`
}

// RouterLearningAdaptationConfig configures online model-choice learning.
type RouterLearningAdaptationConfig struct {
	Enabled      *bool  `yaml:"enabled,omitempty"`
	CandidateSet string `yaml:"candidate_set,omitempty"`
	Strategy     string `yaml:"strategy,omitempty"`
}

// RouterLearningProtectionConfig configures online stability protection.
type RouterLearningProtectionConfig struct {
	Enabled  *bool                                 `yaml:"enabled,omitempty"`
	Scope    string                                `yaml:"scope,omitempty"`
	Identity RouterLearningIdentityConfig          `yaml:"identity,omitempty"`
	Tuning   RouterLearningProtectionTuning        `yaml:"tuning,omitempty"`
	Release  RouterLearningProtectionReleaseConfig `yaml:"release,omitempty"`
	// HoldDecisionOnToolTurns makes a request that continues an active tool
	// loop reuse the decision and model its protection key holds from the
	// user instruction the loop serves, without evaluating routing signals;
	// the recipe's tool-result guards still check the request's new tool
	// results. The next user instruction is evaluated as usual.
	HoldDecisionOnToolTurns bool `yaml:"hold_decision_on_tool_turns,omitempty"`
	// SessionPolicy keeps a routing memory of each agent session.
	SessionPolicy *SessionPolicyConfig `yaml:"session_policy,omitempty"`
}

// RouterLearningProtectionReleaseConfig lets a client ask, on one request, for
// a fresh decision on its protection key without changing session identity.
type RouterLearningProtectionReleaseConfig struct {
	Enabled             *bool   `yaml:"enabled,omitempty"`
	Header              *string `yaml:"header,omitempty"`
	MinUserTurnsBetween *int    `yaml:"min_user_turns_between,omitempty"`
}

// RouterLearningIdentityConfig declares where protection reads stable client
// identity. The runtime uses the session and conversation keys, and the agent
// key when one is configured.
type RouterLearningIdentityConfig struct {
	Headers RouterLearningIdentityHeadersConfig `yaml:"headers,omitempty"`
	// Body decides whether protection reads the session, thread and turn ids
	// a request carries in its body (Codex's client_metadata) and in Codex's
	// x-codex-turn-metadata header: trust, the default, or ignore. With
	// ignore, a Codex session needs its session-id and thread-id headers.
	Body string `yaml:"body,omitempty"`
	// Synthesize keys a request that names no session on its conversation:
	// conversation_start, the keyed fingerprint of how the conversation
	// starts, or a Responses chain's root. The key is marked synthesized,
	// and two conversations that start alike under one user share it. With
	// none, the default, such a request keeps no protection key.
	Synthesize string `yaml:"synthesize,omitempty" jsonschema:"enum=none,enum=conversation_start"`
}

// The values identity.body accepts.
const (
	RouterLearningIdentityBodyTrust  = "trust"
	RouterLearningIdentityBodyIgnore = "ignore"
)

// The values identity.synthesize accepts: none keeps no key for a
// session-less request, and conversation_start keys it on its conversation.
const (
	RouterLearningIdentitySynthesizeNone              = "none"
	RouterLearningIdentitySynthesizeConversationStart = "conversation_start"
)

// IgnoresBody reports whether protection reads no ids from request bodies.
func (c RouterLearningIdentityConfig) IgnoresBody() bool {
	return c.Body == RouterLearningIdentityBodyIgnore
}

// EntrypointProtection overrides protection settings for the requests to one
// entrypoint.
type EntrypointProtection struct {
	// Identity, when set, replaces the global identity headers as a whole. An
	// empty identity names no headers, so protection reads the headers the
	// supported harnesses send. Body and synthesize stay global.
	Identity *EntrypointIdentityConfig `yaml:"identity,omitempty"`
}

// EntrypointIdentityConfig names the headers protection reads an
// entrypoint's identity from.
type EntrypointIdentityConfig struct {
	Headers RouterLearningIdentityHeadersConfig `yaml:"headers,omitempty"`
}

// Clone copies an optional override, keeping an empty identity apart from an
// unset one.
func (p *EntrypointProtection) Clone() *EntrypointProtection {
	if p == nil {
		return nil
	}
	clone := EntrypointProtection{}
	if p.Identity != nil {
		identity := EntrypointIdentityConfig{Headers: RouterLearningIdentityHeadersConfig{
			Session:      cloneOptionalString(p.Identity.Headers.Session),
			Conversation: cloneOptionalString(p.Identity.Headers.Conversation),
			Agent:        cloneOptionalString(p.Identity.Headers.Agent),
		}}
		clone.Identity = &identity
	}
	return &clone
}

func cloneOptionalString(value *string) *string {
	if value == nil {
		return nil
	}
	clone := *value
	return &clone
}

// RouterLearningIdentityHeadersConfig is intentionally typed. The public
// protection identity shape supports only the headers used by the protection
// runtime; future identity needs should add typed fields instead of accepting
// arbitrary header keys.
type RouterLearningIdentityHeadersConfig struct {
	// Session names the header protection reads the session id from. Unset,
	// protection keys on the session id the request pins: x-vsr-session-id,
	// or a header global.router.headers.session_id_headers accepts, and
	// without one on the session a supported harness sends.
	Session      *string `yaml:"session,omitempty"`
	Conversation *string `yaml:"conversation,omitempty"`
	// Agent names an optional header that identifies one agent inside a
	// session, such as a delegated subagent. Requests that carry it are held
	// per agent; requests without it keep the session or conversation key.
	// Unset, protection reads the agent a supported harness sends.
	Agent *string `yaml:"agent,omitempty"`
}

// defaultIdentityHeaders are the headers supported agent harnesses send their
// ids in, read in order when identity.headers names none. Codex sends
// session-id and thread-id on every request, and Claude Code sends its
// subagents' id; its session header is a session_id_headers default.
var defaultIdentityHeaders = map[string][]string{
	"session": {headers.CodexSessionID},
	"agent":   {headers.XClaudeCodeAgentID, headers.CodexThreadID},
}

// RouterLearningProtectionTuning exposes the stable protection knobs.
type RouterLearningProtectionTuning struct {
	IdleTimeoutSeconds   *int     `yaml:"idle_timeout_seconds,omitempty"`
	MinTurnsBeforeSwitch *int     `yaml:"min_turns_before_switch,omitempty"`
	SwitchMargin         *float64 `yaml:"switch_margin,omitempty"`
	StabilityWeight      *float64 `yaml:"stability_weight,omitempty"`

	ProgressGate   *ProgressGateTuning   `yaml:"progress_gate,omitempty"`
	CacheEconomics *CacheEconomicsTuning `yaml:"cache_economics,omitempty"`
}

// CacheEconomicsTuning prices a switch protection would make against the
// prompt cache the session's last receipt left warm on its current model.
// Omitting the section keeps it on with the defaults.
type CacheEconomicsTuning struct {
	Enabled *bool `yaml:"enabled,omitempty"`
	// CacheTTLSeconds is how long a cache entry lives after its last use. A
	// receipt that wrote 1-hour entries extends it to 3600.
	CacheTTLSeconds *int `yaml:"cache_ttl_seconds,omitempty" jsonschema:"minimum=1,maximum=86400"`
	// DefaultRemainingTurns is the turns a switch has to repay its rewrite in
	// when no remaining-turn prior applies.
	DefaultRemainingTurns *int `yaml:"default_remaining_turns,omitempty" jsonschema:"minimum=1"`
}

// CacheEconomicsConfig is the resolved policy shared by validation and execution.
type CacheEconomicsConfig struct {
	Enabled               bool
	CacheTTLSeconds       int
	DefaultRemainingTurns int
}

func (tuning *CacheEconomicsTuning) EffectiveConfig() CacheEconomicsConfig {
	cfg := CacheEconomicsConfig{Enabled: true, CacheTTLSeconds: 300, DefaultRemainingTurns: 3}
	if tuning == nil {
		return cfg
	}
	if tuning.Enabled != nil {
		cfg.Enabled = *tuning.Enabled
	}
	if tuning.CacheTTLSeconds != nil {
		cfg.CacheTTLSeconds = *tuning.CacheTTLSeconds
	}
	if tuning.DefaultRemainingTurns != nil {
		cfg.DefaultRemainingTurns = *tuning.DefaultRemainingTurns
	}
	return cfg
}

// ProgressGateTuning gates session model switches on recent-window progress
// evidence. Omitting the section leaves existing session behaviour unchanged.
type ProgressGateTuning struct {
	Enabled       *bool  `yaml:"enabled,omitempty"`
	Mode          string `yaml:"mode,omitempty" jsonschema:"enum=observe,enum=enforce"`
	CalibrationID string `yaml:"calibration_id,omitempty"`

	WindowSize                *int     `yaml:"window_size,omitempty" jsonschema:"minimum=1,maximum=256"`
	WindowTTLSeconds          *int     `yaml:"window_ttl_seconds,omitempty" jsonschema:"minimum=1,maximum=86400"`
	MinWindowOutcomes         *int     `yaml:"min_window_outcomes,omitempty" jsonschema:"minimum=0"`
	MinConsecutiveRegressions *int     `yaml:"min_consecutive_regressions,omitempty" jsonschema:"minimum=0"`
	MinConsecutiveRecoveries  *int     `yaml:"min_consecutive_recoveries,omitempty" jsonschema:"minimum=0"`
	CooldownSeconds           *float64 `yaml:"cooldown_seconds,omitempty" jsonschema:"minimum=0"`
	MaxSwitchesPerWindow      *int     `yaml:"max_switches_per_window,omitempty" jsonschema:"minimum=0,maximum=256"`
}

// ProgressGateConfig is the resolved policy shared by validation and execution.
type ProgressGateConfig struct {
	Enabled                   bool
	Mode                      string
	CalibrationID             string
	WindowSize                int
	WindowTTLSeconds          int
	MinWindowOutcomes         int
	MinConsecutiveRegressions int
	MinConsecutiveRecoveries  int
	CooldownSeconds           float64
	MaxSwitchesPerWindow      int
}

func (tuning *ProgressGateTuning) EffectiveConfig() ProgressGateConfig {
	cfg := ProgressGateConfig{
		Mode: "observe", WindowSize: 8, WindowTTLSeconds: 900,
		MinWindowOutcomes: 3, MinConsecutiveRegressions: 2,
		MinConsecutiveRecoveries: 2, CooldownSeconds: 120, MaxSwitchesPerWindow: 2,
	}
	if tuning == nil {
		return cfg
	}
	if tuning.Enabled != nil {
		cfg.Enabled = *tuning.Enabled
	}
	if mode := strings.TrimSpace(tuning.Mode); mode != "" {
		cfg.Mode = mode
	}
	cfg.CalibrationID = strings.TrimSpace(tuning.CalibrationID)
	for _, field := range []struct {
		from *int
		to   *int
	}{
		{tuning.WindowSize, &cfg.WindowSize},
		{tuning.WindowTTLSeconds, &cfg.WindowTTLSeconds},
		{tuning.MinWindowOutcomes, &cfg.MinWindowOutcomes},
		{tuning.MinConsecutiveRegressions, &cfg.MinConsecutiveRegressions},
		{tuning.MinConsecutiveRecoveries, &cfg.MinConsecutiveRecoveries},
		{tuning.MaxSwitchesPerWindow, &cfg.MaxSwitchesPerWindow},
	} {
		if field.from != nil {
			*field.to = *field.from
		}
	}
	if tuning.CooldownSeconds != nil {
		cfg.CooldownSeconds = *tuning.CooldownSeconds
	}
	return cfg
}

// DecisionAdaptationsConfig lets one matched decision control globally enabled
// learning. The name stays plural because it controls multiple learning
// components at the decision boundary.
type DecisionAdaptationsConfig struct {
	Mode       string                            `yaml:"mode,omitempty"`
	Adaptation *DecisionLearningAdaptationConfig `yaml:"adaptation,omitempty"`
	Protection *DecisionLearningProtectionConfig `yaml:"protection,omitempty"`
}

// DecisionLearningAdaptationConfig controls decision-local model-choice
// learning. Empty mode and candidate_set inherit the global learning defaults.
type DecisionLearningAdaptationConfig struct {
	Mode         string `yaml:"mode,omitempty"`
	CandidateSet string `yaml:"candidate_set,omitempty"`
}

// DecisionLearningProtectionConfig controls decision-local stability
// protection. Empty mode inherits apply.
type DecisionLearningProtectionConfig struct {
	Mode            string   `yaml:"mode,omitempty"`
	StabilityWeight *float64 `yaml:"stability_weight,omitempty"`
	SwitchMargin    *float64 `yaml:"switch_margin,omitempty"`
}

func (cfg RouterLearningAdaptationConfig) EffectiveCandidateSet() string {
	if cfg.CandidateSet == "" {
		return RouterLearningCandidateSetDecision
	}
	return cfg.CandidateSet
}

func (cfg RouterLearningAdaptationConfig) EffectiveEnabled() bool {
	return cfg.Enabled == nil || *cfg.Enabled
}

func (cfg RouterLearningAdaptationConfig) EffectiveStrategy() string {
	if cfg.Strategy == "" {
		return RouterLearningStrategyRoutingSampling
	}
	return cfg.Strategy
}

func (cfg RouterLearningProtectionConfig) EffectiveEnabled() bool {
	return cfg.Enabled == nil || *cfg.Enabled
}

func (cfg RouterLearningProtectionConfig) EffectiveScope() string {
	if cfg.Scope == "" {
		return RouterLearningScopeConversation
	}
	return cfg.Scope
}

func (cfg RouterLearningProtectionReleaseConfig) EffectiveEnabled() bool {
	return cfg.Enabled == nil || *cfg.Enabled
}

func (cfg RouterLearningProtectionReleaseConfig) EffectiveHeader() string {
	if cfg.Header != nil {
		if value := strings.ToLower(strings.TrimSpace(*cfg.Header)); value != "" {
			return value
		}
	}
	return headers.VSRProtectionRelease
}

func (cfg RouterLearningProtectionReleaseConfig) EffectiveMinUserTurnsBetween() int {
	if cfg.MinUserTurnsBetween != nil {
		return *cfg.MinUserTurnsBetween
	}
	return defaultProtectionReleaseMinUserTurnsBetween
}

func (cfg RouterLearningProtectionConfig) HeaderName(key string) string {
	switch key {
	case "session":
		if cfg.Identity.Headers.Session != nil {
			if value := strings.TrimSpace(*cfg.Identity.Headers.Session); value != "" {
				return value
			}
		}
		return ""
	case "conversation":
		if cfg.Identity.Headers.Conversation != nil {
			if value := strings.TrimSpace(*cfg.Identity.Headers.Conversation); value != "" {
				return value
			}
		}
		return routerLearningDefaultConversationHeader
	case "agent":
		if cfg.Identity.Headers.Agent != nil {
			return strings.TrimSpace(*cfg.Identity.Headers.Agent)
		}
		return ""
	default:
		return ""
	}
}

// IdentityHeaderNames are the headers protection reads key's id from, in
// order: the one identity.headers names, else the defaults supported
// harnesses send. An unset session is read first from the session the
// request pins.
func (cfg RouterLearningProtectionConfig) IdentityHeaderNames(key string) []string {
	if header := cfg.HeaderName(key); header != "" {
		return []string{header}
	}
	return defaultIdentityHeaders[key]
}

func (cfg DecisionAdaptationsConfig) EffectiveMode() string {
	if cfg.Mode == "" {
		return DecisionAdaptationModeApply
	}
	return cfg.Mode
}

func (cfg DecisionAdaptationsConfig) AdaptationMode() string {
	decisionMode := cfg.EffectiveMode()
	if decisionMode == DecisionAdaptationModeBypass {
		return decisionMode
	}
	if cfg.Adaptation == nil || cfg.Adaptation.Mode == "" {
		return decisionMode
	}
	if decisionMode == DecisionAdaptationModeObserve && cfg.Adaptation.Mode == DecisionAdaptationModeApply {
		return DecisionAdaptationModeObserve
	}
	return cfg.Adaptation.Mode
}

func (cfg DecisionAdaptationsConfig) AdaptationCandidateSet(globalCandidateSet string) string {
	if cfg.Adaptation != nil && cfg.Adaptation.CandidateSet != "" {
		return cfg.Adaptation.CandidateSet
	}
	if globalCandidateSet == "" {
		return RouterLearningCandidateSetDecision
	}
	return globalCandidateSet
}

func (cfg DecisionAdaptationsConfig) ProtectionMode() string {
	decisionMode := cfg.EffectiveMode()
	if decisionMode == DecisionAdaptationModeBypass {
		return decisionMode
	}
	if cfg.Protection == nil || cfg.Protection.Mode == "" {
		return decisionMode
	}
	if decisionMode == DecisionAdaptationModeObserve && cfg.Protection.Mode == DecisionAdaptationModeApply {
		return DecisionAdaptationModeObserve
	}
	return cfg.Protection.Mode
}

func (cfg DecisionAdaptationsConfig) ApplyProtectionTuning(
	tuning RouterLearningProtectionTuning,
) RouterLearningProtectionTuning {
	if cfg.Protection == nil {
		return tuning
	}
	if cfg.Protection.StabilityWeight != nil {
		tuning.StabilityWeight = cfg.Protection.StabilityWeight
	}
	if cfg.Protection.SwitchMargin != nil {
		tuning.SwitchMargin = cfg.Protection.SwitchMargin
	}
	return tuning
}
