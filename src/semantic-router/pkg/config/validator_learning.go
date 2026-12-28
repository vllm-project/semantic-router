package config

import (
	"fmt"
	"slices"
	"strings"

	"golang.org/x/net/http/httpguts"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

func validateGlobalRouterLearningConfig(cfg *RouterConfig) error {
	if cfg == nil {
		return nil
	}
	if err := validateRouterLearningAdaptationConfig(cfg.RouterLearning.Adaptation); err != nil {
		return err
	}
	if err := validateRouterLearningProtectionConfig(
		cfg.RouterLearning.Protection, cfg.Headers.SessionIDHeaderNames(), cfg.Authz.Identity.HeaderNames(),
	); err != nil {
		return err
	}
	if err := validateSessionPolicyConfig(cfg); err != nil {
		return err
	}
	return validateRouterLearningStateStoreConfig(cfg.RouterLearning.StateStore, cfg.SharedRedis.Configured())
}

// validateRouterLearningStateStoreConfig checks the state store; with shared,
// a redis store without an address uses global.stores.redis.
func validateRouterLearningStateStoreConfig(cfg RouterLearningStateStoreConfig, shared bool) error {
	switch strings.TrimSpace(cfg.Backend) {
	case "", "local":
	case "redis":
		if strings.TrimSpace(cfg.Redis.Address) == "" && !shared {
			return fmt.Errorf("global.router.learning.state_store.redis.address, or global.stores.redis, is required for redis backend")
		}
	default:
		return fmt.Errorf(
			"global.router.learning.state_store.backend must be %q or %q",
			"local",
			"redis",
		)
	}
	if cfg.TTLSeconds < 0 {
		return fmt.Errorf("global.router.learning.state_store.ttl_seconds cannot be negative")
	}
	if cfg.TimeoutMS < 0 {
		return fmt.Errorf("global.router.learning.state_store.timeout_ms cannot be negative")
	}
	return nil
}

func validateDecisionRouterLearningConfig(cfg *RouterConfig) error {
	if cfg == nil {
		return nil
	}
	for _, ref := range cfg.RoutingDecisionRefs() {
		if ref.Decision == nil {
			continue
		}
		if ref.Decision.Tier < 0 {
			return fmt.Errorf(
				"recipe %q decision %q: tier cannot be negative",
				ref.Recipe,
				ref.Decision.Name,
			)
		}
		if err := validateDecisionAdaptationsConfig(
			ref.Decision.Name,
			ref.Decision.Adaptations,
		); err != nil {
			return err
		}
	}
	return nil
}

func validateRouterLearningAdaptationConfig(cfg RouterLearningAdaptationConfig) error {
	if err := validateLearningCandidateSet(
		"global.router.learning.adaptation.candidate_set",
		cfg.CandidateSet,
	); err != nil {
		return err
	}
	switch strings.TrimSpace(cfg.Strategy) {
	case "", RouterLearningStrategyRoutingSampling, RouterLearningStrategySuccessConstrained:
	default:
		return fmt.Errorf(
			"global.router.learning.adaptation.strategy must be %q or %q, got %q",
			RouterLearningStrategyRoutingSampling,
			RouterLearningStrategySuccessConstrained,
			cfg.Strategy,
		)
	}
	return nil
}

func validateRouterLearningProtectionConfig(cfg RouterLearningProtectionConfig, sessionHeaders, authzIdentityHeaders []string) error {
	if err := validateProtectionScope(
		"global.router.learning.protection.scope",
		cfg.Scope,
	); err != nil {
		return err
	}

	if cfg.Identity.Headers.Session != nil && strings.TrimSpace(*cfg.Identity.Headers.Session) == "" {
		return fmt.Errorf("global.router.learning.protection.identity.headers.session cannot be empty")
	}
	if cfg.Identity.Headers.Conversation != nil && strings.TrimSpace(*cfg.Identity.Headers.Conversation) == "" {
		return fmt.Errorf("global.router.learning.protection.identity.headers.conversation cannot be empty")
	}
	if cfg.Identity.Headers.Agent != nil && strings.TrimSpace(*cfg.Identity.Headers.Agent) == "" {
		return fmt.Errorf("global.router.learning.protection.identity.headers.agent cannot be empty")
	}
	switch cfg.Identity.Body {
	case "", RouterLearningIdentityBodyTrust, RouterLearningIdentityBodyIgnore:
	default:
		return fmt.Errorf("global.router.learning.protection.identity.body must be %q or %q, got %q",
			RouterLearningIdentityBodyTrust, RouterLearningIdentityBodyIgnore, cfg.Identity.Body)
	}
	switch cfg.Identity.Synthesize {
	case "", RouterLearningIdentitySynthesizeNone, RouterLearningIdentitySynthesizeConversationStart:
	default:
		return fmt.Errorf("global.router.learning.protection.identity.synthesize must be %q or %q, got %q",
			RouterLearningIdentitySynthesizeNone, RouterLearningIdentitySynthesizeConversationStart, cfg.Identity.Synthesize)
	}
	if err := validateProtectionRelease(cfg, sessionHeaders, authzIdentityHeaders); err != nil {
		return err
	}

	return validateProtectionTuning(
		"global.router.learning.protection.tuning",
		cfg.Tuning,
	)
}

func validateProtectionScope(field string, scope string) error {
	switch strings.TrimSpace(scope) {
	case "", RouterLearningScopeConversation, RouterLearningScopeSession:
		return nil
	default:
		return fmt.Errorf("%s must be %q or %q, got %q",
			field,
			RouterLearningScopeConversation,
			RouterLearningScopeSession,
			scope,
		)
	}
}

func validateProtectionTuning(prefix string, tuning RouterLearningProtectionTuning) error {
	if err := validateOptionalNonNegativeIntFields([]optionalNonNegativeIntField{
		{prefix + ".idle_timeout_seconds", tuning.IdleTimeoutSeconds},
		{prefix + ".min_turns_before_switch", tuning.MinTurnsBeforeSwitch},
	}); err != nil {
		return err
	}
	if err := validateOptionalNonNegativeFloatFields([]optionalNonNegativeFloatField{
		{prefix + ".switch_margin", tuning.SwitchMargin},
		{prefix + ".stability_weight", tuning.StabilityWeight},
	}); err != nil {
		return err
	}
	if err := validateCacheEconomicsTuning(prefix+".cache_economics", tuning.CacheEconomics); err != nil {
		return err
	}
	return validateProgressGateTuning(prefix+".progress_gate", tuning.ProgressGate)
}

func validateCacheEconomicsTuning(prefix string, tuning *CacheEconomicsTuning) error {
	cfg := tuning.EffectiveConfig()
	if cfg.CacheTTLSeconds < 1 || cfg.CacheTTLSeconds > 86400 {
		return fmt.Errorf("%s.cache_ttl_seconds must be between 1 and 86400", prefix)
	}
	if cfg.DefaultRemainingTurns < 1 {
		return fmt.Errorf("%s.default_remaining_turns must be at least 1", prefix)
	}
	return nil
}

// validateProgressGateTuning checks the switch-gate knobs, including the two
// relationships the gate depends on: the escalation threshold must not be
// easier than the downgrade threshold (that ordering is what produces
// hysteresis), and the window cannot require more evidence than it can hold.
func validateProgressGateTuning(prefix string, cfg *ProgressGateTuning) error {
	if cfg == nil {
		return nil
	}
	switch strings.TrimSpace(cfg.Mode) {
	case "", "observe", "enforce":
	default:
		return fmt.Errorf("%s.mode must be observe or enforce, got %q", prefix, cfg.Mode)
	}
	if err := validateOptionalNonNegativeIntFields([]optionalNonNegativeIntField{
		{prefix + ".window_size", cfg.WindowSize},
		{prefix + ".window_ttl_seconds", cfg.WindowTTLSeconds},
		{prefix + ".min_window_outcomes", cfg.MinWindowOutcomes},
		{prefix + ".min_consecutive_regressions", cfg.MinConsecutiveRegressions},
		{prefix + ".min_consecutive_recoveries", cfg.MinConsecutiveRecoveries},
		{prefix + ".max_switches_per_window", cfg.MaxSwitchesPerWindow},
	}); err != nil {
		return err
	}
	if err := validateOptionalNonNegativeFloatFields([]optionalNonNegativeFloatField{
		{prefix + ".cooldown_seconds", cfg.CooldownSeconds},
	}); err != nil {
		return err
	}
	effective := cfg.EffectiveConfig()
	if effective.WindowSize < 1 || effective.WindowSize > 256 {
		return fmt.Errorf("%s.window_size must be between 1 and 256", prefix)
	}
	if effective.WindowTTLSeconds < 1 || effective.WindowTTLSeconds > 86400 {
		return fmt.Errorf("%s.window_ttl_seconds must be between 1 and 86400", prefix)
	}
	if effective.MaxSwitchesPerWindow > 256 {
		return fmt.Errorf("%s.max_switches_per_window must not exceed 256", prefix)
	}
	if effective.MinWindowOutcomes > effective.WindowSize ||
		effective.MinConsecutiveRegressions > effective.WindowSize || effective.MinConsecutiveRecoveries > effective.WindowSize {
		return fmt.Errorf("%s evidence thresholds must not exceed window_size", prefix)
	}
	if effective.MinConsecutiveRegressions < effective.MinConsecutiveRecoveries {
		return fmt.Errorf("%s.min_consecutive_regressions must be at least min_consecutive_recoveries", prefix)
	}
	if effective.CalibrationID != "" {
		name, version, ok := strings.Cut(effective.CalibrationID, "@")
		if !ok || name == "" || version == "" || strings.ContainsAny(effective.CalibrationID, " \t\n\r") {
			return fmt.Errorf("%s.calibration_id must identify an external profile as name@version", prefix)
		}
	}
	if effective.Enabled && effective.Mode == "enforce" && effective.CalibrationID == "" {
		return fmt.Errorf("%s.calibration_id is required in enforce mode", prefix)
	}
	return nil
}

func validateDecisionAdaptationsConfig(decisionName string, cfg DecisionAdaptationsConfig) error {
	if err := validateDecisionAdaptationMode(decisionName, "adaptations", cfg.Mode); err != nil {
		return err
	}
	decisionMode := cfg.EffectiveMode()
	if cfg.Adaptation != nil {
		if err := validateDecisionAdaptationMode(decisionName, "adaptations.adaptation", cfg.Adaptation.Mode); err != nil {
			return err
		}
		if err := validateDecisionComponentModeBoundary(
			decisionName,
			"adaptations.adaptation",
			decisionMode,
			cfg.Adaptation.Mode,
		); err != nil {
			return err
		}
		if err := validateLearningCandidateSet(
			fmt.Sprintf("decision '%s': adaptations.adaptation.candidate_set", decisionName),
			cfg.Adaptation.CandidateSet,
		); err != nil {
			return err
		}
	}
	if cfg.Protection != nil {
		if err := validateDecisionAdaptationMode(decisionName, "adaptations.protection", cfg.Protection.Mode); err != nil {
			return err
		}
		if err := validateDecisionComponentModeBoundary(
			decisionName,
			"adaptations.protection",
			decisionMode,
			cfg.Protection.Mode,
		); err != nil {
			return err
		}
		if err := validateOptionalNonNegativeFloatFields([]optionalNonNegativeFloatField{
			{fmt.Sprintf("decision '%s': adaptations.protection.stability_weight", decisionName), cfg.Protection.StabilityWeight},
			{fmt.Sprintf("decision '%s': adaptations.protection.switch_margin", decisionName), cfg.Protection.SwitchMargin},
		}); err != nil {
			return err
		}
	}
	return nil
}

func validateDecisionComponentModeBoundary(
	decisionName string,
	field string,
	decisionMode string,
	componentMode string,
) error {
	componentMode = strings.TrimSpace(componentMode)
	if componentMode == "" {
		return nil
	}
	switch decisionMode {
	case DecisionAdaptationModeBypass:
		if componentMode != DecisionAdaptationModeBypass {
			return fmt.Errorf(
				"decision '%s': %s.mode cannot be %q when adaptations.mode is %q",
				decisionName,
				field,
				componentMode,
				DecisionAdaptationModeBypass,
			)
		}
	case DecisionAdaptationModeObserve:
		if componentMode == DecisionAdaptationModeApply {
			return fmt.Errorf(
				"decision '%s': %s.mode cannot be %q when adaptations.mode is %q",
				decisionName,
				field,
				DecisionAdaptationModeApply,
				DecisionAdaptationModeObserve,
			)
		}
	}
	return nil
}

func validateLearningCandidateSet(field string, candidateSet string) error {
	switch strings.TrimSpace(candidateSet) {
	case "", RouterLearningCandidateSetDecision, RouterLearningCandidateSetTier, RouterLearningCandidateSetGlobal:
		return nil
	default:
		return fmt.Errorf(
			"%s must be %q, %q, or %q, got %q",
			field,
			RouterLearningCandidateSetDecision,
			RouterLearningCandidateSetTier,
			RouterLearningCandidateSetGlobal,
			candidateSet,
		)
	}
}

func validateDecisionAdaptationMode(decisionName string, field string, mode string) error {
	switch strings.TrimSpace(mode) {
	case "", DecisionAdaptationModeApply, DecisionAdaptationModeObserve, DecisionAdaptationModeBypass:
		return nil
	default:
		return fmt.Errorf("decision '%s': %s.mode must be %q, %q, or %q, got %q",
			decisionName,
			field,
			DecisionAdaptationModeApply,
			DecisionAdaptationModeObserve,
			DecisionAdaptationModeBypass,
			mode,
		)
	}
}

func isLookupTableConfigConfigured(cfg LookupTableConfig) bool {
	return cfg.Enabled ||
		cfg.StoragePath != "" ||
		cfg.AutoSaveInterval != "" ||
		cfg.PopulateFromReplay ||
		cfg.PopulateInterval != "" ||
		len(cfg.QualityGaps) > 0 ||
		len(cfg.HandoffPenalties) > 0 ||
		len(cfg.RemainingTurnPriors) > 0
}

// validateProtectionRelease checks the release header against the headers
// protection reads identity from, and against authzIdentityHeaders, the
// headers global.services.authz.identity reads the caller from;
// sessionHeaders carry the session id when identity.headers.session names
// none.
func validateProtectionRelease(cfg RouterLearningProtectionConfig, sessionHeaders, authzIdentityHeaders []string) error {
	const field = "global.router.learning.protection.release"
	release := cfg.Release
	if release.Header != nil {
		header := strings.TrimSpace(*release.Header)
		if header == "" {
			return fmt.Errorf("%s.header cannot be empty", field)
		}
		if !httpguts.ValidHeaderFieldName(header) {
			return fmt.Errorf("%s.header %q is not a valid header name", field, header)
		}
	}
	header := release.EffectiveHeader()
	if protectionReleaseHeaderReserved(header) {
		return fmt.Errorf("%s.header %q is reserved; use an x- header the router can remove before the backend", field, header)
	}
	for _, identity := range []string{"session", "conversation", "agent"} {
		names := cfg.IdentityHeaderNames(identity)
		if identity == "session" && cfg.HeaderName(identity) == "" {
			names = append(slices.Clone(sessionHeaders), names...)
		}
		for _, name := range names {
			if strings.EqualFold(header, name) {
				return fmt.Errorf("%s.header %q must differ from identity header %s", field, header, identity)
			}
		}
	}
	// The authenticator sets these on every authenticated request.
	for _, name := range authzIdentityHeaders {
		if strings.EqualFold(header, name) {
			return fmt.Errorf("%s.header %q must differ from authz identity header %q (global.services.authz.identity)", field, header, name)
		}
	}
	if release.MinUserTurnsBetween != nil && *release.MinUserTurnsBetween < 0 {
		return fmt.Errorf("%s.min_user_turns_between must be >= 0, got %d", field, *release.MinUserTurnsBetween)
	}
	return nil
}

// protectionReleaseHeaderReserved rejects names whose removal before the backend
// would break a standard, credential, gateway or router control header.
func protectionReleaseHeaderReserved(header string) bool {
	if !strings.HasPrefix(header, headers.ExtensionPrefix) || IsShadowCredentialHeader(header) || header == headers.RequestID {
		return true
	}
	for _, prefix := range []string{headers.EnvoyPrefix, headers.AuthzPrefix, headers.ForwardedPrefix} {
		if strings.HasPrefix(header, prefix) {
			return true
		}
	}
	return strings.HasPrefix(header, headers.VSRPrefix) && header != headers.VSRProtectionRelease
}
