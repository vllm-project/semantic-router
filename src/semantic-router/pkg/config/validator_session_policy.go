package config

import (
	"fmt"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

const sessionPolicyField = "global.router.learning.protection.session_policy"

// validateSessionPolicyConfig checks the session policy: its mode and
// bounds, that protection, whose key the memory is kept under, is on, that
// the questions it reads are systemone rules, and that a rule reads
// input.session_memory only where there is a memory.
func validateSessionPolicyConfig(cfg *RouterConfig) error {
	protection := cfg.RouterLearning.Protection
	policy := protection.EffectiveSessionPolicy()
	if session := protection.SessionPolicy; session != nil {
		switch session.Mode {
		case "", SessionPolicyModeObserve, SessionPolicyModeApply:
		default:
			return fmt.Errorf("%s.mode must be %q or %q, got %q", sessionPolicyField, SessionPolicyModeObserve, SessionPolicyModeApply, session.Mode)
		}
		if session.PriorsFile != "" && session.CalibrationID == "" {
			return fmt.Errorf("%s.priors_file needs the calibration_id the file names", sessionPolicyField)
		}
		if session.Priors != nil {
			if session.PriorsFile != "" {
				return fmt.Errorf("%s sets priors_file and priors; set one", sessionPolicyField)
			}
			if session.CalibrationID == "" {
				return fmt.Errorf("%s.priors needs the calibration_id they come from", sessionPolicyField)
			}
			for place, rates := range session.Priors.Rates() {
				for complexity, rate := range rates {
					if rate <= 0 || rate >= 1 {
						return fmt.Errorf("%s.priors.%s.%s must be within (0, 1), got %v", sessionPolicyField, place, complexity, rate)
					}
				}
			}
		}
		for _, weight := range []struct {
			field string
			value *float64
		}{{"value_usd", session.ValueUSD}, {"margin_usd", session.MarginUSD}} {
			if weight.value != nil && *weight.value < 0 {
				return fmt.Errorf("%s.%s cannot be negative, got %v", sessionPolicyField, weight.field, *weight.value)
			}
		}
		for _, bound := range []struct {
			field    string
			value    *int
			min, max int
		}{
			{"memory.ttl_seconds", session.Memory.TTLSeconds, 60, 86400},
			{"memory.max_bytes", session.Memory.MaxBytes, 1024, 16384},
			{"memory.opener_excerpt_bytes", session.Memory.OpenerExcerptBytes, 16, 400},
			{"memory.max_instructions", session.Memory.MaxInstructions, 4, 64},
			{"memory.max_segments", session.Memory.MaxSegments, 2, 32},
			{"memory.max_warm_models", session.Memory.MaxWarmModels, 1, 16},
			{"failover.cooldown_seconds", session.Failover.CooldownSeconds, 0, 86400},
		} {
			if bound.value != nil && (*bound.value < bound.min || *bound.value > bound.max) {
				return fmt.Errorf("%s.%s must be within [%d, %d], got %d", sessionPolicyField, bound.field, bound.min, bound.max, *bound.value)
			}
		}
		if err := validateSessionMemoryBytes(session.Memory, policy); err != nil {
			return err
		}
		if err := validateFreshGateCalibration(session.FreshGate); err != nil {
			return err
		}
	}
	for _, decision := range cfg.AllRoutingDecisions() {
		if err := validateDecisionFreshGate(&decision, policy); err != nil {
			return err
		}
		if decision.SessionPolicy != nil {
			switch decision.SessionPolicy.Mode {
			case "", SessionPolicyModeObserve, SessionPolicyModeApply:
			default:
				return fmt.Errorf("decision '%s' session_policy.mode must be %q or %q, got %q",
					decision.Name, SessionPolicyModeObserve, SessionPolicyModeApply, decision.SessionPolicy.Mode)
			}
			if decision.SessionPolicy.Mode == SessionPolicyModeApply && !policy.Enabled {
				logging.Warnf("decision '%s' session_policy: mode apply is read by %s, which is not enabled", decision.Name, sessionPolicyField)
			}
		}
		if decision.SessionPolicy == nil || decision.SessionPolicy.ValueUSD == nil {
			continue
		}
		if *decision.SessionPolicy.ValueUSD < 0 {
			return fmt.Errorf("decision '%s' session_policy: value_usd cannot be negative, got %v", decision.Name, *decision.SessionPolicy.ValueUSD)
		}
		if !policy.Enabled {
			logging.Warnf("decision '%s' session_policy: value_usd is read by %s, which is not enabled", decision.Name, sessionPolicyField)
		}
	}
	rules := systemOneRuleNames(cfg)
	if !policy.Enabled {
		for _, rule := range rules {
			if rule.readsMemory {
				return fmt.Errorf("systemone rule %q reads input.session_memory, which needs %s.enabled", rule.name, sessionPolicyField)
			}
		}
		return nil
	}
	if !cfg.RouterLearning.Enabled || !protection.EffectiveEnabled() {
		return fmt.Errorf("%s keeps each session's memory under its protection key; enable global.router.learning and its protection", sessionPolicyField)
	}
	// A question no recipe asks records no answer; the policy is global and
	// the questions belong to the recipes that route agent sessions.
	if session := protection.SessionPolicy; session != nil {
		for _, question := range []struct {
			field string
			name  *string
		}{
			{"continuity", session.Questions.Continuity},
			{"feedback", session.Questions.Feedback},
			{"role", session.Questions.Role},
			{"pace", session.Questions.Pace},
			{"complexity", session.Questions.Complexity},
			{"task_type", session.Questions.TaskType},
		} {
			if question.name != nil && *question.name != "" && !slices.ContainsFunc(rules, func(rule systemOneRuleName) bool { return rule.name == *question.name }) {
				logging.Warnf("%s.questions.%s names %q, which no recipe declares as a systemone rule; the memory records no answer for it",
					sessionPolicyField, question.field, *question.name)
			}
		}
		for _, cue := range []struct {
			field string
			name  *string
		}{
			{"another_approach", session.Cues.AnotherApproach},
			{"satisfied", session.Cues.Satisfied},
			{"side", session.Cues.Side},
			{"back", session.Cues.Back},
			{"wrong", session.Cues.Wrong},
			{"reask", session.Cues.Reask},
			{"faster", session.Cues.Faster},
			{"deeper", session.Cues.Deeper},
		} {
			if cue.name != nil && *cue.name != "" && !keywordRuleDeclared(cfg, *cue.name) {
				logging.Warnf("%s.cues.%s names %q, which no recipe declares as a keyword rule; the policy never reads it as matched",
					sessionPolicyField, cue.field, *cue.name)
			}
		}
	}
	return nil
}

func keywordRuleDeclared(cfg *RouterConfig, name string) bool {
	for _, scoped := range cfg.consumerScopes() {
		for _, rule := range scoped.KeywordRules {
			if rule.Name == name {
				return true
			}
		}
	}
	return false
}

type systemOneRuleName struct {
	name        string
	readsMemory bool
}

// systemOneRuleNames lists the systemone rules of every recipe that may
// route a request.
func systemOneRuleNames(cfg *RouterConfig) []systemOneRuleName {
	var names []systemOneRuleName
	for _, scoped := range cfg.consumerScopes() {
		for _, rule := range scoped.SystemOneRules {
			names = append(names, systemOneRuleName{name: rule.Name, readsMemory: rule.Input.ReadsSessionMemory()})
		}
	}
	return names
}

// validateSessionMemoryBytes checks that a memory set to keep more than the
// default instructions, tasks or warm models also gets the bytes to keep
// them: 256 per instruction and 512 per task or model, the default 4096 for
// 16, 8 and 8. Otherwise max_bytes, not the counts, would decide what the
// memory keeps, since encoding drops the oldest records to fit it.
func validateSessionMemoryBytes(memory SessionMemoryConfig, policy SessionPolicy) error {
	if memory.MaxInstructions == nil && memory.MaxSegments == nil && memory.MaxWarmModels == nil {
		return nil
	}
	need := max(256*policy.MaxInstructions, 512*policy.MaxSegments, 512*policy.MaxWarmModels)
	if policy.MaxBytes < need {
		return fmt.Errorf("%s.memory.max_bytes %d cannot hold max_instructions %d, max_segments %d and max_warm_models %d; set it to at least %d",
			sessionPolicyField, policy.MaxBytes, policy.MaxInstructions, policy.MaxSegments, policy.MaxWarmModels, need)
	}
	return nil
}
