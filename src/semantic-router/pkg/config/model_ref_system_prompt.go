package config

import (
	"fmt"
	"strings"
)

// A model ref's system_prompt is the fourth layer of the system_prompt
// plugin, after global.plugins, the recipe's and the decision's: the Router
// merges it over the decision's effective plugin, field by field, for the
// request it dispatches to that model.

// CandidateSystemPrompt is the system prompt a decision gives the candidate
// ref names: plugin, the request's effective system_prompt plugin, with ref's
// system_prompt merged over it field by field. It is plugin when ref sets
// none, and nil when neither does.
func CandidateSystemPrompt(plugin *SystemPromptPluginConfig, ref *ModelRef) *SystemPromptPluginConfig {
	if ref == nil || ref.SystemPrompt == nil {
		return plugin
	}
	merged := SystemPromptPluginConfig{}
	if plugin != nil {
		merged = *plugin
	}
	over := ref.SystemPrompt
	if over.Enabled != nil {
		enabled := *over.Enabled
		merged.Enabled = &enabled
	}
	if over.SystemPrompt != "" {
		merged.SystemPrompt = over.SystemPrompt
	}
	if over.Mode != "" {
		merged.Mode = over.Mode
	}
	return &merged
}

// Applies reports whether the prompt step writes this prompt into a request:
// it is enabled and has text.
func (c *SystemPromptPluginConfig) Applies() bool {
	return c.IsEnabled() && c.SystemPrompt != ""
}

// SameSystemPrompt reports whether two prompts write the same thing into a
// request: neither applies, or both apply the same text the same way.
func SameSystemPrompt(a, b *SystemPromptPluginConfig) bool {
	if !a.Applies() || !b.Applies() {
		return a.Applies() == b.Applies()
	}
	return a.SystemPrompt == b.SystemPrompt && a.EffectiveMode() == b.EffectiveMode()
}

// HasModelSystemPrompts reports whether any of the decision's model refs sets
// a system_prompt of its own. A decision without one gives every candidate
// the same prompt, as before model refs could set one.
func (d *Decision) HasModelSystemPrompts() bool {
	if d == nil {
		return false
	}
	for i := range d.ModelRefs {
		if d.ModelRefs[i].SystemPrompt != nil {
			return true
		}
	}
	return false
}

// validateModelRefSystemPromptContracts checks the system_prompt of every
// routing decision's model refs against the decision's effective plugins.
func validateModelRefSystemPromptContracts(cfg *RouterConfig) error {
	if cfg == nil {
		return nil
	}
	decisions := cfg.AllRoutingDecisions()
	for index := range decisions {
		if err := validateModelRefSystemPrompts(&decisions[index]); err != nil {
			return err
		}
	}
	return nil
}

// validateModelRefSystemPrompts checks the system_prompt of a decision's
// model refs.
//
// replace drops the client's own system and developer instructions. A
// fallback candidate is prepared from the request the first candidate's
// prompt step wrote, so a candidate that keeps them cannot follow one that
// dropped them: when any candidate's prompt replaces, every candidate's must,
// the decision's own plugin included, which a candidate that is not one of
// its model refs, such as a deployment fallback, receives.
func validateModelRefSystemPrompts(decision *Decision) error {
	context := fmt.Sprintf("decision '%s'", decision.Name)
	for _, iteration := range decision.CandidateIterations {
		for _, ref := range iteration.Models {
			if ref.SystemPrompt != nil {
				return fmt.Errorf("%s candidateIterations: system_prompt sets the prompt of one of the decision's modelRefs; drop it from %q", context, ref.Model)
			}
		}
	}
	if !decision.HasModelSystemPrompts() {
		return nil
	}
	plugin := SystemPromptPluginOf(decision.Plugins)
	byCandidate := make(map[string]*SystemPromptPluginConfig, len(decision.ModelRefs))
	replacing, keeping := "", ""
	for index := range decision.ModelRefs {
		ref := &decision.ModelRefs[index]
		if own := ref.SystemPrompt; own != nil {
			if own.Enabled == nil && own.SystemPrompt == "" && own.Mode == "" {
				return fmt.Errorf("%s modelRefs[%d].system_prompt sets no field; set system_prompt, mode or enabled, or drop it", context, index)
			}
			switch own.Mode {
			case "", SystemPromptModeInsert, SystemPromptModeReplace:
			default:
				return fmt.Errorf("%s modelRefs[%d].system_prompt.mode must be insert or replace", context, index)
			}
		}
		// The Router finds a candidate's ref by its adapter, or by its model
		// when it names none.
		identity := ref.Model
		if ref.LoRAName != "" {
			identity = ref.LoRAName
		}
		effective := CandidateSystemPrompt(plugin, ref)
		if previous, seen := byCandidate[identity]; seen && !SameSystemPrompt(previous, effective) {
			return fmt.Errorf("%s modelRefs[%d]: model refs the Router dispatches as %q must give it the same system_prompt", context, index, identity)
		}
		byCandidate[identity] = effective
		if replaces(effective) {
			replacing = identity
		} else {
			keeping = identity
		}
	}
	if replacing != "" && keeping == "" && !replaces(plugin) {
		keeping = "the decision's system_prompt plugin"
	}
	if replacing != "" && keeping != "" {
		return fmt.Errorf(
			"%s modelRefs: the system_prompt of %q replaces the client's instructions, and %s keeps them (it inserts or sends no prompt); a fallback cannot bring them back, so when one model's prompt replaces, the decision's plugin and every model's must replace too",
			context, replacing, quoteCandidate(keeping),
		)
	}
	return nil
}

func replaces(prompt *SystemPromptPluginConfig) bool {
	return prompt.Applies() && prompt.EffectiveMode() == SystemPromptModeReplace
}

func quoteCandidate(name string) string {
	if strings.HasPrefix(name, "the decision") {
		return name
	}
	return fmt.Sprintf("the one of %q", name)
}
