package config

import (
	"fmt"
	"slices"
	"strings"
)

const (
	DecisionPluginWithhold = "withhold"

	// WithholdDefaultNotice is what a withheld tool result reads when the
	// plugin sets no notice. It tells the model what happened and to pass
	// that on, since nothing is added to the model's answer.
	WithholdDefaultNotice = "The router withheld this tool result because it contains a credential or another secret. " +
		"Tell the user that the output of this tool call was withheld, and continue without it."
)

// WithholdPluginConfig replaces every tool result that one of its rules
// matches with a fixed notice before the request is sent, so the text never
// reaches the model. See issue #5539. The whole result is replaced, never
// only the match: an agent that edits the file it read could write a
// placeholder back over the real value. Failure is always closed: there is
// deliberately no option to send a tool result that could not be checked.
type WithholdPluginConfig struct {
	Enabled bool `json:"enabled" yaml:"enabled"`
	// Rules are keyword rules of the recipe that read tool results
	// (input.tool_results). A tool result that any of them matches is
	// withheld.
	Rules []SignalRef `json:"rules,omitempty" yaml:"rules,omitempty"`
	// Notice is the text a withheld tool result is replaced with. Left out,
	// it is WithholdDefaultNotice.
	Notice string `json:"notice,omitempty" yaml:"notice,omitempty"`
}

// GetWithholdConfig returns the withhold plugin configuration, or nil when
// the decision does not configure it.
func (d *Decision) GetWithholdConfig() *WithholdPluginConfig {
	return WithholdPluginOf(d.Plugins)
}

// WithholdPluginOf is the withhold plugin among a request's plugins, nil
// without one.
func WithholdPluginOf(plugins []DecisionPlugin) *WithholdPluginConfig {
	return decodePlugin(plugins, DecisionPluginWithhold, &WithholdPluginConfig{})
}

// EffectiveNotice is the text a withheld tool result is replaced with.
func (c *WithholdPluginConfig) EffectiveNotice() string {
	if c != nil && c.Notice != "" {
		return c.Notice
	}
	return WithholdDefaultNotice
}

// RuleNames are the names of the rules the plugin withholds on, in order.
func (c *WithholdPluginConfig) RuleNames() []string {
	names := make([]string, 0, len(c.Rules))
	for _, rule := range c.Rules {
		names = append(names, rule.Name)
	}
	return names
}

func validateWithholdPlugin(at PluginAt, p *WithholdPluginConfig) error {
	if len(p.Rules) == 0 {
		return at.Errorf("rules must name at least one keyword rule")
	}
	seen := make(map[string]bool, len(p.Rules))
	for _, rule := range p.Rules {
		if rule.Type != SignalTypeKeyword {
			return at.Errorf("rules: type %q cannot be withheld on; use %s", rule.Type, SignalTypeKeyword)
		}
		if rule.Name == "" {
			return at.Errorf("rules: name cannot be empty")
		}
		if seen[rule.Name] {
			return at.Errorf("rules: %q is named twice", rule.Name)
		}
		seen[rule.Name] = true
	}
	if p.Notice != "" && strings.TrimSpace(p.Notice) == "" {
		return at.Errorf("notice cannot be only whitespace")
	}
	return nil
}

// validateWithholdSignals resolves every withhold plugin of a recipe, its
// default plugins' and its decisions', to the keyword rules it names.
func validateWithholdSignals(cfg *RouterConfig) error {
	if withhold := WithholdPluginOf(cfg.DefaultPlugins); withhold != nil {
		if err := cfg.resolveWithhold(withhold); err != nil {
			return fmt.Errorf("%s withhold: %w", cfg.ScopePath("plugins"), err)
		}
	}
	for i := range cfg.Decisions {
		if withhold := cfg.Decisions[i].GetWithholdConfig(); withhold != nil {
			if err := cfg.resolveWithhold(withhold); err != nil {
				return fmt.Errorf("decision %q withhold: %w", cfg.Decisions[i].Name, err)
			}
		}
	}
	return nil
}

// resolveWithhold checks that each rule a withhold plugin names is a keyword
// rule of this recipe that finds text (KeywordRuleFindsText), as masking asks
// of its rules, so a match is always something found and never an absence,
// and that it reads tool results, so the plugin withholds what a decision on
// the same rule detects.
func (c *RouterConfig) resolveWithhold(withhold *WithholdPluginConfig) error {
	for _, ref := range withhold.Rules {
		if ref.Type != SignalTypeKeyword {
			return fmt.Errorf("rules: type %q cannot be withheld on; use %s", ref.Type, SignalTypeKeyword)
		}
		if err := c.RuleFindsText(ref); err != nil {
			return fmt.Errorf("rules: %w", err)
		}
		index := slices.IndexFunc(c.KeywordRules, func(rule KeywordRule) bool { return rule.Name == ref.Name })
		if !c.KeywordRules[index].Input.ToolResults {
			return fmt.Errorf("rules: keyword rule %q does not read tool results; set input.tool_results on it", ref.Name)
		}
	}
	return nil
}
