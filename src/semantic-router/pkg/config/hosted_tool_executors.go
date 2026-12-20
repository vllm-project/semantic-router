package config

import "fmt"

// HostedToolExecutorsFor are the models, in order of preference, that answer
// a request of decision in recipe made for a hosted tool no candidate of the
// decision runs: the decision's list, else the recipe's, else
// global.router's.
func (c *RouterConfig) HostedToolExecutorsFor(recipe *RoutingRecipe, decision *Decision) []string {
	if decision != nil && decision.HostedToolExecutors != nil {
		return *decision.HostedToolExecutors
	}
	if recipe != nil && recipe.Profile.HostedToolExecutors != nil {
		return *recipe.Profile.HostedToolExecutors
	}
	if c == nil {
		return nil
	}
	return c.HostedToolExecutors
}

// validateHostedToolExecutors refuses an executor that names no model of a
// document that declares models. A routing-only fragment declares none, and
// names the models of the document it lands in.
func validateHostedToolExecutors(path string, executors []string, aliases map[string]CanonicalProviderModel) error {
	if len(aliases) == 0 {
		return nil
	}
	for index, model := range executors {
		if _, ok := aliases[model]; !ok {
			return fmt.Errorf("%s[%d] references unknown model %q", path, index, model)
		}
	}
	return nil
}
