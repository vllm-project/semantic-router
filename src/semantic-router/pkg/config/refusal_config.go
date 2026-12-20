package config

import "fmt"

// The values of on_refusal, what the Router does when a provider refuses to
// answer: Anthropic's stop_reason refusal, an OpenAI finish_reason
// content_filter or a refusal in place of the answer.
const (
	// OnRefusalPass hands the refusal to the client, as the provider sent it.
	OnRefusalPass = "pass"
	// OnRefusalSwitchVendor asks the decision's next candidate from another
	// vendor once, in place of a refusal the client has received nothing
	// of; after a streamed refusal whose content reached the client, the
	// instruction's next turn goes to that vendor instead.
	OnRefusalSwitchVendor = "switch_vendor"
)

// OnRefusalOf is what a decision does with a provider's refusal: its own
// on_refusal, else its recipe's, else pass.
func OnRefusalOf(recipe *RoutingRecipe, decision *Decision) string {
	if decision != nil && decision.OnRefusal != "" {
		return decision.OnRefusal
	}
	if recipe != nil && recipe.Profile.OnRefusal != "" {
		return recipe.Profile.OnRefusal
	}
	return OnRefusalPass
}

func validateOnRefusal(path, value string) error {
	switch value {
	case "", OnRefusalPass, OnRefusalSwitchVendor:
		return nil
	}
	return fmt.Errorf("%s.on_refusal must be %q or %q, got %q", path, OnRefusalPass, OnRefusalSwitchVendor, value)
}
