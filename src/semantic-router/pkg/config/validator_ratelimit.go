package config

import (
	"fmt"
	"slices"
	"strings"
)

// RateLimitUnits are the windows ratelimit.ParseUnit reads. An empty unit
// means a minute.
var RateLimitUnits = []string{"second", "minute", "hour", "day"}

// validateRateLimitContracts refuses a local rule unit ParseUnit does not
// know, because it reads any other word as a minute and loosens the limit.
// A unit that still holds an environment reference is checked once resolved.
func validateRateLimitContracts(cfg *RouterConfig) error {
	for i, provider := range cfg.RateLimit.Providers {
		for j, rule := range provider.Rules {
			unit := strings.ToLower(rule.Unit)
			if unit != "" && !slices.Contains(RateLimitUnits, unit) && len(EnvironmentReferenceNames(rule.Unit)) == 0 {
				return fmt.Errorf(
					"global.services.ratelimit.providers[%d].rules[%d].unit has unknown unit %q; expected one of %s",
					i, j, rule.Unit, strings.Join(RateLimitUnits, ", "))
			}
		}
	}
	return nil
}
