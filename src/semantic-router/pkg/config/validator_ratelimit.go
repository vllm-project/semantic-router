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
// A load that keeps references as written, as -validate-config does, leaves a
// unit that holds one to startup, which checks the resolved value.
func validateRateLimitContracts(cfg *RouterConfig) error {
	for i, provider := range cfg.RateLimit.Providers {
		for j, rule := range provider.Rules {
			unit := strings.ToLower(rule.Unit)
			if unit == "" || slices.Contains(RateLimitUnits, unit) {
				continue
			}
			if cfg.SkipExternalAssetValidation && len(EnvironmentReferenceNames(rule.Unit)) > 0 {
				continue
			}
			return fmt.Errorf(
				"global.services.ratelimit.providers[%d].rules[%d].unit has unknown unit %q; expected one of %s",
				i, j, rule.Unit, strings.Join(RateLimitUnits, ", "))
		}
	}
	return nil
}
