package config

import (
	"fmt"
	"slices"
	"strings"
)

// RateLimitUnits are the windows ratelimit.ParseUnit reads. An empty unit
// means a minute.
var RateLimitUnits = []string{"second", "minute", "hour", "day"}

const (
	rateLimitProviderEnvoy = "envoy-ratelimit"
	rateLimitProviderLocal = "local-limiter"
)

// validateRateLimitContracts checks provider shapes before resolver construction
// and rule units before ParseUnit applies its minute default.
func validateRateLimitContracts(cfg *RouterConfig) error {
	for i, provider := range cfg.RateLimit.Providers {
		if err := validateRateLimitProviderShape(cfg, i, provider); err != nil {
			return err
		}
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

// validateRateLimitProviderShape mirrors the checks the rate-limit resolver
// applies before it builds the provider chain.
func validateRateLimitProviderShape(cfg *RouterConfig, i int, provider RateLimitProviderConfig) error {
	switch provider.Type {
	case rateLimitProviderEnvoy:
		if provider.Address == "" {
			return fmt.Errorf("global.services.ratelimit.providers[%d].address is required for type %q", i, provider.Type)
		}
	case rateLimitProviderLocal:
		if len(provider.Rules) == 0 {
			return fmt.Errorf("global.services.ratelimit.providers[%d].rules needs at least one rule for type %q", i, provider.Type)
		}
	default:
		if cfg.deferredRateLimitTypes[i] || (cfg.SkipExternalAssetValidation && len(EnvironmentReferenceNames(provider.Type)) > 0) {
			return nil
		}
		return fmt.Errorf(
			"global.services.ratelimit.providers[%d].type has unknown type %q; expected one of %s, %s",
			i, provider.Type, rateLimitProviderEnvoy, rateLimitProviderLocal)
	}
	return nil
}

// deferredRateLimitTypes records which type scalars actually retain a reference.
// After expansion, an escaped dollar can look identical to a retained reference.
func (e envExpander) deferredRateLimitTypes(raw map[string]interface{}) map[int]bool {
	global := nestedStringMap(raw["global"])
	services := nestedStringMap(global["services"])
	rateLimit := nestedStringMap(services["ratelimit"])
	providers, _ := rateLimit["providers"].([]interface{})

	deferred := make(map[int]bool)
	e.kept = make(map[string]string)
	for i, item := range providers {
		typ, _ := nestedStringMap(item)["type"].(string)
		clear(e.kept)
		e.expandString(typ)
		if len(e.kept) > 0 {
			deferred[i] = true
		}
	}
	return deferred
}
