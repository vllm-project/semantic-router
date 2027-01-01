package config

import (
	"strings"
	"testing"

	"gopkg.in/yaml.v2"
)

func TestCacheEconomicsEffectiveConfigAndValidation(t *testing.T) {
	off := false
	for _, tc := range []struct {
		name   string
		tuning *CacheEconomicsTuning
		want   string
	}{
		{"defaults", nil, ""},
		{"disabled", &CacheEconomicsTuning{Enabled: &off}, ""},
		{"one_hour", &CacheEconomicsTuning{CacheTTLSeconds: intPtr(3600)}, ""},
		{"no_lifetime", &CacheEconomicsTuning{CacheTTLSeconds: intPtr(0)}, "cache_ttl_seconds"},
		{"past_a_day", &CacheEconomicsTuning{CacheTTLSeconds: intPtr(86401)}, "cache_ttl_seconds"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := validateProtectionTuning("tuning", RouterLearningProtectionTuning{CacheEconomics: tc.tuning})
			if tc.want == "" && err != nil || tc.want != "" && (err == nil || !strings.Contains(err.Error(), tc.want)) {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
		})
	}
	cfg := (*CacheEconomicsTuning)(nil).EffectiveConfig()
	if !cfg.Enabled || cfg.CacheTTLSeconds != 300 {
		t.Fatalf("defaults changed: %+v", cfg)
	}
	if (&CacheEconomicsTuning{Enabled: &off}).EffectiveConfig().Enabled {
		t.Fatal("enabled: false must turn the policy off")
	}
}

func TestCacheEconomicsTuningIsAcceptedUnderProtection(t *testing.T) {
	document := func(field string) map[string]interface{} {
		var raw map[string]interface{}
		if err := yaml.Unmarshal([]byte(`
global:
  router:
    learning:
      protection:
        tuning:
          cache_economics: {enabled: true, `+field+`: 3600}
`), &raw); err != nil {
			t.Fatalf("yaml: %v", err)
		}
		return raw
	}
	if err := rejectUnsupportedRouterLearningFields(document("cache_ttl_seconds")); err != nil {
		t.Fatalf("cache_economics must be accepted: %v", err)
	}
	if err := rejectUnsupportedRouterLearningFields(document("remaining_turns")); err == nil ||
		!strings.Contains(err.Error(), "cache_economics.remaining_turns") {
		t.Fatalf("an unknown cache_economics field must be rejected, got %v", err)
	}
}
