package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func rateLimitUnitDoc(unit string) string {
	return drainTimeoutDoc + `global:
  services:
    ratelimit:
      providers:
        - type: local-limiter
          rules:
            - name: per-user
              match:
                user: demo-user
              requests_per_unit: 1000
              unit: ` + unit + "\n"
}

func parseRateLimitUnitDoc(unit string) (*RouterConfig, error) {
	return ParseYAMLBytes([]byte(rateLimitUnitDoc(unit)))
}

func TestRateLimitUnitAcceptsKnownUnits(t *testing.T) {
	for _, unit := range []string{`""`, "second", "minute", "hour", "day", "Hour"} {
		if _, err := parseRateLimitUnitDoc(unit); err != nil {
			t.Errorf("unit %s: %v", unit, err)
		}
	}
}

// ParseUnit reads an unknown word as a minute, so a typo such as "hours"
// would silently loosen an hourly limit 60 times.
func TestRateLimitUnitRefusesUnknownUnits(t *testing.T) {
	for _, unit := range []string{"hours", "1h", "daily", "week"} {
		_, err := parseRateLimitUnitDoc(unit)
		if err == nil {
			t.Errorf("unit %q loaded; want it refused", unit)
			continue
		}
		want := `global.services.ratelimit.providers[0].rules[0].unit has unknown unit "` + unit + `"`
		if !strings.Contains(err.Error(), want) {
			t.Errorf("unit %q: error %q does not contain %q", unit, err, want)
		}
	}
}

// Validation without expansion leaves a unit that holds an environment
// reference to startup, which checks the value the reference resolves to.
func TestRateLimitUnitDefersEnvironmentReferences(t *testing.T) {
	const unit = "${RATE_LIMIT_UNIT:-hour}"
	if _, err := ParseYAMLBytesWithoutEnvExpansion([]byte(rateLimitUnitDoc(unit))); err != nil {
		t.Fatalf("unexpanded %s: %v", unit, err)
	}
	if _, err := parseRateLimitUnitDoc(unit); err != nil {
		t.Fatalf("%s with RATE_LIMIT_UNIT unset: %v", unit, err)
	}
	t.Setenv("RATE_LIMIT_UNIT", "hours")
	if _, err := parseRateLimitUnitDoc(unit); err == nil || !strings.Contains(err.Error(), `unknown unit "hours"`) {
		t.Fatalf("%s with RATE_LIMIT_UNIT=hours: error %v, want the resolved unit refused", unit, err)
	}
}

// Only a load that keeps references as written defers the unit. A value that
// still reads as a reference after startup expanded the document, such as the
// literal $HOUR that $$HOUR leaves, is refused.
func TestRateLimitUnitRefusesAReferenceLeftAfterExpansion(t *testing.T) {
	_, err := parseRateLimitUnitDoc("$$HOUR")
	if err == nil || !strings.Contains(err.Error(), `unknown unit "$HOUR"`) {
		t.Fatalf("unit $$HOUR: error %v, want the resolved unit refused", err)
	}
}

// The rate-limit resolver refuses these provider entries and then enforces no
// rule at all, so loading must refuse them first.
func TestRateLimitConfigRejectsInvalidProviderShapes(t *testing.T) {
	if _, err := parseRateLimitUnitDoc("minute"); err != nil {
		t.Fatalf("valid local provider: %v", err)
	}

	const providers = `global:
  services:
    ratelimit:
      providers:
`
	for _, tc := range []struct {
		name  string
		entry string
		field string
	}{
		{"unknown type", "        - type: unknown\n", "type"},
		{"missing type", "        - address: ratelimit:8081\n", "type"},
		{"missing address", "        - type: envoy-ratelimit\n", "address"},
		{"missing rules", "        - type: local-limiter\n", "rules"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseYAMLBytes([]byte(drainTimeoutDoc + providers + tc.entry))
			want := "global.services.ratelimit.providers[0]." + tc.field
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("error %v, want one identifying %s", err, want)
			}
		})
	}
}

// One invalid entry next to a valid local-limiter is refused at load instead
// of leaving the valid rules unenforced.
func TestRateLimitConfigRejectsAnInvalidProviderNextToAValidOne(t *testing.T) {
	const address = "127.0.0.1:8081"
	doc := rateLimitUnitDoc("hour") + "        - type: ${RATE_LIMIT_PROVIDER}\n          address: ${RATE_LIMIT_ADDRESS}\n"
	path := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(path, []byte(doc), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("RATE_LIMIT_PROVIDER", "envoy-ratelimit")
	t.Setenv("RATE_LIMIT_ADDRESS", address)
	cfg, err := Parse(path)
	if err != nil {
		t.Fatal(err)
	}
	if got := cfg.RateLimit.Providers; len(got) != 2 || got[1].Type != "envoy-ratelimit" || got[1].Address != address {
		t.Fatalf("providers = %+v, want the resolved Envoy provider at index 1", got)
	}
	t.Setenv("RATE_LIMIT_PROVIDER", "redis-limiter")
	_, err = Parse(path)
	want := `global.services.ratelimit.providers[1].type has unknown type "redis-limiter"`
	if err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("error %v, want %q", err, want)
	}
}

// Validation without expansion leaves a provider type that holds an
// environment reference to startup, as it does for a rule unit.
func TestRateLimitProviderTypeDefersEnvironmentReferences(t *testing.T) {
	doc := strings.Replace(rateLimitUnitDoc("hour"), "type: local-limiter", "type: ${RATE_LIMIT_PROVIDER:-local-limiter}", 1)
	if _, err := ParseYAMLBytesWithoutEnvExpansion([]byte(doc)); err != nil {
		t.Fatalf("unexpanded provider type: %v", err)
	}
	t.Setenv("RATE_LIMIT_PROVIDER", "local-limitter")
	if _, err := ParseYAMLBytes([]byte(doc)); err == nil || !strings.Contains(err.Error(), `unknown type "local-limitter"`) {
		t.Fatalf("RATE_LIMIT_PROVIDER=local-limitter: error %v, want the resolved type refused", err)
	}
}

func TestRateLimitProviderTypeInDeferredConfig(t *testing.T) {
	const ref = "${RATE_LIMIT_PROVIDER}"
	doc := strings.Replace(rateLimitUnitDoc("hour"), "type: local-limiter", "type: "+ref, 1)
	cfg, err := ParseYAMLBytesDeferringEnv([]byte(doc))
	if err != nil {
		t.Fatal(err)
	}
	if got := cfg.RateLimit.Providers; len(got) != 1 || got[0].Type != ref {
		t.Fatalf("providers = %+v, want type %q", got, ref)
	}
	escaped := strings.Replace(doc, ref, "$"+ref, 1)
	_, err = ParseYAMLBytesDeferringEnv([]byte(escaped))
	if err == nil || !strings.Contains(err.Error(), `unknown type "${RATE_LIMIT_PROVIDER}"`) {
		t.Fatalf("escaped provider type: %v", err)
	}
}
