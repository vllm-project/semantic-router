package config

import (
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
