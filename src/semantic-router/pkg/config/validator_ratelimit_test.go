package config

import (
	"strings"
	"testing"
)

func parseRateLimitUnitDoc(unit string) (*RouterConfig, error) {
	doc := drainTimeoutDoc + `global:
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
	return ParseYAMLBytes([]byte(doc))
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
