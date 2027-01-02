package config

import (
	"fmt"
	"strings"
	"testing"
)

// Every ceiling must be finite and non-negative: at runtime a NaN, infinite
// or negative ceiling silently disables the filter instead of pruning.
func TestMultiFactorSLOCeilingsRejectNonFiniteAndNegativeValues(t *testing.T) {
	for _, test := range []struct {
		field string
		value string
		want  string
	}{
		{"max_tpot_ms", ".nan", "must be a finite, non-negative value"},
		{"max_tpot_ms", ".inf", "must be a finite, non-negative value"},
		{"max_tpot_ms", "-1", "must be a finite, non-negative value"},
		{"max_ttft_ms", ".nan", "must be a finite, non-negative value"},
		{"max_ttft_ms", ".inf", "must be a finite, non-negative value"},
		{"max_ttft_ms", "-1", "must be a finite, non-negative value"},
		{"max_cost_per_1m", ".nan", "must be a finite, non-negative value"},
		{"max_cost_per_1m", ".inf", "must be a finite, non-negative value"},
		{"max_cost_per_1m", "-1", "must be a finite, non-negative value"},
		{"max_inflight", "-1", "must be non-negative"},
	} {
		t.Run(test.field+"="+test.value, func(t *testing.T) {
			body := fmt.Sprintf(`version: v0.5
recipes:
  - name: default
    decisions:
      - name: route
        algorithm:
          type: multi_factor
          multi_factor:
            slo:
              %s: %s
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
`, test.field, test.value)
			_, err := ParseYAMLBytes([]byte(body))
			if err == nil || !strings.Contains(err.Error(), "slo."+test.field) || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("error = %v, want a rejection naming slo.%s and %q", err, test.field, test.want)
			}
		})
	}
	for _, test := range []struct {
		field string
		value string
	}{
		{"max_tpot_ms", "250"},
		{"max_ttft_ms", "250"},
		{"max_cost_per_1m", "0.6"},
		{"max_inflight", "8"},
	} {
		t.Run("valid "+test.field, func(t *testing.T) {
			body := fmt.Sprintf(`version: v0.5
recipes:
  - name: default
    decisions:
      - name: route
        algorithm:
          type: multi_factor
          multi_factor:
            slo:
              %s: %s
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
`, test.field, test.value)
			if _, err := ParseYAMLBytes([]byte(body)); err != nil {
				t.Fatalf("a non-negative finite ceiling was rejected: %v", err)
			}
		})
	}
}
