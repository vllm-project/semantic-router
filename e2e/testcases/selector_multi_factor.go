package testcases

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"time"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("selector-multi-factor", pkgtestcases.TestCase{
		Priority:    pkgtestcases.P0,
		Description: "Verify multi-factor ranking, inclusive cost ceiling, cheapest fallback, and strict cost ceiling rejection",
		Tags:        []string{"selection", "multi-factor", "selector-conformance"},
		Fn:          testMultiFactorSelector,
	})
}

func testMultiFactorSelector(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	localPort, stop, err := setupServiceConnection(ctx, client, opts)
	if err != nil {
		return err
	}
	defer stop()

	// Each expected winner is second in its decision. The ceiling excludes
	// both models in mf_cheapest, overriding the preference for quality.
	cases := []struct {
		prompt   string
		decision string
		model    string
	}{
		{"selector-mf-quality", "mf_quality", "mf-premium"},
		{"selector-mf-cost", "mf_cost", "mf-economy"},
		{"selector-mf-at-ceiling", "mf_at_ceiling", "mf-economy"},
		{"selector-mf-cheapest", "mf_cheapest", "mf-economy"},
	}
	for _, tc := range cases {
		response, requestErr := sendLocalChatCompletion(ctx, localPort, "vllm-sr/auto", tc.prompt, 30*time.Second)
		if requestErr != nil {
			return fmt.Errorf("%s: %w", tc.prompt, requestErr)
		}
		if response.StatusCode != http.StatusOK {
			return fmt.Errorf("%s: %s", tc.prompt, formatUnexpectedChatCompletionStatus(response))
		}
		if got := response.Headers.Get("x-vsr-selected-decision"); got != tc.decision {
			return fmt.Errorf("%s: selected decision=%q, want %q", tc.prompt, got, tc.decision)
		}
		if got := traceValue(response.Headers, "algorithm"); got != "multi_factor" {
			return fmt.Errorf("%s: x-vsr-trace algorithm=%q, want multi_factor", tc.prompt, got)
		}
		if got := response.Headers.Get("x-vsr-selected-model"); got != tc.model {
			return fmt.Errorf("%s: selected model=%q, want %q", tc.prompt, got, tc.model)
		}
	}

	rejected, err := sendLocalChatCompletion(ctx, localPort, "vllm-sr/auto", "selector-mf-fail", 30*time.Second)
	if err != nil {
		return fmt.Errorf("mf_fail: %w", err)
	}
	if rejected.StatusCode != http.StatusServiceUnavailable || rejected.Headers.Get(responsePathHeader) != "error" {
		return fmt.Errorf("mf_fail: want router HTTP 503, got %s", formatUnexpectedChatCompletionStatus(rejected))
	}
	var body struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(rejected.Body, &body); err != nil {
		return fmt.Errorf("mf_fail: %w", err)
	}
	if body.Error.Code != "no_eligible_model" {
		return fmt.Errorf("mf_fail: error.code=%q, want no_eligible_model", body.Error.Code)
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{"verified_selections": len(cases), "rejection_code": body.Error.Code})
	}
	return nil
}
