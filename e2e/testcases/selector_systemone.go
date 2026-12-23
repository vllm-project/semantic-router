package testcases

import (
	"context"
	"fmt"
	"net/http"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	"github.com/vllm-project/semantic-router/e2e/pkg/modelruntime"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("selector-systemone", pkgtestcases.TestCase{
		Description: "Verify System One selection and first-candidate fallback on a selector 503",
		Tags:        []string{"selection", "systemone", "selector-conformance"},
		Fn:          testSystemOneSelector,
	})
}

const systemOneSelectorDecision = "selector_systemone"

func testSystemOneSelector(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	localPort, stop, err := setupServiceConnection(ctx, client, opts)
	if err != nil {
		return err
	}
	defer stop()
	metrics, err := fixtures.OpenSemanticRouterMetricsSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer metrics.Close()

	before, err := systemOneSelectorFallbacks(ctx, metrics)
	if err != nil {
		return err
	}
	for _, tc := range []struct {
		marker    string
		model     string
		fallbacks float64
	}{
		{"__SYSTEMONE_CHOICE__ so-math", "so-math", 0},
		{"__SYSTEMONE_UNAVAILABLE__", "so-general", 1},
	} {
		prompt := "selector-systemone-contract " + tc.marker
		response, requestErr := sendLocalChatCompletion(ctx, localPort, "vllm-sr/auto", prompt, 30*time.Second)
		if requestErr != nil {
			return fmt.Errorf("%s: %w", tc.marker, requestErr)
		}
		if response.StatusCode != http.StatusOK {
			return fmt.Errorf("%s: %s", tc.marker, formatUnexpectedChatCompletionStatus(response))
		}
		if got := response.Headers.Get("x-vsr-selected-decision"); got != systemOneSelectorDecision {
			return fmt.Errorf("%s: selected decision=%q, want %q", tc.marker, got, systemOneSelectorDecision)
		}
		if got := traceValue(response.Headers, "algorithm"); got != "systemone" {
			return fmt.Errorf("%s: x-vsr-trace algorithm=%q, want systemone", tc.marker, got)
		}
		if got := response.Headers.Get("x-vsr-selected-model"); got != tc.model {
			return fmt.Errorf("%s: selected model=%q, want %q", tc.marker, got, tc.model)
		}
		after, scrapeErr := systemOneSelectorFallbacks(ctx, metrics)
		if scrapeErr != nil {
			return scrapeErr
		}
		if delta := after - before; delta != tc.fallbacks {
			return fmt.Errorf("%s: selector_invocation_failed delta=%g, want %g", tc.marker, delta, tc.fallbacks)
		}
		before = after
	}
	return nil
}

func systemOneSelectorFallbacks(ctx context.Context, session *fixtures.ServiceSession) (float64, error) {
	raw, err := fetchMetrics(ctx, session)
	if err != nil {
		return 0, err
	}
	metrics, err := modelruntime.ParseMetrics(raw)
	if err != nil {
		return 0, fmt.Errorf("parse selector metrics: %w", err)
	}
	return metrics.Sum("llm_model_selection_fallback_total", map[string]string{
		"method":   "systemone",
		"decision": systemOneSelectorDecision,
		"reason":   "selector_invocation_failed",
	}), nil
}
