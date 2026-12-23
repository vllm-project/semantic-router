package testcases

import (
	"context"
	"fmt"
	"net/http"
	"regexp"
	"strconv"
	"time"

	"github.com/google/uuid"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/util/wait"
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

	pods, err := client.CoreV1().Pods("default").List(ctx, metav1.ListOptions{LabelSelector: "app=provider-mocker"})
	if err != nil {
		return fmt.Errorf("list provider-mocker pods: %w", err)
	}
	if len(pods.Items) != 1 {
		return fmt.Errorf("got %d provider-mocker pods, want one", len(pods.Items))
	}
	mock := pods.Items[0].Name
	// A retry can reuse the same router and its cached System One answers.
	prefix := "selector-systemone-contract " + uuid.NewString() + " "
	before, err := systemOneSelectorMetrics(ctx, metrics)
	if err != nil {
		return err
	}
	for _, tc := range []struct {
		marker    string
		model     string
		outcome   string
		status    int
		fallbacks float64
	}{
		{"__SYSTEMONE_CHOICE__ so-math", "so-math", "ok", http.StatusOK, 0},
		{"__SYSTEMONE_UNAVAILABLE__", "so-general", "unavailable", http.StatusServiceUnavailable, 1},
	} {
		prior, logErr := systemOneMockStatuses(ctx, client, mock)
		if logErr != nil {
			return logErr
		}
		prompt := prefix + tc.marker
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
		after, scrapeErr := systemOneSelectorMetrics(ctx, metrics)
		if scrapeErr != nil {
			return scrapeErr
		}
		if delta := after.requests("") - before.requests(""); delta != 1 {
			return fmt.Errorf("%s: remote requests delta=%g, want 1", tc.marker, delta)
		}
		if delta := after.requests(tc.outcome) - before.requests(tc.outcome); delta != 1 {
			return fmt.Errorf("%s: remote outcome %s delta=%g, want 1", tc.marker, tc.outcome, delta)
		}
		if delta := after.fallbacks() - before.fallbacks(); delta != tc.fallbacks {
			return fmt.Errorf("%s: selector_invocation_failed delta=%g, want %g", tc.marker, delta, tc.fallbacks)
		}
		// The fallback reason alone cannot distinguish a 503 from a transport error.
		if statusErr := verifySystemOneMockStatus(ctx, client, mock, len(prior), tc.status); statusErr != nil {
			return fmt.Errorf("%s: verify mock HTTP %d: %w", tc.marker, tc.status, statusErr)
		}
		before = after
	}
	return nil
}

type selectorMetrics struct{ modelruntime.Metrics }

func systemOneSelectorMetrics(ctx context.Context, session *fixtures.ServiceSession) (selectorMetrics, error) {
	raw, err := fetchMetrics(ctx, session)
	if err != nil {
		return selectorMetrics{}, err
	}
	metrics, err := modelruntime.ParseMetrics(raw)
	if err != nil {
		return selectorMetrics{}, fmt.Errorf("parse selector metrics: %w", err)
	}
	return selectorMetrics{metrics}, nil
}

func (m selectorMetrics) requests(outcome string) float64 {
	labels := map[string]string{"deployment": "selector-runtime"}
	if outcome != "" {
		labels["outcome"] = outcome
	}
	return m.Sum(modelruntime.RouterRequestsMetric, labels)
}

func (m selectorMetrics) fallbacks() float64 {
	return m.Sum("llm_model_selection_fallback_total", map[string]string{
		"method":   "systemone",
		"decision": systemOneSelectorDecision,
		"reason":   "selector_invocation_failed",
	})
}

// This profile has a single mock replica and only this decision calls System One.
// Count just its access log entries, excluding health probes and chat completions.
var systemOneAccessLog = regexp.MustCompile(`"POST /v1/systemone HTTP/[0-9.]+" ([0-9]{3})\b`)

func systemOneMockStatuses(ctx context.Context, client *kubernetes.Clientset, pod string) ([]string, error) {
	logs, err := client.CoreV1().Pods("default").GetLogs(pod, &corev1.PodLogOptions{Container: "provider-mocker"}).DoRaw(ctx)
	if err != nil {
		return nil, fmt.Errorf("read provider-mocker logs: %w", err)
	}
	var statuses []string
	for _, match := range systemOneAccessLog.FindAllSubmatch(logs, -1) {
		statuses = append(statuses, string(match[1]))
	}
	return statuses, nil
}

func verifySystemOneMockStatus(ctx context.Context, client *kubernetes.Clientset, pod string, before, want int) error {
	// The access log can become visible shortly after the router responds.
	return wait.PollUntilContextTimeout(ctx, 500*time.Millisecond, 5*time.Second, true, func(ctx context.Context) (bool, error) {
		statuses, err := systemOneMockStatuses(ctx, client, pod)
		if err != nil {
			return false, err
		}
		if len(statuses) == before {
			return false, nil
		}
		if len(statuses) != before+1 {
			return false, fmt.Errorf("mock POST /v1/systemone count changed from %d to %d, want one new response", before, len(statuses))
		}
		if got := statuses[before]; got != strconv.Itoa(want) {
			return false, fmt.Errorf("mock POST /v1/systemone returned HTTP %s, want %d", got, want)
		}
		return true, nil
	})
}
