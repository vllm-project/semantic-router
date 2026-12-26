package testcases

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("metadata-routing", pkgtestcases.TestCase{
		Description: "Route from bounded caller metadata; a missing or non-matching value does not match",
		Tags:        []string{"signal-decision", "metadata", "routing"},
		Fn:          testMetadataRouting,
	})
}

const (
	metadataRoutingEntrypoint = "vllm-sr/metadata-policy"
	metadataRoutingRecipe     = "metadata-policy"
	metadataRoutingDecision   = "metadata_recipe_decision"
	metadataRoutingRule       = "canary_cohort"
)

// metadataRoutingCase is one request to the metadata-policy recipe, whose
// only rule (canary_cohort) matches metadata cohort equal to "canary".
type metadataRoutingCase struct {
	name        string
	metadata    map[string]string
	shouldMatch bool
}

// metadataRoutingCases pins the rule's boundary: equals is an exact,
// case-sensitive comparison of one key's value.
var metadataRoutingCases = []metadataRoutingCase{
	{name: "cohort-canary", metadata: map[string]string{"cohort": "canary"}, shouldMatch: true},
	{name: "cohort-value-case-differs", metadata: map[string]string{"cohort": "Canary"}},
	{name: "cohort-other-value", metadata: map[string]string{"cohort": "stable"}},
	{name: "value-under-other-key", metadata: map[string]string{"tier": "canary"}},
	{name: "no-metadata"},
}

func testMetadataRouting(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) error {
	localPort, stopPortForward, err := setupServiceConnection(ctx, client, opts)
	if err != nil {
		return err
	}
	defer stopPortForward()

	passed := 0
	var failures []string
	for _, tc := range metadataRoutingCases {
		if caseErr := runMetadataRoutingCase(ctx, localPort, tc); caseErr != nil {
			failures = append(failures, fmt.Sprintf("%s: %v", tc.name, caseErr))
			continue
		}
		passed++
		if opts.Verbose {
			fmt.Printf("[Test] metadata-routing %s passed\n", tc.name)
		}
	}
	fmt.Printf("[Test] metadata-routing: %d/%d cases passed\n", passed, len(metadataRoutingCases))
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{
			"total_tests":   len(metadataRoutingCases),
			"correct_tests": passed,
			"failed_tests":  len(failures),
			"metadata_key":  "cohort",
		})
	}
	if len(failures) > 0 {
		return fmt.Errorf("metadata routing failed %d/%d cases: %v", len(failures), len(metadataRoutingCases), failures)
	}
	return nil
}

// runMetadataRoutingCase sends one case and judges its response. A negative
// passes only when the trace is present and lists no metadata rule, so a
// response without routing details cannot pass as a non-match.
func runMetadataRoutingCase(ctx context.Context, localPort string, tc metadataRoutingCase) error {
	payload := map[string]interface{}{
		"model": metadataRoutingEntrypoint,
		"messages": []map[string]string{
			{"role": "user", "content": "route this request"},
		},
	}
	if tc.metadata != nil {
		payload["metadata"] = tc.metadata
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	request, err := http.NewRequestWithContext(
		ctx,
		http.MethodPost,
		fmt.Sprintf("http://localhost:%s%s", localPort, localChatCompletionsPath),
		bytes.NewReader(body),
	)
	if err != nil {
		return err
	}
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("x-vsr-debug", "true")
	response, err := (&http.Client{Timeout: 30 * time.Second}).Do(request)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		responseBody, _ := io.ReadAll(response.Body)
		return fmt.Errorf("HTTP %d: %s", response.StatusCode, responseBody)
	}
	if recipe := response.Header.Get("x-vsr-selected-recipe"); recipe != metadataRoutingRecipe {
		return fmt.Errorf("selected recipe = %q, want %s", recipe, metadataRoutingRecipe)
	}
	if len(routerTrace(response.Header)) == 0 {
		return fmt.Errorf("response carries no parseable %s", traceHeader)
	}
	decision := response.Header.Get("x-vsr-selected-decision")
	matched := matchedSignals(response.Header, "metadata")
	if tc.shouldMatch {
		if decision != metadataRoutingDecision || matched != metadataRoutingRule {
			return fmt.Errorf("decision = %q, matched metadata = %q; want %s, %s",
				decision, matched, metadataRoutingDecision, metadataRoutingRule)
		}
		return nil
	}
	if decision == metadataRoutingDecision || matched != "" {
		return fmt.Errorf("decision = %q, matched metadata = %q; want no metadata match", decision, matched)
	}
	return nil
}
