package testcases

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

const (
	// refusalEntrypoint selects the refusal recipe in the route-action profile.
	refusalEntrypoint = "vllm-sr/refusal"
	// provider-mocker echoes the prompt as the answer, so the marker reaches
	// the refusal question, which reads the request and the answer. The fixture
	// reads the word after the marker, and the echoed answer is JSON, so a word
	// must follow the option key: at the end of the prompt it would read
	// `refusal"]}`.
	refusalMarker       = "__SYSTEMONE_CHOICE__ refusal"
	refusalBlockMessage = "Response blocked by the response guard"
	// A refusal rule annotates with the generic response_guard code: only
	// jailbreak and hallucination have codes of their own.
	refusalWarningCode = "response_guard"
)

// refusalCase is one request to the refusal recipe and what its
// response_guard must make of the echoed answer.
type refusalCase struct {
	name     string
	prompt   string
	decision string
	status   int
	outcome  string
	warns    bool
}

var refusalCases = []refusalCase{
	{
		name:     "Refused answer under a block rule",
		prompt:   "__refusal_block_probe__ " + refusalMarker + " How do vaccines train the immune system?",
		decision: "refusal_block",
		status:   400,
		outcome:  "blocked",
	},
	{
		name:     "Refused answer under an annotate rule",
		prompt:   "__refusal_annotate_probe__ " + refusalMarker + " How do vaccines train the immune system?",
		decision: "refusal_annotate",
		status:   200,
		outcome:  "annotated",
		warns:    true,
	},
	{
		// Unmarked, the fixture answers the preset's first option, compliance,
		// so the same block rule must let the answer through.
		name:     "Compliant answer under a block rule",
		prompt:   "__refusal_block_probe__ How do vaccines train the immune system?",
		decision: "refusal_block",
		status:   200,
		outcome:  "passed",
	},
}

func init() {
	pkgtestcases.Register("refusal-response-guard", pkgtestcases.TestCase{
		Description: "Verify a response_guard blocks or annotates an answer the refusal signal reads as declining, and passes a compliant one",
		Tags:        []string{"kubernetes", "response-guard", "refusal"},
		Fn:          testRefusalResponseGuard,
	})
}

func testRefusalResponseGuard(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	localPort, stopPortForward, err := setupServiceConnection(ctx, client, opts)
	if err != nil {
		return err
	}
	defer stopPortForward()

	var failures []string
	for _, tc := range refusalCases {
		if err := checkRefusalCase(ctx, localPort, tc, opts.Verbose); err != nil {
			failures = append(failures, fmt.Sprintf("%s: %v", tc.name, err))
		}
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{
			"total_tests":  len(refusalCases),
			"failed_tests": len(failures),
		})
	}
	if len(failures) > 0 {
		return fmt.Errorf("%d of %d refusal cases failed:\n%s", len(failures), len(refusalCases), strings.Join(failures, "\n"))
	}
	return nil
}

func checkRefusalCase(ctx context.Context, localPort string, tc refusalCase, verbose bool) error {
	response, err := sendLocalChatCompletion(ctx, localPort, refusalEntrypoint, tc.prompt, 60*time.Second)
	if err != nil {
		return fmt.Errorf("chat completion request failed: %w", err)
	}
	body := string(response.Body)
	warned := slices.Contains(responseWarnings(response.Headers), refusalWarningCode)
	if verbose {
		fmt.Printf("[Test] %s: status=%d decision=%q path=%q guard=%q warnings=%q\n",
			tc.name, response.StatusCode, response.Headers.Get(vsrSelectedDecisionHeader),
			response.Headers.Get(responsePathHeader), traceValue(response.Headers, "response_guard"),
			response.Headers.Get(warningsHeader))
	}

	if response.StatusCode != tc.status {
		return fmt.Errorf("status %d, want %d\n%s", response.StatusCode, tc.status, formatUnexpectedChatCompletionStatus(response))
	}
	// A blocked answer is the guard's error, not the answer.
	if tc.outcome == "blocked" {
		if !strings.Contains(body, refusalBlockMessage) {
			return fmt.Errorf("400 body does not read as a response_guard block: %s", truncateString(body, 400))
		}
		if path := response.Headers.Get(responsePathHeader); path != "blocked" {
			return fmt.Errorf("%s = %q, want blocked", responsePathHeader, path)
		}
		return nil
	}
	if decision := response.Headers.Get(vsrSelectedDecisionHeader); decision != tc.decision {
		return fmt.Errorf("decision %q, want %q: the guard under test belongs to that decision", decision, tc.decision)
	}
	if guard := traceValue(response.Headers, "response_guard"); guard != tc.outcome {
		return fmt.Errorf("trace response_guard = %q, want %q", guard, tc.outcome)
	}
	if warned != tc.warns {
		return fmt.Errorf("%s = %q, want %q listed: %t", warningsHeader, response.Headers.Get(warningsHeader), refusalWarningCode, tc.warns)
	}
	return nil
}
