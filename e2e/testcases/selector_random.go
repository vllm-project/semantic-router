package testcases

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"

	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("selector-random", pkgtestcases.TestCase{
		Priority:    pkgtestcases.P0,
		Description: "Verify random selection respects context windows and rejects a pool below minimum_candidates",
		Tags:        []string{"selection", "random", "selector-conformance"},
		Fn:          testRandomSelector,
	})
}

func testRandomSelector(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	localPort, stop, err := setupServiceConnection(ctx, client, opts)
	if err != nil {
		return err
	}
	defer stop()

	// Stay well away from the 8- and 512-token window boundaries. Two
	// eligible models keep the first probe off the single-candidate path.
	const marker = "selector-random-contract"
	prompt := marker + strings.Repeat(" word", 64)
	response, err := sendLocalChatCompletion(ctx, localPort, "vllm-sr/auto", prompt, 30*time.Second)
	if err != nil {
		return fmt.Errorf("random eligible pool: %w", err)
	}
	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("random eligible pool: %s", formatUnexpectedChatCompletionStatus(response))
	}
	if got := response.Headers.Get("x-vsr-selected-decision"); got != "selector_random" {
		return fmt.Errorf("x-vsr-selected-decision=%q, want selector_random", got)
	}
	if got := traceValue(response.Headers, "algorithm"); got != "random" {
		return fmt.Errorf("x-vsr-trace algorithm=%q, want random", got)
	}
	model := response.Headers.Get("x-vsr-selected-model")
	if model != "random-medium" && model != "random-large" {
		return fmt.Errorf("x-vsr-selected-model=%q, want random-medium or random-large", model)
	}

	// Only random-large can serve this prompt. The decision still requires two.
	longPrompt := marker + strings.Repeat(" word", 2048)
	rejected, err := sendLocalChatCompletion(ctx, localPort, "vllm-sr/auto", longPrompt, 30*time.Second)
	if err != nil {
		return fmt.Errorf("random below minimum: %w", err)
	}
	if rejected.StatusCode != http.StatusBadRequest || rejected.Headers.Get("x-vsr-response-path") != "error" {
		return fmt.Errorf("random below minimum: want router HTTP 400, got %s", formatUnexpectedChatCompletionStatus(rejected))
	}
	var body struct {
		Error struct {
			Code string `json:"code"`
		} `json:"error"`
	}
	if err := json.Unmarshal(rejected.Body, &body); err != nil {
		return fmt.Errorf("random below minimum: %w", err)
	}
	if body.Error.Code != "context_length_exceeded" {
		return fmt.Errorf("random below minimum: error.code=%q, want context_length_exceeded", body.Error.Code)
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{"selected_model": model, "rejection_code": body.Error.Code})
	}
	return nil
}
