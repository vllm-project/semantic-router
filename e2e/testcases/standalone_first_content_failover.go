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

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("standalone-first-content-failover", pkgtestcases.TestCase{
		Description: "A model whose stream opens with its role and then stalls falls over to the next model within its first-byte timeout, and the client receives only that model's answer",
		Tags:        []string{"standalone", "gateway", "fallback", "streaming", "kubernetes"},
		Fn:          testStandaloneFirstContentFailover,
	})
}

const (
	standaloneStallRoute = "standalone_first_content_failover"
	standaloneStallQuery = "standalonestall Stream hello after a stalled model."
	// standaloneStallBound is above the stalling model's 3 s first-byte
	// timeout and far below provider-mocker's 60 s stall.
	standaloneStallBound = 20 * time.Second
)

func testStandaloneFirstContentFailover(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()
	body, err := json.Marshal(map[string]any{
		"model":    "vllm-sr/auto",
		"stream":   true,
		"messages": []map[string]string{{"role": "user", "content": standaloneStallQuery}},
	})
	if err != nil {
		return err
	}
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, session.URL("/v1/chat/completions"), bytes.NewReader(body))
	if err != nil {
		return err
	}
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Accept", "text/event-stream")
	start := time.Now()
	response, err := session.HTTPClient(90 * time.Second).Do(request)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		failure, _ := io.ReadAll(response.Body)
		return fmt.Errorf("streamed chat status %d: %s", response.StatusCode, truncateString(string(failure), 400))
	}
	decision, model := response.Header.Get("x-vsr-selected-decision"), response.Header.Get("x-vsr-selected-model")
	if decision != standaloneStallRoute || model != standaloneFallbackModel {
		return fmt.Errorf("decision %q model %q, want %q and %q", decision, model, standaloneStallRoute, standaloneFallbackModel)
	}
	content, chunks, err := readStandaloneStream(response.Body)
	if err != nil {
		return err
	}
	elapsed := time.Since(start)
	if elapsed > standaloneStallBound {
		return fmt.Errorf("the answer took %s: the stalled stream was not left within its first-byte timeout", elapsed)
	}
	var echo map[string]any
	if err = json.Unmarshal([]byte(content), &echo); err != nil || echo["mock"] != "provider-mocker" || echo["model"] != standaloneFallbackModel {
		return fmt.Errorf("the streamed answer is not provider-mocker's echo for %q: %s", standaloneFallbackModel, truncateString(content, 400))
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]any{"elapsed_ms": elapsed.Milliseconds(), "chunks": chunks})
	}
	return nil
}
