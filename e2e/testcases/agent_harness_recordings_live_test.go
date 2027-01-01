//go:build agent_harness_live

package testcases

import (
	"context"
	"net/http"
	"os"
	"testing"
	"time"
)

// Replays the recorded harness sessions against an already running Router
// that serves the agent-harnesses profile's config, such as a standalone
// Router on a development host:
// go test -tags agent_harness_live -run TestAgentHarnessRecordingsLive ./testcases
func TestAgentHarnessRecordingsLive(t *testing.T) {
	base := os.Getenv("HARNESS_E2E_INFERENCE_URL")
	if base == "" {
		t.Skip("set HARNESS_E2E_INFERENCE_URL to a gateway serving the agent-harnesses profile's config")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	results, err := runAgentHarnessRecordings(ctx, base, &http.Client{Timeout: time.Minute})
	for name, result := range results {
		t.Logf("%s: %s", name, result)
	}
	if err != nil {
		t.Fatal(err)
	}
}
