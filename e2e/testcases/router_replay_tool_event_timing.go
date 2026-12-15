package testcases

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

func init() {
	pkgtestcases.Register("router-replay-tool-event-timing", pkgtestcases.TestCase{
		Description: "A harness plugin's report of a tool call, posted to POST /api/v1/observability/tool-events, " +
			"replaces the gateway's window for that call in the run view, matched by session and tool call id",
		Tags: []string{"router-replay", "functional", "router-replay-api"},
		Fn:   testRouterReplayToolEventTiming,
	})
}

type replayRunToolTiming struct {
	ID           string     `json:"id"`
	TimingSource string     `json:"timing_source"`
	Status       string     `json:"status"`
	StartedAt    *time.Time `json:"started_at"`
	EndedAt      *time.Time `json:"ended_at"`
}

type replayRunTimingResponse struct {
	Calls []struct {
		ToolCalls []replayRunToolTiming `json:"tool_calls"`
	} `json:"calls"`
}

func testRouterReplayToolEventTiming(ctx context.Context, client *kubernetes.Clientset, opts pkgtestcases.TestCaseOptions) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return fmt.Errorf("open session: %w", err)
	}
	defer session.Close()
	apiSession, err := fixtures.OpenRouterAPISession(ctx, client, opts)
	if err != nil {
		return fmt.Errorf("open Router management API session: %w", err)
	}
	defer apiSession.Close()

	// A turn, and the request that carries the result of the tool call the
	// turn asked for: the run gives the call the gateway's window.
	sessionID := fmt.Sprintf("e2e_tool_timing_%d", time.Now().UnixNano())
	first := map[string]any{
		"model":    "vllm-sr/replay-first",
		"messages": []map[string]any{{"role": "user", "content": "What is the weather in the test city?"}},
	}
	response, err := sendProtocolMatrixRaw(ctx, session, "/v1/chat/completions", first, false, map[string]string{"x-session-id": sessionID})
	if err != nil {
		return fmt.Errorf("first turn: %w", err)
	}
	if response.StatusCode != http.StatusOK {
		return fmt.Errorf("first turn status %d", response.StatusCode)
	}
	if err = postReplayToolLoop(ctx, session, "vllm-sr/replay-first", sessionID, replayToolResultText); err != nil {
		return err
	}
	if _, err = awaitReplayRunTool(ctx, apiSession, sessionID, "gateway"); err != nil {
		return fmt.Errorf("before the report: %w", err)
	}

	started := time.Now().UTC().Add(-2 * time.Second).Truncate(time.Millisecond)
	ended := started.Add(1500 * time.Millisecond)
	report := map[string]any{
		"harness": "claude-code", "session_id": sessionID,
		"events": []map[string]any{{
			"tool_call_id": "call_weather", "tool": "get_weather", "status": "failed",
			"started_at": started.Format(time.RFC3339Nano), "ended_at": ended.Format(time.RFC3339Nano),
		}},
	}
	posted, err := fixtures.DoPOSTRequestWithHeaders(ctx, apiSession.HTTPClient(30*time.Second),
		apiSession.BaseURL()+"/api/v1/observability/tool-events", report,
		map[string]string{"Authorization": "Bearer " + routerReplayDetailToken})
	if err != nil {
		return fmt.Errorf("post tool events: %w", err)
	}
	if posted.StatusCode != http.StatusOK || strings.TrimSpace(string(posted.Body)) != `{"accepted":1}` {
		return fmt.Errorf("post tool events: status %d %s", posted.StatusCode, posted.Body)
	}

	tool, err := awaitReplayRunTool(ctx, apiSession, sessionID, "plugin")
	if err != nil {
		return fmt.Errorf("after the report: %w", err)
	}
	if tool.StartedAt == nil || !tool.StartedAt.Equal(started) || tool.EndedAt == nil || !tool.EndedAt.Equal(ended) {
		return fmt.Errorf("tool call times = %v to %v, want the reported %v to %v", tool.StartedAt, tool.EndedAt, started, ended)
	}
	if tool.Status != "failed" {
		return fmt.Errorf("tool call status = %q, want the reported failed over the gateway's succeeded", tool.Status)
	}
	return nil
}

// awaitReplayRunTool reads the session's run until its call_weather tool call
// has the timing source wanted.
func awaitReplayRunTool(
	ctx context.Context,
	apiSession *fixtures.ServiceSession,
	sessionID, source string,
) (replayRunToolTiming, error) {
	var lastErr error
	for attempt := 0; attempt < 15; attempt++ {
		if attempt > 0 {
			time.Sleep(2 * time.Second)
		}
		raw, err := doRouterReplayManagementGET(ctx, apiSession, "/api/v1/observability/replays/run?session_id="+url.QueryEscape(sessionID))
		if err != nil {
			lastErr = err
			continue
		}
		if raw.StatusCode != http.StatusOK {
			lastErr = fmt.Errorf("GET run status %d: %s", raw.StatusCode, raw.Body)
			continue
		}
		var run replayRunTimingResponse
		if err := json.Unmarshal(raw.Body, &run); err != nil {
			return replayRunToolTiming{}, fmt.Errorf("decode run: %w", err)
		}
		for _, call := range run.Calls {
			for _, tool := range call.ToolCalls {
				if tool.ID == "call_weather" && tool.TimingSource == source {
					return tool, nil
				}
			}
		}
		lastErr = fmt.Errorf("session %q has no call_weather tool call timed by %s yet: %s", sessionID, source, raw.Body)
	}
	return replayRunToolTiming{}, lastErr
}
