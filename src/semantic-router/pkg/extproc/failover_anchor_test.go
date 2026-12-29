package extproc

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
)

const anchorSignals = `        - {name: anchortask, operator: OR, keywords: ["ANCHORTASK"], case_sensitive: true}
`

// anchorDecision routes an instruction afresh to flaky-msg, with astra-msg,
// on another backend, as its fallback for an empty 500.
const anchorDecision = `      - name: anchortask
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: anchortask}]}
        modelRefs: [{model: flaky-msg}, {model: astra-msg}]
        fallback: {enabled: true, max_attempts: 3, retryable_status_codes: [500, 502, 503]}
`

// withAnchorLadder adds the decision above and holds a session's instruction
// on its tool turns, with the session policy's failover on or off.
func withAnchorLadder(failover bool) func(string) string {
	return func(cfg string) string {
		cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(heldLadderModels, "BACKEND", servedBackendAddress(cfg))+"entrypoints:\n", 1)
		cfg = strings.Replace(cfg, "    decisions:\n      - name: block\n", anchorSignals+"    decisions:\n"+anchorDecision+"      - name: block\n", 1)
		protection := "protection: {enabled: true, scope: session, hold_decision_on_tool_turns: true}"
		if failover {
			protection = "protection: {enabled: true, scope: session, hold_decision_on_tool_turns: true, session_policy: {enabled: true, failover: {enabled: true}}}"
		}
		return strings.Replace(cfg, "protection: {enabled: true, scope: session}", protection, 1)
	}
}

// anchorSession starts a Claude Code session on the ladder above and returns
// its sender.
func anchorSession(t *testing.T, failover bool) func([]map[string]any) servedCall {
	t.Helper()
	return anchorSessionOn(t, withAnchorLadder(failover))
}

// anchorSessionOn is anchorSession on the config configure writes.
func anchorSessionOn(t *testing.T, configure func(string) string) func([]map[string]any) servedCall {
	t.Helper()
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	h := newServedModelHarness(t, configure)
	session := routing.HeaderField{Name: "x-claude-code-session-id", Value: t.Name()}
	return func(messages []map[string]any) servedCall {
		body, err := json.Marshal(map[string]any{"model": "vllm-sr/auto", "max_tokens": 50, "messages": messages})
		require.NoError(t, err)
		return h.send(t, "/v1/messages", string(body), session)
	}
}

// fallbackOutcome is the fallback outcome a request's Replay record carries.
func fallbackOutcome(t *testing.T, record routerreplay.RoutingRecord) map[string]string {
	t.Helper()
	for _, outcome := range record.Outcomes {
		if outcome.Source == fallbackOutcomeSource {
			return outcome.Metadata
		}
	}
	t.Fatalf("record %s has no fallback outcome", record.ID)
	return nil
}

// fakeFailoverClock sets the failover's clock for the test.
func fakeFailoverClock(t *testing.T) func(time.Duration) {
	t.Helper()
	var mu sync.Mutex
	now := time.Now()
	failoverNow = func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return now
	}
	t.Cleanup(func() { failoverNow = time.Now })
	return func(by time.Duration) {
		mu.Lock()
		defer mu.Unlock()
		now = now.Add(by)
	}
}

// An instruction routed afresh to a model that answers an empty 500 is
// served by its fallback, keeps that model for its tool turns, and returns
// to the model it was routed to at its next instruction: a fallback-served
// turn notes its anchor, not only a held or moved one. Without the session
// policy's failover there is no cool-down to wait for.
func TestAFallbackServedInstructionReturnsToItsAnchor(t *testing.T) {
	send := anchorSession(t, false)
	history := []map[string]any{agentUserText("ANCHORTASK plan the cache " + failingTurnMarker("flaky-model"))}
	served := send(history)
	require.Equal(t, http.StatusOK, served.status)
	require.Equal(t, []string{"flaky-model", "astra-model"}, served.called, "no retry without the failover")
	require.Equal(t, "astra-msg", served.record.SelectedModel)
	outcome := fallbackOutcome(t, served.record)
	require.Equal(t, "flaky-msg", outcome["anchor_model"])
	require.Equal(t, "astra-msg", outcome["served_by_fallback"])

	history = append(history, agentToolCall("t1", "Read"), agentToolResult("t1", "the file"))
	require.Equal(t, []string{"astra-model"}, send(history).called, "the instruction's tool turn stays on the model that answered")

	history = append(history, agentAssistantText("Done."), agentUserText("ANCHORTASK add the tests"))
	next := send(history)
	require.Equal(t, []string{"flaky-model"}, next.called, "the next instruction returns to its anchor")
	require.Equal(t, replaySessionActionRestoreAnchor, next.record.RouteDiagnostics.SessionAction)
	require.Equal(t, anchorRestoredNewInstruction, next.record.RouteDiagnostics.SessionReason)
}

// Under the failover, the routed model's empty 500 gets one retry on the same
// model before the fallback. The session keeps off the model's vendor for a
// minute after a first error: an instruction inside that minute stays where
// the fallback served it, and the next one after it returns to the anchor.
// A second error within ten minutes keeps it off for the full cool-down.
func TestTheFailoverReturnsToItsAnchorAfterAnEscalatingCooldown(t *testing.T) {
	advance := fakeFailoverClock(t)
	send := anchorSession(t, true)
	history := []map[string]any{agentUserText("ANCHORTASK plan the cache " + failingTurnMarker("flaky-model"))}
	served := send(history)
	require.Equal(t, []string{"flaky-model", "flaky-model", "astra-model"}, served.called, "one retry of the routed model, then the fallback")
	require.Equal(t, "astra-msg", served.record.SelectedModel)
	outcome := fallbackOutcome(t, served.record)
	require.Equal(t, "true", outcome["retry_same_model"])
	require.Equal(t, "flaky-msg", outcome["anchor_model"])
	require.Equal(t, sessionpolicy.ShortCooldown, avoidedCooldown(t, outcome), "a first error keeps the session off the vendor for a minute")

	history = append(history, agentToolCall("t1", "Read"), agentToolResult("t1", "the file"))
	require.Equal(t, []string{"astra-model"}, send(history).called)

	advance(30 * time.Second)
	history = append(history, agentAssistantText("Done."), agentUserText("ANCHORTASK add the tests"))
	cooling := send(history)
	require.Equal(t, []string{"astra-model"}, cooling.called, "inside the cool-down the session stays on the fallback")
	require.Equal(t, replaySessionReasonAnchorCoolingDown, cooling.record.RouteDiagnostics.SessionReason)

	advance(time.Minute)
	history = append(history, agentAssistantText("Done."), agentUserText("ANCHORTASK document it"))
	restored := send(history)
	require.Equal(t, []string{"flaky-model"}, restored.called, "after the cool-down the next instruction returns to its anchor")
	require.Equal(t, replaySessionActionRestoreAnchor, restored.record.RouteDiagnostics.SessionAction)
	require.Equal(t, anchorRestoredVendorCooledDown, restored.record.RouteDiagnostics.SessionReason)

	history = append(history, agentAssistantText("Done."), agentUserText("ANCHORTASK release it "+failingTurnMarker("flaky-model")))
	again := send(history)
	require.Equal(t, []string{"flaky-model", "flaky-model", "astra-model"}, again.called)
	require.Equal(t, 10*time.Minute, avoidedCooldown(t, fallbackOutcome(t, again.record)), "a second error within ten minutes keeps the session off for the full cool-down")
}

// A decision allowed one attempt per candidate still reaches its other
// candidate when the retry of the routed model fails too: the retry spends
// none of max_attempts.
func TestAFailedRetryStillFallsBackWithOneAttemptPerCandidate(t *testing.T) {
	send := anchorSessionOn(t, func(cfg string) string {
		cfg = withAnchorLadder(true)(cfg)
		require.Contains(t, cfg, "max_attempts: 3, retryable")
		return strings.Replace(cfg, "max_attempts: 3, retryable", "max_attempts: 2, retryable", 1)
	})
	served := send([]map[string]any{agentUserText("ANCHORTASK plan the cache " + failingTurnMarker("flaky-model"))})
	require.Equal(t, http.StatusOK, served.status)
	require.Equal(t, []string{"flaky-model", "flaky-model", "astra-model"}, served.called, "one retry of the routed model, then the other candidate")
	require.Equal(t, "astra-msg", served.record.SelectedModel)
	require.Equal(t, "true", fallbackOutcome(t, served.record)["retry_same_model"])
}

// A retry of the routed model that answers serves the request from the model
// it was routed to: no fallback took the session, so it notes no anchor and
// keeps off no vendor.
func TestARetryThatAnswersKeepsTheSessionOnItsModel(t *testing.T) {
	send := anchorSession(t, true)
	history := []map[string]any{agentUserText("ANCHORTASK plan the cache " + failingOnceMarker("flaky-model"))}
	served := send(history)
	require.Equal(t, http.StatusOK, served.status)
	require.Equal(t, []string{"flaky-model", "flaky-model"}, served.called)
	require.Equal(t, "flaky-msg", served.record.SelectedModel)
	outcome := fallbackOutcome(t, served.record)
	require.Equal(t, "true", outcome["retry_same_model"])
	require.NotContains(t, outcome, "anchor_model")
	require.NotContains(t, outcome, "avoided")

	history = append(history, agentAssistantText("Here is the plan."), agentUserText("ANCHORTASK add the tests"))
	require.Equal(t, []string{"flaky-model"}, send(history).called, "the next instruction stays on the model")
}

// The response-phase chain retries the routed model's 500 once too: a retry
// that answers serves the request, and one that fails falls back, also when
// the policy allows one attempt per candidate.
func TestTheResponsePhaseRetriesTheRoutedModelOnce(t *testing.T) {
	for _, tc := range []struct {
		name        string
		maxAttempts int
		status      int
		bodyComes   bool          // after the status
		took        time.Duration // before the call failed
		retryStatus int
		called      []string
		served      string
	}{
		{"the retry answers", 0, http.StatusInternalServerError, false, 0, http.StatusOK, []string{"model-primary"}, "model-primary"},
		{"the retry of a 503 answers", 0, http.StatusServiceUnavailable, true, 0, http.StatusOK, []string{"model-primary"}, "model-primary"},
		{"the retry fails", 0, http.StatusInternalServerError, false, 0, http.StatusInternalServerError, []string{"model-primary", "model-fallback-1"}, "model-fallback-1"},
		{"the retry fails with one attempt per candidate", 2, http.StatusInternalServerError, false, 0, http.StatusInternalServerError, []string{"model-primary", "model-fallback-1"}, "model-fallback-1"},
		{"the retry of a 500 with a body answers", 0, http.StatusInternalServerError, true, 0, http.StatusOK, []string{"model-primary"}, "model-primary"},
		{"a 504 gets none", 0, http.StatusGatewayTimeout, false, 0, http.StatusOK, []string{"model-fallback-1"}, "model-fallback-1"},
		{"a late 503 gets none", 0, http.StatusServiceUnavailable, true, sameModelRetryWithin + time.Second, http.StatusOK, []string{"model-fallback-1"}, "model-fallback-1"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			policy := fallback.DefaultEnabledPolicy()
			if tc.maxAttempts > 0 {
				policy.MaxAttempts = tc.maxAttempts
			}
			policy.RetryableStatusCodes = append(policy.RetryableStatusCodes, http.StatusInternalServerError)
			router, _ := setupFallbackTestRouter(t, policy)
			enabled := true
			router.Config.RouterLearning.Protection.SessionPolicy = &config.SessionPolicyConfig{
				Enabled: &enabled, Failover: config.SessionFailoverConfig{Enabled: &enabled},
			}
			ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
			ctx.VSRSelectedCandidate = &ctx.VSREligibleModelRefs[0]
			ctx.UpstreamStatusCode, ctx.ProcessingStartTime = tc.status, time.Now().Add(-tc.took)
			var called []string
			router.fallbackCaller = func(_ context.Context, model string, _ []byte, _ map[string]string) ([]byte, int, error) {
				called = append(called, model)
				if model == "model-primary" && tc.retryStatus != http.StatusOK {
					return nil, tc.retryStatus, nil
				}
				return []byte(`{"id":"c1","object":"chat.completion","created":1,"model":"` + model + `",
					"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],
					"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}`), http.StatusOK, nil
			}
			require.NotNil(t, router.maybeExecuteFallback(nil, !tc.bodyComes, ctx))
			require.Equal(t, tc.called, called)
			require.Equal(t, tc.served, ctx.FallbackRecord.SelectedModel)
			require.Equal(t, tc.called[0] == "model-primary", ctx.FallbackRecord.Attempts[1].RetrySameModel)
		})
	}
}

// Under the failover, a 504 skips the same-model retry, since its client has
// waited, and still keeps the session off the failed vendor.
func TestAFailoverSkipsSameModelRetryOn504(t *testing.T) {
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	h := newServedModelHarness(t, func(cfg string) string {
		return strings.Replace(cfg, "protection: {enabled: true, scope: session}",
			"protection: {enabled: true, scope: session, session_policy: {enabled: true, failover: {enabled: true}}}", 1)
	}, replacing(t, "modelRefs: [{model: fail-model}, {model: cheap-model}]\n        fallback: {enabled: true, max_attempts: 2}",
		"modelRefs: [{model: fail-model}, {model: cheap-model}]\n        fallback: {enabled: true, max_attempts: 2, retryable_status_codes: [504]}"))
	h.backend.answer = func(w http.ResponseWriter, _ *http.Request, request map[string]any) bool {
		if request["model"] != "fail-model" {
			return false
		}
		w.WriteHeader(http.StatusGatewayTimeout)
		_, _ = w.Write([]byte(`{"error":{"type":"timeout_error","message":"The request timed out while processing."}}`))
		return true
	}
	session := routing.HeaderField{Name: "x-claude-code-session-id", Value: t.Name()}
	body, err := json.Marshal(map[string]any{
		"model":      "vllm-sr/auto",
		"max_tokens": 50,
		"messages":   []map[string]any{agentUserText("FAILOVER plan the cache")},
	})
	require.NoError(t, err)

	served := h.send(t, "/v1/chat/completions", string(body), session)
	require.Equal(t, http.StatusOK, served.status)
	require.Equal(t, []string{"fail-model", "cheap-model"}, served.called, "a 504 goes straight to the fallback")
	require.Equal(t, "cheap-model", served.record.SelectedModel)
	outcome := fallbackOutcome(t, served.record)
	require.Equal(t, "fail-model", outcome["anchor_model"])
	require.Equal(t, "cheap-model", outcome["served_by_fallback"])
	require.NotContains(t, outcome, "retry_same_model")
	require.Equal(t, sessionpolicy.ShortCooldown, avoidedCooldown(t, outcome))
}

// avoidedCooldown is how long the failover kept the session off the vendor
// its fallback outcome names.
func avoidedCooldown(t *testing.T, outcome map[string]string) time.Duration {
	t.Helper()
	var avoided []sessionpolicy.Avoid
	require.NoError(t, json.Unmarshal([]byte(outcome["avoided"]), &avoided))
	require.Len(t, avoided, 1)
	return time.Duration(avoided[0].Until-avoided[0].At) * time.Second
}
