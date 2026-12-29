package extproc

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

const escalationSignals = `        - {name: midtask, operator: OR, keywords: ["MIDTASK"], case_sensitive: true}
        - {name: escalate, operator: OR, keywords: ["ESCALATE"], case_sensitive: true}
        - {name: toptwo, operator: OR, keywords: ["TOPTWO"], case_sensitive: true}
`

// escalationDecisions: instructions routed to the middle model, a move up a
// ladder whose top rung holds two models, and requests routed to those two
// models without a move. Neither fallback policy lists 500.
const escalationDecisions = `      - name: midtask
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: midtask}]}
        modelRefs: [{model: mid-msg}]
      - name: escalate
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: escalate}]}
        modelRefs:
          - {model: plain-msg}
          - {model: mid-msg, rung: 1}
          - {model: flaky-msg, rung: 2}
          - {model: astra-msg, rung: 2}
        retention: {move: up}
        fallback: {enabled: true, max_attempts: 3}
      - name: toptwo
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: toptwo}]}
        modelRefs: [{model: flaky-msg}, {model: astra-msg}]
        fallback: {enabled: true, max_attempts: 3}
`

func withEscalationLadder(cfg string) string {
	cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(heldLadderModels, "BACKEND", servedBackendAddress(cfg))+"entrypoints:\n", 1)
	return strings.Replace(cfg, "    decisions:\n      - name: block\n", escalationSignals+"    decisions:\n"+escalationDecisions+"      - name: block\n", 1)
}

func escalationSession(t *testing.T, changes ...func(*servedModelHarness)) func([]map[string]any) servedCall {
	t.Helper()
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	h := newServedModelHarness(t, withEscalationLadder)
	for _, change := range changes {
		change(h)
	}
	session := routing.HeaderField{Name: "x-claude-code-session-id", Value: "escalation"}
	return func(messages []map[string]any) servedCall {
		body, err := json.Marshal(map[string]any{"model": "vllm-sr/auto", "max_tokens": 50, "messages": messages})
		require.NoError(t, err)
		return h.send(t, "/v1/messages", string(body), session)
	}
}

// An instruction moved up its ladder to a rung whose first model answers an
// empty 500 fails over to the other model of that rung, though the fallback
// policy does not list 500: the escalation reaches the client as an answer,
// not as the top model's error.
func TestAnEscalationFailsOverWithinItsTargetRungOnAnEmpty500(t *testing.T) {
	send := escalationSession(t)
	history := []map[string]any{agentUserText("MIDTASK plan the migration")}
	require.Equal(t, []string{"mid-model"}, send(history).called)

	history = append(history, agentAssistantText("Here is the plan."), agentUserText("ESCALATE that is wrong "+failingTurnMarker("flaky-model")))
	moved := send(history)
	require.Equal(t, "escalate", moved.record.Decision)
	require.Equal(t, http.StatusOK, moved.status)
	require.Equal(t, []string{"flaky-model", "astra-model"}, moved.called, "the escalation fails over within its target rung")
	require.Equal(t, "astra-msg", moved.record.SelectedModel)
}

// Behind Envoy the Router calls the other models of the rung itself. One that fails
// too gives way to the next.
func TestAnEscalationFailsOverPastACandidateBehindEnvoy(t *testing.T) {
	send := escalationSession(t, func(h *servedModelHarness) {
		h.load(t, replacing(t, "          - {model: astra-msg, rung: 2}\n", "          - {model: astra-msg, rung: 2}\n          - {model: qwen-msg, rung: 2}\n"))
		h.engine = routing.NewEngine(h.router, routing.DefaultOptions)
	})
	history := []map[string]any{agentUserText("MIDTASK plan the migration")}
	require.Equal(t, []string{"mid-model"}, send(history).called)

	history = append(history, agentAssistantText("Here is the plan."), agentUserText("ESCALATE that is wrong "+failingTurnMarker("flaky-model")+failingTurnMarker("astra-model")))
	moved := send(history)
	require.Equal(t, http.StatusOK, moved.status)
	require.Equal(t, []string{"flaky-model", "astra-model", "qwen-msg"}, moved.called)
}

// The same empty 500 on a request that did not move up its ladder stays the
// policy's: 500 is not listed, so the request does not fall back.
func TestAnEmpty500WithoutAnEscalationFollowsThePolicy(t *testing.T) {
	send := escalationSession(t)
	direct := send([]map[string]any{agentUserText("TOPTWO review the change " + failingTurnMarker("flaky-model"))})
	require.Equal(t, "toptwo", direct.record.Decision)
	require.Equal(t, []string{"flaky-model"}, direct.called, "a request that did not escalate does not fall back on a 500 the policy does not list")
	require.Equal(t, http.StatusInternalServerError, direct.status)
}

// At Envoy's response-header phase the body of a failed escalation is still
// to come: a 4xx falls back on its emptiness only when the headers ended the
// stream or the body was read empty, so a provider's substantive 400 reaches
// the client.
func TestAnEscalationsUnreadErrorBodyIsNotAnEmptyOne(t *testing.T) {
	ctx := &RequestContext{ladderMove: headers.LadderMoveModelUp}
	for _, tc := range []struct {
		name     string
		status   int
		body     []byte
		bodyRead bool
		want     bool
	}{
		{"a 400 whose body is still to come", http.StatusBadRequest, nil, false, false},
		{"a 400 whose headers ended the stream", http.StatusBadRequest, nil, true, true},
		{"a 400 read with an error body", http.StatusBadRequest, []byte(`{"error":{"message":"bad tool schema"}}`), true, false},
		{"a 400 read with a blank body", http.StatusBadRequest, []byte(" \n"), true, true},
		{"a 500 whose body is still to come", http.StatusInternalServerError, nil, false, true},
	} {
		attempt := fallback.AttemptOutcome{StatusCode: tc.status}
		noteEscalationFailure(ctx, &attempt, tc.body, tc.bodyRead)
		require.Equal(t, tc.want, attempt.EscalationFailure, tc.name)
	}
}
