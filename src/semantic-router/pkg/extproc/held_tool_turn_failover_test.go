package extproc

import (
	"encoding/json"
	"net/http"
	"regexp"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// flakyTurnMarker in the last message makes flaky-model answer an empty 500,
// as a gateway's top model failed one tool turn of a held loop.
const flakyTurnMarker = "__flaky_turn__"

const heldLadderModels = `    - name: flaky-msg
      provider_model_id: flaky-model
      api_format: messages
      backend_refs: [{name: fake-flaky-msg, endpoint: BACKEND, protocol: http, provider: anthropic}]
    - name: astra-msg
      provider_model_id: astra-model
      api_format: messages
      backend_refs: [{name: fake-astra-msg, endpoint: BACKEND, protocol: http, provider: anthropic}]
    - name: mid-msg
      provider_model_id: mid-model
      api_format: messages
      backend_refs: [{name: fake-mid-msg, endpoint: BACKEND, protocol: http, provider: anthropic}]
    - name: late-model
      provider_model_id: late-model
      api_format: openai
      backend_refs: [{name: fake-late, endpoint: BACKEND, protocol: http, provider: vllm}]
`

const heldLadderSignals = `        - {name: toptask, operator: OR, keywords: ["TOPTASK"], case_sensitive: true}
        - {name: keepgoing, operator: OR, keywords: ["KEEPGOING"], case_sensitive: true}
        - {name: latefirst, operator: OR, keywords: ["LATEFIRST"], case_sensitive: true}
        - {name: latecandidate, operator: OR, keywords: ["LATECANDIDATE"], case_sensitive: true}
`

// heldLadderDecisions: an instruction routed to the ladder's top model, a
// keep along a ladder whose top rung has a second model, and models that
// start late beside a model with a first-byte timeout.
const heldLadderDecisions = `      - name: toptask
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: toptask}]}
        modelRefs: [{model: flaky-msg}]
      - name: keepladder
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: keepgoing}]}
        modelRefs:
          - {model: plain-msg}
          - {model: mid-msg, rung: 1}
          - {model: flaky-msg, rung: 2}
          - {model: astra-msg, rung: 2}
        retention: {move: keep}
        fallback: {enabled: true, max_attempts: 4, retryable_status_codes: [429, 500, 502, 503, 504]}
      - name: latefirst
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: latefirst}]}
        modelRefs: [{model: late-model}, {model: stall-model}]
        fallback: {enabled: true, max_attempts: 2}
      - name: latecandidate
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: latecandidate}]}
        modelRefs: [{model: fail-model}, {model: late-model}, {model: stall-model}]
        fallback: {enabled: true, max_attempts: 3}
`

// servedBackendAddress is the fake backend's address the harness wrote into
// its config before applying edits.
func servedBackendAddress(cfg string) string {
	return regexp.MustCompile(`endpoint: (127\.0\.0\.1:\d+)`).FindStringSubmatch(cfg)[1]
}

// withHeldLadder adds the models, rules and decisions above, and holds the
// decision of a session's instruction on its tool turns.
func withHeldLadder(cfg string) string {
	cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(heldLadderModels, "BACKEND", servedBackendAddress(cfg))+"entrypoints:\n", 1)
	cfg = strings.Replace(cfg, "    decisions:\n      - name: block\n", heldLadderSignals+"    decisions:\n"+heldLadderDecisions+"      - name: block\n", 1)
	return strings.Replace(cfg, "protection: {enabled: true, scope: session}", "protection: {enabled: true, scope: session, hold_decision_on_tool_turns: true}", 1)
}

// An instruction kept on a ladder's top model, whose first tool turn that
// model answers with an empty 500: the held turn fails over to the other
// model of the top rung, not up the ladder from its bottom, and the session
// still holds the top model, which the next tool turn goes to first.
func TestAHeldToolTurnFailsOverWithinItsRung(t *testing.T) {
	h := newServedModelHarness(t, withHeldLadder)
	session := routing.HeaderField{Name: "x-claude-code-session-id", Value: "held-ladder"}
	send := func(messages []map[string]any) servedCall {
		body, err := json.Marshal(map[string]any{"model": "vllm-sr/auto", "max_tokens": 50, "messages": messages})
		require.NoError(t, err)
		return h.send(t, "/v1/messages", string(body), session)
	}
	history := []map[string]any{agentUserText("TOPTASK plan the migration")}
	require.Equal(t, []string{"flaky-model"}, send(history).called)

	history = append(history, agentAssistantText("Here is the plan."), agentUserText("KEEPGOING continue"))
	kept := send(history)
	require.Equal(t, []string{"flaky-model"}, kept.called)
	require.Equal(t, "keepladder", kept.record.Decision)

	history = append(history, agentToolCall("t1", "Read"), agentToolResult("t1", flakyTurnMarker))
	held := send(history)
	require.Equal(t, http.StatusOK, held.status)
	require.Equal(t, []string{"flaky-model", "astra-model"}, held.called, "the held turn fails over within its rung")
	require.Equal(t, "astra-msg", held.record.SelectedModel)

	history = append(history, agentToolCall("t2", "Grep"), agentToolResult("t2", "3 matches"))
	require.Equal(t, []string{"flaky-model"}, send(history).called, "the session still holds the model the turn was held on")
}

// A model's first_byte_timeout bounds that model's calls only: the other
// models of its decision, as the primary or as a fallback candidate, start
// their answers when they do.
func TestAModelsFirstByteTimeoutStaysOnItsModel(t *testing.T) {
	h := newServedModelHarness(t, withHeldLadder)
	for _, tc := range []struct {
		text   string
		called []string
	}{
		{"LATEFIRST question", []string{"late-model"}},
		{"LATECANDIDATE question", []string{"fail-model", "late-model"}},
	} {
		answer := h.send(t, "/v1/chat/completions", streamedQuestion(tc.text))
		require.Equal(t, http.StatusOK, answer.status, tc.text)
		require.Equal(t, tc.called, answer.called, tc.text)
		require.Contains(t, string(answer.body), "ok from late-model", tc.text)
	}
}
