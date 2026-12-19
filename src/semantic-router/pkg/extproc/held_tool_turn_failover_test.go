package extproc

import (
	"encoding/json"
	"net/http"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// failingTurnMarker in the last message makes model answer an empty 500, as a
// gateway's top model failed one tool turn of a held loop.
func failingTurnMarker(model string) string {
	return "__fail_" + model + "__"
}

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
        - {name: topastra, operator: OR, keywords: ["TOPASTRA"], case_sensitive: true}
        - {name: keepsolo, operator: OR, keywords: ["KEEPSOLO"], case_sensitive: true}
`

// heldLadderDecisions: instructions routed to the top models, a keep along a
// ladder whose top rung has a second model, a keep along a ladder whose top
// models sit alone on their rungs, and models that start late beside a model
// with a first-byte timeout.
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
      - name: topastra
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: topastra}]}
        modelRefs: [{model: astra-msg}]
      - name: keepsolo
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: keepsolo}]}
        modelRefs:
          - {model: plain-msg}
          - {model: mid-msg, rung: 1}
          - {model: flaky-msg, rung: 2}
          - {model: astra-msg, rung: 3}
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
// model of the top rung, not up the ladder from its bottom; the rest of the
// instruction stays on that model, and the next instruction is kept on the
// top model again.
func TestAHeldToolTurnFailsOverWithinItsRung(t *testing.T) {
	send, history := keptOnTheTopRung(t)
	history = append(history, agentToolCall("t1", "Read"), agentToolResult("t1", failingTurnMarker("flaky-model")))
	held := send(history)
	require.Equal(t, http.StatusOK, held.status)
	require.Equal(t, []string{"flaky-model", "astra-model"}, held.called, "the held turn fails over within its rung")
	require.Equal(t, "astra-msg", held.record.SelectedModel)

	for _, id := range []string{"t2", "t3"} {
		history = append(history, agentToolCall(id, "Grep"), agentToolResult(id, "3 matches"))
		require.Equal(t, []string{"astra-model"}, send(history).called, "tool turn %s stays on the model that answered", id)
	}

	history = append(history, agentAssistantText("Done."), agentUserText("KEEPGOING with the tests"))
	next := send(history)
	require.Equal(t, []string{"flaky-model"}, next.called, "the next instruction starts from the model the last one was held on")
	require.Equal(t, "keepladder", next.record.Decision)
}

// A second failover in the same instruction moves the rest of it again, and
// the next instruction still starts from the model the instruction was first
// held on.
func TestASecondFailoverKeepsTheInstructionsHeldModel(t *testing.T) {
	send, history := keptOnTheTopRung(t)
	for _, turn := range []struct {
		id, result string
		called     []string
	}{
		{"t1", failingTurnMarker("flaky-model"), []string{"flaky-model", "astra-model"}},
		{"t2", failingTurnMarker("astra-model"), []string{"astra-model", "flaky-model"}},
		{"t3", "3 matches", []string{"flaky-model"}},
	} {
		history = append(history, agentToolCall(turn.id, "Grep"), agentToolResult(turn.id, turn.result))
		require.Equal(t, turn.called, send(history).called, "tool turn %s", turn.id)
	}
	history = append(history, agentAssistantText("Done."), agentUserText("KEEPGOING with the tests"))
	require.Equal(t, []string{"flaky-model"}, send(history).called)
}

// A side request of the session, such as a title request, has a protection
// owner of its own: between the main loop's tool turns it neither restores
// the model the loop was held on nor takes the loop's failover note.
func TestASideRequestLeavesTheMainLoopsFailover(t *testing.T) {
	send, history := keptOnTheTopRung(t)
	history = append(history, agentToolCall("t1", "Read"), agentToolResult("t1", failingTurnMarker("flaky-model")))
	require.Equal(t, []string{"flaky-model", "astra-model"}, send(history).called)

	side := send([]map[string]any{agentUserText("TOPASTRA write a five-word title for this session")},
		routing.HeaderField{Name: "x-claude-code-request-class", Value: "auxiliary"})
	require.Equal(t, []string{"astra-model"}, side.called)

	history = append(history, agentToolCall("t2", "Grep"), agentToolResult("t2", "3 matches"))
	require.Equal(t, []string{"astra-model"}, send(history).called, "the loop stays on the model that answered its failed turn")
	history = append(history, agentAssistantText("Done."), agentUserText("KEEPGOING with the tests"))
	require.Equal(t, []string{"flaky-model"}, send(history).called, "the next instruction still starts from the model the last one was held on")
}

// A fallback that answers an instruction's request after the session's next
// instruction was decided leaves that decision's model, even the same model,
// and notes no failover that a later request could restore.
func TestALateFallbackLeavesANewerDecision(t *testing.T) {
	for _, newer := range []string{"top-c", "top-a"} {
		sessiontelemetry.ResetRouterSessionMemoryForTesting()
		resetHeldFailoversForTesting()
		now := time.Now()
		owner := sessiontelemetry.SessionDecisionParams{SessionID: "owner", UserID: "u", SelectedModel: "top-a", DecisionTurn: 1, Timestamp: now}
		sessiontelemetry.RecordSessionDecision(owner)
		sessiontelemetry.RecordSessionDecision(sessiontelemetry.SessionDecisionParams{
			SessionID: "owner", UserID: "u", SelectedModel: newer, TurnIndex: 2, DecisionTurn: 3, UserTurn: true, Timestamp: now,
		})

		r := &OpenAIRouter{}
		ctx := &RequestContext{committedSessionDecision: &owner, toolTurnHold: &toolTurnHold{candidate: config.ModelRef{Model: "top-a"}}}
		r.recordServedFallback(ctx, &fallbackCandidate{model: "top-b", ref: &config.ModelRef{Model: "top-b"}, dispatch: &providerDispatch{}})

		snapshot, _ := sessiontelemetry.GetRouterSessionSnapshot("owner", now)
		require.Equal(t, newer, snapshot.CurrentModel, "newer decision on %s", newer)
		_, noted := readHeldFailover(heldFailoverKey("owner"), time.Hour, now)
		require.False(t, noted, "a late fallback notes no failover (newer decision on %s)", newer)
	}
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	resetHeldFailoversForTesting()
}

// keptOnTheTopRung starts a Claude Code session whose instruction is kept on
// the ladder's top model and returns its sender and history.
func keptOnTheTopRung(t *testing.T) (func([]map[string]any, ...routing.HeaderField) servedCall, []map[string]any) {
	t.Helper()
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	h := newServedModelHarness(t, withHeldLadder)
	session := routing.HeaderField{Name: "x-claude-code-session-id", Value: "held-ladder"}
	send := func(messages []map[string]any, extra ...routing.HeaderField) servedCall {
		body, err := json.Marshal(map[string]any{"model": "vllm-sr/auto", "max_tokens": 50, "messages": messages})
		require.NoError(t, err)
		return h.send(t, "/v1/messages", string(body), append([]routing.HeaderField{session}, extra...)...)
	}
	history := []map[string]any{agentUserText("TOPTASK plan the migration")}
	require.Equal(t, []string{"flaky-model"}, send(history).called)
	history = append(history, agentAssistantText("Here is the plan."), agentUserText("KEEPGOING continue"))
	kept := send(history)
	require.Equal(t, []string{"flaky-model"}, kept.called)
	require.Equal(t, "keepladder", kept.record.Decision)
	return send, history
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

// Bench's second smoke: the ladder's top model sits alone on its rung, below a
// model alone on its own rung. A held tool turn it fails goes to the rung
// above, not down the ladder; the rest of the instruction stays there, and the
// next instruction is kept on the top model again.
func TestAModelAloneOnItsRungFailsOverToTheRungAbove(t *testing.T) {
	send, history := soloLadderSession(t, "TOPTASK", "flaky-model")
	history = append(history, agentUserText("KEEPSOLO continue"))
	kept := send(history)
	require.Equal(t, []string{"flaky-model"}, kept.called)
	require.Equal(t, "keepsolo", kept.record.Decision)
	history = append(history, agentToolCall("t1", "Read"), agentToolResult("t1", failingTurnMarker("flaky-model")))
	require.Equal(t, []string{"flaky-model", "astra-model"}, send(history).called)
	history = append(history, agentToolCall("t2", "Grep"), agentToolResult("t2", "3 matches"))
	require.Equal(t, []string{"astra-model"}, send(history).called, "the rest of the instruction stays on the model that answered")
	history = append(history, agentAssistantText("Done."), agentUserText("KEEPSOLO with the tests"))
	require.Equal(t, []string{"flaky-model"}, send(history).called, "the next instruction is kept on the model it was held on")
}

// A model alone on the ladder's top rung has no rung above, so it fails over
// to the rung below.
func TestAModelAloneOnTheTopRungFailsOverToTheRungBelow(t *testing.T) {
	send, history := soloLadderSession(t, "TOPASTRA", "astra-model")
	history = append(history, agentUserText("KEEPSOLO continue"))
	require.Equal(t, []string{"astra-model"}, send(history).called)
	history = append(history, agentToolCall("t1", "Read"), agentToolResult("t1", failingTurnMarker("astra-model")))
	require.Equal(t, []string{"astra-model", "flaky-model"}, send(history).called)
}

// A kept request whose model, alone on its rung, fails moves its instruction
// to the rung above, and the next instruction is kept on its model again.
func TestAKeptRequestsFailoverHoldsOnlyItsInstruction(t *testing.T) {
	send, history := soloLadderSession(t, "TOPTASK", "flaky-model")
	history = append(history, agentUserText("KEEPSOLO continue "+failingTurnMarker("flaky-model")))
	require.Equal(t, []string{"flaky-model", "astra-model"}, send(history).called)
	history = append(history, agentToolCall("t1", "Grep"), agentToolResult("t1", "3 matches"))
	require.Equal(t, []string{"astra-model"}, send(history).called, "the rest of the instruction stays on the model that answered")
	history = append(history, agentAssistantText("Done."), agentUserText("KEEPSOLO with the tests"))
	require.Equal(t, []string{"flaky-model"}, send(history).called, "the next instruction is kept on the model the last one was kept on")
}

// soloLadderSession starts a Claude Code session with an instruction routed to
// model and returns its sender and history.
func soloLadderSession(t *testing.T, instruction, model string) (func([]map[string]any) servedCall, []map[string]any) {
	t.Helper()
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	h := newServedModelHarness(t, withHeldLadder)
	session := routing.HeaderField{Name: "x-claude-code-session-id", Value: "solo-ladder"}
	send := func(messages []map[string]any) servedCall {
		body, err := json.Marshal(map[string]any{"model": "vllm-sr/auto", "max_tokens": 50, "messages": messages})
		require.NoError(t, err)
		return h.send(t, "/v1/messages", string(body), session)
	}
	history := []map[string]any{agentUserText(instruction + " plan the migration")}
	require.Equal(t, []string{model}, send(history).called)
	return send, append(history, agentAssistantText("Here is the plan."))
}

// A Codex instruction kept on the ladder's top model, whose tool turn that
// model fails, holds the model that answered for the rest of it. When Codex
// then compacts in the middle of the turn, its history counts other turns:
// the request that goes on from its summary, and the tool turn after it,
// still hold the model that answered, and the next instruction starts again
// from the model the instruction was held on.
func TestACodexTurnAfterItsCompactionKeepsTheModelThatAnswered(t *testing.T) {
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	h := newServedModelHarness(t, withHeldLadder)
	thread := []routing.HeaderField{{Name: "session-id", Value: codexThread}, {Name: "thread-id", Value: codexThread}}
	send := func(input []map[string]any, tools bool) servedCall {
		body := map[string]any{"model": "vllm-sr/auto", "instructions": "You are Codex, a coding agent.", "input": input, "store": false}
		if tools {
			body["tools"] = []map[string]any{{"type": "function", "name": "exec_command", "parameters": map[string]any{"type": "object"}}}
		}
		raw, err := json.Marshal(body)
		require.NoError(t, err)
		return h.send(t, "/v1/responses", string(raw), thread...)
	}
	kept := []map[string]any{codexMessage("user", codexEnvironmentContext), codexMessage("user", "TOPTASK plan the migration")}
	history := slices.Clone(kept)
	require.Equal(t, []string{"flaky-model"}, send(history, true).called)
	kept = append(kept, codexMessage("user", "KEEPGOING continue"))
	history = append(history, codexMessage("assistant", "Here is the plan."), kept[len(kept)-1])
	require.Equal(t, []string{"flaky-model"}, send(history, true).called)
	history = append(history, codexShell("call_1", "cat cache.go", failingTurnMarker("flaky-model"))...)
	require.Equal(t, []string{"flaky-model", "astra-model"}, send(history, true).called, "the held turn fails over within its rung")

	checkpoint := codexMessage("user", codexCompactionPrompt+" Create a handoff summary for another LLM that will resume the task.")
	send(append(history, checkpoint), false)

	compacted := append(slices.Clone(kept), codexMessage("user", codexSummary))
	continued := send(compacted, true)
	require.Equal(t, http.StatusOK, continued.status)
	require.Equal(t, []string{"astra-model"}, continued.called, "the request that goes on from the summary left the model that answered")
	require.Equal(t, "keepladder", continued.record.Decision)
	compacted = append(compacted, codexShell("call_2", "go test ./...", "ok")...)
	require.Equal(t, []string{"astra-model"}, send(compacted, true).called, "the tool turn after the compaction left the model that answered")
	compacted = append(compacted, codexMessage("assistant", "Done."), codexMessage("user", "KEEPGOING with the tests"))
	require.Equal(t, []string{"flaky-model"}, send(compacted, true).called, "the next instruction starts from the model the instruction was held on")
}
