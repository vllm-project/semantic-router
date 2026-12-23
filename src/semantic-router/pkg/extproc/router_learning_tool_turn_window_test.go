package extproc

import (
	"context"
	"strconv"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// toolTurnWindowConfig escalates repeated reads to premium and declares a
// tool_turn_hold of steps ending on exit, so the turns after the escalation
// keep premium while the reads no longer repeat.
func toolTurnWindowConfig(steps int, exit string) string {
	return `
version: v0.5
providers:
  defaults:
    model: worker
  models:
    - name: worker
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
    - name: premium
      backend_refs:
        - endpoint: 127.0.0.1:8001
          provider: vllm
recipes:
  - name: default
    signals:
      conversation:
        - name: repeated_reads
          feature:
            type: count
            source:
              type: repeated_tool_result
          predicate:
            gte: 1
    decisions:
      - name: escalate
        priority: 200
        rules:
          type: conversation
          name: repeated_reads
        modelRefs:
          - model: premium
        tool_turn_hold:
          steps: ` + strconv.Itoa(steps) + `
          exit: ` + exit + `
      - name: work
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: worker
`
}

func toolTurnWindowRouter(t *testing.T, steps int, exit string) *OpenAIRouter {
	t.Helper()
	return toolTurnWindowRouterFromConfig(t, toolTurnWindowConfig(steps, exit))
}

// toolTurnWindowFailureConfig escalates a failure the instruction shows and
// keeps the model it selected on the tool turns that follow, up to steps. The
// failure count it reads stays above the threshold for the whole instruction.
func toolTurnWindowFailureConfig(steps int) string {
	return `
version: v0.5
providers:
  defaults:
    model: worker
  models:
    - name: worker
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
    - name: premium
      backend_refs:
        - endpoint: 127.0.0.1:8001
          provider: vllm
recipes:
  - name: default
    signals:
      conversation:
        - name: failed_results
          feature:
            type: count
            source:
              type: failed_tool_result
          predicate:
            gte: 1
    decisions:
      - name: escalate
        priority: 200
        rules:
          type: conversation
          name: failed_results
        modelRefs:
          - model: premium
        tool_turn_hold:
          steps: ` + strconv.Itoa(steps) + `
          exit: ` + config.ToolTurnHoldExitFailureClear + `
      - name: work
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: worker
`
}

func toolTurnWindowFailureRouter(t *testing.T, steps int) *OpenAIRouter {
	t.Helper()
	return toolTurnWindowRouterFromConfig(t, toolTurnWindowFailureConfig(steps))
}

func toolTurnWindowRouterFromConfig(t *testing.T, yaml string) *OpenAIRouter {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	cfg, err := config.ParseYAMLBytes([]byte(yaml))
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
	classifier, err := classification.NewClassifier(cfg)
	if err != nil {
		t.Fatalf("NewClassifier() error = %v", err)
	}
	return &OpenAIRouter{Config: cfg, Classifier: classifier}
}

// routeWindowLoop routes one Claude Code tool loop as live routing does, then
// commits the session decision as a dispatched request does, so the next turn
// reads the hold it recorded.
func routeWindowLoop(t *testing.T, router *OpenAIRouter, steps ...claudeCodeStep) string {
	t.Helper()
	body := mustToolLoopJSON(t, map[string]any{
		"model": "vllm-sr/auto", "max_tokens": 64,
		"messages": claudeCodeMessages(steps),
	})
	return routeWindowBody(t, router, body)
}

func routeWindowBody(t *testing.T, router *OpenAIRouter, body []byte) string {
	t.Helper()
	model, _ := routeWindowDispatch(t, router, body)
	return model
}

func routeWindowDispatch(t *testing.T, router *OpenAIRouter, body []byte) (string, *RequestContext) {
	t.Helper()
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1, body)
	if err != nil {
		t.Fatal(err)
	}
	ctx := &RequestContext{SessionID: "window-test", SessionProvenance: SessionProvenanceHeader, TraceContext: context.Background(), Headers: map[string]string{}, SemanticRequest: &request}
	_, _, _, model, err := router.performDecisionEvaluation("vllm-sr/auto", extractSignalConversationHistory(&request), ctx)
	if err != nil {
		t.Fatalf("performDecisionEvaluation() error = %v", err)
	}
	if err := commitAgenticSessionDecision(ctx); err != nil {
		t.Fatal(err)
	}
	return model, ctx
}

func TestToolTurnWindowBudgetsFollowTheDeliveredDecision(t *testing.T) {
	doc := strings.Replace(toolTurnWindowConfig(1, config.ToolTurnHoldExitFailureClear),
		"        tool_turn_hold:", `        plugins:
          - type: request_params
            configuration: {reasoning_budget_tokens: 4096, max_tokens_limit: 8192, default_max_tokens: 8192}
        tool_turn_hold:`, 1)
	router := toolTurnWindowRouterFromConfig(t, doc)
	steps := []claudeCodeStep{readPassed, readPassed, bashFailed, editApplied}
	for i, want := range []int64{8192, 6144, 16384} {
		body := mustToolLoopJSON(t, map[string]any{
			"model": "vllm-sr/auto", "max_tokens": []int{16384, 6144, 16384}[i],
			"messages": claudeCodeMessages(steps[:i+2]),
		})
		model, ctx := routeWindowDispatch(t, router, body)
		req := ctx.SemanticRequest
		omitted := *req
		omitted.Sampling.MaxOutputTokens = nil
		if _, err := router.applyDispatchRequestParams(&omitted, ctx); err != nil {
			t.Fatal(err)
		}
		if i != 2 && (omitted.Sampling.MaxOutputTokens == nil || *omitted.Sampling.MaxOutputTokens != 8192) {
			t.Fatal("missing strong default when caller omitted the limit")
		}
		if i == 2 && omitted.Sampling.MaxOutputTokens != nil {
			t.Fatal("strong default leaked to worker")
		}
		if _, err := router.applyDispatchRequestParams(req, ctx); err != nil {
			t.Fatal(err)
		}
		if req.Sampling.MaxOutputTokens == nil || *req.Sampling.MaxOutputTokens != want {
			t.Fatalf("turn %d: unexpected output limit, want %d", i, want)
		}
		if i == 2 {
			if model != "worker" || router.dispatchReasoningBudget(ctx) != 0 {
				t.Fatal("strong budget leaked after handback")
			}
			continue
		}
		dispatch := &providerDispatch{targetFormat: llmprotocol.OpenAIChatV1, backendModel: model}
		wire, err := router.adaptChatReasoningBudget([]byte(`{}`), dispatch, router.dispatchReasoningBudget(ctx))
		if err != nil || model != "premium" || !strings.Contains(string(wire), `"thinking_token_budget":4096`) {
			t.Fatalf("turn %d: %s wire=%s err=%v", i, model, wire, err)
		}
	}
}

// A decision's tool_turn_hold keeps the model the escalation selected on the
// tool turns that follow it, though the recipe's next turn reads no repeat and
// would route back, up to the bound it declares.
func TestToolTurnWindowHoldsTheEscalatedModelUntilItsBound(t *testing.T) {
	router := toolTurnWindowRouter(t, 2, config.ToolTurnHoldExitFailureClear)
	if model := routeWindowLoop(t, router, readPassed, readPassed); model != "premium" {
		t.Fatalf("repeated reads: %s, want premium", model)
	}
	if model := routeWindowLoop(t, router, readPassed, readPassed, bashFailed); model != "premium" {
		t.Fatalf("first held tool turn: %s, want premium", model)
	}
	if model := routeWindowLoop(t, router, readPassed, readPassed, bashFailed, bashFailed); model != "premium" {
		t.Fatalf("second held tool turn: %s, want premium", model)
	}
	if model := routeWindowLoop(t, router, readPassed, readPassed, bashFailed, bashFailed, readPassed); model != "worker" {
		t.Fatalf("the bound ends the hold: %s, want worker", model)
	}
}

// A successful edit has no bearing on recovery of a failed build.
var editApplied = claudeCodeStep{
	"Edit",
	map[string]any{"file_path": "Makefile", "old_string": "a", "new_string": "b"},
	map[string]any{"content": "The file Makefile has been updated."},
}

// Once the bound is used, the escalation that opened the hold does not match
// the instruction again while its failures are the ones the hold served: the
// recipe reads those as a count, so its signal would otherwise keep the strong
// model until the instruction ends.
func TestToolTurnWindowDoesNotEscalateAgainWithoutNewEvidence(t *testing.T) {
	router := toolTurnWindowFailureRouter(t, 2)
	if model := routeWindowLoop(t, router, readPassed, bashFailed); model != "premium" {
		t.Fatalf("the failure that escalated: %s, want premium", model)
	}
	if model := routeWindowLoop(t, router, readPassed, bashFailed, bashFailed); model != "premium" {
		t.Fatalf("first held tool turn: %s, want premium", model)
	}
	if model := routeWindowLoop(t, router, readPassed, bashFailed, bashFailed, bashFailed); model != "premium" {
		t.Fatalf("second held tool turn: %s, want premium", model)
	}
	if model := routeWindowLoop(t, router, readPassed, bashFailed, bashFailed, bashFailed); model != "worker" {
		t.Fatalf("no new failure after the bound: %s, want worker", model)
	}
	if model := routeWindowLoop(t, router, readPassed, bashFailed, bashFailed, bashFailed, bashFailed); model != "worker" {
		t.Fatalf("same failure continued: %s, want worker", model)
	}
	if model := routeWindowLoop(t, router, readPassed, bashFailed, bashFailed, bashFailed, bashFailed, readMissing); model != "premium" {
		t.Fatalf("a different failure: %s, want premium", model)
	}
}

// A new failure is independent of an intervening edit.
func TestToolTurnWindowEscalatesOnNewFailure(t *testing.T) {
	router := toolTurnWindowFailureRouter(t, 1)
	if model := routeWindowLoop(t, router, readPassed, bashFailed); model != "premium" {
		t.Fatalf("the failure that escalated: %s, want premium", model)
	}
	if model := routeWindowLoop(t, router, readPassed, bashFailed, bashFailed); model != "premium" {
		t.Fatalf("the held tool turn: %s, want premium", model)
	}
	if model := routeWindowLoop(t, router, readPassed, bashFailed, bashFailed); model != "worker" {
		t.Fatalf("the bound with no new evidence: %s, want worker", model)
	}
	if model := routeWindowLoop(t, router, readPassed, bashFailed, bashFailed, editApplied, bashFailed); model != "premium" {
		t.Fatalf("new failure: %s, want premium", model)
	}
}

// Only an observed recovery of the same operation qualifies for repair.
func TestToolTurnWindowRequiresSameOperationRecovery(t *testing.T) {
	router := toolTurnWindowRouter(t, 3, config.ToolTurnHoldExitRepair)
	routeWindowLoop(t, router, readPassed, readPassed)
	routeWindowLoop(t, router, readPassed, readPassed, bashFailed)
	if got := routeWindowLoop(t, router, readPassed, readPassed, bashFailed, editApplied); got != "premium" {
		t.Fatalf("edit incorrectly cleared failure: %s", got)
	}
	if got := routeWindowLoop(t, router, readPassed, readPassed, bashFailed, editApplied, bashPassed); got != "worker" {
		t.Fatalf("matching retry: %s", got)
	}
}

func TestToolTurnWindowEndsWhenTheFailuresClear(t *testing.T) {
	router := toolTurnWindowRouter(t, 3, config.ToolTurnHoldExitFailureClear)
	routeWindowLoop(t, router, readPassed, readPassed)
	if model := routeWindowLoop(t, router, readPassed, readPassed, bashFailed); model != "premium" {
		t.Fatalf("first held tool turn: %s, want premium", model)
	}
	if model := routeWindowLoop(t, router, readPassed, readPassed, bashFailed, bashPassed); model != "worker" {
		t.Fatalf("cleared failures: %s, want worker", model)
	}
}

// A hold belongs to the instruction that escalated, and the next instruction's
// tool turns are judged on their own signals.
func TestToolTurnWindowEndsWithItsInstruction(t *testing.T) {
	router := toolTurnWindowRouter(t, 2, config.ToolTurnHoldExitFailureClear)
	routeWindowLoop(t, router, readPassed, readPassed)
	if model := routeWindowLoop(t, router, readPassed, readPassed, bashFailed); model != "premium" {
		t.Fatalf("first held tool turn: %s, want premium", model)
	}
	next := claudeCodeMessages([]claudeCodeStep{readPassed, readPassed, bashFailed})
	next = append(next, agentAssistantText("Fixed the reads."), agentUserText("Now the cache writes."),
		agentToolCall("w1", "Read"), agentToolResult("w1", "package cache"))
	if model := routeWindowBody(t, router, mustToolLoopJSON(t, map[string]any{
		"model":      "vllm-sr/auto",
		"max_tokens": 64, "messages": next,
	})); model != "worker" {
		t.Fatalf("next instruction's tool turn: %s, want worker", model)
	}
}

func TestToolWindowDoesNotHideFreshAlternative(t *testing.T) {
	policy := strings.Replace(toolTurnWindowFailureConfig(1), "    decisions:", `        - name: deadline
          feature: {type: exists, source: {type: tool_timeout}}
    decisions:`, 1)
	policy = strings.Replace(policy, "          type: conversation\n          name: failed_results", `          operator: OR
          conditions:
            - {type: conversation, name: failed_results}
            - {type: conversation, name: deadline}`, 1)
	r := toolTurnWindowRouterFromConfig(t, policy)
	routeWindowLoop(t, r, bashFailed)
	routeWindowLoop(t, r, bashFailed, readPassed)
	if got := routeWindowLoop(t, r, bashFailed, readPassed, editApplied); got != "worker" {
		t.Fatalf("old failure reopened window: %s", got)
	}
	deadline := claudeCodeStep{"lookup", map[string]any{"query": "books"}, map[string]any{"content": "[timed out after 50ms]"}}
	if got := routeWindowLoop(t, r, bashFailed, readPassed, editApplied, deadline); got != "premium" {
		t.Fatalf("new timeout was filtered: %s", got)
	}
}

func TestToolWindowRecognizesReplacementFailure(t *testing.T) {
	r := toolTurnWindowFailureRouter(t, 1)
	routeWindowLoop(t, r, bashFailed)
	routeWindowLoop(t, r, bashFailed, readPassed)
	if got := routeWindowLoop(t, r, bashFailed, readPassed, bashPassed, bashPassed, readMissing); got != "premium" {
		t.Fatalf("new error at the same aggregate count: %s", got)
	}
}

func TestToolWindowDoesNotCarryAcrossReplacedHistory(t *testing.T) {
	r := toolTurnWindowRouter(t, 3, config.ToolTurnHoldExitRepair)
	routeWindowLoop(t, r, readPassed, readPassed)
	if got := routeWindowLoop(t, r, editApplied); got != "worker" {
		t.Fatalf("lost prefix kept hold: %s", got)
	}
}

func TestToolWindowRequiresExplicitSession(t *testing.T) {
	for _, origin := range []SessionProvenance{SessionProvenanceNone, SessionProvenanceMessageHash, SessionProvenanceRequestID, SessionProvenanceAnthropicPromptCache} {
		if explicitToolSession(&RequestContext{SessionID: "derived", SessionProvenance: origin}) {
			t.Fatalf("untrusted session %s", origin)
		}
	}
}

func TestToolRequestIdentityIncludesHistoryAndResults(t *testing.T) {
	body := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "max_tokens": 64, "messages": claudeCodeMessages([]claudeCodeStep{readPassed})})
	key := func(raw string) string {
		req, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1, []byte(raw))
		if err != nil {
			t.Fatal(err)
		}
		return requestFingerprint(&req)
	}
	first := key(string(body))
	if first == "" || first != key(string(body)) {
		t.Fatal("unstable identity")
	}
	for _, edit := range [][2]string{{"Fix the failing build.", "New task."}, {"call_0", "call_1"}, {"all:", "other:"}, {"Makefile", "Otherfile"}} {
		if key(strings.ReplaceAll(string(body), edit[0], edit[1])) == first {
			t.Fatalf("collision on %s", edit[0])
		}
	}
}

func TestToolWindowRetryDoesNotSpendAnExtraStep(t *testing.T) {
	router := toolTurnWindowRouter(t, 1, config.ToolTurnHoldExitRepair)
	for range 2 {
		if got := routeWindowLoop(t, router, readPassed, readPassed); got != "premium" {
			t.Fatalf("request retry: %s", got)
		}
	}
	if got := routeWindowLoop(t, router, readPassed, readPassed, editApplied); got != "premium" {
		t.Fatalf("retry spent the only step: %s", got)
	}
}
