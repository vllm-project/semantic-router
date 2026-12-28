package extproc

import (
	"context"
	"maps"
	"slices"
	"sync"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// agentSessionConfig routes each instruction of an agent session by the
// role the decision model gives it: plan to strong, implement to fast, and
// keep (a continuation) to the model the conversation holds.
func agentSessionConfig(roleInput, protection string) string {
	return `version: v0.5
providers:
  defaults:
    model: fast
  models:
    - name: fast
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: vllm}]
    - name: strong
      backend_refs: [{endpoint: 127.0.0.1:8001, provider: vllm}]
recipes:
  - name: default
    signals:
      systemone:
        - name: role
          question:
            type: choice
            instructions: What does the instruction ask for?
            choices: [{key: plan}, {key: implement}, {key: keep}]
          input: ` + roleInput + `
    decisions:
      - name: plan
        priority: 300
        rules: {type: systemone, name: role, label: plan}
        modelRefs: [{model: strong}]
      - name: keep
        priority: 200
        rules: {type: systemone, name: role, label: keep}
        modelRefs: [{model: fast}, {model: strong}]
        retention: {keep_current_model: true}
      - name: implement
        priority: 100
        rules: {type: systemone, name: role, label: implement}
        modelRefs: [{model: fast}]
global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: ` + protection + `
`
}

// scriptedRoles is a decision model that answers the role question with the
// next of its roles on each call and records the states it was asked about.
type scriptedRoles struct {
	mu     sync.Mutex
	roles  []string
	states []string
}

func (s *scriptedRoles) Decide(_ context.Context, _ string, request modelservice.Request) (modelservice.Response, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	role := "implement"
	if len(s.states) < len(s.roles) {
		role = s.roles[len(s.states)]
	}
	s.states = append(s.states, request.State)
	return modelservice.Response{Answers: map[string]modelservice.Answer{
		classification.SystemOneQuestionID("role"): {Type: "choice", Choice: role, Probabilities: map[string]float64{role: 1}},
	}}, nil
}

func (s *scriptedRoles) calls() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.states)
}

func agentSessionRouter(t *testing.T, yaml string, roles ...string) (*OpenAIRouter, *scriptedRoles) {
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
	decider := &scriptedRoles{roles: roles}
	classifier.SetDecisionDecider(decider)
	return &OpenAIRouter{Config: cfg, Classifier: classifier}, decider
}

// agentTurn is one request of an agent session as Claude Code sends it.
type agentTurn struct {
	decision string
	model    string
	ctx      *RequestContext
}

// routeAgentTurn routes messages as live routing does, then commits the
// session decision as a dispatched request does.
func routeAgentTurn(t *testing.T, router *OpenAIRouter, session string, messages []map[string]any) agentTurn {
	t.Helper()
	return routeAgentRequest(t, router, session, messages, nil, nil)
}

// routeAgentRequest is routeAgentTurn for a request with tools and headers.
func routeAgentRequest(
	t *testing.T, router *OpenAIRouter, session string, messages, tools []map[string]any, extra map[string]string,
) agentTurn {
	t.Helper()
	wire := map[string]any{"model": "vllm-sr/auto", "max_tokens": 64, "messages": messages}
	if len(tools) > 0 {
		wire["tools"] = tools
	}
	body := mustToolLoopJSON(t, wire)
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1, body)
	if err != nil {
		t.Fatal(err)
	}
	ctx := &RequestContext{
		TraceContext:    context.Background(),
		Headers:         map[string]string{"x-vsr-session-id": session},
		SemanticRequest: &request,
	}
	maps.Copy(ctx.Headers, extra)
	decision, _, _, model, err := router.performDecisionEvaluation("vllm-sr/auto", extractSignalConversationHistory(&request), ctx)
	if err != nil {
		t.Fatalf("performDecisionEvaluation() error = %v", err)
	}
	if err := commitAgenticSessionDecision(ctx); err != nil {
		t.Fatal(err)
	}
	router.commitHandoff(ctx)
	return agentTurn{decision: decision, model: model, ctx: ctx}
}

func agentToolCall(id, tool string) map[string]any {
	return map[string]any{"role": "assistant", "content": []map[string]any{{"type": "tool_use", "id": id, "name": tool, "input": map[string]any{"path": "cache.go"}}}}
}

func agentToolResult(id, output string, extra ...map[string]any) map[string]any {
	content := append([]map[string]any{{"type": "tool_result", "tool_use_id": id, "content": output}}, extra...)
	return map[string]any{"role": "user", "content": content}
}

func agentUserText(text string) map[string]any {
	return map[string]any{"role": "user", "content": text}
}

func agentAssistantText(text string) map[string]any {
	return map[string]any{"role": "assistant", "content": text}
}

// learningTraceOf is the learning member of the x-vsr-trace a caller allowed
// the debug headers gets.
func learningTraceOf(t *testing.T, ctx *RequestContext) string {
	t.Helper()
	ctx.Headers[headers.VSRDebug] = "true"
	return traceMembersOf(t, responseTrace(ctx))[headers.TraceLearning]
}

func (turn agentTurn) protectionAction() string {
	if policy, ok := turn.ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection); ok {
		return string(policy.Action)
	}
	return ""
}

// An agent session asks the decision model once per instruction: its tool
// turns reuse the instruction's decision and model with no decision call,
// and a new instruction is decided again.
func TestToolTurnsHoldTheInstructionDecisionWithoutDecisionCalls(t *testing.T) {
	router, decider := agentSessionRouter(t, agentSessionConfig("{previous_turns: 2}",
		"{enabled: true, hold_decision_on_tool_turns: true}"), "plan", "implement")
	reminder := map[string]any{"type": "text", "text": "<system-reminder>The todo list is empty.</system-reminder>"}
	plan := []map[string]any{agentUserText("Plan the cache migration.")}

	turn := routeAgentTurn(t, router, "s1", plan)
	if turn.decision != "plan" || turn.model != "strong" || decider.calls() != 1 {
		t.Fatalf("instruction: %s on %s after %d calls", turn.decision, turn.model, decider.calls())
	}
	plan = append(plan, agentToolCall("r1", "Read"), agentToolResult("r1", "package cache"))
	for _, messages := range [][]map[string]any{
		plan,
		append(append(plan[:len(plan):len(plan)], agentToolCall("r2", "Grep")), agentToolResult("r2", "3 matches", reminder)),
	} {
		turn = routeAgentTurn(t, router, "s1", messages)
		if turn.decision != "plan" || turn.model != "strong" || decider.calls() != 1 {
			t.Fatalf("tool turn: %s on %s after %d calls, want plan on strong after 1", turn.decision, turn.model, decider.calls())
		}
		if turn.ctx.VSRSelectionMethod != selectionMethodHoldDecision || turn.protectionAction() != string(routerLearningActionHoldDecision) {
			t.Fatalf("tool turn: method %q, protection action %q", turn.ctx.VSRSelectionMethod, turn.protectionAction())
		}
		replay := buildReplayLearningDiagnostics(turn.ctx)
		if replay == nil || replay.Protection == nil || replay.Protection.Action != "hold_decision" || replay.Protection.Reason != toolTurnHoldReason {
			t.Fatalf("Replay must record the hold: %+v", replay)
		}
		if !turn.ctx.CacheWriteBypass {
			t.Fatal("a held turn's answer must not be written to the response cache")
		}
		want := "(protection;action=hold_decision;scope=conversation;reason=tool_loop_continuation)"
		if got := learningTraceOf(t, turn.ctx); got != want {
			t.Fatalf("x-vsr-trace learning = %s, want %s", got, want)
		}
	}

	implement := slices.Concat(plan, []map[string]any{agentAssistantText("Plan: move the reads, then the writes."), agentUserText("Now implement step one.")})
	turn = routeAgentTurn(t, router, "s1", implement)
	if turn.decision != "implement" || turn.model != "fast" || decider.calls() != 2 {
		t.Fatalf("new instruction: %s on %s after %d calls, want implement on fast after 2", turn.decision, turn.model, decider.calls())
	}
	turn = routeAgentTurn(t, router, "s1", append(implement, agentToolCall("e1", "Edit"), agentToolResult("e1", "edited")))
	if turn.decision != "implement" || turn.model != "fast" || decider.calls() != 2 {
		t.Fatalf("second instruction's tool turn: %s on %s after %d calls", turn.decision, turn.model, decider.calls())
	}
}

// Without the option a tool turn is evaluated like any request, so its
// signals run again and can move the decision.
func TestToolTurnsAreEvaluatedWithoutTheHold(t *testing.T) {
	router, decider := agentSessionRouter(t, agentSessionConfig("{previous_turns: 2}", "{enabled: true}"), "plan", "implement")
	plan := []map[string]any{agentUserText("Plan the cache migration.")}
	routeAgentTurn(t, router, "s1", plan)
	turn := routeAgentTurn(t, router, "s1", append(plan, agentToolCall("r1", "Read"), agentToolResult("r1", "package cache")))
	if decider.calls() != 2 || turn.decision != "implement" || turn.protectionAction() == string(routerLearningActionHoldDecision) {
		t.Fatalf("tool turn without the hold: %s after %d calls, action %q", turn.decision, decider.calls(), turn.protectionAction())
	}
}

// A hold reuses only the decision of the request's own key and turn, and a
// recipe whose rules read tool results checks every turn's.
func TestToolTurnHoldNeedsItsKeyAndAToolResultFreeRecipe(t *testing.T) {
	plan := []map[string]any{agentUserText("Plan the cache migration.")}
	loop := slices.Concat(plan, []map[string]any{agentToolCall("r1", "Read"), agentToolResult("r1", "package cache")})

	router, decider := agentSessionRouter(t, agentSessionConfig("{previous_turns: 2}",
		"{enabled: true, hold_decision_on_tool_turns: true}"), "plan", "plan")
	routeAgentTurn(t, router, "s1", plan)
	if turn := routeAgentTurn(t, router, "s2", loop); decider.calls() != 2 || turn.protectionAction() == string(routerLearningActionHoldDecision) {
		t.Fatalf("another session's tool turn holds nothing: %d calls, action %q", decider.calls(), turn.protectionAction())
	}

	router, decider = agentSessionRouter(t, agentSessionConfig("{tool_results: true}",
		"{enabled: true, hold_decision_on_tool_turns: true}"), "plan", "plan")
	routeAgentTurn(t, router, "s1", plan)
	if turn := routeAgentTurn(t, router, "s1", loop); decider.calls() != 2 || turn.protectionAction() == string(routerLearningActionHoldDecision) {
		t.Fatalf("a recipe that reads tool results evaluates every tool turn: %d calls, action %q", decider.calls(), turn.protectionAction())
	}
}

// A decision whose retention keeps the current model keeps the model the
// conversation holds under scope conversation too, though it lists another
// candidate first.
func TestKeepCurrentModelKeepsTheHeldModel(t *testing.T) {
	router, _ := agentSessionRouter(t, agentSessionConfig("{previous_turns: 2}",
		"{enabled: true, scope: conversation}"), "plan", "keep")
	plan := []map[string]any{agentUserText("Plan the cache migration.")}
	if turn := routeAgentTurn(t, router, "s1", plan); turn.model != "strong" {
		t.Fatalf("plan routes to %s", turn.model)
	}
	turn := routeAgentTurn(t, router, "s1", append(plan, agentAssistantText("Here is the plan."), agentUserText("Looks good, continue.")))
	if turn.decision != "keep" || turn.model != "strong" {
		t.Fatalf("keep_current_model: %s on %s, want keep on strong", turn.decision, turn.model)
	}
	policy, _ := turn.ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
	if policy.Action != routerLearningActionHoldCurrent || policy.Reason != protectionReasonKeepCurrentModel {
		t.Fatalf("protection policy = %s/%s, want hold_current/%s", policy.Action, policy.Reason, protectionReasonKeepCurrentModel)
	}
	want := "(protection;action=hold_current;scope=conversation;reason=retention_keep_current_model)"
	if got := learningTraceOf(t, turn.ctx); got != want {
		t.Fatalf("x-vsr-trace learning = %s, want %s", got, want)
	}

	fresh, _ := agentSessionRouter(t, agentSessionConfig("{previous_turns: 2}",
		"{enabled: true, scope: conversation}"), "keep")
	if turn := routeAgentTurn(t, fresh, "s9", []map[string]any{agentUserText("Continue.")}); turn.model != "fast" || turn.decision != "keep" {
		t.Fatalf("with no held model the decision selects as usual: %s on %s", turn.decision, turn.model)
	}
}
