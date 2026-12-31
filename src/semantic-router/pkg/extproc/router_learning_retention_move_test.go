package extproc

import (
	"slices"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

// ladderRefs is a three-rung ladder: one model at the bottom, two vendors in
// the middle and one at the top.
const ladderRefs = `[{model: small, rung: 0}, {model: mid-a, rung: 1}, {model: mid-b, rung: 1}, {model: top, rung: 2}]`

// ladderConfig routes an instruction by the move the decision model gives
// it: start on mid-b, up, down or keep along the ladder from the model the
// conversation holds, stay on it by keep_current_model, or off the ladder.
// Each move falls back to the catch-all decision of the same signals.
func ladderConfig(protection string) string {
	return `version: v0.5
providers:
  defaults:
    model: small
  models:
    - name: small
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: vllm}]
    - name: mid-a
      backend_refs: [{endpoint: 127.0.0.1:8001, provider: vllm}]
    - name: mid-b
      backend_refs: [{endpoint: 127.0.0.1:8002, provider: vllm}]
    - name: top
      backend_refs: [{endpoint: 127.0.0.1:8003, provider: vllm}]
    - name: elsewhere
      backend_refs: [{endpoint: 127.0.0.1:8004, provider: vllm}]
recipes:
  - name: default
    signals:
      systemone:
        - name: role
          question:
            type: choice
            instructions: Where does the instruction move the conversation?
            choices: [{key: start}, {key: up}, {key: down}, {key: keep}, {key: stay}, {key: elsewhere}]
          input: {previous_turns: 2}
    decisions:
      - name: up
        priority: 500
        rules: {type: systemone, name: role, label: up}
        modelRefs: ` + ladderRefs + `
        retention: {move: up}
      - name: down
        priority: 400
        rules: {type: systemone, name: role, label: down}
        modelRefs: ` + ladderRefs + `
        retention: {move: down}
      - name: keep
        priority: 300
        rules: {type: systemone, name: role, label: keep}
        modelRefs: ` + ladderRefs + `
        retention: {move: keep}
      - name: stay
        priority: 250
        rules: {type: systemone, name: role, label: stay}
        modelRefs: [{model: small}, {model: top}]
        retention: {keep_current_model: true}
      - name: start
        priority: 200
        rules: {type: systemone, name: role, label: start}
        modelRefs: [{model: mid-b}]
      - name: elsewhere
        priority: 150
        rules: {type: systemone, name: role, label: elsewhere}
        modelRefs: [{model: elsewhere}]
      - name: catch_all
        priority: 100
        rules:
          operator: OR
          conditions:
            - {type: systemone, name: role, label: up}
            - {type: systemone, name: role, label: down}
            - {type: systemone, name: role, label: keep}
        modelRefs: [{model: small}]
global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: ` + protection + `
`
}

// ladderSession is a conversation of instructions, each routed as live
// routing does with the answer before it in the history.
type ladderSession struct {
	t        *testing.T
	router   *OpenAIRouter
	messages []map[string]any
}

func (s *ladderSession) instruct(text string) agentTurn {
	s.t.Helper()
	if len(s.messages) > 0 {
		s.messages = append(s.messages, agentAssistantText("Done."))
	}
	s.messages = append(s.messages, agentUserText(text))
	return routeAgentTurn(s.t, s.router, "s1", s.messages)
}

func eligibleModels(ctx *RequestContext) []string {
	models := make([]string, len(ctx.VSREligibleModelRefs))
	for index, ref := range ctx.VSREligibleModelRefs {
		models[index] = ref.Model
	}
	return models
}

// moveReason is why the ladder's up decision does not apply to a request of
// ctx's session as the session stands.
func moveReason(router *OpenAIRouter, ctx *RequestContext) string {
	held, holding := router.protectionHeldCandidate(ctx)
	_, reason := router.planRetentionMove(ctx, &router.Config.Decisions[0], held, holding, ctx.VSRConversationFacts)
	return reason
}

func retentionTraceOf(t *testing.T, ctx *RequestContext) string {
	t.Helper()
	ctx.Headers[headers.VSRDebug] = "true"
	return traceMembersOf(t, responseTrace(ctx))[headers.TraceRetention]
}

// A move routes from the model the conversation holds, a rung at a time:
// to the first model of the next rung up or down, with only that rung's
// other models as its failover, or the nearest rungs' for a model alone on
// its rung, and stays on the held model at the ladder's ends. Each
// instruction asks the decision model once.
func TestRetentionMoveClimbsTheLadderFromTheHeldModel(t *testing.T) {
	router, decider := agentSessionRouter(t, ladderConfig("{enabled: true, scope: conversation}"),
		"start", "keep", "up", "up", "down", "down", "down")
	session := &ladderSession{t: t, router: router}
	if turn := session.instruct("Plan the cache migration."); turn.model != "mid-b" {
		t.Fatalf("start routes to %s", turn.model)
	}
	for index, step := range []struct {
		decision, model string
		failover        []string
		action          routerLearningAction
	}{
		{"keep", "mid-b", []string{"mid-b", "mid-a"}, routerLearningActionHoldCurrent},
		{"up", "top", []string{"top", "mid-a", "mid-b"}, routerLearningActionMoveUp},
		{"up", "top", []string{"top", "mid-a", "mid-b"}, routerLearningActionHoldCurrent},
		{"down", "mid-a", []string{"mid-a", "mid-b"}, routerLearningActionMoveDown},
		{"down", "small", []string{"small", "mid-a", "mid-b"}, routerLearningActionMoveDown},
		{"down", "small", []string{"small", "mid-a", "mid-b"}, routerLearningActionHoldCurrent},
	} {
		turn := session.instruct("Go on.")
		if turn.decision != step.decision || turn.model != step.model || !slices.Equal(eligibleModels(turn.ctx), step.failover) {
			t.Fatalf("move %d: %s on %s with failover %v, want %s on %s with failover %v",
				index+1, turn.decision, turn.model, eligibleModels(turn.ctx), step.decision, step.model, step.failover)
		}
		policy, _ := turn.ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
		if policy.Action != step.action || policy.Reason != protectionReasonRetentionMove ||
			turn.ctx.VSRSelectionMethod != selectionMethodRetentionMove {
			t.Fatalf("move %d: protection %s/%s by %s, want %s/%s", index+1, policy.Action, policy.Reason,
				turn.ctx.VSRSelectionMethod, step.action, protectionReasonRetentionMove)
		}
		if decider.calls() != index+2 {
			t.Fatalf("move %d after %d decision calls, want %d", index+1, decider.calls(), index+2)
		}
	}
}

// A model a ladder holds is the same model on a decision without rungs: a
// decision that keeps the current model keeps it.
func TestAModelHeldFromALadderIsKeptByAnotherDecision(t *testing.T) {
	router, _ := agentSessionRouter(t, ladderConfig("{enabled: true, scope: conversation}"), "start", "up", "stay")
	session := &ladderSession{t: t, router: router}
	session.instruct("Plan the cache migration.")
	if turn := session.instruct("That plan is wrong."); turn.model != "top" {
		t.Fatalf("up routes to %s", turn.model)
	}
	turn := session.instruct("Looks good, continue.")
	policy, _ := turn.ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
	if turn.decision != "stay" || turn.model != "top" || policy.Reason != protectionReasonKeepCurrentModel {
		t.Fatalf("keep_current_model after a move: %s on %s (%s/%s), want stay on top", turn.decision, turn.model, policy.Action, policy.Reason)
	}
}

// The trace reports a move as protection's action and the decision's move
// in its retention member.
func TestRetentionMoveIsTraced(t *testing.T) {
	router, _ := agentSessionRouter(t, ladderConfig("{enabled: true, scope: conversation}"), "start", "up")
	session := &ladderSession{t: t, router: router}
	session.instruct("Plan the cache migration.")
	turn := session.instruct("That plan is wrong.")
	if want := "(protection;action=move_up;scope=conversation;reason=retention_move)"; learningTraceOf(t, turn.ctx) != want {
		t.Fatalf("x-vsr-trace learning = %s, want %s", learningTraceOf(t, turn.ctx), want)
	}
	if got := retentionTraceOf(t, turn.ctx); got != "?1;move=up" {
		t.Fatalf("x-vsr-trace retention = %s, want ?1;move=up", got)
	}
	replay := buildReplayLearningDiagnostics(turn.ctx)
	if replay == nil || replay.Protection == nil || replay.Protection.Action != "move_up" || replay.Protection.Reason != protectionReasonRetentionMove {
		t.Fatalf("Replay must record the move: %+v", replay)
	}
}

// With nothing held, or a held model the ladder does not list, a move does
// not apply: the next decision the same answer matches routes the request,
// with no other decision call.
func TestRetentionMoveNeedsAHeldModelOnTheLadder(t *testing.T) {
	router, decider := agentSessionRouter(t, ladderConfig("{enabled: true, scope: conversation}"), "up")
	turn := routeAgentTurn(t, router, "s1", []map[string]any{agentUserText("Try harder.")})
	if turn.decision != "catch_all" || turn.model != "small" || decider.calls() != 1 {
		t.Fatalf("nothing held: %s on %s after %d calls, want catch_all on small after 1", turn.decision, turn.model, decider.calls())
	}
	turn.ctx.Headers["x-vsr-session-id"] = "unseen"
	if reason := moveReason(router, turn.ctx); reason != "nothing_held" {
		t.Fatalf("nothing held: reason %q", reason)
	}

	router, decider = agentSessionRouter(t, ladderConfig("{enabled: true, scope: conversation}"), "elsewhere", "up")
	session := &ladderSession{t: t, router: router}
	elsewhere := session.instruct("Summarize the log.")
	if reason := moveReason(router, elsewhere.ctx); reason != "held_model_off_ladder" {
		t.Fatalf("held off the ladder: reason %q", reason)
	}
	turn = session.instruct("Try harder.")
	if turn.decision != "catch_all" || turn.model != "small" || decider.calls() != 2 {
		t.Fatalf("held off the ladder: %s on %s after %d calls, want catch_all on small after 2", turn.decision, turn.model, decider.calls())
	}

	router, _ = agentSessionRouter(t, ladderConfig("{enabled: false}"), "start", "up")
	session = &ladderSession{t: t, router: router}
	session.instruct("Plan the cache migration.")
	if turn := session.instruct("Try harder."); turn.decision != "catch_all" {
		t.Fatalf("protection off holds nothing: %s on %s", turn.decision, turn.model)
	}
}

// A move up or down never leaves the held model inside an active tool loop;
// a keep does not leave it, so it applies.
func TestRetentionMoveAcrossAToolLoop(t *testing.T) {
	router, _ := agentSessionRouter(t, ladderConfig("{enabled: true, scope: conversation}"), "start", "up", "keep")
	session := &ladderSession{t: t, router: router}
	session.instruct("Plan the cache migration.")
	loop := append(slices.Clone(session.messages), agentToolCall("r1", "Read"), agentToolResult("r1", "package cache"))
	if turn := routeAgentTurn(t, router, "s1", loop); turn.decision == "up" || turn.model == "top" {
		t.Fatalf("a tool turn moved up to %s by %s", turn.model, turn.decision)
	}
	router, _ = agentSessionRouter(t, ladderConfig("{enabled: true, scope: conversation}"), "start", "keep")
	session = &ladderSession{t: t, router: router}
	session.instruct("Plan the cache migration.")
	loop = append(slices.Clone(session.messages), agentToolCall("r1", "Read"), agentToolResult("r1", "package cache"))
	if turn := routeAgentTurn(t, router, "s1", loop); turn.decision != "keep" || turn.model != "mid-b" {
		t.Fatalf("a tool turn's keep: %s on %s, want keep on mid-b", turn.decision, turn.model)
	}
}

// A move up or down does not apply to a request that continues provider
// state only the held model reads.
func TestRetentionMoveKeepsProviderStateOnTheHeldModel(t *testing.T) {
	router, _ := agentSessionRouter(t, ladderConfig("{enabled: true, scope: conversation}"), "start")
	session := &ladderSession{t: t, router: router}
	first := session.instruct("Plan the cache migration.")
	up := &router.Config.Decisions[0]
	if up.Name != "up" {
		t.Fatalf("first decision is %s", up.Name)
	}
	ctx := first.ctx
	ctx.PreviousResponseID = "resp_1"
	held, holding := router.protectionHeldCandidate(ctx)
	if !holding || held.Model != "mid-b" {
		t.Fatalf("held %+v, %v", held, holding)
	}
	if _, reason := router.planRetentionMove(ctx, up, held, holding, ctx.VSRConversationFacts); reason != "provider_state" {
		t.Fatalf("a move up across provider state: reason %q", reason)
	}
	keep := &router.Config.Decisions[2]
	if move, reason := router.planRetentionMove(ctx, keep, held, holding, ctx.VSRConversationFacts); reason != "" || move.rung[0].Model != "mid-b" {
		t.Fatalf("a keep stays with the provider state: %+v, %q", move, reason)
	}
}

// A move whose target rung cannot serve the request does not apply.
func TestRetentionMoveNeedsARungThatServes(t *testing.T) {
	document := strings.Replace(ladderConfig("{enabled: true, scope: conversation}"),
		"    - name: top\n      backend_refs: [{endpoint: 127.0.0.1:8003, provider: vllm}]",
		"    - name: top\n      context_window_size: 64\n      backend_refs: [{endpoint: 127.0.0.1:8003, provider: vllm}]", 1)
	router, _ := agentSessionRouter(t, document, "start", "up")
	session := &ladderSession{t: t, router: router}
	session.instruct("Plan the cache migration.")
	turn := session.instruct("That is wrong, here is the log:\n" + strings.Repeat("read miss on key cache:42\n", 40))
	if turn.decision != "catch_all" || turn.model != "small" {
		t.Fatalf("a top rung too small for the request: %s on %s, want catch_all on small", turn.decision, turn.model)
	}
}

// nextRung moves one distinct rung at a time, from a rung or from between
// two, and finds none past the ends.
func TestNextRungMovesOneRungAtATime(t *testing.T) {
	refs := []config.ModelRef{{Model: "a", Rung: 0}, {Model: "b", Rung: 3}, {Model: "c", Rung: 3}, {Model: "d", Rung: 7}}
	for _, tc := range []struct {
		from      float64
		direction int
		want      int
		ok        bool
	}{
		{0, 1, 3, true},
		{3, 1, 7, true},
		{2.5, 1, 3, true},
		{7, 1, 0, false},
		{7, -1, 3, true},
		{3.5, -1, 3, true},
		{3, -1, 0, true},
		{0, -1, 0, false},
	} {
		if got, ok := nextRung(refs, tc.from, tc.direction); got != tc.want || ok != tc.ok {
			t.Fatalf("from %v by %d = %d, %v; want %d, %v", tc.from, tc.direction, got, ok, tc.want, tc.ok)
		}
	}
}

// Under scope session the held model's shortcut keeps a session on its model,
// but a move up to a model alone on its rung, whose failover lists the held
// model, still routes to that rung; at the top the move holds.
func TestARetentionMoveLeavesTheHeldModelUnderScopeSession(t *testing.T) {
	router, _ := agentSessionRouter(t, ladderConfig("{enabled: true, scope: session}"), "start", "up", "up")
	session := &ladderSession{t: t, router: router}
	if turn := session.instruct("Plan the cache migration."); turn.model != "mid-b" {
		t.Fatalf("start routes to %s", turn.model)
	}
	for index, step := range []struct {
		model  string
		action routerLearningAction
	}{
		{"top", routerLearningActionMoveUp},
		{"top", routerLearningActionHoldCurrent},
	} {
		turn := session.instruct("Go on.")
		policy, _ := turn.ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
		if turn.model != step.model || policy.Action != step.action {
			t.Fatalf("move %d: %s by %s with failover %v, want %s by %s",
				index+1, turn.model, policy.Action, eligibleModels(turn.ctx), step.model, step.action)
		}
		if index == 0 && !slices.Contains(eligibleModels(turn.ctx), "mid-b") {
			t.Fatalf("the top rung's failover %v leaves out the held mid-b", eligibleModels(turn.ctx))
		}
	}
}

// A step alone on its rung fails over only to the neighbouring models that
// can serve the request: a model of the nearest rung the request cannot
// reach is left out, and the next one in order takes its place.
func TestALoneStepFailsOverOnlyToNeighboursThatServe(t *testing.T) {
	small := config.ModelRef{Model: "small", Rung: 0}
	midA := config.ModelRef{Model: "mid-a", Rung: 1}
	midB := config.ModelRef{Model: "mid-b", Rung: 1}
	move := retentionMove{direction: -1, to: small, rung: []config.ModelRef{small}, failover: []config.ModelRef{midA, midB}}

	candidates := move.candidates([]config.ModelRef{small, midB})
	models := make([]string, len(candidates))
	for index, ref := range candidates {
		models[index] = ref.Model
	}
	if !slices.Equal(models, []string{"small", "mid-b"}) {
		t.Fatalf("failover of a lone step = %v, want [small mid-b]", models)
	}
	if got := move.candidates([]config.ModelRef{midA, midB}); len(got) != 0 {
		t.Fatalf("a rung whose step cannot serve the request has candidates %v", got)
	}
}

// Claude Code asks a side request for a line on what an agent is doing on a
// copy of the agent's own request, tools included, whose prompt the provider
// has cached for the agent. A decision that keeps serves it on the step the
// agent is held on, whatever that is, and moves nothing for the agent.
func TestASideRequestOnItsAgentsConversationKeepsTheAgentsStep(t *testing.T) {
	router, _ := agentSessionRouter(t, ladderConfig("{enabled: true, scope: conversation}"),
		"start", "up", "keep", "keep", "keep", "down", "keep")
	tools := []map[string]any{{"name": "bash", "input_schema": map[string]any{"type": "object"}}}
	aside := map[string]string{headers.XClaudeCodeRequestClass: config.AgentRequestClassAuxiliary}
	history := []map[string]any{agentUserText("Fix the parser.")}
	ask := func(text string) []map[string]any {
		return append(slices.Clone(history), agentAssistantText("Done."), agentUserText(text))
	}

	if turn := routeAgentRequest(t, router, "s1", history, tools, nil); turn.model != "mid-b" {
		t.Fatalf("the agent starts on %q, want mid-b", turn.model)
	}
	history = ask("That is wrong.")
	if turn := routeAgentRequest(t, router, "s1", history, tools, nil); turn.model != "top" {
		t.Fatalf("the agent moved to %q, want top", turn.model)
	}

	// Without the agent's tools a call shares no prompt with the agent: it
	// keeps what its own class holds, which is nothing yet.
	if turn := routeAgentRequest(t, router, "s1", ask("Name this session."), nil, aside); turn.decision != "catch_all" || turn.model != "small" {
		t.Fatalf("the call without tools got %s on %q, want catch_all on small", turn.decision, turn.model)
	}
	if turn := routeAgentRequest(t, router, "s1", ask("Describe your work in five words."), tools, aside); turn.decision != "keep" || turn.model != "top" {
		t.Fatalf("the side request got %s on %q, want keep on the agent's model top", turn.decision, turn.model)
	}
	other := []map[string]any{agentUserText("Another conversation.")}
	if turn := routeAgentRequest(t, router, "s1", other, tools, aside); turn.decision != "catch_all" || turn.model != "small" {
		t.Fatalf("a side request on another conversation got %s on %q, want catch_all on small", turn.decision, turn.model)
	}

	history = ask("Now something easier.")
	if turn := routeAgentRequest(t, router, "s1", history, tools, nil); turn.model != "mid-a" {
		t.Fatalf("the agent moved down to %q, want mid-a: the side requests left its step alone", turn.model)
	}
	if turn := routeAgentRequest(t, router, "s1", ask("And in five words now?"), tools, aside); turn.model != "mid-a" {
		t.Fatalf("the next side request is on %q, want the agent's new model mid-a", turn.model)
	}
}
