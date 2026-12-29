package extproc

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
)

// noReadingConfig routes an instruction by its role: plan to top, work to
// mid, and, when the decision model reads that the user wants it faster, to
// small, or deeper, one model up from the one the session holds. Anything else matches the catch-all implement, on mid. policy is
// the recipe's no_reading block, empty for none.
func noReadingConfig(policy string) string {
	return `version: v0.5
providers:
  defaults:
    model: small
  models:
    - name: small
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: vllm}]
    - name: mid
      backend_refs: [{endpoint: 127.0.0.1:8001, provider: vllm}]
    - name: top
      backend_refs: [{endpoint: 127.0.0.1:8003, provider: vllm}]
    - name: spare
      backend_refs: [{endpoint: 127.0.0.1:8004, provider: vllm}]
recipes:
  - name: default
    signals:
      systemone:
        - name: role
          question:
            type: choice
            instructions: What does the instruction ask for?
            choices: [{key: plan}, {key: work}, {key: ask}]
          predicate: {gte: 0.3}
        - name: pace
          question:
            type: choice
            instructions: How fast does the user want the answer?
            choices: [{key: normal}, {key: faster}, {key: deeper}]
          predicate: {gte: 0.3}
    decisions:
      - name: plan
        priority: 300
        rules: {operator: AND, on_unknown: no_match, conditions: [{type: systemone, name: role, label: plan}]}
        modelRefs: [{model: top}]
      - name: deeper
        priority: 260
        rules: {operator: AND, on_unknown: no_match, conditions: [{type: systemone, name: pace, label: deeper}]}
        modelRefs: [{model: small, rung: 0}, {model: mid, rung: 1}, {model: top, rung: 2}, {model: spare, rung: 2}]
        retention: {move: up}
      - name: faster
        priority: 250
        rules: {operator: AND, on_unknown: no_match, conditions: [{type: systemone, name: pace, label: faster}]}
        modelRefs: [{model: small}]
      - name: work
        priority: 200
        rules: {operator: AND, on_unknown: no_match, conditions: [{type: systemone, name: role, label: work}]}
        modelRefs: [{model: mid}]
      - name: implement
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: mid}, {model: small}]
` + policy + `global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: ` + conversationHold + `
`
}

// readingScript answers each decision call with its next step: a role the
// model reads surely, "unsure:<role>" for one below the threshold, "no-role"
// for an answer that leaves the role out, or "timeout" for a call that runs
// out of time. The pace reads normal on every answered call but a "faster" or
// "deeper" one, which reads as asking.
type readingScript struct {
	mu    sync.Mutex
	steps []string
	asked int
}

func (s *readingScript) Decide(_ context.Context, _ string, _ modelservice.Request) (modelservice.Response, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	step := "work"
	if s.asked < len(s.steps) {
		step = s.steps[s.asked]
	}
	s.asked++
	answers := map[string]modelservice.Answer{
		classification.SystemOneQuestionID("pace"): {Type: "choice", Choice: "normal", Probabilities: map[string]float64{"normal": 0.9, "faster": 0.05, "deeper": 0.05}},
	}
	switch {
	case step == "timeout":
		return modelservice.Response{}, fmt.Errorf("decision model: %w", context.DeadlineExceeded)
	case step == "faster", step == "deeper":
		answers[classification.SystemOneQuestionID("pace")] = modelservice.Answer{Type: "choice", Choice: step, Probabilities: map[string]float64{step: 1}}
		answers[classification.SystemOneQuestionID("role")] = modelservice.Answer{Type: "choice", Choice: "ask", Probabilities: map[string]float64{"ask": 1}}
	case step == "no-role":
	case strings.HasPrefix(step, "unsure:"):
		role := strings.TrimPrefix(step, "unsure:")
		probabilities := map[string]float64{"plan": 0.25, "work": 0.25, "ask": 0.25}
		probabilities[role] = 0.26
		answers[classification.SystemOneQuestionID("role")] = modelservice.Answer{Type: "choice", Choice: role, Probabilities: probabilities}
	default:
		answers[classification.SystemOneQuestionID("role")] = modelservice.Answer{Type: "choice", Choice: step, Probabilities: map[string]float64{step: 1}}
	}
	return modelservice.Response{Answers: answers}, nil
}

func (s *readingScript) calls() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.asked
}

// noReadingRouter serves noReadingConfig(policy) with the decision model
// answering steps in turn.
func noReadingRouter(t *testing.T, policy string, steps ...string) (*OpenAIRouter, *readingScript) {
	t.Helper()
	router, _ := agentSessionRouter(t, noReadingConfig(policy))
	script := &readingScript{steps: steps}
	router.Classifier.SetDecisionDecider(script)
	return router, script
}

// requireNoReadingHold checks that an instruction the decision model gave no
// reading for cause kept model on decision with no switch, as protection's
// hold, and that Replay records it as the session staying for
// decision_unavailable.
func requireNoReadingHold(t *testing.T, turn agentTurn, decision, model, cause string) {
	t.Helper()
	require.Equal(t, model, turn.model)
	require.Equal(t, decision, turn.decision)
	require.Equal(t, cause, turn.ctx.noReadingCause)
	require.Equal(t, headers.TurnKindInstruction, turn.ctx.turnKind())
	require.Equal(t, selectionMethodHoldDecision, turn.ctx.VSRSelectionMethod)
	require.Equal(t, headers.LadderMoveKeep, requestLadderMove(turn.ctx))
	policy, _ := turn.ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
	require.Equal(t, decisionUnavailableReason, policy.Reason)
	record := buildReplayRoutingRecord(turn.ctx, "vllm-sr/auto", turn.model, turn.decision)
	require.Equal(t, replaySessionActionStay, record.RouteDiagnostics.SessionAction)
	require.Equal(t, decisionUnavailableReason, record.RouteDiagnostics.SessionReason)
}

// An instruction the decision model gives no role reading, because its call
// timed out or it read no role at or above the threshold, keeps the model
// and step its session holds instead of the catch-all decision's model, and
// its tool turns hold that step after it. An instruction the model reads
// routes as usual again.
func TestAnInstructionWithNoReadingKeepsItsSessionsStep(t *testing.T) {
	router, script := noReadingRouter(t, "    no_reading: {action: hold, rules: [role]}\n", "plan", "timeout", "unsure:work", "work")
	history := []map[string]any{agentUserText("Plan the cache migration.")}
	require.Equal(t, "top", routeAgentTurn(t, router, "s1", history).model)
	history = append(history, agentToolCall("toolu_1", "Read"), agentToolResult("toolu_1", "package cache"))
	require.Equal(t, "top", routeAgentTurn(t, router, "s1", history).model)

	history = append(history, agentAssistantText("Here is the plan."), agentUserText("Now write it."))
	timedOut := routeAgentTurn(t, router, "s1", history)
	requireNoReadingHold(t, timedOut, "plan", "top", "systemone_timeout")
	record := buildReplayRoutingRecord(timedOut.ctx, "vllm-sr/auto", timedOut.model, timedOut.decision)
	require.Equal(t, "systemone_timeout", record.RouteDiagnostics.SignalErrors["systemone:role"])

	history = append(history, agentToolCall("toolu_2", "Edit"), agentToolResult("toolu_2", "written"))
	calls := script.calls()
	tool := routeAgentTurn(t, router, "s1", history)
	require.Equal(t, "top", tool.model, "the held instruction's tool turn left its step")
	require.Equal(t, calls, script.calls(), "the held instruction's tool turn asked the decision model")

	history = append(history, agentAssistantText("It is written."), agentUserText("Next, the docs."))
	requireNoReadingHold(t, routeAgentTurn(t, router, "s1", history), "plan", "top", noReadingBelowThreshold)

	history = append(history, agentAssistantText("The docs are in."), agentUserText("Write the release notes."))
	read := routeAgentTurn(t, router, "s1", history)
	require.Equal(t, "mid", read.model)
	require.Equal(t, "work", read.decision)
	require.Empty(t, read.ctx.noReadingCause)
}

// A session that a decision moved up keeps the step it reached when the
// decision model gives its next instruction no reading. The decision's own
// move goes one step further up, to a rung that does not hold the session's
// model, so taking it for the held step refused the instruction with 503.
func TestAnInstructionWithNoReadingKeepsTheStepAMoveReached(t *testing.T) {
	router, _ := noReadingRouter(t, "    no_reading: {action: hold, rules: [role]}\n", "faster", "deeper", "timeout", "deeper")
	history := []map[string]any{agentUserText("Quickly, what does the cache do?")}
	require.Equal(t, "small", routeAgentTurn(t, router, "s1", history).model)
	history = append(history, agentAssistantText("It keeps entries."), agentUserText("Think harder about it."))
	moved := routeAgentTurn(t, router, "s1", history)
	require.Equal(t, "mid", moved.model)
	require.Equal(t, "deeper", moved.decision)

	history = append(history, agentAssistantText("It keeps entries until they expire."), agentUserText("And who evicts them?"))
	requireNoReadingHold(t, routeAgentTurn(t, router, "s1", history), "deeper", "mid", "systemone_timeout")

	history = append(history, agentAssistantText("A sweeper."), agentUserText("Think harder about that too."))
	require.Equal(t, "top", routeAgentTurn(t, router, "s1", history).model, "a reading moves the session on again")
}

// Without the policy, or with action route, an instruction with no reading
// routes the catch-all decision as it matched, which is the model the
// session held for none of its instructions.
func TestAnInstructionWithNoReadingRoutesTheCatchAllByDefault(t *testing.T) {
	for _, policy := range []string{"", "    no_reading: {action: route}\n"} {
		router, _ := noReadingRouter(t, policy, "plan", "timeout")
		history := []map[string]any{agentUserText("Plan the cache migration.")}
		require.Equal(t, "top", routeAgentTurn(t, router, "s1", history).model)
		history = append(history, agentAssistantText("Here is the plan."), agentUserText("Now write it."))
		turn := routeAgentTurn(t, router, "s1", history)
		require.Equal(t, "mid", turn.model, "policy %q", policy)
		require.Equal(t, "implement", turn.decision)
		require.Empty(t, turn.ctx.noReadingCause)
	}
}

// A session that holds no model starts on the policy's start: the step it
// names, the start decision as it selects when it names none, else the
// catch-all decision. Each records decision_unavailable as its reason.
func TestANewSessionWithNoReadingStartsOnItsRecipesStart(t *testing.T) {
	for _, tc := range []struct {
		name, policy, decision, model string
	}{
		{"a start step", "    no_reading: {action: hold, start: {decision: implement, model: small}}\n", "implement", "small"},
		{"a start decision", "    no_reading: {action: hold, start: {decision: plan}}\n", "plan", "top"},
		{"no start", "    no_reading: {action: hold}\n", "implement", "mid"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, _ := noReadingRouter(t, tc.policy, "timeout")
			turn := routeAgentTurn(t, router, "s1", []map[string]any{agentUserText("Look at the cache module.")})
			require.Equal(t, tc.model, turn.model)
			require.Equal(t, tc.decision, turn.decision)
			require.Equal(t, "systemone_timeout", turn.ctx.noReadingCause)
			policy, _ := turn.ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
			require.Equal(t, decisionUnavailableReason, policy.Reason)
			record := buildReplayRoutingRecord(turn.ctx, "vllm-sr/auto", turn.model, turn.decision)
			require.Equal(t, replaySessionActionEstablishBaseline, record.RouteDiagnostics.SessionAction)
			require.Equal(t, decisionUnavailableReason, record.RouteDiagnostics.SessionReason)
		})
	}
}

// A reading is any rule's answer that matched, unless rules names which
// count: with a role read surely but matched by no decision, or the pace
// read while the role went unanswered, the catch-all routes as usual; with
// rules: [role], the unanswered role is no reading.
func TestAReadingIsAnAnswerThatMatched(t *testing.T) {
	router, _ := noReadingRouter(t, "    no_reading: {action: hold}\n", "plan", "ask", "no-role")
	history := []map[string]any{agentUserText("Plan the cache migration.")}
	require.Equal(t, "top", routeAgentTurn(t, router, "s1", history).model)
	history = append(history, agentAssistantText("Here is the plan."), agentUserText("What is a TTL?"))
	asked := routeAgentTurn(t, router, "s1", history)
	require.Equal(t, "implement", asked.decision, "an instruction the model read was held")
	require.Empty(t, asked.ctx.noReadingCause)
	history = append(history, agentAssistantText("A time to live."), agentUserText("Now write it."))
	paced := routeAgentTurn(t, router, "s1", history)
	require.Empty(t, paced.ctx.noReadingCause, "the pace's reading did not count")

	router, _ = noReadingRouter(t, "    no_reading: {action: hold, rules: [role]}\n", "plan", "no-role")
	history = []map[string]any{agentUserText("Plan the cache migration.")}
	require.Equal(t, "top", routeAgentTurn(t, router, "s1", history).model)
	history = append(history, agentAssistantText("Here is the plan."), agentUserText("Now write it."))
	requireNoReadingHold(t, routeAgentTurn(t, router, "s1", history), "plan", "top", "systemone_missing_answer")
}

// The policy's names are checked against the recipe when it loads.
func TestTheNoReadingPolicyIsValidated(t *testing.T) {
	for _, tc := range []struct {
		policy, want string
	}{
		{"    no_reading: {action: keep}\n", `no_reading.action must be "route" or "hold", got "keep"`},
		{"    no_reading: {action: hold, rules: [mood]}\n", `no_reading.rules[0]: "mood" is not a request-stage systemone rule of the recipe`},
		{"    no_reading: {action: hold, start: {decision: review}}\n", `no_reading.start.decision: "review" is not a decision of the recipe`},
		{"    no_reading: {action: hold, start: {decision: plan, model: small}}\n", `no_reading.start: decision "plan" lists no modelRef "small" at that reasoning effort`},
		{"    no_reading: {action: hold, start: {decision: plan, reasoning_effort: high}}\n", `no_reading.start.reasoning_effort needs start.model`},
	} {
		_, err := config.ParseYAMLBytes([]byte(noReadingConfig(tc.policy)))
		require.ErrorContains(t, err, tc.want)
	}
	cfg, err := config.ParseYAMLBytes([]byte(noReadingConfig("    no_reading: {action: hold, rules: [role], start: {decision: implement, model: small}}\n")))
	require.NoError(t, err)
	policy := cfg.DefaultRecipe().Profile.NoReading
	require.True(t, policy.Holds())
	require.Equal(t, []string{"role"}, policy.Rules)
	exported := config.CanonicalRecipeFromRouting(*cfg.DefaultRecipe()).NoReading
	require.Equal(t, policy, exported)
}
