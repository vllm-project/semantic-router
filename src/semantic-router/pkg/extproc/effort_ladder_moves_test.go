package extproc

import (
	"context"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// effortLadderRefs is a ladder of (model, effort) steps: Haiku, Sonnet
// medium, Sonnet high, Opus medium, Opus high, Fable high, Fable max, then
// the other vendor's top model.
const effortLadderRefs = `
          - {model: haiku, use_reasoning: true, reasoning_effort: medium, rung: 0}
          - {model: sonnet, use_reasoning: true, reasoning_effort: medium, rung: 1}
          - {model: sonnet, use_reasoning: true, reasoning_effort: high, rung: 2}
          - {model: opus, use_reasoning: true, reasoning_effort: medium, rung: 3}
          - {model: opus, use_reasoning: true, reasoning_effort: high, rung: 4}
          - {model: fable, use_reasoning: true, reasoning_effort: high, rung: 5}
          - {model: fable, use_reasoning: true, reasoning_effort: max, rung: 6}
          - {model: astra, use_reasoning: true, reasoning_effort: high, rung: 7}`

// effortMovesConfig routes each instruction by the move the decision model
// gives it: wrong and deeper go one step up, different to the next model,
// faster one step down, keep and stay keep the held step, and start, work
// and top are fresh choices. Every move falls back to the catch-all decision
// of the same answers.
func effortMovesConfig(ladder string) string {
	return `version: v0.5
providers:
  defaults:
    model: sonnet
  models:
    - name: haiku
      api_format: messages
      reasoning: {family: claude-effort-adaptive}
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: anthropic-compatible}]
    - name: sonnet
      api_format: messages
      reasoning: {family: claude-effort-adaptive}
      backend_refs: [{endpoint: 127.0.0.1:8001, provider: anthropic-compatible}]
    - name: opus
      api_format: messages
      reasoning: {family: claude-effort-adaptive}
      backend_refs: [{endpoint: 127.0.0.1:8002, provider: anthropic-compatible}]
    - name: fable
      api_format: messages
      reasoning: {family: claude-effort-adaptive}
      backend_refs: [{endpoint: 127.0.0.1:8003, provider: anthropic-compatible}]
    - name: astra
      reasoning: {family: gpt-6-astra}
      backend_refs: [{endpoint: 127.0.0.1:8004, provider: openai-compatible, reasoning_transport: top_level_effort}]
    - name: qwen
      reasoning: {family: qwen3.8}
      backend_refs: [{endpoint: 127.0.0.1:8005, provider: vllm}]
    - name: gemma
      backend_refs: [{endpoint: 127.0.0.1:8006, provider: vllm}]
recipes:
  - name: default
    signals:
      systemone:
        - name: role
          question:
            type: choice
            instructions: What does the instruction ask for?
            choices: [{key: start}, {key: work}, {key: top}, {key: local}, {key: wrong}, {key: different}, {key: faster}, {key: deeper}, {key: keep}, {key: stay}]
          input: {history_turns: 1, render: text}
    decisions:
      - name: wrong
        priority: 900
        rules: {type: systemone, name: role, label: wrong}
        modelRefs:` + ladder + `
        retention: {move: up}
      - name: deeper
        priority: 850
        rules: {type: systemone, name: role, label: deeper}
        modelRefs:` + ladder + `
        retention: {move: up}
      - name: different
        priority: 800
        rules: {type: systemone, name: role, label: different}
        modelRefs:` + ladder + `
        retention: {move: next_model}
      - name: faster
        priority: 700
        rules: {type: systemone, name: role, label: faster}
        modelRefs:` + ladder + `
        retention: {move: down}
      - name: keep
        priority: 600
        rules: {type: systemone, name: role, label: keep}
        modelRefs:` + ladder + `
        retention: {move: keep}
      - name: stay
        priority: 500
        rules: {type: systemone, name: role, label: stay}
        modelRefs:
          - {model: sonnet, use_reasoning: true, reasoning_effort: medium}
          - {model: opus, use_reasoning: true, reasoning_effort: medium}
          - {model: astra, use_reasoning: true, reasoning_effort: high}
        retention: {keep_current_model: true}
      - name: start
        priority: 400
        rules: {type: systemone, name: role, label: start}
        modelRefs: [{model: sonnet, use_reasoning: true, reasoning_effort: medium}]
      - name: work
        priority: 400
        rules: {type: systemone, name: role, label: work}
        modelRefs: [{model: sonnet, use_reasoning: true, reasoning_effort: low}]
      - name: top
        priority: 400
        rules: {type: systemone, name: role, label: top}
        modelRefs: [{model: astra, use_reasoning: true, reasoning_effort: high}]
      - name: local
        priority: 400
        rules: {type: systemone, name: role, label: local}
        modelRefs: [{model: gemma}]
      - name: catch_all
        priority: 100
        rules:
          operator: OR
          conditions:
            - {type: systemone, name: role, label: wrong}
            - {type: systemone, name: role, label: deeper}
            - {type: systemone, name: role, label: different}
            - {type: systemone, name: role, label: faster}
            - {type: systemone, name: role, label: keep}
        modelRefs: [{model: haiku, use_reasoning: true, reasoning_effort: low}]
global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: {enabled: true, scope: conversation, hold_decision_on_tool_turns: true}
`
}

// effortStep is the (model, effort) a turn was routed to, what it did along
// the ladder, and the model switches the session has counted.
type effortStep struct {
	model, effort, move string
	switches            int
}

func (s effortStep) String() string {
	return s.model + "@" + s.effort + " " + s.move
}

// stepOf is the step a routed turn took: its model and the effort of the
// candidate it was routed to, "-" for none.
func stepOf(t *testing.T, router *OpenAIRouter, turn agentTurn) effortStep {
	t.Helper()
	candidate := turn.ctx.VSRSelectedCandidate
	require.NotNil(t, candidate, "turn routed to %s without a candidate", turn.model)
	effort := "-"
	if candidate.UseReasoning != nil && *candidate.UseReasoning {
		effort = router.getReasoningEffort(turn.ctx.decisionForCandidate(turn.model), turn.model)
	}
	return effortStep{
		model:    turn.model,
		effort:   effort,
		move:     requestLadderMove(turn.ctx),
		switches: sessionSnapshotOf(t, router, turn.ctx).SwitchCount,
	}
}

// walkLadder starts a session with first and gives each instruction of
// script, checking the step each takes, one decision call per instruction.
// It returns the session and its last turn.
func walkLadder(t *testing.T, ladder string, first effortStep, script []string, want []effortStep) (*ladderSession, agentTurn) {
	t.Helper()
	router, decider := agentSessionRouter(t, effortMovesConfig(ladder), script...)
	session := &ladderSession{t: t, router: router}
	turn := session.instruct("Plan the cache migration.")
	require.Equal(t, first, stepOf(t, router, turn), "first instruction")
	for index, step := range want {
		turn = session.instruct("Instruction " + script[index+1] + ".")
		got := stepOf(t, router, turn)
		require.Equal(t, step.String(), got.String(), "instruction %d: %s", index+2, script[index+1])
		require.Equal(t, step.switches, got.switches, "instruction %d: model switches", index+2)
		require.Equal(t, index+2, decider.calls(), "one decision call per instruction")
	}
	return session, turn
}

// "That's wrong" goes one step up: the effort first on the same model, the
// next model at its highest listed effort. Past the ladder's top the top
// model's effort still rises, to the highest it accepts, and only then does
// the move stay. An effort step is not a model switch.
func TestWrongAnswerRaisesTheEffortBeforeTheModel(t *testing.T) {
	script := []string{"start", "wrong", "wrong", "wrong", "wrong", "wrong", "wrong", "wrong", "wrong", "wrong"}
	walkLadder(t, effortLadderRefs, effortStep{"sonnet", "medium", headers.LadderMoveFresh, 0}, script, []effortStep{
		{"sonnet", "high", headers.LadderMoveEffortUp, 0},
		{"opus", "medium", headers.LadderMoveModelUp, 1},
		{"opus", "high", headers.LadderMoveEffortUp, 1},
		{"fable", "high", headers.LadderMoveModelUp, 2},
		{"fable", "max", headers.LadderMoveEffortUp, 2},
		{"astra", "high", headers.LadderMoveModelUp, 3},
		{"astra", "xhigh", headers.LadderMoveEffortUp, 3},
		{"astra", "max", headers.LadderMoveEffortUp, 3},
		{"astra", "max", headers.LadderMoveEnd, 3},
	})
}

// "Think deeper" is the same step up as "that's wrong".
func TestDeeperRaisesTheEffortOnTheSameModel(t *testing.T) {
	walkLadder(t, effortLadderRefs, effortStep{"sonnet", "medium", headers.LadderMoveFresh, 0},
		[]string{"start", "deeper", "deeper"}, []effortStep{
			{"sonnet", "high", headers.LadderMoveEffortUp, 0},
			{"opus", "medium", headers.LadderMoveModelUp, 1},
		})
}

// "Another approach" goes to the next model directly, at the first step the
// ladder lists for it, whatever effort the held model had; at the top, the
// nearest other model below, the other vendor's top.
func TestWantDifferentGoesToTheNextModel(t *testing.T) {
	script := []string{"start", "different", "wrong", "different", "different", "different", "different"}
	walkLadder(t, effortLadderRefs, effortStep{"sonnet", "medium", headers.LadderMoveFresh, 0}, script, []effortStep{
		{"opus", "medium", headers.LadderMoveModelUp, 1},
		{"opus", "high", headers.LadderMoveEffortUp, 1},
		{"fable", "high", headers.LadderMoveModelUp, 2},
		{"astra", "high", headers.LadderMoveModelUp, 3},
		{"fable", "max", headers.LadderMoveModelDown, 4},
		{"astra", "high", headers.LadderMoveModelUp, 5},
	})
}

// "Quicker" goes one step down: the effort first on the same model, a rung
// down at its lowest listed effort. Past the ladder's bottom the bottom
// model's effort still falls, to the lowest it accepts, and reasoning is
// never turned off.
func TestFasterLowersTheEffortBeforeTheModel(t *testing.T) {
	script := []string{"top", "faster", "faster", "faster", "faster", "faster", "faster", "faster", "faster", "faster"}
	walkLadder(t, effortLadderRefs, effortStep{"astra", "high", headers.LadderMoveFresh, 0}, script, []effortStep{
		{"fable", "max", headers.LadderMoveModelDown, 1},
		{"fable", "high", headers.LadderMoveEffortDown, 1},
		{"opus", "high", headers.LadderMoveModelDown, 2},
		{"opus", "medium", headers.LadderMoveEffortDown, 2},
		{"sonnet", "high", headers.LadderMoveModelDown, 3},
		{"sonnet", "medium", headers.LadderMoveEffortDown, 3},
		{"haiku", "medium", headers.LadderMoveModelDown, 4},
		{"haiku", "low", headers.LadderMoveEffortDown, 4},
		{"haiku", "low", headers.LadderMoveEnd, 4},
	})
}

// A step the ladder does not list, such as the low effort a fresh decision
// chose, sits among its model's listed steps by effort: up raises the
// effort to the model's next listed one, down goes a rung down. A new task
// is a fresh choice of its decision again.
func TestAnEffortTheLadderDoesNotListStillMoves(t *testing.T) {
	walkLadder(t, effortLadderRefs, effortStep{"sonnet", "low", headers.LadderMoveFresh, 0},
		[]string{"work", "wrong", "work", "faster", "wrong"}, []effortStep{
			{"sonnet", "medium", headers.LadderMoveEffortUp, 0},
			{"sonnet", "low", headers.LadderMoveFresh, 0},
			{"haiku", "medium", headers.LadderMoveModelDown, 1},
			{"sonnet", "medium", headers.LadderMoveModelUp, 2},
		})
}

// A keep, by move: keep or by keep_current_model, keeps the model and the
// effort the session holds, also where the keeping decision lists the model
// at another effort or not at all at that effort, and the tool turns after
// it stay on that step with no decision call.
func TestAKeepHoldsTheModelAndItsEffort(t *testing.T) {
	session, _ := walkLadder(t, effortLadderRefs, effortStep{"sonnet", "medium", headers.LadderMoveFresh, 0},
		[]string{"start", "wrong", "keep", "stay", "wrong", "wrong", "wrong", "wrong", "wrong", "wrong", "keep", "stay"}, []effortStep{
			{"sonnet", "high", headers.LadderMoveEffortUp, 0},
			{"sonnet", "high", headers.LadderMoveKeep, 0},
			{"sonnet", "high", headers.LadderMoveKeep, 0},
			{"opus", "medium", headers.LadderMoveModelUp, 1},
			{"opus", "high", headers.LadderMoveEffortUp, 1},
			{"fable", "high", headers.LadderMoveModelUp, 2},
			{"fable", "max", headers.LadderMoveEffortUp, 2},
			{"astra", "high", headers.LadderMoveModelUp, 3},
			{"astra", "xhigh", headers.LadderMoveEffortUp, 3},
			{"astra", "xhigh", headers.LadderMoveKeep, 3},
			{"astra", "xhigh", headers.LadderMoveKeep, 3},
		})
	router := session.router
	loop := append(slices.Clone(session.messages), agentToolCall("r1", "Read"), agentToolResult("r1", "package cache"))
	for _, messages := range [][]map[string]any{loop, append(slices.Clone(loop), agentToolCall("r2", "Grep"), agentToolResult("r2", "3 matches"))} {
		turn := routeAgentTurn(t, router, "s1", messages)
		require.Equal(t, "astra@xhigh hold", stepOf(t, router, turn).String(), "a tool turn after the keep holds its step")
		require.Equal(t, selectionMethodHoldDecision, turn.ctx.VSRSelectionMethod)
	}
}

// A tool turn after a move to a step the ladder does not list holds that
// step, with no decision call, and fails over to the nearest rung with
// another model.
func TestAToolTurnHoldsAStepTheLadderDoesNotList(t *testing.T) {
	script := []string{"top", "wrong"}
	router, decider := agentSessionRouter(t, effortMovesConfig(effortLadderRefs), script...)
	session := &ladderSession{t: t, router: router}
	session.instruct("Plan the cache migration.")
	turn := session.instruct("That's wrong, think harder.")
	require.Equal(t, "astra@xhigh effort_up", stepOf(t, router, turn).String())
	require.Equal(t, []string{"astra", "fable"}, eligibleModels(turn.ctx), "past the top, the step fails over to the rung below")
	loop := append(slices.Clone(session.messages), agentToolCall("r1", "Read"), agentToolResult("r1", "package cache"))
	held := routeAgentTurn(t, router, "s1", loop)
	require.Equal(t, "astra@xhigh hold", stepOf(t, router, held).String())
	require.Equal(t, []string{"astra", "fable"}, eligibleModels(held.ctx))
	require.Equal(t, 2, decider.calls(), "a tool turn asks no decision")
}

// A step's failover is the other models of its rung, or for a step alone on
// its rung the nearest rungs with another model, the rung above first: the
// same model at another effort is no failover.
func TestAStepAloneOnItsRungFailsOverToTheNearestOtherModels(t *testing.T) {
	_, kept := walkLadder(t, effortLadderRefs, effortStep{"sonnet", "medium", headers.LadderMoveFresh, 0},
		[]string{"start", "different", "different", "wrong", "keep"}, []effortStep{
			{"opus", "medium", headers.LadderMoveModelUp, 1},
			{"fable", "high", headers.LadderMoveModelUp, 2},
			{"fable", "max", headers.LadderMoveEffortUp, 2},
			{"fable", "max", headers.LadderMoveKeep, 2},
		})
	var candidates []string
	for _, ref := range kept.ctx.VSREligibleModelRefs {
		candidates = append(candidates, ref.Model+"@"+ref.ReasoningEffort)
	}
	require.Equal(t, []string{"fable@max", "astra@high", "opus@high"}, candidates)
}

// The failover of each step of the ladder.
func TestEachLadderStepsFailover(t *testing.T) {
	router, _ := agentSessionRouter(t, effortMovesConfig(effortLadderRefs), "start")
	keep := &router.Config.Decisions[4]
	require.Equal(t, "keep", keep.Name)
	for _, tc := range []struct {
		step     config.ModelRef
		failover []string
	}{
		{effortRef("haiku", "medium", 0), []string{"sonnet@medium"}},
		{effortRef("sonnet", "medium", 1), []string{"opus@medium", "haiku@medium"}},
		{effortRef("sonnet", "high", 2), []string{"opus@medium", "haiku@medium"}},
		{effortRef("fable", "high", 5), []string{"astra@high", "opus@high"}},
		{effortRef("fable", "max", 6), []string{"astra@high", "opus@high"}},
		{effortRef("astra", "high", 7), []string{"fable@max"}},
		{effortRef("astra", "max", 0), []string{"fable@max"}},
		{effortRef("sonnet", "low", 0), []string{"opus@medium", "haiku@medium"}},
	} {
		place, ok := router.placeOnLadder(keep.ModelRefs, tc.step)
		require.True(t, ok, tc.step.Model)
		move := router.ladderMove(keep.ModelRefs, tc.step, place, config.RetentionMoveKeep, true)
		var failover []string
		for _, ref := range move.failover {
			failover = append(failover, ref.Model+"@"+ref.ReasoningEffort)
		}
		require.Equal(t, tc.failover, failover, "%s@%s", tc.step.Model, tc.step.ReasoningEffort)
		require.Equal(t, tc.step.ReasoningEffort, move.to.ReasoningEffort)
	}
}

// A step up to a rung that lists the held model at the next effort beside
// another model keeps the held model, effort first, with the other model as
// its failover, whichever the rung lists first.
func TestAStepUpKeepsTheModelWhereItsRungListsIt(t *testing.T) {
	ladder := `
          - {model: sonnet, use_reasoning: true, reasoning_effort: medium, rung: 0}
          - {model: astra, use_reasoning: true, reasoning_effort: high, rung: 1}
          - {model: sonnet, use_reasoning: true, reasoning_effort: high, rung: 1}`
	router, _ := agentSessionRouter(t, effortMovesConfig(ladder), "start")
	up := &router.Config.Decisions[0]
	held := effortRef("sonnet", "medium", 0)
	place, ok := router.placeOnLadder(up.ModelRefs, held)
	require.True(t, ok)
	move := router.ladderMove(up.ModelRefs, held, place, config.RetentionMoveUp, true)
	require.Equal(t, headers.LadderMoveEffortUp, move.ladder)
	var rung []string
	for _, ref := range move.rung {
		rung = append(rung, ref.Model+"@"+ref.ReasoningEffort)
	}
	require.Equal(t, []string{"sonnet@high", "astra@high"}, rung)
}

func effortRef(model, effort string, rung int) config.ModelRef {
	on := true
	return config.ModelRef{Model: model, Rung: rung, ModelReasoningControl: config.ModelReasoningControl{UseReasoning: &on, ReasoningEffort: effort}}
}

// Past the top, the effort rises only to levels the model accepts: Qwen's
// family skips high, so medium goes to xhigh, then the move stays.
func TestAMovePastTheTopTakesOnlyTheEffortsTheModelAccepts(t *testing.T) {
	ladder := `
          - {model: haiku, use_reasoning: true, reasoning_effort: medium, rung: 0}
          - {model: qwen, use_reasoning: true, reasoning_effort: medium, rung: 1}`
	router, _ := agentSessionRouter(t, effortMovesConfig(ladder), "start")
	up := &router.Config.Decisions[0]
	require.Equal(t, "wrong", up.Name)
	qwen := effortRef("qwen", "medium", 1)
	for _, want := range []string{"xhigh", ""} {
		place, ok := router.placeOnLadder(up.ModelRefs, qwen)
		require.True(t, ok)
		move := router.ladderMove(up.ModelRefs, qwen, place, config.RetentionMoveUp, true)
		if want == "" {
			require.Equal(t, headers.LadderMoveEnd, move.ladder)
			require.Equal(t, qwen.ReasoningEffort, move.to.ReasoningEffort)
			break
		}
		require.Equal(t, headers.LadderMoveEffortUp, move.ladder)
		require.Equal(t, want, move.to.ReasoningEffort)
		qwen = move.to
	}
}

// Under reasoning_effort_policy: never a move past the ladder's ends takes no
// effort step, since the Router sends no effort of its own.
func TestTheNeverPolicyTakesNoEffortStepPastTheTop(t *testing.T) {
	document := strings.Replace(effortMovesConfig(effortLadderRefs), "  defaults:\n    model: sonnet\n",
		"  defaults:\n    model: sonnet\n    reasoning_effort_policy: never\n", 1)
	router, _ := agentSessionRouter(t, document, "top", "wrong", "wrong")
	session := &ladderSession{t: t, router: router}
	require.Equal(t, "astra@high fresh", stepOf(t, router, session.instruct("Plan the cache migration.")).String())
	require.Equal(t, "astra@high end", stepOf(t, router, session.instruct("That's wrong.")).String())
}

// A provider binding that lists the efforts it takes narrows the efforts a
// move past the ladder's ends can reach.
func TestAProviderBindingNarrowsTheEffortsAModelAccepts(t *testing.T) {
	router, _ := agentSessionRouter(t, effortMovesConfig(effortLadderRefs), "start")
	require.Equal(t, []string{"low", "medium", "high", "xhigh", "max"}, router.acceptedEfforts("astra"))
	for _, endpoint := range router.Config.ModelConfig["astra"].PreferredEndpoints {
		profile := router.Config.ProviderProfiles[endpoint]
		profile.ReasoningEfforts = []string{"low", "medium", "high"}
		router.Config.ProviderProfiles[endpoint] = profile
	}
	require.Equal(t, []string{"low", "medium", "high"}, router.acceptedEfforts("astra"))
	top := effortRef("astra", "high", 7)
	_, ok := router.adjacentEffort(top, 1)
	require.False(t, ok, "high is the highest effort the binding takes")
	down, ok := router.adjacentEffort(top, -1)
	require.True(t, ok)
	require.Equal(t, "medium", down.ReasoningEffort)
	require.Empty(t, router.acceptedEfforts("gemma"), "a model without a reasoning family has no effort control")
}

// A model without effort control is one step wherever the ladder lists it:
// a move up from it goes to the next model, past its other listed rungs, and
// a move down at the bottom stays.
func TestAModelWithoutEffortControlIsOneStep(t *testing.T) {
	ladder := `
          - {model: gemma, rung: 0}
          - {model: gemma, use_reasoning: true, reasoning_effort: high, rung: 1}
          - {model: sonnet, use_reasoning: true, reasoning_effort: medium, rung: 2}
          - {model: sonnet, use_reasoning: true, reasoning_effort: high, rung: 3}`
	walkLadder(t, ladder, effortStep{"gemma", "-", headers.LadderMoveFresh, 0},
		[]string{"local", "faster", "wrong", "faster", "faster"}, []effortStep{
			{"gemma", "-", headers.LadderMoveEnd, 0},
			{"sonnet", "medium", headers.LadderMoveModelUp, 1},
			{"gemma", "high", headers.LadderMoveModelDown, 2},
			{"gemma", "high", headers.LadderMoveEnd, 2},
		})
}

// scriptedChoices is a decision model that answers each call's choice
// questions with the next of their scripted choices, by rule.
type scriptedChoices struct {
	mu     sync.Mutex
	calls  int
	script map[string][]string
}

func (s *scriptedChoices) Decide(_ context.Context, _ string, _ modelservice.Request) (modelservice.Response, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	answers := map[string]modelservice.Answer{}
	for rule, choices := range s.script {
		choice := choices[min(s.calls, len(choices)-1)]
		answers[classification.SystemOneQuestionID(rule)] = modelservice.Answer{Type: "choice", Choice: choice, Probabilities: map[string]float64{choice: 1}}
	}
	s.calls++
	return modelservice.Response{Answers: answers}, nil
}

// paceRule is the pace question of config/fragments/signal/systemone/pace.yaml.
func paceRule(t *testing.T) string {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	data, err := os.ReadFile(filepath.Join(filepath.Dir(file), "../../../../config/fragments/signal/systemone/pace.yaml"))
	require.NoError(t, err)
	at := strings.Index(string(data), "        - name: pace")
	require.GreaterOrEqual(t, at, 0, "the fragment asks no pace question")
	return string(data)[at:]
}

// paceMovesConfig is effortMovesConfig with the canonical pace question
// beside the role question, and decisions that move one step down on
// faster and one step up on deeper, above the role's.
func paceMovesConfig(t *testing.T) string {
	t.Helper()
	return strings.Replace(effortMovesConfig(effortLadderRefs), "          input: {history_turns: 1, render: text}\n    decisions:\n",
		"          input: {history_turns: 1, render: text, max_state_bytes: 8000}\n"+paceRule(t)+`    decisions:
      - name: pace-faster
        priority: 1000
        rules: {type: systemone, name: pace, label: faster}
        modelRefs:`+effortLadderRefs+`
        retention: {move: down}
      - name: pace-deeper
        priority: 950
        rules: {type: systemone, name: pace, label: deeper}
        modelRefs:`+effortLadderRefs+`
        retention: {move: up}
`, 1)
}

// The pace question, asked in the instruction's one decision call, moves the
// session along its ladder: faster one step down, deeper one step up, and
// normal leaves the step to the other decisions.
func TestThePaceQuestionMovesTheEffort(t *testing.T) {
	router, _ := agentSessionRouter(t, paceMovesConfig(t))
	decider := &scriptedChoices{script: map[string][]string{
		"role": {"start", "keep", "keep", "keep", "keep"},
		"pace": {"normal", "deeper", "deeper", "faster", "normal"},
	}}
	router.Classifier.SetDecisionDecider(decider)
	session := &ladderSession{t: t, router: router}
	for index, want := range []effortStep{
		{"sonnet", "medium", headers.LadderMoveFresh, 0},
		{"sonnet", "high", headers.LadderMoveEffortUp, 0},
		{"opus", "medium", headers.LadderMoveModelUp, 1},
		{"sonnet", "high", headers.LadderMoveModelDown, 2},
		{"sonnet", "high", headers.LadderMoveKeep, 2},
	} {
		got := stepOf(t, router, session.instruct("Instruction."))
		require.Equal(t, want.String(), got.String(), "instruction %d", index+1)
		require.Equal(t, want.switches, got.switches, "instruction %d: model switches", index+1)
		require.Equal(t, index+1, decider.calls, "one decision call per instruction")
	}
}

// quotedCue is a phrase a question's option quotes as an example of itself.
var quotedCue = regexp.MustCompile(`"([^"]+)"`)

// mentions reports whether instruction, in lower case, contains cue, where
// an ellipsis in the cue stands for any text.
func mentions(instruction, cue string) bool {
	for _, part := range strings.Split(strings.ToLower(cue), "...") {
		at := strings.Index(instruction, part)
		if at < 0 {
			return false
		}
		instruction = instruction[at+len(part):]
	}
	return true
}

// cueReader is a decision model that knows only what the pace question it
// is sent says: it answers the option whose quoted cues the current
// instruction mentions, normal when none does, and fails an instruction
// that two options claim. It records the option that claimed each
// instruction, "" for none. It answers the role question start on a
// session's first instruction and keep after it.
type cueReader struct {
	t      *testing.T
	mu     sync.Mutex
	calls  int
	paces  []string
	claims []string
	sawCue bool
}

func (c *cueReader) Decide(_ context.Context, _ string, request modelservice.Request) (modelservice.Response, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	instruction := request.State
	if at := strings.LastIndex(instruction, "Current instruction:\n"); at >= 0 {
		instruction = instruction[at+len("Current instruction:\n"):]
	}
	instruction = strings.ToLower(instruction)
	role := "keep"
	if c.calls == 0 {
		role = "start"
	}
	c.calls++
	answers := map[string]modelservice.Answer{
		classification.SystemOneQuestionID("role"): {Type: "choice", Choice: role, Probabilities: map[string]float64{role: 1}},
	}
	for _, question := range request.Questions {
		if question.ID != classification.SystemOneQuestionID("pace") {
			continue
		}
		var claimed []string
		for _, option := range question.Choices {
			for _, cue := range quotedCue.FindAllStringSubmatch(option.Description, -1) {
				c.sawCue = true
				if mentions(instruction, cue[1]) {
					claimed = append(claimed, option.Key)
					break
				}
			}
		}
		pace, claim := "normal", ""
		switch {
		case len(claimed) == 1:
			pace, claim = claimed[0], claimed[0]
		case len(claimed) > 1:
			c.t.Errorf("the pace options %v all claim %q", claimed, instruction)
		}
		c.paces = append(c.paces, pace)
		c.claims = append(c.claims, claim)
		answers[question.ID] = modelservice.Answer{Type: "choice", Choice: pace, Probabilities: map[string]float64{pace: 1}}
	}
	return modelservice.Response{Answers: answers}, nil
}

// The canonical pace rule counts only an explicit ask for speed or depth:
// "quicker", "just the answer", "skip the explanation", "faster" and
// "hurry" move one step down and "think harder" one step up. A
// continuation that limits the answer's length or format (a word count,
// "shorter", a Slack version, bullet points) and a quick question on
// another topic ("Unrelated quick question while I have you: ...? One
// sentence.") are normal, by an example the normal option quotes, and keep
// the step. The decision model here knows only the cues the rule's options
// quote, as the Router sends them.
func TestThePaceRuleCountsOnlyAnExplicitAskForSpeedOrDepth(t *testing.T) {
	router, _ := agentSessionRouter(t, paceMovesConfig(t))
	// A first instruction holds no step to move from, so nobody asks its pace.
	decider := &cueReader{t: t, paces: []string{""}, claims: []string{""}}
	router.Classifier.SetDecisionDecider(decider)
	session := &ladderSession{t: t, router: router}
	for index, step := range []struct {
		instruction, pace, claimedBy string
		want                         effortStep
	}{
		{"Plan the cache migration.", "", "", effortStep{"sonnet", "medium", headers.LadderMoveFresh, 0}},
		{"Good. Now give me the Slack version: at most 120 words, keeping every fact.", "normal", "normal", effortStep{"sonnet", "medium", headers.LadderMoveKeep, 0}},
		{"Make it shorter, as bullet points.", "normal", "normal", effortStep{"sonnet", "medium", headers.LadderMoveKeep, 0}},
		{"Now the same summary as three bullet points for the release notes.", "normal", "normal", effortStep{"sonnet", "medium", headers.LadderMoveKeep, 0}},
		{"Unrelated quick question while I have you: what does HTTP 425 mean? One sentence.", "normal", "normal", effortStep{"sonnet", "medium", headers.LadderMoveKeep, 0}},
		{"Think harder about the eviction edge cases.", "deeper", "deeper", effortStep{"sonnet", "high", headers.LadderMoveEffortUp, 0}},
		{"Quicker please, just the answer.", "faster", "faster", effortStep{"sonnet", "medium", headers.LadderMoveEffortDown, 0}},
		{"Skip the explanation and give me the command.", "faster", "faster", effortStep{"haiku", "medium", headers.LadderMoveModelDown, 1}},
		{"Hurry, we ship in ten minutes.", "faster", "faster", effortStep{"haiku", "low", headers.LadderMoveEffortDown, 1}},
		{"Faster, please.", "faster", "faster", effortStep{"haiku", "low", headers.LadderMoveEnd, 1}},
	} {
		got := stepOf(t, router, session.instruct(step.instruction))
		require.Equal(t, step.pace, decider.paces[len(decider.paces)-1], "%q", step.instruction)
		require.Equal(t, step.claimedBy, decider.claims[len(decider.claims)-1], "the option that claims %q", step.instruction)
		require.Equal(t, step.want.String(), got.String(), "instruction %d: %q", index+1, step.instruction)
		require.Equal(t, index+1, decider.calls, "one decision call per instruction")
	}
	require.True(t, decider.sawCue, "the pace options quote their cues")
}

// A next_model ladder of one model loads, since one recipe must not keep a
// whole configuration from loading, and its move never leaves the model.
func TestNextModelOnALadderOfOneModelKeepsTheStep(t *testing.T) {
	walkLadder(t, `
          - {model: sonnet, use_reasoning: true, reasoning_effort: medium, rung: 0}
          - {model: sonnet, use_reasoning: true, reasoning_effort: high, rung: 1}`,
		effortStep{"sonnet", "medium", headers.LadderMoveFresh, 0}, []string{"start", "different", "wrong"}, []effortStep{
			{"sonnet", "medium", headers.LadderMoveEnd, 0},
			{"sonnet", "high", headers.LadderMoveEffortUp, 0},
		})
}

// A move routes to the step it names even when the session's current model
// holds a warm prompt cache that the switch guard says a switch would not
// recover: "another approach" from sonnet@high takes opus@medium, not
// sonnet@high, which opus@medium's rung lists as its failover.
func TestAMoveIsNotHeldBackByTheCurrentModelsCache(t *testing.T) {
	yaml := effortMovesConfig(effortLadderRefs)
	priced := func(model, price string) {
		old := "    - name: " + model + "\n      api_format: messages\n"
		require.Contains(t, yaml, old)
		yaml = strings.Replace(yaml, old, old+"      pricing: {currency: USD, prompt_per_1m: "+price+", cached_input_per_1m: 0.3, cache_write_per_1m: 3.75, completion_per_1m: 15}\n", 1)
	}
	priced("sonnet", "3")
	priced("opus", "2.7")
	yaml = strings.Replace(yaml, "protection: {enabled: true, scope: conversation, hold_decision_on_tool_turns: true}",
		"protection: {enabled: true, scope: conversation, hold_decision_on_tool_turns: true, tuning: {min_turns_before_switch: 0, switch_margin: 0, stability_weight: 0}}", 1)
	router, _ := agentSessionRouter(t, yaml, "start", "deeper", "different")
	session := &ladderSession{t: t, router: router}
	session.instruct("Plan it.")
	first := session.instruct("Think it through.")
	require.Equal(t, effortStep{"sonnet", "high", headers.LadderMoveEffortUp, 0}, stepOf(t, router, first))
	identity, ok := router.protectionIdentity(first.ctx, router.Config.RouterLearning.Protection)
	require.True(t, ok)
	sessiontelemetry.RecordSessionUsage(sessiontelemetry.SessionUsageParams{
		SessionID: config.RoutingNamespaceKey(first.ctx.Routing.RecipeName(), identity.memoryKey), Model: "sonnet",
		PromptTokens: 20000, CachedPromptTokens: 18000, CacheWriteTokens: 1000, CompletionTokens: 500, CacheReported: true,
		Timestamp: time.Now(),
	})
	other := session.instruct("Try another approach.")
	policy := other.ctx.VSRLearningPolicy
	require.Equal(t, effortStep{"opus", "medium", headers.LadderMoveModelUp, 1}, stepOf(t, router, other),
		"protection %s/%s", policy.String("action"), policy.String("reason"))
}

// A kept client effort fits the efforts every provider binding of its model
// takes, the same set a ladder steps through, not only its family's levels.
func TestAKeptEffortFitsTheProviderBinding(t *testing.T) {
	router, _ := agentSessionRouter(t, effortMovesConfig(effortLadderRefs), "start")
	for _, endpoint := range router.Config.ModelConfig["astra"].PreferredEndpoints {
		profile := router.Config.ProviderProfiles[endpoint]
		profile.ReasoningEfforts = []string{"low", "medium", "high"}
		router.Config.ProviderProfiles[endpoint] = profile
	}
	request := &llmprotocol.Request{ReasoningEffort: "max"}
	require.True(t, router.keepClientEffort(request, "astra"))
	require.Equal(t, "high", request.ReasoningEffort, "max is in the family but not in the binding")
}
