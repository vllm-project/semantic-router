package extproc

import (
	"context"
	"regexp"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// gateQuestion is a choice question on the instruction questions' input.
func gateQuestion(name string, keys ...string) string {
	question := "        - name: " + name + "\n          description: The instruction's " + name + ".\n          question:\n            type: choice\n" +
		"            instructions: What is the instruction's " + name + "?\n            choices:\n"
	for _, key := range keys {
		question += "              - key: " + key + "\n"
	}
	return question + "          input: {history_turns: 1, render: text, max_state_bytes: 8000, session_memory: segment}\n"
}

// freshGateConfig routes an agent session's instructions by a work decision
// on ladder's models and, on "wrong", by an escalate decision that moves up
// ladder, under the session policy with a calibrated fresh gate. mode turns
// the decisions' gate on, from fast to sonnet.
func freshGateConfig(t *testing.T, mode, ladder string) string {
	t.Helper()
	models := regexp.MustCompile(`, rung: \d+`).ReplaceAllString(ladder, "")
	gate := ""
	if mode != "" {
		gate = "        session_policy: {fresh_gate: {mode: " + mode + ", model: fast, otherwise: sonnet}}\n"
	}
	return `version: v0.5
providers:
  defaults:
    model: sonnet
  models:
    - name: fast
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: vllm}]
      pricing: {currency: USD, prompt_per_1m: 1, completion_per_1m: 5}
    - name: sonnet
      backend_refs: [{endpoint: 127.0.0.1:8001, provider: vllm}]
      pricing: {currency: USD, prompt_per_1m: 3, completion_per_1m: 15}
    - name: opus
      backend_refs: [{endpoint: 127.0.0.1:8002, provider: vllm}]
      pricing: {currency: USD, prompt_per_1m: 5, completion_per_1m: 25}
recipes:
  - name: default
    signals:
      keywords:
        - name: wrong_cue
          operator: OR
          keywords: ["wrong"]
          case_sensitive: false
      systemone:
` + sessionQuestion(t, "continuity.yaml", "continuity") + sessionQuestion(t, "task-type.yaml", "task_type") +
		gateQuestion("complexity", "easy", "medium", "hard") + gateQuestion("role", "plan", "work", "judge", "ask") + `    decisions:
      - name: escalate
        priority: 900
        rules: {operator: AND, conditions: [{type: keyword, name: wrong_cue}]}
        modelRefs: ` + ladder + `
        retention: {move: up}
` + gate + `      - name: work
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: ` + models + `
` + gate + `global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection:
        enabled: true
        hold_decision_on_tool_turns: true
        session_policy:
          enabled: true
          questions: {complexity: complexity, role: role}
          fresh_gate: {calibration_id: gate-test@1, score_threshold: -0.81, type_threshold: 0.5, code_harnesses: [claude_code]}
`
}

// gateAnswers answers each call with the answers of the turn the test is on.
type gateAnswers struct {
	mu    sync.Mutex
	turns []map[string]map[string]float64
	turn  int
}

func (a *gateAnswers) next() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.turn++
}

func (a *gateAnswers) Decide(context.Context, string, modelservice.Request) (modelservice.Response, error) {
	a.mu.Lock()
	defer a.mu.Unlock()
	answers := map[string]modelservice.Answer{}
	for question, probabilities := range a.turns[min(a.turn, len(a.turns)-1)] {
		best := ""
		for key, probability := range probabilities {
			if best == "" || probability > probabilities[best] {
				best = key
			}
		}
		answers[classification.SystemOneQuestionID(question)] = modelservice.Answer{Type: "choice", Choice: best, Probabilities: probabilities}
	}
	return modelservice.Response{Answers: answers}, nil
}

func freshGateRouter(t *testing.T, document string, answers *gateAnswers) *OpenAIRouter {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	cfg, err := config.ParseYAMLBytes([]byte(document))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	classifier.SetDecisionDecider(answers)
	return &OpenAIRouter{Config: cfg, Classifier: classifier}
}

// newTask answers a new task of the given kinds of work, complexity and role.
func newTask(taskType, complexity, role map[string]float64) map[string]map[string]float64 {
	return map[string]map[string]float64{"continuity": {"new": 0.9}, "task_type": taskType, "complexity": complexity, "role": role}
}

var (
	codeWork      = map[string]float64{"code": 0.8, "knowledge": 0.1, "writing": 0.05, "other": 0.05}
	knowledgeWork = map[string]float64{"code": 0.1, "knowledge": 0.8, "writing": 0.05, "other": 0.05}
	easy          = map[string]float64{"easy": 0.7, "medium": 0.2, "hard": 0.1}
	hard          = map[string]float64{"easy": 0.02, "medium": 0.08, "hard": 0.9}
	asking        = map[string]float64{"plan": 0.1, "work": 0.6, "judge": 0.1, "ask": 0.2}
	working       = map[string]float64{"plan": 0.1, "work": 0.85, "judge": 0.04, "ask": 0.01}
)

const freshGateLadder = "[{model: sonnet, rung: 1}, {model: fast, rung: 0}, {model: opus, rung: 2}]"

// In apply mode a new coding task whose answers clear the threshold starts on
// the gate's model, and every other new task on its otherwise model; the
// trace says what the gate read and did.
func TestTheFreshGateStartsConfidentCodingWorkOnItsModel(t *testing.T) {
	for name, task := range map[string]struct {
		answers map[string]map[string]float64
		model   string
		code    bool
		score   float64
	}{
		"easy code":      {newTask(codeWork, easy, asking), "fast", true, 0.8},
		"hard code":      {newTask(codeWork, hard, working), "sonnet", true, -0.87},
		"easy knowledge": {newTask(knowledgeWork, easy, asking), "sonnet", false, 0.8},
	} {
		t.Run(name, func(t *testing.T) {
			router := freshGateRouter(t, freshGateConfig(t, config.FreshGateModeApply, freshGateLadder), &gateAnswers{turns: []map[string]map[string]float64{task.answers}})
			turn := answered(t, router, t.Name(), []map[string]any{agentUserText("Add a unit test for the parser.")}, 30000, 0)
			require.Equal(t, task.model, turn.model)
			gate := turn.ctx.routingMemory.trace.Gate
			require.NotNil(t, gate)
			require.Equal(t, sessionpolicy.GateTrace{
				Mode: config.FreshGateModeApply, CalibrationID: "gate-test@1", Code: task.code, TypeSource: sessionpolicy.GateTypeQuestion,
				PCode: task.answers["task_type"]["code"], Score: task.score, Threshold: -0.81, Pass: task.model == "fast", Model: task.model, Applied: true,
			}, *gate)
			require.Equal(t, map[string]interface{}{
				"mode": "apply", "calibration_id": "gate-test@1", "code": task.code, "type_source": "question", "p_code": task.answers["task_type"]["code"],
				"score": task.score, "threshold": -0.81, "pass": task.model == "fast", "model": task.model, "applied": true,
			}, sessionPolicyTraceForReplay(turn.ctx)["fresh_gate"])
		})
	}
}

// In observe mode the gate records what it would do and the decision's own
// selection stands.
func TestTheFreshGateInObserveModeOnlyRecords(t *testing.T) {
	answers := &gateAnswers{turns: []map[string]map[string]float64{newTask(codeWork, easy, asking)}}
	own := answered(t, freshGateRouter(t, freshGateConfig(t, "", freshGateLadder), answers), t.Name(), []map[string]any{agentUserText("Add a unit test.")}, 30000, 0)
	require.NotEqual(t, "fast", own.model, "the decision's own choice is another model than the gate's")

	observed := answered(t, freshGateRouter(t, freshGateConfig(t, config.FreshGateModeObserve, freshGateLadder), answers), t.Name()+"-observe",
		[]map[string]any{agentUserText("Add a unit test.")}, 30000, 0)
	require.Equal(t, own.model, observed.model)
	gate := observed.ctx.routingMemory.trace.Gate
	require.NotNil(t, gate)
	require.Equal(t, config.FreshGateModeObserve, gate.Mode)
	require.True(t, gate.Pass)
	require.Equal(t, "fast", gate.Model)
	require.False(t, gate.Applied)
	require.Nil(t, own.ctx.routingMemory.trace.Gate, "a decision without the gate records none")
}

// An instruction that goes on with the open task is no fresh choice: the
// gate leaves it alone.
func TestTheFreshGateLeavesAContinuingInstructionAlone(t *testing.T) {
	answers := &gateAnswers{turns: []map[string]map[string]float64{
		newTask(knowledgeWork, easy, asking),
		{"continuity": {"continues": 0.9}, "task_type": codeWork, "complexity": easy, "role": asking},
	}}
	router := freshGateRouter(t, freshGateConfig(t, config.FreshGateModeApply, freshGateLadder), answers)
	messages := []map[string]any{agentUserText("Explain the cache design.")}
	first := answered(t, router, t.Name(), messages, 30000, 0)
	require.Equal(t, "sonnet", first.model)
	answers.next()
	messages = append(messages, agentAssistantText("Here is the design."), agentUserText("Go on with the eviction part."))
	second := answered(t, router, t.Name(), messages, 32000, 29000)
	require.Nil(t, second.ctx.routingMemory.trace.Gate)
}

// A failure on the gate's model moves up to its otherwise model, not to the
// next rung: on a ladder that puts opus above fast, "wrong" after an answer
// from fast goes to sonnet. Without the gate it goes to opus, and the
// policy's model_up names sonnet either way the gate is on.
func TestAFailureOnTheGatesModelMovesUpToItsOtherwiseModel(t *testing.T) {
	const ladder = "[{model: fast, rung: 0}, {model: opus, rung: 1}, {model: sonnet, rung: 2}]"
	for mode, want := range map[string]string{config.FreshGateModeApply: "sonnet", "": "opus"} {
		answers := &gateAnswers{turns: []map[string]map[string]float64{
			newTask(codeWork, easy, asking),
			{"continuity": {"continues": 0.9}, "task_type": codeWork, "complexity": easy, "role": asking},
		}}
		router := freshGateRouter(t, freshGateConfig(t, mode, ladder), answers)
		session := t.Name() + "-" + mode
		messages := []map[string]any{agentUserText("Add a unit test for the parser.")}
		first := answered(t, router, session, messages, 30000, 0)
		require.Equal(t, "fast", first.model, "mode %q", mode)
		answers.next()
		messages = append(messages, agentAssistantText("Added it."), agentUserText("That's wrong, the empty input still crashes."))
		second := answered(t, router, session, messages, 32000, 29000)
		require.Equal(t, "escalate", second.decision, "mode %q", mode)
		require.Equal(t, want, second.model, "mode %q", mode)
		if mode != "" {
			require.Equal(t, "sonnet", second.ctx.routingMemory.trace.Steps[sessionpolicy.ActionModelUp].Model)
		}
	}
}

// Instructions from a harness the calibration names are coding work whatever
// the task-type answer; the score still decides.
func TestACodingHarnessMarksCodingWork(t *testing.T) {
	threshold := -0.81
	cfg, err := config.ParseYAMLBytes([]byte(freshGateConfig(t, "", freshGateLadder)))
	require.NoError(t, err)
	for name, check := range map[string]struct {
		complexity, role map[string]float64
		pass             bool
	}{"easy": {easy, asking, true}, "hard": {hard, working, false}} {
		ctx := &RequestContext{routingMemory: &routingMemoryRequest{
			instruction: "Add a unit test.", harness: config.AgentHarnessClaudeCode, memory: &sessionpolicy.Memory{},
			policy: config.SessionPolicy{
				Continuity: "continuity", TaskType: "task_type", Complexity: "complexity", Role: "role",
				FreshGate: config.SessionFreshGate{
					CalibrationID: "gate-test@1", ScoreThreshold: &threshold, TypeThreshold: 0.5,
					CodeHarnesses: []string{config.AgentHarnessClaudeCode},
				},
			},
		}}
		signals := &classification.SignalResults{SignalValues: map[string]float64{}}
		for question, probabilities := range map[string]map[string]float64{"task_type": knowledgeWork, "complexity": check.complexity, "role": check.role} {
			for option, probability := range probabilities {
				signals.SignalValues[config.SignalTypeSystemOne+":"+question+":"+option] = probability
			}
		}
		ctx.Routing.SelectRecipe(cfg.DefaultRecipe())
		(&OpenAIRouter{}).readFreshGate(ctx, signals)
		gate := ctx.routingMemory.gate
		require.NotNil(t, gate, name)
		require.True(t, gate.Code, name)
		require.Equal(t, sessionpolicy.GateTypeHarness, gate.TypeSource, name)
		require.Equal(t, config.AgentHarnessClaudeCode, gate.Harness, name)
		require.Equal(t, check.pass, gate.Pass, name)
	}
}

// The fresh gate's config is checked: a decision's mode and models, and the
// calibration a decision needs before it can turn the gate on.
func TestTheFreshGateConfigIsChecked(t *testing.T) {
	valid := freshGateConfig(t, config.FreshGateModeObserve, freshGateLadder)
	const calibration = "fresh_gate: {calibration_id: gate-test@1, score_threshold: -0.81, type_threshold: 0.5, code_harnesses: [claude_code]}"
	for change, want := range map[[2]string]string{
		{"", ""}: "",
		{"mode: observe, model: fast", "mode: route, model: fast"}:                                                `mode must be "observe" or "apply", got "route"`,
		{"model: fast, otherwise: sonnet", "model: mini, otherwise: sonnet"}:                                      `names "mini", which is not on the decision's ladder`,
		{"model: fast, otherwise: sonnet", "model: fast, otherwise: fast"}:                                        "needs two different models",
		{calibration, "fresh_gate: {calibration_id: gate-test@1}"}:                                                "needs global.router.learning.protection.session_policy.fresh_gate.score_threshold",
		{calibration, "fresh_gate: {score_threshold: -0.81}"}:                                                     "score_threshold needs the calibration_id",
		{calibration, "fresh_gate: {calibration_id: gate-test@1, score_threshold: -0.81, code_harnesses: [vim]}"}: `code_harnesses names "vim"`,
		{calibration, "fresh_gate: {calibration_id: gate-test@1, score_threshold: -0.81, type_threshold: 1.5}"}:   "type_threshold must be within [0, 1]",
		{calibration, "fresh_gate: {calibration_id: gate-test@1, score_threshold: 3}"}:                            "score_threshold must be within [-1, 2]",
	} {
		document := valid
		if change[0] != "" {
			require.Contains(t, document, change[0])
			document = strings.ReplaceAll(document, change[0], change[1])
		}
		_, err := config.ParseYAMLBytes([]byte(document))
		if want == "" {
			require.NoError(t, err)
			continue
		}
		require.ErrorContains(t, err, want, change[1])
	}
}
