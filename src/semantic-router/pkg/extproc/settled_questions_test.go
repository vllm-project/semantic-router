package extproc

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// withDecisionModel has loopConfig's recipe ask a decision model what an
// instruction needs, and the decision hard route what the model calls
// engineering. The model says so of everything.
func withDecisionModel(t *testing.T) (*fakeSystemOneGateway, func(string) string) {
	t.Helper()
	model := &fakeSystemOneGateway{}
	model.choice.Store("engineering")
	server := httptest.NewServer(model)
	t.Cleanup(server.Close)
	t.Setenv("REMOTE_DECISION_TEST_KEY", "fake-gateway-key")
	return model, func(cfg string) string {
		for _, edit := range []func(string) string{
			replacing(t, "    signals:\n", `    signals:
      systemone:
        - name: effort
          deployment: decider
          question: {type: choice, instructions: "What does it need?", choices: [{key: engineering}, {key: billing}]}
`),
			replacing(t, "      - name: work\n", `      - name: hard
        priority: 100
        rules: {operator: AND, on_unknown: no_match, conditions: [{type: systemone, name: effort, label: engineering}]}
        modelRefs: [{model: claude-b}]
      - name: work
`),
			replacing(t, "global:\n", `global:
  model_catalog:
    deployments:
      decider:
        provider: systemone
        schema: vllm-sr/4.0
        endpoint: `+server.URL+`/Unified/v1/systemone
        model: decider
        auth: {header: Ocp-Apim-Subscription-Key, prefix: "", api_key_env: REMOTE_DECISION_TEST_KEY}
        timeout_ms: 1000
`),
		} {
			cfg = edit(cfg)
		}
		return cfg
	}
}

func withPolicyQuestion(t *testing.T) func(string) string {
	return replacing(t, "protection: {enabled: true,", "protection: {enabled: true, session_policy: {enabled: true, questions: {pace: effort}},")
}

// The decision work, on a keyword, ranks above every one that asks the
// decision model. What it matches is routed without a question, and Replay
// says why there is no answer. Where an answer could change the route, or
// something else reads it, the question is asked as before.
func TestAnInstructionThatAKeywordSettlesAsksNoModel(t *testing.T) {
	for name, tc := range map[string]struct {
		edit     func(string) string
		text     string
		decision string
		asked    int64
	}{
		"above every question": {text: "WORK through the files", decision: "work"},
		"a match that nobody checked": {
			edit: replacing(t, "{type: systemone, name: effort, label: engineering}", "{operator: NOT, conditions: [{type: systemone, name: effort, label: billing}]}"),
			text: "WORK through the files", decision: "work",
		},
		"without the keyword":          {text: "Look at the files", decision: "hard", asked: 1},
		"below a question":             {edit: replacing(t, "priority: 100", "priority: 300"), text: "WORK through the files", decision: "hard", asked: 1},
		"the session policy asks, too": {edit: withPolicyQuestion(t), text: "WORK through the files", decision: "work", asked: 1},
		"its response guard reads one": {
			edit: replacing(t, "        modelRefs: [{model: claude-a}]\n", `        modelRefs: [{model: claude-a}]
        plugins:
          - type: response_guard
            configuration: {enabled: true, rules: [{when: {type: systemone, name: effort, label: billing}, action: block}]}
`), text: "WORK through the files", decision: "work", asked: 1,
		},
	} {
		t.Run(name, func(t *testing.T) {
			model, edit := withDecisionModel(t)
			edits := []func(string) string{withLoopModels("claude-a"), edit}
			if tc.edit != nil {
				edits = append(edits, tc.edit)
			}
			answered := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, edits...).instruct(t, tc.text)
			require.Equal(t, http.StatusOK, answered.status, string(answered.body))
			require.Equal(t, tc.asked, model.asked.Load())
			require.Equal(t, tc.decision, answered.record.Decision)
			var skipped map[string]string
			if tc.asked == 0 {
				skipped = map[string]string{"effort": classification.QuestionSettled}
				require.Empty(t, answered.record.RouteDiagnostics.DecisionRanking.RunnerUp, "a decision behind it matched on no answer")
			}
			require.Equal(t, skipped, answered.record.RouteDiagnostics.SkippedQuestions)
		})
	}
}

// A decision that keeps the session's model comes first in its recipe. The
// first instruction has no model to keep, so it is asked about. No later one
// is, and none waits for a decision model that is down.
func TestASessionThatKeepsItsModelAsksOnce(t *testing.T) {
	for _, tc := range loopMoves {
		t.Run(tc.name, func(t *testing.T) {
			model, edit := withDecisionModel(t)
			agent := newLoopAgent(t, tc.client, withLoopModels(tc.from, tc.to), edit, replacing(t, "      - name: hard\n", `      - name: keep
        priority: 300
        rules: {operator: NOT, conditions: [{type: keyword, name: again}]}
        modelRefs: [{model: `+tc.from+`, rung: 0}, {model: `+tc.to+`, rung: 1}]
        retention: {move: keep}
      - name: hard
`), replacing(t, "modelRefs: [{model: claude-b}]", "modelRefs: [{model: "+tc.from+"}]"),
				replacing(t, "      keywords:\n", "      keywords:\n        - {name: again, operator: OR, keywords: [\"AGAIN\"], case_sensitive: true}\n"))
			require.Equal(t, []string{tc.from}, agent.instruct(t, "Look at the files").called)
			require.Equal(t, int64(1), model.asked.Load())
			agent.toolTurn(t, "package a")
			model.choice.Store("slow")
			for range 2 {
				agent.answer("ok")
				agent.say("Done.")
				next := agent.instruct(t, "WORK on the next one")
				require.Equal(t, []string{tc.from}, next.called, string(next.body))
				require.Equal(t, "keep", next.record.Decision)
			}
			require.Equal(t, int64(1), model.asked.Load())
		})
	}
}

// A harness's own call beside its agent, such as one for a title, is not the
// agent's work. The session policy that only observes doesn't ask about it, and
// doesn't call the answer missing.
func TestASideCallIsAskedAboutOnlyToRouteIt(t *testing.T) {
	for name, tc := range map[string]struct {
		mode  string
		asked int64
	}{"observed": {mode: "observe"}, "applied": {mode: "apply", asked: 1}} {
		t.Run(name, func(t *testing.T) {
			model, edit := withDecisionModel(t)
			agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a"), edit, withPolicyQuestion(t),
				replacing(t, "session_policy: {enabled: true,", "session_policy: {enabled: true, mode: "+tc.mode+","))
			agent.instruct(t, "WORK through the files")
			before := model.asked.Load()
			side := agent.beside()
			side.extra = []routing.HeaderField{{Name: "x-claude-code-request-class", Value: "auxiliary"}}
			answered := side.instruct(t, "WORK: give this session a title")
			require.Equal(t, "work", answered.record.Decision)
			require.Equal(t, tc.asked, model.asked.Load()-before)
			utility, _ := answered.record.SessionPolicy["utility"].(map[string]interface{})
			require.NotNil(t, utility, answered.record.SessionPolicy)
			require.NotContains(t, utility, "fallback_cause")
		})
	}
}

// Whether the decision model gave an instruction a reading depends on every
// question that the recipe's no_reading policy counts. While only the catch-all
// may match they are asked, those that no decision needs as well.
func TestAReadingCountsAQuestionThatNoDecisionNeeds(t *testing.T) {
	cfg := replacing(t, "    signals:\n", "    signals:\n      keywords: [{name: hurry, operator: OR, keywords: [hurry]}]\n")(noReadingConfig("    no_reading: {action: hold}\n"))
	router, _ := agentSessionRouter(t, strings.ReplaceAll(cfg, "conditions: [{type: systemone, name: pace,", "conditions: [{type: keyword, name: hurry}, {type: systemone, name: pace,"))
	router.Classifier.SetDecisionDecider(&readingScript{steps: []string{"plan", "unsure:work"}})
	history := []map[string]any{agentUserText("Plan the cache migration.")}
	require.Equal(t, "top", routeAgentTurn(t, router, "s1", history).model)
	history = append(history, agentAssistantText("Here is the plan."), agentUserText("Now write it."))
	paced := routeAgentTurn(t, router, "s1", history)
	require.Empty(t, paced.ctx.noReadingCause, "the pace was read")
	require.Equal(t, "implement", paced.decision)
	require.Equal(t, "mid", paced.model)
}
