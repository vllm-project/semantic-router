package extproc

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/presets"
)

// gatedGuardConfig is the agent session recipe with a response_guard on its
// plan decision that blocks an ungrounded answer to a request gate matches.
func gatedGuardConfig(protection, gate string) string {
	return strings.NewReplacer("    signals:\n", `    projections:
      scores:
        - {name: regulation, method: weighted_sum, inputs: [{type: keyword, name: Regulated, weight: 1}]}
      mappings:
        - {name: regulation_band, source: regulation, outputs: [{name: regulated_work, gte: 0.5}, {name: open_work, lt: 0.5}]}
    signals:
      keywords:
        - {name: Regulated, operator: OR, keywords: ["regulated"]}
      fact_check:
        - {name: needs_fact_check}
      hallucination:
        - {name: ungrounded_claims}
`, "        rules: {type: systemone, name: role, label: plan}\n        modelRefs: [{model: strong}]\n", `        rules: {type: systemone, name: role, label: plan}
        modelRefs: [{model: strong}]
        plugins:
          - type: response_guard
            configuration:
              rules:
                - when: {operator: AND, conditions: [`+gate+`, {type: hallucination, name: ungrounded_claims}]}
                  action: block
`, "      systemone:\n", `      systemone:
        - name: Risk
          question: {type: choice, instructions: "How risky is the instruction?", choices: [{key: high}, {key: low}]}
`).Replace(agentSessionConfig("{previous_turns: 2}", protection))
}

// A response_guard may read the request before it checks the answer, as the
// documented one asks first whether the request needs fact checking. A tool
// turn that holds its decision routes by no signal, but its guard runs as on
// any request, so the turn reads that condition: alone, or with the recipe's
// other signals when it takes them to read.
func TestAHeldToolTurnReadsItsResponseGuardsRequestConditions(t *testing.T) {
	role, risk, factCheck := classification.SystemOneQuestionID("role"), classification.SystemOneQuestionID("Risk"), "preset:"+presets.FactCheck
	for _, test := range []struct {
		name, gate string
		asked      []string          // what the held turn asks about the request
		skipped    map[string]string // the questions Replay says it did not ask
	}{
		{
			"fact check", "{type: fact_check, name: needs_fact_check}",
			[]string{factCheck},
			map[string]string{"role": classification.QuestionToolTurn, "Risk": classification.QuestionNotNeeded},
		},
		{
			"systemone label", "{type: systemone, name: Risk, label: high}",
			[]string{risk},
			map[string]string{"role": classification.QuestionToolTurn},
		},
		{
			"keyword", "{type: keyword, name: Regulated}", nil,
			map[string]string{"role": classification.QuestionToolTurn, "Risk": classification.QuestionNotNeeded},
		},
		{
			"projection", "{type: projection, name: regulated_work}",
			[]string{role},
			map[string]string{"Risk": classification.QuestionNotNeeded},
		},
	} {
		for _, protection := range []string{"{enabled: true}", "{enabled: true, hold_decision_on_tool_turns: true}"} {
			for instruction, blocked := range map[string]bool{"Plan the regulated migration.": true, "Plan the cache migration.": false} {
				held := strings.Contains(protection, "hold")
				t.Run(test.name+map[bool]string{true: ", held", false: ", decided"}[held]+": "+instruction, func(t *testing.T) {
					router, _ := guardedAgentRouter(t, gatedGuardConfig(protection, test.gate))
					var asked []string
					router.Classifier.SetDecisionDecider(gatedGuardAnswers(&asked))
					plan := []map[string]any{agentUserText(instruction)}
					routeAgentTurn(t, router, t.Name(), plan)

					asked = nil
					turn := routeAgentTurn(t, router, t.Name(), append(plan, agentToolCall("r1", "Read"), agentToolResult("r1", "The tower is 330 meters tall.")))
					routed := asked
					run := router.runResponseGuard(turn.ctx, "The tower is 450 meters tall.")
					require.Equal(t, blocked, run.blocking() != nil, "whether the guard blocked; its outcome is %s", run.outcome())
					if held {
						assertHeld(t, turn)
						require.Equal(t, test.asked, routed)
						require.Equal(t, test.skipped, router.replaySkippedQuestions(turn.ctx))
					}
				})
			}
		}
	}
}

// gatedGuardAnswers answers the questions of gatedGuardConfig and adds those
// about the request to asked: a request that says "regulated" is of high risk
// and needs fact checking, and 450 meters is an unsupported claim.
func gatedGuardAnswers(asked *[]string) nativeRoutingDecider {
	return func(_ context.Context, _ string, request modelservice.Request) (modelservice.Response, error) {
		text := request.State
		for _, part := range request.Parts {
			text += "\n" + part
		}
		choices := map[string]string{
			classification.SystemOneQuestionID("role"): "plan",
			classification.SystemOneQuestionID("Risk"): "low",
			"preset:" + presets.FactCheck:              "NO_FACT_CHECK_NEEDED",
		}
		if strings.Contains(text, "regulated") {
			choices[classification.SystemOneQuestionID("Risk")], choices["preset:"+presets.FactCheck] = "high", "FACT_CHECK_NEEDED"
		}
		answers := map[string]modelservice.Answer{}
		for _, question := range request.Questions {
			if choice, ok := choices[question.ID]; ok {
				*asked = append(*asked, question.ID)
				answers[question.ID] = modelservice.Answer{Type: "choice", Choice: choice, Probabilities: map[string]float64{choice: 1}, InputCoverage: "complete"}
				continue
			}
			answer := modelservice.Answer{Type: "span", InputCoverage: "complete"}
			if start := strings.Index(request.Parts["answer"], "450 meters"); start >= 0 {
				answer.Spans = []modelservice.Span{{Label: "unsupported", Text: "450 meters", Start: start, End: start + len("450 meters"), Probability: 0.9}}
			}
			answers[question.ID] = answer
		}
		slices.Sort(*asked)
		return modelservice.Response{Answers: answers}, nil
	}
}
