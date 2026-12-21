package classification

import (
	"context"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/presets"
)

// agentSessionTurns is an agent session before its third instruction: two
// instructions, each with a tool loop whose tool-result message carried a
// harness reminder, and the answers the agent gave.
func agentSessionTurns() []ConversationTurn {
	return []ConversationTurn{
		{Role: "user", Text: "Plan the cache migration."},
		{Role: "assistant", Text: "Reading the code first."},
		{Role: "user", Text: "<reminder>todo list is empty</reminder>", WithToolResults: true},
		{Role: "assistant", Text: "Plan: move reads, then writes."},
		{Role: "user", Text: "Implement step one."},
		{Role: "assistant", Text: "Step one is done."},
	}
}

func roleRule(input config.SystemOneInput) config.SystemOneRule {
	return config.SystemOneRule{
		Name: "role", Deployment: "kai", Input: input,
		Question: config.SystemOneQuestion{
			Type: "choice", Instructions: "What does the instruction ask for?",
			Choices: []config.SystemOneOption{{Key: "plan"}, {Key: "implement"}, {Key: "quick"}},
		},
	}
}

func askTextStateRule(t *testing.T, rule config.SystemOneRule, reading systemOneReading) modelservice.Request {
	t.Helper()
	decider := newFakeDecider(map[string]modelservice.Answer{
		SystemOneQuestionID(rule.Name): {Type: "choice", Choice: "plan", Probabilities: map[string]float64{"plan": 1}},
	})
	classifier := newSystemOneTestClassifier(decider, rule)
	classifier.evaluateSystemOneSignals(context.Background(), newSignalResults(), &sync.Mutex{}, reading, usedRules([]config.SystemOneRule{rule}))
	if len(decider.asked) != 1 {
		t.Fatalf("calls = %d, want 1", len(decider.asked))
	}
	return decider.asked[0]
}

// A text state that reads earlier instructions reads the answer the current
// instruction replies to beside them, and no earlier answer or tool result.
func TestTextStateReadsTheLastInstructionsTheAnswerAndTheCurrentOne(t *testing.T) {
	reading := systemOneReading{
		request:     "Now write the tests.",
		turns:       agentSessionTurns(),
		history:     []string{"Plan the cache migration.", "<reminder>todo list is empty</reminder>", "Implement step one."},
		toolResults: []string{"cache.go: 412 lines"},
	}
	asked := askTextStateRule(t, roleRule(config.SystemOneInput{HistoryTurns: 1, Render: config.SystemOneRenderText}), reading)
	want := "Previous instruction:\nImplement step one.\n\nPrevious answer:\nStep one is done.\n\nCurrent instruction:\nNow write the tests."
	if asked.State != want || asked.Parts != nil {
		t.Fatalf("state = %q (parts %v), want %q", asked.State, asked.Parts, want)
	}

	asked = askTextStateRule(t, roleRule(config.SystemOneInput{HistoryTurns: 2, Render: config.SystemOneRenderText}), reading)
	want = "Previous instruction:\nPlan the cache migration.\n\nPrevious instruction:\nImplement step one.\n\nPrevious answer:\nStep one is done.\n\nCurrent instruction:\nNow write the tests."
	if asked.State != want {
		t.Fatalf("two instructions: state = %q, want %q", asked.State, want)
	}
}

// An answer goes into a text state as its start and its end, whatever
// max_state_bytes lets a turn carry.
func TestTextStateShortensTheAnswerToItsStartAndEnd(t *testing.T) {
	answer := "I changed the read path. " + strings.Repeat("Detail of the change. ", 400) + "Shall I do the writes next?"
	turns := []ConversationTurn{{Role: "user", Text: "Implement step one."}, {Role: "assistant", Text: answer}}
	asked := askTextStateRule(t, roleRule(config.SystemOneInput{HistoryTurns: 1, Render: config.SystemOneRenderText, MaxStateBytes: 8000}),
		systemOneReading{request: "Yes, go on.", turns: turns})
	_, rest, found := strings.Cut(asked.State, "\n\nPrevious answer:\n")
	shown, current, ended := strings.Cut(rest, "\n\nCurrent instruction:\n")
	if !found || !ended || current != "Yes, go on." {
		t.Fatalf("state lost a section: %q", asked.State)
	}
	if len(shown) > textStateAnswerBytes || !strings.HasPrefix(shown, "I changed the read path.") ||
		!strings.HasSuffix(shown, "Shall I do the writes next?") {
		t.Fatalf("answer section is %d bytes (budget %d) or lost its start or end: %.200q", len(shown), textStateAnswerBytes, shown)
	}
}

func TestHistoryTurnsReadsInstructionsInAPart(t *testing.T) {
	reading := systemOneReading{request: "Now write the tests.", turns: agentSessionTurns()}
	asked := askTextStateRule(t, roleRule(config.SystemOneInput{HistoryTurns: 2}), reading)
	want := map[string]string{"history": "Plan the cache migration.\n\nImplement step one.", "request": "Now write the tests."}
	if asked.State != "" || len(asked.Parts) != len(want) {
		t.Fatalf("parts = %+v, want %v", asked.Parts, want)
	}
	for name, text := range want {
		if asked.Parts[name] != text {
			t.Fatalf("part %s = %q, want %q", name, asked.Parts[name], text)
		}
	}
}

func TestTextStateOfTheCurrentTurnAloneIsItsText(t *testing.T) {
	asked := askTextStateRule(t, roleRule(config.SystemOneInput{HistoryTurns: 1, Render: config.SystemOneRenderText}),
		systemOneReading{request: "Plan the cache migration."})
	if asked.State != "Plan the cache migration." || asked.Parts != nil {
		t.Fatalf("first instruction: %+v", asked)
	}
}

func TestTextStateRendersPreviousTurnsByRole(t *testing.T) {
	turns := agentSessionTurns()
	asked := askTextStateRule(t, roleRule(config.SystemOneInput{PreviousTurns: 2, Render: config.SystemOneRenderText}),
		systemOneReading{request: "Now write the tests.", turns: turns})
	want := "Previous instruction:\nImplement step one.\n\nPrevious answer:\nStep one is done.\n\nCurrent instruction:\nNow write the tests."
	if asked.State != want {
		t.Fatalf("state = %q, want %q", asked.State, want)
	}
}

// A user_feedback rule judges the answer the turn replies to: its text state
// carries that answer between the earlier instruction and the current one.
func TestFeedbackRuleRendersItsStateAsText(t *testing.T) {
	cfg := &config.RouterConfig{}
	cfg.UserFeedbackRules = []config.UserFeedbackRule{{
		Name: "wrong", Labels: []string{"WRONG_ANSWER"}, Deployment: "kai",
		Input: config.UserFeedbackRuleInput{HistoryTurns: 1, Render: config.SystemOneRenderText},
	}}
	decider := newFakeDecider(map[string]modelservice.Answer{
		presetQuestionID(presets.Feedback): {Type: "choice", Choice: "WRONG_ANSWER", Probabilities: map[string]float64{"WRONG_ANSWER": 0.9}},
	})
	classifier := newApplicationTestClassifier(t, cfg, decider)
	results := newSignalResults()
	classifier.evaluateApplicationSignals(context.Background(), results, &sync.Mutex{}, config.SignalTypeUserFeedback,
		systemOneReading{request: "That is wrong, the reads still miss.", turns: agentSessionTurns()}, usedApplicationRules(cfg))
	if len(decider.asked) != 1 {
		t.Fatalf("calls = %d, want 1", len(decider.asked))
	}
	want := "Previous instruction:\nImplement step one.\n\nPrevious answer:\nStep one is done.\n\nCurrent instruction:\nThat is wrong, the reads still miss."
	if asked := decider.asked[0]; asked.State != want || asked.Parts != nil {
		t.Fatalf("state = %q (parts %v), want %q", asked.State, asked.Parts, want)
	}
	if !slices.Contains(results.MatchedUserFeedbackRules, "wrong") {
		t.Fatalf("the rule must still match on its text state: %v", results.MatchedUserFeedbackRules)
	}
}

// A turn_relation rule that names its earlier instructions reads them in
// place of the preset's previous turns.
func TestTurnRelationHistoryTurnsReplacesThePresetTurns(t *testing.T) {
	cfg := &config.RouterConfig{}
	cfg.TurnRelationRules = []config.TurnRelationRule{{
		Name: "continues", Labels: []string{"continue"}, Deployment: "kai",
		Input: config.TurnRelationRuleInput{HistoryTurns: 1, Render: config.SystemOneRenderText},
	}}
	compiled, ok := cfg.ApplicationRuleByName(config.SignalTypeTurnRelation, "continues")
	if !ok || compiled.Rule.Input.PreviousTurns != 0 || compiled.Rule.Input.HistoryTurns != 1 {
		t.Fatalf("compiled input = %+v", compiled.Rule.Input)
	}
	decider := newFakeDecider(map[string]modelservice.Answer{
		presetQuestionID(presets.TurnRelation): {Type: "choice", Choice: "continue", Probabilities: map[string]float64{"continue": 0.8}},
	})
	classifier := newApplicationTestClassifier(t, cfg, decider)
	classifier.evaluateApplicationSignals(context.Background(), newSignalResults(), &sync.Mutex{}, config.SignalTypeTurnRelation,
		systemOneReading{request: "Continue with step two.", turns: agentSessionTurns()}, usedApplicationRules(cfg))
	want := "Previous instruction:\nImplement step one.\n\nPrevious answer:\nStep one is done.\n\nCurrent instruction:\nContinue with step two."
	if len(decider.asked) != 1 || decider.asked[0].State != want {
		t.Fatalf("asked = %+v, want state %q", decider.asked, want)
	}

	cfg.TurnRelationRules[0].Input = config.TurnRelationRuleInput{}
	if compiled, _ := cfg.ApplicationRuleByName(config.SignalTypeTurnRelation, "continues"); compiled.Rule.Input.PreviousTurns != 4 {
		t.Fatalf("without history_turns the preset's turns stay: %+v", compiled.Rule.Input)
	}
}

// A routing view bounds each section of a long text state, so the current
// turn keeps its label and its text.
func TestBoundedTextStateKeepsTheCurrentInstruction(t *testing.T) {
	sections := []textSection{
		{label: textLabelPreviousInstruction, text: strings.Repeat("old log line\n", 400)},
		{label: textLabelCurrentInstruction, text: "Now write the tests."},
	}
	bounded := boundedTextState(sections, 600, 0.25)
	if len(bounded) > 600 {
		t.Fatalf("bounded state is %d bytes, budget 600", len(bounded))
	}
	if !strings.HasPrefix(bounded, textLabelPreviousInstruction+"\n") ||
		!strings.HasSuffix(bounded, "\n\n"+textLabelCurrentInstruction+"\nNow write the tests.") {
		t.Fatalf("bounded state lost a label or the current turn: %q", bounded)
	}
	if short := boundedTextState(sections[1:], 600, 0.25); short != "Now write the tests." {
		t.Fatalf("a state within budget goes as it is: %q", short)
	}
}
