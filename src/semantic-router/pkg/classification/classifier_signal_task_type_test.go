package classification

import (
	"encoding/json"
	"maps"
	"slices"
	"strings"
	"testing"
)

// The task-type question rides the call of an agent session's other
// instruction questions: on their text state, with no call of its own, and
// its answer reaches the decisions that name its labels.
func TestTheTaskTypeQuestionSharesTheInstructionCall(t *testing.T) {
	gateway := &decisionGateway{}
	document := strings.Replace(sharedTextStateConfig, "      user_feedbacks:\n",
		systemOneFragment(t, "task-type.yaml", "task_type")+"      user_feedbacks:\n", 1)
	document = strings.Replace(document, "            - {type: turn_relation, name: continues}\n",
		"            - {type: turn_relation, name: continues}\n            - {type: systemone, name: task_type, label: code}\n", 1)
	classifier := sharedTextStateClassifierFor(t, gateway, document, sharedTextStateInput)
	current := "Now add a unit test for the parser."
	signals, err := classifier.EvaluateAllSignalsWithHeaders(SignalEvaluationInput{
		Text: current, CurrentUserText: current, HasPriorAssistantReply: true,
		PriorUserMessages: []string{"Fix the parser's empty-input crash."},
		RequestFacts: RequestFacts{Context: t.Context(), Turns: []ConversationTurn{
			{Role: "user", Text: "Fix the parser's empty-input crash."},
			{Role: "assistant", Text: "Fixed: the parser now returns an empty tree."},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	requests := gateway.requests()
	if len(requests) != 1 {
		t.Fatalf("%d calls, want one", len(requests))
	}
	var questions map[string]json.RawMessage
	_ = json.Unmarshal(requests[0]["questions"], &questions)
	asked := slices.Sorted(maps.Keys(questions))
	if !slices.Contains(asked, "systemone:task_type") || !slices.Contains(asked, "systemone:role") {
		t.Fatalf("questions %v ask no task type beside the others", asked)
	}
	var state string
	if err := json.Unmarshal(requests[0]["state"], &state); err != nil || !strings.HasPrefix(state, "Previous instruction:\n") {
		t.Fatalf("state %.200s is not the shared text state: %v", requests[0]["state"], err)
	}
	if !slices.Contains(signals.MatchedSystemOneRules, "task_type:code") {
		t.Fatalf("the task-type answer does not reach its label: %v", signals.MatchedSystemOneRules)
	}
	assertTheTaskTypeQuestionSaysWhatIsCode(t, questions["systemone:task_type"])
}

// assertTheTaskTypeQuestionSaysWhatIsCode checks the task-type question the
// decision model receives. Each option quotes its cues, and the options that
// border code quote their counter-examples: a programming question that needs
// no code is knowledge, prose about code is writing, and code comments are
// code. A continuation takes the type of the work it continues.
func assertTheTaskTypeQuestionSaysWhatIsCode(t *testing.T, raw json.RawMessage) {
	t.Helper()
	var question struct {
		Instructions string            `json:"instructions"`
		Criteria     map[string]string `json:"criteria"`
	}
	if err := json.Unmarshal(raw, &question); err != nil {
		t.Fatalf("the task-type question %.300s: %v", raw, err)
	}
	if keys := slices.Sorted(maps.Keys(question.Criteria)); !slices.Equal(keys, []string{"code", "knowledge", "other", "writing"}) {
		t.Fatalf("options %v, want code, knowledge, other and writing", keys)
	}
	for option, cues := range map[string][]string{
		"code":      {`"fix this failing test"`, `"why does this stack trace happen?"`, `"add a unit test"`, `"refactor this module"`, `"write a bash one-liner"`, `"what is a mutex?", is knowledge`},
		"knowledge": {`"explain how TCP congestion control works"`, `"what is the difference between a process and a thread?"`, `"solve for x"`, "asking for code to be written, fixed or explained is code"},
		"writing":   {`"draft a reply to this email"`, `"summarize this report"`, `"write the README"`, "comments and docstrings inside code are code"},
		"other":     {"a greeting", "small talk"},
	} {
		for _, cue := range cues {
			if !strings.Contains(question.Criteria[option], cue) {
				t.Errorf("the %s option does not quote %s: %q", option, cue, question.Criteria[option])
			}
		}
	}
	for _, rule := range []string{"even about programming, when it needs no code written, changed or read", `A continuation, such as "go on" or "yes, do that", has the type of the work it continues`} {
		if !strings.Contains(question.Instructions, rule) {
			t.Errorf("the instructions do not say %q: %q", rule, question.Instructions)
		}
	}
}
