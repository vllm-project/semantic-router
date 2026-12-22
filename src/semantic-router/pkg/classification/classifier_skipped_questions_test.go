package classification

import (
	"context"
	"maps"
	"sync"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
)

// A rule with nothing to read is not asked, and the results say so; a rule
// that reads the tool results the request carries is asked.
func TestARuleWithNothingToReadIsSkippedForNoInput(t *testing.T) {
	off := false
	question := config.SystemOneQuestion{Type: "noul", Instructions: "Hard?"}
	decider := newFakeDecider(map[string]modelservice.Answer{"systemone:tools": {Type: "noul", Noul: 0.2}})
	classifier := newSystemOneTestClassifier(decider,
		config.SystemOneRule{Name: "hard", Deployment: "kai", Question: question},
		config.SystemOneRule{Name: "tools", Deployment: "kai", Question: question, Input: config.SystemOneInput{ToolResults: true, Request: &off}},
	)
	results := newSignalResults()
	classifier.evaluateSystemOneSignals(context.Background(), results, &sync.Mutex{},
		systemOneReading{toolResults: []string{"3 matches"}}, usedRules(classifier.Config.SystemOneRules))

	if len(decider.asked) != 1 || len(decider.asked[0].Questions) != 1 || decider.asked[0].Questions[0].ID != "systemone:tools" {
		t.Fatalf("only the rule that reads the tool results is asked: %+v", decider.asked)
	}
	if want := map[string]string{"hard": QuestionNoInput}; !maps.Equal(results.SkippedQuestions, want) {
		t.Fatalf("skipped questions = %v, want %v", results.SkippedQuestions, want)
	}
}

// The questions a request skipped name the rules nothing reads as not needed,
// whatever else happened; a tool turn that held its decision skipped the
// others, and a request that read its signals the ones its results name.
// Response-stage rules are asked after the answer, so none is listed.
func TestSkippedQuestionsSayWhyEachRuleWasNotAsked(t *testing.T) {
	question := config.SystemOneQuestion{Type: "noul", Instructions: "Hard?"}
	cfg := &config.RouterConfig{}
	cfg.SystemOneRules = []config.SystemOneRule{
		{Name: "hard", Question: question},
		{Name: "deep", Question: question},
		{Name: "spare", Question: question},
		{Name: "grounded", Stage: config.SystemOneStageResponse, Question: question},
	}
	cfg.Decisions = []config.Decision{{Name: "work", Rules: config.RuleNode{Operator: "OR", Conditions: []config.RuleNode{
		{Type: config.SignalTypeSystemOne, Name: "hard"}, {Type: config.SignalTypeSystemOne, Name: "deep"},
	}}}}
	classifier := &Classifier{Config: cfg}

	for _, tc := range []struct {
		name     string
		read     map[string]string
		toolTurn bool
		signals  map[string]bool
		want     map[string]string
	}{
		{"asked", nil, false, nil, map[string]string{"spare": QuestionNotNeeded}},
		{"nothing to read", map[string]string{"deep": QuestionNoInput}, false, nil, map[string]string{"deep": QuestionNoInput, "spare": QuestionNotNeeded}},
		{"held tool turn", nil, true, nil, map[string]string{"hard": QuestionToolTurn, "deep": QuestionToolTurn, "spare": QuestionNotNeeded}},
		{"held tool turn whose response guard reads one", nil, true, map[string]bool{"systemone:hard": true}, map[string]string{"deep": QuestionToolTurn, "spare": QuestionNotNeeded}},
	} {
		if got := classifier.SkippedQuestions(tc.read, tc.toolTurn, tc.signals); !maps.Equal(got, tc.want) {
			t.Errorf("%s: skipped questions = %v, want %v", tc.name, got, tc.want)
		}
	}
}
