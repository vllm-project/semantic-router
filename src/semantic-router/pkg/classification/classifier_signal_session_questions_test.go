package classification

import (
	"encoding/json"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
)

// The continuity and feedback questions ride the call of an agent session's
// other instruction questions, pace among them: on their text state, with no
// call of their own, and their answers reach the decisions that name their
// labels.
func TestTheSessionQuestionsShareTheInstructionCall(t *testing.T) {
	gateway := &decisionGateway{}
	fragments := paceFragment(t) + systemOneFragment(t, "continuity.yaml", "continuity") + systemOneFragment(t, "feedback.yaml", "feedback")
	document := strings.Replace(sharedTextStateConfig, "      user_feedbacks:\n", fragments+"      user_feedbacks:\n", 1)
	document = strings.Replace(document, "            - {type: turn_relation, name: continues}\n",
		"            - {type: turn_relation, name: continues}\n"+
			"            - {type: systemone, name: pace, label: deeper}\n"+
			"            - {type: systemone, name: continuity, label: continues}\n"+
			"            - {type: systemone, name: feedback, label: negative-explicit}\n", 1)
	classifier := sharedTextStateClassifierFor(t, gateway, document, sharedTextStateInput)
	current := "Still fails with the same error."
	signals, err := classifier.EvaluateAllSignalsWithHeaders(SignalEvaluationInput{
		Text: current, CurrentUserText: current, HasPriorAssistantReply: true,
		PriorUserMessages: []string{"Add tests for the sliding expiry."},
		RequestFacts: RequestFacts{Context: t.Context(), Turns: []ConversationTurn{
			{Role: "user", Text: "Add tests for the sliding expiry."},
			{Role: "assistant", Text: "Added two tests; both pass."},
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
	wantAsked := []string{
		"preset:feedback", "preset:turn_relation", "systemone:continuity", "systemone:difficulty",
		"systemone:feedback", "systemone:pace", "systemone:role", "systemone:same_kind",
	}
	if !slices.Equal(asked, wantAsked) {
		t.Fatalf("questions %v, want %v", asked, wantAsked)
	}
	var state string
	if err := json.Unmarshal(requests[0]["state"], &state); err != nil || !strings.HasPrefix(state, "Previous instruction:\n") {
		t.Fatalf("state %.200s is not the shared text state: %v", requests[0]["state"], err)
	}
	for _, label := range []string{"continuity:continues", "feedback:negative-explicit"} {
		if !slices.Contains(signals.MatchedSystemOneRules, label) {
			t.Fatalf("the answer does not reach %s: %v", label, signals.MatchedSystemOneRules)
		}
	}
	assertTheContinuityQuestionKeepsContinuations(t, questions["systemone:continuity"])
	assertTheFeedbackQuestionJudgesTheAnswer(t, questions["systemone:feedback"])
}

// keepGoingConfig is the continuation decision of the System One tutorial:
// it reads the continuity answer, and the satisfied cue only when the
// decision model gives no answer.
const keepGoingConfig = `version: v0.5
providers:
  defaults: {model: general}
  models:
    - name: general
      backend_refs: [{name: general, endpoint: "127.0.0.1:8000", protocol: http}]
    - name: session-model
      backend_refs: [{name: session, endpoint: "127.0.0.1:8001", protocol: http}]
global:
  model_catalog:
    deployments:
      gateway:
        provider: systemone
        schema: vllm-sr/5.0
        endpoint: %s/v1/systemone
        model: decision-model
        capabilities: {question_types: [choice, noul, score]}
        auth: {api_key_env: TEST_SHARED_STATE_KEY}
        timeout_ms: 500
    system:
      decision_model:
        deployment: gateway
recipes:
  - name: default
    signals:
      systemone:
%s      keywords:
%s    decisions:
      - name: keep-going
        priority: 300
        rules:
          operator: OR
          conditions:
            - {type: systemone, name: continuity, label: continues, on_error: no_match}
            - operator: AND
              conditions:
                - {type: systemone, name: continuity, label: continues, on_error: match}
                - {type: keyword, name: satisfied_cue}
        modelRefs:
          - model: session-model
      - name: ordinary
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: general}]
`

// continuityGateway answers every question with one choice, or fails each
// call when it has none.
type continuityGateway struct{ choice string }

func (g continuityGateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if g.choice == "" {
		http.Error(w, "overloaded", http.StatusServiceUnavailable)
		return
	}
	var body map[string]json.RawMessage
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		http.Error(w, "not a request", http.StatusBadRequest)
		return
	}
	reply := map[string]any{"model": "decision-model"}
	if requests, batch := body["requests"]; batch {
		var entries map[string]map[string]json.RawMessage
		_ = json.Unmarshal(requests, &entries)
		responses := map[string]any{}
		for name, entry := range entries {
			responses[name] = map[string]any{"answers": g.answers(entry["questions"])}
		}
		reply["responses"] = responses
	} else {
		reply["answers"] = g.answers(body["questions"])
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(reply)
}

func (g continuityGateway) answers(raw json.RawMessage) map[string]any {
	var questions map[string]struct {
		Criteria map[string]json.RawMessage `json:"criteria"`
	}
	_ = json.Unmarshal(raw, &questions)
	answers := map[string]any{}
	for id, question := range questions {
		probabilities := map[string]float64{}
		for key := range question.Criteria {
			probabilities[key] = 0
		}
		probabilities[g.choice] = 1
		answers[id] = map[string]any{"type": "choice", "choice": g.choice, "probabilities": probabilities}
	}
	return answers
}

// The tutorial's continuation decision follows the decision model's answer,
// and the cue only when the model gives none: an approval that opens a side
// question is new when the model says so.
func TestTheCuesDecideOnlyWithoutAnAnswer(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	cues, err := os.ReadFile(filepath.Join(filepath.Dir(file), "../../../../config/fragments/signal/keyword/session-cues.yaml"))
	if err != nil {
		t.Fatal(err)
	}
	at := strings.Index(string(cues), "        - name: satisfied_cue")
	if at < 0 {
		t.Fatal("the session cues fragment has no satisfied cue")
	}
	keywords := string(cues)[at:]
	for _, tc := range []struct {
		name, choice, text, want string
	}{
		{"the model says it continues", "continues", "Now the docs for it.", "keep-going"},
		{"the model says it is new, despite the cue", "new", "Thanks! Unrelated question: what does HTTP 429 mean?", "ordinary"},
		{"no answer and the cue", "", "Good. Continue with the tests.", "keep-going"},
		{"no answer and no cue", "", "Now the docs for it.", "ordinary"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("TEST_SHARED_STATE_KEY", "shared-state-test-key")
			server := httptest.NewServer(continuityGateway{tc.choice})
			t.Cleanup(server.Close)
			cfg, err := config.ParseYAMLBytes([]byte(fmt.Sprintf(keepGoingConfig, server.URL, systemOneFragment(t, "continuity.yaml", "continuity"), keywords)))
			if err != nil {
				t.Fatal(err)
			}
			remote, err := modelservice.NewRemoteSystemOne(cfg)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = remote.Close() })
			classifier, err := NewClassifier(cfg, RecipeRuntimeOptions{SystemOne: remote})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = classifier.Close() })
			signals, err := classifier.EvaluateAllSignalsWithHeaders(SignalEvaluationInput{
				Text: tc.text, CurrentUserText: tc.text, HasPriorAssistantReply: true,
				PriorUserMessages: []string{"Add tests for the sliding expiry."},
				RequestFacts: RequestFacts{Context: t.Context(), Turns: []ConversationTurn{
					{Role: "user", Text: "Add tests for the sliding expiry."},
					{Role: "assistant", Text: "Added two tests; both pass."},
				}},
			})
			if err != nil {
				t.Fatal(err)
			}
			result, err := classifier.EvaluateDecisionWithEngine(signals)
			if err != nil {
				t.Fatal(err)
			}
			if result == nil || result.Decision == nil || result.Decision.Name != tc.want {
				t.Fatalf("decision %+v, want %s", result, tc.want)
			}
		})
	}
}

type choiceQuestion struct {
	Instructions string            `json:"instructions"`
	Criteria     map[string]string `json:"criteria"`
}

func assertQuotes(t *testing.T, question string, raw json.RawMessage, quotes map[string][]string) choiceQuestion {
	t.Helper()
	var parsed choiceQuestion
	if err := json.Unmarshal(raw, &parsed); err != nil {
		t.Fatalf("the %s question %.300s: %v", question, raw, err)
	}
	for option, cues := range quotes {
		for _, cue := range cues {
			if !strings.Contains(parsed.Criteria[option], cue) {
				t.Errorf("the %s option %s does not quote %s: %q", question, option, cue, parsed.Criteria[option])
			}
		}
	}
	return parsed
}

// assertTheContinuityQuestionKeepsContinuations checks the continuity
// question the decision model receives: a continuation after approval, a
// next part and a report that the work still fails continue the task, and a
// question on another topic is new however short it is.
func assertTheContinuityQuestionKeepsContinuations(t *testing.T, raw json.RawMessage) {
	t.Helper()
	continuity := assertQuotes(t, "continuity", raw, map[string][]string{
		"continues": {`"Good. Continue with the tests"`, `"Now the docs for it"`, `"Next section"`, `"Still fails, fix it"`},
		"related":   {`"Now add metrics to the server that uses it"`},
		"returns:1": {`"Back to the cache module: add eviction"`, "the earlier task listed as [1], the most recent", "any earlier task when none are listed"},
		"returns:2": {"the earlier task listed as [2]"},
		"returns:3": {"the earlier task listed as [3]"},
		"new":       {"even a short one", `"Unrelated quick question: what does HTTP 429 mean? One sentence."`},
	})
	for _, rule := range []string{"Approval or criticism of the previous answer does not change the task", "With no previous instruction, the answer is new", "returns:1 when no tasks are listed"} {
		if !strings.Contains(continuity.Instructions, rule) {
			t.Errorf("the continuity instructions do not say %q: %q", rule, continuity.Instructions)
		}
	}
}

// assertTheFeedbackQuestionJudgesTheAnswer checks the feedback question the
// decision model receives: it judges the previous answer, not the task, so a
// task that mentions failures is neutral, and approval before a next step is
// positive.
func assertTheFeedbackQuestionJudgesTheAnswer(t *testing.T, raw json.RawMessage) {
	t.Helper()
	feedback := assertQuotes(t, "feedback", raw, map[string][]string{
		"negative-explicit": {`"that is wrong"`, `"not what I asked"`, `"you broke the build"`},
		"negative-implicit": {`"still fails"`, `"No, I meant the other file"`, `"Still fails with the same error"`, `"go through that once more"`, `"one more time"`, `"再来一次"`},
		"neutral":           {`"Fix anything that fails and make sure it prints PASS"`, `"Make it shorter"`, `"Do the same for the other file"`},
		"positive":          {`"Good. Continue with the tests"`},
	})
	if !strings.Contains(feedback.Instructions, `words such as "fails", "bug" or "broken" that describe the work to do say nothing about the answer`) {
		t.Errorf("the feedback instructions do not say a task that mentions failures is no feedback: %q", feedback.Instructions)
	}
}
