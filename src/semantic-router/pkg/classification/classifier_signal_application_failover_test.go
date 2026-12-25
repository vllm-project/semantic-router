package classification

import (
	"context"
	"encoding/json"
	"maps"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// conversationFailoverClassifier is sharedTextStateConfig's recipe with a
// backup behind its deployment, which fails every call, and a prompt-attack
// rule beside the conversation's.
func conversationFailoverClassifier(t *testing.T, primary, backup http.Handler) *Classifier {
	t.Helper()
	server := httptest.NewServer(backup)
	t.Cleanup(server.Close)
	document := strings.Replace(sharedTextStateConfig, "        timeout_ms: 2000\n", `        timeout_ms: 2000
        fallbacks: [backup]
      backup:
        provider: systemone
        schema: vllm-sr/5.0
        endpoint: `+server.URL+`/v1/systemone
        model: backup-model
        capabilities: {question_types: [choice, noul, score]}
        auth: {api_key_env: TEST_SHARED_STATE_KEY}
        timeout_ms: 2000
`, 1)
	document = strings.Replace(document, "      user_feedbacks:\n", "      jailbreak:\n        - {name: attack, on_unknown: no_match}\n      user_feedbacks:\n", 1)
	document = strings.Replace(document, "            - {type: turn_relation, name: continues}\n",
		"            - {type: turn_relation, name: continues}\n            - {type: jailbreak, name: attack}\n", 1)
	return sharedTextStateClassifierFor(t, primary, document, sharedTextStateInput)
}

// unavailableGateway records the calls it takes and answers none.
type unavailableGateway struct{ decisionGateway }

func (g *unavailableGateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	g.decisionGateway.ServeHTTP(httptest.NewRecorder(), r)
	http.Error(w, "unavailable", http.StatusBadGateway)
}

func askedQuestions(t *testing.T, requests []map[string]json.RawMessage) [][]string {
	t.Helper()
	var asked [][]string
	for _, request := range requests {
		var questions map[string]json.RawMessage
		if err := json.Unmarshal(request["questions"], &questions); err != nil {
			t.Fatal(err)
		}
		asked = append(asked, slices.Sorted(maps.Keys(questions)))
	}
	return asked
}

// The signals that route a conversation, custom questions and the
// turn-relation and feedback presets alike, are asked of a deployment that
// gives no answer in one call, and then of its fallback, each question once. A
// guard keeps to its deployment. The fallback reads the current instruction's
// opening however long the turns before it are, as the primary would.
func TestConversationSignalsFailOverTogether(t *testing.T) {
	long := strings.Repeat("A line of a long log. ", 900)
	for _, test := range []struct{ name, previous, current string }{
		{"short", "Implement step one.", "That is wrong, try again."},
		{"long previous instruction", "Implement step one. " + long, "That is wrong, try again."},
		{"long current instruction", "Implement step one.", "That is wrong, try again. " + long},
		{"both long", "Implement step one. " + long, "That is wrong, try again. " + long},
	} {
		t.Run(test.name, func(t *testing.T) {
			primary, backup := &unavailableGateway{}, &decisionGateway{}
			classifier := conversationFailoverClassifier(t, primary, backup)
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			signals, err := classifier.EvaluateAllSignalsWithHeaders(SignalEvaluationInput{
				Text: test.current, CurrentUserText: test.current, HasPriorAssistantReply: true, PriorUserMessages: []string{test.previous},
				RequestFacts: RequestFacts{Context: ctx, Turns: []ConversationTurn{
					{Role: "user", Text: test.previous}, {Role: "assistant", Text: "Step one is done."},
				}},
			})
			if err != nil {
				t.Fatal(err)
			}
			conversation := []string{"preset:feedback", "preset:turn_relation", "systemone:difficulty", "systemone:role", "systemone:same_kind"}
			if !slices.ContainsFunc(askedQuestions(t, primary.requests()), func(asked []string) bool { return slices.Equal(asked, conversation) }) {
				t.Fatalf("the primary was asked %v, want the conversation's questions in one call", askedQuestions(t, primary.requests()))
			}
			if asked := slices.Sorted(slices.Values(slices.Concat(askedQuestions(t, backup.requests())...))); !slices.Equal(asked, conversation) {
				t.Fatalf("the backup was asked %v, want each of the conversation's questions once and no guard", asked)
			}
			for _, signal := range []string{"systemone:role", "systemone:same_kind", "systemone:difficulty", "user_feedback:wrong", "turn_relation:continues"} {
				if code, failed := signals.SignalErrors[signal]; failed {
					t.Fatalf("%s failed: %s", signal, code)
				}
				if got := signals.SignalDeployments[signal]; got != "backup" {
					t.Fatalf("%s was answered by %q, want the backup", signal, got)
				}
			}
			if !slices.Contains(signals.MatchedTurnRelationRules, "continues") {
				t.Fatalf("turn relation matched %v, want the backup's answer", signals.MatchedTurnRelationRules)
			}
			if _, failed := signals.SignalErrors["jailbreak:attack"]; !failed {
				t.Fatal("the guard has no answer from its own deployment, so it reads as failed")
			}
			for _, request := range backup.requests() {
				var state string
				if err := json.Unmarshal(request["state"], &state); err != nil {
					t.Fatal(err)
				}
				if !strings.Contains(state, "Current instruction:\nThat is wrong, try again.") || !strings.Contains(state, "Previous instruction:\n") {
					t.Fatalf("the backup's view lost the current instruction's opening: %.400q", state)
				}
			}
		})
	}
}

// A feedback rule at a threshold calibrated on its deployment's own model
// keeps to it; one with a predicate of its own, or on a model with no
// calibration, fails over.
func TestApplicationRulesFailOverUnlessCalibrated(t *testing.T) {
	for _, test := range []struct {
		name, rule, signalType string
		want                   bool
	}{
		{"turn relation", "turn_relation: [{name: rule, labels: [continue]}]", config.SignalTypeTurnRelation, true},
		{"complexity", "complexity: [{name: rule, labels: [hard]}]", config.SignalTypeComplexity, true},
		{"feedback with a predicate", "user_feedbacks: [{name: rule, labels: [WRONG_ANSWER], predicate: {gte: 0.5}}]", config.SignalTypeUserFeedback, true},
		{"prompt attack", "jailbreak: [{name: rule}]", config.SignalTypeJailbreak, false},
		{"fact check", "fact_check: [{name: rule}]", config.SignalTypeFactCheck, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			document := strings.Replace(sharedTextStateConfig, "      user_feedbacks:\n        - name: wrong\n          labels: [WRONG_ANSWER]\n          input: %[2]s\n      turn_relation:\n        - name: continues\n          labels: [continue]\n          input: %[2]s\n",
				"      "+test.rule+"\n", 1)
			document = strings.Replace(document, "            - {type: user_feedback, name: wrong}\n            - {type: turn_relation, name: continues}\n",
				"            - {type: "+test.signalType+", name: rule}\n", 1)
			classifier := sharedTextStateClassifierFor(t, &decisionGateway{}, document, sharedTextStateInput)
			rule, ok := classifier.Config.ApplicationRuleByName(test.signalType, "rule")
			if !ok {
				t.Fatal("the rule did not compile")
			}
			if rule.FailsOver != test.want {
				t.Fatalf("FailsOver = %t, want %t", rule.FailsOver, test.want)
			}
		})
	}
}
