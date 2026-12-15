package classification

import (
	"context"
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
	"sync"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice"
)

// sharedTextStateConfig asks one vllm-sr/5.0 deployment what an agent
// session's current instruction asks for, whether it is the same kind of
// work as the previous one, how hard it is, what it says about the previous
// answer and how it relates to the previous instruction. Every rule reads
// the input the second verb gives.
const sharedTextStateConfig = `version: v0.5
providers:
  defaults: {model: general}
  models:
    - name: general
      backend_refs: [{name: general, endpoint: "127.0.0.1:8000", protocol: http}]
global:
  model_catalog:
    deployments:
      gateway:
        provider: systemone
        schema: vllm-sr/5.0
        endpoint: %[1]s/v1/systemone
        model: decision-model
        capabilities: {question_types: [choice, noul, score]}
        auth: {api_key_env: TEST_SHARED_STATE_KEY}
        timeout_ms: 2000
    system:
      decision_model:
        deployment: gateway
recipes:
  - name: default
    signals:
      systemone:
        - name: role
          deployment: gateway
          input: %[2]s
          question:
            type: choice
            instructions: What does the current instruction ask for?
            choices: [{key: plan, description: plan the work}, {key: work, description: do the work}]
        - name: same_kind
          deployment: gateway
          input: %[2]s
          question: {type: noul, instructions: "Does it ask for the same kind of work as the previous instruction?"}
        - name: difficulty
          deployment: gateway
          input: %[2]s
          question: {type: score, instructions: "How hard is the instruction?", levels: [Easy, Medium, Hard]}
          predicate: {gte: 1.5}
      user_feedbacks:
        - name: wrong
          labels: [WRONG_ANSWER]
          input: %[2]s
      turn_relation:
        - name: continues
          labels: [continue]
          input: %[2]s
    decisions:
      - name: everything
        priority: 100
        rules:
          operator: OR
          conditions:
            - {type: systemone, name: role, label: plan}
            - {type: systemone, name: same_kind}
            - {type: systemone, name: difficulty}
            - {type: user_feedback, name: wrong}
            - {type: turn_relation, name: continues}
        modelRefs: [{model: general}]
`

// sharedTextStateInput is the input of an agent session's routing rules.
const sharedTextStateInput = "{history_turns: 1, max_state_bytes: 8000, render: text}"

// decisionGateway records the requests a vllm-sr/5.0 gateway takes and
// answers every question of each.
type decisionGateway struct {
	mu     sync.Mutex
	bodies []map[string]json.RawMessage
}

func (g *decisionGateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.NotFound(w, r)
		return
	}
	var body map[string]json.RawMessage
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		http.Error(w, "not a request", http.StatusBadRequest)
		return
	}
	g.mu.Lock()
	g.bodies = append(g.bodies, body)
	g.mu.Unlock()
	reply := map[string]any{"model": "decision-model"}
	if requests, batch := body["requests"]; batch {
		var entries map[string]map[string]json.RawMessage
		_ = json.Unmarshal(requests, &entries)
		responses := map[string]any{}
		for name, entry := range entries {
			responses[name] = map[string]any{"answers": gatewayAnswers(entry["questions"])}
		}
		reply["responses"] = responses
	} else {
		reply["answers"] = gatewayAnswers(body["questions"])
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(reply)
}

func (g *decisionGateway) requests() []map[string]json.RawMessage {
	g.mu.Lock()
	defer g.mu.Unlock()
	return slices.Clone(g.bodies)
}

// gatewayAnswers answers each question: yes at 0.8, the first of its levels,
// and the first choice in key order.
func gatewayAnswers(raw json.RawMessage) map[string]any {
	var questions map[string]struct {
		Type     string          `json:"type"`
		Criteria json.RawMessage `json:"criteria"`
	}
	_ = json.Unmarshal(raw, &questions)
	answers := map[string]any{}
	for id, question := range questions {
		switch question.Type {
		case "noul":
			answers[id] = map[string]any{"type": "noul", "noul": 0.8}
		case "score":
			var levels []json.RawMessage
			_ = json.Unmarshal(question.Criteria, &levels)
			probabilities := map[string]float64{"0": 1}
			for index := 1; index < len(levels); index++ {
				probabilities[fmt.Sprint(index)] = 0
			}
			answers[id] = map[string]any{"type": "score", "score": 0, "confidence": 1, "probabilities": probabilities}
		case "choice":
			var choices map[string]json.RawMessage
			_ = json.Unmarshal(question.Criteria, &choices)
			keys := slices.Sorted(maps.Keys(choices))
			probabilities := map[string]float64{}
			for _, key := range keys {
				probabilities[key] = 0.1 / float64(len(keys))
			}
			probabilities[keys[0]] += 0.9
			answers[id] = map[string]any{"type": "choice", "choice": keys[0], "probabilities": probabilities}
		}
	}
	return answers
}

func sharedTextStateClassifier(t *testing.T, gateway http.Handler, input string) *Classifier {
	t.Helper()
	return sharedTextStateClassifierFor(t, gateway, sharedTextStateConfig, input)
}

func sharedTextStateClassifierFor(t *testing.T, gateway http.Handler, document, input string) *Classifier {
	t.Helper()
	t.Setenv("TEST_SHARED_STATE_KEY", "shared-state-test-key")
	server := httptest.NewServer(gateway)
	t.Cleanup(server.Close)
	cfg, err := config.ParseYAMLBytes([]byte(fmt.Sprintf(document, server.URL, input)))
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
	return classifier
}

// paceFragment is config/fragments/signal/systemone/pace.yaml: the pace
// question an agent session's instruction rules ask beside their others.
func paceFragment(t *testing.T) string {
	t.Helper()
	return systemOneFragment(t, "pace.yaml", "pace")
}

// systemOneFragment is the systemone rule name of a file in
// config/fragments/signal/systemone, as a rule list entry.
func systemOneFragment(t *testing.T, fragment, name string) string {
	t.Helper()
	_, file, _, _ := runtime.Caller(0)
	data, err := os.ReadFile(filepath.Join(filepath.Dir(file), "../../../../config/fragments/signal/systemone", fragment))
	if err != nil {
		t.Fatal(err)
	}
	at := strings.Index(string(data), "        - name: "+name+"\n")
	if at < 0 {
		t.Fatalf("%s asks no %s question", fragment, name)
	}
	return string(data)[at:]
}

// The pace question rides the call of an agent session's other instruction
// questions: on their text state, with no call of its own, and its answer
// reaches the decisions that name its labels.
func TestThePaceQuestionSharesTheInstructionCall(t *testing.T) {
	gateway := &decisionGateway{}
	document := strings.Replace(sharedTextStateConfig, "      user_feedbacks:\n", paceFragment(t)+"      user_feedbacks:\n", 1)
	document = strings.Replace(document, "            - {type: turn_relation, name: continues}\n",
		"            - {type: turn_relation, name: continues}\n            - {type: systemone, name: pace, label: deeper}\n", 1)
	classifier := sharedTextStateClassifierFor(t, gateway, document, sharedTextStateInput)
	current := "That is wrong, think harder."
	signals, err := classifier.EvaluateAllSignalsWithHeaders(SignalEvaluationInput{
		Text: current, CurrentUserText: current, HasPriorAssistantReply: true,
		PriorUserMessages: []string{"Plan the cache migration."},
		RequestFacts: RequestFacts{Context: t.Context(), Turns: []ConversationTurn{
			{Role: "user", Text: "Plan the cache migration."},
			{Role: "assistant", Text: "Plan: move reads, then writes."},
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
	wantAsked := []string{"preset:feedback", "preset:turn_relation", "systemone:difficulty", "systemone:pace", "systemone:role", "systemone:same_kind"}
	if !slices.Equal(asked, wantAsked) {
		t.Fatalf("questions %v, want %v", asked, wantAsked)
	}
	var state string
	if err := json.Unmarshal(requests[0]["state"], &state); err != nil || !strings.HasPrefix(state, "Previous instruction:\n") {
		t.Fatalf("state %.200s is not the shared text state: %v", requests[0]["state"], err)
	}
	if !slices.Contains(signals.MatchedSystemOneRules, "pace:deeper") {
		t.Fatalf("the pace answer does not reach its label: %v", signals.MatchedSystemOneRules)
	}
	assertThePaceQuestionSaysWhatIsFaster(t, questions["systemone:pace"])
}

// assertThePaceQuestionSaysWhatIsFaster checks the pace question the decision
// model receives: faster is an explicit ask for speed or less depth, quoted
// as its cues, and says a quick question on another topic is a new task. A
// limit on the answer's length or format is normal, with a word count,
// "shorter", a Slack version, bullet points and two whole counter-examples
// quoted there and not under faster, and so is a quick side question, with
// its example quoted there.
func assertThePaceQuestionSaysWhatIsFaster(t *testing.T, raw json.RawMessage) {
	t.Helper()
	var pace struct {
		Instructions string            `json:"instructions"`
		Criteria     map[string]string `json:"criteria"`
	}
	if err := json.Unmarshal(raw, &pace); err != nil {
		t.Fatalf("the pace question %.300s: %v", raw, err)
	}
	for option, cues := range map[string][]string{
		"faster": {`"quicker"`, `"faster"`, `"hurry"`, `"just the answer"`, `"skip the explanation"`},
		"normal": {
			`"at most 120 words"`, `"shorter"`, `"Slack version"`, `"bullet points"`,
			`"Good. Now give me the Slack version: at most 120 words, keeping every fact"`, `"Make it shorter, as bullet points"`,
			`"Unrelated quick question while I have you: ...? One sentence."`,
		},
		"deeper": {`"think harder"`},
	} {
		for _, cue := range cues {
			if !strings.Contains(pace.Criteria[option], cue) {
				t.Errorf("the %s option does not quote %s: %q", option, cue, pace.Criteria[option])
			}
		}
	}
	for _, limit := range []string{"shorter", "Slack", "bullet", "words"} {
		if strings.Contains(pace.Criteria["faster"], limit) {
			t.Errorf("the faster option names the length or format limit %q: %q", limit, pace.Criteria["faster"])
		}
	}
	if !strings.Contains(pace.Criteria["faster"], "a quick or short question on another topic is a new task, not faster") {
		t.Errorf("the faster option does not say a quick question on another topic is a new task: %q", pace.Criteria["faster"])
	}
	if !strings.Contains(pace.Instructions, "A limit on the length or format of the answer") {
		t.Errorf("the instructions do not say a length or format limit is neither: %q", pace.Instructions)
	}
}

// The routing rules of an agent session read one input as one text: they
// ask their five questions about one state, in one call, however long the
// instruction is.
func TestRulesOfOneTextInputAskOneStateInOneCall(t *testing.T) {
	const (
		task     = "Find the FATAL entry in this payment service log."
		lastLine = "level=FATAL message=payment processor unavailable"
		capBytes = 8000
	)
	for name, current := range map[string]string{
		"a short instruction": "That is wrong, the reads still miss.",
		"a long instruction":  task + "\n" + strings.Repeat("level=INFO request=123 status=200 path=/payments\n", 2300) + lastLine,
	} {
		t.Run(name, func(t *testing.T) {
			gateway := &decisionGateway{}
			classifier := sharedTextStateClassifier(t, gateway, sharedTextStateInput)
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			signals, err := classifier.EvaluateAllSignalsWithHeaders(SignalEvaluationInput{
				Text: current, CurrentUserText: current, HasPriorAssistantReply: true,
				PriorUserMessages: []string{"Plan the cache migration.", "Implement step one."},
				RequestFacts: RequestFacts{Context: ctx, Turns: []ConversationTurn{
					{Role: "user", Text: "Plan the cache migration."},
					{Role: "assistant", Text: "Plan: move reads, then writes."},
					{Role: "user", Text: "Implement step one."},
					{Role: "assistant", Text: "Step one is done."},
				}},
			})
			if err != nil {
				t.Fatal(err)
			}
			requests := gateway.requests()
			if len(requests) != 1 {
				t.Fatalf("%d calls, want one", len(requests))
			}
			request := requests[0]
			if _, batch := request["requests"]; batch {
				t.Fatalf("a batch of states, want one state: %.300s", request["requests"])
			}
			var state string
			if err := json.Unmarshal(request["state"], &state); err != nil {
				t.Fatalf("state %.300s is not one text: %v", request["state"], err)
			}
			const contextPrefix = "Previous instruction:\nImplement step one.\n\nPrevious answer:\nStep one is done.\n\nCurrent instruction:\n"
			instruction, ok := strings.CutPrefix(state, contextPrefix)
			if !ok {
				t.Fatalf("state lost its conversation context: %.300q", state)
			}
			if len(current) <= capBytes {
				if instruction != current {
					t.Fatalf("short instruction = %q, want %q", instruction, current)
				}
			} else {
				const marker = "\n\n[state truncated]\n\n"
				if !strings.HasPrefix(instruction, task) || !strings.HasSuffix(instruction, lastLine) {
					t.Fatal("decision state lost the task or the final log line")
				}
				if !strings.Contains(instruction, marker) || len(instruction) > capBytes+len(marker) {
					t.Fatalf("decision state did not cap the current turn: %d bytes", len(instruction))
				}
			}
			var questions map[string]json.RawMessage
			_ = json.Unmarshal(request["questions"], &questions)
			asked := slices.Sorted(maps.Keys(questions))
			wantAsked := []string{"preset:feedback", "preset:turn_relation", "systemone:difficulty", "systemone:role", "systemone:same_kind"}
			if !slices.Equal(asked, wantAsked) {
				t.Fatalf("questions %v, want %v", asked, wantAsked)
			}
			for _, signal := range []string{"systemone:role", "systemone:same_kind", "systemone:difficulty", "user_feedback:wrong", "turn_relation:continues"} {
				if code, failed := signals.SignalErrors[signal]; failed {
					t.Fatalf("%s failed: %s (errors %v)", signal, code, signals.SignalErrors)
				}
			}
			if !slices.Contains(signals.MatchedSystemOneRules, "same_kind") {
				t.Fatalf("the shared call's answers reach every rule: %v", signals.MatchedSystemOneRules)
			}
		})
	}
}
