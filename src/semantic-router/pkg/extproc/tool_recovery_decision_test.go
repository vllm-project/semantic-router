package extproc

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// Exercise the policy through the production codec, tool evidence extraction,
// remote semantic answers and decision evaluation, without generation calls.
func TestToolRecoverySeparatesTaskStateFromNextDecision(t *testing.T) {
	const policy = `version: v0.5
providers:
  defaults: {model: fast}
  models:
    - name: fast
      backend_refs: [{name: fast, endpoint: "127.0.0.1:8000", protocol: http, weight: 1}]
    - name: deep
      backend_refs: [{name: deep, endpoint: "127.0.0.1:8001", protocol: http, weight: 1}]
recipes:
  - name: default
    signals:
      conversation:
        - name: observed
          feature: {type: exists, source: {type: completed_tool_call}}
        - name: argument_fix
          feature: {type: exists, source: {type: tool_argument_repair}}
        - name: test_open
          feature: {type: exists, source: {type: unresolved_test_failure}}
      systemone:
        - name: task_open
          deployment: gateway
          input: {recent_tool_calls: 2, active_tool_failures: true, task_tool_calls: 6}
          question: {type: noul, instructions: "Does an observed task defect remain?"}
          predicate: {gte: 0.5}
        - name: decision_needed
          deployment: gateway
          input: {recent_tool_calls: 2, active_tool_failures: true, task_tool_calls: 6}
          question: {type: noul, instructions: "Does the next step need a new repair decision?"}
          predicate: {gte: 0.5}
    decisions:
      - name: recover
        priority: 400
        rules:
          operator: AND
          conditions:
            - {type: conversation, name: observed}
            - {operator: NOT, conditions: [{type: conversation, name: argument_fix}]}
            - {type: systemone, name: decision_needed}
            - operator: OR
              conditions: [{type: conversation, name: test_open}, {type: systemone, name: task_open}]
        modelRefs: [{model: deep}]
      - name: default
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: fast}]
global:
  model_catalog:
    deployments:
      gateway:
        provider: systemone
        schema: vllm-sr/4.0
        endpoint: GATEWAY/v1/systemone
        model: test-decision
`
	for _, tc := range []struct {
		name       string
		task       float64
		decision   float64
		operations [][2]string
		want       string
	}{
		{"no observations", .9, .9, nil, "fast"},
		{"task and decision", .9, .9, [][2]string{{"python reproduce.py", "expected 2, got 3"}}, "deep"},
		{"task but determined operation", .9, .1, [][2]string{{"python reproduce.py", "expected 2, got 3"}}, "fast"},
		{"decision without defect", .1, .9, [][2]string{{"python reproduce.py", "expected 2, got 2"}}, "fast"},
		{"known metadata correction", .9, .9, [][2]string{{"python reproduce.py", `Error: invalid arguments: missing required property "description"`}}, "fast"},
		{"native failure supports decision", .1, .9, [][2]string{{"pytest tests/a.py", "1 failed in 0.1s"}}, "deep"},
		{"unrelated pass preserves failure", .1, .9, [][2]string{{"pytest tests/a.py", "1 failed in 0.1s"}, {"pytest tests/b.py", "1 passed in 0.1s"}}, "deep"},
		{"matching pass permits recovery", .1, .9, [][2]string{{"pytest tests/a.py", "1 failed in 0.1s"}, {"pytest -q tests/a.py", "1 passed in 0.1s"}}, "fast"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gateway := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodPost || r.URL.Path != "/v1/systemone" {
					http.NotFound(w, r)
					return
				}
				var request struct {
					Questions map[string]json.RawMessage `json:"questions"`
					State     json.RawMessage            `json:"state"`
				}
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					t.Errorf("decode decision input: %v", err)
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				if len(tc.operations) > 0 && tc.name != "known metadata correction" && !strings.Contains(string(request.State), `"task_tool_calls"`) {
					t.Error("task observations did not reach the decision model")
				}
				answers := map[string]any{}
				for id := range request.Questions {
					value := tc.task
					if strings.HasSuffix(id, ":decision_needed") {
						value = tc.decision
					}
					answers[id] = map[string]any{"type": "noul", "noul": value}
				}
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(map[string]any{"answers": answers, "model": "test-decision"})
			}))
			defer gateway.Close()
			cfg, err := config.ParseYAMLBytes([]byte(strings.ReplaceAll(policy, "GATEWAY", gateway.URL)))
			if err != nil {
				t.Fatal(err)
			}
			engine := routing.NewEngine(newLooperRouter(t, cfg), routing.DefaultOptions)
			messages := []map[string]any{{"role": "user", "content": "Repair the behavior. Case: " + tc.name}}
			for i, operation := range tc.operations {
				args, _ := json.Marshal(map[string]string{"command": operation[0]})
				id := string(rune('a' + i))
				messages = append(messages,
					map[string]any{"role": "assistant", "tool_calls": []any{map[string]any{"id": id, "type": "function", "function": map[string]any{"name": "bash", "arguments": string(args)}}}},
					map[string]any{"role": "tool", "tool_call_id": id, "content": operation[1]},
				)
			}
			body, _ := json.Marshal(map[string]any{"model": "vllm-sr/auto", "messages": messages})
			header := routing.Header{{Name: ":method", Value: "POST"}, {Name: ":path", Value: "/v1/chat/completions"}, {Name: ":authority", Value: "router"}, {Name: ":scheme", Value: "http"}, {Name: "content-type", Value: "application/json"}}
			plan, err := engine.Plan(t.Context(), &routing.Request{Header: header, Body: body})
			if err != nil {
				t.Fatal(err)
			}
			defer plan.Finish(nil)
			if plan.Call == nil || plan.Call.Route != tc.want {
				t.Fatalf("want %s, got %+v", tc.want, plan)
			}
		})
	}
}
