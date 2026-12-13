package extproc

import (
	"encoding/json"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
)

const toolRecoveryRoutingConfig = `version: v0.5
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
        - name: stalled
          feature: {type: count, source: {type: repeated_tool_read}}
          predicate: {gte: 3}
        - name: exhausted
          feature: {type: count, source: {type: repeated_tool_read}}
          predicate: {gte: 5}
        - name: unresolved
          feature: {type: exists, source: {type: unresolved_test_failure}}
        - name: argument_stalled
          feature: {type: count, source: {type: tool_argument_repair}}
          predicate: {gte: 2}
        - name: argument_exhausted
          feature: {type: count, source: {type: tool_argument_repair}}
          predicate: {gte: 5}
    decisions:
      - name: exhausted
        priority: 500
        rules: {operator: OR, conditions: [{type: conversation, name: exhausted}, {type: conversation, name: argument_exhausted}]}
        plugins:
          - type: fast_response
            configuration: {block: true, message: tool_recovery_budget_exhausted}
      - name: recover
        priority: 400
        rules:
          operator: OR
          conditions: [{type: conversation, name: stalled}, {type: conversation, name: unresolved}, {type: conversation, name: argument_stalled}]
        modelRefs: [{model: deep}]
      - name: default
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: fast}]
`

func TestToolRecoveryRoutesAndBlocksWithoutLearning(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(toolRecoveryRoutingConfig))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.RouterLearning.Enabled {
		t.Fatal("recovery enabled learning")
	}
	router := newLooperRouter(t, cfg)
	engine := routing.NewEngine(router, routing.DefaultOptions)
	header := routing.Header{{Name: ":method", Value: "POST"}, {Name: ":path", Value: "/v1/chat/completions"}, {Name: ":authority", Value: "router"}, {Name: ":scheme", Value: "http"}, {Name: "content-type", Value: "application/json"}}
	messages := []map[string]any{{"role": "user", "content": "repair the parser"}}
	appendCall := func(id, cmd, result string) {
		args, _ := json.Marshal(map[string]string{"command": cmd, "description": "check"})
		messages = append(messages, map[string]any{"role": "assistant", "tool_calls": []any{map[string]any{"id": id, "type": "function", "function": map[string]any{"name": "bash", "arguments": string(args)}}}}, map[string]any{"role": "tool", "tool_call_id": id, "content": result})
	}
	check := func(want string) {
		t.Helper()
		body, _ := json.Marshal(map[string]any{"model": "vllm-sr/auto", "messages": messages})
		plan, err := engine.Plan(t.Context(), &routing.Request{Header: header, Body: body})
		if err != nil {
			t.Fatal(err)
		}
		defer plan.Finish(nil)
		if want == "blocked" {
			if plan.Call != nil || plan.Immediate == nil || plan.Immediate.Status != 400 {
				t.Fatalf("budget did not block with an error: %+v", plan)
			}
			return
		}
		if plan.Call == nil || plan.Call.Route != want {
			t.Fatalf("want %s, got %+v", want, plan)
		}
		var preview services.IntentRequest
		if decodeErr := json.Unmarshal(body, &preview); decodeErr != nil {
			t.Fatal(decodeErr)
		}
		got, err := router.ClassificationService.ClassifyIntentForEval(t.Context(), preview)
		if err != nil || got.DecisionResult == nil {
			t.Fatalf("preview: %+v %v", got, err)
		}
		decision := "default"
		if want == "deep" {
			decision = "recover"
		}
		if got.DecisionResult.DecisionName != decision {
			t.Fatalf("preview diverged: %+v", got.DecisionResult)
		}
	}
	check("fast")
	appendCall("test-a", "pytest tests/a.py", "1 failed in 0.1s")
	check("deep")
	appendCall("other", "pytest tests/b.py", "1 passed in 0.1s")
	check("deep")
	appendCall("fixed", "pytest -q tests/a.py", "1 passed in 0.1s")
	check("fast")
	for i, id := range []string{"read1", "read2", "read3", "read4", "read5"} {
		appendCall(id, "cd /work && cat parser.py | grep -n token; ls src", "same line")
		if i == 2 {
			messages = append(messages, map[string]any{"role": "user", "name": "vsr_runtime", "content": "Repeated tool calls are not making progress."})
		}
		want := "fast"
		if i >= 2 {
			want = "deep"
		}
		if i == 4 {
			want = "blocked"
		}
		check(want)
	}
	appendCall("new-evidence", "cd /work && cat parser.py | grep -n token; ls src", "different line")
	check("fast")
	messages = append(messages, map[string]any{"role": "user", "content": "Inspect this file for another task."})
	check("fast")
	for i, id := range []string{"arg1", "arg2", "arg3", "arg4", "arg5"} {
		messages = append(messages,
			map[string]any{"role": "assistant", "tool_calls": []any{map[string]any{"id": id, "type": "function", "function": map[string]any{"name": "bash", "arguments": `{"command":"python check.py"}`}}}},
			map[string]any{"role": "tool", "tool_call_id": id, "content": `Error: invalid arguments: missing required property "description"`},
		)
		want := "fast"
		if i >= 1 {
			want = "deep"
		}
		if i == 4 {
			want = "blocked"
		}
		check(want)
	}
	appendCall("argument-fixed", "python check.py", "expected behavior")
	check("fast")
}
