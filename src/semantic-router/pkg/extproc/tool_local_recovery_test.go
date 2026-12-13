package extproc

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// The production Plan path must skip inference, not merely ignore its answer.
func TestLocalToolRecoveryRoutesWithOnDemandInference(t *testing.T) {
	policy := strings.Replace(toolRecoveryRoutingConfig, "type: unresolved_test_failure", "type: tool_repair_failure", 1)
	policy = strings.Replace(policy, "    decisions:", `        - name: stale_probe
          feature: {type: count, source: {type: pre_edit_repeated_output}}
          predicate: {gte: 2, lt: 4}
        - name: deadline
          feature: {type: exists, source: {type: tool_timeout}}
      systemone:
        - name: local_failure
          deployment: gateway
          input: {request: false, tool_failure_review: true}
          question: {type: noul, instructions: "Does this result explicitly report an actual failure?"}
          predicate: {gte: 0.5}
    decisions:`, 1)
	policy = strings.Replace(policy, "conditions: [{type: conversation, name: stalled},", "on_unknown: no_match\n          conditions: [{type: systemone, name: local_failure}, {type: conversation, name: deadline}, {type: conversation, name: stale_probe}, {type: conversation, name: stalled},", 1)
	policy += `global:
  model_catalog:
    deployments:
      gateway:
        provider: systemone
        schema: vllm-sr/4.0
        endpoint: GATEWAY/v1/systemone
        model: test-decision
`
	const failed = "1 failed in 0.1s"
	const passed = "1 passed in 0.1s"
	const ambiguous = "suite reports: expected 2, got 3; check failed"
	const timeout = "[tool execution: first_exit_code=124 exit_code=0 elapsed_ms=2010]"
	for _, tc := range []struct {
		name        string
		operations  [][2]string
		score       float64
		unavailable bool
		want        string
		calls       int32
	}{
		{name: "no observations", want: "fast"},
		{name: "masked upstream timeout", operations: [][2]string{{"timeout 2 build | head", timeout}}, want: "deep"},
		{name: "recovered timeout", operations: [][2]string{{"timeout 2 build | head", timeout}, {"timeout 2 build | head", "done"}}, want: "fast"},
		{name: "stalled trials", operations: [][2]string{{"runtime -e 'a'", "same"}, {"runtime -e 'b'", "same"}}, want: "deep"},
		{name: "novel observation", operations: [][2]string{{"runtime -e 'a'", "same"}, {"runtime -e 'b'", "same"}, {"runtime -e 'c'", "different"}}, want: "fast"},
		{name: "soft limit never blocks", operations: [][2]string{{"runtime -e 'a'", "same"}, {"runtime -e 'b'", "same"}, {"runtime -e 'c'", "same"}, {"runtime -e 'd'", "same"}}, want: "fast"},
		{name: "first baseline", operations: [][2]string{{"pytest tests/a.py", failed}}, want: "fast"},
		{name: "failed retry", operations: [][2]string{{"pytest tests/a.py", failed}, {"pytest -q tests/a.py", failed}}, want: "deep"},
		{name: "ordinary read after failure", operations: [][2]string{{"pytest tests/a.py", failed}, {"pytest tests/a.py", failed}, {"cat module.py", "implementation"}}, want: "fast"},
		{name: "verified recovery", operations: [][2]string{{"pytest tests/a.py", failed}, {"pytest -q tests/a.py", passed}}, want: "fast"},
		{name: "unrelated pass cannot clear", operations: [][2]string{{"pytest tests/a.py", failed}, {"pytest tests/b.py", passed}, {"pytest -q tests/a.py", failed}}, want: "deep"},
		{name: "exact repeated read", operations: [][2]string{{"cat module.py", "same"}, {"cat module.py", "same"}, {"cat module.py", "same"}}, want: "deep"},
		{name: "single ambiguous baseline", operations: [][2]string{{"python verify.py", ambiguous}}, score: .9, want: "fast"},
		{name: "local failure", operations: [][2]string{{"python verify.py", ambiguous}, {"python verify.py", ambiguous}}, score: .9, want: "deep", calls: 1},
		{name: "local nonfailure", operations: [][2]string{{"python verify.py", ambiguous}, {"python verify.py", ambiguous}}, score: .1, want: "fast", calls: 1},
		{name: "local unavailable", operations: [][2]string{{"python verify.py", ambiguous}, {"python verify.py", ambiguous}}, unavailable: true, want: "fast", calls: 1},
		{name: "old ambiguous event", operations: [][2]string{{"python verify.py", ambiguous}, {"python verify.py", ambiguous}, {"cat module.py", "implementation"}}, score: .9, want: "fast"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			gateway := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodPost || r.URL.Path != "/v1/systemone" {
					http.NotFound(w, r)
					return
				}
				calls.Add(1)
				var request struct {
					Questions map[string]json.RawMessage `json:"questions"`
					State     map[string]string          `json:"state"`
				}
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					t.Errorf("decode input: %v", err)
				}
				if len(request.Questions) != 1 || len(request.State) != 1 || request.State["tool_failure_review"] == "" || strings.Contains(request.State["tool_failure_review"], "PRIVATE_TASK") {
					t.Errorf("expected one local question without task history: %+v", request)
				}
				if tc.unavailable {
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				answers := map[string]any{}
				for id := range request.Questions {
					answers[id] = map[string]any{"type": "noul", "noul": tc.score}
				}
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(map[string]any{"answers": answers, "model": "test-decision"})
			}))
			defer gateway.Close()
			cfg, err := config.ParseYAMLBytes([]byte(strings.ReplaceAll(policy, "GATEWAY", gateway.URL)))
			if err != nil {
				t.Fatal(err)
			}
			if cfg.RouterLearning.Enabled {
				t.Fatal("unexpected session learning")
			}
			engine := routing.NewEngine(newLooperRouter(t, cfg), routing.DefaultOptions)
			messages := []map[string]any{{"role": "user", "content": "PRIVATE_TASK: repair the parser"}}
			for i, op := range tc.operations {
				args, _ := json.Marshal(map[string]string{"command": op[0], "description": "check"})
				id := string(rune('a' + i))
				messages = append(messages,
					map[string]any{"role": "assistant", "tool_calls": []any{map[string]any{"id": id, "type": "function", "function": map[string]any{"name": "bash", "arguments": string(args)}}}},
					map[string]any{"role": "tool", "tool_call_id": id, "content": op[1]},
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
			if calls.Load() != tc.calls {
				t.Fatalf("inference calls = %d, want %d", calls.Load(), tc.calls)
			}
		})
	}
}
