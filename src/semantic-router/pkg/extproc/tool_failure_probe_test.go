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

func TestToolFailureProbeRequiresBothVotes(t *testing.T) {
	policy := strings.Split(toolRecoveryRoutingConfig, "    signals:")[0] + `    signals:
      systemone:
        - name: candidate
          deployment: gateway
          input: {request: false, tool_failure_probe: initial}
          question: {type: noul, instructions: "Does this result report a failure?"}
          predicate: {gte: 0.5}
        - name: retry
          deployment: gateway
          input: {request: false, tool_failure_probe: retry}
          question: {type: noul, instructions: "Does the retry report a failure?"}
          predicate: {gte: 0.5}
        - name: confirmed
          deployment: gateway
          input: {request: false, tool_failure_probe: follow_up}
          question: {type: noul, instructions: "Do both results report the same failure?"}
          predicate: {gte: 0.5}
    decisions:
      - name: confirmed
        priority: 20
        rules:
          operator: AND
          on_unknown: no_match
          conditions:
            - {type: systemone, name: candidate}
            - operator: OR
              conditions: [{type: systemone, name: retry}, {type: systemone, name: confirmed}]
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
	const suspect = "validation mismatch on item A"
	const second = "comparison failed for item A"
	for _, tc := range []struct {
		name          string
		results       []string
		initial, next float64
		want          string
	}{
		{"ordinary", []string{"value"}, 1, 1, "fast"},
		{"pending", []string{suspect}, 1, 1, "fast"},
		{"confirmed", []string{suspect, second}, 1, 1, "deep"},
		{"first negative", []string{suspect, second}, 0, 1, "fast"},
		{"unrelated", []string{suspect, "failed to find B"}, 1, 0, "fast"},
		{"recovered", []string{suspect, "3 passed in 0.1s"}, 1, 1, "fast"},
		{"unknown", []string{suspect, second}, 1, -1, "fast"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			backend := &probeGateway{t: t, initial: tc.initial, next: tc.next}
			gateway := httptest.NewServer(backend)
			defer gateway.Close()
			cfg, err := config.ParseYAMLBytes([]byte(strings.ReplaceAll(policy, "GATEWAY", gateway.URL)))
			if err != nil {
				t.Fatal(err)
			}
			engine := routing.NewEngine(newLooperRouter(t, cfg), routing.DefaultOptions)
			messages := []map[string]any{{"role": "user", "content": "PRIVATE_TASK"}}
			for i, result := range tc.results {
				id := string(rune('a' + i))
				args := "{}"
				if tc.name == "unrelated" && i == 1 {
					args = `{"source":"other"}`
				}
				messages = append(messages,
					map[string]any{"role": "assistant", "tool_calls": []any{map[string]any{"id": id, "type": "function", "function": map[string]any{"name": "check", "arguments": args}}}},
					map[string]any{"role": "tool", "tool_call_id": id, "content": result},
				)
			}
			b, _ := json.Marshal(map[string]any{"model": "vllm-sr/auto", "messages": messages})
			header := routing.Header{{Name: ":method", Value: "POST"}, {Name: ":path", Value: "/v1/chat/completions"}, {Name: ":authority", Value: "router"}, {Name: ":scheme", Value: "http"}, {Name: "content-type", Value: "application/json"}}
			plan, err := engine.Plan(t.Context(), &routing.Request{Header: header, Body: b})
			if err != nil {
				t.Fatal(err)
			}
			defer plan.Finish(nil)
			if plan.Call == nil || plan.Call.Route != tc.want {
				t.Fatalf("want %s, got %+v", tc.want, plan)
			}
			switch tc.name {
			case "ordinary", "recovered":
				if backend.single.Load()+backend.paired.Load() != 0 {
					t.Fatal("unnecessary inference")
				}
			case "pending":
				if backend.single.Load() != 1 || backend.paired.Load() != 0 {
					t.Fatal("a first observation should ask only one question")
				}
			case "confirmed":
				if backend.single.Load() != 1 || backend.paired.Load() != 1 {
					t.Fatal("missing corroboration")
				}
			}
		})
	}
}

type probeGateway struct {
	t              *testing.T
	initial, next  float64
	single, paired atomic.Int32
}

func (g *probeGateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	type entry struct {
		Questions map[string]json.RawMessage `json:"questions"`
		State     map[string]string          `json:"state"`
	}
	var body struct {
		entry
		States map[string]entry `json:"states"`
	}
	if r.Method != http.MethodPost || json.NewDecoder(r.Body).Decode(&body) != nil {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	entries := body.States
	if entries == nil {
		entries = map[string]entry{"": body.entry}
	}
	states := map[string]any{}
	for key, part := range entries {
		var calls []map[string]any
		raw := part.State["tool_failure_probe"]
		if len(part.State) != 1 || strings.Contains(raw, "PRIVATE_TASK") || json.Unmarshal([]byte(raw), &calls) != nil {
			g.t.Errorf("invalid local state: %+v", part.State)
		}
		answers := map[string]any{}
		for id := range part.Questions {
			score := g.initial
			if strings.HasSuffix(id, ":confirmed") {
				g.paired.Add(1)
				score = g.next
				if len(calls) != 2 {
					g.t.Errorf("expected two independent results, got %s", raw)
				}
			} else if strings.HasSuffix(id, ":retry") {
				g.paired.Add(1)
				score = g.next
				if len(calls) != 1 || strings.Contains(raw, "validation mismatch on item A") {
					g.t.Errorf("expected only the retry, got %s", raw)
				}
			} else {
				g.single.Add(1)
				if len(calls) != 1 {
					g.t.Errorf("expected one result, got %d", len(calls))
				}
			}
			if score < 0 {
				w.WriteHeader(http.StatusBadRequest)
				return
			}
			answers[id] = map[string]any{"type": "noul", "noul": score}
		}
		states[key] = map[string]any{"answers": answers, "model": "test-decision"}
	}
	w.Header().Set("Content-Type", "application/json")
	if body.States == nil {
		_ = json.NewEncoder(w).Encode(states[""])
		return
	}
	_ = json.NewEncoder(w).Encode(map[string]any{"states": states, "model": "test-decision"})
}
