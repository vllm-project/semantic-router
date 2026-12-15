package extproc

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// toolTurnRepeatConfig escalates a request the client sends again while the
// tool loop runs, and a reply that repeats the one before it.
const toolTurnRepeatConfig = `
version: v0.5
providers:
  defaults:
    model: worker
  models:
    - name: worker
      backend_refs:
        - endpoint: 127.0.0.1:8000
          provider: vllm
    - name: premium
      backend_refs:
        - endpoint: 127.0.0.1:8001
          provider: vllm
recipes:
  - name: default
    signals:
      conversation:
        - name: repeat_request
          feature:
            type: count
            source:
              type: identical_request_repeat
          predicate:
            gte: 1
        - name: repeat_reply
          feature:
            type: count
            source:
              type: repeated_assistant_reply
          predicate:
            gte: 1
        - name: live_loop
          feature:
            type: count
            source:
              type: active_tool_loop
          predicate:
            gte: 1
    decisions:
      - name: escalate
        priority: 200
        rules:
          operator: OR
          conditions:
            - operator: AND
              conditions:
                - type: conversation
                  name: repeat_request
                - type: conversation
                  name: live_loop
            - operator: AND
              conditions:
                - type: conversation
                  name: repeat_reply
                - type: conversation
                  name: live_loop
        modelRefs:
          - model: premium
      - name: work
        priority: 1
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: worker
`

func toolTurnRepeatRouter(t *testing.T) *OpenAIRouter {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	cfg, err := config.ParseYAMLBytes([]byte(toolTurnRepeatConfig))
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
	classifier, err := classification.NewClassifier(cfg)
	if err != nil {
		t.Fatalf("NewClassifier() error = %v", err)
	}
	return &OpenAIRouter{Config: cfg, Classifier: classifier}
}

// A client that resends a request whose reply it discarded keeps the
// conversation unchanged, so only the session can see the repeat.
func TestRepeatedRequestEscalatesInsideTheToolLoop(t *testing.T) {
	router := toolTurnRepeatRouter(t)
	body := mustToolLoopJSON(t, map[string]any{
		"model": "vllm-sr/auto", "max_tokens": 64,
		"messages": claudeCodeMessages([]claudeCodeStep{readPassed}),
	})
	if model := routeWindowBody(t, router, body); model != "worker" {
		t.Fatalf("first request: %s, want worker", model)
	}
	if model := routeWindowBody(t, router, body); model != "premium" {
		t.Fatalf("resent request: %s, want premium", model)
	}
}

// A reply that repeats the one before it escalates, and the same reply outside
// a tool loop does not.
func TestRepeatedReplyEscalatesInsideTheToolLoop(t *testing.T) {
	router := toolTurnRepeatRouter(t)
	repeated := claudeCodeMessages([]claudeCodeStep{readPassed, readPassed})
	if model := routeWindowBody(t, router, mustToolLoopJSON(t, map[string]any{
		"model":      "vllm-sr/auto",
		"max_tokens": 64, "messages": repeated,
	})); model != "premium" {
		t.Fatalf("repeated reply in a tool loop: %s, want premium", model)
	}
	repeated = append(repeated, agentAssistantText("All done."), agentUserText("Thanks."))
	if model := routeWindowBody(t, router, mustToolLoopJSON(t, map[string]any{
		"model":      "vllm-sr/auto",
		"max_tokens": 64, "messages": repeated,
	})); model != "worker" {
		t.Fatalf("repeated reply outside a tool loop: %s, want worker", model)
	}
}
