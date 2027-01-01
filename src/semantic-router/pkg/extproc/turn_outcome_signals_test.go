package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
)

const turnOutcomeConfig = `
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
        - name: failing_tests
          feature: {type: count, source: {type: failed_test_result}}
          predicate: {gte: 1}
        - name: interrupted
          feature: {type: exists, source: {type: interrupted_turn}}
        - name: repeated
          feature: {type: exists, source: {type: repeated_instruction}}
    decisions:
      - name: outcome
        priority: 200
        rules:
          operator: OR
          conditions:
            - {type: conversation, name: failing_tests}
            - {type: conversation, name: interrupted}
            - {type: conversation, name: repeated}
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

// turnOutcome is what a request's conversation says about the turn.
type turnOutcome struct {
	failingTests float64
	interrupted  float64
	repeated     float64
}

func turnOutcomeOf(values map[string]float64) turnOutcome {
	return turnOutcome{values["conversation:failing_tests"], values["conversation:interrupted"], values["conversation:repeated"]}
}

var (
	pytestRunFailed = claudeCodeStep{"Bash", map[string]any{"command": "pytest -q"}, map[string]any{"is_error": true, "content": "..F\n1 failed, 2 passed in 0.05s"}}
	pytestRunPassed = claudeCodeStep{"Bash", map[string]any{"command": "pytest -q"}, map[string]any{"is_error": false, "content": "...\n3 passed in 0.04s"}}
	// interruptedBash is a Bash call the user stopped, as Claude Code
	// returns it: a rejected tool result and the interrupt marker.
	interruptedBash = claudeCodeStep{"Bash", map[string]any{"command": "make"}, map[string]any{"is_error": true, "content": "The user doesn't want to proceed with this tool use. The tool use was rejected."}}
	interruptMarker = map[string]any{"type": "text", "text": "[Request interrupted by user for tool use]"}
)

// codexTestRun is an exec_command result whose output ends with a pytest
// summary, under the header Codex writes.
func codexTestRun(code int, summary string) codexStep {
	return codexStep{tool: "exec_command", output: fmt.Sprintf("Chunk ID: d9a39a\nWall time: 0.5000 seconds\nProcess exited with code %d\nOriginal token count: 9\nOutput:\n%s\n", code, summary)}
}

func turnOutcomeRouter(t *testing.T) *OpenAIRouter {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(turnOutcomeConfig))
	if err != nil {
		t.Fatalf("ParseYAMLBytes() error = %v", err)
	}
	classifier, err := classification.NewClassifier(cfg)
	if err != nil {
		t.Fatalf("NewClassifier() error = %v", err)
	}
	return &OpenAIRouter{Config: cfg, Classifier: classifier}
}

// routeTurnOutcome routes body as live routing does and returns the model and
// the turn's outcome facts.
func routeTurnOutcome(t *testing.T, router *OpenAIRouter, format llmprotocol.WireFormat, body []byte) (string, turnOutcome) {
	t.Helper()
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(format, body)
	if err != nil {
		t.Fatal(err)
	}
	ctx := &RequestContext{TraceContext: context.Background(), Headers: map[string]string{}, SemanticRequest: &request}
	_, _, _, model, err := router.performDecisionEvaluation("vllm-sr/auto", liveConversationHistory(router, ctx), ctx)
	if err != nil {
		t.Fatalf("performDecisionEvaluation() error = %v", err)
	}
	return model, turnOutcomeOf(ctx.VSRSignalValues)
}

// Live routing reads the turn's outcome from the conversation an agent
// harness resends: failing test runs from the runner's summary in a tool
// result, Claude Code's interrupt marker, and an instruction sent again.
func TestTurnOutcomeSignalsReadAgentConversations(t *testing.T) {
	router := turnOutcomeRouter(t)
	interrupted := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "max_tokens": 64, "messages": append(
		claudeCodeMessages([]claudeCodeStep{interruptedBash}, interruptMarker),
		map[string]any{"role": "user", "content": "Use the test target instead."})})
	answered := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "max_tokens": 64, "messages": append(
		claudeCodeMessages([]claudeCodeStep{interruptedBash}, interruptMarker),
		map[string]any{"role": "user", "content": "Use the test target instead."},
		map[string]any{"role": "assistant", "content": "Done: the test target passes."},
		map[string]any{"role": "user", "content": "Now update the docs."})})
	repeated := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "max_tokens": 64, "messages": []map[string]any{
		{"role": "user", "content": "Run the tests."},
		{"role": "assistant", "content": "All 3 tests pass."},
		{"role": "user", "content": "run the tests"},
	}})
	for _, tc := range []struct {
		name   string
		format llmprotocol.WireFormat
		body   []byte
		want   turnOutcome
		model  string
	}{
		{"failing test runs count", llmprotocol.AnthropicMessagesV1, claudeCodeLoop(t, pytestRunFailed, pytestRunFailed), turnOutcome{failingTests: 2}, "premium"},
		{"a passing run clears them", llmprotocol.AnthropicMessagesV1, claudeCodeLoop(t, pytestRunFailed, pytestRunPassed), turnOutcome{}, "worker"},
		{"other tool results keep them", llmprotocol.AnthropicMessagesV1, claudeCodeLoop(t, pytestRunFailed, readPassed, bashFailed), turnOutcome{failingTests: 1}, "premium"},
		{"codex test runs count", llmprotocol.OpenAIResponsesV1, codexLoop(t, codexTestRun(1, "..F\n1 failed, 2 passed in 0.05s"), codexTestRun(1, "=== 2 failed in 0.1s ===")), turnOutcome{failingTests: 2}, "premium"},
		{"a codex passing run clears them", llmprotocol.OpenAIResponsesV1, codexLoop(t, codexTestRun(1, "=== 2 failed in 0.1s ==="), codexTestRun(0, "=== 2 passed in 0.1s ===")), turnOutcome{}, "worker"},
		{"an interrupt marks the next instruction", llmprotocol.AnthropicMessagesV1, interrupted, turnOutcome{interrupted: 1}, "premium"},
		{"an answer clears the interrupt", llmprotocol.AnthropicMessagesV1, answered, turnOutcome{}, "worker"},
		{"an instruction sent again", llmprotocol.AnthropicMessagesV1, repeated, turnOutcome{repeated: 1}, "premium"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model, outcome := routeTurnOutcome(t, router, tc.format, tc.body)
			if outcome != tc.want || model != tc.model {
				t.Fatalf("outcome %+v routes to %q, want %+v to %q", outcome, model, tc.want, tc.model)
			}
		})
	}
}

// The classify API reads the same outcome from Chat Completions messages as
// live routing does.
func TestPreviewReadsTheTurnOutcomeLikeLiveRouting(t *testing.T) {
	router := turnOutcomeRouter(t)
	service := services.NewClassificationService(router.Classifier, router.Config)
	decisionModels := map[string]string{"outcome": "premium", "work": "worker"}
	failed, passed := "..F\n1 failed, 2 passed in 0.05s", "...\n3 passed in 0.04s"
	for _, tc := range []struct {
		name string
		body []byte
		want turnOutcome
	}{
		{"failing test runs", chatToolLoop(t, "exec_command", []string{failed, failed}), turnOutcome{failingTests: 2}},
		{"a passing run", chatToolLoop(t, "exec_command", []string{failed, passed}), turnOutcome{}},
		{"an interrupt", chatToolLoop(t, "exec_command", []string{failed},
			map[string]any{"role": "user", "content": "[Request interrupted by user] Use the test target."}), turnOutcome{interrupted: 1}},
		{"an instruction sent again", chatToolLoop(t, "exec_command", []string{passed},
			map[string]any{"role": "assistant", "content": "All tests pass."},
			map[string]any{"role": "user", "content": "Fix the failing build!"}), turnOutcome{repeated: 1}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model, outcome := routeTurnOutcome(t, router, llmprotocol.OpenAIChatV1, tc.body)
			var request services.IntentRequest
			if err := json.Unmarshal(tc.body, &request); err != nil {
				t.Fatal(err)
			}
			preview, err := service.ClassifyIntentForEval(context.Background(), request)
			if err != nil {
				t.Fatalf("ClassifyIntentForEval() error = %v", err)
			}
			if preview.DecisionResult == nil {
				t.Fatalf("preview matched no decision: %+v", preview)
			}
			previewModel, previewOutcome := decisionModels[preview.DecisionResult.DecisionName], turnOutcomeOf(preview.SignalValues)
			if outcome != tc.want || previewOutcome != outcome || previewModel != model {
				t.Fatalf("live reads %+v and routes to %q, preview reads %+v and routes to %q; want %+v", outcome, model, previewOutcome, previewModel, tc.want)
			}
		})
	}
}
