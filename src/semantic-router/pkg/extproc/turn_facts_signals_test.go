package extproc

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
)

// turnFactsConfig sends an instruction with a picture of its own to the model
// for pictures, moves a user who asks again one model up, and leaves a loop or
// a schedule, which sends one instruction again and again, where it was.
const turnFactsConfig = `
version: v0.5
providers:
  defaults: {model: worker}
  models:
    - {name: worker, backend_refs: [{endpoint: "127.0.0.1:8000", provider: vllm}]}
    - {name: premium, backend_refs: [{endpoint: "127.0.0.1:8001", provider: vllm}]}
    - {name: sighted, backend_refs: [{endpoint: "127.0.0.1:8002", provider: vllm}]}
recipes:
  - name: default
    signals:
      input_modality:
        - {name: any_image, modality: image}
      conversation:
        - {name: new_image, feature: {type: exists, source: {type: turn_image}}}
        - {name: asked_again, feature: {type: exists, source: {type: repeated_instruction}}}
        - {name: loop, feature: {type: count, source: {type: repeated_instruction}}, predicate: {gte: 2}}
        - {name: idle, feature: {type: count, source: {type: session_idle_seconds}}, predicate: {gte: 1800}}
    decisions:
      - name: asked_again
        priority: 300
        rules:
          operator: AND
          conditions:
            - {type: conversation, name: asked_again}
            - {operator: NOT, conditions: [{type: conversation, name: loop}]}
            - {operator: NOT, conditions: [{type: conversation, name: idle}]}
        modelRefs: [{model: premium}]
      - name: pictures
        priority: 200
        rules: {operator: AND, conditions: [{type: conversation, name: new_image}, {type: input_modality, name: any_image}]}
        modelRefs: [{model: sighted}]
      - name: work
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: worker}]
global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection:
        enabled: true
        session_policy: {enabled: true}
`

func turnFactsRouter(t *testing.T) *OpenAIRouter {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(turnFactsConfig))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	return &OpenAIRouter{Config: cfg, Classifier: classifier}
}

const onePixelPNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

// A picture routes the instruction it came with. The client sends it again
// with every later request, and those route by what they ask for, though
// input_modality still sees it. A picture a tool returns is new too. The
// classify API reads a Chat conversation the same way.
func TestATurnImageIsOneTheAssistantHasNotAnswered(t *testing.T) {
	router := turnFactsRouter(t)
	service := services.NewClassificationService(router.Classifier, router.Config)
	picture := map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + onePixelPNG}}
	asked := map[string]any{"role": "user", "content": []map[string]any{{"type": "text", "text": "What does this screenshot show?"}, picture}}
	answer := map[string]any{"role": "assistant", "content": "A login form."}
	models := map[string]string{"pictures": "sighted", "work": "worker"}
	for _, tc := range []struct {
		name     string
		messages []map[string]any
		images   float64
		model    string
	}{
		{"the instruction's own picture", []map[string]any{asked}, 1, "sighted"},
		{"a later instruction without one", []map[string]any{asked, answer, {"role": "user", "content": "Now write the tests for it."}}, 0, "worker"},
		{"a later instruction with another", []map[string]any{asked, answer, {"role": "user", "content": []map[string]any{
			{"type": "text", "text": "And this one?"}, picture,
		}}}, 1, "sighted"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "messages": tc.messages})
			ctx, model := routeTurnFacts(t, router, llmprotocol.OpenAIChatV1, body)
			require.Equal(t, tc.model, model)
			require.Equal(t, min(tc.images, 1), ctx.VSRSignalValues["conversation:new_image"])
			require.Positive(t, ctx.VSRSignalValues["input_modality:any_image"], "input_modality reads the whole conversation")

			var request services.IntentRequest
			require.NoError(t, json.Unmarshal(body, &request))
			preview, err := service.ClassifyIntentForEval(context.Background(), request)
			require.NoError(t, err)
			require.NotNil(t, preview.DecisionResult)
			require.Equal(t, tc.model, models[preview.DecisionResult.DecisionName], "the classify API routes as live routing does")
		})
	}

	screenshot := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "max_tokens": 64, "messages": []map[string]any{
		agentUserText("Check the page."), agentToolCall("t1", "Screenshot"),
		{"role": "user", "content": []map[string]any{{"type": "tool_result", "tool_use_id": "t1", "content": []map[string]any{
			{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": onePixelPNG}},
		}}}},
	}})
	ctx, _ := routeTurnFacts(t, router, llmprotocol.AnthropicMessagesV1, screenshot)
	require.Equal(t, 1.0, ctx.VSRSignalValues["conversation:new_image"], "a tool result's picture is new")
}

func routeTurnFacts(t *testing.T, router *OpenAIRouter, format llmprotocol.WireFormat, body []byte) (*RequestContext, string) {
	t.Helper()
	request := decodeTurnFacts(t, format, body)
	ctx := &RequestContext{TraceContext: context.Background(), Headers: map[string]string{}, SemanticRequest: request}
	_, _, _, model, err := router.performDecisionEvaluation("vllm-sr/auto", extractSignalConversationHistory(request), ctx)
	require.NoError(t, err)
	return ctx, model
}

func decodeTurnFacts(t *testing.T, format llmprotocol.WireFormat, body []byte) *llmprotocol.Request {
	t.Helper()
	engine, err := (&OpenAIRouter{}).protocolEngine(&RequestContext{})
	require.NoError(t, err)
	request, _, _, err := engine.DecodeRequest(format, body)
	require.NoError(t, err)
	return &request
}

// An instruction sent again moves up once. Sent a third time in a row, it is
// a loop's, and sent again after the session sat idle for half an hour it is a
// schedule's: neither says the last answer fell short.
func TestALoopedOrScheduledInstructionIsNotARetry(t *testing.T) {
	router, _ := sessionMemoryRouter(t, "{enabled: true}", [2]string{"new", "neutral"})
	facts := turnFactsRouter(t)
	router.Config, router.Classifier = facts.Config, facts.Classifier
	session := t.Name()
	turns := func(n int) []map[string]any {
		messages := []map[string]any{agentUserText("Check the deployment and report.")}
		for range n {
			messages = append(messages, agentAssistantText("All healthy."), agentUserText("Check the deployment and report."))
		}
		return messages
	}
	first := answered(t, router, session, turns(0), 4000, 0)
	require.Equal(t, "work", first.decision)
	require.Zero(t, first.ctx.VSRSignalValues["conversation:idle"], "a session's first request has not been idle")

	again := answered(t, router, session, turns(1), 5000, 4000)
	require.Equal(t, "asked_again", again.decision)
	require.Less(t, again.ctx.VSRSignalValues["conversation:idle"], 60.0)

	loop := answered(t, router, session, turns(2), 6000, 5000)
	require.Equal(t, 2.0, loop.ctx.VSRSignalValues["conversation:loop"])
	require.NotEqual(t, "asked_again", loop.decision)

	// The same first repeat, four hours after the session's last answer.
	scheduled := t.Name() + "/scheduled"
	answered(t, router, scheduled, turns(0), 4000, 0)
	turn := routeAgentTurn(t, router, scheduled, turns(0))
	key := turn.ctx.routingMemory.key
	entry, ok := routerRoutingMemories.get(key, time.Hour, time.Now())
	require.True(t, ok)
	memory := storedRoutingMemory(t, turn)
	memory.StartedAt -= 4 * 3600
	memory.LastAt -= 4 * 3600
	encoded, err := json.Marshal(memory)
	require.NoError(t, err)
	require.NotContains(t, string(encoded), "deployment")
	routerRoutingMemories.drop(key)
	routerRoutingMemories.put(key, string(encoded), entry.model, time.Hour, time.Now())
	later := routeAgentTurn(t, router, scheduled, turns(1))
	require.InDelta(t, 4*3600, later.ctx.VSRSignalValues["conversation:idle"], 60)
	require.NotEqual(t, "asked_again", later.decision)
}
