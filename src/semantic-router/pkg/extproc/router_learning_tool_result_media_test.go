package extproc

import (
	"context"
	"slices"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// toolMediaImage is a one-pixel PNG, standing in for the picture a read tool
// returns.
const toolMediaImage = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="

// routeWireAgentTurn routes a request of format as live routing does, then
// commits the session decision as a dispatched request does.
func routeWireAgentTurn(t *testing.T, router *OpenAIRouter, format llmprotocol.WireFormat, session string, body map[string]any) agentTurn {
	t.Helper()
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(format, mustToolLoopJSON(t, body))
	if err != nil {
		t.Fatal(err)
	}
	ctx := &RequestContext{
		TraceContext:    context.Background(),
		Headers:         map[string]string{"x-vsr-session-id": session},
		SemanticRequest: &request,
	}
	decision, _, _, model, err := router.performDecisionEvaluation("vllm-sr/auto", extractSignalConversationHistory(&request), ctx)
	if err != nil {
		t.Fatalf("performDecisionEvaluation() error = %v", err)
	}
	if err := commitAgenticSessionDecision(ctx); err != nil {
		t.Fatal(err)
	}
	return agentTurn{decision: decision, model: model, ctx: ctx}
}

func (turn agentTurn) held() bool {
	return turn.ctx.VSRSelectionMethod == selectionMethodHoldDecision && turn.protectionAction() == string(routerLearningActionHoldDecision)
}

// opencode over Chat Completions, as the harness's image instruction recorded
// it (prod-20261212T080019Z-nightly): the model re-read the picture with its
// read tool, and opencode sent the image in a user message after the tool
// results, "Attached media from tool result:". That message continues the tool
// loop: the turn holds the instruction's decision, with no decision call, and
// the instruction is still the user's.
func TestAToolResultsMediaMessageKeepsTheToolTurnHeld(t *testing.T) {
	router, decider := agentSessionRouter(t, agentSessionConfig("{previous_turns: 2}",
		"{enabled: true, hold_decision_on_tool_turns: true}"), "plan", "implement")
	instruction := "Describe docs/diagram.png in answers/diagram.md."
	chat := func(messages ...map[string]any) map[string]any {
		return map[string]any{"model": "vllm-sr/auto", "stream": true, "max_tokens": 64, "messages": messages}
	}
	image := map[string]any{"type": "image_url", "image_url": map[string]any{"url": toolMediaImage}}
	messages := []map[string]any{
		{"role": "system", "content": "You are a coding agent."},
		{"role": "user", "content": []map[string]any{{"type": "text", "text": instruction}, image}},
	}
	turn := routeWireAgentTurn(t, router, llmprotocol.OpenAIChatV1, "oc1", chat(messages...))
	if turn.decision != "plan" || turn.model != "strong" || decider.calls() != 1 {
		t.Fatalf("instruction: %s on %s after %d calls", turn.decision, turn.model, decider.calls())
	}

	messages = append(messages,
		map[string]any{"role": "assistant", "content": "", "tool_calls": []map[string]any{
			{"id": "call_read", "type": "function", "function": map[string]any{"name": "read", "arguments": `{"filePath":"docs/diagram.png"}`}},
			{"id": "call_ls", "type": "function", "function": map[string]any{"name": "bash", "arguments": `{"command":"ls answers"}`}},
		}},
		map[string]any{"role": "tool", "tool_call_id": "call_read", "content": "Image read successfully"},
		map[string]any{"role": "tool", "tool_call_id": "call_ls", "content": "total 0"},
		map[string]any{"role": "user", "content": []map[string]any{{"type": "text", "text": "Attached media from tool result:"}, image}},
	)
	turn = routeWireAgentTurn(t, router, llmprotocol.OpenAIChatV1, "oc1", chat(messages...))
	if !turn.held() || turn.decision != "plan" || turn.model != "strong" || decider.calls() != 1 {
		t.Fatalf("the media turn: %s on %s after %d calls, method %q", turn.decision, turn.model, decider.calls(), turn.ctx.VSRSelectionMethod)
	}
	if index := replayUserTurnIndex(turn.ctx); index != 0 {
		t.Fatalf("the media message moved the turn index to %d", index)
	}
	request := turn.ctx.SemanticRequest
	history := extractSignalConversationHistory(request)
	signals := router.prepareSignalEvaluationInput(history)
	if history.startsInstruction || history.currentUserMessage != instruction || signals.hasAssistantReply || !history.lastUserAfterToolResult {
		t.Fatalf("the media message read as the user's: starts %v, current %q, feedback %v, after tool results %v",
			history.startsInstruction, history.currentUserMessage, signals.hasAssistantReply, history.lastUserAfterToolResult)
	}
	if got := unansweredTurnMessages(request.Messages); len(got) != 3 {
		t.Fatalf("the turn's unanswered messages are %d, want both tool results and the media", len(got))
	}

	messages = append(messages,
		map[string]any{"role": "assistant", "content": "", "tool_calls": []map[string]any{
			{"id": "call_write", "type": "function", "function": map[string]any{"name": "write", "arguments": `{"filePath":"answers/diagram.md"}`}},
		}},
		map[string]any{"role": "tool", "tool_call_id": "call_write", "content": "Wrote file successfully."},
	)
	if turn = routeWireAgentTurn(t, router, llmprotocol.OpenAIChatV1, "oc1", chat(messages...)); !turn.held() || decider.calls() != 1 {
		t.Fatalf("the next tool turn: %s after %d calls, method %q", turn.decision, decider.calls(), turn.ctx.VSRSelectionMethod)
	}

	messages = append(messages, map[string]any{"role": "assistant", "content": "Done."},
		map[string]any{"role": "user", "content": "New task, unrelated to the diagram: add a CHANGELOG entry."})
	if turn = routeWireAgentTurn(t, router, llmprotocol.OpenAIChatV1, "oc1", chat(messages...)); turn.held() || turn.decision != "implement" || decider.calls() != 2 {
		t.Fatalf("a new instruction: %s after %d calls, held %v", turn.decision, decider.calls(), turn.held())
	}
}

// Codex over Responses with an image a tool returned in a user item after its
// function_call_output: the same rule holds the turn.
func TestAToolResultsMediaItemKeepsTheResponsesToolTurnHeld(t *testing.T) {
	router, decider := agentSessionRouter(t, agentSessionConfig("{previous_turns: 2}",
		"{enabled: true, hold_decision_on_tool_turns: true}"), "plan", "implement")
	responses := func(items ...map[string]any) map[string]any {
		return map[string]any{"model": "vllm-sr/auto", "store": false, "input": items}
	}
	input := []map[string]any{{"type": "message", "role": "user", "content": []map[string]any{
		{"type": "input_text", "text": "Describe docs/diagram.png in answers/diagram.md."},
	}}}
	if turn := routeWireAgentTurn(t, router, llmprotocol.OpenAIResponsesV1, "cx1", responses(input...)); turn.decision != "plan" || decider.calls() != 1 {
		t.Fatalf("instruction: %s after %d calls", turn.decision, decider.calls())
	}
	input = slices.Concat(input, []map[string]any{
		{"type": "function_call", "call_id": "call_view", "name": "view_image", "arguments": `{"path":"docs/diagram.png"}`},
		{"type": "function_call_output", "call_id": "call_view", "output": "attached the image"},
		{"type": "message", "role": "user", "content": []map[string]any{{"type": "input_image", "image_url": toolMediaImage}}},
	})
	if turn := routeWireAgentTurn(t, router, llmprotocol.OpenAIResponsesV1, "cx1", responses(input...)); !turn.held() || turn.model != "strong" || decider.calls() != 1 {
		t.Fatalf("the media turn: %s on %s after %d calls, method %q", turn.decision, turn.model, decider.calls(), turn.ctx.VSRSelectionMethod)
	}
}
