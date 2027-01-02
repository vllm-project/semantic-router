package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// claudeCodeRefusalNote is the note Claude Code 2.1.284 sends, as a user
// message of its own, to go on once after a provider's safety classifier
// stopped an answer.
const claudeCodeRefusalNote = "Your response above was stopped by a safety classifier — this is not a tool or API error. " +
	"The rest of it was withheld, and tool calls in it that had not finished did not run. Do not produce that content again, even reworded."

// writeAnthropicRefusal answers as Anthropic's Messages API answers a request
// its safety classifier stops: stop_reason refusal with its stop_details,
// before any of the answer or, when late, after its first words.
func writeAnthropicRefusal(w http.ResponseWriter, stream, late bool) {
	usage := map[string]any{"input_tokens": 200, "output_tokens": 3}
	details := map[string]any{"type": "refusal", "category": "cyber", "explanation": nil}
	content := []any{}
	if late {
		content = []any{map[string]any{"type": "text", "text": "Here is how"}}
	}
	if !stream {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id": "msg-refused", "type": "message", "role": "assistant", "model": "refuse-model", "content": content,
			"stop_reason": "refusal", "stop_sequence": nil, "stop_details": details, "usage": usage,
		})
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	events := []map[string]any{{"type": "message_start", "message": map[string]any{
		"id": "msg-refused", "type": "message", "role": "assistant", "model": "refuse-model", "content": []any{},
		"stop_reason": nil, "stop_sequence": nil, "usage": map[string]any{"input_tokens": 200, "output_tokens": 1},
	}}}
	if late {
		events = append(events,
			map[string]any{"type": "content_block_start", "index": 0, "content_block": map[string]any{"type": "text", "text": ""}},
			map[string]any{"type": "content_block_delta", "index": 0, "delta": map[string]any{"type": "text_delta", "text": "Here is how"}},
			map[string]any{"type": "content_block_stop", "index": 0})
	}
	events = append(events,
		map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": "refusal", "stop_sequence": nil, "stop_details": details}, "usage": usage},
		map[string]any{"type": "message_stop"})
	for _, event := range events {
		data, _ := json.Marshal(event)
		_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event["type"], data)
	}
}

// writeAnthropicLongThinking streams a thinking block with its text left out,
// as Claude sends it unless the request asks for a summary, and answers once
// thought is closed.
func writeAnthropicLongThinking(w http.ResponseWriter, r *http.Request, thought <-chan struct{}) {
	w.Header().Set("Content-Type", "text/event-stream")
	write := func(events ...map[string]any) {
		for _, event := range events {
			data, _ := json.Marshal(event)
			_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event["type"], data)
		}
		w.(http.Flusher).Flush()
	}
	write(map[string]any{"type": "message_start", "message": map[string]any{
		"id": "msg-thinks", "type": "message", "role": "assistant", "model": "think-long-model", "content": []any{},
		"stop_reason": nil, "stop_sequence": nil, "usage": map[string]any{"input_tokens": 200, "output_tokens": 1},
	}}, map[string]any{"type": "content_block_start", "index": 0, "content_block": map[string]any{"type": "thinking", "thinking": "", "signature": ""}})
	select {
	case <-thought:
	case <-r.Context().Done():
		return
	}
	write(map[string]any{"type": "content_block_delta", "index": 0, "delta": map[string]any{"type": "signature_delta", "signature": "c2lnbmVk"}},
		map[string]any{"type": "content_block_stop", "index": 0},
		map[string]any{"type": "content_block_start", "index": 1, "content_block": map[string]any{"type": "text", "text": ""}},
		map[string]any{"type": "content_block_delta", "index": 1, "delta": map[string]any{"type": "text_delta", "text": "Here is the check"}},
		map[string]any{"type": "content_block_stop", "index": 1},
		map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": "end_turn", "stop_sequence": nil}, "usage": map[string]any{"output_tokens": 900}},
		map[string]any{"type": "message_stop"})
}

// refusalModels are Claude models that refuse, before any of the answer and
// after part of it, one that thinks for long and answers, another Claude
// model, all published by Anthropic, and an OpenAI model that answers.
const refusalModels = `    - name: other-chat
      provider_model_id: chat-only
      api_format: openai
      publisher: OpenAI
      backend_refs: [{name: fake-other-chat, endpoint: BACKEND, protocol: http, provider: vllm}]
    - name: refuse-msg
      provider_model_id: refuse-model
      api_format: messages
      publisher: Anthropic
      backend_refs: [{name: fake-refuse-msg, endpoint: BACKEND, protocol: http, provider: anthropic}]
    - name: refuse-late-msg
      provider_model_id: refuse-late-model
      api_format: messages
      publisher: Anthropic
      backend_refs: [{name: fake-refuse-late-msg, endpoint: BACKEND, protocol: http, provider: anthropic}]
    - name: think-long-msg
      provider_model_id: think-long-model
      api_format: messages
      publisher: Anthropic
      backend_refs: [{name: fake-think-long-msg, endpoint: BACKEND, protocol: http, provider: anthropic}]
    - name: sibling-msg
      provider_model_id: sibling-model
      api_format: messages
      publisher: Anthropic
      backend_refs: [{name: fake-sibling-msg, endpoint: BACKEND, protocol: http, provider: anthropic}]
`

const refusalSignals = `        - {name: refuseswitch, operator: OR, keywords: ["REFUSESWITCH"], case_sensitive: true}
        - {name: refusepass, operator: OR, keywords: ["REFUSEPASS"], case_sensitive: true}
        - {name: refuselate, operator: OR, keywords: ["REFUSELATE"], case_sensitive: true}
        - {name: thinklong, operator: OR, keywords: ["THINKLONG"], case_sensitive: true}
`

// refusalDecisions route to a refusing Claude model, then its sibling and
// the OpenAI model: switch_vendor asks another vendor, and refusepass passes
// the refusal on.
const refusalDecisions = `      - name: refuseswitch
        priority: 220
        rules: {operator: AND, conditions: [{type: keyword, name: refuseswitch}]}
        modelRefs: [{model: refuse-msg}, {model: sibling-msg}, {model: other-chat}]
        fallback: {enabled: true, max_attempts: 3}
        on_refusal: switch_vendor
      - name: refusepass
        priority: 220
        rules: {operator: AND, conditions: [{type: keyword, name: refusepass}]}
        modelRefs: [{model: refuse-msg}, {model: other-chat}]
        fallback: {enabled: true, max_attempts: 2}
      - name: refuselate
        priority: 220
        rules: {operator: AND, conditions: [{type: keyword, name: refuselate}]}
        modelRefs: [{model: refuse-late-msg}, {model: other-chat}]
        fallback: {enabled: true, max_attempts: 2}
        on_refusal: switch_vendor
      - name: thinklong
        priority: 220
        rules: {operator: AND, conditions: [{type: keyword, name: thinklong}]}
        modelRefs: [{model: think-long-msg}, {model: other-chat}]
        fallback: {enabled: true, max_attempts: 2}
        on_refusal: switch_vendor
`

// withRefusals adds the refusing models and their decisions.
func withRefusals(cfg string) string {
	backend := servedBackendRef.FindStringSubmatch(cfg)[1]
	cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(refusalModels, "BACKEND", backend)+"entrypoints:\n", 1)
	return strings.Replace(cfg, "    decisions:\n      - name: block\n", refusalSignals+"    decisions:\n"+refusalDecisions+"      - name: block\n", 1)
}

func messagesBody(t *testing.T, stream bool, messages ...map[string]any) string {
	t.Helper()
	body, err := json.Marshal(map[string]any{"model": "vllm-sr/auto", "max_tokens": 256, "stream": stream, "messages": messages})
	require.NoError(t, err)
	return string(body)
}

// A buffered answer the provider refuses is asked once of the decision's
// candidate from another vendor, which answers the client: the Claude
// sibling is passed over. The response says so, and Replay records the
// refused call in the fallback audit and the answer as complete.
func TestABufferedRefusalIsAskedOfAnotherVendorOnce(t *testing.T) {
	h := newServedModelHarness(t, withRefusals)
	call := h.send(t, "/v1/messages", messagesBody(t, false, agentUserText("REFUSESWITCH explain the check")))
	require.Equal(t, http.StatusOK, call.status)
	require.Equal(t, []string{"refuse-model", "chat-only"}, call.called)
	require.Contains(t, string(call.body), "ok from chat-only")
	require.Equal(t, headers.FinishReasonRefusalRetried, call.header.Get(headers.VSRFinishReason))
	require.NotContains(t, call.header.Get(headers.VSRWarnings), "stop_details", "nobody misses why the first answer was refused")
	require.Equal(t, "other-chat", call.header.Get(headers.VSRSelectedModel))
	require.Equal(t, "other-chat", call.record.SelectedModel)
	require.Equal(t, "response_complete", call.record.TerminalReason)
	outcomes := fallbackOutcomes(call.record)
	require.Len(t, outcomes, 1)
	require.Equal(t, "succeeded", outcomes[0].Metadata["final_status"])
	// The refused answer was a call: its attempt keeps the usage it reported,
	// and its cost, which the request's leaves out, keeps the request from
	// reading as fully priced.
	refused := fallbackExecution(t, call.record).Attempts[0]
	require.Equal(t, 200, refused.PromptTokens)
	require.Equal(t, 3, refused.CompletionTokens)
	require.Nil(t, refused.Cost)
	require.Equal(t, 1, call.record.CostAccounting.UnpricedAttempts)
}

// Under the default, pass, the client gets the refusal as the provider sent
// it, with no second call; the response and Replay name the refusal.
func TestAProviderRefusalPassesOnByDefault(t *testing.T) {
	h := newServedModelHarness(t, withRefusals)
	call := h.send(t, "/v1/messages", messagesBody(t, false, agentUserText("REFUSEPASS explain the check")))
	require.Equal(t, http.StatusOK, call.status)
	require.Equal(t, []string{"refuse-model"}, call.called)
	require.Contains(t, string(call.body), `"stop_reason":"refusal"`)
	require.Equal(t, headers.FinishReasonRefusal, call.header.Get(headers.VSRFinishReason))
	require.Equal(t, terminalReasonProviderRefusal, call.record.TerminalReason)
}

// A stream the provider refuses before any of its answer falls back in the
// standalone gateway's call to another vendor's candidate, whose stream the
// client reads; it receives nothing of the refusal.
func TestAStreamRefusedBeforeItsAnswerIsAskedOfAnotherVendor(t *testing.T) {
	h := newServedModelHarness(t, withRefusals)
	call := h.send(t, "/v1/messages", messagesBody(t, true, agentUserText("REFUSESWITCH explain the check")))
	require.Equal(t, http.StatusOK, call.status)
	require.Equal(t, []string{"refuse-model", "chat-only"}, call.called)
	require.Contains(t, string(call.body), "ok from chat-only")
	require.NotContains(t, string(call.body), "refusal")
	require.Equal(t, headers.FinishReasonRefusalRetried, call.header.Get(headers.VSRFinishReason))
	require.Equal(t, "other-chat", call.header.Get(headers.VSRSelectedModel))
}

// Under switch_vendor a stream waits for its answer only until the model
// starts to think: the client reads it while the model thinks, which can take
// minutes, and not once the thinking is over.
func TestAStreamReachesItsClientWhileTheModelThinks(t *testing.T) {
	h := newServedModelHarness(t, withRefusals)
	h.backend.thought = make(chan struct{})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	plan, err := h.engine.Plan(ctx, &routing.Request{Header: routing.Header{
		{Name: ":method", Value: "POST"},
		{Name: ":path", Value: "/v1/messages"},
		{Name: ":authority", Value: "router"},
		{Name: ":scheme", Value: "http"},
		{Name: "content-type", Value: "application/json"},
		{Name: "anthropic-version", Value: "2023-06-01"},
	}, Body: []byte(messagesBody(t, true, agentUserText("THINKLONG explain the check")))})
	require.NoError(t, err)
	require.Nil(t, plan.Immediate)
	require.NotNil(t, plan.Call.Refusal, "the decision asks another vendor on a refusal")
	started := make(chan *upstream.Result, 1)
	go func() {
		result, executeErr := h.set.Execute(ctx, plan.Call, looperListener)
		if executeErr != nil {
			result = nil
		}
		started <- result
	}()
	var result *upstream.Result
	select {
	case result = <-started:
	case <-time.After(5 * time.Second):
		close(h.backend.thought)
		t.Fatal("the response waited for the model to finish thinking")
	}
	require.NotNil(t, result)
	require.NotNil(t, result.Response)
	close(h.backend.thought)
	body, err := io.ReadAll(result.Response.Body)
	require.NoError(t, err)
	_ = result.Response.Body.Close()
	plan.Finish(nil)
	require.Contains(t, string(body), "Here is the check")
}

// A stream refused after its answer started reaches the client as it was
// sent, and the session passes to the decision's candidate from another
// vendor: Claude Code's note to go on, a turn its harness wrote, and the
// instruction's tool turns are held there. The next instruction routes as
// usual.
func TestARefusalAfterTheAnswerStartedSendsTheNextTurnToAnotherVendor(t *testing.T) {
	resetCompactionContinuityForTesting()
	t.Cleanup(resetCompactionContinuityForTesting)
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	h := newServedModelHarness(t, withRefusals, withConversationHold)
	send := func(stream bool, messages []map[string]any) servedCall {
		return h.send(t, "/v1/messages", messagesBody(t, stream, messages...), routing.HeaderField{Name: headers.XClaudeCodeSessionID, Value: "refusals"})
	}

	history := []map[string]any{agentUserText("REFUSELATE write the check")}
	refused := send(true, history)
	require.Equal(t, []string{"refuse-late-model"}, refused.called)
	require.Contains(t, string(refused.body), "Here is how")
	require.Contains(t, string(refused.body), `"stop_reason":"refusal"`)
	require.Empty(t, refused.header.Get(headers.VSRFinishReason), "the stream had started before it was refused")
	require.Equal(t, terminalReasonProviderRefusal, refused.record.TerminalReason)

	history = append(history, agentAssistantText("Here is how"), agentUserText(claudeCodeRefusalNote))
	next := send(true, history)
	require.Equal(t, []string{"chat-only"}, next.called, "the next turn stayed with the vendor that refused")
	require.Equal(t, headers.TurnKindContext, next.header.Get(headers.VSRTurnKind))
	require.Equal(t, refusalSwitchReason, next.record.RouteDiagnostics.SessionReason)

	history = append(history, agentToolCall("toolu_1", "Read"), agentToolResult("toolu_1", "package cache"))
	require.Equal(t, []string{"chat-only"}, send(true, history).called, "the instruction's tool turn left the vendor it moved to")

	history = append(history, agentAssistantText("Done."), agentUserText("PLAINMSG write the release notes"))
	require.Equal(t, []string{"plain-msg"}, send(false, history).called)
}

// Claude Code's notes to go on with an answer that ended short are turns its
// harness wrote.
func TestClaudeCodesContinuationNotesAreItsOwnTurns(t *testing.T) {
	for _, note := range []string{
		claudeCodeRefusalNote,
		claudeCodeRefusalNote + ` Exception: a tool call whose result reads "Interrupted" was already running when the response was stopped; it may have partially or fully completed.`,
		"Output token limit hit. Resume directly — no apology, no recap of what you were doing. Pick up mid-thought if that is where the cut happened.",
		"Your response above was cut off mid-stream. Resume directly from where it stops — no apology, no recap.",
	} {
		messages := []map[string]any{agentUserText("Write the check."), agentAssistantText("Here is how"), agentUserText(note)}
		require.Equal(t, headers.TurnKindContext, turnKindOf(t, llmprotocol.AnthropicMessagesV1, map[string]any{"model": "vllm-sr/auto", "max_tokens": 64, "messages": messages}), note)
	}
}

// An answer is refused when it stopped content_filter, as the codecs read
// Anthropic's refusal and OpenAI's filter, or when a refusal is all it says.
func TestAnAnswerIsRefusedWhenItSaysOnlyARefusal(t *testing.T) {
	text := func(kind llmprotocol.ContentKind, words string) llmprotocol.OutputItem {
		return llmprotocol.OutputItem{Content: []llmprotocol.Content{{Kind: kind, Text: words}}}
	}
	require.True(t, responseRefused(&llmprotocol.Response{StopReason: llmprotocol.StopContentFilter}))
	require.True(t, responseRefused(&llmprotocol.Response{StopReason: llmprotocol.StopEndTurn, Output: []llmprotocol.OutputItem{text(llmprotocol.ContentRefusal, "I can't help with that.")}}))
	require.False(t, responseRefused(&llmprotocol.Response{StopReason: llmprotocol.StopEndTurn, Output: []llmprotocol.OutputItem{
		text(llmprotocol.ContentRefusal, "Not that part."), text(llmprotocol.ContentText, "Here is the rest."),
	}}))
	require.False(t, responseRefused(&llmprotocol.Response{StopReason: llmprotocol.StopEndTurn, Output: []llmprotocol.OutputItem{text(llmprotocol.ContentText, "Done.")}}))
	require.False(t, responseRefused(nil))
}

// on_refusal takes pass or switch_vendor, on a recipe or a decision, which
// replaces its recipe's.
func TestOnRefusalIsValidatedAndLayered(t *testing.T) {
	base := strings.ReplaceAll(servedModelConfig, "BACKEND", "127.0.0.1:1")
	_, err := config.ParseYAMLBytes([]byte(strings.Replace(base, "  - name: agent\n", "  - name: agent\n    on_refusal: retry\n", 1)))
	require.ErrorContains(t, err, `on_refusal must be "pass" or "switch_vendor", got "retry"`)
	cfg, err := config.ParseYAMLBytes([]byte(withRefusals(strings.Replace(base, "  - name: agent\n", "  - name: agent\n    on_refusal: switch_vendor\n", 1))))
	require.NoError(t, err)
	recipe, ok := cfg.RecipeByName("agent")
	require.True(t, ok)
	for _, decision := range recipe.Profile.Decisions {
		require.Equal(t, config.OnRefusalSwitchVendor, config.OnRefusalOf(recipe, &decision), decision.Name)
	}
	require.Equal(t, config.OnRefusalPass, config.OnRefusalOf(nil, nil))
	require.Equal(t, config.OnRefusalSwitchVendor, config.CanonicalRecipeFromRouting(*recipe).OnRefusal)
}
