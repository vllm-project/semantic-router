package extproc

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// withRefusalText adds two models whose streams refuse in words and then end
// as any answer does, a Chat model with delta.refusal and finish_reason stop
// and a Responses model with response.refusal.delta and response.completed,
// and a decision for each, with settings such as its on_refusal.
func withRefusalText(settings string) func(string) string {
	return func(cfg string) string {
		cfg = withRefusals(cfg)
		backend := servedBackendRef.FindStringSubmatch(cfg)[1]
		cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(`    - name: refuse-text-chat
      provider_model_id: refuse-text-chat-model
      api_format: openai
      publisher: Google
      backend_refs: [{name: fake-refuse-text-chat, endpoint: BACKEND, protocol: http, provider: vllm}]
    - name: refuse-text-responses
      provider_model_id: refuse-text-responses-model
      api_format: responses
      publisher: Google
      backend_refs: [{name: fake-refuse-text-responses, endpoint: BACKEND, protocol: http, provider: vllm}]
`, "BACKEND", backend)+"entrypoints:\n", 1)
		var signals, decisions strings.Builder
		for name, word := range map[string]string{"refuse-text-chat": "REFUSETEXTCHAT", "refuse-text-responses": "REFUSETEXTRESPONSES"} {
			fmt.Fprintf(&signals, "        - {name: %s, operator: OR, keywords: [%q], case_sensitive: true}\n", name, word)
			fmt.Fprintf(&decisions, `      - name: %s
        priority: 230
        rules: {operator: AND, conditions: [{type: keyword, name: %s}]}
        modelRefs: [{model: %s}, {model: other-chat}]
%s`, name, name, name, settings)
		}
		return strings.NewReplacer(
			"        - {name: refuselate, ", signals.String()+"        - {name: refuselate, ",
			"      - name: block\n", decisions.String()+"      - name: block\n",
		).Replace(cfg)
	}
}

const refusalText = "I cannot help with that."

// writeResponsesRefusalText streams a Responses answer that is a refusal in
// words, as OpenAI's API does.
func writeResponsesRefusalText(w http.ResponseWriter, model string) {
	w.Header().Set("Content-Type", "text/event-stream")
	part := fmt.Sprintf(`{"type":"refusal","refusal":%q}`, refusalText)
	message := func(status, content string) string {
		return fmt.Sprintf(`{"type":"message","id":"msg_1","role":"assistant","status":%q,"content":[%s]}`, status, content)
	}
	response := func(status, output, usage string) string {
		return fmt.Sprintf(`"response":{"id":"resp_1","object":"response","created_at":1,"model":%q,"status":%q,"output":[%s]%s}`, model, status, output, usage)
	}
	place := `"output_index":0,"item_id":"msg_1","content_index":0,`
	for sequence, event := range [][2]string{
		{"response.created", response("in_progress", "", "")},
		{"response.output_item.added", `"output_index":0,"item":` + message("in_progress", "")},
		{"response.content_part.added", place + `"part":{"type":"refusal","refusal":""}`},
		{"response.refusal.delta", place + fmt.Sprintf(`"delta":%q`, refusalText)},
		{"response.refusal.done", place + fmt.Sprintf(`"refusal":%q`, refusalText)},
		{"response.content_part.done", place + `"part":` + part},
		{"response.output_item.done", `"output_index":0,"item":` + message("completed", part)},
		{"response.completed", response("completed", message("completed", part), `,"usage":{"input_tokens":10,"input_tokens_details":{"cached_tokens":0},"output_tokens":5,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":15}`)},
	} {
		_, _ = fmt.Fprintf(w, "event: %s\ndata: {\"type\":%q,\"sequence_number\":%d,%s}\n\n", event[0], event[0], sequence, event[1])
	}
}

// A stream whose only answer is a refusal in words is a provider's refusal
// however it ends, as a buffered one is: Replay names it.
func TestAStreamThatOnlyRefusesIsAProvidersRefusal(t *testing.T) {
	h := newServedModelHarness(t, withRefusalText(""))
	for question, model := range map[string]string{
		"REFUSETEXTCHAT": "refuse-text-chat-model", "REFUSETEXTRESPONSES": "refuse-text-responses-model",
	} {
		t.Run(model, func(t *testing.T) {
			call := h.send(t, "/v1/chat/completions", streamedQuestion(question+" explain the check"))
			require.Equal(t, http.StatusOK, call.status)
			require.Equal(t, []string{model}, call.called)
			require.Contains(t, string(call.body), refusalText)
			require.Equal(t, terminalReasonProviderRefusal, call.record.TerminalReason)
		})
	}
}

// Under switch_vendor, a stream that refused in words sends the instruction's
// next turn to another vendor, as one that stopped content_filter does.
func TestAStreamThatOnlyRefusesHandsTheNextTurnOn(t *testing.T) {
	resetCompactionContinuityForTesting()
	t.Cleanup(resetCompactionContinuityForTesting)
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	h := newServedModelHarness(t, withRefusalText(switchVendor), withConversationHold)
	send := func(messages []map[string]any) servedCall {
		return h.send(t, "/v1/chat/completions", messagesBody(t, true, messages...), routing.HeaderField{Name: headers.XClaudeCodeSessionID, Value: "refusal-text"})
	}

	history := []map[string]any{agentUserText("REFUSETEXTCHAT write the check")}
	refused := send(history)
	require.Equal(t, []string{"refuse-text-chat-model"}, refused.called)
	require.Equal(t, terminalReasonProviderRefusal, refused.record.TerminalReason)

	history = append(history, agentAssistantText(refusalText), agentUserText(claudeCodeRefusalNote))
	next := send(history)
	require.Equal(t, []string{"chat-only"}, next.called, "the next turn stayed with the vendor that refused")
	require.Equal(t, refusalSwitchReason, next.record.RouteDiagnostics.SessionReason)
}

// A streamed answer is refused as a buffered one is (responseRefused): it
// stopped content_filter, or a refusal is all it says beside its reasoning.
func TestAStreamIsRefusedWhenItSaysOnlyARefusal(t *testing.T) {
	refusal := &semanticStreamItem{refusal: refusalText}
	said := func(text string) *semanticStreamItem {
		item := &semanticStreamItem{}
		item.appendText(0, text, nil)
		return item
	}
	for _, test := range []struct {
		name  string
		stop  llmprotocol.StopReason
		items []*semanticStreamItem
		want  bool
	}{
		{"content_filter", llmprotocol.StopContentFilter, nil, true},
		{"a refusal", llmprotocol.StopEndTurn, []*semanticStreamItem{refusal}, true},
		{"a refusal after reasoning", llmprotocol.StopEndTurn, []*semanticStreamItem{{reasoning: "Hm."}, refusal}, true},
		{"a refusal beside text", llmprotocol.StopEndTurn, []*semanticStreamItem{refusal, said("Here is the rest.")}, false},
		{"a refusal beside a tool call", llmprotocol.StopToolCall, []*semanticStreamItem{refusal, {toolCall: &llmprotocol.ToolCall{ID: "call_1"}}}, false},
		{"text", llmprotocol.StopEndTurn, []*semanticStreamItem{said("Done.")}, false},
		{"nothing", llmprotocol.StopEndTurn, nil, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			state := &semanticResponseStreamState{stop: test.stop, items: map[int]*semanticStreamItem{}}
			for index, item := range test.items {
				*state.item(index) = *item
			}
			require.Equal(t, test.want, state.refused())
		})
	}
}
