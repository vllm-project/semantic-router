package extproc

import (
	"bytes"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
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

// heldByGuard are the settings of a decision whose response_guard reads each
// streamed answer before the client gets any of it, and blocks the answer to a
// question that says WITHHOLD (withWithheldAnswers).
const heldByGuard = "        plugins: [{type: response_guard, configuration: {hold_stream: true, rules: [{when: {type: keyword, name: withhold}, action: block}]}}]\n"

// withWithheldAnswers adds the keyword heldByGuard blocks an answer for.
func withWithheldAnswers(cfg string) string {
	return strings.Replace(cfg, "        - {name: blockme, ", `        - {name: withhold, operator: OR, keywords: ["WITHHOLD"], case_sensitive: true}
        - {name: blockme, `, 1)
}

const refusalText = "I cannot help with that."

// cutShortMarker in a request has writeChatRefusalText's stream end in the
// middle of its refusal, as a lost connection does.
const cutShortMarker = "CUTSHORT"

// writeChatRefusalText answers a Chat request with a refusal in words, as
// OpenAI's API does.
func writeChatRefusalText(w http.ResponseWriter, r *http.Request, model string, request []byte) {
	refusal := fmt.Sprintf(`{"role":"assistant","content":null,"refusal":%q}`, refusalText)
	switch {
	case !bytes.Contains(request, []byte(`"stream":true`)):
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"id":"chat-1","object":"chat.completion","created":1,"model":%q,"choices":[{"index":0,"finish_reason":"stop","message":%s}],"usage":{"prompt_tokens":20,"completion_tokens":5,"total_tokens":25}}`, model, refusal)
	case bytes.Contains(request, []byte(cutShortMarker)):
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprintf(w, `data: {"id":"chat-1","object":"chat.completion.chunk","created":1,"model":%q,"choices":[{"index":0,"delta":%s,"finish_reason":null}]}`+"\n\n", model, refusal)
	default:
		writeChatStream(w, r, model, chatStreamDelta{delta: fmt.Sprintf(`{"refusal":%q}`, refusalText)})
	}
}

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

// A refused stream that a response_guard held and let through is recorded as
// one the client reads as it is sent, once: by Replay, by the metric and, as
// the response starts only then, by its header.
func TestAHeldStreamsRefusalIsRecordedOnce(t *testing.T) {
	for question, model := range map[string]string{
		"REFUSETEXTCHAT": "refuse-text-chat", "REFUSETEXTRESPONSES": "refuse-text-responses",
	} {
		t.Run(model, func(t *testing.T) {
			eachDeployment(t, func(t *testing.T, h *servedModelHarness) {
				passed, logs := metrics.ProviderRefusals.WithLabelValues(model, refusalPassed), observeRouterEvents(t)
				before := testutil.ToFloat64(passed)
				call := h.send(t, "/v1/chat/completions", streamedQuestion(question+" explain the check"))
				require.Equal(t, http.StatusOK, call.status)
				require.Contains(t, string(call.body), refusalText)
				require.Equal(t, terminalReasonProviderRefusal, call.record.TerminalReason)
				require.InDelta(t, 1, testutil.ToFloat64(passed)-before, 0)
				require.Equal(t, headers.FinishReasonRefusal, call.header.Get(headers.VSRFinishReason))
				logged := logs.FilterMessage("provider_refusal").All()
				require.Len(t, logged, 1)
				require.Equal(t, false, logged[0].ContextMap()["after_content"], "the client had none of the answer")
			}, withRefusalText(heldByGuard), withWithheldAnswers)
		})
	}
}

// Under switch_vendor, a refused stream that a response_guard let through sends
// the instruction's next turn to another vendor: one that refused in words or
// stopped content_filter, the routed model's or a fallback candidate's.
func TestAHeldStreamsRefusalHandsTheNextTurnOn(t *testing.T) {
	settings := switchVendor + heldByGuard
	words, filter := withRefusalText(settings), withRefusedFallback("{model: refuse-late-msg}, {model: other-chat}", settings)
	chain := withRefusedFallback("{model: fail-msg}, {model: refuse-late-msg}, {model: other-chat}", settings)
	for _, test := range []struct {
		name, path, question string
		config               func(string) string
		envoy                bool
		called               []string
	}{
		{"in words", "/v1/chat/completions", "REFUSETEXTCHAT", words, false, []string{"refuse-text-chat-model"}},
		{"in words, behind Envoy", "/v1/chat/completions", "REFUSETEXTCHAT", words, true, []string{"refuse-text-chat-model"}},
		{"content_filter", "/v1/messages", "REFUSEDFALLBACK", filter, false, []string{"refuse-late-model"}},
		{"content_filter, behind Envoy", "/v1/messages", "REFUSEDFALLBACK", filter, true, []string{"refuse-late-model"}},
		{"a fallback candidate's", "/v1/messages", "REFUSEDFALLBACK", chain, false, []string{"fail-model", "refuse-late-model"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			resetCompactionContinuityForTesting()
			t.Cleanup(resetCompactionContinuityForTesting)
			resetHeldFailoversForTesting()
			t.Cleanup(resetHeldFailoversForTesting)
			h, session := newServedModelHarness(t, test.config, withWithheldAnswers, withConversationHold), newSession()
			if test.envoy {
				behindEnvoy(h)
			}
			history := []map[string]any{agentUserText(test.question + " write the check")}
			refused := h.send(t, test.path, messagesBody(t, true, history...), session)
			require.Equal(t, test.called, refused.called)
			require.Equal(t, terminalReasonProviderRefusal, refused.record.TerminalReason)

			history = append(history, agentAssistantText("Here is how"), agentUserText(claudeCodeRefusalNote))
			next := h.send(t, test.path, messagesBody(t, true, history...), session)
			require.Equal(t, []string{"chat-only"}, next.called, "the next turn stayed with the vendor that refused")
			require.Equal(t, refusalSwitchReason, next.record.RouteDiagnostics.SessionReason)
		})
	}
}

// The client of a refused stream that its response_guard blocks gets the
// guard's answer, not the refusal: nothing names a refusal, and the session
// stays with the vendor.
func TestARefusalTheGuardBlocksIsNotRecorded(t *testing.T) {
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	eachDeployment(t, func(t *testing.T, h *servedModelHarness) {
		session := newSession()
		history := []map[string]any{agentUserText("REFUSETEXTCHAT WITHHOLD write the check")}
		blocked := h.send(t, "/v1/chat/completions", messagesBody(t, true, history...), session)
		require.NotContains(t, string(blocked.body), refusalText)
		require.Empty(t, blocked.header.Get(headers.VSRFinishReason))
		require.Equal(t, replayTerminalRejected, blocked.record.TerminalReason)

		history = append(history, agentAssistantText("Response blocked"), agentUserText(claudeCodeRefusalNote))
		next := h.send(t, "/v1/chat/completions", messagesBody(t, true, history...), session)
		require.Equal(t, []string{"refuse-text-chat-model"}, next.called)
	}, withRefusalText(switchVendor+heldByGuard), withWithheldAnswers, withConversationHold)
}

// A stream that breaks off in a refusal may have had more to say: Replay names
// no refusal, and the session stays with the vendor.
func TestAStreamCutShortInItsRefusalIsNoRefusal(t *testing.T) {
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	h := newServedModelHarness(t, withRefusalText(switchVendor), withConversationHold)
	body := messagesBody(t, true, agentUserText("REFUSETEXTCHAT write the check "+cutShortMarker))
	for range 2 {
		call := h.send(t, "/v1/chat/completions", body, routing.HeaderField{Name: headers.XClaudeCodeSessionID, Value: "cut-short"})
		require.Contains(t, string(call.body), refusalText)
		require.NotEqual(t, terminalReasonProviderRefusal, call.record.TerminalReason)
		require.Equal(t, []string{"refuse-text-chat-model"}, call.called, "the session left a vendor that did not refuse")
	}
}

// A streamed answer is refused as a buffered one is (responseRefused): it
// stopped content_filter, or it ended and a refusal is all it says beside its
// reasoning.
func TestAStreamIsRefusedWhenItSaysOnlyARefusal(t *testing.T) {
	refusal := &semanticStreamItem{refusal: refusalText}
	said := func(text string) *semanticStreamItem {
		item := &semanticStreamItem{}
		item.appendText(0, text, nil)
		return item
	}
	failed := llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "", "overloaded", nil)
	for _, test := range []struct {
		name   string
		stop   llmprotocol.StopReason
		items  []*semanticStreamItem
		cut    bool
		failed *llmprotocol.ProtocolError
		want   bool
	}{
		{name: "content_filter", stop: llmprotocol.StopContentFilter, want: true},
		{name: "content_filter, then cut short", stop: llmprotocol.StopContentFilter, cut: true, want: true},
		{name: "a refusal", stop: llmprotocol.StopEndTurn, items: []*semanticStreamItem{refusal}, want: true},
		{name: "a refusal cut short", items: []*semanticStreamItem{refusal}, cut: true},
		{name: "a refusal, then a failure", items: []*semanticStreamItem{refusal}, failed: failed},
		{name: "a refusal after reasoning", stop: llmprotocol.StopEndTurn, items: []*semanticStreamItem{{reasoning: "Hm."}, refusal}, want: true},
		{name: "a refusal beside text", stop: llmprotocol.StopEndTurn, items: []*semanticStreamItem{refusal, said("Here is the rest.")}},
		{name: "a refusal beside a tool call", stop: llmprotocol.StopToolCall, items: []*semanticStreamItem{refusal, {toolCall: &llmprotocol.ToolCall{ID: "call_1"}}}},
		{name: "text", stop: llmprotocol.StopEndTurn, items: []*semanticStreamItem{said("Done.")}},
		{name: "nothing", stop: llmprotocol.StopEndTurn},
	} {
		t.Run(test.name, func(t *testing.T) {
			state := &semanticResponseStreamState{stop: test.stop, terminal: !test.cut, failed: test.failed, items: map[int]*semanticStreamItem{}}
			for index, item := range test.items {
				*state.item(index) = *item
			}
			require.Equal(t, test.want, state.refused())
		})
	}
}
