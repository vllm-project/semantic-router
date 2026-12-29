package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"
	"time"

	http_ext "github.com/envoyproxy/go-control-plane/envoy/extensions/filters/http/ext_proc/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/pluginruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/principal"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

const bothRungs = "        modelRefs: [{model: small}, {model: strong}]\n"

// recordOnly has the guard read the answer as escalateConfig's does and leave
// it at that.
var recordOnly = []string{"action: escalate", "action: none", "                  to: strong\n", ""}

func escalatedStreams() float64 {
	return testutil.ToFloat64(metrics.ResponseGuardBufferedTotal.WithLabelValues(config.RoutingDecisionKey("default", "build"), "escalated"))
}

// messageText is a neutral message's text.
func messageText(message llmprotocol.Message) string { return semanticText(message.Content) }

// A final answer the guard finds left open goes on with the stronger model,
// which is asked once, with the conversation, that answer and the Router's
// note. Every client, buffered or streamed, gets the second answer alone,
// without its reasoning, and with the usage of both calls; the header, the
// cost and Replay follow.
func TestAnAnswerLeftOpenGoesOnWithAStrongerModel(t *testing.T) {
	for _, client := range extProcMatrixFormats {
		for _, backend := range extProcMatrixFormats {
			for _, stream := range []bool{false, true} {
				t.Run(fmt.Sprintf("%s_client_%s_backend_stream_%v", client, backend, stream), func(t *testing.T) {
					small := modelTurn{text: leftOpen}
					if client == backend { // A client of another format may not take signed reasoning.
						small.thought = "The rest can wait."
					}
					h := newEscalateHarness(t, backend, backend, map[string][]modelTurn{"small-1": {small}, "strong-1": {{text: allDone, thought: strongThought}}})
					streams := escalatedStreams()
					call := h.ask(t, client, stream)

					require.Equal(t, http.StatusOK, call.status, "%s", call.body)
					require.Equal(t, []string{"small-1", "strong-1"}, call.called)
					got := clientAnswer(t, client, string(call.body), stream)
					require.Equal(t, allDone, answerText(got), "%s", call.body)
					requireTokens(t, got.Usage, 300, 30)
					for _, kept := range []string{"still to do", "The rest can wait", strongThought, signatureOf(strongThought), "checked against"} {
						require.NotContains(t, string(call.body), kept)
					}

					asked := h.models.takeAsked()
					first, second := asked[0].Messages, asked[1].Messages
					require.False(t, asked[1].Stream)
					require.Len(t, second, len(first)+2)
					require.Equal(t, "Finish the migration.", messageText(second[0]))
					require.Equal(t, llmprotocol.RoleAssistant, second[1].Role)
					require.Equal(t, leftOpen, messageText(second[1]))
					require.Equal(t, llmprotocol.RoleUser, second[2].Role)
					require.Equal(t, escalationNote, messageText(second[2]))
					require.Empty(t, thoughts(asked[1]))
					require.Len(t, asked[1].Tools, 1, "the stronger model keeps the tools")

					if stream {
						require.InDelta(t, streams+1, escalatedStreams(), 1e-9)
					} else {
						require.Equal(t, "strong", call.header.Get(headers.VSRSelectedModel))
						require.Equal(t, "0.00315", call.header.Get(headers.VSRCost))
					}
					requireEscalated(t, call.record)
				})
			}
		}
	}
}

// requireEscalated checks what Replay keeps of an instruction strong answered
// in place of small: strong's name, the usage and cost of both calls, what the
// guard read of the first answer, and how the escalation went.
func requireEscalated(t *testing.T, record routerreplay.RoutingRecord) {
	t.Helper()
	require.Equal(t, "strong", record.SelectedModel)
	require.Equal(t, routerreplay.LifecycleCompleted, record.LifecycleState)
	require.Equal(t, 300, *record.PromptTokens)
	require.Equal(t, 30, *record.CompletionTokens)
	require.InDelta(t, bothCost, *record.ActualCost, 1e-12)
	require.Nil(t, record.ProviderCache)
	require.NotContains(t, record.ResponseBody, "still to do")
	went := outcomeFor(t, record.Outcomes, escalationOutcomeTarget, "strong")
	require.Equal(t, "answered", went.Verdict)
	require.Empty(t, went.Reason)
	require.Equal(t, map[string]string{
		"decision": "build", "first_model": "small",
		"first_input_tokens": "100", "first_output_tokens": "10", "first_cost": "0.00015", "first_currency": "USD",
		"second_input_tokens": "200", "second_output_tokens": "20", "second_cost": "0.003", "second_currency": "USD",
	}, went.Metadata)
	rule := outcomeFor(t, record.Outcomes, config.DecisionPluginResponseGuard, "rules[0]")
	require.Equal(t, "matched", rule.Verdict)
	require.Equal(t, config.ResponseGuardEscalate, rule.Metadata["action"])
	require.Equal(t, "small", rule.Metadata["model"])
	open := outcomeFor(t, record.Outcomes, "systemone:left_open", "")
	require.Equal(t, "detected", open.Verdict)
	require.Equal(t, "small", open.Metadata["model"])
}

// The two gateway modes answer alike.
func TestBothGatewayModesEscalate(t *testing.T) {
	for mode, engineFor := range looperAdapters {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s_stream_%v", mode, stream), func(t *testing.T) {
				h := newEscalateHarness(t, llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, map[string][]modelTurn{"small-1": {{text: leftOpen}}})
				h.engine = engineFor(h.router)
				call := h.ask(t, llmprotocol.OpenAIChatV1, stream)
				require.Equal(t, []string{"small-1", "strong-1"}, call.called)
				got := clientAnswer(t, llmprotocol.OpenAIChatV1, string(call.body), stream)
				require.Equal(t, allDone, answerText(got))
				requireTokens(t, got.Usage, 300, 30)
				requireEscalated(t, call.record)
			})
		}
	}
}

// The stronger model can go on with the work itself: its tool call reaches the
// client in place of the first answer.
func TestTheStrongerModelCanCallTools(t *testing.T) {
	for _, client := range extProcMatrixFormats {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s_stream_%v", client, stream), func(t *testing.T) {
				h := newEscalateHarness(t, client, llmprotocol.AnthropicMessagesV1, map[string][]modelTurn{
					"small-1": {{text: leftOpen}}, "strong-1": {{thought: strongThought, command: "make test"}},
				})
				call := h.ask(t, client, stream)
				got := clientAnswer(t, client, string(call.body), stream)
				made := answerToolCall(got)
				require.NotNil(t, made, "%s", call.body)
				require.Equal(t, "Bash", made.Name)
				require.Equal(t, llmprotocol.StopToolCall, got.StopReason)
				require.NotContains(t, string(call.body), strongThought)
				require.NotContains(t, string(call.body), "still to do")
			})
		}
	}
}

// An answer that does not end its turn is not read, nor one of the model the
// rule names: no decision call, no second call, and the client gets it as it
// was.
func TestOnlyAFinalAnswerOfAnotherModelIsChecked(t *testing.T) {
	for name, tc := range map[string]struct {
		turn  modelTurn
		edits []string
	}{
		"it calls a tool":              {turn: modelTurn{text: leftOpen, command: "make test"}},
		"it was cut":                   {turn: modelTurn{text: leftOpen, stop: llmprotocol.StopMaxTokens}},
		"its provider refused":         {turn: modelTurn{text: leftOpen, stop: llmprotocol.StopContentFilter}},
		"the rule names its own model": {turn: modelTurn{text: leftOpen}, edits: []string{"to: strong", "to: small"}},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s_stream_%v", name, stream), func(t *testing.T) {
				h := newEscalateHarness(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, map[string][]modelTurn{"small-1": {tc.turn}}, tc.edits...)
				call := h.ask(t, llmprotocol.OpenAIChatV1, stream)
				require.Equal(t, []string{"small-1"}, call.called)
				require.Empty(t, h.reader.takeRead())
				require.Contains(t, string(call.body), "still to do")
				require.Equal(t, "small", call.record.SelectedModel)
				require.InDelta(t, smallCost, *call.record.ActualCost, 1e-12)
			})
		}
	}
}

// A Looper answers in its own way, and none of its calls is escalated.
func TestNoAnswerOfALooperIsEscalated(t *testing.T) {
	h := newEscalateHarness(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, nil)
	for name, mark := range map[string]func(*RequestContext){
		"a request of its own": func(ctx *RequestContext) { ctx.LooperRequest = true },
		"a hop":                func(ctx *RequestContext) { ctx.Hop = &routing.Hop{} },
		"its stream":           func(ctx *RequestContext) { ctx.LooperStreamingActive = true },
	} {
		ctx := routedStream(t, h, llmprotocol.OpenAIChatV1)
		require.True(t, h.router.escalates(ctx))
		mark(ctx)
		require.False(t, h.router.escalates(ctx), name)
	}
}

// An escalate rule alone has the Router hold the stream, which the gateway
// goes on streaming to it. An answer that starts a tool call cannot end the
// turn, so it goes to the client at that part, and the rest as it comes, byte
// for byte as without a guard.
func TestAStreamThatCallsAToolIsLetGoAtTheCall(t *testing.T) {
	for _, format := range guardProtocols {
		t.Run(string(format), func(t *testing.T) {
			h, recording := newEscalateHarness(t, format, format, nil), newEscalateHarness(t, format, format, nil, recordOnly...)
			ctx, plain := routedStream(t, h, format), routedStream(t, recording, format)
			frames, contentType := modelTurn{text: "Let me run the build.", command: "make"}.reply(t, format, "small-1", true, clientStreamOptions(ctx))
			parts := bytesOfEvents(frames)
			call := slices.IndexFunc(parts, func(part []byte) bool { return strings.Contains(string(part), `"Bash"`) })

			mode := answerHeaders(t, h.router, ctx, contentType).GetModeOverride().GetResponseBodyMode()
			require.Equal(t, http_ext.ProcessingMode_STREAMED, mode)
			answerHeaders(t, recording.router, plain, contentType)
			_, replies := answerBody(t, h.router, ctx, parts)
			_, unheld := answerBody(t, recording.router, plain, parts)
			var got, want string
			for index, part := range parts {
				got += string(clientStreamBytes(replies[index], part))
				want += string(clientStreamBytes(unheld[index], part))
				if index < call {
					require.Empty(t, got, "part %d was sent while the answer could still end the turn", index)
					continue
				}
				require.Equal(t, mintedResponseID.ReplaceAllString(want, "resp_"), mintedResponseID.ReplaceAllString(got, "resp_"), "part %d", index)
			}
			require.Contains(t, got, "Let me run the build.")
			require.Empty(t, h.reader.takeRead())
			require.Empty(t, h.models.takeAsked())
		})
	}
}

// bytesOfEvents splits a stream into one part per SSE event.
func bytesOfEvents(stream []byte) [][]byte {
	var parts [][]byte
	for _, event := range strings.SplitAfter(string(stream), "\n\n") {
		if event != "" {
			parts = append(parts, []byte(event))
		}
	}
	return parts
}

// routedStream is a streaming client's request of format, routed to small and
// sent.
func routedStream(t *testing.T, h *escalateHarness, format llmprotocol.WireFormat) *RequestContext {
	t.Helper()
	ctx := &RequestContext{
		Headers: map[string]string{}, RequestID: "escalate-stream", SourceFormat: format,
		TraceContext: principal.ForRequest(t.Context(), ""), StartTime: time.Now(), ProcessingStartTime: time.Now(),
	}
	_, err := h.router.HandleRequestBody(&ext_proc.ProcessingRequest_RequestBody{
		RequestBody: &ext_proc.HttpBody{Body: []byte(instructionBody(t, format, true))},
	}, ctx)
	require.NoError(t, err)
	require.Equal(t, "small", ctx.VSRSelectedModel)
	return ctx
}

// The Router holds a stream only an escalate rule waits for in full: its
// client gets keepalives while the answer can still end the turn, and
// everything once the answer outgrows what the Router holds, or breaks off.
func TestAStreamHeldToItsEndKeepsItsClient(t *testing.T) {
	answering := func() *RequestContext {
		return &RequestContext{SourceFormat: llmprotocol.OpenAIChatV1, SemanticStreamState: &semanticResponseStreamState{sawContent: true, sawAnswer: true}}
	}
	part := func(ctx *RequestContext, hold *contentHold, frames string) string {
		return string(clientStreamBytes(hold.pass(ctx, heldStreamPart([]byte(frames)), nil, false), nil))
	}
	ctx, hold := answering(), &contentHold{toEnd: true}
	require.Empty(t, part(ctx, hold, "text "))
	hold.quiet = hold.quiet.Add(-holdKeepaliveInterval)
	require.Equal(t, string(holdKeepalive), part(ctx, hold, "text "))
	ctx.StreamingAborted = true
	require.Equal(t, "text text error ", part(ctx, hold, "error "))

	limit := responseGuardHoldLimit
	responseGuardHoldLimit = len("text ")
	t.Cleanup(func() { responseGuardHoldLimit = limit })
	ctx, hold = answering(), &contentHold{toEnd: true}
	require.Empty(t, part(ctx, hold, "text "))
	require.Equal(t, "text text ", part(ctx, hold, "text "))
	require.False(t, (&RequestContext{contentHold: hold}).guardHoldsStream(), "an answer let go is not checked")
}

// When the second call gives nothing, the first answer reaches the client byte
// for byte, as a guard that only records leaves it, and Replay says why. What
// a refused or empty answer cost is part of the request's cost, since it was
// paid for.
func TestTheFirstAnswerStandsWhenTheSecondCallGivesNothing(t *testing.T) {
	for name, tc := range map[string]struct {
		strong modelTurn
		edits  []string
		reason string
		called int
		cost   float64
	}{
		"its provider fails":    {strong: modelTurn{status: http.StatusServiceUnavailable}, reason: "upstream_error_response", called: 2, cost: smallCost},
		"it takes too long":     {strong: modelTurn{after: 5 * time.Second}, edits: []string{bothRungs, bothRungs + "        reliability: {per_try_timeout: 300ms}\n"}, reason: "upstream_timeout", called: 2, cost: smallCost},
		"it cannot be read":     {strong: modelTurn{body: "not JSON"}, reason: escalationUnreadable, called: 2, cost: smallCost},
		"its provider refuses":  {strong: modelTurn{text: "Here is", stop: llmprotocol.StopContentFilter}, reason: escalationRefused, called: 2, cost: bothCost},
		"it is a refusal":       {strong: modelTurn{refusal: "I can't help with that."}, reason: escalationRefused, called: 2, cost: bothCost},
		"it is empty":           {strong: modelTurn{text: " "}, reason: escalationEmpty, called: 2, cost: bothCost},
		"the budget is too low": {edits: []string{"  services:\n", "  services:\n    budgets: {currency: USD, run: {limit: 0.05}}\n"}, reason: "candidate_budget_exceeded", called: 1, cost: smallCost},
		"it cannot serve":       {edits: []string{"provider_model_id: strong-1\n", "provider_model_id: strong-1\n      context_window_size: 8\n"}, reason: "model_cannot_serve", called: 1, cost: smallCost},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s_stream_%v", name, stream), func(t *testing.T) {
				turns := func() map[string][]modelTurn {
					return map[string][]modelTurn{"small-1": {{text: leftOpen, thought: "The rest can wait."}}, "strong-1": {tc.strong}}
				}
				client := llmprotocol.OpenAIChatV1
				recorded := newEscalateHarness(t, client, client, turns(), recordOnly...).ask(t, client, stream)
				require.Equal(t, []string{"small-1"}, recorded.called)

				h := newEscalateHarness(t, client, client, turns(), tc.edits...)
				call := h.ask(t, client, stream)
				require.Equal(t, []string{"small-1", "strong-1"}[:tc.called], call.called)
				require.Equal(t, string(recorded.body), string(call.body))
				if !stream {
					require.Equal(t, "small", call.header.Get(headers.VSRSelectedModel))
				}
				require.Equal(t, "small", call.record.SelectedModel)
				require.Equal(t, routerreplay.LifecycleCompleted, call.record.LifecycleState)
				require.InDelta(t, tc.cost, *call.record.ActualCost, 1e-12)
				went := outcomeFor(t, call.record.Outcomes, escalationOutcomeTarget, "strong")
				require.Equal(t, "kept", went.Verdict)
				require.Equal(t, tc.reason, went.Reason)
				rule := outcomeFor(t, call.record.Outcomes, config.DecisionPluginResponseGuard, "rules[0]")
				require.Equal(t, "matched", rule.Verdict)
				require.NotContains(t, rule.Metadata, "model", "the rule read the answer that went out")
			})
		}
	}
}

// A model behind the user's own login, which this request does not carry, is a
// second call that gives nothing. The request is not refused for it.
func TestARequestWithoutTheStrongerModelsCredentialKeepsItsAnswer(t *testing.T) {
	h := newEscalateHarness(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, map[string][]modelTurn{"small-1": {{text: leftOpen}}},
		"provider: STRONGPROVIDER}]", "provider: STRONGPROVIDER, auth: {credential: delegated}}]",
		"  services:\n", "  services:\n    authz: {delegated_credential: {enabled: true}}\n")
	call := h.ask(t, llmprotocol.OpenAIChatV1, false)
	require.Equal(t, http.StatusOK, call.status, "%s", call.body)
	require.Equal(t, []string{"small-1"}, call.called)
	require.Contains(t, string(call.body), "still to do")
	require.Equal(t, delegatedCredentialCode, outcomeFor(t, call.record.Outcomes, escalationOutcomeTarget, "strong").Reason)
}

// agentLoop is an agent's session on the Messages API: it sends back what it
// got, its last tool call answered.
type agentLoop struct {
	h        *escalateHarness
	buffered bool
	messages []map[string]any
	call     string
}

func (l *agentLoop) send(t *testing.T, message map[string]any) servedCall {
	t.Helper()
	l.messages = append(l.messages, message)
	call := l.h.send(t, "/v1/messages", messagesBody(t, !l.buffered, l.messages...), routing.HeaderField{Name: headers.XClaudeCodeSessionID, Value: "escalated-loop"})
	var blocks []map[string]any
	for _, item := range clientAnswer(t, llmprotocol.AnthropicMessagesV1, string(call.body), !l.buffered).Output {
		for _, content := range item.Content {
			switch content.Kind {
			case llmprotocol.ContentReasoning:
				blocks = append(blocks, map[string]any{"type": "thinking", "thinking": content.Text, "signature": content.Signature})
			case llmprotocol.ContentToolCall:
				l.call = content.ToolCall.ID
				blocks = append(blocks, map[string]any{"type": "tool_use", "id": l.call, "name": content.ToolCall.Name, "input": json.RawMessage(content.ToolCall.Arguments)})
			default:
				blocks = append(blocks, map[string]any{"type": "text", "text": content.Text})
			}
		}
	}
	l.messages = append(l.messages, map[string]any{"role": "assistant", "content": blocks})
	return call
}

func (l *agentLoop) instruct(t *testing.T, words string) servedCall {
	t.Helper()
	return l.send(t, agentUserText(words))
}

func (l *agentLoop) ran(t *testing.T) servedCall {
	t.Helper()
	return l.send(t, agentToolResult(l.call, "ok"))
}

// thoughts are the signatures of the reasoning a request carries.
func thoughts(request llmprotocol.Request) []string {
	var signatures []string
	for _, message := range request.Messages {
		for _, content := range message.Content {
			if signature := reasoningSignature(content); signature != "" {
				signatures = append(signatures, signature)
			}
		}
	}
	return signatures
}

// An instruction is escalated once: the rest of its loop stays on the stronger
// model, and no later answer of it is checked, also when a fallback takes the
// loop back to the first model. The next instruction starts from the first
// model and is checked anew.
func TestAnInstructionIsEscalatedOnceAndTheNextStartsAnew(t *testing.T) {
	const second, third = "The rollback is there now.", "Its test is missing."
	h := newEscalateHarness(t, llmprotocol.AnthropicMessagesV1, llmprotocol.AnthropicMessagesV1, map[string][]modelTurn{
		"small-1": {{text: leftOpen}, {command: "make test"}, {text: leftOpen}},
		"strong-1": {
			{thought: strongThought, command: "make"},
			{thought: second, command: "make test"},
			{thought: third, command: "make test"},
			{status: http.StatusServiceUnavailable},
			{text: leftOpen},
			{text: allDone},
		},
	}, bothRungs, bothRungs+"        fallback: {enabled: true, max_attempts: 2}\n")
	loop := &agentLoop{h: h}
	require.Equal(t, []string{"small-1", "strong-1"}, loop.instruct(t, "Finish the migration.").called)
	require.Len(t, h.reader.takeRead(), 2, "one reading of each signal")

	for range 2 {
		held := loop.ran(t)
		require.Equal(t, []string{"strong-1"}, held.called, "the loop left the model that went on")
		require.Equal(t, headers.LadderMoveHold, held.header.Get(headers.VSRLadderMove))
	}
	h.models.takeAsked()
	fell := loop.ran(t)
	require.Equal(t, []string{"strong-1", "small-1"}, fell.called)
	require.Equal(t, []string{signatureOf(second), signatureOf(third)}, thoughts(h.models.takeAsked()[0]),
		"the stronger model gets the reasoning back that the client got")
	last := loop.ran(t)
	require.Equal(t, []string{"small-1"}, last.called, "an escalated instruction is not escalated again")
	require.Contains(t, string(last.body), "still to do")
	require.Empty(t, h.reader.takeRead())

	next := loop.instruct(t, "Now write the notes.")
	require.Equal(t, []string{"small-1", "strong-1"}, next.called, "the next instruction starts from the first model and is checked")
	require.Contains(t, string(next.body), "still to do", "the stronger model's own answer is not sent up")
	require.Equal(t, []string{"small-1", "strong-1"}, loop.instruct(t, "And the changelog.").called)
}

// A loop its decision's handoff gave to the cheaper model comes back up once,
// from its final answer, and stays up: it is not handed over again.
func TestAHandedOverLoopComesUpOnceAndStays(t *testing.T) {
	h := newEscalateHarness(t, llmprotocol.AnthropicMessagesV1, llmprotocol.AnthropicMessagesV1, map[string][]modelTurn{
		"strong-1": {{command: "echo 1 > a.txt"}, {command: "echo 2 >> a.txt && make test"}, {command: "make test"}, {command: "make test"}, {text: leftOpen}},
		"small-1":  {{text: leftOpen}},
	}, bothRungs, "        modelRefs: [{model: strong}, {model: small}]\n        handoff: {to: small, after_tool_turns: 2}\n")
	loop := &agentLoop{h: h}
	require.Equal(t, []string{"strong-1"}, loop.instruct(t, "Finish the migration.").called)
	require.Equal(t, []string{"strong-1"}, loop.ran(t).called)
	up := loop.ran(t)
	require.Equal(t, headers.LadderMoveHandoff, up.header.Get(headers.VSRLadderMove))
	require.Equal(t, []string{"small-1", "strong-1"}, up.called, "the cheaper model's final answer goes up")
	require.Len(t, h.reader.takeRead(), 2)
	for range 2 {
		require.Equal(t, []string{"strong-1"}, loop.ran(t).called, "the loop was handed over again")
	}
	require.Empty(t, h.reader.takeRead())
}

// A fallback candidate that answered in place of a failed model has the session
// before the stronger model takes it over: the loop stays with the last, and
// the next instruction starts from the model the first was routed to.
func TestAFallbacksAnswerIsEscalatedToo(t *testing.T) {
	for _, buffered := range []bool{false, true} {
		t.Run(fmt.Sprintf("buffered_%v", buffered), func(t *testing.T) {
			h := newEscalateHarness(t, llmprotocol.AnthropicMessagesV1, llmprotocol.AnthropicMessagesV1, map[string][]modelTurn{
				"down-1": {{status: http.StatusServiceUnavailable}}, "small-1": {{text: leftOpen}}, "strong-1": {{command: "make test"}, {text: allDone}},
			}, bothRungs, "        modelRefs: [{model: down}, {model: small}, {model: strong}]\n        fallback: {enabled: true, max_attempts: 3}\n")
			loop := &agentLoop{h: h, buffered: buffered}
			up := loop.instruct(t, "Finish the migration.")
			require.Equal(t, []string{"down-1", "small-1", "strong-1"}, up.called)
			require.Equal(t, "strong", up.record.SelectedModel)
			require.Equal(t, []string{"strong-1"}, loop.ran(t).called)
			require.Equal(t, "down-1", loop.instruct(t, "Now write the notes.").called[0])
		})
	}
}

// A gateway that ends a stream filtered before any answer has the Router ask
// the model again, unstreamed. That answer is checked as a streamed one is.
func TestAnAnswerAskedForAgainIsEscalatedToo(t *testing.T) {
	h := newEscalateHarness(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, map[string][]modelTurn{
		"small-1": {{stop: llmprotocol.StopContentFilter}, {text: leftOpen}},
	})
	call := h.ask(t, llmprotocol.AnthropicMessagesV1, true)
	require.Equal(t, []string{"small-1", "small-1", "strong-1"}, call.called)
	require.Equal(t, allDone, answerText(clientAnswer(t, llmprotocol.AnthropicMessagesV1, string(call.body), true)))
	require.Equal(t, 400, *call.record.PromptTokens)
	require.InDelta(t, bothCost+smallCost, *call.record.ActualCost, 1e-12)
}

// The guard's other rules read the answer that goes out: the second when there
// is one, and the first, on the readings its escalate rules made, when it
// stands. An escalate rule that cannot be decided takes the guard's on_unknown.
func TestTheGuardsOtherRulesReadTheAnswerThatGoesOut(t *testing.T) {
	const rules = "              rules:\n"
	block := []string{rules, rules + "                - {when: {type: systemone, name: rude}, action: block}\n"}
	annotate := []string{rules, rules + "                - {when: {type: systemone, name: left_open}, action: annotate}\n"}
	ask := func(t *testing.T, first, second string, fail bool, edits ...string) (servedCall, *escalateHarness) {
		h := newEscalateHarness(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, map[string][]modelTurn{
			"small-1": {{text: first}}, "strong-1": {{text: second}},
		}, edits...)
		h.reader.fail = fail
		return h.ask(t, llmprotocol.OpenAIChatV1, false), h
	}

	t.Run("a rude first answer is replaced, not blocked", func(t *testing.T) {
		call, _ := ask(t, "damn, "+leftOpen, allDone, false, block...)
		require.Equal(t, http.StatusOK, call.status)
		require.Contains(t, string(call.body), allDone)
	})
	t.Run("a rude second answer is blocked", func(t *testing.T) {
		call, _ := ask(t, leftOpen, "damn, "+allDone, false, block...)
		require.Equal(t, http.StatusBadRequest, call.status)
		require.NotContains(t, string(call.body), allDone)
		require.NotContains(t, string(call.body), "still to do")
		require.InDelta(t, bothCost, *call.record.ActualCost, 1e-12)
	})
	t.Run("a first answer that stands is read once", func(t *testing.T) {
		call, h := ask(t, leftOpen, " ", false, annotate...)
		require.Contains(t, call.header.Get(headers.VSRWarnings), headers.WarningGuard)
		require.Len(t, h.reader.takeRead(), 2, "left_open and finished, each once")
		var rules []string
		for _, outcome := range call.record.Outcomes {
			if outcome.Target == config.DecisionPluginResponseGuard {
				rules = append(rules, outcome.TargetRef+" "+outcome.Metadata["action"])
			}
		}
		require.Equal(t, []string{"rules[0] annotate", "rules[1] escalate"}, rules)
	})
	t.Run("an undecided rule asks no other model", func(t *testing.T) {
		call, _ := ask(t, leftOpen, allDone, true, "on_unknown: none", "on_unknown: annotate")
		require.Equal(t, []string{"small-1"}, call.called)
		require.Contains(t, call.header.Get(headers.VSRWarnings), headers.WarningGuard)
	})
}

// The response cache keeps the stronger model's answer for its request, and
// none the guard found in doubt: after a second call that gave nothing, the
// same request is asked again.
func TestTheResponseCacheKeepsNoAnswerInDoubt(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream_%v", stream), func(t *testing.T) {
			h := newEscalateHarness(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, map[string][]modelTurn{
				"small-1": {{text: leftOpen}}, "strong-1": {{status: http.StatusServiceUnavailable}, {text: allDone}},
			}, "        plugins:\n", "        plugins:\n          - {type: response_cache, configuration: {enabled: true, mode: exact, scope: global}}\n",
				"  services:\n", "  stores:\n    response_cache: {backend_type: memory, max_entries: 100, ttl_seconds: 3600}\n  services:\n")
			ask := func(session string) servedCall {
				return h.send(t, "/v1/chat/completions", instructionBody(t, llmprotocol.OpenAIChatV1, stream),
					routing.HeaderField{Name: "x-request-id", Value: "ask-" + session}, routing.HeaderField{Name: headers.XSessionID, Value: session})
			}
			require.Contains(t, string(ask("first").body), "still to do")
			again := ask("second")
			require.Equal(t, []string{"small-1", "strong-1"}, again.called)
			require.Contains(t, string(again.body), allDone)
			cached := ask("third")
			require.Empty(t, cached.called)
			require.Contains(t, string(cached.body), allDone)
		})
	}
}

// A conversation the Router keeps holds the answer the client got, and nothing
// of the first or of the Router's own turn.
func TestAKeptConversationHoldsTheAnswerTheClientGot(t *testing.T) {
	h := newEscalateHarness(t, llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1, map[string][]modelTurn{"small-1": {{text: leftOpen}, {text: allDone}}},
		"  services:\n", "  services:\n    response_api: {enabled: true, store_backend: memory}\n")
	first := h.send(t, "/v1/responses", `{"model":"vllm-sr/auto","input":"Finish the migration."}`)
	require.Equal(t, []string{"small-1", "strong-1"}, first.called)
	id := clientAnswer(t, llmprotocol.OpenAIResponsesV1, string(first.body), false).ID
	h.models.takeAsked()
	h.send(t, "/v1/responses", fmt.Sprintf(`{"model":"vllm-sr/auto","previous_response_id":%q,"input":"Now write the notes."}`, id))
	var said []string
	for _, message := range h.models.takeAsked()[0].Messages {
		said = append(said, messageText(message))
	}
	require.Equal(t, []string{"Finish the migration.", allDone, "Now write the notes."}, said)
}

// The client is warned once of what the translation of its request loses, for
// whichever model, and not of what that of the first answer lost.
func TestTheClientIsWarnedOfTheAnswerItGets(t *testing.T) {
	warnings := func(edits ...string) string {
		h := newEscalateHarness(t, llmprotocol.AnthropicMessagesV1, llmprotocol.AnthropicMessagesV1,
			map[string][]modelTurn{"small-1": {{text: leftOpen, stop: llmprotocol.StopSequence}}}, edits...)
		return h.ask(t, llmprotocol.OpenAIChatV1, false).header.Get(headers.VSRWarnings)
	}
	const ofTheRequest, ofTheFirstAnswer = `field="max_tokens"`, `field="matched_stop_sequence"`
	require.Contains(t, warnings(recordOnly...), ofTheFirstAnswer)
	escalated := warnings()
	require.NotContains(t, escalated, ofTheFirstAnswer)
	require.Equal(t, 1, strings.Count(escalated, ofTheRequest), escalated)
}

// With a rule that can refuse an answer the gateway buffers the stream, and
// the headers it still holds name the stronger model.
func TestABufferedStreamNamesTheStrongerModel(t *testing.T) {
	const rules = "              rules:\n"
	h := newEscalateHarness(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, map[string][]modelTurn{"small-1": {{text: leftOpen}}},
		rules, rules+"                - {when: {type: systemone, name: rude}, action: block}\n")
	streams := escalatedStreams()
	call := h.ask(t, llmprotocol.OpenAIChatV1, true)
	require.Equal(t, allDone, answerText(clientAnswer(t, llmprotocol.OpenAIChatV1, string(call.body), true)))
	require.Equal(t, "strong", call.header.Get(headers.VSRSelectedModel))
	require.InDelta(t, streams+1, escalatedStreams(), 1e-9)
}

// reportedUsage keeps what each model's rate limit was told.
type reportedUsage map[string]int

func (reportedUsage) Name() string { return "reported" }
func (reportedUsage) Check(ratelimit.Context) (*ratelimit.Decision, error) {
	return &ratelimit.Decision{Allowed: true}, nil
}

func (r reportedUsage) Report(ctx ratelimit.Context, usage ratelimit.TokenUsage) error {
	r[ctx.Model] += usage.TotalTokens
	return nil
}

// Every account of an escalated request agrees: each call is its own model's
// in the rate limits, at its own price in the budget and the session, and the
// record has their sum. A call that failed leaves nothing in any of them.
func TestEveryAccountHasBothCalls(t *testing.T) {
	const smallPrice = "      pricing: {currency: USD, prompt_per_1m: 1, completion_per_1m: 5}\n"
	const strongPrice = "      pricing: {currency: USD, prompt_per_1m: 10, completion_per_1m: 50}\n"
	both := reportedUsage{"small": 110, "strong": 220}
	for name, tc := range map[string]struct {
		strong   modelTurn
		unpriced string
		cost     float64
		header   string
		tokens   int
		reported reportedUsage
	}{
		"both answered":       {strong: modelTurn{text: allDone}, cost: bothCost, header: "0.00315", tokens: 330, reported: both},
		"the second refused":  {strong: modelTurn{text: "Here is", stop: llmprotocol.StopContentFilter}, cost: bothCost, header: "0.00315", tokens: 330, reported: both},
		"the second failed":   {strong: modelTurn{status: http.StatusBadGateway}, cost: smallCost, header: "0.00015", tokens: 110, reported: reportedUsage{"small": 110}},
		"the first unpriced":  {strong: modelTurn{text: allDone}, unpriced: smallPrice, tokens: 330, reported: both},
		"the second unpriced": {strong: modelTurn{text: allDone}, unpriced: strongPrice, tokens: 330, reported: both},
	} {
		t.Run(name, func(t *testing.T) {
			edits := []string{"  services:\n", "  services:\n    budgets: {currency: USD, run: {limit: 5}}\n"}
			if tc.unpriced != "" {
				edits = []string{tc.unpriced, ""}
			}
			h := newEscalateHarness(t, llmprotocol.AnthropicMessagesV1, llmprotocol.AnthropicMessagesV1, map[string][]modelTurn{
				"small-1": {{text: leftOpen}}, "strong-1": {tc.strong},
			}, edits...)
			reported := reportedUsage{}
			h.router.RateLimiter = ratelimit.NewRateLimitResolver(reported)
			call := h.send(t, "/v1/messages", instructionBody(t, llmprotocol.AnthropicMessagesV1, false),
				routing.HeaderField{Name: headers.XClaudeCodeSessionID, Value: t.Name()})

			require.Equal(t, tc.reported, reported)
			require.Equal(t, tc.tokens, *call.record.TotalTokens)
			require.Equal(t, tc.header, call.header.Get(headers.VSRCost))
			session, ok := sessiontelemetry.GetRouterSessionSnapshot(sessiontelemetry.RoutingSessionKey("default", t.Name()), time.Now())
			require.True(t, ok)
			require.EqualValues(t, tc.tokens, session.CumulativePromptTokens+session.CumulativeCompletionTokens)
			last, _ := sessiontelemetry.GetLastModel(sessiontelemetry.RoutingSessionKey("default", t.Name()))
			require.Equal(t, call.record.SelectedModel, last, "the session goes on from the model that answered the client")
			if tc.unpriced != "" {
				require.Nil(t, call.record.ActualCost, "no price for one call leaves none for the request")
				return
			}
			require.InDelta(t, tc.cost, *call.record.ActualCost, 1e-12)
			require.InDelta(t, tc.cost, session.CumulativeCost, 1e-12)
			spent := call.record.CostAccounting.Budget
			require.NotNil(t, spent)
			require.InDelta(t, tc.cost, *spent.Charged, 1e-9)
			require.InDelta(t, 5-tc.cost, spent.Remaining, 1e-9)
			require.Equal(t, "usage", spent.Settlement)
		})
	}
}

// The preview reads the escalate rules as for an answer that ends its turn,
// and asks no other model.
func TestThePreviewSaysAnAnswerWouldBeEscalated(t *testing.T) {
	h := newEscalateHarness(t, llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, nil)
	for answer, want := range map[string]string{leftOpen: config.ResponseGuardEscalate, allDone: config.ResponseGuardNone} {
		result, err := h.router.PreviewResponseGuard(t.Context(), pluginruntime.ResponseGuardPreviewRequest{
			Binding: pluginruntime.Binding{Recipe: "default", Decision: "build"}, Mode: pluginruntime.ModeProbe, Question: "Finish the migration.", Response: answer,
		})
		require.NoError(t, err)
		require.Equal(t, want, result.Action)
		require.Len(t, result.Rules, 1)
	}
	require.Empty(t, h.models.takeAsked())
}
