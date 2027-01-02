package extproc

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// A GPT whose thought has no summary shows a Messages or a Chat client nothing of it,
// and the encrypted part has no place in the client's API. The client gets no empty
// block for it, and the Router keeps the rest of the reply: its usage, and the loop
// of its call.
func TestAReplyIsKeptWhoseReasoningShowsNothing(t *testing.T) {
	for _, harness := range []matrixHarness{matrixHarnesses[0], matrixHarnesses[2]} {
		for _, stream := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s, streamed %t", harness.name, stream), func(t *testing.T) {
				core, logs := observer.New(zapcore.WarnLevel)
				t.Cleanup(zap.ReplaceGlobals(zap.New(core)))
				providers, server := matrixProviders(t)
				resetReasoningSigners(t)
				resetToolCallIDsForTesting()
				resetLoopCallsForTesting()
				h := newServedModelHarness(t, func(string) string {
					return strings.ReplaceAll(matrixDocument(strings.TrimPrefix(server.URL, "http://")), ", sealed_reasoning: [messages, chat]", "")
				})
				cell := newMatrixCell(t, matrixPlace{harness: harness, backend: matrixBackends[1], from: matrixBackends[1], stream: stream}, 1, loadHarnessRecordings(t), providers)
				cell.session.Quiet()
				s := &boundSession{matrixCell: cell, h: h}
				if harness.name == "Claude Code" {
					s.change(t, "thinking", `,"display":"updates"`, "")
				}
				s.instruct()
				call, requests, _ := s.send(t, 1)
				require.Equal(t, http.StatusOK, call.status, string(call.body))
				require.NotContains(t, string(call.body), `"type":"thinking"`)
				require.Zero(t, logs.FilterMessage("neutral_stream_reconstruction_skipped").Len())
				record, found := h.router.findRouterReplayRecord(call.header.Get("x-vsr-replay-id"))
				require.True(t, found)
				require.NotNil(t, record.CompletionTokens, "the usage of the reply")
				require.Equal(t, requests[0].Usage.Output, *record.CompletionTokens)
				require.NotEmpty(t, routerLoopCalls.entries, "the loop of its call")
			})
		}
	}
}

// A Chat backend's item starts without saying that it is reasoning. When all of it is
// kept from a Messages client, a held stream reaches the client all the same, and
// Replay has its tokens. In both gateways.
func TestAChatReplyIsKeptWhoseReasoningIsOmitted(t *testing.T) {
	call := chatChunk(`{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{}"}}]}`, `"tool_calls"`) +
		`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","model":"qwen36","choices":[],"usage":{"prompt_tokens":142,"completion_tokens":114,"total_tokens":256}}` + "\n\ndata: [DONE]\n\n"
	ollama := strings.Join(ollamaStreamFrames(t, "ollama-0.40.17-chat-tool-call-stream.sse"), "")
	const omitted = `"thinking":{"type":"adaptive","display":"omitted"},`
	for _, tc := range []struct{ name, thinking, stream string }{
		{"Ollama, summarized", `"thinking":{"type":"adaptive","display":"summarized"},`, ollama},
		{"Ollama, omitted", omitted, ollama},
		{"a blank line behind the reasoning", omitted, chatChunk(`{"reasoning":"Look it up."}`, "null") + chatChunk(`{"content":"\n\n"}`, "null") + call},
		{"encrypted blocks", "", chatChunk(`{"reasoning_details":[{"type":"reasoning.encrypted","data":"abc","format":"openai-responses-v1","id":"rs_1","index":0}]}`, "null") + call},
	} {
		for mode, engineFor := range looperAdapters {
			for _, held := range []bool{true, false} {
				t.Run(fmt.Sprintf("%s, %s, held %t", tc.name, mode, held), func(t *testing.T) {
					request := weatherRequest(llmprotocol.AnthropicMessagesV1, held)
					request.Body = []byte(strings.Replace(string(request.Body), `"messages":`,
						tc.thinking+`"tools":[{"name":"get_weather","input_schema":{"type":"object"}}],"messages":`, 1))
					requireReplyKept(t, guardCacheConfig, engineFor, request, tc.stream, held)
				})
			}
		}
	}
}

// A Responses backend can put a message without a word beside its call. Streamed, that
// reply is kept too, as it is unstreamed. In both gateways.
func TestAReplyIsKeptWithAnEmptyMessageBesideItsCall(t *testing.T) {
	document := strings.Replace(guardCacheConfig, "api_format: openai\n", "api_format: responses\n", 1)
	var stream strings.Builder
	for sequence, event := range []string{
		`{"type":"response.created","response":{"id":"resp_1","object":"response","created_at":1,"model":"qwen36","status":"in_progress","output":[]}}`,
		`{"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg_1","status":"in_progress","role":"assistant","content":[]}}`,
		`{"type":"response.content_part.added","item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}`,
		`{"type":"response.output_text.done","item_id":"msg_1","output_index":0,"content_index":0,"text":""}`,
		`{"type":"response.content_part.done","item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}`,
		`{"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_1","status":"completed","role":"assistant","content":[{"type":"output_text","text":"","annotations":[]}]}}`,
		`{"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"get_weather","arguments":"","status":"in_progress"}}`,
		`{"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":1,"delta":"{}"}`,
		`{"type":"response.function_call_arguments.done","item_id":"fc_1","output_index":1,"arguments":"{}"}`,
		`{"type":"response.output_item.done","output_index":1,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"get_weather","arguments":"{}","status":"completed"}}`,
		`{"type":"response.completed","response":{"id":"resp_1","object":"response","created_at":1,"model":"qwen36","status":"completed","output":[],"usage":{"input_tokens":142,"output_tokens":114,"total_tokens":256}}}`,
	} {
		fmt.Fprintf(&stream, "data: {\"sequence_number\":%d,%s\n\n", sequence, event[1:])
	}
	for mode, engineFor := range looperAdapters {
		for _, held := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s, held %t", mode, held), func(t *testing.T) {
				requireReplyKept(t, document, engineFor, weatherRequest(llmprotocol.OpenAIChatV1, held), stream.String(), held)
			})
		}
	}
}

// weatherRequest is a streamed request. The guard of guardCacheConfig holds its answer
// when held is set.
func weatherRequest(format llmprotocol.WireFormat, held bool) *routing.Request {
	prompt := "What is the weather in Paris?"
	if held {
		prompt = "__guarded__ " + prompt
	}
	return guardCacheRequest(format, prompt, true)()
}

// requireReplyKept answers the request with the backend's stream of a call and 142 and
// 114 tokens. The client must get the call, and Replay the tokens.
func requireReplyKept(t *testing.T, document string, engineFor func(*OpenAIRouter) routing.Engine, request *routing.Request, stream string, held bool) {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(document))
	require.NoError(t, err)
	router := newParityRouter(t, cfg)
	engine := engineFor(router)
	plan, err := engine.Plan(t.Context(), request)
	require.NoError(t, err)
	require.Nil(t, plan.Immediate)
	out, err := engine.Respond(t.Context(), plan, &routing.UpstreamResponse{
		Status: http.StatusOK, Header: routing.Header{{Name: "content-type", Value: "text/event-stream"}}, Body: strings.NewReader(stream),
	})
	require.NoError(t, err)
	require.Equal(t, held, out.Stream == nil)
	client := drainResponse(t, out)
	plan.Finish(nil)

	require.Contains(t, client, `"name":"get_weather"`)
	require.NotContains(t, client, "event: error")
	records := router.ReplayRecorder.ListAllRecords()
	require.Len(t, records, 1)
	require.NotNil(t, records[0].PromptTokens, "the usage of the reply")
	require.Equal(t, 142, *records[0].PromptTokens)
	require.Equal(t, 114, *records[0].CompletionTokens)
}

// The loop of such a reply's call goes on as well: when the client puts a summary in
// place of its older turns, the tool's result still goes to the model that called the
// tool. In both gateways.
func TestALoopGoesOnWhoseReasoningIsOmitted(t *testing.T) {
	const call = `{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"read","arguments":"{}"}}]}`
	for _, thinking := range []string{`{"type":"disabled"}`, `{"type":"adaptive","display":"omitted"}`} {
		for mode, engineFor := range looperAdapters {
			t.Run(thinking+", "+mode, func(t *testing.T) {
				resetLoopCallsForTesting()
				t.Cleanup(resetLoopCallsForTesting)
				agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("chat-a"), func(document string) string {
					return strings.ReplaceAll(document, "api_format: openai\n", "api_format: openai\n      reasoning_efforts: [low, high]\n")
				})
				agent.h.engine, agent.stream = engineFor(agent.h.router), true
				agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, body map[string]any) bool {
					writeChatStream(w, r, body["model"].(string), chatStreamDelta{delta: `{"reasoning":"Read it first."}`}, chatStreamDelta{delta: call})
					return true
				}
				send := func() servedCall {
					path, body := agent.request(t)
					return agent.h.send(t, path, strings.Replace(body, `"messages":`, `"thinking":`+thinking+`,"messages":`, 1), agent.headers()...)
				}
				agent.history = []any{map[string]any{"role": "user", "content": "WORK through the files"}}
				first := send()
				require.Equal(t, []string{"chat-a"}, first.called)
				require.NotContains(t, string(first.body), "Read it first.")

				agent.keep(t, agent.unstreamed(t, first.body))
				agent.answer("package a")
				agent.shorten(loopSummary)
				next := send()
				requireHeld(t, next, "chat-a")
				require.Equal(t, conversationKey(first), conversationKey(next))
			})
		}
	}
}

// Only an item that ends as reasoning or text is left out when it is empty, and only
// beside another one.
func TestAnEmptyItemIsLeftOutOnlyBesideAnother(t *testing.T) {
	call := &llmprotocol.ToolCall{ID: "call_1", Name: "get_weather", Arguments: "{}"}
	for _, tc := range []struct {
		kind         llmprotocol.ContentKind
		called, kept bool
	}{
		{llmprotocol.ContentReasoning, true, true},
		{llmprotocol.ContentText, true, true},
		{llmprotocol.ContentServerTool, true, false},
		{"", true, false},
		{llmprotocol.ContentReasoning, false, false},
	} {
		t.Run(fmt.Sprintf("kind %q, call %t", tc.kind, tc.called), func(t *testing.T) {
			empty := llmprotocol.Event{Type: llmprotocol.EventOutputItemCompleted}
			if tc.kind != "" {
				empty.Content = &llmprotocol.Content{Kind: tc.kind}
			}
			events := []llmprotocol.Event{{Type: llmprotocol.EventOutputItemStarted, Role: llmprotocol.RoleAssistant}, empty}
			if tc.called {
				events = append(events,
					llmprotocol.Event{Type: llmprotocol.EventOutputItemStarted, ItemIndex: 1, Role: llmprotocol.RoleAssistant, ToolCall: call},
					llmprotocol.Event{Type: llmprotocol.EventOutputItemCompleted, ItemIndex: 1, ToolCall: call})
			}
			state := &semanticResponseStreamState{items: make(map[int]*semanticStreamItem)}
			state.observe(append(events, llmprotocol.Event{Type: llmprotocol.EventResponseCompleted}))

			response, err := state.response()
			if !tc.kept {
				require.ErrorContains(t, err, "output item is empty")
				return
			}
			require.NoError(t, err)
			require.Len(t, response.Output, 1)
			require.Equal(t, call, response.Output[0].Content[0].ToolCall)
		})
	}
}
