package extproc

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/gateway"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// serve puts the harness behind the standalone gateway, for a client that
// reaches it over a connection of its own.
func (h *servedModelHarness) serve(t *testing.T) string {
	t.Helper()
	handler, err := gateway.NewHandler(gateway.Options{Serving: gateway.Static(gateway.Serving{Engine: h.engine, Upstream: h.set}), Listener: looperListener})
	require.NoError(t, err)
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)
	return server.URL
}

// models are the models the backend was asked for since the last look.
func (b *servedModelBackend) models() []string {
	var models []string
	for _, call := range b.takeCalls() {
		models = append(models, call["model"].(string))
	}
	return models
}

// clientRead is what a client read of one answer, and its Replay record once
// the request has ended.
type clientRead struct {
	status int
	body   string
	err    error
	record routerreplay.RoutingRecord
}

// over sends the agent's history to the gateway at url and reads the answer
// until it ends, or until read says that it has seen enough and leaves.
func (agent *loopAgent) over(t *testing.T, url string, enough func(string) bool) clientRead {
	t.Helper()
	path, body := agent.request(t)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	request, err := http.NewRequestWithContext(ctx, http.MethodPost, url+path, strings.NewReader(body))
	require.NoError(t, err)
	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Anthropic-Version", "2023-06-01")
	for _, field := range agent.headers() {
		request.Header.Set(field.Name, field.Value)
	}
	response, err := http.DefaultClient.Do(request)
	require.NoError(t, err)
	defer func() { _ = response.Body.Close() }()
	read := clientRead{status: response.StatusCode}
	for buf := make([]byte, 4<<10); read.err == nil; {
		var n int
		n, read.err = response.Body.Read(buf)
		read.body += string(buf[:n])
		if enough != nil && enough(read.body) {
			cancel()
			break
		}
	}
	if errors.Is(read.err, io.EOF) {
		read.err = nil
	}
	id := response.Header.Get("x-vsr-replay-id")
	require.Eventually(t, func() bool {
		read.record, _ = agent.h.router.findRouterReplayRecord(id)
		return read.record.LifecycleState != "" && read.record.LifecycleState != routerreplay.LifecycleInProgress
	}, 5*time.Second, 5*time.Millisecond, "the record of %s never ended", id)
	return read
}

// halfAnAnswer streams the start of a model's answer, some text or a tool
// call in the middle of its arguments.
func halfAnAnswer(w http.ResponseWriter, r *http.Request, model string, call bool) {
	w.Header().Set("Content-Type", "text/event-stream")
	send := func(events ...map[string]any) {
		for _, event := range events {
			data, _ := json.Marshal(event)
			if kind, ok := event["type"].(string); ok {
				_, _ = fmt.Fprintf(w, "event: %s\n", kind)
			}
			_, _ = fmt.Fprintf(w, "data: %s\n\n", data)
		}
		w.(http.Flusher).Flush()
	}
	switch {
	case strings.HasSuffix(r.URL.Path, "/messages"):
		send(map[string]any{"type": "message_start", "message": map[string]any{
			"id": "msg_1", "type": "message", "role": "assistant", "model": model, "content": []any{}, "stop_reason": nil, "stop_sequence": nil,
			"usage": map[string]any{"input_tokens": 200, "output_tokens": 1},
		}})
		if call {
			send(map[string]any{"type": "content_block_start", "index": 0, "content_block": map[string]any{"type": "tool_use", "id": "toolu_1", "name": "read", "input": map[string]any{}}},
				map[string]any{"type": "content_block_delta", "index": 0, "delta": map[string]any{"type": "input_json_delta", "partial_json": `{"path":"half`}})
			return
		}
		send(map[string]any{"type": "content_block_start", "index": 0, "content_block": map[string]any{"type": "text", "text": ""}},
			map[string]any{"type": "content_block_delta", "index": 0, "delta": map[string]any{"type": "text_delta", "text": "half an answer"}})
	case strings.HasSuffix(r.URL.Path, "/responses"):
		send(map[string]any{"type": "response.created", "sequence_number": 0, "response": map[string]any{"id": "resp_1", "object": "response", "created_at": 1, "model": model, "status": "in_progress", "output": []any{}}})
		if call {
			send(map[string]any{"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": map[string]any{
				"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read", "arguments": "", "status": "in_progress",
			}}, map[string]any{"type": "response.function_call_arguments.delta", "sequence_number": 2, "output_index": 0, "item_id": "fc_1", "delta": `{"path":"half`})
			return
		}
		send(map[string]any{"type": "response.output_item.added", "sequence_number": 1, "output_index": 0, "item": map[string]any{
			"type": "message", "id": "msg_1", "role": "assistant", "status": "in_progress", "content": []any{},
		}}, map[string]any{"type": "response.content_part.added", "sequence_number": 2, "output_index": 0, "item_id": "msg_1", "content_index": 0, "part": map[string]any{"type": "output_text", "text": "", "annotations": []any{}}},
			map[string]any{"type": "response.output_text.delta", "sequence_number": 3, "output_index": 0, "item_id": "msg_1", "content_index": 0, "delta": "half an answer"})
	default:
		chunk := func(delta map[string]any) map[string]any {
			return map[string]any{"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": model, "choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": nil}}}
		}
		send(chunk(map[string]any{"role": "assistant", "content": ""}))
		if call {
			send(chunk(map[string]any{"tool_calls": []any{map[string]any{"index": 0, "id": "call_1", "type": "function", "function": map[string]any{"name": "read", "arguments": `{"path":"half`}}}}))
			return
		}
		send(chunk(map[string]any{"content": "half an answer"}))
	}
}

func insideAnEvent(w http.ResponseWriter) {
	_, _ = w.Write([]byte(`data: {"type":"content_blo`))
	w.(http.Flusher).Flush()
}

// breaks are the ways a model's server fails in the middle of an answer, why the
// Replay record of a stream then fails, and what its client is told where the
// Router says it in its own words.
var breaks = map[string]struct {
	off    func(http.ResponseWriter, *http.Request)
	reason string
	status int // a buffered answer's
	says   string
}{
	"the connection closes": {
		func(http.ResponseWriter, *http.Request) { panic(http.ErrAbortHandler) },
		"upstream_stream_incomplete", http.StatusBadGateway, "The selected model broke off its answer. You can retry your request.",
	},
	"the connection closes inside an event": {
		func(w http.ResponseWriter, _ *http.Request) { insideAnEvent(w); panic(http.ErrAbortHandler) },
		"upstream_stream_incomplete", http.StatusBadGateway, "You can retry your request.",
	},
	"the body ends": {
		func(http.ResponseWriter, *http.Request) {},
		"upstream_stream_incomplete", http.StatusBadGateway, "You can retry your request.",
	},
	"the body ends inside an event": {
		func(w http.ResponseWriter, _ *http.Request) { insideAnEvent(w) },
		"upstream_stream_incomplete", http.StatusBadGateway, "You can retry your request.",
	},
	"the stream goes silent": {
		func(_ http.ResponseWriter, r *http.Request) {
			select {
			case <-r.Context().Done():
			case <-time.After(10 * time.Second):
			}
		},
		"upstream_timeout", http.StatusGatewayTimeout, "The selected model stopped answering. You can retry your request.",
	},
}

// silentAfter has model's server count as silent after d without a byte.
func silentAfter(t *testing.T, model string, d time.Duration) func(string) string {
	t.Helper()
	return replacing(t, "    - name: "+model+"\n", "    - name: "+model+"\n      reliability: {idle_timeout: "+d.String()+"}\n")
}

// A model's server breaks off in the middle of a streamed answer, in its text or
// in the arguments of a tool call, by closing the connection, by ending the body
// or by sending nothing more. Whichever API the client and the model speak, the
// client reads an error event of its own protocol and nothing that would pass
// for the end of an answer, and Replay blames the model, not the client.
func TestAnAnswerThatBreaksOffDoesNotPassForAWholeOne(t *testing.T) {
	errorEvent := map[llmprotocol.WireFormat]string{
		llmprotocol.AnthropicMessagesV1: "event: error\ndata: {\"type\":\"error\",\"error\":{",
		llmprotocol.OpenAIResponsesV1:   "event: error\ndata: {\"type\":\"error\",\"code\":\"",
		llmprotocol.OpenAIChatV1:        "data: {\"error\":{",
	}
	for client, event := range errorEvent {
		for _, model := range []string{"claude-a", "gpt-a", "chat-a"} {
			for how, broken := range breaks {
				for _, call := range []bool{false, true} {
					t.Run(fmt.Sprintf("%s from %s/%s/call %v", client, model, how, call), func(t *testing.T) {
						agent := newLoopAgent(t, client, withLoopModels(model), silentAfter(t, model, 200*time.Millisecond))
						agent.stream = true
						agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, _ map[string]any) bool {
							halfAnAnswer(w, r, model, call)
							broken.off(w, r)
							return true
						}
						agent.history = append(agent.history, map[string]any{"role": "user", "content": "WORK through the files"})
						read := agent.over(t, agent.h.serve(t), nil)
						require.NoError(t, read.err)
						if !call {
							require.Contains(t, read.body, "half an answer", "the client keeps what came before")
						}
						last := read.body[strings.LastIndex(strings.TrimSpace(read.body), "\n\n")+2:]
						require.True(t, strings.HasPrefix(last, event), "the last event is %q", last)
						require.Contains(t, last, broken.says)
						require.NotContains(t, read.body, "\n\n\n", "no event is empty")
						for _, end := range []string{"message_stop", "content_block_stop", "response.completed", "response.incomplete", ".done", "[DONE]", `"length"`, "max_tokens\""} {
							require.NotContains(t, read.body, end)
						}
						require.Equal(t, routerreplay.LifecycleFailed, read.record.LifecycleState)
						require.Equal(t, broken.reason, read.record.TerminalReason)
						require.Equal(t, http.StatusOK, read.record.ResponseStatus)
					})
				}
			}
		}
	}
}

// overloaded and refused are a provider's error events, for a failure of its own and
// for one of the request's.
func overloaded(path string) string {
	switch {
	case strings.HasSuffix(path, "/messages"):
		return `data: {"type":"error","error":{"type":"overloaded_error","message":"Not now."}}`
	case strings.HasSuffix(path, "/responses"):
		return `data: {"type":"error","sequence_number":4,"code":"server_error","message":"Not now.","param":null}`
	}
	return `data: {"error":{"type":"server_error","code":"server_error","message":"Not now."}}`
}

func refused(path string) string {
	switch {
	case strings.HasSuffix(path, "/messages"):
		return `data: {"type":"error","error":{"type":"invalid_request_error","message":"Not now."}}`
	case strings.HasSuffix(path, "/responses"):
		return `data: {"type":"error","sequence_number":4,"code":"invalid_prompt","message":"Not now.","param":null}`
	}
	return `data: {"error":{"type":"invalid_request_error","code":"context_length_exceeded","message":"Not now."}}`
}

// A provider's own error event ends a stream too, also when the body ends right
// after it, and so does an event the Router cannot read. The model's server did
// not break off then: Replay names the event. The circuit breaker counts it all the
// same, unless the error is the request's own.
func TestAStreamThatFailsOtherwiseIsNotBrokenOff(t *testing.T) {
	for _, tc := range loopMoves {
		for name, last := range map[string]func(path string) string{
			"the provider's error": overloaded,
			"the request's error":  refused,
			"an unreadable event":  func(string) string { return "data: {\"type\":\n\n" },
		} {
			t.Run(tc.name+"/"+name, func(t *testing.T) {
				agent := newLoopAgent(t, tc.client, withLoopModels(tc.from), replacing(t, "  - name: agent\n",
					"  - name: agent\n    fallback: {enabled: true, max_attempts: 2, circuit_breaker: {consecutive_failures: 1, min_distinct_sessions: 1}}\n"))
				agent.stream = true
				agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, _ map[string]any) bool {
					halfAnAnswer(w, r, tc.from, false)
					_, _ = w.Write([]byte(last(r.URL.Path)))
					return true
				}
				agent.history = append(agent.history, map[string]any{"role": "user", "content": "WORK through the files"})
				read := agent.over(t, agent.h.serve(t), nil)
				require.Equal(t, routerreplay.LifecycleFailed, read.record.LifecycleState)
				require.Equal(t, "upstream_error_response", read.record.TerminalReason)
				state := fallback.StateOpen
				if name == "the request's error" {
					state = fallback.StateClosed
				}
				breaker, backend := agent.breakerOf(t, tc.from)
				require.Equal(t, state, breaker.GetState(backend))
			})
		}
	}
}

// A buffered answer that breaks off is an error to its client: no byte of it was
// sent.
func TestABufferedAnswerThatBreaksOffIsAnError(t *testing.T) {
	for _, tc := range loopMoves {
		for how, broken := range breaks {
			for _, declared := range []bool{true, false} {
				t.Run(fmt.Sprintf("%s/%s/length %v", tc.name, how, declared), func(t *testing.T) {
					agent := newLoopAgent(t, tc.client, withLoopModels(tc.from), silentAfter(t, tc.from, 200*time.Millisecond))
					whole := agent.h.backend.answer
					agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, body map[string]any) bool {
						recorded := httptest.NewRecorder()
						whole(recorded, r, body)
						w.Header().Set("Content-Type", "application/json")
						if declared {
							w.Header().Set("Content-Length", strconv.Itoa(recorded.Body.Len()))
						}
						_, _ = w.Write(recorded.Body.Bytes()[:recorded.Body.Len()/2])
						w.(http.Flusher).Flush()
						broken.off(w, r)
						return true
					}
					agent.history = append(agent.history, map[string]any{"role": "user", "content": "WORK through the files"})
					read := agent.over(t, agent.h.serve(t), nil)
					require.NoError(t, read.err)
					require.Equal(t, broken.status, read.status, read.body)
					require.Contains(t, read.body, `"error"`)
					require.Equal(t, routerreplay.LifecycleFailed, read.record.LifecycleState)
					require.Equal(t, broken.status, read.record.ResponseStatus)
				})
			}
		}
	}
}

// Where the Router has no codec for a stream, the client's connection breaks with
// the upstream's, and Replay still blames the model.
func TestAStreamWithoutACodecBreaksWithItsUpstream(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}, ReplayRecorder: routerreplay.NewRecorder(store.NewMemoryStore(10, 0))}
	id, err := router.ReplayRecorder.AddRecord(routerreplay.RoutingRecord{RequestID: "request"})
	require.NoError(t, err)
	session := router.newRoutingSession(context.Background(), nil)
	session.ctx.RouterReplayID, session.ctx.IsStreamingResponse, session.ctx.SourceFormat = id, true, "unknown"
	effect, err := session.ResponseStreamCut(io.ErrUnexpectedEOF)
	require.NoError(t, err)
	require.Nil(t, effect.Body)
	session.Close(errors.New("the response failed after it started"))
	record, found := router.ReplayRecorder.GetRecord(id)
	require.True(t, found)
	require.Equal(t, routerreplay.LifecycleFailed, record.LifecycleState)
	require.Equal(t, "upstream_stream_incomplete", record.TerminalReason)
}

// A client that leaves in the middle of an answer is no failure of its model.
func TestAClientThatLeavesIsNotItsModelsFailure(t *testing.T) {
	for _, tc := range loopMoves {
		t.Run(tc.name, func(t *testing.T) {
			agent := newLoopAgent(t, tc.client, withLoopModels(tc.from))
			agent.stream = true
			agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, _ map[string]any) bool {
				halfAnAnswer(w, r, tc.from, false)
				breaks["the stream goes silent"].off(w, r)
				return true
			}
			agent.history = append(agent.history, map[string]any{"role": "user", "content": "WORK through the files"})
			read := agent.over(t, agent.h.serve(t), func(body string) bool { return strings.Contains(body, "half an answer") })
			require.Equal(t, routerreplay.LifecycleAborted, read.record.LifecycleState)
			require.Equal(t, "client_canceled", read.record.TerminalReason)
		})
	}
}

// breaksOff has the backend's models break off their answers while on is true, a
// buffered one after its first bytes and a stream in the middle of a tool call,
// each time in another way.
func breaksOff(agent *loopAgent, on func(model string) bool) {
	whole, broken := agent.h.backend.answer, atomic.Int64{}
	buffered := []string{"the connection closes", "the stream goes silent"}
	streamed := []string{"the connection closes inside an event", "the body ends inside an event", "the body ends"}
	agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, body map[string]any) bool {
		model := body["model"].(string)
		if !on(model) {
			return whole(w, r, body)
		}
		ways := buffered
		if body["stream"] == true {
			ways = streamed
			halfAnAnswer(w, r, model, true)
		} else {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":`))
			w.(http.Flusher).Flush()
		}
		breaks[ways[int(broken.Add(1)-1)%len(ways)]].off(w, r)
		return true
	}
}

// breakerOf is the circuit breaker of the work decision's fallback, and the
// name it knows model's backend by.
func (agent *loopAgent) breakerOf(t *testing.T, model string) (*fallback.BackendCircuitBreaker, string) {
	t.Helper()
	dispatch, err := agent.h.router.resolveProviderDispatch(model, "work", false)
	require.NoError(t, err)
	return agent.h.router.RecipeFallbackOrchestrators["agent"].CircuitBreaker(), dispatch.backendName
}

const breakerAfterTwo = "  - name: agent\n    fallback: {enabled: true, max_attempts: 2, circuit_breaker: {consecutive_failures: 2, min_distinct_sessions: 1}}\n"

// An answer counts for its backend once it is whole, not at its headers: whole
// ones between two that break off keep the circuit breaker closed.
func TestAWholeAnswerEndsItsBackendsFailures(t *testing.T) {
	for _, tc := range loopMoves {
		for _, stream := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/stream %v", tc.name, stream), func(t *testing.T) {
				agent := newLoopAgent(t, tc.client, withLoopModels(tc.from, tc.to), silentAfter(t, tc.from, 200*time.Millisecond), replacing(t, "  - name: agent\n", breakerAfterTwo))
				agent.stream = stream
				broken := false
				breaksOff(agent, func(string) bool { return broken })
				agent.instruct(t, "WORK through the files")
				agent.answer("package a")
				url := agent.h.serve(t)
				breaker, backend := agent.breakerOf(t, tc.from)
				for _, broken = range []bool{true, false, true} {
					agent.over(t, url, nil)
				}
				require.Equal(t, fallback.StateClosed, breaker.GetState(backend))
				agent.over(t, url, nil)
				require.Equal(t, fallback.StateOpen, breaker.GetState(backend))
			})
		}
	}
}

// The agent asks again for an answer that broke off. Its first try goes to the
// same model, which may well answer now. When that breaks off too, the session's
// failover sends the next one to another vendor, as after a second server
// error, and the loop goes on there until its next instruction. The backend's
// circuit breaker counts both, though each answer began well.
func TestAModelThatKeepsBreakingOffHandsItsLoopOver(t *testing.T) {
	for _, tc := range loopMoves {
		for _, stream := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/stream %v", tc.name, stream), func(t *testing.T) {
				agent := newLoopAgent(t, tc.client, withLoopModels(tc.from, tc.to), silentAfter(t, tc.from, 200*time.Millisecond),
					replacing(t, "  - name: agent\n", breakerAfterTwo),
					replacing(t, "protection: {enabled: true,", "protection: {enabled: true, session_policy: {enabled: true, failover: {enabled: true}},"))
				require.Equal(t, []string{tc.from}, agent.instruct(t, "WORK through the files").called)
				broken := true
				breaksOff(agent, func(model string) bool { return broken && model == tc.from })
				breaker, backend := agent.breakerOf(t, tc.from)
				agent.answer("package a")
				agent.stream = stream
				url := agent.h.serve(t)
				for _, state := range []fallback.CircuitState{fallback.StateClosed, fallback.StateOpen} {
					agent.over(t, url, nil)
					require.Equal(t, []string{tc.from}, agent.h.backend.models())
					require.Equal(t, state, breaker.GetState(backend))
				}

				agent.stream = false
				requireHeld(t, agent.send(t), tc.to)
				broken = false
				requireHeld(t, agent.toolTurn(t, "package b"), tc.to)
			})
		}
	}
}

// A provider that says in its streams that it failed is one that failed, before a word of
// the answer as well as after some: a client's first try goes to the same model, the next
// one to another vendor. That holds for a client that leaves at the error, as coding
// agents do, and for a stream that can't be read. An error of the request's own moves
// nothing.
func TestAModelWhoseStreamsKeepFailingHandsItsLoopOver(t *testing.T) {
	unreadable := func(string) string { return `data: {"Not now."` }
	for _, tc := range loopMoves {
		for way := range 4 {
			begins, leaves := way < 2, way%2 == 0
			for name, last := range map[string]func(string) string{"overloaded": overloaded, "unreadable": unreadable, "refused": refused} {
				to := tc.to
				switch {
				case name == "refused":
					to = tc.from
				case name == "unreadable" && leaves:
					continue // Its client is told when the stream ends.
				}
				t.Run(fmt.Sprintf("%s/begins %v/leaves %v/%s", tc.name, begins, leaves, name), func(t *testing.T) {
					agent := newLoopAgent(t, tc.client, withLoopModels(tc.from, tc.to), replacing(t, "  - name: agent\n", breakerAfterTwo),
						replacing(t, "protection: {enabled: true,", "protection: {enabled: true, session_policy: {enabled: true, failover: {enabled: true}},"))
					require.Equal(t, []string{tc.from}, agent.instruct(t, "WORK through the files").called)
					whole, fails := agent.h.backend.answer, true
					agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, body map[string]any) bool {
						if !fails || body["model"] != tc.from {
							return whole(w, r, body)
						}
						said := last(r.URL.Path)
						if begins {
							halfAnAnswer(w, r, tc.from, false)
						} else {
							said = strings.Replace(said, `"sequence_number":4`, `"sequence_number":0`, 1)
						}
						w.Header().Set("Content-Type", "text/event-stream")
						_, _ = fmt.Fprint(w, said, "\n\n")
						if leaves {
							w.(http.Flusher).Flush()
							<-r.Context().Done()
						}
						return true
					}
					agent.answer("package a")
					agent.stream = true
					url := agent.h.serve(t)
					for range 2 {
						read := agent.over(t, url, func(body string) bool {
							return leaves && (strings.Contains(body, `"type":"error"`) || strings.Contains(body, `"error":{`))
						})
						require.Equal(t, "upstream_error_response", read.record.TerminalReason)
						require.Equal(t, []string{tc.from}, agent.h.backend.models())
					}
					agent.stream, fails = false, to == tc.to
					requireHeld(t, agent.send(t), to)
				})
			}
		}
	}
}

// One answer that breaks off, among answers that arrive whole, moves nothing, and
// neither does a second one where the recipe falls back to no other model.
func TestALoopStaysWhereNothingMovesIt(t *testing.T) {
	for fallsBack, times := range map[bool]int{true: 1, false: 2} {
		t.Run(fmt.Sprintf("fallback %v", fallsBack), func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"), silentAfter(t, "claude-a", 200*time.Millisecond),
				replacing(t, "  - name: agent\n", fmt.Sprintf("  - name: agent\n    fallback: {enabled: %v, max_attempts: 2}\n", fallsBack)),
				replacing(t, "protection: {enabled: true,", "protection: {enabled: true, session_policy: {enabled: true, failover: {enabled: true}},"))
			agent.instruct(t, "WORK through the files")
			broken := true
			breaksOff(agent, func(string) bool { return broken })
			agent.answer("package a")
			url := agent.h.serve(t)
			for range times {
				require.GreaterOrEqual(t, agent.over(t, url, nil).status, http.StatusBadGateway)
			}
			agent.h.backend.models()
			broken = false
			requireHeld(t, agent.send(t), "claude-a")
			agent.answer("ok")
			agent.say("The files are read.")
			require.Equal(t, []string{"claude-a"}, agent.instruct(t, "WORK on the notes").called)
		})
	}
}
