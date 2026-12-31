package extproc

import (
	"cmp"
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// loopConfig routes an agent's instruction by keyword and holds its decision
// and model on the tool turns after it.
const loopConfig = `
version: v0.5
listeners:
  - {name: http-8899, address: 0.0.0.0, port: 8899, timeout: 30s}
providers:
  defaults: {model: claude-b}
  models:
    - name: claude-a
      api_format: messages
      backend_refs: [{name: fake-claude-a, endpoint: BACKEND, protocol: http, provider: anthropic}]
    - name: claude-b
      api_format: messages
      backend_refs: [{name: fake-claude-b, endpoint: BACKEND, protocol: http, provider: anthropic}]
    - name: chat-a
      api_format: openai
      backend_refs: [{name: fake-chat-a, endpoint: BACKEND, protocol: http, provider: vllm}]
    - name: chat-b
      api_format: openai
      backend_refs: [{name: fake-chat-b, endpoint: BACKEND, protocol: http, provider: vllm}]
    - name: gpt-a
      api_format: responses
      capabilities: [chat, tools, reasoning, reasoning_continuity]
      backend_refs: [{name: fake-gpt-a, endpoint: BACKEND, protocol: http, provider: openai}]
    - name: gpt-b
      api_format: responses
      capabilities: [chat, tools, reasoning, reasoning_continuity]
      backend_refs: [{name: fake-gpt-b, endpoint: BACKEND, protocol: http, provider: openai}]
entrypoints:
  - {model_names: [vllm-sr/auto], recipe: agent, default: true}
recipes:
  - name: agent
    signals:
      keywords:
        - {name: work, operator: OR, keywords: ["WORK"], case_sensitive: true}
    decisions:
      - name: work
        priority: 200
        rules: {operator: AND, conditions: [{type: keyword, name: work}]}
        modelRefs: [MODELS]
      - name: default
        priority: 1
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: chat-b}]
global:
  router:
    allow_lossy_translation: [reasoning.signature]
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: {enabled: true, scope: conversation, hold_decision_on_tool_turns: true}
  services:
    router_replay: {store_backend: memory}
  plugins:
    - type: router_replay
      configuration: {enabled: true}
`

// withLoopModels is loopConfig with models as its work decision's modelRefs.
func withLoopModels(models ...string) func(string) string {
	refs := make([]string, len(models))
	for index, model := range models {
		refs[index] = "{model: " + model + "}"
	}
	return func(cfg string) string {
		cfg = strings.ReplaceAll(loopConfig, "BACKEND", servedBackendAddress(cfg))
		return strings.Replace(cfg, "MODELS", strings.Join(refs, ", "), 1)
	}
}

// replacing edits a config document by one replacement that has to apply.
func replacing(t *testing.T, old, with string) func(string) string {
	t.Helper()
	return func(cfg string) string {
		require.Contains(t, cfg, old)
		return strings.Replace(cfg, old, with, 1)
	}
}

// answerWithACall has every model answer with one tool call and its reasoning
// as its provider sends them: a Claude's thinking signed, chat-a's state in an
// id clients cannot keep, a GPT's reasoning encrypted. A streamed answer is the
// call alone.
func answerWithACall() func(http.ResponseWriter, *http.Request, map[string]any) bool {
	var replies atomic.Int64
	return func(w http.ResponseWriter, r *http.Request, body map[string]any) bool {
		model, n := body["model"].(string), replies.Add(1)
		reply := map[string]any{"model": model}
		switch {
		case strings.HasSuffix(r.URL.Path, "/messages"):
			reply["id"], reply["type"], reply["role"], reply["stop_reason"] = fmt.Sprintf("msg_%d", n), "message", "assistant", "tool_use"
			reply["content"] = []any{
				map[string]any{"type": "thinking", "thinking": "Reading on.", "signature": fmt.Sprintf("sig-%s-%d", model, n)},
				map[string]any{"type": "tool_use", "id": fmt.Sprintf("toolu_%s_%d", model, n), "name": "read", "input": map[string]any{"path": "a.go"}},
			}
			reply["usage"] = map[string]any{"input_tokens": 200, "output_tokens": 20}
		case strings.HasSuffix(r.URL.Path, "/responses"):
			reply["id"], reply["object"], reply["created_at"], reply["status"] = fmt.Sprintf("resp_%d", n), "response", 1, "completed"
			reply["output"] = []any{
				map[string]any{"type": "reasoning", "id": fmt.Sprintf("rs_%d", n), "summary": []any{}, "encrypted_content": fmt.Sprintf("enc-%s-%d", model, n)},
				map[string]any{
					"type": "function_call", "id": fmt.Sprintf("fc_%d", n), "call_id": fmt.Sprintf("call_%s_%d", model, n),
					"name": "read", "arguments": `{"path":"a.go"}`, "status": "completed",
				},
			}
			reply["usage"] = map[string]any{"input_tokens": 200, "output_tokens": 20, "total_tokens": 220}
		default:
			id := signedCallID(model, int(n))
			if model == "chat-b" {
				id = fmt.Sprintf("call_%s_%d", model, n)
			}
			reply["id"], reply["object"], reply["created"] = fmt.Sprintf("chatcmpl-%d", n), "chat.completion", 1
			reply["choices"] = []any{map[string]any{"index": 0, "finish_reason": "tool_calls", "message": map[string]any{
				"role": "assistant", "content": nil, "tool_calls": []any{map[string]any{
					"id": id, "type": "function", "function": map[string]any{"name": "read", "arguments": `{"path":"a.go"}`},
				}},
			}}}
			reply["usage"] = map[string]any{"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220}
		}
		if body["stream"] == true {
			streamACall(w, r, model, reply)
			return true
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(reply)
		return true
	}
}

// streamACall streams a reply that answerWithACall made.
func streamACall(w http.ResponseWriter, r *http.Request, model string, reply map[string]any) {
	last := func(items any) map[string]any { list := items.([]any); return list[len(list)-1].(map[string]any) }
	switch {
	case reply["content"] != nil:
		writeMessagesStream(w, reply)
	case reply["output"] != nil:
		w.Header().Set("Content-Type", "text/event-stream")
		reasoning, call := reply["output"].([]any)[0], last(reply["output"])
		for sequence, event := range []map[string]any{
			{"type": "response.created", "response": map[string]any{"id": reply["id"], "object": "response", "created_at": 1, "model": model, "status": "in_progress", "output": []any{}}},
			{"type": "response.output_item.added", "output_index": 0, "item": reasoning},
			{"type": "response.output_item.done", "output_index": 0, "item": reasoning},
			{"type": "response.output_item.added", "output_index": 1, "item": map[string]any{
				"type": "function_call", "id": call["id"], "call_id": call["call_id"], "name": "read", "arguments": "", "status": "in_progress",
			}},
			{"type": "response.function_call_arguments.delta", "output_index": 1, "item_id": call["id"], "delta": call["arguments"]},
			{"type": "response.function_call_arguments.done", "output_index": 1, "item_id": call["id"], "arguments": call["arguments"]},
			{"type": "response.output_item.done", "output_index": 1, "item": call},
			{"type": "response.completed", "response": map[string]any{
				"id": reply["id"], "object": "response", "created_at": 1, "model": model, "status": "completed", "output": reply["output"], "usage": reply["usage"],
			}},
		} {
			event["sequence_number"] = sequence
			data, _ := json.Marshal(event)
			_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", event["type"], data)
		}
	default:
		call := last(last(reply["choices"])["message"].(map[string]any)["tool_calls"])
		call["index"] = 0
		delta, _ := json.Marshal(map[string]any{"tool_calls": []any{call}})
		writeChatStream(w, r, model, chatStreamDelta{delta: string(delta)})
	}
}

// signedCallID is a tool-call id that carries its model's state, as a gateway
// puts a thought signature in one.
func signedCallID(model string, n int) string {
	return fmt.Sprintf("call_%s_%d/%s", model, n, strings.Repeat("sig+", 24))
}

// loopAgent runs tool loops as an agent does: it keeps each reply in its
// history as its API gave it, and answers every tool call with a result.
type loopAgent struct {
	h         *servedModelHarness
	client    llmprotocol.WireFormat
	session   string                // none when empty
	extra     []routing.HeaderField // headers it sends beside its session's
	stream    bool
	stores    bool   // as OpenAI does for a client that says nothing of store
	model     string // "vllm-sr/auto" when empty
	maxTokens int    // 0 sends no output limit, which only Messages requires
	history   []any
	reply     int      // where the last reply starts in the history
	calls     []string // the ids of the last reply's tool calls
}

// newLoopAgent starts an agent session of the client's API on loopConfig.
func newLoopAgent(t *testing.T, client llmprotocol.WireFormat, edits ...func(string) string) *loopAgent {
	t.Helper()
	resetToolCallIDsForTesting()
	resetReasoningSigners(t)
	resetHeldFailoversForTesting()
	t.Cleanup(resetToolCallIDsForTesting)
	t.Cleanup(resetHeldFailoversForTesting)
	h := newServedModelHarness(t, edits...)
	h.backend.answer = answerWithACall()
	return &loopAgent{h: h, client: client, session: t.Name(), maxTokens: 256}
}

// request is the agent's next request with its whole history, as its API
// takes it.
func (agent *loopAgent) request(t *testing.T) (string, string) {
	t.Helper()
	path, body, schema := "", map[string]any{"model": cmp.Or(agent.model, "vllm-sr/auto")}, map[string]any{"type": "object"}
	switch agent.client {
	case llmprotocol.AnthropicMessagesV1:
		path, body["max_tokens"], body["messages"] = "/v1/messages", agent.maxTokens, agent.history
		body["tools"] = []any{map[string]any{"name": "read", "input_schema": schema}}
	case llmprotocol.OpenAIResponsesV1:
		path, body["max_output_tokens"], body["input"] = "/v1/responses", agent.maxTokens, agent.history
		if body["include"] = []string{"reasoning.encrypted_content"}; !agent.stores {
			body["store"] = false
		}
		body["tools"] = []any{map[string]any{"type": "function", "name": "read", "parameters": schema}}
	default:
		path, body["max_completion_tokens"], body["messages"] = "/v1/chat/completions", agent.maxTokens, agent.history
		body["tools"] = []any{map[string]any{"type": "function", "function": map[string]any{"name": "read", "parameters": schema}}}
	}
	if agent.maxTokens == 0 {
		delete(body, "max_output_tokens")
		delete(body, "max_completion_tokens")
	}
	if agent.stream {
		body["stream"] = true
	}
	raw, err := json.Marshal(body)
	require.NoError(t, err)
	return path, string(raw)
}

func (agent *loopAgent) headers() []routing.HeaderField {
	if agent.session == "" {
		return agent.extra
	}
	return append([]routing.HeaderField{{Name: "x-vsr-session-id", Value: agent.session}}, agent.extra...)
}

// beside is another conversation of the agent's session.
func (agent *loopAgent) beside() *loopAgent {
	return &loopAgent{h: agent.h, client: agent.client, session: agent.session, stream: agent.stream, maxTokens: agent.maxTokens}
}

// send sends the history and keeps the reply in it.
func (agent *loopAgent) send(t *testing.T) servedCall {
	t.Helper()
	path, body := agent.request(t)
	call := agent.h.send(t, path, body, agent.headers()...)
	if call.status == http.StatusOK && agent.stream {
		agent.keep(t, agent.unstreamed(t, call.body))
	} else if call.status == http.StatusOK {
		agent.keep(t, call.body)
	}
	return call
}

var streamedCallID = regexp.MustCompile(`"(?:id|call_id)":"((?:call|toolu)[^"]*)"`)

// unstreamed is the buffered form of a streamed tool call, under the id the
// client read in the stream.
func (agent *loopAgent) unstreamed(t *testing.T, stream []byte) []byte {
	t.Helper()
	id := streamedCallID.FindSubmatch(stream)
	require.NotNil(t, id, string(stream))
	form := `{"choices":[{"message":{"role":"assistant","content":null,"tool_calls":[{"id":%q,"type":"function","function":{"name":"read","arguments":"{}"}}]}}]}`
	switch agent.client {
	case llmprotocol.AnthropicMessagesV1:
		form = `{"content":[{"type":"tool_use","id":%q,"name":"read","input":{}}]}`
	case llmprotocol.OpenAIResponsesV1:
		form = `{"output":[{"type":"function_call","id":"fc_1","call_id":%q,"name":"read","arguments":"{}","status":"completed"}]}`
	}
	return fmt.Appendf(nil, form, id[1])
}

// exchange sends the history and keeps nothing: the request may be refused
// without a Replay record.
func (agent *loopAgent) exchange(t *testing.T) servedCall {
	t.Helper()
	path, body := agent.request(t)
	return agent.h.exchange(t, path, body, agent.headers()...)
}

func (agent *loopAgent) keep(t *testing.T, reply []byte) {
	t.Helper()
	var decoded struct {
		Content []map[string]any `json:"content"`
		Output  []map[string]any `json:"output"`
		Choices []struct {
			Message map[string]any `json:"message"`
		} `json:"choices"`
	}
	require.NoError(t, json.Unmarshal(reply, &decoded), string(reply))
	agent.calls, agent.reply = nil, len(agent.history)
	switch agent.client {
	case llmprotocol.AnthropicMessagesV1:
		for _, block := range decoded.Content {
			if block["type"] == "tool_use" {
				agent.calls = append(agent.calls, block["id"].(string))
			}
		}
		agent.history = append(agent.history, map[string]any{"role": "assistant", "content": decoded.Content})
	case llmprotocol.OpenAIResponsesV1:
		for _, item := range decoded.Output {
			if item["type"] == "function_call" {
				agent.calls = append(agent.calls, item["call_id"].(string))
			}
			agent.history = append(agent.history, item)
		}
	default:
		require.Len(t, decoded.Choices, 1, string(reply))
		message := decoded.Choices[0].Message
		calls, _ := message["tool_calls"].([]any)
		for _, call := range calls {
			agent.calls = append(agent.calls, call.(map[string]any)["id"].(string))
		}
		agent.history = append(agent.history, message)
	}
}

// instruct sends the user's instruction.
func (agent *loopAgent) instruct(t *testing.T, text string) servedCall {
	t.Helper()
	agent.history = append(agent.history, map[string]any{"role": "user", "content": text})
	return agent.send(t)
}

// toolTurn sends output as the result of the last reply's tool calls.
func (agent *loopAgent) toolTurn(t *testing.T, output any) servedCall {
	t.Helper()
	agent.answer(output)
	return agent.send(t)
}

// say adds text as a reply that ends the loop: the model called no tool.
func (agent *loopAgent) say(text string) {
	switch agent.client {
	case llmprotocol.AnthropicMessagesV1:
		agent.history = append(agent.history, map[string]any{"role": "assistant", "content": []any{map[string]any{"type": "text", "text": text}}})
	case llmprotocol.OpenAIResponsesV1:
		agent.history = append(agent.history, map[string]any{"type": "message", "role": "assistant", "content": []any{map[string]any{"type": "output_text", "text": text}}})
	default:
		agent.history = append(agent.history, map[string]any{"role": "assistant", "content": text})
	}
}

// shorten puts opening in place of everything before the last reply, as a
// client that shortens its history itself does.
func (agent *loopAgent) shorten(opening string) {
	agent.history = append([]any{map[string]any{"role": "user", "content": opening}}, agent.history[agent.reply:]...)
	agent.reply = 1
}

// answer adds output, text or content blocks, as the result of the last
// reply's tool calls.
func (agent *loopAgent) answer(output any) {
	for _, id := range agent.calls {
		switch agent.client {
		case llmprotocol.AnthropicMessagesV1:
			agent.history = append(agent.history, map[string]any{"role": "user", "content": []any{
				map[string]any{"type": "tool_result", "tool_use_id": id, "content": output},
			}})
		case llmprotocol.OpenAIResponsesV1:
			agent.history = append(agent.history, map[string]any{"type": "function_call_output", "call_id": id, "output": output})
		default:
			agent.history = append(agent.history, map[string]any{"role": "tool", "tool_call_id": id, "content": output})
		}
	}
}

// protectionReason is the reason protection gave for the request's model.
func protectionReason(call servedCall) string { return sessionPolicyString(call.record, "reason") }
