package gatewayparity

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"go.uber.org/zap"
)

// An agent sends its whole conversation with every step, up to some megabytes,
// and the step waits until the Router has gone through it. These send such a
// step through the whole gateway.

// longConversationConfig serves two coding agents as an operator would, each on
// a model of its own API and with the other's to fall back to, under the
// session policy and with Replay.
const longConversationConfig = `
version: v0.5
listeners:
  - {name: http-8899, address: 0.0.0.0, port: 8899, timeout: 30s}
providers:
  defaults: {model: claude}
  models:
    - name: claude
      api_format: messages
      context_window_size: 1000000
      max_output_tokens: 64000
      prompt_cache: {automatic: true}
      reasoning: {family: claude-effort-adaptive}
      capabilities: [chat, tools, vision, reasoning, reasoning_continuity]
      sealed_reasoning: [chat, responses]
      backend_refs: [{name: messages, endpoint: BACKEND, protocol: http, provider: anthropic}]
    - name: gpt
      api_format: responses
      context_window_size: 1000000
      max_output_tokens: 128000
      reasoning: {family: gpt-6-astra}
      capabilities: [chat, tools, vision, reasoning, reasoning_continuity]
      sealed_reasoning: [messages, chat]
      backend_refs: [{name: responses, endpoint: BACKEND, protocol: http, provider: openai}]
entrypoints:
  - {model_names: [claude-code], recipe: claude-code, default: true}
  - {model_names: [codex], recipe: codex}
recipes:
  - name: claude-code
    fallback: {enabled: true, max_attempts: 2}
    signals:
      keywords: [{name: hard, operator: OR, keywords: [refactor, prove]}]
    decisions:
      - name: hard
        priority: 20
        rules: {operator: AND, conditions: [{type: keyword, name: hard}]}
        modelRefs: [{model: claude, use_reasoning: true, reasoning_effort: high}]
      - name: other
        priority: 10
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: claude, use_reasoning: true, reasoning_effort: low}, {model: gpt, use_reasoning: true, reasoning_effort: low}]
  - name: codex
    fallback: {enabled: true, max_attempts: 2}
    signals:
      keywords: [{name: hard, operator: OR, keywords: [refactor, prove]}]
    decisions:
      - name: hard
        priority: 20
        rules: {operator: AND, conditions: [{type: keyword, name: hard}]}
        modelRefs: [{model: gpt, use_reasoning: true, reasoning_effort: high}]
      - name: other
        priority: 10
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: gpt, use_reasoning: true, reasoning_effort: low}, {model: claude, use_reasoning: true, reasoning_effort: low}]
global:
  router:
    allow_lossy_translation: [tools.defer_loading, tools.custom.format, tool_result.is_error, "messages[].role", reasoning.signature, tools.web_search]
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: {enabled: true, scope: conversation, hold_decision_on_tool_turns: true, session_policy: {enabled: true}}
  services:
    router_replay: {store_backend: memory}
  plugins:
    - {type: router_replay, configuration: {enabled: true}}
`

// longConversations are recorded sessions, by the model name their agent asks
// for.
var longConversations = map[string]string{
	"claude-code": "claude-code-2.1.353-session.json",
	"codex":       "codex-cli-0.179.0-session.json",
}

// conversationStep is one request of an agent.
type conversationStep struct {
	path    string
	headers map[string]string
	body    []byte
}

// growConversation is the recorded session of client's first tool result, with
// steps of the same kind after it until its body has size bytes: a signed or
// encrypted thought, a call, and some source code as its result.
func growConversation(tb testing.TB, client string, size int) conversationStep {
	tb.Helper()
	raw, err := os.ReadFile(filepath.Join("../../pkg/extproc/testdata/harness_sessions", longConversations[client]))
	if err != nil {
		tb.Fatal(err)
	}
	var recording struct {
		Path     string `json:"path"`
		Requests []struct {
			Headers map[string]string          `json:"headers"`
			Body    map[string]json.RawMessage `json:"body"`
		} `json:"requests"`
	}
	if err = json.Unmarshal(raw, &recording); err != nil {
		tb.Fatal(err)
	}
	step, member := recording.Requests[1], "messages"
	if client == "codex" {
		member = "input"
	}
	var items []any
	if err = json.Unmarshal(step.Body[member], &items); err != nil {
		tb.Fatal(err)
	}
	source, err := os.ReadFile("fallback_test.go")
	if err != nil {
		tb.Fatal(err)
	}
	const resultBytes, thoughtBytes = 2500, 1500
	for n := 0; n*(resultBytes+thoughtBytes) < size; n++ {
		at := n * 997 % (len(source) - resultBytes)
		result, thought := string(source[at:at+resultBytes]), opaqueText(n, thoughtBytes)
		command := fmt.Sprintf("sed -n '%d,%dp' handler_%d.go", n, n+80, n)
		if client == "codex" {
			call := fmt.Sprintf("call_%024d", n)
			items = append(items,
				map[string]any{"type": "reasoning", "summary": []any{}, "encrypted_content": "gAAAA" + thought},
				map[string]any{"type": "function_call", "name": "exec_command", "call_id": call, "arguments": fmt.Sprintf(`{"cmd":%q}`, command)},
				map[string]any{"type": "function_call_output", "call_id": call, "output": result})
			continue
		}
		call := fmt.Sprintf("toolu_%024d", n)
		items = append(items,
			map[string]any{"role": "assistant", "content": []any{
				map[string]any{"type": "thinking", "thinking": "", "signature": thought},
				map[string]any{"type": "tool_use", "id": call, "name": "Bash", "input": map[string]any{"command": command}},
			}},
			map[string]any{"role": "user", "content": []any{map[string]any{"type": "tool_result", "tool_use_id": call, "content": result}}})
	}
	body := map[string]any{}
	for name, value := range step.Body {
		body[name] = value
	}
	body["model"], body[member] = client, items
	encoded, err := json.Marshal(body)
	if err != nil {
		tb.Fatal(err)
	}
	return conversationStep{path: recording.Path, headers: step.Headers, body: encoded}
}

// opaqueText is what a signature looks like, another for each seed.
func opaqueText(seed, size int) string {
	const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
	text, random := make([]byte, size), rand.New(rand.NewSource(int64(seed)))
	for i := range text {
		text[i] = letters[random.Intn(len(letters))]
	}
	return string(text)
}

// callingBackend answers every request at once with another tool call, by the
// API it is asked in, and notes when it had the request.
type callingBackend struct{ arrived atomic.Int64 }

func (b *callingBackend) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	_, _ = io.Copy(io.Discard, r.Body)
	b.arrived.Store(time.Now().UnixNano())
	w.Header().Set("Content-Type", "text/event-stream")
	events := []string{
		`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":3,"output_tokens":1}}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_next","name":"Bash","input":{}}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"command\":\"ls\"}"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":20}}`,
		`{"type":"message_stop"}`,
	}
	if strings.HasSuffix(r.URL.Path, "/responses") {
		const call = `{"id":"fc_1","type":"function_call","status":"completed","name":"exec_command","call_id":"call_next","arguments":"{\"cmd\":\"ls\"}"}`
		const reply = `{"id":"resp_1","object":"response","created_at":1,"status":"%s","model":"gpt","output":[%s],"usage":%s}`
		events = []string{
			`{"type":"response.created","sequence_number":0,"response":` + fmt.Sprintf(reply, "in_progress", "", "null") + `}`,
			`{"type":"response.output_item.added","sequence_number":1,"output_index":0,"item":{"id":"fc_1","type":"function_call","status":"in_progress","name":"exec_command","call_id":"call_next","arguments":""}}`,
			`{"type":"response.function_call_arguments.delta","sequence_number":2,"item_id":"fc_1","output_index":0,"delta":"{\"cmd\":\"ls\"}"}`,
			`{"type":"response.function_call_arguments.done","sequence_number":3,"item_id":"fc_1","output_index":0,"name":"exec_command","arguments":"{\"cmd\":\"ls\"}"}`,
			`{"type":"response.output_item.done","sequence_number":4,"output_index":0,"item":` + call + `}`,
			`{"type":"response.completed","sequence_number":5,"response":` + fmt.Sprintf(reply, "completed", call, `{"input_tokens":3,"output_tokens":20,"total_tokens":23}`) + `}`,
		}
	}
	for _, event := range events {
		_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", strings.SplitN(event, `"`, 5)[3], event)
	}
}

// longConversationGateway is a gateway over longConversationConfig. Its send
// returns how long the backend waited for the request.
func longConversationGateway(tb testing.TB) (send func(conversationStep) time.Duration) {
	tb.Helper()
	tb.Cleanup(zap.ReplaceGlobals(zap.NewNop()))
	backend := &callingBackend{}
	frontend, _ := replayGatewayOver(tb, longConversationConfig, map[string]http.Handler{"BACKEND": backend})
	return func(step conversationStep) time.Duration {
		request := httptest.NewRequest(http.MethodPost, frontend.URL+step.path, bytes.NewReader(step.body))
		request.RequestURI = ""
		request.Header.Set("Content-Type", "application/json")
		for name, value := range step.headers {
			request.Header.Set(name, value)
		}
		start := time.Now()
		response, err := frontend.Client().Do(request)
		if err != nil {
			tb.Fatal(err)
		}
		defer response.Body.Close()
		if answer, _ := io.ReadAll(response.Body); response.StatusCode != http.StatusOK {
			tb.Fatalf("%d %.500s", response.StatusCode, answer)
		}
		return time.Duration(backend.arrived.Load() - start.UnixNano())
	}
}

// BenchmarkLongConversation says how long a step of an agent waits before its
// model is asked, and what that is for each megabyte of its conversation.
func BenchmarkLongConversation(b *testing.B) {
	send := longConversationGateway(b)
	for client := range longConversations {
		for _, kilobytes := range []int{10, 300, 1000, 2000} {
			step := growConversation(b, client, kilobytes*1000)
			b.Run(fmt.Sprintf("%s/%dKB", client, kilobytes), func(b *testing.B) {
				send(step)
				b.ReportAllocs()
				var waited time.Duration
				for b.Loop() {
					waited += send(step)
				}
				milliseconds := waited.Seconds() * 1000 / float64(b.N)
				b.ReportMetric(milliseconds, "ms-before-the-call")
				b.ReportMetric(milliseconds/float64(len(step.body))*1e6, "ms/MB")
			})
		}
	}
}

// A test can't hold the Router to a time, but to the memory it makes for each
// byte of a conversation: that is the same on a busy machine, and it grows by
// some bytes whenever the conversation is read, copied or written once more. It
// is 25 to 32, and was 130 when each level of a request was read anew and each reader
// took the conversation out of a JSON copy of its own. The garbage collector takes
// what is kept between requests now and then, and it is made anew, so the least of
// some steps counts.
func TestALongConversationIsReadAFewTimes(t *testing.T) {
	if raceDetector {
		t.Skip("the race detector makes its own garbage")
	}
	const most, steps = 40, 8
	send := longConversationGateway(t)
	for client := range longConversations {
		t.Run(client, func(t *testing.T) {
			step := growConversation(t, client, 1_000_000)
			send(step) // fills what is kept between requests
			made := math.Inf(1)
			for range steps {
				var before, after runtime.MemStats
				runtime.ReadMemStats(&before)
				send(step)
				runtime.ReadMemStats(&after)
				made = min(made, float64(after.TotalAlloc-before.TotalAlloc)/float64(len(step.body)))
			}
			t.Logf("%.1f bytes for each byte of the conversation", made)
			if made > most {
				t.Fatalf("a conversation of %d bytes makes %.0f bytes of garbage for each of its own, more than %d", len(step.body), made, most)
			}
		})
	}
}
