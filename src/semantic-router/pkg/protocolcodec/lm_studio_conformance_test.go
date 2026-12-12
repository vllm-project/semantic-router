package protocolcodec

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// LM Studio live conformance receipt, observed 2026-12-02 on LM Studio's
// headless daemon, llmster 0.1.2-1 (the macOS arm64 build), behind
// `lms server start`. Its Metal llama.cpp engine 2.84.0 (llama.cpp release
// b12877) served lmstudio-community/Qwen3-0.6B-GGUF at Q4_K_M as "qwen3-0.6b"
// on the OpenAI-compatible surface without authentication:
// POST /v1/chat/completions and GET /v1/models. Each
// testdata/providers/lm-studio-llmster-0.1.2-* file is one reply byte for
// byte, and its size is pinned here so an edited capture cannot pass as
// conformance.
//
// Every chat request sends "model":"qwen3-0.6b","seed":7,"temperature":0 and:
//   - text: "Say hello in one word." with "reasoning_effort":"none";
//   - reasoning: "What is 2+3? Answer with just the number.";
//   - tool-call: "What is the weather in Paris? Use the tool." with one
//     function tool, get_weather, that takes a required string "city";
//   - stop-string: "Write one sentence about the sea." with
//     "reasoning_effort":"none" and "stop":["."];
//   - length: "Count from one to twenty in words." with
//     "reasoning_effort":"none" and "max_tokens":4.
//
// A -stream capture adds "stream":true and
// "stream_options":{"include_usage":true}; text-no-usage-stream leaves the
// option out. malformed-request-error sends "messages":"hi" (HTTP 400).
// unknown-model-error asks for the model "no-such-model" (HTTP 400) while a
// second instance of the model is loaded: with exactly one model loaded,
// LM Studio answers that request with the loaded model instead.
//
// LM Studio names reasoning "reasoning_content" and sends it as "" on every
// buffered reply without reasoning. A buffered message always carries
// "tool_calls", empty without a call, and "content":"" beside one. A buffered
// tool call has no "index" and its arguments are compact JSON; the stream
// sends the arguments as the model wrote them, {"city": "Paris"}, and repeats
// "type":"function" on every fragment. Every reply reports the model ID as
// "system_fingerprint", and a buffered one adds an empty "stats" object.
// LM Studio does not say which stop string ended a generation, so that reply
// ends as an ordinary stop.
const lmStudioCapturePrefix = "lm-studio-llmster-0.1.2-"

var lmStudioCaptureBytes = map[string]int{
	"chat-text-out.json":                    595,
	"chat-text-stream.sse":                  1282,
	"chat-text-no-usage-stream.sse":         1001,
	"chat-reasoning-out.json":               940,
	"chat-reasoning-stream.sse":             26044,
	"chat-tool-call-out.json":               1133,
	"chat-tool-call-stream.sse":             19836,
	"chat-stop-string-out.json":             672,
	"chat-stop-string-stream.sse":           5220,
	"chat-length-out.json":                  597,
	"chat-length-stream.sse":                1523,
	"chat-unknown-model-error-out.json":     251,
	"chat-malformed-request-error-out.json": 70,
	"models-out.json":                       270,
}

const (
	lmStudioServedModel    = "qwen3-0.6b"
	lmStudioEmbeddingModel = "text-embedding-nomic-embed-text-v1.5"
	lmStudioSeaSentence    = "The sea is a vast, ever-changing body of water that shapes and sustains life around it"
)

func lmStudioCapture(t *testing.T, name string) []byte {
	t.Helper()
	body, err := os.ReadFile(filepath.Join("testdata", "providers", lmStudioCapturePrefix+name))
	if err != nil {
		t.Fatalf("no provider conformance capture %s: %v", name, err)
	}
	if want, pinned := lmStudioCaptureBytes[name]; !pinned || len(body) != want {
		t.Fatalf("%s = %d bytes, want the observed %d", name, len(body), want)
	}
	return body
}

var lmStudioReplies = []struct {
	name  string
	stop  llmprotocol.StopReason
	kinds string
	text  string
}{
	{name: "chat-text-out.json", stop: llmprotocol.StopEndTurn, kinds: "text", text: `"Hello!"`},
	{name: "chat-reasoning-out.json", stop: llmprotocol.StopEndTurn, kinds: "reasoning,text", text: "5"},
	{name: "chat-tool-call-out.json", stop: llmprotocol.StopToolCall, kinds: "reasoning,tool_call"},
	{name: "chat-stop-string-out.json", stop: llmprotocol.StopEndTurn, kinds: "text", text: lmStudioSeaSentence},
	{name: "chat-length-out.json", stop: llmprotocol.StopMaxTokens, kinds: "text", text: "One, two,"},
}

// Every member of these replies is declared, so the conformance policy, which
// rejects undeclared members, decodes them too, and nothing is reported as
// left out: the stats object is empty. The empty reasoning beside an answer is
// not reasoning, and the empty content beside a tool call is not an answer.
func TestLMStudioRepliesDecode(t *testing.T) {
	for _, reply := range lmStudioReplies {
		t.Run(reply.name, func(t *testing.T) {
			body := lmStudioCapture(t, reply.name)
			for _, policy := range ollamaPolicies() {
				response, _, diagnostics, err := OpenAIChatCodec{}.DecodeResponse(body, policy)
				if err != nil {
					t.Fatalf("DecodeResponse (conformance %t): %v", policy.RejectUnknownUpstreamFields, err)
				}
				if len(diagnostics) != 0 {
					t.Fatalf("diagnostics = %+v, want none", diagnostics)
				}
				if response.Model != lmStudioServedModel || response.StopReason != reply.stop {
					t.Fatalf("model = %q, stop reason = %q, want %q", response.Model, response.StopReason, reply.stop)
				}
				if response.Usage.State != llmprotocol.UsageAvailable || response.Usage.OutputReasoning.Value == nil {
					t.Fatalf("usage = %+v, want token counts with the reasoning tokens", response.Usage)
				}
				if len(response.Output) != 1 {
					t.Fatalf("output messages = %d, want 1", len(response.Output))
				}
				var kinds []string
				text, arguments := "", ""
				for _, content := range response.Output[0].Content {
					kinds = append(kinds, string(content.Kind))
					switch content.Kind {
					case llmprotocol.ContentText:
						text = content.Text
					case llmprotocol.ContentToolCall:
						arguments = content.ToolCall.Name + content.ToolCall.Arguments
					}
				}
				if strings.Join(kinds, ",") != reply.kinds || text != reply.text {
					t.Fatalf("content kinds = %v, text = %q, want %s and %q", kinds, text, reply.kinds, reply.text)
				}
				if reply.stop == llmprotocol.StopToolCall && arguments != `get_weather{"city":"Paris"}` {
					t.Fatalf("tool call = %q", arguments)
				}
			}
		})
	}
}

// LM Studio's own members, the fingerprint that repeats the model ID and the
// stats object, stay with the Router: a Chat client receives the reply
// without them.
func TestLMStudioServerMembersDoNotReachAChatClient(t *testing.T) {
	for _, reply := range lmStudioReplies {
		body := lmStudioCapture(t, reply.name)
		for _, policy := range ollamaPolicies() {
			engine, err := NewEngine(NewBuiltinRegistry(), policy)
			if err != nil {
				t.Fatal(err)
			}
			translated, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body, nil)
			if err != nil {
				t.Fatalf("%s (conformance %t): %v", reply.name, policy.RejectUnknownUpstreamFields, err)
			}
			for _, member := range []string{`"stats"`, `"system_fingerprint"`} {
				if strings.Contains(string(translated.Body), member) {
					t.Fatalf("%s: a Chat client received %s: %s", reply.name, member, translated.Body)
				}
			}
			if !strings.Contains(string(translated.Body), `"model":"`+lmStudioServedModel+`"`) {
				t.Fatalf("%s: the reply lost its model: %s", reply.name, translated.Body)
			}
		}
	}
}

var lmStudioStreams = []struct {
	name      string
	blocks    int
	chat      []string
	responses []string
	messages  []string
}{
	{
		name: "chat-text-stream.sse", blocks: 1,
		chat:      []string{`"delta":{"content":"Hello"}`, `"finish_reason":"stop"`, "data: [DONE]"},
		responses: []string{`"text":"\"Hello!\"","type":"response.output_text.done"`, `"status":"completed"`, `"output_tokens":4`},
		messages:  []string{`"type":"text_delta","text":"Hello"`, `"stop_reason":"end_turn"`, `"output_tokens":4`, "event: message_stop"},
	},
	{
		name: "chat-text-no-usage-stream.sse", blocks: 1,
		chat:      []string{`"delta":{"content":"Hello"}`, `"finish_reason":"stop"`, "data: [DONE]"},
		responses: []string{`"text":"\"Hello!\"","type":"response.output_text.done"`, `"status":"completed"`},
		messages:  []string{`"type":"text_delta","text":"Hello"`, `"stop_reason":"end_turn"`, "event: message_stop"},
	},
	{
		name: "chat-reasoning-stream.sse", blocks: 2,
		chat:      []string{`"reasoning_content":"Okay"`, `"delta":{"content":"5"}`, `"finish_reason":"stop"`},
		responses: []string{`"type":"response.reasoning_text.delta"`, `"text":"5","type":"response.output_text.done"`, `"status":"completed"`},
		messages:  []string{`"type":"thinking_delta","thinking":"Okay"`, `"type":"text_delta","text":"5"`, `"stop_reason":"end_turn"`},
	},
	{
		name: "chat-tool-call-stream.sse", blocks: 2,
		chat:      []string{`"reasoning_content":"Okay"`, `"function":{"name":"get_weather"}`, `"function":{"arguments":"city"}`, `"finish_reason":"tool_calls"`},
		responses: []string{`"type":"response.reasoning_text.delta"`, `"name":"get_weather"`, `"arguments":"{\"city\": \"Paris\"}"`, `"type":"response.function_call_arguments.done"`, `"status":"completed"`},
		messages:  []string{`"type":"thinking_delta","thinking":"Okay"`, `"name":"get_weather","type":"tool_use"`, `"partial_json":"{\"city\": \"Paris\"}"`, `"stop_reason":"tool_use"`},
	},
	{
		name: "chat-stop-string-stream.sse", blocks: 1,
		chat:      []string{`"delta":{"content":"The"}`, `"finish_reason":"stop"`},
		responses: []string{`"text":"` + lmStudioSeaSentence + `","type":"response.output_text.done"`, `"status":"completed"`},
		messages:  []string{`"type":"text_delta","text":"The"`, `"stop_reason":"end_turn","stop_sequence":null`},
	},
	{
		name: "chat-length-stream.sse", blocks: 1,
		chat:      []string{`"delta":{"content":"One"}`, `"finish_reason":"length"`},
		responses: []string{`"text":"One, two,","type":"response.output_text.done"`, `"incomplete_details":{"reason":"max_output_tokens"}`},
		messages:  []string{`"type":"text_delta","text":"One"`, `"stop_reason":"max_tokens"`},
	},
}

// Each stream reaches a Chat, a Responses and a Messages client under both
// policies with nothing reported as left out, and a tool call arrives at each
// with the arguments the model wrote. The "type" LM Studio repeats on every
// tool call fragment opens no block of its own.
func TestLMStudioStreamsTranslateToEveryClient(t *testing.T) {
	for _, stream := range lmStudioStreams {
		t.Run(stream.name, func(t *testing.T) {
			body := lmStudioCapture(t, stream.name)
			targets := []struct {
				format llmprotocol.WireFormat
				wants  []string
				block  string
			}{
				{llmprotocol.OpenAIChatV1, stream.chat, ""},
				{llmprotocol.OpenAIResponsesV1, stream.responses, "event: response.output_item.added"},
				{llmprotocol.AnthropicMessagesV1, stream.messages, "event: content_block_start"},
			}
			for _, policy := range ollamaPolicies() {
				engine, err := NewEngine(NewBuiltinRegistry(), policy)
				if err != nil {
					t.Fatal(err)
				}
				for _, target := range targets {
					out, diagnostics, err := translateVLLMStream(engine, target.format, body)
					if err != nil {
						t.Fatalf("to %s (conformance %t): %v\n%s", target.format, policy.RejectUnknownUpstreamFields, err, out)
					}
					if missing := ollamaInOrder(out, target.wants); missing != "" {
						t.Fatalf("to %s: no %s in order:\n%s", target.format, missing, out)
					}
					if target.block != "" && strings.Count(out, target.block) != stream.blocks {
						t.Fatalf("to %s: %d output blocks, want %d:\n%s", target.format, strings.Count(out, target.block), stream.blocks, out)
					}
					if len(diagnostics) != 0 {
						t.Fatalf("to %s: diagnostics = %+v, want none", target.format, diagnostics)
					}
				}
			}
		})
	}
}

var lmStudioErrors = []struct {
	name     string
	category llmprotocol.ErrorCategory
	code     string
	message  string
	messages string
}{
	{
		name: "chat-unknown-model-error-out.json", category: llmprotocol.ErrorInvalidRequest, code: "model_not_found",
		message:  `Invalid model identifier "no-such-model". Please specify a valid downloaded model (e.g., qwen3-0.6b).`,
		messages: `"type":"invalid_request_error"`,
	},
	{
		name: "chat-malformed-request-error-out.json", category: llmprotocol.ErrorUpstreamUnavailable,
		message:  `Unexpected token 'U', "Unexpected"... is not valid JSON.`,
		messages: `"type":"api_error"`,
	},
}

// LM Studio has two failure envelopes. A model it cannot resolve is the
// canonical OpenAI error object, with its type, param and code. A request it
// refuses before a model runs is the message alone, as the "error" string:
// that body names no category, so the codec gives it the unnamed one and the
// Router names the real one from the HTTP status, which
// TestUpstreamTransportErrorKeepsAPlainErrorMessage holds for the 400. Both
// decode under the strict transport path with their message, and a Messages
// client receives the same failure.
func TestLMStudioFailureEnvelopesDecode(t *testing.T) {
	for _, failure := range lmStudioErrors {
		t.Run(failure.name, func(t *testing.T) {
			body := lmStudioCapture(t, failure.name)
			for _, policy := range ollamaPolicies() {
				engine, err := NewEngine(NewBuiltinRegistry(), policy)
				if err != nil {
					t.Fatal(err)
				}
				transportError, diagnostics, err := engine.DecodeTransportError(llmprotocol.OpenAIChatV1, body)
				if err != nil || len(diagnostics) != 0 {
					t.Fatalf("DecodeTransportError (conformance %t): %v, diagnostics %+v", policy.RejectUnknownUpstreamFields, err, diagnostics)
				}
				decoded := transportError.Error
				if decoded == nil || decoded.Category != failure.category || decoded.Code != failure.code || decoded.Message != failure.message {
					t.Fatalf("transport error = %+v, want %s %q: %s", decoded, failure.category, failure.code, failure.message)
				}
				translated, err := engine.TranslateTransportError(llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, body, nil)
				if err != nil || !strings.Contains(string(translated.Body), failure.messages) {
					t.Fatalf("Messages failure = %s, err = %v, want %s", translated.Body, err, failure.messages)
				}
			}
		})
	}
}

// The model list is the OpenAI shape without "created". It lists the models
// LM Studio has downloaded, loaded or not: the served one under the ID the
// chat replies report, which is the ID a provider binding sends, and the
// embedding model llmster ships, which was never loaded.
func TestLMStudioModelListNamesTheServedModel(t *testing.T) {
	var list struct {
		Object string `json:"object"`
		Data   []struct {
			ID      string `json:"id"`
			Object  string `json:"object"`
			OwnedBy string `json:"owned_by"`
		} `json:"data"`
	}
	decoder := json.NewDecoder(bytes.NewReader(lmStudioCapture(t, "models-out.json")))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&list); err != nil {
		t.Fatalf("model list carries an undeclared member: %v", err)
	}
	var ids []string
	for _, model := range list.Data {
		if model.Object != "model" || model.OwnedBy == "" {
			t.Fatalf("listed model = %+v", model)
		}
		ids = append(ids, model.ID)
	}
	if want := []string{lmStudioServedModel, lmStudioEmbeddingModel}; list.Object != "list" || !reflect.DeepEqual(ids, want) {
		t.Fatalf("model list = %q with %v, want %v", list.Object, ids, want)
	}
}
