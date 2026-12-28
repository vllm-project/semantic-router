package protocolcodec

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func chatHistoryWithCall(members string) []byte {
	return []byte(`{"model":"m","messages":[{"role":"user","content":"x"},{"role":"assistant","content":null,"tool_calls":[` +
		`{"id":"call_a","type":"function","function":{"name":"f","arguments":"{}"}` + members + `}]},{"role":"tool","tool_call_id":"call_a","content":"ok"}]}`)
}

// extra_content is accepted as an object; every other member a tool call does
// not declare is refused as before.
func TestChatToolCallExtraContentIsTheOnlyNewMember(t *testing.T) {
	for _, tc := range []struct{ members, code, parameter string }{
		{members: `,"extra_content":{"google":{"thought_signature":"S+/="}}`},
		{members: `,"extra_content":null`},
		{members: `,"extra_content":"S"`, code: "invalid_type", parameter: "messages[].tool_calls[].extra_content"},
		{members: `,"extra_content":["S"]`, code: "invalid_type", parameter: "messages[].tool_calls[].extra_content"},
		{members: `,"extra_contents":{}`, code: "unknown_parameter", parameter: "messages[].tool_calls[].extra_contents"},
		{members: `,"thought_signature":"S"`, code: "unknown_parameter", parameter: "messages[].tool_calls[].thought_signature"},
	} {
		request, envelope, _, err := (OpenAIChatCodec{}).DecodeRequest(chatHistoryWithCall(tc.members), llmprotocol.DefaultPolicy())
		var refused *llmprotocol.ProtocolError
		if tc.code != "" {
			if !errors.As(err, &refused) || refused.Code != tc.code || refused.Parameter != tc.parameter {
				t.Fatalf("%s: error = %v, want %s on %s", tc.members, err, tc.code, tc.parameter)
			}
			continue
		}
		if err != nil {
			t.Fatalf("%s: %v", tc.members, err)
		}
		encoded, err := NewBuiltinEngine().EncodeRequest(llmprotocol.OpenAIChatV1, request, envelope)
		if err != nil {
			t.Fatal(err)
		}
		got := gjson.GetBytes(encoded.Body, "messages.1.tool_calls.0.extra_content")
		if strings.Contains(tc.members, "null") {
			if got.Exists() {
				t.Fatalf("a null extra_content reached the backend: %s", encoded.Body)
			}
		} else if got.Get("google.thought_signature").String() != "S+/=" {
			t.Fatalf("extra_content was not sent back: %s", encoded.Body)
		}
	}
	if _, _, _, err := (OpenAIChatCodec{}).DecodeRequest([]byte(`{"model":"m","messages":[{"role":"user","content":"x","extra_content":{}}]}`), llmprotocol.DefaultPolicy()); err == nil {
		t.Fatal("extra_content on a message was accepted")
	}
}

// A reply passes whatever a provider puts there; only an object is kept.
func TestChatReplyWithOtherExtraContentStillDecodes(t *testing.T) {
	for _, value := range []string{`null`, `"text"`, `7`} {
		body := []byte(`{"id":"c","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","content":null,"tool_calls":[` +
			`{"id":"call_a","type":"function","function":{"name":"f","arguments":"{}"},"extra_content":` + value + `}]}}]}`)
		translated, err := NewBuiltinEngine().TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body, nil)
		if err != nil || !strings.Contains(string(translated.Body), `"extra_content":`+value) {
			t.Fatalf("%s: body=%s error=%v", value, translated.Body, err)
		}
	}
}

func extraContentChunk(call, finish string) string {
	return `data: {"id":"c1","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[` + call + `]},"finish_reason":` + finish + `}]}` + "\n\n"
}

// SDKs join streamed strings, so a stream the Router renders sends each
// signature once, whichever fragment of the call carried it.
func TestChatStreamSendsExtraContentOnce(t *testing.T) {
	const extra = `"extra_content":{"google":{"thought_signature":"S1"}}`
	for name, calls := range map[string][]string{
		"first fragment": {
			`{"index":0,"id":"call_a","type":"function",` + extra + `,"function":{"name":"f","arguments":"{\"x\":"}}`,
			`{"index":0,"function":{"arguments":"1}"}}`,
		},
		"empty object first": {
			`{"index":0,"id":"call_a","type":"function","extra_content":{},"function":{"name":"f","arguments":"{}"}}`,
			`{"index":0,` + extra + `}`,
		},
		"later different object": {
			`{"index":0,"id":"call_a","type":"function",` + extra + `,"function":{"name":"f","arguments":"{}"}}`,
			`{"index":0,"extra_content":{"google":{"thought_signature":"S2"}}}`,
		},
		"later empty object": {
			`{"index":0,"id":"call_a","type":"function",` + extra + `,"function":{"name":"f","arguments":"{}"}}`,
			`{"index":0,"extra_content":{}}`,
		},
		"last fragment alone": {
			`{"index":0,"id":"call_a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`,
			`{"index":0,` + extra + `}`,
		},
		"custom call": {
			`{"index":0,"id":"call_a","type":"custom",` + extra + `,"custom":{"name":"f","input":"a"}}`,
			`{"index":0,"custom":{"input":"b"}}`,
		},
	} {
		stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{
			Context: context.Background(), PublicModel: "routed",
		})
		if err != nil {
			t.Fatal(err)
		}
		var out strings.Builder
		completed := ""
		for _, frame := range append(calls, "") {
			body := extraContentChunk(frame, "null")
			if frame == "" {
				body = extraContentChunk("", `"tool_calls"`) + "data: [DONE]\n\n"
			}
			frames, events, _, pushErr := stream.Push([]byte(body))
			if pushErr != nil {
				t.Fatalf("%s: %v", name, pushErr)
			}
			for _, frame := range frames {
				out.Write(frame)
			}
			for _, event := range events {
				if event.Type == llmprotocol.EventOutputItemCompleted {
					completed = event.ToolCall.ID
					if got := gjson.GetBytes(event.ToolCall.ExtraContent, "google.thought_signature").String(); got != "S1" {
						t.Fatalf("%s: completed with extra_content %s", name, event.ToolCall.ExtraContent)
					}
				}
			}
		}
		if got := strings.Count(out.String(), `"thought_signature":"S1"`); got != 1 || strings.Count(out.String(), `"extra_content"`) != 1 || completed != "call_a" {
			t.Fatalf("%s: signature sent %d times, completed %q:\n%s", name, got, completed, out.String())
		}
	}
}

// A call the public filter closes after the upstream died keeps the field.
func TestRepairedChatToolCallKeepsExtraContent(t *testing.T) {
	filter := NewChatUsageStreamFilter(1 << 20)
	out, err := filter.Push([]byte(extraContentChunk(
		`{"index":0,"id":"call_a","type":"function","extra_content":{"google":{"thought_signature":"S1"}},"function":{"name":"f","arguments":"{\"x\":1,\"y\":"}}`, "null")))
	if err != nil {
		t.Fatal(err)
	}
	end, err := filter.Finalize()
	if err != nil {
		t.Fatal(err)
	}
	repaired := string(out) + string(end)
	if !strings.Contains(repaired, `"finish_reason":"length"`) || strings.Count(repaired, `"thought_signature":"S1"`) != 1 {
		t.Fatalf("repaired stream lost the signature:\n%s", repaired)
	}
}

func TestRepairedChatToolCallKeepsFirstExtraContent(t *testing.T) {
	const signature = `{"google":{"thought_signature":"S1"}}`
	for _, tc := range []struct{ first, later string }{
		{signature, `{}`},
		{`{ }`, signature},
		{signature, `{"google":{"thought_signature":"S2"}}`},
	} {
		filter := NewChatUsageStreamFilter(1 << 20)
		first := extraContentChunk(
			`{"index":0,"id":"call_a","type":"function","extra_content":`+tc.first+`,"function":{"name":"f","arguments":"{\"x\":1,\"y\":"}}`, "null")
		later := extraContentChunk(`{"index":0,"extra_content":`+tc.later+`}`, "null")
		out, err := filter.Push([]byte(first + later))
		if err != nil {
			t.Fatal(err)
		}
		end, err := filter.Finalize()
		if err != nil {
			t.Fatal(err)
		}
		repaired := string(out) + string(end)
		if !strings.Contains(repaired, `"finish_reason":"length"`) || strings.Count(repaired, `"thought_signature":"S1"`) != 1 {
			t.Fatalf("repaired stream lost the first signature for %v:\n%s", tc, repaired)
		}
	}
}

// A request without the field reaches the backend with the bytes it always
// had, replayed from the client's body or rendered by the Router.
func TestChatRequestWithoutExtraContentKeepsItsBytes(t *testing.T) {
	body := chatHistoryWithCall("")
	request, envelope, _, err := (OpenAIChatCodec{}).DecodeRequest(body, llmprotocol.DefaultPolicy())
	if err != nil {
		t.Fatal(err)
	}
	replayed, err := NewBuiltinEngine().EncodeRequest(llmprotocol.OpenAIChatV1, request, envelope)
	if err != nil || string(replayed.Body) != string(body) {
		t.Fatalf("replayed body = %s, error = %v", replayed.Body, err)
	}
	request.Generation++
	rendered, err := NewBuiltinEngine().EncodeRequest(llmprotocol.OpenAIChatV1, request, envelope)
	const want = `{"model":"m","messages":[{"role":"user","content":"x"},{"role":"assistant","tool_calls":[{"id":"call_a","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","content":"ok","tool_call_id":"call_a"}]}`
	if err != nil || string(rendered.Body) != want {
		t.Fatalf("rendered body = %s, error = %v", rendered.Body, err)
	}
}
