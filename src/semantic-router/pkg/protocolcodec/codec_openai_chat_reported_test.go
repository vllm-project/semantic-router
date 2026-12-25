package protocolcodec

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// An OpenRouter reply's model and provider reach the Router's own record of
// the reply, buffered or streamed, whatever model name the client reads. A
// reply that names no provider, or a name longer than a model's, reports
// none.
func TestOpenRouterReplyReportsWhoAnsweredToTheRouter(t *testing.T) {
	want := llmprotocol.ReportedIdentity{Model: "openai/gpt-4.1-nano", Provider: "OpenAI"}
	body := string(openRouterFixture(t, "openrouter-chat-response-in.json"))
	for name, check := range map[string]struct {
		body string
		want llmprotocol.ReportedIdentity
	}{
		"reported":           {body, want},
		"no provider":        {strings.Replace(body, `"provider": "OpenAI",`, "", 1), llmprotocol.ReportedIdentity{Model: want.Model}},
		"oversized provider": {strings.Replace(body, `"OpenAI"`, `"`+strings.Repeat("p", 2048)+`"`, 1), llmprotocol.ReportedIdentity{Model: want.Model}},
	} {
		t.Run(name, func(t *testing.T) {
			result, err := NewBuiltinEngine().TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, []byte(check.body), nil)
			if err != nil {
				t.Fatal(err)
			}
			if result.Response.Reported != check.want {
				t.Fatalf("reported = %+v, want %+v", result.Response.Reported, check.want)
			}
		})
	}

	var fixture struct {
		Chunks []json.RawMessage `json:"chunks"`
	}
	if err := json.Unmarshal(openRouterFixture(t, "openrouter-chat-stream-in.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1,
		llmprotocol.StreamContext{Context: context.Background(), PublicModel: "public-model"})
	if err != nil {
		t.Fatal(err)
	}
	var events []llmprotocol.Event
	for _, chunk := range fixture.Chunks {
		var compact bytes.Buffer
		if err := json.Compact(&compact, chunk); err != nil {
			t.Fatal(err)
		}
		_, pushed, _, pushErr := stream.Push(append(append([]byte("data: "), compact.Bytes()...), "\n\n"...))
		if pushErr != nil {
			t.Fatal(pushErr)
		}
		events = append(events, pushed...)
	}
	if len(events) == 0 {
		t.Fatal("the stream decoded no events")
	}
	for _, event := range events {
		if event.Model != "public-model" || event.Reported != want {
			t.Fatalf("%s event names %q and reports %+v, want public-model and %+v", event.Type, event.Model, event.Reported, want)
		}
	}
}
