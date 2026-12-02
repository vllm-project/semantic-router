package protocolcodec

import (
	"bytes"
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const mistralThinkingAndTextChatResponse = `{
  "id": "cmpl-mistral-1",
  "object": "chat.completion",
  "created": 1791279240,
  "model": "mistral-large-4-0",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "tool_calls": null,
        "content": [
          {
            "type": "thinking",
            "thinking": [
              {"type": "text", "text": "Let me calculate 2 + 2."}
            ]
          },
          {
            "type": "text",
            "text": "4"
          }
        ]
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 18,
    "total_tokens": 30
  }
}`

func TestOpenAIChatResponseDecodesMistralThinkingAndTextBlocks(t *testing.T) {
	engine := NewBuiltinEngine()

	response, envelope, _, err := engine.DecodeResponse(llmprotocol.OpenAIChatV1, []byte(mistralThinkingAndTextChatResponse))
	if err != nil {
		t.Fatalf("DecodeResponse() error = %v", err)
	}
	if !envelope.ResponseReencodeRequired {
		t.Fatal("ResponseReencodeRequired = false, want true so structured content is re-encoded canonically")
	}
	if len(response.Output) != 1 || len(response.Output[0].Content) != 2 {
		t.Fatalf("output = %+v, want 1 message with reasoning + text", response.Output)
	}
	reasoning := response.Output[0].Content[0]
	answer := response.Output[0].Content[1]
	if reasoning.Kind != llmprotocol.ContentReasoning || reasoning.Reasoning != llmprotocol.ReasoningScopeText || reasoning.Text != "Let me calculate 2 + 2." {
		t.Fatalf("reasoning block = %+v", reasoning)
	}
	if answer.Kind != llmprotocol.ContentText || answer.Text != "4" {
		t.Fatalf("answer block = %+v", answer)
	}

	translated, err := engine.TranslateResponse(
		llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, []byte(mistralThinkingAndTextChatResponse), nil,
	)
	if err != nil {
		t.Fatalf("TranslateResponse(chat->chat) error = %v", err)
	}
	var payload map[string]any
	if unmarshalErr := json.Unmarshal(translated.Body, &payload); unmarshalErr != nil {
		t.Fatalf("unmarshal translated body: %v\n%s", unmarshalErr, translated.Body)
	}
	choices, ok := payload["choices"].([]any)
	if !ok || len(choices) != 1 {
		t.Fatalf("choices = %#v, want 1 choice", payload["choices"])
	}
	message := choices[0].(map[string]any)["message"].(map[string]any)
	content, ok := message["content"].(string)
	if !ok || content != "4" {
		t.Fatalf("message.content = %#v, want plain string %q", message["content"], "4")
	}
	reasoningContent, ok := message["reasoning_content"].(string)
	if !ok || reasoningContent != "Let me calculate 2 + 2." {
		t.Fatalf("message.reasoning_content = %#v, want %q", message["reasoning_content"], "Let me calculate 2 + 2.")
	}
}

func TestOpenAIChatResponseMistralBlocksTranslateCrossFormat(t *testing.T) {
	engine := NewBuiltinEngine()

	t.Run("chat to responses", func(t *testing.T) {
		translated, err := engine.TranslateResponse(
			llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, []byte(mistralThinkingAndTextChatResponse), nil,
		)
		if err != nil {
			t.Fatalf("TranslateResponse(chat->responses) error = %v", err)
		}
		var payload struct {
			Output []struct {
				Type    string `json:"type"`
				Content []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"content"`
			} `json:"output"`
		}
		if unmarshalErr := json.Unmarshal(translated.Body, &payload); unmarshalErr != nil {
			t.Fatalf("unmarshal responses body: %v\n%s", unmarshalErr, translated.Body)
		}
		var sawReasoning, sawMessage bool
		for _, item := range payload.Output {
			if item.Type == "reasoning" && len(item.Content) == 1 && item.Content[0].Text == "Let me calculate 2 + 2." {
				sawReasoning = true
			}
			if item.Type == "message" && len(item.Content) == 1 && item.Content[0].Type == "output_text" && item.Content[0].Text == "4" {
				sawMessage = true
			}
		}
		if !sawReasoning || !sawMessage {
			t.Fatalf("responses output missing separated reasoning/message: %s", translated.Body)
		}
	})

	t.Run("chat to anthropic", func(t *testing.T) {
		translated, err := engine.TranslateResponse(
			llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, []byte(mistralThinkingAndTextChatResponse), nil,
		)
		if err != nil {
			t.Fatalf("TranslateResponse(chat->anthropic) error = %v", err)
		}
		var payload struct {
			Content []struct {
				Type     string `json:"type"`
				Thinking string `json:"thinking"`
				Text     string `json:"text"`
			} `json:"content"`
		}
		if unmarshalErr := json.Unmarshal(translated.Body, &payload); unmarshalErr != nil {
			t.Fatalf("unmarshal anthropic body: %v\n%s", unmarshalErr, translated.Body)
		}
		if len(payload.Content) != 2 ||
			payload.Content[0].Type != "thinking" || payload.Content[0].Thinking != "Let me calculate 2 + 2." ||
			payload.Content[1].Type != "text" || payload.Content[1].Text != "4" {
			t.Fatalf("anthropic content = %+v, want separated thinking + text", payload.Content)
		}
	})
}

func TestOpenAIChatResponseMistralBlockEdgeCases(t *testing.T) {
	engine := NewBuiltinEngine()

	t.Run("closed thinking with multiple chunks coalesces cleanly", func(t *testing.T) {
		body := []byte(`{
			"id":"cmpl-2","object":"chat.completion","created":1,"model":"mistral-large-4-0",
			"choices":[{
				"index":0,"finish_reason":"stop",
				"message":{
					"role":"assistant",
					"content":[
						{"type":"thinking","closed":true,"thinking":[{"type":"text","text":"Step 1. "},{"type":"text","text":"Step 2."}]},
						{"type":"text","text":"Final "},
						{"type":"text","text":"answer."}
					]
				}
			}]
		}`)
		translated, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body, nil)
		if err != nil {
			t.Fatalf("TranslateResponse() error = %v", err)
		}
		var payload map[string]any
		if unmarshalErr := json.Unmarshal(translated.Body, &payload); unmarshalErr != nil {
			t.Fatal(unmarshalErr)
		}
		message := payload["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
		if got, ok := message["content"].(string); !ok || got != "Final answer." {
			t.Fatalf("content = %#v, want coalesced string %q", message["content"], "Final answer.")
		}
		if got, ok := message["reasoning_content"].(string); !ok || got != "Step 1. Step 2." {
			t.Fatalf("reasoning_content = %#v, want coalesced string %q", message["reasoning_content"], "Step 1. Step 2.")
		}
	})

	t.Run("thinking with tool_calls and no final text", func(t *testing.T) {
		body := []byte(`{
			"id":"cmpl-3","object":"chat.completion","created":1,"model":"mistral-large-4-0",
			"choices":[{
				"index":0,"finish_reason":"tool_calls",
				"message":{
					"role":"assistant",
					"content":[{"type":"thinking","thinking":[{"type":"text","text":"Call weather tool."}]}],
					"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]
				}
			}]
		}`)
		translated, err := engine.TranslateResponse(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, body, nil)
		if err != nil {
			t.Fatalf("TranslateResponse() error = %v", err)
		}
		var payload map[string]any
		if unmarshalErr := json.Unmarshal(translated.Body, &payload); unmarshalErr != nil {
			t.Fatal(unmarshalErr)
		}
		message := payload["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
		if got, ok := message["reasoning_content"].(string); !ok || got != "Call weather tool." {
			t.Fatalf("reasoning_content = %#v, want %q", message["reasoning_content"], "Call weather tool.")
		}
		if _, hasContent := message["content"]; hasContent {
			t.Fatalf("unexpected content field when only thinking + tool_calls returned: %#v", message["content"])
		}
		if calls, ok := message["tool_calls"].([]any); !ok || len(calls) != 1 {
			t.Fatalf("tool_calls = %#v, want 1 tool call", message["tool_calls"])
		}
	})

	t.Run("plain string response stays unrewritten", func(t *testing.T) {
		body := []byte(`{"id":"cmpl-4","object":"chat.completion","created":1,"model":"mistral-large-4-0","choices":[{"index":0,"message":{"role":"assistant","content":"4"},"finish_reason":"stop"}]}`)
		_, envelope, _, err := engine.DecodeResponse(llmprotocol.OpenAIChatV1, body)
		if err != nil {
			t.Fatalf("DecodeResponse() error = %v", err)
		}
		if envelope.ResponseReencodeRequired {
			t.Fatal("ResponseReencodeRequired = true for plain string content, want false")
		}
	})

	t.Run("unanticipated metadata field inside thinking block tolerated in runtime and rejected in conformance", func(t *testing.T) {
		body := []byte(`{
			"id":"cmpl-5","object":"chat.completion","created":1,"model":"mistral-large-4-0",
			"choices":[{
				"index":0,"finish_reason":"stop",
				"message":{
					"role":"assistant",
					"content":[
						{"type":"thinking","signature":"opaque","thinking":[{"type":"text","text":"Check."}]},
						{"type":"text","text":"Done."}
					]
				}
			}]
		}`)
		if _, _, _, err := engine.DecodeResponse(llmprotocol.OpenAIChatV1, body); err != nil {
			t.Fatalf("runtime DecodeResponse() rejected extra thinking metadata: %v", err)
		}
		_, _, _, err := conformanceEngine().DecodeResponse(llmprotocol.OpenAIChatV1, body)
		assertProtocolError(t, err, llmprotocol.ErrorUpstreamUnavailable, "invalid_response_content")
	})
}

func TestOpenAIChatResponseMistralBlocksStayStrict(t *testing.T) {
	engine := NewBuiltinEngine()
	tests := []struct {
		name    string
		content string
	}{
		{name: "text-only array without thinking", content: `[{"type":"text","text":"hello"}]`},
		{name: "empty array", content: `[]`},
		{name: "non-object element", content: `["hello"]`},
		{name: "unknown outer block type", content: `[{"type":"thinking","thinking":[{"type":"text","text":"a"}]},{"type":"image_url"}]`},
		{name: "non-text inner thinking part", content: `[{"type":"thinking","thinking":[{"type":"reference","text":"a"}]}]`},
		{name: "inner thinking part missing text", content: `[{"type":"thinking","thinking":[{"type":"text"}]}]`},
		{name: "thinking block missing thinking array", content: `[{"type":"thinking"}]`},
		{name: "thinking block with text field", content: `[{"type":"thinking","thinking":[{"type":"text","text":"a"}],"text":"bad"}]`},
		{name: "text block missing text", content: `[{"type":"thinking","thinking":[{"type":"text","text":"a"}]},{"type":"text"}]`},
		{name: "text block with closed flag", content: `[{"type":"thinking","thinking":[{"type":"text","text":"a"}]},{"type":"text","text":"ok","closed":true}]`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			body := []byte(`{"id":"cmpl-bad","object":"chat.completion","created":1,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":` + tc.content + `},"finish_reason":"stop"}]}`)
			_, _, _, err := engine.DecodeResponse(llmprotocol.OpenAIChatV1, body)
			assertProtocolError(t, err, llmprotocol.ErrorUpstreamUnavailable, "invalid_response_content")
		})
	}

	t.Run("content block limit enforced", func(t *testing.T) {
		policy := llmprotocol.DefaultPolicy()
		policy.Limits.ContentBlocks = 1
		limitedEngine, err := NewEngine(NewBuiltinRegistry(), policy)
		if err != nil {
			t.Fatal(err)
		}
		_, _, _, err = limitedEngine.DecodeResponse(llmprotocol.OpenAIChatV1, []byte(mistralThinkingAndTextChatResponse))
		assertProtocolError(t, err, llmprotocol.ErrorUpstreamUnavailable, "content_blocks_limit")
	})
}

const mistralThinkingAndTextChatStream = "" +
	`data: {"id":"cmpl-stream-1","object":"chat.completion.chunk","created":1791279240,"model":"mistral-large-4-0","choices":[{"index":0,"delta":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"Step 1. "}]}]},"finish_reason":null}]}` + "\n\n" +
	`data: {"id":"cmpl-stream-1","object":"chat.completion.chunk","created":1791279240,"model":"mistral-large-4-0","choices":[{"index":0,"delta":{"content":[{"type":"thinking","closed":true,"thinking":[{"type":"text","text":"Step 2."}]},{"type":"text","text":"Final "}]},"finish_reason":null}]}` + "\n\n" +
	`data: {"id":"cmpl-stream-1","object":"chat.completion.chunk","created":1791279240,"model":"mistral-large-4-0","choices":[{"index":0,"delta":{"content":[{"type":"thinking","closed":true,"thinking":[]}]},"finish_reason":null}]}` + "\n\n" +
	`data: {"id":"cmpl-stream-1","object":"chat.completion.chunk","created":1791279240,"model":"mistral-large-4-0","choices":[{"index":0,"delta":{"content":"answer."},"finish_reason":null}]}` + "\n\n" +
	`data: {"id":"cmpl-stream-1","object":"chat.completion.chunk","created":1791279240,"model":"mistral-large-4-0","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n" +
	"data: [DONE]\n\n"

func collectSSEDataPayloads(t *testing.T, sseBody string) []map[string]any {
	t.Helper()
	var payloads []map[string]any
	for _, line := range strings.Split(sseBody, "\n") {
		raw, ok := strings.CutPrefix(line, "data:")
		raw = strings.TrimSpace(raw)
		if !ok || raw == "" || raw == "[DONE]" {
			continue
		}
		var payload map[string]any
		if unmarshalErr := json.Unmarshal([]byte(raw), &payload); unmarshalErr != nil {
			t.Fatalf("unmarshal SSE frame %q: %v", raw, unmarshalErr)
		}
		payloads = append(payloads, payload)
	}
	return payloads
}

func assertChatSSECollectedText(t *testing.T, sseBody, wantReasoning, wantContent string) {
	t.Helper()
	if strings.Contains(sseBody, `"type":"thinking"`) {
		t.Fatalf("client Chat SSE leaked raw thinking block array:\n%s", sseBody)
	}
	var gotReasoning, gotContent strings.Builder
	for _, payload := range collectSSEDataPayloads(t, sseBody) {
		choices, _ := payload["choices"].([]any)
		if len(choices) == 0 {
			continue
		}
		delta, _ := choices[0].(map[string]any)["delta"].(map[string]any)
		if r, ok := delta["reasoning_content"].(string); ok {
			gotReasoning.WriteString(r)
		}
		if c, exists := delta["content"]; exists && c != nil {
			text, ok := c.(string)
			if !ok {
				t.Fatalf("delta.content = %#v, want plain string", c)
			}
			gotContent.WriteString(text)
		}
	}
	if gotReasoning.String() != wantReasoning {
		t.Fatalf("reasoning_content = %q, want %q", gotReasoning.String(), wantReasoning)
	}
	if gotContent.String() != wantContent {
		t.Fatalf("content = %q, want %q", gotContent.String(), wantContent)
	}
}

func TestOpenAIChatStreamDecodesMistralThinkingAndTextDeltas(t *testing.T) {
	engine := NewBuiltinEngine()

	t.Run("chat to chat stream engine", func(t *testing.T) {
		stream, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{
			Context: context.Background(), PublicModel: "routed",
		})
		if err != nil {
			t.Fatal(err)
		}
		frames, _, _, pushErr := stream.Push([]byte(mistralThinkingAndTextChatStream))
		if pushErr != nil {
			t.Fatalf("stream.Push() error = %v", pushErr)
		}
		endFrames, _, _, endErr := stream.Finalize(nil)
		if endErr != nil {
			t.Fatalf("stream.Finalize() error = %v", endErr)
		}
		body := string(bytes.Join(frames, nil)) + string(bytes.Join(endFrames, nil))
		assertChatSSECollectedText(t, body, "Step 1. Step 2.", "Final answer.")
	})

	t.Run("public chat stream filter normalizes same-format chat stream", func(t *testing.T) {
		filter := engine.NewChatPublicStreamFilter(false)
		filter.SetPublicModel("routed")
		out, pushErr := filter.Push([]byte(mistralThinkingAndTextChatStream))
		if pushErr != nil {
			t.Fatalf("filter.Push() error = %v", pushErr)
		}
		endOut, endErr := filter.Finalize()
		if endErr != nil {
			t.Fatalf("filter.Finalize() error = %v", endErr)
		}
		assertChatSSECollectedText(t, string(out)+string(endOut), "Step 1. Step 2.", "Final answer.")
	})

	t.Run("chat to responses stream", func(t *testing.T) {
		stream, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.StreamContext{
			Context: context.Background(), PublicModel: "routed",
		})
		if err != nil {
			t.Fatal(err)
		}
		frames, _, _, pushErr := stream.Push([]byte(mistralThinkingAndTextChatStream))
		if pushErr != nil {
			t.Fatalf("stream.Push() error = %v", pushErr)
		}
		endFrames, _, _, endErr := stream.Finalize(nil)
		if endErr != nil {
			t.Fatalf("stream.Finalize() error = %v", endErr)
		}
		body := string(bytes.Join(frames, nil)) + string(bytes.Join(endFrames, nil))
		var gotReasoning, gotAnswer strings.Builder
		for _, payload := range collectSSEDataPayloads(t, body) {
			switch payload["type"] {
			case "response.reasoning_text.delta":
				delta, _ := payload["delta"].(string)
				gotReasoning.WriteString(delta)
			case "response.output_text.delta":
				delta, _ := payload["delta"].(string)
				gotAnswer.WriteString(delta)
			}
		}
		if gotReasoning.String() != "Step 1. Step 2." || gotAnswer.String() != "Final answer." {
			t.Fatalf("responses stream got reasoning=%q answer=%q", gotReasoning.String(), gotAnswer.String())
		}
	})

	t.Run("chat to anthropic stream", func(t *testing.T) {
		stream, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.AnthropicMessagesV1, llmprotocol.StreamContext{
			Context: context.Background(), PublicModel: "routed",
		})
		if err != nil {
			t.Fatal(err)
		}
		frames, _, _, pushErr := stream.Push([]byte(mistralThinkingAndTextChatStream))
		if pushErr != nil {
			t.Fatalf("stream.Push() error = %v", pushErr)
		}
		endFrames, _, _, endErr := stream.Finalize(nil)
		if endErr != nil {
			t.Fatalf("stream.Finalize() error = %v", endErr)
		}
		body := string(bytes.Join(frames, nil)) + string(bytes.Join(endFrames, nil))
		var gotReasoning, gotAnswer strings.Builder
		for _, payload := range collectSSEDataPayloads(t, body) {
			if payload["type"] != "content_block_delta" {
				continue
			}
			delta, _ := payload["delta"].(map[string]any)
			switch delta["type"] {
			case "thinking_delta":
				thinking, _ := delta["thinking"].(string)
				gotReasoning.WriteString(thinking)
			case "text_delta":
				text, _ := delta["text"].(string)
				gotAnswer.WriteString(text)
			}
		}
		if gotReasoning.String() != "Step 1. Step 2." || gotAnswer.String() != "Final answer." {
			t.Fatalf("anthropic stream got reasoning=%q answer=%q", gotReasoning.String(), gotAnswer.String())
		}
	})

	t.Run("text-only block array chunk after thinking reaches Chat, Responses, and public filter", func(t *testing.T) {
		streamPayloads := "" +
			`data: {"id":"cmpl-stream-text-list","object":"chat.completion.chunk","created":1791279240,"model":"mistral-large-4-0","choices":[{"index":0,"delta":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"Compute 2 + 2."}]}]},"finish_reason":null}]}` + "\n\n" +
			`data: {"id":"cmpl-stream-text-list","object":"chat.completion.chunk","created":1791279240,"model":"mistral-large-4-0","choices":[{"index":0,"delta":{"content":[{"type":"text","text":"4"}]},"finish_reason":"stop"}]}` + "\n\n" +
			"data: [DONE]\n\n"

		chatStream, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{
			Context: context.Background(), PublicModel: "routed",
		})
		if err != nil {
			t.Fatal(err)
		}
		frames, _, _, pushErr := chatStream.Push([]byte(streamPayloads))
		if pushErr != nil {
			t.Fatalf("chatStream.Push() error = %v", pushErr)
		}
		endFrames, _, _, endErr := chatStream.Finalize(nil)
		if endErr != nil {
			t.Fatalf("chatStream.Finalize() error = %v", endErr)
		}
		assertChatSSECollectedText(t, string(bytes.Join(frames, nil))+string(bytes.Join(endFrames, nil)), "Compute 2 + 2.", "4")

		filter := engine.NewChatPublicStreamFilter(false)
		filter.SetPublicModel("routed")
		out, filterPushErr := filter.Push([]byte(streamPayloads))
		if filterPushErr != nil {
			t.Fatalf("filter.Push() error = %v", filterPushErr)
		}
		endOut, filterEndErr := filter.Finalize()
		if filterEndErr != nil {
			t.Fatalf("filter.Finalize() error = %v", filterEndErr)
		}
		assertChatSSECollectedText(t, string(out)+string(endOut), "Compute 2 + 2.", "4")

		respStream, respErr := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.StreamContext{
			Context: context.Background(), PublicModel: "routed",
		})
		if respErr != nil {
			t.Fatal(respErr)
		}
		respFrames, _, _, respPushErr := respStream.Push([]byte(streamPayloads))
		if respPushErr != nil {
			t.Fatalf("respStream.Push() error = %v", respPushErr)
		}
		respEndFrames, _, _, respEndErr := respStream.Finalize(nil)
		if respEndErr != nil {
			t.Fatalf("respStream.Finalize() error = %v", respEndErr)
		}
		respBody := string(bytes.Join(respFrames, nil)) + string(bytes.Join(respEndFrames, nil))
		var gotReasoning, gotAnswer strings.Builder
		for _, payload := range collectSSEDataPayloads(t, respBody) {
			switch payload["type"] {
			case "response.reasoning_text.delta":
				delta, _ := payload["delta"].(string)
				gotReasoning.WriteString(delta)
			case "response.output_text.delta":
				delta, _ := payload["delta"].(string)
				gotAnswer.WriteString(delta)
			}
		}
		if gotReasoning.String() != "Compute 2 + 2." || gotAnswer.String() != "4" {
			t.Fatalf("responses stream got reasoning=%q answer=%q", gotReasoning.String(), gotAnswer.String())
		}
	})

	t.Run("malformed delta.content arrays and scalars stay rejected", func(t *testing.T) {
		for _, tc := range []struct {
			name    string
			content string
		}{
			{name: "empty array", content: `[]`},
			{name: "unknown block type", content: `[{"type":"image_url"}]`},
			{name: "malformed thinking block", content: `[{"type":"thinking"}]`},
			{name: "scalar number", content: `123`},
		} {
			t.Run(tc.name, func(t *testing.T) {
				stream, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{
					Context: context.Background(), PublicModel: "routed",
				})
				if err != nil {
					t.Fatal(err)
				}
				frame := []byte(`data: {"id":"cmpl-bad","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":` + tc.content + `},"finish_reason":null}]}` + "\n\n")
				_, _, _, pushErr := stream.Push(frame)
				assertProtocolError(t, pushErr, llmprotocol.ErrorUpstreamUnavailable, "invalid_response_content")
			})
		}
	})
}
