package protocolcodec

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const twoTextBlockMessagesReply = `{"id":"msg_1","type":"message","role":"assistant","model":"claude","content":[{"type":"text","text":"The capital is "},{"type":"text","text":"Paris."}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":5}}`

// messagesReply is a Messages reply with the given content blocks.
func messagesReply(content, stopReason string) string {
	return `{"id":"msg_1","type":"message","role":"assistant","model":"claude","content":[` + content +
		`],"stop_reason":"` + stopReason + `","stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":5}}`
}

type responsesReplyItem struct {
	text       string
	cited      bool
	start, end int
}

// responsesReply is a Responses reply with one message item for each text; a
// cited text carries a url_citation over the given code points of that text.
func responsesReply(items ...responsesReplyItem) string {
	output := make([]string, 0, len(items))
	for index, item := range items {
		annotations := ""
		if item.cited {
			annotations = fmt.Sprintf(`{"type":"url_citation","url":"https://example.com","title":"site","start_index":%d,"end_index":%d}`, item.start, item.end)
		}
		text, _ := json.Marshal(item.text)
		output = append(output, fmt.Sprintf(`{"type":"message","id":"msg_%d","role":"assistant","status":"completed","content":[{"type":"output_text","text":%s,"annotations":[%s]}]}`,
			index+1, text, annotations))
	}
	return `{"id":"resp_5","object":"response","created_at":1700000000,"model":"m","status":"completed","output":[` + strings.Join(output, ",") +
		`],"usage":{"input_tokens":10,"output_tokens":2,"total_tokens":12}}`
}

type chatReplyMessage struct {
	Content     json.RawMessage   `json:"content"`
	ToolCalls   []json.RawMessage `json:"tool_calls"`
	Annotations []struct {
		URLCitation struct {
			StartIndex int `json:"start_index"`
			EndIndex   int `json:"end_index"`
		} `json:"url_citation"`
	} `json:"annotations"`
}

// chatReplyMessages returns the message of every choice of a Chat Completions body.
func chatReplyMessages(t *testing.T, body []byte) []chatReplyMessage {
	t.Helper()
	var wire struct {
		Choices []struct {
			Message chatReplyMessage `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &wire); err != nil || len(wire.Choices) == 0 {
		t.Fatalf("chat completion = %s (%v)", body, err)
	}
	messages := make([]chatReplyMessage, 0, len(wire.Choices))
	for _, choice := range wire.Choices {
		messages = append(messages, choice.Message)
	}
	return messages
}

// A Chat Completions response message carries its text as one string. A reply
// in several text blocks, as a Messages or a Responses backend can send one,
// reaches a Chat client as that string, which the Chat decoder also accepts.
// Citations keep pointing at their own text in the joined string.
func TestChatResponseTextBlocksEncodeAsOneString(t *testing.T) {
	engine := NewBuiltinEngine()
	for _, test := range []struct {
		name      string
		source    llmprotocol.WireFormat
		body      string
		want      string
		calls     int
		citations [][2]int
	}{
		{name: "messages answer in two text blocks", source: llmprotocol.AnthropicMessagesV1, body: twoTextBlockMessagesReply, want: "The capital is Paris."},
		{
			name: "messages text around a tool call", source: llmprotocol.AnthropicMessagesV1,
			body: messagesReply(`{"type":"text","text":"A"},{"type":"tool_use","id":"toolu_1","name":"f","input":{}},{"type":"text","text":"B"}`, "tool_use"),
			want: "AB", calls: 1,
		},
		{
			name: "messages empty text block", source: llmprotocol.AnthropicMessagesV1,
			body: messagesReply(`{"type":"text","text":""},{"type":"text","text":"B"}`, "end_turn"), want: "B",
		},
		{
			name: "messages answer in one text block", source: llmprotocol.AnthropicMessagesV1,
			body: messagesReply(`{"type":"text","text":"The capital is Paris."}`, "end_turn"), want: "The capital is Paris.",
		},
		{
			name: "responses answer in two message items", source: llmprotocol.OpenAIResponsesV1,
			body: responsesReply(responsesReplyItem{text: "A"}, responsesReplyItem{text: "B"}), want: "AB",
		},
		{
			name: "responses cited text then plain text", source: llmprotocol.OpenAIResponsesV1,
			body: responsesReply(responsesReplyItem{text: "Paris", cited: true, end: 5}, responsesReplyItem{text: " is the capital."}),
			want: "Paris is the capital.", citations: [][2]int{{0, 5}},
		},
		{
			name: "responses plain text then cited text", source: llmprotocol.OpenAIResponsesV1,
			body: responsesReply(responsesReplyItem{text: "Café: "}, responsesReplyItem{text: "Paris", cited: true, end: 5}),
			want: "Café: Paris", citations: [][2]int{{6, 11}},
		},
		{
			name: "responses text outside the basic plane then cited text", source: llmprotocol.OpenAIResponsesV1,
			body: responsesReply(responsesReplyItem{text: "😀 "}, responsesReplyItem{text: "Paris", cited: true, end: 5}),
			want: "😀 Paris", citations: [][2]int{{2, 7}},
		},
		{
			name: "responses two cited texts", source: llmprotocol.OpenAIResponsesV1,
			body: responsesReply(responsesReplyItem{text: "Paris", cited: true, end: 5}, responsesReplyItem{text: " and Rome", cited: true, start: 5, end: 9}),
			want: "Paris and Rome", citations: [][2]int{{0, 5}, {10, 14}},
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			translated, err := engine.TranslateResponse(test.source, llmprotocol.OpenAIChatV1, []byte(test.body), nil)
			if err != nil {
				t.Fatal(err)
			}
			message := chatReplyMessages(t, translated.Body)[0]
			want, _ := json.Marshal(test.want)
			if string(message.Content) != string(want) || len(message.ToolCalls) != test.calls {
				t.Fatalf("message.content = %s with %d tool calls, want %s with %d", message.Content, len(message.ToolCalls), want, test.calls)
			}
			var citations [][2]int
			for _, annotation := range message.Annotations {
				citations = append(citations, [2]int{annotation.URLCitation.StartIndex, annotation.URLCitation.EndIndex})
			}
			if !slices.Equal(citations, test.citations) {
				t.Fatalf("citation offsets = %v, want %v in %s", citations, test.citations, translated.Body)
			}
			if _, _, _, err := engine.DecodeResponse(llmprotocol.OpenAIChatV1, translated.Body); err != nil {
				t.Fatalf("the Chat decoder refuses the reply the Chat encoder wrote: %v\n%s", err, translated.Body)
			}
		})
	}
}

// Every choice of a reply is one message, so each one's text is joined.
func TestChatResponseTextBlocksJoinInEveryChoice(t *testing.T) {
	engine := NewBuiltinEngine()
	translated, err := engine.TranslateResponse(llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, []byte(twoTextBlockMessagesReply),
		func(response *llmprotocol.Response) error {
			response.Alternatives = append(response.Alternatives, []llmprotocol.OutputItem{{
				ID:   "msg_2",
				Role: llmprotocol.RoleAssistant,
				Content: []llmprotocol.Content{
					{Kind: llmprotocol.ContentText, Text: "It is "},
					{Kind: llmprotocol.ContentText, Text: "Paris."},
				},
			}})
			return nil
		})
	if err != nil {
		t.Fatal(err)
	}
	messages := chatReplyMessages(t, translated.Body)
	if len(messages) != 2 || string(messages[0].Content) != `"The capital is Paris."` || string(messages[1].Content) != `"It is Paris."` {
		t.Fatalf("choices = %s", translated.Body)
	}
	if _, _, _, err := engine.DecodeResponse(llmprotocol.OpenAIChatV1, translated.Body); err != nil {
		t.Fatalf("the Chat decoder refuses the reply the Chat encoder wrote: %v\n%s", err, translated.Body)
	}
}

// The buffered reply carries the text the streamed reply's deltas add up to.
func TestChatResponseTextBlocksMatchTheStreamedText(t *testing.T) {
	engine := NewBuiltinEngine()
	stream, err := engine.NewStream(llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1,
		llmprotocol.StreamContext{Context: context.Background(), PublicModel: "claude"})
	if err != nil {
		t.Fatal(err)
	}
	var frames [][]byte
	for _, frame := range []string{
		"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":1}}}\n\n",
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"The capital is \"}}\n\n",
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Paris.\"}}\n\n",
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":5}}\n\n",
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
	} {
		output, _, _, pushErr := stream.Push([]byte(frame))
		if pushErr != nil {
			t.Fatal(pushErr)
		}
		frames = append(frames, output...)
	}
	final, _, _, err := stream.Finalize(nil)
	if err != nil {
		t.Fatal(err)
	}
	const streamed = "The capital is Paris."
	assertChatSSECollectedText(t, string(bytes.Join(append(frames, final...), nil)), "", streamed)

	buffered, err := engine.TranslateResponse(llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, []byte(twoTextBlockMessagesReply), nil)
	if err != nil {
		t.Fatal(err)
	}
	if content := string(chatReplyMessages(t, buffered.Body)[0].Content); content != `"`+streamed+`"` {
		t.Fatalf("buffered message.content = %s, streamed deltas add up to %q", content, streamed)
	}
}
