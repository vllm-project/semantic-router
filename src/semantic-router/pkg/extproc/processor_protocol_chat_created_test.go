package extproc

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// Issue #9653: a Chat client of a Messages backend gets `created` on every
// chunk and on the buffered reply. Messages reports no creation time, so
// the Router supplies its own, as it already does for Responses clients.
func TestChatClientMessagesBackendCreated(t *testing.T) {
	ctx := &RequestContext{
		SourceFormat: llmprotocol.OpenAIChatV1, TargetFormat: llmprotocol.AnthropicMessagesV1,
		SemanticRequest: &llmprotocol.Request{},
	}
	engine := protocolcodec.NewBuiltinEngine()
	before := time.Now().Unix()

	stream, err := engine.NewStreamWithMutation(
		llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1,
		llmprotocol.StreamContext{Context: t.Context(), PublicModel: "m"},
		clientStreamMutation(ctx, llmprotocol.AnthropicMessagesV1))
	if err != nil {
		t.Fatal(err)
	}
	messagesSSE := "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"source-model\",\"content\":[],\"usage\":{\"input_tokens\":2,\"output_tokens\":0}}}\n\n" +
		"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n" +
		"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n" +
		"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n" +
		"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":1}}\n\n" +
		"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
	frames, _, _, err := stream.Push([]byte(messagesSSE))
	if err != nil {
		t.Fatal(err)
	}
	final, _, _, err := stream.Finalize(nil)
	if err != nil {
		t.Fatal(err)
	}
	frames = append(frames, final...)

	var created int64
	chunks := 0
	for _, frame := range frames {
		for _, line := range strings.Split(string(frame), "\n") {
			data, found := strings.CutPrefix(line, "data: ")
			if !found || data == "[DONE]" {
				continue
			}
			var chunk struct {
				Object  string `json:"object"`
				Created *int64 `json:"created"`
			}
			if unmarshalErr := json.Unmarshal([]byte(data), &chunk); unmarshalErr != nil {
				t.Fatalf("frame is not JSON: %v\n%s", unmarshalErr, data)
			}
			if chunk.Object != "chat.completion.chunk" {
				continue
			}
			chunks++
			if chunk.Created == nil || *chunk.Created < before {
				t.Fatalf("chunk created = %v, want Router time >= %d: %s", chunk.Created, before, data)
			}
			if created == 0 {
				created = *chunk.Created
			} else if *chunk.Created != created {
				t.Fatalf("chunk created changed mid-stream: %d then %d", created, *chunk.Created)
			}
		}
	}
	if chunks < 3 {
		t.Fatalf("only %d chat chunks", chunks)
	}

	buffered, err := engine.TranslateResponse(
		llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1,
		[]byte(`{"id":"msg_1","type":"message","role":"assistant","model":"source-model","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn","usage":{"input_tokens":2,"output_tokens":1}}`),
		clientResponseMutation(ctx, llmprotocol.AnthropicMessagesV1))
	if err != nil {
		t.Fatal(err)
	}
	var reply struct {
		Created int64 `json:"created"`
	}
	if err := json.Unmarshal(buffered.Body, &reply); err != nil {
		t.Fatal(err)
	}
	if reply.Created < before {
		t.Fatalf("buffered created = %d, want Router time >= %d: %s", reply.Created, before, buffered.Body)
	}
}

// A backend that reports its creation time keeps it; the Router time is
// only a fallback. Same-format Chat traffic needs no mutation at all.
func TestChatClientCreatedPreservesBackendTime(t *testing.T) {
	ctx := &RequestContext{
		SourceFormat: llmprotocol.OpenAIChatV1, TargetFormat: llmprotocol.OpenAIResponsesV1,
		SemanticRequest: &llmprotocol.Request{},
	}
	buffered, err := protocolcodec.NewBuiltinEngine().TranslateResponse(
		llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIChatV1,
		[]byte(`{"id":"resp_1","object":"response","created_at":100,"model":"source-model","status":"completed","output":[{"type":"message","id":"output_1","role":"assistant","status":"completed","content":[{"type":"output_text","text":"hello","annotations":[]}]}],"usage":{"input_tokens":2,"output_tokens":1,"total_tokens":3}}`),
		clientResponseMutation(ctx, llmprotocol.OpenAIResponsesV1))
	if err != nil {
		t.Fatal(err)
	}
	var reply struct {
		Created int64 `json:"created"`
	}
	if err := json.Unmarshal(buffered.Body, &reply); err != nil {
		t.Fatal(err)
	}
	if reply.Created != 100 {
		t.Fatalf("buffered created = %d, want backend created_at 100: %s", reply.Created, buffered.Body)
	}

	sameFormat := &RequestContext{
		SourceFormat: llmprotocol.OpenAIChatV1, TargetFormat: llmprotocol.OpenAIChatV1,
		SemanticRequest: &llmprotocol.Request{},
	}
	if mutation := clientStreamMutation(sameFormat, llmprotocol.OpenAIChatV1); mutation != nil {
		t.Fatal("same-format Chat stream mutation should be nil")
	}
	if mutation := clientResponseMutation(sameFormat, llmprotocol.OpenAIChatV1); mutation != nil {
		t.Fatal("same-format Chat response mutation should be nil")
	}
}
