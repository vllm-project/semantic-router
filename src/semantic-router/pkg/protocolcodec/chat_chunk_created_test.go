package protocolcodec

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// Issue #9653: every chat.completion.chunk carries `created`, the same
// value on each chunk of one stream. A Responses backend reports
// created_at (100 in the fixtures); the Chat encoder must not drop it.
func TestChatChunksCarryBackendCreated(t *testing.T) {
	includeUsage := true
	for _, fixture := range []struct {
		name string
		body []byte
	}{
		{name: "text", body: streamFixture(llmprotocol.OpenAIResponsesV1)},
		{name: "tool", body: toolStreamFixture(llmprotocol.OpenAIResponsesV1)},
	} {
		t.Run(fixture.name, func(t *testing.T) {
			stream, err := NewBuiltinEngine().NewStream(
				llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIChatV1,
				llmprotocol.StreamContext{
					Context: context.Background(), PublicModel: "m",
					Options: llmprotocol.StreamOptions{IncludeUsage: &includeUsage},
				})
			if err != nil {
				t.Fatal(err)
			}
			frames, _, _, err := stream.Push(fixture.body)
			if err != nil {
				t.Fatal(err)
			}
			final, _, _, err := stream.Finalize(nil)
			if err != nil {
				t.Fatal(err)
			}
			frames = append(frames, final...)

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
					if err := json.Unmarshal([]byte(data), &chunk); err != nil {
						t.Fatalf("frame is not JSON: %v\n%s", err, data)
					}
					if chunk.Object != "chat.completion.chunk" {
						continue
					}
					chunks++
					if chunk.Created == nil {
						t.Fatalf("chunk without created: %s", data)
					}
					if *chunk.Created != 100 {
						t.Fatalf("chunk created = %d, want backend created_at 100: %s", *chunk.Created, data)
					}
				}
			}
			if chunks < 3 {
				t.Fatalf("only %d chat chunks in %d frames", chunks, len(frames))
			}
		})
	}
}
