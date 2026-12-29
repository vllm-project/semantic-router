package protocolcodec

import (
	"context"
	"fmt"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// benchmarkChatStreamBody builds a coalesced Chat stream: a first chunk that
// opens the answer, events-2 content deltas, a finish chunk and [DONE].
func benchmarkChatStreamBody(events int) []byte {
	head := []byte(`data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"role":"assistant","content":"x"},"finish_reason":null}]}` + "\n\n")
	mid := []byte(`data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"content":"x"},"finish_reason":null}]}` + "\n\n")
	tail := []byte(`data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\ndata: [DONE]\n\n")
	body := make([]byte, 0, len(head)+events*len(mid)+len(tail))
	body = append(body, head...)
	for i := 0; i < events-2; i++ {
		body = append(body, mid...)
	}
	return append(body, tail...)
}

// BenchmarkChatStreamDecodeCoalesced decodes a whole coalesced Chat stream in
// one Push. It covers chunk validation, event building and the Chat encoder.
func BenchmarkChatStreamDecodeCoalesced(b *testing.B) {
	engine := NewBuiltinEngine()
	for _, events := range []int{128, 512} {
		body := benchmarkChatStreamBody(events)
		b.Run(fmt.Sprintf("events=%d", events), func(b *testing.B) {
			b.SetBytes(int64(len(body)))
			b.ReportAllocs()
			for b.Loop() {
				stream, err := engine.NewStream(llmprotocol.OpenAIChatV1, llmprotocol.OpenAIChatV1, llmprotocol.StreamContext{
					Context: context.Background(), PublicModel: "public-model", ProviderModel: "provider-model",
				})
				if err != nil {
					b.Fatal(err)
				}
				if _, _, _, err := stream.Push(body); err != nil {
					b.Fatalf("push: %v", err)
				}
				if _, _, _, err := stream.Finalize(nil); err != nil {
					b.Fatalf("finalize: %v", err)
				}
			}
		})
	}
}
