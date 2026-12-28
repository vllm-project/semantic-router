package protocolcodec

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func pushStreamInChunks(
	engine *Engine,
	source, target llmprotocol.WireFormat,
	payload []byte,
	chunkSize int,
) ([]byte, error) {
	stream, err := engine.NewStream(source, target, llmprotocol.StreamContext{
		Context: context.Background(), PublicModel: "public-model", ProviderModel: "provider-model",
	})
	if err != nil {
		return nil, err
	}
	var output []byte
	for offset := 0; offset < len(payload); offset += chunkSize {
		frames, _, _, pushErr := stream.Push(payload[offset:min(offset+chunkSize, len(payload))])
		output = append(output, bytes.Join(frames, nil)...)
		if pushErr != nil {
			return output, pushErr
		}
	}
	frames, _, _, finalErr := stream.Finalize(nil)
	output = append(output, bytes.Join(frames, nil)...)
	return output, finalErr
}

// Every source decoder must produce the same events when its stream is split
// into small reads.
func TestStreamDecodersAgreeAcrossChunkSizes(t *testing.T) {
	engine := NewBuiltinEngine()
	for _, format := range builtinFormats {
		t.Run(string(format), func(t *testing.T) {
			payload := streamFixture(format)
			want, err := pushStreamInChunks(engine, format, format, payload, len(payload))
			if err != nil {
				t.Fatal(err)
			}
			for _, size := range []int{1, 7, 64} {
				got, err := pushStreamInChunks(engine, format, format, payload, size)
				if err != nil {
					t.Fatalf("chunk size %d: %v", size, err)
				}
				if !bytes.Equal(got, want) {
					t.Fatalf("chunk size %d changed the encoded output", size)
				}
			}
		})
	}
}

// A large Chat event delivered in small transport chunks must decode exactly
// like the same event delivered whole, for every target encoding.
func TestLargeChatEventDeliveredInSmallChunksToEveryTarget(t *testing.T) {
	engine := NewBuiltinEngine()
	content := strings.Repeat("x", 128<<10)
	payload := []byte(fmt.Sprintf(
		"data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"provider-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":%q},\"finish_reason\":null}]}\n\n"+
			"data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"provider-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"+
			"data: [DONE]\n\n", content))
	for _, target := range builtinFormats {
		t.Run(string(target), func(t *testing.T) {
			want, err := pushStreamInChunks(engine, llmprotocol.OpenAIChatV1, target, payload, len(payload))
			if err != nil {
				t.Fatal(err)
			}
			got, err := pushStreamInChunks(engine, llmprotocol.OpenAIChatV1, target, payload, 256)
			if err != nil {
				t.Fatalf("small chunks: %v", err)
			}
			if !bytes.Equal(got, want) {
				t.Fatalf("small chunks changed the encoded output")
			}
		})
	}
}

// The same-format Chat public stream filter frames the same large event
// identically regardless of where the transport splits it.
func TestChatPublicStreamFilterLargeEventAcrossChunks(t *testing.T) {
	content := strings.Repeat("x", 128<<10)
	payload := []byte(fmt.Sprintf(
		"data: {\"id\":\"c\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":%q},\"finish_reason\":null}]}\n\n"+
			"data: [DONE]\n\n", content))
	run := func(size int) []byte {
		filter := NewChatPublicStreamFilter(llmprotocol.DefaultPolicy().Limits.SSEFrameBytes, true, llmprotocol.DefaultPolicy().Limits.JSONDepth)
		var output []byte
		for offset := 0; offset < len(payload); offset += size {
			chunk, err := filter.Push(payload[offset:min(offset+size, len(payload))])
			if err != nil {
				t.Fatalf("chunk size %d: %v", size, err)
			}
			output = append(output, chunk...)
		}
		final, err := filter.Finalize()
		if err != nil {
			t.Fatalf("chunk size %d: %v", size, err)
		}
		return append(output, final...)
	}
	want := run(len(payload))
	if got := run(256); !bytes.Equal(got, want) {
		t.Fatalf("the filter output changed with 256-byte chunks")
	}
}
