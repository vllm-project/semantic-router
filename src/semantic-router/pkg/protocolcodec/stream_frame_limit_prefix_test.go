package protocolcodec

import (
	"bytes"
	"context"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// A single transport read can carry complete SSE frames before an oversized
// one. The framer must hand the accepted frames back with the limit error, and
// the decoders must deliver them, so a coalesced read loses nothing a split
// read would have delivered. See #7671. The ExtProc seam, which is what a
// client actually sees, is covered by
// pkg/extproc/chat_stream_frame_limit_read_split_test.go.

func TestSSEFramerReturnsAcceptedFramesWithTheLimitError(t *testing.T) {
	const valid = "data: ok\n\n"
	for _, tc := range []struct {
		name string
		tail string
	}{
		{"oversized frame ends the read", "data: too long\n\n"},
		{"oversized frame has no terminator", "data: too long"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			joined := newSSEFramer(len(valid))
			joinedFrames, joinedErr := joined.Push([]byte(valid + tc.tail))
			assertProtocolError(t, joinedErr, llmprotocol.ErrorUpstreamUnavailable, "sse_frame_limit")
			if len(joinedFrames) != 1 || !bytes.Equal(joinedFrames[0], []byte(valid)) {
				t.Fatalf("coalesced read lost the accepted frame: %q", joinedFrames)
			}

			split := newSSEFramer(len(valid))
			splitFrames, splitErr := split.Push([]byte(valid))
			if splitErr != nil || len(splitFrames) != 1 || !bytes.Equal(splitFrames[0], []byte(valid)) {
				t.Fatalf("split read lost the accepted frame: %q, %v", splitFrames, splitErr)
			}
			_, tailErr := split.Push([]byte(tc.tail))
			assertProtocolError(t, tailErr, llmprotocol.ErrorUpstreamUnavailable, "sse_frame_limit")
		})
	}
}

func TestStreamDeliversTheAcceptedPrefixWhenAReadHitsTheFrameLimit(t *testing.T) {
	for _, source := range builtinFormats {
		t.Run(string(source), func(t *testing.T) {
			fixture := streamFixture(source)
			boundary := bytes.Index(fixture, []byte("\n\n"))
			if boundary < 0 {
				t.Fatalf("%s fixture has no first SSE frame", source)
			}
			boundary += 2
			first := fixture[:boundary]
			oversized := []byte("data: " + strings.Repeat("x", 2*len(first)) + "\n\n")

			pushAll := func(reads ...[]byte) ([][]byte, error) {
				policy := llmprotocol.DefaultPolicy()
				policy.Limits.SSEFrameBytes = len(first)
				engine, err := NewEngine(NewBuiltinRegistry(), policy)
				if err != nil {
					t.Fatal(err)
				}
				stream, err := engine.NewStream(source, source, llmprotocol.StreamContext{
					Context: context.Background(), PublicModel: "public-model", ProviderModel: "provider-model",
				})
				if err != nil {
					t.Fatal(err)
				}
				var frames [][]byte
				for _, read := range reads {
					pushed, _, _, pushErr := stream.Push(read)
					frames = append(frames, pushed...)
					if pushErr != nil {
						return frames, pushErr
					}
				}
				return frames, nil
			}

			joined, joinedErr := pushAll(append(append([]byte(nil), first...), oversized...))
			assertProtocolError(t, joinedErr, llmprotocol.ErrorUpstreamUnavailable, "sse_frame_limit")
			split, splitErr := pushAll(first, oversized)
			assertProtocolError(t, splitErr, llmprotocol.ErrorUpstreamUnavailable, "sse_frame_limit")

			if len(split) == 0 {
				t.Fatal("split read delivered no frames")
			}
			if !bytes.Equal(bytes.Join(joined, nil), bytes.Join(split, nil)) {
				t.Fatalf("coalesced read lost accepted output\n coalesced: %q\n     split: %q", joined, split)
			}
		})
	}
}
