package protocolcodec

import (
	"bytes"
	"context"
	"errors"
	"io"
	"reflect"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const (
	eofContentChunk = `data: {"id":"chatcmpl_1","model":"provider-model","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello"},"finish_reason":null}]}` + "\n\n"
	eofFinishChunk  = `data: {"id":"chatcmpl_1","model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n"
	eofStopSeqChunk = `data: {"id":"chatcmpl_1","model":"provider-model","choices":[{"index":0,"delta":{},"finish_reason":"stop","stop_reason":"END"}]}` + "\n\n"
	eofUsageChunk   = `data: {"id":"chatcmpl_1","model":"provider-model","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}` + "\n\n"
	eofDoneFrame    = "data: [DONE]\n\n"
)

func runChatEOFStream(t *testing.T, target llmprotocol.WireFormat, chunks []string, reason error) ([]byte, []llmprotocol.Event) {
	t.Helper()
	stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, target, llmprotocol.StreamContext{
		Context: context.Background(), PublicModel: "public-model", ProviderModel: "provider-model",
	})
	if err != nil {
		t.Fatal(err)
	}
	var wire [][]byte
	var events []llmprotocol.Event
	for _, chunk := range chunks {
		frames, pushed, _, pushErr := stream.Push([]byte(chunk))
		if pushErr != nil {
			t.Fatalf("push: %v", pushErr)
		}
		wire, events = append(wire, frames...), append(events, pushed...)
	}
	frames, final, _, err := stream.Finalize(reason)
	if err != nil {
		t.Fatalf("finalize: %v", err)
	}
	return bytes.Join(append(wire, frames...), nil), append(events, final...)
}

func countEvents(events []llmprotocol.Event, kind llmprotocol.EventType) int {
	count := 0
	for _, event := range events {
		if event.Type == kind {
			count++
		}
	}
	return count
}

// Some OpenAI-compatible upstreams (Bedrock Mantle) end a stream with a normal
// EOF right after a valid finish_reason and never send [DONE]. The finish
// reason already says the response finished, so the stream completes exactly
// as it would with the sentinel, for every client format.
func TestChatCleanEOFAfterFinishReasonCompletes(t *testing.T) {
	cases := map[string][]string{
		"finish":          {eofContentChunk, eofFinishChunk},
		"finish+usage":    {eofContentChunk, eofFinishChunk, eofUsageChunk},
		"finish+stop_seq": {eofContentChunk, eofStopSeqChunk},
		// A complete comment frame is a legitimate SSE keepalive: the stream
		// still ends on a frame boundary.
		"finish+comment":    {eofContentChunk, eofFinishChunk, ": keep\n\n"},
		"finish+event-only": {eofContentChunk, eofFinishChunk, "event: error\n\n"}, // no data line: SSE dispatches nothing
	}
	targets := []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1}
	for name, chunks := range cases {
		for _, target := range targets {
			t.Run(name+"/"+string(target), func(t *testing.T) {
				gotWire, got := runChatEOFStream(t, target, chunks, nil)
				wantWire, want := runChatEOFStream(t, target, append(append([]string{}, chunks...), eofDoneFrame), nil)
				if countEvents(got, llmprotocol.EventResponseCompleted) != 1 || countEvents(got, llmprotocol.EventResponseFailed) != 0 {
					t.Fatalf("events = %+v, want one completion and no failure", got)
				}
				last, wantLast := got[len(got)-1], want[len(want)-1]
				if last.StopReason != wantLast.StopReason || last.SourceStopReason != wantLast.SourceStopReason ||
					last.MatchedStopSequence != wantLast.MatchedStopSequence ||
					last.Usage == nil || wantLast.Usage == nil || !reflect.DeepEqual(*last.Usage, *wantLast.Usage) {
					t.Fatalf("terminal = %+v, want the [DONE] terminal %+v", last, wantLast)
				}
				if name == "finish+usage" && (last.Usage.InputTotal.Value == nil || *last.Usage.InputTotal.Value != 3 ||
					last.Usage.OutputTotal.Value == nil || *last.Usage.OutputTotal.Value != 1) {
					t.Fatalf("terminal usage = %+v, want the upstream 3 input and 1 output tokens", *last.Usage)
				}
				if !bytes.Equal(gotWire, wantWire) {
					t.Fatalf("EOF wire differs from the [DONE] wire:\n%s\nwant\n%s", gotWire, wantWire)
				}
			})
		}
	}
}

// EOF without a finish reason, and any transport error even after a finish
// reason, still fail the stream.
func TestChatEOFWithoutFinishOrWithTransportErrorFails(t *testing.T) {
	cases := []struct {
		name   string
		chunks []string
		reason error
		code   string
	}{
		{"eof without finish", []string{eofContentChunk}, nil, "stream_incomplete"},
		{"transport error after finish", []string{eofContentChunk, eofFinishChunk}, io.ErrUnexpectedEOF, "stream_incomplete"},
		{"canceled after finish", []string{eofContentChunk, eofFinishChunk}, context.Canceled, "stream_canceled"},
		// An unterminated trailing frame, even one with no data, is a cut
		// stream rather than a clean end.
		{"cut event line after finish", []string{eofContentChunk, eofFinishChunk, "event: error\n"}, nil, "stream_incomplete"},
		{"cut comment after finish", []string{eofContentChunk, eofFinishChunk, ": keep"}, nil, "stream_incomplete"},
		{"transport error after usage", []string{eofContentChunk, eofFinishChunk, eofUsageChunk}, errors.New("connection reset"), "stream_incomplete"},
	}
	for _, tc := range cases {
		for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
			t.Run(tc.name+"/"+string(target), func(t *testing.T) {
				wire, events := runChatEOFStream(t, target, tc.chunks, tc.reason)
				last := events[len(events)-1]
				if countEvents(events, llmprotocol.EventResponseCompleted) != 0 || last.Type != llmprotocol.EventResponseFailed ||
					last.Error == nil || last.Error.Code != tc.code {
					t.Fatalf("events = %+v, want a %s failure", events, tc.code)
				}
				assertStreamHasNoSuccessTerminal(t, wire)
			})
		}
	}
}

// A usage frame cut mid-JSON after the finish reason is a truncated stream,
// not a clean end: the EOF must not complete it.
func TestChatEOFInsideUsageFrameAfterFinishFails(t *testing.T) {
	cut := eofUsageChunk[:len(eofUsageChunk)/2]
	for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
		t.Run(string(target), func(t *testing.T) {
			stream, err := NewBuiltinEngine().NewStream(llmprotocol.OpenAIChatV1, target, llmprotocol.StreamContext{
				Context: context.Background(), PublicModel: "public-model", ProviderModel: "provider-model",
			})
			if err != nil {
				t.Fatal(err)
			}
			var wire [][]byte
			var events []llmprotocol.Event
			for _, chunk := range []string{eofContentChunk, eofFinishChunk, cut} {
				frames, pushed, _, pushErr := stream.Push([]byte(chunk))
				if pushErr != nil {
					t.Fatalf("push: %v", pushErr)
				}
				wire, events = append(wire, frames...), append(events, pushed...)
			}
			frames, final, _, finalizeErr := stream.Finalize(nil)
			events = append(events, final...)
			body := bytes.Join(append(wire, frames...), nil)
			if countEvents(events, llmprotocol.EventResponseCompleted) != 0 {
				t.Fatalf("truncated usage frame completed the stream: %+v", events)
			}
			if finalizeErr == nil && countEvents(events, llmprotocol.EventResponseFailed) != 1 {
				t.Fatalf("truncated usage frame neither failed nor errored: %+v", events)
			}
			if !bytes.Contains(body, []byte("error")) {
				t.Fatalf("client wire carries no failure: %s", body)
			}
			assertStreamHasNoSuccessTerminal(t, body)
		})
	}
}
