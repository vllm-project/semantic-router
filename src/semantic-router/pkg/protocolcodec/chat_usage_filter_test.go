package protocolcodec

import (
	"bytes"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestChatUsageStreamFilterPreservesExtensionsAndArbitraryChunking(t *testing.T) {
	input := []byte(
		"data: {\"id\":\"chunk_1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"},\"finish_reason\":null}],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3},\"provider_extension\":{\"trace\":\"keep\"}}\n\n" +
			"data: {\"id\":\"chunk_1\",\"choices\":[],\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":1,\"total_tokens\":3}}\n\n" +
			"data: [DONE]\n\n",
	)
	filter := NewChatUsageStreamFilter(1 << 20)
	var output []byte
	for offset := 0; offset < len(input); {
		end := offset + 1 + offset%13
		if end > len(input) {
			end = len(input)
		}
		chunk, err := filter.Push(input[offset:end])
		if err != nil {
			t.Fatal(err)
		}
		output = append(output, chunk...)
		offset = end
	}
	if bytes.Contains(output, []byte("data: [DONE]")) {
		t.Fatalf("success terminal escaped before clean finalization: %s", output)
	}
	final, err := filter.Finalize()
	if err != nil {
		t.Fatal(err)
	}
	output = append(output, final...)
	if bytes.Contains(output, []byte(`"usage"`)) {
		t.Fatalf("public stream retained internal usage evidence: %s", output)
	}
	if !bytes.Contains(output, []byte(`"provider_extension":{"trace":"keep"}`)) {
		t.Fatalf("public stream lost provider extension: %s", output)
	}
	if count := bytes.Count(output, []byte("data: [DONE]")); count != 1 {
		t.Fatalf("terminal frame count = %d, want 1: %s", count, output)
	}
}

func TestChatPublicStreamFilterRewritesModel(t *testing.T) {
	filter := NewChatPublicStreamFilter(1<<20, true)
	filter.SetPublicModel("gpt-4o")

	frame := []byte("data: {\"id\":\"chunk_1\",\"model\":\"qwen2.5-7b-synthesis\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"model qwen2.5-7b-synthesis is fast\"}}]}\n\n")
	output, err := filter.Push(frame)
	if err != nil {
		t.Fatalf("push failed: %v", err)
	}

	outputStr := string(output)
	if !strings.Contains(outputStr, `"model":"gpt-4o"`) {
		t.Fatalf("model was not rewritten: %s", outputStr)
	}
	// Verify that text inside delta.content was NOT rewritten
	if !strings.Contains(outputStr, `"content":"model qwen2.5-7b-synthesis is fast"`) {
		t.Fatalf("content was improperly modified: %s", outputStr)
	}
}

func TestChatPublicStreamFilterReplaysUndecoratedFramesByteForByte(t *testing.T) {
	frame := []byte("data: { \"id\" : \"chunk_1\", \"choices\" : [{\"index\":0,\"delta\":{\"content\":\"hello\"}}], \"usage\" : {\"total_tokens\":3} }\n\n")
	filter := NewChatPublicStreamFilter(1<<20, true)
	if output, err := filter.Push(frame[:len(frame)-1]); err != nil || len(output) != 0 {
		t.Fatalf("partial frame escaped: output=%q err=%v", output, err)
	}
	output, err := filter.Push(frame[len(frame)-1:])
	if err != nil || !bytes.Equal(output, frame) {
		t.Fatalf("undecorated frame changed: output=%q err=%v", output, err)
	}
	if output, err := filter.Push([]byte("data: [DONE]\n\n")); err != nil || len(output) != 0 {
		t.Fatalf("terminal escaped before finalization: output=%q err=%v", output, err)
	}
	if output, err := filter.Finalize(); err != nil || !bytes.Equal(output, []byte("data: [DONE]\n\n")) {
		t.Fatalf("terminal changed: output=%q err=%v", output, err)
	}
}

func TestChatPublicStreamFilterOmitsOnlyRepeatedContentFreeFinish(t *testing.T) {
	filter := NewChatPublicStreamFilter(1<<20, true)
	first := []byte("data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
	other := []byte("data: {\"choices\":[{\"index\":1,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
	repeated := []byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\"},\"finish_reason\":\"stop\"}]}\n\n")
	withContent := []byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"late\"},\"finish_reason\":\"stop\"}]}\n\n")
	for _, frame := range [][]byte{first, other, withContent} {
		output, err := filter.Push(frame)
		if err != nil || !bytes.Equal(output, withNullUsage(frame)) {
			t.Fatalf("nonduplicate finish changed: output=%q want=%q err=%v", output, withNullUsage(frame), err)
		}
	}
	if output, err := filter.Push(repeated); err != nil || len(output) != 0 {
		t.Fatalf("repeated empty finish escaped: output=%q err=%v", output, err)
	}
}

func TestChatUsageStreamFilterRejectsMalformedUsageFrame(t *testing.T) {
	filter := NewChatUsageStreamFilter(1 << 20)
	if _, err := filter.Push([]byte("data: {\"choices\":{},\"usage\":{}}\n\n")); err == nil {
		t.Fatal("malformed choices object was accepted")
	}
}

func TestChatUsageStreamFilterRejectsLateBOMAndEmptyData(t *testing.T) {
	valid := []byte("data: {\"id\":\"response_1\",\"choices\":[]}\n\n")
	filter := NewChatUsageStreamFilter(llmprotocol.DefaultPolicy().Limits.SSEFrameBytes)
	if _, err := filter.Push(valid); err != nil {
		t.Fatal(err)
	}
	lateBOM := append([]byte{0xef, 0xbb, 0xbf}, valid...)
	if _, err := filter.Push(lateBOM); err == nil {
		t.Fatal("late UTF-8 BOM was accepted")
	}

	filter = NewChatUsageStreamFilter(llmprotocol.DefaultPolicy().Limits.SSEFrameBytes)
	if _, err := filter.Push([]byte("data:\n\n")); err == nil {
		t.Fatal("empty data event was treated as a keepalive")
	}
}

func TestChatUsageStreamFilterRejectsDataAndTrailingFragmentsAfterTerminal(t *testing.T) {
	terminal := []byte("data: [DONE]\n\n")
	data := []byte("data: {\"id\":\"response_1\",\"choices\":[]}\n\n")

	filter := NewChatUsageStreamFilter(llmprotocol.DefaultPolicy().Limits.SSEFrameBytes)
	if output, err := filter.Push(terminal); err != nil || len(output) != 0 {
		t.Fatalf("terminal was not held: output=%q err=%v", output, err)
	}
	_, firstErr := filter.Push(data)
	assertProtocolError(t, firstErr, llmprotocol.ErrorUpstreamUnavailable, "stream_event_after_terminal")
	_, repeatedErr := filter.Push(data)
	if goldenProtocolErrorFrom(t, firstErr) != goldenProtocolErrorFrom(t, repeatedErr) {
		t.Fatalf("poisoned filter changed failure: first=%v repeated=%v", firstErr, repeatedErr)
	}

	filter = NewChatUsageStreamFilter(llmprotocol.DefaultPolicy().Limits.SSEFrameBytes)
	if output, err := filter.Push(terminal); err != nil || len(output) != 0 {
		t.Fatalf("terminal was not held: output=%q err=%v", output, err)
	}
	if output, err := filter.Push([]byte("data: {")); err != nil || len(output) != 0 {
		t.Fatalf("partial trailing frame failed before EOF: output=%q err=%v", output, err)
	}
	if output, err := filter.Finalize(); err == nil || len(output) != 0 {
		t.Fatalf("malformed trailing frame did not suppress success: output=%q err=%v", output, err)
	}
}

func TestChatUsageStreamFilterIgnoresRepeatedTerminalSentinel(t *testing.T) {
	content := []byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"}}]}\n\n")
	finish := []byte("data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
	terminal := []byte("data: [DONE]\n\n")
	late := []byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"late\"}}]}\n\n")

	for name, reads := range map[string][][]byte{
		"separate reads": {content, finish, terminal, terminal},
		"coalesced read": {bytes.Join([][]byte{content, finish, terminal, terminal}, nil)},
	} {
		t.Run(name, func(t *testing.T) {
			filter := NewChatUsageStreamFilter(llmprotocol.DefaultPolicy().Limits.SSEFrameBytes)
			var output []byte
			for _, read := range reads {
				out, err := filter.Push(read)
				if err != nil {
					t.Fatalf("push failed: %v", err)
				}
				output = append(output, out...)
			}
			out, err := filter.Finalize()
			if err != nil {
				t.Fatalf("finalize failed: %v", err)
			}
			output = append(output, out...)
			want := bytes.Join([][]byte{content, finish, terminal}, nil)
			if !bytes.Equal(output, want) {
				t.Fatalf("got %q, want %q", output, want)
			}

			pubFilter := NewChatPublicStreamFilter(llmprotocol.DefaultPolicy().Limits.SSEFrameBytes, true)
			var pubOut []byte
			for _, read := range reads {
				pubChunk, pubErr := pubFilter.Push(read)
				if pubErr != nil {
					t.Fatalf("public push failed: %v", pubErr)
				}
				pubOut = append(pubOut, pubChunk...)
			}
			pubChunk, pubErr := pubFilter.Finalize()
			if pubErr != nil {
				t.Fatalf("public finalize failed: %v", pubErr)
			}
			pubOut = append(pubOut, pubChunk...)
			wantPub := bytes.Join([][]byte{withNullUsage(content), withNullUsage(finish), terminal}, nil)
			if !bytes.Equal(pubOut, wantPub) {
				t.Fatalf("public got %q, want %q", pubOut, wantPub)
			}
		})
	}

	filter := NewChatUsageStreamFilter(llmprotocol.DefaultPolicy().Limits.SSEFrameBytes)
	if _, err := filter.Push(bytes.Join([][]byte{terminal, terminal}, nil)); err != nil {
		t.Fatalf("repeated terminal failed: %v", err)
	}
	_, err := filter.Push(late)
	assertProtocolError(t, err, llmprotocol.ErrorUpstreamUnavailable, "stream_event_after_terminal")
}

// A provider error event ends the public stream. The filter drops the event
// and every later frame, reports UpstreamFailed and does not fail, so the
// caller can send the Router's error frame in its place.
func TestChatPublicStreamFilterDropsProviderErrorEvent(t *testing.T) {
	content := []byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"}}]}\n\n")
	event := []byte("data: {\"error\":{\"message\":\"failed\",\"type\":\"server_error\",\"code\":500}}\n\n")
	done := []byte("data: [DONE]\n\n")
	later := []byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"late\"}}]}\n\n")
	for name, reads := range map[string][][]byte{
		"one read":               {bytes.Join([][]byte{content, event, done}, nil)},
		"[DONE] in a later read": {bytes.Join([][]byte{content, event}, nil), done},
		"data after the error":   {content, event, later, done},
	} {
		t.Run(name, func(t *testing.T) {
			filter := NewChatPublicStreamFilter(1<<20, true)
			var output []byte
			for _, read := range reads {
				out, err := filter.Push(read)
				if err != nil {
					t.Fatalf("push failed: %v", err)
				}
				output = append(output, out...)
			}
			out, err := filter.Finalize()
			if err != nil {
				t.Fatalf("finalize failed: %v", err)
			}
			output = append(output, out...)
			if !bytes.Equal(output, withNullUsage(content)) {
				t.Fatalf("want only the content frame, got %q", output)
			}
			if !filter.UpstreamFailed() {
				t.Fatal("provider error event was not reported")
			}
		})
	}
}

// After [DONE], an error event is data after the terminal and fails the
// stream, as any other data there does.
func TestChatPublicStreamFilterRejectsAnErrorEventAfterTerminal(t *testing.T) {
	filter := NewChatPublicStreamFilter(1<<20, true)
	if output, err := filter.Push([]byte("data: [DONE]\n\n")); err != nil || len(output) != 0 {
		t.Fatalf("terminal was not held: output=%q err=%v", output, err)
	}
	_, err := filter.Push([]byte("data: {\"error\":{\"message\":\"failed\",\"type\":\"server_error\",\"code\":500}}\n\n"))
	assertProtocolError(t, err, llmprotocol.ErrorUpstreamUnavailable, "stream_event_after_terminal")
	if filter.UpstreamFailed() {
		t.Fatal("an error event after the terminal was reported as the provider's failure")
	}
}

func TestChatPublicStreamFilterTreatsNullErrorAsData(t *testing.T) {
	frame := []byte("data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"}}],\"error\":null}\n\n")
	filter := NewChatPublicStreamFilter(1<<20, true)
	if output, err := filter.Push(frame); err != nil || !bytes.Equal(output, withNullUsage(frame)) || filter.UpstreamFailed() {
		t.Fatalf("null error changed the stream: output=%q err=%v failed=%v", output, err, filter.UpstreamFailed())
	}
	var missing *ChatUsageStreamFilter
	if missing.UpstreamFailed() {
		t.Fatal("a nil filter reported a provider error")
	}
}
