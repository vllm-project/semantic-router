package protocolcodec

import (
	"bytes"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// referenceSSEFramer is the framer as it was before the scan cursor was kept
// across Push calls: it rescans the unfinished frame from byte zero and
// compacts after every frame. The differential tests below require the
// streaming framer to return the same frames, errors and buffered tail on
// every push.
type referenceSSEFramer struct {
	buffer []byte
	limit  int
}

func newReferenceSSEFramer(limit int) *referenceSSEFramer {
	return &referenceSSEFramer{limit: limit}
}

func (framer *referenceSSEFramer) Push(chunk []byte) ([][]byte, error) {
	if len(chunk) == 0 {
		return nil, nil
	}
	framer.buffer = append(framer.buffer, chunk...)
	frames := make([][]byte, 0, 1)
	for {
		end, complete := completeSSEFrame(framer.buffer)
		if !complete {
			break
		}
		if end > framer.limit {
			return frames, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "sse_frame_limit", "SSE frame is too large", nil)
		}
		frames = append(frames, append([]byte(nil), framer.buffer[:end]...))
		framer.buffer = append(framer.buffer[:0], framer.buffer[end:]...)
	}
	if len(framer.buffer) > framer.limit {
		return frames, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "sse_frame_limit", "unfinished SSE frame is too large", nil)
	}
	return frames, nil
}

func (framer *referenceSSEFramer) Finalize() ([][]byte, error) {
	if len(bytes.TrimSpace(framer.buffer)) == 0 {
		framer.buffer = nil
		return nil, nil
	}
	if len(framer.buffer) > framer.limit {
		return nil, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "sse_frame_limit", "unfinished SSE frame is too large", nil)
	}
	frame := append([]byte(nil), framer.buffer...)
	framer.buffer = nil
	return [][]byte{frame}, nil
}

func assertFramerMatchesReference(t *testing.T, limit int, chunks []string) {
	t.Helper()
	reference := newReferenceSSEFramer(limit)
	streaming := newSSEFramer(limit)
	for index, chunk := range chunks {
		referenceFrames, referenceErr := reference.Push([]byte(chunk))
		streamingFrames, streamingErr := (&streaming).Push([]byte(chunk))
		assertSameFramerResult(t, fmt.Sprintf("chunk %d", index), referenceFrames, referenceErr, streamingFrames, streamingErr)
	}
	referenceFrames, referenceErr := reference.Finalize()
	streamingFrames, streamingErr := streaming.Finalize()
	assertSameFramerResult(t, "finalize", referenceFrames, referenceErr, streamingFrames, streamingErr)
}

func assertSameFramerResult(t *testing.T, where string, wantFrames [][]byte, wantErr error, gotFrames [][]byte, gotErr error) {
	t.Helper()
	if fmt.Sprint(wantErr) != fmt.Sprint(gotErr) {
		t.Fatalf("%s: error = %v, want %v", where, gotErr, wantErr)
	}
	if len(gotFrames) != len(wantFrames) {
		t.Fatalf("%s: frames = %q, want %q", where, gotFrames, wantFrames)
	}
	for index := range wantFrames {
		if !bytes.Equal(wantFrames[index], gotFrames[index]) {
			t.Fatalf("%s: frame %d = %q, want %q", where, index, gotFrames[index], wantFrames[index])
		}
	}
}

func TestSSEFramerMatchesReferenceAtEverySplit(t *testing.T) {
	payloads := []string{
		"", "\n", "\r", "\r\n", "\r\n\r\n", "\n\r\r\n\n",
		"data: one\n\ndata: two\n\ndata: tail",
		"data: one\r\rdata: two\r\rdata: tail\r",
		"data: one\r\n\r\ndata: two\r\n\r\n",
		"data: mixed\r\n\ndata: lines\n\r\ndata: tail\r",
		": ping\r\nid: 1\nretry: 5\revent: x\ndata: {\ndata: }\n\n",
		"\xef\xbb\xbfdata: 你好🌍\r\n\r\n",
		"data: split\r",
		"data:\n\n: comment\n\n\t \r\n",
		"data: {\"trailing\":",
	}
	for _, payload := range payloads {
		t.Run(fmt.Sprintf("%q", payload), func(t *testing.T) {
			body := []byte(payload)
			limits := []int{-1, 0, 1, 8, len(body) - 1, len(body), len(body) + 1}
			for _, limit := range limits {
				for first := 0; first <= len(body); first++ {
					chunks := []string{string(body[:first]), string(body[first:])}
					assertFramerMatchesReference(t, limit, chunks)
				}
			}
		})
	}
}

func TestSSEFramerMatchesReferenceAtEveryThreeWaySplit(t *testing.T) {
	payloads := []string{
		"\r", "\r\n", "\n", "\r\r\n\n\r\n", "data: a\r\rdata: b\r",
		"data: a\r\n\r\ndata: b\n\n", "data: tail\r",
	}
	for _, payload := range payloads {
		body := []byte(payload)
		for _, limit := range []int{0, 4, len(body) + 1} {
			for first := 0; first <= len(body); first++ {
				for second := first; second <= len(body); second++ {
					chunks := []string{string(body[:first]), string(body[first:second]), string(body[second:])}
					assertFramerMatchesReference(t, limit, chunks)
				}
			}
		}
	}
}

func TestSSEFramerMatchesReferenceForLargeFramesAtChunkBoundaries(t *testing.T) {
	frame := []byte(`data: {"id":"c","model":"m","choices":[{"index":0,"delta":{"content":"` +
		strings.Repeat("x", 64<<10) +
		`"},"finish_reason":null}]}` + "\n\n")
	for _, size := range []int{len(frame), 4096, 256, 7} {
		var chunks []string
		for offset := 0; offset < len(frame); offset += size {
			chunks = append(chunks, string(frame[offset:min(offset+size, len(frame))]))
		}
		assertFramerMatchesReference(t, len(frame), chunks)
	}
}

// A trailing CR can become CRLF with the next chunk. The framer leaves that CR
// for the following Push unless it already ends an empty line, which is what
// the reference implementation does on rescan.
func TestSSEFramerPreservesCRDelivery(t *testing.T) {
	framer := newSSEFramer(64)
	chunks := []string{"data: one\r", "\n", "\r", "\n", "data: two\r", "\r"}
	want := [][][]byte{
		{}, {}, {[]byte("data: one\r\n\r")}, {[]byte("\n")}, {}, {[]byte("data: two\r\r")},
	}
	for index, chunk := range chunks {
		frames, err := framer.Push([]byte(chunk))
		if err != nil || !reflect.DeepEqual(frames, want[index]) {
			t.Fatalf("Push %d = %q, %v; want %q", index, frames, err, want[index])
		}
	}
}

func TestSSEFramerKeepsFrameAndRemainderOwnership(t *testing.T) {
	framer := newSSEFramer(64)
	frames, err := framer.Push([]byte("data: one\n\ndata: two"))
	if err != nil || len(frames) != 1 {
		t.Fatalf("Push = %q, %v", frames, err)
	}
	frames[0][0] = 'x'
	more, err := framer.Push([]byte("\n\n"))
	if err != nil || len(more) != 1 || string(more[0]) != "data: two\n\n" {
		t.Fatalf("mutating a returned frame changed the buffer: %q, %v", more, err)
	}
	more[0][0] = 'y'
	frames, err = framer.Push([]byte("data: three\n\n"))
	if err != nil || len(frames) != 1 || string(frames[0]) != "data: three\n\n" {
		t.Fatalf("Push after mutation = %q, %v", frames, err)
	}
	if final, err := framer.Finalize(); err != nil || len(final) != 0 {
		t.Fatalf("Finalize = %q, %v", final, err)
	}
}

func TestSSEFramerFinalizeResetsScanState(t *testing.T) {
	framer := newSSEFramer(64)
	if _, err := framer.Push([]byte("data: tail")); err != nil {
		t.Fatal(err)
	}
	final, err := framer.Finalize()
	if err != nil || len(final) != 1 || string(final[0]) != "data: tail" {
		t.Fatalf("Finalize = %q, %v", final, err)
	}
	frames, err := framer.Push([]byte("data: next\n\n"))
	if err != nil || len(frames) != 1 || string(frames[0]) != "data: next\n\n" {
		t.Fatalf("Push after Finalize = %q, %v", frames, err)
	}
}
