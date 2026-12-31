package protocolcodec

import (
	"bytes"
	"encoding/json"
	"errors"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

type sseFrame struct {
	Event   string
	Data    []byte
	HasData bool
}

// streamWireIndexes maps protocol-neutral item identities to the compact,
// contiguous indexes required by provider stream contracts. A source format
// may reserve neutral indexes; those implementation details must never leak
// onto a target wire.
type streamWireIndexes struct {
	items map[int]int
	next  int
}

type streamContentKey struct {
	item    int
	content int
}

func contentKey(event llmprotocol.Event) streamContentKey {
	return streamContentKey{item: event.ItemIndex, content: event.ContentIndex}
}

func (indexes *streamWireIndexes) translate(event llmprotocol.Event) int {
	switch event.Type {
	case llmprotocol.EventOutputItemStarted:
		if indexes.items == nil {
			indexes.items = make(map[int]int)
		}
		if wireIndex, found := indexes.items[event.ItemIndex]; found {
			return wireIndex
		}
		wireIndex := indexes.next
		indexes.next++
		indexes.items[event.ItemIndex] = wireIndex
		return wireIndex
	case llmprotocol.EventOutputTextDelta, llmprotocol.EventReasoningDelta,
		llmprotocol.EventToolCallDelta, llmprotocol.EventImageGenerationProgress,
		llmprotocol.EventOutputItemCompleted:
		if wireIndex, found := indexes.items[event.ItemIndex]; found {
			return wireIndex
		}
	}
	return event.ItemIndex
}

// sseFramer turns arbitrary transport chunks into complete SSE events. It is
// request-scoped, retains at most one bounded unfinished event, and accepts LF,
// CRLF, or CR line endings without assuming network read boundaries.
//
// The scan cursor and the start of the current line survive Push calls, so the
// bytes already examined are never rescanned, and the unwritten tail is
// compacted once per Push instead of once per frame.
type sseFramer struct {
	buffer    []byte
	limit     int
	scan      int
	lineStart int
}

func newSSEFramer(limit int) sseFramer { return sseFramer{limit: limit} }

func (framer *sseFramer) Push(chunk []byte) ([][]byte, error) {
	if len(chunk) == 0 {
		return nil, nil
	}
	framer.buffer = append(framer.buffer, chunk...)
	frames := make([][]byte, 0, 1)
	consumed := 0
	for {
		end, complete := framer.completeFrame()
		if !complete {
			break
		}
		if end-consumed > framer.limit {
			// Keep the frames this read already accepted so a coalesced read
			// loses nothing a split read would have delivered.
			framer.dropPrefix(consumed)
			framer.scan, framer.lineStart = 0, 0
			return frames, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "sse_frame_limit", "SSE frame is too large", nil)
		}
		frames = append(frames, append([]byte(nil), framer.buffer[consumed:end]...))
		consumed = end
	}
	framer.dropPrefix(consumed)
	if len(framer.buffer) > framer.limit {
		// An unfinished oversized frame still fails the read, but the
		// accepted frames ahead of it keep flowing.
		return frames, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "sse_frame_limit", "unfinished SSE frame is too large", nil)
	}
	return frames, nil
}

// completeFrame advances the scan over one frame, resuming where the previous
// Push stopped. A CR that ends the buffer is left for the next Push unless it
// already terminates an empty line: a following LF turns it into CRLF.
//
// The cursors stay in locals while scanning and are written back on return, so
// a frame read from its own chunk does not pay a field store per byte.
func (framer *sseFramer) completeFrame() (int, bool) {
	scan := framer.scan
	lineStart := framer.lineStart
	for scan < len(framer.buffer) {
		index := scan
		switch framer.buffer[index] {
		case '\n':
			scan = index + 1
			if index == lineStart {
				framer.scan, framer.lineStart = scan, scan
				return scan, true
			}
			lineStart = scan
		case '\r':
			terminator := 1
			if index+1 < len(framer.buffer) {
				if framer.buffer[index+1] == '\n' {
					terminator = 2
				}
			} else if index != lineStart {
				// Leave the CR unresolved: the next chunk decides whether it
				// ends the line or pairs with an LF.
				framer.scan, framer.lineStart = scan, lineStart
				return 0, false
			}
			scan = index + terminator
			if index == lineStart {
				framer.scan, framer.lineStart = scan, scan
				return scan, true
			}
			lineStart = scan
		default:
			scan = index + 1
		}
	}
	framer.scan, framer.lineStart = scan, lineStart
	return 0, false
}

// dropPrefix removes the frames accepted during this Push and moves the scan
// cursor with the bytes that remain.
func (framer *sseFramer) dropPrefix(consumed int) {
	if consumed == 0 {
		return
	}
	framer.buffer = append(framer.buffer[:0], framer.buffer[consumed:]...)
	framer.scan -= consumed
	framer.lineStart -= consumed
}

func (framer *sseFramer) Finalize() ([][]byte, error) {
	if len(bytes.TrimSpace(framer.buffer)) == 0 {
		framer.buffer = nil
		framer.scan, framer.lineStart = 0, 0
		return nil, nil
	}
	if len(framer.buffer) > framer.limit {
		return nil, llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "sse_frame_limit", "unfinished SSE frame is too large", nil)
	}
	frame := append([]byte(nil), framer.buffer...)
	framer.buffer = nil
	framer.scan, framer.lineStart = 0, 0
	return [][]byte{frame}, nil
}

func completeSSEFrame(payload []byte) (int, bool) {
	lineStart := 0
	for index := 0; index < len(payload); {
		lineEnd := index
		terminator := 0
		switch payload[index] {
		case '\n':
			terminator = 1
		case '\r':
			terminator = 1
			if index+1 < len(payload) && payload[index+1] == '\n' {
				terminator = 2
			}
		default:
			index++
			continue
		}
		if lineEnd == lineStart {
			return index + terminator, true
		}
		index += terminator
		lineStart = index
	}
	return 0, false
}

type (
	decoderFrameFinalizer func() ([][]byte, error)
	decoderFrameProcessor func([]byte) ([]llmprotocol.Event, llmprotocol.Diagnostics, error)
)

func finalizeDecoderFrames(
	finalize decoderFrameFinalizer,
	process decoderFrameProcessor,
	diagnosticLimit int,
) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	frames, err := finalize()
	if err != nil {
		return nil, nil, err
	}
	var events []llmprotocol.Event
	var diagnostics llmprotocol.Diagnostics
	for _, frame := range frames {
		decoded, frameDiagnostics, decodeErr := process(frame)
		events = append(events, decoded...)
		diagnostics = appendDiagnostics(diagnostics, frameDiagnostics, diagnosticLimit)
		if decodeErr != nil {
			return events, diagnostics, endedInside(decodeErr)
		}
	}
	return events, diagnostics, nil
}

// endedInside is the error of an event that can't be read since the stream ended in the
// middle of it: its client reads what it reads of any other stream that broke off.
func endedInside(err error) error {
	var failure *llmprotocol.ProtocolError
	if errors.As(err, &failure) && failure.Code == "invalid_upstream_json" {
		return llmprotocol.NewError(failure.Category, failure.Code, streamIncomplete, err)
	}
	return err
}

func parseSSEFrame(frame []byte, limit int) (sseFrame, error) {
	return parseSSEFrameAtPosition(frame, limit, true)
}

func parseSSEFrameAtPosition(frame []byte, limit int, first bool) (sseFrame, error) {
	if err := validateSSEFrameBytes(frame, limit); err != nil {
		return sseFrame{}, err
	}
	normalized, err := normalizeSSEFrame(frame, first)
	if err != nil {
		return sseFrame{}, err
	}
	var result sseFrame
	for _, line := range bytes.Split(normalized, []byte("\n")) {
		parseSSELine(&result, line)
	}
	return result, nil
}

func validateSSEFrameBytes(frame []byte, limit int) error {
	if len(frame) == 0 || len(frame) > limit {
		return llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "sse_frame_limit", "SSE frame is empty or too large", nil)
	}
	if !utf8.Valid(frame) {
		return llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable, "invalid_upstream_utf8", "upstream SSE frame is not valid UTF-8", nil,
		)
	}
	return nil
}

func normalizeSSEFrame(frame []byte, first bool) ([]byte, error) {
	bom := []byte{0xef, 0xbb, 0xbf}
	if !first && bytes.HasPrefix(frame, bom) {
		return nil, llmprotocol.NewError(
			llmprotocol.ErrorUpstreamUnavailable,
			"unexpected_stream_bom",
			"SSE stream contains a UTF-8 BOM after its first event",
			nil,
		)
	}
	normalized := frame
	if first {
		normalized = bytes.TrimPrefix(normalized, bom)
	}
	normalized = bytes.ReplaceAll(normalized, []byte("\r\n"), []byte("\n"))
	normalized = bytes.ReplaceAll(normalized, []byte("\r"), []byte("\n"))
	return normalized, nil
}

func parseSSELine(result *sseFrame, line []byte) {
	if len(line) == 0 || line[0] == ':' {
		return
	}
	name, value, found := bytes.Cut(line, []byte{':'})
	if !found {
		name, value = line, nil
	}
	value = bytes.TrimPrefix(value, []byte{' '})
	switch string(name) {
	case "event":
		result.Event = string(value)
	case "data":
		result.HasData = true
		if len(result.Data) > 0 {
			result.Data = append(result.Data, '\n')
		}
		result.Data = append(result.Data, value...)
	}
}

func encodeSSE(event string, data any) ([]byte, error) {
	body, err := json.Marshal(data)
	if err != nil {
		return nil, err
	}
	var buffer bytes.Buffer
	if event != "" {
		buffer.WriteString("event: ")
		buffer.WriteString(event)
		buffer.WriteByte('\n')
	}
	buffer.WriteString("data: ")
	buffer.Write(body)
	buffer.WriteString("\n\n")
	return buffer.Bytes(), nil
}
