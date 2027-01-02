package protocolcodec

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// AskForStream is the body of a request for a whole answer in format with the answer
// asked for as a stream, a Chat one with the usage at its end. It is nil for a body that
// isn't one.
func AskForStream(format llmprotocol.WireFormat, body []byte) []byte {
	asked, err := sjson.SetBytes(body, "stream", true)
	if err == nil && format == llmprotocol.OpenAIChatV1 {
		asked, err = sjson.SetBytes(asked, "stream_options.include_usage", true)
	}
	if err != nil {
		return nil
	}
	return asked
}

// WholeAnswer puts a streamed answer together to the body that its provider sends for a
// request that doesn't stream. It merges the provider's own JSON by the rules of its API,
// so the body has all that the stream had, also what the Router doesn't know, such as
// what a gateway writes into the usage.
type WholeAnswer struct {
	format       llmprotocol.WireFormat
	framer       sseFramer
	startDecoder llmprotocol.StreamDecoder
	started      bool
	reply        map[string]any
	// parts are a Chat reply's choices, a message's blocks or a response's finished items.
	parts map[int]map[string]any
	// inputs are the arguments of a message's tool calls so far.
	inputs  map[int]*strings.Builder
	ended   bool
	failure map[string]any
}

// WholeAnswer reads one stream in format, nil for an API that doesn't stream.
func (engine *Engine) WholeAnswer(format llmprotocol.WireFormat) *WholeAnswer {
	pair, err := engine.codec(format)
	if err != nil || !pair.buffered.Capabilities().Supports(llmprotocol.CapabilityStreaming) {
		return nil
	}
	return &WholeAnswer{
		format: format, framer: newSSEFramer(engine.policy.Limits.SSEFrameBytes),
		reply: map[string]any{}, parts: map[int]map[string]any{}, inputs: map[int]*strings.Builder{},
		startDecoder: pair.stream.NewDecoder(llmprotocol.StreamContext{
			Context: context.Background(), Source: format, Target: format,
		}, engine.strictStreamPolicy()),
	}
}

// Write reads more of the stream.
func (answer *WholeAnswer) Write(chunk []byte) (int, error) {
	if answer.startDecoder != nil {
		events, _, err := answer.startDecoder.Push(chunk)
		if err != nil || slices.ContainsFunc(events, startsAnswer) {
			answer.started = true
			answer.startDecoder = nil
		}
	}
	frames, err := answer.framer.Push(chunk)
	for _, frame := range frames {
		if readErr := answer.read(frame); readErr != nil {
			return 0, readErr
		}
	}
	return len(chunk), err
}

// Started reports whether the answer has started according to the stream decoder.
func (answer *WholeAnswer) Started() bool { return answer.started }

// Ended reports that the provider has said the last word of its reply.
func (answer *WholeAnswer) Ended() bool { return answer.ended }

// Whole is the reply once the stream has ended. A stream that the provider ended with an
// error is that error, with the status it has for a request that doesn't stream. One that
// broke off is io.ErrUnexpectedEOF.
func (answer *WholeAnswer) Whole() (status int, body []byte, err error) {
	frames, err := answer.framer.Finalize()
	for _, frame := range frames {
		if err == nil {
			err = answer.read(frame)
		}
	}
	switch {
	case err != nil:
		return 0, nil, err
	case answer.failure != nil:
		body, err = asWritten(answer.failure)
		return failureStatus(asObject(answer.failure["error"])), body, err
	case !answer.finish():
		return 0, nil, io.ErrUnexpectedEOF
	}
	body, err = asWritten(answer.reply)
	return http.StatusOK, body, err
}

func (answer *WholeAnswer) read(raw []byte) error {
	frame, err := parseSSEFrame(raw, answer.framer.limit)
	if err != nil || !frame.HasData {
		return err
	}
	if string(bytes.TrimSpace(frame.Data)) == "[DONE]" {
		answer.ended = true
		return nil
	}
	decoder := json.NewDecoder(bytes.NewReader(frame.Data))
	decoder.UseNumber()
	var event map[string]any
	if err := decoder.Decode(&event); err != nil {
		return fmt.Errorf("a stream event is no JSON object: %w", err)
	}
	if failure := streamFailure(event); failure != nil {
		answer.failure = failure
		return nil
	}
	switch answer.format {
	case llmprotocol.OpenAIChatV1:
		answer.addChunk(event)
	case llmprotocol.AnthropicMessagesV1:
		answer.addMessageEvent(event)
	default:
		answer.addResponseEvent(event)
	}
	return nil
}

// finish completes the reply and reports whether the stream came to its end.
func (answer *WholeAnswer) finish() bool {
	indexes := make([]int, 0, len(answer.parts))
	for index := range answer.parts {
		indexes = append(indexes, index)
	}
	slices.Sort(indexes)
	parts := make([]any, 0, len(indexes))
	stopped := len(indexes) > 0
	for _, index := range indexes {
		parts = append(parts, answer.parts[index])
		stopped = stopped && answer.parts[index]["finish_reason"] != nil
	}
	switch answer.format {
	case llmprotocol.OpenAIChatV1:
		for _, choice := range answer.parts {
			message := asObject(choice["message"])
			calls := asList(message["tool_calls"])
			for _, call := range calls {
				delete(asObject(call), "index") // which only a delta has
			}
			if text, _ := message["content"].(*words); text != nil && text.Len() == 0 && len(calls) > 0 {
				message["content"] = nil
			}
		}
		delete(answer.reply, "obfuscation") // the padding of a chunk
		answer.reply["object"], answer.reply["choices"] = "chat.completion", parts
		return answer.ended || stopped
	case llmprotocol.AnthropicMessagesV1:
		for index, input := range answer.inputs {
			if json.Valid([]byte(input.String())) {
				answer.parts[index]["input"] = json.RawMessage(input.String())
			}
		}
		answer.reply["content"] = parts
		return answer.ended || answer.reply["stop_reason"] != nil
	}
	if output, _ := answer.reply["output"].([]any); len(output) == 0 {
		answer.reply["output"] = parts // A provider can leave them out of the last event.
	}
	return answer.ended
}

// addChunk reads a Chat chunk. Its choices grow, and all else is said anew.
func (answer *WholeAnswer) addChunk(chunk map[string]any) {
	for name, value := range chunk {
		if name == "choices" {
			for _, choice := range asList(value) {
				answer.addChoice(asObject(choice))
			}
		} else if _, found := answer.reply[name]; !found || value != nil && value != "" {
			answer.reply[name] = value
		}
	}
}

func (answer *WholeAnswer) addChoice(choice map[string]any) {
	index := indexOf(choice)
	whole := answer.parts[index]
	if whole == nil {
		whole = map[string]any{"index": index, "message": map[string]any{"role": "assistant", "content": nil}, "finish_reason": nil}
		answer.parts[index] = whole
	}
	for name, value := range choice {
		switch name {
		case "index":
		case "delta":
			grow(asObject(whole["message"]), asObject(value), true)
		default:
			grow(whole, map[string]any{name: value}, false)
		}
	}
}

// addMessageEvent reads an event of the Messages API:
// https://platform.claude.com/docs/en/build-with-claude/streaming#event-types
func (answer *WholeAnswer) addMessageEvent(event map[string]any) {
	index := indexOf(event)
	switch event["type"] {
	case "message_start":
		answer.reply = asObject(event["message"])
	case "content_block_start":
		answer.parts[index] = asObject(event["content_block"])
	case "content_block_delta":
		block := answer.parts[index]
		if block == nil {
			return
		}
		for name, value := range asObject(event["delta"]) {
			text, isText := value.(string)
			switch {
			case name == "type":
			case name == "partial_json" && text != "":
				if answer.inputs[index] == nil {
					answer.inputs[index] = &strings.Builder{}
				}
				answer.inputs[index].WriteString(text)
			case name == "citation":
				grow(block, map[string]any{"citations": []any{value}}, true)
			case isText && text != "" && name != "partial_json":
				grow(block, map[string]any{name: value}, true)
			}
		}
	case "message_delta":
		for name, value := range event {
			switch name {
			case "type":
			case "delta", "usage":
				into := answer.reply
				if name == "usage" {
					if into = asObject(answer.reply[name]); into == nil {
						into = map[string]any{}
						answer.reply[name] = into
					}
				}
				for member, said := range asObject(value) {
					if _, found := into[member]; said != nil || !found {
						into[member] = said
					}
				}
			default:
				answer.reply[name] = value
			}
		}
	case "message_stop":
		answer.ended = true
	}
}

// addResponseEvent reads an event of the Responses API, whose last one has the whole.
func (answer *WholeAnswer) addResponseEvent(event map[string]any) {
	switch event["type"] {
	case "response.output_item.done":
		index, _ := strconv.Atoi(fmt.Sprint(event["output_index"]))
		answer.parts[index] = asObject(event["item"])
	case "response.completed", "response.incomplete":
		answer.reply, answer.ended = asObject(event["response"]), true
	case "response.failed":
		answer.failure = map[string]any{"error": asObject(event["response"])["error"]}
	}
}

// saidOnce are the members of a delta that name a thing. Any other text goes on.
var saidOnce = []string{"role", "id", "type", "name", "format", "signature"}

// words is a text that goes on with every delta.
type words struct{ strings.Builder }

func (text *words) MarshalJSON() ([]byte, error) { return asWritten(text.String()) }

// asWritten is value as JSON with < and & as the provider wrote them, since a tool's
// arguments come back in the next prompt.
func asWritten(value any) ([]byte, error) {
	var out bytes.Buffer
	encoder := json.NewEncoder(&out)
	encoder.SetEscapeHTML(false)
	err := encoder.Encode(value)
	return bytes.TrimSuffix(out.Bytes(), []byte("\n")), err
}

// grow adds to an object what a delta brings of it: a list gets longer, an object is
// merged, and a text goes on where goesOn says so. All else is said anew.
func grow(into, more map[string]any, goesOn bool) {
	for name, value := range more {
		before := into[name]
		switch value := value.(type) {
		case nil:
			into[name] = before
		case string:
			if list, isList := before.([]any); isList && goesOn {
				into[name] = extend(name, list, []any{map[string]any{"type": "text", "text": value}}, goesOn)
				continue
			}
			if !goesOn || slices.Contains(saidOnce, name) {
				if value != "" || before == nil {
					into[name] = value
				}
				continue
			}
			text, growing := before.(*words)
			if !growing {
				text = &words{}
				if begun, isText := before.(string); isText {
					text.WriteString(begun)
				}
				into[name] = text
			}
			text.WriteString(value)
		case map[string]any:
			object := asObject(before)
			if object == nil {
				object = map[string]any{}
				into[name] = object
			}
			grow(object, value, goesOn)
		case []any:
			list := asList(before)
			if text, isText := before.(*words); isText && text.Len() > 0 {
				list = []any{map[string]any{"type": "text", "text": text}}
			}
			into[name] = extend(name, list, value, goesOn)
		default:
			into[name] = value
		}
	}
}

// extend adds to a list what a delta brings of it. An entry with an index, a tool call's
// next piece and a piece of typed text belong to one that is there.
func extend(name string, list, more []any, goesOn bool) []any {
	for _, entry := range more {
		object, at := asObject(entry), -1
		switch {
		case object == nil:
		case object["index"] != nil:
			at = slices.IndexFunc(list, func(other any) bool {
				return asObject(other)["index"] != nil && indexOf(asObject(other)) == indexOf(object)
			})
		case name == "tool_calls" && object["id"] != nil && object["id"] != "":
			at = slices.IndexFunc(list, func(other any) bool { return asObject(other)["id"] == object["id"] })
		case name == "tool_calls", object["type"] != nil && (name == "content" || name == "thinking") && len(list) > 0 && asObject(list[len(list)-1])["type"] == object["type"]:
			at = len(list) - 1
		}
		if at < 0 {
			begun := map[string]any{}
			if object != nil {
				grow(begun, object, goesOn)
				entry = begun
			}
			list = append(list, entry)
			continue
		}
		grow(asObject(list[at]), object, goesOn)
	}
	return list
}

func asObject(value any) map[string]any {
	object, _ := value.(map[string]any)
	return object
}

func asList(value any) []any {
	list, _ := value.([]any)
	return list
}

func indexOf(object map[string]any) int {
	index, _ := strconv.Atoi(fmt.Sprint(object["index"]))
	return index
}

// streamFailure is the error that an event of a stream brings, as the body of a reply that
// isn't streamed, nil for any other event.
func streamFailure(event map[string]any) map[string]any {
	switch {
	case event["error"] != nil:
		return event
	case event["type"] == "error", event["object"] == "error":
		return map[string]any{"error": event}
	}
	return nil
}

// failureStatus is the status of a provider's error that came in a stream: its own, or the
// one its type has with OpenAI and Anthropic.
func failureStatus(failure map[string]any) int {
	for _, name := range []string{"status", "status_code", "code"} {
		if status, err := strconv.Atoi(fmt.Sprint(failure[name])); err == nil && status >= http.StatusBadRequest && status < 600 {
			return status
		}
	}
	kind := fmt.Sprint(failure["type"], " ", failure["code"])
	for _, known := range []struct {
		word   string
		status int
	}{
		{"overloaded", 529},
		{"rate_limit", http.StatusTooManyRequests},
		{"quota", http.StatusTooManyRequests},
		{"authentication", http.StatusUnauthorized},
		{"permission", http.StatusForbidden},
		{"not_found", http.StatusNotFound},
		{"too_large", http.StatusRequestEntityTooLarge},
		{"timeout", http.StatusGatewayTimeout},
		{"unavailable", http.StatusServiceUnavailable},
		{"invalid", http.StatusBadRequest},
		{"context_length", http.StatusBadRequest},
	} {
		if strings.Contains(kind, known.word) {
			return known.status
		}
	}
	return http.StatusInternalServerError
}
