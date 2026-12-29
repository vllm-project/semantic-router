package protocolcodec

import (
	"encoding/json"
	"maps"
)

// splitChatToolCalls gives each tool call of a chunk a chunk of its own, as
// OpenAI streams them. Mistral streams all calls of a parallel turn in one
// chunk, and a client that reads the first call of a chunk alone, as
// Antigravity 1.6.5 does, never makes the others and doesn't say so. The rest
// of the delta goes with the first call, the finish reason and the usage with
// the last.
func splitChatToolCalls(frame []byte, limit int, first bool) ([][]byte, error) {
	parsed, err := parseSSEFrameAtPosition(frame, limit, first)
	if err != nil {
		return nil, err
	}
	var object map[string]json.RawMessage
	if err = json.Unmarshal(parsed.Data, &object); err != nil {
		return nil, err
	}
	var choices []map[string]json.RawMessage
	if err = json.Unmarshal(object["choices"], &choices); err != nil {
		return nil, err
	}
	var frames [][]byte
	for _, choice := range choices {
		var delta map[string]json.RawMessage
		var calls []json.RawMessage
		if json.Unmarshal(choice["delta"], &delta) != nil || json.Unmarshal(delta["tool_calls"], &calls) != nil || len(calls) < 2 {
			continue
		}
		for _, call := range calls[:len(calls)-1] {
			part, partErr := chatToolCallChunk(object, choice["index"], delta, call)
			if partErr != nil {
				return nil, partErr
			}
			encoded, partErr := encodeSSE(parsed.Event, part)
			if partErr != nil {
				return nil, partErr
			}
			frames, delta = append(frames, encoded), nil
		}
		if choice["delta"], err = json.Marshal(map[string]any{"tool_calls": calls[len(calls)-1:]}); err != nil {
			return nil, err
		}
	}
	if object["choices"], err = json.Marshal(choices); err != nil {
		return nil, err
	}
	last, err := encodeSSE(parsed.Event, object)
	if err != nil {
		return nil, err
	}
	return append(frames, last), nil
}

// chatToolCallChunk is a chunk of object with one tool call of the choice at
// index, beside what else delta holds. It ends nothing and counts nothing.
func chatToolCallChunk(object map[string]json.RawMessage, index json.RawMessage, delta map[string]json.RawMessage, call json.RawMessage) (map[string]json.RawMessage, error) {
	rest := maps.Clone(delta)
	if rest == nil {
		rest = map[string]json.RawMessage{}
	}
	var err error
	if rest["tool_calls"], err = json.Marshal([]json.RawMessage{call}); err != nil {
		return nil, err
	}
	part := maps.Clone(object)
	if _, counted := part["usage"]; counted {
		part["usage"] = json.RawMessage("null")
	}
	part["choices"], err = json.Marshal([]map[string]any{{"index": index, "delta": rest, "finish_reason": nil}})
	return part, err
}
