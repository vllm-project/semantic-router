package agentmatrix

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
)

// Reply is an answer as a client understood it, whatever its API.
type Reply struct {
	Thinking, Text string
	// Seen is what a person sees of Thinking: Codex shows the summary of a
	// reasoning item and hides its content.
	Seen  string
	Calls []ReplyCall
	Usage Usage
	// Native is the answer as its API gives it to a client to keep: the content
	// blocks of Messages, the output items of Responses, the one message of Chat.
	Native []map[string]any
	// Faults are what an SDK of the API would fail on, or misread. Tolerated is
	// what OpenAI's SDKs fail on and the harness reads all the same.
	Faults, Tolerated []string
}

// ReplyCall is a tool call a client got.
type ReplyCall struct{ ID, Namespace, Name, Arguments string }

func (reply *Reply) fault(format string, args ...any) {
	reply.Faults = append(reply.Faults, fmt.Sprintf(format, args...))
}

// call takes a finished tool call, whose arguments have to be a JSON object.
func (reply *Reply) call(call ReplyCall, prefix string) {
	if call.Name == "" || call.ID == "" || !strings.HasPrefix(call.ID, prefix) {
		reply.fault("a tool call without a name or an id of its own: %+v", call)
	}
	if len(object(json.RawMessage(call.Arguments))) == 0 && strings.TrimSpace(call.Arguments) != "{}" {
		reply.fault("the arguments of %s are no JSON object: %q", call.Name, call.Arguments)
	}
	for _, earlier := range reply.Calls {
		if earlier.ID == call.ID {
			reply.fault("two tool calls under one id: %s", call.ID)
		}
	}
	reply.Calls = append(reply.Calls, call)
}

// event is one server-sent event and the members of its JSON.
type event struct {
	name, data string
	members    map[string]json.RawMessage
}

// eventsOf splits a stream the way the SDKs do: at blank lines, with the last
// event finished by one too.
func (reply *Reply) eventsOf(body []byte) []event {
	stream := strings.ReplaceAll(string(body), "\r\n", "\n")
	if stream != "" && !strings.HasSuffix(stream, "\n\n") {
		reply.fault("the stream breaks off inside an event: %q", stream[max(0, len(stream)-80):])
	}
	var events []event
	for _, block := range strings.Split(stream, "\n\n") {
		var next event
		for _, line := range strings.Split(block, "\n") {
			if value, ok := strings.CutPrefix(line, "event:"); ok {
				next.name = strings.TrimSpace(value)
			} else if value, ok := strings.CutPrefix(line, "data:"); ok {
				next.data += strings.TrimPrefix(value, " ")
			} else if line != "" && !strings.HasPrefix(line, ":") {
				reply.fault("a line that is no field of an event: %q", line)
			}
		}
		if next.data == "" {
			continue
		}
		next.members = object(json.RawMessage(next.data))
		if next.members == nil && next.data != "[DONE]" {
			reply.fault("an event that is no JSON: %q", next.data)
			continue
		}
		events = append(events, next)
	}
	return events
}

// count is a token count, which has to be there.
func (reply *Reply) count(usage map[string]json.RawMessage, name string) int {
	var value int
	if json.Unmarshal(usage[name], &value) != nil || !given(usage[name]) {
		reply.fault("usage has no %s", name)
	}
	return value
}

// ReadMessages reads a Messages reply as Anthropic's SDK does.
// https://platform.claude.com/docs/en/build-with-claude/streaming#event-types
func ReadMessages(body []byte, stream bool) *Reply {
	reply := &Reply{}
	if stream {
		body = reply.messageOf(reply.eventsOf(body))
	}
	message := object(body)
	if text(message["type"]) != "message" || text(message["role"]) != "assistant" || !strings.HasPrefix(text(message["id"]), "msg_") {
		reply.fault("no message: %s", body)
		return reply
	}
	stop := text(message["stop_reason"])
	for _, raw := range list(message["content"]) {
		block := object(raw)
		var native map[string]any
		_ = json.Unmarshal(raw, &native)
		reply.Native = append(reply.Native, native)
		switch kind := text(block["type"]); kind {
		case "text":
			reply.Text += text(block["text"])
		case "thinking":
			reply.Thinking += text(block["thinking"])
			reply.Seen = reply.Thinking
			if block["signature"] == nil {
				reply.fault("a thinking block without a signature")
			}
		case "tool_use":
			reply.call(ReplyCall{ID: text(block["id"]), Name: text(block["name"]), Arguments: Ordered(block["input"])}, "toolu_")
			native["input"] = json.RawMessage(Ordered(block["input"]))
		case "redacted_thinking":
		default:
			reply.fault("a block of the unknown type %q", kind)
		}
	}
	if len(reply.Calls) > 0 != (stop == "tool_use") {
		reply.fault("stop_reason %q with %d tool calls", stop, len(reply.Calls))
	}
	usage := object(message["usage"])
	reply.Usage = Usage{
		Read: reply.count(usage, "cache_read_input_tokens"), Written: reply.count(usage, "cache_creation_input_tokens"),
		Output: reply.count(usage, "output_tokens"),
	}
	reply.Usage.Input = reply.count(usage, "input_tokens") + reply.Usage.Read + reply.Usage.Written
	return reply
}

// messageOf puts a stream's events together to the message they stand for.
func (reply *Reply) messageOf(events []event) []byte {
	var message map[string]any
	var blocks []map[string]any
	usage, partial, open, done := map[string]any{}, "", false, false
	for _, next := range events {
		kind := text(next.members["type"])
		if next.name != kind {
			reply.fault("event %q holds data of type %q", next.name, kind)
		}
		if kind == "ping" {
			continue
		}
		if done {
			reply.fault("%s after message_stop", kind)
		}
		if message == nil && kind != "message_start" {
			reply.fault("%s before message_start", kind)
			return nil
		}
		var index int
		_ = json.Unmarshal(next.members["index"], &index)
		switch kind {
		case "message_start":
			if message != nil {
				reply.fault("two message_start")
			}
			_ = json.Unmarshal(next.members["message"], &message)
			merge(usage, object(next.members["message"])["usage"])
		case "content_block_start":
			if open || index != len(blocks) {
				reply.fault("content_block_start of block %d with %d blocks so far, one open: %t", index, len(blocks), open)
			}
			var block map[string]any
			_ = json.Unmarshal(next.members["content_block"], &block)
			if block["type"] == "thinking" {
				if block["thinking"] != "" || block["signature"] != "" {
					reply.fault("a thinking block that doesn't start empty: a client may join its start and its deltas")
				}
				block["thinking"], block["signature"] = "", "" // Claude Code reads the deltas alone.
			}
			blocks, partial, open = append(blocks, block), "", true
		case "content_block_delta":
			if !open || index != len(blocks)-1 {
				reply.fault("a delta for block %d, which is not open", index)
				continue
			}
			reply.delta(blocks[index], object(next.members["delta"]), &partial)
		case "content_block_stop":
			if !open || index != len(blocks)-1 {
				reply.fault("content_block_stop of block %d, which is not open", index)
				continue
			}
			if blocks[index]["type"] == "tool_use" && partial != "" {
				if object(json.RawMessage(partial)) == nil {
					reply.fault("the arguments of %v are no JSON object: %q", blocks[index]["name"], partial)
					partial = "{}"
				}
				blocks[index]["input"] = json.RawMessage(partial)
			}
			open = false
		case "message_delta":
			merge(usage, next.members["usage"])
			delta := object(next.members["delta"])
			message["stop_reason"] = text(delta["stop_reason"])
		case "message_stop":
			done = true
		default:
			reply.fault("the event %s: %s", kind, next.data)
		}
	}
	if !done || open {
		reply.fault("the stream ends without message_stop, or with a block open")
	}
	if message == nil {
		return nil
	}
	message["content"], message["usage"] = blocks, usage
	return []byte(Encode(message))
}

// delta adds to an open block what a delta brings, which has to fit its type.
func (reply *Reply) delta(block map[string]any, delta map[string]json.RawMessage, partial *string) {
	kind := text(delta["type"])
	member := map[string]string{"text_delta": "text", "thinking_delta": "thinking", "signature_delta": "signature"}[kind]
	owner := map[string]string{"text_delta": "text", "thinking_delta": "thinking", "signature_delta": "thinking", "input_json_delta": "tool_use"}[kind]
	if kind == "thinking_delta" && block["type"] == "redacted_thinking" && text(delta["thinking"]) == "" {
		return // how much is behind it
	}
	if owner != block["type"] {
		reply.fault("a %s in a block of type %v", kind, block["type"])
		return
	}
	if kind == "input_json_delta" {
		*partial += text(delta["partial_json"])
		return
	}
	before, _ := block[member].(string)
	if kind == "signature_delta" {
		before = ""
	}
	block[member] = before + text(delta[member])
}

func merge(into map[string]any, raw json.RawMessage) {
	for name, value := range object(raw) {
		into[name] = value
	}
}

// ReadChat reads a Chat Completions reply as OpenAI's SDK and OpenCode's own
// reader do (packages/ai/src/protocols/openai-chat.ts at v2.6.6), and takes
// several tool calls in one chunk for a fault: Antigravity 1.6.5 makes the
// first alone and doesn't say so.
func ReadChat(body []byte, stream bool) *Reply {
	reply := &Reply{}
	if stream {
		body = reply.completionOf(reply.eventsOf(body))
	}
	completion := object(body)
	choices := list(completion["choices"])
	if len(choices) != 1 || text(completion["object"]) != "chat.completion" || text(completion["id"]) == "" {
		reply.fault("no completion with one choice: %s", body)
		return reply
	}
	choice := object(choices[0])
	message := object(choice["message"])
	var native map[string]any
	_ = json.Unmarshal(choice["message"], &native)
	reply.Native = []map[string]any{native}
	reply.Text, reply.Thinking = text(message["content"]), text(message["reasoning_content"])
	reply.Seen = reply.Thinking
	for _, raw := range list(message["tool_calls"]) {
		call := object(raw)
		function := object(call["function"])
		if text(call["type"]) != "function" {
			reply.fault("a tool call of the type %q", text(call["type"]))
		}
		reply.call(ReplyCall{ID: text(call["id"]), Name: text(function["name"]), Arguments: text(function["arguments"])}, "")
	}
	if stop := text(choice["finish_reason"]); len(reply.Calls) > 0 != (stop == "tool_calls") {
		reply.fault("finish_reason %q with %d tool calls", stop, len(reply.Calls))
	}
	usage := object(completion["usage"])
	reply.Usage = Usage{
		Input: reply.count(usage, "prompt_tokens"), Output: reply.count(usage, "completion_tokens"),
		Read: reply.count(object(usage["prompt_tokens_details"]), "cached_tokens"),
	}
	if total := reply.count(usage, "total_tokens"); total != reply.Usage.Input+reply.Usage.Output {
		reply.fault("total_tokens is %d for %d and %d", total, reply.Usage.Input, reply.Usage.Output)
	}
	return reply
}

// completionOf puts a stream's chunks together.
func (reply *Reply) completionOf(events []event) []byte {
	message := map[string]any{"role": "assistant", "content": nil}
	completion := map[string]any{"object": "chat.completion"}
	var calls []map[string]any
	var details []json.RawMessage
	finish, done := "", false
	add := func(member string, raw json.RawMessage) {
		if value := text(raw); value != "" {
			before, _ := message[member].(string)
			message[member] = before + value
		}
	}
	for _, next := range events {
		if done {
			reply.fault("%q after [DONE]", next.data)
		}
		if next.data == "[DONE]" {
			done = true
			continue
		}
		if given(next.members["error"]) || text(next.members["object"]) != "chat.completion.chunk" {
			reply.fault("no chunk: %s", next.data)
			continue
		}
		if id := text(next.members["id"]); completion["id"] != nil && completion["id"] != id {
			reply.fault("chunks of two completions: %v and %s", completion["id"], id)
		} else {
			completion["id"] = id
		}
		if given(next.members["usage"]) {
			completion["usage"] = next.members["usage"]
		}
		for _, raw := range list(next.members["choices"]) {
			choice := object(raw)
			delta := object(choice["delta"])
			add("content", delta["content"])
			add("reasoning_content", delta["reasoning_content"])
			details = append(details, list(delta["reasoning_details"])...)
			if finish != "" && (len(list(delta["tool_calls"])) > 0 || text(delta["content"]) != "") {
				reply.fault("content after the finish reason: %s", next.data)
			}
			if sent := len(list(delta["tool_calls"])); sent > 1 {
				reply.fault("%d tool calls in one chunk", sent)
			}
			calls = reply.callDeltas(calls, list(delta["tool_calls"]))
			if given(choice["finish_reason"]) {
				if finish != "" {
					reply.fault("two finish reasons")
				}
				finish = text(choice["finish_reason"])
			}
		}
	}
	if !done || finish == "" {
		reply.fault("the stream ends without a finish reason and [DONE]")
	}
	if len(calls) > 0 {
		message["tool_calls"] = calls
	}
	if len(details) > 0 {
		message["reasoning_details"] = details
	}
	completion["choices"] = []any{map[string]any{"index": 0, "message": message, "finish_reason": finish}}
	return []byte(Encode(completion))
}

// callDeltas adds fragments of tool calls to the calls they belong to. The
// first of a call names it. OpenCode finds the call of a fragment without an
// index by its id, and takes one without either for the latest call's. OpenAI's
// SDKs throw:
// https://github.com/openai/openai-python/blob/main/src/openai/lib/streaming/_deltas.py
func (reply *Reply) callDeltas(calls []map[string]any, deltas []json.RawMessage) []map[string]any {
	for _, raw := range deltas {
		delta := object(raw)
		function := object(delta["function"])
		index := len(calls) - 1
		if id := text(delta["id"]); id != "" {
			if index = slices.IndexFunc(calls, func(call map[string]any) bool { return call["id"] == id }); index < 0 {
				index = len(calls)
			}
		}
		if given(delta["index"]) {
			_ = json.Unmarshal(delta["index"], &index)
		} else {
			reply.Tolerated = append(reply.Tolerated, fmt.Sprintf("Expected list delta entry to have an `index` key: %s", raw))
		}
		if index < 0 || index > len(calls) {
			reply.fault("a tool call delta for call %d of %d", index, len(calls))
			continue
		}
		if index == len(calls) {
			if text(delta["id"]) == "" || text(function["name"]) == "" {
				reply.fault("tool call delta is missing id or name: %s", raw)
			}
			calls = append(calls, map[string]any{
				"id": text(delta["id"]), "type": text(delta["type"]), "function": map[string]any{"name": text(function["name"]), "arguments": ""},
			})
		} else if id := text(delta["id"]); id != "" && id != calls[index]["id"] {
			reply.fault("call %d changes its id from %v to %s", index, calls[index]["id"], id)
		}
		written := calls[index]["function"].(map[string]any)
		written["arguments"] = written["arguments"].(string) + text(function["arguments"])
		if given(delta["extra_content"]) {
			calls[index]["extra_content"] = delta["extra_content"]
		}
	}
	return calls
}
