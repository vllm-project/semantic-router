package agentmatrix

import (
	"encoding/json"
	"strings"
)

// ReadResponses reads a Responses reply as Codex does (codex-rs/codex-api/src/
// sse/responses.rs at rust-v0.179.0), and holds a stream to the order OpenAI's
// SDKs put it together in.
// https://developers.openai.com/api/docs/guides/streaming-responses
func ReadResponses(body []byte, stream bool) *Reply {
	reply := &Reply{}
	if stream {
		body = reply.responseOf(reply.eventsOf(body))
	}
	response := object(body)
	if text(response["object"]) != "response" || text(response["status"]) != "completed" || !strings.HasPrefix(text(response["id"]), "resp_") {
		reply.fault("no completed response: %s", body)
		return reply
	}
	for _, raw := range list(response["output"]) {
		reply.item(raw)
	}
	usage := object(response["usage"])
	reply.Usage = Usage{
		Input: reply.count(usage, "input_tokens"), Output: reply.count(usage, "output_tokens"),
		Read: reply.count(object(usage["input_tokens_details"]), "cached_tokens"), Reasoning: reply.count(object(usage["output_tokens_details"]), "reasoning_tokens"),
	}
	if total := reply.count(usage, "total_tokens"); total != reply.Usage.Input+reply.Usage.Output {
		reply.fault("total_tokens is %d for %d and %d", total, reply.Usage.Input, reply.Usage.Output)
	}
	return reply
}

// item takes a finished output item.
func (reply *Reply) item(raw json.RawMessage) {
	item := object(raw)
	var native map[string]any
	_ = json.Unmarshal(raw, &native)
	reply.Native = append(reply.Native, native)
	kind := text(item["type"])
	if prefix := responsesPrefixes[kind]; prefix == "" || !strings.HasPrefix(text(item["id"]), prefix) {
		reply.fault("an item of type %q with the id %q", kind, text(item["id"]))
	}
	switch kind {
	case "message":
		for _, part := range list(item["content"]) {
			reply.Text += text(object(part)["text"])
		}
	case "reasoning":
		if list(item["summary"]) == nil {
			reply.fault("a reasoning item without a summary")
		}
		for _, part := range list(item["summary"]) {
			reply.Seen += text(object(part)["text"])
		}
		for _, part := range append(list(item["summary"]), list(item["content"])...) {
			reply.Thinking += text(object(part)["text"])
		}
	case "function_call":
		reply.call(ReplyCall{ID: text(item["call_id"]), Namespace: text(item["namespace"]), Name: text(item["name"]), Arguments: text(item["arguments"])}, "")
	}
}

// openItem is an output item of a stream while its events come in.
type openItem struct {
	id, kind string
	parts    []string // the text of each part, by its index
	args     string
	done     bool
}

// responseOf checks a stream's events and returns the response its last one
// carries, whose output has to be the items the stream closed.
func (reply *Reply) responseOf(events []event) []byte {
	var final json.RawMessage
	var items []*openItem
	var closed []string
	number := -1
	for at, next := range events {
		kind := text(next.members["type"])
		if next.name != kind {
			reply.fault("event %q holds data of type %q", next.name, kind)
		}
		if final != nil {
			reply.fault("%s after the end", kind)
		}
		if (at == 0) != (kind == "response.created") {
			reply.fault("%s as event %d", kind, at)
		}
		var sequence int
		if json.Unmarshal(next.members["sequence_number"], &sequence) != nil || sequence <= number {
			reply.fault("%s has the sequence number %d after %d", kind, sequence, number)
		}
		number = sequence
		switch kind {
		case "response.created", "response.in_progress":
		case "response.completed":
			final = next.members["response"]
		case "response.output_item.added":
			item := object(next.members["item"])
			if index := reply.index(next, "output_index"); index != len(items) {
				reply.fault("item %d is added as item %d", index, len(items))
			}
			items = append(items, &openItem{id: text(item["id"]), kind: text(item["type"])})
		case "response.output_item.done":
			index := reply.index(next, "output_index")
			if index < 0 || index >= len(items) || items[index].done {
				reply.fault("item %d is done but not open", index)
				continue
			}
			reply.finished(items[index], object(next.members["item"]))
			items[index].done = true
			closed = append(closed, Sorted(next.members["item"]))
		default:
			reply.about(items, kind, next)
		}
	}
	for index, item := range items {
		if !item.done {
			reply.fault("item %d is never done", index)
		}
	}
	if final == nil {
		reply.fault("stream closed before response.completed")
		return nil
	}
	output := list(object(final)["output"])
	for index, raw := range output {
		if index >= len(closed) || Sorted(raw) != closed[index] {
			reply.fault("response.completed does not hold the item the stream closed: %s", raw)
		}
	}
	if len(output) != len(closed) {
		reply.fault("response.completed holds %d items of %d", len(output), len(closed))
	}
	return final
}

func (reply *Reply) index(next event, name string) int {
	index := -1
	if json.Unmarshal(next.members[name], &index) != nil {
		reply.fault("%s has no %s", next.name, name)
	}
	return index
}

// about takes an event inside an item, which has to be open and of its id.
func (reply *Reply) about(items []*openItem, kind string, next event) {
	index := reply.index(next, "output_index")
	if index < 0 || index >= len(items) || items[index].done {
		reply.fault("%s for item %d, which is not open", kind, index)
		return
	}
	item := items[index]
	if id := text(next.members["item_id"]); id != item.id {
		reply.fault("%s names item %q of %q", kind, id, item.id)
	}
	part := func() *string {
		name := "content_index"
		if strings.Contains(kind, "summary") {
			name = "summary_index"
		}
		if position := reply.index(next, name); position < 0 || position >= len(item.parts) {
			reply.fault("%s for part %d of %d", kind, position, len(item.parts))
			return new(string)
		} else {
			return &item.parts[position]
		}
	}
	switch kind {
	case "response.content_part.added", "response.reasoning_summary_part.added":
		item.parts = append(item.parts, "")
	case "response.output_text.delta", "response.reasoning_text.delta", "response.reasoning_summary_text.delta":
		*part() += text(next.members["delta"])
	case "response.output_text.done", "response.reasoning_text.done", "response.reasoning_summary_text.done":
		if said := *part(); said != text(next.members["text"]) {
			reply.fault("%s says %q after %q", kind, text(next.members["text"]), said)
		}
	case "response.content_part.done", "response.reasoning_summary_part.done":
		if said := *part(); said != text(object(next.members["part"])["text"]) {
			reply.fault("%s holds %s after %q", kind, next.members["part"], said)
		}
	case "response.function_call_arguments.delta":
		item.args += text(next.members["delta"])
	case "response.function_call_arguments.done":
		if item.args != text(next.members["arguments"]) {
			reply.fault("%s holds %s after %q", kind, next.members["arguments"], item.args)
		}
	default:
		reply.fault("the event %s: %s", kind, next.data)
	}
}

// finished compares a done item with what its events brought.
func (reply *Reply) finished(open *openItem, item map[string]json.RawMessage) {
	if text(item["id"]) != open.id || text(item["type"]) != open.kind {
		reply.fault("item %s of type %s is done as %s of type %s", open.id, open.kind, text(item["id"]), text(item["type"]))
	}
	if open.kind == "function_call" && text(item["arguments"]) != open.args {
		reply.fault("the call is done with %q after %q", text(item["arguments"]), open.args)
	}
	for index, part := range append(list(item["summary"]), list(item["content"])...) {
		if index >= len(open.parts) || text(object(part)["text"]) != open.parts[index] {
			reply.fault("item %s is done with a part its events did not bring: %s", open.id, part)
		}
	}
}
