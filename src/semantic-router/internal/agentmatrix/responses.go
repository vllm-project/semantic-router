package agentmatrix

import (
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"slices"
	"strings"
)

// Responses is OpenAI's Responses API in front of a reasoning model of the
// GPT-6 generation, for a client that keeps the conversation itself
// (store: false).
type Responses struct {
	// Pins is a gateway in front of the models that takes a conversation to the
	// deployment which the ids of its items come from, and has one model there. It
	// asks for the encrypted reasoning by itself, so everybody gets that.
	Pins bool
	// Older is GPT-5 or a GPT-5 Codex model. It takes an additional_tools item, but
	// wants a call of such a tool back with the namespace it gave it.
	Older bool
}

func (Responses) cache() promptCache {
	return &endingCache{held: map[[32]byte]bool{}, minimum: 1024}
}

// openAIUnknown is how OpenAI refuses a member its API does not define:
// https://github.com/nadeko-bot/nadekobot/issues/34
const openAIUnknown = "Unknown parameter: '%s'."

var (
	openAIName = regexp.MustCompile(`^[a-zA-Z0-9_-]+$`)
	// responsesItems are the members of the input items an agent sends:
	// https://developers.openai.com/api/reference/resources/responses/methods/create
	responsesItems = map[string][]string{
		"message":              {"type", "id", "role", "content", "status", "phase"},
		"reasoning":            {"type", "id", "summary", "content", "encrypted_content", "status"},
		"function_call":        {"type", "id", "call_id", "name", "namespace", "arguments", "status"},
		"function_call_output": {"type", "id", "call_id", "output", "status"},
		"additional_tools":     {"type", "id", "role", "tools"},
		"configuration_update": {"type", "id", "reasoning"},
	}
	// "GPT-6.2 Astra and GPT-6.2 Sol reject requests that set reasoning.effort
	// (Responses) or reasoning_effort (Chat Completions) to none."
	// https://developers.openai.com/api/docs/guides/reasoning#reasoning-effort
	responsesEfforts = []string{"low", "medium", "high", "xhigh", "max"}
	// responsesPrefixes are what the ids of a model's own items begin with. The
	// API refuses another: "Invalid 'input[2].id': 'call_1'. Expected an ID that
	// begins with 'fc'."
	responsesPrefixes = map[string]string{"message": "msg", "reasoning": "rs", "function_call": "fc"}
	responsesParts    = map[string][]string{
		"input_text":   {"type", "text"},
		"output_text":  {"type", "text", "annotations", "logprobs"},
		"refusal":      {"type", "refusal"},
		"input_image":  {"type", "image_url", "file_id", "detail"},
		"input_file":   {"type", "file_id", "file_data", "file_url", "filename", "detail"},
		"summary_text": {"type", "text"},
	}
)

// responsesRequest is a Responses request while it is read.
type responsesRequest struct {
	*exchange
	prompt Prompt
	items  []responsesItem
	older  bool
	pins   bool
	joined map[string]bool // the tools of additional_tools items
	calls  map[string]bool // the call ids the input has a call for
	open   []string        // calls without their output
	// reasoning are the ids of the reasoning items since the last input of the
	// user's or a tool's.
	reasoning map[string]bool
}

type responsesItem struct {
	at, kind, id string
	members      map[string]json.RawMessage
}

func (gpt Responses) read(x *exchange) Prompt {
	c := &responsesRequest{exchange: x, older: gpt.Older, pins: gpt.Pins, joined: map[string]bool{}, calls: map[string]bool{}, reasoning: map[string]bool{}}
	c.only("", x.members, "model", "input", "instructions", "tools", "tool_choice", "parallel_tool_calls", "max_output_tokens",
		"max_tool_calls", "metadata", "previous_response_id", "prompt_cache_key", "prompt_cache_options", "prompt_cache_retention",
		"reasoning", "safety_identifier", "service_tier", "store", "stream", "stream_options", "temperature", "text", "top_logprobs",
		"top_p", "truncation", "user", "include", "background", "conversation", "context_management", "moderation", "prompt",
		"client_metadata") // Codex sends it to api.openai.com: codex-rs/codex-api/src/common.rs at rust-v0.179.0
	// "Unsupported parameter: 'temperature' is not supported with this model."
	for _, name := range []string{"temperature", "top_p"} {
		if given(x.members[name]) {
			c.refuse("Unsupported parameter: '%s' is not supported with this model.", name)
		}
	}
	reasoning, words := object(x.members["reasoning"]), object(x.members["text"])
	c.Effort = text(reasoning["effort"])
	x.asks("reasoning.effort", reasoning["effort"], responsesEfforts)
	c.only("reasoning", reasoning, "effort", "summary", "context")
	// https://developers.openai.com/api/docs/guides/prompt-caching#which-settings-affect-the-cached-prefix
	c.prompt = append(c.prompt, Piece{
		// "Common reason to change prefix": "Changing reasoning effort".
		// https://developers.openai.com/api/docs/guides/keep-prefix-unchanged
		Kind: PieceSettings, At: "reasoning, text, parallel_tool_calls", binds: true,
		Text: fmt.Sprintf("[effort %s, text %s, parallel %s]", text(reasoning["effort"]), Sorted(x.members["text"]), string(x.members["parallel_tool_calls"])),
	})
	c.only("text", words, "format", "verbosity")
	for index, raw := range list(x.members["tools"]) {
		c.tool(fmt.Sprintf("tools[%d]", index), "", object(raw))
	}
	c.input()
	// Since GPT-6.2 the instructions follow the input, past every place a
	// cached prefix can end:
	// https://developers.openai.com/api/docs/guides/prompt-caching#how-prefix-matching-works
	if instructions := text(x.members["instructions"]); instructions != "" {
		c.prompt = append(c.prompt, Piece{Kind: PieceSystem, At: "instructions", Said: instructions, Text: "\n[instructions] " + instructions})
	}
	return c.prompt
}

func (c *responsesRequest) only(at string, members map[string]json.RawMessage, known ...string) {
	for _, name := range sortedNames(members) {
		if !slices.Contains(known, name) {
			c.refuse(openAIUnknown, strings.TrimPrefix(at+"."+name, "."))
		}
	}
}

// tool reads a function, or a namespace's functions.
func (c *responsesRequest) tool(at, namespace string, tool map[string]json.RawMessage) {
	name := text(tool["name"])
	if !openAIName.MatchString(name) || len(name) > 64 {
		c.refuse("Invalid '%s.name': string does not match pattern. Expected a string that matches the pattern '^[a-zA-Z0-9_-]+$'.", at)
	}
	if text(tool["type"]) == "namespace" {
		c.only(at, tool, "type", "name", "description", "tools")
		for index, raw := range list(tool["tools"]) {
			c.tool(fmt.Sprintf("%s.tools[%d]", at, index), name, object(raw))
		}
		return
	}
	c.only(at, tool, "type", "name", "description", "parameters", "strict", "defer_loading", "output_schema")
	if text(tool["type"]) != "function" {
		c.refuse("Invalid value: '%s'. Supported values are: 'function', 'namespace' and the hosted tools.", text(tool["type"]))
	}
	opening := fmt.Sprintf("\n[tool %s.%s] %s ", namespace, name, text(tool["description"]))
	c.prompt = append(c.prompt, Piece{
		Kind: PieceTool, At: at, Name: name, ID: namespace, Said: Ordered(tool["parameters"]),
		Text: opening + Ordered(tool["parameters"]), meaning: opening + Sorted(tool["parameters"]),
	})
}

// input reads the conversation item by item.
func (c *responsesRequest) input() {
	if raw := c.members["input"]; list(raw) == nil {
		c.prompt.turn("user", "input")
		c.prompt = append(c.prompt, Piece{Kind: PieceUser, At: "input", Said: text(raw), Text: text(raw), ends: true})
		return
	}
	for index, raw := range list(c.members["input"]) {
		members := object(raw)
		item := responsesItem{at: fmt.Sprintf("input[%d]", index), kind: text(members["type"]), id: text(members["id"]), members: members}
		if item.kind == "" {
			item.kind = "message"
		}
		c.items = append(c.items, item)
	}
	for index, item := range c.items {
		known := responsesItems[item.kind]
		if known == nil {
			c.refuse("Invalid value: '%s'. Supported values are the types of input items.", item.kind)
			continue
		}
		c.only(item.at, item.members, known...)
		c.identity(item)
		switch item.kind {
		case "message":
			c.message(item)
		case "reasoning":
			c.sealed(item, index)
		case "function_call":
			c.call(item)
		case "function_call_output":
			c.output(item, index)
		case "additional_tools":
			// The tools join from here on:
			// https://developers.openai.com/api/docs/guides/keep-prefix-unchanged
			if role := text(item.members["role"]); role != "" && role != "developer" {
				c.refuse("Invalid value: '%s'. Supported values are: 'developer'.", role)
			}
			for index, raw := range list(item.members["tools"]) {
				c.tool(fmt.Sprintf("%s.tools[%d]", item.at, index), "", object(raw))
				c.joined[text(object(raw)["name"])] = true
			}
		case "configuration_update":
			c.updated(item, index)
		}
	}
	for _, id := range c.open {
		c.refuse("No tool output found for function call %s.", id)
	}
	c.opening()
}

// opening marks the end of the developer messages that open the conversation,
// where a cached prefix can end too.
func (c *responsesRequest) opening() {
	last := -1
	for index, piece := range c.prompt {
		if piece.Kind == PieceSystem {
			last = index
		} else if piece.Kind != PieceTurn && piece.Kind != PieceTool && piece.Kind != PieceSettings {
			break
		}
	}
	if last >= 0 {
		c.prompt[last].ends = true
	}
}

// identity checks an item's id: its length, what it begins with, which counts
// for a user's message as well, and that the reasoning which produced the item
// comes with it. The last is #9028: "Item 'msg_…' of type 'message' was
// provided without its required 'reasoning' item: 'rs_…'."
func (c *responsesRequest) identity(item responsesItem) {
	if len(item.id) > 64 {
		c.refuse("Invalid '%s.id': string too long. Expected a string with maximum length 64, but got a string with length %d instead.", item.at, len(item.id))
	}
	made := item.kind != "message" || text(item.members["role"]) == "assistant"
	if prefix := responsesPrefixes[item.kind]; item.id != "" && !strings.HasPrefix(item.id, prefix) {
		c.refuse("Invalid '%s.id': '%s'. Expected an ID that begins with '%s'.", item.at, item.id, prefix)
	}
	if giver := c.session.sealed[item.id].model; c.pins && item.id != "" && giver != "" && giver != c.Model {
		c.status = http.StatusServiceUnavailable
		c.refuse("The conversation's pinned deployment is temporarily unavailable. Retry the request.")
	}
	if source := c.session.sealed[item.id].id; item.kind != "reasoning" && item.id != "" && source != "" && !c.reasoning[source] {
		c.refuse("Item '%s' of type '%s' was provided without its required 'reasoning' item: '%s'.", item.id, item.kind, source)
	}
	if item.kind == "function_call_output" || item.kind == "message" && !made {
		c.reasoning = map[string]bool{}
	}
}

func (c *responsesRequest) message(item responsesItem) {
	role := text(item.members["role"])
	kind, direction := PieceUser, "input_text"
	switch role {
	case "assistant":
		kind, direction = PieceText, "output_text"
	case "system", "developer":
		kind, role = PieceSystem, "developer" // one role to the model
	case "user":
	default:
		c.refuse("Invalid value: '%s'. Supported values are: 'assistant', 'system', 'developer', and 'user'.", role)
	}
	c.prompt.turn(role, item.at)
	parts := list(item.members["content"])
	if parts == nil {
		parts = []json.RawMessage{json.RawMessage(Encode(map[string]any{"type": direction, "text": text(item.members["content"])}))}
	}
	for index, raw := range parts {
		at, part := fmt.Sprintf("%s.content[%d]", item.at, index), object(raw)
		known := responsesParts[text(part["type"])]
		if known == nil || strings.HasSuffix(text(part["type"]), "_text") && text(part["type"]) != direction {
			c.refuse("Invalid value: '%s'. Supported values are: '%s' and others.", text(part["type"]), direction)
		}
		c.only(at, part, known...)
		said := text(part["text"]) + picture(part)
		if said == "" {
			said = Ordered(raw)
		}
		c.prompt = append(c.prompt, Piece{Kind: kind, At: at, Said: said, Text: "\n" + said + c.phase(item, said)})
	}
	if kind == PieceUser && len(parts) > 0 {
		c.prompt[len(c.prompt)-1].ends = true
	}
}

// phase reads what an assistant message is, commentary or the final answer.
// The API takes a message without it, and the model does worse:
// https://developers.openai.com/api/docs/guides/reasoning#phase-parameter
func (c *responsesRequest) phase(item responsesItem, said string) string {
	if value := text(item.members["phase"]); value != "" {
		return "\n[phase " + value + "]"
	}
	if c.session.sealed[phaseOf+said].model == c.Model {
		c.Lost = append(c.Lost, item.at+": the phase of a message of the model's own")
	}
	return ""
}

const phaseOf = "the phase of "

// sealed reads a reasoning item. The API has to know its ciphertext, and an
// item of the reply has to follow it. Reasoning whose history changed is left
// out without an error (input_transformations):
// https://developers.openai.com/api/docs/guides/reasoning#reasoning-item-removal-across-requests
func (c *responsesRequest) sealed(item responsesItem, index int) {
	next := ""
	if index+1 < len(c.items) {
		next = c.items[index+1].kind
		if next == "message" && text(c.items[index+1].members["role"]) != "assistant" {
			next = ""
		}
	}
	if next != "message" && next != "function_call" && next != "reasoning" {
		c.refuse("Item '%s' of type 'reasoning' was provided without its required following item.", item.id)
	}
	c.reasoning[item.id] = true
	state := text(item.members["encrypted_content"])
	made, known := c.session.sealed[state]
	c.prompt.turn("assistant", item.at)
	switch {
	case state == "":
		c.refuse("Item with id '%s' not found. Items are not persisted when `store` is set to false. Try again with `store` set to true, or remove this item from your input.", item.id)
		return
	case !known:
		c.refuse("The encrypted content for item %s could not be verified. Reason: Encrypted content could not be decrypted or parsed.", item.id)
		return
	case made.model != c.Model:
		return // model_mismatch: another model's reasoning is left out
	case made.bound != binding(c.prompt):
		c.Lost = append(c.Lost, item.at+": reasoning removed, prefix_mismatch")
		return
	}
	c.thinking = state
	c.prompt = append(c.prompt, Piece{Kind: PieceThinking, At: item.at, ID: state, Text: "\n[reasoning] " + state})
}

// updated reads a change of the effort, which counts from its place on:
// https://developers.openai.com/api/docs/guides/reasoning#change-reasoning-mid-conversation
func (c *responsesRequest) updated(item responsesItem, index int) {
	if c.session.steady {
		c.refuse("The 'configuration_update' item type is not supported with this model.")
	}
	reasoning := object(item.members["reasoning"])
	c.only(item.at+".reasoning", reasoning, "effort")
	c.asks(item.at+".reasoning.effort", reasoning["effort"], responsesEfforts)
	if index > 0 && c.items[index-1].kind == item.kind {
		c.refuse("Invalid '%s': a 'configuration_update' item cannot directly follow another one.", item.at)
	}
	c.Effort = text(reasoning["effort"])
	c.prompt = append(c.prompt, Piece{Kind: PieceSettings, At: item.at, Text: "\n[effort " + c.Effort + "]", binds: true})
}

func (c *responsesRequest) call(item responsesItem) {
	id := text(item.members["call_id"])
	if len(id) > 64 {
		c.refuse("Invalid '%s.call_id': string too long. Expected a string with maximum length 64, but got a string with length %d instead.", item.at, len(id))
	}
	c.calls[id] = true
	c.open = append(c.open, id)
	arguments, name := text(item.members["arguments"]), text(item.members["name"])
	if c.older && c.joined[name] && text(item.members["namespace"]) == "" {
		c.refuse("Missing namespace for function_call '%s'", name)
	}
	c.prompt.turn("assistant", item.at)
	c.prompt = append(c.prompt, Piece{
		Kind: PieceCall, At: item.at, ID: id, Name: name, Said: arguments,
		Text: fmt.Sprintf("\n[call %s %s.%s] %s", id, text(item.members["namespace"]), name, arguments),
	})
}

func (c *responsesRequest) output(item responsesItem, index int) {
	id := text(item.members["call_id"])
	if !c.calls[id] {
		c.refuse("No tool call found for function call output with call_id %s.", id)
	}
	c.open = slices.DeleteFunc(c.open, func(open string) bool { return open == id })
	said := text(item.members["output"])
	for _, raw := range list(item.members["output"]) {
		said += text(object(raw)["text"]) + picture(object(raw))
	}
	c.prompt.turn("tool", item.at)
	c.prompt = append(c.prompt, Piece{
		Kind: PieceResult, At: item.at, ID: id, Said: said, Text: fmt.Sprintf("\n[result %s] %s", id, said),
		ends: index+1 == len(c.items) || c.items[index+1].kind != "function_call_output",
	})
}

// write answers as the API does: reasoning whose text stays with OpenAI, a
// message with its phase, the calls.
// shows gives a summary of the reasoning, a quiet one when the request asks for it.
// https://developers.openai.com/api/docs/guides/reasoning#reasoning-summaries
func (Responses) shows(x *exchange) string {
	if !x.session.quiet || given(object(x.members["reasoning"])["summary"]) {
		return x.Step.Thinking
	}
	return ""
}

func (Responses) remembers() bool { return true }
func (Responses) oneSystem() bool { return false }

func (gpt Responses) write(x *exchange) {
	var output []map[string]any
	reasoning := ""
	if x.Step.Thinking != "" {
		reasoning = "rs_0" + x.name("rs", 0, 48)
		x.session.sealed[reasoning] = seal{model: x.Model}
		state := x.opaque("gAAAAA", 300)
		x.seal(state, "")
		summary := []any{}
		if x.Shown != "" {
			summary = []any{map[string]any{"type": "summary_text", "text": x.Shown}}
		}
		item := map[string]any{"type": "reasoning", "id": reasoning, "summary": summary, "content": []any{}}
		// https://developers.openai.com/api/docs/guides/reasoning#encrypted-reasoning-items
		if gpt.Pins || strings.Contains(string(x.members["include"]), `"reasoning.encrypted_content"`) {
			item["encrypted_content"] = state
		}
		output = append(output, item)
	}
	own := func(id string) string {
		x.session.sealed[id] = seal{model: x.Model, id: reasoning}
		return id
	}
	if x.Step.Text != "" {
		stage := "final_answer"
		if len(x.Step.Calls) > 0 {
			stage = "commentary"
		}
		x.session.sealed[phaseOf+x.Step.Text] = seal{model: x.Model}
		output = append(output, map[string]any{
			"type": "message", "id": own("msg_0" + x.name("msg", 0, 48)), "role": "assistant", "status": "completed", "phase": stage,
			"content": []any{map[string]any{"type": "output_text", "text": x.Step.Text, "annotations": []any{}, "logprobs": []any{}}},
		})
	}
	for index, call := range x.Step.Calls {
		item := map[string]any{
			"type": "function_call", "id": own("fc_0" + x.name("fc", index, 48)), "call_id": "call_" + x.name("call", index, 24),
			"name": find(x.Prompt, call.Tool), "arguments": call.Arguments, "status": "completed",
		}
		for _, piece := range x.Prompt {
			if piece.Kind == PieceTool && piece.Name == item["name"] && piece.ID != "" {
				item["namespace"] = piece.ID
			}
		}
		output = append(output, item)
	}
	response := map[string]any{
		"id": "resp_0" + x.name("resp", 0, 48), "object": "response", "created_at": 1_798_000_000, "status": "completed", "model": x.Model,
		"output": output, "store": false, "error": nil, "incomplete_details": nil,
		"usage": map[string]any{
			"input_tokens": x.Usage.Input, "input_tokens_details": map[string]any{"cached_tokens": x.Usage.Read, "cache_write_tokens": x.Usage.Written},
			"output_tokens": x.Usage.Output, "output_tokens_details": map[string]any{"reasoning_tokens": x.Usage.Reasoning},
			"total_tokens": x.Usage.Input + x.Usage.Output,
		},
	}
	if x.stream {
		x.events(true, responsesStream(response, output)...)
		return
	}
	x.reply(response)
}

// responsesStream is a response as events, numbered as they are sent:
// https://developers.openai.com/api/docs/guides/streaming-responses
func responsesStream(response map[string]any, output []map[string]any) []map[string]any {
	begun := map[string]any{}
	for name, value := range response {
		begun[name] = value
	}
	begun["status"], begun["output"], begun["usage"] = "in_progress", []any{}, nil
	events := []map[string]any{{"type": "response.created", "response": begun}, {"type": "response.in_progress", "response": begun}}
	for index, item := range output {
		opened := map[string]any{}
		for name, value := range item {
			opened[name] = value
		}
		about := func(kind string, more map[string]any) map[string]any {
			event := map[string]any{"type": kind, "output_index": index, "item_id": item["id"]}
			for name, value := range more {
				event[name] = value
			}
			return event
		}
		var deltas []map[string]any
		switch item["type"] {
		case "reasoning":
			opened["summary"] = []any{}
			if state, sent := item["encrypted_content"].(string); sent {
				opened["encrypted_content"] = state[:len(state)/2] // another one than at its end
			}
			for part, summary := range item["summary"].([]any) {
				said := summary.(map[string]any)["text"].(string)
				deltas = append(deltas, about("response.reasoning_summary_part.added", map[string]any{"summary_index": part, "part": map[string]any{"type": "summary_text", "text": ""}}))
				for _, half := range halves(said) {
					deltas = append(deltas, about("response.reasoning_summary_text.delta", map[string]any{"summary_index": part, "delta": half}))
				}
				deltas = append(deltas, about("response.reasoning_summary_text.done", map[string]any{"summary_index": part, "text": said}),
					about("response.reasoning_summary_part.done", map[string]any{"summary_index": part, "part": summary}))
			}
		case "message":
			opened["status"], opened["content"] = "in_progress", []any{}
			part := item["content"].([]any)[0].(map[string]any)
			empty := map[string]any{"type": "output_text", "text": "", "annotations": []any{}, "logprobs": []any{}}
			deltas = append(deltas, about("response.content_part.added", map[string]any{"content_index": 0, "part": empty}))
			for _, half := range halves(part["text"].(string)) {
				deltas = append(deltas, about("response.output_text.delta", map[string]any{"content_index": 0, "delta": half, "logprobs": []any{}}))
			}
			deltas = append(deltas, about("response.output_text.done", map[string]any{"content_index": 0, "text": part["text"], "logprobs": []any{}}),
				about("response.content_part.done", map[string]any{"content_index": 0, "part": part}))
		case "function_call":
			opened["status"], opened["arguments"] = "in_progress", ""
			for _, half := range halves(item["arguments"].(string)) {
				deltas = append(deltas, about("response.function_call_arguments.delta", map[string]any{"delta": half}))
			}
			deltas = append(deltas, about("response.function_call_arguments.done", map[string]any{"arguments": item["arguments"]}))
		}
		events = append(events, map[string]any{"type": "response.output_item.added", "output_index": index, "item": opened})
		events = append(events, deltas...)
		events = append(events, map[string]any{"type": "response.output_item.done", "output_index": index, "item": item})
	}
	events = append(events, map[string]any{"type": "response.completed", "response": response})
	for number, event := range events {
		event["sequence_number"] = number
	}
	return events
}
