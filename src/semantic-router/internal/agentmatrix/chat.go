package agentmatrix

import (
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strings"
)

// Chat is a provider behind the Chat Completions API. The fields say what it
// demands beyond the API's own rules.
type Chat struct {
	// Strict refuses members the API does not define, as OpenAI, Mistral, Groq
	// and Cerebras do.
	Strict Strict
	// Signs puts the model's state in its tool calls and refuses a call of the
	// turn in progress without it, as Gemini does.
	Signs Signature
	// Reasons returns the model's reasoning as reasoning_content and refuses an
	// assistant message without it, as DeepSeek, Kimi and Reflection do.
	Reasons bool
	// Systems is what becomes of a system message that is not the first message.
	Systems Systems
	// CallIDs is what the provider takes for the id of a tool call.
	CallIDs *regexp.Regexp
	// Efforts are the values of reasoning_effort that the provider takes, any if
	// there are none here. Behind a gateway a model often takes fewer than the
	// API has.
	Efforts []string
	// Blind refuses pictures, as DeepSeek V4 Pro does:
	// https://github.com/vercel/ai/issues/9179
	Blind bool
	// Together streams the calls of a reply whole and in one chunk, with the
	// finish reason and the usage, as Mistral does.
	Together bool
	// Cache is what the provider keeps of a prompt.
	Cache func() promptCache
}

// Strict is how a provider refuses what its API does not define.
type Strict struct {
	// Members are those of a request, none if the provider takes any. Refused are
	// those a provider is known to refuse whose API doesn't list what it takes.
	Members, Refused []string
	// Says is the refusal, with the place of the member.
	Says string
	// Messages says that a message is held to its members too, and Unnamed that
	// it can't say who speaks.
	Messages, Unnamed bool
	// Follows says which roles a message can have behind one of another, nil for
	// any. Its keys are the roles the API knows.
	Follows map[string][]string
}

// Signature is where a provider puts the state a tool call has to bring back.
type Signature string

const (
	// SignedID carries it in the call's id, as gateways in front of Gemini do.
	SignedID Signature = "id"
	// SignedCall carries it beside the call, as Gemini's own OpenAI-compatible
	// endpoint does: tool_calls[].extra_content.google.thought_signature.
	SignedCall Signature = "extra_content"
)

// Systems is a provider's rule for system messages beyond the first message.
type Systems string

const (
	// FollowsEach reads every one where it stands, as OpenAI does.
	FollowsEach Systems = ""
	// RefusesSecond answers with a 400, as the chat templates of Qwen 3.5 and
	// later do, and some gateways in front of Gemini:
	// https://github.com/neondatabase/neon-pkgs/pull/1489
	RefusesSecond Systems = "refuses"
	// ReadsLast forgets all but the last without a word, as Gemini's own
	// OpenAI-compatible endpoint does: https://github.com/gptme/gptme/pull/7182
	ReadsLast Systems = "last"
)

// OpenAIChat is OpenAI's own Chat Completions API.
func OpenAIChat() Chat {
	return Chat{
		Strict: Strict{Says: openAIUnknown, Messages: true, Members: []string{
			"audio", "frequency_penalty", "function_call", "functions", "logit_bias", "logprobs", "max_completion_tokens",
			"max_tokens", "messages", "metadata", "modalities", "model", "moderation", "n", "parallel_tool_calls", "prediction",
			"presence_penalty", "prompt_cache_key", "prompt_cache_options", "prompt_cache_retention", "reasoning_effort", "response_format",
			"safety_identifier", "seed", "service_tier", "stop", "store", "stream", "stream_options", "temperature", "tool_choice", "tools",
			"top_logprobs", "top_p", "user", "verbosity", "web_search_options",
		}},
		CallIDs: regexp.MustCompile(`^.{1,64}$`), Cache: Responses{}.cache,
	}
}

// Mistral is Mistral's own API, with Mistral Large 4. When it was asked, it took
// another model's reasoning_content, although the API doesn't define it, and
// refused the name of who speaks.
func Mistral() Chat {
	return Chat{
		Strict: Strict{
			Says: "body.%s: Extra inputs are not permitted (extra_forbidden)",
			// https://docs.mistral.ai/api/endpoint/chat, and stream_options, which
			// it takes without defining it.
			Members: []string{
				"frequency_penalty", "guardrails", "logprobs", "max_tokens", "messages", "metadata", "min_tokens", "model", "n",
				"parallel_tool_calls", "prediction", "presence_penalty", "prompt_cache_key", "prompt_logprobs", "prompt_mode", "random_seed",
				"reasoning_effort", "repetition_penalty", "response_format", "safe_prompt", "service_tier", "stop", "stream", "stream_options",
				"temperature", "tool_choice", "tools", "top_k", "top_logprobs", "top_p", "top_prompt_logprobs", "watermarking",
			},
			Unnamed: true,
			// _validate_message_order in
			// https://github.com/mistralai/mistral-common/blob/v1.13.1/src/mistral_common/protocol/instruct/validator.py
			// has no system message behind a reply or a result. Large 4 took both, and
			// followed them.
			Follows: map[string][]string{
				"system":    {"user", "assistant", "system"},
				"user":      {"assistant", "system", "user"},
				"assistant": {"assistant", "user", "tool", "system"},
				"tool":      {"assistant", "tool", "user", "system"},
			},
		},
		Efforts:  []string{"low", "medium", "high"},
		Together: true,
		// https://docs.mistral.ai/inference/conversations/advanced/prompt-caching
		Cache: func() promptCache { return &prefixCache{minimum: 64, unit: 64} },
	}
}

// Gemini is Google's Gemini behind Chat Completions.
func Gemini(signs Signature) Chat {
	// 4,096 tokens for Gemini 3 and 4:
	// https://ai.google.dev/gemini-api/docs/caching#implicit-caching
	systems := map[Signature]Systems{SignedCall: ReadsLast, SignedID: RefusesSecond}
	// https://github.com/sipeed/picoclaw/pull/790
	strict := map[Signature]Strict{SignedCall: {
		Says: `Invalid JSON payload received. Unknown name "%s": Cannot find field.`, Refused: []string{"prompt_cache_key"},
	}}
	return Chat{
		Strict: strict[signs], Signs: signs, Systems: systems[signs],
		Cache: func() promptCache { return &prefixCache{minimum: 4096, unit: 1} },
	}
}

// OpenModel is an open model that thinks and reads no pictures, with the efforts of
// DeepSeek V4, on a server that keeps blocks of 16 tokens, as vLLM does.
func OpenModel() Chat {
	return Chat{
		Reasons: true, Blind: true, Systems: RefusesSecond, Efforts: []string{"none", "low", "high", "max"},
		Cache: func() promptCache { return &prefixCache{minimum: 16, unit: 16} },
	}
}

func (chat Chat) cache() promptCache { return chat.Cache() }

// chatRequest is a Chat Completions request while it is read.
type chatRequest struct {
	*exchange
	Chat
	prompt   Prompt
	messages []map[string]json.RawMessage
	open     []string // calls that wait for their result
}

func (chat Chat) read(x *exchange) Prompt {
	c := &chatRequest{exchange: x, Chat: chat}
	c.only("", x.members, c.Strict.Members...)
	for _, name := range c.Strict.Refused {
		if given(x.members[name]) {
			c.refuse(c.Strict.Says, name)
		}
	}
	x.asks("reasoning_effort", x.members["reasoning_effort"], chat.Efforts)
	c.prompt = append(c.prompt, Piece{
		Kind: PieceSettings, At: "reasoning_effort, verbosity, parallel_tool_calls",
		Text: fmt.Sprintf("[effort %s, verbosity %s, parallel %s]", text(x.members["reasoning_effort"]), text(x.members["verbosity"]), string(x.members["parallel_tool_calls"])),
	})
	for index, raw := range list(x.members["tools"]) {
		c.tool(fmt.Sprintf("tools[%d]", index), object(raw))
	}
	for _, raw := range list(x.members["messages"]) {
		c.messages = append(c.messages, object(raw))
	}
	for index, message := range c.messages {
		c.message(index, message)
	}
	c.answered(len(c.messages))
	return c.prompt
}

func (c *chatRequest) only(at string, members map[string]json.RawMessage, known ...string) {
	if len(c.Strict.Members) == 0 || !c.Strict.Messages && messagePlace.MatchString(at) {
		return
	}
	for _, name := range sortedNames(members) {
		if !slices.Contains(known, name) {
			c.refuse(c.Strict.Says, strings.TrimPrefix(at+"."+name, "."))
		}
	}
}

// messagePlace is a message's own place, not that of a part of its content or
// of a call.
var messagePlace = regexp.MustCompile(`^messages\[\d+\]$`)

func (c *chatRequest) tool(at string, tool map[string]json.RawMessage) {
	function := object(tool["function"])
	c.only(at, tool, "type", "function")
	c.only(at+".function", function, "name", "description", "parameters", "strict")
	name := text(function["name"])
	if !openAIName.MatchString(name) || len(name) > 64 {
		c.refuse("Invalid '%s.function.name': string does not match pattern. Expected a string that matches the pattern '^[a-zA-Z0-9_-]+$'.", at)
	}
	opening := fmt.Sprintf("\n[tool %s] %s ", name, text(function["description"]))
	c.prompt = append(c.prompt, Piece{
		Kind: PieceTool, At: at, Name: name, Said: Ordered(function["parameters"]),
		Text: opening + Ordered(function["parameters"]), meaning: opening + Sorted(function["parameters"]),
	})
}

func (c *chatRequest) message(index int, message map[string]json.RawMessage) {
	at, role := fmt.Sprintf("messages[%d]", index), text(message["role"])
	if role != "tool" {
		c.answered(index)
	}
	c.prompt.turn(role, at)
	if follows := c.Strict.Follows; follows != nil {
		if follows[role] == nil {
			c.refuse("Input tag '%s' found using 'role' does not match any of the expected tags (%s)", role, at)
		} else if index > 0 && !slices.Contains(follows[text(c.messages[index-1]["role"])], role) {
			c.refuse("Unexpected role '%s' after role '%s' (%s)", role, text(c.messages[index-1]["role"]), at)
		}
	}
	if c.Strict.Unnamed && given(message["name"]) {
		c.refuse(c.Strict.Says, at+".name")
	}
	switch role {
	case "system", "developer":
		c.only(at, message, "role", "content", "name")
		switch {
		case c.Systems == RefusesSecond && index > 0:
			// src/model-runtime/vllm_srun/testing/data/qwen3_5_chat_template.jinja
			c.refuse("System message must be at the beginning. (%s)", at)
		case c.Systems == ReadsLast:
			c.forget()
		}
		c.said(at, message, PieceSystem)
		// The developer messages that open the conversation are a place where
		// OpenAI's cache can end a prefix.
		if index+1 == len(c.messages) || !slices.Contains([]string{"system", "developer"}, text(c.messages[index+1]["role"])) {
			c.prompt[len(c.prompt)-1].ends = index == 0 || slices.Contains([]string{"system", "developer"}, text(c.messages[index-1]["role"]))
		}
	case "user":
		c.only(at, message, "role", "content", "name")
		c.said(at, message, PieceUser)
		c.prompt[len(c.prompt)-1].ends = true
	case "assistant":
		c.only(at, message, "role", "content", "name", "refusal", "tool_calls", "audio", "annotations")
		c.assistant(at, index, message)
	case "tool":
		c.only(at, message, "role", "content", "tool_call_id")
		c.result(at, index, message)
	default:
		c.refuse("Invalid value: '%s'. Supported values are: 'system', 'assistant', 'user', 'tool', and 'developer'.", role)
	}
}

// forget takes the system messages so far out of the prompt.
func (c *chatRequest) forget() {
	c.prompt = slices.DeleteFunc(c.prompt, func(piece Piece) bool {
		if piece.Kind == PieceSystem {
			c.Lost = append(c.Lost, fmt.Sprintf("the provider reads only the last system message, not %s: %.80q", piece.At, piece.Said))
		}
		return piece.Kind == PieceSystem
	})
}

// said reads a message's content, a string or parts.
func (c *chatRequest) said(at string, message map[string]json.RawMessage, kind PieceKind) {
	parts := list(message["content"])
	if parts == nil {
		said := text(message["content"])
		c.prompt = append(c.prompt, Piece{Kind: kind, At: at + ".content", Said: said, Text: said})
		return
	}
	for index, raw := range parts {
		part := object(raw)
		c.only(fmt.Sprintf("%s.content[%d]", at, index), part, "type", "text", "image_url", "input_audio", "file", "refusal")
		said := text(part["text"]) + picture(part)
		switch {
		case text(part["type"]) == "text":
		case text(part["type"]) != "image_url":
			said = Ordered(raw)
		case c.Blind:
			c.refuse("Failed to deserialize the JSON body into the target type: %s: unknown variant `image_url`, expected `text`", at)
		case kind != PieceUser: // https://github.com/strands-agents/sdk-python/issues/320
			c.refuse("Invalid '%s'. Image URLs are only allowed for messages with role 'user', but this message with role '%s' contains an image URL.", at, text(message["role"]))
		}
		c.prompt = append(c.prompt, Piece{Kind: kind, At: fmt.Sprintf("%s.content[%d]", at, index), Said: said, Text: said})
	}
}

// answered refuses calls whose results did not all follow them. The words are
// OpenAI's, as pkg/llmprotocol quotes them.
func (c *chatRequest) answered(index int) {
	if len(c.open) > 0 {
		c.refuse("An assistant message with 'tool_calls' must be followed by tool messages responding to each 'tool_call_id'. The following tool_call_ids did not have response messages: %s",
			strings.Join(c.open, ", "))
	}
	c.open = nil
}

func (c *chatRequest) assistant(at string, index int, message map[string]json.RawMessage) {
	calls := list(message["tool_calls"])
	if c.Reasons {
		c.reasoned(at, message)
	}
	if given(message["content"]) {
		c.said(at, message, PieceText)
	} else if len(calls) == 0 {
		c.refuse("Invalid value for 'content': expected a string, got null.")
	}
	if message["tool_calls"] != nil && len(calls) == 0 {
		c.refuse("Invalid '%s.tool_calls': empty array. Expected an array with minimum length 1, but got an empty array instead.", at)
	}
	for position, raw := range calls {
		c.call(fmt.Sprintf("%s.tool_calls[%d]", at, position), position, index > c.lastUser(), object(raw))
	}
}

// reasoned checks that a message brings its reasoning back. DeepSeek asks for
// it in every assistant message of a request with tools, and takes no empty
// one since V4 Pro; Reflection's Beam asks for it in every request:
// https://api-docs.deepseek.com/guides/thinking_mode#tool-calls
// https://github.com/NousResearch/hermes-agent/pull/17341
// https://github.com/cline/cline/pull/15530
func (c *chatRequest) reasoned(at string, message map[string]json.RawMessage) {
	said := text(message["reasoning_content"])
	if said == "" {
		c.refuse("The `reasoning_content` in the thinking mode must be passed back to the API. (%s)", at)
		return
	}
	// Any text will do. Only what the model itself wrote is its reasoning.
	piece := Piece{Kind: PieceThinking, At: at + ".reasoning_content", Said: said, Text: "<think>" + said + "</think>"}
	if c.session.sealed[said].model == c.Model {
		piece.ID = said
	}
	c.prompt = append(c.prompt, piece)
}

// lastUser is where the turn in progress began: the last user message.
func (c *chatRequest) lastUser() int {
	for index := len(c.messages) - 1; index >= 0; index-- {
		if text(c.messages[index]["role"]) == "user" {
			return index
		}
	}
	return -1
}

func (c *chatRequest) call(at string, position int, current bool, call map[string]json.RawMessage) {
	function, id := object(call["function"]), text(call["id"])
	c.only(at, call, "id", "type", "function")
	c.only(at+".function", function, "name", "arguments")
	if c.CallIDs != nil && !c.CallIDs.MatchString(id) {
		c.refuse("Invalid '%s.id': '%s' (%d characters) is no id this provider takes.", at, id, len(id))
	}
	c.open = append(c.open, id)
	if c.Signs != "" {
		c.signed(at, position, id, current, call)
	}
	arguments := text(function["arguments"])
	c.prompt = append(c.prompt, Piece{
		Kind: PieceCall, At: at, ID: id, Name: text(function["name"]), Said: arguments, Text: fmt.Sprintf("\n[call %s %s] %s", id, text(function["name"]), arguments),
	})
}

// signed reads the state a call brings back. In the turn in progress the first
// call of each step has to bring its own, unchanged:
// https://docs.cloud.google.com/gemini/platform/models/capabilities/thinking/thought-signatures
func (c *chatRequest) signed(at string, position int, id string, current bool, call map[string]json.RawMessage) {
	state := id
	if c.Signs == SignedCall {
		state = text(object(object(call["extra_content"])["google"])["thought_signature"])
	}
	made, known := c.session.sealed[state]
	switch {
	case !known && !current, !known && position > 0 && len(state) <= 100:
	case !known && len(state) > 100:
		c.refuse("Corrupted thought signature. (%s)", at)
	case !known:
		c.refuse("Function call is missing a thought_signature in functionCall parts. This is required for tools to work correctly. (%s)", at)
	case known && made.model == c.Model:
		c.thinking = state
		c.prompt = append(c.prompt, Piece{Kind: PieceThinking, At: at, ID: state, Text: "\n[signature] " + state})
	}
}

func (c *chatRequest) result(at string, index int, message map[string]json.RawMessage) {
	id := text(message["tool_call_id"])
	if !slices.Contains(c.open, id) {
		c.refuse("Invalid parameter: messages with role 'tool' must be a response to a preceding message with 'tool_calls'. (%s, %s)", at, id)
	}
	c.open = slices.DeleteFunc(c.open, func(open string) bool { return open == id })
	before := len(c.prompt)
	c.said(at, message, PieceResult)
	for position := before; position < len(c.prompt); position++ {
		c.prompt[position].ID = id
	}
	if before < len(c.prompt) {
		c.prompt[before].Text = "\n[result " + id + "] " + c.prompt[before].Text
		c.prompt[len(c.prompt)-1].ends = index+1 == len(c.messages) || text(c.messages[index+1]["role"]) != "tool"
	}
}

func (chat Chat) oneSystem() bool { return chat.Systems != FollowsEach }

func (chat Chat) shows(x *exchange) string {
	if chat.Reasons {
		return x.Step.Thinking
	}
	return ""
}

// remembers is false for OpenAI: its Chat Completions has no place for a
// model's reasoning.
func (chat Chat) remembers() bool { return chat.Reasons || chat.Signs != "" }

// write answers as the provider does.
func (chat Chat) write(x *exchange) {
	message := map[string]any{"role": "assistant", "content": nil}
	if x.Step.Text != "" {
		message["content"] = x.Step.Text
	}
	if chat.Reasons {
		message["reasoning_content"] = x.Shown
		x.seal(x.Step.Thinking, "")
	}
	stop := "stop"
	var calls []map[string]any
	for index, call := range x.Step.Calls {
		stop = "tool_calls"
		entry := map[string]any{
			"id": "call_" + x.name("call", index, 24), "type": "function",
			"function": map[string]any{"name": find(x.Prompt, call.Tool), "arguments": call.Arguments},
		}
		// Only the first call of a reply is signed.
		switch {
		case chat.Reasons: // as vLLM names them
			entry["id"] = "chatcmpl-tool-" + x.name("call", index, 32)
		case chat.Signs == SignedID && index == 0:
			state := x.opaque("call_CiQBjz1rX", 441)
			x.seal(state, "")
			entry["id"] = state
		case chat.Signs == SignedCall && index == 0:
			state := x.opaque("EvACCu0CARFNMg", 300)
			x.seal(state, "")
			entry["extra_content"] = map[string]any{"google": map[string]any{"thought_signature": state}}
		}
		calls = append(calls, entry)
	}
	if len(calls) > 0 {
		message["tool_calls"] = calls
	}
	usage := map[string]any{
		"prompt_tokens": x.Usage.Input, "completion_tokens": x.Usage.Output, "total_tokens": x.Usage.Input + x.Usage.Output,
		"prompt_tokens_details":     map[string]any{"cached_tokens": x.Usage.Read},
		"completion_tokens_details": map[string]any{"reasoning_tokens": x.Usage.Reasoning},
	}
	if x.stream {
		x.events(false, chat.stream(x, message, calls, stop, usage)...)
		_, _ = fmt.Fprint(x.w, "data: [DONE]\n\n")
		return
	}
	x.reply(map[string]any{
		"id": "chatcmpl-" + x.name("chat", 0, 24), "object": "chat.completion", "created": 1_798_000_000, "model": x.Model,
		"choices": []any{map[string]any{"index": 0, "message": message, "finish_reason": stop}}, "usage": usage,
	})
}

// stream is a message as chunks. Gemini sends each call whole and without an
// index (TestGeminiParallelToolCallsReachEveryClientFormat).
func (chat Chat) stream(x *exchange, message map[string]any, calls []map[string]any, stop string, usage map[string]any) []map[string]any {
	var chunks []map[string]any
	chunk := func(delta map[string]any, finish any) {
		chunks = append(chunks, map[string]any{
			"id": "chatcmpl-" + x.name("chat", 0, 24), "object": "chat.completion.chunk", "created": 1_798_000_000, "model": x.Model,
			"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}},
		})
	}
	if chat.Signs == "" {
		chunk(map[string]any{"role": "assistant", "content": ""}, nil)
	}
	if thinking, _ := message["reasoning_content"].(string); thinking != "" {
		for _, half := range halves(thinking) {
			chunk(map[string]any{"reasoning_content": half}, nil)
		}
	}
	if said, _ := message["content"].(string); said != "" {
		for _, half := range halves(said) {
			chunk(map[string]any{"content": half}, nil)
		}
	}
	if chat.Together && len(calls) > 0 {
		for index, call := range calls {
			call["index"] = index
		}
		chunk(map[string]any{"tool_calls": calls}, stop)
		chunks[len(chunks)-1]["usage"] = usage
		return chunks
	}
	for index, call := range calls {
		function := call["function"].(map[string]any)
		if chat.Signs != "" {
			chunk(map[string]any{"role": "assistant", "tool_calls": []any{call}}, nil)
			continue
		}
		chunk(map[string]any{"tool_calls": []any{map[string]any{
			"index": index, "id": call["id"], "type": "function", "function": map[string]any{"name": function["name"], "arguments": ""},
		}}}, nil)
		for _, half := range halves(function["arguments"].(string)) {
			chunk(map[string]any{"tool_calls": []any{map[string]any{"index": index, "function": map[string]any{"arguments": half}}}}, nil)
		}
	}
	chunk(map[string]any{}, stop)
	if string(object(x.members["stream_options"])["include_usage"]) == "true" {
		chunks = append(chunks, map[string]any{
			"id": "chatcmpl-" + x.name("chat", 0, 24), "object": "chat.completion.chunk", "created": 1_798_000_000, "model": x.Model,
			"choices": []any{}, "usage": usage,
		})
	}
	return chunks
}
