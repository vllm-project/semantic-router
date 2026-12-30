package agentmatrix

import (
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strings"
)

// Claude is Anthropic's Messages API in front of a model of the 5.6
// generation, or of one before that can do without thinking. The words of a refusal
// are the API's own, from
// https://platform.claude.com/docs/en/api/errors and
// https://platform.claude.com/docs/en/agents-and-tools/tool-use/troubleshooting-tool-use,
// where they are published there.
type Claude struct {
	// Thinks says that it always does, as all of the 5.6 generation do.
	Thinks bool
}

func (Claude) cache() promptCache {
	// 512 tokens for this generation:
	// https://platform.claude.com/docs/en/build-with-claude/prompt-caching#cache-limitations
	return &markedCache{held: map[[32]byte]bool{}, minimum: 512}
}

const claudeExtra = "%s: Extra inputs are not permitted"

var (
	claudeToolName = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,128}$`)
	claudeCallID   = regexp.MustCompile(`^[a-zA-Z0-9_-]+$`)
	// claudeBlocks are the members of the content blocks a request can hold:
	// https://platform.claude.com/docs/en/api/messages/create
	claudeBlocks = map[string][]string{
		"text":              {"type", "text", "cache_control", "citations"},
		"image":             {"type", "source", "cache_control"},
		"document":          {"type", "source", "cache_control", "citations", "context", "title"},
		"thinking":          {"type", "thinking", "signature"},
		"redacted_thinking": {"type", "data"},
		"tool_use":          {"type", "id", "name", "input", "cache_control", "caller"},
		"tool_result":       {"type", "tool_use_id", "content", "is_error", "cache_control"},
		"tool_addition":     {"type", "tool", "cache_control"},
		"tool_removal":      {"type", "tool"},
	}
)

// claudeRequest is a Messages request while it is read.
type claudeRequest struct {
	*exchange
	thinks  bool // Claude.Thinks
	prompt  Prompt
	marks   int
	calls   map[string]bool  // every tool_use id so far
	waiting map[string]Piece // deferred tools that nothing has named yet
}

// claudeTurn is what one role says without a break. The API joins messages of
// the same role into one turn.
type claudeTurn struct {
	role   string
	blocks []claudeBlock
}

// asks says that a turn brings new input, where a new effort starts. "A turn that
// holds only tool_result blocks doesn't count as new input."
// https://platform.claude.com/docs/en/build-with-claude/effort-per-message#when-the-new-level-starts
func (turn claudeTurn) asks() bool {
	return turn.role == "user" && slices.ContainsFunc(turn.blocks, func(block claudeBlock) bool { return block.kind != "tool_result" })
}

// effortOnly is a system message that only sets the effort. It goes anywhere, and
// the thinking behind it is bound to it.
const effortOnly = "effort"

type claudeBlock struct {
	at, kind string
	members  map[string]json.RawMessage
}

func (claude Claude) read(x *exchange) Prompt {
	c := &claudeRequest{exchange: x, thinks: claude.Thinks, calls: map[string]bool{}, waiting: map[string]Piece{}}
	c.only("", x.members, "model", "messages", "system", "max_tokens", "metadata", "stop_sequences", "stream", "temperature",
		"top_p", "top_k", "tools", "tool_choice", "thinking", "output_config", "context_management", "service_tier",
		"container", "inference_geo", "cache_control")
	c.tools()
	for index, raw := range c.contents(x.members["system"]) {
		c.block(claudeBlock{at: fmt.Sprintf("system.%d", index), kind: text(object(raw)["type"]), members: object(raw)}, PieceSystem)
	}
	c.settings()
	c.messages()
	// https://platform.claude.com/docs/en/build-with-claude/prompt-caching#when-to-use-multiple-breakpoints
	if c.marks > 4 {
		c.refuse("A maximum of 4 blocks with cache_control may be provided. Found %d.", c.marks)
	}
	return c.prompt
}

// only refuses the members the API does not define at a place.
func (c *claudeRequest) only(at string, members map[string]json.RawMessage, known ...string) {
	for _, name := range sortedNames(members) {
		if !slices.Contains(known, name) {
			c.refuse(claudeExtra, strings.TrimPrefix(at+"."+name, "."))
		}
	}
}

// beta refuses a member that the API knows only with a beta header, which a
// gateway has to pass on:
// https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/change-tools-or-instructions#libraries-proxies-and-gateways
func (c *claudeRequest) beta(member, header string) {
	if !strings.Contains(strings.Join(c.header.Values("anthropic-beta"), ","), header) {
		c.refuse(claudeExtra, member)
	}
}

// settings reads what is no content but still part of the prompt: a changed
// effort, thinking mode or tool choice makes the cached messages miss.
// https://platform.claude.com/docs/en/build-with-claude/prompt-caching#what-invalidates-the-cache
func (c *claudeRequest) settings() {
	if !given(c.members["max_tokens"]) {
		c.refuse("max_tokens: Field required")
	}
	thinking, output := object(c.members["thinking"]), object(c.members["output_config"])
	c.only("thinking", thinking, "type", "display")
	c.only("output_config", output, "effort", "format")
	c.Effort = text(output["effort"])
	switch kind := text(thinking["type"]); kind {
	case "", "adaptive", "disabled":
	default:
		c.refuse(`"thinking.type.%s" is not supported for this model. Use "thinking.type.adaptive" and "output_config.effort" to control thinking behavior.`, kind)
	}
	if text(thinking["type"]) == "disabled" && c.thinks {
		c.refuse(`"thinking.type.disabled" is not supported for this model. Use "thinking.type.adaptive" and to minimize thinking, set "output_config.effort" to "low".`)
	} else if text(thinking["type"]) == "disabled" && (c.Effort == "xhigh" || c.Effort == "max") {
		// "Off, at high or lower", as with Opus 5 and Haiku 5.5:
		// https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration#thinking-types-by-model
		c.refuse("output_config.effort '%s' is not supported when thinking is disabled on this model", c.Effort)
	}
	if text(thinking["display"]) == "updates" {
		c.beta("thinking.adaptive.display", "thinking-display-updates-2026-08-18")
	}
	if given(c.members["context_management"]) {
		c.beta("context_management", "context-management-2025-06-27")
	}
	c.prompt = append(c.prompt, Piece{
		Kind: PieceSettings, At: "thinking, output_config, tool_choice",
		Text: fmt.Sprintf("\n[thinking %s, effort %s, tools %s]", text(thinking["type"]), text(output["effort"]), Sorted(c.members["tool_choice"])),
	})
}

func (c *claudeRequest) tools() {
	names := map[string]bool{}
	tools := list(c.members["tools"])
	for index, raw := range tools {
		tool := object(raw)
		piece := c.tool(fmt.Sprintf("tools.%d", index), tool)
		if names[piece.Name] {
			c.refuse("tools: Tool names must be unique.")
		}
		names[piece.Name] = true
		// "It isn't in Claude's context until something refers to it":
		// https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks#what-doesnt-count
		if string(tool["defer_loading"]) == "true" {
			if piece.marked {
				// https://github.com/anthropics/claude-code/issues/30920
				c.refuse("Tool '%s' cannot have both defer_loading=true and cache_control set. Tools with defer_loading cannot use prompt caching.", piece.Name)
			}
			c.waiting[piece.Name] = piece
			continue
		}
		c.prompt = append(c.prompt, piece)
	}
	if len(tools) > 0 && len(c.waiting) == len(tools) {
		c.refuse("At least one tool must have defer_loading=false.")
	}
}

// tool reads the definition of one.
func (c *claudeRequest) tool(at string, tool map[string]json.RawMessage) Piece {
	c.only(at, tool, "name", "description", "input_schema", "type", "cache_control", "strict", "eager_input_streaming", "input_examples", "allowed_callers", "defer_loading")
	name := text(tool["name"])
	if !claudeToolName.MatchString(name) {
		c.refuse("%s.custom.name: String should match pattern '^[a-zA-Z0-9_-]{1,128}$'", at)
	}
	if text(object(tool["input_schema"])["type"]) != "object" {
		c.refuse("%s.custom.input_schema.type: Input should be 'object'", at)
	}
	opening := fmt.Sprintf("\n[tool %s] %s ", name, text(tool["description"]))
	return Piece{
		Kind: PieceTool, At: at, Name: name, Said: Ordered(tool["input_schema"]),
		Text: opening + Ordered(tool["input_schema"]), meaning: opening + Sorted(tool["input_schema"]),
		marked: c.marked(at, tool),
	}
}

// changed reads a block that changes the tools from its place on. A definition
// needs a beta header that is newer than the one for a name:
// https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages#mid-conversation-tool-changes
func (c *claudeRequest) changed(block claudeBlock) Piece {
	tool := object(block.members["tool"])
	name := text(tool["name"])
	switch kind := text(tool["type"]); {
	case kind == "tool_definition" && block.kind == "tool_addition":
		c.beta(block.at+".tool_addition.tool.tool_definition", "inline-tools-2026-09-15")
		return c.tool(block.at+".tool.definition", object(tool["definition"]))
	case kind != "tool_reference":
		c.refuse("%s.tool: Input tag '%s' found using 'type' does not match any of the expected tags", block.at, kind)
	case !strings.Contains(strings.Join(c.header.Values("anthropic-beta"), ","), "inline-tools-2026-09-15"):
		c.beta(block.at+"."+block.kind, "mid-conversation-tool-changes-2026-07-01")
	}
	if block.kind == "tool_removal" {
		return Piece{Kind: PieceSystem, At: block.at, Text: "\n[no tool " + name + "]"}
	}
	return c.named(block.at, name)
}

// named is a deferred tool at the place that names it.
func (c *claudeRequest) named(at, name string) Piece {
	piece, ok := c.waiting[name]
	if !ok {
		c.refuse("%s: tool reference '%s' not found in available tools", at, name)
	}
	piece.At = at
	return piece
}

// marked reads a cache mark.
func (c *claudeRequest) marked(at string, members map[string]json.RawMessage) bool {
	if !given(members["cache_control"]) {
		return false
	}
	c.marks++
	if text(object(members["cache_control"])["type"]) != "ephemeral" {
		c.refuse("%s.cache_control.type: Input should be 'ephemeral'", at)
	}
	return true
}

// contents are the blocks of a content that may also be one string.
func (c *claudeRequest) contents(raw json.RawMessage) []json.RawMessage {
	if blocks := list(raw); blocks != nil {
		return blocks
	}
	if !given(raw) {
		return nil
	}
	return []json.RawMessage{json.RawMessage(Encode(map[string]any{"type": "text", "text": text(raw)}))}
}

// messages reads the conversation turn by turn.
func (c *claudeRequest) messages() {
	turns := c.turns()
	next := c.Effort
	for index, turn := range turns {
		if turn.blocks[0].kind == effortOnly {
			next = text(object(turn.blocks[0].members["output_config"])["effort"])
			if text(object(c.members["thinking"])["type"]) == "disabled" {
				c.refuse("%s: effort cannot change when thinking is disabled", turn.blocks[0].at)
			}
			if index > 0 && turns[index-1].asks() {
				c.Effort = next
			}
			c.prompt = append(c.prompt, Piece{Kind: PieceSettings, At: turn.blocks[0].at, Text: "\n[effort " + next + "]", binds: true})
			continue
		}
		if turn.asks() {
			c.Effort = next
		}
		if turn.role == "system" {
			c.system(turns, index)
		}
		c.prompt.turn(turn.role, turn.blocks[0].at)
		if turn.role == "user" {
			c.results(turns, index)
		}
		for _, block := range turn.blocks {
			c.block(block, map[string]PieceKind{"system": PieceSystem, "user": PieceUser, "assistant": PieceText}[turn.role])
		}
		if turn.role == "assistant" {
			c.answered(turns, index)
		}
	}
	if len(turns) > 0 && turns[len(turns)-1].role == "assistant" {
		c.refuse("This model does not support assistant message prefill. The conversation must end with a user message.")
	}
}

func (c *claudeRequest) turns() []claudeTurn {
	var turns []claudeTurn
	for index, raw := range list(c.members["messages"]) {
		at, message := fmt.Sprintf("messages.%d", index), object(raw)
		c.only(at, message, "role", "content", "output_config", "clear_at")
		if given(message["clear_at"]) {
			c.beta(at+".clear_at", "mid-conversation-system-clear-at-2026-08-21")
		}
		role := text(message["role"])
		if !slices.Contains([]string{"user", "assistant", "system"}, role) {
			c.refuse("%s.role: Input should be 'user', 'assistant' or 'system'", at)
		}
		blocks := c.contents(message["content"])
		effort := object(message["output_config"])["effort"]
		if given(effort) && c.session.steady {
			c.refuse(claudeExtra, at+".output_config")
		} else if given(effort) {
			// https://platform.claude.com/docs/en/build-with-claude/effort-per-message
			c.beta(at+".output_config", "mid-conversation-output-config-2026-07-01")
		}
		if len(blocks) == 0 && role == "system" && given(effort) {
			turns = append(turns, claudeTurn{role: role, blocks: []claudeBlock{{at: at + ".output_config", kind: effortOnly, members: message}}})
			continue
		}
		if len(blocks) == 0 {
			c.refuse("%s: messages must have non-empty content", at)
			continue
		}
		if len(turns) == 0 || turns[len(turns)-1].role != role {
			turns = append(turns, claudeTurn{role: role})
		}
		turn := &turns[len(turns)-1]
		for position, raw := range blocks {
			members := object(raw)
			turn.blocks = append(turn.blocks, claudeBlock{at: fmt.Sprintf("%s.content.%d", at, position), kind: text(members["type"]), members: members})
		}
	}
	return turns
}

// system checks where a system message stands. It has to follow a user turn
// and to come before an assistant turn or last:
// https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages#limitations
func (c *claudeRequest) system(turns []claudeTurn, index int) {
	if index == 0 || turns[index-1].role != "user" {
		c.refuse("%s: a system message with content must directly follow a user turn", turns[index].blocks[0].at)
	}
	if index+1 < len(turns) && turns[index+1].role != "assistant" {
		c.refuse("%s: a system message with content must precede an assistant turn or end the conversation", turns[index].blocks[0].at)
	}
}

// answered checks that the next turn answers every tool call of this one:
// https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls
func (c *claudeRequest) answered(turns []claudeTurn, index int) {
	results := map[string]bool{}
	if index+1 < len(turns) && turns[index+1].role == "user" {
		for _, block := range turns[index+1].blocks {
			if block.kind != "tool_result" {
				break // results come first in their turn
			}
			results[text(block.members["tool_use_id"])] = true
		}
	}
	var missing []string
	for _, block := range turns[index].blocks {
		if id := text(block.members["id"]); block.kind == "tool_use" && !results[id] {
			missing = append(missing, id)
		}
	}
	if len(missing) > 0 {
		c.refuse("%s: `tool_use` ids were found without `tool_result` blocks immediately after: %s. Each `tool_use` block must have a corresponding `tool_result` block in the next message.",
			turns[index].blocks[0].at, strings.Join(missing, ", "))
	}
}

// results checks that every result answers a call of the turn before.
func (c *claudeRequest) results(turns []claudeTurn, index int) {
	calls := map[string]bool{}
	if index > 0 && turns[index-1].role == "assistant" {
		for _, block := range turns[index-1].blocks {
			if block.kind == "tool_use" {
				calls[text(block.members["id"])] = true
			}
		}
	}
	for _, block := range turns[index].blocks {
		if id := text(block.members["tool_use_id"]); block.kind == "tool_result" && !calls[id] {
			c.refuse("%s: unexpected `tool_use_id` found in `tool_result` blocks: %s. Each `tool_result` block must have a corresponding `tool_use` block in the previous message.", block.at, id)
		}
	}
}

// block reads one content block into the prompt.
func (c *claudeRequest) block(block claudeBlock, role PieceKind) {
	known := claudeBlocks[block.kind]
	if known == nil {
		c.refuse("%s: Input tag '%s' found using 'type' does not match any of the expected tags", block.at, block.kind)
		return
	}
	c.only(block.at+"."+block.kind, block.members, known...)
	piece := Piece{Kind: role, At: block.at, marked: c.marked(block.at, block.members)}
	switch block.kind {
	case "text":
		piece.Said = text(block.members["text"])
		if strings.TrimSpace(piece.Said) == "" {
			c.refuse("%s: text content blocks must contain non-whitespace text", block.at)
		}
		piece.Text = "\n[text] " + piece.Said
	case "thinking", "redacted_thinking":
		piece = c.thought(block, role)
	case "tool_addition", "tool_removal":
		marked := piece.marked
		piece = c.changed(block)
		piece.marked = piece.marked || marked
	case "tool_use":
		piece = c.call(block, piece)
	case "tool_result":
		piece.Kind, piece.ID = PieceResult, text(block.members["tool_use_id"])
		for index, raw := range c.contents(block.members["content"]) {
			at := fmt.Sprintf("%s.content.%d", block.at, index)
			if inner := object(raw); text(inner["type"]) == "tool_reference" {
				c.prompt = append(c.prompt, c.named(at, text(inner["tool_name"])))
				piece.Said += text(inner["tool_name"])
				continue
			}
			c.only(at, object(raw), "type", "text", "source", "cache_control")
			switch inner := object(raw); text(inner["type"]) {
			case "text":
				piece.Said += text(inner["text"])
			case "image":
				piece.Said += picture(inner)
			default:
				piece.Said += Ordered(inner["source"])
			}
		}
		piece.Text = fmt.Sprintf("\n[result %s%s] %s", piece.ID, map[bool]string{true: ", failed"}[string(block.members["is_error"]) == "true"], piece.Said)
	case "image":
		piece.Said = picture(block.members)
		piece.Text = "\n" + piece.Said
	default:
		piece.Said = Ordered(block.members["source"])
		piece.Text = fmt.Sprintf("\n[%s] %s", block.kind, piece.Said)
	}
	c.prompt = append(c.prompt, piece)
}

func (c *claudeRequest) call(block claudeBlock, piece Piece) Piece {
	piece.Kind, piece.ID, piece.Name = PieceCall, text(block.members["id"]), text(block.members["name"])
	piece.Said = Ordered(block.members["input"])
	switch {
	case !claudeCallID.MatchString(piece.ID):
		c.refuse("%s.tool_use.id: String should match pattern '^[a-zA-Z0-9_-]+$'", block.at)
	case c.calls[piece.ID]:
		c.refuse("%s: `tool_use` ids must be unique", block.at)
	}
	c.calls[piece.ID] = true
	if !strings.HasPrefix(piece.Said, "{") {
		c.refuse("%s.tool_use.input: Input should be a valid dictionary", block.at)
	}
	opening := fmt.Sprintf("\n[call %s %s] ", piece.ID, piece.Name)
	piece.Text, piece.meaning = opening+piece.Said, opening+Sorted(block.members["input"])
	return piece
}

// thought checks a block of thinking that comes back. It has to be the model's
// own, unchanged, with everything it followed as it was: the system prompt,
// the tools, every message, and the thinking before it.
// https://platform.claude.com/docs/en/build-with-claude/preserved-thinking/prefix-checks
//
// The API's own documentation says that it leaves out what another model
// signed. Gateways in front of it answered such a request with an empty 500
// (pkg/extproc/reasoning_signers.go), so here it is refused.
func (c *claudeRequest) thought(block claudeBlock, role PieceKind) Piece {
	signature := text(block.members["signature"])
	if block.kind == "redacted_thinking" {
		signature = text(block.members["data"])
	}
	sealed, known := c.session.sealed[signature]
	switch {
	case role != PieceText:
		c.refuse("%s: `thinking` blocks may only appear in `assistant` messages", block.at)
	case !given(block.members["signature"]) && block.kind == "thinking":
		c.refuse("%s.thinking.signature: Field required", block.at)
	case !known:
		c.refuse("%s: Invalid `signature` in `thinking` block", block.at)
	case sealed.model != c.Model:
		c.refuse("%s: 500 with no body: a thinking block that %s signed", block.at, sealed.model)
	case sealed.bound != binding(c.prompt) || c.thinking != "" && sealed.after != c.thinking:
		c.refuse("%s: Invalid `signature` in `thinking` block. The block is bound to a different conversation. Remove the block, or set `thinking.block_binding.prefix_mismatch_behavior` to \"drop_block\".%s",
			block.at, sealed.bound.changed(binding(c.prompt)))
	}
	c.thinking = signature
	return Piece{Kind: PieceThinking, At: block.at, ID: signature, Said: text(block.members["thinking"]), Text: "\n[thinking] " + signature}
}

// find is the name the request offers a tool under, whatever the Router made
// of the harness's name for it.
func find(prompt Prompt, tool string) string {
	for _, piece := range prompt {
		if piece.Kind == PieceTool && piece.Name == tool {
			return piece.Name
		}
	}
	for _, piece := range prompt {
		if piece.Kind == PieceTool && strings.HasSuffix(piece.Name, tool) {
			return piece.Name
		}
	}
	return tool
}

// shows gives a summary only when asked to: "omitted" is the default of this
// generation, and "updates" shows no reasoning.
// https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration
func (Claude) shows(x *exchange) string {
	if text(object(x.members["thinking"])["display"]) == "summarized" {
		return x.Step.Thinking
	}
	return ""
}

func (Claude) remembers() bool { return true }
func (Claude) oneSystem() bool { return false }

// write answers as the API does. A block of thinking without text still has to
// come back:
// https://platform.claude.com/docs/en/build-with-claude/thinking/reference/blocks
func (Claude) write(x *exchange) {
	var content []map[string]any
	if x.Step.Redacts {
		data := x.opaque("EmwKAhgB", 200)
		x.seal(data, "")
		content = append(content, map[string]any{"type": "redacted_thinking", "data": data})
	}
	if x.Step.Thinking != "" {
		signature := x.opaque("EqQBCgIYAhIM", 240)
		x.seal(signature, "")
		content = append(content, map[string]any{"type": "thinking", "thinking": x.Shown, "signature": signature})
	}
	if x.Step.Text != "" {
		content = append(content, map[string]any{"type": "text", "text": x.Step.Text})
	}
	stop := "end_turn"
	for index, call := range x.Step.Calls {
		stop = "tool_use"
		content = append(content, map[string]any{
			"type": "tool_use", "id": "toolu_01" + x.name("toolu", index, 22), "name": find(x.Prompt, call.Tool), "input": json.RawMessage(call.Arguments),
		})
	}
	usage := map[string]any{
		"input_tokens": x.Usage.Input - x.Usage.Read - x.Usage.Written, "cache_read_input_tokens": x.Usage.Read, "cache_creation_input_tokens": x.Usage.Written,
		"output_tokens": x.Usage.Output, "output_tokens_details": map[string]any{"thinking_tokens": x.Usage.Reasoning}, "service_tier": "standard",
	}
	message := map[string]any{
		"id": "msg_01" + x.name("msg", 0, 22), "type": "message", "role": "assistant", "model": x.Model,
		"content": content, "stop_reason": stop, "stop_sequence": nil, "usage": usage,
	}
	if x.stream {
		x.events(true, claudeStream(message, content, stop, usage)...)
		return
	}
	x.reply(message)
}

// claudeStream is a message as events:
// https://platform.claude.com/docs/en/build-with-claude/streaming#event-types
func claudeStream(message map[string]any, content []map[string]any, stop string, usage map[string]any) []map[string]any {
	opening := map[string]any{}
	for name, value := range message {
		opening[name] = value
	}
	begun := map[string]any{}
	for name, value := range usage {
		begun[name] = value
	}
	begun["output_tokens"] = 1
	delete(begun, "output_tokens_details")
	opening["content"], opening["stop_reason"], opening["usage"] = []any{}, nil, begun
	events := []map[string]any{{"type": "message_start", "message": opening}, {"type": "ping"}}
	for index, block := range content {
		var deltas []map[string]any
		start := map[string]any{"type": block["type"]}
		switch block["type"] {
		case "thinking":
			start["thinking"], start["signature"] = "", ""
			for _, part := range halves(block["thinking"].(string)) {
				deltas = append(deltas, map[string]any{"type": "thinking_delta", "thinking": part})
			}
			deltas = append(deltas, map[string]any{"type": "signature_delta", "signature": block["signature"]})
		case "redacted_thinking":
			start["data"] = block["data"]
			deltas = append(deltas, map[string]any{"type": "thinking_delta", "thinking": "", "estimated_tokens": 50})
		case "text":
			start["text"] = ""
			for _, part := range halves(block["text"].(string)) {
				deltas = append(deltas, map[string]any{"type": "text_delta", "text": part})
			}
		default:
			start["id"], start["name"], start["input"] = block["id"], block["name"], map[string]any{}
			deltas = append(deltas, map[string]any{"type": "input_json_delta", "partial_json": ""})
			for _, part := range halves(string(block["input"].(json.RawMessage))) {
				deltas = append(deltas, map[string]any{"type": "input_json_delta", "partial_json": part})
			}
		}
		events = append(events, map[string]any{"type": "content_block_start", "index": index, "content_block": start})
		for _, delta := range deltas {
			events = append(events, map[string]any{"type": "content_block_delta", "index": index, "delta": delta})
		}
		events = append(events, map[string]any{"type": "content_block_stop", "index": index})
	}
	return append(events,
		map[string]any{"type": "message_delta", "delta": map[string]any{"stop_reason": stop, "stop_sequence": nil}, "usage": usage},
		map[string]any{"type": "message_stop"})
}
