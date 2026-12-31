package extproc

import (
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// matrixHarness is an agent harness of the matrix: its recorded session, which
// gives its headers, prompt, tools and settings, and what its code does to a
// reply before it sends it back.
type matrixHarness struct {
	name, recording string
	// request is the index of the main agent's first request in the recording.
	request int
	// also are members of its requests that the recording leaves out, because
	// they name a machine or are of no use to it.
	also   map[string]string
	family agentmatrix.Family
	read   func(body []byte, stream bool) *agentmatrix.Reply
	// shell is the tool the matrix's models call, with its schema as the
	// harness declares it, since the recordings leave schemas out. other is the
	// tool of a second call beside it.
	shell, other matrixTool
	conversation func(*matrixAgent) matrixConversation
	// reminds says that the harness puts instructions of its own between the
	// steps of the model, and late is a tool it can come by in the meantime, such
	// as by its tool search.
	reminds      bool
	late, search matrixTool
}

// matrixTool is a tool of a harness and arguments a model writes for it, in an
// order that sorting would change.
type matrixTool struct{ name, schema, arguments string }

// matrixConversation is a harness's history in its own form.
type matrixConversation interface {
	// instruct adds the user's words.
	instruct(text string)
	// keep adds the model's reply, as the harness keeps it.
	keep(reply *agentmatrix.Reply)
	// answer adds the results of the reply's calls.
	answer(results []string)
	// picture puts a picture in place of the result that answer added last.
	picture()
	// remind adds an instruction of the harness's own, for one that reminds.
	remind(text string)
	// members are the parts of the next request that hold the history.
	members() map[string]any
}

var matrixHarnesses = []matrixHarness{
	{
		name: "Claude Code", recording: "claude-code-2.1.353-session", family: agentmatrix.Claude{}, read: agentmatrix.ReadMessages,
		also: map[string]string{"metadata": `{"user_id":"{\"device_id\":\"0f\",\"account_uuid\":\"\",\"session_id\":\"` + recordedSessionID + `\"}"}`},
		// sdk-tools.d.ts in @anthropic-ai/claude-code 2.1.112, the last version
		// published as source.
		shell: matrixTool{
			"Bash", `{"type":"object","properties":{"command":{"description":"The command to execute","type":"string"},` +
				`"timeout":{"description":"Optional timeout in milliseconds (max 600000)","type":"number"},` +
				`"description":{"description":"What this command does, in active voice.","type":"string"},` +
				`"run_in_background":{"type":"boolean"}},"required":["command"],"additionalProperties":false}`,
			`{"description": "Show the notes", "command": "cat notes.txt"}`,
		},
		other: matrixTool{
			"Read", `{"type":"object","properties":{"file_path":{"description":"The absolute path to the file to read","type":"string"},` +
				`"offset":{"type":"integer"},"limit":{"type":"integer"}},"required":["file_path"],"additionalProperties":false}`,
			`{"limit": 40, "file_path": "/workspace/a \"quoted\" <name> & more.go"}`,
		},
		conversation: newClaudeCodeConversation, reminds: true,
		late:   matrixTool{"mcp__docs__search", `{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}`, `{"query": "notes & plans"}`},
		search: matrixTool{"ToolSearch", "", `{"query": "select:mcp__docs__search", "max_results": 5}`},
	},
	{
		name: "Codex", recording: "codex-cli-0.179.0-session", family: agentmatrix.Responses{}, read: agentmatrix.ReadResponses,
		// Its default for a model of its own catalog.
		also: map[string]string{"reasoning": `{"effort":"medium","summary":"auto"}`},
		// codex-rs/core/src/tools/handlers/shell_spec.rs at rust-v0.179.0.
		shell: matrixTool{
			"exec_command", `{"type":"object","properties":{"cmd":{"type":"string","description":"Shell command to execute."},` +
				`"max_output_tokens":{"type":"number"},"tty":{"type":"boolean"},"workdir":{"type":"string"},"yield_time_ms":{"type":"number"}},` +
				`"required":["cmd"],"additionalProperties":false}`,
			`{"workdir": "/workspace", "cmd": "cat notes.txt"}`,
		},
		other: matrixTool{
			"spawn_agent", `{"type":"object","properties":{"message":{"type":"string"},"agent_type":{"type":"string"}},"required":["message"],"additionalProperties":false}`,
			`{"message": "Read a \"quoted\" <name> & more.go"}`,
		},
		conversation: newCodexConversation, reminds: true,
	},
	{
		name: "OpenCode", recording: "opencode-2.6.6-session", request: 1, family: agentmatrix.OpenAIChat(), read: agentmatrix.ReadChat,
		also: map[string]string{"max_completion_tokens": "32000", "reasoning_effort": `"none"`}, // its variant "none"
		// packages/core/src/tool/plugin/shell.ts and read.ts at v2.6.6.
		shell: matrixTool{
			"shell", `{"type":"object","properties":{"command":{"type":"string","description":"Shell command string to execute"},` +
				`"workdir":{"type":"string"},"timeout":{"type":"integer","minimum":0},"background":{"type":"boolean"}},"required":["command"],"additionalProperties":false}`,
			`{"timeout": 1000, "command": "cat notes.txt"}`,
		},
		other: matrixTool{
			"read", `{"type":"object","properties":{"path":{"type":"string"},"offset":{"type":"integer"},"limit":{"type":"integer"}},"required":["path"],"additionalProperties":false}`,
			`{"path": "a \"quoted\" <name> & more.go", "limit": 40}`,
		},
		conversation: newOpenCodeConversation,
	},
}

// matrixAgent is a harness at work in one session.
type matrixAgent struct {
	matrixHarness
	headers  []routing.HeaderField
	path     string
	settings map[string]json.RawMessage // the recorded request's members
	history  matrixConversation
}

// matrixPNG is one pixel.
const matrixPNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

const recordedSessionID = "00000000-0000-4000-8000-000000000001"

// shortenedPrompt stands in the recordings for the rest of a system prompt.
const shortenedPrompt = "…(system prompt shortened for this fixture)…"

// longPrompt takes its place here. Providers cache no prompt under some 4,096
// tokens, and a harness's own is several times as long.
var longPrompt = func() string {
	var out strings.Builder
	for line := range 300 {
		fmt.Fprintf(&out, "%d. Read a file before you change it, and say in one line what changed and why.\n", line+1)
	}
	return out.String()
}()

func newMatrixAgent(t *testing.T, harness matrixHarness, recordings []harnessRecording, session string, stream bool) *matrixAgent {
	t.Helper()
	at := slices.IndexFunc(recordings, func(recording harnessRecording) bool { return recording.name == harness.recording })
	require.GreaterOrEqual(t, at, 0, "no recording %s", harness.recording)
	recorded := recordings[at].Requests[harness.request]
	agent := &matrixAgent{matrixHarness: harness, path: recordings[at].Path}
	for name, value := range recorded.Headers {
		agent.headers = append(agent.headers, routing.HeaderField{
			Name: strings.ToLower(name), Value: strings.NewReplacer(recordedSessionID, session, "ses_fixture01", session).Replace(value),
		})
	}
	filled, err := json.Marshal(longPrompt)
	require.NoError(t, err)
	body := strings.NewReplacer(recordedSessionID, session, shortenedPrompt, string(filled[1:len(filled)-1])).Replace(string(recorded.Body))
	require.NoError(t, json.Unmarshal([]byte(body), &agent.settings))
	for member, value := range harness.also {
		agent.settings[member] = json.RawMessage(strings.ReplaceAll(value, recordedSessionID, session))
	}
	agent.settings["tools"] = agent.tools()
	agent.settings["stream"] = json.RawMessage(fmt.Sprint(stream))
	if !stream {
		delete(agent.settings, "stream_options")
	}
	agent.history = harness.conversation(agent)
	return agent
}

// tools are the recorded ones, with the schemas of the two the models call.
func (agent *matrixAgent) tools() json.RawMessage {
	const none = `{"type":"object","properties":{}}`
	tools := compactJSON(string(agent.settings["tools"]))
	for _, tool := range []matrixTool{agent.shell, agent.other} {
		_, rest, _ := strings.Cut(tools, `"name":"`+tool.name+`"`)
		described := strings.Replace(rest, none, tool.schema, 1)
		tools = strings.Replace(tools, rest, described, 1)
	}
	// Claude Code keeps one tool that always waits, "never call this tool". The
	// recordings leave the flag out.
	const placeholder = `"name":"DeferredToolPlaceholder"`
	return json.RawMessage(strings.Replace(tools, placeholder, placeholder+`,"defer_loading":true`, 1))
}

// find has the harness's tool search bring its late tool. The result names it,
// and from the next request on the harness declares it among those that wait, in
// front of its last tool, as Claude Code 2.1.358 does.
func (agent *matrixAgent) find() {
	history := agent.history.(*claudeCodeConversation)
	result := history.messages[len(history.messages)-1]["content"].([]any)[0].(map[string]any)
	result["content"] = []any{map[string]any{"type": "tool_reference", "tool_name": agent.late.name}}
	var tools []json.RawMessage // The others keep their bytes.
	_ = json.Unmarshal(agent.settings["tools"], &tools)
	found := fmt.Sprintf(`{"name":%q,"description":"Searches the docs.","input_schema":%s,"defer_loading":true}`, agent.late.name, agent.late.schema)
	agent.settings["tools"] = json.RawMessage(agentmatrix.Encode(slices.Insert(tools, len(tools)-1, json.RawMessage(found))))
	agent.shell = agent.late
}

// offer adds the harness's late tool, of an MCP server that connects only now.
// The way is the one Anthropic describes for the beta header that the recorded
// requests carry, mid-conversation-tool-changes: the tool goes to the end of
// the request's tools, deferred, and a system message names it. From here on
// the models call it in place of the shell.
func (agent *matrixAgent) offer() {
	tools := strings.TrimSuffix(string(agent.settings["tools"]), "]")
	agent.settings["tools"] = json.RawMessage(fmt.Sprintf(`%s,{"name":%q,"description":"Searches the docs.","input_schema":%s,"defer_loading":true}]`,
		tools, agent.late.name, agent.late.schema))
	history := agent.history.(*claudeCodeConversation)
	history.messages = append(history.messages, map[string]any{"role": "system", "content": []any{
		map[string]any{"type": "tool_addition", "tool": map[string]any{"type": "tool_reference", "name": agent.late.name}},
	}})
	agent.shell = agent.late
}

func compactJSON(text string) string { return agentmatrix.Ordered([]byte(text)) }

// body is the harness's next request, with its whole history.
func (agent *matrixAgent) body() []byte {
	members := agent.history.members()
	for name, value := range agent.settings {
		if _, ok := members[name]; !ok {
			members[name] = value
		}
	}
	return []byte(agentmatrix.Encode(members))
}

// recordedList is a list of the recorded request, such as its messages.
func (agent *matrixAgent) recordedList(member string) []map[string]any {
	var items []map[string]any
	_ = json.Unmarshal(agent.settings[member], &items)
	return items
}

// claudeCodeConversation is Claude Code's history. Its source (cli.js of
// 2.1.112) keeps the blocks of a reply as they came, thinking included, and
// only parses a call's input. The recording shows the rest: the results of a
// reply's calls in one user message, a text without a cache mark as a string,
// and one mark on the last block of the newest message.
type claudeCodeConversation struct {
	messages []map[string]any
	opening  []map[string]any
	calls    []agentmatrix.ReplyCall
}

func newClaudeCodeConversation(agent *matrixAgent) matrixConversation {
	return &claudeCodeConversation{opening: agent.recordedList("messages")}
}

func (c *claudeCodeConversation) instruct(text string) {
	if len(c.messages) > 0 {
		c.messages = append(c.messages, map[string]any{"role": "user", "content": text})
		return
	}
	reminder := c.opening[0]["content"].([]any)[0]
	system := c.opening[1]["content"].([]any)[0].(map[string]any)
	c.messages = []map[string]any{
		{"role": "user", "content": []any{reminder, map[string]any{"type": "text", "text": text}}},
		{"role": "system", "content": system["text"]},
	}
}

func (c *claudeCodeConversation) keep(reply *agentmatrix.Reply) {
	c.calls = reply.Calls
	blocks := make([]any, len(reply.Native))
	for index, block := range reply.Native {
		blocks[index] = block
	}
	c.messages = append(c.messages, map[string]any{"role": "assistant", "content": blocks})
}

func (c *claudeCodeConversation) answer(results []string) {
	blocks := make([]any, len(c.calls))
	for index, call := range c.calls {
		blocks[index] = map[string]any{"tool_use_id": call.ID, "type": "tool_result", "content": results[index], "is_error": false}
	}
	c.messages = append(c.messages, map[string]any{"role": "user", "content": blocks})
}

// picture is what the Read tool of Claude Code 2.1.358 returns for a PNG.
func (c *claudeCodeConversation) picture() {
	results := c.messages[len(c.messages)-1]["content"].([]any)
	results[len(results)-1].(map[string]any)["content"] = []any{map[string]any{
		"type": "image", "source": map[string]any{"type": "base64", "data": matrixPNG, "media_type": "image/png"},
	}}
}

// remind adds a system message after the results, as the recording's requests 4
// and 8 do for the agents and the deferred tools that became available.
func (c *claudeCodeConversation) remind(text string) {
	c.messages = append(c.messages, map[string]any{"role": "system", "content": text})
}

func (c *claudeCodeConversation) members() map[string]any {
	messages := slices.Clone(c.messages)
	last := maps.Clone(messages[len(messages)-1])
	mark := map[string]any{"type": "ephemeral"}
	if text, ok := last["content"].(string); ok {
		last["content"] = []any{map[string]any{"type": "text", "text": text, "cache_control": mark}}
	} else {
		blocks := slices.Clone(last["content"].([]any))
		block := maps.Clone(blocks[len(blocks)-1].(map[string]any))
		block["cache_control"] = mark
		blocks[len(blocks)-1] = block
		last["content"] = blocks
	}
	messages[len(messages)-1] = last
	return map[string]any{"messages": messages}
}

// codexConversation is Codex's history: the items it got, by the fields its
// ResponseItem knows (codex-rs/protocol/src/models.rs at rust-v0.179.0). A
// reasoning item loses its text if it came as reasoning_text
// (should_serialize_reasoning_content), and an id that is not "kind_rest" is
// left out (prepare_response_items_for_request).
type codexConversation struct {
	items []map[string]any
	calls []agentmatrix.ReplyCall
}

func newCodexConversation(agent *matrixAgent) matrixConversation {
	recorded := agent.recordedList("input")
	return &codexConversation{items: recorded[:len(recorded)-1]}
}

func (c *codexConversation) id(prefix string) string {
	return fmt.Sprintf("%s_01a29534-d668-7871-8c27-%012d", prefix, len(c.items))
}

func (c *codexConversation) instruct(text string) {
	c.items = append(c.items, map[string]any{
		"type": "message", "id": c.id("msg"), "role": "user", "content": []any{map[string]any{"type": "input_text", "text": text}},
	})
}

var codexItemFields = map[string][]string{
	"message":       {"type", "status", "id", "role", "content", "phase"},
	"reasoning":     {"type", "id", "summary", "content", "encrypted_content"},
	"function_call": {"type", "status", "id", "name", "namespace", "arguments", "call_id"},
}

func (c *codexConversation) keep(reply *agentmatrix.Reply) {
	c.calls = reply.Calls
	for _, native := range reply.Native {
		item, kind := map[string]any{}, native["type"].(string)
		for _, field := range codexItemFields[kind] {
			if value, ok := native[field]; ok && value != nil {
				item[field] = value
			}
		}
		if kind == "reasoning" {
			item["encrypted_content"] = native["encrypted_content"]
			delete(item, "content")
		}
		if id, _ := item["id"].(string); !strings.Contains(id, "_") {
			delete(item, "id")
		}
		c.items = append(c.items, item)
	}
}

func (c *codexConversation) answer(results []string) {
	for index, call := range c.calls {
		c.items = append(c.items, map[string]any{
			"type": "function_call_output", "id": c.id("fco"), "call_id": call.ID,
			"output": "Chunk ID: 915304\nWall time: 0.0000 seconds\nProcess exited with code 0\nOutput:\n" + results[index],
		})
	}
}

// picture is what the view_image tool of Codex 0.180.0 returns for a PNG.
func (c *codexConversation) picture() {
	c.items[len(c.items)-1]["output"] = []any{map[string]any{"type": "input_image", "image_url": "data:image/png;base64," + matrixPNG, "detail": "high"}}
}

// remind adds a developer message, as Codex does when the user approves a kind
// of command for good (core/src/context/approved_command_prefix_saved.rs).
func (c *codexConversation) remind(text string) {
	c.items = append(c.items, map[string]any{
		"type": "message", "id": c.id("msg"), "role": "developer", "content": []any{map[string]any{"type": "input_text", "text": text}},
	})
}

func (c *codexConversation) members() map[string]any { return map[string]any{"input": c.items} }

// openCodeConversation is OpenCode's history, as its own Chat Completions code
// sends it (packages/ai/src/protocols/openai-chat.ts at v2.6.6): a call's
// arguments parsed and written again, reasoning_content and reasoning_details on
// every reply that had them, and what a provider put beside a call in extra_content.
type openCodeConversation struct {
	messages []map[string]any
	calls    []agentmatrix.ReplyCall
}

func newOpenCodeConversation(agent *matrixAgent) matrixConversation {
	return &openCodeConversation{messages: agent.recordedList("messages")[:1]}
}

func (c *openCodeConversation) instruct(text string) {
	c.messages = append(c.messages, map[string]any{"role": "user", "content": text})
}

func (c *openCodeConversation) keep(reply *agentmatrix.Reply) {
	c.calls = reply.Calls
	message := map[string]any{"role": "assistant", "content": reply.Text}
	native, _ := reply.Native[0]["tool_calls"].([]any)
	calls := make([]any, len(reply.Calls))
	for index, call := range reply.Calls {
		kept := map[string]any{"id": call.ID, "type": "function", "function": map[string]any{"name": call.Name, "arguments": compactJSON(call.Arguments)}}
		if extra := native[index].(map[string]any)["extra_content"]; extra != nil {
			kept["extra_content"] = extra
		}
		calls[index] = kept
	}
	if len(calls) > 0 {
		message["tool_calls"] = calls
		if reply.Text == "" {
			message["content"] = nil
		}
	}
	if reply.Thinking != "" {
		message["reasoning_content"] = reply.Thinking
	}
	if details := reply.Native[0]["reasoning_details"]; details != nil {
		message["reasoning_details"] = details
	}
	c.messages = append(c.messages, message)
}

func (c *openCodeConversation) answer(results []string) {
	for index, call := range c.calls {
		c.messages = append(c.messages, map[string]any{"role": "tool", "tool_call_id": call.ID, "content": results[index]})
	}
}

// picture sends what the read tool returns for a PNG in a message of its own, as
// the recording opencode-2.7.0-picture-session does.
func (c *openCodeConversation) picture() {
	c.messages[len(c.messages)-1]["content"] = "Image read successfully: pixel.png [image/png]"
	c.messages = append(c.messages, map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "text", "text": "pixel.png"},
		map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64," + matrixPNG}},
	}})
}

// remind does nothing: OpenCode puts such words into the user's messages.
func (c *openCodeConversation) remind(string) {}

func (c *openCodeConversation) members() map[string]any {
	return map[string]any{"messages": c.messages}
}
