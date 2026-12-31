package agentmatrix

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// talk is a conversation with one model by hand: an instruction and three
// replies, each with two tool calls and their results. good is the request
// after them.
type talk struct {
	family    Family
	providers *Providers
	session   *Session
	header    http.Header
	good      map[string]any
	reply     []byte
}

var filler = strings.Repeat("Read a file before you change it. ", 700)

func thinks(reply int) Step {
	return Step{Thinking: fmt.Sprintf("Thought %d.", reply), Text: fmt.Sprintf("Reply %d.", reply), Calls: []Call{
		{Tool: "run", Arguments: fmt.Sprintf(`{"cmd": "cat a%d"}`, reply)}, {Tool: "run", Arguments: fmt.Sprintf(`{"cmd": "cat b%d"}`, reply)},
	}}
}

// result is what the tool says to a call of thinks.
func result(call ReplyCall) string {
	return "alpha of " + text(object([]byte(call.Arguments))["cmd"])
}

func (talk *talk) send(t *testing.T, request map[string]any, does Step) Request {
	t.Helper()
	talk.session.Script(does)
	posted := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(Encode(request)))
	posted.Header = talk.header
	answer := httptest.NewRecorder()
	talk.providers.ServeHTTP(answer, posted)
	require.Equal(t, http.StatusOK, answer.Code, answer.Body.String())
	talk.reply = answer.Body.Bytes()
	requests := talk.session.Take()
	require.Len(t, requests, 1)
	return requests[0]
}

// startTalk has the two replies kept by keep, which adds a reply and the
// results of its calls to a request.
func startTalk(t *testing.T, family Family, request string, read func([]byte, bool) *Reply, keep func(request map[string]any, reply *Reply)) *talk {
	t.Helper()
	talk := &talk{family: family, providers: &Providers{Models: map[string]Family{"m": family}}, header: http.Header{
		"Anthropic-Beta": {"context-management-2025-06-27,thinking-display-updates-2026-08-18"},
	}}
	session, mark := talk.providers.Session("s")
	talk.session = session
	require.NoError(t, json.Unmarshal([]byte(strings.NewReplacer("FILLER", filler, "MARK", mark).Replace(request)), &talk.good))
	var before Request
	for reply := range 3 {
		got := talk.send(t, talk.good, thinks(reply))
		require.Empty(t, got.Refusals)
		require.Empty(t, got.Lost)
		if before.Kept > 0 {
			require.Empty(t, Parting(before.Prompt, got.Prompt, before.Kept))
			require.GreaterOrEqual(t, got.Usage.Read, before.Usage.Input*95/100)
		}
		require.Positive(t, got.Kept)
		before = got
		reply := read(talk.reply, false)
		require.Empty(t, reply.Faults)
		keep(talk.good, reply)
	}
	got := talk.send(t, talk.good, thinks(3))
	require.Empty(t, got.Refusals)
	require.Empty(t, got.Lost)
	require.Equal(t, map[bool]int{true: 3}[family.remembers()], Thoughts(got.Prompt, ""))
	return talk
}

// at finds a value of a request by member names and positions, -1 the last.
func at(value any, path ...any) any {
	for _, step := range path {
		if name, ok := step.(string); ok {
			value = value.(map[string]any)[name]
			continue
		}
		items, position := value.([]any), step.(int)
		if position < 0 {
			position += len(items)
		}
		value = items[position]
	}
	return value
}

func member(value any, path ...any) map[string]any { return at(value, path...).(map[string]any) }

func cut(value any, name string, position int) {
	items := at(value, name).([]any)
	value.(map[string]any)[name] = append(append([]any{}, items[:position]...), items[position+1:]...)
}

// rule is a change to a good request and what the provider says to it, or ""
// if it takes the request.
type rule struct {
	name string
	edit func(request map[string]any)
	says string
}

// changed is the good request with a change.
func (talk *talk) changed(t *testing.T, edit func(request map[string]any)) map[string]any {
	t.Helper()
	var request map[string]any
	require.NoError(t, json.Unmarshal([]byte(Encode(talk.good)), &request))
	edit(request)
	return request
}

func (talk *talk) check(t *testing.T, rules []rule) {
	t.Helper()
	for _, rule := range rules {
		t.Run(rule.name, func(t *testing.T) {
			got := talk.send(t, talk.changed(t, rule.edit), Step{Text: "Done."})
			said := strings.Join(append(got.Refusals, got.Lost...), "\n")
			require.Contains(t, said, rule.says)
			require.Equal(t, rule.says == "", said == "", said)
		})
	}
}

func startClaudeTalk(t *testing.T) *talk {
	t.Helper()
	mark := map[string]any{"type": "ephemeral"}
	return startTalk(t, Claude{}, `{"model":"m","max_tokens":100,"thinking":{"type":"adaptive","display":"updates"},"context_management":{"edits":[]},
		"system":[{"type":"text","text":"FILLER","cache_control":{"type":"ephemeral"}}],
		"tools":[{"name":"run","description":"Runs.","input_schema":{"type":"object","properties":{"cmd":{"type":"string"},"dir":{"type":"string"}}}},{"name":"other","input_schema":{"type":"object"}}],
		"messages":[{"role":"user","content":[{"type":"text","text":"Go on. MARK","cache_control":{"type":"ephemeral"}}]}]}`,
		ReadMessages, func(request map[string]any, reply *Reply) {
			messages := at(request, "messages").([]any)
			if len(messages) > 1 {
				delete(member(messages, -1, "content", -1), "cache_control")
			}
			blocks := []any{}
			for _, block := range reply.Native {
				blocks = append(blocks, block)
			}
			results := []any{}
			for _, call := range reply.Calls {
				results = append(results, map[string]any{"type": "tool_result", "tool_use_id": call.ID, "content": result(call)})
			}
			member(results, -1)["cache_control"] = mark
			request["messages"] = append(messages, map[string]any{"role": "assistant", "content": blocks}, map[string]any{"role": "user", "content": results})
		})
}

func TestClaudeTakesARequestByItsRules(t *testing.T) {
	const bound = "The block is bound to a different conversation"
	startClaudeTalk(t).check(t, []rule{
		{"a changed system prompt", func(r map[string]any) { member(r, "system", 0)["text"] = filler + "!" }, bound},
		{"a changed tool", func(r map[string]any) { member(r, "tools", 0)["description"] = "Runs it." }, bound},
		{"another tool", func(r map[string]any) {
			r["tools"] = append(at(r, "tools").([]any), map[string]any{"name": "new", "input_schema": map[string]any{"type": "object"}})
		}, bound},
		{"a changed result", func(r map[string]any) { member(r, "messages", 2, "content", 0)["content"] = "beta" }, bound},
		{"the oldest thinking left out", func(r map[string]any) { cut(at(r, "messages", 1), "content", 0) }, ""},
		{"thinking left out in between", func(r map[string]any) { cut(at(r, "messages", 3), "content", 0) }, bound},
		{"a changed signature", func(r map[string]any) { member(r, "messages", 1, "content", 0)["signature"] = "x" }, "Invalid `signature`"},
		{"no signature", func(r map[string]any) { delete(member(r, "messages", 1, "content", 0), "signature") }, "signature: Field required"},
		{"a missing result", func(r map[string]any) { cut(at(r, "messages", 2), "content", 0) }, "ids were found without `tool_result` blocks"},
		{"words before a result", func(r map[string]any) {
			content := at(r, "messages", 2, "content").([]any)
			member(r, "messages", 2)["content"] = append([]any{map[string]any{"type": "text", "text": "Here."}}, content...)
		}, "ids were found without `tool_result` blocks"},
		{"a result of no call", func(r map[string]any) { member(r, "messages", 2, "content", 0)["tool_use_id"] = "toolu_0" }, "unexpected `tool_use_id`"},
		{"an id with other characters", func(r map[string]any) { member(r, "messages", 1, "content", 2)["id"] = "call.1" }, "should match pattern"},
		{"an empty text", func(r map[string]any) { member(r, "messages", 1, "content", 1)["text"] = " " }, "non-whitespace text"},
		{"five marks", func(r map[string]any) {
			for _, block := range []map[string]any{member(r, "tools", 0), member(r, "messages", 1, "content", 1), member(r, "messages", 1, "content", 2)} {
				block["cache_control"] = map[string]any{"type": "ephemeral"}
			}
		}, "A maximum of 4 blocks"},
		{"a mark on thinking", func(r map[string]any) {
			member(r, "messages", 1, "content", 0)["cache_control"] = map[string]any{"type": "ephemeral"}
		}, "cache_control: Extra inputs are not permitted"},
		{"a member it does not know", func(r map[string]any) { r["reasoning_effort"] = "high" }, "reasoning_effort: Extra inputs are not permitted"},
		{"no limit", func(r map[string]any) { delete(r, "max_tokens") }, "max_tokens: Field required"},
		{"an old thinking mode", func(r map[string]any) { member(r, "thinking")["type"] = "enabled" }, "not supported for this model"},
		{"no thinking, at a high effort", func(r map[string]any) {
			r["thinking"], r["output_config"] = map[string]any{"type": "disabled"}, map[string]any{"effort": "high"}
		}, ""},
		{"no thinking, at a higher one", func(r map[string]any) {
			r["thinking"], r["output_config"] = map[string]any{"type": "disabled"}, map[string]any{"effort": "max"}
		}, "output_config.effort 'max' is not supported when thinking is disabled"},
		{"a conversation the assistant ends", func(r map[string]any) { cut(r, "messages", 6) }, "must end with a user message"},
		{"a system message after the assistant", func(r map[string]any) {
			messages := at(r, "messages").([]any)
			r["messages"] = append(append(append([]any{}, messages[:2]...), map[string]any{"role": "system", "content": "Now."}), messages[2:]...)
		}, "must directly follow a user turn"},
	})
	talk := startClaudeTalk(t)
	talk.header = http.Header{}
	require.Len(t, talk.send(t, talk.good, thinks(4)).Refusals, 2, "two members need a beta header")
}

func TestAClaudeThatAlwaysThinksRefusesAnOff(t *testing.T) {
	talk := startClaudeTalk(t)
	talk.providers.Models["m"] = Claude{Thinks: true}
	talk.check(t, []rule{{"no thinking", func(r map[string]any) { r["thinking"] = map[string]any{"type": "disabled"} }, `"thinking.type.disabled" is not supported for this model`}})
}

// A deferred tool that nothing names is no part of the prompt, so it can come
// and go. Once named, it stands where it was named.
func TestClaudeKeepsItsThinkingWhenAToolArrives(t *testing.T) {
	const bound = "The block is bound to a different conversation"
	late := func(r map[string]any) {
		r["tools"] = append(at(r, "tools").([]any), map[string]any{"name": "late", "input_schema": map[string]any{"type": "object"}, "defer_loading": true})
	}
	change := func(kind string, tool map[string]any) func(map[string]any) {
		return func(r map[string]any) {
			late(r)
			block := map[string]any{"type": kind, "tool": tool}
			r["messages"] = append(at(r, "messages").([]any), map[string]any{"role": "system", "content": []any{block}})
		}
	}
	named := map[string]any{"type": "tool_reference", "name": "late"}
	defined := map[string]any{"type": "tool_definition", "definition": map[string]any{"name": "new", "input_schema": map[string]any{"type": "object"}}}
	talk := startClaudeTalk(t)
	talk.header.Add("anthropic-beta", "mid-conversation-tool-changes-2026-07-01")
	talk.check(t, []rule{
		{"a deferred tool", late, ""},
		{"named in a system message", change("tool_addition", named), ""},
		{"taken back", change("tool_removal", named), ""},
		{"named in a result", func(r map[string]any) {
			late(r)
			member(r, "messages", -1, "content", 0)["content"] = []any{map[string]any{"type": "tool_reference", "tool_name": "late"}}
		}, ""},
		{"named before older thinking", func(r map[string]any) {
			late(r)
			member(r, "messages", 2, "content", 0)["content"] = []any{map[string]any{"type": "tool_reference", "tool_name": "late"}}
		}, bound},
		{"an unknown name", change("tool_addition", map[string]any{"type": "tool_reference", "name": "none"}), "tool reference 'none' not found"},
		{"a definition without its header", change("tool_addition", defined), "tool_definition: Extra inputs are not permitted"},
		{"nothing but deferred tools", func(r map[string]any) {
			for _, tool := range at(r, "tools").([]any) {
				tool.(map[string]any)["defer_loading"] = true
			}
		}, "At least one tool must have defer_loading=false"},
		{"a cache mark on a deferred tool", func(r map[string]any) {
			late(r)
			member(r, "tools", -1)["cache_control"] = map[string]any{"type": "ephemeral"}
		}, "cannot have both defer_loading=true and cache_control set"},
		{"a message that ends", func(r map[string]any) {
			r["messages"] = append(at(r, "messages").([]any), map[string]any{"role": "system", "clear_at": "next_user_message", "content": "Be brief."})
		}, "clear_at: Extra inputs are not permitted"},
	})
	talk.header.Add("anthropic-beta", "inline-tools-2026-09-15")
	talk.check(t, []rule{{"a definition with its header", change("tool_addition", defined), ""}})
}

// insert puts an entry into a list of the request, at its end for -1.
func insert(r map[string]any, list string, index int, entry map[string]any) {
	entries := at(r, list).([]any)
	if index < 0 {
		index = len(entries)
	}
	r[list] = slices.Insert(slices.Clone(entries), index, any(entry))
}

// Both providers take another effort in the conversation. OpenAI binds reasoning
// to the request's own effort too, Anthropic only to those in the conversation.
func TestAnotherEffortByEachProvidersRules(t *testing.T) {
	t.Run("OpenAI", func(t *testing.T) {
		const lost = "reasoning removed, prefix_mismatch"
		update := map[string]any{"type": "configuration_update", "reasoning": map[string]any{"effort": "high"}}
		talk := startResponsesTalk(t)
		talk.check(t, []rule{
			{"another setting", func(r map[string]any) { r["reasoning"] = map[string]any{"effort": "high"} }, lost},
			{"an item behind everything", func(r map[string]any) { insert(r, "input", -1, update) }, ""},
			{"an item before older reasoning", func(r map[string]any) { insert(r, "input", 2, update) }, lost},
			{"two in a row", func(r map[string]any) { insert(r, "input", -1, update); insert(r, "input", -1, update) }, "cannot directly follow another one"},
			{"an effort it doesn't take", func(r map[string]any) {
				insert(r, "input", -1, map[string]any{"type": "configuration_update", "reasoning": map[string]any{"effort": "none"}})
			}, "reasoning.effort has an invalid value: none"},
		})
		require.Equal(t, "high", talk.send(t, talk.changed(t, func(r map[string]any) { insert(r, "input", -1, update) }), thinks(5)).Effort)
		talk.session.Steady()
		talk.check(t, []rule{{"one effort for all turns", func(r map[string]any) { insert(r, "input", -1, update) }, "not supported with this model"}})
	})
	t.Run("Anthropic", func(t *testing.T) {
		change := map[string]any{"role": "system", "content": []any{}, "output_config": map[string]any{"effort": "high"}}
		talk := startClaudeTalk(t)
		talk.check(t, []rule{{"without its header", func(r map[string]any) { insert(r, "messages", -1, change) }, "output_config: Extra inputs are not permitted"}})
		talk.header.Add("anthropic-beta", "mid-conversation-output-config-2026-07-01")
		talk.check(t, []rule{
			{"another setting", func(r map[string]any) { r["output_config"] = map[string]any{"effort": "high"} }, ""},
			{"a message behind everything", func(r map[string]any) { insert(r, "messages", -1, change) }, ""},
			{"a message before older thinking", func(r map[string]any) { insert(r, "messages", 1, change) }, "The block is bound to a different conversation"},
			{"with thinking off", func(r map[string]any) {
				member(r, "thinking")["type"] = "disabled"
				insert(r, "messages", -1, change)
			}, "effort cannot change when thinking is disabled"},
		})
		// It starts with the user's next words, which results are not.
		for says, effort := range map[string]string{"": "", "And now?": "high"} {
			require.Equal(t, effort, talk.send(t, talk.changed(t, func(r map[string]any) {
				insert(r, "messages", -1, change)
				if says != "" {
					insert(r, "messages", -1, map[string]any{"role": "user", "content": says})
				}
			}), thinks(5)).Effort)
		}
		talk.session.Steady()
		talk.check(t, []rule{{"one effort for all turns", func(r map[string]any) { insert(r, "messages", -1, change) }, "output_config: Extra inputs are not permitted"}})
	})
}

func startResponsesTalk(t *testing.T) *talk {
	t.Helper()
	return startTalk(t, Responses{}, `{"model":"m","store":false,"include":["reasoning.encrypted_content"],
		"tools":[{"type":"function","name":"run","description":"Runs.","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}],
		"input":[{"type":"message","role":"developer","content":[{"type":"input_text","text":"FILLER"}]},{"type":"message","role":"user","content":[{"type":"input_text","text":"Go on. MARK"}]}]}`,
		ReadResponses, func(request map[string]any, reply *Reply) {
			input := at(request, "input").([]any)
			for _, item := range reply.Native {
				input = append(input, item)
			}
			for _, call := range reply.Calls {
				input = append(input, map[string]any{"type": "function_call_output", "call_id": call.ID, "output": result(call)})
			}
			request["input"] = input
		})
}

func TestResponsesTakesARequestByItsRules(t *testing.T) {
	clock := map[string]any{"type": "function", "name": "clock", "parameters": map[string]any{"type": "object"}}
	joins := func(role string) map[string]any {
		return map[string]any{"type": "additional_tools", "role": role, "tools": []any{clock}}
	}
	// The input is: developer, user, reasoning, message, call, call, output,
	// output, and the second reply.
	startResponsesTalk(t).check(t, []rule{
		{"a changed developer message", func(r map[string]any) { member(r, "input", 0, "content", 0)["text"] = filler + "!" }, "reasoning removed, prefix_mismatch"},
		{"a missing output", func(r map[string]any) { cut(r, "input", 6) }, "No tool output found for function call"},
		{"an output of no call", func(r map[string]any) { cut(r, "input", 4) }, "No tool call found for function call output"},
		{"an item without its reasoning", func(r map[string]any) { cut(r, "input", 2) }, "without its required 'reasoning' item"},
		{"reasoning that led to nothing", func(r map[string]any) {
			input := at(r, "input").([]any)
			r["input"] = append(append([]any{}, input[:3]...), input[6:]...)
		}, "without its required following item"},
		{"changed encrypted reasoning", func(r map[string]any) { member(r, "input", 2)["encrypted_content"] = "x" }, "could not be verified"},
		{"a message without its phase", func(r map[string]any) { delete(member(r, "input", 3), "phase") }, "the phase of a message of the model's own"},
		{"a long call id", func(r map[string]any) { member(r, "input", 4)["call_id"] = strings.Repeat("c", 65) }, "maximum length 64"},
		{"an id of another kind", func(r map[string]any) { member(r, "input", 4)["id"] = "toolu_1" }, "Expected an ID that begins with 'fc'"},
		{"a member it does not know", func(r map[string]any) {
			member(r, "input", 0, "content", 0)["cache_control"] = map[string]any{"type": "ephemeral"}
		}, "Unknown parameter: 'input[0].content[0].cache_control'"},
		{"a sampling control", func(r map[string]any) { r["temperature"] = 0.5 }, "'temperature' is not supported with this model"},
		{"a tool more", func(r map[string]any) { r["tools"] = append(at(r, "tools").([]any), clock) }, "reasoning removed, prefix_mismatch"},
		{"a tool that joins at the end", func(r map[string]any) { r["input"] = append(at(r, "input").([]any), joins("developer")) }, ""},
		{"a tool that joins for the user", func(r map[string]any) { r["input"] = append(at(r, "input").([]any), joins("user")) }, "Supported values are: 'developer'"},
		{"no effort at all", func(r map[string]any) { r["reasoning"] = map[string]any{"effort": "none"} }, "Property reasoning.effort has an invalid value: none"},
	})
}

// A GPT-5 takes a tool that joins later. The call of one comes back without its
// namespace from every client of another API, and that it refuses.
func TestAnOlderGPTWantsTheNamespaceOfAToolThatJoined(t *testing.T) {
	clock := map[string]any{"type": "function", "name": "clock", "parameters": map[string]any{"type": "object"}}
	for _, older := range []bool{false, true} {
		for _, namespace := range []string{"", "tools"} {
			providers := &Providers{Models: map[string]Family{"m": Responses{Older: older}}}
			session, mark := providers.Session("s")
			talk := &talk{providers: providers, session: session, header: http.Header{}}
			got := talk.send(t, map[string]any{"model": "m", "store": false, "input": []any{
				map[string]any{"type": "message", "role": "user", "content": "What time is it? " + mark},
				map[string]any{"type": "additional_tools", "role": "developer", "tools": []any{clock}},
				map[string]any{"type": "function_call", "call_id": "call_1", "name": "clock", "namespace": namespace, "arguments": "{}"},
				map[string]any{"type": "function_call_output", "call_id": "call_1", "output": "Noon."},
			}}, Step{Text: "Noon."})
			require.Equal(t, older && namespace == "", strings.Contains(strings.Join(got.Refusals, "\n"), "Missing namespace for function_call 'clock'"), got.Refusals)
		}
	}
}

const chatOpening = `{"model":"m","tools":[{"type":"function","function":{"name":"run","description":"Runs.","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}}],
	"messages":[{"role":"system","content":"FILLER"},{"role":"user","content":"Go on. MARK"}]}`

var chatPicture = map[string]any{"type": "image_url", "image_url": map[string]any{"url": "data:image/png;base64,iVBORw0KGgo="}}

// illustrate puts a picture behind the words of a message.
func illustrate(message map[string]any) {
	message["content"] = []any{map[string]any{"type": "text", "text": message["content"]}, chatPicture}
}

func keepChat(request map[string]any, reply *Reply) {
	messages := append(at(request, "messages").([]any), reply.Native[0])
	for _, call := range reply.Calls {
		messages = append(messages, map[string]any{"role": "tool", "tool_call_id": call.ID, "content": result(call)})
	}
	request["messages"] = messages
}

func TestChatTakesARequestByItsRules(t *testing.T) {
	// The messages are: system, user, assistant, tool, tool, and the second reply.
	results := []rule{
		{"a missing result", func(r map[string]any) { cut(r, "messages", 3) }, "must be followed by tool messages"},
		{"a result of no call", func(r map[string]any) { member(r, "messages", 3)["tool_call_id"] = "call_0" }, "must be a response to a preceding message"},
	}
	t.Run("OpenAI", func(t *testing.T) {
		startTalk(t, OpenAIChat(), chatOpening, ReadChat, keepChat).check(t, append(results,
			rule{"a member it does not know", func(r map[string]any) { member(r, "messages", 2)["reasoning_content"] = "Hm." }, "Unknown parameter: 'messages[2].reasoning_content'"},
			rule{"a long call id", func(r map[string]any) { member(r, "messages", 2, "tool_calls", 0)["id"] = strings.Repeat("c", 65) }, "is no id this provider takes"},
			rule{"a picture of the user's", func(r map[string]any) { illustrate(member(r, "messages", 1)) }, ""},
			rule{"a picture in a result", func(r map[string]any) { illustrate(member(r, "messages", 3)) }, "but this message with role 'tool' contains an image URL"},
		))
	})
	t.Run("Mistral", func(t *testing.T) {
		startTalk(t, Mistral(), chatOpening, ReadChat, keepChat).check(t, append(results,
			rule{"who asks", func(r map[string]any) { r["user"] = "u-1" }, "body.user: Extra inputs are not permitted"},
			rule{"OpenAI's output limit", func(r map[string]any) { r["max_completion_tokens"] = 9 }, "body.max_completion_tokens"},
			rule{"a cache mark", func(r map[string]any) { member(r, "tools", 0)["cache_control"] = map[string]any{} }, "body.tools[0].cache_control"},
			rule{"a developer", func(r map[string]any) { member(r, "messages", 0)["role"] = "developer" }, "Input tag 'developer'"},
			rule{"a name", func(r map[string]any) { member(r, "messages", 1)["name"] = "ana" }, "body.messages[1].name: Extra inputs are not permitted"},
			rule{"an instruction behind a result", func(r map[string]any) {
				r["messages"] = append(at(r, "messages").([]any), map[string]any{"role": "system", "content": "Be brief."})
			}, ""},
			rule{"another model's reasoning", func(r map[string]any) { member(r, "messages", 2)["reasoning_content"] = "Hm." }, ""},
		))
	})
	t.Run("Gemini, signature in the id", func(t *testing.T) {
		startTalk(t, Gemini(SignedID), chatOpening, ReadChat, keepChat).check(t, append(results,
			rule{"another id", func(r map[string]any) {
				member(r, "messages", 2, "tool_calls", 0)["id"], member(r, "messages", 3)["tool_call_id"] = "call_1", "call_1"
			}, "missing a thought_signature"},
		))
	})
	t.Run("Gemini, signature beside the call", func(t *testing.T) {
		signature := func(r map[string]any) map[string]any { return member(r, "messages", 2, "tool_calls", 0) }
		startTalk(t, Gemini(SignedCall), chatOpening, ReadChat, keepChat).check(t, append(results,
			rule{"no signature", func(r map[string]any) { delete(signature(r), "extra_content") }, "missing a thought_signature"},
			rule{"a changed signature", func(r map[string]any) {
				google := member(signature(r), "extra_content", "google")
				google["thought_signature"] = strings.ToLower(google["thought_signature"].(string))
			}, "Corrupted thought signature"},
			rule{"a second system message", func(r map[string]any) { member(r, "messages", 1)["role"] = "system" }, "reads only the last system message, not messages[0].content"},
		))
		// The signature of an earlier turn may be missing.
		talk := startTalk(t, Gemini(SignedCall), chatOpening, ReadChat, keepChat)
		talk.good["messages"] = append(at(talk.good, "messages").([]any), map[string]any{"role": "user", "content": "Again."})
		delete(signature(talk.good), "extra_content")
		require.Empty(t, talk.send(t, talk.good, thinks(4)).Refusals)
	})
	t.Run("an open model", func(t *testing.T) {
		startTalk(t, OpenModel(), chatOpening, ReadChat, keepChat).check(t, append(results,
			rule{"no reasoning", func(r map[string]any) { delete(member(r, "messages", 2), "reasoning_content") }, "must be passed back"},
			rule{"empty reasoning", func(r map[string]any) { member(r, "messages", 2)["reasoning_content"] = "" }, "must be passed back"},
			rule{"a space for reasoning", func(r map[string]any) { member(r, "messages", 2)["reasoning_content"] = " " }, ""},
			rule{"a second system message", func(r map[string]any) { member(r, "messages", 1)["role"] = "system" }, "System message must be at the beginning"},
			rule{"an effort between its own", func(r map[string]any) { r["reasoning_effort"] = "medium" }, "invalid value: medium. Allowed values are: none, low, high, max."},
			rule{"a picture", func(r map[string]any) { illustrate(member(r, "messages", 1)) }, "unknown variant `image_url`, expected `text`"},
		))
	})
}

// A stand-in for reasoning is taken, and is no reasoning of the model's.
func TestASpaceIsNoThought(t *testing.T) {
	talk := startTalk(t, OpenModel(), chatOpening, ReadChat, keepChat)
	for _, position := range []any{2, 5} {
		member(talk.good, "messages", position)["reasoning_content"] = " "
	}
	got := talk.send(t, talk.good, thinks(4))
	require.Empty(t, got.Refusals)
	require.Equal(t, 1, Thoughts(got.Prompt, ""))
}

// A prompt that parts from the one before is read from the cache only up to
// there, and Parting says where that is.
func TestACacheReadsWhatTwoPromptsShare(t *testing.T) {
	for name, start := range map[string]func(*testing.T) (*talk, string){
		"marked":  func(t *testing.T) (*talk, string) { t.Helper(); return startClaudeTalk(t), "messages.2.content.0" },
		"endings": func(t *testing.T) (*talk, string) { t.Helper(); return startResponsesTalk(t), "input[6]" },
		"prefix": func(t *testing.T) (*talk, string) {
			t.Helper()
			return startTalk(t, OpenModel(), chatOpening, ReadChat, keepChat), "messages[3].content"
		},
	} {
		t.Run(name, func(t *testing.T) {
			talk, where := start(t)
			before := talk.send(t, talk.good, thinks(4))
			require.GreaterOrEqual(t, before.Usage.Read, before.Usage.Input*95/100)
			var request map[string]any
			require.NoError(t, json.Unmarshal([]byte(strings.Replace(Encode(talk.good), "alpha of", "beta of", 1)), &request))
			after := talk.send(t, request, thinks(5))
			require.Less(t, after.Usage.Read, before.Usage.Read)
			require.Contains(t, Parting(before.Prompt, after.Prompt, before.Kept), where)
		})
	}
}

func TestDifferencesNameWhatATranslationLosesOrMakesUp(t *testing.T) {
	talk := startTalk(t, OpenModel(), chatOpening, ReadChat, keepChat)
	client := Render(talk.family, []byte(Encode(talk.good)))
	for name, change := range map[string]struct{ from, to, says string }{
		"other spaces":      {`{\"cmd\": \"cat a1\"}`, `{\"cmd\":\"cat a1\"}`, ""},
		"a lost result":     {`"content":"alpha of cat a1"`, `"content":""`, `lost, or out of its place, messages[6].content: "alpha of cat a1"`},
		"changed arguments": {`{\"cmd\": \"cat a1\"}`, `{\"cmd\": \"cat c1\"}`, `lost, or out of its place, messages[5].tool_calls[0]`},
		"words of its own":  {`"Reply 1."`, `"Reply 1. Truly."`, `the client never said: "Truly."`},
		"a lost tool":       {`"name":"run","parameters"`, `"name":"walk","parameters"`, "lost the tool run"},
		"a changed schema":  {`{"type":"string"}`, `{"type":"number"}`, "the schema of run changed"},
	} {
		t.Run(name, func(t *testing.T) {
			body := Encode(talk.good)
			require.Contains(t, body, change.from)
			said := strings.Join(Differences(client, Render(talk.family, []byte(strings.Replace(body, change.from, change.to, 1)))), "\n")
			if change.says == "" {
				require.Empty(t, said)
			} else {
				require.Contains(t, said, change.says)
			}
		})
	}
}

// An instruction may lose its place and be joined to another. It stays one as
// long as the model reads it as one.
// A picture is the same to its model in every API.
func TestAPictureIsTheSameInEveryAPI(t *testing.T) {
	for name, part := range map[string]string{
		"Messages":  `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}}`,
		"Responses": `{"type":"input_image","image_url":"data:image/png;base64,iVBORw0KGgo=","detail":"high"}`,
		"Chat":      Encode(chatPicture),
	} {
		require.Equal(t, "[picture iVBORw0KGgo=]", picture(object([]byte(part))), name)
	}
	require.Empty(t, picture(object([]byte(`{"type":"text","text":"image_url"}`))))
}

func TestDemotedNamesInstructionsThatBecameTheUsersWords(t *testing.T) {
	client := Prompt{{Kind: PieceSystem, At: "system", Said: "Be brief."}, {Kind: PieceUser, Said: "Go."}, {Kind: PieceSystem, At: "messages.1", Said: "Run no command."}}
	require.Empty(t, Demoted(client, client))
	require.Empty(t, Demoted(client, Prompt{{Kind: PieceSystem, Said: "Be brief.\n\nRun no command."}, {Kind: PieceUser, Said: "Go."}}))
	require.Equal(t, []string{`messages.1: "Run no command."`},
		Demoted(client, Prompt{{Kind: PieceSystem, Said: "Be brief."}, {Kind: PieceUser, Said: "Go."}, {Kind: PieceUser, Said: "Run no command."}}))
}

// Words that reach the model in the user's name don't end the user's turn.
func TestThoughtsCountFromTheUsersOwnWords(t *testing.T) {
	prompt := Prompt{
		{Kind: PieceThinking, ID: "1"},
		{Kind: PieceUser, Said: "Go on."},
		{Kind: PieceThinking, ID: "2"},
		{Kind: PieceThinking},
		{Kind: PieceUser, Said: "Run no command."},
		{Kind: PieceThinking, ID: "3"},
	}
	require.Equal(t, 2, Thoughts(prompt, "Go on."))
	require.Equal(t, 1, Thoughts(prompt, ""))
}
