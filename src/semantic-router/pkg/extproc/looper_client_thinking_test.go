package extproc

import (
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"
	"github.com/tidwall/sjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

// hopThinking is what a request asks of its model's thinking, in the words of its API.
func hopThinking(body []byte) string {
	var asks []string
	for _, member := range []string{"thinking", "output_config", "reasoning", "reasoning_effort", "chat_template_kwargs"} {
		if value := gjson.GetBytes(body, member); value.Exists() {
			asks = append(asks, member+": "+value.Raw)
		}
	}
	return strings.Join(asks, ", ")
}

// aSwitchOnChat gives the open model a family that turns its thinking on and off.
func aSwitchOnChat(t *testing.T) []func(string) string {
	return []func(string) string{replacing(t, "{name: open,", "{name: open, reasoning: {family: qwen3.8},"), replacing(t, "provider: deepseek", "provider: vllm")}
}

// A Looper calls several models for one answer. Each call is one like any other: its
// model is asked for the thinking that it would be asked for by a decision of its own,
// for a client of the Chat API with the same wish.
func TestALoopersCallsAskForTheThinkingOfAnyOther(t *testing.T) {
	const none, high = `"reasoning_effort":"none"`, `"reasoning_effort":"high"`
	withoutFamily := func(cfg string) string {
		return strings.Replace(cfg, "{name: other, api_format: messages, reasoning: {family: claude-effort-adaptive},", "{name: other, api_format: messages,", 1)
	}
	for _, model := range []string{
		"{model: claude, use_reasoning: true, reasoning_effort: medium}", "{model: claude, use_reasoning: false}", "{model: other}",
		"{model: always, use_reasoning: true, reasoning_effort: medium}", "{model: gpt, use_reasoning: true, reasoning_effort: medium}", "{model: gpt, use_reasoning: false}",
		"{model: open}", "{model: open, use_reasoning: true, reasoning_effort: medium}", "{model: open, use_reasoning: false}",
	} {
		name, _, _ := strings.Cut(strings.TrimPrefix(model, "{model: "), ",")
		name = strings.TrimSuffix(name, "}")
		for _, policy := range []string{"always", "when_client_unset", "never"} {
			edits := []func(string) string{withoutFamily, replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: "+policy)}
			if strings.HasPrefix(model, "{model: open, ") {
				edits = append(edits, aSwitchOnChat(t)...)
			}
			alone := newViewer(t, model, edits...)
			looper := newViewer(t, model, append(edits, replacing(t, "modelRefs: [", "algorithm: {type: workflows, workflows: {mode: static, roles: [{name: thinker, models: ["+name+"]}], final: {model: "+name+"}}}, modelRefs: ["))...)
			const messages, responses, chat = `"max_tokens":4096,"messages":[{"role":"user","content":%q}]`, `"input":%q`, `"messages":[{"role":"user","content":%q}]`
			for _, wish := range []struct{ path, asks, onChat string }{
				{"/v1/messages", messages, ""},
				{"/v1/messages", messages + "," + thinking("omitted"), ""}, // which a model does by itself
				{"/v1/messages", messages + "," + thinking("updates") + `,"output_config":{"effort":"high"}`, high},
				{"/v1/messages", messages + "," + thinkingOff, none},
				{"/v1/messages", messages + "," + thinkingOffAndEffort, none},
				{"/v1/responses", responses + `,"reasoning":{"effort":"none"}`, none},
				{"/v1/chat/completions", chat + "," + none, none},
				{"/v1/chat/completions", chat + "," + high, high},
			} {
				t.Run(fmt.Sprintf("%s, %s, %s", model, policy, wish.asks), func(t *testing.T) {
					want, _, _ := alone.ask(t, chatAPI, wish.onChat, false)
					calls := looper.calls(t, wish.path, fmt.Sprintf(`{"model":"vllm-sr/auto",%s}`, fmt.Sprintf(wish.asks, looper.mark+" Read the notes.")))
					require.Len(t, calls, 2)
					for _, call := range calls {
						require.Equal(t, hopThinking(want.Body), hopThinking(call.Body))
						require.Equal(t, want.Refusals, call.Refusals)
					}
				})
			}
		}
	}
}

// Router Replay keeps a record of each call, which says whose reasoning it went with.
func TestALoopersCallIsRecordedWithItsReasoning(t *testing.T) {
	for _, tc := range []struct{ model, policy, want string }{
		{"claude", "always", `"on" "medium" by the "route"`},
		{"claude", "when_client_unset", `"off" "" by the ""`}, // since a Claude has a word for it that is no effort
		{"claude", "never", `"" "none" by the "client"`},
		{"open", "always", `"on" "medium" by the "route"`},
		{"open", "when_client_unset", `"off" "none" by the "client"`},
		{"open", "never", `"" "none" by the "client"`},
	} {
		v := newViewer(t, "{model: "+tc.model+", use_reasoning: true, reasoning_effort: medium}", append(aSwitchOnChat(t), replacing(t, "reasoning_effort_policy: always", "reasoning_effort_policy: "+tc.policy),
			replacing(t, "modelRefs: [", "algorithm: {type: workflows, workflows: {mode: static, roles: [{name: thinker, models: ["+tc.model+"]}], final: {model: "+tc.model+"}}}, modelRefs: ["))...)
		v.calls(t, "/v1/messages", `{"model":"vllm-sr/auto","max_tokens":4096,`+thinkingOff+`,"messages":[{"role":"user","content":"`+v.mark+` Read the notes."}]}`)
		calls := 0
		for _, recorder := range v.h.router.ReplayRecorders {
			for _, record := range recorder.ListAllRecords() {
				if record.CostAccounting == nil || record.CostAccounting.UnpricedReason != store.UnpricedCountedInParent {
					continue // the client's own request
				}
				calls++
				require.Equal(t, tc.want, fmt.Sprintf("%q %q by the %q", record.ReasoningMode, record.ReasoningEffort, record.ReasoningEffortSource), "%+v", tc)
			}
		}
		require.Equal(t, 2, calls)
	}
}

// Claude Code marks a tool call for the cache when it compacts. Chat has no place for
// that, and the client is told, as by a single Chat model.
func TestALooperSaysWhatItsCallsCannotCarry(t *testing.T) {
	const looper = "algorithm: {type: workflows, workflows: {mode: static, roles: [{name: thinker, models: [open]}], final: {model: open}}}, modelRefs: ["
	v := newViewer(t, "{model: open}", replacing(t, "modelRefs: [", looper))
	for range 2 {
		v.session.Script(agentmatrix.Step{Text: "Done."})
	}
	call := v.h.exchange(t, "/v1/messages", `{"model":"vllm-sr/auto","max_tokens":4096,"tools":[{"name":"Read","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":"`+v.mark+` Read the notes."},
		{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"Read","input":{},"cache_control":{"type":"ephemeral"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"The notes."}]}]}`)
	require.Equal(t, http.StatusOK, call.status, string(call.body))
	require.Contains(t, call.header.Get("x-vsr-warnings"), `field="cache_control"`)
}

// calls sends a request to a decision that calls several models for its answer, and
// returns what they got.
func (v *viewer) calls(t *testing.T, path, body string) []agentmatrix.Request {
	t.Helper()
	for range 6 {
		v.session.Script(agentmatrix.Step{Thinking: thought, Text: "Done."})
	}
	call := v.h.exchange(t, path, body)
	require.Equal(t, http.StatusOK, call.status, string(call.body))
	return v.session.Take()
}

// Each request of Claude Code gets its answer from such a decision, with its thinking on,
// as it was recorded, and turned off.
func TestClaudeCodeGetsItsAnswerFromALooper(t *testing.T) {
	recordings := loadHarnessRecordings(t)
	session := recordings[slices.IndexFunc(recordings, func(recording harnessRecording) bool { return strings.HasPrefix(recording.name, "claude-code") })]
	for name, algorithm := range map[string]string{
		"remom":     "{type: remom, remom: {breadth_schedule: [2], synthesis_model: gpt}}",
		"fusion":    "{type: fusion, fusion: {model: gpt, analysis_models: [claude, open], analysis_mode: one_call}}",
		"workflows": "{type: workflows, workflows: {mode: static, roles: [{name: thinker, models: [claude]}], final: {model: gpt}}}",
	} {
		v := newViewer(t, "{model: claude, use_reasoning: true}, {model: open}, {model: gpt, use_reasoning: true}", replacing(t, "modelRefs: [", "algorithm: "+algorithm+", modelRefs: ["),
			replacing(t, "allow_lossy_translation: [", `allow_lossy_translation: ["messages[].role", `))
		for index, recorded := range session.Requests {
			first := "messages.0.content"
			if gjson.GetBytes(recorded.Body, first).IsArray() {
				first += ".0.text"
			}
			body, err := sjson.SetBytes(recorded.Body, first, v.mark+" "+gjson.GetBytes(recorded.Body, first).Str)
			require.NoError(t, err)
			for _, thinking := range []string{gjson.GetBytes(body, "thinking").Raw, `{"type":"disabled"}`} {
				body, err = sjson.SetRawBytes(body, "thinking", []byte(thinking))
				require.NoError(t, err)
				t.Run(fmt.Sprintf("%s, request %d, %s", name, index, thinking), func(t *testing.T) {
					calls := v.calls(t, session.endpoint(), string(body))
					require.NotEmpty(t, calls)
					for _, call := range calls {
						require.Empty(t, call.Refusals)
					}
				})
			}
		}
	}
}
