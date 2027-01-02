package extproc

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/require"
)

// A GPT labels its messages and wants the labels back. A client without a place
// for them gets them set by the Router; a Responses client says itself what it
// has. Any other model gets none.
func TestAGPTGetsThePhasesOfItsMessages(t *testing.T) {
	const (
		messages = `{"model":"model","max_tokens":900,"tools":[{"name":"run","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":"Go on."},
			{"role":"assistant","content":[{"type":"text","text":"I look."},{"type":"tool_use","id":"toolu_1","name":"run","input":{}}]},
			{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"ok"}]},{"role":"assistant","content":"Done."},{"role":"user","content":"Thanks."}]}`
		chat = `{"model":"model","tools":[{"type":"function","function":{"name":"run","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"Go on."},
			{"role":"assistant","content":"I look.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"run","arguments":"{}"}}]},
			{"role":"tool","tool_call_id":"call_1","content":"ok"},{"role":"assistant","content":"Done."},{"role":"user","content":"Thanks."}]}`
		responses = `{"model":"model","store":false,"input":[{"role":"user","content":"Go on."},{"type":"message","role":"assistant","content":[{"type":"output_text","text":"I look."}]},
			{"type":"function_call","call_id":"call_1","name":"run","arguments":"{}"},{"type":"function_call_output","call_id":"call_1","output":"ok"},{"role":"user","content":"Thanks."}]}`
	)
	const gateway = "provider: openai-compatible, endpoint: \"http://127.0.0.1:4000/v1\""
	for name, test := range map[string]struct {
		path, body, settings, backend string
		want                          []any
	}{
		"Claude Code on OpenAI":     {"/v1/messages", messages, "", "provider: openai", []any{"commentary", "final_answer"}},
		"a Chat client on OpenAI":   {"/v1/chat/completions", chat, "", "provider: openai", []any{"commentary", "final_answer"}},
		"behind a gateway":          {"/v1/messages", messages, "capabilities: [chat, tools, reasoning_continuity], ", gateway, []any{"commentary", "final_answer"}},
		"on any other model":        {"/v1/messages", messages, "", gateway, []any{nil, nil}},
		"a Responses client's none": {"/v1/responses", responses, "", "provider: openai", []any{nil}},
	} {
		t.Run(name, func(t *testing.T) {
			router := dispatchPluginsRouter(t, fmt.Sprintf(`
version: v0.5
providers:
  models:
    - {name: model, api_format: responses, %sbackend_refs: [{%s}]}
recipes:
  - name: default
`, test.settings, test.backend))
			response, ctx := sendThroughPlugins(t, router, test.path, test.body)
			var phases []any
			for _, item := range forwardedJSON(t, response)["input"].([]any) {
				if item := item.(map[string]any); item["role"] == "assistant" {
					phases = append(phases, item["phase"])
				}
			}
			require.Equal(t, test.want, phases)
			require.Empty(t, ctx.ProtocolDiagnostics)
		})
	}
}
