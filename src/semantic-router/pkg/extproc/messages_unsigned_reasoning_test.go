package extproc

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// sentThinking is the thinking blocks of the request body a Messages backend
// got, with whether each carried a signature.
func sentThinking(t *testing.T, body map[string]any) []bool {
	t.Helper()
	var signed []bool
	messages, _ := body["messages"].([]any)
	for _, entry := range messages {
		message, _ := entry.(map[string]any)
		blocks, _ := message["content"].([]any)
		for _, block := range blocks {
			part, _ := block.(map[string]any)
			if part["type"] == "thinking" {
				signature, _ := part["signature"].(string)
				signed = append(signed, signature != "")
			}
		}
	}
	return signed
}

// Anthropic takes back only the thinking its model signed, and the gateway
// in front of it answers a thinking block without a signature with an empty
// 500. A Codex turn whose history holds a GPT model's reasoning, and a Claude
// Code turn holding thinking another model gave it, reach a Messages backend
// without that reasoning, and the response reports it; signed thinking still
// goes back as it came.
func TestAMessagesBackendNeverGetsUnsignedThinking(t *testing.T) {
	h := newServedModelHarness(t)
	codex := `{"model":"vllm-sr/auto","max_output_tokens":64,"include":["reasoning.encrypted_content"],` +
		`"tools":[{"type":"function","name":"exec_command","parameters":{"type":"object"}}],"input":[` +
		`{"role":"user","content":"PLAINMSG list the files"},` +
		`{"type":"reasoning","id":"rs_1","encrypted_content":"gAAAAB-opaque","summary":[{"type":"summary_text","text":"I will list them first."}]},` +
		`{"type":"function_call","call_id":"call_1","name":"exec_command","arguments":"{\"cmd\":\"ls\"}"},` +
		`{"type":"function_call_output","call_id":"call_1","output":"a.go"}]}`
	claudeCode := func(signature string) string {
		thinking := `{"type":"thinking","thinking":"Another model's plan."}`
		if signature != "" {
			thinking = `{"type":"thinking","thinking":"My own plan.","signature":"` + signature + `"}`
		}
		return `{"model":"vllm-sr/auto","max_tokens":64,"messages":[{"role":"user","content":"PLAINMSG list the files"},` +
			`{"role":"assistant","content":[` + thinking + `,{"type":"tool_use","id":"toolu_1","name":"Bash","input":{"command":"ls"}}]},` +
			`{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"a.go"}]}],` +
			`"tools":[{"name":"Bash","input_schema":{"type":"object"}}]}`
	}
	for name, test := range map[string]struct {
		path, body string
		signed     []bool
	}{
		"codex with GPT reasoning":           {"/v1/responses", codex, nil},
		"claude code with unsigned thinking": {"/v1/messages", claudeCode(""), nil},
		"claude code with signed thinking":   {"/v1/messages", claudeCode("EqQBCkYIBxgCKkBexample"), []bool{true}},
	} {
		t.Run(name, func(t *testing.T) {
			call := h.send(t, test.path, test.body)
			require.Equal(t, http.StatusOK, call.status, "%s", call.body)
			require.Equal(t, []string{"plain-msg"}, call.called)
			require.Equal(t, test.signed, sentThinking(t, call.bodies[0]))
			dropped := strings.Contains(call.header.Get("x-vsr-warnings"), `field="reasoning"`)
			require.Equal(t, test.signed == nil, dropped, "x-vsr-warnings: %s", call.header.Get("x-vsr-warnings"))
			encoded, _ := json.Marshal(call.bodies[0])
			require.NotContains(t, string(encoded), "Another model's plan.")
			require.NotContains(t, string(encoded), "I will list them first.")
		})
	}
}
