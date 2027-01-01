package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// customToolRouter is a gateway whose one model is a Messages backend. Codex's
// entrypoint, which the recorded session's models name too, accepts
// tools.custom.format; the other accepts no loss.
func customToolRouter(t *testing.T) *OpenAIRouter {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(`
version: v0.5
providers:
  defaults:
    model: claude
  models:
    - name: claude
      provider_model_id: claude-sonnet
      api_format: anthropic
      backend_refs: [{name: b, provider: anthropic, endpoint: "https://api.anthropic.example/v1"}]
entrypoints:
  - model_names: [vllm-sr/codex, gpt-5.5, gpt-6.3-astra]
    recipe: default
    default: true
    allow_lossy_translation: [tools.custom.format]
  - model_names: [vllm-sr/strict]
    recipe: default
recipes:
  - name: default
    decisions:
      - name: agents
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: claude}]
`))
	require.NoError(t, err)
	router, err := buildOpenAIRouterFromConfig(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { _ = router.Close() })
	router.CredentialResolver = newTestCredentialResolver(cfg)
	return router
}

// codexPatchTurn is a Codex turn after a freeform apply_patch call: the custom
// tool with its grammar, the call and its output, and a function tool.
const codexPatchTurn = `{"model":%q,"stream":%t,"input":[
	{"type":"message","role":"user","content":[{"type":"input_text","text":"Add a.txt, then list the files."}]},
	{"type":"custom_tool_call","call_id":"call_1","name":"apply_patch","input":"*** Begin Patch\n*** Add File: a.txt\n+<hi> & \"bye\"\n*** End Patch\n"},
	{"type":"custom_tool_call_output","call_id":"call_1","output":"Success. Updated the following files:\nA a.txt\n"}],
	"tools":[{"type":"custom","name":"apply_patch","description":"Use the apply_patch tool to edit files.",
		"format":{"type":"grammar","syntax":"lark","definition":"start: begin_patch hunk+ end_patch\n"}},
	{"type":"function","name":"exec_command","description":"Runs a command.","parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"]}}]}`

const patchInput = "*** Begin Patch\n*** Update File: a.txt\n-<hi> & \"bye\"\n+<bye> \\ é 😀\n*** End Patch\n"

type sentMessages struct {
	Tools []struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		InputSchema json.RawMessage `json:"input_schema"`
	} `json:"tools"`
	Messages []struct {
		Role    string           `json:"role"`
		Content []map[string]any `json:"content"`
	} `json:"messages"`
}

func readSentMessages(t *testing.T, body string) sentMessages {
	t.Helper()
	var sent sentMessages
	require.NoError(t, json.Unmarshal([]byte(body), &sent), body)
	return sent
}

func sendCodexTurn(t *testing.T, router *OpenAIRouter, body string) (string, *RequestContext) {
	t.Helper()
	ctx := &RequestContext{Headers: map[string]string{}}
	return dispatchedBody(t, sendRequest(t, router, "/v1/responses", body, ctx)), ctx
}

// A Messages backend gets Codex's freeform apply_patch as a function whose one
// string input carries the patch, its grammar in that input's description, and
// the earlier call and its output as a tool_use of {"input": patch} and its
// tool_result.
func TestCustomToolsReachAMessagesBackendAsFunctions(t *testing.T) {
	body, ctx := sendCodexTurn(t, customToolRouter(t), fmt.Sprintf(codexPatchTurn, "vllm-sr/codex", false))
	sent := readSentMessages(t, body)

	require.Len(t, sent.Tools, 2)
	require.Equal(t, []string{"apply_patch", "Use the apply_patch tool to edit files."}, []string{sent.Tools[0].Name, sent.Tools[0].Description})
	require.JSONEq(t, `{"type":"object","properties":{"input":{"type":"string",`+
		`"description":"The tool's input, as free-form text that matches this lark grammar:\nstart: begin_patch hunk+ end_patch\n"}},`+
		`"required":["input"],"additionalProperties":false}`, string(sent.Tools[0].InputSchema))
	require.Equal(t, "exec_command", sent.Tools[1].Name)

	require.Len(t, sent.Messages, 3)
	call := sent.Messages[1].Content[0]
	require.Equal(t, []any{"tool_use", "call_1", "apply_patch"}, []any{call["type"], call["id"], call["name"]})
	require.Equal(t, map[string]any{"input": "*** Begin Patch\n*** Add File: a.txt\n+<hi> & \"bye\"\n*** End Patch\n"}, call["input"])
	result := sent.Messages[2].Content[0]
	require.Equal(t, []any{"tool_result", "call_1"}, []any{result["type"], result["tool_use_id"]})

	require.Contains(t, diagnosticFields(ctx.ProtocolDiagnostics), llmprotocol.LossyFieldCustomToolFormat)
}

func diagnosticFields(diagnostics llmprotocol.Diagnostics) []string {
	fields := make([]string, 0, len(diagnostics))
	for _, diagnostic := range diagnostics {
		fields = append(fields, diagnostic.Field)
	}
	return fields
}

// A grammar reaches a Messages backend only through an entrypoint that
// accepts tools.custom.format; elsewhere the turn is refused, naming the
// setting. A custom tool without a grammar loses nothing and goes everywhere.
func TestACustomToolGrammarFollowsTheEntrypoint(t *testing.T) {
	router := customToolRouter(t)
	requireRefused(t, sendRequest(t, router, "/v1/responses", fmt.Sprintf(codexPatchTurn, "vllm-sr/strict", false), &RequestContext{Headers: map[string]string{}}),
		"tools.custom.format in global.router.allow_lossy_translation")

	textTool := strings.Replace(fmt.Sprintf(codexPatchTurn, "vllm-sr/strict", false),
		`"format":{"type":"grammar","syntax":"lark","definition":"start: begin_patch hunk+ end_patch\n"}`, `"format":{"type":"text"}`, 1)
	body, ctx := sendCodexTurn(t, router, textTool)
	require.Contains(t, string(readSentMessages(t, body).Tools[0].InputSchema), "The tool's input, as free-form text.")
	require.NotContains(t, diagnosticFields(ctx.ProtocolDiagnostics), llmprotocol.LossyFieldCustomToolFormat)
}

// The backend's tool_use of apply_patch reaches Codex as the custom call, with
// the patch as its input; its call of a function tool stays a function call.
func TestAMessagesBackendsCustomCallReachesCodexAsTheCustomCall(t *testing.T) {
	router := customToolRouter(t)
	_, ctx := sendCodexTurn(t, router, fmt.Sprintf(codexPatchTurn, "vllm-sr/codex", false))
	wrapped, err := json.Marshal(map[string]string{"input": patchInput})
	require.NoError(t, err)
	reply := `{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet","content":[{"type":"text","text":"Patching."},` +
		`{"type":"tool_use","id":"toolu_1","name":"apply_patch","input":` + string(wrapped) + `},` +
		`{"type":"tool_use","id":"toolu_2","name":"exec_command","input":{"cmd":"ls"}}],` +
		`"stop_reason":"tool_use","stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":20}}`

	var response struct {
		Output []map[string]any `json:"output"`
	}
	received := answerMessagesTurn(t, router, ctx, "application/json", reply)
	require.NoError(t, json.Unmarshal([]byte(received), &response), received)
	require.Len(t, response.Output, 3)
	patch := response.Output[1]
	require.Equal(t, []any{"custom_tool_call", "toolu_1", "apply_patch", patchInput}, []any{patch["type"], patch["call_id"], patch["name"], patch["input"]})
	require.Equal(t, []any{"function_call", "exec_command", `{"cmd":"ls"}`}, []any{response.Output[2]["type"], response.Output[2]["name"], response.Output[2]["arguments"]})
}

// Streamed, the custom call's input deltas are the patch's own text, however
// the backend splits its JSON, and the client stream keeps the Responses
// contract.
func TestAStreamedCustomCallReachesCodexAsTheCustomCall(t *testing.T) {
	router := customToolRouter(t)
	_, ctx := sendCodexTurn(t, router, fmt.Sprintf(codexPatchTurn, "vllm-sr/codex", true))
	wrapped, err := json.Marshal(map[string]string{"input": patchInput})
	require.NoError(t, err)
	var fragments []string
	for rest := string(wrapped); rest != ""; {
		size := min(7, len(rest))
		fragments, rest = append(fragments, rest[:size]), rest[size:]
	}
	events := []string{
		`{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_1","name":"apply_patch","input":{}}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":""}}`,
	}
	for _, fragment := range fragments {
		partial, marshalErr := json.Marshal(fragment)
		require.NoError(t, marshalErr)
		events = append(events, `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":`+string(partial)+`}}`)
	}
	events = append(events, `{"type":"content_block_stop","index":0}`,
		`{"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":20}}`,
		`{"type":"message_stop"}`)
	reads := make([]string, 0, len(events))
	for _, data := range events {
		var typed struct {
			Type string `json:"type"`
		}
		require.NoError(t, json.Unmarshal([]byte(data), &typed))
		reads = append(reads, "event: "+typed.Type+"\ndata: "+data+"\n\n")
	}

	received := answerMessagesTurn(t, router, ctx, "text/event-stream", reads...)
	var deltas strings.Builder
	var done map[string]any
	for _, frame := range strings.Split(strings.TrimSpace(received), "\n\n") {
		_, data, found := strings.Cut(frame, "data: ")
		require.True(t, found, "frame %q", frame)
		var event struct {
			Type  string         `json:"type"`
			Delta string         `json:"delta"`
			Item  map[string]any `json:"item"`
		}
		require.NoError(t, json.Unmarshal([]byte(data), &event), data)
		require.NotEqual(t, "response.function_call_arguments.delta", event.Type, "the custom call streamed as a function call")
		switch event.Type {
		case "response.custom_tool_call_input.delta":
			deltas.WriteString(event.Delta)
		case "response.output_item.done":
			done = event.Item
		}
	}
	require.Equal(t, patchInput, deltas.String())
	require.Equal(t, []any{"custom_tool_call", "toolu_1", "apply_patch", patchInput}, []any{done["type"], done["call_id"], done["name"], done["input"]})

	verify, err := protocolcodec.NewBuiltinEngine().NewStream(llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIResponsesV1,
		llmprotocol.StreamContext{Context: context.Background(), PublicModel: "vllm-sr/codex"})
	require.NoError(t, err)
	_, _, _, err = verify.Push([]byte(received))
	require.NoError(t, err, "the client stream breaks the Responses contract")
}

// A Chat client's custom tool takes the same way: its call comes back as a
// Chat custom tool call.
func TestAChatClientsCustomToolRunsOnAMessagesBackend(t *testing.T) {
	router := customToolRouter(t)
	ctx := &RequestContext{Headers: map[string]string{}}
	body := dispatchedBody(t, sendRequest(t, router, "/v1/chat/completions", `{"model":"vllm-sr/codex","messages":[{"role":"user","content":"Edit a.txt"}],`+
		`"tools":[{"type":"custom","custom":{"name":"apply_patch","description":"Edit files with a patch.",`+
		`"format":{"type":"grammar","grammar":{"syntax":"lark","definition":"start: begin_patch hunk end_patch\n"}}}}]}`, ctx))
	require.Equal(t, "apply_patch", readSentMessages(t, body).Tools[0].Name)

	reply := `{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet","content":[` +
		`{"type":"tool_use","id":"toolu_1","name":"apply_patch","input":{"input":"*** Begin Patch\n*** End Patch\n"}}],` +
		`"stop_reason":"tool_use","stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":20}}`
	var completion struct {
		Choices []struct {
			Message struct {
				ToolCalls []struct {
					ID     string `json:"id"`
					Type   string `json:"type"`
					Custom struct {
						Name  string `json:"name"`
						Input string `json:"input"`
					} `json:"custom"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
	}
	received := answerMessagesTurn(t, router, ctx, "application/json", reply)
	require.NoError(t, json.Unmarshal([]byte(received), &completion), received)
	call := completion.Choices[0].Message.ToolCalls[0]
	require.Equal(t, []string{"toolu_1", "custom", "apply_patch", "*** Begin Patch\n*** End Patch\n"}, []string{call.ID, call.Type, call.Custom.Name, call.Custom.Input})
}

// A Codex subagent in Responses lite mode declares code mode's exec, a custom
// tool, in the functions namespace of an additional_tools item. A Messages
// backend gets it as the function functions__exec, and its call reaches Codex
// as the custom call exec in that namespace.
func TestCodeModesExecRunsOnAMessagesBackend(t *testing.T) {
	router := customToolRouter(t)
	body, ctx := sendCodexTurn(t, router, `{"model":"vllm-sr/codex","stream":false,"reasoning":{"effort":"low","context":"all_turns"},"input":[`+
		`{"type":"additional_tools","id":"at_1","role":"developer","tools":[{"type":"namespace","name":"functions","description":"","tools":[`+
		`{"type":"custom","name":"exec","description":"Runs JavaScript.","format":{"type":"grammar","syntax":"lark","definition":"start: SOURCE\nSOURCE: /[\\s\\S]+/\n"}},`+
		`{"type":"function","name":"wait","description":"Waits.","parameters":{"type":"object","properties":{}}}]}]},`+
		`{"type":"message","role":"user","content":[{"type":"input_text","text":"List the files."}]}]}`)
	sent := readSentMessages(t, body)
	require.Equal(t, []string{"functions__exec", "functions__wait"}, []string{sent.Tools[0].Name, sent.Tools[1].Name})
	require.Contains(t, string(sent.Tools[0].InputSchema), "lark grammar")

	source := "const r = await tools.exec_command({cmd: \"ls\"});\ntext(r.output);"
	wrapped, err := json.Marshal(map[string]string{"input": source})
	require.NoError(t, err)
	reply := `{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet","content":[` +
		`{"type":"tool_use","id":"toolu_1","name":"functions__exec","input":` + string(wrapped) + `}],` +
		`"stop_reason":"tool_use","stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":20}}`
	var response struct {
		Output []map[string]any `json:"output"`
	}
	received := answerMessagesTurn(t, router, ctx, "application/json", reply)
	require.NoError(t, json.Unmarshal([]byte(received), &response), received)
	exec := response.Output[0]
	require.Equal(t, []any{"custom_tool_call", "functions", "exec", source}, []any{exec["type"], exec["namespace"], exec["name"], exec["input"]})
}
