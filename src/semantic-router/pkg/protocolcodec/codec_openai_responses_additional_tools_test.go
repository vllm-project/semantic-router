package protocolcodec

import (
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// codexResponsesLiteTools is the additional_tools item Codex CLI 0.179.0 opens
// a Responses lite request with: its function tools in the "functions"
// namespace.
const codexResponsesLiteTools = `{"type":"additional_tools","id":"at_1","role":"developer","tools":[` +
	`{"type":"namespace","name":"functions","description":"Tools in the functions namespace.","tools":[` +
	`{"type":"function","name":"exec_command","description":"Run a command in a terminal.","strict":false,` +
	`"parameters":{"type":"object","properties":{"cmd":{"type":"string"}},"required":["cmd"]}}]}]}`

// codexResponsesLiteRequest has the shape Codex CLI 0.179.0 sends for a model
// its catalog runs in Responses lite mode: no top-level tools, the
// additional_tools item first, a history call under the namespace, and
// reasoning.context.
const codexResponsesLiteRequest = `{
	"model":"gpt-6.3-astra",
	"store":false,
	"input":[` + codexResponsesLiteTools + `,
		{"type":"message","role":"developer","content":[{"type":"input_text","text":"You are a coding agent."}]},
		{"type":"message","role":"user","content":[{"type":"input_text","text":"List the files."}]},
		{"type":"function_call","id":"fc_1","call_id":"call_1","namespace":"functions","name":"exec_command","arguments":"{\"cmd\":\"ls\"}"},
		{"type":"function_call_output","call_id":"call_1","output":"README.md"}
	],
	"reasoning":{"effort":"low","context":"all_turns"}
}`

type encodedResponsesRequest struct {
	Input     []json.RawMessage `json:"input"`
	Tools     json.RawMessage   `json:"tools"`
	Reasoning json.RawMessage   `json:"reasoning"`
}

func encodeAdditionalToolsRequest(t *testing.T, body string, hosted bool, change func(*llmprotocol.Request)) encodedResponsesRequest {
	t.Helper()
	engine := NewBuiltinEngine()
	request, envelope, _, err := engine.DecodeRequestForMutation(llmprotocol.OpenAIResponsesV1, []byte(body))
	require.NoError(t, err)
	request.KeepToolNamespaces = hosted
	if change != nil {
		change(&request)
	}
	encoded, err := engine.EncodeRequest(llmprotocol.OpenAIResponsesV1, request, envelope)
	require.NoError(t, err)
	var wire encodedResponsesRequest
	require.NoError(t, json.Unmarshal(encoded.Body, &wire))
	return wire
}

func itemTypes(t *testing.T, items []json.RawMessage) []string {
	t.Helper()
	types := make([]string, 0, len(items))
	for _, item := range items {
		var typed struct {
			Type string `json:"type"`
		}
		require.NoError(t, json.Unmarshal(item, &typed))
		types = append(types, typed.Type)
	}
	return types
}

// Every backend and routing signal sees the item's tools among the request's,
// flattened from their namespace, and a backend's call to one goes back to the
// client under its namespace.
func TestAdditionalToolsJoinTheRequestTools(t *testing.T) {
	request := decodeNamespaceRequest(t, codexResponsesLiteRequest)
	require.Len(t, request.Tools, 1)
	tool := request.Tools[0]
	require.Equal(t, "functions__exec_command", tool.Name)
	require.Equal(t, []any{"functions", "exec_command", 1}, []any{tool.Namespace, tool.LocalName, tool.InputItem})
	require.Len(t, request.InputToolItems, 1)
	require.JSONEq(t, codexResponsesLiteTools, string(request.InputToolItems[0].Raw))
	require.Equal(t, []string{"functions__exec_command"}, request.InputToolItems[0].Names)
	require.Equal(t, "all_turns", request.ReasoningContext)

	restored := llmprotocol.RequestToolNamespaces(request.Tools).RestoreCall(&llmprotocol.ToolCall{Name: "functions__exec_command"})
	require.Equal(t, []string{"functions", "exec_command"}, []string{restored.Namespace, restored.Name})
}

// A backend that keeps namespaces, as OpenAI-hosted Responses does, receives
// the item as Codex sent it, first in the input, and no top-level tools.
func TestAdditionalToolsReachANamespaceBackendInPlace(t *testing.T) {
	wire := encodeAdditionalToolsRequest(t, codexResponsesLiteRequest, true, nil)
	require.Nil(t, wire.Tools)
	require.Equal(t, []string{"additional_tools", "message", "message", "function_call", "function_call_output"}, itemTypes(t, wire.Input))
	require.JSONEq(t, codexResponsesLiteTools, string(wire.Input[0]))
	var call map[string]any
	require.NoError(t, json.Unmarshal(wire.Input[3], &call))
	require.Equal(t, []any{"functions", "exec_command"}, []any{call["namespace"], call["name"]})
	require.JSONEq(t, `{"effort":"low","context":"all_turns"}`, string(wire.Reasoning))
}

// Any other Responses backend receives the item's tools among the top-level
// tools, under their flat names, as Chat Completions and Messages do.
func TestAdditionalToolsReachAnotherResponsesBackendAsTopLevelTools(t *testing.T) {
	wire := encodeAdditionalToolsRequest(t, codexResponsesLiteRequest, false, nil)
	require.Equal(t, []string{"message", "message", "function_call", "function_call_output"}, itemTypes(t, wire.Input))
	var tools []map[string]any
	require.NoError(t, json.Unmarshal(wire.Tools, &tools))
	require.Len(t, tools, 1)
	require.Equal(t, "functions__exec_command", tools[0]["name"])
}

// An item later in the input reaches a namespace backend after the messages
// that came before it.
func TestAdditionalToolsKeepTheirPlaceInTheConversation(t *testing.T) {
	body := `{"model":"m","input":[
		{"type":"message","role":"user","content":[{"type":"input_text","text":"Hello."}]},
		{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Hi."}]},
		{"type":"additional_tools","role":"developer","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}]},
		{"type":"message","role":"user","content":[{"type":"input_text","text":"Look up apple."}]}
	]}`
	wire := encodeAdditionalToolsRequest(t, body, true, nil)
	require.Equal(t, []string{"message", "message", "additional_tools", "message"}, itemTypes(t, wire.Input))
	require.Nil(t, wire.Tools)
}

// A name declared at the top level and again in an item takes the later
// definition, so every backend gets the name once. A namespace backend still
// receives the top-level definition as it was sent, beside the item.
func TestAdditionalToolsTakeThePlaceOfAnEarlierDefinition(t *testing.T) {
	body := `{"model":"m","input":[
		{"type":"additional_tools","role":"developer","tools":[{"type":"function","name":"lookup","description":"newer","parameters":{"type":"object"}}]},
		{"type":"message","role":"user","content":[{"type":"input_text","text":"Look up apple."}]}
	],"tools":[
		{"type":"function","name":"lookup","description":"older","parameters":{"type":"object"}},
		{"type":"function","name":"define","description":"define","parameters":{"type":"object"}}
	]}`
	request := decodeNamespaceRequest(t, body)
	require.Len(t, request.Tools, 2)
	require.Equal(t, []string{"lookup", "newer", "define"}, []string{request.Tools[0].Name, request.Tools[0].Description, request.Tools[1].Name})

	wire := encodeAdditionalToolsRequest(t, body, true, nil)
	require.JSONEq(t, `[
		{"type":"function","name":"lookup","description":"older","parameters":{"type":"object"}},
		{"type":"function","name":"define","description":"define","parameters":{"type":"object"}}
	]`, string(wire.Tools))
	require.Equal(t, []string{"additional_tools", "message"}, itemTypes(t, wire.Input))
}

// A tool filter that removed one of an item's tools leaves the item behind:
// the remaining tools reach even a namespace backend at the top level.
func TestAdditionalToolsYieldToAToolFilter(t *testing.T) {
	body := `{"model":"m","input":[
		{"type":"additional_tools","role":"developer","tools":[
			{"type":"function","name":"lookup","parameters":{"type":"object"}},
			{"type":"function","name":"define","parameters":{"type":"object"}}
		]},
		{"type":"message","role":"user","content":[{"type":"input_text","text":"Look up apple."}]}
	]}`
	wire := encodeAdditionalToolsRequest(t, body, true, func(request *llmprotocol.Request) {
		request.Tools = request.Tools[:1]
		request.Generation++
	})
	require.Equal(t, []string{"message"}, itemTypes(t, wire.Input))
	var tools []map[string]any
	require.NoError(t, json.Unmarshal(wire.Tools, &tools))
	require.Len(t, tools, 1)
	require.Equal(t, "lookup", tools[0]["name"])
}

func TestAdditionalToolsItemShapeIsChecked(t *testing.T) {
	engine := NewBuiltinEngine()
	decode := func(item string) (llmprotocol.Request, error) {
		request, _, _, err := engine.DecodeRequest(llmprotocol.OpenAIResponsesV1,
			[]byte(`{"model":"m","input":[`+item+`,{"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]}]}`))
		return request, err
	}
	for name, test := range map[string]struct {
		item, code string
	}{
		"a user item":              {`{"type":"additional_tools","role":"user","tools":[]}`, "invalid_input_item_variant"},
		"no tools":                 {`{"type":"additional_tools","role":"developer"}`, "invalid_input_item_variant"},
		"an unknown field":         {`{"type":"additional_tools","role":"developer","tools":[],"content":[]}`, ""},
		"image generation":         {`{"type":"additional_tools","role":"developer","tools":[{"type":"image_generation"}]}`, "unsupported_tool"},
		"an unsupported tool kind": {`{"type":"additional_tools","role":"developer","tools":[{"type":"file_search"}]}`, "unsupported_tool"},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := decode(test.item)
			var protocolError *llmprotocol.ProtocolError
			require.ErrorAs(t, err, &protocolError)
			if test.code != "" {
				require.Equal(t, test.code, protocolError.Code)
			}
		})
	}
	// Codex sends an item with no tools to allow a guardian replay.
	request, err := decode(`{"type":"additional_tools","id":"at_2","role":"developer","tools":[]}`)
	require.NoError(t, err)
	require.Len(t, request.InputToolItems, 1)
	require.Empty(t, request.Tools)
}

func TestReasoningContextIsCheckedAndCarried(t *testing.T) {
	engine := NewBuiltinEngine()
	decode := func(context string) (llmprotocol.Request, error) {
		request, _, _, err := engine.DecodeRequest(llmprotocol.OpenAIResponsesV1,
			[]byte(`{"model":"m","input":"hi","reasoning":{"context":`+context+`}}`))
		return request, err
	}
	for _, value := range []string{"auto", "current_turn", "all_turns"} {
		request, err := decode(`"` + value + `"`)
		require.NoError(t, err, value)
		require.Equal(t, value, request.ReasoningContext)
	}
	request, err := decode(`null`)
	require.NoError(t, err)
	require.Empty(t, request.ReasoningContext)
	for _, invalid := range []string{`"every_turn"`, `""`, `1`} {
		_, err := decode(invalid)
		var protocolError *llmprotocol.ProtocolError
		require.ErrorAs(t, err, &protocolError, invalid)
		require.Equal(t, "invalid_reasoning_context", protocolError.Code, invalid)
	}
}
