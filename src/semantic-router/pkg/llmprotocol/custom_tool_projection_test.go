package llmprotocol

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// applyPatchGrammar stands for the lark grammar of Codex's freeform
// apply_patch.
const applyPatchGrammar = "start: begin_patch hunk+ end_patch\nbegin_patch: \"*** Begin Patch\" LF\n"

func customToolRequest() Request {
	isError := false
	return Request{
		Generation: 1,
		Tools: []Tool{
			{Name: "exec_command", InputSchema: json.RawMessage(`{"type":"object"}`)},
			{
				Kind: ToolKindCustom, Name: "apply_patch", Description: "Use the `apply_patch` tool to edit files.",
				CustomFormat: &CustomToolFormat{Syntax: "lark", Definition: applyPatchGrammar},
			},
			{Kind: ToolKindCustom, Name: "note", Description: "Leaves a note."},
		},
		Messages: []Message{
			{Role: RoleUser, Content: []Content{{Kind: ContentText, Text: "Add a.txt"}}},
			{Role: RoleAssistant, Content: []Content{{Kind: ContentToolCall, ToolCall: &ToolCall{
				Kind: ToolKindCustom, ID: "call_1", Name: "apply_patch", Arguments: "*** Begin Patch\n+<hi> & \"bye\"\n*** End Patch\n",
			}}}},
			{Role: RoleTool, Content: []Content{{Kind: ContentToolResult, ToolResult: &ToolResult{
				Kind: ToolKindCustom, CallID: "call_1", Content: []Content{{Kind: ContentText, Text: "Done!"}}, IsError: &isError,
			}}}},
		},
		ToolChoice: ToolChoice{Mode: ToolChoiceNamed, Name: "apply_patch", Kind: ToolKindCustom},
	}
}

// A backend that has only function tools gets each custom tool as a function
// whose one string input carries the free-form input, with the grammar in
// that input's description, and the conversation's custom call and its output
// as a function call and output.
func TestCustomToolsBecomeFunctionsWithOneStringInput(t *testing.T) {
	request := customToolRequest()
	projected, diagnostics := ProjectCustomToolsAsFunctions(request, AnthropicMessagesV1)

	require.Equal(t, request.Tools[0], projected.Tools[0])
	patch := projected.Tools[1]
	require.Equal(t, []any{ToolKind(""), "apply_patch", "Use the `apply_patch` tool to edit files."}, []any{patch.Kind, patch.Name, patch.Description})
	require.Nil(t, patch.CustomFormat)
	require.JSONEq(t, `{"type":"object","properties":{"input":{"type":"string",`+
		`"description":"The tool's input, as free-form text that matches this lark grammar:\nstart: begin_patch hunk+ end_patch\nbegin_patch: \"*** Begin Patch\" LF\n"}},`+
		`"required":["input"],"additionalProperties":false}`, string(patch.InputSchema))
	require.JSONEq(t, `{"type":"object","properties":{"input":{"type":"string","description":"The tool's input, as free-form text."}},`+
		`"required":["input"],"additionalProperties":false}`, string(projected.Tools[2].InputSchema))

	call := projected.Messages[1].Content[0].ToolCall
	require.Equal(t, ToolKind(""), call.Kind)
	require.JSONEq(t, `{"input":"*** Begin Patch\n+<hi> & \"bye\"\n*** End Patch\n"}`, call.Arguments)
	require.Contains(t, call.Arguments, `<hi> & `, "the input was HTML-escaped")
	require.Equal(t, ToolKind(""), projected.Messages[2].Content[0].ToolResult.Kind)
	require.Equal(t, ToolChoice{Mode: ToolChoiceNamed, Name: "apply_patch"}, projected.ToolChoice)
	require.Equal(t, request.Generation+1, projected.Generation)
	require.Len(t, diagnostics, 1)
	require.Equal(t, []any{LossyFieldCustomToolFormat, DiagnosticApproximated}, []any{diagnostics[0].Field, diagnostics[0].Action})

	require.Equal(t, ToolKindCustom, request.Tools[1].Kind, "the client's request changed")
	require.Equal(t, ToolKindCustom, request.Messages[1].Content[0].ToolCall.Kind, "the client's request changed")
}

// A custom tool without a grammar loses nothing, and a request without custom
// tools or calls is left as it is.
func TestOnlyAGrammarIsReportedAndOnlyCustomToolsAreProjected(t *testing.T) {
	request := customToolRequest()
	request.Tools = request.Tools[2:]
	_, diagnostics := ProjectCustomToolsAsFunctions(request, AnthropicMessagesV1)
	require.Empty(t, diagnostics)

	plain := Request{Generation: 3, Tools: []Tool{{Name: "exec_command"}}, Messages: []Message{{Role: RoleUser, Content: []Content{{Kind: ContentText, Text: "hi"}}}}}
	projected, diagnostics := ProjectCustomToolsAsFunctions(plain, AnthropicMessagesV1)
	require.Equal(t, plain, projected)
	require.Empty(t, diagnostics)
}

func TestCustomInputIsWrappedAndUnwrapped(t *testing.T) {
	for _, input := range []string{"", "plain", "*** Begin Patch\n+<a href=\"x\">&amp;</a>\n\t\\path\\ é 😀\n*** End Patch\n"} {
		wrapped := WrapCustomToolInput(input)
		require.True(t, json.Valid([]byte(wrapped)), wrapped)
		require.Equal(t, input, UnwrapCustomToolInput(wrapped))
	}
	for arguments, want := range map[string]string{
		`{}`:                         "",
		`{"input": "x", "other": 1}`: "x",
		`{"cmd":"ls"}`:               `{"cmd":"ls"}`,
		`{"input":5}`:                `{"input":5}`,
		`not json`:                   `not json`,
	} {
		require.Equal(t, want, UnwrapCustomToolInput(arguments), arguments)
	}
}

// A backend's function call to a custom tool goes back to the client as the
// custom call, with the free-form input; other calls are left as they are.
func TestACallToACustomToolComesBackAsTheCustomCall(t *testing.T) {
	tools := RequestCustomTools(customToolRequest().Tools)
	require.Equal(t, CustomTools{"apply_patch": true, "note": true}, tools)
	require.Nil(t, RequestCustomTools([]Tool{{Name: "exec_command"}}))

	response := Response{Output: []OutputItem{{Content: []Content{
		{Kind: ContentText, Text: "Patching."},
		{Kind: ContentToolCall, ToolCall: &ToolCall{ID: "toolu_1", Name: "apply_patch", Arguments: `{"input":"*** Begin Patch\n*** End Patch\n"}`}},
		{Kind: ContentToolCall, ToolCall: &ToolCall{ID: "toolu_2", Name: "exec_command", Arguments: `{"cmd":"ls"}`}},
	}}}}
	tools.RestoreResponse(&response)
	patch := response.Output[0].Content[1].ToolCall
	require.Equal(t, []any{ToolKindCustom, "toolu_1", "apply_patch", "*** Begin Patch\n*** End Patch\n"}, []any{patch.Kind, patch.ID, patch.Name, patch.Arguments})
	require.Equal(t, ToolCall{ID: "toolu_2", Name: "exec_command", Arguments: `{"cmd":"ls"}`}, *response.Output[0].Content[2].ToolCall)

	custom := &ToolCall{Kind: ToolKindCustom, Name: "apply_patch", Arguments: "raw"}
	require.Same(t, custom, tools.RestoreCall(custom), "a custom call was restored again")
}

// The streamed input is the input's own text, read out of the JSON as it
// arrives, however the JSON is split: between any two bytes, inside an escape
// or a surrogate pair. It adds up to what encoding/json reads.
func TestStreamedCustomInputIsTheTextAsItArrives(t *testing.T) {
	for _, arguments := range []string{
		`{"input":"*** Begin Patch\n+\"quoted\" \\ \/ \t\u00e9 \ud83d\ude00 lone \ud83d then \udc00 \ud83dA end\n*** End Patch\n"}`,
		"{ \"input\" :\n \"spaced\" }",
		`{"input":""}`,
		`{"input":"x","other":"ignored \""}`,
	} {
		var want struct {
			Input string `json:"input"`
		}
		require.NoError(t, json.Unmarshal([]byte(arguments), &want))
		for split := 0; split <= len(arguments); split++ {
			input := &customInputStream{}
			streamed := input.push(arguments[:split]) + input.push(arguments[split:])
			require.Equal(t, want.Input, streamed, "split at %d of %s", split, arguments)
			require.Equal(t, want.Input, input.complete(arguments))
		}
		input := &customInputStream{}
		var streamed strings.Builder
		for index := range arguments {
			streamed.WriteString(input.push(arguments[index : index+1]))
		}
		require.Equal(t, want.Input, streamed.String(), "byte by byte: %s", arguments)
	}
}

// Arguments of another shape stream nothing, and the call's completion
// carries the input as UnwrapCustomToolInput reads it.
func TestStreamedArgumentsOfAnotherShapeCompleteWithTheInput(t *testing.T) {
	for arguments, want := range map[string]string{
		`{"cmd":"ls"}`:            `{"cmd":"ls"}`,
		`{"other":1,"input":"x"}`: "x",
		`{"inputs":"x"}`:          `{"inputs":"x"}`,
		`{"input":5}`:             `{"input":5}`,
	} {
		input := &customInputStream{}
		streamed := input.push(arguments)
		require.True(t, strings.HasPrefix(want, streamed), "%s streamed %q", arguments, streamed)
		require.Equal(t, want, input.complete(arguments), arguments)
	}
}

// A streamed call to a custom tool becomes the custom call from its start, its
// deltas carry the input's text, and it completes with the whole input; a
// call to a function tool streams as it is.
func TestAStreamedCallToACustomToolStreamsAsTheCustomCall(t *testing.T) {
	stream := RequestCustomTools(customToolRequest().Tools).Stream()
	require.Nil(t, RequestCustomTools(nil).Stream())
	events := []Event{
		{Type: EventOutputItemStarted, ItemIndex: 1, ToolCall: &ToolCall{ID: "toolu_1", Name: "apply_patch", Arguments: "{}"}},
		{Type: EventToolCallDelta, ItemIndex: 1, ToolCall: &ToolCall{ID: "toolu_1", Name: "apply_patch", Arguments: ""}},
		{Type: EventToolCallDelta, ItemIndex: 1, ToolCall: &ToolCall{ID: "toolu_1", Name: "apply_patch", Arguments: `{"inp`}},
		{Type: EventToolCallDelta, ItemIndex: 1, ToolCall: &ToolCall{ID: "toolu_1", Name: "apply_patch", Arguments: `ut": "a\`}},
		{Type: EventToolCallDelta, ItemIndex: 1, ToolCall: &ToolCall{ID: "toolu_1", Name: "apply_patch", Arguments: `nb"}`}},
		{Type: EventOutputItemStarted, ItemIndex: 2, ToolCall: &ToolCall{ID: "toolu_2", Name: "exec_command", Arguments: "{}"}},
		{Type: EventOutputItemCompleted, ItemIndex: 1, ToolCall: &ToolCall{ID: "toolu_1", Name: "apply_patch", Arguments: `{"input": "a\nb"}`}},
		{Type: EventOutputItemCompleted, ItemIndex: 2, ToolCall: &ToolCall{ID: "toolu_2", Name: "exec_command", Arguments: `{"cmd":"ls"}`}},
	}
	var deltas []string
	for index := range events {
		stream.Restore(&events[index])
		if events[index].Type == EventToolCallDelta {
			deltas = append(deltas, events[index].ToolCall.Arguments)
		}
	}
	for _, index := range []int{0, 1, 2, 3, 4, 6} {
		require.Equal(t, ToolKindCustom, events[index].ToolCall.Kind, "event %d", index)
		require.True(t, events[index].ToolCall.KindKnown, "event %d", index)
	}
	require.Empty(t, events[0].ToolCall.Arguments, "the start kept Messages' empty arguments")
	require.Equal(t, []string{"", "", "a", "\nb"}, deltas)
	require.Equal(t, "a\nb", events[6].ToolCall.Arguments)
	require.Equal(t, ToolCall{ID: "toolu_2", Name: "exec_command", Arguments: "{}"}, *events[5].ToolCall)
	require.Equal(t, ToolCall{ID: "toolu_2", Name: "exec_command", Arguments: `{"cmd":"ls"}`}, *events[7].ToolCall)
}
