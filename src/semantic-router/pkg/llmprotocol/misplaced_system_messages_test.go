package llmprotocol

import (
	"encoding/json"
	"reflect"
	"testing"
)

func serverToolResultBlock() Content {
	raw, _ := json.Marshal(map[string]any{"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []any{}})
	return Content{Kind: ContentServerTool, Raw: raw}
}

// Codex sends its developer items after an assistant turn, where a Messages
// backend refuses a system message. Each becomes user text opening the next
// user turn, or a user turn of its own before an assistant turn or at the
// end; one after a user turn, tool results or a server tool's result stays a
// system message, and one after such a system message joins it.
func TestProjectSystemMessagesPlacesInstructionsWhereAMessagesBackendTakesThem(t *testing.T) {
	call := Content{Kind: ContentToolCall, ToolCall: &ToolCall{ID: "call_1", Name: "exec_command", Arguments: "{}"}}
	result := Content{Kind: ContentToolResult, ToolResult: &ToolResult{CallID: "call_1", Content: systemProjectionText("ok")}}
	text := systemProjectionText
	for _, test := range []struct {
		name     string
		messages []Message
		want     []Message
		reason   string
	}{{
		name: "after an assistant turn, before the next instruction",
		messages: []Message{
			{Role: RoleUser, Content: text("first")},
			{Role: RoleAssistant, Content: text("done")},
			{Role: RoleDeveloper, Content: text("<permissions instructions>")},
			{Role: RoleUser, Content: text("next")},
		},
		want: []Message{
			{Role: RoleUser, Content: text("first")},
			{Role: RoleAssistant, Content: text("done")},
			{Role: RoleUser, Content: append(text("<permissions instructions>"), text("next")...)},
		},
		reason: "1 system messages after an assistant turn sent as user text in place",
	}, {
		name: "after an assistant turn, before another assistant turn and at the end",
		messages: []Message{
			{Role: RoleUser, Content: text("first")},
			{Role: RoleAssistant, Content: text("one")},
			{Role: RoleSystem, Content: text("a")},
			{Role: RoleSystem, Content: text("b")},
			{Role: RoleAssistant, Content: text("two")},
			{Role: RoleDeveloper, Content: text("c")},
		},
		want: []Message{
			{Role: RoleUser, Content: text("first")},
			{Role: RoleAssistant, Content: text("one")},
			{Role: RoleUser, Content: text("a\n\nb")},
			{Role: RoleAssistant, Content: text("two")},
			{Role: RoleUser, Content: text("c")},
		},
		reason: "3 system messages after an assistant turn sent as user text in place",
	}, {
		name: "after a user turn, tool results and a server tool's result",
		messages: []Message{
			{Role: RoleUser, Content: text("first")},
			{Role: RoleDeveloper, Content: text("a")},
			{Role: RoleSystem, Content: text("b")},
			{Role: RoleAssistant, Content: []Content{call}},
			{Role: RoleUser, WithToolResults: true, Content: []Content{result}},
			{Role: RoleSystem, Content: text("c")},
			{Role: RoleAssistant, Content: append(text("searching"), serverToolResultBlock())},
			{Role: RoleSystem, Content: text("d")},
		},
		want: []Message{
			{Role: RoleUser, Content: text("first")},
			{Role: RoleDeveloper, Content: text("a\n\nb")},
			{Role: RoleAssistant, Content: []Content{call}},
			{Role: RoleUser, WithToolResults: true, Content: []Content{result}},
			{Role: RoleSystem, Content: text("c")},
			{Role: RoleAssistant, Content: append(text("searching"), serverToolResultBlock())},
			{Role: RoleSystem, Content: text("d")},
		},
		reason: "1 joined to the system message before them",
	}, {
		name: "effort alone goes anywhere, and stays where its text leaves",
		messages: []Message{
			{Role: RoleUser, Content: text("first")},
			{Role: RoleAssistant, Content: text("done")},
			{Role: RoleSystem, ReasoningEffort: "low"},
			{Role: RoleSystem, Content: text("date"), ReasoningEffort: "high"},
			{Role: RoleUser, Content: text("next")},
		},
		want: []Message{
			{Role: RoleUser, Content: text("first")},
			{Role: RoleAssistant, Content: text("done")},
			{Role: RoleSystem, ReasoningEffort: "low"},
			{Role: RoleSystem, ReasoningEffort: "high"},
			{Role: RoleUser, Content: append(text("date"), text("next")...)},
		},
		reason: "1 system messages after an assistant turn sent as user text in place",
	}} {
		t.Run(test.name, func(t *testing.T) {
			request := Request{Trusted: TrustedMetadata{SourceFormat: OpenAIResponsesV1}, Messages: test.messages}
			before := len(test.messages[0].Content)
			projected, diagnostics := ProjectSystemMessages(request, AnthropicMessagesV1)
			if !reflect.DeepEqual(projected.Messages, test.want) {
				t.Fatalf("conversation = %+v", projected.Messages)
			}
			if len(diagnostics) != 1 || diagnostics[0].Field != LossyFieldSystemMessageRole || diagnostics[0].Action != DiagnosticApproximated ||
				diagnostics[0].Target != AnthropicMessagesV1 || diagnostics[0].Reason != test.reason {
				t.Fatalf("diagnostics = %+v", diagnostics)
			}
			if projected.Generation != request.Generation+1 {
				t.Fatal("the source envelope was not retired")
			}
			if len(request.Messages[0].Content) != before || request.Messages[2].Role == RoleUser {
				t.Fatal("the projection rewrote the caller's request")
			}
		})
	}
}
