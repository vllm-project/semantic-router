package llmprotocol

import "testing"

func TestMarkToolResultMedia(t *testing.T) {
	text := func(s string) Content { return Content{Kind: ContentText, Text: s} }
	image := Content{Kind: ContentImage, Data: "iVBORw0KGgo=", MediaType: "image/png"}
	pdf := Content{Kind: ContentFile, Data: "JVBERi0=", MediaType: "application/pdf", Filename: "spec.pdf"}
	call := Message{Role: RoleAssistant, Content: []Content{
		{Kind: ContentToolCall, ToolCall: &ToolCall{ID: "call_read", Name: "read", Arguments: `{"filePath":"docs/diagram.png"}`}},
		{Kind: ContentToolCall, ToolCall: &ToolCall{ID: "call_ls", Name: "bash", Arguments: `{"command":"ls answers"}`}},
	}}
	tool := func(id, output string) Message {
		return Message{Role: RoleTool, Content: []Content{{Kind: ContentToolResult, ToolResult: &ToolResult{CallID: id, Content: []Content{text(output)}}}}}
	}
	user := func(content ...Content) Message { return Message{Role: RoleUser, Content: content} }
	cases := []struct {
		name    string
		history []Message
		marked  []bool // per message of history
	}{
		{
			// opencode over Chat Completions: the read tool's image follows both tool results.
			name:    "opencode's label and image after the tool results",
			history: []Message{call, tool("call_read", "Image read successfully"), tool("call_ls", "answers/"), user(text("Attached media from tool result:"), image)},
			marked:  []bool{false, false, false, true},
		},
		{
			// Pi over Chat Completions, as its read tool's image was recorded.
			name:    "Pi's label and image after the tool results",
			history: []Message{call, tool("call_read", "Read image file docs/diagram.png [image/png]"), tool("call_ls", "(no output)"), user(text("Attached image(s) from tool result:"), image)},
			marked:  []bool{false, false, false, true},
		},
		{
			name:    "media alone after a tool result",
			history: []Message{call, tool("call_read", "Image read successfully"), user(image), user(pdf)},
			marked:  []bool{false, false, true, true},
		},
		{
			name:    "the label in another case, with a PDF",
			history: []Message{call, tool("call_read", "ok"), user(text("  attached media from tool result:  "), pdf)},
			marked:  []bool{false, false, true},
		},
		{
			// The user's own instruction with a picture, as the harness's image instruction sends it.
			name:    "an instruction with an image after an answer",
			history: []Message{{Role: RoleAssistant, Content: []Content{text("Done.")}}, user(text("Look at docs/diagram.png and describe it."), image)},
			marked:  []bool{false, false},
		},
		{
			name:    "the user's text with an image right after a tool result",
			history: []Message{call, tool("call_read", "ok"), user(text("Stop, use this screenshot instead:"), image)},
			marked:  []bool{false, false, false},
		},
		{
			name:    "the label without media",
			history: []Message{call, tool("call_read", "ok"), user(text("Attached media from tool result:"))},
			marked:  []bool{false, false, false},
		},
		{
			name:    "the label and image after an answer",
			history: []Message{{Role: RoleAssistant, Content: []Content{text("Done.")}}, user(text("Attached media from tool result:"), image)},
			marked:  []bool{false, false},
		},
	}
	for _, tc := range cases {
		MarkToolResultMedia(tc.history)
		for index, message := range tc.history {
			if message.ToolResultMedia != tc.marked[index] || message.WithToolResults != tc.marked[index] {
				t.Errorf("%s: message %d marked %v (with tool results %v), want %v", tc.name, index, message.ToolResultMedia, message.WithToolResults, tc.marked[index])
			}
			if message.ToolResultMedia && StartsConversationTurn(message) {
				t.Errorf("%s: message %d opens a turn", tc.name, index)
			}
		}
	}
}
