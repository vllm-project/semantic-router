package llmprotocol

import "testing"

// AssistantTextIncomplete reports an answer whose client-visible output
// AssistantText leaves out: anything but text, refusals, tool calls and
// reasoning in the primary assistant output.
func TestAssistantTextIncompleteNamesOutputTheTextLeavesOut(t *testing.T) {
	answer := func(contents ...Content) *Response {
		return &Response{Output: []OutputItem{{Role: RoleAssistant, Content: contents}}}
	}
	text := Content{Kind: ContentText, Text: "Here it is."}
	for _, tc := range []struct {
		name       string
		response   *Response
		incomplete bool
	}{
		{"nil", nil, false},
		{"text", answer(text), false},
		{"text, refusal, tool call and reasoning", answer(text, Content{Kind: ContentRefusal, Text: "No."},
			Content{Kind: ContentToolCall, ToolCall: &ToolCall{Name: "lookup", Arguments: "{}"}},
			Content{Kind: ContentReasoning, Text: "hidden"}), false},
		{"generated image", answer(text, Content{Kind: ContentGeneratedImage, GeneratedImage: &GeneratedImage{Status: ImageGenerationCompleted}}), true},
		{"image alone", answer(Content{Kind: ContentImage, URL: "https://example.com/cat.png"}), true},
		{"audio", answer(text, Content{Kind: ContentAudio, Data: "UklGRg=="}), true},
		{"video", answer(text, Content{Kind: ContentVideo, URL: "https://example.com/cat.mp4"}), true},
		{"file", answer(text, Content{Kind: ContentFile, FileID: "file_1"}), true},
		{"server tool", answer(Content{Kind: ContentServerTool, Raw: []byte(`{"type":"server_tool_use"}`)}, text), true},
		{"generated image in a later item", &Response{Output: []OutputItem{
			{Role: RoleAssistant, Content: []Content{text}},
			{Role: RoleAssistant, Content: []Content{{Kind: ContentGeneratedImage, GeneratedImage: &GeneratedImage{Status: ImageGenerationCompleted}}}},
		}}, true},
		{"a tool output item", &Response{Output: []OutputItem{
			{Role: RoleAssistant, Content: []Content{text}},
			{Role: RoleTool, Content: []Content{{Kind: ContentToolResult, ToolResult: &ToolResult{CallID: "call_1"}}}},
		}}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.response.AssistantTextIncomplete(); got != tc.incomplete {
				t.Fatalf("AssistantTextIncomplete() = %v, want %v", got, tc.incomplete)
			}
		})
	}
}
