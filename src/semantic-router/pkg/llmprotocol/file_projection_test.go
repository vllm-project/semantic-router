package llmprotocol

import (
	"reflect"
	"strings"
	"testing"
)

// Claude Code returns a PDF it read as a file inside the tool result. A model
// without file input gets a note in its place, inside the same tool result,
// and the original request is left as it was.
func TestProjectUnreadableFilesLeavesANoteInPlace(t *testing.T) {
	pdf := Content{Kind: ContentFile, MediaType: "application/pdf", Data: "JVBERi0="}
	request := Request{
		Trusted: TrustedMetadata{SourceFormat: AnthropicMessagesV1},
		Messages: []Message{
			{Role: RoleUser, Content: []Content{{Kind: ContentText, Text: "summarize"}, {Kind: ContentFile, Filename: "notes.txt", MediaType: "text/plain", Data: "bm90ZXM="}}},
			{Role: RoleTool, Content: []Content{{Kind: ContentToolResult, ToolResult: &ToolResult{CallID: "toolu_1", Content: []Content{{Kind: ContentText, Text: "PDF file read"}, pdf}}}}},
			{Role: RoleUser, Content: []Content{{Kind: ContentText, Text: "and now?"}}},
		},
	}
	projected, diagnostics := ProjectUnreadableFiles(request, OpenAIChatV1)

	if got := projected.Messages[0].Content[1]; got.Kind != ContentText || !strings.Contains(got.Text, "notes.txt") {
		t.Fatalf("message file = %+v", got)
	}
	result := projected.Messages[1].Content[0].ToolResult
	if len(result.Content) != 2 || result.Content[0].Text != "PDF file read" ||
		result.Content[1].Kind != ContentText || !strings.Contains(result.Content[1].Text, "application/pdf") {
		t.Fatalf("tool result = %+v", result.Content)
	}
	if request.Messages[1].Content[0].ToolResult.Content[1].Kind != ContentFile || request.Messages[0].Content[1].Kind != ContentFile {
		t.Fatal("the source request was changed")
	}
	if projected.Generation != request.Generation+1 {
		t.Fatalf("generation = %d", projected.Generation)
	}
	if len(diagnostics) != 1 || diagnostics[0].Field != LossyFieldUnreadableFile || diagnostics[0].Action != DiagnosticDropped ||
		!strings.HasPrefix(diagnostics[0].Reason, "2 files") {
		t.Fatalf("diagnostics = %+v", diagnostics)
	}
	if again, none := ProjectUnreadableFiles(projected, OpenAIChatV1); none != nil || again.Generation != projected.Generation {
		t.Fatalf("a request without files changed: %+v", none)
	}
}

// An image has a line in its place that says what it was, as far as that is known,
// and the mark of a cached prefix stays there. A file beside it stays a file.
func TestProjectUnreadableImagesLeavesALineInPlace(t *testing.T) {
	mark := &CacheDirective{Type: "ephemeral"}
	file := Content{Kind: ContentFile, MediaType: "application/pdf", Data: "JVBERi0="}
	request := Request{Messages: []Message{
		{Role: RoleUser, Content: []Content{{Kind: ContentImage, URL: "https://example.com/a.png"}, file}},
		{Role: RoleTool, Content: []Content{{Kind: ContentToolResult, ToolResult: &ToolResult{CallID: "call_1", Content: []Content{
			{Kind: ContentImage, MediaType: "image/png", Data: "iVBORw0=", Detail: "high", Cache: mark},
		}}}}},
	}}
	projected, diagnostics := ProjectUnreadableImages(request, OpenAIChatV1)

	const said = " was left out here, because you cannot read images. Go on without it, and say so if you need what it shows.]"
	if got := projected.Messages[0].Content; !reflect.DeepEqual(got, []Content{{Kind: ContentText, Text: "[An image" + said}, file}) {
		t.Fatalf("message = %+v", got)
	}
	if got := projected.Messages[1].Content[0].ToolResult.Content; !reflect.DeepEqual(got, []Content{{Kind: ContentText, Text: "[An image (image/png)" + said, Cache: mark}}) {
		t.Fatalf("tool result = %+v", got)
	}
	if len(diagnostics) != 1 || diagnostics[0].Field != UnreadableImageField || diagnostics[0].Action != DiagnosticDropped ||
		!strings.HasPrefix(diagnostics[0].Reason, "2 images") {
		t.Fatalf("diagnostics = %+v", diagnostics)
	}
}
