package llmprotocol

import (
	"slices"
	"testing"
)

func historyWithReasoning() Request {
	reasoning := Content{Kind: ContentReasoning, Text: "The notes come first."}
	text := func(said string) Content { return Content{Kind: ContentText, Text: said} }
	return Request{Trusted: TrustedMetadata{SourceFormat: OpenAIChatV1}, Messages: []Message{
		{Role: RoleUser, Content: []Content{text("Read the notes.")}},
		{Role: RoleAssistant, Content: []Content{reasoning, text("I read them.")}},
		{Role: RoleUser, Content: []Content{text("And?")}},
		{Role: RoleAssistant, Content: []Content{reasoning}},
	}}
}

func TestProjectReasoningHistoryFitsWhatTheBackendTakes(t *testing.T) {
	request := historyWithReasoning()
	for _, takes := range []ReasoningHistory{"", ReasoningHistoryAccepted, ReasoningHistoryRequired} {
		if got, diagnostics := ProjectReasoningHistory(request, OpenAIChatV1, takes); got.Generation != request.Generation || got.BlankReasoning || len(diagnostics) != 0 {
			t.Errorf("%q changes a history whose replies all have their reasoning", takes)
		}
	}
	for _, target := range []WireFormat{AnthropicMessagesV1, OpenAIResponsesV1} {
		if got, _ := ProjectReasoningHistory(request, target, ReasoningHistoryRefused); got.Generation != request.Generation {
			t.Errorf("the rule of Chat backends changes a request to %s", target)
		}
	}

	refused, diagnostics := ProjectReasoningHistory(request, OpenAIChatV1, ReasoningHistoryRefused)
	if len(refused.Messages) != 3 || len(refused.Messages[1].Content) != 1 || refused.Messages[1].Content[0].Text != "I read them." {
		t.Errorf("the replies without their reasoning = %+v", refused.Messages)
	}
	if refused.Generation == request.Generation || len(diagnostics) != 1 || diagnostics[0].Field != "reasoning" || diagnostics[0].Action != DiagnosticDropped {
		t.Errorf("generation %d, diagnostics %+v", refused.Generation, diagnostics)
	}
	if len(request.Messages) != 4 || len(request.Messages[1].Content) != 2 {
		t.Error("the client's own request changed")
	}
}

// A reply has no reasoning when its model or its client gave none, or when a
// stream opened a block and brought no text.
func TestProjectReasoningHistoryAsksForWhatAReplyLacks(t *testing.T) {
	for name, edit := range map[string]func(content []Content) []Content{
		"none":  func(content []Content) []Content { return content[1:] },
		"empty": func(content []Content) []Content { content[0].Text = ""; return content },
	} {
		request := historyWithReasoning()
		request.Messages[1].Content = edit(slices.Clone(request.Messages[1].Content))
		got, diagnostics := ProjectReasoningHistory(request, OpenAIChatV1, ReasoningHistoryRequired)
		if !got.BlankReasoning || got.Generation == request.Generation || len(diagnostics) != 0 {
			t.Errorf("%s: blank %t, generation %d, diagnostics %+v", name, got.BlankReasoning, got.Generation, diagnostics)
		}
	}
}
