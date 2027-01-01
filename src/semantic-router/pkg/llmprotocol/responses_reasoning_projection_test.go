package llmprotocol

import (
	"reflect"
	"testing"
)

func TestResponsesReasoningProjectionCopiesHistory(t *testing.T) {
	blob := Content{Kind: ContentReasoning, ReasoningDetail: &ReasoningDetail{
		Type: ReasoningDetailEncrypted, Format: OptionalString{Present: true, Value: ReasoningFormatResponses},
		ID: OptionalString{Present: true, Value: "rs"}, Data: OptionalString{Present: true, Value: "cipher"},
	}}
	plain := Content{Kind: ContentReasoning, Text: "private thought", Reasoning: ReasoningScopeText}
	summary := Content{Kind: ContentReasoning, Text: "summary", Reasoning: ReasoningScopeSummary}
	original := Request{Generation: 7, IncludeEncryptedReasoning: true, Messages: []Message{
		{ID: "rs", Role: RoleAssistant, Content: []Content{summary, plain, blob}},
		{ID: "plain", Role: RoleAssistant, Content: []Content{plain}},
		{Role: RoleUser, Content: []Content{{Kind: ContentText, Text: "next"}}},
	}}
	hosted, diagnostics := ProjectResponsesReasoning(original, OpenAIResponsesV1, true)
	if len(diagnostics) != 2 || hosted.Generation != 8 || len(hosted.Messages) != 2 || len(hosted.Messages[0].Content) != 2 || !hosted.IncludeEncryptedReasoning {
		t.Fatalf("hosted projection: %+v, %+v", hosted, diagnostics)
	}
	for _, target := range []WireFormat{OpenAIResponsesV1, OpenAIChatV1, AnthropicMessagesV1} {
		projected, targetDiagnostics := ProjectResponsesReasoning(original, target, false)
		if len(targetDiagnostics) != 2 || projected.Generation != 8 || projected.IncludeEncryptedReasoning || len(projected.Messages) != 3 || !reflect.DeepEqual(projected.Messages[0].Content, []Content{summary, plain}) {
			t.Fatalf("%s projection: %+v, %+v", target, projected, targetDiagnostics)
		}
	}
	if original.Generation != 7 || !original.IncludeEncryptedReasoning || len(original.Messages[0].Content) != 3 || original.Messages[0].Content[1].Text != "private thought" {
		t.Fatalf("projection mutated original: %+v", original)
	}
	unchanged, diagnostics := ProjectResponsesReasoning(hosted, OpenAIResponsesV1, true)
	if len(diagnostics) != 0 || unchanged.Generation != hosted.Generation {
		t.Fatal("projection is not idempotent")
	}
}

func TestResponsesProjectionClearsItemIDsWithoutEncryptedReasoning(t *testing.T) {
	blob := Content{Kind: ContentReasoning, ReasoningDetail: &ReasoningDetail{
		Type: ReasoningDetailEncrypted, Format: OptionalString{Present: true, Value: ReasoningFormatResponses},
		ID: OptionalString{Present: true, Value: "rs_1"}, Data: OptionalString{Present: true, Value: "cipher"},
	}}
	summary := Content{Kind: ContentReasoning, Text: "summary", Reasoning: ReasoningScopeSummary}
	call := &ToolCall{ID: "call_1", Name: "shell", Arguments: `{"command":"make test"}`}
	original := Request{Generation: 3, IncludeEncryptedReasoning: true, Messages: []Message{
		{ID: "msg_user", Role: RoleUser, Content: []Content{{Kind: ContentText, Text: "Run the tests."}}},
		{ID: "rs_1", Role: RoleAssistant, Content: []Content{blob}},
		{ID: "msg_1", Role: RoleAssistant, Content: []Content{{Kind: ContentText, Text: "Running them."}}},
		{ID: "fc_1", Role: RoleAssistant, Content: []Content{{Kind: ContentToolCall, ToolCall: call}}},
		{ID: "fco_1", Role: RoleTool, Content: []Content{{Kind: ContentToolResult, ToolResult: &ToolResult{
			CallID: "call_1", Content: []Content{{Kind: ContentText, Text: "ok"}},
		}}}},
		{ID: "rs_2", Role: RoleAssistant, Content: []Content{summary}},
		{ID: "ig_1", Role: RoleAssistant, Content: []Content{{Kind: ContentGeneratedImage, GeneratedImage: &GeneratedImage{Status: "completed"}}}},
	}}
	ids := func(messages []Message) []string {
		values := make([]string, 0, len(messages))
		for _, message := range messages {
			values = append(values, message.ID)
		}
		return values
	}

	// The reply items whose reasoning item is left out arrive as new input;
	// reasoning and image generation items keep the ids they require.
	compatible, diagnostics := ProjectResponsesReasoning(original, OpenAIResponsesV1, false)
	if got := ids(compatible.Messages); !reflect.DeepEqual(got, []string{"", "", "", "", "rs_2", "ig_1"}) ||
		compatible.Generation != 4 || len(diagnostics) != 2 || compatible.Messages[2].Content[0].ToolCall.ID != "call_1" ||
		compatible.Messages[3].Content[0].ToolResult.CallID != "call_1" {
		t.Fatalf("compatible projection: ids %v, %+v, %+v", got, compatible, diagnostics)
	}
	again, diagnostics := ProjectResponsesReasoning(compatible, OpenAIResponsesV1, false)
	if len(diagnostics) != 0 || again.Generation != compatible.Generation {
		t.Fatal("projection is not idempotent")
	}

	// An OpenAI-hosted backend receives the ciphertext, so every id stays.
	hosted, _ := ProjectResponsesReasoning(original, OpenAIResponsesV1, true)
	if got := ids(hosted.Messages); !reflect.DeepEqual(got, []string{"msg_user", "rs_1", "msg_1", "fc_1", "fco_1", "ig_1"}) {
		t.Fatalf("hosted projection ids = %v", got)
	}
	// Other formats have no item ids to refuse.
	for _, target := range []WireFormat{OpenAIChatV1, AnthropicMessagesV1} {
		projected, _ := ProjectResponsesReasoning(original, target, false)
		if got := ids(projected.Messages); !reflect.DeepEqual(got, []string{"msg_user", "msg_1", "fc_1", "fco_1", "rs_2", "ig_1"}) {
			t.Fatalf("%s projection ids = %v", target, got)
		}
	}
	if got := ids(original.Messages); original.Generation != 3 || !reflect.DeepEqual(got, []string{"msg_user", "rs_1", "msg_1", "fc_1", "fco_1", "rs_2", "ig_1"}) {
		t.Fatalf("projection mutated original: %v", got)
	}

	// With no reasoning state withheld, the ids reach the destination as sent.
	plain := Request{Generation: 1, Messages: []Message{{ID: "msg_user", Role: RoleUser, Content: []Content{{Kind: ContentText, Text: "hi"}}}}}
	unchanged, diagnostics := ProjectResponsesReasoning(plain, OpenAIResponsesV1, false)
	if len(diagnostics) != 0 || !reflect.DeepEqual(unchanged, plain) {
		t.Fatalf("projection without reasoning state: %+v, %+v", unchanged, diagnostics)
	}
	// Withholding only the encrypted reasoning the client asked for is enough.
	asked := plain
	asked.IncludeEncryptedReasoning = true
	cleared, diagnostics := ProjectResponsesReasoning(asked, OpenAIResponsesV1, false)
	if len(diagnostics) != 1 || cleared.Generation != 2 || cleared.Messages[0].ID != "" || asked.Messages[0].ID != "msg_user" {
		t.Fatalf("projection of a request for encrypted reasoning: %+v, %+v", cleared, diagnostics)
	}
}

// A Responses backend that does not receive the encrypted reasoning gets the
// history without the web searches that reasoning produced: OpenAI refuses a
// web_search_call whose reasoning item is missing. The answer stays, with its
// URL citations. A backend that receives the reasoning gets the searches with
// it, and other formats leave them to their own server tool projection.
func TestResponsesProjectionLeavesOutSearchesWhoseReasoningIsWithheld(t *testing.T) {
	blob := Content{Kind: ContentReasoning, ReasoningDetail: &ReasoningDetail{
		Type: ReasoningDetailEncrypted, Format: OptionalString{Present: true, Value: ReasoningFormatResponses},
		ID: OptionalString{Present: true, Value: "rs_1"}, Data: OptionalString{Present: true, Value: "cipher"},
	}}
	search := Content{
		Kind: ContentServerTool, RawFormat: OpenAIResponsesV1,
		Raw: []byte(`{"type":"web_search_call","id":"ws_1","status":"completed","action":{"type":"search","query":"kernel"}}`),
	}
	cited := Content{Kind: ContentText, Text: "Linux 7.2.", Citations: []Citation{{URL: "https://www.kernel.org/", Title: "Kernel", EndIndex: 5}}}
	original := Request{Generation: 5, IncludeEncryptedReasoning: true, Trusted: TrustedMetadata{SourceFormat: OpenAIResponsesV1}, Messages: []Message{
		{Role: RoleUser, Content: []Content{{Kind: ContentText, Text: "Latest kernel?"}}},
		{ID: "rs_1", Role: RoleAssistant, Content: []Content{blob}},
		{ID: "ws_1", Role: RoleAssistant, Content: []Content{search}},
		{ID: "msg_1", Role: RoleAssistant, Content: []Content{cited}},
		{Role: RoleUser, Content: []Content{{Kind: ContentText, Text: "And the one before?"}}},
	}}

	compatible, diagnostics := ProjectResponsesReasoning(original, OpenAIResponsesV1, false)
	if len(compatible.Messages) != 3 || !reflect.DeepEqual(compatible.Messages[1].Content, []Content{cited}) || compatible.Messages[1].ID != "" {
		t.Fatalf("compatible projection: %+v", compatible.Messages)
	}
	fields := map[string]string{}
	for _, diagnostic := range diagnostics {
		fields[diagnostic.Field] = diagnostic.Reason
	}
	if fields["content.server_tool"] != "hosted tool calls left out for a backend that does not receive the encrypted reasoning they belong to" ||
		fields["include"] == "" || fields["input[].encrypted_content"] == "" {
		t.Fatalf("diagnostics = %+v", diagnostics)
	}
	again, diagnostics := ProjectResponsesReasoning(compatible, OpenAIResponsesV1, false)
	if len(diagnostics) != 0 || again.Generation != compatible.Generation {
		t.Fatalf("projection is not idempotent: %+v", diagnostics)
	}

	hosted, _ := ProjectResponsesReasoning(original, OpenAIResponsesV1, true)
	if len(hosted.Messages) != 5 || !reflect.DeepEqual(hosted.Messages[2].Content, []Content{search}) || !reflect.DeepEqual(hosted.Messages[3].Content, []Content{cited}) {
		t.Fatalf("hosted projection: %+v", hosted.Messages)
	}
	for _, target := range []WireFormat{OpenAIChatV1, AnthropicMessagesV1} {
		projected, _ := ProjectResponsesReasoning(original, target, false)
		if !reflect.DeepEqual(projected.Messages[1].Content, []Content{search}) {
			t.Fatalf("%s projection: %+v", target, projected.Messages)
		}
	}
	if len(original.Messages) != 5 || !reflect.DeepEqual(original.Messages[2].Content, []Content{search}) {
		t.Fatal("projection mutated original")
	}
}

func TestResponsesProjectionPreservesSignedThinking(t *testing.T) {
	signed := Content{Kind: ContentReasoning, Text: "thought", Signature: "signature"}
	request := Request{Messages: []Message{{Role: RoleAssistant, Content: []Content{signed}}}}
	projected, diagnostics := ProjectResponsesReasoning(request, OpenAIResponsesV1, true)
	if len(diagnostics) != 0 || !reflect.DeepEqual(request, projected) || !RequiredCapabilities(projected).Supports(CapabilityReasoningSignature) {
		t.Fatalf("signed thinking was dropped before capability checking: %+v, %+v", projected, diagnostics)
	}
}

func TestResponsesBlobCapabilities(t *testing.T) {
	blob := Content{Kind: ContentReasoning, ReasoningDetail: &ReasoningDetail{
		Type: ReasoningDetailEncrypted, Format: OptionalString{Present: true, Value: ReasoningFormatResponses},
		Data: OptionalString{Present: true, Value: "cipher"},
	}}
	for name, capabilities := range map[string]CapabilitySet{
		"request":  RequiredCapabilities(Request{Messages: []Message{{Content: []Content{blob}}}}),
		"response": RequiredResponseCapabilities(Response{Output: []OutputItem{{Content: []Content{blob}}}}),
		"event":    RequiredEventCapabilities(Event{Content: &blob}),
	} {
		if capabilities != Capabilities(CapabilityReasoning) {
			t.Fatalf("%s blob capabilities = %v", name, capabilities.Names())
		}
	}
}
