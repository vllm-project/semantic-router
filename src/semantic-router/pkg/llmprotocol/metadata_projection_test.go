package llmprotocol

import "testing"

func TestProjectResponsesMetadataForMessages(t *testing.T) {
	metadata := map[string]string{"conversation": "c-1"}
	responses := Request{Metadata: metadata, Trusted: TrustedMetadata{SourceFormat: OpenAIResponsesV1}}

	projected, diagnostics := ProjectResponsesMetadataForMessages(responses, AnthropicMessagesV1)
	if projected.Metadata != nil {
		t.Fatalf("metadata = %v, want dropped", projected.Metadata)
	}
	if projected.Generation != responses.Generation+1 {
		t.Fatalf("generation = %d, want %d", projected.Generation, responses.Generation+1)
	}
	if len(diagnostics) != 1 || diagnostics[0].Field != "metadata" || diagnostics[0].Action != DiagnosticDropped ||
		diagnostics[0].Source != OpenAIResponsesV1 || diagnostics[0].Target != AnthropicMessagesV1 {
		t.Fatalf("diagnostics = %+v, want one dropped metadata diagnostic", diagnostics)
	}
	if responses.Metadata["conversation"] != "c-1" {
		t.Fatalf("source metadata mutated: %v", responses.Metadata)
	}

	for _, tc := range []struct {
		name    string
		request Request
		target  WireFormat
	}{
		{"chat source stays refused", Request{Metadata: metadata, Trusted: TrustedMetadata{SourceFormat: OpenAIChatV1}}, AnthropicMessagesV1},
		{"chat target keeps metadata", responses, OpenAIChatV1},
		{"responses target keeps metadata", responses, OpenAIResponsesV1},
		{"no metadata", Request{Trusted: TrustedMetadata{SourceFormat: OpenAIResponsesV1}}, AnthropicMessagesV1},
	} {
		projected, diagnostics := ProjectResponsesMetadataForMessages(tc.request, tc.target)
		if len(projected.Metadata) != len(tc.request.Metadata) || len(diagnostics) != 0 {
			t.Errorf("%s: metadata = %v, diagnostics = %+v, want unchanged", tc.name, projected.Metadata, diagnostics)
		}
	}
}
