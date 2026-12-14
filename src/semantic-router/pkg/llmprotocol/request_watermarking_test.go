package llmprotocol

import "testing"

func TestProjectUndeliverableWatermarkingDropsTheField(t *testing.T) {
	value := false
	request := Request{Generation: 1, Watermarking: &value, Trusted: TrustedMetadata{SourceFormat: OpenAIResponsesV1}}
	projected, diagnostics := ProjectUndeliverableWatermarking(request, OpenAIChatV1)
	if projected.Watermarking != nil {
		t.Fatalf("watermarking must be left out, got %v", *projected.Watermarking)
	}
	if projected.Generation != 2 {
		t.Fatalf("generation = %d, want 2 so the source bytes are not replayed", projected.Generation)
	}
	if request.Watermarking == nil {
		t.Fatal("the caller's request must not change")
	}
	if len(diagnostics) != 1 || diagnostics[0].Field != "watermarking" || diagnostics[0].Action != DiagnosticDropped ||
		diagnostics[0].Source != OpenAIResponsesV1 || diagnostics[0].Target != OpenAIChatV1 {
		t.Fatalf("diagnostics = %+v", diagnostics)
	}
}

func TestProjectUndeliverableWatermarkingKeepsARequestWithoutIt(t *testing.T) {
	request := Request{Generation: 1}
	projected, diagnostics := ProjectUndeliverableWatermarking(request, OpenAIChatV1)
	if projected.Generation != 1 || diagnostics != nil {
		t.Fatalf("a request without watermarking must pass unchanged: %+v %+v", projected, diagnostics)
	}
}
