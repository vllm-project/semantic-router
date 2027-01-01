package extproc

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func watermarkingProjectionRouter(allowlisted ...string) *OpenAIRouter {
	return &OpenAIRouter{Config: &config.RouterConfig{
		BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
			"marked": {APIFormat: "chat_completions", Watermarking: true},
			"plain":  {APIFormat: "chat_completions"},
		}},
		RouterOptions: config.RouterOptions{AllowRequestExtensionFields: allowlisted},
	}}
}

func watermarkingProjectionRequest(source llmprotocol.WireFormat, value *bool) llmprotocol.Request {
	return llmprotocol.Request{
		Generation: 1, Model: "auto",
		Trusted: llmprotocol.TrustedMetadata{SourceFormat: source},
		Messages: []llmprotocol.Message{{
			Role:    llmprotocol.RoleUser,
			Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "hello"}},
		}},
		Watermarking: value,
	}
}

func watermarkingDropped(diagnostics llmprotocol.Diagnostics) bool {
	for _, diagnostic := range diagnostics {
		if diagnostic.Field == "watermarking" && diagnostic.Action == llmprotocol.DiagnosticDropped {
			return true
		}
	}
	return false
}

// Only a model that declares watermarking receives it. Every other model gets
// the request without it, and x-vsr-warnings says so.
func TestWatermarkingReachesOnlyModelsThatDeclareIt(t *testing.T) {
	value := false
	router := watermarkingProjectionRouter()
	ctx := &RequestContext{SourceFormat: llmprotocol.OpenAIChatV1}
	for _, target := range []llmprotocol.WireFormat{llmprotocol.OpenAIChatV1, llmprotocol.OpenAIResponsesV1, llmprotocol.AnthropicMessagesV1} {
		request := watermarkingProjectionRequest(llmprotocol.OpenAIChatV1, &value)

		kept, diagnostics, err := router.projectRequestForBackendWithDiagnostics(ctx, request, "marked", target)
		if err != nil {
			t.Fatal(err)
		}
		if kept.Watermarking == nil || *kept.Watermarking || watermarkingDropped(diagnostics) {
			t.Fatalf("%s: a declaring model must receive watermarking: %v %+v", target, kept.Watermarking, diagnostics)
		}

		dropped, diagnostics, err := router.projectRequestForBackendWithDiagnostics(ctx, request, "plain", target)
		if err != nil {
			t.Fatal(err)
		}
		if dropped.Watermarking != nil || !watermarkingDropped(diagnostics) {
			t.Fatalf("%s: a model that does not declare it must not receive it: %v %+v", target, dropped.Watermarking, diagnostics)
		}
	}
}

// A config that allowlisted watermarking before the Router modelled it keeps
// its behavior: the client's value reaches any model on same-format dispatch
// and is dropped, with a diagnostic, across formats.
func TestAllowlistedWatermarkingKeepsSameFormatForwarding(t *testing.T) {
	value := true
	router := watermarkingProjectionRouter("watermarking")
	ctx := &RequestContext{SourceFormat: llmprotocol.OpenAIChatV1}
	request := watermarkingProjectionRequest(llmprotocol.OpenAIChatV1, &value)

	same, diagnostics, err := router.projectRequestForBackendWithDiagnostics(ctx, request, "plain", llmprotocol.OpenAIChatV1)
	if err != nil {
		t.Fatal(err)
	}
	if same.Watermarking == nil || !*same.Watermarking || watermarkingDropped(diagnostics) {
		t.Fatalf("same-format dispatch must keep the allowlisted value: %v %+v", same.Watermarking, diagnostics)
	}

	cross, diagnostics, err := router.projectRequestForBackendWithDiagnostics(ctx, request, "plain", llmprotocol.AnthropicMessagesV1)
	if err != nil {
		t.Fatal(err)
	}
	if cross.Watermarking != nil || !watermarkingDropped(diagnostics) {
		t.Fatalf("cross-format dispatch must drop it with a diagnostic: %v %+v", cross.Watermarking, diagnostics)
	}
}

func TestRequestWithoutWatermarkingIsNotProjected(t *testing.T) {
	router := watermarkingProjectionRouter()
	ctx := &RequestContext{SourceFormat: llmprotocol.OpenAIChatV1}
	request := watermarkingProjectionRequest(llmprotocol.OpenAIChatV1, nil)
	projected, diagnostics, err := router.projectRequestForBackendWithDiagnostics(ctx, request, "plain", llmprotocol.OpenAIChatV1)
	if err != nil {
		t.Fatal(err)
	}
	if projected.Generation != request.Generation || watermarkingDropped(diagnostics) {
		t.Fatalf("a request without watermarking must pass unchanged: generation %d, %+v", projected.Generation, diagnostics)
	}
}
