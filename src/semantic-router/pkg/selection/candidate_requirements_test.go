package selection

import (
	"encoding/json"
	"errors"
	"reflect"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestCandidateRequirementsBudgetAndMetadata(t *testing.T) {
	requirements := &config.CandidateRequirements{Capabilities: config.CandidateCapabilitiesDeclared, Context: config.CandidateContextKnownLimits}
	base := config.ModelParams{Capabilities: []string{"chat"}, ContextWindowSize: 100, MaxOutputTokens: 100}
	request := &llmprotocol.Request{Messages: []llmprotocol.Message{{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "1234"}}}}, Sampling: llmprotocol.Sampling{MaxOutputTokens: llmprotocol.Int64(95)}}
	demand := DemandForRequest(request)
	if demand.InputTokens != 5 {
		t.Fatalf("input=%d", demand.InputTokens)
	}
	if err := ValidateCandidateRequirements(requirements, "m", base, demand); err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		name   string
		params config.ModelParams
		demand CandidateDemand
	}{
		{"capacity is not default", base, func() CandidateDemand { d := demand; d.MaxOutputTokens = nil; return d }()},
		{"over full budget", base, func() CandidateDemand { d := demand; d.MaxOutputTokens = llmprotocol.Int64(96); return d }()},
		{"over output limit", func() config.ModelParams { p := base; p.MaxOutputTokens = 90; return p }(), demand},
		{"missing capabilities", func() config.ModelParams { p := base; p.Capabilities = nil; return p }(), demand},
		{"missing output metadata", func() config.ModelParams { p := base; p.MaxOutputTokens = 0; return p }(), demand},
		{"unknown request", base, CandidateDemand{}},
	} {
		t.Run(test.name, func(t *testing.T) {
			if err := ValidateCandidateRequirements(requirements, "m", test.params, test.demand); !errors.Is(err, ErrNoEligibleCandidates) {
				t.Fatalf("got %v", err)
			}
		})
	}
	if err := ValidateCandidateRequirements(nil, "legacy", config.ModelParams{}, CandidateDemand{}); err != nil {
		t.Fatal(err)
	}
	if err := ValidateCandidateRequirements(&config.CandidateRequirements{Context: config.CandidateContextKnownLimits}, "context only", config.ModelParams{ContextWindowSize: 100, MaxOutputTokens: 100}, demand); err != nil {
		t.Fatal(err)
	}
}

func TestEffectiveCandidateDemandStripsToolsWithoutMutatingIngress(t *testing.T) {
	tools, _ := config.NewStructuredPayload(map[string]any{"enabled": true, "policy": map[string]any{"mode": "none", "strip_tool_history": true}})
	params, _ := config.NewStructuredPayload(map[string]any{"default_max_tokens": 32})
	decision := &config.Decision{Plugins: []config.DecisionPlugin{{Type: "tools", Configuration: tools}, {Type: "request_params", Configuration: params}}}
	request := &llmprotocol.Request{Messages: []llmprotocol.Message{
		{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: "c", Name: "lookup", Arguments: `{}`}}, {Kind: llmprotocol.ContentText, Text: "retained"}}},
		{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: "c", Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "result"}}}}}},
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "next"}}},
	}, Tools: []llmprotocol.Tool{{Name: "lookup", InputSchema: []byte(`{}`)}}}
	before, _ := json.Marshal(request)
	raw := DemandForRequest(request)
	if !raw.ModelCapabilities.Supports(llmprotocol.CapabilityTools) {
		t.Fatal("missing tool demand")
	}
	effective, err := EffectiveCandidateDemand(request, decision)
	if err != nil {
		t.Fatal(err)
	}
	after, _ := json.Marshal(request)
	if string(before) != string(after) {
		t.Fatal("selection changed ingress")
	}
	if effective.ModelCapabilities.Supports(llmprotocol.CapabilityTools) || effective.InputTokens >= raw.InputTokens || effective.MaxOutputTokens == nil || *effective.MaxOutputTokens != 32 {
		t.Fatalf("demand=%+v", effective)
	}
	if err := ValidateCandidateRequirements(&config.CandidateRequirements{Capabilities: config.CandidateCapabilitiesDeclared}, "text", config.ModelParams{Capabilities: []string{"chat"}}, effective); err != nil {
		t.Fatal(err)
	}
}

// A view shares with the request what its decision leaves as it is. So it has to
// say the same as the copy, and the request has to stay as it was.
func TestCandidateViewSaysWhatTheCopySaysAndOnlyReads(t *testing.T) {
	text := func(text string) []llmprotocol.Content {
		return []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}}
	}
	request := &llmprotocol.Request{
		Instructions: []llmprotocol.InstructionBlock{{Role: llmprotocol.RoleDeveloper, Content: text("first")}, {Role: llmprotocol.RoleSystem, Content: text("second"), Position: 1}},
		Messages: []llmprotocol.Message{
			{Role: llmprotocol.RoleUser, Content: text("read")},
			{Role: llmprotocol.RoleAssistant, Content: append(text("I read"), llmprotocol.Content{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: "c", Name: "lookup", Arguments: `{}`}})},
			{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: "c", Content: text("result")}}}},
			{Role: llmprotocol.RoleSystem, Content: text("inside"), ReasoningEffort: "low"},
		},
		Tools: []llmprotocol.Tool{{Name: "lookup", InputSchema: []byte(`{}`)}}, Sampling: llmprotocol.Sampling{MaxOutputTokens: llmprotocol.Int64(64)},
	}
	before, _ := json.Marshal(request)
	for name, plugin := range map[string]struct {
		kind     string
		settings map[string]any
	}{
		"nothing":        {"request_params", map[string]any{}},
		"prompt first":   {"system_prompt", map[string]any{"enabled": true, "mode": "insert", "system_prompt": "ours"}},
		"prompt instead": {"system_prompt", map[string]any{"enabled": true, "mode": "replace", "system_prompt": "ours"}},
		"no tools":       {"tools", map[string]any{"enabled": true, "policy": map[string]any{"mode": "none"}}},
		"no tool calls":  {"tools", map[string]any{"enabled": true, "policy": map[string]any{"mode": "none", "strip_tool_history": true}}},
		"parameters":     {"request_params", map[string]any{"max_tokens_limit": 32, "blocked_params": []string{"temperature"}}},
	} {
		payload, err := config.NewStructuredPayload(plugin.settings)
		if err != nil {
			t.Fatal(err)
		}
		decision := &config.Decision{Plugins: []config.DecisionPlugin{{Type: plugin.kind, Configuration: payload}}}
		copied, copyErr := EffectiveCandidateRequest(request, decision)
		view, viewErr := CandidateView(request, decision)
		if copyErr != nil || viewErr != nil || !reflect.DeepEqual(copied, view) {
			t.Fatalf("%s: view %+v, %v; copy %+v, %v", name, view, viewErr, copied, copyErr)
		}
		if after, _ := json.Marshal(request); string(before) != string(after) {
			t.Fatalf("%s: the request changed to %s", name, after)
		}
	}
}

func TestEffectiveCandidateDemandForRefUsesModelRefRequestParamsOverrides(t *testing.T) {
	params, _ := config.NewStructuredPayload(map[string]any{"default_max_tokens": 2048})
	decision := &config.Decision{
		Plugins: []config.DecisionPlugin{{Type: "request_params", Configuration: params}},
	}
	smallLimit := 256
	smallRef := &config.ModelRef{
		Model: "small",
		RequestParams: &config.RequestParamsPluginConfig{
			DefaultMaxTokens: config.FixedOutputTokenDefault(128),
			MaxTokensLimit:   &smallLimit,
			BlockedParams:    []string{"min_p"},
		},
	}
	wideRef := &config.ModelRef{Model: "wide"}

	minP := 0.1
	request := &llmprotocol.Request{
		Messages: []llmprotocol.Message{{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "hello"}}}},
		Sampling: llmprotocol.Sampling{MinP: &minP},
	}

	smallDemand, err := EffectiveCandidateDemandForRef(request, decision, smallRef)
	if err != nil {
		t.Fatal(err)
	}
	if smallDemand.MaxOutputTokens == nil || *smallDemand.MaxOutputTokens != 128 {
		t.Fatalf("expected small demand max_output_tokens=128, got %+v", smallDemand.MaxOutputTokens)
	}
	smallReq, err := EffectiveCandidateRequestForRef(request, decision, smallRef)
	if err != nil {
		t.Fatal(err)
	}
	if smallReq.Sampling.MinP != nil {
		t.Fatalf("expected small candidate request to strip min_p, got %+v", smallReq.Sampling.MinP)
	}

	wideDemand, err := EffectiveCandidateDemandForRef(request, decision, wideRef)
	if err != nil {
		t.Fatal(err)
	}
	if wideDemand.MaxOutputTokens == nil || *wideDemand.MaxOutputTokens != 2048 {
		t.Fatalf("expected wide demand max_output_tokens=2048, got %+v", wideDemand.MaxOutputTokens)
	}
	wideReq, err := EffectiveCandidateRequestForRef(request, decision, wideRef)
	if err != nil {
		t.Fatal(err)
	}
	if wideReq.Sampling.MinP == nil || *wideReq.Sampling.MinP != 0.1 {
		t.Fatalf("expected wide candidate request to retain min_p=0.1, got %+v", wideReq.Sampling.MinP)
	}
}

func TestCandidateMetadataRequiresUnambiguousConfiguredIdentity(t *testing.T) {
	inventory := map[string]config.ModelParams{
		"a": {ContextWindowSize: 100, ExternalModelIDs: map[string]string{"provider": "shared"}},
		"b": {ContextWindowSize: 200, ExternalModelIDs: map[string]string{"provider": "shared"}},
	}
	if _, ok := CandidateModelParams(inventory, nil, "shared"); ok {
		t.Fatal("ambiguous external identity admitted")
	}
	refs := []config.ModelRef{{Model: "a", LoRAName: "adapter"}}
	if params, ok := CandidateModelParams(inventory, refs, "adapter"); !ok || params.ContextWindowSize != 100 {
		t.Fatal("explicit adapter metadata not resolved")
	}
	if _, ok := CandidateModelParams(inventory, nil, "adapter"); ok {
		t.Fatal("undeclared adapter admitted")
	}
	delete(inventory, "b")
	if params, ok := CandidateModelParams(inventory, nil, "shared"); !ok || params.ContextWindowSize != 100 {
		t.Fatal("unique exact external ID unresolved")
	}
}

func TestDisabledReasoningDoesNotRequireModelReasoning(t *testing.T) {
	requirements := &config.CandidateRequirements{Capabilities: config.CandidateCapabilitiesDeclared}
	textModel := config.ModelParams{Capabilities: []string{"chat"}}
	for _, test := range []struct {
		name     string
		effort   string
		mode     llmprotocol.ReasoningMode
		requires bool
	}{
		{"none", "none", "", false}, {"disabled", "", llmprotocol.ReasoningModeDisabled, false}, {"high", "high", "", true}, {"enabled", "", llmprotocol.ReasoningModeEnabled, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			request := &llmprotocol.Request{Messages: []llmprotocol.Message{{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "hello"}}}}, ReasoningEffort: test.effort, ReasoningMode: test.mode}
			demand := DemandForRequest(request)
			if demand.ModelCapabilities.Supports(llmprotocol.CapabilityReasoning) != test.requires {
				t.Fatalf("model demand=%v", demand.ModelCapabilities.Names())
			}
			if test.effort != "" && !demand.Capabilities.Supports(llmprotocol.CapabilityReasoningEffort) {
				t.Fatal("transport effort support was dropped")
			}
			if (ValidateCandidateRequirements(requirements, "text", textModel, demand) != nil) != test.requires {
				t.Fatal("reasoning model admission disagrees")
			}
		})
	}
}

// TestCandidateCapabilityEligibilityMatrix locks the multimodal eligibility
// guarantee behind #3116. Under the "declared" policy, a model that has declared
// its capabilities but lacks a required task modality (image input) is excluded,
// a model that declares the modality is admitted, and a model with no declared
// metadata is excluded. The permissive default (no capability requirement) admits
// every model, so the gate stays opt-in and migration-safe. The existing table in
// TestCandidateRequirementsBudgetAndMetadata only covers undeclared metadata
// (nil capabilities); this isolates the declared-but-unsupported case, which is
// the distinction that makes capability matching a hard gate rather than a hint.
func TestCandidateCapabilityEligibilityMatrix(t *testing.T) {
	declared := &config.CandidateRequirements{Capabilities: config.CandidateCapabilitiesDeclared}
	imageRequest := &llmprotocol.Request{Messages: []llmprotocol.Message{{
		Role: llmprotocol.RoleUser,
		Content: []llmprotocol.Content{
			{Kind: llmprotocol.ContentText, Text: "describe"},
			{Kind: llmprotocol.ContentImage, URL: "https://example.invalid/image.png"},
		},
	}}}
	demand := DemandForRequest(imageRequest)
	if !demand.Known {
		t.Fatal("request facts should be known")
	}
	if !demand.ModelCapabilities.Supports(llmprotocol.CapabilityImageInput) {
		t.Fatalf("image request must require image_input, got %v", demand.ModelCapabilities.Names())
	}
	for _, test := range []struct {
		name    string
		caps    []string
		wantErr bool
	}{
		{"declares image modality is admitted", []string{"chat", "image_input"}, false},
		{"declared but lacks image modality is excluded", []string{"chat"}, true},
		{"undeclared metadata is excluded", nil, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			err := ValidateCandidateRequirements(declared, "m", config.ModelParams{Capabilities: test.caps}, demand)
			if test.wantErr {
				if !errors.Is(err, ErrNoEligibleCandidates) {
					t.Fatalf("want ErrNoEligibleCandidates, got %v", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("want admission, got %v", err)
			}
		})
	}
	// Permissive default: with no capability requirement, even a text-only model
	// serves the image request, so the gate stays opt-in.
	if err := ValidateCandidateRequirements(&config.CandidateRequirements{}, "m", config.ModelParams{Capabilities: []string{"chat"}}, demand); err != nil {
		t.Fatalf("permissive default must admit every model, got %v", err)
	}
}
