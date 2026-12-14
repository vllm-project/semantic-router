package extproc

import (
	"context"
	"net/http"
	"strings"
	"testing"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

const (
	decisionPromptMarker = "decision-prompt-marker"
	primaryPromptMarker  = "primary-prompt-marker"
	clientPromptMarker   = "client-system-marker"
	contextBlockMarker   = "context-block-marker"
)

func boolPointer(value bool) *bool { return &value }

// modelPromptDecision is a decision whose system_prompt plugin applies
// decisionPromptMarker in mode, and whose ref for model-primary sets prompt.
func modelPromptDecision(ctx *RequestContext, mode string, prompt *config.SystemPromptPluginConfig) config.Decision {
	decision := decisionWithSystemPrompt(ctx.VSRSelectedDecisionName, decisionPromptMarker)
	decision.Plugins[0].Configuration = config.MustStructuredPayload(map[string]interface{}{
		"system_prompt": decisionPromptMarker,
		"mode":          mode,
	})
	decision.ModelRefs = append([]config.ModelRef(nil), ctx.VSREligibleModelRefs...)
	decision.ModelRefs[0].SystemPrompt = prompt
	ctx.VSREligibleModelRefs = append([]config.ModelRef(nil), decision.ModelRefs...)
	return decision
}

func withClientSystemMessage(request *llmprotocol.Request) {
	request.Instructions = []llmprotocol.InstructionBlock{{
		Role:    llmprotocol.RoleSystem,
		Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: clientPromptMarker}},
	}}
}

// dispatchPrimary prepares and finalizes the dispatch to model-primary, which
// captures the fallback snapshot.
func dispatchPrimary(t *testing.T, router *OpenAIRouter, ctx *RequestContext) {
	t.Helper()
	dispatch, err := router.prepareProviderDispatch(ctx.SemanticRequest, "model-primary", ctx.VSRSelectedDecisionName, false, ctx)
	require.NoError(t, err)
	response := &ext_proc.ProcessingResponse{Response: &ext_proc.ProcessingResponse_RequestBody{
		RequestBody: &ext_proc.BodyResponse{Response: &ext_proc.CommonResponse{}},
	}}
	_, err = router.finalizeProviderDispatchResponse(dispatch, response, ctx)
	require.NoError(t, err)
	require.NotNil(t, ctx.FallbackRequest)
}

func instructionText(request *llmprotocol.Request) string {
	var parts []string
	for _, instruction := range request.Instructions {
		for _, content := range instruction.Content {
			parts = append(parts, content.Text)
		}
	}
	return strings.Join(parts, "|")
}

func TestModelRefSystemPromptMergesOverTheDecisionPlugin(t *testing.T) {
	plugin := &config.SystemPromptPluginConfig{SystemPrompt: "decision", Mode: config.SystemPromptModeReplace}
	ref := &config.ModelRef{Model: "coder", SystemPrompt: &config.SystemPromptPluginConfig{SystemPrompt: "coder"}}

	merged := config.CandidateSystemPrompt(plugin, ref)
	require.Equal(t, "coder", merged.SystemPrompt)
	require.Equal(t, config.SystemPromptModeReplace, merged.Mode, "an unset field keeps the plugin's")
	require.True(t, merged.Applies())
	require.Equal(t, "decision", plugin.SystemPrompt, "the plugin is not changed")

	disabled := config.CandidateSystemPrompt(plugin, &config.ModelRef{SystemPrompt: &config.SystemPromptPluginConfig{Enabled: boolPointer(false)}})
	require.False(t, disabled.Applies())
	require.Same(t, plugin, config.CandidateSystemPrompt(plugin, &config.ModelRef{Model: "general"}))

	onlyRef := config.CandidateSystemPrompt(nil, ref)
	require.True(t, onlyRef.Applies())
	require.Equal(t, config.SystemPromptModeInsert, onlyRef.EffectiveMode())
}

func TestModelRefSystemPromptAppliesToTheDispatchedModel(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	for _, tc := range []struct {
		model, want, absent string
	}{
		{model: "model-primary", want: primaryPromptMarker, absent: decisionPromptMarker},
		{model: "model-fallback-1", want: decisionPromptMarker, absent: primaryPromptMarker},
	} {
		t.Run(tc.model, func(t *testing.T) {
			ctx := testFallbackRequestContext(tc.model, []string{"model-primary", "model-fallback-1"})
			decision := modelPromptDecision(ctx, config.SystemPromptModeInsert, &config.SystemPromptPluginConfig{SystemPrompt: primaryPromptMarker})
			ctx.VSRSelectedDecision = &decision

			_, err := router.prepareProviderDispatch(ctx.SemanticRequest, tc.model, ctx.VSRSelectedDecisionName, false, ctx)
			require.NoError(t, err)
			text := instructionText(ctx.SemanticRequest)
			require.Contains(t, text, tc.want)
			require.NotContains(t, text, tc.absent)
			wantSource := systemPromptSourcePlugin
			if tc.model == "model-primary" {
				wantSource = systemPromptSourceModelRef
			}
			require.Equal(t, wantSource, ctx.systemPromptApplied.source)
		})
	}
}

// A fallback from a model whose ref sets its own prompt sends the fallback
// model only its own prompt, in both modes, with the client's instructions
// as the fallback model's mode leaves them and the context plugin's blocks.
func TestFallbackSendsTheCandidatesOwnSystemPrompt(t *testing.T) {
	for _, tc := range []struct {
		name          string
		mode          string
		primary       *config.SystemPromptPluginConfig
		clientSystem  bool
		context       bool
		want          map[string]int
		wantNoSystem  bool
		wantSourceRef bool
	}{
		{
			name: "insert", mode: config.SystemPromptModeInsert,
			primary:      &config.SystemPromptPluginConfig{SystemPrompt: primaryPromptMarker},
			clientSystem: true,
			want:         map[string]int{decisionPromptMarker: 1, primaryPromptMarker: 0, clientPromptMarker: 1},
		},
		{
			name: "insert without a client system message", mode: config.SystemPromptModeInsert,
			primary: &config.SystemPromptPluginConfig{SystemPrompt: primaryPromptMarker},
			want:    map[string]int{decisionPromptMarker: 1, primaryPromptMarker: 0},
		},
		{
			name: "replace", mode: config.SystemPromptModeReplace,
			primary:      &config.SystemPromptPluginConfig{SystemPrompt: primaryPromptMarker},
			clientSystem: true,
			context:      true,
			want:         map[string]int{decisionPromptMarker: 1, primaryPromptMarker: 0, clientPromptMarker: 0, contextBlockMarker: 1},
		},
		{
			name: "insert with context", mode: config.SystemPromptModeInsert,
			primary:      &config.SystemPromptPluginConfig{SystemPrompt: primaryPromptMarker},
			clientSystem: true,
			context:      true,
			want:         map[string]int{decisionPromptMarker: 1, primaryPromptMarker: 0, clientPromptMarker: 1, contextBlockMarker: 1},
		},
		{
			name: "primary prompt disabled", mode: config.SystemPromptModeInsert,
			primary:      &config.SystemPromptPluginConfig{Enabled: boolPointer(false)},
			clientSystem: true,
			want:         map[string]int{decisionPromptMarker: 1, clientPromptMarker: 1},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
			ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
			ctx.UpstreamStatusCode = http.StatusServiceUnavailable
			decision := modelPromptDecision(ctx, tc.mode, tc.primary)
			ctx.VSRSelectedDecision = &decision
			if tc.clientSystem {
				withClientSystemMessage(ctx.SemanticRequest)
			}
			if tc.context {
				injectContextIntoSystemPrompt(ctx, ctx.SemanticRequest, config.ContextSourceMemory, contextBlockMarker)
			}
			dispatchPrimary(t, router, ctx)
			primaryText := instructionText(ctx.SemanticRequest)
			require.NotContains(t, primaryText, decisionPromptMarker)

			var sent string
			router.fallbackCaller = func(_ context.Context, model string, body []byte, _ map[string]string) ([]byte, int, error) {
				require.Equal(t, "model-fallback-1", model)
				sent = string(body)
				return []byte(`{"id":"chatcmpl-own-prompt","object":"chat.completion","model":"model-fallback-1",
					"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`), http.StatusOK, nil
			}
			resp := router.handleUpstreamTransportError([]byte("upstream 503"), ctx)
			require.NotNil(t, resp.GetImmediateResponse())
			for marker, count := range tc.want {
				require.Equal(t, count, strings.Count(sent, marker), "%s in %s", marker, sent)
			}
			require.NotNil(t, ctx.systemPromptApplied)
			require.Equal(t, systemPromptSourcePlugin, ctx.systemPromptApplied.source)
			require.True(t, ctx.VSRInjectedSystemPrompt)
		})
	}
}

// A fallback to a model whose ref turns the prompt off sends no Router prompt
// and drops the system instruction the primary's insert started.
func TestFallbackToAModelWithoutAPromptRemovesThePrimarysPrompt(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
	ctx.UpstreamStatusCode = http.StatusServiceUnavailable
	decision := modelPromptDecision(ctx, config.SystemPromptModeInsert, nil)
	decision.ModelRefs[1].SystemPrompt = &config.SystemPromptPluginConfig{Enabled: boolPointer(false)}
	ctx.VSREligibleModelRefs = append([]config.ModelRef(nil), decision.ModelRefs...)
	ctx.VSRSelectedDecision = &decision
	dispatchPrimary(t, router, ctx)
	require.Contains(t, instructionText(ctx.SemanticRequest), decisionPromptMarker)

	var sent string
	router.fallbackCaller = func(_ context.Context, _ string, body []byte, _ map[string]string) ([]byte, int, error) {
		sent = string(body)
		return []byte(`{"id":"chatcmpl-no-prompt","object":"chat.completion","model":"model-fallback-1",
			"choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`), http.StatusOK, nil
	}
	resp := router.handleUpstreamTransportError([]byte("upstream 503"), ctx)
	require.NotNil(t, resp.GetImmediateResponse())
	require.NotContains(t, sent, decisionPromptMarker)
	require.NotContains(t, sent, `"role":"system"`)
	require.Nil(t, ctx.systemPromptApplied)
	require.False(t, ctx.VSRInjectedSystemPrompt)
}

// A decision whose model refs set no prompt leaves the prepared fallback
// request as it is: the swap changes nothing.
func TestSwapCandidateSystemPromptLeavesDecisionsWithoutModelPromptsAlone(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
	decision := decisionWithSystemPrompt(ctx.VSRSelectedDecisionName, decisionPromptMarker)
	decision.ModelRefs = append([]config.ModelRef(nil), ctx.VSREligibleModelRefs...)
	ctx.VSRSelectedDecision = &decision
	_, err := router.prepareProviderDispatch(ctx.SemanticRequest, "model-primary", ctx.VSRSelectedDecisionName, false, ctx)
	require.NoError(t, err)

	request, err := cloneSemanticRequestForReplay(ctx.SemanticRequest)
	require.NoError(t, err)
	before := *request
	applied, err := router.swapCandidateSystemPrompt(ctx, request, ctx.systemPromptApplied, "model-fallback-1")
	require.NoError(t, err)
	require.Same(t, ctx.systemPromptApplied, applied)
	require.Equal(t, before.Generation, request.Generation)
	require.Equal(t, before.Instructions, request.Instructions)
}

func TestSwapRefusesToRestoreInstructionsAReplaceDropped(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
	decision := modelPromptDecision(ctx, config.SystemPromptModeInsert,
		&config.SystemPromptPluginConfig{SystemPrompt: primaryPromptMarker, Mode: config.SystemPromptModeReplace})
	ctx.VSRSelectedDecision = &decision
	withClientSystemMessage(ctx.SemanticRequest)
	_, err := router.prepareProviderDispatch(ctx.SemanticRequest, "model-primary", ctx.VSRSelectedDecisionName, false, ctx)
	require.NoError(t, err)

	_, err = router.swapCandidateSystemPrompt(ctx, ctx.SemanticRequest, ctx.systemPromptApplied, "model-fallback-1")
	require.ErrorContains(t, err, "keeps the client's instructions")
}

func TestSystemPromptTraceNamesAModelRefSource(t *testing.T) {
	ctx := &RequestContext{VSRInjectedSystemPrompt: true, Headers: map[string]string{headers.VSRDebug: "true"}}
	require.Equal(t, "?1", traceMembersOf(t, responseTrace(ctx))[headers.TraceSystemPrompt])
	ctx.systemPromptApplied = &appliedSystemPrompt{text: "p", mode: config.SystemPromptModeInsert, source: systemPromptSourceModelRef}
	require.Equal(t, "?1;source=model_ref", traceMembersOf(t, responseTrace(ctx))[headers.TraceSystemPrompt])
}

// Context-window estimates count each candidate's own prompt, with a count
// of its own.
func TestCandidatePromptDecisionNarrowsToTheModelsRef(t *testing.T) {
	ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
	decision := modelPromptDecision(ctx, config.SystemPromptModeInsert, &config.SystemPromptPluginConfig{SystemPrompt: primaryPromptMarker})

	primary := candidatePromptDecision(&decision, "model-primary")
	require.Len(t, primary.ModelRefs, 1)
	require.Equal(t, primaryPromptMarker, primary.GetSystemPromptConfig().SystemPrompt)
	require.Same(t, &decision, candidatePromptDecision(&decision, "model-fallback-1"))
	require.Equal(t, decisionPromptMarker, decision.GetSystemPromptConfig().SystemPrompt)
	require.NotEqual(t, promptShape(primary), promptShape(&decision))

	plain := decisionWithSystemPrompt("plain", decisionPromptMarker)
	plain.ModelRefs = []config.ModelRef{{Model: "a"}, {Model: "b"}}
	require.Same(t, &plain, candidatePromptDecision(&plain, "a"))
	require.Equal(t, "plain", promptShape(&plain))

	replacing := modelPromptDecision(ctx, config.SystemPromptModeInsert,
		&config.SystemPromptPluginConfig{Mode: config.SystemPromptModeReplace})
	require.True(t, promptMayReplace(&replacing))
	require.False(t, promptMayReplace(&decision))
}

// A ref's prompt applies only to its own candidate: by adapter for LoRA refs,
// and never to a model the decision's single ref does not name.
func TestCandidateSystemPromptMatchesTheCandidatesOwnRef(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	ctx := testFallbackRequestContext("model-primary", nil)
	decision := decisionWithSystemPrompt(ctx.VSRSelectedDecisionName, decisionPromptMarker)
	decision.ModelRefs = []config.ModelRef{
		{Model: "model-primary", LoRAName: "adapter-a", SystemPrompt: &config.SystemPromptPluginConfig{SystemPrompt: primaryPromptMarker}},
		{Model: "model-primary", LoRAName: "adapter-b"},
	}
	ctx.VSRSelectedDecision = &decision
	ctx.VSREligibleModelRefs = nil

	prompt, source := router.candidateSystemPrompt(ctx, "adapter-a")
	require.Equal(t, primaryPromptMarker, prompt.SystemPrompt)
	require.Equal(t, systemPromptSourceModelRef, source)
	prompt, source = router.candidateSystemPrompt(ctx, "adapter-b")
	require.Equal(t, decisionPromptMarker, prompt.SystemPrompt)
	require.Equal(t, systemPromptSourcePlugin, source)

	decision.ModelRefs = decision.ModelRefs[:1]
	prompt, source = router.candidateSystemPrompt(ctx, "model-fallback-1")
	require.Equal(t, decisionPromptMarker, prompt.SystemPrompt, "a single ref's prompt is not another model's")
	require.Equal(t, systemPromptSourcePlugin, source)
}

// A Looper call carries the prompt of the model it calls.
func TestLooperCallCarriesTheCalledModelsPrompt(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
	decision := modelPromptDecision(ctx, config.SystemPromptModeInsert, &config.SystemPromptPluginConfig{SystemPrompt: primaryPromptMarker})
	ctx.VSRSelectedDecision = &decision
	ctx.LooperRequest = true
	for model, want := range map[string]string{"model-primary": primaryPromptMarker, "model-fallback-1": decisionPromptMarker} {
		request := testNeutralRequest(model, "hello")
		require.NoError(t, router.modifyRequestBodyForLooper(request, model, decision.Name, false, ctx))
		require.Equal(t, want, instructionText(request), model)
	}
}

// A decision whose model refs set no system_prompt sends the bytes it sent
// before refs could set one: the primary and every fallback carry the
// decision's prompt, the client's instructions as the mode leaves them, and
// the context plugin's block. The bodies were recorded from the Router before
// this feature.
func TestDecisionWithoutModelPromptsSendsTheSameBodies(t *testing.T) {
	for mode, want := range map[string][]string{
		"insert": {
			`{"model":"model-primary","messages":[{"role":"system","content":[{"type":"text","text":"DECISION"},{"type":"text","text":"CTX\n\n"},{"type":"text","text":"CLIENT"}]},{"role":"user","content":"Explain quantum computing in one sentence"}]}`,
			`{"model":"model-fallback-1","messages":[{"role":"system","content":[{"type":"text","text":"DECISION"},{"type":"text","text":"CTX\n\n"},{"type":"text","text":"CLIENT"}]},{"role":"user","content":"Explain quantum computing in one sentence"}]}`,
			`{"model":"model-fallback-2","system":[{"text":"DECISION","type":"text"},{"text":"CTX\n\n","type":"text"},{"text":"CLIENT","type":"text"}],"messages":[{"role":"user","content":[{"text":"Explain quantum computing in one sentence","type":"text"}]}],"max_tokens":4096}`,
		},
		"replace": {
			`{"model":"model-primary","messages":[{"role":"system","content":[{"type":"text","text":"DECISION"},{"type":"text","text":"CTX\n\n"}]},{"role":"user","content":"Explain quantum computing in one sentence"}]}`,
			`{"model":"model-fallback-1","messages":[{"role":"system","content":[{"type":"text","text":"DECISION"},{"type":"text","text":"CTX\n\n"}]},{"role":"user","content":"Explain quantum computing in one sentence"}]}`,
			`{"model":"model-fallback-2","system":[{"text":"DECISION","type":"text"},{"text":"CTX\n\n","type":"text"}],"messages":[{"role":"user","content":[{"text":"Explain quantum computing in one sentence","type":"text"}]}],"max_tokens":4096}`,
		},
	} {
		t.Run(mode, func(t *testing.T) {
			router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
			ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1", "model-fallback-2"})
			ctx.UpstreamStatusCode = http.StatusServiceUnavailable
			decision := decisionWithSystemPrompt(ctx.VSRSelectedDecisionName, "DECISION")
			decision.Plugins[0].Configuration = config.MustStructuredPayload(map[string]interface{}{"system_prompt": "DECISION", "mode": mode})
			decision.ModelRefs = append([]config.ModelRef(nil), ctx.VSREligibleModelRefs...)
			ctx.VSRSelectedDecision = &decision
			ctx.SemanticRequest.Instructions = []llmprotocol.InstructionBlock{{
				Role: llmprotocol.RoleSystem, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "CLIENT"}},
			}}
			injectContextIntoSystemPrompt(ctx, ctx.SemanticRequest, config.ContextSourceMemory, "CTX")
			dispatch, err := router.prepareProviderDispatch(ctx.SemanticRequest, "model-primary", ctx.VSRSelectedDecisionName, false, ctx)
			require.NoError(t, err)
			response := &ext_proc.ProcessingResponse{Response: &ext_proc.ProcessingResponse_RequestBody{
				RequestBody: &ext_proc.BodyResponse{Response: &ext_proc.CommonResponse{}},
			}}
			finalized, err := router.finalizeProviderDispatchResponse(dispatch, response, ctx)
			require.NoError(t, err)
			sent := []string{string(finalized.GetRequestBody().GetResponse().GetBodyMutation().GetBody())}
			router.fallbackCaller = func(_ context.Context, _ string, body []byte, _ map[string]string) ([]byte, int, error) {
				sent = append(sent, string(body))
				return []byte(`{"error":"unavailable"}`), http.StatusServiceUnavailable, nil
			}
			router.handleUpstreamTransportError([]byte("upstream 503"), ctx)
			require.Equal(t, want, sent)
		})
	}
}
