package extproc

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// harnessGateway is one gateway whose global protection identity names
// Claude Code's headers. vllm-sr/claude-code inherits it and vllm-sr/codex
// sets codexIdentity.
func harnessGateway(codexIdentity *config.RouterLearningIdentityConfig) (*OpenAIRouter, *selection.Registry) {
	cfg := routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession)
	cfg.RouterLearning.Protection.Identity = config.RouterLearningIdentityConfig{
		Headers: config.RouterLearningIdentityHeadersConfig{
			Session: stringPtr("x-claude-code-session-id"),
			Agent:   stringPtr("x-claude-code-agent-id"),
		},
	}
	cfg.Entrypoints = []config.EntrypointMapping{
		{ModelNames: []string{"vllm-sr/claude-code"}, Recipe: config.DefaultRecipeName, Default: true},
		{
			ModelNames: []string{"vllm-sr/codex"}, Recipe: config.DefaultRecipeName,
			Protection: &config.EntrypointProtection{Identity: codexIdentity},
		},
	}
	registry := selection.NewRegistry()
	return &OpenAIRouter{Config: cfg, ModelSelector: registry}, registry
}

// selectAs runs one selection for a request to model with headers, where the
// decision's static selector proposes proposal.
func selectAs(t *testing.T, router *OpenAIRouter, registry *selection.Registry, model string, headers map[string]string, proposal string, tool bool) (string, *RequestContext) {
	t.Helper()
	ctx := &RequestContext{Headers: headers}
	router.resolveIngressEntrypoint([]byte(fmt.Sprintf(`{"model":%q}`, model)), ctx)
	ctx.VSRSelectedDecision = &config.Decision{Name: "choice"}
	ctx.VSRConversationFacts = classification.ConversationFacts{LastMessageToolResult: tool}
	registry.Register(selection.MethodStatic, selectionResultSelector{result: &selection.SelectionResult{
		SelectedModel: proposal, Score: 1, Confidence: 1, Method: selection.MethodStatic,
		AllScores: map[string]float64{proposal: 1},
	}})
	both := []config.ModelRef{{Model: "cheap"}, {Model: "frontier"}}
	selCtx := router.buildSelectionContext(both, "choice", "", "", nil, ctx)
	selected, _, err := router.selectModelFromCandidates(selCtx, nil, ctx)
	if err != nil || selected == nil {
		t.Fatalf("%s %v: selected=%+v err=%v", model, headers, selected, err)
	}
	if err := commitAgenticSessionDecision(ctx); err != nil {
		t.Fatal(err)
	}
	return selected.Model, ctx
}

// One gateway serves a Claude Code session and a Codex session at once. The
// global identity names Claude Code's headers; the Codex entrypoint's
// identity: {} reads the harness defaults, so each harness's main agent and
// subagent keep their own holds across interleaved turns.
func TestEntrypointProtectionIdentityHoldsBothHarnesses(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	router, registry := harnessGateway(&config.RouterLearningIdentityConfig{})

	ccMain := map[string]string{"x-claude-code-session-id": "cc"}
	ccSub := map[string]string{"x-claude-code-session-id": "cc", "x-claude-code-agent-id": "cc-sub"}
	cxMain := map[string]string{"session-id": "cx", "thread-id": "cx"}
	cxSub := map[string]string{"session-id": "cx", "thread-id": "cx-child"}
	turns := []struct {
		name, model string
		headers     map[string]string
		proposal    string
		tool        bool
		want        string
	}{
		{"claude code main", "vllm-sr/claude-code", ccMain, "frontier", false, "frontier"},
		{"codex main", "vllm-sr/codex", cxMain, "cheap", false, "cheap"},
		{"claude code subagent", "vllm-sr/claude-code", ccSub, "cheap", false, "cheap"},
		{"codex subagent", "vllm-sr/codex", cxSub, "frontier", false, "frontier"},
		{"codex main continues", "vllm-sr/codex", cxMain, "frontier", true, "cheap"},
		{"claude code subagent continues", "vllm-sr/claude-code", ccSub, "frontier", true, "cheap"},
		{"codex subagent continues", "vllm-sr/codex", cxSub, "cheap", true, "frontier"},
		{"claude code main continues", "vllm-sr/claude-code", ccMain, "cheap", true, "frontier"},
	}
	for _, turn := range turns {
		if got, _ := selectAs(t, router, registry, turn.model, turn.headers, turn.proposal, turn.tool); got != turn.want {
			t.Errorf("%s: got %q, want %q", turn.name, got, turn.want)
		}
	}
}

// gatewayHeaders is a Codex entrypoint that names headers neither global
// identity nor the supported harnesses send, so every reader that keeps the
// global identity misses them.
var gatewayHeaders = &config.RouterLearningIdentityConfig{Headers: config.RouterLearningIdentityHeadersConfig{
	Session: stringPtr("x-gw-session"),
	Agent:   stringPtr("x-gw-agent"),
}}

func gatewayRequest(router *OpenAIRouter, headers map[string]string) *RequestContext {
	ctx := &RequestContext{Headers: headers, RequestID: "gw", RequestModel: "cheap"}
	router.resolveIngressEntrypoint([]byte(`{"model":"vllm-sr/codex"}`), ctx)
	return ctx
}

// Replay, the run budget and provider-failure observation read the identity
// the request's entrypoint names.
func TestEntrypointProtectionIdentityKeysReplaySpendAndFailures(t *testing.T) {
	router, _ := harnessGateway(gatewayHeaders)
	router.Config.Budgets.Run = &config.RunBudget{Limit: 1}
	ctx := gatewayRequest(router, map[string]string{"x-gw-session": "gw-run", "x-gw-agent": "gw-child"})

	var record routerreplay.RoutingRecord
	require.True(t, router.populateReplayIdentity(&record, ctx))
	require.Equal(t, "gw-run", record.SessionID)
	require.NotNil(t, record.Agent)
	require.Equal(t, shortLearningIdentityHash("gw-child"), record.Agent.ID)

	limits := router.spendLimits(ctx)
	require.NotEmpty(t, limits)
	require.True(t, strings.HasSuffix(limits[0].Key, "\x00gw-run"), "run key %q", limits[0].Key)

	require.True(t, router.shouldObserveRouterLearningProviderFailure(ctx))
}

// A subagent held on its model inside a tool loop is refused a candidate set
// without that model, keyed by the identity its entrypoint names.
func TestEntrypointProtectionIdentityBindsTheToolLoopOwner(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	router, registry := harnessGateway(gatewayHeaders)
	sub := map[string]string{"x-gw-session": "gw-run", "x-gw-agent": "gw-child"}
	if got, _ := selectAs(t, router, registry, "vllm-sr/codex", sub, "frontier", false); got != "frontier" {
		t.Fatalf("subagent first call got %q", got)
	}
	if got, _ := selectAs(t, router, registry, "vllm-sr/codex", sub, "frontier", true); got != "frontier" {
		t.Fatalf("subagent tool call got %q", got)
	}

	ctx := gatewayRequest(router, sub)
	ctx.VSRSelectedDecision = &config.Decision{Name: "choice"}
	ctx.VSRConversationFacts = classification.ConversationFacts{LastMessageToolResult: true}
	selCtx := router.buildSelectionContext([]config.ModelRef{{Model: "cheap"}}, "choice", "", "", nil, ctx)
	require.Error(t, router.validateProtectedCandidateOwnership(selCtx, ctx))
}

// The agent signal reads the subagent the request's entrypoint names: a
// decision for subagents takes the Codex child that only its entrypoint's
// identity recognises.
func TestEntrypointProtectionIdentityNamesTheAgentSignalsSubagent(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(`
version: v0.5
providers:
  defaults:
    model: worker
  models:
    - name: worker
      provider_model_id: worker
      api_format: openai
      backend_refs: [{name: b, provider: openai, endpoint: "https://api.example.com/v1"}]
    - name: helper
      provider_model_id: helper
      api_format: openai
      backend_refs: [{name: h, provider: openai, endpoint: "https://api.example.com/v1"}]
entrypoints:
  - model_names: [vllm-sr/claude-code]
    recipe: default
    default: true
  - model_names: [vllm-sr/codex]
    recipe: default
    protection:
      identity:
        headers: {session: x-gw-session, agent: x-gw-agent}
recipes:
  - name: default
    signals:
      agent:
        - name: subagent
          role: subagent
    decisions:
      - name: subagents
        priority: 200
        rules: {type: agent, name: subagent}
        modelRefs: [{model: helper}]
      - name: everything
        priority: 100
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: worker}]
global:
  router:
    learning:
      protection:
        identity:
          headers: {session: x-claude-code-session-id, agent: x-claude-code-agent-id}
`))
	require.NoError(t, err)
	router, err := buildOpenAIRouterFromConfig(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { _ = router.Close() })
	router.CredentialResolver = newTestCredentialResolver(cfg)

	ctx := &RequestContext{Headers: map[string]string{"x-gw-session": "gw-run", "x-gw-agent": "gw-child"}}
	reply := sendRequest(t, router, "/v1/chat/completions",
		`{"model":"vllm-sr/codex","messages":[{"role":"user","content":"look around"}]}`, ctx)
	require.Nil(t, reply.GetImmediateResponse(), "refused: %s", reply.GetImmediateResponse().GetBody())
	require.Equal(t, "subagents", ctx.VSRSelectedDecisionName)
}
