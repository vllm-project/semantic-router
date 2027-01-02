package extproc

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	"github.com/google/uuid"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// harnessGateway is one gateway whose global protection identity names
// Claude Code's headers. vllm-sr/claude-code inherits it and vllm-sr/codex
// sets codexIdentity.
func harnessGateway(codexIdentity *config.EntrypointIdentityConfig) (*OpenAIRouter, *selection.Registry) {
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
	router, registry := harnessGateway(&config.EntrypointIdentityConfig{})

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
var gatewayHeaders = &config.EntrypointIdentityConfig{Headers: config.RouterLearningIdentityHeadersConfig{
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
// identity recognises, and the child routes in a routing session of its own.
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
	require.Equal(t, "gw-child", ctx.requestAgentID())
}

// gatewayAgentConfig is agentSessionConfig behind two entrypoints, with
// global protection and vllm-sr/codex's own identity.
func gatewayAgentConfig(protection, codexIdentity string) string {
	return strings.Replace(agentSessionConfig("{previous_turns: 2}", protection), "recipes:\n", `entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
  - model_names: [vllm-sr/codex]
    recipe: default
    protection:
      identity: `+codexIdentity+`
recipes:
`, 1)
}

// routeGatewayTurn routes messages to vllm-sr/codex with headers, as
// routeAgentTurn routes Claude Code's.
func routeGatewayTurn(t *testing.T, router *OpenAIRouter, headers map[string]string, messages []map[string]any) agentTurn {
	t.Helper()
	body := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/codex", "max_tokens": 64, "messages": messages})
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1, body)
	require.NoError(t, err)
	ctx := &RequestContext{
		TraceContext:    context.Background(),
		Headers:         headers,
		SemanticRequest: &request,
	}
	router.resolveIngressEntrypoint(body, ctx)
	decision, _, _, model, err := router.performDecisionEvaluation("vllm-sr/codex", extractSignalConversationHistory(&request), ctx)
	require.NoError(t, err)
	require.NoError(t, commitAgenticSessionDecision(ctx))
	return agentTurn{decision: decision, model: model, ctx: ctx}
}

// The tool-turn hold, the held candidate a ladder moves from, the failover
// note a new instruction restores and the routing memory all key on the
// session the entrypoint's identity names, which global identity misses.
func TestEntrypointProtectionIdentityKeysTheSessionsHoldsAndMemory(t *testing.T) {
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	router, decider := agentSessionRouter(t, gatewayAgentConfig(`
        enabled: true
        hold_decision_on_tool_turns: true
        session_policy: {enabled: true}
        identity: {headers: {session: x-claude-code-session-id}}`, "{headers: {session: x-gw-session}}"), "plan", "implement")
	gw := map[string]string{"x-gw-session": "gw"}
	plan := []map[string]any{agentUserText("Plan the cache migration.")}
	first := routeGatewayTurn(t, router, gw, plan)
	require.Equal(t, "strong", first.model)
	require.NotNil(t, first.ctx.routingMemory, "the session kept no routing memory")

	turn := routeGatewayTurn(t, router, gw, append(plan, agentToolCall("r1", "Read"), agentToolResult("r1", "package cache")))
	require.Equal(t, 1, decider.calls(), "the tool turn asked the decision model again")
	require.Equal(t, string(routerLearningActionHoldDecision), turn.protectionAction())

	held, holding := router.protectionHeldCandidate(turn.ctx)
	require.True(t, holding)
	require.Equal(t, "strong", held.Model)

	identity, ok := router.protectionIdentity(turn.ctx, router.requestProtection(turn.ctx))
	require.True(t, ok)
	owner := config.RoutingNamespaceKey(turn.ctx.Routing.RecipeName(), identity.memoryKey)
	router.rememberHeldFailover(&sessiontelemetry.SessionDecisionParams{SessionID: owner, DecisionTurn: 1}, config.ModelRef{Model: "strong"}, "fast")
	routeGatewayTurn(t, router, gw, slices.Concat(plan, []map[string]any{agentAssistantText("Planned."), agentUserText("Now implement it.")}))
	_, noted := readHeldFailover(heldFailoverKey(owner), time.Hour, time.Now())
	require.False(t, noted, "the new instruction left the session's failover note")
}

// Global identity.synthesize keys a sessionless request to an entrypoint that
// names its own identity headers: body and synthesize stay global.
func TestEntrypointProtectionIdentityKeepsGlobalSynthesize(t *testing.T) {
	for _, codexIdentity := range []string{"{}", "{headers: {session: x-gw-session}}"} {
		t.Run(codexIdentity, func(t *testing.T) {
			router, decider := agentSessionRouter(t, gatewayAgentConfig(
				"{enabled: true, hold_decision_on_tool_turns: true, identity: {synthesize: conversation_start}}", codexIdentity),
				"plan", "implement")
			plan := []map[string]any{agentUserText("Plan the cache migration.")}
			routeGatewayTurn(t, router, map[string]string{}, plan)
			turn := routeGatewayTurn(t, router, map[string]string{}, append(plan, agentToolCall("r1", "Read"), agentToolResult("r1", "package cache")))
			require.Equal(t, selectionMethodHoldDecision, turn.ctx.VSRSelectionMethod)
			require.Equal(t, 1, decider.calls(), "a held tool turn asks nothing")
			_, ok := router.protectionIdentity(turn.ctx, router.requestProtection(turn.ctx))
			require.True(t, ok, "the sessionless request kept no protection key")
		})
	}
}

// A stateless Responses thread is keyed by the session and thread headers
// its entrypoint's identity names, when the global identity names none.
func TestEntrypointProtectionIdentityKeysTheResponsesThread(t *testing.T) {
	cfg := routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession)
	cfg.Entrypoints = []config.EntrypointMapping{{
		ModelNames: []string{"vllm-sr/codex"}, Recipe: config.DefaultRecipeName, Default: true,
		Protection: &config.EntrypointProtection{Identity: &config.EntrypointIdentityConfig{
			Headers: config.RouterLearningIdentityHeadersConfig{Session: stringPtr("x-gw-session"), Agent: stringPtr("x-gw-agent")},
		}},
	}}
	router := &OpenAIRouter{Config: cfg}
	ctx := &RequestContext{
		Headers:             map[string]string{"x-gw-session": uuid.NewString(), "x-gw-agent": "review"},
		ResponseObjectState: &ResponseObjectState{},
	}
	router.resolveIngressEntrypoint([]byte(`{"model":"vllm-sr/codex"}`), ctx)
	now := time.Now()
	thread := router.openResponseThread(ctx)
	require.NotNil(t, thread, "the entrypoint's thread header keyed no thread")
	thread.dispatch("resp_a", "model-a", now.Add(-time.Minute))
	thread.served("model-a", now)

	ctx.Headers["x-gw-agent"] = "other"
	require.Empty(t, router.openResponseThread(ctx).last.Model)
	ctx.Headers["x-gw-agent"] = "review"
	model, _, known := router.openResponseThread(ctx).previous(now)
	require.True(t, known)
	require.Equal(t, "model-a", model)
}

// The root Codex thread, whose thread-id is its session-id, names no agent
// also when the entrypoint's identity spells Codex's header names in another
// case. The ids themselves are still compared exactly.
func TestEntrypointProtectionIdentityReadsTheCodexRootThreadInAnyCase(t *testing.T) {
	router, _ := harnessGateway(&config.EntrypointIdentityConfig{Headers: config.RouterLearningIdentityHeadersConfig{
		Session: stringPtr("Session-Id"), Agent: stringPtr("Thread-Id"),
	}})
	ctx := &RequestContext{Headers: map[string]string{"session-id": "s1", "thread-id": "s1"}}
	router.resolveIngressEntrypoint([]byte(`{"model":"vllm-sr/codex"}`), ctx)
	agentID, _ := protectionAgentID(ctx, router.requestProtection(ctx))
	require.Empty(t, agentID, "the root thread was read as a subagent")

	ctx.Headers["thread-id"] = "S1"
	agentID, _ = protectionAgentID(ctx, router.requestProtection(ctx))
	require.Equal(t, "S1", agentID)
}

// An instruction the decision model gives no reading keeps the step of the
// session the entrypoint's identity names, which global identity misses.
func TestEntrypointProtectionIdentityKeepsTheStepOfAnInstructionWithNoReading(t *testing.T) {
	source := strings.Replace(noReadingConfig("    no_reading: {action: hold, rules: [role]}\n"), conversationHold,
		"{enabled: true, hold_decision_on_tool_turns: true, identity: {headers: {session: x-claude-code-session-id}}}", 1)
	source = strings.Replace(source, "recipes:\n", `entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
  - model_names: [vllm-sr/codex]
    recipe: default
    protection:
      identity: {headers: {session: x-gw-session}}
recipes:
`, 1)
	router, _ := agentSessionRouter(t, source)
	router.Classifier.SetDecisionDecider(&readingScript{steps: []string{"plan", "timeout"}})
	gw := map[string]string{"x-gw-session": "gw"}
	history := []map[string]any{agentUserText("Plan the cache migration.")}
	require.Equal(t, "top", routeGatewayTurn(t, router, gw, history).model)
	history = append(history, agentAssistantText("Here is the plan."), agentUserText("Now write it."))
	requireNoReadingHold(t, routeGatewayTurn(t, router, gw, history), "plan", "top", "systemone_timeout")
}

// A Looper hop reads the agent the entrypoint of its client request names,
// so it routes in that agent's routing session.
func TestEntrypointProtectionIdentityNamesTheHopsAgent(t *testing.T) {
	router, _ := harnessGateway(gatewayHeaders)
	client := &RequestContext{Headers: map[string]string{}}
	router.resolveIngressEntrypoint([]byte(`{"model":"vllm-sr/codex"}`), client)
	session := router.newRoutingSession(withHopEntrypoint(routing.WithHop(t.Context(), routing.Hop{Decision: "all"}), client), nil)
	request := newRequestHeaders("POST", "/v1/chat/completions")
	request.RequestHeaders.Headers.Headers = append(request.RequestHeaders.Headers.Headers,
		&core.HeaderValue{Key: "x-gw-session", Value: "gw-run"}, &core.HeaderValue{Key: "x-gw-agent", Value: "gw-child"})
	require.NoError(t, router.processRequestHeaders(NewMockStream(nil), request, session.ctx))
	require.Equal(t, "gw-child", session.ctx.requestAgentID())
}
