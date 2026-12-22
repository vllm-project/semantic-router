package extproc

import (
	"strings"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

const releaseTestHeader = "x-vsr-protection-release"

type releaseRequest struct {
	agent    string
	proposal string
	release  bool
	// releaseValue is the release header's value; "1" when empty.
	releaseValue       string
	toolLoop           bool
	previousResponseID string
	decision           *config.Decision
}

type releaseHarness struct {
	t        *testing.T
	router   *OpenAIRouter
	registry *selection.Registry
}

func newReleaseHarness(t *testing.T, cfg *config.RouterConfig) *releaseHarness {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	registry := selection.NewRegistry()
	return &releaseHarness{t: t, router: &OpenAIRouter{Config: cfg, ModelSelector: registry}, registry: registry}
}

func (h *releaseHarness) send(req releaseRequest) (string, *RequestContext) {
	h.t.Helper()
	model, ctx, err := h.stage(req)
	if err != nil || model == "" {
		h.t.Fatalf("selection failed for %+v: model=%q err=%v", req, model, err)
	}
	if err := commitAgenticSessionDecision(ctx); err != nil {
		h.t.Fatal(err)
	}
	return model, ctx
}

func (h *releaseHarness) stage(req releaseRequest) (string, *RequestContext, error) {
	h.t.Helper()
	ctx := routerLearningRequestContext("run-1", "conv-1")
	if req.agent != "" {
		ctx.Headers["x-claude-code-agent-id"] = req.agent
	}
	if req.release {
		value := req.releaseValue
		if value == "" {
			value = "1"
		}
		ctx.Headers[releaseTestHeader] = value
	}
	ctx.PreviousResponseID = req.previousResponseID
	ctx.VSRSelectedDecision = req.decision
	if ctx.VSRSelectedDecision == nil {
		ctx.VSRSelectedDecision = &config.Decision{Name: "choice"}
	}
	ctx.VSRConversationFacts = classification.ConversationFacts{LastMessageToolResult: req.toolLoop}
	h.registry.Register(selection.MethodStatic, selectionResultSelector{result: &selection.SelectionResult{
		SelectedModel: req.proposal, Score: 1, Confidence: 1, Method: selection.MethodStatic,
		AllScores: map[string]float64{req.proposal: 1},
	}})
	both := []config.ModelRef{{Model: "cheap"}, {Model: "frontier"}}
	selCtx := h.router.buildSelectionContext(both, ctx.VSRSelectedDecision.Name, "", "", nil, ctx)
	selected, _, err := h.router.selectModelFromCandidates(selCtx, nil, ctx)
	if selected == nil {
		return "", ctx, err
	}
	return selected.Model, ctx, err
}

func releaseBlock(t *testing.T, ctx *RequestContext) map[string]interface{} {
	t.Helper()
	block, _ := ctx.VSRLearningPolicy.ToMap()["release"].(map[string]interface{})
	return block
}

func releaseWarnings(ctx *RequestContext) []string {
	var reasons []string
	for _, diagnostic := range ctx.protectionReleaseWarnings {
		if diagnostic.Field == releaseTestHeader {
			reasons = append(reasons, diagnostic.Reason)
		}
	}
	return reasons
}

func TestProtectionReleaseSwitchesAndHoldsNewModel(t *testing.T) {
	h := newReleaseHarness(t, routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession))
	if model, _ := h.send(releaseRequest{proposal: "frontier"}); model != "frontier" {
		t.Fatalf("first request got %q", model)
	}
	if model, _ := h.send(releaseRequest{proposal: "cheap"}); model != "frontier" {
		t.Fatalf("hold broken without release: %q", model)
	}
	model, ctx := h.send(releaseRequest{proposal: "cheap", release: true})
	if model != "cheap" {
		t.Fatalf("release did not reselect: %q", model)
	}
	if ctx.VSRLearningPolicy.Action != routerLearningActionReleaseSwitch || ctx.VSRLearningPolicy.Reason != "explicit_release" {
		t.Fatalf("policy = %s/%s", ctx.VSRLearningPolicy.Action, ctx.VSRLearningPolicy.Reason)
	}
	block := releaseBlock(t, ctx)
	if block["honored"] != true || block["previous_model"] != "frontier" || block["selected_model"] != "cheap" {
		t.Fatalf("release block = %#v", block)
	}
	if replay := ctx.VSRLearningPolicy.toReplayProtection(); replay.Release == nil || !replay.Release.Honored || replay.Release.PreviousModel != "frontier" {
		t.Fatalf("replay release = %#v", replay.Release)
	}
	if warnings := releaseWarnings(ctx); len(warnings) != 0 {
		t.Fatalf("honored release warned: %v", warnings)
	}
	if model, _ := h.send(releaseRequest{proposal: "frontier"}); model != "cheap" {
		t.Fatalf("new model not held after release: %q", model)
	}
}

func TestProtectionReleaseScopedToAgent(t *testing.T) {
	cfg := routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession)
	cfg.RouterLearning.Protection.Identity.Headers.Agent = stringPtr("x-claude-code-agent-id")
	h := newReleaseHarness(t, cfg)
	h.send(releaseRequest{proposal: "frontier"})
	h.send(releaseRequest{agent: "agent-a", proposal: "frontier"})
	h.send(releaseRequest{agent: "agent-a", proposal: "frontier"})
	if model, _ := h.send(releaseRequest{agent: "agent-a", proposal: "cheap", release: true}); model != "cheap" {
		t.Fatalf("agent release did not reselect: %q", model)
	}
	if model, _ := h.send(releaseRequest{agent: "agent-a", proposal: "frontier"}); model != "cheap" {
		t.Fatalf("released agent did not hold its new model: %q", model)
	}
	if model, _ := h.send(releaseRequest{proposal: "cheap"}); model != "frontier" {
		t.Fatalf("main agent lost its hold after a subagent release: %q", model)
	}
}

func TestProtectionReleaseOfHeldModelIsNotASwitch(t *testing.T) {
	h := newReleaseHarness(t, routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession))
	h.send(releaseRequest{proposal: "frontier"})
	model, ctx := h.send(releaseRequest{proposal: "frontier", release: true})
	if model != "frontier" {
		t.Fatalf("release re-selected %q", model)
	}
	if ctx.VSRLearningPolicy.Action != routerLearningActionHoldCurrent || ctx.VSRLearningPolicy.Reason != "release_kept_current" {
		t.Fatalf("policy = %s/%s", ctx.VSRLearningPolicy.Action, ctx.VSRLearningPolicy.Reason)
	}
	if block := releaseBlock(t, ctx); block["honored"] != true || block["selected_model"] != "frontier" {
		t.Fatalf("release block = %#v", block)
	}
	if model, _ := h.send(releaseRequest{proposal: "cheap", release: true}); model != "frontier" {
		t.Fatalf("same-model release did not consume the interval: %q", model)
	}
}

func TestProtectionReleaseRejectedInToolLoop(t *testing.T) {
	h := newReleaseHarness(t, routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession))
	h.send(releaseRequest{proposal: "frontier"})
	model, ctx := h.send(releaseRequest{proposal: "cheap", release: true, toolLoop: true})
	if model != "frontier" {
		t.Fatalf("release honored inside a tool loop: %q", model)
	}
	if warnings := releaseWarnings(ctx); len(warnings) != 1 || warnings[0] != "release_not_at_turn_boundary" {
		t.Fatalf("warnings = %v", warnings)
	}
	if block := releaseBlock(t, ctx); block["honored"] != false || block["reason"] != "release_not_at_turn_boundary" {
		t.Fatalf("release block = %#v", block)
	}
	if model, _ := h.send(releaseRequest{proposal: "cheap", release: true}); model != "cheap" {
		t.Fatalf("rejected release consumed the interval: %q", model)
	}
}

func TestProtectionReleaseIntervalCountsUserTurns(t *testing.T) {
	for _, tc := range []struct {
		name    string
		between int
	}{
		{name: "default_two", between: 2},
		{name: "one", between: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession)
			if tc.between != 2 {
				cfg.RouterLearning.Protection.Release.MinUserTurnsBetween = &tc.between
			}
			h := newReleaseHarness(t, cfg)
			h.send(releaseRequest{proposal: "frontier"})
			if model, _ := h.send(releaseRequest{proposal: "cheap", release: true}); model != "cheap" {
				t.Fatalf("first release not honored: %q", model)
			}
			h.send(releaseRequest{proposal: "frontier", toolLoop: true})
			for turn := 1; turn <= tc.between; turn++ {
				model, ctx := h.send(releaseRequest{proposal: "frontier", release: true})
				if model != "cheap" {
					t.Fatalf("release honored %d user turn(s) later: %q", turn, model)
				}
				if warnings := releaseWarnings(ctx); len(warnings) != 1 || warnings[0] != "release_interval" {
					t.Fatalf("warnings = %v", warnings)
				}
			}
			if model, _ := h.send(releaseRequest{proposal: "frontier", release: true}); model != "frontier" {
				t.Fatalf("release not honored after %d user turns between: %q", tc.between, model)
			}
		})
	}
}

func TestProtectionReleaseDisabled(t *testing.T) {
	cfg := routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession)
	cfg.RouterLearning.Protection.Release.Enabled = extprocBoolPtr(false)
	h := newReleaseHarness(t, cfg)
	h.send(releaseRequest{proposal: "frontier"})
	model, ctx := h.send(releaseRequest{proposal: "cheap", release: true})
	if model != "frontier" {
		t.Fatalf("disabled release switched: %q", model)
	}
	if warnings := releaseWarnings(ctx); len(warnings) != 1 || warnings[0] != "release_disabled" {
		t.Fatalf("warnings = %v", warnings)
	}
}

func TestProtectionReleaseIgnoredWithoutHold(t *testing.T) {
	h := newReleaseHarness(t, routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession))
	model, ctx := h.send(releaseRequest{proposal: "frontier", release: true})
	if model != "frontier" || len(releaseWarnings(ctx)) != 0 || releaseBlock(t, ctx) != nil {
		t.Fatalf("new session release: model=%q warnings=%v block=%#v", model, releaseWarnings(ctx), releaseBlock(t, ctx))
	}
}

func TestProtectionReleaseReportedWhenProtectionSkipped(t *testing.T) {
	h := newReleaseHarness(t, routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession))
	h.send(releaseRequest{proposal: "frontier"})
	bypass := &config.Decision{Name: "choice", Adaptations: config.DecisionAdaptationsConfig{Mode: config.DecisionAdaptationModeBypass}}
	_, ctx := h.send(releaseRequest{proposal: "cheap", release: true, decision: bypass})
	if warnings := releaseWarnings(ctx); len(warnings) != 1 || warnings[0] != "protection_bypassed" {
		t.Fatalf("bypass warnings = %v", warnings)
	}
	if block := releaseBlock(t, ctx); block["honored"] != false || block["reason"] != "protection_bypassed" {
		t.Fatalf("bypass release block = %#v", block)
	}

	cfg := routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession)
	cfg.RouterLearning.Protection.Enabled = extprocBoolPtr(false)
	h = newReleaseHarness(t, cfg)
	_, ctx = h.send(releaseRequest{proposal: "cheap", release: true})
	if warnings := releaseWarnings(ctx); len(warnings) != 1 || warnings[0] != "protection_disabled" {
		t.Fatalf("protection-off warnings = %v", warnings)
	}

	cfg = routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession)
	cfg.RouterLearning.Protection.Enabled = extprocBoolPtr(false)
	cfg.RouterLearning.Protection.Release.Enabled = extprocBoolPtr(false)
	h = newReleaseHarness(t, cfg)
	_, ctx = h.send(releaseRequest{proposal: "cheap", release: true})
	if warnings := releaseWarnings(ctx); len(warnings) != 1 || warnings[0] != "release_disabled" {
		t.Fatalf("release-off warnings = %v", warnings)
	}
}

func TestProtectionReleaseBypassesSwitchGateSoftRules(t *testing.T) {
	newConfig := func() *config.RouterConfig {
		cfg := routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeConversation)
		cfg.RouterLearning.Protection.Tuning = config.RouterLearningProtectionTuning{
			MinTurnsBeforeSwitch: extprocIntPtr(0),
			SwitchMargin:         extprocFloat64Ptr(0),
			StabilityWeight:      extprocFloat64Ptr(0),
			ProgressGate:         &config.ProgressGateTuning{Enabled: extprocBoolPtr(true), Mode: "enforce"},
		}
		return cfg
	}
	h := newReleaseHarness(t, newConfig())
	h.send(releaseRequest{proposal: "frontier"})
	model, ctx := h.send(releaseRequest{proposal: "cheap"})
	gate := ctx.VSRLearningPolicy.Details.Protection.trace.SwitchGate
	if model != "frontier" || gate == nil || gate.Reason != selection.GateReasonColdStart {
		t.Fatalf("expected cold-start suppression without release: model=%q gate=%#v", model, gate)
	}

	model, ctx = h.send(releaseRequest{proposal: "cheap", release: true})
	gate = ctx.VSRLearningPolicy.Details.Protection.trace.SwitchGate
	if model != "cheap" {
		t.Fatalf("release suppressed by the switch gate: %q", model)
	}
	if gate == nil || gate.Reason != "bypassed_by_release" {
		t.Fatalf("gate trace = %#v", gate)
	}
}

func TestProtectionReleaseObserveModeRecordsOnly(t *testing.T) {
	h := newReleaseHarness(t, routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession))
	h.send(releaseRequest{proposal: "frontier"})
	observe := &config.Decision{Name: "choice", Adaptations: config.DecisionAdaptationsConfig{
		Protection: &config.DecisionLearningProtectionConfig{Mode: config.DecisionAdaptationModeObserve},
	}}
	_, ctx := h.send(releaseRequest{proposal: "cheap", release: true, decision: observe})
	if ctx.VSRLearningPolicy.Action == routerLearningActionReleaseSwitch {
		t.Fatalf("observe mode applied a release: %s", ctx.VSRLearningPolicy.Action)
	}
	block := releaseBlock(t, ctx)
	if block["honored"] != false || block["reason"] != "release_observe_only" || block["selected_model"] != nil {
		t.Fatalf("observe release block = %#v", block)
	}
	if warnings := releaseWarnings(ctx); len(warnings) != 1 || warnings[0] != "release_observe_only" {
		t.Fatalf("observe warnings = %v", warnings)
	}
	snapshot, _ := sessiontelemetry.GetRouterSessionSnapshot(ctx.VSRLearningSessionID, time.Now())
	if snapshot.LastReleaseUserTurn != 0 {
		t.Fatalf("observe mode consumed the release interval: %d", snapshot.LastReleaseUserTurn)
	}
}

func TestProtectionReleaseIgnoredOnLooperHop(t *testing.T) {
	session := &selection.AgenticSessionContext{PreviousModel: "frontier"}
	ctx := &RequestContext{Headers: map[string]string{releaseTestHeader: "1"}}
	if verdict := evaluateProtectionRelease(ctx, config.RouterLearningProtectionConfig{}, session, config.DecisionAdaptationModeApply); !verdict.honored {
		t.Fatalf("client request release not honored: %+v", verdict)
	}
	ctx.Hop = &routing.Hop{}
	if verdict := evaluateProtectionRelease(ctx, config.RouterLearningProtectionConfig{}, session, config.DecisionAdaptationModeApply); verdict.requested {
		t.Fatalf("looper hop requested a release: %+v", verdict)
	}
}

func TestProtectionReleaseNotReportedWhenSelectionFails(t *testing.T) {
	cfg := routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession)
	cfg.RouterLearning.Protection.Tuning.ProgressGate = &config.ProgressGateTuning{Enabled: extprocBoolPtr(true), Mode: "enforce"}
	h := newReleaseHarness(t, cfg)
	h.send(releaseRequest{proposal: "frontier"})
	h.send(releaseRequest{proposal: "frontier"})
	// No configured model passes the progress gate's hard filters.
	cfg.ModelConfig = map[string]config.ModelParams{}
	cfg.DefaultModel = ""
	_, ctx, _ := h.stage(releaseRequest{proposal: "cheap", release: true})
	if ctx.VSRProgressGateError == nil {
		t.Fatal("expected the progress gate to reject every candidate")
	}
	if ctx.VSRLearningPolicy.Action == routerLearningActionReleaseSwitch {
		t.Fatalf("failed selection reported as %s", ctx.VSRLearningPolicy.Action)
	}
	if block := releaseBlock(t, ctx); block != nil && block["honored"] == true {
		t.Fatalf("failed selection reported an honored release: %#v", block)
	}
}

func TestProtectionReleaseHonorsOnlyTrueOrOne(t *testing.T) {
	session := &selection.AgenticSessionContext{PreviousModel: "frontier"}
	for _, tc := range []struct {
		value     string
		requested bool
	}{
		{value: "true", requested: true},
		{value: "TRUE", requested: true},
		{value: " True ", requested: true},
		{value: "1", requested: true},
		{value: "false"},
		{value: "0"},
		{value: "yes"},
		{value: "2"},
	} {
		t.Run(tc.value, func(t *testing.T) {
			ctx := &RequestContext{Headers: map[string]string{releaseTestHeader: tc.value}}
			verdict := evaluateProtectionRelease(ctx, config.RouterLearningProtectionConfig{}, session, config.DecisionAdaptationModeApply)
			if verdict.requested != tc.requested || verdict.honored != tc.requested {
				t.Fatalf("value %q: verdict = %+v, want requested=%v", tc.value, verdict, tc.requested)
			}
		})
	}
	ctx := &RequestContext{Headers: map[string]string{releaseTestHeader: "false"}}
	if verdict := unavailableProtectionRelease(ctx, config.RouterLearningProtectionConfig{}, protectionReleaseReasonProtectionBypassed); verdict != (protectionReleaseVerdict{}) {
		t.Fatalf("unavailable release for %q = %+v", "false", verdict)
	}
}

func TestProtectionReleaseFalseValueKeepsHold(t *testing.T) {
	h := newReleaseHarness(t, routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession))
	h.send(releaseRequest{proposal: "frontier"})
	model, ctx := h.send(releaseRequest{proposal: "cheap", release: true, releaseValue: "false"})
	if model != "frontier" {
		t.Fatalf("release header %q released the hold: %q", "false", model)
	}
	if warnings := releaseWarnings(ctx); len(warnings) != 0 {
		t.Fatalf("ignored release warned: %v", warnings)
	}
	if block := releaseBlock(t, ctx); block != nil {
		t.Fatalf("ignored release recorded: %#v", block)
	}
	if model, _ := h.send(releaseRequest{proposal: "cheap", release: true, releaseValue: "TRUE"}); model != "cheap" {
		t.Fatalf("release after an ignored value not honored: %q", model)
	}
}

func TestProtectionReleaseRejectedWithNonPortableContext(t *testing.T) {
	h := newReleaseHarness(t, routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession))
	h.send(releaseRequest{proposal: "frontier"})
	model, ctx := h.send(releaseRequest{proposal: "cheap", release: true, previousResponseID: "resp_1"})
	if model != "frontier" {
		t.Fatalf("release honored with nonportable context: %q", model)
	}
	if warnings := releaseWarnings(ctx); len(warnings) != 1 || warnings[0] != "release_not_at_turn_boundary" {
		t.Fatalf("warnings = %v", warnings)
	}
	if block := releaseBlock(t, ctx); block["honored"] != false || block["reason"] != "release_not_at_turn_boundary" {
		t.Fatalf("release block = %#v", block)
	}
	trace := ctx.VSRLearningPolicy.Details.Protection.trace
	if trace == nil || !trace.HasNonPortableContext || trace.ActiveToolLoop {
		t.Fatalf("trace = %#v", trace)
	}
	if model, _ := h.send(releaseRequest{proposal: "cheap", release: true}); model != "cheap" {
		t.Fatalf("rejected release consumed the interval: %q", model)
	}
}

// A refused release is a routing outcome, not a translation loss: it rides in
// x-vsr-warnings after the translation diagnostics but stays out of
// llm_translation_lossy_total.
func TestProtectionReleaseRefusalWarnsWithoutTranslationLoss(t *testing.T) {
	h := newReleaseHarness(t, routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession))
	h.send(releaseRequest{proposal: "frontier"})
	if model, _ := h.send(releaseRequest{proposal: "cheap", release: true}); model != "cheap" {
		t.Fatalf("first release not honored: %q", model)
	}
	model, ctx := h.send(releaseRequest{proposal: "frontier", release: true})
	if model != "cheap" {
		t.Fatalf("release honored inside the interval: %q", model)
	}
	if warnings := releaseWarnings(ctx); len(warnings) != 1 || warnings[0] != "release_interval" {
		t.Fatalf("warnings = %v", warnings)
	}
	const translationReason = "release test translation loss"
	ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, llmprotocol.Diagnostic{
		Action: llmprotocol.DiagnosticDropped, Reason: translationReason, Field: "vendor_extension",
	})
	releaseCounter := metrics.TranslationLossyTotal.WithLabelValues("openai", "openai", "dropped", "release_interval")
	translationCounter := metrics.TranslationLossyTotal.WithLabelValues("openai", "openai", "dropped", translationReason)
	releaseBefore, translationBefore := testutil.ToFloat64(releaseCounter), testutil.ToFloat64(translationCounter)

	warning := protocolDiagnosticsHeader(buildResponseHeaderMutation(ctx))
	refusal := strings.Index(warning, `;reason="release_interval";field="x-vsr-protection-release"`)
	translation := strings.Index(warning, `;field="vendor_extension"`)
	if refusal < 0 || translation < 0 || translation > refusal {
		t.Errorf("x-vsr-warnings = %q", warning)
	}
	if got := testutil.ToFloat64(releaseCounter) - releaseBefore; got != 0 {
		t.Errorf("refused release counted as a translation loss: +%v", got)
	}
	if got := testutil.ToFloat64(translationCounter) - translationBefore; got != 1 {
		t.Errorf("translation diagnostic counted %v times, want 1", got)
	}
}

// On the bypass and missing-identity paths the protection decision starts
// from the preflight policy, so both blocks are recorded; the release belongs
// only to the decision.
func TestProtectionReleaseRecordedOnlyUnderProtection(t *testing.T) {
	assertReleaseOnlyUnderProtection := func(t *testing.T, ctx *RequestContext, reason string) {
		t.Helper()
		diagnostics := buildReplayLearningDiagnostics(ctx)
		if diagnostics == nil || diagnostics.Protection == nil || diagnostics.Protection.Release == nil ||
			diagnostics.Protection.Release.Reason != reason {
			t.Fatalf("protection release missing: %#v", diagnostics)
		}
		if preflight := diagnostics.ProtectionPreflight; preflight == nil {
			t.Fatal("protection_preflight missing")
		} else if preflight.Release != nil {
			t.Fatalf("release also recorded under protection_preflight: %#v", preflight.Release)
		}
	}
	t.Run("bypass", func(t *testing.T) {
		h := newReleaseHarness(t, routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeSession))
		h.send(releaseRequest{proposal: "frontier"})
		bypass := &config.Decision{Name: "choice", Adaptations: config.DecisionAdaptationsConfig{Mode: config.DecisionAdaptationModeBypass}}
		_, ctx := h.send(releaseRequest{proposal: "cheap", release: true, decision: bypass})
		assertReleaseOnlyUnderProtection(t, ctx, protectionReleaseReasonProtectionBypassed)
	})
	t.Run("missing_identity", func(t *testing.T) {
		sessiontelemetry.ResetRouterSessionMemoryForTesting()
		t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
		router := &OpenAIRouter{Config: routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeConversation)}
		ctx := &RequestContext{Headers: map[string]string{"x-session-id": "session-a", releaseTestHeader: "1"}}
		ctx.VSRSelectedDecision = &config.Decision{Name: "simple"}
		selected, _, err := router.selectModelFromCandidates(&selection.SelectionContext{
			SessionID:       "session-a",
			DecisionName:    "simple",
			CandidateModels: []config.ModelRef{{Model: "cheap"}},
		}, nil, ctx)
		if err != nil || selected == nil {
			t.Fatalf("selection failed: %#v %v", selected, err)
		}
		assertReleaseOnlyUnderProtection(t, ctx, protectionReasonMissingIdentity)
	})
}
