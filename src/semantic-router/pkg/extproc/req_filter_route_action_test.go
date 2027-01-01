package extproc

import (
	"errors"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func routeActionRouter(modelWindows map[string]int) *OpenAIRouter {
	modelConfig := make(map[string]config.ModelParams, len(modelWindows))
	for model, window := range modelWindows {
		modelConfig[model] = config.ModelParams{ContextWindowSize: window}
	}
	return &OpenAIRouter{Config: &config.RouterConfig{
		BackendModels: config.BackendModels{ModelConfig: modelConfig},
	}}
}

func guardDecision(action *config.DecisionAction, modelRefs ...config.ModelRef) *config.Decision {
	return &config.Decision{
		Name:      "guard",
		Rules:     config.RuleNode{Type: config.SignalTypeJailbreak, Name: "prompt_injection"},
		Action:    action,
		ModelRefs: modelRefs,
	}
}

func routeAction(destination string) *config.DecisionAction {
	return &config.DecisionAction{Type: config.DecisionActionRoute, Destination: destination}
}

func TestDecisionRouteActionDestinationEligible(t *testing.T) {
	router := routeActionRouter(map[string]int{"safe-model": 0})
	ctx := &RequestContext{}

	destination, terminal, err := router.decisionRouteActionDestination(
		guardDecision(routeAction("safe-model")),
		ctx,
	)
	assert.NoError(t, err)
	assert.True(t, terminal)
	assert.Equal(t, "safe-model", destination)
}

func TestDecisionRouteActionDestinationNoActionIsNotTerminal(t *testing.T) {
	router := routeActionRouter(map[string]int{"safe-model": 0})
	ctx := &RequestContext{}

	for name, decisionValue := range map[string]*config.Decision{
		"nil decision":      nil,
		"nil action":        guardDecision(nil),
		"empty destination": guardDecision(routeAction("  ")),
	} {
		t.Run(name, func(t *testing.T) {
			destination, terminal, err := router.decisionRouteActionDestination(decisionValue, ctx)
			assert.NoError(t, err)
			assert.False(t, terminal)
			assert.Empty(t, destination)
		})
	}
}

func TestDecisionRouteActionFallsBackToEligibleCandidate(t *testing.T) {
	router := routeActionRouter(map[string]int{"safe-model": 100, "large-safe-model": 100000})
	ctx := &RequestContext{VSRContextTokenCount: 200}

	destination, terminal, err := router.decisionRouteActionDestination(
		guardDecision(
			routeAction("safe-model"),
			config.ModelRef{Model: "large-safe-model"},
		),
		ctx,
	)
	assert.NoError(t, err)
	assert.True(t, terminal)
	assert.Equal(t, "large-safe-model", destination)
}

func TestDecisionRouteActionFailsClosedWithoutEligibleModel(t *testing.T) {
	tests := map[string]*config.Decision{
		"no candidates": guardDecision(routeAction("safe-model")),
		"only ineligible candidates": guardDecision(
			routeAction("safe-model"),
			config.ModelRef{Model: "small-safe-model"},
		),
	}
	for name, decisionValue := range tests {
		t.Run(name, func(t *testing.T) {
			router := routeActionRouter(map[string]int{"safe-model": 100, "small-safe-model": 100})
			ctx := &RequestContext{VSRContextTokenCount: 200}
			withCounts(router, ctx, map[string]int{"safe-model": 200, "small-safe-model": 200})

			destination, terminal, err := router.decisionRouteActionDestination(decisionValue, ctx)
			assert.ErrorIs(t, err, errNoContextEligibleDecisionModel)
			assert.False(t, terminal)
			assert.Empty(t, destination)
		})
	}
}

// Only the estimate says the safe models are too small: the action still
// routes to its destination, never to the caller's model, and the
// destination's backend decides.
func TestDecisionRouteActionKeepsItsDestinationOnlyTheEstimateRulesOut(t *testing.T) {
	router := routeActionRouter(map[string]int{"safe-model": 100, "small-safe-model": 100})
	ctx := &RequestContext{VSRContextTokenCount: 200}

	destination, terminal, err := router.decisionRouteActionDestination(
		guardDecision(routeAction("safe-model"), config.ModelRef{Model: "small-safe-model"}),
		ctx,
	)
	assert.NoError(t, err)
	assert.True(t, terminal)
	assert.Equal(t, "safe-model", destination)
}

func TestDecisionRouteActionDropsReservesAndRefusesOnlyOnExactCounts(t *testing.T) {
	router := routeActionRouter(map[string]int{"safe-model": 100, "small-safe-model": 100})
	decisionValue := guardDecision(routeAction("safe-model"), config.ModelRef{Model: "small-safe-model"})

	ctx := &RequestContext{VSRContextTokenCount: 200, VSRContextReserveTokens: 150}
	destination, terminal, err := router.decisionRouteActionDestination(decisionValue, ctx)
	assert.NoError(t, err)
	assert.True(t, terminal)
	assert.Equal(t, "safe-model", destination)

	ctx = &RequestContext{VSRContextTokenCount: 200, VSRContextReserveTokens: 50}
	withCounts(router, ctx, map[string]int{"safe-model": 150, "small-safe-model": 150})
	_, terminal, err = router.decisionRouteActionDestination(decisionValue, ctx)
	assert.ErrorIs(t, err, errNoContextEligibleDecisionModel)
	assert.False(t, terminal)
}

func TestDecisionRouteActionDestinationEligibleAfterContextShrinks(t *testing.T) {
	router := routeActionRouter(map[string]int{"safe-model": 100})
	ctx := &RequestContext{VSRContextTokenCount: 50}

	destination, terminal, err := router.decisionRouteActionDestination(
		guardDecision(routeAction("safe-model")),
		ctx,
	)
	assert.NoError(t, err)
	assert.True(t, terminal)
	assert.Equal(t, "safe-model", destination)
}

func TestFinalizeDecisionEvaluationRouteActionOverridesPinnedModel(t *testing.T) {
	router := routeActionRouter(map[string]int{"safe-model": 0})
	ctx := &RequestContext{}
	result := &decision.DecisionResult{
		Decision:   guardDecision(routeAction("safe-model")),
		Confidence: 1,
	}

	decisionName, _, _, selectedModel, err := router.finalizeDecisionEvaluation(result, "pinned-model", "attack text", ctx)
	assert.NoError(t, err)
	assert.Equal(t, "guard", decisionName)
	assert.Equal(t, "safe-model", selectedModel)
}

func TestFinalizeDecisionEvaluationPIIMatchSelectsDeclaredSafeModel(t *testing.T) {
	router := routeActionRouter(map[string]int{"safe-model": 0})
	ctx := &RequestContext{}
	result := &decision.DecisionResult{
		Decision: &config.Decision{
			Name:      "tool-pii-guard",
			Rules:     config.RuleNode{Type: config.SignalTypePII, Name: "tool_pii"},
			ModelRefs: []config.ModelRef{{Model: "safe-model"}},
		},
		Confidence: 1,
	}

	decisionName, _, _, selectedModel, err := router.finalizeDecisionEvaluation(
		result,
		"vllm-sr/auto",
		"continue",
		ctx,
	)
	assert.NoError(t, err)
	assert.Equal(t, "tool-pii-guard", decisionName)
	assert.Equal(t, "safe-model", selectedModel)
	assert.Equal(t, "safe-model", ctx.VSRSelectedModel)
}

func TestFinalizeDecisionEvaluationRouteActionNeverFallsBackToPinnedModel(t *testing.T) {
	result := &decision.DecisionResult{
		Decision:   guardDecision(routeAction("safe-model")),
		Confidence: 1,
	}

	router := routeActionRouter(map[string]int{"safe-model": 100})
	ctx := &RequestContext{VSRContextTokenCount: 200}
	withCounts(router, ctx, map[string]int{"safe-model": 200})
	_, _, _, selectedModel, err := router.finalizeDecisionEvaluation(result, "pinned-model", "attack text", ctx)
	if !errors.Is(err, errNoContextEligibleDecisionModel) {
		t.Fatalf("err = %v, want errNoContextEligibleDecisionModel", err)
	}
	assert.Empty(t, selectedModel)

	router = routeActionRouter(map[string]int{"safe-model": 100})
	ctx = &RequestContext{VSRContextTokenCount: 200}
	_, _, _, selectedModel, err = router.finalizeDecisionEvaluation(result, "pinned-model", "attack text", ctx)
	assert.NoError(t, err)
	assert.Equal(t, "safe-model", selectedModel, "only the estimate rules the destination out")
}

func TestFinalizeDecisionEvaluationWithoutActionPreservesPinnedModel(t *testing.T) {
	router := routeActionRouter(map[string]int{"safe-model": 0})
	ctx := &RequestContext{}
	result := &decision.DecisionResult{Decision: guardDecision(nil), Confidence: 1}

	_, _, _, selectedModel, err := router.finalizeDecisionEvaluation(result, "pinned-model", "attack text", ctx)
	assert.NoError(t, err)
	assert.Empty(t, selectedModel)
}

// The position of candidates that cannot hold the output limit does not
// matter, and none is listed for fallback after a backend error.
func TestDecisionRouteActionHoldsTheOutputLimitInEveryCandidateOrder(t *testing.T) {
	windows := map[string]int{"tiny": 1_000, "narrow": 20_000, "narrow-too": 21_000, "wide": 100_000}
	refs := []config.ModelRef{{Model: "tiny"}, {Model: "narrow"}, {Model: "narrow-too"}, {Model: "wide"}}
	var permute func(order, rest []config.ModelRef)
	permute = func(order, rest []config.ModelRef) {
		if len(rest) == 0 {
			for _, action := range []string{"tiny", "narrow"} {
				router := routeActionRouter(windows)
				ctx := &RequestContext{VSRContextTokenCount: 10_000}
				withCounts(router, ctx, map[string]int{"wide": 10_000})
				ctx.SemanticRequest.Sampling.MaxOutputTokens = llmprotocol.Int64(15_000)

				destination, terminal, err := router.decisionRouteActionDestination(guardDecision(routeAction(action), order...), ctx)
				assert.NoError(t, err)
				assert.True(t, terminal)
				assert.Equal(t, "wide", destination, "%s, then %v", action, modelRefNames(order))
				assert.Nil(t, ctx.VSREligibleModelRefs)
			}
			return
		}
		for i := range rest {
			next := append(append([]config.ModelRef(nil), rest[:i]...), rest[i+1:]...)
			permute(append(append([]config.ModelRef(nil), order...), rest[i]), next)
		}
	}
	permute(nil, refs)
}

// The check before dispatch and final admission agree on every window around
// the point where the output limit stops fitting beside the input.
func TestWindowHoldsOutputLimitAgreesWithFinalAdmission(t *testing.T) {
	image := llmprotocol.Content{Kind: llmprotocol.ContentImage, URL: "https://example.invalid/image.png"}
	for name, test := range map[string]struct {
		change func(*llmprotocol.Request)
		format string
	}{
		"text":                   {func(*llmprotocol.Request) {}, ""},
		"truncated":              {func(request *llmprotocol.Request) { request.Truncation = "auto" }, config.APIFormatResponses},
		"truncation not in chat": {func(request *llmprotocol.Request) { request.Truncation = "auto" }, ""},
		"media": {func(request *llmprotocol.Request) {
			request.Messages[0].Content = append(request.Messages[0].Content, image)
		}, ""},
	} {
		for _, tokenizer := range []string{"", "o200k_base"} {
			t.Run(fmt.Sprintf("%s/tokenizer=%s", name, tokenizer), func(t *testing.T) {
				router := routeActionRouter(nil)
				router.Config.ModelConfig = map[string]config.ModelParams{}
				const limit = 500
				held, overrun := 0, 0
				ctx := &RequestContext{SemanticRequest: testNeutralRequest("vllm-sr/auto", englishSentence+englishSentence+englishSentence)}
				ctx.SemanticRequest.Sampling.MaxOutputTokens = llmprotocol.Int64(limit)
				test.change(ctx.SemanticRequest)
				for window := limit - 5; window <= limit+500; window++ {
					router.Config.ModelConfig["model"] = config.ModelParams{ContextWindowSize: window, Tokenizer: tokenizer, APIFormat: test.format}
					view := *ctx.SemanticRequest
					if test.format != config.APIFormatResponses {
						view.Truncation = "" // the backend's body does not carry it
					}
					admission, err := router.admitFinalRequest(dispatchAdmission{Model: "model", ContextWindow: window}, &view, llmprotocol.OpenAIChatV1, ctx)
					assert.NoError(t, err, "window %d has room for an answer", window)
					holds := !router.outputLimitOverruns(ctx, nil, "model", limit)
					assert.Equal(t, !router.crowdsOutputLimit(ctx, admission), holds, "window %d", window)
					if holds {
						held++
					} else {
						overrun++
					}
				}
				assert.Positive(t, held)
				assert.Positive(t, overrun)
			})
		}
	}
}

// A decision that inserts a system prompt is judged from the count of the
// prompt as sent, as the input check judges it, without a second count.
func TestDecisionRouteActionCountsAnInsertedPromptOnce(t *testing.T) {
	router := routeActionRouter(map[string]int{"narrow": 20_000, "wide": 100_000})
	guard := guardDecision(routeAction("narrow"), config.ModelRef{Model: "wide"})
	guard.Plugins = []config.DecisionPlugin{{
		Type: config.DecisionPluginSystemPrompt,
		Configuration: config.MustStructuredPayload(
			config.SystemPromptPluginConfig{SystemPrompt: "Be brief.", Mode: config.SystemPromptModeInsert}),
	}}
	for limit, want := range map[int64]string{1_000: "narrow", 15_000: "wide"} {
		ctx := &RequestContext{VSRContextTokenCount: 10_000}
		withCounts(router, ctx, map[string]int{"wide": 10_000})
		ctx.VSRSelectedDecision = guard
		ctx.SemanticRequest.Sampling.MaxOutputTokens = llmprotocol.Int64(limit)

		destination, _, err := router.decisionRouteActionDestination(guard, ctx)
		assert.NoError(t, err)
		assert.Equal(t, want, destination, "limit %d", limit)
		assert.Len(t, ctx.contextCounts, 1, "limit %d: the decision's prompt was counted again", limit)
	}
}

// Picking a model asks whether the client bypasses compression without
// recording an answer: compression itself reports that, once it runs. No
// candidate is listed for fallback after a backend error.
func TestDecisionRouteActionLeavesCompressionControlsToCompression(t *testing.T) {
	for directive, want := range map[string]string{"": "narrow", "target=100": "narrow", "bypass": "wide", "target=100,bypass": "wide"} {
		router := routeActionRouter(map[string]int{"narrow": 20_000, "wide": 100_000})
		guard := guardDecision(routeAction("narrow"), config.ModelRef{Model: "wide"})
		guard.Plugins = []config.DecisionPlugin{{
			Type: config.DecisionPluginContext,
			Configuration: compressPayload(map[string]any{
				"request_controls": map[string]any{"enabled": true, "allowed": []string{"bypass", "target"}},
			}),
		}}
		ctx := &RequestContext{VSRContextTokenCount: 10_000, Headers: map[string]string{"x-vsr-compression-control": directive}}
		withCounts(router, ctx, map[string]int{"wide": 10_000})
		ctx.VSRSelectedDecision = guard
		ctx.SemanticRequest.Sampling.MaxOutputTokens = llmprotocol.Int64(15_000)

		destination, terminal, err := router.decisionRouteActionDestination(guard, ctx)
		assert.NoError(t, err)
		assert.True(t, terminal)
		assert.Equal(t, want, destination, directive)
		assert.Nil(t, ctx.VSREligibleModelRefs, directive)
		assert.Empty(t, ctx.ContextCompressionSkipReason, directive)
		assert.Nil(t, ctx.ContextCompressionTargetTokens, directive)
	}
}
