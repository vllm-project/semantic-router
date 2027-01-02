package extproc

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

func TestMaterializedResponseHistoryIsPortableBeforeSelection(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	storage, err := responsestore.NewMemoryStore(responsestore.StoreConfig{Enabled: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if closeErr := storage.Close(); closeErr != nil {
			t.Error(closeErr)
		}
	})
	stored := &responseapi.StoredResponse{
		ID: "resp_synthetic_parent", Object: "response", Model: "cheap", Status: "completed",
		Input:  []responseapi.InputItem{{Type: "message", Role: "user", Content: json.RawMessage(`"synthetic retained input"`)}},
		Output: []responseapi.OutputItem{{Type: "message", Role: "assistant", Content: []responseapi.ContentPart{{Type: "output_text", Text: "synthetic retained output"}}}},
	}
	if storeErr := storage.StoreResponse(context.Background(), stored); storeErr != nil {
		t.Fatal(storeErr)
	}
	router, primary := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	router.Config.RouterLearning = routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeConversation).RouterLearning
	router.ResponseAPIFilter = NewResponseAPIFilter(storage)
	router.Config.ModelConfig["cheap"] = addTestQuality(router.Config.ModelConfig[primary], .1)
	router.Config.ModelConfig[primary] = addTestQuality(router.Config.ModelConfig[primary], .98)
	ctx := routerLearningRequestContext("materialized", "conversation")
	ctx.SourceFormat, ctx.TraceContext = llmprotocol.OpenAIResponsesV1, context.Background()
	request, early := router.prepareProtocolRequest([]byte(`{"model":"public","previous_response_id":"resp_synthetic_parent","input":"synthetic next input","store":false}`), ctx)
	if early != nil || request == nil {
		t.Fatal("stored parent could not be prepared")
	}
	if portable, _ := nonPortableContextBinding(ctx); !portable {
		t.Fatal("history must not be considered materialized before expansion")
	}
	if _, snapshotErr := router.extractRequestSignalSnapshot(ctx); snapshotErr != nil {
		t.Fatal(snapshotErr)
	}
	if !ctx.ResponseObjectState.ProviderContextApplied || request.PreviousResponseID != "" || len(request.Messages) != 3 || ctx.PreviousResponseID != stored.ID {
		t.Fatal("history was not expanded before selection, or public lineage was lost")
	}
	if bound, reason := nonPortableContextBinding(ctx); bound {
		t.Fatalf("materialized Router-owned history still treated as opaque: %s", reason)
	}
	sessiontelemetry.RecordSessionDecision(sessiontelemetry.SessionDecisionParams{SessionID: "materialized/conversation", SelectedModel: "cheap", Timestamp: time.Now()})
	refs := []config.ModelRef{{Model: "cheap"}, {Model: primary}}
	decision := &config.Decision{Name: "synthetic-portable", ModelRefs: refs, Algorithm: &config.AlgorithmConfig{
		Type:        config.DecisionAlgorithmMultiFactor,
		MultiFactor: &config.MultiFactorSelectionConfig{Weights: &config.MultiFactorWeightsConfig{Quality: 1}, Quality: &config.QualityEvidenceConfig{Index: testIntelligenceIndex}},
	}}
	ctx.VSRSelectedDecision = decision
	for i := 0; i < 3; i++ {
		router.routerLearningRuntimeState().recordModelExperience(decision.Name, 0, "cheap", routerLearningOutcomeUnderpowered, 1)
		router.routerLearningRuntimeState().recordModelExperience(decision.Name, 0, primary, routerLearningOutcomeGoodFit, 1)
	}
	selected, _, err := router.selectModelFromCandidates(&selection.SelectionContext{CandidateModels: refs, DecisionName: decision.Name}, decision.Algorithm, ctx)
	if err != nil || selected == nil || selected.Model != primary || ctx.VSRLearningPolicy.Action != routerLearningActionRescueSwitch {
		t.Fatalf("portable retained-history rescue failed: selected=%+v err=%v", selected, err)
	}
	// Materialization proves context portability, not permission to transfer
	// an active tool loop to a different model while its own is a candidate.
	ctx.VSRConversationFacts = classification.ConversationFacts{LastAssistantToolCall: true}
	sessiontelemetry.RecordSessionDecision(sessiontelemetry.SessionDecisionParams{SessionID: "materialized/conversation", SelectedModel: "cheap", Timestamp: time.Now()})
	selected, _, err = router.selectModelFromCandidates(&selection.SelectionContext{CandidateModels: refs, DecisionName: decision.Name}, decision.Algorithm, ctx)
	if err != nil || selected == nil || selected.Model != "cheap" {
		t.Fatalf("materialization bypassed active tool ownership: selected=%+v err=%v", selected, err)
	}
	selected, _, err = router.selectModelFromCandidates(&selection.SelectionContext{CandidateModels: refs[1:], DecisionName: decision.Name}, nil, ctx)
	if err != nil || selected == nil || selected.Model != primary {
		t.Fatalf("a materialized tool loop did not outlive its model: selected=%+v err=%v", selected, err)
	}
	// A stale or unrelated proof must not make an unresolved identifier portable.
	ctx.ResponseObjectState.PreviousResponseID = "resp_unrelated"
	if bound, _ := nonPortableContextBinding(ctx); !bound {
		t.Fatal("unrelated materialization proof bypassed an opaque identifier")
	}
	unknown := &RequestContext{SourceFormat: llmprotocol.OpenAIResponsesV1, TraceContext: context.Background()}
	request, early = router.prepareProtocolRequest([]byte(`{"model":"public","previous_response_id":"resp_synthetic_missing","input":"synthetic next input"}`), unknown)
	if request != nil || early == nil || early.GetImmediateResponse().Status.Code != 404 || unknown.ResponseObjectState != nil {
		t.Fatal("unknown public response ID must fail before materialization or selection")
	}
}

func TestSessionHardBoundaryConflictsRejectBeforeChangingOwnership(t *testing.T) {
	for _, stage := range []string{"initial", "survivors"} {
		for _, boundary := range []string{"tool_loop", "opaque"} {
			for _, mode := range []string{"apply", "observe", "missing_identity", "disabled"} {
				t.Run(stage+"/"+boundary+"/"+mode, func(t *testing.T) {
					sessiontelemetry.ResetRouterSessionMemoryForTesting()
					t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
					router, primary := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
					router.Config.RouterLearning = routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeConversation).RouterLearning
					router.Config.ModelConfig[primary] = addTestQuality(router.Config.ModelConfig[primary], .98)
					router.Config.ModelConfig["prior"] = addTestQuality(router.Config.ModelConfig[primary], .1)
					refs := []config.ModelRef{{Model: primary}}
					decision := &config.Decision{Name: "synthetic-conflict"}
					if stage == "survivors" {
						refs = append(refs, config.ModelRef{Model: "prior"})
						decision.Algorithm = &config.AlgorithmConfig{
							Type: config.DecisionAlgorithmMultiFactor,
							MultiFactor: &config.MultiFactorSelectionConfig{
								Quality: &config.QualityEvidenceConfig{Index: testIntelligenceIndex},
								Objective: &config.MultiFactorObjectiveConfig{
									Strategy:   config.MultiFactorObjectiveLexicographic,
									Priorities: []config.MultiFactorPriorityConfig{{Factor: config.MultiFactorFactorQuality, Tolerance: .05}},
								},
							},
						}
					}
					decision.ModelRefs = refs
					ctx := routerLearningRequestContext("conflict", "conversation")
					ctx.VSRSelectedDecision = decision
					if boundary == "tool_loop" {
						ctx.VSRConversationFacts = classification.ConversationFacts{LastAssistantToolCall: true}
					} else {
						ctx.PreviousResponseID = "opaque-unresolved"
					}
					switch mode {
					case "observe":
						decision.Adaptations.Mode = config.DecisionAdaptationModeObserve
					case "missing_identity":
						delete(ctx.Headers, "x-conversation-id")
					case "disabled":
						router.Config.RouterLearning.Protection.Enabled = extprocBoolPtr(false)
					}
					sessiontelemetry.RecordSessionDecision(sessiontelemetry.SessionDecisionParams{SessionID: "conflict/conversation", SelectedModel: "prior", Timestamp: time.Now()})
					before, _ := sessiontelemetry.GetRouterSessionSnapshot("conflict/conversation", time.Now())
					selected, _, err := router.selectModelFromCandidates(&selection.SelectionContext{CandidateModels: refs, DecisionName: decision.Name}, decision.Algorithm, ctx)
					if mode != "apply" || boundary == "tool_loop" {
						if err != nil || selected == nil || selected.Model != primary {
							t.Fatalf("a request bound to no candidate was refused: model=%+v err=%v", selected, err)
						}
						return
					}
					if !errors.Is(err, selection.ErrNoEligibleCandidates) || selected != nil {
						t.Fatalf("hard ownership was silently transferred: model=%+v err=%v", selected, err)
					}
					after, _ := sessiontelemetry.GetRouterSessionSnapshot("conflict/conversation", time.Now())
					if after.CurrentModel != before.CurrentModel || after.TurnCount != before.TurnCount {
						t.Fatal("rejected selection changed session ownership")
					}
					response := router.respondSelectionRejected(ctx, "public", err).GetImmediateResponse()
					if response.Status.Code != 503 {
						t.Fatalf("typed rejection lost terminal HTTP503: %+v", response.Status)
					}
				})
			}
		}
	}
}

func TestSessionBoundaryReleasesToolLoopLockInsteadOfDeadlocking(t *testing.T) {
	for _, tc := range []struct {
		name         string
		nonPortable  bool
		sameDecision bool
		listed       bool
		wantRejected bool
		want         string
	}{
		{name: "tool_loop_drift_released", want: selection.LoopReleaseDecisionDrift},
		// The opaque case also carries a tool loop. Without that fact the
		// rejection never reaches the !HasNonPortableContext carve-out.
		{name: "tool_loop_and_opaque_state_drift_still_rejected", nonPortable: true, wantRejected: true},
		// The recorded decision name matches the current one. An empty last
		// decision never exercises the same-decision comparison.
		{name: "same_decision_without_the_model_released", sameDecision: true, want: selection.LoopReleaseNotListed},
		{name: "same_decision_model_not_admitted_released", sameDecision: true, listed: true, want: selection.LoopReleaseNotAdmitted},
		{name: "same_decision_opaque_state_still_rejected", sameDecision: true, nonPortable: true, wantRejected: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sessiontelemetry.ResetRouterSessionMemoryForTesting()
			t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
			router, primary := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
			router.Config.RouterLearning = routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeConversation).RouterLearning
			router.Config.ModelConfig[primary] = addTestQuality(router.Config.ModelConfig[primary], .98)
			router.Config.ModelConfig["prior"] = addTestQuality(router.Config.ModelConfig[primary], .1)
			decision := &config.Decision{Name: "synthetic-drift-new", ModelRefs: []config.ModelRef{{Model: primary}}}
			ctx := routerLearningRequestContext("driftlock", "conversation")
			ctx.VSRSelectedDecision = decision
			ctx.VSRConversationFacts = classification.ConversationFacts{LastAssistantToolCall: true}
			if tc.nonPortable {
				ctx.PreviousResponseID = "opaque-unresolved"
			}
			recordedDecision := "synthetic-drift-old"
			if tc.sameDecision {
				recordedDecision = decision.Name
			}
			admitted := decision.ModelRefs
			if tc.listed {
				decision.ModelRefs = append(decision.ModelRefs, config.ModelRef{Model: "prior"})
			}
			sessiontelemetry.RecordSessionDecision(sessiontelemetry.SessionDecisionParams{
				SessionID:     "driftlock/conversation",
				SelectedModel: "prior",
				DecisionName:  config.RoutingNamespaceKey("", recordedDecision),
				Timestamp:     time.Now(),
			})
			selected, _, err := router.selectModelFromCandidates(&selection.SelectionContext{CandidateModels: admitted, DecisionName: decision.Name}, decision.Algorithm, ctx)
			if tc.wantRejected {
				// The boundary refuses, before a selector is asked.
				if selected != nil || !errors.Is(err, selection.ErrNoEligibleCandidates) || !strings.Contains(err.Error(), "outside the admitted candidate set") {
					t.Fatalf("%s: lock was released: model=%+v err=%v", tc.name, selected, err)
				}
				return
			}
			if err != nil || selected == nil || selected.Model != primary {
				t.Fatalf("the lock deadlocked the tool loop: model=%+v err=%v", selected, err)
			}
			if got := ctx.VSRLearningPolicy.Details.ProtectionTrace().LoopRelease; got != tc.want {
				t.Fatalf("loop release = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestBoundOwnerBudgetExclusionSurfacesContextLengthError(t *testing.T) {
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	router, primary := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	router.Config.RouterLearning = routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeConversation).RouterLearning
	router.Config.CandidateRequirements = &config.CandidateRequirements{Capabilities: config.CandidateCapabilitiesDeclared, Context: config.CandidateContextKnownLimits}

	// The eligible primary has a window the request fits; "prior" is the bound
	// owner and its window cannot fit the request, so known-limits admission
	// drops it for this request (context growth).
	primaryParams := router.Config.ModelConfig[primary]
	primaryParams.Capabilities = []string{"chat", "tools"}
	primaryParams.ContextWindowSize = 32768
	primaryParams.MaxOutputTokens = 8192
	priorParams := addTestQuality(router.Config.ModelConfig[primary], .1)
	priorParams.Capabilities = []string{"chat", "tools"}
	priorParams.ContextWindowSize = 4096
	priorParams.MaxOutputTokens = 512
	router.Config.ModelConfig[primary] = primaryParams
	router.Config.ModelConfig["prior"] = priorParams

	decision := &config.Decision{Name: "synthetic-budget", ModelRefs: []config.ModelRef{{Model: primary}, {Model: "prior"}}}
	request := testNeutralRequest("vllm-sr/auto", strings.Repeat("x ", 20000))
	request.Sampling.MaxOutputTokens = llmprotocol.Int64(512)
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, request)
	ctx.Headers["x-session-id"] = "budgetlock"
	ctx.Headers["x-conversation-id"] = "conversation"
	ctx.SessionID = "budgetlock"
	ctx.VSRSelectedDecision = decision
	ctx.VSRConversationFacts = classification.ConversationFacts{LastAssistantToolCall: true}
	sessiontelemetry.RecordSessionDecision(sessiontelemetry.SessionDecisionParams{
		SessionID:     "budgetlock/conversation",
		SelectedModel: "prior",
		DecisionName:  config.RoutingNamespaceKey("", decision.Name),
		Timestamp:     time.Now(),
	})

	// The request's admission narrowed the eligible set to [primary]. The
	// bound owner stays a declared decision candidate but cannot serve the
	// request inside its context budget.
	selected, _, err := router.selectModelFromCandidates(&selection.SelectionContext{
		CandidateModels: []config.ModelRef{{Model: primary}},
		DecisionName:    decision.Name,
	}, decision.Algorithm, ctx)
	if selected != nil || !errors.Is(err, selection.ErrNoEligibleCandidates) {
		t.Fatalf("bound owner must still be refused: selected=%+v err=%v", selected, err)
	}
	var budget *selection.RequestBudgetError
	if !errors.As(err, &budget) || budget.Code != "context_length_exceeded" {
		t.Fatalf("bound-owner budget exclusion must surface the context budget error, got %v", err)
	}
	// The refusal is an actionable, non-retryable client error naming the
	// count and window, not the generic 503 a retry loop hammers.
	response := router.respondSelectionRejected(ctx, "public", err).GetImmediateResponse()
	if response.Status.Code != 400 {
		t.Fatalf("budget-excluded bound owner must answer 400, got %d", response.Status.Code)
	}
	if ctx.ImmediateProtocolError == nil || ctx.ImmediateProtocolError.Code != "context_length_exceeded" {
		t.Fatalf("expected context_length_exceeded protocol error, got %#v", ctx.ImmediateProtocolError)
	}
}
