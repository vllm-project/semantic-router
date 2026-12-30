package extproc

import (
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// tierRouter has a small, a middle and two 1M windows, and a model whose
// window is unknown.
func tierRouter() *OpenAIRouter {
	return &OpenAIRouter{Config: &config.RouterConfig{
		BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
			"small":  {ContextWindowSize: 131_072},
			"mid":    {ContextWindowSize: 262_144},
			"wide-a": {ContextWindowSize: 1_048_576},
			"wide-b": {ContextWindowSize: 1_048_576},
			"unset":  {},
		}},
	}}
}

func tierRefs(models ...string) []config.ModelRef {
	refs := make([]config.ModelRef, 0, len(models))
	for _, model := range models {
		refs = append(refs, config.ModelRef{Model: model})
	}
	return refs
}

// tierCase is one selection of a session whose memory records the turns
// each model served (served), and, for a Responses API thread, the model the
// previous response came from (thread).
type tierCase struct {
	name       string
	served     map[string]int
	previous   string
	thread     bool
	selected   string
	provenance SessionProvenance
	noSession  bool
	eligible   []config.ModelRef
	policy     []config.ModelRef
	scores     map[string]float64
	hardLocked bool
	released   bool
	decision   *config.Decision
	want       string
}

func (tc tierCase) run(t *testing.T) {
	t.Helper()
	router := tierRouter()
	candidates := tierRefs("small", "mid", "unset", "wide-a", "wide-b")
	decision := tc.decision
	if decision == nil {
		decision = &config.Decision{Name: "agent", ModelRefs: candidates}
	}
	provenance := tc.provenance
	if provenance == SessionProvenanceNone {
		provenance = SessionProvenanceHeader
	}
	eligible := tc.eligible
	if eligible == nil {
		eligible = candidates
	}
	pending := &sessiontelemetry.SessionDecisionParams{SelectedModel: tc.selected, Released: tc.released}
	if tc.hardLocked {
		pending.Policy = map[string]interface{}{"hard_locked": true}
	}
	ctx := &RequestContext{
		RequestID:                  "req-tier",
		SessionProvenance:          provenance,
		VSREligibleModelRefs:       eligible,
		VSRPolicyEligibleModelRefs: tc.policy,
		pendingSessionDecision:     pending,
	}
	if tc.thread {
		ctx.responseThread = &responseThread{}
	}
	if tc.scores != nil {
		ctx.dispatchSelection = &selection.SelectionResult{Method: selection.MethodStatic, AllScores: tc.scores, ScoreDirection: selection.HigherIsBetter}
	}
	selCtx := &selection.SelectionContext{
		DecisionName:   decision.Name,
		SessionID:      "session-1",
		AgenticSession: &selection.AgenticSessionContext{PreviousModel: tc.previous, MemoryModelTurnCnts: tc.served},
	}
	if tc.noSession {
		selCtx.SessionID = ""
	}
	selected := &config.ModelRef{Model: tc.selected}
	got, moved := router.holdSessionContextTier(ctx, selCtx, decision, selected, candidates)
	require.Equal(t, tc.want, got.Model)
	require.Equal(t, tc.want != tc.selected, moved)
	if moved {
		require.Equal(t, tc.want, ctx.VSRSelectedCandidate.Model)
		require.Equal(t, tc.want, pending.SelectedModel, "the session records the model that serves")
	} else {
		require.Nil(t, ctx.VSRSelectedCandidate)
		require.Equal(t, tc.selected, pending.SelectedModel)
	}
}

func tierTurns(models ...string) map[string]int {
	turns := make(map[string]int, len(models))
	for _, model := range models {
		turns[model]++
	}
	return turns
}

// A selection below the session's tier, the widest window that served the
// session, moves to the first candidate on the tier, in the selector's order
// and among the candidates selection left eligible; any candidate as wide
// stays open, wider windows included.
func TestSessionContextTierMovesASelectionBelowIt(t *testing.T) {
	for _, tc := range []tierCase{
		{name: "the first 1M candidate", served: tierTurns("wide-a"), selected: "small", want: "wide-a"},
		{name: "the selector's order", served: tierTurns("wide-a"), selected: "small", scores: map[string]float64{"small": 0.9, "wide-a": 0.2, "wide-b": 0.5}, want: "wide-b"},
		{name: "a wider window reaches a smaller tier", served: tierTurns("mid"), selected: "small", eligible: tierRefs("small", "wide-a"), want: "wide-a"},
		{name: "the middle tier", served: tierTurns("mid"), selected: "small", want: "mid"},
		{name: "a selection between tiers", served: tierTurns("wide-a"), selected: "mid", want: "wide-a"},
		{name: "a candidate the policy keeps out", served: tierTurns("wide-a"), selected: "small", policy: tierRefs("small", "mid", "wide-b"), want: "wide-b"},
		{name: "a 1M turn before smaller ones", served: tierTurns("wide-a", "small", "small"), selected: "small", want: "wide-a"},
		{name: "the widest model that served", served: tierTurns("mid", "wide-b"), selected: "mid", want: "wide-a"},
		{name: "a Responses API thread", previous: "wide-a", thread: true, provenance: SessionProvenanceResponseAPI, selected: "small", want: "wide-a"},
		{name: "a harness session", served: tierTurns("wide-a"), provenance: SessionProvenanceHarness, selected: "small", want: "wide-a"},
	} {
		t.Run(tc.name, tc.run)
	}
}

// The selection stands whenever the tier cannot or need not move it.
func TestSessionContextTierLeavesTheSelection(t *testing.T) {
	looper := &config.Decision{Name: "agent", ModelRefs: tierRefs("small", "wide-a"), Algorithm: &config.AlgorithmConfig{Type: config.DecisionAlgorithmReMoM}}
	for _, tc := range []tierCase{
		{name: "a selection on the tier", served: tierTurns("wide-a"), selected: "wide-b", want: "wide-b"},
		{name: "a selection above the tier", served: tierTurns("small"), selected: "wide-a", want: "wide-a"},
		{name: "the same model", served: tierTurns("small"), selected: "small", want: "small"},
		{name: "a selection whose window is unknown", served: tierTurns("wide-a"), selected: "unset", want: "unset"},
		{name: "served models whose windows are unknown", served: tierTurns("unset", "gone"), selected: "small", want: "small"},
		{name: "a first turn", selected: "small", want: "small"},
		{name: "a previous model without session memory", previous: "wide-a", selected: "small", want: "small"},
		{name: "no session", served: tierTurns("wide-a"), noSession: true, selected: "small", want: "small"},
		{name: "a message-hash session", served: tierTurns("wide-a"), provenance: SessionProvenanceMessageHash, selected: "small", want: "small"},
		{name: "an Anthropic prompt-cache session", served: tierTurns("wide-a"), provenance: SessionProvenanceAnthropicPromptCache, selected: "small", want: "small"},
		{name: "a request-id session", served: tierTurns("wide-a"), provenance: SessionProvenanceRequestID, selected: "small", want: "small"},
		{name: "no eligible candidate on the tier", served: tierTurns("wide-a"), selected: "small", eligible: tierRefs("small", "mid"), want: "small"},
		{name: "a hard-locked session", served: tierTurns("wide-a"), selected: "small", hardLocked: true, want: "small"},
		{name: "a released session", served: tierTurns("wide-a"), selected: "small", released: true, want: "small"},
		{name: "an algorithm that runs several models", served: tierTurns("wide-a"), selected: "small", decision: looper, want: "small"},
	} {
		t.Run(tc.name, tc.run)
	}
}

// A turn counts once, for the model whose answer the client gets, and an
// error in a 200 or an answer without output counts for none.
func TestCountServedTurn(t *testing.T) {
	fallback := &fallbackCandidate{model: "wide", ref: &config.ModelRef{Model: "wide"}}
	answer := &llmprotocol.Response{Output: []llmprotocol.OutputItem{{}}}
	for _, tc := range []struct {
		name      string
		answer    *llmprotocol.Response
		candidate *fallbackCandidate
		native    *nativeFallbackResponse
		want      map[string]int
	}{
		{name: "the routed model", answer: answer, want: map[string]int{"narrow": 1}},
		{name: "a stream's last event", want: map[string]int{"narrow": 1}},
		{name: "a fallback", answer: answer, candidate: fallback, want: map[string]int{"wide": 1}},
		{name: "a native fallback", native: &nativeFallbackResponse{candidate: fallback}, want: map[string]int{"wide": 1}},
		{name: "an error in a 200", answer: &llmprotocol.Response{Error: &llmprotocol.ProtocolError{}}, candidate: fallback},
		{name: "no output", answer: &llmprotocol.Response{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resetSessionMemory(t)
			owner := sessiontelemetry.SessionDecisionParams{SessionID: "s", SelectedModel: "narrow", Timestamp: time.Now()}
			sessiontelemetry.RecordSessionDecision(owner)
			ctx := &RequestContext{committedSessionDecision: &owner, SemanticResponse: tc.answer, nativeFallbackResponse: tc.native}
			countServedTurn(ctx, tc.candidate)
			countServedTurn(ctx, tc.candidate)
			snapshot, ok := sessiontelemetry.GetRouterSessionSnapshot("s", time.Now())
			require.True(t, ok)
			require.Len(t, snapshot.ModelTurns, len(tc.want))
			for model, turns := range tc.want {
				require.Equal(t, turns, snapshot.ModelTurns[model])
			}
		})
	}
}
