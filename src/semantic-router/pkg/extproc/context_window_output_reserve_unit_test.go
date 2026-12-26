package extproc

import (
	"math"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/tokencount"
)

// outputReserveRouter has the reported pair of windows, counted with the
// proxy tokenizer, one counted exactly and one whose window is unknown.
func outputReserveRouter() *OpenAIRouter {
	return &OpenAIRouter{Config: &config.RouterConfig{
		BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
			"kimi":     {ContextWindowSize: kimiWindow},
			"deepseek": {ContextWindowSize: 1_048_576},
			"named":    {ContextWindowSize: kimiWindow, Tokenizer: tokencount.O200kBase},
			"unset":    {},
		}},
	}}
}

// Without a count, the estimate decides as candidate requirements do: a
// window holds the estimate beside the reserve up to its last token. A
// reserve larger than the window leaves no room at all, and sums that would
// overflow saturate instead of wrapping.
func TestOutputReserveVerdictOnTheEstimate(t *testing.T) {
	router := outputReserveRouter()
	for _, tc := range []struct {
		name              string
		model             string
		estimate, reserve int
		want              contextWindowVerdict
	}{
		{"input and output fill the window", "kimi", kimiWindow - reportedOutputTokens, reportedOutputTokens, contextFits},
		{"one token over the window", "kimi", kimiWindow - reportedOutputTokens + 1, reportedOutputTokens, contextLikelyExceeds},
		{"the reported request", "kimi", reportedInputTokens, reportedOutputTokens, contextLikelyExceeds},
		{"the reported request on the 1M window", "deepseek", reportedInputTokens, reportedOutputTokens, contextFits},
		{"a reserve the size of the window", "kimi", 1, kimiWindow, contextLikelyExceeds},
		{"a reserve larger than the window", "kimi", 1, kimiWindow + 1, contextExceeds},
		{"no reserve", "kimi", reportedInputTokens, 0, contextFits},
		{"an estimate that saturates", "deepseek", math.MaxInt, 1, contextLikelyExceeds},
		{"a reserve that saturates", "deepseek", 1, math.MaxInt, contextExceeds},
		{"an unknown window", "unset", reportedInputTokens, math.MaxInt, contextFits},
		{"an unregistered model", "unregistered", reportedInputTokens, reportedOutputTokens, contextFits},
	} {
		t.Run(tc.name, func(t *testing.T) {
			require.Equal(t, tc.want, router.outputReserveVerdict(nil, nil, tc.model, tc.estimate, tc.reserve))
		})
	}
}

// With the Router's count, the verdict is final admission's: the count
// against the window less the reserve, within the count's band. Only a count
// beyond the band excludes the model; one in the band reaches its backend.
func TestOutputReserveVerdictOnTheRouterCount(t *testing.T) {
	router := outputReserveRouter()
	available := kimiWindow - reportedOutputTokens // 7,168 tokens
	for _, tc := range []struct {
		name   string
		model  string
		tokens int
		want   contextWindowVerdict
	}{
		{"proxy count in the window less the reserve", "kimi", 5_017, contextFits},
		{"proxy count at the top of the band", "kimi", 9_318, contextInBand},
		{"proxy count beyond the band", "kimi", 9_319, contextExceeds},
		{"the reported request", "kimi", reportedInputTokens, contextExceeds},
		{"exact count at the top of the band", "named", 7_383, contextInBand},
		{"exact count beyond the band", "named", 7_384, contextExceeds},
		{"the 1M window", "deepseek", reportedInputTokens, contextFits},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := &RequestContext{}
			withCounts(router, ctx, map[string]int{tc.model: tc.tokens})
			require.Greater(t, requestContextByteBound(ctx, nil), available, "the count decides, not the byte bound")
			require.Equal(t, tc.want, router.outputReserveVerdict(ctx, nil, tc.model, 0, reportedOutputTokens))
		})
	}
}

// The filter keeps the candidates that hold the output limit beside the
// prompt, unknown windows included, when enough of them do for the decision;
// otherwise it keeps every candidate and final admission decides each, as
// before. The limit it reads is the one the backend receives, after the
// decision's request_params.
func TestKeepOutputReserveModelRefs(t *testing.T) {
	router := outputReserveRouter()
	limited := func(limit *int64, decision *config.Decision) *RequestContext {
		ctx := &RequestContext{
			RequestID:           "req-output-reserve",
			VSRSelectedDecision: decision,
			SemanticRequest:     testNeutralRequest("vllm-sr/auto", strings.Repeat(englishSentence, 5_000)),
		}
		ctx.SemanticRequest.Sampling.MaxOutputTokens = limit
		withCounts(router, ctx, map[string]int{"kimi": reportedInputTokens})
		return ctx
	}
	capped := &config.Decision{Name: "capped"}
	payload, err := config.NewStructuredPayload(map[string]any{"max_tokens_limit": 8_192})
	require.NoError(t, err)
	capped.Plugins = []config.DecisionPlugin{{Type: config.DecisionPluginRequestParams, Configuration: payload}}
	refs := func(models ...string) []config.ModelRef {
		out := make([]config.ModelRef, 0, len(models))
		for _, model := range models {
			out = append(out, config.ModelRef{Model: model})
		}
		return out
	}
	for _, tc := range []struct {
		name     string
		ctx      *RequestContext
		eligible []config.ModelRef
		minimum  int
		want     []string
	}{
		{"the reported request", limited(llmprotocol.Int64(reportedOutputTokens), nil), refs("kimi", "deepseek"), 1, []string{"deepseek"}},
		{"an unknown window stays", limited(llmprotocol.Int64(reportedOutputTokens), nil), refs("kimi", "unset"), 1, []string{"unset"}},
		{"no candidate holds the limit", limited(llmprotocol.Int64(reportedOutputTokens), nil), refs("kimi"), 1, []string{"kimi"}},
		{"too few hold it for the decision", limited(llmprotocol.Int64(reportedOutputTokens), nil), refs("kimi", "deepseek"), 2, []string{"kimi", "deepseek"}},
		{"no output limit", limited(nil, nil), refs("kimi", "deepseek"), 1, []string{"kimi", "deepseek"}},
		{"a limit both windows hold", limited(llmprotocol.Int64(8_192), nil), refs("kimi", "deepseek"), 1, []string{"kimi", "deepseek"}},
		{"the decision caps the limit", limited(llmprotocol.Int64(reportedOutputTokens), capped), refs("kimi", "deepseek"), 1, []string{"kimi", "deepseek"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			kept := router.keepOutputReserveModelRefs(tc.ctx, tc.eligible, reportedInputTokens, tc.minimum, "system2")
			assertModelRefs(t, kept, tc.want)
		})
	}
}

// A turn whose model is already named keeps its candidates, though the limit
// overruns that model's window and another holds it. Protection names it only
// as its ownership check does: for a tool loop of the same decision or opaque
// provider state, when it applies. A retention move names it for its own
// decision only.
func TestKeepOutputReserveModelRefsLeavesANamedModel(t *testing.T) {
	const decisionName = "system2"
	toolLoop := func(ctx *RequestContext) {
		ctx.VSRConversationFacts = classification.ConversationFacts{LastMessageToolResult: true}
	}
	for _, tc := range []struct {
		name         string
		protected    bool
		lastDecision string
		setup        func(ctx *RequestContext)
		named        bool
	}{
		{"a held tool turn", false, decisionName, func(ctx *RequestContext) { ctx.toolTurnHold = &toolTurnHold{} }, true},
		{"a retention move", false, decisionName, func(ctx *RequestContext) {
			ctx.retentionMoves = map[string]retentionMove{decisionName: {}}
		}, true},
		{"another decision's retention move", false, decisionName, func(ctx *RequestContext) {
			ctx.retentionMoves = map[string]retentionMove{"other": {}}
		}, false},
		{"a locked tool loop", true, decisionName, toolLoop, true},
		{"locked opaque provider state", true, decisionName, func(ctx *RequestContext) { ctx.PreviousResponseID = "resp_opaque" }, true},
		{"a tool loop whose decision drifted", true, "other", toolLoop, false},
		{"a tool loop protection observes", true, decisionName, func(ctx *RequestContext) {
			toolLoop(ctx)
			ctx.VSRSelectedDecision.Adaptations.Mode = config.DecisionAdaptationModeObserve
		}, false},
		{"a tool loop without protection", false, decisionName, toolLoop, false},
		{"a new instruction under protection", true, decisionName, func(*RequestContext) {}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resetSessionMemory(t)
			router := outputReserveRouter()
			if tc.protected {
				router.Config.RouterLearning = routerLearningProtectionOnlyTestConfig(config.RouterLearningScopeConversation).RouterLearning
			}
			sessiontelemetry.RecordSessionDecision(sessiontelemetry.SessionDecisionParams{
				SessionID: "agent/main", SelectedModel: "kimi", Timestamp: time.Now(),
				DecisionName: config.RoutingNamespaceKey("", tc.lastDecision),
			})
			refs := []config.ModelRef{{Model: "kimi"}, {Model: "deepseek"}}
			ctx := routerLearningRequestContext("agent", "main")
			ctx.VSRSelectedDecision = &config.Decision{Name: decisionName, ModelRefs: refs}
			ctx.SemanticRequest = testNeutralRequest("vllm-sr/auto", strings.Repeat(englishSentence, 5_000))
			ctx.SemanticRequest.Sampling.MaxOutputTokens = llmprotocol.Int64(reportedOutputTokens)
			withCounts(router, ctx, map[string]int{"kimi": reportedInputTokens})
			tc.setup(ctx)
			want := []string{"deepseek"}
			if tc.named {
				want = []string{"kimi", "deepseek"}
			}
			assertModelRefs(t, router.keepOutputReserveModelRefs(ctx, refs, reportedInputTokens, 1, decisionName), want)
		})
	}
	refs := []config.ModelRef{{Model: "kimi"}, {Model: "deepseek"}}
	require.Equal(t, refs, outputReserveRouter().keepOutputReserveModelRefs(nil, refs, reportedInputTokens, 1, decisionName), "no request")
}

// The filter judges the client's request. A decision without an executor and
// an escalation send that request to a candidate; the other executors write
// their own calls and keep their pool.
func TestKeepOutputReserveModelRefsJudgesOnlyTheClientsRequest(t *testing.T) {
	refs := []config.ModelRef{{Model: "kimi"}, {Model: "deepseek"}}
	for algorithm, want := range map[string][]string{
		config.DecisionAlgorithmStatic:    {"deepseek"},
		config.DecisionAlgorithmEscalate:  {"deepseek"},
		config.DecisionAlgorithmRatings:   {"kimi", "deepseek"},
		config.DecisionAlgorithmReMoM:     {"kimi", "deepseek"},
		config.DecisionAlgorithmFusion:    {"kimi", "deepseek"},
		config.DecisionAlgorithmWorkflows: {"kimi", "deepseek"},
	} {
		t.Run(algorithm, func(t *testing.T) {
			router := outputReserveRouter()
			ctx := &RequestContext{
				VSRSelectedDecision: &config.Decision{Name: "system2", ModelRefs: refs, Algorithm: &config.AlgorithmConfig{Type: algorithm}},
				SemanticRequest:     testNeutralRequest("vllm-sr/auto", strings.Repeat(englishSentence, 5_000)),
			}
			ctx.SemanticRequest.Sampling.MaxOutputTokens = llmprotocol.Int64(reportedOutputTokens)
			withCounts(router, ctx, map[string]int{"kimi": reportedInputTokens})
			assertModelRefs(t, router.keepOutputReserveModelRefs(ctx, refs, reportedInputTokens, 1, "system2"), want)
		})
	}
}
