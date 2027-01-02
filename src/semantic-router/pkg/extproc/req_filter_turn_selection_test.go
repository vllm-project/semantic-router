package extproc

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/inflight"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/pluginruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/tokencount"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/turnselection"
)

func turnSelectionContextPlugin(cfg *config.ContextTurnSelectionConfig, budget *config.ContextBudgetConfig, compress *config.ContextCompressConfig) config.DecisionPlugin {
	return config.DecisionPlugin{
		Type: config.DecisionPluginContext,
		Configuration: config.MustStructuredPayload(&config.ContextPluginConfig{
			Enabled:  true,
			History:  &config.ContextHistoryConfig{SelectTurns: cfg},
			Compress: compress,
			Budget:   budget,
		}),
	}
}

func turnSelectionTestRouter(
	format llmprotocol.WireFormat,
	contextWindow int,
	maxOutput int,
	tokenizer string,
	plugins []config.DecisionPlugin,
) (*OpenAIRouter, string) {
	router, model := routingTestRouterForFormat(format)
	router.Cache = cache.NewInMemoryCache(cache.InMemoryCacheOptions{Enabled: false})
	params := router.Config.ModelConfig[model]
	params.ContextWindowSize = contextWindow
	params.MaxOutputTokens = maxOutput
	params.Tokenizer = tokenizer
	router.Config.ModelConfig[model] = params
	router.Config.GlobalPlugins = plugins
	return router, model
}

func encodeOptionCorrectionBody(
	t *testing.T,
	format llmprotocol.WireFormat,
	model string,
	maxTokens int,
	correctionUser string,
	correctionAsst string,
) []byte {
	t.Helper()
	// Keep T0 (options), T1a/T1b (older chatter), T2 (correction), and T3
	// (newer chatter) at comparable token lengths so every baseline genuinely
	// competes on token budget rather than skipping oversized turns: the safe
	// model budget fits live T5 + recent T4 + 2 of {T0..T3}, never 3, while
	// full history exceeds even the wide proxy admission band.
	chatterGarden := "Quick side question before we start: which shade-tolerant perennial herbs grow best in cedar planter boxes on a north-facing apartment balcony with cool spring nights, frequent marine mist, limited afternoon sun, and clay-heavy container soil that drains slowly after rain? " +
		strings.Repeat("Consider seasonal watering schedules, organic compost, and mulch layers for balcony containers. ", 8)
	chatterGardenReply := "Mint, chives, flat-leaf parsley, lemon balm, tarragon, and sorrel thrive in bright shade with light perlite-amended potting mix and saucers that drain freely. Keep mint in its own separate pot so its underground runners do not crowd the slower perennial herbs through late summer. " +
		strings.Repeat("Trim woody stems in early spring and refresh topsoil before summer warmth arrives. ", 8)
	chatterWeather := "By the way, what is the weekend weather forecast for Portland, Oregon, including coastal rain showers, Columbia River gorge winds, evening humidity, and trailhead visibility around Mount Hood for Saturday morning?"
	chatterWeatherReply := "Portland expects steady coastal clouds with light showers Saturday morning, mild temperatures near sixty degrees, light southerly winds, and clearer Sunday afternoon intervals. Pack waterproof layers and check gorge trailhead advisories."
	chatterCoffee := "Also recommend a quiet specialty coffee roastery near downtown for Friday afternoon reading with reliable power outlets, calm acoustics, pastry selections, pour-over beans, and spacious tables for a small book club."
	chatterCoffeeReply := "Try the corner roastery on Third Avenue; it has quiet wooden tables, single-origin pour-over flights, fresh cardamom buns, and reliable outlets along the back wall. Weekday afternoons between two and five are calm."

	systemPrompt := "Keep billing cluster rollout constraints."
	t0User := "Propose two database migration options for the billing cluster, summarizing failover speed, replica verification, cutover risk, and operational prerequisites for production rollout planning."
	t0Asst := "Option 1: blue-green cutover with snapshot restore, read-replica verification, automated DNS switchover, and fast rollback. Option 2: logical replication with staged sync, lag monitoring, dual-write validation, and incremental table cutover."
	t4User := "Thanks, let us get back to engineering now."
	t4Asst := "Ready whenever you are."
	t5User := "Continue with the second option and outline the rollout checklist."

	switch format {
	case llmprotocol.OpenAIChatV1:
		payload := map[string]any{
			"model":      model,
			"max_tokens": maxTokens,
			"messages": []map[string]any{
				{"role": "developer", "content": systemPrompt},
				{"role": "user", "content": t0User},
				{"role": "assistant", "content": t0Asst},
				{"role": "user", "content": chatterGarden},
				{"role": "assistant", "content": chatterGardenReply},
				{"role": "user", "content": chatterWeather},
				{"role": "assistant", "content": chatterWeatherReply},
				{"role": "user", "content": correctionUser},
				{"role": "assistant", "content": correctionAsst},
				{"role": "user", "content": chatterCoffee},
				{"role": "assistant", "content": chatterCoffeeReply},
				{"role": "user", "content": t4User},
				{"role": "assistant", "content": t4Asst},
				{"role": "user", "content": t5User},
			},
		}
		body, err := json.Marshal(payload)
		require.NoError(t, err)
		return body
	case llmprotocol.OpenAIResponsesV1:
		payload := map[string]any{
			"model":             model,
			"max_output_tokens": maxTokens,
			"instructions":      systemPrompt,
			"input": []map[string]any{
				{"role": "user", "content": t0User},
				{"role": "assistant", "content": t0Asst},
				{"role": "user", "content": chatterGarden},
				{"role": "assistant", "content": chatterGardenReply},
				{"role": "user", "content": chatterWeather},
				{"role": "assistant", "content": chatterWeatherReply},
				{"role": "user", "content": correctionUser},
				{"role": "assistant", "content": correctionAsst},
				{"role": "user", "content": chatterCoffee},
				{"role": "assistant", "content": chatterCoffeeReply},
				{"role": "user", "content": t4User},
				{"role": "assistant", "content": t4Asst},
				{"role": "user", "content": t5User},
			},
		}
		body, err := json.Marshal(payload)
		require.NoError(t, err)
		return body
	case llmprotocol.AnthropicMessagesV1:
		payload := map[string]any{
			"model":      model,
			"max_tokens": maxTokens,
			"system":     systemPrompt,
			"messages": []map[string]any{
				{"role": "user", "content": t0User},
				{"role": "assistant", "content": t0Asst},
				{"role": "user", "content": chatterGarden},
				{"role": "assistant", "content": chatterGardenReply},
				{"role": "user", "content": chatterWeather},
				{"role": "assistant", "content": chatterWeatherReply},
				{"role": "user", "content": correctionUser},
				{"role": "assistant", "content": correctionAsst},
				{"role": "user", "content": chatterCoffee},
				{"role": "assistant", "content": chatterCoffeeReply},
				{"role": "user", "content": t4User},
				{"role": "assistant", "content": t4Asst},
				{"role": "user", "content": t5User},
			},
		}
		body, err := json.Marshal(payload)
		require.NoError(t, err)
		return body
	default:
		t.Fatalf("unsupported format %q", format)
		return nil
	}
}

func TestTurnSelectionDisabledIsByteIdenticalAcrossProtocols(t *testing.T) {
	formats := []llmprotocol.WireFormat{
		llmprotocol.OpenAIChatV1,
		llmprotocol.OpenAIResponsesV1,
		llmprotocol.AnthropicMessagesV1,
	}
	for _, format := range formats {
		t.Run(string(format), func(t *testing.T) {
			noPluginRouter, model := turnSelectionTestRouter(format, 8192, 512, tokencount.Cl100kBase, nil)
			disabledRouter, _ := turnSelectionTestRouter(format, 8192, 512, tokencount.Cl100kBase, []config.DecisionPlugin{{
				Type: config.DecisionPluginContext,
				Configuration: config.MustStructuredPayload(&config.ContextPluginConfig{
					Enabled: true,
					History: &config.ContextHistoryConfig{
						SelectTurns: &config.ContextTurnSelectionConfig{Enabled: false, MaxPriorTurns: 1},
					},
					Compress: &config.ContextCompressConfig{Mode: config.ContextCompressionModeAuto},
				}),
			}})
			body := encodeOptionCorrectionBody(
				t, format, model, 128,
				"Correction: reject logical replication because standby lacks superuser; switch to blue-green cutover instead.",
				"Understood: logical replication is ruled out.",
			)

			ctxA := &RequestContext{Headers: map[string]string{}, RequestID: "disabled-a", SourceFormat: format}
			respA, err := noPluginRouter.HandleRequestBody(&ext_proc.ProcessingRequest_RequestBody{
				RequestBody: &ext_proc.HttpBody{Body: body},
			}, ctxA)
			require.NoError(t, err)
			require.NotNil(t, respA.GetRequestBody())
			require.Nil(t, ctxA.TurnSelectionDiagnostics)

			ctxB := &RequestContext{Headers: map[string]string{}, RequestID: "disabled-b", SourceFormat: format}
			respB, err := disabledRouter.HandleRequestBody(&ext_proc.ProcessingRequest_RequestBody{
				RequestBody: &ext_proc.HttpBody{Body: body},
			}, ctxB)
			require.NoError(t, err)
			require.NotNil(t, respB.GetRequestBody())
			require.Nil(t, ctxB.TurnSelectionDiagnostics)

			bytesA := respA.GetRequestBody().GetResponse().GetBodyMutation().GetBody()
			bytesB := respB.GetRequestBody().GetResponse().GetBodyMutation().GetBody()
			require.Equal(t, bytesA, bytesB, "disabled turn selection mutated provider wire bytes for %s", format)
		})
	}
}

// Verifies @murillodutt's integration requirement under realistic model
// context-window pressure driven by #6354 tokenizers (exact and proxy) across
// Chat Completions, Responses, and Anthropic Messages: when the live turn
// refers to "the second option" without repeating its name, default
// relevance+continuity preserves BOTH the earlier option-definition turn AND
// the later superseding correction turn (across paired rejection variants),
// while recency loses definitions, lexical-only loses the correction, and full
// history overflows final admission.
func TestTurnSelectionRealisticBudgetPreservesOptionCorrectionAcrossProtocols(t *testing.T) {
	variants := []struct {
		name           string
		correctionUser string
		correctionAsst string
		marker         string
	}{
		{
			name:           "reject_option_2_logical_replication",
			correctionUser: "Correction: reject logical replication because the standby lacks superuser privileges and publication slots fail security audit; switch to blue-green cutover instead for the billing cluster migration.",
			correctionAsst: "Understood: logical replication is ruled out due to missing superuser privileges and blocked publication slots; blue-green cutover with snapshot restore is active instead for the billing cluster.",
			marker:         "standby lacks superuser",
		},
		{
			name:           "reject_option_1_blue_green_cutover",
			correctionUser: "Correction: reject blue-green cutover because the maintenance window is blocked and snapshot restore exceeds peak freeze limits; switch to logical replication instead for the billing cluster migration.",
			correctionAsst: "Understood: blue-green cutover is ruled out due to the blocked maintenance window and snapshot restore limits; logical replication with staged sync is active instead for the billing cluster.",
			marker:         "maintenance window is blocked",
		},
	}

	tokenizerModes := []struct {
		name          string
		tokenizer     string
		wantSource    string
		contextWindow int
		maxTokens     int
	}{
		{
			name:          "exact_cl100k",
			tokenizer:     tokencount.Cl100kBase,
			wantSource:    turnSelectionCounterExact,
			contextWindow: 400,
			maxTokens:     100,
		},
		{
			name:          "proxy_o200k",
			tokenizer:     "",
			wantSource:    turnSelectionCounterProxy,
			contextWindow: 490,
			maxTokens:     64,
		},
	}

	formats := []llmprotocol.WireFormat{
		llmprotocol.OpenAIChatV1,
		llmprotocol.OpenAIResponsesV1,
		llmprotocol.AnthropicMessagesV1,
	}

	for _, format := range formats {
		for _, tokMode := range tokenizerModes {
			for _, variant := range variants {
				name := string(format) + "/" + tokMode.name + "/" + variant.name
				t.Run(name, func(t *testing.T) {
					run := func(strategy, continuity string) (*ext_proc.ProcessingResponse, *RequestContext) {
						t.Helper()
						minRecent := 1
						plugin := turnSelectionContextPlugin(
							&config.ContextTurnSelectionConfig{
								Enabled:        true,
								Strategy:       strategy,
								MinRecentTurns: &minRecent,
								Continuity:     continuity,
								ConflictPolicy: config.TurnSelectionConflictStrict,
								FailureMode:    config.ContextCompressionFailureOpen,
							},
							&config.ContextBudgetConfig{
								MaxTokens:           &config.CompressionTokenLimit{Auto: true},
								ReserveOutputTokens: &config.CompressionTokenLimit{Auto: true},
							},
							nil,
						)
						router, model := turnSelectionTestRouter(
							format, tokMode.contextWindow, 512, tokMode.tokenizer, []config.DecisionPlugin{plugin},
						)
						body := encodeOptionCorrectionBody(
							t, format, model, tokMode.maxTokens,
							variant.correctionUser, variant.correctionAsst,
						)
						ctx := &RequestContext{Headers: map[string]string{}, RequestID: name + "-" + strategy, SourceFormat: format}
						resp, err := router.HandleRequestBody(&ext_proc.ProcessingRequest_RequestBody{
							RequestBody: &ext_proc.HttpBody{Body: body},
						}, ctx)
						require.NoError(t, err)
						return resp, ctx
					}

					// 1. Full-history baseline: exceeds real context window -> final admission rejects (400).
					fullResp, fullCtx := run(config.TurnSelectionStrategyFull, config.TurnSelectionContinuityEnabled)
					require.NotNil(t, fullResp.GetImmediateResponse(), "full history should exceed window and be refused by final admission")
					require.EqualValues(t, http.StatusBadRequest, fullResp.GetImmediateResponse().GetStatus().GetCode())
					require.NotNil(t, fullCtx.TurnSelectionDiagnostics)
					require.Equal(t, turnselection.BudgetUnsatisfiable, fullCtx.TurnSelectionDiagnostics.BudgetStatus)

					// 2. Recency-only baseline: fits window, drops older option definitions T0.
					recResp, recCtx := run(config.TurnSelectionStrategyRecency, config.TurnSelectionContinuityEnabled)
					require.NotNil(t, recResp.GetRequestBody(), "recency baseline should fit and dispatch")
					recWire := string(recResp.GetRequestBody().GetResponse().GetBodyMutation().GetBody())
					require.NotContains(t, recWire, "Option 1: blue-green cutover")
					require.Equal(t, turnselection.OutcomeApplied, recCtx.TurnSelectionDiagnostics.Outcome)

					// 3. Lexical-only ablation (continuity disabled): keeps T0 + T4 + newer chatter T3, drops correction T2!
					lexResp, lexCtx := run(config.TurnSelectionStrategyRelevance, config.TurnSelectionContinuityDisabled)
					require.NotNil(t, lexResp.GetRequestBody(), "lexical baseline should fit and dispatch")
					lexWire := string(lexResp.GetRequestBody().GetResponse().GetBodyMutation().GetBody())
					require.Contains(t, lexWire, "Option 1: blue-green cutover")
					require.NotContains(t, lexWire, variant.marker, "lexical ablation unexpectedly retained correction without continuity")
					require.Equal(t, turnselection.OutcomeApplied, lexCtx.TurnSelectionDiagnostics.Outcome)

					// 4. Default relevance+continuity: retains BOTH T0 and variant-specific correction T2 under real token budget!
					contResp, contCtx := run(config.TurnSelectionStrategyRelevance, config.TurnSelectionContinuityEnabled)
					require.NotNil(t, contResp.GetRequestBody(), "relevance+continuity should fit window and pass final admission")
					wireBytes := contResp.GetRequestBody().GetResponse().GetBodyMutation().GetBody()
					wire := string(wireBytes)

					require.Contains(t, wire, "Keep billing cluster rollout constraints.")
					require.Contains(t, wire, "Option 1: blue-green cutover")
					require.Contains(t, wire, variant.marker, "superseding correction turn dropped under realistic token budget pressure")
					require.Contains(t, wire, "get back to engineering")
					require.Contains(t, wire, "Continue with the second option")
					require.NotContains(t, wire, "cedar planter")
					require.NotContains(t, wire, "Columbia River gorge")
					require.NotContains(t, wire, "Third Avenue")

					// Chronological order: option definition precedes correction precedes recent precedes live.
					idxDef := strings.Index(wire, "Option 1: blue-green cutover")
					idxCorr := strings.Index(wire, variant.marker)
					idxRecent := strings.Index(wire, "get back to engineering")
					idxLive := strings.Index(wire, "Continue with the second option")
					require.Less(t, idxDef, idxCorr, "option definition must precede correction: def=%d corr=%d", idxDef, idxCorr)
					require.Less(t, idxCorr, idxRecent, "correction must precede recent turn: corr=%d recent=%d", idxCorr, idxRecent)
					require.Less(t, idxRecent, idxLive, "recent turn must precede live turn: recent=%d live=%d", idxRecent, idxLive)

					// Re-decode provider wire bytes cleanly with target format codec.
					decoded, _, _, decodeErr := protocolcodec.NewBuiltinEngine().DecodeRequest(format, wireBytes)
					require.NoError(t, decodeErr, "provider body failed protocol re-decode")
					require.Len(t, decoded.Messages, 7)

					// Verify diagnostics and #6354 request-demand reduction.
					diag := contCtx.TurnSelectionDiagnostics
					require.NotNil(t, diag)
					require.Equal(t, turnselection.OutcomeApplied, diag.Outcome)
					require.Equal(t, turnselection.BudgetSatisfied, diag.BudgetStatus)
					require.Equal(t, tokMode.wantSource, diag.TokenCounterSource)
					require.GreaterOrEqual(t, diag.ContinuityBoostedTurns, 1)
					require.Equal(t, 3, diag.RemovedTurns)
					require.Equal(t, 6, diag.RemovedMessages)

					var originalPrompt, postContextPrompt, providerBoundPrompt int
					for _, snap := range contCtx.RequestDemandSnapshots {
						switch snap.Stage {
						case requestDemandStageOriginal:
							originalPrompt = snap.PromptTokens
						case requestDemandStagePostContext:
							postContextPrompt = snap.PromptTokens
						case requestDemandStageProviderBound:
							providerBoundPrompt = snap.PromptTokens
						}
					}
					require.Positive(t, originalPrompt)
					require.Less(t, postContextPrompt, originalPrompt, "post_context demand must reflect removed turns")
					require.Less(t, providerBoundPrompt, originalPrompt, "provider_bound demand must reflect removed turns")
				})
			}
		}
	}
}

func TestTurnSelectionResponsesPreviousResponseIDMaterializedHistory(t *testing.T) {
	minRecent := 0
	plugin := turnSelectionContextPlugin(
		&config.ContextTurnSelectionConfig{
			Enabled:        true,
			Strategy:       config.TurnSelectionStrategyRelevance,
			MinRecentTurns: &minRecent,
			Continuity:     config.TurnSelectionContinuityEnabled,
		},
		&config.ContextBudgetConfig{
			MaxTokens:           &config.CompressionTokenLimit{Auto: true},
			ReserveOutputTokens: &config.CompressionTokenLimit{Auto: true},
		},
		nil,
	)
	router, model := turnSelectionTestRouter(
		llmprotocol.OpenAIResponsesV1, 360, 512, tokencount.Cl100kBase, []config.DecisionPlugin{plugin},
	)

	mustRawJSON := func(v any) json.RawMessage {
		b, marshalErr := json.Marshal(v)
		require.NoError(t, marshalErr)
		return b
	}

	// Materialize prior stored conversation turns behind previous_response_id.
	stored := []*responseapi.StoredResponse{
		{
			ID: "resp_1",
			Input: []responseapi.InputItem{{
				Type:    responseapi.ItemTypeMessage,
				Role:    responseapi.RoleUser,
				Content: mustRawJSON("Propose two database migration options for billing."),
			}},
			Output: []responseapi.OutputItem{{
				Type: responseapi.ItemTypeMessage, Role: responseapi.RoleAssistant,
				Content: []responseapi.ContentPart{{Type: responseapi.ContentTypeOutputText, Text: "Option 1: blue-green cutover. Option 2: logical replication."}},
			}},
		},
		{
			ID: "resp_2",
			Input: []responseapi.InputItem{{
				Type:    responseapi.ItemTypeMessage,
				Role:    responseapi.RoleUser,
				Content: mustRawJSON("Tell me a very long weekend weather and travel guide for Portland. " + strings.Repeat("Mild coastal rain and cloudy skies over the river gorge. ", 12)),
			}},
			Output: []responseapi.OutputItem{{
				Type: responseapi.ItemTypeMessage, Role: responseapi.RoleAssistant,
				Content: []responseapi.ContentPart{{Type: responseapi.ContentTypeOutputText, Text: "Pack rain layers for Saturday and Sunday. " + strings.Repeat("Scenic viewpoints may have light mist in the morning. ", 12)}},
			}},
		},
		{
			ID: "resp_3",
			Input: []responseapi.InputItem{{
				Type:    responseapi.ItemTypeMessage,
				Role:    responseapi.RoleUser,
				Content: mustRawJSON("Correction: reject logical replication because standby lacks superuser; switch to blue-green cutover instead."),
			}},
			Output: []responseapi.OutputItem{{
				Type: responseapi.ItemTypeMessage, Role: responseapi.RoleAssistant,
				Content: []responseapi.ContentPart{{Type: responseapi.ContentTypeOutputText, Text: "Understood: logical replication is ruled out; blue-green cutover is active."}},
			}},
		},
	}

	reqBody, err := json.Marshal(map[string]any{
		"model":             model,
		"max_output_tokens": 96,
		"instructions":      "Keep rollout guardrails.",
		"input":             "Continue with the second option and list the rollout steps.",
	})
	require.NoError(t, err)

	ctx := &RequestContext{
		Headers:      map[string]string{},
		RequestID:    "responses-retained-history",
		SourceFormat: llmprotocol.OpenAIResponsesV1,
		ResponseObjectState: &ResponseObjectState{
			PreviousResponseID:      "resp_3",
			ConversationHistory:     stored,
			HasTopLevelInstructions: true,
		},
	}
	// Run directly from request-body decoding with pre-loaded ResponseObjectState
	// by setting up neutral request via prepareProtocolRequest-equivalent steps.
	request, envelope, _, decodeErr := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIResponsesV1, reqBody)
	require.NoError(t, decodeErr)
	attachSemanticRequest(ctx, &request)
	ctx.ProtocolEnvelope = envelope
	ctx.RequestModel = model

	snapshot, err := router.extractRequestSignalSnapshot(ctx)
	require.NoError(t, err)
	require.Len(t, request.Messages, 7, "stored responses should materialize into neutral messages")
	require.Len(t, ctx.OriginalContextHistory.Conversation().Messages, 7)

	prepared, early, err := router.prepareRequestForModelRouting(&request, snapshot.UserContent, ctx)
	require.NoError(t, err)
	require.Nil(t, early)
	require.NotNil(t, ctx.TurnSelectionDiagnostics)
	require.Equal(t, turnselection.OutcomeApplied, ctx.TurnSelectionDiagnostics.Outcome)
	require.Equal(t, 1, ctx.TurnSelectionDiagnostics.RemovedTurns)
	require.Len(t, prepared.Messages, 5)
	require.Len(t, stored, 3, "stored response history objects must remain untouched")

	resp, err := router.handleSpecifiedModelRouting(prepared, model, "", ctx)
	require.NoError(t, err)
	require.NotNil(t, resp.GetRequestBody())
	wire := string(resp.GetRequestBody().GetResponse().GetBodyMutation().GetBody())
	require.Contains(t, wire, "Option 1: blue-green cutover")
	require.Contains(t, wire, "standby lacks superuser")
	require.NotContains(t, wire, "coastal rain")
	require.NotContains(t, wire, "previous_response_id")
}

func TestTurnSelectionPreservesToolAtomicityRAGMemoryAndResetThenCompressOrder(t *testing.T) {
	longToolOutput := strings.Repeat("database index scan plan cost rows execution analysis ", 140)
	request := &llmprotocol.Request{
		Generation: 1,
		Model:      "pipeline-model",
		Messages: []llmprotocol.Message{
			// Turn 0 (IDs 0,1): removed by upstream #3343 TransformReset.
			{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "stale pre-reset topic"}}},
			{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "stale pre-reset reply"}}},
			// Turn 1 (IDs 2,3,4,5,6): relevant parallel tool turn (must stay atomic; tool output compressed downstream).
			{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "inspect database query execution plan"}}},
			{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{
				{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: "sql_plan", Name: "explain_sql", Arguments: `{"table":"orders"}`}},
				{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: "sql_stats", Name: "table_stats", Arguments: `{"table":"orders"}`}},
			}},
			{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{
				CallID: "sql_plan", Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: longToolOutput}},
			}}}},
			{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{
				CallID: "sql_stats", Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "orders rows=1200000 dead_tuples=140"}},
			}}}},
			{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "collected execution plan and table stats"}}},
			// Turn 2 (IDs 7,8): irrelevant chatter to be dropped by #3344 TransformSelectTurns.
			{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "what comedy movie should I watch tonight"}}},
			{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "try a classic road-trip comedy"}}},
			// Turn 3 (ID 9): live turn.
			{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "optimize the database query execution plan on orders"}}},
		},
	}

	minRecent := 0
	decision := &config.Decision{
		Name: "pipeline-decision",
		Plugins: []config.DecisionPlugin{
			turnSelectionContextPlugin(
				&config.ContextTurnSelectionConfig{
					Enabled:        true,
					Strategy:       config.TurnSelectionStrategyRelevance,
					MaxPriorTurns:  1,
					MinRecentTurns: &minRecent,
					FailureMode:    config.ContextCompressionFailureClosed,
				},
				nil,
				&config.ContextCompressConfig{
					Mode: config.ContextCompressionModeAlways,
					Targets: &config.ContextCompressionTargetsConfig{
						ToolOutputs: config.ContextCompressionTargetConfig{
							Mode:         config.ContextCompressionTargetExtractive,
							MinTokens:    40,
							TargetTokens: 80,
						},
					},
					Match:       &config.MatchConfig{Recall: &config.MatchRecall{Method: config.MatchRecallBM25}},
					FailureMode: config.ContextCompressionFailureClosed,
				},
			),
		},
	}
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	ctx := &RequestContext{
		RequestID:           "pipeline-order",
		SemanticRequest:     request,
		VSRSelectedDecision: decision,
		VSRSelectedModel:    "pipeline-model",
		// Reserve and exercise the #3343 preceding reset slot.
		ContextHistorySteps: []contextcompression.TransformationStep{{
			Kind:        contextcompression.TransformReset,
			Enabled:     true,
			FailureMode: contextcompression.FailureClosed,
			Propose: func(context.Context, contextcompression.TransformationView) (contextcompression.TransformationEdits, error) {
				return contextcompression.TransformationEdits{RemoveMessages: []int{0, 1}}, nil
			},
		}},
	}
	captureOriginalContextHistory(ctx)

	// Simulate RAG + Memory context injection after OriginalContextHistory capture.
	request.Messages = append(request.Messages,
		llmprotocol.Message{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: "rag_doc_1", Name: ragContextToolName, Arguments: "{}"}}}},
		llmprotocol.Message{Role: llmprotocol.RoleTool, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: "rag_doc_1", Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "RAG guideline: prefer partial indexes"}}}}}},
	)
	ctx.RAGToolCallIDs = map[string]struct{}{"rag_doc_1": {}}
	request.Messages = append(request.Messages, memoryExchange("memory_fact_1", "User manages billing Postgres cluster")...)
	ctx.MemoryToolCallIDs = map[string]struct{}{"memory_fact_1": {}}

	err := router.applyContextTransformationPlan(ctx, request)
	require.NoError(t, err)

	receipts := ctx.ContextRequestIR.Transformations.Receipts()
	require.Len(t, receipts, 3)
	require.Equal(t, contextcompression.TransformReset, receipts[0].Kind)
	require.Equal(t, contextcompression.TransformationApplied, receipts[0].Status)
	require.Equal(t, contextcompression.TransformSelectTurns, receipts[1].Kind)
	require.Equal(t, contextcompression.TransformationApplied, receipts[1].Status)
	require.Equal(t, contextcompression.TransformCompress, receipts[2].Kind)
	require.Equal(t, contextcompression.TransformationApplied, receipts[2].Status)

	require.NotNil(t, ctx.TurnSelectionDiagnostics)
	require.Equal(t, turnselection.OutcomeApplied, ctx.TurnSelectionDiagnostics.Outcome)
	require.Equal(t, 1, ctx.TurnSelectionDiagnostics.RemovedTurns)
	require.Equal(t, 2, ctx.TurnSelectionDiagnostics.RemovedMessages)
	require.Len(t, ctx.ContextRequestIR.OriginalHistory().Messages, 10, "OriginalContextHistory must remain pre-enrichment and pre-selection")

	// Verify survivors: parallel tool calls/results intact, RAG & Memory intact,
	// stale reset turn and movie chatter removed, and sql_plan output compressed.
	raw, marshalErr := json.Marshal(request.Messages)
	require.NoError(t, marshalErr)
	text := string(raw)
	require.NotContains(t, text, "stale pre-reset")
	require.NotContains(t, text, "comedy movie")
	require.Contains(t, text, "sql_plan")
	require.Contains(t, text, "sql_stats")
	require.Contains(t, text, "dead_tuples=140")
	require.Contains(t, text, "RAG guideline: prefer partial indexes")
	require.Contains(t, text, "User manages billing Postgres cluster")
	require.Less(t, len(request.Messages[2].Content[0].ToolResult.Content[0].Text), len(longToolOutput))
}

func TestTurnSelectionAdmissionCoordinationPrefersNativeFitAndDefersOnlyWhenAllExceed(t *testing.T) {
	makeRouter := func(models map[string]config.ModelParams, decisionRefs []config.ModelRef, selectTurns *config.ContextTurnSelectionConfig) *OpenAIRouter {
		cfg := &config.RouterConfig{
			BackendModels: config.BackendModels{
				DefaultModel: decisionRefs[0].Model,
				ModelConfig:  models,
				VLLMEndpoints: []config.VLLMEndpoint{{
					Name: "backend", Address: "127.0.0.1", Port: 8000, ProviderProfileName: "provider",
				}},
				ProviderProfiles: map[string]config.ProviderProfile{
					"provider": {Type: "openai", BaseURL: "http://127.0.0.1:8000/v1"},
				},
			},
			IntelligentRouting: config.IntelligentRouting{
				Decisions: []config.Decision{{
					Name:      "budget-route",
					ModelRefs: decisionRefs,
					Plugins: []config.DecisionPlugin{
						turnSelectionContextPlugin(
							selectTurns,
							&config.ContextBudgetConfig{
								MaxTokens:           &config.CompressionTokenLimit{Auto: true},
								ReserveOutputTokens: &config.CompressionTokenLimit{Auto: true},
							},
							nil,
						),
					},
				}},
			},
		}
		return &OpenAIRouter{Config: cfg, CredentialResolver: newTestCredentialResolver(cfg)}
	}

	buildLongMultiTurn := func() *llmprotocol.Request {
		return &llmprotocol.Request{
			Generation: 1,
			Model:      "vllm-sr/auto",
			Sampling:   llmprotocol.Sampling{MaxOutputTokens: llmprotocol.Int64(64)},
			Messages: []llmprotocol.Message{
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Old unrelated topic: " + strings.Repeat("verbose unrelated travel story text ", 80)}}},
				{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Reply: " + strings.Repeat("verbose unrelated travel reply text ", 80)}}},
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Short live engineering question."}}},
			},
		}
	}

	minRecentZero := 0

	t.Run("prefers_native_large_model_without_deferral", func(t *testing.T) {
		router := makeRouter(
			map[string]config.ModelParams{
				"small": {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 256, MaxOutputTokens: 128, Tokenizer: tokencount.Cl100kBase},
				"large": {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 8192, MaxOutputTokens: 512, Tokenizer: tokencount.Cl100kBase},
			},
			[]config.ModelRef{{Model: "small"}, {Model: "large"}},
			&config.ContextTurnSelectionConfig{Enabled: true, MinRecentTurns: &minRecentZero},
		)
		dec := &router.Config.Decisions[0]
		req := buildLongMultiTurn()
		ctx := &RequestContext{
			RequestID:            "prefer-large",
			SemanticRequest:      req,
			VSRSelectedDecision:  dec,
			VSRContextTokenCount: llmprotocol.EstimateInput(req).Tokens,
		}
		eligible, err := router.contextEligibleDecisionModelRefs(dec.ModelRefs, dec.Name, ctx.VSRContextTokenCount, 1, ctx)
		require.NoError(t, err)
		require.Len(t, eligible, 1)
		require.Equal(t, "large", eligible[0].Model)
		require.False(t, ctx.isTurnSelectionDeferred("large"))
		require.True(t, decisionMayShrinkPrompt(dec))
	})

	t.Run("defers_when_all_candidates_exceed_then_trims_and_admits", func(t *testing.T) {
		router := makeRouter(
			map[string]config.ModelParams{
				"small": {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 256, MaxOutputTokens: 128, Tokenizer: tokencount.Cl100kBase},
			},
			[]config.ModelRef{{Model: "small"}},
			&config.ContextTurnSelectionConfig{Enabled: true, MinRecentTurns: &minRecentZero},
		)
		dec := &router.Config.Decisions[0]
		req := buildLongMultiTurn()
		ctx := &RequestContext{
			Headers:              map[string]string{},
			RequestID:            "defer-then-trim",
			SourceFormat:         llmprotocol.OpenAIChatV1,
			SemanticRequest:      req,
			VSRSelectedDecision:  dec,
			VSRContextTokenCount: llmprotocol.EstimateInput(req).Tokens,
		}
		eligible, err := router.contextEligibleDecisionModelRefs(dec.ModelRefs, dec.Name, ctx.VSRContextTokenCount, 1, ctx)
		require.NoError(t, err)
		require.Len(t, eligible, 1)
		require.Equal(t, "small", eligible[0].Model)
		require.True(t, ctx.isTurnSelectionDeferred("small"))

		ctx.VSRSelectedModel = "small"
		ctx.PluginBackendModel = "small"
		prepared, early, prepErr := router.prepareRequestForModelRouting(req, "Short live engineering question.", ctx)
		require.NoError(t, prepErr)
		require.Nil(t, early)
		require.NotNil(t, ctx.TurnSelectionDiagnostics)
		require.Equal(t, turnselection.OutcomeApplied, ctx.TurnSelectionDiagnostics.Outcome)
		require.Equal(t, 1, ctx.TurnSelectionDiagnostics.RemovedTurns)

		dispatch, err := router.prepareProviderDispatch(prepared, "small", dec.Name, false, ctx)
		require.NoError(t, err)
		resp := router.buildProviderDispatchResponse(dispatch, ctx)
		finalized, err := router.finalizeProviderDispatchResponse(dispatch, resp, ctx)
		require.NoError(t, err)
		require.NotNil(t, finalized.GetRequestBody(), "trimmed request should pass final admission")
	})

	t.Run("final_admission_still_refuses_when_protected_live_turn_exceeds_window", func(t *testing.T) {
		router := makeRouter(
			map[string]config.ModelParams{
				"tiny": {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 160, MaxOutputTokens: 64, Tokenizer: tokencount.Cl100kBase},
			},
			[]config.ModelRef{{Model: "tiny"}},
			&config.ContextTurnSelectionConfig{
				Enabled:        true,
				MinRecentTurns: &minRecentZero,
				ConflictPolicy: config.TurnSelectionConflictDropEligible,
				FailureMode:    config.ContextCompressionFailureOpen,
			},
		)
		dec := &router.Config.Decisions[0]
		req := &llmprotocol.Request{
			Generation: 1,
			Model:      "vllm-sr/auto",
			Sampling:   llmprotocol.Sampling{MaxOutputTokens: llmprotocol.Int64(64)},
			Messages: []llmprotocol.Message{
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Old history turn"}}},
				{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Old reply"}}},
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: strings.Repeat("Protected live user prompt that alone exceeds tiny model window ", 40)}}},
			},
		}
		ctx := &RequestContext{
			Headers:              map[string]string{},
			RequestID:            "protected-overflow-refusal",
			SourceFormat:         llmprotocol.OpenAIChatV1,
			SemanticRequest:      req,
			VSRSelectedDecision:  dec,
			VSRSelectedModel:     "tiny",
			PluginBackendModel:   "tiny",
			VSRContextTokenCount: llmprotocol.EstimateInput(req).Tokens,
		}
		_, early, prepErr := router.prepareRequestForModelRouting(req, "live", ctx)
		require.NoError(t, prepErr)
		require.Nil(t, early)
		require.Equal(t, turnselection.BudgetProtectedOverflow, ctx.TurnSelectionDiagnostics.BudgetStatus)

		dispatch, err := router.prepareProviderDispatch(req, "tiny", dec.Name, false, ctx)
		require.NoError(t, err)
		resp := router.buildProviderDispatchResponse(dispatch, ctx)
		finalized, err := router.finalizeProviderDispatchResponse(dispatch, resp, ctx)
		require.NoError(t, err)
		require.NotNil(t, finalized.GetImmediateResponse(), "final admission must still refuse overflowing protected live turn")
		require.EqualValues(t, http.StatusBadRequest, finalized.GetImmediateResponse().GetStatus().GetCode())
	})
}

func TestTurnSelectionConservativeFallbacksAndFailureModes(t *testing.T) {
	t.Run("media_request_uses_neutral_fallback_and_pins_multimodal_turn", func(t *testing.T) {
		minRecentZero := 0
		plugin := turnSelectionContextPlugin(
			&config.ContextTurnSelectionConfig{
				Enabled:        true,
				MaxPriorTurns:  1,
				MinRecentTurns: &minRecentZero,
			},
			nil, nil,
		)
		router, model := turnSelectionTestRouter(llmprotocol.OpenAIChatV1, 32768, 512, tokencount.Cl100kBase, []config.DecisionPlugin{plugin})
		req := &llmprotocol.Request{
			Generation: 1,
			Model:      model,
			Messages: []llmprotocol.Message{
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{
					{Kind: llmprotocol.ContentText, Text: "Look at this architecture diagram."},
					{Kind: llmprotocol.ContentImage, URL: "https://example.invalid/diagram.png"},
				}},
				{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Diagram analyzed."}}},
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Unrelated lunch chat."}}},
				{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Had pasta."}}},
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Database latency checklist."}}},
				{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Check indexes and pool size."}}},
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Expand the database latency checklist."}}},
			},
		}
		ctx := &RequestContext{
			Headers:         map[string]string{},
			RequestID:       "media-fallback",
			SemanticRequest: req,
			RequestModel:    model,
		}
		err := router.applyContextTransformationPlan(ctx, req)
		require.NoError(t, err)
		require.NotNil(t, ctx.TurnSelectionDiagnostics)
		require.Equal(t, turnselection.OutcomeApplied, ctx.TurnSelectionDiagnostics.Outcome)
		require.Equal(t, turnSelectionCounterNeutral, ctx.TurnSelectionDiagnostics.TokenCounterSource)
		require.GreaterOrEqual(t, ctx.TurnSelectionDiagnostics.FixedOverheadTokens, llmprotocol.InputImageTokens)
		require.Equal(t, 1, ctx.TurnSelectionDiagnostics.RemovedTurns)
		// Multimodal turn must survive (pinned), database turn survives (relevant), lunch turn dropped.
		raw, marshalErr := json.Marshal(req.Messages)
		require.NoError(t, marshalErr)
		require.Contains(t, string(raw), "diagram.png")
		require.Contains(t, string(raw), "Database latency checklist")
		require.NotContains(t, string(raw), "lunch chat")
	})

	t.Run("missing_model_window_without_explicit_bounds_skips_safely", func(t *testing.T) {
		plugin := turnSelectionContextPlugin(
			&config.ContextTurnSelectionConfig{Enabled: true},
			&config.ContextBudgetConfig{MaxTokens: &config.CompressionTokenLimit{Auto: true}},
			nil,
		)
		router, model := turnSelectionTestRouter(llmprotocol.OpenAIChatV1, 0, 0, tokencount.Cl100kBase, []config.DecisionPlugin{plugin})
		req := &llmprotocol.Request{
			Generation: 1,
			Model:      model,
			Messages: []llmprotocol.Message{
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Turn 1"}}},
				{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Reply 1"}}},
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Live turn"}}},
			},
		}
		ctx := &RequestContext{Headers: map[string]string{}, RequestID: "unbounded", SemanticRequest: req, RequestModel: model}
		require.NoError(t, router.applyContextTransformationPlan(ctx, req))
		require.NotNil(t, ctx.TurnSelectionDiagnostics)
		require.Equal(t, turnselection.OutcomeSkipped, ctx.TurnSelectionDiagnostics.Outcome)
		require.Equal(t, turnselection.ReasonUnboundedPolicy, ctx.TurnSelectionDiagnostics.Reason)
		require.Len(t, req.Messages, 3)
	})

	t.Run("fail_open_vs_fail_closed_budget_conflict_and_scan_limit", func(t *testing.T) {
		makeTightRequest := func(model string) *llmprotocol.Request {
			return &llmprotocol.Request{
				Generation: 1,
				Model:      model,
				Messages: []llmprotocol.Message{
					{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Prior turn text"}}},
					{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Prior reply text"}}},
					{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: strings.Repeat("Oversized live prompt ", 30)}}},
				},
			}
		}

		// fail_open: preserves unmodified request and records OutcomeFailed diagnostic.
		openPlugin := turnSelectionContextPlugin(
			&config.ContextTurnSelectionConfig{
				Enabled:        true,
				ConflictPolicy: config.TurnSelectionConflictStrict,
				FailureMode:    config.ContextCompressionFailureOpen,
			},
			&config.ContextBudgetConfig{MaxTokens: &config.CompressionTokenLimit{Value: 20}},
			nil,
		)
		openRouter, model := turnSelectionTestRouter(llmprotocol.OpenAIChatV1, 8192, 512, tokencount.Cl100kBase, []config.DecisionPlugin{openPlugin})
		openReq := makeTightRequest(model)
		openCtx := &RequestContext{Headers: map[string]string{}, RequestID: "fail-open", SemanticRequest: openReq, RequestModel: model}
		_, early, err := openRouter.prepareRequestForModelRouting(openReq, "live", openCtx)
		require.NoError(t, err)
		require.Nil(t, early)
		require.Len(t, openReq.Messages, 3)
		require.Equal(t, turnselection.OutcomeFailed, openCtx.TurnSelectionDiagnostics.Outcome)
		require.Equal(t, turnselection.ReasonBudgetUnsatisfiable, openCtx.TurnSelectionDiagnostics.Reason)

		// fail_closed on budget conflict: returns HTTP 400 (context_length_exceeded) and releases inflight token.
		closedBudgetPlugin := turnSelectionContextPlugin(
			&config.ContextTurnSelectionConfig{
				Enabled:        true,
				ConflictPolicy: config.TurnSelectionConflictStrict,
				FailureMode:    config.ContextCompressionFailureClosed,
			},
			&config.ContextBudgetConfig{MaxTokens: &config.CompressionTokenLimit{Value: 20}},
			nil,
		)
		closedRouter, _ := turnSelectionTestRouter(llmprotocol.OpenAIChatV1, 8192, 512, tokencount.Cl100kBase, []config.DecisionPlugin{closedBudgetPlugin})
		closedReq := makeTightRequest(model)
		tok := inflight.Begin(model)
		closedCtx := &RequestContext{
			Headers:         map[string]string{},
			RequestID:       "fail-closed-budget",
			SourceFormat:    llmprotocol.OpenAIChatV1,
			SemanticRequest: closedReq,
			RequestModel:    model,
			InflightModel:   model,
			InflightToken:   tok,
		}
		_, early, err = closedRouter.prepareRequestForModelRouting(closedReq, "live", closedCtx)
		require.NoError(t, err)
		require.NotNil(t, early)
		require.NotNil(t, early.GetImmediateResponse())
		require.EqualValues(t, http.StatusBadRequest, early.GetImmediateResponse().GetStatus().GetCode())
		require.Zero(t, closedCtx.InflightToken, "inflight token must be released on fail_closed rejection")

		// fail_closed on scan limit: returns HTTP 500 and releases inflight token.
		closedScanPlugin := turnSelectionContextPlugin(
			&config.ContextTurnSelectionConfig{
				Enabled:     true,
				FailureMode: config.ContextCompressionFailureClosed,
				Scoring:     &config.ContextTurnSelectionScoringConfig{MaxHistoryTurns: 1},
			},
			&config.ContextBudgetConfig{MaxTokens: &config.CompressionTokenLimit{Value: 500}},
			nil,
		)
		scanRouter, _ := turnSelectionTestRouter(llmprotocol.OpenAIChatV1, 8192, 512, tokencount.Cl100kBase, []config.DecisionPlugin{closedScanPlugin})
		scanReq := makeTightRequest(model)
		tok2 := inflight.Begin(model)
		scanCtx := &RequestContext{
			Headers:         map[string]string{},
			RequestID:       "fail-closed-scan",
			SourceFormat:    llmprotocol.OpenAIChatV1,
			SemanticRequest: scanReq,
			RequestModel:    model,
			InflightModel:   model,
			InflightToken:   tok2,
		}
		_, early, err = scanRouter.prepareRequestForModelRouting(scanReq, "live", scanCtx)
		require.NoError(t, err)
		require.NotNil(t, early)
		require.NotNil(t, early.GetImmediateResponse())
		require.EqualValues(t, http.StatusInternalServerError, early.GetImmediateResponse().GetStatus().GetCode())
		require.Zero(t, scanCtx.InflightToken)
		require.Equal(t, turnselection.ReasonScanLimitExceeded, scanCtx.TurnSelectionDiagnostics.Reason)
	})
}

func TestTurnSelectionAnthropicToolLoopAtomicityUnderBudget(t *testing.T) {
	minRecentZero := 0
	plugin := turnSelectionContextPlugin(
		&config.ContextTurnSelectionConfig{
			Enabled:        true,
			Strategy:       config.TurnSelectionStrategyRelevance,
			MinRecentTurns: &minRecentZero,
		},
		&config.ContextBudgetConfig{
			MaxTokens:           &config.CompressionTokenLimit{Auto: true},
			ReserveOutputTokens: &config.CompressionTokenLimit{Auto: true},
		},
		nil,
	)
	router, model := turnSelectionTestRouter(llmprotocol.AnthropicMessagesV1, 340, 512, tokencount.Cl100kBase, []config.DecisionPlugin{plugin})
	body, err := json.Marshal(map[string]any{
		"model":      model,
		"max_tokens": 96,
		"system":     "Keep database tool history intact.",
		"messages": []map[string]any{
			{"role": "user", "content": "Inspect database CPU and RAM metrics."},
			{"role": "assistant", "content": []map[string]any{
				{"type": "tool_use", "id": "toolu_cpu", "name": "get_cpu", "input": map[string]any{"cluster": "billing"}},
				{"type": "tool_use", "id": "toolu_ram", "name": "get_ram", "input": map[string]any{"cluster": "billing"}},
			}},
			{"role": "user", "content": []map[string]any{
				{"type": "tool_result", "tool_use_id": "toolu_cpu", "content": "cpu=42%"},
				{"type": "tool_result", "tool_use_id": "toolu_ram", "content": "ram=2.4GB"},
			}},
			{"role": "assistant", "content": "Collected database CPU and RAM metrics."},
			{"role": "user", "content": "Tell me an unrelated travel itinerary. " + strings.Repeat("Walking tour through museums parks cafes and riverfront bridges. ", 12)},
			{"role": "assistant", "content": "Here is a travel itinerary. " + strings.Repeat("Start early at the plaza then visit the gardens and market. ", 12)},
			{"role": "user", "content": "Summarize the database CPU and RAM metrics."},
		},
	})
	require.NoError(t, err)

	ctx := &RequestContext{Headers: map[string]string{}, RequestID: "anthropic-tool-loop", SourceFormat: llmprotocol.AnthropicMessagesV1}
	resp, err := router.HandleRequestBody(&ext_proc.ProcessingRequest_RequestBody{
		RequestBody: &ext_proc.HttpBody{Body: body},
	}, ctx)
	require.NoError(t, err)
	require.NotNil(t, resp.GetRequestBody())
	wireBytes := resp.GetRequestBody().GetResponse().GetBodyMutation().GetBody()
	wire := string(wireBytes)
	require.Contains(t, wire, "toolu_cpu")
	require.Contains(t, wire, "toolu_ram")
	require.Contains(t, wire, "cpu=42%")
	require.Contains(t, wire, "ram=2.4GB")
	require.NotContains(t, wire, "travel itinerary")
	_, _, _, decodeErr := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1, wireBytes)
	require.NoError(t, decodeErr)
	require.Equal(t, turnselection.OutcomeApplied, ctx.TurnSelectionDiagnostics.Outcome)
	require.Equal(t, 1, ctx.TurnSelectionDiagnostics.RemovedTurns)
}

func TestTurnSelectionModelBudgetMarginsAndIdentityLookup(t *testing.T) {
	t.Run("unknown_or_media_counter_uses_conservative_proxy_margin", func(t *testing.T) {
		router, model := turnSelectionTestRouter(llmprotocol.OpenAIChatV1, 1000, 200, tokencount.Cl100kBase, nil)
		req := &llmprotocol.Request{
			Model:    model,
			Sampling: llmprotocol.Sampling{MaxOutputTokens: llmprotocol.Int64(100)},
		}

		exactBudget := router.turnSelectionModelBudget(nil, req, model, contextCountExact)
		proxyBudget := router.turnSelectionModelBudget(nil, req, model, contextCountProxy)
		fallbackBudget := router.turnSelectionModelBudget(nil, req, model, "")

		wantExact := int(1000.0 * (1.0 - router.Config.ContextWindow.EffectiveMargin()))
		wantProxy := int(1000.0 * (1.0 - router.Config.ContextWindow.EffectiveProxyMargin()))
		require.Equal(t, wantExact, exactBudget.Capabilities.ContextWindow)
		require.Equal(t, wantProxy, proxyBudget.Capabilities.ContextWindow)
		require.Equal(t, wantProxy, fallbackBudget.Capabilities.ContextWindow,
			"non-exact / media fallback counters must use conservative proxy margin matching r.contextMargin")
	})

	t.Run("resolves_lora_adapter_and_unique_external_model_id", func(t *testing.T) {
		router, baseModel := turnSelectionTestRouter(llmprotocol.OpenAIChatV1, 2048, 256, tokencount.Cl100kBase, nil)
		params := router.Config.ModelConfig[baseModel]
		params.ExternalModelIDs = map[string]string{"openai": "provider/ext-alias", "shared": "provider/shared-alias"}
		router.Config.ModelConfig[baseModel] = params
		router.Config.ModelConfig["other-model"] = config.ModelParams{
			ContextWindowSize: 4096,
			MaxOutputTokens:   512,
			ExternalModelIDs:  map[string]string{"shared": "provider/shared-alias"},
		}

		decision := &config.Decision{
			Name: "lora-route",
			ModelRefs: []config.ModelRef{
				{Model: baseModel, LoRAName: "billing-lora"},
			},
		}
		req := &llmprotocol.Request{Model: "billing-lora"}

		// LoRA resolved from decision.ModelRefs even without VSRSelectedCandidate.
		loraCtx := &RequestContext{
			VSRSelectedModel:    "billing-lora",
			VSRSelectedDecision: decision,
		}
		require.Equal(t, baseModel, router.turnSelectionTargetModel(loraCtx, req))
		loraBudget := router.turnSelectionModelBudget(loraCtx, req, "billing-lora", contextCountExact)
		wantWindow := int(2048.0 * (1.0 - router.Config.ContextWindow.EffectiveMargin()))
		require.Equal(t, wantWindow, loraBudget.Capabilities.ContextWindow)
		require.Equal(t, 256, loraBudget.Capabilities.MaxOutputTokens)

		// Unique ExternalModelID resolves both canonical tokenizer target and budget.
		aliasReq := &llmprotocol.Request{
			Model: "provider/ext-alias",
			Messages: []llmprotocol.Message{
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Hello"}}},
			},
		}
		aliasCtx := &RequestContext{RequestModel: "provider/ext-alias"}
		canonical := router.turnSelectionTargetModel(aliasCtx, aliasReq)
		require.Equal(t, baseModel, canonical)
		_, kind := router.newTurnSelectionCostEstimator(context.Background(), aliasCtx, aliasReq, canonical)
		require.Equal(t, contextCountExact, kind)
		aliasBudget := router.turnSelectionModelBudget(aliasCtx, aliasReq, "provider/ext-alias", contextCountExact)
		require.Equal(t, wantWindow, aliasBudget.Capabilities.ContextWindow)

		// Ambiguous ExternalModelID shared across two entries must not guess.
		ambigCtx := &RequestContext{RequestModel: "provider/shared-alias"}
		require.Equal(t, "provider/shared-alias", router.turnSelectionTargetModel(ambigCtx, &llmprotocol.Request{Model: "provider/shared-alias"}))
		ambigBudget := router.turnSelectionModelBudget(ambigCtx, nil, "provider/shared-alias", contextCountExact)
		require.Zero(t, ambigBudget.Capabilities.ContextWindow)
	})
}

func TestTurnSelectionMixedFailureCandidatePoolDeferral(t *testing.T) {
	minRecentZero := 0
	selectPlugin := turnSelectionContextPlugin(
		&config.ContextTurnSelectionConfig{Enabled: true, MinRecentTurns: &minRecentZero},
		&config.ContextBudgetConfig{
			MaxTokens:           &config.CompressionTokenLimit{Auto: true},
			ReserveOutputTokens: &config.CompressionTokenLimit{Auto: true},
		},
		nil,
	)

	makeRouter := func(
		requirements *config.CandidateRequirements,
		models map[string]config.ModelParams,
		decision config.Decision,
	) *OpenAIRouter {
		cfg := &config.RouterConfig{
			BackendModels: config.BackendModels{
				DefaultModel: "narrow-capable",
				ModelConfig:  models,
				VLLMEndpoints: []config.VLLMEndpoint{{
					Name: "backend", Address: "127.0.0.1", Port: 8000, ProviderProfileName: "provider",
				}},
				ProviderProfiles: map[string]config.ProviderProfile{
					"provider": {Type: "openai", BaseURL: "http://127.0.0.1:8000/v1"},
				},
			},
			IntelligentRouting: config.IntelligentRouting{
				CandidateRequirements: requirements,
				Decisions:             []config.Decision{decision},
			},
		}
		return &OpenAIRouter{Config: cfg, CredentialResolver: newTestCredentialResolver(cfg)}
	}

	buildLongToolRequest := func(maxOutput int64) *llmprotocol.Request {
		return &llmprotocol.Request{
			Generation: 1,
			Model:      "vllm-sr/auto",
			Sampling:   llmprotocol.Sampling{MaxOutputTokens: llmprotocol.Int64(maxOutput)},
			Tools: []llmprotocol.Tool{{
				Name:        "lookup_billing",
				InputSchema: json.RawMessage(`{"type":"object","properties":{"id":{"type":"string"}}}`),
			}},
			Messages: []llmprotocol.Message{
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Old chatter: " + strings.Repeat("verbose unrelated gardening notes ", 90)}}},
				{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Old reply: " + strings.Repeat("verbose unrelated gardening reply ", 90)}}},
				{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Look up invoice 42."}}},
			},
		}
	}

	strictReqs := &config.CandidateRequirements{
		Capabilities: config.CandidateCapabilitiesDeclared,
		Context:      config.CandidateContextKnownLimits,
	}

	t.Run("strict_wide_lacks_tools_defers_narrow_capable", func(t *testing.T) {
		router := makeRouter(
			strictReqs,
			map[string]config.ModelParams{
				"wide-no-tools":  {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 8192, MaxOutputTokens: 512, Capabilities: []string{"text"}, Tokenizer: tokencount.Cl100kBase},
				"narrow-capable": {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 300, MaxOutputTokens: 128, Capabilities: []string{"text", "tools"}, Tokenizer: tokencount.Cl100kBase},
			},
			config.Decision{
				Name:      "mixed-tools",
				ModelRefs: []config.ModelRef{{Model: "wide-no-tools"}, {Model: "narrow-capable"}},
				Plugins:   []config.DecisionPlugin{selectPlugin},
			},
		)
		dec := &router.Config.Decisions[0]
		req := buildLongToolRequest(64)
		ctx := &RequestContext{
			RequestID:            "strict-wide-no-tools",
			SemanticRequest:      req,
			VSRSelectedDecision:  dec,
			VSRContextTokenCount: llmprotocol.EstimateInput(req).Tokens,
		}
		eligible, err := router.decisionEligibleModelRefs(dec, ctx)
		require.NoError(t, err)
		require.Len(t, eligible, 1)
		require.Equal(t, "narrow-capable", eligible[0].Model)
		require.True(t, ctx.isTurnSelectionDeferred("narrow-capable"))
		require.False(t, ctx.isTurnSelectionDeferred("wide-no-tools"))
	})

	t.Run("strict_wide_max_output_exceeded_defers_narrow_capable", func(t *testing.T) {
		router := makeRouter(
			strictReqs,
			map[string]config.ModelParams{
				"wide-small-out": {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 8192, MaxOutputTokens: 128, Capabilities: []string{"text", "tools"}, Tokenizer: tokencount.Cl100kBase},
				"narrow-capable": {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 600, MaxOutputTokens: 512, Capabilities: []string{"text", "tools"}, Tokenizer: tokencount.Cl100kBase},
			},
			config.Decision{
				Name:      "mixed-max-output",
				ModelRefs: []config.ModelRef{{Model: "wide-small-out"}, {Model: "narrow-capable"}},
				Plugins:   []config.DecisionPlugin{selectPlugin},
			},
		)
		dec := &router.Config.Decisions[0]
		req := buildLongToolRequest(400)
		ctx := &RequestContext{
			RequestID:            "strict-wide-small-out",
			SemanticRequest:      req,
			VSRSelectedDecision:  dec,
			VSRContextTokenCount: llmprotocol.EstimateInput(req).Tokens,
		}
		eligible, err := router.decisionEligibleModelRefs(dec, ctx)
		require.NoError(t, err)
		require.Len(t, eligible, 1)
		require.Equal(t, "narrow-capable", eligible[0].Model)
		require.True(t, ctx.isTurnSelectionDeferred("narrow-capable"))
		require.False(t, ctx.isTurnSelectionDeferred("wide-small-out"))
	})

	t.Run("strict_all_incapable_or_output_exceeded_never_defers", func(t *testing.T) {
		router := makeRouter(
			strictReqs,
			map[string]config.ModelParams{
				"wide-no-tools":   {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 8192, MaxOutputTokens: 512, Capabilities: []string{"text"}, Tokenizer: tokencount.Cl100kBase},
				"narrow-no-tools": {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 300, MaxOutputTokens: 128, Capabilities: []string{"text"}, Tokenizer: tokencount.Cl100kBase},
			},
			config.Decision{
				Name:      "all-incapable",
				ModelRefs: []config.ModelRef{{Model: "wide-no-tools"}, {Model: "narrow-no-tools"}},
				Plugins:   []config.DecisionPlugin{selectPlugin},
			},
		)
		dec := &router.Config.Decisions[0]
		req := buildLongToolRequest(64)
		ctx := &RequestContext{
			RequestID:            "strict-all-incapable",
			SemanticRequest:      req,
			VSRSelectedDecision:  dec,
			VSRContextTokenCount: llmprotocol.EstimateInput(req).Tokens,
		}
		eligible, err := router.decisionEligibleModelRefs(dec, ctx)
		require.Nil(t, eligible)
		require.ErrorIs(t, err, selection.ErrNoEligibleCandidates)
		require.False(t, ctx.isTurnSelectionDeferred("wide-no-tools"))
		require.False(t, ctx.isTurnSelectionDeferred("narrow-no-tools"))

		outRouter := makeRouter(
			strictReqs,
			map[string]config.ModelParams{
				"wide-small-out":   {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 8192, MaxOutputTokens: 128, Capabilities: []string{"text", "tools"}, Tokenizer: tokencount.Cl100kBase},
				"narrow-small-out": {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 300, MaxOutputTokens: 128, Capabilities: []string{"text", "tools"}, Tokenizer: tokencount.Cl100kBase},
			},
			config.Decision{
				Name:      "all-small-output",
				ModelRefs: []config.ModelRef{{Model: "wide-small-out"}, {Model: "narrow-small-out"}},
				Plugins:   []config.DecisionPlugin{selectPlugin},
			},
		)
		outDec := &outRouter.Config.Decisions[0]
		outReq := buildLongToolRequest(400)
		outCtx := &RequestContext{
			RequestID:            "strict-all-small-out",
			SemanticRequest:      outReq,
			VSRSelectedDecision:  outDec,
			VSRContextTokenCount: llmprotocol.EstimateInput(outReq).Tokens,
		}
		eligible, err = outRouter.decisionEligibleModelRefs(outDec, outCtx)
		require.Nil(t, eligible)
		var budgetErr *selection.RequestBudgetError
		require.ErrorAs(t, err, &budgetErr)
		require.Equal(t, "max_output_tokens_exceeded", budgetErr.Code)
		require.False(t, outCtx.isTurnSelectionDeferred("wide-small-out"))
		require.False(t, outCtx.isTurnSelectionDeferred("narrow-small-out"))
	})

	t.Run("non_strict_wide_incapable_fits_window_still_defers_narrow_capable", func(t *testing.T) {
		router := makeRouter(
			nil,
			map[string]config.ModelParams{
				"wide-tool-cap":  {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 8192, MaxOutputTokens: 512, MaxTools: 1, Tokenizer: tokencount.Cl100kBase},
				"narrow-capable": {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 300, MaxOutputTokens: 128, Tokenizer: tokencount.Cl100kBase},
			},
			config.Decision{
				Name:      "non-strict-mixed",
				ModelRefs: []config.ModelRef{{Model: "wide-tool-cap"}, {Model: "narrow-capable"}},
				Plugins:   []config.DecisionPlugin{selectPlugin},
			},
		)
		dec := &router.Config.Decisions[0]
		req := buildLongToolRequest(64)
		req.Tools = append(req.Tools, llmprotocol.Tool{
			Name:        "lookup_quota",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"account":{"type":"string"}}}`),
		})
		ctx := &RequestContext{
			RequestID:            "non-strict-mixed",
			SemanticRequest:      req,
			VSRSelectedDecision:  dec,
			VSRContextTokenCount: llmprotocol.EstimateInput(req).Tokens,
		}
		eligible, err := router.decisionEligibleModelRefs(dec, ctx)
		require.NoError(t, err)
		require.True(t, ctx.isTurnSelectionDeferred("narrow-capable"))
		require.False(t, ctx.isTurnSelectionDeferred("wide-tool-cap"))

		filtered, err := router.capabilityEligibleSelectionContext(&selection.SelectionContext{
			Query:           "Look up invoice 42.",
			DecisionName:    dec.Name,
			CandidateModels: eligible,
		}, dec.Algorithm, ctx)
		require.NoError(t, err)
		require.Len(t, filtered.CandidateModels, 1)
		require.Equal(t, "narrow-capable", filtered.CandidateModels[0].Model)
	})

	t.Run("route_action_skips_incapable_destination_and_defers_capable_fallback", func(t *testing.T) {
		// Strict route action: destination lacks tools, fallback exceeds input budget -> defers fallback.
		strictRouter := makeRouter(
			strictReqs,
			map[string]config.ModelParams{
				"wide-no-tools":  {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 8192, MaxOutputTokens: 512, Capabilities: []string{"text"}, Tokenizer: tokencount.Cl100kBase},
				"narrow-capable": {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 300, MaxOutputTokens: 128, Capabilities: []string{"text", "tools"}, Tokenizer: tokencount.Cl100kBase},
			},
			config.Decision{
				Name:      "strict-route-action",
				Action:    &config.DecisionAction{Type: config.DecisionActionRoute, Destination: "wide-no-tools"},
				ModelRefs: []config.ModelRef{{Model: "narrow-capable"}},
				Plugins:   []config.DecisionPlugin{selectPlugin},
			},
		)
		dec := &strictRouter.Config.Decisions[0]
		req := buildLongToolRequest(64)
		ctx := &RequestContext{
			RequestID:            "strict-route-action",
			SemanticRequest:      req,
			VSRSelectedDecision:  dec,
			VSRContextTokenCount: llmprotocol.EstimateInput(req).Tokens,
		}
		dest, terminal, err := strictRouter.decisionRouteActionDestination(dec, ctx)
		require.NoError(t, err)
		require.True(t, terminal)
		require.Equal(t, "narrow-capable", dest)
		require.True(t, ctx.isTurnSelectionDeferred("narrow-capable"))

		// Non-strict route action: all candidates exceed window -> defers capable destination cleanly.
		nonStrictRouter := makeRouter(
			nil,
			map[string]config.ModelParams{
				"narrow-capable": {PreferredEndpoints: []string{"backend"}, ContextWindowSize: 300, MaxOutputTokens: 128, Capabilities: []string{"text", "tools"}, Tokenizer: tokencount.Cl100kBase},
			},
			config.Decision{
				Name:    "non-strict-route-action",
				Action:  &config.DecisionAction{Type: config.DecisionActionRoute, Destination: "narrow-capable"},
				Plugins: []config.DecisionPlugin{selectPlugin},
			},
		)
		nsDec := &nonStrictRouter.Config.Decisions[0]
		nsReq := buildLongToolRequest(64)
		nsCtx := &RequestContext{
			RequestID:            "non-strict-route-action",
			SemanticRequest:      nsReq,
			VSRSelectedDecision:  nsDec,
			VSRContextTokenCount: llmprotocol.EstimateInput(nsReq).Tokens,
		}
		dest, terminal, err = nonStrictRouter.decisionRouteActionDestination(nsDec, nsCtx)
		require.NoError(t, err)
		require.True(t, terminal)
		require.Equal(t, "narrow-capable", dest)
		require.True(t, nsCtx.isTurnSelectionDeferred("narrow-capable"))
	})
}

func TestAutomaticEvalRequestLimitationAwareOfTurnSelection(t *testing.T) {
	multiTurn := &llmprotocol.Request{
		Model: "vllm-sr/auto",
		Messages: []llmprotocol.Message{
			{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Prior user message"}}},
			{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Prior assistant reply"}}},
			{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Current user message"}}},
		},
	}
	singleTurn := &llmprotocol.Request{
		Model: "vllm-sr/auto",
		Messages: []llmprotocol.Message{
			{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "Only message"}}},
		},
	}

	relevanceDecision := &config.Decision{
		Name: "select-turns-relevance",
		Plugins: []config.DecisionPlugin{
			turnSelectionContextPlugin(&config.ContextTurnSelectionConfig{Enabled: true}, nil, nil),
		},
	}
	recencyDecision := &config.Decision{
		Name: "select-turns-recency",
		Plugins: []config.DecisionPlugin{
			turnSelectionContextPlugin(&config.ContextTurnSelectionConfig{Enabled: true, Strategy: config.TurnSelectionStrategyRecency}, nil, nil),
		},
	}
	fullDecision := &config.Decision{
		Name: "select-turns-full",
		Plugins: []config.DecisionPlugin{
			turnSelectionContextPlugin(&config.ContextTurnSelectionConfig{Enabled: true, Strategy: config.TurnSelectionStrategyFull}, nil, nil),
		},
	}

	require.Contains(t, automaticEvalRequestLimitation(multiTurn, relevanceDecision), "turn selection")
	require.Contains(t, automaticEvalRequestLimitation(multiTurn, recencyDecision), "turn selection")
	require.Empty(t, automaticEvalRequestLimitation(multiTurn, fullDecision), "strategy=full does not drop history turns")
	require.Empty(t, automaticEvalRequestLimitation(singleTurn, relevanceDecision), "single-message requests have no prior turns to drop")

	// End-to-end native automatic output preview returns execution_required without invoking renderer
	// even when only select_turns (without compress) is configured.
	calls := 0
	r, ctx := automaticFixture(t, "Current user message", renderMock(t, &calls, 0, 0))
	plugins := make([]config.DecisionPlugin, 0, len(ctx.VSRSelectedDecision.Plugins))
	for _, plugin := range ctx.VSRSelectedDecision.Plugins {
		if plugin.Type == config.DecisionPluginContext {
			continue
		}
		plugins = append(plugins, plugin)
	}
	plugins = append(plugins,
		turnSelectionContextPlugin(&config.ContextTurnSelectionConfig{Enabled: true}, nil, nil),
	)
	ctx.VSRSelectedDecision.Plugins = plugins
	ctx.SemanticRequest.Messages = multiTurn.Messages
	result := r.SelectModelForEval(nativePreviewInput(t, ctx))
	require.Equal(t, services.EvalSelectionExecutionRequired, result.Status, "%+v", result)
	require.Contains(t, result.Reason, "turn selection")
	require.Empty(t, result.SelectedModel)
	require.Zero(t, calls)
}

func TestTurnSelectionReplayReceiptMetricsAndPluginInventory(t *testing.T) {
	minRecent := 1
	plugin := turnSelectionContextPlugin(
		&config.ContextTurnSelectionConfig{
			Enabled:        true,
			Strategy:       config.TurnSelectionStrategyRelevance,
			MinRecentTurns: &minRecent,
			Continuity:     config.TurnSelectionContinuityEnabled,
		},
		&config.ContextBudgetConfig{
			MaxTokens:           &config.CompressionTokenLimit{Auto: true},
			ReserveOutputTokens: &config.CompressionTokenLimit{Auto: true},
		},
		nil,
	)
	router, model := turnSelectionTestRouter(
		llmprotocol.OpenAIChatV1, 400, 512, tokencount.Cl100kBase, []config.DecisionPlugin{plugin},
	)
	sentinelSecret := "SENSITIVE_SECRET_TOKEN_987654"
	body := encodeOptionCorrectionBody(
		t,
		llmprotocol.OpenAIChatV1,
		model,
		100,
		"Correction ("+sentinelSecret+"): reject logical replication because the standby lacks superuser privileges; switch to blue-green cutover instead for the billing cluster migration.",
		"Understood: logical replication is ruled out due to missing superuser privileges; blue-green cutover with snapshot restore is active instead.",
	)

	ctx := &RequestContext{
		Headers:      map[string]string{},
		RequestID:    "replay-receipt-minimization",
		SourceFormat: llmprotocol.OpenAIChatV1,
	}
	resp, err := router.HandleRequestBody(&ext_proc.ProcessingRequest_RequestBody{
		RequestBody: &ext_proc.HttpBody{Body: body},
	}, ctx)
	require.NoError(t, err)
	require.NotNil(t, resp.GetRequestBody())
	require.NotNil(t, ctx.TurnSelectionDiagnostics)

	// Build replay record and verify deep-copy isolation and strict content minimization.
	record := buildReplayRoutingRecord(ctx, model, model, "budget-route")
	require.NotNil(t, record.RouteDiagnostics)
	receipt := record.RouteDiagnostics.TurnSelection
	require.NotNil(t, receipt)
	require.Equal(t, "relevance", receipt.Strategy)
	require.Equal(t, "applied", receipt.Outcome)
	require.Equal(t, "satisfied", receipt.BudgetStatus)
	require.Equal(t, turnSelectionCounterExact, receipt.TokenCounterSource)
	require.Equal(t, 3, receipt.RemovedTurns)
	require.GreaterOrEqual(t, receipt.ContinuityBoostedTurns, 1)
	require.NotEmpty(t, receipt.Decisions)

	// Mutating ctx diagnostics must not mutate the replay receipt.
	ctx.TurnSelectionDiagnostics.RemovedTurns = 99
	ctx.TurnSelectionDiagnostics.Decisions[0].Reason = "mutated"
	require.Equal(t, 3, receipt.RemovedTurns)
	require.NotEqual(t, "mutated", receipt.Decisions[0].Reason)

	// Strictly zero user text, assistant text, option text, or sentinels in JSON receipt.
	receiptJSON, marshalErr := json.Marshal(receipt)
	require.NoError(t, marshalErr)
	serialized := string(receiptJSON)
	for _, forbidden := range []string{
		sentinelSecret,
		"blue-green cutover",
		"logical replication",
		"Columbia River",
		"Third Avenue",
		"cedar planter",
		"billing cluster",
	} {
		require.NotContains(t, serialized, forbidden, "content-minimized turn_selection receipt leaked conversation text %q", forbidden)
	}

	// Verify Prometheus metrics recorded turn selection outcome and removals.
	for _, metricName := range []string{
		"llm_turn_selection_total",
		"llm_turn_selection_turns_removed",
		"llm_turn_selection_tokens_removed",
	} {
		count, gatherErr := testutil.GatherAndCount(prometheus.DefaultGatherer, metricName)
		require.NoError(t, gatherErr)
		require.Positive(t, count, "expected metric %s to be populated", metricName)
	}

	// Verify plugin dependency inventory reports turn_selection availability.
	var deps []pluginruntime.Dependency
	router.contextPluginDependencies(
		&config.ContextPluginConfig{
			Enabled: true,
			History: &config.ContextHistoryConfig{
				SelectTurns: &config.ContextTurnSelectionConfig{Enabled: true},
			},
		},
		func(name string, available bool) {
			status := "unavailable"
			if available {
				status = "available"
			}
			deps = append(deps, pluginruntime.Dependency{Name: name, Availability: status})
		},
		func(string) {},
	)
	require.Len(t, deps, 1)
	require.Equal(t, "turn_selection", deps[0].Name)
	require.Equal(t, "available", deps[0].Availability)
}
