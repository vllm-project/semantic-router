package extproc

import (
	"cmp"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"strconv"
	"time"
	"unicode/utf8"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/cache"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/entropy"
)

// reportedReasoningEffort is the effort a log, a metric or a trace reports for
// a request to model, and whether the Router projected reasoning onto it. A
// model without a reasoning family, and a request whose policy is never, pass
// the request through as the client sent it, so no effort was applied and
// none is reported.
func (r *OpenAIRouter) reportedReasoningEffort(ctx *RequestContext, decision *config.Decision, model string) (string, bool) {
	if r.getModelReasoningFamily(model) == nil || r.passesReasoningThrough(ctx) {
		return "", false
	}
	return r.getReasoningEffort(decision, model), true
}

// logRoutingDecision logs routing decision with structured logging
func (r *OpenAIRouter) logRoutingDecision(ctx *RequestContext, reasonCode string, originalModel string, selectedModel string, decisionName string, reasoningEnabled bool) {
	effortForMetrics, projected := r.reportedReasoningEffort(ctx, ctx.VSRSelectedDecision, selectedModel)
	if !reasoningEnabled || decisionName == "" {
		effortForMetrics = ""
	}

	logging.ComponentEvent("extproc", "routing_decision", map[string]interface{}{
		"reason_code":         reasonCode,
		"request_id":          ctx.RequestID,
		"original_model":      originalModel,
		"selected_model":      selectedModel,
		"decision":            decisionName,
		"reasoning_enabled":   reasoningEnabled,
		"reasoning_effort":    effortForMetrics,
		"reasoning_projected": projected,
		"routing_latency_ms":  time.Since(ctx.ProcessingStartTime).Milliseconds(),
	})
	metrics.RecordRoutingReasonCode(reasonCode, selectedModel)
}

// recordRoutingDecision records routing decision with tracing
func (r *OpenAIRouter) recordRoutingDecision(ctx *RequestContext, decisionName string, originalModel string, matchedModel string, reasoningDecision entropy.ReasoningDecision) {
	useReasoning := reasoningDecision.UseReasoning
	logging.ComponentDebugEvent("extproc", "reasoning_decision_applied", map[string]interface{}{
		"request_id":        ctx.RequestID,
		"decision":          decisionName,
		"original_model":    originalModel,
		"selected_model":    matchedModel,
		"reasoning_enabled": useReasoning,
		"confidence":        reasoningDecision.Confidence,
		"decision_reason":   reasoningDecision.DecisionReason,
	})

	effortForMetrics, _ := r.reportedReasoningEffort(ctx, ctx.VSRSelectedDecision, matchedModel)
	metrics.RecordReasoningDecision(requestDecisionStateKey(ctx), matchedModel, useReasoning, effortForMetrics)

	// Resolution is a point-in-time event; it does not pretend to measure backend execution.
	trace.SpanFromContext(ctx.TraceContext).AddEvent("routing.backend.resolved", trace.WithAttributes(
		attribute.String(tracing.AttrDecisionName, decisionName),
		attribute.String(tracing.AttrAlgorithm, ctx.VSRSelectionMethod),
		attribute.String(tracing.AttrRoutingReason, reasoningDecision.DecisionReason),
		attribute.String(tracing.AttrOriginalModel, originalModel),
		attribute.String(tracing.AttrSelectedModel, matchedModel),
		attribute.Bool(tracing.AttrReasoningEnabled, useReasoning),
		attribute.String(tracing.AttrReasoningEffort, effortForMetrics)))
}

// trackVSRDecision tracks VSR decision information in context
// categoryName: the category from domain classification (MMLU category)
// decisionName: the decision name from DecisionEngine evaluation
func (r *OpenAIRouter) trackVSRDecision(ctx *RequestContext, categoryName string, decisionName string, matchedModel string, useReasoning bool) {
	ctx.VSRSelectedCategory = categoryName
	ctx.VSRSelectedDecisionName = decisionName
	ctx.VSRSelectedModel = matchedModel
	if useReasoning {
		ctx.VSRReasoningMode = "on"
	} else {
		ctx.VSRReasoningMode = "off"
	}
}

// recordRoutingLatency records the routing latency metric
func (r *OpenAIRouter) recordRoutingLatency(ctx *RequestContext) {
	routingLatency := time.Since(ctx.ProcessingStartTime)
	ctx.RoutingLatency = routingLatency
	metrics.RecordModelRoutingLatency(routingLatency.Seconds())
}

// startRouterReplay begins capturing a replay record if the router_replay plugin is enabled
// for the matched decision. It is safe to call multiple times; only the first call is recorded.
func (r *OpenAIRouter) startRouterReplay(
	ctx *RequestContext,
	originalModel string,
	selectedModel string,
	decisionName string,
) {
	if ctx != nil && ctx.RouterReplayPluginConfig == nil && r != nil && r.Config != nil {
		ctx.RouterReplayPluginConfig = r.effectiveReplayConfigForRequest(ctx, ctx.VSRSelectedDecision)
	}
	if !shouldStartRouterReplay(ctx) {
		return
	}

	populateReplaySessionIfNeeded(ctx)

	recorder := r.resolveReplayRecorder(ctx, decisionName)
	if recorder == nil {
		return
	}

	policy := ctx.RouterReplayPluginConfig
	recorder = recorder.WithCapturePolicy(routerreplay.CapturePolicy{
		CaptureRequestBody:     policy.CapturesRequestText(),
		CaptureResponseBody:    policy.CapturesResponseText(),
		MaxBodyBytes:           resolveReplayMaxBodyBytes(policy.MaxBodyBytes),
		MaxPromptBytes:         policy.PromptByteLimit(),
		MaxToolTraceBytes:      policy.ToolTraceByteLimit(),
		MaxRawToolTraceBytes:   policy.RawToolTraceByteLimit(),
		MaxToolTraceTotalBytes: policy.ToolTraceTotalByteLimit(),
		MaxToolTraceSteps:      policy.MaxToolTraceSteps,
	})
	record := buildReplayRoutingRecord(ctx, originalModel, selectedModel, decisionName)
	record.CostAccounting = r.replaceReplayModelCalls(ctx, record.CostAccounting)
	prompt := record.Prompt
	ctx.RouterReplayContentOmitted = !r.replayPromptAllowed(ctx)
	applyReplayPrivacyEvidence(ctx, &record, !ctx.RouterReplayContentOmitted)
	headerSession := r.populateReplayIdentity(&record, ctx) || ctx.SessionProvenance == SessionProvenanceHeader
	applyReplayRunParent(&record, ctx.replayRunParent)
	linkReplayTitleThread(&record, ctx, prompt)
	applyReplayFirstPromptName(&record, ctx, prompt)
	applyReplayReviewSession(&record, headerSession)
	record.RouteDiagnostics.SkippedQuestions = r.replaySkippedQuestions(ctx)
	stampReplayStages(ctx, &record)
	if !persistReplayRecord(ctx, recorder, record) {
		return
	}
	appendPendingToolsOutcomes(ctx, recorder)
	if ctx.RouterReplayContentOmitted && prompt != "" {
		r.attachPromptOnceVerified(ctx, recorder, prompt)
	}
}

// populateReplayIdentity records the same explicit identity used by protection,
// including custom header names, without enabling protection or changing request
// state, and the agent run the harness names. Optional Responses lineage
// remains the fallback for clients that name no session. It reports whether
// a header named the session.
func (r *OpenAIRouter) populateReplayIdentity(record *routerreplay.RoutingRecord, ctx *RequestContext) bool {
	if r == nil || ctx == nil || record == nil {
		return false
	}
	cfg := config.RouterLearningProtectionConfig{}
	if r.Config != nil {
		cfg = r.Config.RouterLearning.Protection
	}
	record.Agent = harnessRunAgent(ctx, cfg)
	if record.Agent != nil && ctx.RouterReplayPluginConfig != nil && !ctx.RouterReplayPluginConfig.KeepsToolNames() {
		// A subagent's kind is part of the tool history the policy keeps.
		record.Agent.Kind = ""
	}
	identity, ok := r.protectionIdentity(ctx, cfg)
	if !ok {
		// Protection keys no state for the call, but the harness still names
		// its run, which a per-call Responses key would split.
		sessionID := harnessRunSession(ctx, cfg)
		if sessionID == "" {
			return false
		}
		record.SessionID = sessionID
		return true
	}
	record.SessionID = identity.sessionID
	if conversationID := identity.declaredConversationID(); conversationID != "" {
		record.ConversationID = conversationID
	}
	// Persist the key the gate resolved, so outcome ingest can land feedback
	// in the same window even when the session id alone keys it wider.
	if record.Learning != nil {
		record.Learning.ProtectionStateKey = routingLearningStateKey(ctx)
	}
	return true
}

func shouldStartRouterReplay(ctx *RequestContext) bool {
	if ctx == nil || ctx.RouterReplayPluginConfig == nil || !ctx.RouterReplayPluginConfig.Enabled {
		return false
	}
	return ctx.RouterReplayID == ""
}

// populateReplaySessionIfNeeded derives session fields from neutral state when
// replay starts before the regular request-preparation phase.
func populateReplaySessionIfNeeded(ctx *RequestContext) {
	if ctx == nil || ctx.SemanticRequest == nil {
		return
	}
	populateSessionTransitionFields(ctx)
}

func (r *OpenAIRouter) resolveReplayRecorder(ctx *RequestContext, decisionName string) *routerreplay.Recorder {
	recipeName := config.DefaultRecipeName
	if r.Config != nil {
		recipeName = r.Config.DefaultRecipe().Name
	}
	if ctx != nil && ctx.Routing.RecipeName() != "" {
		recipeName = ctx.Routing.RecipeName()
	}
	recorder := r.ReplayRecorders[config.RoutingDecisionKey(recipeName, decisionName)]
	if recorder != nil {
		return recorder
	}
	return r.ReplayRecorder
}

// replayUserTurnIndex groups tool continuations with the user message that
// started them. Protocol normalization represents tool results as RoleTool,
// including Anthropic tool_result blocks and retained Responses history. Text
// a client sent in the same message as tool results, such as a system reminder
// next to an Anthropic tool_result, continues the loop as well, but a message
// of the user's own there opens a turn (ownUserMessages).
// Prefer the original snapshot so context trimming or Memory cannot renumber
// turns. This history contains only messages actually available to the router.
// Keep the invocation index as a fallback when no user history is visible.
func replayUserTurnIndex(ctx *RequestContext) int {
	var messages []llmprotocol.Message
	if ctx.OriginalContextHistory != nil {
		messages = ctx.OriginalContextHistory.Conversation().Messages
	} else if ctx.SemanticRequest != nil {
		messages = ctx.SemanticRequest.Messages
	}
	return userTurnIndex(ctx, messages)
}

func userTurnIndex(ctx *RequestContext, messages []llmprotocol.Message) int {
	userMessages := 0
	for _, message := range ownUserMessages(messages) {
		if message.Role == llmprotocol.RoleUser && !message.WithToolResults {
			userMessages++
		}
	}
	if userMessages > 0 {
		return userMessages - 1
	}
	return ctx.TurnIndex
}

func buildReplayRoutingRecord(
	ctx *RequestContext,
	originalModel string,
	selectedModel string,
	decisionName string,
) routerreplay.RoutingRecord {
	guardrailsEnabled, jailbreakEnabled, piiEnabled, hallucinationEnabled := replayGuardrailState(ctx)
	decisionTier, decisionPriority := replayDecisionMetadata(ctx)
	record := routerreplay.RoutingRecord{
		RequestID:                ctx.RequestID,
		ClientProtocol:           string(ctx.SourceFormat),
		SessionID:                ctx.SessionID,
		TurnIndex:                replayUserTurnIndex(ctx),
		Decision:                 decisionName,
		Recipe:                   string(ctx.Routing.RecipeName()),
		DecisionTier:             decisionTier,
		DecisionPriority:         decisionPriority,
		Category:                 ctx.VSRSelectedCategory,
		OriginalModel:            originalModel,
		SelectedModel:            replaySelectedModel(selectedModel),
		ReasoningMode:            replayReasoningMode(ctx),
		LadderMove:               requestLadderMove(ctx),
		TurnKind:                 ctx.turnKind(),
		ConfidenceScore:          ctx.VSRSelectedDecisionConfidence,
		ConfidenceScoreAvailable: ctx.VSRSelectedDecisionConfidenceScored,
		SelectionMethod:          ctx.VSRSelectionMethod,
		RouteDiagnostics:         buildReplayRouteDiagnostics(ctx, originalModel, selectedModel, decisionName, decisionTier, decisionPriority),
		Learning:                 buildReplayLearningDiagnostics(ctx),
		SessionPolicy:            sessionPolicyMapForReplay(ctx),
		Signals:                  replaySignalState(ctx),
		Projections:              replayProjectionState(ctx),
		ProjectionScores:         cloneReplayFloat64Map(ctx.VSRProjectionScores),
		ProjectionTrace:          cloneProjectionTraceForReplay(ctx.VSRProjectionTrace),
		SignalConfidences:        cloneReplayFloat64Map(ctx.VSRSignalConfidences),
		SignalErrorMatches:       cloneReplayBoolMap(ctx.VSRSignalErrorMatches),
		ScanCoverage:             cloneReplayStringMap(ctx.VSRScanCoverage),
		SignalValues:             cloneReplayFloat64Map(ctx.VSRSignalValues),
		ToolTrace:                replayRequestToolTrace(ctx),
		Streaming:                ctx.ExpectStreamingResponse,
		FromCache:                ctx.VSRCacheHit,

		GuardrailsEnabled: guardrailsEnabled,
		JailbreakEnabled:  jailbreakEnabled,
		PIIEnabled:        piiEnabled,

		JailbreakDetected:       ctx.JailbreakDetected,
		JailbreakType:           ctx.JailbreakType,
		JailbreakConfidence:     ctx.JailbreakConfidence,
		JailbreakScoreAvailable: ctx.JailbreakScoreAvailable,
		JailbreakDecision:       ctx.JailbreakDecision,

		PIIDetected: ctx.PIIDetected,
		PIIEntities: ctx.PIIEntities,
		PIIBlocked:  ctx.PIIBlocked,

		RAGEnabled:           ctx.RAGRetrievedContext != "",
		RAGBackend:           ctx.RAGBackend,
		RAGContextLength:     len(ctx.RAGRetrievedContext),
		RAGSimilarityScore:   ctx.RAGSimilarityScore,
		CacheSimilarity:      ctx.VSRCacheSimilarity,
		CacheHitKind:         ctx.VSRCacheHitKind,
		CacheSource:          ctx.VSRCacheSource,
		CacheEntryAgeSeconds: ctx.VSRCacheEntryAgeSeconds,
		CacheTTLSeconds:      ctx.VSRCacheTTLSeconds,
		ContextTokenCount:    ctx.VSRContextTokenCount,
		RequestedModel:       ctx.RequestedModel,
		HallucinationEnabled: hallucinationEnabled,
	}
	if state := ctx.ResponseObjectState; state != nil {
		record.PreviousResponseID = state.PreviousResponseID
		record.ConversationID = state.ConversationID
	}
	record.RequestKind, record.Review = replayApprovalReview(ctx)
	sessionKind, sessionName := replaySessionNaming(ctx)
	record.RequestKind, record.SessionName = cmp.Or(record.RequestKind, sessionKind, replaySideRequestKind(ctx)), sessionName
	record.ThreadID, record.TurnID, record.ParentTurnID = ctx.AgentTurn.ThreadID, ctx.AgentTurn.TurnID, ctx.AgentTurn.ParentTurnID
	record.ImageCount, record.HistoryImageCount = requestImageCounts(ctx.SemanticRequest)
	// The sanitiser drops tool-result payloads unless the route captures tool
	// results; a masking route persists no request text at all, because Replay
	// snapshots the request before masking runs (D3, #3566).
	suppressBody := replaySuppressesBody(ctx)
	if ctx.SemanticRequest != nil {
		replayRequest := *ctx.SemanticRequest
		if !replayCapturesToolResults(ctx) {
			replayRequest = replaySafeSemanticRequest(replayRequest)
		}
		_, toolDefinitions := extractSemanticPromptAndTools(&replayRequest)
		prompt := replayPrompt(ctx, &replayRequest)
		// Tool definitions are operator-authored, not user content, so they
		// are kept even when the prompt is suppressed.
		record.ToolDefinitions = toolDefinitions
		record.ReasoningEffort, record.ReasoningEffortSource = replayReasoningEffort(ctx), reasoningEffortSource(ctx)
		if !suppressBody {
			policy := ctx.RouterReplayPluginConfig
			if policy.CapturesRawContent() && policy.CapturesRequestText() {
				if requestBody, err := cache.MarshalSemanticRequest(replayRequest); err == nil {
					record.RequestBody = string(requestBody)
				}
			}
			record.Prompt = prompt
		}
	}

	return record
}

// replayRequestToolTrace drops the request trace on a masking route. It
// carries user text and tool arguments and results, and every record is
// written before masking runs -- including the Looper path and a failed
// mask -- so suppression is the only option that cannot persist raw PII
// (D3, #3566). The response trace is unaffected: the model only ever saw
// masked content.
func replayRequestToolTrace(ctx *RequestContext) *routerreplay.ToolTrace {
	if replaySuppressesBody(ctx) {
		return nil
	}
	return buildReplayRequestToolTrace(ctx)
}

// replaySuppressesBody reports whether a masking route must not persist the
// pre-mask request. Replay snapshots the neutral request before dispatch, so
// omitting the body is the only option that cannot store it raw (D3, #3566).
func replaySuppressesBody(ctx *RequestContext) bool {
	cfg := requestMasking(ctx)
	return cfg != nil && cfg.Enabled
}

func replayDecisionMetadata(ctx *RequestContext) (int, int) {
	if ctx == nil || ctx.VSRSelectedDecision == nil {
		return 0, 0
	}
	return ctx.VSRSelectedDecision.Tier, ctx.VSRSelectedDecision.Priority
}

// replayReasoningMode and replayReasoningEffort are the reasoning the request
// was sent with, as its provider dispatch carried it: no mode where the Router
// wrote no reasoning for the model, and no effort for a request the Router
// answered itself or turned reasoning off for.
func replayReasoningMode(ctx *RequestContext) string {
	return ctx.dispatchReasoningMode
}

func replayReasoningEffort(ctx *RequestContext) string {
	return ctx.dispatchReasoningEffort
}

func replaySelectedModel(selectedModel string) string {
	return selectedModel
}

func replaySignalState(ctx *RequestContext) routerreplay.Signal {
	return routerreplay.Signal{
		Keyword:       ctx.VSRMatchedKeywords,
		Domain:        ctx.VSRMatchedDomains,
		FactCheck:     ctx.VSRMatchedFactCheck,
		UserFeedback:  ctx.VSRMatchedUserFeedback,
		TurnRelation:  ctx.VSRMatchedTurnRelation,
		Language:      ctx.VSRMatchedLanguage,
		Context:       ctx.VSRMatchedContext,
		Complexity:    ctx.VSRMatchedComplexity,
		Modality:      ctx.VSRMatchedModality,
		Authz:         ctx.VSRMatchedAuthz,
		Jailbreak:     ctx.VSRMatchedJailbreak,
		Safety:        ctx.VSRMatchedSafety,
		PII:           ctx.VSRMatchedPII,
		Conversation:  ctx.VSRMatchedConversation,
		Metadata:      ctx.VSRMatchedMetadata,
		InputModality: ctx.VSRMatchedInputModality,
		Agent:         ctx.VSRMatchedAgent,
		Decision:      ctx.VSRMatchedDecisionModel,
	}
}

func replayProjectionState(ctx *RequestContext) []string {
	if ctx == nil || len(ctx.VSRMatchedProjection) == 0 {
		return nil
	}
	return append([]string(nil), ctx.VSRMatchedProjection...)
}

func cloneReplayInterfaceMap(values map[string]interface{}) map[string]interface{} {
	if values == nil {
		return nil
	}
	b, err := json.Marshal(values)
	if err != nil {
		return nil
	}
	var cloned map[string]interface{}
	if err := json.Unmarshal(b, &cloned); err != nil {
		return nil
	}
	return cloned
}

func replayGuardrailState(ctx *RequestContext) (bool, bool, bool, bool) {
	guard := requestResponseGuard(ctx)
	hallucinationEnabled := guard != nil && guard.Reads(config.SignalTypeHallucination)
	if ctx.VSRSelectedDecision == nil {
		return false, false, false, hallucinationEnabled
	}
	jailbreakEnabled := ctx.VSRSelectedDecision.HasSignalType("jailbreak")
	piiEnabled := ctx.VSRSelectedDecision.HasSignalType("pii")
	return jailbreakEnabled || piiEnabled, jailbreakEnabled, piiEnabled, hallucinationEnabled
}

func persistReplayRecord(
	ctx *RequestContext,
	recorder *routerreplay.Recorder,
	record routerreplay.RoutingRecord,
) bool {
	kept, err := recorder.KeepRecord(record)
	if err != nil {
		logging.ComponentErrorEvent("extproc", "router_replay_persist_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"decision":   record.Decision,
			"error":      err.Error(),
		})
		return false
	}
	ctx.RouterReplayID = kept.ID
	ctx.RouterReplayRecorder = recorder

	// From the record in hand: a request waits for every trip to the store.
	logging.ComponentEvent("extproc", "router_replay_start", routerreplay.LogFields(kept, "router_replay_start"))
	return true
}

// updateRouterReplayStatus updates status metadata (status code, streaming/cache flags).
func (r *OpenAIRouter) updateRouterReplayStatus(ctx *RequestContext, status int, streaming bool) {
	if ctx == nil || ctx.RouterReplayID == "" {
		return
	}

	recorder := ctx.RouterReplayRecorder
	if recorder == nil {
		recorder = r.ReplayRecorder
	}
	if recorder == nil {
		return
	}

	err := recorder.UpdateStatus(ctx.RouterReplayID, status, ctx.VSRCacheHit, streaming)
	if err != nil {
		logging.ComponentErrorEvent("extproc", "router_replay_status_update_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"replay_id":  ctx.RouterReplayID,
			"error":      err.Error(),
		})
	}
}

func (r *OpenAIRouter) finalizeRouterReplay(
	ctx *RequestContext,
	state string,
	reason string,
) {
	if ctx == nil || ctx.RouterReplayID == "" {
		return
	}

	recorder := ctx.RouterReplayRecorder
	if recorder == nil {
		recorder = r.ReplayRecorder
	}
	if recorder == nil {
		return
	}

	r.refreshReplayModelCalls(ctx, recorder)
	settleReplaySessionName(ctx, recorder, state)
	settleReplayStages(ctx, recorder)
	if err := recorder.FinalizeLifecycle(ctx.RouterReplayID, state, reason); err != nil {
		logging.ComponentErrorEvent("extproc", "router_replay_lifecycle_update_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"replay_id":  ctx.RouterReplayID,
			"state":      state,
			"error":      err.Error(),
		})
	}
	settleReplayApprovalReview(ctx, recorder, state)
}

// failAnsweredRouterReplay fails a record whose client already got an error
// the response phases never see: the Router's own refusal, a fallback chain's
// answer, or the gateway's local reply for a backend that did not answer. The
// record keeps what the client got, since the stream then ends without a
// terminal response, which would otherwise read as a client abort. A record
// the Router already ended keeps what it holds.
func (r *OpenAIRouter) failAnsweredRouterReplay(ctx *RequestContext, status int, body []byte, reason string) {
	if status < 400 {
		return
	}
	if r.routerReplayInProgress(ctx) {
		r.updateRouterReplayStatus(ctx, status, false)
	}
	r.failStreamedRouterReplay(ctx, body, reason)
}

// attachRouterReplayResponse stores response payload (if configured) and optionally logs completion.
func (r *OpenAIRouter) attachRouterReplayResponse(ctx *RequestContext, responseBody []byte, isFinal bool) {
	if ctx == nil || ctx.RouterReplayID == "" {
		return
	}

	recorder := ctx.RouterReplayRecorder
	if recorder == nil {
		recorder = r.ReplayRecorder
	}
	if recorder == nil {
		return
	}

	responseBody = redactCallerCredential(ctx, responseBody)
	if len(responseBody) > 0 && replayResponseContentAllowed(ctx) {
		_ = recorder.AttachResponse(ctx.RouterReplayID, responseBody)
	}
	if isFinal {
		attachPrimaryOutputDigest(ctx, recorder)
	}
	// A capture that keeps no text keeps the response's tool calls by name.
	responseTrace := buildReplayResponseToolTrace(ctx, responseBody)
	switch {
	case replayResponseContentAllowed(ctx):
	case replayKeepsToolNames(ctx):
		responseTrace = routerreplay.ToolTraceStructure(responseTrace)
	default:
		responseTrace = nil
	}
	if responseTrace != nil {
		if stored, ok := recorder.GetRecord(ctx.RouterReplayID); ok {
			responseTrace = mergeReplayToolTraces(stored.ToolTrace, responseTrace)
		}
		if responseTrace != nil {
			_ = recorder.UpdateToolTrace(ctx.RouterReplayID, *responseTrace)
		}
	}

	if isFinal {
		state := routerreplay.LifecycleCompleted
		reason := "response_complete"
		switch {
		case ctx.UpstreamStatusCode >= 400:
			state = routerreplay.LifecycleFailed
			reason = "upstream_error_response"
		case refusalReachedClient(ctx):
			reason = terminalReasonProviderRefusal
		}
		r.finalizeRouterReplay(ctx, state, reason)
		if rec, ok := recorder.GetRecord(ctx.RouterReplayID); ok {
			logging.ComponentEvent(
				"extproc",
				"router_replay_complete",
				routerreplay.LogFields(rec, "router_replay_complete"),
			)
		}
	}
}

func (r *OpenAIRouter) updateRouterReplayUsageCost(ctx *RequestContext, usage routerreplay.UsageCost) {
	// A record without usage keeps nothing, unless failed fallback attempts
	// left calls of unknown cost it must still say it misses.
	unpricedAttempts := usage.CostAccounting != nil && usage.CostAccounting.UnpricedAttempts > 0
	if usage.TotalTokens == nil && usage.ProviderCache == nil && !unpricedAttempts {
		return
	}
	r.writeRouterReplayUsageCost(ctx, usage)
}

// writeRouterReplayUsageCost replaces the record's usage and cost, even with
// none.
func (r *OpenAIRouter) writeRouterReplayUsageCost(ctx *RequestContext, usage routerreplay.UsageCost) {
	if ctx == nil || ctx.RouterReplayID == "" {
		return
	}

	recorder := ctx.RouterReplayRecorder
	if recorder == nil {
		recorder = r.ReplayRecorder
	}
	if recorder == nil {
		return
	}

	usage.CostAccounting = r.replaceReplayModelCalls(ctx, usage.CostAccounting)
	if err := recorder.UpdateUsageCost(ctx.RouterReplayID, usage); err != nil {
		logging.ComponentErrorEvent("extproc", "router_replay_usage_update_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"replay_id":  ctx.RouterReplayID,
			"error":      err.Error(),
		})
	}
}

// primaryResponseOutcomeSource marks the outcome that carries the digest of
// what the selected model answered. Shadow dispatch writes its arms the same
// way, so an offline comparison reads both sides through one path instead of
// hashing a stored body on one side and a decoded answer on the other.
const primaryResponseOutcomeSource = "primary_response"

// primaryResponseStopReason is the metadata key of the stop reason the
// answer ended with, such as end_turn or tool_call: a run reads a final
// answer from it where Replay keeps no tool trace.
const primaryResponseStopReason = "stop_reason"

// recordPrimaryOutputDigest hashes what the selected model answered, using the
// same contract a shadow arm is hashed under: the assistant text of the decoded
// response, never the encoded protocol body, which carries a JSON envelope, a
// response id and a usage block that a shadow digest never sees.
//
// It runs before any response-stage plugin, because a body warning prepends
// router text to the same response in place. Hashing after that would credit
// the warning to the model and the two arms would stop comparing.
func recordPrimaryOutputDigest(ctx *RequestContext, response *llmprotocol.Response) {
	if ctx == nil || response == nil || ctx.PrimaryOutputDigest != "" {
		return
	}
	text := semanticResponseText(*response)
	if text == "" {
		return
	}
	sum := sha256.Sum256([]byte(text))
	ctx.PrimaryOutputDigest = hex.EncodeToString(sum[:])
	ctx.PrimaryOutputChars = utf8.RuneCountInString(text)
	ctx.PrimaryOutputStop = response.StopReason
}

// attachPrimaryOutputDigest persists the digest captured before the response
// was rewritten, so an offline comparison reads both arms through one contract.
func attachPrimaryOutputDigest(ctx *RequestContext, recorder *routerreplay.Recorder) {
	if ctx.PrimaryOutputDigest == "" {
		return
	}
	outcome := routerreplay.Outcome{
		Timestamp: time.Now().UTC(),
		Source:    primaryResponseOutcomeSource,
		Target:    "model",
		TargetRef: ctx.VSRSelectedModel,
		Verdict:   "completed",
		Metadata: map[string]string{
			"response_sha256": ctx.PrimaryOutputDigest,
			"response_chars":  strconv.Itoa(ctx.PrimaryOutputChars),
		},
	}
	if ctx.PrimaryOutputStop != "" {
		outcome.Metadata[primaryResponseStopReason] = string(ctx.PrimaryOutputStop)
	}
	if err := recorder.AppendOutcome(ctx.RouterReplayID, outcome); err != nil {
		logging.ComponentErrorEvent("extproc", "primary_output_digest_persist_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"replay_id":  ctx.RouterReplayID,
			"error":      err.Error(),
		})
	}
}
