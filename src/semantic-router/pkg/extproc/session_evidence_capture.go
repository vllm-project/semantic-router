package extproc

import (
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// classifyTurnOutcome derives the outcome category from signals the response
// path already has. Provider failures stay non-attributable so infrastructure
// noise is never read as model regression; attribution itself is derived from
// the category by sessiontelemetry.
func classifyTurnOutcome(ctx *RequestContext, usage responseUsageMetrics) sessiontelemetry.TurnOutcomeCategory {
	if ctx == nil {
		return sessiontelemetry.TurnMissing
	}
	if status := ctx.UpstreamStatusCode; status == 429 || status >= 500 {
		return sessiontelemetry.TurnProviderError
	}
	captureStructuredToolResultFailure(ctx)
	if ctx.ToolResultFailed {
		return sessiontelemetry.TurnToolError
	}
	if usage.invalid {
		return sessiontelemetry.TurnMissing
	}
	// Reported-but-empty output means the turn completed without progress;
	// an unreported count means the outcome could not be observed at all.
	if usage.completionTokensReported && usage.completionTokens <= 0 {
		return sessiontelemetry.TurnNoProgress
	}
	if usage.completionTokens <= 0 {
		return sessiontelemetry.TurnMissing
	}
	return sessiontelemetry.TurnProgress
}

func captureStructuredToolResultFailure(ctx *RequestContext) {
	if ctx == nil || ctx.ToolResultFailed {
		return
	}
	ctx.ToolResultFailed = structuredToolResultFailed(ctx.SemanticRequest)
}

func structuredToolResultFailed(request *llmprotocol.Request) bool {
	if request == nil {
		return false
	}
	for _, message := range unansweredTurnMessages(request.Messages) {
		for _, content := range message.Content {
			if content.Kind != llmprotocol.ContentToolResult || content.ToolResult == nil {
				continue
			}
			if content.ToolResult.IsError != nil && *content.ToolResult.IsError {
				return true
			}
		}
	}
	return false
}

// An agent turn spans many tool calls; a result the assistant has already
// answered belongs to an earlier step, not to this request.
func unansweredTurnMessages(messages []llmprotocol.Message) []llmprotocol.Message {
	start := 0
	for index, message := range messages {
		if llmprotocol.StartsConversationTurn(message) {
			start = index
		} else if message.Role == llmprotocol.RoleAssistant {
			start = index + 1
		}
	}
	return messages[start:]
}

func attachSemanticRequest(ctx *RequestContext, request *llmprotocol.Request) {
	if ctx == nil {
		return
	}
	ctx.SemanticRequest = request
	captureStructuredToolResultFailure(ctx)
}

// recordSessionTurnOutcome captures one terminal outcome, independently of billing.
func recordSessionTurnOutcome(ctx *RequestContext, usage responseUsageMetrics, pricing ...sessiontelemetry.TurnPricing) {
	if ctx == nil || ctx.VSRProgressGateConfig == nil || !ctx.VSRProgressGateConfig.Enabled ||
		ctx.VSRProgressOutcomeRecorded || requestBypassesRouting(ctx) {
		return
	}
	key := routingLearningStateKey(ctx)
	if key == "" {
		return
	}
	ctx.VSRProgressOutcomeRecorded = true
	at := ctx.StartTime
	if at.IsZero() {
		at = time.Now()
	}
	outcome := sessiontelemetry.TurnOutcome{
		RequestID: ctx.RequestID, TurnIndex: ctx.TurnIndex, Model: ctx.RequestModel,
		Category: classifyTurnOutcome(ctx, usage), OutputTokens: int64(usage.completionTokens),
		LatencyMs: int64(ctx.TTFTSeconds * 1000), LatencyKnown: ctx.TTFTRecorded,
		Source: sessiontelemetry.TurnSourceRouterObserved,
	}
	var rates sessiontelemetry.TurnPricing
	if len(pricing) > 0 {
		rates = pricing[0]
	}
	if !usage.invalid && (usage.billedCost != nil ||
		(rates.PromptPer1M > 0 || rates.CompletionPer1M > 0) && responseUsagePricable(usage)) {
		outcome.Cost = sessionTurnCost(usage, rates)
		outcome.CostKnown = true
	}
	sessiontelemetry.RecordTurnOutcome(key, outcome, at)
}

// verdictOutcomeCategory maps an ingested learning verdict onto the evidence
// vocabulary. overprovisioned is deliberately unmapped: it reports cost, not a
// quality regression, so it must not feed the escalation streak.
func verdictOutcomeCategory(verdict routerLearningOutcomeVerdict) (sessiontelemetry.TurnOutcomeCategory, bool) {
	switch verdict {
	case routerLearningOutcomeGoodFit:
		return sessiontelemetry.TurnProgress, true
	case routerLearningOutcomeUnderpowered, routerLearningOutcomeFailed:
		return sessiontelemetry.TurnRegression, true
	default:
		return "", false
	}
}

// ingestedEvidenceKey resolves the window ingested feedback lands in: the
// recorded protection-scoped key when present, else the bare-session
// fallback that records without learning diagnostics were written under.
func ingestedEvidenceKey(record routerreplay.RoutingRecord) string {
	if record.Learning != nil && record.Learning.ProtectionStateKey != "" {
		return record.Learning.ProtectionStateKey
	}
	return config.RoutingNamespaceKey(config.RecipeName(record.Recipe), record.SessionID)
}

// recordIngestedTurnOutcome mirrors an accepted model verdict into the evidence
// window. The verdict grades an earlier turn, so it is written with that turn's
// event time and the window inserts it in order rather than at the tail.
func recordIngestedTurnOutcome(
	record routerreplay.RoutingRecord,
	model string,
	verdict routerLearningOutcomeVerdict,
	score float64,
	scoreProvided bool,
) {
	category, ok := verdictOutcomeCategory(verdict)
	if !ok || record.SessionID == "" {
		return
	}
	eventTime := record.Timestamp
	if eventTime.IsZero() {
		return
	}
	if record.ResponseStatus == 429 || record.ResponseStatus >= 500 {
		category = sessiontelemetry.TurnProviderError
	}
	sessionKey := ingestedEvidenceKey(record)
	sessiontelemetry.RecordTurnOutcome(sessionKey, sessiontelemetry.TurnOutcome{
		RequestID:       record.RequestID,
		TurnIndex:       record.TurnIndex,
		Model:           model,
		Category:        category,
		Confidence:      score,
		ConfidenceKnown: scoreProvided,
		Source:          sessiontelemetry.TurnSourceOutcomeIngest,
	}, eventTime)
}
