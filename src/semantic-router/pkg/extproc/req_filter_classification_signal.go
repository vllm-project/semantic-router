package extproc

import (
	"encoding/json"
	"strings"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/projectiontrace"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/promptcompression"
)

type signalEvaluationInput struct {
	toolResultTexts          []string
	toolResultScanIncomplete bool
	evaluationText           string
	allMessagesText          string
	compressedText           string
	skipCompressionSignals   map[string]bool
	currentUserText          string
	priorUserMessages        []string
	hasAssistantReply        bool
	conversationFacts        classification.ConversationFacts
	requestFacts             classification.RequestFacts
	compression              promptCompressionRun
	// toolResultGuards, when set, are the only rules evaluated: the recipe's
	// tool-result guards on a tool turn that holds its decision.
	toolResultGuards map[string]bool
}

// promptCompressionRun reports what prompt compression did to the evaluation
// text. An empty outcome means compression was never considered.
type promptCompressionRun struct {
	outcome string
	elapsed time.Duration // set only for the compressed outcome
}

func (r *OpenAIRouter) prepareSignalEvaluationInput(history signalConversationHistory) signalEvaluationInput {
	input := signalEvaluationInput{
		evaluationText:           history.currentUserMessage,
		compressedText:           history.currentUserMessage,
		allMessagesText:          strings.Join(history.nonUserMessages, " "),
		currentUserText:          history.currentUserMessage,
		priorUserMessages:        append([]string(nil), history.priorUserMessages...),
		toolResultTexts:          append([]string(nil), history.toolResultTexts...),
		toolResultScanIncomplete: history.toolResultScanIncomplete,
		// Feedback applies to a new textual user turn after an answer. Tool
		// results and assistant prefills must not reclassify stale user text.
		hasAssistantReply: history.hasAssistantReply && history.lastMessageRole == "user" && history.lastUserHasText,
		conversationFacts: classification.ConversationFacts{
			HasDeveloperMessage:       history.hasDeveloperMessage,
			UserMessageCount:          history.userMessageCount,
			AssistantMessageCount:     history.assistantMessageCount,
			SystemMessageCount:        history.systemMessageCount,
			ToolMessageCount:          history.toolMessageCount,
			ToolDefinitionCount:       history.toolDefinitionCount,
			ToolChoiceRequired:        history.toolChoiceRequired,
			ToolChoiceNone:            history.toolChoiceNone,
			AssistantToolCallCount:    history.assistantToolCallCount,
			ToolResultCount:           history.toolResultCount,
			LastMessageRole:           history.lastMessageRole,
			LastMessageToolResult:     history.lastMessageToolResult,
			LastMessageFlowToolResult: history.lastMessageFlowToolResult,
			LastAssistantToolCall:     history.lastAssistantToolCall,
			LastAssistantToolNames:    history.lastAssistantToolNames,
			LastAssistantToolArgs:     history.lastAssistantToolArgs,
			LastUserAfterToolResult:   history.lastUserAfterToolResult,
			FailedToolResults:         history.failedToolResults,
			InvalidToolCalls:          history.invalidToolCalls,
			TurnImages:                history.turnImages,
			TurnOutcome:               history.turnOutcome,
		},
		requestFacts: classification.RequestFacts{
			JailbreakInput:         history.jailbreakInput,
			RoutingInput:           history.routingInput,
			Metadata:               cloneRoutingMetadata(history.metadata),
			ContextTokenFloor:      history.contextTokenFloor,
			ContextTextBytes:       history.contextTextBytes,
			ContextEquivalentBytes: history.contextEquivalentBytes,
			ContextHasNonText:      history.contextHasNonText,
			ContextReserveTokens:   history.contextReserveTokens,
			InputModality:          history.inputModality,
			Turns:                  append([]classification.ConversationTurn(nil), history.turns...),
			Images:                 append([]string(nil), history.images...),
			CurrentUserImages:      history.currentUserImages,
			Videos:                 append([]string(nil), history.userVideos...),
		},
	}

	if input.evaluationText == "" && len(history.nonUserMessages) > 0 {
		input.evaluationText = strings.Join(history.nonUserMessages, " ")
		input.compressedText = input.evaluationText
	}

	if history.currentUserMessage != "" && len(history.nonUserMessages) > 0 {
		allMessages := make([]string, 0, len(history.nonUserMessages)+1)
		allMessages = append(allMessages, history.nonUserMessages...)
		allMessages = append(allMessages, history.currentUserMessage)
		input.allMessagesText = strings.Join(allMessages, " ")
	} else if history.currentUserMessage != "" {
		input.allMessagesText = history.currentUserMessage
	}

	return input
}

// compressSignalEvaluationInput compresses the text the signals read by the
// request's compress.signals, which nil leaves whole.
func compressSignalEvaluationInput(input *signalEvaluationInput, signals *config.PromptCompressionConfig) {
	if input.evaluationText == "" {
		return
	}
	input.compressedText, input.skipCompressionSignals, input.compression = compressSignalEvaluationText(input.evaluationText, signals)
}

func compressSignalEvaluationText(evaluationText string, signals *config.PromptCompressionConfig) (string, map[string]bool, promptCompressionRun) {
	compressedText := evaluationText
	var skipCompressionSignals map[string]bool

	if signals == nil || !signals.Enabled || signals.MaxTokens <= 0 {
		return compressedText, skipCompressionSignals, promptCompressionRun{outcome: metrics.PromptCompressionSkippedDisabled}
	}

	cfg := buildCompressionConfig(*signals)
	origTokens := promptcompression.CountTokensApprox(evaluationText)
	if signals.MinLength > 0 && len(evaluationText) <= signals.MinLength {
		logging.Infof("[PromptCompression] Skipped: %d chars <= min_length threshold %d", len(evaluationText), signals.MinLength)
		return compressedText, skipCompressionSignals, promptCompressionRun{outcome: metrics.PromptCompressionSkippedMinLength}
	}
	if origTokens <= cfg.MaxTokens {
		return compressedText, skipCompressionSignals, promptCompressionRun{outcome: metrics.PromptCompressionSkippedMaxTokens}
	}

	started := time.Now()
	result := promptcompression.Compress(evaluationText, cfg)
	run := promptCompressionRun{outcome: metrics.PromptCompressionCompressed, elapsed: time.Since(started)}
	logging.Infof("[PromptCompression] Compressed evaluationText: %d -> %d tokens (ratio=%.2f, kept %d sentences)",
		result.OriginalTokens, result.CompressedTokens, result.Ratio, len(result.KeptIndices))
	return result.Compressed, signals.SkipSignalsSet(), run
}

func (r *OpenAIRouter) applySignalResultsToContext(ctx *RequestContext, signals *classification.SignalResults) {
	ctx.VSRMatchedKeywords = signals.MatchedKeywordRules
	ctx.VSRMatchedDomains = signals.ReportedMatches(config.SignalTypeDomain)
	ctx.VSRMatchedFactCheck = signals.ReportedMatches(config.SignalTypeFactCheck)
	ctx.VSRMatchedUserFeedback = signals.ReportedMatches(config.SignalTypeUserFeedback)
	ctx.VSRMatchedTurnRelation = signals.ReportedMatches(config.SignalTypeTurnRelation)
	ctx.VSRMatchedLanguage = signals.MatchedLanguageRules
	ctx.VSRMatchedContext = signals.MatchedContextRules
	ctx.VSRContextTokenCount = signals.TokenCount
	ctx.VSRMatchedComplexity = signals.ReportedMatches(config.SignalTypeComplexity)
	ctx.VSRMatchedModality = signals.ReportedMatches(config.SignalTypeModality)
	ctx.VSRMatchedAuthz = signals.MatchedAuthzRules
	ctx.VSRMatchedJailbreak = signals.ReportedMatches(config.SignalTypeJailbreak)
	ctx.VSRMatchedSafety = signals.ReportedMatches(config.SignalTypeSafety)
	ctx.VSRMatchedPII = signals.ReportedMatches(config.SignalTypePII)
	ctx.VSRMatchedConversation = signals.MatchedConversationRules
	ctx.VSRMatchedMetadata = signals.MatchedMetadataRules
	ctx.VSRMatchedInputModality = signals.MatchedInputModalityRules
	ctx.VSRMatchedAgent = signals.MatchedAgentRules
	ctx.VSRMatchedDecisionModel = signals.ReportedMatches(config.SignalTypeSystemOne)
	ctx.VSRMatchedProjection = signals.MatchedProjectionRules
	ctx.VSRProjectionScores = cloneReplayFloat64Map(signals.ProjectionScores)
	ctx.VSRSignalConfidences = cloneReplayFloat64Map(signals.SignalConfidences)
	ctx.VSRSignalValues = cloneReplayFloat64Map(signals.SignalValues)
	ctx.VSRSignalErrors = cloneReplayStringMap(signals.SignalErrors)
	ctx.VSRSignalDeployments = cloneReplayStringMap(signals.SignalDeployments)
	ctx.VSRSignalErrorDeployments = cloneReplayStringMap(signals.SignalErrorDeployments)
	ctx.VSRSignalErrorMatches = cloneReplayBoolMap(signals.SignalErrorMatches)
	ctx.VSRScanCoverage = cloneReplayStringMap(signals.ScanCoverage)
	ctx.VSRSkippedQuestions = cloneReplayStringMap(signals.SkippedQuestions)
	ctx.VSRProjectionTrace = cloneProjectionTraceForReplay(signals.ProjectionTrace)
	ctx.RoutedSignals = signals.Matches()

	if signals.JailbreakDetected || signals.JailbreakScoreAvailable {
		ctx.JailbreakDetected = signals.JailbreakDetected
		ctx.JailbreakType = signals.JailbreakType
		ctx.JailbreakConfidence = signals.JailbreakConfidence
		ctx.JailbreakScoreAvailable = signals.JailbreakScoreAvailable
	}
	ctx.PIIContentVerified = signals.PIIContentVerified
	ctx.PIIEvidence = append([]classification.PrivacyEvidence(nil), signals.PIIEvidence...)
	if signals.PIIDetected {
		ctx.PIIDetected = signals.PIIDetected
		ctx.PIIEntities = signals.PIIEntities
	}

	r.setFactCheckFromSignals(ctx, signals.MatchedFactCheckRules)
}

func cloneProjectionTraceForReplay(t *projectiontrace.Trace) *projectiontrace.Trace {
	if t == nil {
		return nil
	}
	b, err := json.Marshal(t)
	if err != nil {
		logging.Warnf("failed to clone projection trace for replay during marshal: %v", err)
		return nil
	}
	var out projectiontrace.Trace
	if err := json.Unmarshal(b, &out); err != nil {
		logging.Warnf("failed to clone projection trace for replay during unmarshal: %v", err)
		return nil
	}
	return &out
}

func cloneReplayFloat64Map(values map[string]float64) map[string]float64 {
	if values == nil {
		return nil
	}
	cloned := make(map[string]float64, len(values))
	for key, value := range values {
		cloned[key] = value
	}
	return cloned
}

func cloneReplayStringMap(values map[string]string) map[string]string {
	if values == nil {
		return nil
	}
	cloned := make(map[string]string, len(values))
	for key, value := range values {
		cloned[key] = value
	}
	return cloned
}

func cloneReplayBoolMap(values map[string]bool) map[string]bool {
	if values == nil {
		return nil
	}
	cloned := make(map[string]bool, len(values))
	for key, value := range values {
		cloned[key] = value
	}
	return cloned
}

func collectMatchedSignalRules(signals *classification.SignalResults) []string {
	allMatchedRules := []string{}
	allMatchedRules = append(allMatchedRules, signals.MatchedKeywordRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedDomainRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedFactCheckRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedUserFeedbackRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedTurnRelationRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedLanguageRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedContextRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedComplexityRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedModalityRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedAuthzRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedJailbreakRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedSafetyRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedPIIRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedConversationRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedMetadataRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedInputModalityRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedAgentRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedSystemOneRules...)
	allMatchedRules = append(allMatchedRules, signals.MatchedProjectionRules...)
	return allMatchedRules
}

// buildCompressionConfig translates the YAML config into the promptcompression
// package's Config struct, applying defaults for omitted fields.
func buildCompressionConfig(pc config.PromptCompressionConfig) promptcompression.Config {
	cfg := promptcompression.ProfileConfig(pc.NormalizedProfile(), pc.MaxTokens)
	if pc.TextRankWeight > 0 {
		cfg.TextRankWeight = pc.TextRankWeight
	}
	if pc.PositionWeight > 0 {
		cfg.PositionWeight = pc.PositionWeight
	}
	if pc.TFIDFWeight > 0 {
		cfg.TFIDFWeight = pc.TFIDFWeight
	}
	if pc.NoveltyWeight > 0 {
		cfg.NoveltyWeight = pc.NoveltyWeight
	}
	if pc.PositionDepth > 0 {
		cfg.PositionDepth = pc.PositionDepth
	}
	if pc.PreserveFirstN > 0 {
		cfg.PreserveFirstN = pc.PreserveFirstN
	}
	if pc.PreserveLastN > 0 {
		cfg.PreserveLastN = pc.PreserveLastN
	}
	return cfg
}
