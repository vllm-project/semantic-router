package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routinginput"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/decisionmedia"
)

type signalConversationHistory struct {
	decisionMedia            []*decisionmedia.Source
	currentUserMessage       string
	priorUserMessages        []string
	nonUserMessages          []string
	toolResultTexts          []string
	toolResultScanIncomplete bool
	jailbreakInput           *classification.JailbreakInput
	routingInput             routinginput.Outcome
	hasAssistantReply        bool
	lastUserHasText          bool
	metadata                 map[string]string
	contextTokenFloor        int
	contextEquivalentBytes   int
	contextReserveTokens     int

	// Conversation-shape facts for the conversation signal family.
	hasDeveloperMessage       bool
	userMessageCount          int
	assistantMessageCount     int
	systemMessageCount        int
	toolMessageCount          int
	toolDefinitionCount       int
	toolChoiceRequired        bool
	toolChoiceNone            bool
	assistantToolCallCount    int
	toolResultCount           int
	inputModality             classification.InputModalityFacts
	lastAssistantToolNames    []string
	lastAssistantToolArgs     []string
	currentUserImages         []string
	turns                     []classification.ConversationTurn
	images                    []string
	turnImages                int
	userVideos                []string
	lastMessageRole           string
	lastMessageToolResult     bool
	lastMessageFlowToolResult bool
	lastAssistantToolCall     bool
	lastUserAfterToolResult   bool
	failedToolResults         int
	invalidToolCalls          int
	turnOutcome               classification.TurnOutcome
	// turn is what the request shows of the current user turn, and
	// startsInstruction whether it starts one, for the session's routing
	// memory.
	turn              sessionpolicy.Turn
	startsInstruction bool
}

func signalConversationHistoryFromSnapshot(result *requestSignalSnapshot) signalConversationHistory {
	if result == nil {
		return signalConversationHistory{}
	}
	return signalConversationHistory{
		decisionMedia:             result.DecisionMedia,
		currentUserMessage:        result.UserContent,
		priorUserMessages:         append([]string(nil), result.PriorUserMessages...),
		nonUserMessages:           append([]string(nil), result.NonUserMessages...),
		jailbreakInput:            result.JailbreakInput,
		routingInput:              result.RoutingInput,
		hasAssistantReply:         result.HasAssistantReply,
		lastUserHasText:           result.LastUserHasText,
		metadata:                  cloneRoutingMetadata(result.Metadata),
		contextTokenFloor:         result.ContextTokenFloor,
		contextEquivalentBytes:    result.ContextEquivalentBytes,
		contextReserveTokens:      result.ContextReserveTokens,
		hasDeveloperMessage:       result.HasDeveloperMessage,
		userMessageCount:          result.UserMessageCount,
		assistantMessageCount:     result.AssistantMessageCount,
		systemMessageCount:        result.SystemMessageCount,
		toolMessageCount:          result.ToolMessageCount,
		toolDefinitionCount:       result.ToolDefinitionCount,
		toolChoiceRequired:        result.ToolChoiceRequired,
		toolChoiceNone:            result.ToolChoiceNone,
		assistantToolCallCount:    result.AssistantToolCallCount,
		toolResultCount:           result.ToolResultCount,
		inputModality:             result.InputModality,
		lastAssistantToolNames:    append([]string(nil), result.LastAssistantToolNames...),
		lastAssistantToolArgs:     append([]string(nil), result.LastAssistantToolArgs...),
		turns:                     result.PriorTurns(),
		images:                    append([]string(nil), result.Images...),
		currentUserImages:         result.CurrentUserImages,
		userVideos:                append([]string(nil), result.UserVideos...),
		lastMessageRole:           result.LastMessageRole,
		lastMessageToolResult:     result.LastMessageToolResult,
		lastMessageFlowToolResult: result.LastMessageFlowToolResult,
		lastAssistantToolCall:     result.LastAssistantToolCall,
		lastUserAfterToolResult:   result.LastUserAfterToolResult,
		failedToolResults:         result.ToolFailures.Failed,
		invalidToolCalls:          result.InvalidToolCalls,
		turnOutcome:               result.TurnOutcomes.Outcome(),
		turn: sessionpolicy.Turn{
			ToolResults: result.TurnToolResults, ToolFailures: result.TurnToolFailures,
			Test: memoryTestResult(result.TurnOutcomes.LastTest()),
		},
		startsInstruction: result.StartsInstruction,
	}
}

// memoryTestResult is a test run's status as the routing memory records it.
func memoryTestResult(status classification.TestRunStatus) string {
	switch status {
	case classification.TestRunFailed:
		return sessionpolicy.TestFail
	case classification.TestRunPassed:
		return sessionpolicy.TestPass
	}
	return ""
}

func signalConversationHistoryFromRequest(req *llmprotocol.Request, snapshot *requestSignalSnapshot) signalConversationHistory {
	history := signalConversationHistoryFromSnapshot(snapshot)
	if req != nil {
		extraction := extractToolResultTexts(req)
		history.toolResultTexts = extraction.texts
		history.toolResultScanIncomplete = extraction.incomplete
		history.turnImages, _ = requestImageCounts(req)
	}
	return history
}

func cloneRoutingMetadata(values map[string]string) map[string]string {
	if len(values) == 0 {
		return nil
	}
	cloned := make(map[string]string, len(values))
	for key, value := range values {
		cloned[key] = value
	}
	return cloned
}
