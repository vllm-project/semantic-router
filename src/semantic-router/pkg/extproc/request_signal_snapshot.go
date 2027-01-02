package extproc

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routinginput"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/decisionmedia"
)

// requestSignalSnapshot contains the protocol-neutral facts consumed by
// routing signals. It deliberately excludes wire JSON, provider fields, raw
// media bytes and tool schemas. DecisionMedia holds ephemeral references only,
// omitted from serialization; it is not a replay field.
// Tool-result text is confined to the dedicated Guard
// projection; it is not added to the general semantic signal text.
type requestSignalSnapshot struct {
	Model             string
	Stream            bool
	UserContent       string
	PriorUserMessages []string
	NonUserMessages   []string
	JailbreakInput    *classification.JailbreakInput
	HasAssistantReply bool
	LastUserHasText   bool
	DecisionMedia     []*decisionmedia.Source `json:"-"`
	FirstImageURL     string
	FirstAudio        string
	// Turns are the user and assistant messages with text, in order; the
	// last user one is the current turn (PriorTurns). Images are every image
	// the request carries (requestImages); UserVideos are every video the
	// request carries (requestVideos), unreadable ones as empty strings.
	Turns             []classification.ConversationTurn
	Images            []string
	CurrentUserImages []string
	UserVideos        []string
	// InputModality holds the structural input-modality counts for the
	// input_modality signal family, scoped to user messages.
	InputModality classification.InputModalityFacts
	Metadata      map[string]string

	ContextTokenFloor      int
	ContextEquivalentBytes int
	ContextReserveTokens   int

	HasDeveloperMessage       bool
	UserMessageCount          int
	AssistantMessageCount     int
	SystemMessageCount        int
	ToolMessageCount          int
	ToolDefinitionCount       int
	ToolChoiceRequired        bool
	ToolChoiceNone            bool
	AssistantToolCallCount    int
	ToolResultCount           int
	LastAssistantToolNames    []string
	LastAssistantToolArgs     []string
	LastMessageRole           string
	LastMessageToolResult     bool
	LastMessageFlowToolResult bool
	LastAssistantToolCall     bool
	LastUserAfterToolResult   bool
	ToolFailures              classification.ToolFailureCount
	// InvalidToolCalls is the invalid_tool_call fact: tool calls in the last
	// assistant message whose arguments miss a required property of the tool
	// they name (or are not a JSON object at all).
	InvalidToolCalls int
	// TurnOutcomes reads the failed_test_result, interrupted_turn and
	// repeated_instruction facts.
	TurnOutcomes classification.TurnOutcomeScan
	// TurnToolResults and TurnToolFailures count the current user turn's
	// tool results and those that failed, for the session's routing memory.
	TurnToolResults  int
	TurnToolFailures int
	// StartsInstruction is whether the request ends with a user instruction:
	// a user message without tool results that is not only an interrupt
	// marker.
	StartsInstruction bool
	// sourceFormat is the request's wire format and toolCalls its tool calls
	// by ID, from which ToolFailures reads what each result answers.
	sourceFormat llmprotocol.WireFormat
	toolCalls    map[string]*llmprotocol.ToolCall

	RoutingInput routinginput.Outcome
}

// PriorTurns are the user and assistant turns before the current user turn.
func (r *requestSignalSnapshot) PriorTurns() []classification.ConversationTurn {
	for index := len(r.Turns) - 1; index >= 0; index-- {
		if r.Turns[index].Role == string(llmprotocol.RoleUser) {
			return append([]classification.ConversationTurn(nil), r.Turns[:index]...)
		}
	}
	return append([]classification.ConversationTurn(nil), r.Turns...)
}

func recordNonUserSignalMessage(result *requestSignalSnapshot, role string, text string) {
	if text == "" {
		return
	}
	result.NonUserMessages = append(result.NonUserMessages, text)
	if role == "assistant" {
		result.HasAssistantReply = true
	}
}
