package extproc

import (
	"context"
	"net/url"
	"slices"
	"strings"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

const routerReplayTrajectoryPath = routerReplayAPIBasePath + "/trajectory"

type trajectoryFunctionCall = routerreplay.TrajectoryFunctionCall

type trajectoryToolCall = routerreplay.TrajectoryToolCall

type trajectoryMessage = routerreplay.TrajectoryMessage

type routerReplayTrajectoryResponse = routerreplay.TrajectoryResponse

// handleRouterReplayTrajectoryAPI serves GET /api/v1/observability/replays/trajectory?session_id={id}.
// It converts stored ToolTrace steps into a flat OpenAI Chat Completions message list.
// Multiple HTTP requests made by one agent turn are cumulative snapshots; the most
// complete snapshot is selected before messages are emitted.
func (r *OpenAIRouter) handleRouterReplayTrajectoryAPI(
	ctx context.Context,
	method string,
	rawQuery string,
) *ext_proc.ProcessingResponse {
	if method != "GET" {
		return r.createErrorResponse(405, "method not allowed")
	}

	values, err := url.ParseQuery(rawQuery)
	if err != nil {
		return r.createErrorResponse(400, "invalid query parameters")
	}

	sessionID := strings.TrimSpace(values.Get("session_id"))
	if sessionID == "" {
		return r.createErrorResponse(400, "session_id is required")
	}

	recipe, scoped := values.Get("recipe"), values.Has("recipe")
	var recipeFilter *string
	if scoped {
		recipeFilter = &recipe
	}
	records, err := r.queryRouterReplaySession(ctx, sessionID, recipeFilter)
	if err != nil {
		return r.createErrorResponse(500, "router replay storage query failed")
	}
	if !scoped {
		for index, record := range records {
			if index > 0 && record.Recipe != recipe {
				return r.createErrorResponse(400, "recipe is required when a session spans multiple recipes")
			}
			recipe = record.Recipe
		}
	}
	records = filterTrajectoryRecordsByRecipe(records, recipe)
	// The storage query returns newest-first; trajectory needs chronological order.
	reverseRoutingRecords(records)
	turns := buildTrajectoryTurns(records)

	payload := routerReplayTrajectoryResponse{
		Object:      "router_replay.trajectory",
		SessionID:   sessionID,
		Recipe:      recipe,
		RecordCount: len(records),
		TurnCount:   len(turns),
		Messages:    buildTrajectoryMessages(turns),
		Routes:      buildTrajectoryRoutes(records),
	}
	return r.createJSONResponse(200, payload)
}

// filterTrajectoryRecordsBySession returns records captured for one logical session.
func filterTrajectoryRecordsBySession(
	records []routerreplay.RoutingRecord,
	sessionID string,
) []routerreplay.RoutingRecord {
	matched := make([]routerreplay.RoutingRecord, 0)
	for _, record := range records {
		if record.SessionID == sessionID {
			matched = append(matched, record)
		}
	}
	return matched
}

func reverseRoutingRecords(records []routerreplay.RoutingRecord) {
	slices.Reverse(records)
}

type trajectoryTurn struct {
	ConversationID string
	Index          int
	Steps          []routerreplay.ToolTraceStep
	// openingInput counts the user inputs up to the one that opened the turn.
	openingInput int
}

// buildTrajectoryTurns collapses the cumulative HTTP requests made by an agent
// loop into one complete trace per conversation and user turn. Later tool-loop
// requests include prior calls and results, so the richest snapshot is authoritative.
func buildTrajectoryTurns(records []routerreplay.RoutingRecord) []trajectoryTurn {
	turns := make([]trajectoryTurn, 0)
	type turnKey struct {
		conversationID string
		index          int
	}
	turnByIndex := make(map[turnKey]int)
	for _, record := range records {
		// An approval review quotes the session's transcript to its reviewer;
		// that copy is not another turn of the conversation.
		if record.ToolTrace == nil || len(record.ToolTrace.Steps) == 0 || !record.RequestKind.IsTurn() {
			continue
		}

		key := turnKey{conversationID: record.ConversationID, index: record.TurnIndex}
		turnPosition, exists := turnByIndex[key]
		if !exists {
			// The first request of a turn ends with the input that opened it.
			// Later requests add tool results after it, sometimes with text.
			opening := countTrajectoryUserInputs(record.ToolTrace.Steps)
			turnByIndex[key] = len(turns)
			turns = append(turns, trajectoryTurn{
				ConversationID: record.ConversationID,
				Index:          record.TurnIndex,
				Steps:          trajectoryStepsFromUserInput(record.ToolTrace.Steps, opening),
				openingInput:   opening,
			})
			continue
		}

		steps := trajectoryStepsFromUserInput(record.ToolTrace.Steps, turns[turnPosition].openingInput)
		if trajectorySnapshotScore(steps) >= trajectorySnapshotScore(turns[turnPosition].Steps) {
			turns[turnPosition].Steps = steps
		}
	}
	return turns
}

func trajectorySnapshotScore(steps []routerreplay.ToolTraceStep) int {
	score := len(steps)
	for _, step := range steps {
		switch step.Type {
		case replayToolStepAssistantFinalResponse:
			score += 10_000
		case replayToolStepClientToolResult:
			score += 100
		case replayToolStepAssistantToolCall:
			score += 10
		}
	}
	return score
}

// buildTrajectoryMessages converts replay records into an OpenAI-format message list.
// Consecutive assistant_tool_call steps are coalesced into a single assistant message
// with multiple tool_calls, matching OpenAI's expected format.
func buildTrajectoryMessages(turns []trajectoryTurn) []trajectoryMessage {
	messages := make([]trajectoryMessage, 0)
	var pendingToolCalls []trajectoryToolCall
	pendingTurnIndex := 0
	pendingConversationID := ""

	flushToolCalls := func() {
		if len(pendingToolCalls) == 0 {
			return
		}
		messages = append(messages, trajectoryMessage{
			Role:           "assistant",
			ToolCalls:      pendingToolCalls,
			TurnIndex:      pendingTurnIndex,
			ConversationID: pendingConversationID,
		})
		pendingToolCalls = nil
	}

	for _, turn := range turns {
		for _, step := range turn.Steps {
			if step.Type == replayToolStepAssistantToolCall {
				if len(pendingToolCalls) > 0 && (pendingTurnIndex != turn.Index || pendingConversationID != turn.ConversationID) {
					flushToolCalls()
				}
				pendingTurnIndex = turn.Index
				pendingConversationID = turn.ConversationID
				pendingToolCalls = append(pendingToolCalls, trajectoryToolCall{
					ID:   step.ToolCallID,
					Type: "function",
					Function: trajectoryFunctionCall{
						Name:      step.ToolName,
						Arguments: step.Arguments,
					},
				})
				continue
			}
			flushToolCalls()
			if msg := trajectoryMessageFromStep(step, turn.Index); msg != nil {
				msg.ConversationID = turn.ConversationID
				messages = append(messages, *msg)
			}
		}
	}
	flushToolCalls()
	return messages
}

func countTrajectoryUserInputs(steps []routerreplay.ToolTraceStep) int {
	count := 0
	for _, step := range steps {
		if step.Type == replayToolStepUserInput {
			count++
		}
	}
	return count
}

// trajectoryStepsFromUserInput projects the current user turn from the semantic
// trace, starting at its n-th user input, or at the last one when the trace
// has fewer. Individual records retain their full input history, but earlier
// user turns must not be emitted again under the current turn's index. With no
// visible user boundary, preserve the available trace without inferring one.
// Stored public wire bodies are never reparsed as an implicit canonical protocol.
func trajectoryStepsFromUserInput(steps []routerreplay.ToolTraceStep, n int) []routerreplay.ToolTraceStep {
	start, seen := 0, 0
	for index, step := range steps {
		if step.Type == replayToolStepUserInput {
			start, seen = index, seen+1
			if seen == n {
				break
			}
		}
	}
	return append([]routerreplay.ToolTraceStep(nil), steps[start:]...)
}

func trajectoryMessageFromStep(step routerreplay.ToolTraceStep, turnIndex int) *trajectoryMessage {
	switch step.Type {
	case replayToolStepUserInput:
		return &trajectoryMessage{Role: "user", Content: step.Text, ContentTruncated: step.Truncated, TurnIndex: turnIndex}
	case replayToolStepClientToolResult:
		// Captured results live in Output; records written before results
		// were redacted carried them in Text.
		content := step.Output
		if content == "" {
			content = step.Text
		}
		return &trajectoryMessage{
			Role:             "tool",
			Content:          content,
			ToolCallID:       step.ToolCallID,
			ToolName:         step.ToolName,
			ContentTruncated: step.Output != "" && step.Truncated,
			TurnIndex:        turnIndex,
		}
	case replayToolStepAssistantFinalResponse:
		return &trajectoryMessage{Role: "assistant", Content: step.Text, ContentTruncated: step.Truncated, TurnIndex: turnIndex}
	default:
		return nil
	}
}
