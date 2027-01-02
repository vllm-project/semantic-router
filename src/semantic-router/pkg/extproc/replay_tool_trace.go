package extproc

import (
	"encoding/json"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
)

const (
	replayToolStepUserInput              = "user_input"
	replayToolStepAssistantToolCall      = "assistant_tool_call"
	replayToolStepClientToolResult       = "client_tool_result"
	replayToolStepAssistantFinalResponse = "assistant_final_response"
	replayToolStepAssistantReasoningDone = "assistant_reasoning_complete"

	replayToolSourceRequest  = routerreplay.ToolTraceSourceRequest
	replayToolSourceResponse = routerreplay.ToolTraceSourceResponse
	replayToolSourceStream   = routerreplay.ToolTraceSourceStream
)

// extractSemanticPromptAndTools captures replay metadata from the semantic
// request before recorder truncation. Wire bodies are never reparsed here.
func extractSemanticPromptAndTools(request *llmprotocol.Request) (prompt string, toolDefs string) {
	if request == nil {
		return "", ""
	}
	for index := len(request.Messages) - 1; index >= 0; index-- {
		if request.Messages[index].Role == llmprotocol.RoleUser {
			prompt = semanticText(request.Messages[index].Content)
			break
		}
	}
	if len(request.Tools) > 0 {
		if encoded, err := json.Marshal(request.Tools); err == nil {
			toolDefs = string(encoded)
		}
	}
	return prompt, toolDefs
}

// replaySafeSemanticRequest clones the request's message content while
// removing tool-result payloads. Replay keeps the request shape and bounded
// tool identifiers, but raw tool output can contain PII and must not be
// persisted in either RequestBody or Prompt unless the route explicitly
// captures tool results.
func replaySafeSemanticRequest(request llmprotocol.Request) llmprotocol.Request {
	sanitized := request
	sanitized.Messages = replaySafeMessages(request.Messages)
	sanitized.Instructions = replaySafeInstructionBlocks(request.Instructions)
	return sanitized
}

func replaySafeMessages(messages []llmprotocol.Message) []llmprotocol.Message {
	if messages == nil {
		return nil
	}
	sanitized := make([]llmprotocol.Message, len(messages))
	for i, message := range messages {
		sanitized[i] = message
		sanitized[i].Content = replaySafeContents(message.Content)
	}
	return sanitized
}

func replaySafeInstructionBlocks(blocks []llmprotocol.InstructionBlock) []llmprotocol.InstructionBlock {
	if blocks == nil {
		return nil
	}
	sanitized := make([]llmprotocol.InstructionBlock, len(blocks))
	for i, block := range blocks {
		sanitized[i] = block
		sanitized[i].Content = replaySafeContents(block.Content)
	}
	return sanitized
}

func replaySafeContents(contents []llmprotocol.Content) []llmprotocol.Content {
	if contents == nil {
		return nil
	}
	sanitized := make([]llmprotocol.Content, len(contents))
	for i, content := range contents {
		sanitized[i] = content
		if content.Kind == llmprotocol.ContentServerTool {
			sanitized[i].Raw = replaySafeServerToolBlock(content.Raw)
			continue
		}
		if content.Kind != llmprotocol.ContentToolResult || content.ToolResult == nil {
			continue
		}
		result := *content.ToolResult
		result.Content = nil
		sanitized[i].ToolResult = &result
	}
	return sanitized
}

// replaySafeServerToolBlock keeps the metadata of a server tool result and
// drops what the tool returned. The call, server_tool_use, holds no result.
// A block it cannot read is emptied.
func replaySafeServerToolBlock(raw json.RawMessage) json.RawMessage {
	var block map[string]json.RawMessage
	if json.Unmarshal(raw, &block) != nil {
		return nil
	}
	var kind string
	_ = json.Unmarshal(block["type"], &kind)
	if kind == "server_tool_use" {
		return raw
	}
	for key := range block {
		if !serverToolResultMetadata[key] {
			delete(block, key)
		}
	}
	kept, err := json.Marshal(block)
	if err != nil {
		return nil
	}
	return kept
}

//nolint:gocognit // Trace construction exhaustively preserves ordered neutral tool lifecycle events.
func buildReplayRequestToolTrace(ctx *RequestContext) *routerreplay.ToolTrace {
	if ctx == nil || ctx.SemanticRequest == nil {
		return nil
	}
	steps := make([]routerreplay.ToolTraceStep, 0, len(ctx.SemanticRequest.Messages))
	apiType := string(ctx.SourceFormat)
	captureResults := replayCapturesToolResults(ctx)
	for _, message := range ctx.SemanticRequest.Messages {
		role := string(message.Role)
		if message.Role == llmprotocol.RoleUser {
			if text := strings.TrimSpace(semanticText(message.Content)); text != "" {
				steps = append(steps, routerreplay.ToolTraceStep{
					Type: replayToolStepUserInput, Source: replayToolSourceRequest,
					Role: role, Text: text, APIType: apiType,
				})
			}
		}
		for _, content := range message.Content {
			switch content.Kind {
			case llmprotocol.ContentToolCall:
				if content.ToolCall == nil {
					continue
				}
				steps = append(steps, replayToolCallStep(
					replayToolSourceRequest, role, apiType, *content.ToolCall,
				))
			case llmprotocol.ContentToolResult:
				if content.ToolResult == nil {
					continue
				}
				steps = append(steps, replayToolResultStep(
					replayToolSourceRequest, role, apiType, *content.ToolResult, captureResults,
				))
			}
		}
	}
	trace := newReplayToolTrace(steps)
	if offered := replayOfferedTools(ctx.SemanticRequest.Tools); len(offered) > 0 {
		if trace == nil {
			trace = &routerreplay.ToolTrace{}
		}
		trace.OfferedTools = offered
	}
	return trace
}

func buildReplayResponseToolTrace(
	ctx *RequestContext,
	_ []byte,
) *routerreplay.ToolTrace {
	if ctx == nil || ctx.SemanticResponse == nil {
		return nil
	}
	source := replayToolSourceResponse
	if ctx.ExpectStreamingResponse || ctx.IsStreamingResponse {
		source = replayToolSourceStream
	}
	return buildReplaySemanticResponseToolTrace(ctx.SemanticResponse, source, string(ctx.SourceFormat))
}

//nolint:cyclop // Trace construction exhaustively preserves ordered neutral response items.
func buildReplaySemanticResponseToolTrace(
	response *llmprotocol.Response,
	source string,
	apiType string,
) *routerreplay.ToolTrace {
	if response == nil {
		return nil
	}
	steps := make([]routerreplay.ToolTraceStep, 0, len(response.Output)+1)
	hasVisibleText := false
	hasReasoning := false
	for _, output := range response.Output {
		role := string(output.Role)
		if role == "" {
			role = string(llmprotocol.RoleAssistant)
		}
		for _, content := range output.Content {
			switch content.Kind {
			case llmprotocol.ContentToolCall:
				if content.ToolCall != nil {
					steps = append(steps, replayToolCallStep(source, role, apiType, *content.ToolCall))
				}
			case llmprotocol.ContentText, llmprotocol.ContentRefusal:
				if text := strings.TrimSpace(content.Text); text != "" {
					hasVisibleText = true
					steps = append(steps, routerreplay.ToolTraceStep{
						Type: replayToolStepAssistantFinalResponse, Source: source,
						Role: role, Text: text, APIType: apiType,
					})
				}
			case llmprotocol.ContentReasoning:
				hasReasoning = hasReasoning || content.Text != "" || content.Signature != ""
			}
		}
	}
	if hasReasoning && !hasVisibleText {
		steps = append(steps, routerreplay.ToolTraceStep{
			Type: replayToolStepAssistantReasoningDone, Source: source,
			Role: string(llmprotocol.RoleAssistant), APIType: apiType,
		})
	}
	return newReplayToolTrace(steps)
}

func buildReplayStreamingToolTrace(ctx *RequestContext) *routerreplay.ToolTrace {
	if ctx == nil {
		return nil
	}
	return buildReplaySemanticResponseToolTrace(
		ctx.SemanticResponse,
		replayToolSourceStream,
		string(ctx.SourceFormat),
	)
}

// replayToolCallStep records a call by the name the backend saw. A call
// restored to its Responses namespace for the client keeps the flat name, so a
// tool has one name across request history and response.
func replayToolCallStep(source, role, apiType string, call llmprotocol.ToolCall) routerreplay.ToolTraceStep {
	name := call.Name
	if call.Namespace != "" {
		name = llmprotocol.FlattenToolName(call.Namespace, call.Name)
	}
	return routerreplay.ToolTraceStep{
		Type: replayToolStepAssistantToolCall, Source: source, Role: role,
		ToolName: name, ToolCallID: call.ID,
		Arguments: call.Arguments, RawArguments: call.Arguments, APIType: apiType,
	}
}

// replayToolResultStep keeps the result's text in Output, which the recorder
// bounds by max_tool_trace_bytes, only when the route captures tool results.
func replayToolResultStep(
	source, role, apiType string,
	result llmprotocol.ToolResult,
	captureContent bool,
) routerreplay.ToolTraceStep {
	step := routerreplay.ToolTraceStep{
		Type: replayToolStepClientToolResult, Source: source, Role: role,
		ToolCallID: result.CallID, APIType: apiType,
		Status: replayToolResultStatus(result), ContentRedacted: true,
	}
	if captureContent {
		step.Output, step.ContentRedacted = semanticText(result.Content), false
	}
	return step
}

func replayCapturesToolResults(ctx *RequestContext) bool {
	return ctx != nil && ctx.RouterReplayPluginConfig.CapturesToolResults()
}

func replayToolResultStatus(result llmprotocol.ToolResult) string {
	if result.IsError != nil && *result.IsError {
		return "failed"
	}
	return "succeeded"
}

func mergeReplayToolTraces(
	left *routerreplay.ToolTrace,
	right *routerreplay.ToolTrace,
) *routerreplay.ToolTrace {
	switch {
	case left == nil:
		return cloneReplayToolTraceForRecord(right)
	case right == nil:
		return cloneReplayToolTraceForRecord(left)
	}

	steps := append([]routerreplay.ToolTraceStep(nil), left.Steps...)
	for _, step := range right.Steps {
		if len(steps) > 0 && replayToolTraceStepsEqual(steps[len(steps)-1], step) {
			continue
		}
		steps = append(steps, step)
	}
	merged := newReplayToolTrace(steps)
	if merged == nil && len(left.OfferedTools)+len(right.OfferedTools) > 0 {
		merged = &routerreplay.ToolTrace{}
	}
	if merged != nil {
		merged.StepsTruncated = left.StepsTruncated || right.StepsTruncated
		merged.DroppedStepCount = left.DroppedStepCount + right.DroppedStepCount
		merged.OfferedTools = append([]string(nil), left.OfferedTools...)
		if len(merged.OfferedTools) == 0 {
			merged.OfferedTools = append([]string(nil), right.OfferedTools...)
		}
	}
	return merged
}

// replayOfferedTools names the tools a request offered the model, an MCP or
// namespaced tool by its flat name with its server, at most store.MaxOfferedTools.
func replayOfferedTools(tools []llmprotocol.Tool) []string {
	var names []string
	for _, tool := range tools {
		name := tool.Name
		if tool.Namespace != "" && tool.LocalName != "" {
			name = llmprotocol.FlattenToolName(tool.Namespace, tool.LocalName)
		}
		if name != "" && len(names) < store.MaxOfferedTools {
			names = append(names, name)
		}
	}
	return names
}

func newReplayToolTrace(steps []routerreplay.ToolTraceStep) *routerreplay.ToolTrace {
	if len(steps) == 0 {
		return nil
	}
	clonedSteps := append([]routerreplay.ToolTraceStep(nil), steps...)
	flowParts := make([]string, 0, len(clonedSteps))
	toolNames := make([]string, 0, len(clonedSteps))
	seenToolNames := make(map[string]struct{})
	lastFlowLabel := ""
	for _, step := range clonedSteps {
		label := replayToolTraceStepLabel(step.Type)
		if label != "" && label != lastFlowLabel {
			flowParts = append(flowParts, label)
			lastFlowLabel = label
		}
		if step.ToolName == "" {
			continue
		}
		if _, ok := seenToolNames[step.ToolName]; ok {
			continue
		}
		seenToolNames[step.ToolName] = struct{}{}
		toolNames = append(toolNames, step.ToolName)
	}
	return &routerreplay.ToolTrace{
		Flow:      strings.Join(flowParts, " -> "),
		Stage:     replayToolTraceStepLabel(clonedSteps[len(clonedSteps)-1].Type),
		ToolNames: toolNames,
		Steps:     clonedSteps,
	}
}

func cloneReplayToolTraceForRecord(trace *routerreplay.ToolTrace) *routerreplay.ToolTrace {
	if trace == nil {
		return nil
	}
	cloned := *trace
	cloned.ToolNames = append([]string(nil), trace.ToolNames...)
	cloned.OfferedTools = append([]string(nil), trace.OfferedTools...)
	cloned.Steps = append([]routerreplay.ToolTraceStep(nil), trace.Steps...)
	return &cloned
}

func replayToolTraceStepsEqual(left, right routerreplay.ToolTraceStep) bool {
	return left.Type == right.Type && left.Source == right.Source &&
		left.Role == right.Role && left.Text == right.Text &&
		left.ToolName == right.ToolName && left.ToolCallID == right.ToolCallID &&
		left.Status == right.Status && left.ContentRedacted == right.ContentRedacted &&
		left.Arguments == right.Arguments && left.RawArguments == right.RawArguments &&
		left.RawOutput == right.RawOutput && left.Output == right.Output &&
		left.APIType == right.APIType && left.Truncated == right.Truncated &&
		left.RawTruncated == right.RawTruncated
}

func replayToolTraceStepLabel(stepType string) string {
	switch stepType {
	case replayToolStepUserInput:
		return "User Query"
	case replayToolStepAssistantToolCall:
		return "LLM Tool Call"
	case replayToolStepClientToolResult:
		return "Client Tool Result"
	case replayToolStepAssistantFinalResponse:
		return "LLM Final Response"
	case replayToolStepAssistantReasoningDone:
		return "LLM Reasoning Complete"
	default:
		return ""
	}
}
