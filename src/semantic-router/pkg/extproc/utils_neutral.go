package extproc

import (
	"cmp"
	"math"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routinginput"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/decisionmedia"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/imageurl"
)

// semanticAssistantContent returns the ordered, client-visible assistant
// output from the primary alternative: text, refusals, and each tool call's
// name and arguments. Reasoning stays separate: guardrails and memory must
// not mistake hidden chain-of-thought for the delivered answer.
func semanticAssistantContent(response *llmprotocol.Response) string {
	return response.AssistantText(nil)
}

// semanticAlternativeContents returns each alternative rendered like the
// primary answer, in order: the choices after the first that a Chat client
// receives.
func semanticAlternativeContents(response *llmprotocol.Response) []string {
	if response == nil {
		return nil
	}
	contents := make([]string, 0, len(response.Alternatives))
	for _, alternative := range response.Alternatives {
		contents = append(contents, (&llmprotocol.Response{Output: alternative}).AssistantText(nil))
	}
	return contents
}

// prependSemanticOutputText writes prefix and a blank line at the head of one
// choice: in front of its first assistant text or refusal block, and nowhere
// else. That block's citations move by the inserted code points, so each
// still covers the text it covered before.
func prependSemanticOutputText(output []llmprotocol.OutputItem, prefix string) bool {
	head := prefix + "\n\n"
	for itemIndex := range output {
		if output[itemIndex].Role != llmprotocol.RoleAssistant {
			continue
		}
		for contentIndex := range output[itemIndex].Content {
			content := &output[itemIndex].Content[contentIndex]
			if content.Kind != llmprotocol.ContentText && content.Kind != llmprotocol.ContentRefusal {
				continue
			}
			content.Text = head + content.Text
			if len(content.Citations) > 0 {
				shift := int64(utf8.RuneCountInString(head))
				content.Citations = slices.Clone(content.Citations)
				for index := range content.Citations {
					content.Citations[index].StartIndex += shift
					content.Citations[index].EndIndex += shift
				}
			}
			return true
		}
	}
	return false
}

// extractSemanticRequestSignals derives routing facts from the neutral request
// as sent, ignoring routing_input and who wrote its user messages.
func extractSemanticRequestSignals(request *llmprotocol.Request) *requestSignalSnapshot {
	return extractSemanticRequestSignalsWith(request, nil, nil)
}

// extractSemanticRequestSignalsWith derives routing facts from the neutral
// request accepted at ingress. Wire-specific JSON walkers are confined to
// codecs. The selector applies routing_input, and what the harness among
// authors wrote is left out too: user text and conversation facts describe the
// routing view, while the jailbreak input and the context estimate keep the
// request as sent. What the user wrote is the user's in all but the estimate,
// also when it came with a tool's results (ownUserMessages).
func extractSemanticRequestSignalsWith(request *llmprotocol.Request, selector *routinginput.Selector, authors *turnAuthors) *requestSignalSnapshot {
	routed := *request
	routed.Messages = ownUserMessages(request.Messages)
	result := &requestSignalSnapshot{
		Model: request.Model, Stream: request.Stream,
		DecisionMedia:  decisionmedia.FromRequest(request),
		JailbreakInput: extractJailbreakInput(&routed),
		sourceFormat:   request.Trusted.SourceFormat,
		toolCalls:      map[string]*llmprotocol.ToolCall{},
	}
	switch request.ToolChoice.Mode {
	case llmprotocol.ToolChoiceRequired, llmprotocol.ToolChoiceNamed:
		result.ToolChoiceRequired = true
	case llmprotocol.ToolChoiceNone:
		result.ToolChoiceNone = true
	}
	if len(request.Metadata) > 0 {
		result.Metadata = make(map[string]string, len(request.Metadata))
		for key, value := range request.Metadata {
			result.Metadata[key] = value
		}
	}
	for _, instruction := range request.Instructions {
		text := semanticText(instruction.Content)
		if instruction.Role == llmprotocol.RoleDeveloper {
			result.HasDeveloperMessage = true
		} else {
			result.SystemMessageCount++
		}
		recordNonUserSignalMessage(result, string(instruction.Role), text)
	}
	routing := selector.Walk(routingUserTexts(routed.Messages, authors)...)
	for index, message := range routed.Messages {
		if givesRoutingText(message) {
			var skipped bool
			if message, skipped = routedUserMessage(routing, index, message); skipped {
				// It starts no turn, but it can say that the user stopped the last.
				result.TurnOutcomes.User(semanticText(message.Content), true)
				continue
			}
		}
		consumeSemanticMessage(result, message)
	}
	result.RoutingInput = routing.Outcome()
	if len(routed.Messages) != len(request.Messages) {
		// The index counts the view's messages, and the cache takes it for the request's.
		result.RoutingInput.MessageIndex = -1
	}
	result.Images, result.CurrentUserImages = requestImages(request)
	result.UserVideos = requestVideos(request)
	result.ToolDefinitionCount = len(request.Tools)
	// The Responses codec decodes a hosted image_generation tool into
	// ImageGeneration, not Tools, but the client still declared a tool.
	if request.ImageGeneration != nil {
		result.ToolDefinitionCount++
	}
	result.InvalidToolCalls = classification.InvalidRecentToolCalls(request)
	estimate := llmprotocol.EstimateInput(request)
	result.ContextTokenFloor = estimate.Tokens
	result.ContextEquivalentBytes = estimate.EquivalentBytes
	result.ContextReserveTokens = estimate.ReserveTokens
	return result
}

//nolint:gocognit,cyclop,funlen // Signal extraction walks the complete neutral message content vocabulary.
func consumeSemanticMessage(result *requestSignalSnapshot, message llmprotocol.Message) {
	previousRole := result.LastMessageRole
	previousWasTool := result.LastMessageToolResult || previousRole == string(llmprotocol.RoleTool)
	role := string(message.Role)
	text := semanticText(message.Content)
	// Like the request's instructions, a system or developer message inside
	// the conversation is not a turn: the last-message facts stay those of the
	// user turn or tool result it follows.
	if !isInstructionRole(message.Role) {
		result.LastMessageRole = role
		result.LastMessageToolResult = false
		result.LastMessageFlowToolResult = false
		result.LastAssistantToolCall = false
		result.LastUserAfterToolResult = false
		result.StartsInstruction = message.Role == llmprotocol.RoleUser && !message.WithToolResults && classification.IsInstruction(text)
	}
	switch message.Role {
	case llmprotocol.RoleUser:
		result.UserMessageCount++
		result.LastUserAfterToolResult = previousWasTool
		if message.ToolResultMedia {
			// Its text is the client's label for a tool result's media: the
			// user wrote nothing, and the turn's tool loop goes on.
			result.LastUserHasText = false
			recordUserInputModalities(result, message.Content, "")
			break
		}
		result.LastUserHasText = strings.TrimSpace(text) != ""
		if !message.WithToolResults {
			result.ToolFailures = classification.ToolFailureCount{}
			result.TurnToolResults, result.TurnToolFailures = 0, 0
		}
		result.TurnOutcomes.User(text, message.WithToolResults)
		recordUserInputModalities(result, message.Content, text)

		if text != "" {
			if result.UserContent != "" {
				result.PriorUserMessages = append(result.PriorUserMessages, result.UserContent)
			}
			result.UserContent = text
			result.Turns = append(result.Turns, classification.ConversationTurn{Role: role, Text: text, WithToolResults: message.WithToolResults})
		}
	case llmprotocol.RoleAssistant:
		result.AssistantMessageCount++
		// Consecutive assistant messages are one turn: a Responses history
		// carries each call of a turn as its own item.
		if previousRole != string(llmprotocol.RoleAssistant) || previousWasTool {
			result.LastAssistantToolNames = nil
			result.LastAssistantToolArgs = nil
		}
		result.TurnOutcomes.Assistant()
		result.HasAssistantReply = result.HasAssistantReply || text != ""
		recordNonUserSignalMessage(result, role, text)
		if text != "" {
			result.Turns = append(result.Turns, classification.ConversationTurn{Role: role, Text: text})
		}
	case llmprotocol.RoleSystem:
		result.SystemMessageCount++
		recordNonUserSignalMessage(result, role, text)
	case llmprotocol.RoleDeveloper:
		result.HasDeveloperMessage = true
		recordNonUserSignalMessage(result, role, text)
	case llmprotocol.RoleTool:
		result.ToolMessageCount++
		result.LastMessageToolResult = true
	}
	for _, content := range message.Content {
		switch content.Kind {
		case llmprotocol.ContentImage:
			if result.FirstImageURL == "" {
				result.FirstImageURL = neutralInlineImageDataURL(content)
			}
		case llmprotocol.ContentAudio:
			if message.Role == llmprotocol.RoleUser && result.FirstAudio == "" {
				result.FirstAudio = neutralInlineAudioDataURL(content)
			}
		case llmprotocol.ContentToolCall:
			result.AssistantToolCallCount++
			if message.Role == llmprotocol.RoleAssistant {
				result.LastAssistantToolCall = true
			}
			if content.ToolCall != nil {
				result.toolCalls[content.ToolCall.ID] = content.ToolCall
			}
			if message.Role == llmprotocol.RoleAssistant && content.ToolCall != nil && content.ToolCall.Name != "" {
				result.LastAssistantToolNames = append(result.LastAssistantToolNames, content.ToolCall.Name)
				result.LastAssistantToolArgs = append(result.LastAssistantToolArgs, content.ToolCall.Arguments)
			}
		case llmprotocol.ContentToolResult:
			result.ToolResultCount++
			result.LastMessageToolResult = true
			if content.ToolResult == nil {
				continue
			}
			resultText := semanticText(content.ToolResult.Content)
			status := classification.ToolResultStatusOf(result.sourceFormat,
				result.toolCalls[content.ToolResult.CallID], content.ToolResult.IsError, resultText)
			result.ToolFailures.Observe(status)
			result.TurnOutcomes.ToolResult(resultText)
			result.TurnToolResults++
			if status == classification.ToolResultFailed {
				result.TurnToolFailures++
			}
			if looper.IsWorkflowToolCallID(content.ToolResult.CallID) {
				result.LastMessageFlowToolResult = true
			}
		}
	}
}

// neutralInlineImageDataURL returns the classifier-safe representation of one
// neutral image. Ingress codecs split inline data URIs into MediaType and Data;
// reconstructing them here preserves protocol neutrality without permitting
// the classifier to fetch remote URLs or read local paths.
func neutralInlineImageDataURL(content llmprotocol.Content) string {
	if canonical, ok := imageurl.CanonicalDataURL(content.URL); ok {
		return canonical
	}
	if content.MediaType == "" || content.Data == "" {
		return ""
	}
	candidate := "data:" + strings.ToLower(strings.TrimSpace(content.MediaType)) + ";base64," + content.Data
	canonical, ok := imageurl.CanonicalDataURL(candidate)
	if !ok {
		return ""
	}
	return canonical
}

// recordUserInputModalities counts the structural input modalities carried by
// one user message for the input_modality signal family. Only user turns
// count: they are the input the request asks the model to consume, and the
// classify/eval APIs scope their counts the same way. Text counts only when it
// has non-whitespace content, matching the classify walk. Media payloads are
// never inspected; only the neutral content kind matters.
func recordUserInputModalities(result *requestSignalSnapshot, contents []llmprotocol.Content, text string) {
	facts := &result.InputModality
	if strings.TrimSpace(text) != "" {
		facts.TextContentCount++
	}
	for _, content := range contents {
		switch content.Kind {
		case llmprotocol.ContentImage:
			facts.ImageContentCount++
		case llmprotocol.ContentAudio:
			facts.AudioContentCount++
		case llmprotocol.ContentVideo:
			facts.VideoContentCount++
		case llmprotocol.ContentFile:
			facts.FileContentCount++
		}
	}
}

func saturatingNeutralAdd(left, right int) int {
	if right > 0 && left > math.MaxInt-right {
		return math.MaxInt
	}
	return left + right
}

// requestImages returns every image the request as sent carries, in order, as
// base64 data URLs: each turn's, earlier ones included, and those in tool
// results and generated-image items, since the backend gets them all. Remote
// URLs and local paths never cross this boundary: such an image is an empty
// entry, so a rule that reads images is unknown rather than asked about the
// rest. The current-turn candidates that image_features reads come from the
// same walk, so an inline payload is normalized once per request rather than
// once per view.
func requestImages(request *llmprotocol.Request) (all []string, currentUser []string) {
	currentTurn := currentTurnStart(request.Messages)
	var consume func(contents []llmprotocol.Content, userTurn bool)
	consume = func(contents []llmprotocol.Content, userTurn bool) {
		for _, content := range contents {
			switch content.Kind {
			case llmprotocol.ContentImage:
				normalized := neutralInlineImageDataURL(content)
				all = append(all, normalized)
				// The current turn's candidates are its top-level user images,
				// in order, bounded so the decoder work stays capped. Codecs can
				// split a turn across messages, so the shared boundary decides
				// which messages are current; nested tool-result images never
				// count.
				if userTurn && len(currentUser) < classification.MaxImageFeatureCandidates {
					currentUser = append(currentUser, normalized)
				}
			case llmprotocol.ContentGeneratedImage:
				if generated := content.GeneratedImage; generated != nil && generated.Result != nil && *generated.Result != "" {
					format := "image/" + cmp.Or(generated.OutputFormat, "png")
					all = append(all, neutralInlineImageDataURL(llmprotocol.Content{MediaType: format, Data: *generated.Result}))
				}
			case llmprotocol.ContentToolResult:
				if content.ToolResult != nil {
					consume(content.ToolResult.Content, false)
				}
			}
		}
	}
	for _, instruction := range request.Instructions {
		consume(instruction.Content, false)
	}
	for index, message := range request.Messages {
		consume(message.Content, index >= currentTurn && message.Role == llmprotocol.RoleUser)
	}
	return all, currentUser
}

// requestVideos are every video the request as sent carries, in any turn or
// tool result, in order, as data URLs. A video that is not an inline base64
// data URL (a remote URL, a local path) carries as the empty string, so the
// reader can report the input incomplete; the wire reader drops empty ones.
func requestVideos(request *llmprotocol.Request) []string {
	var videos []string
	var consume func([]llmprotocol.Content)
	consume = func(contents []llmprotocol.Content) {
		for _, content := range contents {
			switch content.Kind {
			case llmprotocol.ContentVideo:
				videos = append(videos, neutralInlineVideoDataURL(content))
			case llmprotocol.ContentToolResult:
				if content.ToolResult != nil {
					consume(content.ToolResult.Content)
				}
			}
		}
	}
	for _, instruction := range request.Instructions {
		consume(instruction.Content)
	}
	for _, message := range request.Messages {
		consume(message.Content)
	}
	return videos
}

// neutralInlineVideoDataURL returns an inline video as a base64 data URL.
func neutralInlineVideoDataURL(content llmprotocol.Content) string {
	if content.Data != "" && strings.HasPrefix(strings.ToLower(content.MediaType), "video/") {
		return "data:" + strings.ToLower(content.MediaType) + ";base64," + content.Data
	}
	if strings.HasPrefix(strings.ToLower(content.URL), "data:video/") && strings.Contains(content.URL, ";base64,") {
		return content.URL
	}
	return ""
}

// Inline audio remains protocol-neutral and is decoded only if an audio rule
// consumes it. URLs and local filesystem references never cross this boundary.
func neutralInlineAudioDataURL(content llmprotocol.Content) string {
	if content.Data != "" && strings.HasPrefix(strings.ToLower(content.MediaType), "audio/") {
		return "data:" + strings.ToLower(content.MediaType) + ";base64," + content.Data
	}
	if strings.HasPrefix(strings.ToLower(content.URL), "data:audio/") && strings.Contains(content.URL, ";base64,") {
		return content.URL
	}
	return ""
}
