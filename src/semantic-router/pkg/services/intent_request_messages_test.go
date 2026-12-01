package services

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func mustMessageContent(t *testing.T, value interface{}) json.RawMessage {
	t.Helper()
	data, err := json.Marshal(value)
	require.NoError(t, err)
	return data
}

func TestIntentRequestResolveSignalInput_UsesMessagesConversationHistory(t *testing.T) {
	req := IntentRequest{
		Messages: []IntentMessage{
			{
				Role:    "system",
				Content: mustMessageContent(t, "You are a careful tutor."),
			},
			{
				Role:    "user",
				Content: mustMessageContent(t, "Explain inflation vs recession in plain English."),
			},
			{
				Role:    "assistant",
				Content: mustMessageContent(t, "Inflation means prices rise over time."),
			},
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]string{
					{"type": "text", "text": "That was not clear."},
					{"type": "text", "text": "Explain inflation vs recession in plain English."},
				}),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, "That was not clear. Explain inflation vs recession in plain English.", input.evaluationText)
	assert.Equal(t, input.evaluationText, input.currentUserText)
	assert.Equal(t, []string{"Explain inflation vs recession in plain English."}, input.priorUserMessages)
	assert.Equal(t, []string{"You are a careful tutor.", "Inflation means prices rise over time."}, input.nonUserMessages)
	assert.True(t, input.hasAssistantReply)
	assert.Equal(
		t,
		"You are a careful tutor. Inflation means prices rise over time. That was not clear. Explain inflation vs recession in plain English.",
		input.contextText,
	)
}

func TestIntentRequestResolveSignalInput_ExtractsConversationAndToolFacts(t *testing.T) {
	req := IntentRequest{
		Tools: []json.RawMessage{
			mustMessageContent(t, map[string]any{"type": "function", "name": "search"}),
			mustMessageContent(t, map[string]any{"type": "function", "name": "edit"}),
		},
		Messages: []IntentMessage{
			{Role: "developer", Content: mustMessageContent(t, "Use tools when needed.")},
			{Role: "user", Content: mustMessageContent(t, "Investigate the failure.")},
			{
				Role:      "assistant",
				Content:   mustMessageContent(t, ""),
				ToolCalls: []json.RawMessage{mustMessageContent(t, map[string]any{"id": "call-1"})},
			},
			{Role: "tool", ToolCallID: "call-1", Content: mustMessageContent(t, "failure log")},
			{Role: "user", Content: mustMessageContent(t, "Now implement the fix.")},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	facts := input.conversationFacts
	assert.True(t, facts.HasDeveloperMessage)
	assert.Equal(t, 2, facts.UserMessageCount)
	assert.Equal(t, 1, facts.AssistantMessageCount)
	assert.Equal(t, 1, facts.ToolMessageCount)
	assert.Equal(t, 2, facts.ToolDefinitionCount)
	assert.Equal(t, 1, facts.AssistantToolCallCount)
	assert.Equal(t, 1, facts.ToolResultCount)
	assert.Equal(t, "user", facts.LastMessageRole)
	assert.True(t, facts.LastUserAfterToolResult)
}

// The preview computes invalid_tool_call from the same neutral request the
// data plane reads, so a rule over it matches in classify exactly when it
// matches live.
func TestIntentRequestResolveSignalInput_CountsInvalidToolCalls(t *testing.T) {
	req := IntentRequest{
		Tools: []json.RawMessage{
			mustMessageContent(t, map[string]any{
				"type": "function",
				"function": map[string]any{
					"name": "write",
					"parameters": map[string]any{
						"type":     "object",
						"required": []string{"path"},
						"properties": map[string]any{
							"path": map[string]any{"type": "string"},
						},
					},
				},
			}),
		},
		Messages: []IntentMessage{
			{Role: "user", Content: mustMessageContent(t, "write the file")},
			{
				Role:    "assistant",
				Content: mustMessageContent(t, ""),
				ToolCalls: []json.RawMessage{mustMessageContent(t, map[string]any{
					"id": "call-1", "type": "function",
					"function": map[string]any{"name": "write", "arguments": "{}"},
				})},
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)
	assert.Equal(t, 1, input.conversationFacts.InvalidToolCalls)
}

func TestIntentRequestResolveSignalInput_LastUserAfterToolResultRequiresAdjacency(t *testing.T) {
	req := IntentRequest{
		Messages: []IntentMessage{
			{Role: "user", Content: mustMessageContent(t, "run the tool")},
			{
				Role:      "assistant",
				Content:   mustMessageContent(t, nil),
				ToolCalls: []json.RawMessage{json.RawMessage(`{"id":"call-1"}`)},
			},
			{Role: "tool", ToolCallID: "call-1", Content: mustMessageContent(t, "done")},
			{Role: "user", Content: mustMessageContent(t, "continue")},
			{Role: "assistant", Content: mustMessageContent(t, "intermediate reply")},
			{Role: "user", Content: mustMessageContent(t, "new turn")},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	facts := input.conversationFacts
	assert.Equal(t, "user", facts.LastMessageRole)
	assert.False(t, facts.LastMessageToolResult)
	assert.False(t, facts.LastUserAfterToolResult,
		"an older tool result must not mark a non-adjacent user turn")
}

func TestIntentRequestResolveSignalInput_PendingAssistantToolCallIsNotToolResult(t *testing.T) {
	req := IntentRequest{
		Messages: []IntentMessage{
			{Role: "user", Content: mustMessageContent(t, "look this up")},
			{
				Role:    "assistant",
				Content: mustMessageContent(t, nil),
				ToolCalls: []json.RawMessage{json.RawMessage(
					`{"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{}"}}`,
				)},
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	facts := input.conversationFacts
	assert.Equal(t, 1, facts.AssistantToolCallCount)
	assert.Zero(t, facts.ToolResultCount)
	assert.Equal(t, "assistant", facts.LastMessageRole)
	assert.False(t, facts.LastMessageToolResult)
	assert.True(t, facts.LastAssistantToolCall)
	assert.False(t, facts.LastUserAfterToolResult)
}

func TestIntentRequestResolveSignalInput_HistoricalUnmatchedToolCallDoesNotStayActive(t *testing.T) {
	req := IntentRequest{
		Messages: []IntentMessage{
			{
				Role:      "assistant",
				Content:   mustMessageContent(t, nil),
				ToolCalls: []json.RawMessage{json.RawMessage(`{"id":"old-call"}`)},
			},
			{Role: "user", Content: mustMessageContent(t, "start a separate task")},
			{Role: "assistant", Content: mustMessageContent(t, "done")},
			{Role: "user", Content: mustMessageContent(t, "ordinary follow-up")},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	facts := input.conversationFacts
	assert.Equal(t, 1, facts.AssistantToolCallCount)
	assert.Zero(t, facts.ToolResultCount)
	assert.False(t, facts.LastAssistantToolCall)
	assert.False(t, facts.LastMessageToolResult)
	assert.False(t, facts.LastUserAfterToolResult)
}

func TestIntentRequestResolveSignalInput_FlowToolStateRequiresTrailingResult(t *testing.T) {
	req := IntentRequest{Messages: []IntentMessage{
		{Role: "tool", ToolCallID: "flowtool_deadbeef__call_1", Content: mustMessageContent(t, "done")},
	}}
	input, err := req.resolveSignalInput()
	require.NoError(t, err)
	assert.True(t, input.conversationFacts.LastMessageFlowToolResult)

	req.Messages = append(req.Messages,
		IntentMessage{Role: "assistant", Content: mustMessageContent(t, "workflow complete")},
		IntentMessage{Role: "user", Content: mustMessageContent(t, "new request")},
	)
	input, err = req.resolveSignalInput()
	require.NoError(t, err)
	assert.False(t, input.conversationFacts.LastMessageFlowToolResult)
}

func TestIntentRequestResolveSignalInput_RequestContextEstimateMatchesDataPlaneContract(t *testing.T) {
	priorUser := strings.Repeat("prior", 2_000)
	toolResult := strings.Repeat("result", 2_000)
	schema := strings.Repeat("schema", 2_000)
	req := IntentRequest{
		Messages: []IntentMessage{
			{Role: "user", Content: mustMessageContent(t, priorUser)},
			{
				Role:             "assistant",
				Content:          mustMessageContent(t, nil),
				ReasoningContent: json.RawMessage(`"checked exact integer arguments"`),
				ToolCalls: []json.RawMessage{mustMessageContent(t, map[string]any{
					"id":   "call-1",
					"type": "function",
					"function": map[string]any{
						"name": "lookup",
						"arguments": json.RawMessage(
							`{"id":9007199254740993123456789}`,
						),
					},
				})},
			},
			{
				Role:       "tool",
				ToolCallID: "call-1",
				Content:    mustMessageContent(t, toolResult),
			},
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]any{
					{"type": "text", "text": "ok"},
					{
						"type": "image_url",
						"image_url": map[string]string{
							"url": "data:image/png;base64,PRIVATE",
						},
					},
				}),
			},
		},
		Tools: []json.RawMessage{mustMessageContent(t, map[string]any{
			"type": "function",
			"function": map[string]any{
				"name":        "lookup",
				"description": schema,
				"parameters":  map[string]any{"type": "object"},
			},
		})},
		Functions: []json.RawMessage{mustMessageContent(t, map[string]any{
			"name":       "legacy_lookup",
			"parameters": map[string]any{"type": "object"},
		})},
		ToolChoice:          json.RawMessage(`{"type":"function","function":{"name":"lookup"}}`),
		FunctionCall:        json.RawMessage(`{"name":"legacy_lookup"}`),
		ResponseFormat:      json.RawMessage(`{"type":"json_object"}`),
		MaxTokens:           json.RawMessage(`8192`),
		MaxCompletionTokens: json.RawMessage(`4096`),
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)
	envelope, err := json.Marshal(req)
	require.NoError(t, err)
	want := classification.EstimateOpenAIRequestContext(envelope)

	assert.Equal(t, "ok", input.evaluationText,
		"semantic signals must still receive only the current user text")
	assert.Equal(t, want.TokenFloor, input.requestFacts.ContextTokenFloor)
	assert.Equal(t, want.TextBytes, input.requestFacts.ContextTextBytes)
	assert.Equal(t, want.EquivalentBytes, input.requestFacts.ContextEquivalentBytes)
	assert.Equal(t, want.HasNonText, input.requestFacts.ContextHasNonText)
	assert.Greater(t, input.requestFacts.ContextTokenFloor, 16_000)
	assert.Equal(t, 2, input.conversationFacts.ToolDefinitionCount)
}

func TestIntentRequestResolveSignalInput_DoesNotDoubleCountTopLevelTextWithCurrentUser(t *testing.T) {
	req := IntentRequest{
		Text: "same current user turn",
		Messages: []IntentMessage{{
			Role:    "user",
			Content: mustMessageContent(t, "same current user turn"),
		}},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)
	envelope, err := json.Marshal(req)
	require.NoError(t, err)
	want := classification.EstimateOpenAIRequestContext(envelope)

	assert.Equal(t, want.TokenFloor, input.requestFacts.ContextTokenFloor)
	assert.Equal(t, want.TextBytes, input.requestFacts.ContextTextBytes)
}

func TestIntentRequestResolveSignalInput_ToolChoiceFacts(t *testing.T) {
	tests := []struct {
		name         string
		toolChoice   json.RawMessage
		functionCall json.RawMessage
		wantRequired bool
		wantNone     bool
	}{
		{name: "required", toolChoice: json.RawMessage(`"required"`), wantRequired: true},
		{name: "named", toolChoice: json.RawMessage(`{"type":"function","function":{"name":"lookup"}}`), wantRequired: true},
		{name: "none", toolChoice: json.RawMessage(`"none"`), wantNone: true},
		{name: "legacy none", functionCall: json.RawMessage(`"none"`), wantNone: true},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			req := IntentRequest{
				Text:         "hello",
				ToolChoice:   test.toolChoice,
				FunctionCall: test.functionCall,
			}
			input, err := req.resolveSignalInput()
			require.NoError(t, err)
			assert.Equal(t, test.wantRequired, input.conversationFacts.ToolChoiceRequired)
			assert.Equal(t, test.wantNone, input.conversationFacts.ToolChoiceNone)
		})
	}
}

func TestIntentRequestResolveSignalInput_FallsBackToText(t *testing.T) {
	req := IntentRequest{Text: "Fallback single-turn request"}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, "Fallback single-turn request", input.evaluationText)
	assert.Equal(t, "Fallback single-turn request", input.contextText)
	assert.Equal(t, "Fallback single-turn request", input.currentUserText)
	assert.Empty(t, input.priorUserMessages)
	assert.Empty(t, input.nonUserMessages)
	assert.False(t, input.hasAssistantReply)
}

func TestIntentRequestResolveSignalInput_ExtractsImageFromCurrentUserTurn(t *testing.T) {
	const dataURI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"
	req := IntentRequest{
		Messages: []IntentMessage{
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "text", "text": "What does this screenshot show?"},
					{"type": "image_url", "image_url": map[string]string{"url": dataURI}},
				}),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, "What does this screenshot show?", input.evaluationText)
	assert.Equal(t, dataURI, input.imageURL)
	assert.Equal(t, 1, input.requestFacts.InputModality.ImageContentCount)
	assert.Equal(t, 1, input.conversationFacts.UserMessageCount)
}

func TestIntentRequestResolveSignalInput_AcceptsImageOnlyUserTurn(t *testing.T) {
	const dataURI = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD"
	req := IntentRequest{
		Messages: []IntentMessage{
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "image_url", "image_url": map[string]string{"url": dataURI}},
				}),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Empty(t, input.evaluationText)
	assert.Equal(t, dataURI, input.imageURL)
	assert.Equal(t, 1, input.requestFacts.InputModality.ImageContentCount)
}

func TestIntentRequestResolveSignalInput_CanonicalizesUppercaseImageURL(t *testing.T) {
	// An uppercase-scheme data URI passes the safety gate, but the classifier
	// backend scans for ";base64," case-sensitively. The resolved imageURL must be
	// canonicalized (lowercase scheme/marker, payload preserved) so the image
	// signal actually fires on the classify/eval path instead of silently dropping.
	const rawURI = "DATA:IMAGE/PNG;BASE64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"
	const canonicalURI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"
	req := IntentRequest{
		Messages: []IntentMessage{
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "text", "text": "What does this screenshot show?"},
					{"type": "image_url", "image_url": map[string]string{"url": rawURI}},
				}),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, "What does this screenshot show?", input.evaluationText)
	assert.Equal(t, canonicalURI, input.imageURL)
}

func TestIntentRequestResolveSignalInput_StringImageURLDoesNotPoisonText(t *testing.T) {
	// Responses API shape: image_url is a bare string, not a {"url": ...} object.
	// A string-valued part must not fail the whole content-parts unmarshal, which
	// would drop the text and regress a previously-classifiable request.
	const dataURI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"
	req := IntentRequest{
		Messages: []IntentMessage{
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "input_text", "text": "hello world"},
					{"type": "input_image", "image_url": dataURI},
				}),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, "hello world", input.evaluationText)
	assert.Equal(t, dataURI, input.imageURL)
}

func TestIntentRequestResolveSignalInput_MalformedImageURLDoesNotPoisonText(t *testing.T) {
	// A non-string, non-object image_url (e.g. a JSON number) must not fail the
	// whole content-parts unmarshal and drop the sibling text.
	req := IntentRequest{
		Messages: []IntentMessage{
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "input_text", "text": "keep this text"},
					{"type": "input_image", "image_url": 123},
				}),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, "keep this text", input.evaluationText)
	assert.Empty(t, input.imageURL)
}

func TestIntentRequestResolveSignalInput_ImageOnlyTurnFallsBackToTopLevelText(t *testing.T) {
	// A safe-image-only message plus top-level text must still score the supplied
	// text; image safety (client-controlled) must not toggle whether it is scored.
	const dataURI = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD"
	req := IntentRequest{
		Text: "summarize my quarterly report",
		Messages: []IntentMessage{
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "image_url", "image_url": map[string]string{"url": dataURI}},
				}),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, "summarize my quarterly report", input.evaluationText)
	assert.Equal(t, dataURI, input.imageURL)
}

func TestIntentRequestResolveSignalInput_ImageOnlyFollowUpKeepsPriorUserText(t *testing.T) {
	// An image-only follow-up turn must not rotate the real user question into
	// history and let the assistant reply be promoted into the scored slot.
	const dataURI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"
	req := IntentRequest{
		Messages: []IntentMessage{
			{Role: "user", Content: mustMessageContent(t, "What is our refund policy?")},
			{Role: "assistant", Content: mustMessageContent(t, "Refunds are processed within 30 days.")},
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "image_url", "image_url": map[string]string{"url": dataURI}},
				}),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, "What is our refund policy?", input.evaluationText)
	assert.Equal(t, dataURI, input.imageURL)
	assert.NotEqual(t, "Refunds are processed within 30 days.", input.evaluationText,
		"assistant reply must never be promoted into the scored evaluation text")
}

func TestIntentRequestResolveSignalInput_DropsUnsafeImageURL(t *testing.T) {
	req := IntentRequest{
		Messages: []IntentMessage{
			{
				Role: "user",
				Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "text", "text": "Describe it."},
					{"type": "image_url", "image_url": map[string]string{"url": "https://example.com/cat.png"}},
				}),
			},
		},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Equal(t, "Describe it.", input.evaluationText)
	assert.Empty(t, input.imageURL, "non-data-URI image references must be rejected to prevent SSRF")
	assert.Equal(t, 1, input.requestFacts.InputModality.ImageContentCount,
		"image input is a shape fact and must not depend on URL fetch safety")
	assert.Equal(t, []string{""}, input.requestFacts.Images,
		"a rule that reads images must be unknown, not asked about the text alone")
}

func TestIntentRequestResolveSignalInput_ImageRulesReadEveryTurnsImages(t *testing.T) {
	const dataURI = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB"
	for name, url := range map[string]string{"inline": dataURI, "remote": "https://example.com/cat.png"} {
		t.Run(name, func(t *testing.T) {
			req := IntentRequest{Messages: []IntentMessage{
				{Role: "user", Content: mustMessageContent(t, []map[string]interface{}{
					{"type": "text", "text": "Describe it."},
					{"type": "image_url", "image_url": map[string]string{"url": url}},
				})},
				{Role: "assistant", Content: mustMessageContent(t, "A cat.")},
				{Role: "user", Content: mustMessageContent(t, "Tell me more.")},
			}}

			input, err := req.resolveSignalInput()
			require.NoError(t, err)

			want := map[string][]string{"inline": {dataURI}, "remote": {""}}[name]
			assert.Equal(t, want, input.requestFacts.Images,
				"an image rule reads the images of earlier turns, which the backend also gets")
		})
	}
}

func TestIntentRequestResolveSignalInput_AcceptsMetadataOnly(t *testing.T) {
	req := IntentRequest{Metadata: map[string]string{"cohort": "canary"}}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Empty(t, input.evaluationText)
	assert.Equal(t, "canary", input.requestFacts.Metadata["cohort"])
}

func TestIntentRequestResolveSignalInput_PreservesWhitespaceForTextBytes(t *testing.T) {
	req := IntentRequest{
		Messages: []IntentMessage{{
			Role:    "user",
			Content: mustMessageContent(t, " \t \n"),
		}},
	}

	input, err := req.resolveSignalInput()
	require.NoError(t, err)

	assert.Empty(t, input.evaluationText)
	assert.Equal(t, " \t \n", input.currentUserText)
	assert.Equal(t, 1, input.conversationFacts.UserMessageCount)
}

func TestIntentRequestResolveSignalInput_PreservesTopLevelWhitespaceForTextBytes(t *testing.T) {
	input, err := (IntentRequest{Text: " \t \n"}).resolveSignalInput()
	require.NoError(t, err)

	assert.Empty(t, input.evaluationText)
	assert.Equal(t, " \t \n", input.currentUserText)
}

func TestIntentRequestResolveSignalInput_RejectsOversizedMetadata(t *testing.T) {
	req := IntentRequest{
		Metadata: map[string]string{"cohort": strings.Repeat("x", intentMetadataLimits.MetadataValueBytes+1)},
	}

	_, err := req.resolveSignalInput()
	require.ErrorIs(t, err, ErrInvalidRequestFacts)
}

func TestIntentRequestResolveSignalInput_MetadataLimitsMatchLiveIngress(t *testing.T) {
	live := llmprotocol.DefaultPolicy().Limits
	metadataWithEntries := func(count int) map[string]string {
		metadata := make(map[string]string, count)
		for index := 0; index < count; index++ {
			metadata[fmt.Sprintf("key-%03d", index)] = "v"
		}
		return metadata
	}
	// nine values at the value limit, under the entry limit, over the total
	overTotal := make(map[string]string, 9)
	for index := 0; index < 9; index++ {
		overTotal[fmt.Sprintf("k%d", index)] = strings.Repeat("x", live.MetadataValueBytes)
	}

	accepted := map[string]map[string]string{
		"33 entries":         metadataWithEntries(33),
		"entry limit":        metadataWithEntries(live.MetadataEntries),
		"129-byte key":       {strings.Repeat("k", 129): "v"},
		"key at the limit":   {strings.Repeat("k", live.MetadataKeyBytes): "v"},
		"1025-byte value":    {"cohort": strings.Repeat("x", 1025)},
		"value at the limit": {"cohort": strings.Repeat("x", live.MetadataValueBytes)},
	}
	for name, metadata := range accepted {
		t.Run("accepts "+name, func(t *testing.T) {
			require.NoError(t, validateIntentMetadata(metadata))
			liveRequest := llmprotocol.Request{
				Generation: 1,
				Model:      "m",
				Metadata:   metadata,
				Messages: []llmprotocol.Message{{
					Role:    llmprotocol.RoleUser,
					Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "hi"}},
				}},
			}
			require.NoError(t, llmprotocol.ValidateRequest(liveRequest, live), "live ingress accepts it too")
		})
	}

	rejected := map[string]map[string]string{
		"one entry over the limit": metadataWithEntries(live.MetadataEntries + 1),
		"key over the limit":       {strings.Repeat("k", live.MetadataKeyBytes+1): "v"},
		"value over the limit":     {"cohort": strings.Repeat("x", live.MetadataValueBytes+1)},
		"total over the limit":     overTotal,
		"empty key":                {"": "v"},
	}
	for name, metadata := range rejected {
		t.Run("rejects "+name, func(t *testing.T) {
			require.ErrorIs(t, validateIntentMetadata(metadata), ErrInvalidRequestFacts)
		})
	}
}

func TestClassificationServiceClassifyIntentForEval_AcceptsMessagesWithoutText(t *testing.T) {
	cfg := &config.RouterConfig{}
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, classifier.Close()) })
	service := NewClassificationService(classifier, cfg)
	req := IntentRequest{
		Messages: []IntentMessage{
			{
				Role:    "user",
				Content: mustMessageContent(t, "Explain compound interest in one paragraph."),
			},
			{
				Role:    "assistant",
				Content: mustMessageContent(t, "Compound interest is interest on interest."),
			},
			{
				Role:    "user",
				Content: mustMessageContent(t, "That was not clear. Explain compound interest in one paragraph."),
			},
		},
	}

	resp, err := service.ClassifyIntentForEval(context.Background(), req)
	require.NoError(t, err)
	require.NotNil(t, resp)

	assert.Equal(t, "That was not clear. Explain compound interest in one paragraph.", resp.OriginalText)
	assert.NotNil(t, resp.Metrics)
}
