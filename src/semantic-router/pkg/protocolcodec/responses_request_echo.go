package protocolcodec

import (
	"encoding/json"
	"errors"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

// responsesRequestEchoWire holds the request members a Responses object
// repeats. Each has the same name and shape in the response object.
type responsesRequestEchoWire struct {
	Instructions      json.RawMessage         `json:"instructions,omitempty"`
	Tools             json.RawMessage         `json:"tools,omitempty"`
	ToolChoice        json.RawMessage         `json:"tool_choice,omitempty"`
	ParallelToolCalls *bool                   `json:"parallel_tool_calls,omitempty"`
	MaxOutputTokens   *int64                  `json:"max_output_tokens,omitempty"`
	Temperature       *float64                `json:"temperature,omitempty"`
	TopP              *float64                `json:"top_p,omitempty"`
	Text              *responsesTextWire      `json:"text,omitempty"`
	Reasoning         *responsesReasoningWire `json:"reasoning,omitempty"`
	Metadata          map[string]string       `json:"metadata,omitempty"`
	Truncation        string                  `json:"truncation,omitempty"`
	User              string                  `json:"user,omitempty"`
	PromptCacheKey    string                  `json:"prompt_cache_key,omitempty"`
}

// responsesRequestEcho is the request echo of a decoded Responses request, or
// nil when the request sets none of the repeated members. A null member keeps
// the response object's default.
func responsesRequestEcho(wire responsesRequestWire) json.RawMessage {
	echo := responsesRequestEchoWire{
		Instructions: presentJSON(wire.Instructions), Tools: presentJSON(wire.Tools), ToolChoice: presentJSON(wire.ToolChoice),
		ParallelToolCalls: wire.ParallelToolCalls, MaxOutputTokens: wire.MaxOutputTokens,
		Temperature: wire.Temperature, TopP: wire.TopP, Text: wire.Text, Reasoning: wire.Reasoning,
		Metadata: wire.Metadata, Truncation: wire.Truncation, User: wire.User, PromptCacheKey: wire.PromptCacheKey,
	}
	body, err := json.Marshal(echo)
	if err != nil || string(body) == "{}" {
		return nil
	}
	return body
}

func presentJSON(raw json.RawMessage) json.RawMessage {
	if !jsonFieldPresent(raw) {
		return nil
	}
	return raw
}

func newResponsesResponseWire(id, model, status string, createdAt int64, render llmprotocol.ResponseRenderContext) responsesResponseWire {
	wire := responsesResponseWire{
		ID: id, Object: "response", CreatedAt: float64(createdAt), Model: model, Status: status,
		Output:             json.RawMessage(`[]`),
		Metadata:           map[string]string{},
		Instructions:       json.RawMessage(`null`),
		ParallelToolCalls:  json.RawMessage(`true`),
		Temperature:        json.RawMessage(`null`),
		ToolChoice:         json.RawMessage(`"auto"`),
		Tools:              json.RawMessage(`[]`),
		TopP:               json.RawMessage(`null`),
		PreviousResponseID: render.PreviousResponseID,
	}
	if len(render.RequestEcho) > 0 {
		// The echo holds only members of the response object, written by the
		// request codec from a validated request.
		_ = json.Unmarshal(render.RequestEcho, &wire)
	}
	return wire
}

// EncodeStoredResponse renders a stored Response object as the public Responses
// wire object a client receives from GET /v1/responses/{id}. It applies the
// same create-time response-object defaults as newResponsesResponseWire and
// overlays the request echo captured at ingress, so a retrieved object carries
// the same settings members as the creation response: omitted settings get the
// response-object defaults and explicit settings are echoed verbatim.
//
// Wire translation lives here, beside the create-time encoder, so the POST and
// GET default sets cannot drift. Records written before the echo was retained
// carry no RequestEcho; their stored instructions and metadata are recovered so
// retrieval of an old record keeps returning what it returned before.
func EncodeStoredResponse(stored *responseapi.StoredResponse) ([]byte, error) {
	if stored == nil {
		return nil, errors.New("stored response is nil")
	}
	wire := newResponsesResponseWire(
		stored.ID, stored.Model, stored.Status, stored.CreatedAt,
		llmprotocol.ResponseRenderContext{
			PreviousResponseID: stored.PreviousResponseID,
			RequestEcho:        stored.RequestEcho,
		},
	)
	if stored.Output != nil {
		encoded, err := json.Marshal(stored.Output)
		if err != nil {
			return nil, err
		}
		wire.Output = encoded
	}
	if stored.OutputText != "" {
		encoded, _ := json.Marshal(stored.OutputText)
		wire.OutputText = encoded
	}
	wire.ConversationID = stored.ConversationID
	wire.Usage = encodeStoredResponseUsage(stored.Usage)
	if stored.Error != nil {
		wire.Error = &responsesErrorWire{Code: stored.Error.Code, Message: stored.Error.Message}
	}
	if stored.IncompleteDetails != nil {
		wire.IncompleteDetails = &struct {
			Reason string `json:"reason"`
		}{Reason: stored.IncompleteDetails.Reason}
	}
	if len(stored.RequestEcho) == 0 {
		// A record written before the echo was retained: recover the settings
		// the retrieval path returned from the stored fields themselves.
		if stored.Instructions != "" {
			encoded, _ := json.Marshal(stored.Instructions)
			wire.Instructions = encoded
		}
		if stored.Metadata != nil {
			wire.Metadata = stored.Metadata
		}
	}
	return marshalWire(wire)
}

// encodeStoredResponseUsage converts the stored token usage into the Responses
// usage wire shape the create-time encoder emits. An unreported cache write is
// omitted, matching the create-time rule.
func encodeStoredResponseUsage(usage *responseapi.Usage) *responsesUsageWire {
	if usage == nil {
		return nil
	}
	wire := &responsesUsageWire{
		InputTokens:  int64(usage.InputTokens),
		OutputTokens: int64(usage.OutputTokens),
		TotalTokens:  int64(usage.TotalTokens),
	}
	if usage.InputTokensDetails != nil {
		wire.InputTokensDetails = &responsesInputUsageDetails{
			CachedTokens: llmprotocol.Int64(int64(usage.InputTokensDetails.CachedTokens)),
		}
		if usage.InputTokensDetails.CacheWriteTokens != 0 {
			wire.InputTokensDetails.CacheWriteTokens = llmprotocol.Int64(int64(usage.InputTokensDetails.CacheWriteTokens))
		}
	} else {
		wire.InputTokensDetails = &responsesInputUsageDetails{CachedTokens: llmprotocol.Int64(0)}
	}
	if usage.OutputTokensDetails != nil {
		wire.OutputTokensDetails = &responsesOutputUsageDetails{ReasoningTokens: int64(usage.OutputTokensDetails.ReasoningTokens)}
	} else {
		wire.OutputTokensDetails = &responsesOutputUsageDetails{}
	}
	return wire
}
