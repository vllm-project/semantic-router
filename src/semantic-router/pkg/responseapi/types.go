// Package responseapi owns the stateful Response Object persistence contract:
// stored responses, conversations, and object-management endpoint payloads.
// Inference wire translation belongs exclusively to protocolcodec.
package responseapi

import (
	"encoding/json"
)

// ResponseAPIRequest represents a request to create a response.
// It follows the OpenAI Response API specification, with router extensions
// used by the memory integration tests.
type ResponseAPIRequest struct {
	// Model is the model deployment name to use
	Model string `json:"model"`

	// Input can be a string or an array of input items
	// When string, it's treated as a user message
	Input json.RawMessage `json:"input"`

	// PreviousResponseID links this response to a previous one for conversation context
	PreviousResponseID string `json:"previous_response_id,omitempty"`

	// Instructions are system-level instructions for the model
	Instructions string `json:"instructions,omitempty"`

	// Store determines if the response should be stored (default: true)
	Store *bool `json:"store,omitempty"`

	// AutoStore is the router-side memory store toggle used by e2e tests.
	AutoStore *bool `json:"auto_store,omitempty"`

	// MaxOutputTokens limits the response length
	MaxOutputTokens *int `json:"max_output_tokens,omitempty"`

	// Temperature controls randomness (0.0-2.0)
	Temperature *float64 `json:"temperature,omitempty"`

	// TopP controls nucleus sampling
	TopP *float64 `json:"top_p,omitempty"`

	// Tools are function definitions available to the model
	Tools []Tool `json:"tools,omitempty"`

	// ToolChoice controls how tools are selected
	ToolChoice interface{} `json:"tool_choice,omitempty"`

	// Metadata is user-defined key-value pairs
	Metadata map[string]string `json:"metadata,omitempty"`

	// Stream enables streaming responses
	Stream bool `json:"stream,omitempty"`

	// ConversationID links to a conversation object (optional)
	ConversationID string `json:"conversation_id,omitempty"`
}

// ResponseAPIResponse represents the response from the Response API.
type ResponseAPIResponse struct {
	// ID is the unique identifier for this response (format: resp_xxxx)
	ID string `json:"id"`

	// Object is always "response"
	Object string `json:"object"`

	// CreatedAt is the Unix timestamp of creation
	CreatedAt int64 `json:"created_at"`

	// Model is the model that generated the response
	Model string `json:"model"`

	// Status is the response status: "completed", "failed", "in_progress", "cancelled"
	Status string `json:"status"`

	// Output contains the response output items
	Output []OutputItem `json:"output"`

	// OutputText is a convenience field with concatenated text output
	OutputText string `json:"output_text,omitempty"`

	// PreviousResponseID links to the previous response in the chain
	PreviousResponseID string `json:"previous_response_id,omitempty"`

	// ConversationID links to the conversation object
	ConversationID string `json:"conversation_id,omitempty"`

	// Usage contains token usage statistics
	Usage *Usage `json:"usage,omitempty"`

	// Error contains error details if status is "failed"
	Error *ResponseError `json:"error,omitempty"`

	// IncompleteDetails explains why a response is incomplete
	IncompleteDetails *IncompleteDetails `json:"incomplete_details,omitempty"`

	// Instructions used for this response
	Instructions string `json:"instructions,omitempty"`

	// Metadata from the request
	Metadata map[string]string `json:"metadata,omitempty"`

	// Temperature used
	Temperature *float64 `json:"temperature,omitempty"`

	// TopP used
	TopP *float64 `json:"top_p,omitempty"`

	// MaxOutputTokens used
	MaxOutputTokens *int `json:"max_output_tokens,omitempty"`

	// Tools available
	Tools []Tool `json:"tools,omitempty"`

	// ToolChoice setting
	ToolChoice interface{} `json:"tool_choice,omitempty"`

	// ParallelToolCalls setting
	ParallelToolCalls *bool `json:"parallel_tool_calls,omitempty"`

	// Reasoning information for reasoning models
	Reasoning *Reasoning `json:"reasoning,omitempty"`

	// Text configuration
	Text *TextConfig `json:"text,omitempty"`

	// Truncation strategy
	Truncation *Truncation `json:"truncation,omitempty"`

	// User identifier
	User string `json:"user,omitempty"`

	// ReasoningEffort for reasoning models
	ReasoningEffort string `json:"reasoning_effort,omitempty"`
}

// InputItem represents an input item in a Response API request.
type InputItem struct {
	// Type is the item type: "message", "function_call",
	// "function_call_output", "custom_tool_call", "custom_tool_call_output",
	// "reasoning", "image_generation_call", or "item_reference".
	Type string `json:"type"`

	// ID is the item identifier (for item_reference)
	ID string `json:"id,omitempty"`

	// Role is the message role: "user", "assistant", "system"
	Role string `json:"role,omitempty"`

	// Content can be string or array of content parts
	Content json.RawMessage `json:"content,omitempty"`

	// Phase labels an assistant message: commentary or final_answer. A
	// continuation sends it back to the backend with the history.
	Phase string `json:"phase,omitempty"`

	// Tool call fields are retained so a previous_response_id continuation
	// can materialize the complete tool lifecycle for a stateless backend.
	Name      string          `json:"name,omitempty"`
	Namespace string          `json:"namespace,omitempty"`
	CallID    string          `json:"call_id,omitempty"`
	Arguments string          `json:"arguments,omitempty"`
	Input     *string         `json:"input,omitempty"`
	Output    json.RawMessage `json:"output,omitempty"`

	// Summary contains reasoning summary blocks. Reasoning content uses Content.
	Summary          json.RawMessage `json:"summary,omitempty"`
	EncryptedContent string          `json:"encrypted_content,omitempty"`

	// Generated-image results distinguish absent, null and empty string values.
	// The canonical codec validates their shape before storage and on replay.
	Result json.RawMessage `json:"result,omitempty"`

	// Action is what a hosted tool's call did, such as a web search's query.
	Action json.RawMessage `json:"action,omitempty"`

	// Status of the item
	Status string `json:"status,omitempty"`
}

// OutputItem represents an output item in a Response API response.
type OutputItem struct {
	// Type is the item type: "message", "function_call", "function_call_output",
	// "custom_tool_call", "custom_tool_call_output", "reasoning", or "image_generation_call".
	Type string `json:"type"`

	// ID is the item identifier
	ID string `json:"id,omitempty"`

	// Role is the message role (for message type)
	Role string `json:"role,omitempty"`

	// Content is the message content (for message type)
	Content []ContentPart `json:"content,omitempty"`

	// Phase labels an assistant message: commentary or final_answer.
	Phase string `json:"phase,omitempty"`

	// Summary is the public reasoning summary (for reasoning type).
	Summary          []ContentPart `json:"summary,omitempty"`
	EncryptedContent string        `json:"encrypted_content,omitempty"`

	// Preserve the generated-image payload across public object reads.
	Result json.RawMessage `json:"result,omitempty"`

	// Action is what a hosted tool's call did, such as a web search's query.
	Action json.RawMessage `json:"action,omitempty"`

	// Status of the output item
	Status string `json:"status,omitempty"`

	// Tool call fields
	Name      string  `json:"name,omitempty"`
	Namespace string  `json:"namespace,omitempty"`
	CallID    string  `json:"call_id,omitempty"`
	Arguments string  `json:"arguments,omitempty"`
	Input     *string `json:"input,omitempty"`
	Output    string  `json:"output,omitempty"`
}

// DeleteResponseResult represents the result of deleting a response.
type DeleteResponseResult struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Deleted bool   `json:"deleted"`
}

// InputItemsListResponse represents the response for GET /v1/responses/{id}/input_items.
type InputItemsListResponse struct {
	Object  string      `json:"object"`
	Data    []InputItem `json:"data"`
	FirstID string      `json:"first_id"`
	LastID  string      `json:"last_id"`
	HasMore bool        `json:"has_more"`
}
