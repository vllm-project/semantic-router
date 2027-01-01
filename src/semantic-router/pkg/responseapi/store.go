package responseapi

import (
	"encoding/json"
	"errors"
	"time"
)

// ResponseOrigin identifies the explicit Chat entrypoint or the compatibility
// model through which the Router admitted a Responses request. The zero value
// represents a record written before origins were stored.
type ResponseOrigin struct {
	Entrypoint string `json:"entrypoint,omitempty"`
	Model      string `json:"model,omitempty"`
	// Owner is a digest of the authenticated user that stored the response,
	// empty when the request had none. Only that user reads an owned record.
	Owner string `json:"owner,omitempty"`
}

// UnmarshalJSON distinguishes an absent legacy field from a damaged origin.
func (o *ResponseOrigin) UnmarshalJSON(data []byte) error {
	type wire ResponseOrigin
	var decoded wire
	if err := json.Unmarshal(data, &decoded); err != nil {
		return err
	}
	if (decoded.Entrypoint == "") == (decoded.Model == "") {
		return errors.New("stored response origin must name one entrypoint or model")
	}
	*o = ResponseOrigin(decoded)
	return nil
}

// StoredResponse represents a response stored in the backend.
// This is the internal representation used by ResponseStore implementations.
type StoredResponse struct {
	// Origin is private to the Router and independent of Model and client metadata.
	Origin ResponseOrigin `json:"router_origin,omitzero"`

	// ID is the response ID (format: resp_xxxx)
	ID string `json:"id"`

	// Object is always "response"
	Object string `json:"object"`

	// CreatedAt is the Unix timestamp of creation
	CreatedAt int64 `json:"created_at"`

	// Model used to generate the response
	Model string `json:"model"`

	// Status of the response
	Status string `json:"status"`

	// IncompleteDetails explains why the response is incomplete.
	IncompleteDetails *IncompleteDetails `json:"incomplete_details,omitempty"`

	// Input items for this response
	Input []InputItem `json:"input"`

	// Output items from the model
	Output []OutputItem `json:"output"`

	// OutputText is the concatenated text output
	OutputText string `json:"output_text"`

	// PreviousResponseID links to the previous response
	PreviousResponseID string `json:"previous_response_id,omitempty"`

	// ConversationID links to the conversation
	ConversationID string `json:"conversation_id,omitempty"`

	// Usage statistics
	Usage *Usage `json:"usage,omitempty"`

	// Instructions used
	Instructions string `json:"instructions,omitempty"`

	// RequestEcho is the JSON object of the request members the Responses
	// object repeats, captured at ingress before routing mutation. The
	// retrieval path overlays it on the response-object defaults so a stored
	// response returns the settings echoed at creation. Private to the Router:
	// it is never a client-visible member of the stored record itself.
	RequestEcho json.RawMessage `json:"router_request_echo,omitempty"`

	// InChainSession records that the turn ran in the session its continuations
	// share, so that session has counted its usage. Private to the Router.
	InChainSession bool `json:"router_in_chain_session,omitempty"`

	// Metadata from the request
	Metadata map[string]string `json:"metadata,omitempty"`

	// TTL is the expiration time
	TTL time.Time `json:"ttl,omitempty"`

	// Error details if status is failed
	Error *ResponseError `json:"error,omitempty"`
}

// StoredConversation represents a conversation stored in the backend.
type StoredConversation struct {
	// ID is the conversation ID (format: conv_xxxx)
	ID string `json:"id"`

	// Object is always "conversation"
	Object string `json:"object"`

	// CreatedAt is the Unix timestamp of creation
	CreatedAt int64 `json:"created_at"`

	// UpdatedAt is the Unix timestamp of last update
	UpdatedAt int64 `json:"updated_at"`

	// Metadata from the request
	Metadata map[string]string `json:"metadata,omitempty"`

	// ResponseIDs are the IDs of responses in this conversation (ordered)
	ResponseIDs []string `json:"response_ids,omitempty"`

	// TTL is the expiration time
	TTL time.Time `json:"ttl,omitempty"`
}
