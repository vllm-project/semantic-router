package protocolcodec

import (
	"bytes"
	"encoding/json"
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// googleTransportErrorWire is the google.rpc.Status error the Gemini API
// sends, on its OpenAI-compatible endpoint too: the HTTP status as an integer
// code, a message, the canonical status name and optional typed details, and
// no OpenAI type. The OpenAI-compatible endpoint wraps it in a one-element JSON
// array: [{"error":{...}}].
type googleTransportErrorWire struct {
	Error *googleTransportErrorDetailWire `json:"error"`
}

type googleTransportErrorDetailWire struct {
	Code    *int            `json:"code"`
	Message string          `json:"message"`
	Status  string          `json:"status"`
	Details json.RawMessage `json:"details,omitempty"`
}

// googleTransportErrorObject returns the error object of a Google error body,
// unwrapping the one-element array, and whether the body has that shape: an
// error object with a google.rpc status name and no OpenAI type.
func googleTransportErrorObject(body []byte) ([]byte, bool) {
	trimmed := bytes.TrimSpace(body)
	if len(trimmed) > 0 && trimmed[0] == '[' {
		var elements []json.RawMessage
		if json.Unmarshal(trimmed, &elements) != nil || len(elements) != 1 {
			return nil, false
		}
		trimmed = bytes.TrimSpace(elements[0])
	}
	var probe struct {
		Error *struct {
			Type   *string `json:"type"`
			Status *string `json:"status"`
		} `json:"error"`
	}
	if json.Unmarshal(trimmed, &probe) != nil || probe.Error == nil ||
		probe.Error.Type != nil || probe.Error.Status == nil || strings.TrimSpace(*probe.Error.Status) == "" {
		return nil, false
	}
	return trimmed, true
}

// decodeGoogleTransportError decodes a Google error object with the same
// provider JSON validation as the canonical decoder. The typed details are
// validated as JSON but not forwarded: they can carry quota and project data.
func decodeGoogleTransportError(
	object []byte,
	policy llmprotocol.Policy,
	format llmprotocol.WireFormat,
) (llmprotocol.TransportError, llmprotocol.Diagnostics, error) {
	var wire googleTransportErrorWire
	_, unknownFields, err := decodeProviderWireTolerant(object, &wire, policy)
	if err != nil {
		return llmprotocol.TransportError{}, nil, err
	}
	var diagnostics llmprotocol.Diagnostics
	appendUnknownFieldDiagnostics(&diagnostics, policy, format, unknownFields)
	if wire.Error == nil || strings.TrimSpace(wire.Error.Message) == "" {
		return llmprotocol.TransportError{}, diagnostics, invalidProviderResponse(
			"upstream_error_message_required",
			"upstream transport error details require a non-empty message",
		)
	}
	code := ""
	if wire.Error.Code != nil && *wire.Error.Code >= 400 && *wire.Error.Code <= 599 {
		code = strconv.Itoa(*wire.Error.Code)
	}
	return llmprotocol.TransportError{Error: &llmprotocol.ProtocolError{
		Category:       googleErrorCategory(wire.Error.Status),
		Code:           code,
		Message:        wire.Error.Message,
		ProviderFramed: true,
	}}, diagnostics, nil
}

// googleErrorCategory maps a google.rpc.Code name to the neutral category.
func googleErrorCategory(status string) llmprotocol.ErrorCategory {
	switch strings.ToUpper(strings.TrimSpace(status)) {
	case "INVALID_ARGUMENT", "FAILED_PRECONDITION", "OUT_OF_RANGE":
		return llmprotocol.ErrorInvalidRequest
	case "UNAUTHENTICATED":
		return llmprotocol.ErrorAuthentication
	case "PERMISSION_DENIED":
		return llmprotocol.ErrorPermission
	case "NOT_FOUND":
		return llmprotocol.ErrorNotFound
	case "ALREADY_EXISTS", "ABORTED":
		return llmprotocol.ErrorConflict
	case "RESOURCE_EXHAUSTED":
		return llmprotocol.ErrorRateLimited
	case "DEADLINE_EXCEEDED":
		return llmprotocol.ErrorUpstreamTimeout
	case "UNIMPLEMENTED":
		return llmprotocol.ErrorUnsupportedFeature
	default:
		return llmprotocol.ErrorUpstreamUnavailable
	}
}
