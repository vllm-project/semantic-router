package protocolcodec

import (
	"bytes"
	"encoding/json"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// gatewayTransportErrorWire is the envelope a gateway in front of providers,
// such as AMD's, answers a provider's failure with: its own status, timing and
// deployment beside the provider's error body, an object or a JSON string, in
// response. A provider's own error has no statusCode and no response.
type gatewayTransportErrorWire struct {
	StatusCode json.RawMessage `json:"statusCode"`
	Response   json.RawMessage `json:"response"`
	Error      json.RawMessage `json:"error"`
}

// providerErrorInGatewayEnvelope is the provider's error body a gateway's
// envelope carries, and whether body is such an envelope.
func providerErrorInGatewayEnvelope(body []byte) ([]byte, bool) {
	var wire gatewayTransportErrorWire
	if json.Unmarshal(body, &wire) != nil || len(wire.StatusCode) == 0 || len(wire.Error) != 0 {
		return nil, false
	}
	inner := bytes.TrimSpace(wire.Response)
	if len(inner) > 0 && inner[0] == '"' {
		var text string
		if json.Unmarshal(inner, &text) != nil {
			return nil, false
		}
		inner = bytes.TrimSpace([]byte(text))
	}
	if len(inner) == 0 || inner[0] != '{' {
		return nil, false
	}
	return inner, true
}

// decodeTransportError decodes body with codec, or, when body is a gateway's
// envelope that codec cannot read, the provider's error inside it.
func decodeTransportError(codec Codec, body []byte, policy llmprotocol.Policy) (llmprotocol.TransportError, llmprotocol.Diagnostics, error) {
	transportError, diagnostics, err := codec.DecodeTransportError(body, policy)
	if err == nil {
		return transportError, diagnostics, nil
	}
	if inner, ok := providerErrorInGatewayEnvelope(body); ok {
		if unwrapped, innerDiagnostics, innerErr := codec.DecodeTransportError(inner, policy); innerErr == nil {
			return unwrapped, innerDiagnostics, nil
		}
	}
	return transportError, diagnostics, err
}
