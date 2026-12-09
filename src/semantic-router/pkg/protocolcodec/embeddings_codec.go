package protocolcodec

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// MaxEmbeddingsInputs is the most inputs one Embeddings API request may
// carry, the OpenAI limit.
const MaxEmbeddingsInputs = 2048

// EmbeddingsCodec is the OpenAI Embeddings API dialect (POST /v1/embeddings).
// It is a sink dialect like SpeechCodec: the router swaps the model and
// forwards every other request field with the same JSON value. The response is a list of
// vectors with no neutral form, so this codec never decodes or encodes a
// response body.
//
// It takes only the standard OpenAI fields. Backend extensions, such as
// vLLM's truncate_prompt_tokens, are refused.
type EmbeddingsCodec struct{}

func (EmbeddingsCodec) Format() llmprotocol.WireFormat { return llmprotocol.OpenAIEmbeddingsV1 }
func (EmbeddingsCodec) Stateless() bool                { return true }

// Capabilities has no text capability: an embedding model returns vectors,
// so a chat request to it fails closed.
func (EmbeddingsCodec) Capabilities() llmprotocol.CapabilitySet {
	return llmprotocol.Capabilities(llmprotocol.CapabilityEmbeddings)
}

// embeddingsRequestWire names every field of the OpenAI Embeddings request
// so strict decoding rejects anything else. The values stay raw so the
// backend receives them as the client wrote them.
type embeddingsRequestWire struct {
	Model          string          `json:"model"`
	Input          json.RawMessage `json:"input"`
	EncodingFormat json.RawMessage `json:"encoding_format"`
	Dimensions     json.RawMessage `json:"dimensions"`
	User           json.RawMessage `json:"user"`
}

// options returns the optional fields keyed by wire name. The keys are the
// allowed set that EncodeRequest checks against.
func (wire embeddingsRequestWire) options() map[string]json.RawMessage {
	return map[string]json.RawMessage{
		"encoding_format": wire.EncodingFormat,
		"dimensions":      wire.Dimensions,
		"user":            wire.User,
	}
}

var embeddingsOptionNames = embeddingsRequestWire{}.options()

// DecodeRequest decodes an Embeddings API request into the neutral request
// IR. The input stays raw in the embeddings options and never becomes a
// message, so no routing signal reads it. Unknown top-level fields are
// rejected under every policy.
func (EmbeddingsCodec) DecodeRequest(body []byte, policy llmprotocol.Policy) (llmprotocol.Request, llmprotocol.Envelope, llmprotocol.Diagnostics, error) {
	policy.UnknownFields = llmprotocol.UnknownReject
	var wire embeddingsRequestWire
	if err := decodeWire(body, &wire, policy); err != nil {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, err
	}
	if err := validateEmbeddingsInput(wire.Input); err != nil {
		return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, err
	}
	fields := make(map[string]json.RawMessage)
	for name, value := range wire.options() {
		if len(value) == 0 || isJSONNull(value) {
			// An explicit null means the field is not set. It is not
			// forwarded, since some backends refuse null for it.
			continue
		}
		if err := validateEmbeddingsOption(name, value); err != nil {
			return llmprotocol.Request{}, llmprotocol.Envelope{}, nil, err
		}
		fields[name] = value
	}
	request := llmprotocol.Request{
		Generation: 1,
		Model:      wire.Model,
		Embeddings: &llmprotocol.EmbeddingsOptions{Input: wire.Input, Fields: fields},
	}
	return request, llmprotocol.Envelope{}, nil, nil
}

// validateEmbeddingsInput accepts the four OpenAI input forms: a string, an
// array of strings, an array of token ids, or an array of token id arrays.
// Every string and array must be non-empty, and an array of inputs holds at
// most MaxEmbeddingsInputs of them.
func validateEmbeddingsInput(raw json.RawMessage) error {
	if len(raw) == 0 || isJSONNull(raw) {
		return invalidEmbeddingsRequest(fmt.Errorf("embeddings input is required"))
	}
	var text string
	if json.Unmarshal(raw, &text) == nil {
		if text == "" {
			return invalidEmbeddingsRequest(fmt.Errorf("embeddings input must not be an empty string"))
		}
		return nil
	}
	var items []json.RawMessage
	if err := json.Unmarshal(raw, &items); err != nil {
		return invalidEmbeddingsInput()
	}
	if len(items) == 0 {
		return invalidEmbeddingsRequest(fmt.Errorf("embeddings input must not be an empty array"))
	}
	if isTokenIDArray(items) {
		// One tokenized input.
		return nil
	}
	if len(items) > MaxEmbeddingsInputs {
		return invalidEmbeddingsRequest(fmt.Errorf("embeddings input has %d items; the limit is %d", len(items), MaxEmbeddingsInputs))
	}
	if allEmbeddingsItems(items, isNonEmptyJSONString) {
		return nil
	}
	if allEmbeddingsItems(items, isNonEmptyTokenIDArray) {
		return nil
	}
	return invalidEmbeddingsInput()
}

func invalidEmbeddingsInput() error {
	return invalidEmbeddingsRequest(fmt.Errorf(
		"embeddings input must be a non-empty string, an array of non-empty strings, an array of token ids, or an array of non-empty token id arrays"))
}

func allEmbeddingsItems(items []json.RawMessage, accept func(json.RawMessage) bool) bool {
	for _, item := range items {
		if !accept(item) {
			return false
		}
	}
	return true
}

func isNonEmptyJSONString(raw json.RawMessage) bool {
	var text string
	return json.Unmarshal(raw, &text) == nil && text != ""
}

func isNonEmptyTokenIDArray(raw json.RawMessage) bool {
	var items []json.RawMessage
	return json.Unmarshal(raw, &items) == nil && len(items) > 0 && isTokenIDArray(items)
}

func isTokenIDArray(items []json.RawMessage) bool {
	return allEmbeddingsItems(items, isTokenID)
}

// isTokenID accepts a JSON integer that is zero or more, written without a
// fraction or exponent.
func isTokenID(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || len(trimmed) > 19 {
		return false
	}
	for _, digit := range trimmed {
		if digit < '0' || digit > '9' {
			return false
		}
	}
	return len(trimmed) == 1 || trimmed[0] != '0'
}

// validateEmbeddingsOption checks the type of an optional field. The backend
// still validates the values it supports.
func validateEmbeddingsOption(name string, value json.RawMessage) error {
	switch name {
	case "encoding_format":
		var format string
		if json.Unmarshal(value, &format) != nil || (format != "float" && format != "base64") {
			return invalidEmbeddingsRequest(fmt.Errorf("embeddings encoding_format must be \"float\" or \"base64\""))
		}
	case "dimensions":
		var dimensions int64
		if !isTokenID(value) || json.Unmarshal(value, &dimensions) != nil || dimensions < 1 {
			return invalidEmbeddingsRequest(fmt.Errorf("embeddings dimensions must be a positive integer"))
		}
	case "user":
		var user string
		if json.Unmarshal(value, &user) != nil {
			return invalidEmbeddingsRequest(fmt.Errorf("embeddings user must be a string"))
		}
	}
	return nil
}

func isJSONNull(raw json.RawMessage) bool {
	return bytes.Equal(bytes.TrimSpace(raw), []byte("null"))
}

// EncodeRequest renders a neutral embeddings request for the backend. Only
// the model may differ from what the client sent; the JSON values are the
// same, though member order and whitespace may not be. Any request the
// Embeddings API cannot express, such as a chat request, fails closed.
func (EmbeddingsCodec) EncodeRequest(request llmprotocol.Request, _ llmprotocol.Envelope, _ llmprotocol.Policy) ([]byte, llmprotocol.Diagnostics, error) {
	if request.Embeddings == nil {
		return nil, nil, unsupportedDownstreamTranslation(fmt.Errorf("embeddings wire requires an embeddings request"))
	}
	if request.Stream {
		return nil, nil, unsupportedDownstreamTranslation(fmt.Errorf("embeddings wire does not support streaming"))
	}
	if len(request.Embeddings.Input) == 0 {
		return nil, nil, unsupportedDownstreamTranslation(fmt.Errorf("embeddings input is unavailable"))
	}
	wire := make(map[string]json.RawMessage, len(request.Embeddings.Fields)+2)
	for name, value := range request.Embeddings.Fields {
		if _, allowed := embeddingsOptionNames[name]; !allowed {
			return nil, nil, unsupportedDownstreamTranslation(fmt.Errorf("embeddings wire does not support field %q", name))
		}
		wire[name] = value
	}
	wire["input"] = request.Embeddings.Input
	if request.Model != "" {
		encodedModel, err := json.Marshal(request.Model)
		if err != nil {
			return nil, nil, fmt.Errorf("encode embeddings model: %w", err)
		}
		wire["model"] = encodedModel
	}
	body, err := json.Marshal(wire)
	if err != nil {
		return nil, nil, fmt.Errorf("encode embeddings request: %w", err)
	}
	return body, nil, nil
}

func (EmbeddingsCodec) DecodeResponse(_ []byte, _ llmprotocol.Policy) (llmprotocol.Response, llmprotocol.Envelope, llmprotocol.Diagnostics, error) {
	return llmprotocol.Response{}, llmprotocol.Envelope{}, nil, embeddingsResponseBypassError()
}

func (EmbeddingsCodec) EncodeResponse(_ llmprotocol.Response, _ llmprotocol.Envelope, _ llmprotocol.Policy) ([]byte, llmprotocol.Diagnostics, error) {
	return nil, nil, embeddingsResponseBypassError()
}

func embeddingsResponseBypassError() error {
	return unsupportedDownstreamTranslation(fmt.Errorf("embeddings responses bypass the neutral response"))
}

// DecodeTransportError reads the OpenAI error envelope. vLLM sends the HTTP
// status as a numeric code, so code is read raw and only a string code is
// kept; the backend's message is kept either way.
func (EmbeddingsCodec) DecodeTransportError(body []byte, _ llmprotocol.Policy) (llmprotocol.TransportError, llmprotocol.Diagnostics, error) {
	var wire struct {
		Error *struct {
			Message string          `json:"message"`
			Code    json.RawMessage `json:"code"`
		} `json:"error"`
	}
	if len(bytes.TrimSpace(body)) > 0 {
		if err := json.Unmarshal(body, &wire); err != nil {
			return llmprotocol.TransportError{}, nil, invalidUpstreamResponse(err)
		}
	}
	message := "embeddings service returned an error"
	code := "embeddings_upstream_error"
	if wire.Error != nil {
		if wire.Error.Message != "" {
			message = wire.Error.Message
		}
		var stringCode string
		if json.Unmarshal(wire.Error.Code, &stringCode) == nil && stringCode != "" {
			code = stringCode
		}
	}
	return llmprotocol.TransportError{
		Error: llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, code, message, nil),
	}, nil, nil
}

// EncodeTransportError uses the OpenAI error envelope, which is what
// Embeddings API clients expect.
func (EmbeddingsCodec) EncodeTransportError(err llmprotocol.TransportError) []byte {
	return ImagesCodec{}.EncodeTransportError(err)
}

// Embeddings responses are never streamed; the stubs satisfy the codec
// registry and fail loudly if invoked.
func (EmbeddingsCodec) NewDecoder(_ llmprotocol.StreamContext, _ llmprotocol.Policy) llmprotocol.StreamDecoder {
	return embeddingsStreamUnsupportedDecoder{}
}

func (EmbeddingsCodec) NewEncoder(_ llmprotocol.StreamContext, _ llmprotocol.Policy) llmprotocol.StreamEncoder {
	return embeddingsStreamUnsupportedEncoder{}
}

type (
	embeddingsStreamUnsupportedDecoder struct{}
	embeddingsStreamUnsupportedEncoder struct{}
)

var errEmbeddingsStreaming = errors.New("embeddings wire does not support streaming")

func (embeddingsStreamUnsupportedDecoder) Push([]byte) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	return nil, nil, errEmbeddingsStreaming
}

func (embeddingsStreamUnsupportedDecoder) Finalize(error) ([]llmprotocol.Event, llmprotocol.Diagnostics, error) {
	return nil, nil, errEmbeddingsStreaming
}

func (embeddingsStreamUnsupportedEncoder) Push(llmprotocol.Event) ([][]byte, llmprotocol.Diagnostics, error) {
	return nil, nil, errEmbeddingsStreaming
}

func (embeddingsStreamUnsupportedEncoder) Finalize(error) ([][]byte, llmprotocol.Diagnostics, error) {
	return nil, nil, errEmbeddingsStreaming
}

func invalidEmbeddingsRequest(cause error) error {
	return llmprotocol.NewError(llmprotocol.ErrorInvalidRequest, "invalid_embeddings_request", cause.Error(), cause)
}
