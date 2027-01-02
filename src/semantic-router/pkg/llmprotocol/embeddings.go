package llmprotocol

import "encoding/json"

// EmbeddingsOptions carries an Embeddings API (POST /v1/embeddings) request
// in the neutral IR. Its presence is what makes a request require
// CapabilityEmbeddings.
//
// Input is the request's input as the client sent it: a string, an array of
// strings, an array of token ids, or an array of token id arrays. Fields
// holds the other request fields by wire name, as raw JSON, so the backend
// receives them unchanged.
type EmbeddingsOptions struct {
	Input  json.RawMessage
	Fields map[string]json.RawMessage
}
