package llmprotocol

// ProjectResponsesMetadataForMessages leaves a Responses request's metadata out
// of a Messages request. The Router owns that metadata and repeats it on the
// response object, while Messages has no free-form request metadata. A Chat
// Completions request has no Router-owned response object, so its metadata is
// left for the capability check to refuse. The caller must report the returned
// diagnostic.
func ProjectResponsesMetadataForMessages(request Request, target WireFormat) (Request, Diagnostics) {
	if target != AnthropicMessagesV1 || request.Trusted.SourceFormat != OpenAIResponsesV1 || len(request.Metadata) == 0 {
		return request, nil
	}
	projected := request
	projected.Metadata = nil
	projected.Generation++ // The source envelope still carries metadata.
	return projected, Diagnostics{{
		Source: request.Trusted.SourceFormat,
		Target: target,
		Field:  "metadata",
		Action: DiagnosticDropped,
		Reason: "Messages has no free-form request metadata; the response object still repeats it",
	}}
}
