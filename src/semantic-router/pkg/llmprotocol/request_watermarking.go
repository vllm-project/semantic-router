package llmprotocol

// WatermarkingField is the request field of vLLM text watermarking.
const WatermarkingField = "watermarking"

// ProjectUndeliverableWatermarking leaves watermarking out of a request for a
// model that cannot receive it: the field is a vLLM request extension, and
// only a model whose backends declare it accepts it. The caller decides which
// models qualify and must report the returned diagnostic.
func ProjectUndeliverableWatermarking(request Request, target WireFormat) (Request, Diagnostics) {
	if request.Watermarking == nil {
		return request, nil
	}
	projected := request
	projected.Watermarking = nil
	projected.Generation++ // The source envelope still carries watermarking.
	return projected, Diagnostics{{
		Source: request.Trusted.SourceFormat,
		Target: target,
		Field:  WatermarkingField,
		Action: DiagnosticDropped,
		Reason: "the selected model does not declare watermarking",
	}}
}
