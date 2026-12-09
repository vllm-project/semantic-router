package llmprotocol

import "strconv"

// optionalSamplingControls are the controls that shape only how a model
// samples its answer, each with the request fields that carry it. A model
// that cannot take one is sent the request without it rather than passed
// over: Messages has no seed, and a vLLM backend that runs speculative
// decoding rejects min_p and logit_bias.
var optionalSamplingControls = []struct {
	capability Capability
	fields     []string
}{
	{CapabilitySamplingSeed, []string{"seed"}},
	{CapabilitySamplingTopK, []string{"top_k"}},
	{CapabilitySamplingPenalties, []string{"frequency_penalty", "presence_penalty"}},
	{CapabilityRepetitionPenalty, []string{"repetition_penalty"}},
	{CapabilitySamplingMinP, []string{"min_p"}},
	{CapabilitySamplingLogitBias, []string{"logit_bias"}},
}

// ProjectUnsupportedSampling leaves out of the request each sampling control
// the selected model declares it lacks and reports a dropped diagnostic for
// it. The caller projects per candidate, so a model that supports a control
// still receives it.
func ProjectUnsupportedSampling(request Request, unsupported CapabilitySet, target WireFormat) (Request, Diagnostics) {
	return dropSamplingFields(request, target, func(capability Capability, field string) string {
		if !unsupported.Supports(capability) {
			return ""
		}
		return "the selected model does not support " + field
	})
}

// ProjectSamplingForFormat leaves out of the request each sampling control
// it asks for that the target API cannot carry (available is the target
// codec's capabilities), and a top_k of -1, which Messages cannot carry and
// applies by default, and reports a dropped diagnostic for each. A model is
// then never passed over for an optional sampling control its API lacks.
func ProjectSamplingForFormat(request Request, available CapabilitySet, target WireFormat) (Request, Diagnostics) {
	required := RequiredCapabilities(request)
	return dropSamplingFields(request, target, func(capability Capability, field string) string {
		switch {
		case required.Supports(capability) && !available.Supports(capability):
			return target.APIName() + " has no " + field + " control"
		case field == "top_k" && target == AnthropicMessagesV1 && request.Sampling.TopK != nil && *request.Sampling.TopK < 0:
			return target.APIName() + " cannot carry top_k=-1 and samples without a top_k limit by default"
		}
		return ""
	})
}

// dropSamplingFields leaves out each field of an optional sampling control
// that reason gives a reason for, with that reason in its diagnostic.
func dropSamplingFields(request Request, target WireFormat, reason func(Capability, string) string) (Request, Diagnostics) {
	projected := request
	var diagnostics Diagnostics
	for _, control := range optionalSamplingControls {
		for _, field := range control.fields {
			why := reason(control.capability, field)
			if why == "" {
				continue
			}
			if dropped, _ := BlockRequestField(&projected, field); dropped {
				diagnostics = append(diagnostics, Diagnostic{
					Source: request.Trusted.SourceFormat, Target: target, Field: field,
					Action: DiagnosticDropped, Reason: why,
				})
			}
		}
	}
	if len(diagnostics) == 0 {
		return request, nil
	}
	projected.Generation++ // The source envelope still carries the dropped fields.
	return projected, diagnostics
}

func validateLogitBias(bias map[string]float64, limits Limits) error {
	if limits.LogitBiasEntries > 0 && len(bias) > limits.LogitBiasEntries {
		return NewError(ErrorInvalidRequest, "logit_bias_limit", "logit_bias entry limit exceeded", nil)
	}
	for token, value := range bias {
		if _, err := strconv.ParseUint(token, 10, 32); err != nil {
			return NewError(ErrorInvalidRequest, "invalid_logit_bias", "logit_bias keys must be token IDs", nil)
		}
		if !finiteFloat(value) || value < -100 || value > 100 {
			return NewError(ErrorInvalidRequest, "invalid_logit_bias", "logit_bias values must be between -100 and 100", nil)
		}
	}
	return nil
}
