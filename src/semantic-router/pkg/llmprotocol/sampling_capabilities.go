package llmprotocol

import (
	"slices"
	"strconv"
)

// optionalSamplingControls are the controls that shape only how a model
// samples its answer, each with the request fields that carry it. A model
// that cannot take one is sent the request without it rather than passed
// over: Messages has no seed, and a vLLM backend that runs speculative
// decoding rejects min_p and logit_bias.
var optionalSamplingControls = []optionalFields{
	{CapabilitySamplingSeed, []string{"seed"}},
	{CapabilitySamplingTopK, []string{"top_k"}},
	{CapabilitySamplingPenalties, []string{"frequency_penalty", "presence_penalty"}},
	{CapabilityRepetitionPenalty, []string{"repetition_penalty"}},
	{CapabilitySamplingMinP, []string{"min_p"}},
	{CapabilitySamplingLogitBias, []string{"logit_bias"}},
}

// optionalRequestOptions are the other fields that no answer depends on: who
// asks, what the provider keeps, how it caches, and how long the answer should
// be. A backend whose API doesn't define one can refuse the whole request for
// it, as Mistral's does for user.
var optionalRequestOptions = []optionalFields{
	{CapabilityEndUserID, []string{"user"}},
	{CapabilityParticipantNames, []string{participantNames}},
	{CapabilityRequestMetadata, []string{"metadata"}},
	{CapabilityRequestStorage, []string{"store"}},
	{CapabilityPromptCacheKey, []string{"prompt_cache_key"}},
	{CapabilityPromptCacheRetention, []string{"prompt_cache_retention"}},
	{CapabilityCacheIsolation, []string{"cache_salt"}},
	{CapabilityTextVerbosity, []string{"verbosity"}},
	{CapabilityChatTemplateKwargs, []string{"chat_template_kwargs"}},
}

// participantNames are the names of those who speak in a Chat request.
const participantNames = "messages[].name"

// optionalFields are the request fields that carry a capability a backend may
// lack.
type optionalFields struct {
	capability Capability
	fields     []string
}

// ProjectUnsupportedFields leaves out of the request each optional field the
// selected model declares it lacks and reports a dropped diagnostic for it. The
// caller projects per candidate, so a model that supports a field still receives
// it.
func ProjectUnsupportedFields(request Request, unsupported CapabilitySet, target WireFormat) (Request, Diagnostics) {
	return dropOptionalFields(request, target, slices.Concat(optionalSamplingControls, optionalRequestOptions), func(capability Capability, field string) string {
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
	return dropOptionalFields(request, target, optionalSamplingControls, func(capability Capability, field string) string {
		switch {
		case required.Supports(capability) && !available.Supports(capability):
			return target.APIName() + " has no " + field + " control"
		case field == "top_k" && target == AnthropicMessagesV1 && request.Sampling.TopK != nil && *request.Sampling.TopK < 0:
			return target.APIName() + " cannot carry top_k=-1 and samples without a top_k limit by default"
		}
		return ""
	})
}

// dropOptionalFields leaves out each of the fields that reason gives a reason
// for, with that reason in its diagnostic. store: false asks for nothing, so
// nothing is lost with it.
func dropOptionalFields(request Request, target WireFormat, optional []optionalFields, reason func(Capability, string) string) (Request, Diagnostics) {
	projected := request
	changed := false
	var diagnostics Diagnostics
	for _, option := range optional {
		for _, field := range option.fields {
			why := reason(option.capability, field)
			if why == "" {
				continue
			}
			dropped := false
			if field == participantNames {
				dropped = dropParticipantNames(&projected)
			} else {
				dropped, _ = BlockRequestField(&projected, field)
			}
			changed = changed || dropped
			if dropped && (field != "store" || *request.Store) {
				diagnostics = append(diagnostics, Diagnostic{
					Source: request.Trusted.SourceFormat, Target: target, Field: field,
					Action: DiagnosticDropped, Reason: why,
				})
			}
		}
	}
	if !changed {
		return request, nil
	}
	projected.Generation++ // The source envelope still carries the dropped fields.
	return projected, diagnostics
}

// HasParticipantNames reports whether a message or an instruction has a name.
func HasParticipantNames(request Request) bool {
	return slices.ContainsFunc(request.Instructions, func(instruction InstructionBlock) bool { return instruction.Name != "" }) ||
		slices.ContainsFunc(request.Messages, func(message Message) bool { return message.Name != "" })
}

// dropParticipantNames never edits the caller's messages.
func dropParticipantNames(request *Request) bool {
	if !HasParticipantNames(*request) {
		return false
	}
	request.Instructions, request.Messages = slices.Clone(request.Instructions), slices.Clone(request.Messages)
	for index := range request.Instructions {
		request.Instructions[index].Name = ""
	}
	for index := range request.Messages {
		request.Messages[index].Name = ""
	}
	return true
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
