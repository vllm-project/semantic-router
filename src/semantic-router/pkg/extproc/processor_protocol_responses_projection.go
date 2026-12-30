package extproc

import (
	"net/url"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// isOpenAIHostedResponses uses provider identity and the resolved service URL.
// Compatibility gateways do not establish the provenance of opaque state.
func isOpenAIHostedResponses(profile *config.ProviderProfile, endpoint string, target llmprotocol.WireFormat) bool {
	if target != llmprotocol.OpenAIResponsesV1 || profile == nil || profile.Type != "openai" {
		return false
	}
	if profile.BaseURL != "" {
		endpoint = profile.BaseURL
	}
	if !strings.Contains(endpoint, "://") {
		endpoint = "https://" + endpoint
	}
	parsed, err := url.Parse(endpoint)
	if err != nil {
		return false
	}
	host := strings.ToLower(parsed.Hostname())
	return host == "api.openai.com" || host == "chatgpt.com" || strings.HasSuffix(host, ".openai.azure.com")
}

// Every endpoint must qualify because Envoy can send the model to any member
// of its pool. A shadow dispatch instead names one concrete endpoint. An
// OpenAI-hosted backend also reads tool namespaces, so a request sends its
// namespaced tools there as its client declared them. A model whose
// capabilities list reasoning_continuity, as a gateway in front of OpenAI's
// models can, receives the encrypted reasoning as an OpenAI-hosted backend
// does, and with it the hosted tool items that reasoning produced. Both get the
// phases of the model's messages from a client whose API has none, and are asked
// for the encrypted reasoning of one that gets it sealed (sealsReasoning).
func (r *OpenAIRouter) projectResponsesReasoningForBackend(ctx *RequestContext, request llmprotocol.Request, model string, target llmprotocol.WireFormat, shadows ...*shadowTarget) (llmprotocol.Request, llmprotocol.Diagnostics) {
	hosted, logicalModel := false, model
	if len(shadows) > 0 {
		shadow := shadows[0]
		hosted = shadow != nil && isOpenAIHostedResponses(shadow.profile, shadow.baseURL, target)
		if shadow != nil {
			logicalModel = shadow.logicalModel
		}
	} else if r != nil && r.Config != nil {
		endpoints := r.Config.GetEndpointsForModel(model)
		hosted = len(endpoints) > 0
		for _, endpoint := range endpoints {
			profile, profileErr := r.Config.GetProviderProfileForEndpoint(endpoint.Name)
			address, addressErr := endpoint.ResolveAddress(r.Config.ProviderProfiles)
			if profileErr != nil || addressErr != nil || !isOpenAIHostedResponses(profile, address, target) {
				hosted = false
				break
			}
		}
	}
	request.KeepToolNamespaces = hosted
	receives := hosted || r.declaresReasoningContinuity(logicalModel, target)
	if receives && request.Trusted.SourceFormat != llmprotocol.OpenAIResponsesV1 {
		request = llmprotocol.NameAssistantPhases(request)
		if len(shadows) == 0 && r.sealsReasoning(ctx, model) {
			request.IncludeEncryptedReasoning = true
			request.Generation++
		}
	}
	if request.IncludeEncryptedReasoning && target != llmprotocol.OpenAIResponsesV1 && r.sealsReasoning(ctx, model) {
		request.IncludeEncryptedReasoning = false // The Router answers that itself.
		request.Generation++
	}
	return llmprotocol.ProjectResponsesReasoning(request, target, receives)
}

// declaresReasoningContinuity reports whether model's capabilities list
// reasoning_continuity for a Responses backend.
func (r *OpenAIRouter) declaresReasoningContinuity(model string, target llmprotocol.WireFormat) bool {
	if target != llmprotocol.OpenAIResponsesV1 {
		return false
	}
	declared, annotated := r.declaredModelCapabilities(model)
	return annotated && declared.Supports(llmprotocol.CapabilityReasoningContinuity)
}
