package extproc

import (
	"net/url"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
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
// namespaced tools and contextual outputs there as its client declared them.
func (r *OpenAIRouter) projectResponsesHistoryForBackend(request llmprotocol.Request, model string, target llmprotocol.WireFormat, shadows ...*shadowTarget) (llmprotocol.Request, llmprotocol.Diagnostics) {
	hosted := false
	if len(shadows) > 0 {
		shadow := shadows[0]
		hosted = shadow != nil && isOpenAIHostedResponses(shadow.profile, shadow.baseURL, target)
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
	if target == llmprotocol.OpenAIResponsesV1 && !hosted {
		request = protocolcodec.ProjectContextualOutputsAsUserText(request)
	}
	return llmprotocol.ProjectResponsesReasoning(request, target, hosted)
}
