// Package pluginruntime contains side-effect-free policy operations shared by
// provider dispatch and management previews. Persistence and network calls
// remain owned by the runtime services.
package pluginruntime

import (
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

type RequestParamsResult struct {
	Changed               bool     `json:"changed"`
	Blocked               []string `json:"blocked,omitempty"`
	DefaultedParams       []string `json:"defaulted_params,omitempty"`
	DefaultedOutputTokens bool     `json:"defaulted_output_tokens"`
	CappedOutputTokens    bool     `json:"capped_output_tokens"`
	CappedCandidateCount  bool     `json:"capped_candidate_count"`
}

// ApplyRequestParams implements the dispatch ordering: remove explicitly
// blocked parameters, then apply sampling/output defaults and caps.
func ApplyRequestParams(request *llmprotocol.Request, policy *config.RequestParamsPluginConfig) (RequestParamsResult, error) {
	result := RequestParamsResult{}
	if request == nil || policy == nil {
		return result, nil
	}
	for _, field := range policy.BlockedParams {
		blocked, err := llmprotocol.BlockRequestField(request, strings.TrimSpace(field))
		if err != nil {
			return result, err
		}
		if blocked {
			result.Blocked = append(result.Blocked, field)
		}
	}
	result.DefaultedParams = applySamplingDefaults(request, policy)
	if policy.DefaultMaxTokens.IsAuto() {
		result.DefaultedOutputTokens = llmprotocol.DefaultAutomaticOutput(request)
	} else {
		result.DefaultedOutputTokens = llmprotocol.DefaultOutputTokens(request, policy.DefaultMaxTokens.Fixed())
	}
	result.CappedOutputTokens = llmprotocol.CapOutputTokens(request, policy.MaxTokensLimit)
	result.CappedCandidateCount = llmprotocol.CapCandidateCount(request, policy.MaxN)
	result.Changed = len(result.Blocked) > 0 || len(result.DefaultedParams) > 0 || result.DefaultedOutputTokens || result.CappedOutputTokens || result.CappedCandidateCount
	return result, nil
}

func applySamplingDefaults(request *llmprotocol.Request, policy *config.RequestParamsPluginConfig) []string {
	var defaulted []string
	if !policyBlocksSamplingField(policy, "temperature") && llmprotocol.DefaultFloat64(&request.Sampling.Temperature, policy.Temperature) {
		defaulted = append(defaulted, "temperature")
	}
	if !policyBlocksSamplingField(policy, "top_p") && llmprotocol.DefaultFloat64(&request.Sampling.TopP, policy.TopP) {
		defaulted = append(defaulted, "top_p")
	}
	if !policyBlocksSamplingField(policy, "top_k") && llmprotocol.DefaultInt64(&request.Sampling.TopK, policy.TopK) {
		defaulted = append(defaulted, "top_k")
	}
	if !policyBlocksSamplingField(policy, "min_p") && llmprotocol.DefaultFloat64(&request.Sampling.MinP, policy.MinP) {
		defaulted = append(defaulted, "min_p")
	}
	if !policyBlocksSamplingField(policy, "repetition_penalty") && llmprotocol.DefaultFloat64(&request.Sampling.RepetitionPenalty, policy.RepetitionPenalty) {
		defaulted = append(defaulted, "repetition_penalty")
	}
	if !policyBlocksSamplingField(policy, "frequency_penalty") && llmprotocol.DefaultFloat64(&request.Sampling.FrequencyPenalty, policy.FrequencyPenalty) {
		defaulted = append(defaulted, "frequency_penalty")
	}
	if !policyBlocksSamplingField(policy, "presence_penalty") && llmprotocol.DefaultFloat64(&request.Sampling.PresencePenalty, policy.PresencePenalty) {
		defaulted = append(defaulted, "presence_penalty")
	}
	return defaulted
}

func policyBlocksSamplingField(policy *config.RequestParamsPluginConfig, target string) bool {
	if policy == nil {
		return false
	}
	for _, field := range policy.BlockedParams {
		if strings.TrimSpace(field) == target {
			return true
		}
	}
	return false
}
