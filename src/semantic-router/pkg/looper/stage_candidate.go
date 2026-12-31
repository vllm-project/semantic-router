package looper

import (
	"encoding/json"
	"fmt"
	"slices"

	"github.com/openai/openai-go"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// validateLooperStageCandidate runs after all stage and client wire mutations,
// before the connector can send any request. It preserves legacy calls without
// an explicit recipe policy, including their existing context-growth check.
func validateLooperStageCandidate(base *Request, body []byte, model string, logprobs *LogprobsConfig) error {
	if base == nil || !selection.CandidateRequirementsEnabled(base.CandidateRequirements) {
		return nil
	}
	if !slices.Contains(base.PermittedModels, model) {
		return fmt.Errorf("%w: looper model %q is outside the permitted worker and helper set", selection.ErrNoEligibleCandidates, model)
	}
	params, ok := selection.CandidateModelParams(base.ModelParams, base.ModelRefs, model)
	if !ok {
		return fmt.Errorf("%w: looper model %q has no declared metadata", selection.ErrNoEligibleCandidates, model)
	}
	codec := protocolcodec.OpenAIChatCodec{}
	if logprobs != nil && logprobs.Enabled {
		// The client itself generated bounded native Chat logprob evidence.
		// Authenticated internal dispatch preserves these two fields separately
		// from the neutral protocol; they change neither input nor output size.
		// Keep the actual wire body untouched and decode all semantic fields.
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(body, &fields); err != nil {
			return fmt.Errorf("%w: looper stage wire is invalid", selection.ErrNoEligibleCandidates)
		}
		delete(fields, "logprobs")
		delete(fields, "top_logprobs")
		var err error
		body, err = json.Marshal(fields)
		if err != nil {
			return fmt.Errorf("%w: looper stage wire is invalid", selection.ErrNoEligibleCandidates)
		}
	}
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequestForMutation(llmprotocol.OpenAIChatV1, body)
	if err != nil {
		// Codec diagnostics may include field values; admission errors expose
		// only the stage model and never its prompt or tool definitions.
		return fmt.Errorf("%w: looper model %q stage cannot be represented by its Chat codec", selection.ErrNoEligibleCandidates, model)
	}
	// A refusal rests on the estimate without reserves.
	demand := selection.DemandForRequest(&request).WithoutReserves()
	if err := selection.ValidateCandidateRequirements(base.CandidateRequirements, model, params, demand); err != nil {
		return err
	}
	return selection.ValidateCandidateCodec(base.CandidateRequirements, model, codec.Capabilities(), demand)
}

func capLooperStageOutput(base *Request, request *openai.ChatCompletionNewParams, model string) error {
	if base == nil {
		return nil
	}
	policy := effectiveLooperStageRequestParams(base, model)
	limit := base.MaxTokensLimit
	if policy != nil && policy.MaxTokensLimit != nil {
		limit = policy.MaxTokensLimit
	}
	if policy == nil && limit == nil {
		return nil
	}
	if request.MaxTokens.Valid() && request.MaxCompletionTokens.Valid() && request.MaxTokens.Value != request.MaxCompletionTokens.Value {
		return fmt.Errorf("%w: looper stage has conflicting output limits", selection.ErrNoEligibleCandidates)
	}
	hasCompletion := request.MaxCompletionTokens.Valid()
	hasMaxTokens := request.MaxTokens.Valid()
	view := llmprotocol.Request{}
	if hasCompletion {
		view.Sampling.MaxOutputTokens = llmprotocol.Int64(request.MaxCompletionTokens.Value)
	} else if hasMaxTokens {
		view.Sampling.MaxOutputTokens = llmprotocol.Int64(request.MaxTokens.Value)
	}
	changed := false
	if policy != nil {
		for _, blocked := range policy.BlockedParams {
			switch blocked {
			case "max_tokens", "max_completion_tokens", "max_output_tokens":
				if view.Sampling.MaxOutputTokens != nil {
					view.Sampling.MaxOutputTokens = nil
					changed = true
				}
			case "n":
				if request.N.Valid() {
					request.N = openai.ChatCompletionNewParams{}.N
				}
			}
		}
		if policy.MaxN != nil && *policy.MaxN > 0 && request.N.Valid() && request.N.Value > int64(*policy.MaxN) {
			request.N = openai.Int(int64(*policy.MaxN))
		}
		if defaultMax := policy.DefaultMaxTokens.Fixed(); defaultMax != nil && *defaultMax > 0 && view.Sampling.MaxOutputTokens == nil {
			v := int64(*defaultMax)
			view.Sampling.MaxOutputTokens = &v
			changed = true
		}
	}
	if llmprotocol.CapOutputTokens(&view, limit) {
		changed = true
	}
	if !changed {
		return nil
	}
	if view.Sampling.MaxOutputTokens == nil {
		request.MaxCompletionTokens = openai.ChatCompletionNewParams{}.MaxCompletionTokens
		request.MaxTokens = openai.ChatCompletionNewParams{}.MaxTokens
		return nil
	}
	if hasCompletion {
		request.MaxCompletionTokens = openai.Int(*view.Sampling.MaxOutputTokens)
	}
	if hasMaxTokens || !hasCompletion {
		request.MaxTokens = openai.Int(*view.Sampling.MaxOutputTokens)
	}
	return nil
}

func effectiveLooperStageRequestParams(base *Request, model string) *config.RequestParamsPluginConfig {
	if base == nil {
		return nil
	}
	var over *config.RequestParamsPluginConfig
	if model != "" {
		matched := false
		for i := range base.ModelRefs {
			ref := &base.ModelRefs[i]
			if ref.LoRAName == model || (ref.LoRAName == "" && ref.Model == model) {
				over = ref.RequestParams
				matched = true
				break
			}
		}
		if !matched {
			for i := range base.ModelRefs {
				if base.ModelRefs[i].Model == model {
					over = base.ModelRefs[i].RequestParams
					break
				}
			}
		}
	}
	return config.MergeRequestParamsConfig(base.RequestParams, over)
}
