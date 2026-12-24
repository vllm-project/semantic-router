package pluginruntime

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestRequestParamsBlockedOutputIsDefaultedBeforeCap(t *testing.T) {
	defaultTokens, maxTokens, maxN := 100, 50, 1
	request := &llmprotocol.Request{CandidateCount: llmprotocol.Int64(3), Sampling: llmprotocol.Sampling{MaxOutputTokens: llmprotocol.Int64(1000)}}
	result, err := ApplyRequestParams(request, &config.RequestParamsPluginConfig{BlockedParams: []string{"max_tokens"}, DefaultMaxTokens: config.FixedOutputTokenDefault(defaultTokens), MaxTokensLimit: &maxTokens, MaxN: &maxN})
	if err != nil {
		t.Fatal(err)
	}
	if *request.Sampling.MaxOutputTokens != 50 || *request.CandidateCount != 1 || !result.DefaultedOutputTokens || !result.CappedOutputTokens || !result.CappedCandidateCount {
		t.Fatalf("wrong policy effects: %+v, request %+v", result, request)
	}
}

// A route whose backends run speculative decoding can remove the two sampling
// controls such a vLLM backend rejects.
func TestRequestParamsBlocksMinPAndLogitBias(t *testing.T) {
	minP := 0.05
	request := &llmprotocol.Request{Sampling: llmprotocol.Sampling{MinP: &minP, LogitBias: map[string]float64{"42": -100}}}
	result, err := ApplyRequestParams(request, &config.RequestParamsPluginConfig{BlockedParams: []string{"min_p", "logit_bias"}})
	if err != nil {
		t.Fatal(err)
	}
	if request.Sampling.MinP != nil || request.Sampling.LogitBias != nil || !result.Changed ||
		len(result.Blocked) != 2 || result.Blocked[0] != "min_p" || result.Blocked[1] != "logit_bias" {
		t.Fatalf("request params did not block min_p and logit_bias: sampling=%+v result=%+v", request.Sampling, result)
	}
}

func TestRequestParamsBlocksPromptCacheKey(t *testing.T) {
	request := &llmprotocol.Request{PromptCacheKey: "codex-session"}
	result, err := ApplyRequestParams(request, &config.RequestParamsPluginConfig{BlockedParams: []string{"prompt_cache_key"}})
	if err != nil {
		t.Fatal(err)
	}
	if request.PromptCacheKey != "" || !result.Changed || len(result.Blocked) != 1 || result.Blocked[0] != "prompt_cache_key" {
		t.Fatalf("request params did not block prompt_cache_key: request=%+v result=%+v", request, result)
	}
}

func TestRequestParamsSamplingDefaultsPreserveExplicitCallerAndApplyAfterBlock(t *testing.T) {
	tempDefault := 1.0
	topPDefault := 0.95
	topKDefault := int64(64)
	minPDefault := 0.05
	repDefault := 1.1
	freqDefault := 0.2
	presDefault := 1.5

	callerTemp := 0.2
	callerTopP := 0.5
	request := &llmprotocol.Request{
		Sampling: llmprotocol.Sampling{
			Temperature: &callerTemp,
			TopP:        &callerTopP,
		},
	}
	result, err := ApplyRequestParams(request, &config.RequestParamsPluginConfig{
		BlockedParams:     []string{"top_p"},
		Temperature:       &tempDefault,
		TopP:              &topPDefault,
		TopK:              &topKDefault,
		MinP:              &minPDefault,
		RepetitionPenalty: &repDefault,
		FrequencyPenalty:  &freqDefault,
		PresencePenalty:   &presDefault,
	})
	if err != nil {
		t.Fatal(err)
	}
	// Explicit caller temperature (0.2) is preserved; blocked top_p (0.5) is cleared and replaced by default (0.95).
	if *request.Sampling.Temperature != 0.2 {
		t.Fatalf("explicit caller temperature overwritten: got %v, want 0.2", *request.Sampling.Temperature)
	}
	if *request.Sampling.TopP != 0.95 {
		t.Fatalf("blocked top_p was not defaulted: got %v, want 0.95", *request.Sampling.TopP)
	}
	if *request.Sampling.TopK != 64 || *request.Sampling.MinP != 0.05 ||
		*request.Sampling.RepetitionPenalty != 1.1 || *request.Sampling.FrequencyPenalty != 0.2 ||
		*request.Sampling.PresencePenalty != 1.5 {
		t.Fatalf("sampling defaults were not applied: %+v", request.Sampling)
	}
	if !result.Changed || len(result.DefaultedParams) != 6 {
		t.Fatalf("unexpected DefaultedParams: %+v", result)
	}
}
