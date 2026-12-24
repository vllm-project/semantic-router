package extproc

import (
	"maps"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// callerRequestParamsState snapshots the neutral request fields that
// request_params can block, default, or cap so alternate admission and
// fallback candidates evaluate their own effective request_params against the
// caller's original parameters instead of inheriting the primary candidate's.
type callerRequestParamsState struct {
	sampling             llmprotocol.Sampling
	candidateCount       *int64
	outputFormat         llmprotocol.OutputFormat
	parallelToolCalls    *bool
	store                *bool
	metadata             map[string]string
	cacheSalt            *string
	promptCacheKey       string
	promptCacheRetention string
	tools                []llmprotocol.Tool
	toolChoice           llmprotocol.ToolChoice
	reasoningEffort      string
	reasoningBudget      *int64
}

func captureCallerRequestParamsState(request *llmprotocol.Request, policy *config.RequestParamsPluginConfig) *callerRequestParamsState {
	if request == nil {
		return nil
	}
	state := &callerRequestParamsState{
		sampling:             cloneSamplingState(request.Sampling),
		candidateCount:       cloneInt64Ptr(request.CandidateCount),
		outputFormat:         request.OutputFormat,
		parallelToolCalls:    cloneBoolPtr(request.ParallelToolCalls),
		store:                cloneBoolPtr(request.Store),
		metadata:             maps.Clone(request.Metadata),
		cacheSalt:            cloneStringPtr(request.CacheSalt),
		promptCacheKey:       request.PromptCacheKey,
		promptCacheRetention: request.PromptCacheRetention,
		toolChoice:           request.ToolChoice,
		reasoningEffort:      request.ReasoningEffort,
		reasoningBudget:      cloneInt64Ptr(request.ReasoningBudgetTokens),
	}
	if request.OutputFormat.Schema != nil {
		state.outputFormat.Schema = slices.Clone(request.OutputFormat.Schema)
	}
	if policyBlocksField(policy, "tools") && len(request.Tools) > 0 {
		state.tools = slices.Clone(request.Tools)
	}
	return state
}

// restoreCallerRequestParamsState resets fields mutated by a prior candidate's
// request_params policy before applying another candidate's policy. When
// preservePostDispatchTools is true, tools/tool_choice left after the primary's
// tools plugin are kept unless the primary's request_params explicitly blocked
// them.
func (s *callerRequestParamsState) restore(
	request *llmprotocol.Request,
	primaryPolicy *config.RequestParamsPluginConfig,
	preservePostDispatchTools bool,
) {
	if s == nil || request == nil {
		return
	}
	request.Sampling = cloneSamplingState(s.sampling)
	request.CandidateCount = cloneInt64Ptr(s.candidateCount)
	request.OutputFormat = s.outputFormat
	if s.outputFormat.Schema != nil {
		request.OutputFormat.Schema = slices.Clone(s.outputFormat.Schema)
	}
	request.ParallelToolCalls = cloneBoolPtr(s.parallelToolCalls)
	request.Store = cloneBoolPtr(s.store)
	request.Metadata = maps.Clone(s.metadata)
	request.CacheSalt = cloneStringPtr(s.cacheSalt)
	request.PromptCacheKey = s.promptCacheKey
	request.PromptCacheRetention = s.promptCacheRetention
	if policyBlocksField(primaryPolicy, "reasoning_effort") {
		request.ReasoningEffort = s.reasoningEffort
	}
	if policyBlocksField(primaryPolicy, "reasoning_budget_tokens") {
		request.ReasoningBudgetTokens = cloneInt64Ptr(s.reasoningBudget)
	}
	if !preservePostDispatchTools || policyBlocksField(primaryPolicy, "tools") {
		if s.tools != nil {
			request.Tools = slices.Clone(s.tools)
		}
	}
	if !preservePostDispatchTools || policyBlocksField(primaryPolicy, "tool_choice") || policyBlocksField(primaryPolicy, "tools") {
		request.ToolChoice = s.toolChoice
	}
}

func policyBlocksField(policy *config.RequestParamsPluginConfig, target string) bool {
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

func cloneSamplingState(s llmprotocol.Sampling) llmprotocol.Sampling {
	cloned := llmprotocol.Sampling{
		Temperature:          cloneFloat64Ptr(s.Temperature),
		TopP:                 cloneFloat64Ptr(s.TopP),
		TopK:                 cloneInt64Ptr(s.TopK),
		MinP:                 cloneFloat64Ptr(s.MinP),
		LogitBias:            maps.Clone(s.LogitBias),
		RepetitionPenalty:    cloneFloat64Ptr(s.RepetitionPenalty),
		MaxOutputTokens:      cloneInt64Ptr(s.MaxOutputTokens),
		Seed:                 cloneInt64Ptr(s.Seed),
		FrequencyPenalty:     cloneFloat64Ptr(s.FrequencyPenalty),
		PresencePenalty:      cloneFloat64Ptr(s.PresencePenalty),
		Stop:                 slices.Clone(s.Stop),
		AutomaticOutput:      s.AutomaticOutput,
		AutomaticOutputCap:   cloneInt64Ptr(s.AutomaticOutputCap),
		AutomaticInputTokens: cloneInt64Ptr(s.AutomaticInputTokens),
	}
	return cloned
}

func cloneFloat64Ptr(v *float64) *float64 {
	if v == nil {
		return nil
	}
	cp := *v
	return &cp
}

func cloneInt64Ptr(v *int64) *int64 {
	if v == nil {
		return nil
	}
	cp := *v
	return &cp
}

func cloneStringPtr(v *string) *string {
	if v == nil {
		return nil
	}
	cp := *v
	return &cp
}
