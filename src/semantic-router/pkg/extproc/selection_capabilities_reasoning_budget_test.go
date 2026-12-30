package extproc

import (
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

func TestReasoningBudgetHintSurvivesOtherCandidateExclusions(t *testing.T) {
	router, budgetModel := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	contextModel := "context-limited-model"
	router.Config.ModelConfig[contextModel] = config.ModelParams{
		APIFormat: config.APIFormatOpenAI, ContextWindowSize: 1,
	}
	refs := []config.ModelRef{{Model: budgetModel}, {Model: contextModel}}
	request := testNeutralRequest("virtual", strings.Repeat("long context ", 100))
	request.ReasoningBudgetTokens = llmprotocol.Int64(1024)
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, request)
	ctx.VSRSelectedDecision = &config.Decision{Name: "budget-selection", ModelRefs: refs}
	ctx.VSRContextTokenCount = 100

	selected, err := router.capabilityEligibleSelectionContext(&selection.SelectionContext{
		DecisionName: "budget-selection", CandidateModels: refs,
	}, nil, ctx)
	require.Error(t, err)
	assert.Nil(t, selected)
	assert.ErrorContains(t, err, "no candidate supporting the request capabilities")
	assert.ErrorContains(t, err, "reasoning_budget_tokens in global.router.allow_lossy_translation")
}

func TestCapabilitySelectionLogsEachExcludedCandidate(t *testing.T) {
	router, openAIModel := routingTestRouterForFormat(llmprotocol.OpenAIChatV1)
	vllmModel := "target-vllm-chat"
	router.Config.ModelConfig[vllmModel] = config.ModelParams{
		PreferredEndpoints: []string{"vllm-backend"},
		APIFormat:          config.APIFormatOpenAI,
		ExternalModelIDs:   map[string]string{"vllm": "vllm-provider-model"},
	}
	router.Config.ProviderProfiles["vllm-provider"] = config.ProviderProfile{
		Type: "vllm", BaseURL: "http://127.0.0.1:8001/v1",
	}
	router.Config.VLLMEndpoints = append(router.Config.VLLMEndpoints, config.VLLMEndpoint{
		Name: "vllm-backend", Address: "127.0.0.1", Port: 8001,
		ProviderProfileName: "vllm-provider",
	})
	core, logs := observer.New(zapcore.WarnLevel)
	t.Cleanup(zap.ReplaceGlobals(zap.New(core)))

	refs := []config.ModelRef{{Model: openAIModel}, {Model: vllmModel}}
	request := testNeutralRequest("virtual", "hello")
	request.ReasoningBudgetTokens = llmprotocol.Int64(1024)
	ctx := routingTestContext(llmprotocol.OpenAIChatV1, request)
	ctx.RequestID = "selection-exclusion-log"
	ctx.VSRSelectedDecision = &config.Decision{Name: "budget-selection", ModelRefs: refs}

	selected, err := router.capabilityEligibleSelectionContext(&selection.SelectionContext{
		DecisionName: "budget-selection", CandidateModels: refs,
	}, nil, ctx)
	require.NoError(t, err)
	require.NotNil(t, selected)
	require.Equal(t, []config.ModelRef{{Model: vllmModel}}, selected.CandidateModels)

	entries := logs.FilterMessage("selection_candidate_excluded").All()
	require.Len(t, entries, 1)
	fields := entries[0].ContextMap()
	assert.Equal(t, "selection-exclusion-log", fields["request_id"])
	assert.Equal(t, "budget-selection", fields["decision"])
	assert.Equal(t, openAIModel, fields["candidate_model"])
	assert.Equal(t, "lossy_translation", fields["reason"])
}
