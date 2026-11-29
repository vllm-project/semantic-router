package extproc

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// A vLLM profile projects the neutral reasoning_budget_tokens to vLLM's
// thinking_token_budget, keeping reasoning_effort. An explicit native value
// wins; a provider that cannot honor the budget is refused.
func TestVLLMReasoningBudgetProjection(t *testing.T) {
	router := newReasoningRouter(
		config.ReasoningConfig{ReasoningFamilies: map[string]config.ReasoningFamilyConfig{
			"deepseek": {
				Type: config.ReasoningFamilyTypeTopLevelReasoningEffort, Parameter: "reasoning_effort",
				Levels: []string{"low", "high", "max"}, Default: "max",
				Modes: []string{config.ReasoningModeEnabled}, DefaultMode: config.ReasoningModeEnabled,
			},
		}},
		[]config.Decision{reasoningDecision("route", "", 0, "deepseek-model", boolPtr(true), "max")},
		map[string]config.ModelParams{"deepseek-model": {ReasoningFamily: "deepseek"}},
	)
	decision := router.Config.GetDecisionByName("route")
	dispatch := func() *providerDispatch {
		return &providerDispatch{
			logicalModel: "deepseek-model", targetFormat: llmprotocol.OpenAIChatV1,
			decisionName: "route", useReasoning: true, profile: localVLLMProviderProfile(),
		}
	}
	ctx := func() *RequestContext {
		return &RequestContext{VSRSelectedDecision: decision, SourceFormat: llmprotocol.OpenAIChatV1}
	}

	t.Run("projects neutral budget", func(t *testing.T) {
		body := []byte(`{"model":"deepseek-model","messages":[{"role":"user","content":"synthetic"}],"reasoning_effort":"max","reasoning_budget_tokens":1024}`)
		adapted, err := router.adaptProviderRequest(body, dispatch(), ctx())
		require.NoError(t, err)
		request := unmarshalReasoningRequest(t, adapted)
		assert.Equal(t, float64(1024), request["thinking_token_budget"])
		assert.Equal(t, "max", request["reasoning_effort"])
	})

	t.Run("explicit native value wins", func(t *testing.T) {
		body := []byte(`{"model":"deepseek-model","messages":[],"reasoning_budget_tokens":1024,"thinking_token_budget":512}`)
		adapted, err := router.adaptProviderRequest(body, dispatch(), ctx())
		require.NoError(t, err)
		request := unmarshalReasoningRequest(t, adapted)
		assert.Equal(t, float64(512), request["thinking_token_budget"])
	})

	t.Run("provider without native budget is refused", func(t *testing.T) {
		body := []byte(`{"model":"deepseek-model","messages":[],"reasoning_budget_tokens":1024}`)
		d := dispatch()
		d.profile = &config.ProviderProfile{Type: "custom"}
		_, err := router.adaptProviderRequest(body, d, ctx())
		require.Error(t, err)
	})

	// A Messages thinking budget translated into reasoning_budget_tokens must
	// not be refused on a non-vLLM Chat backend: main forwarded it. It is
	// dropped and reported instead.
	for _, profileType := range []string{"custom", "ollama", "sglang"} {
		t.Run("messages-derived budget is dropped on "+profileType, func(t *testing.T) {
			body := []byte(`{"model":"deepseek-model","messages":[],"reasoning_budget_tokens":1024}`)
			d := dispatch()
			d.profile = &config.ProviderProfile{Type: profileType}
			c := ctx()
			c.SourceFormat = llmprotocol.AnthropicMessagesV1
			c.SemanticRequest = &llmprotocol.Request{ReasoningBudgetTokens: llmprotocol.Int64(1024)}

			adapted, err := router.adaptProviderRequest(body, d, c)
			require.NoError(t, err)
			request := unmarshalReasoningRequest(t, adapted)
			assert.NotContains(t, request, "reasoning_budget_tokens")
			assert.NotContains(t, request, "thinking_token_budget")
			expected := messagesThinkingBudgetDiagnostic
			expected.Source = llmprotocol.AnthropicMessagesV1
			expected.Target = llmprotocol.OpenAIChatV1
			assert.Equal(t, llmprotocol.Diagnostics{expected}, c.ProtocolDiagnostics)

			// Re-adaptation on fallback must not duplicate the diagnostic.
			_, err = router.adaptProviderRequest(adapted, d, c)
			require.NoError(t, err)
			assert.Equal(t, llmprotocol.Diagnostics{expected}, c.ProtocolDiagnostics)
		})
	}

	t.Run("messages-derived budget still projects on vLLM", func(t *testing.T) {
		body := []byte(`{"model":"deepseek-model","messages":[],"reasoning_budget_tokens":1024}`)
		c := ctx()
		c.SourceFormat = llmprotocol.AnthropicMessagesV1
		c.SemanticRequest = &llmprotocol.Request{ReasoningBudgetTokens: llmprotocol.Int64(1024)}
		adapted, err := router.adaptProviderRequest(body, dispatch(), c)
		require.NoError(t, err)
		request := unmarshalReasoningRequest(t, adapted)
		assert.Equal(t, float64(1024), request["thinking_token_budget"])
		assert.Empty(t, c.ProtocolDiagnostics)
	})
}

// TestMessagesThinkingBudgetTranslationIsNotRefused drives a real Anthropic
// Messages request with thinking.budget_tokens through the codec into a Chat
// body, then through provider adaptation for a non-vLLM Chat backend. The
// budget is dropped and reported, not refused, so a Claude Code request keeps
// working on the backends that forwarded it before the vLLM projection.
func TestMessagesThinkingBudgetTranslationIsNotRefused(t *testing.T) {
	engine := protocolcodec.NewBuiltinEngine()
	messagesBody := []byte(`{"model":"deepseek-model","max_tokens":2048,` +
		`"thinking":{"type":"enabled","budget_tokens":1024},` +
		`"messages":[{"role":"user","content":"synthetic"}]}`)
	translated, err := engine.TranslateRequest(
		llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIChatV1, messagesBody, nil,
	)
	require.NoError(t, err)
	require.NotNil(t, translated.Request.ReasoningBudgetTokens)
	chatBody := translated.Body

	router := newReasoningRouter(
		config.ReasoningConfig{ReasoningFamilies: map[string]config.ReasoningFamilyConfig{
			"deepseek": {
				Type: config.ReasoningFamilyTypeTopLevelReasoningEffort, Parameter: "reasoning_effort",
				Levels: []string{"low", "high", "max"}, Default: "max",
				Modes: []string{config.ReasoningModeEnabled}, DefaultMode: config.ReasoningModeEnabled,
			},
		}},
		[]config.Decision{reasoningDecision("route", "", 0, "deepseek-model", boolPtr(true), "max")},
		map[string]config.ModelParams{"deepseek-model": {ReasoningFamily: "deepseek"}},
	)
	decision := router.Config.GetDecisionByName("route")
	dispatch := &providerDispatch{
		logicalModel: "deepseek-model", targetFormat: llmprotocol.OpenAIChatV1,
		decisionName: "route", useReasoning: true, profile: &config.ProviderProfile{Type: "openai"},
	}
	neutral := translated.Request
	ctx := &RequestContext{
		VSRSelectedDecision: decision, SourceFormat: llmprotocol.AnthropicMessagesV1,
		SemanticRequest: &neutral,
	}

	adapted, err := router.adaptProviderRequest(chatBody, dispatch, ctx)
	require.NoError(t, err)
	request := unmarshalReasoningRequest(t, adapted)
	assert.NotContains(t, request, "reasoning_budget_tokens")

	expected := messagesThinkingBudgetDiagnostic
	expected.Source = llmprotocol.AnthropicMessagesV1
	expected.Target = llmprotocol.OpenAIChatV1
	assert.Equal(t, llmprotocol.Diagnostics{expected}, ctx.ProtocolDiagnostics)
}
