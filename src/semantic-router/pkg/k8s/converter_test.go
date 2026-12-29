package k8s

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
	"k8s.io/apimachinery/pkg/runtime"
	k8syaml "k8s.io/apimachinery/pkg/util/yaml"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/apis/vllm.ai/v1alpha1"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestConvertDecisionPreservesNestedContextCompression(t *testing.T) {
	converter := &CRDConverter{}
	decision, err := converter.convertDecision(v1alpha1.Decision{
		Name: "compressed",
		Plugins: []v1alpha1.DecisionPlugin{{
			Type: config.DecisionPluginContext,
			Configuration: &runtime.RawExtension{Raw: []byte(`{
				"enabled": true,
				"compress": {
					"mode": "auto",
					"targets": {
						"tool_outputs": {
							"mode": "extractive",
							"min_tokens": 2000,
							"target_tokens": 1000
						}
					}
				}
			}`)},
		}},
	})
	require.NoError(t, err)
	require.Len(t, decision.Plugins, 1)
	var pluginConfig config.ContextPluginConfig
	require.NoError(
		t,
		config.UnmarshalPluginConfig(
			decision.Plugins[0].Configuration,
			&pluginConfig,
		),
	)
	require.NotNil(t, pluginConfig.Compress)
	require.NotNil(t, pluginConfig.Compress.Targets)
	assert.Equal(t, 1000, pluginConfig.Compress.Targets.ToolOutputs.TargetTokens)
}

func TestConvertDecisionPreservesOnUnknown(t *testing.T) {
	converter := &CRDConverter{}
	decision, err := converter.convertDecision(v1alpha1.Decision{
		Name: "guarded",
		Signals: v1alpha1.SignalCombination{
			Operator:  "AND",
			OnUnknown: "fail_request",
		},
	})
	require.NoError(t, err)
	assert.Equal(t, config.RuleOnUnknownFailRequest, decision.Rules.OnUnknown)
}

// TestConverterWithTestData tests the converter with input/output test data
// This test reads YAML files from testdata/input, converts them, and writes output to testdata/output
func TestConverterWithTestData(t *testing.T) {
	testdataDir := "testdata"
	inputDir := filepath.Join(testdataDir, "input")
	outputDir := filepath.Join(testdataDir, "output")
	baseConfigPath := filepath.Join(testdataDir, "base-config.yaml")

	// Ensure output directory exists
	err := os.MkdirAll(outputDir, 0o755)
	require.NoError(t, err, "Failed to create output directory")

	// Load base config (static parts)
	baseConfigData, err := os.ReadFile(baseConfigPath)
	require.NoError(t, err, "Failed to read base config file: %s", baseConfigPath)

	baseRouterConfig, err := config.ParseYAMLBytes(baseConfigData)
	require.NoError(t, err, "Failed to parse canonical base config")

	var baseCanonical config.CanonicalConfig
	err = yaml.Unmarshal(baseConfigData, &baseCanonical)
	require.NoError(t, err, "Failed to unmarshal canonical base config")

	// Read all input files
	inputFiles, err := os.ReadDir(inputDir)
	require.NoError(t, err, "Failed to read input directory")

	converter := NewCRDConverter()

	for _, inputFile := range inputFiles {
		if !strings.HasSuffix(inputFile.Name(), ".yaml") && !strings.HasSuffix(inputFile.Name(), ".yml") {
			continue
		}

		t.Run(inputFile.Name(), func(t *testing.T) {
			inputPath := filepath.Join(inputDir, inputFile.Name())
			outputPath := filepath.Join(outputDir, inputFile.Name())

			// Read input file
			inputData, err := os.ReadFile(inputPath)
			require.NoError(t, err, "Failed to read input file: %s", inputPath)

			// Parse YAML documents (pool and route)
			pool, route, err := parseInputYAML(inputData)
			require.NoError(t, err, "Failed to parse input YAML: %s", inputPath)
			require.NotNil(t, pool, "IntelligentPool should not be nil")
			require.NotNil(t, route, "IntelligentRoute should not be nil")

			// Validate CRDs
			err = validateCRDs(pool, route, baseRouterConfig)
			require.NoError(t, err, "CRD validation failed for %s", inputFile.Name())

			outputConfig, err := converter.Convert(pool, route, &baseCanonical)
			require.NoError(t, err, "Failed to convert CRDs to canonical config")

			// Marshal to YAML with 2-space indentation
			var buf strings.Builder
			encoder := yaml.NewEncoder(&buf)
			encoder.SetIndent(2) // Set 2-space indentation to match yamllint config
			err = encoder.Encode(outputConfig)
			require.NoError(t, err, "Failed to marshal output config")
			encoder.Close()

			// Write output file
			err = os.WriteFile(outputPath, []byte(buf.String()), 0o644)
			require.NoError(t, err, "Failed to write output file: %s", outputPath)

			t.Logf("Generated output file: %s", outputPath)

			decoder := yaml.NewDecoder(strings.NewReader(buf.String()))
			decoder.KnownFields(true)
			var strictCanonical config.CanonicalConfig
			err = decoder.Decode(&strictCanonical)
			require.NoError(t, err, "Failed strict canonical decode")

			validateConfig, err := config.ParseYAMLBytes([]byte(buf.String()))
			require.NoError(t, err, "Failed runtime parse validation")
			assert.Equal(t, config.ConfigSourceKubernetes, validateConfig.ConfigSource, "ConfigSource should remain kubernetes")
			assert.Equal(t, baseRouterConfig.ModelSelection.Enabled, validateConfig.ModelSelection.Enabled, "model_selection.enabled mismatch")
			assert.Equal(t, pool.Spec.DefaultModel, validateConfig.DefaultModel, "default model mismatch")
			assert.Len(t, validateConfig.Decisions, len(route.Spec.Decisions), "Decisions count mismatch")
			assert.Len(t, validateConfig.ModelConfig, len(pool.Spec.Models), "Model catalog count mismatch")
		})
	}
}

// parseInputYAML parses a multi-document YAML file containing IntelligentPool and IntelligentRoute
func parseInputYAML(data []byte) (*v1alpha1.IntelligentPool, *v1alpha1.IntelligentRoute, error) {
	decoder := k8syaml.NewYAMLOrJSONDecoder(strings.NewReader(string(data)), 4096)

	var pool *v1alpha1.IntelligentPool
	var route *v1alpha1.IntelligentRoute

	for {
		var obj map[string]interface{}
		err := decoder.Decode(&obj)
		if err != nil {
			// Check for EOF
			if strings.Contains(err.Error(), "EOF") {
				break
			}
			return nil, nil, err
		}

		if obj == nil {
			continue
		}

		kind, ok := obj["kind"].(string)
		if !ok {
			continue
		}

		switch kind {
		case "IntelligentPool":
			pool = &v1alpha1.IntelligentPool{}
			if err := remarshalYAMLObject(obj, pool); err != nil {
				return nil, nil, err
			}
		case "IntelligentRoute":
			route = &v1alpha1.IntelligentRoute{}
			if err := remarshalYAMLObject(obj, route); err != nil {
				return nil, nil, err
			}
		}
	}

	return pool, route, nil
}

func remarshalYAMLObject(input map[string]interface{}, target interface{}) error {
	data, err := yaml.Marshal(input)
	if err != nil {
		return err
	}
	return yaml.Unmarshal(data, target)
}

// validateCRDs validates IntelligentPool and IntelligentRoute CRDs
// This mirrors the validation logic in controller.go
func validateCRDs(pool *v1alpha1.IntelligentPool, route *v1alpha1.IntelligentRoute, staticConfig *config.RouterConfig) error {
	var reasoningFamilies map[string]config.ReasoningFamilyConfig
	if staticConfig != nil {
		reasoningFamilies = staticConfig.ReasoningFamilies
	}
	return validatePoolRoute(pool, route, reasoningFamilies)
}

func testValidationBaseConfig() *config.RouterConfig {
	return &config.RouterConfig{
		IntelligentRouting: config.IntelligentRouting{
			ReasoningConfig: config.ReasoningConfig{
				ReasoningFamilies: map[string]config.ReasoningFamilyConfig{
					"qwen3": {
						Type:      "chat_template_kwargs",
						Parameter: "enable_thinking",
					},
				},
			},
		},
	}
}

func testPoolWithModels(models ...v1alpha1.ModelConfig) *v1alpha1.IntelligentPool {
	return &v1alpha1.IntelligentPool{
		Spec: v1alpha1.IntelligentPoolSpec{
			DefaultModel: "test-model",
			Models:       models,
		},
	}
}

func testRouteWithKeywords(
	keywords []v1alpha1.KeywordSignal,
	decisions ...v1alpha1.Decision,
) *v1alpha1.IntelligentRoute {
	return &v1alpha1.IntelligentRoute{
		Spec: v1alpha1.IntelligentRouteSpec{
			Signals:   v1alpha1.Signals{Keywords: keywords},
			Decisions: decisions,
		},
	}
}

func testDecision(
	modelRefs []v1alpha1.ModelRef,
	conditions ...v1alpha1.SignalCondition,
) v1alpha1.Decision {
	return v1alpha1.Decision{
		Name:     "test-decision",
		Priority: 100,
		Signals: v1alpha1.SignalCombination{
			Operator:   "AND",
			Conditions: conditions,
		},
		ModelRefs: modelRefs,
	}
}

func TestConvertProviderMetadataPreservesCachePricing(t *testing.T) {
	cachedInputPrice := 0.0000001
	cacheWritePrice := 0.00000125
	converted := convertProviderMetadata([]v1alpha1.ModelConfig{{
		Name: "gpt-5.6-luna",
		Pricing: &v1alpha1.ModelPricing{
			Currency:              "USD",
			InputTokenPrice:       0.000001,
			CachedInputTokenPrice: &cachedInputPrice,
			CacheWriteTokenPrice:  &cacheWritePrice,
			OutputTokenPrice:      0.000006,
		},
	}})

	require.Len(t, converted, 1)
	pricing := converted[0].Pricing
	assert.Equal(t, "USD", pricing.Currency)
	assert.InDelta(t, 1.0, pricing.PromptPer1M, 1e-12)
	require.NotNil(t, pricing.CachedInputPer1M)
	assert.InDelta(t, 0.1, *pricing.CachedInputPer1M, 1e-12)
	require.NotNil(t, pricing.CacheWritePer1M)
	assert.InDelta(t, 1.25, *pricing.CacheWritePer1M, 1e-12)
	assert.InDelta(t, 6.0, pricing.CompletionPer1M, 1e-12)
}

// A pricing block without a currency is USD, so zero prices make a model free
// instead of leaving it for the catalog's list price.
func TestConvertProviderMetadataKeepsAWrittenZeroPrice(t *testing.T) {
	converted := convertProviderMetadata([]v1alpha1.ModelConfig{{Name: "free", Pricing: &v1alpha1.ModelPricing{}}})

	require.Len(t, converted, 1)
	assert.Equal(t, config.ModelPricing{Currency: "USD"}, converted[0].Pricing)
}

func TestConvertProviderMetadataUsesCatalogAndNestedReasoning(t *testing.T) {
	converted := convertProviderMetadata([]v1alpha1.ModelConfig{
		{
			Name:    "frontier",
			Catalog: "vendor/reasoner-v1",
		},
		{
			Name: "private-reasoner",
			Reasoning: &v1alpha1.ModelReasoning{
				Type:      config.ReasoningFamilyTypeChatTemplateKwargs,
				Parameter: "think_mode",
				Levels:    []string{"low", "high"},
				Default:   "high",
			},
		},
	})

	require.Len(t, converted, 2)
	assert.Equal(t, "vendor/reasoner-v1", converted[0].Catalog)
	assert.Nil(t, converted[0].Reasoning)
	require.NotNil(t, converted[1].Reasoning)
	assert.Equal(t, config.ReasoningFamilyTypeChatTemplateKwargs, converted[1].Reasoning.Type)
	assert.Equal(t, "think_mode", converted[1].Reasoning.Parameter)
	assert.Equal(t, []string{"low", "high"}, converted[1].Reasoning.Levels)
	assert.Equal(t, "high", converted[1].Reasoning.Default)
}

func TestConvertProviderMetadataDeclaresEveryPoolModel(t *testing.T) {
	models := convertProviderMetadata([]v1alpha1.ModelConfig{
		{Name: "frontier", Catalog: "vendor/reasoner-v1", LoRAs: []v1alpha1.LoRAConfig{{Name: "expert"}}},
		{Name: "private-model"},
	})

	require.Len(t, models, 2)
	assert.Equal(t, "frontier", models[0].Name)
	assert.Equal(t, "vendor/reasoner-v1", models[0].Catalog)
	require.Len(t, models[0].LoRAs, 1)
	assert.Equal(t, "expert", models[0].LoRAs[0].Name)
	assert.Equal(t, "private-model", models[1].Name)
}

func TestCRDConverterConvertsKeywordCounts(t *testing.T) {
	pool := testPoolWithModels(v1alpha1.ModelConfig{Name: "test-model"})
	four, sixteen := 4.0, 16.0
	route := &v1alpha1.IntelligentRoute{
		Spec: v1alpha1.IntelligentRouteSpec{
			Signals: v1alpha1.Signals{
				Keywords: []v1alpha1.KeywordSignal{
					{
						Name:        "many_questions",
						Description: "Prompts that contain many explicit questions.",
						Operator:    "OR",
						Method:      "regex",
						Keywords:    []string{`[?？]`},
						Count:       &v1alpha1.NumericPredicate{GTE: &four},
					},
					{Name: "constraint_dense", Operator: "OR", Keywords: []string{"at most"}, Density: &v1alpha1.NumericPredicate{GT: &sixteen}},
				},
			},
			Decisions: []v1alpha1.Decision{
				testDecision(
					[]v1alpha1.ModelRef{{Model: "test-model"}},
					v1alpha1.SignalCondition{Type: "keyword", Name: "many_questions"},
				),
			},
		},
	}

	err := validateCRDs(pool, route, testValidationBaseConfig())
	require.NoError(t, err)

	outputConfig, err := NewCRDConverter().Convert(pool, route, &config.CanonicalConfig{})
	require.NoError(t, err)
	require.Len(t, outputConfig.Recipes[0].Signals.Keywords, 2)

	counted, dense := outputConfig.Recipes[0].Signals.Keywords[0], outputConfig.Recipes[0].Signals.Keywords[1]
	assert.Equal(t, "Prompts that contain many explicit questions.", counted.Description)
	assert.Equal(t, "regex", counted.Method)
	assert.Equal(t, config.NumericPredicate{GTE: &four}, *counted.Count)
	assert.Nil(t, counted.Density)
	assert.Equal(t, config.NumericPredicate{GT: &sixteen}, *dense.Density)
}

// TestCRDValidationErrors tests that validation catches various error conditions
func TestCRDValidationErrors(t *testing.T) {
	testCases := append(coreCRDValidationErrorCases(), reasoningCRDValidationErrorCases()...)
	baseConfig := testValidationBaseConfig()
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			err := validateCRDs(tc.pool, tc.route, baseConfig)
			assert.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantError)
		})
	}
}

type crdValidationErrorCase struct {
	name      string
	pool      *v1alpha1.IntelligentPool
	route     *v1alpha1.IntelligentRoute
	wantError string
}

func coreCRDValidationErrorCases() []crdValidationErrorCase {
	return []crdValidationErrorCase{
		{
			name: "DuplicateKeywordSignal",
			pool: testPoolWithModels(v1alpha1.ModelConfig{Name: "test-model"}),
			route: testRouteWithKeywords(
				[]v1alpha1.KeywordSignal{
					{Name: "urgent", Operator: "OR", Keywords: []string{"urgent"}},
					{Name: "urgent", Operator: "OR", Keywords: []string{"critical"}},
				},
			),
			wantError: "duplicate keyword signal name: urgent",
		},
		{
			name: "UnknownKeywordSignalReference",
			pool: testPoolWithModels(v1alpha1.ModelConfig{Name: "test-model"}),
			route: testRouteWithKeywords(
				[]v1alpha1.KeywordSignal{{Name: "urgent", Operator: "OR", Keywords: []string{"urgent"}}},
				testDecision(
					[]v1alpha1.ModelRef{{Model: "test-model"}},
					v1alpha1.SignalCondition{Type: "keyword", Name: "nonexistent"},
				),
			),
			wantError: "references unknown keyword signal: nonexistent",
		},
		{
			name: "UnknownConversationSignalReference",
			pool: testPoolWithModels(v1alpha1.ModelConfig{Name: "test-model"}),
			route: &v1alpha1.IntelligentRoute{
				Spec: v1alpha1.IntelligentRouteSpec{
					Signals: v1alpha1.Signals{
						Conversation: []v1alpha1.ConversationSignal{{
							Name:    "has_tools",
							Feature: v1alpha1.ConversationCRDFeature{Type: "exists", Source: v1alpha1.ConversationCRDSource{Type: "tool_definition"}},
						}},
					},
					Decisions: []v1alpha1.Decision{
						testDecision(
							[]v1alpha1.ModelRef{{Model: "test-model"}},
							v1alpha1.SignalCondition{Type: "conversation", Name: "missing_conversation"},
						),
					},
				},
			},
			wantError: "references unknown conversation signal: missing_conversation",
		},
		{
			name: "UnknownModelReference",
			pool: testPoolWithModels(v1alpha1.ModelConfig{Name: "test-model"}),
			route: testRouteWithKeywords(
				[]v1alpha1.KeywordSignal{{Name: "urgent", Operator: "OR", Keywords: []string{"urgent"}}},
				testDecision(
					[]v1alpha1.ModelRef{{Model: "nonexistent-model"}},
					v1alpha1.SignalCondition{Type: "keyword", Name: "urgent"},
				),
			),
			wantError: "references unknown model: nonexistent-model",
		},
		{
			name: "UnknownLoRAReference",
			pool: testPoolWithModels(v1alpha1.ModelConfig{
				Name:  "test-model",
				LoRAs: []v1alpha1.LoRAConfig{{Name: "expert-lora"}},
			}),
			route: testRouteWithKeywords(
				[]v1alpha1.KeywordSignal{{Name: "urgent", Operator: "OR", Keywords: []string{"urgent"}}},
				testDecision(
					[]v1alpha1.ModelRef{{Model: "test-model", LoRAName: "nonexistent-lora"}},
					v1alpha1.SignalCondition{Type: "keyword", Name: "urgent"},
				),
			),
			wantError: "references unknown LoRA nonexistent-lora",
		},
	}
}

func reasoningCRDValidationErrorCases() []crdValidationErrorCase {
	return []crdValidationErrorCase{
		{
			name: "UnknownReasoningFamily",
			pool: testPoolWithModels(v1alpha1.ModelConfig{
				Name:      "test-model",
				Reasoning: &v1alpha1.ModelReasoning{Family: "unknown"},
			}),
			route:     testRouteWithKeywords(nil),
			wantError: "references unknown reasoning family: unknown",
		},
		{
			name: "MixedReasoningFamilyAndInlineFields",
			pool: testPoolWithModels(v1alpha1.ModelConfig{
				Name: "test-model",
				Reasoning: &v1alpha1.ModelReasoning{
					Family:    "qwen3",
					Type:      config.ReasoningFamilyTypeChatTemplateKwargs,
					Parameter: "enable_thinking",
				},
			}),
			route:     testRouteWithKeywords(nil),
			wantError: "reasoning family is mutually exclusive with inline reasoning fields",
		},
	}
}

func TestCRDConverterConvertsOpenEndedContextRule(t *testing.T) {
	pool := testPoolWithModels(v1alpha1.ModelConfig{Name: "test-model"})
	route := &v1alpha1.IntelligentRoute{
		Spec: v1alpha1.IntelligentRouteSpec{
			Signals: v1alpha1.Signals{
				ContextRules: []v1alpha1.ContextRule{
					{Name: "short_context", MinTokens: "0", MaxTokens: "8K"},
					{Name: "overflow_context", MinTokens: "8001"},
				},
			},
			Decisions: []v1alpha1.Decision{
				testDecision(
					[]v1alpha1.ModelRef{{Model: "test-model"}},
					v1alpha1.SignalCondition{Type: "context", Name: "overflow_context"},
				),
			},
		},
	}

	require.NoError(t, validateCRDs(pool, route, testValidationBaseConfig()))

	outputConfig, err := NewCRDConverter().Convert(pool, route, &config.CanonicalConfig{})
	require.NoError(t, err)
	require.Len(t, outputConfig.Recipes[0].Signals.Context, 2)

	overflow := outputConfig.Recipes[0].Signals.Context[1]
	assert.Equal(t, "overflow_context", overflow.Name)
	assert.Equal(t, config.TokenCount("8001"), overflow.MinTokens)
	assert.False(t, overflow.MaxTokens.IsSet())

	bounds, err := overflow.Bounds()
	require.NoError(t, err)
	assert.True(t, bounds.Unbounded)
	assert.True(t, bounds.Matches(1<<40))
}
