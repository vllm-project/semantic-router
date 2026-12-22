package looper

import (
	"testing"

	"github.com/openai/openai-go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestNonUserVisibleStagesNeverStream(t *testing.T) {
	req := &Request{
		IsStreaming: true,
		ModelRefs: []config.ModelRef{
			{Model: "gpt-4o"},
		},
	}

	nonUserVisibleRoles := []StageRole{
		StageRoleCandidate,
		StageRoleVerifier,
		StageRolePlanning,
		StageRoleAnalysis,
		StageRoleExecution,
	}

	for _, role := range nonUserVisibleRoles {
		t.Run(string(role), func(t *testing.T) {
			ownership := ClassifyStage(req, "test-stage", role, "gpt-4o")
			assert.False(t, ownership.IsFinalUserVisible, "role %s must not be user-visible", role)
			assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility)
			assert.Equal(t, BufferingReasonNonUserVisibleStage, ownership.BufferingReason)
		})
	}
}

func TestFusionFinalStageOwnership(t *testing.T) {
	t.Run("eligible native streaming for judge synthesis", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmFusion,
				Fusion: &config.FusionAlgorithmConfig{
					Model:          "judge-model",
					AnalysisModels: []string{"worker-1", "worker-2"},
				},
			},
			ModelRefs: []config.ModelRef{
				{Model: "worker-1"},
				{Model: "worker-2"},
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, config.DecisionAlgorithmFusion, ownership.AlgorithmType)
		assert.Equal(t, "synthesis", ownership.StageName)
		assert.Equal(t, StageRoleSynthesis, ownership.StageRole)
		assert.Equal(t, "judge-model", ownership.TargetModel)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
		assert.Equal(t, BufferingReasonNone, ownership.BufferingReason)
	})

	t.Run("eligible when ModelRefs is empty but AnalysisModels and Model are configured", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmFusion,
				Fusion: &config.FusionAlgorithmConfig{
					Model:          "judge-model",
					AnalysisModels: []string{"worker-1", "worker-2"},
				},
			},
			ModelRefs: nil,
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, config.DecisionAlgorithmFusion, ownership.AlgorithmType)
		assert.Equal(t, "synthesis", ownership.StageName)
		assert.Equal(t, "judge-model", ownership.TargetModel)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
		assert.Equal(t, BufferingReasonNone, ownership.BufferingReason)
	})

	t.Run("fallback to AnalysisModels[0] when Model is unset and ModelRefs is empty", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmFusion,
				Fusion: &config.FusionAlgorithmConfig{
					AnalysisModels: []string{"default-judge-worker", "worker-2"},
				},
			},
			ModelRefs: nil,
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, "default-judge-worker", ownership.TargetModel)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
	})

	t.Run("fallback to AnalysisModels[0] matching provider-observed model when analysis_models and model_refs have different order", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmFusion,
				Fusion: &config.FusionAlgorithmConfig{
					AnalysisModels: []string{"worker-b", "worker-a"},
				},
			},
			ModelRefs: []config.ModelRef{
				{Model: "worker-a"},
				{Model: "worker-b", LoRAName: "worker-b-lora"},
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, config.DecisionAlgorithmFusion, ownership.AlgorithmType)
		assert.Equal(t, "synthesis", ownership.StageName)
		assert.Equal(t, "worker-b", ownership.TargetModel)
		assert.Equal(t, StageRoleSynthesis, ownership.StageRole)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
		assert.Equal(t, BufferingReasonNone, ownership.BufferingReason)
	})

	t.Run("provider-observed model ignores ModelRef LoRA adapter when analysis_models is explicitly configured", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmFusion,
				Fusion: &config.FusionAlgorithmConfig{
					AnalysisModels: []string{"worker-b"},
				},
			},
			ModelRefs: []config.ModelRef{
				{Model: "worker-b", LoRAName: "adapter-b"},
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, config.DecisionAlgorithmFusion, ownership.AlgorithmType)
		assert.Equal(t, "synthesis", ownership.StageName)
		assert.Equal(t, "worker-b", ownership.TargetModel)
		assert.Equal(t, StageRoleSynthesis, ownership.StageRole)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
		assert.Equal(t, BufferingReasonNone, ownership.BufferingReason)
	})

	t.Run("fallback to buffering when non-streaming", func(t *testing.T) {
		req := &Request{
			IsStreaming: false,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmFusion,
				Fusion: &config.FusionAlgorithmConfig{
					Model: "judge-model",
				},
			},
			ModelRefs: []config.ModelRef{{Model: "worker-1"}},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility)
		assert.Equal(t, BufferingReasonNonStreamingRequest, ownership.BufferingReason)
	})

	t.Run("fallback to buffering when output contract requires JSON action transformation", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmFusion,
				Fusion: &config.FusionAlgorithmConfig{
					Model: "judge-model",
				},
			},
			ModelRefs: []config.ModelRef{{Model: "worker-1"}},
			OutputContractSpec: &config.OutputContractSpec{
				Type: config.OutputContractTypeStructuredJSON,
				JSONSchema: &config.OutputContractJSONSchemaSpec{
					SchemaRef: config.OutputContractJSONTerminalActionV1,
				},
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility)
		assert.Equal(t, BufferingReasonOutputContractTransformation, ownership.BufferingReason)
	})

	t.Run("intermediate fusion stages are isolated", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmFusion,
			},
		}

		panelOwnership := ClassifyStage(req, "panel", StageRoleAnalysis, "worker-1")
		assert.False(t, panelOwnership.IsFinalUserVisible)
		assert.Equal(t, StreamingIneligibleBufferingRequired, panelOwnership.Eligibility)
		assert.Equal(t, BufferingReasonNonUserVisibleStage, panelOwnership.BufferingReason)

		groundingOwnership := ClassifyStage(req, "grounding", StageRoleVerifier, "verifier-model")
		assert.False(t, groundingOwnership.IsFinalUserVisible)
		assert.Equal(t, StreamingIneligibleBufferingRequired, groundingOwnership.Eligibility)
		assert.Equal(t, BufferingReasonNonUserVisibleStage, groundingOwnership.BufferingReason)
	})
}

func TestReMoMFinalStageOwnership(t *testing.T) {
	t.Run("eligible native streaming for synthesis round", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmReMoM,
				ReMoM: &config.ReMoMAlgorithmConfig{
					BreadthSchedule:   []int{2},
					ModelDistribution: remomDistributionWeighted,
					ShuffleSeed:       42,
				},
			},
			ModelRefs: []config.ModelRef{
				{Model: "model-a", Weight: 1.0},
				{Model: "model-b", Weight: 0.0},
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, config.DecisionAlgorithmReMoM, ownership.AlgorithmType)
		assert.Equal(t, "synthesis", ownership.StageName)
		assert.Equal(t, StageRoleSynthesis, ownership.StageRole)
		assert.Equal(t, "model-a", ownership.TargetModel)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
		assert.Equal(t, BufferingReasonNone, ownership.BufferingReason)
	})

	t.Run("respects explicit synthesis_model override", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmReMoM,
				ReMoM: &config.ReMoMAlgorithmConfig{
					BreadthSchedule: []int{2},
					SynthesisModel:  "special-synthesis-model",
				},
			},
			ModelRefs: []config.ModelRef{
				{Model: "model-a", Weight: 1.0},
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, "special-synthesis-model", ownership.TargetModel)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
	})

	t.Run("explicit synthesis model preserves adapter when ModelRef has LoRAName", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmReMoM,
				ReMoM: &config.ReMoMAlgorithmConfig{
					BreadthSchedule: []int{2},
					SynthesisModel:  "base-llama-model",
				},
			},
			ModelRefs: []config.ModelRef{
				{
					Model:    "base-llama-model",
					LoRAName: "lora-adapter",
					Weight:   1.0,
				},
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, "synthesis", ownership.StageName)
		assert.Equal(t, "lora-adapter", ownership.TargetModel)
		assert.Equal(t, StageRoleSynthesis, ownership.StageRole)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
		assert.Equal(t, BufferingReasonNone, ownership.BufferingReason)
	})

	t.Run("eligible when ModelRefs is empty but SynthesisModel is configured", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmReMoM,
				ReMoM: &config.ReMoMAlgorithmConfig{
					SynthesisModel: "algorithm-owned-synthesis-model",
				},
			},
			ModelRefs: nil,
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, "algorithm-owned-synthesis-model", ownership.TargetModel)
		assert.Equal(t, StageRoleSynthesis, ownership.StageRole)
		assert.True(t, ownership.StageRole.IsUserVisible())
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
	})

	t.Run("fallback to buffering when output contract requires single choice", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmReMoM,
				ReMoM: &config.ReMoMAlgorithmConfig{
					BreadthSchedule: []int{2},
				},
			},
			ModelRefs: []config.ModelRef{{Model: "model-a"}},
			OutputContractSpec: &config.OutputContractSpec{
				Type: config.OutputContractTypeChoice,
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility)
		assert.Equal(t, BufferingReasonOutputContractTransformation, ownership.BufferingReason)
	})
}

func TestWorkflowsFinalStageOwnership(t *testing.T) {
	t.Run("eligible native streaming for workflow synthesis", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmWorkflows,
				Workflows: &config.WorkflowsAlgorithmConfig{
					Planner: config.WorkflowPlannerConfig{
						Model: "planner-model",
					},
					Final: config.WorkflowFinalConfig{
						Model: "final-synthesizer",
					},
				},
			},
			ModelRefs: []config.ModelRef{
				{Model: "worker-1"},
				{Model: "worker-2"},
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, config.DecisionAlgorithmWorkflows, ownership.AlgorithmType)
		assert.Equal(t, "synthesis", ownership.StageName)
		assert.Equal(t, StageRoleSynthesis, ownership.StageRole)
		assert.Equal(t, "final-synthesizer", ownership.TargetModel)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
		assert.Equal(t, BufferingReasonNone, ownership.BufferingReason)
	})

	t.Run("eligible when ModelRefs is empty but Final.Model is configured", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmWorkflows,
				Workflows: &config.WorkflowsAlgorithmConfig{
					Final: config.WorkflowFinalConfig{
						Model: "workflow-final-synth",
					},
				},
			},
			ModelRefs: nil,
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, "workflow-final-synth", ownership.TargetModel)
		assert.Equal(t, StageRoleSynthesis, ownership.StageRole)
		assert.True(t, ownership.StageRole.IsUserVisible())
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
	})

	t.Run("static workflow without explicit final.model resolves to worker from static roles", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmWorkflows,
				Workflows: &config.WorkflowsAlgorithmConfig{
					Roles: []config.WorkflowRoleConfig{
						{
							Name:   "worker",
							Models: []string{"worker-b"},
						},
					},
				},
			},
			ModelRefs: []config.ModelRef{
				{Model: "worker-a"},
				{Model: "worker-b"},
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, config.DecisionAlgorithmWorkflows, ownership.AlgorithmType)
		assert.Equal(t, "synthesis", ownership.StageName)
		assert.Equal(t, "worker-b", ownership.TargetModel)
		assert.Equal(t, StageRoleSynthesis, ownership.StageRole)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
		assert.Equal(t, BufferingReasonNone, ownership.BufferingReason)
	})

	t.Run("static workflow without explicit final.model selects planner when configured", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmWorkflows,
				Workflows: &config.WorkflowsAlgorithmConfig{
					Mode: config.WorkflowModeStatic,
					Planner: config.WorkflowPlannerConfig{
						Model: "planner-a",
					},
					Roles: []config.WorkflowRoleConfig{
						{
							Name:   "worker",
							Models: []string{"worker-b"},
						},
					},
				},
			},
			ModelRefs: []config.ModelRef{
				{Model: "worker-a"},
				{Model: "worker-b"},
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, config.DecisionAlgorithmWorkflows, ownership.AlgorithmType)
		assert.Equal(t, "synthesis", ownership.StageName)
		assert.Equal(t, "planner-a", ownership.TargetModel)
		assert.Equal(t, StageRoleSynthesis, ownership.StageRole)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
		assert.Equal(t, BufferingReasonNone, ownership.BufferingReason)
	})

	t.Run("dynamic workflow without explicit final.model buffers because final producer is pending", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmWorkflows,
				Workflows: &config.WorkflowsAlgorithmConfig{
					Mode: config.WorkflowModeDynamic,
					Planner: config.WorkflowPlannerConfig{
						Model: "planner-a",
					},
				},
			},
			ModelRefs: []config.ModelRef{
				{Model: "worker-a"},
				{Model: "worker-b"},
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, config.DecisionAlgorithmWorkflows, ownership.AlgorithmType)
		assert.Equal(t, "synthesis", ownership.StageName)
		assert.Empty(t, ownership.TargetModel)
		assert.Equal(t, StageRoleSynthesis, ownership.StageRole)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility)
		assert.Equal(t, BufferingReasonSelectionPending, ownership.BufferingReason)
	})

	t.Run("dynamic workflow resolves to final producer once actual plan is known", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmWorkflows,
				Workflows: &config.WorkflowsAlgorithmConfig{
					Mode: config.WorkflowModeDynamic,
					Planner: config.WorkflowPlannerConfig{
						Model: "planner-a",
					},
				},
			},
			ModelRefs: []config.ModelRef{
				{Model: "worker-a"},
				{Model: "worker-b"},
			},
		}

		plan := &workflowPlan{
			Final: &workflowFinalStep{
				Model: "worker-b",
			},
		}

		ownership := resolveWorkflowPlanFinalStage(req, resolveWorkflowsExecutionConfig(req), plan, nil)
		assert.Equal(t, config.DecisionAlgorithmWorkflows, ownership.AlgorithmType)
		assert.Equal(t, "synthesis", ownership.StageName)
		assert.Equal(t, "worker-b", ownership.TargetModel)
		assert.Equal(t, StageRoleSynthesis, ownership.StageRole)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
		assert.Equal(t, BufferingReasonNone, ownership.BufferingReason)
	})

	t.Run("dynamic workflow with an output contract buffers before the producer is known", func(t *testing.T) {
		req := &Request{
			IsStreaming:        true,
			OutputContractSpec: &config.OutputContractSpec{Type: config.OutputContractTypeChoice},
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmWorkflows,
				Workflows: &config.WorkflowsAlgorithmConfig{
					Mode:    config.WorkflowModeDynamic,
					Planner: config.WorkflowPlannerConfig{Model: "planner-a"},
				},
			},
			ModelRefs: []config.ModelRef{{Model: "worker-a"}, {Model: "worker-b"}},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility)
		assert.Equal(t, BufferingReasonOutputContractTransformation, ownership.BufferingReason)
	})

	t.Run("dynamic workflow for a non-streaming request reports the request", func(t *testing.T) {
		req := &Request{
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmWorkflows,
				Workflows: &config.WorkflowsAlgorithmConfig{
					Mode:    config.WorkflowModeDynamic,
					Planner: config.WorkflowPlannerConfig{Model: "planner-a"},
				},
			},
			ModelRefs: []config.ModelRef{{Model: "worker-a"}, {Model: "worker-b"}},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility)
		assert.Equal(t, BufferingReasonNonStreamingRequest, ownership.BufferingReason)
	})

	t.Run("workflow request with tools buffers for pause and resume state", func(t *testing.T) {
		req := workflowToolLooperRequest(workflowToolTestRequest())
		req.IsStreaming = true

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, "verifier-model", ownership.TargetModel)
		assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility)
		assert.Equal(t, BufferingReasonStatefulToolUse, ownership.BufferingReason)
	})

	t.Run("workflow tool resume turn buffers even when the tools were narrowed away", func(t *testing.T) {
		assistant := map[string]interface{}{
			"role": "assistant",
			"tool_calls": []interface{}{map[string]interface{}{
				"id":       "flowtool_state1__call_1",
				"type":     "function",
				"function": map[string]interface{}{"name": "lookup", "arguments": `{"query":"x"}`},
			}},
		}
		original := workflowToolResumeRequest(t, assistant, "flowtool_state1__call_1")
		original.Tools = nil
		original.ToolChoice = openai.ChatCompletionToolChoiceOptionUnionParam{}
		req := workflowToolLooperRequest(original)
		req.IsStreaming = true

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility)
		assert.Equal(t, BufferingReasonStatefulToolUse, ownership.BufferingReason)
	})

	t.Run("workflow with on_error skip buffers to keep the worker fallback", func(t *testing.T) {
		for _, mode := range []string{config.WorkflowModeStatic, config.WorkflowModeDynamic} {
			req := &Request{
				IsStreaming:     true,
				OriginalRequest: workflowTestRequest(),
				Algorithm: &config.AlgorithmConfig{
					Type:    config.DecisionAlgorithmWorkflows,
					OnError: config.WorkflowOnErrorSkip,
					Workflows: &config.WorkflowsAlgorithmConfig{
						Mode:    mode,
						Planner: config.WorkflowPlannerConfig{Model: "planner-a"},
						Final:   config.WorkflowFinalConfig{Model: "worker-b"},
					},
				},
				ModelRefs: []config.ModelRef{{Model: "worker-a"}, {Model: "worker-b"}},
			}

			ownership := ResolveFinalStageOwnership(req)
			assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility, mode)
			assert.Equal(t, BufferingReasonFinalFallbackPolicy, ownership.BufferingReason, mode)
		}
	})

	t.Run("workflow with an algorithm budget buffers to keep the budget on every call", func(t *testing.T) {
		for name, workflows := range map[string]*config.WorkflowsAlgorithmConfig{
			"explicit final model": {Final: config.WorkflowFinalConfig{Model: "worker-b"}},
			"dynamic plan names the final producer": {
				Mode:    config.WorkflowModeDynamic,
				Planner: config.WorkflowPlannerConfig{Model: "planner-a"},
			},
		} {
			req := &Request{
				IsStreaming:     true,
				OriginalRequest: workflowTestRequest(),
				Algorithm: &config.AlgorithmConfig{
					Type:      config.DecisionAlgorithmWorkflows,
					Budget:    &config.AlgorithmBudget{MaxCalls: 4},
					Workflows: workflows,
				},
				ModelRefs: []config.ModelRef{{Model: "worker-a"}, {Model: "worker-b"}},
			}

			ownership := ResolveFinalStageOwnership(req)
			assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility, name)
			assert.Equal(t, BufferingReasonCallBudget, ownership.BufferingReason, name)
		}
	})

	t.Run("intermediate planning and execution stages are isolated", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: config.DecisionAlgorithmWorkflows,
			},
		}

		plannerOwnership := ClassifyStage(req, "planning", StageRolePlanning, "planner-model")
		assert.False(t, plannerOwnership.IsFinalUserVisible)
		assert.Equal(t, StreamingIneligibleBufferingRequired, plannerOwnership.Eligibility)
		assert.Equal(t, BufferingReasonNonUserVisibleStage, plannerOwnership.BufferingReason)

		workerOwnership := ClassifyStage(req, "step_1", StageRoleExecution, "worker-1")
		assert.False(t, workerOwnership.IsFinalUserVisible)
		assert.Equal(t, StreamingIneligibleBufferingRequired, workerOwnership.Eligibility)
		assert.Equal(t, BufferingReasonNonUserVisibleStage, workerOwnership.BufferingReason)
	})
}

func TestConfidenceSelectionPendingBuffering(t *testing.T) {
	req := &Request{
		IsStreaming: true,
		Algorithm: &config.AlgorithmConfig{
			Type:     config.DecisionAlgorithmEscalate,
			Escalate: &config.EscalateAlgorithmConfig{},
		},
		ModelRefs: []config.ModelRef{
			{Model: "small-model"},
			{Model: "large-model"},
		},
	}

	ownership := ResolveFinalStageOwnership(req)
	assert.Equal(t, config.DecisionAlgorithmEscalate, ownership.AlgorithmType)
	assert.Equal(t, StageRoleDirect, ownership.StageRole)
	assert.True(t, ownership.StageRole.IsUserVisible())
	assert.True(t, ownership.IsFinalUserVisible)
	assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility)
	assert.Equal(t, BufferingReasonSelectionPending, ownership.BufferingReason)
}

func TestRatingsMultiChoiceBuffering(t *testing.T) {
	req := &Request{
		IsStreaming: true,
		Algorithm: &config.AlgorithmConfig{
			Type: config.DecisionAlgorithmRatings,
		},
		ModelRefs: []config.ModelRef{
			{Model: "model-a"},
			{Model: "model-b"},
		},
	}

	ownership := ResolveFinalStageOwnership(req)
	assert.Equal(t, config.DecisionAlgorithmRatings, ownership.AlgorithmType)
	assert.Equal(t, StageRoleSynthesis, ownership.StageRole)
	assert.True(t, ownership.StageRole.IsUserVisible())
	assert.True(t, ownership.IsFinalUserVisible)
	assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility)
	assert.Equal(t, BufferingReasonMultiChoiceOutput, ownership.BufferingReason)
}

func TestBaseLooperStageOwnership(t *testing.T) {
	t.Run("single model is direct user-visible and stream eligible", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: AlgorithmTypeBase,
			},
			ModelRefs: []config.ModelRef{
				{Model: "single-model"},
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, AlgorithmTypeBase, ownership.AlgorithmType)
		assert.Equal(t, "direct", ownership.StageName)
		assert.Equal(t, StageRoleDirect, ownership.StageRole)
		assert.Equal(t, "single-model", ownership.TargetModel)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingEligible, ownership.Eligibility)
		assert.Equal(t, BufferingReasonNone, ownership.BufferingReason)
	})

	t.Run("multiple models sequential aggregation requires buffering", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: AlgorithmTypeBase,
			},
			ModelRefs: []config.ModelRef{
				{Model: "model-1"},
				{Model: "model-2"},
			},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.True(t, ownership.IsFinalUserVisible)
		assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility)
		assert.Equal(t, BufferingReasonMultiModelAggregation, ownership.BufferingReason)
	})
}

func TestUnsupportedAndEmptyCases(t *testing.T) {
	t.Run("nil request or empty models", func(t *testing.T) {
		nilOwnership := ResolveFinalStageOwnership(nil)
		assert.Equal(t, StreamingIneligibleBufferingRequired, nilOwnership.Eligibility)
		assert.Equal(t, BufferingReasonNoModels, nilOwnership.BufferingReason)

		emptyOwnership := ResolveFinalStageOwnership(&Request{ModelRefs: nil})
		assert.Equal(t, StreamingIneligibleBufferingRequired, emptyOwnership.Eligibility)
		assert.Equal(t, BufferingReasonNoModels, emptyOwnership.BufferingReason)
	})

	t.Run("unsupported algorithm type", func(t *testing.T) {
		req := &Request{
			IsStreaming: true,
			Algorithm: &config.AlgorithmConfig{
				Type: "non_existent_algorithm",
			},
			ModelRefs: []config.ModelRef{{Model: "model-1"}},
		}

		ownership := ResolveFinalStageOwnership(req)
		assert.Equal(t, StreamingIneligibleBufferingRequired, ownership.Eligibility)
		assert.Equal(t, BufferingReasonUnsupportedAlgorithm, ownership.BufferingReason)
	})
}

func TestRequiresOutputContractTransformation(t *testing.T) {
	require.False(t, RequiresOutputContractTransformation(nil))
	require.False(t, RequiresOutputContractTransformation(&config.OutputContractSpec{}))

	// Structured JSON with terminal action
	require.True(t, RequiresOutputContractTransformation(&config.OutputContractSpec{
		Type: config.OutputContractTypeStructuredJSON,
		JSONSchema: &config.OutputContractJSONSchemaSpec{
			SchemaRef: config.OutputContractJSONTerminalActionV1,
		},
	}))

	// Single choice
	require.True(t, RequiresOutputContractTransformation(&config.OutputContractSpec{
		Type: config.OutputContractTypeChoice,
	}))

	// Reference select
	require.True(t, RequiresOutputContractTransformation(&config.OutputContractSpec{
		Type: config.OutputContractTypeReferenceSelect,
	}))

	// General Structured JSON
	require.True(t, RequiresOutputContractTransformation(&config.OutputContractSpec{
		Type: config.OutputContractTypeStructuredJSON,
	}))

	// Render spec
	require.True(t, RequiresOutputContractTransformation(&config.OutputContractSpec{
		Render: &config.OutputContractRenderSpec{Mode: "template"},
	}))

	// Normalize spec
	require.True(t, RequiresOutputContractTransformation(&config.OutputContractSpec{
		Normalize: &config.OutputContractNormalizeSpec{},
	}))

	// Postprocess chain
	require.True(t, RequiresOutputContractTransformation(&config.OutputContractSpec{
		Postprocess: []config.OutputContractPostprocess{{Type: "dereference"}},
	}))
}
