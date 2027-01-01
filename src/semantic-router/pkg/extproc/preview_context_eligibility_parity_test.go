package extproc

import (
	"context"
	"encoding/json"
	"strconv"
	"strings"
	"testing"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection/lookuptable"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
)

// In the default mode, preview answers what live routing does for the same
// request: its window filter on the input, then final admission. That moves to
// a candidate whose window holds the output limit beside the input, stays with
// the decision's choice when none does, and refuses the request when the input
// leaves no room for an answer.
func TestPreviewKeepsTheCandidatesLiveRoutingKeeps(t *testing.T) {
	for _, test := range []struct {
		name      string
		refs      []string
		text      string
		image     bool
		maxTokens int64
		want      string
	}{
		{"single candidate, small output limit", []string{"large"}, "What is 2 + 2?", false, 64, "large"},
		{"single candidate, output limit near the window", []string{"large"}, "What is 2 + 2?", false, 32_764, "large"},
		{"single candidate, no room for an answer", []string{"large"}, strings.Repeat("describe ", 39_000), false, 32_764, ""},
		{"two candidates, small output limit", []string{"small", "large"}, "Hi!", false, 64, "small"},
		{"two candidates, output limit near the smaller window", []string{"small", "large"}, "Hi!", false, 2_044, "large"},
		{"two candidates, output limit beyond both windows", []string{"small", "large"}, "Hi!", false, 40_000, "small"},
		{"two candidates, the first without a declared window", []string{"undeclared", "large"}, "Hi!", false, 64, "undeclared"},
		// Media leaves no count, so the input estimate decides the filter, and
		// final admission leaves a window only when the output limit fills it.
		{"uncounted media, the estimate decides", []string{"medium", "huge"}, strings.Repeat("describe ", 3_400), true, 2_000, "medium"},
		{"uncounted media, output limit fills the smaller window", []string{"medium", "huge"}, "Describe it.", true, 16_384, "huge"},
		{"input beyond every window", []string{"small"}, strings.Repeat("describe ", 5_000), false, 64, ""},
	} {
		t.Run(test.name, func(t *testing.T) {
			router := routingTestRouter("small")
			small := router.Config.ModelConfig["small"]
			small.ContextWindowSize = 2_048
			undeclared, large, medium, huge := small, small, small, small
			undeclared.ContextWindowSize, large.ContextWindowSize, medium.ContextWindowSize, huge.ContextWindowSize = 0, 32_768, 16_384, 65_536
			router.Config.ModelConfig["small"], router.Config.ModelConfig["large"] = small, large
			router.Config.ModelConfig["medium"], router.Config.ModelConfig["huge"] = medium, huge
			router.Config.ModelConfig["undeclared"] = undeclared
			router.ModelSelector = selection.NewRegistry()
			router.ModelSelector.Register(selection.MethodStatic, selection.NewStaticSelector(nil))
			refs := make([]config.ModelRef, 0, len(test.refs))
			for _, model := range test.refs {
				refs = append(refs, config.ModelRef{Model: model})
			}
			router.Config.Decisions = []config.Decision{{
				Name: "default", ModelRefs: refs,
				Algorithm: &config.AlgorithmConfig{Type: config.DecisionAlgorithmStatic},
			}}
			classifier, err := classification.NewClassifier(router.Config)
			require.NoError(t, err)
			t.Cleanup(func() { _ = classifier.Close() })
			router.Classifier = classifier

			request := testNeutralRequest("vllm-sr/auto", test.text)
			if test.image {
				request.Messages[0].Content = append(request.Messages[0].Content,
					llmprotocol.Content{Kind: llmprotocol.ContentImage, URL: "https://example.invalid/image"})
			}
			request.Sampling.MaxOutputTokens = llmprotocol.Int64(test.maxTokens)
			ctx := routingTestContext(llmprotocol.OpenAIChatV1, request)
			encoded, err := protocolcodec.NewBuiltinEngine().EncodeRequest(llmprotocol.OpenAIChatV1, *request, llmprotocol.Envelope{})
			require.NoError(t, err)
			stream := NewMockStream(nil)
			require.NoError(t, router.processRequestBody(stream, &ext_proc.ProcessingRequest_RequestBody{
				RequestBody: &ext_proc.HttpBody{Body: encoded.Body, EndOfStream: true},
			}, ctx))
			require.Len(t, stream.Responses, 1)
			immediate := stream.Responses[0].GetImmediateResponse()

			service := services.NewClassificationService(classifier, router.Config)
			service.SetEvalModelSelector(router)
			content, err := json.Marshal(test.text)
			if test.image {
				content, err = json.Marshal([]map[string]any{
					{"type": "text", "text": test.text},
					{"type": "image_url", "image_url": map[string]any{"url": "https://example.invalid/image"}},
				})
			}
			require.NoError(t, err)
			preview, err := service.ClassifyIntentForEval(context.Background(), services.IntentRequest{
				Model:     "vllm-sr/auto",
				Messages:  []services.IntentMessage{{Role: "user", Content: content}},
				MaxTokens: json.RawMessage(strconv.FormatInt(test.maxTokens, 10)),
			})
			require.NoError(t, err)

			if test.want == "" {
				require.NotNil(t, immediate, "live routing must refuse the request")
				require.Contains(t, string(immediate.Body), "context_length_exceeded")
				require.Equal(t, services.EvalSelectionUnavailable, preview.SelectionStatus)
				return
			}
			require.Nil(t, immediate, "live routing must serve the request")
			require.Equal(t, test.want, ctx.VSRSelectedModel, "live routing's model")
			require.Equal(t, services.EvalSelectionSelected, preview.SelectionStatus, preview.SelectionReason)
			require.Equal(t, test.want, preview.SelectedModel)
		})
	}
}

// Preview counts a request beyond the window as live routing does, but records
// no window check of its own.
func TestPreviewRecordsNoContextWindowChecks(t *testing.T) {
	router := routingTestRouter("small")
	small := router.Config.ModelConfig["small"]
	small.ContextWindowSize = 2_048
	router.Config.ModelConfig["small"] = small
	router.Config.Decisions = []config.Decision{{
		Name: "default", ModelRefs: []config.ModelRef{{Model: "small"}},
	}}
	classifier, err := classification.NewClassifier(router.Config)
	require.NoError(t, err)
	t.Cleanup(func() { _ = classifier.Close() })
	service := services.NewClassificationService(classifier, router.Config)
	service.SetEvalModelSelector(router)
	content, err := json.Marshal(strings.Repeat("describe ", 5_000))
	require.NoError(t, err)

	before := contextWindowChecksRecorded(t)
	preview, err := service.ClassifyIntentForEval(context.Background(), services.IntentRequest{
		Model:    "vllm-sr/auto",
		Messages: []services.IntentMessage{{Role: "user", Content: content}},
	})
	require.NoError(t, err)
	require.Equal(t, services.EvalSelectionUnavailable, preview.SelectionStatus)
	require.Equal(t, before, contextWindowChecksRecorded(t))
}

func contextWindowChecksRecorded(t *testing.T) float64 {
	t.Helper()
	families, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	total := 0.0
	for _, family := range families {
		if family.GetName() != "llm_context_window_checks_total" {
			continue
		}
		for _, metric := range family.GetMetric() {
			total += metric.GetCounter().GetValue()
		}
	}
	return total
}

// The window filter needs no Router Learning snapshot, so a snapshot that
// cannot be taken does not turn a decision Preview answers before selection
// into an unavailable one.
func TestPreviewWindowFilterNeedsNoLearningSnapshot(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	router.Config.RouterLearning.Enabled = true
	router.LookupTable = struct{ lookuptable.LookupTable }{}
	decision := &config.Decision{
		Name:      "fusion-route",
		ModelRefs: []config.ModelRef{{Model: "model-a"}, {Model: "model-b"}},
		Algorithm: &config.AlgorithmConfig{Type: "fusion"},
	}
	request := testNeutralRequest("vllm-sr/auto", "Hi!")
	estimate := llmprotocol.EstimateInput(request)

	result := router.SelectModelForEval(services.EvalModelSelectionInput{
		Decision: decision, SemanticRequest: request,
		ContextTokenCount: estimate.Tokens, ContextReserveTokens: estimate.ReserveTokens,
	})
	require.Equal(t, services.EvalSelectionExecutionRequired, result.Status, result.Reason)
}

// A decision without modelRefs has no window to refuse: Preview answers it as
// it did before final admission, not as a refused request.
func TestPreviewDecisionWithoutModelRefsIsNoAdmissionRefusal(t *testing.T) {
	for _, test := range []struct {
		name      string
		algorithm string
		status    string
		reason    string
	}{
		{"no algorithm", "", services.EvalSelectionUnavailable, "decision has no selectable model"},
		{"fusion", config.DecisionAlgorithmFusion, services.EvalSelectionExecutionRequired, "final model is produced only when the multi-model algorithm executes"},
	} {
		t.Run(test.name, func(t *testing.T) {
			router := &OpenAIRouter{Config: &config.RouterConfig{}}
			decision := &config.Decision{Name: "no-models"}
			if test.algorithm != "" {
				decision.Algorithm = &config.AlgorithmConfig{Type: test.algorithm}
			}
			request := testNeutralRequest("vllm-sr/auto", "Hi!")
			estimate := llmprotocol.EstimateInput(request)

			result := router.SelectModelForEval(services.EvalModelSelectionInput{
				Decision: decision, SemanticRequest: request,
				ContextTokenCount: estimate.Tokens, ContextReserveTokens: estimate.ReserveTokens,
			})
			require.Equal(t, test.status, result.Status, result.Reason)
			require.Equal(t, test.reason, result.Reason)
		})
	}
}
