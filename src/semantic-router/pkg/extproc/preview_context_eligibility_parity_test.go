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
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
)

// In the default mode, preview keeps the candidates live routing keeps for
// the same request: an output limit that puts only the estimate above a
// window neither empties the decision nor changes its primary.
func TestPreviewKeepsTheCandidatesLiveRoutingKeeps(t *testing.T) {
	for _, test := range []struct {
		name      string
		refs      []string
		text      string
		maxTokens int64
		want      string
	}{
		{"single candidate, small output limit", []string{"large"}, "What is 2 + 2?", 64, "large"},
		{"single candidate, output limit near the window", []string{"large"}, "What is 2 + 2?", 32_764, "large"},
		{"two candidates, small output limit", []string{"small", "large"}, "Hi!", 64, "small"},
		{"two candidates, output limit near the smaller window", []string{"small", "large"}, "Hi!", 2_044, "small"},
		{"input beyond every window", []string{"small"}, strings.Repeat("describe ", 5_000), 64, ""},
	} {
		t.Run(test.name, func(t *testing.T) {
			router := routingTestRouter("small")
			small := router.Config.ModelConfig["small"]
			small.ContextWindowSize = 2_048
			large := small
			large.ContextWindowSize = 32_768
			router.Config.ModelConfig["small"], router.Config.ModelConfig["large"] = small, large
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
			require.NoError(t, err)
			preview, err := service.ClassifyIntentForEval(context.Background(), services.IntentRequest{
				Model:     "vllm-sr/auto",
				Messages:  []services.IntentMessage{{Role: "user", Content: content}},
				MaxTokens: json.RawMessage(strconv.FormatInt(test.maxTokens, 10)),
			})
			require.NoError(t, err)

			if test.want == "" {
				require.NotNil(t, immediate, "a request beyond every window must be refused")
				require.Contains(t, string(immediate.Body), "context_length_exceeded")
				require.Equal(t, services.EvalSelectionUnavailable, preview.SelectionStatus)
				return
			}
			require.Nil(t, immediate, "live routing must serve the request")
			require.Equal(t, test.want, ctx.VSRSelectedModel)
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
