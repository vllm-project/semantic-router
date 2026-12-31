package extproc

import (
	"encoding/json"
	"strconv"
	"testing"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

func automaticBudgetResponseHeaders(status, contentType string) *ext_proc.ProcessingRequest_ResponseHeaders {
	return &ext_proc.ProcessingRequest_ResponseHeaders{ResponseHeaders: &ext_proc.HttpHeaders{
		Headers: &core.HeaderMap{Headers: []*core.HeaderValue{
			{Key: ":status", Value: status},
			{Key: "content-type", Value: contentType},
			{Key: headers.VSRTrace, Value: "effective_input_tokens=999"},
		}},
	}}
}

func TestAutomaticOutputTraceMatchesFinalSelectedDispatch(t *testing.T) {
	for _, window := range []int{32768, 65536} {
		for _, contentType := range []string{"application/json", "text/event-stream"} {
			t.Run(strconv.Itoa(window)+"/"+contentType, func(t *testing.T) {
				calls := 0
				router, ctx := automaticFixture(t, "hello", renderMock(t, &calls, 0, 0))
				model := ctx.VSRSelectedDecision.ModelRefs[0].Model
				if window == 65536 {
					params := router.Config.ModelConfig[model]
					params.ContextWindowSize = window
					params.MaxOutputTokens = window
					params.ExternalModelIDs = nil
					model = "wide"
					router.Config.ModelConfig[model] = params
					ctx.VSRSelectedDecision.ModelRefs = []config.ModelRef{{Model: model}}
				}
				ctx.SemanticRequest.Stream = contentType == "text/event-stream"
				require.NoError(t, router.prepareDecisionContextOverflow(ctx, "vllm-sr/auto"))
				_, err := router.decisionEligibleModelRefs(ctx.VSRSelectedDecision, ctx)
				require.NoError(t, err)
				candidateInput := ctx.AutomaticCandidateDemands[selection.CandidateIdentity(config.ModelRef{Model: model})].InputTokens
				dispatch, err := router.prepareProviderDispatch(ctx.SemanticRequest, model, ctx.VSRSelectedDecision.Name, false, ctx)
				require.NoError(t, err)
				// Late request changes require another render; headers must describe
				// that final wire request, not the selection-time candidate demand.
				ctx.SemanticRequest.Messages[0].Content[0].Text += " revised"
				ctx.SemanticRequest.Generation++
				requestResponse := &ext_proc.ProcessingResponse{Response: &ext_proc.ProcessingResponse_RequestBody{
					RequestBody: &ext_proc.BodyResponse{Response: &ext_proc.CommonResponse{}},
				}}
				requestResponse, err = router.finalizeProviderDispatchResponse(dispatch, requestResponse, ctx)
				require.NoError(t, err)
				var wire map[string]any
				require.NoError(t, json.Unmarshal(requestResponse.GetRequestBody().GetResponse().GetBodyMutation().GetBody(), &wire))
				wireLimit := wire["max_tokens"]
				if wireLimit == nil {
					wireLimit = wire["max_completion_tokens"]
				}
				input := candidateInput + len(" revised")
				require.EqualValues(t, window-input, wireLimit)
				require.Equal(t, dispatch.upstreamModel, wire["model"])

				ctx.Headers = map[string]string{headers.VSRDebug: "true"}
				response, err := router.handleResponseHeaders(automaticBudgetResponseHeaders("200", contentType), ctx)
				require.NoError(t, err)
				mutation := response.GetResponseHeaders().GetResponse().GetHeaderMutation()
				trace := traceOf(t, mutation.GetSetHeaders())
				require.Equal(t, strconv.Itoa(input), trace[headers.TraceEffectiveInputTokens])
				require.Equal(t, strconv.Itoa(window-input), trace[headers.TraceEffectiveMaxOutputTokens])
				require.Equal(t, model, headerValueForTest(mutation, headers.VSRSelectedModel))
				require.Equal(t, contentType == "text/event-stream", ctx.IsStreamingResponse)
				require.Contains(t, mutation.RemoveHeaders, headers.VSRTrace, "the provider's trace never reaches the client")
			})
		}
	}
}

func TestAutomaticOutputTraceAbsentWithoutResolvedDispatch(t *testing.T) {
	for _, name := range []string{"explicit", "unresolved", "missing-output", "zero-input", "negative-output", "cache", "skip", "looper", "no-request"} {
		t.Run(name, func(t *testing.T) {
			ctx := &RequestContext{Headers: map[string]string{headers.VSRDebug: "true"}, SemanticRequest: &llmprotocol.Request{Sampling: llmprotocol.Sampling{
				AutomaticOutput: true, AutomaticInputTokens: llmprotocol.Int64(12), MaxOutputTokens: llmprotocol.Int64(100),
			}}}
			switch name {
			case "explicit":
				ctx.SemanticRequest.Sampling.AutomaticOutput = false
			case "unresolved":
				ctx.SemanticRequest.Sampling.AutomaticInputTokens = nil
			case "missing-output":
				ctx.SemanticRequest.Sampling.MaxOutputTokens = nil
			case "zero-input":
				ctx.SemanticRequest.Sampling.AutomaticInputTokens = llmprotocol.Int64(0)
			case "negative-output":
				ctx.SemanticRequest.Sampling.MaxOutputTokens = llmprotocol.Int64(-1)
			case "cache":
				ctx.VSRCacheHit = true
			case "skip":
				ctx.SkipProcessing = true
			case "looper":
				ctx.LooperRequest = true
			case "no-request":
				ctx.SemanticRequest = nil
			}
			response, err := (&OpenAIRouter{}).handleResponseHeaders(automaticBudgetResponseHeaders("200", "application/json"), ctx)
			require.NoError(t, err)
			mutation := response.GetResponseHeaders().GetResponse().GetHeaderMutation()
			trace := traceOf(t, mutation.GetSetHeaders())
			for _, key := range []string{headers.TraceEffectiveInputTokens, headers.TraceEffectiveMaxOutputTokens} {
				require.NotContains(t, trace, key)
			}
			require.Contains(t, mutation.GetRemoveHeaders(), headers.VSRTrace)
		})
	}
}
