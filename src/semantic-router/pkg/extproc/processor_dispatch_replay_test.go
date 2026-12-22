package extproc

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"sync/atomic"
	"testing"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/utils/entropy"
)

// Exercise the routing callers, not just the snapshot builder: Replay must
// persist the final demand after dispatch has materialized automatic output.
func TestProviderDispatchReplayPersistsFinalDemand(t *testing.T) {
	for _, tc := range []struct {
		name      string
		specified bool
		explicit  bool
		stream    bool
		adapted   bool
	}{
		{name: "entrypoint_auto"},
		{name: "entrypoint_auto_stream", stream: true},
		{name: "entrypoint_explicit_provider_adapter", explicit: true, adapted: true},
		{name: "specified_explicit", specified: true, explicit: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			r, ctx, model := dispatchReplayFixture(t, tc.explicit, renderMock(t, &calls, 0, 0))
			ctx.SemanticRequest.Stream = tc.stream
			ctx.ExpectStreamingResponse = tc.stream
			reasoning := entropy.ReasoningDecision{}
			if tc.adapted {
				enabled := true
				params := r.Config.ModelConfig[model]
				params.ReasoningFamily = "prepared-dispatch-test"
				r.Config.ModelConfig[model] = params
				r.Config.ReasoningFamilies = map[string]config.ReasoningFamilyConfig{
					"prepared-dispatch-test": {
						Type: config.ReasoningFamilyTypeChatTemplateKwargs, Parameter: "enable_thinking",
					},
				}
				ctx.VSRSelectedDecision.ModelRefs[0].UseReasoning = &enabled
				reasoning.UseReasoning = true
			}
			var response *ext_proc.ProcessingResponse
			var err error
			if tc.specified {
				response, err = r.handleSpecifiedModelRouting(ctx.SemanticRequest, model, "", ctx)
			} else {
				response, err = r.handleEntrypointModelRouting(ctx.SemanticRequest, "vllm-sr/auto", ctx.VSRSelectedDecision.Name, reasoning, model, ctx)
			}
			require.NoError(t, err)
			body := response.GetRequestBody().GetResponse().GetBodyMutation().GetBody()
			var wire map[string]any
			require.NoError(t, json.Unmarshal(body, &wire))
			if tc.stream {
				require.Equal(t, true, wire["stream"])
			}
			if tc.adapted {
				kwargs, ok := wire["chat_template_kwargs"].(map[string]any)
				require.True(t, ok, "provider adapter mutation is absent")
				require.Equal(t, true, kwargs["enable_thinking"])
			}
			budget := int64(8192)
			if tc.explicit {
				budget = 12
				require.Zero(t, calls)
			} else {
				require.Equal(t, 2, calls)
			}
			wireBudget := wire["max_tokens"]
			if wireBudget == nil {
				wireBudget = wire["max_completion_tokens"]
			}
			require.EqualValues(t, budget, wireBudget)
			require.NotEmpty(t, ctx.RouterReplayID)
			record, ok := r.ReplayRecorder.GetRecord(ctx.RouterReplayID)
			require.True(t, ok)
			require.NotNil(t, record.RouteDiagnostics)
			assertPreparedDispatchReceipt(t, record.RouteDiagnostics.PreparedDispatch, body, llmprotocol.OpenAIChatV1)
			snapshots := record.RouteDiagnostics.RequestDemandSnapshots
			require.Len(t, snapshots, 4, "persisted Replay must include provider_bound")
			require.Equal(t, requestDemandStageProviderBound, snapshots[3].Stage)
			require.Equal(t, model, snapshots[3].Model)
			require.EqualValues(t, budget, snapshots[3].ReservedOutputTokens)
			require.True(t, snapshots[3].TotalDemandKnown)
			admission := record.RouteDiagnostics.FinalAdmission
			require.NotNil(t, admission)
			require.Equal(t, model, admission.Model)
			require.Equal(t, "fits", admission.Verdict)
			require.EqualValues(t, budget, *admission.ReservedOutputTokens)
			if !tc.explicit {
				require.Equal(t, "provider_render", admission.Source)
				require.Equal(t, 22, admission.PromptTokens)
				// provider_bound holds the Router's tokenizer count, which can equal
				// the provider's render, so the two records differ by source.
				require.Equal(t, string(contextCountProxy), snapshots[3].CountingSource)
				require.False(t, snapshots[0].TotalDemandKnown, "ingress must retain the original unknown reserve")
				require.Zero(t, snapshots[0].ReservedOutputTokens)
			}

			// Client headers are emitted after dispatch, so deferring Replay
			// creation must still expose the ID of the persisted record.
			contentType := "application/json"
			if tc.stream {
				contentType = "text/event-stream"
			}
			headerResponse, err := r.handleResponseHeaders(&ext_proc.ProcessingRequest_ResponseHeaders{
				ResponseHeaders: &ext_proc.HttpHeaders{Headers: &core.HeaderMap{Headers: []*core.HeaderValue{
					{Key: ":status", RawValue: []byte("200")},
					{Key: "content-type", RawValue: []byte(contentType)},
				}}},
			}, ctx)
			require.NoError(t, err)
			replayHeaders := 0
			for _, option := range headerResponse.GetResponseHeaders().GetResponse().GetHeaderMutation().GetSetHeaders() {
				if option.GetHeader().GetKey() == headers.RouterReplayID {
					replayHeaders++
					require.Equal(t, record.ID, string(option.GetHeader().GetRawValue()))
				}
			}
			require.Equal(t, 1, replayHeaders)
			r.attachRouterReplayResponse(ctx, []byte(`{"choices":[{"message":{"content":"hello"}}]}`), true)
			finished, ok := r.ReplayRecorder.GetRecord(record.ID)
			require.True(t, ok)
			require.Equal(t, routerreplay.LifecycleCompleted, finished.LifecycleState)
			require.Equal(t, snapshots, finished.RouteDiagnostics.RequestDemandSnapshots)
		})
	}
}

func TestProviderDispatchReplaySurvivesFinalizerFailure(t *testing.T) {
	calls := 0
	normalRender := renderMock(t, &calls, 0, 0)
	r, ctx, model := dispatchReplayFixture(t, false, func(w http.ResponseWriter, req *http.Request) {
		if calls == 1 {
			calls++
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		normalRender(w, req)
	})
	response, err := r.handleEntrypointModelRouting(ctx.SemanticRequest, "vllm-sr/auto", ctx.VSRSelectedDecision.Name, entropy.ReasoningDecision{}, model, ctx)
	require.Nil(t, response)
	require.ErrorIs(t, err, selection.ErrNoEligibleCandidates)
	require.Equal(t, 2, calls)
	require.NotEmpty(t, ctx.RouterReplayID, "finalizer failure must not discard the Replay record")

	// Process owns the terminal error transition after the routing caller returns.
	state, reason := replayLifecycleForProcessError(err)
	r.finalizeRouterReplay(ctx, state, reason)
	record, ok := r.ReplayRecorder.GetRecord(ctx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, routerreplay.LifecycleFailed, record.LifecycleState)
	require.Equal(t, "request_processing_failed", record.TerminalReason)
	require.Nil(t, record.RouteDiagnostics.PreparedDispatch, "failed rendering must not fabricate final provider bytes")
	require.Len(t, record.RouteDiagnostics.RequestDemandSnapshots, 3, "failed rendering must not fabricate provider_bound")
}

func TestProviderDispatchReplayOmitsPreparedDispatchAfterLateCancellation(t *testing.T) {
	calls := 0
	r, ctx, model := dispatchReplayFixture(t, true, renderMock(t, &calls, 0, 0))
	var encoded atomic.Bool
	requestContext, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	registry, err := protocolcodec.NewRegistry(encodingObserverCodec{
		OpenAIChatCodec: protocolcodec.OpenAIChatCodec{},
		encoded:         &encoded,
		cancel:          cancel,
	})
	require.NoError(t, err)
	r.ProtocolCodecs = registry
	ctx.TraceContext = requestContext

	response, err := r.handleSpecifiedModelRouting(ctx.SemanticRequest, model, "", ctx)
	require.Nil(t, response)
	require.ErrorIs(t, err, context.Canceled)
	require.True(t, encoded.Load(), "cancellation must occur only after provider encoding")
	require.NotEmpty(t, ctx.RouterReplayID)

	state, reason := replayLifecycleForProcessError(err)
	r.finalizeRouterReplay(ctx, state, reason)
	record, ok := r.ReplayRecorder.GetRecord(ctx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, routerreplay.LifecycleAborted, record.LifecycleState)
	require.Equal(t, "request_canceled", record.TerminalReason)
	require.NotNil(t, record.RouteDiagnostics)
	require.Nil(t, record.RouteDiagnostics.PreparedDispatch, "discarded provider bytes must not acquire a receipt")
	require.Len(t, record.RouteDiagnostics.RequestDemandSnapshots, 4, "late cancellation must follow provider-bound demand capture")
	require.Equal(t, requestDemandStageProviderBound, record.RouteDiagnostics.RequestDemandSnapshots[3].Stage)
}

func TestProviderDispatchReplayDoesNotAttachReceiptToPrestartedRecord(t *testing.T) {
	calls := 0
	r, ctx, model := dispatchReplayFixture(t, true, renderMock(t, &calls, 0, 0))

	// Looper starts its per-attempt Replay record before final wire encoding. The
	// minimal single-dispatch contract deliberately does not add an updater for
	// an existing record, so that lifecycle must not gain a misleading receipt.
	r.startRouterReplay(ctx, ctx.RequestModel, model, ctx.VSRSelectedDecision.Name)
	recordID := ctx.RouterReplayID
	require.NotEmpty(t, recordID)

	response, err := r.handleSpecifiedModelRouting(ctx.SemanticRequest, model, "", ctx)
	require.NoError(t, err)
	require.NotNil(t, response.GetRequestBody().GetResponse().GetBodyMutation())
	require.Nil(t, ctx.preparedDispatchReceipt)

	record, ok := r.ReplayRecorder.GetRecord(recordID)
	require.True(t, ok)
	require.NotNil(t, record.RouteDiagnostics)
	require.Nil(t, record.RouteDiagnostics.PreparedDispatch)
}

type encodingObserverCodec struct {
	protocolcodec.OpenAIChatCodec
	encoded *atomic.Bool
	cancel  context.CancelFunc
}

func (codec encodingObserverCodec) EncodeRequest(
	request llmprotocol.Request,
	envelope llmprotocol.Envelope,
	policy llmprotocol.Policy,
) ([]byte, llmprotocol.Diagnostics, error) {
	body, diagnostics, err := codec.OpenAIChatCodec.EncodeRequest(request, envelope, policy)
	if err == nil {
		codec.encoded.Store(true)
		codec.cancel()
	}
	return body, diagnostics, err
}

func dispatchReplayFixture(t *testing.T, explicit bool, handler http.HandlerFunc) (*OpenAIRouter, *RequestContext, string) {
	t.Helper()
	r, ctx := automaticFixture(t, "hello", handler)
	model := ctx.VSRSelectedDecision.ModelRefs[0].Model
	params := r.Config.ModelConfig[model]
	params.MaxOutputTokens = 8192
	r.Config.ModelConfig[model] = params
	r.ReplayRecorder = routerreplay.NewRecorder(store.NewMemoryStore(10, 0))
	ctx.RouterReplayPluginConfig = &config.RouterReplayPluginConfig{Enabled: true}
	if explicit {
		ctx.SemanticRequest.Sampling.MaxOutputTokens = llmprotocol.Int64(12)
	}
	r.captureRequestDemand(ctx, requestDemandStageOriginal, ctx.SemanticRequest, "vllm-sr/auto")
	require.NoError(t, r.prepareDecisionContextOverflow(ctx, "vllm-sr/auto"))
	r.captureRequestDemand(ctx, requestDemandStagePostContext, ctx.SemanticRequest, "vllm-sr/auto")
	r.captureRequestDemand(ctx, requestDemandStagePostToolPolicy, ctx.SemanticRequest, "vllm-sr/auto")
	return r, ctx, model
}

func assertPreparedDispatchReceipt(
	t *testing.T,
	receipt *routerreplay.PreparedDispatchReceipt,
	body []byte,
	format llmprotocol.WireFormat,
) {
	t.Helper()
	require.NotNil(t, receipt)
	digest := sha256.Sum256(body)
	require.Equal(t, preparedDispatchReceiptVersion, receipt.Version)
	require.Equal(t, string(format), receipt.WireFormat)
	require.Equal(t, hex.EncodeToString(digest[:]), receipt.SHA256)
	require.Equal(t, len(body), receipt.ByteLength)
}
