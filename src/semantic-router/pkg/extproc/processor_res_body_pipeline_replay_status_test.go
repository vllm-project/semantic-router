package extproc

import (
	"context"
	"io"
	"net/http"
	"testing"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

// A turn whose Responses store write fails reaches the client as 503; the
// replay record must carry that status, not the 200 the upstream returned.
func TestReplayRecordsTheStatusTheClientReceived(t *testing.T) {
	memory, err := responsestore.NewMemoryStore(responsestore.StoreConfig{Enabled: true})
	if err != nil {
		t.Fatal(err)
	}
	router, ctx := storeUnavailableTurn(t, failingWriteStore{memory})
	openReplay(t, router, ctx, "m", "all")
	router.updateRouterReplayStatus(ctx, 200, false)
	reply := router.handleNonStreamingResponseBody(incompleteResponseFixture(t, "completed", "", false), ctx, 0, false)
	status := int(reply.GetImmediateResponse().GetStatus().GetCode())
	if status != 503 {
		t.Fatalf("client status = %d, want 503", status)
	}
	record, ok := router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
	if !ok {
		t.Fatal("replay record missing")
	}
	if record.ResponseStatus != status || record.LifecycleState != routerreplay.LifecycleFailed {
		t.Fatalf("replay recorded HTTP %d (%s), client received HTTP %d; want replay HTTP 503 (failed)", record.ResponseStatus, record.LifecycleState, status)
	}
	if got := record.ResponseBody; got != string(reply.GetImmediateResponse().GetBody()) {
		t.Fatalf("replay body = %q, client got %q", got, string(reply.GetImmediateResponse().GetBody()))
	}
}

// An Envoy response-phase fallback whose upstream answer is accepted can still
// fail to store its Responses object. Replay must preserve the immediate reply
// the client got, including when the stream subsequently ends cleanly.
func TestFallbackReplayRecordsTheStatusTheClientReceived(t *testing.T) {
	for _, tc := range []struct {
		name      string
		failWrite bool
		status    int
		lifecycle string
		reason    string
	}{
		{"failed write", true, http.StatusServiceUnavailable, routerreplay.LifecycleFailed, "response_store_unavailable"},
		{"successful write", false, http.StatusOK, routerreplay.LifecycleCompleted, "response_complete"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			memory, err := responsestore.NewMemoryStore(responsestore.StoreConfig{Enabled: true})
			require.NoError(t, err)
			var store responsestore.ResponseStore = memory
			if tc.failWrite {
				store = failingWriteStore{memory}
			}
			router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
			router.ResponseAPIFilter = NewResponseAPIFilter(store)

			ctx := testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"})
			ctx.SourceFormat = llmprotocol.OpenAIResponsesV1
			ctx.TraceContext = t.Context()
			storeTrue := true
			ctx.SemanticRequest.Store = &storeTrue
			ctx.ResponseObjectState, err = router.prepareResponseObjectState(ctx, *ctx.SemanticRequest, nil)
			require.NoError(t, err)
			openReplay(t, router, ctx, "model-primary", "all")

			calls := 0
			router.fallbackCaller = func(_ context.Context, model string, _ []byte, _ map[string]string) ([]byte, int, error) {
				calls++
				require.Equal(t, "model-fallback-1", model)
				return []byte(`{"id":"chatcmpl-fallback","object":"chat.completion","created":1700000000,"model":"model-fallback-1","choices":[{"index":0,"message":{"role":"assistant","content":"fallback answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`), http.StatusOK, nil
			}

			// The primary's status is distinct from both the fallback upstream
			// answer and the local 503 that a failed store write produces.
			reply, err := router.handleResponseHeaders(&ext_proc.ProcessingRequest_ResponseHeaders{
				ResponseHeaders: &ext_proc.HttpHeaders{
					Headers: &core.HeaderMap{Headers: []*core.HeaderValue{{Key: ":status", Value: "502"}}},
				},
			}, ctx)
			require.NoError(t, err)
			require.Equal(t, 1, calls)
			immediate := reply.GetImmediateResponse()
			require.NotNil(t, immediate)
			require.EqualValues(t, tc.status, immediate.GetStatus().GetCode())
			if tc.failWrite {
				require.Contains(t, string(immediate.GetBody()), "response_store_unavailable")
			} else {
				require.Contains(t, string(immediate.GetBody()), "fallback answer")
				_, err := memory.GetResponse(t.Context(), ctx.ResponseObjectState.GeneratedResponseID)
				require.NoError(t, err)
			}
			requireReplayEnd(t, router, ctx, tc.lifecycle, tc.reason, tc.status)
			require.NoError(t, router.handleProcessReceiveError(ctx, io.EOF))
			requireReplayEnd(t, router, ctx, tc.lifecycle, tc.reason, tc.status)
			record, ok := router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
			require.True(t, ok)
			require.Equal(t, string(immediate.GetBody()), record.ResponseBody)
			require.NotNil(t, record.TotalTokens)
			require.Equal(t, 5, *record.TotalTokens)
		})
	}
}

// A Responses stream held by the response guard still reaches the client as
// a completed stream even if its retained response object cannot be written.
// Replay records the answer actually delivered, not an aborted stream.
func TestHeldResponsesReplayRecordsTheAnswerDespiteStoreFailure(t *testing.T) {
	for _, failWrite := range []bool{false, true} {
		name := "successful write"
		if failWrite {
			name = "failed write"
		}
		t.Run(name, func(t *testing.T) {
			memory, err := responsestore.NewMemoryStore(responsestore.StoreConfig{Enabled: true})
			require.NoError(t, err)
			var store responsestore.ResponseStore = memory
			if failWrite {
				store = failingWriteStore{memory}
			}
			router, ctx := guardedStreamingRouter(t, 0.01, config.ResponseGuardBlock, llmprotocol.OpenAIResponsesV1)
			router.ResponseAPIFilter = NewResponseAPIFilter(store)
			ctx.RequestID = t.Name()
			openReplay(t, router, ctx, ctx.RequestModel, ctx.VSRSelectedDecisionName)
			storeTrue := true
			ctx.SemanticRequest.Store = &storeTrue
			ctx.ResponseObjectState, err = router.prepareResponseObjectState(ctx, *ctx.SemanticRequest, nil)
			require.NoError(t, err)

			require.Nil(t, answerHeaders(t, router, ctx, "text/event-stream").GetImmediateResponse())
			require.NotNil(t, ctx.ResponseGuardHold)
			client, replies := answerBody(t, router, ctx, whole(streamOf(llmprotocol.OpenAIResponsesV1, benignAnswer)))
			for _, reply := range replies {
				require.Nil(t, reply.GetImmediateResponse())
			}
			require.Contains(t, client, benignAnswer)
			require.Contains(t, client, "event: response.completed")
			require.NotContains(t, client, "event: response.failed")
			require.True(t, ctx.StreamingComplete)
			require.False(t, ctx.StreamingAborted)
			require.True(t, ctx.ResponseObjectState.PersistenceAttempted)
			if failWrite {
				require.ErrorContains(t, ctx.ResponseObjectState.PersistenceErr, "NOREPLICAS")
			} else {
				require.NoError(t, ctx.ResponseObjectState.PersistenceErr)
				_, err := memory.GetResponse(t.Context(), ctx.ResponseObjectState.GeneratedResponseID)
				require.NoError(t, err)
			}

			require.NoError(t, router.handleProcessReceiveError(ctx, io.EOF))
			requireReplayEnd(t, router, ctx, routerreplay.LifecycleCompleted, "response_complete", http.StatusOK)
			record, ok := router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
			require.True(t, ok)
			require.Contains(t, record.ResponseBody, benignAnswer)
			require.NotNil(t, record.TotalTokens)
			require.Equal(t, 3, *record.TotalTokens)
		})
	}
}

// A held stream interrupted before its terminal event does not release a
// completed answer. The store-failure exception must not complete its record.
func TestInterruptedHeldResponsesReplayRemainsAborted(t *testing.T) {
	memory, err := responsestore.NewMemoryStore(responsestore.StoreConfig{Enabled: true})
	require.NoError(t, err)
	router, ctx := guardedStreamingRouter(t, 0.01, config.ResponseGuardBlock, llmprotocol.OpenAIResponsesV1)
	router.ResponseAPIFilter = NewResponseAPIFilter(failingWriteStore{memory})
	ctx.RequestID = t.Name()
	openReplay(t, router, ctx, ctx.RequestModel, ctx.VSRSelectedDecisionName)
	ctx.ResponseObjectState, err = router.prepareResponseObjectState(ctx, *ctx.SemanticRequest, nil)
	require.NoError(t, err)
	answerHeaders(t, router, ctx, "text/event-stream")
	require.NotNil(t, ctx.ResponseGuardHold)
	parts := streamOf(llmprotocol.OpenAIResponsesV1, benignAnswer)
	reply, err := router.handleResponseBody(&ext_proc.ProcessingRequest_ResponseBody{
		ResponseBody: &ext_proc.HttpBody{Body: whole(parts[:len(parts)-1])[0], EndOfStream: false},
	}, ctx)
	require.NoError(t, err)
	require.Nil(t, reply.GetImmediateResponse())
	require.False(t, ctx.ResponseObjectState.PersistenceAttempted)
	require.NoError(t, router.handleProcessReceiveError(ctx, io.EOF))
	record, ok := router.ReplayRecorder.GetRecord(ctx.RouterReplayID)
	require.True(t, ok)
	require.Equal(t, routerreplay.LifecycleAborted, record.LifecycleState)
	require.Equal(t, http.StatusOK, record.ResponseStatus)
}
