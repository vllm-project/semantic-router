package extproc

import (
	"context"
	"errors"
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
)

// failingWriteStore is a store whose writes fail, as a Redis store's do when
// a failover outlasts its budget.
type failingWriteStore struct{ responsestore.ResponseStore }

func (failingWriteStore) StoreResponse(context.Context, *responseapi.StoredResponse) error {
	return errors.New("failed to store response in Redis: NOREPLICAS Not enough good replicas to write.")
}

func storeUnavailableTurn(t *testing.T, store responsestore.ResponseStore) (*OpenAIRouter, *RequestContext) {
	t.Helper()
	router := &OpenAIRouter{ResponseAPIFilter: NewResponseAPIFilter(store)}
	ctx := &RequestContext{
		SourceFormat: llmprotocol.OpenAIResponsesV1, TargetFormat: llmprotocol.OpenAIResponsesV1,
		Headers: map[string]string{}, TraceContext: t.Context(), RequestID: t.Name(), RequestModel: "m", UpstreamStatusCode: 200,
	}
	request, immediate := router.prepareProtocolRequest([]byte(`{"model":"m","input":"answer"}`), ctx)
	require.NotNil(t, request)
	require.Nil(t, immediate)
	return router, ctx
}

// A buffered answer whose write failed goes out as a retryable 503, not as a
// completed response whose id no continuation can find; one whose write
// landed is answered as before.
func TestABufferedResponseWhoseWriteFailsIsAnswered503(t *testing.T) {
	memory, err := responsestore.NewMemoryStore(responsestore.StoreConfig{Enabled: true})
	require.NoError(t, err)

	router, ctx := storeUnavailableTurn(t, failingWriteStore{memory})
	reply := router.handleNonStreamingResponseBody(incompleteResponseFixture(t, "completed", "", false), ctx, 0, false)
	immediate := reply.GetImmediateResponse()
	require.NotNil(t, immediate, "a failed write still went out as a completed response")
	require.EqualValues(t, 503, immediate.GetStatus().GetCode())
	require.Contains(t, string(immediate.GetBody()), "response_store_unavailable")

	router, ctx = storeUnavailableTurn(t, memory)
	reply = router.handleNonStreamingResponseBody(incompleteResponseFixture(t, "completed", "", false), ctx, 0, false)
	require.Nil(t, reply.GetImmediateResponse())
	require.NoError(t, ctx.ResponseObjectState.PersistenceErr)
}

// A store that has not answered since the Router opened it, as after a reload
// while Redis is away, holds back only what needs it: a response that is kept,
// one that goes on from a kept one, and reading one. Codex keeps nothing.
func TestAStoreThatIsAwayHoldsBackOnlyWhatNeedsIt(t *testing.T) {
	store, err := responsestore.OpenRedisStore(responsestore.StoreConfig{Enabled: true, Redis: responsestore.RedisStoreConfig{Address: "127.0.0.1:1"}})
	require.NoError(t, err)
	t.Cleanup(func() { _ = store.Close() })
	cfg := &config.RouterConfig{}
	cfg.ResponseAPI.Enabled = true
	router := &OpenAIRouter{Config: cfg, ResponseAPIFilter: NewResponseAPIFilter(store)}
	for body, served := range map[string]bool{
		`{"model":"m","input":"hello","store":false}`:                                    true,
		`{"model":"m","input":"hello","store":true}`:                                     false,
		`{"model":"m","input":"hello"}`:                                                  false,
		`{"model":"m","input":"hello","store":false,"previous_response_id":"resp_kept"}`: false,
	} {
		ctx := &RequestContext{
			SourceFormat: llmprotocol.OpenAIResponsesV1, TargetFormat: llmprotocol.OpenAIResponsesV1,
			Headers: map[string]string{}, TraceContext: t.Context(), RequestID: t.Name(), RequestModel: "m",
		}
		early, headerErr := router.handleResponseAPIRequestHeaders(http.MethodPost, "/v1/responses", ctx)
		require.NoError(t, headerErr)
		require.Nil(t, early, body)
		_, immediate := router.prepareProtocolRequest([]byte(body), ctx)
		if served {
			require.Nil(t, immediate, body)
			continue
		}
		require.NotNil(t, immediate, body)
		answer := router.encodeImmediateResponseForClient(immediate, ctx).GetImmediateResponse()
		require.EqualValues(t, http.StatusServiceUnavailable, answer.GetStatus().GetCode(), body)
		require.Contains(t, string(answer.GetBody()), "response_store_unavailable", body)
	}
	ctx := &RequestContext{Headers: map[string]string{}, TraceContext: t.Context(), RequestID: t.Name()}
	refused, err := router.handleResponseAPIRequestHeaders(http.MethodGet, "/v1/responses/resp_kept", ctx)
	require.NoError(t, err)
	require.EqualValues(t, http.StatusServiceUnavailable, refused.GetImmediateResponse().GetStatus().GetCode())
}
