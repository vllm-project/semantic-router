package extproc

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/alicebob/miniredis/v2"
	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
)

func TestStoredResponsesFollowTheirCreationAlias(t *testing.T) {
	for _, backend := range []string{"memory", "redis", "redis-cluster"} {
		t.Run(backend, func(t *testing.T) {
			cfg := responsestore.StoreConfig{Enabled: true, BackendType: responsestore.MemoryStoreType}
			if backend != "memory" {
				addr := miniredis.RunT(t).Addr()
				cfg.BackendType = responsestore.RedisStoreType
				cfg.Redis = responsestore.RedisStoreConfig{Address: addr, ClusterMode: backend == "redis-cluster", ClusterAddresses: []string{addr}}
			}
			exerciseStoredResponseOrigins(t, cfg)
		})
	}
}

func exerciseStoredResponseOrigins(t *testing.T, cfg responsestore.StoreConfig) {
	t.Helper()
	t.Setenv("FAST_KEY", "first")
	t.Setenv("NEXT_KEY", "second")
	document := strings.Replace(clientAuthTestConfig, "[company/fast]", "[company/fast, company/twin]", 1)
	generation := func(doc string, envs ...string) (*OpenAIRouter, *configsnapshot.Snapshot) {
		store, err := responsestore.NewStore(cfg)
		require.NoError(t, err)
		r, snapshot := clientAuthGenerationFrom(t, doc, store, envs...)
		r.resources = newResourceScope()
		r.resources.add(r.ResponseAPIFilter.Close)
		return r, snapshot
	}
	r, snapshot := generation(document, "FAST_KEY")
	service := NewRouterServiceForSnapshot(r, snapshot)
	t.Cleanup(func() { require.NoError(t, service.Close()) })
	reload := func(doc string, envs ...string) {
		next, snapshot := generation(doc, envs...)
		require.NoError(t, service.swapSnapshot(next, snapshot, nil))
	}

	// The initial object goes through all four ExtProc phases. Its alias is
	// independent of the provider's model and of client-supplied metadata.
	body := `{"model":"company/fast","input":"hello","metadata":{"entrypoint":"company/public"}}`
	requests := clientAuthRequest("/v1/responses", map[string]string{"authorization": "Bearer first"}, body)
	requests = append(requests,
		&ext_proc.ProcessingRequest{Request: upstreamStatus("200")},
		&ext_proc.ProcessingRequest{Request: &ext_proc.ProcessingRequest_ResponseBody{ResponseBody: &ext_proc.HttpBody{
			Body: extProcResponseFixture(llmprotocol.OpenAIChatV1), EndOfStream: true,
		}}},
	)
	stream := NewMockStream(requests)
	require.NoError(t, service.Process(stream))
	require.Len(t, stream.Responses, 4)
	live := stream.Responses[3].GetResponseBody().GetResponse().GetBodyMutation().GetBody()
	require.NotContains(t, string(live), "router_origin")
	var created responseapi.ResponseAPIResponse
	require.NoError(t, json.Unmarshal(live, &created))
	require.NotEmpty(t, created.ID)
	record, err := r.ResponseAPIFilter.store.GetResponse(t.Context(), created.ID)
	require.NoError(t, err)
	require.Equal(t, responseapi.ResponseOrigin{Entrypoint: "company/fast"}, record.Origin)

	object := func(method, id, suffix, key string, status int) {
		t.Helper()
		req := newSkipProcessingRequestHeaders(method, "/v1/responses/"+id+suffix, "true")
		req.RequestHeaders.Headers.Headers = append(req.RequestHeaders.Headers.Headers, &core.HeaderValue{Key: "authorization", Value: "Bearer " + key})
		stream := NewMockStream([]*ext_proc.ProcessingRequest{{Request: req}})
		require.NoError(t, service.Process(stream))
		require.Len(t, stream.Responses, 1)
		resp := stream.Responses[0].GetImmediateResponse()
		require.EqualValues(t, status, resp.GetStatus().GetCode(), "%s %s%s: %s", method, id, suffix, resp.GetBody())
		require.Equal(t, "no-store", headerValuesByName(resp.GetHeaders().GetSetHeaders())["cache-control"])
		require.NotContains(t, string(resp.GetBody()), "router_origin")
		if status == 401 {
			require.Contains(t, string(resp.GetBody()), "response_access_denied")
			require.NotContains(t, string(resp.GetBody()), "hello")
			require.Contains(t, headerValuesByName(resp.GetHeaders().GetSetHeaders()), "WWW-Authenticate")
		}
	}
	continuation := func(model, id, key string) *ext_proc.ProcessingResponse {
		body := `{"model":"` + model + `","previous_response_id":"` + id + `","store":false,"input":"again"}`
		return processClientAuthRequest(t, service, clientAuthRequest("/v1/responses", map[string]string{
			"authorization": "Bearer " + key, "x-vsr-skip-processing": "true",
		}, body), nil)
	}

	object("GET", created.ID, "", "", 401)
	object("GET", created.ID, "/input_items/?limit=1", "wrong", 401)
	object("GET", created.ID, "/input_items?limit=0", "wrong", 401)
	object("GET", created.ID, "/input_items?limit=0", "first", 400)
	object("DELETE", created.ID, "", "wrong", 401)
	object("GET", created.ID, "", "first", 200)
	object("GET", created.ID, "/input_items", "first", 200)
	requireDispatched(t, continuation("company/fast", created.ID, "first"))
	for _, other := range []string{"company/twin", "company/public", "worker"} {
		requireRefusal(t, continuation(other, created.ID, "first"), 401, "Access to the stored response")
	}

	// Check an ancestor as well as the authorized leaf.
	require.NoError(t, r.ResponseAPIFilter.store.StoreResponse(t.Context(), &responseapi.StoredResponse{
		ID: "resp_other_leaf", Origin: responseapi.ResponseOrigin{Entrypoint: "company/public"}, PreviousResponseID: created.ID,
	}))
	requireRefusal(t, continuation("company/public", "resp_other_leaf", ""), 401, "Access to the stored response")
	// A denied response never discloses whether its own parent exists.
	require.NoError(t, r.ResponseAPIFilter.store.StoreResponse(t.Context(), &responseapi.StoredResponse{
		ID: "resp_missing_parent", Origin: record.Origin, PreviousResponseID: "resp_absent",
	}))
	requireRefusal(t, continuation("company/public", "resp_missing_parent", ""), 401, "Access to the stored response")
	requireRefusal(t, continuation("company/fast", "resp_missing_parent", "first"), 404, "previous response was not found")

	// An old writer supplies no origin. An explicitly non-entrypoint origin
	// remains public regardless of strict routing or keys elsewhere.
	require.NoError(t, r.ResponseAPIFilter.store.StoreResponse(t.Context(), &responseapi.StoredResponse{ID: "resp_legacy", Model: "worker"}))
	require.NoError(t, r.ResponseAPIFilter.store.StoreResponse(t.Context(), &responseapi.StoredResponse{
		ID: "resp_direct", Origin: responseapi.ResponseOrigin{Model: "worker"},
	}))
	object("GET", "resp_legacy", "", "first", 401)
	object("GET", "resp_direct", "", "", 200)
	requireDispatched(t, continuation("worker", "resp_direct", ""))
	requireRefusal(t, continuation("company/public", "resp_direct", ""), 401, "Access to the stored response")
	// Publishing the same direct name as an entrypoint preserves name-bound
	// continuation. Admission still requires the newly declared key.
	renamedBackend := strings.ReplaceAll(document, "worker", "next-worker")
	reload(strings.Replace(renamedBackend, "[company/fast, company/twin]", "[company/fast, company/twin, worker]", 1), "FAST_KEY")
	requireRefusal(t, continuation("worker", "resp_direct", ""), 401, refusedKey)
	requireDispatched(t, continuation("worker", "resp_direct", "first"))

	lease, err := service.Pin()
	require.NoError(t, err)
	func() {
		defer lease.Release()
		reload(document, "NEXT_KEY")
		// A request admitted before rotation can finish writing on its lease.
		require.NoError(t, lease.Router.ResponseAPIFilter.store.StoreResponse(t.Context(), &responseapi.StoredResponse{
			ID: "resp_in_flight", Origin: record.Origin,
		}))
	}()
	object("GET", "resp_in_flight", "", "second", 200)
	object("GET", created.ID, "", "first", 401)
	object("GET", created.ID, "", "second", 200)
	reload(strings.Replace(document, "[company/fast, company/twin]", "[company/twin]", 1))
	object("GET", created.ID, "", "", 401)
	object("DELETE", created.ID, "", "second", 401)
	object("GET", "resp_legacy", "", "", 200)
	reload(strings.Replace(document, "    skip_processing:", "    entrypoints_only: true\n    skip_processing:", 1))
	object("GET", "resp_direct", "", "", 200)
	object("GET", "resp_legacy", "", "", 200)
	object("GET", created.ID, "", "", 200)
	reload(document, "NEXT_KEY")
	object("GET", created.ID, "", "", 401)
	object("DELETE", created.ID, "", "second", 200)
	object("GET", created.ID, "", "second", 404)
}

func TestResponseCreatedThroughListenerFallbackBelongsToAdmittedAlias(t *testing.T) {
	t.Setenv("FAST_KEY", "first")
	store := &countingResponseStore{MockResponseStore: NewMockResponseStore()}
	service := clientAuthService(t, store, "FAST_KEY")
	router := service.GetRouter()
	ctx := &RequestContext{
		TraceContext: t.Context(), SourceFormat: llmprotocol.OpenAIResponsesV1,
		Headers: map[string]string{"authorization": "Bearer first"}, UnservedModelRoute: "company/fast",
	}
	_, refused := router.prepareProtocolRequest([]byte(`{"model":"unserved","input":"hello"}`), ctx)
	require.Nil(t, refused)
	require.Equal(t, responseapi.ResponseOrigin{Entrypoint: "company/fast"}, ctx.ResponseObjectState.Origin)
}

func TestFileRouterRecordsExplicitResponseAliases(t *testing.T) {
	t.Cleanup(replaceExtProcGlobalConfigForTest(&config.RouterConfig{}))
	path := filepath.Join(t.TempDir(), "config.yaml")
	require.NoError(t, os.WriteFile(path, []byte(clientAuthTestConfig), 0o600))
	router, err := NewOpenAIRouter(path)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, router.Close()) })
	ctx := &RequestContext{TraceContext: t.Context()}
	origin := router.responseCreationOrigin(ctx, "company/public")
	require.Equal(t, responseapi.ResponseOrigin{Entrypoint: "company/public"}, origin)
	require.True(t, router.responseReader(ctx).allows(origin))
}
