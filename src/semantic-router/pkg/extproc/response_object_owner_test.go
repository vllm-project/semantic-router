package extproc

import (
	"encoding/json"
	"testing"

	"github.com/alicebob/miniredis/v2"
	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responsestore"
)

func TestStoredResponsesBelongToTheUserThatStoredThem(t *testing.T) {
	for _, backend := range []string{"memory", "redis", "redis-cluster"} {
		t.Run(backend, func(t *testing.T) {
			cfg := responsestore.StoreConfig{Enabled: true, BackendType: responsestore.MemoryStoreType}
			if backend != "memory" {
				addr := miniredis.RunT(t).Addr()
				cfg.BackendType = responsestore.RedisStoreType
				cfg.Redis = responsestore.RedisStoreConfig{Address: addr, ClusterMode: backend == "redis-cluster", ClusterAddresses: []string{addr}}
			}
			exerciseStoredResponseOwners(t, cfg)
		})
	}
}

func exerciseStoredResponseOwners(t *testing.T, cfg responsestore.StoreConfig) {
	t.Helper()
	t.Setenv("FAST_KEY", "first")
	store, err := responsestore.NewStore(cfg)
	require.NoError(t, err)
	r, snapshot := clientAuthGenerationFrom(t, clientAuthTestConfig, store, "FAST_KEY")
	r.resources = newResourceScope()
	r.resources.add(r.ResponseAPIFilter.Close)
	service := NewRouterServiceForSnapshot(r, snapshot)
	t.Cleanup(func() { require.NoError(t, service.Close()) })

	// Both users share the entrypoint's key, as callers behind one gateway do.
	as := func(user string) map[string]string {
		h := map[string]string{"authorization": "Bearer first"}
		if user != "" {
			h["x-authz-user-id"] = user
		}
		return h
	}
	body := `{"model":"company/fast","input":"hello","metadata":{"user_id":"bob"}}`
	requests := clientAuthRequest("/v1/responses", as("alice"), body)
	requests = append(requests,
		&ext_proc.ProcessingRequest{Request: upstreamStatus("200")},
		&ext_proc.ProcessingRequest{Request: &ext_proc.ProcessingRequest_ResponseBody{ResponseBody: &ext_proc.HttpBody{
			Body: extProcResponseFixture(llmprotocol.OpenAIChatV1), EndOfStream: true,
		}}},
	)
	stream := NewMockStream(requests)
	require.NoError(t, service.Process(stream))
	require.Len(t, stream.Responses, 4)
	var created responseapi.ResponseAPIResponse
	require.NoError(t, json.Unmarshal(stream.Responses[3].GetResponseBody().GetResponse().GetBodyMutation().GetBody(), &created))
	require.NotEmpty(t, created.ID)
	record, err := store.GetResponse(t.Context(), created.ID)
	require.NoError(t, err)
	// The owner comes from the trusted header, not the body's metadata, and
	// the record keeps a digest, never the user id itself.
	require.Equal(t, responseOwner(&RequestContext{Headers: map[string]string{"x-authz-user-id": "alice"}}), record.Origin.Owner)
	require.NotEmpty(t, record.Origin.Owner)
	require.NotContains(t, record.Origin.Owner, "alice")
	require.Equal(t, "company/fast", record.Origin.Entrypoint)

	object := func(method, id, suffix, user string, status int) {
		t.Helper()
		req := newSkipProcessingRequestHeaders(method, "/v1/responses/"+id+suffix, "true")
		for name, value := range as(user) {
			req.RequestHeaders.Headers.Headers = append(req.RequestHeaders.Headers.Headers, &core.HeaderValue{Key: name, Value: value})
		}
		stream := NewMockStream([]*ext_proc.ProcessingRequest{{Request: req}})
		require.NoError(t, service.Process(stream))
		require.Len(t, stream.Responses, 1)
		resp := stream.Responses[0].GetImmediateResponse()
		require.EqualValues(t, status, resp.GetStatus().GetCode(), "%s %s%s as %q: %s", method, id, suffix, user, resp.GetBody())
		if status == 404 {
			require.NotContains(t, string(resp.GetBody()), "hello")
			require.NotContains(t, string(resp.GetBody()), "response_access_denied")
		}
	}
	continuation := func(id, user string) *ext_proc.ProcessingResponse {
		h := as(user)
		h["x-vsr-skip-processing"] = "true"
		body := `{"model":"company/fast","previous_response_id":"` + id + `","store":false,"input":"again"}`
		return processClientAuthRequest(t, service, clientAuthRequest("/v1/responses", h, body), nil)
	}

	// Another user, and a request with no authenticated user, get the
	// unknown-id answer on every path, the same as for an id never stored.
	for _, other := range []string{"bob", ""} {
		object("GET", created.ID, "", other, 404)
		object("GET", created.ID, "/input_items", other, 404)
		object("GET", created.ID, "/input_items?after=missing&limit=0", other, 404)
		object("DELETE", created.ID, "", other, 404)
		requireRefusal(t, continuation(created.ID, other), 404, "previous response was not found")
	}
	object("GET", "resp_never_stored", "", "bob", 404)
	_, err = store.GetResponse(t.Context(), created.ID)
	require.NoError(t, err, "another user's DELETE removed the response")

	object("GET", created.ID, "", "alice", 200)
	object("GET", created.ID, "/input_items", "alice", 200)
	requireDispatched(t, continuation(created.ID, "alice"))

	// Every record of a chain is checked: bob's own leaf on alice's response
	// continues for nobody.
	bob := responseOwner(&RequestContext{Headers: map[string]string{"x-authz-user-id": "bob"}})
	require.NoError(t, store.StoreResponse(t.Context(), &responseapi.StoredResponse{
		ID: "resp_bob_leaf", Origin: responseapi.ResponseOrigin{Entrypoint: "company/fast", Owner: bob}, PreviousResponseID: created.ID,
	}))
	requireRefusal(t, continuation("resp_bob_leaf", "bob"), 404, "previous response was not found")
	requireRefusal(t, continuation("resp_bob_leaf", "alice"), 404, "previous response was not found")

	// A record stored without an authenticated user keeps the entrypoint rules.
	require.NoError(t, store.StoreResponse(t.Context(), &responseapi.StoredResponse{
		ID: "resp_unowned", Origin: responseapi.ResponseOrigin{Entrypoint: "company/fast"},
	}))
	object("GET", "resp_unowned", "", "bob", 200)
	object("GET", "resp_unowned", "", "", 200)

	object("DELETE", created.ID, "", "alice", 200)
	object("GET", created.ID, "", "alice", 404)
}
