package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/responseapi"
)

func TestStoredInputItemsPaginationHTTP(t *testing.T) {
	h := newServedModelHarness(t, func(cfg string) string {
		return strings.Replace(cfg, "  services:\n", "  services:\n    response_api: {enabled: true, store_backend: memory}\n", 1)
	})
	server := h.serve(t)
	resp, err := http.Post(server+"/v1/responses", "application/json", strings.NewReader(`{"model":"vllm-sr/auto","store":true,"input":[{"role":"user","content":"first"},{"role":"user","content":"second"},{"role":"user","content":"third"}]}`))
	require.NoError(t, err)
	var created responseapi.ResponseAPIResponse
	func() {
		defer resp.Body.Close()
		require.Equal(t, http.StatusOK, resp.StatusCode)
		require.NoError(t, json.NewDecoder(resp.Body).Decode(&created))
	}()
	require.NotEmpty(t, created.ID)
	path := "/v1/responses/" + created.ID + "/input_items"

	get := func(t *testing.T, path string, status int) responseapi.InputItemsListResponse {
		t.Helper()
		resp, err := http.Get(server + path)
		require.NoError(t, err)
		defer resp.Body.Close()
		require.Equal(t, status, resp.StatusCode)
		require.Equal(t, "no-store", resp.Header.Get("Cache-Control"))
		var list responseapi.InputItemsListResponse
		if status == http.StatusOK {
			require.NoError(t, json.NewDecoder(resp.Body).Decode(&list))
			require.Equal(t, "list", list.Object)
			require.NotNil(t, list.Data, "empty pages must use []")
			if len(list.Data) > 0 {
				require.Equal(t, list.Data[0].ID, list.FirstID)
				require.Equal(t, list.Data[len(list.Data)-1].ID, list.LastID)
			} else {
				require.Empty(t, list.FirstID)
				require.Empty(t, list.LastID)
			}
		} else {
			var payload map[string]any
			require.NoError(t, json.NewDecoder(resp.Body).Decode(&payload))
			require.Contains(t, payload, "error")
		}
		return list
	}
	all := get(t, path+"?order=asc&limit=100", http.StatusOK)
	require.Len(t, all.Data, 3)
	require.False(t, all.HasMore)
	first, second, third := all.Data[0], all.Data[1], all.Data[2]
	require.NotEmpty(t, first.ID)
	require.NotEmpty(t, second.ID)
	require.NotEmpty(t, third.ID)
	require.JSONEq(t, `"first"`, string(first.Content))
	require.JSONEq(t, `"second"`, string(second.Content))
	require.JSONEq(t, `"third"`, string(third.Content))
	for _, tc := range []struct {
		name, query string
		want        []responseapi.InputItem
		more        bool
	}{
		{"ascending first", "?limit=1&order=asc", []responseapi.InputItem{first}, true},
		{"ascending next", "?limit=1&order=asc&after=" + url.QueryEscape(first.ID), []responseapi.InputItem{second}, true},
		{"ascending final", "?limit=1&order=asc&after=" + url.QueryEscape(second.ID), []responseapi.InputItem{third}, false},
		{"ascending exhausted", "?order=asc&after=" + url.QueryEscape(third.ID), []responseapi.InputItem{}, false},
		{"descending first", "?limit=1&order=desc", []responseapi.InputItem{third}, true},
		{"descending next", "?limit=2&after=" + url.QueryEscape(third.ID), []responseapi.InputItem{second, first}, false},
		{"descending exhausted", "?after=" + url.QueryEscape(first.ID), []responseapi.InputItem{}, false},
		{"default order", "", []responseapi.InputItem{third, second, first}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := get(t, path+tc.query, http.StatusOK)
			require.Equal(t, tc.want, got.Data)
			require.Equal(t, tc.more, got.HasMore)
		})
	}
	for _, query := range []string{"limit=0", "limit=101", "limit=-1", "limit=no", "limit=1&limit=2", "order=sideways", "after=missing", "after="} {
		t.Run(query, func(t *testing.T) { get(t, path+"?"+query, http.StatusBadRequest) })
	}
	require.Equal(t, all, get(t, path+"?order=asc&limit=100", http.StatusOK), "pagination must not change stored order or IDs")

	get(t, "/v1/responses/resp_never_stored/input_items?limit=0", http.StatusNotFound)
	store := h.router.ResponseAPIFilter.store
	empty := &responseapi.StoredResponse{ID: "resp_empty", Origin: responseapi.ResponseOrigin{Model: "worker"}}
	require.NoError(t, store.StoreResponse(t.Context(), empty))
	require.Empty(t, get(t, "/v1/responses/resp_empty/input_items", http.StatusOK).Data)

	many := &responseapi.StoredResponse{ID: "resp_many", Origin: responseapi.ResponseOrigin{Model: "worker"}}
	for i := 0; i < 25; i++ {
		many.Input = append(many.Input, responseapi.InputItem{ID: fmt.Sprintf("msg_%02d", i), Type: "message", Role: "user", Content: json.RawMessage(`"hello"`)})
	}
	require.NoError(t, store.StoreResponse(t.Context(), many))
	page := get(t, "/v1/responses/resp_many/input_items", http.StatusOK)
	require.Len(t, page.Data, 20)
	require.Equal(t, "msg_24", page.FirstID)
	require.Equal(t, "msg_05", page.LastID)
	require.True(t, page.HasMore)
	final := get(t, "/v1/responses/resp_many/input_items?after="+page.LastID, http.StatusOK)
	require.Len(t, final.Data, 5)
	require.Equal(t, "msg_04", final.FirstID)
	require.Equal(t, "msg_00", final.LastID)
	require.False(t, final.HasMore)
}
