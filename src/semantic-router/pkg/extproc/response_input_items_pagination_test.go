package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"slices"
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

func TestStoredInputItemsDuplicateCursorHTTP(t *testing.T) {
	h := newServedModelHarness(t, func(cfg string) string {
		return strings.Replace(cfg, "  services:\n", "  services:\n    response_api: {enabled: true, store_backend: memory}\n", 1)
	})
	server := h.serve(t)
	resp, err := http.Post(server+"/v1/responses", "application/json", strings.NewReader(`{"model":"vllm-sr/auto","store":true,"input":[{"id":"msg_first","role":"user","content":"first"},{"id":"msg_repeat","role":"user","content":"second"},{"id":"msg_repeat","role":"user","content":"third"},{"id":"msg_last","role":"user","content":"fourth"}]}`))
	require.NoError(t, err)
	var created responseapi.ResponseAPIResponse
	func() {
		defer resp.Body.Close()
		require.Equal(t, http.StatusOK, resp.StatusCode)
		require.NoError(t, json.NewDecoder(resp.Body).Decode(&created))
	}()
	require.NotEmpty(t, created.ID)
	store := h.router.ResponseAPIFilter.store
	const legacyID = "resp_collision"
	instructionID := responseapi.ItemIDPrefix + "instructions_" + legacyID
	generatedID := responseapi.ItemIDPrefix + "input_" + legacyID + "_1"
	obsoleteID := responseapi.ItemIDPrefix + "input_" + legacyID + "_2"
	legacy := &responseapi.StoredResponse{
		ID: legacyID, Instructions: "system", Origin: responseapi.ResponseOrigin{Model: "worker"},
	}
	for i, id := range []string{instructionID, "", "msg_repeat", "msg_repeat", generatedID, generatedID + "_1", "msg_other", obsoleteID, obsoleteID} {
		legacy.Input = append(legacy.Input, responseapi.InputItem{
			ID: id, Type: "message", Role: "user", Content: json.RawMessage(fmt.Sprintf("%q", fmt.Sprint(i))),
		})
	}
	require.NoError(t, store.StoreResponse(t.Context(), legacy))
	for _, tc := range []struct {
		name, id  string
		keep      map[int]string
		wantCount int
	}{
		{"request_duplicate", created.ID, map[int]string{0: "msg_first", 3: "msg_last"}, 4},
		{"legacy_collisions", legacyID, map[int]string{0: instructionID, 5: generatedID, 6: generatedID + "_1", 7: "msg_other"}, 10},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before, err := store.GetResponse(t.Context(), tc.id)
			require.NoError(t, err)
			beforeJSON, err := json.Marshal(before)
			require.NoError(t, err)
			get := func(t *testing.T, q string, status int) responseapi.InputItemsListResponse {
				t.Helper()
				r, getErr := http.Get(server + "/v1/responses/" + tc.id + "/input_items?" + q)
				require.NoError(t, getErr)
				defer r.Body.Close()
				require.Equal(t, status, r.StatusCode)
				require.Equal(t, "no-store", r.Header.Get("Cache-Control"))
				var out responseapi.InputItemsListResponse
				if status == http.StatusOK {
					require.NoError(t, json.NewDecoder(r.Body).Decode(&out))
				}
				return out
			}
			all := get(t, "order=asc&limit=100", http.StatusOK).Data
			require.Len(t, all, tc.wantCount)
			offset := 0
			if before.Instructions != "" {
				offset = 1
			}
			for i, item := range before.Input {
				projected := all[i+offset]
				projected.ID = item.ID
				require.Equal(t, item, projected, "projection must only change IDs")
			}
			for _, order := range []string{"asc", "desc"} {
				for _, limit := range []int{1, 2} {
					t.Run(fmt.Sprintf("%s/%d", order, limit), func(t *testing.T) {
						want := slices.Clone(all)
						if order == "desc" {
							slices.Reverse(want)
						}
						query := fmt.Sprintf("order=%s&limit=%d", order, limit)
						cursor := ""
						seen := map[string]bool{}
						var got []responseapi.InputItem
						exhausted := false
						for i := 0; i <= len(want); i++ {
							q := query
							if cursor != "" {
								q += "&after=" + url.QueryEscape(cursor)
							}
							page := get(t, q, http.StatusOK)
							if len(page.Data) == 0 {
								require.NotNil(t, page.Data)
								require.Empty(t, page.FirstID)
								require.Empty(t, page.LastID)
								require.False(t, page.HasMore)
								exhausted = true
								break
							}
							require.Equal(t, page.Data[0].ID, page.FirstID)
							require.Equal(t, page.Data[len(page.Data)-1].ID, page.LastID)
							for _, item := range page.Data {
								require.NotEmpty(t, item.ID)
								require.False(t, seen[item.ID], "cursor repeats: %s", item.ID)
								seen[item.ID] = true
							}
							got = append(got, page.Data...)
							require.Equal(t, len(got) < len(want), page.HasMore)
							cursor = page.LastID
						}
						require.True(t, exhausted)
						require.Equal(t, want, got)
					})
				}
			}
			for i, id := range tc.keep {
				require.Equal(t, id, all[i].ID)
			}
			for _, item := range all {
				require.NotEqual(t, "msg_repeat", item.ID)
			}
			get(t, "after=msg_repeat", http.StatusBadRequest)
			if tc.id == legacyID {
				get(t, "after="+url.QueryEscape(obsoleteID), http.StatusBadRequest)
				page := get(t, "order=asc&limit=1&after="+url.QueryEscape(instructionID), http.StatusOK)
				require.Equal(t, all[1:2], page.Data)
				require.JSONEq(t, `"0"`, string(page.Data[0].Content))
			}
			require.Equal(t, all, get(t, "order=asc&limit=100", http.StatusOK).Data)
			after, err := store.GetResponse(t.Context(), tc.id)
			require.NoError(t, err)
			afterJSON, err := json.Marshal(after)
			require.NoError(t, err)
			require.JSONEq(t, string(beforeJSON), string(afterJSON), "pagination must not rewrite storage")
		})
	}
}
