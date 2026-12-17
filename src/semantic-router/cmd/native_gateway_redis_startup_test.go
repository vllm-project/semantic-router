//go:build !windows

package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestStandaloneResponsesRecoverWhenRedisStartsLate(t *testing.T) {
	redis := miniredis.RunT(t)
	addr := redis.Addr()
	redis.Close()

	var calls atomic.Int32
	var replayed atomic.Bool
	backend := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var request struct{ Messages []struct{ Content string } }
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Error(err)
		}
		if len(request.Messages) > 0 && request.Messages[len(request.Messages)-1].Content == "follow up" {
			if assert.Len(t, request.Messages, 3) {
				assert.Equal(t, "first turn", request.Messages[0].Content)
				assert.Equal(t, "answer", request.Messages[1].Content)
				replayed.Store(true)
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"id":"c","object":"chat.completion","model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"answer"},"finish_reason":"stop"}]}`)
	}))
	t.Cleanup(backend.Close)
	url, _, _ := startServingTestGateway(t, backend.URL, fmt.Sprintf(`global:
  services:
    response_api:
      enabled: true
      store_backend: redis
      redis: {address: %q, key_prefix: "late:", max_retries: -1}
`, addr))
	client := &http.Client{Timeout: 5 * time.Second}
	waitForProbe(t, url+"/ready", http.StatusServiceUnavailable)
	send := func(method, path, input string) (int, string) {
		t.Helper()
		req, err := http.NewRequest(method, url+path, strings.NewReader(input))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		res, err := client.Do(req)
		require.NoError(t, err)
		defer res.Body.Close()
		body, err := io.ReadAll(res.Body)
		require.NoError(t, err)
		return res.StatusCode, string(body)
	}
	const path = "/v1/responses"
	const first = `{"model":"m","input":"first turn","store":true}`
	for _, op := range []struct{ method, path, body string }{
		{"POST", path, first}, {"GET", path + "/resp_absent", ""}, {"DELETE", path + "/resp_absent", ""},
	} {
		status, body := send(op.method, op.path, op.body)
		require.Equal(t, http.StatusServiceUnavailable, status, body)
		require.Contains(t, body, "response_store_unavailable")
	}
	require.Zero(t, calls.Load())
	status, body := send("POST", "/v1/chat/completions", `{"model":"m","messages":[{"role":"user","content":"chat"}]}`)
	require.Equal(t, http.StatusOK, status, body)

	require.NoError(t, redis.Restart())
	waitForProbe(t, url+"/ready", http.StatusOK)
	// Poll a read-only route until the store answers "missing" instead of 503.
	for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(50 * time.Millisecond) {
		status, body = send("GET", path+"/resp_absent", "")
		if status == http.StatusNotFound {
			break
		}
		require.Equal(t, http.StatusServiceUnavailable, status, body)
		require.True(t, time.Now().Before(deadline), "store still unavailable: %s", body)
	}
	status, body = send("POST", path, first)
	require.Equal(t, http.StatusOK, status, body)
	created := storedResponseHTTPResult(t, []byte(body), false)
	require.NotEmpty(t, created.ID)
	require.True(t, redis.Exists("late:response:"+created.ID))
	status, body = send("GET", path+"/"+created.ID, "")
	require.Equal(t, http.StatusOK, status, body)
	require.Equal(t, created.ID, storedResponseHTTPResult(t, []byte(body), false).ID)
	status, body = send("POST", path, fmt.Sprintf(`{"model":"m","input":"follow up","previous_response_id":%q}`, created.ID))
	require.Equal(t, http.StatusOK, status, body)
	require.Equal(t, int32(3), calls.Load())
	require.True(t, replayed.Load(), "the provider must receive the retained first turn")
}
