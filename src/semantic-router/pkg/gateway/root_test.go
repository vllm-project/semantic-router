package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

func TestHandlerRootRequestsStayOutOfRouting(t *testing.T) {
	for _, test := range []struct {
		name, method, path string
		apis               config.ListenerAPIs
		disabled           bool
	}{
		{name: "GET", method: http.MethodGet, path: "/"},
		{name: "query string", method: http.MethodGet, path: "/?trace=1"},
		{name: "HEAD", method: http.MethodHead, path: "/"},
		{name: "explicit APIs", method: http.MethodGet, path: "/", apis: config.ListenerAPIs{"chat_completions": {}}},
		{name: "routing disabled", method: http.MethodGet, path: "/", disabled: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			p := &fakeProcessor{}
			u := &fakeUpstream{resp: okUpstream("unexpected", http.Header{})}
			listener := config.Listener{Name: "public", APIs: test.apis}
			records := make(chan AccessRecord, 1)
			handler, err := NewHandler(Options{
				Listener: listener.Name,
				Serving: Static(Serving{
					Engine:          routing.NewEngine(p, routing.DefaultOptions),
					Upstream:        u,
					Gate:            listener.PathGrant,
					RoutingDisabled: test.disabled,
				}),
				AccessLog: func(record AccessRecord) { records <- record },
			})
			if err != nil {
				t.Fatal(err)
			}
			// Exercise HEAD over HTTP so the server handles the response body.
			server := httptest.NewServer(handler)
			defer server.Close()
			req, err := http.NewRequest(test.method, server.URL+test.path, nil)
			if err != nil {
				t.Fatal(err)
			}
			resp, err := server.Client().Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			body, err := io.ReadAll(resp.Body)
			if err != nil {
				t.Fatal(err)
			}
			record := <-records
			if resp.StatusCode != http.StatusNotFound || resp.Header.Get("Content-Type") != "application/json" {
				t.Errorf("unexpected root response: %d %v %s", resp.StatusCode, resp.Header, body)
			}
			if record.Status != http.StatusNotFound || record.UpstreamHost != "" || record.UpstreamServiceTime != 0 {
				t.Errorf("root returned %d, access record %+v", resp.StatusCode, record)
			}
			if len(p.models) != 0 || len(u.got) != 0 {
				t.Errorf("root entered routing: %d sessions, %d upstream calls", len(p.models), len(u.got))
			}
			if test.method == http.MethodHead {
				if len(body) != 0 {
					t.Errorf("HEAD returned a body: %s", body)
				}
				return
			}
			var result struct {
				Detail string
				Error  struct{ Type, Code, Message string }
			}
			if err := json.Unmarshal(body, &result); err != nil {
				t.Fatal(err)
			}
			switch {
			case test.apis != nil:
				_, detail, _ := listener.PathGrant("/")
				if result.Detail != detail || detail == "" {
					t.Errorf("expected the listener's path rejection, got %s", body)
				}
			case test.disabled:
				if result.Error.Code != "routing_disabled" {
					t.Errorf("expected routing_disabled, got %s", body)
				}
			default:
				if result.Error.Type != "invalid_request_error" || result.Error.Code != "not_found" ||
					!strings.Contains(result.Error.Message, "GET /") ||
					!strings.Contains(result.Error.Message, "POST /v1/chat/completions") ||
					!strings.Contains(result.Error.Message, "GET /v1/models") {
					t.Errorf("root response must explain the API entrypoints: %s", body)
				}
			}
		})
	}
}

func TestHandlerKeepsOtherRequestsInRouting(t *testing.T) {
	for _, test := range []struct{ method, path string }{
		{http.MethodGet, "/v1/models"},
		{http.MethodPost, "/v1/chat/completions"},
		{http.MethodGet, "/provider-extension"},
		{http.MethodPost, "/"},
	} {
		t.Run(test.method+" "+test.path, func(t *testing.T) {
			p := &fakeProcessor{}
			u := &fakeUpstream{resp: okUpstream("ok", http.Header{})}
			response := httptest.NewRecorder()
			newTestHandler(t, p, u).ServeHTTP(response, httptest.NewRequest(test.method, test.path, nil))
			if response.Code != http.StatusOK || len(p.models) != 1 || len(u.got) != 1 {
				t.Fatalf("request no longer routes: status %d, sessions %d, upstream calls %d", response.Code, len(p.models), len(u.got))
			}
		})
	}
}
