package gateway

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/http/httptrace"
	"net/textproto"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// A plan's early hints reach the client as a 103 Early Hints response before
// the response, which does not repeat them.
func TestEarlyHintsGoOutBeforeTheResponse(t *testing.T) {
	p := &fakeProcessor{effects: map[routing.Phase][]*routing.Effect{}, hints: routing.Header{{Name: "x-vsr-selected-model", Value: "planned-model"}}}
	u := &fakeUpstream{resp: okUpstream(`{"ok":true}`, http.Header{"Content-Type": {"application/json"}})}
	server := httptest.NewServer(newTestHandler(t, p, u))
	defer server.Close()

	var hints []textproto.MIMEHeader
	trace := &httptrace.ClientTrace{Got1xxResponse: func(code int, header textproto.MIMEHeader) error {
		if code == http.StatusEarlyHints {
			hints = append(hints, header)
		}
		return nil
	}}
	request, err := http.NewRequestWithContext(httptrace.WithClientTrace(context.Background(), trace), http.MethodPost,
		server.URL+"/v1/chat/completions", strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := server.Client().Do(request)
	if err != nil {
		t.Fatal(err)
	}
	defer response.Body.Close()
	if response.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", response.StatusCode)
	}
	if len(hints) != 1 || hints[0].Get("x-vsr-selected-model") != "planned-model" {
		t.Fatalf("early hints = %v, want one with x-vsr-selected-model: planned-model", hints)
	}
	if got := response.Header.Get("x-vsr-selected-model"); got != "" {
		t.Fatalf("the response repeats the hint: x-vsr-selected-model = %q", got)
	}

	p.mu.Lock()
	p.hints = nil
	p.mu.Unlock()
	hints = nil
	again, err := http.NewRequestWithContext(httptrace.WithClientTrace(context.Background(), trace), http.MethodPost,
		server.URL+"/v1/chat/completions", strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	again.Header.Set("Content-Type", "application/json")
	plain, err := server.Client().Do(again)
	if err != nil {
		t.Fatal(err)
	}
	defer plain.Body.Close()
	if len(hints) != 0 {
		t.Fatalf("a plan without hints sent %d early hints", len(hints))
	}
}

// The access log records the response's status, not the 103 that carries the
// plan's hints.
func TestEarlyHintsDoNotBecomeTheAccessLogStatus(t *testing.T) {
	p := &fakeProcessor{effects: map[routing.Phase][]*routing.Effect{}, hints: routing.Header{{Name: "x-vsr-selected-model", Value: "planned-model"}}}
	u := &fakeUpstream{resp: okUpstream(`{"ok":true}`, http.Header{"Content-Type": {"application/json"}})}
	var records []AccessRecord
	h, err := NewHandler(Options{
		Serving:   Static(Serving{Engine: routing.NewEngine(p, routing.DefaultOptions), Upstream: u}),
		Listener:  "http-8899",
		AccessLog: func(record AccessRecord) { records = append(records, record) },
	})
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(h)
	defer server.Close()

	request, err := http.NewRequest(http.MethodPost, server.URL+"/v1/chat/completions",
		strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	request.Header.Set("Content-Type", "application/json")
	response, err := server.Client().Do(request)
	if err != nil {
		t.Fatal(err)
	}
	response.Body.Close()
	if len(records) != 1 {
		t.Fatalf("access records = %d, want 1", len(records))
	}
	if records[0].Status != http.StatusOK {
		t.Fatalf("access log recorded status %d for the %d response", records[0].Status, response.StatusCode)
	}
}
