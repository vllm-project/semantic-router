package gateway

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync"
	"testing"
	"testing/iotest"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// fakeProcessor answers each phase with a scripted effect and records what it saw.
type fakeProcessor struct {
	mu       sync.Mutex
	effects  map[routing.Phase][]*routing.Effect
	headers  []routing.Header
	bodies   [][]byte
	closed   []error
	planFail error
	models   []routing.ListenerModels
	hints    routing.Header
}

func (p *fakeProcessor) Open(ctx context.Context) (routing.Session, error) {
	models, _ := routing.ListenerModelsFrom(ctx)
	p.mu.Lock()
	p.models = append(p.models, models)
	p.mu.Unlock()
	return &fakeSession{p: p}, nil
}

type fakeSession struct{ p *fakeProcessor }

func (s *fakeSession) next(phase routing.Phase, h routing.Header, body []byte) (*routing.Effect, error) {
	s.p.mu.Lock()
	defer s.p.mu.Unlock()
	if h != nil {
		s.p.headers = append(s.p.headers, h)
	}
	if body != nil {
		s.p.bodies = append(s.p.bodies, body)
	}
	if phase == routing.PhaseRequestHeaders && s.p.planFail != nil {
		return nil, s.p.planFail
	}
	queue := s.p.effects[phase]
	if len(queue) == 0 {
		return &routing.Effect{}, nil
	}
	s.p.effects[phase] = queue[1:]
	return queue[0], nil
}

func (s *fakeSession) RequestHeaders(h routing.Header, _ bool) (*routing.Effect, error) {
	return s.next(routing.PhaseRequestHeaders, h, nil)
}

func (s *fakeSession) RequestBody(b []byte, _ bool) (*routing.Effect, error) {
	return s.next(routing.PhaseRequestBody, nil, b)
}

func (s *fakeSession) ResponseHeaders(h routing.Header, _ bool) (*routing.Effect, error) {
	return s.next(routing.PhaseResponseHeaders, h, nil)
}

func (s *fakeSession) ResponseBody(b []byte, _ bool) (*routing.Effect, error) {
	return s.next(routing.PhaseResponseBody, nil, b)
}

func (s *fakeSession) Evidence() routing.Evidence { return routing.Evidence{} }

func (s *fakeSession) LocalReplyHeader() routing.Header {
	return routing.Header{{Name: "x-vsr-selected-model", Value: "the-model"}}
}

func (s *fakeSession) EarlyHints() routing.Header {
	s.p.mu.Lock()
	defer s.p.mu.Unlock()
	return s.p.hints
}

func (s *fakeSession) Close(err error) {
	s.p.mu.Lock()
	defer s.p.mu.Unlock()
	s.p.closed = append(s.p.closed, err)
}

// fakeUpstream returns a scripted response and records the request.
type fakeUpstream struct {
	mu        sync.Mutex
	got       []*upstream.Request
	resp      func() *upstream.Response
	immediate *routing.Response
	err       error
}

func (u *fakeUpstream) Execute(_ context.Context, call *routing.Call, listener string) (*upstream.Result, error) {
	u.mu.Lock()
	u.got = append(u.got, upstream.RequestFromCall(call, listener))
	u.mu.Unlock()
	if u.err != nil {
		return nil, u.err
	}
	if u.immediate != nil {
		return &upstream.Result{Immediate: u.immediate, Hops: 2}, nil
	}
	return &upstream.Result{Response: u.resp(), Hops: 1}, nil
}

func newTestHandler(t *testing.T, p *fakeProcessor, u *fakeUpstream, keys ...string) *Handler {
	t.Helper()
	h, err := NewHandler(Options{
		Serving:  Static(Serving{Engine: routing.NewEngine(p, routing.DefaultOptions), Upstream: u, APIKeys: keys}),
		Listener: "http-8899",
	})
	if err != nil {
		t.Fatal(err)
	}
	return h
}

func okUpstream(body string, header http.Header) func() *upstream.Response {
	return func() *upstream.Response {
		return &upstream.Response{StatusCode: 200, Header: header.Clone(), Body: io.NopCloser(strings.NewReader(body))}
	}
}

func set(name, value string) routing.HeaderOption {
	return routing.HeaderOption{Name: name, Value: value}
}

func TestHandlerBuildsTheRequestLikeEnvoy(t *testing.T) {
	p := &fakeProcessor{}
	u := &fakeUpstream{resp: okUpstream(`{"ok":true}`, http.Header{"Content-Type": {"application/json"}})}
	server := httptest.NewServer(newTestHandler(t, p, u))
	defer server.Close()

	req, _ := http.NewRequest(http.MethodPost, server.URL+"/v1/chat/completions?trace=1", strings.NewReader(`{"model":"m"}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Authz-User-Id", "spoofed")
	req.Header.Set("Connection", "keep-alive, X-Drop-Me")
	req.Header.Set("X-Drop-Me", "1")
	req.Header.Add("X-Multi", "a")
	req.Header.Add("X-Multi", "b")
	resp, err := server.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = io.ReadAll(resp.Body)
	resp.Body.Close()

	h := p.headers[0]
	if h.Get(":method") != "POST" || h.Get(":path") != "/v1/chat/completions?trace=1" || h.Get(":scheme") != "http" ||
		!strings.HasPrefix(h.Get(":authority"), "127.0.0.1:") {
		t.Fatalf("pseudo-headers = %v", h)
	}
	if h.Has("x-authz-user-id") || h.Has("connection") || h.Has("x-drop-me") || h.Has("host") {
		t.Fatalf("identity and hop-by-hop headers must not reach the engine: %v", h)
	}
	if got := h.Values("x-multi"); len(got) != 2 || got[0] != "a" || got[1] != "b" {
		t.Fatalf("repeated headers = %v", got)
	}
	if h.Get("x-forwarded-proto") != "http" || len(h.Get("x-request-id")) != 36 || h.Get("content-length") != "13" {
		t.Fatalf("Envoy-added headers = %v", h)
	}
	if string(p.bodies[0]) != `{"model":"m"}` {
		t.Fatalf("body = %q", p.bodies[0])
	}
	if len(u.got) != 1 || u.got[0].Path != "/v1/chat/completions?trace=1" || u.got[0].Listener != "http-8899" {
		t.Fatalf("upstream request = %+v", u.got)
	}
	if len(p.closed) != 1 || p.closed[0] != nil {
		t.Fatalf("the request must finish once without error, got %v", p.closed)
	}
}

func TestHandlerDropsTheProxyControlHeadersOfClients(t *testing.T) {
	p := &fakeProcessor{}
	u := &fakeUpstream{resp: okUpstream("ok", http.Header{})}
	server := httptest.NewServer(newTestHandler(t, p, u))
	defer server.Close()
	removed := []string{
		"X-Envoy-Internal", "X-Envoy-Retriable-Status-Codes", "X-Envoy-Retriable-Header-Names", "X-Envoy-Retry-On",
		"X-Envoy-Retry-Grpc-On", "X-Envoy-Max-Retries", "X-Envoy-Upstream-Alt-Stat-Name",
		"X-Envoy-Upstream-Rq-Timeout-Ms", "X-Envoy-Upstream-Rq-Per-Try-Timeout-Ms",
		"X-Envoy-Upstream-Rq-Timeout-Alt-Response", "X-Envoy-Expected-Rq-Timeout-Ms", "X-Envoy-Force-Trace",
		"X-Envoy-Ip-Tags", "X-Envoy-Original-Url", "X-Envoy-Hedge-On-Per-Try-Timeout",
	}
	edgeOnly := []string{
		"X-Envoy-Decorator-Operation", "X-Envoy-Downstream-Service-Cluster", "X-Envoy-Downstream-Service-Node",
		"X-Envoy-Original-Path", "X-Envoy-Original-Host",
	}
	req, _ := http.NewRequest(http.MethodPost, server.URL+"/v1/chat/completions", strings.NewReader(`{"model":"m"}`))
	for _, name := range append(append([]string(nil), removed...), edgeOnly...) {
		req.Header.Set(name, "client")
	}
	resp, err := server.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()

	h := p.headers[0]
	for _, name := range removed {
		if h.Has(name) {
			t.Errorf("%s reached the engine", name)
		}
	}
	for _, name := range edgeOnly {
		if h.Get(name) != "client" {
			t.Errorf("%s is an edge-only header the template keeps, got %q", name, h.Get(name))
		}
	}
	if forwarded := u.got[0].Header; forwarded.Get("X-Envoy-Max-Retries") != "" || forwarded.Get("X-Envoy-Internal") != "" {
		t.Fatalf("a client control header reached the backend: %v", forwarded)
	}
}

func TestHandlerKeepsAClientRequestID(t *testing.T) {
	p := &fakeProcessor{}
	u := &fakeUpstream{resp: okUpstream("ok", http.Header{})}
	server := httptest.NewServer(newTestHandler(t, p, u))
	defer server.Close()
	req, _ := http.NewRequest(http.MethodGet, server.URL+"/v1/models", nil)
	req.Header.Set("X-Request-Id", "client-id")
	req.Header.Set("X-Forwarded-Proto", "https")
	resp, err := server.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if h := p.headers[0]; h.Get("x-request-id") != "client-id" || h.Get("x-forwarded-proto") != "https" {
		t.Fatalf("headers = %v", h)
	}
}

func TestHandlerChecksAPIKeysLikeTheTemplate(t *testing.T) {
	tests := []struct {
		name   string
		header http.Header
		status int
	}{
		{"bearer", http.Header{"Authorization": {"Bearer sk-1"}}, 200},
		{"lowercase bearer", http.Header{"Authorization": {"bearer   sk-1"}}, 200},
		{"azure api-key", http.Header{"Api-Key": {"sk-1"}}, 200},
		{"bad bearer falls back to api-key", http.Header{"Authorization": {"Bearer wrong"}, "Api-Key": {"sk-1"}}, 200},
		{"wrong key", http.Header{"Authorization": {"Bearer wrong"}}, 401},
		{"no space", http.Header{"Authorization": {"Bearersk-1"}}, 401},
		{"BEARER is not a match", http.Header{"Authorization": {"BEARER sk-1"}}, 401},
		{"missing", http.Header{}, 401},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			p := &fakeProcessor{}
			u := &fakeUpstream{resp: okUpstream("ok", http.Header{})}
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("{}"))
			req.Header = test.header.Clone()
			newTestHandler(t, p, u, "sk-1", "sk-2").ServeHTTP(rec, req)
			if rec.Code != test.status {
				t.Fatalf("status = %d, want %d", rec.Code, test.status)
			}
			if test.status == 401 {
				if rec.Body.String() != unauthorizedBody || rec.Header().Get("WWW-Authenticate") != `Bearer realm="vllm-semantic-router"` || len(p.headers) != 0 {
					t.Fatalf("401 = %q %v; the engine saw %d requests", rec.Body.String(), rec.Header(), len(p.headers))
				}
				return
			}
			if h := p.headers[0]; h.Has("authorization") || h.Has("api-key") {
				t.Fatalf("client credentials must not reach the engine: %v", h)
			}
		})
	}
}

func TestHandlerHandsTheListenersModelsToTheRoutingCore(t *testing.T) {
	for _, models := range [][]string{nil, {"vllm-sr/auto"}} {
		p := &fakeProcessor{}
		u := &fakeUpstream{resp: okUpstream("ok", http.Header{})}
		h, err := NewHandler(Options{
			Serving: Static(Serving{
				Engine: routing.NewEngine(p, routing.DefaultOptions), Upstream: u,
				APIKeys: []string{"sk-1"}, Models: models,
			}),
			Listener: "public",
		})
		if err != nil {
			t.Fatal(err)
		}
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"a"}`))
		h.ServeHTTP(httptest.NewRecorder(), req)
		if len(p.models) != 0 {
			t.Fatalf("models %v: a request without a key reached the routing core", models)
		}
		req = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"a"}`))
		req.Header.Set("Authorization", "Bearer sk-1")
		h.ServeHTTP(httptest.NewRecorder(), req)
		if len(p.models) != 1 || len(p.models[0]) != len(models) || (len(models) > 0 && !p.models[0].Allows(models[0])) {
			t.Fatalf("the routing core saw allow-list %v, want %v", p.models, models)
		}
	}
}

func TestHandlerWritesImmediateResponses(t *testing.T) {
	p := &fakeProcessor{effects: map[routing.Phase][]*routing.Effect{
		routing.PhaseRequestHeaders: {{Immediate: &routing.ImmediateResponse{
			Status: 404,
			Header: &routing.HeaderMutation{Set: []routing.HeaderOption{set("content-type", "application/json")}},
			Body:   []byte(`{"error":{}}`),
		}}},
	}}
	u := &fakeUpstream{resp: okUpstream("unused", http.Header{})}
	rec := httptest.NewRecorder()
	newTestHandler(t, p, u).ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/router_replay", nil))
	if rec.Code != 404 || rec.Body.String() != `{"error":{}}` || rec.Header().Get("Content-Type") != "application/json" {
		t.Fatalf("response = %d %q %v", rec.Code, rec.Body.String(), rec.Header())
	}
	if len(u.got) != 0 || len(p.closed) != 1 || p.closed[0] != nil {
		t.Fatalf("an immediate answer never goes upstream: upstream %d, closed %v", len(u.got), p.closed)
	}
}

func TestHandlerWritesTheFallbackChainsAnswerAsIs(t *testing.T) {
	p := &fakeProcessor{}
	u := &fakeUpstream{immediate: &routing.Response{
		Status: http.StatusTooManyRequests,
		Header: routing.Header{{Name: "content-type", Value: "application/json"}},
		Body:   []byte(`{"error":{"message":"busy"}}`),
	}}
	rec := httptest.NewRecorder()
	newTestHandler(t, p, u).ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
		strings.NewReader(`{"model":"m"}`)))
	if rec.Code != http.StatusTooManyRequests || rec.Body.String() != `{"error":{"message":"busy"}}` {
		t.Fatalf("response = %d %q, want the chain's answer", rec.Code, rec.Body.String())
	}
	if len(p.headers) != 1 {
		t.Fatalf("phases saw %d header sets, want the request's only: the answer is already the client's", len(p.headers))
	}
}

func TestHandlerForwardsTheCallAndRunsResponsePhases(t *testing.T) {
	p := &fakeProcessor{effects: map[routing.Phase][]*routing.Effect{
		routing.PhaseRequestBody: {{
			Header:          &routing.HeaderMutation{Set: []routing.HeaderOption{set("x-vsr-route-model", "model-a"), set(":path", "/v1/messages"), set("content-length", "4")}},
			Body:            &routing.BodyMutation{Body: []byte("next")},
			ClearRouteCache: true,
		}},
		routing.PhaseResponseHeaders: {{Header: &routing.HeaderMutation{Set: []routing.HeaderOption{set("x-vsr-selected-model", "model-a")}}}},
		routing.PhaseResponseBody:    {{Body: &routing.BodyMutation{Body: []byte("translated")}}},
	}}
	u := &fakeUpstream{resp: okUpstream("original", http.Header{"Content-Type": {"application/json"}})}
	rec := httptest.NewRecorder()
	newTestHandler(t, p, u).ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("ping")))
	call := u.got[0]
	if call.RouteKey != "model-a" || call.Path != "/v1/messages" || string(call.Body) != "next" || call.Header.Get("X-Vsr-Route-Model") != "model-a" {
		t.Fatalf("upstream call = %+v", call)
	}
	if _, pseudo := call.Header[":path"]; pseudo {
		t.Fatal("pseudo-headers must not be sent as headers")
	}
	if rec.Code != 200 || rec.Body.String() != "translated" || rec.Header().Get("X-Vsr-Selected-Model") != "model-a" {
		t.Fatalf("client response = %d %q %v", rec.Code, rec.Body.String(), rec.Header())
	}
	if string(p.bodies[1]) != "original" {
		t.Fatalf("the response body phase saw %q", p.bodies[1])
	}
}

func TestHandlerStreamsChunkByChunk(t *testing.T) {
	p := &fakeProcessor{effects: map[routing.Phase][]*routing.Effect{
		routing.PhaseResponseHeaders: {{ResponseBodyMode: routing.BodyModeStreamed}},
	}}
	release := make(chan struct{})
	pr, pw := io.Pipe()
	go func() {
		_, _ = pw.Write([]byte("data: one\n\n"))
		<-release
		_, _ = pw.Write([]byte("data: [DONE]\n\n"))
		_ = pw.Close()
	}()
	u := &fakeUpstream{resp: func() *upstream.Response {
		return &upstream.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"text/event-stream"}}, Body: pr}
	}}
	server := httptest.NewServer(newTestHandler(t, p, u))
	defer server.Close()
	resp, err := server.Client().Post(server.URL+"/v1/chat/completions", "application/json", strings.NewReader("{}"))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	reader := bufio.NewReader(resp.Body)
	line, err := reader.ReadString('\n')
	if err != nil || line != "data: one\n" {
		t.Fatalf("the first chunk must arrive before the stream ends: %q %v", line, err)
	}
	close(release)
	rest, _ := io.ReadAll(reader)
	if string(rest) != "\ndata: [DONE]\n\n" {
		t.Fatalf("rest = %q", rest)
	}
	if resp.Header.Get("Content-Type") != "text/event-stream" {
		t.Fatalf("headers = %v", resp.Header)
	}
}

// Envoy's ext_proc ends processing on Envoy's own local replies, so the
// response phases never see one: the client gets it as it is, with the session's
// header, and the session ends with the local reply, so it knows what the client got.
func TestHandlerWritesLocalRepliesAsEnvoyDoes(t *testing.T) {
	const connectFailure = "upstream connect error or disconnect/reset before headers. reset reason: remote connection failure"
	closes := map[string]routing.LocalReply{
		"a walker error":          {Status: http.StatusGatewayTimeout, Failure: "timeout"},
		"an upstream local reply": {Status: http.StatusServiceUnavailable, Failure: "connect_failure"},
	}
	for name, u := range map[string]*fakeUpstream{
		"a walker error": {err: &upstream.Error{Kind: upstream.KindTimeout, Stage: upstream.StageTotal}},
		"an upstream local reply": {resp: func() *upstream.Response {
			return &upstream.Response{
				StatusCode: http.StatusServiceUnavailable,
				Header:     http.Header{"Content-Type": {"text/plain"}, "Content-Length": {strconv.Itoa(len(connectFailure))}},
				Body:       io.NopCloser(strings.NewReader(connectFailure)),
				Local:      &upstream.Error{Kind: upstream.KindConnectFailure},
			}
		}},
	} {
		t.Run(name, func(t *testing.T) {
			p := &fakeProcessor{effects: map[routing.Phase][]*routing.Effect{
				routing.PhaseResponseBody: {{Body: &routing.BodyMutation{Body: []byte("translated")}}},
			}}
			rec := httptest.NewRecorder()
			newTestHandler(t, p, u).ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("{}")))
			want := map[string]string{"a walker error": "Gateway Timeout", "an upstream local reply": connectFailure}[name]
			if rec.Body.String() != want || rec.Header().Get("Content-Type") != "text/plain" {
				t.Fatalf("response = %d %q %v, want the local reply as it is", rec.Code, rec.Body.String(), rec.Header())
			}
			if model := rec.Header().Values("X-Vsr-Selected-Model"); len(model) != 1 || model[0] != "the-model" {
				t.Fatalf("the local reply names the model %q", model)
			}
			if len(p.headers) != 1 || len(p.bodies) != 1 {
				t.Fatalf("phases saw %d header sets and %d bodies, want the request's only", len(p.headers), len(p.bodies))
			}
			var local *routing.LocalReply
			if len(p.closed) != 1 || !errors.As(p.closed[0], &local) || *local != closes[name] {
				t.Fatalf("session closed with %v, want one end with the local reply %+v", p.closed, closes[name])
			}
		})
	}
}

func TestHandlerAnswersRoutingFailuresWith500(t *testing.T) {
	p := &fakeProcessor{planFail: errors.New("boom")}
	u := &fakeUpstream{resp: okUpstream("unused", http.Header{})}
	rec := httptest.NewRecorder()
	newTestHandler(t, p, u).ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("{}")))
	if rec.Code != 500 || !strings.Contains(rec.Body.String(), `"code":"routing_error"`) || len(u.got) != 0 {
		t.Fatalf("response = %d %q", rec.Code, rec.Body.String())
	}
}

func TestHandlerRejectsOversizedBodies(t *testing.T) {
	p := &fakeProcessor{}
	u := &fakeUpstream{resp: okUpstream("unused", http.Header{})}
	h, err := NewHandler(Options{
		Serving:             Static(Serving{Engine: routing.NewEngine(p, routing.DefaultOptions), Upstream: u}),
		MaxRequestBodyBytes: 3,
	})
	if err != nil {
		t.Fatal(err)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("four")))
	if rec.Code != http.StatusRequestEntityTooLarge || len(p.headers) != 0 {
		t.Fatalf("response = %d", rec.Code)
	}
}

func TestHandlerRejectsUnreadableBodies(t *testing.T) {
	tests := []struct {
		name     string
		readErr  error
		canceled bool
	}{
		{name: "unexpected EOF", readErr: io.ErrUnexpectedEOF},
		{name: "I/O error", readErr: errors.New("body reader failed")},
		{name: "disconnected client", readErr: context.Canceled, canceled: true},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			p, u := &fakeProcessor{}, &fakeUpstream{}
			h := newTestHandler(t, p, u)
			var records []AccessRecord
			h.opts.AccessLog = func(r AccessRecord) { records = append(records, r) }
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
			req.Header.Set("X-Request-ID", "unreadable-body")
			req.Body = io.NopCloser(io.MultiReader(
				strings.NewReader(`{"model":`), iotest.ErrReader(test.readErr),
			))
			rec := httptest.NewRecorder()
			var writer http.ResponseWriter = rec
			if test.canceled {
				ctx, cancel := context.WithCancel(req.Context())
				cancel()
				req = req.WithContext(ctx)
				writer = &disconnectedResponseWriter{ResponseWriter: rec}
			}
			h.ServeHTTP(writer, req)

			if len(records) != 1 {
				t.Fatalf("access records = %d, want 1", len(records))
			}
			if record := records[0]; record.Status != http.StatusBadRequest ||
				record.RequestID != "unreadable-body" || record.BytesSent != int64(rec.Body.Len()) {
				t.Errorf("access record = %+v, response bytes = %d", record, rec.Body.Len())
			}
			if len(p.models) != 0 || len(u.got) != 0 {
				t.Error("an unreadable body reached routing or the upstream")
			}
			if test.canceled {
				if rec.Code != http.StatusBadRequest || rec.Body.Len() != 0 {
					t.Fatalf("disconnected response = %d %q", rec.Code, rec.Body.String())
				}
				return
			}
			assertInvalidRequestBodyResponse(t, rec.Code, rec.Header(), rec.Body.Bytes())
		})
	}
}

type disconnectedResponseWriter struct {
	http.ResponseWriter
}

func (*disconnectedResponseWriter) Write([]byte) (int, error) {
	return 0, io.ErrClosedPipe
}

func TestHandlerRejectsMalformedChunkedBodyOverHTTP(t *testing.T) {
	p, u := &fakeProcessor{}, &fakeUpstream{}
	h := newTestHandler(t, p, u)
	records := make(chan AccessRecord, 1)
	h.opts.AccessLog = func(r AccessRecord) { records <- r }
	server := httptest.NewServer(h)
	defer server.Close()
	conn, err := net.DialTimeout("tcp", server.Listener.Addr().String(), 5*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	if err = conn.SetDeadline(time.Now().Add(5 * time.Second)); err != nil {
		t.Fatal(err)
	}
	// Deliver part of the body, then an invalid chunk size while the client
	// remains connected to receive the gateway's error response.
	prefix := `{"model":`
	_, err = fmt.Fprintf(conn, "POST /v1/chat/completions HTTP/1.1\r\n"+
		"Host: localhost\r\nTransfer-Encoding: chunked\r\n"+
		"X-Request-ID: malformed-chunk\r\nConnection: close\r\n\r\n"+
		"%x\r\n%s\r\nnot-hex\r\n", len(prefix), prefix)
	if err != nil {
		t.Fatal(err)
	}
	resp, err := http.ReadResponse(bufio.NewReader(conn), &http.Request{Method: http.MethodPost})
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	assertInvalidRequestBodyResponse(t, resp.StatusCode, resp.Header, body)
	select {
	case record := <-records:
		if record.Status != http.StatusBadRequest || record.RequestID != "malformed-chunk" ||
			record.BytesSent != int64(len(body)) {
			t.Fatalf("access record = %+v, response bytes = %d", record, len(body))
		}
	case <-time.After(5 * time.Second):
		t.Fatal("missing access record")
	}
	if len(p.models) != 0 || len(u.got) != 0 {
		t.Fatal("a malformed chunked body reached routing or the upstream")
	}
}

func assertInvalidRequestBodyResponse(t *testing.T, status int, header http.Header, body []byte) {
	t.Helper()
	if status != http.StatusBadRequest || header.Get("Content-Type") != "application/json" {
		t.Fatalf("response = %d %q %s", status, header.Get("Content-Type"), body)
	}
	var response struct {
		Error struct {
			Code    string `json:"code"`
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &response); err != nil {
		t.Fatal(err)
	}
	if response.Error.Code != "invalid_request_body" || response.Error.Type != "invalid_request_error" ||
		response.Error.Message != "The request body could not be read." {
		t.Fatalf("error response = %s", body)
	}
}

func TestHandlerFinishesWithTheClientCancellation(t *testing.T) {
	p := &fakeProcessor{effects: map[routing.Phase][]*routing.Effect{
		routing.PhaseResponseHeaders: {{ResponseBodyMode: routing.BodyModeStreamed}},
	}}
	ctx, cancel := context.WithCancel(context.Background())
	pr, pw := io.Pipe()
	u := &fakeUpstream{resp: func() *upstream.Response {
		go func() {
			_, _ = pw.Write([]byte("data: one\n\n"))
			cancel()
		}()
		return &upstream.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"text/event-stream"}}, Body: pr}
	}}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("{}")).WithContext(ctx)
	go func() {
		<-ctx.Done()
		_ = pw.CloseWithError(context.Canceled)
	}()
	rec := httptest.NewRecorder()
	newTestHandler(t, p, u).ServeHTTP(rec, req)
	if len(p.closed) != 1 || !errors.Is(p.closed[0], context.Canceled) {
		t.Fatalf("the request must finish with the cancellation, got %v", p.closed)
	}
}

func TestHandlerAnswersProbesWithoutRouting(t *testing.T) {
	p := &fakeProcessor{}
	u := &fakeUpstream{resp: okUpstream("unused", http.Header{})}
	ready := false
	h, err := NewHandler(Options{
		Serving: Static(Serving{Engine: routing.NewEngine(p, routing.DefaultOptions), Upstream: u, APIKeys: []string{"k"}}),
		Ready:   func() bool { return ready },
	})
	if err != nil {
		t.Fatal(err)
	}
	probe := func(path string) int {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, path, nil))
		return rec.Code
	}
	if probe(HealthPath) != 200 || probe(ReadyPath) != 503 {
		t.Fatal("health must pass and readiness wait for the routing core")
	}
	ready = true
	if probe(ReadyPath) != 200 || len(p.headers) != 0 {
		t.Fatalf("probes must not need API keys or reach the engine, engine saw %d", len(p.headers))
	}
}

func TestHandlerWritesAnAccessRecord(t *testing.T) {
	p := &fakeProcessor{}
	u := &fakeUpstream{resp: func() *upstream.Response {
		return &upstream.Response{
			StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader("hello")),
			Endpoint: upstream.EndpointSpec{Host: "192.0.2.10", Port: 8000},
		}
	}}
	var records []AccessRecord
	h, err := NewHandler(Options{
		Serving:   Static(Serving{Engine: routing.NewEngine(p, routing.DefaultOptions), Upstream: u}),
		AccessLog: func(r AccessRecord) { records = append(records, r) },
	})
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("ping"))
	req.Header.Set("User-Agent", "client/1")
	h.ServeHTTP(httptest.NewRecorder(), req)
	if len(records) != 1 {
		t.Fatalf("records = %d", len(records))
	}
	r := records[0]
	if r.Status != 200 || r.BytesSent != 5 || r.BytesReceived != 4 || r.UpstreamHost != "192.0.2.10:8000" ||
		r.UserAgent != "client/1" || len(r.RequestID) != 36 || r.Method != "POST" || r.Path != "/v1/chat/completions" {
		t.Fatalf("record = %+v", r)
	}
}

// A 200 with Content-Length: 0 and no body must not be treated as a bodyless
// response: the response-body phase still has to validate the completion and
// reject a missing body. Otherwise the gateway forwards an empty 200 that
// clients count as a successful inference. See issue #7328.
func TestHandlerRejectsAZeroLengthCompletion(t *testing.T) {
	const invalid = "The selected model returned an invalid response"
	for name, header := range map[string]http.Header{
		"content-length zero": {"Content-Length": {"0"}, "Content-Type": {"application/json"}},
		"no framing":          {"Content-Type": {"application/json"}},
		"empty chunked body":  {"Transfer-Encoding": {"chunked"}, "Content-Type": {"application/json"}},
	} {
		t.Run(name, func(t *testing.T) {
			// The processor models the real router's response-body validation:
			// an empty completion yields a structured 502 immediate response.
			p := &fakeProcessor{effects: map[routing.Phase][]*routing.Effect{
				routing.PhaseResponseBody: {{Immediate: &routing.ImmediateResponse{
					Status: http.StatusBadGateway, Body: []byte(invalid),
				}}},
			}}
			u := &fakeUpstream{resp: func() *upstream.Response {
				return &upstream.Response{
					StatusCode: 200, Header: header.Clone(),
					Body: io.NopCloser(strings.NewReader("")),
				}
			}}
			rec := httptest.NewRecorder()
			newTestHandler(t, p, u).ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader("{}")))
			if rec.Code != http.StatusBadGateway || rec.Body.String() != invalid {
				t.Fatalf("response = %d %q, want 502 %q", rec.Code, rec.Body.String(), invalid)
			}
			// The response-body phase must have been reached with the empty body.
			if len(p.headers) < 2 {
				t.Fatalf("phases saw %d header sets, want the response headers phase too", len(p.headers))
			}
		})
	}
}

// HEAD, 204 and 304 legitimately have no body and must keep bypassing the
// response-body phase even when a Content-Length header is present.
func TestHandlerKeepsBodylessResponsesBodyless(t *testing.T) {
	for name, tc := range map[string]struct {
		method string
		resp   *upstream.Response
	}{
		"HEAD": {
			method: http.MethodHead,
			resp:   &upstream.Response{StatusCode: 200, Header: http.Header{"Content-Length": {"0"}}, Body: io.NopCloser(strings.NewReader(""))},
		},
		"204": {
			method: http.MethodPost,
			resp:   &upstream.Response{StatusCode: 204, Header: http.Header{"Content-Length": {"0"}}, Body: io.NopCloser(strings.NewReader(""))},
		},
		"304": {
			method: http.MethodPost,
			resp:   &upstream.Response{StatusCode: 304, Header: http.Header{"Content-Length": {"0"}}, Body: io.NopCloser(strings.NewReader(""))},
		},
	} {
		t.Run(name, func(t *testing.T) {
			p := &fakeProcessor{effects: map[routing.Phase][]*routing.Effect{
				routing.PhaseResponseBody: {{Immediate: &routing.ImmediateResponse{Status: 599, Body: []byte("body phase ran")}}},
			}}
			u := &fakeUpstream{resp: func() *upstream.Response { return tc.resp }}
			rec := httptest.NewRecorder()
			req := httptest.NewRequest(tc.method, "/v1/chat/completions", strings.NewReader("{}"))
			newTestHandler(t, p, u).ServeHTTP(rec, req)
			if rec.Code == 599 || rec.Body.String() == "body phase ran" {
				t.Fatalf("bodyless response entered the body phase: %d %q", rec.Code, rec.Body.String())
			}
		})
	}
}

// bodylessWriteWatcher records every body write a handler attempts, so a test
// can tell "stopped at the status" apart from "wrote and was refused". A
// ResponseRecorder keeps the status written before a refused write, so the
// status and body alone cannot distinguish the two. See issue #7899.
type bodylessWriteWatcher struct {
	*httptest.ResponseRecorder
	writes int
	err    error
}

func (w *bodylessWriteWatcher) Write(p []byte) (int, error) {
	w.writes++
	n, err := w.ResponseRecorder.Write(p)
	if err != nil && w.err == nil {
		w.err = err
	}
	return n, err
}

// A bodyless upstream status must reach the client as itself, with the handler
// stopping at the status. Go refuses a write after 204 or 304, so a handler
// that writes the empty body anyway ends the exchange as a failure after the
// headers went out and aborts the stream instead of answering. See #7899.
func TestHandlerDeliversABodylessStatusAsItself(t *testing.T) {
	for name, tc := range map[string]struct {
		method string
		status int
	}{
		"204": {method: http.MethodPost, status: http.StatusNoContent},
		"304": {method: http.MethodPost, status: http.StatusNotModified},
	} {
		t.Run(name, func(t *testing.T) {
			p := &fakeProcessor{}
			u := &fakeUpstream{resp: func() *upstream.Response {
				return &upstream.Response{
					StatusCode: tc.status,
					Header:     http.Header{"Content-Length": {"0"}},
					Body:       io.NopCloser(strings.NewReader("")),
				}
			}}
			rec := &bodylessWriteWatcher{ResponseRecorder: httptest.NewRecorder()}
			req := httptest.NewRequest(tc.method, "/v1/chat/completions", strings.NewReader("{}"))
			// ServeHTTP panics with http.ErrAbortHandler when the exchange fails
			// after the headers went out, which is the regression this pins.
			newTestHandler(t, p, u).ServeHTTP(rec, req)

			if rec.Code != tc.status {
				t.Fatalf("status = %d, want %d", rec.Code, tc.status)
			}
			if got := rec.Body.String(); got != "" {
				t.Fatalf("body = %q, want no body", got)
			}
			// The handler must not attempt a body write at all: a write here is
			// refused by Go and is what aborted the exchange before the fix.
			if rec.writes != 0 || rec.err != nil {
				t.Fatalf("bodyless status attempted %d body write(s), err = %v; want none", rec.writes, rec.err)
			}
		})
	}
}
