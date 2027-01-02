package gatewayparity

import (
	"context"
	"crypto/rand"
	"fmt"
	"io"
	"maps"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/extproc"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/gateway"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// A decision with two candidates and cross-model fallback on 5xx. Envoy mode
// falls back in the router's response phase; the native gateway runs the same
// policy in the upstream layer.
const fallbackConfig = `
version: v0.5
listeners:
  - name: http-8899
    address: 0.0.0.0
    port: 8899
    timeout: 30s
providers:
  defaults:
    model: primary-model
  models:
    - name: primary-model
      provider_model_id: primary-model
      api_format: openai
      backend_refs:
        - name: primary
          endpoint: PRIMARY
          protocol: http
          provider: vllm
    - name: fallback-model
      provider_model_id: fallback-model
      api_format: openai
      backend_refs:
        - name: secondary
          endpoint: SECONDARY
          protocol: http
          provider: vllm
recipes:
  - name: default
    decisions:
      - name: default_route
        priority: 10
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: primary-model
            use_reasoning: false
          - model: fallback-model
            use_reasoning: false
        algorithm:
          type: static
    fallback:
      enabled: true
      max_attempts: 3
      retryable_status_codes: [502, 503, 504]
`

const fallbackRequest = `{"model":"vllm-sr/auto","messages":[{"role":"user","content":"Hello there."}]}`

// withFailover, after fallbackConfig, turns the session policy's failover on.
const withFailover = `
global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: {enabled: true, scope: session, session_policy: {enabled: true, failover: {enabled: true}}}
`

// scriptedBackend answers every request with one status, header and body, and
// counts the requests it saw.
type scriptedBackend struct {
	status int
	header map[string]string
	body   string
	hits   atomic.Int32
	// seen is the header of the last request.
	seen atomic.Pointer[http.Header]
}

func (b *scriptedBackend) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	b.hits.Add(1)
	header := r.Header.Clone()
	b.seen.Store(&header)
	_, _ = io.Copy(io.Discard, r.Body)
	w.Header().Set("Content-Type", "application/json")
	for name, value := range b.header {
		w.Header().Set(name, value)
	}
	w.WriteHeader(b.status)
	_, _ = io.WriteString(w, b.body)
}

func openAIError(message string) string {
	return `{"error":{"message":"` + message + `","type":"server_error","code":"unavailable"}}`
}

func chatCompletion(content string) string {
	return `{"id":"chatcmpl-1","object":"chat.completion","created":1,"model":"fallback-model",` +
		`"choices":[{"index":0,"message":{"role":"assistant","content":"` + content + `"},"finish_reason":"stop"}],` +
		`"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`
}

// fallbackGateway serves fallbackConfig over two backends. native selects who
// runs the fallback chain.
func fallbackGateway(t *testing.T, primary, secondary *scriptedBackend, native bool) *httptest.Server {
	t.Helper()
	return gatewayOver(t, fallbackConfig, map[string]http.Handler{"PRIMARY": primary, "SECONDARY": secondary}, native)
}

// gatewayOver composes the routing core, the upstream layer and the frontend
// for configYAML, whose backend placeholders name the given handlers. native
// selects who runs the fallback chain.
func gatewayOver(t *testing.T, configYAML string, backends map[string]http.Handler, native bool) *httptest.Server {
	t.Helper()
	var placeholders []string
	for placeholder, handler := range backends {
		server := httptest.NewServer(handler)
		t.Cleanup(server.Close)
		placeholders = append(placeholders, placeholder, strings.TrimPrefix(server.URL, "http://"))
	}
	configYAML = strings.NewReplacer(placeholders...).Replace(configYAML)
	configPath := filepath.Join(t.TempDir(), "config.yaml")
	if err := os.WriteFile(configPath, []byte(configYAML), 0o600); err != nil {
		t.Fatal(err)
	}
	router, err := extproc.NewOpenAIRouter(configPath)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = router.Close() })
	set, err := upstream.Build(router.Config, upstream.Options{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = set.Close(ctx)
	})
	opts := routing.DefaultOptions
	opts.ExecutesFallback = native
	handler, err := gateway.NewHandler(gateway.Options{
		Serving:  gateway.Static(gateway.Serving{Engine: routing.NewEngine(extproc.NewRouterService(router), opts), Upstream: set}),
		Listener: "http-8899",
	})
	if err != nil {
		t.Fatal(err)
	}
	frontend := httptest.NewServer(handler)
	t.Cleanup(frontend.Close)
	return frontend
}

// answer is what a client can tell about a response: status, the headers the
// router sets (content type and the public x-vsr-* set) and body.
type answer struct {
	status int
	header map[string]string
	body   string
}

func (a answer) String() string { return fmt.Sprintf("%d %v %s", a.status, a.header, a.body) }

// clientTag is a header the client sends, to see which requests carry it.
const clientTag = "X-Client-Tag"

func postChat(t *testing.T, frontend *httptest.Server) answer {
	t.Helper()
	return postChatWithHeaders(t, frontend, nil)
}

func postChatWithHeaders(t *testing.T, frontend *httptest.Server, extra map[string]string) answer {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, frontend.URL+"/v1/chat/completions", strings.NewReader(fallbackRequest))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(clientTag, "from-the-client")
	for name, value := range extra {
		req.Header.Set(name, value)
	}
	resp, err := frontend.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	header := map[string]string{}
	for name, values := range resp.Header {
		name = strings.ToLower(name)
		if name == "content-type" || strings.HasPrefix(name, "x-vsr-") {
			header[name] = strings.Join(values, ",")
		}
	}
	// Every request gets a replay id of its own, so both modes must send one.
	if header[headers.RouterReplayID] != "" {
		header[headers.RouterReplayID] = "present"
	}
	return answer{status: resp.StatusCode, header: header, body: string(body)}
}

// A candidate's success reaches the client the same way in both modes, with
// the public set of any routed response. Envoy mode answers with an
// immediate response, which replaces the primary's response and its headers;
// the native gateway passes the candidate's response through the response
// phases.
func TestFallbackServesTheCandidateInBothModes(t *testing.T) {
	answers := map[bool]answer{}
	for _, native := range []bool{true, false} {
		primary := &scriptedBackend{status: http.StatusServiceUnavailable, body: openAIError("primary overloaded")}
		secondary := &scriptedBackend{status: http.StatusOK, body: chatCompletion("from the fallback model")}
		got := postChat(t, fallbackGateway(t, primary, secondary, native))

		if got.status != http.StatusOK || !strings.Contains(got.body, "from the fallback model") {
			t.Fatalf("native=%t: response = %s, want the fallback model's answer", native, got)
		}
		if got.header["x-vsr-selected-model"] != "fallback-model" || got.header["x-vsr-response-path"] != "fallback" {
			t.Fatalf("native=%t: headers = %v, want the serving model on the fallback path", native, got.header)
		}
		if got.header["x-vsr-selected-decision"] != "default_route" {
			t.Fatalf("native=%t: headers = %v, want the decision of a routed response", native, got.header)
		}
		if primary.hits.Load() != 1 || secondary.hits.Load() != 1 {
			t.Fatalf("native=%t: backend hits primary=%d secondary=%d, want one each",
				native, primary.hits.Load(), secondary.hits.Load())
		}
		// The primary's request is the client's in both modes. A native
		// candidate's request is built the same way, for its own route; Envoy
		// mode's response-phase fallback sends the candidate only the provider's
		// headers.
		primarySeen, candidateSeen := *primary.seen.Load(), *secondary.seen.Load()
		if primarySeen.Get(clientTag) != "from-the-client" || primarySeen.Get("X-Vsr-Route-Model") != "primary-model" {
			t.Fatalf("native=%t: the primary got %v, want the client's request", native, primarySeen)
		}
		wantCandidate := http.Header{}
		if native {
			wantCandidate.Set(clientTag, "from-the-client")
			wantCandidate.Set("X-Vsr-Route-Model", "fallback-model")
			wantCandidate.Set("X-Request-Id", primarySeen.Get("X-Request-Id"))
		}
		for _, name := range []string{clientTag, "X-Vsr-Route-Model", "X-Request-Id"} {
			if candidateSeen.Get(name) != wantCandidate.Get(name) {
				t.Fatalf("native=%t: the candidate got %s %q, want %q", native, name, candidateSeen.Get(name), wantCandidate.Get(name))
			}
		}
		answers[native] = got
	}
	native, envoy := answers[true], answers[false]
	if native.status != envoy.status || native.body != envoy.body || !maps.Equal(native.header, envoy.header) {
		t.Fatalf("answers differ:\nnative: %s\nenvoy:  %s", native, envoy)
	}
}

// Under the session policy's failover the primary is asked once more after a
// 500, in both modes, unless its reply says not to, or not soon.
func TestAFailoverAsksOnceMoreAfterA500InBothModes(t *testing.T) {
	configYAML := strings.Replace(fallbackConfig, "[502, 503, 504]", "[500, 502, 503, 504]", 1) + withFailover
	for _, tc := range []struct {
		says  map[string]string
		asked int32
		wait  time.Duration
	}{
		{nil, 2, 0},
		{map[string]string{"X-Should-Retry": "true", "Retry-After-Ms": "600"}, 2, 600 * time.Millisecond},
		{map[string]string{"X-Should-Retry": "false"}, 1, 0},
		{map[string]string{"Retry-After": "3"}, 1, 0},
	} {
		for _, native := range []bool{true, false} {
			primary := &scriptedBackend{status: http.StatusInternalServerError, header: tc.says, body: openAIError("failed")}
			secondary := &scriptedBackend{status: http.StatusOK, body: chatCompletion("from the fallback model")}
			frontend := gatewayOver(t, configYAML, map[string]http.Handler{"PRIMARY": primary, "SECONDARY": secondary}, native)
			started := time.Now()
			got := postChatWithHeaders(t, frontend, map[string]string{"x-claude-code-session-id": rand.Text()}) // a session of an earlier run keeps off the primary
			if got.status != http.StatusOK || primary.hits.Load() != tc.asked || secondary.hits.Load() != 1 || time.Since(started) < tc.wait {
				t.Fatalf("native=%t, %v: %s after %d primary and %d secondary calls in %v, want %d and 1 in at least %v",
					native, tc.says, got, primary.hits.Load(), secondary.hits.Load(), time.Since(started), tc.asked, tc.wait)
			}
		}
	}
}

func TestNativeFallbackDeadlineCoversProviderRetries(t *testing.T) {
	for _, tc := range []struct {
		name, total, perAttempt string
		primaryDelay            time.Duration
		retryAfter              bool
		maxCalls                int32
	}{
		{name: "remaining chain budget", total: "1s", perAttempt: "1s", primaryDelay: 350 * time.Millisecond, maxCalls: 2},
		{name: "candidate budget includes retry backoff", total: "3s", perAttempt: "650ms", retryAfter: true, maxCalls: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			configYAML := strings.NewReplacer(
				"    - name: fallback-model\n", "    - name: fallback-model\n      reliability:\n        retry_count: 2\n        retry_on: 5xx\n        retry_after_max: 2s\n",
				"      max_attempts: 3\n", "      max_attempts: 2\n      total_timeout: "+tc.total+"\n      per_attempt_timeout: "+tc.perAttempt+"\n",
			).Replace(fallbackConfig)
			primary := &scriptedBackend{status: http.StatusServiceUnavailable, body: openAIError("primary overloaded")}
			primaryHandler := http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				time.Sleep(tc.primaryDelay)
				primary.ServeHTTP(w, req)
			})
			var calls atomic.Int32
			secondary := http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				_, _ = io.Copy(io.Discard, req.Body)
				w.Header().Set("Content-Type", "application/json")
				if calls.Add(1) <= tc.maxCalls {
					if tc.retryAfter {
						w.Header().Set("Retry-After", "1")
					} else {
						select {
						case <-req.Context().Done():
							return
						case <-time.After(400 * time.Millisecond):
						}
					}
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = io.WriteString(w, openAIError("candidate overloaded"))
					return
				}
				_, _ = io.WriteString(w, chatCompletion("late candidate"))
			})
			got := postChat(t, gatewayOver(t, configYAML, map[string]http.Handler{"PRIMARY": primaryHandler, "SECONDARY": secondary}, true))
			if got.status != http.StatusGatewayTimeout || calls.Load() == 0 || calls.Load() > tc.maxCalls {
				t.Fatalf("response = %s after %d candidate calls, want HTTP 504 and at most %d calls", got, calls.Load(), tc.maxCalls)
			}
		})
	}
}

func TestNativeFallbackDispatchesBeforePrimaryErrorBodyFinishes(t *testing.T) {
	for _, tc := range []struct {
		name     string
		prefix   string
		failover bool
		status   int
		primary  int32 // how often the primary is asked
		total    string
	}{
		{"headers only", "", false, http.StatusServiceUnavailable, 1, "1s"},
		{"partial error body", `{"error":`, false, http.StatusServiceUnavailable, 1, "1s"},
		{"failover headers only", "", true, http.StatusGatewayTimeout, 1, "1s"},
		{"failover partial error body", `{"error":{"message":"timed out"`, true, http.StatusGatewayTimeout, 1, "1s"},
		{"failover after a retry of a 500", `{"error":{"message":"failed"`, true, http.StatusInternalServerError, 2, "3s"},
		{"failover after a retry", `{"error":{"message":"overloaded"`, true, http.StatusServiceUnavailable, 2, "3s"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			maxAttempts := "2"
			if tc.failover {
				maxAttempts = "3"
			}
			configYAML := strings.NewReplacer(
				"    - name: primary-model\n", "    - name: primary-model\n      reliability:\n        first_byte_timeout: 5s\n",
				"      max_attempts: 3\n", "      max_attempts: "+maxAttempts+"\n      total_timeout: "+tc.total+"\n      per_attempt_timeout: 500ms\n",
				"retryable_status_codes: [502, 503, 504]", "retryable_status_codes: [500, 502, 503, 504]",
			).Replace(fallbackConfig)
			if tc.failover {
				configYAML += withFailover
			}
			backupStarted := make(chan struct{})
			var primaryHits, secondaryHits atomic.Int32
			primary := http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				primaryHits.Add(1)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, tc.prefix)
				w.(http.Flusher).Flush()
				select {
				case <-backupStarted:
				case <-r.Context().Done():
				case <-time.After(2 * time.Second):
				}
			})
			secondary := http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				if secondaryHits.Add(1) == 1 {
					close(backupStarted)
				}
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = io.WriteString(w, `data: {"id":"chatcmpl-backup","object":"chat.completion.chunk","created":1,"model":"fallback-model","choices":[{"index":0,"delta":{"role":"assistant","content":"from backup"},"finish_reason":"stop"}]}`+"\n\ndata: [DONE]\n\n")
			})
			frontend := gatewayOver(t, configYAML, map[string]http.Handler{"PRIMARY": primary, "SECONDARY": secondary}, true)
			payload := strings.Replace(fallbackRequest, "{", `{"stream":true,`, 1)
			req, err := http.NewRequest(http.MethodPost, frontend.URL+"/v1/chat/completions", strings.NewReader(payload))
			if err != nil {
				t.Fatal(err)
			}
			req.Header.Set("Content-Type", "application/json")
			if tc.failover {
				req.Header.Set("x-claude-code-session-id", rand.Text()) // a session of an earlier run keeps off the primary
			}
			resp, err := frontend.Client().Do(req)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = resp.Body.Close() }()
			body, err := io.ReadAll(resp.Body)
			if err != nil || resp.StatusCode != http.StatusOK || !strings.Contains(string(body), "from backup") || !strings.Contains(string(body), "data: [DONE]") {
				t.Fatalf("status=%d primary=%d secondary=%d body=%q err=%v, want the backup stream",
					resp.StatusCode, primaryHits.Load(), secondaryHits.Load(), body, err)
			}
			if primaryHits.Load() != tc.primary || secondaryHits.Load() != 1 {
				t.Fatalf("hits primary=%d secondary=%d, want %d primary and 1 secondary call",
					primaryHits.Load(), secondaryHits.Load(), tc.primary)
			}
		})
	}
}

func TestNativeFallbackPreservesPrimaryBodyWhenNoRetryIsSent(t *testing.T) {
	configYAML := strings.Replace(fallbackConfig, "max_attempts: 3", "max_attempts: 1", 1)
	primary := &scriptedBackend{status: http.StatusServiceUnavailable, body: openAIError("primary diagnostic")}
	secondary := &scriptedBackend{status: http.StatusOK, body: chatCompletion("unused")}
	got := postChat(t, gatewayOver(t, configYAML, map[string]http.Handler{"PRIMARY": primary, "SECONDARY": secondary}, true))
	if got.status != http.StatusServiceUnavailable || !strings.Contains(got.body, "primary diagnostic") || secondary.hits.Load() != 0 {
		t.Fatalf("response = %s after %d backup calls, want the primary error", got, secondary.hits.Load())
	}
}

func TestNativeFallbackDeadlineBoundsFailedCandidateBody(t *testing.T) {
	for _, tc := range []struct {
		name                        string
		retryableStatus             int
		candidateStatus, wantStatus int
		wantFinalCalls              int32
	}{
		{"retryable 503", http.StatusServiceUnavailable, http.StatusServiceUnavailable, http.StatusOK, 1},
		{"non-retryable 400", http.StatusGatewayTimeout, http.StatusBadRequest, http.StatusBadRequest, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			configYAML := strings.NewReplacer(
				"recipes:\n", "    - name: final-model\n      provider_model_id: final-model\n      api_format: openai\n      backend_refs:\n        - name: final\n          endpoint: FINAL\n          protocol: http\n          provider: vllm\nrecipes:\n",
				"        algorithm:\n", "          - model: final-model\n            use_reasoning: false\n        algorithm:\n",
				"      max_attempts: 3\n", "      max_attempts: 3\n      total_timeout: 1500ms\n      per_attempt_timeout: 400ms\n",
				"retryable_status_codes: [502, 503, 504]", fmt.Sprintf("retryable_status_codes: [%d]", tc.retryableStatus),
			).Replace(fallbackConfig)
			primary := &scriptedBackend{status: tc.retryableStatus, body: openAIError("primary overloaded")}
			var candidateCalls atomic.Int32
			secondary := http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				candidateCalls.Add(1)
				_, _ = io.Copy(io.Discard, req.Body)
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.candidateStatus)
				_, _ = io.WriteString(w, `{"error":`)
				w.(http.Flusher).Flush()
				select {
				case <-req.Context().Done():
				case <-time.After(2 * time.Second):
				}
			})
			final := &scriptedBackend{status: http.StatusOK, body: chatCompletion("the next candidate succeeded")}
			got := postChat(t, gatewayOver(t, configYAML, map[string]http.Handler{
				"PRIMARY": primary, "SECONDARY": secondary, "FINAL": final,
			}, true))
			if got.status != tc.wantStatus || candidateCalls.Load() != 1 || final.hits.Load() != tc.wantFinalCalls {
				t.Fatalf("response = %s after %d stalled and %d final candidate calls, want HTTP %d with one stalled and %d final calls",
					got, candidateCalls.Load(), final.hits.Load(), tc.wantStatus, tc.wantFinalCalls)
			}
			if tc.wantFinalCalls > 0 && !strings.Contains(got.body, "the next candidate succeeded") {
				t.Fatalf("response = %s, want the final candidate's answer", got)
			}
		})
	}
}

func TestNativeFallbackDeadlineLeavesStartedStreamOpen(t *testing.T) {
	configYAML := strings.Replace(fallbackConfig, "      max_attempts: 3\n", "      max_attempts: 2\n      total_timeout: 650ms\n      per_attempt_timeout: 650ms\n", 1)
	primary := &scriptedBackend{status: http.StatusServiceUnavailable, body: openAIError("primary overloaded")}
	secondary := http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		_, _ = io.Copy(io.Discard, req.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: {\"id\":\"chatcmpl-fallback\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"fallback-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"start\"},\"finish_reason\":null}]}\n\n")
		w.(http.Flusher).Flush()
		select {
		case <-req.Context().Done():
			return
		case <-time.After(800 * time.Millisecond):
		}
		_, _ = io.WriteString(w, "data: {\"id\":\"chatcmpl-fallback\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"fallback-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"tail after deadline\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	})
	frontend := gatewayOver(t, configYAML, map[string]http.Handler{"PRIMARY": primary, "SECONDARY": secondary}, true)
	payload := strings.Replace(fallbackRequest, "{", `{"stream":true,`, 1)
	resp, err := frontend.Client().Post(frontend.URL+"/v1/chat/completions", "application/json", strings.NewReader(payload))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil || resp.StatusCode != http.StatusOK || !strings.Contains(string(body), "tail after deadline") || !strings.Contains(string(body), "data: [DONE]") {
		t.Fatalf("status=%d body=%s err=%v, want a complete stream beyond the fallback deadline", resp.StatusCode, body, err)
	}
}

// A primary that refuses connections gets Envoy's local reply. Envoy's
// ext_proc ends processing on its own local replies, so behind Envoy the
// client gets that reply and no candidate is tried. The native gateway's
// chain falls back on it: a deliberate difference, since a primary that is
// down is what fallback is for.
func TestARefusedPrimaryFallsBackOnlyInNativeMode(t *testing.T) {
	// The port stays reserved. Closing it lets another server bind the address,
	// and a real HTTP answer is not Envoy's local reply: the response-phase
	// fallback then calls the candidate.
	refused := resetListener(t)
	configYAML := strings.Replace(fallbackConfig, "PRIMARY", refused, 1)

	for _, native := range []bool{true, false} {
		secondary := &scriptedBackend{status: http.StatusOK, body: chatCompletion("from the fallback model")}
		got := postChat(t, gatewayOver(t, configYAML, map[string]http.Handler{"SECONDARY": secondary}, native))
		if native {
			if got.status != http.StatusOK || !strings.Contains(got.body, "from the fallback model") || secondary.hits.Load() != 1 {
				t.Fatalf("native: response = %s after %d candidate calls, want the candidate's answer", got, secondary.hits.Load())
			}
			continue
		}
		if got.status != http.StatusServiceUnavailable || got.header["content-type"] != "text/plain" ||
			!strings.HasPrefix(got.body, "upstream connect error or disconnect/reset before headers") {
			t.Fatalf("envoy: response = %s, want Envoy's local reply as it is", got)
		}
		if secondary.hits.Load() != 0 {
			t.Fatalf("envoy: the candidate got %d calls, want none", secondary.hits.Load())
		}
	}
}

// The gateway's own words for a call that no backend answered are Envoy's and name nobody.
// The header says which model it waited for.
func TestALocalReplyNamesItsModel(t *testing.T) {
	stalls := http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		<-r.Context().Done()
	})
	alone := strings.Replace(fallbackConfig, "          - model: fallback-model\n            use_reasoning: false\n", "", 1)
	for name, tc := range map[string]struct {
		config, says string
		status       int
	}{
		"a model that stalls": {
			strings.Replace(alone, "    - name: primary-model\n", "    - name: primary-model\n      reliability: {first_byte_timeout: 100ms, retry_count: 0}\n", 1),
			"upstream request timeout", http.StatusGatewayTimeout,
		},
		"a model that refuses the connection": {
			strings.Replace(alone, "PRIMARY", resetListener(t), 1),
			"upstream connect error or disconnect/reset before headers", http.StatusServiceUnavailable,
		},
	} {
		t.Run(name, func(t *testing.T) {
			got := postChat(t, gatewayOver(t, tc.config, map[string]http.Handler{"PRIMARY": stalls, "SECONDARY": stalls}, true))
			if got.status != tc.status || got.header["content-type"] != "text/plain" || !strings.HasPrefix(got.body, tc.says) {
				t.Fatalf("response = %s, want Envoy's local reply", got)
			}
			if got.header[headers.VSRSelectedModel] != "primary-model" || got.header[headers.VSRSelectedDecision] != "default_route" ||
				got.header[headers.VSRResponsePath] != headers.ResponsePathError || got.header[headers.RouterReplayID] == "" {
				t.Fatalf("header = %v, want the model, its decision and the record", got.header)
			}
		})
	}
}

// resetListener holds a loopback port and resets every connection, so the
// dial fails with Envoy's local reply and no other server can claim the port.
func resetListener(t *testing.T) string {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = listener.Close() })
	go func() {
		for {
			conn, err := listener.Accept()
			if err != nil {
				return
			}
			if tcp, ok := conn.(*net.TCPConn); ok {
				_ = tcp.SetLinger(0)
			}
			_ = conn.Close()
		}
	}()
	return listener.Addr().String()
}

// When every candidate fails, the client gets the last candidate's failure,
// and the chain still tried each candidate exactly once: the response phases
// did not fall back a second time behind the native gateway's chain.
func TestExhaustedFallbackReturnsTheLastFailureInBothModes(t *testing.T) {
	answers := map[bool]string{}
	for _, native := range []bool{true, false} {
		primary := &scriptedBackend{status: http.StatusServiceUnavailable, body: openAIError("primary overloaded")}
		secondary := &scriptedBackend{status: http.StatusBadGateway, body: openAIError("secondary bad gateway")}
		got := postChat(t, fallbackGateway(t, primary, secondary, native))

		if got.status != http.StatusBadGateway || !strings.Contains(got.body, "secondary bad gateway") {
			t.Fatalf("native=%t: response = %s, want the last candidate's failure", native, got)
		}
		if primary.hits.Load() != 1 || secondary.hits.Load() != 1 {
			t.Fatalf("native=%t: backend hits primary=%d secondary=%d, want one each",
				native, primary.hits.Load(), secondary.hits.Load())
		}
		answers[native] = got.String()
	}
	if answers[true] != answers[false] {
		t.Fatalf("client answers differ:\nnative: %s\nenvoy:  %s", answers[true], answers[false])
	}
}
