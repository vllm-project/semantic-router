package extproc

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/masking"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

func maskingRegistryConfig(t *testing.T) *config.RouterConfig {
	t.Helper()
	dir := t.TempDir()
	key := filepath.Join(dir, "key")
	if err := os.WriteFile(key, bytes.Repeat([]byte{7}, 32), 0o600); err != nil {
		t.Fatal(err)
	}
	return &config.RouterConfig{MaskingIdentity: config.MaskingIdentityConfig{Namespaces: map[string]config.MaskingIdentityNamespace{
		"local": {
			KeyFile:  key,
			Scope:    config.MaskingIdentityScope,
			Registry: config.MaskingRegistryConfig{Backend: "file", Path: filepath.Join(dir, "registry.log")},
		},
	}}}
}

func maskingRegistryRouter(t *testing.T, cfg *config.RouterConfig) *OpenAIRouter {
	t.Helper()
	identities, err := openMaskingIdentities(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return &OpenAIRouter{Config: cfg, maskingIdentities: identities}
}

func registryMaskingDecision() *config.Decision {
	return &config.Decision{Plugins: []config.DecisionPlugin{{
		Type: config.DecisionPluginMasking,
		Configuration: config.MustStructuredPayload(map[string]interface{}{
			"enabled": true, "signal": maskingRule, "identity_namespace": "local",
		}),
	}}}
}

func dispatchRegistryMasking(t *testing.T, router *OpenAIRouter, principal, text string) string {
	t.Helper()
	body := `{"model":"m","max_tokens":64,"messages":[{"role":"user","content":"` + text + `"}]}`
	ctx := newMaskingContextOf(t, router, llmprotocol.OpenAIChatV1, registryMaskingDecision(), body)
	ctx.AuthenticatedPrincipal = principal
	dispatched, err := finalizeMaskingDispatch(router, ctx)
	if err != nil {
		t.Fatalf("finalize: %v", err)
	}
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, dispatched)
	if err != nil {
		t.Fatalf("dispatched bytes are not a Chat request: %v", err)
	}
	return request.Messages[0].Content[0].Text
}

// A value keeps its placeholder in a later request, also when an echo of the
// placeholder comes before the value, as in a compacted history, and another
// principal's values are numbered apart.
func TestMaskingRegistryKeepsPlaceholdersAcrossRequests(t *testing.T) {
	router := maskingRegistryRouter(t, maskingRegistryConfig(t))
	useMaskingDetector(t, &stubPIIDetector{values: []string{"alice@example.com", "bob@example.com"}})

	if got := dispatchRegistryMasking(t, router, "", "write alice@example.com"); got != "write [EMAIL_ADDRESS_0]" {
		t.Fatalf("first request = %q", got)
	}
	got := dispatchRegistryMasking(t, router, "", "earlier [EMAIL_ADDRESS_0], now bob@example.com and alice@example.com")
	if want := "earlier [EMAIL_ADDRESS_0], now [EMAIL_ADDRESS_1] and [EMAIL_ADDRESS_0]"; got != want {
		t.Fatalf("second request = %q, want %q", got, want)
	}
	if got := dispatchRegistryMasking(t, router, "user-b", "bob@example.com"); got != "[EMAIL_ADDRESS_0]" {
		t.Fatalf("another principal = %q", got)
	}
	if got := dispatchRegistryMasking(t, router, "", "bob@example.com"); got != "[EMAIL_ADDRESS_1]" {
		t.Fatalf("installation scope after another principal = %q", got)
	}
}

func TestMaskingRegistryFailsClosedWithoutNamespace(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	useMaskingDetector(t, &stubPIIDetector{values: []string{maskingRawEmail}})
	ctx := newMaskingContext(t, router, llmprotocol.OpenAIChatV1, registryMaskingDecision())
	generation := ctx.SemanticRequest.Generation
	_, err := finalizeMaskingDispatch(router, ctx)
	assertMaskingFailsClosed(t, router, ctx, err, generation)
}

func TestOpenMaskingIdentitiesRefusesAMissingKey(t *testing.T) {
	cfg := maskingRegistryConfig(t)
	ns := cfg.MaskingIdentity.Namespaces["local"]
	if err := os.Remove(ns.KeyFile); err != nil {
		t.Fatal(err)
	}
	if _, err := openMaskingIdentities(cfg); err == nil || !strings.Contains(err.Error(), "namespaces.local") {
		t.Fatalf("open = %v", err)
	}
}

const looperMaskingRegistryConfig = `version: v0.5
listeners:
  - {name: http-8899, address: 0.0.0.0, port: 8899, timeout: 30s}
providers:
  defaults: {model: panel}
  models:
    - name: panel
      provider_model_id: panel
      api_format: openai
      backend_refs: [{name: fake-panel, endpoint: %q, protocol: http, provider: vllm}]
    - name: judge
      provider_model_id: judge
      api_format: openai
      backend_refs: [{name: fake-judge, endpoint: %q, protocol: http, provider: vllm}]
recipes:
  - name: default
    signals:
      keywords:
        - {name: corp_email, operator: OR, method: regex, keywords: ['[a-z]+@corp\.com']}
        - {name: single_turn, operator: OR, keywords: ["SINGLE_TURN"]}
    decisions:
      - name: single_route
        priority: 20
        rules: {operator: AND, conditions: [{type: keyword, name: single_turn}]}
        modelRefs: [{model: panel}]
        plugins:
          - type: masking
            configuration: {enabled: true, rules: [{type: keyword, name: corp_email}], identity_namespace: local}
      - name: fusion_route
        priority: 10
        rules: {operator: AND, conditions: []}
        modelRefs: [{model: panel}]
        algorithm:
          type: fusion
          on_error: fail
          fusion: {model: judge, analysis_models: [panel], analysis_mode: one_call, max_concurrent: 1, min_successful_responses: 1}
        plugins:
          - type: masking
            configuration: {enabled: true, rules: [{type: keyword, name: corp_email}], identity_namespace: local}
global:
  services:
    masking_identity:
      namespaces:
        local:
          key_file: %q
          scope: principal_or_installation
          session_scope: %t
          registry: {backend: file, path: %q}
  integrations:
    looper:
      timeout_seconds: 30
      streaming: {enabled: true}
`

func newLooperMaskingHarness(t *testing.T, sessionScope bool) *looperHarness {
	t.Helper()
	backend := &looperBackend{}
	server := httptest.NewServer(backend)
	t.Cleanup(server.Close)

	dir := t.TempDir()
	keyPath := filepath.Join(dir, "key")
	if err := os.WriteFile(keyPath, bytes.Repeat([]byte{9}, 32), 0o600); err != nil {
		t.Fatal(err)
	}
	endpoint := strings.TrimPrefix(server.URL, "http://")
	cfgYAML := fmt.Sprintf(looperMaskingRegistryConfig, endpoint, endpoint, keyPath, sessionScope, filepath.Join(dir, "registry.log"))
	cfg, err := config.ParseYAMLBytes([]byte(cfgYAML))
	if err != nil {
		t.Fatalf("parse looper masking config: %v", err)
	}
	router := newLooperRouter(t, cfg)
	return &looperHarness{router: router, backend: backend, set: router.upstreamSet()}
}

func serveLooperMasking(
	t *testing.T,
	h *looperHarness,
	engine routing.Engine,
	tenant, user, sessionID string,
	stream bool,
	role, prompt string,
) (int, []looperCall) {
	t.Helper()
	header := routing.Header{
		{Name: ":method", Value: "POST"},
		{Name: ":path", Value: "/v1/chat/completions"},
		{Name: ":authority", Value: "router"},
		{Name: ":scheme", Value: "http"},
		{Name: "content-type", Value: "application/json"},
	}
	if tenant != "" {
		header = append(header, routing.HeaderField{Name: headers.AuthzTenantID, Value: tenant})
	}
	if user != "" {
		header = append(header, routing.HeaderField{Name: headers.AuthzUserID, Value: user})
	}
	if sessionID != "" {
		header = append(header, routing.HeaderField{Name: headers.XSessionID, Value: sessionID})
	}
	body, err := json.Marshal(map[string]any{
		"model":    "vllm-sr/auto",
		"stream":   stream,
		"messages": []map[string]string{{"role": role, "content": prompt}},
	})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	plan, err := engine.Plan(ctx, &routing.Request{Header: header, Body: body})
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	defer plan.Finish(nil)
	answer := plan.Immediate
	if answer == nil {
		answer = h.send(t, ctx, engine, plan)
	}
	h.backend.mu.Lock()
	calls := append([]looperCall(nil), h.backend.calls...)
	h.backend.calls = nil
	h.backend.mu.Unlock()
	return answer.Status, calls
}

func findMaskingCall(t *testing.T, calls []looperCall, model string) looperCall {
	t.Helper()
	for _, call := range calls {
		if call.Model == model {
			return call
		}
	}
	t.Fatalf("missing backend call to %q in %+v", model, calls)
	return looperCall{}
}

func assertMaskedStageCall(t *testing.T, call looperCall, wantStream bool, wantText string, forbidden ...string) {
	t.Helper()
	var payload struct {
		Stream bool `json:"stream"`
	}
	if err := json.Unmarshal(call.Body, &payload); err != nil {
		t.Fatalf("%s call invalid JSON: %v", call.Model, err)
	}
	if payload.Stream != wantStream {
		t.Fatalf("%s call stream = %t, want %t", call.Model, payload.Stream, wantStream)
	}
	body := string(call.Body)
	for _, raw := range forbidden {
		if strings.Contains(body, raw) {
			t.Fatalf("%s call leaked raw value %q: %s", call.Model, raw, body)
		}
	}
	if !strings.Contains(body, wantText) {
		t.Fatalf("%s call missing %q: %s", call.Model, wantText, body)
	}
}

func TestMaskingRegistryLooperPrincipalIsolationAndCrossStageConsistency(t *testing.T) {
	for _, adapter := range []string{"extproc", "sessions"} {
		for _, stream := range []bool{false, true} {
			mode := "buffered"
			if stream {
				mode = "streaming"
			}
			t.Run(adapter+"/"+mode, func(t *testing.T) {
				h := newLooperMaskingHarness(t, false)
				engine := looperAdapters[adapter](h.router)

				status, bobCalls := serveLooperMasking(t, h, engine, "t-bob", "bob", "", stream, "user", "reach bob@corp.com")
				if status != http.StatusOK {
					t.Fatalf("bob status = %d, want 200", status)
				}
				assertMaskedStageCall(t, findMaskingCall(t, bobCalls, "panel"), false, "reach [CORP_EMAIL_0]", "bob@corp.com")
				assertMaskedStageCall(t, findMaskingCall(t, bobCalls, "judge"), stream, "reach [CORP_EMAIL_0]", "bob@corp.com")

				status, aliceCalls := serveLooperMasking(t, h, engine, "t-alice", "alice", "", stream, "user", "reach alice@corp.com")
				if status != http.StatusOK {
					t.Fatalf("alice status = %d, want 200", status)
				}
				assertMaskedStageCall(t, findMaskingCall(t, aliceCalls, "panel"), false, "reach [CORP_EMAIL_0]", "alice@corp.com")
				assertMaskedStageCall(t, findMaskingCall(t, aliceCalls, "judge"), stream, "reach [CORP_EMAIL_0]", "alice@corp.com")
			})
		}
	}
}

func TestMaskingRegistryLooperSessionScopeCrossTurnConsistency(t *testing.T) {
	for _, adapter := range []string{"extproc", "sessions"} {
		t.Run(adapter, func(t *testing.T) {
			h := newLooperMaskingHarness(t, true)
			engine := looperAdapters[adapter](h.router)

			status, turn1Calls := serveLooperMasking(t, h, engine, "t-alice", "alice", "sess-1", false, "user", "SINGLE_TURN primary alice@corp.com then bob@corp.com")
			if status != http.StatusOK || len(turn1Calls) != 1 {
				t.Fatalf("turn1 status=%d calls=%d, want 200 and 1", status, len(turn1Calls))
			}
			assertMaskedStageCall(t, turn1Calls[0], false, "primary [CORP_EMAIL_0] then [CORP_EMAIL_1]", "alice@corp.com", "bob@corp.com")

			for _, tc := range []struct {
				name   string
				stream bool
			}{
				{name: "buffered", stream: false},
				{name: "streaming", stream: true},
			} {
				t.Run(tc.name, func(t *testing.T) {
					status, calls := serveLooperMasking(t, h, engine, "t-alice", "alice", "sess-1", tc.stream, "user", "compare bob@corp.com before alice@corp.com")
					if status != http.StatusOK {
						t.Fatalf("%s status = %d, want 200", tc.name, status)
					}
					assertMaskedStageCall(t, findMaskingCall(t, calls, "panel"), false, "compare [CORP_EMAIL_1] before [CORP_EMAIL_0]", "alice@corp.com", "bob@corp.com")
					assertMaskedStageCall(t, findMaskingCall(t, calls, "judge"), tc.stream, "compare [CORP_EMAIL_1] before [CORP_EMAIL_0]", "alice@corp.com", "bob@corp.com")
				})
			}
		})
	}
}

func TestMaskingRegistryLooperSessionScopeFailsClosedWithoutSessionID(t *testing.T) {
	for _, adapter := range []string{"extproc", "sessions"} {
		for _, tc := range []struct {
			name       string
			stream     bool
			wantStatus int
		}{
			{name: "buffered", stream: false, wantStatus: http.StatusServiceUnavailable},
			{name: "streaming", stream: true, wantStatus: http.StatusBadGateway},
		} {
			t.Run(adapter+"/"+tc.name, func(t *testing.T) {
				h := newLooperMaskingHarness(t, true)
				engine := looperAdapters[adapter](h.router)
				// Without session/user/request-id headers or user/system text,
				// the parent has an empty SessionID while SessionCaller still
				// mints a hop x-request-id; the hop must fail closed instead of
				// deriving a hop-local session.
				status, calls := serveLooperMasking(t, h, engine, "", "", "", tc.stream, "assistant", "check alice@corp.com")
				if status != tc.wantStatus {
					t.Fatalf("status = %d, want %d", status, tc.wantStatus)
				}
				if len(calls) != 0 {
					t.Fatalf("expected zero backend calls when parent SessionID is empty, got %+v", calls)
				}
			})
		}
	}
}

func TestRequestMaskingScopePreservesPreSeededScope(t *testing.T) {
	preseeded := masking.Scope{
		Principal:   `["t-pre","pre-user"]`,
		RootSession: "pre-session",
	}
	reqCtx := &RequestContext{
		TraceContext:           masking.WithRequestScope(t.Context(), preseeded),
		Headers:                map[string]string{headers.AuthzTenantID: "t-other"},
		AuthenticatedPrincipal: "other-user",
		SessionID:              "other-session",
	}
	if got := requestMaskingScope(reqCtx); got != preseeded {
		t.Fatalf("requestMaskingScope = %+v, want pre-seeded %+v", got, preseeded)
	}
	if got, ok := masking.RequestScope(reqCtx.TraceContext); !ok || got != preseeded {
		t.Fatalf("TraceContext scope = (%+v, %t), want (%+v, true)", got, ok, preseeded)
	}
}
