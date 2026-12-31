package extproc

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/configsnapshot"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerruntime"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/upstream"
)

// liveServer serves a harness's requests from a Server, so that a reload is
// what it is in production: another document through the configuration
// lifecycle.
type liveServer struct {
	server   *Server
	h        *servedModelHarness
	document string
	recipes  int
}

func serveLive(t *testing.T, h *servedModelHarness) *liveServer {
	t.Helper()
	path := filepath.Join(t.TempDir(), "config.yaml")
	require.NoError(t, os.WriteFile(path, []byte(h.document), 0o600))
	server, err := NewServer(path, 0, false, "", routerruntime.NewRegistry(nil), WithGatewayMode(config.GatewayStandalone),
		WithConfigParts(configsnapshot.PartBuilder{
			Component: configsnapshot.ComponentUpstream,
			Build: func(_ context.Context, candidate *configsnapshot.Snapshot, previous configsnapshot.Part) (configsnapshot.Part, error) {
				before, _ := previous.(*upstream.Set)
				return upstream.Build(candidate.Config(), upstream.Options{Previous: before})
			},
		}))
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, server.service.Close()) })
	live := &liveServer{server: server, h: h, document: h.document}
	live.follow()
	return live
}

// follow has the harness's next requests go to the generation that serves.
func (live *liveServer) follow() {
	opts := routing.DefaultOptions
	opts.ExecutesFallback = true
	live.h.router = live.server.GetRouter()
	live.h.engine, live.h.set = routing.NewEngine(live.h.router, opts), live.h.router.upstreamSet()
}

// reload serves the document after edits, or with one more recipe.
func (live *liveServer) reload(t *testing.T, edits ...func(string) string) {
	t.Helper()
	if len(edits) == 0 {
		live.recipes++
		name := fmt.Sprintf("another-%d", live.recipes)
		edits = append(edits, replacing(t, "\nentrypoints:\n", "\nentrypoints:\n  - {model_names: ["+name+"], recipe: "+name+"}\n"),
			replacing(t, "\nrecipes:\n", "\nrecipes:\n  - name: "+name+`
    signals:
      keywords:
        - {name: other, operator: OR, keywords: ["`+name+`"], case_sensitive: true}
    decisions:
      - {name: other, priority: 1, rules: {operator: AND, conditions: [{type: keyword, name: other}]}, modelRefs: [{model: chat-b}]}
      - {name: rest, priority: 0, rules: {operator: AND, conditions: []}, modelRefs: [{model: chat-b}]}
`))
	}
	for _, edit := range edits {
		live.document = edit(live.document)
	}
	cfg, err := config.ParseYAMLBytes([]byte(live.document))
	require.NoError(t, err)
	_, err = live.server.configManager().Apply(t.Context(), configsnapshot.Update{Origin: configsnapshot.Origin{Source: configsnapshot.SourceAPI}, Config: cfg})
	require.NoError(t, err)
	live.follow()
}

// A reload that leaves the backends alone does not send requests to one whose
// circuit breaker is open. One that changes them may have mended it.
func TestAReloadKeepsTheFallbacksCircuitBreakers(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b", "chat-a"), replacing(t, "  - name: agent\n",
		"  - name: agent\n    fallback: {enabled: true, max_attempts: 3, retryable_status_codes: [500], circuit_breaker: {consecutive_failures: 2, min_distinct_sessions: 1, cooldown_period: 1h}}\n"))
	live := serveLive(t, agent.h)
	answers := agent.h.backend.answer
	agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, body map[string]any) bool {
		if body["model"] != "chat-a" {
			w.WriteHeader(http.StatusInternalServerError)
			return true
		}
		return answers(w, r, body)
	}
	sessions := 0
	asked := func() []string {
		sessions++
		one := agent.beside()
		one.session = fmt.Sprintf("%s-%d", agent.session, sessions)
		return one.instruct(t, "WORK through the files").called
	}
	all, open := []string{"claude-a", "claude-b", "chat-a"}, []string{"claude-a", "chat-a"}
	require.Equal(t, all, asked())
	require.Equal(t, all, asked())
	require.Equal(t, open, asked())
	withoutARecipe := agent.h.router.FallbackOrchestrator.CircuitBreaker()
	live.reload(t)
	require.Equal(t, open, asked())
	require.Same(t, withoutARecipe, agent.h.router.FallbackOrchestrator.CircuitBreaker())
	live.reload(t, replacing(t, "cooldown_period: 1h", "cooldown_period: 2h"))
	require.Equal(t, all, asked(), "other settings have a breaker of their own")
	require.Equal(t, all, asked())
	require.Equal(t, open, asked())
	live.reload(t, replacing(t, "    - name: claude-b\n", "    - name: claude-b\n      reliability: {connect_timeout: 3s}\n"))
	require.Equal(t, all, asked(), "the backend is another one now")
}

// The same for a decision model that does not answer: the questions go on to
// its fallback at once.
func TestAReloadKeepsTheDecisionModelsCircuitBreaker(t *testing.T) {
	t.Setenv("REMOTE_DECISION_TEST_KEY", "fake-gateway-key")
	primary, backup := &fakeSystemOneGateway{}, &fakeSystemOneGateway{}
	primary.choice.Store("unavailable")
	backup.choice.Store("work")
	primaryServer, backupServer := httptest.NewServer(primary), httptest.NewServer(backup)
	t.Cleanup(primaryServer.Close)
	t.Cleanup(backupServer.Close)
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a"), replacing(t, "    decisions:\n      - name: work\n", `      systemone:
        - name: kind
          deployment: decider
          question: {type: choice, instructions: "Which kind of request is this?", choices: [{key: work, description: Work}, {key: talk, description: Talk}]}
    decisions:
      - name: asked
        priority: 100
        rules: {type: systemone, name: kind, label: work}
        modelRefs: [{model: claude-b}]
      - name: work
`), replacing(t, "global:\n", strings.NewReplacer("PRIMARY", primaryServer.URL, "BACKUP", backupServer.URL).Replace(`global:
  model_catalog:
    deployments:
      decider: &gateway
        provider: systemone
        schema: vllm-sr/4.0
        endpoint: PRIMARY/Unified/v1/systemone
        model: decider
        timeout_ms: 5000
        auth: {header: Ocp-Apim-Subscription-Key, prefix: "", api_key_env: REMOTE_DECISION_TEST_KEY}
        fallbacks: [backup]
      backup:
        <<: *gateway
        endpoint: BACKUP/Unified/v1/systemone
        fallbacks: []
`)))
	live := serveLive(t, agent.h)
	sessions := 0
	asked := func() int64 {
		sessions++
		one := agent.beside()
		one.session = fmt.Sprintf("%s-%d", agent.session, sessions)
		before := primary.asked.Load()
		require.Equal(t, "asked", one.instruct(t, "Go through the files").record.Decision)
		return primary.asked.Load() - before
	}
	for range 3 {
		require.EqualValues(t, 1, asked())
	}
	require.Zero(t, asked(), "the breaker is open")
	live.reload(t)
	require.Zero(t, asked(), "and stays open")
	live.reload(t, replacing(t, "timeout_ms: 5000", "timeout_ms: 6000"))
	require.EqualValues(t, 1, asked(), "the deployment is another one now")
}

// No client notices a reload that adds a recipe, wherever in its session it
// comes: the recorded sessions are routed the same with one before every
// request.
func TestAReloadIsNotNoticedByRecordedSessions(t *testing.T) {
	for _, recording := range loadHarnessRecordings(t) {
		t.Run(recording.name, func(t *testing.T) {
			routed := func(reload bool) (lines []string) {
				agent := newLoopAgent(t, recordedWireFormats[recording.endpoint()], withLoopModels("claude-a", "claude-b"))
				resetCompactionContinuityForTesting()
				resetLoopCallsForTesting()
				live := serveLive(t, agent.h)
				for _, call := range recording.Requests {
					if reload {
						live.reload(t)
					}
					var fields []routing.HeaderField
					for name, value := range call.Headers {
						fields = append(fields, routing.HeaderField{Name: strings.ToLower(name), Value: value})
					}
					answer := agent.h.send(t, recording.endpoint(), string(call.Body), fields...)
					lines = append(lines, fmt.Sprintf("%d %v %s %s", answer.status, answer.called, answer.record.Decision, protectionReason(answer)))
				}
				return lines
			}
			require.Equal(t, routed(false), routed(true))
		})
	}
}
