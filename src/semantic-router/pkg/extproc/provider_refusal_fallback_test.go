package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// withRefusedFallback adds a decision, for questions that say REFUSEDFALLBACK,
// whose fallback asks models in turn, with settings such as its on_refusal.
func withRefusedFallback(models, settings string) func(string) string {
	return func(cfg string) string {
		cfg = withRefusals(cfg)
		backend := servedBackendRef.FindStringSubmatch(cfg)[1]
		cfg = strings.Replace(cfg, "entrypoints:\n", strings.ReplaceAll(`    - name: down-chat
      provider_model_id: fail-model
      api_format: openai
      publisher: OpenAI
      backend_refs: [{name: fake-down-chat, endpoint: BACKEND, protocol: http, provider: vllm}]
`, "BACKEND", backend)+"entrypoints:\n", 1)
		return strings.NewReplacer(
			"        - {name: refuselate, ", `        - {name: refusedfallback, operator: OR, keywords: ["REFUSEDFALLBACK"], case_sensitive: true}
        - {name: refuselate, `,
			"      - name: block\n", fmt.Sprintf(`      - name: refusedfallback
        priority: 230
        rules: {operator: AND, conditions: [{type: keyword, name: refusedfallback}]}
        modelRefs: [%s]
        fallback: {enabled: true, max_attempts: 3}
%s      - name: block
`, models, settings),
		).Replace(cfg)
	}
}

const switchVendor = "        on_refusal: switch_vendor\n"

// behindEnvoy has h's Router run its fallback in the response phases, as it
// does when Envoy sends the first call.
func behindEnvoy(h *servedModelHarness) *servedModelHarness {
	opts := routing.DefaultOptions
	opts.ExecutesFallback = false
	h.engine = routing.NewEngine(h.router, opts)
	return h
}

// auditedAttempts are the calls the request's fallback audit lists, as
// "model backend status", with what the audit says of a refused one.
func auditedAttempts(t *testing.T, call servedCall) []string {
	t.Helper()
	outcomes := fallbackOutcomes(call.record)
	require.Len(t, outcomes, 1)
	var record fallback.ExecutionRecord
	require.NoError(t, json.Unmarshal([]byte(outcomes[0].Metadata["execution_record"]), &record))
	require.Equal(t, "succeeded", record.FinalStatus)
	ids := map[string]bool{}
	var attempts []string
	for _, attempt := range record.Attempts {
		line := fmt.Sprintf("%s %s %d", attempt.Model, attempt.Backend, attempt.StatusCode)
		if attempt.StatusCode == http.StatusOK && attempt.Discarded {
			line += " refused"
		}
		attempts = append(attempts, line)
		require.False(t, ids[attempt.AttemptID], "two attempts are %s", attempt.AttemptID)
		ids[attempt.AttemptID] = true
	}
	return attempts
}

// A refusal of a fallback candidate is asked of the decision's next candidate
// from another vendor, not of one the request already failed on: in the
// standalone gateway, and behind Envoy, whose fallback the Router runs itself
// and buffers for a client that streams too.
func TestARefusedFallbackCandidateIsAskedOfAnUntriedVendor(t *testing.T) {
	models := "{model: fail-msg}, {model: refuse-msg}, {model: other-chat}"
	for _, test := range []struct {
		name          string
		envoy, stream bool
	}{
		{"standalone", false, false},
		{"behind Envoy", true, false},
		{"behind Envoy, streaming", true, true},
	} {
		t.Run(test.name, func(t *testing.T) {
			h := newServedModelHarness(t, withRefusedFallback(models, switchVendor))
			if test.envoy {
				behindEnvoy(h)
			}
			call := h.send(t, "/v1/messages", messagesBody(t, test.stream, agentUserText("REFUSEDFALLBACK explain the check")))
			require.Equal(t, http.StatusOK, call.status)
			require.Equal(t, []string{"fail-model", "refuse-model", "chat-only"}, call.called)
			require.Contains(t, string(call.body), "ok from chat-only")
			require.NotContains(t, string(call.body), "refusal")
			require.Equal(t, headers.FinishReasonRefusalRetried, call.header.Get(headers.VSRFinishReason))
			require.Equal(t, "other-chat", call.header.Get(headers.VSRSelectedModel))
			require.Equal(t, "other-chat", call.record.SelectedModel)
			require.Equal(t, "response_complete", call.record.TerminalReason)
			require.Equal(t, []string{
				"fail-msg fail-msg_fake-fail-msg 503",
				"refuse-msg refuse-msg_fake-refuse-msg 200 refused",
				"other-chat other-chat_fake-other-chat 200",
			}, auditedAttempts(t, call))
		})
	}
}

// Behind Envoy, a fallback candidate's refusal the client gets is recorded as
// the primary's is: under pass, with no other vendor left to ask, and when
// the vendor asked fails too. The audit lists each call once.
func TestAFallbackCandidatesRefusalIsRecordedBehindEnvoy(t *testing.T) {
	failed, refusal := "fail-msg fail-msg_fake-fail-msg 503", "refuse-msg refuse-msg_fake-refuse-msg 200"
	for _, test := range []struct {
		name, models, settings string
		called, audited        []string
	}{
		{
			"pass", "{model: fail-msg}, {model: refuse-msg}, {model: other-chat}", "",
			[]string{"fail-model", "refuse-model"},
			[]string{failed, refusal},
		},
		{
			"no other vendor", "{model: fail-msg}, {model: refuse-msg}, {model: sibling-msg}", switchVendor,
			[]string{"fail-model", "refuse-model"},
			[]string{failed, refusal},
		},
		{
			"the other vendor fails", "{model: fail-msg}, {model: refuse-msg}, {model: down-chat}", switchVendor,
			[]string{"fail-model", "refuse-model", "fail-model"},
			[]string{failed, "down-chat down-chat_fake-down-chat 503", refusal},
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			h := behindEnvoy(newServedModelHarness(t, withRefusedFallback(test.models, test.settings)))
			call := h.send(t, "/v1/messages", messagesBody(t, false, agentUserText("REFUSEDFALLBACK explain the check")))
			require.Equal(t, http.StatusOK, call.status)
			require.Equal(t, test.called, call.called)
			require.Contains(t, string(call.body), `"stop_reason":"refusal"`)
			require.Equal(t, headers.FinishReasonRefusal, call.header.Get(headers.VSRFinishReason))
			require.Equal(t, "refuse-msg", call.header.Get(headers.VSRSelectedModel))
			require.Equal(t, terminalReasonProviderRefusal, call.record.TerminalReason)
			require.Equal(t, test.audited, auditedAttempts(t, call))
		})
	}
}

// A refused candidate's backend answered, so the retry settles the half-open
// probe its circuit breaker admitted the call as.
func TestARefusedFallbackCandidateSettlesItsCircuitProbe(t *testing.T) {
	policy := fallback.DefaultEnabledPolicy()
	policy.CircuitBreaker = fallback.CircuitBreakerConfig{ConsecutiveFailures: 1, MinDistinctSessions: 1, HalfOpenProbes: 1, CooldownPeriod: time.Millisecond}
	router, cfg := setupFallbackTestRouter(t, policy)
	names := []string{"model-primary", "model-fallback-2", "model-fallback-1"}
	for index, publisher := range []string{"OpenAI", "Anthropic", "Google"} {
		params := cfg.ModelConfig[names[index]]
		params.Publisher = publisher
		cfg.ModelConfig[names[index]] = params
	}
	ctx := testFallbackRequestContext("model-primary", names)
	ctx.VSRSelectedDecision = &config.Decision{Name: "refused", OnRefusal: config.OnRefusalSwitchVendor, ModelRefs: ctx.VSREligibleModelRefs}
	ctx.UpstreamStatusCode = http.StatusServiceUnavailable
	router.fallbackCaller = refusingCaller("model-fallback-2")

	breaker := router.FallbackOrchestrator.CircuitBreaker()
	breaker.RecordFailure("backend-fallback-2")
	require.Equal(t, fallback.StateOpen, breaker.GetState("backend-fallback-2"))
	time.Sleep(2 * time.Millisecond)
	require.NotNil(t, router.handleUpstreamTransportError([]byte(`{"error":{"message":"unavailable"}}`), ctx).GetImmediateResponse())
	require.Equal(t, "model-fallback-1", ctx.VSRSelectedModel)
	require.Equal(t, fallback.StateClosed, breaker.GetState("backend-fallback-2"))
}

// A stream a fallback candidate's provider refuses after its answer started
// hands the instruction's next turn to a vendor the request has not tried,
// not to the candidate that refused.
func TestAFallbackCandidateRefusedMidStreamHandsTheNextTurnOn(t *testing.T) {
	resetCompactionContinuityForTesting()
	t.Cleanup(resetCompactionContinuityForTesting)
	resetHeldFailoversForTesting()
	t.Cleanup(resetHeldFailoversForTesting)
	h := newServedModelHarness(t,
		withRefusedFallback("{model: fail-msg}, {model: refuse-late-msg}, {model: other-chat}", switchVendor), withConversationHold)
	send := func(messages []map[string]any) servedCall {
		return h.send(t, "/v1/messages", messagesBody(t, true, messages...), routing.HeaderField{Name: headers.XClaudeCodeSessionID, Value: "refused-fallback"})
	}

	history := []map[string]any{agentUserText("REFUSEDFALLBACK write the check")}
	refused := send(history)
	require.Equal(t, []string{"fail-model", "refuse-late-model"}, refused.called)
	require.Contains(t, string(refused.body), "Here is how")
	require.Equal(t, terminalReasonProviderRefusal, refused.record.TerminalReason)

	history = append(history, agentAssistantText("Here is how"), agentUserText(claudeCodeRefusalNote))
	next := send(history)
	require.Equal(t, []string{"chat-only"}, next.called, "the next turn stayed with the vendor that refused")
	require.Equal(t, refusalSwitchReason, next.record.RouteDiagnostics.SessionReason)
}

// refusingCaller answers a fallback's calls: refused's provider refuses, and
// the others answer.
func refusingCaller(refused string) fallbackTransportCaller {
	return func(_ context.Context, model string, _ []byte, _ map[string]string) ([]byte, int, error) {
		if model == refused {
			return []byte(`{"id":"msg-refused","type":"message","role":"assistant","model":"claude","content":[],"stop_reason":"refusal","stop_sequence":null,"usage":{"input_tokens":200,"output_tokens":3}}`), http.StatusOK, nil
		}
		return []byte(`{"id":"chatcmpl-answer","object":"chat.completion","created":1,"model":"gemini","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`), http.StatusOK, nil
	}
}
