package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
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
    - name: refuse-text-chat
      provider_model_id: refuse-text-chat-model
      api_format: openai
      publisher: Google
      backend_refs: [{name: fake-refuse-text-chat, endpoint: BACKEND, protocol: http, provider: vllm}]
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

// A refused fallback candidate's call keeps the usage it reported, and no
// cost, in the fallback record, as any refused call does.
func TestARefusedFallbackCandidateKeepsItsUsage(t *testing.T) {
	h := newServedModelHarness(t, withRefusedFallback("{model: fail-msg}, {model: refuse-msg}, {model: other-chat}", switchVendor))
	call := h.send(t, "/v1/messages", messagesBody(t, false, agentUserText("REFUSEDFALLBACK explain the check")))
	require.Equal(t, http.StatusOK, call.status)
	outcomes := fallbackOutcomes(call.record)
	require.Len(t, outcomes, 1)
	var record fallback.ExecutionRecord
	require.NoError(t, json.Unmarshal([]byte(outcomes[0].Metadata["execution_record"]), &record))
	var refused *fallback.AttemptOutcome
	for index := range record.Attempts {
		if record.Attempts[index].Model == "refuse-msg" {
			refused = &record.Attempts[index]
		}
	}
	require.NotNil(t, refused)
	require.True(t, refused.Discarded)
	require.Equal(t, 200, refused.PromptTokens)
	require.Equal(t, 3, refused.CompletionTokens)
	require.Nil(t, refused.Cost)
}

// eachDeployment runs test with a Router in the standalone gateway and one
// behind Envoy, whose config edits build.
func eachDeployment(t *testing.T, test func(t *testing.T, h *servedModelHarness), edits ...func(string) string) {
	t.Helper()
	t.Run("standalone", func(t *testing.T) { test(t, newServedModelHarness(t, edits...)) })
	t.Run("behind Envoy", func(t *testing.T) { test(t, behindEnvoy(newServedModelHarness(t, edits...))) })
}

// A fallback candidate's refusal the client gets is recorded as the primary's
// is: under pass, with no other vendor left to ask, and when the vendor asked
// fails too. The audit lists each call once, and the refusal as served.
func TestAFallbackCandidatesRefusalIsRecorded(t *testing.T) {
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
			eachDeployment(t, func(t *testing.T, h *servedModelHarness) {
				call := h.send(t, "/v1/messages", messagesBody(t, false, agentUserText("REFUSEDFALLBACK explain the check")))
				require.Equal(t, http.StatusOK, call.status)
				require.Equal(t, test.called, call.called)
				require.Contains(t, string(call.body), `"stop_reason":"refusal"`)
				require.Equal(t, headers.FinishReasonRefusal, call.header.Get(headers.VSRFinishReason))
				require.Equal(t, "refuse-msg", call.header.Get(headers.VSRSelectedModel))
				require.Equal(t, terminalReasonProviderRefusal, call.record.TerminalReason)
				require.Equal(t, test.audited, auditedAttempts(t, call))
			}, withRefusedFallback(test.models, test.settings))
		})
	}
}

// Another vendor is asked once. When it refuses too, the client gets its
// refusal, which the response and Replay name as such, and each refusal is
// counted for its own model.
func TestAVendorAskedInsteadMayRefuseToo(t *testing.T) {
	routed, candidate := "{model: refuse-msg}, {model: refuse-text-chat}, {model: other-chat}", "{model: fail-msg}, {model: refuse-msg}, {model: refuse-text-chat}, {model: other-chat}"
	for _, test := range []struct {
		name, models  string
		envoy, stream bool
		called        []string
		finish        string
	}{
		{"the routed model", routed, false, false, []string{"refuse-model", "refuse-text-chat-model"}, headers.FinishReasonRefusal},
		{"a candidate", candidate, false, false, []string{"fail-model", "refuse-model", "refuse-text-chat-model"}, headers.FinishReasonRefusal},
		{"a candidate behind Envoy", candidate, true, false, []string{"fail-model", "refuse-model", "refuse-text-chat-model"}, headers.FinishReasonRefusal},
		// The second stream's headers leave before it refuses.
		{"a stream", routed, false, true, []string{"refuse-model", "refuse-text-chat-model"}, headers.FinishReasonRefusalRetried},
	} {
		t.Run(test.name, func(t *testing.T) {
			h := newServedModelHarness(t, withRefusedFallback(test.models, switchVendor))
			if test.envoy {
				behindEnvoy(h)
			}
			retried, passed := metrics.ProviderRefusals.WithLabelValues("refuse-msg", refusalRetried), metrics.ProviderRefusals.WithLabelValues("refuse-text-chat", refusalPassed)
			retriedBefore, passedBefore := testutil.ToFloat64(retried), testutil.ToFloat64(passed)

			call := h.send(t, "/v1/chat/completions", messagesBody(t, test.stream, agentUserText("REFUSEDFALLBACK explain the check")))
			require.Equal(t, http.StatusOK, call.status)
			require.Equal(t, test.called, call.called)
			require.Contains(t, string(call.body), refusalText)
			require.Equal(t, test.finish, call.header.Get(headers.VSRFinishReason))
			require.Equal(t, "refuse-text-chat", call.record.SelectedModel)
			require.Equal(t, terminalReasonProviderRefusal, call.record.TerminalReason)
			require.InDelta(t, 1, testutil.ToFloat64(retried)-retriedBefore, 0)
			require.InDelta(t, 1, testutil.ToFloat64(passed)-passedBefore, 0)
		})
	}
}

// A refused answer that the client's stream cannot carry never reaches the
// client, which gets the failure the fallback began with. Nothing names that a
// refusal.
func TestARefusalTheClientNeverGotIsNotNamed(t *testing.T) {
	h := behindEnvoy(newServedModelHarness(t, withRefusedFallback("{model: fail-msg}, {model: refuse-msg}", "")))
	long := strings.Repeat("x", llmprotocol.DefaultPolicy().Limits.SSEFrameBytes)
	h.router.fallbackCaller = func(context.Context, string, []byte, map[string]string) ([]byte, int, error) {
		return []byte(strings.Replace(anthropicRefusal, `"content":[]`, `"content":[{"type":"text","text":"`+long+`"}]`, 1)), http.StatusOK, nil
	}
	call := h.send(t, "/v1/messages", messagesBody(t, true, agentUserText("REFUSEDFALLBACK explain the check")))
	require.Equal(t, http.StatusServiceUnavailable, call.status)
	require.Empty(t, call.header.Get(headers.VSRFinishReason))
	require.NotEqual(t, terminalReasonProviderRefusal, call.record.TerminalReason)
}

// A vendor that answers the retry of a refusal with a server error is one the
// session keeps off for the cool-down, as any vendor of the chain is.
func TestAFailedRetryOfARefusalKeepsTheSessionOffItsVendor(t *testing.T) {
	failover := func(cfg string) string {
		return strings.Replace(cfg, "protection: {enabled: true, scope: session}",
			"protection: {enabled: true, scope: session, session_policy: {enabled: true, failover: {enabled: true}}}", 1)
	}
	for _, models := range []string{"{model: refuse-msg}, {model: down-chat}", "{model: fail-msg}, {model: refuse-msg}, {model: down-chat}"} {
		eachDeployment(t, func(t *testing.T, h *servedModelHarness) {
			call := h.send(t, "/v1/messages", messagesBody(t, false, agentUserText("REFUSEDFALLBACK explain the check")), newSession())
			require.Contains(t, string(call.body), `"stop_reason":"refusal"`)
			var avoided []sessionpolicy.Avoid
			require.NoError(t, json.Unmarshal([]byte(fallbackOutcome(t, call.record)["avoided"]), &avoided))
			require.Equal(t, "OpenAI", avoided[len(avoided)-1].Vendor)
		}, withRefusedFallback(models, switchVendor), failover)
	}
}

// withRunBudget prices the model that refuses, and the one that fails before
// it, at 1000 per million tokens and the vendor asked instead at otherPrice,
// under a budget of 1 for each session. A call that may write 256 tokens
// reserves about 0.27 at 1000.
func withRunBudget(otherPrice int) func(string) string {
	return func(cfg string) string {
		for model, price := range map[string]int{"fail-msg": 1000, "refuse-msg": 1000, "down-chat": otherPrice, "other-chat": otherPrice} {
			name := "    - name: " + model + "\n"
			cfg = strings.Replace(cfg, name, name+fmt.Sprintf("      pricing: {currency: USD, prompt_per_1m: %d, completion_per_1m: %d}\n", price, price), 1)
		}
		return strings.Replace(cfg, "    router_replay: {store_backend: memory}\n", "    router_replay: {store_backend: memory}\n    budgets: {currency: USD, run: {limit: 1}}\n", 1)
	}
}

// A refusal the client gets after a retry of it failed is charged as one that
// was never retried, whether the retry's vendor failed or the budget had no
// room for it. The request pays for one of the two calls, so a budget with
// room for either has room for the retry.
func TestAServedRefusalCostsTheSameAfterAFailedRetry(t *testing.T) {
	routed, chain := "{model: refuse-msg}, {model: down-chat}", "{model: fail-msg}, {model: refuse-msg}, {model: down-chat}"
	for _, test := range []struct {
		name, models string
		retryPrice   int
		stream       bool
		called       []string
	}{
		{"the vendor fails", routed, 500, false, []string{"refuse-model", "fail-model"}},
		{"the vendor fails, a candidate's", chain, 500, false, []string{"fail-model", "refuse-model", "fail-model"}},
		{"room for either call", routed, 3000, false, []string{"refuse-model", "fail-model"}},
		{"room for either call, a candidate's", chain, 3000, false, []string{"fail-model", "refuse-model", "fail-model"}},
		{"no room for the retry", routed, 10000, false, []string{"refuse-model"}},
		{"no room for the retry, a candidate's", chain, 10000, false, []string{"fail-model", "refuse-model"}},
		{"no room for the retry, a stream's", routed, 10000, true, []string{"refuse-model"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			eachDeployment(t, func(t *testing.T, h *servedModelHarness) {
				ask := func() servedCall {
					return h.send(t, "/v1/messages", messagesBody(t, test.stream, agentUserText("REFUSEDFALLBACK explain the check")), newSession())
				}
				retried := ask()
				for index := range h.router.Config.Decisions {
					h.router.Config.Decisions[index].OnRefusal = config.OnRefusalPass
				}
				passed := ask()
				require.Equal(t, test.called, retried.called)
				require.Contains(t, string(retried.body), `"stop_reason":"refusal"`)
				require.NotNil(t, passed.record.CostAccounting.Budget.Charged)
				require.InDelta(t, 0.203, *passed.record.CostAccounting.Budget.Charged, 1e-9, "200 tokens read and 3 written")
				require.NotNil(t, retried.record.CostAccounting)
				require.Equal(t, passed.record.CostAccounting.Budget, retried.record.CostAccounting.Budget)
				require.Equal(t, passed.header.Get(headers.VSRBudgetRemaining), retried.header.Get(headers.VSRBudgetRemaining))
			}, withRefusedFallback(test.models, switchVendor), withRunBudget(test.retryPrice))
		})
	}
}

// Another vendor's answer in place of a refusal is charged alone, and ends the
// refused call's reservation with its own.
func TestAnAnswerInPlaceOfARefusalIsChargedAlone(t *testing.T) {
	for _, models := range []string{"{model: refuse-msg}, {model: other-chat}", "{model: fail-msg}, {model: refuse-msg}, {model: other-chat}"} {
		for _, price := range []int{500, 1500} {
			eachDeployment(t, func(t *testing.T, h *servedModelHarness) {
				call := h.send(t, "/v1/messages", messagesBody(t, false, agentUserText("REFUSEDFALLBACK explain the check")), newSession())
				require.Contains(t, string(call.body), "ok from chat-only")
				budget := call.record.CostAccounting.Budget
				require.NotNil(t, budget.Charged)
				require.NotNil(t, call.record.ActualCost)
				require.InDelta(t, *call.record.ActualCost, *budget.Charged, 1e-9)
				require.InDelta(t, 1-*budget.Charged, budget.Remaining, 1e-9, "a reservation outlived its call")
			}, withRefusedFallback(models, switchVendor), withRunBudget(price))
		}
	}
}

// The refused call's reservation is room for a retry that costs no more, also
// when it took the last of the budget.
func TestARefusalsReservationIsRoomForItsRetry(t *testing.T) {
	for _, models := range []string{"{model: refuse-msg}, {model: other-chat}", "{model: fail-msg}, {model: refuse-msg}, {model: other-chat}"} {
		for _, price := range []int{500, 1000} {
			eachDeployment(t, func(t *testing.T, h *servedModelHarness) {
				ask := func(onRefusal string) servedCall {
					for index := range h.router.Config.Decisions {
						h.router.Config.Decisions[index].OnRefusal = onRefusal
					}
					return h.send(t, "/v1/messages", messagesBody(t, false, agentUserText("REFUSEDFALLBACK explain the check")), newSession())
				}
				refused := ask(config.OnRefusalPass).record.CostAccounting.Budget
				h.router.Config.Budgets.Run.Limit = refused.Estimate
				call := ask(config.OnRefusalSwitchVendor)
				require.Contains(t, string(call.body), "ok from chat-only")
				budget := call.record.CostAccounting.Budget
				require.NotNil(t, budget.Charged)
				require.InDelta(t, *call.record.ActualCost, *budget.Charged, 1e-9)
				require.InDelta(t, refused.Estimate-*budget.Charged, budget.Remaining, 1e-9, "a reservation outlived its call")
			}, withRefusedFallback(models, switchVendor), withRunBudget(price))
		}
	}
}

// chainBreaker is the circuit breaker h's fallback asks.
func chainBreaker(h *servedModelHarness) *fallback.BackendCircuitBreaker {
	if recipe := h.router.RecipeFallbackOrchestrators["agent"]; recipe != nil {
		return recipe.CircuitBreaker()
	}
	return h.router.FallbackOrchestrator.CircuitBreaker()
}

// In place of a refusal, only a vendor the fallback could call next is asked:
// one whose circuit breaker is closed, while max_attempts leaves the chain a
// call. With none, the client gets the refusal, and a routed model's leaves no
// fallback in the audit.
func TestARefusalIsAskedOnlyOfAVendorTheFallbackMayCall(t *testing.T) {
	chain, routed := "{model: fail-msg}, {model: refuse-msg}, {model: other-chat}", "{model: refuse-msg}, {model: other-chat}"
	for _, test := range []struct {
		name, models string
		maxAttempts  int
		open         bool
		stream       bool
		called       []string
		outcome      string
	}{
		{"no attempt left", chain, 2, false, false, []string{"fail-model", "refuse-model"}, refusalNoOtherVendor},
		{"breaker open", chain, 3, true, false, []string{"fail-model", "refuse-model"}, refusalNoOtherVendor},
		{"breaker open, skipped by the chain", "{model: fail-msg}, {model: other-chat}, {model: refuse-msg}", 3, true, false, []string{"fail-model", "refuse-model"}, refusalNoOtherVendor},
		{"breaker open, a vendor after it", chain + ", {model: main-model}", 3, true, false, []string{"fail-model", "refuse-model", "main-model"}, refusalRetried},
		{"breaker open, the routed model", routed, 3, true, false, []string{"refuse-model"}, refusalNoOtherVendor},
		{"breaker open, the routed model's stream", routed, 3, true, true, []string{"refuse-model"}, refusalNoOtherVendor},
	} {
		t.Run(test.name, func(t *testing.T) {
			asked := func(t *testing.T, h *servedModelHarness) {
				for index := range h.router.Config.Decisions {
					if policy := h.router.Config.Decisions[index].Fallback; policy != nil {
						policy.MaxAttempts = test.maxAttempts
					}
				}
				for range 3 {
					if test.open {
						chainBreaker(h).RecordFailure("other-chat_fake-other-chat")
					}
				}
				outcomes := metrics.ProviderRefusals.WithLabelValues("refuse-msg", test.outcome)
				before := testutil.ToFloat64(outcomes)
				call := h.send(t, "/v1/messages", messagesBody(t, test.stream, agentUserText("REFUSEDFALLBACK explain the check")))
				require.Equal(t, http.StatusOK, call.status)
				require.Equal(t, test.called, call.called)
				require.InDelta(t, 1, testutil.ToFloat64(outcomes)-before, 0)
				if len(test.called) == 1 {
					require.Empty(t, fallbackOutcomes(call.record))
				} else {
					require.Len(t, auditedAttempts(t, call), len(test.called))
				}
			}
			models := withRefusedFallback(test.models, switchVendor)
			if test.stream {
				// Behind Envoy, a stream's refusal is not asked again.
				asked(t, newServedModelHarness(t, models))
				return
			}
			eachDeployment(t, asked, models)
		})
	}
}

// A vendor that fails when it is asked in place of a refused stream is not
// asked again: the request's fallback goes on to the next candidate.
func TestAVendorThatFailsInPlaceOfARefusalIsNotAskedAgain(t *testing.T) {
	h := newServedModelHarness(t, withRefusedFallback("{model: refuse-msg}, {model: down-chat}, {model: main-model}", switchVendor))
	call := h.send(t, "/v1/messages", messagesBody(t, true, agentUserText("REFUSEDFALLBACK explain the check")))
	require.Equal(t, http.StatusOK, call.status)
	require.Equal(t, []string{"refuse-model", "fail-model", "main-model"}, call.called)
}

// refusedChain is a request that switches vendor on a refusal, with candidates
// of three vendors, and the router that serves it.
func refusedChain(t *testing.T, policy fallback.FallbackPolicy) (*OpenAIRouter, *RequestContext) {
	t.Helper()
	router, cfg := setupFallbackTestRouter(t, policy)
	names := []string{"model-primary", "model-fallback-2", "model-fallback-1"}
	for index, publisher := range []string{"OpenAI", "Anthropic", "Google"} {
		params := cfg.ModelConfig[names[index]]
		params.Publisher = publisher
		cfg.ModelConfig[names[index]] = params
	}
	ctx := testFallbackRequestContext("model-primary", names)
	ctx.VSRSelectedDecision = &config.Decision{Name: "refused", OnRefusal: config.OnRefusalSwitchVendor, ModelRefs: ctx.VSREligibleModelRefs}
	return router, ctx
}

// In the standalone gateway as behind Envoy, a refused candidate's retry runs
// in what total_timeout leaves the chain: once that is spent, no vendor is
// asked, and one whose circuit breaker is ready for a probe still is.
func TestARefusedFallbackCandidateKeepsToTheTotalTimeout(t *testing.T) {
	policy := fallback.DefaultEnabledPolicy()
	policy.CircuitBreaker = probedBreaker
	for _, test := range []struct {
		name    string
		elapsed time.Duration
		asked   []string
	}{
		{"time left", 0, []string{"model-fallback-1"}},
		{"none left", policy.TotalTimeout, nil},
	} {
		t.Run(test.name, func(t *testing.T) {
			router, ctx := refusedChain(t, policy)
			ctx.ProcessingStartTime = time.Now().Add(-test.elapsed)
			dispatch, err := router.resolveProviderDispatch("model-fallback-2", "", false)
			require.NoError(t, err)
			ensureFallbackRecord(router.FallbackOrchestrator, ctx, "model-primary")
			ctx.nativeFallbackResponse = &nativeFallbackResponse{candidate: &fallbackCandidate{model: "model-fallback-2", dispatch: dispatch}, status: http.StatusOK}
			breaker := router.FallbackOrchestrator.CircuitBreaker()
			readyToProbe(breaker, "backend-fallback-1")
			var asked []string
			router.fallbackCaller = func(callCtx context.Context, model string, body []byte, header map[string]string) ([]byte, int, error) {
				asked = append(asked, model)
				return refusingCaller("model-fallback-2")(callCtx, model, body, header)
			}
			answer := router.retryRefusedAnswer(ctx, &llmprotocol.Response{StopReason: llmprotocol.StopContentFilter})
			require.Equal(t, test.asked, asked)
			require.Equal(t, test.asked != nil, answer != nil)
			require.True(t, breaker.Allow("backend-fallback-1"), "the next request waits for a probe nobody sent")
		})
	}
}

// probedBreaker opens at a failure and lets one probe through once its
// cool-down is over, or in place of a probe that has hung for as long.
var probedBreaker = fallback.CircuitBreakerConfig{ConsecutiveFailures: 1, HalfOpenProbes: 1, CooldownPeriod: 300 * time.Millisecond}

// readyToProbe opens breaker, a probedBreaker, for backend and waits until it
// lets a probe through.
func readyToProbe(breaker *fallback.BackendCircuitBreaker, backend string) {
	breaker.RecordFailure(backend)
	time.Sleep(probedBreaker.CooldownPeriod)
}

// probing gives h's fallback a circuit breaker that is ready to probe backend.
func probing(h *servedModelHarness, backend string) *fallback.BackendCircuitBreaker {
	breaker := fallback.NewBackendCircuitBreaker(probedBreaker)
	h.router.FallbackOrchestrator = fallback.NewOrchestrator(h.router.FallbackOrchestrator.Policy(), breaker)
	h.router.RecipeFallbackOrchestrators = nil
	readyToProbe(breaker, backend)
	return breaker
}

// A candidate dropped before its call, here for want of budget, leaves the
// half-open probe its circuit breaker admitted it as to the next request,
// whether it was to answer in place of a refusal or of a failure.
func TestACandidateDroppedBeforeItsCallLeavesItsProbe(t *testing.T) {
	for _, test := range []struct {
		name, models string
		stream       bool
		called       []string
	}{
		{"a refusal", "{model: refuse-msg}, {model: down-chat}", false, []string{"refuse-model"}},
		{"a stream's refusal", "{model: refuse-msg}, {model: down-chat}", true, []string{"refuse-model"}},
		{"a candidate's refusal", "{model: fail-msg}, {model: refuse-msg}, {model: down-chat}", false, []string{"fail-model", "refuse-model"}},
		{"a failure", "{model: fail-msg}, {model: down-chat}", false, []string{"fail-model"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			eachDeployment(t, func(t *testing.T, h *servedModelHarness) {
				breaker := probing(h, "down-chat_fake-down-chat")
				call := h.send(t, "/v1/messages", messagesBody(t, test.stream, agentUserText("REFUSEDFALLBACK explain the check")), newSession())
				require.Equal(t, test.called, call.called)
				require.True(t, breaker.Allow("down-chat_fake-down-chat"), "the next request waits for a probe nobody sent")
			}, withRefusedFallback(test.models, switchVendor), withRunBudget(10000))
		})
	}
}

// A routed model's stream that is refused once total_timeout is spent reaches
// the client as it was sent: no other vendor is asked, nor blamed for a call
// that could not start in time. A decision without a fallback has no such
// limit.
func TestAStreamRefusedPastTheTotalTimeoutIsPassedOn(t *testing.T) {
	for _, limited := range []bool{true, false} {
		h := newServedModelHarness(t, withRefusedFallback("{model: refuse-msg}, {model: other-chat}", switchVendor))
		breaker := probing(h, "other-chat_fake-other-chat")
		policy := h.router.FallbackOrchestrator.Policy()
		policy.Enabled, policy.TotalTimeout = limited, time.Nanosecond
		h.router.FallbackOrchestrator = fallback.NewOrchestrator(policy, breaker)
		for index := range h.router.Config.Decisions {
			h.router.Config.Decisions[index].Fallback = nil
		}
		call := h.send(t, "/v1/messages", messagesBody(t, true, agentUserText("REFUSEDFALLBACK explain the check")))
		require.Equal(t, http.StatusOK, call.status)
		require.True(t, breaker.Allow("other-chat_fake-other-chat"), "a vendor nobody called was counted as failed")
		if limited {
			require.Equal(t, []string{"refuse-model"}, call.called)
			require.Contains(t, string(call.body), `"stop_reason":"refusal"`)
			require.Equal(t, headers.FinishReasonRefusal, call.header.Get(headers.VSRFinishReason))
		} else {
			require.Equal(t, []string{"refuse-model", "chat-only"}, call.called)
		}
	}
}

// A refused candidate's backend answered, so the retry settles the half-open
// probe its circuit breaker admitted the call as, and the vendor asked instead
// is a probe of its own.
func TestARefusedFallbackCandidateSettlesItsCircuitProbe(t *testing.T) {
	policy := fallback.DefaultEnabledPolicy()
	policy.CircuitBreaker = fallback.CircuitBreakerConfig{ConsecutiveFailures: 1, MinDistinctSessions: 1, HalfOpenProbes: 1, CooldownPeriod: time.Millisecond}
	router, ctx := refusedChain(t, policy)
	ctx.UpstreamStatusCode = http.StatusServiceUnavailable
	router.fallbackCaller = refusingCaller("model-fallback-2")

	breaker, backends := router.FallbackOrchestrator.CircuitBreaker(), []string{"backend-fallback-2", "backend-fallback-1"}
	for _, backend := range backends {
		breaker.RecordFailure(backend)
		require.Equal(t, fallback.StateOpen, breaker.GetState(backend))
	}
	time.Sleep(2 * time.Millisecond)
	require.NotNil(t, router.handleUpstreamTransportError([]byte(`{"error":{"message":"unavailable"}}`), ctx).GetImmediateResponse())
	require.Equal(t, "model-fallback-1", ctx.VSRSelectedModel)
	for _, backend := range backends {
		require.Equal(t, fallback.StateClosed, breaker.GetState(backend), backend)
	}
}

// A refused candidate's answer counts on its circuit breaker once, when it
// came: a retry that fails after it leaves the failures the backend had in the
// meantime counted.
func TestARefusedFallbackCandidateCountsOnItsCircuitOnce(t *testing.T) {
	eachDeployment(t, func(t *testing.T, h *servedModelHarness) {
		breaker, backend := chainBreaker(h), "refuse-msg_fake-refuse-msg"
		h.router.fallbackCaller = func(_ context.Context, model string, _ []byte, _ map[string]string) ([]byte, int, error) {
			if model == "refuse-msg" {
				return []byte(anthropicRefusal), http.StatusOK, nil
			}
			breaker.RecordFailure(backend)
			breaker.RecordFailure(backend)
			return nil, http.StatusServiceUnavailable, nil
		}
		call := h.send(t, "/v1/messages", messagesBody(t, false, agentUserText("REFUSEDFALLBACK explain the check")))
		require.Contains(t, string(call.body), `"stop_reason":"refusal"`)
		require.Equal(t, fallback.StateClosed, breaker.GetState(backend))
		breaker.RecordFailure(backend)
		require.Equal(t, fallback.StateOpen, breaker.GetState(backend), "the backend failed three times in a row")
	}, withRefusedFallback("{model: fail-msg}, {model: refuse-msg}, {model: down-chat}", switchVendor))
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

// newSession names a session of its own: the process keeps what a session
// spent and the vendors it avoids.
func newSession() routing.HeaderField {
	return routing.HeaderField{Name: headers.XClaudeCodeSessionID, Value: uuid.NewString()}
}

const anthropicRefusal = `{"id":"msg-refused","type":"message","role":"assistant","model":"claude","content":[],"stop_reason":"refusal","stop_sequence":null,"usage":{"input_tokens":200,"output_tokens":3}}`

// refusingCaller answers a fallback's calls: refused's provider refuses, and
// the others answer.
func refusingCaller(refused string) fallbackTransportCaller {
	return func(_ context.Context, model string, _ []byte, _ map[string]string) ([]byte, int, error) {
		if model == refused {
			return []byte(anthropicRefusal), http.StatusOK, nil
		}
		return []byte(`{"id":"chatcmpl-answer","object":"chat.completion","created":1,"model":"gemini","choices":[{"index":0,"finish_reason":"stop","message":{"role":"assistant","content":"ok"}}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`), http.StatusOK, nil
	}
}
