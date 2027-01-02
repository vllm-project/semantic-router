package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/alicebob/miniredis/v2"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/looper"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// newSessionTokenRoute is the spend tests' Router with a session token budget
// on its recipe and no spend budget.
func newSessionTokenRoute(t *testing.T, limit int) *spendRoute {
	t.Helper()
	sessiontelemetry.ResetRouterSessionMemoryForTesting()
	t.Cleanup(sessiontelemetry.ResetRouterSessionMemoryForTesting)
	recipe := "recipes:\n  - name: default\n"
	budget := fmt.Sprintf("%s    session_token_budget: {limit: %d, on_exhausted: refuse}\n", recipe, limit)
	return newSpendRouteFrom(t, strings.Replace(spendRouteConfig, recipe, budget, 1), "")
}

func requireSessionBudgetRefusal(t *testing.T, response *routing.Response, message string) {
	t.Helper()
	require.Equal(t, http.StatusTooManyRequests, response.Status, string(response.Body))
	var body struct {
		Error struct{ Code, Message string } `json:"error"`
	}
	require.NoError(t, json.Unmarshal(response.Body, &body))
	require.Equal(t, sessionBudgetExceededCode, body.Error.Code)
	require.Contains(t, body.Error.Message, "out of budget: the session token budget of "+message)
	require.Equal(t, "false", response.Header.Get(headers.XShouldRetry))
	require.Empty(t, response.Header.Get(headers.VSRBudgetScope), "the spend budget headers count money")
}

// The answers report 2100 tokens each, so two turns leave 100 of 4300 once
// their usage has replaced what they held.
func TestSessionTokenBudgetRefusesTheTurnThatDoesNotFit(t *testing.T) {
	h := newSessionTokenRoute(t, 4300)
	for range 2 {
		response := h.chat("question", "long")
		require.Equal(t, http.StatusOK, response.Status, string(response.Body))
	}
	refused := h.chat("question", "long")
	requireSessionBudgetRefusal(t, refused, "4300 has 100 left")
	record := h.record(refused)
	require.Equal(t, routerreplay.LifecycleFailed, record.LifecycleState)
	require.Equal(t, sessionBudgetExceededCode, record.TerminalReason)
	require.Equal(t, "vllm-sr/auto", record.OriginalModel)

	require.Equal(t, http.StatusOK, h.chat("question", "other").Status, "another session has a budget of its own")
	for range 3 {
		response := h.send("/v1/chat/completions", `{"model":"vllm-sr/auto","max_tokens":100,"messages":[{"role":"user","content":"question"}]}`, nil)
		require.Equal(t, http.StatusOK, response.Status, "a request that declares no session is not budgeted")
	}
}

// A turn holds its 100 output tokens and its prompt, so 200 tokens have room
// for the second turn only when the first left nothing charged.
func TestSessionTokenHoldEndsWithItsTurn(t *testing.T) {
	for _, test := range []struct {
		name, question    string
		answered, charged bool
	}{
		{"an answer without readable usage is charged the hold", "BROKEN question", false, true},
		{"a Looper answer without usage is charged the hold", "LOOPER UNCOUNTED question", true, true},
		{"an answer that used zero tokens is charged nothing", "ZERO question", true, false},
		{"a Looper answer that used zero tokens is charged nothing", "LOOPER ZERO question", true, false},
		{"a failed call is charged nothing", "FAILONLY question", false, false},
		{"a failed fallback chain is charged nothing", "FAILOVER question", false, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			h := newSessionTokenRoute(t, 200)
			first := h.chat(test.question, "s")
			require.Equal(t, test.answered, first.Status == http.StatusOK, "%d %s", first.Status, first.Body)
			second := h.chat("CHEAP question", "s")
			if test.charged {
				requireSessionBudgetRefusal(t, second, "200 has ")
				return
			}
			require.Equal(t, http.StatusOK, second.Status, string(second.Body))
		})
	}
}

// An escalation calls two models, and the session is charged for both.
func TestSessionTokenBudgetCountsEveryLooperCall(t *testing.T) {
	h := newSessionTokenRoute(t, 4200)
	response := h.chat("LOOPER question", "loop")
	require.Equal(t, http.StatusOK, response.Status, string(response.Body))
	requireSessionBudgetRefusal(t, h.chat("LOOPER question", "loop"), "4200 has 0 left")
}

// One model of an escalation leaves its usage out. The session is charged the
// 2100 tokens of the other one, not the 127 that the turn held.
func TestSessionTokenBudgetKeepsWhatTheOtherLooperCallsReported(t *testing.T) {
	h := newSessionTokenRoute(t, 2150)
	response := h.chat("LOOPER PARTLY question", "loop")
	require.Equal(t, http.StatusOK, response.Status, string(response.Body))
	requireSessionBudgetRefusal(t, h.chat("question", "loop"), "2150 has 50 left")
}

// The entrypoint a Looper request names has no output limit, so the turn holds
// the most one of its models may write: 1000 tokens here, and 4096 without a
// limit.
func TestSessionTokenBudgetHoldsTheLargestLooperCall(t *testing.T) {
	h := newSessionTokenRoute(t, 3000)
	response := h.send("/v1/chat/completions", `{"model":"vllm-sr/auto","messages":[{"role":"user","content":"LOOPER question"}]}`,
		map[string]string{headers.VSRSessionID: t.Name()})
	require.Equal(t, http.StatusOK, response.Status, string(response.Body))

	router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{
		ModelConfig: map[string]config.ModelParams{"small": {MaxOutputTokens: 1000}, "big": {MaxOutputTokens: 2000}},
	}}}
	run := &looper.Request{PermittedModels: []string{"small", "an-adapter", "big", ""}}
	require.Equal(t, "big", router.largestLooperCall(run, &llmprotocol.Request{Model: "vllm-sr/auto"}))
}

// A stored Responses chain is one session from its first turn. That turn runs in
// the chain's session only when its request sets store itself, and counts once
// either way.
func TestSessionTokenBudgetCoversAResponsesChainFromItsFirstTurn(t *testing.T) {
	for _, test := range []struct {
		limit, turns int
		store, left  string
	}{
		{4300, 2, "", "4300 has 100 left"},
		{4300, 2, `"store":true,`, "4300 has 100 left"},
		{2000, 1, "", "2000 has 0 left"}, // the first turn alone used more
		{2000, 1, `"store":true,`, "2000 has 0 left"},
	} {
		t.Run(fmt.Sprint(test.limit, test.store), func(t *testing.T) {
			h := newSessionTokenRoute(t, test.limit)
			previous := ""
			turn := func() *routing.Response {
				response := h.send("/v1/responses", fmt.Sprintf(
					`{"model":"vllm-sr/auto",%s"max_output_tokens":100,"input":"question","previous_response_id":%q}`, test.store, previous), nil)
				var answer struct{ ID string }
				require.NoError(t, json.Unmarshal(response.Body, &answer))
				previous = answer.ID
				return response
			}
			for range test.turns {
				response := turn()
				require.Equal(t, http.StatusOK, response.Status, string(response.Body))
			}
			refused := turn()
			require.Equal(t, http.StatusTooManyRequests, refused.Status, string(refused.Body))
			require.Contains(t, string(refused.Body), test.left)
		})
	}
}

// Codex and Claude Code end the turn on the refusal, as on a spend budget's.
func TestSessionTokenBudgetRefusalEndsAHarnessTurn(t *testing.T) {
	h := newSessionTokenRoute(t, 50) // less than a turn holds
	session := map[string]string{"x-claude-code-session-id": t.Name()}
	responses := h.send("/v1/responses", `{"model":"vllm-sr/auto","max_output_tokens":100,"input":"hi","store":false}`, session)
	require.Equal(t, http.StatusTooManyRequests, responses.Status, string(responses.Body))
	require.Contains(t, string(responses.Body), `"type":"usage_limit_reached"`)
	require.Contains(t, string(responses.Body), sessionBudgetExceededCode)
	messages := h.send("/v1/messages", `{"model":"vllm-sr/auto","max_tokens":100,"messages":[{"role":"user","content":"hi"}]}`, session)
	require.Equal(t, http.StatusTooManyRequests, messages.Status, string(messages.Body))
	require.Equal(t, budgetExceededCode, messages.Header.Get(headers.AnthropicOverageDisabledReason))
}

// reserveTurn holds a turn of the test's session, of about 110 tokens, without
// sending it.
func (h *spendRoute) reserveTurn(provenance SessionProvenance) (*RequestContext, *budgetRefusal) {
	ctx := &RequestContext{SessionID: h.t.Name(), SessionProvenance: provenance, SemanticRequest: spendTestRequest(100)}
	ctx.Routing.SelectRecipe(h.router.Config.DefaultRecipe())
	return ctx, h.router.reserveSessionTokens(ctx, "main-model", ctx.SemanticRequest)
}

// A turn in flight holds its tokens, and the next fits once it ends. A
// session id the Router derived is not budgeted.
func TestSessionTokenBudgetHoldsTurnsInFlight(t *testing.T) {
	h := newSessionTokenRoute(t, 200)
	first, refusal := h.reserveTurn(SessionProvenanceHeader)
	require.Nil(t, refusal)
	_, refusal = h.reserveTurn(SessionProvenanceHeader)
	require.NotNil(t, refusal)
	require.True(t, refusal.inFlight, "the second turn fits once the first ends")
	_, refusal = h.reserveTurn(SessionProvenanceMessageHash)
	require.Nil(t, refusal, "a derived session is not budgeted")

	finishSessionTokens(first) // no provider answered it
	_, refusal = h.reserveTurn(SessionProvenanceHeader)
	require.Nil(t, refusal)
}

// The ends the fake backend cannot give a turn: a stream whose usage is zero,
// and a Looper run that failed.
func TestSessionTokenHoldEndsWithTheUsageItsTurnReports(t *testing.T) {
	for _, test := range []struct {
		name    string
		end     func(*OpenAIRouter, *RequestContext)
		charged bool
	}{
		{"a stream that used zero tokens", func(r *OpenAIRouter, ctx *RequestContext) {
			ctx.UpstreamStatusCode = http.StatusOK
			r.reportSemanticStreamingUsage(ctx, time.Second, responseUsageMetrics{promptTokensReported: true, completionTokensReported: true})
		}, false},
		{"a stream without usage", func(r *OpenAIRouter, ctx *RequestContext) {
			ctx.UpstreamStatusCode = http.StatusOK
			r.reportSemanticStreamingUsage(ctx, time.Second, invalidResponseTerminalUsage("authoritative_usage_missing"))
		}, true},
		{"a streamed Looper run with one call that left usage out", func(r *OpenAIRouter, ctx *RequestContext) {
			ctx.UpstreamStatusCode, ctx.LooperStreamingActive = http.StatusOK, true
			ctx.LooperIntermediateUsage = looper.TokenUsage{PromptTokens: 5, CompletionTokens: 5, TotalTokens: 10, Unreported: true}
			r.reportSemanticStreamingUsage(ctx, time.Second, responseUsageMetrics{promptTokens: 10, completionTokens: 10})
		}, true},
		{"a streamed Looper run that was cut short", func(r *OpenAIRouter, ctx *RequestContext) {
			ctx.UpstreamStatusCode, ctx.LooperStreamingActive = http.StatusOK, true
			ctx.LooperIntermediateUsage = looper.TokenUsage{PromptTokens: 5, CompletionTokens: 5, TotalTokens: 10}
			r.settleAbortedLooperStreamingUsage(ctx, context.Canceled)
		}, true},
		{"a streamed Looper run whose calls all reported", func(r *OpenAIRouter, ctx *RequestContext) {
			ctx.UpstreamStatusCode, ctx.LooperStreamingActive = http.StatusOK, true
			ctx.LooperIntermediateUsage = looper.TokenUsage{PromptTokens: 5, CompletionTokens: 5, TotalTokens: 10}
			r.reportSemanticStreamingUsage(ctx, time.Second, responseUsageMetrics{promptTokens: 10, completionTokens: 10})
		}, false},
		{"a failed Looper run whose calls left usage out", func(_ *OpenAIRouter, ctx *RequestContext) {
			recordLooperIntermediateRejectedUsage(ctx, "", "", looperFailureEvidence{usage: looper.TokenUsage{Unreported: true}})
		}, true},
		{"a failed Looper run with one call that left usage out", func(_ *OpenAIRouter, ctx *RequestContext) {
			recordLooperIntermediateRejectedUsage(ctx, "", "", looperFailureEvidence{
				usage: looper.TokenUsage{PromptTokens: 5, CompletionTokens: 5, TotalTokens: 10, Unreported: true},
			})
		}, true},
		{"a failed Looper run no model answered", func(_ *OpenAIRouter, ctx *RequestContext) {
			recordLooperIntermediateRejectedUsage(ctx, "", "", looperFailureEvidence{})
		}, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			h := newSessionTokenRoute(t, 200)
			ctx, refusal := h.reserveTurn(SessionProvenanceHeader)
			require.Nil(t, refusal)
			ctx.RequestModel = "main-model"
			test.end(h.router, ctx)
			finishSessionTokens(ctx)
			_, refusal = h.reserveTurn(SessionProvenanceHeader)
			require.Equal(t, test.charged, refusal != nil)
			require.False(t, refusal != nil && refusal.inFlight, "the hold is still open")
		})
	}
}

// The shared store learns a turn's usage when its hold closes. A Looper stream
// that was cut short has recorded what its calls reported by then, and the store
// is charged for that as well.
func TestSessionTokenBudgetChargesACutLooperRunInTheSharedStore(t *testing.T) {
	for _, test := range []struct {
		name               string
		prompt, output     int64
		upstream, expected int
	}{
		{"less than the hold", 5, 5, http.StatusOK, 110},
		{"more than the hold", 300, 200, http.StatusOK, 500},
		{"no answer to charge", 5, 5, 0, 10},
	} {
		t.Run(test.name, func(t *testing.T) {
			h := newSessionTokenRoute(t, 1000)
			server := miniredis.RunT(t)
			store, err := sessiontelemetry.NewRedisRouterSessionStateStore(
				sessiontelemetry.RedisRouterSessionStoreConfig{Address: server.Addr(), Timeout: time.Second})
			require.NoError(t, err)
			sessiontelemetry.SetRouterSessionStateStore(store)
			t.Cleanup(func() { sessiontelemetry.SetRouterSessionStateStore(nil) })

			ctx, refusal := h.reserveTurn(SessionProvenanceHeader)
			require.Nil(t, refusal)
			ctx.sessionTokens.prompt, ctx.sessionTokens.output = 10, 100
			ctx.RequestModel, ctx.UpstreamStatusCode, ctx.LooperStreamingActive = "main-model", test.upstream, true
			ctx.LooperIntermediateUsage = looper.TokenUsage{
				PromptTokens: test.prompt, CompletionTokens: test.output, TotalTokens: test.prompt + test.output,
			}
			h.router.settleAbortedLooperStreamingUsage(ctx, context.Canceled)
			finishSessionTokens(ctx)

			for _, key := range server.Keys() {
				if strings.HasSuffix(key, "#reservations") {
					fields, err := server.HKeys(key)
					require.NoError(t, err)
					require.Equal(t, []string{"settled"}, fields)
					require.Equal(t, strconv.Itoa(test.expected), server.HGet(key, "settled"))
					return
				}
			}
			t.Fatal("the shared store holds no ledger of the session")
		})
	}
}
