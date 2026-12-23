package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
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
		name, question string
		charged        bool
	}{
		{"an answer without readable usage is charged the hold", "BROKEN question", true},
		{"a failed call is charged nothing", "FAILONLY question", false},
		{"a failed fallback chain is charged nothing", "FAILOVER question", false},
	} {
		t.Run(test.name, func(t *testing.T) {
			h := newSessionTokenRoute(t, 200)
			require.GreaterOrEqual(t, h.chat(test.question, "s").Status, http.StatusInternalServerError)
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

// A turn in flight holds its tokens, and the next fits once it ends. A
// session id the Router derived is not budgeted.
func TestSessionTokenBudgetHoldsTurnsInFlight(t *testing.T) {
	h := newSessionTokenRoute(t, 200)
	turn := func(provenance SessionProvenance) *RequestContext {
		ctx := &RequestContext{SessionID: t.Name(), SessionProvenance: provenance, SemanticRequest: spendTestRequest(100)}
		ctx.Routing.SelectRecipe(h.router.Config.DefaultRecipe())
		return ctx
	}
	reserve := func(ctx *RequestContext) *budgetRefusal {
		return h.router.reserveSessionTokens(ctx, "main-model", ctx.SemanticRequest)
	}
	first, second := turn(SessionProvenanceHeader), turn(SessionProvenanceHeader)
	require.Nil(t, reserve(first))
	refusal := reserve(second)
	require.NotNil(t, refusal)
	require.True(t, refusal.inFlight, "the second turn fits once the first ends")
	require.Nil(t, reserve(turn(SessionProvenanceMessageHash)), "a derived session is not budgeted")

	finishSessionTokens(first) // no provider answered it
	require.Nil(t, reserve(second))
}
