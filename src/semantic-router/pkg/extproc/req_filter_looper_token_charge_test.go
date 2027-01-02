package extproc

import (
	"fmt"
	"net/http"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// spendCallTokens is what each Chat answer of spendBackend reports.
const spendCallTokens = 2100

// tokenLimits is a local limiter with a tokens_per_unit rule for each match.
func tokenLimits(tokens int, matches ...string) string {
	limits := "    ratelimit:\n      providers:\n        - type: local-limiter\n          rules:"
	for _, match := range matches {
		limits += fmt.Sprintf("\n            - {match: {%s}, tokens_per_unit: %d, unit: hour}", match, tokens)
	}
	return limits
}

// newTokenLimitRoute is a spend route that streams the final stage of a Looper
// run to a client that asks for a stream, where the algorithm can.
func newTokenLimitRoute(t *testing.T, services string) *spendRoute {
	h, enabled := newSpendRoute(t, services), true
	h.router.Config.Looper.Streaming.Enabled = &enabled
	return h
}

func (h *spendRoute) ask(text string, stream bool) *routing.Response {
	h.t.Helper()
	body := fmt.Sprintf(`{"model":"vllm-sr/auto","max_tokens":100,"stream":%t,"messages":[{"role":"user","content":%q}]}`, stream, text)
	return h.send("/v1/chat/completions", body, map[string]string{headers.AuthzUserID: "alice"})
}

// A token limit counts every model call of a Looper run, at the tokens its
// provider reported. Each limit here is one token more than its calls use, so
// the next request is refused with that token left.
func TestATokenLimitCountsTheCallsOfALooperRun(t *testing.T) {
	for _, tc := range []struct {
		name, text string
		calls      int
	}{
		{"one model", "question", 1},
		{"escalate", "LOOPER question", 2},
		{"ratings", "PANEL question", 3},
		{"fusion", "FUSED question", 4},
	} {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s, stream %t", tc.name, stream), func(t *testing.T) {
				h := newTokenLimitRoute(t, tokenLimits(tc.calls*spendCallTokens+1, `user: "*"`))
				first := h.ask(tc.text, stream)
				require.Equal(t, http.StatusOK, first.Status, string(first.Body))
				next := h.ask(tc.text, stream)
				require.Equal(t, http.StatusTooManyRequests, next.Status, string(next.Body))
				require.Equal(t, "1", next.Header.Get(headers.RateLimitRemaining))
			})
		}
	}
}

// A token limit on one model counts the calls of a run to that model alone. A
// fallback that answers in place of the synthesizer counts as the model it is.
func TestATokenLimitOnAModelCountsTheCallsToIt(t *testing.T) {
	const limit = 10_000
	models := []string{"small-model", "big-model", "main-model", "slow-a", "slow-b", "fail-a"}
	for _, tc := range []struct {
		text   string
		stream bool
		calls  []int
	}{
		{"LOOPER question", false, []int{1, 1, 0, 0, 0, 0}},
		{"PANEL question", false, []int{1, 1, 1, 0, 0, 0}},
		{"FUSED question", false, []int{0, 0, 2, 1, 1, 0}},
		{"FUSED question", true, []int{0, 0, 2, 1, 1, 0}},
		{"RESCUED question", true, []int{0, 0, 0, 2, 1, 0}},
	} {
		t.Run(fmt.Sprintf("%s, stream %t", tc.text, tc.stream), func(t *testing.T) {
			var matches []string
			for _, model := range models {
				matches = append(matches, "model: "+model)
			}
			h := newTokenLimitRoute(t, tokenLimits(limit, matches...))
			answer := h.ask(tc.text, tc.stream)
			require.Equal(t, http.StatusOK, answer.Status, string(answer.Body))
			for i, model := range models {
				budget, err := h.router.RateLimiter.Check(ratelimit.Context{UserID: "alice", Model: model})
				require.NoError(t, err)
				require.EqualValues(t, limit-tc.calls[i]*spendCallTokens, budget.Remaining, "left of the limit on %s", model)
			}
		})
	}
}

// The calls that were answered count when the run fails: the spend budget covers
// one of the two panel calls here, and the panel needs both.
func TestATokenLimitCountsTheCallsOfAFailedLooperRun(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream %t", stream), func(t *testing.T) {
			h := newTokenLimitRoute(t, "    budgets: {currency: USD, run: {limit: 0.0015}}\n"+tokenLimits(spendCallTokens+1, `user: "*"`))
			failed := h.ask("FUSED question", stream)
			require.NotEqual(t, http.StatusOK, failed.Status, string(failed.Body))
			next := h.ask("FUSED question", stream)
			require.Equal(t, http.StatusTooManyRequests, next.Status, string(next.Body))
			require.Contains(t, string(next.Body), "rate_limited")
			require.Equal(t, "1", next.Header.Get(headers.RateLimitRemaining))
		})
	}
}
