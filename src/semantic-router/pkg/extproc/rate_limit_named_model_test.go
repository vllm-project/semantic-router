package extproc

import (
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/ratelimit"
)

func rateLimitRule(match, limit string) string {
	return fmt.Sprintf(`    ratelimit:
      providers:
        - type: local-limiter
          rules: [{name: rule, match: {%s}, %s, unit: hour}]`, match, limit)
}

// askModel sends alice's question to model on a client API and returns the status.
func (h *spendRoute) askModel(path, model string) int {
	h.t.Helper()
	body := map[string]string{
		"/v1/chat/completions": `{"model":%q,"max_tokens":100,"messages":[{"role":"user","content":"question"}]}`,
		"/v1/messages":         `{"model":%q,"max_tokens":100,"messages":[{"role":"user","content":"question"}]}`,
		"/v1/responses":        `{"model":%q,"max_output_tokens":100,"input":"question"}`,
	}[path]
	return h.send(path, fmt.Sprintf(body, model), map[string]string{
		headers.AuthzUserID: "alice", headers.AuthzUserGroups: "team",
	}).Status
}

// A limit on a model covers the clients that name the model, with those the
// Router sends to it: the two share its budget, on every client API. Each limit
// here covers two answers, of 2100 tokens each.
func TestALimitOnAModelCoversTheClientsThatNameIt(t *testing.T) {
	const auto, ok, refused = "vllm-sr/auto", http.StatusOK, http.StatusTooManyRequests
	for _, match := range []string{"model: main-model", "user: alice, model: main-model", "group: team, model: main-model"} {
		for _, limit := range []string{"requests_per_unit: 2", "tokens_per_unit: 4200"} {
			for _, path := range []string{"/v1/chat/completions", "/v1/messages", "/v1/responses"} {
				t.Run(match+"/"+limit+path, func(t *testing.T) {
					h := newSpendRoute(t, rateLimitRule(match, limit))
					require.Equal(t, ok, h.askModel(path, auto), "a request the Router sends to the model")
					require.Equal(t, ok, h.askModel(path, "main-model"), "a request that names the model")
					require.Equal(t, refused, h.askModel(path, "main-model"), "the limit let a client that names the model through")
					require.Equal(t, refused, h.askModel(path, auto), "the two have one budget")
					require.Equal(t, ok, h.askModel(path, "big-model"), "a limit on one model refused another")
				})
			}
		}
	}
}

// A limit on no model counts the requests that name their model together,
// whatever they name.
func TestALimitOnNoModelCountsNamedModelsTogether(t *testing.T) {
	h := newSpendRoute(t, rateLimitRule("user: alice", "requests_per_unit: 2"))
	const path = "/v1/chat/completions"
	require.Equal(t, http.StatusOK, h.askModel(path, "main-model"))
	require.Equal(t, http.StatusOK, h.askModel(path, "big-model"))
	require.Equal(t, http.StatusTooManyRequests, h.askModel(path, "small-model"))
}

// A rate limit service checks the user alone, as it always did, and the user
// with the model the request names. A name the Router doesn't serve is only the
// client's text, and stays out.
func TestTheRateLimitServiceChecksTheModelAClientNames(t *testing.T) {
	provider, service := newAdmissionRLS(t)
	h := newSpendRoute(t, "")
	h.router.RateLimiter = ratelimit.NewRateLimitResolver(provider)
	for _, asked := range []struct {
		model  string
		status int
		want   []string
	}{
		{"main-model", http.StatusOK, []string{"user_id=alice", "user_id=alice,model=main-model"}},
		{"no-model", http.StatusNotFound, []string{"user_id=alice"}},
	} {
		body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"question"}]}`, asked.model)
		require.Equal(t, asked.status, h.send("/v1/chat/completions", body, map[string]string{headers.AuthzUserID: "alice"}).Status)
		service.mu.Lock()
		var got []string
		for _, descriptor := range service.requests[len(service.requests)-1].GetDescriptors() {
			var entries []string
			for _, entry := range descriptor.GetEntries() {
				entries = append(entries, entry.GetKey()+"="+entry.GetValue())
			}
			got = append(got, strings.Join(entries, ","))
		}
		service.mu.Unlock()
		require.Equal(t, asked.want, got)
	}
}
