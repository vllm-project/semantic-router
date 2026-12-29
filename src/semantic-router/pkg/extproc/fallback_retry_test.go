package extproc

import (
	"net/http"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

// unreachable is how a gateway may answer for a model it cannot reach now: a
// text of its own, and no error object of the model's API.
const unreachable = "The model is not available at the moment. Please try again."

// withRetry turns the session policy's failover on, and with it the retry of
// the routed model; for a decision with two models its fallback too.
func withRetry(t *testing.T, models ...string) []func(string) string {
	edits := []func(string) string{
		withLoopModels(models...),
		replacing(t, "protection: {enabled: true,", "protection: {enabled: true, session_policy: {enabled: true, failover: {enabled: true}},"),
	}
	if len(models) > 1 {
		edits = append(edits, replacing(t, "  - name: agent\n", "  - name: agent\n    fallback: {enabled: true, max_attempts: 2, retryable_status_codes: [429, 500, 502, 503, 504]}\n"))
	}
	return edits
}

// fails has model answer its next calls with these statuses and body.
func (agent *loopAgent) fails(model, body string, statuses ...int) {
	answers := agent.h.backend.answer
	agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, request map[string]any) bool {
		if request["model"] != model || len(statuses) == 0 {
			return answers(w, r, request)
		}
		w.WriteHeader(statuses[0])
		_, _ = w.Write([]byte(body))
		statuses = statuses[1:]
		return true
	}
}

func fallbackOf(record routerreplay.RoutingRecord) map[string]string {
	for _, outcome := range fallbackOutcomes(record) {
		return outcome.Metadata
	}
	return nil
}

var retryClients = []struct {
	name         string
	client       llmprotocol.WireFormat
	model, other string
}{
	{"messages", llmprotocol.AnthropicMessagesV1, "claude-a", "chat-a"},
	{"responses", llmprotocol.OpenAIResponsesV1, "gpt-a", "claude-a"},
	{"chat", llmprotocol.OpenAIChatV1, "chat-a", "claude-a"},
}

// An error that passes costs a loop nothing but the moment: the same model gets
// the same request again, whether or not the decision has another model.
func TestALoopStaysOnItsModelThroughAPassingError(t *testing.T) {
	for _, tc := range retryClients {
		for name, models := range map[string][]string{"alone": {tc.model}, "with another": {tc.model, tc.other}} {
			for _, status := range []int{http.StatusBadGateway, http.StatusServiceUnavailable} {
				t.Run(tc.name+"/"+name+"/"+http.StatusText(status), func(t *testing.T) {
					agent := newLoopAgent(t, tc.client, withRetry(t, models...)...)
					agent.instruct(t, "WORK through the files")
					agent.fails(tc.model, unreachable, status)
					step := agent.toolTurn(t, "package a")
					require.Equal(t, http.StatusOK, step.status, string(step.body))
					require.Equal(t, []string{tc.model, tc.model}, step.called)
					require.Equal(t, step.bodies[0], step.bodies[1])
					outcome := fallbackOf(step.record)
					require.Equal(t, "true", outcome["retry_same_model"])
					require.Equal(t, "succeeded", outcome["final_status"])
					require.Contains(t, outcome["execution_record"], `"retryable":true`)
					require.NotContains(t, outcome, "avoided")
					requireHeld(t, agent.toolTurn(t, "package b"), tc.model)
				})
			}
		}
	}
}

// When the retry fails too, the request goes on as it does without one: to the
// fallback, or to the client with the failure that came last.
func TestAFailedRetryEndsTheRequestOrFallsBack(t *testing.T) {
	for _, tc := range retryClients {
		t.Run(tc.name, func(t *testing.T) {
			agent := newLoopAgent(t, tc.client, withRetry(t, tc.model)...)
			agent.instruct(t, "WORK through the files")
			agent.fails(tc.model, unreachable, http.StatusServiceUnavailable, http.StatusBadGateway)
			agent.answer("package a")
			step := agent.send(t)
			require.Equal(t, http.StatusBadGateway, step.status, string(step.body))
			require.Equal(t, []string{tc.model, tc.model}, step.called)
			require.Equal(t, "2", fallbackOf(step.record)["attempts"])
			require.Equal(t, "true", fallbackOf(step.record)["retry_same_model"])
			requireHeld(t, agent.send(t), tc.model)

			agent = newLoopAgent(t, tc.client, withRetry(t, tc.model, tc.other)...)
			agent.instruct(t, "WORK through the files")
			agent.fails(tc.model, unreachable, http.StatusServiceUnavailable, http.StatusServiceUnavailable)
			step = agent.toolTurn(t, "package a")
			require.Equal(t, http.StatusOK, step.status, string(step.body))
			require.Equal(t, []string{tc.model, tc.model, tc.other}, step.called)
		})
	}
}

// A failure that says something about the request, or that its client waits out
// by itself, gets no retry, and nothing does without the failover.
func TestWhatGetsNoRetry(t *testing.T) {
	refusal := `{"type":"error","error":{"type":"api_error","message":"Internal server error"}}`
	for name, tc := range map[string]struct {
		status int
		off    bool
	}{
		"a rate limit":                  {status: http.StatusTooManyRequests},
		"a server error with a reason":  {status: http.StatusInternalServerError},
		"a time-out behind the gateway": {status: http.StatusGatewayTimeout},
		"without the failover":          {status: http.StatusServiceUnavailable, off: true},
	} {
		t.Run(name, func(t *testing.T) {
			edits := withRetry(t, "claude-a")
			if tc.off {
				edits = edits[:1]
			}
			agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, edits...)
			agent.instruct(t, "WORK through the files")
			agent.fails("claude-a", refusal, tc.status)
			step := agent.toolTurn(t, "package a")
			require.Equal(t, tc.status, step.status)
			require.Equal(t, []string{"claude-a"}, step.called)
			require.Empty(t, fallbackOf(step.record))
		})
	}
}

func TestWhichFailuresComeBeforeAnAnswer(t *testing.T) {
	for name, tc := range map[string]struct {
		failure attemptFailure
		want    bool
	}{
		"overloaded, with a body":  {attemptFailure{status: 529, body: []byte("{}")}, true},
		"unavailable, body unread": {attemptFailure{status: 503, unread: true}, true},
		"an empty 500":             {attemptFailure{status: 500}, true},
		"a 500, body unread":       {attemptFailure{status: 500, unread: true}, false},
		"a 500 with a body":        {attemptFailure{status: 500, body: []byte("{}")}, false},
		"a connection reset":       {attemptFailure{status: 503, local: true, failure: "reset"}, true},
		"our own time-out":         {attemptFailure{status: 504, local: true, failure: "timeout"}, false},
		"unavailable, at last":     {attemptFailure{status: 503, took: sameModelRetryWithin}, true},
		"unavailable, too late":    {attemptFailure{status: 503, took: sameModelRetryWithin + time.Second}, false},
		"a refusal":                {attemptFailure{status: 400}, false},
	} {
		require.Equal(t, tc.want, tc.failure.beforeAnswer(), name)
	}
}

// retrySession is a request routed to the first of these models, with the
// session policy's failover on.
func retrySession(t *testing.T, policy fallback.FallbackPolicy, models ...string) *routingSession {
	t.Helper()
	session := nativeFallbackSession(t, policy, models...)
	enabled := true
	session.router.Config.RouterLearning.Protection.SessionPolicy = &config.SessionPolicyConfig{
		Enabled: &enabled, Failover: config.SessionFailoverConfig{Enabled: &enabled},
	}
	session.ctx.VSRSelectedCandidate = &session.ctx.VSREligibleModelRefs[0]
	return session
}

// A client that has waited long for a failure does not wait as long again.
func TestALateFailureGetsNoRetry(t *testing.T) {
	late := failedWith(http.StatusServiceUnavailable, unreachable)
	late.Duration = sameModelRetryWithin + time.Second
	step, err := retrySession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1").Fallback().Next(t.Context(), late)
	require.NoError(t, err)
	require.NotNil(t, step.Call)
	require.Equal(t, "model-fallback-1", step.Call.Route)

	step, err = retrySession(t, fallback.DefaultPolicy(), "model-primary").Fallback().Next(t.Context(), late)
	require.NoError(t, err)
	require.Nil(t, step.Call)
}

// The retry of a request without a fallback has the time of its first try, not
// that of a fallback's candidate, which a policy that is off still names.
func TestARetryWithoutAFallbackHasTheTimeOfTheFirstTry(t *testing.T) {
	session := retrySession(t, fallback.DefaultPolicy(), "model-primary")
	step, err := session.Fallback().Next(t.Context(), failedWith(http.StatusServiceUnavailable, unreachable))
	require.NoError(t, err)
	require.NotNil(t, step.Call)
	require.Equal(t, "model-primary", step.Call.Route)
	require.Zero(t, step.Call.ResponseStartDeadline)
}
