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
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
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

// fails has model answer its next calls with these statuses, headers and body.
func (agent *loopAgent) fails(model string, header map[string]string, body string, statuses ...int) {
	answers := agent.h.backend.answer
	agent.h.backend.answer = func(w http.ResponseWriter, r *http.Request, request map[string]any) bool {
		if request["model"] != model || len(statuses) == 0 {
			return answers(w, r, request)
		}
		for name, value := range header {
			w.Header().Set(name, value)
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

// What a provider answers when it failed by itself.
const (
	anthropicFailed = `{"type":"error","error":{"type":"api_error","message":"Internal server error"},"request_id":"req_1"}`
	openAIFailed    = `{"error":{"message":"The server had an error while processing your request.","type":"server_error","param":null,"code":null}}`
)

var retryClients = []struct {
	name                 string
	client               llmprotocol.WireFormat
	model, other, failed string
}{
	{"messages", llmprotocol.AnthropicMessagesV1, "claude-a", "chat-a", anthropicFailed},
	{"responses", llmprotocol.OpenAIResponsesV1, "gpt-a", "claude-a", openAIFailed},
	{"chat", llmprotocol.OpenAIChatV1, "chat-a", "claude-a", openAIFailed},
}

// An error that passes costs a loop nothing but the moment: the same model gets
// the same request again, whether or not the decision has another model.
func TestALoopStaysOnItsModelThroughAPassingError(t *testing.T) {
	for _, tc := range retryClients {
		for name, models := range map[string][]string{"alone": {tc.model}, "with another": {tc.model, tc.other}} {
			for status, body := range map[int]string{
				http.StatusInternalServerError: tc.failed, http.StatusBadGateway: unreachable, http.StatusServiceUnavailable: unreachable,
			} {
				t.Run(tc.name+"/"+name+"/"+http.StatusText(status), func(t *testing.T) {
					agent := newLoopAgent(t, tc.client, withRetry(t, models...)...)
					agent.instruct(t, "WORK through the files")
					agent.fails(tc.model, nil, body, status)
					step := agent.toolTurn(t, "package a")
					require.Equal(t, http.StatusOK, step.status, string(step.body))
					require.Equal(t, []string{tc.model, tc.model}, step.called)
					again := step.bodies[1]
					delete(again, "stream") // which only the second try has a deadline for
					delete(again, "stream_options")
					require.Equal(t, step.bodies[0], again)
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
// fallback, or to the client with the failure that came last and what it says
// about another try.
func TestAFailedRetryEndsTheRequestOrFallsBack(t *testing.T) {
	for _, tc := range retryClients {
		t.Run(tc.name, func(t *testing.T) {
			agent := newLoopAgent(t, tc.client, withRetry(t, tc.model)...)
			agent.instruct(t, "WORK through the files")
			agent.fails(tc.model, map[string]string{"retry-after-ms": "300"}, unreachable, http.StatusServiceUnavailable, http.StatusBadGateway)
			agent.answer("package a")
			step := agent.send(t)
			require.Equal(t, http.StatusBadGateway, step.status, string(step.body))
			require.Equal(t, "300", step.header.Get("retry-after-ms"))
			require.Equal(t, []string{tc.model, tc.model}, step.called)
			require.Equal(t, "2", fallbackOf(step.record)["attempts"])
			require.Equal(t, "true", fallbackOf(step.record)["retry_same_model"])
			requireHeld(t, agent.send(t), tc.model)

			agent = newLoopAgent(t, tc.client, withRetry(t, tc.model, tc.other)...)
			agent.instruct(t, "WORK through the files")
			agent.fails(tc.model, nil, unreachable, http.StatusServiceUnavailable, http.StatusServiceUnavailable)
			step = agent.toolTurn(t, "package a")
			require.Equal(t, http.StatusOK, step.status, string(step.body))
			require.Equal(t, []string{tc.model, tc.model, tc.other}, step.called)
		})
	}
}

// A wait that a fallback's candidate asks for is not the client's, whose next
// request may go to another model.
func TestAFallbacksWaitIsNotTheClients(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withRetry(t, "claude-a", "chat-a")...)
	agent.instruct(t, "WORK through the files")
	agent.fails("claude-a", nil, unreachable, http.StatusServiceUnavailable, http.StatusServiceUnavailable)
	agent.fails("chat-a", map[string]string{"retry-after": "30"}, openAIFailed, http.StatusTooManyRequests)
	agent.answer("package a")
	step := agent.send(t)
	require.Equal(t, http.StatusTooManyRequests, step.status, string(step.body))
	require.Equal(t, []string{"claude-a", "claude-a", "chat-a"}, step.called)
	require.Empty(t, step.header.Get("retry-after"))
}

// The retry waits a moment, or as long as the failed reply asks while that is
// short.
func TestARetryWaitsAsLongAsTheReplyAsks(t *testing.T) {
	for _, models := range [][]string{{"claude-a"}, {"claude-a", "chat-a"}} {
		for asks, wait := range map[string]time.Duration{"0": sameModelRetryDelay, "1": time.Second} {
			agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withRetry(t, models...)...)
			agent.instruct(t, "WORK through the files")
			agent.fails("claude-a", map[string]string{"retry-after": asks}, unreachable, http.StatusServiceUnavailable)
			started := time.Now()
			step := agent.toolTurn(t, "package a")
			require.Equal(t, http.StatusOK, step.status, string(step.body))
			require.Equal(t, []string{"claude-a", "claude-a"}, step.called)
			require.GreaterOrEqual(t, time.Since(started), wait)
		}
	}
}

// A wait that the request has no time for is not begun.
func TestAWaitBeyondTheRequestsTimeGetsNoRetry(t *testing.T) {
	policy := fallback.DefaultEnabledPolicy()
	policy.TotalTimeout = time.Second
	session := retrySession(t, policy, "model-primary", "model-fallback-1")
	session.ctx.ProcessingStartTime = time.Now()
	failed := failedWith(http.StatusServiceUnavailable, unreachable)
	failed.Header = routing.Header{{Name: "retry-after", Value: "2"}}
	step, err := session.Fallback().Next(t.Context(), failed)
	require.NoError(t, err)
	require.NotNil(t, step.Call)
	require.Equal(t, "model-fallback-1", step.Call.Route)
}

// A failure that lasts, that its client waits out by itself, or that its
// provider doesn't want to see again, or not soon, gets no retry, whatever its
// body, and nothing does without the failover. The client hears what the
// provider says about another try.
func TestWhatGetsNoRetry(t *testing.T) {
	for name, tc := range map[string]struct {
		status int
		says   map[string]string // headers of the reply
		off    bool
	}{
		"a rate limit":                       {status: http.StatusTooManyRequests},
		"a request not to be sent again":     {status: http.StatusInternalServerError, says: map[string]string{"x-should-retry": "false"}},
		"an overload that lasts":             {status: statusOverloaded, says: map[string]string{"retry-after": "3"}},
		"something the provider cannot do":   {status: http.StatusNotImplemented},
		"a time-out behind the gateway":      {status: http.StatusGatewayTimeout},
		"a version of HTTP it does not have": {status: http.StatusHTTPVersionNotSupported},
		"without the failover":               {status: http.StatusServiceUnavailable, off: true},
	} {
		for sent, body := range map[string]string{"with a body": anthropicFailed, "empty": ""} {
			t.Run(name+"/"+sent, func(t *testing.T) {
				edits := withRetry(t, "claude-a")
				if tc.off {
					edits = edits[:1]
				}
				agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, edits...)
				agent.instruct(t, "WORK through the files")
				agent.fails("claude-a", tc.says, body, tc.status)
				step := agent.toolTurn(t, "package a")
				require.Equal(t, tc.status, step.status)
				for header, value := range tc.says {
					require.Equal(t, value, step.header.Get(header))
				}
				require.Equal(t, []string{"claude-a"}, step.called)
				require.Empty(t, fallbackOf(step.record))
			})
		}
	}
}

func TestWhichFailuresComeBeforeAnAnswer(t *testing.T) {
	for name, tc := range map[string]struct {
		failure attemptFailure
		want    bool
	}{
		"a server error":        {attemptFailure{status: 500}, true},
		"overloaded":            {attemptFailure{status: 529}, true},
		"told not to":           {attemptFailure{status: 503, hint: retryHint{never: true}}, false},
		"told to wait a little": {attemptFailure{status: 503, hint: retryHint{after: sameModelRetryLongest}}, true},
		"told to wait for long": {attemptFailure{status: 503, hint: retryHint{after: sameModelRetryLongest + time.Millisecond}}, false},
		"not implemented":       {attemptFailure{status: 501}, false},
		"a time-out behind it":  {attemptFailure{status: 504}, false},
		"a connection reset":    {attemptFailure{status: 503, local: true, failure: "reset"}, true},
		"our own time-out":      {attemptFailure{status: 504, local: true, failure: "timeout"}, false},
		"unavailable, at last":  {attemptFailure{status: 503, took: sameModelRetryWithin}, true},
		"unavailable, too late": {attemptFailure{status: 503, took: sameModelRetryWithin + time.Second}, false},
		"a refusal":             {attemptFailure{status: 400}, false},
	} {
		require.Equal(t, tc.want, tc.failure.beforeAnswer(), name)
	}
}

// A reply's headers are read as the providers' own clients read them:
// milliseconds before seconds, and a date as well.
func TestWhatAReplySaysAboutAnotherTry(t *testing.T) {
	for name, tc := range map[string]struct {
		says map[string]string
		want retryHint
	}{
		"nothing":                       {nil, retryHint{}},
		"to come again":                 {map[string]string{"x-should-retry": "true"}, retryHint{}},
		"not to come again":             {map[string]string{"x-should-retry": "false"}, retryHint{never: true}},
		"seconds":                       {map[string]string{"retry-after": "7"}, retryHint{after: 7 * time.Second}},
		"milliseconds":                  {map[string]string{"retry-after-ms": "1500", "retry-after": "7"}, retryHint{after: 1500 * time.Millisecond}},
		"milliseconds that are nothing": {map[string]string{"retry-after-ms": "soon", "retry-after": "7"}, retryHint{after: 7 * time.Second}},
		"a time that is past":           {map[string]string{"retry-after": "Tue, 29 Dec 2026 00:00:00 GMT"}, retryHint{}},
	} {
		require.Equal(t, tc.want, readRetryHint(func(header string) string { return tc.says[header] }), name)
	}
	later := time.Now().Add(time.Hour).UTC().Format(http.TimeFormat)
	require.Greater(t, readRetryHint(func(string) string { return later }).after, sameModelRetryLongest)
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
