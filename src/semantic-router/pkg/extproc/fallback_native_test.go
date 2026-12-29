package extproc

import (
	"context"
	"net/http"
	"strconv"
	"testing"
	"time"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/inflight"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/principal"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

// nativeFallbackSession is a session whose primary dispatch went to
// model-primary, with the given models eligible in order.
func nativeFallbackSession(t *testing.T, policy fallback.FallbackPolicy, eligible ...string) *routingSession {
	t.Helper()
	router, _ := setupFallbackTestRouter(t, policy)
	return &routingSession{
		router: router,
		ctx:    testFallbackRequestContext("model-primary", eligible),
		clientHeader: routing.Header{
			{Name: ":method", Value: "POST"},
			{Name: ":path", Value: "/v1/chat/completions"},
			{Name: "content-type", Value: "application/json"},
			{Name: "x-client-trace", Value: "kept"},
		},
	}
}

func failedWith(status int, body string) routing.Outcome {
	return routing.Outcome{Route: "model-primary", Status: status, Body: []byte(body), Duration: time.Millisecond}
}

func TestNativeFallbackTakesTheResponsePhaseFallbackOff(t *testing.T) {
	session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
	ctx := session.ctx
	require.True(t, session.router.shouldAttemptFallback(ctx))

	session.Fallback()
	require.False(t, session.router.shouldAttemptFallback(ctx))
	ctx.UpstreamStatusCode = http.StatusServiceUnavailable
	require.Nil(t, session.router.maybeExecuteFallback([]byte("unavailable"), true, ctx))
	require.Nil(t, ctx.FallbackRecord, "the response phase must not start a second chain")
}

func TestNativeFallbackCanUsePrimaryStatus(t *testing.T) {
	policy := fallback.DefaultEnabledPolicy()
	policy.RetryableStatusCodes = []int{400, 413, 429}
	session := nativeFallbackSession(t, policy, "model-primary", "model-fallback-1")
	f := session.Fallback().(routing.PrimaryStatusFallback)
	require.True(t, f.CanUsePrimaryStatus(http.StatusTooManyRequests))
	require.False(t, f.CanUsePrimaryStatus(http.StatusServiceUnavailable))
	require.False(t, f.CanUsePrimaryStatus(http.StatusBadRequest))
	require.False(t, f.CanUsePrimaryStatus(http.StatusRequestEntityTooLarge))
}

func TestNativeFallbackBodySkippedDoesNotTreatUnreadBodyAsEmpty(t *testing.T) {
	policy := fallback.DefaultEnabledPolicy()
	policy.RetryableStatusCodes = []int{http.StatusInternalServerError, http.StatusServiceUnavailable}
	newFailoverSession := func() *routingSession {
		session := nativeFallbackSession(t, policy, "model-primary", "model-fallback-1")
		enabled := true
		session.router.Config.RouterLearning.Protection.SessionPolicy = &config.SessionPolicyConfig{
			Enabled: &enabled, Failover: config.SessionFailoverConfig{Enabled: &enabled},
		}
		session.ctx.VSRSelectedCandidate = &session.ctx.VSREligibleModelRefs[0]
		return session
	}

	t.Run("skipped 500 body skips same-model retry", func(t *testing.T) {
		session := newFailoverSession()
		step, err := session.Fallback().Next(t.Context(), routing.Outcome{
			Route: "model-primary", Status: http.StatusInternalServerError, BodySkipped: true, Duration: time.Millisecond,
		})
		require.NoError(t, err)
		require.NotNil(t, step.Call)
		require.Equal(t, "model-fallback-1", step.Call.Route)
	})

	t.Run("503 retries same model whatever its body", func(t *testing.T) {
		session := newFailoverSession()
		step, err := session.Fallback().Next(t.Context(), routing.Outcome{
			Route: "model-primary", Status: http.StatusServiceUnavailable, BodySkipped: true, Duration: time.Millisecond,
		})
		require.NoError(t, err)
		require.NotNil(t, step.Call)
		require.Equal(t, "model-primary", step.Call.Route)
	})

	t.Run("proven-empty 500 still retries same model", func(t *testing.T) {
		session := newFailoverSession()
		step, err := session.Fallback().Next(t.Context(), routing.Outcome{
			Route: "model-primary", Status: http.StatusInternalServerError, BodySkipped: false, Duration: time.Millisecond,
		})
		require.NoError(t, err)
		require.NotNil(t, step.Call)
		require.Equal(t, "model-primary", step.Call.Route)
	})

	t.Run("unread 4xx escalation body is not marked as empty escalation failure", func(t *testing.T) {
		session := nativeFallbackSession(t, policy, "model-primary", "model-fallback-1")
		session.ctx.ladderMove = headers.LadderMoveModelUp
		f := session.Fallback().(*sessionFallback)

		skipped := f.failedAttempt(routing.Outcome{
			Route: "model-primary", Status: http.StatusRequestTimeout, BodySkipped: true, Duration: time.Millisecond,
		})
		require.False(t, skipped.EscalationFailure)

		empty := f.failedAttempt(routing.Outcome{
			Route: "model-primary", Status: http.StatusRequestTimeout, BodySkipped: false, Duration: time.Millisecond,
		})
		require.True(t, empty.EscalationFailure)
	})
}

func TestNativeFallbackPreparesTheNextCandidate(t *testing.T) {
	session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
	ctx := session.ctx
	primaryRequest := ctx.SemanticRequest

	step, err := session.Fallback().Next(context.Background(), failedWith(http.StatusServiceUnavailable, "unavailable"))
	require.NoError(t, err)
	require.NotNil(t, step.Call)
	require.Nil(t, step.Immediate)
	require.Equal(t, "model-fallback-1", step.Call.Route)
	require.Equal(t, "POST", step.Call.Request.Header.Get(":method"))
	require.Equal(t, "kept", step.Call.Request.Header.Get("x-client-trace"))
	require.Equal(t, "model-fallback-1", step.Call.Request.Header.Get(routing.RouteHeader))
	require.Contains(t, string(step.Call.Request.Body), `"model":"model-fallback-1"`)

	// The context switches to the candidate only when the candidate succeeds.
	require.Equal(t, "model-primary", ctx.VSRSelectedModel)
	require.Same(t, primaryRequest, ctx.SemanticRequest)
	require.Len(t, ctx.FallbackRecord.Attempts, 1)
	require.Equal(t, "upstream returned status 503: unavailable", ctx.FallbackRecord.Attempts[0].ErrorMessage)
	require.False(t, ctx.FallbackAuditRecorded)
}

func TestNativeFallbackCanceledBeforeDispatch(t *testing.T) {
	const primary, next = "model-primary", "model-fallback-1"
	session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), primary, next)
	session.ctx.InflightModel, session.ctx.InflightToken = primary, inflight.Begin(primary)
	defer session.Close(context.Canceled)
	other := inflight.Begin(next)
	defer inflight.End(next, other)

	step, err := session.Fallback().Next(context.Background(), failedWith(http.StatusServiceUnavailable, "busy"))
	require.NoError(t, err)
	require.NotNil(t, step.Call)
	require.Equal(t, 2, inflight.Get(next))

	session.Close(context.Canceled)
	require.Zero(t, inflight.Get(primary))
	require.Equal(t, 1, inflight.Get(next))
}

func TestNativeFallbackTracksInflightUntilStreamCloses(t *testing.T) {
	const primary, first, second = "model-primary", "model-fallback-1", "model-fallback-2"
	session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), primary, first, second)
	streamRequested(session.ctx)
	session.ctx.InflightModel, session.ctx.InflightToken = primary, inflight.Begin(primary)
	defer session.Close(context.Canceled)
	other := inflight.Begin(second)
	defer inflight.End(second, other)

	chain := session.Fallback()
	step, err := chain.Next(context.Background(), failedWith(http.StatusServiceUnavailable, "busy"))
	require.NoError(t, err)
	require.NotNil(t, step.Call)
	require.Zero(t, inflight.Get(primary))
	require.Equal(t, 1, inflight.Get(first))

	step, err = chain.Next(context.Background(), failedWith(http.StatusBadGateway, "unavailable"))
	require.NoError(t, err)
	require.NotNil(t, step.Call)
	require.Zero(t, inflight.Get(first))
	require.Equal(t, 2, inflight.Get(second))

	_, err = session.ResponseHeaders(routing.Header{
		{Name: ":status", Value: "200"}, {Name: "content-type", Value: "text/event-stream"},
	}, false)
	require.NoError(t, err)
	require.Equal(t, 2, inflight.Get(second))
	session.Close(context.Canceled)
	require.Equal(t, 1, inflight.Get(second))
}

func TestNativeFallbackRecordsSuccessOnlyAfterAcceptingTheBody(t *testing.T) {
	session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
	ctx := session.ctx
	step, err := session.Fallback().Next(context.Background(), failedWith(http.StatusServiceUnavailable, "unavailable"))
	require.NoError(t, err)
	require.NotNil(t, step.Call)

	session.fallback.beginResponse(http.StatusOK)
	require.Equal(t, "model-fallback-1", ctx.VSRSelectedModel)
	require.Len(t, ctx.FallbackRecord.Attempts, 1)
	require.Empty(t, ctx.FallbackRecord.FinalStatus)
	require.False(t, ctx.FallbackAuditRecorded)

	session.router.finishNativeFallbackResponse(ctx, "")
	require.Equal(t, "model-fallback-1", ctx.RequestModel)
	require.Equal(t, headers.ResponsePathFallback, ctx.ResponsePath)
	require.Equal(t, "succeeded", ctx.FallbackRecord.FinalStatus)
	require.Len(t, ctx.FallbackRecord.Attempts, 2)
	require.True(t, ctx.FallbackAuditRecorded)

	// A later completion cannot record a second attempt.
	session.router.finishNativeFallbackResponse(ctx, "")
	require.Len(t, ctx.FallbackRecord.Attempts, 2)
}

// The candidate's success belongs to the candidate's backend. The primary
// failed and was never seen to succeed, so its breaker stays open and the next
// request's chain skips it, as behind Envoy.
func TestNativeFallbackSuccessLeavesThePrimaryBreakerOpen(t *testing.T) {
	policy := fallback.DefaultEnabledPolicy()
	policy.CircuitBreaker.ConsecutiveFailures = 1
	policy.CircuitBreaker.MinDistinctSessions = 1
	session := nativeFallbackSession(t, policy, "model-primary", "model-fallback-1")
	ctx := session.ctx
	_, err := session.router.prepareProviderDispatch(ctx.SemanticRequest, "model-primary", "", false, ctx)
	require.NoError(t, err)
	breaker := session.router.FallbackOrchestrator.CircuitBreaker()

	step, err := session.Fallback().Next(context.Background(), failedWith(http.StatusServiceUnavailable, "unavailable"))
	require.NoError(t, err)
	require.NotNil(t, step.Call)
	require.Equal(t, fallback.StateOpen, breaker.GetState("backend-primary"))

	_, err = session.ResponseHeaders(routing.Header{{Name: ":status", Value: "200"}, {Name: "content-type", Value: "application/json"}}, false)
	require.NoError(t, err)
	require.Equal(t, "model-fallback-1", ctx.VSRSelectedModel)
	require.Equal(t, fallback.StateOpen, breaker.GetState("backend-primary"), "the candidate's success closed the failed primary's breaker")
	require.Equal(t, fallback.StateClosed, breaker.GetState("backend-fallback-1"))
}

func TestNativeFallbackEndsWithThePrimaryContext(t *testing.T) {
	session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
	ctx := session.ctx
	primaryRequest, primaryCandidate := ctx.SemanticRequest, ctx.VSRSelectedCandidate
	chain := session.Fallback()

	step, err := chain.Next(context.Background(), failedWith(http.StatusServiceUnavailable, "unavailable"))
	require.NoError(t, err)
	require.NotNil(t, step.Call)
	step, err = chain.Next(context.Background(), failedWith(http.StatusBadGateway, "bad gateway"))
	require.NoError(t, err)
	require.Nil(t, step.Call, "every eligible candidate was tried")
	require.NotNil(t, step.Immediate, "the client gets the last candidate's outcome")
	require.Equal(t, http.StatusBadGateway, step.Immediate.Status)

	require.Equal(t, "model-primary", ctx.VSRSelectedModel)
	require.Same(t, primaryRequest, ctx.SemanticRequest)
	require.Equal(t, primaryCandidate, ctx.VSRSelectedCandidate)
	require.Len(t, ctx.FallbackRecord.Attempts, 2)
	require.Equal(t, "model-fallback-1", ctx.FallbackRecord.Attempts[1].Model)
	require.Equal(t, "bad gateway", ctx.FallbackRecord.Attempts[1].ErrorMessage)
	require.True(t, ctx.FallbackAuditRecorded)

	session.fallback.beginResponse(http.StatusOK)
	session.router.finishNativeFallbackResponse(session.ctx, "")
	require.Equal(t, "model-primary", ctx.VSRSelectedModel, "no candidate is in flight once the chain ended")
}

// pkg/upstream hands the fallback a failed reply's bytes as the provider sent
// them. A gzip reply is recorded decoded, as the response-phase fallback
// records it, even when the excerpt was cut short; one that does not decode is
// recorded without a body, as the response phase continues an undecodable
// error reply with none.
func TestNativeFallbackRecordsAGzipFailureDecoded(t *testing.T) {
	gzipFailure := func(status int, body []byte) routing.Outcome {
		outcome := failedWith(status, "")
		outcome.Header = routing.Header{{Name: "content-encoding", Value: "gzip"}}
		outcome.Body = body
		return outcome
	}
	whole := gzipBytes(t, []byte("unavailable"))
	for _, tc := range []struct {
		name, want string
		body       []byte
	}{
		{name: "whole", body: whole, want: "upstream returned status 503: unavailable"},
		{name: "cut_short", body: whole[:len(whole)-8], want: "upstream returned status 503: unavailable"},
		{name: "undecodable", body: []byte("not gzip"), want: "upstream returned status 503"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
			chain := session.Fallback()
			step, err := chain.Next(context.Background(), gzipFailure(http.StatusServiceUnavailable, tc.body))
			require.NoError(t, err)
			require.NotNil(t, step.Call)
			_, err = chain.Next(context.Background(), gzipFailure(http.StatusBadGateway, gzipBytes(t, []byte("bad gateway"))))
			require.NoError(t, err)

			attempts := session.ctx.FallbackRecord.Attempts
			require.Len(t, attempts, 2)
			require.Equal(t, tc.want, attempts[0].ErrorMessage)
			require.Equal(t, "bad gateway", attempts[1].ErrorMessage)
		})
	}
}

func TestNativeFallbackBoundsACandidateLikeTheResponsePhase(t *testing.T) {
	candidate := func(t *testing.T, session *routingSession) *routing.Call {
		t.Helper()
		step, err := session.Fallback().Next(context.Background(), failedWith(http.StatusServiceUnavailable, "unavailable"))
		require.NoError(t, err)
		require.NotNil(t, step.Call)
		return step.Call
	}
	policy := fallback.DefaultEnabledPolicy()
	policy.PerAttemptTimeout = 2 * time.Second

	t.Run("per-attempt timeout", func(t *testing.T) {
		session := nativeFallbackSession(t, policy, "model-primary", "model-fallback-1")
		call := candidate(t, session)
		require.Equal(t, session.fallback.sent.Add(2*time.Second), call.ResponseStartDeadline)
		require.Empty(t, call.Reliability)
	})
	t.Run("a tighter decision per-try timeout stays", func(t *testing.T) {
		session := nativeFallbackSession(t, policy, "model-primary", "model-fallback-1")
		session.ctx.VSRSelectedDecision = &config.Decision{
			Name: "d", Reliability: &config.DecisionReliability{PerTryTimeout: "1s", RetryOn: "reset"},
		}
		call := candidate(t, session)
		require.Equal(t, session.fallback.sent.Add(2*time.Second), call.ResponseStartDeadline)
		require.Len(t, call.Reliability, 1)
		require.NotNil(t, call.Reliability[0].PerTryTimeout)
		require.Equal(t, time.Second, *call.Reliability[0].PerTryTimeout)
	})
	t.Run("a looser provider per-try timeout needs no override", func(t *testing.T) {
		session := nativeFallbackSession(t, policy, "model-primary", "model-fallback-1")
		params := session.router.Config.ModelConfig["model-fallback-1"]
		params.Reliability.PerTryTimeout = "5s"
		session.router.Config.ModelConfig["model-fallback-1"] = params
		call := candidate(t, session)
		require.Equal(t, session.fallback.sent.Add(2*time.Second), call.ResponseStartDeadline)
		require.Empty(t, call.Reliability)
	})
	t.Run("what is left of the total timeout", func(t *testing.T) {
		bounded := policy
		bounded.TotalTimeout = 3 * time.Second
		session := nativeFallbackSession(t, bounded, "model-primary", "model-fallback-1")
		session.ctx.ProcessingStartTime = time.Now().Add(-2500 * time.Millisecond)
		require.Equal(t, session.ctx.ProcessingStartTime.Add(bounded.TotalTimeout), candidate(t, session).ResponseStartDeadline)
	})
	t.Run("no budget, no bound", func(t *testing.T) {
		unbounded := policy
		unbounded.PerAttemptTimeout, unbounded.TotalTimeout = 0, 0
		session := nativeFallbackSession(t, unbounded, "model-primary", "model-fallback-1")
		require.True(t, candidate(t, session).ResponseStartDeadline.IsZero())
	})
}

func TestNativeFallbackStopsWhereThePolicyStops(t *testing.T) {
	t.Run("non-retryable primary response", func(t *testing.T) {
		for _, status := range []int{
			http.StatusBadRequest, http.StatusUnauthorized, http.StatusForbidden,
			http.StatusNotFound, http.StatusUnprocessableEntity, http.StatusInternalServerError,
		} {
			t.Run(strconv.Itoa(status), func(t *testing.T) {
				session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
				openReplay(t, session.router, session.ctx, "model-primary", "")
				const body = `{"error":{"message":"primary error"}}`
				step, err := session.Fallback().Next(t.Context(), failedWith(status, body))
				require.NoError(t, err)
				require.Nil(t, step.Call)
				require.Nil(t, step.Immediate)
				require.Len(t, session.ctx.FallbackRecord.Attempts, 1)

				_, err = session.ResponseHeaders(routing.Header{
					{Name: ":status", Value: strconv.Itoa(status)},
					{Name: "content-type", Value: "application/json"},
				}, false)
				require.NoError(t, err)
				_, err = session.ResponseBody([]byte(body), true)
				require.NoError(t, err)
				session.Close(nil)

				requireReplayEnd(t, session.router, session.ctx, routerreplay.LifecycleFailed, "upstream_error_response", status)
				record, _ := session.router.ReplayRecorder.GetRecord(session.ctx.RouterReplayID)
				require.Empty(t, fallbackOutcomes(record))
			})
		}
	})
	t.Run("non-retryable local reply", func(t *testing.T) {
		policy := fallback.DefaultEnabledPolicy()
		policy.RetryableStatusCodes = []int{http.StatusBadGateway}
		session := nativeFallbackSession(t, policy, "model-primary", "model-fallback-1")
		openReplay(t, session.router, session.ctx, "model-primary", "")
		local := &routing.LocalReply{Status: http.StatusServiceUnavailable, Failure: "connect_failure"}
		step, err := session.Fallback().Next(t.Context(), routing.Outcome{
			Route: "model-primary", Status: local.Status, Local: true, Failure: local.Failure,
		})
		require.NoError(t, err)
		require.Nil(t, step.Call)
		session.Close(local)

		requireReplayEnd(t, session.router, session.ctx, routerreplay.LifecycleFailed, "upstream_connect_failure", local.Status)
		record, _ := session.router.ReplayRecorder.GetRecord(session.ctx.RouterReplayID)
		outcomes := fallbackOutcomes(record)
		require.Len(t, outcomes, 1)
		require.Equal(t, "non_retryable", outcomes[0].Reason)
	})
	t.Run("total timeout spent", func(t *testing.T) {
		policy := fallback.DefaultEnabledPolicy()
		policy.TotalTimeout = 50 * time.Millisecond
		session := nativeFallbackSession(t, policy, "model-primary", "model-fallback-1")
		session.ctx.ProcessingStartTime = time.Now().Add(-time.Second)
		step, err := session.Fallback().Next(context.Background(), failedWith(http.StatusServiceUnavailable, "unavailable"))
		require.NoError(t, err)
		require.Nil(t, step.Call)
		require.Equal(t, "total_deadline_exceeded", session.ctx.FallbackRecord.FinalStatus)
	})
	t.Run("one eligible model", func(t *testing.T) {
		session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary")
		step, err := session.Fallback().Next(context.Background(), failedWith(http.StatusServiceUnavailable, "unavailable"))
		require.NoError(t, err)
		require.Nil(t, step.Call)
		require.Nil(t, session.ctx.FallbackRecord)
	})
	t.Run("ended session", func(t *testing.T) {
		session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), "model-primary", "model-fallback-1")
		chain := session.Fallback()
		session.closed = true
		_, err := chain.Next(context.Background(), failedWith(http.StatusServiceUnavailable, "unavailable"))
		require.ErrorIs(t, err, errSessionEnded)
	})
}

// A candidate whose backend takes the delegated credential the request does
// not carry ends the chain before its call, in both gateways: the client is
// answered 401, as the primary's own dispatch would be, and the candidates
// after it are not tried.
func TestNativeFallbackRefusesADelegatedCandidateLikeTheResponsePhase(t *testing.T) {
	eligible := []string{"model-primary", "model-fallback-1", "model-fallback-2"}
	delegatedFallback := func(router *OpenAIRouter, ctx *RequestContext) {
		router.Config.ProviderProfiles["prof-delegated"] = config.ProviderProfile{
			Type: "openai", BaseURL: "http://127.0.0.1:8002", AuthCredential: config.CredentialDelegated,
		}
		router.Config.VLLMEndpoints[1].ProviderProfileName = "prof-delegated"
		ctx.TraceContext = principal.ForRequest(context.Background(), "")
	}

	session := nativeFallbackSession(t, fallback.DefaultEnabledPolicy(), eligible...)
	delegatedFallback(session.router, session.ctx)
	step, err := session.Fallback().Next(context.Background(), failedWith(http.StatusServiceUnavailable, "unavailable"))
	require.NoError(t, err)
	require.Nil(t, step.Call, "the native chain went on past the delegated candidate")
	require.NotNil(t, step.Immediate)

	router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	ctx := testFallbackRequestContext("model-primary", eligible)
	delegatedFallback(router, ctx)
	ctx.Headers = map[string]string{}
	response, err := router.handleResponseHeaders(&ext_proc.ProcessingRequest_ResponseHeaders{ResponseHeaders: &ext_proc.HttpHeaders{
		Headers: &core.HeaderMap{Headers: []*core.HeaderValue{{Key: ":status", Value: "503"}}},
	}}, ctx)
	require.NoError(t, err)
	envoy := response.GetImmediateResponse()
	require.NotNil(t, envoy, "the response-phase fallback did not answer the client")

	require.Equal(t, http.StatusUnauthorized, step.Immediate.Status)
	require.EqualValues(t, http.StatusUnauthorized, envoy.GetStatus().GetCode())
	require.Contains(t, string(envoy.GetBody()), delegatedCredentialCode)
	require.Equal(t, string(envoy.GetBody()), string(step.Immediate.Body))
	for _, record := range []*fallback.ExecutionRecord{session.ctx.FallbackRecord, ctx.FallbackRecord} {
		require.Len(t, record.Attempts, 1, "only the primary was called")
		require.Equal(t, delegatedCredentialCode, record.FinalStatus)
	}
}
