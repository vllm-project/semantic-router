package upstream

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/budget"
)

// scriptedFallback answers each Next from its steps, then ends the chain, and
// records the outcomes it was shown.
type scriptedFallback struct {
	steps    []routing.FallbackStep
	err      error
	onNext   func()
	outcomes []routing.Outcome
}

func (f *scriptedFallback) Next(_ context.Context, outcome routing.Outcome) (routing.FallbackStep, error) {
	f.outcomes = append(f.outcomes, outcome)
	if f.onNext != nil {
		f.onNext()
	}
	if f.err != nil || len(f.steps) == 0 {
		return routing.FallbackStep{}, f.err
	}
	step := f.steps[0]
	f.steps = f.steps[1:]
	return step, nil
}

func plannedCall(route string, fallback routing.Fallback) *routing.Call {
	return &routing.Call{
		Route: route,
		Request: routing.Request{
			Header: routing.Header{
				{Name: ":method", Value: http.MethodPost},
				{Name: ":path", Value: "/v1/chat/completions"},
				{Name: "content-type", Value: "application/json"},
			},
			Body: []byte(`{"model":"m"}`),
		},
		Fallback: fallback,
	}
}

func answering(status int, body string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}
}

// fallbackSet serves a failing primary cluster and a candidate cluster.
func fallbackSet(t *testing.T, primary, candidate http.HandlerFunc) *Set {
	t.Helper()
	return newSet(t, Options{},
		clusterOf("primary", endpointOf(t, "p", backend(t, primary))),
		clusterOf("candidate", endpointOf(t, "c", backend(t, candidate))))
}

func execute(t *testing.T, set *Set, call *routing.Call) *Result {
	t.Helper()
	result, err := set.Execute(t.Context(), call, "")
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	return result
}

func TestExecuteDoesNotConsultTheFallbackAfterASuccess(t *testing.T) {
	set := fallbackSet(t, answering(http.StatusOK, "primary ok"), answering(http.StatusOK, "unused"))
	fallback := &scriptedFallback{}
	result := execute(t, set, plannedCall("primary", fallback))
	if body, _ := readAll(t, result.Response); body != "primary ok" || result.Hops != 1 {
		t.Fatalf("body = %q after %d hops, want the primary's answer", body, result.Hops)
	}
	if len(fallback.outcomes) != 0 {
		t.Fatalf("fallback saw %d outcomes, want none", len(fallback.outcomes))
	}
}

func TestExecuteSendsTheCandidateTheFallbackPrepares(t *testing.T) {
	set := fallbackSet(t, answering(http.StatusServiceUnavailable, "primary down"), answering(http.StatusOK, "candidate ok"))
	fallback := &scriptedFallback{steps: []routing.FallbackStep{{Call: plannedCall("candidate", nil)}}}
	result := execute(t, set, plannedCall("primary", fallback))

	if body, _ := readAll(t, result.Response); body != "candidate ok" || result.Response.Cluster != "candidate" {
		t.Fatalf("body = %q from %s, want the candidate's answer", body, result.Response.Cluster)
	}
	if result.Hops != 2 || len(fallback.outcomes) != 1 {
		t.Fatalf("hops = %d, outcomes = %d; want 2 and 1", result.Hops, len(fallback.outcomes))
	}
	outcome := fallback.outcomes[0]
	if outcome.Route != "primary" || outcome.Status != http.StatusServiceUnavailable ||
		string(outcome.Body) != "primary down" || outcome.Local || outcome.Header.Get("content-length") == "" {
		t.Fatalf("outcome = %+v, want the primary's 503 with its body and headers", outcome)
	}
}

func TestExecuteDoesNotHideFallbackBudgetExhaustion(t *testing.T) {
	var candidateCalls atomic.Int64
	set := fallbackSet(t, answering(http.StatusServiceUnavailable, "primary down"), func(w http.ResponseWriter, _ *http.Request) {
		candidateCalls.Add(1)
		w.WriteHeader(http.StatusOK)
	})
	ctx, ledger := budget.WithLimit(context.Background(), 1)
	fallback := &scriptedFallback{steps: []routing.FallbackStep{{Call: plannedCall("candidate", nil)}}}
	result, err := set.Execute(ctx, plannedCall("primary", fallback), "")
	if result != nil || !errors.Is(err, budget.ErrExhausted) {
		t.Fatalf("result=%v error=%v, want budget exhaustion", result, err)
	}
	if candidateCalls.Load() != 0 || ledger.Used() != 1 {
		t.Fatalf("candidate calls=%d ledger=%d, want 0 and 1", candidateCalls.Load(), ledger.Used())
	}
}

func TestExecuteReturnsThePrimaryFailureWholeWhenTheChainEnds(t *testing.T) {
	large := strings.Repeat("x", fallbackBodyLimit+4096)
	set := fallbackSet(t, answering(http.StatusServiceUnavailable, large), answering(http.StatusBadGateway, "candidate down"))
	fallback := &scriptedFallback{steps: []routing.FallbackStep{{Call: plannedCall("candidate", nil)}}}
	result := execute(t, set, plannedCall("primary", fallback))

	body, err := readAll(t, result.Response)
	if err != nil || body != large || result.Response.Cluster != "primary" ||
		result.Response.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("got %d from %s with %d body bytes (%v), want the primary's whole failure",
			result.Response.StatusCode, result.Response.Cluster, len(body), err)
	}
	if len(fallback.outcomes) != 2 || len(fallback.outcomes[0].Body) != fallbackBodyLimit ||
		fallback.outcomes[1].Route != "candidate" || fallback.outcomes[1].Status != http.StatusBadGateway {
		t.Fatalf("outcomes = %d, want the bounded primary and the candidate", len(fallback.outcomes))
	}
}

// answeringInTurn gives each call the next status, with a body that names it.
func answeringInTurn(statuses ...int) http.HandlerFunc {
	var calls atomic.Int64
	return func(w http.ResponseWriter, r *http.Request) {
		status := statuses[calls.Add(1)-1]
		answering(status, http.StatusText(status))(w, r)
	}
}

// A call that is sent again takes the failed one's place, whichever of them
// the client gets in the end.
func TestExecuteReturnsTheLastOfACallThatWasSentAgain(t *testing.T) {
	again := func(route string) routing.FallbackStep {
		return routing.FallbackStep{Call: plannedCall(route, nil), Again: true}
	}
	candidate := routing.FallbackStep{Call: plannedCall("candidate", nil)}
	for name, tc := range map[string]struct {
		steps              []routing.FallbackStep
		primary, candidate []int
		want               string
	}{
		"it answers":                {steps: []routing.FallbackStep{again("primary")}, primary: []int{400, 200}, want: "OK"},
		"it fails otherwise":        {steps: []routing.FallbackStep{again("primary")}, primary: []int{400, 409}, want: "Conflict"},
		"no candidate answers":      {steps: []routing.FallbackStep{again("primary"), candidate}, primary: []int{400, 409}, candidate: []int{403}, want: "Conflict"},
		"it was a candidate's call": {steps: []routing.FallbackStep{candidate, again("candidate")}, primary: []int{409}, candidate: []int{400, 403}, want: "Conflict"},
	} {
		t.Run(name, func(t *testing.T) {
			set := fallbackSet(t, answeringInTurn(tc.primary...), answeringInTurn(tc.candidate...))
			result := execute(t, set, plannedCall("primary", &scriptedFallback{steps: tc.steps}))
			if body, _ := readAll(t, result.Response); body != tc.want || result.Hops != len(tc.primary)+len(tc.candidate) {
				t.Fatalf("body = %q after %d hops, want %q", body, result.Hops, tc.want)
			}
		})
	}
}

// The response-phase fallback accepts only a 2xx from a candidate, so a
// candidate's redirect is a failed attempt, not an answer.
func TestExecuteTreatsACandidatesRedirectAsAFailure(t *testing.T) {
	set := fallbackSet(t, answering(http.StatusServiceUnavailable, "primary down"), answering(http.StatusFound, "moved"))
	fallback := &scriptedFallback{steps: []routing.FallbackStep{{Call: plannedCall("candidate", nil)}}}
	result := execute(t, set, plannedCall("primary", fallback))

	if len(fallback.outcomes) != 2 || fallback.outcomes[1].Status != http.StatusFound {
		t.Fatalf("outcomes = %+v, want the candidate's 302 reported as a failure", fallback.outcomes)
	}
	if body, _ := readAll(t, result.Response); body != "primary down" {
		t.Fatalf("body = %q, want the primary's failure once the chain ends", body)
	}
}

func TestExecuteReturnsThePrimaryFailureWhenTheFallbackFails(t *testing.T) {
	set := fallbackSet(t, answering(http.StatusServiceUnavailable, "primary down"), answering(http.StatusOK, "unused"))
	fallback := &scriptedFallback{err: errors.New("session ended")}
	result := execute(t, set, plannedCall("primary", fallback))
	if body, _ := readAll(t, result.Response); body != "primary down" || result.Hops != 1 {
		t.Fatalf("body = %q after %d hops, want the primary's failure", body, result.Hops)
	}
}

func TestExecuteAnswersWithTheFallbacksImmediateResponse(t *testing.T) {
	set := fallbackSet(t, answering(http.StatusServiceUnavailable, "primary down"), answering(http.StatusOK, "unused"))
	immediate := &routing.Response{Status: http.StatusTooManyRequests, Body: []byte("slow down")}
	fallback := &scriptedFallback{steps: []routing.FallbackStep{{Immediate: immediate}}}
	result := execute(t, set, plannedCall("primary", fallback))
	if result.Immediate != immediate || result.Response != nil {
		t.Fatalf("result = %+v, want the immediate response alone", result)
	}
}

func TestExecuteDescribesALocalReplyToTheFallback(t *testing.T) {
	refused := EndpointSpec{Name: "refused", Scheme: "http", Host: "127.0.0.1", Port: closedPort(t), Weight: 1}
	set := newSet(t, Options{}, clusterOf("primary", refused))
	fallback := &scriptedFallback{}
	result := execute(t, set, plannedCall("primary", fallback))

	outcome := fallback.outcomes[0]
	if !outcome.Local || outcome.Failure != string(KindConnectFailure) || outcome.Status != http.StatusServiceUnavailable {
		t.Fatalf("outcome = %+v, want a local connect-failure reply", outcome)
	}
	if body, _ := readAll(t, result.Response); result.Response.Local == nil ||
		!strings.HasPrefix(body, "upstream connect error") {
		t.Fatalf("response %q, want Envoy's local reply", body)
	}
}

func TestExecuteNeverFallsBackOnceTheResponseIsReturned(t *testing.T) {
	set := fallbackSet(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "1000")
		_, _ = io.WriteString(w, "partial")
		w.(http.Flusher).Flush()
		hijackAndClose(w)
	}, answering(http.StatusOK, "unused"))
	fallback := &scriptedFallback{steps: []routing.FallbackStep{{Call: plannedCall("candidate", nil)}}}
	result := execute(t, set, plannedCall("primary", fallback))

	body, err := readAll(t, result.Response)
	if KindOf(err) != KindReset || body != "partial" {
		t.Fatalf("body = %q, err = %v; want the partial body then a reset", body, err)
	}
	if result.Hops != 1 || len(fallback.outcomes) != 0 {
		t.Fatalf("hops = %d, outcomes = %d; a drop after the headers must not fall back",
			result.Hops, len(fallback.outcomes))
	}
}

func TestExecuteStopsWhenTheClientGoesAway(t *testing.T) {
	set := fallbackSet(t, answering(http.StatusServiceUnavailable, "primary down"), answering(http.StatusOK, "unused"))
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	fallback := &scriptedFallback{steps: []routing.FallbackStep{{Call: plannedCall("candidate", nil)}}, onNext: cancel}
	if _, err := set.Execute(ctx, plannedCall("primary", fallback), ""); KindOf(err) != KindCanceled {
		t.Fatalf("error = %v, want %s", err, KindCanceled)
	}
}

type statusOnlyFallback struct {
	scriptedFallback
	statuses map[int]bool
}

func (f *statusOnlyFallback) CanUsePrimaryStatus(status int) bool {
	return f.statuses[status]
}

func TestExecutePrimaryStatusBodySkipped(t *testing.T) {
	for _, tc := range []struct {
		name        string
		method      string
		handler     func(unblock <-chan struct{}) http.HandlerFunc
		wantEmpty   bool
		wantSkipped bool
		wantBody    string
	}{
		{
			name:   "content-length zero",
			method: http.MethodPost,
			handler: func(<-chan struct{}) http.HandlerFunc {
				return func(w http.ResponseWriter, r *http.Request) {
					_, _ = io.Copy(io.Discard, r.Body)
					w.WriteHeader(http.StatusServiceUnavailable)
				}
			},
			wantEmpty:   true,
			wantSkipped: false,
			wantBody:    "",
		},
		{
			name:   "content-length non-zero",
			method: http.MethodPost,
			handler: func(<-chan struct{}) http.HandlerFunc {
				return func(w http.ResponseWriter, r *http.Request) {
					_, _ = io.Copy(io.Discard, r.Body)
					w.Header().Set("Content-Length", "12")
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = io.WriteString(w, "primary down")
				}
			},
			wantEmpty:   false,
			wantSkipped: true,
			wantBody:    "primary down",
		},
		{
			name:   "chunked",
			method: http.MethodPost,
			handler: func(unblock <-chan struct{}) http.HandlerFunc {
				return func(w http.ResponseWriter, r *http.Request) {
					_, _ = io.Copy(io.Discard, r.Body)
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = io.WriteString(w, "partial")
					w.(http.Flusher).Flush()
					select {
					case <-unblock:
						_, _ = io.WriteString(w, "-tail")
					case <-r.Context().Done():
					case <-time.After(2 * time.Second):
					}
				}
			},
			wantEmpty:   false,
			wantSkipped: true,
			wantBody:    "partial-tail",
		},
		{
			name:   "close-delimited",
			method: http.MethodPost,
			handler: func(<-chan struct{}) http.HandlerFunc {
				return func(w http.ResponseWriter, r *http.Request) {
					_, _ = io.Copy(io.Discard, r.Body)
					conn, rw, err := http.NewResponseController(w).Hijack()
					if err != nil {
						return
					}
					_, _ = rw.WriteString("HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n\r\nclose-delimited")
					_ = rw.Flush()
					_ = conn.Close()
				}
			},
			wantEmpty:   false,
			wantSkipped: true,
			wantBody:    "close-delimited",
		},
		{
			name:   "HEAD with non-zero content-length",
			method: http.MethodHead,
			handler: func(<-chan struct{}) http.HandlerFunc {
				return func(w http.ResponseWriter, _ *http.Request) {
					w.Header().Set("Content-Length", "42")
					w.WriteHeader(http.StatusServiceUnavailable)
				}
			},
			wantEmpty:   true,
			wantSkipped: false,
			wantBody:    "",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			unblock := make(chan struct{})
			set := fallbackSet(t, tc.handler(unblock), answering(http.StatusOK, "unused"))
			fb := &statusOnlyFallback{
				scriptedFallback: scriptedFallback{onNext: func() { close(unblock) }},
				statuses:         map[int]bool{http.StatusServiceUnavailable: true},
			}
			call := plannedCall("primary", fb)
			call.Request.Header[0] = routing.HeaderField{Name: ":method", Value: tc.method}
			if tc.method == http.MethodHead {
				call.Request.Body = nil
			}
			result := execute(t, set, call)
			if len(fb.outcomes) != 1 {
				t.Fatalf("outcomes = %d, want 1", len(fb.outcomes))
			}
			outcome := fb.outcomes[0]
			if result.Response.BodyEmpty != tc.wantEmpty || outcome.BodySkipped != tc.wantSkipped || len(outcome.Body) != 0 {
				t.Fatalf("BodyEmpty=%t BodySkipped=%t len(Body)=%d, want BodyEmpty=%t BodySkipped=%t len(Body)=0",
					result.Response.BodyEmpty, outcome.BodySkipped, len(outcome.Body), tc.wantEmpty, tc.wantSkipped)
			}
			if body, err := readAll(t, result.Response); err != nil || body != tc.wantBody {
				t.Fatalf("body = %q err = %v, want %q", body, err, tc.wantBody)
			}
		})
	}

	t.Run("local transport error", func(t *testing.T) {
		refused := EndpointSpec{Name: "refused", Scheme: "http", Host: "127.0.0.1", Port: closedPort(t), Weight: 1}
		set := newSet(t, Options{}, clusterOf("primary", refused))
		fb := &statusOnlyFallback{statuses: map[int]bool{http.StatusServiceUnavailable: true}}
		result := execute(t, set, plannedCall("primary", fb))
		if len(fb.outcomes) != 1 {
			t.Fatalf("outcomes = %d, want 1", len(fb.outcomes))
		}
		outcome := fb.outcomes[0]
		if !outcome.Local || outcome.Failure != string(KindConnectFailure) ||
			outcome.Status != http.StatusServiceUnavailable || outcome.BodySkipped {
			t.Fatalf("outcome = %+v, want local connect failure with BodySkipped=false", outcome)
		}
		if body, err := readAll(t, result.Response); err != nil || !strings.HasPrefix(body, "upstream connect error") {
			t.Fatalf("body = %q err = %v, want Envoy local reply", body, err)
		}
	})
}
