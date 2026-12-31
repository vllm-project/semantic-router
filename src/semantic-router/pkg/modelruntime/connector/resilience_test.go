package connector

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

// A slow first attempt is hedged and the hedge answers; a fast call is never
// hedged.
func TestHedgeAnswersForASlowAttempt(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 && r.URL.Query().Get("fast") == "" {
			select {
			case <-r.Context().Done():
			case <-time.After(2 * time.Second):
			}
			return
		}
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer server.Close()
	options := testOptions()
	options.AttemptTimeout = 3 * time.Second
	options.HedgeAfter = 50 * time.Millisecond
	client := newTestClient(t, server, options)

	start := time.Now()
	body, err := client.Do(t.Context(), testOperation, []byte(`{}`))
	if err != nil || string(body) != `{"ok":true}` {
		t.Fatalf("hedged call = %q, %v", body, err)
	}
	if elapsed := time.Since(start); elapsed > time.Second || calls.Load() != 2 {
		t.Fatalf("hedged call took %s with %d attempts; want the hedge's answer", elapsed, calls.Load())
	}

	calls.Store(0)
	fast := testOperation
	fast.Query = "fast=1"
	if _, err := client.Do(t.Context(), fast, []byte(`{}`)); err != nil || calls.Load() != 1 {
		t.Fatalf("fast call made %d attempts (%v); want no hedge", calls.Load(), err)
	}

	notSafe := testOperation
	notSafe.RetrySafe = false
	calls.Store(0)
	started := time.Now()
	_, _ = client.Do(t.Context(), notSafe, []byte(`{}`))
	if calls.Load() != 1 || time.Since(started) < time.Second {
		t.Fatalf("an operation that is not retry-safe was hedged (%d attempts)", calls.Load())
	}
}

// A 400 stands for both copies of a request: the hedge's later 503 neither
// replaces it nor brings a retry.
func TestHedgeKeepsTheDeploymentsRefusal(t *testing.T) {
	var calls atomic.Int32
	hedged, refused := make(chan struct{}), make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		switch calls.Add(1) {
		case 1:
			<-hedged
			w.WriteHeader(http.StatusBadRequest)
			close(refused)
		case 2:
			close(hedged)
			<-refused
			time.Sleep(100 * time.Millisecond)
			w.WriteHeader(http.StatusServiceUnavailable)
		default:
			w.WriteHeader(http.StatusServiceUnavailable)
		}
	}))
	defer server.Close()
	options := testOptions()
	options.AttemptTimeout = 2 * time.Second
	options.HedgeAfter = 10 * time.Millisecond
	options.MaxRetries = 1
	client := newTestClient(t, server, options)

	_, err := client.Do(t.Context(), testOperation, []byte(`{}`))
	if got := assertConnectorError(t, err, KindStatus, 1, false); got.StatusCode != http.StatusBadRequest {
		t.Fatalf("status = %d; want the 400", got.StatusCode)
	}
	if got := calls.Load(); got != 2 {
		t.Fatalf("made %d attempts; want the call and its hedge", got)
	}
}

// A call beyond MaxInFlight fails at once as overloaded.
func TestMaxInFlightShedsTheCallBeyondIt(t *testing.T) {
	release := make(chan struct{})
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		<-release
		_, _ = w.Write([]byte(`{}`))
	}))
	defer server.Close()
	options := testOptions()
	options.MaxInFlight = 1
	client := newTestClient(t, server, options)

	first := make(chan error, 1)
	go func() {
		_, err := client.Do(t.Context(), testOperation, []byte(`{}`))
		first <- err
	}()
	for calls.Load() == 0 {
		time.Sleep(5 * time.Millisecond)
	}
	start := time.Now()
	_, err := client.Do(t.Context(), testOperation, []byte(`{}`))
	if !errors.Is(err, ErrOverloaded) || time.Since(start) > 100*time.Millisecond {
		t.Fatalf("second call = %v after %s; want an immediate overload", err, time.Since(start))
	}
	_ = assertConnectorError(t, err, KindOverloaded, 0, false)
	close(release)
	if err := <-first; err != nil {
		t.Fatalf("first call = %v", err)
	}
	if _, err := client.Do(t.Context(), testOperation, []byte(`{}`)); err != nil {
		t.Fatalf("a call after the slot freed = %v", err)
	}
}

// After consecutive failures the breaker refuses calls without sending them,
// lets one probe through after its open time plus jitter, and closes on the probe's
// success. A 4xx answer is not the deployment failing.
func TestBreakerOpensFailsFastAndRecovers(t *testing.T) {
	var status atomic.Int32
	status.Store(http.StatusServiceUnavailable)
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		w.WriteHeader(int(status.Load()))
		_, _ = w.Write([]byte(`{}`))
	}))
	defer server.Close()
	options := testOptions()
	options.Breaker = BreakerOptions{Failures: 2, Open: 150 * time.Millisecond}
	client := newTestClient(t, server, options)
	now := time.Unix(1000, 0)
	client.breaker.now = func() time.Time { return now }
	client.breaker.jitter = func(max time.Duration) time.Duration { return max }

	for range 2 {
		if _, err := client.Do(t.Context(), testOperation, []byte(`{}`)); err == nil {
			t.Fatal("a 503 answered")
		}
	}
	// The base interval has elapsed, but the jitter still blocks the probe.
	now = now.Add(options.Breaker.Open)
	sent := calls.Load()
	_, err := client.Do(t.Context(), testOperation, []byte(`{}`))
	if !errors.Is(err, ErrBreakerOpen) || calls.Load() != sent {
		t.Fatalf("open breaker = %v with %d calls sent; want it refused unsent", err, calls.Load()-sent)
	}

	now = now.Add(options.Breaker.Open / 2)
	status.Store(http.StatusOK)
	if _, err := client.Do(t.Context(), testOperation, []byte(`{}`)); err != nil {
		t.Fatalf("probe = %v", err)
	}
	if _, err := client.Do(t.Context(), testOperation, []byte(`{}`)); err != nil {
		t.Fatalf("after a successful probe = %v; want the breaker closed", err)
	}

	status.Store(http.StatusBadRequest)
	for range 3 {
		_, _ = client.Do(t.Context(), testOperation, []byte(`{}`))
	}
	status.Store(http.StatusOK)
	if _, err := client.Do(t.Context(), testOperation, []byte(`{}`)); err != nil {
		t.Fatalf("4xx answers opened the breaker: %v", err)
	}
}

// A probe that fails opens the breaker again for another open time.
func TestBreakerReopensOnAFailedProbe(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusBadGateway)
	}))
	defer server.Close()
	options := testOptions()
	options.Breaker = BreakerOptions{Failures: 1, Open: 100 * time.Millisecond}
	client := newTestClient(t, server, options)
	_, _ = client.Do(t.Context(), testOperation, []byte(`{}`))
	time.Sleep(200 * time.Millisecond)
	if _, err := client.Do(t.Context(), testOperation, []byte(`{}`)); errors.Is(err, ErrBreakerOpen) {
		t.Fatal("no probe was let through after the open time")
	}
	if _, err := client.Do(t.Context(), testOperation, []byte(`{}`)); !errors.Is(err, ErrBreakerOpen) {
		t.Fatalf("after a failed probe = %v; want the breaker open again", err)
	}
}

// A call its caller gives up on says nothing about the deployment. It neither
// makes the breaker forget the failures before it, nor closes an open one when
// it was the probe.
func TestBreakerIgnoresACallItsCallerCancelled(t *testing.T) {
	var hangs atomic.Bool
	arrived := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		if hangs.Load() {
			arrived <- struct{}{}
			<-r.Context().Done()
			return
		}
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer server.Close()
	options := testOptions()
	options.AttemptTimeout = 5 * time.Second
	options.Breaker = BreakerOptions{Failures: 2, Open: time.Minute}
	client := newTestClient(t, server, options)
	now := time.Unix(1000, 0)
	client.breaker.now = func() time.Time { return now }
	client.breaker.jitter = func(time.Duration) time.Duration { return 0 }
	fail := func() error {
		_, err := client.Do(t.Context(), testOperation, []byte(`{}`))
		return err
	}
	giveUp := func() {
		t.Helper()
		hangs.Store(true)
		defer hangs.Store(false)
		ctx, cancel := context.WithCancel(t.Context())
		go func() {
			<-arrived
			cancel()
		}()
		if _, err := client.Do(ctx, testOperation, []byte(`{}`)); !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled call = %v", err)
		}
	}

	_ = fail()
	giveUp()
	_ = fail()
	if err := fail(); !errors.Is(err, ErrBreakerOpen) {
		t.Fatalf("after two failures with a cancelled call between them = %v; want the breaker open", err)
	}

	now = now.Add(options.Breaker.Open)
	giveUp()
	if err := fail(); errors.Is(err, ErrBreakerOpen) {
		t.Fatal("after a cancelled probe the next call was not let through as one")
	}
	if err := fail(); !errors.Is(err, ErrBreakerOpen) {
		t.Fatalf("after a cancelled and a failed probe = %v; want the breaker open", err)
	}
}
