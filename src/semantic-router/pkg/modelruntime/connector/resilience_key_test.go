package connector

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/principal"
)

type testCallKey struct{}

func withCallKey(key string) context.Context {
	return context.WithValue(context.Background(), testCallKey{}, key)
}

func callKeyFromContext(ctx context.Context) string {
	key, _ := ctx.Value(testCallKey{}).(string)
	return key
}

// One key's burst beyond MaxInFlightPerKey fails at once as overloaded, while
// another key's call still goes out.
func TestMaxInFlightPerKeyShedsOneKeysBurst(t *testing.T) {
	release := make(chan struct{})
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.Header.Get("X-Caller") == "alice" {
			<-release
		}
		_, _ = w.Write([]byte(`{}`))
	}))
	defer server.Close()
	options := testOptions()
	options.MaxInFlightPerKey = 1
	options.CallKey = callKeyFromContext
	client := newTestClient(t, server, options)
	call := func(key string) error {
		_, err := client.DoRequest(withCallKey(key), testOperation, Request{Body: []byte(`{}`), Headers: map[string]string{"X-Caller": key}})
		return err
	}

	first := make(chan error, 1)
	go func() { first <- call("alice") }()
	for calls.Load() == 0 {
		time.Sleep(5 * time.Millisecond)
	}
	start := time.Now()
	err := call("alice")
	if !errors.Is(err, ErrOverloaded) || time.Since(start) > 100*time.Millisecond {
		t.Fatalf("alice's second call = %v after %s; want an immediate overload", err, time.Since(start))
	}
	_ = assertConnectorError(t, err, KindOverloaded, 0, false)
	if err := call("bob"); err != nil {
		t.Fatalf("bob's call = %v; another key must not be shed", err)
	}
	close(release)
	if err := <-first; err != nil {
		t.Fatalf("alice's first call = %v", err)
	}
	if err := call("alice"); err != nil {
		t.Fatalf("alice's call after her slot freed = %v", err)
	}
	if client.perKey.held["alice"] != 0 || len(client.perKey.held) != 0 {
		t.Fatalf("finished calls left keys held: %v", client.perKey.held)
	}
}

// A hedge takes a slot of the call's key: at one slot per key, a slow call
// is not hedged.
func TestMaxInFlightPerKeyCountsTheHedge(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		select {
		case <-r.Context().Done():
		case <-time.After(300 * time.Millisecond):
		}
		_, _ = w.Write([]byte(`{}`))
	}))
	defer server.Close()
	options := testOptions()
	options.AttemptTimeout = 2 * time.Second
	options.HedgeAfter = 50 * time.Millisecond
	options.MaxInFlightPerKey = 1
	options.CallKey = callKeyFromContext
	client := newTestClient(t, server, options)
	if _, err := client.Do(withCallKey("alice"), testOperation, []byte(`{}`)); err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 1 {
		t.Fatalf("%d attempts; a hedge beyond the key's slots must not be sent", calls.Load())
	}
}

// A delegated deployment's call key is a hash of the request's own
// credential, distinct per credential; a deployment's own key is one key.
func TestDeploymentCallKey(t *testing.T) {
	delegated := DeploymentCallKey(&config.DeploymentAuth{Credential: config.CredentialDelegated})
	alice := delegated(principal.ForRequest(context.Background(), "alice-key"))
	bob := delegated(principal.ForRequest(context.Background(), "bob-key"))
	if alice == "" || alice == bob || strings.Contains(alice, "alice") {
		t.Fatalf("keys alice=%q bob=%q; want distinct hashes that don't carry the credential", alice, bob)
	}
	if again := delegated(principal.ForRequest(context.Background(), "alice-key")); again != alice {
		t.Fatalf("the same credential gave %q and %q", alice, again)
	}
	if key := delegated(context.Background()); key != "" {
		t.Fatalf("a call without a credential got key %q", key)
	}
	own := DeploymentCallKey(&config.DeploymentAuth{})
	if own(principal.ForRequest(context.Background(), "alice-key")) != own(context.Background()) {
		t.Fatal("a deployment's own key must be one key for every call")
	}
}

// An open breaker waits its open time plus its jitter before the probe.
func TestBreakerProbeWaitsForItsJitter(t *testing.T) {
	now := time.Unix(1000, 0)
	b := newBreaker(BreakerOptions{Failures: 1, Open: time.Second})
	b.now = func() time.Time { return now }
	var asked time.Duration
	b.jitter = func(max time.Duration) time.Duration { asked = max; return max }
	b.record(false, true)
	if asked != 500*time.Millisecond {
		t.Fatalf("jitter asked for up to %s; want half the open time", asked)
	}
	now = now.Add(1499 * time.Millisecond)
	if _, err := b.admit(); !errors.Is(err, ErrBreakerOpen) {
		t.Fatalf("admit before open+jitter = %v; want the breaker open", err)
	}
	now = now.Add(2 * time.Millisecond)
	if probe, err := b.admit(); err != nil || !probe {
		t.Fatalf("admit after open+jitter = %v, %v; want the probe", probe, err)
	}
	for range 1000 {
		if d := randomUpTo(10 * time.Millisecond); d < 0 || d > 10*time.Millisecond {
			t.Fatalf("randomUpTo = %s, outside [0, 10ms]", d)
		}
	}
	if randomUpTo(0) != 0 {
		t.Fatal("randomUpTo(0) must be 0")
	}
}
