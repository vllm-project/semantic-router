package runtimemetrics

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestVLLMRouterHealthyReplicaAggregation(t *testing.T) {
	fixture := `{"workers":[
	{"url":"a1","model_id":"a","worker_type":"regular","is_healthy":true,"load":4,"cost":100},
	{"url":"a2","model_id":"a","worker_type":"regular","is_healthy":true,"load":2},
	{"url":"a3","model_id":"a","worker_type":"regular","is_healthy":false,"load":500},
	{"url":"b1","model_id":"b","worker_type":"regular","is_healthy":false,"load":1},
	{"url":"d1","model_id":"pd","worker_type":"decode","is_healthy":true,"load":9}
	],"stats":{"ignored":"forward compatible"}}`
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/prefix/workers" || r.Header.Get("Authorization") != "Bearer private" {
			t.Error("wrong transport contract")
		}
		fmt.Fprint(w, fixture)
	}))
	defer server.Close()
	t.Setenv("TEST_METRICS_TOKEN", "private")
	source := &VLLMRouter{URL: server.URL + "/prefix/", TokenEnv: "TEST_METRICS_TOKEN", Client: server.Client()}
	got, err := source.Snapshot(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if got.Models["a"] != (Model{HealthyReplicas: 2, Inflight: 506, Load: 3}) {
		t.Fatalf("wrong aggregate: %+v", got.Models)
	}
	if got.Models["b"].HealthyReplicas != 0 || len(got.Models) != 2 {
		t.Fatalf("wrong health/PD handling: %+v", got.Models)
	}
}

func TestVLLMRouterRejectsUnknownAndInvalidLoad(t *testing.T) {
	for _, fixture := range []string{
		`{}`, `{"workers":null}`, `{"workers":{}}`,
		`{"workers":[{"url":"a","model_id":"m","worker_type":"regular","is_healthy":true}]}`,
		`{"workers":[{"url":"a","model_id":"m","worker_type":"regular","load":0}]}`,
		`{"workers":[{"url":"a","model_id":"m","worker_type":"regular","is_healthy":true,"load":-1}]}`,
		`{"workers":[{"url":"a","model_id":"m","worker_type":"regular","is_healthy":true,"load":1},{"url":"a","model_id":"m","worker_type":"regular","is_healthy":true,"load":1}]}`,
	} {
		if _, err := decodeWorkers([]byte(fixture), time.Now()); err == nil {
			t.Errorf("accepted %s", fixture)
		}
	}
	got, err := decodeWorkers([]byte(`{"workers":[]}`), time.Now())
	if err != nil || len(got.Models) != 0 {
		t.Fatalf("empty fleet is valid: %v", err)
	}
}

func TestVLLMRouterFailureBoundaries(t *testing.T) {
	for _, status := range []int{401, 503, 302} {
		t.Run(fmt.Sprint(status), func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(status)
				fmt.Fprint(w, "secret-upstream-body")
			}))
			defer server.Close()
			_, err := (&VLLMRouter{URL: server.URL}).Snapshot(t.Context())
			if err == nil || strings.Contains(err.Error(), "secret") {
				t.Fatalf("unsafe error: %v", err)
			}
		})
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { <-r.Context().Done() }))
	defer server.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Millisecond)
	defer cancel()
	if _, err := (&VLLMRouter{URL: server.URL}).Snapshot(ctx); err == nil {
		t.Fatal("deadline ignored")
	}
}

type sourceFunc func(context.Context) (Snapshot, error)

func (f sourceFunc) Snapshot(ctx context.Context) (Snapshot, error) { return f(ctx) }

func TestCacheCoalescesAndExpiresWithoutServingOldHealth(t *testing.T) {
	var calls atomic.Int32
	cache := &Cache{TTL: time.Hour, Source: sourceFunc(func(ctx context.Context) (Snapshot, error) {
		calls.Add(1)
		return Snapshot{ObservedAt: time.Now(), Models: map[string]Model{"a": {HealthyReplicas: 1}}}, nil
	})}
	var wg sync.WaitGroup
	for range 30 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := cache.Snapshot(t.Context()); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	if calls.Load() != 1 {
		t.Fatalf("refresh stampede: %d", calls.Load())
	}
	cache.mu.Lock()
	cache.next = time.Time{}
	cache.mu.Unlock()
	cache.Source = sourceFunc(func(context.Context) (Snapshot, error) { return Snapshot{}, fmt.Errorf("offline") })
	if _, err := cache.Snapshot(t.Context()); err == nil {
		t.Fatal("old health reused after failed refresh")
	}
}

func TestCacheWaitingCallerCanCancel(t *testing.T) {
	entered, release := make(chan struct{}), make(chan struct{})
	cache := &Cache{TTL: time.Hour, Source: sourceFunc(func(context.Context) (Snapshot, error) {
		close(entered)
		<-release
		return Snapshot{ObservedAt: time.Now()}, nil
	})}
	done := make(chan struct{})
	go func() { defer close(done); _, _ = cache.Snapshot(context.Background()) }()
	<-entered
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := cache.Snapshot(ctx); err == nil {
		t.Fatal("cancellation ignored")
	}
	close(release)
	<-done
}

func TestRegistrySharesDefaultOptions(t *testing.T) {
	var registry Registry
	a := registry.Source(Options{Type: "vllm_router", Endpoint: "http://example.test"})
	b := registry.Source(Options{Type: "vllm_router", Endpoint: "http://example.test", Timeout: 250 * time.Millisecond, Refresh: time.Second})
	if a != b {
		t.Fatal("selectors did not share normalized source identity")
	}
}
