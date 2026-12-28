package modelservice

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/runtimetest"
)

// A replica that stops being ready refuses its work as not_ready: a direct
// call with HTTP 503, a bundle with HTTP 200 and 503 in each task. Either way
// the first refusal backs the replica off and probes it, so the stages after
// it go to the ready replica without waiting for the next readiness poll.
func TestNotReadyReplicaLeavesDispatchAtItsFirstRefusal(t *testing.T) {
	for _, bundled := range []bool{false, true} {
		t.Run(fmt.Sprintf("bundled=%v", bundled), func(t *testing.T) {
			lease, runtimes := testReplicaPool(t, runtimetest.Model{ID: "a"}, runtimetest.Model{ID: "b"})
			pool := lease.members["primary"].pool
			stage := 0
			ask := func() error {
				stage++
				request := Request{State: fmt.Sprintf("state %d", stage), Questions: []Question{choiceQuestion("domain")}}
				if !bundled {
					_, err := lease.Decide(t.Context(), "primary", request)
					return err
				}
				_, errs := runStage(time.Millisecond, asker{deployments: []string{"primary"}, ask: func(ctx context.Context) error {
					_, err := lease.Decide(ctx, "primary", request)
					return err
				}})
				return errs[0]
			}
			for range 4 {
				if err := ask(); err != nil {
					t.Fatalf("warm-up: %v", err)
				}
			}

			runtimes[0].SetReady("a", false)
			var refused error
			for range len(pool.workers) {
				if refused = ask(); refused != nil {
					break
				}
			}
			if !errors.Is(refused, ErrUnavailable) {
				t.Fatalf("the replica that stopped being ready answered no stage: %v", refused)
			}
			var stopped replicaWorker
			for _, w := range pool.workers {
				if w.member.served.name == "a" {
					stopped = w
				}
			}
			load := &stopped.member.served.load
			load.mu.Lock()
			failures, cooling := load.failures, time.Now().Before(load.backoff)
			load.mu.Unlock()
			if failures != 1 || !cooling {
				t.Fatalf("the refusal did not back the replica off: failures=%d cooling=%v", failures, cooling)
			}
			// Well inside readyPollInterval, so only a requested probe explains it.
			deadline := time.Now().Add(2 * time.Second)
			for stopped.member.served.ready.Load() {
				if time.Now().After(deadline) {
					t.Fatal("the refusal did not request a readiness probe")
				}
				time.Sleep(time.Millisecond)
			}

			calls := func() int {
				bundles, _ := runtimes[0].Bundles()
				return bundles + runtimes[0].Calls("decisions")
			}
			before := calls()
			for range 10 {
				if err := ask(); err != nil {
					t.Fatalf("a stage after the refusal failed: %v", err)
				}
			}
			if got := calls() - before; got != 0 {
				t.Fatalf("the replica that is not ready received %d more exchanges", got)
			}
		})
	}
}

func TestOnlyABundleRefusedInFullAsNotReadyMarksItsReplicaUnwell(t *testing.T) {
	const (
		refused = `{"id":"1","status":503,"error":{"code":"not_ready","message":"model a is loading"}}`
		second  = `{"id":"2","status":503,"error":{"code":"not_ready","message":"model a is loading"}}`
		served  = `{"id":"2","status":200,"decisions":{"model":"a","answers":{}}}`
	)
	for name, test := range map[string]struct {
		body string
		want bool
	}{
		"one task refused":              {`{"results":[` + refused + `]}`, true},
		"every task refused":            {`{"results":[` + refused + `,` + second + `]}`, true},
		"one of two tasks refused":      {`{"results":[` + refused + `,` + served + `]}`, false},
		"every task served":             {`{"results":[` + served + `]}`, false},
		"refused for the request":       {`{"results":[{"id":"1","status":400,"error":{"code":"invalid_request","message":"not_ready"}}]}`, false},
		"a 503 with another code":       {`{"results":[{"id":"1","status":503,"error":{"code":"question_failed","message":"not_ready"}}]}`, false},
		"not_ready with another status": {`{"results":[{"id":"1","status":500,"error":{"code":"not_ready","message":"x"}}]}`, false},
		"an answer that names it":       {`{"results":[{"id":"1","status":200,"decisions":{"model":"a","answers":{"q":{"value":"not_ready"}}}}]}`, false},
		"no results":                    {`{"results":[]}`, false},
		"a 503 with no error":           {`{"results":[{"id":"1","status":503,"error":null}]}`, false},
		"not a bundle answer":           {`"not_ready"`, false},
	} {
		if got := bundleRefused([]byte(test.body)); got != test.want {
			t.Errorf("%s: bundleRefused = %v, want %v", name, got, test.want)
		}
	}
}
