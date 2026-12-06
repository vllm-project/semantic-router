package classification

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/modelservice/runtimetest"
)

func TestSystemOneSignalFailoverSkipsUnhealthyPrimary(t *testing.T) {
	t.Setenv("TEST_FAILOVER_PRIMARY_KEY", "primary-test-key")
	t.Setenv("TEST_FAILOVER_SPARE_KEY", "spare-test-key")
	t.Setenv("TEST_FAILOVER_CPU_KEY", "cpu-test-key")

	var primaryCalls, backupCalls atomic.Int32
	primary := newFailoverTestServer(t, "primary-test-key", func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			primaryCalls.Add(1)
		}
		writeFailoverTestAnswer(w, r, http.StatusServiceUnavailable)
	})
	spare := newFailoverTestServer(t, "spare-test-key", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		backupCalls.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"model":"spare-model","answers":{"systemone:needs_tools":{"type":"noul","noul":0.9}}}`)
	})
	cpu := newFailoverTestServer(t, "cpu-test-key", runtimetest.New(runtimetest.Model{ID: "backup-model"}).Handler().ServeHTTP)
	classifier := newFailoverTestClassifier(t, primary.URL, spare.URL, cpu.URL)

	for i := range 5 {
		ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
		signals, err := classifier.EvaluateAllSignalsWithHeaders(SignalEvaluationInput{
			Text: fmt.Sprintf("Read document %d", i), RequestFacts: RequestFacts{Context: ctx},
		})
		cancel()
		if err != nil {
			t.Fatal(err)
		}
		decision, err := classifier.EvaluateDecisionWithEngine(signals)
		if err != nil || decision == nil || decision.Decision.Name != "tools" {
			t.Fatalf("request %d: decision = %+v, err = %v", i, decision, err)
		}
		if got := signals.SignalDeployments["systemone:needs_tools"]; got != "spare" {
			t.Fatalf("request %d: answered by %q, want spare", i, got)
		}
	}
	if got := primaryCalls.Load(); got != 3 {
		t.Errorf("primary POSTs = %d, want 3 (none after the circuit opens)", got)
	}
	if got := backupCalls.Load(); got != 5 {
		t.Errorf("backup POSTs = %d, want 5", got)
	}
}
