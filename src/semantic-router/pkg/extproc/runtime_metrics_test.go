package extproc

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

func TestDecisionMultiFactorWiresRuntimeMetrics(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, `{"workers":[{"url":"a","model_id":"a","worker_type":"regular","is_healthy":false,"load":0},{"url":"b","model_id":"b","worker_type":"regular","is_healthy":true,"load":3}]}`)
	}))
	defer server.Close()
	router := &OpenAIRouter{}
	cfg := &config.MultiFactorSelectionConfig{RuntimeMetrics: &config.RuntimeMetricsConfig{Type: "vllm_router", Endpoint: server.URL}}
	selector := router.newDecisionMultiFactorSelector(cfg)
	result, err := selector.Select(t.Context(), &selection.SelectionContext{CandidateModels: []config.ModelRef{{Model: "a"}, {Model: "b"}}})
	if err != nil || result.SelectedModel != "b" || !strings.Contains(result.Reasoning, "runtime_metrics=external") {
		t.Fatalf("runtime wiring: %+v %v", result, err)
	}
	if router.runtimeMetricsSource(*cfg.RuntimeMetrics) != router.runtimeMetricsSource(*cfg.RuntimeMetrics) {
		t.Fatal("per-request selectors do not share cache")
	}
}
