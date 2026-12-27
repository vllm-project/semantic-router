package classification

import (
	"context"
	"sync"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

func matchCount(signalType, signalName string) float64 {
	return testutil.ToFloat64(metrics.SignalMatchTotal.WithLabelValues(signalType, signalName))
}

func errorCount(signalType, signalName, reason string) float64 {
	return testutil.ToFloat64(metrics.SignalErrorsTotal.WithLabelValues(signalType, signalName, reason))
}

func newMetricScopeResults() *SignalResults {
	return &SignalResults{
		SignalConfidences: map[string]float64{},
		SignalValues:      map[string]float64{},
		SignalErrors:      map[string]string{},
		Metrics:           &SignalMetricsCollection{},
	}
}

// A recipe-local rule name is only unique inside its recipe, so every signal
// metric has to carry the scoped name. Two recipes that both declare
// "tenant_tier" would otherwise share one counter.
func TestMetadataSignalMatchMetricUsesRecipeScope(t *testing.T) {
	const ruleName = "metric_scope_metadata_rule"
	equals := "gold"
	classifier := &Classifier{Config: &config.RouterConfig{
		RoutingScope: "metric-scope-recipe",
		IntelligentRouting: config.IntelligentRouting{
			Signals: config.Signals{MetadataRules: []config.MetadataRule{{
				Name:      ruleName,
				Key:       "tier",
				Predicate: config.MetadataPredicate{Equals: &equals},
			}}},
		},
	}}
	scoped := config.RoutingNamespaceKey(classifier.Config.RoutingScope, ruleName)
	if scoped == ruleName {
		t.Fatalf("test recipe produced no scope for %q", ruleName)
	}
	beforeScoped := matchCount(config.SignalTypeMetadata, scoped)
	beforeLocal := matchCount(config.SignalTypeMetadata, ruleName)

	var mu sync.Mutex
	classifier.evaluateMetadataSignal(
		newMetricScopeResults(),
		&mu,
		RequestFacts{Metadata: map[string]string{"tier": "gold"}},
		map[string]bool{config.SignalTypeMetadata + ":" + ruleName: true},
	)

	if got := matchCount(config.SignalTypeMetadata, scoped) - beforeScoped; got != 1 {
		t.Fatalf("scoped match counter moved by %v, want 1", got)
	}
	if got := matchCount(config.SignalTypeMetadata, ruleName) - beforeLocal; got != 0 {
		t.Fatalf("unscoped match counter moved by %v, want 0", got)
	}
}

func TestSignalErrorMetricRecordsScopedReason(t *testing.T) {
	const (
		ruleName = "metric_scope_complexity_rule"
		reason   = "systemone_timeout"
	)
	classifier := &Classifier{Config: &config.RouterConfig{
		RoutingScope: "metric-scope-recipe",
	}}
	scoped := config.RoutingNamespaceKey(classifier.Config.RoutingScope, ruleName)
	beforeScoped := errorCount(config.SignalTypeComplexity, scoped, reason)
	beforeLocal := errorCount(config.SignalTypeComplexity, ruleName, reason)

	classifier.recordSignalErrors(map[string]string{
		config.SignalTypeComplexity + ":" + ruleName: reason,
	})

	if got := errorCount(config.SignalTypeComplexity, scoped, reason) - beforeScoped; got != 1 {
		t.Fatalf("scoped error counter moved by %v, want 1", got)
	}
	if got := errorCount(config.SignalTypeComplexity, ruleName, reason) - beforeLocal; got != 0 {
		t.Fatalf("unscoped error counter moved by %v, want 0", got)
	}
}

func TestEvaluateBaseSignalsIncrementsSignalErrorCounter(t *testing.T) {
	const reason = "image_features_unavailable"
	classifier := &Classifier{Config: &config.RouterConfig{
		RoutingScope: "evaluate-base-signals-recipe",
		IntelligentRouting: config.IntelligentRouting{Projections: config.Projections{
			Scores: []config.ProjectionScore{{Name: "image", Inputs: []config.ProjectionScoreInput{{
				Type: config.ProjectionInputImageFeatures, Name: "blur", Weight: 1, ValueSource: "raw",
			}}}},
		}},
	}}
	scopedBlur := config.RoutingNamespaceKey(classifier.Config.RoutingScope, "blur")
	beforeScoped := errorCount(config.ProjectionInputImageFeatures, scopedBlur, reason)
	beforeLocal := errorCount(config.ProjectionInputImageFeatures, "blur", reason)

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	image := encodeFeatureTestImage(t, func(x uint8) uint8 { return x })
	results := classifier.evaluateBaseSignals(newSignalResults(), SignalEvaluationInput{RequestFacts: RequestFacts{
		Context: ctx, CurrentUserImages: []string{image},
	}}, nil, false)

	if results.SignalErrors["image_features:blur"] != reason {
		t.Fatalf("expected image_features:blur error %q, got %v", reason, results.SignalErrors)
	}
	if got := errorCount(config.ProjectionInputImageFeatures, scopedBlur, reason) - beforeScoped; got != 1 {
		t.Fatalf("evaluateBaseSignals scoped error counter moved by %v, want 1", got)
	}
	if got := errorCount(config.ProjectionInputImageFeatures, "blur", reason) - beforeLocal; got != 0 {
		t.Fatalf("evaluateBaseSignals unscoped error counter moved by %v, want 0", got)
	}
}
