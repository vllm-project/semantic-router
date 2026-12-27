package extproc

import (
	"context"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
)

func TestEntrypointFallbackUsesItsRecipeAndGlobalDefaults(t *testing.T) {
	for _, globalEnabled := range []bool{false, true} {
		name := "without_global_fallback"
		global := ""
		if globalEnabled {
			name = "with_global_fallback"
			global = `global:
  router:
    fallback:
      enabled: true
      max_attempts: 5
      total_timeout: 50s
      per_attempt_timeout: 8s
`
		}
		t.Run(name, func(t *testing.T) {
			cfg, err := config.ParseYAMLBytes([]byte(`version: v0.5
` + global + `recipes:
  - name: default
    fallback:
      enabled: true
      max_attempts: 2
      total_timeout: 12s
      per_attempt_timeout: 2s
  - name: independent
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
  - model_names: [public/independent]
    recipe: independent
`))
			if err != nil {
				t.Fatal(err)
			}
			components := &routerComponents{cfg: cfg}
			components.buildFallbackRuntime()
			router := &OpenAIRouter{
				Config:                      cfg,
				FallbackOrchestrator:        components.fallbackOrchestrator,
				RecipeFallbackOrchestrators: components.recipeFallbackOrchestrators,
			}
			defaultCtx := &RequestContext{}
			router.resolveEntrypointForRequest(config.DefaultEntrypointModel, defaultCtx)
			if policy := router.fallbackOrchestratorForContext(defaultCtx).Policy(); !policy.Enabled || policy.MaxAttempts != 2 {
				t.Fatalf("default recipe lost its own fallback: %+v", policy)
			}
			for _, model := range []string{"public/independent", "concrete-backend"} {
				ctx := &RequestContext{}
				router.resolveEntrypointForRequest(model, ctx)
				orchestrator := router.fallbackOrchestratorForContext(ctx)
				policy := orchestrator.Policy()
				if policy.Enabled != globalEnabled {
					t.Fatalf("model %q inherited default recipe enablement: %+v", model, policy)
				}
				if globalEnabled && (policy.MaxAttempts != 5 || policy.TotalTimeout != 50*time.Second) {
					t.Fatalf("model %q inherited default recipe limits: %+v", model, policy)
				}
				record := orchestrator.NewExecutionRecord("request", "", "primary")
				result := orchestrator.EvaluateAttempt(context.Background(), record, fallback.AttemptOutcome{
					Model: "primary", Backend: "primary", StatusCode: 503,
				}, fallback.CommitState{BodyReplayable: true})
				if result.CanFallback != globalEnabled {
					t.Fatalf("model %q: fallback on 503=%t, want %t (%+v)", model, result.CanFallback, globalEnabled, result)
				}
			}
		})
	}
}

// A recipe's fallback block keeps the global min_distinct_sessions it leaves
// out, as it keeps the breaker's other fields. Its settings then equal the
// global ones, so the Router gives it the global breaker, and one session's
// failures do not open that breaker for every session.
func TestRecipeFallbackKeepsGlobalMinDistinctSessions(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(`version: v0.5
global:
  router:
    fallback:
      enabled: true
      circuit_breaker:
        consecutive_failures: 4
        cooldown_period: 45s
        half_open_probes: 2
        min_distinct_sessions: 3
recipes:
  - name: default
  - name: tuned
    fallback:
      max_attempts: 5
  - name: zero
    fallback:
      circuit_breaker:
        min_distinct_sessions: 0
  - name: streak-only
    fallback:
      circuit_breaker:
        min_distinct_sessions: 1
entrypoints:
  - model_names: [vllm-sr/auto]
    recipe: default
    default: true
`))
	if err != nil {
		t.Fatal(err)
	}
	components := &routerComponents{cfg: cfg}
	components.buildFallbackRuntime()
	for _, test := range []struct {
		recipe   string
		sessions int
		global   bool
	}{
		{"default", 3, true},
		{"tuned", 3, true},
		{"zero", 3, true},
		{"streak-only", 1, false},
	} {
		breaker := components.recipeFallbackOrchestrators[config.RecipeName(test.recipe)].CircuitBreaker()
		settings := breaker.Config()
		if settings.ConsecutiveFailures != 4 || settings.CooldownPeriod != 45*time.Second || settings.HalfOpenProbes != 2 {
			t.Errorf("recipe %q: breaker = %+v, want the global consecutive_failures, cooldown_period and half_open_probes", test.recipe, settings)
		}
		if settings.MinDistinctSessions != test.sessions {
			t.Errorf("recipe %q: min_distinct_sessions = %d, want %d", test.recipe, settings.MinDistinctSessions, test.sessions)
		}
		if global := breaker == components.fallbackCircuitBreaker; global != test.global {
			t.Errorf("recipe %q: uses the global breaker = %t, want %t", test.recipe, global, test.global)
		}
	}

	tuned := components.recipeFallbackOrchestrators["tuned"].CircuitBreaker()
	for range 4 {
		tuned.RecordSessionFailure("backend-a", "session-1")
	}
	if !tuned.AllowSession("backend-a", "session-2") {
		t.Errorf("one session's failures opened the tuned recipe's breaker for another session (state %s)", tuned.GetState("backend-a"))
	}
	if tuned.AllowSession("backend-a", "session-1") {
		t.Error("the failing session is not backed off from the backend")
	}
}
