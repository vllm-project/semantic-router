package extproc

import (
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

// A response-cache hit made no provider call, so its record carries
// ActualCost 0 and the session store records it on a cost-neutral usage
// (#9236). The routing-memory summary must agree: it must not re-price the
// cached body's tokens as spend the hit never made.
func TestACacheHitTurnStaysCostNeutralInRoutingMemory(t *testing.T) {
	router := spendTestRouter(config.BudgetsConfig{})
	zero := 0.0
	currency := "USD"
	prompt, completion := 1000, 1000
	cached := 500
	record := routerreplay.RoutingRecord{
		ID: "hit-1", Timestamp: time.Now().UTC(), RequestID: "hit-1",
		Decision: "decision", SelectedModel: "priced", OriginalModel: "priced",
		PromptTokens: &prompt, CachedPromptTokens: &cached, CompletionTokens: &completion,
		ActualCost: &zero, Currency: &currency, FromCache: true,
		LifecycleState: routerreplay.LifecycleCompleted,
	}
	view := router.buildRoutingMemoryView("session-1", []routerreplay.RoutingRecord{record})
	if got := view.Summary.CostUSD.Actual; got != 0 {
		t.Errorf("a response-cache hit recorded ActualCost 0, but the routing memory counts %v USD of spend for it", got)
	}
	if got := view.Summary.Cache.SavingsUSD; got != 0 {
		t.Errorf("a response-cache hit made no provider call, but the routing memory claims %v USD of cache savings for it", got)
	}
	if len(view.Turns) == 1 && view.Turns[0].Cost.Total != 0 {
		t.Errorf("turn cost %v counts spend for a cache hit", view.Turns[0].Cost.Total)
	}
}
