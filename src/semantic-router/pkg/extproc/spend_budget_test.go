package extproc

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/spendbudget"
)

// The priced model costs 1 per million input tokens and 1000 per million
// output tokens, so a call that may write 1000 tokens reserves at least 1.
func spendTestRouter(budgets config.BudgetsConfig) *OpenAIRouter {
	cfg := &config.RouterConfig{Budgets: budgets}
	cfg.ModelConfig = map[string]config.ModelParams{
		"priced":   {Pricing: config.ModelPricing{Currency: "USD", PromptPer1M: 1, CompletionPer1M: 1000}, MaxOutputTokens: 1000},
		"unpriced": {MaxOutputTokens: 1000},
	}
	return &OpenAIRouter{Config: cfg}
}

func spendTestContext(t *testing.T, user, session, agent string) *RequestContext {
	headers := map[string]string{headers.AuthzUserID: user}
	if session != "" {
		headers["x-claude-code-session-id"] = t.Name() + "/" + session
	}
	if agent != "" {
		headers["x-claude-code-agent-id"] = agent
	}
	return &RequestContext{Headers: headers, TraceContext: context.Background(), RequestID: t.Name() + "/" + user + "/" + agent}
}

func spendTestRequest(maxTokens int64) *llmprotocol.Request {
	request := &llmprotocol.Request{
		Messages: []llmprotocol.Message{{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: "hello"}}}},
	}
	request.Sampling.MaxOutputTokens = llmprotocol.Int64(maxTokens)
	return request
}

// Subagents of one session share its run budget, and their reservations are
// taken before any of them settles, so ten at once cannot overspend it.
func TestConcurrentSubagentsCannotOverspendTheirRun(t *testing.T) {
	router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 3.5}})
	var admitted, refused atomic.Int64
	var group sync.WaitGroup
	for i := range 10 {
		group.Go(func() {
			ctx := spendTestContext(t, "alice", "s1", "agent-"+strconv.Itoa(i))
			if refusal := router.reserveDispatchSpend(ctx, "priced", spendTestRequest(1000)); refusal == nil {
				admitted.Add(1)
			} else if refusal.code == budgetExceededCode {
				refused.Add(1)
			}
		})
	}
	group.Wait()
	if admitted.Load() != 3 || refused.Load() != 7 {
		t.Fatalf("admitted %d and refused %d calls reserving about 1 each from a run of 3.5", admitted.Load(), refused.Load())
	}
	other := spendTestContext(t, "bob", "s1", "")
	if refusal := router.reserveDispatchSpend(other, "priced", spendTestRequest(1000)); refusal != nil {
		t.Fatalf("another user's session of the same id shares alice's run: %v", refusal.message)
	}
}

// The estimate bounds output by the request's limit, else the model's, and
// the actual cost replaces it when the call settles.
func TestDispatchReservesTheEstimateAndSettlesTheActualCost(t *testing.T) {
	router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 2}})
	ctx := spendTestContext(t, "alice", "s1", "")
	if refusal := router.reserveDispatchSpend(ctx, "priced", spendTestRequest(5000)); refusal != nil {
		t.Fatal(refusal.message)
	}
	if estimate := ctx.spend.hold.Estimate(); estimate < 1 || estimate > 1.001 {
		t.Fatalf("estimate %v, want about 1: 1000 output tokens, the model's limit under the request's 5000", estimate)
	}
	ctx.RequestCost, ctx.RequestCostCurrency, ctx.RequestCostPriced = 0.25, "USD", true
	var usage routerreplay.UsageCost
	router.settleRequestSpend(ctx, &usage)
	report := usage.CostAccounting.Budget
	if report == nil || report.Scope != "run" || report.Remaining != 1.75 || report.Settlement != store.BudgetSettledUsage ||
		report.Charged == nil || *report.Charged != 0.25 {
		t.Fatalf("budget report %+v", report)
	}
	if refusal := router.reserveDispatchSpend(spendTestContext(t, "alice", "s1", ""), "priced", spendTestRequest(1000)); refusal != nil {
		t.Fatalf("a call estimated at about 1 does not fit the 1.75 left: %s", refusal.message)
	}
	if refusal := router.reserveDispatchSpend(spendTestContext(t, "alice", "s1", ""), "priced", spendTestRequest(1000)); refusal == nil {
		t.Fatal("a second call estimated at about 1 fits the 0.75 left")
	}
}

// A call answered without usage is charged its estimate; a call no provider
// answered is charged nothing.
func TestRequestEndChargesAnAnsweredCallItsEstimateAndReleasesTheRest(t *testing.T) {
	router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 1.5}})
	failed := spendTestContext(t, "alice", "s1", "")
	if refusal := router.reserveDispatchSpend(failed, "priced", spendTestRequest(1000)); refusal != nil {
		t.Fatal(refusal.message)
	}
	failed.UpstreamStatusCode = http.StatusBadGateway
	router.finishRequestSpend(failed)
	if report := failed.spend.report; report.Settlement != store.BudgetSettledReleased || *report.Charged != 0 {
		t.Fatalf("a failed call was charged: %+v", report)
	}
	answered := spendTestContext(t, "alice", "s1", "")
	if refusal := router.reserveDispatchSpend(answered, "priced", spendTestRequest(1000)); refusal != nil {
		t.Fatalf("a released reservation still counts: %s", refusal.message)
	}
	answered.UpstreamStatusCode = http.StatusOK
	router.finishRequestSpend(answered)
	router.finishRequestSpend(answered)
	if report := answered.spend.report; report.Settlement != store.BudgetSettledEstimate || *report.Charged < 1 {
		t.Fatalf("an answered call without usage was not charged its estimate: %+v", report)
	}
	if refusal := router.refuseExhaustedSpend(spendTestContext(t, "alice", "s1", "")); refusal != nil {
		t.Fatalf("a run with about 0.5 left is refused before routing: %v", refusal)
	}
	if refusal := router.reserveDispatchSpend(spendTestContext(t, "alice", "s1", ""), "priced", spendTestRequest(1000)); refusal == nil {
		t.Fatal("a second call estimated at 1 fits the 0.5 left")
	}
}

// A refusal answers 429 budget_exceeded, names the budget and carries what
// it has left; an exhausted budget is refused before routing.
func TestBudgetRefusalAnswers429AndNamesTheBudget(t *testing.T) {
	router := spendTestRouter(config.BudgetsConfig{Users: []config.UserBudget{{Name: "daily", Limit: 0.5, Window: "day"}}})
	ctx := spendTestContext(t, t.Name(), "", "")
	refusal := router.reserveDispatchSpend(ctx, "priced", spendTestRequest(1000))
	if refusal == nil {
		t.Fatal("a call estimated at 1 fits a daily budget of 0.5")
	}
	response := router.budgetRefusalResponse(ctx, refusal)
	immediate := response.GetImmediateResponse()
	if immediate.GetStatus().GetCode() != http.StatusTooManyRequests {
		t.Fatalf("status %d, want 429", immediate.GetStatus().GetCode())
	}
	headerValues := map[string]string{}
	for _, option := range immediate.GetHeaders().GetSetHeaders() {
		headerValues[option.GetHeader().GetKey()] = string(option.GetHeader().GetRawValue())
	}
	if headerValues[headers.VSRBudgetScope] != "user/daily" || headerValues[headers.VSRBudgetRemaining] != "0.500000" ||
		headerValues["retry-after"] == "" {
		t.Fatalf("headers %v", headerValues)
	}
	if ctx.ImmediateProtocolError == nil || ctx.ImmediateProtocolError.Code != budgetExceededCode {
		t.Fatalf("protocol error %+v", ctx.ImmediateProtocolError)
	}
	var body map[string]map[string]any
	if err := json.Unmarshal(immediate.GetBody(), &body); err != nil || body["error"]["message"] == "" {
		t.Fatalf("body %s: %v", immediate.GetBody(), err)
	}

	exhausted := spendTestContext(t, t.Name()+"-spent", "", "")
	spendbudget.Process().Charge(router.requestSpend(exhausted).limits, 0.5)
	if refusal := router.refuseExhaustedSpend(spendTestContext(t, t.Name()+"-spent", "", "")); refusal == nil || refusal.code != budgetExceededCode {
		t.Fatalf("an exhausted budget was not refused before routing: %+v", refusal)
	}
}

// Unpriced calls covered by a budget never pass silently: refused by
// default, or admitted at zero and counted.
func TestUnpricedCallsAreRefusedOrCounted(t *testing.T) {
	refusing := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 1}})
	refusal := refusing.reserveDispatchSpend(spendTestContext(t, "alice", "s1", ""), "unpriced", spendTestRequest(10))
	if refusal == nil || refusal.code != budgetUnpricedCode {
		t.Fatalf("an unpriced call under the default policy: %+v", refusal)
	}
	if status := refusing.budgetRefusalResponse(spendTestContext(t, "alice", "s1", ""), refusal).GetImmediateResponse().GetStatus().GetCode(); status != http.StatusForbidden {
		t.Fatalf("an unpriced refusal answers %d, want 403: retrying cannot price the model", status)
	}
	allowing := spendTestRouter(config.BudgetsConfig{Unpriced: config.BudgetUnpricedAllow, Run: &config.RunBudget{Limit: 1}})
	ctx := spendTestContext(t, "alice", "s2", "")
	if refusal := allowing.reserveDispatchSpend(ctx, "unpriced", spendTestRequest(10)); refusal != nil {
		t.Fatal(refusal.message)
	}
	ctx.UpstreamStatusCode = http.StatusOK
	allowing.finishRequestSpend(ctx)
	if report := ctx.spend.report; report.UnpricedCalls != 1 || *report.Charged != 0 {
		t.Fatalf("an allowed unpriced call: %+v", report)
	}
}

// A Looper hop served in process spends the budgets of the client request
// it serves, whatever its own headers say.
func TestLooperHopSpendsItsClientRequestBudgets(t *testing.T) {
	router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 1.5}})
	client := spendTestContext(t, "alice", "s1", "")
	if refusal := router.refuseExhaustedSpend(client); refusal != nil {
		t.Fatal(refusal.message)
	}
	hop := &RequestContext{Headers: map[string]string{}, TraceContext: client.TraceContext, LooperRequest: true}
	if refusal := router.reserveDispatchSpend(hop, "priced", spendTestRequest(1000)); refusal != nil {
		t.Fatal(refusal.message)
	}
	if refusal := router.reserveDispatchSpend(spendTestContext(t, "alice", "s1", ""), "priced", spendTestRequest(1000)); refusal == nil {
		t.Fatal("the hop's reservation is not in alice's run")
	}
}

// A Looper hop refused only because its sibling held the room, rechecked
// once that sibling settled below its estimate, still asks for a retry and
// reports what the budget has left after the settlement, not before it.
func TestARecheckedHopThatFitsReportsTheBalanceAfterSettlement(t *testing.T) {
	router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 1.5}})
	client := spendTestContext(t, "alice", "s1", "")
	if refusal := router.refuseExhaustedSpend(client); refusal != nil {
		t.Fatal(refusal.message)
	}
	sibling := &RequestContext{Headers: map[string]string{}, TraceContext: client.TraceContext, LooperRequest: true}
	if refusal := router.reserveDispatchSpend(sibling, "priced", spendTestRequest(1000)); refusal != nil {
		t.Fatal(refusal.message)
	}
	hop := &RequestContext{Headers: map[string]string{}, TraceContext: client.TraceContext, LooperRequest: true}
	refusal := router.reserveDispatchSpend(hop, "priced", spendTestRequest(1000))
	if refusal == nil || !refusal.inFlight {
		t.Fatalf("a hop estimated at about 1 beside a sibling holding about 1 of 1.5: %+v", refusal)
	}
	sibling.RequestCost, sibling.RequestCostCurrency, sibling.RequestCostPriced = 0.25, "USD", true
	router.finishRequestSpend(sibling)

	again := client.spend.recheck(refusal)
	if !again.inFlight || again.status.Remaining != 1.25 {
		t.Fatalf("rechecked refusal: in flight %v, remaining %v; want a retry and the 1.25 left after the sibling settled", again.inFlight, again.status.Remaining)
	}
	if !strings.HasSuffix(again.message, "estimated at 1.000006: retry") {
		t.Fatalf("rechecked refusal message %q", again.message)
	}
	response := router.budgetRefusalResponse(client, again)
	headerValues := map[string]string{}
	for _, option := range response.GetImmediateResponse().GetHeaders().GetSetHeaders() {
		headerValues[option.GetHeader().GetKey()] = string(option.GetHeader().GetRawValue())
	}
	if headerValues[headers.VSRBudgetRemaining] != "1.250000" || headerValues[headers.XShouldRetry] != "true" {
		t.Fatalf("headers %v", headerValues)
	}
}

func TestSpendBudgetsOnlyRefuseUnpricedCallsTheyCover(t *testing.T) {
	userRule := config.UserBudget{Name: t.Name() + "-user", Match: config.BudgetMatch{User: "alice"}, Limit: 2, Window: "day"}
	groupRule := config.UserBudget{Name: t.Name() + "-group", Match: config.BudgetMatch{Group: "engineering"}, Limit: 2, Window: "day"}
	for _, tc := range []struct {
		name        string
		budgets     config.BudgetsConfig
		user        string
		groups      string
		model       string
		wantRefused bool
	}{
		{name: "disabled", user: "bob", model: "unpriced"},
		{name: "unmatched user", budgets: config.BudgetsConfig{Users: []config.UserBudget{userRule}}, user: "bob", model: "unpriced"},
		{name: "unmatched group", budgets: config.BudgetsConfig{Users: []config.UserBudget{groupRule}}, user: "bob", groups: "support", model: "unpriced"},
		{name: "unmatched priced call", budgets: config.BudgetsConfig{Users: []config.UserBudget{userRule}}, user: "bob", model: "priced"},
		{name: "matched user", budgets: config.BudgetsConfig{Users: []config.UserBudget{userRule}}, user: "alice", model: "unpriced", wantRefused: true},
		{name: "matched group", budgets: config.BudgetsConfig{Users: []config.UserBudget{groupRule}}, user: "bob", groups: "support, engineering", model: "unpriced", wantRefused: true},
		{name: "run covers unmatched user", budgets: config.BudgetsConfig{Run: &config.RunBudget{Limit: 2}, Users: []config.UserBudget{userRule}}, user: "bob", model: "unpriced", wantRefused: true},
		{name: "unscoped rule covers all users", budgets: config.BudgetsConfig{Users: []config.UserBudget{{Name: t.Name() + "-all", Limit: 2, Window: "day"}}}, user: "bob", model: "unpriced", wantRefused: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router := spendTestRouter(tc.budgets)
			ctx := spendTestContext(t, tc.user, "scope", "")
			ctx.Headers[headers.AuthzUserGroups] = tc.groups
			if refusal := router.refuseExhaustedSpend(ctx); refusal != nil {
				t.Fatal(refusal.message)
			}
			refusal := router.reserveDispatchSpend(ctx, tc.model, spendTestRequest(10))
			if tc.wantRefused {
				if refusal == nil || refusal.code != budgetUnpricedCode {
					t.Fatalf("covered unpriced call: %+v, want budget_unpriced", refusal)
				}
				if status := router.budgetRefusalResponse(ctx, refusal).GetImmediateResponse().GetStatus().GetCode(); status != http.StatusForbidden {
					t.Fatalf("status %d, want 403", status)
				}
				return
			}
			if refusal != nil {
				t.Fatalf("uncovered call refused: %s", refusal.message)
			}
			var usage routerreplay.UsageCost
			router.settleRequestSpend(ctx, &usage)
			router.finishRequestSpend(ctx)
			if usage.CostAccounting != nil && usage.CostAccounting.Budget != nil {
				t.Fatalf("uncovered call acquired budget accounting: %+v", usage.CostAccounting.Budget)
			}
			if status, ok := spendStatus(ctx); ok {
				t.Fatalf("uncovered call reports a budget: %+v", status)
			}
		})
	}
}

// Both an empty and a matched client scope survive multiple in-process hops;
// a hop's own identity must not replace its client's scope.
func TestLooperHopKeepsTheClientBudgetScope(t *testing.T) {
	for _, tc := range []struct {
		name        string
		clientUser  string
		hopUser     string
		wantRefused bool
	}{
		{name: "uncovered client and covered hop", clientUser: "bob", hopUser: "alice"},
		{name: "covered client and uncovered hop", clientUser: "alice", hopUser: "bob", wantRefused: true},
		{name: "hop without inherited scope", hopUser: "alice", wantRefused: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router := spendTestRouter(config.BudgetsConfig{Users: []config.UserBudget{{
				Name: t.Name(), Match: config.BudgetMatch{User: "alice"}, Limit: 2, Window: "day",
			}}})
			parent := context.Background()
			if tc.clientUser != "" {
				client := spendTestContext(t, tc.clientUser, "", "")
				if refusal := router.refuseExhaustedSpend(client); refusal != nil {
					t.Fatal(refusal.message)
				}
				parent = client.TraceContext
			}
			for hopIndex := range 2 {
				hop := spendTestContext(t, tc.hopUser, "", strconv.Itoa(hopIndex))
				hop.TraceContext, hop.LooperRequest = parent, true
				if refusal := router.refuseExhaustedSpend(hop); refusal != nil {
					t.Fatal(refusal.message)
				}
				refusal := router.reserveDispatchSpend(hop, "unpriced", spendTestRequest(10))
				if tc.wantRefused {
					if refusal == nil || refusal.code != budgetUnpricedCode {
						t.Fatalf("hop %d escaped its budget: %+v", hopIndex, refusal)
					}
				} else if refusal != nil {
					t.Fatalf("hop %d acquired a budget absent from its client: %s", hopIndex, refusal.message)
				}
				parent = hop.TraceContext
			}
		})
	}
}

// A run is the session Replay records, also for a harness that sends no
// session header and when protection reads a header the harness never sends.
func TestRunBudgetFollowsTheSessionReplayRecords(t *testing.T) {
	cursor := func(t *testing.T, i int) *RequestContext {
		request := spendTestRequest(1000)
		request.Messages[0].Content[0].Text = "cursor workspace preamble"
		return &RequestContext{
			Headers:      map[string]string{headers.AuthzUserID: "alice", "user-agent": "Cursor/2.0"},
			TraceContext: context.Background(), RequestID: t.Name() + strconv.Itoa(i), SemanticRequest: request,
		}
	}
	unreadHeader := func(t *testing.T, i int) *RequestContext {
		ctx := spendTestContext(t, "alice", "s1", "")
		ctx.RequestID += strconv.Itoa(i)
		return ctx
	}
	for name, newContext := range map[string]func(*testing.T, int) *RequestContext{"cursor": cursor, "unread session header": unreadHeader} {
		t.Run(name, func(t *testing.T) {
			router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 1.5}})
			session := "x-my-session"
			router.Config.RouterLearning.Protection.Identity.Headers.Session = &session
			for i := range 2 {
				ctx := newContext(t, i)
				if harnessRunSession(ctx, router.Config.RouterLearning.Protection) == "" {
					t.Fatal("Replay records no session for this call")
				}
				refusal := router.reserveDispatchSpend(ctx, "priced", spendTestRequest(1000))
				if i == 1 {
					if refusal == nil {
						t.Fatal("the second call of the session was admitted past its run of 1.5")
					}
					return
				}
				if refusal != nil {
					t.Fatalf("the first call was refused: %v", refusal.message)
				}
				ctx.RequestCost, ctx.RequestCostCurrency, ctx.RequestCostPriced = 1.0, "USD", true
				router.finishRequestSpend(ctx)
			}
		})
	}
}

func spendAuthCount(v int64) llmprotocol.TokenCount {
	return llmprotocol.TokenCount{Value: llmprotocol.Int64(v), Provenance: llmprotocol.UsageAuthoritative}
}

func spendAuthUsage(input, output int64) llmprotocol.Usage {
	return llmprotocol.Usage{
		State:       llmprotocol.UsageAvailable,
		InputTotal:  spendAuthCount(input),
		OutputTotal: spendAuthCount(output),
		Total:       spendAuthCount(input + output),
	}
}

func TestSettleRequestSpend_LooperStreaming(t *testing.T) {
	t.Run("actual_usage_with_virtual_entry_model", func(t *testing.T) {
		router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 2}})
		ctx := spendTestContext(t, "alice", "synth-actual", "")
		if refusal := router.reserveDispatchSpend(ctx, "priced", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		if ctx.spend.estimate < 1.0 {
			t.Fatalf("expected worst-case estimate >= 1.0, got %v", ctx.spend.estimate)
		}
		// Streamed Looper restores RequestModel to the virtual entry name while
		// LooperTargetModel / VSRSelectedModel identify the dispatched synthesis model.
		ctx.LooperStreamingActive = true
		ctx.RequestModel = "vllm-sr/auto"
		ctx.LooperTargetModel = "priced"
		ctx.VSRSelectedModel = "priced"
		ctx.SemanticResponse = &llmprotocol.Response{Usage: spendAuthUsage(10, 20)}

		var replayUsage routerreplay.UsageCost
		router.settleRequestSpend(ctx, &replayUsage)

		// 10 input * $1/1M + 20 output * $1000/1M = $0.02001.
		wantCost := 0.02001
		report := replayUsage.CostAccounting.Budget
		if report == nil || report.Settlement != store.BudgetSettledUsage {
			t.Fatalf("budget report = %+v, want settlement=%q", report, store.BudgetSettledUsage)
		}
		if report.Charged == nil || math.Abs(*report.Charged-wantCost) > 1e-9 {
			t.Fatalf("charged = %v, want %v (estimate was %v)", report.Charged, wantCost, ctx.spend.estimate)
		}
		if math.Abs(report.Remaining-(2.0-wantCost)) > 1e-6 {
			t.Fatalf("remaining = %v, want %v", report.Remaining, 2.0-wantCost)
		}
		if ctx.RequestCostPriced {
			t.Fatal("streamed Looper synthesis settlement must not mark cascade ctx.RequestCostPriced")
		}
	})

	t.Run("provider_billed_cost_and_1h_cache_write", func(t *testing.T) {
		router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 2}})
		cacheWrite5m := 3.75
		cacheWrite1h := 6.0
		router.Config.ModelConfig["tiered"] = config.ModelParams{
			Pricing: config.ModelPricing{
				Currency:          "USD",
				PromptPer1M:       3.0,
				CacheWritePer1M:   &cacheWrite5m,
				CacheWrite1hPer1M: &cacheWrite1h,
				CompletionPer1M:   15.0,
			},
			MaxOutputTokens: 1000,
		}

		// Subcase A: provider-reported billed cost overrides token rates.
		billed := 0.013
		ctxBilled := spendTestContext(t, "alice", "synth-billed", "")
		if refusal := router.reserveDispatchSpend(ctxBilled, "priced", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		usageBilled := spendAuthUsage(1000, 100)
		usageBilled.BilledCost = &billed
		ctxBilled.LooperStreamingActive = true
		ctxBilled.RequestModel = "MoM"
		ctxBilled.LooperTargetModel = "priced"
		ctxBilled.SemanticResponse = &llmprotocol.Response{Usage: usageBilled}

		var replayBilled routerreplay.UsageCost
		router.settleRequestSpend(ctxBilled, &replayBilled)
		reportBilled := replayBilled.CostAccounting.Budget
		if reportBilled == nil || reportBilled.Settlement != store.BudgetSettledUsage ||
			reportBilled.Charged == nil || math.Abs(*reportBilled.Charged-billed) > 1e-9 {
			t.Fatalf("billed budget report = %+v, want charged=%v settlement=%q", reportBilled, billed, store.BudgetSettledUsage)
		}

		// Subcase B: fine-grained 1h cache write tier is preserved on synthesis usage.
		ctxTiered := spendTestContext(t, "alice", "synth-tiered", "")
		if refusal := router.reserveDispatchSpend(ctxTiered, "tiered", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		ctxTiered.LooperStreamingActive = true
		ctxTiered.RequestModel = "vllm-sr/auto"
		ctxTiered.VSRSelectedModel = "tiered"
		ctxTiered.SemanticResponse = &llmprotocol.Response{
			Usage: llmprotocol.Usage{
				State:             llmprotocol.UsageAvailable,
				InputTotal:        spendAuthCount(10000),
				OutputTotal:       spendAuthCount(0),
				Total:             spendAuthCount(10000),
				InputCacheWrite:   spendAuthCount(10000),
				InputCacheWrite5m: spendAuthCount(0),
				InputCacheWrite1h: spendAuthCount(10000),
			},
		}

		var replayTiered routerreplay.UsageCost
		router.settleRequestSpend(ctxTiered, &replayTiered)
		reportTiered := replayTiered.CostAccounting.Budget
		// 10000 1h cache-write tokens at $6/1M = $0.06.
		if reportTiered == nil || reportTiered.Settlement != store.BudgetSettledUsage ||
			reportTiered.Charged == nil || math.Abs(*reportTiered.Charged-0.06) > 1e-9 {
			t.Fatalf("tiered budget report = %+v, want charged=0.06 settlement=%q", reportTiered, store.BudgetSettledUsage)
		}
	})

	t.Run("missing_authoritative_usage_falls_back_to_estimate", func(t *testing.T) {
		router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 2}})
		ctx := spendTestContext(t, "alice", "synth-missing", "")
		if refusal := router.reserveDispatchSpend(ctx, "priced", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		wantEstimate := ctx.spend.estimate
		ctx.LooperStreamingActive = true
		ctx.RequestModel = "vllm-sr/auto"
		ctx.LooperTargetModel = "priced"
		ctx.SemanticResponse = &llmprotocol.Response{Usage: llmprotocol.Usage{State: llmprotocol.UsageUnavailable}}

		var replayUsage routerreplay.UsageCost
		router.settleRequestSpend(ctx, &replayUsage)
		report := replayUsage.CostAccounting.Budget
		if report == nil || report.Settlement != store.BudgetSettledEstimate ||
			report.Charged == nil || math.Abs(*report.Charged-spendbudget.Round(wantEstimate)) > 1e-9 {
			t.Fatalf("missing usage budget report = %+v, want estimate=%v", report, wantEstimate)
		}
	})

	t.Run("unpriced_and_currency_mismatch_fall_back_to_estimate", func(t *testing.T) {
		router := spendTestRouter(config.BudgetsConfig{
			Unpriced: config.BudgetUnpricedAllow,
			Run:      &config.RunBudget{Limit: 2},
		})
		router.Config.ModelConfig["eur-priced"] = config.ModelParams{
			Pricing:         config.ModelPricing{Currency: "EUR", PromptPer1M: 1, CompletionPer1M: 1000},
			MaxOutputTokens: 1000,
		}

		for _, model := range []string{"unpriced", "eur-priced"} {
			ctx := spendTestContext(t, "alice", "synth-"+model, "")
			if refusal := router.reserveDispatchSpend(ctx, model, spendTestRequest(1000)); refusal != nil {
				t.Fatalf("%s: %s", model, refusal.message)
			}
			ctx.LooperStreamingActive = true
			ctx.RequestModel = "vllm-sr/auto"
			ctx.LooperTargetModel = model
			ctx.SemanticResponse = &llmprotocol.Response{Usage: spendAuthUsage(10, 20)}

			var replayUsage routerreplay.UsageCost
			router.settleRequestSpend(ctx, &replayUsage)
			report := replayUsage.CostAccounting.Budget
			if report == nil || report.Settlement != store.BudgetSettledEstimate ||
				report.Charged == nil || *report.Charged != 0 {
				t.Fatalf("%s: budget report = %+v, want estimate=0", model, report)
			}
		}
	})

	t.Run("fallback_model_uses_active_reservation_model", func(t *testing.T) {
		router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 2}})
		router.Config.ModelConfig["fallback-cheap"] = config.ModelParams{
			Pricing:         config.ModelPricing{Currency: "USD", PromptPer1M: 1, CompletionPer1M: 10},
			MaxOutputTokens: 1000,
		}

		// Subcase A: failed synthesizer replaced by fallback candidate.
		ctx := spendTestContext(t, "alice", "synth-fallback", "")
		if refusal := router.reserveDispatchSpend(ctx, "priced", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		ctx.LooperStreamingActive = true
		ctx.RequestModel = "vllm-sr/auto"
		ctx.LooperTargetModel = "priced"
		ctx.VSRSelectedModel = "priced"
		if refusal := router.reserveDispatchSpend(ctx, "fallback-cheap", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		ctx.SemanticResponse = &llmprotocol.Response{Usage: spendAuthUsage(2000, 100)}

		var replayUsage routerreplay.UsageCost
		router.settleRequestSpend(ctx, &replayUsage)
		// 2000 input * $1/1M + 100 output * $10/1M = $0.003 (not priced's $0.102).
		wantCost := 0.003
		report := replayUsage.CostAccounting.Budget
		if report == nil || report.Settlement != store.BudgetSettledUsage ||
			report.Charged == nil || math.Abs(*report.Charged-wantCost) > 1e-9 {
			t.Fatalf("fallback budget report = %+v, want charged=%v settlement=%q", report, wantCost, store.BudgetSettledUsage)
		}

		// Subcase B: refusal fallback fails and reverts to original refused hold.
		ctxReverted := spendTestContext(t, "alice", "synth-refused-reverted", "")
		if refusal := router.reserveDispatchSpend(ctxReverted, "priced", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		ctxReverted.LooperStreamingActive = true
		ctxReverted.RequestModel = "vllm-sr/auto"
		ctxReverted.LooperTargetModel = "priced"
		ctxReverted.spend.setRefusedAside()
		if refusal := router.reserveDispatchSpend(ctxReverted, "fallback-cheap", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		ctxReverted.spend.takeRefusedBack()
		ctxReverted.SemanticResponse = &llmprotocol.Response{Usage: spendAuthUsage(10, 20)}

		var replayReverted routerreplay.UsageCost
		router.settleRequestSpend(ctxReverted, &replayReverted)
		// Reverted to "priced": 10 input * $1/1M + 20 output * $1000/1M = $0.02001.
		wantReverted := 0.02001
		reportReverted := replayReverted.CostAccounting.Budget
		if reportReverted == nil || reportReverted.Settlement != store.BudgetSettledUsage ||
			reportReverted.Charged == nil || math.Abs(*reportReverted.Charged-wantReverted) > 1e-9 {
			t.Fatalf("reverted budget report = %+v, want charged=%v settlement=%q", reportReverted, wantReverted, store.BudgetSettledUsage)
		}
	})
}

func TestFinishRequestSpend_LooperStreaming(t *testing.T) {
	t.Run("partial_usage_on_aborted_stream", func(t *testing.T) {
		router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 2}})
		ctx := spendTestContext(t, "alice", "abort-partial", "")
		if refusal := router.reserveDispatchSpend(ctx, "priced", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		ctx.LooperStreamingActive = true
		ctx.RequestModel = "vllm-sr/auto"
		ctx.LooperTargetModel = "priced"
		ctx.UpstreamStatusCode = http.StatusOK
		ctx.SemanticStreamState = &semanticResponseStreamState{
			usage: spendAuthUsage(500, 10),
		}

		router.finishRequestSpend(ctx)
		// 500 input * $1/1M + 10 output * $1000/1M = $0.0105.
		wantCost := 0.0105
		report := ctx.spend.report
		if report == nil || report.Settlement != store.BudgetSettledPartialUsage ||
			report.Charged == nil || math.Abs(*report.Charged-wantCost) > 1e-9 {
			t.Fatalf("partial abort report = %+v, want charged=%v settlement=%q", report, wantCost, store.BudgetSettledPartialUsage)
		}
	})

	t.Run("stream_error_after_partial_usage_charges_partial", func(t *testing.T) {
		router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 2}})
		ctx := spendTestContext(t, "alice", "abort-error-partial", "")
		if refusal := router.reserveDispatchSpend(ctx, "priced", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		ctx.LooperStreamingActive = true
		ctx.RequestModel = "vllm-sr/auto"
		ctx.LooperTargetModel = "priced"
		ctx.UpstreamStatusCode = http.StatusOK
		ctx.SemanticStreamState = &semanticResponseStreamState{
			terminal: true,
			failed:   llmprotocol.NewError(llmprotocol.ErrorUpstreamUnavailable, "overloaded", "upstream overloaded", nil),
			usage:    spendAuthUsage(500, 10),
		}

		router.finishRequestSpend(ctx)
		wantCost := 0.0105
		report := ctx.spend.report
		if report == nil || report.Settlement != store.BudgetSettledPartialUsage ||
			report.Charged == nil || math.Abs(*report.Charged-wantCost) > 1e-9 {
			t.Fatalf("failed partial report = %+v, want charged=%v settlement=%q", report, wantCost, store.BudgetSettledPartialUsage)
		}
	})

	t.Run("abort_without_usage_on_200_charges_estimate_and_non2xx_releases", func(t *testing.T) {
		router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 2}})

		failed := spendTestContext(t, "alice", "abort-502", "")
		if refusal := router.reserveDispatchSpend(failed, "priced", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		failed.LooperStreamingActive = true
		failed.RequestModel = "vllm-sr/auto"
		failed.LooperTargetModel = "priced"
		failed.UpstreamStatusCode = http.StatusBadGateway
		router.finishRequestSpend(failed)
		if report := failed.spend.report; report == nil || report.Settlement != store.BudgetSettledReleased || *report.Charged != 0 {
			t.Fatalf("non-2xx abort report = %+v, want released", report)
		}

		answered := spendTestContext(t, "alice", "abort-200-no-usage", "")
		if refusal := router.reserveDispatchSpend(answered, "priced", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		wantEstimate := answered.spend.estimate
		answered.LooperStreamingActive = true
		answered.RequestModel = "vllm-sr/auto"
		answered.LooperTargetModel = "priced"
		answered.UpstreamStatusCode = http.StatusOK
		answered.SemanticStreamState = &semanticResponseStreamState{}
		router.finishRequestSpend(answered)
		if report := answered.spend.report; report == nil || report.Settlement != store.BudgetSettledEstimate ||
			report.Charged == nil || math.Abs(*report.Charged-spendbudget.Round(wantEstimate)) > 1e-9 {
			t.Fatalf("200 abort without usage report = %+v, want estimate=%v", report, wantEstimate)
		}
	})

	t.Run("fallback_partial_usage_uses_active_reservation_model", func(t *testing.T) {
		router := spendTestRouter(config.BudgetsConfig{Run: &config.RunBudget{Limit: 2}})
		router.Config.ModelConfig["fallback-cheap"] = config.ModelParams{
			Pricing:         config.ModelPricing{Currency: "USD", PromptPer1M: 1, CompletionPer1M: 10},
			MaxOutputTokens: 1000,
		}
		ctx := spendTestContext(t, "alice", "abort-fallback-partial", "")
		if refusal := router.reserveDispatchSpend(ctx, "priced", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		ctx.LooperStreamingActive = true
		ctx.RequestModel = "vllm-sr/auto"
		ctx.LooperTargetModel = "priced"
		if refusal := router.reserveDispatchSpend(ctx, "fallback-cheap", spendTestRequest(1000)); refusal != nil {
			t.Fatal(refusal.message)
		}
		ctx.UpstreamStatusCode = http.StatusOK
		ctx.SemanticStreamState = &semanticResponseStreamState{
			usage: spendAuthUsage(2000, 100),
		}

		router.finishRequestSpend(ctx)
		wantCost := 0.003
		report := ctx.spend.report
		if report == nil || report.Settlement != store.BudgetSettledPartialUsage ||
			report.Charged == nil || math.Abs(*report.Charged-wantCost) > 1e-9 {
			t.Fatalf("fallback partial abort report = %+v, want charged=%v settlement=%q", report, wantCost, store.BudgetSettledPartialUsage)
		}
	})
}
