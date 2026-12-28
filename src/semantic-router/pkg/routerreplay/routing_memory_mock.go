package routerreplay

import (
	"fmt"
	"math"
	"time"
)

// routingMemoryMockTurn is one turn of the mock session.
type routingMemoryMockTurn struct {
	gap                     float64
	segment                 int
	continuity, feedback    string
	continuityP, feedbackP  float64
	role, kind, complexity  string
	pace                    string
	tools, failures         int
	test, model, effort     string
	requests                int
	prompt, cached, written int
	output                  int
	chosen                  string
	margin                  float64
}

// routingMemoryMockPrices are USD per million tokens: input, cache read,
// cache write and output.
var routingMemoryMockPrices = map[string][4]float64{
	"opus": {5, 0.5, 6.25, 25}, "sonnet": {3, 0.3, 3.75, 15}, "haiku": {1, 0.1, 1.25, 5},
}

// RoutingMemoryMockSample is a deterministic synthetic session and fleet for
// developing and testing the routing-memory page: a plan, two instructions
// that continue it while its tests fail, a side question answered by a
// cheaper model, a return to the task and an approval.
func RoutingMemoryMockSample() RoutingMemoryMock {
	start := time.Date(2026, 12, 11, 10, 0, 0, 0, time.UTC)
	spec := []routingMemoryMockTurn{
		{0, 1, "new", "", 0.97, 0, "plan", "design", "hard", "normal", 0, 0, "none", "opus", "high", 1, 9000, 0, 8800, 1800, "fresh", 0},
		{250, 1, "continues", "positive", 0.94, 0.88, "work", "code", "medium", "normal", 6, 2, "fail", "opus", "high", 7, 118000, 104000, 12000, 6400, "keep", 0.41},
		{95, 1, "continues", "negative-implicit", 0.91, 0.83, "work", "code", "medium", "normal", 4, 1, "fail", "opus", "high", 5, 96000, 88000, 7000, 4100, "keep", 0.12},
		{40, 2, "new", "neutral", 0.95, 0.90, "ask", "facts", "easy", "faster", 0, 0, "none", "haiku", "low", 1, 2400, 0, 2300, 120, "fresh", 0},
		{70, 1, "returns:1", "neutral", 0.86, 0.88, "work", "code", "medium", "normal", 5, 0, "pass", "opus", "high", 6, 132000, 121000, 10000, 5200, "return", 0.22},
		{130, 1, "continues", "positive", 0.90, 0.92, "work", "code", "easy", "normal", 0, 0, "none", "opus", "high", 1, 30000, 29500, 400, 300, "keep", 0.55},
	}
	continuityKeys := []string{"continues", "related", "returns:1", "returns:2", "returns:3", "new"}
	feedbackKeys := []string{"negative-explicit", "negative-implicit", "neutral", "positive"}
	distribution := func(keys []string, label string, p float64) map[string]float64 {
		out := map[string]float64{}
		if label == "" {
			return out
		}
		for _, key := range keys {
			out[key] = math.Round((1-p)/float64(len(keys)-1)*1e4) / 1e4
		}
		out[label] = p
		return out
	}
	keep := RoutingMemoryStep{Model: "opus", Effort: "high"}
	at := start
	summary := RoutingMemorySessionSummary{
		SessionRef: "3f9c2a7b1e4d8c60", Harness: "claude_code", Recipe: "software", Live: true, Segments: 2, Switches: 2,
		ClientProtocol: "anthropic.messages.v1",
	}
	view := RoutingMemorySessionView{Segments: []RoutingMemorySegment{
		{ID: 1, Type: "design", Role0: "plan", OpenedTurn: 1, LastTurn: 6, Status: "open", Turns: 5, ModelSteps: []RoutingMemoryStep{keep}, ReturnsFrom: []int{2}, OpenerResolvedLast: true},
		{ID: 2, Type: "facts", Role0: "ask", OpenedTurn: 4, LastTurn: 4, Status: "left", Turns: 1, ModelSteps: []RoutingMemoryStep{{Model: "haiku", Effort: "low"}}, ReturnsFrom: []int{}, OpenerResolvedLast: true},
	}, Transitions: []RoutingMemoryTransition{
		{From: keep, To: keep, Count: 3},
		{From: keep, To: RoutingMemoryStep{Model: "haiku", Effort: "low"}, Count: 1},
		{From: RoutingMemoryStep{Model: "haiku", Effort: "low"}, To: keep, Count: 1},
	}}
	for index, t := range spec {
		at = at.Add(time.Duration(t.gap * float64(time.Second)))
		cost := mockCost(t.model, t.prompt, t.cached, t.written, t.output)
		keepCost := mockCost("opus", t.prompt, t.cached, t.written, t.output).Total
		turn := RoutingMemoryTurn{
			Turn: index + 1, At: at.Format(time.RFC3339), GapSeconds: t.gap, SegmentID: t.segment,
			Continuity: distribution(continuityKeys, t.continuity, t.continuityP), Feedback: distribution(feedbackKeys, t.feedback, t.feedbackP),
			Confidence: math.Max(t.continuityP, t.feedbackP), Role: t.role, Type: t.kind, Complexity: t.complexity, Pace: t.pace, Source: "system_one",
			Deterministic: RoutingMemoryDeterministic{ToolResults: t.tools, ToolFailures: t.failures, Test: t.test},
			Cache:         RoutingMemoryTurnCache{PrefixTokens: t.prompt + t.output, LastWriteAt: at.Format(time.RFC3339), TTLSeconds: 300, Curve: [][2]float64{{0, 0.86}, {299, 0.86}, {300, 0}}},
			Utilities:     map[string]RoutingMemoryUtility{}, Chosen: t.chosen, Margin: t.margin,
			Step: RoutingMemoryStep{Model: t.model, Effort: t.effort}, Requests: t.requests, Cost: cost,
			Counterfactual: RoutingMemoryCounterfactual{
				AlwaysKeep: RoutingMemoryPricedStep{Step: keep, Cost: keepCost},
				AlwaysBest: RoutingMemoryPricedStep{Step: RoutingMemoryStep{Model: t.model, Effort: t.effort}, Cost: cost.Total},
			},
		}
		if index > 0 && t.model != "haiku" {
			turn.Cache.PWarm = 0.86
		}
		turn.HeldRequests = max(0, t.requests-1)
		switch index {
		case 0:
			turn.UnscoredReason = "first_instruction"
		case 2:
			turn.Failover = &RoutingMemoryTurnFailover{FallbackRequests: 1, ServedBy: "sonnet", RetriedSameModel: true, Anchor: &RoutingMemoryStep{Model: "opus", Effort: "high"}}
		}
		if t.chosen != "fresh" {
			band := [2]float64{-0.15, 0.15}
			turn.HysteresisBand = &band
			turn.Utilities = map[string]RoutingMemoryUtility{
				"keep":     {U: 1 + t.margin, Quality: 1.6, Tokens: 0.21, Latency: 0.05},
				"model_up": {U: 0.7, Quality: 1.75, Tokens: 0.48, Cache: 0.34, Latency: 0.08, Friction: 0.1, Hysteresis: 0.05},
				"down":     {U: 0.4, Quality: 1.1, Tokens: 0.09, Cache: 0.3, Latency: 0.03, Friction: 0.1, Hysteresis: 0.05},
			}
		}
		if t.chosen == "return" {
			rule := "return_to_task_model"
			turn.RuleFired = &rule
		}
		for request := 0; request < min(t.requests, 3); request++ {
			turn.ReplayIDs = append(turn.ReplayIDs, fmt.Sprintf("rr_%02d%02d", index+1, request))
		}
		summary.Requests += t.requests
		summary.CostUSD.Actual += cost.Total
		summary.CostUSD.AlwaysKeep += keepCost
		summary.Cache.ReadTokens += t.cached
		summary.Cache.WriteTokens += t.written
		prices := routingMemoryMockPrices[t.model]
		summary.Cache.SavingsUSD += float64(t.cached) * (prices[0] - prices[1]) / 1e6
		view.Turns = append(view.Turns, turn)
	}
	for index := range view.Turns {
		outcome := &RoutingMemoryOutcome{
			ToolFailures: view.Turns[index].Deterministic.ToolFailures, Test: view.Turns[index].Deterministic.Test,
			SessionEnd: index == len(view.Turns)-1,
		}
		if index+1 < len(spec) && spec[index+1].feedback != "" {
			feedback := spec[index+1].feedback
			outcome.Feedback = &feedback
		}
		view.Turns[index].Outcome = outcome
	}
	summary.Turns = len(view.Turns)
	summary.FirstAt, summary.LastAt = start.Format(time.RFC3339), at.Format(time.RFC3339)
	summary.CostUSD.AlwaysBest, summary.CostUSD.CurrentMix = summary.CostUSD.Actual, summary.CostUSD.Actual
	view.Summary = summary
	other := func(ref, harness, protocol string, turns int, actual float64) RoutingMemorySessionSummary {
		s := summary
		s.SessionRef, s.Harness, s.Turns, s.Live, s.Requests, s.Segments, s.Switches, s.Fallbacks = ref, harness, turns, false, turns*3, max(1, turns/4), turns/3, 1
		s.ClientProtocol = protocol
		s.CostUSD = RoutingMemoryCostSplit{Actual: actual, AlwaysKeep: actual * 1.4, AlwaysBest: actual * 1.1, CurrentMix: actual}
		return s
	}
	fleet := RoutingMemoryFleetView{
		Stickiness:    []RoutingMemoryStickiness{{"1", 412, 0, 0}, {"2-5", 290, 0.04, 0.31}, {"6-20", 97, 0.38, 1.9}, {"21+", 19, 2.2, 7.5}},
		Switching:     []RoutingMemorySwitching{{"claude_code", 0.18, 0.01, 0.06}, {"codex", 0.22, 0.02, 0.05}, {"openclaw", 0.11, 0, 0.03}},
		Regret:        []RoutingMemoryRegret{{0, 2210}, {0.01, 520}, {0.1, 61}, {1, 4}},
		FallbacksRate: 0.012, MemoryErrorsRate: 0.0004,
		RecordedTurns: 2795, UnrecordedTurns: 41, UnavailableRate: 0.009,
	}
	for bin := 0; bin < 10; bin++ {
		fleet.Calibration = append(fleet.Calibration,
			RoutingMemoryCalibration{Answer: "feedback", BinLo: float64(bin) / 10, BinHi: float64(bin+1) / 10, N: 40 + 9*bin, ObservedNegativeRate: 0.05 + 0.085*float64(bin)},
			RoutingMemoryCalibration{Answer: "continuity", BinLo: float64(bin) / 10, BinHi: float64(bin+1) / 10, N: 30 + 11*bin, ObservedNegativeRate: 0.6 - 0.05*float64(bin)})
	}
	return RoutingMemoryMock{
		Sessions: RoutingMemorySessionList{Sessions: []RoutingMemorySessionSummary{
			summary, other("a1b2c3d4e5f60718", "codex", "openai.responses.v1", 14, 2.41), other("0f1e2d3c4b5a6978", "openclaw", "openai.chat.v1", 3, 0.12),
		}},
		Session: view, Fleet: fleet,
	}
}

func mockCost(model string, prompt, cached, written, output int) RoutingMemoryTurnCost {
	prices := routingMemoryMockPrices[model]
	cost := RoutingMemoryTurnCost{
		Uncached: float64(prompt-cached-written) * prices[0] / 1e6, CacheRead: float64(cached) * prices[1] / 1e6,
		CacheWrite: float64(written) * prices[2] / 1e6, Output: float64(output) * prices[3] / 1e6,
	}
	cost.Total = cost.Uncached + cost.CacheRead + cost.CacheWrite + cost.Output
	return cost
}
