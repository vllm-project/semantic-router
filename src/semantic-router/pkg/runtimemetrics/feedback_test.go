package runtimemetrics

import (
	"fmt"
	"math"
	"sync"
	"testing"
	"time"
)

func TestFeedbackObserverCalibrationAndStaySwitchSeparation(t *testing.T) {
	obs := NewFeedbackObserver(FeedbackConfig{
		Enabled:         true,
		WindowSize:      64,
		EWMAAlpha:       0.25,
		MaxSampleAge:    10 * time.Minute,
		MinCalibSamples: 3,
	})

	now := time.Now().UTC()

	// Record 8 stay turns with warm cache and fast TTFT.
	for i := 0; i < 8; i++ {
		ttftSec := 0.140 + float64(i)*0.005
		tpotSec := 0.011
		e2eSec := ttftSec + 128.0*tpotSec
		predTTFT := 190.0 // systematically over-predicting by ~40ms
		predE2E := 1750.0
		obs.Record(FeedbackEvent{
			RequestID:                  fmt.Sprintf("stay-%d", i),
			SessionID:                  "sess-alpha",
			DecisionName:               "code_route",
			LogicalModel:               "qwen-coder",
			ServedModel:                "Qwen/Qwen2.5-Coder-32B",
			PreviousModel:              "qwen-coder",
			Switched:                   false,
			Streaming:                  true,
			PromptTokens:               2400,
			CachedPromptTokens:         1920, // 80% cache hit
			CachedPromptTokensReported: true,
			CompletionTokens:           128,
			TTFTSeconds:                &ttftSec,
			TPOTSeconds:                &tpotSec,
			E2ESeconds:                 &e2eSec,
			PredictedTTFTMs:            &predTTFT,
			PredictedCompletionMs:      &predE2E,
			StatusCode:                 200,
			Succeeded:                  true,
			EvidenceObservedAt:         &now,
			CompletedAt:                now.Add(time.Duration(i) * time.Second),
		})
	}

	// Record 5 switch turns with cold cache and higher TTFT.
	for i := 0; i < 5; i++ {
		ttftSec := 0.420 + float64(i)*0.010
		tpotSec := 0.012
		e2eSec := ttftSec + 128.0*tpotSec
		predTTFT := 360.0
		predE2E := 1950.0
		predSwitch := 240.0
		obs.Record(FeedbackEvent{
			RequestID:                  fmt.Sprintf("switch-%d", i),
			SessionID:                  "sess-alpha",
			DecisionName:               "code_route",
			LogicalModel:               "qwen-coder",
			ServedModel:                "Qwen/Qwen2.5-Coder-32B",
			PreviousModel:              "llama-8b",
			Switched:                   true,
			Streaming:                  true,
			PromptTokens:               2400,
			CachedPromptTokens:         240, // 10% cache hit on switch
			CachedPromptTokensReported: true,
			CompletionTokens:           128,
			TTFTSeconds:                &ttftSec,
			TPOTSeconds:                &tpotSec,
			E2ESeconds:                 &e2eSec,
			PredictedTTFTMs:            &predTTFT,
			PredictedCompletionMs:      &predE2E,
			PredictedSwitchCostMs:      &predSwitch,
			StatusCode:                 200,
			Succeeded:                  true,
			EvidenceObservedAt:         &now,
			CompletedAt:                now.Add(time.Duration(10+i) * time.Second),
		})
	}

	// Record 1 timeout failure.
	obs.Record(FeedbackEvent{
		RequestID:     "fail-1",
		LogicalModel:  "qwen-coder",
		ServedModel:   "Qwen/Qwen2.5-Coder-32B",
		StatusCode:    504,
		Succeeded:     false,
		Timeout:       true,
		CompletedAt:   now.Add(20 * time.Second),
	})

	modelIDs := map[string]string{"qwen-coder": "Qwen/Qwen2.5-Coder-32B"}
	summary, ok := obs.Summary("qwen-coder", modelIDs)
	if !ok {
		t.Fatal("expected feedback summary for qwen-coder")
	}
	if summary.TotalRequests != 14 || summary.SuccessfulRequests != 13 || summary.FailedRequests != 1 || summary.TimeoutRequests != 1 {
		t.Fatalf("unexpected request counts: %+v", summary)
	}
	if summary.StayRequests != 8 || summary.SwitchRequests != 5 {
		t.Fatalf("expected 8 stay and 5 switch requests, got stay=%d switch=%d", summary.StayRequests, summary.SwitchRequests)
	}
	if summary.StayEWMA_TTFTMs == nil || summary.SwitchEWMA_TTFTMs == nil {
		t.Fatalf("expected both StayEWMA_TTFTMs and SwitchEWMA_TTFTMs, got %+v", summary)
	}
	if *summary.SwitchEWMA_TTFTMs <= *summary.StayEWMA_TTFTMs+150.0 {
		t.Fatalf("expected switch TTFT EWMA (%.1f) >> stay TTFT EWMA (%.1f)", *summary.SwitchEWMA_TTFTMs, *summary.StayEWMA_TTFTMs)
	}
	if summary.ObservedSwitchPenaltyMs == nil || *summary.ObservedSwitchPenaltyMs < 150.0 {
		t.Fatalf("expected positive ObservedSwitchPenaltyMs >= 150ms, got %+v", summary.ObservedSwitchPenaltyMs)
	}
	if summary.ObservedStayCacheRatio == nil || summary.ObservedSwitchCacheRatio == nil {
		t.Fatalf("expected stay/switch cache ratios, got %+v", summary)
	}
	if *summary.ObservedStayCacheRatio <= *summary.ObservedSwitchCacheRatio {
		t.Fatalf("expected stay cache ratio (%.2f) > switch cache ratio (%.2f)",
			*summary.ObservedStayCacheRatio, *summary.ObservedSwitchCacheRatio)
	}
	if summary.TTFTQuantilesMs == nil || !summary.TTFTQuantilesMs.Valid() {
		t.Fatalf("expected valid TTFTQuantilesMs, got %+v", summary.TTFTQuantilesMs)
	}
	if summary.TTFTResidual.Samples < 10 || summary.TTFTResidual.MeanAbsoluteErrorMs <= 0 {
		t.Fatalf("expected calibrated TTFTResidual, got %+v", summary.TTFTResidual)
	}
	if summary.SwitchCostResidual.Samples < 3 {
		t.Fatalf("expected SwitchCostResidual samples >= 3, got %+v", summary.SwitchCostResidual)
	}

	// Verify lookup by logical alias even without explicit map.
	aliasSummary, ok := obs.Summary("qwen-coder", nil)
	if !ok || aliasSummary.ServedModel != "Qwen/Qwen2.5-Coder-32B" {
		t.Fatalf("expected logical alias lookup to resolve served model, got ok=%v summary=%+v", ok, aliasSummary)
	}

	all := obs.AllSummaries()
	if len(all) != 1 {
		t.Fatalf("expected 1 model in AllSummaries, got %d", len(all))
	}
	events := obs.RecentEvents(5)
	if len(events) != 5 {
		t.Fatalf("expected 5 recent events, got %d", len(events))
	}
}

func TestFeedbackObserverCalibrateFromBatchAndConcurrency(t *testing.T) {
	obs := NewFeedbackObserver(DefaultFeedbackConfig())

	var batch []FeedbackEvent
	for i := 0; i < 20; i++ {
		ttft := 0.22
		tpot := 0.015
		e2e := ttft + 100*tpot
		batch = append(batch, FeedbackEvent{
			RequestID:        fmt.Sprintf("batch-%d", i),
			LogicalModel:     "model-a",
			ServedModel:      "model-a",
			PromptTokens:     1000,
			CompletionTokens: 100,
			TTFTSeconds:      &ttft,
			TPOTSeconds:      &tpot,
			E2ESeconds:       &e2e,
			StatusCode:       200,
			Succeeded:        true,
		})
	}
	applied := obs.CalibrateFromBatch(batch)
	if applied != 20 {
		t.Fatalf("expected 20 batch events applied, got %d", applied)
	}

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for j := 0; j < 25; j++ {
				ttft := 0.18 + float64(j)*0.002
				obs.Record(FeedbackEvent{
					LogicalModel:     "model-a",
					ServedModel:      "model-a",
					PromptTokens:     512,
					CompletionTokens: 64,
					TTFTSeconds:      &ttft,
					StatusCode:       200,
					Succeeded:        true,
				})
				_, _ = obs.Summary("model-a", nil)
			}
		}(g)
	}
	wg.Wait()

	summary, ok := obs.Summary("model-a", nil)
	if !ok || summary.TotalRequests != 220 {
		t.Fatalf("expected 220 total requests after concurrent recording, got ok=%v count=%d", ok, summary.TotalRequests)
	}
	if math.IsNaN(summary.PrefillMsPerToken) || summary.PrefillMsPerToken <= 0 {
		t.Fatalf("invalid calibrated prefill slope: %v", summary.PrefillMsPerToken)
	}
}
