package store

import (
	"encoding/json"
	"testing"
)

func TestTurnSelectionDiagnosticsRoundTripAndClone(t *testing.T) {
	record := Record{RouteDiagnostics: &RouteDiagnostics{
		TurnSelection: &TurnSelectionDiagnostics{
			Strategy:               "relevance",
			Outcome:                "applied",
			Reason:                 "applied",
			BudgetStatus:           "satisfied",
			ScoringSource:          "lexical",
			TokenCounterSource:     "tokenizer_exact",
			RecoveryStatus:         "not_configured",
			ExaminedMessages:       11,
			ExaminedTurns:          6,
			ProtectedMessages:      1,
			ProtectedTurns:         1,
			EligibleTurns:          5,
			ScoredTurns:            5,
			ContinuityBoostedTurns: 2,
			MinRecentRequested:     1,
			MinRecentRetained:      1,
			RetainedMessages:       7,
			RetainedTurns:          4,
			RemovedMessages:        4,
			RemovedTurns:           2,
			EffectiveInputBudget:   300,
			ReservedOutputTokens:   100,
			FixedOverheadTokens:    60,
			AvailableHistoryBudget: 240,
			RetainedHistoryTokens:  210,
			RemovedHistoryTokens:   190,
			Decisions: []TurnSelectionDecision{
				{TurnID: 0, FirstMessageID: 0, MessageCount: 2, Tokens: 90, Outcome: "retained_ranked", Reason: "relevance"},
				{TurnID: 2, FirstMessageID: 2, MessageCount: 2, Tokens: 95, Outcome: "removed", Reason: "over_token_budget"},
			},
		},
	}}

	encoded, err := json.Marshal(record)
	if err != nil {
		t.Fatal(err)
	}
	var decoded Record
	if err := json.Unmarshal(encoded, &decoded); err != nil {
		t.Fatal(err)
	}
	if decoded.RouteDiagnostics == nil || decoded.RouteDiagnostics.TurnSelection == nil {
		t.Fatalf("turn selection diagnostics lost during JSON round trip: %+v", decoded.RouteDiagnostics)
	}
	got := decoded.RouteDiagnostics.TurnSelection
	if got.Outcome != "applied" || got.RemovedTurns != 2 || got.ContinuityBoostedTurns != 2 || len(got.Decisions) != 2 {
		t.Fatalf("unexpected turn selection round-trip result: %+v", got)
	}

	cloned := cloneRecord(record)
	cloned.RouteDiagnostics.TurnSelection.RemovedTurns = 99
	cloned.RouteDiagnostics.TurnSelection.Decisions[0].Outcome = "mutated"
	if record.RouteDiagnostics.TurnSelection.RemovedTurns != 2 ||
		record.RouteDiagnostics.TurnSelection.Decisions[0].Outcome != "retained_ranked" {
		t.Fatalf("clone mutation aliased original turn selection diagnostics: %+v", record.RouteDiagnostics.TurnSelection)
	}
}

func TestTurnSelectionDiagnosticsRemainOptionalForLegacyReplay(t *testing.T) {
	var record Record
	if err := json.Unmarshal([]byte(`{"route_diagnostics":{"selection_method":"static"}}`), &record); err != nil {
		t.Fatal(err)
	}
	if record.RouteDiagnostics == nil || record.RouteDiagnostics.TurnSelection != nil {
		t.Fatalf("legacy replay invented turn selection diagnostics: %+v", record.RouteDiagnostics)
	}
}
