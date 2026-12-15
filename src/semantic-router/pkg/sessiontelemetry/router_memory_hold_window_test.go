package sessiontelemetry

import (
	"strconv"
	"testing"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// A tool-turn hold records the evidence it opened with, advances as it serves,
// keeps a bound it reached, and is replaced only by an escalation the
// instruction's next evidence justifies. A new instruction opens its own.
func TestRecordSessionDecisionKeepsTheToolTurnHoldOfItsInstruction(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	now := time.Now()
	candidate := config.ModelRef{Model: "premium"}
	record := func(userTurn, steps, batch int) {
		RecordSessionDecision(SessionDecisionParams{
			SessionID:     "hold",
			SelectedModel: "premium",
			DecisionName:  "default/escalate",
			DecisionTurn:  userTurn,
			HoldWindow: &SessionHoldWindow{
				Decision:  "default/escalate",
				Candidate: candidate,
				Steps:     steps,
				Limit:     2,
				UserTurn:  userTurn,
				Batch:     strconv.Itoa(batch),
			},
			Timestamp: now,
		})
	}
	holdOf := func() RouterSessionSnapshot {
		t.Helper()
		snapshot, ok := GetRouterSessionSnapshot("hold", now)
		if !ok {
			t.Fatal("session memory is missing")
		}
		return snapshot
	}

	record(1, 0, 0)
	if snapshot := holdOf(); snapshot.HeldLimit != 2 || snapshot.HeldSteps != 0 || snapshot.HeldUserTurn != 1 ||
		snapshot.HeldDecisionName != "default/escalate" || snapshot.HeldCandidate == nil ||
		snapshot.HeldCandidate.Model != "premium" || snapshot.HeldBatch != "0" {
		t.Fatalf("opened hold = %+v", snapshot)
	}
	record(1, 1, 1)
	record(1, 2, 2)
	if snapshot := holdOf(); snapshot.HeldSteps != 2 || snapshot.HeldBatch != "2" {
		t.Fatalf("served hold: %+v", snapshot)
	}
	// A later step never moves the hold back within its instruction.
	record(1, 1, 2)
	if snapshot := holdOf(); snapshot.HeldSteps != 2 {
		t.Fatalf("stepped-back hold = %+v", snapshot)
	}
	// A new escalation carries the evidence that justified it, so it replaces
	// the hold rather than inheriting the bound the previous one used.
	record(1, 0, 3)
	if snapshot := holdOf(); snapshot.HeldSteps != 0 || snapshot.HeldLimit != 2 || snapshot.HeldBatch != "3" {
		t.Fatalf("reopened hold = %+v", snapshot)
	}
	record(2, 0, 0)
	if snapshot := holdOf(); snapshot.HeldSteps != 0 || snapshot.HeldUserTurn != 2 {
		t.Fatalf("next instruction's hold = %+v", snapshot)
	}
}

// A hold with no bound, no candidate or no decision is not a hold.
func TestRecordSessionDecisionIgnoresAnIncompleteHold(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	t.Cleanup(ResetRouterSessionMemoryForTesting)
	now := time.Now()
	for _, window := range []*SessionHoldWindow{
		nil,
		{Candidate: config.ModelRef{Model: "premium"}, Limit: 2, UserTurn: 1},
		{Decision: "default/escalate", Limit: 2, UserTurn: 1},
		{Decision: "default/escalate", Candidate: config.ModelRef{Model: "premium"}, UserTurn: 1},
	} {
		RecordSessionDecision(SessionDecisionParams{
			SessionID:     "incomplete",
			SelectedModel: "premium",
			DecisionTurn:  1,
			HoldWindow:    window,
			Timestamp:     now,
		})
	}
	snapshot, ok := GetRouterSessionSnapshot("incomplete", now)
	if !ok || snapshot.HeldLimit != 0 || snapshot.HeldCandidate != nil {
		t.Fatalf("incomplete hold recorded: %+v", snapshot)
	}
}
