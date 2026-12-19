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
	if snapshot := holdOf(); snapshot.HeldSteps != 2 || snapshot.HeldBatch != "2" || snapshot.HeldStartBatch != "0" {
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
	if snapshot := holdOf(); snapshot.HeldSteps != 0 || snapshot.HeldLimit != 2 || snapshot.HeldBatch != "3" || snapshot.HeldStartBatch != "3" {
		t.Fatalf("reopened hold = %+v", snapshot)
	}
	record(2, 0, 0)
	if snapshot := holdOf(); snapshot.HeldSteps != 0 || snapshot.HeldUserTurn != 2 {
		t.Fatalf("next instruction's hold = %+v", snapshot)
	}
}

func TestToolWindowAnchorsSurviveSharedStoreRestore(t *testing.T) {
	ResetRouterSessionMemoryForTesting()
	SetRouterSessionStateStore(&fakeRouterSessionStateStore{})
	t.Cleanup(func() {
		SetRouterSessionStateStore(nil)
		ResetRouterSessionMemoryForTesting()
	})
	var start string
	for i, batch := range []string{"original", "latest"} {
		if i > 0 {
			// Preview reads shared state without hydrating the local cache.
			previous, ok := PeekRouterSessionSnapshot("restore", time.Now())
			if !ok || previous.HeldStartBatch != "original" {
				t.Fatalf("missing opening prefix: %+v", previous)
			}
			start = previous.HeldStartBatch
			previous.HeldCandidate.Model = "changed"
			if saved, ok := PeekRouterSessionSnapshot("restore", time.Now()); !ok || saved.HeldCandidate.Model != "premium" {
				t.Fatal("preview mutated the shared held candidate")
			}
		}
		RecordSessionDecision(SessionDecisionParams{
			SessionID: "restore", SelectedModel: "premium", Timestamp: time.Now(),
			HoldWindow: &SessionHoldWindow{
				Decision: "recover", Candidate: config.ModelRef{Model: "premium"},
				Steps: i, Limit: 3, UserTurn: 1, Batch: batch, StartBatch: start,
			},
		})
		ResetRouterSessionMemoryForTesting()
	}
	got, ok := GetRouterSessionSnapshot("restore", time.Now())
	if !ok || got.HeldStartBatch != "original" || got.HeldBatch != "latest" || got.HeldSteps != 1 {
		t.Fatalf("restored window: %+v", got)
	}
	// The first write after a read-only preview preserves the window
	// anchors. Check the next two live dispatches across a shared restore.
	// The client turn count jumps independently of their ordinal.
	seq := RecordSessionDecisionWithSequence(SessionDecisionParams{
		SessionID: "restore", SelectedModel: "worker", TurnIndex: 20,
	})
	ResetRouterSessionMemoryForTesting()
	got, ok = GetRouterSessionSnapshot("restore", time.Now())
	if !ok || !got.HeldClosed || got.HeldBatch != "latest" || seq < 1 {
		t.Fatalf("restored closed window: %+v, sequence %d", got, seq)
	}
	next := RecordSessionDecisionWithSequence(SessionDecisionParams{
		SessionID: "restore", SelectedModel: "premium", TurnIndex: 40,
	})
	if next != seq+1 {
		t.Fatalf("dispatch ordinal jumped from %d to %d", seq, next)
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
