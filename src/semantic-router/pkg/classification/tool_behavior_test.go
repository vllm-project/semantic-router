package classification

import (
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

func TestToolFailureRecurrenceIsAnEventSeparateFromRetry(t *testing.T) {
	var req llmprotocol.Request
	for i, tc := range []struct {
		target, out       string
		retry, recurrence int
	}{
		{"one", "Error: blocked", 0, 0},
		{"one", "Error: still blocked", 1, 0},
		{"one", "1 passed in 0.1s", 0, 0},
		{"two", "Error: blocked", 0, 0},
		{"one", "Error: rejected", 0, 1},
		{"one", "Error: rejected", 1, 0},
		{"one", "1 passed in 0.1s", 0, 0},
		{"one", "Error: blocked", 0, 1},
	} {
		p := progressRun(&req, string(rune('a'+i)), tc.target, tc.out).Progress()
		if p.RepairFailures != tc.retry || p.RecurredFailures != tc.recurrence {
			t.Fatalf("step %d: %+v", i, p)
		}
	}
	progressRun(&req, "fixed", "one", "1 passed in 0.1s")
	req.Messages = append(req.Messages, llmprotocol.Message{Role: llmprotocol.RoleUser})
	if p := progressRun(&req, "new", "one", "Error: blocked").Progress(); p.RecurredFailures != 0 {
		t.Fatalf("carried recovery across an instruction: %+v", p)
	}
}

func TestToolSerialPredecessorAndRevisit(t *testing.T) {
	var req llmprotocol.Request
	a := progressRun(&req, "a", "one", "ready")
	b := progressRun(&req, "b", "two", "ready")
	c := progressRun(&req, "c", "one", "ready")
	d := progressRun(&req, "d", "one", "ready")
	if parent, seen := b.SerialPredecessor(); parent != a.Progress().BatchKey || seen {
		t.Fatal("equal output from a different operation is not a revisit")
	}
	if parent, seen := c.SerialPredecessor(); parent != b.Progress().BatchKey || !seen || c.Progress().RepeatedToolResults != 0 {
		t.Fatal("a return after a different operation is diagnostic only")
	}
	if parent, seen := d.SerialPredecessor(); parent != c.Progress().BatchKey || seen || d.Progress().RepeatedToolResults != 1 {
		t.Fatal("an immediate repeat must not also count as a revisit")
	}
	progressRun(&req, "empty", "other", "")
	if parent, seen := progressRun(&req, "gap", "one", "ready").SerialPredecessor(); parent != "" || seen {
		t.Fatal("missing feedback joined unrelated observations")
	}
}
