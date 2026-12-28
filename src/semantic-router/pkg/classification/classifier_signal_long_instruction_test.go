package classification

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"
)

// pacedDecisionGateway answers as decisionGateway does, after a fixed cost
// and a cost per estimated token of the state, as a hosted decision model
// does: one was measured at 0.9 s for a short state and 3.7 s for a view of
// 1,700 tokens of logs.
type pacedDecisionGateway struct {
	decisionGateway
	base, perToken time.Duration
}

func (g *pacedDecisionGateway) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	raw, _ := io.ReadAll(r.Body)
	var body struct {
		State string `json:"state"`
	}
	_ = json.Unmarshal(raw, &body)
	select {
	case <-time.After(g.base + time.Duration(signalTextUnits(body.State)/4)*g.perToken):
	case <-r.Context().Done():
		return
	}
	r.Body = io.NopCloser(bytes.NewReader(raw))
	g.decisionGateway.ServeHTTP(w, r)
}

// incidentInstruction is an instruction that opens with its task and pastes
// a log of about size bytes after it, as an agent harness's long turn does.
func incidentInstruction(size int) string {
	var log strings.Builder
	for line := 0; log.Len() < size; line++ {
		fmt.Fprintf(&log, "2026-12-15T12:%02d:%02d.%03dZ INFO  payments req=%08x POST /api/v1/charge status=200 latency_ms=%d\n",
			line/60%60, line%60, line*37%1000, line*2654435761%(1<<32), line*13%480)
	}
	return "Here is a log from a payment service, between the <log> tags below. Find the only line whose level is FATAL " +
		"and write its request id to answers/incident.txt. Change nothing else.\n\n<log>\n" + log.String() + "</log>"
}

// An agent session's routing rules read one bounded text, so a long
// instruction is decided within the decision model's timeout: the view keeps
// the instruction's task, which opens it, and the end of its log, within the
// deployment's 1,024 tokens. A short instruction reads as it always did.
func TestALongInstructionIsDecidedWithinTheDecisionTimeout(t *testing.T) {
	for name, current := range map[string]string{
		"short": "That is wrong, the reads still miss.",
		"long":  incidentInstruction(100_000),
	} {
		t.Run(name, func(t *testing.T) {
			gateway := &pacedDecisionGateway{base: 100 * time.Millisecond, perToken: time.Millisecond}
			classifier := sharedTextStateClassifier(t, gateway, sharedTextStateInput)
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			started := time.Now()
			signals, err := classifier.EvaluateAllSignalsWithHeaders(SignalEvaluationInput{
				Text: current, CurrentUserText: current, HasPriorAssistantReply: true,
				PriorUserMessages: []string{"Plan the cache migration.", "Implement step one."},
				RequestFacts: RequestFacts{Context: ctx, Turns: []ConversationTurn{
					{Role: "user", Text: "Plan the cache migration."},
					{Role: "assistant", Text: "Plan: move reads, then writes."},
					{Role: "user", Text: "Implement step one."},
					{Role: "assistant", Text: "Step one is done."},
				}},
			})
			if err != nil {
				t.Fatal(err)
			}
			for _, signal := range []string{"systemone:role", "systemone:same_kind", "systemone:difficulty", "user_feedback:wrong", "turn_relation:continues"} {
				if code, failed := signals.SignalErrors[signal]; failed {
					t.Fatalf("%s failed after %s: %s", signal, time.Since(started), code)
				}
			}
			requests := gateway.requests()
			if len(requests) != 1 {
				t.Fatalf("%d calls, want one", len(requests))
			}
			var state string
			if err := json.Unmarshal(requests[0]["state"], &state); err != nil {
				t.Fatal(err)
			}
			const earlier = "Previous instruction:\nImplement step one.\n\nPrevious answer:\nStep one is done.\n\nCurrent instruction:\n"
			if name == "short" {
				if state != earlier+current {
					t.Fatalf("a short state changed: %q", state)
				}
				return
			}
			if !strings.HasPrefix(state, earlier+"Here is a log from a payment service") || !strings.HasSuffix(state, "</log>") {
				t.Fatalf("the view lost the instruction's task or its end: %.200q ... %.100q", state, state[max(0, len(state)-100):])
			}
			if tokens := signalTextUnits(state) / 4; tokens > 1024+32 {
				t.Fatalf("the state has %d estimated tokens, over the deployment's 1,024", tokens)
			}
		})
	}
}
