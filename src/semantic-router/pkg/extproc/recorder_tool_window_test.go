package extproc

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

func evaluateWindowPrefix(t *testing.T, r *OpenAIRouter, steps ...claudeCodeStep) *RequestContext {
	t.Helper()
	request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1, claudeCodeLoop(t, steps...))
	if err != nil {
		t.Fatal(err)
	}
	ctx := &RequestContext{
		SessionID: "private-session", SessionProvenance: SessionProvenanceHeader,
		TraceContext: context.Background(), Headers: map[string]string{}, SemanticRequest: &request,
	}
	if _, _, _, _, err := r.performDecisionEvaluation("vllm-sr/auto", extractSignalConversationHistory(&request), ctx); err != nil {
		t.Fatal(err)
	}
	return ctx
}

func TestToolWindowReplayUsesCommittedDispatchOrder(t *testing.T) {
	r := toolTurnWindowRouter(t, 1, "failure_clear")
	ctx := evaluateWindowPrefix(t, r, readPassed, readPassed)
	cancelled, cancel := context.WithCancel(ctx.TraceContext)
	cancel()
	ctx.TraceContext = cancelled
	if commitAgenticSessionDecision(ctx) == nil {
		t.Fatal("cancelled request committed")
	}
	if d := replayToolWindow(ctx); d == nil || d.Committed || d.Sequence != 0 || d.Action != "uncommitted" {
		t.Fatalf("cancelled prefix: %+v", d)
	}

	var opening, last string
	steps := []claudeCodeStep{readPassed, readPassed, readPassed, readPassed, readPassed}
	for i, want := range []string{"evaluate", "open", "hold", "hold", "evaluate", "evaluate"} {
		count := []int{1, 2, 2, 3, 4, 5}[i]
		ctx := evaluateWindowPrefix(t, r, steps[:count]...)
		if err := commitAgenticSessionDecision(ctx); err != nil {
			t.Fatal(err)
		}
		record := buildReplayRoutingRecord(ctx, "vllm-sr/auto", ctx.VSRSelectedModel, ctx.VSRSelectedDecision.Name)
		d := record.RouteDiagnostics.ToolWindow
		if d == nil || !d.Committed || d.Sequence != i+1 || d.Action != want || len(d.Batch) != 64 || len(d.Session) != 64 {
			t.Fatalf("turn %d: %+v", i, d)
		}
		data, err := json.Marshal(d)
		if err != nil || strings.Contains(string(data), "Makefile") || strings.Contains(string(data), "private-session") {
			t.Fatal("window diagnostics must be payload-free")
		}
		switch i {
		case 1:
			opening = d.Batch
			if len(d.Triggers) != 1 || d.Triggers[0] != "conversation:repeated_reads" || d.Limit != 1 {
				t.Fatalf("opening: %+v", d)
			}
		case 2, 3:
			if d.Step != i-2 || d.Previous != last || d.Origin != opening {
				t.Fatalf("hold: %+v", d)
			}
			policy, ok := ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
			if !ok || policy.Reason != toolTurnHoldReasonWindow || ctx.ladderMove != headers.LadderMoveHold {
				t.Fatalf("window hold: protection=%+v, ladder move=%q", policy, ctx.ladderMove)
			}
		case 5:
			if d.Exit != "" || d.Limit != 0 || d.Suppressed["conversation:repeated_reads"] != "same_run" {
				t.Fatalf("closed window reported another exit: %+v", d)
			}
		case 4:
			key := "conversation:repeated_reads"
			if d.Exit != "limit" || d.Suppressed[key] != "same_run" {
				t.Fatalf("consumed: %+v", d)
			}
			fields := routerreplay.LogFields(record, "router_replay_complete")
			fields["tool_window"].(*routerreplay.ToolWindowDiagnostics).Suppressed[key] = "changed"
			if d.Suppressed[key] != "same_run" {
				t.Fatal("log fields mutated the stored record")
			}
		}
		last = d.Batch
	}
}

func TestToolWindowReplayLosesReplacedPrefix(t *testing.T) {
	r := toolTurnWindowRouter(t, 3, "repair")
	first := evaluateWindowPrefix(t, r, readPassed, readPassed)
	if err := commitAgenticSessionDecision(first); err != nil {
		t.Fatal(err)
	}
	next := evaluateWindowPrefix(t, r, editApplied)
	if err := commitAgenticSessionDecision(next); err != nil {
		t.Fatal(err)
	}
	if d := replayToolWindow(next); d.Exit != "prefix" || d.Previous != "" || d.Action != "evaluate" {
		t.Fatalf("replaced prefix: %+v", d)
	}
}

func TestToolWindowReplayExplainsEarlyExit(t *testing.T) {
	r := toolTurnWindowFailureRouter(t, 6)
	first := evaluateWindowPrefix(t, r, bashFailed)
	if err := commitAgenticSessionDecision(first); err != nil {
		t.Fatal(err)
	}
	next := evaluateWindowPrefix(t, r, bashFailed, bashPassed)
	if err := commitAgenticSessionDecision(next); err != nil {
		t.Fatal(err)
	}
	d := replayToolWindow(next)
	if d.Exit != "recovered" || d.Action != "evaluate" || d.Suppressed["conversation:failed_results"] != "no_new_failure" {
		t.Fatalf("recovery: %+v", d)
	}
	if replayToolWindow(&RequestContext{}) != nil {
		t.Fatal("unexpected window diagnostics on an ordinary route")
	}
}
