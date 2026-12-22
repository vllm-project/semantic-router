package testcases

import (
	"context"
	"fmt"
	"net/http"
	"strings"
	"time"

	"k8s.io/client-go/kubernetes"

	"github.com/vllm-project/semantic-router/e2e/pkg/fixtures"
	pkgtestcases "github.com/vllm-project/semantic-router/e2e/pkg/testcases"
)

// The masking profile's agent-session recipe has a session_up decision whose
// ladder puts agentSessionFirstModel on rung 0 and agentSessionEditModel on
// rung 1, with retention move: up.
const ladderMoveReason = "reason=retention_move"

func init() {
	pkgtestcases.Register("agent-session-moves-along-a-ladder", pkgtestcases.TestCase{
		Priority:    pkgtestcases.P1,
		Description: "A decision with retention move: up routes a session one rung above the model it holds and stays at the ladder's top, and without a held model it does not apply, so the next decision the same signals match routes the request",
		Tags:        []string{"session", "learning", "agent", "functional"},
		Fn:          testAgentSessionMovesAlongALadder,
	})
}

func testAgentSessionMovesAlongALadder(
	ctx context.Context,
	client *kubernetes.Clientset,
	opts pkgtestcases.TestCaseOptions,
) error {
	session, err := fixtures.OpenServiceSession(ctx, client, opts)
	if err != nil {
		return err
	}
	defer session.Close()

	held := http.Header{agentSessionHeader: {fmt.Sprintf("ladder-%d", time.Now().UnixNano())}}
	turns := []struct {
		name         string
		headers      http.Header
		text         string
		wantDecision string
		wantModel    string
		wantAction   string
	}{
		{name: "instruction", headers: held, text: "e2e-session-plan the parser change", wantDecision: "session_plan", wantModel: agentSessionFirstModel},
		{name: "move up", headers: held, text: "e2e-session-up the parser change", wantDecision: "session_up", wantModel: agentSessionEditModel, wantAction: "action=move_up"},
		{name: "top rung", headers: held, text: "e2e-session-up the parser change", wantDecision: "session_up", wantModel: agentSessionEditModel, wantAction: "action=hold_current"},
		// Nothing is held without a session, so session_up does not apply and
		// session_plan, which the same keywords match, routes the request.
		{name: "no held model", text: "e2e-session-up e2e-session-plan the parser change", wantDecision: "session_plan", wantModel: agentSessionFirstModel},
	}
	var seen []string
	for _, turn := range turns {
		resp, err := runMaskingRawRequest(ctx, session, "/v1/chat/completions", agentSessionBodies["/v1/chat/completions"](turn.text), turn.headers)
		if err != nil {
			return fmt.Errorf("%s: %w", turn.name, err)
		}
		if resp.StatusCode != http.StatusOK {
			return fmt.Errorf("%s returned HTTP %d: %s", turn.name, resp.StatusCode, truncateString(string(resp.Body), 300))
		}
		decision := resp.Headers.Get("x-vsr-selected-decision")
		model := resp.Headers.Get("x-vsr-selected-model")
		trace := resp.Headers.Get(traceHeader)
		moved := strings.Contains(trace, ladderMoveReason)
		if decision != turn.wantDecision || model != turn.wantModel || moved != (turn.wantAction != "") ||
			(turn.wantAction != "" && !strings.Contains(trace, turn.wantAction)) {
			return fmt.Errorf("%s: decision %q model %q, want %q %q with %q (trace: %s)",
				turn.name, decision, model, turn.wantDecision, turn.wantModel, turn.wantAction, truncateString(trace, 500))
		}
		seen = append(seen, fmt.Sprintf("%s=%s on %s", turn.name, decision, model))
	}
	if opts.SetDetails != nil {
		opts.SetDetails(map[string]interface{}{"turns": seen})
	}
	return nil
}
