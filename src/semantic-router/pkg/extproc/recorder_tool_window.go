package extproc

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
)

func (ctx *RequestContext) beginToolWindowTrace(facts classification.ConversationFacts) {
	ctx.toolWindowTrace = &routerreplay.ToolWindowDiagnostics{
		Version: 1, Turn: facts.TurnIndex + 1,
		Active:             conversationFactsIndicateActiveToolLoop(facts),
		RequestClassHeader: ctx.requestClassHeader,
	}
}

func (ctx *RequestContext) noteWindowExit(reason string) {
	if d := ctx.toolWindowTrace; d != nil {
		d.Exit = reason
	}
}

// Only positive leaves in the decision that served the window are consumed.
// A guard below NOT is evaluated normally, even if it mentions the same rule.
func positiveWindowLeaves(node config.RuleNode, visit func(config.RuleNode)) {
	if node.IsLeaf() {
		visit(node)
		return
	}
	if !strings.EqualFold(node.Operator, config.RuleOperatorNot) {
		for _, child := range node.Conditions {
			positiveWindowLeaves(child, visit)
		}
	}
}

func (ctx *RequestContext) noteSuppressedSignals(node config.RuleNode, stale map[string]bool) {
	d := ctx.toolWindowTrace
	if d == nil {
		return
	}
	e := ctx.toolEvidence()
	repeats, _, _ := e.RepetitionAt(d.Previous)
	positiveWindowLeaves(node, func(leaf config.RuleNode) {
		key := leaf.Type + ":" + leaf.Name
		if !stale[key] {
			return
		}
		if d.Suppressed == nil {
			d.Suppressed = make(map[string]string)
		}
		switch {
		case d.Previous != "" && e.Progress().BatchKey == d.Previous:
			d.Suppressed[key] = "same_batch"
		case repeats >= 0 || key == ctx.consumedSweep.Signal:
			d.Suppressed[key] = "same_run"
		default:
			d.Suppressed[key] = "no_new_failure"
		}
	})
}

// Called when building the replay record, after final dispatch admission.
// A cache hit, failed encoding or cancelled request must not advance replay.
func replayToolWindow(ctx *RequestContext) *routerreplay.ToolWindowDiagnostics {
	d := ctx.toolWindowTrace.Clone()
	if d == nil {
		return nil
	}
	triggers := d.Triggers
	d.Triggers = nil
	d.Action = "uncommitted"
	p := ctx.committedSessionDecision
	if !d.Committed || p == nil {
		return d
	}
	digest := sha256.Sum256([]byte(p.SessionID))
	d.Session = hex.EncodeToString(digest[:])
	if ctx.toolEvidence != nil {
		evidence := ctx.toolEvidence()
		d.Batch = evidence.Progress().BatchKey
		d.ParentBatch, d.Revisited = evidence.SerialPredecessor()
	}
	d.Action = "evaluate"
	if h := p.HoldWindow; h != nil {
		d.Step, d.Limit = h.Steps, h.Limit
		if ctx.toolTurnHold != nil && ctx.toolTurnHold.holdsWindow() {
			d.Action = "hold"
		} else {
			d.Action = "open"
			d.Triggers = triggers
		}
	} else if ctx.toolTurnHold != nil {
		// Another protection policy owns this turn.
		d.Action = "protection"
	}
	return d
}
