package extproc

import (
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// A decision's handoff (config.DecisionHandoff) moves a held tool loop to a
// cheaper model of the decision at the point where the work is under way. The
// loop is where the evidence is: before it, the Router has only the
// instruction's words to go by; in it, the conversation shows whether the work
// was edited, whether something ran since and whether anything fails. The
// direction is what makes one change worth its price: the cheaper model reads
// the prompt anew at its own low price and works on with the stronger one's
// findings in front of it, while a change the other way has the dear model
// write the whole prompt to its cache and read a weaker one's attempts first.
// So a loop is handed over once, comes back once if the model that took it is
// stuck, and then stays; the next instruction starts from the model this one
// was decided on, as after a failover (restoreHeldModel).

// plannedHandoff is what a held tool turn does under its decision's handoff.
type plannedHandoff string

const (
	// handoffGiven hands the loop to the decision's handoff model.
	handoffGiven plannedHandoff = "given"
	// handoffReturned gives it back to the model the instruction was decided
	// on, for the rest of the instruction.
	handoffReturned plannedHandoff = "returned"
)

// The protection reasons of the two turns that change the loop's model.
const (
	plannedHandoffReason = "planned_handoff"
	handoffReturnReason  = "handoff_return"
)

// handoffEdits is how many tool turns edit the work before it is under way. A
// single edit can still be a question to the code: a script the model runs, or
// a line that prints what it wants to know.
const handoffEdits = 2

// turnWork is what an instruction's tool loop shows of its work so far.
type turnWork struct {
	// toolTurns is how many times the model called tools and was answered.
	toolTurns int
	// edits is how many tool turns edited the work, editing whether the turn
	// under way did, and checked whether something ran after handoffEdits.
	edits            int
	editing, checked bool
	// failures is how many tool results in a row failed up to now.
	failures int
}

// underWay reports a loop past its open questions: the work was edited, ran
// since, and nothing is failing.
func (w turnWork) underWay(facts classification.ConversationFacts) bool {
	return w.checked && w.failures == 0 && facts.FailedTestRuns == 0
}

// turnWorkOf reads the tool loop of the request's instruction from the
// conversation the client sent, so it needs no state and reads the same on
// every replica.
func turnWorkOf(ctx *RequestContext) turnWork {
	messages, authors := originalConversation(ctx).Messages, ctx.turnAuthors()
	start := len(messages)
	for start > 0 {
		message := messages[start-1]
		if message.Role == llmprotocol.RoleUser && !message.WithToolResults && !message.ToolResultMedia &&
			userMessageTurnKind(message, authors) == headers.TurnKindInstruction {
			break
		}
		start--
	}
	var work turnWork
	calls, calling := map[string]*llmprotocol.ToolCall{}, false
	for _, message := range messages[start:] {
		for index := range message.Content {
			switch content := &message.Content[index]; {
			case content.Kind == llmprotocol.ContentToolCall && content.ToolCall != nil:
				calls[content.ToolCall.ID] = content.ToolCall
				work.called(content.ToolCall)
				calling = true
			case content.Kind == llmprotocol.ContentToolResult && content.ToolResult != nil:
				// A model's parallel calls are answered together: one turn.
				if calling {
					work.toolTurns++
					calling = false
				}
				work.answered(classification.ToolResultStatusOf(ctx.SourceFormat, calls[content.ToolResult.CallID],
					content.ToolResult.IsError, semanticText(content.ToolResult.Content)))
			}
		}
	}
	return work
}

func (w *turnWork) called(call *llmprotocol.ToolCall) {
	work, before := classification.ToolWorkOf(call), w.edits
	if work.Makes && !w.editing {
		w.edits++
		w.editing = true
	}
	w.checked = w.checked || work.Runs && before >= handoffEdits || work.RunsMade && w.edits >= handoffEdits
}

func (w *turnWork) answered(status classification.ToolResultStatus) {
	w.editing = false
	if status == classification.ToolResultFailed {
		w.failures++
		return
	}
	w.failures = 0
}

// planHandoff moves the hold of a tool turn along its decision's handoff:
// to the handoff's model once the work is under way, and back when that model
// is stuck. Every other turn keeps the hold it has. The model that takes the
// turn has to serve the request, with its output limit, and a conversation with
// provider state only its model reads stays where it is.
func (r *OpenAIRouter) planHandoff(ctx *RequestContext, owner string, facts classification.ConversationFacts, hold *toolTurnHold) {
	decision := hold.decision
	if decision.Handoff == nil || hold.refusal || hold.continuation || hold.harness {
		return
	}
	noted, handed := readHeldFailover(heldFailoverKey(owner), r.sessionMemoTTL(), time.Now())
	handed = handed && noted.User == extractUserID(ctx) && noted.DecisionTurn == facts.TurnIndex+1
	var next config.ModelRef
	var plan plannedHandoff
	switch {
	case handed && noted.Handoff == handoffGiven && noted.Served == hold.candidate.Model:
		stuck, limit := turnWorkOf(ctx), decision.Handoff.MaxFailures()
		if limit == 0 || max(stuck.failures, facts.FailedTestRuns) < limit {
			return
		}
		next, plan = noted.Held, handoffReturned
	case handed:
		return // A fallback or a refusal moved the loop, or it came back: it stays.
	default:
		ref := decision.HandoffRef()
		if ref == nil || sameLadderModel(*ref, hold.candidate) || r.handoffClimbs(decision, hold.candidate, *ref) {
			return
		}
		if work := turnWorkOf(ctx); work.toolTurns < decision.Handoff.MinToolTurns() || !work.underWay(facts) {
			return
		}
		next, plan = *ref, handoffGiven
	}
	if bound, _ := nonPortableContextBinding(ctx); bound {
		return
	}
	held, rung, ok := r.holdOn(decision, next)
	if !ok || !r.heldCandidateServes(ctx, held, next) ||
		r.outputLimitOverruns(ctx, held, next.Model, moveOutputLimit(ctx, held)) {
		return
	}
	logging.ComponentEvent("extproc", "tool_loop_handoff", map[string]interface{}{
		"request_id": ctx.RequestID,
		"decision":   decision.Name,
		"plan":       string(plan),
		"from":       hold.candidate.Model,
		"to":         next.Model,
	})
	hold.opener = hold.candidate
	if plan == handoffReturned {
		hold.opener = noted.Held
	}
	hold.decision, hold.candidate, hold.rung, hold.handoff = held, next, rung, plan
}

// handoffClimbs reports a handoff that does not lead down the decision's
// ladder: the held model is on the handoff's rung already, or below it.
func (r *OpenAIRouter) handoffClimbs(decision *config.Decision, held, to config.ModelRef) bool {
	if !decision.Moves() {
		return false
	}
	place, listed := r.placeOnLadder(decision.ModelRefs, held)
	return listed && place.low <= float64(to.Rung)
}

// commitHandoff notes a handoff once its request is on its way, so a request
// that was refused before moves nothing. The note is the one a failover leaves:
// the loop's later turns are held on the model that took it, and the next
// instruction starts from the opener.
func (r *OpenAIRouter) commitHandoff(ctx *RequestContext) {
	hold, owner := ctx.toolTurnHold, ctx.committedSessionDecision
	if hold == nil || hold.handoff == "" || owner == nil {
		return
	}
	r.noteHeldTurn(owner, heldFailover{Held: hold.opener, Served: hold.candidate.Model, Handoff: hold.handoff})
}
