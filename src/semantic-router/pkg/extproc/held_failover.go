package extproc

import (
	"encoding/json"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// After a fallback answers a held tool turn, or a kept or moved request, the
// session holds the model that answered for the rest of the instruction, so a
// loop whose model fails meets one failure, not one per tool turn. The next
// instruction starts again from the model the instruction was held on, so a
// keep, a move or a fresh decision can route to it again.

// routerHeldFailovers keeps, per protection owner, the model an instruction
// was held on before a fallback answered one of its requests.
var routerHeldFailovers = newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)

const heldFailoverID = "held_failover"

// heldFailover is the note of one instruction's failover: the user and the
// decision that own it, the model the instruction was held on, and the model
// the fallback handed the session to. Refusal marks a handover after the
// provider refused the instruction's answer (handOverAfterRefusal), and Handoff
// one its decision planned (planHandoff).
type heldFailover struct {
	User         string          `json:"user"`
	DecisionTurn int             `json:"decision_turn"`
	Held         config.ModelRef `json:"held"`
	Served       string          `json:"served"`
	Refusal      bool            `json:"refusal,omitempty"`
	Handoff      plannedHandoff  `json:"handoff,omitempty"`
}

func resetHeldFailoversForTesting() {
	routerHeldFailovers = newSessionMemo("held-failovers", sessionMemoLimit, sessionMemoBytes)
}

// heldFailoverKey is the note's key: the namespaced protection key that owns
// the session's state, which keeps a subagent's or a side request's failover
// apart from the main loop's.
func heldFailoverKey(owner string) sessionMemoKey {
	return sessionMemoKey{scope: owner, id: heldFailoverID}
}

// readHeldFailover reads the note as the shared state store holds it: the
// next instruction drops it on whichever Router serves that, and another
// Router's copy must not outlive the drop.
func readHeldFailover(key sessionMemoKey, ttl time.Duration, now time.Time) (heldFailover, bool) {
	return decodeHeldFailover(routerHeldFailovers.getStored(key, ttl, now))
}

// heldFailoverOf reads owner's note while the request is routed.
func (r *OpenAIRouter) heldFailoverOf(ctx *RequestContext, owner string) (heldFailover, bool) {
	return decodeHeldFailover(routerHeldFailovers.getStoredFor(ctx, heldFailoverKey(owner), r.sessionMemoTTL(), time.Now()))
}

func decodeHeldFailover(entry sessionMemoEntry, ok bool) (heldFailover, bool) {
	if !ok {
		return heldFailover{}, false
	}
	var noted heldFailover
	if err := json.Unmarshal([]byte(entry.value), &noted); err != nil {
		return heldFailover{}, false
	}
	return noted, true
}

// rememberHeldFailover notes held as the model the instruction of owner was
// held on, after a fallback that answered with served took the session over,
// and returns the model it noted. A later failover of the same instruction
// keeps the first held model and notes the model it handed the session to.
func (r *OpenAIRouter) rememberHeldFailover(owner *sessiontelemetry.SessionDecisionParams, held config.ModelRef, served string) *config.ModelRef {
	return r.noteHeldFailover(owner, held, served, false)
}

// noteHeldFailover notes a handover as rememberHeldFailover does, marked as
// one after a provider's refusal when refusal is set.
func (r *OpenAIRouter) noteHeldFailover(owner *sessiontelemetry.SessionDecisionParams, held config.ModelRef, served string, refusal bool) *config.ModelRef {
	return r.noteHeldTurn(owner, heldFailover{Held: held, Served: served, Refusal: refusal})
}

// noteHeldTurn writes the note of the owner's instruction, which keeps the
// model an earlier note of the same instruction says it was held on, and
// returns that model.
func (r *OpenAIRouter) noteHeldTurn(owner *sessiontelemetry.SessionDecisionParams, note heldFailover) *config.ModelRef {
	if owner.SessionID == "" {
		return nil
	}
	key := heldFailoverKey(owner.SessionID)
	ttl, now := r.sessionMemoTTL(), time.Now()
	if noted, ok := readHeldFailover(key, ttl, now); ok && noted.User == owner.UserID && noted.DecisionTurn == owner.DecisionTurn {
		note.Held = noted.Held
	}
	note.User, note.DecisionTurn = owner.UserID, owner.DecisionTurn
	value, err := json.Marshal(note)
	if err != nil {
		return nil
	}
	routerHeldFailovers.put(key, string(value), note.Held.Model, ttl, now)
	return &note.Held
}

// restoreHeldModel gives the session the model its last instruction was held
// on again when a fallback moved that instruction to another model and the
// request, of the same protection owner and user, starts a new instruction.
// The session changes hands only from the model the fallback handed it to,
// and only while the instruction's decision is still its last. The first
// request of a compacted conversation, and a tool turn whose history was
// rewritten, go on with the instruction under the turn their new history
// counts, and a turn the agent's harness wrote goes on with it under a turn of
// its own: the note moves to that turn.
func (r *OpenAIRouter) restoreHeldModel(ctx *RequestContext, facts classification.ConversationFacts) {
	cfg := r.Config.RouterLearning.Protection
	if ctx.learningPreview != nil || !r.Config.RouterLearning.Enabled || !cfg.EffectiveEnabled() {
		return
	}
	identity, ok := r.protectionIdentity(ctx, cfg)
	if !ok {
		return
	}
	owner := sessionStateKey(ctx, identity.memoryKey)
	key := heldFailoverKey(owner)
	ttl, now := r.sessionMemoTTL(), time.Now()
	noted, ok := r.heldFailoverOf(ctx, owner)
	if !ok || noted.User != extractUserID(ctx) || noted.DecisionTurn == facts.TurnIndex+1 {
		return
	}
	if ctx.continuesCompaction() || ctx.harnessTurn() || ctx.answersInstruction(noted.DecisionTurn) {
		noted.DecisionTurn = facts.TurnIndex + 1
		if value, err := json.Marshal(noted); err == nil {
			routerHeldFailovers.put(key, string(value), noted.Held.Model, ttl, now)
		}
		return
	}
	// While the held model's vendor cools down after its server error, the
	// session stays with the model that answered in its place.
	if r.heldModelCoolsDown(ctx, noted.Held) {
		ctx.anchorCoolingDown = &noted
		return
	}
	routerHeldFailovers.drop(key)
	restored, reason := sessiontelemetry.RecordSessionServedModelForDecision(owner, noted.DecisionTurn, noted.Served, noted.Held.Model, &noted.Held), anchorRestoredNewInstruction
	if _, on := r.failoverPolicy(); on {
		// The instructions the cool-down kept off the anchor made decisions of
		// their own on the model that answered; the session returns while it
		// is still there.
		if !restored {
			restored = sessiontelemetry.RecordSessionServedModel(owner, noted.Served, noted.Held.Model, &noted.Held)
		}
		reason = anchorRestoredVendorCooledDown
	}
	if restored {
		ctx.anchorRestored = &anchorRestore{model: noted.Held.Model, reason: reason}
	}
}

// anchorRestore is the anchor a new instruction was given back, and why: its
// vendor's cool-down ended, or, without the failover's cool-down, the
// instruction is new.
type anchorRestore struct {
	model, reason string
}

const (
	anchorRestoredVendorCooledDown = "vendor_cooled_down"
	anchorRestoredNewInstruction   = "new_instruction"
)
