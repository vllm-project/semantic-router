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

// routerHeldFailovers keeps, per session, the model an instruction was held
// on before a fallback answered one of its requests.
var routerHeldFailovers = newSessionMemo(sessionMemoLimit, sessionMemoBytes)

const heldFailoverID = "held_failover"

type heldFailover struct {
	Session      string          `json:"session"`
	DecisionTurn int             `json:"decision_turn"`
	Held         config.ModelRef `json:"held"`
}

func resetHeldFailoversForTesting() {
	routerHeldFailovers = newSessionMemo(sessionMemoLimit, sessionMemoBytes)
}

func readHeldFailover(key sessionMemoKey, ttl time.Duration, now time.Time) (heldFailover, bool) {
	entry, ok := routerHeldFailovers.get(key, ttl, now)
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
// held on. A later failover of the same instruction keeps the first note.
func (r *OpenAIRouter) rememberHeldFailover(ctx *RequestContext, owner *sessiontelemetry.SessionDecisionParams, held config.ModelRef) {
	scope := sessionMemoScope(ctx)
	if scope == "" {
		return
	}
	key := sessionMemoKey{scope: scope, id: heldFailoverID}
	ttl, now := r.sessionMemoTTL(), time.Now()
	if noted, ok := readHeldFailover(key, ttl, now); ok && noted.Session == owner.SessionID && noted.DecisionTurn == owner.DecisionTurn {
		return
	}
	value, err := json.Marshal(heldFailover{Session: owner.SessionID, DecisionTurn: owner.DecisionTurn, Held: held})
	if err != nil {
		return
	}
	routerHeldFailovers.put(key, string(value), held.Model, ttl, now)
}

// restoreHeldModel gives the session the model its last instruction was held
// on again when a fallback moved that instruction to another model and the
// request starts a new instruction.
func (r *OpenAIRouter) restoreHeldModel(ctx *RequestContext, facts classification.ConversationFacts) {
	scope := sessionMemoScope(ctx)
	if scope == "" || ctx.learningPreview != nil {
		return
	}
	key := sessionMemoKey{scope: scope, id: heldFailoverID}
	now := time.Now()
	noted, ok := readHeldFailover(key, r.sessionMemoTTL(), now)
	if !ok || noted.DecisionTurn == facts.TurnIndex+1 {
		return
	}
	routerHeldFailovers.drop(key)
	if snapshot, ok := sessiontelemetry.GetRouterSessionSnapshot(noted.Session, now); ok && snapshot.CurrentModel != noted.Held.Model {
		sessiontelemetry.RecordSessionServedModel(noted.Session, snapshot.CurrentModel, noted.Held.Model, &noted.Held)
	}
}
