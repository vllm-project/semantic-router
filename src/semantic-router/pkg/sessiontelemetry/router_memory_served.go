package sessiontelemetry

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"

// RecordSessionServedModel hands a session's ownership from the model a
// request was routed to over to the fallback candidate that answered it, so
// the next request is held on the model whose cache it can read. A session
// whose current model has since changed, by a newer dispatch, keeps it. It
// reports whether the session changed hands.
func RecordSessionServedModel(sessionID, routed, served string, candidate *config.ModelRef) bool {
	return recordSessionServedModel(sessionID, nil, routed, served, candidate)
}

// RecordSessionServedModelForDecision hands the session over as
// RecordSessionServedModel does, and only while its last decision is still
// the one made at decisionTurn: an answer that completes after a newer
// instruction's decision leaves that decision's model in place, even when it
// is the same model.
func RecordSessionServedModelForDecision(sessionID string, decisionTurn int, routed, served string, candidate *config.ModelRef) bool {
	return recordSessionServedModel(sessionID, &decisionTurn, routed, served, candidate)
}

func recordSessionServedModel(sessionID string, decisionTurn *int, routed, served string, candidate *config.ModelRef) bool {
	if sessionID == "" || routed == "" || served == "" || routed == served {
		return false
	}
	s := globalRouterSessionMemory
	s.mu.Lock()
	st := s.sessions[sessionID]
	if st == nil || st.currentModel != routed || (decisionTurn != nil && st.decisionTurn != *decisionTurn) {
		s.mu.Unlock()
		return false
	}
	st.currentModel = served
	st.currentCandidate = cloneSessionCandidate(candidate)
	if st.modelTurns[routed]--; st.modelTurns[routed] <= 0 {
		delete(st.modelTurns, routed)
	}
	st.modelTurns[served]++
	s.mu.Unlock()
	RecordLastModel(sessionID, served)
	persistRouterSessionState(sessionID)
	return true
}

// RecordSessionFailedModel takes back the turn that RecordSessionDecision counted
// for routed when it was dispatched: its backend answered with an error, and no
// fallback served it, so the session was not served on that model. Ownership is
// left alone. A shared store keeps the larger count of its replicas, so another
// Router may still count the turn.
func RecordSessionFailedModel(sessionID, routed string) {
	s := globalRouterSessionMemory
	s.mu.Lock()
	defer s.mu.Unlock()
	st := s.sessions[sessionID]
	if st == nil {
		return
	}
	if st.modelTurns[routed]--; st.modelTurns[routed] <= 0 {
		delete(st.modelTurns, routed)
	}
}
