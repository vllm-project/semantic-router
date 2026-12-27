package extproc

import (
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

const (
	routerLearningMethodAdaptation routerLearningMethod = "adaptation"
	routerLearningMethodProtection routerLearningMethod = "protection"

	routerLearningActionBypass            routerLearningAction = "bypass"
	routerLearningActionEstablishBaseline routerLearningAction = "establish_baseline"
	routerLearningActionAllowSampling     routerLearningAction = "allow_sampling"
	routerLearningActionSuppressSampling  routerLearningAction = "suppress_sampling"
	routerLearningActionKeepBase          routerLearningAction = "keep_base"
	routerLearningActionProposeSwitch     routerLearningAction = "propose_switch"
	routerLearningActionObserve           routerLearningAction = "observe"
	routerLearningActionHoldCurrent       routerLearningAction = "hold_current"
	routerLearningActionAllowSwitch       routerLearningAction = "allow_switch"
	routerLearningActionRescueSwitch      routerLearningAction = "rescue_switch"
	routerLearningActionReleaseSwitch     routerLearningAction = "release_switch"
	routerLearningActionHoldDecision      routerLearningAction = "hold_decision"
	routerLearningActionMoveUp            routerLearningAction = "move_up"
	routerLearningActionMoveDown          routerLearningAction = "move_down"
)

type routerLearningMethod string

type routerLearningAction string

type routerLearningInput struct {
	selCtx           *selection.SelectionContext
	baseResult       *selection.SelectionResult
	selectedModelRef *config.ModelRef
	ctx              *RequestContext
}

type routerLearningDecision struct {
	selectionContext *selection.SelectionContext
	selectionResult  *selection.SelectionResult
	selectedModelRef *config.ModelRef
	changesModel     bool
	policy           routerLearningPolicy
}

type routerLearningIdentity struct {
	sessionID      string
	conversationID string
	// conversationDerived marks a conversationID the Router took from the
	// request's conversation start, or a Responses chain's root, because the
	// client named none; conversationSource says which.
	conversationDerived bool
	conversationSource  SessionProvenance
	// sessionSynthesized marks a sessionID protection.identity.synthesize
	// took from the conversation of a request that named no session.
	sessionSynthesized bool
	memoryKey          string
	scope              string
	sessionHeader      string
	conversationHeader string
	agentID            string
	agentHeader        string
	// sideClass is the request class of a side request, held apart from
	// the agent it belongs to, and agentKey is that agent's memory key.
	sideClass string
	agentKey  string
}

// declaredConversationID is the conversation id the client sent, if any. A
// derived id keys protection but is not the client's identity, so it is
// never reported or stored as one.
func (identity routerLearningIdentity) declaredConversationID() string {
	if identity.conversationDerived {
		return ""
	}
	return identity.conversationID
}

func firstNonNilSelectionContext(values ...*selection.SelectionContext) *selection.SelectionContext {
	for _, value := range values {
		if value != nil {
			return value
		}
	}
	return nil
}

func firstNonNilSelectionResult(values ...*selection.SelectionResult) *selection.SelectionResult {
	for _, value := range values {
		if value != nil {
			return value
		}
	}
	return nil
}

func firstNonNilModelRef(values ...*config.ModelRef) *config.ModelRef {
	for _, value := range values {
		if value != nil {
			return value
		}
	}
	return nil
}

func learningChangesModel(baseResult *selection.SelectionResult, result *selection.SelectionResult) bool {
	if baseResult == nil || result == nil {
		return false
	}
	if baseResult.SelectedCandidate != nil && result.SelectedCandidate != nil {
		return selection.CandidateIdentity(*baseResult.SelectedCandidate) != selection.CandidateIdentity(*result.SelectedCandidate)
	}
	return strings.TrimSpace(baseResult.SelectedModel) != "" &&
		strings.TrimSpace(result.SelectedModel) != "" &&
		baseResult.SelectedModel != result.SelectedModel
}

func selectedModelName(result *selection.SelectionResult) string {
	if result == nil {
		return ""
	}
	return strings.TrimSpace(result.SelectedModel)
}
