package extproc

import (
	"encoding/json"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
)

// Why the session policy scored no action for a turn whose first record has
// no trace of it: protection held the request on its instruction's
// decision, a subagent sent it, it is a side request (a title, a compaction
// or a probe), or it was recorded with no session policy at all.
const (
	routingMemoryUnscoredToolTurn    = "tool_turn"
	routingMemoryUnscoredSubagent    = "subagent"
	routingMemoryUnscoredSideRequest = "side_request"
	routingMemoryUnscoredPolicyOff   = "policy_off"
)

// routingMemoryClientProtocol is the wire format a session's client called
// with: the first record that names one; for records written before the
// Router named it, the first step of a tool trace that kept its steps, else
// Responses when a record continues an earlier response.
func routingMemoryClientProtocol(records []routerreplay.RoutingRecord) string {
	for _, record := range records {
		if record.ClientProtocol != "" {
			return record.ClientProtocol
		}
	}
	for _, record := range records {
		if trace := record.ToolTrace; trace != nil && len(trace.Steps) > 0 && trace.Steps[0].APIType != "" {
			return trace.Steps[0].APIType
		}
	}
	for _, record := range records {
		if record.PreviousResponseID != "" {
			return string(llmprotocol.OpenAIResponsesV1)
		}
	}
	return ""
}

// routingMemoryHeldRequests counts a turn's requests protection held on the
// decision of their instruction.
func routingMemoryHeldRequests(group []routerreplay.RoutingRecord) int {
	held := 0
	for _, record := range group {
		if record.SelectionMethod == selectionMethodHoldDecision {
			held++
		}
	}
	return held
}

// routingMemoryFailover is what failed over in a turn's records, nil when
// nothing did. A fallback answered a request when its chain succeeded on a
// model other than the routed one; a retry that answered on the routed model
// is no fallback.
func routingMemoryFailover(group []routerreplay.RoutingRecord) *routerreplay.RoutingMemoryTurnFailover {
	var failover routerreplay.RoutingMemoryTurnFailover
	for _, record := range group {
		if failover.Moved == nil {
			failover.Moved = routingMemoryFailoverMove(record)
		}
		for _, outcome := range record.Outcomes {
			if outcome.Source != routerreplay.OutcomeSourceFallback {
				continue
			}
			metadata := outcome.Metadata
			if metadata["retry_same_model"] == "true" {
				failover.RetriedSameModel = true
			}
			served := firstNonEmpty(metadata["fallback_model"], metadata["served_by_fallback"])
			if metadata["final_status"] == "succeeded" && served != "" && served != metadata["initial_model"] {
				failover.FallbackRequests++
				failover.ServedBy = served
			}
			if failover.Anchor == nil && metadata["anchor_model"] != "" {
				failover.Anchor = &routerreplay.RoutingMemoryStep{Model: metadata["anchor_model"], Effort: metadata["anchor_effort"]}
			}
		}
	}
	if failover == (routerreplay.RoutingMemoryTurnFailover{}) {
		return nil
	}
	return &failover
}

// routingMemoryFailoverMove is the selection the session failover moved in
// a record, nil when it moved none.
func routingMemoryFailoverMove(record routerreplay.RoutingRecord) *routerreplay.RoutingMemoryFailoverMove {
	var trace struct {
		Moved *routerreplay.RoutingMemoryFailoverMove `json:"moved"`
	}
	if !decodeRoutingMemoryDocument(record.SessionPolicy["failover"], &trace) {
		return nil
	}
	return trace.Moved
}

// routingMemoryUnscoredReason is why the session policy scored no action
// for a turn: the reason its trace recorded, the session's first
// instruction for a trace without one, or what led the turn when its first
// record has no trace. Empty on a scored turn and where the records don't
// say.
func routingMemoryUnscoredReason(first routerreplay.RoutingRecord, trace *sessionpolicy.Trace) string {
	switch {
	case trace != nil && len(trace.Actions) > 0:
		return ""
	case trace != nil && trace.UnscoredReason != "":
		return trace.UnscoredReason
	case trace != nil && trace.Instruction == 1:
		return sessionpolicy.UnscoredFirstInstruction
	case trace != nil:
		return ""
	case first.SelectionMethod == selectionMethodHoldDecision ||
		(first.RouteDiagnostics != nil && first.RouteDiagnostics.SessionAction == replaySessionActionHardLock):
		return routingMemoryUnscoredToolTurn
	case first.Agent != nil && first.Agent.ID != "":
		return routingMemoryUnscoredSubagent
	case first.RequestKind != "":
		return routingMemoryUnscoredSideRequest
	case first.SessionPolicy == nil:
		return routingMemoryUnscoredPolicyOff
	}
	return ""
}

// decodeRoutingMemoryDocument decodes a part of a record's session policy:
// raw JSON from the routing-memory scan, or the value another store kept.
func decodeRoutingMemoryDocument(value interface{}, into interface{}) bool {
	if value == nil {
		return false
	}
	encoded, isRaw := value.(json.RawMessage)
	if !isRaw {
		var err error
		if encoded, err = json.Marshal(value); err != nil {
			return false
		}
	}
	return json.Unmarshal(encoded, into) == nil
}
