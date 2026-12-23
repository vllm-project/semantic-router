package extproc

import (
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

func isToolPattern(source string) bool {
	return source == "tool_argument_sweep" || source == "tool_feedback_plateau" ||
		source == "tool_result_cycle" || source == "tool_revisit_run" || source == "tool_operation_cycle"
}

// A sliding prefix can reach the same count again without any new feedback.
// Carry only the consumed leaf, never the old hold or model. Consecutive
// requests must overlap at the exact same paired call, including its ID.
func (r *OpenAIRouter) continuingToolSweep(ctx *RequestContext) sessiontelemetry.ToolSweepReceipt {
	var empty sessiontelemetry.ToolSweepReceipt
	if !explicitToolSession(ctx) || ctx.SemanticRequest == nil || ctx.toolEvidence == nil || ctx.Routing.SelectedRecipe() == nil {
		return empty
	}
	var last sessiontelemetry.ToolSweepReceipt
	for _, rule := range ctx.Routing.SelectedRecipe().Profile.Signals.ConversationRules {
		if !isToolPattern(rule.Feature.Source.Type) {
			continue
		}
		if last.Pair == "" {
			snapshot, ok := routerSessionSnapshotForKey(ctx, r.toolTurnHoldKey(ctx))
			last = snapshot.ConsumedSweep
			if !ok || last.Pair == "" || ctx.toolEvidence().Progress().Incomplete {
				return empty
			}
		}
		if last.Signal != config.SignalTypeConversation+":"+rule.Name {
			continue
		}
		previous, current := ctx.toolEvidence().PatternLink(ctx.SemanticRequest.Messages, ctx.VSRConversationFacts.TurnIndex, rule.Feature.Source.Type)
		if current != "" && (last.Pair == previous || last.Pair == current) {
			last.Pair = current
			return last
		}
		break
	}
	return empty
}

// Only the winning positive trigger consumes a sweep, on dispatch commit.
func (ctx *RequestContext) noteToolSweep(result *decision.DecisionResult) {
	if !explicitToolSession(ctx) || ctx.SemanticRequest == nil || ctx.toolEvidence == nil || len(result.MatchedRules) == 0 || ctx.Routing.SelectedRecipe() == nil {
		return
	}
	for _, rule := range ctx.Routing.SelectedRecipe().Profile.Signals.ConversationRules {
		if !isToolPattern(rule.Feature.Source.Type) || classification.ConversationCountMatches(rule, 0) {
			continue
		}
		key := config.SignalTypeConversation + ":" + rule.Name
		if !slices.Contains(result.MatchedRules, key) {
			continue
		}
		_, current := ctx.toolEvidence().PatternLink(ctx.SemanticRequest.Messages, ctx.VSRConversationFacts.TurnIndex, rule.Feature.Source.Type)
		if current != "" {
			ctx.consumedSweep = sessiontelemetry.ToolSweepReceipt{
				Decision: config.RoutingDecisionKey(ctx.Routing.RecipeName(), result.Decision.Name),
				Signal:   key,
				Pair:     current,
			}
		}
		return
	}
}
