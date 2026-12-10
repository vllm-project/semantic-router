package extproc

import (
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// toolTurnGuardPasses runs the recipe's tool-result guards on a tool turn
// that holds its decision and reports whether the turn keeps the hold: no
// guard matched, by its answer or by policy, and none failed. A turn that
// does not pass is evaluated in full, as any request is.
func (r *OpenAIRouter) toolTurnGuardPasses(
	originalModel string,
	signalInput signalEvaluationInput,
	nonUserMessages []string,
	ctx *RequestContext,
) (bool, error) {
	guards := r.classifierForRequest(ctx).ToolResultGuards()
	if len(guards) == 0 {
		return true, nil
	}
	signalInput.toolResultGuards = guards
	signals, err := r.evaluateSignalsForDecision(originalModel, signalInput, nonUserMessages, ctx, nil)
	if err != nil {
		return false, err
	}
	return toolResultGuardsClean(signals, guards), nil
}

// toolResultGuardsClean reports that no guard of guards matched or failed.
func toolResultGuardsClean(signals *classification.SignalResults, guards map[string]bool) bool {
	matched := map[string][]string{
		config.SignalTypeKeyword:   signals.MatchedKeywordRules,
		config.SignalTypeJailbreak: signals.ReportedMatches(config.SignalTypeJailbreak),
		config.SignalTypePII:       signals.ReportedMatches(config.SignalTypePII),
	}
	for signalType, rules := range matched {
		for _, rule := range rules {
			if guards[strings.ToLower(signalType+":"+rule)] {
				return false
			}
		}
	}
	for key := range signals.SignalErrors {
		if guards[strings.ToLower(key)] {
			return false
		}
	}
	return true
}
