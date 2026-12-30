package decision

import (
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// Contender is a decision that can still win a request while some of the
// request's signals are Pending.
type Contender struct {
	Decision *config.Decision
	// Matches says that the decision matches whatever the pending signals come
	// to.
	Matches bool
	// Tied says that two decisions of its tier that can win have one rank. How
	// confident a match is can order them, so every signal of the tier counts,
	// those of a decision that matches as well.
	Tied bool
}

// Contenders are the decisions that can still win: not one that is false
// already, nor one behind a decision that matches whatever the pending signals
// come to. Among them is the winner that evaluating every decision finds.
func (e *DecisionEngine) Contenders(signals *SignalMatches) []Contender {
	var possible []Contender
	for i := range e.decisions {
		decision := &e.decisions[i]
		state := RuleTrue
		if !decision.Rules.IsEmpty() {
			state = e.EvaluateRule(decision.Rules, signals, nil).State
		}
		if state != RuleFalse {
			possible = append(possible, Contender{Decision: decision, Matches: state == RuleTrue})
		}
	}
	beaten := func(contender Contender) bool {
		return slices.ContainsFunc(possible, func(other Contender) bool {
			return other.Matches && e.precedes(other.Decision, contender.Decision)
		})
	}
	// Confidences order a tie only if every match of the tier reports one
	// (comparableConfidencePools), so there the beaten ones count too.
	tied := make(map[int]bool)
	open := slices.DeleteFunc(slices.Clone(possible), beaten)
	for i, left := range open {
		for _, right := range open[:i] {
			if left.Decision.Tier == right.Decision.Tier &&
				!e.precedes(left.Decision, right.Decision) && !e.precedes(right.Decision, left.Decision) {
				tied[left.Decision.Tier] = true
			}
		}
	}
	for i := range possible {
		possible[i].Tied = tied[possible[i].Decision.Tier]
	}
	return slices.DeleteFunc(slices.Clone(possible), func(contender Contender) bool {
		return !contender.Tied && beaten(contender)
	})
}

// precedes reports whether left wins over right when both match, whatever
// their confidences: what decisionResultLess decides before it reads them.
func (e *DecisionEngine) precedes(left, right *config.Decision) bool {
	switch {
	case left.Tier != right.Tier:
		return left.Tier < right.Tier
	case isCatchAllRules(left.Rules) != isCatchAllRules(right.Rules):
		return isCatchAllRules(right.Rules)
	case e.strategy == config.RoutingStrategyConfidence:
		return false
	}
	return left.Priority > right.Priority
}
