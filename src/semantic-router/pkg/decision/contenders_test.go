package decision

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// Two decisions of one rank are ordered by confidence only if every match of
// their tier reports one. So a decision that is beaten counts as long as two
// that can win tie: without low, whose match reports none, the tie between
// attack and urgent would go to the more confident one instead of to the first
// name.
func TestATieKeepsTheBeatenDecisionsOfItsTier(t *testing.T) {
	keyword := func(name string) config.RuleNode { return config.RuleNode{Type: "keyword", Name: name} }
	attack, urgent := config.RuleNode{Type: "jailbreak", Name: "attack"}, config.RuleNode{Type: "systemone", Name: "urgent"}
	and := func(leaf config.RuleNode) config.RuleNode {
		return config.RuleNode{Operator: "AND", Conditions: []config.RuleNode{leaf}}
	}
	decisions := []config.Decision{
		{Name: "attack", Priority: 30, Rules: and(attack)},
		{Name: "urgent", Priority: 30, Rules: and(urgent)},
		{Name: "word", Priority: 20, Rules: config.RuleNode{Operator: "OR", Conditions: []config.RuleNode{keyword("word"), attack}}},
		{Name: "low", Priority: 10, Rules: and(keyword("word"))},
		{Name: "rest", Priority: 5, Rules: config.RuleNode{Operator: "AND"}},
	}
	names := func(contenders []Contender) (open []string, left []config.Decision) {
		for _, contender := range contenders {
			open, left = append(open, contender.Decision.Name), append(left, *contender.Decision)
		}
		return open, left
	}
	winner := func(decisions []config.Decision) string {
		result, err := NewDecisionEngine(decisions, "").EvaluateDecisionsWithSignals(&SignalMatches{
			KeywordRules: []string{"word"}, JailbreakRules: []string{"attack"}, SystemOneRules: []string{"urgent"},
			SignalConfidences: map[string]float64{"jailbreak:attack": 0.7, "systemone:urgent": 0.9},
		})
		require.NoError(t, err)
		return result.Decision.Name
	}
	pending := &SignalMatches{KeywordRules: []string{"word"}, Pending: map[string]bool{"jailbreak": true, "systemone": true}}

	open, left := names(NewDecisionEngine(decisions, "").Contenders(pending))
	require.Equal(t, []string{"attack", "urgent", "word", "low", "rest"}, open)
	require.Equal(t, "attack", winner(decisions))
	require.Equal(t, "attack", winner(left))
	require.Equal(t, "urgent", winner(left[:3]))

	decisions[1].Priority = 25
	open, left = names(NewDecisionEngine(decisions, "").Contenders(pending))
	require.Equal(t, []string{"attack", "urgent", "word"}, open)
	require.Equal(t, winner(decisions), winner(left))
}
