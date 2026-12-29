package classification

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"

// Why a request did not ask one of its profile's decision-model questions.
const (
	QuestionNotNeeded = "not_needed"
	QuestionToolTurn  = "tool_turn"
	QuestionNoInput   = "no_input"
	QuestionSettled   = "settled"
)

// skipQuestion records why the request did not ask a systemone rule. The
// caller holds the results' lock.
func (r *SignalResults) skipQuestion(asked askedRule, reason string) {
	if asked.signalType != config.SignalTypeSystemOne {
		return
	}
	if r.SkippedQuestions == nil {
		r.SkippedQuestions = make(map[string]string)
	}
	r.SkippedQuestions[asked.rule.Name] = reason
}

// SkippedQuestions are the profile's request-stage systemone rules a request
// did not ask, by rule, with why. A rule that neither a decision nor the
// session policy reads is not needed. A tool turn that held its decision
// asked none of the others but those in toolTurnSignals. Otherwise read, the
// request's SkippedQuestions, names the rules it had nothing to ask about or
// whose answer could not change its route.
func (c *Classifier) SkippedQuestions(read map[string]string, toolTurn bool, toolTurnSignals map[string]bool) map[string]string {
	var used map[string]bool
	var skipped map[string]string
	for _, rule := range c.Config.SystemOneRules {
		if rule.EffectiveStage() != config.SystemOneStageRequest {
			continue
		}
		if used == nil {
			used = c.getUsedSignals()
		}
		reason := read[rule.Name]
		switch {
		case !signalRuleUsed(used, config.SignalTypeSystemOne, rule.Name):
			reason = QuestionNotNeeded
		case toolTurn && !signalRuleUsed(toolTurnSignals, config.SignalTypeSystemOne, rule.Name):
			reason = QuestionToolTurn
		}
		if reason == "" {
			continue
		}
		if skipped == nil {
			skipped = make(map[string]string)
		}
		skipped[rule.Name] = reason
	}
	return skipped
}
