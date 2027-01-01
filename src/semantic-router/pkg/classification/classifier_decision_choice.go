package classification

import (
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
)

// A request's route often hangs on few of the questions its recipe can ask,
// and the questions for one deployment go out in one call. So the Router first
// reads what the request says itself. A decision that matches on that alone
// leaves nothing to win for those behind it, whatever a model would say, and
// one it rules out has nothing left to ask. What the others read, and what is
// read once the decision is made, goes into the one call. A request that needs
// none of it, such as a title or a compaction its harness names, makes none.

// factsFirstBytes is how much text the keyword and language rules read before
// a model is asked. They read about a kilobyte in a millisecond, which every
// request that needs the call waits for, so a longer text is read beside it.
const factsFirstBytes = 16 << 10

// DecisionChoice is what a request's signals are for: the choice of one of its
// decisions, and what reads an answer once the choice is made. With it, a
// model is asked only what they can still depend on.
type DecisionChoice struct {
	// Candidates are the decisions the request can take, and NoReading is what
	// their recipe does with an instruction that no answer gave a reading.
	Candidates []config.Decision
	NoReading  *config.NoReadingPolicy
	// Instruction says that the request starts an instruction the session
	// policy scores, and SideCall that it is a call of the harness's own beside
	// its agent's work.
	Instruction, SideCall bool
}

// factsFirst splits dispatchers into the facts to read before a model is asked
// and the rest.
func (c *Classifier) factsFirst(dispatchers []signalDispatch, input SignalEvaluationInput) (first, rest []signalDispatch) {
	texts := append([]string{input.Text}, input.ToolResultTexts...)
	if c.keywordClassifier.HasHistoryRules() {
		texts = append(texts, input.PriorUserMessages...)
	}
	bytes := 0
	for _, text := range texts {
		bytes += len(text)
	}
	for _, dispatcher := range dispatchers {
		readsText := dispatcher.signalType == config.SignalTypeKeyword || dispatcher.signalType == config.SignalTypeLanguage
		if modelBackedSignalTypes[dispatcher.signalType] || (readsText && bytes > factsFirstBytes) {
			rest = append(rest, dispatcher)
		} else {
			first = append(first, dispatcher)
		}
	}
	return first, rest
}

// leaveOutSettled takes the questions that choice does not depend on out of
// used, once the first facts are in results and rest are still to be evaluated.
func (c *Classifier) leaveOutSettled(choice *DecisionChoice, results *SignalResults, used map[string]bool, rest []signalDispatch) {
	known := results.Matches()
	known.Pending = map[string]bool{config.SignalTypeProjection: true}
	for _, dispatcher := range rest {
		known.Pending[dispatcher.signalType] = true
	}
	contenders := decision.NewDecisionEngine(choice.Candidates, c.Config.Strategy).Contenders(known)
	needed := c.signalsNeeded(choice, contenders)

	results.Open = make([]config.Decision, 0, len(contenders))
	for _, contender := range contenders {
		results.Open = append(results.Open, *contender.Decision)
	}
	results.leftOut = make(map[string]bool)
	for signal := range used {
		if signalType, _, _ := strings.Cut(signal, ":"); modelBackedSignalTypes[signalType] && !needed[signal] {
			delete(used, signal)
			results.leftOut[signal] = true
		}
	}
	for _, rule := range c.Config.SystemOneRules {
		if signalRuleUsed(results.leftOut, config.SignalTypeSystemOne, rule.Name) {
			results.skipQuestion(systemOneAsked(rule), QuestionSettled)
		}
	}
}

// signalsNeeded are the signals, by "type:name", that tell which of contenders
// a request takes, and those that are read once it has taken one.
func (c *Classifier) signalsNeeded(choice *DecisionChoice, contenders []decision.Contender) map[string]bool {
	needed := make(map[string]bool)
	// A side call is not the agent's work: its answers are read only where they
	// route it.
	if choice.Instruction && !choice.SideCall {
		c.markSessionPolicyQuestions(needed)
	}
	policy := c.Config.RouterLearning.Protection.EffectiveSessionPolicy()
	matches := false
	for _, contender := range contenders {
		candidate := contender.Decision
		matches = matches || contender.Matches
		signals := make(map[string]bool)
		c.analyzeRuleCombination(candidate.Rules, signals)
		// A decision's domain is the category its algorithm can select by.
		if !contender.Matches || contender.Tied || isSignalTypeUsed(signals, config.SignalTypeDomain) {
			for signal := range signals {
				needed[signal] = true
			}
		}
		c.markPluginSignals(candidate.Plugins, needed)
		if choice.Instruction && (config.FreshGateOf(candidate) != nil ||
			config.SessionPolicyModeOf(candidate, policy) == config.SessionPolicyModeApply) {
			c.markSessionPolicyQuestions(needed)
		}
		if candidate.Rules.IsCatchAll() && choice.NoReading.Holds() {
			c.markReadings(choice.NoReading, needed)
		}
	}
	if !matches {
		c.markPluginSignals(c.Config.DefaultPlugins, needed)
	}
	c.expandTransitiveSignalDependencies(needed)
	return needed
}

// markPluginSignals marks the request's signals that the plugins of its
// decision read: the conditions of the response guard and, with memory as a
// source of context, whether the request asks for facts.
func (c *Classifier) markPluginSignals(plugins []config.DecisionPlugin, needed map[string]bool) {
	for _, condition := range c.Config.ResponseGuardRequestConditions(plugins) {
		c.analyzeRuleCombination(condition, needed)
	}
	if config.ContextPluginOf(plugins).Source(config.ContextSourceMemory) == nil {
		return
	}
	for _, rule := range c.Config.FactCheckRules {
		needed[strings.ToLower(signalConfidenceKey(config.SignalTypeFactCheck, rule.Name))] = true
	}
}

// markReadings marks the systemone rules whose answers make a reading under
// policy, which an instruction that matches only a catch-all is held without.
func (c *Classifier) markReadings(policy *config.NoReadingPolicy, needed map[string]bool) {
	for _, rule := range c.Config.SystemOneRules {
		if len(policy.Rules) == 0 || slices.Contains(policy.Rules, rule.Name) {
			needed[strings.ToLower(signalConfidenceKey(config.SignalTypeSystemOne, rule.Name))] = true
		}
	}
}

// missesInput reports whether a score reads a signal that was left out, which
// would make its value one of a request that nobody asked about.
func (r *SignalResults) missesInput(score config.ProjectionScore) bool {
	return slices.ContainsFunc(score.Inputs, func(input config.ProjectionScoreInput) bool {
		rule, _, _ := strings.Cut(input.Name, ":")
		return signalRuleUsed(r.leftOut, strings.TrimSpace(input.Type), rule)
	})
}

// leaveOutProjection leaves out a score that misses an input, with the outputs
// of its mappings, so that nothing is derived from them either.
func (r *SignalResults) leaveOutProjection(name string, mappings []config.ProjectionMapping) {
	r.leftOut[strings.ToLower(signalConfidenceKey(config.SignalTypeProjection, name))] = true
	for _, mapping := range mappings {
		for _, output := range mapping.Outputs {
			r.leftOut[strings.ToLower(signalConfidenceKey(config.SignalTypeProjection, output.Name))] = true
		}
	}
}

// asksAModel reports whether one of signals, by "type:name", is a model's
// answer.
func asksAModel(signals map[string]bool) bool {
	for signal := range signals {
		if signalType, _, _ := strings.Cut(signal, ":"); modelBackedSignalTypes[signalType] {
			return true
		}
	}
	return false
}
