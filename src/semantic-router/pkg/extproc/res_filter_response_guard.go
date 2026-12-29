package extproc

import (
	"slices"
	"strings"

	"go.opentelemetry.io/otel/attribute"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/decision"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
)

// responseConditions reads a guard's rule trees over one answer and reports
// the response-stage observations they made; the recipe's classifier provides
// it (classification.ResponseConditions).
type responseConditions interface {
	Evaluate(tree config.RuleNode) decision.RuleOutcome
	Observed() *classification.ResponseSignal
}

// responseGuardRun is what the selected decision's response_guard made of one
// answer: each rule's outcome in order, up to the first that blocks, and the
// observations the rules read.
type responseGuardRun struct {
	conditions responseConditions
	cfg        *config.RouterConfig
	rules      []responseGuardRuleRun
	// alternatives are the runs over the answer's other choices, which a Chat
	// client receives too, up to the first one the guard blocked.
	alternatives []*responseGuardRun
	// bodyNoteCodes are the warnings encoded in the response body available
	// to the cache. A cache hit cannot replay header-only warnings.
	bodyNoteCodes []string
	// live marks an answer the client received as it streamed, under a guard
	// that neither blocks nor writes notes: the guard read it once the stream
	// ended, after the response headers had left.
	live bool
	// escalated marks the answer of the model a rule had go on from another.
	escalated bool
}

// responseGuardRuleRun is one rule's outcome. Action is what the rule does
// with the answer: its own action when it matched, the guard's on_unknown when
// it could not be decided, and "" when it did not match.
type responseGuardRuleRun struct {
	// index is the rule's place among the guard's.
	index        int
	state        decision.RuleState
	action       string
	codes        []string
	details      bool
	matchedRules []string
}

// runResponseGuard reads the response_guard rules of the plugins the request
// runs over answer, in order, until one blocks, and returns nil when it runs
// no guard. It reads the answer's other choices, alternatives, the same way,
// until one is blocked. Without the recipe's classifier no rule can be read,
// so every rule is unknown.
func (r *OpenAIRouter) runResponseGuard(ctx *RequestContext, answer string, alternatives ...string) *responseGuardRun {
	if ctx == nil {
		return nil
	}
	guard := requestResponseGuard(ctx)
	if guard == nil {
		return nil
	}
	run := ctx.answerEscalation.standing()
	if run == nil {
		run = r.newResponseGuardRun(ctx, answer)
		run.escalated = ctx.answerEscalation != nil
	}
	run.readRules(guard)
	for _, alternative := range alternatives {
		if run.blocking() != nil {
			break
		}
		other := r.newResponseGuardRun(ctx, alternative)
		other.readRules(guard)
		run.alternatives = append(run.alternatives, other)
	}
	metrics.RecordPluginExecution(config.DecisionPluginResponseGuard, requestDecisionStateKey(ctx), run.outcome(), 0)
	if slices.ContainsFunc(run.choiceRules(), func(rule responseGuardRuleRun) bool { return rule.state == decision.RuleUnknown }) {
		metrics.RecordPluginError(config.DecisionPluginResponseGuard, "signal_unavailable")
	}
	traceResponseGuard(ctx, run.outcome())
	if observed := run.observed(); observed != nil {
		observeSignalDeployments(ctx.RequestSpan, observed.Deployments)
	}
	return run
}

// newResponseGuardRun starts reading a guard's rules over one answer.
func (r *OpenAIRouter) newResponseGuardRun(ctx *RequestContext, answer string) *responseGuardRun {
	run := &responseGuardRun{}
	classifier := r.classifierForRequest(ctx)
	if classifier != nil {
		run.conditions = classifier.NewResponseConditions(selectionRequestContext(ctx), ctx.RoutedSignals, ctx.responseInput(answer))
	}
	if run.cfg = classifierConfig(classifier); run.cfg == nil {
		run.cfg = &config.RouterConfig{}
	}
	return run
}

// readRules reads guard's rules in order, until one blocks. Its escalate rules
// read an answer before the others, or not at all (escalateAnswer).
func (run *responseGuardRun) readRules(guard *config.ResponseGuardPluginConfig) {
	for index, rule := range guard.Rules {
		if run.blocking() != nil {
			break
		}
		if rule.Action != config.ResponseGuardEscalate {
			run.readRule(guard, index)
		}
	}
	slices.SortFunc(run.rules, func(a, b responseGuardRuleRun) int { return a.index - b.index })
}

// readRule reads one of guard's rules and returns the action it applies.
func (run *responseGuardRun) readRule(guard *config.ResponseGuardPluginConfig, index int) string {
	rule := guard.Rules[index]
	ruleRun := responseGuardRuleRun{index: index, state: decision.RuleUnknown, details: rule.Details}
	if run.conditions != nil {
		outcome := run.conditions.Evaluate(rule.When)
		ruleRun.state, ruleRun.matchedRules = outcome.State, outcome.MatchedRules
	}
	switch ruleRun.state {
	case decision.RuleTrue:
		ruleRun.action = rule.Action
	case decision.RuleUnknown:
		ruleRun.action = guard.EffectiveOnUnknown()
	}
	ruleRun.codes = responseGuardCodes(run.cfg, rule.When, ruleRun.state, func(node config.RuleNode) bool {
		return run.conditions.Evaluate(node).State == decision.RuleTrue
	})
	run.rules = append(run.rules, ruleRun)
	return ruleRun.action
}

// responseInput is what response-stage rules read about the request and its
// answer: the grounding context is the retrieved documents and memories, in
// whichever injection mode, and the tool results of the request as it was sent.
func (ctx *RequestContext) responseInput(answer string) classification.ResponseInput {
	input := ctx.ResponseStage
	input.Answer = answer
	input.ContextIncomplete = false
	var grounding []string
	for _, retrieved := range []string{ctx.RAGRetrievedContext, ctx.MemoryContext} {
		if retrieved != "" {
			grounding = append(grounding, retrieved)
		}
	}
	request := ctx.responseGroundingRequest
	if request == nil {
		request = ctx.SemanticRequest
	}
	if request != nil {
		for _, message := range request.Messages {
			for _, content := range message.Content {
				if content.Kind != llmprotocol.ContentToolResult {
					continue
				}
				if content.ToolResult == nil {
					input.ContextIncomplete = true
					continue
				}
				_, rag := ctx.RAGToolCallIDs[content.ToolResult.CallID]
				_, memory := ctx.MemoryToolCallIDs[content.ToolResult.CallID]
				if rag || memory {
					continue
				}
				text, incomplete := semanticTextWithCoverage(content.ToolResult.Content)
				if text != "" {
					grounding = append(grounding, text)
				}
				input.ContextIncomplete = input.ContextIncomplete || incomplete
			}
		}
	}
	input.Context = strings.Join(grounding, "\n\n")
	return input
}

// responseGuardCodes are the codes an annotating rule adds to
// x-vsr-warnings, one per response-stage signal type of the conditions that
// made it true, or of every condition it reads when it is unknown:
// hallucination (unverified_factual when the answer could not be checked),
// response_jailbreak, and response_guard for any other rule. holds reads a
// condition of a true rule over the signals the rule already read.
func responseGuardCodes(cfg *config.RouterConfig, when config.RuleNode, state decision.RuleState, holds func(config.RuleNode) bool) []string {
	var codes []string
	var walk func(node *config.RuleNode)
	walk = func(node *config.RuleNode) {
		if !node.IsLeaf() {
			for i := range node.Conditions {
				if state != decision.RuleTrue || holds(node.Conditions[i]) {
					walk(&node.Conditions[i])
				}
			}
			return
		}
		signalType := strings.ToLower(strings.TrimSpace(node.Type))
		if cfg.SignalStageOf(signalType, node.Name) != config.SignalStageResponse {
			return
		}
		code := headers.WarningGuard
		switch {
		case signalType == config.SignalTypeHallucination && state == decision.RuleUnknown:
			code = headers.WarningUnverifiedFactual
		case signalType == config.SignalTypeHallucination:
			code = headers.WarningHallucination
		case signalType == config.SignalTypeJailbreak:
			code = headers.WarningJailbreak
		}
		if !slices.Contains(codes, code) {
			codes = append(codes, code)
		}
	}
	walk(&when)
	if len(codes) == 0 {
		codes = []string{headers.WarningGuard}
	}
	return codes
}

// classifierConfig returns the router config a classifier was built from, or
// nil when there is no classifier.
func classifierConfig(classifier *classification.Classifier) *config.RouterConfig {
	if classifier == nil {
		return nil
	}
	return classifier.Config
}

func signalKey(signalType, name string) string {
	return signalType + ":" + name
}

// ruleOutcomeName names a rule's state in replay records and previews.
func ruleOutcomeName(state decision.RuleState) string {
	switch state {
	case decision.RuleTrue:
		return "matched"
	case decision.RuleUnknown:
		return "unknown"
	}
	return "not_matched"
}

// choiceRules are the rule outcomes over every choice the guard read: the
// answer's, then each alternative's.
func (run *responseGuardRun) choiceRules() []responseGuardRuleRun {
	if len(run.alternatives) == 0 {
		return run.rules
	}
	rules := slices.Clone(run.rules)
	for _, alternative := range run.alternatives {
		rules = append(rules, alternative.rules...)
	}
	return rules
}

// blocking is the rule that blocks the answer, or nil.
func (run *responseGuardRun) blocking() *responseGuardRuleRun {
	if run == nil {
		return nil
	}
	rules := run.choiceRules()
	for i := range rules {
		if rules[i].action == config.ResponseGuardBlock {
			return &rules[i]
		}
	}
	return nil
}

// warnings are the codes the annotating rules add, in rule order.
func (run *responseGuardRun) warnings() []string {
	var codes []string
	if run == nil {
		return nil
	}
	for _, rule := range run.choiceRules() {
		if rule.action != config.ResponseGuardAnnotate {
			continue
		}
		for _, code := range rule.codes {
			if !slices.Contains(codes, code) {
				codes = append(codes, code)
			}
		}
	}
	return codes
}

// notedCodes lists the warnings for which the rules request a body note.
func (run *responseGuardRun) notedCodes() []string {
	var codes []string
	if run == nil {
		return nil
	}
	for _, rule := range run.choiceRules() {
		if rule.action != config.ResponseGuardAnnotate || !rule.details {
			continue
		}
		for _, code := range rule.codes {
			if !slices.Contains(codes, code) {
				codes = append(codes, code)
			}
		}
	}
	return codes
}

// cacheSkipReason is why the response cache must not keep the answer: the
// guard blocked it, or flagged it with a warning that rides only on the
// response headers, which a cache hit does not reproduce, or it stands only
// because the call for a better one gave nothing. It is "" for an answer the
// guard passed or whose every warning is a note in it.
func (run *responseGuardRun) cacheSkipReason() string {
	if run == nil {
		return ""
	}
	if run.blocking() != nil {
		return "response_guard_blocked"
	}
	if slices.ContainsFunc(run.warnings(), func(code string) bool { return !slices.Contains(run.bodyNoteCodes, code) }) {
		return "response_guard_annotated"
	}
	if slices.ContainsFunc(run.rules, func(rule responseGuardRuleRun) bool { return rule.action == config.ResponseGuardEscalate }) {
		return "response_guard_in_doubt"
	}
	return ""
}

func (run *responseGuardRun) outcome() string {
	switch {
	case run.blocking() != nil:
		return "blocked"
	case run != nil && run.escalated:
		return "escalated"
	case len(run.warnings()) > 0:
		return "annotated"
	}
	return "passed"
}

// observed is what the response-stage rules the guard read made of the
// answer, or nil when the guard read none.
func (run *responseGuardRun) observed() *classification.ResponseSignal {
	if run == nil || run.conditions == nil {
		return nil
	}
	return run.conditions.Observed()
}

// jailbreakFinding reports how the guard's rules read the answer's
// response-stage jailbreak signal: matched, or unverified when it could not
// be read and a rule acted on that.
func (run *responseGuardRun) jailbreakFinding() (matched, unverified bool) {
	observed := run.observed()
	if observed == nil {
		return false, false
	}
	if len(observed.Reported[config.SignalTypeJailbreak]) > 0 {
		return true, false
	}
	if !hasSignalError(observed, config.SignalTypeJailbreak) {
		return false, false
	}
	for _, rule := range run.rules {
		if rule.state == decision.RuleUnknown && rule.action != config.ResponseGuardNone && slices.Contains(rule.codes, headers.WarningJailbreak) {
			return false, true
		}
	}
	return false, false
}

// responseGuardBlockMessage is all a client sees of a blocked answer. It names
// what was found and never that a check failed: telling a caller the guard is
// down hands an attacker a probe for when it is.
func responseGuardBlockMessage(rule *responseGuardRuleRun) string {
	switch {
	case slices.Contains(rule.codes, headers.WarningJailbreak):
		return "Response blocked: jailbreak content detected in LLM output"
	case slices.Contains(rule.codes, headers.WarningHallucination), slices.Contains(rule.codes, headers.WarningUnverifiedFactual):
		return "Response blocked: the answer is not supported by its grounding context"
	}
	return "Response blocked by the response guard"
}

// responseGuardNote is the note an annotating rule with details writes at the
// head of the answer.
func (run *responseGuardRun) responseGuardNote(code string) string {
	switch code {
	case headers.WarningHallucination:
		return hallucinationWarningText(run.observed())
	case headers.WarningUnverifiedFactual:
		return "[Unverified Response] This response contains factual claims that could not be verified due to missing context."
	case headers.WarningJailbreak:
		return "[Safety Warning] This response may contain content that tries to get around safety rules."
	}
	return "[Response Warning] A response check flagged this response."
}

// prependNotes reports whether any choice changed and which warnings were
// written to the primary answer that the guard inspected.
func (run *responseGuardRun) prependNotes(response *llmprotocol.Response) (changed bool, primaryCodes []string) {
	codes := run.notedCodes()
	if len(codes) == 0 || response == nil {
		return false, nil
	}
	prefix := run.notePrefix()
	changed = prependSemanticOutputText(response.Output, prefix)
	if changed {
		primaryCodes = codes
	}
	for _, alternative := range response.Alternatives {
		changed = prependSemanticOutputText(alternative, prefix) || changed
	}
	if changed {
		response.Generation++
	}
	return changed, primaryCodes
}

// notePrefix is the text the notes add at the head of each choice, or "".
func (run *responseGuardRun) notePrefix() string {
	codes := run.notedCodes()
	notes := make([]string, len(codes))
	for i, code := range codes {
		notes[i] = run.responseGuardNote(code)
	}
	return strings.Join(notes, "\n\n")
}

// traceResponseGuard records on the request span what became of the answer
// and whether the Router held a streamed answer for the guard.
func traceResponseGuard(ctx *RequestContext, outcome string) {
	tracing.SetSpanAttributes(ctx.RequestSpan,
		attribute.String(tracing.AttrResponseGuardOutcome, outcome),
		attribute.Bool(tracing.AttrResponseGuardBuffered, ctx.guardHoldsStream()))
}

// logResponseGuard says what the guard did with an answer it blocked or
// annotated; recordEscalation says which answer another model replaced.
func logResponseGuard(ctx *RequestContext, run *responseGuardRun) {
	if run.blocking() == nil && len(run.warnings()) == 0 {
		return
	}
	logging.ComponentEvent("extproc", "response_guard_applied", map[string]interface{}{
		"request_id": ctx.RequestID,
		"decision":   ctx.VSRSelectedDecisionName,
		"outcome":    run.outcome(),
		"warnings":   run.warnings(),
	})
}
