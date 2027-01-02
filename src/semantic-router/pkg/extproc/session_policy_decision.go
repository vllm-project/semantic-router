package extproc

import (
	"encoding/json"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/forecast"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
)

// staticPrefixTokens is the prompt prefix every request of a harness shares,
// its system prompt and tool definitions, which a model that served the
// harness recently holds warm for any of its sessions.
var staticPrefixTokens = map[string]int{"claude_code": 21800, "openclaw": 10000}

// openAICacheTTL is how long a model reached over an OpenAI API is taken to
// keep a prompt it last read. OpenAI keeps one for 5 to 10 idle minutes and up
// to an hour; in recorded sessions, 24 of 26 requests that came 5 to 30
// minutes after the last still read their prompt. A self-hosted engine keeps
// one until it needs the memory.
const openAICacheTTL = 30 * time.Minute

// sessionPriors caches each priors file by its path and calibration.
var sessionPriors sync.Map

func loadSessionPriors(policy config.SessionPolicy) sessionpolicy.Priors {
	if policy.Priors != nil {
		return sessionpolicy.Priors{CalibrationID: policy.CalibrationID, Success: policy.Priors}
	}
	if policy.PriorsFile == "" {
		return sessionpolicy.DefaultPriors()
	}
	key := policy.PriorsFile + "\x00" + policy.CalibrationID
	if cached, ok := sessionPriors.Load(key); ok {
		return cached.(sessionpolicy.Priors)
	}
	priors, err := sessionpolicy.LoadPriors(policy.PriorsFile, policy.CalibrationID)
	if err != nil {
		logging.Warnf("session policy: priors not read, scoring with placeholder rates: %v", err)
		priors = sessionpolicy.DefaultPriors()
	}
	sessionPriors.Store(key, priors)
	return priors
}

// decideSessionPolicy scores the instruction's actions in observe mode: what the
// session policy would do from the step the session holds, on the matched
// decision's ladder. It reads the memory before the instruction is recorded
// and changes no routing. A session that holds no step yet, or a decision
// without a ladder the step is on, has nothing to score.
func (r *OpenAIRouter) decideSessionPolicy(ctx *RequestContext, request *routingMemoryRequest, decision *config.Decision, selected string,
	signals *classification.SignalResults, facts classification.ConversationFacts, answers sessionAnswers,
) *sessionpolicy.Trace {
	defer ctx.timeStage(stageSessionPolicy, time.Now(), "")
	if decision == nil || len(decision.ModelRefs) == 0 {
		request.unscored = sessionpolicy.UnscoredNoDecision
		return nil
	}
	held, ok := r.protectionHeldCandidate(ctx)
	if !ok && request.memory.Current.Model != "" {
		held, ok = config.ModelRef{Model: request.memory.Current.Model}, true
		held.ReasoningEffort = request.memory.Current.Effort
	}
	if !ok {
		request.unscored = sessionpolicy.UnscoredNoHeldStep
		if request.memory.Instructions == 0 {
			request.unscored = sessionpolicy.UnscoredFirstInstruction
		}
		return nil
	}
	// While the anchor's vendor cools down, the session sits on the model a
	// fallback served it with, and the policy scores from the anchor's step.
	if note := ctx.anchorCoolingDown; note != nil && note.Served == held.Model {
		held = note.Held
	}
	refs := decision.ModelRefs
	place, onLadder := r.placeOnLadder(refs, held)
	if onLadder && place.listed != nil {
		held = *place.listed
	}
	setsEffort := !r.passesReasoningThrough(ctx) && !r.keepsClientEffort(ctx)
	situation := sessionpolicy.Situation{
		At: time.Now(), Held: r.policyStep(held), TopRung: topRung(refs),
		Continuity: answers.continuity, Feedback: answers.feedback, Fallback: answers.fallback, FallbackCause: answers.fallbackCause,
		Complexity:      systemOneChoice(ctx, signals, request.policy.Complexity).Label,
		Pace:            answers.pace,
		TaskType:        answers.taskType,
		AnotherApproach: matchedKeywordRule(signals, request.policy.AnotherApproach),
		Interrupted:     facts.InterruptedTurn, Repeated: facts.InstructionRepeats > 0 || answers.reasked,
		StaticPrefix:   staticPrefixTokens[request.harness],
		EffortInPrompt: setsEffort && r.Config.GetModelAPIFormat(held.Model) == config.APIFormatMessages,
	}
	if situation.Complexity == "" {
		situation.Complexity = "medium"
	}
	// Each step is scored once, under the first action that reaches it.
	add := func(action string, ref config.ModelRef) {
		for _, candidate := range situation.Candidates {
			if candidate.Action == action || (candidate.Step.Model == ref.Model && candidate.Step.Effort == ref.ReasoningEffort) {
				return
			}
		}
		situation.Candidates = append(situation.Candidates, sessionpolicy.Candidate{Action: action, Step: r.policyStep(ref)})
	}
	add(sessionpolicy.ActionKeep, held)
	if otherwise, ok := freshGateOtherwise(decision, held); ok {
		add(sessionpolicy.ActionModelUp, otherwise)
	}
	if onLadder {
		if up := r.ladderMove(refs, held, place, config.RetentionMoveUp, setsEffort); up.direction > 0 {
			if up.ladder == headers.LadderMoveEffortUp {
				add(sessionpolicy.ActionEffortUp, up.to)
				if others := nearestOtherRung(refs, place.high, 1, held); len(others) > 0 {
					add(sessionpolicy.ActionModelUp, others[0])
				}
			} else {
				add(sessionpolicy.ActionModelUp, up.to)
			}
		}
		if down := r.ladderMove(refs, held, place, config.RetentionMoveDown, setsEffort); down.direction < 0 {
			add(sessionpolicy.ActionDown, down.to)
		}
		if next := r.ladderMove(refs, held, place, config.RetentionMoveNextModel, setsEffort); next.direction != 0 && !sameLadderModel(next.to, held) {
			add(sessionpolicy.ActionNextModel, next.to)
		}
	}
	// The decision's own choice is an alternative only when it is another
	// step than the held one.
	fresh := config.ModelRef{Model: selected}
	if ctx.VSRSelectedCandidate != nil {
		fresh = *ctx.VSRSelectedCandidate
	}
	if fresh.Model != "" && (fresh.Model != held.Model || fresh.ReasoningEffort != held.ReasoningEffort) {
		add(sessionpolicy.ActionFresh, fresh)
	}
	if returning, index := sessionpolicy.ReturnAnswer(situation.Continuity); returning > 0.5 {
		if step, ok := request.memory.ReturnStep(index); ok {
			ref := config.ModelRef{Model: step.Model}
			ref.ReasoningEffort = step.Effort
			if place, ok := r.placeOnLadder(refs, ref); ok && place.listed != nil {
				ref = *place.listed
			}
			add(sessionpolicy.ActionReturn, ref)
		}
	}
	params := sessionpolicy.DefaultParams()
	params.ValueUSD, params.MarginUSD = request.policy.ValueUSD, request.policy.MarginUSD
	if override := decision.SessionPolicy; override != nil && override.ValueUSD != nil {
		params.ValueUSD = *override.ValueUSD
	}
	r.refreshForecast(ctx, selected)
	if ctx.Forecast != nil {
		if steps, ok := ctx.Forecast.Value(forecast.QuantityRemainingSteps); ok && steps > 0 {
			params.RequestsPerInstr = steps
		}
		if output, ok := ctx.Forecast.Value(forecast.QuantityNextOutputTokens); ok && output > 0 {
			params.OutputPerRequest = output
		}
	}
	trace := request.memory.Decide(situation, params, loadSessionPriors(request.policy))
	return &trace
}

// providerCacheTTL is how long the provider of a model keeps a prompt it last
// read.
func (r *OpenAIRouter) providerCacheTTL(model string) time.Duration {
	if r.Config.GetModelAPIFormat(model) != config.APIFormatMessages {
		return openAICacheTTL
	}
	if r.Config.ModelConfig[model].PromptCache.EffectiveTTL() == "1h" {
		return time.Hour
	}
	return 5 * time.Minute
}

// policyStep is a ladder step with the model's vendor, prices and cache
// lifetime.
func (r *OpenAIRouter) policyStep(ref config.ModelRef) sessionpolicy.Step {
	pricing := r.sessionTurnPricing(ref.Model)
	// Without a cache write price, a cache write costs the prompt price.
	write := pricing.PromptPer1M
	if pricing.CacheWritePer1M != nil {
		write = *pricing.CacheWritePer1M
	}
	return sessionpolicy.Step{
		Model: ref.Model, Effort: ref.ReasoningEffort, Rung: ref.Rung, Vendor: r.Config.GetModelAPIFormat(ref.Model),
		CacheTTL: r.providerCacheTTL(ref.Model),
		Prices: sessionpolicy.Prices{
			Input: pricing.PromptPer1M / 1e6, CacheRead: pricing.EffectiveCachedInputPer1M() / 1e6,
			CacheWrite: write / 1e6, Output: pricing.CompletionPer1M / 1e6,
		},
	}
}

func topRung(refs []config.ModelRef) int {
	top := 0
	for _, ref := range refs {
		top = max(top, ref.Rung)
	}
	return top
}

// sessionAnswers are an instruction's continuity and feedback answers over
// their options, and its pace: the decision model's, or the session cues'
// that stand in for one it left out. taskType is the decision model's answer
// over the kinds of work, which no cue stands in for. reasked is whether the
// instruction is a bare re-ask, which counts as a repeat whatever the
// decision model answered.
type sessionAnswers struct {
	continuity, feedback, taskType map[string]float64
	pace                           string
	fallback, reasked              bool
	// fallbackCause is why the answers fell back, empty when they did not.
	fallbackCause string
}

func sessionAnswersOf(ctx *RequestContext, policy config.SessionPolicy, signals *classification.SignalResults) sessionAnswers {
	var answers sessionAnswers
	continuity := systemOneDistribution(ctx, signals, policy.Continuity)
	feedback := systemOneDistribution(ctx, signals, policy.Feedback)
	pace := systemOneChoice(ctx, signals, policy.Pace).Label
	answers.taskType = systemOneDistribution(ctx, signals, policy.TaskType)
	// A question the recipe does not ask has no answer to leave out, nor has one
	// that this request did not depend on.
	asked := func(rule string) bool {
		return rule != "" && len(systemOneChoiceKeys(ctx, rule)) > 0 && (signals == nil || signals.SkippedQuestions[rule] != classification.QuestionSettled)
	}
	var missing []string
	for _, question := range []struct {
		rule     string
		answered bool
	}{{policy.Continuity, len(continuity) > 0}, {policy.Feedback, len(feedback) > 0}, {policy.Pace, pace != ""}} {
		if asked(question.rule) && !question.answered {
			missing = append(missing, question.rule)
		}
	}
	answers.fallback = len(missing) > 0
	switch {
	case slices.ContainsFunc(missing, func(rule string) bool { return systemOneCallFailed(signals, rule) }):
		answers.fallbackCause = sessionpolicy.FallbackUnavailable
	case len(missing) > 0:
		answers.fallbackCause = sessionpolicy.FallbackUnanswered
	}
	cues := sessionpolicy.Cues{
		Satisfied: matchedKeywordRule(signals, policy.SatisfiedCue), Side: matchedKeywordRule(signals, policy.SideCue),
		Back: matchedKeywordRule(signals, policy.BackCue), Wrong: matchedKeywordRule(signals, policy.WrongCue),
		Reask: matchedKeywordRule(signals, policy.ReaskCue), Faster: matchedKeywordRule(signals, policy.FasterCue),
		Deeper: matchedKeywordRule(signals, policy.DeeperCue),
	}
	answers.reasked = cues.Reask
	answers.continuity, answers.feedback = sessionpolicy.WithCues(continuity, feedback, cues)
	answers.pace = sessionpolicy.PaceWithCues(pace, cues)
	// A cue that stands in for an answer is a fallback even where the recipe
	// asks no question, as on a recipe a gateway routes to while the decision
	// model is down.
	stoodIn := (len(continuity) == 0 && len(answers.continuity) > 0) || (len(feedback) == 0 && len(answers.feedback) > 0) ||
		(pace == "" && answers.pace != "")
	if stoodIn && !answers.fallback {
		answers.fallback, answers.fallbackCause = true, sessionpolicy.FallbackCue
	}
	return answers
}

// systemOneCallFailures are the reasons, as modelservice.ErrorReason names
// them, for which a decision call failed as a whole. A missing answer, or an
// error the deployment answers a question with, leaves the question
// unanswered instead.
var systemOneCallFailures = []string{"timeout", "unavailable", "overloaded", "breaker_open", "rejected", "failed"}

// systemOneCallFailed reports whether the decision model's call for a
// systemone rule failed: it timed out, was refused or met an open breaker.
func systemOneCallFailed(signals *classification.SignalResults, rule string) bool {
	if signals == nil || rule == "" {
		return false
	}
	reason, failed := signals.SignalErrors[config.SignalTypeSystemOne+":"+rule]
	return failed && slices.Contains(systemOneCallFailures, strings.TrimPrefix(reason, "systemone_"))
}

func matchedKeywordRule(signals *classification.SignalResults, rule string) bool {
	return rule != "" && signals != nil && slices.Contains(signals.MatchedKeywordRules, rule)
}

// systemOneDistribution is a choice rule's answer over its options, empty
// when the request did not ask it or the model gave no answer.
func systemOneDistribution(ctx *RequestContext, signals *classification.SignalResults, rule string) map[string]float64 {
	distribution := map[string]float64{}
	if rule == "" || signals == nil {
		return distribution
	}
	for _, option := range systemOneChoiceKeys(ctx, rule) {
		if probability, ok := signals.SignalValues[config.SignalTypeSystemOne+":"+rule+":"+option]; ok {
			distribution[option] = probability
		}
	}
	return distribution
}

// sessionPolicyTraceForReplay is the session policy's decision as Replay
// records it, labels and numbers only.
func sessionPolicyTraceForReplay(ctx *RequestContext) map[string]interface{} {
	if ctx == nil || ctx.routingMemory == nil || ctx.routingMemory.trace == nil {
		return nil
	}
	encoded, err := json.Marshal(ctx.routingMemory.trace)
	if err != nil {
		return nil
	}
	var trace map[string]interface{}
	if json.Unmarshal(encoded, &trace) != nil {
		return nil
	}
	return trace
}
