package extproc

import (
	"encoding/json"
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessionpolicy"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// routerRoutingMemories keeps each agent session's routing memory under its
// protection key: a session memo, so with a shared learning state store every
// Router reads what another remembered.
var routerRoutingMemories = newSessionMemo("routing-memory", sessionMemoLimit, sessionMemoBytes)

// routingMemoryRequest is a request's view of its session's routing memory:
// read when the request arrives, updated as the Router routes and answers it,
// and written back after each update.
type routingMemoryRequest struct {
	key    sessionMemoKey
	policy config.SessionPolicy
	hasher sessionpolicy.OpenerHasher
	memory *sessionpolicy.Memory
	// instruction is the instruction the request starts, empty on a turn of
	// an instruction's tool loop.
	instruction string
	// harness is the agent harness the request comes from, and trace the
	// session policy's decision for the instruction, which observe mode
	// records. resolved are the tasks whose opening instruction the
	// summary quoted.
	harness  string
	trace    *sessionpolicy.Trace
	resolved map[int]string
	// side marks a call of the harness's own beside its agent's work, such as
	// one for a title.
	side bool
	// gate is the fresh gate's reading of an instruction that starts a task,
	// which the matched decision's gate decides on.
	gate *sessionpolicy.GateTrace
	// signals and facts are what the instruction's signals and conversation
	// read, which a decision in apply mode scores the policy with at
	// selection; decided says the trace was scored there.
	signals *classification.SignalResults
	facts   classification.ConversationFacts
	decided bool
	// unscored is why the policy last scored no action for the instruction.
	unscored string
	// failedOver is whether a fallback served the request, failover what the
	// session's failover did in it, and failoverNoted how many of the
	// fallback chain's attempts it has read.
	failedOver    bool
	failover      *sessionFailoverTrace
	failoverNoted int
}

// openRoutingMemory reads the routing memory of the request's session, when
// the session policy is on and the request has a protection key. A request
// that continues a tool loop counts its turn's tool results, as one that ends
// with a turn the agent's harness wrote after an instruction does; one that
// starts an instruction gets the summary its systemone rules read.
func (r *OpenAIRouter) openRoutingMemory(ctx *RequestContext, history signalConversationHistory, facts *classification.RequestFacts) {
	if r == nil || r.Config == nil || ctx == nil || !r.Config.RouterLearning.Enabled {
		return
	}
	protection := r.Config.RouterLearning.Protection
	policy := protection.EffectiveSessionPolicy()
	if !policy.Enabled || !protection.EffectiveEnabled() {
		return
	}
	// The protection key names the session, its agent and the user it is
	// authenticated as. A session id that is only the request's own repeats
	// nowhere, so there is nothing to remember for it.
	identity, ok := r.protectionIdentity(ctx, protection)
	if !ok || identity.memoryKey == "" || ctx.SessionProvenance == SessionProvenanceRequestID {
		return
	}
	request := &routingMemoryRequest{
		key: sessionMemoKey{id: identity.memoryKey}, policy: policy, memory: &sessionpolicy.Memory{}, side: identity.sideClass != "",
	}
	started := time.Now()
	loaded := routerreplay.MemoryLoadMiss
	if entry, found := routerRoutingMemories.getLatest(request.key, policy.TTL, started, laterRoutingMemory); found {
		memory, err := sessionpolicy.Decode([]byte(entry.value))
		loaded = routerreplay.MemoryLoadHit
		if err != nil {
			logging.Warnf("session routing memory: unreadable entry, starting anew: %v", err)
			loaded = routerreplay.MemoryOutcomeError
		}
		request.memory = memory
	}
	ctx.timeStage(stageMemoryLoad, started, loaded)
	request.memory.Bound(sessionpolicy.Limits{Records: policy.MaxInstructions, Segments: policy.MaxSegments, Warm: policy.MaxWarmModels})
	secret, _ := stickyToolIdentitySecret()
	request.hasher = sessionpolicy.NewOpenerHasher(secret, identity.memoryKey)
	ctx.routingMemory = request
	if !history.startsInstruction || (ctx.harnessTurn() && request.memory.Instructions > 0) {
		request.memory.Observe(history.turn)
		return
	}
	// The memory has seen the instructions before this one: its pointers
	// count from the last of them.
	request.instruction = history.currentUserMessage
	if facts != nil {
		request.harness = facts.Agent.Harness
		earlier := classification.InstructionTexts(history.turns)
		request.resolved = request.memory.Resolve(earlier, request.hasher)
		facts.SessionMemory = request.memory.Summary(request.resolved, policy.ExcerptBytes)
	}
}

// sessionIdleSeconds is how long ago the session's last answer ended, or 0
// for a request whose session has no memory.
func sessionIdleSeconds(request *routingMemoryRequest, now time.Time) int {
	if request == nil || request.memory == nil || request.memory.LastAt == 0 {
		return 0
	}
	return int(max(0, now.Unix()-request.memory.LastAt))
}

// recordRoutingMemoryInstruction records the instruction the request starts,
// with the decision it matched, the decision model's answers and the session
// policy's decision, and writes the memory back.
func (r *OpenAIRouter) recordRoutingMemoryInstruction(ctx *RequestContext, decision, selected string,
	signals *classification.SignalResults, facts classification.ConversationFacts,
) {
	if ctx == nil || ctx.routingMemory == nil || ctx.routingMemory.instruction == "" {
		return
	}
	request := ctx.routingMemory
	answers := sessionAnswersOf(ctx, request.policy, signals)
	if !request.decided {
		request.trace = r.decideSessionPolicy(ctx, request, ctx.VSRSelectedDecision, selected, signals, facts, answers)
	}
	answer := func(rule string) sessionpolicy.Answer { return systemOneChoice(ctx, signals, rule) }
	role := answer(request.policy.Role).Label
	if request.trace == nil {
		trace := request.memory.Unscored(sessionpolicy.Situation{
			At: time.Now(), Continuity: answers.continuity, Feedback: answers.feedback, Fallback: answers.fallback,
			Complexity: answer(request.policy.Complexity).Label, Pace: answers.pace, TaskType: answers.taskType,
			Interrupted: facts.InterruptedTurn, Repeated: facts.InstructionRepeats > 0 || answers.reasked, FallbackCause: answers.fallbackCause,
		})
		trace.UnscoredReason = request.unscored
		request.trace = &trace
	}
	if request.trace.Role == "" {
		request.trace.Role = role
	}
	if request.gate != nil && request.gate.Mode != "" {
		request.trace.Gate = request.gate
	}
	request.memory.Begin(sessionpolicy.Instruction{
		At: time.Now(), Hash: request.hasher.Hash(request.instruction), Decision: decision,
		Role: role, Pace: answers.pace,
		Continuity: sessionpolicy.Best(answers.continuity), Feedback: sessionpolicy.Best(answers.feedback),
		Interrupted: facts.InterruptedTurn, Repeated: facts.InstructionRepeats > 0 || answers.reasked, Fallback: answers.fallback,
	})
	if request.trace.Chosen != "" {
		request.memory.Chose(request.trace.Chosen)
	}
	request.trace.Segment = request.memory.Records[len(request.memory.Records)-1].Segment
	_, request.trace.OpenerResolved = request.resolved[request.trace.Segment]
	request.instruction = ""
	request.store()
}

// recordRoutingMemoryUsage records a response: its model, tokens and cost.
func recordRoutingMemoryUsage(ctx *RequestContext, usage responseUsageMetrics, cost float64) {
	if ctx == nil || ctx.routingMemory == nil || ctx.RequestModel == "" {
		return
	}
	request := ctx.routingMemory
	started := time.Now()
	request.memory.Served(sessionpolicy.Usage{
		At: started, Model: ctx.RequestModel, Effort: ctx.dispatchReasoningEffort,
		PromptTokens: usage.promptTokens, CachedTokens: usage.cachedPromptTokens, CacheWriteTokens: usage.cacheWriteTokens,
		OutputTokens: usage.completionTokens,
		CostMicroUSD: int64(cost * 1e6), FailedOver: request.failedOver,
	})
	ctx.timeStage(stageMemoryUpdate, started, request.store())
}

// store writes the memory back, unless another Router already stored a later
// one: the last writer wins, and a late write, such as a slow response's usage
// after another Router served the next request, does not roll the session
// back. This Router then keeps the later memory, so the session's next request
// it serves reads that one. It returns how it went: stored, newer_kept or
// error.
func (request *routingMemoryRequest) store() string {
	if shared, ok := sessiontelemetry.GetSessionMemo(routerRoutingMemories.name, request.key.shared(), request.policy.TTL); ok {
		var entry sharedSessionMemo
		if json.Unmarshal(shared, &entry) == nil {
			if stored, err := sessionpolicy.Decode([]byte(entry.Value)); err == nil && stored.Later(request.memory) {
				routerRoutingMemories.putLocal(request.key, entry.Value, entry.Model, request.policy.TTL, time.Now())
				return routerreplay.MemoryUpdateNewer
			}
		}
	}
	encoded, err := request.memory.Encode(request.policy.MaxBytes)
	if err != nil {
		logging.Warnf("session routing memory: not stored: %v", err)
		return routerreplay.MemoryOutcomeError
	}
	routerRoutingMemories.put(request.key, string(encoded), "", request.policy.TTL, time.Now())
	return routerreplay.MemoryUpdateStored
}

// laterRoutingMemory reports whether an encoded routing memory is a later
// state of its session than another. One that does not decode is never the
// later, and the other always is.
func laterRoutingMemory(value, than string) bool {
	memory, err := sessionpolicy.Decode([]byte(value))
	if err != nil {
		return false
	}
	other, err := sessionpolicy.Decode([]byte(than))
	return err != nil || memory.Later(other)
}

// systemOneChoice is the answer of a choice rule: its most probable option,
// as the rule published each option's probability. A rule the request did
// not ask, or the model did not answer, has none.
func systemOneChoice(ctx *RequestContext, signals *classification.SignalResults, rule string) sessionpolicy.Answer {
	if rule == "" || signals == nil {
		return sessionpolicy.Answer{}
	}
	var best sessionpolicy.Answer
	for _, option := range systemOneChoiceKeys(ctx, rule) {
		probability, ok := signals.SignalValues[config.SignalTypeSystemOne+":"+rule+":"+option]
		if ok && (best.Label == "" || probability > best.Probability) {
			best = sessionpolicy.Answer{Label: option, Probability: probability}
		}
	}
	return best
}

// systemOneChoiceKeys are the options of the recipe's choice rule of that
// name.
func systemOneChoiceKeys(ctx *RequestContext, rule string) []string {
	recipe := ctx.Routing.SelectedRecipe()
	if recipe == nil {
		return nil
	}
	for _, candidate := range recipe.Profile.Signals.SystemOneRules {
		if candidate.Name == rule && candidate.Question.Type == config.SystemOneQuestionChoice {
			keys := make([]string, 0, len(candidate.Question.Choices))
			for _, choice := range candidate.Question.Choices {
				keys = append(keys, choice.Key)
			}
			return keys
		}
	}
	return nil
}
