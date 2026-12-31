package sessionpolicy

import (
	"math"
	"slices"
	"sort"
	"time"
)

// The policy's actions, relative to the step the session holds.
const (
	ActionKeep      = "keep"
	ActionEffortUp  = "effort_up"
	ActionModelUp   = "model_up"
	ActionNextModel = "next_model"
	ActionDown      = "down"
	ActionFresh     = "fresh"
	ActionReturn    = "return"
)

// Step is a (model, effort) step of a ladder, with its rung and its vendor.
type Step struct {
	Model  string `json:"model"`
	Effort string `json:"effort,omitempty"`
	Rung   int    `json:"rung"`
	Vendor string `json:"-"`
	// Prices are in USD per token.
	Prices Prices `json:"-"`
	// CacheTTL is how long the step's provider keeps a prompt it last read;
	// zero reads as the weights' CacheTTL.
	CacheTTL time.Duration `json:"-"`
}

// Prices are a model's prices in USD per token.
type Prices struct {
	Input, CacheRead, CacheWrite, Output float64
}

// Candidate is an action and the step it takes.
type Candidate struct {
	Action string
	Step   Step
}

// Params are the policy's weights.
type Params struct {
	// ValueUSD is what an instruction solved first time is worth, the
	// weight that trades quality against spend.
	ValueUSD          float64
	MarginUSD         float64
	SameVendorUSD     float64
	CrossVendorUSD    float64
	LatencyUSDPerSec  float64
	PrefillTokensPerS float64
	// NegativeLR is the likelihood ratio of a confident negative answer for
	// a capability gap; answers below MinConfidence count less.
	NegativeLR    float64
	MinConfidence float64
	// ToolFailureLR is the likelihood ratio of one, and of two or more,
	// failed tool results in the previous instruction's loop.
	ToolFailureLR      [2]float64
	MinDwell           int
	MaxSwitchesPerFour int
	FlapPenaltyUSD     float64
	CacheTTL           time.Duration
	// RequestsPerInstr is how many requests an instruction takes, its tool
	// loop included, before the session's own loops say otherwise; it counts
	// as LoopWeight of them.
	RequestsPerInstr    float64
	LoopWeight          float64
	NewTokensPerRequest float64
	OutputPerRequest    float64
}

// recentLoops is how many of the session's last instructions say how long its
// next one's tool loop runs.
const recentLoops = 8

// DefaultParams are the weights of DESIGN-level defaults: an instruction
// worth $1, a $0.02 indifference band, the measured evidence ratios, and the
// five requests an agent's later instructions took on average in recorded
// sessions.
func DefaultParams() Params {
	return Params{
		ValueUSD: 1, MarginUSD: 0.02, SameVendorUSD: 0.02, CrossVendorUSD: 0.05,
		LatencyUSDPerSec: 0.002, PrefillTokensPerS: 20000,
		NegativeLR: 4.7, MinConfidence: 0.6, ToolFailureLR: [2]float64{1.6, 3.4},
		MinDwell: 1, MaxSwitchesPerFour: 2, FlapPenaltyUSD: 0.02, CacheTTL: 5 * time.Minute,
		RequestsPerInstr: 5, LoopWeight: 4, NewTokensPerRequest: 1500, OutputPerRequest: 600,
	}
}

// Situation is what the policy decides on for one instruction.
type Situation struct {
	At time.Time
	// Held is the step the session holds; Candidates the actions the
	// ladder and the decision offer from it, keep included.
	Held       Step
	Candidates []Candidate
	// TopRung is the ladder's highest rung.
	TopRung int
	// The decision model's answers for the instruction, and whether it left
	// out continuity or feedback, which cues may then stand in for.
	Continuity map[string]float64
	Feedback   map[string]float64
	Fallback   bool
	// FallbackCause is why it fell back, FallbackUnavailable,
	// FallbackUnanswered or FallbackCue; empty without a fallback.
	FallbackCause string
	Complexity    string
	Pace          string
	// TaskType is the answer over the kinds of work the instruction asks
	// for, code, knowledge, writing or other; empty when it was not asked.
	TaskType map[string]float64
	// AnotherApproach is an explicit ask for another approach; Interrupted
	// and Repeated say the user stopped the last answer or sent its
	// instruction again, verbatim or as a bare re-ask, which count as a
	// negative answer.
	AnotherApproach bool
	Interrupted     bool
	Repeated        bool
	// StaticPrefix is the prompt prefix every request of the harness
	// shares, warm on a model that served the harness recently.
	StaticPrefix int
	// EffortInPrompt is whether the held model's provider renders the
	// effort, and the thinking it sets, into the prompt, as Anthropic's
	// Messages API does when the Router sets the effort: a step of that model
	// at another effort then misses its cache after the static prefix.
	EffortInPrompt bool
}

// Terms are one action's utility, in USD.
type Terms struct {
	P          float64 `json:"p"`
	Quality    float64 `json:"quality"`
	Tokens     float64 `json:"tokens"`
	Cache      float64 `json:"cache"`
	Latency    float64 `json:"latency"`
	Friction   float64 `json:"friction"`
	Hysteresis float64 `json:"hysteresis"`
	U          float64 `json:"u"`
}

// Trace is the policy's decision for one instruction, labels and numbers
// only.
type Trace struct {
	Version       int    `json:"version"`
	Mode          string `json:"mode"`
	CalibrationID string `json:"calibration_id"`
	// ValueUSD is what solving the instruction first time is worth, the
	// value the actions' quality terms are scored with.
	ValueUSD    float64 `json:"value_usd,omitempty"`
	Instruction int     `json:"instr"`
	// Segment is the task the memory put the instruction on, and
	// OpenerResolved whether the summary the questions read quoted that
	// task's opening instruction.
	Segment        int                `json:"segment,omitempty"`
	OpenerResolved bool               `json:"opener_resolved,omitempty"`
	Role           string             `json:"role,omitempty"`
	Complexity     string             `json:"complexity,omitempty"`
	Pace           string             `json:"pace,omitempty"`
	MarginUSD      float64            `json:"margin_usd,omitempty"`
	Held           Step               `json:"held"`
	Evidence       Evidence           `json:"evidence"`
	Actions        map[string]Terms   `json:"actions"`
	Steps          map[string]Step    `json:"steps"`
	Chosen         string             `json:"chosen"`
	RunnerUp       string             `json:"runner_up,omitempty"`
	Margin         float64            `json:"margin"`
	Rule           string             `json:"rule,omitempty"`
	Continuity     map[string]float64 `json:"continuity,omitempty"`
	Feedback       map[string]float64 `json:"feedback,omitempty"`
	TaskType       map[string]float64 `json:"task_type,omitempty"`
	Fallback       bool               `json:"fallback,omitempty"`
	FallbackCause  string             `json:"fallback_cause,omitempty"`
	// Applied is whether apply mode routed the instruction to the chosen
	// step, and ApplyReason why it did not.
	Applied     bool   `json:"applied,omitempty"`
	ApplyReason string `json:"apply_reason,omitempty"`
	// Gate is the fresh gate on a new task's first step, on a decision that
	// turns it on.
	Gate *GateTrace `json:"fresh_gate,omitempty"`
	// UnscoredReason is why the policy scored no action for the instruction:
	// UnscoredFirstInstruction, UnscoredNoHeldStep or UnscoredNoDecision.
	// Empty on a scored instruction.
	UnscoredReason string `json:"unscored_reason,omitempty"`
}

// Why the policy scored no action for an instruction: it is the session's
// first, the session holds no step to score from, or its decision lists no
// models.
const (
	UnscoredFirstInstruction = "first_instruction"
	UnscoredNoHeldStep       = "no_held_step"
	UnscoredNoDecision       = "no_decision"
)

// GateTrace is what the fresh gate read and decided for an instruction that
// starts a task, labels and numbers only.
type GateTrace struct {
	Mode          string `json:"mode"`
	CalibrationID string `json:"calibration_id,omitempty"`
	// Code is whether the instruction is coding work, and TypeSource what
	// said so: the harness, or the task-type answer, whose P(code) is
	// PCode; none when neither did.
	Code       bool    `json:"code"`
	TypeSource string  `json:"type_source"`
	Harness    string  `json:"harness,omitempty"`
	PCode      float64 `json:"p_code"`
	// Score is P(complexity:easy) + P(role:ask) - P(complexity:hard), and
	// Pass whether the instruction is coding work that clears Threshold.
	Score     float64 `json:"score"`
	Threshold float64 `json:"threshold"`
	Pass      bool    `json:"pass"`
	// Model is the step the gate starts the task on, and Applied whether
	// the request went there; Reason says why apply mode left it.
	Model   string `json:"model,omitempty"`
	Applied bool   `json:"applied,omitempty"`
	Reason  string `json:"reason,omitempty"`
}

// The fresh gate's sources for coding work.
const (
	GateTypeHarness  = "harness"
	GateTypeQuestion = "question"
	GateTypeNone     = "none"
)

// GateScore is the fresh gate's score of an instruction's complexity and
// role answers.
func GateScore(complexity, role map[string]float64) float64 {
	return round(complexity["easy"] + role["ask"] - complexity["hard"])
}

// StartsTask reports whether an instruction starts a task: the session's
// first, or one the continuity answer reads as new rather than as going on
// with the open task.
func (m *Memory) StartsTask(continuity map[string]float64) bool {
	if m.Instructions == 0 {
		return true
	}
	return continuity[ContinuityNew] > continuity[ContinuityContinues]+continuity[ContinuityRelated]
}

// Evidence is what counted for and against the held step.
type Evidence struct {
	// Negatives are the held step's earlier negative outcomes in the task.
	Negatives    int     `json:"negatives"`
	Negative     float64 `json:"negative"` // this instruction's negative answer mass
	ToolResults  int     `json:"tool_results"`
	ToolFailures int     `json:"tool_failures"`
	Test         string  `json:"test,omitempty"`
	Interrupted  bool    `json:"interrupt,omitempty"`
	Retried      bool    `json:"retry,omitempty"`
	// GapOdds is the posterior odds that the held step lacks what the task
	// needs, and Continuing the answer's mass on the same task.
	GapOdds    float64 `json:"gap_odds"`
	Continuing float64 `json:"continuing"`
	PWarm      float64 `json:"p_warm"`
	Prefix     int     `json:"prefix_tokens"`
	// Requests is how many requests the instruction is expected to take, and
	// NewTokens and OutputTokens how many new prompt and output tokens each
	// of them is expected to use.
	Requests     float64 `json:"requests,omitempty"`
	NewTokens    float64 `json:"new_tokens,omitempty"`
	OutputTokens float64 `json:"output_tokens,omitempty"`
}

// Decide scores each candidate's utility for the instruction the memory is
// about to record, and picks the action the guardrails allow. It reads the
// memory as it stands before the instruction is recorded.
func (m *Memory) Decide(s Situation, p Params, priors Priors) Trace {
	trace := Trace{
		Version: 1, Mode: "observe", CalibrationID: priors.CalibrationID, ValueUSD: p.ValueUSD, MarginUSD: p.MarginUSD,
		Instruction: m.Instructions + 1,
		Held:        s.Held, Actions: map[string]Terms{}, Steps: map[string]Step{},
		Continuity: s.Continuity, Feedback: s.Feedback, Fallback: s.Fallback, Complexity: s.Complexity, Pace: s.Pace,
		TaskType: s.TaskType, FallbackCause: s.FallbackCause,
	}
	evidence := m.evidence(s, p)
	trace.Evidence = evidence
	heldRate := priors.rate(placeOf(s.Held.Rung, s.TopRung), s.Complexity)
	prior := gapPrior(s.Held.Rung, s.TopRung)
	gap := evidence.GapOdds / (1 + evidence.GapOdds)
	// The held step's rate in the task scales with how far the evidence
	// moved its capability gap from the prior; how sure the answer is that
	// the task goes on mixes it with the base rate.
	segmentRate := min(heldRate*(1-gap)/(1-prior), 0.999)
	for _, candidate := range s.Candidates {
		step := candidate.Step
		rate := priors.rate(placeOf(step.Rung, s.TopRung), s.Complexity)
		if candidate.Action == ActionKeep {
			rate = evidence.Continuing*segmentRate + (1-evidence.Continuing)*heldRate
		}
		terms := Terms{P: round(rate), Quality: p.ValueUSD * rate}
		terms.Tokens = evidence.Requests * (float64(evidence.Prefix)*step.Prices.CacheRead + evidence.NewTokens*step.Prices.CacheWrite + evidence.OutputTokens*step.Prices.Output)
		terms.Cache, terms.Latency = m.cacheTerms(candidate, s, evidence, p)
		terms.Friction = friction(candidate, s.Held, p)
		terms.Hysteresis = m.hysteresis(candidate, s, p)
		terms.U = terms.Quality - terms.Tokens - terms.Cache - terms.Latency - terms.Friction - terms.Hysteresis
		trace.Actions[candidate.Action] = roundTerms(terms)
		trace.Steps[candidate.Action] = step
	}
	trace.Chosen, trace.RunnerUp, trace.Rule = m.choose(trace, s, p, evidence)
	if keep, ok := trace.Actions[ActionKeep]; ok {
		trace.Margin = round(trace.Actions[trace.Chosen].U - keep.U)
	}
	return trace
}

// Unscored is the trace of an instruction the policy has nothing to score,
// such as a session's first or one on a decision without a ladder: its
// answers and the evidence about the last instruction, and no action.
func (m *Memory) Unscored(s Situation) Trace {
	return Trace{
		Version: 1, Mode: "observe", Instruction: m.Instructions + 1,
		Evidence: m.evidence(s, DefaultParams()), Actions: map[string]Terms{}, Steps: map[string]Step{},
		Continuity: s.Continuity, Feedback: s.Feedback, Fallback: s.Fallback, Complexity: s.Complexity, Pace: s.Pace,
		TaskType: s.TaskType, FallbackCause: s.FallbackCause,
	}
}

// gapPrior is the prior chance that a step lacks what a task needs: 0.25 at
// the ladder's bottom, falling to 0.1 at its top.
func gapPrior(rung, top int) float64 {
	if top <= 0 {
		return 0.25
	}
	return 0.25 - 0.15*float64(min(rung, top))/float64(top)
}

// evidence gathers what counts for and against the held step: its earlier
// negative outcomes in the open task, this instruction's negative answer,
// and the last instruction's tool and test results, interrupt and repeat.
func (m *Memory) evidence(s Situation, p Params) Evidence {
	e := Evidence{Negative: s.Feedback[FeedbackNegativeExplicit] + s.Feedback[FeedbackNegativeImplicit]}
	e.Continuing = s.Continuity[ContinuityContinues] + s.Continuity[ContinuityRelated]
	if len(s.Continuity) == 0 {
		e.Continuing = 1
	}
	if last := m.last(); last != nil {
		e.ToolResults, e.ToolFailures, e.Test = last.Outcome.ToolResults, last.Outcome.ToolFailures, last.Outcome.Test
	}
	open := m.openSegment()
	for _, record := range m.Records {
		if open != nil && record.Segment == open.ID && record.I >= m.Current.Since && record.Outcome.Closed &&
			(negativeFeedback(record.Outcome.Feedback) || record.Outcome.Interrupted || record.Outcome.Retried) {
			e.Negatives++
		}
	}
	e.Interrupted, e.Retried = s.Interrupted, s.Repeated
	confidence := e.Negative
	if confidence < p.MinConfidence {
		confidence *= confidence / p.MinConfidence
	}
	if s.Interrupted || s.Repeated {
		confidence = 1
	}
	prior := gapPrior(s.Held.Rung, s.TopRung)
	odds := prior / (1 - prior) * math.Pow(p.NegativeLR, float64(e.Negatives)) * (1 + (p.NegativeLR-1)*confidence)
	switch {
	case e.ToolFailures >= 2:
		odds *= p.ToolFailureLR[1]
	case e.ToolFailures == 1:
		odds *= p.ToolFailureLR[0]
	}
	if e.Test == TestFail {
		odds *= p.ToolFailureLR[0]
	}
	for _, warm := range m.Warm {
		if warm.Model == s.Held.Model {
			e.Prefix = warm.PrefixTokens
			if warm.heldAt(s.At, s.Held, p) {
				e.PWarm = round(warm.ReadShare)
			}
		}
	}
	e.GapOdds = round(odds)
	requests, newTokens, outputTokens := m.loopUsage(p)
	e.Requests = round(requests)
	e.NewTokens = round(newTokens)
	e.OutputTokens = round(outputTokens)
	return e
}

// heldAt reports whether the provider of step still keeps the warm prompt.
func (w Warm) heldAt(at time.Time, step Step, p Params) bool {
	ttl := step.CacheTTL
	if ttl == 0 {
		ttl = p.CacheTTL
	}
	return at.Sub(time.Unix(w.LastUsedAt, 0)) < ttl
}

// loopUsage is how many requests the next instruction is expected to take, and
// how many new prompt and output tokens each of them is expected to use: the
// means of the session's last loops, drawn towards the weights' defaults. An
// agent that works alone for thirty requests at a time pays a step's prices
// thirty times and its cache write once, where a chat pays both once.
func (m *Memory) loopUsage(p Params) (float64, float64, float64) {
	requests, loops := p.RequestsPerInstr*p.LoopWeight, p.LoopWeight
	newTokens, newLoops := p.NewTokensPerRequest*p.LoopWeight, p.LoopWeight
	outputTokens, outLoops := p.OutputPerRequest*p.LoopWeight, p.LoopWeight
	for index := max(0, len(m.Records)-recentLoops); index < len(m.Records); index++ {
		r := m.Records[index]
		if r.Requests <= 0 {
			continue
		}
		n := float64(r.Requests)
		requests += n
		loops++
		if r.PromptTokens > 0 && r.CachedTokens > 0 {
			newTokens += float64(max(r.PromptTokens-r.CachedTokens, 0)) / n
			newLoops++
		}
		if r.OutputTokens > 0 {
			outputTokens += float64(r.OutputTokens) / n
			outLoops++
		}
	}
	return requests / loops, newTokens / newLoops, outputTokens / outLoops
}

// cacheTerms are the one-time cost of writing the prompt on the candidate's
// step, relative to keep, and the first-byte cost of the cold part. A held
// step whose cache went cold writes the prompt again too, so a step that
// writes it for less has a negative cost: that is when a move is cheapest.
func (m *Memory) cacheTerms(candidate Candidate, s Situation, e Evidence, p Params) (float64, float64) {
	prefix := float64(e.Prefix)
	static := min(float64(s.StaticPrefix), prefix)
	// What keeping the step writes: the part that was not read last time, or
	// after the cache went cold all but the prefix the harness shares.
	kept := min((1-e.PWarm)*prefix, prefix-static)
	sameModel := candidate.Step.Model == s.Held.Model
	if sameModel && (candidate.Step.Effort == s.Held.Effort || !s.EffortInPrompt) {
		return 0, p.LatencyUSDPerSec * kept / p.PrefillTokensPerS
	}
	warm := static
	// The held model's warm entry holds its prompt at the held effort, which
	// a step at another effort no longer matches after the static prefix.
	if !sameModel {
		for _, entry := range m.Warm {
			if entry.Model == candidate.Step.Model && entry.heldAt(s.At, candidate.Step, p) {
				warm = max(warm, float64(entry.PrefixTokens))
			}
		}
	}
	warm = min(warm, prefix)
	step, held := candidate.Step.Prices, s.Held.Prices
	rewrite := (prefix-warm)*(step.CacheWrite-step.CacheRead) - kept*(held.CacheWrite-held.CacheRead)
	return rewrite, p.LatencyUSDPerSec * (prefix - warm) / p.PrefillTokensPerS
}

func friction(candidate Candidate, held Step, p Params) float64 {
	switch {
	case candidate.Step.Model == held.Model:
		return 0
	case candidate.Step.Vendor != "" && candidate.Step.Vendor == held.Vendor:
		return p.SameVendorUSD
	}
	return p.CrossVendorUSD
}

// hysteresis is the flap penalty: going back to the model the session left
// within its last four instructions.
func (m *Memory) hysteresis(candidate Candidate, s Situation, p Params) float64 {
	if candidate.Step.Model == s.Held.Model {
		return 0
	}
	for index := len(m.Records) - 1; index >= 0 && index >= len(m.Records)-4; index-- {
		record := m.Records[index]
		if record.Model == candidate.Step.Model && record.Model != s.Held.Model {
			return p.FlapPenaltyUSD
		}
	}
	return 0
}

// choose picks the best allowed action: the user's explicit ask first, then
// the guardrails, then the margin over keep.
func (m *Memory) choose(trace Trace, s Situation, p Params, e Evidence) (string, string, string) {
	allowed := map[string]string{}
	for action := range trace.Actions {
		allowed[action] = ""
	}
	only := func(rule string, actions ...string) {
		for action := range allowed {
			if !slices.Contains(actions, action) && allowed[action] == "" {
				allowed[action] = rule
			}
		}
	}
	// The user's explicit ask wins: the utility chooses only among the steps
	// that satisfy it, and keep only when none does.
	explicit := ""
	switch {
	case s.Pace == PaceFaster:
		explicit = "explicit_faster"
		only(explicit, ActionDown, ActionFresh)
	case s.Pace == PaceDeeper:
		explicit = "explicit_deeper"
		only(explicit, ActionEffortUp, ActionModelUp)
	case s.AnotherApproach:
		explicit = "explicit_another_approach"
		only(explicit, ActionNextModel)
	}
	newTask := s.Continuity[ContinuityNew] > e.Continuing
	if !newTask && s.Pace != PaceFaster {
		allowed[ActionDown] = firstRule(allowed[ActionDown], "down_needs_a_reason")
	}
	newNegative := e.Negative >= p.MinConfidence || e.ToolFailures > 0 || e.Test == TestFail
	if m.Instructions-m.Current.Since < p.MinDwell && !newNegative && s.Pace == "" && !s.AnotherApproach {
		for action, step := range trace.Steps {
			if step.Model != s.Held.Model && action != ActionFresh && action != ActionReturn {
				allowed[action] = firstRule(allowed[action], "min_dwell")
			}
		}
	}
	if m.recentSwitches(4) >= p.MaxSwitchesPerFour {
		for action, step := range trace.Steps {
			if step.Model != s.Held.Model {
				allowed[action] = firstRule(allowed[action], "max_switches")
			}
		}
	}
	if !newTask && explicit != "explicit_faster" {
		allowed[ActionFresh] = firstRule(allowed[ActionFresh], "fresh_needs_a_new_task")
	}
	ranked := make([]string, 0, len(trace.Actions))
	for action := range trace.Actions {
		ranked = append(ranked, action)
	}
	sort.Slice(ranked, func(i, j int) bool {
		if trace.Actions[ranked[i]].U != trace.Actions[ranked[j]].U {
			return trace.Actions[ranked[i]].U > trace.Actions[ranked[j]].U
		}
		return ranked[i] < ranked[j]
	})
	best, rule := "", ""
	for _, action := range ranked {
		if allowed[action] == "" {
			best = action
			break
		}
		if rule == "" {
			rule = allowed[action]
		}
	}
	_, holding := trace.Actions[ActionKeep]
	switch {
	case best == "" && holding:
		// Nothing the guardrails allow: the session keeps its step.
		best = ActionKeep
	case best == "" && len(ranked) > 0:
		best = ranked[0]
	case explicit == "" && holding && best != ActionKeep && trace.Actions[best].U-trace.Actions[ActionKeep].U < p.MarginUSD:
		best, rule = ActionKeep, "margin"
	}
	runnerUp := ""
	for _, action := range ranked {
		if action != best {
			runnerUp = action
			break
		}
	}
	if len(ranked) > 0 && ranked[0] == best {
		rule = ""
	}
	return best, runnerUp, rule
}

func firstRule(current, rule string) string {
	if current != "" {
		return current
	}
	return rule
}

// recentSwitches counts the model switches between the last n records.
func (m *Memory) recentSwitches(n int) int {
	switches := 0
	for index := max(1, len(m.Records)-n); index < len(m.Records); index++ {
		if m.Records[index].Model != "" && m.Records[index-1].Model != "" && m.Records[index].Model != m.Records[index-1].Model {
			switches++
		}
	}
	return switches
}

func round(value float64) float64 { return math.Round(value*1e6) / 1e6 }

func roundTerms(t Terms) Terms {
	return Terms{
		P: round(t.P), Quality: round(t.Quality), Tokens: round(t.Tokens), Cache: round(t.Cache),
		Latency: round(t.Latency), Friction: round(t.Friction), Hysteresis: round(t.Hysteresis), U: round(t.U),
	}
}
