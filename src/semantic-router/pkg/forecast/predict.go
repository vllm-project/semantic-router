package forecast

import "sort"

const (
	DefaultRemainingTurns = 3
	DefaultRemainingSteps = 5.0
	DefaultLoopWeight     = 4.0
	RecentInstructionLoop = 8
)

// Evidence is the request-time input to Predict. Missing slices are ignored.
type Evidence struct {
	Scope                    string
	InputTokens              int
	TurnIndex                int
	SpentInstructionRequests int
	InstructionRequests      []int
	InstructionOutputs       []int
	RemainingTurnTotal       *float64
	RemainingTurnTotalOK     bool
	RemainingTurnsAtTurn     *float64
	RemainingTurnsAtTurnOK   bool
	DefaultRemainingTurns    int
	ConfiguredOutputTokens   *int
	CandidateOutputTokens    *int
	CandidateEstimatesApply  bool
	SessionPolicyApply       bool
	DefaultRemainingSteps    float64
	LoopWeight               float64
	Model                    *Model
	Harness                  string
	ModelName                string
	RequestClass             string
	TurnKind                 string
	ReasoningEffort          string
	LastToolName             string
	InToolLoop               bool
	NMessages                int
	NToolResults             int
	PromptChars              float64
	CachedPromptTokens       int
	LastLen                  float64
	UserLen                  float64
	PrevCompletion           *float64
	LastToolChars            float64
	TextLen                  float64
	NewlyAppendTokens        float64
	NUserMessages            int
	NOfferedTools            int
	NTraceSteps              int
}

// Predict resolves every live forecast from Evidence. Consumers read the
// snapshot; they do not recompute the same quantities.
func Predict(in Evidence) *Snapshot {
	scope := in.Scope
	if scope == "" {
		scope = ScopeRequest
	}
	out := &Snapshot{Mode: "observe", Scope: scope}

	if in.InputTokens > 0 {
		q := quantity(QuantityInputTokens, float64(in.InputTokens), nil, SourceFact, true, "tokens")
		q.Scope = scope
		out.Quantities = append(out.Quantities, q)
	}

	features := in.featureVector(in.Model)
	nextOutput, nextSource, nextApply := resolveCandidateOutput(in)
	if nextOutput == nil {
		if value, ok := in.Model.score(QuantityNextOutputTokens, features); ok && value > 0 {
			tokens := int(value + 0.5)
			nextOutput = &tokens
			nextSource = SourceObserveEstimator
			nextApply = true
		}
	}
	if nextOutput == nil {
		nextOutput, nextSource, nextApply = resolveColdStartOutput(in)
	}
	if nextOutput != nil {
		q := quantity(QuantityNextOutputTokens, float64(*nextOutput), nil, nextSource, nextApply, "tokens")
		q.Scope = scope
		out.Quantities = append(out.Quantities, q)
		if nextApply {
			out.Mode = "mixed"
		}
	}

	if value, ok := in.Model.score(QuantityNextLLMMs, features); ok {
		q := quantity(QuantityNextLLMMs, value, nil, SourceObserveEstimator, false, "ms")
		q.Scope = scope
		out.Quantities = append(out.Quantities, q)
	}
	if value, ok := in.Model.score(QuantityNextTool, features); ok {
		q := quantity(QuantityNextTool, value, nil, SourceObserveEstimator, false, "probability")
		q.Scope = scope
		out.Quantities = append(out.Quantities, q)
	}

	turns, turnsSource := RemainingTurns(
		in.RemainingTurnTotal,
		in.RemainingTurnTotalOK,
		in.RemainingTurnsAtTurn,
		in.RemainingTurnsAtTurnOK,
		in.TurnIndex,
		in.DefaultRemainingTurns,
	)
	if value, ok := in.Model.score(QuantityRemainingTurns, features); ok {
		turns = value
		turnsSource = SourceObserveEstimator
	}
	turnsQ := quantity(QuantityRemainingTurns, turns, nil, turnsSource, true, "turns")
	turnsQ.Scope = scope
	out.Quantities = append(out.Quantities, turnsQ)
	out.Mode = "mixed"

	steps, stepsSource := RemainingSteps(in.InstructionRequests, in.SpentInstructionRequests, in.DefaultRemainingSteps, in.LoopWeight)
	if value, ok := in.Model.score(QuantityRemainingSteps, features); ok && value > 0 {
		steps = value
		stepsSource = SourceObserveEstimator
	}
	if steps > 0 {
		stepsQ := quantity(QuantityRemainingSteps, steps, nil, stepsSource, in.SessionPolicyApply, "steps")
		stepsQ.Scope = scope
		out.Quantities = append(out.Quantities, stepsQ)
		if nextOutput != nil {
			remain := steps * float64(*nextOutput)
			tokensQ := quantity(QuantityRemainingTokens, remain, nil, SourceDerived, false, "tokens")
			tokensQ.Scope = scope
			out.Quantities = append(out.Quantities, tokensQ)
		}
	}
	return out
}

// RemainingTurns returns user turns still expected after the current turn.
// Prefer the remaining-turn prior conditioned on sessions that reached this
// turn. If that prior is missing, subtract the current user-turn number from
// the expected total. Short finished sessions must not pull down the forecast
// of a task that is already long.
func RemainingTurns(total *float64, totalOK bool, atTurn *float64, atTurnOK bool, turnIndex int, defaultRemaining int) (float64, string) {
	if defaultRemaining < 1 {
		defaultRemaining = DefaultRemainingTurns
	}
	if atTurnOK && atTurn != nil {
		remain := *atTurn
		if remain < 0 {
			remain = 0
		}
		return remain, SourceCategoryPrior
	}
	if totalOK && total != nil {
		current := turnIndex + 1
		if current < 1 {
			current = 1
		}
		remain := *total - float64(current)
		if remain < 0 {
			remain = 0
		}
		return remain, SourceCategoryPrior
	}
	return float64(defaultRemaining), SourceDefault
}

// RemainingSteps returns model requests still expected in the current
// instruction. History is the completed instruction request counts. Only
// instructions that already reached the spent request count contribute, so a
// loop that is already long is not averaged with instructions that ended early.
func RemainingSteps(history []int, spent int, defaultSteps, weight float64) (float64, string) {
	if defaultSteps <= 0 {
		defaultSteps = DefaultRemainingSteps
	}
	if weight <= 0 {
		weight = DefaultLoopWeight
	}
	if spent < 0 {
		spent = 0
	}
	defaultRemain := defaultSteps - float64(spent)
	if defaultRemain < 1 {
		defaultRemain = 1
	}
	survivors := survivingRemainings(history, spent, RecentInstructionLoop)
	if len(history) == 0 || len(recentPositive(history, RecentInstructionLoop)) == 0 {
		return defaultRemain, SourceDefault
	}
	if len(survivors) == 0 {
		return 1, SourceSessionHistory
	}
	median := medianInts(survivors)
	n := float64(len(survivors))
	remain := (defaultRemain*weight + median*n) / (weight + n)
	if remain < 1 {
		remain = 1
	}
	return remain, SourceSessionHistory
}

// ExpectedInstructionSteps is the shrunk median of the last completed
// instruction lengths. The median keeps one long tool loop from setting the
// forecast for later instructions.
func ExpectedInstructionSteps(history []int, defaultSteps, weight float64) (float64, string) {
	return RemainingSteps(history, 0, defaultSteps, weight)
}

// SessionOutputPerRequest is the median output tokens per request from recent
// instructions that recorded both usage fields.
func SessionOutputPerRequest(requests []int, outputs []int) (int, bool) {
	n := len(requests)
	if len(outputs) < n {
		n = len(outputs)
	}
	if n == 0 {
		return 0, false
	}
	start := 0
	if n > RecentInstructionLoop {
		start = n - RecentInstructionLoop
	}
	var rates []float64
	for i := start; i < n; i++ {
		if requests[i] > 0 && outputs[i] > 0 {
			rates = append(rates, float64(outputs[i])/float64(requests[i]))
		}
	}
	if len(rates) == 0 {
		return 0, false
	}
	sort.Float64s(rates)
	mid := rates[len(rates)/2]
	if len(rates)%2 == 0 {
		mid = (rates[len(rates)/2-1] + rates[len(rates)/2]) / 2
	}
	if mid < 1 {
		return 0, false
	}
	return int(mid + 0.5), true
}

func resolveCandidateOutput(in Evidence) (*int, string, bool) {
	if in.CandidateOutputTokens != nil && *in.CandidateOutputTokens > 0 {
		return in.CandidateOutputTokens, SourceCandidateModel, in.CandidateEstimatesApply
	}
	return nil, "", false
}

func resolveColdStartOutput(in Evidence) (*int, string, bool) {
	if tokens, ok := SessionOutputPerRequest(in.InstructionRequests, in.InstructionOutputs); ok {
		return &tokens, SourceSessionHistory, true
	}
	if in.ConfiguredOutputTokens != nil && *in.ConfiguredOutputTokens > 0 {
		return in.ConfiguredOutputTokens, SourceConfigured, true
	}
	return nil, "", false
}

func recentPositive(history []int, limit int) []int {
	var recent []int
	for i := len(history) - 1; i >= 0 && len(recent) < limit; i-- {
		if history[i] > 0 {
			recent = append(recent, history[i])
		}
	}
	return recent
}

func survivingRemainings(history []int, spent, limit int) []int {
	recent := recentPositive(history, limit)
	var remainings []int
	for _, length := range recent {
		if length > spent {
			remainings = append(remainings, length-spent)
		}
	}
	return remainings
}

func medianInts(values []int) float64 {
	if len(values) == 0 {
		return 0
	}
	copied := append([]int(nil), values...)
	sort.Ints(copied)
	mid := len(copied) / 2
	if len(copied)%2 == 1 {
		return float64(copied[mid])
	}
	return float64(copied[mid-1]+copied[mid]) / 2
}
