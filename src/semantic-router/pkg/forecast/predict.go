package forecast

// Evidence is the request-time input to Predict. Missing slices are ignored.
type Evidence struct {
	Scope                    string
	InputTokens              int
	TurnIndex                int
	SpentInstructionRequests int
	InstructionRequests      []int
	InstructionOutputs       []int
	CandidateOutputTokens    *int
	CandidateEstimatesApply  bool
	SessionPolicyApply       bool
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

	if turns, ok := in.Model.score(QuantityRemainingTurns, features); ok {
		turnsQ := quantity(QuantityRemainingTurns, turns, nil, SourceObserveEstimator, true, "turns")
		turnsQ.Scope = scope
		out.Quantities = append(out.Quantities, turnsQ)
		out.Mode = "mixed"
	}

	if steps, ok := in.Model.score(QuantityRemainingSteps, features); ok && steps > 0 {
		stepsQ := quantity(QuantityRemainingSteps, steps, nil, SourceObserveEstimator, in.SessionPolicyApply, "steps")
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

func resolveCandidateOutput(in Evidence) (*int, string, bool) {
	if in.CandidateOutputTokens != nil && *in.CandidateOutputTokens > 0 {
		return in.CandidateOutputTokens, SourceCandidateModel, in.CandidateEstimatesApply
	}
	return nil, "", false
}
