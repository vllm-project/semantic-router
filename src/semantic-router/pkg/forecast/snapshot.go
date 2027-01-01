package forecast

// Quantity is one resolved prediction, with the source that won the fallback
// chain and whether a live policy applied it.
type Quantity struct {
	Name       string   `json:"name"`
	Horizon    string   `json:"horizon"`
	Scope      string   `json:"scope,omitempty"`
	Value      *float64 `json:"value,omitempty"`
	P90        *float64 `json:"p90,omitempty"`
	Confidence *float64 `json:"confidence,omitempty"`
	Source     string   `json:"source,omitempty"`
	Algorithm  string   `json:"algorithm,omitempty"`
	Apply      bool     `json:"apply"`
	Consumer   string   `json:"consumer,omitempty"`
	Unit       string   `json:"unit,omitempty"`
}

// Snapshot is the forecast recorded for one request.
type Snapshot struct {
	Mode       string     `json:"mode"`
	Scope      string     `json:"scope,omitempty"`
	Quantities []Quantity `json:"quantities,omitempty"`
}

// Input is the request-visible evidence used to assemble a Snapshot.
type Input struct {
	Scope                   string
	InputTokens             int
	ConfiguredOutputTokens  *int
	CandidateOutputTokens   *int
	CandidateEstimatesApply bool
	RemainingTurnsPrior     *float64
	RemainingTurnsPriorOK   bool
	DefaultRemainingTurns   int
	RemainingSteps          *float64
	SessionPolicyApply      bool
	NextOutputP90           *float64
}

// Assemble resolves every catalog quantity from Input. Missing evidence is
// left unset rather than filled with a silent zero.
func Assemble(in Input) *Snapshot {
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

	nextOutput, nextSource, nextApply := resolveNextOutput(in)
	if nextOutput != nil {
		q := quantity(QuantityNextOutputTokens, float64(*nextOutput), in.NextOutputP90, nextSource, nextApply, "tokens")
		q.Scope = scope
		out.Quantities = append(out.Quantities, q)
		if nextApply {
			out.Mode = "mixed"
		}
	}

	turns, turnsSource := ResolveRemainingTurns(in.RemainingTurnsPrior, in.RemainingTurnsPriorOK, in.DefaultRemainingTurns)
	turnsQ := quantity(QuantityRemainingTurns, turns, nil, turnsSource, true, "turns")
	turnsQ.Scope = scope
	out.Quantities = append(out.Quantities, turnsQ)
	out.Mode = "mixed"

	if in.RemainingSteps != nil && *in.RemainingSteps > 0 {
		stepsQ := quantity(QuantityRemainingSteps, *in.RemainingSteps, nil, SourceSessionHistory, in.SessionPolicyApply, "steps")
		stepsQ.Scope = scope
		out.Quantities = append(out.Quantities, stepsQ)
		if nextOutput != nil {
			remain := *in.RemainingSteps * float64(*nextOutput)
			tokensQ := quantity(QuantityRemainingTokens, remain, nil, SourceDerived, false, "tokens")
			tokensQ.Scope = scope
			out.Quantities = append(out.Quantities, tokensQ)
		}
	}

	return out
}

// ResolveRemainingTurns applies the remaining-turn fallback chain.
func ResolveRemainingTurns(prior *float64, priorOK bool, defaultTurns int) (float64, string) {
	if priorOK && prior != nil {
		value := *prior
		if value < 1 {
			value = 1
		}
		return value, SourceCategoryPrior
	}
	if defaultTurns < 1 {
		defaultTurns = 3
	}
	return float64(defaultTurns), SourceDefault
}

func resolveNextOutput(in Input) (*int, string, bool) {
	if in.CandidateOutputTokens != nil && *in.CandidateOutputTokens > 0 {
		return in.CandidateOutputTokens, SourceCandidateModel, in.CandidateEstimatesApply
	}
	if in.ConfiguredOutputTokens != nil && *in.ConfiguredOutputTokens > 0 {
		return in.ConfiguredOutputTokens, SourceConfigured, true
	}
	return nil, "", false
}

func quantity(name string, value float64, p90 *float64, source string, apply bool, unit string) Quantity {
	spec, _ := SpecByName(name)
	v := value
	q := Quantity{
		Name:      name,
		Horizon:   spec.Horizon,
		Value:     &v,
		Source:    source,
		Algorithm: spec.Algorithm,
		Apply:     apply,
		Consumer:  spec.Consumer,
		Unit:      unit,
	}
	if p90 != nil {
		copied := *p90
		q.P90 = &copied
	}
	return q
}

// Clone returns a deep copy of the snapshot.
func (s *Snapshot) Clone() *Snapshot {
	if s == nil {
		return nil
	}
	cloned := *s
	if len(s.Quantities) == 0 {
		return &cloned
	}
	cloned.Quantities = make([]Quantity, len(s.Quantities))
	for i, q := range s.Quantities {
		cloned.Quantities[i] = q
		cloned.Quantities[i].Value = cloneFloat(q.Value)
		cloned.Quantities[i].P90 = cloneFloat(q.P90)
		cloned.Quantities[i].Confidence = cloneFloat(q.Confidence)
	}
	return &cloned
}

// Value returns the resolved value of name, if present.
func (s *Snapshot) Value(name string) (float64, bool) {
	if s == nil {
		return 0, false
	}
	for _, q := range s.Quantities {
		if q.Name == name && q.Value != nil {
			return *q.Value, true
		}
	}
	return 0, false
}

func cloneFloat(value *float64) *float64 {
	if value == nil {
		return nil
	}
	copied := *value
	return &copied
}
