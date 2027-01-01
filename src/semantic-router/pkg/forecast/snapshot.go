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

// Input is kept as the request-visible evidence used to assemble a Snapshot.
type Input = Evidence

// Assemble resolves every catalog quantity from Input.
func Assemble(in Input) *Snapshot {
	return Predict(in)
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
	q, ok := s.Lookup(name)
	if !ok || q.Value == nil {
		return 0, false
	}
	return *q.Value, true
}

// Lookup returns the resolved quantity named name, if present.
func (s *Snapshot) Lookup(name string) (Quantity, bool) {
	if s == nil {
		return Quantity{}, false
	}
	for _, q := range s.Quantities {
		if q.Name == name {
			return q, true
		}
	}
	return Quantity{}, false
}

func cloneFloat(value *float64) *float64 {
	if value == nil {
		return nil
	}
	copied := *value
	return &copied
}
