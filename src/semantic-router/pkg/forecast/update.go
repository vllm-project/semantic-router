package forecast

// WithSelectedOutput records the selected candidate's output estimate on an
// existing snapshot and refreshes the derived remaining-token quantity.
func (s *Snapshot) WithSelectedOutput(tokens int, apply bool) *Snapshot {
	if s == nil || tokens <= 0 {
		return s
	}
	out := s.Clone()
	replaced := false
	for i, q := range out.Quantities {
		if q.Name != QuantityNextOutputTokens {
			continue
		}
		value := float64(tokens)
		out.Quantities[i].Value = &value
		out.Quantities[i].Source = SourceCandidateModel
		out.Quantities[i].Apply = apply
		replaced = true
	}
	if !replaced {
		q := quantity(QuantityNextOutputTokens, float64(tokens), nil, SourceCandidateModel, apply, "tokens")
		q.Scope = out.Scope
		out.Quantities = append(out.Quantities, q)
	}
	if steps, ok := out.Value(QuantityRemainingSteps); ok {
		remain := steps * float64(tokens)
		found := false
		for i, q := range out.Quantities {
			if q.Name != QuantityRemainingTokens {
				continue
			}
			value := remain
			out.Quantities[i].Value = &value
			found = true
		}
		if !found {
			q := quantity(QuantityRemainingTokens, remain, nil, SourceDerived, false, "tokens")
			q.Scope = out.Scope
			out.Quantities = append(out.Quantities, q)
		}
	}
	if apply {
		out.Mode = "mixed"
	}
	return out
}
