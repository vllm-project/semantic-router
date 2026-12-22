package classification

import "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"

func (c *Classifier) applyProjections(results *SignalResults) *SignalResults {
	if results == nil {
		return nil
	}
	if len(c.Config.Projections.Scores) == 0 || len(c.Config.Projections.Mappings) == 0 {
		return results
	}

	if results.ProjectionScores == nil {
		results.ProjectionScores = make(map[string]float64)
	}
	if results.SignalConfidences == nil {
		results.SignalConfidences = make(map[string]float64)
	}

	orderedScores := topologicalScoreOrder(c.Config.Projections.Scores, c.Config.Projections.Mappings)

	mappingBySource := make(map[string][]config.ProjectionMapping, len(c.Config.Projections.Mappings))
	for _, mapping := range c.Config.Projections.Mappings {
		mappingBySource[mapping.Source] = append(mappingBySource[mapping.Source], mapping)
	}

	for _, score := range orderedScores {
		if results.missesInput(score) {
			results.leaveOutProjection(score.Name, mappingBySource[score.Name])
			continue
		}
		if projectionScoreHasFailedInput(score, results) {
			c.recordProjectionFailure(score.Name, mappingBySource[score.Name], results)
			continue
		}
		results.ProjectionScores[score.Name] = projectionScoreValue(score, results)

		for _, mapping := range mappingBySource[score.Name] {
			scoreValue := results.ProjectionScores[mapping.Source]
			applyProjectionMapping(mapping, scoreValue, results)
		}
	}

	results.ProjectionTrace = mergeProjectionTrace(results, c.Config.Projections)
	return results
}

// Unknown inputs cannot become numeric zeros: doing so could turn an unavailable
// risk detector into a low-risk band before the decision's on_unknown policy runs.
func (c *Classifier) recordProjectionFailure(name string, mappings []config.ProjectionMapping, results *SignalResults) {
	if results.SignalErrors == nil {
		results.SignalErrors = make(map[string]string)
	}
	scoreKey := signalConfidenceKey(config.SignalTypeProjection, name)
	if _, exists := results.SignalErrors[scoreKey]; !exists {
		results.SignalErrors[scoreKey] = "projection_input_failed"
		c.recordSignalError(config.SignalTypeProjection, name, "projection_input_failed")
	}
	delete(results.ProjectionScores, name)
	for _, mapping := range mappings {
		for _, output := range mapping.Outputs {
			key := signalConfidenceKey(config.SignalTypeProjection, output.Name)
			if _, exists := results.SignalErrors[key]; !exists {
				results.SignalErrors[key] = "projection_input_failed"
				c.recordSignalError(config.SignalTypeProjection, output.Name, "projection_input_failed")
			}
			delete(results.SignalConfidences, key)
		}
	}
}
