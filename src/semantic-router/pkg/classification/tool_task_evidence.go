package classification

import (
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// Show a bounded sample of this instruction's paired observations in issue
// order. Tool names and command text do not establish a workspace change.
func taskToolObservations(calls []*completedCall) []toolObservation {
	var observations []toolObservation
	for _, item := range calls {
		if !item.ambiguous && item.result != nil {
			observations = append(observations, item.view)
		}
	}
	return boundTaskObservations(observations, config.MaxSystemOneRecentToolCalls)
}

func boundTaskObservations(items []toolObservation, n int) []toolObservation {
	if n <= 0 {
		return nil
	}
	if len(items) <= n {
		return items
	}
	// Preserve both the start of this turn and the most recent results.
	head := max(1, n/3)
	if n == 1 {
		return items[len(items)-1:]
	}
	bounded := append([]toolObservation(nil), items[:head]...)
	return append(bounded, items[len(items)-(n-head):]...)
}

func (e *ToolEvidence) taskCalls(n int) []toolObservation {
	return boundTaskObservations(e.task, n)
}

func (e *ToolEvidence) taskContext(n int) string {
	return renderToolObservations(e.taskCalls(n))
}
