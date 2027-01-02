package classification

import (
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

func (c *Classifier) recordSignalExtraction(signalType, signalName string, latencySeconds float64) {
	metrics.RecordSignalExtraction(signalType, c.scopedSignalName(signalName), latencySeconds)
}

func (c *Classifier) recordSignalMatch(signalType, signalName string) {
	metrics.RecordSignalMatch(signalType, c.scopedSignalName(signalName))
}

func (c *Classifier) recordSignalError(signalType, signalName, reason string) {
	metrics.RecordSignalError(signalType, c.scopedSignalName(signalName), reason)
}

func (c *Classifier) recordSignalErrors(errors map[string]string) {
	for key, reason := range errors {
		signalType, signalName, ok := strings.Cut(key, ":")
		if !ok {
			signalType, signalName = key, ""
		}
		c.recordSignalError(signalType, signalName, reason)
	}
}

// recordSignalFailClosed logs a guard rule that matched without model
// evidence: its model did not read the whole input or gave no answer.
func (c *Classifier) recordSignalFailClosed(signalType, signalName, deployment, reason string) {
	logging.ComponentWarnEvent("classification", "signal_failed_closed", map[string]interface{}{
		"signal_type": signalType, "rule": c.scopedSignalName(signalName), "deployment": deployment, "reason": reason,
	})
}

func (c *Classifier) scopedSignalName(signalName string) string {
	if c == nil || c.Config == nil {
		return signalName
	}
	return config.RoutingNamespaceKey(c.Config.RoutingScope, signalName)
}
