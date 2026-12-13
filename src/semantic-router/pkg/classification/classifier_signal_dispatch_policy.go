package classification

import (
	"context"
	"sync"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func (c *Classifier) buildPolicySignalDispatchers(
	results *SignalResults,
	mu *sync.Mutex,
	textForSignal func(string) string,
	priorUserMessages []string,
	toolResultTexts []string,
	toolResultsIncomplete bool,
	convFacts ConversationFacts,
	requestFacts RequestFacts,
	usedSignals map[string]bool,
) []signalDispatch {
	return []signalDispatch{
		{
			config.SignalTypeConversation, "Conversation",
			func(context.Context) {
				c.evaluateConversationSignal(
					results,
					mu,
					c.withToolProgress(convFacts, requestFacts, usedSignals),
					usedSignals,
				)
			},
		},
		{
			config.SignalTypeMetadata, "Metadata",
			func(context.Context) { c.evaluateMetadataSignal(results, mu, requestFacts, usedSignals) },
		},
		{
			config.SignalTypeInputModality, "InputModality",
			func(context.Context) { c.evaluateInputModalitySignal(results, mu, requestFacts, usedSignals) },
		},
		{
			config.SignalTypeAgent, "Agent",
			func(context.Context) { c.evaluateAgentSignal(results, mu, requestFacts, usedSignals) },
		},
		{
			config.SignalTypeSystemOne, "SystemOne",
			func(ctx context.Context) {
				c.evaluateSystemOneSignals(ctx, results, mu, systemOneReading{
					request: textForSignal(systemOneQuestionText), history: priorUserMessages, turns: requestFacts.Turns,
					toolEvidence: requestFacts.ToolEvidence,
					toolResults:  toolResultTexts, toolResultsIncomplete: toolResultsIncomplete, images: requestFacts.Images, videos: requestFacts.Videos,
					sessionMemory: requestFacts.SessionMemory,
				}, usedSignals)
			},
		},
	}
}

func (c *Classifier) withToolProgress(facts ConversationFacts, request RequestFacts, used map[string]bool) ConversationFacts {
	for _, rule := range c.Config.ConversationRules {
		if !signalRuleUsed(used, config.SignalTypeConversation, rule.Name) {
			continue
		}
		switch rule.Feature.Source.Type {
		case "repeated_tool_read", "unresolved_test_failure", "recent_tool_error", "tool_evidence_incomplete", "completed_tool_call", "tool_argument_repair", "tool_repair_failure", "tool_failure_recovered", "tool_failure_review":
			if request.ToolEvidence == nil {
				facts.ToolProgress.Incomplete = true
			} else if evidence := request.ToolEvidence(); evidence != nil {
				facts.ToolProgress = evidence.Progress()
			} else {
				facts.ToolProgress.Incomplete = true
			}
			return facts
		}
	}
	return facts
}
