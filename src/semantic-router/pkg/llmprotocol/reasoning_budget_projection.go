package llmprotocol

// budgetLevels are the thinking budgets that agents make of the level a person chose,
// for a model of which they don't know that it takes a level: Pi, OpenClaw and OpenCode
// alike up to high, and for max 32768 tokens in OpenClaw and 31999 in OpenCode.
//
//	https://github.com/earendil-works/pi/blob/main/packages/ai/src/api/simple-options.ts
//	https://github.com/openclaw/openclaw/blob/main/packages/ai/src/providers/simple-options.ts
//	https://github.com/anomalyco/opencode/blob/dev/packages/ai/src/reasoning.ts
//	https://github.com/anomalyco/opencode/blob/dev/packages/core/src/variant.ts
var budgetLevels = []struct {
	effort string
	tokens int64
}{{"minimal", 1024}, {"low", 2048}, {"medium", 8192}, {"high", 16384}, {"max", 32768}}

// EffortOfBudget is the level whose thinking budget is the nearest, and of two the lower.
func EffortOfBudget(tokens int64) string {
	nearest := budgetLevels[0]
	for _, level := range budgetLevels[1:] {
		if tokens > (nearest.tokens+level.tokens)/2 {
			nearest = level
		}
	}
	return nearest.effort
}

// ProjectReasoningBudgetToEffort asks a model that takes efforts and no thinking budget
// for effort. An effort that the request has beside its budget stays.
func ProjectReasoningBudgetToEffort(request Request, target WireFormat, effort string) (Request, Diagnostics) {
	projected := withoutReasoningBudget(request)
	if target == AnthropicMessagesV1 {
		projected.ReasoningMode = ReasoningModeAdaptive // which is thinking by an effort
	}
	if EffortInForce(request) == "" {
		projected.ReasoningEffort = effort
	}
	return projected, budgetDiagnostic(request, target, DiagnosticApproximated, "the model takes an effort and no thinking budget")
}

// ProjectUnsupportedReasoningBudget removes the budget for a model that takes no
// effort either. The caller applies this only when the operator allows
// LossyFieldReasoningBudget and reports the diagnostic.
func ProjectUnsupportedReasoningBudget(request Request, target WireFormat) (Request, Diagnostics) {
	if request.ReasoningBudgetTokens == nil {
		return request, nil
	}
	return withoutReasoningBudget(request), budgetDiagnostic(request, target, DiagnosticDropped,
		"the model is not known to take a thinking budget or an effort, so it thinks by its default")
}

// withoutReasoningBudget leaves the rest of the reasoning as it is. Enabled is a mode
// only with a budget.
func withoutReasoningBudget(request Request) Request {
	request.ReasoningBudgetTokens = nil
	if request.ReasoningMode == ReasoningModeEnabled {
		request.ReasoningMode = ""
	}
	request.Generation++ // The source envelope still carries the budget.
	return request
}

func budgetDiagnostic(request Request, target WireFormat, action DiagnosticAction, reason string) Diagnostics {
	return Diagnostics{{Source: request.Trusted.SourceFormat, Target: target, Field: LossyFieldReasoningBudget, Action: action, Reason: reason}}
}
