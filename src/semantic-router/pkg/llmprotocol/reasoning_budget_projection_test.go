package llmprotocol

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// The levels that agents make their budgets of, and what stands between them.
func TestEffortOfBudget(t *testing.T) {
	for effort, budgets := range map[string][]int64{
		"minimal": {1, 1024, 1536},
		"low":     {1537, 2048, 4000, 4096, 5120},
		"medium":  {5121, 7168, 8192, 10000}, // high with 8192 output tokens in all, of which OpenClaw leaves 1024 to the answer
		"high":    {16000, 16384, 20000, 24576},
		"max":     {31999, 32768, 1 << 62},
	} {
		for _, budget := range budgets {
			require.Equal(t, effort, EffortOfBudget(budget), budget)
		}
	}
}

func TestProjectUnsupportedReasoningBudgetDropsOnlyTheBudget(t *testing.T) {
	budget := int64(1024)
	request := Request{
		ReasoningEffort:       "high",
		ReasoningBudgetTokens: &budget,
		ReasoningMode:         ReasoningModeEnabled,
		Trusted:               TrustedMetadata{SourceFormat: AnthropicMessagesV1},
	}
	projected, diagnostics := ProjectUnsupportedReasoningBudget(request, OpenAIChatV1)
	if projected.ReasoningBudgetTokens != nil || projected.ReasoningEffort != request.ReasoningEffort ||
		projected.ReasoningMode != "" || projected.Generation != request.Generation+1 ||
		request.ReasoningBudgetTokens == nil || *request.ReasoningBudgetTokens != budget {
		t.Fatalf("projected request = %+v, original = %+v", projected, request)
	}
	if len(diagnostics) != 1 || diagnostics[0] != (Diagnostic{
		Source: AnthropicMessagesV1, Target: OpenAIChatV1,
		Field: LossyFieldReasoningBudget, Action: DiagnosticDropped,
		Reason: "the model is not known to take a thinking budget or an effort, so it thinks by its default",
	}) {
		t.Fatalf("diagnostics = %+v", diagnostics)
	}

	for _, request := range []Request{{}, {ReasoningEffort: "high"}} {
		unchanged, diagnostics := ProjectUnsupportedReasoningBudget(request, OpenAIChatV1)
		if unchanged.ReasoningBudgetTokens != nil || unchanged.Generation != request.Generation || len(diagnostics) != 0 {
			t.Fatalf("budget-free request was projected: %+v %+v", unchanged, diagnostics)
		}
	}
}
