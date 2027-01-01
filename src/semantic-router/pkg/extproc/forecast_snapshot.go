package extproc

import (
	"os"
	"strings"
	"sync"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/forecast"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection/lookuptable"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selectiontrace"
)

func (r *OpenAIRouter) refreshForecast(ctx *RequestContext, selectedModel string) {
	if ctx == nil {
		return
	}
	ctx.Forecast = forecast.Predict(r.forecastEvidence(ctx, selectedModel))
}

var (
	forecastModelMu   sync.Mutex
	forecastModel     *forecast.Model
	forecastModelPath string
	forecastModelSet  bool
)

func loadedForecastModel() *forecast.Model {
	path := os.Getenv("VLLM_SR_FORECAST_MODEL")
	forecastModelMu.Lock()
	defer forecastModelMu.Unlock()
	if forecastModelSet && path == forecastModelPath {
		return forecastModel
	}
	forecastModelSet = true
	forecastModelPath = path
	forecastModel = forecast.LoadModelFromEnv()
	return forecastModel
}

func forecastFromContext(ctx *RequestContext, selectedModel string) *forecast.Snapshot {
	if ctx == nil {
		return nil
	}
	if ctx.Forecast != nil {
		snap := ctx.Forecast.Clone()
		if tokens, apply := candidateOutputTokens(ctx.VSRSelectionTrace, selectedModel); tokens != nil {
			return snap.WithSelectedOutput(*tokens, apply)
		}
		return snap
	}
	return forecast.Predict(forecastEvidenceFromContext(ctx, selectedModel, nil, 3, 3))
}

func (r *OpenAIRouter) forecastEvidence(ctx *RequestContext, selectedModel string) forecast.Evidence {
	minSamples := 3
	defaultTurns := 3
	if r != nil && r.Config != nil {
		defaultTurns = r.Config.RouterLearning.Protection.Tuning.CacheEconomics.EffectiveConfig().DefaultRemainingTurns
	}
	var table lookuptable.LookupTable
	if r != nil {
		table = r.LookupTable
	}
	return forecastEvidenceFromContext(ctx, selectedModel, table, minSamples, defaultTurns)
}

func forecastEvidenceFromContext(
	ctx *RequestContext,
	selectedModel string,
	table lookuptable.LookupTable,
	minSamples int,
	defaultTurns int,
) forecast.Evidence {
	in := forecast.Evidence{
		Scope:                 forecastScope(ctx),
		InputTokens:           ctx.VSRContextTokenCount,
		TurnIndex:             ctx.TurnIndex,
		DefaultRemainingTurns: defaultTurns,
		Model:                 loadedForecastModel(),
		ModelName:             selectedModel,
		RequestClass:          forecastScope(ctx),
	}
	if ctx.VSRSelectedDecision != nil && ctx.VSRSelectedDecision.Algorithm != nil &&
		ctx.VSRSelectedDecision.Algorithm.MultiFactor != nil {
		in.ConfiguredOutputTokens = ctx.VSRSelectedDecision.Algorithm.MultiFactor.ExpectedOutputTokens
	}
	if tokens, apply := candidateOutputTokens(ctx.VSRSelectionTrace, selectedModel); tokens != nil {
		in.CandidateOutputTokens = tokens
		in.CandidateEstimatesApply = apply
	}
	if total, atTurn, totalOK, atTurnOK := remainingTurnPriors(ctx, table, minSamples); totalOK || atTurnOK {
		if totalOK {
			in.RemainingTurnTotal = &total
			in.RemainingTurnTotalOK = true
		}
		if atTurnOK {
			in.RemainingTurnsAtTurn = &atTurn
			in.RemainingTurnsAtTurnOK = true
		}
	}
	in.InstructionRequests, in.InstructionOutputs, in.SpentInstructionRequests = sessionInstructionHistory(ctx)
	if ctx.routingMemory != nil {
		in.SessionPolicyApply = ctx.routingMemory.policy.Mode == config.DecisionAdaptationModeApply ||
			ctx.routingMemory.policy.Mode == "apply"
	}
	fillForecastRequestFeatures(ctx, &in)
	return in
}

func fillForecastRequestFeatures(ctx *RequestContext, in *forecast.Evidence) {
	if ctx == nil || in == nil {
		return
	}
	in.Harness = requestHarness(ctx)
	in.TurnKind = ctx.turnKind()
	in.InToolLoop = in.TurnKind == headers.TurnKindTool || in.SpentInstructionRequests > 0
	in.ReasoningEffort = ctx.clientReasoningEffort
	if ctx.SemanticRequest != nil && ctx.SemanticRequest.ReasoningEffort != "" {
		in.ReasoningEffort = ctx.SemanticRequest.ReasoningEffort
	} else if in.ReasoningEffort == "" {
		in.ReasoningEffort = ctx.dispatchReasoningEffort
	}
	if ctx.UserContent != "" {
		in.UserLen = float64(len(ctx.UserContent))
		in.TextLen = in.UserLen
	}
	req := ctx.SemanticRequest
	if req == nil {
		return
	}
	in.NMessages = len(req.Messages)
	in.NOfferedTools = len(req.Tools)
	var promptChars, textLen, lastLen, lastToolChars float64
	nUser, nToolResults, nTrace := 0, 0, 0
	lastTool := ""
	for _, message := range req.Messages {
		text := forecastMessageText(message)
		promptChars += float64(len(text))
		textLen += float64(len(text))
		lastLen = float64(len(text))
		if message.Role == llmprotocol.RoleUser && !message.WithToolResults && !message.ToolResultMedia {
			nUser++
			if text != "" {
				in.UserLen = float64(len(text))
			}
		}
		if message.Role == llmprotocol.RoleAssistant {
			nTrace++
		}
		for _, content := range message.Content {
			if content.Kind == llmprotocol.ContentToolCall && content.ToolCall != nil {
				lastTool = content.ToolCall.Name
				nTrace++
			}
			if content.Kind == llmprotocol.ContentToolResult && content.ToolResult != nil {
				nToolResults++
				lastToolChars = float64(len(forecastToolResultText(*content.ToolResult)))
			}
		}
	}
	in.PromptChars = promptChars
	in.TextLen = textLen
	in.LastLen = lastLen
	in.NUserMessages = nUser
	in.NToolResults = nToolResults
	in.LastToolName = lastTool
	in.LastToolChars = lastToolChars
	in.NTraceSteps = nTrace
}

func forecastMessageText(message llmprotocol.Message) string {
	var b strings.Builder
	for _, content := range message.Content {
		if content.Text != "" {
			b.WriteString(content.Text)
		}
		if content.ToolResult != nil {
			b.WriteString(forecastToolResultText(*content.ToolResult))
		}
	}
	return b.String()
}

func forecastToolResultText(result llmprotocol.ToolResult) string {
	var b strings.Builder
	for _, content := range result.Content {
		if content.Text != "" {
			b.WriteString(content.Text)
		}
	}
	return b.String()
}

func forecastScope(ctx *RequestContext) string {
	if ctx.requestAgentID() != "" {
		return forecast.ScopeSubagent
	}
	if ctx.SessionID != "" || ctx.VSRLearningSessionID != "" {
		return forecast.ScopeMain
	}
	return forecast.ScopeRequest
}

func candidateOutputTokens(trace *selectiontrace.MultiFactorObjective, selectedModel string) (*int, bool) {
	if trace == nil || trace.Estimates == nil {
		return nil, false
	}
	for _, candidate := range trace.Estimates.Candidates {
		if candidate.Candidate.Model != selectedModel || candidate.ExpectedOutputTokens == nil {
			continue
		}
		tokens := *candidate.ExpectedOutputTokens
		return &tokens, trace.Estimates.Applied
	}
	return nil, false
}

func remainingTurnPriors(ctx *RequestContext, table lookuptable.LookupTable, minSamples int) (float64, float64, bool, bool) {
	if table == nil || ctx == nil {
		return 0, 0, false, false
	}
	recipe := ctx.Routing.RecipeName()
	for _, family := range []string{ctx.VSRSelectedCategory, ctx.VSRSelectedDecisionName} {
		if family == "" {
			continue
		}
		scoped := config.RoutingNamespaceKey(recipe, family)
		total, totalOK := acceptedRemainingTurnEntry(table, lookuptable.RemainingTurnPriorKey(scoped), minSamples)
		atTurn, atTurnOK := acceptedRemainingTurnEntry(table, lookuptable.RemainingTurnPriorAtTurnKey(scoped, ctx.TurnIndex), minSamples)
		if totalOK || atTurnOK {
			return total, atTurn, totalOK, atTurnOK
		}
	}
	return 0, 0, false, false
}

func acceptedRemainingTurnEntry(table lookuptable.LookupTable, key lookuptable.Key, minSamples int) (float64, bool) {
	entry, ok := table.Get(key)
	if !ok {
		return 0, false
	}
	if entry.Source == lookuptable.SourceReplayDerived && entry.SampleCount < minSamples {
		return 0, false
	}
	value := entry.Value
	if value < 0 {
		value = 0
	}
	return value, true
}

func sessionInstructionHistory(ctx *RequestContext) ([]int, []int, int) {
	if ctx == nil || ctx.routingMemory == nil || ctx.routingMemory.memory == nil {
		return nil, nil, 0
	}
	records := ctx.routingMemory.memory.Records
	spent := 0
	if ctx.routingMemory.instruction == "" && len(records) > 0 {
		spent = records[len(records)-1].Requests
		records = records[:len(records)-1]
	}
	requests := make([]int, 0, len(records))
	outputs := make([]int, 0, len(records))
	for _, record := range records {
		requests = append(requests, record.Requests)
		outputs = append(outputs, record.OutputTokens)
	}
	return requests, outputs, spent
}
