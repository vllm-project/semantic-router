package extproc

import (
	"context"
	"math"
	"sort"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/contextcompression"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/tokencount"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/turnselection"
)

const (
	turnSelectionCounterExact   = "tokenizer_exact"
	turnSelectionCounterProxy   = "tokenizer_proxy"
	turnSelectionCounterNeutral = "neutral_estimate"
)

// contextTurnSelection returns the enabled context plugin when it enables
// complete-turn history selection.
func contextTurnSelection(plugins []config.DecisionPlugin) *config.ContextPluginConfig {
	plugin := config.ContextPluginOf(plugins)
	if plugin == nil || !plugin.SelectsTurns() {
		return nil
	}
	return plugin
}

// contextShrinksPrompt reports whether any context transformation (turn
// selection or block compression) can shrink the prompt after routing.
func contextShrinksPrompt(plugins []config.DecisionPlugin) bool {
	return contextCompression(plugins) != nil || contextTurnSelection(plugins) != nil
}

// turnSelectionTargetModel resolves the canonical backend model whose context
// window and tokenizer govern selection budgeting, mapping selected LoRA
// adapters and unique ExternalModelIDs aliases to their configured ModelConfig
// entry when unambiguous.
func (r *OpenAIRouter) turnSelectionTargetModel(ctx *RequestContext, request *llmprotocol.Request) string {
	logical := ""
	if ctx != nil {
		logical = firstNonEmpty(ctx.VSRSelectedModel, ctx.PluginBackendModel, ctx.RequestModel)
	}
	if logical == "" && request != nil {
		logical = strings.TrimSpace(request.Model)
	}
	trimmed := strings.TrimSpace(logical)
	if trimmed == "" {
		return ""
	}
	resolved := trimmed
	if ctx != nil {
		resolved = strings.TrimSpace(ctx.backendModelForCandidate(trimmed))
		if resolved == trimmed && ctx.VSRSelectedDecision != nil {
			for _, ref := range ctx.VSRSelectedDecision.ModelRefs {
				if ref.LoRAName != "" && ref.LoRAName == trimmed && strings.TrimSpace(ref.Model) != "" {
					resolved = strings.TrimSpace(ref.Model)
					break
				}
			}
		}
	}
	if r != nil && r.Config != nil && r.Config.ModelConfig != nil {
		if _, ok := r.Config.ModelConfig[resolved]; ok {
			return resolved
		}
		canonical := ""
		matches := 0
		for name, params := range r.Config.ModelConfig {
			for _, externalID := range params.ExternalModelIDs {
				if externalID == resolved {
					canonical = name
					matches++
					break
				}
			}
		}
		if matches == 1 {
			return canonical
		}
	}
	return resolved
}

// tokenizerTurnCostEstimator snapshots immutable pre-selection token costs
// using the same model/proxy tokenizers as the context window check (#6354),
// with conservative provider-neutral fallback for media and missing tokenizers.
// Per-message costs are keyed by original MessageView.ID so upstream
// TransformReset removals never cause double-counting or stale indexing.
type tokenizerTurnCostEstimator struct {
	fixedOverhead int
	messageCosts  map[int]int
	source        string
	fallback      turnselection.ViewCostEstimator
}

func (e *tokenizerTurnCostEstimator) FixedOverheadTokens(_ string) (int, string) {
	return e.fixedOverhead, e.source
}

func (e *tokenizerTurnCostEstimator) MessageTokens(
	model string,
	message contextcompression.MessageView,
) (int, string) {
	if cost, ok := e.messageCosts[message.ID]; ok {
		return cost, e.source
	}
	return e.fallback.MessageTokens(model, message)
}

func (r *OpenAIRouter) newTurnSelectionCostEstimator(
	callCtx context.Context,
	ctx *RequestContext,
	request *llmprotocol.Request,
	backendModel string,
) (turnselection.TurnCostEstimator, contextCountKind) {
	if request == nil {
		return turnselection.ViewCostEstimator{}, ""
	}
	if callCtx == nil {
		callCtx = context.Background()
	}

	var tokenizer modelTokenizer
	if r != nil && r.Config != nil && ctx != nil {
		tokenizer = r.requestTokenizer(ctx, backendModel)
	}
	carriesMedia := requestCarriesMedia(request)

	if tokenizer.encoding == nil {
		return turnselection.NewSemanticCostEstimator(request, nil), ""
	}

	source := turnSelectionCounterProxy
	kind := tokenizer.kind
	if tokenizer.kind == contextCountExact {
		source = turnSelectionCounterExact
	}
	if carriesMedia {
		// Mirror #6354: no text tokenizer counts media, so report the
		// provider-neutral fallback source while bounding non-media messages
		// conservatively against both tokenizer and neutral estimates.
		source = turnSelectionCounterNeutral
		kind = ""
	}

	fixedReq := &llmprotocol.Request{
		Instructions: request.Instructions,
		Tools:        request.Tools,
		OutputFormat: request.OutputFormat,
	}
	fixedTokens := countTurnSelectionSlice(callCtx, tokenizer.encoding, fixedReq, true, carriesMedia)
	costs := make(map[int]int, len(request.Messages))
	for idx := range request.Messages {
		single := &llmprotocol.Request{Messages: request.Messages[idx : idx+1]}
		costs[idx] = countTurnSelectionSlice(callCtx, tokenizer.encoding, single, false, carriesMedia)
	}
	return &tokenizerTurnCostEstimator{
		fixedOverhead: fixedTokens,
		messageCosts:  costs,
		source:        source,
		fallback:      turnselection.ViewCostEstimator{},
	}, kind
}

func countTurnSelectionSlice(
	callCtx context.Context,
	encoding *tokencount.Encoding,
	slice *llmprotocol.Request,
	includeTemplateReserve bool,
	requestHasMedia bool,
) int {
	neutral := llmprotocol.EstimateInput(slice).Tokens
	if encoding == nil || requestCarriesMedia(slice) {
		return neutral
	}
	parts, reserve := promptParts(slice)
	if !includeTemplateReserve {
		reserve = max(0, reserve-contextTemplateReserve)
	}
	tokens, err := countPromptParts(callCtx, encoding, parts, reserve)
	if err != nil {
		return neutral
	}
	if requestHasMedia {
		return max(tokens, neutral)
	}
	return tokens
}

// turnSelectionModelBudget resolves the selected model's effective context
// capacity and output reserve for turn selection. When capacity derives from
// ModelConfig.ContextWindowSize, the context window check's margin band
// (r.contextMargin: exact margin only for exact model tokenizers, conservative
// proxy margin for proxy/media/neutral fallbacks) is deducted so selected
// prompts reliably clear final admission.
func (r *OpenAIRouter) turnSelectionModelBudget(
	ctx *RequestContext,
	request *llmprotocol.Request,
	backendModel string,
	tokenizerKind contextCountKind,
) turnselection.ModelBudget {
	requestedOutput := 0
	if request != nil && request.Sampling.MaxOutputTokens != nil && *request.Sampling.MaxOutputTokens > 0 {
		if *request.Sampling.MaxOutputTokens > int64(math.MaxInt) {
			requestedOutput = math.MaxInt
		} else {
			requestedOutput = int(*request.Sampling.MaxOutputTokens)
		}
	}

	modelWindow := 0
	modelMaxOutput := 0
	trimmedModel := strings.TrimSpace(backendModel)
	if r != nil && r.Config != nil && trimmedModel != "" {
		var decisionRefs []config.ModelRef
		if ctx != nil && ctx.VSRSelectedDecision != nil {
			decisionRefs = ctx.VSRSelectedDecision.ModelRefs
		}
		if params, ok := selection.CandidateModelParams(r.Config.ModelConfig, decisionRefs, trimmedModel); ok {
			modelWindow = params.ContextWindowSize
			modelMaxOutput = params.MaxOutputTokens
		}
	}

	safeWindow := modelWindow
	if safeWindow > 0 && r != nil && r.Config != nil {
		margin := r.contextMargin(tokenizerKind)
		safeWindow = max(0, int(float64(modelWindow)*(1.0-margin)))
	}

	// Guard against model catalog entries where max_output_tokens equals or
	// exceeds the safe context window: when the client did not send max_tokens
	// and reserve_output_tokens is auto, avoid collapsing available input to 0.
	safeMaxOutput := modelMaxOutput
	if safeWindow > 0 && safeMaxOutput >= safeWindow {
		safeMaxOutput = 0
	}

	return turnselection.ModelBudget{
		Model: trimmedModel,
		Capabilities: contextcompression.ModelContextCapabilities{
			ContextWindow:   safeWindow,
			MaxOutputTokens: safeMaxOutput,
			RequestedOutput: requestedOutput,
		},
	}
}

func (ctx *RequestContext) isTurnSelectionDeferred(model string) bool {
	if ctx == nil || len(ctx.turnSelectionDeferredModels) == 0 {
		return false
	}
	_, ok := ctx.turnSelectionDeferredModels[strings.TrimSpace(model)]
	return ok
}

func (ctx *RequestContext) markTurnSelectionDeferred(models ...string) {
	if ctx == nil {
		return
	}
	if ctx.turnSelectionDeferredModels == nil {
		ctx.turnSelectionDeferredModels = make(map[string]struct{}, len(models))
	}
	for _, model := range models {
		if trimmed := strings.TrimSpace(model); trimmed != "" {
			ctx.turnSelectionDeferredModels[trimmed] = struct{}{}
		}
	}
}

func (r *OpenAIRouter) decisionCanTrimHistory(ctx *RequestContext, decision *config.Decision) bool {
	if r == nil || ctx == nil || ctx.contextPreview || ctx.SemanticRequest == nil {
		return false
	}
	if len(ctx.SemanticRequest.Messages) <= 1 {
		return false
	}
	if contextTurnSelection(requestPlugins(r.Config, ctx)) != nil {
		return true
	}
	return decision != nil && contextTurnSelection(decision.Plugins) != nil
}

func turnSelectionModelRefKey(ref config.ModelRef) string {
	return strings.TrimSpace(ref.Model) + "\x00" + strings.TrimSpace(ref.LoRAName)
}

func (r *OpenAIRouter) turnSelectionCandidateWindow(decision *config.Decision, model string) int {
	if r == nil || r.Config == nil {
		return 0
	}
	var refs []config.ModelRef
	if decision != nil {
		refs = decision.ModelRefs
	}
	if params, ok := selection.CandidateModelParams(r.Config.ModelConfig, refs, strings.TrimSpace(model)); ok {
		return params.ContextWindowSize
	}
	return r.contextWindowSize(model)
}

// deferTurnSelectionCandidates keeps the widest-window capable candidate(s)
// that only fail pre-selection input budget when history turn selection is
// enabled and the current eligible pool has fewer than minimum capable
// candidates. Capability, wire codec, tool limits, known-limits metadata, and
// max_output_tokens checks still run with InputTokens=0 so incompatible wider
// models are never deferred ahead of capable trimmable candidates. Final
// provider-bound admission (#3704) remains authoritative after turn selection
// runs.
func (r *OpenAIRouter) deferTurnSelectionCandidates(
	ctx *RequestContext,
	refs []config.ModelRef,
	eligible []config.ModelRef,
	decision *config.Decision,
	request *llmprotocol.Request,
	requirements *config.CandidateRequirements,
	minimum int,
	decisionName string,
) ([]config.ModelRef, int) {
	if !r.decisionCanTrimHistory(ctx, decision) || len(refs) == 0 {
		return eligible, 0
	}
	if request == nil {
		var err error
		request, err = r.selectionCapabilityRequest(ctx)
		if err != nil || request == nil {
			return eligible, 0
		}
	}
	usable := 0
	if len(eligible) > 0 {
		capableEligible := make([]config.ModelRef, 0, len(eligible))
		for _, ref := range eligible {
			if r.candidateCapabilityMismatch(ctx, ref, request, decision, requirements, ctx.AutomaticCandidateDemands, contextReservesCounted(ctx)) == nil {
				capableEligible = append(capableEligible, ref)
			}
		}
		usable = distinctModelRefCount(capableEligible)
	}
	need := max(1, minimum) - usable
	if need <= 0 {
		return eligible, 0
	}
	var candidates []config.ModelRef
	for _, ref := range refs {
		if strings.TrimSpace(ref.Model) == "" || modelRefInEligibility(ref, eligible) {
			continue
		}
		if r.candidateCapabilityMismatchWithInputMode(ctx, ref, request, decision, requirements, ctx.AutomaticCandidateDemands, false, true) != nil {
			continue
		}
		candidates = append(candidates, ref)
	}
	if len(candidates) == 0 {
		return eligible, 0
	}
	sort.SliceStable(candidates, func(i, j int) bool {
		return r.turnSelectionCandidateWindow(decision, candidates[i].Model) > r.turnSelectionCandidateWindow(decision, candidates[j].Model)
	})
	kept := make(map[string]struct{}, need)
	cutoffWindow := 0
	for _, ref := range candidates {
		window := r.turnSelectionCandidateWindow(decision, ref.Model)
		if len(kept) >= need && window < cutoffWindow {
			break
		}
		if len(kept) < need {
			cutoffWindow = window
		}
		kept[turnSelectionModelRefKey(ref)] = struct{}{}
	}
	result := make([]config.ModelRef, 0, len(eligible)+len(kept))
	added := 0
	for _, ref := range refs {
		if modelRefInEligibility(ref, eligible) {
			result = append(result, ref)
			continue
		}
		if _, ok := kept[turnSelectionModelRefKey(ref)]; !ok {
			continue
		}
		ctx.markTurnSelectionDeferred(ref.Model)
		result = append(result, ref)
		added++
	}
	if added > 0 {
		logging.ComponentDebugEvent("extproc", "turn_selection_context_deferred", map[string]interface{}{
			"request_id": ctx.RequestID,
			"decision":   decisionName,
			"candidates": added,
		})
	}
	return result, added
}
