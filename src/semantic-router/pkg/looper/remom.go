package looper

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"regexp"
	"sort"
	"strings"
	"text/template"
	"time"

	"github.com/openai/openai-go"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
)

// ReMoMLooper implements the ReMoM (Reasoning for Mixture of Models) algorithm
// This algorithm performs multi-round parallel reasoning with intelligent synthesis
// Inspired by PaCoRe (arXiv:2601.05593) but extended to support mixture of models
type ReMoMLooper struct {
	*BaseLooper
}

const (
	remomDistributionWeighted   = "weighted"
	remomDistributionEqual      = "equal"
	remomDistributionRoundRobin = "round_robin"
	remomDistributionFirstOnly  = "first_only"
)

// NewReMoMLooper creates a new ReMoM looper
func NewReMoMLooper(cfg *config.LooperConfig) *ReMoMLooper {
	return newReMoMLooper(cfg, ownClient(NewClient(cfg)))
}

func newReMoMLooper(cfg *config.LooperConfig, binding clientBinding) *ReMoMLooper {
	return &ReMoMLooper{
		BaseLooper: newBaseLooper(cfg, binding),
	}
}

// getDefaultReMoMConfig returns default configuration
func getDefaultReMoMConfig() *config.ReMoMAlgorithmConfig {
	return &config.ReMoMAlgorithmConfig{
		BreadthSchedule:              []int{4},
		ModelDistribution:            remomDistributionWeighted,
		Temperature:                  1.0,
		IncludeReasoning:             false,
		CompactionStrategy:           "full",
		CompactionTokens:             1000,
		ShuffleSeed:                  42,
		IncludeIntermediateResponses: true,
	}
}

// ModelCall represents a single model call with its configuration
type ModelCall struct {
	Model    string
	LoRAName string
}

// remomParallelResult is one completed parallel model call in a ReMoM round.
type remomParallelResult struct {
	resp  *ModelResponse
	err   error
	index int
}

func remomParallelMaxConcurrent(numCalls, maxFromCfg int) int {
	if maxFromCfg > 0 && maxFromCfg < numCalls {
		return maxFromCfg
	}
	return numCalls
}

func remomParallelMinSuccessful(numCalls, minFromCfg int) int {
	if minFromCfg > 0 && minFromCfg < numCalls {
		return minFromCfg
	}
	return numCalls
}

// remomRunOneParallelCall performs a single gated CallModel for ReMoM parallel rounds.
func (l *ReMoMLooper) remomRunOneParallelCall(
	ctx context.Context,
	idx, numCalls int,
	mc ModelCall,
	req *Request,
	messages *openai.ChatCompletionNewParams,
	cfg *config.ReMoMAlgorithmConfig,
	sem chan struct{},
) remomParallelResult {
	modelName := mc.Model
	if mc.LoRAName != "" {
		modelName = mc.LoRAName
	}

	logging.Infof("[ReMoM] Goroutine %d/%d started for model %s", idx+1, numCalls, modelName)

	select {
	case sem <- struct{}{}:
	case <-ctx.Done():
		return remomParallelResult{err: ctx.Err(), index: idx}
	}
	defer func() { <-sem }()

	msgCopy := prepareReMoMModelRequest(messages, cfg)

	startTime := time.Now()
	resp, err := l.dispatchModel(
		ctx,
		req,
		msgCopy,
		ModelTarget{Name: modelName, AccessKey: accessKeyForModel(req, modelName)},
		CallOptions{DecisionName: req.DecisionName, Iteration: idx + 1},
	)
	elapsed := time.Since(startTime)

	if err != nil {
		logging.Warnf("[ReMoM] Goroutine %d/%d failed for model %s after %v: %v", idx+1, numCalls, modelName, elapsed, err)
	} else {
		logging.Infof("[ReMoM] Goroutine %d/%d completed for model %s in %v", idx+1, numCalls, modelName, elapsed)
	}

	return remomParallelResult{resp: resp, err: err, index: idx}
}

func prepareReMoMModelRequest(
	messages *openai.ChatCompletionNewParams,
	cfg *config.ReMoMAlgorithmConfig,
) *openai.ChatCompletionNewParams {
	msgCopy := toolFreeLooperRequest(messages)
	if cfg.Temperature > 0 {
		msgCopy.Temperature = openai.Float(cfg.Temperature)
	}
	if cfg.MaxCompletionTokens != nil {
		// Algorithm policy takes precedence over caller token fields. Clear the
		// deprecated field so upstreams never receive conflicting limits.
		msgCopy.MaxTokens = (openai.ChatCompletionNewParams{}).MaxTokens
		msgCopy.MaxCompletionTokens = openai.Int(int64(*cfg.MaxCompletionTokens))
	}
	return msgCopy
}

func collectRemomParallelResults(
	ctx context.Context,
	numCalls int,
	minSuccessful int,
	results <-chan remomParallelResult,
	onError string,
) ([]*ModelResponse, error) {
	collector := newRemomResultCollector(numCalls, minSuccessful, onError)

	for completed := 0; completed < numCalls; completed++ {
		select {
		case res := <-results:
			responses, err, done := collector.handleResult(res)
			if done {
				return responses, err
			}
		case <-ctx.Done():
			return collector.handleContextDone(ctx.Err())
		}
	}
	return collector.finalize()
}

type remomResultCollector struct {
	numCalls      int
	minSuccessful int
	onError       string
	responses     []*ModelResponse
	usableCount   int
	errs          []error
}

func newRemomResultCollector(numCalls int, minSuccessful int, onError string) *remomResultCollector {
	return &remomResultCollector{
		numCalls:      numCalls,
		minSuccessful: minSuccessful,
		onError:       onError,
	}
}

// remomOnError is the decision's on_error: skip unless set.
func remomOnError(req *Request) string {
	if req.Algorithm != nil && req.Algorithm.OnError != "" {
		return req.Algorithm.OnError
	}
	return config.ReMoMOnErrorSkip
}

func (c *remomResultCollector) handleResult(res remomParallelResult) ([]*ModelResponse, error, bool) {
	if res.err != nil {
		c.errs = append(c.errs, res.err)
		if c.onError == config.ReMoMOnErrorFail {
			return c.responses, fmt.Errorf("model call %d failed: %w", res.index, res.err), true
		}
		return nil, nil, false
	}
	if res.resp == nil {
		err := fmt.Errorf("model call %d returned a nil response", res.index)
		c.errs = append(c.errs, err)
		if c.onError == config.ReMoMOnErrorFail {
			return c.responses, err, true
		}
		return nil, nil, false
	}
	c.responses = append(c.responses, res.resp)
	if !isUsableReMoMResponse(res.resp) {
		err := fmt.Errorf("model call %d returned no usable content or reasoning", res.index)
		c.errs = append(c.errs, err)
		if c.onError == config.ReMoMOnErrorFail {
			return c.responses, err, true
		}
		return nil, nil, false
	}
	c.usableCount++
	if c.usableCount < c.minSuccessful {
		return nil, nil, false
	}
	if c.usableCount < c.numCalls {
		logging.Infof("[ReMoM] Quorum reached with %d/%d usable responses", c.usableCount, c.numCalls)
	}
	return c.responses, nil, true
}

func (c *remomResultCollector) handleContextDone(err error) ([]*ModelResponse, error) {
	return c.responses, err
}

func (c *remomResultCollector) finalize() ([]*ModelResponse, error) {
	if c.usableCount == 0 {
		return c.responses, fmt.Errorf("all %d model calls failed or returned no usable response: %w", c.numCalls, errors.Join(c.errs...))
	}
	logging.Infof("[ReMoM] Collected %d/%d usable responses", c.usableCount, c.numCalls)
	return c.responses, nil
}

// ReferenceResponse represents a response used as reference in synthesis
type ReferenceResponse struct {
	Content   string
	Reasoning string
	Model     string
}

// SynthesisData contains data for template rendering
type SynthesisData struct {
	OriginalContent    string
	ReferenceResponses []ReferenceResponse
}

// RoundResponse represents responses from a single round (for visualization)
type RoundResponse struct {
	Round     int                `json:"round"`
	Breadth   int                `json:"breadth"`
	Responses []IntermediateResp `json:"responses"`
}

// IntermediateResp represents a single intermediate response
type IntermediateResp struct {
	Model            string `json:"model"`
	Content          string `json:"content"`
	Reasoning        string `json:"reasoning,omitempty"`
	CompactedContent string `json:"compacted_content,omitempty"`
	TokenCount       int    `json:"token_count,omitempty"`
	// Usage is the backend-reported usage for this response. It is carried so
	// the next round's synthesis prompt compacts at the same observed
	// bytes-per-token ratio as CompactedContent; it is not part of the
	// published intermediate-response payload.
	Usage TokenUsage `json:"-"`
	// FinishReason is the backend finish_reason, served with the response
	// when it is the final one.
	FinishReason string `json:"-"`
}

// Default synthesis templates
const defaultSynthesisTemplate = `You are given a problem and a list of reference responses. Your job is to analyze these references and provide your own response.

Original Problem:
{{.OriginalContent}}

Reference Responses:
{{range $i, $resp := .ReferenceResponses}}
Reference {{add $i 1}}{{if $resp.Model}} ({{$resp.Model}}){{end}}:
{{$resp.Content}}
{{end}}

Now, based on the original problem and reference responses above, please provide your own comprehensive solution.`

const defaultSynthesisTemplateWithReasoning = `You are given a problem and a list of reference responses with their reasoning processes. Your job is to analyze these reasoning processes and provide your own response.

Original Problem:
{{.OriginalContent}}

Reference Responses:
{{range $i, $resp := .ReferenceResponses}}
Reference {{add $i 1}}{{if $resp.Model}} ({{$resp.Model}}){{end}}:
{{if $resp.Reasoning}}
Reasoning:
{{$resp.Reasoning}}

Answer:
{{end}}
{{$resp.Content}}
{{end}}

Now, analyze these reasoning processes and reference responses, then provide your own comprehensive solution with clear reasoning.`

type remomScheduleResult struct {
	allRoundResponses []RoundResponse
	modelsUsed        map[string]bool
	totalIterations   int
	usage             TokenUsage
	completedFinal    bool
	currentMessages   *openai.ChatCompletionNewParams
}

type remomRoundExecution struct {
	round              RoundResponse
	usableResponses    []*ModelResponse
	attemptedResponses []*ModelResponse
}

// Execute implements the Looper interface for ReMoM
func (l *ReMoMLooper) Execute(ctx context.Context, req *Request) (*Response, error) {
	var cfg *config.ReMoMAlgorithmConfig
	if req.Algorithm != nil && req.Algorithm.ReMoM != nil {
		cfg = req.Algorithm.ReMoM
	} else {
		cfg = getDefaultReMoMConfig()
	}

	// This buffered execution path needs complete responses across every round.
	// Eligible streaming requests use PrepareStreamingSynthesis instead, which
	// buffers candidate rounds and leaves the final call for native dispatch.
	if len(req.ModelRefs) == 0 {
		return nil, fmt.Errorf("no models configured")
	}
	if len(cfg.BreadthSchedule) == 0 {
		return nil, fmt.Errorf("breadth_schedule cannot be empty")
	}
	if err := config.ValidateReMoMAlgorithmConfig(cfg); err != nil {
		return nil, fmt.Errorf("invalid remom configuration: %w", err)
	}

	schedule := append([]int{}, cfg.BreadthSchedule...)
	schedule = append(schedule, 1)
	originalContent := extractOriginalContent(req.OriginalRequest)
	originalWithOutputContract := requestTextWithOutputContract(originalContent, req.OriginalRequest, req.OutputContract)

	result, err := l.runReMoMSchedule(ctx, req, cfg, schedule, originalWithOutputContract, true)
	if err != nil {
		return nil, newReMoMPartialExecutionError(err, result)
	}

	return l.formatReMoMScheduleResult(req, cfg, result)
}

func (l *ReMoMLooper) formatReMoMScheduleResult(
	req *Request,
	cfg *config.ReMoMAlgorithmConfig,
	result *remomScheduleResult,
) (*Response, error) {
	finalResponse, err := selectReMoMFinalResponse(result.allRoundResponses, result.completedFinal)
	if err != nil {
		return nil, err
	}
	finalModelResp := &ModelResponse{
		Content:          finalResponse.Content,
		ReasoningContent: finalResponse.Reasoning,
		Model:            finalResponse.Model,
	}
	candidateResponses := remomRoundResponsesToModelResponses(result.allRoundResponses)
	applyJSONActionOutputContract(
		req.OutputContractSpec,
		finalModelResp,
		candidateResponses,
	)
	applyReferenceSelectionOutputContract(
		req.OutputContractSpec,
		finalModelResp,
		candidateResponses,
	)
	applyFinalOutputContract(req.OutputContractSpec, finalModelResp)
	finalResponse.Content = finalModelResp.Content
	if strings.TrimSpace(finalResponse.Content) == "" {
		return nil, fmt.Errorf("remom produced no assistant content")
	}
	modelsUsedSlice := make([]string, 0, len(result.modelsUsed))
	for model := range result.modelsUsed {
		modelsUsedSlice = append(modelsUsedSlice, model)
	}

	if req.IsStreaming {
		return l.formatReMoMStreamingResponse(finalResponse, result.allRoundResponses, modelsUsedSlice, result.totalIterations, result.usage, cfg)
	}
	return l.formatReMoMJSONResponse(finalResponse, result.allRoundResponses, modelsUsedSlice, result.totalIterations, result.usage, cfg)
}

func (l *ReMoMLooper) runReMoMSchedule(
	ctx context.Context,
	req *Request,
	cfg *config.ReMoMAlgorithmConfig,
	schedule []int,
	originalWithOutputContract string,
	includesFinalRound bool,
) (*remomScheduleResult, error) {
	var allRoundResponses []RoundResponse
	modelsUsed := make(map[string]bool)
	totalIterations := 0
	var usage TokenUsage
	currentMessages := cloneMessages(req.OriginalRequest)
	if requestsJSONAction(req.OutputContractSpec) {
		currentMessages = replaceLastMessage(currentMessages, originalWithOutputContract)
	}

	for roundIdx, numCalls := range schedule {
		logging.Infof("[ReMoM] Round %d/%d: %d parallel calls", roundIdx+1, len(schedule), numCalls)

		updatedMessages, err := l.prepareReMoMRoundMessages(cfg, originalWithOutputContract, roundIdx, allRoundResponses, currentMessages)
		if err != nil {
			return newReMoMScheduleResult(
				allRoundResponses, modelsUsed, totalIterations, usage, false, currentMessages,
			), err
		}
		currentMessages = updatedMessages

		isFinalRound := includesFinalRound && roundIdx == len(schedule)-1
		roundExecution, err := l.executeReMoMRound(ctx, req, cfg, roundIdx, numCalls, currentMessages, isFinalRound)
		usage = usage.Add(roundExecution.attemptedResponses...)
		totalIterations += len(roundExecution.attemptedResponses)
		trackReMoMModelsUsed(modelsUsed, roundExecution.attemptedResponses)
		// Caller cancellation is terminal even when on_error: skip kept a usable
		// response from another call in the same breadth round. The round timeout
		// uses a child context, so checking the caller context here does not turn an
		// internal timeout into a terminal request cancellation.
		if ctxErr := ctx.Err(); ctxErr != nil {
			return newReMoMScheduleResult(
				allRoundResponses, modelsUsed, totalIterations, usage, false, currentMessages,
			), ctxErr
		}
		if err != nil {
			if canFallbackToPreviousReMoMRound(remomOnError(req), allRoundResponses) {
				logging.Warnf("[ReMoM] Round %d failed; using previous round responses as fallback: %v", roundIdx+1, err)
				break
			}
			return newReMoMScheduleResult(
				allRoundResponses, modelsUsed, totalIterations, usage, false, currentMessages,
			), err
		}

		allRoundResponses = append(allRoundResponses, roundExecution.round)
		logging.Infof("[ReMoM] Round %d completed: %d usable responses", roundIdx+1, len(roundExecution.usableResponses))
	}

	return newReMoMScheduleResult(
		allRoundResponses,
		modelsUsed,
		totalIterations,
		usage,
		includesFinalRound && len(allRoundResponses) == len(schedule),
		currentMessages,
	), nil
}

func newReMoMScheduleResult(
	allRoundResponses []RoundResponse,
	modelsUsed map[string]bool,
	totalIterations int,
	usage TokenUsage,
	completedFinal bool,
	currentMessages *openai.ChatCompletionNewParams,
) *remomScheduleResult {
	return &remomScheduleResult{
		allRoundResponses: allRoundResponses,
		modelsUsed:        modelsUsed,
		totalIterations:   totalIterations,
		usage:             usage,
		completedFinal:    completedFinal,
		currentMessages:   currentMessages,
	}
}

func canFallbackToPreviousReMoMRound(onError string, allRoundResponses []RoundResponse) bool {
	if onError == config.ReMoMOnErrorFail || len(allRoundResponses) == 0 {
		return false
	}
	lastRound := allRoundResponses[len(allRoundResponses)-1]
	return len(lastRound.Responses) > 0
}

func (l *ReMoMLooper) prepareReMoMRoundMessages(
	cfg *config.ReMoMAlgorithmConfig,
	originalContent string,
	roundIdx int,
	allRoundResponses []RoundResponse,
	currentMessages *openai.ChatCompletionNewParams,
) (*openai.ChatCompletionNewParams, error) {
	if roundIdx == 0 {
		return currentMessages, nil
	}

	prevRound := allRoundResponses[roundIdx-1]
	prevResponses := intermediateResponsesToModelResponses(prevRound.Responses)
	synthesisPrompt, err := l.buildSynthesisPrompt(cfg, originalContent, prevResponses)
	if err != nil {
		return nil, fmt.Errorf("failed to build synthesis prompt for round %d: %w", roundIdx+1, err)
	}
	return replaceLastMessage(currentMessages, synthesisPrompt), nil
}

func intermediateResponsesToModelResponses(responses []IntermediateResp) []*ModelResponse {
	prevResponses := make([]*ModelResponse, 0, len(responses))
	for _, ir := range responses {
		prevResponses = append(prevResponses, &ModelResponse{
			Content:          ir.Content,
			ReasoningContent: ir.Reasoning,
			Model:            ir.Model,
			Usage:            ir.Usage,
		})
	}
	return prevResponses
}

func remomRoundResponsesToModelResponses(rounds []RoundResponse) []*ModelResponse {
	var responses []*ModelResponse
	for _, round := range rounds {
		responses = append(responses, intermediateResponsesToModelResponses(round.Responses)...)
	}
	return responses
}

func (l *ReMoMLooper) executeReMoMRound(
	ctx context.Context,
	req *Request,
	cfg *config.ReMoMAlgorithmConfig,
	roundIdx, numCalls int,
	currentMessages *openai.ChatCompletionNewParams,
	isFinalRound bool,
) (remomRoundExecution, error) {
	var execution remomRoundExecution
	modelCalls := l.distributeCallsToModels(cfg, numCalls, req.ModelRefs)
	if isFinalRound {
		modelCalls = remomFinalRoundModelCalls(cfg, modelCalls, req.ModelRefs)
	}
	responses, err := l.executeParallelCalls(ctx, req, cfg, modelCalls, currentMessages)
	execution.attemptedResponses = responses
	if err != nil {
		if remomOnError(req) == config.ReMoMOnErrorFail {
			return execution, fmt.Errorf("round %d failed: %w", roundIdx+1, err)
		}
		logging.Warnf("[ReMoM] Round %d had errors but continuing (on_error=skip)", roundIdx+1)
	}
	if len(responses) == 0 {
		return execution, fmt.Errorf("round %d: all model calls failed: %w", roundIdx+1, err)
	}

	responses = usableReMoMResponses(responses)
	if len(responses) == 0 {
		return execution, fmt.Errorf("round %d: model calls returned no usable content or reasoning", roundIdx+1)
	}
	responses = l.sortAndShuffle(cfg, responses)
	execution.usableResponses = responses
	execution.round = l.buildReMoMRoundResponse(cfg, roundIdx+1, numCalls, responses)
	return execution, nil
}

func remomFinalRoundModelCalls(cfg *config.ReMoMAlgorithmConfig, defaultCalls []ModelCall, modelRefs []config.ModelRef) []ModelCall {
	if cfg == nil || strings.TrimSpace(cfg.SynthesisModel) == "" {
		return defaultCalls
	}
	synthesisModel := strings.TrimSpace(cfg.SynthesisModel)
	for _, ref := range modelRefs {
		if ref.Model == synthesisModel {
			return []ModelCall{{
				Model:    ref.Model,
				LoRAName: ref.LoRAName,
			}}
		}
	}
	return []ModelCall{{Model: synthesisModel}}
}

func (l *ReMoMLooper) buildReMoMRoundResponse(
	cfg *config.ReMoMAlgorithmConfig,
	round, breadth int,
	responses []*ModelResponse,
) RoundResponse {
	roundResp := RoundResponse{Round: round, Breadth: breadth}
	maxResponses := len(responses)
	if cfg.MaxResponsesPerRound > 0 && cfg.MaxResponsesPerRound < maxResponses {
		maxResponses = cfg.MaxResponsesPerRound
	}
	for i := 0; i < maxResponses; i++ {
		resp := responses[i]
		synthesisText := reMoMSynthesisText(resp)
		bytesPerToken := reMoMBytesPerToken(resp)
		roundResp.Responses = append(roundResp.Responses, IntermediateResp{
			Model:            resp.Model,
			Content:          resp.Content,
			Reasoning:        resp.ReasoningContent,
			CompactedContent: l.compactResponse(cfg, synthesisText, bytesPerToken),
			TokenCount:       estimateTokens(synthesisText, bytesPerToken),
			Usage:            resp.Usage,
			FinishReason:     backendFinishReason(resp),
		})
	}
	return roundResp
}

func trackReMoMModelsUsed(modelsUsed map[string]bool, responses []*ModelResponse) {
	for _, resp := range responses {
		modelsUsed[resp.Model] = true
	}
}

// executeParallelCalls executes model calls in parallel with concurrency control.
func (l *ReMoMLooper) executeParallelCalls(
	ctx context.Context,
	req *Request,
	cfg *config.ReMoMAlgorithmConfig,
	modelCalls []ModelCall,
	messages *openai.ChatCompletionNewParams,
) ([]*ModelResponse, error) {
	numCalls := len(modelCalls)
	maxConcurrent := remomParallelMaxConcurrent(numCalls, cfg.MaxConcurrent)
	minSuccessful := remomParallelMinSuccessful(numCalls, cfg.MinSuccessfulResponses)
	var roundCtx context.Context
	var cancel context.CancelFunc
	if cfg.RoundTimeoutSeconds > 0 {
		roundCtx, cancel = context.WithTimeout(ctx, time.Duration(cfg.RoundTimeoutSeconds)*time.Second)
	} else {
		roundCtx, cancel = context.WithCancel(ctx)
	}
	defer cancel()

	sem := make(chan struct{}, maxConcurrent)
	results := make(chan remomParallelResult, numCalls)

	for i, call := range modelCalls {
		go func(idx int, mc ModelCall) {
			results <- l.remomRunOneParallelCall(roundCtx, idx, numCalls, mc, req, messages, cfg, sem)
		}(i, call)
	}

	return collectRemomParallelResults(roundCtx, numCalls, minSuccessful, results, remomOnError(req))
}

// buildSynthesisPrompt builds the synthesis prompt using template
func (l *ReMoMLooper) buildSynthesisPrompt(cfg *config.ReMoMAlgorithmConfig, originalContent string, prevResponses []*ModelResponse) (string, error) {
	// Prepare reference responses
	var refResponses []ReferenceResponse
	for _, resp := range prevResponses {
		synthesisText := reMoMSynthesisText(resp)
		if strings.TrimSpace(synthesisText) == "" {
			continue
		}
		compacted := l.compactResponse(cfg, synthesisText, reMoMBytesPerToken(resp))
		refResp := ReferenceResponse{
			Content: compacted,
			Model:   resp.Model,
		}
		if cfg.IncludeReasoning && resp.ReasoningContent != "" {
			refResp.Reasoning = resp.ReasoningContent
			if strings.TrimSpace(resp.Content) == "" {
				refResp.Content = ""
			}
		}
		refResponses = append(refResponses, refResp)
	}

	data := SynthesisData{
		OriginalContent:    originalContent,
		ReferenceResponses: refResponses,
	}

	// Choose template
	templateStr := cfg.SynthesisTemplate
	if templateStr == "" {
		if cfg.IncludeReasoning {
			templateStr = defaultSynthesisTemplateWithReasoning
		} else {
			templateStr = defaultSynthesisTemplate
		}
	}

	// Parse and execute template
	tmpl, err := template.New("synthesis").Funcs(template.FuncMap{
		"add": func(a, b int) int { return a + b },
	}).Parse(templateStr)
	if err != nil {
		return "", fmt.Errorf("failed to parse template: %w", err)
	}

	var buf bytes.Buffer
	if err := tmpl.Execute(&buf, data); err != nil {
		return "", fmt.Errorf("failed to execute template: %w", err)
	}

	return appendOutputContractForPrompt(buf.String(), embeddedOutputContract(originalContent)), nil
}

// sortAndShuffle sorts responses by length and shuffles
func (l *ReMoMLooper) sortAndShuffle(cfg *config.ReMoMAlgorithmConfig, responses []*ModelResponse) []*ModelResponse {
	// Sort by the internal synthesis text length (descending).
	sort.Slice(responses, func(i, j int) bool {
		return len(reMoMSynthesisText(responses[i])) > len(reMoMSynthesisText(responses[j]))
	})

	// Shuffle with seed for reproducibility. PCG seeds in O(1) (16-byte state)
	// instead of the ~5KB v1 rngSource this reordered on every round.
	r := rand.New(rand.NewPCG(uint64(cfg.ShuffleSeed), uint64(cfg.ShuffleSeed))) //nolint:gosec // deterministic shuffle seed, overflow harmless
	r.Shuffle(len(responses), func(i, j int) {
		responses[i], responses[j] = responses[j], responses[i]
	})

	return responses
}

// Helper functions

// systemReminderBlock is the client context coding agents such as Claude Code
// put next to the user's own words.
var systemReminderBlock = regexp.MustCompile(`(?s)<system-reminder>.*?</system-reminder>`)

// WithoutSystemReminders is text without its <system-reminder> blocks, or
// text itself when they are all it holds.
func WithoutSystemReminders(text string) string {
	if words := strings.TrimSpace(systemReminderBlock.ReplaceAllString(text, "")); words != "" {
		return words
	}
	return text
}

// extractOriginalContent returns the question every Looper stage asks about:
// the user's own words in the last user turn that has some, from its string
// content or its joined text parts, without <system-reminder> blocks. A turn
// of reminders only, such as a Claude Code tool-result turn, leaves the
// question to an earlier turn. When no turn has words of its own, the last
// turn's reminders are the question.
func extractOriginalContent(req *openai.ChatCompletionNewParams) string {
	if req == nil {
		return ""
	}
	reminders := ""
	for i := len(req.Messages) - 1; i >= 0; i-- {
		if user := req.Messages[i].OfUser; user != nil {
			words, text := userTurnText(user.Content)
			if words != "" {
				return words
			}
			if reminders == "" {
				reminders = text
			}
		}
	}
	return reminders
}

// userTurnText returns a user turn's text, string content or text parts
// joined, and the words left once its <system-reminder> blocks are removed.
// Reminders are removed from the joined text, so one split across parts goes
// too, and words that are only whitespace are none.
func userTurnText(content openai.ChatCompletionUserMessageParamContentUnion) (words, text string) {
	var texts []string
	if content.OfString.Value != "" {
		texts = append(texts, content.OfString.Value)
	}
	for _, part := range content.OfArrayOfContentParts {
		if part.OfText != nil && part.OfText.Text != "" {
			texts = append(texts, part.OfText.Text)
		}
	}
	text = strings.Join(texts, "\n")
	words = text
	if systemReminderBlock.MatchString(text) {
		words = strings.TrimSpace(systemReminderBlock.ReplaceAllString(text, ""))
	}
	if strings.TrimSpace(words) == "" {
		words = ""
	}
	return words, text
}

// cloneMessages creates a deep copy of messages
func cloneMessages(req *openai.ChatCompletionNewParams) *openai.ChatCompletionNewParams {
	return cloneRequest(req)
}

// replaceLastMessage replaces the last user message with new content
func replaceLastMessage(req *openai.ChatCompletionNewParams, newContent string) *openai.ChatCompletionNewParams {
	if req == nil {
		return nil
	}

	// Marshal to JSON
	data, err := json.Marshal(req)
	if err != nil {
		return req
	}

	var reqMap map[string]interface{}
	if unmarshalErr := json.Unmarshal(data, &reqMap); unmarshalErr != nil {
		return req
	}

	messages, ok := reqMap["messages"].([]interface{})
	if !ok || len(messages) == 0 {
		return req
	}

	// Replace last message
	messages[len(messages)-1] = map[string]string{
		"role":    "user",
		"content": newContent,
	}
	reqMap["messages"] = messages

	// Unmarshal back to ChatCompletionNewParams
	modifiedData, err := json.Marshal(reqMap)
	if err != nil {
		return req
	}

	var result openai.ChatCompletionNewParams
	if err := json.Unmarshal(modifiedData, &result); err != nil {
		return req
	}
	// Decoding drops a json_schema payload from response_format (#3024).
	result.ResponseFormat = req.ResponseFormat

	return &result
}
