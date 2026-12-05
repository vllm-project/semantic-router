package extproc

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"

	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"
	"go.opentelemetry.io/otel/attribute"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/tracing"
)

// withholdUnavailableMessage is all a client sees; the cause stays in server
// logs so no request content can reach the response.
const (
	withholdUnavailableCode    = "withhold_unavailable"
	withholdUnavailableMessage = "Tool results could not be checked; the request was not sent"
)

// withholdError is a withhold failure. It is answered with 503 like a masking
// failure: a route that withholds must never send a tool result it could not
// check, and as a stream error Envoy's failure_mode_allow would forward the
// original body.
type withholdError struct{ cause error }

func (e *withholdError) Error() string { return "withholding tool results failed: " + e.cause.Error() }

func (e *withholdError) Unwrap() error { return e.cause }

func (e *withholdError) refusal() (code, message string) {
	return withholdUnavailableCode, withholdUnavailableMessage
}

// ruleMatches is what withhold asks of the request's recipe: whether a rule
// matches a text, and whether it counts a tool result the Router cannot read
// as text as a match (a keyword rule's on_unscanned: match).
type ruleMatches interface {
	RuleMatches(ctx context.Context, signalType, rule, text string) (bool, error)
	RuleMatchesUnscanned(signalType, rule string) bool
}

// withholdRulesFor resolves the signal layer of the request's recipe. It is a
// variable so tests can supply matches without a classifier.
var withholdRulesFor = func(r *OpenAIRouter, ctx *RequestContext) (ruleMatches, bool) {
	classifier := r.classifierForRequest(ctx)
	return classifier, classifier != nil
}

// withholdToolResults replaces, in the neutral request, the content of every
// tool result that a rule the withhold plugin names matches with the plugin's
// notice. The tool call, the result's call id and its error flag stay, so the
// exchange keeps its shape, and assistant messages are not read.
//
// It runs twice with the same outcome. Once when the decision is final, so
// the stages that read or rewrite tool results afterwards (the response
// cache, context compression, Replay) work on the notice. Once more as the
// request is sent, so no path dispatches a tool result that was not checked.
// A result already replaced reads as the notice, which no rule matches.
func (r *OpenAIRouter) withholdToolResults(ctx *RequestContext) error {
	if ctx == nil || ctx.SemanticRequest == nil {
		return nil
	}
	cfg := requestWithhold(ctx)
	if cfg == nil || !cfg.Enabled {
		return nil
	}
	// Until the check succeeds, Replay does not capture this request's tool
	// results (replayCapturesToolResults).
	ctx.withholdChecked = false
	rules, ok := withholdRulesFor(r, ctx)
	if !ok {
		return &withholdError{cause: errors.New("the recipe's signals are unavailable")}
	}
	withheld, matched, err := withholdMatchingToolResults(ctx.embeddingContext(), ctx.SemanticRequest, cfg, rules)
	if err != nil {
		return &withholdError{cause: err}
	}
	ctx.withholdChecked = true
	if len(withheld) == 0 {
		return nil
	}
	// Without this the envelope still claims the original client bytes
	// describe the request, and EncodeRequest forwards them verbatim.
	ctx.SemanticRequest.Generation++
	// A candidate request rebuilt from an earlier copy is replaced again; it
	// is the same tool result and is reported once.
	reported := len(ctx.WithheldToolResults)
	ctx.WithheldToolResults = appendMissing(ctx.WithheldToolResults, withheld)
	ctx.WithheldRules = appendMissing(ctx.WithheldRules, matched)
	if added := len(ctx.WithheldToolResults) - reported; added > 0 {
		recordWithholdObservability(ctx, added, matched)
	}
	return nil
}

// checkedWithholdToolResults is withholdToolResults with a failure counted
// and logged against the model the request was going to.
func (r *OpenAIRouter) checkedWithholdToolResults(ctx *RequestContext, model string) error {
	err := r.withholdToolResults(ctx)
	if err != nil {
		metrics.RecordRequestError(model, "withhold_error")
		logging.ComponentErrorEvent("extproc", "withhold_failed", map[string]interface{}{
			"request_id": ctx.RequestID,
			"model":      model,
			"error":      err.Error(),
		})
	}
	return err
}

// withholdBeforeRouting runs the withhold plugin once the decision is final
// and returns the 503 that answers a failure, nil when the request goes on.
func (r *OpenAIRouter) withholdBeforeRouting(ctx *RequestContext, selectedModel string) *ext_proc.ProcessingResponse {
	err := r.checkedWithholdToolResults(ctx, selectedModel)
	if err == nil {
		return nil
	}
	response, _ := r.processBodyRoutingError(err, ctx)
	return response
}

func appendMissing(values, more []string) []string {
	for _, value := range more {
		if !slices.Contains(values, value) {
			values = append(values, value)
		}
	}
	return values
}

// withholdMatchingToolResults rewrites request in place and returns the tool
// results it replaced, by call id, and the rules that matched them, in the
// plugin's order. A tool result is read as a rule with input.tool_results
// reads it: its text blocks joined with a newline, and a result with a block
// that is not text (an image, a file) as the rule's on_unscanned says, so
// what a decision detects is what is withheld. A rule that cannot answer
// stops the walk; the caller then discards the request.
func withholdMatchingToolResults(
	requestCtx context.Context, request *llmprotocol.Request, cfg *config.WithholdPluginConfig, rules ruleMatches,
) (withheld, matched []string, err error) {
	notice := cfg.EffectiveNotice()
	for m := range request.Messages {
		content := request.Messages[m].Content
		for c := range content {
			if content[c].Kind != llmprotocol.ContentToolResult || content[c].ToolResult == nil {
				continue
			}
			result := content[c].ToolResult
			blocks, unread := toolResultTextBlocks(result)
			text := strings.Join(blocks, "\n")
			found := false
			for _, ref := range cfg.Rules {
				match := false
				if text != "" {
					var matchErr error
					if match, matchErr = rules.RuleMatches(requestCtx, ref.Type, ref.Name, text); matchErr != nil {
						return nil, nil, matchErr
					}
				}
				if !match && unread > 0 {
					match = rules.RuleMatchesUnscanned(ref.Type, ref.Name)
				}
				if match {
					found = true
					matched = appendMissing(matched, []string{ref.Name})
				}
			}
			if !found {
				continue
			}
			// The whole content goes, media included: a part of the result
			// left in place could carry the same value.
			result.Content = []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: notice}}
			id := result.CallID
			if id == "" {
				id = fmt.Sprintf("messages[%d].content[%d]", m, c)
			}
			withheld = appendMissing(withheld, []string{id})
		}
	}
	if len(matched) > 1 {
		order := cfg.RuleNames()
		slices.SortFunc(matched, func(a, b string) int { return slices.Index(order, a) - slices.Index(order, b) })
	}
	return withheld, matched, nil
}

// recordWithholdObservability records a count and rule names only, never a
// tool result's text.
func recordWithholdObservability(ctx *RequestContext, withheld int, rules []string) {
	decisionName := ctx.VSRSelectedDecisionName
	if decisionName == "" && ctx.VSRSelectedDecision != nil {
		decisionName = ctx.VSRSelectedDecision.Name
	}
	metrics.RecordPluginExecution(config.DecisionPluginWithhold, requestDecisionStateKey(ctx), "executed", 0)
	logging.ComponentEvent("extproc", "tool_results_withheld", map[string]interface{}{
		"request_id": ctx.RequestID,
		"decision":   decisionName,
		"count":      withheld,
		"rules":      rules,
	})
	spanCtx, span := tracing.StartPluginSpan(ctx.TraceContext, config.DecisionPluginWithhold, decisionName)
	tracing.SetSpanAttributes(span,
		attribute.Int("withhold.count", withheld),
		attribute.StringSlice("withhold.rules", rules),
	)
	tracing.EndPluginSpan(span, "success", 0, "tool_results_withheld")
	ctx.TraceContext = spanCtx
}
