package extproc

import (
	"slices"
	"strconv"
	"strings"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	ext_proc "github.com/envoyproxy/go-control-plane/envoy/service/ext_proc/v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

// warningsSizeLimit caps the encoded x-vsr-warnings header at a
// conservative size well under any HTTP/2 frame limit. More than fifty
// warnings already represent a deeper translation regression worth
// investigating via the structured log rather than the header.
const warningsSizeLimit = 4096

// protocolDefault is the wire protocol the trace reports when the request
// context did not resolve an explicit one. The router's default contract is
// OpenAI-compatible.
const protocolDefault = "openai"

type responseHeaderMutationBuilder struct {
	setHeaders []*core.HeaderValueOption
	seen       map[string]struct{}
}

func newResponseHeaderMutationBuilder() *responseHeaderMutationBuilder {
	return &responseHeaderMutationBuilder{
		setHeaders: make([]*core.HeaderValueOption, 0, 16),
		seen:       make(map[string]struct{}),
	}
}

func (builder *responseHeaderMutationBuilder) addString(key string, value string) {
	if value == "" {
		return
	}
	if _, exists := builder.seen[key]; exists {
		return
	}
	builder.seen[key] = struct{}{}
	builder.setHeaders = append(builder.setHeaders, &core.HeaderValueOption{
		Header: &core.HeaderValue{
			Key:      key,
			RawValue: []byte(value),
		},
	})
}

// addKeystone emits the keystone headers that ride on every Router-processed
// response: x-vsr-schema-version stamps the contract revision and
// x-vsr-response-path names how the response was produced. The path
// defaults to "upstream" when the caller has not classified a more specific
// path (cache, fast_response, looper, blocked, rate_limited, error, fallback).
func (builder *responseHeaderMutationBuilder) addKeystone(ctx *RequestContext) {
	path := ctx.ResponsePath
	if path == "" {
		path = headers.ResponsePathUpstream
	}
	builder.addString(headers.VSRSchemaVersion, headers.SchemaVersionValue)
	builder.addString(headers.VSRResponsePath, path)
}

// addConfigVersion names the configuration snapshot version that served.
func (builder *responseHeaderMutationBuilder) addConfigVersion(ctx *RequestContext) {
	if ctx.ConfigVersion > 0 {
		builder.addString(headers.VSRConfigVersion, strconv.FormatUint(ctx.ConfigVersion, 10))
	}
	builder.addString(headers.VSRConfigTag, ctx.ConfigTag)
}

// addPublicRoutingHeaders adds the routing facts of the public set: the
// recipe, decision and model the Router selected, the effort it sent the
// model, the move it made along the decision's ladder, what the request's
// newest user turn is, and the replay-id entry point. Each is omitted when the
// request has none.
func (builder *responseHeaderMutationBuilder) addPublicRoutingHeaders(ctx *RequestContext) {
	builder.addString(headers.VSRSelectedRecipe, string(ctx.Routing.RecipeName()))
	builder.addString(headers.VSRSelectedDecision, ctx.VSRSelectedDecisionName)
	builder.addString(headers.VSRSelectedModel, ctx.VSRSelectedModel)
	builder.addString(headers.VSRSelectedReasoningEffort, ctx.dispatchReasoningEffort)
	builder.addString(headers.VSRLadderMove, requestLadderMove(ctx))
	builder.addString(headers.VSRTurnKind, ctx.turnKind())
	builder.addString(headers.VSRFinishReason, refusalFinishReason(ctx))
	builder.addString(headers.RouterReplayID, ctx.RouterReplayID)
}

// requestLadderMove is what the request did along its decision's ladder
// under Router Learning protection: the move or hold that routed it, else
// keep where protection kept the held model and fresh where the decision
// chose; empty for a request protection did not route to a model.
func requestLadderMove(ctx *RequestContext) string {
	if ctx.ladderMove != "" {
		return ctx.ladderMove
	}
	policy, ok := ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
	switch {
	case !ok || ctx.VSRSelectedDecision == nil || ctx.VSRSelectedModel == "":
		return ""
	case policy.Action == routerLearningActionHoldCurrent:
		return headers.LadderMoveKeep
	}
	return headers.LadderMoveFresh
}

// addWarnings encodes the response_guard codes, the protocol diagnostics known
// so far and any refused protection release into x-vsr-warnings.
func (builder *responseHeaderMutationBuilder) addWarnings(ctx *RequestContext) {
	builder.addString(headers.VSRWarnings, responseWarnings(ctx))
}

// addTrace adds x-vsr-trace for a caller allowed the debug headers.
func (builder *responseHeaderMutationBuilder) addTrace(ctx *RequestContext) {
	builder.addString(headers.VSRTrace, responseTrace(ctx))
}

// responseWarnings encodes x-vsr-warnings and counts and logs, once per
// request, each translation diagnostic it carries. Refused protection
// releases follow the translation diagnostics and are not counted.
func responseWarnings(ctx *RequestContext) string {
	warnings := scanWarnings(ctx.VSRScanCoverage)
	if ctx.guardOverloadAnswered {
		warnings = append(warnings, headers.WarningGuardOverloaded)
	}
	if hasRuntimeSignalFailure(ctx) {
		warnings = append(warnings, headers.WarningSignalFailed)
	}
	diagnostics := append(slices.Clip(ctx.ProtocolDiagnostics), ctx.protectionReleaseWarnings...)
	// Reserve the truncated member for the translation diagnostics alone, so
	// a refusal never changes which of them fit. At least len-1 keeps the
	// bound with several refusals.
	reserve := max(len(ctx.ProtocolDiagnostics), len(diagnostics)-1)
	value, included := formatWarningsReserving(append(warnings, ctx.ResponseGuard.warnings()...),
		slices.Concat(passedOverWarnings(ctx), searchUnavailableWarnings(ctx), hostedToolExecutorWarnings(ctx), thinkingWarnings(ctx), fallbackWarnings(ctx)), diagnostics, reserve)
	translated := min(included, len(ctx.ProtocolDiagnostics))
	if reported := min(ctx.protocolDiagnosticsReported, translated); translated > reported {
		recordProtocolDiagnostics(ctx, ctx.ProtocolDiagnostics[reported:translated])
		ctx.protocolDiagnosticsReported = translated
	}
	return value
}

// scanCoverageFull is the scan coverage of a guard rule that read every
// window of its input; the others are "partial n/m" and "none".
const scanCoverageFull = "full"

// scanWarnings is scan_partial when a request-stage guard rule read only
// some of its input's windows, or none; the counts stay in x-vsr-trace and
// the replay record.
func scanWarnings(coverage map[string]string) []string {
	for _, read := range coverage {
		if read != scanCoverageFull {
			return []string{headers.WarningScanPartial}
		}
	}
	return nil
}

// hasRuntimeSignalFailure reports whether any routing signal failed due to a
// runtime error or timeout rather than unavailable or unscanned input.
func hasRuntimeSignalFailure(ctx *RequestContext) bool {
	if ctx == nil || len(ctx.VSRSignalErrors) == 0 {
		return false
	}
	for _, reason := range ctx.VSRSignalErrors {
		if isRuntimeSignalFailure(reason) {
			return true
		}
	}
	return false
}

func isRuntimeSignalFailure(reason string) bool {
	normalized := strings.TrimPrefix(strings.ToLower(strings.TrimSpace(reason)), "systemone_")
	return normalized == "deadline_exceeded" || normalized == "invalid_model_output" || slices.Contains(systemOneCallFailures, normalized)
}

// bufferedWarnings is the x-vsr-warnings value the buffered body phase
// writes once the response_guard has read the answer, and whether the
// headers phase could not have sent it: the guard annotated the answer, or
// the body phase found translation losses.
func bufferedWarnings(ctx *RequestContext) (string, bool) {
	if ctx.VSRCacheHit || len(ctx.ResponseGuard.warnings()) == 0 && len(ctx.ProtocolDiagnostics) <= ctx.protocolDiagnosticsReported {
		return "", false
	}
	return responseWarnings(ctx), true
}

// formatWarnings encodes x-vsr-warnings as an RFC 8941 list: the guard codes,
// the other warnings, then one protocol member per diagnostic while they fit
// warningsSizeLimit, then a truncated member counting the diagnostics left
// out. It returns the value and how many diagnostics it carries.
func formatWarnings(codes []string, others []headers.Item, diagnostics llmprotocol.Diagnostics) (string, int) {
	return formatWarningsReserving(codes, others, diagnostics, len(diagnostics))
}

// formatWarningsReserving is formatWarnings with room reserved for a
// truncated member counting reserve diagnostics. Any reserve of at least
// len(diagnostics)-1 keeps the bound: once a member is included, at most
// that many are left out.
func formatWarningsReserving(codes []string, others []headers.Item, diagnostics llmprotocol.Diagnostics, reserve int) (string, int) {
	members := make([]string, 0, len(codes)+len(others)+len(diagnostics))
	for _, code := range codes {
		members = append(members, headers.Token(code).String())
	}
	for _, other := range others {
		members = append(members, other.String())
	}
	// Reserve the truncation member before adding entries, so one diagnostic
	// obeys the same bound as a long list.
	trailer := headers.Token(headers.WarningTruncated).With("count", headers.Integer(int64(reserve))).String()
	size := len(strings.Join(members, ", "))
	included := 0
	for _, diagnostic := range diagnostics {
		member := headers.Token(headers.WarningProtocol).
			With("action", headers.Token(string(diagnostic.Action))).
			With("reason", headers.String(diagnostic.Reason)).
			With("field", headers.String(diagnostic.Field)).String()
		if size+len(", ")+len(member)+len(", ")+len(trailer) > warningsSizeLimit {
			break
		}
		if size > 0 {
			size += len(", ")
		}
		size += len(member)
		members = append(members, member)
		included++
	}
	if included < len(diagnostics) {
		members = append(members, headers.Token(headers.WarningTruncated).
			With("count", headers.Integer(int64(len(diagnostics)-included))).String())
	}
	return strings.Join(members, ", "), included
}

// appendReplyLosses adds to the request's diagnostics what the client of a
// reply the Router rendered misses of it. A client that gets the provider's own
// bytes has all of the reply: what reading it lost stays in ctx.replyLosses,
// for a guard that has to render the reply after all to write a note into it.
// One loss is reported once, however many renderings and reads of a stream
// meet it.
func appendReplyLosses(ctx *RequestContext, losses llmprotocol.Diagnostics) {
	for _, diagnostic := range losses {
		if !slices.Contains(ctx.ProtocolDiagnostics, diagnostic) {
			ctx.ProtocolDiagnostics = append(ctx.ProtocolDiagnostics, diagnostic)
		}
	}
}

func recordProtocolDiagnostics(ctx *RequestContext, diagnostics llmprotocol.Diagnostics) {
	if len(diagnostics) == 0 {
		return
	}
	inbound := normalizeProtocol(string(ctx.SourceFormat))
	outbound := normalizeProtocol(string(ctx.TargetFormat))
	for _, diagnostic := range diagnostics {
		metrics.RecordTranslationWarning(inbound, outbound, string(diagnostic.Action), diagnostic.Reason)
		logging.ComponentDebugEvent("extproc", "translation_lossy", map[string]interface{}{
			"request_id":        ctx.RequestID,
			"inbound_protocol":  inbound,
			"outbound_protocol": outbound,
			"field":             diagnostic.Field,
			"reason":            diagnostic.Reason,
			"action":            diagnostic.Action,
		})
	}
}

// normalizeProtocol returns the canonical protocol token for the trace and
// metrics, defaulting empty to "openai".
func normalizeProtocol(value string) string {
	v := strings.TrimSpace(value)
	switch llmprotocol.WireFormat(v) {
	case llmprotocol.AnthropicMessagesV1:
		return "anthropic"
	case llmprotocol.OpenAIResponsesV1:
		return "responses"
	case llmprotocol.OpenAIImagesV1:
		return "images"
	case llmprotocol.OpenAIImageEditsV1:
		return "image_edits"
	case llmprotocol.OpenAISpeechV1:
		return "speech"
	case llmprotocol.OpenAIEmbeddingsV1:
		return "embeddings"
	case llmprotocol.OpenAIChatV1, "":
		return protocolDefault
	default:
		return v
	}
}

func (builder *responseHeaderMutationBuilder) mutation() *ext_proc.HeaderMutation {
	if len(builder.setHeaders) == 0 {
		return nil
	}
	return &ext_proc.HeaderMutation{SetHeaders: builder.setHeaders}
}

// buildResponseHeaderMutation writes the public set and, for a caller allowed
// the debug headers, x-vsr-trace on a provider's response, success or error.
// A cache hit replays a response another request produced, so it writes
// none: the routing facts and warnings would not be this request's.
func buildResponseHeaderMutation(ctx *RequestContext) *ext_proc.HeaderMutation {
	if ctx == nil || ctx.VSRCacheHit {
		return nil
	}
	builder := newResponseHeaderMutationBuilder()
	builder.addKeystone(ctx)
	builder.addConfigVersion(ctx)
	builder.addPublicRoutingHeaders(ctx)
	builder.addBudget(ctx)
	builder.addWarnings(ctx)
	builder.addTrace(ctx)
	return builder.mutation()
}

// providerRouterHeaders are the headers of the Router's namespace a
// provider's response carries. The Router removes them before it writes its
// own, so no provider can forge a routing fact, warning or trace.
func providerRouterHeaders(responseHeaders *core.HeaderMap) []string {
	var names []string
	for _, header := range responseHeaders.GetHeaders() {
		if name := strings.ToLower(header.GetKey()); strings.HasPrefix(name, headers.VSRPrefix) {
			names = append(names, name)
		}
	}
	return names
}
