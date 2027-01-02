package extproc

import (
	"strconv"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

func applyContextCompressionRequestControls(
	ctx *RequestContext,
	plugin *config.ContextCompressConfig,
) {
	if ctx == nil || plugin == nil {
		return
	}
	controls := plugin.RequestControls
	if controls == nil || !controls.Enabled {
		return
	}
	header := contextCompressionControlHeader(controls)
	allowed := contextCompressionAllowedDirectives(controls)
	for _, rawDirective := range strings.Split(
		strings.ToLower(headerValueCI(ctx, header)),
		",",
	) {
		applyContextCompressionDirective(ctx, controls, allowed, rawDirective)
	}
}

// decisionCompressesRequest reports that decision's context compression runs on
// the request: the plugin compresses, and the request does not bypass it with
// the controls the plugin allows. They are applied to a context of their own,
// since the request may still be dispatched by another decision, which need not
// allow them.
func decisionCompressesRequest(ctx *RequestContext, decision *config.Decision) bool {
	if ctx == nil || decision == nil {
		return false
	}
	plugin := contextCompression(decision.Plugins)
	if plugin == nil {
		return false
	}
	controlled := &RequestContext{Headers: ctx.Headers}
	applyContextCompressionRequestControls(controlled, plugin.Compress)
	return controlled.ContextCompressionSkipReason != "request_bypass"
}

func contextCompressionControlHeader(
	controls *config.ContextCompressionRequestControlsConfig,
) string {
	header := strings.TrimSpace(controls.Header)
	if header == "" {
		return headers.VSRCompressionControl
	}
	return header
}

func contextCompressionAllowedDirectives(
	controls *config.ContextCompressionRequestControlsConfig,
) map[string]struct{} {
	allowed := make(map[string]struct{}, len(controls.Allowed))
	for _, directive := range controls.Allowed {
		allowed[strings.ToLower(strings.TrimSpace(directive))] = struct{}{}
	}
	return allowed
}

func applyContextCompressionDirective(
	ctx *RequestContext,
	controls *config.ContextCompressionRequestControlsConfig,
	allowed map[string]struct{},
	rawDirective string,
) {
	name, value, hasValue := strings.Cut(strings.TrimSpace(rawDirective), "=")
	if _, ok := allowed[name]; !ok {
		return
	}
	if name == "bypass" {
		ctx.ContextCompressionSkipReason = "request_bypass"
		return
	}
	if name == "target" && hasValue {
		ctx.ContextCompressionTargetTokens = boundedCompressionTarget(
			value,
			controls.MaxTargetTokens,
		)
	}
}

func boundedCompressionTarget(raw string, maximum int) *int {
	value, err := strconv.Atoi(strings.TrimSpace(raw))
	if err != nil || value <= 0 {
		return nil
	}
	if maximum > 0 && value > maximum {
		value = maximum
	}
	return &value
}
