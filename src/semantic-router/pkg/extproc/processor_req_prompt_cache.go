package extproc

import (
	"time"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/logging"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/observability/metrics"
)

const (
	promptCacheActionInserted  = "inserted"
	promptCacheActionPreserved = "preserved"
	promptCacheActionRejected  = "rejected"
	promptCacheActionSkipped   = "skipped"

	promptCacheReasonCallerMarkers     = "caller_markers"
	promptCacheReasonNoEligibleTarget  = "no_eligible_target"
	promptCacheReasonUnsupportedTarget = "unsupported_target"
	promptCacheReasonAutomatic         = "automatic"

	promptCacheErrorTargetUnsupported = "prompt_cache_target_unsupported"
)

// applyPromptCachePolicy runs the route's prompt_cache plugin on a request
// for model in targetFormat. A model that places its own breakpoints
// (providers.models[].prompt_cache.automatic) takes over from the plugin, in
// applyAutomaticPromptCache.
func (r *OpenAIRouter) applyPromptCachePolicy(
	request *llmprotocol.Request,
	ctx *RequestContext,
	targetFormat llmprotocol.WireFormat,
	model string,
) error {
	if request == nil || ctx == nil {
		return nil
	}
	plugin := config.PromptCachePluginOf(requestPlugins(r.Config, ctx))
	if plugin == nil || !plugin.Enabled || r.automaticPromptCache(model, targetFormat) != nil {
		return nil
	}

	start := time.Now()
	preserved := countPromptCacheMarkers(*request)
	if !r.promptCacheTargetSupported(targetFormat) {
		if plugin.EffectiveOnUnsupported() == config.PromptCacheUnsupportedReject {
			recordPromptCacheReceipt(
				ctx,
				promptCacheActionRejected,
				promptCacheReasonUnsupportedTarget,
				0,
				preserved,
				time.Since(start),
			)
			return llmprotocol.NewError(
				llmprotocol.ErrorUnsupportedFeature,
				promptCacheErrorTargetUnsupported,
				"prompt cache marker injection requires an Anthropic target",
				nil,
			)
		}
		recordPromptCacheReceipt(
			ctx,
			promptCacheActionSkipped,
			promptCacheReasonUnsupportedTarget,
			0,
			preserved,
			time.Since(start),
		)
		return nil
	}

	if preserved > 0 {
		recordPromptCacheReceipt(
			ctx,
			promptCacheActionPreserved,
			promptCacheReasonCallerMarkers,
			0,
			preserved,
			time.Since(start),
		)
		return nil
	}

	inserted := injectPromptCacheMarkers(
		request,
		plugin.EffectiveTargets(),
		plugin.EffectiveTTL(),
	)

	if inserted > 0 {
		request.Generation++
		recordPromptCacheReceipt(
			ctx,
			promptCacheActionInserted,
			"",
			inserted,
			preserved,
			time.Since(start),
		)
		return nil
	}

	recordPromptCacheReceipt(
		ctx,
		promptCacheActionSkipped,
		promptCacheReasonNoEligibleTarget,
		0,
		preserved,
		time.Since(start),
	)
	return nil
}

func injectPromptCacheMarkers(
	request *llmprotocol.Request,
	targets []string,
	ttl string,
) int {
	inserted := 0
	for _, target := range targets {
		switch target {
		case config.PromptCacheTargetInstructions:
			if injectInstructionPromptCacheMarker(request, ttl) {
				inserted++
			}
		case config.PromptCacheTargetTools:
			if llmprotocol.MarkLastCacheableTool(request, *promptCacheDirective(ttl)) {
				inserted++
			}
		}
	}
	return inserted
}

func (r *OpenAIRouter) promptCacheTargetSupported(format llmprotocol.WireFormat) bool {
	if format != llmprotocol.AnthropicMessagesV1 {
		return false
	}
	capabilities, ok := r.codecCapabilitiesForFormat(format)
	return ok && capabilities.Supports(llmprotocol.CapabilityCacheDirectives)
}

// automaticPromptCache is model's prompt_cache when it has the Router place
// breakpoints in the requests it sends the model in format, else nil.
func (r *OpenAIRouter) automaticPromptCache(model string, format llmprotocol.WireFormat) *config.ModelPromptCache {
	if r == nil || r.Config == nil || model == "" {
		return nil
	}
	settings := r.Config.ModelConfig[model].PromptCache
	if !settings.Automatic || !r.promptCacheTargetSupported(format) {
		return nil
	}
	return &settings
}

// keepPromptCached is the last step before a request the Router sends model is
// encoded in format: what has the provider read most of it from its cache.
func (r *OpenAIRouter) keepPromptCached(request *llmprotocol.Request, ctx *RequestContext, format llmprotocol.WireFormat, model string) {
	r.placeEffort(request, ctx, format, model)
	r.applyAutomaticPromptCache(request, ctx, format, model)
}

// applyAutomaticPromptCache places prompt-cache breakpoints in a request the
// Router sends model in format, when the model asks for them and the client
// sent none. It runs on the request as the backend receives it, after every
// projection, so each breakpoint marks a block the encoder sends.
func (r *OpenAIRouter) applyAutomaticPromptCache(
	request *llmprotocol.Request,
	ctx *RequestContext,
	format llmprotocol.WireFormat,
	model string,
) {
	settings := r.automaticPromptCache(model, format)
	if request == nil || ctx == nil || settings == nil {
		return
	}
	start := time.Now()
	if preserved := countPromptCacheMarkers(*request); preserved > 0 {
		recordPromptCacheReceipt(ctx, promptCacheActionPreserved, promptCacheReasonCallerMarkers, 0, preserved, time.Since(start))
		return
	}
	marked, inserted := llmprotocol.PlaceCacheBreakpoints(*request, *promptCacheDirective(settings.EffectiveTTL()))
	if inserted == 0 {
		recordPromptCacheReceipt(ctx, promptCacheActionSkipped, promptCacheReasonNoEligibleTarget, 0, 0, time.Since(start))
		return
	}
	marked.Generation++
	*request = marked
	recordPromptCacheReceipt(ctx, promptCacheActionInserted, promptCacheReasonAutomatic, inserted, 0, time.Since(start))
}

func injectInstructionPromptCacheMarker(
	request *llmprotocol.Request,
	ttl string,
) bool {
	for instructionIndex := len(request.Instructions) - 1; instructionIndex >= 0; instructionIndex-- {
		content := request.Instructions[instructionIndex].Content
		for contentIndex := len(content) - 1; contentIndex >= 0; contentIndex-- {
			if content[contentIndex].Kind != llmprotocol.ContentText ||
				content[contentIndex].Text == "" ||
				content[contentIndex].Cache != nil {
				continue
			}
			instructions := append([]llmprotocol.InstructionBlock(nil), request.Instructions...)
			instructions[instructionIndex].Content = append([]llmprotocol.Content(nil), content...)
			instructions[instructionIndex].Content[contentIndex].Cache = promptCacheDirective(ttl)
			request.Instructions = instructions
			return true
		}
	}
	return false
}

func promptCacheDirective(ttl string) *llmprotocol.CacheDirective {
	return &llmprotocol.CacheDirective{Type: "ephemeral", TTL: ttl}
}

func countPromptCacheMarkers(request llmprotocol.Request) int {
	count := 0
	for _, instruction := range request.Instructions {
		count += countContentPromptCacheMarkers(instruction.Content)
	}
	for _, message := range request.Messages {
		count += countContentPromptCacheMarkers(message.Content)
	}
	for _, tool := range request.Tools {
		if tool.Cache != nil {
			count++
		}
	}
	return count
}

func countContentPromptCacheMarkers(contents []llmprotocol.Content) int {
	count := 0
	for _, content := range contents {
		if content.Cache != nil {
			count++
		}
		if content.ToolResult != nil {
			count += countContentPromptCacheMarkers(content.ToolResult.Content)
		}
	}
	return count
}

func recordPromptCacheReceipt(
	ctx *RequestContext,
	action string,
	reason string,
	inserted int,
	preserved int,
	latency time.Duration,
) {
	if ctx.PromptCacheAction != "" {
		return
	}
	ctx.PromptCacheAction = action
	ctx.PromptCacheReason = reason
	ctx.PromptCacheInserted = inserted
	ctx.PromptCachePreserved = preserved
	decision := requestDecisionStateKey(ctx)
	ctx.observeProjection(func() {
		metrics.RecordPluginExecution(
			config.DecisionPluginPromptCache,
			decision,
			action,
			latency.Seconds(),
		)
		logging.ComponentDebugEvent("extproc", "prompt_cache_policy_applied", map[string]interface{}{
			"request_id": ctx.RequestID,
			"decision":   decision,
			"action":     action,
			"reason":     reason,
			"inserted":   inserted,
			"preserved":  preserved,
		})
	})
}
