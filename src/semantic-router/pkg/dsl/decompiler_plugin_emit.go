package dsl

import (
	"fmt"
	"reflect"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

type typedPluginConfigEmitter func(*strings.Builder, *config.DecisionPlugin)

var typedPluginConfigEmitters = map[string]typedPluginConfigEmitter{
	"system_prompt":   emitSystemPromptPluginConfig,
	"response_cache":  emitResponseCachePluginConfig,
	"context":         emitStructuredPluginConfig,
	"prompt_cache":    emitStructuredPluginConfig,
	"router_replay":   emitRouterReplayPluginConfig,
	"response_guard":  emitStructuredPluginConfig,
	"fast_response":   emitFastResponsePluginConfig,
	"request_params":  emitRequestParamsPluginConfig,
	"tools":           emitStructuredPluginConfig,
	"header_mutation": emitHeaderMutationPluginConfig,
	"masking":         emitStructuredPluginConfig,
}

func decompilePluginConfig(p *config.DecisionPlugin) string {
	var sb strings.Builder
	emitTypedPluginConfig(&sb, p)
	if rawMap, ok := normalizePluginConfigMap(p.Configuration); ok {
		extraFields := filterPluginConfigMap(rawMap, knownPluginConfigKeys(p))
		if len(extraFields) > 0 {
			writePluginConfigMap(&sb, extraFields, "    ")
		}
	}
	return sb.String()
}

func emitTypedPluginConfig(sb *strings.Builder, p *config.DecisionPlugin) {
	if fn, ok := typedPluginConfigEmitters[config.NormalizeDecisionPluginType(p.Type)]; ok {
		fn(sb, p)
	}
}

func emitSystemPromptPluginConfig(sb *strings.Builder, p *config.DecisionPlugin) {
	cfg, ok := decodePluginConfig[config.SystemPromptPluginConfig](p)
	if !ok {
		return
	}
	if cfg.Enabled != nil {
		fmt.Fprintf(sb, "    enabled: %v\n", *cfg.Enabled)
	}
	if cfg.SystemPrompt != "" {
		fmt.Fprintf(sb, "    system_prompt: %q\n", cfg.SystemPrompt)
	}
	if cfg.Mode != "" {
		fmt.Fprintf(sb, "    mode: %q\n", cfg.Mode)
	}
}

func emitResponseCachePluginConfig(sb *strings.Builder, p *config.DecisionPlugin) {
	emitStructuredPluginConfig(sb, p)
}

func emitStructuredPluginConfig(sb *strings.Builder, p *config.DecisionPlugin) {
	raw, ok := normalizePluginConfigMap(p.Configuration)
	if !ok {
		return
	}
	writePluginConfigMap(sb, raw, "    ")
}

func emitRouterReplayPluginConfig(sb *strings.Builder, p *config.DecisionPlugin) {
	raw, ok := normalizePluginConfigMap(p.Configuration)
	if !ok {
		return
	}
	// Keep the canonical field order while retaining raw omission, false and
	// zero; an effective capture struct would erase the inheritance contract.
	typ := reflect.TypeOf(config.RouterReplayPluginConfig{})
	for index := 0; index < typ.NumField(); index++ {
		key := strings.Split(typ.Field(index).Tag.Get("json"), ",")[0]
		if value, exists := raw[key]; exists {
			fmt.Fprintf(sb, "    %s: %s\n", key, formatPluginConfigValue(value))
			delete(raw, key)
		}
	}
	writePluginConfigMap(sb, raw, "    ")
}

func emitFastResponsePluginConfig(sb *strings.Builder, p *config.DecisionPlugin) {
	cfg, ok := decodePluginConfig[config.FastResponsePluginConfig](p)
	if !ok {
		return
	}
	if cfg.Enabled != nil {
		fmt.Fprintf(sb, "    enabled: %v\n", *cfg.Enabled)
	}
	if cfg.Message != "" {
		fmt.Fprintf(sb, "    message: %q\n", cfg.Message)
	}
	if cfg.Block {
		sb.WriteString("    block: true\n")
	}
}

func emitRequestParamsPluginConfig(sb *strings.Builder, p *config.DecisionPlugin) {
	cfg, ok := decodePluginConfig[config.RequestParamsPluginConfig](p)
	if !ok {
		return
	}
	for _, field := range formatRequestParamsConfigEntries(cfg) {
		fmt.Fprintf(sb, "    %s\n", field)
	}
}

func formatRequestParamsConfigEntries(cfg *config.RequestParamsPluginConfig) []string {
	if cfg == nil {
		return nil
	}
	var fields []string
	if len(cfg.BlockedParams) > 0 {
		fields = append(fields, fmt.Sprintf("blocked_params: %s", formatStringArray(cfg.BlockedParams)))
	}
	if cfg.DefaultMaxTokens != nil {
		if cfg.DefaultMaxTokens.Auto {
			fields = append(fields, `default_max_tokens: "auto"`)
		} else {
			fields = append(fields, fmt.Sprintf("default_max_tokens: %d", cfg.DefaultMaxTokens.Value))
		}
	}
	if cfg.MaxTokensLimit != nil {
		fields = append(fields, fmt.Sprintf("max_tokens_limit: %d", *cfg.MaxTokensLimit))
	}
	if cfg.MaxN != nil {
		fields = append(fields, fmt.Sprintf("max_n: %d", *cfg.MaxN))
	}
	if cfg.Temperature != nil {
		fields = append(fields, "temperature: "+formatDSLFloat(*cfg.Temperature))
	}
	if cfg.TopP != nil {
		fields = append(fields, "top_p: "+formatDSLFloat(*cfg.TopP))
	}
	if cfg.TopK != nil {
		fields = append(fields, fmt.Sprintf("top_k: %d", *cfg.TopK))
	}
	if cfg.MinP != nil {
		fields = append(fields, "min_p: "+formatDSLFloat(*cfg.MinP))
	}
	if cfg.RepetitionPenalty != nil {
		fields = append(fields, "repetition_penalty: "+formatDSLFloat(*cfg.RepetitionPenalty))
	}
	if cfg.FrequencyPenalty != nil {
		fields = append(fields, "frequency_penalty: "+formatDSLFloat(*cfg.FrequencyPenalty))
	}
	if cfg.PresencePenalty != nil {
		fields = append(fields, "presence_penalty: "+formatDSLFloat(*cfg.PresencePenalty))
	}
	return fields
}

func formatInlineRequestParamsConfig(cfg *config.RequestParamsPluginConfig) string {
	entries := formatRequestParamsConfigEntries(cfg)
	if len(entries) == 0 {
		return "{}"
	}
	return "{ " + strings.Join(entries, ", ") + " }"
}

func emitHeaderMutationPluginConfig(sb *strings.Builder, p *config.DecisionPlugin) {
	cfg, ok := decodePluginConfig[config.HeaderMutationPluginConfig](p)
	if !ok {
		return
	}
	if len(cfg.Add) > 0 {
		fmt.Fprintf(sb, "    add: [")
		for i, h := range cfg.Add {
			if i > 0 {
				fmt.Fprintf(sb, ", ")
			}
			fmt.Fprintf(sb, "{ name: %q, value: %q }", h.Name, h.Value)
		}
		fmt.Fprintf(sb, "]\n")
	}
	if len(cfg.Update) > 0 {
		fmt.Fprintf(sb, "    update: [")
		for i, h := range cfg.Update {
			if i > 0 {
				fmt.Fprintf(sb, ", ")
			}
			fmt.Fprintf(sb, "{ name: %q, value: %q }", h.Name, h.Value)
		}
		fmt.Fprintf(sb, "]\n")
	}
	if len(cfg.Delete) > 0 {
		fmt.Fprintf(sb, "    delete: %s\n", formatStringArray(cfg.Delete))
	}
}
