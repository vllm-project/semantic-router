package dsl

import (
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func (c *Compiler) buildDecisionPlugin(pluginType string, fields map[string]Value) *config.DecisionPlugin {
	pluginType = config.NormalizeDecisionPluginType(pluginType)
	dp := &config.DecisionPlugin{Type: pluginType}
	cfg, ok := c.buildPluginConfigValue(pluginType, fields)
	if !ok {
		return nil
	}
	if err := c.attachPluginConfig(dp, pluginType, cfg); err != nil {
		c.addError(Position{}, "failed to encode plugin %q configuration: %v", pluginType, err)
		return nil
	}
	return dp
}

func (c *Compiler) attachPluginConfig(dp *config.DecisionPlugin, pluginType string, cfg interface{}) error {
	payload, err := config.NewStructuredPayload(cfg)
	if err != nil {
		return err
	}
	dp.Configuration = payload
	return nil
}

type pluginConfigCompiler func(*Compiler, map[string]Value) (interface{}, bool)

var pluginConfigCompilers = map[string]pluginConfigCompiler{
	"system_prompt": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return c.compileSystemPromptPluginConfig(fields), true
	},
	"response_cache": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return compileStrictPluginFields(c, "response_cache", fields, &config.ResponseCachePluginConfig{})
	},
	"context": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return compileStrictPluginFields(c, "context", fields, &config.ContextPluginConfig{})
	},
	"prompt_cache": compilePromptCachePluginConfig,
	// masking decodes its fields as written: hand-mapping them would only add
	// a place to forget one (#3566).
	"masking": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return compileStrictPluginFields(c, "masking", fields, &config.MaskingPluginConfig{})
	},
	"response_guard": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return compileStrictPluginFields(c, "response_guard", fields, &config.ResponseGuardPluginConfig{})
	},
	"header_mutation": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return c.compileHeaderMutationPluginConfig(fields), true
	},
	"router_replay": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return c.compileRouterReplayPluginConfig(fields)
	},
	"fast_response": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return c.compileFastResponsePluginConfig(fields), true
	},
	"request_params": compileRequestParamsPluginConfig,
	"tools":          compileToolsPluginConfig,
}

// compileToolsPluginConfig keeps the tools plugin's fields as written, its
// policy, select and match blocks included, once they decode as one.
func compileToolsPluginConfig(c *Compiler, fields map[string]Value) (interface{}, bool) {
	raw := fieldsToMap(fields)
	payload, err := config.NewStructuredPayload(raw)
	if err == nil {
		err = payload.DecodeIntoStrict(&config.ToolsPluginConfig{})
	}
	if err != nil {
		c.addError(Position{}, "invalid tools configuration: %v; the tools plugin takes enabled, policy and select", err)
		return nil, false
	}
	return raw, true
}

func compilePromptCachePluginConfig(
	c *Compiler,
	fields map[string]Value,
) (interface{}, bool) {
	cfg, err := decodePromptCachePluginFields(fields)
	if err != nil {
		c.addError(Position{}, "%v", err)
		return nil, false
	}
	return cfg, true
}

func decodePromptCachePluginFields(
	fields map[string]Value,
) (*config.PromptCachePluginConfig, error) {
	payload, err := config.NewStructuredPayload(fieldsToMap(fields))
	if err != nil {
		return nil, fmt.Errorf("failed to encode plugin fields: %w", err)
	}
	cfg := &config.PromptCachePluginConfig{}
	if err := payload.DecodeIntoStrict(cfg); err != nil {
		return nil, fmt.Errorf("failed to decode plugin fields: %w", err)
	}
	if err := config.ValidatePromptCachePluginConfig(cfg); err != nil {
		return nil, err
	}
	return cfg, nil
}

func (c *Compiler) compileHeaderMutationPluginConfig(fields map[string]Value) config.HeaderMutationPluginConfig {
	return config.HeaderMutationPluginConfig{
		Add:    compileHeaderPairs(fields["add"]),
		Update: compileHeaderPairs(fields["update"]),
		Delete: stringArrayValue(fields["delete"]),
	}
}

func compileHeaderPairs(value Value) []config.HeaderPair {
	array, ok := value.(ArrayValue)
	if !ok {
		return nil
	}
	result := make([]config.HeaderPair, 0, len(array.Items))
	for _, item := range array.Items {
		object, ok := item.(ObjectValue)
		if !ok {
			continue
		}
		name, nameOK := getStringField(object.Fields, "name")
		value, valueOK := getStringField(object.Fields, "value")
		if nameOK && valueOK {
			result = append(result, config.HeaderPair{Name: name, Value: value})
		}
	}
	return result
}

func stringArrayValue(value Value) []string {
	array, ok := value.(ArrayValue)
	if !ok {
		return nil
	}
	result := make([]string, 0, len(array.Items))
	for _, item := range array.Items {
		if text, ok := item.(StringValue); ok {
			result = append(result, text.V)
		}
	}
	return result
}

// compileStrictPluginFields decodes a plugin's fields as the Router loads its
// configuration, refusing a field the payload does not declare.
func compileStrictPluginFields(c *Compiler, pluginType string, fields map[string]Value, target interface{}) (interface{}, bool) {
	payload, err := config.NewStructuredPayload(fieldsToMap(fields))
	if err == nil {
		err = payload.DecodeIntoStrict(target)
	}
	if err != nil {
		c.addError(Position{}, "invalid %s configuration: %v", pluginType, err)
		return nil, false
	}
	return target, true
}

func (c *Compiler) buildPluginConfigValue(pluginType string, fields map[string]Value) (interface{}, bool) {
	if fn, ok := pluginConfigCompilers[pluginType]; ok {
		return fn(c, fields)
	}
	if replacement, retired := config.RemovedPluginTypes[pluginType]; retired {
		c.addError(Position{}, "plugin %q was removed; write %s", pluginType, replacement)
		return nil, false
	}
	c.addError(Position{}, "unknown plugin type %q", pluginType)
	return nil, false
}

func (c *Compiler) compileSystemPromptPluginConfig(fields map[string]Value) config.SystemPromptPluginConfig {
	cfg := config.SystemPromptPluginConfig{}
	if v, ok := getStringField(fields, "system_prompt"); ok {
		cfg.SystemPrompt = v
	}
	if v, ok := getBoolField(fields, "enabled"); ok {
		cfg.Enabled = &v
	}
	if v, ok := getStringField(fields, "mode"); ok {
		cfg.Mode = v
	}
	return cfg
}

func (c *Compiler) compileRouterReplayPluginConfig(fields map[string]Value) (interface{}, bool) {
	// Preserve omission and explicit false/zero overrides. Serializing the
	// effective capture config here would replace inherited global defaults.
	raw := fieldsToMap(fields)
	var replay config.RouterReplayPluginConfig
	payload, err := config.NewStructuredPayload(raw)
	if err == nil {
		err = payload.DecodeIntoStrict(&replay)
	}
	if err == nil {
		err = replay.ValidatePromptCapture()
	}
	if err != nil {
		c.addError(Position{}, "invalid router_replay configuration: %v", err)
		return nil, false
	}
	return raw, true
}

func (c *Compiler) compileFastResponsePluginConfig(fields map[string]Value) config.FastResponsePluginConfig {
	cfg := config.FastResponsePluginConfig{}
	if v, ok := getBoolField(fields, "enabled"); ok {
		cfg.Enabled = &v
	}
	if v, ok := getStringField(fields, "message"); ok {
		cfg.Message = v
	}
	if v, ok := getBoolField(fields, "block"); ok {
		cfg.Block = v
	}
	return cfg
}

func compileRequestParamsPluginConfig(c *Compiler, fields map[string]Value) (interface{}, bool) {
	cfg, err := decodeRequestParamsPluginFields(fields)
	if err != nil {
		c.addError(Position{}, "%v", err)
		return nil, false
	}
	return cfg, true
}

func decodeRequestParamsPluginFields(fields map[string]Value) (*config.RequestParamsPluginConfig, error) {
	if value, exists := fields["default_max_tokens"]; exists {
		switch typed := value.(type) {
		case IntValue:
			if typed.V <= 0 {
				return nil, fmt.Errorf("request_params.default_max_tokens must be a positive integer or auto")
			}
		case StringValue:
			if typed.V != "auto" {
				return nil, fmt.Errorf("request_params.default_max_tokens must be a positive integer or auto")
			}
		default:
			return nil, fmt.Errorf("request_params.default_max_tokens must be a positive integer or auto")
		}
	}
	payload, err := config.NewStructuredPayload(fieldsToMap(fields))
	if err != nil {
		return nil, fmt.Errorf("invalid request_params configuration: %w", err)
	}
	cfg := &config.RequestParamsPluginConfig{}
	if err := payload.DecodeIntoStrict(cfg); err != nil {
		return nil, fmt.Errorf("invalid request_params configuration: %w", err)
	}
	if err := config.ValidateRequestParamsPluginConfig(cfg); err != nil {
		return nil, fmt.Errorf("invalid request_params configuration: %w", err)
	}
	return cfg, nil
}
