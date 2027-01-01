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
		return compilePluginFields(c, "system_prompt", fields)
	},
	"response_cache": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return compilePluginFields(c, "response_cache", fields)
	},
	"context": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return compilePluginFields(c, "context", fields)
	},
	"prompt_cache": compilePromptCachePluginConfig,
	// masking decodes its fields as written: hand-mapping them would only add
	// a place to forget one (#3566).
	"masking": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return compilePluginFields(c, "masking", fields)
	},
	"response_guard": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return compilePluginFields(c, "response_guard", fields)
	},
	"header_mutation": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return compilePluginFields(c, "header_mutation", fields)
	},
	"router_replay": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return c.compileRouterReplayPluginConfig(fields)
	},
	"fast_response": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return compilePluginFields(c, "fast_response", fields)
	},
	"request_params": func(c *Compiler, fields map[string]Value) (interface{}, bool) {
		return compilePluginFields(c, "request_params", fields)
	},
	"tools": compileToolsPluginConfig,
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
	if _, err := decodePromptCachePluginFields(fields); err != nil {
		c.addError(Position{}, "%v", err)
		return nil, false
	}
	return fieldsToMap(fields), true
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

// compilePluginFields keeps a plugin's fields as written, once they decode as
// the Router decodes them at load: a type that refuses a field it does not
// declare refuses it here too. A plugin merges field by field into the one it
// inherits: encoding the decoded struct instead would write enabled: false
// where the fields leave it to the plugin below, and drop a false, 0 or [] that
// overrides it.
func compilePluginFields(c *Compiler, pluginType string, fields map[string]Value) (interface{}, bool) {
	raw := fieldsToMap(fields)
	spec, _ := config.DecisionPlugins.Lookup(pluginType)
	payload, err := config.NewStructuredPayload(raw)
	if err == nil {
		decode := payload.DecodeInto
		if spec.Strict {
			decode = payload.DecodeIntoStrict
		}
		err = decode(spec.NewPayload())
	}
	if err != nil {
		c.addError(Position{}, "invalid %s configuration: %v", pluginType, err)
		return nil, false
	}
	return raw, true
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
