package dsl

import (
	"fmt"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func (v *Validator) checkRequestParamsPluginRefConstraints(plugin *PluginRef) {
	for _, template := range v.prog.Plugins {
		if template.Name != plugin.Name {
			continue
		}
		if config.NormalizeDecisionPluginType(template.PluginType) != config.DecisionPluginRequestParams {
			return
		}
		if len(plugin.Fields) == 0 {
			return
		}
		fields := make(map[string]Value, len(template.Fields)+len(plugin.Fields))
		for name, value := range template.Fields {
			fields[name] = value
		}
		for name, value := range plugin.Fields {
			fields[name] = value
		}
		v.checkRequestParamsPluginConstraints(plugin.Pos, fields)
		return
	}
	if config.NormalizeDecisionPluginType(plugin.Name) == config.DecisionPluginRequestParams {
		v.checkRequestParamsPluginConstraints(plugin.Pos, plugin.Fields)
	}
}

func (v *Validator) checkRequestParamsPluginConstraints(
	position Position,
	fields map[string]Value,
) {
	if _, err := decodeRequestParamsPluginFields(fields); err != nil {
		v.addDiag(DiagConstraint, position, err.Error(), nil)
	}
}

func (v *Validator) checkRouteModelRefConstraints(route *RouteDecl, context string) {
	for _, mr := range route.Models {
		if mr.RequestParams == nil {
			continue
		}
		if _, err := decodeRequestParamsPluginFields(mr.RequestParams); err != nil {
			v.addDiag(DiagConstraint, mr.Pos, fmt.Sprintf("%s MODEL %q: %v", context, mr.Model, err), nil)
		}
	}
}
