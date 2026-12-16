package extproc

import (
	"encoding/json"
	"fmt"
	"slices"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// serverToolProviders are the catalog providers whose Messages backends take
// Anthropic server tools: Anthropic's own API, and an endpoint that names
// itself Anthropic-compatible, such as a gateway in front of it. A model
// server with a provider of its own, such as vllm, speaks the wire format
// without running them.
var serverToolProviders = []string{"anthropic", "anthropic-compatible"}

// hostedToolProvider is the catalog provider whose Responses backends run
// OpenAI's hosted tools, such as web search, without a model declaring it.
const hostedToolProvider = "openai"

// projectServerToolsForBackend keeps each server tool for a backend that runs
// it: an Anthropic one for a Messages backend of an Anthropic provider, and
// OpenAI's hosted web search for a Responses backend of OpenAI's provider or
// of a model whose capabilities name server_tools, as a gateway in front of
// OpenAI's models does. Any other backend would ignore or reject the tool:
//   - an Anthropic tool is refused by name before the request is sent;
//   - a hosted web search is left out when the operator accepts
//     tools.web_search, and refused otherwise.
//
// Selection and fallback pass over a backend that refuses, for one that runs
// the tool. History the tools left in an earlier turn goes only to a backend
// that reads it, and is sent without it elsewhere.
func (r *OpenAIRouter) projectServerToolsForBackend(
	ctx *RequestContext,
	request llmprotocol.Request,
	model string,
	target llmprotocol.WireFormat,
) (llmprotocol.Request, llmprotocol.Diagnostics, error) {
	if r == nil || r.Config == nil || !llmprotocol.UsesServerTools(request) {
		return request, nil, nil
	}
	provider := r.backendProviderType(model)
	runs := func(format llmprotocol.WireFormat) bool {
		switch format {
		case llmprotocol.AnthropicMessagesV1:
			return target == llmprotocol.AnthropicMessagesV1 && slices.Contains(serverToolProviders, provider)
		case llmprotocol.OpenAIResponsesV1:
			return target == llmprotocol.OpenAIResponsesV1 && r.runsHostedTools(model, provider)
		}
		return false
	}
	var diagnostics llmprotocol.Diagnostics
	tools := make([]llmprotocol.Tool, 0, len(request.Tools))
	dropped := false
	for _, tool := range request.Tools {
		switch {
		case tool.Kind != llmprotocol.ToolKindServer || runs(tool.ServerToolFormat()):
			tools = append(tools, tool)
		case tool.ServerToolFormat() != llmprotocol.OpenAIResponsesV1:
			return request, nil, serverToolRefusal(tool, model, provider, target)
		case slices.Contains(r.acceptedLosses(ctx), llmprotocol.LossyFieldWebSearchTool):
			dropped = true
		default:
			return request, nil, hostedToolRefusal(tool, model, provider, target)
		}
	}
	projected := request
	if dropped {
		projected.Tools = tools
		projected.Generation++ // The source envelope still carries the tool.
		diagnostics = llmprotocol.Diagnostics{{
			Source: request.Trusted.SourceFormat, Target: target, Field: llmprotocol.LossyFieldWebSearchTool,
			Action: llmprotocol.DiagnosticDropped, Reason: "the hosted web search tool is left out, so the model answers without searching",
		}}
	}
	projected, history := llmprotocol.ProjectServerToolHistory(projected, target, func(content llmprotocol.Content) bool {
		return runs(content.ServerToolFormat())
	})
	return projected, append(diagnostics, history...), nil
}

// runsHostedTools reports whether model's Responses backend runs OpenAI's
// hosted tools: OpenAI's own API does, and a gateway in front of OpenAI's
// models does when the model's capabilities name server_tools.
func (r *OpenAIRouter) runsHostedTools(model, provider string) bool {
	if provider == hostedToolProvider {
		return true
	}
	declared, ok := r.declaredModelCapabilities(model)
	return ok && declared.Supports(llmprotocol.CapabilityServerTools)
}

func (r *OpenAIRouter) backendProviderType(model string) string {
	_, backend, found, err := r.Config.ResolvePrimaryBackendForModel(model)
	if err != nil || !found {
		return ""
	}
	profile, err := r.Config.GetProviderProfileForEndpoint(backend)
	if err != nil || profile == nil {
		return ""
	}
	return profile.Type
}

func serverToolRefusal(tool llmprotocol.Tool, model, provider string, target llmprotocol.WireFormat) error {
	var definition struct {
		Type string `json:"type"`
	}
	_ = json.Unmarshal(tool.Raw, &definition)
	return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_server_tool", fmt.Sprintf(
		"Anthropic tool %q (%s) runs only on an Anthropic backend, and model %q is served by %s over %s",
		tool.Name, definition.Type, model, servedBy(provider), target), nil)
}

func hostedToolRefusal(tool llmprotocol.Tool, model, provider string, target llmprotocol.WireFormat) error {
	return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_tool", fmt.Sprintf(
		"Responses tool type %q runs only on a Responses backend that runs hosted tools, and model %q is served by %s over %s%s",
		tool.Name, model, servedBy(provider), target, llmprotocol.OptInHint(llmprotocol.LossyFieldWebSearchTool)), nil)
}

func servedBy(provider string) string {
	if provider == "" {
		return "a backend with no provider"
	}
	return "provider " + provider
}
