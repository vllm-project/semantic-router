package extproc

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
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
// OpenAI's models does. Either vendor's web search reaches a backend that
// runs the other's as that tool. Any other backend would ignore or reject the
// tool:
//   - a web search is left out when the operator accepts tools.web_search,
//     unless the request is made for it, as Claude Code's WebSearch call is;
//   - any other tool, or a web search without that, is refused by name
//     before the request is sent.
//
// Selection and fallback pass over a backend that refuses, for one that runs
// the tool, and over one that would leave out the tool a request is made for
// (preferHostedToolRunners). History the tools left in an earlier turn goes
// only to a backend that reads it, and is sent without it elsewhere.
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
	runs := r.serverToolRunner(model, provider, target)
	purpose := llmprotocol.ServerToolPurpose(request)
	projected, diagnostics, err := llmprotocol.ProjectServerTools(request, target, r.acceptedLosses(ctx), runs, func(tool llmprotocol.Tool) error {
		if tool.ServerToolFormat() == llmprotocol.OpenAIResponsesV1 {
			return hostedToolRefusal(tool, model, provider, target, purpose)
		}
		return serverToolRefusal(tool, model, provider, target, purpose)
	})
	if err != nil {
		return request, nil, err
	}
	projected, history := llmprotocol.ProjectServerToolHistory(projected, target, func(content llmprotocol.Content) bool {
		return runs(content.ServerToolFormat())
	})
	return projected, append(diagnostics, history...), nil
}

// serverToolRunner reports, by the wire format a server tool is written in,
// whether model's backend of provider runs it over target.
func (r *OpenAIRouter) serverToolRunner(model, provider string, target llmprotocol.WireFormat) func(llmprotocol.WireFormat) bool {
	return func(format llmprotocol.WireFormat) bool {
		switch format {
		case llmprotocol.AnthropicMessagesV1:
			return target == llmprotocol.AnthropicMessagesV1 && slices.Contains(serverToolProviders, provider)
		case llmprotocol.OpenAIResponsesV1:
			return target == llmprotocol.OpenAIResponsesV1 && r.runsHostedTools(model, provider)
		}
		return false
	}
}

// lostServerTools are the request's server tools that model's backend runs
// neither as written nor as the other vendor's web search: those it would
// leave out or refuse.
func (r *OpenAIRouter) lostServerTools(request llmprotocol.Request, model string) []llmprotocol.Tool {
	if r == nil || r.Config == nil {
		return nil
	}
	target, err := wireFormatForModel(r.Config.GetModelAPIFormat(model))
	if err != nil {
		return nil
	}
	runs := r.serverToolRunner(model, r.backendProviderType(model), target)
	var lost []llmprotocol.Tool
	for _, tool := range request.Tools {
		if tool.Kind != llmprotocol.ToolKindServer || runs(tool.ServerToolFormat()) {
			continue
		}
		if translated, ok := llmprotocol.TranslateWebSearchTool(tool, target); ok && runs(translated.ServerToolFormat()) {
			continue
		}
		lost = append(lost, tool)
	}
	return lost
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

func serverToolRefusal(tool llmprotocol.Tool, model, provider string, target llmprotocol.WireFormat, purpose bool) error {
	if llmprotocol.IsWebSearchTool(tool) {
		return searchRefusal(llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_server_tool", fmt.Sprintf(
			"Anthropic tool %q (%s) runs only on a backend that runs Anthropic's or OpenAI's web search, and model %q is served by %s over %s%s",
			tool.Name, llmprotocol.ServerToolType(tool), model, servedBy(provider), target, llmprotocol.WebSearchHint(purpose)), nil), purpose, tool)
	}
	return llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_server_tool", fmt.Sprintf(
		"Anthropic tool %q (%s) runs only on an Anthropic backend, and model %q is served by %s over %s",
		tool.Name, llmprotocol.ServerToolType(tool), model, servedBy(provider), target), nil)
}

func hostedToolRefusal(tool llmprotocol.Tool, model, provider string, target llmprotocol.WireFormat, purpose bool) error {
	return searchRefusal(llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, "unsupported_tool", fmt.Sprintf(
		"Responses tool type %q runs only on a Responses backend that runs hosted tools, or as Anthropic's web search, and model %q is served by %s over %s%s",
		tool.Name, model, servedBy(provider), target, llmprotocol.WebSearchHint(purpose)), nil), purpose, tool)
}

// searchRefusal is refusal itself, or, for a request made for the web
// search, the search's failure the client is answered with instead.
func searchRefusal(refusal *llmprotocol.ProtocolError, purpose bool, tools ...llmprotocol.Tool) error {
	if !purpose || slices.ContainsFunc(tools, func(tool llmprotocol.Tool) bool { return !llmprotocol.IsWebSearchTool(tool) }) {
		return refusal
	}
	return &searchUnavailable{refusal: refusal, tools: tools}
}

// hostedToolRouteRefusal refuses a request made for its server tools that no
// candidate of its decision runs, in any form: each of considered, the
// candidates other checks left, refused them. It names the decision and the
// tools, and that the setting accepting a web search's loss never drops a
// tool the request is made for; a web search is answered as unavailable
// instead (searchUnavailable), and each candidate is noted as passed over.
// Nil for a turn that merely carries the tools, which keeps its first
// candidate's refusal, and when a candidate runs them and was excluded for
// another reason.
func (r *OpenAIRouter) hostedToolRouteRefusal(ctx *RequestContext, request *llmprotocol.Request, decisionName string, considered []config.ModelRef) error {
	if request == nil || len(considered) == 0 || !llmprotocol.ServerToolPurpose(*request) {
		return nil
	}
	var lost []llmprotocol.Tool
	for _, ref := range considered {
		missing := r.lostServerTools(*request, ref.Model)
		if len(missing) == 0 {
			return nil
		}
		for _, tool := range missing {
			if !slices.ContainsFunc(lost, func(seen llmprotocol.Tool) bool { return seen.Name == tool.Name }) {
				lost = append(lost, tool)
			}
		}
	}
	code, hint := "unsupported_server_tool", ""
	if lost[0].ServerToolFormat() == llmprotocol.OpenAIResponsesV1 {
		code = "unsupported_tool"
	}
	if slices.ContainsFunc(lost, llmprotocol.IsWebSearchTool) {
		hint = llmprotocol.WebSearchHint(true)
	}
	refusal := searchRefusal(llmprotocol.NewError(llmprotocol.ErrorUnsupportedFeature, code, fmt.Sprintf(
		"no model of decision %q runs the request's %s%s", decisionName, describeServerTools(lost), hint), nil), true, lost...)
	var unavailable *searchUnavailable
	if errors.As(refusal, &unavailable) && ctx != nil {
		for _, ref := range considered {
			ctx.notePassOver(hostedToolPassOver{
				model: candidateModelIdentity(ref), field: llmprotocol.LossyFieldWebSearchTool,
				reason: "runs no " + describeServerTools(r.lostServerTools(*request, ref.Model)),
			})
		}
	}
	return refusal
}

// describeServerTools names tools by type: web search, or the server tools.
func describeServerTools(tools []llmprotocol.Tool) string {
	types := make([]string, 0, len(tools))
	for _, tool := range tools {
		types = append(types, llmprotocol.ServerToolType(tool))
	}
	if !slices.ContainsFunc(tools, func(tool llmprotocol.Tool) bool { return !llmprotocol.IsWebSearchTool(tool) }) {
		return "web search (" + strings.Join(types, ", ") + ")"
	}
	return "server tools (" + strings.Join(types, ", ") + ")"
}

// serverToolField is the field a passed-over candidate could not carry:
// tools.web_search for a web search, and tools.<type> for any other tool.
func serverToolField(tool llmprotocol.Tool) string {
	if llmprotocol.IsWebSearchTool(tool) {
		return llmprotocol.LossyFieldWebSearchTool
	}
	return "tools." + llmprotocol.ServerToolType(tool)
}

func servedBy(provider string) string {
	if provider == "" {
		return "a backend with no provider"
	}
	return "provider " + provider
}
