package extproc

import (
	"slices"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
)

// maxAgentTypeBytes bounds the subagent type or request class a header may
// name; a longer value names none.
const maxAgentTypeBytes = 128

// Read opt-in, caller-supplied routing hints independently of client identity.
// Keep only the normalized header for replay. Metadata is in the request body.
func (r *OpenAIRouter) captureRequestClass(ctx *RequestContext) {
	if r.Config == nil || ctx.requestClassHint != "" {
		return
	}
	input := r.Config.RoutingInput
	if input.RequestClassHeader != "" {
		ctx.requestClassHeader = config.AgentRequestClass(boundedHeader(ctx, input.RequestClassHeader))
		ctx.requestClassHint = ctx.requestClassHeader
	}
	if ctx.requestClassHint == "" && ctx.SemanticRequest != nil {
		ctx.requestClassHint = input.MetadataRequestClass(ctx.SemanticRequest.Metadata)
	}
}

// Only a recipe that declares recovery opts into inference. Explicit hints
// and native request classes take precedence. Leave requestClassHeader empty
// for inferred classes so replay must derive the same fact from the body.
func (r *OpenAIRouter) inferRecoveryClass(ctx *RequestContext) {
	recipe := ctx.Routing.SelectedRecipe()
	if recipe == nil || ctx.requestClassHint != "" || ctx.SemanticRequest == nil {
		return
	}
	for _, rule := range recipe.Profile.Signals.AgentRules {
		if !slices.Contains(rule.RequestClasses, config.AgentRequestClassRecovery) {
			continue
		}
		if classification.ToolRecoveryFollowup(ctx.SemanticRequest.Messages) &&
			agentFacts(ctx, r.Config.RouterLearning.Protection).RequestClass == "" {
			ctx.requestClassHint = config.AgentRequestClassRecovery
		}
		return
	}
}

// agentFacts is the agent a request belongs to, for the agent signal. A
// request is a subagent's exactly when protection reads an agent id for it,
// so a decision on the role holds under the key protection keeps, and the
// main agent's when it names a session and no agent. The type is the one the
// harness sends with a subagent's requests: Claude Code's
// x-claude-code-agent-type, Codex's x-openai-subagent. The request class is
// Claude Code's x-claude-code-request-class, or the class an OpenCode, Codex,
// OpenClaw or Antigravity call's built-in prompts show.
func agentFacts(ctx *RequestContext, cfg config.RouterLearningProtectionConfig) classification.AgentFacts {
	facts := classification.AgentFacts{Harness: requestHarness(ctx)}
	if facts.Harness == config.AgentHarnessClaudeCode {
		facts.RequestClass = boundedHeader(ctx, headers.XClaudeCodeRequestClass)
	}
	if agentID, _ := protectionAgentID(ctx, cfg); agentID != "" {
		facts.Role = config.AgentRoleSubagent
		facts.Type = subagentType(ctx, facts.Harness)
	} else if sessionID, _ := protectionSessionID(ctx, cfg); sessionID != "" {
		facts.Role = config.AgentRoleMain
	}
	if ctx.requestClassHint != "" {
		facts.RequestClass = ctx.requestClassHint
		return facts
	}
	subagent := facts.Role == config.AgentRoleSubagent
	switch facts.Harness {
	case config.AgentHarnessOpenCode:
		facts.RequestClass = openCodeRequestClass(ctx.SemanticRequest, subagent)
	case config.AgentHarnessCodex:
		facts.RequestClass = codexRequestClass(ctx, subagent)
	case config.AgentHarnessOpenClaw:
		facts.RequestClass = openClawRequestClass(ctx.SemanticRequest, subagent)
	case config.AgentHarnessAntigravity:
		facts.RequestClass = antigravityRequestClass(ctx.SemanticRequest, subagent)
	}
	return facts
}

func subagentType(ctx *RequestContext, harness string) string {
	header := ""
	switch harness {
	case config.AgentHarnessClaudeCode:
		header = headers.XClaudeCodeAgentType
	case config.AgentHarnessCodex:
		header = headers.XOpenAISubagent
	}
	return boundedHeader(ctx, header)
}

// boundedHeader is a header's trimmed value, empty when it is longer than a
// type or class may be.
func boundedHeader(ctx *RequestContext, header string) string {
	value := strings.TrimSpace(headerValueCI(ctx, header))
	if len(value) > maxAgentTypeBytes {
		return ""
	}
	return value
}
