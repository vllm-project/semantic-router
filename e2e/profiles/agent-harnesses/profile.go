// Package agentharnesses provides the e2e profile that replays sessions
// recorded from official installs of agent harnesses through the gateway and
// checks what the Router reads from each request: the harness, its sessions
// and subagents, its housekeeping calls, the turns it writes, and the holds
// that keep an instruction's step through tool turns and compactions.
package agentharnesses

import (
	"context"

	"github.com/vllm-project/semantic-router/e2e/pkg/framework"
	gatewaystack "github.com/vllm-project/semantic-router/e2e/pkg/stacks/gateway"
	_ "github.com/vllm-project/semantic-router/e2e/testcases"
)

type Profile struct {
	stack *gatewaystack.Stack
}

func NewProfile() *Profile {
	return &Profile{stack: gatewaystack.New(gatewaystack.Config{
		Name:                     "agent-harnesses",
		SemanticRouterValuesFile: "e2e/profiles/agent-harnesses/values.yaml",
		ResourceManifests: []string{
			"deploy/kubernetes/response-api/provider-mocker.yaml",
			"deploy/kubernetes/response-api/gwapi-resources.yaml",
		},
	})}
}

func (p *Profile) Name() string { return "agent-harnesses" }

func (p *Profile) Description() string {
	return "Replays recorded Claude Code, Codex CLI, OpenCode, OpenClaw, Antigravity, DeepSeek Harness, Pi and Copilot CLI sessions and checks harness identity, sessions, subagents, housekeeping, harness-written turns and compaction continuity"
}

func (p *Profile) Setup(ctx context.Context, opts *framework.SetupOptions) error {
	return p.stack.Setup(ctx, opts)
}

func (p *Profile) Teardown(ctx context.Context, opts *framework.TeardownOptions) error {
	return p.stack.Teardown(ctx, opts)
}

func (p *Profile) GetTestCases() []string {
	return []string{"agent-harness-recordings"}
}

func (p *Profile) GetServiceConfig() framework.ServiceConfig { return p.stack.ServiceConfig() }
