package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/sessiontelemetry"
)

// effortLadderConfig is a ladder whose first step raises the effort on the
// model the session holds before the next one changes the model.
const effortLadderConfig = `version: v0.5
providers:
  defaults:
    model: sonnet
  models:
    - name: sonnet
      api_format: messages
      reasoning: {family: claude-effort-adaptive}
      backend_refs: [{endpoint: 127.0.0.1:8000, provider: anthropic-compatible}]
    - name: opus
      api_format: messages
      reasoning: {family: claude-effort-adaptive}
      backend_refs: [{endpoint: 127.0.0.1:8001, provider: anthropic-compatible}]
recipes:
  - name: default
    signals:
      systemone:
        - name: role
          question:
            type: choice
            instructions: Where does the instruction move the conversation?
            choices: [{key: start}, {key: up}]
          input: {history_turns: 1, render: text}
    decisions:
      - name: up
        priority: 500
        rules: {type: systemone, name: role, label: up}
        modelRefs:
          - {model: sonnet, use_reasoning: true, reasoning_effort: medium, rung: 0}
          - {model: sonnet, use_reasoning: true, reasoning_effort: high, rung: 1}
          - {model: opus, use_reasoning: true, reasoning_effort: high, rung: 2}
        retention: {move: up}
      - name: start
        priority: 200
        rules: {type: systemone, name: role, label: start}
        modelRefs: [{model: sonnet, use_reasoning: true, reasoning_effort: medium}]
global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: {enabled: true, scope: conversation}
`

func sessionSnapshotOf(t *testing.T, router *OpenAIRouter, ctx *RequestContext) sessiontelemetry.RouterSessionSnapshot {
	t.Helper()
	identity, ok := router.protectionIdentity(ctx, router.Config.RouterLearning.Protection)
	require.True(t, ok)
	snapshot, ok := routerSessionSnapshotForKey(ctx, config.RoutingNamespaceKey(ctx.Routing.RecipeName(), identity.memoryKey))
	require.True(t, ok)
	return snapshot
}

// A ladder step that raises the effort keeps the model the session holds: the
// request goes to the same model at the higher effort, protection records the
// move, the session counts no model switch, and the next step up moves to the
// next model.
func TestAnEffortStepHoldsTheModel(t *testing.T) {
	router, _ := agentSessionRouter(t, effortLadderConfig, "start", "up", "up")
	session := &ladderSession{t: t, router: router}
	first := session.instruct("Plan the cache migration.")
	require.Equal(t, "sonnet", first.model)
	require.Equal(t, "medium", router.getReasoningEffort(first.ctx.decisionForCandidate(first.model), first.model))

	for index, step := range []struct {
		model, effort string
		switches      int
	}{{"sonnet", "high", 0}, {"opus", "high", 1}} {
		turn := session.instruct("That's wrong. Try again.")
		require.Equal(t, step.model, turn.model, "step %d", index+1)
		require.Equal(t, step.effort, router.getReasoningEffort(turn.ctx.decisionForCandidate(turn.model), turn.model), "step %d", index+1)
		policy, _ := turn.ctx.VSRLearningPolicies.Policy(routerLearningMethodProtection)
		require.Equal(t, routerLearningActionMoveUp, policy.Action, "step %d", index+1)
		snapshot := sessionSnapshotOf(t, router, turn.ctx)
		require.Equal(t, step.model, snapshot.CurrentModel, "step %d", index+1)
		require.Equal(t, step.switches, snapshot.SwitchCount, "step %d: an effort step is not a model switch", index+1)
	}
}
