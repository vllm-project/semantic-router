package extproc

import (
	"encoding/json"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
)

const effortLadderSignals = `        - {name: effortstart, operator: OR, keywords: ["EFFORTSTART"], case_sensitive: true}
        - {name: effortup, operator: OR, keywords: ["EFFORTUP"], case_sensitive: true}
`

// effortLadderDecisions start an instruction on Claude at medium and move a
// rejected one up a ladder of Claude medium, Claude high and GPT high.
const effortLadderDecisions = `      - name: effort-up
        priority: 300
        rules: {operator: AND, conditions: [{type: keyword, name: effortup}]}
        modelRefs:
          - {model: effort-claude, use_reasoning: true, reasoning_effort: medium, rung: 0}
          - {model: effort-claude, use_reasoning: true, reasoning_effort: high, rung: 1}
          - {model: effort-gpt, use_reasoning: true, reasoning_effort: high, rung: 2}
        retention: {move: up}
      - name: effort-start
        priority: 300
        rules: {operator: AND, conditions: [{type: keyword, name: effortstart}]}
        modelRefs: [{model: effort-claude, use_reasoning: true, reasoning_effort: medium}]
`

// withEffortLadder adds the effort models and the ladder decisions above.
func withEffortLadder(policy string) func(string) string {
	return func(cfg string) string {
		cfg = withEffortRoutes(policy)(cfg)
		cfg = strings.Replace(cfg, "        - {name: effortgpt,", effortLadderSignals+"        - {name: effortgpt,", 1)
		return strings.Replace(cfg, "      - name: effort-gpt\n", effortLadderDecisions+"      - name: effort-gpt\n", 1)
	}
}

// effortSession sends an agent session's instructions on the Messages API,
// each with the conversation before it, and the effort the client sets.
type effortSession struct {
	h        *servedModelHarness
	effort   string
	messages []map[string]any
}

func (s *effortSession) instruct(t *testing.T, text string) servedCall {
	t.Helper()
	if len(s.messages) > 0 {
		s.messages = append(s.messages, agentAssistantText("Done."))
	}
	s.messages = append(s.messages, agentUserText(text))
	body := map[string]any{"model": "vllm-sr/auto", "max_tokens": 2048, "messages": s.messages}
	if s.effort != "" {
		body["output_config"] = map[string]any{"effort": s.effort}
	}
	encoded, err := json.Marshal(body)
	require.NoError(t, err)
	return s.h.send(t, "/v1/messages", string(encoded), routing.HeaderField{Name: "x-claude-code-session-id", Value: "effort-ladder"})
}

// sentEffort is the effort a provider request carried: Claude's
// output_config.effort or OpenAI's reasoning_effort.
func sentEffort(t *testing.T, call servedCall) string {
	t.Helper()
	require.Len(t, call.bodies, 1)
	if effort, ok := upstreamField(t, call.bodies[0], "output_config", "effort").(string); ok {
		return effort
	}
	effort, _ := call.bodies[0]["reasoning_effort"].(string)
	return effort
}

// Each response names the (model, effort) step it ran at and the move that
// took it there, and the Replay record keeps both with the effort's source
// and the reasoning tokens the provider's usage reported; a buffered
// response carries those tokens in a header too. The harness protects under
// scope session, whose hold of the current model does not keep a move from
// its next step.
func TestTheResponseNamesTheStepTheMoveAndTheReasoningTokens(t *testing.T) {
	session := &effortSession{h: newServedModelHarness(t, withEffortLadder(""))}
	for _, step := range []struct {
		text, model, effort, move, tokens string
	}{
		{"EFFORTSTART plan the migration", "effort-claude", "medium", headers.LadderMoveFresh, "40"},
		{"EFFORTUP that is wrong", "effort-claude", "high", headers.LadderMoveEffortUp, "40"},
		{"EFFORTUP still wrong", "effort-gpt", "high", headers.LadderMoveModelUp, "60"},
	} {
		call := session.instruct(t, step.text)
		require.Equal(t, 200, call.status, step.text)
		require.Equal(t, step.effort, sentEffort(t, call), step.text)
		require.Equal(t, step.model, call.header.Get(headers.VSRSelectedModel), step.text)
		require.Equal(t, step.effort, call.header.Get(headers.VSRSelectedReasoningEffort), step.text)
		require.Equal(t, step.move, call.header.Get(headers.VSRLadderMove), step.text)
		require.Equal(t, step.tokens, call.header.Get(headers.VSRReasoningTokens), step.text)
		require.Equal(t, step.effort, call.record.ReasoningEffort, step.text)
		require.Equal(t, "route", call.record.ReasoningEffortSource, step.text)
		require.Equal(t, step.move, call.record.LadderMove, step.text)
		require.NotNil(t, call.record.CostAccounting, step.text)
		require.NotNil(t, call.record.CostAccounting.ReasoningTokens, step.text)
		require.Equal(t, step.tokens, strconv.Itoa(*call.record.CostAccounting.ReasoningTokens), step.text)
	}
}

// Under reasoning_effort_policy: when_client_unset the client's effort goes
// to every model, as each model's levels take it, while the session still
// moves along the ladder's steps: an effort step keeps the model, the next
// step changes it.
func TestAClientsEffortRidesTheLadderUnderTheOptOut(t *testing.T) {
	session := &effortSession{h: newServedModelHarness(t, withEffortLadder(""), withEntrypointEffortPolicy("when_client_unset")), effort: "low"}
	for _, step := range []struct {
		text, model, move string
	}{
		{"EFFORTSTART plan the migration", "effort-claude", headers.LadderMoveFresh},
		{"EFFORTUP that is wrong", "effort-claude", headers.LadderMoveEffortUp},
		{"EFFORTUP still wrong", "effort-gpt", headers.LadderMoveModelUp},
	} {
		call := session.instruct(t, step.text)
		require.Equal(t, "low", sentEffort(t, call), step.text)
		require.Equal(t, step.model, call.header.Get(headers.VSRSelectedModel), step.text)
		require.Equal(t, "low", call.header.Get(headers.VSRSelectedReasoningEffort), step.text)
		require.Equal(t, step.move, call.header.Get(headers.VSRLadderMove), step.text)
		require.Equal(t, "client", call.record.ReasoningEffortSource, step.text)
	}
}

// Under reasoning_effort_policy: never the Router writes no reasoning: the
// decision's effort, the clamp to a family's levels and the family's off
// switch all leave a request as its client sent it, as for a model without
// a reasoning family, while the response still names the effort it carried.
func TestTheNeverPolicyLeavesTheClientsReasoningAsSent(t *testing.T) {
	h := newServedModelHarness(t, withEffortRoutes(""), withEntrypointEffortPolicy("never"))
	adaptive := h.send(t, "/v1/messages", `{"model":"vllm-sr/auto","max_tokens":2048,"thinking":{"type":"adaptive"},"output_config":{"effort":"low"},"messages":[{"role":"user","content":"EFFORTCLAUDE question"}]}`)
	require.Equal(t, "low", upstreamField(t, adaptive.bodies[0], "output_config", "effort"))
	require.Equal(t, "adaptive", upstreamField(t, adaptive.bodies[0], "thinking", "type"))
	require.Equal(t, "low", adaptive.header.Get(headers.VSRSelectedReasoningEffort))
	require.Equal(t, "client", adaptive.record.ReasoningEffortSource)

	unset := h.send(t, "/v1/messages", effortRequest("EFFORTCLAUDE question", ""))
	require.Nil(t, unset.bodies[0]["thinking"], "the decision's reasoning is not written")
	require.Nil(t, unset.bodies[0]["output_config"])
	require.Empty(t, unset.header.Get(headers.VSRSelectedReasoningEffort))
	require.Empty(t, unset.record.ReasoningMode)

	unclamped := h.send(t, "/v1/chat/completions", effortRequest("EFFORTGEMINI question", `,"reasoning_effort":"xhigh"`))
	require.Equal(t, "xhigh", unclamped.bodies[0]["reasoning_effort"], "a client's effort is not clamped")
}

// Under when_client_unset a client that turns thinking off has made its
// choice, as Claude Code's housekeeping calls do: the request goes with
// thinking off, not at the decision's effort.
func TestAClientsThinkingOffIsItsChoiceUnderTheOptOut(t *testing.T) {
	body := `{"model":"vllm-sr/auto","max_tokens":2048,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"EFFORTCLAUDE question"}]}`
	kept := newServedModelHarness(t, withEffortRoutes("when_client_unset")).send(t, "/v1/messages", body)
	require.Equal(t, "disabled", upstreamField(t, kept.bodies[0], "thinking", "type"))
	require.Nil(t, upstreamField(t, kept.bodies[0], "output_config", "effort"))

	replaced := newServedModelHarness(t, withEffortRoutes("")).send(t, "/v1/messages", body)
	require.Equal(t, "high", upstreamField(t, replaced.bodies[0], "output_config", "effort"), "the default policy applies the decision's effort")
}

// Under when_client_unset a Chat or Responses client's effort of none is its
// thinking turned off: on a Messages route it takes the same off projection
// as the default policy, instead of an effort Messages cannot carry.
func TestAKeptEffortOfNoneTurnsMessagesThinkingOff(t *testing.T) {
	for path, body := range map[string]string{
		"/v1/chat/completions": effortRequest("EFFORTCLAUDE question", `,"reasoning_effort":"none"`),
		"/v1/responses":        `{"model":"vllm-sr/auto","max_output_tokens":2048,"reasoning":{"effort":"none"},"input":"EFFORTCLAUDE question"}`,
	} {
		call := newServedModelHarness(t, withEffortRoutes("when_client_unset")).send(t, path, body)
		require.Equal(t, 200, call.status, path)
		require.Equal(t, "disabled", upstreamField(t, call.bodies[0], "thinking", "type"), path)
		require.Nil(t, upstreamField(t, call.bodies[0], "output_config", "effort"), path)
	}
}
