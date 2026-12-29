package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/latency"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// loopMoves are a client's loop on one model and the model it goes on with.
var loopMoves = []struct {
	name     string
	client   llmprotocol.WireFormat
	from, to string
}{
	{"claude to claude", llmprotocol.AnthropicMessagesV1, "claude-a", "claude-b"},
	{"claude to chat", llmprotocol.AnthropicMessagesV1, "claude-a", "chat-a"},
	{"responses to responses", llmprotocol.OpenAIResponsesV1, "gpt-a", "gpt-b"},
	{"chat to chat", llmprotocol.OpenAIChatV1, "chat-a", "chat-b"},
}

// withOnly is a new version of the recipe whose work decision lists only the
// models given.
func withOnly(t *testing.T, models ...string) func(string) string {
	t.Helper()
	return func(cfg string) string {
		start := strings.Index(cfg, "modelRefs: [")
		require.Positive(t, start)
		end := start + strings.Index(cfg[start:], "]")
		return cfg[:start] + "modelRefs: [{model: " + strings.Join(models, "}, {model: ") + "}" + cfg[end:]
	}
}

// loopRelease is why Replay says the request's loop was let go of its model.
func loopRelease(call servedCall) string { return sessionPolicyString(call.record, "loop_release") }

// A new version of a recipe no longer lists the model a tool loop runs on, and
// the loop's decision keeps its name: the loop goes on with a model the
// decision lists, once, and is held there.
func TestALoopWhoseModelLeftTheRecipeGoesOn(t *testing.T) {
	for _, tc := range loopMoves {
		t.Run(tc.name, func(t *testing.T) {
			agent := newLoopAgent(t, tc.client, withLoopModels(tc.from, tc.to))
			require.Equal(t, []string{tc.from}, agent.instruct(t, "WORK through the files").called)
			require.Equal(t, []string{tc.from}, agent.toolTurn(t, "package a").called)

			agent.h.load(t, withOnly(t, tc.to))
			logs := observeRouterEvents(t)
			moved := agent.toolTurn(t, "package b")
			require.Equal(t, http.StatusOK, moved.status, string(moved.body))
			require.Equal(t, []string{tc.to}, moved.called)
			require.Equal(t, selection.LoopReleaseNotListed, loopRelease(moved))
			require.Equal(t, tc.from, sessionPolicyString(moved.record, "current_model"))
			require.Equal(t, selection.LoopReleaseNotListed, moved.record.Learning.Protection.LoopRelease)
			released := logs.FilterMessage("tool_loop_released").All()
			require.Len(t, released, 1, "the log says it once")
			for field, want := range map[string]string{"decision": "work", "from": tc.from, "to": tc.to, "reason": selection.LoopReleaseNotListed} {
				require.Equal(t, want, released[0].ContextMap()[field], field)
			}

			for range 2 {
				held := agent.toolTurn(t, "package c")
				require.Equal(t, []string{tc.to}, held.called)
				require.Equal(t, toolTurnHoldReason, protectionReason(held), "the loop is held on its new model")
				require.Empty(t, loopRelease(held))
			}
		})
	}
}

// What the next model gets of a loop it takes over, its thinking and its
// tool-call ids, is what it gets after a decision drift: the blocks of the turn
// in progress, and an id in the form the client holds unless the model gave it.
func TestALoopReachesItsNextModelAsAfterADecisionDrift(t *testing.T) {
	for _, tc := range loopMoves {
		t.Run(tc.name, func(t *testing.T) {
			next := func(edits ...func(string) string) string {
				agent := newLoopAgent(t, tc.client, withLoopModels(tc.from, tc.to))
				agent.instruct(t, "WORK through the files")
				agent.toolTurn(t, "package a")
				agent.h.load(t, append(edits, withOnly(t, tc.to))...)
				moved := agent.toolTurn(t, "package b")
				require.Equal(t, []string{tc.to}, moved.called, string(moved.body))
				sent, err := json.Marshal(moved.bodies[0])
				require.NoError(t, err)
				return string(sent)
			}
			sent := next()
			require.Equal(t, next(replacing(t, "      - name: work\n", "      - name: renamed\n")), sent)

			switch tc.to {
			case "claude-b":
				require.Contains(t, sent, "sig-claude-a-1")
				require.Contains(t, sent, "sig-claude-a-2")
			case "chat-a":
				require.Contains(t, sent, "Reading on.")
				require.NotContains(t, sent, "sig-claude-a")
				require.Equal(t, 2, strings.Count(sent, "toolu_claude-a_1"), "the call and its result")
			case "gpt-b":
				require.Contains(t, sent, "enc-gpt-a-2")
				require.Equal(t, 2, strings.Count(sent, `"call_gpt-a_1"`))
			case "chat-b":
				require.NotContains(t, sent, "sig+", "another model's state stays out of the ids")
				require.Equal(t, 2, strings.Count(sent, shortToolCallID(signedCallID("chat-a", 1), llmprotocol.OpenAIChatV1)))
			}
		})
	}
}

// A model the decision still lists cannot serve one request of the loop: here
// a tool result holds a picture, which it cannot see. The loop goes on with a
// model that can, and stays there.
func TestALoopWhoseModelCannotServeATurnGoesOn(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"),
		replacing(t, "    - name: claude-a\n", "    - name: claude-a\n      capabilities: [chat, tools, reasoning]\n"))
	require.Equal(t, []string{"claude-a"}, agent.instruct(t, "WORK through the screenshots").called)
	moved := agent.toolTurn(t, []any{map[string]any{
		"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": onePixelPNG},
	}})
	require.Equal(t, http.StatusOK, moved.status, string(moved.body))
	require.Equal(t, []string{"claude-b"}, moved.called)
	require.Equal(t, selection.LoopReleaseNotAdmitted, loopRelease(moved))
	require.Equal(t, []string{"claude-b"}, agent.toolTurn(t, "package a").called)
}

// The other limits of a recipe with candidate requirements move a loop on too:
// here its model now writes less than the client asks for, which no shorter
// prompt would change.
func TestALoopWhoseModelTakesLessOutputGoesOn(t *testing.T) {
	limits := func(limit int) string {
		return fmt.Sprintf("    - name: claude-a\n      context_window_size: 100000\n      max_output_tokens: %d\n", limit)
	}
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"),
		replacing(t, "  - name: agent\n", "  - name: agent\n    candidate_requirements: {context: known_limits}\n"),
		replacing(t, "    - name: claude-a\n", limits(1000)),
		replacing(t, "    - name: claude-b\n", "    - name: claude-b\n      context_window_size: 100000\n      max_output_tokens: 1000\n"))
	require.Equal(t, []string{"claude-a"}, agent.instruct(t, "WORK through the files").called)
	agent.h.load(t, replacing(t, limits(1000), limits(100)))
	moved := agent.toolTurn(t, "package a")
	require.Equal(t, http.StatusOK, moved.status, string(moved.body))
	require.Equal(t, []string{"claude-b"}, moved.called)
	require.Equal(t, selection.LoopReleaseNotAdmitted, loopRelease(moved))
}

// A decision's algorithm filters its candidates, here by their latency. A turn
// that is evaluated again leaves a model it drops and goes on; a held turn does
// not run the algorithm and keeps its model, with the progress gate on as well.
func TestAnAlgorithmsFilterMovesOnlyALoopItRunsFor(t *testing.T) {
	for hold, want := range map[string]string{"true": "claude-a", "false": "claude-b"} {
		t.Run("hold "+hold, func(t *testing.T) {
			for _, reset := range []func(){latency.ResetTTFT, latency.ResetTPOT} {
				reset()
				t.Cleanup(reset)
			}
			agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"),
				replacing(t, "modelRefs: [{model: claude-a}, {model: claude-b}]\n", "modelRefs: [{model: claude-a}, {model: claude-b}]\n"+
					"        algorithm: {type: multi_factor, multi_factor: {weights: {latency: 1}, slo: {max_ttft_ms: 1000}}}\n"),
				replacing(t, "hold_decision_on_tool_turns: true", "hold_decision_on_tool_turns: "+hold+", tuning: {progress_gate: {enabled: true, mode: observe}}"))
			require.Equal(t, []string{"claude-a"}, agent.instruct(t, "WORK through the files").called)
			latency.UpdateTTFT("claude-a", 5)
			next := agent.toolTurn(t, "package a")
			require.Equal(t, http.StatusOK, next.status, string(next.body))
			require.Equal(t, []string{want}, next.called)
		})
	}
}

// withWindows gives each model named a context window.
func withWindows(t *testing.T, windows map[string]int) func(string) string {
	t.Helper()
	return func(cfg string) string {
		for model, window := range windows {
			cfg = replacing(t, "    - name: "+model+"\n", fmt.Sprintf("    - name: %s\n      context_window_size: %d\n", model, window))(cfg)
		}
		return cfg
	}
}

// A loop that outgrew its model's window gets the error its client compacts
// on, though the decision lists a wider model, with the window and the count of
// the model it runs on. It keeps that model, and goes on there once its history
// is shorter.
func TestALoopThatOutgrewItsModelIsToldToCompact(t *testing.T) {
	for _, tc := range loopMoves {
		t.Run(tc.name, func(t *testing.T) {
			agent := newLoopAgent(t, tc.client, withLoopModels(tc.from, tc.to), withWindows(t, map[string]int{tc.from: 2000, tc.to: 100_000}))
			require.Equal(t, []string{tc.from}, agent.instruct(t, "WORK through the files").called)

			kept := len(agent.history)
			agent.answer(strings.Repeat(englishSentence, 400))
			refused := agent.exchange(t)
			require.Equal(t, http.StatusBadRequest, refused.status, string(refused.body))
			require.Empty(t, refused.called)
			var reply struct {
				Error struct{ Code, Message string } `json:"error"`
			}
			require.NoError(t, json.Unmarshal(refused.body, &reply))
			if tc.client == llmprotocol.AnthropicMessagesV1 {
				require.Regexp(t, `^prompt is too long: \d+ tokens > 2000 maximum$`, reply.Error.Message)
			} else {
				require.Contains(t, reply.Error.Message, "This model's maximum context length is 2000 tokens.")
				require.Equal(t, "context_length_exceeded", reply.Error.Code)
			}

			agent.history = agent.history[:kept]
			shorter := agent.toolTurn(t, "package a")
			require.Equal(t, []string{tc.from}, shorter.called, "the refusal moved nothing")
			require.Equal(t, toolTurnHoldReason, protectionReason(shorter))
		})
	}
}

// The other refusals of a loop for its length say so in the words agents know
// as well: by the budget of a recipe with candidate requirements, and by final
// admission, which holds the prompt beside the output the client asks for.
func TestEveryLengthRefusalOfALoopIsOneAgentsKnow(t *testing.T) {
	for name, edits := range map[string][]func(string) string{
		"candidate requirements": {
			replacing(t, "  - name: agent\n", "  - name: agent\n    candidate_requirements: {context: known_limits}\n"),
			replacing(t, "    - name: claude-a\n", "    - name: claude-a\n      max_output_tokens: 1500\n"),
			replacing(t, "    - name: claude-b\n", "    - name: claude-b\n      max_output_tokens: 1500\n"),
		},
		"final admission": nil,
	} {
		t.Run(name, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, append([]func(string) string{
				withLoopModels("claude-a", "claude-b"), withWindows(t, map[string]int{"claude-a": 2000, "claude-b": 100_000}),
			}, edits...)...)
			agent.maxTokens = 1500
			require.Equal(t, []string{"claude-a"}, agent.instruct(t, "WORK through the files").called)
			agent.answer(strings.Repeat(englishSentence, 60))
			refused := agent.exchange(t)
			require.Equal(t, http.StatusBadRequest, refused.status, string(refused.body))
			require.Empty(t, refused.called)
			require.Contains(t, string(refused.body), `"message":"prompt is too long: `)
		})
	}
}

// A model that is gone from the recipe is gone, however long the prompt, and
// another decision may have room for a loop that its own has none for: the loop
// goes on with a model that holds it.
func TestALongLoopWhoseModelLeftIsNotToldToCompact(t *testing.T) {
	for name, edit := range map[string]func(string) string{
		"model left":       withOnly(t, "claude-b"),
		"another decision": replacing(t, "      - name: work\n", "      - name: renamed\n"),
	} {
		t.Run(name, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"), withWindows(t, map[string]int{"claude-a": 2000, "claude-b": 100_000}))
			agent.instruct(t, "WORK through the files")
			agent.h.load(t, edit)
			moved := agent.toolTurn(t, strings.Repeat(englishSentence, 400))
			require.Equal(t, []string{"claude-b"}, moved.called, string(moved.body))
		})
	}
}

// The Router cannot count a prompt with a file in it, and its estimate is no
// proof that the prompt is too long for the loop's model: the loop stays, with
// its decision held and without the hold, and the model has the last word. So
// does a turn the agent's harness wrote, which goes on with the instruction. A
// decision that only observes protection selects by the estimate, as before.
func TestAnEstimateDoesNotMoveALoop(t *testing.T) {
	for _, tc := range []struct{ name, hold, mode, want string }{
		{"held", "true", "apply", "claude-a"},
		{"evaluated", "false", "apply", "claude-a"},
		{"observed", "true", "observe", "claude-b"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "chat-a", "claude-b"),
				withWindows(t, map[string]int{"claude-a": 20_000, "chat-a": 20_000, "claude-b": 100_000}),
				replacing(t, "      - name: work\n", "      - name: work\n        adaptations: {protection: {mode: "+tc.mode+"}}\n"),
				replacing(t, "hold_decision_on_tool_turns: true", "hold_decision_on_tool_turns: "+tc.hold))
			require.Equal(t, []string{"claude-a"}, agent.instruct(t, "WORK through the report").called)
			agent.answer([]any{map[string]any{
				"type": "document", "source": map[string]any{"type": "base64", "media_type": "application/pdf", "data": strings.Repeat("QUJD", 10_000)},
			}})
			before := len(agent.history)
			read := agent.send(t)
			require.Equal(t, http.StatusOK, read.status, string(read.body))
			require.Equal(t, []string{tc.want}, read.called)
			if tc.name != "held" {
				return
			}
			require.Equal(t, []any{"claude-a", "claude-b"}, read.record.SessionPolicy["candidate_models"], "the estimate still leaves out other models")
			agent.history = append(agent.history[:before], agentAssistantText("The report is long."),
				agentUserText("<task-notification>\n<task-id>b1</task-id>\n<status>completed</status>\n</task-notification>"))
			notified := agent.send(t)
			require.Equal(t, []string{"claude-a"}, notified.called)
			require.Equal(t, harnessTurnHoldReason, protectionReason(notified))
		})
	}
}

// A loop stays on its model when the decision lists it at another reasoning
// setting only: with its decision held, at the setting it had, else at the one
// that is listed, whatever the decision lists first.
func TestALoopStaysOnItsModelAtAnotherEffort(t *testing.T) {
	for _, tc := range []struct{ hold, effort, release string }{
		{"true", "high", ""},
		{"false", "low", selection.LoopReleaseNotListed},
	} {
		t.Run("hold "+tc.hold, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"),
				replacing(t, "{model: claude-a}", "{model: claude-a, use_reasoning: true, reasoning_effort: high}"),
				replacing(t, "    - name: claude-a\n", "    - name: claude-a\n      reasoning: {family: claude-effort-adaptive}\n"),
				replacing(t, "hold_decision_on_tool_turns: true", "hold_decision_on_tool_turns: "+tc.hold))
			require.Equal(t, "high", sentEffort(t, agent.instruct(t, "WORK through the files")))
			agent.h.load(t, replacing(t, "{model: claude-a, use_reasoning: true, reasoning_effort: high}, {model: claude-b}",
				"{model: claude-b}, {model: claude-a, use_reasoning: true, reasoning_effort: low}"))
			stayed := agent.toolTurn(t, "package a")
			require.Equal(t, []string{"claude-a"}, stayed.called, string(stayed.body))
			require.Equal(t, tc.effort, sentEffort(t, stayed))
			require.Equal(t, tc.release, loopRelease(stayed))
		})
	}
}

// The progress gate weighs the switches the Router proposes. It neither
// refuses nor holds back a loop that has no model left, and calls no lock on
// it, whether its model left the decision or the decision changed.
func TestTheProgressGateLetsALoopWithoutItsModelGo(t *testing.T) {
	for name, edit := range map[string]func(string) string{
		"same decision":  func(cfg string) string { return cfg },
		"decision drift": replacing(t, "      - name: work\n", "      - name: renamed\n"),
	} {
		t.Run(name, func(t *testing.T) {
			agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"),
				replacing(t, "hold_decision_on_tool_turns: true", "hold_decision_on_tool_turns: true, tuning: {progress_gate: {enabled: true, mode: enforce, calibration_id: test@1}}"))
			agent.instruct(t, "WORK through the files")
			agent.h.load(t, edit, withOnly(t, "claude-b"))
			moved := agent.toolTurn(t, "package a")
			require.Equal(t, http.StatusOK, moved.status, string(moved.body))
			require.Equal(t, []string{"claude-b"}, moved.called)
			gate, _ := moved.record.SessionPolicy["switch_gate"].(map[string]interface{})
			require.NotEqual(t, "active_tool_loop", gate["suppression_reason"])
			require.Equal(t, []string{"claude-b"}, agent.toolTurn(t, "package b").called)
		})
	}
}

// Final admission can turn down the model a loop was just given, here because
// its window does not hold the prompt beside the output the client asks for.
// The loop is not locked to it yet, so another candidate takes the request.
func TestALoopIsNotLockedToAModelThatHasNotServedItYet(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b", "chat-a"),
		withWindows(t, map[string]int{"claude-a": 100_000, "claude-b": 2000, "chat-a": 100_000}))
	agent.maxTokens = 1500
	agent.instruct(t, "WORK through the files")
	agent.h.load(t, withOnly(t, "claude-b", "chat-a"))
	moved := agent.toolTurn(t, strings.Repeat(englishSentence, 120))
	require.Equal(t, http.StatusOK, moved.status, string(moved.body))
	require.Equal(t, []string{"chat-a"}, moved.called)
	require.Equal(t, []string{"chat-a"}, agent.toolTurn(t, "package b").called, "the loop is held on the model that served it")
}

// Under protection.mode: observe a decision holds nothing, so a loop whose
// model left goes on by the decision's own selection, as before.
func TestALoopUnderObservedProtectionGoesOn(t *testing.T) {
	agent := newLoopAgent(t, llmprotocol.AnthropicMessagesV1, withLoopModels("claude-a", "claude-b"),
		replacing(t, "      - name: work\n", "      - name: work\n        adaptations: {protection: {mode: observe}}\n"))
	agent.instruct(t, "WORK through the files")
	agent.h.load(t, withOnly(t, "claude-b"))
	moved := agent.toolTurn(t, "package a")
	require.Equal(t, []string{"claude-b"}, moved.called)
	require.Equal(t, "observe_only", protectionReason(moved))
}

// A held turn whose model turns out not to be among the candidates goes on in
// its decision, unless the provider keeps the conversation's state.
func TestAHeldTurnWithoutItsModelGoesOnInItsDecision(t *testing.T) {
	for _, opaque := range []bool{false, true} {
		t.Run(fmt.Sprintf("provider state %t", opaque), func(t *testing.T) {
			router, decision, ctx, input, _ := excludedExactOwnerFixture(t, config.RouterLearningScopeConversation, "tool_loop")
			if opaque {
				ctx.PreviousResponseID = "opaque-unresolved"
			}
			held := decision.ModelRefs[1]
			ctx.toolTurnHold = &toolTurnHold{decision: decision, candidate: held}
			input.CandidateModels = decision.ModelRefs[:1]
			selected, _, err := router.selectHeldCandidate(input, ctx.toolTurnHold, ctx)
			require.Nil(t, ctx.toolTurnHold, "nothing holds the turn any more")
			if opaque {
				require.ErrorIs(t, err, selection.ErrNoEligibleCandidates)
				return
			}
			require.NoError(t, err)
			require.Equal(t, decision.ModelRefs[0].ReasoningEffort, selected.ReasoningEffort)
		})
	}
}
