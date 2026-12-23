package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
)

// A turn's model can be named before the decision's algorithm chooses: by a
// tool turn held on its instruction's decision, by a tool loop protection
// locks to its model, or by a retention move along a ladder. Such a turn is
// refused with 503 no_eligible_model when its model is gone, so the
// output-limit filter leaves its candidates to final admission.

// modelNaming is one way protection names a tool turn's model. A held turn
// reuses its instruction's decision and logs tool_turn_decision_held; a
// locked one is decided again and bound to the model that owns the loop.
type modelNaming struct {
	name, protection string
	held             bool
}

var modelNamings = []modelNaming{
	{"held decision", "{enabled: true, scope: session, hold_decision_on_tool_turns: true}", true},
	{"session lock", "{enabled: true, scope: session}", false},
	{"conversation lock", "{enabled: true, scope: conversation}", false},
}

func withProtection(protection string) func(string) string {
	return func(document string) string {
		return document + `global:
  router:
    learning:
      enabled: true
      adaptation: {enabled: false}
      protection: ` + protection + "\n"
	}
}

// toolLoop is one declared agent session whose instruction the decision's
// first candidate, the 135,168-token model, has served.
type toolLoop struct {
	t       *testing.T
	g       *mixedTierGateway
	wire    agentWire
	headers map[string]string
}

func newToolLoop(t *testing.T, g *mixedTierGateway, wire agentWire) *toolLoop {
	t.Helper()
	loop := &toolLoop{t: t, g: g, wire: wire, headers: map[string]string{headers.VSRSessionID: "agent", "x-conversation-id": "main"}}
	resp := g.post(wire.path, wire.body("Open the project.", outputLimit(8_192), false), loop.headers)
	require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
	require.Equal(t, "kimi", g.served(t), "the instruction starts on the decision's first candidate")
	return loop
}

// toolTurn sends the instruction's tool turn: the agent's call and a result
// that makes the Router count the request at exactly tokens, with limit as
// its output limit.
func (l *toolLoop) toolTurn(tokens int, limit string) *httptest.ResponseRecorder {
	l.t.Helper()
	body := countedBody(l.t, l.wire, tokens, func(result string) string {
		return strings.Replace(l.wire.body("Open the project.", limit, true), "package main", result, 1)
	})
	return l.g.post(l.wire.path, body, l.headers)
}

func (l *toolLoop) requireRefused(resp *httptest.ResponseRecorder, status int, code string) {
	l.t.Helper()
	require.Equal(l.t, status, resp.Code, resp.Body.String())
	require.Contains(l.t, resp.Body.String(), code)
	require.Empty(l.t, l.g.served(l.t), "a refused turn calls no backend")
}

// A tool turn whose model is named, 17,916 input tokens with a 128,000-token
// output limit on the 135,168-token model, gets final admission's
// context_length_exceeded, which tells an agent to compact or to ask for
// less, though a 1M candidate would hold it: not a 503, which it would retry
// as sent, nor another model mid-loop. Asking for less then continues the
// loop on its model.
func TestAToolTurnOnItsNamedModelKeepsItsContextLengthError(t *testing.T) {
	for mode, adapter := range looperAdapters {
		for _, wire := range agentWires {
			for _, naming := range modelNamings {
				t.Run(fmt.Sprintf("%s/%s/%s", mode, wire.name, naming.name), func(t *testing.T) {
					resetSessionMemory(t)
					logs := observeRouterEvents(t)
					loop := newToolLoop(t, newMixedTierGateway(t, adapter, withProtection(naming.protection)), wire)
					code := "context_length_exceeded"
					if wire.format == llmprotocol.AnthropicMessagesV1 {
						code = "invalid_request_error" // the Messages API's errors carry a type, not a code
					}
					resp := loop.toolTurn(reportedInputTokens, outputLimit(reportedOutputTokens))
					loop.requireRefused(resp, http.StatusBadRequest, code)
					require.Contains(t, resp.Body.String(),
						"counts about 17916 input tokens with 128000 reserved for output in a 135168-token context window")
					require.Equal(t, naming.held, len(logs.FilterMessage("tool_turn_decision_held").All()) == 1)

					resp = loop.toolTurn(reportedInputTokens, outputLimit(8_192))
					require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
					require.Equal(t, "kimi", loop.g.served(t))
				})
			}
		}
	}
}

// Only the output limit's refusal is final admission's to give. A turn its
// model holds is served by it, with the limit as sent, or lowered to what the
// window holds when the count is in the window's band; a prompt that alone
// overruns the model's window is refused as the hold and the lock always
// refused it, with or without an output limit.
func TestAToolTurnOnItsNamedModelIsOtherwiseUnchanged(t *testing.T) {
	for _, naming := range modelNamings {
		for _, tc := range []struct {
			name   string
			tokens int
			limit  string
			sent   int64 // the limit the model receives; 0 when it gets none
			status int
		}{
			{"input and output fit", reportedInputTokens, outputLimit(8_192), 8_192, http.StatusOK},
			{"no output limit", reportedInputTokens, "", 0, http.StatusOK},
			// The window less its 3% margin, less the count.
			{"an output limit in the band", 8_000, outputLimit(reportedOutputTokens), 123_112, http.StatusOK},
			{"the input alone is too long", 200_000, outputLimit(8_192), 0, http.StatusServiceUnavailable},
			{"the input alone is too long, no output limit", 200_000, "", 0, http.StatusServiceUnavailable},
			{"the input alone is too long, with the reported limit", 200_000, outputLimit(reportedOutputTokens), 0, http.StatusServiceUnavailable},
		} {
			t.Run(naming.name+"/"+tc.name, func(t *testing.T) {
				resetSessionMemory(t)
				loop := newToolLoop(t, newMixedTierGateway(t, looperAdapters["sessions"], withProtection(naming.protection)), agentWireNamed(t, "chat"))
				resp := loop.toolTurn(tc.tokens, tc.limit)
				if tc.status != http.StatusOK {
					loop.requireRefused(resp, tc.status, "no_eligible_model")
					return
				}
				require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
				calls := loop.g.kimi.ownCalls()
				require.Len(t, calls, 1)
				require.Empty(t, loop.g.deepseek.ownCalls())
				sent := calls[0].Sampling.MaxOutputTokens
				require.Equal(t, tc.sent != 0, sent != nil)
				if sent != nil {
					require.Equal(t, tc.sent, *sent)
				}
			})
		}
	}
}

// A decision that compresses its context fits a named turn to its model's
// window, output limit included: the turn is served, not refused, and Preview
// of the turn names the same model.
func TestAToolTurnOnItsNamedModelIsStillCompressedToFit(t *testing.T) {
	wire := agentWireNamed(t, "chat")
	for _, naming := range modelNamings {
		t.Run(naming.name, func(t *testing.T) {
			resetSessionMemory(t)
			var served string
			g := newMixedTierGateway(t, looperAdapters["sessions"], func(document string) string {
				document = strings.Replace(document, "      context_window_size: 135168\n", "      context_window_size: 135168\n      max_output_tokens: 131072\n", 1)
				document = strings.Replace(document, "      context_window_size: 1048576\n", "      context_window_size: 1048576\n      max_output_tokens: 131072\n", 1)
				document = strings.Replace(document, "        algorithm: {type: static}\n", `        algorithm: {type: static}
        plugins:
          - type: context
            configuration:
              enabled: true
              compress:
                match: {recall: {method: bm25, top_k: 3}}
                targets: {current_user: {mode: truncate}}
`, 1)
				served = withProtection(naming.protection)(document)
				return served
			})
			declared := map[string]string{headers.VSRSessionID: "agent", "x-conversation-id": "main"}
			var instruction string
			toolTurn := countedBody(t, wire, reportedInputTokens, func(text string) string {
				instruction = text
				return wire.body(text, outputLimit(reportedOutputTokens), true)
			})
			require.Equal(t, http.StatusOK, g.post(wire.path, wire.body(instruction, outputLimit(8_192), false), declared).Code)
			require.Equal(t, "kimi", g.served(t))

			preview := previewToolTurn(t, served, toolTurn, &services.PreviewContext{SessionID: "agent", ConversationID: "main"})
			require.Equal(t, services.EvalSelectionSelected, preview.SelectionStatus, preview.SelectionReason)
			require.Equal(t, "kimi", preview.SelectedModel)

			resp := g.post(wire.path, toolTurn, declared)
			require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
			require.Empty(t, g.deepseek.ownCalls())
			calls := g.kimi.ownCalls()
			require.Len(t, calls, 1)
			require.EqualValues(t, reportedOutputTokens, *calls[0].Sampling.MaxOutputTokens)
			require.Less(t, len(calls[0].Messages[0].Content[0].Text), len(instruction), "the instruction is truncated to fit")
		})
	}
}

// previewToolTurn is Preview's answer to a Chat body under the configuration.
func previewToolTurn(t *testing.T, document, body string, session *services.PreviewContext) *services.EvalResponse {
	t.Helper()
	cfg, err := config.ParseYAMLBytes([]byte(document))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { _ = classifier.Close() })
	service := services.NewClassificationService(classifier, cfg)
	service.SetEvalModelSelector(newParityRouter(t, cfg))
	request := services.IntentRequest{
		Model: "vllm-sr/auto", PreviewContext: session,
		MaxTokens: json.RawMessage(strconv.Itoa(reportedOutputTokens)),
	}
	require.NoError(t, json.Unmarshal([]byte(gjson.Get(body, "messages").Raw), &request.Messages))
	require.NoError(t, json.Unmarshal([]byte(gjson.Get(body, "tools").Raw), &request.Tools))
	preview, err := service.ClassifyIntentForEval(context.Background(), request)
	require.NoError(t, err)
	return preview
}

// Nothing names the model of a tool turn without protection, or under
// protection that only observes, and a lock does not outlive its loop: the
// turn goes to the window that holds its output limit.
func TestAToolTurnWithoutANamedModelMovesToAWindowThatHoldsIt(t *testing.T) {
	observe := func(document string) string {
		return withProtection("{enabled: true, scope: session}")(strings.Replace(document,
			"        algorithm: {type: static}\n", "        algorithm: {type: static}\n        adaptations: {mode: observe}\n", 1))
	}
	for _, tc := range []struct {
		name      string
		customize func(string) string
	}{
		{"no protection", nil},
		{"protection observes", observe},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resetSessionMemory(t)
			loop := newToolLoop(t, newMixedTierGateway(t, looperAdapters["sessions"], tc.customize), agentWireNamed(t, "chat"))
			resp := loop.toolTurn(reportedInputTokens, outputLimit(reportedOutputTokens))
			require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
			require.Equal(t, "deepseek", loop.g.served(t))
		})
	}
	for _, naming := range modelNamings {
		t.Run("next instruction/"+naming.name, func(t *testing.T) {
			resetSessionMemory(t)
			g := newMixedTierGateway(t, looperAdapters["sessions"], withProtection(naming.protection))
			session := newAgentSession(t, g, "agent")
			session.headers = map[string]string{"x-conversation-id": "main"}
			require.Equal(t, "kimi", session.toolTurn("Open the project.", 8_192))
			require.Equal(t, "deepseek", session.turn(codingTask(t, reportedInputTokens), reportedOutputTokens))
		})
	}
}

// A release does not free a running tool loop from its model, so it does not
// change the refusal either.
func TestAReleaseLeavesARunningToolLoopOnItsNamedModel(t *testing.T) {
	for _, naming := range modelNamings {
		t.Run(naming.name, func(t *testing.T) {
			resetSessionMemory(t)
			loop := newToolLoop(t, newMixedTierGateway(t, looperAdapters["sessions"], withProtection(naming.protection)), agentWireNamed(t, "chat"))
			loop.headers[headers.VSRProtectionRelease] = "true"
			loop.requireRefused(loop.toolTurn(reportedInputTokens, outputLimit(reportedOutputTokens)),
				http.StatusBadRequest, "context_length_exceeded")
		})
	}
}

// A tool loop named on the 1M model is served there with its output limit as
// sent. When that model fails, the turn falls back only to a window that
// holds it: never to the 135,168-token one, which its limit overruns.
func TestAToolTurnNamedOnTheWideModelFallsBackOnlyToAWindowThatHoldsIt(t *testing.T) {
	for _, naming := range modelNamings {
		t.Run(naming.name, func(t *testing.T) {
			resetSessionMemory(t)
			g := newMixedTierGateway(t, looperAdapters["sessions"], func(document string) string {
				document = strings.Replace(document, "        algorithm: {type: static}\n",
					"        algorithm: {type: static}\n        fallback: {enabled: true, max_attempts: 2}\n", 1)
				document = strings.Replace(document, "modelRefs: [{model: kimi}, {model: deepseek}]", "modelRefs: [{model: deepseek}, {model: kimi}]", 1)
				return withProtection(naming.protection)(document)
			})
			wire := agentWireNamed(t, "chat")
			loop := &toolLoop{t: t, g: g, wire: wire, headers: map[string]string{headers.VSRSessionID: "agent", "x-conversation-id": "main"}}
			require.Equal(t, http.StatusOK, g.post(wire.path, wire.body("Open the project.", outputLimit(8_192), false), loop.headers).Code)
			require.Equal(t, "deepseek", g.served(t))

			resp := loop.toolTurn(reportedInputTokens, outputLimit(reportedOutputTokens))
			require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
			calls := g.deepseek.ownCalls()
			require.Len(t, calls, 1)
			require.Empty(t, g.kimi.ownCalls())
			require.NotNil(t, calls[0].Sampling.MaxOutputTokens)
			require.EqualValues(t, reportedOutputTokens, *calls[0].Sampling.MaxOutputTokens)

			g.deepseek.status = http.StatusServiceUnavailable
			resp = loop.toolTurn(reportedInputTokens, outputLimit(reportedOutputTokens))
			require.NotEqual(t, http.StatusOK, resp.Code)
			require.Empty(t, g.kimi.ownCalls(), "the small window cannot hold the limit")
			g.deepseek.ownCalls()

			resp = loop.toolTurn(reportedInputTokens, outputLimit(8_192))
			require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
			require.Len(t, g.kimi.ownCalls(), 1, "a limit both windows hold falls back")
		})
	}
}

// A retention move names its step on the ladder. When that step's window
// cannot hold the output limit, final admission takes the turn to the next
// rung, as before the filter, whatever the move.
func TestOutputLimitLeavesARetentionMoveToFinalAdmission(t *testing.T) {
	for _, tc := range []struct{ move, from string }{
		{"keep", "kimi"}, {"down", "kimi"}, {"down", "deepseek"}, {"next_model", "deepseek"},
	} {
		t.Run(tc.move+" from "+tc.from, func(t *testing.T) {
			resetSessionMemory(t)
			g := newMixedTierGateway(t, looperAdapters["sessions"], func(document string) string {
				return withSessionLock(strings.Replace(document, "    decisions:\n", `    signals:
      keywords:
        - {name: begin, operator: OR, keywords: ["BEGIN"], case_sensitive: true}
        - {name: step, operator: OR, keywords: ["STEP"], case_sensitive: true}
    decisions:
      - name: ladder
        priority: 20
        rules: {operator: AND, conditions: [{type: keyword, name: step}]}
        modelRefs: [{model: kimi}, {model: deepseek, rung: 1}]
        retention: {move: `+tc.move+`}
      - name: begin
        priority: 10
        rules: {operator: AND, conditions: [{type: keyword, name: begin}]}
        modelRefs: [{model: `+tc.from+`}]
`, 1))
			})
			session := newAgentSession(t, g, "ladder")
			require.Equal(t, tc.from, session.turn("BEGIN the project.", 8_192))
			served, resp := session.send("STEP "+codingTask(t, reportedInputTokens), reportedOutputTokens, false)
			require.Equal(t, http.StatusOK, resp.Code, resp.Body.String())
			require.Equal(t, "deepseek", served)
		})
	}
}
