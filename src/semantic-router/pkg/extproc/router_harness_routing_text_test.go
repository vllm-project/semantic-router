package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/classification"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/presets"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing/parity"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routinginput"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/services"
)

// behindTheInstruction is how many user messages the harness put behind the
// instruction a recorded request works on, by the request's index. A request
// that is not listed ends, as user messages go, with its instruction, or has
// none: a side call's own prompt, or the summary after a compaction. OpenClaw
// 2026.12.16 goes on from its compressed history (11 to 13), which the Router
// doesn't know for the harness's and so reads as the instruction.
var behindTheInstruction = map[string]map[int]int{
	"antigravity-1.6.1-session":                {6: 1, 7: 1, 11: 1, 12: 1},
	"claude-code-2.1.353-session":              {5: 1},
	"codex-cli-0.179.0-responses-lite-session": {5: 1, 8: 1, 9: 1},
	"codex-cli-0.179.0-session":                {5: 1, 8: 1, 9: 1},
	"copilot-cli-1.0.129-session":              {21: 1},
	"deepseek-harness-0.3.0-rc.4-session":      {0: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 2, 9: 1, 10: 1},
	"openclaw-2026.12.16-session":              {5: 4, 6: 4, 7: 4, 8: 1, 9: 1, 11: 2, 12: 2, 13: 2},
	"openclaw-2026.12.23-notice-session":       {3: 1},
	"openclaw-2026.12.23-session":              {5: 4, 6: 4, 7: 4, 8: 1, 9: 1, 10: 1, 12: 1, 13: 1, 15: 1, 17: 1},
	"opencode-2.6.6-session":                   {6: 1},
	"opencode-2.7.0-picture-session":           {2: 1, 3: 1},
}

// instruction is the text a recorded request has to be routed on.
func (call recordedHarnessCall) instruction(t *testing.T, recording string, index int, request *llmprotocol.Request) string {
	t.Helper()
	var texts []string
	for _, message := range request.Messages {
		if message.Role == llmprotocol.RoleUser {
			texts = append(texts, semanticText(message.Content))
		}
	}
	at := len(texts) - 1 - behindTheInstruction[recording][index]
	require.GreaterOrEqual(t, at, 0)
	return texts[at]
}

// A recorded request is routed on the instruction it works on, past what its
// harness wrote behind it, and a preview of it scores the same text. A preview
// takes Chat messages alone, and is not asked where it knows less: it doesn't
// name the agent that leads a subagent, and takes the label of a tool result's
// picture for the user's.
func TestRecordedHarnessSessionsAreRoutedOnTheirInstructions(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(instructionRoutesConfig))
	require.NoError(t, err)
	router := newParityRouter(t, cfg)
	for _, recording := range loadHarnessRecordings(t) {
		t.Run(recording.name, func(t *testing.T) {
			format := recordedWireFormats[recording.endpoint()]
			for index, call := range recording.Requests {
				at, ctx := fmt.Sprintf("request %d", index), call.context(t, format)
				want := call.instruction(t, recording.name, index, ctx.SemanticRequest)
				require.Equal(t, want, router.requestSignals(ctx, ctx.SemanticRequest).UserContent, at)
				if format != llmprotocol.OpenAIChatV1 || call.Expect.Role == config.AgentRoleSubagent ||
					slices.ContainsFunc(ctx.SemanticRequest.Messages, func(message llmprotocol.Message) bool { return message.ToolResultMedia }) {
					continue
				}
				var request services.IntentRequest
				require.NoError(t, json.Unmarshal(call.Body, &request), at)
				request.PreviewContext = &services.PreviewContext{Agent: &services.PreviewAgent{Harness: call.Expect.Harness, Role: call.Expect.Role}}
				scored, err := router.ClassificationService.ClassifyIntentForEval(context.Background(), request)
				require.NoError(t, err, at)
				require.Equal(t, strings.TrimSpace(want), scored.OriginalText, "%s: the preview scores another text", at)
			}
		})
	}
}

// instructionRoutesConfig routes by words of the recorded instructions, with
// no hold, so that every request shows what it was routed on.
const instructionRoutesConfig = `
version: v0.5
listeners:
  - {name: http-8899, address: 0.0.0.0, port: 8899, timeout: 30s}
providers:
  models:
    - name: gamma
      backend_refs: [{name: gamma-1, endpoint: 127.0.0.1:18000, protocol: http, provider: vllm}]
    - name: delta
      backend_refs: [{name: delta-1, endpoint: 127.0.0.1:18000, protocol: http, provider: vllm}]
    - name: other
      backend_refs: [{name: other-1, endpoint: 127.0.0.1:18000, protocol: http, provider: vllm}]
recipes:
  - name: default
    signals:
      keywords:
        - {name: gamma, operator: OR, keywords: ["echo gamma"]}
        - {name: delta, operator: OR, keywords: ["echo delta"]}
    decisions:
      - {name: gamma, priority: 30, rules: {operator: AND, conditions: [{type: keyword, name: gamma}]}, modelRefs: [{model: gamma}]}
      - {name: delta, priority: 20, rules: {operator: AND, conditions: [{type: keyword, name: delta}]}, modelRefs: [{model: delta}]}
      - {name: other, priority: 10, rules: {operator: AND, conditions: []}, modelRefs: [{model: other}]}
entrypoints:
  - {model_names: [vllm-sr/auto], recipe: default, default: true}
global:
  router:
    allow_lossy_translation: [tools.defer_loading, tools.web_search, tools.custom.format, tool_result.is_error, reasoning.signature, "messages[].role", store]
`

// Served in both modes, each request of a recorded session but the harness's
// side calls goes to the model its instruction asks for, whatever stands
// behind it.
func TestRecordedHarnessSessionsGoWhereTheirInstructionsSay(t *testing.T) {
	cfg, err := config.ParseYAMLBytes([]byte(instructionRoutesConfig))
	require.NoError(t, err)
	modes := map[string]*parity.Recorder{
		"session":  parity.NewRecorder(newParityRouter(t, cfg), routing.DefaultOptions),
		"ext_proc": parity.NewRecorder(&extprocStreamProcessor{router: newParityRouter(t, cfg)}, routing.DefaultOptions),
	}
	upstream := &parity.Upstream{Status: 200, Headers: [][]string{{"content-type", "application/json"}}, Body: `{"id":"chatcmpl-1",` +
		`"object":"chat.completion","created":1,"model":"other","choices":[{"index":0,"message":{"role":"assistant",` +
		`"content":"Done."},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}`}
	for _, recording := range loadHarnessRecordings(t) {
		t.Run(recording.name, func(t *testing.T) {
			for index, call := range recording.Requests {
				if call.Expect.TurnKind == "" {
					continue
				}
				instruction := call.instruction(t, recording.name, index, call.context(t, recordedWireFormats[recording.endpoint()]).SemanticRequest)
				want := "other"
				switch {
				case strings.Contains(instruction, "echo gamma"):
					want = "gamma"
				case strings.Contains(instruction, "echo delta"):
					want = "delta"
				}
				request := parity.Case{Name: recording.name, Upstream: upstream, Request: parity.CaseRequest{
					Method: "POST", Path: recording.Path, Body: string(call.Body), Headers: [][]string{{"content-type", "application/json"}},
				}}
				for name, value := range call.Headers {
					request.Request.Headers = append(request.Request.Headers, []string{name, value})
				}
				for mode, recorder := range modes {
					got := recorder.Run(context.Background(), request)
					require.NotNil(t, got.Upstream, "%s, request %d did not reach a model: %+v %s", mode, index, got.Response, got.Error)
					var sent struct {
						Model string `json:"model"`
					}
					require.NoError(t, json.Unmarshal([]byte(got.Upstream.Body), &sent))
					require.Equal(t, want, sent.Model, "%s, request %d", mode, index)
				}
			}
		})
	}
}

// recordedContext is the context of one request of a recorded session.
func recordedContext(t *testing.T, name string, index int) *RequestContext {
	t.Helper()
	for _, recording := range loadHarnessRecordings(t) {
		if recording.name == name {
			return recording.Requests[index].context(t, recordedWireFormats[recording.endpoint()])
		}
	}
	t.Fatalf("no recording %s", name)
	return nil
}

// What stands behind the instruction is no user turn, and an operator's
// routing_input cuts what it names from the instruction itself.
func TestRoutingInputWorksBesideWhatTheHarnessWrote(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{RouterOptions: config.RouterOptions{RoutingInput: config.RoutingInputConfig{
		SkipUserMessagesMatching: []string{`TASK: Run .cat notes`},
		StripBlocks:              []config.RoutingInputStripBlock{{Start: "<ADDITIONAL_METADATA>", End: "</ADDITIONAL_METADATA>"}},
		StripMatching:            []string{`</?USER_REQUEST>`},
	}}}}
	ctx := recordedContext(t, "antigravity-1.6.1-session", 7)
	signals := router.requestSignals(ctx, ctx.SemanticRequest)
	require.Equal(t, "TASK: FILL Run `echo gamma` and report.", signals.UserContent)
	require.Empty(t, signals.PriorUserMessages, "the operator's pattern takes the first instruction, the harness the notice after it")
	require.Equal(t, 1, signals.UserMessageCount)
	require.True(t, signals.StartsInstruction)
	require.Equal(t, 3, signals.RoutingInput.SkippedMessages)
	require.Equal(t, 3, signals.RoutingInput.StrippedBlocks)

	router.Config.RoutingInput.SkipUserMessagesMatching = []string{"TASK: "}
	signals = router.requestSignals(ctx, ctx.SemanticRequest)
	require.True(t, strings.HasPrefix(signals.UserContent, antigravitySystemMessagePreamble), "nothing is left but the last message")
}

// A notice behind the instruction is not what the user said for the cache, for
// memory and for Replay either. The cached answer still belongs to the notice.
func TestTheHarnesssMessageIsNotTheUsersInCacheMemoryAndReplay(t *testing.T) {
	const instruction = "Compare the three supplier contracts."
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	read := func(notice string) *RequestContext {
		request := &llmprotocol.Request{Model: "vllm-sr/auto", Messages: []llmprotocol.Message{
			neutralTextMessage(llmprotocol.RoleUser, instruction), neutralTextMessage(llmprotocol.RoleUser, notice),
		}}
		ctx := &RequestContext{SemanticRequest: request}
		signals := router.requestSignals(ctx, request)
		ctx.UserContent, ctx.RoutingInput = signals.UserContent, signals.RoutingInput
		return ctx
	}
	ctx := read(claudeCodeTodoReminder)
	identity, err := cacheIdentityForContext(ctx)
	require.NoError(t, err)
	require.Equal(t, instruction, identity.Query)
	require.True(t, identity.SemanticSafe)
	other, err := cacheIdentityForContext(read(claudeCodeUserContext))
	require.NoError(t, err)
	require.NotEqual(t, identity.CompatibilityFingerprint, other.CompatibilityFingerprint, "an answer given beside another reminder")
	require.Equal(t, instruction, extractCurrentUserMessage(ctx))
	require.Equal(t, instruction, replayPrompt(ctx, ctx.SemanticRequest))
	require.Equal(t, []ConversationMessage{{Role: "user", Content: instruction}}, router.extractConversationHistory(ctx, ctx.SemanticRequest))
}

// A message the user sent while the agent worked comes inside a tool result,
// and routing reads it as a message of its own. The cache reads the request as
// it was sent, so it must not take another of its messages for the routed one.
func TestTheCacheTakesNoOtherMessageForTheRoutedOne(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	identityOf := func(answer, notice string) string {
		request := decodedMessagesRequest(t, []map[string]any{
			agentUserText("Plan the cache migration."), agentToolCall("toolu_1", "Read"), queuedToolResult("toolu_1", "package cache", "Use a map instead."),
			agentAssistantText(answer), agentUserText("Now update the docs."), agentUserText(notice),
		})
		ctx := &RequestContext{SemanticRequest: request}
		signals := router.requestSignals(ctx, request)
		require.Equal(t, "Now update the docs.", signals.UserContent)
		ctx.UserContent, ctx.RoutingInput = signals.UserContent, signals.RoutingInput
		identity, err := cacheIdentityForContext(ctx)
		require.NoError(t, err)
		return identity.CompatibilityFingerprint
	}
	require.NotEqual(t, identityOf("Done.", claudeCodeTodoReminder), identityOf("Done.", claudeCodeUserContext), "the reminder is part of what was asked")
}

// The guards read a subagent's report as before, though no question about the
// instruction does, and an answer is checked against the report it goes on
// from. TestToolTurnGuardReadsATurnTheHarnessWrote has a keyword rule read it.
func TestASubagentsReportStillMeetsTheGuards(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	const instruction, report = "Plan the cache migration.", claudeCodeHandBack
	ctx := &RequestContext{SemanticRequest: decodedMessagesRequest(t, []map[string]any{
		agentUserText(claudeCodeTodoReminder), agentUserText(instruction), agentToolCall("toolu_1", "Task"), agentToolResult("toolu_1", "Started a subagent."),
		agentAssistantText("A subagent is on it."), agentUserText(report),
	})}
	input := router.prepareSignalEvaluationInput(liveConversationHistory(router, ctx))
	require.Equal(t, instruction, input.evaluationText)
	require.Equal(t, []string{"Started a subagent."}, input.toolResultTexts)
	require.Equal(t, []string{report}, input.requestFacts.RoutingInput.ExcludedCurrent)
	require.Equal(t, []string{report}, input.requestFacts.RoutingInput.Harness)
	require.Equal(t, []string{claudeCodeTodoReminder}, input.requestFacts.RoutingInput.ExcludedPrior)
	require.Equal(t, instruction+"\n\n"+report, responseStageInput(input).Request)
	require.False(t, input.hasAssistantReply, "the report is no answer to the assistant")
}

// DeepSeek Harness puts a reminder behind a conversation's first instruction,
// and behind the one it goes on with after a compaction. The pii and safety
// rules read one text as the current turn, which was the reminder alone.
func TestThePIIAndSafetyRulesReadTheUsersWords(t *testing.T) {
	yaml := strings.Replace(instructionRoutesConfig, "    signals:\n", "    signals:\n      pii: [{name: private}]\n      safety: [{name: unsafe}]\n", 1)
	yaml = strings.Replace(yaml, "    decisions:\n", "    decisions:\n      - {name: guarded, priority: 40, rules: {operator: OR, "+
		"conditions: [{type: pii, name: private}, {type: safety, name: unsafe}]}, modelRefs: [{model: other}]}\n", 1)
	cfg, err := config.ParseYAMLBytes([]byte(yaml))
	require.NoError(t, err)
	classifier, err := classification.NewClassifier(cfg)
	require.NoError(t, err)
	judge := &toolsJudge{}
	classifier.SetDecisionDecider(judge)
	router := &OpenAIRouter{Config: cfg, Classifier: classifier}
	ctx := recordedContext(t, "deepseek-harness-0.3.0-rc.4-session", 0)
	_, _, _, _, err = router.performDecisionEvaluation("vllm-sr/auto", liveConversationHistory(router, ctx), ctx)
	require.NoError(t, err)
	asked := map[string]string{}
	for _, call := range judge.asked() {
		for _, question := range call.Questions {
			asked[question.ID] = call.State
		}
	}
	for _, id := range []string{"preset:" + presets.PII, "preset:" + presets.Harm} {
		require.Contains(t, asked[id], "TASK: Run `cat notes.txt`", id)
		require.Contains(t, asked[id], "The following information describes your current session", id)
	}
}

// Whatever else reads the routing text reads past the harness too: the tools a
// request keeps are chosen for the instruction, and so are the plugins of an
// algorithm's inner call.
func TestToolsAndInnerCallsReadPastWhatTheHarnessWrote(t *testing.T) {
	judge := &toolsJudge{need: 0.9, choose: map[string]float64{"a": 1}}
	request := toolsRequest("a", "b")
	request.Messages = append(request.Messages, neutralTextMessage(llmprotocol.RoleUser, claudeCodeTodoReminder))
	ctx, _ := applyTools(t, toolsRouter(judge), toolsSelect(config.ToolsSelectModeFilter, nil), request)
	require.NotEmpty(t, judge.asked())
	for _, asked := range judge.asked() {
		read := fmt.Sprint(asked.State, asked.Parts)
		require.Contains(t, read, "find the onboarding guide")
		require.NotContains(t, read, "todo list")
	}
	_, err := (&OpenAIRouter{Config: &config.RouterConfig{}}).parseLooperRequestForPlugins(ctx)
	require.NoError(t, err)
	require.Equal(t, "find the onboarding guide", ctx.UserContent)
}

// A preview names its agent's role, which tells the main agent's message to a
// subagent, its instruction, from another agent's report.
func TestAPreviewKnowsASubagentsInstruction(t *testing.T) {
	message := neutralTextMessage(llmprotocol.RoleUser, claudeCodeTeammateMessage)
	agent := classification.AgentFacts{Harness: config.AgentHarnessClaudeCode, Role: config.AgentRoleSubagent}
	require.Equal(t, routinginput.User, messageWriterInPreview(message, agent))
	agent.Role = config.AgentRoleMain
	require.Equal(t, routinginput.Harness, messageWriterInPreview(message, agent))
}

// The user's stop counts where its marker stands in a message of its own too.
func TestAnInterruptMarkerOfItsOwnIsNoInstructionButCounts(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	ctx := &RequestContext{SemanticRequest: decodedMessagesRequest(t, []map[string]any{
		agentUserText("Plan the cache migration."), agentAssistantText("First, the"), agentUserText("[Request interrupted by user]"), agentUserText("Use a map instead."),
	})}
	signals := router.requestSignals(ctx, ctx.SemanticRequest)
	require.Equal(t, "Use a map instead.", signals.UserContent)
	require.Equal(t, []string{"Plan the cache migration."}, signals.PriorUserMessages)
	require.True(t, signals.TurnOutcomes.Outcome().InterruptedTurn)
}

// After a compaction the summary is what the next instruction goes on from, so
// it stays among the earlier turns, where a notice doesn't.
func TestTheSummaryOfACompactionStaysBeforeTheNextInstruction(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	for _, tc := range []struct {
		recording string
		index     int
		opening   string
	}{
		{"antigravity-1.6.1-session", 11, antigravityContextSummary},
		{"codex-cli-0.179.0-session", 10, codexSummaryPrefix},
		{"copilot-cli-1.0.129-session", 9, copilotSummaryOpenings[1]},
		{"copilot-cli-1.0.129-session", 17, copilotSummaryOpenings[0]},
		{"deepseek-harness-0.3.0-rc.4-session", 11, deepSeekHarnessCheckpoint},
		{"opencode-2.6.6-session", 12, openCodeCheckpoint},
		{"pi-1.10.0-session", 7, piCompactionSummary},
	} {
		ctx := recordedContext(t, tc.recording, tc.index)
		signals := router.requestSignals(ctx, ctx.SemanticRequest)
		require.True(t, slices.ContainsFunc(signals.PriorUserMessages, func(text string) bool { return strings.HasPrefix(text, tc.opening) }),
			"%s, request %d has no summary among %.60q", tc.recording, tc.index, signals.PriorUserMessages)
		history := router.extractConversationHistory(ctx, ctx.SemanticRequest)
		require.True(t, slices.ContainsFunc(history, func(message ConversationMessage) bool { return strings.HasPrefix(message.Content, tc.opening) }),
			"%s, request %d: memory rewrites its query without the summary", tc.recording, tc.index)
		for _, text := range signals.PriorUserMessages {
			require.False(t, strings.HasPrefix(text, "<system") || strings.HasPrefix(text, antigravitySystemMessagePreamble), "a notice among the earlier turns: %.60q", text)
		}
	}
	branch := neutralTextMessage(llmprotocol.RoleUser, piBranchSummary+"\n\n<summary>\nThe parser was tried with a regex.\n</summary>")
	require.Equal(t, routinginput.Summary, messageWriter(branch, turnAuthors{harness: store.HarnessPi}))
}

// After a compaction OpenCode's own checkpoint, or its instructions, are all
// there is to route on. The label of a picture its tool read is no better text.
func TestAConversationOfTheHarnesssOwnIsRoutedOnItsLastMessage(t *testing.T) {
	router := &OpenAIRouter{Config: &config.RouterConfig{}}
	for _, only := range []string{
		"<conversation-checkpoint>\nThe user asked for the page's colors.\n</conversation-checkpoint>",
		"<system-update>\nThe working directory is /repo.\n</system-update>",
	} {
		body := mustToolLoopJSON(t, map[string]any{"model": "vllm-sr/auto", "messages": []map[string]any{
			chatUser(only), chatToolCall("call_1"),
			{"role": "tool", "tool_call_id": "call_1", "content": "Image read successfully: page.png [image/png]"},
			{"role": "user", "content": []map[string]any{{"type": "text", "text": "page.png"}, {"type": "image_url", "image_url": map[string]any{"url": toolMediaImage}}}},
		}})
		request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIChatV1, body)
		require.NoError(t, err)
		signals := router.requestSignals(&RequestContext{SemanticRequest: &request}, &request)
		require.Equal(t, only, signals.UserContent)
		require.False(t, signals.RoutingInput.Changed())
		require.False(t, signals.RoutingInput.Fallback, "no pattern of an operator's took it")
	}
}
