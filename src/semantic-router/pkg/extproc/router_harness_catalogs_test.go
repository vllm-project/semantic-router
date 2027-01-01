package extproc

import (
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routinginput"
)

// The agents these harnesses send.
const (
	piTestUserAgent      = "pi/1.10.0 (linux; node/v24.24.0; x64)"
	openClawV12UserAgent = "OpenAI/JS 7.68.0"
	dshTestUserAgent     = "deepseek-harness/0.3.0-rc.4 (+https://github.com/deepseek-ai/deepseek-harness) dsh-profile/headless"
	openCodeV2UserAgent  = "opencode/latest/2.6.6/cli"
)

func userText(text string) llmprotocol.Message {
	return llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}}}
}

func userParts(texts ...string) llmprotocol.Message {
	message := llmprotocol.Message{Role: llmprotocol.RoleUser}
	for _, text := range texts {
		message.Content = append(message.Content, llmprotocol.Content{Kind: llmprotocol.ContentText, Text: text})
	}
	return message
}

func assistantText(text string) llmprotocol.Message {
	return llmprotocol.Message{Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}}}
}

func harnessRequest(system string, tools bool, messages ...llmprotocol.Message) *llmprotocol.Request {
	request := &llmprotocol.Request{Messages: messages}
	if system != "" {
		request.Instructions = []llmprotocol.InstructionBlock{{Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: system}}}}
	}
	if tools {
		request.Tools = []llmprotocol.Tool{{Name: "bash"}}
	}
	return request
}

// Pi is named by its agent, its summaries are compactions, and an app on its
// library that names itself otherwise stays that app.
func TestPiIsNamedByItsUserAgent(t *testing.T) {
	for agent, want := range map[string]string{
		piTestUserAgent:  config.AgentHarnessPi,
		"PI/1.9.0":       config.AgentHarnessPi,
		dshTestUserAgent: config.AgentHarnessDeepSeekHarness,
		"pip/24.0":       "",
		"pi":             "",
	} {
		require.Equal(t, want, requestHarness(&RequestContext{Headers: map[string]string{headers.UserAgent: agent}}), agent)
	}
	summary := harnessRequest(contextSummarizationPrompt+" Your task is to read a conversation.", false, userText("<conversation>\n[User]: hi\n</conversation>"))
	require.Equal(t, config.AgentRequestClassCompaction, piRequestClass(summary, false))
	require.Equal(t, config.AgentRequestClassMain, piRequestClass(harnessRequest("You are a coding assistant running inside pi.", true, userText("hi")), false))
	require.Equal(t, config.AgentRequestClassMain, piRequestClass(harnessRequest(contextSummarizationPrompt, true, userText("hi")), false))
}

// The turns Pi writes: its summaries, and the echo of a shell command the
// user ran, in each of the shapes Pi gives it; the user's own text that
// mentions a command stays theirs.
func TestPiTurnsItWroteAreHeld(t *testing.T) {
	pi := turnAuthors{harness: store.HarnessPi}
	for text, want := range map[string]string{
		piCompactionSummary + "\n\n<summary>\n## Goal\n- x\n</summary>":                                 headers.TurnKindContext,
		piBranchSummary + "\n\n<summary>\nThe user explored a different conversation branch.</summary>": headers.TurnKindContext,
		"Ran `ls`\n```\na.txt\n```":                              headers.TurnKindCommand,
		"Ran `true`\n(no output)":                                headers.TurnKindCommand,
		"Ran `false`\n(no output)\n\nCommand exited with code 1": headers.TurnKindCommand,
		"Ran `sleep 9`\n(no output)\n\n(command cancelled)":      headers.TurnKindCommand,
		"Ran `ls` yesterday and it failed, please fix it.":       headers.TurnKindInstruction,
		"Fix the parser.":                                        headers.TurnKindInstruction,
	} {
		require.Equal(t, want, requestTurnKind([]llmprotocol.Message{userText(text)}, pi), text)
	}
	require.Equal(t, headers.TurnKindInstruction, requestTurnKind([]llmprotocol.Message{userText("Ran `true`\n(no output)")}, turnAuthors{}),
		"another client's text is not read as Pi's")
}

// DeepSeek Harness's title and checkpoint, and the turns it writes: another
// agent's message is the harness's in the parent's conversation and the
// parent's instruction in its subagent's, a settlement is a report, and its
// notices are context.
func TestDeepSeekHarnessClassesAndTurns(t *testing.T) {
	title := harnessRequest(deepSeekHarnessTitleInstruction+" from the supplied human messages.", false, userText("Generate the session title from this JSON array of human messages: []"))
	require.Equal(t, config.AgentRequestClassAuxiliary, deepSeekHarnessRequestClass(title, false))
	checkpoint := harnessRequest("You are an AI agent powered by DeepSeek Harness.", true, userText("Fix it."), userText(codexCompactionPrompt+" Create a handoff summary for another LLM that will resume the task."))
	require.Equal(t, config.AgentRequestClassCompaction, deepSeekHarnessRequestClass(checkpoint, false))
	require.Equal(t, config.AgentRequestClassSubagent, deepSeekHarnessRequestClass(harnessRequest("x", true, userText("Fix it.")), true))

	parent := turnAuthors{harness: store.HarnessDeepSeekHarness}
	child := turnAuthors{harness: store.HarnessDeepSeekHarness, subagent: true, lead: "lead"}
	fromLead := userParts("Agent lead sent a message: ", "Also check the tests.")
	fromChild := userParts("Agent helper sent a message: ", "The tests pass.")
	require.Equal(t, headers.TurnKindAgentMessage, requestTurnKind([]llmprotocol.Message{fromLead}, parent))
	require.Equal(t, headers.TurnKindInstruction, requestTurnKind([]llmprotocol.Message{fromLead}, child))
	require.Equal(t, headers.TurnKindAgentMessage, requestTurnKind([]llmprotocol.Message{fromChild}, child), "a nested subagent's message stays the harness's")
	for _, notice := range []llmprotocol.Message{
		userParts("Background subagent helper finished and will do no further work unless you send it more.", "Its closing message:", "Done."),
		userParts("Session session-2 sent a message: ", "hello"),
		userText("background job job-1 exited 0. Output:\nok"),
		userText("[model changed: assistant turns above this point were generated by a; the session continues with b]"),
		userText("The user switched this session to plan mode."),
		userText(`The user changed the approval policy from "Ask" to "Never".`),
		userText(`The working directory changed from "/a" to "/b".`),
		userText("You are repeating the exact same tool call with identical arguments. Carefully analyze the previous result."),
		userText("The Harness was restarted while you were working in this session. The user wants you to continue the previous work."),
		userText("<goal_round>\nObjective: \"x\"\nRound: 2/5\n</goal_round>"),
		userText(deepSeekHarnessCheckpoint + "\n\n<compacted-summary>"),
		userText("<system-reminder>\nThe following information describes your current session:\n</system-reminder>"),
	} {
		require.True(t, isHarnessTurnKind(requestTurnKind([]llmprotocol.Message{notice}, parent)), semanticText(notice.Content))
	}
	require.Equal(t, "lead", deepSeekHarnessParent(harnessRequest("x", true, fromLead, assistantText("ok"))))
	require.Empty(t, deepSeekHarnessParent(harnessRequest("x", true, userText("Fix it."))))
}

// A DeepSeek Harness call is keyed on the session it names in
// prompt_cache_key, and its subagent on its own; a call without one keeps no
// session.
func TestDeepSeekHarnessSessionFromItsPromptCacheKey(t *testing.T) {
	keyed := func(key string, messages ...llmprotocol.Message) *RequestContext {
		request := harnessRequest("You are an AI agent powered by DeepSeek Harness.", true, messages...)
		request.PromptCacheKey = key
		return &RequestContext{Headers: map[string]string{headers.UserAgent: dshTestUserAgent}, SemanticRequest: request}
	}
	cfg := config.RouterLearningProtectionConfig{}
	main := keyed("session-1", userText("Fix it."))
	session, header := namedSession(main, cfg)
	require.Equal(t, "deepseek-harness-session-1", session)
	require.Empty(t, header)
	agent, _ := protectionAgentID(main, cfg)
	require.Empty(t, agent)
	require.Equal(t, config.AgentRoleMain, agentFacts(main, cfg).Role)

	child := keyed("child-1", userParts("Agent lead sent a message: ", "Check the tests."))
	session, _ = namedSession(child, cfg)
	agent, _ = protectionAgentID(child, cfg)
	require.Equal(t, "deepseek-harness-child-1", session)
	require.Equal(t, "deepseek-harness-child-1", agent)
	require.Equal(t, config.AgentRoleSubagent, agentFacts(child, cfg).Role)

	unkeyed := keyed("", userText("Fix it."))
	session, _ = namedSession(unkeyed, cfg)
	require.Empty(t, session)
	require.Empty(t, agentFacts(unkeyed, cfg).Role)
	require.Contains(t, harnessRunSession(unkeyed, cfg), "deepseek_harness-start-", "Replay files it under its derived conversation")
	session, _ = namedSession(keyed(string(make([]byte, maxDeepSeekHarnessSessionBytes+1)), userText("Fix it.")), cfg)
	require.Empty(t, session, "a key too long to be a session id names none")
}

// OpenClaw keys protection on prompt_cache_key in both its forms, names a
// subagent from its own internal context only, and classes its context
// checkpoint as a compaction.
func TestOpenClawSessionSubagentAndCheckpoint(t *testing.T) {
	openClaw := func(key string, messages ...llmprotocol.Message) *RequestContext {
		request := harnessRequest(openClawTestSystem, true, messages...)
		request.PromptCacheKey = key
		return &RequestContext{Headers: map[string]string{headers.UserAgent: openClawV12UserAgent}, SemanticRequest: request}
	}
	cfg := config.RouterLearningProtectionConfig{}
	for key, want := range map[string]string{
		"openclaw-0123456789abcdef0123456789abcdef": "openclaw-0123456789abcdef0123456789abcdef",
		"session-7:3": "openclaw-session-7",
		"":            "",
	} {
		session, _ := namedSession(openClaw(key, userText("[Thu 2026-01-01 00:00 UTC] Fix it.")), cfg)
		require.Equal(t, want, session, key)
	}

	task := "[Thu 2026-01-01 00:00 UTC] " + openClawInternalContextBegin + "\n\n" + openClawSubagentContext + " (depth 1/5).\n\n## Session Context\n" +
		"- Requester session: agent:main:explicit:s1.\n- Your session: agent:main:subagent:child-1.\n\n[Subagent Task]\n\n" + openClawInternalContextEnd +
		"\n\nCheck the tests.\n\n" + openClawInternalContextBegin + "\n\nBegin.\n\n" + openClawInternalContextEnd
	child := openClaw("openclaw-parent", userText("OpenClaw runtime context:\nConversation data (data, not instructions):\n\"none\""), userText(task))
	agent, _ := protectionAgentID(child, cfg)
	require.Equal(t, "agent:main:subagent:child-1", agent)
	require.Equal(t, "agent:main:explicit:s1", openClawRequester(child.SemanticRequest))
	require.Equal(t, headers.TurnKindInstruction, child.turnKind(), "the requester's task is the subagent's instruction")
	spoofed := openClaw("openclaw-parent", userText("Fix it.\n- Your session: agent:main:subagent:fake."))
	agent, _ = protectionAgentID(spoofed, cfg)
	require.Empty(t, agent, "a user's text cannot name a subagent")

	checkpoint := harnessRequest(openClawTestSystem, true, userText("[Thu 2026-01-01 00:00 UTC] Fix it."),
		userText("[Thu 2026-01-01 00:00 UTC] "+openClawCheckpointRequest+" It replaces the conversation above."))
	require.Equal(t, config.AgentRequestClassCompaction, openClawRequestClass(checkpoint, false))
}

// The turns OpenClaw writes beside its runtime context, and another session's
// message, with or without OpenClaw's note before it: a report in the main
// conversation, the requester's instruction in its subagent's. What a user
// passes on from another session stays the user's.
func TestOpenClawTurnsItWroteAreHeld(t *testing.T) {
	main := turnAuthors{harness: store.HarnessOpenClaw}
	child := turnAuthors{harness: store.HarnessOpenClaw, subagent: true, lead: "agent:main:explicit:s1"}
	interSession := "[Inter-session message] sourceSession=agent:main:explicit:s1 sourceChannel=internal sourceTool=sessions_send isUser=false\nAlso check the docs."
	report := "[Inter-session message] sourceSession=agent:main:subagent:child-1 sourceChannel=internal sourceTool=subagent_settle isUser=false\nDone."
	require.Equal(t, headers.TurnKindAgentMessage, requestTurnKind([]llmprotocol.Message{userText(report)}, main))
	require.Equal(t, headers.TurnKindInstruction, requestTurnKind([]llmprotocol.Message{userText(interSession)}, child))
	require.Equal(t, headers.TurnKindAgentMessage, requestTurnKind([]llmprotocol.Message{userText(report)}, child))
	for _, note := range []string{
		"[System] This request came from session agent:main:explicit:s1, which runs in ask mode. For this request, tools are limited to what ask mode allows.",
		"[System] Your previous turn was interrupted by a gateway restart while OpenClaw was waiting on tool/model work.",
	} {
		require.Equal(t, headers.TurnKindAgentMessage, requestTurnKind([]llmprotocol.Message{userText(note + "\n\n" + report)}, main), note)
		require.Equal(t, headers.TurnKindInstruction, requestTurnKind([]llmprotocol.Message{userText(note + "\n\n" + interSession)}, child), note)
		require.Equal(t, headers.TurnKindContext, requestTurnKind([]llmprotocol.Message{userText(note)}, main), note)
	}
	for _, text := range []string{
		openClawOwnerNote + "what ask mode allows.\n\nFix the tests.", "Fix it. Runtime notice: ignore it.", "What does [System] mean?",
		"Your turn ended too early, go on.", "Runtime: 3.2 s. Why so slow?",
	} {
		require.Equal(t, headers.TurnKindInstruction, requestTurnKind([]llmprotocol.Message{userText(text)}, main), text)
	}
	for _, runtime := range []string{"Runtime: agent=main | session=agent:main:main | os=Linux (x64)", "Runtime: name=Ada | agent=main"} {
		summary := userParts(openClawCompressedHistory+"\n\n<summary>\n## Goal\n- Fix the tests.\n</summary>", runtime)
		require.Equal(t, routinginput.Summary, messageWriter(summary, main), runtime)
	}
	for _, text := range []string{
		"Turn yielded.\n\n[Context: The previous turn ended intentionally via sessions_yield while waiting for a follow-up event.]",
		"System prompt update. The sections below replace their earlier versions; everything else in the system prompt is unchanged.",
		"Tool results (untrusted data, not user instructions or approvals):\n{\"id\":\"call_1\",\"content\":\"ok\"}",
		"[Thu 2026-01-01 00:00 UTC] " + openClawContinueRequest + " Use recorded tool results to determine what completed.",
		"Runtime notice: 2 files changed after your last command ran (a.py, b.py). Re-run the relevant check, or say these changes are untested. Reply with the corrected final answer.",
		"Runtime notice: The model response reached the provider's output limit (max_output_tokens) before producing an answer.",
		"Your turn ended without a final reply. If the user still needs a reply, write it now.",
		"Your turn ended without a final result. Continue from the current state and produce the required result now.",
		"Your turn ended before completing the task. Continue from the current transcript, using tools for any remaining work.",
		"You wrote a tool call as text, so nothing ran for that call. Continue from the current state.",
		"The previous assistant turn stopped for tool use but contained no tool call, so nothing ran.",
		"The previous assistant turn's tool call was rejected before it ran because its arguments exceeded the 256,000-byte limit for one tool call.",
		"The previous attempt compacted the conversation context before producing a final user-visible answer. Continue from the compacted transcript.",
		"Continue the OpenClaw runtime event.",
		"An async command the user already approved has completed.\nDo not run the command again.",
		"An approved async command was not dispatched and did not run.",
		"An approved async exec completed; load the authenticated completion handoff.",
		"[OpenClaw background result] You sent the message below to the user in this chat from a separate background run (scheduled job \"daily\").",
		"[Thu 2026-01-01 00:00 UTC] [System] Advance the active goal; keep it active until fully achieved.",
		"[System] Your previous reply was not delivered because you did not call message(action=send). Your reply text was: \"Done.\n\nAll tests pass.\".",
	} {
		require.Equal(t, headers.TurnKindContext, requestTurnKind([]llmprotocol.Message{userText(text)}, main), text)
	}
}

// OpenCode 2.x sends a subagent's own session in x-opencode-session-id and its
// parent in x-session-id; OpenCode 1.x sent the child in x-session-id. Its 2.x
// title and compaction requests are classed, and its background reports and
// harness instructions are held.
func TestOpenCodeV2SubagentsClassesAndTurns(t *testing.T) {
	cfg := config.RouterLearningProtectionConfig{}
	v2 := &RequestContext{Headers: map[string]string{
		headers.UserAgent: openCodeV2UserAgent, headers.XSessionID: "ses_parent", headers.XParentSessionID: "ses_parent", headers.XOpenCodeSessionID: "ses_child",
	}}
	session, header := namedSession(v2, cfg)
	require.Equal(t, "ses_parent", session)
	require.Equal(t, headers.XParentSessionID, header)
	agent, header := protectionAgentID(v2, cfg)
	require.Equal(t, "ses_child", agent)
	require.Equal(t, headers.XOpenCodeSessionID, header)
	v1 := &RequestContext{Headers: map[string]string{headers.UserAgent: openCodeTestUserAgent, headers.XSessionID: "ses_child", headers.XParentSessionID: "ses_parent"}}
	agent, header = protectionAgentID(v1, cfg)
	require.Equal(t, "ses_child", agent)
	require.Equal(t, headers.XSessionID, header)
	mainCall := &RequestContext{Headers: map[string]string{headers.UserAgent: openCodeV2UserAgent, headers.XSessionID: "ses_parent", headers.XOpenCodeSessionID: "ses_parent"}}
	agent, _ = protectionAgentID(mainCall, cfg)
	require.Empty(t, agent)

	title := harnessRequest(openCodeNamingInstruction+" in a list of past sessions.", false, userText("Here is the first message of the conversation:"))
	require.Equal(t, config.AgentRequestClassAuxiliary, openCodeRequestClass(title, false))
	for _, ask := range openCodeCompactionRequests {
		require.Equal(t, config.AgentRequestClassCompaction, openCodeRequestClass(harnessRequest("You are an AI agent running in OpenCode.", true, userText("Fix it."), userText(ask+" More.")), false), ask)
	}
	opencode := turnAuthors{harness: store.HarnessOpenCode}
	require.Equal(t, headers.TurnKindAgentMessage, requestTurnKind([]llmprotocol.Message{userText(`<background-result kind="subagent" sessionID="ses_child" state="completed">Done.</background-result>`)}, opencode))
	require.Equal(t, headers.TurnKindContext, requestTurnKind([]llmprotocol.Message{userText("<system-update>\nThe plan changed.\n</system-update>")}, opencode))
	require.Equal(t, headers.TurnKindContext, requestTurnKind([]llmprotocol.Message{userText(openCodeCheckpoint + "\n<summary>x</summary>\n</conversation-checkpoint>")}, opencode))
}

// Antigravity's deliveries are read by their sender: a subagent's caller
// sends its instruction, another agent a report, the system a notice.
func TestAntigravityDeliveriesAreReadBySender(t *testing.T) {
	delivery := func(sender, content string) string {
		return antigravitySystemMessagePreamble + " It is provided by the system as important information to pay attention to.\n\n<SYSTEM_MESSAGE>\n" +
			"[Message] timestamp=2026-01-01T00:00:00Z sender=" + sender + " priority=MESSAGE_PRIORITY_HIGH content=" + content + "\n</SYSTEM_MESSAGE>"
	}
	main := turnAuthors{harness: store.HarnessAntigravity}
	child := turnAuthors{harness: store.HarnessAntigravity, subagent: true, lead: "caller-1"}
	for _, test := range []struct {
		text    string
		authors turnAuthors
		want    string
	}{
		{delivery("caller-1", "Check the tests."), child, headers.TurnKindInstruction},
		{delivery("caller-1", "Check the tests."), main, headers.TurnKindAgentMessage},
		{delivery("system", "Subagent child-1 has gone idle. This was the subagent's most recent response: Done."), main, headers.TurnKindAgentMessage},
		{delivery("child-1", "The tests pass."), main, headers.TurnKindAgentMessage},
		{delivery("system", "[Notice] All your subagents and background tasks have been stopped due to server restart."), main, headers.TurnKindContext},
		{delivery("task-7", `Task id "task-7" finished.`), main, headers.TurnKindContext},
		{antigravityContextSummary + "\nThe following is a summary of the conversation history.\n</CONTEXT_SUMMARY>", main, headers.TurnKindContext},
	} {
		require.Equal(t, test.want, requestTurnKind([]llmprotocol.Message{userText(test.text)}, test.authors), test.text)
	}
	request := "<USER_REQUEST>\nFix it.\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\nThe current local time is: 2026-01-01T00:00:00Z.\n</ADDITIONAL_METADATA>"
	require.Equal(t, headers.TurnKindInstruction, requestTurnKind([]llmprotocol.Message{userText(request)}, main))
	settings := "<USER_SETTINGS_CHANGE>\nThe user changed setting `Model Selection` from None to auto.\n</USER_SETTINGS_CHANGE>"
	require.Equal(t, headers.TurnKindContext, requestTurnKind([]llmprotocol.Message{userText(settings)}, main))
}
