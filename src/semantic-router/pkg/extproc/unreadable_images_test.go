package extproc

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routerreplay/store"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/routing"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/selection"
)

// imageLeftOut is what a model that reads no images has in place of a PNG.
const imageLeftOut = "[An image (image/png) was left out here, because you cannot read images. Go on without it, and say so if you need what it shows.]"

// withoutEyes has models declare that they read no images. The GPTs of loopConfig
// do already, and any other model is taken to read them.
func withoutEyes(t *testing.T, models ...string) func(string) string {
	t.Helper()
	return func(cfg string) string {
		for _, model := range models {
			if name := "    - name: " + model + "\n"; !strings.HasPrefix(model, "gpt") {
				require.Contains(t, cfg, name)
				cfg = strings.Replace(cfg, name, name+"      capabilities: [chat, tools, reasoning, reasoning_continuity]\n", 1)
			}
		}
		return cfg
	}
}

// image is matrixPNG as the agent's API takes it.
func (agent *loopAgent) image() map[string]any {
	const inline = "data:image/png;base64," + matrixPNG
	switch agent.client {
	case llmprotocol.AnthropicMessagesV1:
		return map[string]any{"type": "image", "source": map[string]any{"type": "base64", "media_type": "image/png", "data": matrixPNG}}
	case llmprotocol.OpenAIResponsesV1:
		return map[string]any{"type": "input_image", "image_url": inline, "detail": "high"}
	}
	return map[string]any{"type": "image_url", "image_url": map[string]any{"url": inline}}
}

// imageTurn answers the last reply's call with an image, as agents do: in the
// result, or behind it where a Chat result has no place for one.
func (agent *loopAgent) imageTurn(t *testing.T) servedCall {
	t.Helper()
	if agent.client != llmprotocol.OpenAIChatV1 {
		return agent.toolTurn(t, []any{agent.image()})
	}
	agent.answer("(see attached image)")
	agent.history = append(agent.history, map[string]any{"role": "user", "content": []any{
		map[string]any{"type": "text", "text": "Attached image(s) from tool result:"}, agent.image(),
	}})
	return agent.send(t)
}

// ask adds a message of the user's.
func (agent *loopAgent) ask(parts ...any) {
	kind := map[bool]string{true: "input_text", false: "text"}[agent.client == llmprotocol.OpenAIResponsesV1]
	content := make([]any, len(parts))
	for index, part := range parts {
		content[index] = part
		if text, ok := part.(string); ok {
			content[index] = map[string]any{"type": kind, "text": text}
		}
	}
	agent.history = append(agent.history, map[string]any{"role": "user", "content": content})
}

// requireImage checks a backend's request for the image, or for the line in its
// place and the warning in the reply.
func requireImage(t *testing.T, call servedCall, index int, reads bool) {
	t.Helper()
	require.Equal(t, http.StatusOK, call.status, string(call.body))
	raw, err := json.Marshal(call.bodies[index])
	require.NoError(t, err)
	require.Equal(t, map[bool]int{true: 1}[reads], strings.Count(string(raw), matrixPNG), "the image in %s", raw)
	require.Equal(t, map[bool]int{false: 1}[reads], strings.Count(string(raw), imageLeftOut), "the line in %s", raw)
	require.Equal(t, !reads, strings.Contains(call.header.Get("x-vsr-warnings"), `field="content.image"`))
}

// requireDecisionHeld checks that a turn of the loop was not decided anew.
func requireDecisionHeld(t *testing.T, call servedCall) {
	t.Helper()
	require.Equal(t, "work", call.record.Decision)
	require.Empty(t, call.record.Signals.Keyword)
}

func conversationSent(body map[string]any) []any {
	if input, ok := body["input"].([]any); ok {
		return input
	}
	return body["messages"].([]any)
}

var imageClients = []llmprotocol.WireFormat{llmprotocol.AnthropicMessagesV1, llmprotocol.OpenAIResponsesV1, llmprotocol.OpenAIChatV1}

// An agent opens an image with its own tool. A model that reads none has a line in
// its place, in every API, and the loop goes on. The line stays as it is through
// the later requests, so the prompt before it stays cached, and a model that reads
// images still gets the image.
func TestALoopGoesOnWithoutAnImageItsModelCannotRead(t *testing.T) {
	for _, client := range imageClients {
		for _, model := range []string{"chat-a", "gpt-a", "claude-a"} {
			t.Run(string(client)+" to "+model, func(t *testing.T) {
				agent := newLoopAgent(t, client, withLoopModels(model), withoutEyes(t, model))
				agent.instruct(t, "WORK through the files")
				brought := agent.imageTurn(t)
				require.Equal(t, []string{model}, brought.called)
				requireImage(t, brought, 0, false)
				require.Equal(t, toolTurnHoldReason, protectionReason(brought))
				later := agent.toolTurn(t, "package a")
				requireImage(t, later, 0, false)
				before := conversationSent(brought.bodies[0])
				require.Equal(t, before, conversationSent(later.bodies[0])[:len(before)])

				agent.answer("package b")
				agent.say("Done.")
				other := agent.instruct(t, "Now something else")
				require.Equal(t, []string{"chat-b"}, other.called)
				requireImage(t, other, 0, true)
				agent.answer("package c")
				agent.say("Done.")
				again := agent.instruct(t, "WORK on")
				require.Equal(t, []string{model}, again.called)
				requireImage(t, again, 0, false)
				require.Equal(t, before, conversationSent(again.bodies[0])[:len(before)])
			})
		}
		t.Run(string(client)+" by the model's name", func(t *testing.T) {
			agent := newLoopAgent(t, client, withLoopModels("chat-a"), withoutEyes(t, "chat-a"))
			agent.model = "chat-a"
			agent.instruct(t, "Go through the files")
			requireImage(t, agent.imageTurn(t), 0, false)
		})
	}
}

// The user can act on a refusal of what they sent just now, so that stays one. The
// next message goes through, in the form each client gives it: these are the
// messages that Claude Code 2.1.358 and Codex 0.180.0 sent.
func TestAnImageOfTheUsersIsRefusedOnce(t *testing.T) {
	claudeCode := routing.HeaderField{Name: "x-claude-code-session-id", Value: "00000000-0000-4000-8000-000000000001"}
	for name, tc := range map[string]struct {
		client llmprotocol.WireFormat
		header []routing.HeaderField
		says   func(agent *loopAgent)
		next   func(agent *loopAgent)
	}{
		"Claude Code": {
			client: llmprotocol.AnthropicMessagesV1, header: []routing.HeaderField{claudeCode},
			says: func(agent *loopAgent) {
				agent.ask("<system-reminder>\nToday's date is 2026-01-01.\n</system-reminder>\n", "WORK on this picture", agent.image(), "[Image: source: /workspace/images/1.png]")
			},
			// It joins the messages that no reply stands between.
			next: func(agent *loopAgent) {
				agent.history = nil
				agent.ask("<system-reminder>\nToday's date is 2026-01-01.\n</system-reminder>\n", "WORK on this picture", agent.image(), "[Image: source: /workspace/images/1.png]\n",
					"<system-reminder>\nToolSearch is no longer available.\n</system-reminder>\n", "WORK without it")
			},
		},
		"Codex": {
			client: llmprotocol.OpenAIResponsesV1,
			says: func(agent *loopAgent) {
				agent.ask(`<image name=[Image #1] path="pixel.png">`, agent.image(), "</image>", "WORK on this picture")
			},
			next: func(agent *loopAgent) { agent.ask("WORK without it") },
		},
		"a Chat client": {
			client: llmprotocol.OpenAIChatV1,
			says:   func(agent *loopAgent) { agent.ask("WORK on this picture", agent.image()) },
			next:   func(agent *loopAgent) { agent.ask("WORK without it") },
		},
		"a Messages client": {
			client: llmprotocol.AnthropicMessagesV1,
			says:   func(agent *loopAgent) { agent.ask(agent.image(), "WORK on this picture") },
			next:   func(agent *loopAgent) { agent.ask("WORK without it") },
		},
	} {
		t.Run(name, func(t *testing.T) {
			agent := newLoopAgent(t, tc.client, withLoopModels("chat-a"), withoutEyes(t, "chat-a"))
			agent.extra = tc.header
			tc.says(agent)
			for range 2 { // Claude Code sends a refused request three times.
				refused := agent.exchange(t)
				require.Equal(t, http.StatusBadRequest, refused.status)
				require.Contains(t, string(refused.body), "image_input")
				require.Empty(t, refused.called)
			}
			tc.next(agent)
			served := agent.send(t)
			require.Equal(t, []string{"chat-a"}, served.called)
			requireImage(t, served, 0, false)
			requireImage(t, agent.toolTurn(t, "package a"), 0, false)
		})
	}
}

// Only an image of the user's newest message is one they can act on.
func TestWhichImagesTheUserSendsJustNow(t *testing.T) {
	const image = `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"` + matrixPNG + `"}}`
	text := func(says string) string {
		raw, _ := json.Marshal(map[string]string{"type": "text", "text": says})
		return string(raw)
	}
	user := func(parts ...string) string { return `{"role":"user","content":[` + strings.Join(parts, ",") + `]}` }
	const called = `{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"Read","input":{}}]}`
	const answered = `{"role":"assistant","content":"A red square."}`
	result := func(content string) string {
		return `{"type":"tool_result","tool_use_id":"toolu_1","content":[` + content + `]}`
	}
	for name, tc := range map[string]struct {
		harness  string
		messages []string
		want     bool
	}{
		"the user's":                     {"", []string{user(text("Look."), image)}, true},
		"a system message behind it":     {"", []string{user(text("Look."), image), `{"role":"system","content":"Be brief."}`}, true},
		"the harness's words behind it":  {store.HarnessClaudeCode, []string{user(text("Look."), image), user(text("<system-reminder>\nThe date changed.\n</system-reminder>"))}, true},
		"one of two":                     {"", []string{user(image, text("Look."), image, text("Compare them."))}, true},
		"answered":                       {"", []string{user(text("Look."), image), answered, user(text("And now?"))}, false},
		"answered, and the harness adds": {store.HarnessClaudeCode, []string{user(text("Look."), image), answered, user(text("<system-reminder>\nThe date changed.\n</system-reminder>"))}, false},
		"another message behind it":      {"", []string{user(text("Look."), image), user(text("Go on."))}, false},
		"a summary behind it":            {store.HarnessCodex, []string{user(text("Look."), image), user(text(codexSummary))}, false},
		"a tool's":                       {"", []string{user(text("Look.")), called, user(result(image))}, false},
		// Claude Code sends what the user writes while it works beside the results.
		"beside a tool's result": {store.HarnessClaudeCode, []string{user(text("Look.")), called, user(result(text("ok")), text("<system-reminder>\nThe user sent a new message while you were working: See this.\n</system-reminder>"), image)}, false},
		// It reads a file the user names, @pixel.png, before it sends their words.
		"a file Claude Code read": {store.HarnessClaudeCode, []string{user(text("<system-reminder>\nCalled the Read tool with the following input: {}\n</system-reminder>")), user(image, text("What is on @pixel.png?"))}, false},
		"a reminder behind it":    {store.HarnessClaudeCode, []string{user(text("Look."), image, text("<system-reminder>\nThe date changed.\n</system-reminder>"))}, true},
		"with its size":           {store.HarnessClaudeCode, []string{user(text("Look."), image, text("[Image: original 3456x2234, displayed at 2000x1293. Multiply coordinates by 1.73 to map to original image.]"))}, true},
	} {
		t.Run(name, func(t *testing.T) {
			request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.AnthropicMessagesV1,
				[]byte(`{"model":"m","max_tokens":9,"tools":[{"name":"Read","input_schema":{"type":"object"}}],"messages":[`+strings.Join(tc.messages, ",")+`]}`))
			require.NoError(t, err)
			require.Equal(t, tc.want, userSendsImage(request.Messages, turnAuthors{harness: tc.harness}))
		})
	}
}

// Beside a model that reads images nothing changes: the image goes there, a tool's
// and the user's. The loop stays on its decision.
func TestAnImageGoesToAModelThatReadsIt(t *testing.T) {
	for _, client := range imageClients {
		t.Run(string(client), func(t *testing.T) {
			agent := newLoopAgent(t, client, withLoopModels("chat-a", "claude-a"), withoutEyes(t, "chat-a"))
			first := agent.instruct(t, "WORK through the files")
			require.Equal(t, []string{"chat-a"}, first.called)
			require.Equal(t, []string{"work"}, first.record.Signals.Keyword)
			for _, call := range []servedCall{agent.imageTurn(t), agent.toolTurn(t, "package a")} {
				require.Equal(t, []string{"claude-a"}, call.called)
				requireImage(t, call, 0, true)
				requireDecisionHeld(t, call)
			}
			agent = &loopAgent{h: agent.h, client: client, session: "another", maxTokens: 256}
			agent.ask("WORK on this picture", agent.image())
			call := agent.send(t)
			require.Equal(t, []string{"claude-a"}, call.called)
			requireImage(t, call, 0, true)
		})
	}
}

// When the models that read images fail, those that don't take the loop over, last,
// and it stays there while the vendor that failed has a pause. An image that the
// user sends in the meantime goes to a model that reads it all the same.
func TestModelsWithoutEyesComeLast(t *testing.T) {
	four := replacing(t, "max_attempts: 2", "max_attempts: 4")
	for _, gateway := range []string{"standalone", "behind Envoy"} {
		start := func(t *testing.T, client llmprotocol.WireFormat, models ...string) *loopAgent {
			t.Helper()
			agent := newLoopAgent(t, client, append(withRetry(t, models...), withoutEyes(t, "chat-a"), four)...)
			if gateway == "behind Envoy" {
				agent.h.engine = routing.NewEngine(agent.h.router, routing.DefaultOptions)
			}
			return agent
		}
		for _, client := range imageClients {
			t.Run(gateway+"/"+string(client), func(t *testing.T) {
				agent := start(t, client, "claude-a", "chat-a")
				agent.instruct(t, "WORK through the files")
				agent.fails("claude-a", nil, unreachable, http.StatusGatewayTimeout, http.StatusGatewayTimeout)
				moved := agent.imageTurn(t)
				require.Equal(t, "chat-a", moved.called[len(moved.called)-1])
				requireImage(t, moved, len(moved.bodies)-1, false)
				require.Contains(t, moved.header.Get("x-vsr-warnings"), `fallback;model="claude-a"`)
				later := agent.toolTurn(t, "package a")
				require.Equal(t, []string{"chat-a"}, later.called)
				requireImage(t, later, 0, false)
				requireDecisionHeld(t, later)
				agent.answer("package b")
				agent.say("Done.")
				agent.ask("WORK on this picture", agent.image())
				require.Equal(t, []string{"claude-a"}, agent.send(t).called)
			})
		}
		t.Run(gateway+"/it failed before the image came", func(t *testing.T) {
			agent := start(t, llmprotocol.AnthropicMessagesV1, "claude-a", "chat-a")
			agent.instruct(t, "WORK through the files")
			agent.fails("claude-a", nil, unreachable, http.StatusGatewayTimeout, http.StatusGatewayTimeout)
			require.Contains(t, agent.toolTurn(t, "package a").called, "chat-a")
			brought := agent.imageTurn(t)
			require.Equal(t, []string{"chat-a"}, brought.called)
			requireImage(t, brought, 0, false)
		})
		t.Run(gateway+"/another that reads them comes first", func(t *testing.T) {
			agent := start(t, llmprotocol.AnthropicMessagesV1, "claude-a", "chat-a", "claude-b")
			agent.instruct(t, "WORK through the files")
			agent.fails("claude-a", nil, unreachable, http.StatusGatewayTimeout, http.StatusGatewayTimeout)
			moved := agent.imageTurn(t)
			require.Equal(t, "claude-b", moved.called[len(moved.called)-1])
			require.NotContains(t, moved.called, "chat-a")
			requireImage(t, moved, len(moved.bodies)-1, true)
		})
		t.Run(gateway+"/not for an image of the user's", func(t *testing.T) {
			agent := start(t, llmprotocol.AnthropicMessagesV1, "claude-a", "chat-a")
			agent.fails("claude-a", nil, unreachable, http.StatusGatewayTimeout, http.StatusGatewayTimeout)
			agent.ask("WORK on this picture", agent.image())
			failed := agent.exchange(t)
			require.Equal(t, http.StatusGatewayTimeout, failed.status, string(failed.body))
			require.NotContains(t, failed.called, "chat-a")
		})
	}
}

// The fallback has a model that reads no images in reserve when they alone keep it
// from serving, and are not of the user's newest message.
func TestOnlyTheImagesKeepAModelInReserve(t *testing.T) {
	refs := []config.ModelRef{{Model: "reads"}, {Model: "blind"}}
	router := &OpenAIRouter{Config: &config.RouterConfig{BackendModels: config.BackendModels{ModelConfig: map[string]config.ModelParams{
		"reads": {APIFormat: config.APIFormatOpenAI, Capabilities: []string{"chat", "vision", "file_input"}},
		"blind": {APIFormat: config.APIFormatOpenAI, Capabilities: []string{"chat"}},
	}}}}
	image := llmprotocol.Content{Kind: llmprotocol.ContentImage, MediaType: "image/png", Data: matrixPNG}
	file := llmprotocol.Content{Kind: llmprotocol.ContentFile, MediaType: "application/pdf", Data: "JVBERi0="}
	for name, tc := range map[string]struct {
		attached []llmprotocol.Content
		answered bool
		want     []config.ModelRef
	}{
		"an image in the history":     {[]llmprotocol.Content{image}, true, refs[1:]},
		"an image the user sends now": {[]llmprotocol.Content{image}, false, nil},
		"a file beside it":            {[]llmprotocol.Content{image, file}, true, nil},
	} {
		t.Run(name, func(t *testing.T) {
			request := testNeutralRequest("vllm-sr/auto", "Look.")
			request.Messages[0].Content = append(request.Messages[0].Content, tc.attached...)
			if tc.answered {
				said := func(role llmprotocol.Role, text string) llmprotocol.Message {
					return llmprotocol.Message{Role: role, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: text}}}
				}
				request.Messages = append(request.Messages, said(llmprotocol.RoleAssistant, "A red square."), said(llmprotocol.RoleUser, "And now?"))
			}
			ctx := &RequestContext{SemanticRequest: request, VSRSelectedDecision: &config.Decision{Name: "work", ModelRefs: refs}}
			_, err := router.capabilityEligibleSelectionContext(&selection.SelectionContext{DecisionName: "work", CandidateModels: refs}, nil, ctx)
			require.NoError(t, err)
			require.Equal(t, refs[:1], ctx.VSREligibleModelRefs)
			require.Equal(t, tc.want, ctx.withoutImages)
		})
	}
}

// A selector's limits are not known to hold for the models it never saw, so with
// those a failed request ends as before.
func TestASelectorsLimitsHoldForModelsWithoutEyes(t *testing.T) {
	reads, blind := []config.ModelRef{{Model: "reads"}}, []config.ModelRef{{Model: "blind"}}
	ctx := &RequestContext{VSREligibleModelRefs: reads, VSRPolicyEligibleModelRefs: reads, withoutImages: blind}
	require.False(t, ctx.hasOtherCandidates())
	require.False(t, ctx.goOnWithoutImages())
	ctx.VSRPolicyEligibleModelRefs = nil
	require.True(t, ctx.hasOtherCandidates())
	require.True(t, ctx.goOnWithoutImages())
	require.Equal(t, append(reads, blind...), ctx.VSREligibleModelRefs)
	require.False(t, ctx.goOnWithoutImages(), "once")
}
