package extproc

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	core "github.com/envoyproxy/go-control-plane/envoy/config/core/v3"
	"github.com/stretchr/testify/require"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/headers"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// effortTalk is a conversation in short: "u:words" for the user, "a" for a
// reply, "r:call" for a tool result, "m" for its media. An effort in its place
// reads "<high>".
func effortTalk(effort, talk string) llmprotocol.Request {
	request := llmprotocol.Request{Generation: 1, ReasoningEffort: effort}
	for _, said := range strings.Fields(talk) {
		role, words, _ := strings.Cut(said, ":")
		message := llmprotocol.Message{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{{Kind: llmprotocol.ContentText, Text: words}}}
		switch role {
		case "a":
			message.Role = llmprotocol.RoleAssistant
		case "r":
			message.Role = llmprotocol.RoleTool
			message.Content = []llmprotocol.Content{{Kind: llmprotocol.ContentToolResult, ToolResult: &llmprotocol.ToolResult{CallID: words}}}
		case "m":
			message.ToolResultMedia = true
		}
		request.Messages = append(request.Messages, message)
	}
	// A client that marks its prompt for the cache moves the mark along.
	last := &request.Messages[len(request.Messages)-1]
	last.Content[0].Cache = &llmprotocol.CacheDirective{Type: "ephemeral"}
	return request
}

// spelled is a request in the same short form, its own effort first.
func spelled(request llmprotocol.Request) string {
	said := []string{request.ReasoningEffort + " |"}
	for _, message := range request.Messages {
		switch {
		case message.ReasoningEffort != "":
			said = append(said, "<"+message.ReasoningEffort+">")
		case message.Role == llmprotocol.RoleAssistant:
			said = append(said, "a")
		case message.Role == llmprotocol.RoleTool:
			said = append(said, "r:"+message.Content[0].ToolResult.CallID)
		case message.ToolResultMedia:
			said = append(said, "m")
		default:
			said = append(said, "u:"+message.Content[0].Text)
		}
	}
	return strings.Join(said, " ")
}

// Each line of a conversation is the client's next request and the effort of its
// decision, and what the provider gets.
func TestAnEffortStandsWhereItChanged(t *testing.T) {
	type line struct{ effort, talk, sent string }
	for name, test := range map[string]struct {
		target llmprotocol.WireFormat
		lines  []line
	}{
		"it never changes": {llmprotocol.OpenAIResponsesV1, []line{
			{"low", "u:1", "low | u:1"},
			{"low", "u:1 a r:1", "low | u:1 a r:1"},
			{"low", "u:1 a r:1 a u:2", "low | u:1 a r:1 a u:2"},
		}},
		"up, and down again": {llmprotocol.OpenAIResponsesV1, []line{
			{"low", "u:1", "low | u:1"},
			{"high", "u:1 a u:2", "low | u:1 a <high> u:2"},
			{"high", "u:1 a u:2 a r:1", "low | u:1 a <high> u:2 a r:1"},
			{"low", "u:1 a u:2 a r:1 a u:3", "low | u:1 a <high> u:2 a r:1 a <low> u:3"},
			{"low", "u:1 a u:2 a r:1 a u:3 a u:4", "low | u:1 a <high> u:2 a r:1 a <low> u:3 a u:4"},
		}},
		"the same words again": {llmprotocol.OpenAIResponsesV1, []line{
			{"low", "u:go", "low | u:go"},
			{"high", "u:go a u:go", "low | u:go a <high> u:go"},
			{"high", "u:go a u:go a u:go", "low | u:go a <high> u:go a u:go"},
		}},
		"the instruction is decided again": {llmprotocol.OpenAIResponsesV1, []line{
			{"low", "u:1", "low | u:1"},
			{"high", "u:1 a u:2", "low | u:1 a <high> u:2"},
			{"max", "u:1 a u:2", "low | u:1 a <max> u:2"},
			{"low", "u:1 a u:2", "low | u:1 a u:2"},
		}},
		"in the middle of a loop": {llmprotocol.OpenAIResponsesV1, []line{
			{"low", "u:1", "low | u:1"},
			{"high", "u:1 a r:1 r:2", "low | u:1 a r:1 r:2 <high>"},
			{"high", "u:1 a r:1 r:2 a r:1", "low | u:1 a r:1 r:2 <high> a r:1"},
			{"low", "u:1 a r:1 r:2 a r:1 a r:3 m", "low | u:1 a r:1 r:2 <high> a r:1 a r:3 <low> m"},
		}},
		"the user breaks in": {llmprotocol.OpenAIResponsesV1, []line{
			{"low", "u:1", "low | u:1"},
			{"high", "u:1 a r:1", "low | u:1 a r:1 <high>"},
			{"high", "u:1 a r:1 u:stop", "low | u:1 a r:1 <high> u:stop"},
			{"max", "u:1 a r:1 u:stop", "low | u:1 a r:1 <max> u:stop"}, // Never two in a row.
			{"max", "u:1 a r:1 u:stop a u:2", "low | u:1 a r:1 <max> u:stop a u:2"},
		}},
		"in the middle of a loop, on Claude": {llmprotocol.AnthropicMessagesV1, []line{
			{"low", "u:1 a u:2", "low | u:1 a u:2"},
			{"high", "u:1 a u:2 a r:1", "high | u:1 a u:2 a r:1"},
			{"low", "u:1 a u:2 a r:1 a u:3", "high | u:1 a u:2 a r:1 a <low> u:3"},
			{"max", "u:1 a u:2 a r:1 a u:3 a r:2", "high | u:1 a u:2 a r:1 a <max> u:3 a r:2"},
		}},
		"in a loop another Claude began": {llmprotocol.AnthropicMessagesV1, []line{
			{"low", "u:1", "low | u:1"},
			{"high", "u:1 a u:2 a r:1", "low | u:1 a <high> u:2 a r:1"},
		}},
		"nothing answered yet": {llmprotocol.OpenAIResponsesV1, []line{
			{"low", "u:1", "low | u:1"},
			{"high", "u:1", "high | u:1"},
			{"high", "u:1 a r:1", "high | u:1 a r:1"},
		}},
		"the history was compacted": {llmprotocol.OpenAIResponsesV1, []line{
			{"low", "u:1", "low | u:1"},
			{"high", "u:1 a u:2", "low | u:1 a <high> u:2"},
			{"high", "u:1 u:2 u:summary", "high | u:1 u:2 u:summary"},
			{"low", "u:1 u:2 u:summary a u:3", "high | u:1 u:2 u:summary a <low> u:3"},
		}},
		"no effort at all": {llmprotocol.OpenAIResponsesV1, []line{
			{"", "u:1", " | u:1"},
			{"high", "u:1 a u:2", " | u:1 a <high> u:2"},
			{"", "u:1 a u:2 a u:3", " | u:1 a u:2 a u:3"}, // There is no word for the model's own.
		}},
		"no user": {llmprotocol.OpenAIResponsesV1, []line{{"low", "a", "low | a"}, {"high", "a r:1", "high | a r:1"}}},
	} {
		t.Run(name, func(t *testing.T) {
			var known placedEfforts
			for _, line := range test.lines {
				request, untouched := effortTalk(line.effort, line.talk), effortTalk(line.effort, line.talk)
				sent, next := known.place(request, test.target)
				require.Equal(t, line.sent, spelled(sent))
				require.Equal(t, untouched, request, "the client's request changed")
				changed := line.sent != spelled(request)
				require.Equal(t, changed, sent.Generation != request.Generation)
				require.Equal(t, changed, sent.KeepMessageEfforts)
				known = next
			}
		})
	}
}

// A conversation of any length keeps a bounded number of changes.
func TestAConversationKeepsSoManyEfforts(t *testing.T) {
	var known placedEfforts
	talk, sent := "u:0", llmprotocol.Request{}
	for turn := range placedEffortChanges + 2 {
		sent, known = known.place(effortTalk([]string{"low", "high"}[turn%2], talk), llmprotocol.OpenAIResponsesV1)
		talk += fmt.Sprintf(" a u:%d", turn+1)
	}
	require.Empty(t, known.Changes)
	require.Equal(t, "high", sent.ReasoningEffort)
}

// pacedRouter answers with model, at high effort what begins with HARD, without
// thinking what begins with NOTE, and at low effort anything else.
func pacedRouter(t *testing.T, model string) *OpenAIRouter {
	t.Helper()
	const paced = "capabilities: [chat, tools, reasoning, mid_conversation_effort]"
	settings := map[string]string{
		"gpt":    "api_format: responses, reasoning: {family: gpt-5.6}, " + paced + ", backend_refs: [{provider: openai}]",
		"unsaid": "api_format: responses, reasoning: {family: gpt-5.6}, backend_refs: [{provider: openai}]",
		"claude": "api_format: messages, reasoning: {family: claude-effort-adaptive}, " + paced + ", backend_refs: [{provider: anthropic}]",
		"chat":   `api_format: openai, backend_refs: [{provider: vllm, endpoint: "http://127.0.0.1:8000/v1"}]`,
	}[model]
	efforts := []string{"use_reasoning: true, reasoning_effort: high", "use_reasoning: false", "use_reasoning: true, reasoning_effort: low"}
	if model == "chat" {
		efforts = []string{"weight: 1", "weight: 1", "weight: 1"}
	}
	saved := routerPlacedEfforts
	routerPlacedEfforts = newSessionMemo("placed-efforts", sessionMemoLimit, sessionMemoBytes)
	t.Cleanup(func() { routerPlacedEfforts = saved })
	return dispatchPluginsRouter(t, fmt.Sprintf(`
version: v0.5
providers:
  models:
    - {name: %[1]s, %[2]s}
recipes:
  - name: default
    signals:
      keywords:
        - {name: hard, operator: OR, keywords: ["HARD"], case_sensitive: true}
        - {name: note, operator: OR, keywords: ["NOTE"], case_sensitive: true}
    decisions:
      - {name: hard, priority: 3, rules: {operator: AND, conditions: [{type: keyword, name: hard}]}, modelRefs: [{model: %[1]s, %[3]s}]}
      - {name: note, priority: 2, rules: {operator: AND, conditions: [{type: keyword, name: note}]}, modelRefs: [{model: %[1]s, %[4]s}]}
      - {name: work, priority: 1, rules: {operator: AND, conditions: []}, modelRefs: [{model: %[1]s, %[5]s}]}
`, model, settings, efforts[0], efforts[1], efforts[2]))
}

// pacedTalk sends the user's messages one by one, each with a reply to the one
// before, and spells what the provider gets for the last.
func pacedTalk(t *testing.T, router *OpenAIRouter, said ...string) (string, *RequestContext) {
	t.Helper()
	messages := []map[string]any{}
	for index, words := range said {
		if index > 0 {
			messages = append(messages, map[string]any{"role": "assistant", "content": "Done."})
		}
		messages = append(messages, map[string]any{"role": "user", "content": words})
	}
	body, err := json.Marshal(map[string]any{"model": "vllm-sr/auto", "max_completion_tokens": 900, "messages": messages})
	require.NoError(t, err)
	response, ctx := sendThroughPlugins(t, router, "/v1/chat/completions", string(body))
	return spelledWire(forwardedJSON(t, response)), ctx
}

// spelledWire is a provider's request in the short form of effortTalk.
func spelledWire(wire map[string]any) string {
	effortOf := func(at map[string]any, member string) string {
		settings, _ := at[member].(map[string]any)
		effort, _ := settings["effort"].(string)
		return effort
	}
	own := effortOf(wire, "reasoning") + effortOf(wire, "output_config")
	if effort, ok := wire["reasoning_effort"].(string); ok {
		own = effort
	}
	said := []string{own + " |"}
	items, _ := wire["input"].([]any)
	messages, _ := wire["messages"].([]any)
	for _, item := range append(items, messages...) {
		item := item.(map[string]any)
		switch effort := effortOf(item, "reasoning") + effortOf(item, "output_config"); {
		case effort != "":
			said = append(said, "<"+effort+">")
		case item["role"] == "assistant":
			said = append(said, "a")
		default:
			content, _ := json.Marshal(item["content"])
			for _, word := range []string{"HARD", "NOTE", "easy"} {
				if strings.Contains(string(content), word) {
					said = append(said, "u:"+word)
				}
			}
		}
	}
	return strings.Join(said, " ")
}

// The effort of a decision goes into the conversation of a model that is said to
// take it, and is reported as the reply's. Any other gets it as the request's own.
func TestADecisionsEffortGoesWhereTheModelTakesIt(t *testing.T) {
	for model, want := range map[string][3]string{
		"gpt":    {"low | u:easy", "low | u:easy a <high> u:HARD", "low | u:easy a <high> u:HARD a <low> u:easy"},
		"claude": {"low | u:easy", "low | u:easy a <high> u:HARD", "low | u:easy a <high> u:HARD a <low> u:easy"},
		"unsaid": {"low | u:easy", "high | u:easy a u:HARD", "low | u:easy a u:HARD a u:easy"},
	} {
		router, said := pacedRouter(t, model), []string{"easy 1", "HARD 2", "easy 3"}
		for turn, effort := range []string{"low", "high", "low"} {
			sent, ctx := pacedTalk(t, router, said[:turn+1]...)
			require.Equal(t, want[turn], sent, model)
			require.Equal(t, effort, ctx.dispatchReasoningEffort, model)
		}
	}
}

// With thinking off Claude refuses an effort in the conversation. The efforts are
// back in their places once it thinks again. To a GPT no reasoning is an effort
// like any other.
func TestAnInstructionWithoutThinkingInBetween(t *testing.T) {
	said := []string{"easy 1", "HARD 2", "NOTE 3", "HARD 4"}
	for model, want := range map[string][2]string{
		"claude": {" | u:easy a u:HARD a u:NOTE", "low | u:easy a <high> u:HARD a u:NOTE a u:HARD"},
		"gpt":    {"low | u:easy a <high> u:HARD a <none> u:NOTE", "low | u:easy a <high> u:HARD a <none> u:NOTE a <high> u:HARD"},
	} {
		router := pacedRouter(t, model)
		pacedTalk(t, router, said[:1]...)
		pacedTalk(t, router, said[:2]...)
		sent, _ := pacedTalk(t, router, said[:3]...)
		require.Equal(t, want[0], sent, model)
		sent, _ = pacedTalk(t, router, said...)
		require.Equal(t, want[1], sent, model)
	}
}

// A count of the conversation's tokens has no efforts, and the next request finds
// them as they were.
func TestACountLeavesTheEffortsOut(t *testing.T) {
	router := pacedRouter(t, "claude")
	send := func(path, effort, talk string) string {
		messages := []map[string]any{}
		for index, words := range strings.Split(talk, ",") {
			messages = append(messages, map[string]any{"role": []string{"user", "assistant"}[index%2], "content": words})
		}
		request := map[string]any{"model": "vllm-sr/auto", "max_tokens": 900, "messages": messages}
		if effort != "" { // The Router passes on a count for a model by name.
			request["model"], request["output_config"] = "claude", map[string]string{"effort": effort}
		}
		body, err := json.Marshal(request)
		require.NoError(t, err)
		response, _ := sendThroughPlugins(t, router, path, string(body))
		return spelledWire(forwardedJSON(t, response))
	}
	send("/v1/messages", "", "easy 1")
	send("/v1/messages", "", "easy 1,Done.,HARD 2")
	require.Equal(t, " | u:easy a u:HARD a u:easy", send(messagesCountPath, "max", "easy 1,Done.,HARD 2,Done.,easy 3"))
	require.Equal(t, "low | u:easy a <high> u:HARD a <low> u:easy", send("/v1/messages", "", "easy 1,Done.,HARD 2,Done.,easy 3"))
}

// Each model has a record of the conversation, since each has a cached prompt of
// its own. A housekeeping call over the conversation, such as its compaction,
// reads that prompt. The calls a looper makes have conversations of their own.
func TestWhoseEffortsTheRouterRemembers(t *testing.T) {
	router := pacedRouter(t, "gpt")
	router.Config.ModelConfig["other"] = router.Config.ModelConfig["gpt"]
	_, ctx := pacedTalk(t, router, "easy 1")
	record := func(model string) sessionMemoKey {
		router.placeEffort(ctx.SemanticRequest, ctx, llmprotocol.OpenAIResponsesV1, model)
		return ctx.placedEffort.record
	}
	own := record("gpt")
	require.NotEqual(t, own, record("other"))
	ctx.Headers[headers.XClaudeCodeRequestClass] = "compact"
	require.NotEmpty(t, protectionSideRequestClass(ctx))
	require.Equal(t, own, record("gpt"))
	ctx.LooperRequest = true
	router.placeEffort(ctx.SemanticRequest, ctx, llmprotocol.OpenAIResponsesV1, "gpt")
	require.Nil(t, ctx.placedEffort)
}

// The model that answers in place of another one goes on from there too.
func TestAFallbackRemembersItsEffort(t *testing.T) {
	router, _ := setupFallbackTestRouter(t, fallback.DefaultEnabledPolicy())
	params := router.Config.ModelConfig["model-fallback-1"]
	params.MidConversationEffort = true
	router.Config.ModelConfig["model-fallback-1"] = params
	saved := routerPlacedEfforts
	routerPlacedEfforts = newSessionMemo("placed-efforts", sessionMemoLimit, sessionMemoBytes)
	t.Cleanup(func() { routerPlacedEfforts = saved })
	ctx := withRoutingFacts(testFallbackRequestContext("model-primary", []string{"model-primary", "model-fallback-1"}))
	ctx.SessionID, ctx.SessionProvenance = "a session", SessionProvenanceHeader
	router.fallbackCaller = func(context.Context, string, []byte, map[string]string) ([]byte, int, error) {
		return []byte(fallbackCandidateAnswer), http.StatusOK, nil
	}
	_, err := router.handleResponseHeaders(upstreamStatus("503"), ctx)
	require.NoError(t, err)
	require.Equal(t, 1, routerPlacedEfforts.order.Len())
}

// Another Router finds the efforts in the shared store. Without one it begins
// anew, which costs the cached prompt and nothing else.
func TestAnotherRouterPlacesTheEfforts(t *testing.T) {
	for shared, want := range map[bool]string{
		true:  "low | u:easy a <high> u:HARD a u:HARD",
		false: "high | u:easy a u:HARD a u:HARD",
	} {
		t.Run(fmt.Sprintf("shared store: %t", shared), func(t *testing.T) {
			router := pacedRouter(t, "gpt")
			if shared {
				publishSharedMemoStore(t)
			}
			pacedTalk(t, router, "easy 1")
			pacedTalk(t, router, "easy 1", "HARD 2")
			routerPlacedEfforts = newSessionMemo("placed-efforts", sessionMemoLimit, sessionMemoBytes)
			sent, _ := pacedTalk(t, router, "easy 1", "HARD 2", "HARD 3")
			require.Equal(t, want, sent)
		})
	}
}

// A client that changes the effort in its conversation itself keeps its change
// where the model takes one. Elsewhere the decision's effort counts, or without
// one the effort the client asks for now.
func TestAClientsEffortInItsConversation(t *testing.T) {
	const body = `{"model":"vllm-sr/auto","store":false,"reasoning":{"effort":"medium"},"input":[{"role":"user","content":"easy 1"},
		{"role":"assistant","content":"Done."},{"type":"configuration_update","reasoning":{"effort":"max"}},{"role":"user","content":"easy 2"}]}`
	for model, want := range map[string][2]string{
		"gpt":    {"low | u:easy a <max> u:easy", "max"},
		"claude": {"low | u:easy a <max> u:easy", "max"},
		"unsaid": {"low | u:easy a u:easy", "low"},
		"chat":   {"max | u:easy a u:easy", "max"},
	} {
		response, ctx := sendThroughPlugins(t, pacedRouter(t, model), "/v1/responses", body)
		require.Equal(t, want[0], spelledWire(forwardedJSON(t, response)), model)
		require.Equal(t, want[1], ctx.dispatchReasoningEffort, model)
		require.Equal(t, "max", ctx.clientReasoningEffort, "what when_client_unset goes by")
	}
}

// The efforts a client sets in its conversation are fitted to the model as the
// request's own is: to the levels of its family, and to what its backends take.
func TestAClientsEffortInItsConversationIsOneTheModelTakes(t *testing.T) {
	const body = `{"model":"model","store":false,"max_output_tokens":900,"reasoning":{"effort":%q},"input":[{"role":"user","content":"easy 1"},
		{"role":"assistant","content":"Done."},{"type":"configuration_update","reasoning":{"effort":%q}},{"role":"user","content":"easy 2"}]}`
	const inPlace = "capabilities: [chat, reasoning, mid_conversation_effort], "
	for _, test := range []struct{ format, settings, own, asked, sent, current string }{
		{"responses", inPlace + "reasoning_efforts: [low, high, max], ", "none", "medium", "low | u:easy a <high> u:easy", "high"},
		{"responses", inPlace + "reasoning: {family: gpt-5.5}, ", "medium", "max", "medium | u:easy a <xhigh> u:easy", "xhigh"},
		{"messages", inPlace, "medium", "none", "medium | u:easy a <low> u:easy", "low"},
		// Claude refuses an effort in the conversation of a request without thinking.
		{"messages", inPlace + "reasoning: {family: claude-effort-opt-in}, ", "none", "high", "low | u:easy a <high> u:easy", "high"},
		{"messages", inPlace + "reasoning_efforts: [none, low, high], ", "none", "high", "low | u:easy a <high> u:easy", "high"},
		{"responses", "reasoning_efforts: [none, low, high, max], ", "low", "medium", "high | u:easy a u:easy", "high"},
		{"openai", "reasoning_efforts: [low, medium, high], ", "low", "max", "high | u:easy a u:easy", "high"},
		{"openai", "reasoning: {family: grok-4.3}, ", "low", "max", "high | u:easy a u:easy", "high"},
	} {
		response, ctx := sendThroughPlugins(t, effortRouter(t, test.format, test.settings), "/v1/responses", fmt.Sprintf(body, test.own, test.asked))
		sent := forwardedJSON(t, response)
		require.Equal(t, test.sent, spelledWire(sent), "%+v", test)
		require.NotContains(t, sent, "thinking", "%+v", test)
		require.Equal(t, test.current, ctx.dispatchReasoningEffort, "%+v", test)
	}
	router := effortRouter(t, "responses", inPlace+"reasoning: {family: gpt-5.5}, ")
	router.Config.ReasoningEffortPolicy = config.ReasoningEffortNever
	response, _ := sendThroughPlugins(t, router, "/v1/responses", fmt.Sprintf(body, "medium", "max"))
	require.Equal(t, "medium | u:easy a <max> u:easy", spelledWire(forwardedJSON(t, response)), "the Router leaves the client's reasoning alone")
}

// A client that turns thinking off in its conversation gets a Claude without
// thinking where its effort counts, and nothing in the conversation says otherwise.
func TestAClientStopsThinkingInItsConversation(t *testing.T) {
	router := pacedRouter(t, "claude")
	router.Config.ReasoningEffortPolicy = config.ReasoningEffortWhenClientUnset
	response, _ := sendThroughPlugins(t, router, "/v1/responses", `{"model":"vllm-sr/auto","store":false,"max_output_tokens":900,"input":[{"role":"user","content":"easy 1"},
		{"role":"assistant","content":"Done."},{"type":"configuration_update","reasoning":{"effort":"none"}},{"role":"user","content":"easy 2"}]}`)
	sent := forwardedJSON(t, response)
	require.Equal(t, " | u:easy a u:easy", spelledWire(sent))
	require.Equal(t, map[string]any{"type": "disabled"}, sent["thinking"])
}

// Anthropic refuses an effort in the conversation without its beta header, and
// the client has not asked for it.
func TestAnEffortInPlaceBringsItsBetaHeader(t *testing.T) {
	const others = "context-management-2025-06-27"
	for name, test := range map[string]struct {
		target          llmprotocol.WireFormat
		inPlace         bool
		client, profile string
		want            string
	}{
		"nothing asked for yet":    {llmprotocol.AnthropicMessagesV1, true, "", "", messageEffortBeta},
		"beside the client's":      {llmprotocol.AnthropicMessagesV1, true, others, "", others + "," + messageEffortBeta},
		"beside the profile's":     {llmprotocol.AnthropicMessagesV1, true, "", others, others + "," + messageEffortBeta},
		"the client asked for it":  {llmprotocol.AnthropicMessagesV1, true, messageEffortBeta, "", messageEffortBeta},
		"no effort in place":       {llmprotocol.AnthropicMessagesV1, false, others, "", others},
		"another API has no betas": {llmprotocol.OpenAIResponsesV1, true, "", "", ""},
	} {
		t.Run(name, func(t *testing.T) {
			ctx := &RequestContext{SourceFormat: llmprotocol.AnthropicMessagesV1, Headers: map[string]string{}}
			dispatch := &providerDispatch{targetFormat: test.target, profile: &config.ProviderProfile{}, placedEffort: &placedEffort{inPlace: test.inPlace}}
			if test.client != "" {
				ctx.Headers["Anthropic-Beta"] = test.client
			}
			var set []*core.HeaderValueOption
			if test.profile != "" {
				dispatch.profile.ExtraHeaders = map[string]string{"Anthropic-Beta": test.profile}
				appendProfileHeaders(&set, dispatch.profile)
			}
			sent := map[string]string{"anthropic-beta": test.client}
			appendMessageEffortBeta(&set, ctx, dispatch)
			for _, option := range set {
				sent[strings.ToLower(option.Header.Key)] = string(option.Header.RawValue)
			}
			require.Equal(t, test.want, sent["anthropic-beta"], "the request Envoy sends")
			var betas []string
			for name, value := range fallbackRequestHeaders(ctx, dispatch, nil) {
				if strings.EqualFold(name, "anthropic-beta") {
					betas = append(betas, value)
				}
			}
			require.Equal(t, test.want, strings.Join(betas, ","), "a call of the Router's own")
		})
	}
}
