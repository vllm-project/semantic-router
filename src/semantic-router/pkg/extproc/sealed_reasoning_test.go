package extproc

import (
	"encoding/json"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
)

// sealedSession is a Claude Code session that begins on a GPT, whose providers
// refuse what the real ones do.
type sealedSession struct{ *boundSession }

func newSealedSession(t *testing.T, stream bool, edits ...func(string) string) sealedSession {
	t.Helper()
	saved := routerRefusedReasoning
	routerRefusedReasoning = newSessionMemo("refused-reasoning", sessionMemoLimit, sessionMemoBytes)
	t.Cleanup(func() { routerRefusedReasoning = saved })
	return sealedSession{newStrictSession(t, matrixHarnesses[0], matrixBackends[1], stream, edits...)}
}

// thinking are the thinking blocks the client holds.
func (s sealedSession) thinking() (blocks []map[string]any) {
	for _, message := range s.messages() {
		contents, _ := message["content"].([]any)
		for _, content := range contents {
			if block, _ := content.(map[string]any); block["type"] == "thinking" {
				blocks = append(blocks, block)
			}
		}
	}
	return blocks
}

// loop runs an instruction on a model: three replies, with a call in the first two.
// It requires that the model reads so many of its earlier thoughts at first, and
// one more with every step, and returns what the provider got last.
func (s sealedSession) loop(t *testing.T, model string, read int, tries ...int) agentmatrix.Request {
	t.Helper()
	s.agent.history.instruct(s.mark + " ON " + model + ": go on.")
	var last agentmatrix.Request
	for step, calls := range []int{1, 1, 0} {
		call, requests, _ := s.send(t, calls)
		require.Equal(t, http.StatusOK, call.status, string(call.body))
		require.Len(t, requests, append(tries, 1, 1, 1)[step])
		last = requests[len(requests)-1]
		require.Equal(t, model, last.Model)
		require.NotContains(t, string(last.Body), sealPrefix, "no provider sees a seal")
		require.Empty(t, last.Lost)
		if read >= 0 {
			require.Equal(t, read+step, thoughtsIn(last.Prompt), "step %d", step)
		}
		if calls > 0 {
			s.agent.history.answer([]string{"alpha\n"})
		}
	}
	return last
}

// The operator turns it on, and the client has to ask for thinking. A client that
// wants no words gets the thinking without them, as from Anthropic. Everybody else
// gets what they got before, and the GPT isn't asked for what nobody would carry. The
// words and their seal are one block.
func TestWhoCarriesAGPTsReasoning(t *testing.T) {
	off := replacing(t, ", additional_tools, mid_conversation_effort], sealed_reasoning: [messages, chat]", ", additional_tools, mid_conversation_effort], sealed_reasoning: [chat]")
	for name, tc := range map[string]struct {
		edits         []func(string) string
		thinking      string
		sealed, words bool
	}{
		"Claude Code":            {nil, `{"type":"adaptive","display":"updates"}`, true, true},
		"with a budget":          {nil, `{"type":"enabled","budget_tokens":2048}`, true, true},
		"thinking omitted":       {nil, `{"type":"adaptive","display":"omitted"}`, true, false},
		"thinking off":           {nil, `{"type":"disabled"}`, false, false},
		"between tool calls":     {nil, `{"type":"between_tools"}`, true, true},
		"nothing said":           {nil, ``, false, true},
		"the operator says none": {[]func(string) string{off}, `{"type":"adaptive","display":"updates"}`, false, true},
	} {
		for _, form := range []struct{ stream, shown bool }{{true, true}, {true, false}, {false, true}, {false, false}} {
			t.Run(fmt.Sprintf("%s, streamed %t, shown %t", name, form.stream, form.shown), func(t *testing.T) {
				s := newSealedSession(t, form.stream, tc.edits...)
				if !form.shown {
					s.session.Quiet()
				}
				delete(s.agent.settings, "thinking")
				if tc.thinking != "" {
					s.agent.settings["thinking"] = json.RawMessage(tc.thinking)
				}
				if !strings.Contains(tc.thinking, "adaptive") {
					delete(s.agent.settings, "output_config") // which Claude Code sends with it alone
				}
				read, words := -1, tc.words && (form.shown || strings.Contains(tc.thinking, "updates"))
				if tc.sealed {
					read = 0
				}
				last := s.loop(t, "gpt", read)
				require.Equal(t, tc.sealed, gjson.GetBytes(last.Body, "include").Exists())
				if !tc.sealed {
					require.Zero(t, thoughtsIn(last.Prompt))
				}
				if tc.sealed || words {
					require.Len(t, s.thinking(), 3)
				}
				for _, block := range s.thinking() {
					require.Equal(t, tc.sealed, isSealed(block["signature"].(string)))
					require.Equal(t, words, block["thinking"] != "")
				}
			})
		}
	}
}

// A session goes from the GPT to other models and back. None of them is given what
// it can't read, and the GPT reads what it thought before.
func TestASealIsGoodForItsModelAlone(t *testing.T) {
	for _, stream := range []bool{true, false} {
		t.Run(fmt.Sprintf("streamed %t", stream), func(t *testing.T) {
			s := newSealedSession(t, stream)
			s.loop(t, "gpt", 0)
			for _, other := range []string{"claude", "open", "gpt-chat", "other-gpt"} {
				s.loop(t, other, -1)
			}
			s.loop(t, "gpt", 3)
		})
	}
}

// A client can cut a signature or bring one of another version. The model then
// misses that thought and answers.
func TestASealThatCameBackChangedIsLeftOut(t *testing.T) {
	for name, change := range map[string]func(string) string{
		"cut":             func(seal string) string { return seal[:len(seal)-1] },
		"changed":         func(seal string) string { return strings.Replace(seal, "gAAAAA", "gAAAAB", 1) },
		"another version": func(seal string) string { return "vsr2" + seal[4:] },
	} {
		t.Run(name, func(t *testing.T) {
			s := newSealedSession(t, true)
			s.loop(t, "gpt", 0)
			first := s.thinking()[0]
			first["signature"] = change(first["signature"].(string))
			s.loop(t, "gpt", 2)
		})
	}
}

// A sealed item that its provider can't read any more goes the way of any other:
// one more try, and the conversation goes on without it.
func TestASealedSessionOutlivesItsAccount(t *testing.T) {
	s := newSealedSession(t, true)
	s.loop(t, "gpt", 0)
	s.session.Forget()
	s.loop(t, "gpt", 0, 2)
	call, requests, _ := s.send(t, 0)
	require.Len(t, requests, 1)
	require.Contains(t, call.header.Get("x-vsr-warnings"), "thinking_left_out;blocks=3;remembered")
}

// A seal is no signed thinking, for which the operator would have to accept a loss,
// and the token count of a Claude gets none either.
func TestASealNeedsNothingElse(t *testing.T) {
	s := newSealedSession(t, true, replacing(t, "content.file, reasoning.signature,", "content.file,"))
	s.loop(t, "gpt", 0)
	s.loop(t, "open", -1)
	s.loop(t, "gpt", 3)

	members := map[string]any{"model": "claude", "messages": s.messages()}
	response, _ := sendThroughPlugins(t, s.h.router, messagesCountPath, agentmatrix.Encode(members))
	counted, err := json.Marshal(forwardedJSON(t, response))
	require.NoError(t, err)
	require.NotContains(t, string(counted), sealPrefix)
	require.NotContains(t, string(counted), `"thinking"`)
}

// Nobody carries what a shadow thinks, so it isn't asked for.
func TestAShadowIsNotAskedForItsReasoning(t *testing.T) {
	router := newSealedSession(t, true).h.router
	request := llmprotocol.Request{Trusted: llmprotocol.TrustedMetadata{SourceFormat: llmprotocol.AnthropicMessagesV1}}
	for _, shadows := range [][]*shadowTarget{nil, {{logicalModel: "gpt"}}} {
		projected, _ := router.projectResponsesReasoningForBackend(&RequestContext{SourceFormat: llmprotocol.AnthropicMessagesV1, clientCarries: true}, request, "gpt", llmprotocol.OpenAIResponsesV1, shadows...)
		require.Equal(t, shadows == nil, projected.IncludeEncryptedReasoning)
	}
}

func encryptedItem(id, data string) llmprotocol.Content {
	return llmprotocol.Content{Kind: llmprotocol.ContentReasoning, ReasoningDetail: &llmprotocol.ReasoningDetail{
		Type:   llmprotocol.ReasoningDetailEncrypted,
		Format: llmprotocol.OptionalString{Present: true, Value: llmprotocol.ReasoningFormatResponses},
		ID:     llmprotocol.OptionalString{Present: id != "", Value: id},
		Data:   llmprotocol.OptionalString{Present: true, Value: data},
	}}
}

func TestASealOpensAsItWasMade(t *testing.T) {
	const older = "cnNfMS4y.gAAA=.b.c" // with the item's id, "rs_1.2", before its state
	seals := map[string]string{"vsr1.r." + shortDigest("sol") + "." + shortDigest("sol", older) + "." + older: "gAAA=.b.c"}
	for _, state := range []string{"gAAA=.b.c", "x"} {
		seals[sealReasoning(encryptedItem("rs_1.2", state).ReasoningDetail, "sol")] = state
	}
	for seal, state := range seals {
		require.Equal(t, encryptedItem("", state).ReasoningDetail, openReasoning(seal, "sol"))
		require.Nil(t, openReasoning(seal, "astra"))
		for at := range seal {
			require.Nil(t, openReasoning(seal[:at], "sol"), "cut at %d", at)
			require.Nil(t, openReasoning(seal[:at]+"~"+seal[at+1:], "sol"), "changed at %d", at)
		}
	}
	require.Nil(t, openReasoning("ErUBCkYIBxgC", "sol"), "a Claude's signature")
}

// OpenAI writes a long thought as many items. Once one doesn't fit, none is sealed
// after it: the model would miss the one before.
func TestALongThoughtIsSealedAsFarAsItFits(t *testing.T) {
	item := func(size int) llmprotocol.Content { return encryptedItem("rs", strings.Repeat("g", size)) }
	for name, tc := range map[string]struct {
		items []int
		want  int
	}{
		"twenty of a long thought": {[]int{8548, 9380, 8780, 5752, 8804, 9464, 9848, 8824, 9612, 8932, 8076, 9720, 8228, 9804, 8548, 9420, 9804, 9188, 8484, 3704}, 20},
		"one too large":            {[]int{100, 64 << 10, 100}, 1},
		"too many":                 {[]int{60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 60 << 10, 100}, 17},
	} {
		sealer, sealed := &reasoningSealer{model: "sol"}, 0
		for _, size := range tc.items {
			content, ok := sealer.seal(item(size))
			require.Equal(t, ok, isSealed(content.Signature))
			require.Equal(t, ok, content.ReasoningDetail == nil)
			if ok {
				sealed++
			}
		}
		require.Equal(t, tc.want, sealed, name)
	}
}

// An item can show its words in parts, each a block of thinking. In a stream the seal
// ends the last block that the client has.
func TestASealEndsTheBlockOfItsWords(t *testing.T) {
	event := func(kind llmprotocol.EventType, at int, content llmprotocol.Content) *llmprotocol.Event {
		return &llmprotocol.Event{Type: kind, ContentIndex: at, Content: &content}
	}
	words := llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Reasoning: llmprotocol.ReasoningScopeSummary}
	for wordless, block := range map[bool]int{false: 1, true: 0} {
		sealer := &reasoningSealer{model: "sol"}
		for item, want := range []int{block, 0} { // the second shows nothing
			require.False(t, sealer.sealEvent(event(llmprotocol.EventOutputItemStarted, 0, words), wordless))
			for part := range 2 * (1 - item) {
				require.False(t, sealer.sealEvent(event(llmprotocol.EventReasoningDelta, part, words), wordless))
			}
			end := event(llmprotocol.EventReasoningDelta, 2, encryptedItem("rs", "state"))
			require.True(t, sealer.sealEvent(end, wordless))
			require.Equal(t, want, end.ContentIndex)
		}
	}
}

// The words of an item have the item for their signature. They stay with the
// client, and go to a model that can't open it.
func TestWordsAndTheirSeal(t *testing.T) {
	words := func(text string) llmprotocol.Content {
		return llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Text: text, Reasoning: llmprotocol.ReasoningScopeSummary}
	}
	said := llmprotocol.Content{Kind: llmprotocol.ContentText, Text: "I look."}
	call := llmprotocol.Content{Kind: llmprotocol.ContentToolCall, ToolCall: &llmprotocol.ToolCall{ID: "call_1", Name: "run", Arguments: "{}"}}
	one, two := encryptedItem("rs_1", "one"), encryptedItem("rs_2", "two")
	response := &llmprotocol.Response{Output: []llmprotocol.OutputItem{
		{Content: []llmprotocol.Content{words("First."), words("Second."), one}}, {Content: []llmprotocol.Content{two}}, {Content: []llmprotocol.Content{said}}, {Content: []llmprotocol.Content{call}},
	}}
	(*reasoningSealer)(nil).sealResponse(response)
	require.Equal(t, words("Second."), response.Output[0].Content[1])
	(&reasoningSealer{model: "sol"}).sealResponse(response)
	var carried []llmprotocol.Content
	for _, item := range response.Output {
		carried = append(carried, item.Content...)
	}
	second := llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Text: "Second.", Reasoning: llmprotocol.ReasoningScopeText}
	signed, alone := second, llmprotocol.Content{Kind: llmprotocol.ContentReasoning}
	signed.Signature, alone.Signature = sealReasoning(one.ReasoningDetail, "sol"), sealReasoning(two.ReasoningDetail, "sol")
	require.Equal(t, []llmprotocol.Content{words("First."), signed, alone, said, call}, carried)
	require.Empty(t, reasoningSignature(signed), "the Router keeps no record of it")

	request := llmprotocol.Request{Generation: 1, Messages: []llmprotocol.Message{
		{Role: llmprotocol.RoleUser, Content: []llmprotocol.Content{said}}, {Role: llmprotocol.RoleAssistant, Content: carried}, {Role: llmprotocol.RoleAssistant, Content: []llmprotocol.Content{alone}},
	}}
	untouched := agentmatrix.Encode(request.Messages)
	opened := openSealedReasoning(request, "sol", llmprotocol.OpenAIResponsesV1)
	require.Equal(t, []llmprotocol.Content{encryptedItem("", "one"), encryptedItem("", "two"), said, call}, opened.Messages[1].Content)
	require.Equal(t, []llmprotocol.Content{encryptedItem("", "two")}, opened.Messages[2].Content)
	for model, target := range map[string]llmprotocol.WireFormat{"astra": llmprotocol.OpenAIResponsesV1, "sol": llmprotocol.OpenAIChatV1} {
		closed := openSealedReasoning(request, model, target)
		require.Len(t, closed.Messages, 2, "a message with nothing but a seal goes")
		require.Equal(t, []llmprotocol.Content{words("First."), second, said, call}, closed.Messages[1].Content)
		require.Equal(t, uint64(2), closed.Generation)
	}
	require.Equal(t, untouched, agentmatrix.Encode(request.Messages), "the client's request changed")
	plain := llmprotocol.Request{Generation: 1, Messages: request.Messages[:1]}
	require.Equal(t, plain, openSealedReasoning(plain, "sol", llmprotocol.OpenAIResponsesV1))
}

// A seal is estimated as what it holds, whichever client carries it: a GPT's state, a
// Claude's signature, or the words of an open model.
func TestASealIsEstimatedAsWhatItHolds(t *testing.T) {
	estimate := func(content llmprotocol.Content) int {
		return llmprotocol.EstimateInput(&llmprotocol.Request{Messages: []llmprotocol.Message{{Content: []llmprotocol.Content{content}}}}).Tokens
	}
	words := strings.Repeat(`It said "signature":"x" and "encrypted_content":"y". `, 100)
	item := encryptedItem("rs_1", strings.Repeat("g", 8_548))
	thoughts := map[*llmprotocol.Content]sealedThought{
		&item: {Words: words, Encrypted: item.ReasoningDetail.Data.Value},
		{Kind: llmprotocol.ContentReasoning, Signature: strings.Repeat("s", 41_224)}: {Words: words, Signature: strings.Repeat("s", 41_224)},
		{Kind: llmprotocol.ContentReasoning, Text: words}:                            {Words: words},
	}
	for open, thought := range thoughts {
		seals := []llmprotocol.Content{sealedDetail(sealThought(thought, "m")), encryptedItem("", sealThought(thought, "m"))}
		if thought.Encrypted != "" {
			seals = append(seals, llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Signature: sealReasoning(open.ReasoningDetail, "m")})
		}
		for _, seal := range seals {
			require.InDelta(t, estimate(*open), estimate(seal), float64(estimate(*open))/4, "%.60s", seal.Signature)
		}
	}
}
