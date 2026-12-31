package extproc

import (
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"github.com/tidwall/gjson"

	"github.com/vllm-project/semantic-router/src/semantic-router/internal/agentmatrix"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/llmprotocol"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/protocolcodec"
)

// newSealedCodex is a Codex session whose providers refuse what the real ones do.
func newSealedCodex(t *testing.T, stream bool, edits ...func(string) string) sealedSession {
	t.Helper()
	return sealedSession{newStrictSession(t, matrixHarnesses[1], matrixBackends[0], stream, edits...)}
}

// items are the reasoning items the client holds.
func (s sealedSession) items() (items []map[string]any) {
	for _, item := range s.agent.history.(*codexConversation).items {
		if item["type"] == "reasoning" {
			items = append(items, item)
		}
	}
	return items
}

// Codex gets a Claude's reasoning and an open model's where the operator says so. A
// client that doesn't ask for encrypted reasoning gets none.
func TestWhoCarriesReasoningOnResponses(t *testing.T) {
	off := func(cfg string) string {
		return strings.NewReplacer("sealed_reasoning: [chat, responses]", "sealed_reasoning: [chat]", ", sealed_reasoning: [responses]", "").Replace(cfg)
	}
	for _, model := range []string{"claude", "open"} {
		for name, tc := range map[string]struct {
			edits   []func(string) string
			include string
			sealed  bool
		}{
			"Codex":                  {nil, `["reasoning.encrypted_content"]`, true},
			"a client without a use": {nil, ``, false},
			"the operator says none": {[]func(string) string{off}, `["reasoning.encrypted_content"]`, false},
		} {
			for _, stream := range []bool{true, false} {
				t.Run(fmt.Sprintf("%s, %s, streamed %t", model, name, stream), func(t *testing.T) {
					s, read := newSealedCodex(t, stream, tc.edits...), -1
					delete(s.agent.settings, "include")
					if tc.include != "" {
						s.agent.settings["include"] = json.RawMessage(tc.include)
					}
					if tc.sealed {
						read = 0
					}
					last := s.loop(t, model, read)
					if !tc.sealed {
						require.Zero(t, agentmatrix.Thoughts(last.Prompt, s.mark+" ON "+model+": go on."))
					}
					require.Len(t, s.items(), 3)
					for _, item := range s.items() {
						state, _ := item["encrypted_content"].(string)
						require.Equal(t, tc.sealed, isSealed(state), item)
					}
				})
			}
		}
	}
}

// A session goes from vendor to vendor and back. Each model reads what it thought
// before, and an open one the words of the Claude, as with every other client.
func TestACodexSessionKeepsEachModelsReasoning(t *testing.T) {
	for _, stream := range []bool{true, false} {
		t.Run(fmt.Sprintf("streamed %t", stream), func(t *testing.T) {
			s := newSealedCodex(t, stream)
			s.agent.settings["reasoning"] = json.RawMessage(`{"effort":"medium","summary":"auto"}`)
			s.loop(t, "claude", 0)
			s.loop(t, "gpt", 0)
			s.loop(t, "open", -1)
			s.loop(t, "other-claude", -1)
			s.loop(t, "claude", 3)
			s.loop(t, "gpt", 3)
			last := s.loop(t, "open", -1)
			said := gjson.GetBytes(last.Body, `messages.#(role=="assistant")#.reasoning_content`).Array()
			require.Len(t, said, 20)
			for _, words := range said[6:9] {
				require.Contains(t, words.Str, "Thought ", "its own")
			}
		})
	}
}

// Codex returns a reply item by item. Each thought has an item of its own, also the
// second of two in a row, and the model gets all of them as it wrote them. Another
// model gets the words of each once.
func TestEachThoughtHasAnItemOfItsOwn(t *testing.T) {
	for name, reply := range thoughtfulReplies() {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s, streamed %t", name, stream), func(t *testing.T) {
				codex := &codexConversation{}
				codex.instruct("Go on.")
				summarized := slices.Clone(reply)
				for index := range summarized {
					if summarized[index].Reasoning == llmprotocol.ReasoningScopeText {
						summarized[index].Reasoning = llmprotocol.ReasoningScopeSummary // which Codex returns too
					}
				}
				codex.keep(agentmatrix.ReadResponses(sealedReply(t, summarized, llmprotocol.OpenAIResponsesV1, stream), stream))
				request, _, _, err := protocolcodec.NewBuiltinEngine().DecodeRequest(llmprotocol.OpenAIResponsesV1, []byte(`{"model":"m","input":`+agentmatrix.Encode(codex.items)+`}`))
				require.NoError(t, err)
				back := map[string][]llmprotocol.Content{}
				for _, model := range []string{"claude", "another"} {
					for _, message := range openSealedReasoning(request, model, llmprotocol.AnthropicMessagesV1).Messages[1:] {
						for _, content := range message.Content {
							content.Citations = nil
							back[model] = append(back[model], content)
						}
					}
				}
				require.Equal(t, agentmatrix.Encode(reply), agentmatrix.Encode(back["claude"]))
				require.Equal(t, thoughtIn(reply), thoughtIn(back["another"]))
			})
		}
	}
}

// A client gets no warning that its include was left out: the Router answers it.
func TestSealedReasoningIsNoLostInclude(t *testing.T) {
	for name, edits := range map[string][]func(string) string{"sealed": nil, "lost": {replacing(t, "sealed_reasoning: [chat, responses]", "sealed_reasoning: [chat]")}} {
		s := newSealedCodex(t, false, edits...)
		s.instruct()
		call, _, _ := s.send(t, 1)
		require.Equal(t, edits != nil, strings.Contains(call.header.Get("x-vsr-warnings"), `field="include"`), name)
	}
}

// An open model has nothing but its words. They are sealed where its thought ends,
// and come back as they were.
func TestAnOpenModelsWordsAreSealed(t *testing.T) {
	words := func(text string) llmprotocol.Content {
		return llmprotocol.Content{Kind: llmprotocol.ContentReasoning, Text: text, Reasoning: llmprotocol.ReasoningScopeText}
	}
	said := llmprotocol.Content{Kind: llmprotocol.ContentText, Text: "I look."}
	response := &llmprotocol.Response{Output: []llmprotocol.OutputItem{{Content: []llmprotocol.Content{words("One "), words("thought."), said}}, {Content: []llmprotocol.Content{words("Two.")}}, {Content: []llmprotocol.Content{said}}}}
	sealer := &reasoningSealer{model: "glm", format: llmprotocol.ReasoningFormatResponses}
	sealer.sealResponse(response)
	first := response.Output[0].Content
	require.Len(t, first, 4)
	require.Equal(t, []llmprotocol.Content{words("One "), words("thought."), said}, []llmprotocol.Content{first[0], first[1], first[3]})
	require.Len(t, response.Output[1].Content, 2)
	require.Len(t, response.Output[2].Content, 1)

	alone := []llmprotocol.Content{first[2]} // as Codex returns it
	require.Equal(t, []llmprotocol.Content{words("One thought.")}, openReasoningDetails(alone, "glm", llmprotocol.OpenAIChatV1))
	require.Equal(t, []llmprotocol.Content{words("One thought.")}, openReasoningDetails(alone, "deepseek", llmprotocol.OpenAIChatV1))
	require.Empty(t, sealer.sealWords(""))
	sealer.sealed = sealedReplyBytes
	require.Empty(t, sealer.sealWords("Three."))

	chat := &llmprotocol.Response{Output: []llmprotocol.OutputItem{{Content: []llmprotocol.Content{words("One."), said}}}}
	(&reasoningSealer{model: "glm", format: llmprotocol.ReasoningFormatSealed}).sealResponse(chat)
	require.Len(t, chat.Output[0].Content, 2, "a Chat client returns the words themselves")
}
